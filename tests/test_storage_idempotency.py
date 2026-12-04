"""Dedupe and idempotency: re-running a pull must not duplicate or lose rows.

This is the property that makes a backfill resumable. If re-ingesting an overlapping window
duplicated rows, every volume figure downstream would be inflated by however many times the
pull was retried — and a retried pull is the normal case, not the exception.
"""

from __future__ import annotations

from pathlib import Path

import polars as pl
import pytest

from pmkt.ingest.schemas import NATURAL_KEYS, frame, normalise_candle, normalise_trade
from pmkt.ingest.storage import ParquetStore


@pytest.fixture
def store(tmp_path: Path) -> ParquetStore:
    return ParquetStore(tmp_path)


def _candle_rows(payload: dict, ticker: str, count: int | None = None) -> pl.DataFrame:
    candles = payload["candlesticks"][: count or len(payload["candlesticks"])]
    return frame(
        [normalise_candle(c, ticker=ticker, interval_minutes=1, tier_source="live_batch")
         for c in candles],
        "candles_1m",
    )


class TestCandleDedupe:
    def test_first_write_adds_every_row(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        rows = _candle_rows(candles_historical, candles_historical["ticker"])
        added = store.write(rows, "candles_1m")
        assert added == rows.height
        assert store.read("candles_1m").height == rows.height

    def test_rewriting_the_same_rows_adds_nothing(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        """The core idempotency guarantee, and the reason a long backfill can be killed
        and restarted without corrupting what it already wrote."""
        rows = _candle_rows(candles_historical, candles_historical["ticker"])
        store.write(rows, "candles_1m")
        assert store.write(rows, "candles_1m") == 0
        assert store.read("candles_1m").height == rows.height

    def test_overlapping_window_adds_only_the_new_rows(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        """An overlapping re-pull is the normal case: windows are padded, and a resumed
        backfill re-requests the chunk it died in."""
        ticker = candles_historical["ticker"]
        first = _candle_rows(candles_historical, ticker, count=10)
        store.write(first, "candles_1m")
        everything = _candle_rows(candles_historical, ticker)
        added = store.write(everything, "candles_1m")
        assert added == everything.height - 10
        assert store.read("candles_1m").height == everything.height

    def test_dedupe_is_on_the_natural_key_not_the_whole_row(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        """Re-fetching a candle whose values were revised must update, not duplicate.

        Natural key is (ticker, end_period_ts). A revised row with the same key replaces the
        old one, so a correction from the exchange lands rather than coexisting with the
        stale value.
        """
        ticker = candles_historical["ticker"]
        rows = _candle_rows(candles_historical, ticker, count=5)
        store.write(rows, "candles_1m")

        revised = rows.with_columns(pl.col("volume") * 2)
        added = store.write(revised, "candles_1m")
        stored = store.read("candles_1m")
        assert added == 0
        assert stored.height == rows.height
        assert stored["volume"].sum() == pytest.approx(rows["volume"].sum() * 2)

    def test_different_tickers_coexist(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        a = _candle_rows(candles_historical, "TICKER-A", count=5)
        b = _candle_rows(candles_historical, "TICKER-B", count=5)
        store.write(a, "candles_1m")
        assert store.write(b, "candles_1m") == 5
        assert store.read("candles_1m").height == 10


class TestTradeDedupe:
    def test_trades_dedupe_on_trade_id(
        self, store: ParquetStore, trades_historical: list[dict]
    ) -> None:
        rows = frame([normalise_trade(t, tier_source="live_batch") for t in trades_historical],
                     "trades")
        store.write(rows, "trades")
        assert store.write(rows, "trades") == 0
        assert store.read("trades").height == rows.height

    def test_trade_ids_are_unique_in_the_recording(
        self, trades_historical: list[dict]
    ) -> None:
        """If the natural key were not unique, dedupe would silently discard real trades."""
        ids = [t["trade_id"] for t in trades_historical]
        assert len(ids) == len(set(ids))


class TestPartitioning:
    def test_rows_land_in_date_partitions(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        rows = _candle_rows(candles_historical, candles_historical["ticker"])
        store.write(rows, "candles_1m")
        files = list((store.raw_dir / "candles_1m").rglob("*.parquet"))
        assert files
        assert all("date=" in str(f) for f in files)

    def test_dedupe_works_across_partitions(
        self, store: ParquetStore, candles_historical: dict
    ) -> None:
        """A row written on one date and re-sent must not reappear in another partition.

        Worth pinning: dedupe runs per file, so a key moving between partitions would slip
        past it. Keys here are derived from the candle timestamp, so they cannot move —
        this test fails loudly if that ever stops being true.
        """
        ticker = candles_historical["ticker"]
        rows = _candle_rows(candles_historical, ticker)
        store.write(rows, "candles_1m")
        store.write(rows, "candles_1m")
        stored = store.read("candles_1m")
        assert stored.height == rows.height
        assert stored.select(NATURAL_KEYS["candles_1m"]).n_unique() == rows.height


def test_schema_conforms_when_a_column_is_missing(
    store: ParquetStore, candles_historical: dict
) -> None:
    """A frame missing a column gains it as a typed null rather than failing the write.

    Defensive by design: the exchange adding or dropping a field should not stop ingestion,
    and a typed null is recoverable, whereas a failed write loses the whole run.
    """
    rows = _candle_rows(candles_historical, candles_historical["ticker"], count=3)
    store.write(rows, "candles_1m")
    trimmed = rows.drop("open_interest")
    store.write(trimmed.with_columns(pl.col("ticker") + "-2"), "candles_1m")
    stored = store.read("candles_1m")
    assert "open_interest" in stored.columns
    assert stored.filter(pl.col("ticker").str.ends_with("-2"))["open_interest"].null_count() == 3


def test_empty_write_is_a_noop(store: ParquetStore) -> None:
    assert store.write(pl.DataFrame(), "candles_1m") == 0
