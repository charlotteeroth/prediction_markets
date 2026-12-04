"""Candle window chunking and batch sizing against the API's hard caps."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from pmkt.ingest.candles import MarketWindow, chunk_windows, periods_in
from pmkt.kalshi.config import (
    MAX_BATCH_CANDLE_PERIODS,
    MAX_CANDLES_PER_REQUEST,
)

START = datetime(2026, 10, 1, tzinfo=UTC)


def _window(
    open_time: datetime | None, close_time: datetime | None, *, ticker: str = "KXBTC15M-X"
) -> MarketWindow:
    return MarketWindow(
        ticker=ticker,
        open_time=open_time,
        close_time=close_time,
        settlement_ts=close_time,
        series_ticker="KXBTC15M",
    )


class TestPeriodsIn:
    @pytest.mark.parametrize(
        ("minutes", "interval", "expected"),
        [(60, 1, 60), (60, 60, 1), (1440, 1440, 1), (90, 60, 2), (30, 60, 1), (0, 1, 0)],
    )
    def test_counts_periods(self, minutes: int, interval: int, expected: int) -> None:
        assert periods_in(START, START + timedelta(minutes=minutes), interval) == expected

    def test_partial_period_counts_as_one(self) -> None:
        """Rounds up. Under-counting would size a request just over the cap and get a 400
        on the last chunk of a long backfill — the worst place to discover it."""
        assert periods_in(START, START + timedelta(seconds=30), 1) == 1


class TestChunkWindows:
    def test_window_under_the_cap_is_one_chunk(self) -> None:
        chunks = chunk_windows(START, START + timedelta(hours=1), 1)
        assert chunks == [(START, START + timedelta(hours=1))]

    def test_window_over_the_cap_is_split(self) -> None:
        end = START + timedelta(minutes=MAX_CANDLES_PER_REQUEST * 2)
        chunks = chunk_windows(START, end, 1)
        assert len(chunks) == 2
        assert all(periods_in(a, b, 1) <= MAX_CANDLES_PER_REQUEST for a, b in chunks)

    def test_chunks_are_contiguous_and_cover_the_window(self) -> None:
        """A gap between chunks loses candles silently — the data simply is not there, with
        nothing in the response to say so."""
        end = START + timedelta(minutes=MAX_CANDLES_PER_REQUEST * 3 + 137)
        chunks = chunk_windows(START, end, 1)
        assert chunks[0][0] == START
        assert chunks[-1][1] == end
        for earlier, later in zip(chunks, chunks[1:], strict=False):
            assert earlier[1] == later[0]

    def test_no_chunk_exceeds_the_cap_at_any_interval(self) -> None:
        for interval in (1, 60, 1440):
            end = START + timedelta(minutes=interval * MAX_CANDLES_PER_REQUEST * 2 + 5)
            for lo, hi in chunk_windows(START, end, interval):
                assert periods_in(lo, hi, interval) <= MAX_CANDLES_PER_REQUEST

    def test_a_year_of_daily_candles_is_a_single_request(self) -> None:
        """Sanity on the arithmetic: 365 daily periods is far under the 5,000 cap, so
        chunking must not fragment it into needless requests against a scarce IP budget."""
        chunks = chunk_windows(START, START + timedelta(days=365), 1440)
        assert len(chunks) == 1

    def test_zero_length_window(self) -> None:
        assert chunk_windows(START, START, 1) == [(START, START)]

    def test_reversed_window_raises(self) -> None:
        with pytest.raises(ValueError):
            chunk_windows(START + timedelta(hours=1), START, 1)


class TestMarketWindowClipping:
    def test_clips_to_the_markets_life(self) -> None:
        """Requesting a month for a market that lived 15 minutes wastes the budget and
        returns nothing outside those minutes anyway."""
        window = _window(START, START + timedelta(minutes=15))
        clipped = window.clip(START - timedelta(days=30), START + timedelta(days=30))
        assert clipped is not None
        lo, hi = clipped
        assert lo >= START - timedelta(minutes=10)
        assert hi <= START + timedelta(minutes=25)

    def test_non_overlapping_request_returns_none(self) -> None:
        """None means "do not send this request at all", which is the entire point."""
        window = _window(START, START + timedelta(minutes=15))
        assert window.clip(START + timedelta(days=5), START + timedelta(days=6)) is None

    def test_unknown_window_is_not_clipped(self) -> None:
        """With no open/close metadata the request must go out unclipped: guessing a
        window would silently drop real candles."""
        window = _window(None, None, ticker="UNKNOWN")
        requested = (START, START + timedelta(days=1))
        assert window.clip(*requested) == requested


def test_batch_budget_is_tickers_times_periods() -> None:
    """The batch cap is ticker-periods, not tickers, so a wide window means fewer tickers.

    Pinned because the failure is non-obvious: 100 tickers over a 200-period window is
    20,000 ticker-periods and gets rejected, even though 100 tickers is within the ticker
    limit taken on its own.
    """
    from pmkt.ingest.candles import CandleIngestor

    size = CandleIngestor._batch_size(
        None,  # type: ignore[arg-type]
        START,
        START + timedelta(minutes=200),
        1,
    )
    assert size * 200 <= MAX_BATCH_CANDLE_PERIODS
    assert size >= 1
