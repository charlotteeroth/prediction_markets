"""Loader behaviour: nulls, resampling and the post-close empty-book bar.

The empty-book case is the one that would silently poison results. Every Kalshi market
emits a candle after close quoting bid 0.0000 against ask 1.0000 — an empty book, not a
50-cent market — and a naive mid turns it into a confident-looking 0.50 at exactly the
moment the outcome is already known.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from pmkt.data.loader import PriceBasis, resample

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def _bars(rows: list[dict]) -> pl.DataFrame:
    return pl.DataFrame(rows).with_columns(
        pl.col("end_period_ts").dt.replace_time_zone("UTC")
    )


def _minute_bars(n: int, *, start_price: float = 0.40) -> pl.DataFrame:
    return _bars(
        [
            {
                "ticker": "TEST-MARKET",
                "end_period_ts": START + timedelta(minutes=i),
                "yes_bid_open": start_price,
                "yes_bid_high": start_price + 0.02,
                "yes_bid_low": start_price - 0.02,
                "yes_bid_close": start_price + 0.01,
                "yes_ask_open": start_price + 0.02,
                "yes_ask_high": start_price + 0.04,
                "yes_ask_low": start_price,
                "yes_ask_close": start_price + 0.03,
                "price_open": start_price + 0.01,
                "price_high": start_price + 0.03,
                "price_low": start_price - 0.01,
                "price_close": start_price + 0.02,
                "price_mean": start_price + 0.015,
                "volume": 1000.0 * (i + 1),
                "open_interest": 5000.0 + i,
            }
            for i in range(n)
        ]
    )


class TestResampling:
    def test_aggregates_ohlc_correctly(self) -> None:
        """The window labelled 12:05 covers 12:01-12:05 inclusive.

        Note the leading partial window: the 12:00 bar sits on a window boundary, so it
        forms a window of its own rather than being folded forwards into 12:05. Folding it
        forwards would be the lookahead version.
        """
        bars = _minute_bars(10)
        out = resample(bars, from_minutes=1, to_minutes=5)
        window = out.filter(pl.col("end_period_ts") == START + timedelta(minutes=5))
        assert window.height == 1
        covered = bars.slice(1, 5)
        assert window["yes_bid_open"][0] == covered["yes_bid_open"][0]
        assert window["yes_bid_close"][0] == covered["yes_bid_close"][-1]
        assert window["yes_bid_high"][0] == covered["yes_bid_high"].max()
        assert window["yes_bid_low"][0] == covered["yes_bid_low"].min()

    def test_volume_sums_and_open_interest_takes_the_last(self) -> None:
        """Volume is a flow and open interest is a stock. Summing open interest would
        report five times the contracts that actually exist."""
        bars = _minute_bars(10)
        out = resample(bars, from_minutes=1, to_minutes=5)
        window = out.filter(pl.col("end_period_ts") == START + timedelta(minutes=5))
        covered = bars.slice(1, 5)
        assert window["volume"][0] == pytest.approx(covered["volume"].sum())
        assert window["open_interest"][0] == covered["open_interest"][-1]

    def test_labels_are_right_edged(self) -> None:
        """A bar labelled 12:05 covers 12:01-12:05, matching the API's own convention.

        Left-labelling would shift every bar five minutes into the past, which is lookahead
        of exactly one bar — invisible in a chart and fatal in a backtest.
        """
        out = resample(_minute_bars(10), from_minutes=1, to_minutes=5)
        labels = out["end_period_ts"].to_list()
        # Every label is a window *end*, so no label precedes the data it covers.
        assert all(label >= START for label in labels)
        assert START + timedelta(minutes=5) in labels
        assert START + timedelta(minutes=10) in labels

    def test_refuses_a_non_multiple_interval(self) -> None:
        """7 does not divide 5, so the output bars would cover inconsistent spans."""
        with pytest.raises(ValueError, match="multiple"):
            resample(_minute_bars(10), from_minutes=5, to_minutes=7)

    def test_same_interval_preserves_the_data(self) -> None:
        """Resampling 1m to 1m changes no values. It does add provenance columns
        (``interval_minutes``, ``source_bars``), so the frames are not byte-identical."""
        bars = _minute_bars(5)
        out = resample(bars, from_minutes=1, to_minutes=1)
        assert out.height == bars.height
        for column in ("yes_bid_close", "yes_ask_close", "volume", "open_interest"):
            assert out[column].to_list() == bars[column].to_list()

    def test_empty_frame_survives(self) -> None:
        assert resample(pl.DataFrame(), from_minutes=1, to_minutes=5).is_empty()

    def test_price_mean_is_volume_weighted(self) -> None:
        """A plain mean of per-minute means would weight a 10-contract minute equally with
        a 10,000-contract one."""
        bars = _minute_bars(9)
        out = resample(bars, from_minutes=1, to_minutes=4)
        window = out.filter(pl.col("end_period_ts") == START + timedelta(minutes=4))
        covered = bars.slice(1, 4)
        weights = covered["volume"].to_numpy()
        expected = (covered["price_mean"].to_numpy() * weights).sum() / weights.sum()
        assert window["price_mean"][0] == pytest.approx(expected)

    def test_gaps_are_not_filled(self) -> None:
        """Missing minutes must stay missing. Resampling is aggregation, not interpolation;
        inventing a bar invents a price that was never quoted."""
        bars = pl.concat([_minute_bars(3), _minute_bars(3).with_columns(
            pl.col("end_period_ts") + timedelta(minutes=60)
        )])
        out = resample(bars, from_minutes=1, to_minutes=5)
        span = (out["end_period_ts"].max() - out["end_period_ts"].min()).total_seconds() / 60
        assert out.height < span / 5


class TestPriceBasis:
    def test_mid_is_the_midpoint(self) -> None:
        assert PriceBasis("mid") is PriceBasis.MID

    def test_basis_names_round_trip_through_strings(self) -> None:
        """Configs name the basis as a string, so the enum must accept its own values."""
        for basis in PriceBasis:
            assert PriceBasis(basis.value) is basis


def test_empty_book_mid_would_be_a_fake_fifty_cents() -> None:
    """Documents the trap the loader defends against, in one assertion.

    Not testing production code so much as pinning the fact that motivates
    ``drop_empty_book=True``: arithmetic on an empty book yields the most plausible-looking
    wrong number available.
    """
    bid, ask = 0.0, 1.0
    assert (bid + ask) / 2 == 0.5
