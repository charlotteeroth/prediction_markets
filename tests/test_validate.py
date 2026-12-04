"""Data-quality checks, exercised against deliberately broken frames.

A validator that has only ever seen clean data is untested. Each test here feeds it a
specific corruption and asserts it is caught, and — just as importantly — feeds it data that
merely *looks* wrong and asserts it is not flagged. False alarms train people to ignore the
report, which is worse than having no report.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

from pmkt.ingest.storage import ParquetStore
from pmkt.ingest.validate import Validator, summarise

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def validator(tmp_path: Path) -> Validator:
    return Validator(ParquetStore(tmp_path))


def _candles(rows: list[dict]) -> pl.DataFrame:
    base = {
        "ticker": "T",
        "yes_bid_close": 0.40,
        "yes_ask_close": 0.42,
        "yes_bid_high": 0.45,
        "yes_bid_low": 0.38,
        "yes_ask_high": 0.47,
        "yes_ask_low": 0.40,
        "price_close": 0.41,
        "volume": 100.0,
        "open_interest": 1000.0,
    }
    return pl.DataFrame([{**base, **row} for row in rows]).with_columns(
        pl.col("end_period_ts").dt.replace_time_zone("UTC")
    )


def _clean(n: int = 10) -> pl.DataFrame:
    return _candles([{"end_period_ts": START + timedelta(minutes=i)} for i in range(n)])


class TestPriceBounds:
    def test_clean_prices_pass(self, validator: Validator) -> None:
        assert validator.check_price_bounds(_clean()).passed

    def test_price_above_one_is_caught(self, validator: Validator) -> None:
        bad = _clean().with_columns(
            pl.when(pl.int_range(pl.len()) == 3)
            .then(1.4)
            .otherwise(pl.col("yes_ask_close"))
            .alias("yes_ask_close")
        )
        check = validator.check_price_bounds(bad)
        assert not check.passed

    def test_negative_price_is_caught(self, validator: Validator) -> None:
        bad = _clean().with_columns(
            pl.when(pl.int_range(pl.len()) == 2)
            .then(-0.1)
            .otherwise(pl.col("yes_bid_close"))
            .alias("yes_bid_close")
        )
        assert not validator.check_price_bounds(bad).passed

    def test_exact_bounds_are_allowed(self, validator: Validator) -> None:
        """0.00 and 1.00 are legal quotes, not errors — a strict inequality here would
        flag every empty book and every settled certainty."""
        edge = _candles(
            [{"end_period_ts": START, "yes_bid_close": 0.0, "yes_ask_close": 1.0}]
        )
        assert validator.check_price_bounds(edge).passed


class TestBidAskOrdering:
    def test_clean_book_passes(self, validator: Validator) -> None:
        assert validator.check_bid_le_ask(_clean()).passed

    def test_crossed_close_is_caught(self, validator: Validator) -> None:
        crossed = _candles(
            [{"end_period_ts": START, "yes_bid_close": 0.60, "yes_ask_close": 0.40}]
        )
        assert not validator.check_bid_le_ask(crossed).passed

    def test_high_low_crossing_within_a_period_is_not_an_error(
        self, validator: Validator
    ) -> None:
        """The subtle one. Within a single candle the bid *high* can legitimately exceed
        the ask *low*, because they happened at different instants in the period. Checking
        those against each other would flag every actively traded minute.
        """
        wide = _candles(
            [
                {
                    "end_period_ts": START,
                    "yes_bid_high": 0.80,
                    "yes_ask_low": 0.20,
                    "yes_bid_close": 0.40,
                    "yes_ask_close": 0.42,
                }
            ]
        )
        assert validator.check_bid_le_ask(wide).passed


class TestEmptyBookDetection:
    def test_flags_the_post_close_empty_book(self, validator: Validator) -> None:
        """Every market emits one such candle. It is informational rather than an error,
        but it must be surfaced: its naive mid is a fake 0.50."""
        bars = _candles(
            [
                {"end_period_ts": START},
                {"end_period_ts": START + timedelta(minutes=1),
                 "yes_bid_close": 0.0, "yes_ask_close": 1.0},
            ]
        )
        markets = pl.DataFrame(
            {"ticker": ["T"], "close_time": [START + timedelta(minutes=1)]}
        ).with_columns(pl.col("close_time").dt.replace_time_zone("UTC"))
        check = validator.check_empty_book_candles(bars, markets)
        assert "1" in check.detail


class TestTradePriceIdentity:
    def test_yes_plus_no_equals_one(self, validator: Validator) -> None:
        trades = pl.DataFrame(
            {
                "trade_id": ["a", "b"],
                "ticker": ["T", "T"],
                "yes_price": [0.30, 0.75],
                "no_price": [0.70, 0.25],
            }
        )
        assert validator.check_trade_price_identity(trades).passed

    def test_violation_is_caught(self, validator: Validator) -> None:
        """If yes + no drifts from 1, either parsing is wrong or the two sides were read
        from different trades — both of which corrupt every PnL downstream."""
        trades = pl.DataFrame(
            {
                "trade_id": ["a"],
                "ticker": ["T"],
                "yes_price": [0.30],
                "no_price": [0.50],
            }
        )
        assert not validator.check_trade_price_identity(trades).passed


class TestReport:
    def test_report_is_ok_only_when_no_error_failed(self) -> None:
        from pmkt.ingest.validate import Check, ValidationReport

        report = ValidationReport()
        report.add(Check(name="a", passed=True, detail=""))
        assert report.ok

        report.add(Check(name="b", passed=False, detail="", severity="warn"))
        assert report.ok, "a warning must not fail the report"

        report.add(Check(name="c", passed=False, detail="", severity="error"))
        assert not report.ok

    def test_summarise_separates_errors_from_warnings(self) -> None:
        from pmkt.ingest.validate import Check, ValidationReport

        report = ValidationReport()
        report.add(Check(name="warn", passed=False, detail="d", severity="warn"))
        report.add(Check(name="err", passed=False, detail="d", severity="error"))
        summary = summarise(report)
        assert summary["failed"] == ["err"]
        assert summary["warnings"] == ["warn"]
