"""Fixed-point parsing, the part of ingestion most likely to be silently wrong."""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from pmkt.kalshi.parse import (
    MissingRequiredField,
    parse_decimal,
    parse_epoch,
    parse_ohlc,
    parse_ts,
    pick,
    pick_decimal,
    require,
    to_epoch,
)


class TestParseDecimal:
    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            ("0.4700", 0.47),
            ("0.0010", 0.001),
            ("0.9990", 0.999),
            ("1.0000", 1.0),
            ("0.0000", 0.0),
            # Six decimal places: the API documents up to 6 on output.
            ("0.123456", 0.123456),
            # Contract counts are fixed-point too, and are not integers.
            ("225451.47", 225451.47),
            ("4579.77", 4579.77),
        ],
    )
    def test_parses_fixed_point_strings(self, raw: str, expected: float) -> None:
        assert parse_decimal(raw) == pytest.approx(expected)

    def test_zero_is_not_confused_with_missing(self) -> None:
        """A real 0 must survive. `float(x or default)` turns it into the default.

        This is not hypothetical: it bit the fixture recorder, where a series with
        `fee_multiplier: 0` was dropped by exactly that idiom.
        """
        assert parse_decimal("0.0000") == 0.0
        assert parse_decimal("0.0000") is not None
        assert parse_decimal(0) == 0.0

    def test_missing_stays_missing(self) -> None:
        """Null must stay null rather than becoming 0.0 — they mean different things.

        A null price means "no quote"; 0.0 means "quoted at zero". Collapsing them would
        make a no-quote bar look like a certainty.
        """
        assert parse_decimal(None) is None
        assert parse_decimal("") is None

    def test_rejects_garbage_loudly(self) -> None:
        """Unparseable input raises rather than becoming None.

        Deliberate: None means "the exchange sent no value", so coercing malformed input
        to None would disguise a schema change as missing data and write silently wrong
        rows instead of stopping the run.
        """
        with pytest.raises(ValueError, match="not a valid fixed-point value"):
            parse_decimal("not-a-number")


class TestTimestamps:
    def test_iso_strings_from_cutoff(self) -> None:
        parsed = parse_ts("2026-10-05T00:00:00Z")
        assert parsed == datetime(2026, 10, 5, tzinfo=UTC)
        assert parsed.tzinfo is not None

    def test_fractional_seconds(self) -> None:
        parsed = parse_ts("2026-10-04T23:45:07.362426Z")
        assert parsed.microsecond == 362426

    def test_epoch_seconds_from_candles(self) -> None:
        """Candle `end_period_ts` is Unix seconds, unlike the ISO strings elsewhere."""
        assert parse_epoch(1791156660) == datetime.fromtimestamp(1791156660, tz=UTC)

    def test_epoch_round_trip(self) -> None:
        moment = datetime(2026, 10, 4, 23, 31, tzinfo=UTC)
        assert parse_epoch(to_epoch(moment)) == moment

    def test_naive_input_is_treated_as_utc(self) -> None:
        assert to_epoch(datetime(2026, 10, 4, 23, 31)) == to_epoch(
            datetime(2026, 10, 4, 23, 31, tzinfo=UTC)
        )


class TestFieldShapeTolerance:
    def test_pick_takes_the_first_present_spelling(self) -> None:
        assert pick({"close_dollars": "0.47"}, "close", "close_dollars") == "0.47"
        assert pick({"close": "0.47"}, "close", "close_dollars") == "0.47"
        assert pick({}, "close", "close_dollars") is None

    def test_pick_decimal_handles_a_real_zero(self) -> None:
        assert pick_decimal({"close_dollars": "0.0000"}, "close", "close_dollars") == 0.0

    def test_parse_ohlc_absorbs_both_tiers(
        self, candles_historical: dict, candles_live: dict
    ) -> None:
        """The two tiers spell the same values differently; normalising by *shape* means
        neither endpoint's naming leaks into storage."""
        hist = parse_ohlc(candles_historical["candlesticks"][0]["yes_bid"])
        live = parse_ohlc(candles_live["candlesticks"][0]["yes_bid"])
        assert hist == live
        assert hist["close"] == pytest.approx(0.46)

    def test_parse_ohlc_of_missing_block(self) -> None:
        assert all(v is None for v in parse_ohlc(None).values())


class TestRequire:
    def test_passes_when_present(self, cutoff_payload: dict) -> None:
        require(cutoff_payload, ("market_settled_ts",), context="cutoff")

    def test_fails_loudly_when_absent(self) -> None:
        """Missing *required* fields raise. Unknown extra fields only log.

        Asymmetric on purpose: a new field the exchange adds is harmless, but a field we
        depend on disappearing would otherwise produce silently wrong data.
        """
        with pytest.raises(MissingRequiredField, match="market_settled_ts"):
            require({"trades_created_ts": "x"}, ("market_settled_ts",), context="cutoff")
