"""Tier routing — the behaviour most likely to produce quietly incomplete backfills.

Three rules are pinned here, all of them established by observing the live API rather than
by reading the spec:

1. Candlesticks route by the **market's settlement time**, not by the candle's timestamp,
   so a candle window is never split across tiers.
2. Trades route by each trade's **own fill time**, so a trade window spanning the cutoff
   must be split and both halves fetched.
3. The boundary is **soft** — the cutoff picks which tier to try first, and callers fall
   back on 404.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from pmkt.kalshi.cutoff import Cutoff, Tier

BEFORE = datetime(2026, 9, 1, tzinfo=UTC)
AFTER = datetime(2026, 11, 1, tzinfo=UTC)


class TestCutoffParsing:
    def test_reads_iso_strings(self, cutoff: Cutoff) -> None:
        """Cutoffs arrive as ISO-8601 strings, unlike every timestamp *parameter*, which
        is Unix seconds. Mixing the two up is an easy and silent mistake."""
        assert cutoff.market_settled_ts == datetime(2026, 10, 5, tzinfo=UTC)
        assert cutoff.trades_created_ts == datetime(2026, 10, 5, tzinfo=UTC)
        assert cutoff.orders_updated_ts == datetime(2026, 11, 20, tzinfo=UTC)

    def test_data_types_have_independent_cutoffs(self, cutoff: Cutoff) -> None:
        """Orders sit six weeks later than markets in this recording, so a single global
        cutoff would route order data to the wrong tier."""
        assert cutoff.orders_updated_ts > cutoff.market_settled_ts

    def test_log_dict_is_flat_and_serialisable(self, cutoff: Cutoff) -> None:
        logged = cutoff.to_log_dict()
        assert logged["cutoff_market_settled_ts"] == "2026-10-05T00:00:00+00:00"
        assert all(v is None or isinstance(v, str) for v in logged.values())


class TestMarketAndCandleRouting:
    def test_settled_before_cutoff_is_historical(self, cutoff: Cutoff) -> None:
        assert cutoff.market_tier(BEFORE) is Tier.HISTORICAL

    def test_settled_after_cutoff_is_live(self, cutoff: Cutoff) -> None:
        assert cutoff.market_tier(AFTER) is Tier.LIVE

    def test_unsettled_market_is_live(self, cutoff: Cutoff) -> None:
        """An open market has no settlement time and cannot be in the historical tier."""
        assert cutoff.market_tier(None) is Tier.LIVE

    def test_naive_settlement_is_treated_as_utc(self, cutoff: Cutoff) -> None:
        """Rather than raising on a naive datetime: the API is UTC throughout, and a
        TypeError deep in a backfill is a worse outcome than an assumed zone."""
        assert cutoff.market_tier(datetime(2026, 9, 1)) is Tier.HISTORICAL

    def test_exactly_at_cutoff_is_live(self, cutoff: Cutoff) -> None:
        """The comparison is strict, so the boundary instant routes live. With a soft
        boundary and 404 fallback, picking either side is safe; this pins which."""
        assert cutoff.market_tier(cutoff.market_settled_ts) is Tier.LIVE

    def test_candles_follow_their_market(self, cutoff: Cutoff, settled_market: dict) -> None:
        """A market settled in October routes historical for *all* its candles, including
        ones whose own timestamps fall either side of the cutoff."""
        from pmkt.kalshi.parse import parse_ts

        settlement = parse_ts(settled_market["settlement_ts"])
        assert cutoff.candle_tier(settlement) == cutoff.market_tier(settlement)

    def test_candle_tier_is_independent_of_the_requested_window(self, cutoff: Cutoff) -> None:
        """The decisive property: no window argument is involved, so no candle request
        ever needs splitting at the cutoff."""
        assert cutoff.candle_tier(BEFORE) is Tier.HISTORICAL
        assert cutoff.candle_tier(AFTER) is Tier.LIVE


class TestTradeWindowSplitting:
    def test_window_entirely_before_cutoff(self, cutoff: Cutoff) -> None:
        windows = cutoff.trade_windows(BEFORE, BEFORE + timedelta(days=1))
        assert [w[0] for w in windows] == [Tier.HISTORICAL]

    def test_window_entirely_after_cutoff(self, cutoff: Cutoff) -> None:
        windows = cutoff.trade_windows(AFTER, AFTER + timedelta(days=1))
        assert [w[0] for w in windows] == [Tier.LIVE]

    def test_straddling_window_is_split_at_the_boundary(self, cutoff: Cutoff) -> None:
        """Unlike candles, trades genuinely straddle: this is the asymmetry between the
        two endpoints, and missing it silently loses every trade on one side."""
        windows = cutoff.trade_windows(BEFORE, AFTER)
        assert [w[0] for w in windows] == [Tier.HISTORICAL, Tier.LIVE]
        assert windows[0] == (Tier.HISTORICAL, BEFORE, cutoff.trades_created_ts)
        assert windows[1] == (Tier.LIVE, cutoff.trades_created_ts, AFTER)

    def test_split_windows_are_contiguous_and_cover_the_request(self, cutoff: Cutoff) -> None:
        """No gap and no overlap: a gap loses trades, an overlap double-counts volume."""
        windows = cutoff.trade_windows(BEFORE, AFTER)
        assert windows[0][2] == windows[1][1]
        assert windows[0][1] == BEFORE
        assert windows[-1][2] == AFTER

    def test_degenerate_zero_length_window(self, cutoff: Cutoff) -> None:
        boundary = cutoff.trades_created_ts
        windows = cutoff.trade_windows(boundary, boundary)
        assert len(windows) == 1

    def test_reversed_window_raises(self, cutoff: Cutoff) -> None:
        with pytest.raises(ValueError, match="after end"):
            cutoff.trade_windows(AFTER, BEFORE)


def test_cutoff_is_never_hardcoded() -> None:
    """A Cutoff can only be built from a response or explicit values.

    The cutoffs advance over time, so a constant baked into the code would route correctly
    on the day it was written and wrongly from then on.
    """
    payload = {
        "market_settled_ts": "2027-01-01T00:00:00Z",
        "trades_created_ts": "2027-01-01T00:00:00Z",
        "orders_updated_ts": "2027-01-01T00:00:00Z",
    }
    moved = Cutoff.from_response(payload)
    assert moved.market_settled_ts.year == 2027
    assert moved.market_tier(datetime(2026, 12, 1, tzinfo=UTC)) is Tier.HISTORICAL
