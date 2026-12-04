"""Lookahead protection, tested both structurally and behaviourally.

The engine's claim is that a strategy cannot see the future. Three layers are checked:

1. ``BarState.history`` is truncated at the current bar.
2. A signal computed on bar *t* cannot fill on bar *t*.
3. The guard catches real leaks — verified against strategies written to cheat in three
   different ways, because a guard that has never caught anything is not known to work.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import polars as pl
import pytest

from pmkt.analysis.guard import (
    DEFAULT_FRACTIONS,
    corrupt_after,
    corruption_check,
    run_guards,
    summarise_guards,
    truncation_check,
)
from pmkt.backtest.engine import BacktestEngine, EngineConfig
from pmkt.data.loader import MarketData, PriceBasis
from pmkt.strategies.base import BarState, Position, Strategy, StrategyParams, Target

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)
N_BARS = 60


def _wave_bars(n: int = N_BARS) -> pl.DataFrame:
    """An oscillating price, so a mean-reverting strategy actually trades."""
    x = np.arange(n)
    mid = 0.5 + 0.18 * np.sin(x / 3.0)
    return pl.DataFrame(
        {
            "end_period_ts": [START + timedelta(minutes=int(i)) for i in x],
            "yes_bid_close": (mid - 0.01).round(4),
            "yes_ask_close": (mid + 0.01).round(4),
            "price_close": mid.round(4),
            "volume": np.full(n, 10_000.0),
            "open_interest": np.full(n, 50_000.0),
            "mid": mid.round(4),
            "spread": np.full(n, 0.02),
            "price": mid.round(4),
        }
    ).with_columns(pl.col("end_period_ts").dt.replace_time_zone("UTC"))


def _market() -> MarketData:
    return MarketData(
        ticker="WAVE",
        bars=_wave_bars(),
        interval_minutes=1,
        price_basis=PriceBasis.MID,
        open_time=START,
        close_time=START + timedelta(minutes=N_BARS - 1),
        settlement_ts=START + timedelta(minutes=N_BARS),
        result="yes",
        settlement_value=1.0,
        fee_type="quadratic",
        fee_multiplier=1.0,
    )


class _Cycler(Strategy):
    """Enters on its ``cheat`` column and exits a bar later, so it decides repeatedly.

    Deciding repeatedly matters: a strategy that enters once and holds gives a guard only
    one decision to compare, and a one-bar peek would have no opportunity to show up.
    """

    params_class = StrategyParams
    price_basis = PriceBasis.MID

    def columns(self) -> tuple[str, ...]:
        return ("price", "mid", "yes_bid_close", "yes_ask_close", "volume", "cheat")

    def on_bar(self, state: BarState) -> Target | None:
        if state.position.is_flat:
            if state.get("cheat") > 0.5:
                return Target(side="yes", contracts=50.0, reason="signal")
            return None
        if state.position.bars_held(state.i) >= 1:
            return Target.flat("cycle")
        return None


class Honest(_Cycler):
    """Uses only data at or before the current bar."""

    def prepare(self, market: MarketData) -> pl.DataFrame:
        return market.bars.with_columns(
            (pl.col("price") < pl.col("price").shift(1)).cast(pl.Float64)
            .fill_null(0.0)
            .alias("cheat")
        )


class ReadsLastBar(_Cycler):
    def prepare(self, market: MarketData) -> pl.DataFrame:
        return market.bars.with_columns(
            (pl.col("price").last() > pl.col("price").first())
            .cast(pl.Float64)
            .alias("cheat")
        )


class NormalisesOverWholeSeries(_Cycler):
    """The commonest real version of this bug: a global statistic computed in prepare."""

    def prepare(self, market: MarketData) -> pl.DataFrame:
        return market.bars.with_columns(
            (pl.col("price") < pl.col("price").mean()).cast(pl.Float64).alias("cheat")
        )


class PeeksOneBarAhead(_Cycler):
    def prepare(self, market: MarketData) -> pl.DataFrame:
        return market.bars.with_columns(
            (pl.col("price").shift(-1) > pl.col("price"))
            .cast(pl.Float64)
            .fill_null(0.0)
            .alias("cheat")
        )


def _factory(cls: type[Strategy]):
    return lambda: BacktestEngine(cls(), config=EngineConfig())


class TestStructuralProtection:
    def test_history_is_truncated_at_the_current_bar(self) -> None:
        arrays = {"price": np.arange(10, dtype=float)}
        state = BarState(
            arrays=arrays,
            timestamps=[START + timedelta(minutes=i) for i in range(10)],
            i=4,
            position=Position(),
            cash=1000.0,
            ticker="T",
        )
        history = state.history("price")
        assert len(history) == 5
        assert history[-1] == 4.0
        assert 5.0 not in history

    def test_history_at_bar_zero_is_one_element(self) -> None:
        state = BarState(
            arrays={"price": np.arange(10, dtype=float)},
            timestamps=[START + timedelta(minutes=i) for i in range(10)],
            i=0,
            position=Position(),
            cash=1000.0,
            ticker="T",
        )
        assert len(state.history("price")) == 1

    def test_zero_execution_delay_is_rejected(self) -> None:
        """Filling on the signal bar is lookahead by construction, so the config refuses
        it rather than leaving it to the strategy author to notice."""
        with pytest.raises(ValueError, match="lookahead"):
            EngineConfig(execution_delay_bars=0)

    def test_signal_fills_no_earlier_than_the_next_bar(self) -> None:
        result = BacktestEngine(Honest(), config=EngineConfig()).run_market(_market())
        bars = _wave_bars()
        signal_bars = [
            i for i, v in enumerate(Honest().prepare(_market())["cheat"].to_list()) if v > 0.5
        ]
        assert result.trades
        first_entry = result.trades[0].entry_ts
        assert first_entry > bars["end_period_ts"][signal_bars[0]]


class TestCorruption:
    def test_corruption_preserves_height_and_schema(self) -> None:
        bars = _wave_bars()
        corrupted = corrupt_after(bars, 30)
        assert corrupted.height == bars.height
        assert corrupted.schema == bars.schema

    def test_corruption_leaves_pre_split_data_untouched(self) -> None:
        bars = _wave_bars()
        corrupted = corrupt_after(bars, 30)
        assert corrupted.head(30).equals(bars.head(30))

    def test_corruption_changes_aggregates_not_just_order(self) -> None:
        """A shuffle alone preserves the mean exactly, so a strategy leaking through a
        whole-series mean would pass a shuffle-only check. This is the guard's teeth."""
        bars = _wave_bars()
        corrupted = corrupt_after(bars, 30)
        assert corrupted["price"].mean() != pytest.approx(bars["price"].mean())

    def test_corruption_keeps_bid_below_ask(self) -> None:
        """Corrupted data must stay structurally valid, or the engine rejects it as
        malformed and the check measures nothing."""
        corrupted = corrupt_after(_wave_bars(), 30)
        assert (corrupted["yes_bid_close"] <= corrupted["yes_ask_close"]).all()

    def test_corruption_keeps_prices_in_range(self) -> None:
        corrupted = corrupt_after(_wave_bars(), 30)
        for column in ("yes_bid_close", "yes_ask_close", "price"):
            assert corrupted[column].min() >= 0.0
            assert corrupted[column].max() <= 1.0

    def test_corruption_is_deterministic_for_a_seed(self) -> None:
        a = corrupt_after(_wave_bars(), 30, rng=np.random.default_rng(7))
        b = corrupt_after(_wave_bars(), 30, rng=np.random.default_rng(7))
        assert a.equals(b)


class TestGuardVerdicts:
    def test_honest_strategy_passes(self) -> None:
        summary = summarise_guards(run_guards(_factory(Honest), [_market()]))
        assert summary["verdict"] == "pass"
        assert summary["trades_compared"] > 0

    @pytest.mark.parametrize(
        "cheat", [ReadsLastBar, NormalisesOverWholeSeries, PeeksOneBarAhead]
    )
    def test_each_kind_of_leak_is_caught(self, cheat: type[Strategy]) -> None:
        summary = summarise_guards(run_guards(_factory(cheat), [_market()]))
        assert summary["verdict"] == "fail", f"{cheat.__name__} went undetected"
        assert summary["failures"]

    def test_one_bar_peek_needs_the_boundary_bar(self) -> None:
        """Documents *why* several split fractions are used.

        A one-bar peek alters only the decision on the bar before the split, so a single
        split point may miss it entirely depending on whether the strategy was deciding
        there. More fractions, more chances.
        """
        assert len(DEFAULT_FRACTIONS) >= 2
        caught = [
            not corruption_check(
                _factory(PeeksOneBarAhead), _market(), fraction=f
            ).passed
            for f in DEFAULT_FRACTIONS
        ]
        assert any(caught)

    def test_short_market_is_skipped_not_passed(self) -> None:
        """A check with nothing to compare must not report success.

        Reporting "pass" on a market too short to check would be the most dangerous
        possible output: a green light backed by no evidence.
        """
        market = _market()
        market.bars = market.bars.head(4)
        result = truncation_check(_factory(Honest), market)
        assert result.skipped is not None
        assert summarise_guards([result])["verdict"] == "inconclusive"

    def test_verdict_is_inconclusive_when_nothing_was_compared(self) -> None:
        summary = summarise_guards([])
        assert summary["verdict"] == "inconclusive"
        assert summary["passed"] is False


class TestRegisteredStrategies:
    """The shipped strategies must themselves pass the guard."""

    @pytest.mark.parametrize(
        "name", ["bollinger_mean_reversion", "bollinger_breakout", "buy_and_hold"]
    )
    def test_starter_strategies_do_not_leak(self, name: str) -> None:
        from pmkt.strategies.registry import get_strategy

        cls = get_strategy(name)
        params = {"window": 6, "sigma": 1.0, "size": 50.0} if "bollinger" in name else {}
        summary = summarise_guards(
            run_guards(lambda: BacktestEngine(cls(params)), [_market()])
        )
        assert summary["verdict"] in ("pass", "inconclusive")
        assert not summary["failures"]
