"""The README's "Adding a strategy" example, executed.

Documentation that does not run is documentation that rots. The block below is a verbatim
copy of the README's example, imports included, so if the base class, the parameter
dataclass or the feature helpers change shape, this fails and the README gets fixed
alongside the code.

Keep this in sync by copying the README block, not by editing it here.

The file deliberately carries two import blocks — the harness's and the example's own — so
import sorting is disabled rather than merging them and losing the verbatim property.
"""

# ruff: noqa: I001

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import numpy as np
import pytest

from pmkt.analysis.guard import run_guards, summarise_guards
from pmkt.backtest.engine import BacktestEngine
from pmkt.strategies.registry import get_strategy

# --- begin verbatim README example -------------------------------------------------

from dataclasses import dataclass

import polars as pl

from pmkt.data.loader import MarketData, PriceBasis
from pmkt.features.indicators import add_features, sma
from pmkt.strategies.base import BarState, GuardParams, Strategy, Target
from pmkt.strategies.registry import register


@dataclass
class MyParams(GuardParams):          # GuardParams adds stops and expiry guards
    window: int = 10
    threshold: float = 0.05


@register
class MyStrategy(Strategy):
    """One-line description — this shows up in the dashboard."""

    name = "my_strategy"              # how configs refer to it
    params_class = MyParams
    price_basis = PriceBasis.MID      # which price series the loader should build
    required_columns = ("price", "mid", "yes_bid_close", "yes_ask_close", "volume", "sma")

    def prepare(self, market: MarketData) -> pl.DataFrame:
        """Add features once, before the bar loop.

        Use only backwards-looking expressions. A whole-series aggregate such as
        `pl.col("price").mean()` leaks the future into every bar — the guard catches it,
        but it is easier not to write it.
        """
        return add_features(
            market.bars,
            [sma("price", self.params.window).alias("sma")],
            close_time=market.close_time,   # enables the expiry guards
        )

    def on_bar(self, state: BarState) -> Target | None:
        """Return the position wanted *after* the next executable bar, or None to hold."""
        if (guard := self.params.guard_exit(state)) is not None:
            return guard                               # stops, take-profits, expiry exits
        if not state.position.is_flat:
            return None
        if self.params.entry_blocked(state) is not None:
            return None                                # spread too wide, no quote, too late
        if state["price"] < state["sma"] - self.params.threshold:
            return Target(side="yes", contracts=self.params.size, reason="below sma")
        return None
# --- end verbatim README example ---------------------------------------------------

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def market() -> MarketData:
    """An oscillating market, so the example strategy has something to react to."""
    n = 60
    x = np.arange(n)
    mid = 0.5 + 0.18 * np.sin(x / 4.0)
    bars = pl.DataFrame(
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
    return MarketData(
        ticker="README-EXAMPLE",
        bars=bars,
        interval_minutes=1,
        price_basis=PriceBasis.MID,
        open_time=START,
        close_time=START + timedelta(minutes=n - 1),
        settlement_ts=START + timedelta(minutes=n),
        result="yes",
        settlement_value=1.0,
        fee_type="quadratic",
        fee_multiplier=1.0,
    )


def test_example_registers_itself() -> None:
    assert get_strategy("my_strategy") is MyStrategy


def test_example_declares_what_the_loader_must_build() -> None:
    assert MyStrategy.price_basis is PriceBasis.MID
    assert "sma" in MyStrategy.required_columns


def test_example_prepares_the_feature_it_reads(market: MarketData) -> None:
    prepared = MyStrategy(MyParams(window=5)).prepare(market)
    assert "sma" in prepared.columns
    assert prepared["sma"].drop_nulls().len() > 0
    # close_time was passed, so the expiry guards have something to work with.
    assert "minutes_to_close" in prepared.columns


def test_example_runs_and_trades(market: MarketData) -> None:
    result = BacktestEngine(
        MyStrategy(MyParams(window=5, threshold=0.005, size=50.0))
    ).run_market(market)
    assert result.error is None
    assert result.trades, "the example should take at least one trade on an oscillating market"


def test_example_does_not_look_ahead(market: MarketData) -> None:
    """The example is what people copy, so it had better be clean."""
    summary = summarise_guards(
        run_guards(
            lambda: BacktestEngine(MyStrategy(MyParams(window=5, threshold=0.005, size=50.0))),
            [market],
        )
    )
    assert summary["verdict"] == "pass"
