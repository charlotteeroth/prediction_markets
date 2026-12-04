"""Buy-and-hold-to-settlement baseline.

This is the sanity check that makes every other result interpretable. It buys one side
once, early in the market's life, and holds to settlement. Aggregated **by price bucket**
it answers the question every prediction-market strategy is implicitly betting against:
*are prices at a given level calibrated?*

If contracts bought at 0.10 settle YES about 10% of the time, the market is calibrated and
there is no edge in simply holding; a systematic gap at some price level is a real edge and
also the first thing a more complex strategy will accidentally pick up. Run this first, read
the per-price-bucket breakdown, and judge everything else against it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pmkt.backtest.execution import Side
from pmkt.data.loader import MarketData, PriceBasis
from pmkt.features.indicators import time_to_expiry_minutes
from pmkt.strategies.base import BarState, GuardParams, Strategy, Target
from pmkt.strategies.registry import register


@dataclass
class BuyAndHoldParams(GuardParams):
    """Parameters for the baseline."""

    #: Which side to buy.
    side: str = "yes"
    #: Enter on the first bar with at least this many minutes left before close. Entering
    #: at the very start avoids the convergence that dominates the final minutes.
    enter_with_minutes_left: float | None = None
    #: Only enter when the price sits in ``[min_price, max_price]``, so a run can target a
    #: single price bucket (e.g. just the 0-10c tail).
    min_price: float = 0.0
    max_price: float = 1.0

    def __post_init__(self) -> None:
        # The baseline must reach settlement, so the expiry guards are off by default.
        if self.force_exit_within_minutes == 1.0:
            self.force_exit_within_minutes = None
        if self.no_entry_within_minutes == 2.0:
            self.no_entry_within_minutes = 0.0


@register
class BuyAndHoldToSettlement(Strategy):
    """Buy once and hold to settlement."""

    name = "buy_and_hold"
    params_class = BuyAndHoldParams
    price_basis = PriceBasis.MID

    params: BuyAndHoldParams

    def prepare(self, market: MarketData) -> pl.DataFrame:
        bars = market.bars
        if market.close_time is not None and "minutes_to_close" not in bars.columns:
            bars = bars.with_columns(
                time_to_expiry_minutes(market.close_time).alias("minutes_to_close")
            )
        return bars

    def on_bar(self, state: BarState) -> Target | None:
        p = self.params

        # Already holding: do nothing at all, so the position rides into settlement.
        if not state.position.is_flat:
            return None

        # Only ever enter once: a later bar must not re-enter after settlement logic ran.
        if state.i > 0 and p.enter_with_minutes_left is None:
            return None

        if p.enter_with_minutes_left is not None:
            mtc = state.minutes_to_close
            if np.isnan(mtc) or mtc > p.enter_with_minutes_left:
                return None

        price = state.price
        if np.isnan(price) or not (p.min_price <= price <= p.max_price):
            return None
        if p.entry_blocked(state) is not None:
            return None

        side = Side(p.side)
        return Target(side, p.size, f"buy_and_hold_{p.side}")
