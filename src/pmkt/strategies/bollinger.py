"""Bollinger-band strategies: mean reversion and its momentum counterpart.

Both can compute bands in **log-odds** space. That matters here more than in most markets:
prices are probabilities bounded in [0, 1], and price-space bands routinely run outside
that range near the tails. Measured on real KXBTC15M data, 2-sigma price-space bands left
[0, 1] on 10 of ~11 valid bars, while log-odds bands stayed strictly inside.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl

from pmkt.backtest.execution import Side
from pmkt.data.loader import MarketData, PriceBasis
from pmkt.features.indicators import bollinger, time_to_expiry_minutes
from pmkt.strategies.base import BarState, GuardParams, Strategy, Target
from pmkt.strategies.registry import register


@dataclass
class BollingerParams(GuardParams):
    """Parameters for the Bollinger strategies."""

    #: Lookback for the moving average and standard deviation, in bars.
    window: int = 20
    #: Band width in standard deviations.
    sigma: float = 2.0
    #: Fit the bands on log-odds rather than price.
    in_log_odds: bool = False
    #: Require the price to be this far beyond the band before acting (dollars).
    #: A small buffer avoids reacting to a one-tick touch.
    band_buffer: float = 0.0


@register
class BollingerMeanReversion(Strategy):
    """Fade band touches, exit at the middle band.

    A touch of the lower band is read as the YES contract being cheap relative to its
    recent distribution, so the strategy buys YES; a touch of the upper band means YES is
    rich, so it buys NO (which is how a short is expressed on Kalshi). Either way the exit
    is the middle band, plus the shared stop / take-profit / time-to-expiry guards.
    """

    name = "bollinger_mean_reversion"
    params_class = BollingerParams
    price_basis = PriceBasis.MID
    required_columns = ("bb_mid", "bb_upper", "bb_lower", "bb_width", "bb_pct")

    params: BollingerParams

    def prepare(self, market: MarketData) -> pl.DataFrame:
        p = self.params
        bars = market.bars.with_columns(
            bollinger(
                "price",
                window=p.window,
                sigma=p.sigma,
                in_log_odds=p.in_log_odds,
                prefix="bb",
            )
        )
        if market.close_time is not None:
            bars = bars.with_columns(
                time_to_expiry_minutes(market.close_time).alias("minutes_to_close")
            )
        return bars

    def on_bar(self, state: BarState) -> Target | None:
        p = self.params

        guard = p.guard_exit(state)
        if guard is not None:
            return guard

        price = state.price
        mid = state.get("bb_mid")
        upper = state.get("bb_upper")
        lower = state.get("bb_lower")
        if np.isnan(price) or np.isnan(mid) or np.isnan(upper) or np.isnan(lower):
            return None

        pos = state.position

        # In a position: exit when price has reverted through the middle band.
        if not pos.is_flat:
            reverted = (
                (pos.side is Side.YES and price >= mid)
                or (pos.side is Side.NO and price <= mid)
            )
            return Target.flat("reverted_to_mid") if reverted else None

        if p.entry_blocked(state) is not None:
            return None

        if price <= lower - p.band_buffer:
            return Target(Side.YES, p.size, "lower_band_touch")
        if price >= upper + p.band_buffer:
            return Target(Side.NO, p.size, "upper_band_touch")
        return None


@register
class BollingerBreakout(Strategy):
    """Trade band breaks as momentum: the mirror image of the mean-reversion variant.

    A break above the upper band buys YES, a break below the lower band buys NO. The exit
    is a return to the middle band, which acts as a trailing stop since the band tracks the
    moving average.
    """

    name = "bollinger_breakout"
    params_class = BollingerParams
    price_basis = PriceBasis.MID
    required_columns = ("bb_mid", "bb_upper", "bb_lower", "bb_width", "bb_pct")

    params: BollingerParams

    def prepare(self, market: MarketData) -> pl.DataFrame:
        return BollingerMeanReversion.prepare(self, market)  # identical features

    def on_bar(self, state: BarState) -> Target | None:
        p = self.params

        guard = p.guard_exit(state)
        if guard is not None:
            return guard

        price = state.price
        mid = state.get("bb_mid")
        upper = state.get("bb_upper")
        lower = state.get("bb_lower")
        if np.isnan(price) or np.isnan(mid) or np.isnan(upper) or np.isnan(lower):
            return None

        pos = state.position
        if not pos.is_flat:
            # Momentum has faded once price is back through the mean.
            faded = (
                (pos.side is Side.YES and price <= mid)
                or (pos.side is Side.NO and price >= mid)
            )
            return Target.flat("momentum_faded") if faded else None

        if p.entry_blocked(state) is not None:
            return None

        if price >= upper + p.band_buffer:
            return Target(Side.YES, p.size, "upper_band_break")
        if price <= lower - p.band_buffer:
            return Target(Side.NO, p.size, "lower_band_break")
        return None
