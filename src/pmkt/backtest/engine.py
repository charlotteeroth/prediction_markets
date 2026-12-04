"""The backtest engine.

**Event-driven, one bar at a time, strictly in time order.** Chosen over a vectorised
engine because almost everything this framework needs is path-dependent: a shared capital
pool across markets, per-market position caps, fills limited by the bar's own volume,
spread gating, time-to-expiry guards and settlement. Expressing that vectorised would be
unreadable, and unreadable is where lookahead bugs hide. Features are still vectorised in
``Strategy.prepare``; only the position logic is looped, over NumPy arrays.

**The no-lookahead rule is enforced in one place, here.** For each bar ``t``:

1. The strategy sees :class:`~pmkt.strategies.base.BarState` for bar ``t``, whose history
   arrays are truncated at ``t``.
2. The target it returns is queued, and executed at bar ``t + 1`` against bar ``t + 1``'s
   quotes and volume.

A strategy cannot shorten that delay, because it never touches the fill path. Settlement
is applied only after the final bar, and the settlement value is never on ``BarState``.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import polars as pl

from pmkt.backtest.execution import ExecutionConfig, ExecutionModel, Side, TickGrid
from pmkt.backtest.fees import FeeModel, KalshiQuadraticFees
from pmkt.data.loader import MarketData
from pmkt.features.indicators import time_to_expiry_minutes, to_numpy
from pmkt.strategies.base import BarState, Position, Strategy, Target

log = logging.getLogger(__name__)


@dataclass
class TradeRecord:
    """One completed round trip, for the trade log."""

    ticker: str
    side: str
    contracts: float
    entry_ts: datetime | None
    exit_ts: datetime | None
    entry_price: float
    exit_price: float
    entry_fee: float
    exit_fee: float
    gross_pnl: float
    fees: float
    net_pnl: float
    holding_bars: int
    holding_minutes: float
    exit_reason: str
    entry_spread: float
    exit_spread: float
    entry_mid: float
    minutes_to_close_at_entry: float
    settled: bool
    series_ticker: str | None = None
    settlement_value: float | None = None
    is_scalar: bool = False

    def to_dict(self) -> dict[str, Any]:
        return self.__dict__.copy()


@dataclass
class MarketResult:
    """Per-market backtest output."""

    ticker: str
    trades: list[TradeRecord] = field(default_factory=list)
    equity: pl.DataFrame | None = None
    bars: int = 0
    blocked: dict[str, int] = field(default_factory=dict)
    error: str | None = None

    @property
    def net_pnl(self) -> float:
        return float(sum(t.net_pnl for t in self.trades))

    @property
    def gross_pnl(self) -> float:
        return float(sum(t.gross_pnl for t in self.trades))

    @property
    def fees(self) -> float:
        return float(sum(t.fees for t in self.trades))


@dataclass(frozen=True)
class EngineConfig:
    """Engine-level constraints."""

    #: Starting capital for the shared pool, in dollars.
    initial_capital: float = 10_000.0
    #: Maximum contracts held in any one market.
    max_contracts_per_market: float = 1_000.0
    #: Maximum number of markets held simultaneously (portfolio runs only).
    max_concurrent_markets: int = 10
    #: Refuse an entry whose cost would exceed this fraction of current capital.
    max_capital_fraction_per_trade: float = 0.25
    #: Let positions settle at expiry instead of being force-closed on the last bar.
    settle_at_expiry: bool = True
    #: Bars of delay between signal and execution. 1 is the no-lookahead minimum.
    execution_delay_bars: int = 1

    def __post_init__(self) -> None:
        if self.execution_delay_bars < 1:
            raise ValueError(
                "execution_delay_bars must be >= 1: trading on the same bar a signal is "
                "computed is lookahead"
            )


class BacktestEngine:
    """Runs one strategy over one or many markets."""

    def __init__(
        self,
        strategy: Strategy,
        *,
        config: EngineConfig | None = None,
        execution: ExecutionConfig | None = None,
        fee_model: FeeModel | None = None,
    ):
        self.strategy = strategy
        self.config = config or EngineConfig()
        self.execution_config = execution or ExecutionConfig()
        self.fee_model_override = fee_model

    # -- per market ----------------------------------------------------------------

    def run_market(self, market: MarketData, *, capital: float | None = None) -> MarketResult:
        """Backtest one market. ``capital`` defaults to the configured initial capital."""
        result = MarketResult(ticker=market.ticker)
        bars = self.strategy.prepare(market)
        self.strategy.validate_prepared(bars)

        if "minutes_to_close" not in bars.columns and market.close_time is not None:
            bars = bars.with_columns(
                time_to_expiry_minutes(market.close_time).alias("minutes_to_close")
            )
        if bars.height < 2:
            result.error = "fewer than 2 bars; nothing to execute"
            result.bars = bars.height
            return result

        bars = bars.sort("end_period_ts")
        result.bars = bars.height

        arrays = to_numpy(bars, list(self.strategy.columns()))
        # A list of timezone-aware datetimes, not `.to_numpy()`. numpy would give
        # `datetime64`, which silently drops the UTC offset, so trade-log timestamps would
        # not compare against market metadata (close_time, settlement_ts) or round-trip
        # through Parquet with the same dtype as every other table. The loop only indexes
        # and takes len() of this, so a list costs nothing.
        timestamps: list[datetime] = bars["end_period_ts"].to_list()

        fees = self.fee_model_override or KalshiQuadraticFees.for_market(
            fee_type=market.fee_type, fee_multiplier=market.fee_multiplier
        )
        execution = ExecutionModel(
            self.execution_config, grid=TickGrid.from_json(market.price_ranges)
        )
        meta = {
            "close_time": market.close_time,
            "fee_type": market.fee_type,
            "fee_multiplier": market.fee_multiplier,
            "interval_minutes": market.interval_minutes,
        }

        cash = self.config.initial_capital if capital is None else capital
        position = Position()
        pending: Target | None = None
        pending_from_bar: int | None = None
        equity_rows: list[dict[str, Any]] = []
        blocked: dict[str, int] = {}

        n = bars.height
        for i in range(n):
            bid, ask = arrays["yes_bid_close"][i], arrays["yes_ask_close"][i]
            volume = arrays["volume"][i]

            # 1. Execute the target queued on an earlier bar, against THIS bar's prices.
            ready = (
                pending is not None
                and pending_from_bar is not None
                and i - pending_from_bar >= self.config.execution_delay_bars
            )
            if ready:
                position, cash, trade, reason = self._apply_target(
                    pending,
                    position=position,
                    cash=cash,
                    market=market,
                    execution=execution,
                    fees=fees,
                    bid=bid,
                    ask=ask,
                    volume=volume,
                    ts=timestamps[i],
                    bar=i,
                    arrays=arrays,
                )
                if trade is not None:
                    result.trades.append(trade)
                if reason and reason != "ok":
                    blocked[reason] = blocked.get(reason, 0) + 1
                pending = None
                pending_from_bar = None

            # 2. Ask the strategy for a target, using only data up to and including bar i.
            state = BarState(
                arrays=arrays,
                timestamps=timestamps,
                i=i,
                position=position,
                cash=cash,
                ticker=market.ticker,
                meta=meta,
            )
            if i < n - 1:  # nothing queued on the last bar could ever execute
                target = self.strategy.on_bar(state)
                if target is not None:
                    pending = target
                    pending_from_bar = i

            equity_rows.append(
                {
                    "ts": timestamps[i],
                    "bar": i,
                    "cash": cash,
                    "contracts": position.contracts,
                    "side": position.side.value if position.side else None,
                    "unrealised": position.unrealised(yes_bid=bid, yes_ask=ask),
                    "equity": cash + position.unrealised(yes_bid=bid, yes_ask=ask),
                    "price": arrays["price"][i],
                }
            )

        # 3. Settlement or final liquidation, after every bar has been seen.
        if not position.is_flat:
            trade, cash = self._close_at_end(
                position=position,
                cash=cash,
                market=market,
                fees=fees,
                execution=execution,
                arrays=arrays,
                timestamps=timestamps,
            )
            if trade is not None:
                result.trades.append(trade)
            if equity_rows:
                equity_rows[-1]["cash"] = cash
                equity_rows[-1]["contracts"] = 0.0
                equity_rows[-1]["unrealised"] = 0.0
                equity_rows[-1]["equity"] = cash

        result.equity = pl.DataFrame(equity_rows) if equity_rows else None
        result.blocked = blocked
        return result

    # -- order application -----------------------------------------------------------

    def _apply_target(
        self,
        target: Target,
        *,
        position: Position,
        cash: float,
        market: MarketData,
        execution: ExecutionModel,
        fees: FeeModel,
        bid: float,
        ask: float,
        volume: float,
        ts: Any,
        bar: int,
        arrays: dict[str, np.ndarray],
    ) -> tuple[Position, float, TradeRecord | None, str]:
        """Move toward ``target``, returning the new position, cash and any closed trade."""
        # Closing or flipping: exit the existing position first.
        if not position.is_flat and (target.is_flat or target.side is not position.side):
            fill = execution.execute(
                side=position.side,  # type: ignore[arg-type]
                contracts=position.contracts,
                opening=False,
                yes_bid=bid,
                yes_ask=ask,
                volume=volume,
            )
            if not fill.is_filled:
                return position, cash, None, fill.reason
            exit_fee = fees.fee(count=fill.filled, price=fill.price)
            gross = (fill.price - position.avg_price) * fill.filled
            entry_fee_share = (
                position.entry_fee_paid * (fill.filled / position.contracts)
                if position.contracts
                else 0.0
            )
            cash += gross - exit_fee
            trade = TradeRecord(
                ticker=market.ticker,
                side=position.side.value,  # type: ignore[union-attr]
                contracts=fill.filled,
                entry_ts=position.entry_ts,
                exit_ts=ts,
                entry_price=position.avg_price,
                exit_price=fill.price,
                entry_fee=entry_fee_share,
                exit_fee=exit_fee,
                gross_pnl=gross,
                fees=entry_fee_share + exit_fee,
                net_pnl=gross - entry_fee_share - exit_fee,
                holding_bars=position.bars_held(bar),
                holding_minutes=position.bars_held(bar) * market.interval_minutes,
                exit_reason=target.reason or "target_change",
                entry_spread=_safe(arrays.get("spread"), position.entry_bar),
                exit_spread=float(ask - bid) if _finite(ask) and _finite(bid) else math.nan,
                entry_mid=_safe(arrays.get("mid"), position.entry_bar),
                minutes_to_close_at_entry=_safe(
                    arrays.get("minutes_to_close"), position.entry_bar
                ),
                settled=False,
                series_ticker=market.series_ticker,
            )
            remaining = position.contracts - fill.filled
            position = (
                Position()
                if remaining <= 0
                else Position(
                    side=position.side,
                    contracts=remaining,
                    avg_price=position.avg_price,
                    entry_ts=position.entry_ts,
                    entry_bar=position.entry_bar,
                    entry_fee_paid=position.entry_fee_paid - entry_fee_share,
                )
            )
            if target.is_flat:
                return position, cash, trade, "ok"
            # Fall through to open the new side on the same bar.
            pending_trade = trade
        else:
            pending_trade = None

        if target.is_flat or target.side is None:
            return position, cash, pending_trade, "ok"

        # Opening or adding.
        want = min(target.contracts, self.config.max_contracts_per_market)
        delta = want - (position.contracts if position.side is target.side else 0.0)
        if delta <= 0:
            return position, cash, pending_trade, "ok"

        price_estimate = execution.buy_price(target.side, yes_bid=bid, yes_ask=ask)
        if price_estimate is None or not _finite(price_estimate):
            return position, cash, pending_trade, "no_price"
        affordable = self._affordable(delta, price_estimate, cash)
        if affordable <= 0:
            return position, cash, pending_trade, "insufficient_capital"

        fill = execution.execute(
            side=target.side,
            contracts=affordable,
            opening=not target.urgent,
            yes_bid=bid,
            yes_ask=ask,
            volume=volume,
        )
        if not fill.is_filled:
            return position, cash, pending_trade, fill.reason

        entry_fee = fees.fee(count=fill.filled, price=fill.price)
        cash -= entry_fee
        total = position.contracts + fill.filled if position.side is target.side else fill.filled
        prior = position.contracts if position.side is target.side else 0.0
        avg = (
            (position.avg_price * prior + fill.price * fill.filled) / total if total else fill.price
        )
        position = Position(
            side=target.side,
            contracts=total,
            avg_price=avg,
            entry_ts=position.entry_ts if prior else ts,
            entry_bar=position.entry_bar if prior else bar,
            entry_fee_paid=(position.entry_fee_paid if prior else 0.0) + entry_fee,
        )
        return position, cash, pending_trade, fill.reason

    def _affordable(self, contracts: float, price: float, cash: float) -> float:
        """Cap an order by the capital constraint, in fractional contracts."""
        budget = cash * self.config.max_capital_fraction_per_trade
        budget = min(budget, cash)
        if price <= 0:
            return contracts
        max_by_cash = budget / price
        return math.floor(round(min(contracts, max_by_cash) * 100, 6)) / 100.0

    def _close_at_end(
        self,
        *,
        position: Position,
        cash: float,
        market: MarketData,
        fees: FeeModel,
        execution: ExecutionModel,
        arrays: dict[str, np.ndarray],
        timestamps: list[datetime],
    ) -> tuple[TradeRecord | None, float]:
        """Settle at expiry, or liquidate on the last bar.

        Settlement uses ``settlement_value_dollars`` when the exchange published it, since
        scalar markets pay out between 0 and 1. YES receives the settlement value; NO
        receives ``1 - settlement_value``. This is applied **after** the bar loop, so the
        outcome was never visible to the strategy.
        """
        last = len(timestamps) - 1
        payout = market.settled_payout
        if self.config.settle_at_expiry and payout is not None:
            exit_price = payout if position.side is Side.YES else 1.0 - payout
            gross = (exit_price - position.avg_price) * position.contracts
            entry_fee = position.entry_fee_paid
            cash += gross
            return (
                TradeRecord(
                    ticker=market.ticker,
                    side=position.side.value,  # type: ignore[union-attr]
                    contracts=position.contracts,
                    entry_ts=position.entry_ts,
                    exit_ts=market.settlement_ts or timestamps[last],
                    entry_price=position.avg_price,
                    exit_price=exit_price,
                    entry_fee=entry_fee,
                    # Settlement fees are zero for plain yes/no determinations.
                    exit_fee=0.0,
                    gross_pnl=gross,
                    fees=entry_fee,
                    net_pnl=gross - entry_fee,
                    holding_bars=position.bars_held(last),
                    holding_minutes=position.bars_held(last) * market.interval_minutes,
                    exit_reason="settled",
                    entry_spread=_safe(arrays.get("spread"), position.entry_bar),
                    exit_spread=0.0,
                    entry_mid=_safe(arrays.get("mid"), position.entry_bar),
                    minutes_to_close_at_entry=_safe(
                        arrays.get("minutes_to_close"), position.entry_bar
                    ),
                    settled=True,
                    series_ticker=market.series_ticker,
                    settlement_value=payout,
                    is_scalar=market.is_scalar,
                ),
                cash,
            )

        bid, ask = arrays["yes_bid_close"][last], arrays["yes_ask_close"][last]
        price = execution.sell_price(position.side, yes_bid=bid, yes_ask=ask)  # type: ignore[arg-type]
        if price is None or not _finite(price):
            log.warning(
                "%s: could not liquidate %.2f contract(s) on the last bar (no quote)",
                market.ticker,
                position.contracts,
            )
            return None, cash
        exit_fee = fees.fee(count=position.contracts, price=price)
        gross = (price - position.avg_price) * position.contracts
        entry_fee = position.entry_fee_paid
        cash += gross - exit_fee
        return (
            TradeRecord(
                ticker=market.ticker,
                side=position.side.value,  # type: ignore[union-attr]
                contracts=position.contracts,
                entry_ts=position.entry_ts,
                exit_ts=timestamps[last],
                entry_price=position.avg_price,
                exit_price=price,
                entry_fee=entry_fee,
                exit_fee=exit_fee,
                gross_pnl=gross,
                fees=entry_fee + exit_fee,
                net_pnl=gross - entry_fee - exit_fee,
                holding_bars=position.bars_held(last),
                holding_minutes=position.bars_held(last) * market.interval_minutes,
                exit_reason="end_of_data",
                entry_spread=_safe(arrays.get("spread"), position.entry_bar),
                exit_spread=float(ask - bid) if _finite(ask) and _finite(bid) else math.nan,
                entry_mid=_safe(arrays.get("mid"), position.entry_bar),
                minutes_to_close_at_entry=_safe(
                    arrays.get("minutes_to_close"), position.entry_bar
                ),
                settled=False,
                series_ticker=market.series_ticker,
            ),
            cash,
        )


def _finite(value: Any) -> bool:
    try:
        return value is not None and not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _safe(arr: np.ndarray | None, index: int | None) -> float:
    if arr is None or index is None or index < 0 or index >= len(arr):
        return math.nan
    return float(arr[index])
