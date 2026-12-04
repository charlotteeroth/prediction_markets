"""Strategy interface.

A strategy does two things:

* :meth:`Strategy.prepare` — vectorised, once per market: turn bars into feature columns.
* :meth:`Strategy.on_bar` — scalar, once per bar: look at :class:`BarState` and return a
  :class:`Target` position.

**Lookahead protection is structural, not advisory.** ``on_bar`` receives a
:class:`BarState` whose history arrays are *sliced to the current bar*. A slice has its own
length, so indexing past the current bar raises ``IndexError`` rather than quietly
returning future data. A strategy therefore cannot see bar ``t+1`` even by accident, and
settlement information is not on the state object at all.

Signals computed on bar ``t`` are acted on by the engine at bar ``t+1``. That delay lives
in the engine, so an individual strategy cannot opt out of it.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from datetime import datetime
from typing import Any, ClassVar

import numpy as np
import polars as pl

from pmkt.backtest.execution import Side
from pmkt.data.loader import MarketData, PriceBasis


@dataclass(frozen=True)
class Position:
    """The engine's current position in one market, as the strategy sees it."""

    side: Side | None = None
    contracts: float = 0.0
    avg_price: float = 0.0
    entry_ts: datetime | None = None
    entry_bar: int | None = None
    #: Fees already paid to build this position, carried so the closing trade can attribute
    #: them. Kept on the position itself rather than in a side table keyed by object id,
    #: which would be unsafe because CPython reuses ids after garbage collection.
    entry_fee_paid: float = 0.0

    @property
    def is_flat(self) -> bool:
        return self.contracts <= 0 or self.side is None

    def unrealised(self, *, yes_bid: float, yes_ask: float) -> float:
        """Mark-to-market PnL in dollars at the price we could exit into."""
        if self.is_flat:
            return 0.0
        exit_price = yes_bid if self.side is Side.YES else 1.0 - yes_ask
        if exit_price is None or np.isnan(exit_price):
            return 0.0
        return (exit_price - self.avg_price) * self.contracts

    def bars_held(self, current_bar: int) -> int:
        return 0 if self.entry_bar is None else current_bar - self.entry_bar


@dataclass(frozen=True)
class Target:
    """What the strategy wants to hold *after* the next executable bar.

    Expressed as a target position rather than an order, so a strategy cannot
    double-trade by emitting two intents for one bar. ``contracts=0`` means flat.
    """

    side: Side | None = None
    contracts: float = 0.0
    reason: str = ""
    #: Set to bypass the spread/quote entry filter — use for stops and forced exits.
    urgent: bool = False

    def __post_init__(self) -> None:
        # Accept a bare "yes"/"no" as well as the enum. Side is a str-Enum, so a plain
        # string behaves identically almost everywhere — which is exactly the problem: it
        # works until something calls `.side.value`, and then a user-written strategy
        # crashes the engine deep in the bar loop. Coercing here means the engine can
        # assume a real Side from this point on.
        if self.side is not None and not isinstance(self.side, Side):
            object.__setattr__(self, "side", Side(self.side))

    @classmethod
    def flat(cls, reason: str = "", *, urgent: bool = False) -> Target:
        return cls(side=None, contracts=0.0, reason=reason, urgent=urgent)

    @property
    def is_flat(self) -> bool:
        return self.contracts <= 0 or self.side is None


class BarState:
    """Read-only view of one market at bar ``i``.

    Scalars for the current bar, plus ``history()`` arrays truncated at ``i``. Nothing here
    exposes the market's settlement value or result.
    """

    __slots__ = ("_arrays", "_i", "_timestamps", "position", "cash", "ticker", "_meta")

    def __init__(
        self,
        *,
        arrays: dict[str, np.ndarray],
        timestamps: Sequence[datetime],
        i: int,
        position: Position,
        cash: float,
        ticker: str,
        meta: dict[str, Any] | None = None,
    ):
        self._arrays = arrays
        self._timestamps = timestamps
        self._i = i
        self.position = position
        self.cash = cash
        self.ticker = ticker
        self._meta = meta or {}

    # -- current bar ---------------------------------------------------------------

    @property
    def i(self) -> int:
        """Index of the current bar."""
        return self._i

    @property
    def ts(self) -> datetime:
        """This bar's close timestamp, timezone-aware in UTC."""
        return self._timestamps[self._i]

    def get(self, column: str, default: float = float("nan")) -> float:
        """Value of ``column`` on the current bar."""
        arr = self._arrays.get(column)
        if arr is None:
            return default
        return float(arr[self._i])

    def __getitem__(self, column: str) -> float:
        return self.get(column)

    def has(self, column: str) -> bool:
        return column in self._arrays

    @property
    def price(self) -> float:
        return self.get("price")

    @property
    def bid(self) -> float:
        return self.get("yes_bid_close")

    @property
    def ask(self) -> float:
        return self.get("yes_ask_close")

    @property
    def mid(self) -> float:
        return self.get("mid")

    @property
    def spread(self) -> float:
        return self.get("spread")

    @property
    def volume(self) -> float:
        return self.get("volume")

    @property
    def minutes_to_close(self) -> float:
        return self.get("minutes_to_close")

    # -- history ---------------------------------------------------------------------

    def history(self, column: str) -> np.ndarray:
        """Values of ``column`` from the first bar through the current one.

        The returned array has length ``i + 1``: indexing beyond the current bar raises
        ``IndexError`` instead of leaking the future.
        """
        arr = self._arrays.get(column)
        if arr is None:
            return np.empty(0)
        return arr[: self._i + 1]

    def meta(self, key: str, default: Any = None) -> Any:
        """Non-forward-looking market metadata (tick grid, fee inputs, close time)."""
        return self._meta.get(key, default)

    def __repr__(self) -> str:
        return f"<BarState {self.ticker} bar={self._i} price={self.price:.4f}>"


@dataclass
class StrategyParams:
    """Base for strategy parameter dataclasses."""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> StrategyParams:
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{cls.__name__}: unknown parameter(s) {sorted(unknown)}")
        return cls(**data)


class Strategy(ABC):
    """Base class for strategies.

    Subclasses set :attr:`params_class`, :attr:`price_basis` and optionally
    :attr:`required_columns`, then implement :meth:`prepare` and :meth:`on_bar`.
    """

    #: Dataclass holding this strategy's parameters.
    params_class: ClassVar[type[StrategyParams]] = StrategyParams
    #: The price series this strategy needs. The loader honours it, so a strategy that
    #: reasons about trade prices does not silently receive mids.
    price_basis: ClassVar[PriceBasis] = PriceBasis.MID
    #: Columns ``prepare`` is expected to produce, validated after it runs.
    required_columns: ClassVar[tuple[str, ...]] = ()
    #: Human-readable name used in configs and run directories.
    name: ClassVar[str] = "strategy"

    def __init__(self, params: StrategyParams | dict[str, Any] | None = None):
        if params is None:
            self.params = self.params_class()
        elif isinstance(params, dict):
            self.params = self.params_class.from_dict(params)
        else:
            self.params = params

    # -- lifecycle -------------------------------------------------------------------

    @abstractmethod
    def prepare(self, market: MarketData) -> pl.DataFrame:
        """Return ``market.bars`` with this strategy's feature columns added.

        Vectorised and causal: every feature at bar ``t`` must depend only on bars
        ``<= t``. The helpers in :mod:`pmkt.features` all satisfy this.
        """

    @abstractmethod
    def on_bar(self, state: BarState) -> Target | None:
        """Desired position after the next executable bar.

        Return ``None`` to leave the position unchanged. The engine applies the result at
        bar ``t+1``, so there is no way to trade on the same bar a signal is computed.
        """

    # -- helpers -----------------------------------------------------------------------

    def columns(self) -> tuple[str, ...]:
        """Columns the engine should expose on :class:`BarState`."""
        base = (
            "price",
            "mid",
            "yes_bid_close",
            "yes_ask_close",
            "price_close",
            "spread",
            "volume",
            "open_interest",
            "minutes_to_close",
        )
        return tuple(dict.fromkeys(base + tuple(self.required_columns)))

    def validate_prepared(self, bars: pl.DataFrame) -> None:
        missing = [c for c in self.required_columns if c not in bars.columns]
        if missing:
            raise ValueError(
                f"{type(self).__name__}.prepare did not produce required column(s) {missing}"
            )

    def describe(self) -> dict[str, Any]:
        params = self.params.to_dict() if is_dataclass(self.params) else dict(self.params)
        return {
            "strategy": self.name,
            "class": type(self).__name__,
            "price_basis": self.price_basis.value,
            "params": params,
        }

    def __repr__(self) -> str:
        return f"<{type(self).__name__} {self.params}>"


@dataclass
class GuardParams(StrategyParams):
    """Parameters shared by strategies that guard against expiry and runaway losses.

    ``no_entry_within_minutes`` exists because a prediction market's last minutes are
    dominated by settlement convergence rather than by whatever a mean-reversion or
    momentum signal is measuring, and a position opened there usually cannot be exited.
    """

    #: Refuse new entries when fewer than this many minutes remain to close.
    no_entry_within_minutes: float = 2.0
    #: Force an exit when fewer than this many minutes remain. ``None`` disables, which
    #: means positions ride into settlement.
    force_exit_within_minutes: float | None = 1.0
    #: Stop out when the position's loss per contract exceeds this (dollars).
    stop_loss: float | None = None
    #: Take profit when gain per contract exceeds this (dollars).
    take_profit: float | None = None
    #: Skip entries when the quoted spread exceeds this (dollars).
    max_entry_spread: float | None = 0.03
    #: Contracts per entry.
    size: float = 100.0

    def guard_exit(self, state: BarState) -> Target | None:
        """Shared exit checks. Returns a flat target when one fires, else ``None``."""
        pos = state.position
        if pos.is_flat:
            return None

        mtc = state.minutes_to_close
        if (
            self.force_exit_within_minutes is not None
            and not np.isnan(mtc)
            and mtc <= self.force_exit_within_minutes
        ):
            return Target.flat("forced_exit_near_close", urgent=True)

        pnl_per_contract = 0.0
        if pos.contracts > 0:
            pnl_per_contract = pos.unrealised(yes_bid=state.bid, yes_ask=state.ask) / pos.contracts
        if self.stop_loss is not None and pnl_per_contract <= -abs(self.stop_loss):
            return Target.flat("stop_loss", urgent=True)
        if self.take_profit is not None and pnl_per_contract >= abs(self.take_profit):
            return Target.flat("take_profit")
        return None

    def entry_blocked(self, state: BarState) -> str | None:
        """Why a new entry is not allowed on this bar, or ``None``."""
        mtc = state.minutes_to_close
        if not np.isnan(mtc) and mtc <= self.no_entry_within_minutes:
            return "too_close_to_expiry"
        if self.max_entry_spread is not None:
            spread = state.spread
            if np.isnan(spread) or spread > self.max_entry_spread:
                return "spread_too_wide"
        return None
