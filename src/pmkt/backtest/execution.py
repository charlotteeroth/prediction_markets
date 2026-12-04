"""Execution model: how an intended trade becomes a fill.

Kalshi publishes **no historical order book**, only the current one. So depth at the time
of a historical bar is unknowable, and the model approximates it from the only two things
a candle tells us: the quoted bid/ask, and the volume that actually traded in the period.

Deliberately conservative choices, each stated as an assumption rather than hidden:

* **Buys fill at the ask, sells at the bid.** Never the mid, never the last trade. Crossing
  the spread is the dominant cost in these markets, and using the mid would manufacture
  roughly half a spread of free edge on every round trip.
* **Fill size is capped at a fraction of the bar's volume.** With no depth data, the
  defensible proxy for "could I have got this done" is "was there enough trading". The cap
  is a fraction because taking 100% of a period's prints assumes you were the only
  participant.
* **Entries can be skipped when the spread is too wide or there was no quote.** A missing
  quote is not a tradable price.
* **Prices snap to the market's own tick grid**, which runs as fine as $0.0001 and is often
  tapered, so a simulated fill is at least a price the exchange would have accepted.
"""

from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass, field
from enum import Enum

log = logging.getLogger(__name__)


class Side(str, Enum):  # noqa: UP042 - str mixin keeps config round-tripping simple
    """Which outcome a position is long.

    Kalshi has no short: shorting YES is modelled as **buying NO**, which is what the
    exchange itself does (``buy no`` and ``sell yes`` both produce long-NO exposure).
    """

    YES = "yes"
    NO = "no"

    @property
    def opposite(self) -> Side:
        return Side.NO if self is Side.YES else Side.YES


@dataclass(frozen=True)
class ExecutionConfig:
    """Execution assumptions. Every field is an explicit modelling choice."""

    #: Extra adverse price applied on top of the quoted side, in dollars per contract.
    #: Models the gap between top-of-book and the average price of a real fill.
    slippage: float = 0.0
    #: Maximum fraction of a bar's traded volume one order may take.
    max_volume_fraction: float = 0.10
    #: Hard ceiling on contracts filled in a single bar, regardless of volume.
    max_contracts_per_bar: float | None = None
    #: Skip entries when the quoted spread exceeds this (dollars). ``None`` disables.
    max_spread: float | None = 0.05
    #: Skip entries when either side of the book is missing.
    require_quote: bool = True
    #: Snap simulated prices to the market's ``price_ranges`` grid.
    snap_to_tick: bool = True
    #: Allow a position to be closed even when the spread filter would block an entry.
    #: Exits are usually mandatory (a stop, or a time-to-expiry forced exit).
    allow_exit_through_wide_spread: bool = True

    def describe(self) -> dict[str, object]:
        return {
            "slippage": self.slippage,
            "max_volume_fraction": self.max_volume_fraction,
            "max_contracts_per_bar": self.max_contracts_per_bar,
            "max_spread": self.max_spread,
            "require_quote": self.require_quote,
            "snap_to_tick": self.snap_to_tick,
        }


@dataclass
class Fill:
    """The outcome of attempting a trade on one bar."""

    filled: float
    price: float
    requested: float
    reason: str = "ok"

    @property
    def is_filled(self) -> bool:
        return self.filled > 0

    @property
    def shortfall(self) -> float:
        return max(0.0, self.requested - self.filled)


@dataclass
class TickGrid:
    """A market's valid price grid, from its ``price_ranges`` field.

    ``price_ranges`` is the exchange's own source of truth for valid prices — the
    human-readable ``price_level_structure`` name is explicitly not to be keyed on, since
    new structures appear over time. Bands are ``{start, end, step}`` in dollars and are
    often tapered (finer ticks near 0 and 1, where small absolute moves are large
    probability moves).
    """

    bands: list[tuple[float, float, float]] = field(default_factory=list)

    @classmethod
    def from_json(cls, raw: str | None) -> TickGrid:
        if not raw:
            return cls()
        try:
            parsed = json.loads(raw)
        except (TypeError, ValueError):
            log.warning("could not parse price_ranges; tick snapping disabled")
            return cls()
        bands: list[tuple[float, float, float]] = []
        for band in parsed or []:
            try:
                bands.append((float(band["start"]), float(band["end"]), float(band["step"])))
            except (KeyError, TypeError, ValueError):
                log.warning("skipping malformed price range %r", band)
        return cls(sorted(bands))

    @property
    def is_empty(self) -> bool:
        return not self.bands

    def step_at(self, price: float) -> float | None:
        for start, end, step in self.bands:
            if start <= price <= end:
                return step
        return None

    def snap(self, price: float, *, direction: str = "nearest") -> float:
        """Snap a price onto the grid.

        ``direction`` is ``"up"`` for a price we pay (conservative for a buy), ``"down"``
        for a price we receive (conservative for a sell), or ``"nearest"``.
        """
        step = self.step_at(price)
        if step is None or step <= 0:
            return price
        quotient = price / step
        if direction == "up":
            snapped = math.ceil(round(quotient, 9)) * step
        elif direction == "down":
            snapped = math.floor(round(quotient, 9)) * step
        else:
            snapped = round(quotient) * step
        return min(1.0, max(0.0, round(snapped, 6)))


class ExecutionModel:
    """Turns an order intent into a :class:`Fill` using one bar's quotes and volume."""

    def __init__(self, config: ExecutionConfig | None = None, *, grid: TickGrid | None = None):
        self.config = config or ExecutionConfig()
        self.grid = grid or TickGrid()

    # -- pricing -----------------------------------------------------------------

    def buy_price(self, side: Side, *, yes_bid: float, yes_ask: float) -> float | None:
        """Price paid to open/increase a position on ``side``.

        Buying YES lifts the YES ask. Buying NO lifts the NO ask, and a NO ask is the
        complement of the YES bid: ``no_ask = 1 - yes_bid``. That identity is why one
        candle's YES quotes are enough to price both sides.
        """
        raw = yes_ask if side is Side.YES else 1.0 - yes_bid
        if raw is None or not _finite(raw):
            return None
        price = raw + self.config.slippage
        if self.config.snap_to_tick and not self.grid.is_empty:
            price = self.grid.snap(price, direction="up")
        return min(1.0, max(0.0, price))

    def sell_price(self, side: Side, *, yes_bid: float, yes_ask: float) -> float | None:
        """Price received when closing/reducing a position on ``side``.

        Selling YES hits the YES bid. Selling NO hits the NO bid = ``1 - yes_ask``.
        """
        raw = yes_bid if side is Side.YES else 1.0 - yes_ask
        if raw is None or not _finite(raw):
            return None
        price = raw - self.config.slippage
        if self.config.snap_to_tick and not self.grid.is_empty:
            price = self.grid.snap(price, direction="down")
        return min(1.0, max(0.0, price))

    # -- gating --------------------------------------------------------------------

    def entry_blocked(self, *, yes_bid: float, yes_ask: float) -> str | None:
        """Why an entry cannot be attempted on this bar, or ``None`` if it can."""
        cfg = self.config
        if cfg.require_quote and not (_finite(yes_bid) and _finite(yes_ask)):
            return "no_quote"
        if _finite(yes_bid) and _finite(yes_ask):
            if yes_bid == 0.0 and yes_ask == 1.0:
                # An empty book: every Kalshi market shows this after close. Its mid of
                # 0.50 is not a price, so never trade on it.
                return "empty_book"
            spread = yes_ask - yes_bid
            if cfg.max_spread is not None and spread > cfg.max_spread:
                return "spread_too_wide"
        return None

    def fillable(self, requested: float, *, volume: float) -> tuple[float, str]:
        """Contracts fillable this bar given the period's traded volume."""
        cfg = self.config
        if requested <= 0:
            return 0.0, "nothing_requested"
        cap = math.inf
        reason = "ok"
        if cfg.max_volume_fraction is not None:
            if not _finite(volume) or volume <= 0:
                return 0.0, "no_volume"
            cap = min(cap, volume * cfg.max_volume_fraction)
        if cfg.max_contracts_per_bar is not None:
            cap = min(cap, cfg.max_contracts_per_bar)
        filled = min(requested, cap)
        # The exchange's minimum granularity is 0.01 contracts.
        filled = math.floor(round(filled * 100, 6)) / 100.0
        if filled <= 0:
            return 0.0, "below_min_size"
        if filled < requested:
            reason = "volume_capped"
        return filled, reason

    # -- the public call ------------------------------------------------------------

    def execute(
        self,
        *,
        side: Side,
        contracts: float,
        opening: bool,
        yes_bid: float,
        yes_ask: float,
        volume: float,
    ) -> Fill:
        """Attempt to trade ``contracts`` of ``side`` on this bar."""
        # Entries are always gated. Exits are gated too unless the config lets them cross
        # a wide spread, which is the usual choice: a stop or a forced expiry exit has to
        # get out even in a bad market.
        if opening or not self.config.allow_exit_through_wide_spread:
            blocked = self.entry_blocked(yes_bid=yes_bid, yes_ask=yes_ask)
            if blocked:
                return Fill(0.0, math.nan, contracts, blocked)
        elif not (_finite(yes_bid) and _finite(yes_ask)):
            # Even a forced exit needs some quote to transact against.
            return Fill(0.0, math.nan, contracts, "no_quote")

        price = (
            self.buy_price(side, yes_bid=yes_bid, yes_ask=yes_ask)
            if opening
            else self.sell_price(side, yes_bid=yes_bid, yes_ask=yes_ask)
        )
        if price is None:
            return Fill(0.0, math.nan, contracts, "no_price")

        filled, reason = self.fillable(contracts, volume=volume)
        if filled <= 0:
            return Fill(0.0, price, contracts, reason)
        return Fill(filled, price, contracts, reason)


def _finite(value: float | None) -> bool:
    return value is not None and not (isinstance(value, float) and math.isnan(value))
