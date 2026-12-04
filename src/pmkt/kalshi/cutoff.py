"""Historical/live tier routing.

Kalshi partitions markets, candlesticks, trades, orders and positions into a *live* tier
and a *historical* tier. ``GET /historical/cutoff`` publishes a cutoff timestamp per data
type, and those cutoffs advance over time, so routing is recomputed every run and never
hardcoded.

Two things about routing are easy to get wrong and are handled explicitly here:

* **Candlesticks are routed by the MARKET's settlement time, not by the candle's own
  timestamp.** The docs say "markets *and their candlesticks* that settled before this
  timestamp are only available via ``GET /historical/markets``". So one market's whole
  candle history goes to one tier; a candle window is never split. Trades, by contrast,
  are routed by each trade's own fill time, so a trade window genuinely can straddle the
  cutoff and must be split.

* **The boundary is soft.** Verified: a market that settled just before the cutoff is
  served, identically, by *both* tiers; a market settled a year earlier returns 404 on the
  live endpoint. So the cutoff selects which tier to *try first*, and callers fall back to
  the other tier on 404/empty. This also protects long backfills, during which the cutoff
  itself moves forward.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pmkt.kalshi.parse import parse_ts, require


class Tier(str, Enum):  # noqa: UP042 - str mixin keeps YAML/JSON round-tripping simple
    """Which endpoint family to use for a request."""

    LIVE = "live"
    HISTORICAL = "historical"


@dataclass(frozen=True)
class Cutoff:
    """A snapshot of ``GET /historical/cutoff``.

    Note these arrive as **ISO-8601 strings**, unlike every timestamp *parameter* in the
    API, which is Unix seconds.
    """

    market_settled_ts: datetime
    trades_created_ts: datetime
    orders_updated_ts: datetime
    market_positions_last_updated_ts: datetime | None
    #: When we fetched it, so ``ingest_log`` can record the cutoff in force for a run.
    fetched_at: datetime

    @classmethod
    def from_response(
        cls, payload: dict[str, Any], *, fetched_at: datetime | None = None
    ) -> Cutoff:
        require(
            payload,
            ("market_settled_ts", "trades_created_ts", "orders_updated_ts"),
            context="historical/cutoff",
        )
        return cls(
            market_settled_ts=parse_ts(payload["market_settled_ts"]),  # type: ignore[arg-type]
            trades_created_ts=parse_ts(payload["trades_created_ts"]),  # type: ignore[arg-type]
            orders_updated_ts=parse_ts(payload["orders_updated_ts"]),  # type: ignore[arg-type]
            market_positions_last_updated_ts=parse_ts(
                payload.get("market_positions_last_updated_ts")
            ),
            fetched_at=fetched_at or datetime.now(UTC),
        )

    def to_log_dict(self) -> dict[str, str | None]:
        """Flat representation for the ``ingest_log`` table."""

        def iso(dt: datetime | None) -> str | None:
            return dt.isoformat() if dt else None

        return {
            "cutoff_market_settled_ts": iso(self.market_settled_ts),
            "cutoff_trades_created_ts": iso(self.trades_created_ts),
            "cutoff_orders_updated_ts": iso(self.orders_updated_ts),
            "cutoff_fetched_at": iso(self.fetched_at),
        }

    # -- routing ---------------------------------------------------------------

    def market_tier(self, settlement_ts: datetime | None) -> Tier:
        """Tier for a market record and for **all** of its candlesticks.

        ``settlement_ts`` is the market's own settlement timestamp. An unsettled market
        (``None``) is always live.
        """
        if settlement_ts is None:
            return Tier.LIVE
        if settlement_ts.tzinfo is None:
            settlement_ts = settlement_ts.replace(tzinfo=UTC)
        return Tier.HISTORICAL if settlement_ts < self.market_settled_ts else Tier.LIVE

    def candle_tier(self, settlement_ts: datetime | None) -> Tier:
        """Alias of :meth:`market_tier`, named for the call site that reads clearest.

        Candlesticks follow their market, *not* the candle timestamp.
        """
        return self.market_tier(settlement_ts)

    def trade_windows(
        self, start: datetime, end: datetime
    ) -> list[tuple[Tier, datetime, datetime]]:
        """Split a trade time window across tiers at ``trades_created_ts``.

        Trades are partitioned by their own fill time, so a window spanning the cutoff must
        be fetched from both endpoints and concatenated. Returns ``(tier, start, end)``
        segments in chronological order, omitting empty segments.
        """
        if start > end:
            raise ValueError(f"start {start} is after end {end}")
        boundary = self.trades_created_ts
        segments: list[tuple[Tier, datetime, datetime]] = []
        if start < boundary:
            segments.append((Tier.HISTORICAL, start, min(end, boundary)))
        if end > boundary:
            segments.append((Tier.LIVE, max(start, boundary), end))
        if not segments:
            # Degenerate: start == end == boundary.
            segments.append((Tier.LIVE, start, end))
        return segments
