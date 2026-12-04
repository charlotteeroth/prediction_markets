"""Trade ingestion.

Unlike candlesticks, trades are partitioned by **each trade's own fill time** against
``trades_created_ts``, so a requested window that straddles the cutoff genuinely must be
split and fetched from both endpoints. :meth:`Cutoff.trade_windows` does that split.

Both endpoints are cursor-paginated with identical schemas, so the only tier-specific
thing is the path. ``trade_id`` is a UUID and verified unique (1,000 trades, 1,000 distinct
ids), so dedupe on it is sound.
"""

from __future__ import annotations

import logging
from collections.abc import Sequence
from datetime import UTC, datetime

from pmkt.ingest.log import IngestLog
from pmkt.ingest.schemas import frame, normalise_trade
from pmkt.ingest.storage import ParquetStore
from pmkt.kalshi.client import KalshiAPIError, KalshiClient
from pmkt.kalshi.cutoff import Cutoff
from pmkt.kalshi.parse import to_epoch

log = logging.getLogger(__name__)


class TradeIngestor:
    """Pulls trades into the ``trades`` table."""

    def __init__(
        self,
        client: KalshiClient,
        store: ParquetStore,
        ingest_log: IngestLog,
        *,
        cutoff: Cutoff | None = None,
    ):
        self.client = client
        self.store = store
        self.log = ingest_log
        self.cutoff = cutoff or ingest_log.cutoff
        if self.cutoff is None:
            raise ValueError("TradeIngestor needs a cutoff to route requests")

    def pull(
        self,
        tickers: Sequence[str],
        *,
        start: datetime,
        end: datetime,
        resume: bool = True,
        max_pages: int | None = None,
    ) -> int:
        """Pull trades for ``tickers`` over ``[start, end]``. Returns new rows written."""
        done = self.log.completed_targets("trades") if resume else set()
        segments = self.cutoff.trade_windows(start, end)
        if len(segments) > 1:
            log.info(
                "window straddles trades_created_ts (%s); splitting into %d tier segments",
                self.cutoff.trades_created_ts.isoformat(),
                len(segments),
            )

        total = 0
        for ticker in tickers:
            for tier, seg_start, seg_end in segments:
                if (ticker, seg_start) in done:
                    log.debug("resume: %s %s already pulled", ticker, seg_start.isoformat())
                    continue
                total += self._pull_segment(
                    ticker,
                    tier_name=tier.value,
                    tier=tier,
                    start=seg_start,
                    end=seg_end,
                    max_pages=max_pages,
                )
        return total

    def _pull_segment(
        self,
        ticker: str,
        *,
        tier_name: str,
        tier,
        start: datetime,
        end: datetime,
        max_pages: int | None,
    ) -> int:
        started = datetime.now(UTC)
        endpoint = "/historical/trades" if tier_name == "historical" else "/markets/trades"
        try:
            records = list(
                self.client.iter_trades(
                    ticker=ticker,
                    min_ts=to_epoch(start),
                    max_ts=to_epoch(end),
                    tier=tier,
                    max_pages=max_pages,
                )
            )
        except KalshiAPIError as exc:
            self.log.record(
                table="trades", target=ticker, endpoint=endpoint, tier=tier_name,
                status="error", error=str(exc), window_start=start, window_end=end,
                started_at=started,
            )
            raise

        rows = [normalise_trade(r, tier_source=tier_name) for r in records]
        written = self.store.write(frame(rows, "trades"), "trades") if rows else 0
        self.log.record(
            table="trades", target=ticker, endpoint=endpoint, tier=tier_name,
            status="ok" if rows else "empty", rows_fetched=len(rows), rows_written=written,
            window_start=start, window_end=end, started_at=started,
        )
        log.info(
            "trades %s [%s] %s..%s: %d fetched, %d new",
            ticker,
            tier_name,
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes"),
            len(rows),
            written,
        )
        return written
