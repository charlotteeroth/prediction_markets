"""The ``ingest_log`` table: auditing and resumability.

Every attempted pull writes a row recording what was asked for, which endpoint and tier
served it, the cutoff in force at the time, how many rows were fetched and newly written,
and whether it succeeded. Two jobs:

* **Audit.** Months later you can tell whether a given market-window came from the live or
  historical tier, and what the cutoff was when it did.
* **Resume.** An interrupted backfill asks :meth:`IngestLog.completed_targets` which
  windows already succeeded and skips them.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from types import TracebackType

import polars as pl

from pmkt.ingest.schemas import frame
from pmkt.ingest.storage import ParquetStore
from pmkt.kalshi.cutoff import Cutoff

log = logging.getLogger(__name__)


def new_run_id() -> str:
    """A short, sortable run identifier: ``YYYYmmddTHHMMSSZ-xxxxxxxx``."""
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    return f"{stamp}-{uuid.uuid4().hex[:8]}"


class IngestLog:
    """Buffered writer for ``ingest_log``."""

    def __init__(
        self,
        store: ParquetStore,
        *,
        run_id: str | None = None,
        cutoff: Cutoff | None = None,
        flush_every: int = 50,
    ):
        self.store = store
        self.run_id = run_id or new_run_id()
        self.cutoff = cutoff
        self.flush_every = flush_every
        self._buffer: list[dict[str, object]] = []

    def __enter__(self) -> IngestLog:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.flush()

    def record(
        self,
        *,
        table: str,
        target: str,
        endpoint: str,
        tier: str,
        status: str,
        rows_fetched: int = 0,
        rows_written: int = 0,
        window_start: datetime | None = None,
        window_end: datetime | None = None,
        interval_minutes: int | None = None,
        error: str | None = None,
        started_at: datetime | None = None,
    ) -> None:
        """Append one log row. ``status`` is ``ok`` | ``empty`` | ``error`` | ``skipped``."""
        now = datetime.now(UTC)
        row: dict[str, object] = {
            "run_id": self.run_id,
            "table": table,
            "target": target,
            "window_start": window_start,
            "window_end": window_end,
            "endpoint": endpoint,
            "tier": tier,
            "interval_minutes": interval_minutes,
            "rows_fetched": rows_fetched,
            "rows_written": rows_written,
            "status": status,
            "error": error,
            "cutoff_market_settled_ts": None,
            "cutoff_trades_created_ts": None,
            "cutoff_orders_updated_ts": None,
            "cutoff_fetched_at": None,
            "started_at": started_at or now,
            "finished_at": now,
        }
        if self.cutoff:
            row.update(self.cutoff.to_log_dict())
        self._buffer.append(row)
        if len(self._buffer) >= self.flush_every:
            self.flush()

    def flush(self) -> int:
        if not self._buffer:
            return 0
        written = self.store.write(frame(self._buffer, "ingest_log"), "ingest_log")
        self._buffer.clear()
        return written

    # -- resume support ----------------------------------------------------------

    def completed_targets(
        self,
        table: str,
        *,
        interval_minutes: int | None = None,
        include_empty: bool = True,
    ) -> set[tuple[str, datetime | None]]:
        """``(target, window_start)`` pairs already pulled successfully, any run.

        ``empty`` counts as complete by default: a window Kalshi has no data for will stay
        empty, so re-requesting it only burns the scarce rate-limit budget. Pass
        ``include_empty=False`` to force a retry of those.
        """
        self.flush()
        lf = self.store.scan("ingest_log")
        statuses = ["ok", "empty"] if include_empty else ["ok"]
        lf = lf.filter(
            (pl.col("table") == table) & (pl.col("status").is_in(statuses))
        )
        if interval_minutes is not None:
            lf = lf.filter(pl.col("interval_minutes") == interval_minutes)
        df = lf.select("target", "window_start").unique().collect()
        return {(row["target"], row["window_start"]) for row in df.iter_rows(named=True)}

    def summary(self) -> pl.DataFrame:
        """Per-table totals for this run."""
        self.flush()
        return (
            self.store.scan("ingest_log")
            .filter(pl.col("run_id") == self.run_id)
            .group_by("table", "status")
            .agg(
                pl.len().alias("windows"),
                pl.col("rows_fetched").sum().alias("rows_fetched"),
                pl.col("rows_written").sum().alias("rows_written"),
            )
            .sort("table", "status")
            .collect()
        )
