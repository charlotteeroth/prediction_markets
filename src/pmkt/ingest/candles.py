"""Candlestick ingestion.

Three constraints shape this module:

1. **Routing is per market, not per window.** Candlesticks follow their market's
   settlement time relative to ``market_settled_ts``, so one market's whole history goes
   to one tier. Windows are never split across tiers (unlike trades).

2. **5,000 periods per request**, and **10,000 ticker-periods per batch request** across at
   most 100 tickers. Windows are chunked to fit.

3. **The unauthenticated IP budget is scarce.** So the puller works hard to avoid wasted
   requests: it clips each market's window to its actual trading life, groups markets that
   share a life window so one batch request covers many of them, and only falls back to a
   per-ticker request when a market that *should* have data came back empty.

Grouping deserves a note. The batch budget is ``periods × tickers``, so batching markets
whose lives are *consecutive* is wasteful (a day of 15-minute markets would need a
day-wide window times 96 tickers). Batching markets whose lives *coincide* is efficient —
and that is exactly the shape of a Kalshi event, where several strike markets share one
time slot. So tickers are grouped by their trading window, which naturally groups by event.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

import polars as pl

from pmkt.ingest.log import IngestLog
from pmkt.ingest.schemas import CANDLE_TABLE, frame, normalise_candle
from pmkt.ingest.storage import ParquetStore
from pmkt.kalshi.client import KalshiAPIError, KalshiClient, NotFoundError
from pmkt.kalshi.config import (
    MAX_BATCH_CANDLE_PERIODS,
    MAX_BATCH_TICKERS,
    MAX_CANDLES_PER_REQUEST,
    VALID_INTERVALS,
)
from pmkt.kalshi.cutoff import Cutoff
from pmkt.kalshi.parse import to_epoch

log = logging.getLogger(__name__)

#: Padding around a market's open/close when clipping its request window. Candles can
#: exist slightly outside the nominal window (quotes before open, the closing candle), so
#: a little slack avoids clipping away real data.
WINDOW_PAD = timedelta(minutes=5)


def chunk_windows(
    start: datetime,
    end: datetime,
    interval_minutes: int,
    *,
    max_periods: int = MAX_CANDLES_PER_REQUEST,
) -> list[tuple[datetime, datetime]]:
    """Split ``[start, end]`` into windows of at most ``max_periods`` candle periods.

    The API rejects a request with more than 5,000 periods, measured as
    ``(end_ts - start_ts) / (60 * period_interval)``. Verified: exactly 5,000 is accepted,
    6,000 returns 400. At 1-minute bars that is ~3.47 days per request.
    """
    if interval_minutes not in VALID_INTERVALS:
        raise ValueError(f"interval must be one of {VALID_INTERVALS}, got {interval_minutes}")
    if start > end:
        # Raise rather than return no work, matching Cutoff.trade_windows. A reversed
        # window is a caller bug; returning [] would turn it into a backfill that quietly
        # fetched nothing.
        raise ValueError(f"start {start} is after end {end}")
    span = timedelta(minutes=interval_minutes * max_periods)
    windows: list[tuple[datetime, datetime]] = []
    cursor = start
    while cursor < end:
        stop = min(cursor + span, end)
        windows.append((cursor, stop))
        cursor = stop
    if not windows:
        windows.append((start, end))
    return windows


def periods_in(start: datetime, end: datetime, interval_minutes: int) -> int:
    """Number of candle periods a window spans, rounded **up**.

    Rounding up rather than truncating is deliberate. This feeds the batch sizer, which
    divides the 10,000 ticker-period budget by this number: truncating a window of 200.5
    periods to 200 would admit 50 tickers for a true cost of 10,025 ticker-periods and earn
    a 400 on a request that looked within budget. Rounding up is conservative in both of
    this function's uses — it can only ever ask for a smaller batch or an extra chunk.
    """
    seconds = (end - start).total_seconds()
    period_seconds = 60 * interval_minutes
    return int(-(-seconds // period_seconds))


@dataclass(frozen=True)
class MarketWindow:
    """A market's trading life, used to clip and group candle requests."""

    ticker: str
    open_time: datetime | None
    close_time: datetime | None
    settlement_ts: datetime | None
    series_ticker: str | None

    def clip(self, start: datetime, end: datetime) -> tuple[datetime, datetime] | None:
        """Intersect a requested window with this market's life, or ``None`` if disjoint."""
        lo = max(start, self.open_time - WINDOW_PAD) if self.open_time else start
        hi = min(end, self.close_time + WINDOW_PAD) if self.close_time else end
        return (lo, hi) if lo < hi else None


def load_market_windows(store: ParquetStore, tickers: Iterable[str]) -> dict[str, MarketWindow]:
    """Read trading windows for ``tickers`` from the stored markets table."""
    wanted = list(tickers)
    if not wanted:
        return {}
    df = (
        store.scan("markets")
        .filter(pl.col("ticker").is_in(wanted))
        .select("ticker", "open_time", "close_time", "settlement_ts", "series_ticker")
        .unique(subset=["ticker"], keep="last")
        .collect()
    )
    return {
        row["ticker"]: MarketWindow(
            ticker=row["ticker"],
            open_time=row["open_time"],
            close_time=row["close_time"],
            settlement_ts=row["settlement_ts"],
            series_ticker=row["series_ticker"],
        )
        for row in df.iter_rows(named=True)
    }


class CandleIngestor:
    """Pulls candlesticks into ``candles_1m`` / ``candles_1h`` / ``candles_1d``."""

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
            raise ValueError("CandleIngestor needs a cutoff to route requests")

    def pull(
        self,
        tickers: Sequence[str],
        *,
        interval_minutes: int,
        start: datetime,
        end: datetime,
        use_batch: bool = True,
        resume: bool = True,
    ) -> int:
        """Pull candles for ``tickers`` over ``[start, end]``. Returns new rows written."""
        table = CANDLE_TABLE[interval_minutes]
        windows = load_market_windows(self.store, tickers)
        unknown = [t for t in tickers if t not in windows]
        if unknown:
            log.warning(
                "%d ticker(s) missing from the markets table; requesting the full window "
                "for them (run `kalshi-pull markets` first to clip precisely): %s",
                len(unknown),
                ", ".join(unknown[:5]) + ("..." if len(unknown) > 5 else ""),
            )

        done: set = set()
        if resume:
            done = self.log.completed_targets(table, interval_minutes=interval_minutes)
        total = 0

        for (lo, hi), group in self._grouped_requests(tickers, windows, start, end).items():
            for w_start, w_end in chunk_windows(lo, hi, interval_minutes):
                pending = [t for t in group if (t, w_start) not in done]
                skipped = len(group) - len(pending)
                if skipped:
                    log.debug("resume: skipping %d ticker(s) already done for %s", skipped, w_start)
                if not pending:
                    continue
                total += self._pull_window(
                    pending,
                    windows=windows,
                    table=table,
                    interval_minutes=interval_minutes,
                    start=w_start,
                    end=w_end,
                    use_batch=use_batch,
                )
        return total

    # -- grouping ----------------------------------------------------------------

    def _grouped_requests(
        self,
        tickers: Sequence[str],
        windows: dict[str, MarketWindow],
        start: datetime,
        end: datetime,
    ) -> dict[tuple[datetime, datetime], list[str]]:
        """Group tickers into as few batch requests as possible.

        The batch budget is ``periods x tickers``, which makes grouping a real tradeoff:

        * Markets whose lives **coincide** (the strike markets of one event) share a narrow
          window, so one request covers up to 100 of them.
        * Markets whose lives are **disjoint** (consecutive 15-minute markets) cannot share
          a narrow window. Grouping them needs a window spanning all of them, which costs
          more periods per ticker but can still win: 12 markets scattered over a day are 12
          requests at one window each, or 2 requests at a day-wide window (1,440 periods,
          so 6 tickers per request).

        So per UTC day we compute both and keep the cheaper. The exact windows are kept
        when they are no worse, since narrower windows transfer less and clip cleanly.
        """
        exact: dict[tuple[datetime, datetime], list[str]] = {}
        for ticker in tickers:
            mw = windows.get(ticker)
            clipped = mw.clip(start, end) if mw else (start, end)
            if clipped is None:
                log.debug("%s did not trade during the requested window; skipping", ticker)
                continue
            exact.setdefault(clipped, []).append(ticker)

        merged = self._merge_by_day(exact)
        if self._request_cost(merged) < self._request_cost(exact):
            log.info(
                "%d ticker(s) -> %d request window(s) (merged by day, down from %d)",
                len(tickers),
                len(merged),
                len(exact),
            )
            return merged
        log.info("%d ticker(s) -> %d distinct request window(s)", len(tickers), len(exact))
        return exact

    def _merge_by_day(
        self, exact: dict[tuple[datetime, datetime], list[str]]
    ) -> dict[tuple[datetime, datetime], list[str]]:
        """Collapse each UTC day's windows into one union window."""
        by_day: dict[object, list[tuple[tuple[datetime, datetime], list[str]]]] = {}
        for window, group in exact.items():
            by_day.setdefault(window[0].date(), []).append((window, group))

        merged: dict[tuple[datetime, datetime], list[str]] = {}
        for entries in by_day.values():
            lo = min(w[0] for w, _ in entries)
            hi = max(w[1] for w, _ in entries)
            tickers = [t for _, group in entries for t in group]
            merged.setdefault((lo, hi), []).extend(tickers)
        return merged

    def _request_cost(
        self, plan: dict[tuple[datetime, datetime], list[str]], interval_minutes: int = 1
    ) -> int:
        """Estimated number of batch requests a plan needs."""
        total = 0
        for (lo, hi), group in plan.items():
            for w_start, w_end in chunk_windows(lo, hi, interval_minutes):
                size = self._batch_size(w_start, w_end, interval_minutes)
                total += -(-len(group) // size)  # ceil
        return total

    def _batch_size(self, start: datetime, end: datetime, interval_minutes: int) -> int:
        """How many tickers fit in one batch request for this window."""
        periods = max(1, periods_in(start, end, interval_minutes))
        return max(1, min(MAX_BATCH_TICKERS, MAX_BATCH_CANDLE_PERIODS // periods))

    # -- fetching ------------------------------------------------------------------

    def _pull_window(
        self,
        tickers: list[str],
        *,
        windows: dict[str, MarketWindow],
        table: str,
        interval_minutes: int,
        start: datetime,
        end: datetime,
        use_batch: bool,
    ) -> int:
        start_ts, end_ts = to_epoch(start), to_epoch(end)
        collected: dict[str, list[dict]] = {}
        tiers: dict[str, str] = {}

        remaining = list(tickers)
        if use_batch:
            size = self._batch_size(start, end, interval_minutes)
            for offset in range(0, len(remaining), size):
                group = remaining[offset : offset + size]
                started = datetime.now(UTC)
                try:
                    result = self.client.get_candlesticks_batch(
                        group,
                        start_ts=start_ts,
                        end_ts=end_ts,
                        period_interval=interval_minutes,
                    )
                except KalshiAPIError as exc:
                    log.warning("batch candlesticks failed (%s); falling back per ticker", exc)
                    self.log.record(
                        table=table, target=f"batch[{len(group)}]",
                        endpoint="/markets/candlesticks", tier="live", status="error",
                        error=str(exc), window_start=start, window_end=end,
                        interval_minutes=interval_minutes, started_at=started,
                    )
                    continue
                for ticker, candles in result.items():
                    if candles:
                        collected[ticker] = candles
                        tiers[ticker] = "live_batch"

            remaining = [t for t in tickers if t not in collected]
            if remaining:
                log.debug(
                    "%d/%d ticker(s) empty from batch; trying per-ticker endpoints",
                    len(remaining),
                    len(tickers),
                )

        for ticker in remaining:
            mw = windows.get(ticker)
            tier = self.cutoff.candle_tier(mw.settlement_ts if mw else None)
            started = datetime.now(UTC)
            try:
                candles = self.client.get_candlesticks(
                    ticker,
                    start_ts=start_ts,
                    end_ts=end_ts,
                    period_interval=interval_minutes,
                    tier=tier,
                    series_ticker=mw.series_ticker if mw else None,
                )
            except NotFoundError as exc:
                self.log.record(
                    table=table, target=ticker, endpoint="candlesticks", tier=tier.value,
                    status="error", error=str(exc), window_start=start, window_end=end,
                    interval_minutes=interval_minutes, started_at=started,
                )
                log.warning("candles for %s unavailable on either tier: %s", ticker, exc)
                continue
            except KalshiAPIError as exc:
                self.log.record(
                    table=table, target=ticker, endpoint="candlesticks", tier=tier.value,
                    status="error", error=str(exc), window_start=start, window_end=end,
                    interval_minutes=interval_minutes, started_at=started,
                )
                raise
            if candles:
                collected[ticker] = candles
                tiers[ticker] = tier.value

        return self._write(
            collected,
            tiers=tiers,
            all_tickers=tickers,
            table=table,
            interval_minutes=interval_minutes,
            start=start,
            end=end,
        )

    def _write(
        self,
        collected: dict[str, list[dict]],
        *,
        tiers: dict[str, str],
        all_tickers: list[str],
        table: str,
        interval_minutes: int,
        start: datetime,
        end: datetime,
    ) -> int:
        rows = [
            normalise_candle(
                candle,
                ticker=ticker,
                interval_minutes=interval_minutes,
                tier_source=tiers.get(ticker),
            )
            for ticker, candles in collected.items()
            for candle in candles
        ]
        written = self.store.write(frame(rows, table), table) if rows else 0

        # One log row per ticker, so resume is per-ticker-per-window.
        per_ticker_rows: dict[str, int] = {t: len(c) for t, c in collected.items()}
        for ticker in all_tickers:
            fetched = per_ticker_rows.get(ticker, 0)
            self.log.record(
                table=table,
                target=ticker,
                endpoint="candlesticks",
                tier=tiers.get(ticker, "none"),
                status="ok" if fetched else "empty",
                rows_fetched=fetched,
                # Attributing merged row counts per ticker is not meaningful; the window's
                # total is recoverable by summing rows_fetched.
                rows_written=0,
                window_start=start,
                window_end=end,
                interval_minutes=interval_minutes,
            )
        log.info(
            "candles %s %s..%s: %d ticker(s), %d candle(s) fetched, %d new row(s)",
            table,
            start.isoformat(timespec="minutes"),
            end.isoformat(timespec="minutes"),
            len(all_tickers),
            len(rows),
            written,
        )
        return written
