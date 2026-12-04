"""Metadata ingestion: series, events and markets.

Series and events are never partitioned by the historical cutoff, so they always come from
the normal endpoints. Markets are partitioned, so market pulls route by tier.

The one structural wrinkle: **market objects carry no ``series_ticker``**. Events are the
authoritative link, so market pulls resolve series through the events table (falling back
to the ticker prefix, recorded in ``series_ticker_source`` so a guess is distinguishable
from a fact).
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Iterator
from datetime import UTC, datetime
from typing import Any

import polars as pl

from pmkt.ingest.log import IngestLog
from pmkt.ingest.schemas import (
    frame,
    normalise_event,
    normalise_market,
    normalise_series,
    series_from_event_ticker,
)
from pmkt.ingest.storage import ParquetStore
from pmkt.kalshi.client import KalshiAPIError, KalshiClient
from pmkt.kalshi.cutoff import Cutoff, Tier

log = logging.getLogger(__name__)


class MetadataIngestor:
    """Pulls series/events/markets into the raw layer."""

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

    # -- series ------------------------------------------------------------------

    def pull_series(self, *, categories: Iterable[str] | None = None) -> int:
        """Pull series, optionally restricted to categories.

        ``/series`` is not paginated and takes a single ``category`` at a time, so multiple
        categories mean one request each. With no categories given we ask once with no
        filter, which returns the whole catalogue.
        """
        targets = list(categories) if categories else [None]
        total = 0
        for category in targets:
            started = datetime.now(UTC)
            target = category or "ALL"
            try:
                records = list(self.client.iter_series(category=category))
            except KalshiAPIError as exc:
                self.log.record(
                    table="series", target=target, endpoint="/series", tier="live",
                    status="error", error=str(exc), started_at=started,
                )
                raise
            rows = [normalise_series(r) for r in records]
            written = self.store.write(frame(rows, "series"), "series")
            total += written
            self.log.record(
                table="series", target=target, endpoint="/series", tier="live",
                status="ok" if rows else "empty", rows_fetched=len(rows),
                rows_written=written, started_at=started,
            )
            log.info("series[%s]: fetched %d, new %d", target, len(rows), written)
        return total

    # -- events ------------------------------------------------------------------

    def pull_events(
        self,
        *,
        series_tickers: Iterable[str] | None = None,
        status: str | None = None,
        max_pages: int | None = None,
    ) -> int:
        """Pull events, optionally per series.

        Events are always available regardless of the cutoff, which is what makes them a
        reliable series lookup for archived markets.
        """
        targets = list(series_tickers) if series_tickers else [None]
        total = 0
        for series_ticker in targets:
            started = datetime.now(UTC)
            target = series_ticker or "ALL"
            try:
                records = list(
                    self.client.iter_events(
                        series_ticker=series_ticker, status=status, max_pages=max_pages
                    )
                )
            except KalshiAPIError as exc:
                self.log.record(
                    table="events", target=target, endpoint="/events", tier="live",
                    status="error", error=str(exc), started_at=started,
                )
                raise
            rows = [normalise_event(r) for r in records]
            written = self.store.write(frame(rows, "events"), "events")
            total += written
            self.log.record(
                table="events", target=target, endpoint="/events", tier="live",
                status="ok" if rows else "empty", rows_fetched=len(rows),
                rows_written=written, started_at=started,
            )
            log.info("events[%s]: fetched %d, new %d", target, len(rows), written)
        return total

    # -- markets -----------------------------------------------------------------

    def series_lookup(self) -> dict[str, str]:
        """``event_ticker -> series_ticker`` from the stored events table."""
        df = (
            self.store.scan("events")
            .select("event_ticker", "series_ticker")
            .drop_nulls()
            .unique()
            .collect()
        )
        return dict(df.iter_rows())

    def pull_markets(
        self,
        *,
        series_tickers: Iterable[str] | None = None,
        status: str | None = None,
        tiers: Iterable[Tier] = (Tier.LIVE, Tier.HISTORICAL),
        mve_filter: str | None = "exclude",
        max_pages: int | None = None,
        resolve_series: bool = True,
    ) -> int:
        """Pull markets from the requested tiers.

        Both tiers are pulled by default because the live/historical boundary is soft and
        neither tier alone is complete: live holds open and recently-settled markets,
        historical holds everything archived. Deduplication on ``ticker`` makes the overlap
        harmless.

        ``status`` only applies to the live tier — ``/historical/markets`` rejects it. The
        historical tier also needs an explicit series list, since it has no date filters
        and no "everything" listing worth paging blind.
        """
        lookup = self.series_lookup() if resolve_series else {}
        if lookup:
            log.info("resolved %d event->series mappings from the events table", len(lookup))
        targets = list(series_tickers) if series_tickers else [None]
        total = 0

        for tier in tiers:
            for series_ticker in targets:
                if tier is Tier.HISTORICAL and series_ticker is None:
                    log.warning(
                        "skipping historical markets with no series filter: "
                        "/historical/markets has no date filters and cannot be paged blind"
                    )
                    continue
                total += self._pull_markets_one(
                    tier=tier,
                    series_ticker=series_ticker,
                    status=status if tier is Tier.LIVE else None,
                    mve_filter=mve_filter,
                    max_pages=max_pages,
                    lookup=lookup,
                )
        return total

    def _pull_markets_one(
        self,
        *,
        tier: Tier,
        series_ticker: str | None,
        status: str | None,
        mve_filter: str | None,
        max_pages: int | None,
        lookup: dict[str, str],
    ) -> int:
        started = datetime.now(UTC)
        endpoint = "/historical/markets" if tier is Tier.HISTORICAL else "/markets"
        target = f"{series_ticker or 'ALL'}|{status or 'any'}"
        try:
            records = list(
                self.client.iter_markets(
                    tier=tier,
                    series_ticker=series_ticker,
                    status=status,
                    mve_filter=mve_filter,
                    max_pages=max_pages,
                )
            )
        except KalshiAPIError as exc:
            self.log.record(
                table="markets", target=target, endpoint=endpoint, tier=tier.value,
                status="error", error=str(exc), started_at=started,
            )
            raise

        snapshot = datetime.now(UTC)
        rows = [
            normalise_market(
                r,
                series_ticker=lookup.get(r.get("event_ticker") or ""),
                tier_source=tier.value,
                snapshot_ts=snapshot,
            )
            for r in records
        ]
        written = self.store.write(frame(rows, "markets"), "markets")
        self.log.record(
            table="markets", target=target, endpoint=endpoint, tier=tier.value,
            status="ok" if rows else "empty", rows_fetched=len(rows),
            rows_written=written, started_at=started,
        )
        log.info(
            "markets[%s, %s]: fetched %d, new %d", target, tier.value, len(rows), written
        )
        return written

    def pull_markets_by_ticker(self, tickers: Iterable[str]) -> int:
        """Fetch specific markets by ticker, with cross-tier fallback.

        Used to backfill settlement data for markets referenced by candles or trades but
        missing from the markets table.
        """
        lookup = self.series_lookup()
        rows: list[dict[str, Any]] = []
        snapshot = datetime.now(UTC)
        for ticker in tickers:
            started = datetime.now(UTC)
            preferred = Tier.LIVE
            if self.cutoff:
                # We do not know the settlement time yet, so start live and let the
                # client's 404 fallback reach the archive.
                preferred = Tier.LIVE
            try:
                record = self.client.get_market(ticker, tier=preferred)
            except KalshiAPIError as exc:
                self.log.record(
                    table="markets", target=ticker, endpoint="/markets/{ticker}",
                    tier="both", status="error", error=str(exc), started_at=started,
                )
                log.warning("market %s unavailable on either tier: %s", ticker, exc)
                continue
            rows.append(
                normalise_market(
                    record,
                    series_ticker=lookup.get(record.get("event_ticker") or ""),
                    tier_source="lookup",
                    snapshot_ts=snapshot,
                )
            )
            self.log.record(
                table="markets", target=ticker, endpoint="/markets/{ticker}",
                tier="both", status="ok", rows_fetched=1, started_at=started,
            )
        return self.store.write(frame(rows, "markets"), "markets")

    # -- helpers -----------------------------------------------------------------

    def ensure_events_for_markets(self) -> int:
        """Fetch events referenced by stored markets but missing from the events table.

        Without this, markets pulled series-first have no authoritative series link.
        """
        markets = self.store.scan("markets").select("event_ticker").drop_nulls().unique().collect()
        known = set(self.series_lookup())
        missing = [t for (t,) in markets.iter_rows() if t not in known]
        if not missing:
            return 0
        log.info("fetching %d events missing from the events table", len(missing))
        rows = []
        for event_ticker in missing:
            try:
                rows.append(normalise_event(self.client.get_event(event_ticker)))
            except KalshiAPIError as exc:
                log.warning("event %s unavailable: %s", event_ticker, exc)
        return self.store.write(frame(rows, "events"), "events")


def iter_market_tickers(
    store: ParquetStore,
    *,
    series_tickers: Iterable[str] | None = None,
    statuses: Iterable[str] | None = None,
) -> Iterator[str]:
    """Stream market tickers from the stored markets table."""
    lf = store.scan("markets")
    if series_tickers:
        wanted = list(series_tickers)
        lf = lf.filter(
            pl.col("series_ticker").is_in(wanted)
            | pl.col("event_ticker")
            .map_elements(series_from_event_ticker, return_dtype=pl.Utf8)
            .is_in(wanted)
        )
    if statuses:
        lf = lf.filter(pl.col("status").is_in(list(statuses)))
    for (ticker,) in lf.select("ticker").unique().collect().iter_rows():
        yield ticker


def settlement_times(store: ParquetStore) -> dict[str, datetime | None]:
    """``ticker -> settlement_ts`` for routing candle pulls by tier."""
    df = store.scan("markets").select("ticker", "settlement_ts").unique().collect()
    return {row["ticker"]: row["settlement_ts"] for row in df.iter_rows(named=True)}
