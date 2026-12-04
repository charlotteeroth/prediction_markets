"""HTTP client for Kalshi's public market-data endpoints.

One shared ``httpx.Client`` with explicit timeouts, a token-bucket limiter, exponential
backoff on 429/5xx, and cursor pagination that is defensive about Kalshi's quirks:

* An undecodable ``cursor`` is **silently ignored and page 1 is returned**, which would
  loop forever. ``paginate`` therefore asserts cursor progress and stops on a repeat.
* An empty ``cursor`` means "done".
* ``/markets`` returns *everything in one page with an empty cursor* when ``event_ticker``
  or ``tickers`` is the only filter — handled naturally by the empty-cursor exit.
* Market data is ``cache-control: public`` and carries no ``X-RateLimit-*`` headers, so
  pacing is open-loop (see ratelimit.py).

Public market data needs no credentials; authenticated use is out of scope here.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Iterator
from datetime import UTC, datetime
from typing import Any

import httpx

from pmkt.kalshi.config import KalshiConfig
from pmkt.kalshi.cutoff import Cutoff, Tier
from pmkt.kalshi.ratelimit import TokenBucket, backoff_delay

log = logging.getLogger(__name__)

RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class KalshiAPIError(RuntimeError):
    """A non-retryable error response from the Kalshi API."""

    def __init__(
        self,
        status_code: int,
        path: str,
        code: str | None,
        message: str,
        details: str | None = None,
    ):
        self.status_code = status_code
        self.path = path
        self.code = code
        self.details = details
        super().__init__(
            f"{status_code} on {path}: {code or '?'} {message}"
            + (f" ({details})" if details else "")
        )


class NotFoundError(KalshiAPIError):
    """404 — on a live endpoint this usually means the record has been archived."""


class CandleLimitExceeded(KalshiAPIError):
    """400 because the request spanned more than the per-request candlestick cap."""


class KalshiClient:
    """Thin, synchronous client. Use as a context manager so the pool is closed."""

    def __init__(self, config: KalshiConfig | None = None, *, client: httpx.Client | None = None):
        self.config = config or KalshiConfig.from_env()
        self._bucket = TokenBucket(
            rate=self.config.rate_limit_rps, capacity=self.config.rate_limit_burst
        )
        self._owns_client = client is None
        self._client = client or httpx.Client(
            base_url=self.config.base_url,
            timeout=httpx.Timeout(self.config.timeout_s, connect=self.config.connect_timeout_s),
            headers={
                "Accept": "application/json",
                "User-Agent": self.config.user_agent,
                **self.config.extra_headers,
            },
            follow_redirects=True,
        )
        #: Counters for the run summary.
        self.stats: dict[str, int] = {"requests": 0, "retries": 0, "rate_limited": 0}

    def __enter__(self) -> KalshiClient:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._owns_client:
            self._client.close()

    # -- core request ----------------------------------------------------------

    def get(self, path: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        """GET ``path`` with rate limiting and retries, returning the parsed JSON body."""
        clean = {k: _render_param(v) for k, v in (params or {}).items() if v is not None}
        last_exc: Exception | None = None

        for attempt in range(self.config.max_retries + 1):
            self._bucket.acquire()
            self.stats["requests"] += 1
            try:
                response = self._client.get(path, params=clean)
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                if attempt >= self.config.max_retries:
                    break
                self._sleep_backoff(attempt, f"{type(exc).__name__} on {path}")
                continue

            if response.status_code < 400:
                return response.json()

            code, message, details = _error_fields(response)

            if response.status_code in RETRY_STATUS:
                if response.status_code == 429:
                    self.stats["rate_limited"] += 1
                    # Drain the bucket: our sustained rate is evidently above the
                    # unauthenticated IP budget right now.
                    self._bucket.penalise(self._bucket.capacity)
                if attempt >= self.config.max_retries:
                    last_exc = KalshiAPIError(response.status_code, path, code, message, details)
                    break
                self._sleep_backoff(attempt, f"{response.status_code} on {path}")
                continue

            if response.status_code == 404:
                raise NotFoundError(404, path, code, message, details)
            if response.status_code == 400 and "max candlesticks" in (details or ""):
                raise CandleLimitExceeded(400, path, code, message, details)
            raise KalshiAPIError(response.status_code, path, code, message, details)

        if isinstance(last_exc, KalshiAPIError):
            raise last_exc
        raise KalshiAPIError(
            0, path, "exhausted_retries", f"gave up after {self.config.max_retries} retries"
        ) from last_exc

    def _sleep_backoff(self, attempt: int, reason: str) -> None:
        delay = backoff_delay(
            attempt, base=self.config.backoff_base_s, cap=self.config.backoff_max_s
        )
        self.stats["retries"] += 1
        log.warning("%s — retrying in %.1fs (attempt %d)", reason, delay, attempt + 1)
        time.sleep(delay)

    # -- pagination --------------------------------------------------------------

    def paginate(
        self,
        path: str,
        params: dict[str, Any] | None = None,
        *,
        key: str,
        limit: int = 1000,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Yield every record under ``key``, following cursors.

        Stops on an empty cursor, on a repeated cursor (Kalshi silently restarts from page
        one when a cursor cannot be decoded, which would otherwise loop forever), or on an
        empty page.
        """
        params = dict(params or {})
        params["limit"] = limit
        seen_cursors: set[str] = set()
        pages = 0

        while True:
            payload = self.get(path, params)
            records = payload.get(key) or []
            yield from records
            pages += 1

            cursor = payload.get("cursor") or ""
            if not cursor:
                return
            if cursor in seen_cursors:
                log.warning(
                    "cursor %r repeated on %s after %d pages — stopping to avoid a loop",
                    cursor[:16],
                    path,
                    pages,
                )
                return
            if not records:
                log.warning("empty page with a non-empty cursor on %s — stopping", path)
                return
            if max_pages is not None and pages >= max_pages:
                return
            seen_cursors.add(cursor)
            params["cursor"] = cursor

    # -- endpoints ---------------------------------------------------------------

    def get_exchange_status(self) -> dict[str, Any]:
        return self.get("/exchange/status")

    def get_cutoff(self) -> Cutoff:
        """Fetch the current historical cutoff timestamps."""
        payload = self.get("/historical/cutoff")
        cutoff = Cutoff.from_response(payload, fetched_at=datetime.now(UTC))
        log.info(
            "cutoff: markets_settled=%s trades_created=%s",
            cutoff.market_settled_ts.isoformat(),
            cutoff.trades_created_ts.isoformat(),
        )
        return cutoff

    def iter_series(
        self, *, category: str | None = None, tags: str | None = None, include_volume: bool = True
    ) -> Iterator[dict[str, Any]]:
        """Series are not paginated and never partitioned by the cutoff."""
        payload = self.get(
            "/series",
            {"category": category, "tags": tags, "include_volume": include_volume},
        )
        yield from payload.get("series") or []

    def get_series(self, series_ticker: str, *, include_volume: bool = True) -> dict[str, Any]:
        payload = self.get(f"/series/{series_ticker}", {"include_volume": include_volume})
        return payload.get("series", payload)

    def iter_events(
        self,
        *,
        series_ticker: str | None = None,
        status: str | None = None,
        tickers: str | None = None,
        min_close_ts: int | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Events are always on the live endpoint, even for pre-cutoff markets.

        Note the page limit here is 200, not 1000.
        """
        yield from self.paginate(
            "/events",
            {
                "series_ticker": series_ticker,
                "status": status,
                "tickers": tickers,
                "min_close_ts": min_close_ts,
            },
            key="events",
            limit=200,
            max_pages=max_pages,
        )

    def get_event(self, event_ticker: str) -> dict[str, Any]:
        payload = self.get(f"/events/{event_ticker}", {"exclude_markets": True})
        return payload.get("event", payload)

    def iter_markets(
        self,
        *,
        tier: Tier = Tier.LIVE,
        status: str | None = None,
        series_ticker: str | None = None,
        event_ticker: str | None = None,
        tickers: str | None = None,
        mve_filter: str | None = "exclude",
        min_close_ts: int | None = None,
        max_close_ts: int | None = None,
        min_settled_ts: int | None = None,
        max_settled_ts: int | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Iterate markets from the chosen tier.

        ``mve_filter`` defaults to ``"exclude"``: multivariate (combo) markets otherwise
        dominate the listing — a live ``status=open`` page of 200 came back 200/200 combos,
        all with zero volume — and their leg semantics are not modelled downstream.

        The historical endpoint accepts **only** ``tickers`` | ``event_ticker`` |
        ``series_ticker`` | ``mve_filter``, and they are mutually exclusive. It has no
        time filters at all, so date ranges must be applied client-side.
        """
        if tier is Tier.HISTORICAL:
            rejected = {
                "status": status,
                "min_close_ts": min_close_ts,
                "max_close_ts": max_close_ts,
                "min_settled_ts": min_settled_ts,
                "max_settled_ts": max_settled_ts,
            }
            supplied = [k for k, v in rejected.items() if v is not None]
            if supplied:
                raise ValueError(
                    f"/historical/markets does not support {supplied}; "
                    "filter by series/event/tickers and apply date ranges client-side"
                )
            params = {
                "series_ticker": series_ticker,
                "event_ticker": event_ticker,
                "tickers": tickers,
            }
            if sum(1 for v in params.values() if v is not None) > 1:
                raise ValueError(
                    "/historical/markets filters are mutually exclusive: pass only one of "
                    "series_ticker, event_ticker, tickers"
                )
            # mve_filter is mutually exclusive with the other three here too, not just
            # with each other. Verified: passing series_ticker + mve_filter returns
            # 400 "tickers, event_ticker, series_ticker, and mve_filter filters are
            # mutually exclusive". So it can only be sent on an unfiltered listing;
            # otherwise combos are excluded client-side by the caller.
            if mve_filter == "exclude" and not any(params.values()):
                params["mve_filter"] = "exclude"
            elif mve_filter == "exclude":
                log.debug(
                    "dropping mve_filter on /historical/markets (mutually exclusive with "
                    "series/event/ticker filters); filter combos client-side instead"
                )
            path = "/historical/markets"
        else:
            params = {
                "status": status,
                "series_ticker": series_ticker,
                "event_ticker": event_ticker,
                "tickers": tickers,
                "mve_filter": mve_filter,
                "min_close_ts": min_close_ts,
                "max_close_ts": max_close_ts,
                "min_settled_ts": min_settled_ts,
                "max_settled_ts": max_settled_ts,
            }
            path = "/markets"

        yield from self.paginate(path, params, key="markets", limit=1000, max_pages=max_pages)

    def get_market(self, ticker: str, *, tier: Tier = Tier.LIVE) -> dict[str, Any]:
        """Fetch one market, falling back across tiers.

        The boundary is soft: markets near the cutoff are served by both tiers, deep
        history 404s on live. So we try the indicated tier and fall back on 404.
        """
        paths = (
            [f"/historical/markets/{ticker}", f"/markets/{ticker}"]
            if tier is Tier.HISTORICAL
            else [f"/markets/{ticker}", f"/historical/markets/{ticker}"]
        )
        last: NotFoundError | None = None
        for path in paths:
            try:
                payload = self.get(path)
            except NotFoundError as exc:
                last = exc
                log.debug("%s returned 404, trying the other tier", path)
                continue
            return payload.get("market", payload)
        raise last  # type: ignore[misc]

    def get_candlesticks(
        self,
        ticker: str,
        *,
        start_ts: int,
        end_ts: int,
        period_interval: int,
        tier: Tier = Tier.LIVE,
        series_ticker: str | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch candlesticks for one market, falling back across tiers.

        The live path needs ``series_ticker``; when it is unknown we go straight to the
        historical path, which does not. Field names differ between tiers but the parser
        normalises by shape, so either result is usable.
        """
        attempts: list[tuple[str, dict[str, Any]]] = []
        params = {
            "start_ts": start_ts,
            "end_ts": end_ts,
            "period_interval": period_interval,
        }
        hist = (f"/historical/markets/{ticker}/candlesticks", params)
        live = (
            (f"/series/{series_ticker}/markets/{ticker}/candlesticks", params)
            if series_ticker
            else None
        )
        if tier is Tier.HISTORICAL:
            attempts = [hist] + ([live] if live else [])
        else:
            attempts = ([live] if live else []) + [hist]

        last: NotFoundError | None = None
        for path, prm in attempts:
            try:
                payload = self.get(path, prm)
            except NotFoundError as exc:
                last = exc
                continue
            candles = payload.get("candlesticks")
            if candles:
                return candles
            # 200 with nothing: could be a genuinely empty window, or the wrong tier.
            # Keep trying; if every attempt is empty we return empty below.
        if last is not None and len(attempts) == 1:
            raise last
        return []

    def get_candlesticks_batch(
        self,
        tickers: list[str],
        *,
        start_ts: int,
        end_ts: int,
        period_interval: int,
    ) -> dict[str, list[dict[str, Any]]]:
        """Batch candlesticks for up to 100 tickers in one request.

        This is the main efficiency lever against a scarce unauthenticated IP budget: for
        short-dated series (a ``KXBTC15M`` market lives ~15 minutes, so ~16 one-minute
        candles) one request covers ~100 markets instead of 100 requests. Verified to serve
        archived markets too, but it is a live endpoint, so deep history still needs the
        per-ticker historical path.

        Returns ``{ticker: candles}``; tickers the endpoint omitted are absent.
        """
        if not tickers:
            return {}
        if len(tickers) > 100:
            raise ValueError(f"batch candlesticks accepts at most 100 tickers, got {len(tickers)}")
        payload = self.get(
            "/markets/candlesticks",
            {
                "market_tickers": ",".join(tickers),
                "start_ts": start_ts,
                "end_ts": end_ts,
                "period_interval": period_interval,
            },
        )
        return {
            m["market_ticker"]: m.get("candlesticks") or []
            for m in payload.get("markets") or []
            if m.get("market_ticker")
        }

    def iter_trades(
        self,
        *,
        ticker: str | None = None,
        min_ts: int | None = None,
        max_ts: int | None = None,
        tier: Tier = Tier.LIVE,
        is_block_trade: bool | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Iterate trades from one tier. Schemas are identical across tiers."""
        path = "/historical/trades" if tier is Tier.HISTORICAL else "/markets/trades"
        yield from self.paginate(
            path,
            {
                "ticker": ticker,
                "min_ts": min_ts,
                "max_ts": max_ts,
                "is_block_trade": is_block_trade,
            },
            key="trades",
            limit=1000,
            max_pages=max_pages,
        )

    def get_orderbook(self, ticker: str) -> dict[str, Any]:
        """Current order book. There is no historical book archive."""
        return self.get(f"/markets/{ticker}/orderbook")


def _render_param(value: Any) -> Any:
    """httpx renders Python bools as 'True'/'False'; Kalshi wants 'true'/'false'."""
    if isinstance(value, bool):
        return "true" if value else "false"
    return value


def _error_fields(response: httpx.Response) -> tuple[str | None, str, str | None]:
    try:
        body = response.json()
    except ValueError:
        return None, response.text[:200], None
    err = body.get("error") if isinstance(body, dict) else None
    if isinstance(err, dict):
        return err.get("code"), err.get("message", ""), err.get("details")
    return None, str(body)[:200], None
