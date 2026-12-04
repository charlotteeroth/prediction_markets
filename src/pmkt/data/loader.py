"""Loading aligned per-market bar data for features and backtests.

Design rules, all of which exist because of something verified in the data:

* **Post-close candles are dropped by default.** Every Kalshi market emits exactly one
  candle after ``close_time`` with ``yes_bid = 0.00`` and ``yes_ask = 1.00`` — an empty
  book, not a price. Its naive mid of 0.50 would fabricate a 50-cent jump at expiry.
* **Nothing is forward-filled silently.** A null trade price next to a live bid/ask means
  "quoted, not traded", which is real information. ``ffill_limit`` is opt-in and applies
  only to the chosen price basis.
* **Resampling to coarser bars is explicit.** 5m and 15m bars are not served by the API
  (only 1, 60 and 1440 minutes), so they are built here with documented aggregation rules.
* **Settlement data is carried but gated.** ``MarketData`` holds the settlement value for
  the engine to apply at expiry, and the strategy-facing view never exposes it.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from enum import Enum
from pathlib import Path
from typing import Any

import polars as pl

from pmkt.ingest.schemas import CANDLE_TABLE
from pmkt.ingest.storage import ParquetStore

log = logging.getLogger(__name__)


class PriceBasis(str, Enum):  # noqa: UP042 - str mixin keeps YAML/CLI round-tripping simple
    """Which price series a strategy reads.

    * ``MID`` — ``(yes_bid_close + yes_ask_close) / 2``. Smooth, but not tradable.
    * ``TRADE`` — ``price_close``, the last trade in the period. Tradable but **null
      whenever nobody traded**, which is common outside the most liquid series.
    * ``BID_ASK`` — no single series; features read bid and ask separately. Use when a
      strategy must reason about both sides.
    """

    MID = "mid"
    TRADE = "trade"
    BID_ASK = "bid_ask"


#: Aggregation rules for resampling to coarser bars. Bid/ask OHLC aggregate as OHLC;
#: volume sums; open interest takes the period's last value (it is a stock, not a flow).
_RESAMPLE_AGGS = {
    "open": "first",
    "high": "max",
    "low": "min",
    "close": "last",
}


@dataclass
class MarketData:
    """One market's bars plus the metadata the engine needs.

    ``bars`` is sorted by ``end_period_ts`` ascending with no duplicate timestamps.
    Settlement fields live here, **not** in the strategy-facing view, so a strategy cannot
    read the outcome before the engine applies it.
    """

    ticker: str
    bars: pl.DataFrame
    interval_minutes: int
    price_basis: PriceBasis
    series_ticker: str | None = None
    event_ticker: str | None = None
    open_time: datetime | None = None
    close_time: datetime | None = None
    settlement_ts: datetime | None = None
    #: Per-contract YES payout. Uses ``settlement_value_dollars`` when the exchange
    #: published it, since scalar markets do not settle at 1.0/0.0.
    settlement_value: float | None = None
    result: str | None = None
    settlement_bounds_type: str | None = None
    fee_type: str | None = None
    fee_multiplier: float | None = None
    price_ranges: str | None = None
    notional_value: float | None = None
    total_volume: float | None = None

    def __len__(self) -> int:
        return self.bars.height

    @property
    def is_scalar(self) -> bool:
        """True when this market can pay out between 0 and 1."""
        return self.settlement_bounds_type == "floor"

    @property
    def settled_payout(self) -> float | None:
        """Per-contract YES payout at settlement, or ``None`` if not settled.

        Prefers the exchange's own ``settlement_value``; falls back to mapping
        ``result`` onto 1.0/0.0 for plain binaries.
        """
        if self.settlement_value is not None:
            return self.settlement_value
        if self.result == "yes":
            return 1.0
        if self.result == "no":
            return 0.0
        return None

    def price(self, basis: PriceBasis | None = None) -> pl.Series:
        """The chosen price series."""
        basis = basis or self.price_basis
        if basis is PriceBasis.MID:
            return self.bars["mid"]
        if basis is PriceBasis.TRADE:
            return self.bars["price_close"]
        raise ValueError(f"{basis} has no single price series; read bid/ask separately")

    def describe(self) -> dict[str, Any]:
        bars = self.bars
        return {
            "ticker": self.ticker,
            "bars": bars.height,
            "interval_minutes": self.interval_minutes,
            "first": bars["end_period_ts"].min() if bars.height else None,
            "last": bars["end_period_ts"].max() if bars.height else None,
            "pct_with_trade": (
                round(float(bars["price_close"].is_not_null().mean() or 0) * 100, 1)
                if bars.height
                else None
            ),
            "median_spread": float(bars["spread"].median()) if bars.height else None,
            "settled_payout": self.settled_payout,
        }


class DataLoader:
    """Reads bars and market metadata out of the Parquet/DuckDB warehouse."""

    def __init__(self, store: ParquetStore | Path | str = "data"):
        self.store = store if isinstance(store, ParquetStore) else ParquetStore(store)
        self._market_cache: pl.DataFrame | None = None
        self._fee_cache: pl.DataFrame | None = None

    # -- metadata ----------------------------------------------------------------

    def markets(self) -> pl.DataFrame:
        if self._market_cache is None:
            self._market_cache = (
                self.store.read("markets").unique(subset=["ticker"], keep="last")
            )
        return self._market_cache

    def fee_inputs(self) -> pl.DataFrame:
        """``ticker -> (fee_type, fee_multiplier)`` with the event override applied.

        Event-level overrides beat the series default, which is exactly how Kalshi
        resolves them.
        """
        if self._fee_cache is None:
            markets = self.markets().select("ticker", "event_ticker", "series_ticker")
            events = self.store.read("events").unique(subset=["event_ticker"], keep="last")
            series = self.store.read("series").unique(subset=["series_ticker"], keep="last")
            joined = (
                markets.join(
                    events.select(
                        "event_ticker",
                        "series_ticker",
                        "fee_type_override",
                        "fee_multiplier_override",
                    ).rename({"series_ticker": "event_series_ticker"}),
                    on="event_ticker",
                    how="left",
                )
                .with_columns(
                    pl.coalesce("event_series_ticker", "series_ticker").alias("series_ticker_r")
                )
                .join(
                    series.select("series_ticker", "fee_type", "fee_multiplier").rename(
                        {"series_ticker": "series_ticker_r"}
                    ),
                    on="series_ticker_r",
                    how="left",
                )
            )
            self._fee_cache = joined.select(
                "ticker",
                pl.col("series_ticker_r").alias("series_ticker"),
                pl.coalesce("fee_type_override", "fee_type").alias("fee_type"),
                pl.coalesce("fee_multiplier_override", "fee_multiplier").alias("fee_multiplier"),
            )
        return self._fee_cache

    # -- bars --------------------------------------------------------------------

    def get_market(
        self,
        ticker: str,
        *,
        interval: int = 1,
        start: datetime | None = None,
        end: datetime | None = None,
        price_basis: PriceBasis | str = PriceBasis.MID,
        resample_to: int | None = None,
        include_post_close: bool = False,
        drop_empty_book: bool = True,
        ffill_limit: int = 0,
        require_quote: bool = False,
    ) -> MarketData:
        """Load one market's bars.

        Args:
            interval: Stored candle interval (1, 60 or 1440 minutes).
            resample_to: Optional coarser interval in minutes, built here because the API
                serves only 1/60/1440. Must be a multiple of ``interval``.
            include_post_close: Keep candles after ``close_time``. Default ``False``: every
                market emits one such candle with an empty book (bid 0 / ask 1) whose mid
                is a meaningless 0.50.
            drop_empty_book: Drop any bar quoting bid 0.00 against ask 1.00 wherever it
                occurs, not only after close.
            ffill_limit: Opt-in forward-fill depth for the chosen price basis. ``0`` means
                no filling — nulls stay null. Filled bars are marked ``price_filled``.
            require_quote: Drop bars with no bid and no ask at all.
        """
        basis = PriceBasis(price_basis)
        table = CANDLE_TABLE[interval]

        lf = self.store.scan(table).filter(pl.col("ticker") == ticker)
        if start is not None:
            lf = lf.filter(pl.col("end_period_ts") >= start)
        if end is not None:
            lf = lf.filter(pl.col("end_period_ts") <= end)
        bars = lf.collect().unique(subset=["end_period_ts"], keep="last").sort("end_period_ts")

        meta = self.markets().filter(pl.col("ticker") == ticker)
        info: dict[str, Any] = meta.row(0, named=True) if meta.height else {}

        bars = self._clean(
            bars,
            close_time=info.get("close_time"),
            include_post_close=include_post_close,
            drop_empty_book=drop_empty_book,
            require_quote=require_quote,
            ticker=ticker,
        )

        if resample_to is not None and resample_to != interval:
            bars = resample(bars, from_minutes=interval, to_minutes=resample_to)
            interval = resample_to

        bars = self._derive(bars, basis=basis, ffill_limit=ffill_limit)

        fees = self.fee_inputs().filter(pl.col("ticker") == ticker)
        fee_row: dict[str, Any] = fees.row(0, named=True) if fees.height else {}

        return MarketData(
            ticker=ticker,
            bars=bars,
            interval_minutes=interval,
            price_basis=basis,
            series_ticker=fee_row.get("series_ticker") or info.get("series_ticker"),
            event_ticker=info.get("event_ticker"),
            open_time=info.get("open_time"),
            close_time=info.get("close_time"),
            settlement_ts=info.get("settlement_ts"),
            settlement_value=info.get("settlement_value"),
            result=info.get("result"),
            settlement_bounds_type=info.get("settlement_bounds_type"),
            fee_type=fee_row.get("fee_type"),
            fee_multiplier=fee_row.get("fee_multiplier"),
            price_ranges=info.get("price_ranges"),
            notional_value=info.get("notional_value"),
            total_volume=info.get("volume"),
        )

    def get_markets(self, tickers: list[str], **kwargs: Any) -> dict[str, MarketData]:
        """Load several markets. Markets with no bars are omitted, with a warning."""
        out: dict[str, MarketData] = {}
        for ticker in tickers:
            md = self.get_market(ticker, **kwargs)
            if md.bars.is_empty():
                log.warning("%s has no bars in the requested window; skipping", ticker)
                continue
            out[ticker] = md
        return out

    def available_tickers(self, *, interval: int = 1) -> list[str]:
        table = CANDLE_TABLE[interval]
        df = self.store.scan(table).select("ticker").unique().collect()
        return sorted(t for (t,) in df.iter_rows())

    # -- internals ---------------------------------------------------------------

    @staticmethod
    def _clean(
        bars: pl.DataFrame,
        *,
        close_time: datetime | None,
        include_post_close: bool,
        drop_empty_book: bool,
        require_quote: bool,
        ticker: str,
    ) -> pl.DataFrame:
        if bars.is_empty():
            return bars
        before = bars.height

        if not include_post_close and close_time is not None:
            bars = bars.filter(pl.col("end_period_ts") <= close_time)
        if drop_empty_book:
            bars = bars.filter(
                ~(
                    (pl.col("yes_bid_close") == 0.0) & (pl.col("yes_ask_close") == 1.0)
                ).fill_null(False)
            )
        if require_quote:
            bars = bars.filter(
                pl.col("yes_bid_close").is_not_null() | pl.col("yes_ask_close").is_not_null()
            )

        dropped = before - bars.height
        if dropped:
            log.debug("%s: dropped %d post-close/empty-book bar(s)", ticker, dropped)
        return bars

    @staticmethod
    def _derive(bars: pl.DataFrame, *, basis: PriceBasis, ffill_limit: int) -> pl.DataFrame:
        """Add mid, spread and the strategy-facing ``price`` column."""
        if bars.is_empty():
            return bars.with_columns(
                [
                    pl.lit(None, dtype=pl.Float64).alias(c)
                    for c in ("mid", "spread", "price", "price_filled")
                ]
            )

        bars = bars.with_columns(
            ((pl.col("yes_bid_close") + pl.col("yes_ask_close")) / 2).alias("mid"),
            (pl.col("yes_ask_close") - pl.col("yes_bid_close")).alias("spread"),
        )

        source = {
            PriceBasis.MID: "mid",
            PriceBasis.TRADE: "price_close",
            PriceBasis.BID_ASK: "mid",
        }[basis]
        bars = bars.with_columns(pl.col(source).alias("price"))

        if ffill_limit > 0:
            bars = bars.with_columns(
                pl.col("price").is_null().alias("_was_null")
            ).with_columns(
                pl.col("price").forward_fill(limit=ffill_limit).alias("price")
            ).with_columns(
                (pl.col("_was_null") & pl.col("price").is_not_null()).alias("price_filled")
            ).drop("_was_null")
        else:
            bars = bars.with_columns(pl.lit(False).alias("price_filled"))
        return bars


def resample(bars: pl.DataFrame, *, from_minutes: int, to_minutes: int) -> pl.DataFrame:
    """Resample bars to a coarser interval.

    The API serves only 1, 60 and 1440-minute candles, so anything else (5m, 15m) is built
    here. Aggregation rules, applied to **right-labelled** windows so a bar stamped ``t``
    still covers ``(t - to_minutes, t]`` exactly as the API's own bars do:

    * bid/ask/trade ``open`` = first, ``high`` = max, ``low`` = min, ``close`` = last
    * ``volume`` = sum (a flow)
    * ``open_interest`` = last (a stock)
    * ``price_mean`` = volume-weighted mean of the sub-bars' means, so it stays a VWAP
    * nulls are **not** filled: a coarse bar whose sub-bars had no trades keeps a null
      trade price

    Raises if ``to_minutes`` is not a whole multiple of ``from_minutes``, since a partial
    multiple would silently misalign bar boundaries.
    """
    if to_minutes % from_minutes != 0:
        raise ValueError(
            f"cannot resample {from_minutes}m -> {to_minutes}m: "
            "the target must be a whole multiple of the source interval"
        )
    if bars.is_empty():
        return bars

    every = f"{to_minutes}m"
    aggs: list[pl.Expr] = []
    for prefix in ("yes_bid", "yes_ask", "price"):
        for field, how in _RESAMPLE_AGGS.items():
            col = f"{prefix}_{field}"
            if col not in bars.columns:
                continue
            expr = pl.col(col)
            agg = {
                "first": expr.drop_nulls().first(),
                "last": expr.drop_nulls().last(),
                "max": expr.max(),
                "min": expr.min(),
            }[how]
            aggs.append(agg.alias(col))
    aggs.append(pl.col("volume").sum().alias("volume"))
    aggs.append(pl.col("open_interest").drop_nulls().last().alias("open_interest"))
    if "price_mean" in bars.columns:
        # Volume-weight the sub-bar VWAPs so the result is still a VWAP.
        aggs.append(
            (
                (pl.col("price_mean") * pl.col("volume")).sum()
                / pl.col("volume").filter(pl.col("price_mean").is_not_null()).sum()
            ).alias("price_mean")
        )
    aggs.append(pl.col("ticker").first().alias("ticker"))
    aggs.append(pl.len().alias("source_bars"))

    out = (
        bars.sort("end_period_ts")
        .group_by_dynamic(
            "end_period_ts",
            every=every,
            period=every,
            label="right",
            closed="right",
        )
        .agg(aggs)
        .with_columns(pl.lit(to_minutes, dtype=pl.Int32).alias("interval_minutes"))
    )
    return out.sort("end_period_ts")
