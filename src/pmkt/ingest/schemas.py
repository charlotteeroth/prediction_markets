"""Canonical row schemas and the normalisers that produce them.

Every table keeps a ``raw_json`` column holding the verbatim API object, so the raw layer
preserves the original fields exactly even where the canonical schema renames, drops or
recombines them. Nothing is lost and schema drift stays recoverable after the fact.

Conventions:

* Prices and contract counts are ``Float64`` dollars / contracts, parsed from the API's
  fixed-point strings. Contracts are genuinely fractional (min 0.01), so these are not
  integers.
* Timestamps are ``Datetime("us", "UTC")``. The API mixes ISO strings (record fields,
  the cutoff) with Unix seconds (query params and ``end_period_ts``); both land here as
  UTC datetimes.
* Missing stays missing. Kalshi omits optional fields rather than sending null, so an
  absent key becomes ``None`` and never a zero or a forward-filled value.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import Any

import polars as pl

from pmkt.kalshi.parse import (
    log_unknown_fields,
    parse_decimal,
    parse_epoch,
    parse_ohlc,
    parse_ts,
    require,
)

TS = pl.Datetime("us", "UTC")

# --------------------------------------------------------------------------------------
# series
# --------------------------------------------------------------------------------------

SERIES_SCHEMA: dict[str, Any] = {
    "series_ticker": pl.Utf8,
    "title": pl.Utf8,
    "category": pl.Utf8,
    "categories": pl.List(pl.Utf8),
    "tags": pl.List(pl.Utf8),
    "frequency": pl.Utf8,
    "fee_type": pl.Utf8,
    "fee_multiplier": pl.Float64,
    "contract_url": pl.Utf8,
    "contract_terms_url": pl.Utf8,
    "settlement_sources": pl.Utf8,
    "volume": pl.Float64,
    "last_updated_ts": TS,
    "exchange_index": pl.Int64,
    "raw_json": pl.Utf8,
}

_SERIES_KNOWN = {
    "ticker", "title", "category", "categories", "tags", "frequency", "settlement_sources",
    "contract_url", "contract_terms_url", "product_metadata", "fee_type", "fee_multiplier",
    "additional_prohibitions", "volume_fp", "last_updated_ts", "exchange_index",
}


def normalise_series(obj: dict[str, Any]) -> dict[str, Any]:
    """Normalise one ``/series`` record.

    The identifier field is ``ticker``, not ``series_ticker`` — renamed here so the whole
    warehouse uses one spelling. ``fee_type``/``fee_multiplier`` are the authoritative fee
    inputs (events may override them); note a multiplier of exactly 0 is real and means a
    fee-free series, so it must not be coalesced away.
    """
    require(obj, ("ticker",), context="series")
    log_unknown_fields(obj, _SERIES_KNOWN, context="series")
    return {
        "series_ticker": obj["ticker"],
        "title": obj.get("title"),
        "category": obj.get("category"),
        "categories": obj.get("categories") or [],
        "tags": obj.get("tags") or [],
        "frequency": obj.get("frequency"),
        "fee_type": obj.get("fee_type"),
        "fee_multiplier": parse_decimal(obj.get("fee_multiplier")),
        "contract_url": obj.get("contract_url"),
        "contract_terms_url": obj.get("contract_terms_url"),
        "settlement_sources": json.dumps(obj.get("settlement_sources") or []),
        "volume": parse_decimal(obj.get("volume_fp")),
        "last_updated_ts": parse_ts(obj.get("last_updated_ts")),
        "exchange_index": obj.get("exchange_index"),
        "raw_json": json.dumps(obj, sort_keys=True),
    }


# --------------------------------------------------------------------------------------
# events
# --------------------------------------------------------------------------------------

EVENTS_SCHEMA: dict[str, Any] = {
    "event_ticker": pl.Utf8,
    "series_ticker": pl.Utf8,
    "title": pl.Utf8,
    "sub_title": pl.Utf8,
    "category": pl.Utf8,
    "strike_date": TS,
    "strike_period": pl.Utf8,
    "collateral_return_type": pl.Utf8,
    "mutually_exclusive": pl.Boolean,
    "fee_type_override": pl.Utf8,
    "fee_multiplier_override": pl.Float64,
    "settlement_sources": pl.Utf8,
    "last_updated_ts": TS,
    "exchange_index": pl.Int64,
    "raw_json": pl.Utf8,
}

_EVENTS_KNOWN = {
    "event_ticker", "series_ticker", "title", "sub_title", "category", "strike_date",
    "strike_period", "collateral_return_type", "mutually_exclusive", "product_metadata",
    "settlement_sources", "fee_type_override", "fee_multiplier_override", "last_updated_ts",
    "exchange_index", "markets", "milestones", "available_on_brokers",
}


def normalise_event(obj: dict[str, Any]) -> dict[str, Any]:
    """Normalise one ``/events`` record.

    Events are the authoritative link from market to series: market objects carry only
    ``event_ticker``. They also carry fee *overrides* that take precedence over the series
    fee when present.
    """
    require(obj, ("event_ticker",), context="events")
    log_unknown_fields(obj, _EVENTS_KNOWN, context="events")
    return {
        "event_ticker": obj["event_ticker"],
        "series_ticker": obj.get("series_ticker"),
        "title": obj.get("title"),
        "sub_title": obj.get("sub_title"),
        "category": obj.get("category"),
        "strike_date": parse_ts(obj.get("strike_date")),
        "strike_period": obj.get("strike_period") or None,
        "collateral_return_type": obj.get("collateral_return_type") or None,
        "mutually_exclusive": obj.get("mutually_exclusive"),
        "fee_type_override": obj.get("fee_type_override"),
        "fee_multiplier_override": parse_decimal(obj.get("fee_multiplier_override")),
        "settlement_sources": json.dumps(obj.get("settlement_sources") or []),
        "last_updated_ts": parse_ts(obj.get("last_updated_ts")),
        "exchange_index": obj.get("exchange_index"),
        "raw_json": json.dumps(obj, sort_keys=True),
    }


# --------------------------------------------------------------------------------------
# markets
# --------------------------------------------------------------------------------------

MARKETS_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "event_ticker": pl.Utf8,
    "series_ticker": pl.Utf8,
    "series_ticker_source": pl.Utf8,
    "market_type": pl.Utf8,
    "title": pl.Utf8,
    "subtitle": pl.Utf8,
    "yes_sub_title": pl.Utf8,
    "status": pl.Utf8,
    "status_group": pl.Utf8,
    "created_time": TS,
    "updated_time": TS,
    "open_time": TS,
    "close_time": TS,
    "expected_expiration_time": TS,
    "latest_expiration_time": TS,
    "settlement_timer_seconds": pl.Int64,
    "settlement_ts": TS,
    "settlement_value": pl.Float64,
    "settlement_bounds_type": pl.Utf8,
    "settlement_floor": pl.Float64,
    "result": pl.Utf8,
    "expiration_value": pl.Utf8,
    "occurrence_datetime": TS,
    "can_close_early": pl.Boolean,
    "early_close_condition": pl.Utf8,
    "notional_value": pl.Float64,
    "volume": pl.Float64,
    "volume_24h": pl.Float64,
    "open_interest": pl.Float64,
    "last_price": pl.Float64,
    "yes_bid": pl.Float64,
    "yes_ask": pl.Float64,
    "yes_bid_size": pl.Float64,
    "yes_ask_size": pl.Float64,
    "no_bid": pl.Float64,
    "no_ask": pl.Float64,
    "strike_type": pl.Utf8,
    "floor_strike": pl.Float64,
    "cap_strike": pl.Float64,
    "custom_strike": pl.Utf8,
    "functional_strike": pl.Utf8,
    "rules_primary": pl.Utf8,
    "rules_secondary": pl.Utf8,
    "price_level_structure": pl.Utf8,
    "price_ranges": pl.Utf8,
    "mve_collection_ticker": pl.Utf8,
    "is_provisional": pl.Boolean,
    "fee_waiver_expiration_time": TS,
    "exchange_index": pl.Int64,
    "tier_source": pl.Utf8,
    "snapshot_ts": TS,
    "raw_json": pl.Utf8,
}

_MARKETS_KNOWN = {
    "ticker", "event_ticker", "market_type", "title", "subtitle", "yes_sub_title",
    "no_sub_title", "created_time", "updated_time", "open_time", "close_time",
    "expected_expiration_time", "latest_expiration_time", "settlement_timer_seconds",
    "status", "yes_bid_dollars", "yes_bid_size_fp", "yes_ask_dollars", "yes_ask_size_fp",
    "no_bid_dollars", "no_ask_dollars", "last_price_dollars", "volume_fp", "volume_24h_fp",
    "result", "can_close_early", "open_interest_fp", "notional_value_dollars",
    "previous_yes_bid_dollars", "previous_yes_ask_dollars", "previous_price_dollars",
    "settlement_value_dollars", "settlement_ts", "settlement_bounds_type",
    "settlement_floor_dollars", "expiration_value", "occurrence_datetime",
    "fee_waiver_expiration_time", "early_close_condition", "strike_type", "floor_strike",
    "cap_strike", "functional_strike", "custom_strike", "rules_primary", "rules_secondary",
    "mve_collection_ticker", "mve_selected_legs", "allowed_leg_misses",
    "primary_participant_key", "price_level_structure", "price_ranges", "is_provisional",
    "exchange_index", "tick_size",
}

#: ``GET /markets?status=`` filter vocabulary -> the ``status`` values actually returned.
#: These are two different vocabularies, which is a documented trap: filtering on
#: ``settled`` returns markets whose stored status reads ``finalized``.
STATUS_FILTER_TO_STATUSES: dict[str, tuple[str, ...]] = {
    "unopened": ("initialized",),
    "open": ("active",),
    "paused": ("inactive",),
    "closed": ("closed", "determined", "disputed", "amended"),
    "settled": ("finalized",),
}

#: Reverse map: response status -> the filter group it belongs to.
STATUS_TO_GROUP: dict[str, str] = {
    status: group for group, statuses in STATUS_FILTER_TO_STATUSES.items() for status in statuses
}


def series_from_event_ticker(event_ticker: str | None) -> str | None:
    """Best-effort series from an event ticker: everything before the first hyphen.

    Only a fallback. ``events.series_ticker`` is authoritative; this exists for markets
    pulled without their event. Verified to work for both ``KXBTC15M-26OCT041945`` ->
    ``KXBTC15M`` and ``PRES-2024`` -> ``PRES``, but it is a convention, not a guarantee.
    """
    if not event_ticker:
        return None
    head = event_ticker.split("-", 1)[0]
    return head or None


def normalise_market(
    obj: dict[str, Any],
    *,
    series_ticker: str | None = None,
    tier_source: str | None = None,
    snapshot_ts: datetime | None = None,
) -> dict[str, Any]:
    """Normalise one market record from either tier (their schemas are identical).

    ``series_ticker`` should come from the events table when available; otherwise it is
    derived from the ticker and ``series_ticker_source`` records which path was used, so
    downstream code can tell a guess from a fact.
    """
    require(obj, ("ticker",), context="markets")
    log_unknown_fields(obj, _MARKETS_KNOWN, context="markets")

    event_ticker = obj.get("event_ticker")
    if series_ticker:
        source = "event"
    else:
        series_ticker = series_from_event_ticker(event_ticker)
        source = "ticker_prefix" if series_ticker else None

    status = obj.get("status")
    return {
        "ticker": obj["ticker"],
        "event_ticker": event_ticker,
        "series_ticker": series_ticker,
        "series_ticker_source": source,
        "market_type": obj.get("market_type"),
        "title": obj.get("title"),
        "subtitle": obj.get("subtitle"),
        "yes_sub_title": obj.get("yes_sub_title"),
        "status": status,
        "status_group": STATUS_TO_GROUP.get(status or ""),
        "created_time": parse_ts(obj.get("created_time")),
        "updated_time": parse_ts(obj.get("updated_time")),
        "open_time": parse_ts(obj.get("open_time")),
        "close_time": parse_ts(obj.get("close_time")),
        "expected_expiration_time": parse_ts(obj.get("expected_expiration_time")),
        "latest_expiration_time": parse_ts(obj.get("latest_expiration_time")),
        "settlement_timer_seconds": obj.get("settlement_timer_seconds"),
        "settlement_ts": parse_ts(obj.get("settlement_ts")),
        "settlement_value": parse_decimal(obj.get("settlement_value_dollars")),
        "settlement_bounds_type": obj.get("settlement_bounds_type") or None,
        "settlement_floor": parse_decimal(obj.get("settlement_floor_dollars")),
        "result": obj.get("result") or None,
        "expiration_value": obj.get("expiration_value") or None,
        "occurrence_datetime": parse_ts(obj.get("occurrence_datetime")),
        "can_close_early": obj.get("can_close_early"),
        "early_close_condition": obj.get("early_close_condition") or None,
        "notional_value": parse_decimal(obj.get("notional_value_dollars")),
        "volume": parse_decimal(obj.get("volume_fp")),
        "volume_24h": parse_decimal(obj.get("volume_24h_fp")),
        "open_interest": parse_decimal(obj.get("open_interest_fp")),
        "last_price": parse_decimal(obj.get("last_price_dollars")),
        "yes_bid": parse_decimal(obj.get("yes_bid_dollars")),
        "yes_ask": parse_decimal(obj.get("yes_ask_dollars")),
        "yes_bid_size": parse_decimal(obj.get("yes_bid_size_fp")),
        "yes_ask_size": parse_decimal(obj.get("yes_ask_size_fp")),
        "no_bid": parse_decimal(obj.get("no_bid_dollars")),
        "no_ask": parse_decimal(obj.get("no_ask_dollars")),
        "strike_type": obj.get("strike_type") or None,
        "floor_strike": parse_decimal(obj.get("floor_strike")),
        "cap_strike": parse_decimal(obj.get("cap_strike")),
        "custom_strike": json.dumps(obj["custom_strike"]) if obj.get("custom_strike") else None,
        "functional_strike": obj.get("functional_strike") or None,
        "rules_primary": obj.get("rules_primary"),
        "rules_secondary": obj.get("rules_secondary"),
        "price_level_structure": obj.get("price_level_structure"),
        "price_ranges": json.dumps(obj.get("price_ranges")) if obj.get("price_ranges") else None,
        "mve_collection_ticker": obj.get("mve_collection_ticker") or None,
        "is_provisional": obj.get("is_provisional"),
        "fee_waiver_expiration_time": parse_ts(obj.get("fee_waiver_expiration_time")),
        "exchange_index": obj.get("exchange_index"),
        "tier_source": tier_source,
        "snapshot_ts": snapshot_ts or datetime.now(UTC),
        "raw_json": json.dumps(obj, sort_keys=True),
    }


# --------------------------------------------------------------------------------------
# candlesticks
# --------------------------------------------------------------------------------------

CANDLES_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "end_period_ts": TS,
    "interval_minutes": pl.Int32,
    "yes_bid_open": pl.Float64,
    "yes_bid_high": pl.Float64,
    "yes_bid_low": pl.Float64,
    "yes_bid_close": pl.Float64,
    "yes_ask_open": pl.Float64,
    "yes_ask_high": pl.Float64,
    "yes_ask_low": pl.Float64,
    "yes_ask_close": pl.Float64,
    "price_open": pl.Float64,
    "price_high": pl.Float64,
    "price_low": pl.Float64,
    "price_close": pl.Float64,
    "price_mean": pl.Float64,
    "price_previous": pl.Float64,
    "volume": pl.Float64,
    "open_interest": pl.Float64,
    "tier_source": pl.Utf8,
    "raw_json": pl.Utf8,
}

_CANDLE_KNOWN = {
    "end_period_ts", "yes_bid", "yes_ask", "price", "volume", "volume_fp",
    "open_interest", "open_interest_fp",
}


def normalise_candle(
    obj: dict[str, Any],
    *,
    ticker: str,
    interval_minutes: int,
    tier_source: str | None = None,
) -> dict[str, Any]:
    """Normalise one candlestick from **either** tier.

    This is where the live/historical field-name divergence is absorbed. Live endpoints
    send ``volume_fp`` / ``open_interest_fp`` and ``*_dollars`` OHLC keys; the historical
    endpoint sends ``volume`` / ``open_interest`` and bare OHLC keys, with identical
    values. :func:`parse_ohlc` accepts either, so the output is tier-independent.

    ``price.*`` is null when no trades occurred in the period, and the sub-keys are
    *omitted* rather than null. Those nulls are preserved: a quoted-but-untraded minute is
    real information and must not become a forward-filled price.

    The live-only ``price.min``/``price.max`` are deliberately dropped: they do not exist
    on the historical tier, so keeping them would make the column's meaning depend on
    which endpoint happened to serve the row.
    """
    require(obj, ("end_period_ts",), context="candles")
    log_unknown_fields(obj, _CANDLE_KNOWN, context="candles")

    bid = parse_ohlc(obj.get("yes_bid"))
    ask = parse_ohlc(obj.get("yes_ask"))
    price = parse_ohlc(obj.get("price"))

    return {
        "ticker": ticker,
        "end_period_ts": parse_epoch(obj["end_period_ts"]),
        "interval_minutes": interval_minutes,
        "yes_bid_open": bid["open"],
        "yes_bid_high": bid["high"],
        "yes_bid_low": bid["low"],
        "yes_bid_close": bid["close"],
        "yes_ask_open": ask["open"],
        "yes_ask_high": ask["high"],
        "yes_ask_low": ask["low"],
        "yes_ask_close": ask["close"],
        "price_open": price["open"],
        "price_high": price["high"],
        "price_low": price["low"],
        "price_close": price["close"],
        "price_mean": price["mean"],
        "price_previous": price["previous"],
        "volume": parse_decimal(obj.get("volume_fp") if "volume_fp" in obj else obj.get("volume")),
        "open_interest": parse_decimal(
            obj.get("open_interest_fp") if "open_interest_fp" in obj else obj.get("open_interest")
        ),
        "tier_source": tier_source,
        "raw_json": json.dumps(obj, sort_keys=True),
    }


# --------------------------------------------------------------------------------------
# trades
# --------------------------------------------------------------------------------------

TRADES_SCHEMA: dict[str, Any] = {
    "trade_id": pl.Utf8,
    "ticker": pl.Utf8,
    "created_time": TS,
    "yes_price": pl.Float64,
    "no_price": pl.Float64,
    "count": pl.Float64,
    "taker_side": pl.Utf8,
    "taker_outcome_side": pl.Utf8,
    "taker_book_side": pl.Utf8,
    "is_block_trade": pl.Boolean,
    "tier_source": pl.Utf8,
    "raw_json": pl.Utf8,
}

_TRADES_KNOWN = {
    "trade_id", "ticker", "created_time", "yes_price_dollars", "no_price_dollars",
    "count_fp", "taker_side", "taker_outcome_side", "taker_book_side", "is_block_trade",
}


def normalise_trade(obj: dict[str, Any], *, tier_source: str | None = None) -> dict[str, Any]:
    """Normalise one trade. Live and historical trade schemas are identical.

    ``taker_side`` is deprecated in favour of ``taker_outcome_side``/``taker_book_side``
    and its removal window has already opened, so it is read opportunistically and the
    replacements are preferred. ``book_side`` maps fixed: ``bid`` is yes, ``ask`` is no.

    ``is_block_trade`` marks off-book / RFQ-negotiated prints. These are not accessible
    on-book liquidity, so downstream volume-based fill caps and validation can exclude
    them.
    """
    require(obj, ("trade_id", "ticker", "created_time"), context="trades")
    log_unknown_fields(obj, _TRADES_KNOWN, context="trades")
    return {
        "trade_id": obj["trade_id"],
        "ticker": obj["ticker"],
        "created_time": parse_ts(obj["created_time"]),
        "yes_price": parse_decimal(obj.get("yes_price_dollars")),
        "no_price": parse_decimal(obj.get("no_price_dollars")),
        "count": parse_decimal(obj.get("count_fp")),
        "taker_side": obj.get("taker_side"),
        "taker_outcome_side": obj.get("taker_outcome_side"),
        "taker_book_side": obj.get("taker_book_side"),
        "is_block_trade": obj.get("is_block_trade"),
        "tier_source": tier_source,
        "raw_json": json.dumps(obj, sort_keys=True),
    }


# --------------------------------------------------------------------------------------
# order book snapshots
# --------------------------------------------------------------------------------------

ORDERBOOK_SCHEMA: dict[str, Any] = {
    "ticker": pl.Utf8,
    "ts": TS,
    "side": pl.Utf8,
    "price": pl.Float64,
    "size": pl.Float64,
    "level": pl.Int32,
    "raw_json": pl.Utf8,
}


def normalise_orderbook(
    payload: dict[str, Any], *, ticker: str, ts: datetime | None = None
) -> list[dict[str, Any]]:
    """Flatten ``GET /markets/{ticker}/orderbook`` into one row per price level.

    Both arrays in the response are **bids**: there is no ask side. A NO bid at price p is
    economically a YES ask at 1 - p. We store the native two-sided-bid form (``side`` is
    ``yes`` or ``no``) and let the reader derive a one-sided ladder, so the stored data
    matches what the exchange actually said.

    There is no historical order-book archive, so this only ever accumulates depth from
    the moment the recorder starts running.
    """
    ts = ts or datetime.now(UTC)
    book = payload.get("orderbook_fp") or payload.get("orderbook") or {}
    rows: list[dict[str, Any]] = []
    for side, key in (("yes", "yes_dollars"), ("no", "no_dollars")):
        levels = book.get(key) or book.get(side) or []
        for level, entry in enumerate(levels):
            if not entry:
                continue
            price, size = entry[0], entry[1]
            rows.append(
                {
                    "ticker": ticker,
                    "ts": ts,
                    "side": side,
                    "price": parse_decimal(price),
                    "size": parse_decimal(size),
                    "level": level,
                    "raw_json": json.dumps(entry),
                }
            )
    return rows


# --------------------------------------------------------------------------------------
# ingest log
# --------------------------------------------------------------------------------------

INGEST_LOG_SCHEMA: dict[str, Any] = {
    "run_id": pl.Utf8,
    "table": pl.Utf8,
    "target": pl.Utf8,
    "window_start": TS,
    "window_end": TS,
    "endpoint": pl.Utf8,
    "tier": pl.Utf8,
    "interval_minutes": pl.Int32,
    "rows_fetched": pl.Int64,
    "rows_written": pl.Int64,
    "status": pl.Utf8,
    "error": pl.Utf8,
    "cutoff_market_settled_ts": pl.Utf8,
    "cutoff_trades_created_ts": pl.Utf8,
    "cutoff_orders_updated_ts": pl.Utf8,
    "cutoff_fetched_at": pl.Utf8,
    "started_at": TS,
    "finished_at": TS,
}

#: Natural keys used to deduplicate each table. Re-running a window must not duplicate.
NATURAL_KEYS: dict[str, tuple[str, ...]] = {
    "series": ("series_ticker",),
    "events": ("event_ticker",),
    "markets": ("ticker",),
    "candles_1m": ("ticker", "end_period_ts"),
    "candles_1h": ("ticker", "end_period_ts"),
    "candles_1d": ("ticker", "end_period_ts"),
    "trades": ("trade_id",),
    "orderbook_snapshots": ("ticker", "ts", "side", "price"),
    "ingest_log": ("run_id", "table", "target", "window_start", "interval_minutes"),
}

#: Column whose UTC date determines the Parquet partition, per table. Using the record's
#: own timestamp (not the pull time) means re-pulls land in the same partition, which is
#: what makes the row-level dedupe effective.
PARTITION_COLUMN: dict[str, str | None] = {
    "series": None,
    "events": None,
    "markets": None,
    "candles_1m": "end_period_ts",
    "candles_1h": "end_period_ts",
    "candles_1d": "end_period_ts",
    "trades": "created_time",
    "orderbook_snapshots": "ts",
    "ingest_log": "started_at",
}

TABLE_SCHEMAS: dict[str, dict[str, Any]] = {
    "series": SERIES_SCHEMA,
    "events": EVENTS_SCHEMA,
    "markets": MARKETS_SCHEMA,
    "candles_1m": CANDLES_SCHEMA,
    "candles_1h": CANDLES_SCHEMA,
    "candles_1d": CANDLES_SCHEMA,
    "trades": TRADES_SCHEMA,
    "orderbook_snapshots": ORDERBOOK_SCHEMA,
    "ingest_log": INGEST_LOG_SCHEMA,
}

#: Candle interval (minutes) -> table name.
CANDLE_TABLE: dict[int, str] = {1: "candles_1m", 60: "candles_1h", 1440: "candles_1d"}


def frame(rows: list[dict[str, Any]], table: str) -> pl.DataFrame:
    """Build a correctly-typed polars frame for ``table``, even from zero rows."""
    schema = TABLE_SCHEMAS[table]
    if not rows:
        return pl.DataFrame(schema=schema)
    return pl.DataFrame(rows, schema=schema)
