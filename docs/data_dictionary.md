# Data dictionary

Every table and column in the Parquet layer, with the API field each came from and anything
non-obvious about it.

## Conventions that apply to every table

| Convention | Detail |
|---|---|
| **Prices** | Floats in `[0, 1]`, parsed from the API's fixed-point dollar strings (`"0.4700"` → `0.47`). Never cents. |
| **Contract counts** | Floats, **not integers**. Kalshi's fixed-point counts have a minimum granularity of 0.01, so fractional contracts are real: a recorded trade has `count_fp: "4579.77"`. |
| **Timestamps** | `Datetime(us, UTC)`, always timezone-aware. The API is inconsistent at source — `/historical/cutoff` returns ISO-8601 strings while candle `end_period_ts` is Unix seconds and every timestamp *parameter* is Unix seconds — and all of that is normalised here. |
| **Nulls** | A null means "the exchange sent no value". It is never coerced to `0.0`, because a null price (no quote) and a `0.0` price (quoted at zero) mean different things. Nothing is forward-filled at ingest. |
| **`raw_json`** | Every row carries the original API object. If a field is added upstream, or one of these normalisations turns out to be wrong, the data can be re-derived without re-fetching. |
| **`tier_source`** | Which endpoint served the row (`live`, `historical`, `live_batch`, …). Kept because the two tiers spell fields differently, and a bug in one normalisation path is traceable only if you know which path ran. |
| **Partitioning** | `data/raw/<table>/date=YYYY-MM-DD/part.parquet`, by the row's own date. |

### Candle timestamps are right-labelled

`end_period_ts` is the **end** of the period. A 1-minute candle stamped `12:05:00` covers
`(12:04, 12:05]`. Treating it as the start would shift every bar one period into the past —
a one-bar lookahead that is invisible on a chart and fatal in a backtest.

### Every market emits one post-close candle with an empty book

Verified on all 12 smoke-test markets: after `close_time` there is one candle quoting
`yes_bid 0.0000` against `yes_ask 1.0000`. That is an empty book, not a 50-cent market, but
its naive mid is a plausible-looking `0.50` at the exact moment the outcome is known. The
loader drops these by default (`drop_empty_book=True`) and the validator counts them.

---

## `series`

One row per series. Natural key: `series_ticker`.

| Column | Type | Source | Notes |
|---|---|---|---|
| `series_ticker` | String | `ticker` | e.g. `KXBTC15M`. |
| `title` | String | `title` | |
| `category` | String | `category` | Single category; `categories` is the newer list form. |
| `categories` | List(String) | `categories` | |
| `tags` | List(String) | `tags` | |
| `frequency` | String | `frequency` | e.g. `daily`, `every 15 minutes`. |
| `fee_type` | String | `fee_type` | One of `quadratic`, `quadratic_with_maker_fees`, `quadratic_with_combo_maker_fees`, `flat`. Drives which fee model applies. |
| `fee_multiplier` | Float64 | `fee_multiplier` | **A real `0` occurs** — the recorded `KXBTCY` series has `fee_multiplier: 0`, meaning no fees. Any `multiplier or 1.0` idiom would silently reinstate them. |
| `contract_url`, `contract_terms_url` | String | | |
| `settlement_sources` | String | `settlement_sources` | JSON, preserved as text. |
| `volume` | Float64 | `volume` | Only present when requested with `include_volume`. |
| `last_updated_ts` | Datetime | `last_updated_ts` | |
| `exchange_index` | Int64 | | |

## `events`

One row per event. Natural key: `event_ticker`.

| Column | Type | Source | Notes |
|---|---|---|---|
| `event_ticker` | String | `event_ticker` | |
| `series_ticker` | String | `series_ticker` | |
| `title`, `sub_title` | String | | |
| `category` | String | | |
| `strike_date` | Datetime | `strike_date` | |
| `strike_period` | String | `strike_period` | |
| `collateral_return_type` | String | | |
| `mutually_exclusive` | Boolean | | True for multi-strike events where exactly one market resolves yes. |
| `fee_type_override` | String | `fee_type` | **Overrides the series value.** Events may set their own fee type; the loader applies the override where present. |
| `fee_multiplier_override` | Float64 | `fee_multiplier` | As above. |
| `settlement_sources` | String | | JSON as text. |
| `last_updated_ts` | Datetime | | |
| `exchange_index` | Int64 | | |

## `markets`

One row per market, as last seen. Natural key: `ticker`.

### Identity and lifecycle

| Column | Type | Notes |
|---|---|---|
| `ticker` | String | e.g. `KXBTC15M-26OCT041945-45`. |
| `event_ticker`, `series_ticker` | String | |
| `series_ticker_source` | String | `api` when the field was returned, `derived` when parsed from the event ticker. `/historical/markets` omits `series_ticker`, so it is reconstructed — this column records which happened. |
| `market_type` | String | `binary`, `scalar`. |
| `title`, `subtitle`, `yes_sub_title` | String | |
| `status` | String | Response vocabulary: `initialized`, `active`, `inactive`, `closed`, `determined`, `disputed`, `amended`, `finalized`. |
| `status_group` | String | The **filter** vocabulary (`unopened`, `open`, `paused`, `closed`, `settled`), which is a different set of words from `status`. Mapped here so a universe filter and a stored row can be compared. |
| `created_time`, `updated_time` | Datetime | |
| `open_time`, `close_time` | Datetime | Trading window. Used to clip candle requests. |
| `expected_expiration_time`, `latest_expiration_time` | Datetime | |
| `can_close_early` | Boolean | |
| `early_close_condition` | String | |
| `is_provisional` | Boolean | |
| `snapshot_ts` | Datetime | When this row was fetched. Market rows are mutable upstream; this says how stale it is. |

### Settlement

| Column | Type | Notes |
|---|---|---|
| `settlement_ts` | Datetime | **Routes this market's tier**, and all of its candlesticks with it. |
| `settlement_value` | Float64 | From `settlement_value_dollars`. The authoritative payout. For scalar markets it is strictly between 0 and 1. |
| `settlement_bounds_type` | String | `default` for plain binaries; **`floor` means scalar**, so settlement is not 1.0/0.0. |
| `settlement_floor` | Float64 | From `settlement_floor_dollars`. |
| `settlement_timer_seconds` | Int64 | |
| `result` | String | `yes`, `no`, or empty. Only correct for binaries — use `settlement_value` first. |
| `expiration_value` | String | |
| `occurrence_datetime` | Datetime | |

### Quotes and size (snapshot, not history)

| Column | Type | Notes |
|---|---|---|
| `last_price` | Float64 | |
| `yes_bid`, `yes_ask`, `no_bid`, `no_ask` | Float64 | Top of book at `snapshot_ts` only. For history, use the candle tables. |
| `yes_bid_size`, `yes_ask_size` | Float64 | |
| `volume`, `volume_24h` | Float64 | |
| `open_interest` | Float64 | |
| `notional_value` | Float64 | Payout per contract, usually 1.0. |

### Strike and pricing structure

| Column | Type | Notes |
|---|---|---|
| `strike_type` | String | `greater`, `less`, `between`, `custom`, … |
| `floor_strike`, `cap_strike` | Float64 | |
| `custom_strike`, `functional_strike` | String | JSON as text. |
| `price_ranges` | String | JSON array of `{start, end, step}`. **The real tick grid**, often tapered: $0.0001 steps near the extremes, $0.01 in the middle. The execution model snaps to this. |
| `price_level_structure` | String | A label (e.g. `tapered`), *not* a grid. Do not key behaviour on it — read `price_ranges`. |
| `rules_primary`, `rules_secondary` | String | |
| `mve_collection_ticker` | String | Non-null for multivariate/combo markets. Universes exclude these by default: they flood default listings and their fee treatment differs. |
| `fee_waiver_expiration_time` | Datetime | |

## `candles_1m` / `candles_1h` / `candles_1d`

One row per market per period. Natural key: `(ticker, end_period_ts)`.
Three tables rather than one with an interval column, so a query for 1-minute bars never
scans daily data.

| Column | Type | Notes |
|---|---|---|
| `ticker` | String | |
| `end_period_ts` | Datetime | **Period end** (see above). |
| `interval_minutes` | Int32 | 1, 60 or 1440. Redundant with the table name, kept so a concatenation of tables stays self-describing. |
| `yes_bid_open/high/low/close` | Float64 | Best YES bid OHLC within the period. |
| `yes_ask_open/high/low/close` | Float64 | Best YES ask OHLC. |
| `price_open/high/low/close` | Float64 | **Traded** price OHLC. All null when no trades occurred in the period — which is common, and must not be confused with a price of zero. |
| `price_mean` | Float64 | Volume-weighted mean traded price for the period. |
| `price_previous` | Float64 | Prior period's close, as sent. Historical-tier only. |
| `volume` | Float64 | Contracts traded in the period. Reconciles with the `trades` table to ~1e-9. |
| `open_interest` | Float64 | Contracts outstanding at period end. A stock, not a flow — resampling takes the last, never the sum. |

**Field names differ between tiers and the values are identical.** Live endpoints send
`volume_fp`, `open_interest_fp` and `*_dollars` OHLC keys (plus `min`/`max`); the historical
endpoint sends bare names. Normalisation is by *shape*, not by endpoint, so neither
spelling reaches storage. Live-only `price.min`/`price.max` are deliberately dropped, since
they have no historical-tier counterpart and a column that exists for half the rows is worse
than no column.

## `trades`

One row per public trade. Natural key: `trade_id`.

| Column | Type | Notes |
|---|---|---|
| `trade_id` | String | UUID. |
| `ticker` | String | |
| `created_time` | Datetime | Fill time. **Routes this trade's tier** — which is why trade windows split at the cutoff and candle windows do not. |
| `yes_price`, `no_price` | Float64 | Verified: `yes + no == 1` for all 392,208 trades ingested. |
| `count` | Float64 | Contracts. Fractional. |
| `taker_outcome_side` | String | `yes`/`no`. Preferred. |
| `taker_book_side` | String | `bid`/`ask`. |
| `taker_side` | String | **Deprecated upstream**, removal window already open. Read opportunistically; prefer the two above. |
| `is_block_trade` | Boolean | |

## `orderbook_snapshots` (optional)

Natural key: `(ticker, ts, side, price)`. One row per price level per snapshot.

**There is no historical order-book archive.** Kalshi serves only the current book, so this
table is only ever as deep as your own recording. The recorder exists but does not run by
default — a snapshot you did not take cannot be backfilled later.

| Column | Type | Notes |
|---|---|---|
| `ticker` | String | |
| `ts` | Datetime | When *we* captured it, not an exchange timestamp. |
| `side` | String | `yes` or `no`. |
| `price`, `size` | Float64 | |
| `level` | Int32 | 0 is top of book. |

## `ingest_log`

One row per fetch attempt. Natural key:
`(run_id, table, target, window_start, interval_minutes)`.
This is what makes a backfill resumable: a killed run restarts from the first target
without a completed row.

| Column | Type | Notes |
|---|---|---|
| `run_id` | String | One per CLI invocation. |
| `table`, `target` | String | What was being filled, and for which ticker/series. |
| `window_start`, `window_end` | Datetime | Requested window. |
| `endpoint`, `tier` | String | Which URL and which tier actually served it. |
| `interval_minutes` | Int32 | |
| `rows_fetched` | Int64 | Rows the API returned. |
| `rows_written` | Int64 | Rows that were **new**. Equal counts mean first ingest; `rows_written = 0` with `rows_fetched > 0` is the signature of a correctly idempotent re-run. |
| `status` | String | `ok`, `empty`, `error`. |
| `error` | String | |
| `cutoff_*_ts` | String | **The cutoff in force for this run**, recorded because it moves. Without it, a routing decision made last month cannot be explained today. |
| `started_at`, `finished_at` | Datetime | |

---

## DuckDB views

`data/kalshi.duckdb` holds views over the Parquet globs — no copied data, so the dashboard
can read while ingestion writes.

| View | Purpose |
|---|---|
| `series`, `events`, `markets`, `candles_1m`, `candles_1h`, `candles_1d`, `trades`, `ingest_log` | One per table, straight over the Parquet files. |
| `markets_enriched` | `markets` joined to its series and event, with category resolved. |
| `market_fees` | The effective fee type and multiplier per market, with the event override applied over the series default. Built as a view because getting that precedence wrong is easy and it should be resolved in exactly one place. |

## Backtest outputs

`runs/<timestamp>-<name>/`:

| File | Contents |
|---|---|
| `config.json` | The config as given, plus git revision and Python version. |
| `tickers.txt` | The **resolved** market list. A universe is a query against stored markets, so the filter alone does not reproduce a run. |
| `trades.parquet` / `.csv` | One row per completed round trip. |
| `equity.parquet` | Realised equity by exit time, with running peak and drawdown. Time column is `ts`. |
| `metrics.json` | Headline metrics, cost attribution, concentration, blocked-action counts. |
| `breakdowns/*.csv` | Net PnL by price bucket, time-to-expiry bucket, spread bucket and series. |
| `splits.json` / `.csv` | Train/test or walk-forward results. |
| `sweep.json` / `.csv` | Parameter grid, best eligible point, and a stability summary. |
| `lookahead_guard.json` | Guard verdict: `pass`, `fail`, or `inconclusive`. |
| `plots/*.png` | Equity curve, cost waterfall, breakdowns, sweep heatmap. |
| `report.md` | Human-readable summary. |
