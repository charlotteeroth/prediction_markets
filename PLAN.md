# PLAN

Architecture for the Kalshi data pipeline + strategy backtesting framework.
Written after verifying the API against live calls — see `docs/kalshi_api_notes.md`,
which should be read first because several findings there changed this design.

---

## Key decisions (and why)

### 1. Polars + PyArrow + DuckDB for data; NumPy inside the engine
**Decision:** polars for ingest/normalisation and Parquet IO, DuckDB for querying,
NumPy arrays inside the backtest loop. `DataLoader` returns polars frames with a
`.to_pandas()` escape hatch for notebooks.

**Why:** The brief requires "keep nulls as nulls" and "do not forward-fill". Polars has
true nulls distinct from NaN; pandas silently upcasts int columns containing nulls to
float and conflates NaN with missing — exactly the bug class we are trying to avoid with
null trade prices (which are extremely common: a market with quotes but no trades in a
given minute). Polars also has no row index, which removes a whole family of silent
misalignment bugs when joining candles to markets. DuckDB reads the Parquet files
directly, so the "query layer" is views, not a copy.

### 2. Event-driven engine (explicit bar loop), not vectorized
**Decision:** a strictly time-ordered loop over bars.

**Why:** almost everything the brief asks for is path-dependent: a shared capital pool
across markets, max position per market, max concurrent markets, fill size capped at a
fraction of that bar's volume, spread gating, time-to-expiry guards, and settlement.
Vectorised code expressing all of that becomes unreadable, and unreadable is where
lookahead bugs hide. A loop lets me enforce the no-lookahead rule *structurally*: the
engine hands the strategy a `BarState` that is a **read-only view truncated at bar t**, so
a strategy physically cannot see bar t+1. Performance is fine — features are vectorised
up-front in `prepare()`, the loop itself runs over NumPy arrays, and markets are
independent so the portfolio pass can parallelise.

### 3. Normalise candles by *shape*, not by endpoint
Historical and live candlestick endpoints return identical values under different field
names (`volume` vs `volume_fp`, `open` vs `open_dollars`). The parser accepts either
spelling and emits one canonical schema. This makes cross-tier fallback transparent and
survives Kalshi renaming the historical fields.

### 4. Route by cutoff, but always fall back
The live/historical boundary is soft: near the cutoff both tiers serve the same market,
deep history 404s on live. Cutoff decides which tier to *try first*; a 404/empty triggers
the other tier. The cutoff also moves during a long backfill, so a hard wall would break
mid-run.

### 5. Settlement payout from `settlement_value_dollars`
Not from `result`. Scalar-settled markets exist. `result` is the fallback.

### 6. `mve_filter=exclude` by default
Combo markets dominate the default market listing and are all zero-volume. They also have
leg semantics the single-market backtester does not model.

---

## Repository layout

```
src/pmkt/
  kalshi/          # API client: http, rate limiting, cutoff routing, pagination, parsers
  ingest/          # per-table pullers, Parquet writers, ingest_log, universes
  data/            # DuckDB views + DataLoader -> aligned frames per market
  features/        # bollinger, ema, zscore, returns, log-odds, spread, time-to-expiry
  strategies/      # one file per strategy, subclassing Strategy
  backtest/        # engine, execution, fees, portfolio, metrics, settlement
  analysis/        # reports, plots, sweeps, concentration, splits
  cli.py           # kalshi-pull + pmkt entry points (typer)
configs/           # YAML run configs
universes/         # named market-universe selections (YAML)
docs/              # api notes, data dictionary, assumptions
tests/fixtures/    # recorded API responses — no live calls in tests
```

Two CLIs, as the brief specifies: `kalshi-pull` (ingest/validate) and `pmkt` (backtest).

---

## Storage

- **Raw layer:** `data/raw/<table>/date=YYYY-MM-DD/*.parquet`, append-only, original API
  field names preserved alongside canonical ones so nothing is lost.
  - Partition date = the UTC date of the **record's own timestamp** (candle
    `end_period_ts`, trade `created_time`), not the pull date, so re-pulls land in the
    same partition and dedupe works.
- **Query layer:** `data/kalshi.duckdb` with views over the Parquet globs. Views are
  rebuilt (cheap) rather than materialised, so the DB never goes stale against the files.
- **Idempotency:** each writer dedupes on natural keys before writing, and `ingest_log`
  records every window so interrupted jobs resume. Natural keys:
  - `series`: `ticker`
  - `events`: `event_ticker`
  - `markets`: `ticker`
  - `candles_*`: `(ticker, end_period_ts)`
  - `trades`: `trade_id`
  - `orderbook_snapshots`: `(ticker, ts, side, price)`

Re-running a window rewrites that window's file deterministically rather than appending a
duplicate — "append-only" at the partition level, idempotent at the row level.

---

## Build stages

1. **Scaffold + API notes** ✅ (this commit)
2. **Metadata ingestion** — series, events, markets; universe selector + YAML universes
3. **Candles + trades** — cutoff routing, batch-first candle pulling, chunking,
   pagination, `ingest_log`, resume
4. **Validation report** — `kalshi-pull validate`
5. **Loaders + feature library**
6. **Backtest engine** — execution model, fee model, settlement, portfolio
7. **Strategies** — Bollinger mean-reversion, Bollinger breakout, buy-and-hold baseline;
   example run configs
8. **Tests + README**

**Checkpoint:** after stage 3 I will pull a handful of liquid markets over a few days of
1-minute candles and show the coverage report before anything larger. No large pull
without asking.

---

## Open questions (none blocking)

1. **Fee coefficient.** `kalshi.com` blocks automated fetches (429), so the official fee
   schedule could not be read. The implementation uses the widely-reported
   `0.07 × C × P × (1-P)` taker / `0.0175` maker formula, with the series multiplier pulled
   live from the API, flagged as an assumption in one swappable place. Paste the current
   schedule and I will replace the constant and its test vectors.
2. **Universe for the first real pull.** Default proposal: the top crypto series by volume
   (`KXBTC15M`, `KXBTCD`, `KXETH15M`), which are by far the most liquid and give dense
   1-minute coverage. Happy to use a different corner of the exchange.
3. **Scalar / floor markets.** Currently ingested and flagged, but excluded from the
   default universes, since partial-payout mechanics would distort hit-rate statistics.
4. **Fractional contracts.** Sizing is modelled in fractional contracts (min 0.01) to match
   the exchange. Say the word if you would rather force whole-contract sizing.
