# Kalshi API notes

**Written:** 2026-12-04. **Verified against:** `https://docs.kalshi.com/openapi.yaml`
(`info.version: 3.39.0`), the `getting_started/*` doc pages, and **live calls to the
production API** made while writing this file. Every claim marked **[verified]** was
confirmed by an actual HTTP response, not just by reading docs.

Re-verify before trusting: Kalshi ships breaking-ish changes (field renames, new price
grids, new statuses) regularly, and the historical cutoff moves forward continuously.

---

## 1. Base URLs and auth

| Server | URL |
| --- | --- |
| Production (primary) | `https://external-api.kalshi.com/trade-api/v2` |
| Production (also supported) | `https://api.elections.kalshi.com/trade-api/v2` |
| Demo | `https://external-api.demo.kalshi.co/trade-api/v2` |

- The brief's assumed base URL is **correct** [verified].
- **Public market data needs no API key** [verified]: `GET /exchange/status`,
  `/historical/cutoff`, `/markets`, `/markets/trades`, `/historical/*`, candlesticks and
  `/markets/{ticker}/orderbook` all returned `200` with no `Authorization` header.
- Trading, portfolio, fills, positions and websockets need signed requests
  (RSA-PSS SHA-256 or Ed25519). We do not need any of that.

### Rate limits — the practical constraint is *unauthenticated* limits

The published tier table (Basic = 200 read tokens/s, most endpoints cost 10 tokens, so
~20 req/s) applies to **authenticated** requests. Unauthenticated requests are governed by
a **separate, unpublished, per-IP budget**.

> ⚠️ **Surprise / important.** We hit `429 {"error":{"code":"too_many_requests"}}` within
> the first handful of unauthenticated requests [verified]. This session runs behind a
> shared egress proxy, so the per-IP budget is shared with unrelated traffic and is
> effectively unpredictable. Treat the IP budget as scarce.

Consequences baked into the client:
- Conservative default token bucket (a few requests/second, configurable), not 20/s.
- Mandatory exponential backoff with jitter on `429`/`5xx`. There is no `Retry-After`
  header and no cooldown penalty — the bucket just refills.
- **Rate-limit headers are unavailable for market data** [verified]: responses carry
  `cache-control: public, max-age=1` and the docs state that publicly cacheable responses
  carry none of `X-RateLimit-Limit/Remaining/Reset/Cost`. Our `/historical/cutoff`
  response confirmed this — no rate-limit headers at all. So the client **cannot** steer
  off headers and must self-pace.
- Prefer batch endpoints to cut request count (see §4).

---

## 2. Historical vs live tiers — routing is subtler than expected

`GET /historical/cutoff` [verified], no auth. Response **as of 2026-12-04**:

```json
{
  "market_positions_last_updated_ts": "2026-10-05T00:00:00Z",
  "market_settled_ts":                "2026-10-05T00:00:00Z",
  "orders_updated_ts":                "2026-11-20T00:00:00Z",
  "trades_created_ts":                "2026-10-05T00:00:00Z"
}
```

> ⚠️ **Surprise 1 — these are ISO-8601 date-time strings, not Unix ints.** Every other
> timestamp *parameter* in the API is Unix seconds. Parse, don't assume.

> ⚠️ **Surprise 2 — candlesticks are routed by the MARKET's settlement time, not by the
> candle's own timestamp.** The docs are explicit: "Markets **and their candlesticks**
> that settled before this timestamp are only available via `GET /historical/markets`".
> So for candles the routing key is `market.settlement_ts` vs `market_settled_ts`, and a
> candle *window* is **never split** — the whole window for one market goes to one tier.
> The brief's plan to "split a window that straddles the cutoff" applies to **trades**
> (routed by individual trade fill time vs `trades_created_ts`), not to candles.

Cutoff fields that matter to us:

| Field | Partitioned by | Governs |
| --- | --- | --- |
| `market_settled_ts` | market settlement time | `markets` **and candlesticks** |
| `trades_created_ts` | individual trade fill time | `trades` |
| `orders_updated_ts` | order cancel/execute time | private orders — not used |
| `market_positions_last_updated_ts` | position update time | private positions — not used |

**Events and series are never partitioned** [verified] — always on the normal endpoints,
"even if their associated markets are older than the historical cutoff".

### The boundary is soft, and that changes the design

Empirical probes [verified]:

| Probe | Live endpoint | Historical endpoint |
| --- | --- | --- |
| `KXBTC15M-26OCT041945-45` (settled 2026-10-04, i.e. *just before* cutoff) | **200, full data** | 200, full data |
| `PRES-2024-DJT` (settled 2025-01) | **404 `not_found`** | 200, full data |

So near the cutoff both tiers serve the same market, while deep history is live-404. This
resolves the contradictory third-party reports (some say "200 + empty array", others say
"clean 404"): **what you actually get is 404 for deep history and a dual-served overlap
band near the boundary.**

Design consequence: **route by cutoff, but always fall back to the other tier** on
`404`/empty rather than trusting the cutoff as a hard wall. The cutoff moves forward
during long backfills, so a run that starts on one side can finish on the other.

I compared the two tiers candle-by-candle for the overlap market: **all 15 one-minute
candles were byte-identical in value across both endpoints** [verified] — only the field
*names* differ (§3). Fallback is therefore safe and lossless.

---

## 3. ⚠️ The biggest surprise: candlestick field names differ between tiers

Same market, same window, same values — **different field names**. [verified]

| | Live (`/series/{s}/markets/{t}/candlesticks`, `/markets/candlesticks`) | Historical (`/historical/markets/{t}/candlesticks`) |
| --- | --- | --- |
| quote OHLC | `yes_bid.open_dollars`, `.high_dollars`, `.low_dollars`, `.close_dollars` | `yes_bid.open`, `.high`, `.low`, `.close` |
| trade OHLC | `price.open_dollars` … `.mean_dollars`, `.previous_dollars`, **`.min_dollars`, `.max_dollars`** | `price.open` … `.mean`, `.previous` (**no min/max**) |
| volume | `volume_fp` | `volume` |
| open interest | `open_interest_fp` | `open_interest` |
| timestamp | `end_period_ts` (both) | `end_period_ts` (both) |

Raw proof — historical tier returns bare keys:

```json
{"end_period_ts": 1791157380, "open_interest": "1005434.27", "volume": "322735.55",
 "price": {"close":"0.0020","high":"0.0100","low":"0.0010","mean":"0.0024",
           "open":"0.0020","previous":"0.0020"},
 "yes_ask": {"close":"0.0020","high":"0.0100","low":"0.0020","open":"0.0030"},
 "yes_bid": {"close":"0.0010","high":"0.0070","low":"0.0010","open":"0.0020"}}
```

The brief's expectation ("`*_dollars` and `*_fp` fields") holds for the **live** tier only.

**Decision: normalize by shape, not by endpoint.** The parser accepts either key spelling
for every field (`open_dollars` or `open`, `volume_fp` or `volume`) and writes one
canonical schema. This also makes tier fallback transparent and survives Kalshi
eventually renaming the historical fields to match.

Also note:
- `price.*` sub-keys are **omitted entirely** (not `null`) when there were no trades —
  e.g. `previous_dollars` was absent on the first candle and present on the second
  [verified]. Absent must read as null.
- `end_period_ts` is the **inclusive end** of the period.
- Other names the brief guessed: the field is `end_period_ts`, not `period_end_ts`.

### Candlestick request limits [verified]

- `period_interval` ∈ `{1, 60, 1440}` minutes only.
- **Exactly 5,000 periods per request.** 5,000 → `200`; 6,000 →
  `400 {"details":"requested time range with candlesticks: 6000.000000, max candlesticks: 5000"}`.
  So the constraint is `(end_ts - start_ts) / (60 * period_interval) <= 5000`.
  At 1-minute bars that is ~3.47 days per request.
- `start_ts`/`end_ts` are **Unix seconds**; millisecond values are rejected with `400`.
- Candlesticks are **not** cursor-paginated — chunk by time window instead.
- `include_latest_before_start=true` (live endpoints only) prepends a **synthetic**
  candle projected forward from the last real one. That is a forward-fill. **We leave it
  `false`** — the brief requires missing intervals to stay missing.
- Candles only exist within a market's trading life: a 15-minute market returns ~15
  one-minute candles even if you ask for a 60-minute window [verified]. Gap detection
  must respect `open_time`/`close_time`.

---

## 4. Batch candlesticks — the efficiency lever

`GET /markets/candlesticks?market_tickers=A,B,...` [verified]

- Up to **100 tickers** per request.
- Budget is **10,000 periods total** = `(minutes / period_interval) × n_tickers`.
- Response groups by `markets[].market_ticker` + `markets[].candlesticks[]`, using the
  **live** (`_dollars`/`_fp`) naming.
- **It served archived markets fine** in my test [verified], so the overlap band works
  here too — but it is a live endpoint, so deep history still needs the per-ticker
  historical path.

This matters a lot for short-dated series: `KXBTC15M` markets live ~15 minutes, so ~16
one-minute candles each. One batch request covers ~100 markets. Without it, the same pull
is 100 requests against a scarce IP budget. **The candle puller uses batch first and falls
back to per-ticker historical.**

---

## 5. Prices, ticks and fractional contracts

### Fixed-point strings
- Prices: `*_dollars`, dollar strings, up to 4 decimals on input, **responses emit up to 6**.
- Contract counts: `*_fp`, strings, 2 decimals, min granularity **0.01 contracts**.
- The old integer-cent fields are gone. Cast to numeric on ingest (we use `Decimal` for
  parsing then store `Float64`).

> ⚠️ **Surprise — contracts are fractional.** Real trades with `count_fp: "0.02"` exist
> [verified]. Position sizing, fill caps and fee math must not assume integers.

### Price grids are not 1-cent
`price_level_structure` + `price_ranges[] = {start, end, step}` per market. Tick sizes run
from `$0.01` down to `$0.0001`, often **tapered** (finer near 0 and 1):

| Structure | Ticks |
| --- | --- |
| `linear_cent` | $0.01 flat |
| `tapered_deci_cent` | $0.001 below $0.10 / $0.01 mid / $0.001 above $0.90 |
| `center_deci_edge_centi_cent` | $0.0001 below $0.01 / $0.001 mid / $0.0001 above $0.99 |
| `center_whole_edge_half_cent` | $0.005 edges, $0.01 centre |

…and more; names follow `center_{c}_edge_{e}_cent` where `whole`=$0.01, `half`=$0.005,
`quint`=$0.002, `deci`=$0.001, `centi`=$0.0001. Observed live: quotes like `0.0960`,
`0.0530` [verified] — sub-cent is real.

**`price_ranges` is the source of truth**, not the structure name. The execution model
snaps simulated prices to the market's own grid.

---

## 6. Market, event, series schemas

Hierarchy `series → event → market` confirmed. Native identifiers preserved.

> ⚠️ **Surprise — `series_ticker` is NOT a field on the market object** [verified]. The
> market carries only `event_ticker`. Resolve series via `events.series_ticker`
> (authoritative). Ticker-prefix parsing works as a fallback (`KXBTC15M-26OCT041945-45` →
> event `KXBTC15M-26OCT041945` → series `KXBTC15M`; `PRES-2024-DJT` → `PRES-2024` →
> `PRES`) but is not guaranteed, so it is only a fallback with a warning.

> ⚠️ **Surprise — optional fields are omitted, not null** [verified]. A live open market
> returned 39 keys; the settled historical market returned 42 (adding `settlement_ts`,
> `settlement_value_dollars`, `floor_strike`). Documented fields such as
> `mve_collection_ticker`, `is_provisional`, `fee_waiver_expiration_time`, `subtitle` were
> absent entirely. **The parser must treat missing-as-null and only fail loudly on a small
> required core.**

### Status vocabulary is doubled

> ⚠️ **Surprise.** The `status` **filter** values and the `status` **response** values are
> different vocabularies.

| Filter value | Matches response status |
| --- | --- |
| `unopened` | `initialized` |
| `open` | `active` |
| `paused` | `inactive` |
| `closed` | past `close_time`, not yet finalized (`closed`, `determined`, `disputed`, `amended`) |
| `settled` | **`finalized`** |

So `--status settled` filters correctly but the stored `markets.status` reads
`finalized` [verified]. Both vocabularies are documented in the data dictionary.

`result` ∈ `yes` | `no` | **`scalar`**.

### Settlement is not always 1.0 / 0.0

> ⚠️ **Surprise.** Markets with `settlement_bounds_type: "floor"` have **scalar payouts**.
> `settlement_value_dollars` is the real per-contract YES payout, and
> `settlement_floor_dollars` is a guaranteed partial payout that Kalshi can raise
> mid-life. YES receives `settlement_value`, NO receives `1 - settlement_value`.

Our settled test markets returned `settlement_value_dollars` of exactly `"1.0000"` /
`"0.0000"` with `result` `yes`/`no` [verified], so the binary case is the norm — but the
backtest uses `settlement_value_dollars` when present and only falls back to
`result → 1.0/0.0`, flagging scalar markets in the trade log.

Also: settlement fees are zero for simple yes/no, may apply for sub-cent scalar
settlement; payout is rounded to whole cents.

### Multivariate (combo) markets flood the default listing

> ⚠️ **Surprise, and a real trap.** `GET /markets?status=open&limit=200` returned **200/200
> `KXMVECROSSCATEGORY*` combo markets, every one with `volume_fp: "0.00"`** [verified].
> Results are sorted newest-created-first, and combos are generated constantly.

`mve_filter=exclude` is therefore **the default** in our client. Combo markets also use the
finest price grid and have `mve_selected_legs`/`allowed_leg_misses` semantics that our
single-market backtester does not model.

### Other market fields worth capturing
- `notional_value_dollars` — do not hardcode $1 notional.
- `can_close_early` + `early_close_condition` — `close_time` can move **earlier**, so
  absent candles after an early close are legitimate, not gaps.
- `volume_fp` (lifetime) and `volume_24h_fp` (rolling) — liquidity filters use lifetime.
- `yes_bid_size_fp` / `yes_ask_size_fp` — top-of-book depth at snapshot time only.
- `rules_primary` / `rules_secondary`, `strike_type`, `floor_strike`, `cap_strike`,
  `custom_strike`, `functional_strike`.
- `exchange_index` — the exchange is **sharded**: `0` Default, `1` Combos,
  `2` Crypto & Commodities, `3` Tennis/Baseball/Basketball [verified].

### Events / series
- `events[]`: `event_ticker`, `series_ticker`, `title`, `sub_title`, `strike_date`,
  `strike_period`, `collateral_return_type`, `mutually_exclusive`, `settlement_sources`,
  `fee_type_override`, `fee_multiplier_override`.
- `mutually_exclusive: true` (`collateral_return_type: MECNET`) means at most one market in
  the event resolves YES — relevant to portfolio collateral, not modelled yet.
- `/events` **excludes** multivariate events (separate `/events/multivariate`), and
  `limit` max is **200**, not 1000.
- `series[]`: key is **`ticker`** (not `series_ticker`), plus `title`, `category`,
  `categories[]`, `tags[]`, `frequency`, `settlement_sources`, `contract_url`,
  **`fee_type`**, **`fee_multiplier`**, and `volume_fp` when `include_volume=true`.
- `/series` takes `category`/`tags` and is **not paginated**.

---

## 7. Fees

### What the API gives us (authoritative, per-series, pulled at ingest)
- `series.fee_type` ∈ `quadratic` | `quadratic_with_maker_fees` |
  `quadratic_with_combo_maker_fees` | `flat`
- `series.fee_multiplier` (float)
- `events.fee_type_override` / `fee_multiplier_override` — **override the series when set**
- `GET /series/fee_changes` and `GET /events/fee_changes` — *scheduled future* changes
  with `scheduled_ts`
- `markets.fee_waiver_expiration_time`

Verified live: all top crypto series are `fee_type=quadratic, fee_multiplier=1`, but
**`KXBTCY` has `fee_multiplier=0`** [verified] — i.e. genuinely fee-free. Multipliers
really do vary per series, so we pull them from the API rather than hardcoding.

### What the API does NOT give us: the base coefficient

> ⚠️ **Gap — could not verify.** The fee *formula* is not in the OpenAPI spec or anywhere
> in `docs.kalshi.com` (the docs index has only a "Fee Rounding" page, no fee schedule).
> It lives at `kalshi.com/fee-schedule` and `kalshi.com/docs/kalshi-fee-schedule.pdf`,
> and **both return `429` to every automated request** — Cloudflare bot protection, not a
> rate limit we can wait out. I did not retrieve the official document.

So the coefficient in `fees.py` comes from secondary sources, which agree with each other
but are **not authoritative**:

```
taker fee = ceil( multiplier × 0.07 × C × P × (1 - P) )
maker fee = ceil( multiplier × 0.0175 × C × P × (1 - P) )   # only on *_with_maker_fees series
```

This is implemented as a **clearly-flagged assumption** with the source and date in the
docstring, and the fee model is pluggable so it can be swapped in one place. **Please
paste the current schedule from `kalshi.com/fee-schedule` and I will replace the constant
and the test vectors.** Until then, treat absolute PnL as approximate; relative strategy
comparisons at a fixed fee assumption are still valid.

### Fee rounding (this *is* documented) [docs]
- Trade fee rounded **up** to `$0.000001`.
- Balances align to `$0.0001` (direct members) or `$0.01` (non-direct); a **rounding fee**
  restores that grid, and a per-order **accumulator** issues **rebates** so the total
  across fills converges to the single-fill cost.
- `net fee = trade_fee + rounding_fee - rebate`, always `>= 0`.
- We implement the headline trade fee and the per-order ceiling; the rounding-fee /
  rebate accumulator is documented in `docs/assumptions.md` as deliberately **not**
  modelled (it is a sub-cent effect that needs order-level fill sequencing).

---

## 8. Trades

`GET /markets/trades` (live) / `GET /historical/trades` (historical) — **identical
schemas** [verified], both cursor-paginated, `limit` max 1000.

```
trade_id, ticker, created_time, yes_price_dollars, no_price_dollars,
count_fp, taker_side (deprecated), taker_outcome_side, taker_book_side, is_block_trade
```

- `trade_id` is a **36-char UUID and is unique** — I pulled 1,000 trades and got 1,000
  distinct ids [verified]. Safe as the dedupe key.
- `yes_price + no_price == 1.0` exactly on all sampled trades [verified].
- `taker_side` is **deprecated** in favour of `taker_outcome_side` / `taker_book_side`;
  the docs promise only that it will not be removed *before 2026-05-28* — that date has
  passed, so we read the new fields and treat `taker_side` as optional.
- `book_side` mapping is fixed: **`bid ≡ yes`, `ask ≡ no`**.
- `is_block_trade` marks off-book / RFQ-negotiated trades. These do **not** represent
  accessible on-book liquidity, so the validator and any volume-based fill cap can exclude
  them (`is_block_trade=false` filter available server-side).
- Routing for trades **is** per-trade-timestamp, so a window straddling
  `trades_created_ts` genuinely must be split across both endpoints and concatenated.
- A non-existent `ticker` returns `200` with an empty list, not `404`. An undecodable
  `cursor` is **silently ignored and page 1 is returned** — a nasty infinite-loop risk, so
  the paginator asserts cursor progress and stops on repeats.

---

## 9. Order book

`GET /markets/{ticker}/orderbook` — no auth [docs/verified shape].

```json
{"orderbook_fp": {"yes_dollars": [["0.0100","200.00"], ...],
                  "no_dollars":  [["0.4200","13.00"], ...]}}
```

- **Both arrays are BIDS.** There is no ask array: a NO bid at price `p` *is* a YES ask at
  `1 - p`. The recorder stores the native two-sided-bid form and derives a YES ladder.
- Each level is `[price_dollars, count_fp]` as strings.
- **No historical order book archive exists** — confirmed, the brief is right. This is why
  the execution model must approximate depth from candle volume. The recorder exists to
  start accumulating depth from now on; it is **not run by default**.

---

## 10. Pagination

- Cursor-based: pass the previous response's `cursor`; **empty cursor = done**.
- `limit`: max 1000 for markets/trades, **max 200 for events**, no pagination on `/series`.
- `/markets` ordering: newest-created-first by default; with `min_updated_ts`/
  `max_updated_ts` it flips to oldest-updated-first. When `event_ticker` or `tickers` is
  the *only* filter, **everything is returned in one response, `limit` is ignored and the
  cursor comes back empty**.
- `/markets` timestamp filters are **mutually exclusive by group** and constrained by
  `status`: `min/max_created_ts` with `unopened|open|empty`; `min/max_close_ts` with
  `closed|empty`; `min/max_settled_ts` with `settled|empty`; `min/max_updated_ts` with
  *no* other filter except `mve_filter=exclude`.
- `/historical/markets` takes **`tickers` | `event_ticker` | `series_ticker` |
  `mve_filter` only — and they are mutually exclusive.**

> ⚠️ **Surprise — `/historical/markets` has NO time filters at all.** You cannot ask the
> archive for "settled markets between date A and date B". Deep-history universe discovery
> **must** go series-by-series (or event-by-event) and filter client-side on
> `settlement_ts`. This shapes the universe selector: a date range is a *post-filter*, and
> a series list is *required* for historical pulls.

---

## 10a. Findings from the first real pull (12 markets, 192 candles, 392k trades)

Verified by pulling `KXBTC15M` 1-minute candles and trades and running
`kalshi-pull validate`.

### ⚠️ Every market emits one post-close candle with an EMPTY BOOK

This is the most important practical finding so far, and it is 100% systematic:
**12 of 12 markets** had exactly one candle after `close_time` with

```
yes_bid_close = 0.0000   yes_ask_close = 1.0000   price_close = NULL   volume = 0
```

`bid 0 / ask 1` is an empty order book, not a price. Two consequences:

1. **A naive mid-price is `(0 + 1) / 2 = 0.50`.** On a market that expired at
   `0.0010`, that is a fabricated 50-cent jump at the exact moment of expiry — it would
   invent signals and fills at the worst possible bar. By contrast every in-life candle in
   the sample had a 1-cent median spread, so this bar is wildly out of family.
2. The `% of life covered` figure reads **106.7%** (16 candles over a 15-minute life),
   which is what surfaced it.

Handled by: `check_empty_book_candles` in the validator, and the loader dropping
post-close candles by default (`include_post_close=False`).

### Volume reconciles exactly across two independent endpoints

Summed candle `volume` matched summed trade `count` to floating-point precision
(|diff| ≈ 1e-9, 0.000%) for all 5 sampled markets. Candles and trades are served by
different endpoints, so this is a genuine end-to-end check that parsing, fixed-point
conversion and window alignment are all correct. Note the window alignment that makes it
work: a candle labelled `end_period_ts` covers `(end - interval, end]`, so the matching
trade window opens one interval *before* the first candle's label.

### Liquidity is extreme on these series

A single 15-minute `KXBTC15M` market trades ~5,000,000 contracts across ~56,000 trades.
All 180 in-life candles had a trade price (zero nulls) and a 1-cent median spread. So for
the top crypto series, "no quote" and "no trade" bars are essentially absent — but that is
a property of *these* series, not of Kalshi, and thinner markets will look very different.

### Request efficiency

The 12-market, 15-day candle pull cost **4 HTTP requests** (1 cutoff + 3 batch). Grouping
markets by trading window and merging into day buckets took the plan from 12 requests to 3.

---

## 11. Summary of corrections to the starting assumptions

| Assumption in the brief | Finding |
| --- | --- |
| Base URL `external-api.kalshi.com/trade-api/v2` | ✅ correct |
| Public data needs no key | ✅ correct |
| `/historical/cutoff` returns per-type cutoffs that move | ✅ correct — but **ISO strings**, not ints |
| Route per run, never hardcode | ✅ correct — and also **fall back across tiers**, the boundary is soft |
| Split a window straddling the cutoff | ✅ for **trades**; ❌ for **candles** (routed per-market by settlement time) |
| `period_interval` 1/60/1440 | ✅ correct |
| ~5,000 candle cap, 400 beyond | ✅ exactly 5,000 |
| `*_dollars` / `*_fp` fields | ⚠️ **live only** — historical candles use bare names |
| Candles have bid/ask/trade OHLC, volume, OI | ✅ plus `price.mean` (VWAP), `price.previous`, and live-only `min`/`max` |
| Old cent fields removed | ✅ correct |
| No historical order book | ✅ correct |
| series → event → market | ✅ — but market has **no `series_ticker`** |
| Settlement at 1.0 / 0.0 | ⚠️ usually, but **scalar settlement exists**; use `settlement_value_dollars` |
| Contracts are integers | ⚠️ **fractional**, min 0.01 |
| Prices on a 1-cent grid | ⚠️ grids go to **$0.0001**, often tapered |
| — | ⚠️ new: combo markets dominate default listings; use `mve_filter=exclude` |
| — | ⚠️ new: filter-status vocabulary ≠ response-status vocabulary |
| — | ⚠️ new: `/historical/markets` has no date filters |
| — | ⚠️ new: unauthenticated IP rate limit is tight and shared |
| — | ⚠️ new: every market emits one post-close candle with an empty book (bid 0 / ask 1), whose naive mid is a fake 0.50 |
| — | ⚠️ new: `/historical/markets` rejects `mve_filter` *together with* `series_ticker` — the four filters are mutually exclusive as a group |

---

## 12. Open items

1. **Fee coefficient unverified** — `kalshi.com` blocks automated fetches (429). Needs the
   official schedule pasted in, or an authenticated check.
2. Exact width of the live/historical overlap band is unknown; we rely on fallback rather
   than characterising it.
3. Unauthenticated rate limits are unpublished; our defaults are deliberately cautious and
   tuned by observation.
4. `taker_side` removal date has passed — may vanish without notice (we already prefer the
   replacements).
5. Whether the post-close empty-book candle also appears on 1-hour and 1-day bars is
   untested; only 1-minute bars have been pulled so far.
