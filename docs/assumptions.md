# Assumptions in the execution and fee models

Everything here is a modelling choice that could make a backtest wrong. Each entry says what
is assumed, which way the error points, and what it would take to fix.

The short version: **relative comparisons between strategies are more trustworthy than
absolute PnL.** Several of the items below shift every result in the same direction, so
rankings survive them where dollar figures do not.

---

## 1. Fee coefficients are unverified

Kalshi's fee formula is documented and implemented exactly:

```
fee = ceil(multiplier x coefficient x contracts x price x (1 - price))
```

The *formula* is from the API docs. The **base coefficient is not verified**. It is
published only at `kalshi.com/fee-schedule`, which sits behind Cloudflare bot protection
(HTTP 429 to any automated client — not a rate limit that waiting clears). The constants in
`src/pmkt/backtest/fees.py` are:

| Constant | Value | Status |
|---|---|---|
| `TAKER_COEFFICIENT` | 0.07 | **UNVERIFIED** |
| `MAKER_COEFFICIENT` | 0.0175 | **UNVERIFIED** |

**Direction of error:** unknown, but it scales linearly, so it moves all strategies' fees by
the same factor. A strategy that is unprofitable at 0.07 and profitable at 0.035 is a
strategy whose edge is entirely inside the fee uncertainty — the sweep and the cost
attribution are there to make that visible.

**To fix:** paste the current schedule and replace the two constants. The model is
pluggable (`FeeModel`), and `PerContractFees` exists specifically to stress-test a different
cost structure. The tests pin the formula's *shape* — peak at $0.50, linear in contracts,
rounds up — so correcting the coefficient breaks nothing.

## 2. Fee rounding is per trade, not accumulated

Fees round **up** to the cent, per fill. Kalshi may maintain a sub-cent accumulator across
fills within an order; if so, this slightly **overstates** fees on strategies that fill in
many small pieces. `round_to=1e-6` disables rounding to bound the effect.

## 3. Settlement is free

`settlement_fee()` returns 0.0. Kalshi charges nothing to settle a plain yes/no
determination. For scalar markets the docs note fees "may apply for sub-cent scalar
settlement" but publish no formula, so **nothing is charged rather than a plausible guess
being invented**. Scalar trades are flagged `is_scalar` in the trade log so the omission is
visible rather than buried.

**Direction of error:** understates costs for scalar markets only. Universes exclude scalar
markets by default (`exclude_scalar`).

## 4. The backtest's own orders do not move the market

The largest assumption here. Fills take the quoted bid or ask as given, with no impact.
Mitigations, none of which is a substitute for real execution:

| Control | Default | What it does |
|---|---|---|
| `max_volume_fraction` | 0.10 | Fill at most 10% of the period's traded volume. |
| `max_spread` | 0.05 | Skip entries when the book is wider than 5 cents. |
| `require_quote` | true | Skip bars with no quote at all. |
| `slippage` | 0.0 | Flat adverse adjustment, off by default. |
| `snap_to_tick` | true | Round to the market's real tick grid, always against the trader. |

**Direction of error: optimistic**, and increasingly so with size. On a venue where a
15-minute market's whole life is a few thousand contracts, a strategy sized at 1,000
contracts is a meaningful share of the book. Treat the volume cap as the binding constraint
it is, and read `blocked` counts in the run summary — a strategy whose results depend on
fills that were capped away is not a strategy.

## 5. Quotes within a candle are reduced to four numbers

A 1-minute candle gives bid OHLC and ask OHLC, not the sequence. The engine executes against
the period's **close** quotes. So:

- A touch of the bid *high* mid-period is not tradeable in this model, even though it
  happened.
- Within one period the bid high can legitimately exceed the ask low, because they occurred
  at different instants. The validator deliberately does **not** flag that as a crossed
  book; it checks crossing on closes only.

**Direction of error:** both ways, roughly unbiased, but it adds variance — a strategy whose
edge lives inside a single minute cannot be evaluated at 1-minute resolution at all.

## 6. Signal-to-fill delay is exactly one bar

`execution_delay_bars` defaults to 1 and the engine refuses 0. A signal computed on bar *t*
fills against bar *t+1*'s quotes. Real latency is well under a minute, so at 1-minute bars
this is **pessimistic**; at daily bars it is wildly so.

This is the one assumption that is deliberately conservative, because the alternative is
lookahead, and a backtest with lookahead is not pessimistic or optimistic — it is worthless.
`analysis/guard.py` verifies the property holds behaviourally, not just structurally.

## 7. Shared-capital mode sequences markets rather than interleaving them

`PortfolioBacktest(mode="shared")` steps market-by-market in order of first bar, rolling
realised PnL into the next. It does **not** interleave bars across markets on a global clock,
so two markets opening in the same minute are sequenced rather than treated as simultaneous.

**Consequences:** `max_concurrent_markets` is approximated by "markets that traded" rather
than by true overlap, and capital a later market needs may appear already freed. Where
position sizing is a meaningful fraction of capital, prefer `mode="independent"` and read
the per-market results.

**To fix:** a global bar clock merging all markets' timestamps into one ordered stream. Not
built, because the default sizing makes capital non-binding and the simplification is
visible rather than hidden.

## 8. Settlement uses the exchange's published value

Settlement pays `settlement_value_dollars` where present, falling back to `result` mapped to
1.0/0.0 only for plain binaries. YES receives the settlement value, NO receives
`1 - settlement_value`.

This matters because scalar markets (`settlement_bounds_type: floor`) pay out *between* 0
and 1: a market can read `result: "yes"` and settle at 0.35. Assuming 1.0/0.0 would book a
65-cent-per-contract error. A real settlement value of `0.0` is also honoured as a value,
not treated as missing.

## 9. Bands on a bounded quantity

Prices live in `[0, 1]`, so a Bollinger band computed in price space routinely leaves the
interval. Measured on the smoke-test data: price-space bands spanned **−0.26 to 1.26**, which
makes "price touched the lower band" literally unreachable near the edges. Log-odds bands
stayed inside. `in_log_odds` exists for this; the example config enables it.

Log-odds has its own cost — it is undefined at exactly 0 and 1, so prices are clamped by
`LOG_ODDS_EPS = 1e-6`.

## 10. No forward-filling by default

`ffill_limit=0`: missing candles stay missing, at ingest and in the loader. A gap is
information (nothing traded, or nothing was quoted), and filling it fabricates a price that
would have been tradeable. Filling is available but opt-in, and filled bars are marked
`price_filled` so they can be excluded from any result that depends on them.

## 11. Post-close bars are dropped

Every market emits one candle after `close_time` quoting bid 0.00 against ask 1.00 — an
empty book whose naive mid is `0.50`. Dropped by default (`drop_empty_book=True`,
`include_post_close=False`). Keeping them would let a strategy "trade" at a fabricated
50 cents after the outcome was already determined, which is the most flattering possible
artefact.

## 12. Prices are the only input

No index data, no cross-market or cross-venue signals, no news. A strategy here sees one
market's own quotes and volumes. That is a scope choice, not a claim that nothing else
matters.

---

## Validation that is run, not assumed

| Property | How it is checked | Status on ingested data |
|---|---|---|
| Prices in `[0, 1]` | `kalshi-pull validate` | Passing |
| Bid ≤ ask at period close | `kalshi-pull validate` | Passing |
| `yes_price + no_price == 1` | `kalshi-pull validate` | Passing across 392,208 trades |
| Candle volume reconciles to summed trades | `kalshi-pull validate` | Agrees to ~1e-9 across 5 markets |
| Re-running a pull adds 0 rows | `tests/test_storage_idempotency.py` | Passing |
| Strategies cannot see the future | `analysis/guard.py`, `tests/test_lookahead.py` | Passing; catches three classes of deliberate leak |
