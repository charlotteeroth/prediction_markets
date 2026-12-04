# Prediction market research

A local research environment for Kalshi: pull historical and ongoing market data into
Parquet/DuckDB, backtest strategies against it, and inspect the results in a Streamlit
dashboard. Designed so a second venue (Polymarket) can be added behind the same interfaces
without touching the strategy or backtest layers.

Public market data needs **no credentials**. Nothing here requires an API key.

---

## Quick start

```bash
uv venv && uv pip install -e ".[dev]"
```

```bash
kalshi-pull cutoff
```

```bash
kalshi-pull series && kalshi-pull markets --series KXBTC15M
```

```bash
kalshi-pull candles --universe smoke_test --interval 1
```

```bash
kalshi-pull validate
```

```bash
pmkt run configs/bollinger_basic.yaml
```

```bash
streamlit run app/Home.py
```

The smoke-test universe is 12 markets and costs about 4 HTTP requests. Start there before
anything larger — see [Request budget](#request-budget).

---

## What is here

| Layer | Location | What it does |
|---|---|---|
| API client | `src/pmkt/kalshi/` | Rate-limited HTTP, cutoff-based tier routing, schema-drift tolerance |
| Ingestion | `src/pmkt/ingest/` | Parquet writes, dedupe, resume, universes, validation |
| Data access | `src/pmkt/data/` | Typed bars with an explicit price basis and resampling |
| Features | `src/pmkt/features/` | Rolling statistics, Bollinger bands in price or log-odds space |
| Backtest | `src/pmkt/backtest/` | Event-driven engine, execution and fee models, metrics, portfolios |
| Strategies | `src/pmkt/strategies/` | `Strategy` base class, registry, three starters |
| Analysis | `src/pmkt/analysis/` | Splits, sweeps, plots, config-driven runs, lookahead guard |
| Dashboard | `app/` | Streamlit pages over the same data |
| Docs | `docs/` | [API notes](docs/kalshi_api_notes.md), [data dictionary](docs/data_dictionary.md), [assumptions](docs/assumptions.md) |

---

## Data pipeline

### Tier routing is computed every run, never hardcoded

Kalshi splits data into a *live* tier and a *historical* tier, with the boundary published by
`GET /historical/cutoff`. Those cutoffs **move**, so every command fetches them first and
records them in `ingest_log`. Two rules, both established by observing the API rather than
by reading the spec:

- **Candlesticks route by the market's settlement time**, not by the candle's timestamp. One
  market's whole candle history goes to one tier, so a candle window is never split.
- **Trades route by each trade's own fill time**, so a trade window spanning the cutoff
  genuinely must be split and both halves fetched.

The boundary is also *soft*: a market settled just before the cutoff is served identically by
both tiers, while deep history 404s on the live endpoint. So the cutoff picks which tier to
*try first* and callers fall back on 404 — which also protects long backfills, during which
the cutoff itself advances.

### Storage

```
data/raw/<table>/date=YYYY-MM-DD/part.parquet   # append-only, deduped on natural keys
data/kalshi.duckdb                              # views over the Parquet globs, no copies
```

Writes are **idempotent**: re-running a pull adds 0 rows and issues no requests for windows
already recorded in `ingest_log`. Every row keeps `raw_json`, so a normalisation can be
corrected without re-fetching.

Nothing is forward-filled at ingest. A missing candle stays missing — a gap is information,
and filling it fabricates a price that was never quoted.

### Universes

A market selector saved as YAML, so a run is reproducible:

```bash
kalshi-pull universe liquid_crypto
```

See `universes/`. The **resolved** ticker list is written into each run directory, because a
universe is a query against stored markets and returns a different set tomorrow.

### Request budget

Public endpoints are unauthenticated and share one egress IP, so the budget is scarce and
429s are routine. The puller works hard to avoid wasted requests: it clips each market's
window to its actual trading life, groups markets whose lives *coincide* into one batch
request, and only falls back to a per-ticker request when a market that should have data came
back empty. The 12-market smoke test costs 4 HTTP requests.

Defaults are deliberately conservative (3 req/s, jittered exponential backoff, bucket drained
on 429). **Do not launch a large pull without checking the coverage report on a small one
first.**

---

## Backtesting

```bash
pmkt strategies                          # list registered strategies
pmkt run configs/bollinger_basic.yaml    # execute a config
pmkt list                                # recent runs
pmkt show runs/<dir> --by price_bucket   # a breakdown
pmkt compare runs/<a> runs/<b>           # headline metrics side by side
pmkt guard configs/bollinger_basic.yaml  # lookahead check only; exits non-zero on failure
```

### No lookahead, verified rather than asserted

The engine enforces it structurally: `BarState` hands a strategy only `arr[: i + 1]`, and
`execution_delay_bars >= 1` means a signal computed on bar *t* fills no earlier than bar
*t+1*. Settlement is applied after the final bar and never appears on `BarState`.

That is a claim about code, so `pmkt guard` tests the *behaviour*. It runs each market twice —
once normally, once with the post-split bars truncated or corrupted — and compares the
strategy's **per-bar intents**, not its trades. Intents have no execution confound: for every
bar before the split both runs see identical inputs and identical position state, so an
honest strategy must emit an identical intent, and any difference is information flowing
backwards.

Verified against strategies written to cheat three different ways — reading the last bar,
normalising over the whole series in `prepare()`, and a one-bar `shift(-1)` peek. All three
are caught; all three starter strategies pass.

A verdict of `inconclusive` means the guard had nothing to compare. That is **not** a pass.

### Costs are modelled, and the model's limits are written down

Buys fill at the ask and sells at the bid, snapped to the market's real (often tapered) tick
grid, always rounding against the trader. Fills are capped at a configurable share of the
bar's traded volume, and entries are skipped on wide or missing quotes.

Fees use Kalshi's quadratic schedule. **The base coefficient is unverified** — it is published
only behind bot protection — so absolute PnL is approximate while relative comparisons are
not. Every assumption, and the direction its error points, is in
[docs/assumptions.md](docs/assumptions.md).

### Run output

`pmkt run` writes `runs/<timestamp>-<name>/` containing the config, the resolved ticker list,
the trade log (Parquet and CSV), equity curve, metrics, cost attribution, breakdowns by
price/time-to-expiry/spread/series bucket, concentration, split results, sweep results, plots
and `report.md`.

Sweeps report a **stability** summary alongside the best cell, and `best()` ignores cells
below a trade floor. On the smoke-test data a 16-point sweep reports 44% of cells positive
with a −$99 to +$96 spread — which is the output telling you the best cell is noise.

---

## Adding a strategy

Create a file in `src/pmkt/strategies/`, subclass `Strategy`, and register it:

```python
from dataclasses import dataclass

import polars as pl

from pmkt.data.loader import MarketData, PriceBasis
from pmkt.features.indicators import add_features, sma
from pmkt.strategies.base import BarState, GuardParams, Strategy, Target
from pmkt.strategies.registry import register


@dataclass
class MyParams(GuardParams):          # GuardParams adds stops and expiry guards
    window: int = 10
    threshold: float = 0.05


@register
class MyStrategy(Strategy):
    """One-line description — this shows up in the dashboard."""

    name = "my_strategy"              # how configs refer to it
    params_class = MyParams
    price_basis = PriceBasis.MID      # which price series the loader should build
    required_columns = ("price", "mid", "yes_bid_close", "yes_ask_close", "volume", "sma")

    def prepare(self, market: MarketData) -> pl.DataFrame:
        """Add features once, before the bar loop.

        Use only backwards-looking expressions. A whole-series aggregate such as
        `pl.col("price").mean()` leaks the future into every bar — the guard catches it,
        but it is easier not to write it.
        """
        return add_features(
            market.bars,
            [sma("price", self.params.window).alias("sma")],
            close_time=market.close_time,   # enables the expiry guards
        )

    def on_bar(self, state: BarState) -> Target | None:
        """Return the position wanted *after* the next executable bar, or None to hold."""
        if (guard := self.params.guard_exit(state)) is not None:
            return guard                               # stops, take-profits, expiry exits
        if not state.position.is_flat:
            return None
        if self.params.entry_blocked(state) is not None:
            return None                                # spread too wide, no quote, too late
        if state["price"] < state["sma"] - self.params.threshold:
            return Target(side="yes", contracts=self.params.size, reason="below sma")
        return None
```

Add it to `BUILTIN_MODULES` in `src/pmkt/strategies/registry.py` so it is discoverable by
name, then point a config at it and check it:

```bash
pmkt guard configs/my_strategy.yaml
```

`state.history("price")` gives everything up to and including the current bar, and nothing
after it. `Target` is a *target position*, not an order, so a strategy cannot double-trade by
emitting two intents for one bar.

---

## Dashboard

```bash
streamlit run app/Home.py
```

Five pages: **Market Explorer** (one market's quotes, trades and volume), **Data Quality**
(coverage, gaps, ingest history), **Strategy Viewer** (run a strategy on one market and see
its features, entries and trade log), **Run Comparison** (equity curves, drawdown, cost
attribution, breakdowns, concentration, sweep heatmaps), **Calibration** (implied probability
against realised outcome rate).

DuckDB is opened **read-only**, so the dashboard runs while an ingest writes. Queries
aggregate in SQL before anything reaches the browser — the raw candle table is millions of
rows and downsampling in Python would transfer all of it first.

### Adding a page

Add a file to `app/pages/`. Streamlit discovers it automatically; the number prefix sets the
order and is stripped from the URL.

```python
"""My Page: what it shows."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, db, ui  # noqa: E402

st.set_page_config(page_title="My Page", page_icon="🧭", layout="wide")
ui.page_header("My Page", "One sentence on what this answers.")

if not db.has_table("candles_1m"):
    ui.no_data_notice("candles", "kalshi-pull candles --universe smoke_test")
    st.stop()

ticker = st.selectbox("Market", db.tickers_with_candles(1))
bars = db.candles(ticker, interval=1)
st.plotly_chart(charts.price_chart(bars, ticker=ticker), use_container_width=True)
```

Put any new query in `app/lib/db.py` behind `@st.cache_data`, and **aggregate in SQL** rather
than returning raw rows to filter in Python.

### Adding a chart

Chart builders live in `app/lib/charts.py` and are **pure** — data in, `go.Figure` out. They
never read Streamlit state, query the database, or draw to the screen. That is what lets the
same function serve a page, a notebook and a test.

```python
def my_chart(frame: pl.DataFrame, *, label: str = "Value") -> go.Figure:
    """One line on what it shows."""
    if frame.is_empty():
        return _empty("No data")          # say why, rather than rendering a blank panel

    figure = go.Figure(
        go.Scatter(
            x=frame["end_period_ts"].to_list(),
            y=frame["value"].to_list(),
            name=label,
            mode="lines",
            connectgaps=False,            # gaps must read as gaps
        )
    )
    figure.update_layout(**LAYOUT, yaxis={"title": label})
    return figure
```

Then test it without a browser, as `tests/test_charts.py` does:

```python
def test_my_chart_does_not_connect_gaps(bars):
    assert all(trace.connectgaps is False for trace in charts.my_chart(bars).data)
```

---

## Tests

```bash
pytest
```

211 tests, **no live API calls** — every HTTP response comes from the 14 recorded fixtures in
`tests/fixtures/` via `respx`. That is a correctness requirement as much as a speed one: a
suite that hit the network would both flake and spend the IP budget a real pull needs.

```bash
ruff check src/ tests/ app/
```

---

## Adding a second venue

The strategy and backtest layers already depend only on `MarketData` — bars plus settlement
metadata — and know nothing about Kalshi. Adding Polymarket means a new `src/pmkt/<venue>/`
client plus normalisers that produce the same table schemas. `docs/data_dictionary.md` is the
contract to match.

Two things will need thought rather than translation: fee and execution models differ per
venue, and so does the price grid.
