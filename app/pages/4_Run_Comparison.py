"""Run Comparison: compare backtest runs from `runs/`."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, runs, ui  # noqa: E402

st.set_page_config(page_title="Run Comparison", page_icon="📊", layout="wide")
ui.page_header(
    "Run Comparison",
    "Equity curves, drawdown, cost attribution and PnL breakdowns across runs — plus how "
    "much of each result comes from how few markets.",
)

available = runs.list_runs()
if not available:
    ui.no_data_notice("backtest runs", "pmkt run configs/bollinger_basic.yaml")
    st.stop()

selected = st.multiselect(
    "Runs", available, default=available[: min(3, len(available))],
    help="Newest first. Each is a directory under `runs/`.",
)
if not selected:
    st.info("Select at least one run.")
    st.stop()

st.subheader("Headline metrics")
table = runs.comparison_table(selected)
ui.show_table(table)

guards = {name: runs.run_object(name).guard_verdict for name in selected}
failed = [n for n, v in guards.items() if v == "fail"]
inconclusive = [n for n, v in guards.items() if v == "inconclusive"]
if failed:
    st.error(
        "Lookahead guard **failed** for: " + ", ".join(f"`{n}`" for n in failed)
        + ". These results are not trustworthy — the strategy reads data it should not see."
    )
if inconclusive:
    st.warning(
        "Lookahead guard **inconclusive** for: " + ", ".join(f"`{n}`" for n in inconclusive)
        + ". The guard had no pre-split decisions to compare, so it proved nothing either "
        "way — not the same as passing."
    )

st.subheader("Equity curves")
st.plotly_chart(
    charts.multi_equity_chart({name: runs.equity(name) for name in selected}),
    use_container_width=True,
)

detail = st.selectbox("Detail for run", selected)
run = runs.run_object(detail)
trades = runs.trades(detail)

st.subheader(f"Detail: {detail}")
st.caption(
    f"Strategy `{run.strategy}` · guard {ui.guard_badge(run.guard_verdict)} · "
    f"params `{run.params}`"
)

if trades.is_empty():
    st.info("This run took no trades, so there is nothing to break down.")
    st.stop()

curve = runs.equity(detail)
left, right = st.columns(2)
with left:
    st.plotly_chart(charts.equity_chart(curve, label=detail), use_container_width=True)
with right:
    st.plotly_chart(charts.drawdown_chart(curve), use_container_width=True)

st.subheader("Where the money went")
costs = run.metrics.get("cost_attribution", {})
ui.metric_row(
    costs,
    [
        ("mid_to_mid_pnl", "Mid-to-mid gross", ",.2f"),
        ("spread_cost", "Spread paid", ",.2f"),
        ("fees", "Fees paid", ",.2f"),
        ("net_pnl", "Net", ",.2f"),
    ],
)
st.caption(
    "Mid-to-mid is the PnL a frictionless fill at the midpoint would have produced. The "
    "difference between it and net is the entire cost of trading."
)

st.subheader("Breakdowns")
dimension = st.radio(
    "By",
    ["price_bucket", "tte_bucket", "spread_bucket", "series_ticker"],
    horizontal=True,
    format_func=lambda d: {
        "price_bucket": "Price bucket",
        "tte_bucket": "Time to expiry",
        "spread_bucket": "Spread bucket",
        "series_ticker": "Series",
    }[d],
)
frame = runs.breakdown(detail, dimension)
if frame.is_empty():
    st.info(f"No `{dimension}` breakdown in this run.")
else:
    st.plotly_chart(
        charts.breakdown_chart(frame, by=dimension), use_container_width=True
    )
    ui.show_table(frame)

st.subheader("Concentration")
per_market = runs.per_market_pnl(trades)
concentration = run.metrics.get("concentration", {})
ui.metric_row(
    concentration,
    [
        ("top_n_share", "Top 5 share of gross profit", ".1%"),
        ("gini", "Gini across markets", ".2f"),
        ("markets", "Markets traded", ",d"),
    ],
)
if concentration.get("warning"):
    st.warning(concentration["warning"])
st.caption(
    "Share is measured against **gross profit** (the sum of winning markets), not net PnL. "
    "Measuring against net produces nonsense when net is negative — a share of a negative "
    "denominator can exceed 1 or go negative."
)
st.plotly_chart(charts.concentration_chart(per_market), use_container_width=True)

sweep = runs.sweep_frame(detail)
if not sweep.is_empty():
    st.subheader("Parameter sweep")
    sweep_meta = runs.load_run(detail).get("sweep", {})
    best = sweep_meta.get("best")
    stability = sweep_meta.get("stability", {})
    if best:
        st.caption(f"Best eligible point: `{best['params']}`")
    else:
        st.warning(sweep_meta.get("best_is_none_reason", "No grid point cleared the floor."))
    if stability:
        positive = stability.get("positive_fraction", 0)
        st.caption(
            f"Across {stability.get('points')} points: median "
            f"${stability.get('median', 0):,.2f}, spread ${stability.get('min', 0):,.2f} to "
            f"${stability.get('max', 0):,.2f}, {positive:.0%} positive."
        )
        if 0.3 < positive < 0.7:
            st.warning(
                "Results flip sign across neighbouring parameter values. That is the "
                "signature of fitting noise, whatever the best cell says."
            )

    axes = [c for c in sweep.columns if c in run.params or c in ("window", "sigma")]
    if len(axes) >= 2:
        x_axis = st.selectbox("Heatmap X", axes, index=0)
        y_axis = st.selectbox("Heatmap Y", [a for a in axes if a != x_axis], index=0)
        metric = st.selectbox(
            "Metric",
            [c for c in ("net_pnl", "hit_rate", "sharpe_daily", "trades") if c in sweep.columns],
        )
        tidy = sweep.select(
            pl.col(x_axis).alias("x"),
            pl.col(y_axis).alias("y"),
            pl.col(metric).alias("metric"),
            pl.col("trades") if "trades" in sweep.columns else pl.lit(None).alias("trades"),
        )
        min_trades = st.slider("Grey out cells below n trades", 0, 100, 20)
        st.plotly_chart(
            charts.heatmap_chart(
                tidy, x_label=x_axis, y_label=y_axis, min_trades=min_trades
            ),
            use_container_width=True,
        )
    ui.show_table(sweep)

splits = runs.load_run(detail).get("splits", {})
if splits.get("folds"):
    st.subheader("Held-out evaluation")
    st.caption(
        f"Split kind: `{splits.get('kind')}`. Splits are by whole market — a short-dated "
        "market's bars all resolve to one outcome, so splitting inside one leaks it."
    )
    ui.show_table(pl.DataFrame(splits["folds"], infer_schema_length=None))

with st.expander("Trade log"):
    ui.show_table(trades, height=400)

with st.expander("Run config"):
    st.json(run.config)
