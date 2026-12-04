"""Calibration: implied probability against realised outcome rate."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, db, ui  # noqa: E402

st.set_page_config(page_title="Calibration", page_icon="🎚️", layout="wide")
ui.page_header(
    "Calibration",
    "For each settled market, the last mid quoted a chosen number of minutes before close, "
    "against whether the market actually resolved yes.",
)

if not (db.has_table("candles_1m") and db.has_table("markets")):
    ui.no_data_notice(
        "settled markets with candles",
        "kalshi-pull candles --universe smoke_test --interval 1",
    )
    st.stop()

with st.sidebar:
    st.header("Settings")
    minutes_before = st.slider(
        "Minutes before close",
        min_value=1,
        max_value=120,
        value=5,
        help=(
            "The snapshot point. Closer to close means a better-informed price and tighter "
            "calibration; further out is a harder forecasting question."
        ),
    )
    buckets = st.select_slider("Buckets", options=[5, 10, 20, 25, 50], value=20)
    series = st.multiselect("Series", db.series_list())
    min_n = st.number_input("Hide buckets with fewer than n markets", 0, 1000, 0, step=1)

frame = db.calibration(minutes_before, buckets=int(buckets), series=series or None)
if frame.is_empty():
    st.info(
        "No settled binary markets have a quote that far before close. Try a smaller "
        "'minutes before close', or ingest more settled markets."
    )
    st.stop()

total = int(frame["n"].sum())
if min_n:
    frame = frame.filter(pl.col("n") >= min_n)

if frame.is_empty():
    st.info(f"No bucket has at least {min_n} markets.")
    st.stop()

if total < 200:
    st.warning(
        f"Only **{total} settled markets** in this sample. Calibration needs hundreds per "
        "bucket before a deviation from the diagonal means anything; at this size the "
        "error bars are wider than any effect you could read off the chart. Treat it as a "
        "pipeline check, not a finding.",
        icon="⚠️",
    )

# Brier score: mean squared error of the implied probability against the outcome. Reported
# per bucket here, so it is weighted by bucket rather than by market.
weighted_brier = float(
    (
        (frame["mean_implied"] - frame["realised_rate"]) ** 2 * frame["n"]
    ).sum()
    / max(1, total)
)
ui.metric_row(
    {
        "markets": total,
        "buckets": frame.height,
        "brier": weighted_brier,
        "mean_abs": float((frame["mean_implied"] - frame["realised_rate"]).abs().mean() or 0),
    },
    [
        ("markets", "Settled markets", ",d"),
        ("buckets", "Buckets shown", ",d"),
        ("brier", "Bucket-weighted squared error", ".4f"),
        ("mean_abs", "Mean |implied − realised|", ".4f"),
    ],
)

st.plotly_chart(charts.calibration_chart(frame), use_container_width=True)
st.caption(
    "Marker area is proportional to the number of markets in the bucket. Error bars are 95% "
    "Wald intervals, which are unreliable for small buckets and near 0 or 1 — which is why "
    "`n` is shown for every point rather than the band being presented on its own."
)

st.subheader("Bucket detail")
ui.show_table(
    frame.with_columns(
        (pl.col("realised_rate") - pl.col("mean_implied")).alias("realised_minus_implied")
    )
)

with st.expander("What this does and does not show"):
    st.markdown(
        """
        **Reads as:** if markets priced at 30¢ resolve yes about 30% of the time, the
        exchange is well calibrated at that price and there is no systematic edge in simply
        buying or selling that bucket.

        **Excluded by construction:**

        - **Scalar markets** (`settlement_bounds_type = 'floor'`), whose payout is not a 0/1
          outcome. Including them would compare a probability against a partial payout.
        - **Unsettled markets**, which have no realised outcome yet.
        - **Empty-book bars** (bid 0.00 / ask 1.00), whose mid is a fake 0.50.

        **Caveats:**

        - Mid-price, so it ignores the spread. A bucket can look fairly priced and still be
          unprofitable to trade once you cross it — the Run Comparison page's cost
          attribution is where that shows up.
        - Survivorship: only markets you have ingested appear. A universe filtered on high
          volume is not a random sample of the exchange.
        - The snapshot is the last quote *at least* this far before close, so a market with
          a gap there contributes an older price than its neighbours.
        """
    )
