"""Data Quality: coverage, gaps and validation results."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, db, ui  # noqa: E402

st.set_page_config(page_title="Data Quality", page_icon="🧪", layout="wide")
ui.page_header(
    "Data Quality",
    "Per-market coverage and gaps, computed in SQL. Gaps are reported, never filled.",
)

if not db.has_table("candles_1m"):
    ui.no_data_notice("candles", "kalshi-pull candles --universe smoke_test --interval 1")
    st.stop()

with st.sidebar:
    st.header("Filters")
    series = st.multiselect("Series", db.series_list())
    limit = st.number_input("Max markets", min_value=10, max_value=5000, value=500, step=50)

coverage = db.coverage(series or None, limit=int(limit))
if coverage.is_empty():
    st.info("No markets with candles match these filters.")
    st.stop()

ui.metric_row(
    {
        "markets": coverage.height,
        "candles": int(coverage["candles"].sum()),
        "median_coverage": float(coverage["pct_of_life_covered"].median() or 0),
        "empty_book": int(coverage["empty_book_bars"].sum() or 0),
    },
    [
        ("markets", "Markets", ",d"),
        ("candles", "Candles", ",d"),
        ("median_coverage", "Median % of life covered", ".1f"),
        ("empty_book", "Empty-book bars", ",d"),
    ],
)

st.info(
    "**`% of life covered` above 100% is expected.** Every market emits one candle after "
    "`close_time` with an empty book (bid 0.00 / ask 1.00), which sits outside the nominal "
    "trading window. A fully covered 15-minute market reports about 107%. The value is left "
    "unclamped so the artefact stays visible rather than being quietly hidden.",
    icon="ℹ️",
)

st.subheader("Coverage by market")
st.caption(
    "Sortable — click a column header. Low `pct_quoted` or `pct_traded` means a thin market."
)
ui.show_table(
    coverage.sort("pct_of_life_covered"),
    height=420,
)

st.subheader("Suspicious markets")
suspicious = coverage.filter(
    (pl.col("pct_of_life_covered") < 90)
    | (pl.col("pct_quoted") < 50)
    | (pl.col("candles") < 2)
)
if suspicious.is_empty():
    st.success("No markets below the coverage or quote thresholds.")
else:
    st.warning(f"{suspicious.height} market(s) look under-covered or thinly quoted.")
    ui.show_table(suspicious)

st.subheader("Gap profile")
ticker = st.selectbox("Market", coverage["ticker"].to_list())
gaps = db.gap_profile(ticker)
st.plotly_chart(charts.gap_chart(gaps), use_container_width=True)

holes = gaps.filter(pl.col("gap_minutes") > 1) if not gaps.is_empty() else pl.DataFrame()
if not holes.is_empty():
    st.caption(
        f"{holes.height} gap(s), totalling "
        f"{int(holes['gap_minutes'].sum()) - holes.height} missing minutes."
    )

st.subheader("Ingest history")
history = db.ingest_history(limit=200)
if history.is_empty():
    st.caption("No ingest log yet.")
else:
    st.caption(
        "`rows_written` of 0 against a non-zero `rows_fetched` is the signature of a "
        "correctly idempotent re-run, not a failure."
    )
    ui.show_table(history, height=320)

with st.expander("Checks the validator runs"):
    st.markdown(
        """
        `kalshi-pull validate` runs these against the stored data:

        | Check | What a failure means |
        |---|---|
        | Prices within `[0, 1]` | Parsing or fixed-point handling is wrong |
        | Bid ≤ ask at period close | A crossed book, which should not exist |
        | `yes_price + no_price == 1` | Trade sides were read from different trades |
        | Candle volume reconciles to summed trades | One of the two endpoints is being misread |
        | Candle gaps against each market's life | Incomplete backfill |
        | Empty-book candle count | Informational — expect exactly one per market |
        | Quote without a trade | Informational — normal in thin markets |

        Bid/ask crossing is checked **on closes only**. Within one period the bid *high* can
        legitimately exceed the ask *low*, because they happened at different instants, so
        checking those against each other would flag every actively traded minute.
        """
    )
