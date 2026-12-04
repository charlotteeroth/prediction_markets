"""Dashboard entry point: ``streamlit run app/Home.py``.

Pages live in ``app/pages/`` and Streamlit discovers them automatically, so adding a page is
adding a file. Shared code lives in ``app/lib/``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# The app runs from the repo root but is not a package, so make `app.lib` importable
# regardless of where streamlit was invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.lib import db, runs, ui  # noqa: E402

st.set_page_config(page_title="Prediction markets", page_icon="📈", layout="wide")

ui.page_header(
    "Kalshi research dashboard",
    "Reads the same Parquet/DuckDB data and `runs/` outputs the pipeline and backtester "
    "produce. Opened read-only, so it works while an ingest is running.",
)

counts = db.table_counts()
if counts.is_empty() or counts["rows"].drop_nulls().sum() == 0:
    ui.no_data_notice(
        "ingested data",
        "kalshi-pull series\nkalshi-pull markets --series KXBTC15M\n"
        "kalshi-pull candles --universe smoke_test --interval 1",
    )
else:
    st.subheader("Stored data")
    tiles = counts.filter(counts["rows"].is_not_null()).head(4)
    columns = st.columns(max(1, tiles.height))
    for column, row in zip(columns, tiles.iter_rows(named=True), strict=False):
        column.metric(row["table"], f"{row['rows']:,}")
    ui.show_table(counts)

st.subheader("Backtest runs")
available = runs.list_runs()
if not available:
    ui.no_data_notice("backtest runs", "pmkt run configs/bollinger_basic.yaml")
else:
    st.caption(f"{len(available)} run(s) in `runs/`. Newest first.")
    ui.show_table(runs.comparison_table(available[:10]))

with st.sidebar:
    st.header("Pages")
    st.markdown(
        """
        - **Market Explorer** — one market's quotes, trades and volume
        - **Data Quality** — coverage, gaps and validation
        - **Strategy Viewer** — run a strategy on one market and see its trades
        - **Run Comparison** — compare `runs/` outputs
        - **Calibration** — implied probability vs realised outcomes
        """
    )
    st.divider()
    st.caption(
        "Charts aggregate in SQL before reaching the browser, and gaps are drawn as gaps — "
        "nothing here forward-fills."
    )
