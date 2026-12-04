"""Market Explorer: one market's quotes, trades and volume."""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, db, ui  # noqa: E402

st.set_page_config(page_title="Market Explorer", page_icon="🔍", layout="wide")
ui.page_header(
    "Market Explorer",
    "Quotes, trade prices and volume for one market. Missing candles are shown as gaps — "
    "nothing is forward-filled.",
)

catalogue = db.market_catalogue()
if catalogue.is_empty():
    ui.no_data_notice("markets", "kalshi-pull markets --series KXBTC15M")
    st.stop()

with st.sidebar:
    st.header("Filters")
    series = st.multiselect("Series", db.series_list())
    categories = st.multiselect("Category", db.category_list())
    statuses = st.multiselect(
        "Status", sorted(catalogue["status"].drop_nulls().unique().to_list())
    )
    max_volume = float(catalogue["volume"].max() or 0)
    min_volume = st.slider(
        "Minimum volume",
        min_value=0.0,
        max_value=max_volume,
        value=0.0,
        step=max(1.0, max_volume / 100),
    )
    resolution = st.selectbox("Resolution", list(ui.RESOLUTIONS), index=0)
    show = st.multiselect(
        "Series to plot", ["bid", "ask", "mid", "trade"], default=["bid", "ask", "mid", "trade"]
    )
    include_post_close = st.checkbox(
        "Include post-close bars",
        value=False,
        help=(
            "Every market emits one candle after close quoting bid 0.00 against ask 1.00. "
            "That is an empty book, not a 50-cent market, and its mid is a fake 0.50."
        ),
    )

filtered = catalogue
if series:
    filtered = filtered.filter(pl.col("series_ticker").is_in(series))
if categories:
    filtered = filtered.filter(pl.col("category").is_in(categories))
if statuses:
    filtered = filtered.filter(pl.col("status").is_in(statuses))
if min_volume > 0:
    filtered = filtered.filter(pl.col("volume") >= min_volume)

st.caption(f"{filtered.height:,} of {catalogue.height:,} markets match.")
if filtered.is_empty():
    st.info("No markets match these filters.")
    st.stop()

# Markets with candles are the only ones worth charting; surface them first rather than
# letting the user pick a market and get an empty panel.
with_candles = set(db.tickers_with_candles(ui.RESOLUTIONS[resolution][0]))
options = filtered["ticker"].to_list()
charted = [t for t in options if t in with_candles]
if charted:
    options = charted + [t for t in options if t not in with_candles]

ticker = st.selectbox(
    "Market",
    options,
    format_func=lambda t: t if t in with_candles else f"{t}  (no candles stored)",
)

interval, resample = ui.RESOLUTIONS[resolution]
bars = db.candles(
    ticker,
    interval=interval,
    resample_minutes=resample,
    include_post_close=include_post_close,
)
meta = db.market_meta(ticker)

if meta:
    ui.metric_row(
        meta,
        [
            ("volume", "Volume", ",.0f"),
            ("open_interest", "Open interest", ",.0f"),
            ("last_price", "Last price", ".4f"),
            ("settlement_value", "Settled at", ".4f"),
        ],
    )
    label = meta.get("title") or ticker
    outcome = meta.get("result") or "unsettled"
    st.caption(f"**{label}** — status `{meta.get('status')}`, result `{outcome}`")

if bars.is_empty():
    ui.no_data_notice(
        f"candles for {ticker}",
        f"kalshi-pull candles --ticker {ticker} --interval {interval}",
    )
    st.stop()

settlement = meta.get("settlement_value")
if settlement is None and meta.get("result") in ("yes", "no"):
    settlement = 1.0 if meta["result"] == "yes" else 0.0

st.plotly_chart(
    charts.price_chart(
        bars,
        ticker=ticker,
        show=tuple(show),
        settlement=settlement,
        close_time=meta.get("close_time"),
    ),
    use_container_width=True,
)
st.plotly_chart(charts.volume_chart(bars), use_container_width=True)

quoted = float(bars["mid"].is_not_null().mean() or 0) * 100
traded = float(bars["price_close"].is_not_null().mean() or 0) * 100
median_spread = bars["spread"].median()
st.caption(
    f"{bars.height:,} bars at {resolution} · {quoted:.0f}% quoted · {traded:.0f}% with a "
    f"trade · median spread {median_spread:.4f}"
    if median_spread is not None
    else f"{bars.height:,} bars at {resolution}"
)

with st.expander("Bar data"):
    ui.show_table(bars.tail(500), height=360)
