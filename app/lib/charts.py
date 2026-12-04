"""Plotly chart builders.

Every function here is **pure**: it takes data and returns a ``go.Figure``. Nothing reads
Streamlit state, queries the database, or draws to the screen. That is what lets the same
function be called from a page, a notebook, or a test — and it means a chart can be checked
by asserting on its traces rather than by looking at it.

Gaps are drawn as gaps. Plotly breaks a line at ``None``, and these functions rely on that
rather than filling: a straight segment across a missing hour implies prices that were never
quoted.
"""

from __future__ import annotations

from typing import Any

import plotly.graph_objects as go
import polars as pl

#: Distinguishable under the common colour-vision deficiencies and in grayscale.
BID = "#38618c"
ASK = "#b3321f"
MID = "#1b1f3b"
TRADE = "#1b7a4b"
VOLUME = "#9aa5b1"
ACCENT = "#c77d02"
MUTED = "#8a8f98"

LAYOUT: dict[str, Any] = {
    "template": "plotly_white",
    "hovermode": "x unified",
    # Generous top margin so a horizontal legend clears the title instead of overlapping it,
    # and right margin for the settlement annotation, which otherwise clips at the edge.
    "margin": {"l": 60, "r": 90, "t": 80, "b": 40},
    "legend": {"orientation": "h", "yanchor": "bottom", "y": 1.08, "x": 0},
}


def _empty(message: str) -> go.Figure:
    """A figure that says why it is empty, rather than an unexplained blank panel."""
    figure = go.Figure()
    figure.add_annotation(
        text=message, showarrow=False, xref="paper", yref="paper", x=0.5, y=0.5,
        font={"color": MUTED, "size": 14},
    )
    figure.update_layout(**LAYOUT, xaxis={"visible": False}, yaxis={"visible": False})
    return figure


def price_chart(
    bars: pl.DataFrame,
    *,
    ticker: str = "",
    show: tuple[str, ...] = ("bid", "ask", "mid", "trade"),
    settlement: float | None = None,
    close_time: Any = None,
    overlays: dict[str, str] | None = None,
) -> go.Figure:
    """Quote and trade price over time, with optional feature overlays.

    ``overlays`` maps a column name to a legend label, so a page can draw Bollinger bands or
    any other prepared feature without this function knowing what they are.
    """
    if bars.is_empty():
        return _empty(f"No bars for {ticker}" if ticker else "No bars")

    x = bars["end_period_ts"].to_list()
    figure = go.Figure()

    traces = {
        "bid": ("yes_bid_close", "YES bid", BID),
        "ask": ("yes_ask_close", "YES ask", ASK),
        "mid": ("mid", "Mid", MID),
        "trade": ("price_close", "Last trade", TRADE),
    }
    for key in show:
        column, label, colour = traces[key]
        if column not in bars.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=x,
                y=bars[column].to_list(),
                name=label,
                mode="lines",
                line={"color": colour, "width": 1.6 if key == "mid" else 1.1},
                # connectgaps=False is the whole point: a missing minute must read as
                # missing, not as a straight line through prices nobody quoted.
                connectgaps=False,
            )
        )

    for column, label in (overlays or {}).items():
        if column not in bars.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=x,
                y=bars[column].to_list(),
                name=label,
                mode="lines",
                line={"color": ACCENT, "width": 1.0, "dash": "dot"},
                connectgaps=False,
            )
        )

    if close_time is not None:
        figure.add_vline(x=close_time, line={"color": MUTED, "dash": "dash", "width": 1})
        figure.add_annotation(
            x=close_time, y=1.0, yref="y", text="close", showarrow=False,
            font={"color": MUTED, "size": 10}, xanchor="left",
        )

    if settlement is not None:
        figure.add_hline(
            y=settlement,
            line={"color": TRADE, "dash": "dash", "width": 1.5},
            annotation_text=f"settled {settlement:.2f}",
            annotation_position="right",
        )

    figure.update_layout(
        **LAYOUT,
        # Anchored to the top of the generous margin so it sits above the legend.
        title={"text": ticker or None, "y": 0.98, "yanchor": "top"},
        yaxis={"title": "Probability", "range": [0, 1]},
        xaxis={"title": None},
    )
    return figure


def volume_chart(bars: pl.DataFrame, *, column: str = "volume") -> go.Figure:
    """Traded volume per bar."""
    if bars.is_empty() or column not in bars.columns:
        return _empty("No volume data")
    figure = go.Figure(
        go.Bar(
            x=bars["end_period_ts"].to_list(),
            y=bars[column].to_list(),
            name="Volume",
            marker_color=VOLUME,
        )
    )
    figure.update_layout(**LAYOUT, yaxis={"title": "Contracts"}, height=220, showlegend=False)
    return figure


def trade_markers(figure: go.Figure, trades: pl.DataFrame) -> go.Figure:
    """Add entry and exit markers to an existing price chart.

    Mutates and returns the figure it is given, so a page can compose it onto
    :func:`price_chart` without this function needing to rebuild the price traces.
    """
    if trades.is_empty():
        return figure
    for column, label, symbol, colour in (
        ("entry", "Entry", "triangle-up", TRADE),
        ("exit", "Exit", "triangle-down", ASK),
    ):
        ts_col, price_col = f"{column}_ts", f"{column}_price"
        if ts_col not in trades.columns or price_col not in trades.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=trades[ts_col].to_list(),
                y=trades[price_col].to_list(),
                name=label,
                mode="markers",
                marker={"symbol": symbol, "size": 11, "color": colour,
                        "line": {"width": 1, "color": "white"}},
                hovertemplate=f"{label}: %{{y:.4f}}<extra></extra>",
            )
        )
    return figure


def equity_chart(equity: pl.DataFrame, *, label: str = "Equity") -> go.Figure:
    """Equity over time, with the running peak behind it."""
    if equity.is_empty() or "ts" not in equity.columns:
        return _empty("No equity curve — this run made no trades")
    x = equity["ts"].to_list()
    figure = go.Figure()
    if "peak" in equity.columns:
        figure.add_trace(
            go.Scatter(x=x, y=equity["peak"].to_list(), name="Peak", mode="lines",
                       line={"color": MUTED, "width": 0.9, "dash": "dot"})
        )
    figure.add_trace(
        go.Scatter(x=x, y=equity["equity"].to_list(), name=label, mode="lines",
                   line={"color": MID, "width": 1.8})
    )
    figure.update_layout(**LAYOUT, yaxis={"title": "Equity ($)"})
    return figure


def multi_equity_chart(curves: dict[str, pl.DataFrame]) -> go.Figure:
    """Several runs' equity curves on one axis, for side-by-side comparison.

    Takes a mapping of label to equity frame rather than reading ``runs/`` itself, so it
    stays pure and testable like every other builder here.
    """
    figure = go.Figure()
    for label, curve in curves.items():
        if curve.is_empty() or "ts" not in curve.columns:
            continue
        figure.add_trace(
            go.Scatter(
                x=curve["ts"].to_list(),
                y=curve["equity"].to_list(),
                name=label,
                mode="lines",
                line={"width": 1.6},
            )
        )
    if not figure.data:
        return _empty("None of the selected runs produced trades")
    figure.update_layout(**LAYOUT, yaxis={"title": "Equity ($)"})
    return figure


def drawdown_chart(equity: pl.DataFrame) -> go.Figure:
    """Drawdown beneath the running peak, filled to zero."""
    if equity.is_empty() or "drawdown" not in equity.columns:
        return _empty("No drawdown data")
    figure = go.Figure(
        go.Scatter(
            x=equity["ts"].to_list(),
            y=equity["drawdown"].to_list(),
            name="Drawdown",
            fill="tozeroy",
            mode="lines",
            line={"color": ASK, "width": 1.0},
        )
    )
    figure.update_layout(**LAYOUT, yaxis={"title": "Drawdown ($)"}, height=240,
                         showlegend=False)
    return figure


def breakdown_chart(frame: pl.DataFrame, *, by: str, metric: str = "net_pnl") -> go.Figure:
    """Net PnL by bucket, with trade counts in the hover.

    Counts matter: a tall bar over three trades and a short bar over three hundred mean
    entirely different things, and a bare bar chart hides exactly that.
    """
    if frame.is_empty() or by not in frame.columns:
        return _empty("No breakdown data")
    values = frame[metric].to_list()
    counts = frame["trades"].to_list() if "trades" in frame.columns else [None] * len(values)
    figure = go.Figure(
        go.Bar(
            x=[str(v) for v in frame[by].to_list()],
            y=values,
            marker_color=[TRADE if (v or 0) >= 0 else ASK for v in values],
            customdata=counts,
            hovertemplate="%{x}<br>PnL: $%{y:,.2f}<br>Trades: %{customdata}<extra></extra>",
        )
    )
    figure.update_layout(**LAYOUT, yaxis={"title": "Net PnL ($)"}, xaxis={"title": by},
                         showlegend=False)
    return figure


def concentration_chart(per_market: pl.DataFrame, *, top_n: int = 20) -> go.Figure:
    """Per-market PnL, largest first — how much of the result comes from how few markets."""
    if per_market.is_empty():
        return _empty("No per-market PnL")
    ordered = per_market.sort("net_pnl", descending=True).head(top_n)
    values = ordered["net_pnl"].to_list()
    figure = go.Figure(
        go.Bar(
            x=ordered["ticker"].to_list(),
            y=values,
            marker_color=[TRADE if v >= 0 else ASK for v in values],
        )
    )
    figure.update_layout(
        **LAYOUT,
        yaxis={"title": "Net PnL ($)"},
        xaxis={"title": None, "tickangle": -40},
        showlegend=False,
    )
    return figure


def calibration_chart(frame: pl.DataFrame, *, z: float = 1.96) -> go.Figure:
    """Implied probability against realised outcome rate, with error bars and counts.

    The diagonal is perfect calibration. Error bars are Wald intervals, which is why the
    sample size is in the hover for every point: the interval is unreliable for small buckets
    and near 0 or 1, and showing ``n`` is more honest than hiding the band.
    """
    if frame.is_empty():
        return _empty("No settled markets with quotes before close")

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, 1], y=[0, 1], name="Perfect calibration", mode="lines",
            line={"color": MUTED, "dash": "dash", "width": 1},
            hoverinfo="skip",
        )
    )
    errors = [
        (z * (s or 0.0)) for s in frame["stderr"].to_list()
    ]
    figure.add_trace(
        go.Scatter(
            x=frame["mean_implied"].to_list(),
            y=frame["realised_rate"].to_list(),
            name="Observed",
            mode="markers",
            marker={
                "size": [
                    # Area-proportional to sample size, clamped so a huge bucket does not
                    # swamp the panel and a tiny one stays visible.
                    max(6.0, min(26.0, 5.0 * (n ** 0.5)))
                    for n in frame["n"].to_list()
                ],
                "color": BID,
                "opacity": 0.75,
                "line": {"width": 1, "color": "white"},
            },
            error_y={"type": "data", "array": errors, "color": MUTED, "thickness": 1},
            customdata=frame["n"].to_list(),
            hovertemplate=(
                "Implied: %{x:.3f}<br>Realised: %{y:.3f}<br>n = %{customdata}<extra></extra>"
            ),
        )
    )
    figure.update_layout(
        **LAYOUT,
        xaxis={"title": "Implied probability", "range": [0, 1]},
        yaxis={"title": "Realised outcome rate", "range": [0, 1]},
        height=520,
    )
    return figure


def gap_chart(gaps: pl.DataFrame, *, interval_minutes: int = 1) -> go.Figure:
    """Where candles are missing for one market, and by how much."""
    if gaps.is_empty() or "gap_minutes" not in gaps.columns:
        return _empty("No candles for this market")
    holes = gaps.filter(pl.col("gap_minutes") > interval_minutes)
    if holes.is_empty():
        return _empty("No gaps — every expected candle is present")
    figure = go.Figure(
        go.Bar(
            x=holes["end_period_ts"].to_list(),
            y=holes["gap_minutes"].to_list(),
            marker_color=ASK,
            hovertemplate="%{x}<br>Gap: %{y} minutes<extra></extra>",
        )
    )
    figure.update_layout(**LAYOUT, yaxis={"title": "Gap (minutes)"}, height=260,
                         showlegend=False)
    return figure


def heatmap_chart(
    tidy: pl.DataFrame, *, x_label: str, y_label: str, min_trades: int = 0
) -> go.Figure:
    """Sweep heatmap from the tidy frame ``analysis.sweep.heatmap_frame`` returns.

    Cells below ``min_trades`` are left blank rather than coloured: an eye-catching cell
    backed by four trades is worse than no cell at all.
    """
    if tidy.is_empty():
        return _empty("No sweep data")

    frame = tidy
    if min_trades and "trades" in frame.columns:
        frame = frame.with_columns(
            pl.when(pl.col("trades").fill_null(0) >= min_trades)
            .then(pl.col("metric"))
            .otherwise(None)
            .alias("metric")
        )
    xs = sorted(frame["x"].unique().to_list())
    ys = sorted(frame["y"].unique().to_list())
    lookup = {(r["x"], r["y"]): r["metric"] for r in frame.iter_rows(named=True)}
    z = [[lookup.get((xv, yv)) for xv in xs] for yv in ys]

    finite = [v for row in z for v in row if v is not None]
    limit = max(abs(min(finite)), abs(max(finite))) if finite else 1.0

    figure = go.Figure(
        go.Heatmap(
            z=z,
            x=[str(v) for v in xs],
            y=[str(v) for v in ys],
            # Diverging and centred on zero: for PnL the sign is the first thing to read.
            colorscale="RdYlGn",
            zmid=0,
            zmin=-limit,
            zmax=limit,
            hovertemplate=f"{x_label}: %{{x}}<br>{y_label}: %{{y}}<br>%{{z:,.2f}}<extra></extra>",
        )
    )
    figure.update_layout(**LAYOUT, xaxis={"title": x_label}, yaxis={"title": y_label},
                         height=520)
    return figure
