"""Matplotlib figures for run reports.

Every function here is **pure**: data in, Figure out, nothing written to disk and no global
pyplot state touched. That is what lets the same function serve a notebook, a test and the
run writer. The Streamlit dashboard builds its own Plotly figures from the same frames —
these are the static versions saved into ``runs/<timestamp>/``.
"""

from __future__ import annotations

from typing import Any

import matplotlib

# Non-interactive backend, selected before pyplot is imported. Run reports are written from
# CLI processes with no display; without this, importing pyplot can fail outright.
matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import polars as pl  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

#: Readable in grayscale and distinguishable with the common colour-vision deficiencies.
POSITIVE = "#1b7a4b"
NEGATIVE = "#b3321f"
NEUTRAL = "#38618c"
MUTED = "#8a8f98"


def equity_curve(equity: pl.DataFrame, *, title: str = "Equity curve") -> Figure:
    """Realised equity over time, with the drawdown shaded beneath."""
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 6), sharex=True, gridspec_kw={"height_ratios": [3, 1]}
    )
    if equity.is_empty():
        top.text(0.5, 0.5, "no trades", ha="center", va="center", transform=top.transAxes)
        return fig

    x = equity["ts"].to_list()
    top.plot(x, equity["equity"].to_list(), color=NEUTRAL, linewidth=1.4)
    if "peak" in equity.columns:
        top.plot(x, equity["peak"].to_list(), color=MUTED, linewidth=0.8, linestyle="--")
    top.set_ylabel("Equity ($)")
    top.set_title(title)
    top.grid(alpha=0.25)

    if "drawdown" in equity.columns:
        bottom.fill_between(x, equity["drawdown"].to_list(), 0, color=NEGATIVE, alpha=0.35)
    bottom.set_ylabel("Drawdown ($)")
    bottom.grid(alpha=0.25)
    fig.tight_layout()
    return fig


def pnl_breakdown(df: pl.DataFrame, *, by: str, title: str | None = None) -> Figure:
    """Bar chart of net PnL by bucket, with trade counts annotated.

    Counts are annotated rather than omitted because a tall bar over three trades and a
    short bar over three hundred mean entirely different things, and a bare bar chart hides
    exactly that.
    """
    fig, ax = plt.subplots(figsize=(9, 4.5))
    if df.is_empty() or by not in df.columns:
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        return fig

    labels = [str(v) for v in df[by].to_list()]
    values = df["net_pnl"].to_list()
    colours = [POSITIVE if v >= 0 else NEGATIVE for v in values]
    bars = ax.bar(labels, values, color=colours)

    if "trades" in df.columns:
        for bar, count in zip(bars, df["trades"].to_list(), strict=True):
            ax.annotate(
                f"n={count}",
                (bar.get_x() + bar.get_width() / 2, bar.get_height()),
                ha="center",
                va="bottom" if bar.get_height() >= 0 else "top",
                fontsize=8,
                color=MUTED,
            )

    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("Net PnL ($)")
    ax.set_title(title or f"Net PnL by {by}")
    ax.grid(axis="y", alpha=0.25)
    plt.setp(ax.get_xticklabels(), rotation=30, ha="right")
    fig.tight_layout()
    return fig


def cost_waterfall(attribution: dict[str, float], *, title: str = "Cost attribution") -> Figure:
    """Gross mid-to-mid PnL stepped down through spread and fees to net."""
    fig, ax = plt.subplots(figsize=(7, 4.5))
    gross = float(attribution.get("mid_to_mid_pnl", 0.0))
    spread = float(attribution.get("spread_cost", 0.0))
    fees = float(attribution.get("fees", 0.0))
    net = float(attribution.get("net_pnl", gross - spread - fees))

    steps = [("Mid-to-mid", gross, 0.0), ("Spread", -spread, gross),
             ("Fees", -fees, gross - spread), ("Net", net, 0.0)]
    for index, (label, value, base) in enumerate(steps):
        colour = NEUTRAL if label in ("Mid-to-mid", "Net") else NEGATIVE
        ax.bar(index, value, bottom=base, color=colour)
        ax.annotate(
            f"{base + value:,.0f}" if label not in ("Mid-to-mid", "Net") else f"{value:,.0f}",
            (index, base + value),
            ha="center",
            va="bottom" if value >= 0 else "top",
            fontsize=9,
        )
    ax.set_xticks(range(len(steps)))
    ax.set_xticklabels([s[0] for s in steps])
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("$")
    ax.set_title(title)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def sweep_heatmap(
    tidy: pl.DataFrame,
    *,
    x_label: str,
    y_label: str,
    metric_label: str = "Net PnL ($)",
    min_trades: int = 0,
) -> Figure:
    """Heatmap from the tidy frame :func:`pmkt.analysis.sweep.heatmap_frame` returns.

    Cells below ``min_trades`` are left blank rather than coloured: an eye-catching cell
    backed by four trades is worse than no cell at all.
    """
    fig, ax = plt.subplots(figsize=(8, 6))
    if tidy.is_empty():
        ax.text(0.5, 0.5, "no sweep data", ha="center", va="center", transform=ax.transAxes)
        return fig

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
    lookup = {(row["x"], row["y"]): row["metric"] for row in frame.iter_rows(named=True)}
    matrix = [[lookup.get((xv, yv)) for xv in xs] for yv in ys]

    finite = [v for row in matrix for v in row if v is not None]
    limit = max(abs(min(finite)), abs(max(finite))) if finite else 1.0
    # Diverging scale centred on zero: for PnL, the sign is the first thing to read.
    image = ax.imshow(
        [[float("nan") if v is None else v for v in row] for row in matrix],
        cmap="RdYlGn",
        vmin=-limit,
        vmax=limit,
        aspect="auto",
        origin="lower",
    )
    ax.set_xticks(range(len(xs)), [str(v) for v in xs])
    ax.set_yticks(range(len(ys)), [str(v) for v in ys])
    ax.set_xlabel(x_label)
    ax.set_ylabel(y_label)
    fig.colorbar(image, ax=ax, label=metric_label)
    fig.tight_layout()
    return fig


def price_with_trades(
    bars: pl.DataFrame,
    trades: pl.DataFrame,
    *,
    ticker: str,
    bands: tuple[str, str, str] | None = ("bb_lower", "bb_mid", "bb_upper"),
) -> Figure:
    """One market's price with optional bands and entry/exit markers.

    Gaps are left as gaps. ``plot`` breaks the line at nulls on its own, which is the
    honest rendering: a straight segment across a missing hour implies prices that were
    never quoted.
    """
    fig, ax = plt.subplots(figsize=(11, 5))
    if bars.is_empty():
        ax.text(0.5, 0.5, "no bars", ha="center", va="center", transform=ax.transAxes)
        return fig

    x = bars["end_period_ts"].to_list()
    column = "price" if "price" in bars.columns else "mid"
    ax.plot(x, bars[column].to_list(), color=NEUTRAL, linewidth=1.2, label=column)

    if bands:
        lower, mid, upper = bands
        if all(b in bars.columns for b in bands):
            ax.plot(x, bars[mid].to_list(), color=MUTED, linewidth=0.8, linestyle="--")
            ax.fill_between(
                x,
                bars[lower].to_list(),
                bars[upper].to_list(),
                color=MUTED,
                alpha=0.15,
                label="bands",
            )

    if not trades.is_empty():
        entries = trades.filter(pl.col("ticker") == ticker)
        if not entries.is_empty():
            ax.scatter(
                entries["entry_ts"].to_list(),
                entries["entry_price"].to_list(),
                marker="^",
                s=45,
                color=POSITIVE,
                zorder=3,
                label="entry",
            )
            ax.scatter(
                entries["exit_ts"].to_list(),
                entries["exit_price"].to_list(),
                marker="v",
                s=45,
                color=NEGATIVE,
                zorder=3,
                label="exit",
            )

    ax.set_ylim(0, 1)
    ax.set_ylabel("Probability")
    ax.set_title(ticker)
    ax.grid(alpha=0.25)
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    return fig


def save(fig: Figure, path: Any, *, dpi: int = 130) -> None:
    """Write a figure and close it, so a long sweep does not leak figures."""
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
