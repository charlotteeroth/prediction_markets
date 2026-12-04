"""Performance metrics, breakdowns and cost attribution.

Two things here are deliberately opinionated:

* **Cost attribution separates spread from fees.** In prediction markets the spread is
  usually the larger cost, and it is invisible in a net-PnL figure. Every trade's
  "mid-to-mid" PnL is computed alongside its actual fill PnL, so the gap is reported as
  spread cost explicitly.
* **Concentration is a first-class metric.** With a few hundred markets, a handful can
  carry the entire result, and an average looks fine while the strategy is really one
  lucky event. :func:`concentration` reports the share of profit from the top N markets.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import polars as pl

from pmkt.backtest.engine import TradeRecord

#: Price buckets for breakdowns, as (label, lower, upper) in dollars. Chosen to match how
#: prediction-market edge is usually discussed: tails, mid-range, and the extremes.
PRICE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("00-10c", 0.00, 0.10),
    ("10-30c", 0.10, 0.30),
    ("30-70c", 0.30, 0.70),
    ("70-90c", 0.70, 0.90),
    ("90-100c", 0.90, 1.0001),
)

#: Minutes-to-close buckets.
TTE_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("0-5m", 0.0, 5.0),
    ("5-15m", 5.0, 15.0),
    ("15-60m", 15.0, 60.0),
    ("1-6h", 60.0, 360.0),
    (">6h", 360.0, math.inf),
)

#: Spread buckets in dollars.
SPREAD_BUCKETS: tuple[tuple[str, float, float], ...] = (
    ("<=1c", 0.0, 0.010001),
    ("1-2c", 0.010001, 0.020001),
    ("2-5c", 0.020001, 0.050001),
    (">5c", 0.050001, math.inf),
)


def trades_to_frame(trades: list[TradeRecord]) -> pl.DataFrame:
    """Trade records as a frame, with derived cost-attribution columns.

    ``mid_to_mid_pnl`` prices the same trade at the mid on entry and at the realised exit,
    so ``spread_cost = mid_to_mid_pnl - gross_pnl`` isolates what crossing the spread cost.
    """
    if not trades:
        return pl.DataFrame()
    df = pl.DataFrame([t.to_dict() for t in trades])

    # Entry cost at the mid instead of the crossed quote, per contract. For a NO position
    # the mid-priced entry is 1 - yes_mid, mirroring how the fill price is derived.
    entry_mid_cost = (
        pl.when(pl.col("side") == "yes")
        .then(pl.col("entry_mid"))
        .otherwise(1.0 - pl.col("entry_mid"))
    )
    df = df.with_columns(
        ((pl.col("exit_price") - entry_mid_cost) * pl.col("contracts")).alias("mid_to_mid_pnl")
    ).with_columns(
        (pl.col("mid_to_mid_pnl") - pl.col("gross_pnl")).alias("spread_cost"),
        (pl.col("net_pnl") / pl.col("contracts")).alias("pnl_per_contract"),
        (pl.col("gross_pnl") > 0).alias("is_win"),
    )
    return df


@dataclass
class Metrics:
    """Headline performance numbers."""

    trades: int
    markets: int
    net_pnl: float
    gross_pnl: float
    fees: float
    spread_cost: float
    initial_capital: float
    return_on_capital: float
    hit_rate: float
    avg_win: float
    avg_loss: float
    win_loss_ratio: float
    expectancy_per_contract: float
    total_contracts: float
    sharpe_daily: float
    max_drawdown: float
    max_drawdown_pct: float
    exposure: float
    turnover: float
    avg_holding_minutes: float
    settled_fraction: float

    def to_dict(self) -> dict[str, Any]:
        return {k: _clean(v) for k, v in self.__dict__.items()}


def compute_metrics(
    trades: list[TradeRecord] | pl.DataFrame,
    *,
    initial_capital: float = 10_000.0,
    equity: pl.DataFrame | None = None,
) -> Metrics:
    """Aggregate metrics from a trade log.

    ``sharpe_daily`` is a Sharpe-*like* ratio on daily net PnL: mean over standard
    deviation, annualised by sqrt(252). It is not a true Sharpe (no risk-free rate, and
    daily PnL rather than returns on a stable capital base), and with short-dated markets
    the daily series is short, so treat it as a comparison aid between runs, not a number
    to quote.
    """
    df = trades if isinstance(trades, pl.DataFrame) else trades_to_frame(trades)
    if df.is_empty():
        return Metrics(
            trades=0, markets=0, net_pnl=0.0, gross_pnl=0.0, fees=0.0, spread_cost=0.0,
            initial_capital=initial_capital, return_on_capital=0.0, hit_rate=0.0,
            avg_win=0.0, avg_loss=0.0, win_loss_ratio=0.0, expectancy_per_contract=0.0,
            total_contracts=0.0, sharpe_daily=0.0, max_drawdown=0.0, max_drawdown_pct=0.0,
            exposure=0.0, turnover=0.0, avg_holding_minutes=0.0, settled_fraction=0.0,
        )

    net = float(df["net_pnl"].sum())
    gross = float(df["gross_pnl"].sum())
    fees = float(df["fees"].sum())
    spread_cost = float(df["spread_cost"].sum()) if "spread_cost" in df.columns else 0.0
    contracts = float(df["contracts"].sum())

    wins = df.filter(pl.col("net_pnl") > 0)
    losses = df.filter(pl.col("net_pnl") < 0)
    avg_win = float(wins["net_pnl"].mean() or 0.0)
    avg_loss = float(losses["net_pnl"].mean() or 0.0)

    daily = daily_pnl(df)
    sharpe = sharpe_like(daily)
    dd, dd_pct = max_drawdown(df, initial_capital=initial_capital)

    # Notional traded over starting capital: how hard the capital was worked.
    notional = float((df["entry_price"] * df["contracts"]).sum())

    return Metrics(
        trades=df.height,
        markets=int(df["ticker"].n_unique()),
        net_pnl=net,
        gross_pnl=gross,
        fees=fees,
        spread_cost=spread_cost,
        initial_capital=initial_capital,
        return_on_capital=net / initial_capital if initial_capital else 0.0,
        hit_rate=float((df["net_pnl"] > 0).mean() or 0.0),
        avg_win=avg_win,
        avg_loss=avg_loss,
        win_loss_ratio=abs(avg_win / avg_loss) if avg_loss else math.inf,
        expectancy_per_contract=net / contracts if contracts else 0.0,
        total_contracts=contracts,
        sharpe_daily=sharpe,
        max_drawdown=dd,
        max_drawdown_pct=dd_pct,
        exposure=_exposure(equity),
        turnover=notional / initial_capital if initial_capital else 0.0,
        avg_holding_minutes=float(df["holding_minutes"].mean() or 0.0),
        settled_fraction=float(df["settled"].mean() or 0.0),
    )


def daily_pnl(df: pl.DataFrame) -> pl.DataFrame:
    """Net PnL per UTC day, keyed on exit time."""
    if df.is_empty() or "exit_ts" not in df.columns:
        return pl.DataFrame({"date": [], "net_pnl": []})
    return (
        df.drop_nulls("exit_ts")
        .with_columns(pl.col("exit_ts").dt.date().alias("date"))
        .group_by("date")
        .agg(pl.col("net_pnl").sum().alias("net_pnl"), pl.len().alias("trades"))
        .sort("date")
    )


def sharpe_like(daily: pl.DataFrame, *, periods_per_year: int = 252) -> float:
    """Annualised mean/std of daily PnL. Returns 0.0 when there is too little data."""
    if daily.is_empty() or daily.height < 2:
        return 0.0
    values = daily["net_pnl"].to_numpy().astype(float)
    sd = float(np.std(values, ddof=1))
    if sd == 0:
        return 0.0
    return float(np.mean(values) / sd * math.sqrt(periods_per_year))


def max_drawdown(df: pl.DataFrame, *, initial_capital: float = 10_000.0) -> tuple[float, float]:
    """Largest peak-to-trough fall of the cumulative-PnL curve, in dollars and percent."""
    if df.is_empty():
        return 0.0, 0.0
    ordered = df.drop_nulls("exit_ts").sort("exit_ts")
    if ordered.is_empty():
        return 0.0, 0.0
    curve = np.cumsum(ordered["net_pnl"].to_numpy().astype(float)) + initial_capital
    peak = np.maximum.accumulate(curve)
    drawdown = curve - peak
    worst = float(drawdown.min()) if len(drawdown) else 0.0
    idx = int(np.argmin(drawdown)) if len(drawdown) else 0
    pct = float(worst / peak[idx]) if len(peak) and peak[idx] else 0.0
    return abs(worst), abs(pct)


def _exposure(equity: pl.DataFrame | None) -> float:
    """Fraction of bars with a position open."""
    if equity is None or equity.is_empty() or "contracts" not in equity.columns:
        return 0.0
    return float((equity["contracts"] > 0).mean() or 0.0)


# -- breakdowns ---------------------------------------------------------------------


def _bucketise(
    df: pl.DataFrame, column: str, buckets: tuple[tuple[str, float, float], ...], alias: str
) -> pl.DataFrame:
    if df.is_empty() or column not in df.columns:
        return df
    expr = pl.when(pl.col(column).is_null()).then(pl.lit("unknown"))
    for label, lo, hi in buckets:
        expr = expr.when((pl.col(column) >= lo) & (pl.col(column) < hi)).then(pl.lit(label))
    return df.with_columns(expr.otherwise(pl.lit("unknown")).alias(alias))


def breakdown(
    df: pl.DataFrame, by: str, *, buckets: tuple[tuple[str, float, float], ...] | None = None
) -> pl.DataFrame:
    """Aggregate a trade log by a column, optionally bucketing a numeric column first.

    Known shorthands: ``price_bucket`` (entry price), ``tte_bucket`` (minutes to close at
    entry), ``spread_bucket`` (entry spread), ``series_ticker``, ``side``, ``exit_reason``.
    """
    if df.is_empty():
        return pl.DataFrame()

    source = {
        "price_bucket": ("entry_price", PRICE_BUCKETS),
        "tte_bucket": ("minutes_to_close_at_entry", TTE_BUCKETS),
        "spread_bucket": ("entry_spread", SPREAD_BUCKETS),
    }.get(by)
    if source is not None:
        column, default_buckets = source
        df = _bucketise(df, column, buckets or default_buckets, by)
    elif by not in df.columns:
        raise KeyError(f"cannot break down by {by!r}: not a column and not a known bucket")

    agg = (
        df.group_by(by)
        .agg(
            pl.len().alias("trades"),
            pl.col("ticker").n_unique().alias("markets"),
            pl.col("contracts").sum().alias("contracts"),
            pl.col("net_pnl").sum().alias("net_pnl"),
            pl.col("gross_pnl").sum().alias("gross_pnl"),
            pl.col("fees").sum().alias("fees"),
            (pl.col("spread_cost").sum() if "spread_cost" in df.columns else pl.lit(0.0)).alias(
                "spread_cost"
            ),
            (pl.col("net_pnl") > 0).mean().alias("hit_rate"),
            pl.col("net_pnl").mean().alias("avg_net_pnl"),
        )
        .with_columns(
            (pl.col("net_pnl") / pl.col("contracts")).alias("pnl_per_contract"),
        )
    )
    return agg.sort(by)


def concentration(df: pl.DataFrame, *, top_n: int = 5) -> dict[str, Any]:
    """How concentrated the result is in a few markets.

    A strategy whose profit comes almost entirely from two markets has not been tested, it
    has been sampled. ``top_n_share`` above ~0.8 with many markets traded is a red flag,
    and ``positive_markets`` versus ``markets`` shows whether the edge is broad.
    """
    if df.is_empty():
        return {"markets": 0, "top_n": top_n, "top_n_share": 0.0}
    per_market = (
        df.group_by("ticker")
        .agg(pl.col("net_pnl").sum().alias("net_pnl"))
        .sort("net_pnl", descending=True)
    )
    total = float(per_market["net_pnl"].sum())
    top = per_market.head(top_n)
    top_sum = float(top["net_pnl"].sum())
    positives = per_market.filter(pl.col("net_pnl") > 0)
    gross_profit = float(positives["net_pnl"].sum())

    # Share is measured against **gross profit** (the sum of winning markets), not against
    # net PnL. Dividing by net total is unusable in exactly the cases that matter: a
    # losing strategy gives a negative "share", and a break-even one divides by ~zero.
    # Against gross profit the figure is always in [0, 1] and reads the same way for a
    # winning and a losing run: "this fraction of all the profit earned came from N
    # markets".
    top_n_share = top_sum / gross_profit if gross_profit > 1e-9 else 0.0

    return {
        "markets": per_market.height,
        "top_n": top_n,
        "top_n_pnl": top_sum,
        "total_pnl": total,
        "gross_profit": gross_profit,
        "top_n_share": max(0.0, min(1.0, top_n_share)),
        "top_n_share_of_net": top_sum / total if total > 1e-9 else None,
        "positive_markets": positives.height,
        "negative_markets": int(per_market.filter(pl.col("net_pnl") < 0).height),
        "top_markets": top.to_dicts(),
        "pnl_gini": _gini(per_market["net_pnl"].to_numpy().astype(float)),
    }


def _gini(values: np.ndarray) -> float:
    """Gini coefficient of per-market PnL, shifted to be non-negative.

    0 means every market contributed equally; near 1 means one market is the whole result.
    """
    if values.size == 0:
        return 0.0
    shifted = values - values.min()
    total = shifted.sum()
    if total <= 0:
        return 0.0
    ordered = np.sort(shifted)
    n = ordered.size
    index = np.arange(1, n + 1)
    return float((2 * (index * ordered).sum()) / (n * total) - (n + 1) / n)


def cost_attribution(df: pl.DataFrame) -> dict[str, float]:
    """Split the result into mid-to-mid PnL, spread cost and fees.

    ``mid_to_mid_pnl - spread_cost - fees == net_pnl`` by construction, so this is a
    decomposition rather than an estimate.
    """
    if df.is_empty():
        return {"mid_to_mid_pnl": 0.0, "spread_cost": 0.0, "fees": 0.0, "net_pnl": 0.0}
    return {
        "mid_to_mid_pnl": (
            float(df["mid_to_mid_pnl"].sum()) if "mid_to_mid_pnl" in df.columns else 0.0
        ),
        "spread_cost": float(df["spread_cost"].sum()) if "spread_cost" in df.columns else 0.0,
        "fees": float(df["fees"].sum()),
        "gross_pnl": float(df["gross_pnl"].sum()),
        "net_pnl": float(df["net_pnl"].sum()),
    }


def _clean(value: Any) -> Any:
    if isinstance(value, float) and (math.isinf(value) or math.isnan(value)):
        return None
    return value
