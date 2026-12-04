"""Causal indicators for prediction-market prices.

**Every function here is strictly causal**: the value at index ``t`` depends only on inputs
at indices ``<= t``. That is the single most important property in this file, because a
lookahead bug in an indicator silently invalidates every backtest built on it. The
rolling helpers use polars' trailing windows (which look backwards), and nothing shifts
data forward. ``tests/test_lookahead.py`` asserts this by truncation.

Two prediction-market specifics shape the design:

* **Prices are probabilities bounded in [0, 1].** Ordinary standard deviation bands run
  off the end of that range near 0 and 1, where most expiring markets live. So every band
  indicator can work in **log-odds** space, where the bounds map to ±inf and a symmetric
  band stays inside [0, 1] when mapped back.
* **Nulls are real.** A null trade price means "quoted, not traded". Indicators propagate
  nulls rather than filling them, and ``min_periods`` keeps a window from producing a value
  before it has enough history.
"""

from __future__ import annotations

import numpy as np
import polars as pl

#: Clamp applied before the log-odds transform. Kalshi quotes reach exactly 0.0000 and
#: 1.0000 (an empty book, or a market that has effectively resolved), and log-odds is
#: infinite there. 1e-6 keeps the transform finite while staying far below the finest
#: tick size ($0.0001).
LOG_ODDS_EPS = 1e-6


def _expr(price: str | pl.Expr) -> pl.Expr:
    return pl.col(price) if isinstance(price, str) else price


def sma(price: str | pl.Expr, window: int, *, min_periods: int | None = None) -> pl.Expr:
    """Simple moving average over a trailing window ending at the current bar."""
    return _expr(price).rolling_mean(window_size=window, min_samples=min_periods or window)


rolling_mean = sma


def rolling_std(
    price: str | pl.Expr, window: int, *, min_periods: int | None = None, ddof: int = 1
) -> pl.Expr:
    """Trailing rolling standard deviation.

    ``ddof=1`` (sample) by default, matching the convention used for Bollinger bands.
    """
    return _expr(price).rolling_std(
        window_size=window, min_samples=min_periods or window, ddof=ddof
    )


def ema(price: str | pl.Expr, span: int, *, adjust: bool = False) -> pl.Expr:
    """Exponential moving average.

    ``adjust=False`` gives the recursive form, which is what a live implementation would
    compute bar by bar; ``adjust=True`` reweights the whole history each step.
    """
    return _expr(price).ewm_mean(span=span, adjust=adjust, ignore_nulls=True)


def returns(price: str | pl.Expr, periods: int = 1, *, log: bool = False) -> pl.Expr:
    """Backward-looking returns: ``p_t / p_{t-periods} - 1`` (or the log of that ratio)."""
    p = _expr(price)
    prev = p.shift(periods)
    return (p / prev).log() if log else (p / prev - 1.0)


def zscore(
    price: str | pl.Expr, window: int, *, min_periods: int | None = None, ddof: int = 1
) -> pl.Expr:
    """Trailing z-score: ``(p_t - mean) / std`` over the window ending at ``t``."""
    p = _expr(price)
    mean = sma(p, window, min_periods=min_periods)
    std = rolling_std(p, window, min_periods=min_periods, ddof=ddof)
    # A flat window has zero dispersion; a z-score is undefined there, not infinite.
    return pl.when(std > 0).then((p - mean) / std).otherwise(None)


def log_odds(price: str | pl.Expr, *, eps: float = LOG_ODDS_EPS) -> pl.Expr:
    """``log(p / (1 - p))``, with ``p`` clamped to ``[eps, 1 - eps]``.

    Why this matters for prediction markets: a 2-cent move from 0.50 to 0.52 is a small
    change in implied probability, while 0.01 to 0.03 triples it. Bands fitted in price
    space treat those identically; in log-odds space they do not. Mapping back through
    :func:`log_odds_to_price` also guarantees bands stay inside [0, 1].
    """
    p = _expr(price).clip(eps, 1.0 - eps)
    return (p / (1.0 - p)).log()


def log_odds_to_price(value: str | pl.Expr) -> pl.Expr:
    """Inverse of :func:`log_odds`: the logistic function."""
    v = _expr(value)
    return 1.0 / (1.0 + (-v).exp())


def bollinger(
    price: str | pl.Expr,
    window: int = 20,
    sigma: float = 2.0,
    *,
    in_log_odds: bool = False,
    min_periods: int | None = None,
    prefix: str = "bb",
) -> list[pl.Expr]:
    """Bollinger bands as a list of named expressions.

    Returns ``{prefix}_mid``, ``{prefix}_upper``, ``{prefix}_lower``, ``{prefix}_width``
    and ``{prefix}_pct`` (position within the bands: 0 at the lower band, 1 at the upper).

    With ``in_log_odds=True`` the mean and standard deviation are computed on
    ``log(p/(1-p))`` and the three levels are mapped back to price space, so the bands are
    asymmetric in price and can never leave [0, 1]. ``width`` and ``pct`` are still
    reported in price space so they stay comparable across bases.

    All windows are trailing, so band values at ``t`` use only bars up to ``t``.
    """
    base = log_odds(price) if in_log_odds else _expr(price)
    mean = sma(base, window, min_periods=min_periods)
    std = rolling_std(base, window, min_periods=min_periods)
    upper_raw = mean + sigma * std
    lower_raw = mean - sigma * std

    if in_log_odds:
        mid = log_odds_to_price(mean)
        upper = log_odds_to_price(upper_raw)
        lower = log_odds_to_price(lower_raw)
    else:
        mid, upper, lower = mean, upper_raw, lower_raw

    span = upper - lower
    p = _expr(price)
    pct = pl.when(span > 0).then((p - lower) / span).otherwise(None)

    return [
        mid.alias(f"{prefix}_mid"),
        upper.alias(f"{prefix}_upper"),
        lower.alias(f"{prefix}_lower"),
        span.alias(f"{prefix}_width"),
        pct.alias(f"{prefix}_pct"),
    ]


def realized_vol(
    price: str | pl.Expr, window: int = 20, *, min_periods: int | None = None
) -> pl.Expr:
    """Trailing standard deviation of one-period log returns."""
    return rolling_std(returns(price, 1, log=True), window, min_periods=min_periods)


def spread(
    bid: str | pl.Expr = "yes_bid_close", ask: str | pl.Expr = "yes_ask_close"
) -> pl.Expr:
    """Quoted spread in dollars."""
    return _expr(ask) - _expr(bid)


def relative_spread(
    bid: str | pl.Expr = "yes_bid_close", ask: str | pl.Expr = "yes_ask_close"
) -> pl.Expr:
    """Spread as a fraction of the mid, which is the cost that actually matters.

    A 1-cent spread is ~2% of a 50-cent mid but 100% of a 1-cent mid, so absolute spread
    badly understates the cost of trading cheap contracts.
    """
    b, a = _expr(bid), _expr(ask)
    mid = (a + b) / 2
    return pl.when(mid > 0).then((a - b) / mid).otherwise(None)


def time_to_expiry_minutes(
    close_time: object, ts: str | pl.Expr = "end_period_ts"
) -> pl.Expr:
    """Minutes from each bar to the market's close.

    Uses ``close_time`` rather than an expiration field because trading — and therefore any
    exit — stops at close. Note Kalshi can move ``close_time`` *earlier* on markets with
    ``can_close_early``, so this is the scheduled close as last observed, not a guarantee.
    """
    return (pl.lit(close_time) - _expr(ts)).dt.total_seconds() / 60.0


def add_features(
    bars: pl.DataFrame, exprs: list[pl.Expr], *, close_time: object = None
) -> pl.DataFrame:
    """Apply feature expressions to a bar frame, adding time-to-expiry when known."""
    out = bars.with_columns(exprs)
    if close_time is not None and "minutes_to_close" not in out.columns:
        out = out.with_columns(time_to_expiry_minutes(close_time).alias("minutes_to_close"))
    return out


def crossed_above(series: str | pl.Expr, level: str | pl.Expr) -> pl.Expr:
    """True on the bar where ``series`` crosses from <= to > ``level``.

    Uses only the current and previous bar, so it is causal.
    """
    s, lv = _expr(series), _expr(level)
    return (s > lv) & (s.shift(1) <= lv.shift(1))


def crossed_below(series: str | pl.Expr, level: str | pl.Expr) -> pl.Expr:
    """True on the bar where ``series`` crosses from >= to < ``level``."""
    s, lv = _expr(series), _expr(level)
    return (s < lv) & (s.shift(1) >= lv.shift(1))


def to_numpy(bars: pl.DataFrame, columns: list[str]) -> dict[str, np.ndarray]:
    """Extract columns as float arrays with nulls as NaN, for the backtest loop.

    The engine works on contiguous arrays; ``None`` becomes ``np.nan`` so "missing" stays
    distinguishable from zero.
    """
    out: dict[str, np.ndarray] = {}
    for col in columns:
        if col not in bars.columns:
            out[col] = np.full(bars.height, np.nan)
            continue
        series = bars[col]
        if series.dtype == pl.Boolean:
            out[col] = series.fill_null(False).to_numpy().astype(bool)
        else:
            out[col] = series.cast(pl.Float64).to_numpy().astype(float)
    return out
