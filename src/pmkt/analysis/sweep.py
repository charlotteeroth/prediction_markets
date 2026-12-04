"""Parameter sweeps and heatmaps.

A sweep is the easiest way to fool yourself, so two things here are deliberate:

* Results carry the **number of trades** alongside PnL, and :func:`best` refuses to pick a
  winner from fewer than ``min_trades``. Over a grid of 50 combinations the best cell is
  very often one that traded four times and got lucky.
* :func:`heatmap_frame` returns tidy rows, not a pivoted display table. Pivoting is the
  dashboard's and the plot's job; keeping the data tidy means the same sweep output feeds a
  Plotly heatmap, a notebook, and a CSV without reshaping twice.
"""

from __future__ import annotations

import itertools
import logging
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from pmkt.backtest.portfolio import PortfolioResult

log = logging.getLogger(__name__)


@dataclass
class SweepResult:
    """One grid cell: the parameters tried and the metrics they produced."""

    params: dict[str, Any]
    metrics: dict[str, Any] = field(default_factory=dict)
    error: str | None = None

    def row(self) -> dict[str, Any]:
        row: dict[str, Any] = dict(self.params)
        row.update(self.metrics)
        row["error"] = self.error
        return row


def grid(space: dict[str, Sequence[Any]]) -> list[dict[str, Any]]:
    """Cartesian product of a parameter space, as a list of parameter dicts.

    Order follows ``space``'s insertion order, so sweep output is reproducible and the
    first two keys make natural heatmap axes.
    """
    if not space:
        return [{}]
    keys = list(space)
    return [dict(zip(keys, values, strict=True)) for values in itertools.product(*space.values())]


def sweep(
    run: Callable[[dict[str, Any]], PortfolioResult],
    space: dict[str, Sequence[Any]],
    *,
    base_params: dict[str, Any] | None = None,
    on_error: str = "record",
) -> list[SweepResult]:
    """Run ``run`` once per point in ``space``.

    Args:
        run: Takes a merged parameter dict and returns a :class:`PortfolioResult`.
        space: Parameter name to the values to try.
        base_params: Fixed parameters merged under every grid point.
        on_error: ``"record"`` stores the exception and continues — one bad corner of the
            grid should not discard the whole sweep. ``"raise"`` re-raises.
    """
    if on_error not in ("record", "raise"):
        raise ValueError("on_error must be 'record' or 'raise'")

    points = grid(space)
    log.info("sweeping %d parameter combinations", len(points))
    results: list[SweepResult] = []

    for index, point in enumerate(points, start=1):
        params = {**(base_params or {}), **point}
        try:
            result = run(params)
        except Exception as exc:  # noqa: BLE001 - recorded per cell by design
            if on_error == "raise":
                raise
            log.warning("sweep point %s failed: %s", point, exc)
            results.append(SweepResult(params=point, error=f"{type(exc).__name__}: {exc}"))
            continue

        metrics = result.metrics.to_dict() if result.metrics else {}
        metrics["markets_traded"] = (
            int(result.trades["ticker"].n_unique()) if not result.trades.is_empty() else 0
        )
        results.append(SweepResult(params=point, metrics=metrics))
        log.debug("sweep %d/%d %s -> net_pnl %s", index, len(points), point,
                  metrics.get("net_pnl"))
    return results


def sweep_frame(results: Iterable[SweepResult]) -> pl.DataFrame:
    """Tidy frame of sweep results, one row per grid point."""
    rows = [r.row() for r in results]
    if not rows:
        return pl.DataFrame()
    return pl.DataFrame(rows, infer_schema_length=None)


def heatmap_frame(
    results: Iterable[SweepResult],
    *,
    x: str,
    y: str,
    metric: str = "net_pnl",
) -> pl.DataFrame:
    """Tidy ``(x, y, metric, trades)`` rows for a heatmap.

    ``trades`` rides along so a chart or reader can grey out thin cells rather than
    treating a 3-trade cell as comparable to a 300-trade one.
    """
    df = sweep_frame(results)
    if df.is_empty():
        return pl.DataFrame()
    for column in (x, y):
        if column not in df.columns:
            raise KeyError(f"{column!r} is not a swept parameter; have {sorted(df.columns)}")
    if metric not in df.columns:
        raise KeyError(f"{metric!r} is not a recorded metric; have {sorted(df.columns)}")
    return df.select(
        pl.col(x).alias("x"),
        pl.col(y).alias("y"),
        pl.col(metric).alias("metric"),
        pl.col("trades") if "trades" in df.columns else pl.lit(None).alias("trades"),
    ).sort("y", "x")


def best(
    results: Iterable[SweepResult],
    *,
    metric: str = "net_pnl",
    min_trades: int = 20,
    maximise: bool = True,
) -> SweepResult | None:
    """Best grid point by ``metric``, ignoring cells with too few trades.

    The ``min_trades`` floor is the point of this function. The top cell of a sweep is
    frequently one that barely traded, and reporting it as "the best parameters" is how a
    sweep turns into overfitting. Returns ``None`` when nothing clears the floor, which is
    a real answer: the grid found nothing worth trusting.
    """
    eligible = [
        r
        for r in results
        if r.error is None
        and r.metrics.get(metric) is not None
        and float(r.metrics.get("trades", 0) or 0) >= min_trades
    ]
    if not eligible:
        return None
    return max(
        eligible,
        key=lambda r: float(r.metrics[metric]) * (1 if maximise else -1),
    )


def stability(results: Iterable[SweepResult], *, metric: str = "net_pnl") -> dict[str, Any]:
    """How much the metric varies across the grid, and how much of it is positive.

    A strategy whose results flip sign between neighbouring parameter values is fitted to
    noise, whatever its best cell says. ``positive_fraction`` near 0.5 with a wide spread is
    the signature to distrust.
    """
    df = sweep_frame(results)
    if df.is_empty() or metric not in df.columns:
        return {}
    values = df.filter(pl.col(metric).is_not_null())[metric]
    if values.is_empty():
        return {}
    return {
        "points": int(values.len()),
        "mean": float(values.mean()),
        "median": float(values.median()),
        "std": float(values.std() or 0.0),
        "min": float(values.min()),
        "max": float(values.max()),
        "positive_fraction": float((values > 0).mean()),
    }
