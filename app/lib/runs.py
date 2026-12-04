"""Reading ``runs/<timestamp>/`` directories produced by ``pmkt run``.

Kept separate from :mod:`app.lib.db` because run artefacts are files, not database tables —
and because a run directory may be partial (a run that failed midway still leaves a config
and maybe a trade log), so every reader here tolerates missing pieces rather than assuming a
complete set.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import polars as pl
import streamlit as st

RUNS_DIR = Path("runs")
CACHE_TTL = 30


@dataclass
class Run:
    """One run directory, loaded lazily."""

    path: Path
    config: dict[str, Any] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)
    metrics: dict[str, Any] = field(default_factory=dict)
    guard: dict[str, Any] = field(default_factory=dict)

    @property
    def name(self) -> str:
        return self.path.name

    @property
    def strategy(self) -> str:
        return str(self.config.get("config", {}).get("strategy", "?"))

    @property
    def params(self) -> dict[str, Any]:
        return dict(self.config.get("config", {}).get("params", {}))

    @property
    def guard_verdict(self) -> str:
        return str(self.guard.get("summary", {}).get("verdict", "not run"))

    def headline(self) -> dict[str, Any]:
        return self.summary.get("metrics", {}) or self.metrics.get("metrics", {})


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


@st.cache_data(ttl=CACHE_TTL)
def list_runs(runs_dir: str = str(RUNS_DIR)) -> list[str]:
    """Run directory names, newest first. Names are timestamp-prefixed, so sorting works."""
    root = Path(runs_dir)
    if not root.exists():
        return []
    return sorted((p.name for p in root.iterdir() if p.is_dir()), reverse=True)


@st.cache_data(ttl=CACHE_TTL)
def load_run(name: str, runs_dir: str = str(RUNS_DIR)) -> dict[str, Any]:
    """Load a run's JSON artefacts as a plain dict.

    Returns a dict rather than a :class:`Run` because ``st.cache_data`` pickles its return
    value, and a plain dict survives that without surprises.
    """
    path = Path(runs_dir) / name
    return {
        "path": str(path),
        "config": _read_json(path / "config.json"),
        "summary": _read_json(path / "summary.json"),
        "metrics": _read_json(path / "metrics.json"),
        "guard": _read_json(path / "lookahead_guard.json"),
        "sweep": _read_json(path / "sweep.json"),
        "splits": _read_json(path / "splits.json"),
    }


def run_object(name: str, runs_dir: str = str(RUNS_DIR)) -> Run:
    data = load_run(name, runs_dir)
    return Run(
        path=Path(data["path"]),
        config=data["config"],
        summary=data["summary"],
        metrics=data["metrics"],
        guard=data["guard"],
    )


@st.cache_data(ttl=CACHE_TTL)
def trades(name: str, runs_dir: str = str(RUNS_DIR)) -> pl.DataFrame:
    path = Path(runs_dir) / name / "trades.parquet"
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


@st.cache_data(ttl=CACHE_TTL)
def equity(name: str, runs_dir: str = str(RUNS_DIR)) -> pl.DataFrame:
    path = Path(runs_dir) / name / "equity.parquet"
    return pl.read_parquet(path) if path.exists() else pl.DataFrame()


@st.cache_data(ttl=CACHE_TTL)
def sweep_frame(name: str, runs_dir: str = str(RUNS_DIR)) -> pl.DataFrame:
    path = Path(runs_dir) / name / "sweep.csv"
    return pl.read_csv(path) if path.exists() else pl.DataFrame()


@st.cache_data(ttl=CACHE_TTL)
def breakdown(name: str, dimension: str, runs_dir: str = str(RUNS_DIR)) -> pl.DataFrame:
    path = Path(runs_dir) / name / "breakdowns" / f"{dimension}.csv"
    return pl.read_csv(path) if path.exists() else pl.DataFrame()


def per_market_pnl(trade_log: pl.DataFrame) -> pl.DataFrame:
    """Net PnL per market, for the concentration view."""
    if trade_log.is_empty():
        return pl.DataFrame()
    return (
        trade_log.group_by("ticker")
        .agg(
            pl.col("net_pnl").sum().alias("net_pnl"),
            pl.len().alias("trades"),
        )
        .sort("net_pnl", descending=True)
    )


def comparison_table(names: list[str], runs_dir: str = str(RUNS_DIR)) -> pl.DataFrame:
    """Headline metrics for several runs, one row per run."""
    rows: list[dict[str, Any]] = []
    for name in names:
        run = run_object(name, runs_dir)
        metrics = run.headline()
        rows.append(
            {
                "run": name,
                "strategy": run.strategy,
                "guard": run.guard_verdict,
                "trades": metrics.get("trades"),
                "markets": metrics.get("markets"),
                "net_pnl": metrics.get("net_pnl"),
                "return_on_capital": metrics.get("return_on_capital"),
                "hit_rate": metrics.get("hit_rate"),
                "expectancy_per_contract": metrics.get("expectancy_per_contract"),
                "sharpe_daily": metrics.get("sharpe_daily"),
                "max_drawdown": metrics.get("max_drawdown"),
                "fees": metrics.get("fees"),
                "spread_cost": metrics.get("spread_cost"),
            }
        )
    return pl.DataFrame(rows, infer_schema_length=None) if rows else pl.DataFrame()
