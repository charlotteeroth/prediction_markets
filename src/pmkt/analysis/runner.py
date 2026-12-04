"""Config-driven backtest runs.

One YAML file fully determines a run, and the run directory holds everything needed to
explain or reproduce it: the config as given, the resolved ticker list, the trade log, the
metrics, the breakdowns, the lookahead-guard verdict and the plots.

Two choices are deliberate:

* The **resolved ticker list is written out**, not just the universe filter that produced
  it. A universe is a query against stored markets, so the same filter returns a different
  set tomorrow. Without the resolved list, a run is not reproducible.
* The **lookahead guard runs as part of every run** unless switched off. A guard that is a
  separate optional command is a guard nobody runs.
"""

from __future__ import annotations

import json
import logging
import platform
import subprocess
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pmkt.analysis import plots
from pmkt.analysis.guard import run_guards, summarise_guards
from pmkt.analysis.splits import event_grouped_split, market_split, walk_forward
from pmkt.analysis.sweep import best, heatmap_frame, stability, sweep, sweep_frame
from pmkt.backtest.engine import BacktestEngine, EngineConfig
from pmkt.backtest.execution import ExecutionConfig
from pmkt.backtest.fees import KalshiQuadraticFees, NoFees
from pmkt.backtest.metrics import breakdown, concentration, cost_attribution
from pmkt.backtest.portfolio import PortfolioBacktest, PortfolioResult
from pmkt.data.loader import DataLoader
from pmkt.ingest.universe import UniverseSpec
from pmkt.strategies.registry import get_strategy

log = logging.getLogger(__name__)

RUNS_DIR = Path("runs")

#: Breakdown dimensions written for every run. These are the four that change how a result
#: should be read: a strategy that only works on cheap contracts, only near expiry, only on
#: tight spreads, or only on one series is a different animal from one that generalises.
BREAKDOWNS = ("price_bucket", "tte_bucket", "spread_bucket", "series_ticker")


@dataclass
class RunConfig:
    """A complete backtest specification."""

    strategy: str
    params: dict[str, Any] = field(default_factory=dict)
    #: Either a universe name/path, or an explicit ticker list.
    universe: str | None = None
    tickers: list[str] = field(default_factory=list)
    interval: int = 1
    resample_to: int | None = None
    start: str | None = None
    end: str | None = None
    data_dir: str = "data"
    mode: str = "independent"
    engine: dict[str, Any] = field(default_factory=dict)
    execution: dict[str, Any] = field(default_factory=dict)
    fees: dict[str, Any] = field(default_factory=dict)
    loader: dict[str, Any] = field(default_factory=dict)
    sweep_space: dict[str, list[Any]] = field(default_factory=dict)
    sweep_min_trades: int = 20
    split: dict[str, Any] = field(default_factory=dict)
    guard: bool = True
    name: str | None = None
    notes: str = ""

    @classmethod
    def load(cls, path: Path | str) -> RunConfig:
        data = yaml.safe_load(Path(path).read_text()) or {}
        unknown = set(data) - {f.name for f in cls.__dataclass_fields__.values()}
        if unknown:
            # Loud, because a silently ignored key in a config is a silently wrong backtest.
            raise ValueError(f"unknown config keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict[str, Any]:
        return {k: v for k, v in self.__dict__.items()}

    def resolve_tickers(self, loader: DataLoader) -> list[str]:
        """Explicit tickers if given, else expand the universe against stored markets."""
        if self.tickers:
            return list(self.tickers)
        if not self.universe:
            raise ValueError("config must set either 'tickers' or 'universe'")
        path = Path(self.universe)
        spec = (
            UniverseSpec.load(path)
            if path.exists()
            else UniverseSpec.load_named(self.universe)
        )
        resolved = spec.resolve(loader.store)
        return resolved["ticker"].to_list()

    def build_engine(self) -> BacktestEngine:
        strategy_cls = get_strategy(self.strategy)
        fee_kind = self.fees.get("model", "kalshi_quadratic")
        if fee_kind == "none":
            fee_model: Any = NoFees()
        elif fee_kind == "kalshi_quadratic":
            fee_model = KalshiQuadraticFees(
                **{k: v for k, v in self.fees.items() if k != "model"}
            )
        else:
            raise ValueError(f"unknown fee model {fee_kind!r}")
        return BacktestEngine(
            strategy_cls(self.params),
            config=EngineConfig(**self.engine),
            execution=ExecutionConfig(**self.execution),
            fee_model=fee_model,
        )


def _git_revision() -> str | None:
    """Current commit, so a run can be tied to the code that produced it."""
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, timeout=5, check=False
        )
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def _write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, default=str))


def run_from_config(
    config: RunConfig | Path | str,
    *,
    out_dir: Path | str = RUNS_DIR,
    tag: str | None = None,
) -> Path:
    """Execute a config and write ``runs/<timestamp>[-tag]/``. Returns the directory."""
    cfg = config if isinstance(config, RunConfig) else RunConfig.load(config)
    started = datetime.now(UTC)
    stamp = started.strftime("%Y%m%dT%H%M%SZ")
    label = tag or cfg.name or cfg.strategy
    run_dir = Path(out_dir) / f"{stamp}-{label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    log.info("run %s starting", run_dir)

    loader = DataLoader(cfg.data_dir)
    tickers = cfg.resolve_tickers(loader)
    if not tickers:
        raise ValueError("no markets matched this config")

    engine = engine_for(cfg)
    result = _run_portfolio(cfg, loader, engine, tickers)

    artefacts: dict[str, Any] = {
        "config": cfg.to_dict(),
        "resolved_tickers": tickers,
        "strategy": engine.strategy.describe(),
        "started_at": started.isoformat(),
        "git_revision": _git_revision(),
        "python": platform.python_version(),
    }
    _write_json(run_dir / "config.json", artefacts)
    (run_dir / "tickers.txt").write_text("\n".join(tickers) + "\n")

    _write_results(run_dir, cfg, result)

    if cfg.guard:
        _write_guard(run_dir, cfg, loader, tickers)
    if cfg.split:
        _write_split(run_dir, cfg, loader, tickers)
    if cfg.sweep_space:
        _write_sweep(run_dir, cfg, loader, tickers)

    summary = result.summary()
    summary["finished_at"] = datetime.now(UTC).isoformat()
    summary["markets_requested"] = len(tickers)
    summary["markets_with_bars"] = len(result.per_market)
    _write_json(run_dir / "summary.json", summary)
    (run_dir / "report.md").write_text(_report(cfg, result, tickers, run_dir))
    log.info("run %s complete: net_pnl %.2f", run_dir, summary["metrics"].get("net_pnl", 0.0))
    return run_dir


def engine_for(cfg: RunConfig) -> BacktestEngine:
    """Build the engine a config describes. Separate so sweeps can rebuild it per point."""
    return cfg.build_engine()


def _loader_kwargs(cfg: RunConfig) -> dict[str, Any]:
    kwargs = dict(cfg.loader)
    if cfg.resample_to:
        kwargs["resample_to"] = cfg.resample_to
    return kwargs


def _parse_ts(value: str | None) -> datetime | None:
    if not value:
        return None
    parsed = datetime.fromisoformat(value)
    return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)


def _run_portfolio(
    cfg: RunConfig, loader: DataLoader, engine: BacktestEngine, tickers: list[str]
) -> PortfolioResult:
    return PortfolioBacktest(engine, loader, mode=cfg.mode).run(
        tickers,
        interval=cfg.interval,
        start=_parse_ts(cfg.start),
        end=_parse_ts(cfg.end),
        **_loader_kwargs(cfg),
    )


def _write_results(run_dir: Path, cfg: RunConfig, result: PortfolioResult) -> None:
    """Trade log, equity curve, metrics, breakdowns and plots."""
    trades = result.trades
    if not trades.is_empty():
        trades.write_parquet(run_dir / "trades.parquet")
        # CSV too: a trade log is the one artefact someone opens by hand.
        trades.write_csv(run_dir / "trades.csv")
    if not result.equity_curve.is_empty():
        result.equity_curve.write_parquet(run_dir / "equity.parquet")

    _write_json(
        run_dir / "metrics.json",
        {
            "metrics": result.metrics.to_dict() if result.metrics else {},
            "cost_attribution": cost_attribution(trades),
            "concentration": concentration(trades, top_n=5),
            "blocked": result.blocked,
            "errors": result.errors,
        },
    )

    breakdown_dir = run_dir / "breakdowns"
    breakdown_dir.mkdir(exist_ok=True)
    figures = run_dir / "plots"
    figures.mkdir(exist_ok=True)

    for dimension in BREAKDOWNS:
        frame = breakdown(trades, by=dimension)
        if frame.is_empty():
            continue
        frame.write_csv(breakdown_dir / f"{dimension}.csv")
        plots.save(
            plots.pnl_breakdown(frame, by=dimension), figures / f"pnl_by_{dimension}.png"
        )

    plots.save(
        plots.equity_curve(result.equity_curve, title=f"{cfg.strategy} ({result.mode})"),
        figures / "equity_curve.png",
    )
    plots.save(plots.cost_waterfall(cost_attribution(trades)), figures / "cost_attribution.png")


def _write_guard(
    run_dir: Path, cfg: RunConfig, loader: DataLoader, tickers: list[str]
) -> None:
    """Run the lookahead guard on a sample of markets and record the verdict."""
    basis = get_strategy(cfg.strategy).price_basis
    sample = tickers[:20]  # Guard runs cost 2 extra backtests per market per split point.
    markets = []
    for ticker in sample:
        market = loader.get_market(
            ticker,
            interval=cfg.interval,
            start=_parse_ts(cfg.start),
            end=_parse_ts(cfg.end),
            price_basis=basis,
            **_loader_kwargs(cfg),
        )
        if market.bars.height >= 2:
            markets.append(market)

    results = run_guards(lambda: engine_for(cfg), markets)
    summary = summarise_guards(results)
    summary["markets_checked"] = len(markets)
    _write_json(run_dir / "lookahead_guard.json",
                {"summary": summary, "checks": [r.describe() for r in results]})
    if summary["verdict"] == "fail":
        log.error("LOOKAHEAD GUARD FAILED for %s: %s", cfg.strategy, summary["failures"][:3])
    elif summary["verdict"] == "inconclusive":
        log.warning("lookahead guard inconclusive: no pre-split decisions to compare")


def _write_split(
    run_dir: Path, cfg: RunConfig, loader: DataLoader, tickers: list[str]
) -> None:
    """Train/test or walk-forward evaluation, each side backtested separately."""
    kind = cfg.split.get("kind", "market")
    options = {k: v for k, v in cfg.split.items() if k != "kind"}
    engine = engine_for(cfg)

    if kind == "walk_forward":
        folds = walk_forward(loader, tickers, **options)
    elif kind == "event":
        folds = [event_grouped_split(loader, tickers, **options)]
    elif kind == "market":
        folds = [market_split(tickers, **options)]
    else:
        raise ValueError(f"unknown split kind {kind!r}")

    rows: list[dict[str, Any]] = []
    for fold in folds:
        entry: dict[str, Any] = fold.describe()
        for label, subset in (("train", fold.train), ("test", fold.test)):
            if not subset:
                continue
            part = _run_portfolio(cfg, loader, engine, subset)
            metrics = part.metrics.to_dict() if part.metrics else {}
            entry[f"{label}_net_pnl"] = metrics.get("net_pnl")
            entry[f"{label}_trades"] = metrics.get("trades")
            entry[f"{label}_hit_rate"] = metrics.get("hit_rate")
            entry[f"{label}_expectancy_per_contract"] = metrics.get("expectancy_per_contract")
        rows.append(entry)

    _write_json(run_dir / "splits.json", {"kind": kind, "folds": rows})
    if rows:
        pl.DataFrame(rows, infer_schema_length=None).write_csv(run_dir / "splits.csv")


def _write_sweep(
    run_dir: Path, cfg: RunConfig, loader: DataLoader, tickers: list[str]
) -> None:
    """Parameter sweep, its heatmap and a stability summary."""

    def run_point(params: dict[str, Any]) -> PortfolioResult:
        point_cfg = RunConfig(**{**cfg.to_dict(), "params": {**cfg.params, **params},
                                "sweep_space": {}, "split": {}, "guard": False})
        return _run_portfolio(point_cfg, loader, engine_for(point_cfg), tickers)

    results = sweep(run_point, {k: list(v) for k, v in cfg.sweep_space.items()})
    frame = sweep_frame(results)
    if not frame.is_empty():
        frame.write_csv(run_dir / "sweep.csv")

    top = best(results, min_trades=cfg.sweep_min_trades)
    _write_json(
        run_dir / "sweep.json",
        {
            "points": len(results),
            "min_trades": cfg.sweep_min_trades,
            "best": {"params": top.params, "metrics": top.metrics} if top else None,
            "best_is_none_reason": None
            if top
            else f"no grid point reached {cfg.sweep_min_trades} trades",
            "stability": stability(results),
        },
    )

    axes = list(cfg.sweep_space)
    if len(axes) >= 2:
        tidy = heatmap_frame(results, x=axes[0], y=axes[1])
        plots.save(
            plots.sweep_heatmap(
                tidy,
                x_label=axes[0],
                y_label=axes[1],
                min_trades=cfg.sweep_min_trades,
            ),
            run_dir / "plots" / "sweep_heatmap.png",
        )


def _report(cfg: RunConfig, result: PortfolioResult, tickers: list[str], run_dir: Path) -> str:
    """Human-readable summary, deliberately leading with the caveats."""
    metrics = result.metrics.to_dict() if result.metrics else {}
    conc = concentration(result.trades, top_n=5)
    costs = cost_attribution(result.trades)
    guard_path = run_dir / "lookahead_guard.json"
    guard = json.loads(guard_path.read_text())["summary"] if guard_path.exists() else {}

    lines = [
        f"# {cfg.name or cfg.strategy}",
        "",
        f"- Strategy: `{cfg.strategy}` {cfg.params}",
        f"- Markets: {len(result.per_market)} of {len(tickers)} requested",
        f"- Mode: {result.mode}; interval {cfg.interval}m"
        + (f" resampled to {cfg.resample_to}m" if cfg.resample_to else ""),
        f"- Lookahead guard: **{guard.get('verdict', 'not run')}**"
        + (f" ({guard.get('trades_compared', 0)} bar-decisions compared)" if guard else ""),
        "",
        "## Headline",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Net PnL | ${metrics.get('net_pnl', 0):,.2f} |",
        f"| Return on capital | {metrics.get('return_on_capital', 0) * 100:.2f}% |",
        f"| Trades | {metrics.get('trades', 0)} |",
        f"| Hit rate | {metrics.get('hit_rate', 0) * 100:.1f}% |",
        f"| Expectancy per contract | ${metrics.get('expectancy_per_contract', 0):.4f} |",
        f"| Sharpe-like (daily) | {metrics.get('sharpe_daily', 0):.2f} |",
        f"| Max drawdown | ${metrics.get('max_drawdown', 0):,.2f} |",
        "",
        "## Where the money went",
        "",
        f"- Mid-to-mid gross: ${costs.get('mid_to_mid_pnl', 0):,.2f}",
        f"- Spread paid: ${costs.get('spread_cost', 0):,.2f}",
        f"- Fees paid: ${costs.get('fees', 0):,.2f}",
        "",
        "## Concentration",
        "",
        f"- Top 5 markets are {conc.get('top_n_share', 0) * 100:.1f}% of gross profit",
        f"- Gini across markets: {conc.get('gini', 0):.2f}",
    ]
    if conc.get("warning"):
        lines += ["", f"> **{conc['warning']}**"]
    if result.blocked:
        lines += ["", "## Blocked actions", ""] + [
            f"- {k}: {v}" for k, v in sorted(result.blocked.items())
        ]
    lines += [
        "",
        "## Caveats",
        "",
        "- Fee coefficients are unverified; see `docs/assumptions.md`.",
        "- Fills assume the backtest's own order never moved the quoted price.",
        "",
    ]
    return "\n".join(lines)
