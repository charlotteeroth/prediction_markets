"""``pmkt`` — backtesting CLI.

``pmkt run configs/bollinger_basic.yaml`` executes a config and writes ``runs/<timestamp>/``.
The other commands are for looking at what came out, and for running the lookahead guard on
its own while developing a strategy.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from pmkt.analysis.guard import run_guards, summarise_guards
from pmkt.analysis.runner import RUNS_DIR, RunConfig, engine_for, run_from_config
from pmkt.backtest.metrics import breakdown
from pmkt.data.loader import DataLoader
from pmkt.strategies.registry import available, get_strategy

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Backtest strategies against stored Kalshi data.",
)
console = Console()


def _setup(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def _table(title: str, columns: list[str]) -> Table:
    table = Table(title=title, header_style="bold")
    for column in columns:
        table.add_column(column)
    return table


@app.command()
def run(
    config: Path = typer.Argument(..., help="Path to a run config YAML."),
    out_dir: Path = typer.Option(RUNS_DIR, "--out-dir", help="Where to write the run."),
    tag: str | None = typer.Option(None, "--tag", help="Suffix for the run directory."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Execute a config and write a run directory."""
    _setup(verbose)
    run_dir = run_from_config(config, out_dir=out_dir, tag=tag)
    summary = json.loads((run_dir / "summary.json").read_text())
    metrics = summary.get("metrics", {})

    table = _table(f"Run {run_dir.name}", ["metric", "value"])
    for key in (
        "trades", "markets", "net_pnl", "gross_pnl", "fees", "spread_cost",
        "return_on_capital", "hit_rate", "expectancy_per_contract",
        "sharpe_daily", "max_drawdown",
    ):
        value = metrics.get(key)
        if value is None:
            continue
        rendered = f"{value:,.4f}" if isinstance(value, float) else str(value)
        table.add_row(key, rendered)
    console.print(table)

    guard_path = run_dir / "lookahead_guard.json"
    if guard_path.exists():
        guard = json.loads(guard_path.read_text())["summary"]
        colour = {"pass": "green", "fail": "bold red", "inconclusive": "yellow"}[
            guard["verdict"]
        ]
        console.print(
            f"Lookahead guard: [{colour}]{guard['verdict']}[/] "
            f"({guard['trades_compared']} bar-decisions compared across "
            f"{guard['checks_run']} checks)"
        )
    console.print(f"\nWrote [bold]{run_dir}[/] — see report.md")


@app.command()
def strategies() -> None:
    """List registered strategies and their parameters."""
    table = _table("Strategies", ["name", "price basis", "parameters"])
    for name in available():
        cls = get_strategy(name)
        fields = cls.params_class()
        params = ", ".join(f"{k}={v}" for k, v in sorted(fields.to_dict().items()))
        table.add_row(name, cls.price_basis.value, params or "-")
    console.print(table)


@app.command()
def guard(
    config: Path = typer.Argument(..., help="Run config to check."),
    markets: int = typer.Option(20, "--markets", help="How many markets to check."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Run only the lookahead guard, for use while developing a strategy.

    Exits non-zero on failure so it can gate a commit.
    """
    _setup(verbose)
    cfg = RunConfig.load(config)
    loader = DataLoader(cfg.data_dir)
    tickers = cfg.resolve_tickers(loader)[:markets]
    basis = get_strategy(cfg.strategy).price_basis

    loaded = []
    for ticker in tickers:
        market = loader.get_market(ticker, interval=cfg.interval, price_basis=basis)
        if market.bars.height >= 2:
            loaded.append(market)

    results = run_guards(lambda: engine_for(cfg), loaded)
    summary = summarise_guards(results)

    table = _table(f"Lookahead guard: {cfg.strategy}", ["field", "value"])
    for key in ("verdict", "checks_run", "checks_skipped", "trades_compared"):
        table.add_row(key, str(summary[key]))
    console.print(table)

    for failure in summary["failures"]:
        console.print(
            f"[red]FAIL[/] {failure['ticker']} {failure['check']} "
            f"@bar {failure['split_bar']}: {failure['mismatches']} mismatched decisions"
        )
    if summary["verdict"] == "fail":
        console.print("[bold red]Strategy reads data it should not see.[/]")
        raise typer.Exit(1)
    if summary["verdict"] == "inconclusive":
        console.print(
            "[yellow]Inconclusive[/]: no pre-split decisions to compare. The strategy may "
            "not trade on these markets, or they may be too short."
        )


@app.command(name="list")
def list_runs(
    out_dir: Path = typer.Option(RUNS_DIR, "--out-dir"),
    limit: int = typer.Option(20, "--limit"),
) -> None:
    """List run directories newest first."""
    if not out_dir.exists():
        console.print(f"No runs in {out_dir}")
        return
    runs = sorted((p for p in out_dir.iterdir() if p.is_dir()), reverse=True)[:limit]
    table = _table("Runs", ["run", "strategy", "trades", "net PnL", "guard"])
    for path in runs:
        summary = _read_json(path / "summary.json")
        config = _read_json(path / "config.json")
        guard_summary = _read_json(path / "lookahead_guard.json").get("summary", {})
        metrics = summary.get("metrics", {})
        table.add_row(
            path.name,
            str(config.get("config", {}).get("strategy", "?")),
            str(metrics.get("trades", "-")),
            f"{metrics.get('net_pnl', 0):,.2f}",
            str(guard_summary.get("verdict", "-")),
        )
    console.print(table)


@app.command()
def show(
    run_dir: Path = typer.Argument(..., help="A run directory."),
    by: str | None = typer.Option(None, "--by", help="Breakdown dimension to print."),
) -> None:
    """Print a run's report, or one of its breakdowns."""
    if by:
        path = run_dir / "trades.parquet"
        if not path.exists():
            console.print("[yellow]This run has no trades.[/]")
            return
        frame = breakdown(pl.read_parquet(path), by=by)
        table = _table(f"Net PnL by {by}", list(frame.columns))
        for row in frame.iter_rows():
            table.add_row(*[f"{v:,.4f}" if isinstance(v, float) else str(v) for v in row])
        console.print(table)
        return

    report = run_dir / "report.md"
    if report.exists():
        console.print(report.read_text())
    else:
        console.print(f"[yellow]No report.md in {run_dir}[/]")


@app.command()
def compare(
    run_dirs: list[Path] = typer.Argument(..., help="Two or more run directories."),
) -> None:
    """Compare headline metrics across runs."""
    keys = ("trades", "markets", "net_pnl", "return_on_capital", "hit_rate",
            "expectancy_per_contract", "sharpe_daily", "max_drawdown")
    table = _table("Run comparison", ["metric", *[p.name for p in run_dirs]])
    loaded = [_read_json(p / "summary.json").get("metrics", {}) for p in run_dirs]
    for key in keys:
        values = []
        for metrics in loaded:
            value = metrics.get(key)
            values.append(f"{value:,.4f}" if isinstance(value, float) else str(value or "-"))
        table.add_row(key, *values)
    console.print(table)


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return {}


if __name__ == "__main__":
    app()
