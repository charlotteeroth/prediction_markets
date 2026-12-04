"""``kalshi-pull`` — ingestion CLI.

Every subcommand fetches ``/historical/cutoff`` first and records it in ``ingest_log``, so
tier routing reflects the cutoff in force for that run and is auditable afterwards.
"""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import typer
from rich.console import Console
from rich.table import Table

from pmkt.ingest.log import IngestLog
from pmkt.ingest.metadata import MetadataIngestor
from pmkt.ingest.storage import DuckDBCatalog, ParquetStore
from pmkt.ingest.universe import UniverseSpec, list_universes
from pmkt.kalshi.client import KalshiClient
from pmkt.kalshi.config import VALID_INTERVALS, KalshiConfig
from pmkt.kalshi.cutoff import Tier
from pmkt.kalshi.parse import parse_ts

app = typer.Typer(
    add_completion=False,
    no_args_is_help=True,
    help="Pull Kalshi market data into Parquet/DuckDB.",
)
console = Console()


def _setup(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    # httpx logs every request at INFO, which drowns our own output.
    logging.getLogger("httpx").setLevel(logging.WARNING)


def _split(value: str | None) -> list[str]:
    return [v.strip() for v in value.split(",") if v.strip()] if value else []


def _client(rps: float) -> KalshiClient:
    return KalshiClient(KalshiConfig.from_env(rate_limit_rps=rps))


@app.callback()
def main() -> None:
    """Kalshi data pipeline."""


@app.command()
def cutoff(
    data_dir: Path = typer.Option(Path("data"), help="Root data directory."),
    rps: float = typer.Option(3.0, help="Requests per second (shared unauthenticated IP budget)."),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Show the current historical cutoff timestamps.

    These move forward over time, so routing must be recomputed per run.
    """
    _setup(verbose)
    with _client(rps) as client:
        cut = client.get_cutoff()
    table = Table(title="GET /historical/cutoff", header_style="bold")
    table.add_column("field")
    table.add_column("value")
    table.add_column("governs")
    table.add_row("market_settled_ts", cut.market_settled_ts.isoformat(), "markets + candlesticks")
    table.add_row("trades_created_ts", cut.trades_created_ts.isoformat(), "trades")
    table.add_row("orders_updated_ts", cut.orders_updated_ts.isoformat(), "orders (unused)")
    if cut.market_positions_last_updated_ts:
        table.add_row(
            "market_positions_last_updated_ts",
            cut.market_positions_last_updated_ts.isoformat(),
            "positions (unused)",
        )
    console.print(table)
    console.print(
        "[dim]Candlesticks route by the MARKET's settlement time, not the candle's own "
        "timestamp. Trades route per-trade.[/dim]"
    )
    _ = data_dir


@app.command()
def series(
    categories: str = typer.Option(
        None, help="Comma-separated categories, e.g. 'Crypto,Economics'."
    ),
    data_dir: Path = typer.Option(Path("data")),
    rps: float = typer.Option(3.0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull series metadata (never partitioned by the cutoff)."""
    _setup(verbose)
    store = ParquetStore(data_dir)
    with _client(rps) as client:
        cut = client.get_cutoff()
        with IngestLog(store, cutoff=cut) as ilog:
            ing = MetadataIngestor(client, store, ilog)
            written = ing.pull_series(categories=_split(categories) or None)
            console.print(f"[green]series:[/green] {written} new rows (run {ilog.run_id})")
    DuckDBCatalog(store).rebuild_views()


@app.command()
def events(
    series_tickers: str = typer.Option(None, "--series", help="Comma-separated series tickers."),
    status: str = typer.Option(None, help="unopened|open|closed|settled"),
    max_pages: int = typer.Option(None, help="Cap pages (200 events each) per series."),
    data_dir: Path = typer.Option(Path("data")),
    rps: float = typer.Option(3.0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull event metadata. Events are the authoritative market→series link."""
    _setup(verbose)
    store = ParquetStore(data_dir)
    with _client(rps) as client:
        cut = client.get_cutoff()
        with IngestLog(store, cutoff=cut) as ilog:
            ing = MetadataIngestor(client, store, ilog)
            written = ing.pull_events(
                series_tickers=_split(series_tickers) or None,
                status=status,
                max_pages=max_pages,
            )
            console.print(f"[green]events:[/green] {written} new rows (run {ilog.run_id})")
    DuckDBCatalog(store).rebuild_views()


@app.command()
def markets(
    series_tickers: str = typer.Option(None, "--series", help="Comma-separated series tickers."),
    status: str = typer.Option(
        None, help="Live tier only: unopened|open|paused|closed|settled."
    ),
    tier: str = typer.Option("both", help="live|historical|both."),
    include_combos: bool = typer.Option(False, help="Include multivariate/combo markets."),
    with_events: bool = typer.Option(
        True, help="Also pull the events needed to resolve series tickers."
    ),
    max_pages: int = typer.Option(None, help="Cap pages per request (for smoke tests)."),
    data_dir: Path = typer.Option(Path("data")),
    rps: float = typer.Option(3.0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull market metadata from one or both tiers.

    Both tiers by default: neither is complete on its own, and dedupe on ticker makes the
    overlap harmless. ``--status settled`` filters correctly but stores ``finalized``.
    """
    _setup(verbose)
    tiers = {
        "live": (Tier.LIVE,),
        "historical": (Tier.HISTORICAL,),
        "both": (Tier.LIVE, Tier.HISTORICAL),
    }.get(tier)
    if tiers is None:
        raise typer.BadParameter(f"tier must be live|historical|both, got {tier!r}")

    store = ParquetStore(data_dir)
    series_list = _split(series_tickers) or None
    with _client(rps) as client:
        cut = client.get_cutoff()
        with IngestLog(store, cutoff=cut) as ilog:
            ing = MetadataIngestor(client, store, ilog)
            if with_events:
                ing.pull_events(series_tickers=series_list, max_pages=max_pages)
            written = ing.pull_markets(
                series_tickers=series_list,
                status=status,
                tiers=tiers,
                mve_filter=None if include_combos else "exclude",
                max_pages=max_pages,
            )
            console.print(f"[green]markets:[/green] {written} new rows (run {ilog.run_id})")
            console.print(ilog.summary())
    DuckDBCatalog(store).rebuild_views()


@app.command()
def universe(
    name: str = typer.Argument(None, help="Universe name (file stem under universes/)."),
    show: bool = typer.Option(False, "--show", help="Print the resolved universe summary."),
    save: bool = typer.Option(False, "--save", help="Write resolved tickers back to the YAML."),
    data_dir: Path = typer.Option(Path("data")),
    universe_dir: Path = typer.Option(Path("universes")),
) -> None:
    """List or resolve named market universes."""
    _setup(False)
    if not name:
        names = list_universes(universe_dir)
        console.print(f"universes in {universe_dir}: {', '.join(names) or '(none)'}")
        return

    store = ParquetStore(data_dir)
    spec = UniverseSpec.load_named(name, directory=universe_dir)
    df = spec.resolve(store)

    table = Table(title=f"universe: {spec.name}", header_style="bold")
    for col in ("ticker", "series_ticker", "status", "volume", "open_interest", "close_time"):
        table.add_column(col)
    for row in df.head(20).iter_rows(named=True):
        table.add_row(
            row["ticker"],
            row["series_ticker"] or "-",
            row["status"] or "-",
            f"{row['volume']:,.0f}" if row["volume"] is not None else "-",
            f"{row['open_interest']:,.0f}" if row["open_interest"] is not None else "-",
            row["close_time"].isoformat() if row["close_time"] else "-",
        )
    console.print(table)
    console.print(f"{df.height} markets matched ({spec.description or 'no description'})")
    if show:
        console.print(spec.summary(store))
    if save:
        path = spec.save(directory=universe_dir)
        console.print(f"[green]saved[/green] {path} with {len(spec.tickers)} resolved tickers")


@app.command()
def status(
    data_dir: Path = typer.Option(Path("data")),
) -> None:
    """Show what is currently in the warehouse."""
    _setup(False)
    store = ParquetStore(data_dir)
    counts = store.row_counts()
    if not counts:
        console.print(f"[yellow]no data in {store.raw_dir}[/yellow]")
        return
    table = Table(title=f"warehouse: {store.raw_dir}", header_style="bold")
    table.add_column("table")
    table.add_column("rows", justify="right")
    table.add_column("files", justify="right")
    for name, rows in counts.items():
        table.add_row(name, f"{rows:,}", str(len(store.partition_paths(name))))
    console.print(table)
    views = DuckDBCatalog(store).rebuild_views()
    console.print(f"DuckDB views rebuilt: {', '.join(views)}")


# Placeholders wired up in stage 3 / stage 4.
@app.command()
def candles(
    tickers: str = typer.Option(None, help="Comma-separated market tickers."),
    universe_name: str = typer.Option(None, "--universe", help="Pull candles for a universe."),
    interval: int = typer.Option(1, help="Candle interval in minutes: 1, 60 or 1440."),
    start: str = typer.Option(None, help="ISO-8601 start (default: 3 days ago)."),
    end: str = typer.Option(None, help="ISO-8601 end (default: now)."),
    no_batch: bool = typer.Option(False, help="Disable the batch endpoint."),
    resume: bool = typer.Option(True, help="Skip windows already recorded as complete."),
    data_dir: Path = typer.Option(Path("data")),
    universe_dir: Path = typer.Option(Path("universes")),
    rps: float = typer.Option(3.0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull candlesticks, routing per market by settlement time."""
    _setup(verbose)
    if interval not in VALID_INTERVALS:
        raise typer.BadParameter(f"interval must be one of {VALID_INTERVALS}, got {interval}")

    from pmkt.ingest.candles import CandleIngestor  # local import keeps CLI startup fast

    store = ParquetStore(data_dir)
    ticker_list = _split(tickers)
    if universe_name:
        spec = UniverseSpec.load_named(universe_name, directory=universe_dir)
        ticker_list.extend(spec.resolve(store)["ticker"].to_list())
    if not ticker_list:
        raise typer.BadParameter("pass --tickers or --universe")

    end_dt = parse_ts(end) if end else datetime.now(UTC)
    start_dt = parse_ts(start) if start else end_dt - timedelta(days=3)

    with _client(rps) as client:
        cut = client.get_cutoff()
        with IngestLog(store, cutoff=cut) as ilog:
            ing = CandleIngestor(client, store, ilog, cutoff=cut)
            written = ing.pull(
                sorted(set(ticker_list)),
                interval_minutes=interval,
                start=start_dt,
                end=end_dt,
                use_batch=not no_batch,
                resume=resume,
            )
            console.print(
                f"[green]candles_{_suffix(interval)}:[/green] {written} new rows "
                f"(run {ilog.run_id}); client stats {client.stats}"
            )
            console.print(ilog.summary())
    DuckDBCatalog(store).rebuild_views()


@app.command()
def trades(
    tickers: str = typer.Option(None, help="Comma-separated market tickers."),
    universe_name: str = typer.Option(None, "--universe"),
    start: str = typer.Option(None, help="ISO-8601 start (default: 3 days ago)."),
    end: str = typer.Option(None, help="ISO-8601 end (default: now)."),
    resume: bool = typer.Option(True),
    data_dir: Path = typer.Option(Path("data")),
    universe_dir: Path = typer.Option(Path("universes")),
    rps: float = typer.Option(3.0),
    verbose: bool = typer.Option(False, "--verbose", "-v"),
) -> None:
    """Pull trades, splitting the window across tiers at ``trades_created_ts``."""
    _setup(verbose)
    from pmkt.ingest.trades import TradeIngestor

    store = ParquetStore(data_dir)
    ticker_list = _split(tickers)
    if universe_name:
        spec = UniverseSpec.load_named(universe_name, directory=universe_dir)
        ticker_list.extend(spec.resolve(store)["ticker"].to_list())
    if not ticker_list:
        raise typer.BadParameter("pass --tickers or --universe")

    end_dt = parse_ts(end) if end else datetime.now(UTC)
    start_dt = parse_ts(start) if start else end_dt - timedelta(days=3)

    with _client(rps) as client:
        cut = client.get_cutoff()
        with IngestLog(store, cutoff=cut) as ilog:
            ing = TradeIngestor(client, store, ilog, cutoff=cut)
            written = ing.pull(sorted(set(ticker_list)), start=start_dt, end=end_dt, resume=resume)
            console.print(
                f"[green]trades:[/green] {written} new rows (run {ilog.run_id}); "
                f"client stats {client.stats}"
            )
            console.print(ilog.summary())
    DuckDBCatalog(store).rebuild_views()


@app.command()
def validate(
    table: str = typer.Option("candles_1m", help="candles_1m | candles_1h | candles_1d."),
    volume_sample: int = typer.Option(5, help="Markets to sample for volume reconciliation."),
    show_rows: int = typer.Option(10, help="Rows of detail to print per failing check."),
    coverage_rows: int = typer.Option(25, help="Rows of the coverage table to print."),
    data_dir: Path = typer.Option(Path("data")),
) -> None:
    """Run data-quality checks and print the per-market coverage report."""
    _setup(False)
    from pmkt.ingest.validate import Validator

    store = ParquetStore(data_dir)
    report = Validator(store, table=table).run(volume_sample=volume_sample)

    console.print(f"\n[bold]Data quality — {table}[/bold]")
    for check in report.checks:
        colour = "green" if check.passed else ("yellow" if check.severity == "warn" else "red")
        console.print(f"  [{colour}]{check}[/{colour}]")
        if check.rows is not None and (not check.passed or check.severity == "warn"):
            with pl.Config(tbl_rows=show_rows, tbl_width_chars=160, tbl_cols=12):
                console.print(check.rows.head(show_rows))

    cov = report.coverage
    if cov is not None and not cov.is_empty():
        console.print(f"\n[bold]Coverage — {cov.height} market(s)[/bold]")
        display = cov.select(
            "ticker", "series_ticker", "status", "tiers", "candles", "life_intervals",
            "pct_of_life_covered", "pct_quoted", "pct_traded", "candle_volume",
            "result", "settlement_value", "first_candle", "last_candle",
        )
        with pl.Config(tbl_rows=coverage_rows, tbl_width_chars=250, tbl_cols=20):
            console.print(display.head(coverage_rows))
        console.print(
            f"totals: {int(cov['candles'].sum()):,} candles, "
            f"median quoted {cov['pct_quoted'].median():.1f}%, "
            f"median traded {cov['pct_traded'].median():.1f}%, "
            f"median life covered {cov['pct_of_life_covered'].median():.1f}%"
        )

    if report.failed:
        console.print(f"\n[red]{len(report.failed)} check(s) FAILED[/red]")
        raise typer.Exit(1)
    console.print(
        f"\n[green]all hard checks passed[/green]"
        f" ({len(report.warnings)} informational warning(s))"
    )


def _suffix(interval: int) -> str:
    return {1: "1m", 60: "1h", 1440: "1d"}[interval]


if __name__ == "__main__":
    app()
