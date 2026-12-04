"""Portfolio backtest: many markets sharing one capital pool.

Kalshi markets are mostly short-dated and overlapping, so a portfolio run is not just a
sum of per-market runs: capital is finite, and two simultaneous entries compete for it.

This runs in two modes:

* ``independent`` — each market gets the full capital, results are summed. Useful for
  measuring a signal's raw quality without capital crowding it out. The default.
* ``shared`` — markets are processed in time order and a shared cash pool gates entries,
  with ``max_concurrent_markets`` capping how many positions can be open at once. Closer
  to what you could actually run.

Shared mode is approximate by construction: it steps market-by-market in order of first
bar rather than interleaving bars across markets, so two markets opening in the same minute
are sequenced rather than truly simultaneous. Interleaving properly would need a global bar
clock, which is noted in docs/assumptions.md as a known simplification.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import polars as pl

from pmkt.backtest.engine import BacktestEngine, EngineConfig, MarketResult, TradeRecord
from pmkt.backtest.metrics import (
    Metrics,
    compute_metrics,
    concentration,
    cost_attribution,
    daily_pnl,
    trades_to_frame,
)
from pmkt.data.loader import DataLoader, MarketData

log = logging.getLogger(__name__)


@dataclass
class PortfolioResult:
    """Aggregate output of a portfolio run."""

    trades: pl.DataFrame = field(default_factory=pl.DataFrame)
    metrics: Metrics | None = None
    per_market: list[MarketResult] = field(default_factory=list)
    equity_curve: pl.DataFrame = field(default_factory=pl.DataFrame)
    blocked: dict[str, int] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    mode: str = "independent"

    def summary(self, *, top_n: int = 5) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "metrics": self.metrics.to_dict() if self.metrics else {},
            "cost_attribution": cost_attribution(self.trades),
            "concentration": concentration(self.trades, top_n=top_n),
            "blocked": self.blocked,
            "markets_with_errors": len(self.errors),
        }


class PortfolioBacktest:
    """Runs one strategy across many markets."""

    def __init__(
        self,
        engine: BacktestEngine,
        loader: DataLoader,
        *,
        mode: str = "independent",
    ):
        if mode not in ("independent", "shared"):
            raise ValueError(f"mode must be 'independent' or 'shared', got {mode!r}")
        self.engine = engine
        self.loader = loader
        self.mode = mode

    def run(
        self,
        tickers: list[str],
        *,
        interval: int = 1,
        start: Any = None,
        end: Any = None,
        **loader_kwargs: Any,
    ) -> PortfolioResult:
        """Backtest ``tickers``, loading each market with the strategy's declared basis."""
        basis = self.engine.strategy.price_basis
        markets: list[MarketData] = []
        errors: dict[str, str] = {}

        for ticker in tickers:
            md = self.loader.get_market(
                ticker,
                interval=interval,
                start=start,
                end=end,
                price_basis=basis,
                **loader_kwargs,
            )
            if md.bars.height < 2:
                errors[ticker] = "fewer than 2 bars in the requested window"
                continue
            markets.append(md)

        # Time order matters in shared mode and is harmless in independent mode.
        markets.sort(key=lambda m: m.bars["end_period_ts"].min())

        results: list[MarketResult] = []
        all_trades: list[TradeRecord] = []
        blocked: dict[str, int] = {}
        cfg: EngineConfig = self.engine.config
        cash = cfg.initial_capital
        open_markets = 0

        for md in markets:
            if self.mode == "shared":
                if open_markets >= cfg.max_concurrent_markets:
                    blocked["max_concurrent_markets"] = (
                        blocked.get("max_concurrent_markets", 0) + 1
                    )
                    continue
                if cash <= 0:
                    blocked["out_of_capital"] = blocked.get("out_of_capital", 0) + 1
                    continue
                result = self.engine.run_market(md, capital=cash)
                # Roll realised PnL forward into the shared pool.
                cash += result.net_pnl
                open_markets += 1 if result.trades else 0
            else:
                result = self.engine.run_market(md)

            results.append(result)
            all_trades.extend(result.trades)
            for key, count in result.blocked.items():
                blocked[key] = blocked.get(key, 0) + count
            if result.error:
                errors[md.ticker] = result.error

        trades_df = trades_to_frame(all_trades)
        equity = self._equity_curve(trades_df, cfg.initial_capital)
        metrics = compute_metrics(
            trades_df, initial_capital=cfg.initial_capital, equity=self._stack_equity(results)
        )
        return PortfolioResult(
            trades=trades_df,
            metrics=metrics,
            per_market=results,
            equity_curve=equity,
            blocked=blocked,
            errors=errors,
            mode=self.mode,
        )

    @staticmethod
    def _equity_curve(trades: pl.DataFrame, initial_capital: float) -> pl.DataFrame:
        """Cumulative realised equity by trade exit time, plus running drawdown."""
        if trades.is_empty() or "exit_ts" not in trades.columns:
            return pl.DataFrame()
        ordered = trades.drop_nulls("exit_ts").sort("exit_ts")
        if ordered.is_empty():
            return pl.DataFrame()
        return (
            # Named `ts`, matching the per-market equity frames the engine produces, so
            # any consumer -- plot, dashboard, notebook -- reads one time column name.
            ordered.select(pl.col("exit_ts").alias("ts"), "ticker", "net_pnl")
            .with_columns(
                (pl.col("net_pnl").cum_sum() + initial_capital).alias("equity"),
            )
            .with_columns(pl.col("equity").cum_max().alias("peak"))
            .with_columns(
                (pl.col("equity") - pl.col("peak")).alias("drawdown"),
                (pl.col("equity") / pl.col("peak") - 1.0).alias("drawdown_pct"),
            )
        )

    @staticmethod
    def _stack_equity(results: list[MarketResult]) -> pl.DataFrame | None:
        frames = [r.equity for r in results if r.equity is not None and not r.equity.is_empty()]
        if not frames:
            return None
        return pl.concat(frames, how="vertical_relaxed")


def daily_curve(result: PortfolioResult) -> pl.DataFrame:
    """Daily net PnL for the run."""
    return daily_pnl(result.trades)
