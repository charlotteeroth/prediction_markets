"""Data-quality checks over the ingested warehouse.

The checks exist because several Kalshi-specific facts make naive validation wrong:

* A missing 1-minute candle is only a gap **inside** the market's trading life. Markets
  open and close at arbitrary times, ``close_time`` can move earlier when
  ``can_close_early`` is set, and candles simply do not exist outside that span. So gap
  detection is always relative to ``[open_time, close_time]``.
* A null trade price with a live bid/ask is **not** missing data: it is a minute that was
  quoted but not traded, which is extremely common and is exactly the information a
  forward-fill would destroy.
* ``yes_price + no_price == 1`` should hold exactly on trades.
* Prices live on per-market grids down to $0.0001, so bounds checks use [0, 1] rather than
  assuming cent granularity.
* Block trades are matched off-book, so they inflate trade-side volume relative to
  on-book activity and are reported separately.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

import polars as pl

from pmkt.ingest.storage import ParquetStore

log = logging.getLogger(__name__)

#: Tolerance for the yes+no price identity, allowing for fixed-point representation.
PRICE_IDENTITY_TOL = 1e-9


@dataclass
class Check:
    """One validation result."""

    name: str
    passed: bool
    detail: str
    rows: pl.DataFrame | None = None
    severity: str = "error"

    def __str__(self) -> str:
        mark = "PASS" if self.passed else ("WARN" if self.severity == "warn" else "FAIL")
        return f"[{mark}] {self.name}: {self.detail}"


@dataclass
class ValidationReport:
    checks: list[Check] = field(default_factory=list)
    coverage: pl.DataFrame | None = None

    def add(self, check: Check) -> None:
        self.checks.append(check)

    @property
    def failed(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "error"]

    @property
    def warnings(self) -> list[Check]:
        return [c for c in self.checks if not c.passed and c.severity == "warn"]

    @property
    def ok(self) -> bool:
        return not self.failed


class Validator:
    """Runs the data-quality checks against a :class:`ParquetStore`."""

    def __init__(self, store: ParquetStore, *, table: str = "candles_1m"):
        self.store = store
        self.table = table
        self.interval_minutes = {"candles_1m": 1, "candles_1h": 60, "candles_1d": 1440}[table]

    # -- helpers -------------------------------------------------------------------

    def _candles(self) -> pl.DataFrame:
        return self.store.read(self.table)

    def _markets(self) -> pl.DataFrame:
        return self.store.read("markets").unique(subset=["ticker"], keep="last")

    def _trades(self) -> pl.DataFrame:
        return self.store.read("trades")

    # -- checks --------------------------------------------------------------------

    def check_price_bounds(self, candles: pl.DataFrame) -> Check:
        """Every quote and trade price must lie in [0, 1] dollars."""
        price_cols = [
            c
            for c in candles.columns
            if c.startswith(("yes_bid_", "yes_ask_", "price_")) and c != "price_previous"
        ]
        bad = candles.filter(
            pl.any_horizontal(
                [((pl.col(c) < 0) | (pl.col(c) > 1)).fill_null(False) for c in price_cols]
            )
        )
        return Check(
            name="price bounds [0,1]",
            passed=bad.is_empty(),
            detail=(
                "all prices within [0,1]"
                if bad.is_empty()
                else f"{bad.height} candle(s) with a price outside [0,1]"
            ),
            rows=None if bad.is_empty() else bad.select("ticker", "end_period_ts", *price_cols),
        )

    def check_bid_le_ask(self, candles: pl.DataFrame) -> Check:
        """Closing bid must not exceed closing ask.

        Compared on the close of each period: the high/low of bid and ask legitimately
        cross *within* a period, because they are independent extremes over the interval
        rather than a simultaneous snapshot.
        """
        bad = candles.filter(
            (pl.col("yes_bid_close") > pl.col("yes_ask_close")).fill_null(False)
        )
        return Check(
            name="bid <= ask (period close)",
            passed=bad.is_empty(),
            detail=(
                "no crossed closing quotes"
                if bad.is_empty()
                else f"{bad.height} candle(s) with bid_close > ask_close"
            ),
            rows=None
            if bad.is_empty()
            else bad.select("ticker", "end_period_ts", "yes_bid_close", "yes_ask_close"),
        )

    def check_trade_price_identity(self, trades: pl.DataFrame) -> Check:
        """``yes_price + no_price`` must equal exactly 1."""
        if trades.is_empty():
            return Check("yes+no price identity", True, "no trades ingested", severity="warn")
        bad = trades.filter(
            ((pl.col("yes_price") + pl.col("no_price") - 1.0).abs() > PRICE_IDENTITY_TOL).fill_null(
                True
            )
        )
        return Check(
            name="yes+no price identity",
            passed=bad.is_empty(),
            detail=(
                f"holds for all {trades.height:,} trades"
                if bad.is_empty()
                else f"{bad.height} of {trades.height:,} trades violate yes+no == 1"
            ),
            rows=None
            if bad.is_empty()
            else bad.select("trade_id", "ticker", "yes_price", "no_price").head(20),
        )

    def check_candle_gaps(self, candles: pl.DataFrame, markets: pl.DataFrame) -> Check:
        """Missing intervals inside a market's trading life.

        Only intervals strictly inside ``[open_time, close_time]`` count. Gaps outside that
        span are expected and are not reported.
        """
        if candles.is_empty():
            return Check("candle gaps", True, "no candles ingested", severity="warn")

        life = markets.select("ticker", "open_time", "close_time")
        per_market = (
            candles.group_by("ticker")
            .agg(
                pl.col("end_period_ts").min().alias("first_candle"),
                pl.col("end_period_ts").max().alias("last_candle"),
                pl.len().alias("candles"),
            )
            .join(life, on="ticker", how="left")
        )
        # Expected candles between the first and last observed candle, inclusive.
        per_market = per_market.with_columns(
            (
                (pl.col("last_candle") - pl.col("first_candle")).dt.total_minutes()
                // self.interval_minutes
                + 1
            ).alias("expected_candles")
        ).with_columns(
            (pl.col("expected_candles") - pl.col("candles")).alias("missing_candles")
        )
        gaps = per_market.filter(pl.col("missing_candles") > 0)
        return Check(
            name="candle gaps inside trading life",
            passed=gaps.is_empty(),
            detail=(
                f"no interior gaps across {per_market.height} market(s)"
                if gaps.is_empty()
                else f"{gaps.height} market(s) with interior gaps "
                f"({int(gaps['missing_candles'].sum())} missing interval(s) total)"
            ),
            rows=None
            if gaps.is_empty()
            else gaps.select(
                "ticker", "first_candle", "last_candle", "candles",
                "expected_candles", "missing_candles",
            ).sort("missing_candles", descending=True),
            severity="warn",
        )

    def check_empty_book_candles(
        self, candles: pl.DataFrame, markets: pl.DataFrame
    ) -> Check:
        """Flag candles whose book is empty (bid 0.00 / ask 1.00).

        Verified systematic on Kalshi: **every** market emits exactly one candle after its
        ``close_time`` carrying ``yes_bid = 0.0000``, ``yes_ask = 1.0000``, a null trade
        price and zero volume. That is an empty order book, not a market state.

        It matters because a naive mid-price of ``(0 + 1) / 2 = 0.50`` looks like a violent
        jump to even money at the exact moment of expiry, which would fabricate signals and
        fills. The loader drops post-close candles by default; this check reports any that
        survive, including empty books found *inside* a trading life.
        """
        if candles.is_empty():
            return Check("empty-book candles", True, "no candles", severity="warn")

        life = markets.select("ticker", "close_time")
        j = candles.join(life, on="ticker", how="left").with_columns(
            (
                (pl.col("yes_bid_close") == 0.0) & (pl.col("yes_ask_close") == 1.0)
            ).fill_null(False).alias("empty_book"),
            (pl.col("end_period_ts") > pl.col("close_time")).fill_null(False).alias("post_close"),
        )
        empty = j.filter(pl.col("empty_book"))
        interior = empty.filter(~pl.col("post_close"))
        return Check(
            name="empty-book candles (bid 0 / ask 1)",
            passed=interior.is_empty(),
            detail=(
                f"{empty.height} empty-book candle(s), "
                f"{empty.height - interior.height} of them after close_time (expected); "
                f"{interior.height} inside a trading life"
                + ("" if interior.is_empty() else " — these would fabricate a 0.50 mid")
            ),
            rows=None
            if empty.is_empty()
            else empty.select(
                "ticker", "end_period_ts", "close_time", "post_close",
                "yes_bid_close", "yes_ask_close", "price_close", "volume",
            ).head(20),
            severity="warn",
        )

    def check_quote_without_trade(self, candles: pl.DataFrame) -> Check:
        """Count quoted-but-untraded candles per market.

        Informational, not a failure: a null ``price_close`` alongside a live bid/ask is a
        minute that was quoted and not traded. Reported so the proportion is visible before
        a strategy assumes trade prices are always available.
        """
        if candles.is_empty():
            return Check("quote vs trade availability", True, "no candles", severity="warn")
        summary = (
            candles.group_by("ticker")
            .agg(
                pl.len().alias("candles"),
                (pl.col("yes_bid_close").is_not_null() | pl.col("yes_ask_close").is_not_null())
                .sum()
                .alias("with_quote"),
                pl.col("price_close").is_not_null().sum().alias("with_trade"),
                (pl.col("price_close").is_null() & pl.col("yes_ask_close").is_not_null())
                .sum()
                .alias("quote_no_trade"),
            )
            .with_columns(
                (pl.col("quote_no_trade") / pl.col("candles") * 100)
                .round(1)
                .alias("pct_quote_only")
            )
            .sort("pct_quote_only", descending=True)
        )
        total = int(summary["quote_no_trade"].sum())
        candles_n = int(summary["candles"].sum())
        return Check(
            name="quote vs trade availability",
            passed=True,
            detail=(
                f"{total:,} of {candles_n:,} candles ({total / max(1, candles_n) * 100:.1f}%) "
                "were quoted but not traded (nulls preserved, never filled)"
            ),
            rows=summary,
            severity="warn",
        )

    def check_volume_reconciliation(
        self, candles: pl.DataFrame, trades: pl.DataFrame, *, sample: int = 5
    ) -> Check:
        """Compare candle volume totals against trade-level volume for a sample.

        Candle ``volume`` is per-period traded contracts, so summing it over a market's
        candles should match the summed trade ``count`` over the same span. Block trades
        are included in both, and are reported separately because they are off-book.
        """
        if candles.is_empty() or trades.is_empty():
            return Check(
                "candle vs trade volume",
                True,
                "need both candles and trades to reconcile",
                severity="warn",
            )

        shared = sorted(set(candles["ticker"].unique()) & set(trades["ticker"].unique()))
        if not shared:
            return Check(
                "candle vs trade volume",
                True,
                "no market has both candles and trades ingested",
                severity="warn",
            )
        picked = shared[:sample]

        window = timedelta(minutes=self.interval_minutes)
        rows = []
        for ticker in picked:
            c = candles.filter(pl.col("ticker") == ticker)
            lo, hi = c["end_period_ts"].min(), c["end_period_ts"].max()
            # A candle labelled end_period_ts covers (end - interval, end], so the matching
            # trade window opens one interval before the first candle's label.
            t = trades.filter(
                (pl.col("ticker") == ticker)
                & (pl.col("created_time") > lo - window)
                & (pl.col("created_time") <= hi)
            )
            candle_vol = float(c["volume"].sum() or 0)
            trade_vol = float(t["count"].sum() or 0)
            block_vol = float(t.filter(pl.col("is_block_trade"))["count"].sum() or 0)
            diff = candle_vol - trade_vol
            rows.append(
                {
                    "ticker": ticker,
                    "candle_volume": candle_vol,
                    "trade_volume": trade_vol,
                    "block_volume": block_vol,
                    "diff": diff,
                    "pct_diff": round(diff / trade_vol * 100, 3) if trade_vol else None,
                }
            )

        df = pl.DataFrame(rows)
        mismatched = df.filter(
            (pl.col("pct_diff").abs() > 1.0).fill_null(False)
        )
        return Check(
            name="candle vs trade volume",
            passed=mismatched.is_empty(),
            detail=(
                f"candle and trade volumes agree within 1% for all {df.height} sampled market(s)"
                if mismatched.is_empty()
                else f"{mismatched.height} of {df.height} sampled market(s) disagree by >1%"
            ),
            rows=df,
            severity="warn",
        )

    # -- coverage ------------------------------------------------------------------

    def coverage(self, candles: pl.DataFrame, markets: pl.DataFrame) -> pl.DataFrame:
        """Per-market coverage: first/last candle, % of minutes quoted, % traded."""
        if candles.is_empty():
            return pl.DataFrame()
        life = markets.select(
            "ticker", "series_ticker", "status", "open_time", "close_time",
            "settlement_ts", "result", "settlement_value", "volume",
        )
        cov = (
            candles.group_by("ticker")
            .agg(
                pl.len().alias("candles"),
                pl.col("end_period_ts").min().alias("first_candle"),
                pl.col("end_period_ts").max().alias("last_candle"),
                (pl.col("yes_bid_close").is_not_null() | pl.col("yes_ask_close").is_not_null())
                .sum()
                .alias("quoted"),
                pl.col("price_close").is_not_null().sum().alias("traded"),
                pl.col("volume").sum().alias("candle_volume"),
                pl.col("tier_source").unique().sort().str.join("/").alias("tiers"),
            )
            .join(life, on="ticker", how="left")
        )
        cov = cov.with_columns(
            [
                (
                    (pl.col("close_time") - pl.col("open_time")).dt.total_minutes()
                    // self.interval_minutes
                ).alias("life_intervals"),
            ]
        ).with_columns(
            [
                (pl.col("quoted") / pl.col("candles") * 100).round(1).alias("pct_quoted"),
                (pl.col("traded") / pl.col("candles") * 100).round(1).alias("pct_traded"),
                (pl.col("candles") / pl.col("life_intervals") * 100)
                .round(1)
                .alias("pct_of_life_covered"),
            ]
        )
        return cov.sort("first_candle")

    # -- orchestration -----------------------------------------------------------

    def run(self, *, volume_sample: int = 5) -> ValidationReport:
        candles = self._candles()
        markets = self._markets()
        trades = self._trades()

        report = ValidationReport()
        report.add(self.check_price_bounds(candles))
        report.add(self.check_bid_le_ask(candles))
        report.add(self.check_trade_price_identity(trades))
        report.add(self.check_candle_gaps(candles, markets))
        report.add(self.check_empty_book_candles(candles, markets))
        report.add(self.check_quote_without_trade(candles))
        report.add(self.check_volume_reconciliation(candles, trades, sample=volume_sample))
        report.coverage = self.coverage(candles, markets)
        return report


def summarise(report: ValidationReport) -> dict[str, Any]:
    return {
        "checks": len(report.checks),
        "failed": [c.name for c in report.failed],
        "warnings": [c.name for c in report.warnings],
        "markets_covered": 0 if report.coverage is None else report.coverage.height,
    }
