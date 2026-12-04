"""Market universe selection.

A *universe* is a named, reproducible set of market tickers: the filters, plus the
resolved ticker list. Saving the filters (not just the tickers) means a universe can be
re-resolved as new markets settle; saving the resolved tickers means a backtest can be
reproduced exactly.

Filters: series, category, status, minimum volume, minimum open interest, and a date range
over close time. Note the date range is applied **client-side** against stored market
metadata, because ``/historical/markets`` has no time filters at all.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import polars as pl
import yaml

from pmkt.ingest.schemas import STATUS_FILTER_TO_STATUSES
from pmkt.ingest.storage import ParquetStore
from pmkt.kalshi.parse import parse_ts

log = logging.getLogger(__name__)

DEFAULT_UNIVERSE_DIR = Path("universes")


@dataclass
class UniverseSpec:
    """Declarative universe definition, round-trippable to YAML."""

    name: str
    description: str = ""
    series: list[str] = field(default_factory=list)
    categories: list[str] = field(default_factory=list)
    #: Either filter vocabulary (``settled``) or response vocabulary (``finalized``).
    statuses: list[str] = field(default_factory=list)
    min_volume: float | None = None
    min_open_interest: float | None = None
    #: Inclusive bounds on ``close_time`` (ISO-8601 strings in YAML).
    close_after: str | None = None
    close_before: str | None = None
    #: Exclude multivariate/combo markets. Almost always what you want.
    exclude_combos: bool = True
    #: Exclude scalar/floor-settled markets, whose partial payouts distort hit rates.
    exclude_scalar: bool = True
    #: Cap the result, keeping the highest-volume markets.
    max_markets: int | None = None
    #: Resolved tickers, written back by `resolve` for reproducibility.
    tickers: list[str] = field(default_factory=list)
    resolved_at: str | None = None

    # -- persistence -------------------------------------------------------------

    @classmethod
    def load(cls, path: Path | str) -> UniverseSpec:
        data = yaml.safe_load(Path(path).read_text()) or {}
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"{path}: unknown universe keys {sorted(unknown)}")
        return cls(**data)

    @classmethod
    def load_named(cls, name: str, *, directory: Path | str = DEFAULT_UNIVERSE_DIR) -> UniverseSpec:
        path = Path(directory) / f"{name}.yaml"
        if not path.exists():
            available = sorted(p.stem for p in Path(directory).glob("*.yaml"))
            raise FileNotFoundError(f"no universe {name!r} in {directory} (have: {available})")
        return cls.load(path)

    def save(self, *, directory: Path | str = DEFAULT_UNIVERSE_DIR) -> Path:
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.yaml"
        payload = {k: v for k, v in asdict(self).items() if v not in (None, [], "")}
        path.write_text(yaml.safe_dump(payload, sort_keys=False, width=100))
        return path

    # -- resolution ----------------------------------------------------------------

    def expand_statuses(self) -> list[str]:
        """Map filter-vocabulary statuses onto the response statuses actually stored.

        ``settled`` is stored as ``finalized``, so a spec written in the filter vocabulary
        would otherwise silently match nothing.
        """
        out: list[str] = []
        for status in self.statuses:
            out.extend(STATUS_FILTER_TO_STATUSES.get(status, (status,)))
        return out

    def resolve(self, store: ParquetStore, *, update: bool = True) -> pl.DataFrame:
        """Resolve the spec against the stored markets table.

        Returns the matching market rows (volume-descending). With ``update`` the resolved
        tickers are written back onto the spec so it can be saved for reproducibility.
        """
        lf = store.scan("markets")

        if self.series:
            lf = lf.filter(pl.col("series_ticker").is_in(self.series))
        if self.statuses:
            lf = lf.filter(pl.col("status").is_in(self.expand_statuses()))
        if self.min_volume is not None:
            lf = lf.filter(pl.col("volume") >= self.min_volume)
        if self.min_open_interest is not None:
            lf = lf.filter(pl.col("open_interest") >= self.min_open_interest)
        if self.close_after:
            lf = lf.filter(pl.col("close_time") >= _ts(self.close_after))
        if self.close_before:
            lf = lf.filter(pl.col("close_time") <= _ts(self.close_before))
        if self.exclude_combos:
            lf = lf.filter(pl.col("mve_collection_ticker").is_null())
        if self.exclude_scalar:
            # 'floor' bounds mean a scalar payout; 'default' and null are plain binaries.
            lf = lf.filter(
                pl.col("settlement_bounds_type").is_null()
                | (pl.col("settlement_bounds_type") != "floor")
            )

        if self.categories:
            # Category lives on series, so this needs a join.
            series = store.scan("series").select("series_ticker", "category")
            lf = lf.join(series, on="series_ticker", how="left").filter(
                pl.col("category").is_in(self.categories)
            )

        df = lf.collect().sort("volume", descending=True, nulls_last=True)
        if self.max_markets is not None:
            df = df.head(self.max_markets)

        if update:
            self.tickers = df["ticker"].to_list()
            self.resolved_at = datetime.now(tz=None).astimezone().isoformat(timespec="seconds")
        log.info("universe %s resolved to %d markets", self.name, df.height)
        return df

    def summary(self, store: ParquetStore) -> dict[str, Any]:
        """Headline stats for the resolved universe, for the CLI to print."""
        df = self.resolve(store, update=False)
        if df.is_empty():
            return {"name": self.name, "markets": 0}
        return {
            "name": self.name,
            "markets": df.height,
            "series": sorted({s for s in df["series_ticker"].to_list() if s}),
            "total_volume": float(df["volume"].sum() or 0),
            "median_volume": float(df["volume"].median() or 0),
            "first_close": df["close_time"].min(),
            "last_close": df["close_time"].max(),
            "statuses": dict(
                df.group_by("status").len().sort("len", descending=True).iter_rows()
            ),
        }


def _ts(value: str) -> datetime:
    parsed = parse_ts(value)
    if parsed is None:
        raise ValueError(f"could not parse timestamp {value!r}")
    return parsed


def list_universes(directory: Path | str = DEFAULT_UNIVERSE_DIR) -> list[str]:
    return sorted(p.stem for p in Path(directory).glob("*.yaml"))
