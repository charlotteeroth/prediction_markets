"""Parquet raw layer and DuckDB query layer.

Layout::

    data/raw/<table>/date=YYYY-MM-DD/part.parquet      # partitioned tables
    data/raw/<table>/part.parquet                      # unpartitioned (series, events, markets)

The partition date is the UTC date of the **record's own timestamp** (candle
``end_period_ts``, trade ``created_time``), never the pull time. That is what makes
re-running a window idempotent: the same rows land in the same file and are merged on
their natural key instead of appended as duplicates.

"Append-only with the original API fields preserved" is honoured two ways: every row
carries ``raw_json`` with the verbatim API object, and writes only ever add or replace
rows keyed by natural key — a write never drops a row it did not see.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from pathlib import Path

import duckdb
import polars as pl

from pmkt.ingest.schemas import (
    NATURAL_KEYS,
    PARTITION_COLUMN,
    TABLE_SCHEMAS,
)

log = logging.getLogger(__name__)

DEFAULT_DATA_DIR = Path("data")


class ParquetStore:
    """Read/write the partitioned Parquet raw layer."""

    def __init__(self, data_dir: Path | str = DEFAULT_DATA_DIR):
        self.data_dir = Path(data_dir)
        self.raw_dir = self.data_dir / "raw"

    # -- paths -------------------------------------------------------------------

    def table_dir(self, table: str) -> Path:
        return self.raw_dir / table

    def partition_paths(self, table: str) -> list[Path]:
        """Every Parquet file for ``table``, sorted."""
        return sorted(self.table_dir(table).rglob("*.parquet"))

    def glob(self, table: str) -> str:
        """Glob pattern covering the table, for DuckDB views."""
        return str(self.table_dir(table) / "**" / "*.parquet")

    def _file_for(self, table: str, date_key: str | None) -> Path:
        base = self.table_dir(table)
        if date_key is None:
            return base / "part.parquet"
        return base / f"date={date_key}" / "part.parquet"

    # -- write -------------------------------------------------------------------

    def write(self, df: pl.DataFrame, table: str) -> int:
        """Merge ``df`` into ``table``, deduplicating on the table's natural key.

        Returns the number of rows **newly added** (rows that replaced an existing row with
        the same natural key count as 0, since the row count did not grow). Re-running the
        same window therefore reports 0 new rows, which is the signal the ingest log uses
        to confirm idempotency.
        """
        if table not in TABLE_SCHEMAS:
            raise KeyError(f"unknown table {table!r}")
        if df.is_empty():
            return 0

        df = self._conform(df, table)
        part_col = PARTITION_COLUMN[table]
        added = 0

        if part_col is None:
            added += self._merge_file(df, table, None)
        else:
            dated = df.with_columns(
                pl.col(part_col).dt.strftime("%Y-%m-%d").alias("__date")
            )
            # A null timestamp has no partition; keep it rather than dropping data.
            for (date_key,), chunk in dated.group_by(["__date"], maintain_order=True):
                chunk = chunk.drop("__date")
                added += self._merge_file(chunk, table, date_key or "unknown")
        return added

    def _merge_file(self, df: pl.DataFrame, table: str, date_key: str | None) -> int:
        path = self._file_for(table, date_key)
        path.parent.mkdir(parents=True, exist_ok=True)
        keys = list(NATURAL_KEYS[table])

        if path.exists():
            existing = pl.read_parquet(path)
            existing = self._conform(existing, table)
            before = existing.height
            # New rows win on conflict: a re-pull carries fresher snapshot data.
            combined = pl.concat([existing, df], how="vertical_relaxed").unique(
                subset=keys, keep="last", maintain_order=True
            )
        else:
            before = 0
            combined = df.unique(subset=keys, keep="last", maintain_order=True)

        sort_cols = [c for c in keys if c in combined.columns]
        combined = combined.sort(sort_cols)
        combined.write_parquet(path, compression="zstd", statistics=True)
        return max(0, combined.height - before)

    @staticmethod
    def _conform(df: pl.DataFrame, table: str) -> pl.DataFrame:
        """Project onto the canonical schema, adding missing columns as typed nulls.

        Makes old files readable after a schema addition instead of failing the merge.
        """
        schema = TABLE_SCHEMAS[table]
        missing = [name for name in schema if name not in df.columns]
        if missing:
            df = df.with_columns([pl.lit(None, dtype=schema[n]).alias(n) for n in missing])
        return df.select(list(schema)).cast(schema)  # type: ignore[arg-type]

    # -- read --------------------------------------------------------------------

    def read(self, table: str) -> pl.DataFrame:
        """Read a whole table, or an empty typed frame when nothing has been written."""
        paths = self.partition_paths(table)
        if not paths:
            return pl.DataFrame(schema=TABLE_SCHEMAS[table])
        frames = [self._conform(pl.read_parquet(p), table) for p in paths]
        return pl.concat(frames, how="vertical_relaxed")

    def scan(self, table: str) -> pl.LazyFrame:
        """Lazily scan a table."""
        paths = self.partition_paths(table)
        if not paths:
            return pl.DataFrame(schema=TABLE_SCHEMAS[table]).lazy()
        return pl.scan_parquet(paths)

    def tables(self) -> list[str]:
        """Tables that have at least one Parquet file on disk."""
        return [t for t in TABLE_SCHEMAS if self.partition_paths(t)]

    def row_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for table in self.tables():
            counts[table] = int(self.scan(table).select(pl.len()).collect().item())
        return counts


class DuckDBCatalog:
    """DuckDB views over the Parquet files.

    Views, not copies: the database never goes stale relative to the raw layer, and
    ``kalshi-pull`` rebuilding them is cheap. Query with plain SQL::

        duckdb data/kalshi.duckdb
        > select count(*) from candles_1m;
    """

    def __init__(self, store: ParquetStore, db_path: Path | str | None = None):
        self.store = store
        self.db_path = Path(db_path) if db_path else store.data_dir / "kalshi.duckdb"

    def connect(self) -> duckdb.DuckDBPyConnection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        return duckdb.connect(str(self.db_path))

    def rebuild_views(self, tables: Iterable[str] | None = None) -> list[str]:
        """(Re)create one view per table that has data on disk. Returns view names."""
        created: list[str] = []
        with self.connect() as con:
            for table in tables or self.store.tables():
                paths = self.store.partition_paths(table)
                if not paths:
                    continue
                files = ", ".join(f"'{p}'" for p in paths)
                con.execute(
                    f"CREATE OR REPLACE VIEW {table} AS "
                    f"SELECT * FROM read_parquet([{files}])"
                )
                created.append(table)
            self._create_helper_views(con, created)
        return created

    @staticmethod
    def _create_helper_views(con: duckdb.DuckDBPyConnection, tables: list[str]) -> None:
        """Convenience views that encode the joins people would otherwise get wrong."""
        if "markets" in tables and "events" in tables:
            # Markets carry no series_ticker; events are the authoritative link.
            con.execute(
                """
                CREATE OR REPLACE VIEW markets_enriched AS
                SELECT m.* EXCLUDE (series_ticker, series_ticker_source),
                       COALESCE(e.series_ticker, m.series_ticker) AS series_ticker,
                       CASE WHEN e.series_ticker IS NOT NULL THEN 'event'
                            ELSE m.series_ticker_source END       AS series_ticker_source,
                       e.title                                    AS event_title,
                       e.strike_date,
                       e.mutually_exclusive,
                       e.fee_type_override,
                       e.fee_multiplier_override
                FROM markets m
                LEFT JOIN events e ON e.event_ticker = m.event_ticker
                """
            )
        if {"markets", "events", "series"} <= set(tables):
            # Effective fee inputs: the event override wins over the series default.
            con.execute(
                """
                CREATE OR REPLACE VIEW market_fees AS
                SELECT m.ticker,
                       m.event_ticker,
                       COALESCE(e.series_ticker, m.series_ticker)            AS series_ticker,
                       COALESCE(e.fee_type_override, s.fee_type)             AS fee_type,
                       COALESCE(e.fee_multiplier_override, s.fee_multiplier) AS fee_multiplier,
                       e.fee_type_override IS NOT NULL                       AS fee_overridden
                FROM markets m
                LEFT JOIN events e ON e.event_ticker = m.event_ticker
                LEFT JOIN series s
                       ON s.series_ticker = COALESCE(e.series_ticker, m.series_ticker)
                """
            )

    def query(self, sql: str) -> pl.DataFrame:
        """Run SQL and return a polars frame.

        Goes via Arrow rather than ``.pl()``, which is not present on every DuckDB
        version we support.
        """
        with self.connect() as con:
            return pl.from_arrow(con.sql(sql).to_arrow_table())  # type: ignore[return-value]
