"""Read-only DuckDB access and cached queries.

Two properties the rest of the app depends on:

* **The connection is read-only.** DuckDB takes an exclusive lock on a writable handle, so a
  read-write dashboard would block ingestion — or be blocked by it — and the whole point is
  to watch data land while a pull is running. Read-only handles also cannot be made to
  modify anything by a stray query.
* **Aggregation happens in SQL.** Every function here returns something already reduced to a
  size a browser can render. The raw candle table is millions of rows; sending it to Plotly
  and downsampling in Python would transfer all of it first.

Caching is per query via ``st.cache_data``, keyed on the arguments. Frames are returned as
polars, matching the rest of the project.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import duckdb
import polars as pl
import streamlit as st

DEFAULT_DB = Path("data/kalshi.duckdb")
DEFAULT_DATA_DIR = Path("data")

#: Hard ceiling on rows sent to a single chart. Above roughly this many points a Plotly
#: figure stops being readable and starts being slow, so queries aggregate down to it in SQL
#: rather than relying on the browser to cope.
MAX_CHART_POINTS = 4000

#: Cache lifetime. Short, because the dashboard's job is partly to watch ingestion land;
#: a long TTL would show a stale picture of a table that is actively growing.
CACHE_TTL = 60


@st.cache_resource
def connect(db_path: str = str(DEFAULT_DB)) -> duckdb.DuckDBPyConnection:
    """Open the catalogue read-only, once per server process.

    ``cache_resource`` rather than ``cache_data``: a connection is a handle to be shared, not
    a value to be copied per caller.

    Falls back to an in-memory database with views built directly over the Parquet files if
    the catalogue does not exist yet, so the dashboard is useful before anyone has run
    ``kalshi-pull`` with the DuckDB step.
    """
    path = Path(db_path)
    if path.exists():
        return duckdb.connect(str(path), read_only=True)
    return _parquet_only_connection()


def _parquet_only_connection() -> duckdb.DuckDBPyConnection:
    """In-memory connection with views over whatever Parquet tables exist."""
    con = duckdb.connect(":memory:")
    raw = DEFAULT_DATA_DIR / "raw"
    for table_dir in sorted(p for p in raw.glob("*") if p.is_dir()):
        glob = str(table_dir / "**" / "*.parquet")
        try:
            con.execute(
                f'CREATE VIEW "{table_dir.name}" AS '
                f"SELECT * FROM read_parquet('{glob}', union_by_name=true)"
            )
        except duckdb.Error:
            # A table directory with no files yet. Skip it rather than failing the app.
            continue
    return con


def query(sql: str, params: list[Any] | None = None) -> pl.DataFrame:
    """Run a read-only query and return a polars frame.

    Goes through Arrow rather than ``.pl()``: on duckdb 2.x ``execute()`` returns the
    connection itself, not a relation, so the result has to be fetched explicitly.
    """
    con = connect()
    # con.sql() rather than con.execute(): the latter returns a DB-API style result whose
    # Arrow conversion makes an extra copy of every row, which duckdb warns about.
    relation = con.sql(sql, params=params) if params else con.sql(sql)
    return pl.from_arrow(relation.to_arrow_table())  # type: ignore[return-value]


def has_table(name: str) -> bool:
    try:
        connect().execute(f'SELECT 1 FROM "{name}" LIMIT 0')
    except duckdb.Error:
        return False
    return True


# -- cached queries -------------------------------------------------------------------


@st.cache_data(ttl=CACHE_TTL)
def market_catalogue() -> pl.DataFrame:
    """One row per market with enough metadata to filter on."""
    if not has_table("markets"):
        return pl.DataFrame()
    series_join = (
        "LEFT JOIN series s ON s.series_ticker = m.series_ticker" if has_table("series") else ""
    )
    category = "COALESCE(s.category, m.series_ticker)" if series_join else "m.series_ticker"
    return query(f"""
        SELECT
            m.ticker,
            m.event_ticker,
            m.series_ticker,
            {category}          AS category,
            m.status,
            m.status_group,
            m.title,
            m.open_time,
            m.close_time,
            m.settlement_ts,
            m.settlement_value,
            m.settlement_bounds_type,
            m.result,
            m.volume,
            m.open_interest
        FROM markets m
        {series_join}
        ORDER BY m.volume DESC NULLS LAST
    """)


@st.cache_data(ttl=CACHE_TTL)
def series_list() -> list[str]:
    if not has_table("markets"):
        return []
    return query(
        "SELECT DISTINCT series_ticker FROM markets "
        "WHERE series_ticker IS NOT NULL ORDER BY 1"
    )["series_ticker"].to_list()


@st.cache_data(ttl=CACHE_TTL)
def category_list() -> list[str]:
    if not has_table("series"):
        return []
    return query(
        "SELECT DISTINCT category FROM series WHERE category IS NOT NULL ORDER BY 1"
    )["category"].to_list()


@st.cache_data(ttl=CACHE_TTL)
def tickers_with_candles(interval: int = 1) -> list[str]:
    table = {1: "candles_1m", 60: "candles_1h", 1440: "candles_1d"}[interval]
    if not has_table(table):
        return []
    return query(f"SELECT DISTINCT ticker FROM {table} ORDER BY 1")["ticker"].to_list()


@st.cache_data(ttl=CACHE_TTL)
def candles(
    ticker: str,
    *,
    interval: int = 1,
    resample_minutes: int | None = None,
    start: datetime | None = None,
    end: datetime | None = None,
    include_post_close: bool = False,
    drop_empty_book: bool = True,
) -> pl.DataFrame:
    """Bars for one market, aggregated in SQL to the requested resolution.

    ``resample_minutes`` buckets by ``end_period_ts`` and labels each bucket with its **last**
    timestamp, matching the loader's right-labelled convention. Left-labelling would shift
    every bar one bucket into the past.

    ``drop_empty_book`` removes bars quoting bid 0.00 against ask 1.00. Every market emits
    one after close whose naive mid is a fake 0.50, and a chart showing a confident 50 cents
    after the outcome was known is actively misleading.
    """
    table = {1: "candles_1m", 60: "candles_1h", 1440: "candles_1d"}[interval]
    if not has_table(table):
        return pl.DataFrame()

    filters = ["c.ticker = ?"]
    params: list[Any] = [ticker]
    if start is not None:
        filters.append("c.end_period_ts >= ?")
        params.append(start)
    if end is not None:
        filters.append("c.end_period_ts <= ?")
        params.append(end)
    if drop_empty_book:
        filters.append(
            "NOT (c.yes_bid_close <= 0.0001 AND c.yes_ask_close >= 0.9999)"
        )
    if not include_post_close and has_table("markets"):
        filters.append(
            "(m.close_time IS NULL OR c.end_period_ts <= m.close_time)"
        )

    join = "LEFT JOIN markets m ON m.ticker = c.ticker" if has_table("markets") else ""
    where = " AND ".join(filters)

    if not resample_minutes or resample_minutes <= interval:
        return query(
            f"""
            SELECT
                c.end_period_ts,
                c.yes_bid_close, c.yes_ask_close,
                c.yes_bid_high, c.yes_bid_low, c.yes_ask_high, c.yes_ask_low,
                c.price_close, c.price_high, c.price_low, c.price_mean,
                c.volume, c.open_interest,
                (c.yes_bid_close + c.yes_ask_close) / 2 AS mid,
                c.yes_ask_close - c.yes_bid_close       AS spread
            FROM {table} c
            {join}
            WHERE {where}
            ORDER BY c.end_period_ts
            """,
            params,
        )

    bucket = resample_minutes * 60
    return query(
        f"""
        WITH bucketed AS (
            SELECT
                c.*,
                epoch(c.end_period_ts)::BIGINT / {bucket} AS bucket
            FROM {table} c
            {join}
            WHERE {where}
        )
        SELECT
            max(end_period_ts)                                   AS end_period_ts,
            arg_min(yes_bid_close, end_period_ts)                AS yes_bid_open,
            max(yes_bid_high)                                    AS yes_bid_high,
            min(yes_bid_low)                                     AS yes_bid_low,
            arg_max(yes_bid_close, end_period_ts)                AS yes_bid_close,
            arg_max(yes_ask_close, end_period_ts)                AS yes_ask_close,
            max(yes_ask_high)                                    AS yes_ask_high,
            min(yes_ask_low)                                     AS yes_ask_low,
            arg_max(price_close, end_period_ts)                  AS price_close,
            max(price_high)                                      AS price_high,
            min(price_low)                                       AS price_low,
            sum(price_mean * volume) / nullif(sum(volume), 0)    AS price_mean,
            sum(volume)                                          AS volume,
            arg_max(open_interest, end_period_ts)                AS open_interest,
            (arg_max(yes_bid_close, end_period_ts)
             + arg_max(yes_ask_close, end_period_ts)) / 2        AS mid,
            arg_max(yes_ask_close, end_period_ts)
             - arg_max(yes_bid_close, end_period_ts)             AS spread,
            count(*)                                             AS source_bars
        FROM bucketed
        GROUP BY bucket
        ORDER BY end_period_ts
        """,
        params,
    )


@st.cache_data(ttl=CACHE_TTL)
def market_meta(ticker: str) -> dict[str, Any]:
    """Metadata for one market, including its settlement outcome."""
    if not has_table("markets"):
        return {}
    frame = query("SELECT * FROM markets WHERE ticker = ? LIMIT 1", [ticker])
    return frame.row(0, named=True) if frame.height else {}


@st.cache_data(ttl=CACHE_TTL)
def coverage(series: list[str] | None = None, limit: int = 500) -> pl.DataFrame:
    """Per-market candle coverage, computed entirely in SQL.

    ``pct_of_life_covered`` can exceed 100%: the post-close empty-book candle lies outside
    the nominal trading window, so a fully covered market reports ~106% on a 15-minute
    series. That is a known artefact, not a bug, and is left visible rather than clamped.
    """
    if not has_table("candles_1m") or not has_table("markets"):
        return pl.DataFrame()
    where = ""
    params: list[Any] = []
    if series:
        placeholders = ", ".join("?" for _ in series)
        where = f"WHERE m.series_ticker IN ({placeholders})"
        params = list(series)
    return query(
        f"""
        SELECT
            m.ticker,
            m.series_ticker,
            m.status,
            m.volume,
            count(c.end_period_ts)                                   AS candles,
            min(c.end_period_ts)                                     AS first_candle,
            max(c.end_period_ts)                                     AS last_candle,
            date_diff('minute', m.open_time, m.close_time)           AS life_minutes,
            round(100.0 * count(c.end_period_ts)
                  / nullif(date_diff('minute', m.open_time, m.close_time), 0), 1)
                                                                     AS pct_of_life_covered,
            round(100.0 * sum(CASE WHEN c.yes_bid_close IS NOT NULL
                                    OR c.yes_ask_close IS NOT NULL
                                   THEN 1 ELSE 0 END)
                  / nullif(count(c.end_period_ts), 0), 1)            AS pct_quoted,
            round(100.0 * sum(CASE WHEN c.price_close IS NOT NULL THEN 1 ELSE 0 END)
                  / nullif(count(c.end_period_ts), 0), 1)            AS pct_traded,
            sum(CASE WHEN c.yes_bid_close <= 0.0001
                      AND c.yes_ask_close >= 0.9999
                     THEN 1 ELSE 0 END)                              AS empty_book_bars
        FROM markets m
        LEFT JOIN candles_1m c ON c.ticker = m.ticker
        {where}
        -- Columns listed explicitly: GROUP BY ALL cannot resolve the derived columns
        -- below, which mix aggregates with these grouping keys.
        GROUP BY m.ticker, m.series_ticker, m.status, m.volume, m.open_time, m.close_time
        HAVING count(c.end_period_ts) > 0
        ORDER BY m.volume DESC NULLS LAST
        LIMIT {int(limit)}
        """,
        params,
    )


@st.cache_data(ttl=CACHE_TTL)
def gap_profile(ticker: str) -> pl.DataFrame:
    """Minute-to-minute gaps for one market: where candles are missing, and how big.

    Gaps are reported as the interval between consecutive candles. Anything above one
    period is a hole, and holes stay holes — nothing here interpolates.
    """
    if not has_table("candles_1m"):
        return pl.DataFrame()
    return query(
        """
        SELECT
            end_period_ts,
            date_diff('minute', lag(end_period_ts) OVER (ORDER BY end_period_ts),
                      end_period_ts) AS gap_minutes
        FROM candles_1m
        WHERE ticker = ?
        ORDER BY end_period_ts
        """,
        [ticker],
    )


@st.cache_data(ttl=CACHE_TTL)
def ingest_history(limit: int = 200) -> pl.DataFrame:
    if not has_table("ingest_log"):
        return pl.DataFrame()
    return query(
        f"""
        -- "table" is a reserved word in DuckDB, so the column must be quoted.
        SELECT run_id, "table", target, tier, endpoint, interval_minutes,
               rows_fetched, rows_written, status, error, started_at, finished_at
        FROM ingest_log
        ORDER BY started_at DESC
        LIMIT {int(limit)}
        """
    )


@st.cache_data(ttl=CACHE_TTL)
def table_counts() -> pl.DataFrame:
    """Row counts per table, for the landing page."""
    names = [
        "series", "events", "markets",
        "candles_1m", "candles_1h", "candles_1d",
        "trades", "ingest_log",
    ]
    rows = []
    for name in names:
        if not has_table(name):
            rows.append({"table": name, "rows": None})
            continue
        rows.append(
            {"table": name, "rows": int(query(f"SELECT count(*) AS n FROM {name}")["n"][0])}
        )
    return pl.DataFrame(rows)


@st.cache_data(ttl=CACHE_TTL)
def calibration(
    minutes_before_close: int = 5,
    *,
    buckets: int = 20,
    series: list[str] | None = None,
) -> pl.DataFrame:
    """Implied probability versus realised outcome rate, bucketed.

    For each settled market, takes the last mid at least ``minutes_before_close`` before
    close, buckets it, and compares the bucket's mean implied probability with the share of
    those markets that actually resolved yes.

    Scalar markets are excluded: their payout is not a 0/1 outcome, so including them would
    compare a probability against a partial payout.

    A Wald interval is used for the confidence band, which is why ``n`` is reported beside
    every point — the interval is unreliable for small buckets and near 0 or 1, and the
    honest response is to show the sample size rather than to hide the band.
    """
    if not (has_table("candles_1m") and has_table("markets")):
        return pl.DataFrame()

    # Placeholders are positional in DuckDB, so they must be supplied in the order they
    # appear in the SQL: the series filter sits in the first CTE, the interval in the second.
    series_filter = ""
    params: list[Any] = []
    if series:
        placeholders = ", ".join("?" for _ in series)
        series_filter = f"AND series_ticker IN ({placeholders})"
        params.extend(series)
    params.append(minutes_before_close)

    return query(
        f"""
        WITH settled AS (
            SELECT ticker, close_time,
                   CASE WHEN result = 'yes' THEN 1 WHEN result = 'no' THEN 0 END AS outcome
            FROM markets m
            WHERE result IN ('yes', 'no')
              AND close_time IS NOT NULL
              AND (settlement_bounds_type IS NULL OR settlement_bounds_type != 'floor')
              {series_filter}
        ),
        snapshot AS (
            SELECT
                s.ticker,
                s.outcome,
                arg_max((c.yes_bid_close + c.yes_ask_close) / 2, c.end_period_ts) AS implied
            FROM settled s
            JOIN candles_1m c ON c.ticker = s.ticker
            WHERE c.end_period_ts <= s.close_time - INTERVAL (?) MINUTE
              AND c.yes_bid_close IS NOT NULL
              AND c.yes_ask_close IS NOT NULL
              AND NOT (c.yes_bid_close <= 0.0001 AND c.yes_ask_close >= 0.9999)
            GROUP BY s.ticker, s.outcome
        )
        SELECT
            least(floor(implied * {buckets}), {buckets - 1}) / {buckets}
                + (0.5 / {buckets})                    AS bucket_mid,
            count(*)                                   AS n,
            avg(implied)                               AS mean_implied,
            avg(outcome::DOUBLE)                       AS realised_rate,
            sqrt(avg(outcome::DOUBLE) * (1 - avg(outcome::DOUBLE))
                 / nullif(count(*), 0))                AS stderr
        FROM snapshot
        GROUP BY 1
        ORDER BY 1
        """,
        params,
    )
