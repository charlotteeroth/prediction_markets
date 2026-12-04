"""Train/test splitting and walk-forward evaluation.

**Split by market, not by bar.** A single Kalshi event's candles are one correlated
observation: a 15-minute market has ~15 bars that all resolve to the same outcome, so
holding out the last 20% of bars inside a market leaks the outcome into training almost
completely. Splitting on whole markets is the only split that produces an honest estimate.

:func:`walk_forward` additionally splits by **date**, so a parameter chosen on earlier
markets is evaluated only on later ones — the realistic ordering for anything you would
actually deploy.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from typing import Any

import polars as pl

from pmkt.data.loader import DataLoader


@dataclass(frozen=True)
class Split:
    """One train/test partition, by ticker."""

    name: str
    train: list[str]
    test: list[str]
    train_window: tuple[datetime, datetime] | None = None
    test_window: tuple[datetime, datetime] | None = None

    def describe(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "train_markets": len(self.train),
            "test_markets": len(self.test),
            "train_window": [t.isoformat() for t in self.train_window]
            if self.train_window
            else None,
            "test_window": [t.isoformat() for t in self.test_window] if self.test_window else None,
        }


def _stable_hash(value: str, salt: str) -> float:
    """Deterministic hash in [0, 1), so a split is reproducible across runs and machines.

    Python's built-in ``hash`` is randomised per process, which would silently change the
    split between runs and make results irreproducible.
    """
    digest = hashlib.sha256(f"{salt}:{value}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / 2**64


def market_split(
    tickers: list[str], *, test_fraction: float = 0.3, salt: str = "pmkt"
) -> Split:
    """Split whole markets into train and test by a stable hash of the ticker.

    Hashing rather than slicing avoids correlating the split with time or with volume
    ordering, both of which would bias the comparison.
    """
    if not 0.0 < test_fraction < 1.0:
        raise ValueError("test_fraction must be between 0 and 1")
    test = [t for t in tickers if _stable_hash(t, salt) < test_fraction]
    train = [t for t in tickers if t not in set(test)]
    return Split(name=f"market_split_{test_fraction:g}", train=sorted(train), test=sorted(test))


def event_grouped_split(
    loader: DataLoader, tickers: list[str], *, test_fraction: float = 0.3, salt: str = "pmkt"
) -> Split:
    """Split by **event**, keeping all of an event's markets on the same side.

    Stricter than :func:`market_split`. Strike markets within one event share an underlying
    outcome and a time window, so splitting between them still leaks. Use this whenever a
    series has several strikes per event.
    """
    meta = loader.markets().filter(pl.col("ticker").is_in(tickers)).select("ticker", "event_ticker")
    mapping = dict(meta.iter_rows())
    test_events = {
        ev for ev in set(mapping.values()) if ev and _stable_hash(ev, salt) < test_fraction
    }
    test = [t for t in tickers if mapping.get(t) in test_events]
    train = [t for t in tickers if t not in set(test)]
    return Split(name=f"event_split_{test_fraction:g}", train=sorted(train), test=sorted(test))


def walk_forward(
    loader: DataLoader,
    tickers: list[str],
    *,
    train_days: int = 14,
    test_days: int = 7,
    step_days: int | None = None,
    min_markets: int = 5,
) -> list[Split]:
    """Rolling date-based splits over market close times.

    Each fold trains on ``train_days`` of markets and tests on the ``test_days`` that
    follow, then advances by ``step_days`` (default: ``test_days``, i.e. non-overlapping
    test windows). Markets are assigned by ``close_time``, since that is when a market's
    outcome becomes known and therefore when it could first have informed a decision.
    """
    step_days = step_days or test_days
    meta = (
        loader.markets()
        .filter(pl.col("ticker").is_in(tickers))
        .select("ticker", "close_time")
        .drop_nulls("close_time")
        .sort("close_time")
    )
    if meta.is_empty():
        return []

    first: datetime = meta["close_time"].min()  # type: ignore[assignment]
    last: datetime = meta["close_time"].max()  # type: ignore[assignment]
    folds: list[Split] = []
    cursor = first
    index = 0

    while True:
        train_start = cursor
        train_end = train_start + timedelta(days=train_days)
        test_end = train_end + timedelta(days=test_days)
        if train_end > last:
            break

        train = meta.filter(
            (pl.col("close_time") >= train_start) & (pl.col("close_time") < train_end)
        )["ticker"].to_list()
        test = meta.filter(
            (pl.col("close_time") >= train_end) & (pl.col("close_time") < test_end)
        )["ticker"].to_list()

        if len(train) >= min_markets and len(test) >= min_markets:
            folds.append(
                Split(
                    name=f"fold_{index}",
                    train=train,
                    test=test,
                    train_window=(train_start, train_end),
                    test_window=(train_end, test_end),
                )
            )
            index += 1

        cursor = cursor + timedelta(days=step_days)
        if cursor >= last:
            break
    return folds


def split_dates(loader: DataLoader, tickers: list[str]) -> list[date]:
    """Distinct UTC close dates covered by ``tickers``, for sizing walk-forward folds."""
    meta = (
        loader.markets()
        .filter(pl.col("ticker").is_in(tickers))
        .select(pl.col("close_time").dt.date().alias("d"))
        .drop_nulls()
        .unique()
        .sort("d")
    )
    return [d for (d,) in meta.iter_rows()]
