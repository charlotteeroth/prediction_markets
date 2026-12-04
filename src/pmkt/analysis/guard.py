"""Lookahead detection by truncation and by future corruption.

The engine enforces no-lookahead structurally: :class:`~pmkt.strategies.base.BarState`
hands a strategy only ``arr[: i + 1]``, and ``execution_delay_bars >= 1`` means a signal at
bar *i* fills no earlier than bar *i + 1*. That is a claim about the code, and claims about
code are worth testing. These checks test the *behaviour*:

**Truncation** (:func:`truncation_check`) runs a market twice — once on all bars, once on
the first *k* — and compares the trades that opened before bar *k*. If the strategy peeked
forward, the truncated run's early decisions differ.

**Corruption** (:func:`corruption_check`) is the stronger test: it keeps the bar count but
replaces everything after bar *k* with shuffled/garbage values. A strategy reading the
future through any channel the truncation test misses (a whole-column aggregate in
``prepare``, say — a global mean, a z-score over the full series, a reversed index) changes
its early trades here even though the array lengths never changed.

Corruption is what catches the most common real mistake, which is not indexing into the
future inside ``on_bar`` but normalising a feature over the entire series inside
``prepare``.
"""

from __future__ import annotations

import copy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import polars as pl

from pmkt.backtest.engine import TradeRecord
from pmkt.data.loader import MarketData

#: Minimum bars a market needs before a guard check is meaningful. Kalshi's short-dated
#: series are genuinely short — a 15-minute market sampled at 1m is 15 bars — so this is
#: deliberately low. Below it there is no room for a pre-split decision and a post-split
#: divergence, and the check is reported as skipped rather than passed.
MIN_GUARD_BARS = 10

#: Columns whose post-split values are replaced during a corruption check. Quote and price
#: columns only: timestamps stay intact so the engine's own time logic still works.
CORRUPTIBLE = (
    "yes_bid_close",
    "yes_ask_close",
    "yes_bid_open",
    "yes_ask_open",
    "yes_bid_high",
    "yes_bid_low",
    "yes_ask_high",
    "yes_ask_low",
    "price_close",
    "price_open",
    "price_high",
    "price_low",
    "price_mean",
    "volume",
    "open_interest",
    "mid",
    "spread",
    "price",
)

#: Corruptible columns that are not probabilities, so the [0, 1] affine remap does not
#: apply to them.
_UNBOUNDED = frozenset({"volume", "open_interest", "spread"})


@dataclass
class GuardResult:
    """Outcome of one lookahead check on one market."""

    ticker: str
    check: str
    split_bar: int
    baseline_trades: int
    variant_trades: int
    compared: int
    mismatches: list[dict[str, Any]] = field(default_factory=list)
    skipped: str | None = None

    @property
    def passed(self) -> bool:
        return not self.mismatches

    def describe(self) -> dict[str, Any]:
        return {
            "ticker": self.ticker,
            "check": self.check,
            "split_bar": self.split_bar,
            "compared_trades": self.compared,
            "mismatches": len(self.mismatches),
            "passed": self.passed,
            "skipped": self.skipped,
        }


_FIELDS = ("side", "contracts", "entry_ts", "entry_price")


def _comparable(trade: TradeRecord) -> tuple[Any, ...]:
    """The fields a lookahead bug would change: entry decision and size.

    Exit fields are deliberately excluded — a trade still open at the truncation point
    exits for a different reason in the shorter run (end-of-data rather than a signal),
    which is correct behaviour and not evidence of lookahead.

    """
    return (
        trade.side,
        round(trade.contracts, 6),
        trade.entry_ts,
        round(trade.entry_price, 8),
    )


def _slice_market(market: MarketData, bars: pl.DataFrame) -> MarketData:
    """Copy ``market`` with different bars, keeping all metadata (including settlement).

    Settlement metadata is kept deliberately: the engine only applies it after the final
    bar, so leaving it in place keeps the two runs identical in every respect except the
    bars themselves.
    """
    clone = copy.copy(market)
    clone.bars = bars
    return clone


class _Recorder:
    """Wraps a strategy and records the :class:`Target` it returns on every bar.

    Comparing *intents* rather than resulting trades is what makes this guard both sound
    and sharp. A trade is the product of an intent and an execution, and execution against
    corrupted data legitimately differs — a fill can be blocked by a widened spread, which
    then leaves the position non-flat and suppresses a later entry. Those are correct
    responses to the data, not lookahead, and comparing trades flags them anyway.

    Intents have no such confound. For every bar before the split, both runs see byte-
    identical inputs and identical position state, so an honest strategy must emit an
    identical intent. Any difference is information flowing backwards.

    Delegates by ``__getattr__`` so the engine sees the wrapped strategy's ``price_basis``,
    ``columns()`` and ``prepare()`` unchanged.
    """

    def __init__(self, strategy: Any):
        # Assigned first: __getattr__ delegates through _strategy, so it must exist before
        # any other attribute access on self.
        self._strategy = strategy
        self.intents: list[tuple[int, tuple[Any, ...]]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self._strategy, name)

    def on_bar(self, state: Any) -> Any:
        target = self._strategy.on_bar(state)
        self.intents.append((state.i, _intent(target)))
        return target


def _intent(target: Any) -> tuple[Any, ...]:
    """Normalised form of a Target, comparable across runs.

    ``reason`` is excluded: it is free text for the trade log, and a strategy is entitled to
    word it differently without that being a leak.
    """
    if target is None:
        return ("none", 0.0, False)
    side = target.side.value if target.side is not None else None
    return (side, round(float(target.contracts), 6), bool(target.urgent))


def _compare_intents(
    baseline: list[tuple[int, tuple[Any, ...]]],
    variant: list[tuple[int, tuple[Any, ...]]],
    split: int,
) -> list[dict[str, Any]]:
    """Mismatched intents on pre-split bars that *both* runs were asked about.

    Restricted to the intersection of the two bar sets, because the engine does not ask for
    an intent on a run's final bar: with ``execution_delay_bars >= 1`` there is no later bar
    to execute against, so the question is moot. Under truncation the shorter run therefore
    ends one asked-about bar earlier, and comparing the union would flag that structural
    difference on every market.

    Intersecting is safe rather than merely convenient: which bars the engine asks about
    depends on the bar count alone, never on what the strategy answers, so a leaking
    strategy cannot shrink the comparison set to hide in.
    """
    base = {i: intent for i, intent in baseline if i < split}
    var = {i: intent for i, intent in variant if i < split}
    mismatches: list[dict[str, Any]] = []
    for bar in sorted(set(base) & set(var)):
        if base[bar] != var[bar]:
            mismatches.append(
                {"bar": bar, "kind": "intent", "baseline": base[bar], "variant": var[bar]}
            )
    return mismatches


def _entered_before(trades: list[TradeRecord], cutoff_ts: Any) -> list[TradeRecord]:
    """Trades that both decided *and* filled strictly before the split bar."""
    return [t for t in trades if t.entry_ts is not None and t.entry_ts < cutoff_ts]


def _compare(
    ticker: str,
    check: str,
    split: int,
    cutoff_ts: Any,
    baseline: list[TradeRecord],
    variant: list[TradeRecord],
    base_intents: list[tuple[int, tuple[Any, ...]]],
    var_intents: list[tuple[int, tuple[Any, ...]]],
) -> GuardResult:
    """Compare two runs over the pre-split region.

    Intents are the primary check (see :class:`_Recorder`). Pre-split *trades* are compared
    too, as a second line of defence: an intent comparison only covers the strategy, while
    a trade comparison would also catch leakage introduced by the engine or execution model
    themselves. Trades that fill on or after the split bar are excluded, since their fill
    prices come from changed data.
    """
    mismatches = _compare_intents(base_intents, var_intents, split)
    compared_bars = len(
        {i for i, _ in base_intents if i < split} & {i for i, _ in var_intents if i < split}
    )

    base_early = _entered_before(baseline, cutoff_ts)
    var_early = _entered_before(variant, cutoff_ts)
    for index, (left, right) in enumerate(zip(base_early, var_early, strict=False)):
        lhs, rhs = _comparable(left), _comparable(right)
        if lhs != rhs:
            mismatches.append(
                {
                    "bar": index,
                    "kind": "trade",
                    "baseline": dict(zip(_FIELDS, lhs, strict=True)),
                    "variant": dict(zip(_FIELDS, rhs, strict=True)),
                }
            )
    if len(base_early) != len(var_early):
        mismatches.append(
            {
                "bar": -1,
                "kind": "trade_count",
                "baseline": len(base_early),
                "variant": len(var_early),
            }
        )

    return GuardResult(
        ticker=ticker,
        check=check,
        split_bar=split,
        baseline_trades=len(baseline),
        variant_trades=len(variant),
        compared=compared_bars,
        mismatches=mismatches,
    )


def corrupt_after(
    bars: pl.DataFrame, split: int, *, rng: np.random.Generator | None = None
) -> pl.DataFrame:
    """Destroy the post-split data while keeping it structurally valid.

    Two transforms are applied to the tail, and both are needed:

    1. **A row shuffle**, which destroys ordering and any path-dependent relationship.
       One permutation is shared by every column, so rows move as units. Permuting each
       column independently would scramble bid against ask within a row and produce
       crossed books, which the engine would reject as malformed — measuring nothing.
    2. **A monotone affine remap** ``x -> a + b*x``, which destroys the aggregates a shuffle
       leaves untouched. This is the important half. A permutation preserves the mean,
       standard deviation, min, max and sum exactly, so a strategy leaking the future
       through ``pl.col("price").mean()`` in ``prepare`` — the single most common form of
       this bug — passes a shuffle-only check. Remapping changes every one of those.

    The affine map is shared across all quote columns and has ``b > 0``, so it preserves
    the structural invariants the engine relies on: bid stays below ask, high stays above
    low, and prices stay inside [0, 1]. Corrupted data must stay *plausible*; data that
    violates the engine's own preconditions would be caught as malformed rather than as
    lookahead, and nulling the tail would merely stop the strategy trading, which can hide
    a bug instead of exposing it.
    """
    rng = rng or np.random.default_rng(0)
    # Maps [0, 1] into a strict sub-interval, so remapped quotes stay valid probabilities.
    scale = float(rng.uniform(0.3, 0.6))
    offset = float(rng.uniform(0.05, 1.0 - scale - 0.05))
    volume_scale = float(rng.uniform(0.2, 3.0))

    tail_length = bars.height - split
    if tail_length < 2:
        return bars
    # One permutation for every column: rows move together, so within-row invariants
    # (bid <= ask, high >= low) survive.
    order = rng.permutation(tail_length)

    out = bars
    for column in CORRUPTIBLE:
        if column not in out.columns:
            continue
        values = out[column].to_list()
        tail = values[split:]
        shuffled = [tail[j] for j in order]
        if column in _UNBOUNDED:
            remapped = [None if v is None else v * volume_scale for v in shuffled]
        else:
            remapped = [None if v is None else offset + scale * v for v in shuffled]
        out = out.with_columns(
            pl.Series(column, values[:split] + remapped, dtype=out[column].dtype)
        )
    return out


def _run_recorded(engine_factory: Any, market: MarketData) -> tuple[Any, list[Any]]:
    """Run one market with intent recording, returning the result and the intents.

    The engine is built fresh and its strategy swapped for a recorder. A fresh engine per
    run matters: strategies may carry state from ``prepare`` into ``on_bar``, and reusing
    one would let the first run contaminate the second.
    """
    engine = engine_factory()
    recorder = _Recorder(engine.strategy)
    engine.strategy = recorder
    result = engine.run_market(market)
    return result, recorder.intents


def _skip(ticker: str, check: str, split: int, total: int, min_bars: int) -> GuardResult:
    return GuardResult(
        ticker=ticker,
        check=check,
        split_bar=split,
        baseline_trades=0,
        variant_trades=0,
        compared=0,
        skipped=f"only {total} bars; need at least {min_bars}",
    )


def truncation_check(
    engine_factory: Any,
    market: MarketData,
    *,
    fraction: float = 0.6,
    min_bars: int = MIN_GUARD_BARS,
) -> GuardResult:
    """Compare trades opened before bar *k* with and without the bars after *k*.

    ``engine_factory`` is a zero-argument callable returning a *fresh*
    :class:`BacktestEngine`. A fresh one per run matters: strategies may hold state across
    ``prepare``, and reusing an engine would let the first run contaminate the second.
    """
    total = market.bars.height
    split = int(total * fraction)
    if total < min_bars or split < 3:
        return _skip(market.ticker, "truncation", split, total, min_bars)

    cutoff_ts = market.bars["end_period_ts"][split]
    full, full_intents = _run_recorded(engine_factory, market)
    short, short_intents = _run_recorded(
        engine_factory, _slice_market(market, market.bars.head(split))
    )
    return _compare(
        market.ticker,
        "truncation",
        split,
        cutoff_ts,
        full.trades,
        short.trades,
        full_intents,
        short_intents,
    )


def corruption_check(
    engine_factory: Any,
    market: MarketData,
    *,
    fraction: float = 0.6,
    min_bars: int = MIN_GUARD_BARS,
    seed: int = 0,
) -> GuardResult:
    """Replace post-split quote data with corrupted values and re-run.

    Keeps the frame's height and schema, so a strategy that reads future values through a
    whole-series computation (rather than by indexing past ``i``) is still caught.
    """
    total = market.bars.height
    split = int(total * fraction)
    if total < min_bars or split < 3:
        return _skip(market.ticker, "corruption", split, total, min_bars)

    cutoff_ts = market.bars["end_period_ts"][split]
    corrupted = corrupt_after(market.bars, split, rng=np.random.default_rng(seed))
    full, full_intents = _run_recorded(engine_factory, market)
    variant, var_intents = _run_recorded(engine_factory, _slice_market(market, corrupted))
    return _compare(
        market.ticker,
        "corruption",
        split,
        cutoff_ts,
        full.trades,
        variant.trades,
        full_intents,
        var_intents,
    )


#: Split points used by :func:`run_guards`. Several, because a strategy that peeks exactly
#: one bar ahead changes its behaviour only on the bar immediately before the split: one
#: split point gives that bug a single chance to show up, and it may not have been trading
#: there. Each extra fraction is another independent chance.
DEFAULT_FRACTIONS = (0.4, 0.6, 0.8)


def run_guards(
    engine_factory: Any,
    markets: list[MarketData],
    *,
    fractions: tuple[float, ...] = DEFAULT_FRACTIONS,
    checks: tuple[str, ...] = ("truncation", "corruption"),
) -> list[GuardResult]:
    """Run the requested guards over several markets at several split points."""
    results: list[GuardResult] = []
    for market in markets:
        for fraction in fractions:
            if "truncation" in checks:
                results.append(truncation_check(engine_factory, market, fraction=fraction))
            if "corruption" in checks:
                results.append(corruption_check(engine_factory, market, fraction=fraction))
    return results


def summarise_guards(results: list[GuardResult]) -> dict[str, Any]:
    """Aggregate for the run report."""
    ran = [r for r in results if r.skipped is None]
    failed = [r for r in ran if not r.passed]
    compared = sum(r.compared for r in ran)

    # A guard that ran nothing has proved nothing. Reporting `passed: True` there would be
    # actively misleading, so the verdict distinguishes "no failures" from "no evidence":
    # with no checks run, or with checks that compared no trades, the result is
    # inconclusive — the strategy may simply never have traded before the split.
    if failed:
        verdict = "fail"
    elif not ran or compared == 0:
        verdict = "inconclusive"
    else:
        verdict = "pass"

    return {
        "verdict": verdict,
        "checks_run": len(ran),
        "checks_skipped": len(results) - len(ran),
        "trades_compared": compared,
        "failures": [r.describe() for r in failed],
        "passed": verdict == "pass",
    }
