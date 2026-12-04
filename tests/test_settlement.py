"""Settlement handling, including the cases that are not 1.0/0.0.

Two things are easy to get wrong and are pinned here:

* Settlement must use ``settlement_value_dollars`` when the exchange published it, because
  scalar markets (``settlement_bounds_type: floor``) pay out *between* 0 and 1. Mapping
  ``result`` onto 1.0/0.0 is only correct for plain binaries.
* The settlement value must not be visible to the strategy before settlement. A backtest
  that leaks it is not a backtest.
"""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import polars as pl
import pytest

from pmkt.backtest.engine import BacktestEngine, EngineConfig
from pmkt.data.loader import MarketData, PriceBasis
from pmkt.strategies.base import BarState, Strategy, StrategyParams, Target
from pmkt.strategies.buy_and_hold import BuyAndHoldParams, BuyAndHoldToSettlement

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


def _bars(n: int = 20, *, bid: float = 0.40, ask: float = 0.42) -> pl.DataFrame:
    """A flat, liquid, gap-free market. Deliberately boring: these tests are about
    settlement arithmetic, so the price path should contribute nothing."""
    ts = [START + timedelta(minutes=i) for i in range(n)]
    return pl.DataFrame(
        {
            "end_period_ts": ts,
            "yes_bid_close": [bid] * n,
            "yes_ask_close": [ask] * n,
            "price_close": [(bid + ask) / 2] * n,
            "volume": [10_000.0] * n,
            "open_interest": [50_000.0] * n,
            "mid": [(bid + ask) / 2] * n,
            "spread": [ask - bid] * n,
            "price": [(bid + ask) / 2] * n,
        }
    ).with_columns(pl.col("end_period_ts").dt.replace_time_zone("UTC"))


def _market(**overrides: object) -> MarketData:
    defaults: dict[str, object] = {
        "ticker": "TEST-MARKET",
        "bars": _bars(),
        "interval_minutes": 1,
        "price_basis": PriceBasis.MID,
        "open_time": START,
        "close_time": START + timedelta(minutes=19),
        "settlement_ts": START + timedelta(minutes=20),
        "fee_type": "quadratic",
        "fee_multiplier": 1.0,
    }
    defaults.update(overrides)
    return MarketData(**defaults)  # type: ignore[arg-type]


class TestSettledPayout:
    def test_binary_yes_pays_one(self) -> None:
        assert _market(result="yes").settled_payout == 1.0

    def test_binary_no_pays_zero(self) -> None:
        assert _market(result="no").settled_payout == 0.0

    def test_unsettled_market_has_no_payout(self) -> None:
        assert _market(result=None).settled_payout is None

    def test_exchange_settlement_value_wins_over_result(self) -> None:
        """A scalar market can settle at 0.35 while `result` still reads "yes". Trusting
        `result` would book a 65-cent error per contract on every such trade."""
        market = _market(
            result="yes", settlement_value=0.35, settlement_bounds_type="floor"
        )
        assert market.settled_payout == 0.35
        assert market.is_scalar

    def test_settlement_value_of_zero_is_honoured(self) -> None:
        """0.0 is a real payout, not a missing one. `settlement_value or fallback` would
        silently reinterpret a total loss as "unsettled"."""
        market = _market(result="no", settlement_value=0.0)
        assert market.settled_payout == 0.0

    def test_recorded_settled_market_parses(self, settled_market: dict) -> None:
        """Against the real recording: this market resolved NO at exactly 0.0000."""
        from pmkt.ingest.schemas import normalise_market

        row = normalise_market(settled_market)
        assert row["result"] == "no"
        assert row["settlement_value"] == 0.0
        assert row["settlement_bounds_type"] == "default"


class TestEngineSettlement:
    def _run(self, market: MarketData, **engine_kwargs: object) -> object:
        strategy = BuyAndHoldToSettlement(BuyAndHoldParams(side="yes", size=100.0))
        engine = BacktestEngine(
            strategy, config=EngineConfig(**engine_kwargs)  # type: ignore[arg-type]
        )
        return engine.run_market(market)

    def test_winning_position_settles_at_one(self) -> None:
        result = self._run(_market(result="yes", settlement_value=1.0))
        settled = [t for t in result.trades if t.settled]  # type: ignore[attr-defined]
        assert settled, "buy-and-hold should reach settlement"
        trade = settled[0]
        assert trade.exit_price == 1.0
        # Bought at the ask (0.42), settled at 1.00.
        assert trade.gross_pnl == pytest.approx((1.0 - 0.42) * trade.contracts)

    def test_losing_position_settles_at_zero(self) -> None:
        result = self._run(_market(result="no", settlement_value=0.0))
        trade = [t for t in result.trades if t.settled][0]  # type: ignore[attr-defined]
        assert trade.exit_price == 0.0
        assert trade.gross_pnl == pytest.approx(-0.42 * trade.contracts)

    def test_scalar_settlement_is_partial(self) -> None:
        """The case a 1.0/0.0 assumption gets wrong: a payout strictly between the two."""
        result = self._run(
            _market(result="yes", settlement_value=0.35, settlement_bounds_type="floor")
        )
        trade = [t for t in result.trades if t.settled][0]  # type: ignore[attr-defined]
        assert trade.exit_price == pytest.approx(0.35)
        assert trade.is_scalar
        assert trade.gross_pnl == pytest.approx((0.35 - 0.42) * trade.contracts)

    def test_settlement_can_be_switched_off(self) -> None:
        """With settlement disabled the position is liquidated at the last bar's bid
        instead, which is what you want when testing exit logic in isolation."""
        result = self._run(_market(result="yes", settlement_value=1.0), settle_at_expiry=False)
        trades = result.trades  # type: ignore[attr-defined]
        assert trades
        assert not any(t.settled for t in trades)
        assert trades[-1].exit_price == pytest.approx(0.40)

    def test_unsettled_market_is_liquidated_not_settled(self) -> None:
        result = self._run(_market(result=None))
        trades = result.trades  # type: ignore[attr-defined]
        assert not any(t.settled for t in trades)


class TestSettlementIsHiddenFromStrategies:
    def test_bar_state_exposes_no_settlement_field(self) -> None:
        """Checked structurally rather than by eye: a future BarState field named
        settlement_* or result would hand strategies the answer."""
        exposed = {name for name in dir(BarState) if not name.startswith("__")}
        leaky = {n for n in exposed if "settle" in n.lower() or n.lower() == "result"}
        assert not leaky, f"BarState exposes settlement data: {leaky}"

    def test_strategy_cannot_read_the_payout_through_meta(self) -> None:
        """`state.meta` carries market metadata, so it is the obvious leak route."""
        seen: list[object] = []

        class Peeker(Strategy):
            params_class = StrategyParams
            price_basis = PriceBasis.MID

            def columns(self) -> tuple[str, ...]:
                return ("price", "mid", "yes_bid_close", "yes_ask_close", "volume")

            def prepare(self, market: MarketData) -> pl.DataFrame:
                return market.bars

            def on_bar(self, state: BarState) -> Target | None:
                seen.append(
                    (
                        state.meta("settlement_value"),
                        state.meta("result"),
                        state.meta("settled_payout"),
                    )
                )
                return None

        BacktestEngine(Peeker()).run_market(_market(result="yes", settlement_value=1.0))
        assert seen
        assert all(values == (None, None, None) for values in seen)
