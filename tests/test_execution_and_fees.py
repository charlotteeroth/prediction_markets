"""Execution and fee models — where a backtest's optimism usually hides.

The quadratic fee *formula* is from Kalshi's docs and is pinned exactly. The base
coefficient is not verified (the fee schedule page is behind bot protection), so the tests
here check the formula's shape and the model's behaviour, not the absolute dollar figure.
That boundary is the point: if the coefficient is later corrected, these tests still hold.
"""

from __future__ import annotations

import math

import pytest

from pmkt.backtest.execution import (
    ExecutionConfig,
    ExecutionModel,
    Side,
    TickGrid,
)
from pmkt.backtest.fees import (
    MAKER_FEE_TYPES,
    KalshiQuadraticFees,
    NoFees,
    PerContractFees,
    settlement_fee,
)


class TestQuadraticFee:
    def test_formula_peaks_at_fifty_cents(self) -> None:
        """``C x P x (1-P)`` is maximised at P = 0.5, so the costliest contracts to trade
        are the most uncertain ones. Worth knowing before building a 50-cent strategy."""
        model = KalshiQuadraticFees(round_to=1e-9)
        fees = {p: model.fee(count=100, price=p) for p in (0.1, 0.3, 0.5, 0.7, 0.9)}
        assert fees[0.5] == max(fees.values())

    def test_formula_is_symmetric_about_fifty_cents(self) -> None:
        model = KalshiQuadraticFees(round_to=1e-9)
        assert model.fee(count=100, price=0.3) == pytest.approx(
            model.fee(count=100, price=0.7)
        )

    def test_fee_scales_linearly_with_contracts(self) -> None:
        model = KalshiQuadraticFees(round_to=1e-9)
        single = model.fee(count=1, price=0.5)
        assert model.fee(count=1000, price=0.5) == pytest.approx(single * 1000)

    def test_fee_is_rounded_up(self) -> None:
        """Kalshi rounds fees up, so a tiny trade is not free. Rounding down (or to
        nearest) would make high-frequency strategies look cheaper than they are."""
        model = KalshiQuadraticFees(round_to=0.01)
        # Raw fee on one contract at 0.50 is 0.0175, which rounds up to a whole cent...
        assert model.fee(count=1, price=0.5) == pytest.approx(0.02)
        # ...and is strictly more than the raw amount, never less.
        assert model.fee(count=1, price=0.5) > 0.0175

    def test_extreme_prices_cost_almost_nothing(self) -> None:
        model = KalshiQuadraticFees(round_to=1e-9)
        assert model.fee(count=100, price=0.999) < model.fee(count=100, price=0.5) / 100

    def test_zero_multiplier_means_no_fee(self) -> None:
        """Real case: the recorded KXBTCY series has ``fee_multiplier: 0``.

        This is why the multiplier is read per market rather than assumed to be 1 — and why
        a ``multiplier or 1.0`` idiom would be wrong, since 0 is falsy.
        """
        model = KalshiQuadraticFees(multiplier=0.0)
        assert model.fee(count=1000, price=0.5) == 0.0

    def test_maker_fees_only_apply_on_maker_series(self) -> None:
        taker_only = KalshiQuadraticFees(fee_type="quadratic")
        with_maker = KalshiQuadraticFees(fee_type="quadratic_with_maker_fees")
        assert not taker_only.charges_maker_fees
        assert with_maker.charges_maker_fees
        assert taker_only.fee(count=100, price=0.5, is_maker=True) == 0.0
        assert with_maker.fee(count=100, price=0.5, is_maker=True) > 0.0

    def test_all_maker_fee_types_are_recognised(self) -> None:
        for fee_type in MAKER_FEE_TYPES:
            assert KalshiQuadraticFees(fee_type=fee_type).charges_maker_fees

    def test_fee_is_never_negative(self) -> None:
        model = KalshiQuadraticFees(round_to=1e-9)
        for price in (0.0, 0.5, 1.0):
            assert model.fee(count=100, price=price) >= 0.0

    def test_for_market_prefers_the_event_override(self) -> None:
        """Events can override their series' fee settings, and the override wins."""
        model = KalshiQuadraticFees.for_market(fee_type="quadratic", fee_multiplier=0.5)
        assert model.multiplier == 0.5

    def test_for_market_distinguishes_absent_metadata_from_zero(self) -> None:
        """``None`` means "we have no fee metadata" and falls back to 1.0; a real ``0``
        means this series charges nothing. Collapsing the two would either invent fees or
        erase them."""
        assert KalshiQuadraticFees.for_market(
            fee_type=None, fee_multiplier=None
        ).multiplier == 1.0
        assert KalshiQuadraticFees.for_market(
            fee_type=None, fee_multiplier=0.0
        ).multiplier == 0.0


class TestOtherFeeModels:
    def test_no_fees_is_free(self) -> None:
        assert NoFees().fee(count=10_000, price=0.5) == 0.0

    def test_per_contract_is_flat(self) -> None:
        model = PerContractFees(cents_per_contract=2.0)
        assert model.fee(count=100, price=0.5) == pytest.approx(2.0)
        # Flat means flat: unlike the quadratic schedule, price does not matter.
        assert model.fee(count=100, price=0.01) == pytest.approx(2.0)

    def test_settlement_fee_is_free_for_binaries(self) -> None:
        """Kalshi does not charge to settle, so a buy-and-hold strategy pays one fee, not
        two. Charging twice would understate every hold-to-expiry result."""
        assert settlement_fee(count=100) == 0.0

    def test_scalar_settlement_fee_is_not_invented(self) -> None:
        """Kalshi says fees "may apply" to sub-cent scalar settlement but publishes no
        formula, so this returns 0.0 rather than a plausible-looking guess. The trade log
        flags scalar trades so the omission is visible."""
        assert settlement_fee(count=100, is_scalar=True) == 0.0


class TestExecutionPrices:
    model = ExecutionModel(ExecutionConfig(slippage=0.0, snap_to_tick=False))

    def test_buying_yes_pays_the_ask(self) -> None:
        assert self.model.buy_price(Side.YES, yes_bid=0.40, yes_ask=0.45) == 0.45

    def test_selling_yes_receives_the_bid(self) -> None:
        assert self.model.sell_price(Side.YES, yes_bid=0.40, yes_ask=0.45) == 0.40

    def test_buying_no_pays_one_minus_the_yes_bid(self) -> None:
        """Short YES is long NO. A NO buyer lifts the NO ask, which is ``1 - yes_bid``;
        using ``1 - yes_ask`` instead would hand the strategy the spread for free."""
        assert self.model.buy_price(Side.NO, yes_bid=0.40, yes_ask=0.45) == pytest.approx(0.60)

    def test_selling_no_receives_one_minus_the_yes_ask(self) -> None:
        assert self.model.sell_price(Side.NO, yes_bid=0.40, yes_ask=0.45) == pytest.approx(0.55)

    def test_a_round_trip_costs_the_spread(self) -> None:
        """The basic sanity check: buy and immediately sell and you are down the spread."""
        bought = self.model.buy_price(Side.YES, yes_bid=0.40, yes_ask=0.45)
        sold = self.model.sell_price(Side.YES, yes_bid=0.40, yes_ask=0.45)
        assert bought - sold == pytest.approx(0.05)

    def test_slippage_widens_both_sides(self) -> None:
        slipping = ExecutionModel(ExecutionConfig(slippage=0.01, snap_to_tick=False))
        assert slipping.buy_price(Side.YES, yes_bid=0.40, yes_ask=0.45) > 0.45
        assert slipping.sell_price(Side.YES, yes_bid=0.40, yes_ask=0.45) < 0.40


class TestEntryGating:
    def test_wide_spread_blocks_entry(self) -> None:
        model = ExecutionModel(ExecutionConfig(max_spread=0.05))
        assert model.entry_blocked(yes_bid=0.20, yes_ask=0.80) == "spread_too_wide"

    def test_missing_quote_blocks_entry(self) -> None:
        model = ExecutionModel(ExecutionConfig(require_quote=True))
        assert model.entry_blocked(yes_bid=None, yes_ask=None) == "no_quote"

    def test_empty_book_blocks_entry(self) -> None:
        """Bid 0.00 against ask 1.00 is an empty book, not a 50-cent market. Every market
        emits one such bar after close, and its naive mid is a fake 0.50."""
        model = ExecutionModel(ExecutionConfig())
        assert model.entry_blocked(yes_bid=0.0, yes_ask=1.0) == "empty_book"

    def test_tight_quote_is_allowed(self) -> None:
        model = ExecutionModel(ExecutionConfig(max_spread=0.05))
        assert model.entry_blocked(yes_bid=0.40, yes_ask=0.42) is None


class TestFillSizing:
    def test_fill_is_capped_by_a_share_of_bar_volume(self) -> None:
        """Assuming a backtest can take an unbounded share of a bar's volume is the single
        most common way to manufacture returns that do not exist."""
        model = ExecutionModel(ExecutionConfig(max_volume_fraction=0.10))
        filled, reason = model.fillable(1_000_000, volume=1_000)
        assert filled == pytest.approx(100.0)
        assert reason == "volume_capped"

    def test_small_order_fills_completely(self) -> None:
        model = ExecutionModel(ExecutionConfig(max_volume_fraction=0.10))
        assert model.fillable(50, volume=10_000) == (50.0, "ok")

    def test_fills_are_floored_to_the_contract_granularity(self) -> None:
        """Contract counts are fixed-point with a 0.01 minimum, so a fill of 0.004 is not
        a real fill."""
        model = ExecutionModel(ExecutionConfig(max_volume_fraction=0.10))
        assert model.fillable(1.0, volume=0.04) == (0.0, "below_min_size")

    def test_zero_volume_bar_fills_nothing(self) -> None:
        model = ExecutionModel(ExecutionConfig(max_volume_fraction=0.10))
        assert model.fillable(100, volume=0.0) == (0.0, "no_volume")


class TestTickGrid:
    def test_reads_a_tapered_price_grid(self) -> None:
        """Real markets taper: penny ticks in the middle, finer at the extremes."""
        grid = TickGrid.from_json(
            '[{"start": "0.0100", "end": "0.0500", "step": "0.0001"},'
            ' {"start": "0.0500", "end": "0.9500", "step": "0.0100"}]'
        )
        assert grid.step_at(0.02) == pytest.approx(0.0001)
        assert grid.step_at(0.50) == pytest.approx(0.01)

    def test_snapping_rounds_against_the_trader(self) -> None:
        """Buys snap up and sells snap down, so tick rounding never flatters a result."""
        grid = TickGrid.from_json('[{"start": "0.0000", "end": "1.0000", "step": "0.0100"}]')
        assert grid.snap(0.434, direction="up") == pytest.approx(0.44)
        assert grid.snap(0.436, direction="down") == pytest.approx(0.43)

    def test_missing_grid_does_not_snap(self) -> None:
        grid = TickGrid.from_json(None)
        assert grid.snap(0.4321, direction="up") == pytest.approx(0.4321)

    def test_malformed_grid_is_tolerated(self) -> None:
        """A grid we cannot parse must not stop a backtest; not snapping is the safe
        fallback, since the alternative is inventing a tick size."""
        grid = TickGrid.from_json("{not json")
        assert math.isclose(grid.snap(0.4321, direction="up"), 0.4321)
