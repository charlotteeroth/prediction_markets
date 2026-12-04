"""Fee models.

Fees are pluggable because Kalshi changes them. Swapping the assumption means passing a
different :class:`FeeModel`; nothing else in the engine changes.

⚠️ **Verification status.** The *multiplier* and *fee type* are pulled live from the API
per series (``series.fee_type``, ``series.fee_multiplier``, overridden by
``events.fee_type_override`` / ``fee_multiplier_override``) and are therefore
authoritative. The *base coefficient* is not: it is published only at
``kalshi.com/fee-schedule``, which returns 429 to every automated request (Cloudflare bot
protection, not a rate limit that waiting clears). So the coefficients below come from
secondary sources that agree with one another but are **not** the official document.

Treat absolute PnL as approximate until the coefficient is confirmed. Relative comparisons
between strategies at a fixed fee assumption remain valid. To correct it, change
``TAKER_COEFFICIENT`` / ``MAKER_COEFFICIENT`` here and update
``tests/test_fees.py::test_published_examples``.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from dataclasses import dataclass

#: Taker coefficient in ``fee = coefficient x C x P x (1 - P)``.
#: Source: Kalshi fee schedule as reported by secondary sources, effective 2026-07-07.
#: UNVERIFIED against the official PDF — see the module docstring.
TAKER_COEFFICIENT = 0.07

#: Maker coefficient, applied only on series whose ``fee_type`` includes maker fees.
#: Same provenance and caveat as above.
MAKER_COEFFICIENT = 0.0175

#: Fee types the API reports, and whether resting (maker) orders are charged.
MAKER_FEE_TYPES = frozenset({"quadratic_with_maker_fees", "quadratic_with_combo_maker_fees"})


def _ceil_to(value: float, granularity: float) -> float:
    """Round ``value`` up to a multiple of ``granularity``."""
    if granularity <= 0:
        return value
    return math.ceil(round(value / granularity, 9)) * granularity


class FeeModel(ABC):
    """Interface: cost in dollars for filling ``count`` contracts at ``price``."""

    @abstractmethod
    def fee(self, *, count: float, price: float, is_maker: bool = False) -> float:
        """Fee in dollars for one fill. Never negative."""

    def describe(self) -> str:
        return type(self).__name__


class NoFees(FeeModel):
    """Zero fees. Useful to isolate how much of a result is pure spread cost."""

    def fee(self, *, count: float, price: float, is_maker: bool = False) -> float:
        return 0.0


@dataclass(frozen=True)
class KalshiQuadraticFees(FeeModel):
    """Kalshi's quadratic fee schedule.

    Formula (effective 2026-07-07 per secondary sources; see module docstring)::

        taker fee = ceil( multiplier x 0.07   x C x P x (1 - P) )
        maker fee = ceil( multiplier x 0.0175 x C x P x (1 - P) )

    where ``C`` is the contract count (fractional down to 0.01 is permitted) and ``P`` is
    the fill price in dollars. The quadratic shape means fees peak at ``P = 0.50``
    (1.75c per contract at multiplier 1) and vanish near 0 and 1 — so a strategy trading
    cheap tails pays far less fee per contract than one trading even-money markets, which
    is why fee attribution is reported by price bucket.

    ``multiplier`` comes from the API per series, and **0 is a real value**: ``KXBTCY`` is
    genuinely fee-free. Maker fees apply only when ``fee_type`` is one of
    :data:`MAKER_FEE_TYPES`.

    ``round_to`` is the rounding granularity, up, and is deliberately configurable: the
    published schedule rounds the per-order fee up to the next **cent**, while Kalshi's
    "Fee Rounding" doc page describes the trade fee as rounded up to ``$0.000001`` with
    separate rounding fees and rebates restoring balance precision. Those are different
    models of the same charge. The default is the conservative (higher-fee) cent rounding;
    pass ``round_to=1e-6`` for the doc-page behaviour.
    """

    multiplier: float = 1.0
    fee_type: str = "quadratic"
    taker_coefficient: float = TAKER_COEFFICIENT
    maker_coefficient: float = MAKER_COEFFICIENT
    round_to: float = 0.01

    @classmethod
    def for_market(
        cls,
        *,
        fee_type: str | None,
        fee_multiplier: float | None,
        round_to: float = 0.01,
    ) -> KalshiQuadraticFees:
        """Build from the API's own fee fields for a market.

        A ``None`` multiplier means we have no metadata, which is not the same as zero;
        it falls back to 1.0 so costs are not silently understated.
        """
        return cls(
            multiplier=1.0 if fee_multiplier is None else float(fee_multiplier),
            fee_type=fee_type or "quadratic",
            round_to=round_to,
        )

    @property
    def charges_maker_fees(self) -> bool:
        return self.fee_type in MAKER_FEE_TYPES

    def fee(self, *, count: float, price: float, is_maker: bool = False) -> float:
        if count <= 0 or self.multiplier == 0:
            return 0.0
        if is_maker and not self.charges_maker_fees:
            return 0.0
        coefficient = self.maker_coefficient if is_maker else self.taker_coefficient
        raw = self.multiplier * coefficient * count * price * (1.0 - price)
        return max(0.0, _ceil_to(raw, self.round_to))

    def describe(self) -> str:
        coeff = self.taker_coefficient
        return (
            f"KalshiQuadraticFees(type={self.fee_type}, multiplier={self.multiplier}, "
            f"taker={coeff}, maker={'on' if self.charges_maker_fees else 'off'}, "
            f"round_to={self.round_to})"
        )


@dataclass(frozen=True)
class PerContractFees(FeeModel):
    """Flat fee per contract. A simple stress-test alternative.

    Useful for asking "would this strategy survive a flat 1c per contract?", which is a
    harsher assumption than the quadratic schedule everywhere except near P = 0.50.
    """

    cents_per_contract: float = 1.0
    round_to: float = 0.01

    def fee(self, *, count: float, price: float, is_maker: bool = False) -> float:
        if count <= 0:
            return 0.0
        return max(0.0, _ceil_to(count * self.cents_per_contract / 100.0, self.round_to))

    def describe(self) -> str:
        return f"PerContractFees({self.cents_per_contract}c/contract)"


def settlement_fee(*, count: float, is_scalar: bool = False) -> float:
    """Fee charged at settlement.

    Zero for a plain yes/no determination. Kalshi notes fees "may apply for sub-cent scalar
    settlement", but publishes no formula, so scalar markets return 0.0 here and are
    flagged in the trade log instead of being silently charged a made-up amount.
    """
    _ = count, is_scalar
    return 0.0
