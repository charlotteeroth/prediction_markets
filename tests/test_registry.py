"""Strategy lookup by name, including the partial-import trap."""

from __future__ import annotations

import pytest

from pmkt.strategies import registry


@pytest.fixture(autouse=True)
def _fresh_registry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reset discovery state so each test sees a cold process."""
    monkeypatch.setattr(registry, "_discovered", False)


def test_lookup_finds_all_builtins() -> None:
    assert set(registry.available()) >= {
        "bollinger_mean_reversion",
        "bollinger_breakout",
        "buy_and_hold",
    }


def test_partially_populated_registry_still_discovers_the_rest(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A strategy imported directly must not hide the others.

    Regression test. Discovery was previously guarded by ``if not REGISTRY``, so importing
    one strategy module — which a notebook or a test does without thinking — made the
    registry non-empty, skipped discovery permanently, and reported every other strategy as
    unknown. Simulated here by pre-seeding the registry before any lookup.
    """
    import pmkt.strategies.buy_and_hold  # noqa: F401

    assert registry.REGISTRY, "importing a strategy module should register it"
    assert registry.get_strategy("bollinger_breakout") is not None


def test_unknown_name_lists_what_is_available() -> None:
    with pytest.raises(KeyError, match="unknown strategy"):
        registry.get_strategy("no_such_strategy")


def test_duplicate_name_is_rejected() -> None:
    """Two strategies sharing a name would make a config silently ambiguous."""
    from pmkt.strategies.bollinger import BollingerMeanReversion

    class Clashing(BollingerMeanReversion):
        name = "bollinger_mean_reversion"

    with pytest.raises(ValueError, match="already registered"):
        registry.register(Clashing)


def test_re_registering_the_same_class_is_allowed() -> None:
    """Idempotent, so a module imported twice under different paths does not explode."""
    from pmkt.strategies.bollinger import BollingerMeanReversion

    assert registry.register(BollingerMeanReversion) is BollingerMeanReversion
