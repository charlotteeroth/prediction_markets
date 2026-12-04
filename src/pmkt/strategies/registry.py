"""Strategy registry, so YAML configs can name a strategy by string."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pmkt.strategies.base import Strategy

REGISTRY: dict[str, type[Strategy]] = {}


def register(cls: type[Strategy]) -> type[Strategy]:
    """Class decorator adding a strategy to the registry under its ``name``."""
    key = cls.name
    if key in REGISTRY and REGISTRY[key] is not cls:
        raise ValueError(f"strategy name {key!r} is already registered to {REGISTRY[key]}")
    REGISTRY[key] = cls
    return cls


def get_strategy(name: str) -> type[Strategy]:
    """Look up a registered strategy, importing the built-ins on first use."""
    if not REGISTRY:
        import pmkt.strategies.bollinger  # noqa: F401
        import pmkt.strategies.buy_and_hold  # noqa: F401
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown strategy {name!r}; registered: {sorted(REGISTRY)}"
        ) from None


def available() -> list[str]:
    if not REGISTRY:
        import pmkt.strategies.bollinger  # noqa: F401
        import pmkt.strategies.buy_and_hold  # noqa: F401
    return sorted(REGISTRY)
