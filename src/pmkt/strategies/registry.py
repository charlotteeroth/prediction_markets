"""Strategy registry, so YAML configs can name a strategy by string."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from pmkt.strategies.base import Strategy

REGISTRY: dict[str, type[Strategy]] = {}

#: Modules holding the built-in strategies. Strategies register themselves with the
#: ``@register`` decorator at import time, so a module nobody imported is a strategy nobody
#: can look up by name.
BUILTIN_MODULES = (
    "pmkt.strategies.bollinger",
    "pmkt.strategies.buy_and_hold",
)

_discovered = False


def discover() -> None:
    """Import the built-in strategy modules, once per process.

    Tracked by a flag rather than by testing whether ``REGISTRY`` is empty. Emptiness is
    the wrong signal: importing a *single* strategy module directly — as a notebook or a
    test naturally does — leaves the registry non-empty but incomplete, and an
    ``if not REGISTRY`` guard would then skip discovery forever and report every other
    strategy as unknown.

    Re-importing is cheap: Python caches modules, so repeat calls are a dict lookup.
    """
    global _discovered
    if _discovered:
        return
    _discovered = True
    for module in BUILTIN_MODULES:
        importlib.import_module(module)


def register(cls: type[Strategy]) -> type[Strategy]:
    """Class decorator adding a strategy to the registry under its ``name``."""
    key = cls.name
    if key in REGISTRY and REGISTRY[key] is not cls:
        raise ValueError(f"strategy name {key!r} is already registered to {REGISTRY[key]}")
    REGISTRY[key] = cls
    return cls


def get_strategy(name: str) -> type[Strategy]:
    """Look up a registered strategy by name, importing the built-ins on first use."""
    discover()
    try:
        return REGISTRY[name]
    except KeyError:
        raise KeyError(
            f"unknown strategy {name!r}; registered: {sorted(REGISTRY)}"
        ) from None


def available() -> list[str]:
    """Every registered strategy name."""
    discover()
    return sorted(REGISTRY)
