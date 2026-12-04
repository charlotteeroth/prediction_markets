"""Shared fixtures. Every payload here is a **recorded real response** — no live calls.

The JSON files under ``tests/fixtures/`` were captured by ``scripts/record_fixtures.py``
against the real API. That matters more than it sounds: several of the behaviours these
tests pin down (the live/historical field-name divergence, fractional contract counts, the
mutually-exclusive filter rule) are not in the published spec and were found only by
looking at actual responses.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pytest

from pmkt.kalshi.cutoff import Cutoff

FIXTURE_DIR = Path(__file__).parent / "fixtures"


def load_fixture(name: str) -> Any:
    """Read a recorded response by name, without the ``.json``."""
    return json.loads((FIXTURE_DIR / f"{name}.json").read_text())


@pytest.fixture
def fixture() -> Any:
    return load_fixture


@pytest.fixture
def cutoff_payload() -> dict[str, Any]:
    return load_fixture("cutoff")


@pytest.fixture
def cutoff(cutoff_payload: dict[str, Any]) -> Cutoff:
    return Cutoff.from_response(
        cutoff_payload, fetched_at=datetime(2026, 11, 20, tzinfo=UTC)
    )


@pytest.fixture
def candles_historical() -> dict[str, Any]:
    return load_fixture("candles_historical")


@pytest.fixture
def candles_live() -> dict[str, Any]:
    return load_fixture("candles_live")


@pytest.fixture
def settled_market() -> dict[str, Any]:
    return load_fixture("market_settled")["market"]


@pytest.fixture
def trades_historical() -> list[dict[str, Any]]:
    return load_fixture("trades_historical")["trades"]
