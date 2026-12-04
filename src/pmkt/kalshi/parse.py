"""Parsing helpers for Kalshi's fixed-point strings, timestamps and drifting schemas.

Three jobs, all of which the API makes harder than it looks:

1. **Fixed-point strings.** Prices arrive as dollar strings (``"0.5600"``) and contract
   counts as fixed-point strings (``"10.00"``). The integer-cent fields were removed.
   Responses can carry up to 6 decimal places on prices.

2. **Field-name drift between tiers.** The live candlestick endpoints use ``*_dollars`` /
   ``*_fp`` suffixes; the historical endpoint returns the *same values* under bare names
   (``open``, ``volume``, ``open_interest``). We normalise by shape, accepting either
   spelling, so cross-tier fallback is transparent. See docs/kalshi_api_notes.md §3.

3. **Omitted-vs-null.** Kalshi omits optional fields entirely rather than sending null.
   A missing key must read as ``None``; only a small required core may fail loudly.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from decimal import Decimal, InvalidOperation
from typing import Any

log = logging.getLogger(__name__)


class MissingRequiredField(ValueError):
    """A field we cannot proceed without was absent from an API response."""


def parse_decimal(value: Any) -> float | None:
    """Parse a Kalshi fixed-point string to float.

    Accepts dollar strings (``"0.5600"``) and contract-count strings (``"10.00"``).
    Returns ``None`` for ``None`` or empty string: Kalshi uses both for "no value".
    Goes through ``Decimal`` so the string is validated rather than silently mangled.
    """
    if value is None or value == "":
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        return float(Decimal(str(value)))
    except (InvalidOperation, ValueError) as exc:
        raise ValueError(f"not a valid fixed-point value: {value!r}") from exc


def parse_ts(value: Any) -> datetime | None:
    """Parse an ISO-8601 timestamp to a timezone-aware UTC datetime.

    Kalshi returns RFC3339 with ``Z`` and variable sub-second precision, e.g.
    ``"2026-10-04T23:45:07.362426Z"``. Note the ``/historical/cutoff`` endpoint returns
    ISO strings even though every timestamp *parameter* in the API is Unix seconds.
    """
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.astimezone(UTC) if value.tzinfo else value.replace(tzinfo=UTC)
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError as exc:
        raise ValueError(f"not a valid ISO-8601 timestamp: {value!r}") from exc
    return dt.astimezone(UTC) if dt.tzinfo else dt.replace(tzinfo=UTC)


def parse_epoch(value: Any) -> datetime | None:
    """Parse a Unix-seconds integer to a timezone-aware UTC datetime."""
    if value is None or value == "":
        return None
    return datetime.fromtimestamp(int(value), tz=UTC)


def to_epoch(dt: datetime) -> int:
    """Render a datetime as Unix seconds for use as a query parameter.

    Kalshi rejects millisecond values with 400, so this always truncates to seconds.
    """
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return int(dt.timestamp())


def pick(obj: Mapping[str, Any], *names: str) -> Any:
    """Return the first present key among ``names``, else ``None``.

    This is how the live/historical field-name divergence is absorbed: callers ask for
    ``pick(candle, "volume_fp", "volume")`` and get whichever the endpoint sent.
    An explicit ``None`` value counts as present.
    """
    for name in names:
        if name in obj:
            return obj[name]
    return None


def pick_decimal(obj: Mapping[str, Any], *names: str) -> float | None:
    """``pick`` followed by ``parse_decimal``."""
    return parse_decimal(pick(obj, *names))


def parse_ohlc(block: Mapping[str, Any] | None) -> dict[str, float | None]:
    """Normalise one OHLC sub-object from a candlestick.

    Handles both tiers' spellings and the extra fields the live tier adds. Sub-keys are
    *omitted* (not null) when there were no trades in the period, so every output key is
    nullable. ``min``/``max`` only exist on the live tier; ``mean`` is the VWAP and
    ``previous`` is the prior period's close.
    """
    block = block or {}
    out: dict[str, float | None] = {}
    for field in ("open", "high", "low", "close", "mean", "previous", "min", "max"):
        out[field] = pick_decimal(block, f"{field}_dollars", field)
    return out


def require(obj: Mapping[str, Any], required: Iterable[str], *, context: str) -> None:
    """Fail loudly when a required field is missing.

    Deliberately narrow: only the handful of fields without which a row is meaningless.
    Everything else is allowed to be absent, because Kalshi omits empty optional fields.
    """
    missing = [name for name in required if obj.get(name) in (None, "")]
    if missing:
        raise MissingRequiredField(f"{context}: missing required field(s) {missing}")


#: Process-level memo so a newly added API field warns once, not once per row.
_WARNED_UNKNOWN: set[str] = set()


def log_unknown_fields(obj: Mapping[str, Any], known: Iterable[str], *, context: str) -> list[str]:
    """Log fields we do not recognise instead of crashing on schema drift.

    Each unknown field is logged once per process per context, so a new API field produces
    one warning rather than one per row. Returns the unknown field names.
    """
    unknown = sorted(set(obj) - set(known))
    for name in unknown:
        key = f"{context}:{name}"
        if key not in _WARNED_UNKNOWN:
            _WARNED_UNKNOWN.add(key)
            log.warning("unknown field %r in %s (ignored; schema may have drifted)", name, context)
    return unknown
