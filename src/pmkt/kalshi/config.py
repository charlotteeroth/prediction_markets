"""Configuration for the Kalshi client. Secrets come from the environment, never the repo."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional; config works without it
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

DEFAULT_BASE_URL = "https://external-api.kalshi.com/trade-api/v2"

#: Maximum candlestick periods the API will serve in one request. Verified empirically:
#: 5000 returns 200, 6000 returns 400 with
#: ``"requested time range with candlesticks: 6000.000000, max candlesticks: 5000"``.
MAX_CANDLES_PER_REQUEST = 5000

#: Batch candlestick endpoint caps: 100 tickers and 10,000 total periods per request.
MAX_BATCH_TICKERS = 100
MAX_BATCH_CANDLE_PERIODS = 10_000

#: Page-size ceilings. Events is 200, not 1000 — a documented asymmetry.
MAX_PAGE_LIMIT = 1000
MAX_EVENTS_PAGE_LIMIT = 200

#: Valid candlestick intervals in minutes.
VALID_INTERVALS = (1, 60, 1440)


@dataclass(frozen=True)
class KalshiConfig:
    """Client settings.

    Rate-limit defaults are deliberately conservative. Public market data requires no
    credentials, so our requests are billed to an **unauthenticated per-IP budget** that
    Kalshi does not publish and that is shared with any other traffic from the same
    egress IP. We observed 429s within the first few requests, so ``rate_limit_rps``
    defaults low rather than to the ~20 rps an authenticated Basic tier would allow.
    """

    base_url: str = DEFAULT_BASE_URL
    #: Sustained request rate (requests/second) across all endpoints.
    rate_limit_rps: float = 3.0
    #: Token-bucket capacity, i.e. how large a burst is allowed after idling.
    rate_limit_burst: float = 5.0
    timeout_s: float = 30.0
    connect_timeout_s: float = 10.0
    max_retries: int = 6
    #: First backoff interval; doubles per attempt with jitter.
    backoff_base_s: float = 1.0
    backoff_max_s: float = 60.0
    user_agent: str = "pmkt-research/0.1 (+https://github.com/)"

    #: Optional, unused for public market data. Present so authenticated use is a
    #: config change rather than a rewrite.
    api_key_id: str | None = None
    private_key_path: Path | None = None

    extra_headers: dict[str, str] = field(default_factory=dict)

    @classmethod
    def from_env(cls, **overrides: object) -> KalshiConfig:
        """Build config from environment variables, with explicit overrides winning."""
        env: dict[str, object] = {
            "base_url": os.getenv("KALSHI_BASE_URL", DEFAULT_BASE_URL),
            "api_key_id": os.getenv("KALSHI_API_KEY_ID") or None,
        }
        key_path = os.getenv("KALSHI_PRIVATE_KEY_PATH")
        if key_path:
            env["private_key_path"] = Path(key_path)
        rps = os.getenv("KALSHI_RATE_LIMIT_RPS")
        if rps:
            env["rate_limit_rps"] = float(rps)
        env.update(overrides)
        return cls(**env)  # type: ignore[arg-type]

    @property
    def is_authenticated(self) -> bool:
        return bool(self.api_key_id and self.private_key_path)
