"""Token-bucket rate limiter and backoff policy.

Kalshi meters requests with a token bucket that refills continuously, so a token bucket
on our side is the matching shape: it permits a burst after idle time and then settles to
the sustained rate.

We cannot steer off response headers. Market-data responses are ``cache-control: public``
and the docs state such responses carry none of the ``X-RateLimit-*`` headers; a live
``/historical/cutoff`` call confirmed zero rate-limit headers. So the limiter is
open-loop, with 429 handling as the only feedback signal.
"""

from __future__ import annotations

import logging
import random
import threading
import time

log = logging.getLogger(__name__)


class TokenBucket:
    """Thread-safe token bucket.

    ``rate`` tokens are added per second up to ``capacity``. ``acquire`` blocks until a
    token is available. One token == one request; we do not model Kalshi's per-endpoint
    token *costs* because public market-data responses never report them.
    """

    def __init__(self, rate: float, capacity: float, *, monotonic=time.monotonic, sleep=time.sleep):
        if rate <= 0:
            raise ValueError("rate must be positive")
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.rate = rate
        self.capacity = capacity
        self._tokens = capacity
        self._monotonic = monotonic
        self._sleep = sleep
        self._last = monotonic()
        self._lock = threading.Lock()

    def _refill_locked(self) -> None:
        now = self._monotonic()
        elapsed = now - self._last
        if elapsed > 0:
            self._tokens = min(self.capacity, self._tokens + elapsed * self.rate)
            self._last = now

    @property
    def tokens(self) -> float:
        with self._lock:
            self._refill_locked()
            return self._tokens

    def acquire(self, tokens: float = 1.0) -> float:
        """Block until ``tokens`` are available. Returns seconds spent waiting."""
        if tokens > self.capacity:
            raise ValueError(f"cannot acquire {tokens} tokens from a bucket of {self.capacity}")
        waited = 0.0
        while True:
            with self._lock:
                self._refill_locked()
                if self._tokens >= tokens:
                    self._tokens -= tokens
                    return waited
                deficit = tokens - self._tokens
                wait = deficit / self.rate
            self._sleep(wait)
            waited += wait

    def penalise(self, tokens: float) -> None:
        """Drain tokens without issuing a request — used after a 429."""
        with self._lock:
            self._refill_locked()
            self._tokens = max(0.0, self._tokens - tokens)


def backoff_delay(
    attempt: int, *, base: float = 1.0, cap: float = 60.0, jitter: float = 0.3, rng=random.random
) -> float:
    """Exponential backoff with jitter for attempt number ``attempt`` (0-based).

    Kalshi's 429 carries no ``Retry-After`` and imposes no cooldown — the bucket simply
    refills — so plain exponential backoff with jitter is appropriate. Jitter matters
    because several workers sharing one IP budget would otherwise retry in lockstep.
    """
    if attempt < 0:
        raise ValueError("attempt must be >= 0")
    delay = min(cap, base * (2**attempt))
    return delay * (1.0 + jitter * (2.0 * rng() - 1.0))
