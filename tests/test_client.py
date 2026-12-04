"""HTTP client behaviour, served entirely from recorded fixtures via respx.

No test here touches the network. That is a correctness requirement as much as a speed one:
the public endpoints are unauthenticated and share one IP budget, so a test suite that made
live calls would both flake and spend the budget a real pull needs.
"""

from __future__ import annotations

import httpx
import pytest
import respx

from pmkt.kalshi.client import KalshiAPIError, KalshiClient, NotFoundError
from pmkt.kalshi.config import KalshiConfig
from pmkt.kalshi.ratelimit import TokenBucket, backoff_delay

BASE = "https://api.elections.kalshi.com/trade-api/v2"


@pytest.fixture
def config() -> KalshiConfig:
    # A fast bucket and short backoff: these tests exercise retry *logic*, not waiting.
    return KalshiConfig(
        base_url=BASE,
        rate_limit_rps=1000.0,
        rate_limit_burst=1000.0,
        max_retries=4,
        backoff_base_s=0.0,
        backoff_max_s=0.0,
    )


@pytest.fixture
def client(config: KalshiConfig) -> KalshiClient:
    with KalshiClient(config) as c:
        yield c


class TestRetries:
    @respx.mock
    def test_retries_a_429_then_succeeds(self, client: KalshiClient) -> None:
        """The exact behaviour the unauthenticated pull depends on: 429s are routine on a
        shared egress IP, and a pull that gave up on one would never finish."""
        route = respx.get(f"{BASE}/exchange/status").mock(
            side_effect=[
                httpx.Response(429),
                httpx.Response(200, json={"trading_active": True}),
            ]
        )
        assert client.get("/exchange/status") == {"trading_active": True}
        assert route.call_count == 2
        assert client.stats["rate_limited"] == 1
        assert client.stats["retries"] == 1

    @respx.mock
    @pytest.mark.parametrize("status", [500, 502, 503, 504])
    def test_retries_server_errors(self, client: KalshiClient, status: int) -> None:
        route = respx.get(f"{BASE}/exchange/status").mock(
            side_effect=[httpx.Response(status), httpx.Response(200, json={"ok": True})]
        )
        assert client.get("/exchange/status") == {"ok": True}
        assert route.call_count == 2

    @respx.mock
    def test_does_not_retry_a_400(self, client: KalshiClient) -> None:
        """A 400 is a request we built wrongly. Retrying it burns budget to get the same
        answer, so it must fail immediately and loudly."""
        route = respx.get(f"{BASE}/exchange/status").mock(
            return_value=httpx.Response(400, json={"error": {"message": "bad param"}})
        )
        with pytest.raises(KalshiAPIError):
            client.get("/exchange/status")
        assert route.call_count == 1

    @respx.mock
    def test_404_raises_not_found_so_callers_can_fall_back(
        self, client: KalshiClient
    ) -> None:
        """Distinct from other 4xx on purpose: deep history 404s on the live endpoint, and
        the caller's response is to retry on the historical one. A generic error would make
        that fallback impossible to express."""
        respx.get(f"{BASE}/markets/NOPE").mock(return_value=httpx.Response(404))
        with pytest.raises(NotFoundError):
            client.get("/markets/NOPE")

    @respx.mock
    def test_gives_up_after_max_retries(self, client: KalshiClient) -> None:
        route = respx.get(f"{BASE}/exchange/status").mock(return_value=httpx.Response(503))
        with pytest.raises(KalshiAPIError):
            client.get("/exchange/status")
        assert route.call_count == client.config.max_retries + 1


class TestPagination:
    @respx.mock
    def test_follows_cursors_to_the_end(self, client: KalshiClient) -> None:
        respx.get(f"{BASE}/series").mock(
            side_effect=[
                httpx.Response(200, json={"series": [{"ticker": "A"}], "cursor": "c1"}),
                httpx.Response(200, json={"series": [{"ticker": "B"}], "cursor": "c2"}),
                httpx.Response(200, json={"series": [{"ticker": "C"}], "cursor": ""}),
            ]
        )
        records = list(client.paginate("/series", key="series"))
        assert [r["ticker"] for r in records] == ["A", "B", "C"]

    @respx.mock
    def test_stops_on_a_repeated_cursor(self, client: KalshiClient) -> None:
        """Kalshi silently restarts from page one when a cursor cannot be decoded, so a
        naive follower loops forever, re-fetching page one until the budget is gone."""
        respx.get(f"{BASE}/series").mock(
            return_value=httpx.Response(
                200, json={"series": [{"ticker": "A"}], "cursor": "same"}
            )
        )
        records = list(client.paginate("/series", key="series"))
        assert [r["ticker"] for r in records] == ["A", "A"]

    @respx.mock
    def test_stops_on_an_empty_page(self, client: KalshiClient) -> None:
        respx.get(f"{BASE}/series").mock(
            side_effect=[
                httpx.Response(200, json={"series": [{"ticker": "A"}], "cursor": "c1"}),
                httpx.Response(200, json={"series": [], "cursor": "c2"}),
            ]
        )
        assert len(list(client.paginate("/series", key="series"))) == 1

    @respx.mock
    def test_respects_max_pages(self, client: KalshiClient) -> None:
        # Distinct cursors per page, or the repeated-cursor loop guard stops the walk
        # before max_pages is ever reached.
        counter = iter(range(100))
        respx.get(f"{BASE}/events").mock(
            side_effect=lambda request: httpx.Response(
                200,
                json={"events": [{"event_ticker": "E"}], "cursor": f"c{next(counter)}"},
            )
        )
        records = list(client.paginate("/events", key="events", max_pages=3))
        assert len(records) == 3


class TestParameterRendering:
    @respx.mock
    def test_booleans_render_as_lowercase_strings(self, client: KalshiClient) -> None:
        """Python's ``str(True)`` is ``"True"``, which the API rejects."""
        route = respx.get(f"{BASE}/series").mock(
            return_value=httpx.Response(200, json={"series": []})
        )
        client.get("/series", {"include_product_metadata": True})
        assert "include_product_metadata=true" in str(route.calls[0].request.url)

    @respx.mock
    def test_none_parameters_are_dropped(self, client: KalshiClient) -> None:
        route = respx.get(f"{BASE}/series").mock(
            return_value=httpx.Response(200, json={"series": []})
        )
        client.get("/series", {"category": None, "limit": 10})
        url = str(route.calls[0].request.url)
        assert "category" not in url
        assert "limit=10" in url


class TestTokenBucket:
    def test_burst_is_served_without_waiting(self) -> None:
        clock = [0.0]
        bucket = TokenBucket(
            rate=1.0, capacity=5.0, monotonic=lambda: clock[0], sleep=lambda s: None
        )
        assert sum(bucket.acquire() for _ in range(5)) == 0.0

    def test_waits_once_the_burst_is_spent(self) -> None:
        clock = [0.0]

        def sleep(seconds: float) -> None:
            clock[0] += seconds

        bucket = TokenBucket(rate=2.0, capacity=2.0, monotonic=lambda: clock[0], sleep=sleep)
        bucket.acquire()
        bucket.acquire()
        assert bucket.acquire() == pytest.approx(0.5)

    def test_refills_over_time(self) -> None:
        clock = [0.0]
        bucket = TokenBucket(
            rate=10.0, capacity=10.0, monotonic=lambda: clock[0], sleep=lambda s: None
        )
        bucket.acquire(10)
        clock[0] += 0.5
        assert bucket.tokens == pytest.approx(5.0)

    def test_refill_is_capped_at_capacity(self) -> None:
        """An idle client must not accumulate an unbounded burst and then dump it.

        That is precisely the pattern that earns a 429 on a shared IP.
        """
        clock = [0.0]
        bucket = TokenBucket(
            rate=10.0, capacity=5.0, monotonic=lambda: clock[0], sleep=lambda s: None
        )
        clock[0] += 3600
        assert bucket.tokens == pytest.approx(5.0)

    def test_penalise_drains_without_a_request(self) -> None:
        """Called after a 429 so the next request waits instead of retrying immediately."""
        clock = [0.0]
        bucket = TokenBucket(
            rate=1.0, capacity=10.0, monotonic=lambda: clock[0], sleep=lambda s: None
        )
        bucket.penalise(10.0)
        assert bucket.tokens == pytest.approx(0.0)
        assert bucket.penalise(99.0) is None  # Never drains below zero.
        assert bucket.tokens == pytest.approx(0.0)

    def test_cannot_acquire_more_than_capacity(self) -> None:
        bucket = TokenBucket(rate=1.0, capacity=5.0)
        with pytest.raises(ValueError, match="cannot acquire"):
            bucket.acquire(6)


class TestBackoff:
    def test_delay_grows_exponentially(self) -> None:
        delays = [backoff_delay(i, base=1.0, jitter=0.0) for i in range(5)]
        assert delays == [1.0, 2.0, 4.0, 8.0, 16.0]

    def test_delay_is_capped(self) -> None:
        assert backoff_delay(20, base=1.0, cap=60.0, jitter=0.0) == 60.0

    def test_jitter_stays_within_bounds(self) -> None:
        """Jitter matters because several workers sharing one IP budget would otherwise
        retry in lockstep and re-trigger the same 429 together."""
        for value in (0.0, 0.5, 1.0):
            delay = backoff_delay(3, base=1.0, jitter=0.3, rng=lambda v=value: v)
            assert 8.0 * 0.7 <= delay <= 8.0 * 1.3

    def test_negative_attempt_raises(self) -> None:
        with pytest.raises(ValueError):
            backoff_delay(-1)
