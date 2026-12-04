"""Record real Kalshi API responses as test fixtures.

Tests must never make live calls, so they replay these files instead. Re-run this script
deliberately (not in CI) when you want to refresh fixtures against the current API:

    .venv/bin/python scripts/record_fixtures.py

Each fixture is the verbatim JSON body, so a schema change shows up as a test failure
rather than as silently wrong data.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

from pmkt.kalshi import KalshiClient, KalshiConfig

FIXTURES = Path(__file__).resolve().parents[1] / "tests" / "fixtures"

# A settled, pre-cutoff, very liquid market: exercises the historical tier and the bare
# candlestick field names.
ARCHIVED = "KXBTC15M-26OCT041945-45"
ARCHIVED_SERIES = "KXBTC15M"
ARCHIVED_EVENT = "KXBTC15M-26OCT041945"
ARCHIVED_START, ARCHIVED_END = 1791153900, 1791157500
# A deep-history market: 404s on live, 200 on historical.
DEEP = "PRES-2024-DJT"


def write(name: str, payload: object) -> None:
    path = FIXTURES / f"{name}.json"
    path.write_text(json.dumps(payload, indent=1, sort_keys=True) + "\n")
    size = path.stat().st_size
    print(f"  wrote {path.relative_to(FIXTURES.parents[1])} ({size:,} bytes)")


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    FIXTURES.mkdir(parents=True, exist_ok=True)
    cfg = KalshiConfig(rate_limit_rps=2.0, rate_limit_burst=3.0)
    with KalshiClient(cfg) as c:
        write("cutoff", c.get("/historical/cutoff"))
        write("exchange_status", c.get("/exchange/status"))

        # Candlesticks: the same window from both tiers, to pin the field-name divergence.
        write(
            "candles_historical",
            c.get(
                f"/historical/markets/{ARCHIVED}/candlesticks",
                {"start_ts": ARCHIVED_START, "end_ts": ARCHIVED_END, "period_interval": 1},
            ),
        )
        write(
            "candles_live",
            c.get(
                f"/series/{ARCHIVED_SERIES}/markets/{ARCHIVED}/candlesticks",
                {"start_ts": ARCHIVED_START, "end_ts": ARCHIVED_END, "period_interval": 1},
            ),
        )
        write(
            "candles_batch",
            c.get(
                "/markets/candlesticks",
                {
                    "market_tickers": f"{ARCHIVED},KXBTC15M-26OCT041930-30",
                    "start_ts": ARCHIVED_START,
                    "end_ts": ARCHIVED_END,
                    "period_interval": 1,
                },
            ),
        )
        # The 400 that the 5,000-period cap produces.
        try:
            c.get(
                f"/historical/markets/{ARCHIVED}/candlesticks",
                {
                    "start_ts": ARCHIVED_END - 6000 * 60,
                    "end_ts": ARCHIVED_END,
                    "period_interval": 1,
                },
            )
        except Exception as exc:  # noqa: BLE001 - recording the error body is the point
            write("candles_over_cap_error", {"error_repr": str(exc)})

        write("market_settled", c.get(f"/historical/markets/{ARCHIVED}"))
        write("market_deep_history", c.get(f"/historical/markets/{DEEP}"))
        write("event", c.get(f"/events/{ARCHIVED_EVENT}", {"exclude_markets": True}))
        write("series_crypto", c.get("/series", {"category": "Crypto", "include_volume": True}))
        write("trades_historical", c.get("/historical/trades", {"ticker": ARCHIVED, "limit": 50}))
        write("trades_live", c.get("/markets/trades", {"ticker": ARCHIVED, "limit": 50}))
        write(
            "markets_open_combos",
            c.get("/markets", {"status": "open", "limit": 20}),
        )
        write(
            "historical_markets_series",
            c.get("/historical/markets", {"series_ticker": ARCHIVED_SERIES, "limit": 20}),
        )
        print(f"\nstats: {c.stats}")


if __name__ == "__main__":
    main()
