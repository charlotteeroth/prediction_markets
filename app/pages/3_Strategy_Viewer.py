"""Strategy Viewer: run a strategy on one market and see exactly what it did."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from app.lib import charts, db, ui  # noqa: E402
from pmkt.backtest.engine import BacktestEngine, EngineConfig  # noqa: E402
from pmkt.backtest.execution import ExecutionConfig  # noqa: E402
from pmkt.backtest.fees import KalshiQuadraticFees, NoFees  # noqa: E402
from pmkt.backtest.metrics import trades_to_frame  # noqa: E402
from pmkt.data.loader import DataLoader  # noqa: E402
from pmkt.strategies.registry import available, get_strategy  # noqa: E402

st.set_page_config(page_title="Strategy Viewer", page_icon="🎯", layout="wide")
ui.page_header(
    "Strategy Viewer",
    "Run one strategy on one market and inspect its features, entries, exits and PnL. "
    "The same engine the CLI uses, so what you see here is what a run would do.",
)


@st.cache_resource
def _loader() -> DataLoader:
    return DataLoader("data")


tickers = db.tickers_with_candles(1)
if not tickers:
    ui.no_data_notice("candles", "kalshi-pull candles --universe smoke_test --interval 1")
    st.stop()

with st.sidebar:
    st.header("Strategy")
    name = st.selectbox("Strategy", available())
    strategy_cls = get_strategy(name)
    defaults = strategy_cls.params_class()

    params: dict[str, object] = {}
    for key, value in sorted(defaults.to_dict().items()):
        if isinstance(value, bool):
            params[key] = st.checkbox(key, value=value)
        elif isinstance(value, int) and not isinstance(value, bool):
            params[key] = st.number_input(key, value=int(value), step=1)
        elif isinstance(value, float):
            params[key] = st.number_input(key, value=float(value), step=0.01, format="%.4f")
        elif value is None:
            # A None default is an optional threshold; leaving the box empty keeps it off.
            raw = st.text_input(f"{key} (blank = off)", value="")
            params[key] = float(raw) if raw.strip() else None
        else:
            params[key] = st.text_input(key, value=str(value))

    st.header("Costs")
    charge_fees = st.checkbox("Charge fees", value=True)
    slippage = st.number_input("Slippage", value=0.0, step=0.001, format="%.4f")
    max_spread = st.number_input("Max entry spread", value=0.05, step=0.01, format="%.3f")

ticker = st.selectbox("Market", tickers)

engine = BacktestEngine(
    strategy_cls(params),
    config=EngineConfig(),
    execution=ExecutionConfig(slippage=slippage, max_spread=max_spread),
    fee_model=KalshiQuadraticFees() if charge_fees else NoFees(),
)

market = _loader().get_market(ticker, interval=1, price_basis=strategy_cls.price_basis)
if len(market) < 2:
    st.warning(f"{ticker} has fewer than 2 usable bars.")
    st.stop()

# prepare() is what the engine itself calls, so the overlays shown are exactly the features
# the strategy saw — not a reimplementation that could drift from it.
prepared = engine.strategy.prepare(market)
result = engine.run_market(market)
trades = trades_to_frame(result.trades)

ui.metric_row(
    {
        "net": result.net_pnl,
        "gross": result.gross_pnl,
        "fees": result.fees,
        "n": len(result.trades),
    },
    [
        ("net", "Net PnL", ",.2f"),
        ("gross", "Gross PnL", ",.2f"),
        ("fees", "Fees", ",.2f"),
        ("n", "Trades", ",d"),
    ],
)
if result.error:
    st.error(result.error)
if result.blocked:
    st.caption(
        "Blocked actions: "
        + ", ".join(f"`{k}` × {v}" for k, v in sorted(result.blocked.items()))
    )

overlay_candidates = [
    c for c in prepared.columns
    if c.startswith(("bb_", "sma", "ema", "zscore", "log_odds")) and c != "bb_pct"
]
overlays = st.multiselect(
    "Feature overlays",
    overlay_candidates,
    default=[c for c in ("bb_lower", "bb_mid", "bb_upper") if c in overlay_candidates],
)

# A feature that is entirely null draws nothing, which looks identical to a feature that was
# never requested. On these short-dated markets that is the common case -- a 20-bar window
# never warms up on a 15-bar market -- so say so rather than showing a silently empty overlay.
empty_overlays = [c for c in overlays if prepared[c].null_count() == prepared.height]
if empty_overlays:
    st.warning(
        f"`{'`, `'.join(empty_overlays)}` is null for every bar, so it draws nothing. "
        f"This market has {prepared.height} bars; a rolling window longer than that never "
        "warms up. Reduce `window` in the sidebar.",
        icon="⚠️",
    )

figure = charts.price_chart(
    prepared,
    ticker=ticker,
    show=("bid", "ask", "mid"),
    settlement=market.settled_payout,
    close_time=market.close_time,
    overlays={c: c for c in overlays},
)
st.plotly_chart(charts.trade_markers(figure, trades), use_container_width=True)
st.plotly_chart(charts.volume_chart(prepared), use_container_width=True)

if result.equity is not None and not result.equity.is_empty():
    st.subheader("Position and equity through the market's life")
    st.plotly_chart(charts.equity_chart(result.equity), use_container_width=True)

st.subheader("Trade log")
if trades.is_empty():
    st.info(
        "This strategy took no trades on this market. Try loosening `max_entry_spread`, "
        "lowering `sigma`, or shortening `window` — a 20-bar window never warms up on a "
        "15-bar market."
    )
else:
    ui.show_table(
        trades.select(
            [
                c
                for c in (
                    "side", "contracts", "entry_ts", "entry_price", "exit_ts", "exit_price",
                    "gross_pnl", "fees", "net_pnl", "exit_reason", "holding_minutes",
                    "entry_spread", "settled",
                )
                if c in trades.columns
            ]
        )
    )

with st.expander("Prepared features"):
    ui.show_table(prepared.tail(300), height=360)

with st.expander("Strategy description"):
    st.json(engine.strategy.describe())
    st.markdown(f"```\n{strategy_cls.__doc__ or 'No docstring.'}\n```")
