"""Chart builders, tested by asserting on figure structure rather than by looking.

This is the payoff for keeping them pure: no Streamlit runtime, no browser, no database.
The properties worth testing are the ones a glance at a rendered chart would not reveal —
that gaps are not connected, that the probability axis is pinned to [0, 1], that a thin
sweep cell is actually blanked.
"""

from __future__ import annotations

import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.lib import charts  # noqa: E402

START = datetime(2026, 10, 1, 12, 0, tzinfo=UTC)


@pytest.fixture
def bars() -> pl.DataFrame:
    n = 20
    return pl.DataFrame(
        {
            "end_period_ts": [START + timedelta(minutes=i) for i in range(n)],
            "yes_bid_close": [0.40 + 0.001 * i for i in range(n)],
            "yes_ask_close": [0.42 + 0.001 * i for i in range(n)],
            # A deliberate hole: no trade in the middle of the window.
            "price_close": [None if 5 <= i <= 8 else 0.41 + 0.001 * i for i in range(n)],
            "mid": [0.41 + 0.001 * i for i in range(n)],
            "spread": [0.02] * n,
            "volume": [1000.0] * n,
        }
    ).with_columns(pl.col("end_period_ts").dt.replace_time_zone("UTC"))


class TestPriceChart:
    def test_draws_the_requested_series(self, bars: pl.DataFrame) -> None:
        figure = charts.price_chart(bars, show=("bid", "ask"))
        names = {trace.name for trace in figure.data}
        assert names == {"YES bid", "YES ask"}

    def test_gaps_are_never_connected(self, bars: pl.DataFrame) -> None:
        """The single most important property here. ``connectgaps=True`` would draw a
        straight line across the missing minutes, implying prices nobody ever quoted."""
        figure = charts.price_chart(bars, show=("bid", "ask", "mid", "trade"))
        assert all(trace.connectgaps is False for trace in figure.data)

    def test_nulls_survive_into_the_trace(self, bars: pl.DataFrame) -> None:
        figure = charts.price_chart(bars, show=("trade",))
        assert None in list(figure.data[0].y)

    def test_probability_axis_is_pinned(self, bars: pl.DataFrame) -> None:
        """Fixed to [0, 1] so two markets are visually comparable and a flat market does not
        get auto-scaled into looking volatile."""
        figure = charts.price_chart(bars)
        assert tuple(figure.layout.yaxis.range) == (0, 1)

    def test_settlement_line_is_added(self, bars: pl.DataFrame) -> None:
        figure = charts.price_chart(bars, settlement=1.0)
        assert any(shape.type == "line" for shape in figure.layout.shapes)

    def test_overlays_are_drawn(self, bars: pl.DataFrame) -> None:
        frame = bars.with_columns(pl.col("mid").alias("bb_mid"))
        figure = charts.price_chart(frame, show=("mid",), overlays={"bb_mid": "Band"})
        assert "Band" in {trace.name for trace in figure.data}

    def test_missing_overlay_column_is_skipped(self, bars: pl.DataFrame) -> None:
        """A page may offer an overlay a strategy did not produce; that must not raise."""
        figure = charts.price_chart(bars, show=("mid",), overlays={"nope": "Missing"})
        assert "Missing" not in {trace.name for trace in figure.data}

    def test_empty_frame_explains_itself(self) -> None:
        """An empty panel with no explanation reads as a broken page."""
        figure = charts.price_chart(pl.DataFrame(), ticker="X")
        assert figure.layout.annotations
        assert "No bars" in figure.layout.annotations[0].text


class TestHeatmap:
    def _tidy(self) -> pl.DataFrame:
        return pl.DataFrame(
            {
                "x": [1, 2, 1, 2],
                "y": [10, 10, 20, 20],
                "metric": [5.0, -3.0, 100.0, 2.0],
                "trades": [50, 40, 3, 60],
            }
        )

    def test_is_centred_on_zero(self) -> None:
        """A diverging scale centred on zero: for PnL, the sign is the first thing to read.
        An auto-scaled sequential map would colour a small loss as 'low good'."""
        figure = charts.heatmap_chart(self._tidy(), x_label="x", y_label="y")
        assert figure.data[0].zmid == 0
        assert figure.data[0].zmin == -figure.data[0].zmax

    def test_thin_cells_are_blanked(self) -> None:
        """The cell with PnL 100 has only 3 trades. Showing it coloured would make noise the
        most eye-catching thing on the chart."""
        figure = charts.heatmap_chart(self._tidy(), x_label="x", y_label="y", min_trades=20)
        values = [v for row in figure.data[0].z for v in row]
        assert None in values
        assert 100.0 not in values

    def test_no_min_trades_keeps_every_cell(self) -> None:
        figure = charts.heatmap_chart(self._tidy(), x_label="x", y_label="y")
        values = [v for row in figure.data[0].z for v in row]
        assert 100.0 in values


class TestCalibrationChart:
    def test_includes_the_diagonal(self) -> None:
        frame = pl.DataFrame(
            {
                "bucket_mid": [0.25, 0.75],
                "n": [100, 200],
                "mean_implied": [0.25, 0.75],
                "realised_rate": [0.22, 0.78],
                "stderr": [0.04, 0.03],
            }
        )
        figure = charts.calibration_chart(frame)
        assert "Perfect calibration" in {trace.name for trace in figure.data}

    def test_sample_size_rides_along_for_the_hover(self) -> None:
        """``n`` must be visible per point: the Wald interval is unreliable for small
        buckets, so the sample size is the reader's only defence against over-reading."""
        frame = pl.DataFrame(
            {
                "bucket_mid": [0.5],
                "n": [7],
                "mean_implied": [0.5],
                "realised_rate": [1.0],
                "stderr": [0.0],
            }
        )
        figure = charts.calibration_chart(frame)
        observed = next(t for t in figure.data if t.name == "Observed")
        assert list(observed.customdata) == [7]

    def test_marker_size_is_clamped(self) -> None:
        """One huge bucket must not swamp the panel, and a tiny one must stay visible."""
        frame = pl.DataFrame(
            {
                "bucket_mid": [0.3, 0.7],
                "n": [1, 1_000_000],
                "mean_implied": [0.3, 0.7],
                "realised_rate": [0.3, 0.7],
                "stderr": [0.0, 0.0],
            }
        )
        figure = charts.calibration_chart(frame)
        sizes = next(t for t in figure.data if t.name == "Observed").marker.size
        assert min(sizes) >= 6.0
        assert max(sizes) <= 26.0


class TestOtherCharts:
    def test_breakdown_colours_by_sign(self) -> None:
        frame = pl.DataFrame(
            {"price_bucket": ["a", "b"], "net_pnl": [10.0, -4.0], "trades": [5, 7]}
        )
        figure = charts.breakdown_chart(frame, by="price_bucket")
        assert list(figure.data[0].marker.color) == [charts.TRADE, charts.ASK]

    def test_gap_chart_reports_no_gaps_rather_than_drawing_nothing(self) -> None:
        gaps = pl.DataFrame(
            {
                "end_period_ts": [START, START + timedelta(minutes=1)],
                "gap_minutes": [None, 1],
            }
        )
        figure = charts.gap_chart(gaps)
        assert "No gaps" in figure.layout.annotations[0].text

    def test_gap_chart_shows_real_holes(self) -> None:
        gaps = pl.DataFrame(
            {
                "end_period_ts": [START, START + timedelta(minutes=30)],
                "gap_minutes": [None, 30],
            }
        )
        figure = charts.gap_chart(gaps)
        assert list(figure.data[0].y) == [30]

    def test_multi_equity_skips_runs_without_trades(self) -> None:
        curve = pl.DataFrame({"ts": [START], "equity": [10_000.0]}).with_columns(
            pl.col("ts").dt.replace_time_zone("UTC")
        )
        figure = charts.multi_equity_chart({"with": curve, "without": pl.DataFrame()})
        assert {trace.name for trace in figure.data} == {"with"}

    def test_trade_markers_compose_onto_a_price_chart(self, bars: pl.DataFrame) -> None:
        figure = charts.price_chart(bars, show=("mid",))
        before = len(figure.data)
        trades = pl.DataFrame(
            {
                "entry_ts": [START],
                "entry_price": [0.42],
                "exit_ts": [START + timedelta(minutes=3)],
                "exit_price": [0.44],
            }
        ).with_columns(
            pl.col("entry_ts").dt.replace_time_zone("UTC"),
            pl.col("exit_ts").dt.replace_time_zone("UTC"),
        )
        composed = charts.trade_markers(figure, trades)
        assert len(composed.data) == before + 2

    def test_every_builder_handles_an_empty_frame(self) -> None:
        """No page should ever crash because a table happens to be empty."""
        empty = pl.DataFrame()
        for figure in (
            charts.price_chart(empty),
            charts.volume_chart(empty),
            charts.equity_chart(empty),
            charts.drawdown_chart(empty),
            charts.breakdown_chart(empty, by="x"),
            charts.concentration_chart(empty),
            charts.calibration_chart(empty),
            charts.gap_chart(empty),
            charts.heatmap_chart(empty, x_label="x", y_label="y"),
            charts.multi_equity_chart({}),
        ):
            assert figure.layout.annotations, "an empty chart must say why it is empty"
