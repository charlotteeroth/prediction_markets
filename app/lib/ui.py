"""Small Streamlit helpers shared across pages."""

from __future__ import annotations

from typing import Any

import polars as pl
import streamlit as st

#: Resolutions offered in the resolution picker. 1/60/1440 are served by the API; the rest
#: are aggregated in SQL, since Kalshi serves no 5m or 15m candles.
RESOLUTIONS: dict[str, tuple[int, int | None]] = {
    "1m": (1, None),
    "5m": (1, 5),
    "15m": (1, 15),
    "1h": (60, None),
    "1d": (1440, None),
}

GUARD_COLOURS = {"pass": "green", "fail": "red", "inconclusive": "orange", "not run": "gray"}


def page_header(title: str, description: str) -> None:
    st.title(title)
    st.caption(description)


def guard_badge(verdict: str) -> str:
    """Markdown badge for a lookahead-guard verdict.

    ``inconclusive`` is coloured as a warning rather than a success on purpose: it means the
    guard proved nothing, which is not the same as proving the strategy clean.
    """
    colour = GUARD_COLOURS.get(verdict, "gray")
    return f":{colour}[**{verdict}**]"


def metric_row(metrics: dict[str, Any], keys: list[tuple[str, str, str]]) -> None:
    """Render a row of ``st.metric`` tiles from ``(key, label, format)`` triples."""
    columns = st.columns(len(keys))
    for column, (key, label, fmt) in zip(columns, keys, strict=True):
        value = metrics.get(key)
        if value is None:
            column.metric(label, "—")
            continue
        try:
            column.metric(label, format(value, fmt))
        except (TypeError, ValueError):
            column.metric(label, str(value))


def show_table(frame: pl.DataFrame, *, height: int | None = None, **kwargs: Any) -> None:
    """Render a polars frame as a sortable table.

    Converted to pandas because Streamlit's column sorting and formatting are built around
    it; the conversion is at the display boundary only, so nothing upstream deals in pandas.
    """
    if frame.is_empty():
        st.info("Nothing to show.")
        return
    # height is omitted rather than passed as None: Streamlit >=1.68 rejects an explicit
    # None, so the default has to be expressed by absence.
    if height is not None:
        kwargs["height"] = height
    st.dataframe(frame.to_pandas(), use_container_width=True, **kwargs)


def no_data_notice(what: str, command: str) -> None:
    """Tell the user what to run, rather than showing an unexplained empty page."""
    st.warning(f"No {what} found yet.")
    st.code(command, language="bash")
