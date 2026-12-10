"""Streamlit building blocks shared by every console page.

The visual language follows the original Waze dashboard: a centered title
with a one-line subtitle, a row of KPI tiles, and short plain-language notes
for product managers. Data and models are loaded once per session through
Streamlit's caches.
"""

from __future__ import annotations

import streamlit as st

from dsm_project.console.context import (
    ConsoleData,
    ConsolePaths,
    ConsoleSetupError,
    load_console_data,
)
from dsm_project.console.evidence import ModelEvidence, load_model_evidence
from dsm_project.console.monitoring import ChurnApi
from dsm_project.console.segment_map import SegmentMap, build_segment_map


def header(title: str, subtitle: str) -> None:
    """Centered page title and subtitle, followed by a divider."""

    st.markdown(
        f"""
        <h1 style="text-align: center; margin-bottom: 0;">{title}</h1>
        <p style="text-align: center; font-size: 1.05rem; margin-top: 0.35rem;">
            {subtitle}
        </p>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")


def kpi_row(tiles: list[tuple[str, str, str | None]]) -> None:
    """A row of metric tiles: ``(label, value, help)`` each."""

    for column, (label, value, help_text) in zip(
        st.columns(len(tiles)), tiles, strict=True
    ):
        with column:
            st.metric(label, value, help=help_text)


def pm_note(title: str, lines: list[str]) -> None:
    """A short bulleted note for product managers."""

    bullets = "\n".join(f"- {line}" for line in lines)
    st.markdown(f"**{title}**  \n{bullets}" if title else bullets)


def paths() -> ConsolePaths:
    """Input locations, from the environment or the defaults."""

    return ConsolePaths.from_environment()


@st.cache_resource(show_spinner="Loading users and the churn model...")
def _data(config: str, artifact: str) -> ConsoleData:
    return load_console_data(config, artifact)


def data() -> ConsoleData:
    """Load the console data once, or show how to fix setup and stop the page."""

    where = paths()
    try:
        return _data(str(where.config), str(where.artifact))
    except ConsoleSetupError as error:
        st.error(f"**Setup needed.** {error.problem}")
        st.code(error.fix, language="bash")
        st.stop()
        raise


@st.cache_resource(show_spinner="Placing users on the behavior map...")
def _segment_map(config: str, artifact: str) -> SegmentMap:
    loaded = _data(config, artifact)
    return build_segment_map(loaded.scorer.segmenter, loaded.development, loaded.test)


def segment_map() -> SegmentMap:
    """The segment map for the test users, built once per session."""

    where = paths()
    data()
    return _segment_map(str(where.config), str(where.artifact))


@st.cache_data(show_spinner=False)
def _evidence(path: str) -> ModelEvidence:
    return load_model_evidence(path)


def evidence() -> ModelEvidence | None:
    """The cross-family comparison, or ``None`` with a note if it is missing."""

    where = paths()
    try:
        return _evidence(str(where.evidence))
    except (FileNotFoundError, ValueError) as error:
        st.warning(
            f"The model comparison file could not be read ({error}). Rebuild it "
            "with `uv run python scripts/build_model_evidence.py`."
        )
        return None


@st.cache_data(ttl=15, show_spinner=False)
def _api_live(url: str) -> bool:
    return ChurnApi(url, timeout=2.0).is_available()


def api_status() -> bool:
    """Whether the churn API answers (checked at most every 15 seconds)."""

    return _api_live(paths().api_url)


def api() -> ChurnApi | None:
    """A client for the churn API if it answers, otherwise ``None``."""

    return ChurnApi(paths().api_url) if api_status() else None


def percent(value: float, digits: int = 1) -> str:
    """Format a share as a percentage, e.g. ``0.177`` as ``17.7%``."""

    return f"{value:.{digits}%}"


def money(value: float, digits: int = 2) -> str:
    """Format dollars with a sign for negatives, e.g. ``-$0.25``."""

    sign = "-" if value < 0 else ""
    return f"{sign}${abs(value):,.{digits}f}"
