"""Hosted entry point of the Waze Retention Console (Streamlit Community Cloud).

Deploy this repository with ``app/hosted.py`` as the main file. On its first
start the app downloads the Waze data from Kaggle (checked against the pinned
checksum), trains the promoted model, and starts the churn API inside the
app's server (see ``dsm_project.console.hosted``). Then it runs the same six
pages as the local console (``app/main.py``).

To try the hosted path locally, from the repository root::

    uv run streamlit run app/hosted.py
"""

import os
import runpy
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]

try:
    import dsm_project  # noqa: F401
except ModuleNotFoundError:  # the host installed the dependencies only
    sys.path.insert(0, str(ROOT / "src"))

from dsm_project.console.context import ConsoleSetupError  # noqa: E402
from dsm_project.console.hosted import prepare  # noqa: E402

st.set_page_config(page_title="Waze Retention Console", page_icon="🚗", layout="wide")


@st.cache_resource(
    show_spinner=(
        "Starting up: downloading the Waze data from Kaggle, training the churn "
        "model, and starting its API. This takes about a minute, once."
    )
)
def _start() -> str:
    # Tests move the API port and the log; a deployment uses the defaults.
    return prepare(
        ROOT,
        log=os.environ.get("DSM_HOSTED_LOG", "artifacts/predictions.sqlite"),
        port=int(os.environ.get("DSM_HOSTED_API_PORT", "8000")),
    )


try:
    os.environ["DSM_API_URL"] = _start()
except ConsoleSetupError as error:
    st.error(f"**The app could not start.** {error.problem}")
    st.caption(error.fix)
    st.stop()

runpy.run_path(str(Path(__file__).with_name("main.py")), run_name="__main__")
