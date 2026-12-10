"""Waze Retention Console: the Streamlit front end of the churn project.

Run it from the repository root, together with the churn API::

    uv run python scripts/run_console.py

or start the two pieces separately::

    uv run dsm-project serve-churn
    uv run streamlit run app/main.py

Every page is built on the project package (``src/dsm_project``): the
promoted student softmax model, its behavior segmenter, the outreach
economics, the from-scratch PCA and DBSCAN, and the API's prediction log.
"""

import streamlit as st

from dsm_project.console import ui

st.set_page_config(page_title="Waze Retention Console", page_icon="🚗", layout="wide")

navigation = st.navigation(
    {
        "Decide": [
            st.Page("views/overview.py", title="Overview", icon="📌", default=True),
            st.Page("views/planner.py", title="Outreach Planner", icon="💰"),
        ],
        "Understand": [
            st.Page("views/segments.py", title="Segments", icon="🧩"),
            st.Page("views/lookup.py", title="User Lookup", icon="🔎"),
        ],
        "Trust": [
            st.Page("views/evidence.py", title="Model Evidence", icon="🧠"),
            st.Page("views/monitoring.py", title="Monitoring", icon="📈"),
        ],
    }
)

with st.sidebar:
    st.markdown("### Waze Retention Console")
    loaded = ui.data()
    st.caption(
        f"Model **{loaded.scorer.model_name} {loaded.scorer.model_version}** · "
        f"contacts users at churn probability ≥ {loaded.scorer.decision_threshold:.2f}"
    )
    if ui.api_status():
        st.success("Churn API live: scores are logged", icon="🟢")
    else:
        st.info(
            "Churn API offline: scores are computed locally and not logged. "
            "Start it with `uv run dsm-project serve-churn`.",
            icon="⚪",
        )
    st.caption(
        "Users shown are the 3,575 test users the model never saw, standing in "
        "for one month of new users."
        if len(loaded.test) == 3575
        else f"Users shown are the {len(loaded.test):,} test users of "
        f"{loaded.config.dataset.get('name', 'the configured dataset')}."
    )

navigation.run()
