"""Monitoring: is the served model still behaving as it did at launch?"""

import pandas as pd
import streamlit as st

from dsm_project.console import figures, ui
from dsm_project.console.context import usage_of
from dsm_project.console.explain import FEATURE_LABELS
from dsm_project.console.monitoring import (
    DRIFT_FEATURES,
    SCENARIOS,
    ApiUnavailableError,
    drift_table,
    evaluate_alerts,
    logged_usage,
    simulate_batch,
    usage_records,
)

ui.header(
    "Monitoring",
    "Every score the API serves is logged; these checks say whether to keep "
    "trusting it.",
)

loaded = ui.data()
client = ui.api()
if client is None:
    st.warning(
        "The churn API is not running, so there is no prediction log to read. "
        "Start it (or start the whole console with `uv run python "
        "scripts/run_console.py`), then reload this page.",
        icon="⚪",
    )
    st.code("uv run dsm-project serve-churn", language="bash")
    st.stop()

st.subheader("Score a batch through the API")
with st.form("batch"):
    size_column, scenario_column = st.columns([1, 2])
    size = size_column.slider("Users in the batch", 50, 1000, 200, step=50)
    scenario = scenario_column.selectbox(
        "Scenario",
        SCENARIOS,
        help="Draws test users. The other two scenarios alter them on purpose. "
        "Seasonal dip: users really use Waze less, so scores rise with every "
        "input in range. Meters bug: an upstream unit error sends nearly every "
        "score toward 1, and the out-of-range alert says it is the data, not "
        "the users.",
    )
    send = st.form_submit_button("Send the batch")
if send:
    batch = simulate_batch(
        usage_of(loaded.test).assign(ID=loaded.test["ID"]), size, scenario
    )
    try:
        response = client.score(usage_records(batch))
        flagged = sum(result["flagged_for_outreach"] for result in response["results"])
        st.success(
            f"Scored and logged {len(response['results']):,} users "
            f"({scenario.lower()}): {flagged:,} flagged for outreach."
        )
    except ApiUnavailableError as error:
        st.error(str(error))
if scenario != SCENARIOS[0]:
    st.caption(
        "Scenarios other than a typical month are simulations: they alter real "
        "test users to show how the alerts respond."
    )

try:
    health = client.health()
    summary = client.summary()
    recent = client.recent(500)
except ApiUnavailableError as error:
    st.error(str(error))
    st.stop()

st.markdown("---")
model = health["model"]
st.markdown(
    f"**Serving** {model['name']} {model['version']} at threshold "
    f"{model['decision_threshold']:.2f} · prediction log "
    f"**{health['prediction_log']}** · status **{health['status']}**"
)
ui.kpi_row(
    [
        ("Users scored", f"{summary['predictions'] or 0:,}", None),
        ("Requests", f"{summary['requests'] or 0:,}", None),
        (
            "Share flagged",
            ui.percent(summary["share_flagged"]) if summary["predictions"] else "-",
            f"Launch: {ui.percent(loaded.launch_share_flagged)} of test users.",
        ),
        (
            "Mean churn probability",
            f"{summary['mean_churn_probability']:.3f}"
            if summary["predictions"]
            else "-",
            f"Launch: {loaded.launch_mean_probability:.3f}.",
        ),
        (
            "Inputs out of range",
            ui.percent(summary["share_with_out_of_range_inputs"])
            if summary["predictions"]
            else "-",
            "Share of users with any input outside the training range.",
        ),
    ]
)

st.subheader("Alerts")
alerts = evaluate_alerts(
    summary,
    health,
    launch_share_flagged=loaded.launch_share_flagged,
    launch_mean_probability=loaded.launch_mean_probability,
)
icons = {"ok": "✅ ok", "alert": "🚨 alert", "no data": "⏳ no data"}
st.dataframe(
    pd.DataFrame(
        [
            {
                "alert": alert.name,
                "status": icons[alert.status],
                "now": alert.observed,
                "rule": alert.rule,
                "response": alert.response,
            }
            for alert in alerts
        ]
    ),
    width="stretch",
    hide_index=True,
)
st.caption(
    "Rules and responses from docs/OPERATIONS.md. Thresholds come from launch "
    "behavior on the test users. Recall and calibration are re-checked monthly, "
    "once churn labels arrive."
)

if not summary["predictions"]:
    st.info("Nothing has been scored yet. Send a batch above to start the log.")
    st.stop()

st.markdown("---")
st.subheader("Input drift: the three main churn drivers")
logged = logged_usage(recent)
drift = drift_table(loaded.development, logged)
st.dataframe(
    drift.rename(index=FEATURE_LABELS).style.format(
        {"development median": "{:,.0f}", "logged median": "{:,.0f}", "PSI": "{:.3f}"}
    ),
    width="stretch",
)
columns = st.columns(len(DRIFT_FEATURES))
for column, feature in zip(columns, DRIFT_FEATURES, strict=True):
    with column:
        st.plotly_chart(
            figures.drift_figure(
                loaded.development[feature], logged[feature], FEATURE_LABELS[feature]
            ),
            width="stretch",
        )
st.markdown(
    f"**How to read this:** the last {len(logged):,} logged users against the "
    "development users. The population stability index (PSI) sums how much each "
    "decile's share moved; as a rule of thumb, below 0.1 is stable and above "
    "0.25 is a major shift. A shift in active days moves the whole score."
)

st.markdown("---")
segments, versions = st.columns(2)
with segments:
    st.markdown("**By segment**")
    st.dataframe(
        pd.DataFrame(summary["by_segment"])
        .set_index("segment")
        .style.format({"users": "{:,}", "share_flagged": "{:.1%}"}),
        width="stretch",
    )
with versions:
    st.markdown("**By model version**")
    st.dataframe(
        pd.DataFrame(summary["by_model_version"])
        .set_index("model_version")
        .style.format(
            {
                "predictions": "{:,}",
                "share_flagged": "{:.1%}",
                "mean_churn_probability": "{:.3f}",
            }
        ),
        width="stretch",
    )
if summary["out_of_range_inputs"]:
    st.markdown("**Inputs outside the training range**")
    st.dataframe(
        pd.DataFrame(summary["out_of_range_inputs"]).assign(
            feature=lambda frame: frame["feature"].map(FEATURE_LABELS)
        ),
        width="stretch",
        hide_index=True,
    )

with st.expander("Latest predictions"):
    latest = pd.DataFrame(recent[:20])
    st.dataframe(
        latest[
            [
                "scored_at",
                "model_version",
                "user_id",
                "churn_probability",
                "flagged",
                "segment",
                "out_of_range",
            ]
        ],
        width="stretch",
        hide_index=True,
    )
st.markdown(
    "**If an alert fires:** follow its response above. To roll back, restart the "
    "service on the previous bundle directory with the same log "
    "(docs/OPERATIONS.md, Deployment and rollback)."
)
