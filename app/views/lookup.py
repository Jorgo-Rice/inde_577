"""User Lookup: score one user, see the decision, and see exactly why."""

import pandas as pd
import streamlit as st

from dsm_project.churn_model import DEFAULT_ECONOMICS
from dsm_project.console import figures, ui
from dsm_project.console.context import usage_of
from dsm_project.console.explain import (
    FEATURE_LABELS,
    baseline_probability,
    explain_user,
)
from dsm_project.console.monitoring import ApiUnavailableError, usage_records
from dsm_project.data.waze import USAGE_COLUMNS

ui.header(
    "User Lookup",
    "Score one user, see the outreach decision, and see exactly which behaviors "
    "drive the score.",
)

loaded = ui.data()
scorer, test = loaded.scorer, loaded.test
threshold = scorer.decision_threshold

mode = st.radio(
    "Who to score", ["Pick a test user", "Enter usage by hand"], horizontal=True
)

if mode == "Pick a test user":
    left, right = st.columns(2)
    segment = left.selectbox(
        "Segment", ["All segments", *sorted(test["segment"].unique())]
    )
    order = right.selectbox(
        "Order users by", ["Highest risk first", "Lowest risk first", "User ID"]
    )
    pool = test if segment == "All segments" else test[test["segment"] == segment]
    if order == "User ID":
        pool = pool.sort_values("ID")
    else:
        pool = pool.sort_values(
            "churn_probability", ascending=order == "Lowest risk first"
        )
    chosen_id = st.selectbox(
        "User",
        pool["ID"].tolist(),
        format_func=lambda user: f"user {user}",
    )
    user = test.loc[test["ID"] == chosen_id]
    usage = usage_of(user)
else:
    defaults = loaded.development[list(USAGE_COLUMNS)].median()
    with st.form("usage"):
        columns = st.columns(3)
        values: dict[str, float] = {}
        for position, name in enumerate(USAGE_COLUMNS):
            maximum = 31 if name in ("activity_days", "driving_days") else None
            values[name] = columns[position % 3].number_input(
                FEATURE_LABELS[name],
                min_value=0.0,
                max_value=None if maximum is None else float(maximum),
                value=float(round(defaults[name])),
                step=1.0,
            )
        device = columns[1].selectbox("Device", ["iPhone", "Android"])
        st.form_submit_button("Score this user")
    usage = pd.DataFrame([{**values, "device": device}])
    user = None
    problems = []
    if values["driving_days"] > values["activity_days"]:
        problems.append("driving days cannot exceed active days")
    if values["drives"] > values["sessions"]:
        problems.append("drives cannot exceed app opens")
    if problems:
        st.error("Check the inputs: " + "; ".join(problems) + ".")
        st.stop()

client = ui.api()
source = "local model (not logged)"
# Streamlit reruns the page on every widget change; remember each API result
# for this session so one lookup is logged once, not once per rerun.
key = (str(chosen_id) if user is not None else "manual",) + tuple(
    usage.iloc[0].astype(str)
)
remembered = st.session_state.setdefault("lookup_results", {})
if client is not None:
    try:
        if key not in remembered:
            reference = f"lookup-{chosen_id}" if user is not None else "lookup-manual"
            response = client.score(usage_records(usage.assign(ID=reference)))
            remembered[key] = (response["request_id"], response["results"][0])
        request_id, result = remembered[key]
        probability = float(result["churn_probability"])
        flagged = bool(result["flagged_for_outreach"])
        segment_name = str(result["segment"])
        outside = list(result["out_of_range"])
        source = f"churn API (logged as request {request_id[:8]})"
    except ApiUnavailableError as error:
        st.warning(f"{error} Scoring locally instead.")
        client = None
if client is None:
    scored = scorer.score(usage).iloc[0]
    probability = float(scored["churn_probability"])
    flagged = bool(scored["flagged_for_outreach"])
    segment_name = str(scored["segment"])
    outside = list(scored["out_of_range"])

expected = (
    probability * DEFAULT_ECONOMICS.save_rate * DEFAULT_ECONOMICS.value_per_saved_user
    - DEFAULT_ECONOMICS.cost_per_contact
)
st.markdown("---")
gauge, decision = st.columns([1.2, 2])
with gauge:
    st.plotly_chart(figures.probability_gauge(probability, threshold), width="stretch")
    st.caption(f"Scored by the {source}. The black line marks the threshold.")
with decision:
    if flagged:
        st.success(
            f"**Contact this user.** Churn probability {ui.percent(probability)} is "
            f"at or above {threshold:.2f}; a message is worth about "
            f"{ui.money(expected)} in expectation.",
            icon="📣",
        )
    else:
        st.info(
            f"**No message.** Churn probability {ui.percent(probability)} is below "
            f"{threshold:.2f}; a message would be worth {ui.money(expected)} in "
            "expectation.",
            icon="✋",
        )
    st.markdown(f"**Segment:** {segment_name}")
    if outside:
        st.warning(
            "Outside the range seen in training: "
            + ", ".join(FEATURE_LABELS[name] for name in outside)
            + ". Treat this score with caution.",
            icon="⚠️",
        )
    st.caption(
        f"Expected value uses the promoted assumptions: "
        f"${DEFAULT_ECONOMICS.cost_per_contact:.2f} per contact, "
        f"${DEFAULT_ECONOMICS.value_per_saved_user:.0f} per saved user, "
        f"{DEFAULT_ECONOMICS.save_rate:.0%} save rate."
    )

st.markdown("---")
st.subheader("Why this score")
explanation = explain_user(scorer, usage)
chart, table = st.columns([1.6, 1])
with chart:
    st.plotly_chart(figures.contribution_figure(explanation), width="stretch")
with table:
    st.dataframe(
        explanation.style.format({"value": "{:,.0f}", "contribution": "{:+.2f}"}),
        width="stretch",
        hide_index=True,
        height=420,
    )
st.markdown(
    f"**How to read this:** an average user has a churn probability of "
    f"{ui.percent(baseline_probability(scorer))}. Each bar is how far one behavior "
    "moves this user's log-odds from there; the bars add up exactly to the "
    "score, because the promoted model is linear. These are associations the "
    "model learned, not causes: raising a user's active days by hand would not "
    "by itself keep them."
)

if user is not None:
    with st.expander("What actually happened (known only because this is a test user)"):
        outcome = "churned" if int(user["churned"].iloc[0]) == 1 else "stayed"
        st.markdown(
            f"User {int(user['ID'].iloc[0])} **{outcome}** this month. Remember "
            "that a single outcome says little about a probability: among users "
            f"scored near {ui.percent(probability, 0)}, about that share churned."
        )
