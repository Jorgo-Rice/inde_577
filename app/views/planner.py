"""Outreach Planner: turn churn scores into a contact list a PM can defend."""

import numpy as np
import streamlit as st

from dsm_project.churn_model import DEFAULT_ECONOMICS
from dsm_project.console import figures, ui
from dsm_project.console.planner import (
    contact_list,
    plan_by_segment,
    plan_outreach,
    value_curve,
)
from dsm_project.evaluation import OutreachEconomics

ui.header(
    "Outreach Planner",
    "Set the business assumptions; see who to contact, what it should be worth, "
    "and what it was worth.",
)

loaded = ui.data()
test = loaded.test
probability = test["churn_probability"].to_numpy()
observed = test["churned"].to_numpy()

st.markdown(
    "Contacting a user with churn probability *p* is worth *p × save rate × "
    "value − cost* in expectation, so it pays to contact everyone above the "
    "**break-even probability** *cost / (save rate × value)*. The defaults are "
    "the assumptions the model was promoted with (break-even 0.25)."
)

inputs, budget = st.columns([3, 2])
with inputs:
    a, b, c = st.columns(3)
    cost = a.number_input(
        "Cost per contact ($)",
        min_value=0.05,
        max_value=50.0,
        value=DEFAULT_ECONOMICS.cost_per_contact,
        step=0.05,
    )
    value = b.number_input(
        "Value of keeping a user ($)",
        min_value=1.0,
        max_value=500.0,
        value=DEFAULT_ECONOMICS.value_per_saved_user,
        step=1.0,
    )
    save_rate = (
        c.slider(
            "Save rate (%)",
            min_value=1,
            max_value=100,
            value=int(DEFAULT_ECONOMICS.save_rate * 100),
            help="Share of contacted would-be churners the message keeps. No data "
            "in this project measures it: it is the PM's assumption until an A/B "
            "test measures it.",
        )
        / 100
    )
with budget:
    cap = st.number_input(
        "Most users we can contact (0 = no limit)",
        min_value=0,
        max_value=len(test),
        value=0,
        step=50,
        help="A campaign budget. If the break-even rule would contact more users, "
        "only the riskiest ones are kept.",
    )

economics = OutreachEconomics(
    cost_per_contact=float(cost), value_per_saved_user=float(value), save_rate=save_rate
)
threshold = economics.break_even_probability
capped = False
if cap and np.sum(probability >= threshold) > cap:
    threshold = float(np.sort(probability)[::-1][int(cap) - 1])
    capped = True
plan = plan_outreach(probability, economics, observed=observed, threshold=threshold)

if economics.break_even_probability >= 1:
    st.warning(
        "With these assumptions no user is worth contacting: even a certain "
        "churner returns less than the contact costs."
    )

ui.kpi_row(
    [
        (
            "Threshold",
            f"{threshold:.2f}",
            "Contact users at or above this churn probability. The budget "
            "limit raised it above break-even."
            if capped
            else "Contact users at or above this churn probability: the "
            "break-even probability for these assumptions.",
        ),
        (
            "Users contacted",
            f"{plan.contacts:,} ({ui.percent(plan.share_contacted, 0)})",
            f"Out of {plan.users:,} users.",
        ),
        (
            "Planned value / 1,000 users",
            ui.money(1000 * plan.planned_value_per_user, 0),
            "Expected from the model's probabilities alone, before anyone knows "
            "who churns.",
        ),
        (
            "Realized value / 1,000 users",
            ui.money(1000 * plan.realized_value_per_user, 0),
            "From the test users' actual outcomes, at the same save rate.",
        ),
        (
            "Churners reached",
            ui.percent(plan.recall, 0),
            f"{ui.percent(plan.precision, 0)} of contacts are churners.",
        ),
    ]
)

st.markdown("---")
chart, notes = st.columns([1.8, 1.2])
with chart:
    st.subheader("Value of each possible threshold")
    curve = value_curve(probability, observed, economics)
    st.plotly_chart(figures.value_curve_figure(curve, threshold), width="stretch")
with notes:
    st.subheader("PM interpretation")
    best = curve.loc[curve["realized value per user"].idxmax()]
    planned = ui.money(1000 * plan.planned_value_per_user, 0)
    realized = ui.money(1000 * plan.realized_value_per_user, 0)
    calibration_note = (
        f"**The plan is conservative.** The realized value ({realized} per 1,000 "
        f"users) came in above the plan ({planned}): the model is slightly "
        "under-confident for its riskiest users (notebook 08). Calibration is "
        "what makes a plan from probabilities alone possible."
        if plan.realized_value_per_user >= plan.planned_value_per_user
        else f"**The plan was optimistic here.** The realized value ({realized} "
        f"per 1,000 users) fell short of the plan ({planned}). A plan from "
        "probabilities is only as good as their calibration."
    )
    ui.pm_note(
        "",
        [
            calibration_note,
            f"**The break-even rule is close to the best possible.** The best "
            f"threshold in hindsight, {best['threshold']:.2f}, is worth "
            f"{ui.money(1000 * best['realized value per user'], 0)} per 1,000 "
            "users, and it could only be found after the outcomes were known.",
            "**The save rate drives everything.** Halving it doubles the "
            "break-even probability and can make outreach worthless. Run the "
            "campaign as an A/B test with a held-out group to measure it.",
        ],
    )

st.markdown("---")
st.subheader("Who the plan contacts, by segment")
by_segment = plan_by_segment(test, plan)
st.dataframe(
    by_segment.style.format(
        {
            "users": "{:,}",
            "share contacted": "{:.0%}",
            "churn rate": "{:.0%}",
            "churners reached": "{:.0%}",
            "planned value per user": "${:.3f}",
        }
    ),
    width="stretch",
)
st.markdown(
    "**How to read this:** occasional users carry most of the value, because "
    "their churn is visible in their activity. Steady users are rarely worth a "
    "message: when they churn, nothing in this month's usage gives it away."
)

st.markdown("---")
st.subheader("Contact list")
listing = contact_list(test, plan)
left, right = st.columns([3, 1])
with left:
    st.dataframe(
        listing.head(25).style.format(
            {"churn_probability": "{:.1%}", "expected_value": "${:.2f}"}
        ),
        width="stretch",
        hide_index=True,
    )
with right:
    st.metric("Users on the list", f"{len(listing):,}")
    st.download_button(
        "Download the contact list (CSV)",
        listing.to_csv(index=False).encode(),
        file_name=f"waze-outreach-threshold-{threshold:.2f}.csv",
        mime="text/csv",
        disabled=listing.empty,
    )
    st.caption(
        "Riskiest first. Outcomes are left out on purpose: a real list is built "
        "before anyone knows who will churn."
    )
