"""Overview: the answer in one screen."""

import streamlit as st

from dsm_project.console import figures, ui
from dsm_project.console.evidence import holdout_performance
from dsm_project.console.segment_map import segment_summary

ui.header(
    "Waze Retention Console",
    "Who is about to churn, what is worth doing about it, and how far the model "
    "can be trusted.",
)

loaded = ui.data()
users, test = loaded.all_users, loaded.test
threshold = loaded.scorer.decision_threshold
performance = holdout_performance(test, threshold).metrics
segments = segment_summary(test)

ui.kpi_row(
    [
        ("Users analyzed", f"{len(users):,}", "Labeled users in the Waze data."),
        (
            "Churn rate",
            ui.percent(float(users["churned"].mean())),
            "Share of users labeled churned this month.",
        ),
        (
            "Ranking vs random outreach",
            f"{performance['lift']:.1f}x",
            "Average precision on the test users divided by the churn rate: how "
            "much better than random the model orders users by risk.",
        ),
        (
            "Churners reached at the threshold",
            ui.percent(performance["recall_at_threshold"], 0),
            f"Contacting the {ui.percent(performance['share_flagged'], 0)} of users "
            f"at churn probability ≥ {threshold:.2f}.",
        ),
    ]
)

st.markdown("---")
left, right = st.columns([1.2, 2])
with left:
    st.subheader("Churned vs retained")
    st.plotly_chart(figures.status_donut(users["churned"]), width="stretch")

with right:
    st.subheader("Key takeaways (for PMs)")
    active = users.groupby(users["activity_days"] <= 5)["churned"].mean()
    occasional = segments.loc["Occasional users"]
    precision = performance["precision_at_threshold"]
    ui.pm_note(
        "",
        [
            f"**Activity is the signal.** Users who opened the app on 5 days or "
            f"fewer churn at {ui.percent(active[True], 0)}, against "
            f"{ui.percent(active[False], 0)} for everyone else.",
            f"**The model sorts users well enough to act on.** Contacting the "
            f"riskiest {ui.percent(performance['share_flagged'], 0)} reaches "
            f"{ui.percent(performance['recall_at_threshold'], 0)} of churners, and "
            f"about 1 in {1 / precision:.1f} contacts is a churner (1 in "
            f"{1 / performance['base_rate']:.1f} at random).",
            f"**Two plays, not one.** Occasional users are "
            f"{ui.percent(occasional['share of users'], 0)} of users but "
            f"{ui.percent(occasional['share of all churners'], 0)} of churners: "
            "automated, score-based outreach fits them. Steady users are rarely "
            "flagged: their churners are mostly still active, which the model "
            "cannot tell apart, so they call for product research, not messages.",
            "**What it cannot do.** It does not see churners who are still "
            "active, it gives no early warning (usage and churn come from the "
            "same month), and the value of outreach rests on a save rate that "
            "only an A/B test can measure.",
        ],
    )

st.markdown("---")
st.subheader("Where churn concentrates")
first, second = st.columns(2)
with first:
    st.plotly_chart(
        figures.churn_rate_by_band(
            users,
            "activity_days",
            [-1, 5, 10, 15, 20, 25, 31],
            ["0-5", "6-10", "11-15", "16-20", "21-25", "26-31"],
            "Churn rate by days the app was opened this month",
        ),
        width="stretch",
    )
with second:
    st.plotly_chart(
        figures.churn_rate_by_band(
            users.assign(years=users["n_days_after_onboarding"] / 365.25),
            "years",
            [0, 1, 3, 5, 7, 10],
            ["<1", "1-3", "3-5", "5-7", "7-10"],
            "Churn rate by years since sign-up",
        ),
        width="stretch",
    )
st.markdown(
    "**How to read this:** the dotted line is the overall churn rate. Churn "
    "falls steadily with activity and, more gently, with tenure; these two "
    "drivers carry most of what any model in this project could learn."
)

with st.expander("How this console was built"):
    st.markdown(
        """
Every page runs on code from this repository, most of it written from scratch:

- **Thirteen learning algorithms** implemented from scratch in NumPy
  (`src/dsm_project/algorithms/student`) and checked against scikit-learn.
- **Ten case-study notebooks** that ask one question each. Notebooks 02 to 07
  compare seven model families for churn; notebook 08 selects one, picks its
  decision rule from outreach economics, and opens the sealed test set once.
- **The promoted model** (student softmax regression) is saved as a versioned
  bundle with its behavior segmenter, served by a FastAPI service, and every
  score is logged to SQLite.

| Page | Built on |
| --- | --- |
| Outreach Planner | break-even rule and value curve (notebook 08) |
| Segments | student k-means and PCA (notebook 06), student DBSCAN (notebook 10) |
| User Lookup | the API, and the model's exact linear form |
| Model Evidence | the paired comparison of notebooks 02-08 |
| Monitoring | the prediction log and the alerts in `docs/OPERATIONS.md` |
"""
    )
