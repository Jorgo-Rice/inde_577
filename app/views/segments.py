"""Segments: how people use Waze, and who fits no pattern."""

import numpy as np
import plotly.express as px
import streamlit as st

from dsm_project.console import figures, ui
from dsm_project.console.explain import FEATURE_LABELS
from dsm_project.console.segment_map import (
    DBSCAN_EPS,
    DBSCAN_MIN_SAMPLES,
    segment_summary,
    unusual_summary,
)
from dsm_project.data.waze import USAGE_COLUMNS

ui.header(
    "Behavior Segments",
    "Three ways people use Waze, found without looking at churn, and the users "
    "who fit none of them.",
)

loaded = ui.data()
test = loaded.test
mapped = ui.segment_map()
summary = segment_summary(test)
summary = summary.reindex(
    [name for name in figures.SEGMENT_ORDER if name in summary.index]
    + [name for name in summary.index if name not in figures.SEGMENT_ORDER]
)
unusual = unusual_summary(mapped.points)

tiles = [
    (
        name,
        f"{ui.percent(row['churn rate'], 0)} churn",
        f"{row['users']:,} users ({ui.percent(row['share of users'], 0)}); "
        f"{ui.percent(row['share flagged'], 0)} flagged for outreach.",
    )
    for name, row in summary.iterrows()
]
tiles.append(
    (
        "Unusual users",
        f"{int(mapped.points['unusual'].sum()):,}",
        "Users far from every dense group of users (DBSCAN noise).",
    )
)
ui.kpi_row(tiles)

st.markdown("---")
st.subheader("The behavior map")
controls, chart = st.columns([1, 3])
with controls:
    color_by = st.radio(
        "Color users by", ["segment", "status", "churn probability"], index=0
    )
    show_unusual = st.checkbox("Circle unusual users", value=True)
    st.markdown(
        "**How to read this:** each dot is a test user, placed by the two "
        "directions in which usage varies most (student PCA): further right "
        "means more app opens and drives, higher up means more active days. "
        "Occasional users sit low, steady users high. Segments and unusual "
        "users were found in all ten usage measurements; the map is only a "
        "picture of them."
    )
with chart:
    st.plotly_chart(
        figures.segment_map_figure(
            mapped.points,
            mapped.explained_variance_ratio,
            color_by=color_by,
            show_unusual=show_unusual,
        ),
        width="stretch",
    )

st.subheader("The segments")
st.dataframe(
    summary.style.format(
        {
            "users": "{:,}",
            "share of users": "{:.0%}",
            "churn rate": "{:.0%}",
            "share flagged": "{:.0%}",
            "share of all churners": "{:.0%}",
            "share of all flags": "{:.0%}",
            "median active days": "{:.0f}",
            "median driving days": "{:.0f}",
            "median app opens": "{:.0f}",
            "median days since sign-up": "{:,.0f}",
        }
    ),
    width="stretch",
)
occasional = summary.loc["Occasional users"]
ui.pm_note(
    "PM interpretation",
    [
        f"**Occasional users** open the app on about "
        f"{occasional['median active days']:.0f} days a month. They are "
        f"{ui.percent(occasional['share of users'], 0)} of users but "
        f"{ui.percent(occasional['share of all churners'], 0)} of churners and "
        f"{ui.percent(occasional['share of all flags'], 0)} of outreach flags: "
        "the place for automated, score-based retention messages.",
        "**Steady light and heavy users** churn less and are rarely flagged. "
        "Their churners are mostly users who are still active, whom no model "
        "in this project can pick out, so the play is product research (what "
        "made them leave?) rather than messaging.",
        "The segments were formed by student k-means without the churn label "
        "(notebook 06); churn is only used afterwards, to audit them.",
    ],
)

st.markdown("---")
st.subheader("Behavior explorer")
left, right = st.columns([1.2, 2])
with left:
    feature = st.selectbox(
        "Usage measurement",
        list(USAGE_COLUMNS),
        index=list(USAGE_COLUMNS).index("activity_days"),
        format_func=lambda name: FEATURE_LABELS[name],
    )
    segment = st.selectbox("Segment", ["All users", *figures.SEGMENT_ORDER])
    bins = st.slider("Number of bins", min_value=10, max_value=60, value=30)
with right:
    shown = test if segment == "All users" else test[test["segment"] == segment]
    frame = shown.assign(Status=figures.status_labels(shown["churned"]))
    histogram = px.histogram(
        frame,
        x=feature,
        color="Status",
        category_orders={"Status": figures.STATUS_ORDER},
        color_discrete_map=figures.STATUS_COLORS,
        nbins=bins,
        barmode="overlay",
        marginal="box",
        opacity=0.65,
    )
    histogram.update_layout(
        title=f"{FEATURE_LABELS[feature]}: {segment.lower()}",
        xaxis_title=FEATURE_LABELS[feature],
        yaxis_title="Users",
        legend_title_text="Status",
    )
    st.plotly_chart(histogram, width="stretch")
    st.markdown(
        "**How to read this:** look for where churned users sit apart from "
        "retained ones. Within the steady segments the two distributions "
        "largely overlap, which is why their churn is hard to predict."
    )

st.markdown("---")
st.subheader("Users who fit no pattern")
left, right = st.columns([1.8, 2])
with left:
    st.dataframe(
        unusual.style.format(
            {
                "users": "{:,}",
                "churn rate": "{:.0%}",
                "share flagged": "{:.0%}",
                "mean churn probability": "{:.2f}",
            }
        ),
        width="stretch",
    )
with right:
    rates = unusual["churn rate"]
    count = int(unusual.loc["unusual", "users"]) if "unusual" in unusual.index else 0
    ui.pm_note(
        "PM interpretation",
        [
            f"Student DBSCAN (radius {DBSCAN_EPS}, at least {DBSCAN_MIN_SAMPLES} "
            "neighbors) finds one dense population and a thin fringe: "
            f"{ui.percent(mapped.development_unusual_share)} of development users "
            f"and {count} test users (notebook 10).",
            (
                f"Unusual users churn at {ui.percent(rates['unusual'], 0)} against "
                f"{ui.percent(rates['everyone else'], 0)} for everyone else, and "
                "the model already flags most of them."
                if count
                else "No test users are unusual in this data."
            ),
            "In notebook 10 they were mostly newer users who open the app "
            "rarely but drive long trips, and 28% of them (against 6% of "
            "everyone else) had records that cannot be literally true: drives "
            "but no driving days. So: a data-quality check with the data owner "
            "first, then onboarding-style outreach. With so few users, the "
            "churn gap has a wide margin of error.",
        ],
    )
    if count:
        st.caption(
            f"Unusual users are {ui.percent(np.mean(mapped.points['unusual']))} "
            "of the users on this page."
        )
