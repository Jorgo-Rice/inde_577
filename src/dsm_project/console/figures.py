"""Plotly figures for the retention console, with one fixed color scheme.

Colors are locked so a category never changes color between charts:
retained users are always blue and churned users always orange (as in the
original Waze dashboard), and each behavior segment keeps its own color.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

STATUS_ORDER = ["Retained", "Churned"]
STATUS_COLORS = {"Retained": "#1f77b4", "Churned": "#ff7f0e"}
SEGMENT_ORDER = ["Occasional users", "Steady light users", "Steady heavy users"]
SEGMENT_COLORS = {
    "Occasional users": "#9467bd",
    "Steady light users": "#17becf",
    "Steady heavy users": "#2ca02c",
}
UNUSUAL_COLOR = "#d62728"
NEUTRAL = "#7f7f7f"


def status_labels(churned: pd.Series) -> pd.Series:
    """Map 0/1 churn outcomes to the locked ``Retained``/``Churned`` labels."""

    labels = churned.map({0: "Retained", 1: "Churned"})
    return pd.Series(
        pd.Categorical(labels, categories=STATUS_ORDER, ordered=True),
        index=churned.index,
        name="Status",
    )


def status_donut(churned: pd.Series) -> go.Figure:
    """Donut chart of retained versus churned users."""

    counts = status_labels(churned).value_counts().reindex(STATUS_ORDER)
    frame = counts.rename_axis("Status").reset_index(name="Users")
    figure = px.pie(
        frame,
        names="Status",
        values="Users",
        hole=0.45,
        color="Status",
        color_discrete_map=STATUS_COLORS,
        category_orders={"Status": STATUS_ORDER},
    )
    figure.update_layout(margin={"t": 20, "b": 20}, legend_title_text="")
    return figure


def churn_rate_by_band(
    users: pd.DataFrame, column: str, bins: list[float], labels: list[str], title: str
) -> go.Figure:
    """Bar chart of the churn rate within bands of one usage measurement."""

    bands = pd.cut(users[column], bins=bins, labels=labels, include_lowest=True)
    grouped = users.groupby(bands, observed=False)["churned"].agg(["mean", "size"])
    frame = grouped.reset_index().rename(
        columns={column: "band", "mean": "churn rate", "size": "users"}
    )
    figure = px.bar(
        frame,
        x="band",
        y="churn rate",
        text=frame["churn rate"].map("{:.0%}".format),
        hover_data={"users": ":,"},
        color_discrete_sequence=[STATUS_COLORS["Churned"]],
    )
    figure.add_hline(
        y=float(users["churned"].mean()),
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text="overall",
    )
    figure.update_layout(
        title=title, xaxis_title="", yaxis_tickformat=".0%", margin={"t": 50}
    )
    return figure


def value_curve_figure(curve: pd.DataFrame, threshold: float) -> go.Figure:
    """Planned and realized outreach value per user across thresholds."""

    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["planned value per user"],
            name="planned (from probabilities)",
            line={"color": "#1f77b4"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=curve["threshold"],
            y=curve["realized value per user"],
            name="realized (test users' outcomes)",
            line={"color": "#ff7f0e", "dash": "dash"},
        )
    )
    figure.add_vline(
        x=threshold,
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text=f"your threshold {threshold:.2f}",
    )
    figure.add_hline(y=0, line_color="black", line_width=1)
    figure.update_layout(
        xaxis_title="contact users with churn probability at least",
        yaxis_title="net value per user ($)",
        legend={"orientation": "h", "y": -0.25},
        margin={"t": 30},
        height=380,
    )
    return figure


def segment_map_figure(
    points: pd.DataFrame,
    explained: tuple[float, float],
    *,
    color_by: str = "segment",
    show_unusual: bool = True,
) -> go.Figure:
    """Scatter of users on the first two principal components.

    Parameters
    ----------
    points
        Map points with ``pc1``, ``pc2``, ``segment``, ``unusual``,
        ``churned``, and ``churn_probability``.
    explained
        Variance share of each axis, for the axis titles.
    color_by
        ``"segment"``, ``"status"``, or ``"churn probability"``.
    show_unusual
        Circle the users DBSCAN calls unusual.
    """

    frame = points.assign(Status=status_labels(points["churned"]).astype(str))
    hover = {
        "pc1": False,
        "pc2": False,
        "segment": True,
        "churn_probability": ":.2f",
        "Status": True,
    }
    if color_by == "status":
        figure = px.scatter(
            frame,
            x="pc1",
            y="pc2",
            color="Status",
            color_discrete_map=STATUS_COLORS,
            category_orders={"Status": STATUS_ORDER},
            hover_data=hover,
            opacity=0.55,
        )
    elif color_by == "churn probability":
        figure = px.scatter(
            frame,
            x="pc1",
            y="pc2",
            color="churn_probability",
            color_continuous_scale="Oranges",
            range_color=(0, float(max(frame["churn_probability"].max(), 0.5))),
            hover_data=hover,
            opacity=0.6,
        )
    else:
        figure = px.scatter(
            frame,
            x="pc1",
            y="pc2",
            color="segment",
            color_discrete_map=SEGMENT_COLORS,
            category_orders={"segment": SEGMENT_ORDER},
            hover_data=hover,
            opacity=0.55,
        )
    figure.update_traces(marker={"size": 5})
    if show_unusual and points["unusual"].any():
        unusual = frame.loc[frame["unusual"]]
        figure.add_trace(
            go.Scatter(
                x=unusual["pc1"],
                y=unusual["pc2"],
                mode="markers",
                name=f"unusual users ({len(unusual)})",
                marker={
                    "size": 10,
                    "color": "rgba(0,0,0,0)",
                    "line": {"color": UNUSUAL_COLOR, "width": 1.5},
                },
                hoverinfo="skip",
            )
        )
    figure.update_layout(
        xaxis_title=f"PC1: more app opens and drives → ({explained[0]:.0%} of "
        "variance)",
        yaxis_title=f"PC2: more active days → ({explained[1]:.0%})",
        legend_title_text="",
        height=520,
        margin={"t": 20},
    )
    return figure


def contribution_figure(explanation: pd.DataFrame, top: int = 8) -> go.Figure:
    """Horizontal bars: how each behavior moves one user's churn log-odds."""

    frame = explanation.head(top).iloc[::-1]
    colors = np.where(
        frame["contribution"] > 0, STATUS_COLORS["Churned"], STATUS_COLORS["Retained"]
    )
    figure = go.Figure(
        go.Bar(
            x=frame["contribution"],
            y=frame["feature"],
            orientation="h",
            marker_color=colors,
            customdata=frame["value"],
            hovertemplate=(
                "%{y}: %{customdata:,.0f}<br>log-odds %{x:+.2f}<extra></extra>"
            ),
        )
    )
    figure.add_vline(x=0, line_color="black", line_width=1)
    figure.update_layout(
        xaxis_title="change in churn log-odds (orange raises risk, blue lowers it)",
        height=360,
        margin={"t": 20, "l": 10},
    )
    return figure


def probability_gauge(probability: float, threshold: float) -> go.Figure:
    """Gauge of one user's churn probability with the outreach threshold."""

    color = STATUS_COLORS["Churned"] if probability >= threshold else "#1f77b4"
    figure = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=probability * 100,
            number={"suffix": "%", "valueformat": ".1f"},
            gauge={
                "axis": {"range": [0, 100], "ticksuffix": "%"},
                "bar": {"color": color},
                "threshold": {
                    "line": {"color": "black", "width": 3},
                    "thickness": 0.85,
                    "value": threshold * 100,
                },
            },
            title={"text": "churn probability"},
        )
    )
    figure.update_layout(height=260, margin={"t": 40, "b": 10, "l": 30, "r": 30})
    return figure


def family_comparison_figure(fold_ap: pd.DataFrame, baseline_ap: float) -> go.Figure:
    """Box plot of every family's AP across the 15 shared folds."""

    order = (
        fold_ap.groupby("family")["ap"]
        .mean()
        .sort_values(ascending=True)
        .index.tolist()
    )
    figure = px.box(
        fold_ap,
        x="ap",
        y="family",
        points="all",
        category_orders={"family": order[::-1]},
        color_discrete_sequence=["#1f77b4"],
    )
    figure.add_vline(
        x=baseline_ap,
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text="no model",
        annotation_position="top",
    )
    figure.update_layout(
        xaxis_title="average precision on each development fold",
        yaxis_title="",
        height=420,
        margin={"t": 30},
    )
    return figure


def pr_curve_figure(
    curve: pd.DataFrame, base_rate: float, threshold: float, ap: float
) -> go.Figure:
    """Precision-recall curve with the frozen threshold marked."""

    at = curve.iloc[(curve["threshold"] - threshold).abs().argmin()]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=curve["recall"],
            y=curve["precision"],
            mode="lines",
            name=f"model (AP {ap:.3f})",
            line={"color": "#1f77b4"},
            customdata=curve["threshold"],
            hovertemplate="recall %{x:.2f}<br>precision %{y:.2f}"
            "<br>threshold %{customdata:.2f}<extra></extra>",
        )
    )
    figure.add_hline(
        y=base_rate,
        line_dash="dot",
        line_color=NEUTRAL,
        annotation_text=f"random outreach ({base_rate:.0%})",
    )
    figure.add_trace(
        go.Scatter(
            x=[at["recall"]],
            y=[at["precision"]],
            mode="markers",
            name=f"threshold {threshold:.2f}",
            marker={"size": 12, "color": STATUS_COLORS["Churned"]},
        )
    )
    figure.update_layout(
        xaxis_title="recall (share of churners contacted)",
        yaxis_title="precision (share of contacts who churn)",
        yaxis_range=[0, 1],
        legend={"orientation": "h", "y": -0.25},
        height=400,
        margin={"t": 20},
    )
    return figure


def calibration_figure(table: pd.DataFrame) -> go.Figure:
    """Reliability diagram: predicted probability versus observed churn rate."""

    top = float(max(table["mean predicted"].max(), table["observed rate"].max())) * 1.1
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[0, top],
            y=[0, top],
            mode="lines",
            name="perfect calibration",
            line={"color": NEUTRAL, "dash": "dot"},
        )
    )
    figure.add_trace(
        go.Scatter(
            x=table["mean predicted"],
            y=table["observed rate"],
            mode="lines+markers",
            name="model (10 equal groups)",
            line={"color": "#ff7f0e"},
            customdata=table["users"],
            hovertemplate="predicted %{x:.2f}<br>observed %{y:.2f}"
            "<br>%{customdata} users<extra></extra>",
        )
    )
    figure.update_layout(
        xaxis_title="mean predicted churn probability",
        yaxis_title="observed churn rate",
        xaxis_tickformat=".0%",
        yaxis_tickformat=".0%",
        legend={"orientation": "h", "y": -0.25},
        height=400,
        margin={"t": 20},
    )
    return figure


def confusion_figure(confusion: pd.DataFrame) -> go.Figure:
    """Heat map of contacted and missed churners and retained users."""

    figure = go.Figure(
        go.Heatmap(
            z=confusion.to_numpy(),
            x=list(confusion.columns),
            y=list(confusion.index),
            colorscale="Blues",
            text=confusion.to_numpy(),
            texttemplate="%{text:,}",
            showscale=False,
        )
    )
    figure.update_layout(
        xaxis_title="decision at the threshold",
        yaxis_title="actual outcome",
        yaxis_autorange="reversed",
        height=320,
        margin={"t": 20},
    )
    return figure


def drift_figure(development: pd.Series, logged: pd.Series, title: str) -> go.Figure:
    """Overlaid distributions of one driver: development versus logged users."""

    frame = pd.concat(
        [
            pd.DataFrame({"value": development.to_numpy(), "users": "development"}),
            pd.DataFrame({"value": logged.to_numpy(), "users": "scored through API"}),
        ]
    )
    figure = px.histogram(
        frame,
        x="value",
        color="users",
        histnorm="percent",
        barmode="overlay",
        opacity=0.6,
        nbins=31,
        color_discrete_map={"development": NEUTRAL, "scored through API": "#1f77b4"},
    )
    figure.update_layout(
        title=title,
        xaxis_title="",
        yaxis_title="% of users",
        legend_title_text="",
        height=300,
        margin={"t": 50},
    )
    return figure
