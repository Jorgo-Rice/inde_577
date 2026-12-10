"""Outreach planning: who to contact, what it should be worth, and what it was worth.

A product manager supplies three business assumptions (the cost of a
contact, the value of keeping a user, and the share of contacted would-be
churners the message keeps). Following notebook 08, contacting a user with
churn probability :math:`p` is worth :math:`p s V - c` in expectation, so the
plan contacts every user at or above the break-even probability
:math:`p^* = c / (s V)`.

Two values are reported for a plan:

- **Planned value** uses only the model's probabilities,
  :math:`\\frac{1}{n}\\sum_{i: p_i \\ge t} (p_i s V - c)`. It needs no
  outcomes, so it is what a PM would see before a campaign, and it is only
  trustworthy because the model is calibrated.
- **Realized value** uses the observed outcomes of the test users: each
  contacted churner is worth :math:`s V`, every contact costs :math:`c`.
  Comparing the two shows how far the plan can be trusted.

Both still assume the save rate, which no data in this project measures; an
A/B test of the retention message is the way to learn it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.evaluation import OutreachEconomics, expected_outreach_value


@dataclass(frozen=True)
class OutreachPlan:
    """The users a threshold contacts and what that is expected to be worth.

    Attributes
    ----------
    economics
        The business assumptions behind the plan.
    threshold
        Churn probability at or above which a user is contacted.
    contacted
        Boolean mask, one entry per user.
    planned_value_per_user
        Expected net value per user, from the probabilities alone.
    realized_value_per_user
        Net value per user from observed outcomes, or ``None`` without them.
    precision
        Share of contacted users who churned, or ``None`` without outcomes.
    recall
        Share of churners who were contacted, or ``None`` without outcomes.
    """

    economics: OutreachEconomics
    threshold: float
    contacted: NDArray[np.bool_]
    planned_value_per_user: float
    realized_value_per_user: float | None
    precision: float | None
    recall: float | None

    @property
    def users(self) -> int:
        """Number of users the plan covers."""

        return int(self.contacted.size)

    @property
    def contacts(self) -> int:
        """Number of users the plan contacts."""

        return int(self.contacted.sum())

    @property
    def share_contacted(self) -> float:
        """Share of users the plan contacts."""

        return self.contacts / self.users


def _probabilities(probabilities: ArrayLike) -> NDArray[np.float64]:
    values = np.asarray(probabilities, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError("probabilities must be a nonempty 1-D array")
    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("probabilities must lie in [0, 1]")
    return values


def planned_value(
    probabilities: ArrayLike, threshold: float, economics: OutreachEconomics
) -> float:
    """Expected net value per user of contacting everyone at or above ``threshold``.

    Parameters
    ----------
    probabilities
        Calibrated churn probabilities, one per user.
    threshold
        Contact users whose probability is at least this value.
    economics
        Cost per contact, value per saved user, and save rate.

    Returns
    -------
    float
        :math:`\\frac{1}{n}\\sum_{i: p_i \\ge t} (p_i s V - c)`.
    """

    values = _probabilities(probabilities)
    contacted = values >= threshold
    gain = economics.save_rate * economics.value_per_saved_user * values[contacted]
    return float(np.sum(gain - economics.cost_per_contact) / values.size)


def plan_outreach(
    probabilities: ArrayLike,
    economics: OutreachEconomics,
    *,
    observed: ArrayLike | None = None,
    threshold: float | None = None,
) -> OutreachPlan:
    """Build an outreach plan at the break-even threshold, or at ``threshold``.

    Parameters
    ----------
    probabilities
        Calibrated churn probabilities, one per user.
    economics
        Cost per contact, value per saved user, and save rate.
    observed
        Optional outcomes (1 = churned), aligned with ``probabilities``. When
        given, the plan also reports realized value, precision, and recall.
    threshold
        Optional override of the break-even probability, for exploring
        other rules. Values above 1 contact no one.

    Returns
    -------
    OutreachPlan
        The contacted users and the plan's value.
    """

    values = _probabilities(probabilities)
    cut = economics.break_even_probability if threshold is None else float(threshold)
    if not np.isfinite(cut) or cut < 0:
        raise ValueError("threshold must be a non-negative number")
    contacted = values >= cut
    realized = precision = recall = None
    if observed is not None:
        truth = np.asarray(observed).astype(bool)
        if truth.shape != values.shape:
            raise ValueError("observed must align with probabilities")
        realized = expected_outreach_value(truth, values, cut, economics)
        hits = int(np.sum(contacted & truth))
        precision = float(hits / contacted.sum()) if contacted.any() else 0.0
        recall = float(hits / truth.sum()) if truth.any() else 0.0
    return OutreachPlan(
        economics=economics,
        threshold=cut,
        contacted=contacted,
        planned_value_per_user=planned_value(values, cut, economics),
        realized_value_per_user=realized,
        precision=precision,
        recall=recall,
    )


def value_curve(
    probabilities: ArrayLike,
    observed: ArrayLike,
    economics: OutreachEconomics,
    thresholds: ArrayLike | None = None,
) -> pd.DataFrame:
    """Planned and realized value, workload, precision, and recall by threshold.

    Parameters
    ----------
    probabilities
        Churn probabilities, one per user.
    observed
        Outcomes (1 = churned), aligned with ``probabilities``.
    economics
        The business assumptions.
    thresholds
        Thresholds to evaluate; by default 0.02 to 0.60 in steps of 0.005.

    Returns
    -------
    DataFrame
        One row per threshold.
    """

    values = _probabilities(probabilities)
    grid = (
        np.round(np.arange(0.02, 0.6001, 0.005), 3)
        if thresholds is None
        else np.asarray(thresholds, dtype=float)
    )
    rows = []
    for cut in grid:
        plan = plan_outreach(values, economics, observed=observed, threshold=cut)
        rows.append(
            {
                "threshold": float(cut),
                "planned value per user": plan.planned_value_per_user,
                "realized value per user": plan.realized_value_per_user,
                "share contacted": plan.share_contacted,
                "precision": plan.precision,
                "recall": plan.recall,
            }
        )
    return pd.DataFrame(rows)


def plan_by_segment(scored: pd.DataFrame, plan: OutreachPlan) -> pd.DataFrame:
    """Break a plan down by behavior segment.

    Parameters
    ----------
    scored
        Users with ``segment``, ``churn_probability``, and ``churned``,
        in the same order as the plan.
    plan
        The plan to break down.

    Returns
    -------
    DataFrame
        Per segment: users, share contacted, churn rate, share of the
        segment's churners reached, and planned value per user.
    """

    if len(scored) != plan.users:
        raise ValueError("scored must have one row per planned user")
    economics = plan.economics
    frame = pd.DataFrame(
        {
            "segment": scored["segment"].to_numpy(),
            "contacted": plan.contacted,
            "churned": scored["churned"].to_numpy().astype(bool),
            "value": np.where(
                plan.contacted,
                scored["churn_probability"].to_numpy()
                * economics.save_rate
                * economics.value_per_saved_user
                - economics.cost_per_contact,
                0.0,
            ),
        }
    )
    grouped = frame.groupby("segment")
    table = pd.DataFrame(
        {
            "users": grouped.size(),
            "share contacted": grouped["contacted"].mean(),
            "churn rate": grouped["churned"].mean(),
            "churners reached": grouped.apply(
                lambda g: (
                    (g["contacted"] & g["churned"]).sum()
                    / max(int(g["churned"].sum()), 1)
                ),
                include_groups=False,
            ),
            "planned value per user": grouped["value"].mean(),
        }
    )
    table.index.name = "segment"
    return table


def contact_list(scored: pd.DataFrame, plan: OutreachPlan) -> pd.DataFrame:
    """The users a plan contacts, riskiest first, ready to export.

    Outcomes are deliberately left out: a real contact list is built before
    anyone knows who will churn.

    Parameters
    ----------
    scored
        Users with ``ID``, ``churn_probability``, and ``segment``, in the
        same order as the plan.
    plan
        The plan whose contacted users are listed.

    Returns
    -------
    DataFrame
        ``user_id``, ``churn_probability``, ``segment``, and
        ``expected_value`` of contacting the user.
    """

    if len(scored) != plan.users:
        raise ValueError("scored must have one row per planned user")
    chosen = scored.loc[plan.contacted]
    economics = plan.economics
    listing = pd.DataFrame(
        {
            "user_id": chosen["ID"].to_numpy(),
            "churn_probability": chosen["churn_probability"].round(4).to_numpy(),
            "segment": chosen["segment"].to_numpy(),
            "expected_value": (
                chosen["churn_probability"]
                * economics.save_rate
                * economics.value_per_saved_user
                - economics.cost_per_contact
            )
            .round(4)
            .to_numpy(),
        }
    )
    return listing.sort_values(
        "churn_probability", ascending=False, kind="stable"
    ).reset_index(drop=True)
