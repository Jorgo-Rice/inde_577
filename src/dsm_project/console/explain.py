"""Explain one user's churn score exactly, using the model's linear form.

The promoted model is softmax regression on standardized features. With two
classes its churn log-odds is linear,

.. math::

    \\log\\frac{p}{1-p} = b + \\sum_j w_j z_j, \\qquad
    z_j = \\frac{x_j - \\mu_j}{\\sigma_j},

where :math:`w_j` and :math:`b` are the differences between the churned and
retained columns of the fitted weights and intercepts, and :math:`\\mu_j`,
:math:`\\sigma_j` are the development users' mean and standard deviation.
Each term :math:`w_j z_j` is therefore an exact contribution: how far feature
:math:`j` moves this user's log-odds away from an average development user,
whose log-odds is :math:`b`. The contributions add up to the model's score,
which :func:`churn_contributions` checks. This exactness is one reason a
linear model was promoted over equally accurate but opaque alternatives.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from dsm_project.churn_model import ChurnScorer
from dsm_project.data.waze import FEATURE_COLUMNS, features_from_usage

FEATURE_LABELS = {
    "sessions": "App opens this month",
    "drives": "Drives this month",
    "total_sessions": "Sessions since sign-up",
    "n_days_after_onboarding": "Days since sign-up",
    "total_navigations_fav1": "Navigations to favorite place 1",
    "total_navigations_fav2": "Navigations to favorite place 2",
    "driven_km_drives": "Kilometers driven this month",
    "duration_minutes_drives": "Minutes driven this month",
    "activity_days": "Days the app was opened this month",
    "driving_days": "Days with a drive this month",
    "is_iphone": "Uses an iPhone",
}


def _linear_parts(scorer: ChurnScorer) -> tuple[np.ndarray, np.ndarray, float]:
    """Return the scaler's means and scales, churn weights, and intercept."""

    pipeline = scorer.estimator.estimator_
    scaler, model = pipeline[0], pipeline[-1]
    classes = list(model.classes_)
    if len(classes) != 2:
        raise ValueError("an exact explanation needs a two-class model")
    positive, negative = classes.index(1), classes.index(0)
    weights = model.coef_[:, positive] - model.coef_[:, negative]
    intercept = float(model.intercept_[positive] - model.intercept_[negative])
    return (
        np.column_stack([scaler.mean_, scaler.scale_]),
        weights,
        intercept,
    )


def churn_contributions(scorer: ChurnScorer, usage: pd.DataFrame) -> pd.DataFrame:
    """Each feature's contribution to each user's churn log-odds.

    Parameters
    ----------
    scorer
        The loaded churn model bundle.
    usage
        Raw usage (the ten usage columns and ``device``), one row per user.

    Returns
    -------
    DataFrame
        One row per user and one column per model feature, plus
        ``baseline`` (the log-odds of an average development user) and
        ``log_odds`` (their sum).

    Raises
    ------
    ValueError
        If the contributions do not reproduce the model's probabilities,
        which would mean the bundle is not the linear model described here.
    """

    features = features_from_usage(usage).loc[:, list(FEATURE_COLUMNS)]
    moments, weights, intercept = _linear_parts(scorer)
    standardized = (features.to_numpy(dtype=float) - moments[:, 0]) / moments[:, 1]
    parts = pd.DataFrame(
        standardized * weights, columns=list(FEATURE_COLUMNS), index=usage.index
    )
    parts["baseline"] = intercept
    parts["log_odds"] = parts.sum(axis=1)
    expected = scorer.estimator.predict_proba(features)[:, 1]
    implied = 1.0 / (1.0 + np.exp(-parts["log_odds"].to_numpy()))
    if not np.allclose(implied, expected, atol=1e-9):
        raise ValueError("contributions do not reproduce the model's probabilities")
    return parts


def explain_user(scorer: ChurnScorer, usage: pd.DataFrame) -> pd.DataFrame:
    """A readable breakdown of one user's score, largest effects first.

    Parameters
    ----------
    scorer
        The loaded churn model bundle.
    usage
        Raw usage of exactly one user.

    Returns
    -------
    DataFrame
        ``feature`` (readable name), ``value`` (the user's raw value), and
        ``contribution`` (change in log-odds versus an average user),
        sorted by absolute contribution.
    """

    if len(usage) != 1:
        raise ValueError("explain_user takes exactly one user")
    parts = churn_contributions(scorer, usage).iloc[0]
    raw = features_from_usage(usage).iloc[0]
    table = pd.DataFrame(
        {
            "feature": [FEATURE_LABELS[name] for name in FEATURE_COLUMNS],
            "value": [float(raw[name]) for name in FEATURE_COLUMNS],
            "contribution": [float(parts[name]) for name in FEATURE_COLUMNS],
        }
    )
    order = table["contribution"].abs().sort_values(ascending=False).index
    return table.loc[order].reset_index(drop=True)


def baseline_probability(scorer: ChurnScorer) -> float:
    """Churn probability of an average development user (all ``z_j = 0``)."""

    return float(1.0 / (1.0 + np.exp(-_linear_parts(scorer)[2])))
