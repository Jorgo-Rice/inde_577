"""Behavior segments, a 2-D map of users, and the users who fit no pattern.

Everything here is fitted on the development users, without churn labels,
and then applied to the test users, as in notebooks 06 and 10:

- **Space.** The segmenter's own transformation: ``log1p`` of the ten usage
  measurements, standardized with the development users' mean and spread.
- **Segments.** The promoted bundle's k-means segmenter (three named
  segments, notebook 06).
- **Map.** Student PCA with two components. On the Waze data the first
  axis tracks app opens and drives, the second active and driving days. A
  principal axis has no natural sign, so each is oriented to point toward
  more of its measurement (:data:`AXIS_ANCHORS`). The map is only a picture;
  segments and DBSCAN work in all ten dimensions.
- **Unusual users.** Student DBSCAN with ``eps = 2.0`` and
  ``min_samples = 20`` (chosen in notebook 10 from the k-distance curve).
  A test user is *unusual* when they are not within ``eps`` of any core
  development user, i.e. DBSCAN would call them noise.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from dsm_project.algorithms import DBSCAN, PCA
from dsm_project.data.waze import USAGE_COLUMNS
from dsm_project.segments import UserSegmenter

DBSCAN_EPS = 2.0
DBSCAN_MIN_SAMPLES = 20
AXIS_ANCHORS = ("sessions", "activity_days")


@dataclass(frozen=True)
class SegmentMap:
    """Map coordinates and unusual-user flags for the scored users.

    Attributes
    ----------
    points
        One row per scored user: ``pc1``, ``pc2``, ``segment``, ``unusual``,
        ``churned``, ``churn_probability``, and ``flagged_for_outreach``.
    explained_variance_ratio
        Share of the standardized usage variance kept by each map axis.
    development_unusual_share
        Share of development users DBSCAN labeled noise.
    """

    points: pd.DataFrame
    explained_variance_ratio: tuple[float, float]
    development_unusual_share: float


def _standardized(segmenter: UserSegmenter, users: pd.DataFrame) -> np.ndarray:
    logged = np.log1p(users.loc[:, list(USAGE_COLUMNS)].astype(float))
    return segmenter.scaler_.transform(logged)


def build_segment_map(
    segmenter: UserSegmenter,
    development: pd.DataFrame,
    scored: pd.DataFrame,
    *,
    eps: float = DBSCAN_EPS,
    min_samples: int = DBSCAN_MIN_SAMPLES,
) -> SegmentMap:
    """Fit the map and DBSCAN on development users and place the scored users.

    Parameters
    ----------
    segmenter
        The fitted segmenter from the model bundle.
    development
        Development users with the ten usage columns.
    scored
        Scored users with the usage columns, ``segment``, ``churned``,
        ``churn_probability``, and ``flagged_for_outreach``.
    eps, min_samples
        DBSCAN settings.

    Returns
    -------
    SegmentMap
        Coordinates and flags for every scored user.
    """

    reference = _standardized(segmenter, development)
    target = _standardized(segmenter, scored)
    pca = PCA(2).fit(reference)
    signs = np.ones(2)
    reference_coordinates = pca.transform(reference)
    for axis, anchor in enumerate(AXIS_ANCHORS):
        column = list(USAGE_COLUMNS).index(anchor)
        if np.corrcoef(reference_coordinates[:, axis], reference[:, column])[0, 1] < 0:
            signs[axis] = -1.0
    coordinates = pca.transform(target) * signs
    dbscan = DBSCAN(eps, min_samples=min_samples).fit(reference)
    unusual = dbscan.predict(target) == -1
    points = pd.DataFrame(
        {
            "pc1": coordinates[:, 0],
            "pc2": coordinates[:, 1],
            "segment": scored["segment"].to_numpy(),
            "unusual": unusual,
            "churned": scored["churned"].to_numpy(),
            "churn_probability": scored["churn_probability"].to_numpy(),
            "flagged_for_outreach": scored["flagged_for_outreach"].to_numpy(),
        },
        index=scored.index,
    )
    ratio = pca.explained_variance_ratio_
    return SegmentMap(
        points=points,
        explained_variance_ratio=(float(ratio[0]), float(ratio[1])),
        development_unusual_share=float(np.mean(dbscan.labels_ == -1)),
    )


def segment_summary(scored: pd.DataFrame) -> pd.DataFrame:
    """Size, churn, outreach, and typical usage of each segment.

    Parameters
    ----------
    scored
        Scored users with usage columns, ``segment``, ``churned``, and
        ``flagged_for_outreach``.

    Returns
    -------
    DataFrame
        Per segment: users, share of users, churn rate, share flagged, share
        of all churners, share of all flags, and median active days, driving
        days, sessions, and days since sign-up.
    """

    grouped = scored.groupby("segment")
    churners = max(int(scored["churned"].sum()), 1)
    flags = max(int(scored["flagged_for_outreach"].sum()), 1)
    table = pd.DataFrame(
        {
            "users": grouped.size(),
            "share of users": grouped.size() / len(scored),
            "churn rate": grouped["churned"].mean(),
            "share flagged": grouped["flagged_for_outreach"].mean(),
            "share of all churners": grouped["churned"].sum() / churners,
            "share of all flags": grouped["flagged_for_outreach"].sum() / flags,
            "median active days": grouped["activity_days"].median(),
            "median driving days": grouped["driving_days"].median(),
            "median app opens": grouped["sessions"].median(),
            "median days since sign-up": grouped["n_days_after_onboarding"].median(),
        }
    )
    table.index.name = "segment"
    return table


def unusual_summary(points: pd.DataFrame) -> pd.DataFrame:
    """Churn and outreach of unusual users versus everyone else.

    Parameters
    ----------
    points
        :attr:`SegmentMap.points`.

    Returns
    -------
    DataFrame
        For ``"unusual"`` and ``"everyone else"``: users, churn rate, share
        flagged, and mean churn probability.
    """

    group = np.where(points["unusual"], "unusual", "everyone else")
    grouped = points.groupby(group)
    table = pd.DataFrame(
        {
            "users": grouped.size(),
            "churn rate": grouped["churned"].mean(),
            "share flagged": grouped["flagged_for_outreach"].mean(),
            "mean churn probability": grouped["churn_probability"].mean(),
        }
    )
    return table.reindex(["unusual", "everyone else"]).dropna(how="all")
