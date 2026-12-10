"""Why this model: the cross-family comparison and the sealed-test results.

Two kinds of evidence back the promoted model:

- **Development comparison** (``reports/model_evidence.json``, written by
  ``scripts/build_model_evidence.py``): every model family's selected
  settings from notebooks 02-07, scored on the same 15 development folds and
  compared with softmax regression fold by fold.
- **Sealed-test results**, computed here from the test users' scores:
  ranking (average precision and the precision-recall curve), calibration,
  and the confusion matrix at the frozen threshold.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_curve

from dsm_project.evaluation import brier_score, calibration_table

REQUIRED_FAMILY_FIELDS = {
    "family",
    "notebook",
    "settings",
    "fold_ap",
    "mean_ap",
    "gap_to_softmax",
    "sd_of_gap",
    "folds_better_than_softmax",
    "reference_mean_ap",
}


@dataclass(frozen=True)
class ModelEvidence:
    """The development comparison across model families.

    Attributes
    ----------
    families
        One row per family: notebook, settings, mean AP, paired gap to
        softmax regression and its spread, folds better than softmax, and the
        scikit-learn reference's mean AP where one was run.
    fold_ap
        Long table of every family's AP on every fold.
    baseline_ap
        AP of predicting the churn rate for everyone (no skill).
    protocol
        How the comparison was run.
    generated_at, source_revision
        When and from which commit the file was produced.
    """

    families: pd.DataFrame
    fold_ap: pd.DataFrame
    baseline_ap: float
    protocol: dict[str, Any]
    generated_at: str
    source_revision: str


def load_model_evidence(path: str | Path) -> ModelEvidence:
    """Read and check ``reports/model_evidence.json``.

    Parameters
    ----------
    path
        Location of the results file.

    Returns
    -------
    ModelEvidence
        The parsed comparison.

    Raises
    ------
    FileNotFoundError
        If the file does not exist.
    ValueError
        If it does not follow the expected layout.
    """

    document = json.loads(Path(path).read_text())
    if document.get("schema_version") != 1:
        raise ValueError("unsupported model evidence schema")
    rows = document.get("families", [])
    if not rows or any(REQUIRED_FAMILY_FIELDS - set(row) for row in rows):
        raise ValueError("model evidence families are missing fields")
    if rows[0]["family"] != "Softmax regression":
        raise ValueError("the first family must be the softmax regression baseline")
    families = pd.DataFrame(rows).drop(columns="fold_ap").set_index("family")
    fold_ap = pd.DataFrame(
        [
            {"family": row["family"], "fold": fold + 1, "ap": float(value)}
            for row in rows
            for fold, value in enumerate(row["fold_ap"])
        ]
    )
    return ModelEvidence(
        families=families,
        fold_ap=fold_ap,
        baseline_ap=float(document["baseline"]["mean_ap"]),
        protocol=dict(document["protocol"]),
        generated_at=str(document["generated_at"]),
        source_revision=str(document["source_revision"]),
    )


@dataclass(frozen=True)
class HoldoutPerformance:
    """How the frozen model did on the test users.

    Attributes
    ----------
    metrics
        Average precision, base rate, lift, precision and recall at the
        threshold, share flagged, and Brier score.
    pr_curve
        Precision and recall at every threshold, with the threshold.
    calibration
        Mean predicted probability versus observed churn rate in ten
        equal-size groups.
    confusion
        Counts of contacted and missed churners and retained users, as a
        2 x 2 table (rows: actual, columns: decision).
    """

    metrics: dict[str, float]
    pr_curve: pd.DataFrame
    calibration: pd.DataFrame
    confusion: pd.DataFrame


def holdout_performance(scored: pd.DataFrame, threshold: float) -> HoldoutPerformance:
    """Ranking, calibration, and decision quality on the scored test users.

    Parameters
    ----------
    scored
        Users with ``churned`` and ``churn_probability``.
    threshold
        The decision threshold.

    Returns
    -------
    HoldoutPerformance
        Metrics and the tables behind the charts.
    """

    observed = scored["churned"].to_numpy().astype(int)
    probability = scored["churn_probability"].to_numpy(dtype=float)
    flagged = probability >= threshold
    hits = int(np.sum(flagged & (observed == 1)))
    ap = float(average_precision_score(observed, probability))
    base = float(observed.mean())
    precision, recall, cuts = precision_recall_curve(observed, probability)
    curve = pd.DataFrame(
        {
            "recall": recall[:-1],
            "precision": precision[:-1],
            "threshold": cuts,
        }
    )
    confusion = pd.DataFrame(
        [
            [hits, int(np.sum(~flagged & (observed == 1)))],
            [
                int(np.sum(flagged & (observed == 0))),
                int(np.sum(~flagged & (observed == 0))),
            ],
        ],
        index=pd.Index(["Churned", "Retained"], name="actual"),
        columns=pd.Index(["Contacted", "Not contacted"], name="decision"),
    )
    metrics = {
        "average_precision": ap,
        "base_rate": base,
        "lift": ap / base if base > 0 else float("nan"),
        "precision_at_threshold": float(hits / flagged.sum()) if flagged.any() else 0.0,
        "recall_at_threshold": float(hits / observed.sum()) if observed.any() else 0.0,
        "share_flagged": float(flagged.mean()),
        "brier_score": brier_score(observed, probability),
        "brier_score_no_skill": base * (1 - base),
    }
    return HoldoutPerformance(
        metrics=metrics,
        pr_curve=curve,
        calibration=calibration_table(observed, probability, bins=10),
        confusion=confusion,
    )
