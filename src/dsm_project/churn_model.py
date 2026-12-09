"""The promoted Waze churn model: definition, training, and versioned artifact.

Model selection (notebook 08) froze these choices on development data before
the sealed test set was opened:

- **Model:** student softmax regression on the 11 standardized raw features,
  L2 penalty 0.1. It tied boosted stumps and the neural network on ranking and
  calibration and is the simplest, fastest, and most interpretable.
- **Decision:** flag a user when churn probability is at least the break-even
  probability of :data:`DEFAULT_ECONOMICS` (illustrative PM assumptions:
  $0.50 per contact, $10 per saved user, 20% save rate, so 0.25).

:func:`train_churn_model` fits the model on the development users, scores the
sealed test users once through the shared evaluation boundary, and writes a
model bundle whose metadata records the version, threshold policy, test
results, data checksum, and source revision. The bundle also holds the
behavior segmenter (fitted on the same development users) and the range of
each usage input seen in training, so a served score comes with the user's
segment and a warning when an input lies outside what the model has seen.

:func:`load_churn_scorer` loads a bundle for scoring new users; the API and
the app both score through it.
"""

from __future__ import annotations

import subprocess
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms.student.logistic import SoftmaxRegression
from dsm_project.artifacts import load_bundle, save_bundle
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.waze import FEATURE_COLUMNS, USAGE_COLUMNS, features_from_usage
from dsm_project.evaluation import (
    OutreachEconomics,
    ThresholdedClassifier,
    brier_score,
    expected_outreach_value,
    precision_recall_at,
)
from dsm_project.experiments import (
    evaluate_supervised_estimator,
    split_supervised_task,
)
from dsm_project.segments import UserSegmenter

MODEL_NAME = "student-softmax-churn"
MODEL_VERSION = "1.0.0"
DEFAULT_ECONOMICS = OutreachEconomics(
    cost_per_contact=0.5, value_per_saved_user=10.0, save_rate=0.2
)
SEGMENTER_FILE = "segmenter.joblib"


def build_churn_estimator(threshold: float) -> ThresholdedClassifier:
    """Unfitted promoted model: scaling, softmax regression, frozen threshold."""

    pipeline = make_pipeline(
        StandardScaler(), SoftmaxRegression(l2_penalty=0.1, learning_rate=0.5)
    )
    return ThresholdedClassifier(pipeline, threshold=threshold)


def _source_revision() -> str:
    try:
        completed = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=Path(__file__).parent,
        )
        return completed.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def train_churn_model(
    config_path: str | Path,
    output_directory: str | Path,
    economics: OutreachEconomics = DEFAULT_ECONOMICS,
) -> Path:
    """Train, evaluate once on the sealed test users, and save the bundle.

    Returns the bundle directory. The saved estimator is the model fitted on
    the development users, i.e. exactly the model whose test results are
    recorded in its metadata.
    """

    config = load_config(config_path)
    dataset = load_project_dataset(config)
    threshold = economics.break_even_probability
    result = evaluate_supervised_estimator(
        dataset,
        config,
        task_name="classification",
        estimator_name=MODEL_NAME,
        estimator=build_churn_estimator(threshold),
    )
    observed = np.asarray(result.observed)
    probability = result.estimator.predict_proba(result.holdout_features)[:, 1]
    precision, recall = precision_recall_at(observed, probability, threshold)
    test_metrics = {
        "average_precision": float(average_precision_score(observed, probability)),
        "churn_rate": float(observed.mean()),
        "recall_at_threshold": float(recall),
        "precision_at_threshold": float(precision),
        "share_flagged": float(np.mean(probability >= threshold)),
        "log_loss": float(log_loss(observed, probability, labels=[0, 1])),
        "brier_score": brier_score(observed, probability),
        "expected_value_per_user": expected_outreach_value(
            observed, probability, threshold, economics
        ),
    }
    development = split_supervised_task(
        dataset, config, task_name="classification"
    ).train_features
    segmenter = UserSegmenter(3, random_state=438).fit(development)
    extra = {
        "model_version": MODEL_VERSION,
        "decision_threshold": threshold,
        "positive_class": "churned",
        "threshold_policy": {"rule": "break-even probability", **asdict(economics)},
        "test_metrics": test_metrics,
        "data_sha256": str(config.dataset.get("sha256", "")) or None,
        "source_revision": _source_revision(),
        "selection_record": "notebooks/08-waze-churn-model-selection.ipynb",
        "segmenter": {
            "file": SEGMENTER_FILE,
            "segments": list(segmenter.segment_names_),
            "fitted_on": "development users, without churn labels",
        },
        "input_ranges": {
            column: [float(development[column].min()), float(development[column].max())]
            for column in USAGE_COLUMNS
        },
    }
    directory = save_bundle(
        result, dataset, config, output_directory, extra_metadata=extra
    )
    joblib.dump(segmenter, directory / SEGMENTER_FILE)
    return directory


@dataclass(frozen=True)
class ChurnScorer:
    """A loaded churn bundle that scores new users.

    :meth:`score` takes raw usage (the ten usage columns plus ``device``) and
    returns, per user, the churn probability, the outreach flag at the frozen
    threshold, the behavior segment, and the inputs that fall outside the
    range seen in training (input monitoring).
    """

    estimator: Any
    segmenter: UserSegmenter
    metadata: dict[str, Any]

    @property
    def model_name(self) -> str:
        """Name of the model, as recorded in the bundle metadata."""
        return str(self.metadata["model_name"])

    @property
    def model_version(self) -> str:
        """Version of the model, as recorded in the bundle metadata."""
        return str(self.metadata["model_version"])

    @property
    def decision_threshold(self) -> float:
        """Churn probability at or above which a user is flagged for outreach."""
        return float(self.metadata["decision_threshold"])

    def out_of_range(self, usage: pd.DataFrame) -> list[list[str]]:
        """Usage inputs outside the training range, listed per user."""

        ranges = self.metadata["input_ranges"]
        outside = pd.DataFrame(
            {
                column: (usage[column] < low) | (usage[column] > high)
                for column, (low, high) in ranges.items()
            },
            index=usage.index,
        )
        return [list(outside.columns[row]) for row in outside.to_numpy()]

    def score(self, usage: pd.DataFrame) -> pd.DataFrame:
        """Score users; one output row per input row, in the same order."""

        features = features_from_usage(usage)
        probability = self.estimator.predict_proba(features)[:, 1]
        return pd.DataFrame(
            {
                "churn_probability": probability,
                "flagged_for_outreach": self.estimator.predict(features).astype(bool),
                "segment": self.segmenter.predict(usage).to_numpy(),
                "out_of_range": self.out_of_range(usage),
            },
            index=usage.index,
        )


def load_churn_scorer(directory: str | Path) -> ChurnScorer:
    """Load a bundle written by :func:`train_churn_model` and check its contract.

    The service refuses to start (fails closed) rather than serve a bundle whose
    parts disagree: the segmenter file must be present, and the estimator's
    decision threshold must equal the ``decision_threshold`` in the metadata,
    so the identity the API reports is the rule it actually applies.

    Raises
    ------
    FileNotFoundError
        If the model, metadata, or segmenter file is missing.
    ValueError
        If the metadata lacks churn fields, the features differ from the Waze
        feature contract, or the thresholds disagree.
    """

    bundle = load_bundle(directory)
    metadata = bundle.metadata
    missing = {
        "model_version",
        "decision_threshold",
        "segmenter",
        "input_ranges",
    } - set(metadata)
    if missing:
        raise ValueError(f"Not a churn model bundle; missing: {sorted(missing)}")
    if tuple(metadata["feature_names"]) != FEATURE_COLUMNS:
        raise ValueError("Bundle features do not match the Waze feature contract")
    recorded = float(metadata["decision_threshold"])
    applied = getattr(bundle.estimator, "threshold", None)
    if applied is None or not np.isclose(float(applied), recorded):
        raise ValueError(
            f"Bundle threshold mismatch: metadata says {recorded}, "
            f"the estimator applies {applied}; rebuild the bundle with "
            "scripts/train_churn_model.py"
        )
    segmenter_path = Path(directory) / metadata["segmenter"]["file"]
    if not segmenter_path.is_file():
        raise FileNotFoundError(
            f"Incomplete churn bundle: segmenter file {segmenter_path.name} is missing"
        )
    segmenter = joblib.load(segmenter_path)
    return ChurnScorer(bundle.estimator, segmenter, metadata)
