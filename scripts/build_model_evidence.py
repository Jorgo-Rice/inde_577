"""Recompute the cross-family model comparison and save it for the console.

Every churn notebook (02-08) compared its selected student model with student
softmax regression on the same 15 development folds: 5-fold stratified CV
repeated 3 times with seed 438, scored by average precision (AP). This script
reruns each selected model, with the settings frozen in its notebook, on
those folds, so the whole comparison sits in one table, together with
scikit-learn references where the notebooks used identical settings. The test
users are not touched.

Usage (needs the real Waze CSV, see data/README.md)::

    uv run python scripts/build_model_evidence.py

It writes ``reports/model_evidence.json``. The run takes several minutes,
mostly for the student random forest.
"""

from __future__ import annotations

import json
import subprocess
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
from sklearn.base import BaseEstimator
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.model_selection import RepeatedStratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier

from dsm_project.algorithms import create_student_algorithm
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.experiments import split_supervised_task
from dsm_project.features import WazeFeatureBuilder

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/waze.toml"
OUTPUT = ROOT / "reports/model_evidence.json"
SEED = 438


def standardized(model: BaseEstimator) -> BaseEstimator:
    """Refit the scaler inside every training fold."""

    return make_pipeline(StandardScaler(), model)


def softmax() -> BaseEstimator:
    """The promoted model's settings (lambda = 0.1)."""

    return create_student_algorithm(
        "softmax_regression", l2_penalty=0.1, learning_rate=0.5
    )


def families(n_train: int) -> list[dict]:
    """Each notebook's selected student model and its trusted reference."""

    return [
        {
            "family": "Softmax regression",
            "notebook": "02, 08",
            "settings": "L2 penalty 0.1",
            "student": standardized(softmax()),
            "reference": None,
        },
        {
            "family": "k-nearest neighbors",
            "notebook": "02",
            "settings": "k = 301",
            "student": standardized(
                create_student_algorithm("k_nearest_neighbors", n_neighbors=301)
            ),
            "reference": standardized(
                KNeighborsClassifier(n_neighbors=301, algorithm="brute")
            ),
        },
        {
            "family": "Decision tree",
            "notebook": "03",
            "settings": "depth 4, at least 100 users per leaf",
            "student": create_student_algorithm(
                "decision_tree", max_depth=4, min_samples_leaf=100
            ),
            "reference": DecisionTreeClassifier(
                max_depth=4, min_samples_leaf=100, random_state=0
            ),
        },
        {
            "family": "Random forest",
            "notebook": "04",
            "settings": "200 trees, at least 100 users per leaf",
            "student": create_student_algorithm(
                "random_forest", n_estimators=200, min_samples_leaf=100, random_state=0
            ),
            "reference": RandomForestClassifier(
                n_estimators=200, min_samples_leaf=100, random_state=0, n_jobs=1
            ),
        },
        {
            "family": "Gradient boosting",
            "notebook": "04, 08",
            "settings": "200 stumps, learning rate 0.1",
            "student": create_student_algorithm(
                "gradient_boosting", n_estimators=200, learning_rate=0.1, max_depth=1
            ),
            "reference": GradientBoostingClassifier(
                n_estimators=200, learning_rate=0.1, max_depth=1, random_state=0
            ),
        },
        {
            "family": "Softmax + 13 engineered features",
            "notebook": "05",
            "settings": "L2 penalty 0.1",
            "student": make_pipeline(WazeFeatureBuilder(), StandardScaler(), softmax()),
            "reference": None,
        },
        {
            "family": "Linear SVM",
            "notebook": "07",
            "settings": "hinge loss, balanced classes, L2 penalty 0.1",
            "student": standardized(
                create_student_algorithm(
                    "linear_svm", l2_penalty=0.1, class_weight="balanced"
                )
            ),
            "reference": standardized(
                LinearSVC(
                    C=1 / (n_train * 0.1),
                    loss="hinge",
                    class_weight="balanced",
                    max_iter=20_000,
                    random_state=0,
                )
            ),
        },
        {
            "family": "Neural network",
            "notebook": "07, 08",
            "settings": "16 hidden units, alpha 0.01",
            "student": standardized(
                create_student_algorithm(
                    "neural_network",
                    hidden_layer_sizes=(16,),
                    alpha=1e-2,
                    random_state=0,
                )
            ),
            "reference": standardized(
                MLPClassifier((16,), alpha=1e-2, random_state=0, max_iter=500)
            ),
        },
    ]


def _revision() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main() -> None:
    """Score every family on the shared folds and write the results file."""

    config = load_config(CONFIG)
    dataset = load_project_dataset(config)
    split = split_supervised_task(dataset, config, task_name="classification")
    dev_x, dev_y = split.train_features, split.train_targets
    folds = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    fold_list = list(folds.split(dev_x, dev_y))
    n_train = int(len(dev_y) * 0.8)

    def fold_ap(model: BaseEstimator) -> np.ndarray:
        return cross_val_score(
            model, dev_x, dev_y, cv=fold_list, scoring="average_precision"
        )

    baseline = np.array([dev_y.iloc[test].mean() for _, test in fold_list])
    rows, softmax_ap = [], None
    for family in families(n_train):
        started = time.perf_counter()
        student = fold_ap(family["student"])
        reference = (
            fold_ap(family["reference"]) if family["reference"] is not None else None
        )
        if softmax_ap is None:
            softmax_ap = student
        gap = student - softmax_ap
        rows.append(
            {
                "family": family["family"],
                "notebook": family["notebook"],
                "settings": family["settings"],
                "fold_ap": student.round(6).tolist(),
                "mean_ap": float(student.mean()),
                "gap_to_softmax": float(gap.mean()),
                "sd_of_gap": float(gap.std()),
                "folds_better_than_softmax": int((gap > 0).sum()),
                "reference_mean_ap": (
                    None if reference is None else float(reference.mean())
                ),
            }
        )
        print(
            f"{family['family']:<34} AP {student.mean():.4f}  "
            f"gap {gap.mean():+.4f}  ({time.perf_counter() - started:.0f} s)"
        )

    evidence = {
        "schema_version": 1,
        "generated_at": datetime.now(tz=UTC).isoformat(timespec="seconds"),
        "source_revision": _revision(),
        "data_sha256": str(config.dataset.get("sha256", "")),
        "protocol": {
            "users": "development users only (the test users are not used)",
            "development_users": int(len(dev_y)),
            "folds": "5-fold stratified CV repeated 3 times, seed 438 (15 folds)",
            "metric": "average precision (AP)",
            "comparison": "paired: each model's AP minus softmax regression's on "
            "the same fold",
        },
        "baseline": {
            "family": "No model (churn rate)",
            "mean_ap": float(baseline.mean()),
        },
        "families": rows,
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"Saved {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
