"""Mathematical and failure-mode tests for project-owned algorithms."""

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import (
    BatchLinearRegressor,
    MajorityClassifier,
    MeanRegressor,
    create_student_algorithm,
    registered_student_algorithms,
)


def test_baselines_learn_only_training_target_summaries() -> None:
    features = [[0.0], [1.0], [2.0]]

    regressor = MeanRegressor().fit(features, [1.0, 4.0, 7.0])
    classifier = MajorityClassifier().fit(features, ["a", "a", "b"])

    np.testing.assert_allclose(regressor.predict([[10.0], [20.0]]), [4.0, 4.0])
    np.testing.assert_array_equal(classifier.predict([[10.0]]), ["a"])


def test_batch_linear_regression_recovers_an_affine_rule() -> None:
    features = np.linspace(-1.0, 1.0, 80).reshape(-1, 1)
    targets = 1.25 + 2.5 * features[:, 0]
    model = BatchLinearRegressor(learning_rate=0.1, tolerance=1e-10).fit(
        features, targets
    )

    np.testing.assert_allclose(model.coef_, [2.5], atol=1e-5)
    assert model.intercept_ == pytest.approx(1.25, abs=1e-5)
    assert model.loss_history_[-1] < model.loss_history_[0]


def test_batch_linear_regression_agrees_with_trusted_solver() -> None:
    rng = np.random.default_rng(438)
    features = rng.normal(size=(120, 3))
    targets = features @ np.array([0.7, -1.2, 2.1]) + 0.4
    transparent = BatchLinearRegressor(learning_rate=0.08).fit(features, targets)
    trusted = LinearRegression().fit(features, targets)

    np.testing.assert_allclose(
        transparent.predict(features), trusted.predict(features), atol=1e-4
    )


def test_estimators_reject_use_before_fit() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        MeanRegressor().predict([[1.0]])


def test_student_registry_exposes_only_explicit_implementations() -> None:
    assert registered_student_algorithms() == (
        "batch_linear_regression",
        "dbscan",
        "decision_tree",
        "gradient_boosting",
        "k_means",
        "k_nearest_neighbors",
        "linear_regression",
        "linear_svm",
        "logistic_regression",
        "neural_network",
        "pca",
        "random_forest",
        "random_forest_regressor",
        "regression_tree",
        "softmax_regression",
    )
    estimator = create_student_algorithm("batch_linear_regression", learning_rate=0.05)
    assert isinstance(estimator, BatchLinearRegressor)

    with pytest.raises(ValueError, match="Unknown student algorithm"):
        create_student_algorithm("not_a_registered_algorithm")


def test_batch_linear_regressor_composes_with_sklearn_pipeline() -> None:
    features = np.arange(12, dtype=float).reshape(-1, 1)
    targets = 2.0 * features[:, 0] - 1.0
    pipeline = make_pipeline(
        StandardScaler(),
        BatchLinearRegressor(learning_rate=0.05),
    ).fit(features, targets)

    assert pipeline.predict(features).shape == targets.shape
    assert pipeline.get_params()["batchlinearregressor__learning_rate"] == 0.05


def test_baselines_are_cloneable_for_cross_validation() -> None:
    from sklearn.model_selection import cross_val_score

    features = np.arange(20, dtype=float).reshape(-1, 1)
    labels = np.array([0] * 12 + [1] * 8)
    scores = cross_val_score(
        MajorityClassifier(), features, labels, cv=4, scoring="balanced_accuracy"
    )

    np.testing.assert_allclose(scores, 0.5)


def test_every_registered_classifier_reports_use_before_fit_clearly() -> None:
    import pytest as _pytest

    from dsm_project.algorithms import STUDENT_ALGORITHMS

    classifiers = [
        name
        for name, factory in STUDENT_ALGORITHMS.items()
        if hasattr(factory, "predict")
        and name not in {"batch_linear_regression", "k_means"}
    ]
    assert len(classifiers) >= 7
    for name in classifiers:
        with _pytest.raises(RuntimeError, match="fit must be called"):
            create_student_algorithm(name).predict([[0.0, 1.0]])
