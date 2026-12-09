"""Hardening tests for the student LinearRegression and SoftmaxRegression.

Hyperparameters are checked both in ``__init__`` and at the start of ``fit``
(so ``set_params`` cannot smuggle in bad values), unfitted use raises an error
that scikit-learn recognizes, and bad labels or feature counts are rejected.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import ConvergenceWarning
from sklearn.exceptions import NotFittedError as SklearnNotFittedError
from sklearn.utils.validation import check_is_fitted

from dsm_project.algorithms.student.linear_regression import LinearRegression
from dsm_project.algorithms.student.logistic import SoftmaxRegression


def _regression_data() -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(7)
    features = rng.normal(size=(40, 3))
    targets = features @ np.array([1.0, -0.5, 2.0]) + 0.3
    return features, targets


def _classification_data(classes: int = 3) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(11)
    features = rng.normal(size=(60, 2))
    labels = np.arange(60) % classes
    return features + labels[:, None], labels


LINEAR_INVALID = [
    ("alpha", -1.0),
    ("alpha", float("nan")),
    ("alpha", float("inf")),
    ("alpha", True),
    ("alpha", "1.0"),
    ("solver", "normal_equations"),
    ("solver", None),
    ("learning_rate", 0.0),
    ("learning_rate", -0.1),
    ("learning_rate", float("nan")),
    ("learning_rate", float("inf")),
    ("learning_rate", False),
    ("max_iter", 0),
    ("max_iter", 2.5),
    ("max_iter", 10.0),
    ("max_iter", True),
    ("tol", -1e-3),
    ("tol", float("nan")),
    ("tol", float("inf")),
]

SOFTMAX_INVALID = [
    ("learning_rate", 0.0),
    ("learning_rate", -1.0),
    ("learning_rate", float("nan")),
    ("learning_rate", float("inf")),
    ("learning_rate", True),
    ("max_iterations", 0),
    ("max_iterations", 2.5),
    ("max_iterations", 100.0),
    ("max_iterations", True),
    ("tolerance", -1.0),
    ("tolerance", float("nan")),
    ("tolerance", float("inf")),
    ("l2_penalty", -0.1),
    ("l2_penalty", float("nan")),
    ("l2_penalty", float("inf")),
    ("l2_penalty", True),
    ("class_weight", "auto"),
    ("class_weight", {0: 0.0}),
    ("class_weight", {0: float("nan")}),
    ("class_weight", {0: float("inf")}),
    ("class_weight", {0: True}),
    ("class_weight", [1.0, 2.0]),
]


@pytest.mark.parametrize(("name", "value"), LINEAR_INVALID)
def test_linear_regression_rejects_invalid_hyperparameter_at_construction(
    name, value
) -> None:
    with pytest.raises(ValueError):
        LinearRegression(**{name: value})


@pytest.mark.parametrize(("name", "value"), LINEAR_INVALID)
def test_linear_regression_rechecks_hyperparameters_in_fit(name, value) -> None:
    features, targets = _regression_data()
    model = LinearRegression().set_params(**{name: value})
    with pytest.raises(ValueError):
        model.fit(features, targets)
    assert not hasattr(model, "coef_")


@pytest.mark.parametrize(("name", "value"), SOFTMAX_INVALID)
def test_softmax_rejects_invalid_hyperparameter_at_construction(name, value) -> None:
    with pytest.raises(ValueError):
        SoftmaxRegression(**{name: value})


@pytest.mark.parametrize(("name", "value"), SOFTMAX_INVALID)
def test_softmax_rechecks_hyperparameters_in_fit(name, value) -> None:
    features, labels = _classification_data()
    model = SoftmaxRegression().set_params(**{name: value})
    with pytest.raises(ValueError):
        model.fit(features, labels)
    assert not hasattr(model, "coef_")


def test_set_params_on_fitted_model_is_rechecked_and_messages_are_kept() -> None:
    features, targets = _regression_data()
    model = LinearRegression().fit(features, targets)
    model.set_params(alpha=-1)
    with pytest.raises(ValueError, match="alpha must be a finite nonnegative"):
        model.fit(features, targets)

    features, labels = _classification_data()
    softmax = SoftmaxRegression(max_iterations=20).fit(features, labels)
    softmax.set_params(max_iterations=2.5)
    with pytest.raises(ValueError, match="max_iterations"):
        softmax.fit(features, labels)


def test_numpy_scalar_hyperparameters_are_accepted() -> None:
    features, targets = _regression_data()
    linear = LinearRegression(
        alpha=np.int64(1),
        solver="gradient_descent",
        learning_rate=np.float64(0.1),
        max_iter=np.int32(50),
        tol=np.float32(1e-12),
    )
    with pytest.warns(ConvergenceWarning):
        linear.fit(features, targets)
    assert linear.n_iter_ == 50
    reference = LinearRegression(alpha=1.0).fit(features, targets)
    np.testing.assert_array_equal(
        LinearRegression(alpha=np.int64(1)).fit(features, targets).coef_,
        reference.coef_,
    )

    features, labels = _classification_data()
    softmax = SoftmaxRegression(
        learning_rate=np.float64(0.1),
        max_iterations=np.int64(30),
        tolerance=np.float64(1e-6),
        l2_penalty=np.int16(0),
        class_weight={0: np.float64(2.0), 1: np.int64(1)},
    ).fit(features, labels)
    plain = SoftmaxRegression(max_iterations=30, class_weight={0: 2.0, 1: 1.0}).fit(
        features, labels
    )
    np.testing.assert_array_equal(softmax.coef_, plain.coef_)
    assert softmax.n_iter_ == plain.n_iter_


@pytest.mark.parametrize(
    "factory", [LinearRegression, SoftmaxRegression], ids=["linear", "softmax"]
)
def test_unfitted_use_raises_sklearn_and_runtime_not_fitted_error(factory) -> None:
    model = factory()
    methods = ["predict"]
    if factory is SoftmaxRegression:
        methods += ["predict_proba", "decision_function", "class_scores"]
    for method in methods:
        with pytest.raises(SklearnNotFittedError, match="fit must be called") as info:
            getattr(model, method)([[0.0, 1.0]])
        assert isinstance(info.value, RuntimeError)
    with pytest.raises(SklearnNotFittedError):
        check_is_fitted(model)


def test_check_is_fitted_accepts_fitted_models() -> None:
    features, targets = _regression_data()
    check_is_fitted(LinearRegression().fit(features, targets))
    check_is_fitted(LinearRegression(solver="gradient_descent").fit(features, targets))
    features, labels = _classification_data()
    check_is_fitted(SoftmaxRegression(max_iterations=10).fit(features, labels))


@pytest.mark.parametrize(
    "labels",
    [
        np.array([0.0, 1.0, np.nan, 1.0]),
        np.array([0.0, 1.0, np.inf, 1.0]),
        np.array(["a", "b", None, "a"], dtype=object),
        np.array([1.0, np.nan, 2.0, 1.0], dtype=object),
    ],
    ids=["nan", "inf", "none", "object-nan"],
)
def test_softmax_rejects_missing_labels(labels) -> None:
    features = np.arange(8.0).reshape(4, 2)
    with pytest.raises(ValueError, match="missing"):
        SoftmaxRegression().fit(features, labels)


@pytest.mark.parametrize("labels", [[3, 3, 3, 3], ["x", "x", "x", "x"]])
def test_softmax_rejects_single_class(labels) -> None:
    features = np.arange(8.0).reshape(4, 2)
    with pytest.raises(ValueError, match="two distinct classes"):
        SoftmaxRegression().fit(features, labels)


def test_wrong_feature_count_at_prediction_is_rejected() -> None:
    features, targets = _regression_data()
    linear = LinearRegression().fit(features, targets)
    with pytest.raises(ValueError, match="expected 3 features, got 2"):
        linear.predict(features[:, :2])

    features, labels = _classification_data()
    softmax = SoftmaxRegression(max_iterations=10).fit(features, labels)
    for method in ("predict", "predict_proba", "decision_function"):
        with pytest.raises(ValueError, match="wrong shape"):
            getattr(softmax, method)(np.ones((3, 5)))


def test_binary_softmax_is_sigmoid_logistic_regression() -> None:
    features, labels = _classification_data(classes=2)
    model = SoftmaxRegression(max_iterations=200).fit(features, labels)
    log_odds = model.decision_function(features)
    np.testing.assert_allclose(
        model.predict_proba(features)[:, 1], 1.0 / (1.0 + np.exp(-log_odds))
    )
