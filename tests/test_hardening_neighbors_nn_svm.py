"""Hardening tests for the KNN, neural-network, and linear SVM estimators.

They cover hyperparameter validation (at construction and again at ``fit``,
so values changed with ``set_params`` are caught), use before ``fit``, label
and feature checks, and the documented fitted state.
"""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted

from dsm_project.algorithms.student import (
    KNearestNeighborsClassifier,
    LinearSVM,
    NeuralNetworkClassifier,
)

FEATURES = np.array(
    [[0.0, 0.0], [0.2, 0.1], [0.1, 0.3], [1.0, 1.0], [0.9, 1.2], [1.1, 0.8]]
)
LABELS = np.array([0, 0, 0, 1, 1, 1])


def _knn(**parameters):
    return KNearestNeighborsClassifier(**{"n_neighbors": 3, **parameters})


def _network(**parameters):
    defaults = {"hidden_layer_sizes": (4,), "max_epochs": 3, "random_state": 0}
    return NeuralNetworkClassifier(**{**defaults, **parameters})


def _svm(**parameters):
    return LinearSVM(**{"max_iterations": 20, **parameters})


FACTORIES = [_knn, _network, _svm]

INVALID = [
    (_knn, {"n_neighbors": 0}),
    (_knn, {"n_neighbors": -3}),
    (_knn, {"n_neighbors": 2.0}),
    (_knn, {"n_neighbors": 2.5}),
    (_knn, {"n_neighbors": True}),
    (_knn, {"n_neighbors": np.nan}),
    (_knn, {"n_neighbors": "3"}),
    (_knn, {"metric": "cosine"}),
    (_knn, {"metric": True}),
    (_knn, {"weights": "rank"}),
    (_knn, {"weights": None}),
    (_network, {"hidden_layer_sizes": ()}),
    (_network, {"hidden_layer_sizes": (0,)}),
    (_network, {"hidden_layer_sizes": (4.0,)}),
    (_network, {"hidden_layer_sizes": (True,)}),
    (_network, {"hidden_layer_sizes": 8}),
    (_network, {"hidden_layer_sizes": "8"}),
    (_network, {"alpha": -1.0}),
    (_network, {"alpha": np.nan}),
    (_network, {"alpha": np.inf}),
    (_network, {"alpha": True}),
    (_network, {"learning_rate": 0.0}),
    (_network, {"learning_rate": np.nan}),
    (_network, {"learning_rate": np.inf}),
    (_network, {"batch_size": 0}),
    (_network, {"batch_size": 16.0}),
    (_network, {"batch_size": True}),
    (_network, {"max_epochs": 0}),
    (_network, {"max_epochs": 2.5}),
    (_network, {"n_iter_no_change": 0}),
    (_network, {"tol": -1.0}),
    (_network, {"tol": np.nan}),
    (_network, {"tol": False}),
    (_network, {"random_state": -1}),
    (_network, {"random_state": 1.5}),
    (_network, {"random_state": True}),
    (_svm, {"l2_penalty": 0.0}),
    (_svm, {"l2_penalty": np.nan}),
    (_svm, {"l2_penalty": np.inf}),
    (_svm, {"l2_penalty": True}),
    (_svm, {"learning_rate": -1.0}),
    (_svm, {"learning_rate": np.nan}),
    (_svm, {"max_iterations": 0}),
    (_svm, {"max_iterations": 10.0}),
    (_svm, {"max_iterations": True}),
    (_svm, {"class_weight": "auto"}),
    (_svm, {"class_weight": {1: 0.0}}),
    (_svm, {"class_weight": {1: np.nan}}),
    (_svm, {"class_weight": {1: np.inf}}),
    (_svm, {"class_weight": {1: True}}),
]


def _case_id(case) -> str:
    factory, parameters = case
    return f"{factory.__name__[1:]}-{parameters!r}"


@pytest.mark.parametrize("case", INVALID, ids=[_case_id(c) for c in INVALID])
def test_invalid_hyperparameters_are_rejected_at_construction(case) -> None:
    factory, parameters = case
    with pytest.raises(ValueError):
        factory(**parameters)


@pytest.mark.parametrize("case", INVALID, ids=[_case_id(c) for c in INVALID])
def test_invalid_hyperparameters_set_later_are_rejected_at_fit(case) -> None:
    factory, parameters = case
    model = factory().set_params(**parameters)  # set_params does not validate
    with pytest.raises(ValueError):
        model.fit(FEATURES, LABELS)


def test_knn_zero_neighbors_via_set_params_no_longer_fits_silently() -> None:
    model = KNearestNeighborsClassifier().set_params(n_neighbors=0)
    with pytest.raises(ValueError, match="n_neighbors must be a positive integer"):
        model.fit(FEATURES, LABELS)
    assert not hasattr(model, "training_features_")


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (_knn, {"n_neighbors": np.int64(3)}),
        (_knn, {"n_neighbors": np.int32(2)}),
        (_network, {"hidden_layer_sizes": (np.int64(8),)}),
        (_network, {"hidden_layer_sizes": np.array([4, 3])}),
        (_network, {"batch_size": np.int64(4)}),
        (_network, {"max_epochs": np.int64(3)}),
        (_network, {"n_iter_no_change": np.int32(2)}),
        (_network, {"random_state": np.int64(5)}),
        (_network, {"alpha": np.float64(1e-3), "learning_rate": np.float32(0.01)}),
        (_svm, {"max_iterations": np.int64(15)}),
        (_svm, {"l2_penalty": np.float64(0.1), "class_weight": {0: np.int64(2)}}),
    ],
)
def test_numpy_scalar_hyperparameters_are_accepted(factory, parameters) -> None:
    model = factory(**parameters).fit(FEATURES, LABELS)
    assert model.predict(FEATURES).shape == LABELS.shape


def test_numpy_integer_hyperparameters_give_the_same_network() -> None:
    plain = NeuralNetworkClassifier((8,), max_epochs=5, batch_size=4, random_state=1)
    numpy = NeuralNetworkClassifier(
        (np.int64(8),), max_epochs=np.int64(5), batch_size=np.int64(4),
        random_state=np.int64(1),
    )  # fmt: skip
    np.testing.assert_array_equal(
        plain.fit(FEATURES, LABELS).predict_proba(FEATURES),
        numpy.fit(FEATURES, LABELS).predict_proba(FEATURES),
    )


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_use_before_fit_raises_not_fitted_error(factory, method) -> None:
    model = factory()
    if not hasattr(model, method):
        pytest.skip(f"{type(model).__name__} has no {method}")
    with pytest.raises(NotFittedError, match="fit must be called") as caught:
        getattr(model, method)(FEATURES)
    assert isinstance(caught.value, RuntimeError)
    with pytest.raises(NotFittedError):
        check_is_fitted(model)


def test_knn_kneighbors_before_fit_raises_not_fitted_error() -> None:
    with pytest.raises(RuntimeError, match="fit must be called") as caught:
        _knn().kneighbors(FEATURES)
    assert isinstance(caught.value, NotFittedError)


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize(
    "labels",
    [
        np.array([0.0, 0.0, np.nan, 1.0, 1.0, 1.0]),
        np.array(["a", "a", None, "b", "b", "b"], dtype=object),
        np.array([0.0, 0.0, 0.0, 1.0, np.inf, 1.0]),
    ],
    ids=["nan", "none", "inf"],
)
def test_missing_labels_are_rejected(factory, labels) -> None:
    with pytest.raises(ValueError, match="missing"):
        factory().fit(FEATURES, labels)


@pytest.mark.parametrize("factory", FACTORIES)
def test_single_class_labels_are_rejected(factory) -> None:
    with pytest.raises(ValueError, match="two"):
        factory().fit(FEATURES, np.ones(6, dtype=int))


@pytest.mark.parametrize("factory", FACTORIES)
def test_mismatched_label_count_is_rejected(factory) -> None:
    with pytest.raises(ValueError, match="one label per observation"):
        factory().fit(FEATURES, LABELS[:-1])


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize("method", ["predict", "predict_proba", "decision_function"])
def test_wrong_feature_count_at_prediction_is_rejected(factory, method) -> None:
    model = factory().fit(FEATURES, LABELS)
    if not hasattr(model, method):
        pytest.skip(f"{type(model).__name__} has no {method}")
    with pytest.raises(ValueError, match="wrong shape"):
        getattr(model, method)(np.ones((2, 3)))


@pytest.mark.parametrize("factory", FACTORIES)
@pytest.mark.parametrize(
    "features", [np.array([[np.nan, 1.0]]), np.array([[np.inf, 1.0]]), np.ones(2)]
)
def test_invalid_features_at_prediction_are_rejected(factory, features) -> None:
    model = factory().fit(FEATURES, LABELS)
    with pytest.raises(ValueError, match="finite|two-dimensional"):
        model.predict(features)


@pytest.mark.parametrize("factory", FACTORIES)
def test_check_is_fitted_passes_after_fit(factory) -> None:
    model = factory().fit(FEATURES, LABELS)
    check_is_fitted(model)
    assert model.n_features_in_ == 2
    np.testing.assert_array_equal(model.classes_, [0, 1])


def test_knn_exposes_documented_fitted_state() -> None:
    labels = np.array(["b", "b", "a", "c", "c", "a"])
    model = _knn().fit(FEATURES, labels)

    np.testing.assert_array_equal(model.training_features_, FEATURES)
    assert model.training_features_ is not FEATURES  # a copy is stored
    np.testing.assert_array_equal(model.classes_, ["a", "b", "c"])
    np.testing.assert_array_equal(model.encoded_targets_, [1, 1, 0, 2, 2, 0])
    np.testing.assert_array_equal(model.classes_[model.encoded_targets_], labels)
    assert not hasattr(model, "_training_features")
    assert not hasattr(model, "_encoded_targets")

    doc = KNearestNeighborsClassifier.__doc__
    for attribute in ("training_features_", "encoded_targets_", "classes_",
                      "n_features_in_"):  # fmt: skip
        assert f"{attribute} :" in doc


_SMALL = {KNearestNeighborsClassifier: {"n_neighbors": 3}}


@pytest.mark.parametrize(
    ("estimator", "attributes"),
    [
        (
            KNearestNeighborsClassifier,
            ("classes_", "n_features_in_", "training_features_", "encoded_targets_"),
        ),
        (
            NeuralNetworkClassifier,
            ("classes_", "n_features_in_", "parameters_", "loss_curve_", "n_epochs_"),
        ),
        (
            LinearSVM,
            (
                "classes_",
                "n_features_in_",
                "coef_",
                "intercept_",
                "objective_",
                "objective_history_",
                "best_iteration_",
            ),
        ),
    ],
)
def test_every_fitted_attribute_is_documented(estimator, attributes) -> None:
    doc = estimator.__doc__
    model = estimator().set_params(**_SMALL.get(estimator, {})).fit(FEATURES, LABELS)
    fitted = {name for name in vars(model) if name.endswith("_")}
    assert fitted == set(attributes)
    for attribute in attributes:
        assert f"{attribute} :" in doc


def test_svm_rejects_more_than_two_classes() -> None:
    with pytest.raises(ValueError, match="exactly two classes"):
        _svm().fit(FEATURES, [0, 0, 1, 1, 2, 2])
