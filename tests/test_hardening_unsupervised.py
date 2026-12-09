"""Hyperparameter, fitted-state, and API hardening for the unsupervised models."""

from __future__ import annotations

import numpy as np
import pytest
from sklearn.base import ClusterMixin, TransformerMixin, clone
from sklearn.exceptions import NotFittedError as SklearnNotFittedError
from sklearn.utils.validation import check_is_fitted

from dsm_project.algorithms.student._checks import NotFittedError
from dsm_project.algorithms.student.unsupervised import (
    DBSCAN,
    PCA,
    KMeans,
    k_distances,
    kmeans_plus_plus,
    radius_neighborhoods,
    squared_distances,
)

ROWS = np.array(
    [
        [0.0, 0.0],
        [0.2, 0.1],
        [0.1, 0.3],
        [5.0, 5.0],
        [5.2, 4.9],
        [4.9, 5.1],
        [10.0, 0.0],
    ]
)


# --------------------------------------------------------------------------
# set_params(invalid) is caught by fit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "parameters"),
    [
        (KMeans(2), {"n_clusters": 0}),
        (KMeans(2), {"n_init": 0}),
        (KMeans(2), {"max_iter": -1}),
        (KMeans(2), {"tol": -1.0}),
        (KMeans(2), {"tol": float("nan")}),
        (KMeans(2), {"init": "random"}),
        (KMeans(2), {"init": [[np.nan, np.nan], [np.nan, np.nan]]}),
        (KMeans(2), {"random_state": -3}),
        (DBSCAN(), {"eps": -1}),
        (DBSCAN(), {"eps": 0.0}),
        (DBSCAN(), {"eps": float("inf")}),
        (DBSCAN(), {"min_samples": 0}),
        (DBSCAN(), {"chunk_size": 0}),
        (PCA(), {"n_components": 0}),
        (PCA(), {"n_components": 1.5}),
    ],
)
def test_invalid_set_params_are_rejected_at_fit(model, parameters) -> None:
    model.set_params(**parameters)
    with pytest.raises(ValueError):
        model.fit(ROWS)


def test_dbscan_negative_eps_via_set_params_no_longer_runs() -> None:
    with pytest.raises(ValueError, match="eps must be a positive finite number"):
        DBSCAN().set_params(eps=-1).fit(ROWS)


def test_pca_zero_components_via_set_params_no_longer_runs() -> None:
    with pytest.raises(ValueError, match="n_components must be a positive integer"):
        PCA().set_params(n_components=0).fit(ROWS)


# --------------------------------------------------------------------------
# Constructor validation: NaN, infinity, bools, non-integer floats
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("factory", "parameters"),
    [
        (KMeans, {"n_clusters": True}),
        (KMeans, {"n_clusters": 2.0}),
        (KMeans, {"n_init": False}),
        (KMeans, {"max_iter": 10.5}),
        (KMeans, {"tol": float("nan")}),
        (KMeans, {"tol": float("inf")}),
        (KMeans, {"tol": True}),
        (KMeans, {"random_state": True}),
        (KMeans, {"init": None}),
        (KMeans, {"init": "k-means"}),
        (DBSCAN, {"eps": float("nan")}),
        (DBSCAN, {"eps": True}),
        (DBSCAN, {"min_samples": True}),
        (DBSCAN, {"min_samples": 3.0}),
        (DBSCAN, {"chunk_size": 2.5}),
        (PCA, {"n_components": True}),
        (PCA, {"n_components": 2.0}),
        (PCA, {"n_components": np.nan}),
    ],
)
def test_bad_hyperparameter_types_are_rejected(factory, parameters) -> None:
    with pytest.raises(ValueError):
        factory(**parameters)


def test_numpy_integers_and_reals_are_accepted() -> None:
    kmeans = KMeans(
        np.int64(2),
        n_init=np.int32(3),
        max_iter=np.int16(50),
        tol=np.float32(1e-3),
        random_state=np.int64(0),
    ).fit(ROWS)
    assert kmeans.cluster_centers_.shape == (2, 2)
    dbscan = DBSCAN(np.float64(0.5), min_samples=np.int64(2), chunk_size=np.int8(3))
    assert dbscan.fit(ROWS).n_clusters_ == 2
    pca = PCA(np.int64(1)).fit(ROWS)
    assert pca.n_components_ == 1
    assert k_distances(ROWS, np.int64(2), chunk_size=np.int32(2)).shape == (7,)


def test_kmeans_accepts_generator_random_state_and_fixed_init() -> None:
    model = KMeans(2, random_state=np.random.default_rng(0)).fit(ROWS)
    assert model.labels_.shape == (7,)
    fixed = KMeans(2, init=np.array([[0.0, 0.0], [5.0, 5.0]])).fit(ROWS)
    assert fixed.n_iter_ >= 1


def test_estimators_still_clone() -> None:
    for model in (
        KMeans(2, init=np.array([[0.0, 0.0], [5.0, 5.0]])),
        DBSCAN(0.7, min_samples=2),
        PCA(1),
    ):
        clone(model)


# --------------------------------------------------------------------------
# KMeans init arrays
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "init",
    [
        [[np.nan, np.nan], [np.nan, np.nan]],
        [[0.0, 0.0], [np.inf, 1.0]],
        [[0.0, 0.0], [1.0, -np.inf]],
    ],
)
def test_kmeans_rejects_non_finite_init(init) -> None:
    with pytest.raises(ValueError, match="init centers must contain only finite"):
        KMeans(2, init=init)


def test_kmeans_rejects_init_with_wrong_shape() -> None:
    with pytest.raises(ValueError, match="init centers"):
        KMeans(3, init=[[0.0, 0.0], [1.0, 1.0]])
    with pytest.raises(ValueError, match="init centers"):
        KMeans(2, init=[0.0, 1.0])
    with pytest.raises(ValueError, match="init centers"):
        KMeans(2, init=[[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]).fit(ROWS)


# --------------------------------------------------------------------------
# Use before fit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "method", "action"),
    [
        (KMeans(2), "predict", "predict"),
        (KMeans(2), "transform", "transform"),
        (KMeans(2), "score", "score"),
        (DBSCAN(), "predict", "predict"),
        (PCA(), "transform", "transform"),
        (PCA(), "inverse_transform", "inverse_transform"),
    ],
)
def test_use_before_fit_raises_not_fitted_error(model, method, action) -> None:
    with pytest.raises(NotFittedError, match=f"fit must be called before {action}"):
        getattr(model, method)(ROWS)
    with pytest.raises(SklearnNotFittedError):
        getattr(model, method)(ROWS)
    with pytest.raises(RuntimeError):
        getattr(model, method)(ROWS)


@pytest.mark.parametrize("model", [KMeans(2), DBSCAN(), PCA()])
def test_check_is_fitted_agrees(model) -> None:
    with pytest.raises(SklearnNotFittedError):
        check_is_fitted(model)
    model.fit(ROWS)
    check_is_fitted(model)


# --------------------------------------------------------------------------
# KMeans as a transformer
# --------------------------------------------------------------------------


def test_kmeans_is_a_transformer_and_a_clusterer() -> None:
    model = KMeans(2, random_state=0)
    assert isinstance(model, TransformerMixin)
    assert isinstance(model, ClusterMixin)
    np.testing.assert_array_equal(
        KMeans(2, random_state=0).fit_transform(ROWS),
        KMeans(2, random_state=0).fit(ROWS).transform(ROWS),
    )
    np.testing.assert_array_equal(
        KMeans(2, random_state=0).fit_predict(ROWS),
        KMeans(2, random_state=0).fit(ROWS).labels_,
    )
    fitted = KMeans(2, random_state=0).fit(ROWS)
    assert fitted.score(ROWS) == pytest.approx(-fitted.inertia_)


# --------------------------------------------------------------------------
# Feature count after fit
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model", "method"),
    [
        (KMeans(2, random_state=0), "predict"),
        (KMeans(2, random_state=0), "transform"),
        (KMeans(2, random_state=0), "score"),
        (DBSCAN(0.5, min_samples=2), "predict"),
        (PCA(1), "transform"),
    ],
)
def test_wrong_feature_count_is_rejected(model, method) -> None:
    model.fit(ROWS)
    with pytest.raises(ValueError, match="wrong shape"):
        getattr(model, method)(np.zeros((3, 3)))


def test_prediction_inputs_must_be_finite() -> None:
    model = KMeans(2, random_state=0).fit(ROWS)
    with pytest.raises(ValueError, match="finite"):
        model.predict([[np.nan, 0.0]])
    with pytest.raises(ValueError, match="finite"):
        PCA().fit(ROWS).transform([[np.inf, 0.0]])


# --------------------------------------------------------------------------
# Public helper functions
# --------------------------------------------------------------------------


def test_helper_functions_validate_their_arguments() -> None:
    with pytest.raises(ValueError, match="same number of columns"):
        squared_distances(ROWS, np.zeros((2, 3)))
    with pytest.raises(ValueError, match="two-dimensional"):
        squared_distances(ROWS[0], ROWS)
    with pytest.raises(ValueError, match="k must be"):
        kmeans_plus_plus(ROWS, 0, np.random.default_rng(0))
    with pytest.raises(ValueError, match="k must be"):
        kmeans_plus_plus(ROWS, 8, np.random.default_rng(0))
    with pytest.raises(ValueError, match="eps"):
        radius_neighborhoods(ROWS, -1.0)
    with pytest.raises(ValueError, match="eps"):
        radius_neighborhoods(ROWS, 0.0)
    with pytest.raises(ValueError, match="eps"):
        radius_neighborhoods(ROWS, float("nan"))
    with pytest.raises(ValueError, match="chunk_size"):
        radius_neighborhoods(ROWS, 1.0, chunk_size=0)
    with pytest.raises(ValueError, match="k must be"):
        k_distances(ROWS, True)
    with pytest.raises(ValueError, match="k must be"):
        k_distances(ROWS, 2.0)
    with pytest.raises(ValueError, match="chunk_size"):
        k_distances(ROWS, 2, chunk_size=1.5)


def test_helper_functions_accept_valid_arguments() -> None:
    np.testing.assert_array_equal(
        squared_distances(ROWS, ROWS[:1])[:, 0], np.sum(ROWS**2, axis=1)
    )
    centers = kmeans_plus_plus(ROWS, np.int64(3), np.random.default_rng(0))
    assert centers.shape == (3, 2)
    neighborhoods = radius_neighborhoods(ROWS, 1e-6, chunk_size=np.int64(2))
    assert [list(members) for members in neighborhoods] == [[i] for i in range(7)]
    np.testing.assert_allclose(k_distances(ROWS, 1), np.zeros(7), atol=1e-6)
