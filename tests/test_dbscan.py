"""Tests for the student DBSCAN implementation and its helpers."""

import numpy as np
import pytest
from sklearn.cluster import DBSCAN as TrustedDBSCAN
from sklearn.datasets import make_moons
from sklearn.metrics import adjusted_rand_score

from dsm_project.algorithms import DBSCAN, KMeans, create_student_algorithm
from dsm_project.algorithms.student.unsupervised import (
    k_distances,
    radius_neighborhoods,
)


@pytest.fixture
def moons():
    rows, truth = make_moons(400, noise=0.06, random_state=0)
    scatter = np.random.default_rng(0).uniform(-1.5, 2.5, size=(30, 2))
    return np.vstack([rows, scatter]), truth


# A line with two groups of three and one isolated point:
#   0 1 2        10 11 12                  50
LINE = np.array([[0.0], [1.0], [2.0], [10.0], [11.0], [12.0], [50.0]])


def test_core_border_and_noise_on_a_hand_computable_line() -> None:
    # eps = 1.5: the middle of each group sees itself and both neighbors (3 rows),
    # the ends see only two, and 50 sees only itself.
    model = DBSCAN(1.5, min_samples=3).fit(LINE)

    np.testing.assert_array_equal(model.core_sample_indices_, [1, 4])
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, -1])
    np.testing.assert_array_equal(model.n_neighbors_, [2, 3, 2, 2, 3, 2, 1])
    np.testing.assert_array_equal(model.components_, [[1.0], [11.0]])
    assert model.n_clusters_ == 2
    assert model.n_noise_ == 1


def test_raising_min_samples_turns_everything_into_noise() -> None:
    model = DBSCAN(1.5, min_samples=4).fit(LINE)
    assert model.n_clusters_ == 0
    assert model.n_noise_ == len(LINE)
    assert model.components_.shape == (0, 1)
    np.testing.assert_array_equal(model.predict(LINE), -1)


def test_min_samples_one_gives_connected_components_of_the_eps_graph() -> None:
    # Every row is core, so clusters are the groups linked by gaps <= eps.
    model = DBSCAN(1.5, min_samples=1).fit(LINE)
    np.testing.assert_array_equal(model.labels_, [0, 0, 0, 1, 1, 1, 2])
    assert model.n_noise_ == 0


def test_radius_neighborhoods_include_self_and_respect_the_boundary() -> None:
    neighborhoods = radius_neighborhoods(LINE, 1.0)
    # A gap of exactly eps counts as a neighbor (the neighborhood is closed).
    np.testing.assert_array_equal(neighborhoods[0], [0, 1])
    np.testing.assert_array_equal(neighborhoods[1], [0, 1, 2])
    np.testing.assert_array_equal(neighborhoods[6], [6])


@pytest.mark.parametrize(
    ("eps", "min_samples"), [(0.1, 5), (0.15, 10), (0.2, 4), (0.05, 3)]
)
def test_matches_trusted_dbscan_exactly(moons, eps, min_samples) -> None:
    rows, _ = moons
    student = DBSCAN(eps, min_samples=min_samples).fit(rows)
    trusted = TrustedDBSCAN(eps=eps, min_samples=min_samples).fit(rows)

    np.testing.assert_array_equal(
        student.core_sample_indices_, trusted.core_sample_indices_
    )
    np.testing.assert_array_equal(student.labels_ == -1, trusted.labels_ == -1)
    assert adjusted_rand_score(student.labels_, trusted.labels_) == pytest.approx(1.0)
    np.testing.assert_allclose(student.components_, trusted.components_)


def test_finds_non_convex_clusters_that_kmeans_cannot(moons) -> None:
    rows, truth = moons
    on_moons = slice(0, len(truth))
    dbscan = DBSCAN(0.15, min_samples=5).fit(rows)
    kmeans = KMeans(2, random_state=0).fit(rows)

    assert dbscan.n_clusters_ == 2
    assert adjusted_rand_score(truth, dbscan.labels_[on_moons]) > 0.95
    assert adjusted_rand_score(truth, kmeans.labels_[on_moons]) < 0.6
    # Most of the uniform scatter is recognized as noise.
    assert np.mean(dbscan.labels_[len(truth) :] == -1) > 0.5


def test_k_distances_identify_core_rows(moons) -> None:
    rows, _ = moons
    eps, min_samples = 0.12, 6
    model = DBSCAN(eps, min_samples=min_samples).fit(rows)
    reach = k_distances(rows, min_samples)

    is_core = np.isin(np.arange(len(rows)), model.core_sample_indices_)
    # Away from rounding at the boundary, core <=> k-distance <= eps.
    clear = np.abs(reach - eps) > 1e-9
    np.testing.assert_array_equal(is_core[clear], reach[clear] <= eps)
    # k = 1 is the row itself (zero up to rounding in the distance expansion).
    np.testing.assert_allclose(k_distances(rows, 1), 0.0, atol=1e-6)
    np.testing.assert_allclose(k_distances(LINE, 2), [1, 1, 1, 1, 1, 1, 38])


def test_result_does_not_depend_on_chunk_size(moons) -> None:
    rows, _ = moons
    small = DBSCAN(0.12, min_samples=5, chunk_size=7).fit(rows)
    large = DBSCAN(0.12, min_samples=5, chunk_size=10_000).fit(rows)
    np.testing.assert_array_equal(small.labels_, large.labels_)
    np.testing.assert_allclose(k_distances(rows, 5, chunk_size=3), k_distances(rows, 5))


def test_core_and_noise_rows_do_not_depend_on_row_order(moons) -> None:
    rows, _ = moons
    order = np.random.default_rng(1).permutation(len(rows))
    original = DBSCAN(0.12, min_samples=5).fit(rows)
    shuffled = DBSCAN(0.12, min_samples=5).fit(rows[order])

    np.testing.assert_array_equal(
        np.sort(order[shuffled.core_sample_indices_]), original.core_sample_indices_
    )
    np.testing.assert_array_equal(
        shuffled.labels_ == -1, (original.labels_ == -1)[order]
    )
    assert adjusted_rand_score(original.labels_[order], shuffled.labels_) > 0.99


def test_fit_predict_and_predict_agree_with_training_labels(moons) -> None:
    rows, _ = moons
    model = DBSCAN(0.12, min_samples=5)
    labels = model.fit_predict(rows)
    np.testing.assert_array_equal(labels, model.labels_)

    predicted = model.predict(rows)
    core = model.core_sample_indices_
    noise = model.labels_ == -1
    # Core rows are their own nearest core row; noise rows are out of reach.
    np.testing.assert_array_equal(predicted[core], model.labels_[core])
    np.testing.assert_array_equal(predicted[noise], -1)


def test_predict_places_new_rows_near_a_core_row_or_calls_them_noise() -> None:
    model = DBSCAN(1.5, min_samples=3).fit(LINE)
    new = np.array([[1.4], [12.4], [30.0], [-0.6]])
    # 1.4 is within 1.5 of core row 1; 12.4 within 1.5 of core row 11;
    # 30 is far from everything; -0.6 is 1.6 from the nearest core row.
    np.testing.assert_array_equal(model.predict(new), [0, 1, -1, -1])


def test_is_registered_and_reproducible(moons) -> None:
    rows, _ = moons
    first = create_student_algorithm("dbscan", eps=0.12, min_samples=5).fit(rows)
    second = DBSCAN(0.12, min_samples=5).fit(rows)
    np.testing.assert_array_equal(first.labels_, second.labels_)


@pytest.mark.parametrize(
    "parameters",
    [
        {"eps": 0.0},
        {"eps": -1.0},
        {"eps": float("nan")},
        {"eps": float("inf")},
        {"eps": True},
        {"eps": "0.5"},
        {"min_samples": 0},
        {"min_samples": 2.5},
        {"chunk_size": 0},
    ],
)
def test_rejects_invalid_hyperparameters(parameters) -> None:
    with pytest.raises(ValueError):
        DBSCAN(**parameters)


def test_rejects_bad_data_and_early_use() -> None:
    with pytest.raises(RuntimeError, match="fit must be called"):
        DBSCAN().predict([[0.0]])
    with pytest.raises(ValueError, match="finite"):
        DBSCAN().fit([[0.0], [np.nan]])
    with pytest.raises(ValueError, match="two-dimensional"):
        DBSCAN().fit([0.0, 1.0])
    with pytest.raises(ValueError, match="two-dimensional"):
        DBSCAN().fit(np.empty((0, 2)))
    model = DBSCAN(1.5, min_samples=3).fit(LINE)
    with pytest.raises(ValueError, match="wrong shape"):
        model.predict([[0.0, 1.0]])
    with pytest.raises(ValueError, match="k must be"):
        k_distances(LINE, 0)
    with pytest.raises(ValueError, match="k must be"):
        k_distances(LINE, 8)
