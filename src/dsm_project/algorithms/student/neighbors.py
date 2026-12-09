"""k-nearest-neighbors classification written from first principles.

Mathematical contract
---------------------
Given training pairs :math:`(x_j, y_j)` and a query point :math:`x`, let
:math:`N_k(x)` be the indices of the ``k`` training points closest to ``x``
under a distance :math:`d`. The classifier predicts

.. math::

    \\hat{y}(x) = \\arg\\max_{c} \\sum_{j \\in N_k(x)} w_j \\, \\mathbb{1}[y_j = c],

where :math:`w_j = 1` for uniform voting and :math:`w_j = 1 / d(x, x_j)` for
distance weighting. "Fitting" only stores the training set, so all cost is paid
at prediction time: :math:`O(m n d)` to score ``m`` queries against ``n``
stored rows in ``d`` dimensions.

Tie-breaking is deterministic. Equidistant neighbors are ordered by training
row index (a stable sort), and tied votes go to the smallest label in
``classes_``.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student._checks import (
    check_choice,
    check_classification_targets,
    check_feature_count,
    check_features,
    check_fitted,
    check_int,
)

_METRICS = ("euclidean", "manhattan")
_WEIGHTS = ("uniform", "distance")
#: Upper bound on query-by-training-by-feature differences held in memory at
#: once (about 64 MB of float64).
_BLOCK_ELEMENTS = 8_000_000


def pairwise_distances(
    queries: NDArray[np.float64],
    references: NDArray[np.float64],
    metric: str = "euclidean",
) -> NDArray[np.float64]:
    """Return the matrix of distances between every query and reference row.

    Parameters
    ----------
    queries : ndarray of shape (m, d)
        Rows to measure distances from.
    references : ndarray of shape (n, d)
        Rows to measure distances to.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        ``"euclidean"`` is :math:`\\sqrt{\\sum_f (q_f - r_f)^2}`;
        ``"manhattan"`` is :math:`\\sum_f |q_f - r_f|`.

    Returns
    -------
    ndarray of shape (m, n)
        Entry ``(i, j)`` is the distance from ``queries[i]`` to
        ``references[j]``.

    Raises
    ------
    ValueError
        If ``metric`` is not a supported distance.
    """

    check_choice("metric", metric, _METRICS)
    differences = queries[:, np.newaxis, :] - references[np.newaxis, :, :]
    if metric == "euclidean":
        return np.sqrt(np.sum(differences**2, axis=2))
    return np.sum(np.abs(differences), axis=2)


class KNearestNeighborsClassifier(ClassifierMixin, BaseEstimator):
    """Classify each query by a vote among its ``k`` nearest training rows.

    Parameters
    ----------
    n_neighbors : int, default=5
        Positive number of neighbors ``k`` that vote. It may not exceed the
        number of training rows.
    metric : {"euclidean", "manhattan"}, default="euclidean"
        Distance used to rank training rows.
    weights : {"uniform", "distance"}, default="uniform"
        ``"uniform"`` gives each neighbor one vote; ``"distance"`` weights
        votes by inverse distance. Exact duplicates of a query (distance zero)
        then decide the vote on their own.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
        Sorted class labels seen during ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    training_features_ : ndarray of shape (n_samples, n_features)
        Copy of the validated training features; queries are compared with
        these rows.
    encoded_targets_ : ndarray of shape (n_samples,)
        Each training row's label as an index into ``classes_``.

    Raises
    ------
    ValueError
        If a hyperparameter is invalid (checked here and again in ``fit``).

    Notes
    -----
    Distances are only meaningful when features share comparable units, so
    standardize features (inside a pipeline, after the train/test split)
    before fitting.
    """

    def __init__(
        self,
        *,
        n_neighbors: int = 5,
        metric: str = "euclidean",
        weights: str = "uniform",
    ) -> None:
        self.n_neighbors = n_neighbors
        self.metric = metric
        self.weights = weights
        self._validate_params()

    def _validate_params(self) -> None:
        """Raise ``ValueError`` if any hyperparameter is invalid."""

        check_int(
            "n_neighbors",
            self.n_neighbors,
            minimum=1,
            message="n_neighbors must be a positive integer",
        )
        check_choice("metric", self.metric, _METRICS)
        check_choice("weights", self.weights, _WEIGHTS)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Store a validated copy of the training data.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training features.
        targets : array-like of shape (n_samples,)
            Class labels; at least two distinct, non-missing labels.

        Returns
        -------
        self : KNearestNeighborsClassifier
            The fitted classifier.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, the features are not a finite
            nonempty 2-D array, the labels are missing or have fewer than two
            classes, or ``n_neighbors`` exceeds the number of training rows.
        """

        self._validate_params()
        array = check_features(features)
        classes, encoded = check_classification_targets(targets, array.shape[0])
        if self.n_neighbors > array.shape[0]:
            raise ValueError("n_neighbors cannot exceed the number of training rows")
        self.classes_, self.encoded_targets_ = classes, encoded
        self.training_features_ = array.copy()
        self.n_features_in_ = array.shape[1]
        return self

    def kneighbors(
        self, features: ArrayLike
    ) -> tuple[NDArray[np.float64], NDArray[np.intp]]:
        """Return distances to and training indices of each query's neighbors.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        distances : ndarray of shape (m, n_neighbors)
            Distances to the neighbors, nearest first.
        indices : ndarray of shape (m, n_neighbors)
            Row indices into ``training_features_``; equidistant neighbors are
            ordered by row index.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_fitted(self, "training_features_")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        # Score queries in blocks so memory stays O(block * n * d) rather than
        # O(m * n * d); results are identical to scoring all rows at once.
        block = max(1, _BLOCK_ELEMENTS // max(1, self.training_features_.size))
        all_distances, all_indices = [], []
        for start in range(0, array.shape[0], block):
            distances = pairwise_distances(
                array[start : start + block], self.training_features_, self.metric
            )
            order = np.argsort(distances, axis=1, kind="stable")[:, : self.n_neighbors]
            all_distances.append(np.take_along_axis(distances, order, axis=1))
            all_indices.append(order)
        return np.vstack(all_distances), np.vstack(all_indices)

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return normalized (weighted) vote shares for each class.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m, K)
            Share of the neighbors' (weighted) votes per class; columns
            follow ``classes_`` and each row sums to one.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        distances, indices = self.kneighbors(features)
        neighbor_classes = self.encoded_targets_[indices]
        if self.weights == "uniform":
            vote_weights = np.ones_like(distances)
        else:
            exact = distances == 0.0
            with np.errstate(divide="ignore"):
                vote_weights = np.where(exact, 0.0, 1.0 / distances)
            has_exact = exact.any(axis=1)
            vote_weights[has_exact] = exact[has_exact].astype(float)

        votes = np.zeros((distances.shape[0], self.classes_.size), dtype=float)
        rows = np.repeat(np.arange(distances.shape[0]), self.n_neighbors)
        np.add.at(votes, (rows, neighbor_classes.ravel()), vote_weights.ravel())
        return votes / votes.sum(axis=1, keepdims=True)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the winning label for each query row.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m,)
            Label with the largest vote share; ties go to the smallest label.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]
