"""Unsupervised learning: k-means, DBSCAN, and principal component analysis.

k-means
-------
Given rows :math:`x_1, \\dots, x_n` and a number of clusters :math:`k`, k-means
looks for centers :math:`\\mu_1, \\dots, \\mu_k` that minimize the **inertia**,
the total squared distance from each row to its nearest center:

.. math::

    J(\\mu) = \\sum_{i=1}^{n} \\min_{j} \\lVert x_i - \\mu_j \\rVert^2 .

Lloyd's algorithm alternates two steps that can only lower :math:`J`: assign
each row to its nearest center, then move each center to the mean of its rows.
It stops when no row changes cluster (or the centers stop moving). Because it
finds a *local* minimum, it is restarted ``n_init`` times from k-means++
starting centers (each new center drawn with probability proportional to its
squared distance from the centers already chosen) and the run with the lowest
inertia is kept.

DBSCAN
------
DBSCAN (Ester et al., 1996) defines clusters as regions of high density
instead of as groups around centers. With a radius :math:`\\varepsilon` and a
count ``min_samples``, the :math:`\\varepsilon`-neighborhood of a row is
:math:`N(x_i) = \\{x_j : \\lVert x_i - x_j \\rVert \\le \\varepsilon\\}`, which
includes :math:`x_i` itself. Then:

- a **core** row has :math:`|N(x_i)| \\ge` ``min_samples``;
- two core rows are in the same cluster when a chain of core rows connects
  them, each within :math:`\\varepsilon` of the next (density-connected);
- a **border** row is not core but lies within :math:`\\varepsilon` of a core
  row, and joins that core row's cluster;
- every other row is **noise**, labeled ``-1``.

The number of clusters is an output, not an input, clusters can have any
shape, and noise is reported rather than forced into a cluster. Core rows and
noise are determined uniquely by the data; only a border row within reach of
two clusters depends on processing order (it joins the first cluster that
reaches it), as in the original algorithm.

PCA
---
PCA finds orthogonal directions of maximum variance. With the centered data
matrix :math:`X_c = X - \\bar x` and its thin singular value decomposition
:math:`X_c = U S V^\\top`, the rows of :math:`V^\\top` are the principal
directions, :math:`X_c V` are the coordinates (scores), and the variance
explained by component :math:`j` is :math:`s_j^2 / (n - 1)`. Keeping the first
:math:`m` components gives the best rank-:math:`m` approximation of
:math:`X_c` in squared error. Signs of components are arbitrary; they are fixed
so the largest-magnitude entry of each component is positive, scikit-learn's
convention.
"""

from __future__ import annotations

from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClusterMixin, TransformerMixin

from dsm_project.algorithms.student._checks import (
    check_feature_count,
    check_features,
    check_fitted,
    check_int,
    check_real,
)


def _check_random_state(value: object) -> None:
    """Raise ``ValueError`` unless ``value`` is a valid NumPy seed (or ``None``)."""

    if value is None or isinstance(
        value, np.random.Generator | np.random.BitGenerator | np.random.SeedSequence
    ):
        return
    check_int(
        "random_state",
        value,
        minimum=0,
        message="random_state must be None, a nonnegative integer or a Generator",
    )


def _check_matrix(name: str, values: ArrayLike) -> NDArray[np.float64]:
    """Return ``values`` as a two-dimensional float array, or raise ``ValueError``."""

    array = np.asarray(values, dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a two-dimensional array")
    return array


def squared_distances(
    rows: NDArray[np.float64], centers: NDArray[np.float64]
) -> NDArray[np.float64]:
    r"""Return the matrix of squared Euclidean distances between two sets of rows.

    Uses the expansion
    :math:`\lVert x_i - c_j \rVert^2 = \lVert x_i \rVert^2 - 2 x_i^\top c_j
    + \lVert c_j \rVert^2`, so the whole matrix is one matrix product, and
    clips the tiny negative values that rounding can produce to zero.

    Parameters
    ----------
    rows : ndarray of shape (n, d)
        The rows :math:`x_i`.
    centers : ndarray of shape (k, d)
        The rows :math:`c_j` (cluster centers, or any second set of rows).

    Returns
    -------
    ndarray of shape (n, k)
        Entry ``(i, j)`` is :math:`\lVert x_i - c_j \rVert^2`, never negative.

    Raises
    ------
    ValueError
        If either input is not two-dimensional or they have different numbers
        of columns.
    """

    rows = _check_matrix("rows", rows)
    centers = _check_matrix("centers", centers)
    if rows.shape[1] != centers.shape[1]:
        raise ValueError("rows and centers must have the same number of columns")
    distances = (
        np.sum(rows**2, axis=1)[:, None]
        - 2.0 * rows @ centers.T
        + np.sum(centers**2, axis=1)[None, :]
    )
    return np.maximum(distances, 0.0)  # remove tiny negatives from rounding


def kmeans_plus_plus(
    rows: NDArray[np.float64], k: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    r"""Choose ``k`` starting centers with the k-means++ rule.

    The first center is a uniformly random row. Each later center is row
    :math:`i` with probability :math:`D(x_i)^2 / \sum_l D(x_l)^2`, where
    :math:`D(x)` is the distance from :math:`x` to the nearest center chosen so
    far. If every row already coincides with a chosen center (all
    :math:`D = 0`), the next center is again a uniformly random row.

    Parameters
    ----------
    rows : ndarray of shape (n, d)
        The data rows to choose centers from.
    k : int
        Number of centers, ``1 <= k <= n``.
    rng : numpy.random.Generator
        Source of randomness; draws are consumed in a fixed order, so the same
        generator state always gives the same centers.

    Returns
    -------
    ndarray of shape (k, d)
        The chosen centers (copies of data rows), in the order chosen.

    Raises
    ------
    ValueError
        If ``rows`` is not a nonempty two-dimensional array or ``k`` is not an
        integer between 1 and the number of rows.
    """

    rows = _check_matrix("rows", rows)
    if rows.shape[0] == 0:
        raise ValueError("rows must contain at least one row")
    check_int(
        "k",
        k,
        minimum=1,
        maximum=rows.shape[0],
        message="k must be an integer between 1 and the number of rows",
    )
    centers = [rows[rng.integers(rows.shape[0])]]
    closest = squared_distances(rows, np.asarray(centers))[:, 0]
    for _ in range(1, k):
        total = closest.sum()
        if total <= 0:  # every row coincides with a chosen center
            choice = rng.integers(rows.shape[0])
        else:
            choice = rng.choice(rows.shape[0], p=closest / total)
        centers.append(rows[choice])
        closest = np.minimum(closest, squared_distances(rows, rows[[choice]])[:, 0])
    return np.asarray(centers)


class KMeans(TransformerMixin, ClusterMixin, BaseEstimator):
    r"""k-means clustering with Lloyd's algorithm and k-means++ restarts.

    Minimizes the inertia :math:`J(\mu) = \sum_i \min_j \lVert x_i - \mu_j
    \rVert^2`. Each Lloyd iteration assigns every row to its nearest center and
    moves each center to the mean of its rows; a center left with no rows is
    moved to the row farthest from its own assigned center. A run stops when no
    row changes cluster, when the total squared center movement
    :math:`\sum_j \lVert \mu_j^{new} - \mu_j \rVert^2` is at most ``tol``
    times the mean per-feature variance of the data, or after ``max_iter``
    iterations. The final labels and inertia are recomputed from the final
    centers.

    Parameters
    ----------
    n_clusters : int, default=3
        Number of clusters :math:`k`, at least 1.
    n_init : int, default=10
        Number of restarts from different k-means++ starts; the lowest-inertia
        run is kept. Ignored (treated as 1) when ``init`` is an array.
    max_iter : int, default=300
        Maximum Lloyd iterations per restart, at least 1.
    tol : float, default=1e-4
        Nonnegative, finite convergence tolerance: stop when the total squared
        movement of the centers falls to ``tol`` times the mean feature
        variance (scikit-learn's convention); ``0`` runs until no row changes
        cluster.
    init : {"k-means++"} or array-like, default="k-means++"
        ``"k-means++"``, or an array of finite starting centers of shape
        ``(n_clusters, n_features)``.
    random_state : int, numpy.random.Generator or None, default=None
        Seed for the k-means++ starts (a nonnegative integer, a NumPy
        ``Generator``/``BitGenerator``/``SeedSequence``, or ``None``).

    Attributes
    ----------
    cluster_centers_ : ndarray of shape (n_clusters, n_features)
        Final centers of the kept run.
    labels_ : ndarray of shape (n_samples,)
        Index of the nearest final center for each training row.
    inertia_ : float
        Sum of squared distances from rows to their assigned center.
    n_iter_ : int
        Lloyd iterations used by the kept run.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, for values changed with
        ``set_params``) if a hyperparameter is invalid.
    """

    def __init__(
        self,
        n_clusters: int = 3,
        *,
        n_init: int = 10,
        max_iter: int = 300,
        tol: float = 1e-4,
        init: str | ArrayLike = "k-means++",
        random_state: int | None = None,
    ) -> None:
        self.n_clusters = n_clusters
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.init = init
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        check_int(
            "n_clusters",
            self.n_clusters,
            minimum=1,
            message="n_clusters must be a positive integer",
        )
        check_int(
            "n_init",
            self.n_init,
            minimum=1,
            message="n_init must be a positive integer",
        )
        check_int(
            "max_iter",
            self.max_iter,
            minimum=1,
            message="max_iter must be a positive integer",
        )
        check_real(
            "tol",
            self.tol,
            minimum=0.0,
            message="tol must be nonnegative and finite",
        )
        if isinstance(self.init, str):
            if self.init != "k-means++":
                raise ValueError("init must be 'k-means++' or an array of centers")
        else:
            try:
                start = np.asarray(self.init, dtype=float)
            except (TypeError, ValueError):
                raise ValueError(
                    "init must be 'k-means++' or an array of centers"
                ) from None
            if start.ndim != 2 or start.shape[0] != self.n_clusters:
                raise ValueError(
                    "init centers must have shape (n_clusters, n_features)"
                )
            if not np.isfinite(start).all():
                raise ValueError("init centers must contain only finite values")
        _check_random_state(self.random_state)

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Run ``n_init`` restarts of Lloyd's algorithm and keep the best.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training rows.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        KMeans
            The fitted model (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, the features are not a nonempty
            finite two-dimensional array, ``n_clusters`` exceeds the number of
            rows, or ``init`` does not have ``n_features`` columns.
        """

        self._validate_params()
        rows = check_features(features)
        if self.n_clusters > rows.shape[0]:
            raise ValueError("n_clusters cannot exceed the number of rows")
        rng = np.random.default_rng(self.random_state)
        threshold = self.tol * float(np.mean(np.var(rows, axis=0)))
        fixed_start = not isinstance(self.init, str)
        if fixed_start:
            start = np.asarray(self.init, dtype=float)
            if start.shape != (self.n_clusters, rows.shape[1]):
                raise ValueError(
                    "init centers must have shape (n_clusters, n_features)"
                )

        best = None
        for _ in range(1 if fixed_start else self.n_init):
            centers = (
                start.copy()
                if fixed_start
                else kmeans_plus_plus(rows, self.n_clusters, rng)
            )
            result = self._lloyd(rows, centers, threshold)
            if best is None or result[2] < best[2]:
                best = result
        self.cluster_centers_, self.labels_, self.inertia_, self.n_iter_ = best
        self.n_features_in_ = rows.shape[1]
        return self

    def _lloyd(
        self, rows: NDArray[np.float64], centers: NDArray[np.float64], threshold: float
    ) -> tuple[NDArray[np.float64], NDArray[np.intp], float, int]:
        labels = np.full(rows.shape[0], -1)
        iterations = 0
        for iterations in range(1, self.max_iter + 1):  # noqa: B007
            distances = squared_distances(rows, centers)
            new_labels = np.argmin(distances, axis=1)
            new_centers = centers.copy()
            for j in range(self.n_clusters):
                members = new_labels == j
                if members.any():
                    new_centers[j] = rows[members].mean(axis=0)
                else:
                    # Empty cluster: restart it at the row farthest from its center.
                    farthest = int(
                        np.argmax(distances[np.arange(rows.shape[0]), new_labels])
                    )
                    new_centers[j] = rows[farthest]
                    new_labels[farthest] = j
            shift = float(np.sum((new_centers - centers) ** 2))
            unchanged = np.array_equal(new_labels, labels)
            centers, labels = new_centers, new_labels
            if unchanged or shift <= threshold:
                break
        # Final assignment to the final centers, so labels and inertia agree.
        distances = squared_distances(rows, centers)
        labels = np.argmin(distances, axis=1)
        inertia = float(distances[np.arange(rows.shape[0]), labels].sum())
        return centers, labels, inertia, iterations

    def _check(self, features: ArrayLike, action: str) -> NDArray[np.float64]:
        check_fitted(self, "cluster_centers_", action)
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        return rows

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign each row to its nearest fitted center.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite rows to assign.

        Returns
        -------
        ndarray of shape (n_samples,)
            Index of the nearest center in ``cluster_centers_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the features are not a nonempty finite two-dimensional array or
            have a different number of columns than in ``fit``.
        """

        rows = self._check(features, "predict")
        return np.argmin(squared_distances(rows, self.cluster_centers_), axis=1)

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return Euclidean distances from each row to every center.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite rows to transform.

        Returns
        -------
        ndarray of shape (n_samples, n_clusters)
            Entry ``(i, j)`` is the distance from row ``i`` to center ``j``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the features are not a nonempty finite two-dimensional array or
            have a different number of columns than in ``fit``.
        """

        rows = self._check(features, "transform")
        return np.sqrt(squared_distances(rows, self.cluster_centers_))

    def score(self, features: ArrayLike, targets: object = None) -> float:
        """Negative inertia of ``features`` under the fitted centers.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite rows to score.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        float
            :math:`-\\sum_i \\min_j \\lVert x_i - \\mu_j \\rVert^2`; higher
            (closer to zero) is better.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the features are not a nonempty finite two-dimensional array or
            have a different number of columns than in ``fit``.
        """

        rows = self._check(features, "score")
        return -float(
            np.min(squared_distances(rows, self.cluster_centers_), axis=1).sum()
        )


def radius_neighborhoods(
    rows: NDArray[np.float64], eps: float, *, chunk_size: int = 1024
) -> list[NDArray[np.intp]]:
    r"""Return, for each row, the indices of rows within distance ``eps``.

    Row :math:`j` is in the neighborhood of row :math:`i` when
    :math:`\lVert x_i - x_j \rVert^2 \le \varepsilon^2`, with squared distances
    from :func:`squared_distances`. Each neighborhood includes the row itself
    (its computed self-distance is zero up to rounding of order
    :math:`10^{-15} \lVert x_i \rVert^2`, far below any useful ``eps``) and is
    sorted by index. Distances are computed ``chunk_size`` rows at a time, so
    memory grows with ``chunk_size * n`` rather than ``n ** 2``.

    Parameters
    ----------
    rows : ndarray of shape (n, d)
        The data rows.
    eps : float
        Neighborhood radius, a positive finite number.
    chunk_size : int, default=1024
        Rows per block of distance computations, at least 1.

    Returns
    -------
    list of ndarray
        ``n`` integer arrays; entry ``i`` lists the indices of the rows within
        ``eps`` of row ``i``, in ascending order.

    Raises
    ------
    ValueError
        If ``rows`` is not two-dimensional, ``eps`` is not a positive finite
        number, or ``chunk_size`` is not a positive integer.
    """

    rows = _check_matrix("rows", rows)
    check_real(
        "eps",
        eps,
        minimum=0.0,
        exclusive_minimum=True,
        message="eps must be a positive finite number",
    )
    check_int(
        "chunk_size",
        chunk_size,
        minimum=1,
        message="chunk_size must be a positive integer",
    )
    limit = eps**2
    neighborhoods: list[NDArray[np.intp]] = []
    for start in range(0, rows.shape[0], chunk_size):
        block = squared_distances(rows[start : start + chunk_size], rows)
        neighborhoods.extend(np.flatnonzero(within) for within in block <= limit)
    return neighborhoods


def k_distances(
    features: ArrayLike, k: int, *, chunk_size: int = 1024
) -> NDArray[np.float64]:
    """Distance from each row to its ``k``-th nearest row, counting itself.

    With ``k = min_samples``, a row is a DBSCAN core row exactly when this
    distance is at most ``eps``, so the sorted curve of these distances (the
    "k-distance plot") is the standard guide for choosing ``eps``.

    Parameters
    ----------
    features : array-like of shape (n, d)
        Finite data rows.
    k : int
        Neighbor rank, ``1 <= k <= n``; ``k = 1`` is the row itself (distance
        0 up to rounding).
    chunk_size : int, default=1024
        Rows per block of distance computations, at least 1.

    Returns
    -------
    ndarray of shape (n,)
        Euclidean distance from each row to its ``k``-th nearest row.

    Raises
    ------
    ValueError
        If the features are not a nonempty finite two-dimensional array, ``k``
        is not an integer between 1 and ``n``, or ``chunk_size`` is not a
        positive integer.
    """

    rows = check_features(features)
    check_int(
        "k",
        k,
        minimum=1,
        maximum=rows.shape[0],
        message="k must be an integer between 1 and the number of rows",
    )
    check_int(
        "chunk_size",
        chunk_size,
        minimum=1,
        message="chunk_size must be a positive integer",
    )
    result = np.empty(rows.shape[0])
    for start in range(0, rows.shape[0], chunk_size):
        block = squared_distances(rows[start : start + chunk_size], rows)
        result[start : start + len(block)] = np.partition(block, k - 1, axis=1)[
            :, k - 1
        ]
    return np.sqrt(result)


class DBSCAN(ClusterMixin, BaseEstimator):
    """Density-based clustering with noise (DBSCAN), Euclidean distance.

    Parameters
    ----------
    eps : float, default=0.5
        Neighborhood radius :math:`\\varepsilon`, a positive finite number in
        the units of the features (standardize them first so every feature
        counts comparably).
    min_samples : int, default=5
        Rows (including the row itself) needed within ``eps`` for a row to be
        a core row, at least 1. Larger values demand denser clusters and label
        more noise.
    chunk_size : int, default=1024
        Rows per block of distance computations, at least 1; trades memory for
        speed and never changes the result.

    Attributes
    ----------
    labels_ : ndarray of shape (n_samples,)
        Cluster of each training row, numbered ``0, 1, ...`` in order of
        discovery; ``-1`` marks noise.
    core_sample_indices_ : ndarray of shape (n_core,)
        Indices of the core rows, ascending.
    components_ : ndarray of shape (n_core, n_features)
        The core rows themselves, used by :meth:`predict`.
    n_neighbors_ : ndarray of shape (n_samples,)
        Size of each training row's ``eps``-neighborhood (itself included).
    n_clusters_ : int
        Number of clusters found.
    n_noise_ : int
        Number of training rows labeled noise.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, for values changed with
        ``set_params``) if a hyperparameter is invalid.
    """

    def __init__(
        self, eps: float = 0.5, *, min_samples: int = 5, chunk_size: int = 1024
    ) -> None:
        self.eps = eps
        self.min_samples = min_samples
        self.chunk_size = chunk_size
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        check_real(
            "eps",
            self.eps,
            minimum=0.0,
            exclusive_minimum=True,
            message="eps must be a positive finite number",
        )
        check_int(
            "min_samples",
            self.min_samples,
            minimum=1,
            message="min_samples must be a positive integer",
        )
        check_int(
            "chunk_size",
            self.chunk_size,
            minimum=1,
            message="chunk_size must be a positive integer",
        )

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Find core rows, grow clusters from them, and label the rest noise.

        Clusters are grown breadth-first: starting from the lowest-index
        unlabeled core row, every unlabeled row within ``eps`` of a core row
        in the current frontier joins the cluster, and the core rows among
        them form the next frontier, until the cluster stops growing.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training rows.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        DBSCAN
            The fitted model (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid or the features are not a nonempty
            finite two-dimensional array.
        """

        self._validate_params()
        rows = check_features(features)
        neighborhoods = radius_neighborhoods(
            rows, float(self.eps), chunk_size=self.chunk_size
        )
        counts = np.array([len(members) for members in neighborhoods])
        is_core = counts >= self.min_samples

        labels = np.full(rows.shape[0], -1, dtype=np.intp)
        cluster = 0
        for seed in np.flatnonzero(is_core):
            if labels[seed] != -1:
                continue
            labels[seed] = cluster
            frontier = np.array([seed])
            while frontier.size:
                reached = np.unique(
                    np.concatenate([neighborhoods[i] for i in frontier])
                )
                new = reached[labels[reached] == -1]
                labels[new] = cluster
                frontier = new[is_core[new]]
            cluster += 1

        self.labels_ = labels
        self.core_sample_indices_ = np.flatnonzero(is_core)
        self.components_ = rows[is_core]
        self.n_neighbors_ = counts
        self.n_clusters_ = cluster
        self.n_noise_ = int(np.sum(labels == -1))
        self.n_features_in_ = rows.shape[1]
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.intp]:
        """Assign new rows to the cluster of their nearest core row.

        A new row within ``eps`` of a core row would be a border row of that
        cluster, so it takes that cluster's label; any other row is noise
        (``-1``). New rows never become core rows or merge clusters: the fitted
        clusters stay fixed. (scikit-learn's ``DBSCAN`` has no ``predict``;
        this is the natural extension for scoring new data.)

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite rows to label.

        Returns
        -------
        ndarray of shape (n_samples,)
            Cluster label of the nearest core row when it is within ``eps``,
            otherwise ``-1``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the features are not a nonempty finite two-dimensional array or
            have a different number of columns than in ``fit``.
        """

        check_fitted(self, "labels_", "predict")
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        result = np.full(rows.shape[0], -1, dtype=np.intp)
        if self.components_.shape[0] == 0:
            return result
        core_labels = self.labels_[self.core_sample_indices_]
        for start in range(0, rows.shape[0], self.chunk_size):
            block = squared_distances(
                rows[start : start + self.chunk_size], self.components_
            )
            nearest = np.argmin(block, axis=1)
            close = block[np.arange(len(block)), nearest] <= float(self.eps) ** 2
            result[start : start + len(block)] = np.where(
                close, core_labels[nearest], -1
            )
        return result


class PCA(TransformerMixin, BaseEstimator):
    """Principal component analysis by singular value decomposition.

    Parameters
    ----------
    n_components : int or None, default=None
        Number of components to keep, at least 1; ``None`` keeps
        ``min(n_samples, n_features)``.

    Attributes
    ----------
    mean_ : ndarray of shape (n_features,)
        Per-feature mean of the training rows, subtracted before projecting.
    components_ : ndarray of shape (n_components_, n_features)
        Orthonormal principal directions, largest variance first.
    explained_variance_ : ndarray of shape (n_components_,)
        Variance of the data along each component, :math:`s_j^2 / (n - 1)`.
    explained_variance_ratio_ : ndarray of shape (n_components_,)
        Share of the total variance explained by each component (all zeros
        when the data have no variance).
    singular_values_ : ndarray of shape (n_components_,)
        Singular values :math:`s_j` of the centered data for the kept
        components.
    n_components_ : int
        Number of components actually kept.
    n_features_in_ : int
        Number of feature columns seen during ``fit``.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, for values changed with
        ``set_params``) if ``n_components`` is invalid.
    """

    def __init__(self, n_components: int | None = None) -> None:
        self.n_components = n_components
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        if self.n_components is not None:
            check_int(
                "n_components",
                self.n_components,
                minimum=1,
                message="n_components must be a positive integer or None",
            )

    def fit(self, features: ArrayLike, targets: object = None) -> Self:
        """Center the data and compute its principal directions.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training rows, at least two.
        targets : None
            Ignored; present for scikit-learn compatibility.

        Returns
        -------
        PCA
            The fitted model (``self``).

        Raises
        ------
        ValueError
            If ``n_components`` is invalid or exceeds
            ``min(n_samples, n_features)``, or the features are not a finite
            two-dimensional array with at least two rows.
        """

        self._validate_params()
        rows = check_features(features)
        n, d = rows.shape
        if n < 2:
            raise ValueError("PCA needs at least two rows")
        limit = min(n, d)
        keep = limit if self.n_components is None else int(self.n_components)
        if keep > limit:
            raise ValueError("n_components cannot exceed min(n_samples, n_features)")

        self.mean_ = rows.mean(axis=0)
        _, singular, vt = np.linalg.svd(rows - self.mean_, full_matrices=False)
        # Deterministic signs: largest-magnitude entry of each component positive.
        signs = np.sign(vt[np.arange(vt.shape[0]), np.argmax(np.abs(vt), axis=1)])
        signs[signs == 0] = 1.0
        vt = vt * signs[:, None]

        variance = singular**2 / (n - 1)
        total = variance.sum()
        self.components_ = vt[:keep]
        self.singular_values_ = singular[:keep]
        self.explained_variance_ = variance[:keep]
        self.explained_variance_ratio_ = (
            variance[:keep] / total if total > 0 else np.zeros(keep)
        )
        self.n_components_ = keep
        self.n_features_in_ = d
        return self

    def transform(self, features: ArrayLike) -> NDArray[np.float64]:
        r"""Project rows onto the kept components (the PCA scores).

        Computes :math:`(X - \bar x) V_m`, where the columns of :math:`V_m` are
        the kept rows of ``components_``.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite rows to project.

        Returns
        -------
        ndarray of shape (n_samples, n_components_)
            Coordinates of each row along the kept components.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If the features are not a nonempty finite two-dimensional array or
            have a different number of columns than in ``fit``.
        """

        check_fitted(self, "components_", "transform")
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        return (rows - self.mean_) @ self.components_.T

    def inverse_transform(self, scores: ArrayLike) -> NDArray[np.float64]:
        r"""Map scores back to the original feature space (a reconstruction).

        Computes :math:`Z V_m^\top + \bar x`; with every component kept this
        recovers the original rows up to rounding.

        Parameters
        ----------
        scores : array-like of shape (n_samples, n_components_)
            PCA scores, for example the output of :meth:`transform`.

        Returns
        -------
        ndarray of shape (n_samples, n_features)
            Reconstructed rows.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``scores`` is not two-dimensional with one column per kept
            component.
        """

        check_fitted(self, "components_", "inverse_transform")
        values = np.asarray(scores, dtype=float)
        if values.ndim != 2 or values.shape[1] != self.n_components_:
            raise ValueError("scores must have one column per kept component")
        return values @ self.components_ + self.mean_
