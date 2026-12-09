"""CART decision trees grown by greedy impurity reduction.

Mathematical contract
---------------------
**Classification.** A node holding rows with (weighted) class proportions
:math:`p_1, \\dots, p_K` has impurity

.. math::

    G = 1 - \\sum_k p_k^2 \\quad\\text{(Gini)}, \\qquad
    H = -\\sum_k p_k \\log_2 p_k \\quad\\text{(entropy)}.

**Regression.** A node holding targets :math:`y_i` with weights :math:`w_i`
has impurity equal to its weighted variance (mean squared error about the
node mean :math:`\\bar y`):

.. math::

    V = \\frac{\\sum_i w_i (y_i - \\bar y)^2}{\\sum_i w_i}.

A split sends rows with :math:`x_j \\le t` left and the rest right. Among all
features :math:`j` and thresholds :math:`t` (midpoints between consecutive
distinct values), the tree picks the split with the largest impurity decrease

.. math::

    \\Delta = I(\\text{parent})
              - \\frac{N_L}{N} I(\\text{left}) - \\frac{N_R}{N} I(\\text{right}),

where :math:`N`, :math:`N_L`, :math:`N_R` are (weighted) row counts, then
recurses on both children until a stopping rule holds. A classification leaf
predicts its weighted class proportions; a regression leaf predicts its
weighted mean.

Searching one feature costs :math:`O(n \\log n)` (sort once, then cumulative
sums give every candidate split), so one level of the tree costs
:math:`O(d\\, n \\log n)`.

Conventions match scikit-learn so differential tests are meaningful:
``x <= threshold`` goes left, thresholds are midpoints, ties in gain keep the
first feature examined, and ``min_impurity_decrease`` is weighted by the
node's share of all rows.

**Zero sample weights.** A row with weight :math:`w_i = 0` contributes nothing
to any impurity or leaf value, so the trees drop such rows before growing.
Weight zero is therefore exactly equivalent to leaving the row out (as a
bootstrap sample does), and no node can end up with total weight zero, which
would make its leaf value the undefined ratio :math:`0/0`. Results for
strictly positive weights are unaffected.
"""

from __future__ import annotations

from collections.abc import Callable
from numbers import Integral
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin

from dsm_project.algorithms.student._checks import (
    check_choice,
    check_classification_targets,
    check_feature_count,
    check_features,
    check_fitted,
    check_int,
    check_real,
    check_regression_targets,
    check_sample_weight,
)

_LEAF = -1
_CRITERIA = ("gini", "entropy")

SplitFinder = Callable[
    [NDArray[np.intp], NDArray[np.intp]], tuple[int, float, float] | None
]
NodeSummary = Callable[[NDArray[np.intp]], tuple[NDArray[np.float64], float, float]]


# --------------------------------------------------------------------------
# Impurities and split search
# --------------------------------------------------------------------------


def _validated_counts(class_counts: ArrayLike) -> tuple[NDArray[np.float64], float]:
    counts = np.asarray(class_counts, dtype=float)
    if counts.ndim != 1 or not np.isfinite(counts).all() or (counts < 0).any():
        raise ValueError("class counts must be a finite, nonnegative vector")
    total = counts.sum()
    if total <= 0:
        raise ValueError("class counts must have a positive total")
    return counts, float(total)


def gini_impurity(class_counts: ArrayLike) -> float:
    """Gini impurity from (weighted) class counts.

    With proportions :math:`p_k = c_k / \\sum_j c_j`,

    .. math::

        G = 1 - \\sum_k p_k^2,

    the probability that two rows drawn with replacement from the node have
    different classes. It is 0 for a pure node and :math:`1 - 1/K` when all
    :math:`K` classes are equally common.

    Parameters
    ----------
    class_counts : array-like of shape (K,)
        (Weighted) number of rows in each class.

    Returns
    -------
    float
        The Gini impurity, in :math:`[0, 1 - 1/K]`.

    Raises
    ------
    ValueError
        If the counts are not a finite, nonnegative vector or sum to zero.
    """

    counts, total = _validated_counts(class_counts)
    proportions = counts / total
    return float(1.0 - proportions @ proportions)


def entropy_impurity(class_counts: ArrayLike) -> float:
    """Base-2 (Shannon) entropy from (weighted) class counts.

    With proportions :math:`p_k = c_k / \\sum_j c_j`,

    .. math::

        H = -\\sum_{k:\\, p_k > 0} p_k \\log_2 p_k,

    using the convention :math:`0 \\log 0 = 0`. It is 0 for a pure node and
    :math:`\\log_2 K` when all :math:`K` classes are equally common.

    Parameters
    ----------
    class_counts : array-like of shape (K,)
        (Weighted) number of rows in each class.

    Returns
    -------
    float
        The entropy in bits, in :math:`[0, \\log_2 K]`.

    Raises
    ------
    ValueError
        If the counts are not a finite, nonnegative vector or sum to zero.
    """

    counts, total = _validated_counts(class_counts)
    proportions = counts[counts > 0] / total
    return float(-(proportions * np.log2(proportions)).sum())


def _impurity_rows(counts: NDArray[np.float64], criterion: str) -> NDArray[np.float64]:
    """Row-wise impurity for a matrix of class counts (one candidate per row)."""

    totals = counts.sum(axis=1, keepdims=True)
    proportions = np.divide(counts, totals, out=np.zeros_like(counts), where=totals > 0)
    if criterion == "gini":
        return 1.0 - np.sum(proportions**2, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = np.where(proportions > 0, np.log2(proportions), 0.0)
    return -np.sum(proportions * logs, axis=1)


def _scan_feature(
    values: NDArray[np.float64],
    child_impurity: NDArray[np.float64],
    min_samples_leaf: int,
    has_weight: NDArray[np.bool_] | None = None,
) -> tuple[int, float, float] | None:
    """Pick the best valid cut position for one sorted feature.

    ``child_impurity[i]`` is the impurity of cutting after sorted row ``i``.
    ``has_weight`` (sorted like ``values``) marks rows with positive weight;
    when given, a cut must leave at least one such row on each side, so no
    child has total weight zero. Returns ``(position, threshold, impurity)``
    or ``None``.
    """

    rows = values.size
    left_sizes = np.arange(1, rows)
    valid = (
        (values[:-1] < values[1:])
        & (left_sizes >= min_samples_leaf)
        & (rows - left_sizes >= min_samples_leaf)
    )
    if has_weight is not None:
        left_weighted = np.cumsum(has_weight)[:-1]
        valid &= (left_weighted > 0) & (left_weighted < has_weight.sum())
    if not valid.any():
        return None
    child = np.where(valid, child_impurity, np.inf)
    position = int(np.argmin(child))
    threshold = (values[position] + values[position + 1]) / 2.0
    if threshold == values[position + 1]:  # adjacent floats: keep x <= t left
        threshold = values[position]
    return position, float(threshold), float(child[position])


def best_split(
    features: NDArray[np.float64],
    weighted_one_hot: NDArray[np.float64],
    *,
    criterion: str = "gini",
    min_samples_leaf: int = 1,
    feature_indices: NDArray[np.intp] | None = None,
) -> tuple[int, float, float] | None:
    """Find the best classification split of one node.

    For every searched feature the rows are sorted once and cumulative sums
    of ``weighted_one_hot`` give the weighted class counts :math:`c^L, c^R`
    of every candidate cut, so the weighted child impurity

    .. math::

        \\frac{N_L\\, I(c^L) + N_R\\, I(c^R)}{N}, \\qquad
        N_L = \\sum_k c^L_k,\\; N_R = \\sum_k c^R_k,\\; N = N_L + N_R,

    is evaluated for all cuts at once. Minimizing it is the same as
    maximizing the impurity decrease :math:`\\Delta`, because the parent
    impurity is fixed.

    Parameters
    ----------
    features : ndarray of shape (n, d)
        The node's rows.
    weighted_one_hot : ndarray of shape (n, K)
        One-hot class matrix with each row multiplied by its sample weight.
    criterion : {"gini", "entropy"}, default="gini"
        Impurity :math:`I`.
    min_samples_leaf : int, default=1
        Minimum *unweighted* number of rows on each side of the cut.
    feature_indices : ndarray of int, optional
        Features to search, in order (ties keep the first); all features
        when ``None``.

    Returns
    -------
    tuple of (int, float, float) or None
        ``(feature, threshold, weighted_child_impurity)``. ``None`` when no
        cut lies between two distinct feature values with at least
        ``min_samples_leaf`` rows, and at least one row of positive weight,
        on each side.

    Raises
    ------
    ValueError
        If ``criterion`` is not ``"gini"`` or ``"entropy"``.
    """

    check_choice("criterion", criterion, _CRITERIA)
    if feature_indices is None:
        feature_indices = np.arange(features.shape[1])
    total_weight = weighted_one_hot.sum()
    totals = weighted_one_hot.sum(axis=0)
    positive = weighted_one_hot.sum(axis=1) > 0
    guard = not positive.all()  # only zero-weight rows can empty a child
    best: tuple[int, float, float] | None = None
    for feature in feature_indices:
        order = np.argsort(features[:, feature], kind="stable")
        left_counts = np.cumsum(weighted_one_hot[order], axis=0)[:-1]
        right_counts = totals - left_counts
        child = (
            left_counts.sum(axis=1) * _impurity_rows(left_counts, criterion)
            + right_counts.sum(axis=1) * _impurity_rows(right_counts, criterion)
        ) / total_weight
        found = _scan_feature(
            features[order, feature],
            child,
            min_samples_leaf,
            positive[order] if guard else None,
        )
        if found is not None and (best is None or found[2] < best[2]):
            best = (int(feature), found[1], found[2])
    return best


def best_regression_split(
    features: NDArray[np.float64],
    targets: NDArray[np.float64],
    weights: NDArray[np.float64],
    *,
    min_samples_leaf: int = 1,
    feature_indices: NDArray[np.intp] | None = None,
) -> tuple[int, float, float] | None:
    """Find the best squared-error split of one regression node.

    For each candidate cut the child sums of squared errors come from running
    sums over the sorted rows,

    .. math::

        \\text{SSE} = \\sum w y^2 - \\frac{(\\sum w y)^2}{\\sum w},

    and the cut minimizing :math:`(\\text{SSE}_L + \\text{SSE}_R) / \\sum w`
    (the weighted child variance) is returned.

    Parameters
    ----------
    features : ndarray of shape (n, d)
        The node's rows.
    targets : ndarray of shape (n,)
        The node's target values :math:`y`.
    weights : ndarray of shape (n,)
        Nonnegative sample weights :math:`w` with a positive total.
    min_samples_leaf : int, default=1
        Minimum *unweighted* number of rows on each side of the cut.
    feature_indices : ndarray of int, optional
        Features to search, in order (ties keep the first); all features
        when ``None``.

    Returns
    -------
    tuple of (int, float, float) or None
        ``(feature, threshold, weighted_child_variance)``, or ``None`` when no
        cut lies between two distinct feature values with at least
        ``min_samples_leaf`` rows, and at least one row of positive weight,
        on each side.
    """

    if feature_indices is None:
        feature_indices = np.arange(features.shape[1])
    weighted = weights * targets
    weighted_square = weighted * targets
    total_w, total_wy, total_wy2 = weights.sum(), weighted.sum(), weighted_square.sum()
    positive = weights > 0
    guard = not positive.all()  # only zero-weight rows can empty a child
    best: tuple[int, float, float] | None = None
    for feature in feature_indices:
        order = np.argsort(features[:, feature], kind="stable")
        left_w = np.cumsum(weights[order])[:-1]
        left_wy = np.cumsum(weighted[order])[:-1]
        left_wy2 = np.cumsum(weighted_square[order])[:-1]
        right_w = total_w - left_w
        right_wy = total_wy - left_wy
        right_wy2 = total_wy2 - left_wy2
        with np.errstate(divide="ignore", invalid="ignore"):
            sse = (left_wy2 - left_wy**2 / left_w) + (right_wy2 - right_wy**2 / right_w)
        found = _scan_feature(
            features[order, feature],
            sse / total_w,
            min_samples_leaf,
            positive[order] if guard else None,
        )
        if found is not None and (best is None or found[2] < best[2]):
            best = (int(feature), found[1], found[2])
    return best


# --------------------------------------------------------------------------
# Shared tree machinery
# --------------------------------------------------------------------------


def _check_max_features(max_features: object) -> None:
    """Accept ``None``, ``"sqrt"``, a positive integer, or a fraction in (0, 1]."""

    message = "max_features must be None, 'sqrt', a positive int, or in (0, 1]"
    if max_features is None:
        return
    if isinstance(max_features, str):
        if max_features != "sqrt":
            raise ValueError(message)
    elif isinstance(max_features, Integral) and not isinstance(max_features, bool):
        check_int("max_features", max_features, minimum=1, message=message)
    else:
        check_real(
            "max_features", max_features,
            minimum=0.0, exclusive_minimum=True, maximum=1.0, message=message,
        )  # fmt: skip


def _check_tree_params(
    *,
    max_depth: object,
    min_samples_split: object,
    min_samples_leaf: object,
    max_features: object,
    min_impurity_decrease: object = 0.0,
) -> None:
    """Validate the size and feature-sampling settings shared by every tree.

    Raises
    ------
    ValueError
        If any setting is out of range, NaN or infinite, a bool, or a
        non-integer where an integer is required.
    """

    if max_depth is not None:
        check_int(
            "max_depth", max_depth, minimum=0,
            message="max_depth must be a nonnegative integer or None",
        )  # fmt: skip
    check_int(
        "min_samples_split", min_samples_split, minimum=2,
        message="min_samples_split must be an integer of at least 2",
    )  # fmt: skip
    check_int(
        "min_samples_leaf", min_samples_leaf, minimum=1,
        message="min_samples_leaf must be an integer of at least 1",
    )  # fmt: skip
    check_real(
        "min_impurity_decrease", min_impurity_decrease, minimum=0.0,
        message="min_impurity_decrease must be a finite nonnegative number",
    )  # fmt: skip
    _check_max_features(max_features)


def _check_class_weight(class_weight: object) -> None:
    """Accept ``None``, ``"balanced"``, or a dict of positive finite weights."""

    if class_weight is None:
        return
    if isinstance(class_weight, dict):
        for weight in class_weight.values():
            check_real(
                "class_weight", weight, minimum=0.0, exclusive_minimum=True,
                message="class weights must be positive finite numbers",
            )  # fmt: skip
        return
    if not (isinstance(class_weight, str) and class_weight == "balanced"):
        raise ValueError("class_weight must be None, 'balanced', or a dict")


def _check_random_state(random_state: object) -> None:
    """Accept ``None`` or a nonnegative integer seed (NumPy integers included)."""

    if random_state is not None:
        check_int(
            "random_state", random_state, minimum=0,
            message="random_state must be None or a nonnegative integer",
        )  # fmt: skip


def _positive_rows(weights: NDArray[np.float64]) -> NDArray[np.intp]:
    """Indices of rows with positive weight (zero-weight rows are dropped)."""

    positive = weights > 0
    if positive.all():
        return np.arange(weights.size)
    return np.flatnonzero(positive)


class _BaseTree(BaseEstimator):
    """Growth, traversal, and inspection shared by both tree types."""

    def _validate_params(self) -> None:
        raise NotImplementedError

    def _features_per_node(self, feature_count: int) -> int:
        if self.max_features is None:
            return feature_count
        if self.max_features == "sqrt":
            return max(1, int(np.sqrt(feature_count)))
        if isinstance(self.max_features, Integral):
            if self.max_features > feature_count:
                raise ValueError("max_features cannot exceed the number of features")
            return int(self.max_features)
        return max(1, int(self.max_features * feature_count))

    def _grow(
        self,
        array: NDArray[np.float64],
        root_rows: NDArray[np.intp],
        total_weight: float,
        summarize: NodeSummary,
        find_split: SplitFinder,
    ) -> None:
        """Grow depth-first and store node arrays in ``tree_``.

        ``root_rows`` are the rows the root holds (rows of positive weight);
        ``summarize(rows)`` returns ``(leaf value, node weight, impurity)``;
        ``find_split(rows, candidate_features)`` returns a split or ``None``.
        """

        feature_count = array.shape[1]
        features_per_node = self._features_per_node(feature_count)
        rng = np.random.default_rng(self.random_state)
        keys = (
            "left", "right", "feature", "threshold", "value",
            "n_samples", "weighted_n_samples", "impurity",
        )  # fmt: skip
        nodes: dict[str, list] = {key: [] for key in keys}
        importances = np.zeros(feature_count)

        def add_node(row_index: NDArray[np.intp]) -> int:
            """Append a leaf for ``row_index`` and return its node id."""
            value, weight, impurity = summarize(row_index)
            for key, item in zip(
                keys,
                (_LEAF, _LEAF, _LEAF, np.nan, value, row_index.size, weight, impurity),
                strict=True,
            ):
                nodes[key].append(item)
            return len(nodes["left"]) - 1

        stack = [(add_node(root_rows), root_rows, 0)]
        while stack:
            node, row_index, depth = stack.pop()
            impurity = nodes["impurity"][node]
            if (
                (self.max_depth is not None and depth >= self.max_depth)
                or row_index.size < self.min_samples_split
                or row_index.size < 2 * self.min_samples_leaf
                or impurity <= 1e-12
            ):
                continue
            candidates = (
                np.arange(feature_count)
                if features_per_node == feature_count
                else rng.choice(feature_count, size=features_per_node, replace=False)
            )
            split = find_split(row_index, candidates)
            if split is None:
                continue
            feature, threshold, child_impurity = split
            node_weight = nodes["weighted_n_samples"][node]
            decrease = node_weight / total_weight * (impurity - child_impurity)
            # Same tolerance as scikit-learn: rounding can make a zero gain
            # look like -1e-17, which must not block a valid split.
            if decrease + np.finfo(float).eps < self.min_impurity_decrease:
                continue

            goes_left = array[row_index, feature] <= threshold
            left = add_node(row_index[goes_left])
            right = add_node(row_index[~goes_left])
            nodes["left"][node], nodes["right"][node] = left, right
            nodes["feature"][node], nodes["threshold"][node] = feature, threshold
            importances[feature] += node_weight * (impurity - child_impurity)
            # Children are numbered when created, so every parent precedes its
            # children (get_depth relies on this); push right first so the left
            # subtree is grown first.
            stack.append((right, row_index[~goes_left], depth + 1))
            stack.append((left, row_index[goes_left], depth + 1))

        self.tree_ = {
            "left": np.asarray(nodes["left"], dtype=np.intp),
            "right": np.asarray(nodes["right"], dtype=np.intp),
            "feature": np.asarray(nodes["feature"], dtype=np.intp),
            "threshold": np.asarray(nodes["threshold"], dtype=float),
            "value": np.vstack(nodes["value"]),
            "n_samples": np.asarray(nodes["n_samples"], dtype=np.intp),
            "weighted_n_samples": np.asarray(nodes["weighted_n_samples"], dtype=float),
            "impurity": np.asarray(nodes["impurity"], dtype=float),
        }
        total = importances.sum()
        self.feature_importances_ = importances / total if total > 0 else importances
        self.n_features_in_ = feature_count

    def apply(self, features: ArrayLike) -> NDArray[np.intp]:
        """Return the index of the leaf each row reaches.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to route from the root (``x_j <= t`` goes left).

        Returns
        -------
        ndarray of shape (n,)
            Node index (into the ``tree_`` arrays) of each row's leaf.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is not a finite two-dimensional array with
            ``n_features_in_`` columns.
        """

        check_fitted(self, "tree_")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        tree = self.tree_
        node = np.zeros(array.shape[0], dtype=np.intp)
        active = tree["left"][node] != _LEAF
        while active.any():
            rows = np.flatnonzero(active)
            current = node[rows]
            goes_left = (
                array[rows, tree["feature"][current]] <= tree["threshold"][current]
            )
            node[rows] = np.where(
                goes_left, tree["left"][current], tree["right"][current]
            )
            active = tree["left"][node] != _LEAF
        return node

    def get_depth(self) -> int:
        """Return the length of the longest root-to-leaf path.

        Returns
        -------
        int
            Depth of the deepest leaf (0 for a tree that is a single leaf).

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        """

        check_fitted(self, "tree_", "computing the depth")
        depth = np.zeros(self.tree_["left"].size, dtype=int)
        for node in range(depth.size):  # parents precede children (pre-order)
            for child in (self.tree_["left"][node], self.tree_["right"][node]):
                if child != _LEAF:
                    depth[child] = depth[node] + 1
        return int(depth.max())

    def get_n_leaves(self) -> int:
        """Return the number of leaves.

        Returns
        -------
        int
            Number of nodes without children.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        """

        check_fitted(self, "tree_", "counting leaves")
        return int(np.sum(self.tree_["left"] == _LEAF))

    def _leaf_text(self, node: int, decimals: int) -> str:
        raise NotImplementedError

    def export_text(
        self,
        feature_names: list[str] | tuple[str, ...] | None = None,
        decimals: int = 3,
    ) -> str:
        """Return the fitted rules as indented ``if feature <= t`` text.

        Parameters
        ----------
        feature_names : list or tuple of str, optional
            One name per feature; ``x[j]`` is used when ``None``.
        decimals : int, default=3
            Decimal places for thresholds and leaf values.

        Returns
        -------
        str
            One line per test (``if``/``else``) and per leaf, indented by
            depth; each leaf shows its row count and prediction.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``feature_names`` has the wrong length or ``decimals`` is not a
            nonnegative integer.
        """

        check_fitted(self, "tree_", "exporting the rules")
        check_int("decimals", decimals, minimum=0)
        names = (
            list(feature_names)
            if feature_names is not None
            else [f"x[{j}]" for j in range(self.n_features_in_)]
        )
        if len(names) != self.n_features_in_:
            raise ValueError("feature_names must contain one name per feature")
        tree, lines = self.tree_, []

        def visit(node: int, indent: str) -> None:
            """Append the text of ``node`` and its subtree to ``lines``."""
            if tree["left"][node] == _LEAF:
                lines.append(
                    f"{indent}leaf (n={tree['n_samples'][node]}): "
                    f"{self._leaf_text(node, decimals)}"
                )
                return
            name, threshold = names[tree["feature"][node]], tree["threshold"][node]
            lines.append(f"{indent}if {name} <= {threshold:.{decimals}f}:")
            visit(tree["left"][node], indent + "    ")
            lines.append(f"{indent}else:  # {name} > {threshold:.{decimals}f}")
            visit(tree["right"][node], indent + "    ")

        visit(0, "")
        return "\n".join(lines)


# --------------------------------------------------------------------------
# Classification tree
# --------------------------------------------------------------------------


class ClassificationTree(ClassifierMixin, _BaseTree):
    """Binary-split classification tree (CART) with Gini or entropy impurity.

    Each node is split at the feature and threshold with the largest
    impurity decrease :math:`\\Delta` (module docstring); each leaf predicts
    its weighted class proportions
    :math:`\\hat p_k = \\sum_{i \\in \\text{leaf}} w_i [y_i = k] /
    \\sum_{i \\in \\text{leaf}} w_i`.

    Parameters
    ----------
    criterion : {"gini", "entropy"}, default="gini"
        Node impurity :math:`I`.
    max_depth : int or None, default=None
        Maximum depth (root has depth 0); ``None`` grows until other rules stop.
    min_samples_split : int, default=2
        Smallest node (in rows) that may be split; at least 2.
    min_samples_leaf : int, default=1
        Smallest number of rows allowed in each child; at least 1.
    min_impurity_decrease : float, default=0.0
        Split only when :math:`\\frac{N_t}{N}\\Delta` reaches this value, where
        :math:`N_t / N` is the node's share of all (weighted) training rows.
    class_weight : None, "balanced", or dict, default=None
        ``None``, ``"balanced"`` (weight :math:`n / (K n_k)`), or a mapping from
        label to positive weight (missing labels get 1). Weights change both
        impurities and leaf probabilities.
    max_features : int, float, "sqrt", or None, default=None
        Features examined at each node: ``None`` (all), an integer, a fraction
        in ``(0, 1]`` (``max(1, floor(fraction * d))`` features), or ``"sqrt"``
        (``max(1, floor(sqrt(d)))``). Values below all features make the tree
        random, which random forests rely on.
    random_state : int or None, default=None
        Seed for the per-node feature sample when ``max_features`` is set.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
        Sorted class labels seen during ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_importances_ : ndarray of shape (d,)
        Total weighted impurity decrease contributed by each feature,
        normalized to sum to one (all zeros for a single-leaf tree).
    tree_ : dict of ndarrays
        Node arrays ``left``, ``right`` (``-1`` at leaves), ``feature``,
        ``threshold``, ``value`` (class probabilities, shape ``(nodes, K)``),
        ``n_samples`` (rows of positive weight), ``weighted_n_samples``, and
        ``impurity``. Node 0 is the root; parents precede their children.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, which catches values set
        later with ``set_params``) if a hyperparameter is invalid.
    """

    def __init__(
        self,
        *,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        class_weight: str | dict | None = None,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.class_weight = class_weight
        self.max_features = max_features
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        check_choice("criterion", self.criterion, _CRITERIA)
        _check_tree_params(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            min_impurity_decrease=self.min_impurity_decrease,
        )
        _check_class_weight(self.class_weight)
        _check_random_state(self.random_state)

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        """Grow the tree depth-first from the root.

        Each row's weight is its class weight times its sample weight. Rows
        of weight zero are dropped before growing (see the module docstring).

        Parameters
        ----------
        features : array-like of shape (n, d)
            Finite training features.
        targets : array-like of shape (n,)
            Class labels; at least two distinct, non-missing labels.
        sample_weight : array-like of shape (n,), optional
            Nonnegative row weights with a positive total (a random forest
            passes bootstrap counts here); all ones when ``None``.

        Returns
        -------
        ClassificationTree
            The fitted tree (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, ``features`` is not a nonempty
            finite 2-D array, ``targets`` has the wrong length, a missing
            label, or fewer than two classes, ``sample_weight`` is invalid, or
            an integer ``max_features`` exceeds ``d``.
        """

        self._validate_params()
        array = check_features(features)
        classes, encoded = check_classification_targets(targets, array.shape[0])
        weights = _class_row_weights(self.class_weight, classes, encoded)
        weights = weights * check_sample_weight(sample_weight, array.shape[0])
        return self._fit_encoded(array, classes, encoded, weights)

    def _fit_encoded(
        self,
        array: NDArray[np.float64],
        classes: NDArray[np.generic],
        encoded: NDArray[np.intp],
        weights: NDArray[np.float64],
    ) -> Self:
        """Grow on validated inputs; ``encoded`` indexes ``classes``.

        A random forest calls this directly, because a bootstrap sample may
        legitimately contain a single class.
        """

        rows = array.shape[0]
        weighted_one_hot = np.zeros((rows, classes.size))
        weighted_one_hot[np.arange(rows), encoded] = weights
        criterion = self.criterion

        def summarize(
            row_index: NDArray[np.intp],
        ) -> tuple[NDArray[np.float64], float, float]:
            """Return a node's class proportions, total weight, and impurity."""
            counts = weighted_one_hot[row_index].sum(axis=0)
            weight = float(counts.sum())
            impurity = float(_impurity_rows(counts[None, :], criterion)[0])
            return counts / weight, weight, impurity

        def find_split(
            row_index: NDArray[np.intp], candidates: NDArray[np.intp]
        ) -> tuple[int, float, float] | None:
            """Return the best impurity-reducing split of a node, if any."""
            return best_split(
                array[row_index],
                weighted_one_hot[row_index],
                criterion=criterion,
                min_samples_leaf=self.min_samples_leaf,
                feature_indices=candidates,
            )

        self._grow(
            array, _positive_rows(weights), float(weights.sum()), summarize, find_split
        )
        self.classes_ = classes
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the class proportions of each row's leaf.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to classify.

        Returns
        -------
        ndarray of shape (n, K)
            Weighted class proportions of each row's leaf; columns follow
            ``classes_`` and each row sums to one.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        leaves = self.apply(features)  # validates input and fitted state
        return self.tree_["value"][leaves]

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the most probable class of each row's leaf.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to classify.

        Returns
        -------
        ndarray of shape (n,)
            Labels from ``classes_`` (ties go to the first class).

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        probabilities = self.predict_proba(features)
        return self.classes_[np.argmax(probabilities, axis=1)]

    def _leaf_text(self, node: int, decimals: int) -> str:
        return ", ".join(
            f"{label}: {p:.{decimals}f}"
            for label, p in zip(
                self.classes_.tolist(), self.tree_["value"][node], strict=True
            )
        )


# --------------------------------------------------------------------------
# Regression tree
# --------------------------------------------------------------------------


class RegressionTree(RegressorMixin, _BaseTree):
    """Binary-split regression tree (CART) minimizing squared error.

    Node impurity is the weighted variance
    :math:`V = \\sum_i w_i (y_i - \\bar y)^2 / \\sum_i w_i`, and each leaf
    predicts the weighted mean :math:`\\bar y = \\sum_i w_i y_i / \\sum_i w_i`
    of its training targets. Gradient boosting uses this tree as its base
    learner and then *replaces* the leaf values with its own Newton step (see
    ``GradientBoostingBinaryClassifier``); ``RandomForestRegressor`` averages
    many of them.

    Parameters
    ----------
    max_depth : int or None, default=None
        Maximum depth (root has depth 0); ``None`` grows until other rules stop.
    min_samples_split : int, default=2
        Smallest node (in rows) that may be split; at least 2.
    min_samples_leaf : int, default=1
        Smallest number of rows allowed in each child; at least 1.
    min_impurity_decrease : float, default=0.0
        Split only when :math:`\\frac{N_t}{N}\\Delta` reaches this value.
    max_features : int, float, "sqrt", or None, default=None
        Features examined at each node, as for :class:`ClassificationTree`.
    random_state : int or None, default=None
        Seed for the per-node feature sample when ``max_features`` is set.

    Attributes
    ----------
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_importances_ : ndarray of shape (d,)
        Total weighted variance decrease contributed by each feature,
        normalized to sum to one (all zeros for a single-leaf tree).
    tree_ : dict of ndarrays
        Node arrays as for :class:`ClassificationTree`, except ``value`` holds
        one predicted value per node, shape ``(nodes, 1)``, and ``impurity``
        is the weighted variance.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``) if a hyperparameter is
        invalid.
    """

    def __init__(
        self,
        *,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        min_impurity_decrease: float = 0.0,
        max_features: int | float | str | None = None,
        random_state: int | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.min_impurity_decrease = min_impurity_decrease
        self.max_features = max_features
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        _check_tree_params(
            max_depth=self.max_depth,
            min_samples_split=self.min_samples_split,
            min_samples_leaf=self.min_samples_leaf,
            max_features=self.max_features,
            min_impurity_decrease=self.min_impurity_decrease,
        )
        _check_random_state(self.random_state)

    def fit(
        self,
        features: ArrayLike,
        targets: ArrayLike,
        sample_weight: ArrayLike | None = None,
    ) -> Self:
        """Grow the tree to reduce weighted squared error.

        Rows of weight zero are dropped before growing (see the module
        docstring), so every leaf mean has a positive denominator.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Finite training features.
        targets : array-like of shape (n,)
            Finite target values.
        sample_weight : array-like of shape (n,), optional
            Nonnegative row weights with a positive total; all ones when
            ``None``.

        Returns
        -------
        RegressionTree
            The fitted tree (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, ``features`` is not a nonempty
            finite 2-D array, ``targets`` has the wrong length or a non-finite
            value, ``sample_weight`` is invalid, or an integer
            ``max_features`` exceeds ``d``.
        """

        self._validate_params()
        array = check_features(features)
        values = check_regression_targets(targets, array.shape[0])
        weights = check_sample_weight(sample_weight, array.shape[0])

        def summarize(
            row_index: NDArray[np.intp],
        ) -> tuple[NDArray[np.float64], float, float]:
            """Return a node's weighted mean, total weight, and variance."""
            w, y = weights[row_index], values[row_index]
            weight = float(w.sum())
            mean = float(w @ y) / weight
            variance = max(float(w @ (y - mean) ** 2) / weight, 0.0)
            return np.array([mean]), weight, variance

        def find_split(
            row_index: NDArray[np.intp], candidates: NDArray[np.intp]
        ) -> tuple[int, float, float] | None:
            """Return the best variance-reducing split of a node, if any."""
            return best_regression_split(
                array[row_index],
                values[row_index],
                weights[row_index],
                min_samples_leaf=self.min_samples_leaf,
                feature_indices=candidates,
            )

        self._grow(
            array, _positive_rows(weights), float(weights.sum()), summarize, find_split
        )
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the value of each row's leaf.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to predict.

        Returns
        -------
        ndarray of shape (n,)
            The leaf value (weighted training mean, unless overwritten by
            gradient boosting) of each row's leaf.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        leaves = self.apply(features)
        return self.tree_["value"][leaves, 0]

    def _leaf_text(self, node: int, decimals: int) -> str:
        return f"value {self.tree_['value'][node, 0]:.{decimals}f}"


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------


def _class_row_weights(
    class_weight: str | dict | None,
    classes: NDArray[np.generic],
    encoded: NDArray[np.intp],
) -> NDArray[np.float64]:
    """Per-row class weights (``"balanced"``: :math:`n / (K n_k)`)."""

    if class_weight is None:
        return np.ones(encoded.size)
    if class_weight == "balanced":
        counts = np.bincount(encoded, minlength=classes.size)
        per_class = encoded.size / (classes.size * counts)
    else:
        per_class = np.array(
            [float(class_weight.get(label, 1.0)) for label in classes.tolist()]
        )
    return per_class[encoded]
