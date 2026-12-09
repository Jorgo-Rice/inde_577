"""Tree ensembles: bagged random forests and gradient boosting.

Random forest (bagging + feature sampling)
------------------------------------------
Each of :math:`B` trees is grown on a bootstrap sample (``n`` rows drawn with
replacement) and examines only a random subset of features at each node. The
classification forest predicts the average of the trees' class probabilities,
and the regression forest the average of the trees' predictions,

.. math::

    \\hat p(x) = \\frac{1}{B} \\sum_{b=1}^{B} \\hat p_b(x), \\qquad
    \\hat f(x) = \\frac{1}{B} \\sum_{b=1}^{B} \\hat f_b(x).

If each tree's prediction has variance :math:`\\sigma^2` and two trees'
predictions have correlation :math:`\\rho`, the average has variance
:math:`\\rho\\sigma^2 + (1-\\rho)\\sigma^2 / B`. Bootstrapping and feature
sampling lower :math:`\\rho`, so averaging removes much of a deep tree's
variance while keeping its low bias. Rows left out of a tree's bootstrap
sample ("out-of-bag", about :math:`(1 - 1/n)^n \\approx e^{-1} \\approx 37\\%`
of rows) give a free validation estimate.

Both forests draw their randomness in the same order from one generator
seeded with ``random_state``: for each tree, first the tree's own seed (which
drives its per-node feature sampling), then its bootstrap sample. A row drawn
:math:`k` times enters the tree once with sample weight :math:`k`.

Gradient boosting for binary log-loss
-------------------------------------
Boosting builds an additive score :math:`F(x)` in stages. With
:math:`p = \\sigma(F) = 1/(1+e^{-F})` and labels :math:`y \\in \\{0, 1\\}`, the
log-loss :math:`L = -[y\\log p + (1-y)\\log(1-p)]` has negative gradient
:math:`r = y - p` with respect to :math:`F`. Each stage:

1. computes the residuals :math:`r_i = y_i - p_i`;
2. fits a small regression tree to them (squared error);
3. replaces each leaf's value with one Newton step on the log-loss,
   :math:`\\gamma = \\sum_{\\text{leaf}} r_i / \\sum_{\\text{leaf}} p_i(1-p_i)`;
4. updates :math:`F \\leftarrow F + \\eta\\,\\gamma_{\\text{leaf}(x)}` with learning
   rate :math:`\\eta`.

The starting score is the log-odds of the training churn rate. This is the
algorithm scikit-learn's ``GradientBoostingClassifier`` implements, which
makes exact differential testing possible.
"""

from __future__ import annotations

import warnings
from collections.abc import Iterator
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.metrics import r2_score

from dsm_project.algorithms.student._checks import (
    check_bool,
    check_choice,
    check_classification_targets,
    check_feature_count,
    check_features,
    check_fitted,
    check_int,
    check_real,
    check_regression_targets,
)
from dsm_project.algorithms.student.trees import (
    _CRITERIA,
    ClassificationTree,
    RegressionTree,
    _check_class_weight,
    _check_random_state,
    _check_tree_params,
    _class_row_weights,
)

# --------------------------------------------------------------------------
# Shared random-forest machinery
# --------------------------------------------------------------------------


def _check_n_estimators(n_estimators: object) -> None:
    check_int(
        "n_estimators", n_estimators, minimum=1,
        message="n_estimators must be a positive integer",
    )  # fmt: skip


def _check_forest_params(forest: RandomForest | RandomForestRegressor) -> None:
    """Validate the hyperparameters both random forests share."""

    _check_n_estimators(forest.n_estimators)
    _check_tree_params(
        max_depth=forest.max_depth,
        min_samples_split=forest.min_samples_split,
        min_samples_leaf=forest.min_samples_leaf,
        max_features=forest.max_features,
    )
    check_bool("bootstrap", forest.bootstrap)
    _check_random_state(forest.random_state)


def _bagging_draws(
    rng: np.random.Generator, rows: int, n_estimators: int, bootstrap: bool
) -> Iterator[tuple[int, NDArray[np.intp]]]:
    """Yield ``(tree_seed, counts)`` for each tree, in a fixed draw order.

    ``counts[i]`` is how many times row ``i`` is in the tree's bootstrap
    sample (all ones without bootstrapping). The seed is drawn before the
    sample, for every tree, so both forests consume ``rng`` identically.
    """

    for _ in range(n_estimators):
        seed = int(rng.integers(2**32 - 1))
        if bootstrap:
            counts = np.bincount(rng.integers(0, rows, rows), minlength=rows)
        else:
            counts = np.ones(rows, dtype=int)
        yield seed, counts


def _mean_importances(trees: list) -> NDArray[np.float64]:
    return np.mean([tree.feature_importances_ for tree in trees], axis=0)


# --------------------------------------------------------------------------
# Random forest classifier
# --------------------------------------------------------------------------


class RandomForest(ClassifierMixin, BaseEstimator):
    """Random forest classifier built from student ``ClassificationTree``s.

    Tree :math:`b` is grown on a bootstrap sample with per-node feature
    sampling, and the forest predicts
    :math:`\\hat p(x) = \\frac{1}{B}\\sum_b \\hat p_b(x)` (module docstring).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`; at least 1.
    criterion : {"gini", "entropy"}, default="gini"
        Impurity used by every tree.
    max_depth : int or None, default=None
        Maximum depth of every tree; ``None`` grows until other rules stop.
    min_samples_split : int, default=2
        Smallest node (in rows) a tree may split; at least 2.
    min_samples_leaf : int, default=1
        Smallest number of rows in each child; at least 1.
    max_features : int, float, "sqrt", or None, default="sqrt"
        Features examined per node (``"sqrt"`` is the usual choice for
        classification forests); ``None`` gives plain bagging.
    bootstrap : bool, default=True
        Draw a bootstrap sample for each tree; ``False`` fits every tree on all
        rows (diversity then comes only from feature sampling).
    class_weight : None, "balanced", or dict, default=None
        ``None``, ``"balanced"`` (computed once on the full training labels), or
        a label-to-weight mapping. Row weights are class weight times
        bootstrap count.
    random_state : int or None, default=None
        Seed for bootstrap samples and per-tree feature sampling.

    Attributes
    ----------
    estimators_ : list of ClassificationTree
        The fitted trees, in the order they were grown. Each tree's labels
        are the forest's encoded class indices ``0 .. K-1``.
    classes_ : ndarray of shape (K,)
        Sorted class labels seen during ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_importances_ : ndarray of shape (d,)
        Mean of the trees' normalized impurity-decrease importances.
    oob_proba_ : ndarray of shape (n, K)
        Out-of-bag class probabilities for each training row (``NaN`` for a
        row that was in every bootstrap sample). Only when ``bootstrap=True``.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, which catches values set
        later with ``set_params``) if a hyperparameter is invalid.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        criterion: str = "gini",
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = "sqrt",
        bootstrap: bool = True,
        class_weight: str | dict | None = None,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.criterion = criterion
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.class_weight = class_weight
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        _check_forest_params(self)
        check_choice("criterion", self.criterion, _CRITERIA)
        _check_class_weight(self.class_weight)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow ``n_estimators`` trees on bootstrap samples.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Finite training features.
        targets : array-like of shape (n,)
            Class labels; at least two distinct, non-missing labels.

        Returns
        -------
        RandomForest
            The fitted forest (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, ``features`` is not a nonempty
            finite 2-D array, ``targets`` has the wrong length, a missing
            label, or fewer than two classes, or an integer ``max_features``
            exceeds ``d``.
        """

        self._validate_params()
        array = check_features(features)
        classes, encoded = check_classification_targets(targets, array.shape[0])
        rows = array.shape[0]
        class_weights = _class_row_weights(self.class_weight, classes, encoded)
        rng = np.random.default_rng(self.random_state)

        estimators = []
        oob_sum = np.zeros((rows, classes.size))
        oob_count = np.zeros(rows)
        for seed, counts in _bagging_draws(
            rng, rows, self.n_estimators, self.bootstrap
        ):
            tree = ClassificationTree(
                criterion=self.criterion,
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            )
            used = counts > 0
            # A bootstrap sample may hold a single class, which the public
            # ``fit`` rejects, so grow from the already validated arrays.
            tree_classes, tree_labels = np.unique(encoded[used], return_inverse=True)
            tree._fit_encoded(
                array[used],
                tree_classes,
                tree_labels,
                class_weights[used] * counts[used],
            )
            estimators.append(tree)
            if self.bootstrap and (~used).any():
                oob_sum[~used] += self._tree_proba(tree, array[~used], classes.size)
                oob_count[~used] += 1

        self.estimators_ = estimators
        self.classes_ = classes
        self.n_features_in_ = array.shape[1]
        self.feature_importances_ = _mean_importances(estimators)
        if self.bootstrap:
            with np.errstate(invalid="ignore"):
                self.oob_proba_ = oob_sum / oob_count[:, None]
        return self

    @staticmethod
    def _tree_proba(
        tree: ClassificationTree, features: NDArray[np.float64], n_classes: int
    ) -> NDArray[np.float64]:
        """Tree probabilities in the forest's class order.

        A bootstrap sample can miss a rare class entirely; that tree then knows
        fewer classes, so its columns are placed by their encoded label.
        """

        probabilities = np.zeros((features.shape[0], n_classes))
        probabilities[:, tree.classes_] = tree.predict_proba(features)
        return probabilities

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' class probabilities.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to classify.

        Returns
        -------
        ndarray of shape (n, K)
            :math:`\\frac{1}{B}\\sum_b \\hat p_b(x)`; columns follow
            ``classes_`` and each row sums to one.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        check_fitted(self, "estimators_")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        total = np.zeros((array.shape[0], self.classes_.size))
        for tree in self.estimators_:
            total += self._tree_proba(tree, array, self.classes_.size)
        return total / len(self.estimators_)

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the class with the highest averaged probability.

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

        probabilities = self.predict_proba(features)  # checks the model is fitted
        return self.classes_[np.argmax(probabilities, axis=1)]


# --------------------------------------------------------------------------
# Random forest regressor
# --------------------------------------------------------------------------


class RandomForestRegressor(RegressorMixin, BaseEstimator):
    """Random forest regressor built from student ``RegressionTree``s.

    Tree :math:`b` is grown on a bootstrap sample (a row drawn :math:`k` times
    gets sample weight :math:`k`) and, when ``max_features`` is below the
    number of features, examines a fresh random subset of features at every
    node. The forest predicts the mean of the trees,

    .. math::

        \\hat f(x) = \\frac{1}{B} \\sum_{b=1}^{B} \\hat f_b(x).

    If each tree's prediction has variance :math:`\\sigma^2` and two trees'
    predictions have correlation :math:`\\rho`, then

    .. math::

        \\operatorname{Var}\\big(\\hat f(x)\\big)
        = \\rho\\sigma^2 + \\frac{1-\\rho}{B}\\sigma^2,

    so adding trees drives the second term to zero while the bias stays that
    of a single deep tree; bootstrapping and feature sampling shrink
    :math:`\\rho` and hence the first term. Draws use the same order as
    :class:`RandomForest` (per tree: tree seed, then bootstrap sample).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of trees :math:`B`; at least 1.
    max_depth : int or None, default=None
        Maximum depth of every tree; ``None`` grows until other rules stop.
    min_samples_split : int, default=2
        Smallest node (in rows) a tree may split; at least 2.
    min_samples_leaf : int, default=1
        Smallest number of rows in each child; at least 1.
    max_features : int, float, "sqrt", or None, default=1.0
        Features examined per node: ``None`` or ``1.0`` (all, i.e. plain
        bagging, scikit-learn's default for regression), an integer, a
        fraction in ``(0, 1]`` (``max(1, floor(fraction * d))``; Breiman's
        classic choice is ``1/3``), or ``"sqrt"``.
    bootstrap : bool, default=True
        Draw a bootstrap sample for each tree; ``False`` fits every tree on all
        rows (diversity then comes only from feature sampling).
    oob_score : bool, default=False
        Compute out-of-bag predictions and their :math:`R^2`; requires
        ``bootstrap=True``.
    random_state : int or None, default=None
        Seed for bootstrap samples and per-tree feature sampling.

    Attributes
    ----------
    estimators_ : list of RegressionTree
        The fitted trees, in the order they were grown.
    n_features_in_ : int
        Number of features seen during ``fit``.
    feature_importances_ : ndarray of shape (d,)
        Mean of the trees' normalized variance-decrease importances.
    oob_prediction_ : ndarray of shape (n,)
        Mean prediction of the trees whose bootstrap sample left each
        training row out (``NaN`` for a row that was in every sample). Only
        when ``oob_score=True``.
    oob_score_ : float
        :math:`R^2 = 1 - \\sum_i (y_i - \\hat f_{\\text{oob}}(x_i))^2 /
        \\sum_i (y_i - \\bar y)^2` over rows with an out-of-bag prediction,
        an honest estimate of held-out :math:`R^2`. ``NaN`` (with a warning)
        if no row was ever out of bag. Only when ``oob_score=True``.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, which catches values set
        later with ``set_params``) if a hyperparameter is invalid, including
        ``oob_score=True`` with ``bootstrap=False``.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        max_depth: int | None = None,
        min_samples_split: int = 2,
        min_samples_leaf: int = 1,
        max_features: int | float | str | None = 1.0,
        bootstrap: bool = True,
        oob_score: bool = False,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features
        self.bootstrap = bootstrap
        self.oob_score = oob_score
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        _check_forest_params(self)
        if check_bool("oob_score", self.oob_score) and not self.bootstrap:
            raise ValueError("oob_score requires bootstrap=True")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Grow ``n_estimators`` regression trees on bootstrap samples.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Finite training features.
        targets : array-like of shape (n,)
            Finite target values.

        Returns
        -------
        RandomForestRegressor
            The fitted forest (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, ``features`` is not a nonempty
            finite 2-D array, ``targets`` has the wrong length or a non-finite
            value, or an integer ``max_features`` exceeds ``d``.
        """

        self._validate_params()
        array = check_features(features)
        values = check_regression_targets(targets, array.shape[0])
        rows = array.shape[0]
        rng = np.random.default_rng(self.random_state)

        estimators = []
        oob_sum = np.zeros(rows)
        oob_count = np.zeros(rows)
        for seed, counts in _bagging_draws(
            rng, rows, self.n_estimators, self.bootstrap
        ):
            tree = RegressionTree(
                max_depth=self.max_depth,
                min_samples_split=self.min_samples_split,
                min_samples_leaf=self.min_samples_leaf,
                max_features=self.max_features,
                random_state=seed,
            )
            used = counts > 0
            tree.fit(array[used], values[used], sample_weight=counts[used])
            estimators.append(tree)
            if self.oob_score and (~used).any():
                oob_sum[~used] += tree.predict(array[~used])
                oob_count[~used] += 1

        self.estimators_ = estimators
        self.n_features_in_ = array.shape[1]
        self.feature_importances_ = _mean_importances(estimators)
        if self.oob_score:
            with np.errstate(invalid="ignore"):
                self.oob_prediction_ = oob_sum / oob_count
            seen = oob_count > 0
            if seen.any():
                self.oob_score_ = float(
                    r2_score(values[seen], self.oob_prediction_[seen])
                )
            else:
                warnings.warn(
                    "no row was out of bag; oob_score_ is NaN "
                    "(use more trees or more rows)",
                    UserWarning,
                    stacklevel=2,
                )
                self.oob_score_ = float("nan")
        return self

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Average the trees' predictions.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to predict.

        Returns
        -------
        ndarray of shape (n,)
            :math:`\\hat f(x) = \\frac{1}{B}\\sum_b \\hat f_b(x)`.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        check_fitted(self, "estimators_")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        total = np.zeros(array.shape[0])
        for tree in self.estimators_:
            total += tree.predict(array)
        return total / len(self.estimators_)


# --------------------------------------------------------------------------
# Gradient boosting
# --------------------------------------------------------------------------


class GradientBoostingBinaryClassifier(ClassifierMixin, BaseEstimator):
    """Gradient-boosted regression trees for two-class log-loss.

    After :math:`M` stages the score is
    :math:`F_M(x) = F_0 + \\eta \\sum_{m=1}^{M} \\gamma_{m,\\text{leaf}_m(x)}`
    and :math:`P(y = \\text{classes\\_}[1] \\mid x) = \\sigma(F_M(x))` (module
    docstring).

    Parameters
    ----------
    n_estimators : int, default=100
        Number of boosting stages (trees) :math:`M`; at least 1.
    learning_rate : float, default=0.1
        Shrinkage :math:`\\eta \\in (0, 1]` applied to every stage.
    max_depth : int or None, default=3
        Depth limit for each stage's regression tree (shallow trees are the
        norm: depth 3 allows three-way interactions).
    min_samples_leaf : int, default=1
        Smallest number of rows in each leaf of a stage tree.
    subsample : float, default=1.0
        Fraction in ``(0, 1]`` of rows, drawn without replacement, used to
        grow each stage (stochastic gradient boosting); ``1.0`` uses all rows.
    random_state : int or None, default=None
        Seed for subsampling.

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        The two sorted class labels; ``classes_[1]`` is the positive class.
    n_features_in_ : int
        Number of features seen during ``fit``.
    init_score_ : float
        Starting log-odds :math:`F_0 = \\log(\\bar y / (1 - \\bar y))`.
    estimators_ : list of RegressionTree
        One tree per stage, with Newton-step leaf values :math:`\\gamma`.
    train_loss_ : ndarray of shape (n_estimators,)
        Mean training log-loss after each stage.
    feature_importances_ : ndarray of shape (d,)
        Mean of the stage trees' normalized importances.

    Raises
    ------
    ValueError
        From the constructor (and again from ``fit``, which catches values set
        later with ``set_params``) if a hyperparameter is invalid.
    """

    def __init__(
        self,
        *,
        n_estimators: int = 100,
        learning_rate: float = 0.1,
        max_depth: int | None = 3,
        min_samples_leaf: int = 1,
        subsample: float = 1.0,
        random_state: int | None = None,
    ) -> None:
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.min_samples_leaf = min_samples_leaf
        self.subsample = subsample
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        _check_n_estimators(self.n_estimators)
        check_real(
            "learning_rate", self.learning_rate,
            minimum=0.0, exclusive_minimum=True, maximum=1.0,
            message="learning_rate must lie in (0, 1]",
        )  # fmt: skip
        check_real(
            "subsample", self.subsample,
            minimum=0.0, exclusive_minimum=True, maximum=1.0,
            message="subsample must lie in (0, 1]",
        )  # fmt: skip
        _check_tree_params(
            max_depth=self.max_depth,
            min_samples_split=2,
            min_samples_leaf=self.min_samples_leaf,
            max_features=None,
        )
        _check_random_state(self.random_state)

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Run ``n_estimators`` boosting stages.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Finite training features.
        targets : array-like of shape (n,)
            Labels with exactly two distinct, non-missing values.

        Returns
        -------
        GradientBoostingBinaryClassifier
            The fitted model (``self``).

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, ``features`` is not a nonempty
            finite 2-D array, or ``targets`` has the wrong length, a missing
            label, or other than two classes.
        """

        self._validate_params()
        array = check_features(features)
        classes, encoded = check_classification_targets(targets, array.shape[0])
        if classes.size != 2:
            raise ValueError(
                "GradientBoostingBinaryClassifier needs exactly two classes"
            )
        y = encoded.astype(float)
        rows = array.shape[0]
        rng = np.random.default_rng(self.random_state)

        rate = y.mean()
        self.init_score_ = float(np.log(rate / (1 - rate)))
        scores = np.full(rows, self.init_score_)
        estimators = []
        losses = []
        sample_size = max(1, int(round(self.subsample * rows)))
        for _ in range(self.n_estimators):
            probability = _sigmoid(scores)
            residual = y - probability
            if sample_size < rows:
                in_bag = np.sort(rng.choice(rows, size=sample_size, replace=False))
            else:
                in_bag = np.arange(rows)
            tree = RegressionTree(
                max_depth=self.max_depth, min_samples_leaf=self.min_samples_leaf
            ).fit(array[in_bag], residual[in_bag])
            # Newton step per leaf: sum(r) / sum(p(1 - p)) over in-bag rows.
            leaves = tree.apply(array[in_bag])
            numerator = np.bincount(
                leaves, weights=residual[in_bag], minlength=tree.tree_["left"].size
            )
            denominator = np.bincount(
                leaves,
                weights=(probability * (1 - probability))[in_bag],
                minlength=tree.tree_["left"].size,
            )
            is_leaf = tree.tree_["left"] == -1
            step = np.zeros_like(numerator)
            usable = is_leaf & (np.abs(denominator) >= 1e-150)
            step[usable] = numerator[usable] / denominator[usable]
            tree.tree_["value"][is_leaf, 0] = step[is_leaf]

            scores += self.learning_rate * tree.predict(array)
            estimators.append(tree)
            losses.append(_log_loss(y, scores))

        self.estimators_ = estimators
        self.classes_ = classes
        self.n_features_in_ = array.shape[1]
        self.train_loss_ = np.asarray(losses)
        self.feature_importances_ = _mean_importances(estimators)
        return self

    def _check(self, features: ArrayLike) -> NDArray[np.float64]:
        check_fitted(self, "estimators_")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        return array

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the boosted log-odds score :math:`F(x)`.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to score.

        Returns
        -------
        ndarray of shape (n,)
            :math:`F(x) = F_0 + \\eta\\sum_m \\gamma_{m,\\text{leaf}_m(x)}`;
            positive scores favor ``classes_[1]``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        array = self._check(features)
        scores = np.full(array.shape[0], self.init_score_)
        for tree in self.estimators_:
            scores += self.learning_rate * tree.predict(array)
        return scores

    def staged_predict_proba(
        self, features: ArrayLike
    ) -> Iterator[NDArray[np.float64]]:
        """Yield class probabilities after each stage (for learning curves).

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to score.

        Yields
        ------
        ndarray of shape (n, 2)
            ``[1 - sigma(F_m), sigma(F_m)]`` after stage ``m = 1 .. M``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (raised on the first ``next``).
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        array = self._check(features)
        scores = np.full(array.shape[0], self.init_score_)
        for tree in self.estimators_:
            scores += self.learning_rate * tree.predict(array)
            probability = _sigmoid(scores)
            yield np.column_stack([1 - probability, probability])

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return ``[P(classes_[0]), P(classes_[1])]`` for each row.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to score.

        Returns
        -------
        ndarray of shape (n, 2)
            ``[1 - sigma(F(x)), sigma(F(x))]``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        probability = _sigmoid(self.decision_function(features))
        return np.column_stack([1 - probability, probability])

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the more probable class.

        Parameters
        ----------
        features : array-like of shape (n, d)
            Rows to classify.

        Returns
        -------
        ndarray of shape (n,)
            ``classes_[1]`` where :math:`F(x) > 0`, else ``classes_[0]``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``features`` is invalid or has the wrong number of columns.
        """

        scores = self.decision_function(features)  # checks the model is fitted
        return self.classes_[(scores > 0).astype(int)]

    def stump_contribution(
        self, feature: int, values: ArrayLike
    ) -> NDArray[np.float64]:
        """Return feature ``feature``'s additive log-odds term at ``values``.

        With ``max_depth=1`` every stage is a stump on a single feature, so the
        model is exactly additive: :math:`F(x) = F_0 + \\sum_j f_j(x_j)`. This
        returns :math:`f_j` evaluated at each value, so the curve can be
        plotted and compared with a linear model's straight line. Summing the
        contributions of all features and adding ``init_score_`` reproduces
        ``decision_function``.

        Parameters
        ----------
        feature : int
            Column index :math:`j`, in ``[0, n_features_in_)``.
        values : array-like
            Values :math:`x_j` at which to evaluate :math:`f_j` (flattened).

        Returns
        -------
        ndarray of shape (len(values),)
            :math:`f_j(x_j) = \\eta \\sum_{m:\\, \\text{stump } m \\text{ splits }
            j} \\gamma_{m,\\text{leaf}_m(x_j)}`.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called.
        ValueError
            If ``max_depth`` is not 1, ``feature`` is out of range, or
            ``values`` is not finite.
        """

        check_fitted(self, "estimators_", "computing stump contributions")
        if self.max_depth != 1:
            raise ValueError("stump contributions are defined only for max_depth=1")
        check_int(
            "feature", feature, minimum=0, maximum=self.n_features_in_ - 1,
            message="feature index out of range",
        )  # fmt: skip
        points = np.asarray(values, dtype=float).ravel()
        if not np.isfinite(points).all():
            raise ValueError("values must be finite")
        contribution = np.zeros(points.size)
        for tree in self.estimators_:
            nodes = tree.tree_
            if nodes["left"][0] == -1:  # a stage that could not split adds a constant
                continue
            if nodes["feature"][0] != feature:
                continue
            leaf = np.where(
                points <= nodes["threshold"][0], nodes["left"][0], nodes["right"][0]
            )
            contribution += self.learning_rate * nodes["value"][leaf, 0]
        return contribution


def _sigmoid(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    return 0.5 * (1.0 + np.tanh(0.5 * scores))  # overflow-free logistic


def _log_loss(y: NDArray[np.float64], scores: NDArray[np.float64]) -> float:
    # -[y log p + (1 - y) log(1 - p)] = log(1 + e^F) - y F, computed stably.
    return float(np.mean(np.logaddexp(0.0, scores) - y * scores))
