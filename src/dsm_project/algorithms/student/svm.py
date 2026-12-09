"""Linear support vector machine trained by subgradient descent.

Mathematical contract
---------------------
Labels are mapped to :math:`y_i \\in \\{-1, +1\\}` (the larger label is
:math:`+1`). The model scores a row with :math:`f(x) = w^\\top x + b` and
minimizes the regularized **hinge loss**

.. math::

    J(w, b) = \\frac{\\lambda}{2} \\lVert w \\rVert^2
              + \\frac{1}{S} \\sum_{i=1}^{n}
                s_i \\max\\bigl(0,\\; 1 - y_i f(x_i)\\bigr),

with optional row weights :math:`s_i` and :math:`S = \\sum_i s_i`. The hinge is
zero for rows classified correctly *with margin* (:math:`y_i f(x_i) \\ge 1`),
so only rows on or inside the margin, the support vectors, shape the
solution. The intercept :math:`b` is not penalized.

The hinge is not differentiable at the margin, so training uses a
**subgradient**:

.. math::

    g_w = \\lambda w - \\frac{1}{S}\\sum_{i \\in M} s_i y_i x_i, \\qquad
    g_b = -\\frac{1}{S}\\sum_{i \\in M} s_i y_i,

where :math:`M` is the set of rows with :math:`y_i f(x_i) < 1`. Subgradient
steps do not decrease :math:`J` every time, so the step size shrinks as
:math:`\\eta_t = \\eta_0 / \\sqrt{t}` and the iterate with the lowest objective
is kept. :math:`J` is convex, so the best iterate approaches the optimum.

With :math:`\\lambda = 1 / (C n)` this is the objective scikit-learn's
``SVC(kernel="linear", C=C)`` minimizes (unweighted case), which is how the
implementation is verified.

An SVM gives scores, not probabilities. ``decision_function`` is the right
input for ranking metrics such as average precision.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, ClassifierMixin

from dsm_project.algorithms.student._checks import (
    check_classification_targets,
    check_feature_count,
    check_features,
    check_fitted,
    check_int,
    check_real,
)


def hinge_objective(
    weights: NDArray[np.float64],
    intercept: float,
    features: NDArray[np.float64],
    signed_targets: NDArray[np.float64],
    l2_penalty: float,
    row_weights: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64], float]:
    """Return the regularized hinge objective and one subgradient.

    Parameters
    ----------
    weights : ndarray of shape (d,)
        Coefficients :math:`w`.
    intercept : float
        Intercept :math:`b` (not penalized).
    features : ndarray of shape (n, d)
        Training rows :math:`x_i`.
    signed_targets : ndarray of shape (n,)
        Labels :math:`y_i \\in \\{-1, +1\\}`.
    l2_penalty : float
        Ridge strength :math:`\\lambda`.
    row_weights : ndarray of shape (n,) or None, default=None
        Row weights :math:`s_i`; ``None`` means all ones.

    Returns
    -------
    objective : float
        :math:`J(w, b) = \\frac{\\lambda}{2}\\lVert w \\rVert^2 + \\frac{1}{S}
        \\sum_i s_i \\max(0, 1 - y_i f(x_i))`.
    gradient_w : ndarray of shape (d,)
        Subgradient :math:`g_w` with respect to ``weights``.
    gradient_b : float
        Subgradient :math:`g_b` with respect to ``intercept``.
    """

    if row_weights is None:
        row_weights = np.ones(features.shape[0])
    total = float(row_weights.sum())
    margins = signed_targets * (features @ weights + intercept)
    violated = margins < 1.0
    hinge = float(row_weights @ np.maximum(0.0, 1.0 - margins)) / total
    objective = 0.5 * l2_penalty * float(weights @ weights) + hinge
    pull = row_weights[violated] * signed_targets[violated]
    gradient_w = l2_penalty * weights - features[violated].T @ pull / total
    gradient_b = -float(pull.sum()) / total
    return objective, gradient_w, gradient_b


class LinearSVM(ClassifierMixin, BaseEstimator):
    """Binary linear SVM (hinge loss, L2 penalty) fitted by subgradient descent.

    Parameters
    ----------
    l2_penalty : float, default=0.01
        Positive ridge strength :math:`\\lambda`; smaller values allow a
        narrower margin with fewer violations.
    learning_rate : float, default=1.0
        Positive initial step size :math:`\\eta_0`; step ``t`` uses
        :math:`\\eta_0 / \\sqrt{t}`.
    max_iterations : int, default=2000
        Positive number of full-batch subgradient steps.
    class_weight : None, "balanced" or dict, default=None
        ``None`` (every row weight 1), ``"balanced"`` (row weight
        :math:`n / (2 n_k)` for a row of class ``k``), or a mapping from label
        to positive finite weight (labels not in the mapping get weight 1).

    Attributes
    ----------
    classes_ : ndarray of shape (2,)
        Sorted class labels seen during ``fit``; ``classes_[1]`` is the
        positive (:math:`+1`) class.
    n_features_in_ : int
        Number of features seen during ``fit``.
    coef_ : ndarray of shape (n_features_in_,)
        Weights :math:`w` of the lowest-objective iterate.
    intercept_ : float
        Intercept :math:`b` of the lowest-objective iterate.
    objective_ : float
        Objective :math:`J(w, b)` of the kept iterate.
    objective_history_ : ndarray of shape (max_iterations,)
        Objective of the iterate before each step (it is not monotone; the
        best is kept).
    best_iteration_ : int
        Number of steps taken to reach the kept iterate (``0`` is the
        all-zero starting point).

    Raises
    ------
    ValueError
        If a hyperparameter is invalid (checked here and again in ``fit``).
    """

    def __init__(
        self,
        *,
        l2_penalty: float = 0.01,
        learning_rate: float = 1.0,
        max_iterations: int = 2_000,
        class_weight: str | dict | None = None,
    ) -> None:
        self.l2_penalty = l2_penalty
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.class_weight = class_weight
        self._validate_params()

    def _validate_params(self) -> None:
        """Raise ``ValueError`` if any hyperparameter is invalid."""

        check_real("l2_penalty", self.l2_penalty, minimum=0.0,
                   exclusive_minimum=True,
                   message="l2_penalty must be positive")  # fmt: skip
        check_real("learning_rate", self.learning_rate, minimum=0.0,
                   exclusive_minimum=True,
                   message="learning_rate must be positive")  # fmt: skip
        check_int("max_iterations", self.max_iterations, minimum=1,
                  message="max_iterations must be a positive integer")  # fmt: skip
        if isinstance(self.class_weight, Mapping):
            for weight in self.class_weight.values():
                check_real("class_weight", weight, minimum=0.0,
                           exclusive_minimum=True,
                           message="class weights must be positive")  # fmt: skip
        elif self.class_weight is not None and not (
            isinstance(self.class_weight, str) and self.class_weight == "balanced"
        ):
            raise ValueError("class_weight must be None, 'balanced', or a dict")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Run subgradient descent and keep the lowest-objective iterate.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training features.
        targets : array-like of shape (n_samples,)
            Exactly two distinct, non-missing class labels.

        Returns
        -------
        self : LinearSVM
            The fitted classifier.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, the features are not a finite
            nonempty 2-D array, or the labels are missing or do not contain
            exactly two classes.
        """

        self._validate_params()
        rows = check_features(features)
        classes, encoded = check_classification_targets(targets, rows.shape[0])
        if classes.size != 2:
            raise ValueError("LinearSVM needs exactly two classes")
        signed = np.where(encoded == 1, 1.0, -1.0)
        row_weights = self._row_weights(classes, encoded)

        weights = np.zeros(rows.shape[1])
        intercept = 0.0
        best = (np.inf, weights.copy(), intercept, 0)
        history = []
        for step in range(1, self.max_iterations + 1):
            objective, gradient_w, gradient_b = hinge_objective(
                weights, intercept, rows, signed, self.l2_penalty, row_weights
            )
            history.append(objective)
            if objective < best[0]:
                best = (objective, weights.copy(), intercept, step - 1)
            rate = self.learning_rate / np.sqrt(step)
            weights = weights - rate * gradient_w
            intercept = intercept - rate * gradient_b
        final = hinge_objective(
            weights, intercept, rows, signed, self.l2_penalty, row_weights
        )
        if final[0] < best[0]:
            best = (final[0], weights, intercept, self.max_iterations)

        self.objective_, self.coef_, self.intercept_, self.best_iteration_ = best
        self.objective_history_ = np.asarray(history)
        self.classes_ = classes
        self.n_features_in_ = rows.shape[1]
        return self

    def _row_weights(
        self, classes: NDArray[np.generic], encoded: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        """Return each training row's weight :math:`s_i` from ``class_weight``."""

        if self.class_weight is None:
            return np.ones(encoded.size)
        if self.class_weight == "balanced":
            counts = np.bincount(encoded, minlength=2)
            return (encoded.size / (2 * counts))[encoded]
        per_class = np.array(
            [float(self.class_weight.get(c, 1.0)) for c in classes.tolist()]
        )
        return per_class[encoded]

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the signed score :math:`w^\\top x + b` for each row.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m,)
            Scores; positive values favor ``classes_[1]``. These are margins,
            not probabilities.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_fitted(self, "coef_")
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        return rows @ self.coef_ + self.intercept_

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the predicted label for each row.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m,)
            ``classes_[1]`` where the score is positive, else ``classes_[0]``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        scores = self.decision_function(features)  # checks the model is fitted
        return self.classes_[(scores > 0).astype(int)]
