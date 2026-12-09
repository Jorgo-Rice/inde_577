"""Logistic regression (binary and multinomial) fitted by batch gradient descent.

:class:`SoftmaxRegression` is this package's **logistic regression**
classifier. It implements multinomial logistic regression (also called
softmax regression); with two classes it is exactly ordinary binary logistic
regression, as shown below.

Mathematical contract
---------------------
Let :math:`X \\in \\mathbb{R}^{n \\times d}` hold one observation per row and let
:math:`Y \\in \\{0, 1\\}^{n \\times K}` be the one-hot encoding of ``K`` class
labels. The model has weights :math:`W \\in \\mathbb{R}^{d \\times K}` and
intercepts :math:`b \\in \\mathbb{R}^{K}` and predicts class probabilities

.. math::

    P = \\operatorname{softmax}(X W + \\mathbf{1} b^\\top),
    \\qquad P_{ik} = \\frac{e^{z_{ik}}}{\\sum_j e^{z_{ij}}}.

Fitting minimizes the (optionally weighted) mean cross-entropy plus an L2
penalty on ``W`` (the intercepts are not penalized). With sample weights
:math:`s_i > 0` and :math:`S = \\sum_i s_i`:

.. math::

    J(W, b) = -\\frac{1}{S} \\sum_{i,k} s_i Y_{ik} \\log P_{ik}
              + \\frac{\\lambda}{2} \\lVert W \\rVert_F^2 .

Its gradients are

.. math::

    \\nabla_W J = \\frac{1}{S} X^\\top \\operatorname{diag}(s) (P - Y) + \\lambda W,
    \\qquad
    \\nabla_b J = \\frac{1}{S} s^\\top (P - Y).

Unweighted fitting is the case :math:`s_i = 1`. Class weighting sets
:math:`s_i` from the label of row ``i`` so that a rare class (such as churned
users) contributes as much to the objective as a common one.

Binary case: logistic regression
--------------------------------
For :math:`K = 2` write :math:`z_{ik} = x_i^\\top w_k + b_k`. Dividing the
numerator and denominator of the softmax by :math:`e^{z_{i1}}` gives

.. math::

    P_{i1} = \\frac{e^{z_{i1}}}{e^{z_{i0}} + e^{z_{i1}}}
           = \\frac{1}{1 + e^{-(z_{i1} - z_{i0})}}
           = \\sigma\\!\\left(x_i^\\top w + b\\right),
    \\qquad w = w_1 - w_0,\\; b = b_1 - b_0,

where :math:`\\sigma(t) = 1 / (1 + e^{-t})` is the logistic (sigmoid)
function, and :math:`P_{i0} = 1 - P_{i1}`. The cross-entropy becomes the
binary log-loss :math:`-[y_i \\log \\sigma(\\cdot) + (1 - y_i) \\log(1 -
\\sigma(\\cdot))]`, so the two-class model is binary logistic regression with
log-odds :math:`\\log(P_{i1} / P_{i0}) = x_i^\\top w + b`, which is what
:meth:`SoftmaxRegression.decision_function` returns for two classes.

Optimization and comparison with scikit-learn
---------------------------------------------
``J`` is convex, so batch gradient descent with a small enough step size
converges to a global minimizer. With ``l2_penalty > 0`` the minimizer is
unique, which makes a differential comparison with scikit-learn's
``LogisticRegression(C=1 / (S * l2_penalty))`` meaningful for three or more
classes. For two classes scikit-learn fits a single weight vector
:math:`w = w_1 - w_0`; at the softmax optimum :math:`w_0 = -w_1`, so the ridge
term equals :math:`(\\lambda / 4) \\lVert w \\rVert^2` and the matching setting
is ``C = 2 / (S * l2_penalty)``. Predicted probabilities are identical.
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


def softmax(scores: ArrayLike) -> NDArray[np.float64]:
    """Return row-wise softmax probabilities computed in a numerically stable way.

    Computes :math:`P_{ik} = e^{z_{ik}} / \\sum_j e^{z_{ij}}`. Subtracting each
    row's maximum leaves the result unchanged mathematically but prevents
    ``exp`` from overflowing for large scores.

    Parameters
    ----------
    scores : array-like of shape (n, K)
        Class scores :math:`z`, one row per observation.

    Returns
    -------
    ndarray of shape (n, K)
        Probabilities; each row is nonnegative and sums to one.

    Raises
    ------
    ValueError
        If ``scores`` is not two-dimensional.
    """

    array = np.asarray(scores, dtype=float)
    if array.ndim != 2:
        raise ValueError("scores must be a two-dimensional array")
    shifted = array - array.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def cross_entropy_objective(
    weights: NDArray[np.float64],
    intercepts: NDArray[np.float64],
    features: NDArray[np.float64],
    one_hot_targets: NDArray[np.float64],
    l2_penalty: float = 0.0,
    sample_weights: NDArray[np.float64] | None = None,
) -> tuple[float, NDArray[np.float64], NDArray[np.float64]]:
    """Evaluate the penalized, weighted mean cross-entropy and its gradients.

    Computes :math:`J(W, b)`, :math:`\\nabla_W J` and :math:`\\nabla_b J` as
    defined in the module docstring. Inputs are used as given (no
    validation), since this is called once per gradient-descent iteration.

    Parameters
    ----------
    weights : ndarray of shape (d, K)
        Weight matrix :math:`W`.
    intercepts : ndarray of shape (K,)
        Intercept vector :math:`b`.
    features : ndarray of shape (n, d)
        Design matrix :math:`X`.
    one_hot_targets : ndarray of shape (n, K)
        One-hot label matrix :math:`Y`.
    l2_penalty : float, default=0.0
        Nonnegative ridge strength :math:`\\lambda` applied to ``weights`` only.
    sample_weights : ndarray of shape (n,), optional
        Positive weight :math:`s_i` per row; ``None`` means equal weights.

    Returns
    -------
    objective : float
        :math:`J(W, b)`.
    weight_gradient : ndarray of shape (d, K)
        :math:`\\nabla_W J`.
    intercept_gradient : ndarray of shape (K,)
        :math:`\\nabla_b J`.
    """

    scores = features @ weights + intercepts
    # log-sum-exp keeps log(P) finite even when one probability underflows.
    row_max = scores.max(axis=1, keepdims=True)
    log_normalizer = row_max + np.log(
        np.exp(scores - row_max).sum(axis=1, keepdims=True)
    )
    log_probabilities = scores - log_normalizer
    if sample_weights is None:
        sample_weights = np.ones(features.shape[0])
    total_weight = float(sample_weights.sum())
    row_losses = -np.sum(one_hot_targets * log_probabilities, axis=1)
    data_loss = float(sample_weights @ row_losses) / total_weight
    penalty = 0.5 * l2_penalty * float(np.sum(weights**2))

    residual = (np.exp(log_probabilities) - one_hot_targets) * sample_weights[:, None]
    weight_gradient = features.T @ residual / total_weight + l2_penalty * weights
    intercept_gradient = residual.sum(axis=0) / total_weight
    return data_loss + penalty, weight_gradient, intercept_gradient


class SoftmaxRegression(ClassifierMixin, BaseEstimator):
    """Logistic regression (multinomial / softmax) fitted by batch gradient descent.

    This is the package's logistic regression classifier. For ``K`` classes it
    models :math:`P(y = k \\mid x) = e^{z_k} / \\sum_j e^{z_j}` with
    :math:`z_k = x^\\top w_k + b_k`. With two classes it is exactly binary
    logistic regression: :math:`P(y = 1 \\mid x) = \\sigma(x^\\top (w_1 - w_0) +
    b_1 - b_0)` with the sigmoid :math:`\\sigma(t) = 1 / (1 + e^{-t})` (see
    the module docstring for the derivation).

    Parameters
    ----------
    learning_rate : float, default=0.1
        Finite positive gradient-descent step size.
    max_iterations : int, default=5_000
        Positive maximum number of parameter updates.
    tolerance : float, default=1e-6
        Finite nonnegative stopping threshold on the Euclidean norm of the full
        gradient :math:`(\\nabla_W J, \\nabla_b J)`.
    l2_penalty : float, default=0.0
        Finite nonnegative ridge strength :math:`\\lambda` applied to the
        weights (not the intercepts).
    class_weight : None, "balanced" or dict, default=None
        ``None`` (all rows weigh 1), ``"balanced"`` (row weight
        :math:`n / (K n_k)` for a row of class ``k``, so every class carries
        equal total weight), or a mapping from label to a finite positive
        weight; labels missing from the mapping get weight 1.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
        Sorted class labels seen during ``fit``.
    coef_ : ndarray of shape (n_features, K)
        Fitted weight matrix ``W`` (one column per class).
    intercept_ : ndarray of shape (K,)
        Fitted intercepts ``b``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    loss_history_ : ndarray of shape (n_evaluations,)
        Objective value :math:`J` evaluated at the start of each iteration;
        useful for convergence plots.
    n_iter_ : int
        Number of parameter updates actually performed.
    converged_ : bool
        Whether the gradient-norm tolerance was reached.

    Raises
    ------
    ValueError
        From the constructor and from ``fit`` if a hyperparameter is invalid
        (for example nonpositive, NaN, infinite, a bool, or a non-integer
        ``max_iterations``).

    Notes
    -----
    Hyperparameters are validated when the model is constructed and again at
    the start of every ``fit``, so values changed with ``set_params`` are
    checked too. Scale features before fitting: gradient descent with one
    global step size converges slowly when features have very different
    units. A full-batch iteration costs :math:`O(n d K)`. Fitting uses no
    random numbers, so it is deterministic.
    """

    def __init__(
        self,
        *,
        learning_rate: float = 0.1,
        max_iterations: int = 5_000,
        tolerance: float = 1e-6,
        l2_penalty: float = 0.0,
        class_weight: str | dict | None = None,
    ) -> None:
        self.learning_rate = learning_rate
        self.max_iterations = max_iterations
        self.tolerance = tolerance
        self.l2_penalty = l2_penalty
        self.class_weight = class_weight
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        check_real(
            "learning_rate",
            self.learning_rate,
            minimum=0.0,
            exclusive_minimum=True,
            message="learning_rate must be a finite positive number",
        )
        check_int(
            "max_iterations",
            self.max_iterations,
            minimum=1,
            message="max_iterations must be a positive integer",
        )
        check_real(
            "tolerance",
            self.tolerance,
            minimum=0.0,
            message="tolerance must be a finite nonnegative number",
        )
        check_real(
            "l2_penalty",
            self.l2_penalty,
            minimum=0.0,
            message="l2_penalty must be a finite nonnegative number",
        )
        if isinstance(self.class_weight, Mapping):
            for weight in self.class_weight.values():
                check_real(
                    "class_weight",
                    weight,
                    minimum=0.0,
                    exclusive_minimum=True,
                    message="class weights must be finite positive numbers",
                )
        elif self.class_weight is not None and not (
            isinstance(self.class_weight, str) and self.class_weight == "balanced"
        ):
            raise ValueError("class_weight must be None, 'balanced', or a dict")

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Fit weights and intercepts by gradient descent and record the loss.

        Starting from :math:`W = 0, b = 0`, repeats
        :math:`W \\leftarrow W - \\eta \\nabla_W J` and
        :math:`b \\leftarrow b - \\eta \\nabla_b J` (with :math:`\\eta` =
        ``learning_rate``) until the gradient norm is at most ``tolerance`` or
        ``max_iterations`` updates have been made.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features; finite values.
        targets : array-like of shape (n_samples,)
            Class labels; at least two distinct classes and no missing values.

        Returns
        -------
        self : SoftmaxRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, the features are empty or not
            finite, the targets are misaligned or contain missing labels, or
            fewer than two classes are present.
        FloatingPointError
            If the objective becomes non-finite, which signals that the step
            size is too large for the curvature of the problem.
        """

        self._validate_params()
        learning_rate = float(self.learning_rate)
        max_iterations = int(self.max_iterations)
        tolerance = float(self.tolerance)
        l2_penalty = float(self.l2_penalty)

        array = check_features(features)
        classes, encoded = _encoded_labels(targets, array.shape[0])

        sample_count, feature_count = array.shape
        one_hot = np.zeros((sample_count, classes.size), dtype=float)
        one_hot[np.arange(sample_count), encoded] = 1.0
        sample_weights = self._row_weights(classes, encoded)

        weights = np.zeros((feature_count, classes.size), dtype=float)
        intercepts = np.zeros(classes.size, dtype=float)
        losses: list[float] = []
        converged = False
        iterations = 0
        for iterations in range(max_iterations):  # noqa: B007
            with np.errstate(over="ignore", invalid="ignore"):
                loss, weight_gradient, intercept_gradient = cross_entropy_objective(
                    weights,
                    intercepts,
                    array,
                    one_hot,
                    l2_penalty,
                    sample_weights,
                )
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "gradient descent diverged; reduce learning_rate or scale "
                    "the features"
                )
            losses.append(loss)
            gradient_norm = float(
                np.sqrt(np.sum(weight_gradient**2) + np.sum(intercept_gradient**2))
            )
            if gradient_norm <= tolerance:
                converged = True
                break
            weights -= learning_rate * weight_gradient
            intercepts -= learning_rate * intercept_gradient
        else:
            iterations = max_iterations

        self.classes_ = classes
        self.coef_ = weights
        self.intercept_ = intercepts
        self.loss_history_ = np.asarray(losses)
        self.n_iter_ = iterations
        self.converged_ = converged
        self.n_features_in_ = feature_count
        return self

    def _row_weights(
        self, classes: NDArray[np.generic], encoded: NDArray[np.intp]
    ) -> NDArray[np.float64]:
        if self.class_weight is None:
            return np.ones(encoded.size)
        if self.class_weight == "balanced":
            counts = np.bincount(encoded, minlength=classes.size)
            per_class = encoded.size / (classes.size * counts)
        else:
            per_class = np.array(
                [float(self.class_weight.get(label, 1.0)) for label in classes.tolist()]
            )
        return per_class[encoded]

    def class_scores(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the linear score of every class, :math:`Z = X W + b`.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Rows to score; finite values.

        Returns
        -------
        ndarray of shape (n_samples, K)
            Score :math:`z_{ik}` of class ``classes_[k]`` for row ``i``.

        Raises
        ------
        NotFittedError
            If the model has not been fitted (also a ``RuntimeError`` and
            scikit-learn's ``NotFittedError``).
        ValueError
            If the features are not finite or have the wrong number of columns.
        """

        check_fitted(self, "coef_", "prediction")
        array = check_features(features)
        check_feature_count(array, self.n_features_in_)
        return array @ self.coef_ + self.intercept_

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return scores in scikit-learn's convention.

        For two classes this is one log-odds score per row,
        :math:`z_1 - z_0 = \\log(p_1 / p_0)`, shape ``(n,)``; scikit-learn's
        ranking metrics (average precision, ROC-AUC) require that shape. For
        three or more classes it is the ``(n, K)`` matrix of class scores.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Rows to score; finite values.

        Returns
        -------
        ndarray of shape (n_samples,) or (n_samples, K)
            Log-odds of ``classes_[1]`` for two classes, otherwise class scores.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If the features are not finite or have the wrong number of columns.
        """

        scores = self.class_scores(features)
        if scores.shape[1] == 2:
            return scores[:, 1] - scores[:, 0]
        return scores

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities :math:`\\operatorname{softmax}(X W + b)`.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Rows to score; finite values.

        Returns
        -------
        ndarray of shape (n_samples, K)
            Probabilities; columns follow ``classes_`` and rows sum to one.

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If the features are not finite or have the wrong number of columns.
        """

        return softmax(self.class_scores(features))

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the most probable class label for each row.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Rows to classify; finite values.

        Returns
        -------
        ndarray of shape (n_samples,)
            Labels from ``classes_`` with the largest score (equivalently, the
            largest probability).

        Raises
        ------
        NotFittedError
            If the model has not been fitted.
        ValueError
            If the features are not finite or have the wrong number of columns.
        """

        scores = self.class_scores(features)
        return self.classes_[np.argmax(scores, axis=1)]


def _encoded_labels(
    targets: ArrayLike, n_samples: int
) -> tuple[NDArray[np.generic], NDArray[np.intp]]:
    """Validate and encode labels, keeping this module's single-class message."""

    try:
        return check_classification_targets(targets, n_samples)
    except ValueError as error:
        if "at least two classes" in str(error):
            raise ValueError("at least two distinct classes are required") from error
        raise
