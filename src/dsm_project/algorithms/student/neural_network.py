"""Multilayer perceptron classifier with backpropagation, written from scratch.

Mathematical contract
---------------------
For layers :math:`\\ell = 1, \\dots, L` with weights :math:`W_\\ell` and biases
:math:`b_\\ell`, a mini-batch :math:`A_0 = X` flows forward as

.. math::

    Z_\\ell = A_{\\ell-1} W_\\ell + b_\\ell, \\qquad
    A_\\ell = \\operatorname{ReLU}(Z_\\ell) \\;(\\ell < L), \\qquad
    P = \\operatorname{softmax}(Z_L).

Training minimizes mean cross-entropy plus an L2 penalty on the weights,

.. math::

    J = -\\frac{1}{m} \\sum_{i,k} Y_{ik} \\log P_{ik}
        + \\frac{\\alpha}{2} \\sum_\\ell \\lVert W_\\ell \\rVert_F^2 .

**Backpropagation** applies the chain rule from the output backwards. With
:math:`\\Delta_L = (P - Y)/m` (softmax and cross-entropy cancel neatly),

.. math::

    \\nabla_{W_\\ell} J = A_{\\ell-1}^\\top \\Delta_\\ell + \\alpha W_\\ell, \\quad
    \\nabla_{b_\\ell} J = \\mathbf{1}^\\top \\Delta_\\ell, \\quad
    \\Delta_{\\ell-1} = (\\Delta_\\ell W_\\ell^\\top)
        \\odot \\mathbb{1}[Z_{\\ell-1} > 0].

Weights start from He initialization, :math:`\\mathcal{N}(0, 2/\\text{fan-in})`,
which keeps ReLU activations at a stable scale across layers; biases start at
zero. Parameters are updated on shuffled mini-batches with **Adam**, which
rescales each parameter's step by running averages of its gradient and squared
gradient. With gradient :math:`g` at step :math:`t`,

.. math::

    m \\leftarrow \\beta_1 m + (1 - \\beta_1) g, \\qquad
    v \\leftarrow \\beta_2 v + (1 - \\beta_2) g^2, \\qquad
    \\theta \\leftarrow \\theta - \\eta
        \\frac{m / (1 - \\beta_1^t)}{\\sqrt{v / (1 - \\beta_2^t)} + \\epsilon},

with :math:`\\beta_1 = 0.9`, :math:`\\beta_2 = 0.999`,
:math:`\\epsilon = 10^{-8}` and step size :math:`\\eta` = ``learning_rate``.
"""

from __future__ import annotations

from collections.abc import Sequence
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

Parameters = list[tuple[NDArray[np.float64], NDArray[np.float64]]]


def _softmax(scores: NDArray[np.float64]) -> NDArray[np.float64]:
    """Row-wise softmax, shifted by each row's maximum for stability."""

    shifted = scores - scores.max(axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def forward(
    parameters: Parameters, features: NDArray[np.float64]
) -> tuple[list[NDArray[np.float64]], list[NDArray[np.float64]]]:
    """Run the forward pass and keep every intermediate result.

    Parameters
    ----------
    parameters : list of (ndarray, ndarray)
        ``(W_l, b_l)`` per layer; ``W_l`` has shape ``(fan_in, fan_out)`` and
        ``b_l`` has shape ``(fan_out,)``.
    features : ndarray of shape (m, d)
        Input rows :math:`A_0 = X`.

    Returns
    -------
    pre_activations : list of ndarray
        :math:`Z_1, \\dots, Z_L`, one ``(m, fan_out)`` array per layer.
    activations : list of ndarray
        :math:`A_0, \\dots, A_L`; ``activations[0]`` is the input, hidden
        layers use ReLU, and ``activations[-1]`` holds the softmax
        probabilities.
    """

    activations, pre_activations = [features], []
    for index, (weights, bias) in enumerate(parameters):
        z = activations[-1] @ weights + bias
        pre_activations.append(z)
        last = index == len(parameters) - 1
        activations.append(_softmax(z) if last else np.maximum(z, 0.0))
    return pre_activations, activations


def loss_and_gradients(
    parameters: Parameters,
    features: NDArray[np.float64],
    one_hot: NDArray[np.float64],
    alpha: float = 0.0,
) -> tuple[float, Parameters]:
    """Return the penalized mean cross-entropy and its gradients.

    Parameters
    ----------
    parameters : list of (ndarray, ndarray)
        ``(W_l, b_l)`` per layer, as for :func:`forward`.
    features : ndarray of shape (m, d)
        Input rows.
    one_hot : ndarray of shape (m, K)
        One-hot encoded targets :math:`Y`.
    alpha : float, default=0.0
        L2 penalty strength :math:`\\alpha` on the weights (not the biases).

    Returns
    -------
    loss : float
        :math:`J = -\\frac{1}{m}\\sum_{i,k} Y_{ik}\\log P_{ik}
        + \\frac{\\alpha}{2}\\sum_\\ell \\lVert W_\\ell \\rVert_F^2`, with
        probabilities clipped below at ``1e-300`` inside the logarithm.
    gradients : list of (ndarray, ndarray)
        :math:`(\\nabla_{W_\\ell} J, \\nabla_{b_\\ell} J)` per layer, computed
        by backpropagation; shapes match ``parameters``.
    """

    pre_activations, activations = forward(parameters, features)
    probabilities = activations[-1]
    rows = features.shape[0]
    data_loss = (
        -float(np.sum(one_hot * np.log(np.clip(probabilities, 1e-300, None)))) / rows
    )
    penalty = 0.5 * alpha * sum(float(np.sum(w**2)) for w, _ in parameters)

    gradients: Parameters = [None] * len(parameters)  # type: ignore[list-item]
    delta = (probabilities - one_hot) / rows
    for index in range(len(parameters) - 1, -1, -1):
        weights, _ = parameters[index]
        grad_w = activations[index].T @ delta + alpha * weights
        grad_b = delta.sum(axis=0)
        gradients[index] = (grad_w, grad_b)
        if index > 0:
            delta = (delta @ weights.T) * (pre_activations[index - 1] > 0)
    return data_loss + penalty, gradients


class NeuralNetworkClassifier(ClassifierMixin, BaseEstimator):
    """Feed-forward neural network (ReLU hidden layers, softmax output).

    Parameters
    ----------
    hidden_layer_sizes : sequence of int, default=(32,)
        Positive width of each hidden layer, e.g. ``(32,)`` or ``(32, 16)``;
        at least one layer is required.
    alpha : float, default=1e-4
        Nonnegative L2 penalty :math:`\\alpha` on the weights.
    learning_rate : float, default=1e-3
        Positive Adam step size :math:`\\eta`.
    batch_size : int, default=128
        Positive number of rows per mini-batch (capped at the number of rows).
    max_epochs : int, default=200
        Positive maximum number of passes over the training data.
    tol : float, default=1e-5
        Nonnegative improvement an epoch loss must make over the best so far
        to reset the early-stopping counter.
    n_iter_no_change : int, default=10
        Stop after this many consecutive epochs without such an improvement.
    random_state : int, numpy.random.Generator or None, default=None
        Seed (a nonnegative integer) or generator for the He initialization
        and the per-epoch shuffling.

    Attributes
    ----------
    classes_ : ndarray of shape (K,)
        Sorted class labels seen during ``fit``.
    n_features_in_ : int
        Number of features seen during ``fit``.
    parameters_ : list of (ndarray, ndarray)
        Trained ``(weights, bias)`` per layer; weights have shape
        ``(fan_in, fan_out)`` and biases ``(fan_out,)``.
    loss_curve_ : ndarray of shape (n_epochs_,)
        Per epoch, the row-weighted mean of the mini-batch losses (penalty
        included) computed during that epoch.
    n_epochs_ : int
        Number of epochs actually run (at most ``max_epochs``).

    Raises
    ------
    ValueError
        If a hyperparameter is invalid (checked here and again in ``fit``).
    """

    def __init__(
        self,
        hidden_layer_sizes: Sequence[int] = (32,),
        *,
        alpha: float = 1e-4,
        learning_rate: float = 1e-3,
        batch_size: int = 128,
        max_epochs: int = 200,
        tol: float = 1e-5,
        n_iter_no_change: int = 10,
        random_state: int | np.random.Generator | None = None,
    ) -> None:
        self.hidden_layer_sizes = hidden_layer_sizes
        self.alpha = alpha
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.max_epochs = max_epochs
        self.tol = tol
        self.n_iter_no_change = n_iter_no_change
        self.random_state = random_state
        self._validate_params()

    def _validate_params(self) -> None:
        """Raise ``ValueError`` if any hyperparameter is invalid."""

        message = "hidden_layer_sizes must be positive integers"
        if isinstance(self.hidden_layer_sizes, str | bytes):
            raise ValueError(message)
        try:
            sizes = tuple(self.hidden_layer_sizes)
        except TypeError:
            raise ValueError(message) from None
        if not sizes:
            raise ValueError(message)
        for size in sizes:
            check_int("hidden_layer_sizes", size, minimum=1, message=message)
        check_real("alpha", self.alpha, minimum=0.0,
                   message="alpha must be nonnegative")  # fmt: skip
        check_real("learning_rate", self.learning_rate, minimum=0.0,
                   exclusive_minimum=True,
                   message="learning_rate must be positive")  # fmt: skip
        for name in ("batch_size", "max_epochs", "n_iter_no_change"):
            check_int(name, getattr(self, name), minimum=1,
                      message=f"{name} must be a positive integer")  # fmt: skip
        check_real("tol", self.tol, minimum=0.0, message="tol must be nonnegative")
        seed = self.random_state
        if seed is not None and not isinstance(seed, np.random.Generator):
            check_int(
                "random_state",
                seed,
                minimum=0,
                message="random_state must be None, a nonnegative integer, "
                "or a numpy Generator",
            )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Train with mini-batch Adam until the loss stops improving.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Finite training features.
        targets : array-like of shape (n_samples,)
            Class labels; at least two distinct, non-missing labels.

        Returns
        -------
        self : NeuralNetworkClassifier
            The fitted classifier.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, the features are not a finite
            nonempty 2-D array, or the labels are missing or have fewer than
            two classes.
        """

        self._validate_params()
        rows = check_features(features)
        try:
            classes, encoded = check_classification_targets(targets, rows.shape[0])
        except ValueError as error:
            if "at least two classes" not in str(error):
                raise
            message = "at least two distinct classes are required"
            raise ValueError(message) from error
        one_hot = np.eye(classes.size)[encoded]
        rng = np.random.default_rng(self.random_state)

        hidden = [int(size) for size in self.hidden_layer_sizes]
        sizes = [rows.shape[1], *hidden, classes.size]
        parameters: Parameters = [
            (
                rng.normal(0.0, np.sqrt(2.0 / fan_in), (fan_in, fan_out)),
                np.zeros(fan_out),
            )
            for fan_in, fan_out in zip(sizes[:-1], sizes[1:], strict=True)
        ]
        first = [(np.zeros_like(w), np.zeros_like(b)) for w, b in parameters]
        second = [(np.zeros_like(w), np.zeros_like(b)) for w, b in parameters]
        beta1, beta2, epsilon, step = 0.9, 0.999, 1e-8, 0

        batch = min(self.batch_size, rows.shape[0])
        losses, best, stale = [], np.inf, 0
        for _ in range(self.max_epochs):
            order = rng.permutation(rows.shape[0])
            epoch_loss = 0.0
            for start in range(0, rows.shape[0], batch):
                index = order[start : start + batch]
                loss, gradients = loss_and_gradients(
                    parameters, rows[index], one_hot[index], self.alpha
                )
                epoch_loss += loss * index.size
                step += 1
                updated = []
                for layer, ((w, b), (gw, gb)) in enumerate(
                    zip(parameters, gradients, strict=True)
                ):
                    mw, mb = first[layer]
                    vw, vb = second[layer]
                    mw, mb = (
                        beta1 * mw + (1 - beta1) * gw,
                        beta1 * mb + (1 - beta1) * gb,
                    )
                    vw, vb = (
                        beta2 * vw + (1 - beta2) * gw**2,
                        beta2 * vb + (1 - beta2) * gb**2,
                    )
                    first[layer], second[layer] = (mw, mb), (vw, vb)
                    correction1, correction2 = 1 - beta1**step, 1 - beta2**step
                    w = w - self.learning_rate * (mw / correction1) / (
                        np.sqrt(vw / correction2) + epsilon
                    )
                    b = b - self.learning_rate * (mb / correction1) / (
                        np.sqrt(vb / correction2) + epsilon
                    )
                    updated.append((w, b))
                parameters = updated
            epoch_loss /= rows.shape[0]
            losses.append(epoch_loss)
            if epoch_loss < best - self.tol:
                best, stale = epoch_loss, 0
            else:
                stale += 1
                if stale >= self.n_iter_no_change:
                    break

        self.parameters_ = parameters
        self.loss_curve_ = np.asarray(losses)
        self.n_epochs_ = len(losses)
        self.classes_ = classes
        self.n_features_in_ = rows.shape[1]
        return self

    def predict_proba(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return class probabilities from the softmax output layer.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m, K)
            :math:`P = \\operatorname{softmax}(Z_L)`; columns follow
            ``classes_`` and each row sums to one.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_fitted(self, "parameters_")
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        return forward(self.parameters_, rows)[1][-1]

    def decision_function(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return output-layer scores (log-odds for two classes).

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m,) or (m, K)
            With two classes, :math:`Z_{L,1} - Z_{L,0} =
            \\log(P_1 / P_0)`, the log-odds of ``classes_[1]`` (scikit-learn's
            binary convention). Otherwise the pre-softmax scores :math:`Z_L`,
            columns following ``classes_``.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        check_fitted(self, "parameters_")
        rows = check_features(features)
        check_feature_count(rows, self.n_features_in_)
        scores = forward(self.parameters_, rows)[0][-1]
        return scores[:, 1] - scores[:, 0] if scores.shape[1] == 2 else scores

    def predict(self, features: ArrayLike) -> NDArray[np.generic]:
        """Return the most probable class for each row.

        Parameters
        ----------
        features : array-like of shape (m, n_features)
            Finite query rows.

        Returns
        -------
        ndarray of shape (m,)
            Label with the largest probability; ties go to the smallest label.

        Raises
        ------
        NotFittedError
            If ``fit`` has not been called (also a ``RuntimeError``).
        ValueError
            If the features are invalid or have the wrong number of columns.
        """

        probabilities = self.predict_proba(features)  # checks the model is fitted
        return self.classes_[np.argmax(probabilities, axis=1)]
