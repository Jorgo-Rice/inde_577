"""Least-squares linear regression with an optional ridge penalty.

Model and objective
-------------------
For features :math:`X \\in \\mathbb{R}^{n \\times p}` and targets
:math:`y \\in \\mathbb{R}^n`, the model predicts :math:`\\hat y = X w + b`.
The fitted parameters minimize

.. math::

    J(w, b) = \\lVert y - X w - b \\mathbf{1} \\rVert_2^2
              + \\alpha \\lVert w \\rVert_2^2,

ordinary least squares when :math:`\\alpha = 0` and ridge regression when
:math:`\\alpha > 0`. The intercept :math:`b` is not penalized, and the scaling
matches scikit-learn's ``Ridge`` so ``alpha`` means the same thing in both.

Exact solver
------------
Centering removes the intercept: with :math:`\\tilde X = X - \\bar x` and
:math:`\\tilde y = y - \\bar y`, setting the gradient to zero gives the normal
equations :math:`(\\tilde X^\\top \\tilde X + \\alpha I) w = \\tilde X^\\top
\\tilde y` and :math:`b = \\bar y - \\bar x^\\top w`. Rather than forming
:math:`\\tilde X^\\top \\tilde X` (which squares the condition number), the
solver uses the thin SVD :math:`\\tilde X = U S V^\\top`:

.. math::

    w = V \\, \\mathrm{diag}\\!\\left(\\frac{s_j}{s_j^2 + \\alpha}\\right)
        U^\\top \\tilde y .

With :math:`\\alpha = 0` and collinear features the system has many solutions;
singular values below a relative tolerance are dropped, which returns the
minimum-norm solution (the same one as ``numpy.linalg.lstsq``).

Gradient-descent solver
-----------------------
Batch gradient descent on :math:`J / (2n)` (same minimizer, step size
independent of :math:`n`), with gradients
:math:`\\nabla_w = -(X^\\top r - \\alpha w)/n` and :math:`\\nabla_b = -\\bar r`
for residuals :math:`r = y - Xw - b`. It is included to show the optimization
view of the same problem; its speed depends on the conditioning of
:math:`X`, which is why features should be standardized first.
"""

from __future__ import annotations

import warnings
from typing import Self

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.exceptions import ConvergenceWarning

from dsm_project.algorithms.student._checks import (
    check_choice,
    check_features,
    check_fitted,
    check_int,
    check_real,
    check_regression_targets,
)

SOLVERS = ("exact", "gradient_descent")


class LinearRegression(RegressorMixin, BaseEstimator):
    """Ordinary least squares or ridge regression, solved exactly or iteratively.

    Parameters
    ----------
    alpha : float, default=0.0
        Finite ridge penalty :math:`\\alpha \\ge 0` on the coefficients (not
        the intercept). ``0`` gives ordinary least squares.
    solver : {"exact", "gradient_descent"}, default="exact"
        ``"exact"`` (SVD of the centered features) or ``"gradient_descent"``.
    learning_rate : float, default=0.1
        Finite positive step size for gradient descent. Ignored by the exact
        solver.
    max_iter : int, default=10_000
        Positive maximum number of gradient-descent iterations. Ignored by the
        exact solver.
    tol : float, default=1e-8
        Finite nonnegative threshold: gradient descent stops once the
        Euclidean norm of the gradient of :math:`J / (2n)` is at most ``tol``.
        Ignored by the exact solver.

    Attributes
    ----------
    coef_ : ndarray of shape (n_features,)
        Fitted coefficients :math:`w`.
    intercept_ : float
        Fitted intercept :math:`b`.
    n_features_in_ : int
        Number of features (columns of :math:`X`) seen during ``fit``.
    rank_ : int
        Numerical rank of the centered features (exact solver only).
    singular_values_ : ndarray of shape (min(n_samples, n_features),)
        Singular values of the centered features (exact solver only).
    objective_ : float
        The objective :math:`J(w, b)` at the fitted parameters.
    loss_history_ : ndarray of shape (n_iter_,)
        :math:`J / (2n)` evaluated before each gradient-descent update
        (gradient-descent solver only).
    n_iter_ : int
        Gradient-descent iterations run (gradient-descent solver only).
    converged_ : bool
        Whether gradient descent reached ``tol`` (always ``True`` for exact).

    Raises
    ------
    ValueError
        From the constructor and from ``fit`` if a hyperparameter is invalid
        (for example negative, NaN, infinite, a bool, or a non-integer
        ``max_iter``).

    Notes
    -----
    Hyperparameters are validated when the model is constructed and again at
    the start of every ``fit``, so values changed later with ``set_params``
    are checked too. Fitting is deterministic: neither solver uses random
    numbers, so repeated fits on the same data give identical parameters.

    Examples
    --------
    >>> import numpy as np
    >>> X = np.array([[0.0], [1.0], [2.0], [3.0]])
    >>> model = LinearRegression().fit(X, 2 * X[:, 0] + 1)
    >>> round(float(model.coef_[0]), 6), round(model.intercept_, 6)
    (2.0, 1.0)
    """

    def __init__(
        self,
        *,
        alpha: float = 0.0,
        solver: str = "exact",
        learning_rate: float = 0.1,
        max_iter: int = 10_000,
        tol: float = 1e-8,
    ) -> None:
        self.alpha = alpha
        self.solver = solver
        self.learning_rate = learning_rate
        self.max_iter = max_iter
        self.tol = tol
        self._validate_params()

    def _validate_params(self) -> None:
        """Check every hyperparameter; raise ``ValueError`` on the first bad one."""

        check_real(
            "alpha",
            self.alpha,
            minimum=0.0,
            message="alpha must be a finite nonnegative number",
        )
        check_choice("solver", self.solver, SOLVERS)
        check_real(
            "learning_rate",
            self.learning_rate,
            minimum=0.0,
            exclusive_minimum=True,
            message="learning_rate must be a finite positive number",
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
            message="tol must be a finite nonnegative number",
        )

    def fit(self, features: ArrayLike, targets: ArrayLike) -> Self:
        """Estimate the coefficients and intercept.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features)
            Training features; finite values.
        targets : array-like of shape (n_samples,)
            Training targets; finite values.

        Returns
        -------
        self : LinearRegression
            The fitted estimator.

        Raises
        ------
        ValueError
            If a hyperparameter is invalid, or the inputs are empty,
            misaligned, or not finite.
        FloatingPointError
            If gradient descent diverges (the step size is too large for the
            scale of the features).

        Warns
        -----
        ConvergenceWarning
            If gradient descent stops at ``max_iter`` before reaching ``tol``.
        """

        self._validate_params()
        array = check_features(features)
        values = check_regression_targets(targets, array.shape[0])

        self.n_features_in_ = array.shape[1]
        if self.solver == "exact":
            self._fit_exact(array, values)
        else:
            self._fit_gradient_descent(array, values)
        self.objective_ = ridge_objective(
            array, values, self.coef_, self.intercept_, self.alpha
        )
        return self

    def _fit_exact(
        self, array: NDArray[np.float64], values: NDArray[np.float64]
    ) -> None:
        """Solve the centered ridge problem exactly through the SVD."""
        x_mean, y_mean = array.mean(axis=0), values.mean()
        centered = array - x_mean
        u, s, vt = np.linalg.svd(centered, full_matrices=False)
        cutoff = max(centered.shape) * np.finfo(float).eps * (s[0] if s.size else 0)
        kept = s > cutoff
        shrink = np.zeros_like(s)
        shrink[kept] = s[kept] / (s[kept] ** 2 + self.alpha)
        self.coef_ = vt.T @ (shrink * (u.T @ (values - y_mean)))
        self.intercept_ = float(y_mean - x_mean @ self.coef_)
        self.rank_ = int(kept.sum())
        self.singular_values_ = s
        self.converged_ = True

    def _fit_gradient_descent(
        self, array: NDArray[np.float64], values: NDArray[np.float64]
    ) -> None:
        """Minimize the ridge loss by full-batch gradient descent."""
        rows = array.shape[0]
        weights = np.zeros(array.shape[1])
        bias = float(values.mean())  # start at the best constant model
        history: list[float] = []
        converged = False
        iterations = 0
        for _ in range(self.max_iter):
            iterations += 1
            residual = values - array @ weights - bias
            loss = ridge_objective(array, values, weights, bias, self.alpha) / (
                2 * rows
            )
            if not np.isfinite(loss):
                raise FloatingPointError(
                    "gradient descent diverged; lower learning_rate or "
                    "standardize the features"
                )
            history.append(loss)
            grad_w = -(array.T @ residual - self.alpha * weights) / rows
            grad_b = -float(residual.mean())
            if np.sqrt(grad_w @ grad_w + grad_b**2) <= self.tol:
                converged = True
                break
            weights = weights - self.learning_rate * grad_w
            bias = bias - self.learning_rate * grad_b
        if not converged:
            warnings.warn(
                f"gradient descent did not reach tol={self.tol} in "
                f"{self.max_iter} iterations",
                ConvergenceWarning,
                stacklevel=3,
            )
        self.coef_ = weights
        self.intercept_ = bias
        self.loss_history_ = np.asarray(history)
        self.n_iter_ = iterations
        self.converged_ = converged

    def predict(self, features: ArrayLike) -> NDArray[np.float64]:
        """Return the fitted values :math:`\\hat y = X w + b`.

        Parameters
        ----------
        features : array-like of shape (n_samples, n_features_in_)
            Rows to predict; finite values.

        Returns
        -------
        ndarray of shape (n_samples,)
            Predicted target for each row.

        Raises
        ------
        NotFittedError
            If the model has not been fitted (also a ``RuntimeError`` and
            scikit-learn's ``NotFittedError``).
        ValueError
            If the features are not finite or have the wrong number of columns.
        """

        check_fitted(self, "coef_", "predict")
        array = check_features(features)
        if array.shape[1] != self.n_features_in_:
            raise ValueError(
                "features have the wrong shape for this fitted model: "
                f"expected {self.n_features_in_} features, got {array.shape[1]}"
            )
        return array @ self.coef_ + self.intercept_


def ridge_objective(
    features: ArrayLike,
    targets: ArrayLike,
    coef: ArrayLike,
    intercept: float,
    alpha: float,
) -> float:
    """Evaluate :math:`\\lVert y - Xw - b\\rVert^2 + \\alpha \\lVert w \\rVert^2`.

    This is the unscaled objective :math:`J(w, b)` from the module docstring
    (no :math:`1/n` or :math:`1/2` factor). No validation is performed.

    Parameters
    ----------
    features : array-like of shape (n, p)
        Design matrix :math:`X`.
    targets : array-like of shape (n,)
        Targets :math:`y`.
    coef : array-like of shape (p,)
        Coefficients :math:`w`.
    intercept : float
        Intercept :math:`b` (not penalized).
    alpha : float
        Ridge penalty :math:`\\alpha`.

    Returns
    -------
    float
        The objective value :math:`J(w, b)`.
    """

    array = np.asarray(features, dtype=float)
    weights = np.asarray(coef, dtype=float)
    residual = np.asarray(targets, dtype=float) - array @ weights - intercept
    return float(residual @ residual + alpha * (weights @ weights))
