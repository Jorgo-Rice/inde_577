"""Shared input and hyperparameter checks for the student estimators.

Every estimator validates its hyperparameters twice: when it is constructed
(so a mistake surfaces immediately) and again at the start of ``fit`` (so
values changed later with ``set_params``, as grid search does, are checked
too). Data checks run on every ``fit`` and prediction call.
"""

from __future__ import annotations

from collections.abc import Collection
from numbers import Integral, Real
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.exceptions import NotFittedError as SklearnNotFittedError


class NotFittedError(RuntimeError, SklearnNotFittedError):
    """Raised when a model is used before ``fit``.

    It is a ``RuntimeError`` (the project's convention) and also
    scikit-learn's ``NotFittedError``, so scikit-learn utilities such as
    ``check_is_fitted`` recognize it.
    """


def check_fitted(estimator: Any, attribute: str, action: str = "prediction") -> None:
    """Raise :class:`NotFittedError` unless ``estimator`` has ``attribute``.

    Parameters
    ----------
    estimator
        The model being used.
    attribute
        A fitted attribute (ending in ``_``) that ``fit`` always sets.
    action
        What the caller is about to do, for the message.

    Raises
    ------
    NotFittedError
        If ``fit`` has not been called.
    """

    if not hasattr(estimator, attribute):
        raise NotFittedError(f"fit must be called before {action}")


def check_features(features: ArrayLike) -> NDArray[np.float64]:
    """Return ``features`` as a nonempty, finite, two-dimensional float array.

    Parameters
    ----------
    features
        Array-like of shape ``(n_samples, n_features)``.

    Returns
    -------
    ndarray of shape (n_samples, n_features)

    Raises
    ------
    ValueError
        If the input is not two-dimensional, is empty, or contains NaN or
        infinite values.
    """

    array = np.asarray(features, dtype=float)
    if array.ndim != 2 or array.shape[0] == 0 or array.shape[1] == 0:
        raise ValueError("features must be a nonempty two-dimensional array")
    if not np.isfinite(array).all():
        raise ValueError("features must contain only finite values")
    return array


def check_feature_count(array: NDArray[np.float64], expected: int) -> None:
    """Raise ``ValueError`` if ``array`` does not have ``expected`` columns."""

    if array.shape[1] != expected:
        raise ValueError(
            "features have the wrong shape for this fitted model: "
            f"expected {expected} columns, got {array.shape[1]}"
        )


def check_int(
    name: str,
    value: object,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
    message: str | None = None,
) -> int:
    """Validate an integer hyperparameter (NumPy integers accepted, bools not).

    Parameters
    ----------
    name
        Hyperparameter name, for the message.
    value
        The value to check.
    minimum, maximum
        Inclusive bounds; ``None`` means unbounded.
    message
        Custom error message; a default naming ``name`` and the bounds is used
        otherwise.

    Returns
    -------
    int
        ``value`` as a Python ``int``.

    Raises
    ------
    ValueError
        If ``value`` is not an integer or lies outside the bounds.
    """

    valid = isinstance(value, Integral) and not isinstance(value, bool)
    if valid and minimum is not None and value < minimum:
        valid = False
    if valid and maximum is not None and value > maximum:
        valid = False
    if not valid:
        if message is None:
            bounds = []
            if minimum is not None:
                bounds.append(f">= {minimum}")
            if maximum is not None:
                bounds.append(f"<= {maximum}")
            suffix = f" {' and '.join(bounds)}" if bounds else ""
            message = f"{name} must be an integer{suffix}"
        raise ValueError(message)
    return int(value)  # type: ignore[arg-type]


def check_real(
    name: str,
    value: object,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_minimum: bool = False,
    exclusive_maximum: bool = False,
    message: str | None = None,
) -> float:
    """Validate a finite real hyperparameter (bools and NaN rejected).

    Parameters
    ----------
    name
        Hyperparameter name, for the message.
    value
        The value to check.
    minimum, maximum
        Bounds; ``None`` means unbounded.
    exclusive_minimum, exclusive_maximum
        Whether each bound itself is excluded.
    message
        Custom error message.

    Returns
    -------
    float
        ``value`` as a Python ``float``.

    Raises
    ------
    ValueError
        If ``value`` is not a finite real number or lies outside the bounds.
    """

    valid = (
        isinstance(value, Real)
        and not isinstance(value, bool)
        and bool(np.isfinite(float(value)))  # type: ignore[arg-type]
    )
    if valid and minimum is not None:
        valid = value > minimum if exclusive_minimum else value >= minimum  # type: ignore[operator]
    if valid and maximum is not None:
        valid = value < maximum if exclusive_maximum else value <= maximum  # type: ignore[operator]
    if not valid:
        if message is None:
            bounds = []
            if minimum is not None:
                bounds.append(f"{'>' if exclusive_minimum else '>='} {minimum}")
            if maximum is not None:
                bounds.append(f"{'<' if exclusive_maximum else '<='} {maximum}")
            suffix = f" {' and '.join(bounds)}" if bounds else ""
            message = f"{name} must be a finite number{suffix}"
        raise ValueError(message)
    return float(value)  # type: ignore[arg-type]


def check_choice(name: str, value: object, choices: Collection[object]) -> None:
    """Raise ``ValueError`` unless ``value`` is one of ``choices``."""

    if isinstance(value, bool) or value not in choices:
        raise ValueError(f"{name} must be one of {tuple(choices)}")


def check_bool(name: str, value: object) -> bool:
    """Raise ``ValueError`` unless ``value`` is ``True`` or ``False``."""

    if not isinstance(value, bool | np.bool_):
        raise ValueError(f"{name} must be True or False")
    return bool(value)


def check_classification_targets(
    targets: ArrayLike, n_samples: int
) -> tuple[NDArray[Any], NDArray[np.intp]]:
    """Validate class labels and encode them as ``0 .. K-1``.

    Parameters
    ----------
    targets
        One label per training row.
    n_samples
        Number of training rows.

    Returns
    -------
    classes : ndarray of shape (K,)
        Sorted distinct labels.
    encoded : ndarray of shape (n_samples,)
        Index of each row's label in ``classes``.

    Raises
    ------
    ValueError
        If the shape is wrong, a label is missing (``None`` or NaN), or fewer
        than two classes are present.
    """

    labels = np.asarray(targets)
    if labels.shape != (n_samples,):
        raise ValueError("targets must contain one label per observation")
    if labels.dtype.kind in "fc" and not np.isfinite(labels).all():
        raise ValueError("targets must not contain missing or infinite labels")
    if labels.dtype.kind == "O" and any(
        label is None or (isinstance(label, float) and np.isnan(label))
        for label in labels
    ):
        raise ValueError("targets must not contain missing labels")
    classes, encoded = np.unique(labels, return_inverse=True)
    if classes.size < 2:
        raise ValueError("targets must contain at least two classes")
    return classes, encoded


def check_regression_targets(targets: ArrayLike, n_samples: int) -> NDArray[np.float64]:
    """Return ``targets`` as a finite float vector with one value per row.

    Raises
    ------
    ValueError
        If the shape is wrong or a value is missing or infinite.
    """

    values = np.asarray(targets, dtype=float)
    if values.shape != (n_samples,):
        raise ValueError("targets must contain one value per observation")
    if not np.isfinite(values).all():
        raise ValueError("targets must contain only finite values")
    return values


def check_sample_weight(
    sample_weight: ArrayLike | None, n_samples: int
) -> NDArray[np.float64]:
    """Return validated sample weights (all ones when ``None``).

    Raises
    ------
    ValueError
        If the shape is wrong, a weight is negative or not finite, or every
        weight is zero.
    """

    if sample_weight is None:
        return np.ones(n_samples)
    weights = np.asarray(sample_weight, dtype=float)
    if weights.shape != (n_samples,):
        raise ValueError("sample_weight must contain one weight per observation")
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("sample_weight must be finite and nonnegative")
    if weights.sum() <= 0:
        raise ValueError("sample_weight must have a positive total")
    return weights
