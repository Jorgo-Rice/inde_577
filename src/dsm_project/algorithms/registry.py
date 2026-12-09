"""Explicit registry for student-owned algorithm implementations."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from dsm_project.algorithms.linear import BatchLinearRegressor
from dsm_project.algorithms.student import (
    DBSCAN,
    PCA,
    ClassificationTree,
    GradientBoostingBinaryClassifier,
    KMeans,
    KNearestNeighborsClassifier,
    LinearRegression,
    LinearSVM,
    NeuralNetworkClassifier,
    RandomForest,
    RandomForestRegressor,
    RegressionTree,
    SoftmaxRegression,
)

EstimatorFactory = Callable[..., Any]

# The transparent linear regressor is the completed exemplar. Students add
# reviewed implementations here; trusted-library references do not belong in
# this mapping.
STUDENT_ALGORITHMS: dict[str, EstimatorFactory] = {
    "batch_linear_regression": BatchLinearRegressor,
    "dbscan": DBSCAN,
    "decision_tree": ClassificationTree,
    "gradient_boosting": GradientBoostingBinaryClassifier,
    "k_means": KMeans,
    "k_nearest_neighbors": KNearestNeighborsClassifier,
    "linear_regression": LinearRegression,
    "linear_svm": LinearSVM,
    # Softmax regression with two classes is binary logistic regression; the
    # alias makes the course name discoverable.
    "logistic_regression": SoftmaxRegression,
    "neural_network": NeuralNetworkClassifier,
    "pca": PCA,
    "random_forest": RandomForest,
    "random_forest_regressor": RandomForestRegressor,
    "regression_tree": RegressionTree,
    "softmax_regression": SoftmaxRegression,
}


def registered_student_algorithms() -> tuple[str, ...]:
    """Return stable public names for student-owned implementations."""

    return tuple(sorted(STUDENT_ALGORITHMS))


def create_student_algorithm(name: str, **parameters: Any) -> Any:
    """Construct a registered student estimator.

    Parameters
    ----------
    name
        Stable registry name recorded in configuration and model metadata.
    **parameters
        Explicit constructor parameters for the selected estimator.

    Raises
    ------
    ValueError
        If ``name`` has not been registered as student-owned code.
    """

    try:
        factory = STUDENT_ALGORITHMS[name]
    except KeyError as error:
        choices = ", ".join(registered_student_algorithms())
        message = f"Unknown student algorithm {name!r}; choose from: {choices}"
        raise ValueError(message) from error
    return factory(**parameters)
