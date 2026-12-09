"""My from-scratch implementations of the course algorithms.

Every estimator follows the scikit-learn estimator interface (``fit``,
``predict``, ``get_params``/``set_params``) but does its own fitting math in
NumPy; scikit-learn supplies only base classes and mixins. Each one is also
registered by name in ``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.ensembles import (
    GradientBoostingBinaryClassifier,
    RandomForest,
    RandomForestRegressor,
)
from dsm_project.algorithms.student.linear_regression import LinearRegression
from dsm_project.algorithms.student.logistic import SoftmaxRegression
from dsm_project.algorithms.student.neighbors import KNearestNeighborsClassifier
from dsm_project.algorithms.student.neural_network import NeuralNetworkClassifier
from dsm_project.algorithms.student.svm import LinearSVM
from dsm_project.algorithms.student.trees import ClassificationTree, RegressionTree
from dsm_project.algorithms.student.unsupervised import DBSCAN, PCA, KMeans

__all__ = [
    "DBSCAN",
    "ClassificationTree",
    "GradientBoostingBinaryClassifier",
    "KMeans",
    "KNearestNeighborsClassifier",
    "LinearRegression",
    "LinearSVM",
    "NeuralNetworkClassifier",
    "PCA",
    "RandomForest",
    "RandomForestRegressor",
    "RegressionTree",
    "SoftmaxRegression",
]
