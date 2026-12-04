"""Student-owned algorithm implementations.

Add course algorithms here, then expose them through
``dsm_project.algorithms.registry.STUDENT_ALGORITHMS``.
"""

from dsm_project.algorithms.student.ensembles import (
    GradientBoostingBinaryClassifier,
    RandomForest,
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
    "RegressionTree",
    "SoftmaxRegression",
]
