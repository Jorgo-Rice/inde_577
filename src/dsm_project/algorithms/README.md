# `dsm_project.algorithms`

Every model the project fits comes from this subpackage.

| Path | What it holds | Who wrote it |
| --- | --- | --- |
| [`student/`](student/README.md) | My from-scratch implementations of every course algorithm: linear and logistic regression, k-NN, CART trees, random forests (classification and regression), gradient boosting, linear SVM, neural network, k-means, PCA and DBSCAN | Me |
| `registry.py` | `STUDENT_ALGORITHMS`, the name → class registry, plus `create_student_algorithm(name, **params)` and `registered_student_algorithms()` | Me (registry pattern from the course template) |
| `baselines.py` | `MajorityClassifier` and `MeanRegressor`, the baselines every model must beat | Course template |
| `linear.py` | `BatchLinearRegressor`, the template's worked example of a student estimator (registered as `batch_linear_regression`) | Course template |

The registered names are `linear_regression`, `batch_linear_regression`,
`logistic_regression` (same model as `softmax_regression`),
`k_nearest_neighbors`, `decision_tree`, `regression_tree`, `random_forest`,
`random_forest_regressor`, `gradient_boosting`, `linear_svm`,
`neural_network`, `k_means`, `pca` and `dbscan`.

## Student code versus trusted references

scikit-learn's estimators appear in `dsm_project.experiments` and in the tests
and notebooks only as **trusted references**: to check that my
implementations give the same answer (or comparable accuracy where randomness
differs) and to put my results in context. They are never presented as my
implementations. [`docs/COURSE_PACKAGE_PROVENANCE.md`](../../../docs/COURSE_PACKAGE_PROVENANCE.md)
records which components came from the course template and which I built.

## Quick example

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm

model = make_pipeline(
    StandardScaler(),
    create_student_algorithm(
        "logistic_regression", l2_penalty=0.1, class_weight="balanced"
    ),
)
model.fit(X_train, y_train)
churn_probability = model.predict_proba(X_test)[:, 1]
```
