# My algorithm implementations

Every course algorithm the project uses is implemented here from first
principles in NumPy. Each estimator follows the scikit-learn interface (`fit`,
`predict`, `get_params` / `set_params`), so it works inside pipelines, cross
validation and grid search, but it does all of its own fitting math.
From scikit-learn they import only base classes and mixins (`BaseEstimator`,
`ClassifierMixin`, ...), two exception and warning types (`NotFittedError`,
`ConvergenceWarning`), and the metric `r2_score` for the regression forest's
out-of-bag score. scikit-learn's own models appear only in tests and notebooks,
as references.

| Module | Estimators and public functions | Course topic | Tests | Notebooks |
| --- | --- | --- | --- | --- |
| `linear_regression.py` | `LinearRegression` (least squares and ridge; exact SVD solver or gradient descent), `ridge_objective` | Linear regression | `test_linear_regression.py` | 09 |
| `logistic.py` | `SoftmaxRegression` (binary and multinomial logistic regression; L2 penalty, class weights), `cross_entropy_objective` | Logistic regression | `test_student_algorithms.py` | 01, 02, 05, 08 |
| `neighbors.py` | `KNearestNeighborsClassifier` (uniform or distance votes, blocked search), `pairwise_distances` | k-nearest neighbors | `test_student_algorithms.py` | 01, 02 |
| `trees.py` | `ClassificationTree`, `RegressionTree` (CART; Gini, entropy or squared error; rule export), `best_split`, `best_regression_split`, `gini_impurity`, `entropy_impurity` | Decision trees | `test_trees.py`, `test_ensembles.py` | 03, 04, 09 |
| `ensembles.py` | `RandomForest`, `RandomForestRegressor` (bagging, feature sampling, out-of-bag estimates), `GradientBoostingBinaryClassifier` (log-loss boosting with Newton leaf steps) | Random forests, boosting | `test_ensembles.py` | 04, 08, 09 |
| `svm.py` | `LinearSVM` (hinge loss, subgradient descent, class weights), `hinge_objective` | Support vector machines | `test_svm_neural_network.py` | 07 |
| `neural_network.py` | `NeuralNetworkClassifier` (multilayer perceptron, backpropagation, Adam, weight decay), `loss_and_gradients` | Neural networks | `test_svm_neural_network.py` | 07, 08 |
| `unsupervised.py` | `KMeans` (k-means++), `PCA` (SVD), `DBSCAN`, `squared_distances`, `kmeans_plus_plus`, `radius_neighborhoods`, `k_distances` | Clustering, dimensionality reduction | `test_unsupervised.py`, `test_dbscan.py` | 06, 10 |
| `_checks.py` | Shared validation of hyperparameters, features, labels and sample weights; `NotFittedError` | — | all `test_hardening_*.py` | — |

## What every estimator guarantees

- **Mathematics in the docstring.** Each module docstring states the objective
  or rule being implemented, and the code follows it. Notebooks derive the same
  formulas in more detail.
- **Explicit fitted state.** Everything learned in `fit` is stored in
  attributes ending in `_` (`coef_`, `tree_`, `estimators_`, `labels_`, ...)
  and documented in the class docstring's Attributes section.
- **Validated inputs.** Hyperparameters are checked when the estimator is
  created and again at the start of `fit`, so values changed later with
  `set_params` (as grid search does) are checked too. Features must be finite
  and two-dimensional, labels may not be missing, classifiers need at least
  two classes, and prediction with the wrong number of features is refused.
  Using a model before `fit` raises an error that is both a `RuntimeError` and
  scikit-learn's `NotFittedError`.
- **Reproducibility.** Every random choice (initial weights, bootstrap
  samples, feature sampling, k-means++ seeding, mini-batches) draws from a
  generator built from `random_state`, so a fixed seed gives identical results.
- **Tests.** Each estimator is tested on hand-computed cases, failure modes,
  invalid inputs, and against the matching scikit-learn estimator (identical
  results where the algorithms are the same, comparable accuracy where the
  randomness differs). Gradients are checked against finite differences.

## Using them

Build any estimator by name through the registry, or import it directly:

```python
from dsm_project.algorithms import RandomForestRegressor, create_student_algorithm

model = create_student_algorithm("logistic_regression", l2_penalty=0.1)
forest = RandomForestRegressor(n_estimators=100, max_features=1 / 3, random_state=438)
```

`registered_student_algorithms()` lists every name. `logistic_regression` and
`softmax_regression` build the same model: softmax regression with two classes
is exactly binary logistic regression.
