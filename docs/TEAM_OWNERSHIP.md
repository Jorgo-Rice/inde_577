# Team ownership and integration

## Participants

Solo project: Jorgo Qirjaj (@Jorgo-Rice).

## Shared core

Not applicable while the project is solo. Course-template infrastructure
(configuration, data adapters, experiment runners, artifact, API, CI) is
inherited from the template and credited to the course.

## Areas I built

| Slice | Owned interfaces | Tests | Notebook |
| --- | --- | --- | --- |
| Classification algorithms | `SoftmaxRegression`, `KNearestNeighborsClassifier`, `cross_entropy_objective`, `pairwise_distances` | `tests/test_student_algorithms.py` | `notebooks/01-wine-cultivar-softmax-vs-knn.ipynb` |
| Evaluation boundary | `split_supervised_task`, `bootstrap_metric_interval`, `choose_threshold`, `ThresholdedClassifier` | `tests/test_evaluation_and_split.py`, `tests/test_thresholds.py` | notebooks 01, 02 |
| Churn scoring API and prediction log | `create_churn_app`, `ChurnScorer`, `load_churn_scorer`, `features_from_usage`, `PredictionLog`, `dsm-project serve-churn` | `tests/test_churn_service.py`, `scripts/smoke_test.py` | — |
| Model selection and promotion | `churn_model.py`, `OutreachEconomics`, `calibration_table`, `brier_score`, `scripts/train_churn_model.py` | `tests/test_decisions.py`, `tests/test_churn_model.py` | notebook 08 |
| SVM and neural network | `LinearSVM`, `hinge_objective`, `NeuralNetworkClassifier`, `loss_and_gradients` | `tests/test_svm_neural_network.py` | notebook 07 |
| Unsupervised segmentation | `KMeans`, `PCA`, `UserSegmenter` | `tests/test_unsupervised.py`, `tests/test_segments.py` | notebook 06 |
| Density-based clustering | `DBSCAN`, `k_distances`, `radius_neighborhoods` | `tests/test_dbscan.py` | notebook 10 |
| Engineered features and charts | `WazeFeatureBuilder`, `engineer_features`, seaborn helpers in `visualization.py` | `tests/test_features.py`, `tests/test_visualization.py` | notebook 05 (and charts in 02–04) |
| Ensembles | `RandomForest`, `RandomForestRegressor`, `GradientBoostingBinaryClassifier`, `RegressionTree`, `best_regression_split` | `tests/test_ensembles.py`, `tests/test_hardening_trees_ensembles.py` | notebooks 04, 09 |
| Input validation | `_checks.py` (shared checks, `NotFittedError`) | `tests/test_hardening_*.py` | — |
| Decision tree | `ClassificationTree`, `best_split`, `gini_impurity`, `entropy_impurity` | `tests/test_trees.py` | notebook 03 |
| Regression case study | `LinearRegression`, `ridge_objective`, `RegressionTree` (on regression), `CaliforniaHousingAdapter`, `engineer_housing_features`, `haversine_km` | `tests/test_linear_regression.py`, `tests/test_california_data.py`, regression-tree tests in `tests/test_ensembles.py` | notebook 09 |
| Waze data boundary | `WazeChurnAdapter`, `validate_waze_frame`, `prepare_waze_observations` | `tests/test_waze_data.py` | notebook 02 |
| Waze Retention Console | `app/` (six Streamlit pages), `console/` (`plan_outreach`, `explain_user`, `build_segment_map`, `load_model_evidence`, `ChurnApi`, `evaluate_alerts`), `scripts/run_console.py`, `scripts/build_model_evidence.py` | `tests/test_console.py` (every page rendered with `AppTest`) | notebooks 02–08, 10 |

## Integration and conflict history

- The template baselines (`MeanRegressor`, `MajorityClassifier`) could not be
  cloned by scikit-learn cross-validation. They now inherit the standard
  scikit-learn estimator bases so baselines go through the same selection
  procedure as every candidate.
- The holdout split was moved out of `evaluate_supervised_estimator` into
  `split_supervised_task` so that cross-validation and final evaluation provably
  use the same development/test boundary.

- Differential testing showed that binary softmax regression matches
  scikit-learn's logistic regression at `C = 2/(n*lambda)`, not
  `1/(n*lambda)`, because softmax splits one weight vector across two
  classes. The derivation is recorded in `logistic.py` and notebook 02.

- Differential testing of the decision tree found two legitimate
  differences from scikit-learn (random tie-breaking between equally good
  features, and float residue that makes scikit-learn split already-pure
  weighted nodes) and one real defect in our softmax model:
  `decision_function` returned two columns for binary problems, which broke
  scikit-learn's ranking scorers. Fixed to scikit-learn's one-score
  convention.

## Maintenance responsibility

Jorgo Qirjaj maintains all components through final review.
