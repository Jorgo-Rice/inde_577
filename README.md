# INDE 577 Final Project - Data Science & Machine Learning

Final project for Rice University **INDE 577 / CMOR 438: Data Science & Machine
Learning** (Fall 2026, Dr. Randy R. Davila), built on the course
[project template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template).

**Author:** Jorgo Qirjaj

**Waze churn risk.** Which Waze users are about to churn, and how many of
them can a retention campaign of a given size reach? This project builds on
my earlier exploratory analysis and modeling of the Waze churn data and
develops it under this course's standards:
algorithms implemented from scratch as a tested Python package
(`src/dsm_project`), self-contained case-study notebooks (`notebooks/`), a
sealed test set, baselines, and uncertainty, served through a small
reproducible system (versioned artifact, API, logs, CI).

## Status - milestones 1 to 5 done, churn API live, regression and DBSCAN case studies added

| Area | State |
| --- | --- |
| Product and data contract | [`docs/PRODUCT_CONTRACT.md`](docs/PRODUCT_CONTRACT.md), [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md), [ADR 0002](docs/decisions/0002-waze-churn-dataset.md) |
| Data boundary | `WazeChurnAdapter`: checksum-pinned CSV, schema and range validation, 700 unlabeled users dropped; `CaliforniaHousingAdapter` for the regression case study; constructed CI fixtures for both ([`data/README.md`](data/README.md)) |
| Student algorithms | `LinearRegression` (least squares and ridge, exact SVD solver or gradient descent), `SoftmaxRegression` (gradient descent, L2, class weighting), `KNearestNeighborsClassifier` (blocked search for large data), `ClassificationTree` and `RegressionTree` (CART with rule export), `RandomForest` (bagging, feature sampling, out-of-bag estimates), `GradientBoostingBinaryClassifier` (log-loss boosting with Newton leaf steps), `LinearSVM` (hinge loss, subgradient descent), `NeuralNetworkClassifier` (backpropagation, Adam), and `KMeans` / `DBSCAN` / `PCA` (unsupervised) |
| Evaluation | Shared holdout split, bootstrap intervals, F-beta threshold selection, `ThresholdedClassifier` |
| Features and charts | `WazeFeatureBuilder` (13 engineered behavior features from my earlier analysis) and shared seaborn helpers in `dsm_project.visualization` (one theme, churn rates with 95% intervals) |
| Tests | Analytic cases, gradient checks, failure modes, differential tests against scikit-learn, data-boundary tests |
| Case studies | [02 — Waze churn: softmax vs k-NN](notebooks/02-waze-churn-softmax-vs-knn.ipynb); [03 — decision tree](notebooks/03-waze-churn-decision-tree.ipynb); [04 — ensembles](notebooks/04-waze-churn-ensembles.ipynb); [05 — engineered features](notebooks/05-waze-engineered-features.ipynb); [06 — user segments](notebooks/06-waze-user-segments.ipynb); [07 — SVM and neural network](notebooks/07-waze-churn-svm-neural-network.ipynb); [08 — model selection](notebooks/08-waze-churn-model-selection.ipynb); [09 — California housing: linear regression vs regression trees](notebooks/09-california-housing-linear-regression-and-trees.ipynb) (regression algorithms, second dataset); [10 — unusual users with DBSCAN](notebooks/10-waze-unusual-users-dbscan.ipynb); [01 — wine](notebooks/01-wine-cultivar-softmax-vs-knn.ipynb) (algorithm verification on clean data) |
| Churn API | `dsm-project serve-churn`: scores users with the promoted model (churn probability, outreach flag, behavior segment, out-of-range inputs) and writes every score to a SQLite prediction log with monitoring endpoints |
| Model and operations | [Model card](docs/MODEL_CARD.md) (intended use, selection, test results by segment, monitoring), [operations plan](docs/OPERATIONS.md) (alerts, rollback, and a recorded incident drill that `scripts/incident_drill.py` repeats in CI), [package provenance](docs/COURSE_PACKAGE_PROVENANCE.md) |
| Next | Documentation pass, then a refreshed Streamlit app on top of the API |

### Headline result: the promoted model (sealed test set, 3,575 users)

Model selection (notebook 08) froze the choice on development data, then
opened the test set once.

| Model | Average precision (95% CI) | Recall at 0.25 | Precision at 0.25 | Users contacted | Value per 1,000 users* |
| --- | --- | --- | --- | --- | --- |
| Baseline (always "retained") | 0.177 | 0.00 | — | 0% | $0 |
| **Student softmax regression (promoted, v1.0.0)** | **0.386 (0.35–0.43)** | **0.55** | **0.37** | **26%** | **$65 ($48–81)** |
| Boosted stumps (finalist) | 0.380 | 0.57 | 0.38 | 27% | $68 |
| Neural network (finalist) | 0.388 | 0.59 | 0.37 | 28% | $67 |

\*Illustrative PM assumptions: $0.50 per contact, $10 per saved user, 20% save
rate, giving a break-even churn probability of 0.25. The real save rate, from
an A/B test of the retention message, matters more than the model choice.

The three finalists tie, so the simplest and most interpretable one was
promoted. Its probabilities are calibrated, so the cost-based threshold is
meaningful, and its test score matches its development score (no selection
optimism). The score rests on active days, driving days, and tenure. It
reaches 90% of churners among occasional users but few among steady users,
whose churners are still active that month. Activity and churn are measured in
the same month, so these results show disengagement in progress, not early
warning.

**Decision tree (development data only, test set kept sealed).** The best
student tree (depth 4, at least 100 users per leaf) reaches cross-validated AP
about 0.35 and loses to softmax regression on all 15 paired folds (by about
0.04). Churn risk is close to additive in activity and tenure, so a single
tree's thresholds add variance without adding signal. Its depth-3 rules are
still a readable summary for a PM; the "inactive, newer, heavy driver" segment
churns at about 48%, but it reappears in only 17 of 30 bootstrap refits.

**Ensembles (development data only).** The best student random forest
(100-user leaves) reaches AP about 0.38 and the best gradient boosting (depth-1
stumps, 200 stages) about 0.39: both fix the single tree's variance, but
neither beats softmax regression. Boosted stumps tie it (higher on 10 of 15
paired folds, by 0.001 on average). Deeper boosting does worse, so the churn
signal is additive. The stumps' learned curves show modest bends (risk falls
fastest over the first ~10 active days; users with 200+ drives a month churn
at 26% vs 17%), useful leads for engineered features.

**Engineered features (development data only).** Building on my earlier
analysis, I turned usage into behavior segments. **Consistency, not intensity,
separates loyal users from churners:** professional drivers churn at about 7%
and high-frequency drivers at about 5%, while low-frequency drivers churn at
about 35% and make up close to half of all churners. Adding the features to
the models does not improve ranking (softmax loses about 0.007 AP), because
they re-express the raw activity and drive counts. So the models keep the raw
features, and the segments become the PM-facing explanation layer.

**User segments (development data only).** Student k-means on log-scaled usage,
without the churn label, finds three stable segments (bootstrap ARI about 0.97):
occasional users (about 20%, median 3 active days), steady light users, and
steady heavy users. Auditing with churn afterwards, **occasional users churn at
about 37% versus about 13% for both steady segments**, even though heavy users
log six times the sessions of light users: frequency, not volume, drives
retention. Clusters are weakly separated (silhouette about 0.17), so the
segments divide a continuum rather than discover distinct populations.

**Unusual users with DBSCAN (development data, one check on test users).**
Student DBSCAN on the same log-scaled usage finds **one dense population** in
every reasonable setting, which confirms that the segments divide a continuum.
About 2% of users (239) sit outside it: they open the app rarely but take long
trips, most are under a year old, and 28% have months with drives but no
driving days (6% of everyone else), a logging problem. **They churn at about
29% (95% CI 23–35%) versus about 17%**; about half the gap is their segment
mix. At the same flag size, the users farthest from a k-means center churn at
only about 21%: density finds riskier users than distance. On the sealed test
users, `DBSCAN.predict` flags 2.0%, who churn at about 33%.

**Linear SVM and neural network (development data only).** With balanced class
weights the student SVM comes within 0.003 AP of softmax regression, and a
small regularized network (16 hidden units) ties it. Without class weights the
SVM collapses to "everyone stays" (AP about 0.27): the hinge loss charges
nothing beyond the margin, so on imbalanced, overlapping data its exact optimum
has almost no weights. Every course family now reaches the same ceiling of
AP about 0.39, strong evidence that the limit is the data, not the algorithm.

**Regression case study: California housing (sealed test set, 5,160 districts).**
Waze has no honest continuous target, so linear regression and regression
trees answer their own question on the 1990 California census: what sets a
district's median home value, and is the relationship linear?

| Student model | Test RMSE (95% CI) | R² |
| --- | --- | --- |
| Baseline (mean value) | $117,200 | 0.00 |
| Linear regression, raw features | $73,600 ($71,400–75,800) | 0.61 |
| Linear regression, engineered features | $65,900 ($63,800–68,200) | 0.68 |
| Regression tree, raw features | $62,100 ($60,000–64,100) | 0.72 |
| **Regression tree, engineered features** | **$57,900 ($55,800–60,000)** | **0.76** |

Income and location carry the explanation, but value peaks near two coastal
cities, which one tilted plane cannot represent. Distances to San Francisco and
Los Angeles let the same linear model recover much of it; a tree, which splits
the map into regions and never extrapolates, does best. Ridge does not help
with 15,000 districts and 8 features. Top-coded ($500k+) districts are the
largest error for every model, a limit of the data.

### Getting the data

The dataset is public and its use was approved by the instructor. The CSV is
not committed to this repository: download the Waze churn
dataset from Kaggle and save it as `data/local/waze_dataset.csv`; the loader
verifies its checksum. Without it, tests use a constructed fixture and skip
the real-data notebook. The California housing data for notebook 09 download
with one command (`uv run python scripts/download_california_housing.py`).
See [`data/README.md`](data/README.md) for every dataset, its license, and
its fixture.

## Quick start

Requires [uv](https://docs.astral.sh/uv/). From the repository root:

```bash
uv sync --locked
uv run python scripts/setup_project.py   # installs the "DSM Project" kernel
uv run pytest -q                         # unit, differential, and notebook tests
uv run ruff check src tests scripts
uv run python scripts/train_churn_model.py   # rebuild the promoted model bundle (needs the CSV)
uv run dsm-project serve-churn               # serve it at http://127.0.0.1:8000 (docs at /docs)
```

Scoring a user (the response includes the model version, churn probability,
outreach flag at the 0.25 threshold, segment, and any inputs outside the
training range; every score is logged to `artifacts/predictions.sqlite`):

```bash
curl -s -X POST http://127.0.0.1:8000/score -H 'content-type: application/json' -d '{
  "users": [{"user_id": "demo-1", "sessions": 5, "drives": 4, "total_sessions": 40,
             "n_days_after_onboarding": 300, "total_navigations_fav1": 10,
             "total_navigations_fav2": 0, "driven_km_drives": 900,
             "duration_minutes_drives": 600, "activity_days": 3, "driving_days": 2,
             "device": "Android"}]}'
curl -s http://127.0.0.1:8000/monitoring/summary
```

Open the notebook in VS Code or Jupyter and select the **DSM Project** kernel.

Using the student algorithms directly:

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from dsm_project.algorithms import create_student_algorithm

model = make_pipeline(
    StandardScaler(),
    create_student_algorithm("softmax_regression", l2_penalty=0.1),
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
```

## Where things are

| Path | What it holds |
| --- | --- |
| `src/dsm_project/algorithms/student/` | Student-authored algorithms, one module per family (`linear_regression.py`, `logistic.py`, `neighbors.py`, `trees.py`, `ensembles.py`, `svm.py`, `neural_network.py`, `unsupervised.py`) |
| `src/dsm_project/data/waze.py` | Waze data boundary: validation, cleaning, encoding |
| `src/dsm_project/data/california.py` | California housing boundary and engineered location features |
| `scripts/download_california_housing.py` | Downloads the California housing data and checks its checksum |
| `src/dsm_project/features.py` | Engineered behavior features (`WazeFeatureBuilder`) |
| `src/dsm_project/segments.py` | Named behavior segments (`UserSegmenter`, student k-means) |
| `src/dsm_project/visualization.py` | Shared seaborn theme and chart helpers |
| `src/dsm_project/algorithms/registry.py` | The registry that connects student code to experiments |
| `src/dsm_project/experiments/` | Shared split and evaluation boundary, scikit-learn reference models |
| `src/dsm_project/evaluation/` | Bootstrap uncertainty, threshold selection, comparison tables |
| `src/dsm_project/churn_model.py` | The promoted model, its decision threshold, training, and `ChurnScorer` for new users |
| `src/dsm_project/service/churn.py` | Churn-risk API (`/score`, `/model`, `/monitoring/…`) |
| `src/dsm_project/monitoring/prediction_log.py` | SQLite prediction log and monitoring summary |
| `scripts/train_churn_model.py` | Rebuilds the versioned model bundle in `artifacts/` |
| `scripts/incident_drill.py` | Rehearses the API's failure modes (bad release, log failure, incomplete bundle, drift) |
| `configs/waze.toml` | Project configuration: data path and checksum, tasks, split seed |
| `configs/waze_fixture.toml` | Same configuration pointed at the CI fixture |
| `configs/project.toml` | Wine verification configuration |
| `notebooks/` | Case-study notebooks (`00-…` is the course template) |
| `examples/` | Completed course reference notebooks (not my work) |
| `tests/` | Test suite; notebooks are executed in CI |
| `docs/` | Product contract, dataset/model cards, decisions, and the [original template guide](docs/TEMPLATE_GUIDE.md) |

## Roadmap

1. ~~Decision tree from scratch (lecture 14)~~ done: it does not recover
   active churners and does not beat the linear baseline.
2. ~~Ensembles (lecture 15)~~ done: random forest and gradient boosting
   (verified against scikit-learn) close the single tree's gap; boosted
   stumps tie the linear baseline.
3. ~~Engineered features~~ done: clear PM segments (churn from about 5% to
   35%) but no ranking gain, so models keep the raw features.
4. ~~Engagement segmentation~~ done: three stable segments found without the
   churn label; occasional users churn at about 37% versus about 13% for
   steady users.
5. ~~Linear SVM and neural network (lectures 11-12)~~ done: both tie the
   linear baseline once set up for imbalance; every family meets the same
   ceiling.
6. ~~Model selection (lecture 16)~~ done: softmax regression promoted as
   `student-softmax-churn` 1.0.0 with a cost-based threshold.
7. Churn scoring product: ~~API with SQLite prediction logs and input
   monitoring~~ done; next, a refreshed version of my Streamlit churn app on
   top of it.
8. ~~Regression case study (linear regression, ridge, regression trees on
   California housing)~~ done: engineered features take the line from R² 0.61
   to 0.68; the regression tree reaches 0.76.
9. ~~DBSCAN on Waze usage~~ done: one dense population plus a 2% fringe that
   churns at about 29% and holds most of the inconsistent usage records.
10. ~~Model card and operations plan~~ done, with an incident drill whose
    findings were fixed; next, README polish, the Streamlit app, and the
    tagged release.

See [`ASSIGNMENT.md`](ASSIGNMENT.md), [`MILESTONES.md`](MILESTONES.md), and
[`PROJECT_CHECKLIST.md`](PROJECT_CHECKLIST.md) for the full course requirements.
