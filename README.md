# INDE 577 Final Project - Data Science & Machine Learning

Final project for Rice University **INDE 577 / CMOR 438: Data Science & Machine
Learning** (Fall 2026, Dr. Randy R. Davila), built on the course
[project template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template).

**Author:** Jorgo Qirjaj

**The app:** the [Waze Retention Console](https://waze-retention-console.streamlit.app), a six-page Streamlit
app that puts the churn model in front of a product manager. Open it in the
browser; nothing to install. After a quiet spell the first visit takes about a
minute, while it downloads the data from Kaggle and trains the model. It also
runs on your own machine ([how](#run-the-console-yourself)), and its pages are
described [below](#the-waze-retention-console).

![The Waze Retention Console's Overview page](docs/images/console-overview.png)

## Project goals

**Waze churn risk.** Which Waze users are about to churn, and how many of them
can a retention campaign of a given size reach? The intended user is a Waze
product manager deciding who receives a retention message. This project builds
on my earlier exploratory analysis of the Waze churn data and develops it under
the course's standards:

1. **Implement every course algorithm from scratch** as a tested Python
   package (`src/dsm_project`), verified against scikit-learn.
2. **Answer one question per notebook** with self-contained case studies that
   explain the data, the mathematics, the evaluation and the limits of each
   result.
3. **Choose one model honestly:** decide on development data, then open a
   sealed test set once, report uncertainty, and compare against baselines.
4. **Ship it as a small, reproducible system:** a versioned model, an API with
   a prediction log and monitoring, a model card, an operations plan, CI, and
   the [Waze Retention Console](#the-waze-retention-console) that puts it all
   in front of the PM.

A second dataset, California housing, carries the regression algorithms
(linear regression and regression trees), because Waze has no honest
continuous target.

## Notebooks and algorithms

Every algorithm below is my own implementation in
[`src/dsm_project/algorithms/student/`](src/dsm_project/algorithms/student/README.md).

| Course algorithm | Package class | Notebooks |
| --- | --- | --- |
| Linear regression (and ridge) | `LinearRegression` | [09](notebooks/09-california-housing-linear-regression-and-trees.ipynb) |
| Logistic regression | `SoftmaxRegression` (registered as `logistic_regression`) | [01](notebooks/01-wine-cultivar-softmax-vs-knn.ipynb), [02](notebooks/02-waze-churn-softmax-vs-knn.ipynb), [05](notebooks/05-waze-engineered-features.ipynb), [08](notebooks/08-waze-churn-model-selection.ipynb) |
| k-nearest neighbors | `KNearestNeighborsClassifier` | [01](notebooks/01-wine-cultivar-softmax-vs-knn.ipynb), [02](notebooks/02-waze-churn-softmax-vs-knn.ipynb) |
| Classification tree | `ClassificationTree` | [03](notebooks/03-waze-churn-decision-tree.ipynb) |
| Regression tree | `RegressionTree` | [09](notebooks/09-california-housing-linear-regression-and-trees.ipynb), and as the boosting base learner in [04](notebooks/04-waze-churn-ensembles.ipynb) |
| Random forest | `RandomForest` (classification), `RandomForestRegressor` | [04](notebooks/04-waze-churn-ensembles.ipynb), [09](notebooks/09-california-housing-linear-regression-and-trees.ipynb) |
| Gradient boosting (second ensemble) | `GradientBoostingBinaryClassifier` | [04](notebooks/04-waze-churn-ensembles.ipynb), [05](notebooks/05-waze-engineered-features.ipynb), [08](notebooks/08-waze-churn-model-selection.ipynb) |
| Linear support vector machine | `LinearSVM` | [07](notebooks/07-waze-churn-svm-neural-network.ipynb) |
| Neural network | `NeuralNetworkClassifier` | [07](notebooks/07-waze-churn-svm-neural-network.ipynb), [08](notebooks/08-waze-churn-model-selection.ipynb) |
| Principal component analysis | `PCA` | [06](notebooks/06-waze-user-segments.ipynb), [10](notebooks/10-waze-unusual-users-dbscan.ipynb) |
| k-means clustering | `KMeans` | [06](notebooks/06-waze-user-segments.ipynb), [10](notebooks/10-waze-unusual-users-dbscan.ipynb) |
| DBSCAN | `DBSCAN` | [10](notebooks/10-waze-unusual-users-dbscan.ipynb) |

| Notebook | Question |
| --- | --- |
| [01 - Wine warm-up](notebooks/01-wine-cultivar-softmax-vs-knn.ipynb) | Do my logistic regression and k-NN match scikit-learn on clean, well-understood data? |
| [02 - Churn baseline](notebooks/02-waze-churn-softmax-vs-knn.ipynb) | How well can a transparent model rank users by churn risk? |
| [03 - Decision tree](notebooks/03-waze-churn-decision-tree.ipynb) | Do decision rules find churn structure that a linear score misses? |
| [04 - Ensembles](notebooks/04-waze-churn-ensembles.ipynb) | Do random forests or gradient boosting do better than one tree or the baseline? |
| [05 - Engineered features](notebooks/05-waze-engineered-features.ipynb) | Do behavior features from my earlier analysis help find churners? |
| [06 - User segments](notebooks/06-waze-user-segments.ipynb) | Are there natural user segments, found without the churn label? |
| [07 - SVM and neural network](notebooks/07-waze-churn-svm-neural-network.ipynb) | Does a margin-based model or a neural network find churners the others miss? |
| [08 - Model selection](notebooks/08-waze-churn-model-selection.ipynb) | Which model goes to the PM, and how does it do on the sealed test set? |
| [09 - California housing](notebooks/09-california-housing-linear-regression-and-trees.ipynb) | What sets a district's home value, and is the relationship linear? |
| [10 - Unusual users](notebooks/10-waze-unusual-users-dbscan.ipynb) | Which users don't fit any usage pattern, and are they at higher risk? |

## Results

### The promoted churn model (sealed test set, 3,575 users)

Model selection (notebook 08) froze the choice on development data, then
opened the test set once.

| Model | Average precision (95% CI) | Recall at 0.25 | Precision at 0.25 | Users contacted | Value per 1,000 users* |
| --- | --- | --- | --- | --- | --- |
| Baseline (always "retained") | 0.177 | 0.00 | - | 0% | $0 |
| **Logistic (softmax) regression (promoted, v1.0.0)** | **0.386 (0.35-0.43)** | **0.55** | **0.37** | **26%** | **$65 ($48-81)** |
| Boosted stumps (finalist) | 0.380 | 0.57 | 0.38 | 27% | $68 |
| Neural network (finalist) | 0.388 | 0.59 | 0.37 | 28% | $67 |

\*Illustrative PM assumptions: $0.50 per contact, $10 per saved user, 20% save
rate, giving a break-even churn probability of 0.25. The real save rate, from
an A/B test of the retention message, matters more than the model choice.

The three finalists tie, so the simplest and most interpretable model was
promoted. Its probabilities are calibrated, so the cost-based threshold is
meaningful, and its test score matches its development score (no selection
optimism). The score rests on active days, driving days and tenure. It reaches
90% of churners among occasional users but few among steady users, whose
churners are still active that month. The full story is in the
[model card](docs/MODEL_CARD.md).

### What each case study found

- **Every model family reaches the same ceiling** (average precision about
  0.39): logistic regression, k-NN, boosting, the neural network, and the SVM
  with balanced class weights. A single tree (about 0.35) and a random forest
  (about 0.38) come close. Churners and stayers overlap heavily, and churn risk
  is close to additive in activity and tenure, so the limit is the data, not
  the algorithm (notebooks 02-04, 07).
- **The SVM needs class weights:** without them it predicts "everyone stays",
  because the hinge loss charges nothing beyond the margin (notebook 07).
- **Frequency, not volume, separates loyal users from churners.** Low-frequency
  drivers churn at about 35% and make up close to half of all churners, while
  high-frequency drivers churn at about 5%. These features explain risk but do
  not improve ranking, so the models keep the raw features (notebook 05).
- **Three stable user segments, found without the churn label:** occasional
  users (about 20%) churn at about 37% versus about 13% for both steady
  segments, even though heavy users log six times the sessions of light users.
  The segments divide a continuum (silhouette about 0.17) and are stable across
  resamples (notebook 06).
- **DBSCAN finds one dense population plus a 2% fringe** that churns at about
  29% (95% CI 23-35%) versus about 17%, and holds most of the inconsistent
  usage records (notebook 10).

### Regression case study: California housing (sealed test set, 5,160 districts)

| Model (mine) | Test RMSE (95% CI) | R² |
| --- | --- | --- |
| Baseline (mean value) | $117,200 | 0.00 |
| Linear regression, raw features | $73,600 ($71,400-75,800) | 0.61 |
| Linear regression, engineered features | $65,900 ($63,800-68,200) | 0.68 |
| Regression tree, raw features | $62,100 ($60,000-64,100) | 0.72 |
| Regression tree, engineered features | $57,900 ($55,800-60,000) | 0.76 |
| **Random forest regressor, raw features** | **$49,700 ($47,700-51,500)** | **0.82** |
| Reference: scikit-learn random forest | $50,700 ($48,700-52,500) | 0.81 |

Income and location carry the explanation, but values peak near two coastal
cities, which one tilted plane cannot represent. Distances to San Francisco
and Los Angeles let the linear model recover part of it. Trees split the map
into regions, and averaging 100 of them removes most of a single tree's
variance (notebook 09).

## Installation

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12 (uv installs it if
needed). From a fresh clone:

```bash
git clone https://github.com/Jorgo-Rice/inde_577.git
cd inde_577
uv sync --locked                          # the exact locked environment
uv run python scripts/setup_project.py    # registers the "DSM Project" notebook kernel
```

## Running the tests

```bash
uv run pytest -q                          # unit, differential, and notebook tests
uv run ruff check .                       # lint the package, tests, scripts, and notebooks
uv run ruff format --check .              # formatting
uv run python scripts/smoke_test.py       # train, save, serve, score, and log end to end
uv run python scripts/incident_drill.py   # rehearse the API's failure modes
```

CI runs these same commands on every push and pull request
([`.github/workflows/quality.yml`](.github/workflows/quality.yml)). Without
the Waze CSV, the notebooks that need it are skipped and the tests use
constructed fixtures.

## Running the notebooks

1. Get the data (next section). Notebook 01 needs nothing.
2. Open a notebook in VS Code, or in any Jupyter you already use, and select
   the **DSM Project** kernel.
3. Run it from top to bottom.

The notebooks find the project's `configs/` folder from either the repository
root or `notebooks/`. To run every notebook headlessly:
`uv run pytest -q tests/test_notebooks.py`. More detail is in
[`notebooks/README.md`](notebooks/README.md).

## Using the package and the API

```python
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from dsm_project.algorithms import create_student_algorithm

model = make_pipeline(
    StandardScaler(),
    create_student_algorithm("logistic_regression", l2_penalty=0.1),
)
model.fit(X_train, y_train)
probabilities = model.predict_proba(X_test)
```

Serving the promoted model (needs the Waze CSV to train the bundle):

```bash
uv run python scripts/train_churn_model.py   # build artifacts/student-softmax-churn-1.0.0/
uv run dsm-project serve-churn               # http://127.0.0.1:8000, docs at /docs
```

```bash
curl -s -X POST http://127.0.0.1:8000/score -H 'content-type: application/json' -d '{
  "users": [{"user_id": "demo-1", "sessions": 5, "drives": 4, "total_sessions": 40,
             "n_days_after_onboarding": 300, "total_navigations_fav1": 10,
             "total_navigations_fav2": 0, "driven_km_drives": 900,
             "duration_minutes_drives": 600, "activity_days": 3, "driving_days": 2,
             "device": "Android"}]}'
```

Each response gives the model version, churn probability, outreach flag at the
0.25 threshold, behavior segment, and any inputs outside the training range.
Every score is written to `artifacts/predictions.sqlite`, summarized at
`/monitoring/summary`. See [`docs/OPERATIONS.md`](docs/OPERATIONS.md).

## The Waze Retention Console

A six-page Streamlit app for the product manager, built on the promoted model
and the API. Every number on screen comes from this project's from-scratch
model, segments, and monitoring code, and each page ends in plain-language
notes for the PM.

| Section | Page | What it answers | Built on |
| --- | --- | --- | --- |
| Decide | Overview | How much churn, where it concentrates, what the model can and cannot do | Notebooks 02, 08 |
| Decide | Outreach Planner | Who to contact for a given cost, value and save rate; planned against realized value; a CSV contact list | Notebook 08, `evaluation` |
| Understand | Segments | The three behavior segments on a PCA map, a behavior explorer, and the unusual users DBSCAN finds | Notebooks 06, 10 |
| Understand | User Lookup | One user's score, decision, and the exact contribution of each behavior | Notebook 02, `churn_model` |
| Trust | Model Evidence | Every notebook's chosen model on the same 15 folds, and the one sealed-test evaluation | Notebooks 02-05, 07, 08 |
| Trust | Monitoring | Live batches through the API, the alert rules, input drift, and what-if scenarios (a seasonal dip, a unit bug) | `service`, `monitoring`, `docs/OPERATIONS.md` |

The users shown are the 3,575 sealed test users, standing in for one month
of new users.

**The live app** (https://waze-retention-console.streamlit.app) runs on Streamlit Community Cloud from
`app/hosted.py`. The repository still holds no data. On its first start the
hosted app:

- downloads `waze_dataset.csv` from Kaggle and keeps it only if its SHA-256
  matches the pinned checksum, so it shows exactly the results reported here;
- trains the promoted model, as `scripts/train_churn_model.py` does;
- runs the churn API inside the app's own server, so every page works as it
  does locally, Monitoring included.

The code is in `src/dsm_project/console/hosted.py`, tested in
`tests/test_console_hosted.py`. Batches sent from Monitoring are logged on
that server only, and the log starts empty whenever the app restarts.

### Run the console yourself

1. Download `waze_dataset.csv` from its [Kaggle page](https://www.kaggle.com/datasets/ayoreynolds/google-advanced-data-analytics-waze-dataset) (a free
   Kaggle account is needed) and save it as `data/local/waze_dataset.csv`.
   The loader checks the file's SHA-256, so a different version is refused
   with a clear message.
2. From the repository root:

```bash
uv sync --locked                             # the exact environment
uv run python scripts/train_churn_model.py   # build the model bundle from the data
uv run python scripts/run_console.py         # start the API and open http://localhost:8501
```

`run_console.py` starts the churn API, waits for `/health`, and opens the
console in the browser; Ctrl+C stops both. Without the API the console still
works, except for Monitoring, and scores lookups locally without logging
them. The Model Evidence page reads
[`reports/model_evidence.json`](reports/model_evidence.json), which
`uv run python scripts/build_model_evidence.py` regenerates (about two
minutes). The code is in `app/` (pages) and `src/dsm_project/console/`
(everything the pages compute, tested in `tests/test_console.py`, including
every page rendered on the fixture data).

## Data sources, licenses, and download

Data files are **not committed**. Each is placed in `data/local/` (ignored by
git) by a documented step, and its loader refuses a file whose SHA-256 differs
from the pinned one. CI uses small constructed fixtures instead.

| Dataset | Source and license | How to get it | Card |
| --- | --- | --- | --- |
| Waze user churn (synthetic) | Created by Waze with Google as churn-analysis training material and distributed publicly on Kaggle; use approved by the instructor; not redistributed here | Download `waze_dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/ayoreynolds/google-advanced-data-analytics-waze-dataset) and save it as `data/local/waze_dataset.csv` | [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md) |
| California housing (1990 census) | Public census statistics via StatLib and scikit-learn | `uv run python scripts/download_california_housing.py` | [`docs/DATASET_CARD_CALIFORNIA.md`](docs/DATASET_CARD_CALIFORNIA.md) |
| Wine recognition | UCI Machine Learning Repository (CC BY 4.0), bundled with scikit-learn | Nothing to download | [`configs/project.toml`](configs/project.toml) |

The Waze data are synthetic and contain no personal information. Details on
each dataset and its fixture are in [`data/README.md`](data/README.md).

## Package organization

```text
src/dsm_project/
├── algorithms/          every model: my implementations (student/), registry, baselines
│   └── student/         linear_regression, logistic, neighbors, trees, ensembles, svm,
│                        neural_network, unsupervised (k-means, PCA, DBSCAN)
├── data/                validated, checksum-pinned dataset boundaries (Waze, California)
├── experiments/         the single development/test split and scikit-learn references
├── evaluation/          bootstrap intervals, thresholds, calibration, outreach value
├── features.py          engineered Waze behavior features
├── segments.py          named k-means user segments
├── visualization.py     shared seaborn theme and churn-rate charts
├── churn_model.py       the promoted model: training, versioned bundle, loader
├── service/             FastAPI churn-risk API
├── monitoring/          SQLite prediction log and monitoring summary
├── console/             what the Streamlit console computes: plans, explanations,
│                        segment map, model evidence, alerts and drift
└── artifacts/           model bundle persistence
```

Each subpackage is documented in [`src/dsm_project/README.md`](src/dsm_project/README.md),
with more detail on the algorithms in
[`algorithms/README.md`](src/dsm_project/algorithms/README.md) and
[`algorithms/student/README.md`](src/dsm_project/algorithms/student/README.md).
Every public class and function has a NumPy-style docstring.

| Other folders | What they hold |
| --- | --- |
| `notebooks/` | The ten case studies ([guide](notebooks/README.md)) |
| `app/` | The Streamlit console's pages (`main.py` and `views/`); settings in `.streamlit/` |
| `reports/` | Generated results the console reads (the shared-fold model comparison) |
| `tests/` | The test suite, including notebook execution |
| `scripts/` | Training, data download, fixtures, smoke test, incident drill, model evidence, console launcher |
| `configs/` | Dataset paths, checksums, tasks and split seed for each dataset |
| `docs/` | [Product contract](docs/PRODUCT_CONTRACT.md), dataset cards, [model card](docs/MODEL_CARD.md), [operations plan](docs/OPERATIONS.md), [decisions](docs/decisions/), [package provenance](docs/COURSE_PACKAGE_PROVENANCE.md), [release notes](docs/RELEASE_NOTES.md) |
| `docs/course/` | The course's assignment, standards and template guide ([index](docs/course/README.md)) |

## Known limitations

- **Synthetic data.** The Waze users are generated, so patterns may reflect the
  generator rather than real users. Results show how the methods behave, not
  facts about Waze's users.
- **Detection, not early warning.** Activity and churn are measured over the
  same month, so the models detect disengagement in progress. There is one
  snapshot per user, so neither forecasting nor drift over time can be tested.
- **A low ceiling.** Every model reaches about 0.39 average precision. At the
  chosen threshold the model reaches about half of churners and misses most
  churners who are still active.
- **Noisy measurements.** About a quarter of users imply driving speeds above
  200 km/h, 18 have impossible lifetime totals, and 700 have no label. These
  are documented and kept (or dropped, for the unlabeled), not fixed.
- **Assumed economics.** The outreach threshold rests on illustrative costs and
  an assumed 20% save rate. A real save rate would need an A/B test.
- **Segments divide a continuum.** The k-means segments are stable and useful
  for planning, but users do not form separate groups.
- **Housing data are from 1990,** values are capped at $500,000, and the split
  is random rather than spatial, so neighboring districts appear on both sides.
- **Scope of my implementations.** They favor clarity over speed: pure NumPy,
  single-threaded (100 regression trees on 15,480 rows take about 20 seconds).
  The SVM and gradient boosting handle binary classification only, and k-NN
  and the neural network are classifiers only.

## Project documents

| Document | Purpose |
| --- | --- |
| [`docs/PRODUCT_CONTRACT.md`](docs/PRODUCT_CONTRACT.md) | The user, the decision, the tasks, and what is out of scope |
| [`docs/DATASET_CARD.md`](docs/DATASET_CARD.md), [`docs/DATASET_CARD_CALIFORNIA.md`](docs/DATASET_CARD_CALIFORNIA.md) | Provenance, schema, validation, privacy and limits of each dataset |
| [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) | The promoted model: intended use, test results by segment, monitoring, rollback |
| [`docs/OPERATIONS.md`](docs/OPERATIONS.md) | Service objectives, alerts, deployment, and a recorded incident drill |
| [`docs/RELEASE_NOTES.md`](docs/RELEASE_NOTES.md) | What the final release (`v1.0.1`) contains, and its source, data, configuration and model identity |
| [`docs/decisions/`](docs/decisions/) | Architecture decision records |
| [`docs/COURSE_PACKAGE_PROVENANCE.md`](docs/COURSE_PACKAGE_PROVENANCE.md) | What came from the course template and what I built |
| [`PROJECT_CHECKLIST.md`](PROJECT_CHECKLIST.md) | The course requirements, each with its evidence |

## Status

Complete. `v1.0.1` is the final submission: all ten case studies, the
package, the promoted model, the API, the Streamlit console, and the model
and operations documentation, re-checked from a fresh clone. What the release
contains and how to recover its exact source, data, configuration and model
is in [`docs/RELEASE_NOTES.md`](docs/RELEASE_NOTES.md).
