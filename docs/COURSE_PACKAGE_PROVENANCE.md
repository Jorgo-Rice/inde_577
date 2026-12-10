# Course package provenance

Where the code in this repository comes from, what is mine, and how to
reproduce the exact environment.

## Reviewed dependency

There is no separately installed course package. The project started from
the course
[project template](https://github.com/RandyRDavila/Data-Science-Machine-Learning-Project-Template),
imported as the repository's first commit (`a48cbaf`, "Import course project
template", November 13, 2026). Everything since then is in this repository's
history and reviewed through pull requests.

| Item | Value |
| --- | --- |
| Template import | Commit `a48cbaf` |
| Release tag | `v1.0.0` (the final submission; this note describes that tag; see [release notes](RELEASE_NOTES.md)) |
| Package | `dsm_project`, built from `src/` with `uv build` |
| Lockfile | `uv.lock`, enforced with `uv sync --locked` locally and in CI |
| Python | 3.12 (`requires-python = ">=3.12"`; CI and the model bundle use 3.12) |

## Shared components used

From the template, kept with small changes:

- Configuration loading (`config.py`) and the dataset and task contracts
  (`contracts.py`: `ProjectDataset`, `TaskDefinition`, `DatasetProvenance`).
- The data registry and the generic CSV and example (wine) adapters.
- The experiment boundary (`experiments/`), extended with the shared
  holdout split (`split_supervised_task`).
- The artifact bundle format (`artifacts/bundle.py`), the reference
  prediction service (`service/app.py`), and JSON logging
  (`monitoring/logging.py`).
- `BatchLinearRegressor`, the template's worked example of a student
  estimator (kept as an exemplar; my own linear regression is separate).
- The CI and release workflows, the notebook kernel setup, and the
  repository-contract tests.

**Trusted libraries.** scikit-learn supplies estimator base classes (so
student models work in pipelines and cross-validation), `StandardScaler`,
pipelines, cross-validation splitters, metrics, and the **reference
implementations** that student algorithms are tested against. It is never
called inside a student algorithm's fitting or prediction math (the one
exception is `r2_score`, used to report the regression forest's out-of-bag
score after fitting). FastAPI and
pydantic serve and validate the API; NumPy and pandas do the numerics;
matplotlib and seaborn draw the notebook figures; Streamlit and Plotly run
the console's pages and charts, and httpx is its client for the API. The
console's map and unusual users use my own PCA and DBSCAN.

## Local extensions

Everything below is mine, written for this project:

| Area | Components | Why it lives here |
| --- | --- | --- |
| Student algorithms | `algorithms/student/`: `LinearRegression`, `SoftmaxRegression`, `KNearestNeighborsClassifier`, `ClassificationTree`, `RegressionTree`, `RandomForest`, `RandomForestRegressor`, `GradientBoostingBinaryClassifier`, `LinearSVM`, `NeuralNetworkClassifier`, `KMeans`, `DBSCAN`, `PCA`, and the shared input checks in `_checks.py` | The course requires student implementations; each is registered in `algorithms/registry.py` and tested against analytic cases and scikit-learn |
| Data boundaries | `data/waze.py`, `data/california.py` | Checksums, validation, and quirk reports specific to these datasets |
| Features and segments | `features.py`, `segments.py` | Waze-specific behavior features and named k-means segments |
| Evaluation | `evaluation/uncertainty.py`, `thresholds.py`, `decisions.py`, `comparison.py` | Bootstrap intervals, cost-based thresholds, and calibration for the churn decision |
| Product | `churn_model.py`, `service/churn.py`, `monitoring/prediction_log.py`, `dsm-project serve-churn` | The promoted model, its API, and the SQLite prediction log |
| Operations | `scripts/train_churn_model.py`, `scripts/incident_drill.py`, `scripts/download_california_housing.py` | Rebuilding the bundle, rehearsing failures, and fetching public data |
| Charts | `visualization.py` | One seaborn theme and churn-rate charts with intervals for every notebook |
| Console | `app/`, `console/`, `scripts/run_console.py`, `scripts/build_model_evidence.py`, `reports/model_evidence.json` | The PM-facing app: outreach planning, explanations, segments, model evidence, and monitoring, on top of the promoted model and its API |

## Reproducibility statement

From a clean clone, with [uv](https://docs.astral.sh/uv/) installed:

```bash
uv sync --locked                          # the exact locked environment
uv run python scripts/setup_project.py    # register the notebook kernel
uv run ruff check .                       # style, notebooks included
uv run ruff format --check .              # formatting
uv run pytest -q                          # tests and executable notebooks
uv run python scripts/smoke_test.py       # train, save, serve, score, log
uv run python scripts/incident_drill.py   # rehearse the failure modes
```

These are the same commands CI runs on every push and pull request. Without
the Waze CSV, notebooks that need it are skipped and tests use constructed
fixtures; with the data in `data/local/` (see [`data/README.md`](../data/README.md)),
every notebook runs. The installed version can be checked with
`uv run python -c "import dsm_project, sys; print(dsm_project.__file__, sys.version)"`
and `git describe --tags`.
