# Release notes

## v1.0.1 (December 15, 2026): final submission

Same model and results as v1.0.0. The Waze Retention Console is now online
at https://waze-retention-console.streamlit.app: a hosted entry point (`app/hosted.py`) downloads the Waze data from
Kaggle, checks its pinned checksum, trains the model and starts the API on its
first start. The README introduces the console at the top, with its
screenshot and the steps to run it locally.

The complete project as submitted for INDE 577 / CMOR 438: the `dsm_project`
package, ten case-study notebooks, the promoted Waze churn model with its API
and prediction log, the Waze Retention Console, and the model, data and
operations documentation. The release workflow re-runs the lint and test suite
on the tagged commit, builds the package, and attaches it to the GitHub
release with SHA-256 checksums.

### What it contains

- **From-scratch algorithms:** thirteen student estimators (linear, softmax,
  k-nearest neighbors, decision and regression trees, random forests,
  gradient boosting, linear SVM, neural network, k-means, PCA and DBSCAN),
  each tested against analytic cases and scikit-learn.
- **Ten notebooks,** one question each, from the wine warm-up (01) through
  Waze churn (02 to 08, 10) and California housing (09).
- **The promoted churn model** `student-softmax-churn` 1.0.0, chosen on
  development data and evaluated once on the sealed test users
  (notebook 08, [model card](MODEL_CARD.md)).
- **A churn-risk API** with input validation, a SQLite prediction log,
  monitoring summaries, an [operations plan](OPERATIONS.md), and a
  rehearsed incident drill.
- **The Waze Retention Console,** a six-page Streamlit app for the product
  manager, live at https://waze-retention-console.streamlit.app (README, "The Waze Retention Console").
- **832 tests** (4 skipped by design), including every notebook and every
  console page, run in CI on every push.

### Identity of this release

Everything needed to recover what was evaluated:

| Item | Value | Where it is recorded |
| --- | --- | --- |
| Source | Tag `v1.0.1` | The GitHub release; the bundle's `source_revision` when rebuilt from the tag |
| Package | `dsm-final-project` 1.0.1 (`dsm_project.__version__`) | `pyproject.toml`; wheel and source archive attached to the release with `SHA256SUMS` |
| Environment | Python 3.12, every dependency pinned | `uv.lock`, installed with `uv sync --locked` |
| Waze data | `data/local/waze_dataset.csv`, SHA-256 `958330c5395239d55c4263e6603b60c8c673b28bbfd17ff4477a74c1449d228d` (not redistributed) | `configs/waze.toml`, checked by the loader; [dataset card](DATASET_CARD.md) |
| California data | SHA-256 `4d4ad31965fc83fe6eb796eeabad4040bb82395b52d3d52a4a11df25a32c5771` (public, downloaded by script) | `configs/california.toml`; [dataset card](DATASET_CARD_CALIFORNIA.md) |
| Wine data | Bundled with scikit-learn | `configs/project.toml` |
| Configuration | One development/test split per dataset; Waze: seed 438, 25% test | `configs/*.toml` |
| Model | `student-softmax-churn` 1.0.0: standardized softmax regression (L2 penalty 0.1), contact at churn probability 0.25 (break-even for $0.50 per contact, $10 per saved user, 20% save rate) | The bundle's `metadata.json`; [model card](MODEL_CARD.md) |
| Model evidence | Every notebook's selected model on the same 15 development folds | `reports/model_evidence.json` (records its commit and data checksum) |

The model bundle is not attached, because it is trained on the Waze data,
which is not redistributed. With the data in place, rebuild it from the tag:

```bash
uv sync --locked
uv run python scripts/train_churn_model.py   # artifacts/student-softmax-churn-1.0.0/
```

The bundle's `metadata.json` records the data checksum, the configuration,
the source revision, the Python version and the test results. On the 3,575
sealed test users these should be: average precision 0.386, recall 0.546
and precision 0.375 at the threshold, 25.8% of users flagged, and a Brier
score of 0.128. The API refuses to start on a bundle whose files disagree
with each other ([operations plan](OPERATIONS.md), "Deployment and
rollback").

### Verifying the release

```bash
uv sync --locked
uv run python scripts/setup_project.py   # notebook kernel
uv run ruff check . && uv run ruff format --check .
uv run pytest -q                         # notebooks that need the Waze CSV are skipped without it
uv run python scripts/smoke_test.py
uv run python scripts/incident_drill.py
```

## v1.0.0 (December 10, 2026)

The first complete release. Superseded by v1.0.1, which changes only
documentation; the code, model and results are identical.
