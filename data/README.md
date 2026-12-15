# Data

Raw data files are **not committed**. `data/local/` is ignored by Git; each
dataset is placed there by a documented step, and its loader verifies a
SHA-256 checksum. `data/fixtures/` holds small constructed files (generated,
not sampled) that let CI run every data path without the real files.

| Dataset | Used for | How to get it | License | Card |
| --- | --- | --- | --- | --- |
| Waze user churn (synthetic) | Main project: churn risk, segments, unusual users (notebooks 02–08, 10) | Download `waze_dataset.csv` from [Kaggle](https://www.kaggle.com/datasets/ayoreynolds/google-advanced-data-analytics-waze-dataset) and save it as `data/local/waze_dataset.csv` | Public Kaggle dataset; use approved by the instructor | [`docs/DATASET_CARD.md`](../docs/DATASET_CARD.md) |
| California housing (1990 census) | Linear regression and regression trees (notebook 09) | `uv run python scripts/download_california_housing.py` | Public census statistics via StatLib and scikit-learn | [`docs/DATASET_CARD_CALIFORNIA.md`](../docs/DATASET_CARD_CALIFORNIA.md) |
| Wine recognition | Algorithm verification on clean data (notebook 01) | Bundled with scikit-learn; nothing to download | CC BY 4.0 (UCI) | [`configs/project.toml`](../configs/project.toml) |

| Fixture | Built by | Mirrors |
| --- | --- | --- |
| `fixtures/waze_fixture.csv` | `scripts/build_waze_fixture.py` | Waze schema, unlabeled rows, implausible values |
| `fixtures/california_fixture.csv` | `scripts/build_california_fixture.py` | California schema, top-coded values, extreme occupancy |

Notebooks that need a real file declare it in their metadata
(`dsm_project.requires_local_data`); CI skips running those, and a machine
with the file runs them in full.
