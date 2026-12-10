# `dsm_project` package

The package holds everything the notebooks, scripts, API and console reuse. Notebooks
import from it, never the other way around, so every result can be rebuilt from
tested code. Each module starts with a docstring that explains its contract,
and every public class and function has a NumPy-style docstring.

| Subpackage or module | Purpose | Main public names |
| --- | --- | --- |
| [`algorithms/`](algorithms/README.md) | Every model: my from-scratch implementations in [`algorithms/student/`](algorithms/student/README.md), the name registry, and simple baselines | `create_student_algorithm`, `registered_student_algorithms`, `SoftmaxRegression`, `RandomForestRegressor`, `DBSCAN`, `MajorityClassifier`, ... |
| `data/` | Validated dataset boundaries. Each adapter checks a pinned SHA-256, the schema and value ranges, and returns a `ProjectDataset` with declared tasks | `WazeChurnAdapter`, `CaliforniaHousingAdapter`, `load_project_dataset`, `FEATURE_COLUMNS` |
| `experiments/` | The single place where the development/test split is drawn, plus scikit-learn reference experiments | `split_supervised_task`, `evaluate_supervised_estimator`, `fit_supervised_candidate` |
| `evaluation/` | Turning scores into evidence and decisions: bootstrap intervals, F-beta and cost-based thresholds, calibration, outreach value | `bootstrap_metric_interval`, `choose_threshold`, `ThresholdedClassifier`, `OutreachEconomics`, `best_value_threshold`, `calibration_table`, `brier_score` |
| `features.py` | Engineered Waze behavior features (session shares, km per driving day, driver-type flags), computed per user so they cannot leak across the split | `WazeFeatureBuilder` |
| `segments.py` | Named behavior segments from my k-means, found without the churn label | `UserSegmenter` |
| `visualization.py` | One seaborn theme and churn-rate charts with 95% Wilson intervals, shared by every notebook | `set_theme`, `rate_by_group`, `plot_rate_by_group`, `plot_distributions_by_outcome`, `OUTCOME_PALETTE` |
| `churn_model.py` | The promoted churn model: its definition, training, versioned bundle, and a loader that refuses inconsistent bundles | `train_churn_model`, `load_churn_scorer`, `ChurnScorer` |
| `service/` | FastAPI apps: the churn-risk API and the template's reference prediction service | `create_churn_app`, `create_app` |
| `monitoring/` | The SQLite log of every served prediction, its monitoring summary, and structured JSON logging | `PredictionLog`, `LoggedPrediction`, `configure_logging` |
| `console/` | Everything the Streamlit console (`app/`) computes, testable without a browser: outreach plans, exact per-feature explanations, the segment map and unusual users, the model evidence, alert rules and input drift. Only `console/ui.py` imports Streamlit | `load_console_data`, `plan_outreach`, `explain_user`, `build_segment_map`, `load_model_evidence`, `ChurnApi`, `evaluate_alerts` |
| `artifacts/` | Saving an estimator together with the metadata needed to interpret it | `save_bundle`, `load_bundle` |
| `config.py`, `contracts.py` | Typed project configuration (`configs/*.toml`) and the dataset and task contracts shared by every component | `load_config`, `ProjectConfig`, `ProjectDataset`, `TaskDefinition` |
| `cli.py` | The `dsm-project` command (`serve-churn`, training and reference commands) | `main` |

## How the pieces connect

```text
configs/waze.toml ──> data/ (validated users) ──> experiments.split_supervised_task
                                                   │ development users      │ sealed test users
                                                   v                        v
                    algorithms/student + evaluation (notebooks 02–08)   one final evaluation (08)
                                                   │
                              churn_model.train_churn_model ──> artifacts/ (versioned bundle)
                                                   │
                              service/churn.py (API) ──> monitoring/prediction_log.py (SQLite)
                                                   │
                              console/ + app/ (Streamlit console for the PM)
```

See the [main README](../../README.md) for installation and usage, and
[`docs/COURSE_PACKAGE_PROVENANCE.md`](../../docs/COURSE_PACKAGE_PROVENANCE.md)
for which parts came from the course template.
