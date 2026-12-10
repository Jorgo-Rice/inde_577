# Model card: `student-softmax-churn` 1.0.0

The model behind the churn API (`dsm-project serve-churn`) and the Waze
Retention Console (`app/`). It estimates the probability that a Waze user
churns this month and flags users for retention outreach when that
probability reaches a cost-based threshold. Selected in
[notebook 08](../notebooks/08-waze-churn-model-selection.ipynb).

## Model identity

| Item | Value |
| --- | --- |
| Name and version | `student-softmax-churn` 1.0.0 (bundle `artifacts/student-softmax-churn-1.0.0/`) |
| Estimator | Student `SoftmaxRegression` (L2 penalty 0.1, gradient descent, learning rate 0.5) after `StandardScaler`, wrapped in `ThresholdedClassifier` at 0.25 |
| Behavior segments | Student `KMeans` (3 segments) inside `UserSegmenter`, fit on development usage without churn labels (`segmenter.joblib`) |
| Inputs | The 10 usage columns plus `is_iphone` (`FEATURE_COLUMNS` in `dsm_project.data.waze`), in that order |
| Training data | Waze user churn (synthetic), 10,724 development users; CSV SHA-256 `958330c5395239d55c4263e6603b60c8c673b28bbfd17ff4477a74c1449d228d` |
| Configuration | `configs/waze.toml` (75/25 stratified split, seed 438) |
| Source revision | Recorded as `source_revision` in the bundle's `metadata.json` when the bundle is built |
| Rebuild | `uv run python scripts/train_churn_model.py` (deterministic; `tests/test_churn_model.py` checks that two builds are identical) |
| Course package | This repository's `dsm_project` package, locked by `uv.lock` (see [`COURSE_PACKAGE_PROVENANCE.md`](COURSE_PACKAGE_PROVENANCE.md)) |

The bundle carries its own identity: `metadata.json` records the threshold
policy, test metrics, data checksum, source revision, input ranges, and
Python version, and the API reports the name, version, and threshold on
`/health` and every `/score` response. Since the incident drill (see
[`OPERATIONS.md`](OPERATIONS.md)), the service refuses to load a bundle whose
model file applies a different threshold than its metadata states.

## Intended use

- **User.** A Waze product manager planning retention outreach.
- **Decision supported.** Whom to send a low-cost retention message this
  month. A user is flagged when their churn probability is at least the
  break-even probability $p^* = c / (sV)$ of the outreach economics. With the
  illustrative economics ($0.50 per contact, $10 per saved user, 20% save
  rate) $p^* = 0.25$.
- **Population.** Users like those in the training data: one month of app
  usage plus lifetime totals, Android or iPhone.
- **Horizon.** Churn in the same month the usage describes. The model
  describes risk; it is not an early-warning system.

**Not for:**

- Judgments about individual people. A score supports a human decision about
  a cheap, reversible message; it is not an assessment of a user.
- Costly or irreversible actions (account changes, pricing, restrictions).
- Early warning: activity and churn come from the same month.
- Causal claims about what a retention message achieves.
- Users unlike the training population, which the API's out-of-range
  report flags.

## Training and selection

- **Preprocessing.** The data boundary (`WazeChurnAdapter`) verifies the
  file checksum and schema and drops the 700 users without a churn label.
  Features are the raw usage columns; engineered features were tried
  (notebook 05) and added no ranking gain.
- **Split.** One stratified 75/25 split, seed 438: 10,724 development users
  and 3,575 sealed test users (churn rate 17.7% in both).
- **Candidates.** Every course family was developed in notebooks 02–07 on
  development data only. The three best (softmax regression, boosted stumps,
  and a 16-unit neural network) went to selection, with the churn-rate
  baseline.
- **Selection rule.** Highest paired 5-fold development average precision
  (AP), with ties (a gap smaller than its fold-to-fold spread) going to the
  simplest, most interpretable model. All three finalists tied
  (AP 0.391–0.393, gaps of about 0.001 against spreads of about 0.004), so
  softmax regression was chosen.
- **Threshold.** The break-even probability, fixed from the economics rather
  than fitted to the data. It captures nearly all of the best achievable
  value on development data ($0.059 versus $0.063 per user).
- **Test-set use.** Opened once for the frozen model and, for context, the
  losing finalists and the baseline. Notebook 02 had earlier scored the same
  softmax configuration on the test set (AP 0.386); no later decision used
  test data.

## Evaluation

Sealed test set, 3,575 users, 634 churners. Intervals are 95% bootstrap
intervals over test users.

| Metric | Value |
| --- | --- |
| Average precision (baseline: 0.177) | **0.386** (0.351–0.426) |
| Recall at 0.25 (share of churners flagged) | 0.546 (0.505–0.585) |
| Precision at 0.25 (share of flags that churn) | 0.375 (0.344–0.407) |
| Share of users flagged | 0.258 |
| Net value per 1,000 users, illustrative economics | $65 ($48–81) |
| Brier score (baseline) | 0.128 (0.146) |
| Log loss | 0.406 |

- **Ranking.** About twice as good as random outreach (AP 0.386 against a
  churn rate of 0.177), and the same as development (about 0.39): no
  selection optimism. The losing finalists score within 0.006 AP.
- **Calibration.** Predicted probabilities match observed churn rates across
  ten risk groups on test users, with mild under-confidence at the top
  (predicted 0.40, observed 0.47). The cost-based threshold is therefore
  meaningful.
- **Errors.** At 0.25 the rule reaches 346 of 634 churners, sends 576
  messages to users who stay, and misses 288 churners, mostly users still
  active this month.
- **Drivers** (permutation importance on test users, AP drop): active days
  0.071, driving days 0.046, tenure 0.040; every other input under 0.012.

**By behavior segment (test users).**

| Segment | Users | Churn rate | Share flagged | Recall | Precision |
| --- | --- | --- | --- | --- | --- |
| Occasional users | 719 | 37.3% | 82.8% | 89.9% | 40.5% |
| Steady light users | 1,034 | 12.1% | 10.2% | 23.2% | 27.6% |
| Steady heavy users | 1,822 | 13.2% | 12.2% | 31.5% | 34.2% |

The rule works well where churn is visible in usage (occasional users) and
poorly for steady users, whose churners look like everyone else this month.
For steady users, product research is a better tool than messaging.

## Limitations and monitoring

**Known limitations.**

- **The ceiling is the data, not the algorithm.** Every course family reaches
  about the same AP (0.38–0.39). Churners who are still active this month
  are invisible to any model on these features.
- **The economics are placeholders.** The threshold, and even whether
  outreach pays, depend on the save rate. The most valuable next measurement
  is the real save rate from an A/B test of the retention message.
- **Synthetic, single-snapshot data.** One month, no time ordering, no
  delayed outcomes. Performance on real or later data is unknown.
- **Data-quality flags.** About 2% of users have usage patterns almost no one
  shares, and many of their records are internally inconsistent (notebook
  10). Their scores deserve extra scrutiny.

**Monitoring signals** (all from `GET /monitoring/summary`; thresholds,
owners, and responses are in [`OPERATIONS.md`](OPERATIONS.md)):

| Signal | At launch | Investigate when |
| --- | --- | --- |
| Share of users flagged, per model version | About 26% | Outside 15–40%, or a new version differs from the previous one by more than 10 points |
| Mean churn probability | About 0.18 | Moves by more than 0.05 |
| Share of users with out-of-range inputs | About 0% (training ranges) | Above 5% |
| Calibration and recall | Test values above | Monthly, once churn labels arrive: observed rate outside the predicted band in the top risk groups |

**Rollback.** Bundles are immutable, versioned directories. To roll back,
restart the service with `--artifact` pointing at the previous bundle; the
prediction log keeps every version's predictions apart. Version 1.0.0 is the
first churn model, so its own fallback is "no automated outreach".
