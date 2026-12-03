# Product contract: Waze churn risk

## Users and decisions

**Intended user.** A Waze product manager planning retention outreach (in-app
prompts or emails).

**Supported decisions.**

- Which current users to prioritize for a retention message, given an
  outreach budget or a recall target.
- Which behaviors are associated with churn risk, to inform hypotheses for
  product experiments.
- Which behavioral segments exist and how their churn rates differ
  (unsupervised task; each scored user is assigned a segment).

**Decisions it must not automate.**

- Any action that changes a user's service, price, or account.
- Claims that a behavior *causes* churn. The data are observational and
  synthetic.
- Early-warning claims. Activity and churn are measured in the same month
  (see the dataset card), so the score detects disengagement already under
  way rather than forecasting it.

## Dataset suite

| Dataset | Source and license | Observation unit | Time boundary | Target or question |
| --- | --- | --- | --- | --- |
| Waze user churn (synthetic) | Waze/Google synthetic data distributed on Kaggle; use approved by the instructor; CSV not committed | One user | One month of activity plus lifetime totals | `churned` this month; engagement segments |
| Wine recognition (verification only) | UCI via scikit-learn, CC BY 4.0 | One wine sample | None | Cultivar; used only to verify algorithms on clean data |

Details are in [`DATASET_CARD.md`](DATASET_CARD.md).

## Task-algorithm matrix

| Course family | Project task | Applicable? | Mathematical justification | Evidence |
| --- | --- | --- | --- | --- |
| Linear regression | — | Excluded | Every continuous candidate target (driving days, km driven, sessions) is a usage measurement that restates the other features, so predicting it answers no user question. The template exemplar remains as verified code. | ADR 0002 |
| Logistic regression | Churn risk | Yes | Churn falls monotonically with activity and tenure; a linear log-odds model is a transparent baseline with readable coefficients | `SoftmaxRegression`, notebook 02 |
| Nearest neighbors | Churn risk | Yes | Tests whether *similar usage* implies similar risk without a linearity assumption | `KNearestNeighborsClassifier`, notebook 02 |
| Decision trees | Churn risk | Yes | Can capture thresholds and interactions such as tenure × activity; the data turned out to be close to additive, so the tree is kept for readable rules, not promoted | `ClassificationTree`, notebook 03 |
| Ensembles | Churn risk | Yes | Bagging and boosting reduce single-tree variance. Random forest reaches AP ≈ 0.38; boosted stumps tie softmax at ≈ 0.39; deeper boosting is worse, so the signal is additive. Boosted stumps go forward to final model selection; scikit-learn's implementations serve as trusted references | `RandomForest`, `GradientBoostingBinaryClassifier`, notebook 04 |
| Support vector machines and kernels | Churn risk | Yes (linear) | Hinge loss tests a maximum-margin boundary; needs balanced class weights on imbalanced data (otherwise its optimum collapses). Kernel SVMs excluded: they scale quadratically with 10k+ users and give no probabilities | `LinearSVM`, notebook 07 |
| Neural networks | Churn risk | Yes | Hidden layers test non-linear feature combinations; with weight decay a 16-unit network ties softmax, without it larger networks overfit | `NeuralNetworkClassifier`, notebook 07 |
| Clustering | Engagement segments | Yes | k-means on log-scaled, standardized usage; three stable segments (silhouette about 0.17, bootstrap ARI about 0.97); churn used only to audit them (37% vs 13%) | `KMeans`, `UserSegmenter`, notebook 06 |
| Dimensionality reduction | Engagement segments | Yes | PCA shows three usage directions (volume, frequency, distance) and no low-dimensional shortcut (two components explain 44%); used to visualize segments | `PCA`, notebook 06 |

## Evaluation contract

- **Partition.** One stratified 75/25 split (seed 438): 10,724 development
  users and 3,575 sealed test users. The test set is scored once per
  frozen candidate set.
- **Selection.** 5-fold stratified cross-validation on development users;
  out-of-fold probabilities are retained for every candidate.
- **Ranking metric.** Average precision (baseline = churn rate, about 0.177).
- **Decision metric.** F2 at a threshold chosen on out-of-fold probabilities,
  plus precision and recall at fixed outreach budgets (top 10%, 20%, 30%).
- **Baselines.** Majority class ("always retained"); later models must beat
  the student softmax model (development AP about 0.39).
- **Uncertainty.** Bootstrap intervals on test metrics.
- **Slices.** Recall by activity level and by tenure; device checked for
  disparity.
- **Selection rule.** Highest development AP; differences under 0.005 are
  ties, broken toward the simpler model.

## System interfaces

| Interface | Current state |
| --- | --- |
| Data boundary | `WazeChurnAdapter` (`configs/waze.toml`), checksum-verified |
| Training | `scripts/train_churn_model.py` (fits on development users, scores the sealed test set once) |
| Artifact | `artifacts/student-softmax-churn-1.0.0/`: model, behavior segmenter, and metadata (threshold policy, test metrics, data checksum, source revision, training input ranges) |
| API | `dsm-project serve-churn`: `POST /score` validates up to 1,000 users' usage and returns churn probability, outreach flag, segment, and out-of-range inputs, with model name and version; `GET /health`, `GET /model` |
| Monitoring | Every score is written to a SQLite prediction log before it is returned (`artifacts/predictions.sqlite`); `GET /monitoring/summary` (volume, flag rate, segment mix, model versions, out-of-range inputs) and `GET /monitoring/recent` |
| Rollback | Previous artifact version (planned with promotion) |

## Responsible-use boundary

- Scores are risk *rankings* for prioritizing outreach, reviewed by a person;
  they are not judgments about individual users.
- The data are synthetic. Nothing here is evidence about real Waze users.
- No personal identifiers are used; the user ID is an arbitrary row number.
  The API's optional `user_id` is an arbitrary reference echoed back and
  logged; callers must not send names, emails, or other personal data. The
  prediction log holds usage measurements and scores only.
- Device type shows no churn difference and is retained only as a feature;
  model behavior by device will be checked before promotion.
- A good test score does not show that outreach *reduces* churn. That needs
  an experiment such as an A/B test.
