# Operations and incident response

How to run, watch, and recover the churn API (`dsm-project serve-churn`),
which serves [`student-softmax-churn` 1.0.0](MODEL_CARD.md). The intended use
is a monthly batch: a PM or a scheduled job scores the month's users, reviews
the flagged ones, and sends retention messages. It is a course project run on
one machine, so the targets below are sized for that, not for a production
fleet.

## Service objectives

| Objective | Target | Measured (laptop, in-process, December 2026) |
| --- | --- | --- |
| Availability | Up for the monthly scoring run; a failed run can be repeated (scores are deterministic) | — |
| Latency | `/score` with 1,000 users under 1 s; one user under 100 ms | 11–37 ms per 1,000 users; one user about 3 ms (95th percentile 3.1 ms) |
| Startup | Under 5 s, including the bundle checks | 0.04 s |
| Completeness | Every served score is in the prediction log | Enforced: a score is returned only after it is logged (503 otherwise) |
| Model quality | Flag rate and mean probability near launch values; calibration and recall re-checked monthly once labels arrive | See the alerts below and the [model card](MODEL_CARD.md) |

## Running the service

```bash
uv run python scripts/train_churn_model.py   # build the bundle once (needs the real CSV)
uv run dsm-project serve-churn --artifact artifacts/student-softmax-churn-1.0.0 \
    --log artifacts/predictions.sqlite
```

At startup the service loads the bundle and checks its contract: model,
metadata, and segmenter files present; churn metadata fields present; the
feature list equal to the Waze feature contract; and the model file's
threshold equal to the metadata's. Any failure stops startup with a message
naming the problem (it fails closed). `GET /health` then reports:

```json
{"status": "ok", "prediction_log": "writable",
 "model": {"name": "student-softmax-churn", "version": "1.0.0", "decision_threshold": 0.25}}
```

## Logs and metrics

**Prediction log** (SQLite, `--log`). One row per scored user: request ID,
time, model name and version, the ten usage inputs and device, churn
probability, flag, segment, and the inputs outside the training range. It
never holds names, emails, or credentials; `user_id` is an arbitrary
reference supplied by the caller and should never be a personal identifier.
Read it through:

- `GET /monitoring/summary`: volume, requests, share flagged, mean
  probability, share with out-of-range inputs, segment mix, the same figures
  **per model version**, and which inputs go out of range.
- `GET /monitoring/recent?limit=N`: the latest N scores (N ≤ 500).

**Service log** (JSON lines on standard error, `dsm_project.monitoring.logging`).
One line per served request with `request_id`, `model_name`,
`artifact_version`, and `row_count`; an error line when the prediction log
cannot be written. Request bodies are never logged, and a rejected request's
error response lists only the field and the reason, not the submitted value.

**Input validation.** Requests with unknown fields, negative or non-finite
values, impossible day counts (over 31, or more driving days than active
days), more drives than sessions, an unknown device, or more than 1,000
users are rejected with 422 and nothing is logged.

## Alerts and diagnosis

Thresholds come from launch behavior on the sealed test users (about 26%
flagged, mean probability about 0.18, out-of-range inputs 0.03%).

| Alert | Signal and threshold | First check | Likely causes | Response |
| --- | --- | --- | --- | --- |
| **Flag rate shift** | Share flagged outside 15–40% for a batch, or a new version's rate more than 10 points from the previous version's (`by_model_version`) | Compare versions in `/monitoring/summary`; compare `/health` threshold with the threshold policy in `/model` | A bad release; a change in who is being scored; input drift | Bad release: roll back. Population change: confirm with the PM before acting on the flags |
| **Score drift** | Mean churn probability moves by more than 0.05 | `out_of_range_inputs` in the summary; distributions of active days, driving days, and tenure (the three main drivers) against development data | Input drift; an upstream logging change; a seasonal effect | Pause automated outreach; investigate the inputs before retraining |
| **Out-of-range inputs** | More than 5% of users with any input outside the training range | Which inputs (`out_of_range_inputs`), then `/monitoring/recent` for examples | Units changed upstream (for example miles instead of kilometers); new kinds of users | Fix the upstream data; do not trust flags for those users meanwhile |
| **Health degraded** | `/health` reports `"degraded"` (prediction log not writable); `/score` returns 503 | Disk space and permissions on the log file and its folder; another process holding the database | Full disk, read-only file system, a locked database | Restore write access (nothing was scored, so re-run the batch); do not point the service at a fresh empty log without keeping the old one |
| **Startup refused** | The service exits with a bundle error | The message names the problem (missing file, threshold mismatch, wrong features) | An incomplete copy or a hand-edited bundle | Rebuild with `scripts/train_churn_model.py`, or start the previous version |
| **Quality decay** (monthly, once labels arrive) | Recall at the threshold below 0.45 or the top risk group's observed rate outside 0.35–0.55 | Re-run the calibration table and recall from notebook 08 on the newly labeled month | Behavior change; data change | Retrain and select again under the same protocol; keep the current version until a new one is promoted |

The owner of every alert is the project maintainer (the author). For a real
deployment, the PM would own the flag-rate and quality alerts and an
engineer the health and startup alerts.

**Watching the alerts.** The Monitoring page of the Waze Retention Console
(`uv run python scripts/run_console.py`) applies the first four rules to the
live prediction log, with launch values measured on the test users (25.8%
flagged, mean probability 0.179). For the score-drift check it also compares
the three main drivers of the last 500 logged users with the development
users by population stability index (PSI, on development deciles: below 0.1
stable, 0.1 to 0.25 moderate, above 0.25 major). PSI is a diagnostic, not an
alert. The page can send two what-if batches. On the real test users,
each sent to an empty log, they behave as the table predicts. Mixed into
normal traffic their effect on the log-wide alerts is diluted, and the
drift table is what shows them first:

- *Seasonal dip* (app opens, drives, and days halved): the share flagged
  roughly doubles and the mean probability rises, so flag-rate and score
  drift fire while every input stays in range. After a typical batch of the
  same size, the alerts can stay green, but active days show a major shift
  (PSI about 0.36). That points to a change in users: confirm it with the PM
  before acting.
- *Unit bug* (kilometers logged as meters): every user is out of range and
  nearly every score goes to 1, so out-of-range fires together with flag
  rate and score drift. Out-of-range is what marks it as a data problem.

## Deployment and rollback

- **Immutable bundles.** Each version lives in its own directory
  (`artifacts/<name>-<version>/`) with `model.joblib`, `segmenter.joblib`, and
  `metadata.json`. A bundle is never edited in place; a new version is a new
  directory built by `scripts/train_churn_model.py`.
- **Promotion evidence.** A version is promoted only after selection on
  development data and one sealed-test evaluation, recorded in a notebook
  (notebook 08 for 1.0.0) and in the bundle's `test_metrics`.
- **Deploy.** Stop the service and start it with `--artifact` pointing at the
  new directory and the **same** `--log`. Check `/health` shows the new
  version and `"ok"`, then score a small batch and compare its flag rate
  with the previous version's in `by_model_version`.
- **Roll back.** Stop the service and start it with `--artifact` pointing at
  the previous directory, same `--log`. Nothing else changes: the input
  schema is identical across 1.x versions, and the log keeps each version's
  predictions apart. For 1.0.0 the fallback is "no automated outreach".
- **Compatibility.** A bundle whose feature list differs from the Waze
  feature contract is refused at startup, so a schema change requires a new
  major version and a code change together.

## Incident record

**Exercise: a bad release, December 8, 2026.** A deliberate drill against a
copy of the real 1.0.0 bundle and the 3,575 sealed test users, run before
release. It is repeatable: `uv run python scripts/incident_drill.py --real`
(or without `--real` on the constructed fixture, which CI runs on every push).

**Scenario.** A "hotfix" 1.0.1 is built by hand: the model file is edited to
flag at 0.75 instead of 0.25 (a typo for 0.25), the version is bumped, and
the metadata is otherwise copied from 1.0.0.

**Timeline.**

1. *T0.* 1.0.0 scores 2,000 users: 26.2% flagged, mean probability 0.180.
2. *T1.* 1.0.1 is deployed with the same log and scores the next 1,000
   users. `/health` reports version 1.0.1 **with threshold 0.25**, and the
   service starts without complaint.
3. *T2, detection.* The overall share flagged drops from 26.2% to 17.5%,
   which looks like a moderate shift because it mixes both versions. The
   summary listed only prediction counts per version, so isolating 1.0.1
   took a manual SQL query: **0.0% flagged** for 1.0.1, while its mean
   probability (0.179) matched 1.0.0's. Scores were fine; only the decision
   rule was broken, which the score-drift monitor cannot see.
4. *T3, mitigation.* Rollback: the service is restarted on the 1.0.0 bundle
   with the same log and scores the remaining 575 users; across all 2,575
   users it scored, 1.0.0's flag rate is 25.8%, back at the launch level.
5. *Impact.* 1,000 users scored by 1.0.1 received no flag; under the rule
   about 260 of them should have been contacted. Their scores were logged,
   so they can be re-scored with 1.0.0 and contacted.

**Hypotheses considered at T2.** (a) The population changed: rejected,
because mean probability and segment mix were unchanged. (b) Input drift:
rejected, because no inputs were out of range. (c) The decision rule
changed: confirmed by loading the 1.0.1 model file, whose threshold was 0.75
while its metadata and `/health` said 0.25.

**Other failures exercised in the same drill.** A read-only prediction log:
`/score` correctly refused with 503 and logged nothing, but `/health` still
said `"ok"`. A bundle missing its segmenter file: startup failed with a bare
`FileNotFoundError` from the loader instead of a message naming the missing
part. An out-of-range input: correctly reported.

**Follow-up actions, all done and tested** (`tests/test_churn_service.py`):

1. **The service refuses a bundle whose model threshold differs from its
   metadata**, so the identity `/health` reports is the rule actually applied.
   The hand-built 1.0.1 above can no longer start.
2. **`by_model_version` in the monitoring summary now includes the share
   flagged and mean probability**, so a new version is compared with the old
   one directly instead of through a diluted overall rate.
3. **`/health` reports `"degraded"` while the prediction log cannot be
   written**, before a scoring run fails.
4. **A missing segmenter is refused with a message naming the file.**
5. **The drill runs in CI** on the constructed fixture, so these protections
   cannot silently regress.

**Re-run after the fixes** (`--real`): the edited bundle is refused at
startup with a threshold-mismatch error; a consistent bad release (threshold
0.75 in both places) shows 0.0% flagged against 25.9% for 1.0.0 in
`by_model_version`; a read-only log turns `/health` to `"degraded"` and
recovers when restored; the incomplete bundle is refused with a clear
message; and an out-of-range input is reported.
