"""Churn-risk API, scorer, and SQLite prediction log."""

import json
import shutil
import sqlite3
import stat
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from dsm_project.artifacts import save_bundle
from dsm_project.churn_model import (
    MODEL_NAME,
    MODEL_VERSION,
    load_churn_scorer,
    train_churn_model,
)
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.waze import FEATURE_COLUMNS, USAGE_COLUMNS, features_from_usage
from dsm_project.experiments import fit_supervised_candidate
from dsm_project.monitoring import LoggedPrediction, PredictionLog
from dsm_project.segments import THREE_SEGMENT_NAMES
from dsm_project.service import create_churn_app

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "configs/waze_fixture.toml"


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory) -> Path:
    return train_churn_model(FIXTURE, tmp_path_factory.mktemp("churn") / "bundle")


@pytest.fixture(scope="module")
def users() -> list[dict]:
    observations = load_project_dataset(load_config(FIXTURE)).observations
    columns = [*USAGE_COLUMNS, "device"]
    records = observations.loc[:7, columns].to_dict(orient="records")
    return [
        {"user_id": f"ref-{i}", **{k: _plain(v) for k, v in r.items()}}
        for i, r in enumerate(records)
    ]


def _plain(value):
    return value.item() if hasattr(value, "item") else value


@pytest.fixture
def client(bundle_dir, tmp_path) -> TestClient:
    return TestClient(create_churn_app(bundle_dir, tmp_path / "log.sqlite"))


def test_health_and_model_report_identity(client) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["prediction_log"] == "writable"
    assert health["model"] == {
        "name": MODEL_NAME,
        "version": MODEL_VERSION,
        "decision_threshold": pytest.approx(0.25),
    }
    metadata = client.get("/model").json()
    assert metadata["model_version"] == MODEL_VERSION
    assert set(metadata["segmenter"]["segments"]) == set(THREE_SEGMENT_NAMES)
    assert set(metadata["input_ranges"]) == set(USAGE_COLUMNS)


def test_scores_match_the_saved_model_directly(client, bundle_dir, users) -> None:
    response = client.post("/score", json={"users": users})
    assert response.status_code == 200
    body = response.json()
    scorer = load_churn_scorer(bundle_dir)
    usage = pd.DataFrame(users)
    features = features_from_usage(usage)
    expected = scorer.estimator.predict_proba(features)[:, 1]

    results = body["results"]
    assert [r["user_id"] for r in results] == [u["user_id"] for u in users]
    np.testing.assert_allclose([r["churn_probability"] for r in results], expected)
    assert [r["flagged_for_outreach"] for r in results] == list(expected >= 0.25)
    assert [r["segment"] for r in results] == list(scorer.segmenter.predict(usage))
    assert body["model"]["version"] == MODEL_VERSION


def test_every_score_is_logged_with_its_request(client, users) -> None:
    first = client.post("/score", json={"users": users[:3]}).json()
    second = client.post("/score", json={"users": users[3:5]}).json()

    summary = client.get("/monitoring/summary").json()
    assert summary["predictions"] == 5
    assert summary["requests"] == 2
    flagged = [r["flagged_for_outreach"] for r in first["results"] + second["results"]]
    assert summary["share_flagged"] == pytest.approx(np.mean(flagged))
    [version] = summary["by_model_version"]
    assert version["model_version"] == MODEL_VERSION
    assert version["predictions"] == 5
    assert version["share_flagged"] == pytest.approx(np.mean(flagged))

    recent = client.get("/monitoring/recent", params={"limit": 2}).json()
    assert [entry["request_id"] for entry in recent] == [second["request_id"]] * 2
    assert recent[0]["user_id"] == users[4]["user_id"]
    assert recent[0]["features"]["sessions"] == users[4]["sessions"]
    assert recent[0]["churn_probability"] == pytest.approx(
        second["results"][1]["churn_probability"]
    )


def test_inputs_outside_training_range_are_reported(client, bundle_dir, users) -> None:
    ranges = load_churn_scorer(bundle_dir).metadata["input_ranges"]
    unusual = {
        **users[0],
        "total_navigations_fav1": ranges["total_navigations_fav1"][1] + 1,
    }
    result = client.post("/score", json={"users": [unusual, users[1]]}).json()

    assert result["results"][0]["out_of_range"] == ["total_navigations_fav1"]
    summary = client.get("/monitoring/summary").json()
    assert summary["share_with_out_of_range_inputs"] == pytest.approx(0.5)
    assert summary["out_of_range_inputs"] == [
        {"feature": "total_navigations_fav1", "predictions": 1}
    ]


@pytest.mark.parametrize(
    ("change", "reason"),
    [
        ({"sessions": -1}, "negative count"),
        ({"activity_days": 32, "driving_days": 0}, "more days than a month"),
        ({"activity_days": 2, "driving_days": 3}, "driving_days > activity_days"),
        ({"sessions": 1, "drives": 2}, "drives > sessions"),
        ({"device": "BlackBerry"}, "unknown device"),
        ({"sessions": 2.5}, "fractional count"),
        ({"email": "a@b.c"}, "unexpected field"),
        ({"user_id": "x" * 65}, "reference too long"),
    ],
)
def test_invalid_users_are_rejected_and_not_logged(client, users, change, reason):
    response = client.post("/score", json={"users": [{**users[0], **change}]})
    assert response.status_code == 422, reason
    assert client.get("/monitoring/summary").json()["predictions"] == 0


def test_missing_field_empty_batch_oversized_batch_and_infinity(client, users):
    incomplete = {k: v for k, v in users[0].items() if k != "drives"}
    assert client.post("/score", json={"users": [incomplete]}).status_code == 422
    assert client.post("/score", json={"users": []}).status_code == 422
    assert client.post("/score", json={"users": users[:1] * 1001}).status_code == 422
    infinite = json.dumps({"users": [users[0]]}).replace(
        f'"driven_km_drives": {json.dumps(users[0]["driven_km_drives"])}',
        '"driven_km_drives": Infinity',
    )
    assert "Infinity" in infinite
    response = client.post(
        "/score", content=infinite, headers={"content-type": "application/json"}
    )
    assert response.status_code == 422
    (problem,) = response.json()["detail"]
    assert problem["loc"] == ["body", "users", 0, "driven_km_drives"]
    assert "input" not in problem  # submitted values are not echoed back
    assert client.get("/monitoring/summary").json()["predictions"] == 0


def test_score_fails_rather_than_serving_unlogged_predictions(
    client, users, monkeypatch
) -> None:
    def broken(self, predictions):
        raise sqlite3.OperationalError("disk I/O error")

    monkeypatch.setattr(PredictionLog, "record", broken)
    response = client.post("/score", json={"users": users[:2]})
    assert response.status_code == 503
    assert "results" not in response.json()


def test_recent_limit_is_bounded(client) -> None:
    assert client.get("/monitoring/recent", params={"limit": 0}).status_code == 422
    assert client.get("/monitoring/recent", params={"limit": 501}).status_code == 422


def test_prediction_log_round_trip_and_empty_summary(tmp_path) -> None:
    log = PredictionLog(tmp_path / "nested" / "log.sqlite")
    empty = log.summary()
    assert empty["predictions"] == 0
    assert empty["share_flagged"] is None
    assert empty["by_segment"] == []

    entries = [
        LoggedPrediction(
            request_id="r1",
            scored_at=f"2026-12-01T00:00:0{i}+00:00",
            model_name=MODEL_NAME,
            model_version=MODEL_VERSION,
            user_id=None,
            features={"sessions": i},
            churn_probability=p,
            flagged=p >= 0.25,
            segment=segment,
            out_of_range=[],
        )
        for i, (p, segment) in enumerate(
            [
                (0.1, "Steady light users"),
                (0.6, "Occasional users"),
                (0.3, "Occasional users"),
            ]
        )
    ]
    log.record(entries)

    assert log.recent(3) == entries[::-1]
    summary = log.summary()
    assert summary["predictions"] == 3
    assert summary["share_flagged"] == pytest.approx(2 / 3)
    assert summary["mean_churn_probability"] == pytest.approx(1 / 3)
    assert summary["by_segment"] == [
        {"segment": "Occasional users", "users": 2, "share_flagged": 1.0},
        {"segment": "Steady light users", "users": 1, "share_flagged": 0.0},
    ]
    assert summary["by_model_version"] == [
        {
            "model_version": MODEL_VERSION,
            "predictions": 3,
            "share_flagged": pytest.approx(2 / 3),
            "mean_churn_probability": pytest.approx(1 / 3),
        }
    ]
    with pytest.raises(ValueError, match="positive"):
        log.recent(0)


def test_features_from_usage_matches_training_encoding() -> None:
    observations = load_project_dataset(load_config(FIXTURE)).observations
    rebuilt = features_from_usage(observations)
    np.testing.assert_array_equal(
        rebuilt.to_numpy(), observations.loc[:, FEATURE_COLUMNS].to_numpy(dtype=float)
    )
    with pytest.raises(ValueError, match="Unknown devices"):
        features_from_usage(observations.assign(device="Pager"))
    with pytest.raises(ValueError, match="missing"):
        features_from_usage(observations.drop(columns="device"))


def test_scorer_rejects_bundles_that_are_not_churn_models(tmp_path) -> None:
    config = load_config("configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset, config, task_name="classification", model_name="logistic_regression"
    )
    directory = save_bundle(result, dataset, config, tmp_path / "other")
    with pytest.raises(ValueError, match="Not a churn model bundle"):
        load_churn_scorer(directory)


# --------------------------------------------------------------------------
# Failures found in the incident drill (docs/OPERATIONS.md)
# --------------------------------------------------------------------------


def test_bundle_whose_threshold_disagrees_with_its_metadata_is_refused(
    bundle_dir, tmp_path
) -> None:
    # The drill's bad release: estimator edited to 0.75, metadata still 0.25.
    edited = shutil.copytree(bundle_dir, tmp_path / "edited")
    estimator = joblib.load(edited / "model.joblib")
    estimator.set_params(threshold=0.75)
    joblib.dump(estimator, edited / "model.joblib")
    with pytest.raises(ValueError, match="threshold mismatch"):
        load_churn_scorer(edited)
    with pytest.raises(ValueError, match="threshold mismatch"):
        create_churn_app(edited, tmp_path / "log.sqlite")


def test_bundle_without_its_segmenter_is_refused_clearly(bundle_dir, tmp_path) -> None:
    incomplete = shutil.copytree(bundle_dir, tmp_path / "incomplete")
    (incomplete / "segmenter.joblib").unlink()
    with pytest.raises(FileNotFoundError, match="segmenter file"):
        load_churn_scorer(incomplete)


def test_health_reports_degraded_while_the_log_cannot_be_written(
    bundle_dir, users, tmp_path
) -> None:
    log_path = tmp_path / "log.sqlite"
    client = TestClient(create_churn_app(bundle_dir, log_path))
    log_path.chmod(stat.S_IRUSR)  # the log file becomes read-only
    try:
        health = client.get("/health").json()
        assert health["status"] == "degraded"
        assert health["prediction_log"] == "unavailable"
        assert client.post("/score", json={"users": users[:2]}).status_code == 503
    finally:
        log_path.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert client.get("/health").json()["status"] == "ok"
    assert client.post("/score", json={"users": users[:2]}).status_code == 200


def test_summary_separates_a_new_version_from_the_old_one(tmp_path) -> None:
    log = PredictionLog(tmp_path / "log.sqlite")

    def entry(version: str, probability: float, threshold: float) -> LoggedPrediction:
        return LoggedPrediction(
            request_id=version,
            scored_at="2026-12-08T00:00:00+00:00",
            model_name=MODEL_NAME,
            model_version=version,
            user_id=None,
            features={},
            churn_probability=probability,
            flagged=probability >= threshold,
            segment="Occasional users",
            out_of_range=[],
        )

    log.record([entry("1.0.0", p, 0.25) for p in (0.1, 0.3, 0.5, 0.7)])
    log.record([entry("1.0.1", p, 0.75) for p in (0.1, 0.3, 0.5, 0.7)])
    versions = {row["model_version"]: row for row in log.summary()["by_model_version"]}
    assert versions["1.0.0"]["share_flagged"] == pytest.approx(0.75)
    assert versions["1.0.1"]["share_flagged"] == pytest.approx(0.0)
    # Same scores, so only the flag rate reveals the bad threshold.
    assert versions["1.0.0"]["mean_churn_probability"] == pytest.approx(
        versions["1.0.1"]["mean_churn_probability"]
    )
