"""Waze Retention Console: its support module and every page of the app.

The module tests check each calculation against an independent definition.
The app tests render all six pages with Streamlit's ``AppTest`` on a bundle
trained from the fixture, once with the churn API offline and once against a
live API on a local port, so the full app runs in CI without the Waze data.
"""

import json
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import uvicorn
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

from dsm_project.churn_model import DEFAULT_ECONOMICS, MODEL_VERSION, train_churn_model
from dsm_project.console.context import (
    ConsolePaths,
    ConsoleSetupError,
    churn_rate,
    load_console_data,
    usage_of,
)
from dsm_project.console.evidence import holdout_performance, load_model_evidence
from dsm_project.console.explain import (
    FEATURE_LABELS,
    baseline_probability,
    churn_contributions,
    explain_user,
)
from dsm_project.console.monitoring import (
    SCENARIOS,
    ApiUnavailableError,
    ChurnApi,
    drift_table,
    evaluate_alerts,
    logged_usage,
    population_stability,
    simulate_batch,
    usage_records,
)
from dsm_project.console.planner import (
    contact_list,
    plan_by_segment,
    plan_outreach,
    planned_value,
    value_curve,
)
from dsm_project.console.segment_map import (
    build_segment_map,
    segment_summary,
    unusual_summary,
)
from dsm_project.data.waze import FEATURE_COLUMNS, USAGE_COLUMNS
from dsm_project.evaluation import OutreachEconomics
from dsm_project.service import create_churn_app

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "configs/waze_fixture.toml"
EVIDENCE = ROOT / "reports/model_evidence.json"
APP = ROOT / "app/main.py"
PAGES = {
    "views/overview.py": "Waze Retention Console",
    "views/planner.py": "Outreach Planner",
    "views/segments.py": "Behavior Segments",
    "views/lookup.py": "User Lookup",
    "views/evidence.py": "Model Evidence",
    "views/monitoring.py": "Monitoring",
}


@pytest.fixture(scope="module")
def bundle_dir(tmp_path_factory) -> Path:
    return train_churn_model(FIXTURE, tmp_path_factory.mktemp("console") / "bundle")


@pytest.fixture(scope="module")
def loaded(bundle_dir):
    return load_console_data(FIXTURE, bundle_dir)


# --- Loading -------------------------------------------------------------


def test_loading_scores_every_test_user_with_the_bundle(loaded) -> None:
    test = loaded.test
    assert len(loaded.development) + len(test) == len(loaded.all_users)
    assert set(loaded.development["ID"]).isdisjoint(test["ID"])
    direct = loaded.scorer.score(usage_of(test))
    np.testing.assert_allclose(test["churn_probability"], direct["churn_probability"])
    assert loaded.launch_share_flagged == pytest.approx(
        test["flagged_for_outreach"].mean()
    )
    assert loaded.launch_mean_probability == pytest.approx(
        test["churn_probability"].mean()
    )
    assert churn_rate(test) == pytest.approx(test["churned"].mean())


def test_missing_inputs_explain_how_to_fix_them(tmp_path, bundle_dir) -> None:
    with pytest.raises(ConsoleSetupError) as missing_bundle:
        load_console_data(FIXTURE, tmp_path / "no-bundle")
    assert "train_churn_model.py" in missing_bundle.value.fix
    config = tmp_path / "config.toml"
    config.write_text(
        FIXTURE.read_text().replace("data/fixtures/waze_fixture.csv", "nowhere.csv")
    )
    with pytest.raises(ConsoleSetupError) as missing_data:
        load_console_data(config, bundle_dir)
    assert "data/README.md" in missing_data.value.fix


def test_paths_come_from_the_environment(monkeypatch, tmp_path) -> None:
    default = ConsolePaths.from_environment(root=tmp_path)
    assert default.config == tmp_path / "configs/waze.toml"
    assert default.api_url == "http://127.0.0.1:8000"
    monkeypatch.setenv("DSM_CONSOLE_CONFIG", str(FIXTURE))
    monkeypatch.setenv("DSM_API_URL", "http://example.test:9000")
    custom = ConsolePaths.from_environment(root=tmp_path)
    assert custom.config == FIXTURE
    assert custom.api_url == "http://example.test:9000"


# --- Outreach planner -----------------------------------------------------


def test_planned_value_matches_its_definition() -> None:
    probabilities = np.array([0.05, 0.2, 0.3, 0.6, 0.9])
    economics = OutreachEconomics(
        cost_per_contact=1, value_per_saved_user=10, save_rate=0.5
    )
    contacted = probabilities[probabilities >= 0.3]
    expected = np.sum(contacted * 0.5 * 10 - 1) / probabilities.size
    assert planned_value(probabilities, 0.3, economics) == pytest.approx(expected)
    with pytest.raises(ValueError):
        planned_value([0.2, 1.5], 0.3, economics)


def test_break_even_plan_contacts_exactly_the_users_worth_contacting() -> None:
    rng = np.random.default_rng(0)
    probabilities = rng.uniform(size=500)
    plan = plan_outreach(probabilities, DEFAULT_ECONOMICS)
    assert plan.threshold == pytest.approx(0.25)
    assert plan.contacts == int(np.sum(probabilities >= 0.25))
    # Every contacted user has non-negative expected value, and every other
    # threshold on a fine grid plans no more value than break-even.
    grid = np.linspace(0, 1, 201)
    best = max(planned_value(probabilities, t, DEFAULT_ECONOMICS) for t in grid)
    assert plan.planned_value_per_user == pytest.approx(best, abs=1e-3)
    assert plan.realized_value_per_user is None and plan.recall is None


def test_realized_value_precision_and_recall_use_the_outcomes() -> None:
    probabilities = np.array([0.9, 0.7, 0.4, 0.3, 0.1, 0.05])
    observed = np.array([1, 0, 1, 0, 1, 0])
    plan = plan_outreach(probabilities, DEFAULT_ECONOMICS, observed=observed)
    assert plan.contacts == 4
    assert plan.precision == pytest.approx(2 / 4)
    assert plan.recall == pytest.approx(2 / 3)
    gain = 2 * DEFAULT_ECONOMICS.save_rate * DEFAULT_ECONOMICS.value_per_saved_user
    assert plan.realized_value_per_user == pytest.approx(
        (gain - 4 * DEFAULT_ECONOMICS.cost_per_contact) / 6
    )
    with pytest.raises(ValueError):
        plan_outreach(probabilities, DEFAULT_ECONOMICS, observed=observed[:3])


def test_value_curve_agrees_with_single_plans(loaded) -> None:
    probability = loaded.test["churn_probability"]
    observed = loaded.test["churned"]
    curve = value_curve(probability, observed, DEFAULT_ECONOMICS, [0.1, 0.25, 0.5])
    assert list(curve["threshold"]) == [0.1, 0.25, 0.5]
    plan = plan_outreach(probability, DEFAULT_ECONOMICS, observed=observed)
    row = curve.loc[curve["threshold"] == 0.25].iloc[0]
    assert row["planned value per user"] == pytest.approx(plan.planned_value_per_user)
    assert row["realized value per user"] == pytest.approx(plan.realized_value_per_user)
    assert curve["share contacted"].is_monotonic_decreasing


def test_segment_breakdown_and_contact_list(loaded) -> None:
    test = loaded.test
    plan = plan_outreach(
        test["churn_probability"], DEFAULT_ECONOMICS, observed=test["churned"]
    )
    table = plan_by_segment(test, plan)
    assert table["users"].sum() == len(test)
    assert (table["users"] * table["share contacted"]).sum() == pytest.approx(
        plan.contacts
    )
    assert (table["users"] * table["planned value per user"]).sum() == pytest.approx(
        len(test) * plan.planned_value_per_user
    )
    listing = contact_list(test, plan)
    assert len(listing) == plan.contacts
    assert list(listing.columns) == [
        "user_id",
        "churn_probability",
        "segment",
        "expected_value",
    ]
    assert "churned" not in listing.columns
    assert listing["churn_probability"].is_monotonic_decreasing
    with pytest.raises(ValueError):
        plan_by_segment(test.iloc[:-1], plan)


# --- Explanations ---------------------------------------------------------


def test_contributions_reproduce_the_model_exactly(loaded) -> None:
    usage = usage_of(loaded.test)
    parts = churn_contributions(loaded.scorer, usage)
    assert list(parts.columns) == [*FEATURE_COLUMNS, "baseline", "log_odds"]
    rebuilt = parts[list(FEATURE_COLUMNS)].sum(axis=1) + parts["baseline"]
    np.testing.assert_allclose(rebuilt, parts["log_odds"])
    probability = 1 / (1 + np.exp(-parts["log_odds"]))
    np.testing.assert_allclose(probability, loaded.test["churn_probability"], atol=1e-9)
    # The baseline is an average user: every standardized feature at zero.
    intercept = parts["baseline"].iloc[0]
    assert baseline_probability(loaded.scorer) == pytest.approx(
        1 / (1 + np.exp(-intercept))
    )


def test_explain_user_orders_readable_features_by_impact(loaded) -> None:
    table = explain_user(loaded.scorer, usage_of(loaded.test.iloc[[0]]))
    assert set(table["feature"]) == set(FEATURE_LABELS.values())
    assert table["contribution"].abs().is_monotonic_decreasing
    with pytest.raises(ValueError):
        explain_user(loaded.scorer, usage_of(loaded.test.iloc[:2]))


# --- Segments and unusual users ------------------------------------------


def test_segment_map_places_every_test_user(loaded) -> None:
    mapped = build_segment_map(loaded.scorer.segmenter, loaded.development, loaded.test)
    points = mapped.points
    assert len(points) == len(loaded.test)
    assert {"pc1", "pc2", "segment", "unusual"} <= set(points.columns)
    assert 0 < sum(mapped.explained_variance_ratio) <= 1
    assert 0 <= mapped.development_unusual_share <= 1
    # The axes point toward more use: app opens on PC1, active days on PC2.
    for axis, column in (("pc1", "sessions"), ("pc2", "activity_days")):
        assert np.corrcoef(points[axis], np.log1p(loaded.test[column]))[0, 1] > 0
    summary = unusual_summary(points)
    assert summary["users"].sum() == len(loaded.test)


def test_segment_summary_shares_add_up(loaded) -> None:
    summary = segment_summary(loaded.test)
    assert summary["users"].sum() == len(loaded.test)
    assert summary["share of users"].sum() == pytest.approx(1)
    assert summary["share of all churners"].sum() == pytest.approx(1)


# --- Model evidence -------------------------------------------------------


def test_committed_model_evidence_loads_and_matches_the_notebooks() -> None:
    evidence = load_model_evidence(EVIDENCE)
    families = evidence.families
    assert families.index[0] == "Softmax regression"
    assert families.loc["Softmax regression", "mean_ap"] == pytest.approx(
        0.3915, abs=5e-4
    )
    per_family = evidence.fold_ap.groupby("family")["ap"]
    assert set(per_family.size()) == {15}
    np.testing.assert_allclose(
        per_family.mean().loc[families.index].to_numpy(),
        families["mean_ap"].to_numpy(),
        atol=1e-6,
    )
    assert evidence.baseline_ap == pytest.approx(0.1774, abs=5e-4)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda d: d.update(schema_version=2), "schema"),
        (lambda d: d["families"][0].pop("fold_ap"), "missing"),
        (lambda d: d["families"].reverse(), "softmax"),
    ],
)
def test_malformed_model_evidence_is_rejected(tmp_path, change, message) -> None:
    document = json.loads(EVIDENCE.read_text())
    change(document)
    path = tmp_path / "evidence.json"
    path.write_text(json.dumps(document))
    with pytest.raises(ValueError, match=message):
        load_model_evidence(path)


def test_holdout_performance_matches_the_bundle_metadata(loaded) -> None:
    performance = holdout_performance(loaded.test, loaded.scorer.decision_threshold)
    recorded = loaded.scorer.metadata["test_metrics"]
    for name in ("average_precision", "precision_at_threshold", "recall_at_threshold"):
        assert performance.metrics[name] == pytest.approx(recorded[name])
        assert isinstance(performance.metrics[name], float)
    assert int(performance.confusion.to_numpy().sum()) == len(loaded.test)
    churned = performance.confusion.loc["Churned"].sum()
    assert churned == loaded.test["churned"].sum()


# --- Monitoring -----------------------------------------------------------


def test_usage_records_are_valid_score_requests(loaded, bundle_dir, tmp_path) -> None:
    records = usage_records(loaded.test.head(5))
    assert [r["user_id"] for r in records] == [str(i) for i in loaded.test["ID"][:5]]
    assert all(isinstance(r["sessions"], int) for r in records)
    client = TestClient(create_churn_app(bundle_dir, tmp_path / "log.sqlite"))
    api = ChurnApi("http://testserver", client=client)
    assert api.is_available()
    body = api.score(records)
    np.testing.assert_allclose(
        [r["churn_probability"] for r in body["results"]],
        loaded.test["churn_probability"].head(5),
    )
    assert api.summary()["predictions"] == 5
    assert len(api.recent()) == 5
    assert api.model()["model_version"] == MODEL_VERSION
    with pytest.raises(ApiUnavailableError):
        api.score([{"user_id": "bad"}])


def test_unreachable_api_is_reported_not_raised_raw() -> None:
    api = ChurnApi("http://127.0.0.1:1", timeout=0.5)
    assert not api.is_available()
    with pytest.raises(ApiUnavailableError, match="not reachable"):
        api.health()


def test_scenarios_alter_only_what_they_describe(loaded) -> None:
    typical = simulate_batch(loaded.test, 20, SCENARIOS[0], seed=1)
    dip = simulate_batch(loaded.test, 20, SCENARIOS[1], seed=1)
    meters = simulate_batch(loaded.test, 20, SCENARIOS[2], seed=1)
    assert list(typical["ID"]) == list(dip["ID"]) == list(meters["ID"])
    assert (dip["activity_days"] == typical["activity_days"] // 2).all()
    assert (dip["driven_km_drives"] == typical["driven_km_drives"]).all()
    np.testing.assert_allclose(
        meters["driven_km_drives"], typical["driven_km_drives"] * 1000
    )
    assert (meters["activity_days"] == typical["activity_days"]).all()
    # A unit bug lands far outside the training range for every user.
    assert loaded.scorer.score(usage_of(meters))["out_of_range"].map(bool).all()
    assert len(simulate_batch(loaded.test, 1000, SCENARIOS[0])) == len(loaded.test)
    with pytest.raises(ValueError):
        simulate_batch(loaded.test, 10, "no such scenario")
    with pytest.raises(ValueError):
        simulate_batch(loaded.test, 0, SCENARIOS[0])


def _summary(share, mean, outside, versions=(("1.0.0", None),)) -> dict:
    return {
        "predictions": 100,
        "share_flagged": share,
        "mean_churn_probability": mean,
        "share_with_out_of_range_inputs": outside,
        "by_model_version": [
            {"model_version": v, "share_flagged": share if s is None else s}
            for v, s in versions
        ],
    }


def test_alerts_follow_the_operations_rules() -> None:
    launch = {"launch_share_flagged": 0.26, "launch_mean_probability": 0.18}
    healthy = {"status": "ok", "prediction_log": "writable"}
    calm = evaluate_alerts(_summary(0.25, 0.19, 0.01), healthy, **launch)
    assert [a.name for a in calm] == [
        "Health degraded",
        "Flag rate shift",
        "Version comparison",
        "Score drift",
        "Out-of-range inputs",
    ]
    assert {a.status for a in calm} == {"ok"}
    status = {
        a.name: a.status
        for a in evaluate_alerts(_summary(0.45, 0.25, 0.06), None, **launch)
    }
    assert status == {
        "Health degraded": "alert",
        "Flag rate shift": "alert",
        "Version comparison": "ok",
        "Score drift": "alert",
        "Out-of-range inputs": "alert",
    }
    versions = (("1.0.0", 0.26), ("1.1.0", 0.40))
    two = evaluate_alerts(_summary(0.30, 0.18, 0.0, versions), healthy, **launch)
    assert two[2].status == "alert"
    empty = evaluate_alerts({"predictions": 0}, healthy, **launch)
    assert [a.status for a in empty[1:]] == ["no data"] * 4


def test_population_stability_is_zero_for_the_same_sample_and_grows_with_shift() -> (
    None
):
    rng = np.random.default_rng(0)
    reference = rng.normal(size=5000)
    assert population_stability(reference, reference) == pytest.approx(0, abs=1e-12)
    small = population_stability(reference, rng.normal(0.1, 1, 5000))
    large = population_stability(reference, rng.normal(1.0, 1, 5000))
    assert small < 0.1 < 0.25 < large
    with pytest.raises(ValueError):
        population_stability(reference, np.array([]))


def test_drift_table_reads_logged_inputs(loaded) -> None:
    recent = [{"features": record} for record in usage_records(loaded.test)]
    logged = logged_usage(recent)
    assert set(USAGE_COLUMNS) <= set(logged.columns)
    table = drift_table(loaded.development, logged)
    assert list(table.index) == [
        "activity_days",
        "driving_days",
        "n_days_after_onboarding",
    ]
    assert set(table["reading"]) <= {"stable", "moderate shift", "major shift"}


# --- The app, page by page -----------------------------------------------


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


@pytest.fixture
def console_env(monkeypatch, bundle_dir) -> None:
    monkeypatch.setenv("DSM_CONSOLE_CONFIG", str(FIXTURE))
    monkeypatch.setenv("DSM_CONSOLE_ARTIFACT", str(bundle_dir))
    monkeypatch.setenv("DSM_CONSOLE_EVIDENCE", str(EVIDENCE))
    monkeypatch.setenv("DSM_API_URL", "http://127.0.0.1:1")


@pytest.fixture
def live_api(monkeypatch, bundle_dir, tmp_path, console_env):
    port = _free_port()
    app = create_churn_app(bundle_dir, tmp_path / "log.sqlite")
    server = uvicorn.Server(
        uvicorn.Config(app, host="127.0.0.1", port=port, log_level="warning")
    )
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()
    url = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while not ChurnApi(url, timeout=1).is_available():
        if time.monotonic() > deadline:
            raise RuntimeError("the test API did not start")
        time.sleep(0.1)
    monkeypatch.setenv("DSM_API_URL", url)
    yield ChurnApi(url)
    server.should_exit = True
    thread.join(timeout=10)


def _clean(at: AppTest, page: str) -> None:
    assert not at.exception, f"{page}: {[e.value for e in at.exception]}"
    assert not at.error, f"{page}: {[e.value for e in at.error]}"


@pytest.mark.parametrize(("page", "title"), PAGES.items())
def test_every_page_renders_on_the_fixture(console_env, page, title) -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.switch_page(page).run()
    _clean(at, page)
    assert any(title in block.value for block in at.markdown)
    # Monitoring stops after its offline warning (tested below); the other
    # pages must render their full content.
    assert page == "views/monitoring.py" or len(at.markdown) > 5


def test_monitoring_asks_for_the_api_when_it_is_offline(console_env) -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.switch_page("views/monitoring.py").run()
    _clean(at, "monitoring")
    assert any("serve-churn" in w.value or "API" in w.value for w in at.warning)


def test_lookup_scores_locally_without_the_api(console_env) -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.switch_page("views/lookup.py").run()
    _clean(at, "lookup")
    assert any("local model" in c.value for c in at.caption)


def test_lookup_logs_one_request_per_user_through_the_api(live_api) -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.switch_page("views/lookup.py").run()
    _clean(at, "lookup")
    assert any("churn API" in c.value for c in at.caption)
    at.run()  # a rerun of the same user must not log it again
    assert live_api.summary()["requests"] == 1


def test_monitoring_batches_raise_the_right_alerts(live_api) -> None:
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    at.switch_page("views/monitoring.py").run()
    _clean(at, "monitoring")
    at.selectbox[0].set_value(SCENARIOS[2])
    at.button[0].click().run()
    _clean(at, "monitoring after a batch")
    summary = live_api.summary()
    assert summary["predictions"] > 0
    assert summary["share_with_out_of_range_inputs"] == pytest.approx(1)
    alerts = pd.DataFrame(at.dataframe[0].value)
    status = dict(zip(alerts["alert"], alerts["status"], strict=True))
    assert "alert" in status["Out-of-range inputs"]
    assert "ok" in status["Health degraded"]
