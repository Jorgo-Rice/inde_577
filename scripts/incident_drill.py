"""Rehearse the churn API's failure modes and check each is caught.

Run from the repository root:

    uv run python scripts/incident_drill.py          # constructed fixture
    uv run python scripts/incident_drill.py --real   # promoted bundle, real users

Every scenario runs on copies in a temporary directory; the real bundle and
the real prediction log are never touched. The drill is the one recorded in
docs/OPERATIONS.md ("Incident record"); each scenario asserts the behavior
the operations plan promises, so a regression makes the drill fail.

1. A bad release whose files disagree (threshold edited in the model file
   only) is refused at startup.
2. A bad release that is internally consistent (threshold 0.75 everywhere)
   is detected by the per-version flag rate, and rolling back restores it.
3. The prediction log becomes read-only: /health reports "degraded",
   /score refuses with 503, and both recover when the log is restored.
4. A bundle missing its segmenter file is refused with a clear message.
5. An input outside the training range is reported in the response and in
   the monitoring summary.
"""

from __future__ import annotations

import argparse
import json
import shutil
import stat
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import joblib
from fastapi.testclient import TestClient

from dsm_project.churn_model import train_churn_model
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.waze import USAGE_COLUMNS
from dsm_project.service import create_churn_app

ROOT = Path(__file__).parents[1]
REAL_BUNDLE = ROOT / "artifacts/student-softmax-churn-1.0.0"


def _users(config_path: Path, limit: int) -> list[dict[str, Any]]:
    observations = load_project_dataset(load_config(config_path)).observations
    records = observations.loc[: limit - 1, [*USAGE_COLUMNS, "device"]]
    return [
        {
            "user_id": f"drill-{i}",
            **{k: v.item() if hasattr(v, "item") else v for k, v in r.items()},
        }
        for i, r in enumerate(records.to_dict(orient="records"))
    ]


def _release(
    source: Path, target: Path, version: str, threshold: float, *, update_metadata: bool
) -> Path:
    """Copy a bundle as a new version with a different decision threshold."""

    shutil.copytree(source, target)
    estimator = joblib.load(target / "model.joblib")
    estimator.set_params(threshold=threshold)
    joblib.dump(estimator, target / "model.joblib")
    metadata = json.loads((target / "metadata.json").read_text())
    metadata["model_version"] = version
    if update_metadata:
        metadata["decision_threshold"] = threshold
    (target / "metadata.json").write_text(json.dumps(metadata, indent=2))
    return target


def _score(client: TestClient, users: list[dict[str, Any]]) -> None:
    for start in range(0, len(users), 1000):
        client.post("/score", json={"users": users[start : start + 1000]})


def run_drill(good: Path, users: list[dict[str, Any]], workspace: Path) -> None:
    """Run the five scenarios against copies of ``good``; raise on any failure."""

    log = workspace / "predictions.sqlite"
    half = len(users) // 2

    # 1. Files that disagree are refused before serving anything.
    edited = _release(
        good, workspace / "edited-1.0.1", "1.0.1", 0.75, update_metadata=False
    )
    try:
        create_churn_app(edited, workspace / "unused.sqlite")
    except ValueError as error:
        assert "threshold mismatch" in str(error)
        print("1. edited model file   -> refused at startup:", error)
    else:
        raise AssertionError("a bundle with disagreeing thresholds was served")

    # 2. A consistent bad release is caught by the per-version flag rate.
    _score(TestClient(create_churn_app(good, log)), users[:half])
    bad = _release(good, workspace / "bad-1.0.1", "1.0.1", 0.75, update_metadata=True)
    bad_client = TestClient(create_churn_app(bad, log))
    _score(bad_client, users[half:])
    versions = {
        row["model_version"]: row
        for row in bad_client.get("/monitoring/summary").json()["by_model_version"]
    }
    before, after = versions["1.0.0"], versions["1.0.1"]
    print(
        f"2. bad release 1.0.1   -> flag rate {after['share_flagged']:.1%} "
        f"vs {before['share_flagged']:.1%} on 1.0.0 (mean probability "
        f"{after['mean_churn_probability']:.3f} vs "
        f"{before['mean_churn_probability']:.3f})"
    )
    assert after["share_flagged"] < 0.5 * before["share_flagged"]
    rolled_back = TestClient(create_churn_app(good, log))
    assert rolled_back.get("/health").json()["model"]["version"] == "1.0.0"
    print("   rollback            -> serving", good.name, "again")

    # 3. A read-only prediction log degrades health and blocks scoring.
    log.chmod(stat.S_IRUSR)
    try:
        health = rolled_back.get("/health").json()
        refused = rolled_back.post("/score", json={"users": users[:2]})
        assert health["status"] == "degraded" and refused.status_code == 503
        print(
            "3. log read-only      -> /health",
            health["status"],
            "| /score",
            refused.status_code,
            refused.json()["detail"],
        )
    finally:
        log.chmod(stat.S_IRUSR | stat.S_IWUSR)
    assert rolled_back.get("/health").json()["status"] == "ok"
    assert rolled_back.post("/score", json={"users": users[:2]}).status_code == 200
    print("   log restored        -> /health ok, /score 200")

    # 4. An incomplete bundle is refused with a clear message.
    incomplete = shutil.copytree(good, workspace / "incomplete")
    (incomplete / "segmenter.joblib").unlink()
    try:
        create_churn_app(incomplete, workspace / "unused.sqlite")
    except FileNotFoundError as error:
        assert "segmenter file" in str(error)
        print("4. missing segmenter   -> refused at startup:", error)
    else:
        raise AssertionError("a bundle without its segmenter was served")

    # 5. Inputs outside the training range are reported.
    odd = {**users[0], "user_id": "drift-check", "driven_km_drives": 50_000.0}
    result = rolled_back.post("/score", json={"users": [odd]}).json()["results"][0]
    assert result["out_of_range"] == ["driven_km_drives"]
    print("5. out-of-range input  -> reported:", result["out_of_range"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--real",
        action="store_true",
        help="drill the promoted bundle on the real users (needs data/local/)",
    )
    arguments = parser.parse_args()
    with TemporaryDirectory() as directory:
        workspace = Path(directory)
        if arguments.real:
            good = shutil.copytree(REAL_BUNDLE, workspace / REAL_BUNDLE.name)
            users = _users(ROOT / "configs/waze.toml", 4000)
        else:
            fixture = ROOT / "configs/waze_fixture.toml"
            good = train_churn_model(fixture, workspace / "student-softmax-churn-1.0.0")
            users = _users(fixture, 200)
        run_drill(Path(good), users, workspace)
    print("Incident drill passed: every failure was caught.")


if __name__ == "__main__":
    main()
