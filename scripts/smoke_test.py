"""Train, persist, load, and exercise both services locally.

1. The template reference service (example data, generic rows).
2. The churn product path on the constructed Waze fixture: train the promoted
   model, save its bundle, serve it, score users, and read the scores back
   from the SQLite prediction log.

No network port is opened, and the real Waze CSV is not needed.
"""

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory

from fastapi.testclient import TestClient

from dsm_project.artifacts import save_bundle
from dsm_project.churn_model import train_churn_model
from dsm_project.config import load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.waze import USAGE_COLUMNS
from dsm_project.experiments import fit_supervised_candidate
from dsm_project.service import create_app, create_churn_app

ROOT = Path(__file__).parents[1]


def reference_path() -> None:
    config = load_config(ROOT / "configs/example.toml")
    dataset = load_project_dataset(config)
    result = fit_supervised_candidate(
        dataset,
        config,
        task_name="classification",
        model_name="logistic_regression",
    )
    with TemporaryDirectory() as directory:
        save_bundle(result, dataset, config, directory)
        client = TestClient(create_app(directory))
        assert client.get("/health").status_code == 200
        row = dataset.observations.loc[0, result.feature_names].tolist()
        response = client.post("/predict", json={"rows": [row]})
        response.raise_for_status()
        assert len(response.json()["predictions"]) == 1


def churn_path() -> None:
    fixture = ROOT / "configs/waze_fixture.toml"
    observations = load_project_dataset(load_config(fixture)).observations
    users = [
        {
            key: value.item() if hasattr(value, "item") else value
            for key, value in r.items()
        }
        for r in observations.loc[:4, [*USAGE_COLUMNS, "device"]].to_dict("records")
    ]
    with TemporaryDirectory() as directory:
        bundle = train_churn_model(fixture, Path(directory) / "bundle")
        client = TestClient(create_churn_app(bundle, Path(directory) / "log.sqlite"))
        assert client.get("/health").json()["status"] == "ok"
        response = client.post("/score", json={"users": users})
        response.raise_for_status()
        assert len(response.json()["results"]) == len(users)
        logged = client.get("/monitoring/summary").json()
        assert logged["predictions"] == len(users)


def main() -> None:
    """Run both bounded system paths."""

    reference_path()
    churn_path()
    print("System smoke test passed (reference service and churn product path).")


if __name__ == "__main__":
    main()
