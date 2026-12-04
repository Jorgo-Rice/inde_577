"""California housing data boundary: schema, ranges, quirks, and checksum."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from dsm_project.config import load_config
from dsm_project.contracts import TaskKind
from dsm_project.data import load_project_dataset
from dsm_project.data.california import (
    CAPPED_VALUE,
    FEATURE_COLUMNS,
    TARGET,
    CaliforniaHousingAdapter,
    prepare_california_observations,
    validate_california_frame,
)
from dsm_project.experiments import split_supervised_task

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "configs/california_fixture.toml"
REAL = ROOT / "configs/california.toml"


@pytest.fixture
def frame() -> pd.DataFrame:
    return pd.read_csv(ROOT / "data/fixtures/california_fixture.csv")


def test_fixture_loads_as_a_regression_task() -> None:
    dataset = load_project_dataset(load_config(FIXTURE))
    task = dataset.tasks["regression"]

    assert task.kind is TaskKind.REGRESSION
    assert task.feature_columns == FEATURE_COLUMNS
    assert task.target_column == TARGET
    assert set(dataset.tasks) == {"regression"}


def test_report_counts_top_coded_and_extreme_occupancy_rows(frame) -> None:
    observations, report = prepare_california_observations(frame)

    assert len(observations) == len(frame)  # nothing dropped
    assert report.capped_rows == int(np.isclose(frame[TARGET], CAPPED_VALUE).sum())
    assert report.capped_rows >= 3
    assert report.extreme_occupancy_rows == 1
    assert report.capped_share == pytest.approx(report.capped_rows / len(frame))


@pytest.mark.parametrize(
    ("column", "value", "message"),
    [
        ("MedHouseVal", 6.0, "MedHouseVal must lie in"),
        ("MedHouseVal", 0.0, "MedHouseVal must lie in"),
        ("Latitude", 45.0, "Latitude must lie in"),
        ("Longitude", -100.0, "Longitude must lie in"),
        ("HouseAge", 0.0, "HouseAge must lie in"),
        ("AveRooms", -1.0, "AveRooms must lie in"),
        ("MedInc", np.nan, "finite"),
    ],
)
def test_out_of_range_values_are_rejected(frame, column, value, message) -> None:
    broken = frame.copy()
    broken.loc[5, column] = value
    with pytest.raises(ValueError, match=message):
        validate_california_frame(broken)


def test_structural_defects_are_rejected(frame) -> None:
    with pytest.raises(ValueError, match="missing columns"):
        validate_california_frame(frame.drop(columns="AveOccup"))
    with pytest.raises(ValueError, match="unique"):
        validate_california_frame(frame.assign(district_id=1))
    with pytest.raises(ValueError, match="numeric"):
        validate_california_frame(frame.assign(MedInc="high"))


def test_missing_file_and_checksum_mismatch_are_explained(tmp_path) -> None:
    config_text = REAL.read_text().replace(
        'path = "data/local/california_housing.csv"', 'path = "data/local/none.csv"'
    )
    (tmp_path / "configs").mkdir()
    missing = tmp_path / "configs/california.toml"
    missing.write_text(config_text)
    with pytest.raises(FileNotFoundError, match="download_california_housing"):
        CaliforniaHousingAdapter().load(load_config(missing))

    (tmp_path / "data/local").mkdir(parents=True)
    (tmp_path / "data/local/none.csv").write_text("district_id\n1\n")
    with pytest.raises(ValueError, match="sha256"):
        CaliforniaHousingAdapter().load(load_config(missing))


def test_split_is_reproducible_and_disjoint() -> None:
    config = load_config(FIXTURE)
    dataset = load_project_dataset(config)
    first = split_supervised_task(dataset, config, task_name="regression")
    second = split_supervised_task(dataset, config, task_name="regression")

    pd.testing.assert_index_equal(first.test_features.index, second.test_features.index)
    assert not set(first.train_features.index) & set(first.test_features.index)
    assert len(first.test_features) == 40  # 25% of 160


@pytest.mark.skipif(
    not (ROOT / "data/local/california_housing.csv").is_file(),
    reason="real California housing CSV not downloaded",
)
def test_real_data_matches_the_documented_shape() -> None:
    dataset, report = CaliforniaHousingAdapter().load_with_report(load_config(REAL))
    assert dataset.observations.shape == (20_640, 10)
    assert report.capped_rows == 992


def test_haversine_distances_by_hand() -> None:
    from dsm_project.data.california import CITY_CENTERS, haversine_km

    sf, la = CITY_CENTERS["San Francisco"], CITY_CENTERS["Los Angeles"]
    assert haversine_km([sf[0]], [sf[1]], sf)[0] == pytest.approx(0.0, abs=1e-9)
    # San Francisco to Los Angeles is about 559 km in a straight line.
    assert haversine_km([la[0]], [la[1]], sf)[0] == pytest.approx(559, abs=3)
    # One degree of latitude is about 111.2 km anywhere.
    assert haversine_km([1.0], [0.0], (0.0, 0.0))[0] == pytest.approx(111.19, abs=0.01)


def test_engineered_features_are_row_wise_and_complete(frame) -> None:
    from dsm_project.data.california import (
        ENGINEERED_COLUMNS,
        engineer_housing_features,
    )

    engineered = engineer_housing_features(frame)
    assert tuple(engineered.columns) == ENGINEERED_COLUMNS
    assert np.isfinite(engineered.to_numpy()).all()
    # Row-wise: engineering a subset equals the subset of the engineered frame.
    pd.testing.assert_frame_equal(
        engineer_housing_features(frame.iloc[10:20]), engineered.iloc[10:20]
    )
    assert engineered["bedroom_share"].between(0, 1).all()
    with pytest.raises(ValueError, match="missing housing columns"):
        engineer_housing_features(frame.drop(columns="Latitude"))
