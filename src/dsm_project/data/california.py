"""Validated boundary for the California housing dataset (1990 U.S. census).

One row is one census block group ("district", typically 600 to 3,000
people). The target ``MedHouseVal`` is the district's median house value in
units of $100,000. The data come from StatLib (Pace and Barry, 1997) through
scikit-learn's ``fetch_california_housing``, which verifies the archive's
checksum; :func:`write_california_csv` writes them once to
``data/local/california_housing.csv`` and the adapter verifies that file's
SHA-256 on every load. The CSV is not committed.

Two known quirks are reported rather than silently fixed:

- **Top-coding.** Values were capped at $500,001 (``5.00001``), so about 5%
  of districts have an unknown true value above the cap. Any model's error
  on expensive districts is partly this censoring.
- **Per-household averages.** ``AveRooms``, ``AveBedrms``, and ``AveOccup``
  divide by the number of households, so districts with few households (for
  example resorts or group quarters) have extreme values.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray

from dsm_project.config import ProjectConfig
from dsm_project.contracts import (
    DatasetProvenance,
    ProjectDataset,
    TaskDefinition,
    TaskKind,
)
from dsm_project.data.waze import file_sha256

IDENTIFIER = "district_id"
TARGET = "MedHouseVal"
FEATURE_COLUMNS: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
)
RAW_COLUMNS: tuple[str, ...] = (IDENTIFIER, *FEATURE_COLUMNS, TARGET)

#: Top-coded target value ($500,001 in units of $100,000).
CAPPED_VALUE = 5.00001
#: Per-household occupancy above this marks group quarters or data artifacts.
EXTREME_OCCUPANCY = 10.0

#: Inclusive ranges every row must satisfy (California's bounding box, a
#: positive income and house value, and positive per-household averages).
VALID_RANGES: dict[str, tuple[float, float]] = {
    "MedInc": (0.0, np.inf),
    "HouseAge": (1.0, 52.0),
    "AveRooms": (0.0, np.inf),
    "AveBedrms": (0.0, np.inf),
    "Population": (1.0, np.inf),
    "AveOccup": (0.0, np.inf),
    "Latitude": (32.0, 42.5),
    "Longitude": (-124.6, -114.0),
    TARGET: (0.0, CAPPED_VALUE),
}


#: City centers used for distance features (latitude, longitude).
CITY_CENTERS: dict[str, tuple[float, float]] = {
    "San Francisco": (37.77, -122.42),
    "Los Angeles": (34.05, -118.24),
}
ENGINEERED_COLUMNS: tuple[str, ...] = (
    "MedInc",
    "HouseAge",
    "Latitude",
    "Longitude",
    "km_to_san_francisco",
    "km_to_los_angeles",
    "log_km_to_nearest_city",
    "log_rooms",
    "bedroom_share",
    "log_occupancy",
    "log_population",
)


@dataclass(frozen=True)
class CaliforniaHousingReport:
    """Counts of known quirks found at the data boundary."""

    rows: int
    capped_rows: int
    capped_share: float
    extreme_occupancy_rows: int


def validate_california_frame(frame: pd.DataFrame) -> None:
    """Reject structural defects in the California housing table.

    Raises
    ------
    ValueError
        If columns are missing, identifiers repeat, values are missing or
        non-finite, or a value lies outside :data:`VALID_RANGES`.
    """

    missing = set(RAW_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"California data is missing columns: {sorted(missing)}")
    if frame[IDENTIFIER].isna().any() or not frame[IDENTIFIER].is_unique:
        raise ValueError("district IDs must be present and unique")
    numeric = frame.loc[:, [*FEATURE_COLUMNS, TARGET]]
    if not all(pd.api.types.is_numeric_dtype(numeric[c]) for c in numeric):
        raise ValueError("California features and target must be numeric")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError("California features and target must be finite")
    for column, (low, high) in VALID_RANGES.items():
        values = frame[column]
        if ((values <= low) if low == 0.0 else (values < low)).any() or (
            values > high
        ).any():
            bounds = f"({low}, {high}]" if low == 0.0 else f"[{low}, {high}]"
            raise ValueError(f"{column} must lie in {bounds}")


def prepare_california_observations(
    frame: pd.DataFrame,
) -> tuple[pd.DataFrame, CaliforniaHousingReport]:
    """Validate the table and report its known quirks (nothing is dropped)."""

    validate_california_frame(frame)
    capped = int(np.isclose(frame[TARGET], CAPPED_VALUE).sum())
    report = CaliforniaHousingReport(
        rows=len(frame),
        capped_rows=capped,
        capped_share=capped / len(frame) if len(frame) else float("nan"),
        extreme_occupancy_rows=int((frame["AveOccup"] > EXTREME_OCCUPANCY).sum()),
    )
    return frame.reset_index(drop=True), report


def haversine_km(
    latitude: ArrayLike, longitude: ArrayLike, center: tuple[float, float]
) -> NDArray[np.float64]:
    """Great-circle distance in kilometers from each point to ``center``.

    Uses the haversine formula on a sphere of radius 6,371 km:
    :math:`d = 2R \\arcsin\\sqrt{\\sin^2(\\Delta\\phi/2) + \\cos\\phi_1
    \\cos\\phi_2 \\sin^2(\\Delta\\lambda/2)}`.

    Parameters
    ----------
    latitude, longitude
        Coordinates in degrees, same shape.
    center
        ``(latitude, longitude)`` of the reference point, in degrees.

    Returns
    -------
    ndarray
        Distances in kilometers.
    """

    phi = np.radians(np.asarray(latitude, dtype=float))
    lam = np.radians(np.asarray(longitude, dtype=float))
    phi0, lam0 = np.radians(center[0]), np.radians(center[1])
    inner = (
        np.sin((phi - phi0) / 2) ** 2
        + np.cos(phi) * np.cos(phi0) * np.sin((lam - lam0) / 2) ** 2
    )
    return 2 * 6_371.0 * np.arcsin(np.sqrt(np.clip(inner, 0.0, 1.0)))


def engineer_housing_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Return :data:`ENGINEERED_COLUMNS` built from the raw features.

    Each transformation is row-wise (it uses no statistics of other rows), so
    it can be applied before the train/test split without leaking test
    information. The features let a *linear* model express two patterns a
    plane in the raw columns cannot:

    - **Geography.** Values peak near the Bay Area and Los Angeles, which a
      linear function of latitude and longitude cannot represent. Distances
      to both city centers, and the log distance to the nearer one, can.
    - **Skewed per-household averages.** Rooms, occupancy, and population
      have long right tails (resorts, group quarters); logs keep a handful
      of extreme districts from dominating the least-squares fit. The share
      of rooms that are bedrooms replaces the two collinear room counts.

    Parameters
    ----------
    frame
        Must contain :data:`FEATURE_COLUMNS`.

    Returns
    -------
    DataFrame
        The engineered features, same index as ``frame``.
    """

    missing = set(FEATURE_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"missing housing columns: {sorted(missing)}")
    sf = haversine_km(
        frame["Latitude"], frame["Longitude"], CITY_CENTERS["San Francisco"]
    )
    la = haversine_km(
        frame["Latitude"], frame["Longitude"], CITY_CENTERS["Los Angeles"]
    )
    engineered = pd.DataFrame(
        {
            "MedInc": frame["MedInc"],
            "HouseAge": frame["HouseAge"],
            "Latitude": frame["Latitude"],
            "Longitude": frame["Longitude"],
            "km_to_san_francisco": sf,
            "km_to_los_angeles": la,
            "log_km_to_nearest_city": np.log1p(np.minimum(sf, la)),
            "log_rooms": np.log(frame["AveRooms"]),
            "bedroom_share": frame["AveBedrms"] / frame["AveRooms"],
            "log_occupancy": np.log(frame["AveOccup"]),
            "log_population": np.log(frame["Population"]),
        },
        index=frame.index,
    )
    return engineered.loc[:, list(ENGINEERED_COLUMNS)]


def write_california_csv(path: str | Path) -> Path:
    """Download the data through scikit-learn and write the project CSV.

    scikit-learn verifies the downloaded archive against its recorded
    checksum. The CSV gets a ``district_id`` column (1 to 20,640, the order
    of the original file) and is written deterministically, so its SHA-256
    can be pinned in the configuration.
    """

    from sklearn.datasets import fetch_california_housing

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as cache:
        frame = fetch_california_housing(data_home=cache, as_frame=True).frame
    frame.insert(0, IDENTIFIER, np.arange(1, len(frame) + 1))
    frame.loc[:, list(RAW_COLUMNS)].to_csv(output, index=False, lineterminator="\n")
    return output


class CaliforniaHousingAdapter:
    """Load the configured California housing CSV into a validated dataset."""

    def load(self, config: ProjectConfig) -> ProjectDataset:
        """Read, verify, validate, and declare the regression task."""

        dataset, _ = self.load_with_report(config)
        return dataset

    def load_with_report(
        self, config: ProjectConfig
    ) -> tuple[ProjectDataset, CaliforniaHousingReport]:
        """Like :meth:`load`, also returning the boundary report."""

        path = config.root / str(config.dataset.get("path", ""))
        if not path.is_file():
            raise FileNotFoundError(
                f"California housing data not found at {path}. Create it with "
                "`uv run python scripts/download_california_housing.py`."
            )
        expected = str(config.dataset.get("sha256", "")).strip()
        if expected and file_sha256(path) != expected:
            raise ValueError(
                f"{path.name} does not match the recorded sha256; re-run "
                "scripts/download_california_housing.py"
            )
        observations, report = prepare_california_observations(pd.read_csv(path))
        tasks = {
            "regression": TaskDefinition(
                name=str(config.tasks["regression"]["name"]),
                kind=TaskKind.REGRESSION,
                feature_columns=FEATURE_COLUMNS,
                target_column=TARGET,
                metric=str(config.tasks["regression"]["metric"]),
            )
        }
        dataset = ProjectDataset(
            observations=observations,
            identifier=IDENTIFIER,
            tasks=tasks,
            provenance=DatasetProvenance(
                name=str(config.dataset["name"]),
                source=str(config.dataset.get("source", "undocumented")),
                license=str(config.dataset.get("license", "undocumented")),
                observation_unit=str(config.dataset["observation_unit"]),
            ),
        )
        dataset.validate()
        return dataset, report
