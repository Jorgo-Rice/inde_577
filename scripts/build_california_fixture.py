"""Write data/fixtures/california_fixture.csv: constructed rows, California schema.

The rows are generated, not sampled from the real data, so CI can exercise
the data boundary and the regression path without downloading anything.
They include top-coded values and an extreme-occupancy district, the two
quirks the adapter reports. They are not evidence about real districts.

Run from the repository root:  uv run python scripts/build_california_fixture.py
"""

from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.data.california import CAPPED_VALUE, RAW_COLUMNS

ROWS = 160
OUTPUT = Path(__file__).parents[1] / "data/fixtures/california_fixture.csv"


def build(rows: int = ROWS, seed: int = 577) -> pd.DataFrame:
    """Return a deterministic frame of constructed districts."""

    rng = np.random.default_rng(seed)
    income = rng.gamma(4.0, 1.0, rows).clip(0.5, 15.0)
    latitude = rng.uniform(32.6, 41.9, rows)
    longitude = rng.uniform(-124.3, -114.4, rows)
    coastal = (longitude < -121.5) | (latitude < 34.5)
    rooms = rng.normal(5.3, 1.0, rows).clip(1.5, 12.0)
    occupancy = rng.normal(3.0, 0.6, rows).clip(1.2, 6.0)
    occupancy[0] = 25.0  # group quarters: extreme per-household average
    value = 0.45 * income + 0.6 * coastal + rng.normal(0.0, 0.4, rows)
    value = value.clip(0.15, CAPPED_VALUE)
    value[1:4] = CAPPED_VALUE  # top-coded districts
    frame = pd.DataFrame(
        {
            "district_id": np.arange(1, rows + 1),
            "MedInc": income.round(4),
            "HouseAge": rng.integers(1, 53, rows).astype(float),
            "AveRooms": rooms.round(4),
            "AveBedrms": (rooms * rng.uniform(0.17, 0.23, rows)).round(4),
            "Population": rng.integers(50, 4000, rows).astype(float),
            "AveOccup": occupancy.round(4),
            "Latitude": latitude.round(2),
            "Longitude": longitude.round(2),
            "MedHouseVal": value.round(5),
        }
    )
    return frame.loc[:, list(RAW_COLUMNS)]


if __name__ == "__main__":
    build().to_csv(OUTPUT, index=False, lineterminator="\n")
    print(f"wrote {OUTPUT}")
