"""Download the California housing data and write data/local/california_housing.csv.

Uses scikit-learn's ``fetch_california_housing`` (which verifies the archive
checksum), then checks the written CSV against the SHA-256 recorded in
``configs/california.toml``. Run once per machine:

    uv run python scripts/download_california_housing.py
"""

from __future__ import annotations

from pathlib import Path

from dsm_project.config import load_config
from dsm_project.data.california import write_california_csv
from dsm_project.data.waze import file_sha256

ROOT = Path(__file__).parents[1]


def main() -> None:
    config = load_config(ROOT / "configs/california.toml")
    path = write_california_csv(config.root / str(config.dataset["path"]))
    digest = file_sha256(path)
    expected = str(config.dataset.get("sha256", ""))
    status = "matches configs/california.toml" if digest == expected else "MISMATCH"
    print(f"wrote {path} (sha256 {digest}, {status})")
    if digest != expected:
        raise SystemExit("The written file differs from the recorded version.")


if __name__ == "__main__":
    main()
