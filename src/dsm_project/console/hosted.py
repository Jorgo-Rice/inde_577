"""Prepare the Waze Retention Console to run as a hosted web app.

A hosted copy (Streamlit Community Cloud, entry point ``app/hosted.py``)
starts from a fresh clone of the repository: no data, no model bundle, and no
churn API. :func:`prepare` fills each gap once per server process:

1. it downloads ``waze_dataset.csv`` from its public Kaggle page and keeps it
   only if its SHA-256 matches the checksum pinned in the configuration, so
   the app runs on exactly the file every result was computed on (the
   repository itself still holds no data);
2. it trains the promoted bundle, exactly as ``scripts/train_churn_model.py``
   does;
3. it starts the churn API in a background thread on ``127.0.0.1``, so every
   score is logged and the Monitoring page works as it does locally. The API
   is reachable only from inside the app's own server.

Run locally, ``scripts/run_console.py`` remains the way to start the console.
"""

from __future__ import annotations

import hashlib
import io
import os
import threading
import time
import zipfile
from pathlib import Path

import httpx
import uvicorn

from dsm_project.churn_model import SEGMENTER_FILE, train_churn_model
from dsm_project.config import load_config
from dsm_project.console.context import ConsolePaths, ConsoleSetupError
from dsm_project.console.monitoring import ChurnApi
from dsm_project.service import create_churn_app

KAGGLE_DATASET = "ayoreynolds/google-advanced-data-analytics-waze-dataset"
KAGGLE_PAGE = f"https://www.kaggle.com/datasets/{KAGGLE_DATASET}"
KAGGLE_DOWNLOAD_URL = (
    f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_DATASET}"
)
DATA_FILE = "waze_dataset.csv"
DEFAULT_LOG = "artifacts/predictions.sqlite"
DEFAULT_API_PORT = 8000


def fetch_waze_data(
    destination: Path,
    expected_sha256: str,
    url: str = KAGGLE_DOWNLOAD_URL,
    client: httpx.Client | None = None,
) -> Path:
    """Download the Waze CSV from Kaggle unless it is already in place.

    Parameters
    ----------
    destination
        Where the CSV belongs (``data/local/waze_dataset.csv``).
    expected_sha256
        The checksum pinned in the project configuration.
    url
        Kaggle's download address for the dataset (a zip archive).
    client
        HTTP client to use; tests pass one with a mock transport.

    Returns
    -------
    Path
        ``destination``, holding the verified file.

    Raises
    ------
    ConsoleSetupError
        If the download fails, the archive has no ``waze_dataset.csv``, or the
        file's checksum differs from the pinned one. Nothing is written then.
    """

    if destination.exists():
        return destination
    http = client or httpx.Client(follow_redirects=True, timeout=120)
    try:
        response = http.get(url)
        response.raise_for_status()
        with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
            content = archive.read(DATA_FILE)
    except (httpx.HTTPError, zipfile.BadZipFile, KeyError) as error:
        raise ConsoleSetupError(
            f"Could not download {DATA_FILE} from Kaggle ({error}).",
            f"Reload the app, or check that {KAGGLE_PAGE} is available.",
        ) from error
    finally:
        if client is None:
            http.close()
    digest = hashlib.sha256(content).hexdigest()
    if digest != expected_sha256:
        raise ConsoleSetupError(
            f"The Kaggle file's SHA-256 is {digest}, not the pinned "
            f"{expected_sha256}, so it is not the data the project was built on.",
            "Check the Kaggle page for a changed file before trusting any result.",
        )
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".partial")
    partial.write_bytes(content)
    partial.replace(destination)
    return destination


def ensure_bundle(config: Path, artifact: Path) -> Path:
    """Train the promoted bundle into ``artifact`` unless it is complete.

    The segmenter is the last file a training run writes, so its presence
    marks a finished bundle.
    """

    if not (artifact / SEGMENTER_FILE).exists():
        train_churn_model(config, artifact)
    return artifact


def start_api(
    artifact: Path, log: Path, port: int = DEFAULT_API_PORT, timeout: float = 60.0
) -> str:
    """Serve the churn API from a background thread and return its URL.

    If an API already answers at the address (an earlier start in the same
    server), it is reused.
    """

    url = f"http://127.0.0.1:{port}"
    if ChurnApi(url, timeout=1).is_available():
        return url
    log.parent.mkdir(parents=True, exist_ok=True)
    server = uvicorn.Server(
        uvicorn.Config(
            create_churn_app(artifact, log),
            host="127.0.0.1",
            port=port,
            log_level="warning",
        )
    )
    thread = threading.Thread(target=server.run, name="churn-api", daemon=True)
    thread.start()
    deadline = time.monotonic() + timeout
    while not ChurnApi(url, timeout=1).is_available():
        if not thread.is_alive() or time.monotonic() > deadline:
            raise ConsoleSetupError(
                f"The churn API did not start on port {port}.",
                "Reload the app; its logs show why the API stopped.",
            )
        time.sleep(0.2)
    return url


def prepare(
    root: Path,
    log: str | Path = DEFAULT_LOG,
    port: int = DEFAULT_API_PORT,
    client: httpx.Client | None = None,
) -> str:
    """Get data, model, and API ready, and point the console at the API.

    Parameters
    ----------
    root
        Repository root. Inputs are read as the console reads them
        (:meth:`ConsolePaths.from_environment`), relative to it.
    log
        Prediction log of the API, relative to ``root`` unless absolute.
    port
        Local port for the API.
    client
        HTTP client for the Kaggle download (tests pass a mock).

    Returns
    -------
    str
        The API's URL, also set as ``DSM_API_URL`` for the console.
    """

    where = ConsolePaths.from_environment(root)
    config = load_config(where.config)
    data_path = Path(config.dataset["path"])
    if not data_path.is_absolute():
        data_path = config.root / data_path
    if not data_path.exists():
        if "sha256" not in config.dataset:
            raise ConsoleSetupError(
                f"No data at {data_path}, and {where.config.name} pins no checksum "
                "to verify a download against.",
                "Place the data file, or add its sha256 to the configuration.",
            )
        fetch_waze_data(data_path, str(config.dataset["sha256"]), client=client)
    ensure_bundle(where.config, where.artifact)
    log_path = Path(log) if Path(log).is_absolute() else root / log
    url = start_api(where.artifact, log_path, port)
    os.environ["DSM_API_URL"] = url
    return url
