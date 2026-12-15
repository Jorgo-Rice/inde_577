"""Hosted Waze Retention Console: data download, model, API, and entry point.

These run without the Waze data and without the network: the Kaggle download
is served by a mock transport, and the full start-up runs on the fixture.
"""

import hashlib
import io
import socket
import zipfile
from pathlib import Path

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dsm_project.churn_model import SEGMENTER_FILE
from dsm_project.console.context import ConsoleSetupError
from dsm_project.console.hosted import (
    DATA_FILE,
    KAGGLE_DOWNLOAD_URL,
    ensure_bundle,
    fetch_waze_data,
    prepare,
)
from dsm_project.console.monitoring import ChurnApi

ROOT = Path(__file__).parents[1]
FIXTURE = ROOT / "configs/waze_fixture.toml"
EVIDENCE = ROOT / "reports/model_evidence.json"
CSV = b"ID,label\n0,retained\n1,churned\n"
CSV_SHA256 = hashlib.sha256(CSV).hexdigest()


def _archive(name: str = DATA_FILE, content: bytes = CSV) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as archive:
        archive.writestr(name, content)
    return buffer.getvalue()


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def _refuse(request: httpx.Request) -> httpx.Response:
    raise AssertionError(f"unexpected download of {request.url}")


def _free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


# --- Kaggle download -------------------------------------------------------


def test_download_keeps_a_file_that_matches_the_pinned_checksum(tmp_path) -> None:
    requested = []

    def serve(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=_archive())

    target = tmp_path / "data/local" / DATA_FILE
    assert fetch_waze_data(target, CSV_SHA256, client=_client(serve)) == target
    assert target.read_bytes() == CSV
    assert requested == [KAGGLE_DOWNLOAD_URL]
    assert not list(target.parent.glob("*.partial"))


def test_download_refuses_a_file_with_another_checksum(tmp_path) -> None:
    target = tmp_path / DATA_FILE
    client = _client(lambda request: httpx.Response(200, content=_archive()))
    with pytest.raises(ConsoleSetupError, match="not the pinned"):
        fetch_waze_data(target, "0" * 64, client=client)
    assert not target.exists()


@pytest.mark.parametrize(
    "response",
    [
        httpx.Response(404),
        httpx.Response(200, content=b"not a zip archive"),
        httpx.Response(200, content=_archive(name="other.csv")),
    ],
    ids=["http error", "not a zip", "no waze csv"],
)
def test_download_failures_name_the_problem(tmp_path, response) -> None:
    target = tmp_path / DATA_FILE
    with pytest.raises(ConsoleSetupError, match="Could not download"):
        fetch_waze_data(target, CSV_SHA256, client=_client(lambda request: response))
    assert not target.exists()


def test_an_existing_file_is_not_downloaded_again(tmp_path) -> None:
    target = tmp_path / DATA_FILE
    target.write_bytes(b"already here")
    fetch_waze_data(target, CSV_SHA256, client=_client(_refuse))
    assert target.read_bytes() == b"already here"


# --- Model and API ---------------------------------------------------------


@pytest.fixture
def fixture_env(monkeypatch, tmp_path) -> Path:
    artifact = tmp_path / "bundle"
    monkeypatch.setenv("DSM_CONSOLE_CONFIG", str(FIXTURE))
    monkeypatch.setenv("DSM_CONSOLE_ARTIFACT", str(artifact))
    monkeypatch.setenv("DSM_CONSOLE_EVIDENCE", str(EVIDENCE))
    monkeypatch.delenv("DSM_API_URL", raising=False)
    return artifact


def test_prepare_trains_once_and_serves_a_logging_api(fixture_env, tmp_path) -> None:
    log = tmp_path / "log.sqlite"
    url = prepare(ROOT, log=log, port=_free_port(), client=_client(_refuse))
    api = ChurnApi(url)
    assert api.is_available()
    assert (fixture_env / SEGMENTER_FILE).exists()
    assert log.exists()

    trained_at = (fixture_env / SEGMENTER_FILE).stat().st_mtime_ns
    ensure_bundle(FIXTURE, fixture_env)
    assert (fixture_env / SEGMENTER_FILE).stat().st_mtime_ns == trained_at
    # A second start in the same server reuses the running API.
    assert prepare(ROOT, log=log, port=int(url.rsplit(":", 1)[1])) == url


def test_hosted_entry_point_runs_every_page(fixture_env, monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("DSM_HOSTED_API_PORT", str(_free_port()))
    monkeypatch.setenv("DSM_HOSTED_LOG", str(tmp_path / "log.sqlite"))
    at = AppTest.from_file(str(ROOT / "app/hosted.py"), default_timeout=180).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]
    assert any("Churn API live" in s.value for s in at.success)
    for page in ("planner", "segments", "lookup", "evidence", "monitoring"):
        at.switch_page(f"views/{page}.py").run()
        assert not at.exception, (page, [e.value for e in at.exception])
        assert not at.error, (page, [e.value for e in at.error])
    assert any(
        "churn API" in c.value for c in at.switch_page("views/lookup.py").run().caption
    )
