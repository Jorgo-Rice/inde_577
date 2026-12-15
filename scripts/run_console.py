"""Start the churn API and the Waze Retention Console together.

Usage, from the repository root::

    uv run python scripts/run_console.py

The API serves the promoted bundle on http://127.0.0.1:8000 and logs every
score to ``artifacts/predictions.sqlite``; the console opens on
http://localhost:8501 in the default browser. Press Ctrl+C to stop both.

Options: ``--artifact`` and ``--log`` are passed to the API, ``--api-port``
and ``--port`` choose the two ports, and ``--no-browser`` skips opening the
browser.
"""

from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time
import webbrowser
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]


def wait_until_ready(
    url: str, name: str, process: subprocess.Popen, timeout: float = 60.0
) -> None:
    """Return once ``url`` answers; fail if the process exits or times out."""

    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise SystemExit(f"The {name} stopped during startup; see its message.")
        try:
            httpx.get(url, timeout=1.0).raise_for_status()
            return
        except httpx.HTTPError:
            time.sleep(0.3)
    raise SystemExit(f"The {name} did not answer at {url} within {timeout:.0f} s.")


def stop(process: subprocess.Popen | None) -> None:
    """Stop a child process, forcefully if it does not exit in 10 seconds."""

    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()


def _interrupt(signum: int, frame: object) -> None:
    """Treat a termination signal like Ctrl+C, so both servers are stopped."""

    raise KeyboardInterrupt


def main() -> None:
    """Run the API in the background and the console in the foreground."""

    signal.signal(signal.SIGTERM, _interrupt)

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--artifact", default="artifacts/student-softmax-churn-1.0.0")
    parser.add_argument("--log", default="artifacts/predictions.sqlite")
    parser.add_argument("--api-port", type=int, default=8000)
    parser.add_argument("--port", type=int, default=8501)
    parser.add_argument("--no-browser", action="store_true")
    arguments = parser.parse_args()

    if not (ROOT / arguments.artifact).is_dir():
        raise SystemExit(
            f"No model bundle at {arguments.artifact}. Build it first with "
            "`uv run python scripts/train_churn_model.py`."
        )
    url = f"http://127.0.0.1:{arguments.api_port}"
    api = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "dsm_project.cli",
            "serve-churn",
            "--artifact",
            arguments.artifact,
            "--log",
            arguments.log,
            "--port",
            str(arguments.api_port),
        ],
        cwd=ROOT,
    )
    console = None
    try:
        wait_until_ready(f"{url}/health", "churn API", api)
        print(f"Churn API ready at {url}.", flush=True)
        # Headless: no first-run prompt and no browser from Streamlit itself;
        # the browser is opened below, once the console answers.
        console = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "streamlit",
                "run",
                "app/main.py",
                "--server.port",
                str(arguments.port),
                "--server.headless",
                "true",
            ],
            cwd=ROOT,
            env={**os.environ, "DSM_API_URL": url},
        )
        address = f"http://localhost:{arguments.port}"
        wait_until_ready(f"{address}/_stcore/health", "console", console)
        print(f"Console ready at {address}. Press Ctrl+C to stop both.", flush=True)
        if not arguments.no_browser:
            webbrowser.open(address)
        console.wait()
    except KeyboardInterrupt:
        pass
    finally:
        stop(console)
        stop(api)


if __name__ == "__main__":
    main()
