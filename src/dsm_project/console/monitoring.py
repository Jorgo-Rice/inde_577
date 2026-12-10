"""Talk to the churn API and turn its prediction log into alerts.

The console scores users through the running API, so every score it shows
is written to the SQLite prediction log, exactly as in production. This
module provides:

- :class:`ChurnApi`, a small client for the endpoints in
  :mod:`dsm_project.service.churn`;
- :func:`evaluate_alerts`, the alert rules of ``docs/OPERATIONS.md``
  applied to ``/monitoring/summary`` and ``/health``;
- :func:`drift_table`, the population stability index (PSI) of the three
  main churn drivers, logged users against development users;
- :func:`simulate_batch`, batches of test users for demonstrating the
  monitoring, including two labeled what-if scenarios.

Population stability index
--------------------------
With development deciles as bins, :math:`e_b` the share of development
users and :math:`a_b` the share of logged users in bin :math:`b`,

.. math::

    \\text{PSI} = \\sum_b (a_b - e_b) \\ln\\frac{a_b}{e_b}.

A common rule of thumb reads PSI below 0.1 as stable, 0.1-0.25 as a moderate
shift, and above 0.25 as a major shift.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

import httpx
import numpy as np
import pandas as pd

from dsm_project.data.waze import USAGE_COLUMNS

DRIFT_FEATURES = ("activity_days", "driving_days", "n_days_after_onboarding")
SCENARIOS = (
    "Typical month",
    "Seasonal dip: half the activity",
    "Upstream bug: distances logged in meters",
)


class ApiUnavailableError(RuntimeError):
    """The churn API could not be reached or returned an error."""


class ChurnApi:
    """Client for the churn-risk API.

    Parameters
    ----------
    base_url
        Where the API runs, for example ``http://127.0.0.1:8000``.
    client
        Optional preconfigured client (tests pass FastAPI's ``TestClient``).
    timeout
        Seconds to wait for each request.
    """

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:8000",
        *,
        client: httpx.Client | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self._client = client or httpx.Client(base_url=self.base_url, timeout=timeout)

    def _request(self, method: str, path: str, **kwargs: Any) -> Any:
        try:
            response = self._client.request(method, path, **kwargs)
        except httpx.HTTPError as error:
            raise ApiUnavailableError(
                f"The churn API at {self.base_url} is not reachable."
            ) from error
        if response.status_code >= 400:
            raise ApiUnavailableError(
                f"The churn API answered {response.status_code}: {response.text[:200]}"
            )
        return response.json()

    def health(self) -> dict[str, Any]:
        """``GET /health``: status, prediction-log state, and model identity."""

        return self._request("GET", "/health")

    def model(self) -> dict[str, Any]:
        """``GET /model``: the bundle's metadata."""

        return self._request("GET", "/model")

    def score(self, users: list[dict[str, Any]]) -> dict[str, Any]:
        """``POST /score``: score and log up to 1,000 users."""

        return self._request("POST", "/score", json={"users": users})

    def summary(self) -> dict[str, Any]:
        """``GET /monitoring/summary``: totals from the prediction log."""

        return self._request("GET", "/monitoring/summary")

    def recent(self, limit: int = 500) -> list[dict[str, Any]]:
        """``GET /monitoring/recent``: the latest logged predictions."""

        return self._request("GET", "/monitoring/recent", params={"limit": limit})

    def is_available(self) -> bool:
        """Whether ``/health`` answers."""

        try:
            self.health()
        except ApiUnavailableError:
            return False
        return True


def usage_records(users: pd.DataFrame) -> list[dict[str, Any]]:
    """Convert users to ``/score`` request bodies.

    Parameters
    ----------
    users
        Rows with the ten usage columns and ``device``, and optionally ``ID``
        (sent as ``user_id``).

    Returns
    -------
    list of dict
        One JSON-ready record per user, with counts as integers.
    """

    integer_columns = {
        "sessions",
        "drives",
        "n_days_after_onboarding",
        "total_navigations_fav1",
        "total_navigations_fav2",
        "activity_days",
        "driving_days",
    }
    records = []
    for index, row in users.iterrows():
        record: dict[str, Any] = {
            "user_id": str(row["ID"]) if "ID" in users.columns else str(index)
        }
        for column in USAGE_COLUMNS:
            value = row[column]
            record[column] = int(value) if column in integer_columns else float(value)
        record["device"] = str(row["device"])
        records.append(record)
    return records


def simulate_batch(
    users: pd.DataFrame,
    size: int,
    scenario: str,
    *,
    seed: int | None = None,
) -> pd.DataFrame:
    """Draw a batch of users, optionally altered by a what-if scenario.

    Parameters
    ----------
    users
        Users to draw from (the test users), with usage columns and ``device``.
    size
        Number of users to draw, between 1 and 1,000.
    scenario
        One of :data:`SCENARIOS`:

        - ``"Typical month"``: users as recorded.
        - ``"Seasonal dip: half the activity"``: app opens, drives, active
          days, and driving days halved. A real change in behavior: on the
          Waze test users the share flagged roughly doubles (about 24% to
          48%), which trips the flag-rate and score-drift alerts with every
          input still in range.
        - ``"Upstream bug: distances logged in meters"``: kilometers
          multiplied by 1,000. A data error: every user is out of range and
          the extreme distance pushes nearly every score toward 1, so the
          out-of-range, flag-rate, and score-drift alerts fire together. The
          out-of-range alert is what tells a data bug from a behavior change.
    seed
        Random seed for the draw.

    Returns
    -------
    DataFrame
        The batch, with the same columns as ``users``.
    """

    if scenario not in SCENARIOS:
        raise ValueError(f"scenario must be one of {SCENARIOS}")
    if not 1 <= size <= 1000:
        raise ValueError("size must be between 1 and 1,000")
    rng = np.random.default_rng(seed)
    chosen = rng.choice(len(users), size=min(size, len(users)), replace=False)
    batch = users.iloc[chosen].copy()
    if scenario == SCENARIOS[1]:
        for column in ("sessions", "drives", "activity_days", "driving_days"):
            batch[column] = (batch[column] // 2).astype(int)
    elif scenario == SCENARIOS[2]:
        batch["driven_km_drives"] = batch["driven_km_drives"] * 1000.0
    return batch


@dataclass(frozen=True)
class Alert:
    """One monitoring rule and its current state.

    Attributes
    ----------
    name
        The alert's name in ``docs/OPERATIONS.md``.
    status
        ``"ok"``, ``"alert"``, or ``"no data"``.
    observed
        What the log currently shows.
    rule
        The threshold that raises the alert.
    response
        What to do when it fires.
    """

    name: str
    status: Literal["ok", "alert", "no data"]
    observed: str
    rule: str
    response: str


def evaluate_alerts(
    summary: dict[str, Any],
    health: dict[str, Any] | None,
    *,
    launch_share_flagged: float,
    launch_mean_probability: float,
) -> list[Alert]:
    """Apply the alert rules of ``docs/OPERATIONS.md`` to the prediction log.

    Parameters
    ----------
    summary
        The body of ``GET /monitoring/summary``.
    health
        The body of ``GET /health``, or ``None`` if the API is down.
    launch_share_flagged, launch_mean_probability
        The launch values measured on the test users.

    Returns
    -------
    list of Alert
        Health, flag-rate shift, version comparison, score drift, and
        out-of-range inputs, in that order.
    """

    alerts = []
    if health is None:
        alerts.append(
            Alert(
                "Health degraded",
                "alert",
                "API not reachable",
                "/health must answer with status ok",
                "Start the service; check the bundle and log paths",
            )
        )
    else:
        status = str(health.get("status"))
        alerts.append(
            Alert(
                "Health degraded",
                "ok" if status == "ok" else "alert",
                f"status {status}, prediction log {health.get('prediction_log')}",
                "/health must answer with status ok",
                "Restore write access to the prediction log, then re-run the batch",
            )
        )
    if not summary.get("predictions"):
        for name, rule in (
            ("Flag rate shift", "share flagged within 15-40%"),
            ("Version comparison", "a new version within 10 points of the previous"),
            ("Score drift", "mean probability within 0.05 of launch"),
            ("Out-of-range inputs", "at most 5% of users with an input out of range"),
        ):
            alerts.append(Alert(name, "no data", "nothing logged yet", rule, ""))
        return alerts

    share = float(summary["share_flagged"])
    alerts.append(
        Alert(
            "Flag rate shift",
            "ok" if 0.15 <= share <= 0.40 else "alert",
            f"{share:.1%} flagged (launch {launch_share_flagged:.1%})",
            "share flagged within 15-40%",
            "Bad release: roll back. Population change: confirm with the PM",
        )
    )
    versions = summary.get("by_model_version", [])
    if len(versions) < 2:
        alerts.append(
            Alert(
                "Version comparison",
                "ok",
                f"one version logged ({versions[0]['model_version']})"
                if versions
                else "no versions logged",
                "a new version within 10 points of the previous",
                "Roll back to the previous bundle",
            )
        )
    else:
        previous, latest = versions[-2], versions[-1]
        gap = abs(float(latest["share_flagged"]) - float(previous["share_flagged"]))
        alerts.append(
            Alert(
                "Version comparison",
                "ok" if gap <= 0.10 else "alert",
                f"{latest['model_version']} vs {previous['model_version']}: "
                f"{gap:.1%} apart",
                "a new version within 10 points of the previous",
                "Roll back to the previous bundle",
            )
        )
    mean = float(summary["mean_churn_probability"])
    alerts.append(
        Alert(
            "Score drift",
            "ok" if abs(mean - launch_mean_probability) <= 0.05 else "alert",
            f"mean probability {mean:.3f} (launch {launch_mean_probability:.3f})",
            "mean probability within 0.05 of launch",
            "Pause automated outreach; check the input distributions",
        )
    )
    outside = float(summary["share_with_out_of_range_inputs"])
    alerts.append(
        Alert(
            "Out-of-range inputs",
            "ok" if outside <= 0.05 else "alert",
            f"{outside:.1%} of users",
            "at most 5% of users with an input out of range",
            "Fix the upstream data; do not trust flags for those users",
        )
    )
    return alerts


def population_stability(expected: np.ndarray, actual: np.ndarray) -> float:
    """PSI of ``actual`` against ``expected``, with ``expected``'s deciles as bins.

    Parameters
    ----------
    expected
        Reference values (development users).
    actual
        Values to compare (logged users).

    Returns
    -------
    float
        The population stability index; 0 means identical bin shares.
    """

    reference = np.asarray(expected, dtype=float)
    current = np.asarray(actual, dtype=float)
    if reference.size == 0 or current.size == 0:
        raise ValueError("both samples must be nonempty")
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, 11)))
    inner = edges[1:-1]
    e = np.bincount(
        np.searchsorted(inner, reference, side="right"), minlength=inner.size + 1
    )
    a = np.bincount(
        np.searchsorted(inner, current, side="right"), minlength=inner.size + 1
    )
    e_share = np.clip(e / e.sum(), 1e-4, None)
    a_share = np.clip(a / a.sum(), 1e-4, None)
    return float(np.sum((a_share - e_share) * np.log(a_share / e_share)))


def logged_usage(recent: list[dict[str, Any]]) -> pd.DataFrame:
    """Usage inputs of logged predictions, one row per scored user."""

    return pd.DataFrame([entry["features"] for entry in recent])


def drift_table(development: pd.DataFrame, logged: pd.DataFrame) -> pd.DataFrame:
    """Compare the main churn drivers of logged users with development users.

    Parameters
    ----------
    development
        Development users with the usage columns.
    logged
        Usage of logged predictions (see :func:`logged_usage`).

    Returns
    -------
    DataFrame
        Per driver: development median, logged median, PSI, and a reading
        (stable, moderate shift, or major shift).
    """

    rows = []
    for column in DRIFT_FEATURES:
        psi = population_stability(development[column], logged[column])
        reading = (
            "stable" if psi < 0.1 else "moderate shift" if psi < 0.25 else "major shift"
        )
        rows.append(
            {
                "driver": column,
                "development median": float(development[column].median()),
                "logged median": float(logged[column].median()),
                "PSI": psi,
                "reading": reading,
            }
        )
    return pd.DataFrame(rows).set_index("driver")
