"""SQLite log of every served churn prediction.

Each scored user becomes one row: when it was scored, which model version
scored it, the usage inputs, the churn probability, the outreach flag, the
segment, and any inputs outside the training range. The log answers the
operational questions a PM or an on-call engineer asks after deployment:
how many users were scored, what share was flagged, whether inputs are
drifting outside what the model has seen, and which model produced a given
score.

The log holds usage measurements and scores only. ``user_id`` is whatever
arbitrary reference the caller sends (it should never be a name, email, or
other personal identifier). A new connection is opened per operation, so the
log is safe to use from the API's worker threads.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS predictions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    request_id TEXT NOT NULL,
    scored_at TEXT NOT NULL,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    user_id TEXT,
    features TEXT NOT NULL,
    churn_probability REAL NOT NULL,
    flagged INTEGER NOT NULL,
    segment TEXT NOT NULL,
    out_of_range TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS predictions_request ON predictions (request_id);
CREATE INDEX IF NOT EXISTS predictions_scored_at ON predictions (scored_at);
"""


@dataclass(frozen=True)
class LoggedPrediction:
    """One scored user, as written to the log."""

    request_id: str
    scored_at: str
    model_name: str
    model_version: str
    user_id: str | None
    features: dict[str, Any]
    churn_probability: float
    flagged: bool
    segment: str
    out_of_range: list[str]


class PredictionLog:
    """Append-only prediction log in one SQLite file."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as connection:
            connection.executescript(SCHEMA)

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        with closing(sqlite3.connect(self.path)) as connection, connection:
            connection.row_factory = sqlite3.Row
            yield connection

    def record(self, predictions: Sequence[LoggedPrediction]) -> None:
        """Write a batch of predictions in one transaction (all or nothing)."""

        rows = [
            (
                p.request_id,
                p.scored_at,
                p.model_name,
                p.model_version,
                p.user_id,
                json.dumps(p.features, sort_keys=True),
                float(p.churn_probability),
                int(p.flagged),
                p.segment,
                json.dumps(list(p.out_of_range)),
            )
            for p in predictions
        ]
        with self._connect() as connection:
            connection.executemany(
                "INSERT INTO predictions (request_id, scored_at, model_name, "
                "model_version, user_id, features, churn_probability, flagged, "
                "segment, out_of_range) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                rows,
            )

    def recent(self, limit: int = 20) -> list[LoggedPrediction]:
        """The most recent predictions, newest first."""

        if not isinstance(limit, int) or limit < 1:
            raise ValueError("limit must be a positive integer")
        with self._connect() as connection:
            rows = connection.execute(
                "SELECT * FROM predictions ORDER BY id DESC LIMIT ?", (limit,)
            ).fetchall()
        return [
            LoggedPrediction(
                request_id=row["request_id"],
                scored_at=row["scored_at"],
                model_name=row["model_name"],
                model_version=row["model_version"],
                user_id=row["user_id"],
                features=json.loads(row["features"]),
                churn_probability=row["churn_probability"],
                flagged=bool(row["flagged"]),
                segment=row["segment"],
                out_of_range=json.loads(row["out_of_range"]),
            )
            for row in rows
        ]

    def is_writable(self) -> bool:
        """Whether a prediction could be recorded right now.

        Rewrites the database header's ``user_version`` with its own value
        inside a transaction and rolls it back, so nothing changes, but a
        read-only file, a missing directory, or a locked database shows up in
        ``/health`` before a ``/score`` fails. (Taking the write lock alone does
        not detect a read-only file; a write is needed.)
        """

        try:
            with closing(sqlite3.connect(self.path, isolation_level=None)) as db:
                db.execute("BEGIN IMMEDIATE")
                version = int(db.execute("PRAGMA user_version").fetchone()[0])
                db.execute(f"PRAGMA user_version = {version}")
                db.execute("ROLLBACK")
        except sqlite3.Error:
            return False
        return True

    def summary(self) -> dict[str, Any]:
        """Totals for monitoring: volume, flag rate, scores, segments, drift.

        ``by_model_version`` repeats the flag rate and mean probability per
        model version, so a newly deployed version can be compared with the
        one it replaced even while their predictions share one log.
        """

        with self._connect() as connection:
            totals = connection.execute(
                "SELECT COUNT(*) AS predictions, "
                "COUNT(DISTINCT request_id) AS requests, "
                "AVG(flagged) AS share_flagged, "
                "AVG(churn_probability) AS mean_churn_probability, "
                "AVG(out_of_range != '[]') AS share_with_out_of_range_inputs, "
                "MIN(scored_at) AS first_scored_at, "
                "MAX(scored_at) AS last_scored_at "
                "FROM predictions"
            ).fetchone()
            segments = connection.execute(
                "SELECT segment, COUNT(*) AS users, AVG(flagged) AS share_flagged "
                "FROM predictions GROUP BY segment ORDER BY segment"
            ).fetchall()
            versions = connection.execute(
                "SELECT model_version, COUNT(*) AS predictions, "
                "AVG(flagged) AS share_flagged, "
                "AVG(churn_probability) AS mean_churn_probability "
                "FROM predictions GROUP BY model_version ORDER BY model_version"
            ).fetchall()
            ranges = connection.execute(
                "SELECT value AS feature, COUNT(*) AS predictions "
                "FROM predictions, json_each(predictions.out_of_range) "
                "GROUP BY value ORDER BY predictions DESC, value"
            ).fetchall()
        return {
            **dict(totals),
            "by_segment": [dict(row) for row in segments],
            "by_model_version": [dict(row) for row in versions],
            "out_of_range_inputs": [dict(row) for row in ranges],
        }
