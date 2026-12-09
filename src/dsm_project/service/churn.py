"""Churn-risk API: score Waze users with the promoted model and log every score.

Endpoints
---------
``GET /health``
    Liveness, whether the prediction log can be written (``"degraded"`` when
    it cannot, since scoring would then fail), and the identity of the model
    being served.
``GET /model``
    The bundle's metadata: version, threshold policy, test results, data
    checksum, source revision, segments, and training input ranges.
``POST /score``
    Validates up to 1,000 users' usage data and returns, for each, the churn
    probability, whether to contact them (at the frozen threshold), their
    behavior segment, and any inputs outside the training range. Every scored
    user is written to the SQLite prediction log before the response is sent;
    if the log cannot be written, the request fails rather than serving an
    unrecorded score.
``GET /monitoring/summary`` and ``GET /monitoring/recent``
    Read the prediction log: volume, flag rate, segment mix, out-of-range
    inputs, and the latest scores.
"""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, Self
from uuid import uuid4

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, model_validator

from dsm_project.churn_model import load_churn_scorer
from dsm_project.data.waze import USAGE_COLUMNS
from dsm_project.monitoring import LoggedPrediction, PredictionLog

LOGGER = logging.getLogger("dsm_project.service.churn")


def _count(description: str, *, maximum: int | None = None) -> Any:
    return Field(ge=0, le=maximum, description=description)


def _amount(description: str) -> Any:
    return Field(ge=0, allow_inf_nan=False, description=description)


class WazeUser(BaseModel):
    """One user's usage, in the same units as the training data."""

    model_config = ConfigDict(extra="forbid")

    user_id: str | None = Field(
        default=None,
        max_length=64,
        description="Optional arbitrary reference echoed back; never personal data",
    )
    sessions: int = _count("App opens this month")
    drives: int = _count("Drives of at least 1 km this month")
    total_sessions: float = _amount("Estimated sessions since onboarding")
    n_days_after_onboarding: int = _count("Days since the user signed up")
    total_navigations_fav1: int = _count("Lifetime navigations to favorite place 1")
    total_navigations_fav2: int = _count("Lifetime navigations to favorite place 2")
    driven_km_drives: float = _amount("Kilometers driven this month")
    duration_minutes_drives: float = _amount("Minutes driven this month")
    activity_days: int = _count("Days the app was opened this month", maximum=31)
    driving_days: int = _count("Days with at least one drive this month", maximum=31)
    device: Literal["Android", "iPhone"]

    @model_validator(mode="after")
    def _consistent(self) -> Self:
        if self.driving_days > self.activity_days:
            raise ValueError("driving_days cannot exceed activity_days")
        if self.drives > self.sessions:
            raise ValueError("drives cannot exceed sessions")
        return self


class ScoreRequest(BaseModel):
    """A batch of 1 to 1,000 users to score."""

    model_config = ConfigDict(extra="forbid")

    users: list[WazeUser] = Field(min_length=1, max_length=1_000)


class ModelIdentity(BaseModel):
    """The model that produced a response, and its outreach threshold."""

    name: str
    version: str
    decision_threshold: float


class UserScore(BaseModel):
    """One user's churn probability, outreach flag, segment, and range warnings."""

    user_id: str | None
    churn_probability: float
    flagged_for_outreach: bool
    segment: str
    out_of_range: list[str]


class ScoreResponse(BaseModel):
    """Scores for every user in a request, with the request id and model."""

    request_id: str
    model: ModelIdentity
    results: list[UserScore]


def create_churn_app(artifact_directory: str | Path, log_path: str | Path) -> FastAPI:
    """Create the churn API for one model bundle and one prediction log."""

    scorer = load_churn_scorer(artifact_directory)
    prediction_log = PredictionLog(log_path)
    identity = ModelIdentity(
        name=scorer.model_name,
        version=scorer.model_version,
        decision_threshold=scorer.decision_threshold,
    )
    app = FastAPI(
        title="Waze Churn Risk API",
        version=scorer.model_version,
        description="Churn risk, outreach flag, and behavior segment per user.",
    )

    @app.exception_handler(RequestValidationError)
    async def invalid_request(
        request: Request, error: RequestValidationError
    ) -> JSONResponse:
        """Return 422 with where and why a request failed validation."""

        # Report where and why, without echoing the submitted values: they may
        # not be JSON-encodable (Infinity) and do not belong in error logs.
        detail = [
            {"loc": list(item["loc"]), "msg": item["msg"], "type": item["type"]}
            for item in error.errors()
        ]
        return JSONResponse(status_code=422, content={"detail": detail})

    @app.get("/health")
    def health() -> dict[str, Any]:
        """Report service status and whether the prediction log is writable."""

        # "degraded" while the prediction log cannot be written: /score would
        # refuse every request with 503 until the log is restored.
        log_ok = prediction_log.is_writable()
        return {
            "status": "ok" if log_ok else "degraded",
            "prediction_log": "writable" if log_ok else "unavailable",
            "model": identity.model_dump(),
        }

    @app.get("/model")
    def model_metadata() -> dict[str, Any]:
        """Return the metadata saved with the churn model bundle."""

        return dict(scorer.metadata)

    @app.post("/score", response_model=ScoreResponse)
    def score(request: ScoreRequest) -> ScoreResponse:
        """Score each user, log every prediction, and return the results."""

        request_id = str(uuid4())
        records = [user.model_dump() for user in request.users]
        usage = pd.DataFrame(records)
        scored = scorer.score(usage)
        scored_at = datetime.now(tz=UTC).isoformat()
        results = [
            UserScore(
                user_id=record["user_id"],
                churn_probability=float(row.churn_probability),
                flagged_for_outreach=bool(row.flagged_for_outreach),
                segment=str(row.segment),
                out_of_range=list(row.out_of_range),
            )
            for record, row in zip(records, scored.itertuples(), strict=True)
        ]
        try:
            prediction_log.record(
                [
                    LoggedPrediction(
                        request_id=request_id,
                        scored_at=scored_at,
                        model_name=identity.name,
                        model_version=identity.version,
                        user_id=result.user_id,
                        features={
                            column: record[column]
                            for column in (*USAGE_COLUMNS, "device")
                        },
                        churn_probability=result.churn_probability,
                        flagged=result.flagged_for_outreach,
                        segment=result.segment,
                        out_of_range=result.out_of_range,
                    )
                    for record, result in zip(records, results, strict=True)
                ]
            )
        except sqlite3.Error as error:
            LOGGER.error("prediction log unavailable", extra={"request_id": request_id})
            raise HTTPException(
                status_code=503, detail="Prediction log unavailable; nothing scored"
            ) from error
        LOGGER.info(
            "churn scores served",
            extra={
                "request_id": request_id,
                "model_name": identity.name,
                "artifact_version": identity.version,
                "row_count": len(results),
            },
        )
        return ScoreResponse(request_id=request_id, model=identity, results=results)

    @app.get("/monitoring/summary")
    def monitoring_summary() -> dict[str, Any]:
        """Return the drift and outreach figures from the prediction log."""

        return prediction_log.summary()

    @app.get("/monitoring/recent")
    def monitoring_recent(
        limit: int = Query(default=20, ge=1, le=500),
    ) -> list[dict[str, Any]]:
        """Return the most recent logged predictions, newest first."""

        return [asdict(entry) for entry in prediction_log.recent(limit)]

    return app
