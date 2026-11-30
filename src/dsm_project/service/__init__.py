"""Prediction service entry points."""

from dsm_project.service.app import create_app
from dsm_project.service.churn import create_churn_app

__all__ = ["create_app", "create_churn_app"]
