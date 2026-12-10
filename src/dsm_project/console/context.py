"""Load what the retention console shows: data, the promoted model, and its scores.

The console works on the same seeded split as every notebook. Development
users (75%) describe the population the model and segments were fitted on;
the 3,575 test users (25%) stand in for "this month's users": the model has
never seen them, so every score, plan, and chart built from them is an
honest preview of how the model behaves on new users.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from dsm_project.churn_model import ChurnScorer, load_churn_scorer
from dsm_project.config import ProjectConfig, load_config
from dsm_project.data import load_project_dataset
from dsm_project.data.waze import USAGE_COLUMNS
from dsm_project.experiments import split_supervised_task

DEFAULT_CONFIG = "configs/waze.toml"
DEFAULT_ARTIFACT = "artifacts/student-softmax-churn-1.0.0"
DEFAULT_EVIDENCE = "reports/model_evidence.json"
DEFAULT_API_URL = "http://127.0.0.1:8000"
USER_COLUMNS = ("ID", *USAGE_COLUMNS, "device")


class ConsoleSetupError(RuntimeError):
    """A missing or invalid input, with the command or step that fixes it.

    Parameters
    ----------
    problem
        What is missing or wrong, in plain words.
    fix
        The command or step that resolves it.
    """

    def __init__(self, problem: str, fix: str) -> None:
        super().__init__(f"{problem} Fix: {fix}")
        self.problem = problem
        self.fix = fix


@dataclass(frozen=True)
class ConsolePaths:
    """Where the console finds its inputs.

    Each path can be overridden with an environment variable, so the same
    app runs on the real data locally and on the constructed fixture in tests.

    Attributes
    ----------
    config
        Project configuration (``DSM_CONSOLE_CONFIG``).
    artifact
        Churn model bundle directory (``DSM_CONSOLE_ARTIFACT``).
    evidence
        Model-comparison results file (``DSM_CONSOLE_EVIDENCE``).
    api_url
        Base URL of the churn API (``DSM_API_URL``).
    """

    config: Path
    artifact: Path
    evidence: Path
    api_url: str

    @classmethod
    def from_environment(cls, root: Path | None = None) -> ConsolePaths:
        """Read the paths from the environment, relative to ``root``."""

        base = root if root is not None else Path.cwd()

        def resolve(variable: str, default: str) -> Path:
            path = Path(os.environ.get(variable, default))
            return path if path.is_absolute() else base / path

        return cls(
            config=resolve("DSM_CONSOLE_CONFIG", DEFAULT_CONFIG),
            artifact=resolve("DSM_CONSOLE_ARTIFACT", DEFAULT_ARTIFACT),
            evidence=resolve("DSM_CONSOLE_EVIDENCE", DEFAULT_EVIDENCE),
            api_url=os.environ.get("DSM_API_URL", DEFAULT_API_URL).rstrip("/"),
        )


@dataclass(frozen=True)
class ConsoleData:
    """Users, labels, and scores shared by every console page.

    Attributes
    ----------
    config
        The loaded project configuration.
    scorer
        The promoted churn model bundle, loaded through the same function as
        the API.
    all_users
        Every labeled user: ``ID``, the ten usage columns, ``device``, and
        ``churned`` (1 if the user churned).
    development
        The development users (rows of ``all_users``).
    test
        The test users with the model's output added: ``churn_probability``,
        ``flagged_for_outreach``, ``segment``, and ``out_of_range``.
    """

    config: ProjectConfig
    scorer: ChurnScorer
    all_users: pd.DataFrame
    development: pd.DataFrame
    test: pd.DataFrame

    @property
    def launch_share_flagged(self) -> float:
        """Share of test users flagged at the frozen threshold."""

        return float(self.test["flagged_for_outreach"].mean())

    @property
    def launch_mean_probability(self) -> float:
        """Mean churn probability over the test users."""

        return float(self.test["churn_probability"].mean())


def load_console_data(config_path: str | Path, artifact: str | Path) -> ConsoleData:
    """Load the data, the split, and the model, and score the test users.

    Parameters
    ----------
    config_path
        Project configuration file.
    artifact
        Churn model bundle directory.

    Returns
    -------
    ConsoleData
        Everything the pages need, computed once.

    Raises
    ------
    ConsoleSetupError
        If the configuration, the data file, or the model bundle is missing
        or invalid. The error names the command that fixes it.
    """

    try:
        config = load_config(config_path)
    except FileNotFoundError as error:
        raise ConsoleSetupError(
            f"The configuration {config_path} was not found.",
            "run the app from the repository root, or set DSM_CONSOLE_CONFIG.",
        ) from error
    try:
        dataset = load_project_dataset(config)
    except (FileNotFoundError, ValueError) as error:
        raise ConsoleSetupError(
            f"The Waze data could not be loaded ({error}).",
            "download the CSV to data/local/waze_dataset.csv as described in "
            "data/README.md.",
        ) from error
    try:
        scorer = load_churn_scorer(artifact)
    except (FileNotFoundError, ValueError) as error:
        raise ConsoleSetupError(
            f"The churn model bundle at {artifact} could not be loaded ({error}).",
            "uv run python scripts/train_churn_model.py",
        ) from error

    split = split_supervised_task(dataset, config, task_name="classification")
    observations = dataset.observations
    all_users = observations.loc[:, [*USER_COLUMNS, "churned"]].copy()
    development = all_users.loc[split.train_features.index]
    test = all_users.loc[split.test_features.index].copy()
    scores = scorer.score(test.loc[:, [*USAGE_COLUMNS, "device"]])
    test = test.join(scores)
    return ConsoleData(
        config=config,
        scorer=scorer,
        all_users=all_users,
        development=development,
        test=test,
    )


def usage_of(users: pd.DataFrame) -> pd.DataFrame:
    """Return the ten usage columns and ``device``, as the scorer expects."""

    return users.loc[:, [*USAGE_COLUMNS, "device"]]


def churn_rate(users: pd.DataFrame) -> float:
    """Share of ``users`` who churned."""

    return float(np.mean(users["churned"]))
