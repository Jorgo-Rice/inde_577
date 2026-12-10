"""Structural safeguards for the repository layout and project documents."""

import tomllib
from importlib.metadata import version
from pathlib import Path

import nbformat

import dsm_project

ROOT = Path(__file__).parents[1]


def test_required_project_documents_exist() -> None:
    required = (
        "README.md",
        "PROJECT_CHECKLIST.md",
        "docs/course/README.md",
        "docs/course/ASSIGNMENT.md",
        "docs/course/NOTEBOOK_CASE_STUDY_STANDARD.md",
        "docs/DATASET_CARD_CALIFORNIA.md",
        "docs/COURSE_PACKAGE_PROVENANCE.md",
        "src/dsm_project/README.md",
        "src/dsm_project/algorithms/README.md",
        "docs/PRODUCT_CONTRACT.md",
        "docs/DATASET_CARD.md",
        "docs/MODEL_CARD.md",
        "docs/OPERATIONS.md",
        "docs/RELEASE_NOTES.md",
        "notebooks/README.md",
        "Dockerfile",
        "compose.yaml",
        "src/dsm_project/algorithms/student/README.md",
    )
    for relative_path in required:
        assert (ROOT / relative_path).is_file(), relative_path


def test_student_notebooks_replace_template_prompts() -> None:
    project_notebooks = sorted((ROOT / "notebooks").glob("*.ipynb"))
    assert project_notebooks
    for path in project_notebooks:
        notebook = nbformat.read(path, as_version=4)
        markdown = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "markdown"
        )
        code = "\n".join(
            cell.source for cell in notebook.cells if cell.cell_type == "code"
        )
        assert "STUDENT WORK" not in markdown, path.name
        assert "configs/example.toml" not in code, path.name
        assert notebook.metadata.kernelspec.name == "dsm-project"


def test_sensitive_and_generated_paths_are_ignored() -> None:
    ignore = (ROOT / ".gitignore").read_text()
    for pattern in (".env", ".venv/", "data/local/*", "artifacts/*"):
        assert pattern in ignore


def test_versions_agree_and_the_release_is_documented() -> None:
    """A release tag is checked against these, so they must never drift apart."""

    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert dsm_project.__version__ == project["version"]
    assert version(project["name"]) == project["version"]
    notes = (ROOT / "docs/RELEASE_NOTES.md").read_text()
    assert f"\n## v{project['version']} " in notes
