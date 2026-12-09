"""Execute every supplied notebook from top to bottom."""

import subprocess
import sys
from pathlib import Path

import nbformat
import pytest
from jupyter_client.kernelspec import KernelSpecManager, NoSuchKernel
from nbclient import NotebookClient

PROJECT_ROOT = Path(__file__).parents[1]
NOTEBOOKS = sorted((PROJECT_ROOT / "notebooks").glob("*.ipynb"))
KERNEL_NAME = "dsm-project"


@pytest.fixture(scope="module")
def project_kernel() -> str:
    """Return the notebook kernel name, registering it if setup was skipped.

    ``scripts/setup_project.py`` normally registers the kernel. Someone who
    runs the tests straight after ``uv sync`` has skipped that step, so the
    same kernel is registered inside the project environment here rather
    than every notebook failing with ``NoSuchKernel``.
    """

    try:
        KernelSpecManager().get_kernel_spec(KERNEL_NAME)
    except NoSuchKernel:
        if sys.prefix == sys.base_prefix:
            pytest.fail(
                "The 'dsm-project' kernel is not registered. Run "
                "`uv run python scripts/setup_project.py`, then rerun the tests."
            )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "ipykernel",
                "install",
                "--prefix",
                sys.prefix,
                "--name",
                KERNEL_NAME,
                "--display-name",
                "DSM Project",
            ],
            check=True,
            capture_output=True,
        )
    return KERNEL_NAME


def test_project_notebooks_are_present() -> None:
    assert len(NOTEBOOKS) >= 10


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_has_case_study_structure(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    markdown = [cell for cell in notebook.cells if cell.cell_type == "markdown"]
    code = [cell for cell in notebook.cells if cell.cell_type == "code"]
    source = "\n".join(cell.source for cell in code)

    assert len(markdown) >= 3
    assert len(code) >= 2
    assert markdown[0].source.startswith("# ")
    assert "dsm_project" in source


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_math_delimiters_are_balanced(notebook_path: Path) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    for cell in notebook.cells:
        if cell.cell_type != "markdown":
            continue
        lines = [line.strip() for line in cell.source.splitlines()]
        assert "[" not in lines, "Use $$ rather than a bare [ math delimiter"
        assert "]" not in lines, "Use $$ rather than a bare ] math delimiter"
        assert cell.source.count("$$") % 2 == 0


def _missing_local_data(notebook) -> list[str]:
    """Return required uncommitted data files that are absent on this machine.

    A notebook that analyzes data which may not be redistributed declares it
    in ``metadata.dsm_project.requires_local_data``. CI (which never has those
    files) skips its execution; a machine with the data runs it in full.
    """

    required = notebook.metadata.get("dsm_project", {}).get("requires_local_data", [])
    return [path for path in required if not (PROJECT_ROOT / path).is_file()]


@pytest.mark.parametrize("notebook_path", NOTEBOOKS, ids=lambda path: path.name)
def test_notebook_executes_from_a_clean_kernel(
    notebook_path: Path, project_kernel: str
) -> None:
    notebook = nbformat.read(notebook_path, as_version=4)
    missing = _missing_local_data(notebook)
    if missing:
        pytest.skip(f"local data not present: {', '.join(missing)}")
    client = NotebookClient(
        notebook,
        timeout=180,
        kernel_name=project_kernel,
        resources={"metadata": {"path": str(PROJECT_ROOT)}},
    )

    client.execute()
