"""The folder that holds `.wfpy` is a project root by itself.

A project with no `pyproject.toml` and no `.git` above its `.wfpy` folder was
not found: its `.wfpy/connectors.toml` was not read, and a model name its
workflow writes was taken as a hub id instead of its `[models.<name>]` table,
so the run tried to load a model nobody named. Every reader of the project
root finds it now: the import path of `wfpy run`, the connectors and models,
the templates, a workflow instance's project, the skills' search.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest

from wfpy import _generation_runtime as gen
from wfpy import connectors, type_templates
from wfpy._agent_prompt_runtime import _project, _repository_root
from wfpy._workflow_instance import project_top
from wfpy.cli import _discover_project_root, _module_search_paths

_FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="{in.Subject}", transport="local", model="vega")
class Paint:
    class Ports:
        Subject = Port[str](direction="in")
        Image = Port[File](direction="out", ext=".png")


@workflow(inputs={"Subject": str}, outputs={"Image": File(ext=".png")})
def flow():
    paint = Paint()
    connect("Subject", paint.Subject)
    connect(paint.Image, "Image")
"""


@pytest.fixture
def project(tmp_path: Path) -> Path:
    """A project of a `.wfpy` folder and a workflow in `src/`, with neither a
    `pyproject.toml` nor a `.git` in it or above it."""
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True)
    (root / ".wfpy" / "connectors.toml").write_text('[models.vega]\nengine = "fake"\n')
    (root / "src").mkdir()
    (root / "src" / "flow.py").write_text(_FLOW)
    for folder in (root, *root.parents):
        if (folder / "pyproject.toml").is_file() or (folder / ".git").exists():
            pytest.skip(f"{folder} holds a pyproject.toml or a .git")
    return root


def test_every_reader_finds_the_folder_that_holds_wfpy(project: Path) -> None:
    src = project / "src"
    assert connectors.workspace_root(src / "flow.py") == project
    assert type_templates.workspace_root(src / "flow.py") == project
    assert _discover_project_root(src) == project
    assert project in _module_search_paths(src / "flow.py")
    assert project_top(src) == project
    if _repository_root(src) is None:
        # Started in a folder outside it, the skills are still searched from
        # the workflow's folder up to the root.
        elsewhere = project.parent / "elsewhere"
        elsewhere.mkdir()
        assert _project(src.resolve(), elsewhere.resolve()).top == project.resolve()


def test_a_model_name_is_the_projects_table(project: Path) -> None:
    spec = type("S", (), {"model": "vega", "options": {}})
    resolved = gen.resolve(spec, {"source_path": str(project / "src" / "flow.py")})
    assert (resolved.model.engine, resolved.model.name) == ("fake", "vega")


def test_wfpy_run_loads_the_projects_model_not_a_hub_id(project: Path, tmp_path: Path) -> None:
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from wfpy.cli import main; main()",
            "run",
            "src/flow.py",
            "-i",
            "Subject=a fox",
            "--out-dir",
            str(tmp_path / "out"),
            "--run-id",
            "r",
        ],
        capture_output=True,
        text=True,
        cwd=project,
        env={
            **os.environ,
            "XDG_CONFIG_HOME": str(tmp_path / "config"),
            "HF_HUB_OFFLINE": "1",
        },
        timeout=120,
    )
    assert done.returncode == 0, done.stdout + done.stderr
    assert "model=vega, engine=fake" in done.stdout, done.stdout
    assert (tmp_path / "out" / "r" / "Image.png").is_file()
