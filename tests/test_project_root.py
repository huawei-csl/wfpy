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
    # The import path keeps a Python project's root (none here) and adds it.
    assert _discover_project_root(src) is None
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


_IMPORTS_THE_REPOSITORYS_LIB = """
from mylib import X
from wfpy import Port, action, connect, task, workflow


@task
class Times:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x * X


@workflow(inputs={"In": int}, outputs={"Out": int})
def w():
    times = Times()
    connect("In", times.In)
    connect(times.Out, "Out")
"""


def test_a_wfpy_below_a_repository_keeps_the_repositorys_root_on_the_import_path(
    tmp_path: Path,
) -> None:
    """`repo/pyproject.toml`, `repo/mylib/`, `repo/proj/.wfpy/`, and a workflow
    in `repo/proj/flows/` that imports `mylib`: the `.wfpy` made `proj` the
    root of the import path in place of `repo`, and `mylib` was not found.
    The connectors' and the instances' root is `proj`, the nearest."""
    repo = tmp_path / "repo"
    (repo / "mylib").mkdir(parents=True)
    (repo / "pyproject.toml").write_text('[project]\nname = "repo"\n')
    (repo / "mylib" / "__init__.py").write_text("X = 6\n")
    (repo / "proj" / ".wfpy").mkdir(parents=True)
    (repo / "proj" / "flows").mkdir()
    flow = repo / "proj" / "flows" / "w.py"
    flow.write_text(_IMPORTS_THE_REPOSITORYS_LIB)
    paths = _module_search_paths(flow)
    assert repo.resolve() in paths and (repo / "proj").resolve() in paths
    assert connectors.workspace_root(flow) == (repo / "proj").resolve()
    assert project_top(flow.parent) == (repo / "proj").resolve()
    done = subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", str(flow)]
        + ["-i", "In=7", "--out-dir", str(tmp_path / "out"), "--run-id", "r"],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert "Out: 42" in done.stdout


def test_a_file_named_wfpy_is_no_projects_root(project: Path) -> None:
    (project / ".wfpy" / "connectors.toml").unlink()
    (project / ".wfpy").rmdir()
    (project / ".wfpy").write_text("")
    src = project / "src"
    for root in (
        connectors.workspace_root(src),
        type_templates.workspace_root(src),
        project_top(src),
    ):
        assert root is None or root not in (project, project.resolve())
    assert project not in _module_search_paths(src / "flow.py")


@pytest.mark.parametrize("where", ["home", "above-home", "config-holder"])
def test_a_wfpy_in_the_users_own_folders_makes_no_project(
    where: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The IDE writes `.wfpy/connectors.toml` in whatever folder it opened: one
    in the home folder (or above it, or in a folder that holds the user's
    configuration folder) made that folder the project of everything under
    it, and the user's own connectors file a file of the project, its
    `download = true` refused."""
    top = tmp_path / "top"
    home = top / "home"
    holder = tmp_path / "elsewhere"
    config = holder / "config"
    flows = home / "work" / "flows"
    flows.mkdir(parents=True)
    config.joinpath("wfpy").mkdir(parents=True)
    config.joinpath("wfpy", "connectors.toml").write_text(
        '[models.vega]\nmodel = "org/vega"\ndownload = true\n'
    )
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config) if where == "config-holder" else "")
    if where != "config-holder":
        monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
        (home / ".config" / "wfpy").mkdir(parents=True)
        (home / ".config" / "wfpy" / "connectors.toml").write_text(
            '[models.vega]\nmodel = "org/vega"\ndownload = true\n'
        )
    marked = {"home": home, "above-home": top, "config-holder": holder}[where]
    (marked / ".wfpy").mkdir()
    (marked / ".wfpy" / "connectors.toml").write_text("")
    if where == "config-holder":
        flows = holder / "flows"
        flows.mkdir()
    for folder in (flows, *flows.parents):
        if (folder / "pyproject.toml").is_file() or (folder / ".git").exists():
            pytest.skip(f"{folder} holds a pyproject.toml or a .git")
    assert connectors.workspace_root(flows) is None
    assert project_top(flows) is None
    assert marked.resolve() not in _module_search_paths(flows / "flow.py")
    models = connectors.load_models(flows)
    assert models["vega"].download is True
    # Below it, a `.wfpy` of a folder of its own is a project.
    (flows / ".wfpy").mkdir()
    assert connectors.workspace_root(flows) == flows.resolve()


def test_the_file_systems_root_is_no_project_by_its_wfpy() -> None:
    assert not connectors.holds_a_workspace(Path(os.path.abspath(os.sep)))


def _wfpy(argv: list[str], cwd: Path, home: Path) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
        capture_output=True,
        text=True,
        cwd=cwd,
        env={
            **os.environ,
            "HOME": str(home),
            "XDG_CONFIG_HOME": str(home / ".config"),
            "HF_HUB_OFFLINE": "1",
        },
        timeout=120,
    )


def test_a_project_in_the_home_folder_is_said_unread_once_and_the_advice_works(
    tmp_path: Path,
) -> None:
    """A project kept in the home folder itself, with only its `.wfpy`:
    its `.wfpy/connectors.toml` is not read (a `.wfpy` there marks no
    project), and `wfpy run` says so in one line, once, with the remedy: a
    folder of its own below the home folder. Followed, the project's file
    is read and the person's own `download = true` still counts; the home
    folder made a project instead (a `pyproject.toml` in it, as the line
    said before) puts their settings inside the project, which refuses it."""
    home = tmp_path / "home"
    (home / ".wfpy").mkdir(parents=True)
    (home / ".wfpy" / "connectors.toml").write_text('[models.fakey]\nengine = "fake"\n')
    (home / ".config" / "wfpy").mkdir(parents=True)
    users = home / ".config" / "wfpy" / "connectors.toml"
    users.write_text('[models.vega]\nmodel = "org/vega"\ndownload = true\n')
    (home / "flow.py").write_text(_FLOW.replace("vega", "fakey"))
    for folder in home.parents:
        if (folder / "pyproject.toml").is_file() or (folder / ".git").exists():
            pytest.skip(f"{folder} holds a pyproject.toml or a .git")
    argv = ["run", "flow.py", "-i", "Subject=a fox", "--out-dir", str(tmp_path / "out")]
    done = _wfpy([*argv, "--run-id", "r"], home, home)
    said = [line for line in done.stderr.splitlines() if "is not read" in line]
    assert said == [
        f"wfpy: {home / '.wfpy' / 'connectors.toml'} is not read: a .wfpy in the home "
        "folder, above it, or holding the configuration folder marks no project (it is the "
        f"wfpy IDE's file of a folder it opened), and {home} is not to be made one: this "
        f"machine's settings ({users}) would then be inside the project, where their "
        "download = true counts for nothing. Keep the project in a folder of its own below "
        "the home folder: its workflows, its .wfpy, and a pyproject.toml or a .git beside "
        "the .wfpy"
    ], done.stderr
    assert done.returncode != 0

    # The advice followed: the project's file is read, the person's grant kept.
    project = home / "fox"
    project.mkdir()
    (home / "flow.py").rename(project / "flow.py")
    (home / ".wfpy").rename(project / ".wfpy")
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    done = _wfpy([*argv, "--run-id", "followed"], project, home)
    assert done.returncode == 0, done.stdout + done.stderr
    assert "is not read" not in done.stderr
    assert "model=fakey, engine=fake" in done.stdout, done.stdout
    listed = _wfpy(["models", "list"], project, home)
    assert listed.returncode == 0, listed.stderr
    (vega,) = [line.split() for line in listed.stdout.splitlines() if line.startswith("vega ")]
    assert vega[:4] == ["vega", "diffusers", "default", "yes"]

    # What the line no longer advises: the home folder made the project.
    (project / ".wfpy").rename(home / ".wfpy")
    (project / "pyproject.toml").rename(home / "pyproject.toml")
    listed = _wfpy(["models", "list"], home, home)
    assert listed.returncode != 0
    assert "the user's connectors file is inside the project" in listed.stderr
