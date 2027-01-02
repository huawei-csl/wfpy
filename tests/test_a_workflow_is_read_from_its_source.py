"""A workflow's files are read from their source, never from a compiled copy.

Python takes a compiled copy (``__pycache__``) for the source's while the
source's time, in whole seconds, and its size are the copy's. So a file saved
twice within a second with the same size, with a ``wfpy plan`` between, ran the
old code. Each row here writes that file and that copy, with one time.

The commands run as a person runs them: in a process of their own, with
Python's compiled copies on (``PYTHONDONTWRITEBYTECODE`` hides the fault).
"""

from __future__ import annotations

import importlib
import importlib.machinery
import importlib.util
import json
import os
import py_compile
import subprocess
import sys
import textwrap
import threading
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import pytest

from wfpy import _project_imports as imports

SOURCE = Path(imports.__file__).parents[1]
SAVED_AT = 1_750_000_000

#: A project as the skills lay one out. Each file says a number, 1 in all.
FILES = {
    "pyproject.toml": "",
    "beside.py": "NUMBER = 1\n",
    "bare/part.py": "NUMBER = 1\n",
    "src/__init__.py": "NUMBER = 1\n",
    "src/tasks/__init__.py": "",
    "src/tasks/gives.py": """
        from wfpy import Port, action, task

        NUMBER = 1

        @task
        class Gives:
            class Ports:
                Out = Port[dict](direction="out")

            class Schedule:
                initial = "a"
                transitions = [("a", "go", "b")]

            said: dict

            @action(consumes={}, produces={"Out": 1})
            def go(self):
                from src.tasks import later

                return {"Out": dict(self.said, gives=NUMBER, later=later.NUMBER)}
    """,
    "src/tasks/later.py": "NUMBER = 1\n",
    "src/workflows/__init__.py": "",
    "src/workflows/near.py": "NUMBER = 1\n",
    "src/workflows/child.py": """
        from wfpy import connect, workflow

        import beside
        import src
        from bare import part
        from src.tasks.gives import Gives

        from . import near

        NUMBER = 1

        @workflow(outputs={"Out": dict})
        def child():
            said = dict(beside=beside.NUMBER, part=part.NUMBER, src=src.NUMBER)
            gives = Gives(said=dict(said, near=near.NUMBER, child=NUMBER))
            connect(gives.Out, "Out")
    """,
    "flow.py": """
        from wfpy import connect, workflow

        from src.workflows.child import child

        NUMBER = 1

        @workflow(outputs={"Out": dict})
        def flow():
            c = child()
            connect(c.Out, "Out")

        print("flow says", NUMBER)
    """,
}
#: What says its number in the run's output, by the file that holds it.
SAID_BY = {
    "beside.py": "beside",
    "bare/part.py": "part",
    "src/__init__.py": "src",
    "src/tasks/gives.py": "gives",
    "src/tasks/later.py": "later",
    "src/workflows/near.py": "near",
    "src/workflows/child.py": "child",
}


def _write(project: Path, files: dict[str, str]) -> None:
    for name, text in files.items():
        file = project / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
        os.utime(file, (SAVED_AT, SAVED_AT))


def _save_again(file: Path) -> None:
    """The file compiled, then saved again within the second: 2 for 1."""
    py_compile.compile(
        str(file), invalidation_mode=py_compile.PycInvalidationMode.TIMESTAMP, doraise=True
    )
    before = file.read_text(encoding="utf-8")
    after = before.replace("NUMBER = 1", "NUMBER = 2")
    assert after != before and len(after) == len(before)
    file.write_text(after, encoding="utf-8")
    os.utime(file, (SAVED_AT, SAVED_AT))


def _python(cwd: Path, *argv: str, **env: str) -> subprocess.CompletedProcess[str]:
    kept = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    kept["PYTHONPATH"] = os.pathsep.join([str(SOURCE), env.pop("beside", "")]).rstrip(os.pathsep)
    return subprocess.run(
        [sys.executable, *argv],
        cwd=cwd,
        env={**kept, **env},
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=120,
    )


def _wfpy(cwd: Path, *argv: str, **env: str) -> str:
    """What the command says: a plan's stdout is its document, and what the
    project's files print is on stderr."""
    done = _python(cwd, "-m", "wfpy.cli", *argv, **env)
    assert done.returncode == 0, done.stderr
    return done.stdout + done.stderr


def _said(project: Path, *argv: str) -> dict[str, int]:
    """What a run's output says, from its record."""
    _wfpy(project, "run", "flow.py", "--out-dir", "out", "--run-id", "r", *argv)
    record = json.loads((project / "out/r/run.wf-run.json").read_text(encoding="utf-8"))
    said: dict[str, int] = record["outputs"]["Out"][0]
    return said


def _compiled(project: Path) -> list[str]:
    return sorted(str(p.relative_to(project)) for p in project.rglob("*.pyc"))


@pytest.fixture
def project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    _write(root, FILES)
    return root


# ── An old compiled copy is not run ──────────────────────────────────────


def test_python_alone_runs_the_old_copy(project: Path) -> None:
    """What these rows are of, or they would pass whatever wfpy did."""
    _save_again(project / "beside.py")
    assert _python(project, "-c", "import beside; print(beside.NUMBER)").stdout == "1\n"


@pytest.mark.parametrize("file", SAID_BY)
def test_a_module_saved_again_within_the_second_runs_as_saved(project: Path, file: str) -> None:
    """A module beside the workflow, a folder with no ``__init__.py``, a
    package's own file, a task, one a firing imports, a relative import, a
    nested workflow of another file."""
    _save_again(project / file)
    assert _said(project) == {name: 1 + (name == SAID_BY[file]) for name in SAID_BY.values()}


@pytest.mark.parametrize("command", ["run", "plan", "models needed"])
def test_a_workflow_file_saved_again_within_the_second_runs_as_saved(
    project: Path, command: str
) -> None:
    _save_again(project / "flow.py")
    assert "flow says 2" in _wfpy(project, *command.split(), "flow.py")


def test_a_workflow_of_a_package_is_read_from_its_source(project: Path) -> None:
    """Its name is the package's, and it is started from another folder."""
    child = project / "src/workflows/child.py"
    _save_again(child)
    _save_again(project / "src/workflows/near.py")
    out = _wfpy(project.parent, "run", str(child), "--out-dir", str(project / "out"))
    assert "'near': 2" in out and "'child': 2" in out


def test_an_edit_a_plan_and_an_edit_as_an_editor_makes_them(project: Path) -> None:
    """Each save of the one second, whatever the speed of the machine."""
    for number in "2345":
        for name in ("flow.py", "src/tasks/gives.py"):
            file = project / name
            text = file.read_text(encoding="utf-8")
            at = text.index("NUMBER = ") + len("NUMBER = ")
            file.write_text(text[:at] + number + text[at + 1 :], encoding="utf-8")
            os.utime(file, (SAVED_AT, SAVED_AT))
        assert f"flow says {number}" in _wfpy(project, "plan", "flow.py")
    assert _said(project)["gives"] == 5


def test_a_validator_is_read_from_its_source(tmp_path: Path) -> None:
    """wfpy imports it by its path, in a program that calls ``run()`` too."""
    _write(
        tmp_path,
        {
            "checks.py": """
                NUMBER = 1

                def validate(ctx):
                    print("checked by", NUMBER)
                    return {"ok": True, "diagnostics": []}
            """,
            "program.py": """
                from wfpy import _validation_runtime as v

                registry = v.LoadedValidatorRegistry(mode="enforce")
                spec = v.ValidatorSpec(kind="module", module="checks.py", export="validate")
                assert v._execute_module_validator("c", spec, __file__, registry).ok
            """,
        },
    )
    _save_again(tmp_path / "checks.py")
    before = _compiled(tmp_path)
    done = _python(tmp_path, "program.py")
    assert done.stdout == "checked by 2\n", done.stderr
    assert _compiled(tmp_path) == before


#: What setuptools writes for a project installed editable whose packages are
#: not where the path leads (``package_dir={"pkg": "lib/pkg"}``): a finder,
#: put after Python's own as Python starts, that gives a file by its path.
EDITABLE = """
    import sys
    from importlib.util import spec_from_file_location
    from pathlib import Path

    HERE = Path(__file__).parent

    class Finder:
        @classmethod
        def find_spec(cls, name, path=None, target=None):
            for file in (HERE / "lib" / name / "__init__.py", HERE / "lib" / (name + ".py")):
                if "." not in name and file.exists():
                    return spec_from_file_location(name, file)
            return None

    sys.meta_path.append(Finder)
"""


@pytest.mark.parametrize("file", ["lib/pkg/__init__.py", "lib/pkg/sub.py", "lib/one.py"])
def test_a_project_installed_editable_is_read_from_its_source(project: Path, file: str) -> None:
    """Whatever finder gives the file."""
    _write(
        project,
        {
            "sitecustomize.py": EDITABLE,
            "lib/pkg/__init__.py": "NUMBER = 1\n",
            "lib/pkg/sub.py": "NUMBER = 1\n",
            "lib/one.py": "NUMBER = 1\n",
            "flow.py": """
                from wfpy import workflow

                import one
                import pkg
                import pkg.sub

                @workflow
                def flow():
                    pass

                print("said", pkg.NUMBER, pkg.sub.NUMBER, one.NUMBER)
            """,
        },
    )
    _save_again(project / file)
    before = _compiled(project)
    out = _wfpy(project, "plan", "flow.py", beside=str(project))
    said = [1 + (f"lib/{name}.py" == file) for name in ("pkg/__init__", "pkg/sub", "one")]
    assert "said {} {} {}".format(*said) in out
    assert [name for name in _compiled(project) if name.startswith("lib")] == before


# ── No compiled copy is written into a project ───────────────────────────


@pytest.mark.parametrize(
    "argv",
    [
        ("run", "flow.py"),
        ("plan", "flow.py"),
        ("plan", "flow.py", "--format", "graph", "--best-effort"),
        ("models", "needed", "flow.py"),
    ],
    ids=" ".join,
)
def test_a_command_leaves_no_compiled_copy(project: Path, argv: tuple[str, ...]) -> None:
    _wfpy(project, *argv)
    assert _compiled(project) == []
    assert list(project.rglob("__pycache__")) == []


def test_a_plan_of_a_file_that_fails_leaves_no_compiled_copy(project: Path) -> None:
    """``--best-effort`` imports the file a second time."""
    flow = project / "flow.py"
    flow.write_text(flow.read_text("utf-8").replace("c = child()", "c = child(1, 2)"), "utf-8")
    _wfpy(project, "plan", "flow.py", "--format", "graph", "--best-effort")
    assert _compiled(project) == []


def test_the_sidecar_leaves_no_compiled_copy(project: Path) -> None:
    """It draws the file and edits it, and imports none."""
    asked = [
        {"op": "exportGraph", "file": str(project / "flow.py"), "args": {}},
        {
            "op": "renameNode",
            "file": str(project / "flow.py"),
            "args": {"old": "c", "new": "d"},
        },
        {"op": "exportGraph", "file": str(project / "src/workflows/child.py"), "args": {}},
    ]
    kept = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.sidecar"],
        input="".join(json.dumps(one) + "\n" for one in asked),
        cwd=project,
        env={**kept, "PYTHONPATH": str(SOURCE)},
        capture_output=True,
        text=True,
        timeout=120,
    )
    replies = [json.loads(line) for line in done.stdout.splitlines()]
    assert [reply["status"] for reply in replies] == ["ok"] * 3, done.stdout + done.stderr
    assert "d = child()" in (project / "flow.py").read_text(encoding="utf-8")
    assert "flow says" not in done.stdout + done.stderr
    assert _compiled(project) == []


# ── What is imported as ever ─────────────────────────────────────────────


def test_an_installed_library_keeps_its_compiled_copies(project: Path) -> None:
    """In the project's own ``.venv`` too: compiled at its first import, and
    not again."""
    site = project / ".venv/lib/python3/site-packages"
    _write(project, {".venv/lib/python3/site-packages/library.py": "NUMBER = 1\n"})
    flow = project / "flow.py"
    flow.write_text("import library\n" + flow.read_text(encoding="utf-8"), encoding="utf-8")
    _wfpy(project, "plan", "flow.py", beside=str(site))
    (compiled,) = _compiled(project)
    assert compiled.startswith(str(Path(".venv/lib/python3/site-packages/__pycache__/library.")))


def test_a_module_with_no_source_is_imported(project: Path) -> None:
    """One given as its compiled file alone."""
    py_compile.compile(str(project / "beside.py"), cfile=str(project / "beside.pyc"), doraise=True)
    (project / "beside.py").unlink()
    assert _said(project)["beside"] == 1


def test_a_syntax_error_is_said_as_python_says_it(project: Path) -> None:
    """With the file and the line, and no line of wfpy's import in between."""
    (project / "beside.py").write_text("NUMBER = = 1\n", encoding="utf-8")
    done = _python(project, "-m", "wfpy.cli", "run", "flow.py")
    assert done.returncode != 0
    after = done.stderr[done.stderr.index("import beside") :]
    assert "beside.py" in after and "SyntaxError" in after
    assert "_project_imports" not in done.stderr and "importlib" not in after


def test_a_program_that_calls_run_imports_as_python_does(project: Path) -> None:
    """Its imports are its own: wfpy changes nothing of them."""
    _write(
        project,
        {
            "program.py": """
                import sys

                hooks = list(sys.path_hooks)
                import wfpy
                from flow import flow

                wfpy.run(flow, out_dir="out")
                print("same hooks", sys.path_hooks == hooks)
            """
        },
    )
    done = _python(project, "program.py")
    assert "same hooks True" in done.stdout, done.stderr
    assert any(name.startswith("__pycache__") for name in _compiled(project))


# ── Which files are the person's ─────────────────────────────────────────


@pytest.fixture
def importing() -> Iterator[Callable[..., None]]:
    """`import_from_source`, with this process's imports put back after."""
    hooks, folders, finders = list(sys.path_hooks), imports._folders, list(sys.meta_path)
    yield imports.import_from_source
    sys.path_hooks[:], imports._folders, sys.meta_path[:] = hooks, folders, finders
    sys.path_importer_cache.clear()


def _loader(name: str, folder: Path) -> Any:
    spec = importlib.machinery.PathFinder.find_spec(name, [str(folder)])
    assert spec is not None
    return type(spec.loader)


def test_the_loader_of_each_file(tmp_path: Path, importing: Callable[..., None]) -> None:
    extension = importlib.machinery.EXTENSION_SUFFIXES[0]
    site = "env/lib/python3.12/site-packages"
    names = [
        "a.py",
        f"native{extension}",
        "alone.pyc",
        "sub/b.py",
        f"{site}/c.py",
        f"{site}/p/d.py",
    ]
    _write(tmp_path / "project", dict.fromkeys(names, ""))
    _write(tmp_path / "other", {"e.py": ""})
    (tmp_path / "project/linked").symlink_to(tmp_path / "other")
    (tmp_path / "link").symlink_to(tmp_path / "project")
    project = tmp_path / "project"
    # The finder Python made of the folder before wfpy said anything of it.
    assert _loader("a", project) is importlib.machinery.SourceFileLoader

    importing([project])
    assert _loader("a", project) is imports._FromSource
    assert _loader("a", tmp_path / "link") is imports._FromSource
    assert _loader("b", project / "sub") is imports._FromSource
    assert _loader("e", project / "linked") is imports._FromSource
    assert _loader("native", project) is importlib.machinery.ExtensionFileLoader
    assert _loader("alone", project) is importlib.machinery.SourcelessFileLoader
    for folder, name in (
        (tmp_path / "other", "e"),
        (project / site, "c"),
        (project / site / "p", "d"),
    ):
        assert _loader(name, folder) is importlib.machinery.SourceFileLoader


def test_a_second_project_is_read_so_too(tmp_path: Path, importing: Callable[..., None]) -> None:
    _write(tmp_path, {"one/a.py": "", "two/b.py": ""})
    importing([tmp_path / "one"])
    assert _loader("b", tmp_path / "two") is importlib.machinery.SourceFileLoader
    importing([tmp_path / "two"])
    assert _loader("b", tmp_path / "two") is imports._FromSource
    assert _loader("a", tmp_path / "one") is imports._FromSource
    assert sys.path_hooks.count(imports._finder_of) == 1
    assert sys.meta_path.count(imports._GivenByPath) == 1


def test_the_finders_after_pythons_own_are_asked_as_python_asks_them(
    tmp_path: Path, importing: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """In their order, the first that answers; one of a library's file, of no
    file, or of the old kind, as ever."""
    _write(tmp_path, {"mine/a.py": "", "other/b.py": ""})
    importing([tmp_path / "mine"])
    asked: list[str] = []

    class Gives:
        def __init__(self, name: str, spec: Any) -> None:
            self.name, self.spec = name, spec

        def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
            asked.append(self.name)
            return self.spec if name == self.name else None

    def by_path(name: str, file: str) -> Any:
        return importlib.util.spec_from_file_location(name, tmp_path / file)

    bare = importlib.machinery.ModuleSpec("bare_one", None, is_package=True)
    after = [
        Gives("mine_one", by_path("mine_one", "mine/a.py")),
        Gives("other_one", by_path("other_one", "other/b.py")),
        Gives("mine_one", None),
        Gives("bare_one", bare),
    ]
    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, *after])
    found = importlib.util.find_spec("mine_one")
    assert found is not None and type(found.loader) is imports._FromSource
    assert asked == ["mine_one"]
    other = importlib.util.find_spec("other_one")
    assert other is not None and type(other.loader) is importlib.machinery.SourceFileLoader
    assert importlib.util.find_spec("bare_one") is bare
    assert importlib.util.find_spec("no_such_module_at_all") is None

    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path[: -len(after)], object(), after[0]])
    assert imports._GivenByPath.find_spec("mine_one") is None, "Python goes on from there"


class AsksEveryOther:
    """A finder that asks all the others, as one that reports or caches does."""

    def __init__(self, others: Callable[[], list[Any]]) -> None:
        self.others = others

    def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
        found = (one.find_spec(name, path, target) for one in self.others() if one is not self)
        return next((spec for spec in found if spec is not None), None)


@pytest.mark.parametrize("how", ["one after it asks all", "each is wrapped", "one for all"])
def test_a_module_nobody_has_is_said_absent_whatever_finders_there_are(
    how: str, tmp_path: Path, importing: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``except ImportError`` is how a program looks for an optional module."""
    _write(tmp_path, {"mine/a_module_of_mine.py": ""})
    importing([tmp_path / "mine"])
    monkeypatch.syspath_prepend(str(tmp_path / "mine"))
    kept = list(sys.meta_path)
    finders = {
        "one after it asks all": [*kept, AsksEveryOther(lambda: sys.meta_path)],
        "each is wrapped": [AsksEveryOther(lambda one=one: [one]) for one in kept],
        "one for all": [AsksEveryOther(lambda: kept)],
    }[how]
    monkeypatch.setattr(sys, "meta_path", finders)
    with pytest.raises(ModuleNotFoundError, match="no_such_module_at_all"):
        importlib.import_module("no_such_module_at_all")
    assert _found("a_module_of_mine") is imports._FromSource


def _found(name: str) -> Any:
    spec = importlib.util.find_spec(name)
    return spec and type(spec.loader)


def test_a_finder_is_asked_again_by_another_thread_and_after_it_raised(
    tmp_path: Path, importing: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only a question of the same name within its own answer is left out. An
    import holds a lock while finders are asked; a program that asks them itself
    does not."""
    _write(tmp_path, {"mine/a.py": ""})
    importing([tmp_path / "mine"])
    seen: list[Any] = []

    class Gives:
        def find_spec(self, name: str, path: Any = None, target: Any = None) -> Any:
            if name != "mine_one":
                return None
            if not seen:
                seen.append("raised")
                raise RuntimeError("on purpose")
            if seen == ["raised"]:
                seen.append("asked by another thread")
                other = threading.Thread(target=lambda: seen.append(asked()))
                other.start()
                other.join(30)
            return importlib.util.spec_from_file_location(name, tmp_path / "mine/a.py")

    def asked() -> Any:
        spec = imports._GivenByPath.find_spec("mine_one")
        return spec and type(spec.loader)

    monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, Gives()])
    with pytest.raises(RuntimeError, match="on purpose"):
        importlib.util.find_spec("mine_one")
    assert _found("mine_one") is imports._FromSource
    assert seen == ["raised", "asked by another thread", imports._FromSource]


def test_a_folder_is_looked_up_in_the_same_time_whatever_the_number_of_projects(
    tmp_path: Path, importing: Callable[..., None], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A program that loads many workflows had each load slower than the last."""
    importing([tmp_path / f"p{number}" for number in range(400)])
    looked: list[Any] = []
    of = Path.is_relative_to
    monkeypatch.setattr(
        Path, "is_relative_to", lambda path, *other: looked.append(path) or of(path, *other)
    )
    assert imports._is_the_persons(str(tmp_path / "p7/src/tasks"))
    assert not imports._is_the_persons(str(tmp_path / "p7x"))
    assert len(looked) <= 8, "the libraries' two folders, for each of two paths"


def test_python_and_wfpy_in_a_project_are_libraries(importing: Callable[..., None]) -> None:
    """A Python installed below a repository of the home folder's, and wfpy's
    own repository, whose examples are workflows."""
    importing([Path(os.path.abspath(os.sep))])
    assert not imports._is_the_persons(os.path.dirname(os.__file__))
    assert not imports._is_the_persons(os.path.dirname(json.__file__))
    assert not imports._is_the_persons(str(SOURCE / "wfpy"))
    assert imports._is_the_persons(str(SOURCE.parent / "examples"))
