"""An engine that finds its models itself (`look`), asked before a run
(`wfpy._engine_look`): by ``wfpy models needed``, by ``wfpy models list
--check`` and by the check of `run()`, and by none of them where wfpy's own
note of the last look still holds.

The engine is a copy of wfpy's fake one with a look beside it: it paints a
picture of one colour and imports no library."""

from __future__ import annotations

import importlib.util
import itertools
import json
import os
import shutil
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from test_a_pull_without_a_reader import _HOST_END_S, _LOADED_S, _Command
from test_engine_door import _LISTED, _wfpy
from wfpy import _engine_look, _engines, _ready_notes, cli, run
from wfpy._model_host_client import REGISTRY, ModelHostError
from wfpy._models_needed import ModelsMissing

_LOOK = '''

def look(request, job):
    """Notes what it was asked, then does what the test says."""
    import json, os, sys, time
    with open(os.environ["LOOKS"], "a") as fp:
        fp.write(json.dumps({**request, "pid": os.getpid(), "argv": sys.argv}) + "\\n")
    home = os.environ["PAINT_HOME"]
    here = {"folder": home, "files": [home + "/version", home + "/weights"]}
    name, asks = request["name"], request["asks"]
'''
_FLOW = """
from wfpy import File, Port, agent, connect, workflow

%s
@workflow(inputs={%s}, outputs={%s})
def flow():
    %s
"""
_AGENT = """
@agent(transport="local", model="%s", options=%s)
class %s:
    class Ports:
        Text = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")

"""
_NUMBERS = itertools.count()


class Project:
    def __init__(self, base: Path) -> None:
        self.base, self.folder = base, base / "project"
        self.engine = self.folder / "engines" / "paint"
        no_bytecode = shutil.ignore_patterns("__pycache__")
        shutil.copytree(_engines.fake().folder, self.engine, ignore=no_bytecode)
        self.home = base / "paint"
        self.home.mkdir()
        (self.home / "version").write_text("v1")
        (self.home / "weights").write_bytes(b"w" * 70_000)
        data = self.engine / "engine.toml"
        data.write_text(
            'answers = ["look"]\nlook_reads = ["size"]\ncache_env = ["PAINT_HOME"]\n'
            + data.read_text()
        )
        self.code = (self.engine / "engine.py").read_text()
        (self.folder / ".wfpy").mkdir()
        self.tables()
        self.does("return here")
        self.agents(oil={})

    def tables(self, more: str = "") -> None:
        (self.folder / ".wfpy" / "connectors.toml").write_text(
            '[engines.paint]\npath = "engines/paint"\n[models.oil]\nengine = "paint"\n' + more
        )

    def does(self, *lines: str) -> None:
        body = "".join(f"    {line}\n" for line in lines)
        (self.engine / "engine.py").write_text(self.code + _LOOK + body)

    def agents(self, **models: Any) -> Path:
        """A workflow of an agent for each model, by its name in lower case;
        a list of options for a model is an agent each (``oil``, ``oil2``)."""
        classes, names = "", []
        for model, given in models.items():
            for n, options in enumerate(given if isinstance(given, list) else [given]):
                name = f"{model}{n + 1 if n else ''}"
                names.append(name)
                classes += _AGENT % (model, options, name.capitalize())
        body = [f"{name} = {name.capitalize()}()" for name in names]
        body += [f"connect('In{name}', {name}.Text)" for name in names]
        body += [f"connect({name}.Picture, 'Out{name}')" for name in names]
        return self.flow(
            classes,
            ", ".join(f"'In{name}': str" for name in names),
            ", ".join(f"'Out{name}': File(ext='.png')" for name in names),
            "\n    ".join(body),
        )

    def flow(self, *parts: str) -> Path:
        """Write the workflow, and remove what Python compiled of the one
        before it: where both are written within one second and are of one
        size, Python takes the old one for the new."""
        file = self.folder / "flow.py"
        file.write_text(_FLOW % parts)
        Path(importlib.util.cache_from_source(str(file))).unlink(missing_ok=True)
        return file

    def run(self, *fires: str, **more: Any) -> Any:
        """A run of the workflow with a token for each agent of ``fires``."""
        file = self.folder / "flow.py"
        spec = importlib.util.spec_from_file_location(f"look_flow_{next(_NUMBERS)}", file)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        inputs = {f"In{name}": ["a red kite"] for name in fires}
        out = str(self.base / "runs")
        return run(module.flow, inputs=inputs, out_dir=out, source_path=str(file), **more)

    def ran(self) -> list[Path]:
        """The folder of each run that started."""
        return sorted(path for path in (self.base / "runs").iterdir() if path.is_dir())

    def looks(self) -> list[dict[str, Any]]:
        """What the look was asked since the last time this was read."""
        log = self.base / "looks.jsonl"
        lines = log.read_text().splitlines() if log.exists() else []
        log.write_text("")
        return [json.loads(line) for line in lines]

    def notes(self) -> list[Path]:
        folder = Path(str(_ready_notes.notes_folder(os.environ)))
        return sorted(folder.iterdir()) if folder.is_dir() else []


@pytest.fixture
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Project:
    for name in ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "HOME", "WFPY_MODEL_CACHE"):
        monkeypatch.setenv(name, str(tmp_path / name.lower()))
    monkeypatch.setenv("PAINT_HOME", str(tmp_path / "paint"))
    monkeypatch.setenv("LOOKS", str(tmp_path / "looks.jsonl"))
    made = Project(tmp_path)
    monkeypatch.chdir(made.folder)
    _settled(made)
    return made


def _settled(project: Project) -> None:
    """Until the files of the model are older than a look that begins now: a
    file that changed as a look began is not noted."""
    end = time.monotonic() + 10
    while time.time() - max(f.stat().st_ctime for f in project.home.iterdir()) < 0.05:
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.fixture
def started(monkeypatch: pytest.MonkeyPatch) -> list[Any]:
    """The hosts started since the list was last cleared."""
    hosts: list[Any] = []
    monkeypatch.setattr(REGISTRY, "on_start", [*REGISTRY.on_start, hosts.append])
    return hosts


def _needed(capsys: Any, *more: str) -> tuple[int, dict[str, Any]]:
    status, said = _wfpy(capsys, "models", "needed", "flow.py", "--json", *more)
    return status, json.loads(said)


def _checked(capsys: Any) -> tuple[int, dict[str, Any]]:
    status, said = _wfpy(capsys, "models", "list", "--check", "--json")
    return status, {row["name"]: row for row in json.loads(said)["models"]}


def _states(capsys: Any) -> dict[str, str]:
    """What each command says of each model: one answer, or both."""
    rows = {row["name"]: row["state"] for row in _needed(capsys)[1]["needed"]}
    listed = _checked(capsys)[1]
    return {
        name: state if listed[name]["state"] == state else f"{state}, {listed[name]['state']}"
        for name, state in rows.items()
    }


# ── Is it here? ─────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "says",
    [
        "return {'why': 'no weights in ' + home + '.'}",
        "raise job.error('not-cached', 'no weights in ' + home + '.')",
    ],
    ids=["returned", "raised"],
)
def test_a_model_that_is_not_here_is_said_and_refuses_the_run(
    project: Project, capsys: pytest.CaptureFixture[str], says: str
) -> None:
    project.does(says)
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    why = f"no weights in {project.home}"
    fix = "wfpy cannot download it: the engine 'paint' keeps its own files."
    assert (status, needed["startsRun"], needed["missing"]) == (1, False, ["oil"])
    assert {key: row[key] for key in ("state", "ready", "cached", "reason", "pull", "fix")} == {
        "state": "not-cached", "ready": False, "cached": False, "reason": f"{why}.", "pull": None,
        "fix": [f"{fix} Its author can say how to get them."],
    }  # fmt: skip
    assert row["mayDownload"] == {"allowed": False, "by": None, "file": None}
    (project.engine / "README.md").write_text("Run get_weights.sh.\n")
    fix += " How to get them is in engines/paint/README.md."
    status, said = _wfpy(capsys, "models", "needed", "flow.py")
    assert status == 1 and f"for oil: not in the cache: {why}.\n    {fix}\n" in said
    status, rows = _checked(capsys)
    assert (status, rows["oil"]["state"], rows["oil"]["fix"]) == (1, "not-cached", [fix])
    status, said = _wfpy(capsys, "models", "list", "--check")
    assert status == 1 and why in said and fix in said
    for more in ({}, {"allow_model_download": True}):
        with pytest.raises(ModelsMissing) as refused:
            project.run("oil", **more)
        assert str(refused.value) == (
            "this run cannot start. Nothing was downloaded or loaded.\n"
            "  The model 'oil' (oil) is not on this machine. Agent 'oil' needs it.\n"
            f"    Detail: {why}.\n"
            f"    {fix}\n"
            "  Then start the run again."
        )
    assert not (project.base / "runs").exists() and not project.notes()


def test_a_model_that_is_here_is_noted_and_the_next_check_starts_no_host(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, row["state"], row["reason"]) == (0, "ready", "")
    assert row["path"] == str(project.home) and "fix" not in row and "refusals" not in row
    # None of its code ran in this process nor in the host.
    [asked] = project.looks()
    assert asked["pid"] not in (os.getpid(), started[0].pid) and "--worker" in asked["argv"]
    assert (asked["what"], asked["remote"], asked["folder"]) == ("model", False, None)
    assert asked["asks"] == [{"agent": "oil", "inputs": ["text"], "options": {}}]

    # No agent is another question, which has its own answer and its own note.
    for looks in (1, 0):
        started.clear()
        assert _needed(capsys) == (0, needed)
        status, rows = _checked(capsys)
        its = rows["oil"]
        assert (status, its["state"], its["path"]) == (0, "ready", str(project.home))
        assert len(started) == len(project.looks()) == looks
    # The run's check too: its host starts at its firing, whose load looks.
    assert Path(project.run("oil")["Outoil"][0]).stat().st_size
    assert len(started) == len(project.looks()) == 1


@pytest.mark.parametrize("command", ["needed", "list", "run"])
def test_each_of_them_asks_and_notes(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any], command: str
) -> None:
    if command == "needed":
        _needed(capsys)
    elif command == "list":
        _checked(capsys)
        [asked] = project.looks()
        assert asked["asks"] == [{"agent": None, "inputs": [], "options": {}}]
        # The engine makes three kinds, and no agent says which.
        assert asked["kind"] == ""
    else:
        project.run("oil")
        # Asked before the run and at the load, in the one process.
        first, second = project.looks()
        assert first["pid"] == second["pid"]
    assert len(started) == len(project.notes()) == 1


@pytest.mark.parametrize(
    "change",
    ["a weight", "its time put back", "the version", "gone", "engine", "table", "home", "its host"],
)
def test_a_note_that_does_not_hold_is_asked_again(
    project: Project,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    change: str,
) -> None:
    _needed(capsys)
    assert len(project.looks()) == 1
    if change == "a weight":
        os.utime(project.home / "weights", (1, 1))
    elif change == "its time put back":
        weights = project.home / "weights"
        was = weights.stat()
        with weights.open("r+b") as fp:
            fp.write(b"\0" * 4096)
        os.utime(weights, ns=(was.st_atime_ns, was.st_mtime_ns))
    elif change == "the version":
        (project.home / "version").write_text("v2")
    elif change == "gone":
        (project.home / "weights").unlink()
    elif change == "engine":
        project.does("return here  # another")
    elif change == "table":
        project.tables("load_ms = 1\n")
    elif change == "its host":
        # A store that the host's own table moves.
        shutil.copytree(project.home, project.base / "other")
        project.tables(f'[hosts.default.env]\nPAINT_HOME = "{project.base / "other"}"\n')
    else:
        shutil.copytree(project.home, project.base / "other")
        monkeypatch.setenv("PAINT_HOME", str(project.base / "other"))
    _needed(capsys)
    [asked] = project.looks()
    assert asked["folder"] is None


def test_a_look_that_says_it_is_gone_removes_the_note(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """The files it named are as they were: the engine knows better."""
    project.does("return here if len(asks) == 1 else {'why': 'half of it is gone'}")
    project.agents(oil=[{}])
    _needed(capsys)
    assert len(project.notes()) == 1
    project.agents(oil=[{}, {"size": "64x64"}, {"size": "32x32"}])
    assert _needed(capsys)[1]["missing"] == ["oil"]
    assert not project.notes()


def test_a_look_that_names_no_files_is_asked_each_time(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.does("return {}")
    for _ in range(2):
        status, needed = _needed(capsys)
        assert status == 0 and "path" not in needed["needed"][0]
        assert len(project.looks()) == 1
    assert not project.notes()
    # Nor is one that is asked only what an agent asks of a model that is noted.
    project.does("return here if request['folder'] is None else {'folder': home}")
    _needed(capsys)
    project.agents(oil=[{}, {"size": "32x32"}])
    project.looks()
    for _ in range(2):
        _needed(capsys)
        [asked] = project.looks()
        assert (asked["folder"], len(asked["asks"])) == (str(project.home), 1)


_VIDEO = """
@agent(transport="local", model="oil", options={"frames": 2})
class Film:
    class Ports:
        Text = Port[str](direction="in")
        Movie = Port[File](direction="out", ext=".gif")

"""


def _film(project: Project, *, picture: bool) -> None:
    """A workflow of a video made by the model, beside a picture or alone."""
    _AND_FILM = "film = Film()\n    connect('In', film.Text)\n    connect(film.Movie, 'Mov')"
    outs, body, classes = "'Mov': File(ext='.gif')", _AND_FILM, _VIDEO
    if picture:
        classes += _AGENT % ("oil", {}, "Oil")
        outs += ", 'Out': File(ext='.png')"
        body += "\n    oil = Oil()\n    connect('In', oil.Text)\n    connect(oil.Picture, 'Out')"
    project.flow(classes, "'In': str", outs, body)


def test_an_answer_for_a_picture_is_none_for_a_video(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """Whose look names no file here: nothing of the picture's is taken for it."""
    motion = project.home / "motion"
    motion.write_text("m")
    project.does(
        "if request['kind'] != 'video': return here",
        "return {'folder': home} if os.path.exists(home + '/motion') else {'why': 'no motion'}",
    )
    _needed(capsys)
    _film(project, picture=False)
    assert _needed(capsys)[1]["missing"] == []
    motion.unlink()
    assert _needed(capsys)[1]["missing"] == ["oil"]


@pytest.mark.parametrize("files", ["[home + '/motion']", "here['files'] + [home + '/motion']"])
def test_a_model_for_a_picture_and_a_video_keeps_the_note_of_each(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any], files: str
) -> None:
    (project.home / "motion").write_text("m")
    _settled(project)
    project.does(f"return {{'folder': home, 'files': {files}}} if request['kind'] == 'video' "
                 "else here")  # fmt: skip
    _film(project, picture=True)
    _needed(capsys)
    assert sorted(asked["kind"] for asked in project.looks()) == ["image", "video"]
    started.clear()
    assert _needed(capsys)[0] == 0
    assert not started and not project.looks()
    # A file of the video's alone: the picture's note still holds.
    (project.home / "motion").write_text("n")
    _needed(capsys)
    assert [asked["kind"] for asked in project.looks()] == ["video"]


def test_a_model_of_more_files_than_wfpy_keeps_says_so(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    project.does("return {'folder': home, 'files': here['files'] * 2_501}")
    says = (
        "its engine named 5,002 files, and wfpy keeps 5,000 at most, so it asks the engine again "
        "before each run"
    )
    for command in (("needed", "flow.py"), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *command)
        assert status == 0 and f"in the cache: {says}\n" in said
    assert not project.notes() and len(project.looks()) == 2
    # At the limit, of names of any length, it is noted.
    deep = project.home
    while len(str(deep)) < 1_500:
        deep = deep / ("d" * 200)
        deep.mkdir()
    for n in range(700):
        (deep / f"{n}").write_bytes(b"")
    time.sleep(_engine_look.CLOCK_S * 2)
    project.does("import glob", f"return {{'files': glob.glob({str(deep / '*')!r})}}")
    assert _needed(capsys)[1]["needed"][0]["reason"] == "" and len(project.notes()) == 1
    project.looks()
    _needed(capsys)
    assert not project.looks()


def test_no_note_is_kept_where_nobody_says_the_persons_folder(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    (project.folder / "pyproject.toml").write_text("")
    monkeypatch.delenv("XDG_CACHE_HOME")
    monkeypatch.setenv("HOME", "home")

    def there() -> list[Path]:
        """But for what Python compiles of ``flow.py``, as of any module."""
        compiled = project.folder / "__pycache__"
        found = project.folder.rglob("*")
        return sorted(path for path in found if compiled not in (path, path.parent))

    before = there()
    for _ in range(2):
        status, said = _wfpy(capsys, "models", "needed", "flow.py")
        assert status == 0 and "for oil: in the cache\n" in said and len(project.looks()) == 1
    assert there() == before


def test_no_process_leaves_bytecode_in_an_engines_folder(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nor in wfpy's own: a Python that may write it, as a person's does."""
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)
    (project.engine / "inner.py").write_text("ONE = 1\n")
    project.does("from . import inner", "return here")
    _needed(capsys)
    project.run("oil")
    assert list(project.folder.glob("__pycache__/flow.*.pyc"))  # it may, and does of the workflow
    for folder in (project.engine, Path(_engines.fake().folder)):
        assert not list(folder.rglob("*.pyc")), folder


def test_a_workflow_written_twice_in_one_second_is_the_new_one(
    project: Project, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The rows' own (`Project.flow`): Python runs what it compiled of a file
    for as long as the file has the same second and the same size."""
    monkeypatch.setattr(sys, "dont_write_bytecode", False)
    file, second = project.folder / "flow.py", 1_700_000_000
    os.utime(file, (second, second))
    _needed(capsys)
    size = file.stat().st_size
    _film(project, picture=False)
    os.utime(file, (second, second))
    assert file.stat().st_size == size
    _needed(capsys)
    assert [asked["kind"] for asked in project.looks()] == ["image", "video"]


# ── A load that finds it is not here ────────────────────────────────────


@pytest.mark.parametrize("says", ["missing", "refused", "raised"])
def test_a_load_that_finds_the_model_missing_ends_its_note(
    project: Project, capsys: pytest.CaptureFixture[str], says: str
) -> None:
    """By a file that the look reads and does not name: the check before the
    run cannot know, and the one after it asks the engine."""
    tokenizer = project.home / "tokenizer"
    tokenizer.write_text("t")
    answer = {
        "missing": "{'why': 'there is no tokenizer'}",
        "refused": "{**here, 'refusals': [{'reason': 'It needs a tokenizer.', 'code': 'failed'}]}",
        "raised": "here",
    }[says]
    project.does(
        f"return here if name != 'oil' or os.path.exists({str(tokenizer)!r}) else {answer}"
    )
    if says == "raised":  # by another function of the engine's, which says it is not here
        project.code += (
            "\n\n_loaded = load\ndef load(request, job):\n    import os\n"
            f"    if request['name'] == 'oil' and not os.path.exists({str(tokenizer)!r}):\n"
            "        raise job.error('not-cached', 'there is no tokenizer')\n"
            "    return _loaded(request, job)\n"
        )
        project.does("return here")
    project.tables('[models.water]\nengine = "paint"\n')
    project.agents(water={}, oil={})
    assert _states(capsys) == {"water": "ready", "oil": "ready"}
    tokenizer.unlink()
    assert _states(capsys) == {"water": "ready", "oil": "ready"}
    project.looks()
    with pytest.raises(ModelHostError) as failed:
        project.run("water", "oil")
    [folder] = project.ran()
    record = json.loads((folder / "run.wf-run.json").read_text())
    if says == "refused":
        with pytest.raises(ModelsMissing, match="It needs a tokenizer"):
            project.run("water", "oil")
        assert _needed(capsys)[1]["refused"] == ["oil"]
        assert _checked(capsys)[1]["oil"]["refusals"][0]["reason"].endswith("It needs a tokenizer.")
        return
    fix = (
        "wfpy cannot download it: the engine 'paint' keeps its own files. Its author can say how "
        "to get them."
    )
    assert str(failed.value) == (
        f"oil: there is no tokenizer.\n  {fix}\n"
        "  This was the engine 'paint' with the model 'oil', on the host 'default'."
    )
    assert (record["error"]["reason"], record["error"]["fix"]) == ("there is no tokenizer.", fix)
    if says == "raised":  # its look says that it is here, and is asked: no note of before
        asked = [one["name"] for one in project.looks()]
        assert _states(capsys) == {"water": "ready", "oil": "ready"}
        assert sorted(asked) == ["oil", "water"] and len(project.looks()) == 2
        return
    assert _states(capsys) == {"water": "ready", "oil": "not-cached"}
    with pytest.raises(ModelsMissing, match="there is no tokenizer"):
        project.run("water", "oil")
    assert project.ran() == [folder]


@pytest.mark.parametrize("named", [", lora='ink'", ""])
def test_a_generation_that_finds_a_lora_missing_ends_its_note(
    project: Project, capsys: pytest.CaptureFixture[str], named: str
) -> None:
    project.tables('[loras.ink]\nmodel = "org/ink"\nweight_name = "ink.safetensors"\n')
    project.agents(oil={"loras": {"ink": 0.5}})
    project.code += (
        "\n\n_made = generate\ndef generate(model, request, job):\n"
        f"    raise job.error('not-cached', 'the ink is gone'{named})\n"
    )
    project.does("return {**here, 'file': home + '/version'}")
    _needed(capsys)
    assert len(project.notes()) == 2
    with pytest.raises(ModelHostError, match="oil: the ink is gone"):
        project.run("oil")
    # The model is here, but where the engine does not say which of them is not.
    assert len(project.notes()) == (1 if named else 0)


@pytest.mark.parametrize("answer", ["{'why': 'gone'}", "{'refusals': [{'reason': 'No.'}]}"])
def test_a_check_of_the_engine_that_finds_it_missing_ends_its_note(
    project: Project, capsys: pytest.CaptureFixture[str], answer: str
) -> None:
    """The check loads nothing then, and is made with settings of its own."""
    gate = project.base / "gate"
    project.does(f"return here if not os.path.exists({str(gate)!r}) else {answer}")
    _needed(capsys)
    assert len(project.notes()) == 1
    gate.write_text("")
    status, said = _wfpy(capsys, "engines", "check", "paint", "--real", "--model", "oil")
    assert status == 1 and ("The model 'oil' is not on" in said or "Its look refuses" in said)
    assert not project.notes()


def test_another_error_of_a_load_leaves_the_note(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.code += "\n\ndef load(request, job):\n    raise RuntimeError('no card')\n"
    project.does("return here")
    _needed(capsys)
    with pytest.raises(ModelHostError, match="oil: RuntimeError: no card"):
        project.run("oil")
    assert len(project.notes()) == 1


def test_a_download_of_its_own_that_did_not_finish_is_said(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    """What to do about it comes last, in each command."""
    project.does("return {'why': 'half', 'unfinished': {'bytes': 2_000_000, 'of': 5_000_000}}")
    row = _needed(capsys)[1]["needed"][0]
    assert row["unfinished"] == {"bytesHave": 2_000_000, "bytesTotal": 5_000_000}
    for command in (("needed", "flow.py"), ("list", "--check")):
        lines = [line.strip() for line in _wfpy(capsys, "models", *command)[1].splitlines()]
        at = lines.index("its download did not finish: 2 MB of 5 MB are here")
        assert lines[at + 1].startswith("wfpy cannot download it: ")
    with pytest.raises(ModelsMissing) as refused:
        project.run("oil")
    said = [line.strip() for line in str(refused.value).splitlines()]
    assert said[2:4] == ["Its download did not finish: 2 MB of 5 MB are here.", "Detail: half."]


# ── Does it suit the agents? ────────────────────────────────────────────


def test_only_an_ask_that_was_not_answered_is_asked(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    # Of a model that is noted, it answers what the agents ask alone.
    project.agents(oil=[{"size": "64x64", "steps": 2}])
    _needed(capsys)
    [asked] = project.looks()
    assert asked["asks"][0]["options"] == {"size": "64x64", "steps": 2}
    started.clear()
    # The steps are not in look_reads: nothing to ask.
    project.agents(oil=[{"size": "64x64", "steps": 9, "seed": 4}])
    _needed(capsys)
    assert not started and not project.looks()
    project.agents(oil=[{"size": "64x64"}, {"size": "32x32"}])
    _needed(capsys)
    [asked] = project.looks()
    assert (asked["folder"], [ask["agent"] for ask in asked["asks"]]) == (
        str(project.home),
        ["oil2"],
    )
    assert asked["answered"] == [{"inputs": ["text"]}]  # what the note holds of the other
    started.clear()
    _needed(capsys)
    assert not started


def test_an_option_read_for_a_video_is_not_asked_for_a_picture(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    data = project.engine / "engine.toml"
    by_kind = 'look_reads = { video = ["size"], image = ["steps"] }'
    data.write_text(data.read_text().replace('look_reads = ["size"]', by_kind))
    project.agents(oil={"size": "64x64", "steps": 2})
    _needed(capsys)
    assert len(project.looks()) == 1
    project.agents(oil={"size": "32x32", "steps": 2})
    _needed(capsys)
    assert not project.looks()
    project.agents(oil={"size": "32x32", "steps": 3})
    _needed(capsys)
    assert len(project.looks()) == 1


_REFUSES = (
    "return {**here, 'refusals': [{'kind': 'size', 'agent': ask['agent'], 'message': 'too big',"
    " 'reason': 'It paints 64 by 64.', 'fix': 'Ask for 64x64.', 'detail': 'side 32'}"
    " for ask in asks if ask['options'].get('size') == '32x32']}"
)


def test_what_a_look_refuses_of_an_agent_refuses_the_run(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    project.does(_REFUSES)
    project.agents(oil=[{"size": "64x64"}, {"size": "32x32"}])
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, needed["refused"], needed["missing"], row["state"]) == (
        1, ["oil"], [], "ready",
    )  # fmt: skip
    reason = "Agent 'oil2' cannot use the model 'oil'. It paints 64 by 64."
    assert row["refusals"] == [
        {
            "kind": "size", "agent": "oil2", "model": "oil", "reason": reason,
            "fix": "Ask for 64x64.", "command": None, "check": None, "detail": "side 32",
            "agents": ["oil", "oil2"],
        }
    ]  # fmt: skip
    assert row["refusedAtLoad"] == {"size": "too big"} and "misfits" not in row
    said = f"  {reason}\n    Ask for 64x64.\n    Detail: side 32"
    with pytest.raises(ModelsMissing) as refused:
        project.run("oil")
    assert str(refused.value) == (
        f"this run cannot start. Nothing was downloaded or loaded.\n{said}"
    )
    # What it refused is asked each time, and alone.
    assert [[ask["agent"] for ask in one["asks"]] for one in project.looks()] == [
        ["oil", "oil2"],
        ["oil2"],
    ]
    status, rows = _checked(capsys)
    assert (status, rows["oil"]["state"]) == (0, "ready")


def test_a_refusal_of_the_model_itself_names_every_agent_or_none(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.does("return {**here, 'refusals': [{'reason': 'It needs a card.'}]}")
    project.agents(oil=[{}, {"size": "8x8"}])
    [refusal] = _needed(capsys)[1]["needed"][0]["refusals"]
    assert (refusal["kind"], refusal["agent"], refusal["fix"]) == (
        "engine", None, "Choose another model.",
    )  # fmt: skip
    assert refusal["reason"] == "Agents 'oil', 'oil2' cannot use the model 'oil'. It needs a card."
    row = _checked(capsys)[1]["oil"]
    assert [no["reason"] for no in row["refusals"]] == [
        "The model 'oil' cannot load as it is set up. It needs a card."
    ]
    # Where no agent is named the engine may say what it is in its own words.
    says = "{'head': 'Oil is dry.', 'reason': 'It needs air.'}"
    project.does(f"return {{**here, 'refusals': [{says}]}}")
    assert [no["reason"] for no in _checked(capsys)[1]["oil"]["refusals"]] == [
        "Oil is dry. It needs air."
    ]
    [refusal] = _needed(capsys)[1]["needed"][0]["refusals"]
    assert refusal["reason"].startswith("Agents 'oil', 'oil2' cannot use the model 'oil'.")
    # Nobody was answered: the next check asks for everyone again.
    project.looks()
    _needed(capsys)
    assert [len(one["asks"]) for one in project.looks()] == [2]


def test_a_refusal_with_no_words_is_said_in_a_sentence(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.does("return {**here, 'refusals': [{}]}")
    [refusal] = _needed(capsys)[1]["needed"][0]["refusals"]
    assert refusal["reason"] == (
        "Agent 'oil' cannot use the model 'oil'. The engine 'paint' does not take this model, and "
        "does not say why."
    )


def test_an_agent_its_data_file_refuses_is_not_asked_of_the_look(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.agents(oil=[{}, {"steps": 3}])
    data = project.engine / "engine.toml"
    data.write_text(data.read_text().replace("\nsteps = {}", "\nsteps = { max = 2 }"))
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, row["state"], [no["kind"] for no in row["refusals"]]) == (
        1, "ready", ["options"],
    )  # fmt: skip
    [asked] = project.looks()
    assert [ask["agent"] for ask in asked["asks"]] == ["oil"]
    # Both are said, where the look refuses the other agent.
    project.does("return {**here, 'refusals': [{'agent': 'oil', 'reason': 'No.'}]}")
    [row] = _needed(capsys)[1]["needed"]
    assert [no["agent"] for no in row["refusals"]] == ["oil2", "oil"]


# ── A look that fails ───────────────────────────────────────────────────

_FAULTS = {
    "raises": ("return {}['x']", "the engine 'paint' failed: KeyError: 'x'"),
    "another shape": (
        "return ['here']",
        "the engine 'paint' failed: wfpy cannot use what its look returned. It must return a dict.",
    ),
    "no such key": (
        "return {'whyy': 'gone'}",
        "the engine 'paint' failed: wfpy cannot use what its look returned. An answer of look has "
        "no 'whyy'",
    ),
    "no words": ("return {'why': ''}", "Its why must be a text that says what is missing."),
    "exits": ("sys.exit(3)", "the engine 'paint' failed: the engine's code called sys.exit(3)"),
    "dies": ("os._exit(3)", "ended with status 3 during its look. This was the engine 'paint'"),
    "hangs": (
        "[time.sleep(0.05) for _ in iter(int, 1)]",
        "the engine 'paint' did not say whether the model 'bad' is here, and wfpy stopped it "
        "after 1 s",
    ),
    "cannot tell": ("return {'unknown': 'the shelf is locked'}", "the shelf is locked"),
}


@pytest.mark.parametrize("fault", _FAULTS)
def test_a_look_that_fails_fails_its_own_models_check_alone(
    project: Project,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    fault: str,
) -> None:
    does, says = _FAULTS[fault]
    most = _engine_look.Look._most

    def bound(look: _engine_look.Look) -> tuple[float, str]:
        """Short for the look that hangs alone: it counts the start of the
        model's process, and the other look has to answer within its own."""
        with pytest.MonkeyPatch.context() as patched:
            if fault == "hangs" and look.request["name"] == "bad":
                patched.setattr(_engine_look, "LOOK_S", 1.0)
            return most(look)

    monkeypatch.setattr(_engine_look.Look, "_most", bound)
    project.tables('[models.bad]\nengine = "paint"\n')
    project.does(f"if name == 'bad': {does}", "return here")
    project.agents(bad={}, oil={})
    status, needed = _needed(capsys)
    bad, oil = needed["needed"]
    assert (bad["state"], bad["ready"], bad["cached"], oil["state"]) == (
        "unchecked", False, None, "ready",
    )  # fmt: skip
    assert says in bad["reason"] and (status, needed["startsRun"]) == (0, True)
    status, rows = _checked(capsys)
    assert (status, rows["bad"]["state"], rows["oil"]["state"]) == (1, "unchecked", "ready")
    assert says in rows["bad"]["reason"]
    said = _wfpy(capsys, "models", "needed", "flow.py")[1]
    assert said.endswith(
        "a run starts all the same: what was not checked may fail when it is used\n"
    )
    # The run starts, says it, and the other model paints.
    capsys.readouterr()
    assert Path(project.run("oil")["Outoil"][0]).stat().st_size
    said = capsys.readouterr().out
    line = said[said.index("[wfpy] bad: not checked, and the run starts all the same: ") :]
    assert says in line[: line.index("\n[wfpy]")]


def test_a_look_that_takes_long_says_so_and_is_bounded_by_the_hosts_limit(
    project: Project, capsys: pytest.CaptureFixture[str]
) -> None:
    project.tables("[hosts.default]\nload_timeout_s = 2\n")
    project.does("time.sleep(30)", "return here")
    bound = "is here, and wfpy stopped it after load_timeout_s = 2 s of host 'default', set in "
    [row] = _needed(capsys)[1]["needed"]
    assert row["state"] == "unchecked" and bound in row["reason"]
    # A run says what it waits for, then that it goes on without an answer.
    project.agents(oil={}, idle={})
    project.tables("[hosts.default]\nload_timeout_s = 2\n[models.idle]\nengine = 'fake'\n")
    project.run("idle")
    said = capsys.readouterr().out
    waits, goes_on = (
        "[wfpy] looking for the model oil\n",
        "[wfpy] oil: not checked, and the run starts all the same: ",
    )
    assert waits in said and bound in said[said.index(goes_on) :]


@pytest.mark.skipif(os.name != "posix", reason="SIGINT")
@pytest.mark.parametrize("presses", [1, 2, 4])
@pytest.mark.parametrize("argv", [("needed", "flow.py"), ("list", "--check")], ids="-".join)
def test_a_ctrl_c_while_a_look_runs_ends_the_command_with_one_line(
    project: Project, tmp_path: Path, argv: tuple[str, ...], presses: int
) -> None:
    """On a look that no signal ends and that never gives Python's lock back,
    so that its host is still being ended as the next Ctrl-C comes."""
    project.does(
        "import re, signal",
        "signal.pthread_sigmask(signal.SIG_BLOCK, signal.valid_signals())",
        "with open(home + '/begun', 'w') as fp:",
        "    fp.write(f'{os.getppid()} {os.getpid()} begun')",
        "re.match('(a+)+$', 'a' * 60 + 'b')",
    )
    command = _Command(tmp_path, str(project.folder / "flow.py"), *argv)
    try:
        begun = project.home / "begun"
        command.until(lambda: begun.exists() and "begun" in begun.read_text(), "look")
        command.pids = [int(pid) for pid in begun.read_text().split()[:2]]
        for _ in range(presses):
            command.ctrl_c()
        command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
        said, line = command.err.whole(), "interrupted: the check was stopped\n"
        # The third one ends the process at once, before the line or after it.
        assert said == line or (presses > 2 and said == ""), said
        assert command.out.whole() == ""
    finally:
        _Command.started.pop().end()


# ── A model that is a folder, and a LoRA ────────────────────────────────


def test_a_model_that_is_a_folder_is_asked_for_what_it_refuses(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    table = f'model = "{project.base / "mine"}"\n'
    project.tables(table)
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, row["state"], row["reason"]) == (
        1,
        "not-cached",
        "a folder that does not exist",
    )
    assert row["fix"] == [
        f"Put what is missing in {project.base / 'mine'}, or give [models.oil] another folder."
    ]
    assert not started
    (project.base / "mine").mkdir()
    project.does("return {'refusals': [{'reason': 'No.'}] if asks[0]['options'] else []}")
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, row["state"], row["reason"]) == (0, "ready", "a folder, loaded where it is")
    assert project.looks()[0]["folder"] == str(project.base / "mine")
    project.agents(oil={"steps": 2})
    assert _needed(capsys)[1]["refused"] == ["oil"]


def test_a_lora_of_such_an_engine_is_looked_for_too(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    project.tables('[loras.ink]\nmodel = "org/ink"\nweight_name = "ink.safetensors"\n')
    project.agents(oil={"loras": {"ink": 0.5}})
    project.does("if request['what'] == 'lora': return {'why': 'no such ink'}", "return here")
    status, needed = _needed(capsys)
    oil, ink = needed["needed"]
    assert (status, needed["missing"], oil["state"], ink["state"], ink["reason"]) == (
        1, ["ink"], "ready", "not-cached", "no such ink",
    )  # fmt: skip
    model, lora = project.looks()
    assert (lora["name"], lora["model"], lora["weight_name"], lora["asks"]) == (
        "ink", "org/ink", "ink.safetensors", [],
    )  # fmt: skip
    assert model["pid"] == lora["pid"]
    with pytest.raises(ModelsMissing, match=r"The LoRA 'ink' \(org/ink\) is not on this machine"):
        project.run("oil")
    (project.home / "ink").write_bytes(b"i")
    _settled(project)
    project.does(
        "ink = {'file': home + '/ink', 'files': [home + '/version']}",
        "return ink if request['what'] == 'lora' else here",
    )
    status, needed = _needed(capsys)
    assert status == 0 and needed["needed"][1]["path"] == str(project.home / "ink")
    started.clear()
    assert _needed(capsys) == (0, needed) and not started
    # The LoRA's file is held as the files it named.
    (project.home / "ink").write_bytes(b"j")
    project.looks()
    _needed(capsys)
    assert [one["what"] for one in project.looks()] == ["lora"]


def test_an_engine_with_no_look_is_left_out(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    """wfpy's own fake one, which needs nothing."""
    project.tables('[models.plain]\nengine = "fake"\n')
    project.agents(plain={})
    status, needed = _needed(capsys)
    assert (status, needed["needed"], started) == (0, [], [])


def test_the_files_an_engine_lists_are_looked_for_by_wfpy(
    project: Project, capsys: pytest.CaptureFixture[str], started: list[Any]
) -> None:
    """Whether or not it looks for its other models itself."""
    data = project.engine / "engine.toml"
    data.write_text(data.read_text() + _LISTED[_LISTED.index("[models.small]") :])
    project.tables('model = "small"\n')
    status, needed = _needed(capsys)
    [row] = needed["needed"]
    assert (status, row["state"], row["pull"][:3]) == (
        1, "not-cached", ["wfpy", "models", "pull"],
    )  # fmt: skip
    assert _checked(capsys)[1]["oil"]["filesTotal"] == 1
    assert not started and not project.looks()
