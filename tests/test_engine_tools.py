"""``wfpy engines list``, ``new`` and ``check`` (docs/engines.md): what a person
who writes an engine is told.

The engines here are a few lines each, of the standard library alone: no
model's library is imported, and nothing is downloaded."""

from __future__ import annotations

import json
import os
import re
import shlex
import signal
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

from test_listed_files import Server
from test_listed_files import new_server as new_server
from test_listed_files import server as server
from wfpy import (
    _engine_check,
    _engine_outputs,
    _engine_process,
    _engine_samples,
    _engine_tools,
    _engine_trial,
    _engines,
    _model_host,
    _model_host_client,
    cli,
    connectors,
)
from wfpy._generation_runtime import agent_transports
from wfpy._model_host_client import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
GUIDE = ROOT / "docs" / "engines.md"
KINDS = ("image", "video", "audio")


def _with_packages(
    monkeypatch: pytest.MonkeyPatch, more: dict[str, list[_engines._Shipped]]
) -> None:
    """Installed packages with the engines ``more``, beside those there are."""
    whole = {**_engines._shipped(), **more}
    monkeypatch.setattr(_engines, "_shipped", lambda: whole)


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty project to work in, none of this machine's settings, and no
    model host left behind."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("WFPY_MODEL_CACHE", "WFPY_MODEL_PYTHON", "HF_HUB_OFFLINE"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "project"
    (folder / ".wfpy").mkdir(parents=True)
    monkeypatch.chdir(folder)
    # The card of this machine is no part of a test.
    monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: None)
    # A check reads its host's log to its end, which is two of these.
    monkeypatch.setattr(_model_host_client, "READ_POLL_S", 0.02)
    yield folder
    assert not REGISTRY.hosts()


def _short(value: Any) -> str:
    """The name of a row: its words, and not a whole engine."""
    return value if isinstance(value, str) and 0 < len(value) < 14 else " "


def _wfpy(capsys: pytest.CaptureFixture[str], *argv: str) -> tuple[int, str]:
    """The exit status and the text of ``wfpy <argv>``, run in this process."""
    status = 0
    capsys.readouterr()
    with pytest.MonkeyPatch.context() as patched:
        patched.setattr(sys, "argv", ["wfpy", *argv])
        try:
            cli.main()
        except SystemExit as exc:
            status = int(exc.code or 0)
    said = capsys.readouterr()
    return status, said.out + said.err


def _tables(project: Path, text: str) -> None:
    (project / ".wfpy" / "connectors.toml").write_text(text, encoding="utf-8")


def _blocks(document: Path, language: str) -> list[str]:
    text = document.read_text(encoding="utf-8")
    return re.findall(rf"```{language}\n(.*?)```", text, re.S)


# ── wfpy engines new ──────────────────────────────────────────────────────


def _uncommented(text: str) -> str:
    """A template with its examples in force."""
    keys = r'^# (?=\[|\w+ = |"[^"]+" = )'
    return re.sub(keys, "", text, flags=re.M)


@pytest.mark.parametrize("kind", KINDS)
def test_the_examples_in_a_new_engines_file_are_right_too(kind: str) -> None:
    text = (_engine_tools.TEMPLATES / f"{kind}.toml").read_text(encoding="utf-8")
    assert not _engines.faults(text.encode(), "x")
    with_examples = _uncommented(text)
    assert not _engines.faults(with_examples.encode(), "x")
    data = _engines._data(with_examples.encode(), "x")
    assert data["extra"] and data["table"] and data["packages"] and data["models"]


@pytest.mark.parametrize("kind", KINDS)
def test_a_new_engine_works_by_what_the_command_prints(
    project: Path, capsys: pytest.CaptureFixture[str], kind: str
) -> None:
    """Nothing is done here but what the text says: the tables pasted, then
    each command as it is printed."""
    status, said = _wfpy(capsys, "engines", "new", "first", "--kind", kind)
    assert status == 0
    file = project / ".wfpy" / "connectors.toml"
    assert not file.exists(), "a settings file is the person's to write"
    assert "1. Write this in a new file, .wfpy/connectors.toml:" in said
    tables = said.partition("connectors.toml:")[2].partition("\n2. ")[0]
    file.write_text(tables, encoding="utf-8")
    run, check = (shlex.split(line)[1:] for line in re.findall(r"^  (wfpy .*)$", said, re.M))
    status, ran = _wfpy(capsys, *run)
    made = re.search(r"^  (Sound|Picture|Video): (.+)$", ran, re.M)
    assert status == 0 and made, ran
    assert Path(made.group(2)).stat().st_size > 100
    status, checked = _wfpy(capsys, *check)
    assert status == 0 and " 0 failed, 3 not checked." in checked, checked
    # A second engine beside it: the file is there now.
    status, said = _wfpy(capsys, "engines", "new", "second", "--kind", kind)
    assert "1. Add this to .wfpy/connectors.toml:" in said and "[models.second]" in said


@pytest.mark.parametrize(
    ("name", "says"),
    [
        ("engines/x", "An engine's name is letters, digits, _ and -, and 'engines/x' is not."),
        ("fake", "'fake' is the name of an engine of wfpy."),
        ("diffusers", "'diffusers' is the name of an engine of wfpy."),
        ("there", "There is already a folder engines/there. Give another name."),
        ("file", "There is already a file engines/file. Give another name."),
        ("link", "There is already a link engines/link. Give another name."),
        ("mine", "There is already an engine 'mine', of the folder other. Give another name."),
    ],
)
def test_a_new_engine_that_cannot_be_made(
    project: Path, capsys: pytest.CaptureFixture[str], name: str, says: str
) -> None:
    (project / "engines" / "there").mkdir(parents=True)
    (project / "engines" / "file").write_text("")
    (project / "engines" / "link").symlink_to("nowhere")
    _tables(project, '[engines.mine]\npath = "other"\n')
    status, said = _wfpy(capsys, "engines", "new", name)
    assert (status, said.startswith(f"Error: {says}")) == (1, True), said
    assert {p.name for p in (project / "engines").iterdir()} == {"there", "file", "link"}


def test_a_new_engine_where_nothing_can_be_written(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    locked = project / "locked"
    locked.mkdir()
    locked.chmod(0o500)
    try:
        if os.access(locked, os.W_OK):
            pytest.skip("this person may write anywhere")
        status, said = _wfpy(capsys, "engines", "new", "x", "--dir", "locked")
    finally:
        locked.chmod(0o700)
    assert status == 1 and said.startswith(
        "Error: The folder locked/x cannot be written: Permission denied. For another place, "
        "add --dir FOLDER."
    ), said


def test_a_new_engine_in_the_home_folder_or_below_a_project(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    home = project.parent / "home"
    home.mkdir()
    monkeypatch.chdir(home)
    status, said = _wfpy(capsys, "engines", "new", "x")
    assert status == 1 and "Your home folder is no project." in said and not any(home.iterdir())
    # From a folder inside a project: the paths are as typed there, and the
    # table's is the project's.
    (project / "sub").mkdir()
    monkeypatch.chdir(project / "sub")
    _tables(project, '[models.x]\nengine = "fake"\n')
    status, said = _wfpy(capsys, "engines", "new", "x", "--dir", "mine")
    assert status == 0 and 'path = "sub/mine/x"' in said and "wfpy run mine/x/try_it.py" in said
    assert '# [models.x] is there already: set its engine = "x"' in said


# ── wfpy engines list ─────────────────────────────────────────────────────


def test_the_engines_a_project_can_use(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("mine", "horn"):
        _engine_tools.new(name)
    (project / "engines" / "horn" / "engine.toml").write_text("contract = 1\n")
    packages = {
        name: [_engines._Shipped(f"wfpy-{name}", "2.0", str(project / "engines" / "mine"))]
        for name in ("mine", "other")
    }
    _with_packages(monkeypatch, packages)
    _tables(
        project,
        '[engines.mine]\npath = "engines/mine"\n[engines.horn]\npath = "engines/horn"\n'
        '[engines.diffusers]\npath = "engines/mine"\n',
    )
    status, said = _wfpy(capsys, "engines", "list")
    assert status == 0
    for line in (
        "mine 1  (this project: engines/mine)",
        "  Makes sound (.wav) from text.",
        "  It is used in place of the installed wfpy-mine 2.0.",
        f"  It is used in place of the installed {_engines.driver().where}.",
        "other 1  (installed: wfpy-other 2.0)",
        "fake 1  (wfpy's own)",
        "horn  (this project: engines/horn)",
        "  It cannot be used. The engine 'horn' has a mistake in its engine.toml.",
    ):
        assert line in said.splitlines(), said
    status, said = _wfpy(capsys, "engines", "list", "--json")
    engines = json.loads(said)["engines"]
    assert {name: entry["source"] for name, entry in engines.items()} == {
        "diffusers": "project",
        "horn": "project",
        "mine": "project",
        "other": "installed",
        "fake": "wfpy",
    }
    assert engines["mine"]["replaces"] == "the installed wfpy-mine 2.0"
    assert "has a mistake in its engine.toml." in engines["horn"]["fault"]
    # Every key a right one has, so that a reader needs no other form.
    assert set(engines["horn"]) >= set(engines["mine"]) - {"version", "about", "replaces"}
    assert engines["mine"]["options"]["steps"]["max"] == 100


def test_an_engine_is_told_as_the_feature_tells_it(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """``list --json`` gives a project's engines in the form the feature
    ``agentTransports`` gives wfpy's own and the installed ones, one that
    cannot be used among them, so that an editor reads one form."""
    broken = _engines._Shipped("wfpy-broken", "1.0", str(project))
    _with_packages(monkeypatch, {"broken": [broken]})
    listed = json.loads(_wfpy(capsys, "engines", "list", "--json")[1])["engines"]
    feature = agent_transports()["engines"]
    assert set(feature) == {"broken", "diffusers", "fake"} and feature["broken"]["fault"]
    for name, told in feature.items():
        assert {key: listed[name][key] for key in told} == json.loads(json.dumps(told))


def test_the_lists_json_is_what_the_guide_says(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An editor reads it: the guide's example, whole, and each field an entry
    can have in the guide's table."""
    tones = project / "engines" / "tones"
    tones.mkdir(parents=True)
    (tones / "engine.toml").write_text(_blocks(GUIDE, "toml")[0], encoding="utf-8")
    (tones / "engine.py").write_text(CODE, encoding="utf-8")
    tables = "".join(f'[engines.{n}]\npath = "engines/{n}"\n' for n in ("tones", "horn"))
    _tables(project, tables)
    (project / "below").mkdir()
    argv = ("engines", "list", "--json", "--workspace")
    status, said = _wfpy(capsys, *argv, str(project / "below"))
    given = json.loads(said.replace(str(project), "/home/me/flow"))
    (example,) = (json.loads(block) for block in _blocks(GUIDE, "json"))
    assert status == 0
    assert {name: given["engines"][name] for name in ("horn", "tones")} == example["engines"]
    # From a folder outside the project, each path of a fault is whole.
    (project.parent / "elsewhere").mkdir()
    monkeypatch.chdir(project.parent / "elsewhere")
    horn = json.loads(_wfpy(capsys, *argv, str(project))[1])["engines"]["horn"]
    assert f"there is no folder {project}/engines/horn." in horn["fault"]
    installed = _engines._Shipped("wfpy-tones", "2.0", str(tones))
    _with_packages(monkeypatch, {"tones": [installed]})
    entries = json.loads(_wfpy(capsys, *argv, str(project))[1])["engines"].values()
    assert _table("## The list, for an editor") == {key for entry in entries for key in entry}
    # No JSON for a file that cannot be read.
    _tables(project, "[engines.tones\n")
    status, said = _wfpy(capsys, *argv, str(project))
    assert status == 1 and said.startswith("Error: ") and "connectors.toml" in said


# ── wfpy engines check, with nothing loaded ───────────────────────────────

DATA = """contract = 1
version = "1"
[makes.audio]
extensions = [".wav"]
inputs = ["text"]
[options]
steps = { max = 50, default = 4 }
"""
CODE = """
def load(request, job):
    return {}

def generate(model, request, job):
    outputs, steps = request["outputs"], job.option("steps")
    for number, output in enumerate(outputs):
        for step in range(steps):
            job.step(number * steps + step + 1, len(outputs) * steps)
        size = 20 + output["seed"] % 50
        job.write_sound(output, ([0.5] * size + [-0.5] * size) * 40, 8000)
"""


def _engine(project: Path, code: str = CODE, data: str = DATA, tables: str = "") -> None:
    """The project's engine ``mine``, and its model ``m``."""
    folder = project / "engines" / "mine"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "engine.toml").write_text(data, encoding="utf-8")
    (folder / "engine.py").write_text(code, encoding="utf-8")
    _tables(
        project,
        '[engines.mine]\npath = "engines/mine"\n[models.m]\nengine = "mine"\n' + tables,
    )


def _checks(capsys: pytest.CaptureFixture[str], *argv: str) -> dict[str, Any]:
    """``wfpy engines check mine --json``: the outcomes and texts by name."""
    status, said = _wfpy(capsys, "engines", "check", "mine", "--json", *argv)
    # After it, on stderr, that something goes on, on a busy machine.
    found: dict[str, Any] = json.JSONDecoder().raw_decode(said)[0]
    assert found["ok"] is (status == 0)
    assert found["ok"] is all(one["outcome"] != "failed" for one in found["checks"])
    return found


def _said(found: dict[str, Any], outcome: str) -> str:
    return "\n".join(one["said"] for one in found["checks"] if one["outcome"] == outcome)


@pytest.mark.parametrize(
    ("code", "data", "says"),
    [
        (CODE.replace("return {}", "return {"), DATA, "engine.py, line 3"),
        (CODE.replace("def generate(", "def generates("), DATA, "has no function generate"),
        (CODE.replace("(model, request, job)", "(request, job)"), DATA,
         "generate has the wrong arguments. Write def generate(model, request, job):"),
        (CODE + "\ndef look(request, job):\n    return {}\n", DATA,
         'write answers = ["look"] in engine.toml, above its first table.'),
        (CODE, 'answers = ["look"]\n' + DATA, "has no function look"),
        ("import wave\n" + CODE, DATA + '[[packages]]\nmodule = "wave"\nsay = "x"\n',
         "engine.py imports wave as soon as it is read. Import wave inside load"),
        (CODE, DATA + '[[packages]]\nmodule = "no_such"\npip = "no-such"\n',
         "-m pip install no-such"),
        (CODE, 'python = ">=3.99"\n' + DATA, "The engine 'mine' needs Python 3.99 or newer"),
        ("import os\nos._exit(3)\n", DATA, "Reading engine.py ended the Python it was read in"),
        (CODE, DATA.replace("max = 50", "max = 0"), "engine.toml, line 7: [options] steps: "),
    ],
)  # fmt: skip
def test_a_mistake_of_an_engine_is_said_with_nothing_loaded(
    project: Path, capsys: pytest.CaptureFixture[str], code: str, data: str, says: str
) -> None:
    _engine(project, code, data)
    found = _checks(capsys)
    assert says in _said(found, "failed"), found
    # With --real the model is not loaded: what is wrong comes first.
    assert "Mend what failed above first" in _said(_checks(capsys, "--real"), "not checked")
    assert not list((project / "engines").rglob("__pycache__"))


def test_a_package_that_only_some_models_need_is_said_and_is_no_fault(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    some = '[[packages]]\nmodule = "{0}"\npip = "{0}"\nfor = "a hum"\n'
    # One that every model needs and that is here, from an address, is no fault.
    its = '[[packages]]\nmodule = "sqlite3.dbapi2"\npip = "hum @ git+https://hum.example/hum"\n'
    _engine(project, CODE, DATA + some.format("no_such") + some.format("sqlite3") + its)
    found = _checks(capsys)
    assert "Its Python has sqlite3 and sqlite3.dbapi2." in _said(found, "passed")
    assert "Its Python does not have no_such (for a hum)." in _said(found, "not checked")
    assert not _said(found, "failed")


def test_a_check_of_a_right_engine_says_what_it_did_not_do(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _engine(project, "print('noise')\nprint('more \\x1b[31m')\n" + CODE)
    before = sorted(project.rglob("*"))
    for named in ("mine", "engines/mine", str(project / "engines" / "mine")):
        status, said = _wfpy(capsys, "engines", "check", named)
        assert status == 0 and said.startswith("The engine 'mine': "), said
        assert "3 passed, 0 failed, 1 not checked." in said
        assert "Its model: not loaded. Add --real" in said
        # What its code prints is shown, and runs nothing in the terminal.
        assert "\n             It printed:\n               noise\n" in said and "\x1b" not in said
    assert sorted(project.rglob("*")) == before


def test_an_installed_engine_with_no_table_is_checked_by_its_name(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its model too: an engine that lists no model has one, of its name."""
    _engine(project)
    shipped = _engines._Shipped("wfpy-far", "2.0", str(project / "engines" / "mine"))
    _with_packages(monkeypatch, {"far": [shipped]})
    _tables(project, "")
    status, said = _wfpy(capsys, "engines", "check", "far", "--real")
    assert status == 0 and "The model 'far' loads in" in said, said


MISTAKES = """contract = 1
version = ""
colour = "red"
[makes.audio]
extensions = [".wav"]
inputs = ["text"]
[options]
tempo = {}
steps = { max = 0 }
"""


@pytest.mark.parametrize("ends", ["\n", "\r\n"])
def test_every_mistake_of_a_data_file_is_a_line_of_the_check(
    project: Path, capsys: pytest.CaptureFixture[str], ends: str
) -> None:
    """By the lines of the file, as a person mends them, whatever ends each."""
    _engine(project)
    data = project / "engines" / "mine" / "engine.toml"
    data.write_bytes(MISTAKES.replace("\n", ends).encode())
    said = _said(_checks(capsys), "failed").splitlines()
    assert [line.partition(":")[0] for line in said] == [
        f"engine.toml, line {n}" for n in (2, 3, 8, 9)
    ], said
    data.write_text("contract = 9\ncolour = 'red'\n")
    said = _said(_checks(capsys), "failed")
    assert "engine.toml, line 1: " in said and "newer wfpy" in said and "colour" not in said


@pytest.mark.parametrize("more", ["", ", start_new_session=True"])
def test_a_program_started_at_the_top_of_the_code(
    project: Path, capsys: pytest.CaptureFixture[str], more: str
) -> None:
    """The check does not wait for it, says it, and ends it."""
    lasts = f"611.{os.getpid()}{len(more)}"  # no other test's
    _engine(project, f"import subprocess\nsubprocess.Popen(['sleep', '{lasts}']{more})\n" + CODE)
    began = time.monotonic()
    said = _said(_checks(capsys), "failed")
    assert time.monotonic() - began < 40
    assert f"starts a program as soon as it is read: sleep {lasts}. Start it in" in said
    assert lasts not in _running()


def _running() -> str:
    return subprocess.run(
        ["ps", "-A", "-ww", "-o", "args="], capture_output=True, text=True, check=True
    ).stdout


def test_code_that_is_read_for_too_long(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_engine_check, "CODE_S", 1.0)
    _engine(project, "import time\ntime.sleep(20)\n" + CODE)
    assert "engine.py was still being read after 1 s. Do nothing" in _said(
        _checks(capsys), "failed"
    )


def test_the_code_is_read_as_its_host_runs_it(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """With the ``env`` of the host's table, and on the host of the model
    that is named; another host only where it is asked for."""
    tables = (
        'host = "far"\n[models.n]\nengine = "mine"\n'
        '[hosts.default]\nenv = { FLAG = "here" }\n[hosts.far]\npython = "/no/such/python"\n'
    )
    _engine(project, "import os\nassert os.environ['FLAG'] == 'here'\n" + CODE, tables=tables)
    assert "host 'far' does not start" in _said(_checks(capsys, "--model", "m"), "failed")
    assert _checks(capsys, "--model", "n")["ok"]
    assert _checks(capsys, "--model", "m", "--host", "default")["ok"]
    found = _checks(capsys, "--real", "--model", "n")
    assert "The model 'n' loads" in _said(found, "passed")


def test_what_is_checked_is_what_was_named(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """An engine's name wins over a folder called the same; a path is a path;
    a folder that a table reaches by a link is that table's engine."""
    _engine(project)
    (project / "mine").mkdir()
    assert _wfpy(capsys, "engines", "check", "mine")[0] == 0
    assert "There is no file engine.toml in" in _wfpy(capsys, "engines", "check", "./mine")[1]
    (project / "link").symlink_to("engines/mine")
    _tables(project, '[engines.other]\npath = "link"\n')
    status, said = _wfpy(capsys, "engines", "check", "engines/mine")
    assert status == 0 and said.startswith("The engine 'other': "), said


def test_a_model_that_is_not_there_is_refused_before_anything_starts(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A name typed wrong: neither the code is read nor a host started."""
    _engine(project, tables='model = "org/name"\n')
    monkeypatch.setattr(_engine_check, "_probed", None)
    status, said = _wfpy(capsys, "engines", "check", "mine", "--real", "--model", "mm")
    assert status == 1 and "Error: The engine 'mine' has no model 'mm'.\n" in said
    assert "  Its models here: m.\n" in said and 'with engine = "mine", in' in said


@pytest.mark.parametrize(
    ("refuses", "code", "failed"),
    [("video", "bad-options", 0), ("video", "unsupported-pipeline", 0), ("video", "bad-input", 1),
     ("video image", "bad-options", 1)],
)  # fmt: skip
def test_a_model_that_makes_one_kind_of_its_engines_two(
    project: Path, capsys: pytest.CaptureFixture[str], refuses: str, code: str, failed: int
) -> None:
    """An engine may have a model for each kind it makes: what this one does
    not make is not checked, in the engine's words, and is no fault of the
    engine; that it makes nothing at all is one."""
    data = (_engines.OWN_FOLDER / "fake" / "engine.toml").read_text(encoding="utf-8")
    data = re.sub(r"(?ms)^\[makes\.audio\]$.*?(?=^\[)", "", data)
    source = (_engines.OWN_FOLDER / "fake" / "engine.py").read_text(encoding="utf-8")
    source = source.replace("\ndef load(", "\ndef its_load(") + f"""

def load(request, job):
    if request["kind"] in {refuses.split()}:
        raise job.error("{code}", "This model makes no such file.")
    return its_load(request, job)
"""
    _engine(project, code=source, data=data)
    found = _checks(capsys, "--real")
    fails = [one["said"] for one in found["checks"] if one["outcome"] == "failed"]
    assert len(fails) == failed, fails
    if code != "bad-input":
        said = _said(found, "not checked")
        assert "This model makes no video, its engine says. To check that, name another" in said
        assert said.count("This model makes no such file.") == len(refuses.split())
    assert ("It makes a .png file" in _said(found, "passed")) is ("image" not in refuses)


@pytest.mark.parametrize("model", ["m", "org/name", "FOLDER"])
def test_a_model_may_be_named_by_its_table_its_model_or_its_folder(
    project: Path, capsys: pytest.CaptureFixture[str], model: str
) -> None:
    _engine(project, tables='model = "org/name"\n')
    (project / "weights").mkdir()
    model = model.replace("FOLDER", "weights")
    found = _checks(capsys, "--real", "--model", model)
    named = "m" if model != "weights" else str(project / "weights")
    assert found["ok"] and f"The model '{named}' loads" in _said(found, "passed"), found


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["nobody"], "There is no engine or folder 'nobody'. The engines here are diffusers, fake "
         "and mine."),
        (["mine", "--real", "--model", "other"], "The model 'other' runs on the engine 'fake'"),
        (["mine", "--host", "none"], "There is no table [hosts.none] in"),
        (["mine", "--input", "clip.mp4"], "--input clip.mp4: write it as ROLE=FILE, with ROLE"),
        (["mine", "--input", "video=no.mp4"], "--input video=no.mp4: there is no file no.mp4."),
        (["mine", "--real"], "Say which model to load: --model with one of m, n."),
    ],
)
def test_a_check_that_cannot_begin(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    argv: list[str],
    says: str,
) -> None:
    tables = '[models.n]\nengine = "mine"\n[models.other]\nengine = "fake"\n'
    _engine(project, tables=tables)
    # An installed engine of the same name is the same name.
    shipped = _engines._Shipped("wfpy-mine", "2.0", str(project / "engines" / "mine"))
    _with_packages(monkeypatch, {"mine": [shipped]})
    status, said = _wfpy(capsys, "engines", "check", *argv)
    assert status == 1 and f"Error: {says}" in said, said


def test_a_folder_that_is_no_engine_and_a_python_that_is_not_there(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    (project / "empty").mkdir()
    status, said = _wfpy(capsys, "engines", "check", "empty")
    assert status == 1 and "There is no file engine.toml in" in said
    assert "There is no file engine.py in" in said
    _engine(project, tables='host = "far"\n[hosts.far]\npython = "/no/such/python"\n')
    found = _checks(capsys)
    says = "The Python of the host 'far' does not start: /no/such/python"
    assert says in _said(found, "failed")


# ── With the model ────────────────────────────────────────────────────────

#: A stop's grace short enough to wait for, where an engine ignores it.
SHORT = "[hosts.default]\ncancel_grace_s = 2.0\n"
LOOP = "        for step in range(steps):\n"
WRITES = "        job.write_sound(output, ([0.5] * size + [-0.5] * size) * 40, 8000)\n"
LOUD = "b'\\x00\\x40\\x00\\xc0' * (100 + output['seed'])"
BY_HAND = (
    "        import wave\n"
    "        with wave.open(output['path'], 'wb') as f:\n"
    "            f.setparams((1, 2, 8000, 0, 'NONE', 'NONE'))\n"
    f"            f.writeframes({LOUD})\n"
)


@pytest.mark.parametrize("what", ["the document's", "the guide's", "fake"])
def test_the_engines_wfpy_shows_pass_every_check(
    project: Path, capsys: pytest.CaptureFixture[str], what: str
) -> None:
    """The tone engine of the contract, the whole engine of the guide, and
    wfpy's own: nothing failed. A stop ends each but the contract's, which
    says its steps before its work and not during it."""
    name = "fake"
    # Its steps take no time of their own: given some, a stop has one to meet.
    _tables(project, '[models.f]\nengine = "fake"\nstep_ms = 5\n')
    if what != "fake":
        document = "docs/engines.md" if what == "the guide's" else "docs/proposals/engines.md"
        data = next(b for b in _blocks(ROOT / document, "toml") if "A tone, its pitch" in b)
        code = next(b for b in _blocks(ROOT / document, "python") if b.startswith('"""Tones'))
        _engine(project, code, data)
        name = "mine"
    status, said = _wfpy(capsys, "engines", "check", name, "--real")
    assert status == 0 and " 0 failed, " in said, said
    kinds = 3 if what == "fake" else 1
    if what != "the document's":
        assert len(re.findall(r"^passed +A stop ends it in ", said, re.M)) == kinds, said
    assert len(re.findall(r"^passed +One seed twice makes the same ", said, re.M)) == kinds
    assert said.count("Two outputs of one firing, with two seeds, are two different ") == kinds
    assert 'Good to know: An agent\'s options["seed"] is a base.' in said
    place = re.findall(r'cannot see everything. Read "(.+)" in docs/engines.md of', said)
    assert len(place) == 1 and f"\n## {place[0]}\n" in GUIDE.read_text(encoding="utf-8")


STEP = "            job.step(number * steps + step + 1, len(outputs) * steps)\n"
SLOWLY = "            import time; time.sleep(0.02)\n"
TRIES = "            try:\n    " + STEP
READ = '    outputs, steps = request["outputs"], job.option("steps")\n'
SWALLOWS = CODE.replace(
    STEP, SLOWLY + TRIES + "            except Exception:\n                pass\n"
)
SECONDS = DATA + "seconds = { max = 9, default = 0.25 }\n"
#: A sound that lasts as long as the agent asks, which CODE's does not.
LASTS = CODE.replace(
    "([0.5] * size + [-0.5] * size) * 40",
    "[(-1) ** (n // size) / 2 for n in range(int(job.option('seconds') * 8000))]",
)
PROGRAM = "import subprocess; subprocess.Popen(['sleep', '612.PID'])\n".replace(
    "PID", str(os.getpid())
)
ALONE = PROGRAM.replace("'])", "'], start_new_session=True)")


@pytest.mark.parametrize(
    ("code", "data", "check", "says", "guide"),
    [
        (CODE.replace("return {}", "raise KeyError('x')"), DATA, "load",
         "The model does not load. The engine 'mine' failed: KeyError: 'x'\nIn engine.py, line 3",
         ""),
        (CODE.replace(WRITES, "        open(output['path'], 'w').write('no')\n"), DATA, "make",
         "The file does not begin as a .wav file does.", "begins as such a file does"),
        (CODE.replace(WRITES, BY_HAND.replace(LOUD, "bytes(800)")), DATA, "make",
         "is only silence", ""),
        # What it says of its files.
        (CODE.replace(WRITES, BY_HAND + "        job.wrote(output, seconds=9, sampleRate=8000)\n"),
         DATA, "facts", "job.wrote says seconds=9 of the file Out1.wav, and its length is 0.0",
         "what `job.wrote` says is what the file has"),
        (CODE + "        number and job.wrote(output, channels=2)\n", DATA, "facts",
         "job.wrote says channels=2 of the file Out2.wav, one of two, and its number of channels",
         ""),
        (CODE + "        job.wrote(output, frames=99, width=4)\n", DATA, "facts",
         "job.wrote says width=4 and frames=99 of a sound, which has none.",
         "`width`, `height`, `frames` and `fps` of a video, the first two of a picture"),
        # Its steps.
        (CODE.replace(LOOP, "        for step in ():\n"), DATA, "steps",
         "It never calls job.step", "`job.step` is called, never goes back, and ends at its total"),
        (CODE.replace("len(outputs) * steps)", "9 * steps)"), DATA, "steps",
         "Its last job.step said 4 of 36.", ""),
        (CODE.replace("len(outputs) * steps)", "steps)"), DATA, "steps",
         "With two outputs: Its last job.step said 8 of 4.", "with two outputs too"),
        (CODE.replace(STEP, "            job.step(step + 1, steps)\n"), DATA, "steps",
         "With two outputs: job.step said 4 of 4, and then 1 of 4.",
         "how many so far, of how many for all the outputs"),
        (CODE.replace(STEP, "            job.step((3, 2, 1, 4)[step % 4], 4)\n"), DATA, "steps",
         "job.step said 3 of 4, and then 2 of 4. Each job.step says how many", ""),
        (CODE.replace(STEP, "            for _ in 0, 0: job.step(4 if step == 3 else 1, 4)\n"),
         DATA, "steps",
         "job.step was called 8 times, mostly with one number.", ""),
        (CODE.replace(STEP, "            total = len(outputs) * steps\n"
                      "            last = number * steps + step == total - 1\n"
                      "            job.step(total if last else 1, total)\n"),
         DATA, "steps",
         "With two outputs: job.step was called 8 times, mostly with one number.", ""),
        # Its seeds and outputs.
        (CODE.replace('output["seed"]', "0"), DATA, "two-seeds", "Two seeds made the same sound.",
         "two seeds make two files"),
        (CODE.replace("in enumerate(outputs)", "in enumerate(outputs[:1])"), DATA, "two-outputs",
         "Two outputs in one firing: The engine 'mine' wrote no file for output 'Out2'", ""),
        # What it leaves.
        (CODE + "        open(output['path'] + '.tmp', 'w').close()\n", DATA, "files",
         "It leaves .Out1.part.wav.tmp and .Out2.part.wav.tmp beside its file, in the person's",
         "one that you write beside them stays in the person's folder"),
        (CODE + "        import tempfile; tempfile.mkstemp(prefix='left-')\n", DATA, "files",
         "in the temporary folder, and more with each firing.",
         "no file beside the output or in the temporary folder"),
        (CODE.replace(READ, READ + "    " + PROGRAM), DATA, "programs",
         f"It leaves a program running after each file: sleep 612.{os.getpid()}. End it before",
         "**End it before `generate` returns,**"),
        (CODE.replace("return {}", ALONE + "    return {}"), DATA, "programs",
         f"It left a program running after its model was gone: sleep 612.{os.getpid()}. A run",
         "**Do not give it a session of its own** (`start_new_session`)"),
        # Its options.
        (CODE, SECONDS, "options", "seconds = 0.25 and seconds = 0.125 made two sounds of the same "
         'length. Read job.option("seconds") in generate, or take seconds out of engine.toml.',
         "For `steps`, `seconds`, `size` and `frames` it fails where two values make the same"),
        (CODE.replace('job.option("steps")', "4"), DATA, "options",
         "steps = 4 and steps = 2 made two sounds with the same number of steps.", ""),
        (CODE.replace(READ, READ + "    assert steps != 2\n"), DATA, "options",
         "With steps = 2, which engine.toml allows: The engine 'mine' failed: AssertionError", ""),
        # A stop.
        (SWALLOWS, DATA, "stop",
         "A stop did not end it in 1 s, so wfpy ended its process, and the model had to load "
         "again. At a stop job.step raises job.Cancelled: let it pass.",
         "An engine that catches `job.Cancelled` and goes on is a fault"),
        (CODE.replace(STEP, SLOWLY + TRIES + "            except job.Cancelled:\n"
                      "                time.sleep(60)\n"), DATA, "stop",
         "and the model had to load again. In long work without steps, ask job.cancelled().",
         "put `except job.Cancelled: raise` before it"),
        (CODE.replace(STEP, SLOWLY + TRIES + "            except job.Cancelled:\n"
                      "                raise OSError('x')\n"), DATA, "stop",
         "A stop became an error. The engine 'mine' failed: OSError: x", ""),
        (CODE.replace(STEP, SLOWLY + STEP).replace(LOOP, "        aside = output['path'] + '.tmp'\n"
                      "        open(aside, 'w').close()\n" + LOOP)
         + "        import os; os.remove(aside)\n", DATA, "stop", "A stop left .Out1.part.wav.tmp.",
         "leaves nothing, and the model goes on working"),
        (CODE.replace(STEP, SLOWLY + STEP).replace(READ, READ + "    " + PROGRAM.replace(
            "subprocess.Popen", "p = subprocess.Popen")) + "    p.kill(); p.wait()\n", DATA, "stop",
         f"A stop left a program running: sleep 612.{os.getpid()}. End it in a finally",
         "at a stop too: in a `finally`"),
        # What it says no to.
        (CODE.replace(READ, READ + "    request['prompt'].split()[0]\n"), DATA, "refusal",
         "An empty text ended its process, and the model had to load again.",
         "an empty text and a broken file do not end the process"),
        (CODE.replace(READ, READ + "    if not request['prompt']:\n"
                      "        raise job.error('bad-text', 'x')\n"),
         DATA, "refusal", "The engine gave the code 'bad-text', which wfpy does not have",
         "is taken for a fault, and ends the process"),
        # Its memory.
        (CODE + "\ndef weights_mb(request, job):\n    return 1 / 0\n", DATA, "weights",
         "weights_mb gives no number.", ""),
        (CODE + "\ndef weights_mb(request, job):\n    raise job.error('moon', 'It hides')\n", DATA,
         "weights", "It hides. The engine gave the code 'moon', which wfpy does not have.", ""),
        (CODE.replace("return {}", "raise job.error('engine-missing', 'It needs hum.', "
                      "packages=['--pre hum', 'ear'])"), DATA, "load",
         "packages= takes packages, as \"hum[sound]>=1.0\" or at an address, and no option of "
         "pip's. Give the whole command in command= where it needs one.",
         "none is an option of `pip`"),
        (CODE + "\ndef release(model, job):\n    raise job.error('moon', 'It stays')\n", DATA,
         "release", "It stays. The engine gave the code 'moon', which wfpy does not have.", ""),
        (CODE + "\ndef release(model, job):\n    raise OSError('x')\n", DATA, "release",
         "the library has to be read again. The engine 'mine' failed: OSError: x\nIn engine.py, "
         "line ", ""),
        (CODE + "\ndef release(model, job):\n    global load\n    def load(request, job):\n"
         "        raise job.error('no-memory', 'it is still held')\n", DATA, "release",
         "After a release it does not load again. It is still held", ""),
        (CODE.replace("return {}", "KEPT.append(bytearray(100 << 20)); return {}") + "KEPT = []\n",
         DATA, "release", "It keeps 100 MB more of the computer's memory each time",
         "what grows each time is held by your code"),
    ],
    ids=_short,
)  # fmt: skip
def test_a_fault_a_run_would_meet_is_found(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    code: str,
    data: str,
    check: str,
    says: str,
    guide: str,
) -> None:
    """Each by its own check and by no other before it; and where the guide
    asks it, in these words."""
    assert guide in " ".join(GUIDE.read_text(encoding="utf-8").split())
    _engine(project, code, data, tables=SHORT)
    found = _checks(capsys, "--real")
    failed = [one for one in found["checks"] if one["outcome"] == "failed"]
    assert [one["name"] for one in failed][:1] == [check], found
    assert says in failed[0]["said"], found
    assert f"612.{os.getpid()}" not in _running()


@pytest.mark.parametrize(
    ("code", "data", "says", "guide"),
    [
        # Only what engine.toml allows is asked for.
        (CODE.replace(READ, READ + "    assert steps == 1\n"),
         DATA.replace("max = 50, default = 4", "max = 1"),
         "It calls job.step once for each file. That is right for a model that works in",
         "It asks only for what your `engine.toml` allows: the fewest steps, and values within"),
        (CODE.replace(READ, READ + "    assert steps in (25, 50)\n"),
         DATA.replace("max = 50, default = 4", "values = [25, 50], default = 50"), "25 steps.", ""),
        (CODE.replace(READ, READ + "    assert steps >= 12\n"),
         DATA.replace("max = 50, default = 4", "min = 12, max = 50"), "12 steps.", ""),
        (LASTS.replace(READ, READ + "    assert job.option('seconds') >= 2\n"),
         DATA + "seconds = { min = 2, max = 9, default = 2 }\n",
         "Of its options, steps and seconds change what it makes.", ""),
        # One long call: a stop waits for its end, or for its process's.
        (CODE.replace(LOOP, "        import time; time.sleep(1.3)\n        for step in ():\n")
         + "        job.step(number + 1, len(outputs))\n", DATA.partition("[options]")[0],
         "A stop waits for one call of your library to end. That is longer than wfpy waits (1 s)",
         "Call `job.step` once after each file: `job.step(number + 1, len(outputs))`."),
        # What is kept once is the engine's to keep.
        (CODE.replace("def generate", "KEPT = []\ndef generate").replace(
            READ, READ + "    import subprocess, tempfile\n    if not KEPT:\n        KEPT.append("
            f"subprocess.Popen(['sleep', '612.{os.getpid()}']))\n        tempfile.mkstemp()\n"),
         DATA, "It leaves no other file, and no program running.",
         "A program that you keep for the next firing is fine"),
        (CODE.replace("return {}", "KEPT[:] = [bytearray(100 << 20)]; return {}") + "KEPT = []\n",
         DATA, "Released and loaded again", ""),
        # A kind of file that the check cannot read is not said to be compared.
        (CODE.replace(WRITES, "        if output['ext'] == '.wav':\n    " + WRITES
                      + "        else:\n"
                      "            open(output['path'], 'wb').write(b'OggS' * 90)\n"
                      "            job.wrote(output, seconds=3)\n"),
         DATA.replace('[".wav"]', '[".wav", ".ogg"]\nwrites = true'),
         "number of channels it reports are those of the file. Not read: the .ogg file.",
         "`writes = true` where your code writes the file itself and not `job.write_sound`"),
        # A file of its own in the place of the one `write_sound` wrote, of which
        # it says less: what wfpy knew of the first is not held to the second.
        (CODE.replace(WRITES, WRITES + "        import wave\n"
                      "        with wave.open(output['path'], 'wb') as own:\n"
                      "            own.setparams((2, 2, 8000, 0, 'NONE', ''))\n"
                      "            own.writeframes(bytes([0, 40 + output['seed'] % 80]) * 32000)\n"
                      "        job.wrote(output, seconds=2, sampleRate=8000)\n"), DATA,
         "The length and rate it reports are those of the file.",
         "put another in its place, say all of it again"),
        # A number of a library's own class, and steps of no known total.
        (CODE.replace(", len(outputs) * steps)", ")") + "        import fractions\n"
         "        job.wrote(output, channels=fractions.Fraction(1))\n", DATA,
         # Said again of the file, it adds to what `write_sound` said.
         "number of channels it reports are those of the file.",
         "A number of numpy's or PyTorch's will do"),
    ],
    ids=_short,
)  # fmt: skip
def test_a_right_engine_that_looks_unusual_passes(
    project: Path, capsys: pytest.CaptureFixture[str], code: str, data: str, says: str, guide: str
) -> None:
    assert guide in " ".join(GUIDE.read_text(encoding="utf-8").split())
    _engine(project, code, data, tables=SHORT)
    found = _checks(capsys, "--real")
    assert found["ok"], found
    assert says in _said(found, "passed"), found


@pytest.mark.parametrize(
    ("does", "guide"),
    [
        ("if not KEPT:\n        import urllib.request\n        KEPT.append(1)\n"
         "        urllib.request.urlretrieve(FROM, ELSEWHERE)",
         "any other fetches with nothing said."),
        ("import threading\n    threading.Thread(target=__import__('time').sleep, args=(600,), "
         "daemon=True).start()", "**A thread left running after `generate` returns.**"),
        ("open(f\"{ELSEWHERE}{outputs[0]['seed']}\", 'w').close()",
         "The check looks beside the output and in the temporary folder."),
    ],
    ids=["a fetch", "a thread", "a file"],
)  # fmt: skip
def test_what_the_check_cannot_see_is_in_the_guide(
    project: Path, capsys: pytest.CaptureFixture[str], tmp_path: Path, does: str, guide: str
) -> None:
    """Where the check learns to see one of these, the guide must no longer say
    that it cannot."""
    unseen = GUIDE.read_text(encoding="utf-8").partition("\n## What the check cannot see\n")[2]
    assert guide in " ".join(unseen.partition("\n## ")[0].split())
    (tmp_path / "part").write_text("a part of the model")
    top = f"KEPT = []\nFROM = {(tmp_path / 'part').as_uri()!r}\n"
    top += f"ELSEWHERE = {str(tmp_path / 'elsewhere')!r}\n"
    _engine(project, top + CODE.replace(READ, READ + f"    {does}\n"))
    found = _checks(capsys, "--real")
    assert found["ok"], found
    if "ELSEWHERE" in does:
        assert list(tmp_path.glob("elsewhere*"))


def test_an_engine_too_quick_for_a_stop_is_not_tried(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """It lets every stop pass, and the check cannot know: the guide says so."""
    said = f"The check asks for up to {_engine_trial.STOP_FILES:,} files, to have time for a stop."
    assert said in " ".join(GUIDE.read_text(encoding="utf-8").split())
    monkeypatch.setattr(_engine_trial, "STOP_FILES", 1)
    monkeypatch.setattr(_engine_trial, "STOP_SEEN_S", 60.0)
    _engine(project, SWALLOWS.replace("0.02", "0"), tables=SHORT.replace("= 2", "= 120"))
    found = _checks(capsys, "--real")
    assert found["ok"] and "A stop: not tried, because it had made" in _said(found, "not checked")


def test_an_option_that_changes_nothing_is_said(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A guess and no fault: another text could show it."""
    more = "guidance = { max = 9, default = 3 }\nnegative_prompt = {}\n"
    _engine(project, data=DATA + more + "[extra]\nvoice = { type = 'str' }\n")
    found = _checks(capsys, "--real")
    said = "No change was seen from guidance and negative_prompt. That can be right. If generate"
    assert found["ok"] and said in _said(found, "not checked")
    assert "Of its options, steps change" in _said(found, "passed")
    said = "Not tried: voice. engine.toml does not name two values of it"
    assert said in _said(found, "not checked")


@pytest.mark.parametrize("a_step", [0.0, 0.01])
def test_an_engine_that_ignores_a_stop_and_ends_in_time(
    project: Path, capsys: pytest.CaptureFixture[str], a_step: float
) -> None:
    """A run's stop then waits for all its work, and says nothing: the check
    does, for a quick engine too."""
    _engine(project, SWALLOWS.replace("0.02", str(a_step)), tables=SHORT.replace("= 2", "= 60"))
    said = _said(_checks(capsys, "--real"), "failed")
    assert "A stop does not end it. It was told to stop at its first step, and it went on" in said


def test_an_engine_that_says_its_steps_before_its_work(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop cannot reach it, which is no proof that it would not obey."""
    monkeypatch.setattr(_engine_trial, "STOP_WORK_S", 1.0)
    monkeypatch.setattr(_engine_trial, "STOP_SEEN_S", 0.5)
    # One call for them all, which lets pass a stop that comes while it runs:
    # the order is then the same on a slow machine.
    once = (
        "            if step == number == 0:\n"
        "                try: job.step(steps, steps)\n"
        "                except job.Cancelled: pass\n"
    )
    works = CODE.replace(STEP, once).replace(
        WRITES, "        import time; time.sleep(1.2)\n" + WRITES
    )
    _engine(project, works, tables=SHORT.replace("= 2", "= 60"))
    found = _checks(capsys, "--real")
    said = _said(found, "not checked")
    assert "A stop: not seen by the engine. After its last job.step it" in said and found["ok"], (
        found
    )


def test_the_time_a_check_says_is_the_engines_own(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Without the time the check itself takes to read what was printed."""
    read = _model_host_client.ModelHost.log_tail
    monkeypatch.setattr(
        _model_host_client.ModelHost, "log_tail", lambda host: (time.sleep(3), read(host))[1]
    )
    _engine(project)
    said = _said(_checks(capsys, "--real"), "passed")
    for line in (r"It makes a \.wav file in ([\d.]+) s", r"A stop ends it in ([\d.]+) s"):
        assert float(re.findall(line, said)[0]) < 3, said


def test_a_program_is_found_by_its_parent_too(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Where a system does not say a process's variables, as macOS."""
    monkeypatch.setattr(_engine_process.Programs, "_marked", lambda self, table: ())
    _engine(project, CODE.replace("return {}", ALONE + "    return {}"))
    assert "after its model was gone: sleep 612." in _said(_checks(capsys, "--real"), "failed")
    assert f"612.{os.getpid()}" not in _running()


def test_what_a_system_does_not_say_is_not_called_right(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_engine_trial, "off_the_card", lambda pid: None)
    _engine(project)
    found = _checks(capsys, "--real")
    said = "it works. What it keeps of the computer's memory is read on Linux only."
    assert found["ok"] and said in _said(found, "passed")


def test_what_an_engine_keeps_is_said_to_the_megabyte(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The readings of a real run, of an engine that keeps 100 MB at each
    load: the process grew by them and one page, and 101 was said, of two
    readings that were each cut to whole MB."""
    readings = iter([140284, 242684, 345088])
    monkeypatch.setattr(_engine_trial, "off_the_card", lambda pid: next(readings))
    _engine(project)
    assert "It keeps 100 MB more of" in _said(_checks(capsys, "--real"), "failed")
    assert not list(readings)


def test_a_process_s_memory_is_what_linux_counts_and_not_what_it_estimates(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """In kB, from the file whose figures are exact; from the other where a
    system has not the first; and nothing where it has neither."""
    process = tmp_path / "proc" / "7"
    process.mkdir(parents=True)
    monkeypatch.setattr(_engine_process, "Path", lambda path: tmp_path / path.lstrip("/"))
    assert _engine_process.off_the_card(7) is None
    (process / "status").write_text("VmRSS:\t  345600 kB\nRssAnon:\t  344576 kB\n")
    assert _engine_process.off_the_card(7) == 344576
    (process / "smaps_rollup").write_text(
        "5581000-7ffd000 ---p 00000000 00:00 0    [rollup]\n"
        "Rss:              352000 kB\nAnonymous:        345088 kB\nAnonHugePages:         0 kB\n"
    )
    assert _engine_process.off_the_card(7) == 345088


def test_what_an_engine_prints_is_shown(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Below the check it came in, once, with no traceback: a fault has its
    line. A check downloads nothing and leaves no bytecode."""
    code = CODE.replace("return {}", "print('it loads'); return {}").replace(
        READ, READ + "    print('it works')\n    request['prompt'].split()[0]\n"
    )
    code += "\ndef weights_mb(request, job):\n    print('it weighs')\n    return 1\n"
    _engine(project, code)
    found = _checks(capsys, "--real")
    assert [(one["name"], one["printed"]) for one in found["checks"] if one["printed"]] == [
        ("weights", ["it weighs"]),
        ("load", ["it loads"]),
        ("make", ["it works"]),
    ], found
    assert not list(project.rglob("__pycache__"))


def test_what_is_shown_of_a_log() -> None:
    lines = [
        "one", "Traceback (most recent call last):", '  File "x", line 1', "    f()", "",
        "KeyError: 'x'", "During handling of the above exception, another exception occurred:",
        "", "Traceback (most recent call last):", '  File "y"', "OSError", " 10%\r 20%\r 30%",
        "two",
    ]  # fmt: skip
    assert _engine_trial.printed_lines(lines) == ["one", "30%", "two"]


def test_a_long_load_says_that_it_goes_on(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_engine_trial, "SLOW_S", 0.2)
    _engine(project, CODE.replace("return {}", "import time; time.sleep(1.5); return {}"))
    said = _wfpy(capsys, "engines", "check", "mine", "--real")[1]
    assert re.search(r"The load goes on: \d s now, and 1200 s at most\.", said), said


@pytest.mark.parametrize(
    ("rule", "steps", "more", "two"),
    [
        ({"type": "int", "min": 1}, 8, 80, [8, 4]),
        ({"type": "int", "min": 1, "max": 1}, 1, 1, [1]),
        ({"type": "int", "min": 1, "default": 1}, 2, 20, [2, 1]),
        ({"type": "int", "min": 3, "max": 20, "default": 4}, 4, 20, [4, 8]),
        ({"type": "int", "min": 1, "values": [50, 25]}, 25, 50, [25, 50]),
        ({"type": "int", "min": 1, "values": [4]}, 4, 4, [4]),
    ],
)
def test_the_steps_asked_for_are_those_the_engine_takes(
    rule: dict[str, Any], steps: int, more: int, two: list[int]
) -> None:
    few = _engine_trial.few_steps(rule)
    assert (few, _engine_trial.steps_near(rule, few * 10)) == (steps, more)
    assert _engine_trial.two_values(rule, few) == two


@pytest.mark.parametrize(
    ("rule", "two"),
    [
        ({"type": "number", "min": 0, "minExclusive": True, "max": 600}, [1, 0.5]),
        ({"type": "number", "min": 0, "minExclusive": True, "max": 0.5}, [0.5, 0.25]),
        ({"type": "number", "min": 5, "minExclusive": True}, [6, 12]),
        ({"type": "bool"}, [False, True]),
        ({"type": "bool", "default": True}, [True, False]),
        ({"type": "size", "default": "256x256"}, ["256x256", "512x512"]),
        ({"type": "str"}, []),
        ({"type": "str", "values": ["a", "b", "c"], "default": "b"}, ["b", "a"]),
    ],
)
def test_two_values_of_an_option_are_within_its_bounds(
    rule: dict[str, Any], two: list[Any]
) -> None:
    assert _engine_trial.two_values(rule) == two


def test_a_generation_with_no_end_is_ended(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _engine(project, CODE.replace(LOOP, "        import time; time.sleep(60)\n" + LOOP))
    monkeypatch.setattr(_engine_trial.Trial, "_limit", lambda self: 1.0)
    found = _checks(capsys, "--real")
    assert "The generation was not over after 1 s, and wfpy ended it." in _said(found, "failed")


def test_files_are_given_to_an_engine_that_takes_them(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A picture, a clip and a sound that the check makes; a broken one,
    which an engine refuses in words or does not."""
    begins = {"video": b"\0\0\0 ftypisom", "reference": b"\x89PNG\r\n", "sound": b"RIFF"}
    code = CODE.replace(
        READ,
        READ + "    for role, path in request['inputs'].items():\n"
        f"        if not open(path, 'rb').read(20).startswith({begins}[role]):\n"
        "            raise job.error('bad-input', f'The {role} cannot be read.')\n",
    )
    data = DATA.replace(
        'inputs = ["text"]', 'inputs = ["video", "reference", "sound"]\nneeds = ["video"]'
    )
    _engine(project, code, data)
    found = _checks(capsys, "--real")
    assert found["ok"], found
    said = _said(found, "passed")
    assert "A firing with a picture works" in said and "A firing with a sound works" in said
    for thing in ("video", "reference", "sound"):
        assert f'it says no, and keeps the model. "The {thing} cannot be read."' in said
    _engine(project, CODE, data)
    said = _said(_checks(capsys, "--real"), "not checked")
    assert "A broken file for a video: it made a sound all the same, so it may not read" in said


def test_an_engine_that_wants_a_file_of_the_persons(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """One that says no to the check's own clip has made nothing: the exit
    status says so, and the person is told what to give it."""
    code = CODE.replace(
        READ,
        READ + "    path = request['inputs'].get('video')\n"
        "    if path and open(path, 'rb').read(4) != b'mine':\n"
        "        raise job.error('bad-input', 'The clip has no sound.')\n",
    )
    needs = DATA.replace('inputs = ["text"]', 'inputs = ["text", "video"]\nneeds = ["video"]')
    _engine(project, code, needs)
    found = _checks(capsys, "--real")
    assert not found["ok"]
    assert (
        "No sound was made. This engine needs a video, and it does not take the one this check "
        'makes: "The clip has no sound." Run the check again with one of yours: --input video=FILE'
    ) in _said(found, "failed")
    assert "The other checks were skipped, because no sound was made." in _said(
        found, "not checked"
    )
    (project / "clip.mp4").write_bytes(b"mine")
    assert _checks(capsys, "--real", "--input", "video=clip.mp4")["ok"]
    # Where the video is one more thing it may be given, the rest was checked.
    _engine(project, code, needs.replace('\nneeds = ["video"]', ""))
    found = _checks(capsys, "--real")
    assert found["ok"] and "A firing with a video: it does not take the one" in _said(
        found, "not checked"
    )
    # A fault of its code is one, whoever made the clip.
    _engine(project, CODE.replace(READ, READ + "    raise OSError('x')\n"), needs)
    assert "A .wav file: The engine 'mine' failed: OSError: x" in _said(
        _checks(capsys, "--real"), "failed"
    )


def test_the_files_the_check_makes(tmp_path: Path) -> None:
    """The clip's bytes are those that ffmpeg, PyAV and OpenCV read as 50
    frames of 128 by 128, 25 a second (2026-12-29): a change of them is read
    by these again."""
    import hashlib

    clip = Path(_engine_samples.write_sample("video", str(tmp_path))).read_bytes()
    assert (
        hashlib.sha256(clip).hexdigest()
        == "4d04521d25e0548ef75da479cfebd2a780ce7afe5a530ad21c50b861b824d6aa"
    )
    sound = _engine_outputs.wav_read(_engine_samples.write_sample("sound", str(tmp_path)))
    assert sound is not None and sound[:3] == (44100, 1, 88200) and any(sound[3])
    for role in ("reference", "mask"):
        path = _engine_samples.write_sample(role, str(tmp_path))
        assert _engine_outputs.facts_of(path) == {"width": 256, "height": 256}


LOOK = """
import os
def look(request, job):
    if not os.path.exists(os.path.join(os.environ.get("MY_CACHE", ""), "weights")):
        return {"why": "The weights are not here."}
    return {}
"""
STARTS_FROM_ITS_FILES = """
def start(job):
    open(os.path.join(os.environ["MY_CACHE"], "weights")).close()
"""


@pytest.mark.parametrize(
    ("code", "more", "outcome", "says"),
    [
        (LOOK, 'cache_env = ["MY_CACHE"]\n', "passed",
         'and loads nothing. "The weights are not here."'),
        ("def look(request, job):\n    return {}\n", 'cache_env = ["MY_CACHE"]\n', "failed",
         "with MY_CACHE at an empty folder, look did not say that the model is missing, and it was "
         "loaded. Name in cache_env every variable"),
        (LOOK, "", "not checked", 'cache_env = ["HF_HOME"]'),
        # `start` is called with no model there.
        (LOOK + STARTS_FROM_ITS_FILES, 'cache_env = ["MY_CACHE"]\n', "failed",
         "wfpy calls start before it looks for the model, which may not be here yet: read the "
         "model's files in load."),
    ],
)  # fmt: skip
def test_a_model_that_is_not_there_is_asked_for(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    code: str,
    more: str,
    outcome: str,
    says: str,
) -> None:
    (project / "weights").write_text("w")
    monkeypatch.setenv("MY_CACHE", str(project))
    _engine(project, CODE + code, f'answers = ["look"]\n{more}{DATA}')
    found = _checks(capsys, "--real")
    missing = next(one for one in found["checks"] if one["name"] == "missing")
    assert missing["outcome"] == outcome and says in missing["said"], found
    # The model that is there is loaded all the same.
    assert any(one["name"] == "load" and one["outcome"] == "passed" for one in found["checks"])


@pytest.mark.parametrize(
    ("does", "outcome", "says"),
    [
        ("return {'folder': home, 'files': [home + '/w']}", "passed",
         "by the files it names (1). wfpy does not ask it again before a run, until one of them"),
        ("return {'folder': home}", "passed",
         'It names no files, so wfpy asks it before every run. To spare that, return every file'),
        ("return {'why': 'No weights.'}", "failed",
         "The model 'm' is not on this computer: No weights."),
        ("return {'folder': home, 'files': [home]}", "failed", ", which is no file. Name every"),
        ("return {'refusals': [{'reason': 'It makes no picture.', 'fix': 'Ask less.'}]}", "failed",
         "Its look refuses what this check asks: It makes no picture. Ask less."),
        ("return {'unknown': 'the shelf is locked'}", "not checked",
         "Its look cannot tell whether the model 'm' is here: the shelf is locked."),
        ("return 7", "failed", "Its look: the engine 'mine' failed: wfpy cannot use what its look"),
        ("return {'folder': home, 'files': [home + '/w'] * 5_001}", "passed",
         "It names 5,001 files, and wfpy keeps 5,000 at most, so wfpy asks it before every run."),
    ],
)  # fmt: skip
def test_its_look_is_tried(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    does: str,
    outcome: str,
    says: str,
) -> None:
    (project / "w").write_text("w")
    monkeypatch.setenv("MY_HOME", str(project))
    look = f"\ndef look(request, job):\n    home = os.environ['MY_HOME']\n    {does}\n"
    _engine(project, "import os\n" + CODE + look, f'answers = ["look"]\n{DATA}')
    found = _checks(capsys, "--real")
    [tried] = [one for one in found["checks"] if one["name"] == "look"]
    assert tried["outcome"] == outcome and says in tried["said"], tried


def test_its_download_is_left_for_the_person_to_try(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The check calls no ``fetch``: it says the command that does, and where
    the model is not here, that it is the way to have it."""
    monkeypatch.setenv("MY_HOME", str(project))
    code = """
import os
def look(request, job):
    return {} if os.path.exists(os.environ["MY_HOME"] + "/w") else {"why": "No weights."}
def fetch(request, job):
    raise AssertionError("the check downloads nothing")
"""
    _engine(project, CODE + code, f'answers = ["look", "fetch"]\n{DATA}')
    pull = "wfpy models pull m"
    said = {one["name"]: one for one in _checks(capsys, "--real")["checks"]}
    assert said["fetch"]["outcome"] == "not checked"
    assert "this check downloads nothing" in said["fetch"]["said"], said["fetch"]
    assert said["fetch"]["said"].endswith(pull), said["fetch"]
    assert said["look"]["outcome"] == "failed" and "No weights." in said["look"]["said"]
    assert pull in said["look"]["said"].splitlines()[-1], said["look"]
    (project / "w").write_text("w")
    said = {one["name"]: one for one in _checks(capsys, "--real")["checks"]}
    assert (said["fetch"]["outcome"], said["look"]["outcome"]) == ("not checked", "passed")


def test_an_engine_without_a_look_is_not_asked_one(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _engine(project, CODE, DATA)
    assert "look" not in {one["name"] for one in _checks(capsys, "--real")["checks"]}


def test_the_guides_look_answers_as_the_guide_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = next(b for b in _blocks(GUIDE, "python") if b.startswith("def look("))
    scope: dict[str, Any] = {}
    exec(code, scope)
    monkeypatch.setenv("THEIR_CACHE", str(tmp_path))
    asks = [{"agent": "a", "options": {"seconds": 8}}, {"agent": "b", "options": {"seconds": 31}}]
    request = {"model": "small", "asks": asks}
    weights = tmp_path / "small" / "weights.safetensors"
    assert scope["look"](request, None) == {"why": f"there is no {weights}"}
    weights.parent.mkdir()
    weights.write_bytes(b"w")
    said = scope["look"](request, None)
    assert (said["folder"], said["files"]) == (str(weights.parent), [str(weights)])
    assert [no["agent"] for no in said["refusals"]] == ["b"]


def test_the_guides_download_does_what_the_guide_says(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    code = next(b for b in _blocks(GUIDE, "python") if b.startswith("def fetch("))
    scope: dict[str, Any] = {}
    exec(code, scope)
    gives: dict[str, Any] = {}
    store: Any = types.ModuleType("their_store")
    store.TermsNotAccepted = type("TermsNotAccepted", (Exception,), {})
    store.folder, store.size = lambda model: tmp_path, lambda model: 6

    def download(model: str, **more: Any) -> Iterator[bytes]:
        gives.update(more, model=model)
        if gives.get("refuses"):
            raise store.TermsNotAccepted
        yield from (b"abc", b"def")

    store.download = download
    monkeypatch.setitem(sys.modules, "their_store", store)
    monkeypatch.setenv("THEIR_TOKEN", "secret")
    figures: list[dict[str, int]] = []

    class Job:
        progress = staticmethod(lambda **said: figures.append(said))
        error = staticmethod(lambda code, message: ValueError(f"{code}: {message}"))

    scope["fetch"]({"model": "small", "token": "THEIR_TOKEN"}, Job())
    assert (tmp_path / "weights.safetensors").read_bytes() == b"abcdef"
    assert [f["bytes_done"] for f in figures] == [3, 6] and gives["token"] == "secret"
    gives["refuses"] = True
    with pytest.raises(ValueError, match="^no-access: Accept the model's terms"):
        scope["fetch"]({"model": "small", "token": None}, Job())
    assert gives["token"] is None


def test_the_guides_search_and_inspect_answer_as_the_guide_says(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    code = next(b for b in _blocks(GUIDE, "python") if b.startswith("def search("))
    scope: dict[str, Any] = {}
    exec(code, scope)
    store: Any = types.ModuleType("their_store")
    store.NoSuchModel = type("NoSuchModel", (Exception,), {})
    has = [types.SimpleNamespace(name=n, pickled=n == "old", version="v2") for n in ("low", "old")]
    store.find = lambda words, kind: [m for m in has if all(w in m.name for w in words)]

    def info(name: str) -> Any:
        for model in has:
            if model.name == name:
                return model
        raise store.NoSuchModel

    store.info = info
    monkeypatch.setitem(sys.modules, "their_store", store)

    class Job:
        error = staticmethod(lambda code, message: ValueError(f"{code}: {message}"))

    found = scope["search"]({"words": ["l"], "task": None, "limit": 1, "token": None}, Job())
    assert found == {"models": [{"model": "low"}]} and not _model_host._search_takes(found)
    runs, refused = (scope["inspect"]({"model": name}, Job()) for name in ("low", "old"))
    assert runs == {"checks": {"verdict": "runs"}, "revision": "v2"}
    assert refused["checks"]["code"] in _table("### Saying no")
    assert not _model_host._inspect_takes(runs) and not _model_host._inspect_takes(refused)
    with pytest.raises(ValueError, match="^(.+): ") as err:
        scope["inspect"]({"model": "none"}, Job())
    assert str(err.value).partition(":")[0] in _table("### Saying no")


def test_the_guide_names_each_key_that_a_search_and_an_inspect_give() -> None:
    """Those that wfpy reads, in the two tables of Finding a model."""
    text = GUIDE.read_text(encoding="utf-8").partition("\n## Finding a model\n")[2]
    keys = [
        set(re.findall(r"^\| `(\w+)`(?:, `(\w+)`)? \|", table, re.M))
        for table in re.findall(r"(?:^\|.*\n)+", text, re.M)[:2]
    ]
    rows, one = ({name for pair in found for name in pair if name} for found in keys)
    assert rows == {"model", "verdict", "reason", "kinds"}
    assert one == {"checks", "forms", "kind", "revision", "variant", "weights", "machine", "card"}


def _lists_a_file(project: Path, server: Server, cache: Path) -> Path:
    """The engine ``mine`` with a model of one listed file, which ``server``
    has. Its memory and its load are of that file. The place of the file."""
    file = server.put("/w.bin", b"abc")
    data = DATA + (
        '[models.small]\nfiles = ["w.bin"]\n[files."w.bin"]\n'
        f'url = "{file["url"]}"\nbytes = 3\nsha256 = "{file["sha256"]}"\n'
    )
    code = CODE.replace("return {}", "return open(request['folder'] + '/w.bin').read()") + (
        "\ndef weights_mb(request, job):\n"
        "    return len(open(request['folder'] + '/w.bin').read())\n"
    )
    _engine(project, code, data, 'model = "small"\n')
    return cache / "files" / str(file["sha256"])


@pytest.mark.parametrize("asked", ["its table", "its table, from elsewhere", "no table"])
def test_a_listed_model_is_downloaded_by_what_the_check_says(
    project: Path,
    server: Server,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    asked: str,
) -> None:
    """The check downloads nothing, whatever the person's settings allow. Then
    nothing is done here but what its text says, and it passes."""
    cache = project.parent / "cache"
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(cache))
    _lists_a_file(project, server, cache)
    allowed = connectors.user_file()
    allowed.parent.mkdir(parents=True)
    allowed.write_text("[models.m]\ndownload = true\n", encoding="utf-8")
    check = ["engines", "check", "mine", "--real"]
    if asked == "its table, from elsewhere":
        monkeypatch.chdir(project.parent)
        check += ["--workspace", str(project)]
    elif asked == "no table":
        _tables(project, "")
        check[2] = "engines/mine"
    status, said = _wfpy(capsys, *check)
    name = "small" if asked == "no table" else "m"
    assert status == 1 and not server.asked, said
    missing = f"the folder {cache} is not there: 1 of its 1 files is missing"
    assert f"The model '{name}' is not on this computer: {missing}" in said
    assert "Missing model files: the engine says so, and loads nothing." in said
    assert "HF_HUB_OFFLINE" not in said, "a variable of the check's own"
    wanted = re.search(r"write this in (\S+):\n(.+?)\n +Then run this", said, re.S)
    assert bool(wanted) is (asked == "no table"), said
    if wanted:
        with open(wanted.group(1), "a", encoding="utf-8") as tables:
            tables.write(wanted.group(2) + "\n")
    command = re.search(r"check again: wfpy (.+)$", said, re.M)
    assert command, said
    status, pulled = _wfpy(capsys, *shlex.split(command.group(1)))
    assert status == 0 and len(server.asked) == 1, pulled
    status, said = _wfpy(capsys, *check)
    assert status == 0 and " 0 failed," in said, said
    assert len(server.asked) == 1


@pytest.mark.parametrize("content", [b"abc", b"abd"], ids=["the file", "another file"])
def test_a_file_placed_by_hand_is_read_for_its_hash_before_the_load(
    project: Path,
    server: Server,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    content: bytes,
) -> None:
    cache = project.parent / "cache"
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(cache))
    file = _lists_a_file(project, server, cache)
    file.parent.mkdir(parents=True)
    file.write_bytes(content)
    status, said = _wfpy(capsys, "engines", "check", "mine", "--real")
    assert said.count("m: checking 1 KB of files placed by hand") == 1, said
    assert not server.asked and file.read_bytes() == content
    if content == b"abc":
        # Its weights_mb, asked before the load, has the folder too.
        assert status == 0 and " 0 failed," in said, said
        assert "it says the memory the model takes: 3 MB." in said
        return
    assert status == 1 and "Making" not in said, said
    assert "1 of its 1 files is not the right one (w.bin)" in said
    assert f"The file {file} is not w.bin" in said and "wfpy models pull m\n" in said


def test_a_file_that_cannot_be_read_for_its_hash_is_said(
    project: Path,
    server: Server,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cache = project.parent / "cache"
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(cache))
    file = _lists_a_file(project, server, cache)
    file.parent.mkdir(parents=True)
    file.write_bytes(b"abc")
    from wfpy import _generation_runtime

    def ended(*args: Any, **kwargs: Any) -> Any:
        raise _model_host_client.ModelHostError("failed", "the disk gave no more of 'w.bin'")

    monkeypatch.setattr(_generation_runtime, "check_placed", ended)
    status, said = _wfpy(capsys, "engines", "check", "mine", "--real")
    words = "The files of the model 'm' could not be checked. The disk gave no more of 'w.bin'"
    assert status == 1 and words in said and "Making" not in said, said


def test_a_file_behind_a_login_is_downloaded_as_the_guide_says(
    project: Path,
    server: Server,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The guide's lines, each where it says, the person's `token_env` and
    `engine` in their own file, and the lines that wfpy asks for where the
    engine belongs to the project alone."""
    guide = " ".join(GUIDE.read_text(encoding="utf-8").split())
    lines = ['token_origin = "https://huggingface.co"', "token_env = {}", 'token_env = "HF_TOKEN"']
    assert all(f"`{line}`" in guide for line in lines)
    origin, takes, named = lines
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(project.parent / "cache"))
    monkeypatch.setenv("HF_TOKEN", "hf_not_a_real_one")
    _lists_a_file(project, server, project.parent / "cache")
    data = project / "engines" / "mine" / "engine.toml"
    first = origin.replace("https://huggingface.co", server.url())
    text = f"{first}\n{data.read_text(encoding='utf-8')}[table]\n{takes}\n"
    data.write_text(text, encoding="utf-8")
    theirs = connectors.user_file()
    theirs.parent.mkdir(parents=True)
    theirs.write_text(f'[models.m]\n{named}\nengine = "mine"\n', encoding="utf-8")
    status, said = _wfpy(capsys, "models", "pull", "m")
    assert status == 1 and not server.asked, said
    asks = re.search(r"If you trust this, add these two lines to .+:\n((?:    .+\n){2})", said)
    assert asks, said
    with open(theirs, "a", encoding="utf-8") as tables:
        tables.write(asks.group(1))
    status, said = _wfpy(capsys, "models", "pull", "m")
    assert status == 0 and server.tokens() == ["Bearer hf_not_a_real_one"], said


def test_a_person_who_uses_no_network_is_told_which_variable_says_so(
    project: Path,
    server: Server,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(project.parent / "cache"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _lists_a_file(project, server, project.parent / "cache")
    status, said = _wfpy(capsys, "engines", "check", "mine", "--real")
    assert status == 1 and "HF_HUB_OFFLINE=1 says to use no network" in said, said
    assert "wfpy models pull" not in said


@pytest.mark.parametrize(
    ("held", "check", "outcome", "says"),
    [
        # What the card holds after the load, and after the release.
        ((1100, 20), "memory", "passed", "wfpy counts 1,000 MB for the model"),
        ((1100, 20), "release", "passed", "The release gave back 1,080 MB of the card."),
        ((4000, 20), "memory", "failed", "the card holds 4,000 MB for the model, and wfpy counts"),
        ((1100, 1090), "release", "failed", "Released, it still holds 1,090 of 1,100 MB"),
        ((None, None), "memory", "not checked", "Not compared: nvidia-smi names no process of"),
    ],
)
def test_what_wfpy_counts_is_held_to_what_the_card_says(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    held: tuple[int | None, int | None],
    check: str,
    outcome: str,
    says: str,
) -> None:
    _engine(project, CODE + "\ndef weights_mb(request, job):\n    return 1000\n")
    readings = iter(held)
    monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: next(readings))
    found = _checks(capsys, "--real")
    one = next(one for one in found["checks"] if one["name"] == check)
    assert one["outcome"] == outcome and says in one["said"], found


def test_the_memory_said_is_the_most_of_all_the_generations(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The first file is not the largest work: here it is two outputs."""
    whole = _engine_trial.Trial._asked

    def asked(self: Any, request: dict[str, Any], *more: Any, **how: Any) -> dict[str, Any]:
        reply = whole(self, request, *more, **how)
        if request["op"] == "generate" and "outputs" in reply:
            reply["peakMb"] = 100 * len(reply["outputs"])
        return reply

    monkeypatch.setattr(_engine_trial.Trial, "_asked", asked)
    monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: 60)
    _engine(project)
    found = _checks(capsys, "--real")
    memory = next(one["said"] for one in found["checks"] if one["name"] == "memory")
    assert "and up to 200 MB while it works" in memory


def test_nvidia_smis_answer_is_read(monkeypatch: pytest.MonkeyPatch) -> None:
    class Done:
        stdout = "812, 4742\n9, [N/A]\n812, 100\n77, 5\n"

    monkeypatch.setattr(_engine_process._child_group, "run", lambda *a, **k: Done())
    assert [_engine_process.on_the_card(pid) for pid in (812, 77, 9, None)] == [4842, 5, None, None]

    def none(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(_engine_process._child_group, "run", none)
    assert _engine_process.on_the_card(812) is None


@pytest.mark.parametrize(
    ("by", "status", "says"),
    [
        (signal.SIGINT, 130, "interrupted: the check was stopped"),
        (signal.SIGTERM, 143, "The check was ended by a SIGTERM."),
    ],
)
def test_a_stopped_check_ends_its_host(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    by: signal.Signals,
    status: int,
    says: str,
) -> None:
    """A Ctrl-C, or the end of a CI's time: said, the model host is closed (the
    fixture holds that none is left), and the check's folder is gone."""
    _engine(project)

    def ends(*writes: Callable[[], object]) -> None:
        for write in writes:
            write()
        raise SystemExit(130)

    monkeypatch.setattr(tempfile, "tempdir", str(project))
    monkeypatch.setattr(_engine_trial.Trial, "_steps", lambda self, first: signal.raise_signal(by))
    monkeypatch.setattr(cli, "_models_interrupted", ends)
    was = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        ended, said = _wfpy(capsys, "engines", "check", "mine", "--real")
    finally:
        signal.signal(signal.SIGINT, was)
    assert ended == status and says in said, said
    assert not list(project.glob("wfpy-*"))


def test_the_functions_a_check_knows_are_the_contracts() -> None:
    assert set(_engine_check.CALLS) >= set(_engines.ANSWERS)
    table = (ROOT / "docs/proposals/engines.md").read_text(encoding="utf-8")
    for call in _engine_check.CALLS.values():
        assert f"`{call}`" in table, call


# ── The guide ─────────────────────────────────────────────────────────────


def _table(heading: str) -> set[str]:
    """The names in the first column of the first table below a heading of
    the guide, without what they are given."""
    below = GUIDE.read_text(encoding="utf-8").partition(f"\n{heading}\n")[2]
    rows = re.search(r"\n\|[- |]+\|\n((?:\|.*\n)+)", below)
    assert rows, heading
    firsts = [row.split("|")[1] for row in rows.group(1).splitlines()]
    return {name for first in firsts for name in re.findall(r"`(?:job\.)?([\w.-]+)", first)}


#: The heading of the table of what all but `generate` are given.
GIVEN = "`load`, `weights_mb`, `look`, `fetch` and `discard` are given:"


def test_the_guide_names_what_this_wfpy_calls_and_gives() -> None:
    """Each function wfpy calls, each member of the job, each key it gives,
    each key of the data file, and each code: none left out, none promised."""
    host = (ROOT / "src/wfpy/_model_host.py").read_text(encoding="utf-8")
    assert _table("## `engine.py`") == set(re.findall(r'_call\("(\w+)"', host))
    members = {name for name in vars(_model_host._EngineJob) if name[0] != "_"}
    # What wfpy itself reads of the job, and no engine has a use for.
    assert _table("### `job`") == members - {"steps_asked"}
    assert _table("### Saying no") <= set(_model_host.ERROR_CODES)
    options = set(_engines.words())
    below = "`[options]` takes these names and no others. wfpy knows what each means, so an"
    assert _table(f"{below}\nagent writes the same word for every engine:") == options
    given = re.findall(r"^`generate` is given:\n\n((?:\|.*\n)+)", GUIDE.read_text("utf-8"), re.M)
    keys = set(re.findall(r"`(\w+)`", "".join(r.split("|")[1] for r in given[0].splitlines())))
    assert keys == {"prompt", "negative_prompt", "inputs", "options", "outputs", "loras", "agent",
                    "fire", "attempt"}  # fmt: skip


def test_the_guide_names_what_an_error_and_a_download_may_say() -> None:
    """Each argument of `job.error` and of `job.progress`, and each key of a
    look's answer: in the guide and in the contract, none promised."""
    import inspect

    guide = GUIDE.read_text(encoding="utf-8")
    contract = (ROOT / "docs/proposals/engines.md").read_text(encoding="utf-8")
    job = _model_host._EngineJob
    error, progress = (
        set(inspect.signature(member).parameters) - {"self"} for member in (job.error, job.progress)
    )
    beside = guide.partition("| Beside the message |")[2].partition("\n\n")[0]
    apart = set(re.findall(r"^\| `(\w+)` \|", beside, re.M))
    assert {"code", "message", "cause"} | apart == error
    assert error >= set(_model_host._PARTS)
    says = contract.partition("**The parts of")[2][:400]
    assert [name for name in _model_host._PARTS if f"`{name}`" not in says] == []
    (row,) = re.findall(r"^\| `job\.progress\(([^).]+)\)`", guide, re.M)
    more = guide.partition("| `job.progress(...)` |")[2].partition("\n\n")[0]
    row += "".join(line.split("|")[1] for line in more.splitlines()[2:])
    said = re.findall(r"(\w+)=", row)
    assert sorted(said) == sorted(progress)
    whole = contract.partition("| `job.progress(")[2].partition("\n")[0]
    assert sorted(re.findall(r"(\w+)=", whole)) == sorted(progress)
    for name in (*_model_host._NAMED, "loading"):
        assert re.search(rf"`(request\[\")?{name}(\"\])?`", guide), name
        assert f"`{name}`" in contract, name


def test_an_engine_is_given_what_the_guide_says(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The keys of both requests, on a thread that is not the main one, with
    descriptor 0 at its end. A check tells a hub's library to fetch nothing."""
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    code = """
import json, os, sys, threading
SEEN = {}

def load(request, job):
    SEEN["load"], SEEN["asks"] = sorted(request), request["asks"]
    return {}

def generate(model, request, job):
    SEEN["generate"] = sorted(request)
    SEEN["output"] = sorted(request["outputs"][0])
    SEEN["main"] = threading.current_thread() is threading.main_thread()
    SEEN["stdin"] = os.read(0, 10).decode()
    SEEN["offline"] = os.environ.get("HF_HUB_OFFLINE")
    SEEN["path"] = os.path.dirname(__file__) in sys.path
    SEEN["host"] = sorted(job.host)
    SEEN["default"] = [request["options"], job.option("seconds"), job.option("size")]
    print("a word of the engine")
    raise job.error("bad-input", json.dumps(SEEN))
"""
    data = DATA.replace("default = 4 }", "default = 4 }\nseconds = { default = 3 }")
    _engine(project, code, data)
    found = _checks(capsys, "--real")
    said = next(one["said"] for one in found["checks"] if one["name"] == "make")
    seen = json.loads(said.partition(": ")[2])
    text = GUIDE.read_text(encoding="utf-8")
    assert set(seen["load"]) == _table(GIVEN)
    assert seen["asks"] == [{"agent": "check", "inputs": ["text"], "options": {"steps": 4}}]
    assert {"prompt", "outputs", "inputs", "agent", "fire", "attempt"} < set(seen["generate"])
    assert seen["output"] == ["ext", "path", "port", "seed"]
    assert (seen["main"], seen["stdin"], seen["path"]) == (False, "", False)
    assert seen["offline"] == "1"
    assert all(f"`{key}`" in text for key in seen["host"])
    assert seen["default"] == [{"steps": 4}, 3, None]


@pytest.mark.parametrize("ends", ["by itself", "with a failure", "by a stop"])
def test_the_guides_way_to_run_a_program(tmp_path: Path, ends: str) -> None:
    """A program an engine starts: run to its end whatever it prints, its
    failure said, and ended by a stop that comes while it runs."""
    helper = next(b for b in _blocks(GUIDE, "python") if b.startswith("def run_program("))
    scope: dict[str, Any] = {}
    exec(helper, scope)
    begun = tmp_path / "pid"
    does = {
        "by itself": "print('x' * 200000)",
        "with a failure": "sys.exit('no such codec')",
        "by a stop": "time.sleep(600)",
    }[ends]
    program = (
        f"import os, sys, time; open({str(begun)!r} + '.part', 'w').write(str(os.getpid())); "
        f"os.rename({str(begun)!r} + '.part', {str(begun)!r}); {does}"
    )

    class Job:
        Cancelled = _model_host.Cancelled

        def cancelled(self, wait: float = 0) -> bool:
            time.sleep(wait)
            return ends == "by a stop" and begun.exists()

        def error(self, code: str, message: str) -> Exception:
            return _model_host.HostError(code, message)

    command = [sys.executable, "-c", program]
    if ends == "by itself":
        scope["run_program"](Job(), command)
    elif ends == "with a failure":
        with pytest.raises(_model_host.HostError, match="failed: no such codec"):
            scope["run_program"](Job(), command)
    else:
        with pytest.raises(_model_host.Cancelled):
            scope["run_program"](Job(), command)
    with pytest.raises(ProcessLookupError):
        os.kill(int(begun.read_text()), 0)


def test_the_guides_other_files_are_right(project: Path) -> None:
    tables = next(b for b in _blocks(GUIDE, "toml") if "[models.beeps]" in b)
    data = next(b for b in _blocks(GUIDE, "toml") if "A tone, its pitch" in b)
    code = next(b for b in _blocks(GUIDE, "python") if b.startswith('"""Tones'))
    _engine(project, code, data)
    (project / "engines" / "mine").rename(project / "engines" / "tones")
    _tables(project, tables)
    table = connectors.load_models(".")["beeps"]
    assert table.runs_on is not None, table.engine_fault
    scope: dict[str, Any] = {}
    exec(next(b for b in _blocks(GUIDE, "python") if "class Beeper" in b), scope)
    assert scope["Beeper"] is not None
