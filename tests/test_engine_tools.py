"""``wfpy engines list``, ``new`` and ``check`` (docs/engines.md): what a person
who writes an engine is told.

The engines here are a few lines each, of the standard library alone: no
model's library is imported, and nothing is downloaded."""

from __future__ import annotations

import json
import os
import random
import re
import shlex
import sys
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

from wfpy import (
    _engine_check,
    _engine_outputs,
    _engine_tools,
    _engine_trial,
    _engines,
    _model_host,
    cli,
    connectors,
)
from wfpy._engine_faults import faults
from wfpy._generation_runtime import agent_transports
from wfpy._model_host_client import REGISTRY

ROOT = Path(__file__).resolve().parents[1]
KINDS = ("image", "video", "audio")


@pytest.fixture(autouse=True)
def project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """An empty project to work in, none of this machine's settings, and no
    model host left behind."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for name in ("WFPY_MODEL_CACHE", "WFPY_MODEL_PYTHON"):
        monkeypatch.delenv(name, raising=False)
    folder = tmp_path / "project"
    (folder / ".wfpy").mkdir(parents=True)
    monkeypatch.chdir(folder)
    # The card of this machine is no part of a test.
    monkeypatch.setattr(_engine_trial, "on_the_card", lambda pid: None)
    yield folder
    assert not REGISTRY.hosts()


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


# ── Every mistake, with its line ──────────────────────────────────────────

WRONG = """contract = 1
version = ""
colour = "red"
python = "3.11"
answers = ["look", "sing"]
look_reads = ["steps", "voice", "nope"]

[makes.audio]
extensions = [
  ".wav",
  ".aac",
]
inputs = ["text"]
needs = ["video"]

[makes.smell]
extensions = [".x"]
inputs = ["text"]

[options]
steps = { max = "many", default = 4, low = 2 }
tempo = {}

[options.guidance]
min = 5
max = 3

[extra]
voice = { type = "strin", default = 3 }

[table]
model = {}

[[packages]]
module = "torch"
pip = "torch"

[[packages]]
module = "a b"

[models.one]
files = ["a.bin", "gone.bin"]
[files."a.bin"]
url = "ftp://x/y"
bytes = 0
sha256 = "12"
[files."left.bin"]
url = "https://example.org/x"
bytes = 1
sha256 = "0000000000000000000000000000000000000000000000000000000000000000"
"""
#: The line of each mistake of WRONG, and what is said of it.
SAID = [
    (2, "version must be a text"),
    (3, "It has no key 'colour'"),
    (4, 'python must be the oldest one it runs on, as ">=3.11"'),
    (5, "answers has 'sing'. It takes look,"),
    (6, "look_reads has 'nope'"),
    (9, "[makes.audio]: extensions has '.aac'. It takes .wav,"),
    (14, "needs has 'video', which its inputs do not have"),
    (16, "[makes.smell]: an engine makes image, video, audio."),
    (21, "[options] steps: max must be a number, not 'many'."),
    (21, "[options] steps has no key 'low'"),
    (22, "[options] tempo: wfpy has no option of that name."),
    (25, "[options] guidance: min is 5 and max is 3."),
    (29, "[extra] voice: type must be one of int,"),
    (32, "[table] model: wfpy reads that key itself."),
    (38, "say how to install it"),
    (39, "module is the name a program imports, not 'a b'"),
    (42, "lists 'gone.bin', which no [files.\"gone.bin\"] describes"),
    (44, "its url must begin with https://"),
    (45, "bytes must be a whole number above 0"),
    (46, "sha256 must be 64 hexadecimal digits"),
    (47, "no model lists it"),
]


def test_every_mistake_of_a_data_file_is_said_with_its_line() -> None:
    found = faults(WRONG.encode(), "x")
    for line, says in SAID:
        assert any(f.line == line and says in f.text for f in found), (line, says)
    assert len(found) == len(SAID), [str(f) for f in found]


def test_a_mistake_is_the_readers_own_and_none_is_lost() -> None:
    """Over files broken at random: what the reader refuses first is among
    the mistakes, and a file it reads has none."""
    whole = (ROOT / "src/wfpy/engines/diffusers/engine.toml").read_text(encoding="utf-8")
    whole += '[[packages]]\nmodule = "torch"\npip = "torch"\n'
    rows, dice, refused = whole.splitlines(), random.Random(7), 0
    words = re.findall(r'"[^"]+"|\w+', whole)
    for _ in range(300):
        text = list(rows)
        for _ in range(dice.randrange(1, 4)):
            at = dice.randrange(len(text))
            old = re.findall(r'"[^"]+"|\w+', text[at])
            text[at] = text[at].replace(dice.choice(old), dice.choice(words)) if old else "x = 1"
        broken = "\n".join(text).encode()
        try:
            _engines._data(broken, "x")
            first = None
        except (_engines._Fault, _engines.EngineRefused) as exc:
            first = str(exc)
        found = [fault.text for fault in faults(broken, "x")]
        assert (first is None) == (not found), broken.decode()
        refused += first is not None
        if first is not None and "newer wfpy" not in first:
            assert first in found, broken.decode()
    assert 100 < refused < 300


@pytest.mark.parametrize(
    ("text", "says"),
    [
        ("contract = 1\nversion = \n", "engine.toml, line 2: It is not written as TOML is"),
        ("contract = 9\nversion = '1'\n", "engine.toml, line 1: The engine 'x' was written for a"),
        ("", "engine.toml: It must say which contract it is written for: contract = 1."),
        ("contract = 1\nversion = '1'\nmakes = 3\n", "engine.toml, line 3: [makes] must be a"),
    ],
)
def test_a_file_that_is_wrong_as_a_whole(text: str, says: str) -> None:
    assert says in "\n".join(map(str, faults(text.encode(), "x")))


def test_a_mistake_no_part_shows_is_said_without_a_line(monkeypatch: pytest.MonkeyPatch) -> None:
    """A key a later reader knows and `_parts` does not: never a file said
    to be right."""
    from wfpy import _engine_faults

    monkeypatch.setattr(_engine_faults, "_parts", lambda found, ask: iter(()))
    [fault] = faults(DATA.replace("max = 50", "max = 0").encode(), "x")
    assert fault.line is None and "[options] steps" in fault.text


def _uncommented(text: str) -> str:
    """A template with its examples in force."""
    keys = r'^# (?=\[|\w+ = |"[^"]+" = )'
    return re.sub(keys, "", text, flags=re.M)


@pytest.mark.parametrize("kind", KINDS)
def test_the_examples_in_a_new_engines_file_are_right_too(kind: str) -> None:
    text = (_engine_tools.TEMPLATES / f"{kind}.toml").read_text(encoding="utf-8")
    assert not faults(text.encode(), "x")
    with_examples = _uncommented(text)
    assert not faults(with_examples.encode(), "x")
    data = _engines._data(with_examples.encode(), "x")
    assert data["extra"] and data["table"] and data["packages"] and data["models"]


# ── wfpy engines new ──────────────────────────────────────────────────────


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
        ("fake", "'fake' is the name of an engine wfpy has."),
        ("diffusers", "'diffusers' is the name of an engine wfpy has."),
        ("there", "There is already a folder engines/there. Give another name."),
        ("mine", "There is already an engine 'mine', of the folder other. Give another name."),
    ],
)
def test_a_new_engine_that_cannot_be_made(
    project: Path, capsys: pytest.CaptureFixture[str], name: str, says: str
) -> None:
    (project / "engines" / "there").mkdir(parents=True)
    _tables(project, '[engines.mine]\npath = "other"\n')
    status, said = _wfpy(capsys, "engines", "new", name)
    assert (status, said.startswith(f"Error: {says}")) == (1, True), said
    assert [p.name for p in (project / "engines").iterdir()] == ["there"]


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
    monkeypatch.setattr(_engines, "_shipped", lambda: packages)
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
        "  It is used in place of the 'mine' engine of wfpy-mine 2.0.",
        "  It is used in place of the 'diffusers' engine of wfpy.",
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
    assert engines["mine"]["replaces"] == "wfpy-mine 2.0"
    assert engines["horn"]["refused"]["reason"].endswith("has a mistake in its engine.toml.")
    assert engines["mine"]["options"]["steps"]["max"] == 100


def test_an_engine_is_told_as_the_feature_tells_it(capsys: pytest.CaptureFixture[str]) -> None:
    """``list --json`` gives a project's engines in the form the feature
    ``agentTransports`` gives wfpy's own, so that an editor reads one form."""
    listed = json.loads(_wfpy(capsys, "engines", "list", "--json")[1])["engines"]
    for name, told in agent_transports()["engines"].items():
        assert {key: listed[name][key] for key in told} == json.loads(json.dumps(told))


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
    found = json.loads(said)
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
         "wfpy gives other values than the function takes. Write def generate(model, request, "),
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
    assert "mend what failed above first" in _said(_checks(capsys, "--real"), "not checked")
    assert not list((project / "engines").rglob("__pycache__"))


def test_a_check_of_a_right_engine_says_what_it_did_not_do(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    _engine(project, "print('noise')\n" + CODE)
    before = sorted(project.rglob("*"))
    for named in ("mine", "engines/mine", str(project / "engines" / "mine")):
        status, said = _wfpy(capsys, "engines", "check", named)
        assert status == 0 and said.startswith("The engine 'mine': "), said
        assert "3 passed, 0 failed, 1 not checked." in said
        assert "Its model: nothing was loaded. Add --real" in said
    assert sorted(project.rglob("*")) == before


def test_an_installed_engine_with_no_table_is_checked_by_its_name(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its model too: an engine that lists no model has one, of its name."""
    _engine(project)
    shipped = _engines._Shipped("wfpy-far", "2.0", str(project / "engines" / "mine"))
    monkeypatch.setattr(_engines, "_shipped", lambda: {"far": [shipped]})
    _tables(project, "")
    status, said = _wfpy(capsys, "engines", "check", "far", "--real")
    assert status == 0 and "The model 'far' loads in" in said, said


@pytest.mark.parametrize(
    ("argv", "says"),
    [
        (["nobody"], "There is no engine or folder 'nobody'. The engines here are mine"),
        (["diffusers"], "'diffusers' is still a part of wfpy"),
        (["mine", "--real", "--model", "other"], "The model 'other' runs on the engine 'fake'"),
        (["mine", "--host", "none"], "There is no table [hosts.none] in"),
        (["mine", "--input", "clip.mp4"], "--input clip.mp4: write it as ROLE=FILE, with ROLE"),
        (["mine", "--input", "video=no.mp4"], "--input video=no.mp4: there is no file no.mp4."),
        (["mine", "--real"], "Say which model to load: --model with one of m, n."),
    ],
)
def test_a_check_that_cannot_begin(
    project: Path, capsys: pytest.CaptureFixture[str], argv: list[str], says: str
) -> None:
    tables = '[models.n]\nengine = "mine"\n[models.other]\nengine = "fake"\n'
    _engine(project, tables=tables)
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
    wfpy's own: nothing failed. A stop reaches each but the contract's, which
    calls job.step before its work and not during it."""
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
    stops = 0 if what == "the document's" else kinds
    assert len(re.findall(r"^passed +A stop ends it in ", said, re.M)) == stops, said
    assert ("A stop is seen at the next job.step" in said) is (stops == 0), said
    assert len(re.findall(r"^passed +One seed twice makes the same ", said, re.M)) == kinds
    assert said.count("two outputs") + said.count("Two outputs of one firing") == kinds
    assert 'Good to know: An agent\'s options["seed"] is a base.' in said


@pytest.mark.parametrize(
    ("code", "check", "says"),
    [
        (CODE.replace("return {}", "raise KeyError('x')"), "load",
         "The model does not load. The engine 'mine' failed: KeyError: 'x'\nIn engine.py, line 3"),
        (CODE.replace(WRITES, "        open(output['path'], 'w').write('no')\n"), "make",
         "The file does not begin as a .wav file does."),
        (CODE.replace(WRITES, BY_HAND.replace(LOUD, "bytes(800)")), "make", "is only silence"),
        (CODE.replace(WRITES, BY_HAND + "        job.wrote(output, seconds=9, sampleRate=8000)\n"),
         "facts", "It says 9 seconds, and the file has 0.0"),
        (CODE.replace(LOOP, "        for step in ():\n"), "steps", "It called job.step 0 times."),
        (CODE.replace("len(outputs) * steps)", "9 * steps)"), "steps",
         "Its last job.step said 4 of 36."),
        (CODE.replace("len(outputs) * steps)", "steps)"), "steps",
         "With two outputs, its last job.step said 8 of 4."),
        (CODE.replace('output["seed"]', "0"), "two-seeds", "Two seeds made the same sound."),
        (CODE.replace("in enumerate(outputs)", "in enumerate(outputs[:1])"), "two-outputs",
         "Two outputs in one firing: The engine 'mine' wrote no file for output 'Out2'"),
        (CODE.replace(LOOP, "        open(output['path'] + '.tmp', 'w').close()\n" + LOOP), "stop",
         "Write to output[\"path\"] alone"),
        (CODE.replace(LOOP, LOOP + "            request['prompt'].split()[0]\n"), "refusal",
         "An empty text ended its process, and the model had to load again."),
        (CODE + "\ndef release(model, job):\n    raise OSError('x')\n", "release",
         "the library has to be read again.\nIn engine.py, line "),
        (CODE + "\ndef weights_mb(request, job):\n    return 1 / 0\n", "weights",
         "weights_mb gives no number."),
        (CODE + "\nCALLS = []\ndef weights_mb(request, job):\n    CALLS.append(1)\n    return 1\n"
         + "\ndef release(model, job):\n    global load\n    def load(request, job):\n"
         "        raise job.error('no-memory', 'it is still held')\n", "release",
         "After a release it does not load again. It is still held"),
    ],
)  # fmt: skip
def test_a_fault_a_run_would_meet_is_found(
    project: Path, capsys: pytest.CaptureFixture[str], code: str, check: str, says: str
) -> None:
    assert code != CODE
    _engine(project, code, tables=SHORT)
    found = _checks(capsys, "--real")
    failed = [one for one in found["checks"] if one["outcome"] == "failed"]
    assert [one["name"] for one in failed][:1] == [check], found
    assert says in failed[0]["said"], found


def test_an_engine_that_ignores_a_stop(project: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """Its process is ended by wfpy within the grace, and the check says so."""
    code = CODE.replace(
        "            job.step(number * steps + step + 1, len(outputs) * steps)\n",
        "            import time\n"
        "            try:\n"
        "                job.step(number * steps + step + 1, len(outputs) * steps)\n"
        "            except job.Cancelled:\n"
        "                time.sleep(60)\n",
    )
    _engine(project, code, tables=SHORT)
    said = _said(_checks(capsys, "--real"), "failed")
    assert "wfpy ended its process, and the model had to load again. Call job.step more" in said


def test_a_generation_with_no_end_is_ended(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    _engine(project, CODE.replace(LOOP, "        import time; time.sleep(60)\n" + LOOP))
    monkeypatch.setattr(_engine_trial.Trial, "_limit", lambda self: 1.0)
    found = _checks(capsys, "--real")
    assert "The generation was not over after 1 s, and was ended." in _said(found, "failed")


def test_files_are_given_to_an_engine_that_takes_them(
    project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A picture the check makes; a video it asks for; a broken one, which an
    engine refuses in words or does not."""
    code = CODE.replace(
        "    outputs, steps",
        "    for role, path in request['inputs'].items():\n"
        "        if open(path, 'rb').read(4) not in (b'\\x89PNG', b'clip'):\n"
        "            raise job.error('bad-input', f'The {role} cannot be read.')\n"
        "    outputs, steps",
    )
    data = DATA.replace('inputs = ["text"]', 'inputs = ["video", "reference"]\nneeds = ["video"]')
    _engine(project, code, data)
    said = _said(_checks(capsys, "--real"), "not checked")
    assert "A sound: it is made from a video. Give one: --input video=FILE" in said
    (project / "clip.mp4").write_bytes(b"clip")
    found = _checks(capsys, "--real", "--input", "video=clip.mp4")
    assert found["ok"], found
    said = _said(found, "passed")
    assert "A firing with a picture works" in said
    for thing in ("video", "reference"):
        assert f'it says no, and keeps the model. "The {thing} cannot be read."' in said
    _engine(project, CODE, data)
    said = _said(_checks(capsys, "--real", "--input", "video=clip.mp4"), "not checked")
    assert "A broken file for a video: it made a sound all the same, so it may not read" in said


LOOK = """
import os
def look(request, job):
    if not os.path.exists(os.path.join(os.environ.get("MY_CACHE", ""), "weights")):
        return {"why": "The weights are not here."}
    return {}
"""


@pytest.mark.parametrize(
    ("code", "more", "outcome", "says"),
    [
        (LOOK, 'cache_env = ["MY_CACHE"]\n', "passed",
         'loads nothing. "The weights are not here."'),
        ("def look(request, job):\n    return {}\n", 'cache_env = ["MY_CACHE"]\n', "failed",
         "it loaded all the same, so it reads files that engine.toml does not name."),
        (LOOK, "", "not checked", 'cache_env = ["HF_HOME"]'),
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


def test_a_listed_model_is_looked_for_before_it_is_loaded(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    import hashlib

    sha = hashlib.sha256(b"abc").hexdigest()
    data = DATA + (
        '[models.small]\nfiles = ["w.bin"]\n[files."w.bin"]\n'
        f'url = "https://example.org/w.bin"\nbytes = 3\nsha256 = "{sha}"\n'
    )
    code = CODE.replace("return {}", "return open(request['folder'] + '/w.bin').read()")
    _engine(project, code, data)
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(project / "cache"))
    found = _checks(capsys, "--real")
    assert "The model 'm' is not on this computer: 1 of its 1 files" in _said(found, "failed")
    (project / "cache" / "files").mkdir(parents=True)
    (project / "cache" / "files" / sha).write_bytes(b"abc")
    found = _checks(capsys, "--real")
    assert found["ok"], found
    assert "A model that is not on the computer: it says so, and loads nothing." in _said(
        found, "passed"
    )


@pytest.mark.parametrize(
    ("held", "check", "outcome", "says"),
    [
        # What the card holds after the load, and after the release.
        ((1100, 20), "memory", "passed", "wfpy counts 1,000 MB for the model"),
        ((1100, 20), "release", "passed", "The release gave back 1,080 MB of the card."),
        ((4000, 20), "memory", "failed", "the card holds 4,000 MB for the model, and wfpy counts"),
        ((1100, 1090), "release", "failed", "Released, it still holds 1,090 of 1,100 MB"),
    ],
)
def test_what_wfpy_counts_is_held_to_what_the_card_says(
    project: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    held: tuple[int, int],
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

    monkeypatch.setattr(_engine_outputs.subprocess, "run", lambda *a, **k: Done())
    assert [_engine_outputs.on_the_card(pid) for pid in (812, 77, 9, None)] == [4842, 5, None, None]

    def none(*args: Any, **kwargs: Any) -> None:
        raise FileNotFoundError("nvidia-smi")

    monkeypatch.setattr(_engine_outputs.subprocess, "run", none)
    assert _engine_outputs.on_the_card(812) is None


def test_a_stopped_check_ends_its_host(
    project: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    """An interrupt in a check: said, and the model host is closed (the
    fixture holds that none is left)."""
    _engine(project)

    def interrupted(self: Any, first: Any) -> Any:
        raise KeyboardInterrupt

    def ends(*, again_at_once: bool) -> None:
        raise SystemExit(130)

    monkeypatch.setattr(_engine_trial.Trial, "_steps", interrupted)
    monkeypatch.setattr(cli, "_end_as_python_does", ends)
    status, said = _wfpy(capsys, "engines", "check", "mine", "--real")
    assert status == 130 and "interrupted: the check was stopped" in said


def test_the_functions_a_check_knows_are_the_contracts() -> None:
    assert set(_engine_check.CALLS) >= set(_engines.ANSWERS)
    table = (ROOT / "docs/proposals/engines.md").read_text(encoding="utf-8")
    for call in _engine_check.CALLS.values():
        assert f"`{call}`" in table, call


# ── The guide ─────────────────────────────────────────────────────────────

GUIDE = ROOT / "docs" / "engines.md"


def _table(heading: str) -> set[str]:
    """The names in the first column of the first table below a heading of
    the guide, without what they are given."""
    below = GUIDE.read_text(encoding="utf-8").partition(f"\n{heading}\n")[2]
    rows = re.search(r"\n\|[- |]+\|\n((?:\|.*\n)+)", below)
    assert rows, heading
    firsts = [row.split("|")[1] for row in rows.group(1).splitlines()]
    return {name for first in firsts for name in re.findall(r"`(?:job\.)?([\w.-]+)", first)}


def test_the_guide_names_what_this_wfpy_calls_and_gives() -> None:
    """Each function wfpy calls, each member of the job, each key it gives,
    each key of the data file, and each code: none left out, none promised."""
    host = (ROOT / "src/wfpy/_model_host.py").read_text(encoding="utf-8")
    assert _table("## `engine.py`") == set(re.findall(r'_call\("(\w+)"', host))
    members = {name for name in vars(_model_host._EngineJob) if name[0] != "_"}
    # What wfpy itself reads of the job, and no engine has a use for.
    assert _table("### `job`") == members - {"steps_asked"}
    assert _table("### Saying no") <= set(_model_host.ERROR_CODES)
    given = re.findall(r"^`generate` is given:\n\n((?:\|.*\n)+)", GUIDE.read_text("utf-8"), re.M)
    keys = set(re.findall(r"`(\w+)`", "".join(r.split("|")[1] for r in given[0].splitlines())))
    assert keys == {"prompt", "negative_prompt", "inputs", "options", "outputs", "agent", "fire",
                    "attempt"}  # fmt: skip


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
    SEEN["load"] = sorted(request)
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
    assert set(seen["load"]) == {"name", "model", "kind", "table", "folder", "asks", "loras",
                                 "token"}  # fmt: skip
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
