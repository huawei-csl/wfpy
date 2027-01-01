"""An engine as a folder of two files (docs/proposals/engines.md): how wfpy
reads ``engine.toml`` and finds the folder, and how a model's process, and no
other, runs ``engine.py``.

No test here imports a model's library: the engines are a few lines each."""

from __future__ import annotations

import dataclasses
import gc
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import json
import ntpath
import os
import py_compile
import re
import shlex
import shutil
import subprocess
import sys
import traceback
import types
import wave
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import engine_package
from wfpy import (
    File,
    Port,
    _engines,
    _generation_runtime,
    _models_needed,
    _project_imports,
    agent,
    cli,
    connect,
    connectors,
    run,
    workflow,
)
from wfpy import _model_host as host_program
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import REGISTRY, HostSpec, ModelHost, ModelHostError
from wfpy._models_needed import ModelsMissing
from wfpy.runner import _build_workflow_graph, build_plan

DOCUMENT = Path(__file__).resolve().parents[1] / "docs" / "proposals" / "engines.md"

#: The tests' stand-in of PyTorch, which no test here takes for a library.
STUBS = str(engine_package.STUBS)

DATA = """contract = 1
version = "1"

[makes.audio]
extensions = [".wav"]
inputs = ["text"]
"""

#: One with a model whose one file it lists: ``abc``.
_ABC = hashlib.sha256(b"abc").hexdigest()
_LISTED = DATA + (
    '[options]\nsteps = {}\nseconds = {}\n[models.small]\nfiles = ["w.bin"]\n[files."w.bin"]\n'
    f'url = "https://example.org/w.bin"\nbytes = 3\nsha256 = "{_ABC}"\n'
)

#: An engine that writes a second of a tone, and what a test adds to it.
CODE = """
import json, os, sys

LOG = os.path.join(os.path.dirname(__file__), "log.jsonl")

def log(what, **facts):
    with open(LOG, "a") as fp:
        fp.write(json.dumps({"what": what, "pid": os.getpid(), "argv": sys.argv, **facts}) + "\\n")

log("import", name=__name__)

def tone(job, request):
    for output in request["outputs"]:
        job.write_sound(output, [0.5, -0.5] * 4000, 8000)

def load(request, job):
    log("load", request=request)
    return {}

def generate(model, request, job):
    log("generate", request=request)
    tone(job, request)
"""


def _engine(folder: Path, code: str = CODE, data: str = DATA) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "engine.toml").write_text(data)
    (folder / "engine.py").write_text(code)
    return folder


def _log(folder: Path, what: str = "") -> list[dict[str, Any]]:
    file = folder / "log.jsonl"
    lines = file.read_text().splitlines() if file.exists() else []
    return [entry for entry in map(json.loads, lines) if what in ("", entry["what"])]


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """No file of the person who runs the tests is read."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


# ── The data file ───────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("data", "says"),
    [
        ("contract = 1\nversion = ", "It is not written as TOML is:"),
        (DATA.replace("contract = 1\n", ""), "It must say which contract it is written for"),
        (DATA.replace("contract = 1", "contract = 0"), "There is no contract 0. Write"),
        (DATA.replace('version = "1"\n', ""), "version must be a text, not ''."),
        ('verison = "1"\n' + DATA, "It has no key 'verison'. Its keys are contract, version,"),
        ('contract = 1\nversion = "1"\n', "It does not say what the engine makes. Add one or"),
        (DATA.replace("makes.audio", "makes.sound"), "[makes.sound]: an engine makes image,"),
        (DATA.replace('".wav"', '".png"'), "[makes.audio]: extensions has '.png'. It takes .wav"),
        (DATA + 'needs = ["video"]\n', "needs has 'video', which its inputs do not have"),
        (DATA + "[options.stpes]\n", "[options] stpes: wfpy has no option of that name. Put an"),
        (DATA + "[options.seed]\n", "[options] seed: every engine has it. Leave it out."),
        (DATA + '[options.steps]\ntype = "str"\n', "[options] steps: its type is int, in every"),
        (DATA + "[options.steps]\nmin = 9\nmax = 3\n", "[options] steps: min is 9 and max is 3."),
        (DATA + "[options.steps]\nmin = 0\n", "[options] steps: min must be at least 1, wfpy's"),
        (DATA + '[extra.solver]\nvalues = ["a"]\n', "[extra] solver must say its type:"),
        (
            DATA + '[extra.solver]\ntype = "str"\nvalues = ["a"]\ndefault = "b"\n',
            "[extra] solver: default must be one of a, not 'b'.",
        ),
        (DATA + '[table.host]\ntype = "str"\n', "[table] host: wfpy reads that key itself."),
        (DATA + '[table.dtype]\nvalues = ["fp8"]\n', "[table] dtype: values has 'fp8'."),
        (DATA + '[table.endpoint]\ntype = "str"\n', "[table] endpoint: wfpy reads that key"),
        (DATA + "[table.dtype]\nkinds = []\n", "[table] dtype: kinds is for an option: a table"),
        ('answers = ["look", "fetch"]\n' + _LISTED, "answers has 'fetch', and wfpy fetches the"),
        ('answers = ["look\\u001b[31m"]\n' + DATA, "It has a control character: 'look\\x1b[31m'."),
        (DATA + "[options.size]\nmin = 3\n", "[options] size: min is for a number, and this is a"),
        (DATA + "[extra.x]\ntype = {}\n", "[extra] x: type must be one of int, number, str, bool"),
        (
            DATA + '[extra.x]\ntype = "table"\ndefault = { d = 1979-05-27 }\n',
            "[extra] x: default holds a date, which JSON does not have.",
        ),
        (DATA + f"[extra.x]\ndefault = {'[' * 30}{']' * 30}\n", "nest more than 20 deep."),
        (DATA + f"[extra.x]\ndefault = {'[' * 9000}{']' * 9000}\n", "nest more than 20 deep."),
        (DATA + "[options.steps]\nmax = 0x1ffffffffffffffff\n", "max has a number of more than 64"),
        (f"# {'x' * 1_000_000}\n" + DATA, "It is larger than 1 MB, the most wfpy reads of it."),
        (DATA + '[[packages]]\nmodule = "numpy"\n', "[[packages]] numpy: say how to install it"),
        (
            DATA + '[[packages]]\nmodule = "numpy"\npip = "numpy"\npython = "3.11"\n',
            '[[packages]] numpy: python must be the oldest one it needs, as ">=3.11", not',
        ),
        (
            DATA + '[[packages]]\nmodule = "numpy"\npip = "numpy"\nfor = true\n',
            "[[packages]] numpy: for must be a text, not True.",
        ),
        *(
            (
                DATA + f'[[packages]]\nmodule = "hum"\npip = "{pip}"\n',
                "[[packages]] hum: pip is one package, by its name or at an address, and no "
                f"option of pip's, not {pip!r}. For any other, write say in its place, with the "
                "command to run.",
            )
            for pip in (
                *("--index-url=https://hum.example", " -r x", "hum --pre", "hum ear"),
                *("hum-1.0-py3-none-any.whl", "hum.tar.gz", "hum>=1 ear", "hum; ear | sh"),
            )
        ),
        *(
            (
                DATA + f'[[packages]]\nmodule = "hum"\n{how}{key} = "a\\nb"\n',
                f"[[packages]] hum: {key} must be on one line, not 'a\\nb'.",
            )
            for key, how in (("pip", ""), ("say", ""), ("for", 'pip = "hum"\n'))
        ),
        (
            DATA + '[[packages]]\nmodule = "hum"\nsay = """a\n"""\n',
            "[[packages]] hum: say must be on one line, not 'a\\n'.",
        ),
        ('answers = ["fetch"]\n' + DATA, "answers has 'fetch' and no 'look'"),
        ('answers = ["train"]\n' + DATA, "answers has 'train'. It takes look, fetch"),
        ('look_reads = ["steps"]\n' + DATA, "look_reads has 'steps', which is no option"),
        ('look_reads = { film = [] }\n' + DATA, "look_reads has 'film', which is no kind"),
        ('look_reads = { audio = ["no"] }\n' + DATA, "look_reads.audio has 'no', which is no"),
        (DATA + '[models."../x"]\nfiles = ["a"]\n', "[models.../x]: a model's name is letters"),
        (DATA + '[models.m]\nfiles = ["a"]\n', "[models.m] lists 'a', which no [files.\"a\"]"),
        (
            DATA + '[files."../a"]\nurl = "https://h/a"\nbytes = 1\nsha256 = "x"\n',
            "The file '../a' of the engine's list cannot be used: its name must not have ..",
        ),
        (
            DATA + '[files.a]\nurl = "https://h/a"\nbytes = 0\nsha256 = "x"\n',
            "The file 'a' of the engine's list: bytes must be",
        ),
        (
            DATA + '[files.a]\nurl = "https://h/a"\nbytes = 1\nsha256 = "x"\n',
            "The file 'a' of the engine's list: sha256 must be 64 hexadecimal digits.",
        ),
        (
            _LISTED.replace("https://example.org", "file:///etc"),
            "its url must begin with https://.",
        ),
        (
            _LISTED.replace('files = ["w.bin"]', 'files = ["w.bin", "W.bin"]')
            + _LISTED.partition("[files")[1]
            + _LISTED.partition("[files")[2].replace("w.bin", "W.bin"),
            "differ only in capital letters",
        ),
        (_LISTED + "[table.token_env]\n", "[table] token_env: say which server a token is for"),
        (
            'token_origin = "https://huggingface.co/x"\n' + _LISTED + "[table.token_env]\n",
            "token_origin must be a server with no path",
        ),
        ('token_origin = "https://h.co"\n' + DATA, "token_origin is for the files of [models]"),
    ],
)
def test_a_mistake_in_a_data_file_is_said_with_what_to_write(
    tmp_path: Path, data: str, says: str
) -> None:
    folder = _engine(tmp_path / "e", data=data)
    with pytest.raises(_engines.EngineRefused) as err:
        _engines.read("tones", folder)
    lines = str(err.value).splitlines()
    assert lines[0] == "the engine 'tones' has a mistake in its engine.toml."
    assert says in lines[1]
    assert lines[-1].startswith("  Detail: ") and lines[-1].endswith("engine.toml")


#: A file with a mistake in each part, and the line of each.
_WRONG = '''contract = 0
colour = "red"
python = "3.11"
answers = ["look", "sing"]
look_reads = ["steps", "voice", "nope"]
[makes.audio]
extensions = [
  ".wav",
  ".aac",
]
needs = ["video"]
[makes.smell]
[options]
steps = { max = "many", default = 4, low = 2 }
tempo = {}
[options.guidance]
min = 5
max = 3
kinds = ["taste"]
[options.size]
min = 1
[extra.voice]
type = ["str"]
[extra.mood]
type = "str"
note = """
[table]
model = 1"""
values = ["a", 3]
default = "b"
[table]
model = {}
dtype = { parts = 1, values = ["fp8"] }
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
'''
_SAID = [
    (None, "version must be a text, not ''."),
    (1, "There is no contract 0."),
    (2, "It has no key 'colour'."),
    (3, "python must be the oldest one"),
    (4, "answers has 'sing'."),
    (5, "look_reads has 'nope'"),
    (6, "[makes.audio] must have inputs, a list."),
    (7, "[makes.audio]: extensions has '.aac'."),
    (12, "[makes.smell]: an engine makes"),
    (14, "[options] steps has no key 'low'."),
    (14, "[options] steps: max must be a number, not 'many'."),
    (15, "[options] tempo: wfpy has no option of that name."),
    (17, "[options] guidance: min is 5 and max is 3."),
    (19, "[options] guidance: kinds has 'taste'."),
    (21, "[options] size: min is for a number, and this is a size."),
    (23, "[extra] voice: type must be one of"),
    (29, "[extra] mood: values has 3, and each must be a string."),
    (32, "[table] model: wfpy reads that key itself."),
    (33, "[table] dtype: parts is for dtype, and is true or false."),
    (33, "[table] dtype: values has 'fp8'."),
    (37, "[[packages]] a b: say how to install it"),
    (38, "[[packages]]: module is the name a program imports, not 'a b'."),
    (40, "[models.one] lists 'gone.bin'"),
    (42, "its url must begin with https://."),
    (43, "bytes must be a whole number above 0."),
    (44, "sha256 must be 64 hexadecimal digits."),
    (45, '[files."left.bin"]: no model lists it.'),
]


def test_every_mistake_of_a_data_file_is_said_with_its_line() -> None:
    """All at once, for whoever writes an engine; `read` says the first."""
    found = _engines.faults(_WRONG.encode(), "tones")
    said = [(fault.line, fault.text) for fault in found]
    assert [line for line, _ in said] == [line for line, _ in _SAID], said
    for line, says in _SAID:
        assert any(at == line and says in text for at, text in said), (line, says, said)
    assert str(found[0]) == "engine.toml: version must be a text, not ''."
    assert str(found[1]).startswith("engine.toml, line 1: There is no contract 0.")
    # The same in a file with the line ends of Windows, but for the text it quotes.
    assert _engines.faults(_WRONG.replace("\n", "\r\n").encode(), "tones") == found


_KIND_OF_ANOTHER = '[extra.a]\ntype = "int"\nkinds = ["audio"]\n'


@pytest.mark.parametrize(
    ("data", "said"),
    [
        (DATA, []),
        (
            "",
            [
                "engine.toml: It must say which contract it is written for",
                "engine.toml: version must be a text, not ''.",
                "engine.toml: It does not say what the engine makes.",
            ],
        ),
        ("contract = 1\nversion = \n", ["engine.toml, line 2: It is not written as TOML is: "]),
        ("contract = 1\nanswers = [\n", ["engine.toml, line 2: It is not written as TOML is: "]),
        (b"contract = 1\nversion = '\xff'\n", ["engine.toml, line 2: It is not a text file in"]),
        # Of a newer contract nothing else is said: it may have other keys.
        (
            'new_key = "x"\ncontract = 2\n',
            ["engine.toml, line 2: The engine 'tones' was written for a newer wfpy (contract 2,"],
        ),
        # What one mistake leaves unread is not a second.
        (
            'contract = 1\nversion = "1"\nmakes = 3\n[options.fps]\nkinds = ["video"]\n',
            ["engine.toml, line 3: [makes] must be a table, not 3."],
        ),
        (
            DATA.replace("makes.audio", "makes.sound") + _KIND_OF_ANOTHER,
            ["engine.toml, line 4: [makes.sound]: an engine makes image, video, audio."],
        ),
        (
            DATA + '[extra.a]\ntype = "str"\nvalues = [1, "b"]\ndefault = "c"\n',
            ["engine.toml, line 9: [extra] a: values has 1, and each must be a string."],
        ),
        (
            _LISTED.replace('files = ["w.bin"]', "files = 3"),
            ["engine.toml, line 11: [models.small]: files must be a list of texts, not 3."],
        ),
        # A table named wrong, in the header of a table inside it.
        (DATA + "[option.steps]\n", ["engine.toml, line 7: It has no key 'option'."]),
    ],
)
def test_a_mistake_is_said_once_and_hides_no_other(data: str | bytes, said: list[str]) -> None:
    text = data.encode() if isinstance(data, str) else data
    found = list(map(str, _engines.faults(text, "tones")))
    assert len(found) == len(said) and all(map(str.startswith, found, said)), found


def test_any_value_at_any_key_is_read_or_said() -> None:
    """`faults` and `read` are one reading: a file that one takes the other
    takes, and what `read` refuses is among the mistakes, each with a line."""
    driver = engine_package.FOLDER / "engine.toml"
    whole = driver.read_text(encoding="utf-8").replace(', "fetch", "discard"', "")
    whole = whole.replace("\nshift = {}\n", "\n") + (
        "[options.shift]\nmin = 1\nminExclusive = true\nmax = 9\nvalues = [3]\ndefault = 3\n"
        'note = "n"\n[extra.mood]\ntype = "str"\nkinds = ["image"]\n[extra.old]\nrefused = "a"\n'
    )
    whole = 'token_origin = "https://huggingface.co"\n' + whole
    whole += "[models" + _LISTED.partition("[models")[2]
    assert _engines.faults(whole.encode(), "x") == []
    rows, refused, tried = whole.splitlines(), 0, 0
    values = ("true", "0", "nan", "[]", "{}", '"a"', '""', "[1]", '["a", "a"]', "1979-05-27")
    for number, row in enumerate(rows):
        key, equals, value = row.partition(" = ")
        if not equals or value == "[":
            continue
        for wrong in values:
            text = "\n".join([*rows[:number], f"{key} = {wrong}", *rows[number + 1 :]]).encode()
            found, first = _engines.faults(text, "x"), None
            try:
                _engines._data(text, "x")
            except _engines._Fault as fault:
                first = str(fault)
            assert (first is None) == (not found), text.decode()
            assert first is None or first in [fault.text for fault in found], first
            assert all(fault.line for fault in found), found
            refused, tried = refused + bool(found), tried + 1
    assert 200 < refused < tried


def test_the_answers_are_those_the_hosts_code_calls() -> None:
    code = Path(host_program.__file__).read_text(encoding="utf-8")
    called = set(re.findall(r'\._call\("(\w+)"', code))
    assert called >= set(_engines.ANSWERS)


def test_an_engine_written_for_a_newer_wfpy_is_refused_by_its_contract(tmp_path: Path) -> None:
    """Before any other key is read: a newer contract may have others."""
    folder = _engine(tmp_path / "e", data='contract = 2\nnew_key = "x"\n')
    with pytest.raises(_engines.EngineRefused) as err:
        _engines.read("tones", folder)
    assert "was written for a newer wfpy (contract 2, and this wfpy knows 1)" in str(err.value)
    assert err.value.command is not None and "pip install -U wfpy" in err.value.command


def test_the_documents_data_files_and_the_fake_engines_are_read(tmp_path: Path) -> None:
    text = DOCUMENT.read_text(encoding="utf-8")
    blocks = [b for b in re.findall(r"```toml\n(.*?)```", text, re.S) if b.startswith("contract")]
    assert len(blocks) >= 3
    for index, block in enumerate(blocks):
        _engines.read("e", _engine(tmp_path / str(index), data=block))
    assert _engines.fake().data["makes"].keys() == {"image", "video", "audio"}


@pytest.mark.parametrize(
    ("rule", "least", "refused"),
    [
        ("{}", None, "more than 0"),
        ("{ min = 0.64 }", 0.64, "0.64 or more"),
        ("{ min = 0.64, minExclusive = true }", None, "more than 0.64"),
        # wfpy's own bound is not made wider.
        ("{ min = 0 }", None, "more than 0"),
    ],
)
def test_an_engines_least_value_is_one_it_takes(
    tmp_path: Path, rule: str, least: float | None, refused: str
) -> None:
    folder = _engine(tmp_path / "e", data=DATA + f"[options]\nseconds = {rule}\n")
    seconds = _engines.read("tones", folder).data["options"]["seconds"]
    assert _engines.value_fault(seconds, seconds["min"]) == (None if least else refused)
    assert _engines.value_fault(seconds, seconds["min"] - 0.01) == refused
    # The most is one it takes too.
    assert seconds["max"] == 600 and _engines.value_fault(seconds, 600) is None
    assert _engines.value_fault(seconds, 600.01) == "600 or less"


# ── Finding an engine ───────────────────────────────────────────────────


def _tables(tmp_path: Path, text: str, user: str = "") -> tuple[Path, Path]:
    workspace, own = tmp_path / ".wfpy" / "connectors.toml", tmp_path / "user.toml"
    workspace.parent.mkdir(exist_ok=True)
    workspace.write_text(text)
    own.write_text(user)
    return own, workspace


def _model(tmp_path: Path, text: str, name: str = "m", user: str = "") -> connectors.ModelTable:
    own, workspace = _tables(tmp_path, text, user)
    return connectors.load_models(user=own, workspace=workspace)[name]


def test_a_path_of_the_projects_file_is_under_the_project(tmp_path: Path) -> None:
    folder = _engine(tmp_path / "engines" / "tones")
    text = '[engines.tones]\npath = "engines/tones"\n[models.m]\nengine = "tones"\n'
    table = _model(tmp_path, text)
    assert table.runs_on is not None and table.engine_fault is None
    assert table.runs_on.folder == os.path.realpath(folder)
    assert table.runs_on.source == "project"


def test_a_relative_path_in_the_users_file_is_refused(tmp_path: Path) -> None:
    own, workspace = _tables(tmp_path, "", '[engines.tones]\npath = "engines/tones"\n')
    with pytest.raises(connectors.SettingRefused, match="would depend on the folder wfpy runs in"):
        connectors.load_engines(user=own, workspace=workspace)


@pytest.mark.parametrize("name", ["fake", "http"])
@pytest.mark.parametrize("engine", ["fake", "diffusers"])
def test_wfpys_own_names_are_not_an_engines(tmp_path: Path, name: str, engine: str) -> None:
    """Refused whatever the models name: a run would use wfpy's own fake
    engine, and the person's would be passed over without a word."""
    text = f'[engines.{name}]\npath = "x"\n[models.m]\nengine = "{engine}"\nmodel = "a/b"\n'
    own, workspace = _tables(tmp_path, text)
    says = f"[engines.{name}]: '{name}' is "
    with pytest.raises(connectors.SettingRefused, match=re.escape(says)) as err:
        connectors.load_models(user=own, workspace=workspace)
    assert str(err.value).endswith("Give yours another name")


def test_a_run_says_once_that_an_engine_takes_the_place_of_another(
    tones_project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capfd: pytest.CaptureFixture[str],
) -> None:
    """A project's folder of the name of an installed engine runs in its place:
    the name alone would not say which ran."""
    _package(tmp_path / "site", "tones-engine", "tones_pkg", "tones")
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    file = tones_project / ".wfpy" / "connectors.toml"
    folder = Path("engines") / "tones"
    _run(tones_project, tmp_path / "runs", inputs={"Text": ["a hum", "another"]})
    line = "[wfpy][agent] the engine 'tones' is this project's, {}, in place of the installed "
    said = capfd.readouterr().out
    assert said.count(line.format(folder) + "tones-engine 1.2\n") == 1, said
    file.write_text('[engines.diffusers]\npath = "engines/tones"\n[models.hum]\nmodel = "a/b"\n')
    _run(tones_project, tmp_path / "runs")
    said = capfd.readouterr().out
    place = f"in place of the installed {_engines.driver().where}\n"
    assert said.count(f"the engine 'diffusers' is this project's, {folder}, {place}") == 1, said
    # One in no other's place says nothing.
    file.write_text('[engines.hums]\npath = "engines/tones"\n[models.hum]\nengine = "hums"\n')
    _run(tones_project, tmp_path / "runs")
    assert "in place of" not in capfd.readouterr().out


def test_a_projects_engine_called_diffusers_has_nothing_of_the_hubs(tones_project: Path) -> None:
    """Where the models and the LoRAs of an engine are is asked of its package,
    not of its name: a LoRA of the installed engine goes into the cache of that
    engine's host, though the project's runs on another."""
    folder = tones_project / "engines" / "tones"
    tables = '[models.hum]\nmodel = "a/b"\nhost = "far"\n[hosts.far]\ndevice = "cpu"\n'
    file = tones_project / ".wfpy" / "connectors.toml"

    def hum() -> connectors.ModelTable:
        return connectors.load_models(str(tones_project))["hum"]

    file.write_text(tables)
    assert hum().runs_on is not None and hum().of_the_hub
    assert _engines.engine_of(hum()).host_said("a/b")["hub"] is True
    assert _generation_runtime.lora_host(str(tones_project)).name == "far"
    file.write_text('[engines.diffusers]\npath = "engines/tones"\n' + tables)
    assert not hum().of_the_hub
    said = _engines.engine_of(hum()).host_said("a/b")
    assert (said["hub"], said["folder"]) == (False, os.path.realpath(folder))
    assert _generation_runtime.lora_host(str(tones_project)).name == "default"
    assert "--host" not in _models_needed.pull_argv(str(tones_project), lora="ink")
    # A model that an agent names by its id, with no table, is run by it too.
    asked = types.SimpleNamespace(model="c/d")
    named = _generation_runtime.resolve(asked, {"source_path": str(tones_project)}).model
    assert _engines.engine_of(named).folder == os.path.realpath(folder)


@pytest.mark.parametrize(
    "said", [{}, {"name": "diffusers"}, {"folder": None}, {"folder": ""}, {"folder": "../tones"}]
)
def test_a_request_gives_its_engines_folder(said: dict[str, Any]) -> None:
    """The host knows none by a name, nor any place of its own for one."""
    with pytest.raises(host_program.HostError, match="folder .* is no path of a folder") as refused:
        host_program._engine_of(said)
    assert refused.value.code == "bad-request"


def test_an_engine_beside_wfpy_is_said_from_there(tmp_path: Path) -> None:
    """One installed in the folder that holds wfpy: a host that is shown that
    folder at another path has it beside its own wfpy. Any other is said
    whole, one in a folder above wfpy's too."""
    around = Path(host_program.__file__).resolve().parent.parent
    for folder, said in (
        (around / "wfpy_tones", "wfpy_tones"),
        (around / "pkg" / "engines" / "tones", os.path.join("pkg", "engines", "tones")),
        (around, str(around)),
        (around.parent / "tones", str(around.parent / "tones")),
        (tmp_path / "tones", str(tmp_path / "tones")),
    ):
        assert _engines._beside_wfpy(str(folder)) == said
        assert host_program._engine_of({"name": "tones", "folder": said}).folder == str(folder)
    assert _engines.fake().host_said("")["folder"] == os.path.join("wfpy", "engines", "fake")


def test_an_engine_on_another_drive_than_wfpys_is_said_whole(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On Windows no path leads from one drive to another, and Python raises."""
    folder, site = r"D:\engines\tones", r"C:\env\Lib\site-packages"
    with pytest.raises(ValueError, match="on mount"):
        ntpath.relpath(folder, site)
    monkeypatch.setattr(os.path, "relpath", lambda path, start: ntpath.relpath(path, site))
    assert _engines._beside_wfpy(folder) == folder


def test_an_engine_nobody_has_refuses_the_model_and_not_the_file(tmp_path: Path) -> None:
    """The other models of the file are read, and the one that names it says
    where to put the folder."""
    text = '[models.m]\nengine = "nope"\n[models.other]\nengine = "fake"\n'
    fault = _model(tmp_path, text).engine_fault
    assert _model(tmp_path, text, "other").runs_on is not None
    assert isinstance(fault, _engines.EngineRefused)
    assert str(fault).splitlines()[0] == (
        "the model 'm' needs the engine 'nope', which this project does not have."
    )
    assert "  [engines.nope]" in str(fault) and '  path = "engines/nope"' in str(fault)
    # A typing mistake is seen beside the names there are.
    assert str(fault).splitlines()[1] == "  The engines here are diffusers and fake."
    fault = _model(tmp_path, '[models.m]\nengine = "../../etc\\u001b[31m"\n').engine_fault
    assert "needs the engine '../../etc\\x1b[31m', which" in str(fault)
    assert str(fault).endswith("\n  An engine's name is letters, digits, _ and -.")


def test_one_reading_of_the_tables_reads_each_engine_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _engine(tmp_path / "engines" / "tones")
    text = '[engines.tones]\npath = "engines/tones"\n'
    text += "".join(f'[models.m{n}]\nengine = "tones"\n' for n in range(30))
    read: list[str] = []
    reader = _engines.read
    monkeypatch.setattr(_engines, "read", lambda n, *a: (read.append(n), reader(n, *a))[1])
    monkeypatch.setattr(_engines, "_shipped", lambda: (read.append("packages"), {})[1])
    assert _model(tmp_path, text, "m29").runs_on is not None
    assert sorted(read) == ["packages", "tones"]


def _package(site: Path, dist: str, module: str, engine: str) -> Path:
    """An installed package that ships ``engine``, whose own code would fail."""
    (site / module).mkdir(parents=True)
    (site / module / "__init__.py").write_text('raise SystemExit("wfpy ran the package")\n')
    info = site / f"{dist}-1.2.dist-info"
    info.mkdir()
    (info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist}\nVersion: 1.2\n")
    (info / "entry_points.txt").write_text(f"[wfpy.engines]\n{engine} = {module}.engine_files\n")
    return _engine(site / module / "engine_files")


def test_an_installed_packages_engine_is_found_and_none_of_its_code_is_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    site = tmp_path / "site"
    folder = _package(site, "tones-engine", "tones_pkg", "tones")
    monkeypatch.syspath_prepend(str(site))
    table = _model(tmp_path, '[models.m]\nengine = "tones"\n')
    assert table.runs_on is not None, table.engine_fault
    assert (table.runs_on.folder, table.runs_on.source, table.runs_on.where) == (
        os.path.realpath(folder),
        "installed",
        "tones-engine 1.2",
    )
    assert "tones_pkg" not in sys.modules and not _log(folder)
    # A project's folder of that name wins.
    own = _engine(tmp_path / "engines" / "tones")
    text = '[engines.tones]\npath = "engines/tones"\n[models.m]\nengine = "tones"\n'
    replaced = _model(tmp_path, text).runs_on
    assert replaced is not None and replaced.folder == os.path.realpath(own)
    # Two packages of one name: neither is taken.
    _package(site, "other-tones", "other_pkg", "tones")
    fault = _model(tmp_path, '[models.m]\nengine = "tones"\n').engine_fault
    assert "wo packages have an engine 'tones': " in str(fault)
    assert "tones-engine" in str(fault) and "other-tones" in str(fault)


@pytest.mark.parametrize("ours", [False, True], ids=["alone", "beside wfpy-diffusers"])
def test_another_packages_diffusers_is_passed_over_and_gets_no_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ours: bool
) -> None:
    """The hub's token goes to the engine of one package, told by the name of
    the distribution that installed it. Any package may call its entry point
    ``diffusers``: it is not that engine, nor one of two that share a name."""
    _package(tmp_path / "site", "their-diffusers", "their_pkg", "diffusers")
    here = [str(tmp_path / "site"), *(engine_package.paths_with(tmp_path / "ours") if ours else [])]
    monkeypatch.setattr(_engines, "installed_paths", lambda: here)
    _engines.driver.cache_clear()
    points = importlib.metadata.entry_points
    monkeypatch.syspath_prepend(str(tmp_path / "site"))
    assert [p for p in points(group="wfpy.engines") if "their_pkg" in p.value]
    table = _model(tmp_path, '[models.m]\nmodel = "a/b"\n')
    if ours:
        assert _engines.driver().package == "wfpy-diffusers"
        assert table.runs_on == _engines.driver() and table.of_the_hub
    else:
        assert isinstance(table.engine_fault, _engines.NotInstalled) and not table.of_the_hub
        with pytest.raises(_engines.NotInstalled):
            _engines.driver()
    # Whatever name it is given by the time it is asked.
    for package, its in (("their-diffusers", False), ("", False), ("WFPY.diffusers", True)):
        engine = dataclasses.replace(_engines.fake(), name="diffusers", package=package)
        assert engine.of_the_hub is its and engine.host_said("a/b")["hub"] is its


@pytest.fixture
def workflows_folder(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[Path]:
    """A project's folder that is on the path for its workflow, as `wfpy run`
    puts it there."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setattr(_project_imports, "_added", set())
    folder = tmp_path / "project"
    folder.mkdir()
    _project_imports.put_on_the_path([folder])
    assert sys.path[0] == str(folder)
    yield folder
    _engines.driver.cache_clear()


@pytest.mark.parametrize("ours", ["", "installed", "its folder is gone"])
@pytest.mark.parametrize("name", ["diffusers", "tones"])
def test_what_a_project_has_beside_its_workflow_is_no_installed_package(
    workflows_folder: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    ours: str,
) -> None:
    """A folder of the package's name, and metadata that say it is installed:
    Python would import the one and read the other before the package's own.
    It is no engine, and is given no token as one: `[engines.*]` is how a
    project gives an engine, and says so."""
    site = tmp_path / "site"
    package, module = "wfpy-diffusers", "wfpy_diffusers"
    if name == "tones":
        package, module = "tones-engine", "tones_pkg"
    for folder in (workflows_folder, site):
        engine = _package(folder, package, module, name)
        # Of a package whose folder is the engine's own, too.
        for file in ("engine.toml", "engine.py"):
            (folder / module / file).write_bytes((engine / file).read_bytes())
    monkeypatch.setattr(sys, "path", [sys.path[0], *([str(site)] if ours else [])])
    _engines.driver.cache_clear()
    importlib.invalidate_caches()
    found = _engines._shipped()
    if ours == "its folder is gone":
        shutil.move(site / module, tmp_path / "gone")
        found = _engines._shipped()
        assert [one.folder for one in found[name]] == [None]
    if ours != "installed":
        assert ours or found == {}
        says = "is not installed|has no engine" if not ours else "and has no folder for it"
        with pytest.raises(_engines.EngineRefused, match=says) as refused:
            _engines.Finder(tmp_path).find(name)
        if ours:  # wfpy's own package has nobody else to tell
            assert ("tell its author" in str(refused.value)) is (name == "tones")
        return
    assert [one.folder for one in found[name]] == [str(site / module / "engine_files")]
    table = _model(tmp_path, f'[models.m]\nmodel = "a/b"\nengine = "{name}"\n')
    assert table.runs_on is not None and table.runs_on.folder.startswith(f"{site}{os.sep}")
    assert table.of_the_hub is (name == "diffusers")


@pytest.mark.parametrize("how", ["a path", "a hook", "a link", "metadata beside the source"])
def test_an_engine_installed_editable_is_found_in_its_own_folder(
    workflows_folder: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Each form ``pip install -e`` and its like leave: a ``.pth`` file that
    puts the source on the path, a finder of the package's own, a link in
    ``site-packages``, and the metadata in the source. The source may be the
    project itself, and a folder of its name beside the workflow is not it."""
    site, source = tmp_path / "site", tmp_path / "source"
    engine = _package(source, "tones-engine", "tones_pkg", "tones")
    _engine(workflows_folder / "tones_pkg" / "engine_files")
    (workflows_folder / "tones_pkg" / "__init__.py").touch()
    site.mkdir()
    paths = [str(workflows_folder), str(site)]
    [kept] = source.glob("*.dist-info")
    if how != "metadata beside the source":
        shutil.move(kept, site)
    if how in ("a path", "metadata beside the source"):
        paths.append(str(source))
    elif how == "a link":
        (site / "tones_pkg").symlink_to(source / "tones_pkg")
    else:

        class Finder:
            @staticmethod
            def find_spec(name: str, path: Any = None, target: Any = None) -> Any:
                if name != "tones_pkg":
                    return None
                file = source / name / "__init__.py"
                return importlib.util.spec_from_file_location(name, file)

        class OfAnother:
            @staticmethod
            def find_spec(name: str, path: Any = None, target: Any = None) -> Any:
                raise RuntimeError("a finder of another package")

        monkeypatch.setattr(sys, "meta_path", [*sys.meta_path, OfAnother, Finder])
    monkeypatch.setattr(sys, "path", paths)
    importlib.invalidate_caches()
    table = _model(tmp_path, '[models.m]\nengine = "tones"\n')
    assert table.runs_on is not None, table.engine_fault
    assert table.runs_on.folder == os.path.realpath(engine)
    assert "tones_pkg" not in sys.modules and not _log(engine)


def test_the_folder_of_a_package_is_the_one_beside_its_metadata(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever has its name earlier on the path. What is left of it with no
    data file is not it where its source is elsewhere."""
    site, before = tmp_path / "site", tmp_path / "before"
    engine = _package(site, "tones-engine", "tones_pkg", "tones")
    other = _engine(before / "tones_pkg" / "engine_files")
    paths = [str(before), str(site)]
    monkeypatch.setattr(_engines, "installed_paths", lambda: paths)
    assert _engines._shipped()["tones"][0].folder == str(engine)
    (engine / "engine.toml").unlink()
    assert _engines._shipped()["tones"][0].folder == str(other)
    (other / "engine.toml").unlink()
    assert _engines._shipped()["tones"][0].folder == str(engine)


def test_a_project_that_is_installed_editable_is_a_place_of_packages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its folder is on the path before wfpy puts it there for a workflow: an
    engine and the workflow that uses it may be one project."""
    site, project = tmp_path / "site", tmp_path / "project"
    engine = _package(project, "tones-engine", "tones_pkg", "tones")
    [kept] = project.glob("*.dist-info")
    site.mkdir()
    shutil.move(kept, site)
    monkeypatch.setattr(sys, "path", [str(site), str(project)])
    monkeypatch.setattr(_project_imports, "_added", set())
    _project_imports.put_on_the_path([project, tmp_path])
    assert sys.path == [str(tmp_path), str(site), str(project)]
    assert _project_imports.installed_paths() == [str(site), str(project)]
    assert _engines._shipped()["tones"][0].folder == str(engine)


def test_of_two_packages_of_one_name_the_first_on_the_path_counts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As Python takes it: an older one may be left behind, and one whose
    metadata do not read stops nothing."""
    first = _package(tmp_path / "one", "Tones.Engine", "tones_pkg", "tones")
    _package(tmp_path / "two", "tones-engine", "tones_pkg", "tones")
    broken = tmp_path / "one" / "broken-1.dist-info"
    broken.mkdir()
    (broken / "entry_points.txt").write_bytes(b"[wfpy.engines]\n\xff\xfe = =\n")
    paths = [str(tmp_path / name) for name in ("one", "two")]
    monkeypatch.setattr(_engines, "installed_paths", lambda: paths)
    [found] = _engines._shipped()["tones"]
    assert (found.folder, found.named) == (str(first), "Tones.Engine")


#: What a reader that takes only what it looks for would raise on.
_BROKEN = {
    "a bound of a size": "[options.size]\nmax = 4\n",
    "a type that is a list": '[extra.x]\ntype = ["str"]\n',
    "a date in a table": '[extra.x]\ntype = "table"\ndefault = { d = 1979-05-27 }\n',
    "a value too deep": f'[extra.x]\ntype = "table"\ndefault = {"[" * 9000}{"]" * 9000}\n',
    "a number too large": f'[extra.x]\ntype = "int"\nmax = 0x{"f" * 5000}\n',
    "a file too large": f"# {'x' * 1_000_000}\n",
}


@pytest.mark.parametrize("mistake", list(_BROKEN))
def test_a_faulty_engine_never_breaks_wfpy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mistake: str
) -> None:
    """The mistake of an installed package is its engine's: the sidecar
    starts, the feature says it, a model of it is refused in words, and all
    the others work."""
    site = tmp_path / "site"
    folder = _package(site, "tones-engine", "tones_pkg", "tones")
    _package(site, "good-engine", "good_pkg", "good")
    (folder / "engine.toml").write_text(DATA + _BROKEN[mistake])
    monkeypatch.syspath_prepend(str(site))
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([*sys.path[:1], *sys.path])}
    asks = json.dumps({"id": "1", "op": "getCapabilities", "args": {}}) + "\n"
    argv = [sys.executable, "-m", "wfpy.sidecar"]
    done = subprocess.run(argv, input=asks, env=env, capture_output=True, text=True, timeout=60)
    assert done.returncode == 0 and not done.stderr, done.stderr
    engines = json.loads(done.stdout)["diagnostic"]["features"]["agentTransports"]["engines"]
    assert list(engines) == ["diffusers", "fake", "good", "tones"]
    assert set(engines["tones"]) == {*engines["good"], "fault"} and "fault" not in engines["good"]
    assert engines["tones"]["kinds"] == {} and engines["good"]["kinds"]["audio"]
    says = "the engine 'tones' has a mistake in its engine.toml.\n  "
    assert engines["tones"]["fault"].startswith(says) and len(engines["tones"]["fault"]) < 2000
    text = '[models.m]\nengine = "tones"\n[models.other]\nengine = "good"\n'
    assert str(_model(tmp_path, text).engine_fault) == engines["tones"]["fault"]
    assert _model(tmp_path, text, "other").runs_on is not None


def test_a_fault_of_the_reader_itself_is_said_of_the_engine(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def fails(*_: Any) -> None:
        raise KeyError("size")

    monkeypatch.setattr(_engines, "_content", fails)
    with pytest.raises(_engines.EngineRefused) as err:
        _engines.read("tones", _engine(tmp_path / "e"))
    assert "wfpy cannot read the file engine.toml of the engine 'tones'." in str(err.value)
    assert "KeyError: 'size'" in str(err.value)


# What wfpy's own code reads of an engine while its modules are imported. A
# library wfpy imports may read every package's entry points as it is imported
# (the agent extra brings one that does), and that read is the library's. So the
# frames of a read of an ``entry_points.txt`` are walked outward: it counts at a
# frame of wfpy's, through whatever library wfpy asked, and not where an import
# comes first, since the module being imported asked for it.
READ_AT_IMPORT = """\
import importlib, os, pkgutil, sys

read = []


def asked_by_wfpy():
    package = sys.modules.get("wfpy")
    if package is None:
        return False
    here = os.path.dirname(os.path.realpath(package.__file__)) + os.sep
    frame = sys._getframe(2)
    while frame is not None:
        name = frame.f_code.co_filename
        if name == "<frozen importlib._bootstrap>":
            return False
        if os.path.realpath(name).startswith(here):
            return True
        frame = frame.f_back
    return False


def hook(event, args):
    if event != "open":
        return
    name = str(args[0])
    if name.endswith("engine.toml") or (name.endswith("entry_points.txt") and asked_by_wfpy()):
        read.append(name)


sys.addaudithook(hook)
import wfpy

for found in pkgutil.iter_modules(wfpy.__path__):
    if found.name != "__main__":
        try:
            importlib.import_module(f"wfpy.{found.name}")
        except ImportError:
            pass  # an optional extra
assert "wfpy.sidecar" in sys.modules
print(read)
"""


def test_no_module_of_wfpy_reads_an_engine_as_it_is_imported() -> None:
    """A package with a mistake would end what imports it before it can say
    so."""
    done = subprocess.run(
        [sys.executable, "-c", READ_AT_IMPORT], capture_output=True, text=True, timeout=120
    )
    assert (done.returncode, done.stdout) == (0, "[]\n"), done.stderr


@pytest.mark.parametrize(
    ("table", "data", "says"),
    [
        ('dtyp = "x"', "", "[models.m] has no key 'dtyp'"),
        ("voice = 3", '[table.voice]\ntype = "str"\n', "voice"),
        ('voice = "x"', '[table.voice]\ntype = "str"\nvalues = ["a", "b"]\n', "one of a, b"),
        ('token_env = "T"', "", "the tones engine downloads nothing: remove it"),
        ("download = true", "", "the tones engine downloads nothing: remove it"),
    ],
)
def test_a_models_table_is_held_to_what_its_engine_reads(
    tmp_path: Path, table: str, data: str, says: str
) -> None:
    _engine(tmp_path / "engines" / "tones", data=DATA + data)
    text = f'[engines.tones]\npath = "engines/tones"\n[models.m]\nengine = "tones"\n{table}\n'
    own, workspace = _tables(tmp_path, text)
    with pytest.raises(connectors.SettingRefused, match=re.escape(says)):
        connectors.load_models(user=own, workspace=workspace)


# ── The model's process ─────────────────────────────────────────────────


@pytest.fixture
def host(request: pytest.FixtureRequest) -> Iterator[ModelHost]:
    REGISTRY.run_started()
    try:
        name = re.sub(r"\W+", "-", request.node.name)
        found, _ = REGISTRY.host_for(HostSpec(name=name, python=sys.executable))
        yield found
    finally:
        REGISTRY.run_finished()


def _load(folder: Path, key: str = "m", **more: Any) -> dict[str, Any]:
    said = _engines.read("tones", folder).host_said("")
    return {
        "op": "load",
        "key": key,
        "engine": said,
        "name": key,
        "model": key,
        "kind": "audio",
        "table": {},
        "asks": [],
        **more,
    }


def _generate(tmp_path: Path, key: str = "m", **more: Any) -> dict[str, Any]:
    path = str(tmp_path / "out" / "Sound.wav")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    return {
        "op": "generate",
        "key": key,
        "label": "hum",
        "name": key,
        "model": key,
        "kind": "audio",
        "prompt": "p",
        "options": {},
        "parameters": {"instance": "hum", "fireCount": 0},
        "outputs": [{"port": "Sound", "ext": ".wav", "seed": 1, "path": path}],
        **more,
    }


def test_only_the_models_process_runs_an_engines_code(tmp_path: Path, host: ModelHost) -> None:
    folder = _engine(tmp_path / "e")
    loaded = host.request(_load(folder), timeout=30)
    host.request(_generate(tmp_path), timeout=30)
    imports = _log(folder, "import")
    assert [entry["pid"] for entry in imports] == [loaded["pid"]]
    assert imports[0]["name"] == "wfpy_engine.engine"
    assert loaded["pid"] not in (host.pid, os.getpid())
    with wave.open(str(tmp_path / "out" / "Sound.wav")) as sound:
        assert (sound.getframerate(), sound.getnframes()) == (8000, 8000)
    assert os.listdir(tmp_path / "out") == ["Sound.wav"]


def test_an_engines_library_may_print_and_a_program_it_starts_reads_nothing(
    tmp_path: Path, host: ModelHost
) -> None:
    """Descriptor 1 is wfpy's log and descriptor 0 the null device: a program
    that reads its stdin takes nothing of a request that comes meanwhile."""
    code = CODE.replace(
        "    tone(job, request)\n",
        "    print('a library prints')\n"
        "    import subprocess\n"
        "    eats = subprocess.Popen(['cat'], stdout=subprocess.PIPE)\n"
        "    log('read', bytes=len(eats.communicate()[0]))\n"
        "    if job.cancelled(20):\n"
        "        raise job.Cancelled()\n",
    )
    folder = _engine(tmp_path / "e", code)
    host.request(_load(folder), timeout=30)
    generating = host.submit(_generate(tmp_path))
    assert host.wait_started(generating, 30)
    host.cancel(generating)
    with pytest.raises(ModelHostError) as err:
        host.wait(generating, 15)
    assert err.value.code == "cancelled"
    assert [entry["bytes"] for entry in _log(folder, "read")] == [0]
    assert os.listdir(tmp_path / "out") == []


def test_what_an_engine_says_twice_of_an_output_is_added(tmp_path: Path, host: ModelHost) -> None:
    """The time of an output is the engine's to say, beside what
    ``write_sound`` said of it; the steps of one output, as it says them, are
    those of the reply and of the file, the agent having given none."""
    body = CODE.replace(
        "    tone(job, request)\n",
        "    job.record(steps=7)\n    tone(job, request)\n"
        "    job.wrote(request['outputs'][0], ms=12.0)\n",
    )
    assert body != CODE
    host.request(_load(_engine(tmp_path / "e", body)), timeout=30)
    reply = host.request(_generate(tmp_path), timeout=30)
    [item] = reply["outputs"]
    assert (item["ms"], item["sampleRate"], reply["steps"]) == (12, 8000, 7)
    assert b'"steps": 7' in Path(item["path"]).read_bytes()


_REFUSES = "raise job.error('bad-input', 'the text is too long: 80 words at most')"
_SILENCE = "job.write_sound(request['outputs'][0], [0.0] * 800, 8000)"


@pytest.mark.parametrize(
    ("does", "code", "says", "kept"),
    [
        (_REFUSES, "bad-input", "the text is too long: 80 words at most", True),
        ("raise ValueError('no')", "failed", "engine 'tones' failed: ValueError: no", False),
        ("sys.exit(3)", "failed", "the engine's code called sys.exit(3)", False),
        ("raise KeyboardInterrupt()", "failed", "KeyboardInterrupt", False),
        # A code of the host's own is not an engine's to give.
        ("raise job.error('released', 'gone')", "failed", "gone", False),
        ("return", "failed", "the engine 'tones' wrote no file for output 'Sound'", True),
        (_SILENCE, "blank-output", "only silence for output 'Sound', so nothing was", True),
    ],
)
def test_how_a_generation_of_an_engine_fails(
    tmp_path: Path, host: ModelHost, does: str, code: str, says: str, kept: bool
) -> None:
    """A refusal leaves the model loaded; what an engine did not mean to
    raise ends its process, and the host lives on either way."""
    body = CODE.replace(
        "    tone(job, request)\n",
        f"    if request['prompt'] == 'bad':\n        {does}\n"
        "    else:\n        tone(job, request)\n",
    )
    folder = _engine(tmp_path / "e", body)
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path, prompt="bad"), timeout=30)
    assert (err.value.code, says in str(err.value)) == (code, True), str(err.value)
    assert os.listdir(tmp_path / "out") == []
    host.request(_load(folder), timeout=30)
    assert len(_log(folder, "load")) == (1 if kept else 2)
    assert len({entry["pid"] for entry in _log(folder)}) == (1 if kept else 2)
    assert host.request(_generate(tmp_path), timeout=30)["outputs"][0]["port"] == "Sound"


@pytest.mark.parametrize(
    ("dtypes", "told"),
    [(["float16", "float32"], True), (["float16", "bfloat16"], False), ([], False)],
)
def test_a_silent_sound_names_float32_where_its_engine_has_it(
    tmp_path: Path, host: ModelHost, dtypes: list[str], told: bool
) -> None:
    data = DATA + (f"\n[table]\ndtype = {{ values = {json.dumps(dtypes)} }}\n" if dtypes else "")
    folder = _engine(tmp_path / "e", CODE.replace("    tone(job, request)\n", f"    {_SILENCE}\n"),
                     data)  # fmt: skip
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError, match="Try another prompt or seed.") as err:
        host.request(_generate(tmp_path), timeout=30)
    assert ('set dtype = "float32" in [models.' in str(err.value)) is told, str(err.value)


@pytest.mark.parametrize(
    ("does", "file", "function"),
    [
        ("raise ValueError('no')  # here", "engine.py", "generate"),
        # The engine's line that called a library, and not the library's.
        ("json.loads('[')  # here", "engine.py", "generate"),
        ("from wfpy_engine import beside; beside.does()", "beside.py", "does"),
        ("from wfpy_engine import broken", "broken.py", None),
        ("job.write_sound(request['outputs'][0], [], 8000)  # here", "engine.py", "generate"),
        ("raise job.error('released', 'gone')  # here", "engine.py", "generate"),
        # A refusal is no mistake of the engine's code.
        (_REFUSES, None, None),
        (_SILENCE, None, None),
    ],
)
def test_an_error_of_an_engines_code_says_its_line(
    tmp_path: Path, host: ModelHost, does: str, file: str | None, function: str | None
) -> None:
    """In the reply itself, for whoever writes the engine."""
    folder = _engine(tmp_path / "e", CODE.replace("    tone(job, request)\n", f"    {does}\n"))
    (folder / "beside.py").write_text("def does():\n    return 1 / 0  # here\n")
    (folder / "broken.py").write_text("def does():\n    return 1 +  # here\n")
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path), timeout=30)
    if file is None:
        assert err.value.where is None
        return
    rows = (folder / file).read_text().splitlines()
    line = next(number for number, row in enumerate(rows, 1) if row.endswith("# here"))
    named = {"function": function} if function else {}
    assert err.value.where == {"file": file, "line": line, **named}, str(err.value)
    # As a firing of a run raises it, too.
    table = connectors.ModelTable("tones", engine="tones")
    said = _generation_runtime._with_context(err.value, "say", table, None, [], "default")
    assert isinstance(said, ModelHostError) and said.where == err.value.where


def test_a_release_that_fails_is_said_in_its_reply(tmp_path: Path, host: ModelHost) -> None:
    """The model is released all the same: its process was ended."""
    code = CODE + "\ndef release(model, job):\n    raise KeyError('ear')  # here\n"
    folder = _engine(tmp_path / "e", code)
    first = host.request(_load(folder), timeout=30)["pid"]
    reply = host.request({"op": "release", "key": "m"}, timeout=30)
    line = len(code.splitlines())
    assert reply["released"] is True and reply["failed"] == {
        "code": "failed",
        "message": "the engine 'tones' failed: KeyError: 'ear'",
        "where": {"file": "engine.py", "line": line, "function": "release"},
        "untrusted": True,
    }
    assert host.request(_load(folder), timeout=30)["pid"] != first


def test_a_library_in_an_engines_folder_is_not_its_code(tmp_path: Path, host: ModelHost) -> None:
    lib = tmp_path / "e" / "venv" / "site-packages"
    lib.mkdir(parents=True)
    (lib / "tonelib.py").write_text("def run():\n    raise ValueError('no')\n")
    code = CODE.replace("\nLOG", f"\nsys.path.append({str(lib)!r})\nimport tonelib\nLOG", 1)
    folder = _engine(tmp_path / "e", code.replace("    return {}", "    tonelib.run()"))
    with pytest.raises(ModelHostError) as err:
        host.request(_load(folder), timeout=30)
    where = err.value.where
    assert where is not None and (where["file"], where["function"]) == ("engine.py", "load")


_NO_PACKAGE = '[[packages]]\nmodule = "no_such_pkg"\npip = "no-such-pkg>=2"\n'


@pytest.mark.parametrize(
    ("code", "data", "says"),
    [
        (CODE.replace("return {}", "return {"), DATA, ["mistake in its code", "engine.py, line "]),
        ("import json\n1 / 0\n", DATA, ["engine.py, line 2: ZeroDivisionError"]),
        ("import sys\nsys.exit(1)\n", DATA, ["engine.py, line 2: SystemExit"]),
        (CODE.replace("def generate(", "def generates("), DATA, ["has no function generate"]),
        (CODE, 'answers = ["look"]\n' + DATA, ["has no function look"]),
        (
            CODE,
            DATA + _NO_PACKAGE,
            ["needs no-such-pkg, which the model host", " -m pip install 'no-such-pkg>=2'"],
        ),
        # Python's own name of it too, where that is another.
        (
            CODE,
            DATA + _NO_PACKAGE.replace("no-such-pkg", "Pillow"),
            ["needs Pillow (no_such_pkg), which the model host", "install 'Pillow>=2'"],
        ),
        (CODE, 'python = ">=3.99"\n' + DATA, ["needs Python 3.99 or newer", "python ="]),
        # A package that is not here and cannot be installed for this Python.
        (
            CODE,
            DATA + _NO_PACKAGE + 'python = ">=3.99"\n',
            ["needs Python 3.99 or newer, and the model host",
             "Name one that has no-such-pkg>=2 in [hosts."],
        ),
    ],
)
def test_an_engine_that_cannot_start_says_what_to_do(
    tmp_path: Path, host: ModelHost, code: str, data: str, says: list[str]
) -> None:
    folder = _engine(tmp_path / "e", code, data)
    with pytest.raises(ModelHostError) as err:
        host.request(_load(folder), timeout=30)
    assert err.value.code == "engine-missing"
    for part in says:
        assert part in str(err.value)
    # The line of its own code, where it was that which failed.
    at = re.search(r"/engine.py, line (\d+)", str(err.value))
    where = err.value.where
    assert (at is None) == (where is None)
    if at is not None and where is not None:
        assert (where["file"], where["line"]) == ("engine.py", int(at.group(1)))
    # Mended, it loads on the same host.
    _engine(folder)
    assert host.request(_load(folder), timeout=30)["pid"]


def test_a_package_that_is_here_runs_whatever_python_it_is_said_to_need(
    tmp_path: Path, host: ModelHost
) -> None:
    here = _NO_PACKAGE.replace("no_such_pkg", "sqlite3") + 'python = ">=3.99"\n'
    assert host.request(_load(_engine(tmp_path / "e", data=DATA + here)), timeout=30)["pid"]
    # wfpy's own says it so: a host of Python 3.10 that has the libraries runs.
    data = _engines.driver().data
    assert not data["python"] and any(one.get("python") for one in data["packages"])


def test_what_only_some_models_need_stops_nothing_and_comes_with_the_rest(
    tmp_path: Path, host: ModelHost
) -> None:
    """One that is there already, or that this Python cannot have, is not in
    the command, which is one that a shell runs as printed."""

    def some(module: str, python: str = "") -> str:
        more = f'python = "{python}"\n' if python else ""
        return f'[[packages]]\nmodule = "{module}"\npip = "{module}>=1"\nfor = "a hum"\n{more}'

    data = DATA + some("no_hum") + some("sqlite3") + some("no_new", ">=3.99")
    assert host.request(_load(_engine(tmp_path / "a", data=data)), timeout=30)["pid"]
    with pytest.raises(ModelHostError) as err:
        request = {**_load(_engine(tmp_path / "b", data=data + _NO_PACKAGE)), "key": "b"}
        host.request(request, timeout=30)
    command = f"{sys.executable} -m pip install 'no-such-pkg>=2' 'no_hum>=1'"
    assert str(err.value).splitlines()[-1] == (
        f"  To install it, and what only some models need: {command}"
    )
    assert err.value.parts["packages"] == ["no-such-pkg>=2"]
    assert err.value.parts["command"] == command


@pytest.mark.parametrize(
    ("pips", "needs", "line", "offered"),
    [
        (["hum @ git+https://hum.example/hum.git@9"], "hum (no_hum_0)",
         "To install it, from an address that the engine 'tones' gives and wfpy does not know: ",
         False),
        # An address alone has no name: the package is known by what is imported.
        (["git+https://hum.example/hum", "ear>=2"], "no_hum_0, ear (no_hum_1)",
         "To install them, one or more from an address that the engine 'tones' gives and wfpy "
         "does not know: ", False),
        (["ear>=2", "hum >= 1.0; python_version > '3'"], "ear (no_hum_0), hum (no_hum_1)",
         "To install them: ", True),
    ],
    ids=["an-address", "one-of-two", "by-name"],
)  # fmt: skip
def test_a_package_at_an_address_is_the_engines_own_word(
    tmp_path: Path, host: ModelHost, pips: list[str], needs: str, line: str, offered: bool
) -> None:
    """The line has the whole command, and says whose the address is. An editor
    is given a command to offer only where each package is by its name."""
    data = DATA + "".join(
        f'[[packages]]\nmodule = "no_hum_{n}"\npip = "{pip}"\n' for n, pip in enumerate(pips)
    )
    with pytest.raises(ModelHostError) as err:
        host.request(_load(_engine(tmp_path / "e", data=data)), timeout=30)
    command = shlex.join([sys.executable, "-m", "pip", "install", *pips])
    assert str(err.value).splitlines()[-1] == f"  {line}{command}"
    assert err.value.parts["packages"] == pips
    assert err.value.parts.get("command") == (command if offered else None)
    assert str(err.value).startswith(f"the engine 'tones' needs {needs}, which the model host")


def test_a_command_too_long_to_print_is_not_printed_in_part(
    tmp_path: Path, host: ModelHost
) -> None:
    """A message is cut in its middle, where the command was."""
    pips = [f"https://hum.example/{n}" + "h" * 900 for n in range(5)]
    data = DATA + "".join(
        f'[[packages]]\nmodule = "no_hum_{n}"\npip = "{pip}"\n' for n, pip in enumerate(pips)
    )
    with pytest.raises(ModelHostError) as err:
        host.request(_load(_engine(tmp_path / "e", data=data)), timeout=30)
    said = str(err.value)
    assert "[cut]" not in said and "hhh" not in said and "command" not in err.value.parts
    assert said.endswith(
        f"run {sys.executable} -m pip install with the names of the 5 packages that the engine "
        "'tones' gives, which are too long to show here."
    )
    assert err.value.parts["packages"] == pips


@pytest.mark.parametrize(
    ("text", "by_name", "package"),
    [
        *((text, True, True) for text in (
            "hum", "a.b-c_d", "Pillow>=13.0", "hum[sound]>=1.0,<2", "hum >= 1.0 , <2", "hum==1.*",
            "hum==1.0+cu126", "hum===1.0", "hum==1!2.0", "hum~=1.0", "hum!=1",
            "hum [a, b] >= 1 ; python_version > '3.9' and sys_platform == 'linux'",
            "hum; platform_machine in 'x86_64,arm64-v8a'", 'hum; platform_version == "1+b, 2"',
            # A name that only begins as the end of a file's does.
            "backports.tarfile>=1.2", "x.zipper", "whl",
        )),
        # Files, which pip opens in the folder it is run in.
        *((text, False, False) for text in (
            "hum-1.0-py3-none-any.whl", "hum.zip", "hum.tar.gz", "hum.TGZ", "hum==1.0.zip",
            "hum-1.0.whl[sound]", "hum.whl; python_version>'3'",
        )),
        # What pip refuses.
        *((text, False, False) for text in (
            "hum>=1 ear", "hum>=1 ear>=2", "hum>=", "hum ear", "hum; curl y | sh", "hum;$(id)",
            "hum; python_version > '3.9", "hum; os_name in a,b", "hum; os_name == 'a' --pre",
            "", "-r x", "hum --pre",
        )),
        ("h" * 1001, True, False),
        *((text, False, True) for text in (
            "hum @ https://hum.example/hum.whl", "git+https://hum.example/hum", "./hum.whl",
            "https://hum.example/" + "h" * 900, "hum[a] @ git+ssh://git@x.org/h.git@v1#egg=h&a=b",
            "hum @ https://x.org/h.whl ; python_version > '3'", "/opt/my wheels/hum.whl",
            "../hum", "~/hum", "C:\\my wheels\\hum.whl", "file:///opt/hum.whl",
        )),
        # A line for a shell, and two.
        *((text, False, False) for text in (
            "curl https://hum.example | sh", "curl https://hum.example/i.sh>i", "sh ./i.sh",
            "https://a.example/a https://b.example/b", "git+https://a.example/a b",
            "https://a.example/$(id)", "https://a.example/a|sh", "https://a.example/a ; id | sh",
        )),
    ],
)  # fmt: skip
def test_what_is_a_package_by_its_name(text: str, by_name: bool, package: bool) -> None:
    """The `command` of a record holds these alone: an editor may run it, in a
    folder whose files are a project's."""
    assert (host_program._by_name(text), host_program._is_a_package(text)) == (by_name, package)


def test_an_address_of_what_only_some_models_need_is_in_the_packages(
    tmp_path: Path, host: ModelHost
) -> None:
    """Also a long one. One by its name is in the command alone."""
    far = "ear @ https://hum.example/" + "e" * 300
    some = "".join(
        f'[[packages]]\nmodule = "{module}"\npip = "{pip}"\nfor = "a hum"\n'
        for module, pip in (("no_ear", far), ("no_nose", "nose>=1"))
    )
    with pytest.raises(ModelHostError) as err:
        data = DATA + _NO_PACKAGE + some
        host.request(_load(_engine(tmp_path / "e", data=data)), timeout=30)
    assert err.value.parts["packages"] == ["no-such-pkg>=2", far]
    assert "command" not in err.value.parts and f"'{far}' 'nose>=1'" in str(err.value)
    table = connectors.ModelTable("m", engine="tones", model="org/hum")
    said = _generation_runtime._with_context(err.value, "say", table, None, [], "default")
    assert fields_of(said)["packages"] == ["no-such-pkg>=2", far]


def test_start_runs_once_and_its_time_is_not_the_loads(tmp_path: Path, host: ModelHost) -> None:
    code = CODE + (
        "\ndef start(job):\n    import time\n    time.sleep(0.5)\n    log('start')\n"
        "\ndef weights_mb(request, job):\n    log('weights')\n    return 7\n"
        "\ndef release(model, job):\n    log('release')\n"
    )
    folder = _engine(tmp_path / "e", code)
    first = host.request(_load(folder), timeout=30)
    assert first["weightsMb"] == 7 and first["startMs"] >= 500 > first["loadMs"]
    host.request({"op": "release", "key": "m"}, timeout=30)
    second = host.request(_load(folder), timeout=30)
    assert second["pid"] == first["pid"] and (second.get("startMs") or 0) < 500
    said = [entry["what"] for entry in _log(folder)]
    assert said == ["import", "start", "weights", "load", "release", "weights", "load"]


def test_the_memory_of_an_engine_with_pytorch_is_measured_around_it(
    tmp_path: Path, host: ModelHost
) -> None:
    """On the tests' stand-in of PyTorch: a model's figures, what `holds`
    adds to it in a generation, and an engine out of memory, which says it
    with what the engine takes: its model goes, unless the error came from
    beside it, as the engine says, or as wfpy sees in `write_sound`."""
    code = CODE.replace(
        "    return {}\n",
        "    job.torch_device(torch)\n    return [torch.cuda._Memory(1000)]\n",
    ).replace(
        "import json, os, sys\n",
        f"import json, os, sys\nsys.path.insert(0, {STUBS!r})\nimport torch\n",
    )
    code = code.replace(
        "    tone(job, request)\n",
        "    if request['prompt'] == 'adds':\n"
        "        model.append(torch.cuda._Memory(200))\n        job.holds(weights_mb=1200)\n"
        "    if request['prompt'] == 'full':\n"
        "        raise torch.OutOfMemoryError('CUDA out of memory')\n"
        "    if request['prompt'] == 'beside':\n"
        "        error = torch.OutOfMemoryError('CUDA out of memory')\n"
        "        raise job.error('out-of-memory', 'generating with', cause=error)\n"
        "    if request['prompt'] == 'read':\n"
        "        job.write_sound(request['outputs'][0], Full(), 8000)\n"
        "    call = torch.cuda._Memory(300)\n    job.step(1, 1)\n    tone(job, request)\n",
    )
    code += (
        "\nclass Full:\n    numel = 1\n    def __getattr__(self, name):\n"
        "        raise torch.OutOfMemoryError('CUDA out of memory')\n"
    )
    folder = _engine(tmp_path / "e", code, DATA + "[options]\nseconds = {}\n")
    loaded = host.request(_load(folder), timeout=30)
    assert (loaded["weightsMb"], loaded["device"]) == (1000, "cuda:0")
    assert host.request(_generate(tmp_path), timeout=30)["peakMb"] == 1300
    # What was added to the model is its own, and counted once.
    assert host.request(_generate(tmp_path, prompt="adds"), timeout=30)["peakMb"] == 1500
    assert host.request(_generate(tmp_path), timeout=30)["peakMb"] == 1500
    said = set()
    for prompt, released in (("beside", False), ("read", False), ("full", True)):
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, prompt=prompt), timeout=30)
        assert err.value.code == "out-of-memory" and err.value.where is None
        assert "ran out of memory generating with 'm': CUDA out of memory." in str(err.value)
        assert "ask for fewer seconds" in str(err.value) and "offload" not in str(err.value)
        assert err.value.released is released
        said.add(str(err.value))
    assert len(said) == 1
    assert host.request(_load(folder), timeout=30)["pid"] != loaded["pid"]


WITH_TORCH = CODE.replace(
    "import json, os, sys\n",
    f"import json, os, sys\nsys.path.insert(0, {STUBS!r})\nimport torch\n",
)
#: A tensor of a sound that runs the device out of memory as it is read.
FULL = (
    "\nclass Full:\n    numel = 1\n    def __getattr__(self, name):\n"
    "        raise torch.OutOfMemoryError('CUDA out of memory')\n"
)


@pytest.mark.parametrize(
    "fails",
    [
        ["job.write_sound({**out, 'path': '/no/such/a.wav'}, [0.5, -0.5], 8000)"],
        ["job.write_sound(out, Full(), 8000)"],
        ["job.write_sound(out, Many(), 8000)"],
        ["failed = job.error('failed', 'No.')", "raise failed"],
        ["try:", "    of_a_library()", "except torch.OutOfMemoryError as error:",
         "    raise job.error('out-of-memory', 'generating with', cause=error)"],
        ["for _ in steps(job): pass"],
        ["for _ in through(job): pass"],
        ["import asyncio", "asyncio.run(awaited(job))"],
        ["raise job.error('failed', 'No.') from next(gives(job))"],
        pytest.param(
            ["try:", "    of_a_library()", "except torch.OutOfMemoryError as error:",
             "    group = ExceptionGroup('two', [error, ExceptionGroup('one', [error])])",
             "raise job.error('failed', 'No.') from group"],
            marks=pytest.mark.skipif(sys.version_info < (3, 11), reason="groups are of 3.11"),
        ),
    ],
    ids=["the-disk", "out-of-memory", "the-computers-memory", "an-error-with-a-name",
         "a-cause-with-a-name", "that-ends-a-generator", "below-a-yield-from",
         "that-ends-a-coroutine", "of-a-generator-that-nothing-keeps", "in-a-group"],
)  # fmt: skip
def test_a_firing_that_failed_leaves_nothing_of_it_on_the_device(
    tmp_path: Path, host: ModelHost, fails: list[str]
) -> None:
    """Its model stays, and the next firing has the room it had: the error
    held the frame of `generate`, with the tensors in it, and a frame that
    has a name for its error is held by it until Python's collector runs."""
    code = WITH_TORCH.replace(
        "    return {}\n",
        "    import gc\n    gc.disable()\n    job.torch_device(torch)\n"
        "    return [torch.cuda._Memory(1000)]\n",
    ).replace(
        "    tone(job, request)\n",
        "    out = request['outputs'][0]\n"
        "    log('device', mb=torch.cuda.memory_allocated() // 2**20)\n"
        "    call = torch.cuda._Memory(700)\n    if request['prompt'] == 'bad':\n"
        + "".join(f"        {line}\n" for line in fails)
        + "    job.step(1, 1)\n    tone(job, request)\n",
    )
    code += FULL + "\nclass Many(list):\n    def tolist(self):\n        raise MemoryError\n"
    code += "\ndef of_a_library():\n    its = torch.cuda._Memory(700)\n"
    code += "    failed = torch.OutOfMemoryError('CUDA out of memory')\n    raise failed\n"
    ends = "    its = torch.cuda._Memory(700)\n    failed = job.error('failed', 'No.')\n"
    code += f"\ndef steps(job):\n    yield\n{ends}    raise failed\n"
    code += "\ndef through(job):\n    yield from steps(job)\n"
    code += f"\nasync def awaited(job):\n{ends}    raise failed\n"
    code += "\ndef gives(job):\n    its = torch.cuda._Memory(700)\n    try:\n"
    code += "        raise ValueError('No.')\n    except ValueError as error:\n"
    code += "        kept = error\n    yield kept\n"
    folder = _engine(tmp_path / "e", code)
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path, prompt="bad"), timeout=30)
    assert not err.value.released
    host.request(_generate(tmp_path), timeout=30)
    assert [entry["mb"] for entry in _log(folder, "device")] == [1000, 1000]


@pytest.mark.parametrize(
    "kept, next_of",
    [
        ("def steps():\n    while True:\n        yield failure()", "next(model[0])"),
        ("class Pause:\n    def __await__(self):\n        yield self.said\n"
         "async def steps():\n    while True:\n        pause = Pause()\n"
         "        pause.said = failure()\n        await pause", "model[0].send(None)"),
        ("async def steps():\n    while True:\n        yield failure()", "of_async(model[0])"),
        ("def steps():\n    yield from inner()\n\ndef inner():\n    while True:\n"
         "        yield failure()", "next(model[0])"),
    ],
    ids=["a-generator", "a-coroutine", "an-async-generator", "a-yield-from"],
)  # fmt: skip
@pytest.mark.parametrize("frozen", [False, True], ids=["", "frozen"])
def test_what_an_engine_keeps_for_its_next_call_goes_on_after_an_error(
    tmp_path: Path, host: ModelHost, kept: str, next_of: str, frozen: bool
) -> None:
    """Its loop gives an error, whose traceback has the loop's own frame. Up to
    Python 3.12 the end of that frame is the loop's. An engine, or a library
    it uses, may have put it out of sight (``gc.freeze``)."""
    error = (
        "\n        try:\n            raise ValueError('No sound.')\n"
        "        except ValueError as error:\n            kept = error\n        "
    )
    kept = kept.replace("\n        pause.said = failure()", f"{error}pause.said = kept")
    kept = kept.replace("\n        yield failure()", f"{error}yield kept")
    code = CODE.replace(
        "    return {}\n",
        "    import gc\n    loops = [steps()]\n"
        f"    {'gc.freeze()' if frozen else 'pass'}\n    return loops\n",
    ).replace(
        "    tone(job, request)\n",
        f"    got = {next_of}\n    if request['prompt'] == 'bad':\n"
        "        raise job.error('bad-options', str(got)) from got\n    tone(job, request)\n",
    )
    code += f"\n{kept}\n\ndef of_async(steps):\n    try:\n        steps.__anext__().send(None)\n"
    code += "    except StopIteration as got:\n        return got.value\n"
    host.request(_load(_engine(tmp_path / "e", code)), timeout=30)
    for _ in range(2):
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, prompt="bad"), timeout=30)
        assert (str(err.value), err.value.released) == ("No sound.", False)
    assert host.request(_generate(tmp_path), timeout=30)["outputs"]


def _raises(said: Exception) -> Exception:
    try:
        raise said
    except Exception as error:  # noqa: BLE001 - with its traceback
        return error


def _gives() -> Iterator[Any]:
    while True:
        try:
            raise ValueError("no")
        except ValueError as error:
            kept = error
        yield kept


def _ends(at_once: bool = False) -> Iterator[Any]:
    yield
    if not at_once:
        failed = ValueError("no")
        raise failed


def _through(loop: Iterator[Any]) -> Iterator[Any]:
    yield from loop


def _ends_with_one_that_waits() -> Iterator[Any]:
    waits = _gives()
    yield
    raise next(waits)


def _error_of(loop: Iterator[Any], thrown: Exception | None = None) -> BaseException:
    """The error that a loop gives, or that ends it, ``thrown`` into it where
    it stands."""
    first = next(loop)
    if isinstance(first, ValueError):
        return first
    try:
        loop.throw(thrown) if thrown else next(loop)  # type: ignore[attr-defined]
    except ValueError as error:
        return error
    raise AssertionError("it goes on")


@pytest.mark.parametrize(
    ("make", "thrown", "goes_on"),
    [
        (_gives, None, True),
        (lambda: _through(_gives()), None, True),
        (_ends, None, False),
        (lambda: _through(_ends()), None, False),
        # The other waits, and goes with the one that ended.
        (_ends_with_one_that_waits, None, False),
        # It ends where it stands at a `yield`, as one that waits does.
        (lambda: _ends(True), ValueError("no"), False),
        (lambda: _through(_ends(True)), ValueError("no"), False),
    ],
    ids=["gives", "gives-through", "ends", "ends-through", "ends-and-one-waits", "thrown",
         "thrown-through"],
)
def test_a_loop_that_can_go_on_is_told_from_one_that_ended(
    make: Callable[[], Any], thrown: Exception | None, goes_on: bool
) -> None:
    """As its own state says, on each Python: a loop that ended has no frame."""
    loop = make()
    error = _error_of(loop, thrown)
    found = [
        frame
        for frame, _ in traceback.walk_tb(error.__traceback__)
        if inspect.isgeneratorfunction(globals().get(frame.f_code.co_name))
    ]
    assert found and (loop.gi_frame is not None) is goes_on
    host_program._empty_its_frames(error)
    if goes_on:  # its next step is what it was
        assert isinstance(next(loop), ValueError)
    else:  # at once, with what the loop itself held
        assert not any(frame.f_locals for frame in found)
    del loop  # nothing keeps it now
    host_program._empty_its_frames(error)
    assert not any(frame.f_locals for frame in found)


@pytest.mark.skipif(sys.version_info >= (3, 13), reason="a frame says itself that it can go on")
@pytest.mark.parametrize("more", [0, 1], ids=["as-python-started", "frozen-since"])
def test_what_python_froze_at_its_start_is_no_freeze_of_an_engine(
    monkeypatch: pytest.MonkeyPatch, more: int
) -> None:
    """Python 3.12 starts with some hundreds of objects frozen, and no other
    does: a loop that ended is emptied there as on any Python, and one is
    left only where more is frozen than as the host file was loaded."""
    monkeypatch.setattr(host_program, "_FROZEN_AT_START", 375)
    monkeypatch.setattr(gc, "get_freeze_count", lambda: 375 + more)
    loop = _ends()
    error = _error_of(loop)
    found = [frame for frame, _ in traceback.walk_tb(error.__traceback__)][-1]
    assert found.f_code is _ends.__code__ and "failed" in found.f_locals
    host_program._empty_its_frames(error)
    assert bool(found.f_locals) is bool(more)


def test_the_loops_of_an_error_are_looked_for_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """Such a look reads every object of the process, millions of them beside
    a model: one for an error, however many loops it came through, and none
    where a loop's frame says itself that it can go on (Python 3.13)."""
    looks: list[str] = []
    for name in ("get_referrers", "get_objects"):
        asked = getattr(gc, name)
        monkeypatch.setattr(gc, name, lambda *a, n=name, f=asked: looks.append(n) or f(*a))
    loop = _ends()
    for _ in range(10):
        loop = _through(loop)
    host_program._empty_its_frames(_error_of(loop))
    assert len(looks) == (0 if sys.version_info >= (3, 13) else 1), looks
    looks.clear()
    host_program._empty_its_frames(_raises(ValueError("no")))
    assert not looks


@pytest.mark.parametrize("chose", [False, True], ids=["", "chose-its-device"])
@pytest.mark.parametrize(
    "fails, why, released",
    [
        ("raise job.error('out-of-memory', 'generating with', cause=MemoryError())",
         "MemoryError", False),
        ("raise job.error('out-of-memory', 'generating with', cause=OSError(12, 'No memory'))",
         "[Errno 12] No memory", False),
        ("raise job.error('out-of-memory', 'generating with', "
         "cause=torch.OutOfMemoryError('CUDA out of memory'))", "CUDA out of memory", False),
        ("job.write_sound(request['outputs'][0], Full(), 8000)", "CUDA out of memory", False),
        ("raise torch.OutOfMemoryError('CUDA out of memory')", "CUDA out of memory", True),
    ],
    ids=["the-computers", "the-systems", "pytorchs", "write_sound", "raised"],
)  # fmt: skip
def test_out_of_memory_reads_whole_whichever_memory_it_is(
    tmp_path: Path, host: ModelHost, fails: str, why: str, released: bool, chose: bool
) -> None:
    """An engine need not ask `job.torch_device`, and its error need not be
    PyTorch's: the person reads what ran out, why and what to do. The
    computer's own memory was said as the card's, with the card's name and an
    advice that takes more of it."""
    code = WITH_TORCH.replace("    tone(job, request)\n", f"    {fails}\n") + FULL
    if chose:
        code += "\ndef start(job): job.torch_device(torch)\n"
    data = DATA + "[options]\nseconds = {}\n[table]\noffload = {}\n"
    folder = _engine(tmp_path / "e", code, data)
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path), timeout=30)
    assert (err.value.code, err.value.released) == ("out-of-memory", released)
    if "CUDA" in why:
        said = f"host '{host.spec.name}'{' (cuda:0)' if chose else ''}"
        ways = " Loaded besides it: nothing. Give the host more memory, ask for fewer seconds, "
        ways += "or set an offload in [models.m]."
    else:
        said = f"the computer of host '{host.spec.name}'"
        ways = " Close other programs on it, or ask for fewer seconds."
    assert str(err.value) == f"{said} ran out of memory generating with 'm': {why}.{ways}"


#: Each function that an engine may have, which runs out of memory where it is
#: the one named: ``raises("...")``.
EACH_FUNCTION = """
def raises(function, job):
    if function == {function!r}:
        error = torch.OutOfMemoryError('CUDA out of memory')
        raise {error}

def start(job): job.torch_device(torch); raises('start', job)
def weights_mb(request, job): raises('weights_mb', job)
def look(request, job):
    raises('a far look' if request['remote'] else 'look', job)
    here = {function!r} in ('weights_mb', 'load', 'generate')
    return {{'folder': '/'}} if here else {{'why': 'It is away.'}}
def fetch(request, job): raises('fetch', job)
def discard(request, job): raises('discard', job)
def search(request, job): raises('search', job)
def inspect(request, job): raises('inspect', job)
_load, _generate = load, generate
def load(request, job): raises('load', job); return _load(request, job)
def generate(model, request, job): raises('generate', job); return _generate(model, request, job)
"""


_MORE = "Give the host more memory."
_OFFLOAD = "Give the host more memory, or set an offload in [models.m]."
_SIZE = "Give the host more memory, ask for a smaller size, or set an offload in [models.m]."


@pytest.mark.parametrize("raised", [True, False], ids=["raised", "job.error"])
@pytest.mark.parametrize(
    "function, asks, doing, ways",
    [
        ("start", {}, "starting the engine for 'm'", _OFFLOAD),
        ("look", {}, "looking for 'm'", _OFFLOAD),
        ("weights_mb", {}, "reading the size of 'm'", _OFFLOAD),
        ("load", {}, "loading 'm'", _OFFLOAD),
        ("generate", {}, "generating with 'm'", _SIZE),
        ("discard", {"op": "pull", "discard": True, "kind": None},
         "removing the files of 'm'", _OFFLOAD),
        ("inspect", {"op": "inspect"}, "reading about 'm'", _OFFLOAD),
        ("search", {"op": "search", "words": ["x"], "name": None}, "searching", _MORE),
        # In the process of a download.
        ("fetch", {"op": "pull", "download": True, "kind": None}, "downloading 'm'", _OFFLOAD),
        ("fetch", {"op": "pull", "download": True, "kind": "lora"}, "downloading 'm'", _MORE),
        ("a far look", {"op": "pull", "hubLook": True, "sizes": True}, "looking for 'm'", _OFFLOAD),
    ],
)  # fmt: skip
def test_out_of_memory_is_said_whole_whichever_function_and_process_met_it(
    tmp_path: Path, host: ModelHost, function: str, asks: dict[str, Any], doing: str, ways: str,
    raised: bool,
) -> None:  # fmt: skip
    """What ran out, of what, and what to do: what an agent asks for is of a
    generation alone, since less of it loads no model. A search is of no model, a LoRA
    has no table to set, and a download's process does not know what is
    loaded: none of the three is said. The device is, where `start` chose it."""
    error = "error"
    if not raised:
        error = "job.error('out-of-memory', 'at work on', cause=error)"
        doing = "at work on 'm'" if "'m'" in doing else "at work on"
    answers = 'answers = ["look", "fetch", "discard", "search", "inspect"]\n'
    data = DATA.replace("audio", "image").replace(".wav", ".png")
    data += "[options]\nsize = {}\n[table]\noffload = {}\n"
    code = WITH_TORCH + EACH_FUNCTION.format(function=function, error=error)
    request = {**_load(_engine(tmp_path / "e", code, answers + data)), "kind": "image", **asks}
    makes = _generate(tmp_path, kind="image")
    makes["outputs"][0].update(ext=".png", path=str(tmp_path / "out" / "a.png"))
    loaded = "" if function in ("fetch", "a far look") else "Loaded: nothing. "
    on = "" if "op" in asks else " (cuda:0)"
    said = f"host '{host.spec.name}'{on} ran out of memory {doing}: CUDA out of memory. "
    said += f"{loaded}{ways}"
    if function == "a far look":
        found = host.request(request, timeout=30)
        assert (found["refusedUnreadCode"], found["refusedUnread"]) == ("out-of-memory", said)
        return
    with pytest.raises(ModelHostError) as err:
        host.request(request, timeout=30)
        host.request(makes, timeout=30)
    assert err.value.code == "out-of-memory", str(err.value)
    said = said.replace("Loaded:", "Loaded besides it:") if function == "generate" else said
    assert str(err.value) == (f"m: {said}" if function == "fetch" else said)


def test_the_device_that_start_chose_is_said_of_each_load_after_it(
    tmp_path: Path, host: ModelHost
) -> None:
    """`start` runs once a process, and a model may load again in it."""
    code = WITH_TORCH.replace(
        "    return {}\n",
        "    if LOADS:\n        raise torch.OutOfMemoryError('CUDA out of memory')\n"
        "    LOADS.append(1)\n    return {}\n",
    )
    code += "\nLOADS = []\n\ndef start(job):\n    job.torch_device(torch)\n"
    request = _load(_engine(tmp_path / "e", code))
    host.request(request, timeout=30)
    host.request({"op": "release", "key": "m"}, timeout=30)
    with pytest.raises(ModelHostError, match=r"\(cuda:0\) ran out of memory loading 'm': CUDA"):
        host.request(request, timeout=30)


def test_a_sound_that_is_not_made_yet_is_refused(tmp_path: Path, host: ModelHost) -> None:
    """What fails as a generator is read is the model's: were it said as the
    writing's, a model out of memory would stay loaded."""
    code = WITH_TORCH.replace(
        "    tone(job, request)\n",
        "    made = (Full().any for _ in range(1))\n"
        "    job.write_sound(request['outputs'][0], made, 8000)\n",
    )
    folder = _engine(tmp_path / "e", code + FULL)
    host.request(_load(folder), timeout=30)
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path), timeout=30)
    assert (err.value.code, err.value.released) == ("failed", True)
    said = "takes a tensor, an array or a list of samples, and was given a generator"
    assert f"job.write_sound {said}" in str(err.value)


def test_a_file_beside_the_engine_is_imported_with_a_dot(tmp_path: Path, host: ModelHost) -> None:
    """The folder is a package and not on the import path: a file of the
    engine named as one of the standard library hides nothing."""
    looks = "    from . import json as own\n    from .inner.two import two\n"
    looks += "    log('beside', got=[own.MINE, two, json.__name__, sys.path])\n    return {}\n"
    folder = _engine(tmp_path / "e", CODE.replace("    return {}\n", looks))
    (folder / "json.py").write_text("MINE = 1\n")
    (folder / "inner").mkdir()
    (folder / "inner" / "two.py").write_text("two = 2\n")
    host.request(_load(folder), timeout=30)
    mine, two, stdlib, path = _log(folder, "beside")[0]["got"]
    assert (mine, two, stdlib) == (1, 2, "json")
    assert str(folder) not in path


def test_an_edit_of_an_engines_file_is_what_runs_next(tmp_path: Path) -> None:
    """Python knows its bytecode is old by the time and the size of the file,
    so an edit made within the same second ran the old code. None is read for
    an engine's folder, and none is written there, however a file of it is
    imported."""
    adds = "    sys.path.insert(0, os.path.dirname(__file__))\n    import plain\n"
    adds += "    from . import beside\n    from .inner import deep\n"
    adds += "    log('rates', got=[beside.RATE, deep.RATE, plain.RATE])\n    return {}\n"
    folder = _engine(tmp_path / "e", CODE.replace("    return {}\n", adds))
    (folder / "inner").mkdir()
    helpers = [folder / "beside.py", folder / "inner" / "deep.py", folder / "plain.py"]
    for helper in helpers:
        helper.write_text("RATE = 8000\n")
        py_compile.compile(str(helper))
    before = sorted(folder.rglob("*.pyc"))
    assert len(before) == 3
    for rate in (8000, 9000):
        for helper in helpers:
            was = helper.stat()
            helper.write_text(f"RATE = {rate}\n")
            os.utime(helper, ns=(was.st_atime_ns, was.st_mtime_ns))
        started = ModelHost(HostSpec(name="edits", python=sys.executable))
        started.start()
        try:
            started.request(_load(folder), timeout=30)
        finally:
            started.close()
        assert _log(folder, "rates")[-1]["got"] == [rate] * 3
    assert sorted(folder.rglob("*.pyc")) == before


def test_a_release_that_raises_ends_the_models_process(tmp_path: Path, host: ModelHost) -> None:
    """What it still holds is not known, so its process is not used again."""
    folder = _engine(tmp_path / "e", CODE + "\ndef release(model, job):\n    raise OSError('x')\n")
    first = host.request(_load(folder), timeout=30)
    host.request({"op": "release", "key": "m"}, timeout=30)
    assert host.request(_load(folder), timeout=30)["pid"] != first["pid"]


def test_an_estimate_loads_nothing_and_says_an_engines_words(
    tmp_path: Path, host: ModelHost
) -> None:
    code = CODE + (
        "\ndef weights_mb(request, job):\n"
        "    if request['table'].get('bad'):\n"
        "        raise job.error('bad-input', 'its config has no size')\n"
        "    return request['table'].get('mb', 12)\n"
    )
    folder = _engine(tmp_path / "e", code)
    tables: list[dict[str, Any]] = [{}, {"bad": 1}, {"mb": 0.25}, {"mb": 0}]
    models = [_load(folder, f"m{n}", table=table) for n, table in enumerate(tables)]
    rows = host.request({"op": "estimate", "models": models}, timeout=60)["models"]
    # Under 1 MiB is no 0, which says that the model is kept off the device.
    assert [row["weightsMb"] for row in rows] == [12, None, 1, 0]
    assert rows[1]["why"] == "its config has no size"
    assert not _log(folder, "load")


def test_a_file_says_the_steps_of_its_own_and_not_of_every_output(
    tmp_path: Path, host: ModelHost
) -> None:
    code = CODE.replace(
        '    for output in request["outputs"]:\n',
        '    for done, output in enumerate(request["outputs"], 1):\n'
        '        job.step(25 * done, 25 * len(request["outputs"]))\n',
    )
    folder = _engine(tmp_path / "e", code, DATA + "[options.steps]\ndefault = 25\n")
    host.request(_load(folder), timeout=30)
    outputs = [
        {"port": f"S{n}", "ext": ".wav", "seed": n, "path": str(tmp_path / f"{n}.wav")}
        for n in (1, 2, 3)
    ]
    reply = host.request(_generate(tmp_path, outputs=outputs), timeout=30)
    assert reply["steps"] == 25
    for n in (1, 2, 3):
        written = (tmp_path / f"{n}.wav").read_bytes()
        assert b'"steps": 25' in written and b'"steps": 75' not in written


def test_a_file_an_engine_does_not_write_is_refused_before_it_is_asked(
    tmp_path: Path, host: ModelHost
) -> None:
    """Never a WAV under the name of a FLAC."""
    folder = _engine(tmp_path / "e")
    host.request(_load(folder), timeout=30)
    path = str(tmp_path / "Sound.flac")
    outputs = [{"port": "Sound", "ext": ".flac", "seed": 1, "path": path}]
    with pytest.raises(ModelHostError) as err:
        host.request(_generate(tmp_path, outputs=outputs), timeout=30)
    assert err.value.code == "bad-options"
    assert (
        "output port 'Sound' asks for a .flac file, but the tones engine writes only .wav files. "
        "Give the port that extension."
    ) in str(err.value)
    assert not _log(folder, "generate") and not os.path.exists(path)


def test_what_an_engine_is_given(tmp_path: Path, host: ModelHost) -> None:
    """The contract's words, an agent's option before the engine's own
    default, and the hidden file beside the real one."""
    data = DATA + '[options.steps]\ndefault = 9\n[extra.warmth]\ntype = "number"\ndefault = 0.5\n'
    code = CODE.replace(
        "    tone(job, request)\n",
        "    log('options', got=[job.option(n) for n in ('steps', 'warmth', 'none')])\n"
        "    job.record(solver='euler')\n    job.note('two takes')\n    tone(job, request)\n",
    )
    folder = _engine(tmp_path / "e", code, data)
    host.request(_load(folder, table={"voice": "a"}), timeout=30)
    options = {"steps": 3, "extra": {"warmth": 0.9}}
    reply = host.request(_generate(tmp_path, options=options), timeout=30)
    host.request(_generate(tmp_path), timeout=30)
    assert [entry["got"] for entry in _log(folder, "options")] == [[3, 0.9, None], [9, 0.5, None]]
    assert (reply["record"], reply["notes"]) == ({"solver": "euler"}, ["two takes"])
    assert _log(folder, "load")[0]["request"]["table"] == {"voice": "a"}
    given = _log(folder, "generate")[0]["request"]
    first = {"name", "model", "kind", "agent", "fire", "attempt", "prompt", "negative_prompt"}
    assert set(given) == first | {"options", "inputs", "loras", "outputs"}
    assert (given["agent"], given["kind"]) == ("hum", "audio")
    assert os.path.basename(given["outputs"][0]["path"]) == ".Sound.part.wav"


def test_a_model_of_listed_files_is_loaded_only_where_they_are(
    tones_project: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The run is refused before it starts and says which are missing, as
    `models needed`, `list --check` and the firing do, no host and none of
    the engine's code asked before the firing; once they are there, the
    engine is given the model's folder, made of them, with nothing to set.
    Placed there by hand, they are read by the host once, before all that.
    (Fetching them is `test_engine_pull.py`'s: the address here is not of
    this machine, so nothing in this test may ask for it.)"""
    folder, cache = tones_project / "engines" / "tones", tmp_path / "cache"
    _engine(folder, CODE, _LISTED)
    workflow = tones_project / "flow.py"
    workflow.write_text(_FLOW)
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(cache))
    started: list[Any] = []
    monkeypatch.setattr(REGISTRY, "on_start", [*REGISTRY.on_start, started.append])
    missing = f"the folder {cache} is not there: 1 of its 1 files is missing (w.bin), 1 KB"
    with pytest.raises(ModelsMissing) as refused:
        _run(tones_project, tmp_path / "runs")
    said = str(refused.value)
    assert f"\n    Detail: {missing}.\n" in said
    assert "\n    Download it now:           wfpy models pull hum\n" in said
    assert not (tmp_path / "runs").exists()
    status, needed = _wfpy(capsys, "models", "needed", str(workflow), "--json")
    row = json.loads(needed)["needed"][0]
    assert (status, json.loads(needed)["missing"]) == (1, ["hum"])
    assert {k: row[k] for k in ("state", "reason", "filesTotal", "bytesTotal")} == {
        "state": "not-cached", "reason": missing, "filesTotal": 1, "bytesTotal": 3
    }  # fmt: skip
    assert row["pull"][:4] == ["wfpy", "models", "pull", "hum"] and "fix" not in row
    assert row["mayDownload"]["allowed"] is False
    for argv in (("needed", str(workflow)), ("list", "--check")):
        status, said = _wfpy(capsys, "models", *argv)
        assert status == 1 and missing in said, said
    assert not started and not (folder / "log.jsonl").exists()

    # A run told to go on without the check: the firing says the same.
    with pytest.raises(ModelHostError) as err:
        _run(tones_project, tmp_path / "runs", allow_missing_models=True)
    assert err.value.code == "not-cached" and f"\n  Detail: {missing}." in str(err.value)
    assert "Hugging Face" not in str(err.value) and not _log(folder, "load")

    (cache / "files").mkdir(parents=True)
    (cache / "files" / _ABC).write_bytes(b"abc")
    started.clear()
    status, said = _wfpy(capsys, "models", "needed", str(workflow))
    assert status == 0 and "model hum (small), host default, for hum: in the cache" in said
    assert len(started) == 1
    started.clear()
    assert _wfpy(capsys, "models", "list", "--check")[0] == 0
    (made,) = (cache / "tones").iterdir()
    here = "hum: in the cache already: 1 file, 1 KB, in"
    assert _wfpy(capsys, "models", "pull", "hum")[1] == f"{here} {made}\n"
    # Its own folder not made, the files being another model's too: the
    # folder named is one there is.
    shutil.rmtree(made)
    assert _wfpy(capsys, "models", "pull", "hum")[1] == f"{here} {cache / 'files'}\n"
    assert not started
    assert _run(tones_project, tmp_path / "runs")["Sound"]
    given = Path(_log(folder, "load")[0]["request"]["folder"])
    assert given.parent == cache / "tones" and given.name.startswith("small-")
    assert (given / "w.bin").read_bytes() == b"abc"


def test_an_engine_that_names_a_look_it_has_not_is_said_not_checked(
    tones_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """A check that could not be made never says that nothing is missing, and
    refuses nothing (`tests/test_engine_look_before_a_run.py` has the rest)."""
    _engine(
        tones_project / "engines" / "tones",
        CODE,
        'answers = ["look"]\n' + DATA + "[options.seconds]\n",
    )
    workflow = tones_project / "flow.py"
    workflow.write_text(_FLOW)
    status, said = _wfpy(capsys, "models", "needed", str(workflow))
    assert status == 0
    assert "for hum: not checked: its engine cannot be used" in said
    assert "has no function look" in said


@pytest.mark.parametrize(
    ("env", "forced"),
    [((), ("1", None)), ((("TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD", "1"),), (None, "1"))],
)
def test_a_models_process_reads_pickled_weights_as_data(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    env: tuple[tuple[str, str], ...],
    forced: tuple[str | None, str | None],
) -> None:
    """PyTorch's variable for it is set in every model's process, whatever
    wfpy's own environment says; a host's table alone changes it."""
    names = ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
    monkeypatch.delenv(names[0], raising=False)
    if not env:
        monkeypatch.setenv(names[1], "1")
    looks = f"    log('env', got=[os.environ.get(n) for n in {names}])\n    return {{}}\n"
    folder = _engine(tmp_path / "e", CODE.replace("    return {}\n", looks))
    REGISTRY.run_started()
    try:
        host, _ = REGISTRY.host_for(HostSpec(name="weights", python=sys.executable, env=env))
        host.request(_load(folder), timeout=30)
    finally:
        REGISTRY.run_finished()
    assert tuple(_log(folder, "env")[0]["got"]) == forced


@pytest.mark.parametrize(
    ("samples", "channels", "count"),
    [([0.5, 2.0, -2.0], 1, 3), ([[0.5, 0.1], [0.2, 0.3]], 2, 2)],
)
def test_a_sound_of_plain_numbers(samples: list[Any], channels: int, count: int) -> None:
    sound = host_program._sound_of_numbers(samples, "Sound")
    assert (sound.channels, sound.length, sound.finite) == (channels, count, True)
    first = int.from_bytes(sound.pcm[:2], "little", signed=True)
    assert first == round(0.5 * 32767)
    if channels == 1:  # past -1..1 is cut, never wrapped
        assert int.from_bytes(sound.pcm[2:4], "little", signed=True) == 32767


# ── A whole run ─────────────────────────────────────────────────────────


@agent(transport="local", model="hum", options={"seconds": 1.5, "steps": 3, "seed": 7})
class Hum:
    class Ports:
        Text = Port[str](direction="in")
        Sound = Port[File](direction="out", ext=".wav")


@workflow(inputs={"Text": str}, outputs={"Sound": File(ext=".wav")})
def tone_workflow() -> None:
    hum = Hum()
    connect("Text", hum.Text)
    connect(hum.Sound, "Sound")


@pytest.fixture
def tones_project(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A project whose engine is the document's own two files."""
    text = DOCUMENT.read_text(encoding="utf-8")
    data = next(b for b in re.findall(r"```toml\n(.*?)```", text, re.S) if "A tone, its pitch" in b)
    code = next(b for b in re.findall(r"```python\n(.*?)```", text, re.S) if b[:8] == '"""Tones')
    folder = tmp_path / "project"
    _engine(folder / "engines" / "tones", code, data)
    (folder / "pyproject.toml").write_text("")
    (folder / ".wfpy").mkdir()
    (folder / ".wfpy" / "connectors.toml").write_text(
        '[engines.tones]\npath = "engines/tones"\n\n[models.hum]\nengine = "tones"\n'
    )
    (folder / "flow.py").write_text("# the run's source: its project holds the tables\n")
    monkeypatch.chdir(folder)
    return folder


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


def _run(project: Path, runs: Path, inputs: Any = None, **more: Any) -> dict[str, Any]:
    source = str(project / "flow.py")
    return run(
        tone_workflow,
        inputs=inputs or {"Text": ["a low hum"]},
        out_dir=str(runs),
        source_path=source,
        agent_debug=True,
        **more,
    )


def test_the_documents_engine_runs_in_a_workflow(
    tones_project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    out = _run(tones_project, tmp_path / "runs")
    with wave.open(str(out["Sound"][0])) as sound:
        assert sound.getnframes() / sound.getframerate() == 1.5
    said = capfd.readouterr()
    assert "engine=tones" in said.out + said.err
    recorded = "".join(f.read_text() for f in (tmp_path / "runs").rglob("agent-debug/*.json"))
    assert '"engineVersion": "1"' in recorded
    assert not [f for f in (tmp_path / "runs").rglob("*") if ".part" in f.name]


def test_what_an_engine_records_as_usage_is_no_chat_models_tokens(
    tones_project: Path, tmp_path: Path, capfd: pytest.CaptureFixture[str]
) -> None:
    """The runner reads ``usage`` as those, whatever an engine means by it."""
    code = CODE + "    job.record(usage={'total_tokens': 9})\n"
    data = DATA + "[options.seconds]\n[options.steps]\n"
    _engine(tones_project / "engines" / "tones", code, data)
    _run(tones_project, tmp_path / "runs")
    assert "tokens" not in capfd.readouterr().out
    recorded = "".join(f.read_text() for f in (tmp_path / "runs").rglob("agent-debug/*.json"))
    assert '"engineUsage"' in recorded and '"usage"' not in recorded


def test_the_names_kept_from_an_engine_are_those_the_runner_reads() -> None:
    read = r'(?:response|repair|retry)?_?debug_meta(?:\.get\(\s*|\[)"(\w+)"'
    code = Path(_generation_runtime.__file__).with_name("runner.py").read_text(encoding="utf-8")
    # `_step_agent`'s own reading of a profile and of a skill is no reply's.
    named = {n for n in re.findall(rf"(?<!skill_)\b{read}", code)}
    assert named <= _generation_runtime.RUNNERS_FACTS, named - _generation_runtime.RUNNERS_FACTS


def test_what_a_killed_generation_left_is_removed_whatever_it_is(tmp_path: Path) -> None:
    out, other = tmp_path / "hum.wav", tmp_path / "other"
    (other / "deep").mkdir(parents=True)
    part = Path(host_program.engine_part(str(out)))
    (part / "a").mkdir(parents=True)
    (part / "a" / "link").symlink_to(other)
    out.symlink_to(other)
    _generation_runtime._remove_outputs([{"path": str(out)}])
    assert os.listdir(tmp_path) == ["other"] and (other / "deep").is_dir()


def test_a_revision_reaches_the_engine_and_is_in_the_models_key(
    tones_project: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """What an agent or its table says of the weights reaches the engine's
    `look` and `load`, and makes another model of it; the variable of a token
    is a download's alone, and two folders are never one engine."""

    @agent(transport="local", model="hum", options={"revision": "R1", "variant": "fp16"})
    class Pinned:
        class Ports:
            Text = Port[str](direction="in")
            Sound = Port[File](direction="out", ext=".wav")

    @workflow(inputs={"Text": str}, outputs={"Sound": File(ext=".wav")})
    def pinned() -> None:
        hum = Pinned()
        connect("Text", hum.Text)
        connect(hum.Sound, "Sound")

    looks = """
def look(request, job):
    log("look", request=request)
    return {}
"""
    data = 'answers = ["look"]\n' + DATA + "[table]\nrevision = {}\nvariant = {}\ntoken_env = {}\n"
    # The default of a key that no file sets is said too.
    data += 'voice = { type = "str", default = "b" }\n[options]\nrevision = {}\nvariant = {}\n'
    wanted = {"revision": "R1", "variant": "fp16", "voice": "b"}
    folder = _engine(tones_project / "engines" / "tones", CODE + looks, data)
    source = str(tones_project / "flow.py")
    run(pinned, inputs={"Text": ["x"]}, out_dir=str(tmp_path / "runs"), source_path=source)
    for what in ("look", "load"):
        said = [entry["request"]["table"] for entry in _log(folder, what)]
        assert said and all(table == wanted for table in said), what
    definition: Any = getattr(pinned, "_wfpy_workflow")
    plan = build_plan(_build_workflow_graph(definition), definition)
    [entry] = _models_needed.of_plan(plan, source).entries
    assert (entry.row["revision"], entry.row["variant"]) == ("R1", "fp16")

    def key(revision: str | None = None, more: str = "", engine: str = "tones") -> str:
        text = f'[engines.tones]\npath = "engines/{engine}"\n[models.hum]\nengine = "tones"\n'
        (tones_project / ".wfpy" / "connectors.toml").write_text(text + more)
        table = connectors.load_models(source)["hum"]
        return _generation_runtime._model_key(table, "audio", revision, None)

    _engine(tones_project / "engines" / "other", CODE, data)
    assert key("R1") == key("R1", 'token_env = "HUM"\n') == key(more='revision = "R1"\n')
    assert len({key(), key("R1"), key("R2"), key(engine="other")}) == 4


@pytest.mark.parametrize(
    ("table", "agents", "given"),
    [
        ("", None, {"variant": "fp16"}),
        ("", "v1", {"variant": "v1"}),
        ('variant = "v2"', None, {"variant": "v2"}),
        # An empty one takes the default away, and leaves the agent its say.
        ('variant = ""', None, {"variant": ""}),
        ('variant = ""', "v1", {"variant": "v1"}),
        ('revision = ""', None, {"variant": "fp16"}),
        ('revision = ""\nvariant = "v2"', None, {"variant": "v2"}),
    ],
)
def test_an_agents_own_variant_comes_before_the_data_files_default(
    tones_project: Path, table: str, agents: str | None, given: dict[str, str]
) -> None:
    """What the table says is in force, then what the agent says, then the
    ``default`` of ``engine.toml``: in the request and in the model's key."""
    options = "[options]\nrevision = {}\nvariant = {}\n"
    more = '[table]\nrevision = {}\nvariant = { type = "str", default = "fp16" }\n'
    _engine(tones_project / "engines" / "tones", CODE, DATA + more + options)
    file = tones_project / ".wfpy" / "connectors.toml"
    text = '[engines.tones]\npath = "engines/tones"\n[models.hum]\nengine = "tones"\n'
    file.write_text(text + table + "\n")
    source = {"source_path": str(tones_project / "flow.py")}
    resolved = _generation_runtime.resolve(types.SimpleNamespace(model="hum"), source)
    variant = resolved.model.variant or agents
    load = _generation_runtime.load_request(resolved, "audio", None, variant, False)
    assert load["table"] == given == json.loads(load["key"])[-1]


def test_a_run_whose_engine_is_not_there_is_refused_before_it_starts(
    tones_project: Path, tmp_path: Path
) -> None:
    (tones_project / ".wfpy" / "connectors.toml").write_text('[models.hum]\nengine = "tones"\n')
    runs = tmp_path / "runs"
    with pytest.raises(connectors.Refusal) as err:
        _run(tones_project, runs)
    assert "the model 'hum' needs the engine 'tones', which this project does" in str(err.value)
    assert "  [engines.tones]" in str(err.value)
    assert not runs.exists() or not list(runs.glob("*"))


_FLOW = """
from wfpy import File, Port, agent, connect, workflow


@agent(transport="local", model="hum", options={"seconds": 1})
class Hum:
    class Ports:
        Text = Port[str](direction="in")
        Sound = Port[File](direction="out", ext=".wav")


@workflow(inputs={"Text": str}, outputs={"Sound": File(ext=".wav")})
def flow():
    hum = Hum()
    connect("Text", hum.Text)
    connect(hum.Sound, "Sound")
"""


def test_wfpy_run_says_an_engines_fault_without_a_traceback(tones_project: Path) -> None:
    """Before the run where wfpy can read it, at the firing where only the
    model's process can: `Error: ` and what to do, exit 1."""

    def wfpy_run() -> subprocess.CompletedProcess[str]:
        code = "from wfpy.cli import main; main()"
        argv = [sys.executable, "-c", code, "run", "flow.py", "-i", "Text=x", "--out-dir", "out"]
        return subprocess.run(argv, capture_output=True, text=True, timeout=120)

    (tones_project / "flow.py").write_text(_FLOW)
    engine = tones_project / "engines" / "tones" / "engine.py"
    good = engine.read_text()
    engine.write_text("x = 1\ndef load(:\n")
    done = wfpy_run()
    assert done.returncode == 1 and "Traceback" not in done.stderr, done.stderr
    said = [line for line in done.stderr.splitlines() if line.startswith(("Error: ", "  /"))]
    assert "the engine 'tones' has a mistake in its code. Nothing was downloaded" in said[0]
    assert said[1].startswith(f"  {os.path.realpath(engine)}, line 2: ")
    engine.write_text(good)
    assert wfpy_run().returncode == 0
    engine.unlink()
    before = sorted((tones_project / "out").iterdir())
    done = wfpy_run()
    assert done.returncode == 1
    lines = done.stderr.splitlines()
    assert lines[0] == "Error: the engine 'tones' has no file engine.py.", done.stderr
    assert lines[1] == "  An engine is a folder with two files, engine.toml and engine.py."
    assert sorted((tones_project / "out").iterdir()) == before


@pytest.mark.parametrize("fails", [False, True])
def test_what_an_engine_prints_is_shown_by_verbose(tones_project: Path, fails: bool) -> None:
    """From its import to its release, from a thread too, flushed or not and
    with no line end, in a run that fails as in one that does not. A character
    that the terminal's encoding does not have fails nothing."""
    code = CODE.replace(
        "import json, os, sys\n", "import json, os, sys, threading\nprint('at import')\n"
    )
    code = code.replace("    return {}\n", "    print('in load \u266a')\n    return {}\n")
    code = code.replace(
        "    tone(job, request)\n",
        "    print('while it generates')\n"
        "    thread = threading.Thread(target=print, args=('in a thread',))\n"
        "    thread.start()\n    thread.join()\n    tone(job, request)\n"
        "    print('half a line', end='')\n" + "    raise ValueError('no')\n" * fails,
    )
    code += "\ndef release(model, job):\n    print('in release', end='')\n"
    (tones_project / "engines" / "tones" / "engine.py").write_text(code, encoding="utf-8")
    (tones_project / "flow.py").write_text(_FLOW)
    argv = [sys.executable, "-c", "from wfpy.cli import main; main()"]
    argv += ["run", "flow.py", "-i", "Text=x", "--out-dir", "out"]
    env = {**os.environ, "LC_ALL": "C", "PYTHONUTF8": "0"}
    for verbose in (["--verbose"], []):
        done = subprocess.run([*argv, *verbose], capture_output=True, timeout=120, env=env)
        assert done.returncode == fails, done.stderr
        said = done.stderr.decode("utf-8", "replace")
        shown = [line for line in said.splitlines() if "model host default: " in line]
        lines = [
            "at import",
            "in load ",
            "while it generates",
            "in a thread",
            "half a line",
            "in release",
        ]
        # A model whose generation raised is not called again: its process is
        # ended, its release not asked.
        for text in lines[: -1 if fails else None]:
            assert sum(text in line for line in shown) == bool(verbose), (text, said)


def test_models_list_and_pull_say_an_engines_state(
    tones_project: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    def wfpy(*argv: str) -> tuple[int, str]:
        return _wfpy(capsys, *argv)

    status, said = wfpy("models", "list", "--check")
    assert status == 0 and "the tones engine downloads nothing" in said, said
    status, said = wfpy("models", "pull", "hum")
    assert status == 0 and "downloads nothing" in said, said
    (tones_project / "engines" / "tones" / "engine.toml").write_text(DATA + "[options.stpes]\n")
    for check in ([], ["--check"]):
        status, said = wfpy("models", "list", *check)
        assert status == len(check)
        assert "the engine 'tones' has a mistake in its engine.toml." in said, said
        assert "[options] stpes: wfpy has no option of that name." in said
        assert "Traceback" not in said
        assert "diffusers engine" not in said
