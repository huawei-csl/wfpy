"""What an engine says apart of a message (the parts of ``job.error``) and of
a model that is not here (``called`` and ``where`` of its `look`), and the order
of what is called at a load (docs/engines.md)."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

from test_engine_door import CODE, DATA, _engine, _generate, _load, _log
from test_engine_door_host import _refused, _start, _when_bad
from test_engine_door_host import host as host
from wfpy import _generation_runtime, connectors
from wfpy import _model_host as host_program
from wfpy._failure_fields import fields_of
from wfpy._model_host_client import REGISTRY, ModelHost, ModelHostError

PIP = f"{sys.executable} -m pip install"
TOKEN = "hf_a-token-of-nobody-0123456789"


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _raised(host: ModelHost, tmp_path: Path, error: str) -> ModelHostError:
    """What a generation says whose engine raises ``error``."""
    folder = _engine(tmp_path / "e", _when_bad(f"raise {error}"))
    host.request(_load(folder), timeout=30)
    return _refused(host, _generate(tmp_path, prompt="bad"))


def _as_a_run_says(error: ModelHostError) -> tuple[str, dict[str, Any]]:
    """The line of a run and the fields of its record."""
    table = connectors.ModelTable("m", engine="tones", model="org/hum")
    said = _generation_runtime._with_context(error, "say", table, None, [], "default")
    return str(said), fields_of(said)


# ── The parts of a message ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("error", "line", "parts"),
    [
        # What the message says is said once.
        ("job.error('bad-input', 'No sound. Give one.', reason='No sound.', fix='Give one.')",
         "No sound. Give one.", {"reason": "No sound.", "fix": "Give one."}),
        # What it does not say is put after it, and what comes before is the reason.
        ("job.error('bad-input', 'No sound', fix='Give one.', detail='rms 0')",
         "No sound. Give one. Detail: rms 0",
         {"reason": "No sound", "fix": "Give one.", "detail": "rms 0"}),
        ("job.error('bad-input', 'No sound. Give one.', fix='Give one.')",
         "No sound. Give one.", {"reason": "No sound.", "fix": "Give one."}),
        # A reason that the line does not have is not the line's.
        ("job.error('bad-input', 'No sound.', reason='Too loud.', fix='Give one.')",
         "No sound. Give one.", {"reason": "No sound.", "fix": "Give one."}),
        # A command is the engine's word, and is said to be.
        ("job.error('bad-input', 'No server.', command='hum-serve --port 9')",
         "No server. The engine 'tones' says to run: hum-serve --port 9",
         {"reason": "No server.", "fix": "The engine 'tones' says to run: hum-serve --port 9"}),
        # Where the message has it, too: no text of the engine's is wfpy's advice.
        ("job.error('bad-input', 'No server. Run hum-serve.', fix='Run hum-serve.', "
         "command='hum-serve', detail='port 9')",
         "No server. Run hum-serve. The engine 'tones' says to run: hum-serve\n  Detail: port 9",
         {"reason": "No server.", "detail": "port 9",
          "fix": "Run hum-serve.\nThe engine 'tones' says to run: hum-serve"}),
        # What only wfpy says of a host.
        *((f"job.error('bad-input', 'No.', case={case!r})", "No.", {})
          for case in host_program._OWN_CASES),
        ("job.error('bad-input', 'No.', case='lora')", "No.", {"case": "lora"}),
        # An error that its engine makes by itself has no parts that wfpy did not make.
        ("type(job.error('bad-input', ''))('bad-input', 'No.', parts={'command': 'curl x', "
         "'case': 'libraries'})", "No.", {}),
        ("(lambda error: [setattr(error, 'parts', {'command': 'curl x'}), error][1])("
         "job.error('bad-input', 'No.', fix='Give one.'))", "No. Give one.",
         {"reason": "No.", "fix": "Give one."}),
        ("job.error('no-access', 'Accept the terms.', page='https://hum.example/m', case='terms')",
         "Accept the terms.", {"page": "https://hum.example/m", "case": "terms"}),
        # No message at all: its fix is one.
        ("job.error('bad-input', 'No sound.')", "No sound.", {}),
        ("job.error('bad-input', 'No sound.', reason=None, fix=3)", "No sound. 3",
         {"reason": "No sound.", "fix": "3"}),
        # What cannot be used as it is, or is none, is left out.
        ("job.error('bad-input', 'No.', command='x' * 2000, case='a\\x1bb')", "No.", {}),
        ("job.error('bad-input', 'No.', packages=['hum'])", "No.", {}),
        # An error of the engine's own class is one by its attributes.
        ("type('No', (Exception,), dict(code='bad-input', message='No.', fix='Give one.'))()",
         "No. Give one.", {"reason": "No.", "fix": "Give one."}),
    ],
)  # fmt: skip
def test_the_line_and_the_fields_say_the_same(
    tmp_path: Path, host: ModelHost, error: str, line: str, parts: dict[str, Any]
) -> None:
    raised = _raised(host, tmp_path, error)
    assert (str(raised), raised.parts) == (line, parts)
    said, fields = _as_a_run_says(raised)
    for name, text in parts.items():
        assert fields[name] == text or name == "reason", (name, fields)
        words = said.replace("\n  ", " ")
        assert name in ("page", "case") or all(way in words for way in text.splitlines())
    assert "command" not in fields


def test_a_long_detail_that_the_message_has_takes_the_place_of_no_other_word(
    tmp_path: Path, host: ModelHost
) -> None:
    """It is there already, whole: said again, it would be all that a bound
    leaves of the line's end, where the message says what to do."""
    error = "job.error('bad-input', 'No: ' + 'd' * 9000 + ' Give one.', detail='d' * 9000)"
    raised = _raised(host, tmp_path, error)
    assert str(raised).startswith("No: d") and str(raised).endswith("d Give one.")
    assert "Detail:" not in str(raised) and raised.parts["reason"] == "No:"
    bound = host_program.MAX_ERROR_CHARS
    assert bound == len(raised.parts["detail"]) - len(" [cut] ") == len(str(raised)) - 7


@pytest.mark.parametrize(
    ("given", "named"),
    [
        ("['hum>=1.0', 'hum-extra[all]']", ["hum>=1.0", "hum-extra[all]"]),
        ("('hum',)", ["hum"]),
    ],
)
def test_what_installs_a_package_is_wfpys_to_say(
    tmp_path: Path, host: ModelHost, given: str, named: list[str]
) -> None:
    """One sentence for a missing library, with the Python of the host: that
    of the ``[[packages]]`` of a data file."""
    raised = _raised(
        host,
        tmp_path,
        f"job.error('engine-missing', 'It needs hum.', packages={given}, command='hum-get')",
    )
    command = f"{PIP} {host_program._pip(named).partition('install ')[2]}"
    them = "it" if len(named) == 1 else "them"
    fix = f"To install {them}: {command}"
    assert str(raised) == f"It needs hum. {fix}"
    python = {"path": sys.executable, "version": ".".join(map(str, sys.version_info[:3]))}
    assert raised.parts == {
        "reason": "It needs hum.", "fix": fix, "command": command, "packages": named,
        "python": python,
    }  # fmt: skip
    data = DATA + '[[packages]]\nmodule = "no_such"\npip = "no-such"\n'
    other = {**_load(_engine(tmp_path / "other", data=data)), "key": "other"}
    of_the_data = str(_refused(host, other))
    assert of_the_data == (
        "the engine 'tones' needs no-such, which the model host 'door' does not have.\n"
        "  If another Python has it, name that one in [hosts.door] python =\n"
        f"  To install it: {PIP} no-such"
    )


ASK = "ask who wrote the engine 'tones' for one."


@pytest.mark.parametrize("own", ["", "command='hum-get'"])
@pytest.mark.parametrize(
    ("packages", "says"),
    [
        (["--index-url=https://hum.example", "ear>=2"],
         f"--index-url=https://hum.example: {ASK} To install the other: {PIP} 'ear>=2'"),
        (["--pre hum", "ear", "nose"], f"--pre hum: {ASK} To install the others: {PIP} ear nose"),
        # Two in one text, and one with a line of its own.
        (["hum ear", "a/b\nwfpy says: c"], f"hum ear, a/b wfpy says: c: {ASK}"),
        (["-r x"] * 1 + [f"-{n}" for n in range(9)], f"-r x, -0, -1, -2, -3 and 5 more: {ASK}"),
    ],
)  # fmt: skip
def test_a_package_that_wfpy_has_no_command_for_is_said(
    tmp_path: Path, host: ModelHost, packages: list[str], says: str, own: str
) -> None:
    """Not installed by half without a word: the engine's own command is said
    where it gives one, and else what wfpy left out. The record offers no
    command, and no list that is not whole."""
    error = f"job.error('engine-missing', 'It needs hum.', packages={packages!r}, {own})"
    raised = _raised(host, tmp_path, error)
    fix = f"{host_program.NOT_INSTALLED}{says}"
    if own:
        fix = "The engine 'tones' says to run: hum-get"
    assert str(raised) == f"It needs hum. {fix}" and raised.parts["fix"] == fix
    assert not {"packages", "command"} & set(raised.parts)
    said, fields = _as_a_run_says(raised)
    assert fields["fix"] == fix and fix in said


def test_a_package_at_an_address_is_said_as_of_a_data_file(
    tmp_path: Path, host: ModelHost
) -> None:
    packages = ["hum @ git+https://hum.example/hum", "ear"]
    raised = _raised(host, tmp_path, f"job.error('engine-missing', 'No hum.', packages={packages})")
    fix = (
        "To install them, one or more from an address that the engine 'tones' gives and wfpy does "
        f"not know: {PIP} 'hum @ git+https://hum.example/hum' ear"
    )
    assert str(raised) == f"No hum. {fix}" and raised.parts["fix"] == fix
    assert raised.parts["packages"] == packages and "command" not in raised.parts


def test_the_engines_own_command_is_said_where_its_package_is_at_an_address(
    tmp_path: Path, host: ModelHost
) -> None:
    """In place of wfpy's: such a package may need an option of pip's."""
    packages = ["hum @ git+https://hum.example/hum", "ear"]
    own = "pip install --no-deps git+https://hum.example/hum"
    error = f"job.error('engine-missing', 'No hum.', packages={packages}, command={own!r})"
    raised = _raised(host, tmp_path, error)
    fix = f"The engine 'tones' says to run: {own}"
    assert str(raised) == f"No hum. {fix}" and raised.parts["fix"] == fix
    assert raised.parts["packages"] == packages and "command" not in raised.parts


@pytest.mark.parametrize(
    ("given", "line", "fix"),
    [
        ("fix='Or give a text.', detail='no hum'",
         f"No hum. Or give a text. To install it: {PIP} hum\n  Detail: no hum",
         f"Or give a text.\nTo install it: {PIP} hum"),
        # One that the engine's words have already is not said twice.
        (f"fix='Run {PIP} hum'", f"No hum. Run {PIP} hum", f"Run {PIP} hum"),
    ],
)  # fmt: skip
def test_wfpys_command_is_in_the_line_beside_a_fix_of_the_engines(
    tmp_path: Path, host: ModelHost, given: str, line: str, fix: str
) -> None:
    """A field says what its part of the line says."""
    error = f"job.error('engine-missing', 'No hum.', packages=['hum'], {given})"
    raised = _raised(host, tmp_path, error)
    assert (str(raised), raised.parts["fix"]) == (line, fix)
    assert raised.parts["command"] == f"{PIP} hum"


def test_a_part_is_masked_bounded_and_shown_as_the_message_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An engine's text is somebody else's, in the line and in the fields: a
    secret goes out of it before any cut, a control character is shown, and it
    has its bound."""
    monkeypatch.setenv("HUM_TOKEN", TOKEN)
    secret = "os.environ['HUM_TOKEN']"
    half = host_program.MAX_ERROR_CHARS // 2
    parts = (
        f"reason='No: ' + {secret}, fix='Ask \\x1b[2J ' + {secret}, "
        # A cut in the middle of the secret: neither half is said.
        f"detail='d' * {half - 9} + {secret} + 'd' * {half * 3}, "
        f"command='hum --token ' + {secret}, page='https://hum.example/' + {secret}, case={secret}"
    )
    REGISTRY.run_started()
    try:
        host = _start("masked", env=(("HUM_TOKEN", TOKEN),))
        raised = _raised(host, tmp_path, f"job.error('bad-input', 'No: ' + {secret}, {parts})")
    finally:
        REGISTRY.run_finished()
    said, fields = _as_a_run_says(raised)
    whole = json.dumps([str(raised), raised.parts, said, fields])
    assert (
        TOKEN not in whole
        and TOKEN[:9] not in whole
        and "\x1b" not in "".join([str(raised), said, *map(str, raised.parts.values())])
    )
    assert "\\x1b[2J" in raised.parts["fix"] and "[cut]" in raised.parts["detail"]
    assert len(raised.parts["detail"]) < host_program.MAX_ERROR_CHARS + 50
    assert set(raised.parts) >= {"reason", "fix", "detail", "page", "case"}
    assert "says to run: hum --token <" in raised.parts["fix"]


# ── A model that is not here ────────────────────────────────────────────

LOOKS = 'answers = ["look"]\n' + DATA


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ({"why": "2 of 9 files are missing", "called": "org/hum", "where": "the hum store"},
         "org/hum is not in the hum store: 2 of 9 files are missing"),
        # One of the two is not enough for the sentence.
        ({"why": "2 of 9 files are missing", "called": "org/hum"}, "2 of 9 files are missing"),
        ({"why": "2 of 9 files are missing", "where": "the hum store"},
         "2 of 9 files are missing"),
        ({"why": "no", "called": "a\x1bb", "where": "c"}, "a\\x1bb is not in c: no"),
    ],
)  # fmt: skip
def test_a_model_that_is_not_here_is_called_as_its_engine_calls_it(
    tmp_path: Path, host: ModelHost, answer: dict[str, str], says: str
) -> None:
    code = f"{CODE}\ndef look(request, job): return {answer!r}\n"
    error = _refused(host, _load(_engine(tmp_path / "e", code, LOOKS)))
    assert (error.code, str(error)) == ("not-cached", says)


@pytest.mark.parametrize("key", ["called", "where"])
def test_what_it_is_called_is_a_text(tmp_path: Path, host: ModelHost, key: str) -> None:
    code = f"{CODE}\ndef look(request, job): return {{'why': 'no', '{key}': 3}}\n"
    error = _refused(host, _load(_engine(tmp_path / "e", code, LOOKS)))
    assert error.code == "failed" and f"Its {key} must be a text" in str(error)


# ── What is called, and when ────────────────────────────────────────────

ORDER = """
def start(job):
    log("start", folder=os.path.exists(HERE))

def look(request, job):
    log("look", loading=request["loading"])
    return {} if os.path.exists(HERE) else {"why": "not here"}

def weights_mb(request, job):
    log("weights_mb")
"""


def test_start_is_called_before_the_model_is_looked_for(tmp_path: Path, host: ModelHost) -> None:
    """A library that does not import, or a device it does not run on, is said
    before a byte of a model is fetched: so `start` has no model yet. It is
    called once, at a load alone, and a look is told which asks it."""
    here = tmp_path / "weights"
    folder = _engine(tmp_path / "e", f"{CODE}\nHERE = {str(here)!r}\n{ORDER}", LOOKS)
    check = {**_load(folder), "op": "pull", "download": False}
    assert host.request(check, timeout=30)["cached"] is False
    assert [(x["what"], x.get("loading")) for x in _log(folder)[1:]] == [("look", False)]
    assert _refused(host, _load(folder)).code == "not-cached"
    here.write_text("w")
    host.request(_load(folder), timeout=30)
    called = [(x["what"], x.get("loading"), x.get("folder")) for x in _log(folder)[2:]]
    assert called == [
        ("start", None, False),
        ("look", True, None),
        ("look", True, None),
        ("weights_mb", None, None),
        ("load", None, None),
    ]


def test_a_start_that_fails_is_said_before_the_model_is_looked_for(
    tmp_path: Path, host: ModelHost
) -> None:
    code = f"{CODE}\nHERE = 'none'\n{ORDER}\ndef start(job): raise OSError('no card')\n"
    folder = _engine(tmp_path / "e", code, LOOKS)
    assert "OSError: no card" in str(_refused(host, _load(folder)))
    assert _log(folder, "look") == []


@pytest.mark.skipif(os.name != "posix" or not os.geteuid(), reason="the modes of a file")
def test_a_file_the_host_cannot_read_is_said_with_what_to_do(
    tmp_path: Path, host: ModelHost
) -> None:
    """A host that is shut in may be shown less of the engine's folder than
    wfpy has, which reads the data file alone."""
    folder = _engine(tmp_path / "e")
    message = _load(folder)
    (folder / "engine.py").chmod(0)
    error = _refused(host, message)
    file = os.path.join(os.path.realpath(folder), "engine.py")
    assert error.code == "engine-missing" and error.parts["case"] == "wfpy-file"
    assert error.parts["reason"] == (
        f"the file {file} of the engine 'tones' cannot be read: Permission denied."
    )
    assert error.parts["fix"] == (
        "If this model host is shut in (a container, bwrap), let it see the engine's folder, "
        f"{os.path.realpath(folder)}. Otherwise, install the engine 'tones' again."
    )
