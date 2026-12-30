"""An engine's own look (`look` of its `engine.py`, docs/proposals/engines.md)
as its host asks it: for a check before a run (a ``pull`` that downloads
nothing) and for a load, its answer held to one shape, in the same words.

The engines are a few lines each, and none imports a library."""

from __future__ import annotations

import os
import sys
import time
import types
from pathlib import Path
from typing import Any, Iterator

import pytest

from test_engine_door import _ABC, _LISTED, CODE, DATA, _engine, _load, _log
from wfpy import _engines, _model_host, _models_needed, _ready_notes
from wfpy._model_host_client import REGISTRY, HostSpec, ModelHost, ModelHostError

_LOOKS = 'answers = ["look"]\n' + DATA


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("WFPY_MODEL_CACHE", str(tmp_path / "cache"))


@pytest.fixture
def host() -> Iterator[ModelHost]:
    REGISTRY.run_started()
    try:
        found, _ = REGISTRY.host_for(HostSpec(name="look", python=sys.executable))
        yield found
    finally:
        REGISTRY.run_finished()


def _that(tmp_path: Path, *does: str) -> Path:
    """An engine whose look notes its request, then does ``does``."""
    body = "".join(f"    {line}\n" for line in ("log('look', request=request)", *does))
    return _engine(tmp_path / "e", f"{CODE}\ndef look(request, job):\n{body}", _LOOKS)


def _check(folder: Path, /, **more: Any) -> dict[str, Any]:
    """The question of a check before a run, of the model `_load` loads."""
    return {**_load(folder), "op": "pull", "download": False, **more}


#: The reply of a check, but for what a row says of its own.
_HERE = {"cached": True, "path": None, "files": 0, "bytes": 0, "downloaded": False}
_TWO = [{"agent": "a", "inputs": ["text"], "options": {}}, {"agent": "b", "inputs": []}]


@pytest.mark.parametrize(
    ("answer", "says"),
    [
        ("{}", {}),
        ("{'folder': None, 'files': [], 'unfinished': None, 'refusals': []}", {}),
        (
            "{'folder': '/m', 'files': ['/m/a', '/m/b']}",
            {"path": "/m", "files": 2, "restsOn": ["/m/a", "/m/b"]},
        ),
        ("{'folder': 'm'}", {"path": os.path.abspath("m")}),
        # As many as a note holds, of names that no line of the protocol has room
        # for; one more is said to be here, and asked again each time.
        (
            "{'files': ['/' + 'é' * 200 + str(n) for n in range(5_000)]}",
            {"files": 5_000, "restsOn": [f"/{'é' * 200}{n}" for n in range(5_000)]},
        ),
        ("{'files': ['/' + 'd/' * 2_047] * 3}", {"files": 3, "restsOn": ["/" + "d/" * 2_047] * 3}),
        ("{'files': ['/m'] * 5_001}", {"files": 5_001}),
        (
            "{'why': 'not in\\x1b[31m the cache', 'unfinished': {'bytes': 3, 'of': 9}}",
            {
                "cached": False,
                "reason": "not in\\x1b[31m the cache",
                "unfinished": {"bytesHave": 3, "bytesTotal": 9},
            },
        ),
        (
            "{'why': 'half', 'unfinished': {'bytes': 3, 'of': 9, 'files': 1, 'of_files': 4,"
            " 'no_size': 0, 'kept_files': 2, 'kept_bytes': 5, 'since': 'today'}}",
            {
                "cached": False,
                "reason": "half",
                "unfinished": {
                    "bytesHave": 3, "bytesTotal": 9, "filesHave": 1, "filesTotal": 4,
                    "sizesUnknown": 0, "partialsKept": 2, "bytesKept": 5, "startedAt": "today",
                },
            },
        ),
        ("{'unknown': 'the hub is away'}", {"cached": False, "unknown": "the hub is away"}),
        (
            "{'folder': '/m', 'refusals': [{'kind': 'size', 'agent': 'b', 'reason': 'Too big.',"
            " 'fix': 'Cut\\nit.', 'code': 'bad-options', 'facts': {'side': 32, 'of': job}}, {}]}",
            {
                "path": "/m",
                "refusals": [
                    {
                        "kind": "size",
                        "agent": "b",
                        "reason": "Too big.",
                        "fix": "Cut\n  it.",
                        "code": "bad-options",
                        "facts": {"side": 32},
                    },
                    {
                        "reason": "The engine 'tones' does not take this model, and does not say "
                        "why."
                    },
                ],
            },
        ),
    ],
)
def test_a_check_says_what_the_look_said(
    tmp_path: Path, host: ModelHost, answer: str, says: dict[str, Any]
) -> None:
    folder = _that(tmp_path, f"return {answer}")
    began = time.time()
    reply = host.request(_check(folder, asks=_TWO), timeout=30)
    # When its look began: a file that changed after it is not what it read.
    if reply["cached"]:
        assert began <= reply.pop("lookedAt") <= time.time()
    assert {k: v for k, v in reply.items() if k not in ("id", "ok")} == {**_HERE, **says}
    assert not _log(folder, "load")


@pytest.mark.parametrize(
    ("more", "given"),
    [
        ({}, {"what": "model", "model": "m", "folder": None, "asks": []}),
        ({"asks": _TWO}, {"asks": _TWO, "kind": "audio"}),
        (
            {"folder": "/noted", "answered": [{"inputs": ["text"]}]},
            {"model": "m", "folder": "/noted", "answered": [{"inputs": ["text"]}]},
        ),
        ({"model": "/mine"}, {"model": "/mine", "folder": "/mine"}),
        ({"table": {"voice": "x"}, "tokenEnv": "T"}, {"table": {"voice": "x"}, "token": "T"}),
        (
            {"kind": "lora", "name": "ink", "model": "o/ink", "weightName": "w", "revision": "r"},
            {"what": "lora", "name": "ink", "model": "o/ink", "weight_name": "w", "revision": "r",
             "folder": None},
        ),
    ],
)  # fmt: skip
def test_a_look_is_given_what_the_contract_says(
    tmp_path: Path, host: ModelHost, more: dict[str, Any], given: dict[str, Any]
) -> None:
    folder = _that(tmp_path, "return {}")
    host.request(_check(folder, **more), timeout=30)
    [entry] = _log(folder, "look")
    request = entry["request"]
    assert {key: request[key] for key in given} == given
    assert request["remote"] is False


def test_the_files_a_download_wrote_last_are_old_enough_to_note(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download ends as it writes its last file, and a file as young as the
    look is not noted: the look after a download waits that long, or a model
    just pulled is asked for again, in a process of its own, at the next
    check. Here nothing passes between the file and the look but the wait."""
    folder = _that(tmp_path, "return {}")
    engine, weights = _model_host.FolderEngine(str(folder)), tmp_path / "weights"
    monkeypatch.setattr(engine, "_fetch", lambda *_: weights.write_bytes(b"w"))
    here, not_here = {"files": [str(weights)]}, {"why": "not in the cache"}
    monkeypatch.setattr(engine, "_call", lambda *_: here if weights.exists() else not_here)
    request = _check(folder, download=True)
    request["engine"]["answers"] = ["look", "fetch"]
    job: Any = types.SimpleNamespace(
        host=None, cancel=_model_host.Request("1", "pull"), send=lambda *_, **__: None
    )
    reply = engine.pull(request, job)
    assert (reply["downloaded"], reply["files"]) == (True, 1)
    environ = {"XDG_CACHE_HOME": str(tmp_path / "notes")}
    asked, since = _ready_notes.Question("model", "engine"), reply["lookedAt"] - _model_host.CLOCK_S
    assert _ready_notes.write(asked, here, [], [], environ, since)


def test_a_loras_file_is_said(tmp_path: Path, host: ModelHost) -> None:
    folder = _that(tmp_path, "return {'file': '/l/ink.safetensors', 'files': ['/l/main']}")
    reply = host.request(_check(folder, kind="lora"), timeout=30)
    assert (reply["path"], reply["restsOn"]) == ("/l/ink.safetensors", ["/l/main"])


@pytest.mark.parametrize(
    ("answer", "takes"),
    [
        ("{'files': '/m/a'}", "Its files must be a list of whole paths."),
        ("{'files': ['m/a']}", "Its files must be a list of whole paths."),
        ("{'files': [3]}", "Its files must be a list of whole paths."),
        ("{'files': ['/m', '']}", "Its files must be a list of whole paths."),
        ("{'files': ['/' + 'm' * 4_096]}", "Its files must be a list of whole paths."),
        ("{'file': 3}", "Its file must be a path."),
        ("{'folder': ''}", "Its folder must be a path."),
        ("{'folder': '/m' * 25_000_000}", "Its folder must be a path."),
        # Each of these was once "it is here".
        ("None", "It must return a dict."),
        ("{'whyy': 'the weights are gone'}", "An answer of look has no 'whyy': it has folder, fi"),
        ("{'here': True}", "An answer of look has no 'here': it has folder, file, files, why, un"),
        ("{None: 1}", "An answer of look has no 'None': it has"),
        ("{'why': ''}", "Its why must be a text that says what is missing."),
        ("{'why': ' \\n'}", "Its why must be a text that says what is missing."),
        ("{'why': None}", "Its why must be a text that says what is missing."),
        ("{'why': False, 'folder': '/m'}", "It must say one thing: the model is here (folder, f"),
        ("{'unknown': ''}", "Its unknown must be a text that says why look cannot tell."),
        ("{'why': 'no', 'files': ['/m']}", "It must say one thing: the model is here"),
        ("{'why': 'no', 'unknown': 'no'}", "It must say one thing: the model is here"),
        ("{'unfinished': {'bytes': 1, 'of': 2}}", "An answer with unfinished must say why too."),
        ("{'why': 'no', 'unfinished': {'bytes': 1, 'of': 2, 'x': 1}}", "Its unfinished has no 'x'"),
        ("{'why': 'no', 'unfinished': {'bytes': 1, 'of': 2, 'files': -1}}", "The rest are whole"),
        ("{'why': 'no', 'unfinished': {'bytes': 1, 'of': 2, 'since': 3}}", "Its since must be"),
        ("{'why': 'no', 'unfinished': 7}", "Its unfinished must be a dict with bytes and of,"),
        ("{'why': 'no', 'unfinished': {'bytes': 1}}", "Its unfinished must be a dict with bytes"),
        ("{'to_fetch': {'files': 1}}", "An answer with to_fetch must say why too."),
        ("{'why': 'no', 'to_fetch': 7}", "Its to_fetch must be a dict with files and bytes,"),
        ("{'why': 'no', 'to_fetch': {'files': -1}}", "Its to_fetch must be a dict with files"),
        ("{'why': 'no', 'to_fetch': {'bytes': 1 << 63}}", "Its to_fetch must be a dict with files"),
        ("{'why': 'no', 'to_fetch': {'size': 1}}", "Its to_fetch has no 'size': it has files,"),
        ("{'partials': {'folder': '/m'}}", "An answer with partials must say why too."),
        ("{'why': 'no', 'partials': '/m'}", "Its partials must be a dict."),
        ("{'why': 'no', 'partials': {'removes': '*.a'}}", "Its partials has no 'removes': it has"),
        ("{'files': ['/m'], 'partials': {}}", "It must say one thing: the model is here"),
        ("{'refusals': [{'agent': 'c'}]}", "A refusal of it is about the agent 'c', which was"),
        ("{'refusals': [{'facts': [1]}]}", "The facts of a refusal must be a dict."),
        ("{'refusals': [{'reasn': 'No.'}]}", "A refusal has no 'reasn': it has kind, agent, reas"),
        ("{'refusals': 'no'}", "Its refusals must be a list of dicts."),
        ("['here']", "It must return a dict."),
    ],
)
def test_an_answer_of_another_shape_is_said_by_a_check_and_a_load(
    tmp_path: Path, host: ModelHost, answer: str, takes: str
) -> None:
    folder = _that(tmp_path, f"return {answer}")
    said = []
    for message in (_check(folder, asks=_TWO), _load(folder, asks=_TWO)):
        with pytest.raises(ModelHostError) as err:
            host.request(message, timeout=30)
        said.append(str(err.value))
    assert said[0] == said[1] and len(said[0]) < 500
    # What is wrong first, then what it was.
    start = "the engine 'tones' failed: wfpy cannot use what its look returned. "
    assert said[0].startswith(start + takes) and "\n  Detail: look returned " in said[0]
    assert not _log(folder, "load")


def test_a_process_whose_look_raised_is_not_used_again(tmp_path: Path, host: ModelHost) -> None:
    folder = _that(
        tmp_path,
        "if request['asks']: raise job.error('bad-options', 'no such voice')",
        "if len(open(LOG).readlines()) == 2: return {}['x']",
        "return {}",
    )
    with pytest.raises(ModelHostError, match="the engine 'tones' failed: KeyError: 'x'"):
        host.request(_check(folder), timeout=30)
    # A refusal in the engine's words is no fault: its process stays, warm for
    # the load.
    with pytest.raises(ModelHostError, match="no such voice"):
        host.request(_check(folder, asks=_TWO), timeout=30)
    host.request(_load(folder), timeout=30)
    first, second, third = [entry["pid"] for entry in _log(folder, "look")]
    assert first != second == third == _log(folder, "load")[0]["pid"]


def test_a_load_goes_on_where_the_look_cannot_tell(tmp_path: Path, host: ModelHost) -> None:
    folder = _that(tmp_path, "return {'unknown': 'the hub is away'}")
    host.request(_load(folder), timeout=30)
    assert _log(folder, "load")


@pytest.mark.parametrize(
    ("refusal", "line", "parts"),
    [
        (
            {"reason": "Too long.", "fix": "Ask for 30 s."},
            "Too long. Ask for 30 s.",
            {"reason": "Too long.", "fix": "Ask for 30 s."},
        ),
        ({"reason": "Too long."}, "Too long.", {"reason": "Too long."}),
        # A sentence of the engine's own is the whole of it.
        ({"message": "No.", "reason": "Too long.", "fix": "Less."}, "No.", {}),
    ],
)
def test_a_refusal_at_a_load_is_in_a_line_and_in_fields(
    tmp_path: Path, host: ModelHost, refusal: dict[str, str], line: str, parts: dict[str, str]
) -> None:
    folder = _that(tmp_path, f"return {{'refusals': [{refusal!r}]}}")
    with pytest.raises(ModelHostError) as err:
        host.request(_load(folder), timeout=30)
    assert (str(err.value), err.value.code, err.value.parts) == (line, "bad-options", parts)
    assert err.value.looked


def test_a_load_says_that_its_look_said_it(tmp_path: Path, host: ModelHost) -> None:
    """And of an error of another function of the engine's it does not."""
    code = (
        f"{CODE}\ndef look(request, job):\n"
        "    return {'why': 'gone'} if request['name'] == 'gone' else {}\n\n"
        "def load(request, job):\n    raise job.error('not-cached', 'half of it is gone')\n"
    )
    folder = _engine(tmp_path / "e", code, _LOOKS)
    for name, looked in (("gone", True), ("other", False)):
        with pytest.raises(ModelHostError) as err:
            host.request({**_load(folder), "name": name}, timeout=30)
        assert (err.value.code, err.value.looked) == ("not-cached", looked)


def test_a_check_of_files_the_engine_lists_runs_none_of_its_code(
    tmp_path: Path, host: ModelHost
) -> None:
    """The host answers it from the list, whether or not the engine looks for
    its other models itself. The look comes at the load, with their folder."""
    code = f"{CODE}\ndef look(request, job):\n    log('look', request=request)\n    return {{}}\n"
    folder = _engine(tmp_path / "e", code, 'answers = ["look"]\n' + _LISTED)
    about = _engines.read("tones", folder).host_said("small")
    asked = _check(folder, model="small", engine=about, asks=_TWO)
    reply = host.request(asked, timeout=30)
    assert (reply["cached"], reply["reason"]) == (
        False,
        f"the folder {tmp_path / 'cache'} is not there: 1 of its 1 files is missing (w.bin), 1 KB",
    )
    placed = tmp_path / "cache" / "files" / _ABC
    placed.parent.mkdir(parents=True)
    placed.write_bytes(b"abc")
    assert host.request(asked, timeout=30)["cached"] is True
    assert _log(folder) == []
    host.request({**asked, "op": "load"}, timeout=30)
    [entry] = _log(folder, "look")
    assert (Path(entry["request"]["folder"]) / "w.bin").read_bytes() == b"abc"


def test_an_engine_with_no_look_has_nothing_to_look_for(tmp_path: Path, host: ModelHost) -> None:
    folder = _engine(tmp_path / "e")
    reply = host.request(_check(folder), timeout=30)
    assert {k: v for k, v in reply.items() if k not in ("id", "ok")} == _HERE


def test_a_look_that_cannot_tell_refuses_nothing() -> None:
    said = _models_needed.asked(lambda: {"cached": False, "unknown": "the hub is away"})
    assert (said["state"], said["cached"], said["reason"]) == ("unchecked", None, "the hub is away")
