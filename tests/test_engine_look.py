"""An engine's own look (`look` of its `engine.py`, docs/proposals/engines.md)
as its host asks it: for a check before a run (a ``pull`` that downloads
nothing) and for a load, its answer held to one shape, in the same words.

The engines are a few lines each, and none imports a library."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any, Iterator

import pytest

from test_engine_door import _ABC, _LISTED, CODE, DATA, _engine, _load, _log
from wfpy import _engines, _models_needed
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
        ("{}", {"restsOn": []}),
        ("None", {"restsOn": []}),
        (
            "{'folder': '/m', 'files': ['/m/a', '/m/b']}",
            {"path": "/m", "files": 2, "restsOn": ["/m/a", "/m/b"]},
        ),
        ("{'folder': 'm'}", {"path": os.path.abspath("m"), "restsOn": []}),
        # More than a note holds: said to be here, and asked again each time.
        ("{'files': ['/m'] * 5_001}", {"files": 5_001, "restsOn": []}),
        (
            "{'why': 'not in\\x1b[31m the cache', 'unfinished': {'bytes': 3, 'of': 9, 'x': 1}}",
            {
                "cached": False,
                "reason": "not in\\x1b[31m the cache",
                "unfinished": {"bytesHave": 3, "bytesTotal": 9},
            },
        ),
        ("{'unknown': 'the hub is away'}", {"cached": False, "unknown": "the hub is away"}),
        (
            "{'folder': '/m', 'refusals': [{'kind': 'size', 'agent': 'b', 'reason': 'Too big.',"
            " 'fix': 'Cut\\nit.', 'code': 'bad-options', 'facts': {'side': 32, 'of': job},"
            " 'mine': 1}, {}]}",
            {
                "path": "/m",
                "restsOn": [],
                "refusals": [
                    {
                        "kind": "size",
                        "agent": "b",
                        "reason": "Too big.",
                        "fix": "Cut\n  it.",
                        "code": "bad-options",
                        "facts": {"side": 32},
                    },
                    {"reason": "the engine 'tones' does not take this model, and does not say why"},
                ],
            },
        ),
    ],
)
def test_a_check_says_what_the_look_said(
    tmp_path: Path, host: ModelHost, answer: str, says: dict[str, Any]
) -> None:
    folder = _that(tmp_path, f"return {answer}")
    reply = host.request(_check(folder, asks=_TWO), timeout=30)
    assert {k: v for k, v in reply.items() if k not in ("id", "ok")} == {**_HERE, **says}
    assert not _log(folder, "load")


@pytest.mark.parametrize(
    ("more", "given"),
    [
        ({}, {"what": "model", "model": "m", "folder": None, "asks": []}),
        ({"asks": _TWO}, {"asks": _TWO, "kind": "audio"}),
        ({"folder": "/noted"}, {"model": "m", "folder": "/noted"}),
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
        ("{'file': 3}", "Its file must be a path."),
        ("{'why': 'no', 'unfinished': 7}", "Its unfinished must be a dict with bytes and of,"),
        ("{'why': 'no', 'unfinished': {'bytes': 1}}", "Its unfinished must be a dict with bytes"),
        ("{'refusals': [{'agent': 'c'}]}", "A refusal of it is about the agent 'c', which was"),
        ("{'refusals': [{'facts': [1]}]}", "The facts of a refusal must be a dict."),
        ("['here']", "It must return a dict, and its refusals must be a list of dicts."),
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
    assert said[0] == said[1]
    assert said[0].startswith("the engine 'tones' failed: look returned ") and takes in said[0]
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
        "1 of its 1 files is missing (w.bin), 1 KB",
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
