"""An engine's ``search`` and ``inspect`` (docs/proposals/engines.md), asked of
a model host as `wfpy models search` and `inspect` ask the driver's: what each
is given, what an answer must be, and what a download would fetch, which its
``look`` says."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pytest

from test_engine_door import CODE, DATA, _engine, _log
from test_engine_door_host import _load
from test_engine_look import host as host
from wfpy._model_host_client import ModelHost, ModelHostError

pytestmark = pytest.mark.skipif(os.name != "posix", reason="processes of POSIX")

_CODE = """

def look(request, job):
    log("look", request=request)
    if not request["remote"]:
        return {"why": "no"}
    return {"why": "no", "to_fetch": {"files": 3, "bytes": 7}}

def fetch(request, job):
    log("fetch")

def search(request, job):
    log("search", request=request)
    return ANSWER

def inspect(request, job):
    log("inspect", request=request)
    return ANSWER
"""


def _that(
    tmp_path: Path, answer: str, answers: str = '"look", "fetch", "search", "inspect"'
) -> Path:
    code = CODE + _CODE.replace("ANSWER", answer)
    return _engine(tmp_path / "e", code, f"answers = [{answers}]\n{DATA}")


def _ask(host: ModelHost, folder: Path, op: str, **more: Any) -> dict[str, Any]:
    reply = host.request({**_load(folder), "op": op, **more}, timeout=60)
    return {key: value for key, value in reply.items() if key not in ("id", "ok")}


def test_a_search_is_given_its_words_and_answers_in_its_own(
    tmp_path: Path, host: ModelHost
) -> None:
    folder = _that(tmp_path, "{'models': [{'model': 'low', 'of': None}]}")
    asked = {"words": ["low", "hum"], "task": "hum", "limit": 3}
    found = _ask(host, folder, "search", **asked, tokenEnv="T")
    assert found == {"models": [{"model": "low", "of": None}]}
    [entry] = _log(folder, "search")
    assert entry["request"] == {**asked, "token": "T"}
    assert not _log(folder, "look") and not _log(folder, "load")


@pytest.mark.parametrize("prefers", [True, False])
def test_an_inspect_is_given_the_table_and_the_look_says_what_a_pull_fetches(
    tmp_path: Path, host: ModelHost, prefers: bool
) -> None:
    folder = _that(tmp_path, "{'kind': 'audio', 'revision': 'c0ffee', 'variant': None}")
    table = {"revision": "main", "variant": "fp16"}
    found = _ask(host, folder, "inspect", table=table, preferVariant=prefers, tokenEnv="HOME")
    assert found == {
        "kind": "audio", "revision": "c0ffee", "variant": None,
        "toFetch": {"files": 3, "bytes": 7},
    }  # fmt: skip
    [entry] = _log(folder, "inspect")
    request = entry["request"]
    assert (request["table"], request["prefer_variant"], request["token"]) == (
        table,
        prefers,
        "HOME",
    )
    # Of the revision and the variant it answered, in the download process; nothing is fetched.
    [look] = _log(folder, "look")
    asked = look["request"]
    assert (asked["remote"], asked["sizes"], asked["table"]) == (
        True,
        True,
        {"revision": "c0ffee"},
    )
    assert not _log(folder, "fetch")


def test_what_a_refused_model_would_fetch_is_not_asked(tmp_path: Path, host: ModelHost) -> None:
    folder = _that(tmp_path, "{'checks': {'verdict': 'refused'}}")
    assert _ask(host, folder, "inspect") == {"checks": {"verdict": "refused"}}
    assert not _log(folder, "look")


@pytest.mark.parametrize("op", ["search", "inspect"])
@pytest.mark.parametrize("answer", ["None", "['low']", "{'x': job}", "{'x': b'y'}"])
def test_an_answer_of_another_shape_is_said(
    tmp_path: Path, host: ModelHost, op: str, answer: str
) -> None:
    with pytest.raises(ModelHostError, match=f"wfpy cannot use what its {op} returned"):
        _ask(host, _that(tmp_path, answer), op)


@pytest.mark.parametrize("op", ["search", "inspect"])
def test_an_engine_without_the_function_says_so(tmp_path: Path, host: ModelHost, op: str) -> None:
    folder = _that(tmp_path, "{}", '"look"')
    with pytest.raises(ModelHostError, match=f"the engine 'tones' has no {op}"):
        _ask(host, folder, op)
    assert not _log(folder, op)
