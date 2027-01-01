"""What wfpy and the diffusers engine each read of the Hugging Face cache.

The engine takes nothing of wfpy but its ``job``, and wfpy asks no engine
whether the cache has anything of a model whose token it holds back
(`wfpy._model_host.never_fetched`). So the few facts of the cache's layout are
written twice, and both are held here to one answer over the same caches."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from diffusers_engine import code as engine
from wfpy import _model_host as wfpys

MODEL = "org/vega"
ONE, TWO = "a" * 40, "b" * 40


def _snapshot(repo: Path, commit: str, *files: str) -> None:
    for name in ("model_index.json", *files):
        file = repo / "snapshots" / commit / name
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text("{}")
    (repo / "refs").mkdir(exist_ok=True)
    (repo / "refs" / "main").write_text(commit)
    (repo / "blobs").mkdir(exist_ok=True)


def _nothing(repo: Path) -> None:
    repo.parent.mkdir(parents=True)


def _index(repo: Path) -> None:
    _snapshot(repo, ONE)


def _two_indexes(repo: Path) -> None:
    _snapshot(repo, ONE)
    _snapshot(repo, TWO)


def _half(repo: Path) -> None:
    _snapshot(repo, ONE, "unet/config.json")
    (repo / "blobs" / "c0ffee.12ab.incomplete").write_bytes(b"w" * 10)


def _half_of_the_second(repo: Path) -> None:
    _snapshot(repo, ONE, "unet/config.json", "unet/weights.safetensors")
    _snapshot(repo, TWO)


def _a_note(repo: Path) -> None:
    """A download of wfpy's that was stopped once the hub had said its plan."""
    _snapshot(repo, ONE)
    partial = repo / "blobs" / "c0ffee.wfpy-partial"
    partial.write_bytes(b"w" * 10)
    note = {"files": [["unet/weights.safetensors", 20]], "partials": [partial.name]}
    (repo / "wfpy-pull.0123456789abcdef.json").write_text(json.dumps(note))


def _no_snapshot(repo: Path) -> None:
    (repo / "blobs").mkdir(parents=True)


#: The caches, and what each says of a model that was never fetched: "" where
#: something of it is here.
CACHES: dict[str, tuple[Callable[[Path], None], str]] = {
    "no-folder": (_nothing, "the cache has no folder of it ("),
    "the-index-alone": (_index, "the cache holds only its model_index.json"),
    "two-revisions-of-the-index": (_two_indexes, "the cache holds only its model_index.json"),
    "half-fetched": (_half, ""),
    "two-revisions-one-with-files": (_half_of_the_second, ""),
    "a-note-with-partials": (_a_note, ""),
    "blobs-alone": (_no_snapshot, ""),
}

#: Where the cache is, by the variables that move it.
PLACES: dict[str, tuple[Callable[[Path], dict[str, str]], str]] = {
    "HF_HOME": (lambda base: {"HF_HOME": str(base / "hf")}, "hf/hub"),
    "HF_HUB_CACHE": (
        lambda base: {"HF_HUB_CACHE": str(base / "models"), "HF_HOME": str(base / "hf")},
        "models",
    ),
    "the-default": (lambda base: {}, "home/.cache/huggingface/hub"),
}


class _AskedTheLibrary(Exception):
    pass


def _engines_look(monkeypatch: pytest.MonkeyPatch) -> str:
    """Why the engine's look says that the model is not here, by the standard
    library alone; "" where it asks its library."""

    def libraries(job: Any) -> Any:
        raise _AskedTheLibrary

    monkeypatch.setattr(engine, "_libraries", libraries)
    asked = {
        "name": "m", "model": MODEL, "kind": "image", "what": "model", "table": {}, "asks": [],
        "loras": [], "folder": None, "token": None, "remote": False, "loading": False,
    }  # fmt: skip
    try:
        return str(engine.look(asked, SimpleNamespace(host={"name": "default"}))["why"])
    except _AskedTheLibrary:
        return ""


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("cache", CACHES)
def test_both_say_the_same_of_a_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, cache: str, place: str
) -> None:
    variables, where = PLACES[place]
    for name in ("HF_HOME", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "XDG_CACHE_HOME"):
        monkeypatch.delenv(name, raising=False)
    env = {"HOME": str(tmp_path / "home"), **variables(tmp_path)}
    for name, value in env.items():
        monkeypatch.setenv(name, value)
    folder = str(tmp_path / where)
    assert wfpys.hub_cache_of(env) == engine.hub_cache_of(env) == folder
    repo = tmp_path / where / "models--org--vega"
    assert wfpys._repo_folder(folder, MODEL) == engine._repo_folder(folder, MODEL) == str(repo)
    make, says = CACHES[cache]
    make(repo)
    said = wfpys.never_fetched(folder, MODEL)
    assert said.startswith(says) and bool(said) is bool(says), said
    assert _engines_look(monkeypatch) == said


@pytest.mark.parametrize(
    "env",
    [
        {"XDG_CACHE_HOME": "/x"},
        {"HF_HOME": "~/hf"},
        {"HF_HOME": "$D/hf", "D": "/d"},
        {"HUGGINGFACE_HUB_CACHE": "/old"},
        {"HUGGINGFACE_HUB_CACHE": "/old", "HF_HUB_CACHE": "/c"},
        {"HF_HUB_CACHE": "${UNSET}/c"},
        {"HF_HOME": ""},
    ],
)
def test_both_find_the_cache_by_one_rule(env: dict[str, str]) -> None:
    """The rule itself is `test_models_needed.test_the_hubs_cache_is_found_by_its_own_rule`."""
    given = {"HOME": "/h", **env}
    assert wfpys.hub_cache_of(given) == engine.hub_cache_of(given)


def test_both_name_the_same_files() -> None:
    """The unfinished files that the host removes, and the words of a look
    that says no more, which wfpy leaves out of its own sentence."""
    for name in ("HUB_PARTIALS", "PULL_NOTE", "NOT_IN_CACHE"):
        assert getattr(wfpys, name) == getattr(engine, name), name
