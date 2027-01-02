"""What a workflow needs that is not on this machine, asked before a run
(``wfpy models needed``, and ``run()`` before it starts), offline on the
stand-in hub of ``test_generation_diffusers`` (docs/model-downloads.md,
"What a workflow needs").

A model an agent names is a dependency of the workflow, as an import is:
one that is not in its host's cache and that the run may not download
refuses the run before its folder is made, in words that say the command
that fetches it, rather than failing its first firing minutes in.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import sys
import textwrap
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

import diffusers_engine
import test_generation_diffusers as diffusers_tests
from test_generation_diffusers import (
    _child_env,
    _children_within,
    _cli,
    _flow,
    _gone_within,
    _illustrator,
    _lora,
    _project,
    _publish,
    _publish_lora,
    _run,
)
from wfpy import _models_needed, connect, workflow
from wfpy._model_host_client import REGISTRY, ModelHostError
from wfpy._models_needed import ModelsMissing
from wfpy._validation_runtime import told_to_the_person

driver = diffusers_engine.code

pytestmark = pytest.mark.skipif(os.name != "posix", reason="a virtual environment's bin/python")

# The stand-ins' interpreters and the checks that no host is left, as the
# diffusers tests have them.
stub_python = diffusers_tests.stub_python
bare_python = diffusers_tests.bare_python
_no_model_host_left = diffusers_tests._no_model_host_left
_no_host_interpreter_from_the_tester = diffusers_tests._no_host_interpreter_from_the_tester
_user_connectors_file = diffusers_tests._user_connectors_file

TABLES = (
    '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    '[models.absent]\nmodel = "org/absent"\nvariant = "fp16"\n'
    '[loras.style]\nmodel = "org/style"\nweight_name = "pytorch_lora_weights.safetensors"\n'
)

#: A workflow file of the project: ``paint`` on vega with a LoRA, and a
#: nested workflow whose ``paint`` names a model not in the cache; a fake
#: model fetches nothing, and a model on a host no table declares is read
#: by no check (``unread``).
FLOW = textwrap.dedent(
    """
    from wfpy import File, Port, action, agent, connect, guard, task, workflow


    @task
    class Subject:
        _i: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._i < 1)
        def emit(self) -> str:
            self._i += 1
            return "a lighthouse"


    def painter(model, **kwargs):
        @agent(prompt="{in.Subject}", transport="local", model=model, **kwargs)
        class Paint:
            class Ports:
                Subject = Port[str](direction="in")
                Image = Port[File](direction="out", ext=".png")

        return Paint


    Vega = painter("vega", options={"loras": {"style": 1}})
    Absent = painter("absent")
    Fake = painter("fake")
    Elsewhere = painter("elsewhere")


    @workflow(inputs={"Subject": str}, outputs={"Image": File})
    def inner():
        paint = Absent()
        connect("Subject", paint.Subject)
        connect(paint.Image, "Image")


    @workflow(outputs={"A": File, "B": File, "C": File})
    def flow():
        s = Subject()
        paint, nested, fake = Vega(), inner(), Fake()
        for node in (paint, nested, fake):
            connect(s.Out, node.Subject)
        connect(paint.Image, "A")
        connect(nested.Image, "B")
        connect(fake.Image, "C")
    """
)

#: ``FLOW`` with an agent on a model of a host no table declares.
FLOW_ELSEWHERE = (
    FLOW.replace('"C": File}', '"C": File, "D": File}')
    .replace(
        "fake = Vega(), inner(), Fake()",
        "fake, elsewhere = Vega(), inner(), Fake(), Elsewhere()",
    )
    .replace("(paint, nested, fake)", "(paint, nested, fake, elsewhere)")
    .replace(
        'connect(fake.Image, "C")\n',
        'connect(fake.Image, "C")\n    connect(elsewhere.Image, "D")\n',
    )
)  # fmt: skip

ELSEWHERE = '[models.elsewhere]\nmodel = "org/vega"\nhost = "nowhere"\n'


def _needed(monkeypatch: pytest.MonkeyPatch, capsys: Any, *argv: str) -> tuple[int, Any, str]:
    capsys.readouterr()  # a run before it may have said that it took long
    status = _cli(monkeypatch, "models", "needed", *argv)
    said = capsys.readouterr()
    out = said.out
    return status, (json.loads(out) if "--json" in argv and out.strip() else out), said.err


def _flow_file(tmp_path: Path, python: str, tables: str = TABLES, **kw: Any) -> str:
    source = _project(tmp_path, python, tables, **kw)
    Path(source).write_text(FLOW_ELSEWHERE if ELSEWHERE in tables else FLOW)
    return source


def test_models_needed_says_each_model_and_lora_and_what_fetches_it(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/vega")
    _publish_lora(tmp_path, "org/style")
    source = _flow_file(tmp_path, stub_python, TABLES + ELSEWHERE)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    capsys.readouterr()
    status, said, err = _needed(monkeypatch, capsys, source, "--json")
    assert status == 1, err
    assert said["workflow"] == "flow" and said["file"] == source
    assert said["startsRun"] is False
    assert said["missing"] == ["absent", "style"]
    rows = {row["name"]: row for row in said["needed"]}
    assert set(rows) == {"vega", "absent", "style"}  # the fake model fetches nothing
    workspace = ["--workspace", str(Path(source).parent)]
    vega = rows["vega"]
    assert {k: vega[k] for k in ("kind", "model", "variant", "host", "state", "ready")} == {
        "kind": "model",
        "model": "org/vega",
        "variant": "fp16",
        "host": "default",
        "state": "ready",
        "ready": True,
    }
    assert vega["agents"] == ["paint"]
    assert vega["mayDownload"] == {"allowed": False, "by": None, "file": None}
    assert vega["pull"] == ["wfpy", "models", "pull", "vega", *workspace]
    absent = rows["absent"]
    assert (absent["state"], absent["ready"], absent["cached"]) == ("not-cached", False, False)
    assert absent["agents"] == ["nested/paint"]
    assert absent["bytesTotal"] is None and absent["filesTotal"] is None
    style = rows["style"]
    assert (style["kind"], style["state"], style["weightName"]) == (
        "lora",
        "not-cached",
        "pytorch_lora_weights.safetensors",
    )
    # The project's models name two hosts: without --host it would be refused.
    assert style["pull"] == [
        "wfpy", "models", "pull", "--lora", "style", "--host", "default", *workspace,
    ]  # fmt: skip
    # The model on a host no table declares: read by no check, refusing nothing.
    (unread,) = said["unread"]
    assert unread["agent"] == "elsewhere" and unread["refusesRun"] is False
    assert "host 'nowhere', which no [hosts.*] table declares" in unread["reason"]
    # The same for a person.
    status, text, _ = _needed(monkeypatch, capsys, source)
    assert status == 1
    assert "model absent (org/absent), host default, for nested/paint: not in the cache" in text
    assert "    fetch it: wfpy models pull absent --workspace " in text
    assert text.rstrip().endswith("a run is refused before it starts: see above")
    monkeypatch.chdir(tmp_path)
    assert _cli(monkeypatch, *style["pull"][1:]) == 0, capsys.readouterr()


def test_a_grant_or_the_runs_leave_is_no_refusal(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _flow_file(tmp_path, stub_python, TABLES, download=True)
    user = Path(tmp_path, "config", "wfpy", "connectors.toml")
    user.write_text(user.read_text() + "[loras.style]\ndownload = true\n")
    status, said, err = _needed(monkeypatch, capsys, source, "--json")
    assert status == 0, err
    assert said["startsRun"] is True and said["missing"] == []
    for row in said["needed"]:
        assert row["mayDownload"] == {
            "allowed": True,
            "by": "grant",
            "file": str(user),
        }, row


def test_cached_is_true_or_false_of_each_model_and_lora_that_was_looked_for(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In ``models needed --json`` and in ``list --check --json`` alike: a
    model or a LoRA of the hub, a folder, a file, one that is not there, and one
    that is there and refused. None is for a check that could not be made."""
    _publish(tmp_path, "org/vega")
    _publish_lora(tmp_path, "org/style")
    near = tmp_path / "near"
    for name in ("file.safetensors", "one/a.safetensors", "two/a.safetensors", "two/b.safetensors"):
        _lora(near / name)
    (near / "pickled.bin").write_bytes(b"p")
    loras = {
        "style": ("org/style", True), "absentlora": ("org/absentlora", False),
        "file": (near / "file.safetensors", True), "one": (near / "one", True),
        "two": (near / "two", True), "pickled": (near / "pickled.bin", True),
        "nofile": (near / "gone.safetensors", False), "nofolder": (near / "gone", False),
    }  # fmt: skip
    models = {
        "vega": ("org/vega", True), "absent": ("org/absent", False),
        "here": (tmp_path / "models" / "here", True), "gone": (tmp_path / "models" / "gone", False),
    }  # fmt: skip
    diffusers_tests._folder_model(tmp_path, "here")
    tables = "".join(
        f'[{kind}.{name}]\nmodel = {json.dumps(str(where))}\n'
        + ('variant = "fp16"\n' if kind == "models" else "")
        for kind, of in (("models", models), ("loras", loras))
        for name, (where, _) in of.items()
    )  # fmt: skip
    source = _project(tmp_path, stub_python, tables, download=True)
    monkeypatch.chdir(Path(source).parent)
    for argv in (["vega"], ["--lora", "style", "--model", "vega"]):
        assert _cli(monkeypatch, "models", "pull", *argv) == 0, capsys.readouterr()
    loaded = {"loras": dict.fromkeys(loras, 0.5)}
    agents = "".join(
        f'    connect("Subject", painter("{name}", options={options!r})().Subject)\n'
        for name in models
        for options in [loaded if name == "vega" else {}]
    )
    of_a_subject = '@workflow(inputs={"Subject": str})\ndef flow():\n'
    Path(source).write_text(FLOW.split("\nVega = ")[0] + f"\n\n{of_a_subject}{agents}")
    _, needed, err = _needed(monkeypatch, capsys, source, "--json")
    assert {row["name"]: row["cached"] for row in needed["needed"]} == {
        name: here for name, (_, here) in {**models, **loras}.items()
    }, err
    _cli(monkeypatch, "models", "list", "--check", "--json")
    listed = json.loads(capsys.readouterr().out)
    rows = {row["name"]: row for row in [*listed["models"], *listed["loras"]]}
    for row in needed["needed"]:
        same = ("state", "ready", "cached", "reason")
        assert [row[key] for key in same] == [rows[row["name"]][key] for key in same]


def test_a_model_that_two_hosts_load_is_looked_for_on_each(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Each host has its own cache: the model of the second, which was not
    looked for, was missing at its first firing."""
    _publish(tmp_path, "org/vega")
    other = json.dumps(
        {"HF_HOME": str(tmp_path / "other"), "WFPY_STUB_LOG": str(tmp_path / "other.jsonl")}
    ).replace(": ", " = ")
    source = _flow_file(
        tmp_path,
        stub_python,
        TABLES.replace('model = "org/absent"', 'model = "org/vega"\nhost = "other"'),
        host=f"[hosts.other]\npython = {json.dumps(stub_python)}\nenv = {other}\n",
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0, capsys.readouterr()
    status, needed, err = _needed(monkeypatch, capsys, source, "--json")
    rows = {row["name"]: row for row in needed["needed"] if row["kind"] == "model"}
    assert {name: (row["host"], row["cached"]) for name, row in rows.items()} == {
        "vega": ("default", True),
        "absent": ("other", False),
    }, err
    assert status == 1 and str(tmp_path / "other") in rows["absent"]["reason"]


@pytest.mark.parametrize("granted", [False, True])
@pytest.mark.parametrize("host", ["bare", "lost"])
def test_a_pull_that_would_fail_as_the_check_did_is_not_said_to_fetch_it(
    tmp_path: Path,
    stub_python: str,
    bare_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    host: str,
    granted: bool,
) -> None:
    """The host has no diffusers, or cannot start: a pull needs both, and so
    does the download of a run that has the leave for it."""
    python = bare_python if host == "bare" else str(tmp_path / "no-such-python")
    tables = TABLES.replace('model = "org/absent"', f'model = "org/absent"\nhost = "{host}"')
    hosts = f"[hosts.{host}]\npython = {json.dumps(python)}\n"
    source = _flow_file(tmp_path, stub_python, tables, host=hosts, download=granted)
    _, text, err = _needed(monkeypatch, capsys, source)
    way = "    a run may download it (" if granted else "    fetch it: "
    ways = [line for line in text.splitlines() if line.startswith(way)]
    assert "its engine cannot be used" in text or "its host cannot start" in text, text + err
    assert len(ways) == (1 if granted else 2), text  # not the model of that host
    assert not any("pull absent" in line for line in ways), text
    _, said, err = _needed(monkeypatch, capsys, source, "--json")
    offers = {row["name"]: (row["pull"], row["mayDownload"]["allowed"]) for row in said["needed"]}
    assert offers.pop("absent") == (None, False), said
    assert all(pull is not None for pull, _ in offers.values()), said


def test_models_needed_sizes_asks_the_hub_what_it_would_fetch_and_fetches_nothing(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/absent")
    _publish_lora(tmp_path, "org/style")
    source = _flow_file(tmp_path, stub_python, TABLES)
    status, said, _ = _needed(monkeypatch, capsys, source, "--json")
    rows = {row["name"]: row for row in said["needed"]}
    assert rows["absent"]["filesTotal"] is None
    status, said, err = _needed(monkeypatch, capsys, source, "--json", "--sizes")
    assert status == 1, err
    rows = {row["name"]: row for row in said["needed"]}
    absent = rows["absent"]
    assert absent["state"] == "not-cached"
    assert isinstance(absent["filesTotal"], int) and absent["filesTotal"] > 0
    assert isinstance(absent["bytesTotal"], int) and absent["bytesTotal"] > 0
    assert rows["style"]["filesTotal"] == 1 and rows["style"]["bytesTotal"] > 0
    # A dry look fetched nothing and wrote no note of a download.
    cache = tmp_path / "hf" / "hub"
    for repo in ("models--org--absent", "models--org--style"):
        assert not list((cache / repo).glob("blobs/*")), repo
        assert not list((cache / repo).glob("wfpy-pull.*.json")), repo
    status, said, _ = _needed(monkeypatch, capsys, source, "--json")
    assert {r["name"]: r["state"] for r in said["needed"]}["absent"] == "not-cached"
    assert not any("unfinished" in r for r in said["needed"])


def test_models_needed_of_a_file_that_gives_no_plan_says_why_on_stderr_only(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _project(tmp_path, stub_python, TABLES)
    Path(source).write_text("import no_such_module_here\n")
    status, said, err = _needed(monkeypatch, capsys, source, "--json")
    assert status == 2 and said == ""
    assert err.startswith("Error: ") and "no_such_module_here" in err
    Path(source).write_text(FLOW)
    status, said, err = _needed(monkeypatch, capsys, source, "--json", "--workflow", "nope")
    assert status == 2 and said == ""
    assert err.startswith("Error: workflow 'nope' not found.")


# ── A run asks the same before it starts ──────────────────────────────


def _hosts_seen() -> list[Any]:
    seen: list[Any] = []
    REGISTRY.on_start.append(seen.append)
    return seen


def test_a_run_that_needs_a_model_not_here_is_refused_before_it_starts(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/absent", unet_mb=4.0)
    source = _project(tmp_path, stub_python, TABLES)
    seen = _hosts_seen()
    try:
        with pytest.raises(ModelsMissing) as refused:
            _run(_flow(_illustrator("absent")), tmp_path, source)
    finally:
        REGISTRY.on_start.remove(seen.append)
    said = str(refused.value)
    assert said.startswith(
        "this run cannot start. Nothing was downloaded or loaded.\n"
        "  The model 'absent' (org/absent) is not on this machine. Agent 'i' needs it.\n"
        "    Detail: not in the Hugging Face cache of host 'default'.\n"
        "  This run may not download models. Do one of these:\n"
        "    Download it now:           wfpy models pull absent"
    ), said
    # The ways the firing gives, in its order (`_generation_runtime._not_cached`).
    lines = said.splitlines()
    assert lines[5].startswith("    Let this run download it:  wfpy run "), lines
    assert lines[6].startswith(
        "    Allow it on this machine:  set download = true in [models.absent] of "
    ), lines
    # Its one agent needs the model: nothing would run without the check.
    assert len(lines) == 7, lines
    assert told_to_the_person(refused.value) == said
    # Nothing was made, and the host the check started has ended.
    assert not (tmp_path / "out").exists()
    assert len(seen) == 1 and _gone_within([seen[0].pid], 20)
    assert REGISTRY.hosts() == []


@pytest.fixture(autouse=True)
def _a_cache_of_its_own(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "cache"))


def _ready_notes(tmp_path: Path) -> list[Path]:
    """wfpy's notes of what a look found (`wfpy._ready_notes`)."""
    return sorted((tmp_path / "cache" / "wfpy" / "ready").glob("*.json"))


def _agents_note(tmp_path: Path) -> Path:
    """The one of a check, which asks for an agent: a pull asks for none."""
    (note,) = [n for n in _ready_notes(tmp_path) if json.loads(n.read_text())["asks"]]
    return note


def _checked(source: str, *agents: type) -> dict[str, str]:
    """The states a whole check says of the models of these agents."""
    needed = _models_needed.of_plan(_plan_of(_flow(*agents)), source)
    REGISTRY.run_started()
    try:
        _models_needed.check(needed, only_held_back=False)
    finally:
        REGISTRY.run_finished()
    return {entry.row["name"]: entry.row["state"] for entry in needed.entries}


def test_a_row_keeps_the_refusals_it_has_beside_those_a_check_finds() -> None:
    """What its engine does not take, by its data file, and what its look says."""
    entry = _models_needed.Entry(row={"misfits": [{"kind": "size"}]})
    entry.take({"state": "ready"})
    entry.take({"state": "refused", "misfits": [{"kind": "links"}]})
    assert entry.row == {"state": "refused", "misfits": [{"kind": "size"}, {"kind": "links"}]}


def test_a_run_whose_models_are_noted_ready_starts_no_host_for_its_check(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A look that finds a model notes it; the next check holds the note to the
    disk with no host, and the run's host starts at its first firing."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    assert _checked(source, _illustrator("vega")) == {"vega": "ready"}
    assert _agents_note(tmp_path) and len(_ready_notes(tmp_path)) == 2
    needed = _models_needed.of_plan(_plan_of(_flow(_illustrator("vega"))), source)
    seen = _hosts_seen()
    try:
        assert _models_needed.look_here(needed, only_held_back=False) == []
        assert seen == []
        # Vega with no LoRA, in both places.
        Path(source).write_text(
            FLOW.replace("Absent()", "Vega()").replace(
                'painter("vega", options={"loras": {"style": 1}})', 'painter("vega")'
            )
        )
        status, said, _err = _needed(monkeypatch, capsys, source, "--json")
        assert seen == [], seen
        assert status == 0 and {e["state"] for e in said["needed"]} == {"ready"}, said
        outputs = _run(_flow(_illustrator("vega")), tmp_path, source)
    finally:
        REGISTRY.on_start.remove(seen.append)
    assert outputs["Image"] and len(seen) == 1


@pytest.mark.parametrize(
    "change",
    ["none", "no-note", "file-gone", "file-size", "other-blob", "ref-moved", "note-garbled"],
)
def test_a_note_that_does_not_hold_is_the_librarys_look_again(
    tmp_path: Path, stub_python: str, change: str
) -> None:
    """Held to the disk: where it does not hold, the library looks, in the
    model's process, and its look writes the note again or removes it."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    assert _checked(source, _illustrator("vega")) == {"vega": "ready"}
    note = _agents_note(tmp_path)
    written = json.loads(note.read_text())
    snapshot = Path(written["folder"])
    weights = next(f[0] for f in written["files"] if f[0].endswith(".safetensors"))
    assert Path(weights).is_relative_to(snapshot)
    if change == "no-note":
        note.unlink()
    elif change == "file-gone":
        Path(weights).unlink()
    elif change == "file-size":
        target = Path(weights).resolve()
        target.write_bytes(target.read_bytes() + b"\0")
    elif change == "other-blob":
        # The same name and size, another blob: the note does not hold.
        link = Path(weights)
        blob = link.resolve()
        other = blob.with_name("f" * 64)
        other.write_bytes(bytes(b ^ 1 for b in blob.read_bytes()))
        link.unlink()
        link.symlink_to(os.path.relpath(other, link.parent))
    elif change == "ref-moved":
        (snapshot.parent.parent / "refs" / "main").write_text("0" * 40)
    elif change == "note-garbled":
        note.write_text("{")
    (tmp_path / "stub.jsonl").unlink()
    states = _checked(source, _illustrator("vega"))
    looked = [e for e in _log_of(tmp_path) if e["event"] == "download"]
    if change == "none":
        assert states == {"vega": "ready"} and looked == []
        return
    assert len(looked) == 1, looked
    if change in ("no-note", "note-garbled", "file-size", "other-blob"):
        # The library finds it whole (it reads no size, no bytes): noted again.
        assert states == {"vega": "ready"}
        noted = json.loads(_agents_note(tmp_path).read_text())
        assert noted["folder"] == written["folder"]
        sizes = {file: size for file, size, *_ in noted["files"]}
        assert sizes[weights] == Path(weights).stat().st_size
        assert (noted["files"] == written["files"]) == (change in ("no-note", "note-garbled"))
    else:
        assert states == {"vega": "not-cached"}
        assert _ready_notes(tmp_path) == []


def test_a_model_with_no_folder_in_the_cache_is_said_by_the_host_alone(
    tmp_path: Path, stub_python: str
) -> None:
    """No folder of it in the cache: the host says so with no worker and no
    library; the refusal costs a host's start and no import."""
    source = _project(tmp_path, stub_python, TABLES)
    seen = _hosts_seen()
    try:
        with pytest.raises(ModelsMissing):
            _run(_flow(_illustrator("absent")), tmp_path, source)
    finally:
        REGISTRY.on_start.remove(seen.append)
    assert len(seen) == 1
    assert _log_of(tmp_path) == []  # no worker imported a library
    assert _gone_within([seen[0].pid], 20)


def test_the_hubs_cache_is_found_by_its_own_rule() -> None:
    hub_cache_of = driver.hub_cache_of
    home = {"HOME": "/h"}
    assert hub_cache_of(home) == "/h/.cache/huggingface/hub"
    assert hub_cache_of({**home, "XDG_CACHE_HOME": "/x"}) == "/x/huggingface/hub"
    assert hub_cache_of({**home, "HF_HOME": "~/hf"}) == "/h/hf/hub"
    assert hub_cache_of({**home, "HF_HOME": "$D/hf", "D": "/d"}) == "/d/hf/hub"
    assert hub_cache_of({**home, "HUGGINGFACE_HUB_CACHE": "/old"}) == "/old"
    assert hub_cache_of({**home, "HUGGINGFACE_HUB_CACHE": "/old", "HF_HUB_CACHE": "/c"}) == "/c"
    assert hub_cache_of({**home, "HF_HUB_CACHE": "${UNSET}/c"}) == "${UNSET}/c"


@pytest.mark.parametrize(
    "point", ["at-the-count", "after-the-check", "the-runs-folder", "the-launch"]
)
def test_whatever_ends_run_before_its_body_gives_the_checks_host_back(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, point: str
) -> None:
    """An interrupt or a refusal between the check and the run's body: the
    count of runs the check took is given back, and its host ends."""
    import wfpy.runner as runner_module
    from wfpy import _stop_runtime

    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")  # not checked yet: the check asks the host
    out_dir = tmp_path / "out"
    expected: type[BaseException] = KeyboardInterrupt
    if point == "at-the-count":
        # An interrupt as the count's store returns, before the host is asked.
        counted = REGISTRY.run_started

        def interrupted_at(token: object | None = None) -> None:
            counted(token)
            raise KeyboardInterrupt

        monkeypatch.setattr(REGISTRY, "run_started", interrupted_at)
    elif point == "after-the-check":

        def interrupted(*_a: Any, **_k: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(runner_module, "_sanitize_run_id", interrupted)
    elif point == "the-runs-folder":
        out_dir.write_text("a file where the run's folder goes")
        expected = OSError
    else:

        def no_launch(*_a: Any, **_k: Any) -> Any:
            raise KeyboardInterrupt

        monkeypatch.setattr(_stop_runtime, "run_off_the_main_thread", no_launch)
    seen = _hosts_seen()
    try:
        with pytest.raises(expected):
            runner_module.run(
                _flow(_illustrator("vega")), out_dir=str(out_dir), run_id="r", source_path=source
            )
    finally:
        REGISTRY.on_start.remove(seen.append)
    assert REGISTRY.runs() == 0
    if point == "at-the-count":
        assert seen == []
    else:
        assert len(seen) == 1, "the check started no host"
        assert _gone_within([seen[0].pid], 20)
    assert REGISTRY.hosts() == []


def test_a_resume_is_checked_as_a_run_and_run_anyway_by_its_leave(
    tmp_path: Path, stub_python: str
) -> None:
    """Decided (pull request 159): the check reads the workflow's agents,
    not what is left of a run, so a resume whose firings are all replayed is
    refused where a model is gone; --allow-missing-models runs it."""
    from wfpy import run

    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    flow = _flow(_illustrator("vega"))
    assert _run(flow, tmp_path, source)["Image"]
    folder = tmp_path / "out" / "r"
    steps = len(json.loads((folder / "run.wf-queues.json").read_text()).get("steps", []))
    shutil.rmtree(tmp_path / "hf" / "hub" / "models--org--vega")
    again = {"out_dir": str(tmp_path / "out"), "source_path": source}
    with pytest.raises(ModelsMissing):
        run(flow, run_id="r2", resume_from=str(folder), at_step=steps, **again)
    assert not (tmp_path / "out" / "r2").exists()
    out = run(
        flow,
        run_id="r3",
        resume_from=str(folder),
        at_step=steps,
        allow_missing_models=True,
        **again,
    )
    assert out["Image"]
    assert REGISTRY.hosts() == []


def test_two_variants_of_one_model_are_two_asks(tmp_path: Path, stub_python: str) -> None:
    """The fp16 variant noted says nothing of the model without a variant:
    the library is asked for that one."""
    _publish(tmp_path, "org/vega")
    tables = TABLES + '[models.plain]\nmodel = "org/vega"\n'
    source = _project(tmp_path, stub_python, tables)
    assert gen_pull(source, "vega")
    assert _checked(source, _illustrator("vega")) == {"vega": "ready"}
    (tmp_path / "stub.jsonl").unlink()
    states = _checked(source, _illustrator("vega"), _illustrator("plain"))
    looked = [e for e in _log_of(tmp_path) if e["event"] == "download"]
    assert states["vega"] == "ready" and len(looked) == 1, (states, looked)
    assert states["plain"] == "not-cached", states


def test_a_revision_an_agent_asks_for_is_an_ask_of_its_own(
    tmp_path: Path, stub_python: str
) -> None:
    """The model noted at its branch says nothing of another revision."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    assert _checked(source, _illustrator("vega")) == {"vega": "ready"}
    other = _illustrator("vega", options={"revision": "0" * 40})
    assert _checked(source, other) == {"vega": "not-cached"}


def test_a_note_rests_on_the_library_that_was_asked(tmp_path: Path, stub_python: str) -> None:
    """Another diffusers may load other classes: the engine is asked again."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    assert _checked(source, _illustrator("vega")) == {"vega": "ready"}
    files = [Path(file) for file, *_ in json.loads(_agents_note(tmp_path).read_text())["files"]]
    assert [f.parent.name for f in files if f.name == "__init__.py"] == ["diffusers"]


@pytest.mark.parametrize("answered", [True, False])
def test_the_library_is_asked_only_of_a_task_that_is_new(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, answered: bool
) -> None:
    """Of the folder a note names: importing the library takes seconds, and
    what it said of a task holds for another agent of that task."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "hf" / "hub"))
    imported: list[Any] = []

    def libraries(job: Any) -> tuple[Any, Any]:
        imported.append(job)
        return None, SimpleNamespace()  # it has no class of the model's

    monkeypatch.setattr(driver, "_LIBRARIES", [])
    monkeypatch.setattr(driver, "_libraries", libraries)
    job: Any = SimpleNamespace(host={"name": "default"})
    request = {
        "what": "model", "remote": False, "loading": False,
        "name": "vega", "model": "org/vega", "kind": "image",
        "folder": str(diffusers_tests._snapshot(tmp_path, "org/vega")), "token": None,
        "table": {"variant": "fp16"}, "asks": [{"agent": "i", "inputs": ["text"], "options": {}}],
        "answered": [{"inputs": ["text"]}] if answered else [],
    }  # fmt: skip
    assert driver.look(request, job)["folder"] == request["folder"]
    assert len(imported) == (0 if answered else 1)


def test_a_refused_check_gives_its_count_back_itself(tmp_path: Path, stub_python: str) -> None:
    """Without run()'s wrapper too: a refusal never leaves its count."""
    source = _project(tmp_path, stub_python, TABLES)
    hold = _models_needed.Hold()
    with pytest.raises(ModelsMissing):
        _models_needed.check_before_run(
            _plan_of(_flow(_illustrator("absent"))),
            source,
            allow_model_download=False,
            allow_missing_models=False,
            hold=hold,
        )
    assert not hold.held() and REGISTRY.runs() == 0


def test_a_run_with_its_models_here_takes_the_checks_host_warm(
    tmp_path: Path, stub_python: str
) -> None:
    """Where the library must look (no note), the check's host is the run's:
    one host started, its model's process started once (for the check), and
    the run's first load is in it."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    assert gen_pull(source, "vega")
    for note in _ready_notes(tmp_path):
        note.unlink()
    (tmp_path / "stub.jsonl").unlink()
    seen = _hosts_seen()
    try:
        started = time.monotonic()
        outputs = _run(_flow(_illustrator("vega")), tmp_path, source)
        took = time.monotonic() - started
    finally:
        REGISTRY.on_start.remove(seen.append)
    assert outputs["Image"], outputs
    assert len(seen) == 1, seen
    # The check's look into the cache (the library's ``download`` with
    # ``local_files_only``) and the load ran in one process: the model's.
    log = _log_of(tmp_path)
    looked = [e["pid"] for e in log if e["event"] == "download"]
    loaded = [e["pid"] for e in log if e["event"] == "from_pretrained"]
    assert looked and loaded and set(looked) == set(loaded), log[:6]
    assert took < 60
    assert _gone_within([seen[0].pid], 20)


def gen_pull(source: str, name: str) -> bool:
    from wfpy._generation_runtime import pull_model

    return bool(pull_model(name, workspace=source, say=lambda *a, **k: None).get("cached"))


def _log_of(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "stub.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_allow_missing_models_starts_the_run_and_the_firing_says_it_as_before(
    tmp_path: Path, stub_python: str
) -> None:
    source = _project(tmp_path, stub_python, TABLES)
    seen = _hosts_seen()
    try:
        with pytest.raises(ModelHostError) as failed:
            _run(_flow(_illustrator("absent")), tmp_path, source, allow_missing_models=True)
    finally:
        REGISTRY.on_start.remove(seen.append)
    assert failed.value.code == "not-cached"
    said = str(failed.value)
    assert "  Fetch it first:                wfpy models pull absent\n" in said
    assert "  Or let this run download it:   wfpy run " in said
    # The run started: its folder and record are there.
    assert (tmp_path / "out" / "r" / "run.wf-run.json").is_file()
    assert all(_gone_within([h.pid], 20) for h in seen)


def test_allow_model_download_reads_the_hub_before_the_run(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run may download what is missing: nothing is held back, and the
    check asks the model's host to read the hub's index and configs of it
    (no weight) before the firing downloads it."""
    source = _project(tmp_path, stub_python, TABLES)
    asked: list[Any] = []
    monkeypatch.setattr(_models_needed, "ask_hosts", lambda *a, **k: asked.append(a))
    _publish(tmp_path, "org/absent")
    outputs = _run(_flow(_illustrator("absent")), tmp_path, source, allow_model_download=True)
    assert outputs["Image"]
    [(_needed, left, *_)] = asked
    assert [(e.row["name"], e.look.remote) for e in left] == [("absent", True)]


def test_a_check_that_could_not_be_made_refuses_nothing(
    tmp_path: Path, stub_python: str, bare_python: str
) -> None:
    """A host without the engine's libraries: the check says it cannot, and
    the run goes on; its firing says what it says today."""
    source = _project(
        tmp_path,
        stub_python,
        '[models.bare]\nmodel = "org/vega"\nhost = "bare"\n',
        host=f"[hosts.bare]\npython = {json.dumps(bare_python)}\n",
    )
    with pytest.raises(ModelHostError) as failed:
        _run(_flow(_illustrator("bare")), tmp_path, source)
    assert failed.value.code == "engine-missing", failed.value
    assert (tmp_path / "out" / "r" / "run.wf-run.json").is_file()


def test_a_lora_read_where_it_is_and_not_there_refuses_the_run_with_no_host(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/vega")
    missing = tmp_path / "loras" / "gone.safetensors"
    source = _project(
        tmp_path,
        stub_python,
        TABLES + f"[loras.gone]\nmodel = {json.dumps(str(missing))}\n",
    )
    assert gen_pull(source, "vega")
    _lora(missing)
    needed = _models_needed.of_plan(
        _plan_of(_flow(_illustrator("vega", options={"loras": {"gone": 1}}))), source
    )
    missing.unlink()
    REGISTRY.run_started()
    try:
        _models_needed.check(needed, only_held_back=True)
    finally:
        # The check is a run's: the host it asked ends with the run.
        REGISTRY.run_finished()
    gone = {e.row["name"]: e for e in needed.entries}["gone"]
    assert gone.row["state"] == "not-cached" and gone.row["pull"] is None
    text = _models_needed.refusal(needed, source)
    assert "The LoRA 'gone' (" in text and "no such folder or file on this machine" in text
    assert "Download it now" not in text


def _plan_of(flow: Any) -> Any:
    from wfpy.runner import _build_workflow_graph, build_plan

    wf_def = flow._wfpy_workflow
    return build_plan(_build_workflow_graph(wf_def), wf_def)


def test_a_refused_run_leaves_another_runs_host_running(tmp_path: Path, stub_python: str) -> None:
    """Two runs at once: one refused while the other generates; the other's
    host, which the check shared, is not ended by the refusal."""
    _publish(tmp_path, "org/vega")
    gate = tmp_path / "gate"
    gate.mkdir()
    source = _project(
        tmp_path, stub_python, TABLES, WFPY_STUB_GATE=str(gate), WFPY_STUB_GATED="step"
    )
    assert gen_pull(source, "vega")
    results: dict[str, Any] = {}

    def first() -> None:
        try:
            results["first"] = run_at(_flow(_illustrator("vega")), tmp_path / "a", source)
        except BaseException as exc:  # noqa: BLE001
            results["first"] = exc

    thread = threading.Thread(target=first)
    thread.start()
    try:
        deadline = time.monotonic() + 60
        while not (gate / "step.reached").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        assert (gate / "step.reached").exists(), results
        (host,) = REGISTRY.hosts()
        with pytest.raises(ModelsMissing):
            run_at(_flow(_illustrator("absent")), tmp_path / "b", source)
        assert host.alive()
        assert not (tmp_path / "b").exists()
    finally:
        (gate / "step.open").write_text("")
        thread.join(120)
    assert isinstance(results["first"], dict), results
    assert _gone_within([host.pid], 20)


def run_at(flow: Any, out: Path, source: str, **kwargs: Any) -> Any:
    from wfpy import run

    return run(flow, out_dir=str(out), run_id="r", source_path=source, **kwargs)


def test_a_library_callers_run_on_a_thread_is_refused_alike(
    tmp_path: Path, stub_python: str
) -> None:
    source = _project(tmp_path, stub_python, TABLES)
    caught: list[BaseException] = []

    def call() -> None:
        try:
            _run(_flow(_illustrator("absent")), tmp_path, source)
        except BaseException as exc:  # noqa: BLE001
            caught.append(exc)

    thread = threading.Thread(target=call)
    thread.start()
    thread.join(120)
    assert len(caught) == 1 and isinstance(caught[0], ModelsMissing), caught
    assert not (tmp_path / "out").exists()


def test_wfpy_run_says_the_refusal_as_an_error_and_exit_1(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _flow_file(tmp_path, stub_python, TABLES)
    monkeypatch.chdir(Path(source).parent)
    status = _cli(monkeypatch, "run", source, "--out-dir", str(tmp_path / "out"))
    err = capsys.readouterr().err
    assert status == 1
    assert err.startswith("Error: this run cannot start. Nothing was downloaded or loaded.\n"), err
    assert (
        "  The model 'vega' (org/vega) is not on this machine. Agent 'paint' needs it.\n"
        "    Detail: not in the Hugging Face cache of host 'default'.\n"
    ) in err
    assert "  The model 'absent' (org/absent) is not on this machine. Agent 'nested/paint' " in err
    assert "  The LoRA 'style' (org/style) is not on this machine. Agent 'paint' needs it." in err
    # The current folder reads the workflow's tables: the pulls as typed.
    assert "    Download them now:           wfpy models pull vega; wfpy models pull absent; " \
        "wfpy models pull --lora style\n" in err  # fmt: skip
    # Another agent, on the fake model, would run: `--allow-missing-models` is
    # said beside the ways, and not where nothing would (the row above).
    assert "    Run without this check:      wfpy run " in err and "--allow-missing-models " in err
    assert "Traceback" not in err
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize(
    ("options", "reason", "fix"),
    [
        (
            '{"sampler": "eular"}',
            "Agent 'p' uses the sampler 'eular', which does not exist.",
            "Use one of euler, euler-a, heun, dpm++-2m, dpm++-2m-karras, dpm++-2m-sde, "
            "dpm++-2m-sde-karras, unipc, ddim, lcm.",
        ),
        (
            '{"extra": {"num_inference_steps": 4}}',
            "Agent 'p' sets options['extra']['num_inference_steps'], which its model 'vega' "
            "sets itself.",
            "Remove it, and use options['steps'] instead.",
        ),
    ],
    ids=["a-sampler", "an-argument-of-wfpys"],
)
@pytest.mark.parametrize("here", [False, True], ids=["missing", "here"])
def test_what_the_diffusers_engine_does_not_take_refuses_the_run(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
    options: str,
    reason: str,
    fix: str,
    here: bool,
) -> None:
    """The class takes them, since another engine may: the run says it before
    anything is made, its model here or not, and whether or not it leaves out
    the check of missing models. ``wfpy models needed`` says it too."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, TABLES)
    Path(source).write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        f'@agent(prompt="waves", transport="local", model="vega", options={options})\n'
        'class P:\n    class Ports:\n        Out = Port[File](direction="out", ext=".png")\n\n\n'
        '@workflow(outputs={"Out": File})\n'
        'def flow():\n    p = P()\n    connect(p.Out, "Out")\n'
    )
    assert not here or gen_pull(source, "vega")
    monkeypatch.chdir(Path(source).parent)
    capsys.readouterr()
    for more in ([], ["--allow-missing-models"], ["--allow-model-download"]):
        status = _cli(monkeypatch, "run", source, "--out-dir", str(tmp_path / "out"), *more)
        assert (status, capsys.readouterr().err) == (
            1,
            "Error: this run cannot start. Nothing was downloaded or loaded.\n"
            f"  {reason}\n    {fix}\n",
        )
    assert not (tmp_path / "out").exists()
    status, said, _ = _needed(monkeypatch, capsys, source, "--json")
    [refusal] = said["needed"][0]["refusals"]
    assert (status, said["startsRun"]) == (1, False)
    assert (refusal["agent"], refusal["model"]) == ("p", "vega")
    assert (refusal["reason"], refusal["fix"]) == (reason, fix)


# ── A Ctrl-C during the check ─────────────────────────────────────────


@pytest.mark.parametrize("command", ["needed", "run"])
def test_ctrl_c_during_the_check_ends_as_a_stop_before_anything_started(
    tmp_path: Path, stub_python: str, command: str
) -> None:
    slow = tmp_path / "slow-python"
    slow.write_text(f'#!/bin/sh\nsleep 5\nexec {stub_python} "$@"\n')
    slow.chmod(0o755)
    source = _flow_file(tmp_path, str(slow), TABLES)
    cli = (
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); "
        "from wfpy.cli import main; main()"
    )
    argv = (
        ["models", "needed", source]
        if command == "needed"
        else ["run", source, "--out-dir", str(tmp_path / "out")]
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", cli, *argv],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        host = _children_within(proc.pid, 30)
        assert host, "the host did not start"
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGINT, (out[-3000:], err[-3000:])
    if command == "needed":
        assert err.strip() == "interrupted: the check was stopped"
    else:
        assert err.strip().endswith("wfpy: interrupted before the run started; nothing ran"), err
        assert not (tmp_path / "out").exists()
    assert _gone_within(host, 20)


class _HeldCheck:
    """A command of wfpy's whose model host does not start until `go`, with
    what comes out of its stdout and of its stderr, each a ``terminal`` or a
    ``pipe`` (the two one, where both are said so by ``together``)."""

    def __init__(
        self, tmp_path: Path, stub_python: str, stdout: str, stderr: str, together: bool = False
    ) -> None:
        self.tmp_path = tmp_path
        self.kinds = (stdout, stderr)
        self.together = together
        self.gate = tmp_path / "gate"
        held = tmp_path / "held-python"
        wait = f'while [ ! -e "{self.gate}" ]; do sleep 0.1; done'
        held.write_text(f'#!/bin/sh\n{wait}\nexec {stub_python} "$@"\n')
        held.chmod(0o755)
        self.source = _flow_file(tmp_path, str(held), TABLES)

    def go(self) -> None:
        self.gate.touch()

    def start(self, *argv: str) -> None:
        cli = (
            "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); "
            "from wfpy.cli import main; main()"
        )
        ends = [os.openpty() if kind == "terminal" else os.pipe() for kind in self.kinds]
        sides = [side for _, side in ends]
        self.ends = [end for end, _ in ends]
        self.proc = subprocess.Popen(
            [sys.executable, "-c", cli, *argv],
            cwd=str(Path(self.source).parent),
            stdin=subprocess.DEVNULL,
            stdout=sides[0],
            stderr=sides[0 if self.together else 1],
            env={**_child_env(self.tmp_path), "TERM": "xterm-256color", "COLUMNS": "200"},
            start_new_session=True,
        )
        for side in sides:
            os.close(side)
        self.parts: list[list[bytes]] = [[], []]
        self.readers = [
            threading.Thread(target=self._read, args=(n,), daemon=True) for n in range(2)
        ]
        for reader in self.readers:
            reader.start()

    def _read(self, n: int) -> None:
        try:
            while part := os.read(self.ends[n], 65536):
                self.parts[n].append(part)
        except OSError:  # a pseudo-terminal whose other side is closed
            pass

    def text(self, n: int = 0) -> str:
        return b"".join(self.parts[n]).decode().replace("\r\n", "\n")

    def until(self, ready: Any) -> None:
        deadline = time.monotonic() + 60
        while not ready():
            assert time.monotonic() < deadline, (self.text(0), self.text(1))
            time.sleep(0.02)

    def ended(self) -> int:
        """Its exit status, and all it wrote read."""
        status = self.proc.wait(60)
        for reader in self.readers:
            reader.join(30)
        return status

    def close(self) -> None:
        self.go()
        if self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=30)
        for reader in self.readers:
            reader.join(30)
        for end in self.ends:
            os.close(end)


#: The line of a check on a terminal, once it has a time.
_LOOKING = re.compile(r"\r\[wfpy\] looking for the model (?:vega|absent), (\d+) s\x1b\[K")


@pytest.mark.parametrize("stdout", ["terminal", "pipe"])
def test_a_check_that_takes_long_says_which_model_it_looks_for(
    tmp_path: Path, stub_python: str, stdout: str
) -> None:
    """Before the run has a folder, or events: a line, by the rule of a
    generation's stage (docs/generation-progress.md). On a terminal it moves,
    and a Ctrl-C ends the command as before, the line taken away; through a
    pipe it is one line, and the check goes on to what it finds."""
    held = _HeldCheck(tmp_path, stub_python, stdout, "pipe", together=True)
    text = held.text
    held.start("run", held.source, "--out-dir", str(tmp_path / "out"))
    try:
        if stdout == "terminal":
            held.until(lambda: len(set(_LOOKING.findall(text()))) >= 2)
            held.proc.send_signal(signal.SIGINT)
        else:
            held.until(lambda: "[wfpy] looking for the model vega\n" in text())
            held.go()
        status = held.ended()
    finally:
        held.close()
    assert not (tmp_path / "out").exists()
    if stdout == "terminal":
        assert status == -signal.SIGINT
        before, _, after = text().partition("\r\x1b[K")
        assert _LOOKING.search(before) and "looking for" not in after, text()
        assert after == "wfpy: interrupted before the run started; nothing ran\n"
    else:
        assert status == 1 and "\r" not in text() and "\x1b" not in text()
        assert text().index("looking for the model vega") < text().index("Error: ")
        assert text().count("[wfpy] looking for the model vega") == 1


@pytest.mark.parametrize(
    "command",
    ["needed", "needed --json", "needed --sizes --json", "list --check", "list --check --json"],
)
def test_a_command_that_looks_says_so_beside_its_answer(
    tmp_path: Path, stub_python: str, command: str
) -> None:
    """``wfpy models needed`` and ``wfpy models list --check``, whose stdout
    is an answer: what they look for is said on a terminal's stderr by the
    rule and the words of a run's check, and stdout is byte for byte what it
    is with nobody at a terminal, where stderr has nothing."""
    _publish(tmp_path, "org/vega")
    argv = ["models", *command.split()]
    answers = []
    for stderr in ("terminal", "pipe"):
        held = _HeldCheck(tmp_path, stub_python, "pipe", stderr)
        argv += [held.source] if argv[1] == "needed" and held.source not in argv else []
        held.start(*argv)
        try:
            if stderr == "terminal":
                held.until(lambda: len(set(_LOOKING.findall(held.text(1)))) >= 2)
                assert held.text(0) == ""
                held.go()
            answers.append((held.ended(), held.text(0)))
        finally:
            held.close()
        said = held.text(1)
        if stderr == "terminal":
            assert said.endswith("\r\x1b[K") and "\n" not in said, said
        else:
            assert said == ""
    assert answers[0] == answers[1]
    assert answers[0][0] == 1 and "vega" in answers[0][1]


@pytest.mark.parametrize("command", ["needed", "list --check"])
def test_a_ctrl_c_takes_away_what_a_command_looks_for(
    tmp_path: Path, stub_python: str, command: str
) -> None:
    held = _HeldCheck(tmp_path, stub_python, "pipe", "terminal")
    held.start("models", *command.split(), *([held.source] if command == "needed" else []))
    try:
        held.until(lambda: _LOOKING.search(held.text(1)))
        held.proc.send_signal(signal.SIGINT)
        assert held.ended() == -signal.SIGINT
    finally:
        held.close()
    assert held.text(0) == ""
    last = held.text(1).rpartition("\x1b[K")
    assert last[0].endswith("\r") and last[2] == "interrupted: the check was stopped\n", last


def test_a_check_says_the_model_its_host_is_asked_for(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The disk is read for every model first, in an instant; the wait is
    for the hosts, one model after another, each said before it is asked."""
    source = _flow_file(tmp_path, stub_python)
    namespace: dict[str, Any] = {}
    exec(compile(FLOW, source, "exec"), namespace)  # noqa: S102
    needed = _models_needed.needed_for(namespace["flow"], source)
    told: list[str] = []
    asked: list[str] = []

    def at(entry: Any) -> None:
        told.append(entry.row["name"])

    def ask(pull: Any) -> dict[str, Any]:
        asked.append(told[-1])
        return {"state": "ready", "ready": True}

    monkeypatch.setattr(_models_needed, "asked", ask)
    left = _models_needed.look_here(needed, only_held_back=False, on_entry=at)
    names = [entry.row["name"] for entry in needed.entries]
    assert told == names and [entry.row["name"] for entry in left] == names and len(names) == 3
    _models_needed.ask_hosts(needed, left, on_entry=at)
    assert asked == names and told == names * 2


def test_the_flows_of_this_file_use_connect(tmp_path: Path) -> None:
    """The module's own workflows build (a guard against a FLOW that no
    longer parses: every other row would fail on it)."""
    namespace: dict[str, Any] = {}
    exec(compile(FLOW_ELSEWHERE, "flow.py", "exec"), namespace)  # noqa: S102
    assert namespace["flow"]._wfpy_workflow.name == "flow"
    assert connect and workflow


# ── The index fetched first (diffusers' own order) ──────────────────────

_PULL_STOPPED = """
import signal, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
from wfpy import cli
sys.argv = ["wfpy", "models", *sys.argv[1:]]
cli.main()
"""


def _models_process(tmp_path: Path, source: str, *argv: str) -> subprocess.Popen[str]:
    script = tmp_path / "models.py"
    script.write_text(_PULL_STOPPED)
    return subprocess.Popen(
        [sys.executable, str(script), *argv],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )


def _stopped_at(proc: subprocess.Popen[str], reached: Path) -> tuple[str, str]:
    """``proc`` sent a SIGINT once the stand-in reached the gate *reached*:
    its output."""
    try:
        deadline = time.monotonic() + 60
        while not reached.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the gate was not reached"
            time.sleep(0.02)
        proc.send_signal(signal.SIGINT)
        return proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)


def _dry_folders(tmp_path: Path) -> list[str]:
    return sorted(p.name for p in (tmp_path / "tmp").glob("wfpy-scratch-*"))


def test_a_pull_stopped_after_the_index_leaves_a_folder_said_as_not_cached(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """diffusers fetches model_index.json before the snapshot: a pull stopped
    there leaves a folder of the model with that file alone (its blob, its
    snapshot link, its ref; no listing). ``list --check`` and ``models
    needed`` say not-cached, with no ``unfinished`` (no download was
    noted: the note is the snapshot's plan) and no ready note; a run is
    refused before it starts, as not in the cache; ``--discard`` has
    nothing to remove and leaves the index; the next pull makes it whole."""
    _publish(tmp_path, "org/absent")
    gate = tmp_path / "gate"
    gate.mkdir()
    source = _flow_file(
        tmp_path,
        stub_python,
        TABLES,
        WFPY_STUB_GATE=str(gate),
        WFPY_STUB_GATED="index-fetched",
    )
    (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(
        "[models.absent]\ndownload = true\n"
    )
    proc = _models_process(tmp_path, source, "pull", "absent")
    _out, err = _stopped_at(proc, gate / "index-fetched.reached")
    assert proc.returncode == -signal.SIGINT, err[-3000:]
    repo = tmp_path / "hf" / "hub" / "models--org--absent"
    assert [p.name for p in (repo / "snapshots").glob("*/*")] == ["model_index.json"]
    assert len(list((repo / "blobs").iterdir())) == 1
    assert not (repo / "trees").exists()
    # No note: the download had no plan yet and no partial file.
    assert not list(repo.glob("wfpy-*.json"))
    (gate / "index-fetched.open").touch()
    monkeypatch.chdir(Path(source).parent)
    never = "the cache holds only its model_index.json, which diffusers fetches before the "
    # The check's fast path (no worker) ...
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["models"]}
    assert rows["absent"]["state"] == "not-cached" and "unfinished" not in rows["absent"]
    assert rows["absent"]["reason"].startswith(never), rows["absent"]
    status, said, _ = _needed(monkeypatch, capsys, source, "--json")
    assert status == 1
    absent = {r["name"]: r for r in said["needed"]}["absent"]
    assert absent["state"] == "not-cached" and "unfinished" not in absent
    assert absent["reason"].startswith(never), absent
    # ... and the library's look (``--sizes`` asks the worker), in the
    # person's cache, where the index is one file of nine already there.
    status, said, _ = _needed(monkeypatch, capsys, source, "--json", "--sizes")
    assert status == 1
    absent = {r["name"]: r for r in said["needed"]}["absent"]
    assert absent["reason"].startswith(never), absent
    assert absent["filesTotal"] == 9 and _dry_folders(tmp_path) == []
    look = [e for e in _log_of(tmp_path) if e["event"] == "hub.dry_run"][-1]
    assert look["repo"] == str(repo) and look["cached"] == ["model_index.json"]
    (tmp_path / "config" / "wfpy" / "connectors.toml").write_text("")
    with pytest.raises(ModelsMissing) as refused:
        _run(_flow(_illustrator("absent")), tmp_path, source)
    words = str(refused.value)
    assert "The model 'absent' (org/absent) is not on this machine. Agent 'i' needs it." in words
    assert "Detail: not in the Hugging Face cache" in words
    assert "did not finish" not in words, words
    assert _cli(monkeypatch, "models", "pull", "absent", "--discard") == 0
    assert "nothing to remove" in capsys.readouterr().out
    assert [p.name for p in (repo / "snapshots").glob("*/*")] == ["model_index.json"]
    (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(
        "[models.absent]\ndownload = true\n"
    )
    assert _cli(monkeypatch, "models", "pull", "absent") == 0
    capsys.readouterr()
    assert list((repo / "snapshots").rglob("*.safetensors"))


@pytest.mark.parametrize("folder", ["none", "unfinished"])
def test_a_dry_look_asks_through_a_cache_of_its_own_only_where_the_model_has_no_folder(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    folder: str,
) -> None:
    """A model with no folder in the cache is looked at through a cache of
    the host's own, removed after, so no folder of it is left; one with a
    folder (an unfinished pull) is looked at in the person's cache, and the
    look says what is left of it."""
    _publish(tmp_path, "org/absent")
    _publish_lora(tmp_path, "org/style")
    (tmp_path / "tmp").mkdir()
    source = _flow_file(tmp_path, stub_python, TABLES, TMPDIR=str(tmp_path / "tmp"))
    repo = tmp_path / "hf" / "hub" / "models--org--absent"
    monkeypatch.chdir(Path(source).parent)
    if folder == "unfinished":
        (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(
            "[models.absent]\ndownload = true\n"
        )
        assert _cli(monkeypatch, "models", "pull", "absent") == 0
        (tmp_path / "config" / "wfpy" / "connectors.toml").write_text("")
        capsys.readouterr()
        # One weight file gone, as a pull stopped before it leaves the folder.
        (weights,) = [p for p in (repo / "snapshots").rglob("unet/*.safetensors")]
        blob = weights.resolve()
        weights.unlink()
        blob.unlink()
    status, said, err = _needed(monkeypatch, capsys, source, "--json", "--sizes")
    assert status == 1, err
    absent = {r["name"]: r for r in said["needed"]}["absent"]
    assert absent["state"] == "not-cached" and absent["filesTotal"] == 9, absent
    # The last look: a pull before it made one of its own.
    look = [
        e for e in _log_of(tmp_path) if e["event"] == "hub.dry_run" and e["model"] == "org/absent"
    ][-1]
    if folder == "none":
        # Through a cache of its own: model_index.json, fetched there first,
        # is what it holds; nothing of the model in the person's cache.
        assert not repo.exists()
        assert "/wfpy-scratch-" in look["repo"], look
        assert look["cached"] == ["model_index.json"]
    else:
        # In the person's cache: what is left is one file.
        assert Path(look["repo"]) == repo
        assert len(look["cached"]) == 8, look
    assert _dry_folders(tmp_path) == []


@pytest.mark.parametrize("end", ["ctrl-c", "download-killed"])
def test_a_dry_looks_own_cache_is_removed_however_it_ends(
    tmp_path: Path, stub_python: str, end: str
) -> None:
    """The cache of a dry look's own is removed when the look is stopped by
    a Ctrl-C of ``models needed --sizes`` (the host's cancel), and when its
    download process is killed (the look fails, the sizes unknown)."""
    _publish(tmp_path, "org/absent")
    _publish_lora(tmp_path, "org/style")
    gate = tmp_path / "gate"
    gate.mkdir()
    (tmp_path / "tmp").mkdir()
    source = _flow_file(
        tmp_path,
        stub_python,
        TABLES,
        TMPDIR=str(tmp_path / "tmp"),
        WFPY_STUB_GATE=str(gate),
        WFPY_STUB_GATED="index-fetched",
    )
    proc = _models_process(tmp_path, source, "needed", source, "--json", "--sizes")
    reached = gate / "index-fetched.reached"
    if end == "ctrl-c":
        _out, err = _stopped_at(proc, reached)
        assert proc.returncode == -signal.SIGINT, err[-3000:]
    else:
        try:
            deadline = time.monotonic() + 60
            while not reached.exists():
                assert proc.poll() is None, proc.communicate()
                assert time.monotonic() < deadline
                time.sleep(0.02)
            assert _dry_folders(tmp_path), "the look had no cache of its own"
            (pid,) = {int(x) for x in reached.read_text().split()}
            os.kill(pid, signal.SIGKILL)
            out, err = proc.communicate(timeout=60)
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
        assert proc.returncode == 1, err[-3000:]
        absent = {r["name"]: r for r in json.loads(out)["needed"]}["absent"]
        assert absent["state"] == "not-cached" and absent["filesTotal"] is None
    assert _dry_folders(tmp_path) == []
    assert not (tmp_path / "hf" / "hub" / "models--org--absent").exists()


def test_a_model_not_in_the_cache_is_said_in_wfpys_words_on_every_path(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A model never fetched is said in wfpy's words, the same whether the
    check's fast path (no worker) or the library's look (``--sizes``) found
    it so: never the hub's own text, advice to the code that called it
    ("outgoing traffic has been disabled ... pass 'local_files_only=False'"),
    in the JSON's ``reason`` (which the IDE's dialog shows), the line a
    person reads, or the run's refusal."""
    _publish(tmp_path, "org/absent")
    source = _flow_file(tmp_path, stub_python)
    folder = tmp_path / "hf" / "hub" / "models--org--absent"
    said_so = f"the cache has no folder of it ({folder})"
    reasons = []
    of_a_lora = f"the cache has no folder of it ({folder.with_name('models--org--style')})"
    for sizes in ((), ("--sizes",)):
        status, said, err = _needed(monkeypatch, capsys, source, "--json", *sizes)
        assert status == 1, err
        rows = {r["name"]: r for r in said["needed"]}
        reasons.append(rows["absent"]["reason"])
        assert rows["style"]["reason"] == of_a_lora
        status, text, err = _needed(monkeypatch, capsys, source, *sizes)
        assert status == 1 and said_so in text, text
        for words in ("local_files_only", "outgoing traffic", "Cannot find"):
            assert words not in text + err, text
    assert reasons == [said_so, said_so]
    with pytest.raises(ModelsMissing) as refused:
        _run(_flow(_illustrator("absent")), tmp_path, source)
    assert "outgoing traffic" not in str(refused.value)
    # A folder of the model with another revision only: said, in the
    # model's words (the LoRA's look says the same of a LoRA).
    snapshot = folder / "snapshots" / ("b" * 40)
    snapshot.mkdir(parents=True)
    (snapshot / "model_index.json").write_text("{}")
    (folder / "refs").mkdir()
    (folder / "refs" / "other").write_text("b" * 40)
    status, said, err = _needed(monkeypatch, capsys, source, "--json", "--sizes")
    reason = {r["name"]: r for r in said["needed"]}["absent"]["reason"]
    assert reason == (
        "it holds revision bbbbbbb of org/absent, not main: name the revision it holds in the "
        "model's table, or pull this one"
    ), reason


def test_the_pull_line_names_the_projects_root_not_the_workflows_folder(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A workflow in ``<project>/src``, its table in
    ``<project>/.wfpy/connectors.toml``: the pull's ``--workspace`` is the
    project's root as wfpy finds it, in the argv (which an IDE passes on as
    it is, the name before ``--workspace`` read) and in the printed line;
    run as it is, from anywhere, it fetches the model."""
    _publish(tmp_path, "org/absent")
    first = _flow_file(tmp_path, stub_python)
    root = Path(first).parent
    source = root / "src" / "flow.py"
    source.parent.mkdir()
    source.write_text(Path(first).read_text())
    Path(first).unlink()
    status, said, err = _needed(monkeypatch, capsys, str(source), "--json")
    assert status == 1, err
    pull = {r["name"]: r for r in said["needed"]}["absent"]["pull"]
    assert pull == ["wfpy", "models", "pull", "absent", "--workspace", str(root)]
    assert pull[pull.index("--workspace") - 1] == "absent"
    monkeypatch.chdir(tmp_path)
    status, text, err = _needed(monkeypatch, capsys, str(source))
    assert f"fetch it: wfpy models pull absent --workspace {root}\n" in text, text
    (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(
        "[models.absent]\ndownload = true\n"
    )
    assert _cli(monkeypatch, *pull[1:]) == 0, capsys.readouterr()
    capsys.readouterr()
    status, said, err = _needed(monkeypatch, capsys, str(source), "--json")
    assert {r["name"]: r for r in said["needed"]}["absent"]["state"] == "ready", said


def test_a_dry_look_held_past_download_stall_s_answers_its_sizes(
    tmp_path: Path, stub_python: str
) -> None:
    """A dry look (``models needed --sizes``) fetches nothing: its events say
    ``dryRun``, the client keeps it out of the download state, so a hub slow
    to give its plan (held 4 s here, twice ``download_stall_s``) is never
    stopped as a download that received nothing; the look answers its
    sizes, and no line of a download is written."""
    _publish(tmp_path, "org/absent")
    gate = tmp_path / "gate"
    gate.mkdir()
    source = _flow_file(
        tmp_path,
        stub_python,
        TABLES,
        host="download_stall_s = 2",
        WFPY_STUB_GATE=str(gate),
        WFPY_STUB_GATED="index-fetched",
    )
    proc = _models_process(tmp_path, source, "needed", source, "--json", "--sizes")
    try:
        reached = gate / "index-fetched.reached"
        deadline = time.monotonic() + 60
        while not reached.exists():
            assert proc.poll() is None, proc.communicate()
            assert time.monotonic() < deadline, "the dry look never reached the hub"
            time.sleep(0.02)
        time.sleep(4)
        (gate / "index-fetched.open").touch()
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == 1, err[-3000:]
    assert "download_stall_s" not in out + err and "received nothing" not in out + err, err
    assert "downloading" not in err, err[-3000:]
    absent = {r["name"]: r for r in json.loads(out)["needed"]}["absent"]
    assert absent["state"] == "not-cached" and absent["filesTotal"] == 9, absent
