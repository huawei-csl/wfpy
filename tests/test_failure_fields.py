"""A failed generation says itself in fields, beside its line (`wfpy._failure_fields`).

An editor offers what mends a failure from its fields, and shows its line. The
two are made of one object, and each row here holds one to the other: what a
field says, its part of the line says, word for word, and a secret is masked
in both. The rows of the end hold it for every failure this file drives.

`test_failure_lines.py` has the lines. The rows that need a stand-in of the
hub or a server of files are beside those: `test_generation_diffusers.py`,
`test_generation_sound.py`, `test_engine_pull.py`, `test_listed_files.py`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

import diffusers_engine
from test_failure_lines import (
    ENGINE_TOML,
    HOST,
    LABEL,
    SEEN,
    _command,
    _missing,
    _no_connectors_of_this_machine,
    _run,
    _tokenizer,
)
from wfpy import _engines, _failure_fields, _generation_runtime
from wfpy import _model_host as host_program
from wfpy._agent_text import HostText
from wfpy._failure_fields import MOST_CHARS, fields_of, parts_read
from wfpy._model_host import HostError, InParts
from wfpy._model_host_client import (
    ModelHostDied,
    ModelHostError,
    ModelHostInterrupted,
    ModelHostTimeout,
)
from wfpy.connectors import HostTable, LoraTable, ModelTable, Told

driver = diffusers_engine.code

_no_connectors_of_this_machine = _no_connectors_of_this_machine

PYTHON = {"path": sys.executable, "version": ".".join(map(str, sys.version_info[:3]))}


def _pip(*packages: str) -> str:
    return shlex.join([sys.executable, "-m", "pip", "install", *packages])


def held_to_its_line(fields: dict[str, Any], line: str, which: bool = True) -> None:
    """What the fields say is what the line says, a mask included. ``which``:
    the line says behind the reason what it was, as it does but where wfpy
    refuses an input or a setting."""
    said = " ".join(line.split())
    for name in ("reason", "fix", "detail"):
        for each in str(fields.get(name) or "").splitlines():
            assert " ".join(each.split()) in said, (name, each, line)
    for name in ("page", "address", "file"):
        assert str(fields.get(name) or "") in said, (name, line)
    if "store" in fields:  # wfpy's own sentence of a model that is not here
        which = False
    assert (" This was the engine '" in said) is which
    if which:
        model = f"engine '{fields['engine']}' with the model '{fields['model']['name']}'"
        assert model in said and f"on the host '{fields['host']}'" in said
    assert fields.get("lora", {}).get("name", "") in said
    assert all(package in said for package in fields.get("packages", []))
    if "command" in fields and fields["command"] not in said:
        # The line says what to install and for which Python; the field, how.
        assert shlex.split(fields["command"]) == [
            sys.executable, "-m", "pip", "install", *fields["packages"]
        ]  # fmt: skip


def held_back(error: BaseException, runs: Path, not_done: str) -> dict[str, Any]:
    """The fields of a firing that kept a secret of the person's here
    (`wfpy._secret_pairs`). They are the whole line, word for word and in its
    order, behind the agent's name: why, what to do, and what a host that
    looked had said. None is a way to fetch it, since none does before the
    person has said where the secret goes. The run's record and its firing
    have them as well."""
    fields = fields_of(error)
    agent, _, said = " ".join(str(error).split()).partition(": ")
    detail = f"Detail: {fields['detail']}" if "detail" in fields else ""
    assert said == " ".join(f"{fields['reason']} {fields['fix']} {detail}".split()), agent
    assert fields["reason"].startswith(f"the {not_done}"), fields
    assert not {"pull", "command"} & set(fields), fields
    record = max(runs.rglob("run.wf-run.json"), key=lambda file: file.stat().st_mtime_ns)
    recorded = json.loads(record.read_text())["error"]
    (firing,) = recorded["firingsFailedOrStopped"]
    assert fields.items() <= recorded.items() and fields.items() <= firing.items()
    return fields


# ── A run: its record and its firing ──────────────────────────────────────


@pytest.mark.parametrize(
    "code",
    ["out-of-memory", "no-memory", "bad-options", "bad-input", "device-unsupported",
     "unsafe-model", "unsupported-pipeline", "download-failed", "no-access", "engine-missing",
     "blank-output", "failed", "not-cached"],
)  # fmt: skip
def test_the_record_says_a_failure_in_fields_whatever_its_code(tmp_path: Path, code: str) -> None:
    said, error = _run(tmp_path, code, "x")
    assert (error["code"], error["engine"], error["host"]) == (code, "fake", "default")
    assert error["model"] == {"name": "fails", "id": "fails", "revision": None}
    held_to_its_line(error, said)
    # The reason alone: not whose it is, nor what the line has behind it.
    assert "painter" not in error["reason"] and "This was the engine" not in error["reason"]
    (firing,) = error["firingsFailedOrStopped"]
    its_own = ("instance", "entityInstanceName", "entityInstancePath", "fire", "outcome", "error")
    fields = {name: value for name, value in firing.items() if name not in its_own}
    assert fields and fields == {name: error[name] for name in fields}
    assert set(fields) >= {"code", "engine", "host", "model", "reason"}
    if code == "not-cached":
        project = tmp_path / "project"
        # As `wfpy models needed --json` gives it: from any folder.
        pull = ["wfpy", "models", "pull", "fails", "--workspace", str(project)]
        assert (error["store"], error["pull"]) == ("hub", pull)
        assert error["command"] == "wfpy models pull fails"
        assert error["fix"].splitlines()[:2] == [
            "Fetch it first: wfpy models pull fails",
            "Or let this run download it: wfpy run flow.py --allow-model-download",
        ]
        assert error["fix"].splitlines()[2].startswith("Or allow it on this machine: download = ")
        assert error["reason"].endswith("and this run may not download it.")
    else:
        assert not {"pull", "store", "fix", "command"} & set(error)


@pytest.mark.parametrize("missing", ["package", "python", "code"])
def test_what_an_engine_lacks_is_said_from_its_models_process(tmp_path: Path, missing: str) -> None:
    """The whole way: the model's process, its host, wfpy, the run's record."""
    command = _command(tmp_path, "mine", "x")
    engine = tmp_path / "project" / "engines" / "mine"
    tables = {
        "package": '[[packages]]\nmodule = "not_here"\npip = "not-here>=2"\n'
        '[[packages]]\nmodule = "nor_here"\nsay = "Ask for it at the desk."\n',
        "python": "",
        "code": "",
    }
    top = 'python = ">=3.99"\n' if missing == "python" else ""
    data = top + ENGINE_TOML.replace("\n[makes", f"\n{tables[missing]}[makes", 1)
    (engine / "engine.toml").write_text(data)
    if missing == "code":
        (engine / "engine.py").write_text("x = {}['ear']\n")
    said, error = _run_again(command, tmp_path)
    held_to_its_line(error, said)
    assert (error["code"], error["python"]) == ("engine-missing", PYTHON)
    if missing == "package":
        assert (error["case"], error["packages"]) == ("libraries", ["not-here>=2", "nor_here"])
        assert "command" not in error  # it would install one of the two
        assert error["fix"].splitlines() == [
            "If another Python has them, name that one in [hosts.default] python =",
            "First, nor_here: Ask for it at the desk.",
            f"Then install the other: {sys.executable} -m pip install 'not-here>=2'",
        ]
        assert error["reason"].endswith("which the model host 'default' does not have.")
    elif missing == "python":
        assert error["case"] == "python-too-old" and "command" not in error
        assert error["fix"] == "Name another one in [hosts.default] python ="
    else:
        assert error["case"] == "engine-code" and "KeyError: 'ear'" in error["detail"]


def _run_again(command: list[str], tmp_path: Path) -> tuple[str, dict[str, Any]]:
    project = tmp_path / "project"
    done = subprocess.run(command, capture_output=True, text=True, cwd=project, timeout=120)
    assert done.returncode == 1, done.stderr
    record = json.loads((project / "out" / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    return done.stderr[done.stderr.rindex("Error: painter:") + 7 :], record["error"]


def test_the_cause_of_a_stop_is_the_firing_that_failed_with_its_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Two generations at a Ctrl-C: the stop cancels one, whose error ends
    the run, and the other fails after it. The cause is the other's."""
    from wfpy import File, Port, _stop_runtime, agent, connect, run, workflow

    stops: list[Any] = []
    first_init = _stop_runtime.StopRequest.__init__

    def recorded(self: Any) -> None:
        first_init(self)
        stops.append(self)

    class Ports:
        Go = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")

    One = agent(prompt="x", transport="local", model="fake")(type("One", (), {"Ports": Ports}))
    Two = agent(prompt="y", transport="local", model="fake")(type("Two", (), {"Ports": Ports}))

    @workflow(inputs={"Go": str}, outputs={"A": File, "B": File}, max_workers=2)
    def flow() -> None:
        one, two = One(), Two()
        connect("Go", one.Go)
        connect("Go", two.Go)
        connect(one.Picture, "A")
        connect(two.Picture, "B")

    began = threading.Barrier(2)

    def invoke(*args: Any, **kwargs: Any) -> Any:
        if began.wait(60) == 0:
            stops[-1].request()  # what the Ctrl-C's handler does
            return "", [], ModelHostInterrupted("the run was interrupted"), {}
        ends = time.monotonic() + 60
        while not stops[-1].not_well and time.monotonic() < ends:
            time.sleep(0.01)
        return "", [], _failed(ModelHostError("out-of-memory", "the card is full")), {}

    monkeypatch.setattr(_stop_runtime.StopRequest, "__init__", recorded)
    monkeypatch.setattr("wfpy.runner._invoke_agent", invoke)
    with pytest.raises(KeyboardInterrupt):
        run(flow, {"Go": "go"}, out_dir=str(tmp_path / "out"), run_id="r")
    record = json.loads((tmp_path / "out" / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    cause = record["error"]["cause"]
    (failed,) = [f for f in record["error"]["firingsFailedOrStopped"] if f["outcome"] == "failed"]
    fields = ("code", "engine", "model", "host", "reason")
    assert [cause[name] for name in fields] == [failed[name] for name in fields]
    assert (cause["code"], cause["reason"]) == ("out-of-memory", "the card is full")


# ── What the host words ───────────────────────────────────────────────────


def _peft(folder: Path) -> Any:
    pipe = SimpleNamespace(load_lora_weights=lambda *_: None)
    lora = {"name": "ink", "model": "org/ink", "file": str(folder / "ink")}
    job: Any = SimpleNamespace(host={"name": HOST.name})
    driver._load_lora(SimpleNamespace(adapters={}), pipe, lora, "wfpy_ink", "m", job)


def _gated(token: str | None, **request: Any) -> Callable[[Path], Any]:
    class GatedRepoError(Exception):
        pass

    def ask(folder: Path) -> Any:
        given = {"model": "org/m", "tokenEnv": token, **request}
        refused = GatedRepoError("403: ask for access")
        raise driver.Refused(*driver._download_failure(refused, given))

    return ask


def _broken(folder: Path) -> Any:
    class Library:
        def __getattr__(self, name: str) -> Any:
            raise RuntimeError("no module 'x'")

    driver._import_classes(Library(), {}, "WanPipeline", LABEL, "default")


def _needs_torchsde(_: Path) -> Any:
    index = {"_class_name": "StableAudioPipeline", "scheduler": ["d", "DPMSolverSDEScheduler"]}
    refused = driver.refused_before_load(None, {}, index, lambda: None, LABEL, "default")
    raise refused.errors["packages"]


SOUNDS = [{"path": "a.mp3"}]
#: To install the package again would mend nothing.
NO_FFMPEG = "the package imageio-ffmpeg is installed there, and gives no ffmpeg."


@pytest.mark.parametrize(
    ("ask", "installed", "facts", "reason", "fix"),
    [
        (_missing(3, 12), (),
         # No command to offer: PyTorch comes first, by hand.
         {"case": "libraries", "packages": ["torch", "diffusers>=0.43"], "command": None},
         "the engine 'diffusers' needs torch, diffusers, which the model host 'default' does not "
         "have.", "If another Python has them, name that one in [hosts.default] python =\n"
         "First, torch: PyTorch, the build for your card: https://pytorch.org\n"
         "Then install the other: " + _pip("diffusers>=0.43")),
        (_missing(3, 10), (),
         {"case": "python-too-old", "packages": ["torch", "diffusers>=0.43"], "command": None},
         "the engine 'diffusers' needs Python 3.11 or newer, and the model host 'default' runs "
         "Python 3.10 (", "Name one that has torch, diffusers>=0.43 in [hosts.default] python ="),
        (_tokenizer, (),
         {"case": "tokenizer", "packages": ["sentencepiece", "protobuf"],
          "command": _pip("sentencepiece", "protobuf")},
         "this host cannot read the model's tokenizer: its tokenizer is a SentencePiece file",
         "install wfpy[local] in it (or sentencepiece protobuf, where wfpy is not installed)"),
        (_tokenizer, ("sentencepiece",),
         {"case": "tokenizer", "packages": ["protobuf"], "command": _pip("protobuf")},
         "this host cannot read the model's tokenizer:", "install wfpy[local] in it (or protobuf"),
        (lambda _: driver._check_mp4_writer(HOST), (),
         {"case": "video-writer", "packages": ["imageio", "imageio-ffmpeg"],
          "command": _pip("imageio", "imageio-ffmpeg")},
         "this host cannot write the video: an .mp4 file is written through imageio's ffmpeg",
         "install wfpy[video] in it (or imageio imageio-ffmpeg, where wfpy is not installed), or"),
        (lambda _: driver._check_mp4_writer(HOST), ("imageio", "imageio_ffmpeg"),
         {"case": "no-ffmpeg", "packages": None, "command": None},
         f"model host 'default' cannot write an .mp4 file: {NO_FFMPEG}",
         "Install ffmpeg on that machine, or name one with IMAGEIO_FFMPEG_EXE in the host's env, "
         "or give the output port the extension .gif"),
        (lambda _: host_program._check_sound_writer(HOST, SOUNDS), (),
         {"case": "sound-writer", "packages": ["imageio-ffmpeg"],
          "command": _pip("imageio-ffmpeg")},
         "model host 'default' cannot write a .mp3 file: it has no ffmpeg.",
         f"Install it with: {_pip('imageio-ffmpeg')}, or give the output port"),
        (lambda _: host_program._check_sound_writer(HOST, SOUNDS), ("imageio_ffmpeg",),
         {"case": "no-ffmpeg", "packages": None, "command": None},
         f"model host 'default' cannot write a .mp3 file: {NO_FFMPEG}",
         "Install ffmpeg on that machine, or name one with IMAGEIO_FFMPEG_EXE in the host's env, "
         "or give the output port the extension .wav, which wfpy writes itself."),
        (_peft, (),
         {"case": "lora", "packages": ["peft"], "command": _pip("peft"), "lora": None},
         "diffusers loads a LoRA through peft, which is not installed for this interpreter",
         "install peft (wfpy is tested with peft 0.22) in it, or remove options['loras']"),
        (_broken, (),
         {"case": "does-not-import", "packages": None, "command": None},
         "this model cannot load on model host 'default': the library could not import its code.",
         "A Python package of that host may be broken; reinstall it."),
        (_needs_torchsde, (),
         {"case": "package", "packages": ["torchsde"], "command": _pip("torchsde")},
         "model host 'default' is missing the Python package 'torchsde', which this model needs.",
         f"Install it with: {_pip('torchsde')}"),
    ],
)  # fmt: skip
def test_what_a_host_lacks_is_in_fields(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ask: Callable[[Path], Any],
    installed: tuple[str, ...], facts: dict[str, Any], reason: str, fix: str,
) -> None:  # fmt: skip
    """Each way a host is without a library (``engine-missing``), by its case."""
    for asked in (driver, host_program):  # the host's file writes a sound
        monkeypatch.setattr(asked, "_found", lambda module: module in installed)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    find = driver.importlib.util.find_spec
    monkeypatch.setattr(
        driver.importlib.util, "find_spec", lambda name: None if name == "peft" else find(name)
    )
    fields, line = _through(ask, tmp_path)
    assert {name: fields.get(name) for name in facts} == facts
    assert fields["code"] == "engine-missing"
    assert fields["reason"].startswith(reason) and fields["fix"].startswith(fix), fields
    assert fields["python"]["path"] == sys.executable
    # Which Python it is, in a command or beside the host.
    assert sys.executable in line
    held_to_its_line(fields, line)


def _through(ask: Callable[[Path], Any], folder: Path) -> tuple[dict[str, Any], str]:
    """The fields and the line of a driver's failure, on its whole way: a
    model's process, its host, and wfpy, by the lines of the protocol."""
    with pytest.raises(HostError) as raised:
        diffusers_engine.as_its_process_says(ask, folder)
    sent = json.loads(json.dumps(host_program._error_said(raised.value)))
    sent = json.loads(json.dumps(host_program._error_of(sent).in_reply()))
    exc = ModelHostError(
        sent["code"], sent["message"], lora=sent.get("lora"),
        parts=parts_read(sent.get("parts"), str),
    )  # fmt: skip
    assert str(exc) == str(raised.value)
    said = _failed(exc)
    return fields_of(said), str(said)


def _of_the_hub(name: str, model: str, **more: Any) -> ModelTable:
    """A model's table with the engine that a file which names none gives it."""
    return ModelTable(name, model=model, runs_on=_engines.driver(), **more)


def _failed(exc: Exception, **more: Any) -> Exception:
    """As a firing of the agent ``painter`` raises it."""
    vega = _of_the_hub("vega", "segmind/Segmind-Vega", token_env="THE_HUB")
    ink = LoraTable("ink", model="org/ink", weight_name="ink.safetensors", token_env="INKS")
    return _generation_runtime._with_context(
        exc, "painter", vega, "7714c43d0", [(ink, 1.0)], "default", **more
    )


@pytest.mark.parametrize("token", [None, "THE_HUB"])
@pytest.mark.parametrize("request_", [{"name": "vega"}, {"kind": "lora", "name": "ink"}])
def test_a_page_to_open_is_a_field_and_a_tokens_variable_is_named_in_what_to_do(
    tmp_path: Path, token: str | None, request_: dict[str, Any]
) -> None:
    """Which variable holds the token the hub refused, and what to set where
    there is none: in the fields as in the line."""
    fields, line = _through(_gated(token, **request_), tmp_path)
    page = "https://huggingface.co/org/m"
    assert (fields["code"], fields["page"]) == ("no-access", page)
    assert (token or "HF_TOKEN") in line
    assert fields["detail"] == "403: ask for access"
    held_to_its_line(fields, line)
    if token:
        assert fields["reason"].startswith(
            "The hub refused the token in THE_HUB for the model org/m. The "
        )
        assert fields["fix"] == (
            f"Open {page} while signed in as that account, and accept the licence. Then try again."
        )
    else:
        table = "[loras.ink]" if "kind" in request_ else "[models.vega]"
        assert fields["reason"].startswith("The model org/m is gated: ")
        assert fields["fix"] == (
            f"Open {page} while signed in, and accept the licence. Then make a read token at "
            "https://huggingface.co/settings/tokens, put it in a variable of the host's "
            "environment (HF_TOKEN, for example), and name that variable in "
            f'{table}: token_env = "HF_TOKEN".'
        )


def test_a_variable_that_is_not_set_is_named(tmp_path: Path) -> None:
    def ask(_: Path) -> Any:
        host_program._run_download({"model": "org/m", "tokenEnv": "THE_HUB"}, job, "*.part")

    job: Any = SimpleNamespace(host=HOST)
    fields, line = _through(ask, tmp_path)
    assert line.startswith("painter: token_env names THE_HUB, which is not set in the environment")
    assert fields["code"] == "download-failed"
    assert fields["reason"] == (
        "token_env names THE_HUB, which is not set in the environment of host 'default'"
    )
    held_to_its_line(fields, line)
    assert fields["fix"] == "set it, or remove token_env if org/m needs no token"


# ── What wfpy words ───────────────────────────────────────────────────────


def test_a_lora_that_is_not_here_is_named_beside_its_model() -> None:
    exc = ModelHostError("not-cached", "LoRA 'ink' (org/ink) is not in the cache", lora="ink")
    said = _failed(exc, source="/x/flow.py", fetch_to=HostTable(name="default"))
    fields = fields_of(said)
    held_to_its_line(fields, str(said))
    assert fields["lora"] == {"name": "ink", "id": "org/ink"}
    model = {"name": "vega", "id": "segmind/Segmind-Vega", "revision": "7714c43d0"}
    assert (fields["model"], fields["store"]) == (model, "hub")
    assert fields["reason"] == "LoRA 'ink' (org/ink) is not in the cache"
    assert fields["command"] == "wfpy models pull --lora ink"
    assert fields["pull"][:5] == ["wfpy", "models", "pull", "--lora", "ink"]
    # Into the cache of the host that lacks it.
    big, vega = HostTable(name="big"), _of_the_hub("vega", "org/vega")
    said = _generation_runtime._with_context(exc, "painter", vega, None, [], "big", fetch_to=big)
    pull = ["wfpy", "models", "pull", "--lora", "ink", "--host", "big"]
    assert (fields_of(said)["pull"], fields_of(said)["command"]) == (pull, " ".join(pull))
    assert " ".join(pull) in str(said)
    # A LoRA the message alone names, by its repository, is the same one.
    fields = fields_of(_failed(ModelHostError("failed", "org/ink, ink.safetensors: it is empty")))
    assert (fields["lora"], fields["reason"]) == ({"name": "ink", "id": "org/ink"}, "it is empty")


def test_a_model_whose_name_has_a_space_is_pulled_by_the_line_as_by_the_field() -> None:
    exc = ModelHostError("not-cached", "why")
    table = _of_the_hub("two words", "org/m")
    said = _generation_runtime._with_context(
        exc, "painter", table, None, [], "default", fetch_to=HostTable(name="default")
    )
    fields = fields_of(said)
    held_to_its_line(fields, str(said))
    assert fields["command"] == "wfpy models pull 'two words'"
    assert fields["pull"] == ["wfpy", "models", "pull", "two words"]
    assert fields["host"] in str(said) and fields["model"]["id"] in str(said)


@pytest.mark.parametrize("kind", [ModelHostDied, ModelHostTimeout])
def test_a_host_that_gave_no_answer_has_every_field_but_a_code(kind: Any) -> None:
    said = _failed(kind("model host 'default' (pid 7) ended by signal 9"))
    assert isinstance(said, kind)
    fields = fields_of(said)
    held_to_its_line(fields, str(said))
    assert set(fields) == {"engine", "model", "host", "reason"}


def test_a_refusal_in_plain_words_is_in_the_same_fields() -> None:
    refused = Told("There is no engine.", "Install it.", command="pip install x", detail="why")
    assert fields_of(refused) == {
        "reason": "There is no engine.", "fix": "Install it.", "command": "pip install x",
        "detail": "why",
    }  # fmt: skip
    assert fields_of(Told("It is not here.")) == {"reason": "It is not here."}
    assert fields_of(ValueError("any other")) == {}


def test_the_document_has_each_field_and_each_case() -> None:
    root = Path(__file__).resolve().parent.parent
    text = (root / "docs" / "model-downloads.md").read_text(encoding="utf-8")
    part = text[text.index("## A failed generation, in fields") :]
    part = part[: part.index("## Finding a model")]
    fields_table, by_code, cases_table = re.findall(r"(?:^\|.*\n)+", part, re.MULTILINE)
    column = {
        name: re.findall(rf"^\|{'[^|]*[|]' * at} ((?:`[^`]+`(?:, )?)+) \|", table, re.MULTILINE)
        for name, at, table in (
            ("fields", 0, fields_table), ("more", 1, by_code), ("cases", 0, cases_table),
        )
    }  # fmt: skip
    said = {name: set(re.findall(r"`([^`]+)`", " ".join(rows))) for name, rows in column.items()}
    whole = _failure_fields.FailedGeneration(
        instance="a", said="b, c, d", engine="e", model={"name": "m"}, host="h", code="c",
        lora={"name": "l"}, parts={"fix": "c", "detail": "d"}, engine_code="x",
    )  # fmt: skip
    assert said["fields"] == {*whole.fields(), "command"}
    of_a_model_not_here = {"pull", "store"}
    known = {*_failure_fields._WHOLE, "packages", "python", *of_a_model_not_here}
    assert said["more"] == known - {"command"}
    # The cases, as the host writes them.
    files = [Path(module.__file__) for module in (host_program, driver)]
    trees = [ast.parse(file.read_text(encoding="utf-8")) for file in files]
    written = {"package"}  # `packages_refused` has it from its facts
    for node in (node for tree in trees for node in ast.walk(tree)):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") in ("InParts", "Said"):
            for given in (k.value for k in node.keywords if k.arg == "case"):
                ends = [given.body, given.orelse] if isinstance(given, ast.IfExp) else [given]
                written |= {end.value for end in ends if isinstance(end, ast.Constant)}
    assert said["cases"] - {"case"} == written  # the head of the table


# ── What no field holds ───────────────────────────────────────────────────


def test_a_secret_is_masked_in_a_field_as_in_the_line_and_its_variable_is_named(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOON_TOKEN", "tok-1234567890abcdef")
    prompt = "no-access|It refused tok-1234567890abcdef, of MOON_TOKEN."
    said, error = _run(tmp_path, "mine", prompt)
    assert "It refused <MOON_TOKEN>, of MOON_TOKEN." in said
    assert error["reason"] == "It refused <MOON_TOKEN>, of MOON_TOKEN."
    (firing,) = error["firingsFailedOrStopped"]
    assert firing["reason"] == error["reason"] and "tok-123" not in json.dumps(error)


def test_a_secret_in_what_the_host_worded_is_in_no_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The parts of a message come beside it, and are masked as it is."""
    monkeypatch.setenv("MOON_TOKEN", "tok-1234567890abcdef")
    command = _command(tmp_path, "mine", "x")
    code = tmp_path / "project" / "engines" / "mine" / "engine.py"
    code.write_text('raise RuntimeError("no luck with tok-1234567890abcdef")\n')
    said, error = _run_again(command, tmp_path)
    assert "no luck with <MOON_TOKEN>" in said
    assert "no luck with <MOON_TOKEN>" in error["detail"] and "tok-123" not in json.dumps(error)


@pytest.mark.parametrize(
    "said",
    [
        "Set MAX_TOKENS lower, or the KEY_FRAMES higher.",
        'token_env names NPM_TOKEN; write token_env = "THE_HUB" in [models.vega].',
        "it sent <moon_token> to <card>, and API_KEY is ...",
    ],
)
def test_a_field_leaves_no_word_of_its_line_out(said: str) -> None:
    """A name in capitals may be a variable's, a setting's or an option's: the
    person needs it to act, and a value alone is masked."""
    failed = _failed(ModelHostError("failed", said, parts={"fix": said, "detail": said}))
    fields = fields_of(failed)
    assert [fields[name] for name in ("reason", "fix", "detail")] == [said] * 3
    held_to_its_line(fields, str(failed))


def test_each_text_has_a_bound_and_a_command_is_whole_or_left_out() -> None:
    long = "a" * 3 * MOST_CHARS
    parts = {"fix": long, "detail": long, "command": long, "page": long, "packages": ["x"] * 900}
    fields = fields_of(_failed(ModelHostError("failed", long, parts=parts)))
    for name in ("reason", "fix", "detail"):
        assert MOST_CHARS <= len(fields[name]) < MOST_CHARS + 10 and " [cut] " in fields[name]
    assert "command" not in fields and "page" not in fields
    assert len(fields["packages"]) == _failure_fields.MOST_PACKAGES
    # The host cuts what it sends, so that no reply is past the line's limit.
    reply = HostError("failed", InParts(("reason", long), ("fix", long))).in_reply()
    assert len(json.dumps(reply)) < 4 * MOST_CHARS


def test_what_another_interpreter_said_is_held_to_its_types() -> None:
    given = {
        "reason": 7, "fix": "do it", "packages": ["a", 3], "python": {"path": "/p", "more": 1},
        "store": "hub", "pull": ["rm"], "case": None,
    }  # fmt: skip
    assert parts_read(given, str.upper) == {
        "fix": "DO IT", "packages": ["A"], "python": {"path": "/P", "version": ""},
    }  # fmt: skip
    assert parts_read(["reason"], str) == {} == parts_read(None, str)


def test_a_mask_keeps_the_parts_of_a_failure() -> None:
    """An image server's failure is masked whole as it leaves: a refusal of
    its setting keeps its fix and its command as fields of their own."""
    from wfpy._failure_fields import FailedGeneration
    from wfpy._http_media_runtime import _Said

    said = _Said()
    said.key(SECRET)
    parts = InParts(
        ("reason", f"it was asked with {SECRET}"),
        ("fix", f"\n  write {SECRET} elsewhere"),
        command=f"echo {SECRET}",
    )
    failure = FailedGeneration("painter", parts, model={"name": SECRET}, says_which=False)
    masked = failure.masked(said.value)
    hidden = said.text(SECRET)
    assert SECRET not in hidden + masked.line() + json.dumps(masked.fields())
    assert masked.line() == f"painter: it was asked with {hidden}\n  write {hidden} elsewhere"
    assert masked.fields() == {
        "model": {"name": hidden},
        "reason": f"it was asked with {hidden}",
        "fix": f"write {hidden} elsewhere",
        "command": f"echo {hidden}",
    }


def test_a_part_is_said_by_the_line_and_by_its_field_alone() -> None:
    said = InParts(
        ("", "host 'x': "), ("reason", "no "), ("reason", "MY_KEY"), ("reason", " here."),
        ("fix", "\n  one"), ("", "      "), ("fix", " way\n  two"), case="k", packages=None,
    )  # fmt: skip
    assert str(said) == "host 'x': no MY_KEY here.\n  one       way\n  two"
    assert said.fields() == {"reason": "no MY_KEY here.", "fix": "one way\ntwo", "case": "k"}
    assert str(said.after("who: ")).startswith("who: host 'x'")
    assert said.after("who: ").with_detail("d").fields() == {**said.fields(), "detail": "d"}


@pytest.mark.skipif(os.name != "posix", reason="the shell's words")
@pytest.mark.parametrize("folder", ["a folder", "python (3.12)", "it's; here"])
@pytest.mark.parametrize("case", ["sound-writer", "video-writer", "lora", "tokenizer", "package"])
def test_the_command_that_installs_is_words_of_a_shell(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folder: str, case: str
) -> None:
    """Whatever the interpreter's path holds, a shell runs the command as it
    is written: this one starts that interpreter, which says what it got."""
    python = tmp_path / folder / "python"
    python.parent.mkdir()
    python.write_text('#!/bin/sh\nprintf "%s|" "$0" "$@"\n')
    python.chmod(0o755)
    for asked in (driver, host_program):
        monkeypatch.setattr(asked, "_found", lambda module: False)
    monkeypatch.setitem(sys.modules, "imageio_ffmpeg", None)
    find = driver.importlib.util.find_spec
    monkeypatch.setattr(
        driver.importlib.util, "find_spec", lambda name: None if name == "peft" else find(name)
    )
    monkeypatch.setattr(sys, "executable", str(python))
    asks: dict[str, tuple[Callable[[Path], Any], list[str]]] = {
        "sound-writer": (
            lambda _: host_program._check_sound_writer(HOST, SOUNDS), ["imageio-ffmpeg"]
        ),
        "video-writer": (lambda _: driver._check_mp4_writer(HOST), ["imageio", "imageio-ffmpeg"]),
        "lora": (_peft, ["peft"]),
        "tokenizer": (_tokenizer, ["sentencepiece", "protobuf"]),
        "package": (_needs_torchsde, ["torchsde"]),
    }
    ask, packages = asks[case]
    fields, line = _through(ask, tmp_path)
    assert (fields["case"], fields["packages"]) == (case, packages)
    argv = [str(python), "-m", "pip", "install", *packages]
    assert shlex.split(fields["command"]) == argv
    ran = subprocess.run(["sh", "-c", fields["command"]], capture_output=True, text=True)
    assert (ran.returncode, ran.stdout) == (0, "|".join(argv) + "|"), ran.stderr
    held_to_its_line(fields, line)
    # The path of the interpreter stands behind what is wrong.
    assert str(python) not in line[:SEEN]


# ── What wfpy itself refuses in a generation's firing ─────────────────────


_OWN: dict[str, tuple[str, str, dict[str, Any], str]] = {
    # what goes wrong: (the tables, the options, the fields beside, the reason)
    "no file": ("", "", {"code": "bad-input", "host": "default"},
                "the file of the image input 'Photo' does not exist: "),
    "a folder": ("", "", {"code": "bad-input", "host": "default"},
                 "the image input 'Photo' was given a folder, not a file: "),
    "no text": ("", "", {"code": "bad-input", "host": "default"},
                "input 'Notes' is a text input of the prompt, and its file is binary"),
    "a host of no table": ('host = "gpu2"', "", {"host": "gpu2"},
                           "[models.mine] runs on host 'gpu2', which no [hosts.*] table declares"),
    "a LoRA of no table": ("", "'loras': {'ink': 1.0}",
                           {"code": "bad-options", "lora": {"name": "ink", "id": "ink"}},
                           "options['loras'] names 'ink', which is no [loras.*] table"),
    "a LoRA of another kind": (
        "", "'loras': {'LORA': 1.0}", {"code": "bad-options"},
        "options['loras'] names a file that is not a .safetensors file, and wfpy reads no other "
        "kind of weights: "),
}  # fmt: skip


def _declares(tmp_path: Path, tables: str) -> None:
    """A project below ``tmp_path``, where the home folder of these tests is."""
    (tmp_path / "project" / ".wfpy").mkdir(parents=True)
    (tmp_path / "project" / ".wfpy" / "connectors.toml").write_text(tables)


def _own_flow(options: str) -> Any:
    from wfpy import File, Port, agent, connect, workflow

    @agent(prompt="{in.Notes}", transport="local", model="mine",
           options=ast.literal_eval("{" + options + "}"))  # fmt: skip
    class Painter:
        class Ports:
            Notes = Port[File](direction="in")
            Photo = Port[File](direction="in", ext=".png")
            Picture = Port[File](direction="out", ext=".png")

    @workflow(inputs={"Notes": File, "Photo": File}, outputs={"Picture": File})
    def flow() -> None:
        painter = Painter()
        connect("Notes", painter.Notes)
        connect("Photo", painter.Photo)
        connect(painter.Picture, "Picture")

    return flow


def _fires(tmp_path: Path, flow: Any, inputs: dict[str, str]) -> tuple[Exception, dict[str, Any]]:
    """The error of the run, and its record's."""
    from wfpy import run

    with pytest.raises(Exception) as raised:
        run(flow, inputs, out_dir=str(tmp_path / "out"), run_id="r",
            source_path=str(tmp_path / "project" / "flow.py"))  # fmt: skip
    path = tmp_path / "out" / "r" / "run.wf-run.json"
    assert path.exists(), raised.value
    return raised.value, json.loads(path.read_text(encoding="utf-8"))["error"]


@pytest.mark.parametrize("what", list(_OWN))
def test_what_wfpy_refuses_in_a_firing_names_the_agent_and_has_fields(
    tmp_path: Path, what: str
) -> None:
    """Before a host is asked: said as a failure of the host is."""
    table, options, more, reason = _OWN[what]
    notes, photo = tmp_path / "notes.txt", tmp_path / "photo.png"
    notes.write_text("ink")
    photo.write_bytes(b"\x89PNG")
    lora = tmp_path / "ink.bin"
    lora.write_bytes(b"")
    if what == "no text":
        notes.write_bytes(b"%PDF-1.7\n" + b"\0\1\2" * 40)
    photo = {"no file": tmp_path / "nowhere.png", "a folder": tmp_path}.get(what, photo)
    _declares(tmp_path, f'[models.mine]\nengine = "fake"\n{table}')
    flow = _own_flow(options.replace("LORA", str(lora)))
    raised, error = _fires(tmp_path, flow, {"Notes": str(notes), "Photo": str(photo)})
    assert str(raised) == error["message"]
    assert error["message"].startswith(f"painter: {reason}"), error["message"]
    assert error["message"] == f"painter: {error['reason']}"
    model = {"name": "mine", "id": "mine", "revision": None}
    assert (error["engine"], error["model"]) == ("fake", model)
    assert {name: error.get(name) for name in more} == more
    assert ("code" in error) is ("code" in more)
    held_to_its_line(error, error["message"], which=False)
    (firing,) = error["firingsFailedOrStopped"]
    fields = fields_of(raised)
    assert fields == {name: firing[name] for name in fields} and firing["error"] == str(raised)


def test_a_model_of_no_table_at_a_firing_is_said_as_the_others() -> None:
    """`run()` refuses it before the run; a plan run without it does not."""
    unknown = _generation_runtime.UnknownModel("There is no model 'nope'.", "Add one.")
    said = _generation_runtime._with_context(
        unknown, "painter", None, None, [], "default", name="nope"
    )
    assert isinstance(said, _generation_runtime.UnknownModel)
    assert str(said) == "painter: there is no model 'nope'.\n  Add one."
    fields = fields_of(said)
    assert (fields["reason"], fields["fix"]) == ("there is no model 'nope'.", "Add one.")
    assert fields["model"]["name"] == "nope" and "engine" not in fields


def test_what_an_engine_does_not_do_is_said_as_the_others() -> None:
    unfit = [
        {"reason": "the engine 'e' makes no video.", "fix": "Name another model.", "command": None},
        {"reason": "it takes no sound.", "fix": "", "command": "wfpy engines list"},
    ]
    exc = _generation_runtime.UnfitForItsEngine("both", unfit)
    said = _failed(exc)
    assert str(said) == (
        "painter: the engine 'e' makes no video.\n  Name another model.\n"
        "it takes no sound.\n  wfpy engines list"
    )
    fields = fields_of(said)
    assert (fields["code"], fields["command"]) == ("bad-options", "wfpy engines list")
    held_to_its_line(fields, str(said), which=False)


@pytest.mark.parametrize("fault", [KeyError("ear"), OSError(28, "No space left on device")])
def test_a_fault_of_the_firing_outside_the_model_names_the_agent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, fault: Exception
) -> None:
    """In the runner's own part of it, where no host is asked."""

    def raises(*args: Any, **kwargs: Any) -> Any:
        raise fault

    monkeypatch.setattr("wfpy.runner._invoke_agent", raises)
    _declares(tmp_path, '[models.mine]\nengine = "fake"\n')
    for name in ("notes.txt", "photo.png"):
        (tmp_path / name).write_bytes(b"x")
    inputs = {"Notes": str(tmp_path / "notes.txt"), "Photo": str(tmp_path / "photo.png")}
    raised, error = _fires(tmp_path, _own_flow(""), inputs)
    says = {KeyError: "KeyError: 'ear'"}.get(type(fault), "[Errno 28] No space left on device")
    assert str(raised) == error["message"] and error["message"].startswith("painter: ")
    assert says in error["reason"] and error["model"]["name"] == "mine" and "code" not in error


# ── What a host of another machine may say ────────────────────────────────


@pytest.mark.parametrize("name", ["command", "page", "address", "file", "case"])
def test_a_field_a_program_uses_as_it_is_is_whole_or_left_out(name: str) -> None:
    right = {"page": "https://hub.example/m", "address": "http://a.example:80/x"}.get(name, "x y")
    wrong = [right + "\n rm", right + "\x1b[2J", right + "a" * MOST_CHARS, " \n"]
    if name in right or name in ("page", "address"):
        wrong += ["javascript:alert(1)", "file:///etc/passwd", "//hub.example", "http://["]
    for given in (right, *wrong):
        fields = fields_of(_failed(ModelHostError("failed", "no", parts={name: given})))
        assert fields.get(name) == (right if given == right else None), given


def test_the_packages_and_the_python_of_a_host_are_bounded() -> None:
    parts = {
        "packages": ["x" * 600_030, "torch>=2", "a\nb", "", *(f"p{n}" for n in range(900))],
        "python": {"path": "/p" * 100_000, "version": "3.12\x1b[2J"},
    }
    read = parts_read(json.loads(json.dumps(parts)), str)
    fields = fields_of(_failed(ModelHostError("engine-missing", "no", parts=read)))
    assert fields["packages"][:2] == ["torch>=2", "p0"]
    assert len(fields["packages"]) == _failure_fields.MOST_PACKAGES
    assert fields["python"] == {"path": "", "version": ""}
    assert len(json.dumps(fields)) < 3000
    # And a code and a name.
    exc = ModelHostError("c" * 9000, "no", lora="l" * 9000)
    assert len(json.dumps(fields_of(_failed(exc)))) < 3000


# ── A secret, in pieces ───────────────────────────────────────────────────


SECRET = "tok-1234567890abcdef"


@pytest.mark.parametrize(
    ("printed", "shown"),
    [
        ("tok-12345\n  67890abcdef", "<MOON_TOKEN>"),
        ("tok-12345\r\n\t67890abc def", "<MOON_TOKEN>"),
        ("t o k - 1 2 3 4 5 6 7 8 9 0 a b c d e f", "<MOON_TOKEN>"),
        (r"tok-12345\n  67890abcdef", "<MOON_TOKEN>"),
        ("tok%2D12345\n67890abcdef", "<MOON_TOKEN>"),
        # Beside a cut: the start of it, then the end of it.
        ("tok-1234567 [cut] so it goes", "<MOON_TOKEN> [cut] so it goes"),
        ("tok-12\n 34 [cut] so", "<MOON_TOKEN> [cut] so"),
        ("and so [cut] 67890abcdef.", "and so [cut] <MOON_TOKEN>."),
        ("tok-123 [cut] 7890\nabcdef.", "<MOON_TOKEN> [cut] <MOON_TOKEN>."),
        ("tok%2D1234%3 [cut] 390abcdef.", "<MOON_TOKEN> [cut] <MOON_TOKEN>."),
        # No secret: too short to be told from a word, or not beside a cut.
        ("tok [cut] def", "tok [cut] def"),
        ("tok-1234 and [cut]", "tok-1234 and [cut]"),
        ("tok-12345 or 67890abcdef", "tok-12345 or 67890abcdef"),
    ],
)
def test_a_secret_in_pieces_is_masked(printed: str, shown: str) -> None:
    """As a library lays a text out, and as the host cuts it: it does not
    know the secrets."""
    text = HostText({"MOON_TOKEN": SECRET})
    assert text.masked(f"It refused {printed}") == f"It refused {shown}"


@pytest.mark.parametrize("where", ["over two lines", "at the cut", "after the cut"])
def test_no_piece_of_a_secret_is_in_the_line_or_a_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """The whole way: an engine that quotes its token, its host, the record."""
    monkeypatch.setenv("MOON_TOKEN", SECRET)
    command = _command(tmp_path, "mine", "x")
    code = tmp_path / "project" / "engines" / "mine" / "engine.py"
    half = host_program.MAX_ERROR_CHARS // 2
    broken = SECRET[:9] + "\n  " + SECRET[9:]
    said = {
        "over two lines": f"It refused {broken}.",
        "at the cut": "a" * (half - 12) + SECRET + "b" * 9000,
        "after the cut": "a" * 9000 + SECRET + "b" * (half - 12),
    }[where]
    code.write_text(
        "def load(request, job):\n    return {}\n\n\ndef generate(model, request, job):\n"
        f"    raise job.error('no-access', {said!r})\n"
    )
    line, error = _run_again(command, tmp_path)
    _holds_no_piece(line, error)


@pytest.mark.skipif(os.name != "posix", reason="a script in the interpreter's place")
def test_no_piece_of_a_secret_is_in_what_a_host_that_ended_had_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its last lines, where neither line has the secret whole. No piece of
    this one is digits alone: the line names a process, whose id may hold
    those."""
    secret = "tok-h8q2w7z5k9x3v6j4"
    monkeypatch.setenv("MOON_TOKEN", secret)
    command = _command(tmp_path, "mine", "x")
    python = tmp_path / "python"
    python.write_text(f"#!/bin/sh\necho 'It refused {secret[:9]}\n  {secret[9:]}.' >&2\nexit 3\n")
    python.chmod(0o755)
    tables = tmp_path / "project" / ".wfpy" / "connectors.toml"
    tables.write_text(tables.read_text() + f'[hosts.default]\npython = "{python}"\n')
    line, error = _run_again(command, tmp_path)
    assert "It refused <MOON_TOKEN>." in line, line
    _holds_no_piece(line, error, secret)


def _holds_no_piece(line: str, error: dict[str, Any], secret: str = SECRET) -> None:
    everything = line + json.dumps(error)
    assert "<MOON_TOKEN>" in line and "<MOON_TOKEN>" in error["reason"], error["reason"][-300:]
    pieces = [secret[at : at + 4] for at in range(len(secret) - 3)]
    assert not [piece for piece in pieces if piece in everything], everything[-600:]
