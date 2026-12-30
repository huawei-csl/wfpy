"""A failed generation says itself in fields, beside its line (`wfpy._failure_fields`).

An editor offers what mends a failure from its fields, and shows its line. The
two are made of one object, and each row here holds one to the other: what a
field says is in the line, with one exception, the variable that holds a
token, which the line names and no field does.

`test_failure_lines.py` has the lines. The rows that need a stand-in of the
hub or a server of files are beside those: `test_generation_diffusers.py`,
`test_generation_sound.py`, `test_engine_pull.py`, `test_listed_files.py`.
"""

from __future__ import annotations

import ast
import json
import os
import re
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import pytest

from test_failure_lines import (
    ENGINE_TOML,
    HOST,
    LABEL,
    _command,
    _missing,
    _no_connectors_of_this_machine,
    _run,
    _tokenizer,
)
from wfpy import _failure_fields, _generation_runtime
from wfpy import _model_host as driver
from wfpy._failure_fields import MOST_CHARS, fields_of, parts_read
from wfpy._model_host import HostError, InParts
from wfpy._model_host_client import (
    ModelHostDied,
    ModelHostError,
    ModelHostInterrupted,
    ModelHostTimeout,
)
from wfpy.connectors import HostTable, LoraTable, ModelTable, Told

_no_connectors_of_this_machine = _no_connectors_of_this_machine

PYTHON = {"path": sys.executable, "version": ".".join(map(str, sys.version_info[:3]))}


def _pip(*packages: str) -> str:
    return f"{sys.executable} -m pip install {' '.join(packages)}"


def held_to_its_line(fields: dict[str, Any], line: str) -> None:
    """What the fields say is what the line says."""
    said = " ".join(line.split())
    for name in ("reason", "fix", "detail"):
        for each in str(fields.get(name) or "").splitlines():
            assert " ".join(each.split()) in said, (name, each, line)
    for name in ("page", "address", "file"):
        assert str(fields.get(name) or "") in said, (name, line)
    if "store" not in fields:  # wfpy's own sentence of a model that is not here
        which = f"engine '{fields['engine']}' with the model '{fields['model']['name']}'"
        assert which in said and f"on the host '{fields['host']}'" in said
    assert fields.get("lora", {}).get("name", "") in said
    assert all(package in said for package in fields.get("packages", []))
    if "command" in fields and fields["command"] not in said:
        # The line says what to install and for which Python; the field, how.
        assert fields["command"] == _pip(*fields["packages"])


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
        assert error["command"] == f"{sys.executable} -m pip install 'not-here>=2'"
        assert error["fix"].splitlines() == [
            "nor_here: Ask for it at the desk.",
            f"To install them: {error['command']}",
        ]
        assert error["reason"].endswith("which the model host 'default' does not have.")
    elif missing == "python":
        assert error["case"] == "python-too-old" and "command" not in error
        assert error["fix"] == "Name another one in [hosts.default] python ="
    else:
        assert error["case"] == "engine-code" and "KeyError: 'ear'" in error["detail"]


def _run_again(command: list[str], tmp_path: Path) -> tuple[str, dict[str, Any]]:
    import subprocess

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
    engine = driver.DiffusersEngine()
    pipe = SimpleNamespace(load_lora_weights=lambda *_: None)
    model: Any = SimpleNamespace(adapters={}, host=HOST)
    engine._attach(model, pipe, {"name": "ink", "model": "org/ink"}, str(folder / "ink"))


def _gated(token: str | None, **request: Any) -> Callable[[Path], Any]:
    class GatedRepoError(Exception):
        pass

    def ask(folder: Path) -> Any:
        given = {"model": "org/m", "tokenEnv": token, **request}
        raise HostError(*driver._download_failure(GatedRepoError("403: ask for access"), given))

    return ask


def _broken(folder: Path) -> Any:
    class Library:
        def __getattr__(self, name: str) -> Any:
            raise RuntimeError("no module 'x'")

    driver._import_classes(Library(), {}, "WanPipeline", LABEL, "default")


SOUNDS = [{"path": "a.mp3"}]
#: To install the package again would mend nothing.
NO_FFMPEG = "the package imageio-ffmpeg is installed there, and gives no ffmpeg."


@pytest.mark.parametrize(
    ("ask", "installed", "facts", "reason", "fix"),
    [
        (_missing(3, 12), (),
         {"case": "libraries", "packages": ["torch", "diffusers"], "command": None},
         "the diffusers engine needs torch, diffusers, which are not installed for this "
         "interpreter.", "Name an interpreter with diffusers and the PyTorch build for this GPU"),
        (_missing(3, 10), (),
         {"case": "python-too-old", "packages": ["torch", "diffusers"], "command": None},
         "the diffusers engine needs Python 3.11 or newer, and this host runs on Python 3.10, "
         "without torch, diffusers.", "Name, in [hosts.default] python =, an interpreter of"),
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
        (lambda _: driver._check_sound_writer(HOST, SOUNDS), (),
         {"case": "sound-writer", "packages": ["imageio-ffmpeg"],
          "command": _pip("imageio-ffmpeg")},
         "model host 'default' cannot write a .mp3 file: it has no ffmpeg.",
         f"Install it with: {_pip('imageio-ffmpeg')}, or give the output port"),
        (lambda _: driver._check_sound_writer(HOST, SOUNDS), ("imageio_ffmpeg",),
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
        (lambda _: driver._check_packages(HOST, {}, "StableAudioPipeline", LABEL,
                                          {"scheduler": ["d", "DPMSolverSDEScheduler"]}), (),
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
    monkeypatch.setattr(driver, "_found", lambda module: module in installed)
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
    held_to_its_line(fields, line)


def _through(ask: Callable[[Path], Any], folder: Path) -> tuple[dict[str, Any], str]:
    """The fields and the line of a driver's failure, on its whole way: a
    model's process, its host, and wfpy, by the lines of the protocol."""
    with pytest.raises(HostError) as raised:
        ask(folder)
    sent = json.loads(json.dumps(driver._error_said(raised.value)))
    sent = json.loads(json.dumps(driver._error_of(sent).in_reply()))
    exc = ModelHostError(
        sent["code"], sent["message"], lora=sent.get("lora"),
        parts=parts_read(sent.get("parts"), str),
    )  # fmt: skip
    assert str(exc) == str(raised.value)
    said = _failed(exc)
    return fields_of(said), str(said)


def _failed(exc: Exception, **more: Any) -> Exception:
    """As a firing of the agent ``painter`` raises it."""
    vega = ModelTable("vega", model="segmind/Segmind-Vega", token_env="THE_HUB")
    ink = LoraTable("ink", model="org/ink", weight_name="ink.safetensors", token_env="INKS")
    return _generation_runtime._with_context(
        exc, "painter", vega, "7714c43d0", [(ink, 1.0)], "default", **more
    )


@pytest.mark.parametrize("token", [None, "THE_HUB"])
@pytest.mark.parametrize("request_", [{"name": "vega"}, {"kind": "lora", "name": "ink"}])
def test_a_page_to_open_is_a_field_and_a_tokens_variable_is_not(
    tmp_path: Path, token: str | None, request_: dict[str, Any]
) -> None:
    """The line says which variable holds the token the hub refused, and an
    example of one where there is none: the fields name neither."""
    fields, line = _through(_gated(token, **request_), tmp_path)
    page = "https://huggingface.co/org/m"
    assert (fields["code"], fields["page"]) == ("no-access", page)
    assert (token or "HF_TOKEN") in line
    assert fields["detail"] == "403: ask for access"
    assert not [v for v in ("THE_HUB", "HF_TOKEN") if v in json.dumps(fields)], fields
    if token:
        assert fields["reason"].startswith("The hub refused the token for the model org/m. The ")
        assert fields["fix"] == (
            f"Open {page} while signed in as that account, and accept the licence. Then try again."
        )
    else:
        table = "[loras.ink]" if "kind" in request_ else "[models.vega]"
        assert fields["reason"].startswith("The model org/m is gated: ")
        assert fields["fix"] == (
            f"Open {page} while signed in, and accept the licence. Then make a read token at "
            "https://huggingface.co/settings/tokens, put it in a variable of the host's "
            f"environment, and name that variable in {table} with token_env."
        )


def test_a_variable_that_is_not_set_is_named_by_the_line_alone(tmp_path: Path) -> None:
    def ask(_: Path) -> Any:
        driver._run_download({"model": "org/m", "tokenEnv": "THE_HUB"}, job, "*.part", "")

    job: Any = SimpleNamespace(host=HOST)
    fields, line = _through(ask, tmp_path)
    assert line.startswith("painter: token_env names THE_HUB, which is not set in the environment")
    assert fields["code"] == "download-failed"
    assert fields["reason"] == (
        "the variable that token_env names is not set in the environment of host 'default'"
    )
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
    big, vega = HostTable(name="big"), ModelTable("vega", model="org/vega")
    said = _generation_runtime._with_context(exc, "painter", vega, None, [], "big", fetch_to=big)
    pull = ["wfpy", "models", "pull", "--lora", "ink", "--host", "big"]
    assert (fields_of(said)["pull"], fields_of(said)["command"]) == (pull, " ".join(pull))
    assert " ".join(pull) in str(said)
    # A LoRA the message alone names, by its repository, is the same one.
    fields = fields_of(_failed(ModelHostError("failed", "org/ink, ink.safetensors: it is empty")))
    assert (fields["lora"], fields["reason"]) == ({"name": "ink", "id": "org/ink"}, "it is empty")


def test_a_model_whose_name_has_a_space_is_pulled_by_the_line_as_by_the_field() -> None:
    exc = ModelHostError("not-cached", "why")
    table = ModelTable("two words", model="org/m")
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
        "a", "b", "e", {}, "h", "c", {}, dict.fromkeys(_failure_fields._SENTENCES, "x"), "d"
    )
    assert said["fields"] == {*whole.fields(), "command"}
    of_a_model_not_here = {"pull", "store"}
    known = {*_failure_fields._WHOLE, "packages", "python", *of_a_model_not_here}
    assert said["more"] == known - {"command"}
    # The cases, as the host writes them.
    tree = ast.parse(Path(driver.__file__).read_text(encoding="utf-8"))
    written = {"package"}  # `packages_refused` has it from its facts
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and getattr(node.func, "id", "") == "InParts":
            for given in (k.value for k in node.keywords if k.arg == "case"):
                ends = [given.body, given.orelse] if isinstance(given, ast.IfExp) else [given]
                written |= {end.value for end in ends if isinstance(end, ast.Constant)}
    assert said["cases"] - {"case"} == written  # the head of the table


# ── What no field holds ───────────────────────────────────────────────────


def test_a_secret_and_the_name_of_its_variable_are_in_no_field(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line has the variable's name in the secret's place."""
    monkeypatch.setenv("MOON_TOKEN", "tok-1234567890abcdef")
    prompt = "no-access|It refused tok-1234567890abcdef, of MOON_TOKEN."
    said, error = _run(tmp_path, "mine", prompt)
    assert "It refused <MOON_TOKEN>, of MOON_TOKEN." in said
    assert error["reason"] == "It refused ..., of ...."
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
    assert "no luck with ..." in error["detail"] and "tok-123" not in json.dumps(error)


def test_a_variable_a_table_names_is_in_no_field_whatever_it_is_called() -> None:
    message = "token_env names THE_HUB, or INKS, or NPM_TOKEN; the token of MY_CARD is a KEY"
    fields = fields_of(_failed(ModelHostError("download-failed", message)))
    assert fields["reason"] == (
        "token_env names ..., or ..., or ...; the token of MY_CARD is a KEY"
    )
    # A mask names its variable, in small letters too; `<card>` is no mask.
    fields = fields_of(_failed(ModelHostError("failed", "it sent <moon_token> to <card>")))
    assert fields["reason"] == "it sent ... to <card>"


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


def test_a_part_is_said_by_the_line_and_by_its_field_alone() -> None:
    said = InParts(
        ("", "host 'x': "), ("reason", "no "), ("reason", "MY_KEY", "key"), ("reason", " here."),
        ("fix", "\n  one"), ("", "      "), ("fix", " way\n  two"), case="k", packages=None,
    )  # fmt: skip
    assert str(said) == "host 'x': no MY_KEY here.\n  one       way\n  two"
    assert said.fields() == {"reason": "no key here.", "fix": "one way\ntwo", "case": "k"}
    assert str(said.after("who: ")).startswith("who: host 'x'")
    assert said.after("who: ").with_detail("d").fields() == {**said.fields(), "detail": "d"}


@pytest.mark.skipif(os.name != "posix", reason="the shell's words")
def test_the_line_that_installs_is_words_of_a_shell(monkeypatch: pytest.MonkeyPatch) -> None:
    import shlex

    monkeypatch.setattr(sys, "executable", "/a folder/python")
    argv = ["/a folder/python", "-m", "pip", "install", "x>=2"]
    assert shlex.split(driver._pip(["x>=2"])) == argv
