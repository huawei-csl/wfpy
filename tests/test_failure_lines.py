"""A failure of an engine says its reason first (`_generation_runtime._reason_first`).

An IDE shows the first 65 characters or so of it, in the row of an agent and
in a notification: they hold the agent and the reason. Then come the engine,
the model and the host, and last what wfpy did about it. A code that wfpy
does not have is for whoever writes the engine: the run's record keeps it,
and ``wfpy run --verbose`` and ``wfpy engines check`` say it.
"""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from unittest import mock

import pytest

import diffusers_engine
from wfpy import _engines, _generation_runtime
from wfpy import _model_host as host_program
from wfpy._model_host import HostError
from wfpy.connectors import LoraTable, ModelTable

driver = diffusers_engine.code

#: What is seen of a failure where there is little room.
SEEN = 65

ENGINE_TOML = """contract = 1
version = "1"

[makes.image]
extensions = [".png"]
inputs = ["text"]
"""
#: An engine that fails as its prompt says: ``code|message``, or a fault.
ENGINE_PY = """
def load(request, job):
    return {}


def generate(model, request, job):
    said = request["prompt"].split(", go")[0]
    if said == "raises":
        return {}["ear"]
    if said == "raises nothing":
        raise ValueError()
    if said == "says None":
        raise job.error("bad-input", None)
    if said == "exits":
        raise SystemExit(3)
    if said == "stops":
        raise job.Cancelled()
    if said != "makes nothing":
        raise job.error(*said.split("|"))
"""
FLOW = """
import sys
from wfpy import File, Port, agent, connect, workflow


@agent(prompt=PROMPT, transport="local", model=MODEL)
class Painter:
    class Ports:
        Go = Port[str](direction="in")
        Picture = Port[File](direction="out", ext=".png")


@workflow(inputs={"Go": str}, outputs={"Picture": File})
def flow():
    painter = Painter()
    connect("Go", painter.Go)
    connect(painter.Picture, "Picture")
"""


@pytest.fixture(autouse=True)
def _no_connectors_of_this_machine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))


def _run(tmp_path: Path, model: str, prompt: str, *more: str) -> tuple[str, dict[str, Any]]:
    """The last line of `wfpy run`, which is ``Error: ...`` whole, and the
    error of its record."""
    command = _command(tmp_path, model, prompt)
    project = tmp_path / "project"
    done = subprocess.run(
        [*command, *more], capture_output=True, text=True, cwd=project, timeout=120
    )
    assert done.returncode == 1, done.stderr
    return done.stderr[done.stderr.rindex("Error: painter:") + 7 :].rstrip("\n"), _error(project)


def _error(project: Path) -> dict[str, Any]:
    record: dict[str, Any] = json.loads(
        (project / "out" / "r" / "run.wf-run.json").read_text(encoding="utf-8")
    )
    return record["error"]


def _command(tmp_path: Path, model: str, prompt: str) -> list[str]:
    """A project whose agent fails so, and the command that runs it."""
    project = tmp_path / "project"
    (project / "engines" / "mine").mkdir(parents=True)
    (project / "engines" / "mine" / "engine.toml").write_text(ENGINE_TOML)
    (project / "engines" / "mine" / "engine.py").write_text(ENGINE_PY)
    (project / ".wfpy").mkdir()
    table = '[engines.mine]\npath = "engines/mine"\n[models.mine]\nengine = "mine"\n'
    if model != "mine":
        table = f'[models.fails]\nengine = "fake"\nfail = "{model}"\n'
        model = "fails"
    (project / ".wfpy" / "connectors.toml").write_text(table)
    flow = FLOW.replace("PROMPT", repr(prompt)).replace("MODEL", repr(model))
    (project / "flow.py").write_text(flow)
    run = [sys.executable, "-c", "from wfpy.cli import main; main()", "run", "flow.py"]
    return [*run, "-i", "Go=go", "--out-dir", "out", "--run-id", "r"]


UNLOADED = " The model was unloaded, and loads again at its next use."


@pytest.mark.parametrize(
    ("prompt", "reason", "unloaded"),
    [
        ("raises", "KeyError: 'ear'.", True),
        ("raises nothing", "ValueError: it gave no reason.", True),
        ("says None", "the engine 'mine' failed, and gave no reason.", False),
        ("exits", "the engine's code called sys.exit(3), which an engine ma", True),
        ("stops", "the engine raised job.Cancelled, and nothing was stopped", True),
        ("makes nothing", "the engine 'mine' wrote no file for output 'Picture'.", False),
        ("moon|The moon is full.", "The moon is full.", True),
        ("moon|", "the engine 'mine' failed, and gave no reason.", True),
        ("bad-input|The picture is empty.", "The picture is empty.", False),
        ("bad-input|", "the engine 'mine' failed, and gave no reason.", False),
        ("not-cached|The voice 'ana' is not here.", "The voice 'ana' is not here.", False),
        ("out-of-memory|The card is full!", "The card is full!", False),
    ],
)
def test_an_engine_s_reason_is_first_then_which_then_what_wfpy_did(
    tmp_path: Path, prompt: str, reason: str, unloaded: bool
) -> None:
    said, error = _run(tmp_path, "mine", prompt)
    assert said[:SEEN].startswith(f"painter: {reason}")
    which = " This was the engine 'mine' with the model 'mine', on the host 'default'."
    behind = which + (UNLOADED if unloaded else "")
    assert said.endswith(behind)
    if reason.endswith((".", "!")):  # a sentence whole, with one mark at its end
        assert said == f"painter: {reason}{behind}"
    assert said.count("mine") == 2 + reason.count("mine") and said.count("unloaded") == unloaded
    # The record says the same, whole and in its firing's one line.
    assert error["message"] == said
    assert [each["error"] for each in error["firingsFailedOrStopped"]] == [said]
    # Its reason in a field is what the line has between whose it is and which.
    assert said.removesuffix(behind).removesuffix(".") == f"painter: {error['reason']}".rstrip(".")


@pytest.mark.parametrize(
    "code",
    ["engine", "out-of-memory", "no-memory", "bad-options", "bad-input", "device-unsupported",
     "unsafe-model", "download-failed", "no-access", "engine-missing", "blank-output", "failed"],
)  # fmt: skip
def test_the_reason_is_seen_whatever_the_code(tmp_path: Path, code: str) -> None:
    said, error = _run(tmp_path, code, "x")
    assert said[:SEEN].startswith(f"painter: the fake engine was told to fail with {code}"[:SEEN])
    assert "the engine 'fake' with the model 'fails', on the host 'default'." in said
    # An engine that failed with no code of its own has `failed`.
    assert error["message"] == said and error["code"] == {"engine": "failed"}.get(code, code)


def test_a_model_that_is_not_here_keeps_its_own_words(tmp_path: Path) -> None:
    said, _ = _run(tmp_path, "not-cached", "x")
    assert said.startswith("painter: model 'fails' (fails) is not in the Hugging Face cache of ")


@pytest.mark.parametrize("verbose", [False, True])
def test_a_code_wfpy_does_not_have_is_for_whoever_writes_the_engine(
    tmp_path: Path, verbose: bool
) -> None:
    said, error = _run(tmp_path, "mine", "moon|The moon is full.", *["--verbose"] * verbose)
    its_code = " The engine gave the code 'moon', which wfpy does not have."
    assert said.endswith(UNLOADED + (its_code if verbose else ""))
    assert error["engineCode"] == "moon"
    assert "moon'" not in error["message"]


#: A task that works until the file ``go`` is there, beside the painter.
HOLDS = """

@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def work(self):
        self._done = True
        ends = time.monotonic() + 60
        while not Path("go").exists() and time.monotonic() < ends:
            time.sleep(0.02)
        return 1


@workflow(inputs={"Go": str}, outputs={"Picture": File, "N": int}, max_workers=2)
def flow():
    holds = Holds()
    connect(holds.Out, "N")
"""


@pytest.mark.skipif(os.name != "posix", reason="a SIGINT to a process")
def test_an_engine_that_failed_as_a_stop_came_is_its_cause_with_its_code(tmp_path: Path) -> None:
    command = _command(tmp_path, "mine", "moon|The moon is full.")
    project = tmp_path / "project"
    flow = (project / "flow.py").read_text()
    flow = flow.replace("import sys\n", "import time\nfrom pathlib import Path\n")
    flow = flow.replace("import File,", "import File, action, guard, task,")
    head, body = flow.split("\n\n@workflow")
    (project / "flow.py").write_text(head + HOLDS + body.split("def flow():\n")[1])
    # A pytest run in the background ignores SIGINT, and its children with it.
    code = "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); "
    command = [command[0], "-u", "-c", code + command[2], *command[3:]]
    log = tmp_path / "log.txt"

    def wait_for(said: str) -> None:
        ends = time.monotonic() + 60
        while said not in log.read_text():
            assert run.poll() is None and time.monotonic() < ends, log.read_text()
            time.sleep(0.02)

    with open(log, "w") as fp:
        run = subprocess.Popen(command, stdout=fp, stderr=fp, cwd=project, start_new_session=True)
    try:
        wait_for("painter FAILED")
        os.kill(run.pid, signal.SIGINT)
        wait_for("wfpy: stopping: waiting for ")
        (project / "go").write_text("")
        run.wait(60)
    finally:
        if run.poll() is None:
            os.killpg(run.pid, signal.SIGKILL)
            run.wait()
    error = _error(project)
    assert error["message"] == "KeyboardInterrupt" and "engineCode" not in error, error
    assert error["cause"]["engineCode"] == "moon", error
    assert error["cause"]["message"].startswith("painter: The moon is full. This was the engine")
    # In fields too, the same as of the firing that failed.
    (firing,) = [f for f in error["firingsFailedOrStopped"] if f["outcome"] == "failed"]
    fields = ("code", "engineCode", "engine", "model", "host", "reason")
    assert {name: error["cause"][name] for name in fields} == {n: firing[n] for n in fields}
    assert (firing["code"], firing["reason"]) == ("failed", "The moon is full.")


def test_a_code_that_holds_a_secret_does_not_put_it_in_the_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("MOON_TOKEN", "tok-1234567890abcdef")
    prompt = "tok-1234567890abcdef|The moon is full."
    said, error = _run(tmp_path, "mine", prompt, "--verbose")
    assert "gave the code" in said and "tok-1234567890abcdef" not in said + json.dumps(error)


def test_a_code_wfpy_has_is_not_the_engines_own(tmp_path: Path) -> None:
    said, error = _run(tmp_path, "mine", "bad-input|The picture is empty.", "--verbose")
    assert "engineCode" not in error and "gave the code" not in said


# ── The driver's own reasons ──────────────────────────────────────────────


def _torch(*, sees: int = 0, arches: tuple[str, ...] = ()) -> Any:
    cuda = SimpleNamespace(
        is_available=lambda: sees > 0,
        device_count=lambda: sees,
        current_device=lambda: 0,
        get_device_capability=lambda index: (7, 0),
        get_arch_list=lambda: list(arches),
        get_device_name=lambda index: "Quadro GV100",
    )
    return SimpleNamespace(cuda=cuda, __version__="2.8.0+cu128", backends=None)


def _on(device: str, torch: Any) -> Callable[[Path], Any]:
    host = SimpleNamespace(name="default", device=device)
    return lambda path: host_program._torch_device(torch, host)


def _lora(*files: str, weight: str | None = None) -> Callable[[Path], Any]:
    def ask(folder: Path) -> Any:
        for file in files:
            (folder / file).write_text("")
        return driver._lora_in(str(folder), weight, {"name": "ink", "model": str(folder)})

    return ask


def _listing(index: dict[str, Any], files: dict[str, list[str]]) -> Callable[[Path], Any]:
    diffusers = SimpleNamespace(__version__="0.43.0", SomePipeline=type("SomePipeline", (), {}))
    diffusers.UNet = type("UNet", (), {})
    index = {"_class_name": "SomePipeline", **index}
    return lambda folder: driver._check_listing(files.get, index, LABEL, diffusers, str(folder))


#: The repository of the model of these rows, as a host's message has it.
LABEL = "segmind/Segmind-Vega at 7714c43"
#: As a host is, and as the ``job`` an engine is given.
HOST: Any = SimpleNamespace(name="default", host={"name": "default"})


def _tokenizer(folder: Path) -> Any:
    files = {"tokenizer": ["spiece.model"]}
    index = {"tokenizer": ["transformers", "T5Tokenizer"]}
    driver._check_tokenizers(HOST, str(folder), index, LABEL, files.get)


def _missing(*python: int) -> Callable[[Path], Any]:
    def ask(folder: Path) -> Any:
        engine = host_program.FolderEngine(host_program.DRIVER_FOLDER)
        engine.about = _engines.driver().host_said("")
        lacks = ("torch", "diffusers")
        with (
            mock.patch.object(sys, "version_info", python),
            mock.patch.object(host_program, "_found", lambda module: module not in lacks),
        ):
            engine.start(HOST)

    return ask


@pytest.mark.parametrize(
    ("ask", "code", "seen"),
    [
        (_missing(3, 12), "engine-missing",
         "the engine 'diffusers' needs torch, diffusers, which the"),
        (_missing(3, 10), "engine-missing",
         "the engine 'diffusers' needs Python 3.11 or newer, and"),
        (_tokenizer, "engine-missing", "this host cannot read the model's tokenizer: its"),
        (lambda _: driver._check_mp4_writer(HOST), "engine-missing",
         "this host cannot write the video: an .mp4 file is"),
        (_on("mps", _torch()), "device-unsupported", "this PyTorch build has no MPS device, and"),
        (_on("cuda", _torch()), "device-unsupported", "this PyTorch build sees no CUDA device,"),
        (_on("cuda:3", _torch(sees=2)), "device-unsupported", "this PyTorch sees 2 CUDA device(s)"),
        (_on("gpu", _torch()), "device-unsupported", "device 'gpu' is none of cuda, cuda:N, mps"),
        (_on("cuda", _torch(sees=1, arches=("sm_80",))), "device-unsupported",
         "this PyTorch build has no kernels for the GPU of host"),
        (_lora(weight="ink.safetensors"), "failed", "LoRA 'ink' has no file ink.safetensors in"),
        (_lora("a.safetensors", "b.safetensors"), "bad-options",
         "LoRA 'ink' has 2 .safetensors files at its top"),
        (_lora("a.bin"), "unsafe-model", "LoRA 'ink' has no .safetensors file, and wfpy reads"),
        (_lora(), "failed", "LoRA 'ink' has no .safetensors file at its top."),
        (_listing({"_class_name": "TheirPipeline"}, {}), "unsafe-model",
         "diffusers 0.43.0 has no pipeline 'TheirPipeline',"),
        (_listing({"unet": ["mylib", "UNet"]}, {}), "unsafe-model",
         "neither diffusers nor transformers has mylib.UNet,"),
        (_listing({"unet": ["diffusers", "UNet"]}, {"unet": ["model.bin"]}), "unsafe-model",
         "the weights of unet (model.bin) are not safetensors"),
        (_listing({"unet": ["diffusers", "UNet"]}, {"unet": ["config.json"]}), "failed",
         "weights are missing for unet, in"),
        (lambda path: driver._model_index(str(path), LABEL), "failed",
         "no model_index.json can be read in"),
    ],
)  # fmt: skip
def test_the_drivers_reason_is_seen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    ask: Callable[[Path], Any],
    code: str,
    seen: str,
) -> None:
    """Whatever its message begins with: the repository, a folder, the host
    with its interpreter. All of it is still said, behind the reason."""
    monkeypatch.setattr(driver, "_found", lambda module: False)
    with pytest.raises(HostError) as err:
        diffusers_engine.as_its_process_says(ask, tmp_path)
    said = _said(str(err.value))
    assert err.value.code == code
    assert said[:SEEN].startswith(f"painter: {seen}"), said
    assert (f"the model 'vega' ({LABEL})" in said) == str(err.value).startswith(LABEL)
    python = re.match(r"host 'default' (\([^()]*\)): ", str(err.value))
    assert python is None or f"on the host 'default' {python.group(1)}." in said


#: A path of a length that people have, which would hide what comes after it.
FAR = "a-project-of-mine/pictures-of-the-summer/of-last-year/at-the-harbour/day.png"


def _picture(mode: str, *values: float) -> Callable[[Path], Any]:
    """An input image that the driver cannot take, by its mode in Pillow."""

    class Values:
        def getextrema(self) -> tuple[float, ...]:
            return values

    image = Values()
    image.mode = mode  # type: ignore[attr-defined]
    return lambda folder: driver._to_8_bits(image, "reference", str(folder / FAR))


def _not_a_picture(folder: Path) -> Any:
    def opens(path: str) -> Any:
        raise OSError(f"cannot identify image file {path!r}")

    driver._open_image(SimpleNamespace(open=opens), None, "reference", str(folder / FAR))


def _of_kind(made: str, kind: str) -> Callable[[Path], Any]:
    named = {"sound": StableAudioPipeline, "video": WanPipeline}[made]
    return lambda _: driver._check_kind(named, kind, LABEL)


def _download(error: str) -> Callable[[Path], Any]:
    def ask(_: Path) -> Any:
        raise driver.Refused(*driver._download_failure(ValueError(error), {"model": "org/m"}))

    return ask


class StableAudioPipeline:
    def __call__(self, prompt: str, audio_end_in_s: float = 1.0) -> Any: ...


class WanPipeline:
    def __call__(self, prompt: str, num_frames: int = 1) -> Any: ...


@pytest.mark.parametrize(
    ("ask", "code", "seen"),
    [
        (_picture("F", 0.0, 1.0), "bad-input", "the reference image is of floating-point values"),
        (_picture("I", 0, 70000), "bad-input", "the reference image is of 32-bit integers from 0"),
        (_not_a_picture, "bad-input", "the reference image cannot be read as an image: "),
        (_of_kind("sound", "image"), "unsupported-pipeline", "the model is a sound model (Stable"),
        (_of_kind("video", "image"), "unsupported-pipeline", "the model is a video model (WanPip"),
        (_download(driver._NO_SAFETENSORS), "unsafe-model",
         "the model has no safetensors weights for each of its par"),
        (_download(driver._REMOTE_CODE), "unsafe-model",
         "the model asks to run code of its own, which wfpy never "),
    ],
)  # fmt: skip
def test_a_reason_has_its_subject_and_a_path_comes_after_it(
    tmp_path: Path, ask: Callable[[Path], Any], code: str, seen: str
) -> None:
    """In the first words, where a row or a notification ends: what is wrong,
    and of what. A path a person has is longer than all of them."""
    with pytest.raises(Exception) as err:
        ask(tmp_path)
    said = _said(str(err.value))
    assert getattr(err.value, "code", None) == code, repr(err.value)
    assert said[:SEEN].startswith(f"painter: {seen}"[:SEEN]), said
    if FAR in said:
        assert said.index(FAR) > said.index(seen) + len(seen) - 1


def _said(message: str, released: bool = False) -> str:
    vega = ModelTable("vega", model="segmind/Segmind-Vega")
    ink = LoraTable("ink", model="org/ink", weight_name="ink.safetensors")
    return _generation_runtime._reason_first(
        message, "painter", vega, "7714c43d0", [(ink, 1.0)], "default", released
    ).line()


@pytest.mark.parametrize(
    ("message", "said"),
    [
        (
            "org/ink, ink.safetensors: the download failed: no network",
            "painter: the download failed: no network. This was the engine 'diffusers' with the "
            "model 'vega' and the LoRA 'ink' (org/ink, ink.safetensors), on the host 'default'.",
        ),
        (
            f"{LABEL}: host 'default' (cuda:0): it stopped",
            f"painter: it stopped. This was the engine 'diffusers' with the model 'vega' "
            f"({LABEL}), on the host 'default' (cuda:0).",
        ),
        # A folder's name with parentheses in it is the interpreter's all the same.
        (
            "host 'default' (/opt/python (3.12)/bin/python): it (the card) stopped: no (x): y",
            "painter: it (the card) stopped: no (x): y. This was the engine 'diffusers' with the "
            "model 'vega', on the host 'default' (/opt/python (3.12)/bin/python).",
        ),
        ("host 'default' (/a: b (c): d/python): no: x",
         "painter: no: x. This was the engine 'diffusers' with the model 'vega', on the host "
         "'default' (/a: b (c): d/python)."),
        # The end of a log, or a command, keeps its last line to itself.
        (
            "model host 'default' (pid 7) exited with status 1; the end of its stderr:\nBoom",
            "painter: model host 'default' (pid 7) exited with status 1; the end of its stderr:\n"
            "Boom\n  This was the engine 'diffusers' with the model 'vega', on the host 'default'.",
        ),
        # A host that is the sentence's own subject stays where it is.
        (
            "host 'default' (cuda:0) ran out of memory loading 'vega': no room (x): y",
            "painter: host 'default' (cuda:0) ran out of memory loading 'vega': no room (x): y. "
            "This was the engine 'diffusers' with the model 'vega', on the host 'default'.",
        ),
    ],
)
def test_what_a_message_has_before_its_reason_is_said_behind_it(message: str, said: str) -> None:
    assert _said(message) == said
    assert _said(message, True) == said + UNLOADED


@pytest.mark.parametrize(
    ("ask", "reads"),
    [
        (_missing(3, 12), r"the engine 'diffusers' needs (torch, diffusers), which the model "
         r"host 'default' does not have"),
        (_tokenizer, r"reads only through (sentencepiece and protobuf); they are not installed"),
        (lambda _: driver._check_mp4_writer(HOST), r"an \.mp4 file is written through imageio's "
         r"ffmpeg, and it needs (imageio and imageio-ffmpeg), which are not installed"),
    ],
)  # fmt: skip
def test_the_words_an_ide_reads_go_through_whole(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ask: Callable[[Path], Any], reads: str
) -> None:
    """wfpy-ide offers to install what a host lacks, which it reads in these
    words of a run's record: change one here and there together."""
    monkeypatch.setattr(driver, "_found", lambda module: False)
    with pytest.raises(HostError) as err:
        diffusers_engine.as_its_process_says(ask, tmp_path)
    assert re.search(reads, _said(str(err.value)))
