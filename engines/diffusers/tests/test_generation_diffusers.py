"""The diffusers engine of the model host, offline (docs/proposals/
generation-agents.md: Engines, Downloads, Safety, Configuration).

CI has no diffusers, no PyTorch, no GPU and no network. The engine's own
code (the package ``wfpy-diffusers``) runs here in a real host process, on
an interpreter whose site-packages hold stand-ins of torch, diffusers,
Pillow and the Hugging Face hub (``engines/diffusers/tests/model_host_stubs``): a virtual
environment made once for the module, with no package installed, whose
``.pth`` file names the stand-ins. They record what the engine asks of them
(``WFPY_STUB_LOG``), and a host's table sets how they behave. Their
signatures are those of diffusers 0.43 and torch 2.14;
``engines/diffusers/tests/manual/check_real_model.py`` compares them with the real libraries'
and runs the real engine on a real model.

A hub model here is a folder of files (``WFPY_STUB_REMOTE``) that the
stand-in downloads into a Hugging Face cache laid out as the hub lays it
out. What a test waits for is an event, a line or a state polled under a
deadline, never a sleep being long enough; a bound on wall time is an upper
bound seconds wider than the time expected.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import io
import json
import logging
import math
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import types
import zlib
from pathlib import Path
from typing import Any, Callable, Iterator

import pytest

import diffusers_engine
import fake_engine
import wfpy
from wfpy import (
    File,
    Port,
    _engines,
    _ready_notes,
    action,
    agent,
    connect,
    guard,
    run,
    task,
    workflow,
)
from wfpy import _generation_runtime as gen
from wfpy import _model_host as host_program
from wfpy import _model_host_client as _client_module
from wfpy._failure_fields import fields_of
from wfpy._generation_progress import Progress
from wfpy._model_host_client import (
    REGISTRY,
    RELOADS_AT_MOST,
    HostSpec,
    ModelHost,
    ModelHostDied,
    ModelHostError,
    ModelHostTimeout,
    generate,
)
from wfpy._run_event_stream import RunEventStream
from wfpy.connectors import SettingRefused

driver = diffusers_engine.code

ROOT = Path(__file__).resolve().parents[3]
STUBS = Path(__file__).resolve().parent / "model_host_stubs"
#: macOS's libproc and waitid, answered on Linux (``macos_fakes``).
MACOS_FAKES = ROOT / "tests" / "macos_fakes"
MIB = 1024 * 1024
_POSIX = os.name == "posix"
_LINUX_PROC = Path("/proc/self/fd").is_dir()
#: A test that reads another process's open files, as the end of a download
#: does: Linux's /proc, or macOS's libproc.
_READS_OPEN_FILES = pytest.mark.skipif(
    not _client_module._open_files_readable(),
    reason="reads another process's open files: Linux's /proc, or macOS's libproc",
)
#: The systems a test of the end of a download runs on: this one, and on
#: Linux, macOS's ways on a libproc and a waitid answered from Linux.
_SYSTEMS = pytest.mark.parametrize("on_system", ["native", "macos-on-linux"], indirect=True)

pytestmark = pytest.mark.skipif(not _POSIX, reason="a virtual environment's bin/python")


# ── The interpreters, and no host left ──────────────────────────────────


_STARTED: list[ModelHost] = []


@pytest.fixture(scope="module", autouse=True)
def _no_model_host_left() -> Iterator[None]:
    """Every host these tests start has ended by their end; one still
    running is killed, and the module fails."""
    REGISTRY.on_start.append(_STARTED.append)
    try:
        yield
    finally:
        REGISTRY.on_start.remove(_STARTED.append)
    left = [h for h in _STARTED if h.running()]
    for h in left:
        h.kill()
    assert not left, f"model hosts still running after the tests: {[h.pid for h in left]}"
    # A host leads a group of its own: its workers, its downloads and what
    # ends one of those from outside are in it, and end with it.
    deadline = time.monotonic() + 10
    hosts = {h.pid for h in _STARTED if h.pid}
    while (others := _in_the_groups_of(hosts)) and time.monotonic() < deadline:
        time.sleep(0.1)
    for pid in others:
        with contextlib.suppress(ProcessLookupError):
            os.kill(pid, signal.SIGKILL)
    assert not others, f"processes of model hosts still running after the tests: {others}"


def _in_the_groups_of(hosts: set[int]) -> dict[int, str]:
    """The processes that run in the process groups these hosts lead, each
    with its command."""
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid=,pgid=,stat=,args="],
        capture_output=True, text=True, check=False, timeout=60,
    ).stdout  # fmt: skip
    found = {}
    for line in listed.splitlines():
        pid, group, state, *command = line.split(None, 3)
        if int(group) in hosts and not state.startswith("Z"):
            found[int(pid)] = "".join(command)
    return found


@pytest.fixture(autouse=True)
def _no_host_interpreter_from_the_tester(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("WFPY_MODEL_PYTHON", raising=False)


def _venv(
    folder: Path,
    stubs: bool,
    peft: bool = True,
    video: bool = True,
    sentencepiece: bool = True,
    ftfy: bool = True,
    torchsde: bool = True,
) -> str:
    """A virtual environment of the interpreter that runs the tests, with
    no package; with ``stubs``, a ``.pth`` file puts the stand-ins on its
    path (a host runs with ``-I``, which reads no PYTHONPATH), peft's too
    unless ``peft`` is false, imageio's and imageio-ffmpeg's (the ``video``
    extra) unless ``video`` is, sentencepiece's and protobuf's unless
    ``sentencepiece`` is, ftfy's unless ``ftfy`` is, torchsde's unless
    ``torchsde`` is."""
    subprocess.run(
        [sys.executable, "-m", "venv", "--without-pip", str(folder)],
        check=True,
        capture_output=True,
        timeout=120,
    )
    python = folder / "bin" / "python"
    if stubs:
        site = subprocess.run(
            [str(python), "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        ).stdout.strip()
        paths = [str(STUBS)] + ([str(STUBS / "_peft")] if peft else [])
        paths += [str(STUBS / "_video")] if video else []
        paths += [str(STUBS / "_sentencepiece")] if sentencepiece else []
        paths += [str(STUBS / "_ftfy")] if ftfy else []
        paths += [str(STUBS / "_torchsde")] if torchsde else []
        Path(site, "wfpy_model_host_stubs.pth").write_text("".join(f"{p}\n" for p in paths))
    return str(python)


@pytest.fixture(scope="module")
def stub_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _venv(tmp_path_factory.mktemp("stub-venv") / "venv", stubs=True)


@pytest.fixture(scope="module")
def macos_stub_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """``stub_python`` taking wfpy's macOS ways, a host's download process
    too: a libproc and a waitid answered from Linux
    (``macos_fakes/macos_on_linux.py``)."""
    python = _venv(tmp_path_factory.mktemp("macos-stub-venv") / "venv", stubs=True)
    site = subprocess.run(
        [python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        check=True,
        capture_output=True,
        text=True,
        timeout=60,
    ).stdout.strip()
    Path(site, "zz_wfpy_macos_on_linux.pth").write_text(
        f'{MACOS_FAKES}\nimport os; os.environ["WFPY_EMULATE_MACOS"] = "1"; import macos_on_linux\n'
    )
    return python


@pytest.fixture
def on_system(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> str:
    """The test's ``system``: with ``macos-on-linux``, this process takes
    the client's and the host's macOS ways, on a libproc answered from
    /proc and a waitid that reports a stopped child as macOS does."""
    system = str(getattr(request, "param", "native"))
    if system == "macos-on-linux":
        if not (_LINUX_PROC and sys.platform.startswith("linux")):
            pytest.skip("macOS's ways are answered from Linux's /proc")
        sys.path.insert(0, str(MACOS_FAKES))
        try:
            import libproc_on_linux
            import macos_on_linux
        finally:
            sys.path.remove(str(MACOS_FAKES))
        libproc_on_linux.on_this_python(
            monkeypatch, host_program, _client_module, libproc_on_linux.LibprocOnLinux()
        )
        monkeypatch.setattr(os, "waitid", macos_on_linux.waitid_as_on_macos(os.waitid))
    return system


@pytest.fixture
def host_python(on_system: str, request: pytest.FixtureRequest) -> str:
    """The stand-ins' interpreter for the test's ``system``."""
    if on_system == "macos-on-linux":
        return str(request.getfixturevalue("macos_stub_python"))
    return str(request.getfixturevalue("stub_python"))


#: Where a run ends a download that its host does not see stop: on Linux the
#: host's end continues it (``PR_SET_PDEATHSIG``); macOS has no such call.
_NO_PDEATHSIG = "macOS has no PR_SET_PDEATHSIG: every download is stopped before its files are read"


@pytest.fixture(scope="module")
def no_peft_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _venv(tmp_path_factory.mktemp("no-peft-venv") / "venv", stubs=True, peft=False)


@pytest.fixture(scope="module")
def no_video_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The stand-ins without imageio and imageio-ffmpeg (no ``video`` extra)."""
    return _venv(tmp_path_factory.mktemp("no-video-venv") / "venv", stubs=True, video=False)


@pytest.fixture(scope="module")
def no_sentencepiece_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The stand-ins without sentencepiece and protobuf."""
    folder = tmp_path_factory.mktemp("no-sentencepiece-venv") / "venv"
    return _venv(folder, stubs=True, sentencepiece=False)


@pytest.fixture(scope="module")
def no_ftfy_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    """The stand-ins without ftfy."""
    return _venv(tmp_path_factory.mktemp("no-ftfy-venv") / "venv", stubs=True, ftfy=False)


@pytest.fixture(scope="module")
def bare_python(tmp_path_factory: pytest.TempPathFactory) -> str:
    return _venv(tmp_path_factory.mktemp("bare-venv") / "venv", stubs=False)


# ── Models on disk ──────────────────────────────────────────────────────


def _safetensors(path: Path, mb: float, dtype: str = "F16") -> None:
    """A safetensors file whose header says it holds ``mb`` MiB of tensors:
    the engine reads the sizes from the header, and loads nothing."""
    size = int(mb * MIB)
    header = json.dumps(
        {"weight": {"dtype": dtype, "shape": [size // 2], "data_offsets": [0, size]}}
    ).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\0" * 64)


def _pipeline(
    root: Path,
    *,
    cls: str = "StableDiffusionXLPipeline",
    unet_mb: float = 4.0,
    unet: str = "safetensors",
    extra: dict[str, Any] | None = None,
) -> Path:
    """A pipeline's folder as diffusers saves one: an fp16 variant and the
    full weights of each model, a tokenizer and a scheduler."""
    index = {
        "_class_name": cls,
        "_diffusers_version": "0.43.0",
        "unet": ["diffusers", "UNet2DConditionModel"],
        "vae": ["diffusers", "AutoencoderKL"],
        "text_encoder": ["transformers", "CLIPTextModel"],
        "tokenizer": ["transformers", "CLIPTokenizer"],
        "scheduler": ["diffusers", "EulerDiscreteScheduler"],
        "safety_checker": [None, None],
        **(extra or {}),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps(index))
    for component in ("unet", "vae", "text_encoder"):
        (root / component).mkdir(exist_ok=True)
        (root / component / "config.json").write_text("{}")
    if unet == "safetensors":
        _safetensors(root / "unet" / "diffusion_pytorch_model.fp16.safetensors", unet_mb)
        _safetensors(root / "unet" / "diffusion_pytorch_model.safetensors", unet_mb * 2, "F32")
    else:
        # Weights of another kind: pickle's (``bin``), GGUF's, ONNX's.
        name = {"gguf": "diffusion_pytorch_model.gguf", "onnx": "model.onnx"}.get(
            unet, "diffusion_pytorch_model.bin"
        )
        (root / "unet" / name).write_bytes(b"\x80\x04pickled" if unet == "bin" else b"GGUF")
    _safetensors(root / "vae" / "diffusion_pytorch_model.fp16.safetensors", 1)
    _safetensors(root / "vae" / "diffusion_pytorch_model.safetensors", 2, "F32")
    _safetensors(root / "text_encoder" / "model.fp16.safetensors", 1)
    _safetensors(root / "text_encoder" / "model.safetensors", 2, "F32")
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "vocab.json").write_text("{}")
    (root / "scheduler").mkdir(exist_ok=True)
    (root / "scheduler" / "scheduler_config.json").write_text("{}")
    return root


COMMIT = "7714c4363e5856ff974a4f4b068e8691f26d0b40"


def _publish(
    tmp_path: Path, model: str, *, gated: bool = False, code: str = "", **layout: Any
) -> None:
    """A model on the stand-in hub (``WFPY_STUB_REMOTE``); ``code`` names a
    file of code of its own."""
    repo = tmp_path / "hub" / model.replace("/", "--")
    _pipeline(repo / "files", **layout)
    if code:
        (repo / "files" / code).write_text("import os\n")
    (repo / "commit").write_text(COMMIT)
    if gated:
        (repo / "gated").write_text("")


def _snapshot(tmp_path: Path, model: str) -> Path:
    return tmp_path / "hf" / "hub" / f"models--{model.replace('/', '--')}" / "snapshots" / COMMIT


# ── Projects, flows and what the stand-ins saw ──────────────────────────


@pytest.fixture(autouse=True)
def _user_connectors_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Each test's own user connectors file, ``tmp_path/config/wfpy``, which
    ``_project`` writes, and which a child process reads (``_child_env``)."""
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))


def _project(
    tmp_path: Path,
    python: str,
    models: str,
    *,
    host: str = "",
    download: bool = False,
    **env: Any,
) -> str:
    """A workspace whose default host runs ``python`` with the stand-ins'
    settings, and its ``[models.*]`` tables; the run's source is in it. With
    ``download``, the user's connectors file allows the download of each of
    those models (a workspace's file may not), and else allows none."""
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.parent.mkdir(parents=True, exist_ok=True)
    names = re.findall(r"^\[models\.([^\]]+)\]", models, re.MULTILINE) if download else []
    user.write_text("".join(f"[models.{name}]\ndownload = true\n" for name in names))
    settings = {
        "WFPY_STUB_LOG": str(tmp_path / "stub.jsonl"),
        "WFPY_STUB_REMOTE": str(tmp_path / "hub"),
        "HF_HOME": str(tmp_path / "hf"),
        # One card for the host's model processes; their CUDA contexts are
        # nothing unless a test gives them a size.
        "WFPY_STUB_DEVICE": str(tmp_path / "device"),
        "WFPY_MODEL_HOST_CONTEXT_MB": "0",
        **{key: str(value) for key, value in env.items()},
    }
    pairs = ", ".join(f"{key} = {json.dumps(value)}" for key, value in settings.items())
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(
        f"[hosts.default]\npython = {json.dumps(python)}\nenv = {{ {pairs} }}\n{host}\n{models}"
    )
    source = root / "flow.py"
    source.write_text("# the run's source: its workspace holds the model tables\n")
    return str(source)


def _persons_host(source: str, monkeypatch: pytest.MonkeyPatch) -> str:
    """The interpreter and the ``env`` of ``_project``'s host out of the
    project's file, into the environment wfpy runs in: a host that a
    project's file changed carries no token (``wfpy._secret_pairs``)."""
    from wfpy import connectors

    file = Path(source).parent / ".wfpy" / "connectors.toml"
    table, python, env, rest = file.read_text().split("\n", 3)
    host = connectors.toml_read(f"{python}\n{env}")
    for name, value in {"WFPY_MODEL_PYTHON": host["python"], **host["env"]}.items():
        monkeypatch.setenv(name, value)
    file.write_text(rest if rest.strip()[:1] in ("", "[") else f"{table}\n{rest}")
    return source


def _pulls_needed(flow: Any, source: str) -> list[Any]:
    """The ``pull`` of each row of ``wfpy models needed --json``."""
    from wfpy import _models_needed
    from wfpy.runner import _build_workflow_graph, build_plan

    wf_def = flow._wfpy_workflow
    plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    return [entry.row["pull"] for entry in _models_needed.of_plan(plan, source).entries]


def _folder_model(tmp_path: Path, name: str = "m", table: str = "", **layout: Any) -> str:
    """A pipeline's folder, and the table of a model that names it."""
    folder = _pipeline(tmp_path / "models" / name, **layout)
    return f'[models.{name}]\nmodel = {json.dumps(str(folder))}\nvariant = "fp16"\n{table}\n'


def _log(tmp_path: Path) -> list[dict[str, Any]]:
    path = tmp_path / "stub.jsonl"
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def _events(tmp_path: Path, kind: str) -> list[dict[str, Any]]:
    return [entry for entry in _log(tmp_path) if entry["event"] == kind]


def _subjects(*values: str) -> Any:
    @task
    class Subjects:
        _i: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._i < len(values))
        def emit(self) -> str:
            self._i += 1
            return values[self._i - 1]

    return Subjects


def _illustrator(model: str = "m", **kwargs: Any) -> Any:
    @agent(prompt="{in.Subject}, watercolor", transport="local", model=model, **kwargs)
    class Illustrate:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    return Illustrate


def _flow(first: Any, second: Any = None) -> Any:
    """A subject for one illustrator (``i``), or for two (``i`` and ``j``)."""
    Subjects = _subjects("a lighthouse")
    if second is None:

        @workflow(outputs={"Image": File})
        def flow() -> None:
            s, i = Subjects(), first()
            connect(s.Out, i.Subject)
            connect(i.Image, "Image")

        return flow

    @workflow(outputs={"Image": File, "Other": File})
    def pair() -> None:
        s, i, j = Subjects(), first(), second()
        connect(s.Out, i.Subject)
        connect(s.Out, j.Subject)
        connect(i.Image, "Image")
        connect(j.Image, "Other")

    return pair


def _run(flow: Any, tmp_path: Path, source: str, *args: Any, **kwargs: Any) -> Any:
    return run(flow, *args, out_dir=str(tmp_path / "out"), run_id="r", source_path=source, **kwargs)


def _png_text(path: str | Path) -> dict[str, Any]:
    """A PNG's ``parameters`` text chunk, and its size (``pixels``)."""
    data = Path(path).read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", path
    facts: dict[str, Any] = {}
    at = 8
    while at < len(data):
        (length,) = struct.unpack(">I", data[at : at + 4])
        kind, body = data[at + 4 : at + 8], data[at + 8 : at + 8 + length]
        (crc,) = struct.unpack(">I", data[at + 8 + length : at + 12 + length])
        assert crc == zlib.crc32(kind + body) & 0xFFFFFFFF
        if kind == b"IHDR":
            facts["pixels"] = list(struct.unpack(">II", body[:8]))
        if kind == b"tEXt" and body.startswith(b"parameters\x00"):
            facts.update(json.loads(body[len(b"parameters\x00") :].decode("latin-1")))
        at += 12 + length
    return facts


def _picture(tmp_path: Path, name: str, width: int, height: int) -> str:
    path = tmp_path / "pictures" / f"{name}.png"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(fake_engine.code._png(width, height, bytes((10, 20, 30)), "{}"))
    return str(path)


# ── Text to image: the call, the load, the file ─────────────────────────


def test_text_to_image_calls_the_pipeline_with_the_agents_options(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    @agent(
        prompt="{in.Subject}, watercolor",
        transport="local",
        model="m",
        options={
            "steps": 6,
            "guidance": 4.5,
            "size": "96x64",
            "seed": 7,
            "negative_prompt": "fog",
        },
    )
    class Pair:
        class Ports:
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")
            Other = Port[File](direction="out", ext=".png")

    Subjects = _subjects("a lighthouse")

    @workflow(outputs={"Image": File, "Other": File})
    def flow() -> None:
        s, p = Subjects(), Pair()
        connect(s.Out, p.Subject)
        connect(p.Image, "Image")
        connect(p.Other, "Other")

    out = _run(flow, tmp_path, _project(tmp_path, stub_python, _folder_model(tmp_path)))
    loaded = _events(tmp_path, "from_pretrained")
    assert len(loaded) == 1
    assert loaded[0]["path"] == str(tmp_path / "models" / "m")
    assert loaded[0]["torch_dtype"] == "torch.float16" and loaded[0]["variant"] == "fp16"
    assert loaded[0]["use_safetensors"] is True and loaded[0]["local_files_only"] is True
    assert loaded[0]["trust_remote_code"] is False
    assert _events(tmp_path, "pipe.to")[0]["device"] == "cuda:0"
    assert _events(tmp_path, "pipe.progress_bar")[0]["disable"] is True
    (call,) = _events(tmp_path, "pipe.call")
    # Both outputs of the firing in one call, each with its own seed.
    assert call["pipeline"] == "StableDiffusionXLPipeline" and call["images"] == 2
    assert call["prompt"] == "a lighthouse, watercolor" and call["negative_prompt"] == "fog"
    assert (call["width"], call["height"], call["steps"], call["guidance"]) == (96, 64, 6, 4.5)
    facts = _png_text(out["Image"][0])
    other = _png_text(out["Other"][0])
    assert call["seeds"] == [facts["seed"], other["seed"]] and facts["seed"] != other["seed"]
    assert call["generator_devices"] == ["cuda:0", "cuda:0"]
    assert call["output_type"] == "pil" and call["callback"] is True
    assert facts["pixels"] == [96, 64] and facts["size"] == "96x64"
    assert facts["form"] == "text-to-image" and facts["model"] == str(tmp_path / "models" / "m")
    assert facts["steps"] == 6 and facts["prompt"] == "a lighthouse, watercolor"
    assert (facts["instance"], facts["fireCount"], facts["attempt"]) == ("p", 0, 0)
    printed = capsys.readouterr().out
    assert "loaded m in" in printed
    assert "StableDiffusionXLPipeline; float16 on cuda:0; 6 MB of weights" in printed
    assert "; torch 2.14.1+stub, diffusers 0.43.0+stub)" in printed


@pytest.mark.parametrize(
    "fields",
    [{"prompt": ""}, {"prompt": "{in.Subject} in oil", "usePrompt": False}],
    ids=["empty", "usePrompt=False"],
)
def test_with_no_template_the_pipeline_gets_the_text_inputs_in_port_order(
    tmp_path: Path, stub_python: str, fields: dict[str, Any]
) -> None:
    @agent(transport="local", model="m", options={"steps": 2, "size": "64x64"}, **fields)
    class Untemplated:
        class Ports:
            Place = Port[str](direction="in")
            Subject = Port[str](direction="in")
            Image = Port[File](direction="out", ext=".png")

    Subjects, Places = _subjects("a lighthouse"), _subjects("a cliff")

    @workflow(outputs={"Image": File})
    def flow() -> None:
        s, p, u = Subjects(), Places(), Untemplated()
        connect(s.Out, u.Subject)
        connect(p.Out, u.Place)
        connect(u.Image, "Image")

    out = _run(flow, tmp_path, _project(tmp_path, stub_python, _folder_model(tmp_path)))
    (call,) = _events(tmp_path, "pipe.call")
    assert call["prompt"] == "a cliff, a lighthouse" and call["negative_prompt"] is None
    assert _png_text(out["Image"][0])["prompt"] == "a cliff, a lighthouse"


def test_two_agents_that_name_one_model_share_one_load(tmp_path: Path, stub_python: str) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    _run(_flow(_illustrator(), _illustrator()), tmp_path, source)
    assert len(_events(tmp_path, "from_pretrained")) == 1
    assert len(_events(tmp_path, "pipe.call")) == 2


# Two functions, not two classes of one name in one function: Python 3.10's
# inspect finds a class's source by its qualified name, and would read the
# first one's ports for both.
def _restyle(options: dict[str, Any]) -> Any:
    @agent(prompt="the same street at dusk", transport="local", model="m", options=options)
    class Restyle:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    return Restyle


def _inpaint(options: dict[str, Any]) -> Any:
    @agent(prompt="the same street at dusk", transport="local", model="m", options=options)
    class Inpaint:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Mask = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    return Inpaint


@pytest.mark.parametrize("form", ["image-to-image", "inpainting"])
def test_image_to_image_and_inpainting_come_from_the_loaded_pipeline(
    tmp_path: Path, stub_python: str, form: str
) -> None:
    inpainting = form == "inpainting"
    options: dict[str, Any] = {"strength": 0.5, "steps": 10}
    if inpainting:
        options["roles"] = {"Reference": "reference", "Mask": "mask"}
    else:
        options["size"] = "64x48"

    Restyle = _inpaint(options) if inpainting else _restyle(options)
    ports = ("Reference", "Mask") if inpainting else ("Reference",)

    @workflow(inputs={port: File for port in ports}, outputs={"Image": File})
    def flow() -> None:
        r = Restyle()
        for port in ports:
            connect(port, getattr(r, port))
        connect(r.Image, "Image")

    pictures = {"Reference": _picture(tmp_path, "street", 100, 70)}
    if inpainting:
        pictures["Mask"] = _picture(tmp_path, "mask", 100, 70)
    out = _run(flow, tmp_path, _project(tmp_path, stub_python, _folder_model(tmp_path)), pictures)
    (made,) = _events(tmp_path, "from_pipe")
    auto = "AutoPipelineForInpainting" if inpainting else "AutoPipelineForImage2Image"
    assert made == {**made, "auto": auto, "source": "StableDiffusionXLPipeline"}
    (call,) = _events(tmp_path, "pipe.call")
    assert call["strength"] == 0.5 and call["steps"] == 10
    if inpainting:
        # The reference's size, to the multiple of 8 below it; the mask in grey.
        assert call["pipeline"] == "StableDiffusionXLInpaintPipeline"
        assert (call["width"], call["height"]) == (96, 64)
        assert call["image"] == [100, 70, "RGB"] and call["mask"] == [100, 70, "L"]
    else:
        # An image-to-image call takes no size: the reference is resized.
        assert call["pipeline"] == "StableDiffusionXLImg2ImgPipeline"
        assert call["width"] is None and call["image"] == [64, 48, "RGB"]
    assert _png_text(out["Image"][0])["form"] == form


def _jpeg(path: Path, width: int, height: int, orientation: int) -> str:
    """The head of a JPEG of ``width`` by ``height`` stored pixels, with an
    EXIF orientation: what the stand-in of Pillow reads of one."""
    entry = struct.pack("<HHIHH", 0x0112, 3, 1, orientation, 0)
    tiff = b"II*\x00" + struct.pack("<I", 8) + struct.pack("<H", 1) + entry + b"\x00" * 4
    exif = b"Exif\x00\x00" + tiff
    frame = b"\x08" + struct.pack(">HH", height, width) + b"\x03" + b"\x01\x22\x00" * 3
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\xff\xd8"
        + b"\xff\xe1"
        + struct.pack(">H", len(exif) + 2)
        + exif
        + b"\xff\xc0"
        + struct.pack(">H", len(frame) + 2)
        + frame
        + b"\xff\xd9"
    )
    return str(path)


def _grey16(path: Path, side: int, value: int) -> str:
    """A 16-bit grey PNG of one value."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    row = b"\x00" + struct.pack(">H", value) * side
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", side, side, 16, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(row * side))
        + chunk(b"IEND", b"")
    )
    return str(path)


def _tiff(path: Path, kind: str, value: float, side: int = 4) -> str:
    """An uncompressed greyscale TIFF of one value: 32-bit signed integers
    (``kind`` ``I``) or floats (``F``), which Pillow opens in modes I and F."""
    pixels = struct.pack("<f" if kind == "F" else "<i", value) * (side * side)
    entries = [
        (256, 4, side),
        (257, 4, side),
        (258, 3, 32),
        (259, 3, 1),
        (262, 3, 1),
        (273, 4, 8),
        (277, 3, 1),
        (278, 4, side),
        (279, 4, len(pixels)),
        (339, 3, 3 if kind == "F" else 2),
    ]
    ifd = struct.pack("<H", len(entries))
    for tag, field, number in entries:
        packed = struct.pack("<HH", number, 0) if field == 3 else struct.pack("<I", number)
        ifd += struct.pack("<HHI", tag, field, 1) + packed
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"II*\x00" + struct.pack("<I", 8 + len(pixels)) + pixels + ifd + b"\0" * 4)
    return str(path)


@pytest.mark.parametrize("kind", ["exif", "16-bit", "32-bit"])
def test_a_reference_is_read_as_it_is_shown(tmp_path: Path, stub_python: str, kind: str) -> None:
    """A camera's portrait is stored as a landscape with an EXIF orientation,
    which is applied; a 16-bit grey image (Pillow's I;16, or mode I with
    values within 0..65535) is scaled to 8 bits, where a plain conversion
    would make every value above 255 white."""
    Restyle = _restyle({"strength": 0.5, "steps": 10})

    @workflow(inputs={"Reference": File}, outputs={"Image": File})
    def flow() -> None:
        r = Restyle()
        connect("Reference", r.Reference)
        connect(r.Image, "Image")

    if kind == "exif":
        # Stored 96 by 64, shown turned a quarter (orientation 6): 64 by 96.
        picture = _jpeg(tmp_path / "pictures" / "portrait.jpg", 96, 64, 6)
    elif kind == "16-bit":
        picture = _grey16(tmp_path / "pictures" / "grey16.png", 16, 32768)
    else:
        picture = _tiff(tmp_path / "pictures" / "grey32.tif", "I", 32768, 16)
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    _run(flow, tmp_path, source, {"Reference": picture})
    (call,) = _events(tmp_path, "pipe.call")
    if kind == "exif":
        assert call["image"] == [64, 96, "RGB"]
        assert _events(tmp_path, "exif_transpose") == [
            {"event": "exif_transpose", "pid": call["pid"], "orientation": 6}
        ]
    else:
        # 32,768 of 65,535 is 127 of 255, not white.
        assert call["image"] == [16, 16, "RGB"] and call["image_colour"] == [127, 127, 127]


@pytest.mark.parametrize(
    ("kind", "value", "said"),
    [
        (
            "I",
            70000,
            "is of 32-bit integers from 70000 to 70000 (Pillow's mode I), beyond the 0 "
            "to 65535 of a 16-bit image",
        ),
        (
            "I",
            -3,
            "is of 32-bit integers from -3 to -3 (Pillow's mode I), beyond the 0 to "
            "65535 of a 16-bit image",
        ),
        ("F", 0.5, "is of floating-point values (Pillow's mode F, here from 0.5 to 0.5)"),
    ],
    ids=["32-bit-beyond-16", "32-bit-negative", "float"],
)
def test_a_reference_whose_white_is_unknown_is_refused(
    tmp_path: Path, stub_python: str, kind: str, value: float, said: str
) -> None:
    """Read as they are, a float image of 0 to 1 is black, and one of 32-bit
    integers beyond 65,535 scaled from 2**31 is black too: refused, naming
    the mode and what to save it as."""
    Restyle = _restyle({"strength": 0.5, "steps": 10})

    @workflow(inputs={"Reference": File}, outputs={"Image": File})
    def flow() -> None:
        r = Restyle()
        connect("Reference", r.Reference)
        connect(r.Image, "Image")

    picture = _tiff(tmp_path / "pictures" / "wide.tif", kind, value)
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source, {"Reference": picture})
    assert err.value.code == "bad-input"
    assert f"the reference image {said}" in str(err.value)
    assert (
        "and wfpy cannot know which value is white: save it as an 8-bit or 16-bit greyscale "
        f"image, or as RGB. The image is {picture}. This was the engine "
    ) in str(err.value)
    assert _events(tmp_path, "pipe.call") == []


@pytest.mark.parametrize("form", ["image-to-image", "inpainting"])
def test_a_strength_that_leaves_no_step_is_refused_before_the_call(
    tmp_path: Path, stub_python: str, form: str
) -> None:
    """A pipeline runs int(steps * strength) of its steps; with none, image to
    image fails inside PyTorch, and inpainting once it has encoded the image.
    The engine refuses it first, with the least steps that run one."""
    inpainting = form == "inpainting"
    if inpainting:
        # No strength: the pipeline's own, 0.9999, runs no step of one.
        Agent = _inpaint({"steps": 1, "roles": {"Reference": "reference", "Mask": "mask"}})
    else:
        Agent = _restyle({"steps": 4, "strength": 0.1})
    ports = ("Reference", "Mask") if inpainting else ("Reference",)

    @workflow(inputs={port: File for port in ports}, outputs={"Image": File})
    def flow() -> None:
        r = Agent()
        for port in ports:
            connect(port, getattr(r, port))
        connect(r.Image, "Image")

    pictures = {port: _picture(tmp_path, port.lower(), 64, 64) for port in ports}
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source, pictures)
    assert err.value.code == "bad-options"
    if inpainting:
        said = (
            "StableDiffusionXLInpaintPipeline runs int(steps * strength) of its steps, and "
            "steps = 1 at strength = 0.9999 (StableDiffusionXLInpaintPipeline's default) runs "
            "none: give steps = 2 or more at that strength, or a higher strength"
        )
    else:
        said = (
            "StableDiffusionXLImg2ImgPipeline runs int(steps * strength) of its steps, and "
            "steps = 4 at strength = 0.1 runs none: give steps = 10 or more at that strength, "
            "or a higher strength"
        )
    assert said in str(err.value)
    # Refused before the call: the model is not released.
    assert _events(tmp_path, "pipe.call") == []
    assert "was released" not in str(err.value)


_FORM_INPUTS = {
    "text-to-image": (),
    "image-to-image": ("reference",),
    "inpainting": ("reference", "mask"),
}


@pytest.mark.parametrize("form", list(_FORM_INPUTS))
def test_a_size_the_pipeline_cannot_make_is_refused_and_the_model_kept(
    tmp_path: Path, stub_python: str, form: str
) -> None:
    """Sides that are not multiples of the pipeline's factor (its image
    processor's, 8 for SDXL): text to image and inpainting would refuse them
    in their check of the arguments, and image to image would make a smaller
    image. The engine refuses them before the call, and the model stays
    loaded: the next generation runs without a load."""
    folder = _pipeline(tmp_path / "models" / "m")
    inputs = {role: _picture(tmp_path, role, 64, 64) for role in _FORM_INPUTS[form]}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        refused = {**_generate(tmp_path, folder, 2), "inputs": inputs}
        refused["options"]["size"] = "100x60"
        with pytest.raises(ModelHostError) as err:
            host.request(refused, timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        # Ten steps: image to image's strength, 0.3, runs three of them.
        host.request({**_generate(tmp_path, folder, 10), "inputs": inputs}, timeout=60)
    assert err.value.code == "bad-options"
    pipeline = {
        "text-to-image": "StableDiffusionXLPipeline",
        "image-to-image": "StableDiffusionXLImg2ImgPipeline",
        "inpainting": "StableDiffusionXLInpaintPipeline",
    }[form]
    assert str(err.value) == (
        f"{pipeline} makes images whose width and height divide by 8, and size = 100x60 does not: "
        "give 96x56 or 104x64"
    )
    assert len(_events(tmp_path, "pipe.call")) == 1
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_options_a_pipeline_refuses_before_its_first_step_keep_the_model(
    tmp_path: Path, stub_python: str
) -> None:
    """A pipeline that checks its sides and says no factor of its own refuses
    the size itself, before its first step: the options are bad, the model
    is not released, and the next generation runs without a load."""
    folder = _pipeline(tmp_path / "models" / "m", cls="StubPipelineWithoutFactor")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        refused = _generate(tmp_path, folder, 2)
        refused["options"]["size"] = "100x60"
        with pytest.raises(ModelHostError) as err:
            host.request(refused, timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_sized(tmp_path, folder, 64), timeout=60)
    assert err.value.code == "bad-options"
    assert str(err.value) == (
        "StubPipelineWithoutFactor refused the options: `height` and `width` have to be "
        "divisible by 8 but are 60 and 100."
    )
    assert [call["height"] for call in _events(tmp_path, "pipe.call")] == [60, 64]
    assert _events(tmp_path, "pipe.step")[0]["step"] == 1
    assert len(_events(tmp_path, "from_pretrained")) == 1


# ── A negative prompt the pipeline did not use ──────────────────────────


@pytest.mark.parametrize(
    ("options", "env", "said"),
    [
        (
            {"guidance": 1.0, "negative_prompt": "fog"},
            {},
            "[wfpy][agent] i: the negative prompt was not used: StableDiffusionXLPipeline ran "
            "without classifier-free guidance at guidance 1, and drops the negative prompt "
            "without it: raise options['guidance'] above 1, or remove options['negative_prompt']",
        ),
        ({"guidance": 7.0, "negative_prompt": "fog"}, {}, None),
        ({"guidance": 1.0}, {}, None),
        # A UNet that takes the guidance as an input runs none at any scale:
        # it is the pipeline that says so, not a rule of wfpy's.
        (
            {"guidance": 7.0, "negative_prompt": "fog"},
            {"WFPY_STUB_TIME_COND_PROJ_DIM": 256},
            "[wfpy][agent] i: the negative prompt was not used: StableDiffusionXLPipeline ran "
            "without classifier-free guidance at guidance 7, and drops the negative prompt "
            "without it; it does not run it for this model: remove options['negative_prompt']",
        ),
    ],
    ids=["guidance-1", "guidance-7", "no-negative", "guidance-as-input"],
)
def test_a_negative_prompt_the_pipeline_did_not_use_is_said(
    tmp_path: Path,
    stub_python: str,
    capsys: pytest.CaptureFixture[str],
    options: dict[str, Any],
    env: dict[str, Any],
    said: str | None,
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path), **env)
    options = {"steps": 2, "size": "64x64", **options}
    out = _run(_flow(_illustrator(options=options)), tmp_path, source)
    lines = [line for line in capsys.readouterr().out.splitlines() if "was not used" in line]
    assert lines == ([said] if said else [])
    (call,) = _events(tmp_path, "pipe.call")
    assert call["negative_prompt"] == options.get("negative_prompt")
    assert Path(out["Image"][0]).is_file()


def test_a_pipeline_that_does_not_say_its_guidance_is_not_said_to_drop_anything() -> None:
    class Plain:
        pass

    class Raising:
        @property
        def do_classifier_free_guidance(self) -> bool:
            raise RuntimeError("no unet")

    assert driver._negative_prompt_unused(Plain(), "fog") is None
    assert driver._negative_prompt_unused(Raising(), "fog") is None


# ── The sampler ─────────────────────────────────────────────────────────


def _schedulers(tmp_path: Path) -> list[dict[str, Any]]:
    """The scheduler each call ran with: its class and what a sampler sets."""
    keys = ("_class_name", "use_karras_sigmas", "algorithm_type", "timestep_spacing")
    return [
        {key: call["scheduler"].get(key) for key in keys if key in call["scheduler"]}
        for call in _events(tmp_path, "pipe.call")
    ]


def _leading(folder: Path) -> Path:
    """The model's own scheduler configured as SDXL's is: a sampler keeps
    what it does not set."""
    config = {"timestep_spacing": "leading", "steps_offset": 1, "use_karras_sigmas": True}
    (folder / "scheduler" / "scheduler_config.json").write_text(json.dumps(config))
    return folder


@pytest.mark.parametrize("form", list(_FORM_INPUTS))
def test_a_sampler_is_one_calls_and_the_models_own_scheduler_comes_back(
    tmp_path: Path, stub_python: str, form: str
) -> None:
    folder = _leading(_pipeline(tmp_path / "models" / "m"))
    inputs = {role: _picture(tmp_path, role, 64, 64) for role in _FORM_INPUTS[form]}

    def generation(**options: Any) -> dict[str, Any]:
        request = {**_generate(tmp_path, folder, 10), "inputs": inputs}
        request["options"].update(options)
        return request

    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        host.request(generation(sampler="dpm++-2m-sde"), timeout=60)
        facts = _png_text(tmp_path / "a.png")
        host.request(generation(), timeout=60)
        host.request(generation(sampler="euler"), timeout=60)
        # Text to image after the others: the model's own scheduler.
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    own = {"_class_name": "EulerDiscreteScheduler", "use_karras_sigmas": True}
    assert _schedulers(tmp_path) == [
        {
            "_class_name": "DPMSolverMultistepScheduler",
            "algorithm_type": "sde-dpmsolver++",
            "use_karras_sigmas": False,
            "timestep_spacing": "leading",
        },
        {**own, "timestep_spacing": "leading"},
        {**own, "use_karras_sigmas": False, "timestep_spacing": "leading"},
        {**own, "timestep_spacing": "leading"},
    ]
    assert facts["sampler"] == "dpm++-2m-sde" and facts["form"] == form
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_the_models_own_scheduler_comes_back_after_a_cancel_and_a_refusal(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m", cls="StubPipelineWithoutFactor")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STEP_S=0.05) as host:
        host.request(_load(folder), timeout=60)
        cancelled = _generate(tmp_path, folder, 100_000)
        cancelled["options"]["sampler"] = "unipc"
        rid = host.submit(cancelled)
        assert host.wait_for_event("step", 2, timeout=60)
        host.cancel(rid)
        with pytest.raises(ModelHostError) as stopped:
            host.wait(rid, 30)
        host.forget(rid)
        # A size the pipeline refuses itself, before its first step.
        refused = _generate(tmp_path, folder, 2)
        refused["options"].update(sampler="ddim", size="100x60")
        with pytest.raises(ModelHostError) as bad:
            host.request(refused, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert stopped.value.code == "cancelled" and bad.value.code == "bad-options"
    names = [scheduler["_class_name"] for scheduler in _schedulers(tmp_path)]
    assert names == ["UniPCMultistepScheduler", "DDIMScheduler", "EulerDiscreteScheduler"]
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_sampler_the_models_scheduler_does_not_take_is_refused_before_a_step(
    tmp_path: Path, stub_python: str
) -> None:
    # A model on LCM's scheduler, which lists no other.
    folder = _pipeline(
        tmp_path / "models" / "m", extra={"scheduler": ["diffusers", "LCMScheduler"]}
    )
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        refused = _generate(tmp_path, folder, 2)
        refused["options"]["sampler"] = "euler"
        with pytest.raises(ModelHostError) as err:
            host.request(refused, timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "bad-options"
    assert str(err.value) == (
        "StableDiffusionXLPipeline runs LCMScheduler, and sampler 'euler' "
        "(EulerDiscreteScheduler) is not among the schedulers it can be replaced by; the "
        "samplers this model takes are lcm"
    )
    assert len(_events(tmp_path, "pipe.call")) == 1


def test_lcm_is_taken_by_a_model_of_the_discrete_schedulers(
    tmp_path: Path, stub_python: str
) -> None:
    # LCM's scheduler lists no other and none lists it; diffusers makes it
    # from an SDXL scheduler for an LCM LoRA, and it gives Vega and SDXL a
    # picture without one too (the real model is the judge: see the
    # proposal).
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        request = _generate(tmp_path, folder, 2)
        request["options"]["sampler"] = "lcm"
        host.request(request, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    names = [scheduler["_class_name"] for scheduler in _schedulers(tmp_path)]
    assert names == ["LCMScheduler", "EulerDiscreteScheduler"]


#: Sana's scheduler, as its folder configures it: diffusers' multistep
#: scheduler on flow sigmas, which the table's entries would break (Karras
#: sigmas over them give numbers that are not finite: a black image).
_SANA_SCHEDULER = {
    "prediction_type": "flow_prediction",
    "use_flow_sigmas": True,
    "flow_shift": 3.0,
    "use_karras_sigmas": False,
}


def _flow_model(folder: Path, scheduler: str) -> Path:
    _pipeline(folder, extra={"scheduler": ["diffusers", scheduler]})
    config = _SANA_SCHEDULER if scheduler == "DPMSolverMultistepScheduler" else {"shift": 3.0}
    (folder / "scheduler" / "scheduler_config.json").write_text(json.dumps(config))
    return folder


@pytest.mark.parametrize(
    ("scheduler", "said"),
    [
        ("DPMSolverMultistepScheduler", "prediction_type = 'flow_prediction'"),
        ("FlowMatchEulerDiscreteScheduler", "a flow-match scheduler class"),
    ],
)
def test_a_flow_matching_model_takes_no_sampler_and_is_kept(
    tmp_path: Path, stub_python: str, scheduler: str, said: str
) -> None:
    folder = _flow_model(tmp_path / "models" / "m", scheduler)
    errors = []
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        for sampler in ("dpm++-2m-karras", "euler"):
            refused = _generate(tmp_path, folder, 2)
            refused["options"]["sampler"] = sampler
            with pytest.raises(ModelHostError) as err:
                host.request(refused, timeout=60)
            errors.append(err.value)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert [error.code for error in errors] == ["bad-options"] * 2
    assert str(errors[0]) == (
        f"StableDiffusionXLPipeline runs a flow-matching model ({scheduler} with {said}), and a "
        "flow-matching model takes no sampler of wfpy's table, 'dpm++-2m-karras' included: it "
        "runs with its own scheduler; remove options['sampler']"
    )
    # Refused before the call; the plain call ran with the model's own.
    (call,) = _events(tmp_path, "pipe.call")
    assert call["scheduler"]["_class_name"] == scheduler
    assert (tmp_path / "a.png").is_file()


@pytest.mark.parametrize(
    ("scheduler", "config", "key"),
    [
        ("FlowMatchEulerDiscreteScheduler", {"shift": 3.0}, "shift"),
        ("DPMSolverMultistepScheduler", _SANA_SCHEDULER, "flow_shift"),
    ],
)
def test_a_shift_is_this_calls_under_the_key_its_scheduler_reads(
    tmp_path: Path, stub_python: str, scheduler: str, config: dict[str, Any], key: str
) -> None:
    """``shift``: the model's own scheduler made again with the shift under
    the key its class reads, for that call only; the next call has the
    config's own."""
    folder = _pipeline(tmp_path / "models" / "m", extra={"scheduler": ["diffusers", scheduler]})
    (folder / "scheduler" / "scheduler_config.json").write_text(json.dumps(config))
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        shifted = _generate(tmp_path, folder, 2)
        shifted["options"]["shift"] = 6
        host.request(shifted, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    first, second = (c["scheduler"] for c in _events(tmp_path, "pipe.call"))
    assert (first["_class_name"], first[key], second[key]) == (scheduler, 6.0, config[key])


@pytest.mark.parametrize(
    ("scheduler", "config", "shift", "says"),
    [
        (
            "EulerDiscreteScheduler",
            {},
            2.0,
            "this model cannot take options['shift']: its noise schedule has no shift to set. "
            "Remove options['shift'] from the agent. Detail: StableDiffusionXLPipeline takes no "
            "shift: it runs EulerDiscreteScheduler, which reads no flow shift; a shift is read "
            "by FlowMatchEulerDiscreteScheduler, and by UniPCMultistepScheduler and "
            "DPMSolverMultistepScheduler with use_flow_sigmas.",
        ),
        (
            "UniPCMultistepScheduler",
            {},
            2.0,
            "it runs UniPCMultistepScheduler without use_flow_sigmas, which then reads no "
            "flow_shift",
        ),
        (
            "FlowMatchEulerDiscreteScheduler",
            {"use_dynamic_shifting": True},
            2.0,
            "its FlowMatchEulerDiscreteScheduler sets use_dynamic_shifting: it shifts by the "
            "picture's size (mu), which the pipeline computes, and reads no shift",
        ),
        ("FlowMatchEulerDiscreteScheduler", {}, 0, "shift must be a number more than 0, not 0"),
        # Beside a sampler the shift is read first, never dropped.
        (
            "EulerDiscreteScheduler",
            {},
            {"shift": 2.0, "sampler": "euler"},
            "StableDiffusionXLPipeline takes no shift: it runs EulerDiscreteScheduler, which "
            "reads no flow shift",
        ),
        # Branches its set_timesteps reads before use_flow_sigmas.
        (
            "UniPCMultistepScheduler",
            {"use_flow_sigmas": True, "use_karras_sigmas": True},
            2.0,
            "its UniPCMultistepScheduler sets use_karras_sigmas, which its set_timesteps reads "
            "before use_flow_sigmas, and then reads no flow_shift",
        ),
        (
            "DPMSolverMultistepScheduler",
            {"use_flow_sigmas": True, "use_lu_lambdas": True},
            2.0,
            "its DPMSolverMultistepScheduler sets use_lu_lambdas, which its set_timesteps reads "
            "before use_flow_sigmas, and then reads no flow_shift",
        ),
    ],
    ids=["discrete", "no-flow-sigmas", "dynamic", "zero", "beside-a-sampler", "karras", "lu"],
)
def test_a_shift_its_scheduler_does_not_read_is_refused_and_the_model_kept(
    tmp_path: Path,
    stub_python: str,
    scheduler: str,
    config: dict[str, Any],
    shift: Any,
    says: str,
) -> None:
    folder = _pipeline(tmp_path / "models" / "m", extra={"scheduler": ["diffusers", scheduler]})
    (folder / "scheduler" / "scheduler_config.json").write_text(json.dumps(config))
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        refused = _generate(tmp_path, folder, 2)
        refused["options"].update(shift if isinstance(shift, dict) else {"shift": shift})
        with pytest.raises(ModelHostError) as error:
            host.request(refused, timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
    assert error.value.code == "bad-options"
    assert says in str(error.value)
    assert not _events(tmp_path, "pipe.call")


def test_a_second_image_of_one_colour_leaves_none_of_its_firing(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    request = _generate(tmp_path, folder, 2)
    second = {**request["outputs"][0], "port": "Other", "path": str(tmp_path / "b.png"), "seed": 7}
    request["outputs"].append(second)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NONFINITE_SEED=7) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="one colour for output 'Other'") as err:
            host.request(request, timeout=60)
    assert err.value.code == "blank-output" and not list(tmp_path.glob("**/*.png"))


def test_an_image_of_one_colour_is_not_delivered_and_the_model_is_kept(
    tmp_path: Path, stub_python: str
) -> None:
    """A pipeline whose numbers were not finite makes a black image without
    an error (the stand-in, for a prompt that holds WFPY_STUB_NONFINITE, as
    a model that overflows in float16 on some inputs)."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NONFINITE="overflow") as host:
        host.request(_load(folder), timeout=60)
        blank = _generate(tmp_path, folder, 2)
        blank["prompt"] = "a lighthouse that overflows"
        blank["options"]["extra"] = {"guidance_rescale": 0.7}
        with pytest.raises(ModelHostError) as err:
            host.request(blank, timeout=60)
        written = (tmp_path / "a.png").exists()
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "blank-output" and not written
    assert str(err.value) == (
        "StableDiffusionXLPipeline made an image of one colour for output 'Image' (every pixel "
        "0, 0, 0), and it was not delivered. Either the model's numbers were not finite at "
        'float16: set dtype = "float32" (or "bfloat16", where the device runs it) in '
        "[models.m]; or options['extra'] does not suit the model: remove it. The model stays "
        "loaded"
    )
    assert (tmp_path / "a.png").is_file()
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_an_image_is_of_one_colour_only_when_every_band_is() -> None:
    class Picture:
        def __init__(self, extrema: Any) -> None:
            self.extrema = extrema

        def getextrema(self) -> Any:
            return self.extrema

    class Model:
        dtype = "float16"

    def blank(extrema: Any) -> bool:
        try:
            driver._check_not_blank(Picture(extrema), {"port": "Image"}, {}, Model(), "P", "m")
        except driver.Refused as exc:
            return exc.code == "blank-output"
        return False

    # One band that varies is a picture (a red gradient on black).
    assert not blank(((0, 200), (0, 0), (0, 0)))
    assert not blank((3, 9))  # a greyscale image's (min, max)
    assert blank(((7, 7), (7, 7), (7, 7)))
    assert blank((0, 0))


def test_two_agents_on_one_model_each_run_their_own_sampler(
    tmp_path: Path, stub_python: str
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    first = _illustrator(options={"steps": 2, "sampler": "euler-a"})
    second = _illustrator(options={"steps": 2, "sampler": "heun"})
    out = _run(_flow(first, second), tmp_path, source)
    assert len(_events(tmp_path, "from_pretrained")) == 1
    names = sorted(scheduler["_class_name"] for scheduler in _schedulers(tmp_path))
    assert names == ["EulerAncestralDiscreteScheduler", "HeunDiscreteScheduler"]
    samplers = {_png_text(out[port][0])["sampler"] for port in ("Image", "Other")}
    assert samplers == {"euler-a", "heun"}


# ── Extra arguments of the call ─────────────────────────────────────────


def test_extra_arguments_reach_the_call_as_written(tmp_path: Path, stub_python: str) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    options = {"steps": 2, "extra": {"guidance_rescale": 0.7}}
    out = _run(_flow(_illustrator(options=options)), tmp_path, source)
    (call,) = _events(tmp_path, "pipe.call")
    assert call["guidance_rescale"] == 0.7 and call["dropped"] == []
    assert _png_text(out["Image"][0])["extra"] == {"guidance_rescale": 0.7}


def test_an_extra_argument_the_call_does_not_name_is_refused_and_the_model_kept(
    tmp_path: Path, stub_python: str
) -> None:
    """SDXL's call takes any keyword (``**kwargs``) and drops one it does not
    know: the engine reads the arguments it names."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        errors = []
        for extra in ({"true_cfg_scale": 4.0}, {"kwargs": {}}, {"guidance_scale": 2.0}):
            refused = _generate(tmp_path, folder, 2)
            refused["options"]["extra"] = extra
            with pytest.raises(ModelHostError) as err:
                host.request(refused, timeout=60)
            errors.append(err.value)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert [error.code for error in errors] == ["bad-options"] * 3
    assert [str(error) for error in errors] == [
        "StableDiffusionXLPipeline takes no true_cfg_scale, which options['extra'] gives",
        "StableDiffusionXLPipeline takes no kwargs, which options['extra'] gives",
        "options['extra'] gives guidance_scale, which the engine sets itself",
    ]
    assert len(_events(tmp_path, "pipe.call")) == 1


# ── What a table's keys do ──────────────────────────────────────────────


@pytest.mark.parametrize(
    ("host", "model", "env", "dtype", "placed"),
    [
        ("", "", {}, "float16", ("to", "cuda:0")),
        ('device = "cpu"', "", {}, "float32", ("to", "cpu")),
        ("", "", {"WFPY_STUB_CUDA": "0", "WFPY_STUB_MPS": "1"}, "float16", ("to", "mps")),
        (
            'device = "cuda:1"',
            'dtype = "bfloat16"',
            {"WFPY_STUB_CUDA_COUNT": "2"},
            "bfloat16",
            ("to", "cuda:1"),
        ),
        ("", 'dtype = "float32"\noffload = "model"', {}, "float32", ("model", "cuda:0")),
        ("", 'offload = "sequential"', {}, "float16", ("sequential", "cuda:0")),
        ("", 'offload = "group"', {}, "float16", ("group", "cuda:0")),
    ],
)
def test_device_dtype_and_offload_act_on_the_load(
    tmp_path: Path,
    stub_python: str,
    host: str,
    model: str,
    env: dict[str, str],
    dtype: str,
    placed: tuple[str, str],
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, table=model), host=host, **env)
    _run(_flow(_illustrator()), tmp_path, source)
    assert _events(tmp_path, "from_pretrained")[0]["torch_dtype"] == f"torch.{dtype}"
    how, device = placed
    if how == "to":
        assert [e["device"] for e in _events(tmp_path, "pipe.to")] == [device]
        assert _events(tmp_path, "pipe.offload") == []
    else:
        (offload,) = _events(tmp_path, "pipe.offload")
        assert (offload["kind"], offload["device"]) == (how, device)
        assert f"; {dtype} on {device}, offload {how}; " in capsys.readouterr().out
        assert _events(tmp_path, "pipe.to") == []
    (call,) = _events(tmp_path, "pipe.call")
    assert call["generator_devices"] == [device]


#: A model of the hub that is not here, and that the run may download.
VEGA = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'


def test_an_offload_off_cuda_is_refused_with_nothing_downloaded(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/vega")
    table = VEGA + 'offload = "model"\n'
    source = _project(tmp_path, stub_python, table, host='device = "cpu"', download=True)
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator("vega")), tmp_path, source)
    assert err.value.code == "bad-options"
    assert "offload = 'model'" in str(err.value) and "runs on cpu" in str(err.value)
    assert _events(tmp_path, "download.files") == _events(tmp_path, "from_pretrained") == []


def test_what_the_request_alone_refuses_is_said_with_nothing_downloaded(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/vega")
    said = {"dtype": "int3", "offload": "disk", "kind": "scent"}
    with _stub_host(tmp_path, stub_python) as host:
        for key, value in said.items():
            load = _load(Path("org/vega"), download=True, **{key: value})
            with pytest.raises(ModelHostError, match=f"{key} '{value}' is none of") as err:
                host.request(load, timeout=60)
            assert err.value.code == "bad-options"
    assert _events(tmp_path, "download.files") == []


def test_the_estimate_says_why_a_model_has_no_figure_before_its_folder(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Its table has named the model: the reason comes next."""
    folder = json.dumps(str(_pipeline(tmp_path / "models" / "m")))
    tables = f'[models.a]\nmodel = {folder}\noffload = "model"\n[models.b]\nmodel = {folder}\n'
    source = _project(tmp_path, stub_python, tables, host='device = "cpu"')
    with pytest.raises(ModelHostError, match="needs a CUDA GPU"):
        _run(_flow(_illustrator("a"), _illustrator("b")), tmp_path, source)
    assert "local models: a (offload = 'model' needs a CUDA GPU, and" in capsys.readouterr().out


def test_a_first_run_says_the_room_of_models_that_are_all_to_be_downloaded(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """None of them has a figure yet; the device has, and each load is held to
    it, where the line said that nothing is checked."""
    for name in ("org/vega", "org/lyra"):
        _publish(tmp_path, name)
    tables = VEGA + VEGA.replace("vega", "lyra")
    source = _project(tmp_path, stub_python, tables, download=True, WFPY_STUB_FREE_MB=30000)
    _run(_flow(_illustrator("vega"), _illustrator("lyra")), tmp_path, source)
    out = capsys.readouterr().out
    [line] = [line for line in out.splitlines() if "the run's local models:" in line]
    assert "model host 'default' (cuda:0), the run's local models: vega (" in line
    assert "; room 27,952 MB (30,000 MB free on the device" in line


@pytest.mark.parametrize(
    "says", ["raise job.error('bad-options', 'No such size.')", "return 40"], ids=["no", "figure"]
)
def test_the_estimate_has_the_room_beside_an_engine_without_pytorch(
    tmp_path: Path, stub_python: str, says: str
) -> None:
    """The device is read by the model whose engine has one."""
    from test_engine_door import CODE, _engine
    from test_engine_door import _load as _load_of

    plain = _engine(tmp_path / "e", CODE + f"\ndef weights_mb(request, job):\n    {says}\n")
    models = [_load_of(plain, key="p"), _load(_pipeline(tmp_path / "models" / "m"))]
    with _stub_host(tmp_path, stub_python, WFPY_STUB_FREE_MB=30000) as host:
        reply = host.request({"op": "estimate", "models": models}, timeout=60)
    assert (reply["device"], reply["capacityMb"]) == ("cuda:0", 27952)


def test_vae_tiling_acts_and_is_part_of_the_load_key(tmp_path: Path, stub_python: str) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    tables = (
        f"[models.tiled]\nmodel = {json.dumps(str(folder))}\nvae_tiling = true\n"
        f"[models.whole]\nmodel = {json.dumps(str(folder))}\n"
    )
    source = _project(tmp_path, stub_python, tables)
    _run(_flow(_illustrator("tiled"), _illustrator("whole")), tmp_path, source)
    # One model, two loads: a tiled VAE is not the one the other agent asked for.
    assert len(_events(tmp_path, "from_pretrained")) == 2
    assert len(_events(tmp_path, "vae.enable_tiling")) == 1


@pytest.mark.parametrize("threads", [None, 3])
def test_threads_sets_pytorchs_cpu_threads(
    tmp_path: Path, stub_python: str, threads: int | None
) -> None:
    host = f"threads = {threads}" if threads else ""
    source = _project(tmp_path, stub_python, _folder_model(tmp_path), host=host)
    _run(_flow(_illustrator()), tmp_path, source)
    expected = [{"count": threads}] if threads else []
    assert [{"count": e["count"]} for e in _events(tmp_path, "torch.set_num_threads")] == expected


@pytest.mark.parametrize(
    ("host", "model", "free_mb", "needs", "budget"),
    [
        # 1,502 MB of fp16 weights; 3,000 MB free less the 2,048 of headroom.
        (
            "",
            "",
            3000,
            "1,502",
            "952 MB are free after the headroom: 3,000 MB free on the device, and 0 MB the "
            "host's PyTorch holds unused, less headroom_mb = 2,048",
        ),
        ("headroom_mb = 0", "", 3000, "", ""),
        # float32 doubles the weights the header gives as float16.
        (
            "headroom_mb = 0",
            'dtype = "float32"',
            2000,
            "3,004",
            "2,000 MB are free after the headroom: 2,000 MB free on the device, and 0 MB the "
            "host's PyTorch holds unused, less headroom_mb = 0",
        ),
        # memory_mb replaces the device's free memory.
        (
            "memory_mb = 1000",
            "",
            30000,
            "1,502",
            "1,000 MB are left of memory_mb = 1,000, with nothing loaded",
        ),
        ("memory_mb = 1600", "", 100, "", ""),
        # A model with an offload keeps its weights off the device.
        ("", 'offload = "model"', 100, "", ""),
    ],
)
def test_a_load_that_does_not_fit_the_memory_budget_is_refused(
    tmp_path: Path,
    stub_python: str,
    host: str,
    model: str,
    free_mb: int,
    needs: str,
    budget: str,
) -> None:
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path, table=model, unet_mb=1500),
        host=host,
        WFPY_STUB_FREE_MB=free_mb,
    )
    flow = _flow(_illustrator())
    if not needs:
        _run(flow, tmp_path, source)
        return
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source)
    assert err.value.code == "no-memory"
    message = str(err.value)
    assert f"loading 'm' needs about {needs} MB of weights, and {budget}" in message
    assert "Loaded: nothing" in message and "[models.m] host =" in message
    assert _events(tmp_path, "from_pretrained") == []


def _sized(tmp_path: Path, folder: Path, side: int) -> dict[str, Any]:
    """A generation of 2 steps of one image of ``side`` by ``side``."""
    request = _generate(tmp_path, folder, 2)
    request["options"]["size"] = f"{side}x{side}"
    return request


def test_the_budget_counts_each_models_weights_and_the_largest_generation(
    tmp_path: Path, stub_python: str
) -> None:
    """A model takes its weights for good, and while it generates what its
    largest generation added, measured over what was allocated before it,
    not the process's peak; generations on one host do not all run at once,
    so the budget counts the largest one for each that can. The models are
    kept for the run (``residency = "run"``): a load that does not fit is
    refused, and no idle model released for it."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "abc"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"memory_mb": 1500},
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
    ) as host:
        host.request(_load(folders["a"], key="a", name="a", residency="run"), timeout=60)
        peaks = []
        for side in (64, 128, 64):
            request = _sized(tmp_path, folders["a"], side)
            request["key"] = "a"
            peaks.append(host.request(request, timeout=60)["peakMb"])
        # Each generation's own: the weights and what it added, 100 MB for
        # each 64 by 64 pixels; the model keeps its largest, not its first.
        assert peaks == [602, 902, 602]
        host.request(_load(folders["b"], key="b", name="b", residency="run"), timeout=60)
        request = _sized(tmp_path, folders["b"], 64)
        request["key"] = "b"
        host.request(request, timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folders["c"], key="c", name="c"), timeout=60)
    assert err.value.code == "no-memory"
    message = str(err.value)
    # 1,500 less 2 x 502 of weights, less the largest generation (a's, 400).
    assert (
        "loading 'c' needs about 502 MB of weights, and 96 MB are left of memory_mb = 1,500 "
        "once the 1,004 MB of weights loaded and the 400 MB of the largest generation of a "
        "loaded model are counted. Loaded: a (502 MB of weights, and 400 MB more at its largest "
        "generation, last used "
    ) in message
    assert re.search(r"b \(502 MB of weights, and 100 MB more at its largest generation", message)


def test_the_free_memory_counts_what_the_host_holds_unused(
    tmp_path: Path, stub_python: str
) -> None:
    """Without memory_mb, a load is checked against the device's free memory,
    and the memory the host's PyTorch holds and does not use, which the
    device counts as used, is free to the host: each model's process gives
    it back before the room is read, since another process's load cannot use
    a process's cache. The largest generation of a loaded model is counted
    as with memory_mb, since it needs that room again at its next firing.
    The model is kept for the run, so the load is refused rather than made
    room for."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        WFPY_STUB_FREE_MB=3100,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
    ) as host:
        host.request(_load(folders["a"], key="a", name="a", residency="run"), timeout=60)
        request = _sized(tmp_path, folders["a"], 128)
        request["key"] = "a"
        host.request(request, timeout=60)
        # The generation left 400 MB in PyTorch's cache, which a's process
        # gives back: the device has 3,100 - 502 MB free, the headroom
        # 2,048: 550 MB, less the 400 MB a's next generation takes.
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folders["b"], key="b", name="b"), timeout=60)
    assert err.value.code == "no-memory"
    assert (
        "loading 'b' needs about 502 MB of weights, and 150 MB are free after the headroom: "
        "2,598 MB free on the device, and 502 MB PyTorch in the host holds (its models' "
        "included), less headroom_mb = 2,048, less the 502 MB of weights loaded, and less the "
        "400 MB of the largest generation of a loaded model."
    ) in str(err.value)


@pytest.mark.parametrize("setting", ["memory_mb", "headroom_mb"])
def test_a_generation_past_the_budget_is_said_with_its_figures(
    tmp_path: Path, stub_python: str, setting: str
) -> None:
    """A load is held to the budget, a generation cannot be (its size is
    known once it has run): one that went past it is said in its reply, with
    the figures, and the one under it is not. The measure is the memory the
    host held of the device, its cache included, not what it allocated. The
    host gives the cache back after a generation past the budget: a small
    one after it is not said, and a large one again is."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    if setting == "memory_mb":
        table: dict[str, Any] = {"memory_mb": 1000}
        env = {"WFPY_STUB_WEIGHTS_MB": 502, "WFPY_STUB_CALL_MB": 100}
    else:
        table = {}
        env = {"WFPY_STUB_FREE_MB": 3100, "WFPY_STUB_WEIGHTS_MB": 502, "WFPY_STUB_CALL_MB": 100}
    with _stub_host(tmp_path, stub_python, table, **env) as host:
        host.request(_load(folder), timeout=60)
        sides = (64, 192, 64, 192)
        replies = [host.request(_sized(tmp_path, folder, side), timeout=60) for side in sides]
    assert "overBudget" not in replies[0]
    # 502 MB of weights and 100 MB of the call's, the cache given back.
    assert "overBudget" not in replies[2], replies[2]["overBudget"]
    past = replies[1]["overBudget"]
    assert replies[3]["overBudget"] == past
    # 502 MB of weights, and 100 MB for each of the 9 tiles of 64 by 64.
    if setting == "memory_mb":
        assert past == {
            "setting": "memory_mb",
            "limitMb": 1000,
            "overMb": 402,
            "peakMb": 1402,
            "allocatedMb": 1402,
            "device": "cuda:0",
            "heldAfterMb": 502,
            "message": f"host 'stub-{tmp_path.name}' (cuda:0) went past memory_mb = 1,000 by "
            "402 MB: PyTorch in the host held 1,402 MB of the device at this generation's peak "
            "(1,402 MB of it allocated), the loaded models' weights included; it gave "
            "PyTorch's cache back after the generation, and holds 502 MB of the device now",
        }
    else:
        # The device's 3,100 MB, less the 1,402 the host took at the peak.
        assert past == {
            "setting": "headroom_mb",
            "limitMb": 2048,
            "freeMb": 1698,
            "overMb": 350,
            "peakMb": 1402,
            "allocatedMb": 1402,
            "device": "cuda:0",
            "heldAfterMb": 502,
            "message": f"host 'stub-{tmp_path.name}' (cuda:0) left 1,698 MB of the device free "
            "at this generation's peak, 350 MB less than headroom_mb = 2,048: PyTorch in the "
            "host held 1,402 MB of the device at this generation's peak (1,402 MB of it "
            "allocated), the loaded models' weights included; it gave PyTorch's cache back "
            "after the generation, and holds 502 MB of the device now",
        }


def test_the_budget_holds_the_memory_the_host_held_not_what_it_allocated(
    tmp_path: Path, stub_python: str
) -> None:
    """The budget is held to what PyTorch in the host held of the device at
    the generation's peak, not to what it had allocated in it: an allocator
    that reserves in blocks of 1,000 MB holds 2,000 MB where 1,402 MB are
    allocated, which passes memory_mb = 1,500 though the allocated memory
    does not."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    env = {"WFPY_STUB_WEIGHTS_MB": 502, "WFPY_STUB_CALL_MB": 100, "WFPY_STUB_BLOCK_MB": 1000}
    with _stub_host(tmp_path, stub_python, {"memory_mb": 1500}, **env) as host:
        host.request(_load(folder), timeout=60)
        replies = [host.request(_sized(tmp_path, folder, side), timeout=60) for side in (64, 192)]
    assert "overBudget" not in replies[0]
    assert replies[1]["overBudget"] == {
        "setting": "memory_mb",
        "limitMb": 1500,
        "overMb": 500,
        "peakMb": 2000,
        "allocatedMb": 1402,
        "device": "cuda:0",
        "heldAfterMb": 1000,
        "message": f"host 'stub-{tmp_path.name}' (cuda:0) went past memory_mb = 1,500 by "
        "500 MB: PyTorch in the host held 2,000 MB of the device at this generation's peak "
        "(1,402 MB of it allocated), the loaded models' weights included; it gave "
        "PyTorch's cache back after the generation, and holds 1,000 MB of the device now",
    }


def test_a_runs_generation_past_memory_mb_names_the_file_that_set_it(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path),
        host="memory_mb = 1000",
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
    )
    _run(_flow(_illustrator(options={"size": "192x192", "steps": 2})), tmp_path, source)
    connectors = Path(source).parent / ".wfpy" / "connectors.toml"
    said = [line for line in capsys.readouterr().out.splitlines() if "memory budget" in line]
    assert said == [
        "[wfpy][agent] i: the generation with model 'm' took host 'default' past its memory "
        f"budget (memory_mb, set in {connectors}): host 'default' (cuda:0) went past memory_mb "
        "= 1,000 by 402 MB: PyTorch in the host held 1,402 MB of the device at this "
        "generation's peak (1,402 MB of it allocated), the loaded models' weights included; "
        "it gave PyTorch's cache back after the generation, and holds 502 MB of the device "
        "now. It generated; a larger generation, or another model loaded beside it, may run "
        "out of the device's memory"
    ]


_OFFLOAD, _SMALLER = "set an offload in [models.m]", "set a smaller dtype in [models.m]"


_PARTS = {"default": "float16", "vae": "float32"}


@pytest.mark.parametrize(
    ("at", "table", "ways"),
    [
        ("load", {}, [_OFFLOAD]),
        ("load", {"dtype": "float16"}, [_OFFLOAD]),
        ("load", {"dtype": "float32"}, [_OFFLOAD, _SMALLER]),
        ("load", {"dtype": _PARTS}, [_OFFLOAD]),
        ("load", {"dtype": {**_PARTS, "default": "float32"}}, [_OFFLOAD, _SMALLER]),
        ("generate", {}, [_OFFLOAD]),
        ("generate", {"dtype": "float32"}, [_OFFLOAD, _SMALLER]),
        ("generate", {"dtype": _PARTS}, [_OFFLOAD]),
        ("generate", {"dtype": "float32", "offload": "sequential"}, [_SMALLER]),
        ("generate", {"dtype": "float16", "offload": "model"}, []),
    ],
)
def test_out_of_memory_names_no_way_the_model_has_already(
    tmp_path: Path, stub_python: str, at: str, table: dict[str, Any], ways: list[str]
) -> None:
    """A smaller dtype only where the model runs in a larger one than another
    of its engine's, and an offload only where the table has none. What the
    agent asks for takes no memory of a load."""
    folder = _video_pipeline(tmp_path / "models" / "wan", cls="WanPipeline", **WAN_T2V)
    request = _video_generate(tmp_path, folder, {"steps": 1, "size": "64x48", "frames": 5})
    with (
        _stub_host(tmp_path, stub_python, WFPY_STUB_OOM=at) as host,
        pytest.raises(ModelHostError) as err,
    ):
        host.request(_video_load(folder, **table), timeout=60)
        host.request(request, timeout=60)
    assert err.value.code == "out-of-memory"
    said = str(err.value).partition("Give the host more memory")[2].partition(". ")[0]
    told = said.rstrip(".").replace(", or ", ", ").split(", ")[1:]
    asks = ["ask for fewer frames", "ask for a smaller size"] if at == "generate" else []
    assert told == [*asks, *ways], str(err.value)


@pytest.mark.parametrize("at", ["load", "generate"])
def test_out_of_memory_is_said_with_what_is_loaded(
    tmp_path: Path, stub_python: str, at: str
) -> None:
    """Out of memory in a load or a generation: said, and the memory given
    back once the error is gone, a collection first."""
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path), WFPY_STUB_OOM=at, WFPY_STUB_WEIGHTS_MB=900
    )
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "out-of-memory"
    message = str(err.value)
    doing = "loading 'm'" if at == "load" else "generating with 'm'"
    assert f"host 'default' (cuda:0) ran out of memory {doing}: CUDA out of memory" in message
    assert ("ask for a smaller size" in message) == (at == "generate")
    assert "or set an offload in [models.m]." in message
    if at == "generate":
        assert message.endswith(". The model was unloaded, and loads again at its next use.")
        # The 900 MB of weights went back with the model's process.
        (built,) = _events(tmp_path, "from_pretrained")
        assert _gone_within([built["pid"]], 15)
    else:
        # The 900 MB of weights moved to the device are given back.
        assert _events(tmp_path, "torch.cuda.empty_cache")[-1]["reserved_mb"] == 0


@pytest.mark.parametrize("kind", ["image", "video"])
@pytest.mark.parametrize("budget", [None, 5000])
def test_under_memory_mb_a_generation_gives_its_cache_back(
    tmp_path: Path, stub_python: str, budget: int | None, kind: str
) -> None:
    """Under memory_mb, which counts each loaded model as its weights and the
    largest generation once, a model's process gives PyTorch's cache back
    after each generation, within the budget too: each model has a process
    of its own, and the caches idle processes kept would be room no count
    sees. Without it the cache stays for the next generation (the next
    generation of another model has it given back). A video gives it back
    once, after its last port's call."""
    table = {} if budget is None else {"memory_mb": budget}
    with _stub_host(
        tmp_path,
        stub_python,
        table,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_DECODE_MB=200,
    ) as host:
        if kind == "image":
            folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
            loaded = host.request(_load(folder), timeout=60)
            reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
        else:
            folder = _video_pipeline(tmp_path / "models" / "v")
            loaded = host.request(_video_load(folder), timeout=60)
            options = {"steps": 2, "size": "64x64"}
            reply = host.request(
                _video_generate(tmp_path, folder, options, exts=(".mp4", ".mp4")), timeout=60
            )
    assert "overBudget" not in reply
    log = _log(tmp_path)
    kinds = [entry["event"] for entry in log]
    first = kinds.index("pipe.decoded")
    last = len(kinds) - 1 - kinds[::-1].index("pipe.decoded")
    assert kinds.count("pipe.decoded") == (1 if kind == "image" else 2)
    assert "torch.cuda.empty_cache" not in kinds[first:last]
    emptied = [e for e in log[last + 1 :] if e["event"] == "torch.cuda.empty_cache"]
    if budget is None:
        assert emptied == [] or emptied[0]["allocated_mb"] == 0
    else:
        # The stand-in's weights on the device (WFPY_STUB_WEIGHTS_MB), its
        # cache of 300 MB less once given back.
        assert loaded["weightsMb"] and emptied[0]["allocated_mb"] == 502
        assert emptied[0]["reserved_mb"] < 802


@pytest.mark.parametrize("fails", ["oom", "error", "value"])
def test_a_pipeline_that_raised_is_released_and_loaded_again(
    tmp_path: Path, stub_python: str, fails: str
) -> None:
    """An error in a pipeline's decode leaves SDXL's VAE in float32, which
    fails every later decode, and the call's tensors held by the error. The
    host releases the model once the error is gone: the device's memory goes
    back, and the next firing loads the model again and generates. A
    ValueError once a step has run is such an error too."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(
        tmp_path,
        stub_python,
        WFPY_STUB_WEIGHTS_MB=900,
        WFPY_STUB_CALL_MB=10,
        WFPY_STUB_DECODE_MB=10,
        WFPY_STUB_DECODE_FAILS=fails,
        WFPY_STUB_DECODE_FAILS_ABOVE=64 * 64,
    ) as host:
        host.request(_load(folder), timeout=60)
        host.request(_sized(tmp_path, folder, 64), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sized(tmp_path, folder, 512), timeout=60)
        (failed,) = _events(tmp_path, "pipe.decode_failed")
        # The next firing: its load loads the model again, and it generates.
        assert host.request(_load(folder), timeout=60)["loadMs"] >= 1
        reply = host.request(_sized(tmp_path, folder, 64), timeout=60)
    assert err.value.code == ("out-of-memory" if fails == "oom" else "failed")
    message = str(err.value)
    if fails == "error":
        assert message.startswith(
            "StableDiffusionXLPipeline raised RuntimeError: the stand-in's decode failed"
        )
    elif fails == "value":
        assert message.startswith(
            "StableDiffusionXLPipeline raised ValueError: the stand-in's decode refused its "
            "latents"
        )
    else:
        assert "Loaded besides it: nothing." in message
    assert err.value.released and "loads" not in message
    # Held when the decode failed: the weights, the call's and the decode's.
    assert failed["allocated_mb"] == 900 + 640 + 640
    assert len(_events(tmp_path, "from_pretrained")) == 2
    assert reply["outputs"] and len(_events(tmp_path, "pipe.decoded")) == 2


class _Firing:
    """A generation through wfpy's client (``generate``) on its own thread:
    a load, then the generation, with the events it saw."""

    def __init__(
        self,
        host: ModelHost,
        tmp_path: Path,
        folder: Path,
        side: int,
        label: str,
        on_released: Any = None,
    ) -> None:
        #: What the run's events would say of it (`_generation_progress`).
        self.said: list[dict[str, Any]] = []
        progress = Progress(label, "m", self.said.append)
        self.started, self.waiting = threading.Event(), threading.Event()
        self.released: list[tuple[str, int]] = []
        self.reply: dict[str, Any] | None = None
        self.error: BaseException | None = None
        request = _sized(tmp_path, folder, side)
        request["label"] = label
        request["outputs"][0]["path"] = str(tmp_path / f"{label}.png")

        def on_event(event: dict[str, Any]) -> None:
            progress.event(event)
            if event.get("event") == "started":
                self.started.set()
            elif event.get("event") == "waiting":
                self.waiting.set()

        def released(said: str, times: int) -> None:
            self.released.append((said, times))
            if on_released is not None:
                on_released()

        def go() -> None:
            try:
                self.reply = generate(
                    host,
                    _load(folder),
                    request,
                    timeout_s=60,
                    on_event=on_event,
                    on_released=released,
                    on_load_event=progress.load_event,
                    on_loaded=progress.loaded,
                )[1]
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                self.error = exc
            finally:
                progress.close()

        self.thread = threading.Thread(target=go, daemon=True)
        self.thread.start()

    def end(self) -> None:
        self.thread.join(timeout=60)
        assert not self.thread.is_alive()


def _failing_host(tmp_path: Path, python: str) -> contextlib.AbstractContextManager[ModelHost]:
    """Generations of 0.4 s; the decode of one larger than 64 by 64 fails."""
    return _stub_host(
        tmp_path,
        python,
        WFPY_STUB_STEP_S=0.2,
        WFPY_STUB_DECODE_FAILS="error",
        WFPY_STUB_DECODE_FAILS_ABOVE=64 * 64,
    )


_RELEASED_UNDER_IT = (
    "model 'm' was released while this generation waited for it, after an error of the "
    "generation before it"
)


@pytest.mark.parametrize("waiters", [1, 2])
def test_a_generation_whose_model_is_released_under_it_loads_it_again(
    tmp_path: Path, stub_python: str, waiters: int
) -> None:
    """Another firing's error released the model this one waited for: wfpy
    loads it again, once for all who waited, and each generation runs."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _failing_host(tmp_path, stub_python) as host:
        holder = _Firing(host, tmp_path, folder, 512, "holder")
        assert holder.started.wait(30)
        waiting = [_Firing(host, tmp_path, folder, 64, f"w{n}") for n in range(waiters)]
        for firing in waiting:
            assert firing.waiting.wait(30)
        for firing in (holder, *waiting):
            firing.end()
    assert isinstance(holder.error, ModelHostError) and holder.error.code == "failed"
    for firing in waiting:
        assert firing.error is None and firing.reply is not None
        assert firing.reply["outputs"] and firing.released == [(_RELEASED_UNDER_IT, 1)]
        # Its second load is said as one that begins, however long it then
        # takes: a load past the events' period says so again, later.
        after = [e for e in firing.said if e["type"] != "agent.generation.step"]
        after = after[[e["type"] for e in after].index("agent.generation.waiting") + 1 :]
        loading = [e["seconds"] for e in after if e["type"].endswith(".loading")]
        assert loading[:1] == [0.0] and loading == sorted(loading)
        assert after[0]["type"].endswith((".starting", ".loading"))
    assert len(_events(tmp_path, "from_pretrained")) == 2
    assert len(_events(tmp_path, "pipe.decoded")) == waiters


def test_a_model_released_under_a_generation_again_and_again_fails_it(
    tmp_path: Path, stub_python: str
) -> None:
    """Each time the model is loaded again, another firing's error releases
    it while this one waits: past RELOADS_AT_MOST loads, the generation
    fails, and says how many times."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _failing_host(tmp_path, stub_python) as host:
        holders = [_Firing(host, tmp_path, folder, 512, "h0")]
        assert holders[0].started.wait(30)

        def another_holder() -> None:
            # Before the waiter loads the model again, another firing loads
            # it and holds it, with a generation that fails.
            holders.append(_Firing(host, tmp_path, folder, 512, f"h{len(holders)}"))
            assert holders[-1].started.wait(30)

        waiter = _Firing(host, tmp_path, folder, 64, "w", on_released=another_holder)
        assert waiter.waiting.wait(30)
        waiter.end()
        for holder in holders:
            holder.end()
    assert len(holders) == RELOADS_AT_MOST + 1 == 3
    assert [times for _, times in waiter.released] == [1, 2]
    assert isinstance(waiter.error, ModelHostError) and waiter.error.code == "released"
    assert str(waiter.error) == (
        f"{_RELEASED_UNDER_IT}. It was released 3 times under this generation, and wfpy loads "
        "a model again for one generation 2 times at most"
    )
    assert len(_events(tmp_path, "from_pretrained")) == 3
    assert _events(tmp_path, "pipe.decoded") == []


def test_a_generation_sent_after_its_model_was_released_is_told_so(
    tmp_path: Path, stub_python: str
) -> None:
    """A firing whose load came before another's error, and whose generation
    after it, finds no model: the host says it was released, and why."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _failing_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError):
            host.request(_sized(tmp_path, folder, 512), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_sized(tmp_path, folder, 64), timeout=60)
    assert err.value.code == "released"
    assert str(err.value) == "model 'm' was released after an error of the generation before it"


def test_a_firing_says_when_its_model_is_loaded_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from wfpy import _model_host_client as client

    source = _plain_project(tmp_path, '[models.m]\nengine = "fake"\n')

    def released_once(*args: Any, **kwargs: Any) -> Any:
        kwargs["on_released"](_RELEASED_UNDER_IT, 1)
        return generate(*args, **kwargs)

    monkeypatch.setattr(client, "generate", released_once)
    _run(_flow(_illustrator()), tmp_path, source)
    assert f"[wfpy][agent] i: {_RELEASED_UNDER_IT}; loading it again\n" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("host", "env", "said"),
    [
        (
            "",
            {"WFPY_STUB_CAPABILITY": "6.1", "WFPY_STUB_ARCHES": "sm_70,sm_80"},
            "no kernels for the GPU of host 'default'. cuda:0 is a Stub GPU of compute "
            "capability 6.1 (sm_61), and torch 2.14.1+stub has kernels for sm_70, sm_80. Name an "
            "interpreter with a PyTorch build for this GPU in [hosts.default] python =",
        ),
        ('device = "cuda"', {"WFPY_STUB_CUDA": "0"}, "sees no CUDA device"),
        (
            'device = "cuda:2"',
            {},
            "this PyTorch sees 1 CUDA device(s), and host 'default' asks for cuda:2",
        ),
        ('device = "mps"', {}, "has no MPS device"),
        ('device = "tpu"', {}, "device 'tpu' is none of cuda, cuda:N, mps, cpu and auto"),
    ],
)
def test_a_device_the_build_cannot_run_on_is_refused(
    tmp_path: Path, stub_python: str, host: str, env: dict[str, str], said: str
) -> None:
    """At once: its model, which this run may download, is not fetched."""
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, stub_python, VEGA, host=host, download=True, **env)
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator("vega")), tmp_path, source)
    assert err.value.code == "device-unsupported"
    assert said in str(err.value)
    assert _events(tmp_path, "download.files") == []


def test_a_newer_device_runs_on_kernels_of_its_major(tmp_path: Path, stub_python: str) -> None:
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path),
        WFPY_STUB_CAPABILITY="8.9",
        WFPY_STUB_ARCHES="sm_80",
    )
    _run(_flow(_illustrator()), tmp_path, source)


# ── The cancel, and what the engine prints ──────────────────────────────


@contextlib.contextmanager
def _stub_host(
    tmp_path: Path, python: str, table: dict[str, Any] | None = None, **env: Any
) -> Iterator[ModelHost]:
    """A host of the stand-ins with ``env``, and the settings of its table."""
    settings = {
        "WFPY_STUB_LOG": str(tmp_path / "stub.jsonl"),
        "WFPY_STUB_REMOTE": str(tmp_path / "hub"),
        "HF_HOME": str(tmp_path / "hf"),
        # One card for the host's model processes; their CUDA contexts are
        # nothing unless a test gives them a size.
        "WFPY_STUB_DEVICE": str(tmp_path / "device"),
        "WFPY_MODEL_HOST_CONTEXT_MB": "0",
        **{key: str(value) for key, value in env.items()},
    }
    REGISTRY.run_started()
    try:
        spec = HostSpec(
            name=f"stub-{tmp_path.name}",
            python=python,
            env=tuple(sorted(settings.items())),
            **(table or {}),
        )
        host, _ = REGISTRY.host_for(spec)
        yield host
    finally:
        REGISTRY.run_finished()


def _load(folder: Path, **fields: Any) -> dict[str, Any]:
    """The load of no agent (``asks``), with the table's own keys among the
    ``fields``."""
    table = {"dtype": "auto", "offload": "none", "vae_tiling": False, "variant": "fp16"}
    table |= {key: fields.pop(key) for key in table if key in fields}
    return {
        "op": "load",
        "key": str(folder),
        "engine": _engines.driver().host_said(""),
        "name": "m",
        "model": str(folder),
        "kind": "image",
        "table": table,
        "asks": [],
        **fields,
    }


def _generate(tmp_path: Path, folder: Path, steps: int) -> dict[str, Any]:
    return {
        "op": "generate",
        "key": str(folder),
        "label": "a",
        "name": "m",
        "kind": "image",
        "prompt": "a lighthouse",
        "options": {"steps": steps},
        "outputs": [{"port": "Image", "ext": ".png", "seed": 1, "path": str(tmp_path / "a.png")}],
    }


def test_a_cancel_stops_a_generation_at_the_end_of_a_step(tmp_path: Path, stub_python: str) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STEP_S=0.05) as host:
        host.request(_load(folder), timeout=60)
        rid = host.submit(_generate(tmp_path, folder, 100_000))
        assert host.wait_for_event("step", 3, timeout=60)
        cancelled_at = time.monotonic()
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        took = time.monotonic() - cancelled_at
        host.forget(rid)
        steps = len(_events(tmp_path, "pipe.step"))
        decoded = _events(tmp_path, "pipe.decoded")
        written = (tmp_path / "a.png").exists()
        # The engine's own cancel is not an error of the pipeline's: the
        # model is kept, and generates.
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        after = host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "cancelled" and took < 10
    # It ended at a step's end: no decode, and no file.
    assert 3 <= steps < 100_000
    assert decoded == [] and not written
    assert after["outputs"] and len(_events(tmp_path, "from_pretrained")) == 1


def test_a_pipeline_that_cannot_be_cancelled_is_refused(tmp_path: Path, stub_python: str) -> None:
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path, cls="StubPipelineWithoutCallback")
    )
    # The run's check and the load, by one rule.
    with pytest.raises(SettingRefused, match="wfpy runs only models it can stop part way"):
        _run(_flow(_illustrator()), tmp_path, source)
    with _stub_host(tmp_path, stub_python) as host, pytest.raises(ModelHostError) as err:
        host.request(_load(tmp_path / "models" / "m"), timeout=60)
    assert err.value.code == "unsupported-pipeline"
    assert "StubPipelineWithoutCallback takes no callback_on_step_end" in str(err.value)


def test_what_the_engine_and_its_libraries_print_reaches_stderr(
    tmp_path: Path, stub_python: str, caplog: pytest.LogCaptureFixture
) -> None:
    """The stand-ins print to sys.stdout and write to descriptor 1 when
    imported, looking at the cache, downloading (in the host's download
    process), loading and generating: the protocol holds."""
    _publish(tmp_path, "org/noisy")
    source = _project(
        tmp_path,
        stub_python,
        '[models.m]\nmodel = "org/noisy"\n',
        download=True,
        WFPY_STUB_NOISE=1,
    )
    with caplog.at_level(logging.DEBUG, logger="wfpy.model_host"):
        out = _run(_flow(_illustrator()), tmp_path, source)
    assert Path(out["Image"][0]).is_file()
    said = "\n".join(r.getMessage() for r in caplog.records)
    for where in ("import", "look", "fetch", "from_pretrained", "call"):
        assert f"stub {where}: a line printed to standard output" in said
        assert f"stub {where}: a line written to descriptor 1" in said


# ── What the engine refuses ─────────────────────────────────────────────


def test_an_interpreter_without_diffusers_is_engine_missing(
    tmp_path: Path, bare_python: str
) -> None:
    source = _project(tmp_path, bare_python, _folder_model(tmp_path))
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "engine-missing"
    message = str(err.value)
    assert message.startswith("i: the engine 'diffusers' needs ")
    assert "This was the engine 'diffusers' with the model 'm', on the host 'default'" in message
    assert "[hosts.default] python =" in message
    if sys.version_info < (3, 11):
        assert "needs Python 3.11 or newer, and the model host 'default' runs Python 3" in message
    else:
        names = "torch, diffusers, transformers, accelerate, safetensors, Pillow (PIL)"
        assert f"needs {names}, which the model host 'default' does not have." in message
        assert "First, torch: PyTorch, the build for your card: https://pytorch.org" in message
        command = f"{bare_python} -m pip install 'diffusers>="
        assert f"Then install the others, and what only some models need: {command}" in message


@pytest.mark.parametrize(
    ("layout", "said"),
    [
        (
            {"unet": "bin"},
            "the weights of unet (diffusion_pytorch_model.bin) are not safetensors, and wfpy "
            "reads safetensors and no other kind, since only pickle reads them",
        ),
        (
            {"unet": "gguf"},
            "the weights of unet (diffusion_pytorch_model.gguf) are not safetensors but GGUF, "
            "and wfpy reads safetensors and no other kind",
        ),
        (
            {"unet": "onnx"},
            "the weights of unet (model.onnx) are not safetensors but ONNX, and wfpy reads "
            "safetensors and no other kind",
        ),
        ({"cls": "MyOwnPipeline"}, "has no pipeline 'MyOwnPipeline', which the model's"),
        (
            {"extra": {"refiner": ["my_code", "Refiner"]}},
            "neither diffusers nor transformers has my_code.Refiner, which the model's "
            "model_index.json names for refiner",
        ),
        (
            {"extra": {"refiner": ["diffusers", "NoSuchModel"]}},
            "neither diffusers nor transformers has diffusers.NoSuchModel, which the model's "
            "model_index.json names for refiner",
        ),
    ],
)
def test_a_folder_wfpy_would_not_load_safely_is_refused(
    tmp_path: Path, stub_python: str, layout: dict[str, Any], said: str
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, **layout))
    # In a run, by its check (a class) or its load (a file); and at the load.
    with pytest.raises((ModelHostError, SettingRefused)) as refused:
        _run(_flow(_illustrator()), tmp_path, source)
    assert said in str(refused.value)
    with _stub_host(tmp_path, stub_python) as host, pytest.raises(ModelHostError) as err:
        host.request(_load(tmp_path / "models" / "m"), timeout=60)
    assert err.value.code == "unsafe-model"
    assert said in str(err.value)
    assert ("pickle" in str(err.value)) is (layout.get("unet") == "bin")
    assert _events(tmp_path, "from_pretrained") == []


def test_a_safety_checker_of_diffusers_own_is_a_known_component(
    tmp_path: Path, stub_python: str
) -> None:
    extra = {"safety_checker": ["stable_diffusion", "StableDiffusionSafetyChecker"]}
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, extra=extra))
    checker = tmp_path / "models" / "m" / "safety_checker"
    checker.mkdir()
    (checker / "config.json").write_text("{}")
    _safetensors(checker / "model.fp16.safetensors", 1)
    _run(_flow(_illustrator()), tmp_path, source)


def test_a_folder_that_lacks_weights_is_not_loaded(tmp_path: Path, stub_python: str) -> None:
    tables = _folder_model(tmp_path)
    for name in ("diffusion_pytorch_model.fp16.safetensors", "diffusion_pytorch_model.safetensors"):
        (tmp_path / "models" / "m" / "vae" / name).unlink()
    source = _project(tmp_path, stub_python, tables)
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "failed" and "weights are missing for vae" in str(err.value)


def test_a_hub_model_without_safetensors_is_refused_before_a_byte(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/pickled", unet="bin")
    source = _project(tmp_path, stub_python, '[models.m]\nmodel = "org/pickled"\n', download=True)
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "unsafe-model"
    assert "no safetensors weights for each of its parts" in str(err.value)
    assert not _snapshot(tmp_path, "org/pickled").joinpath("unet").exists()


def test_a_hub_model_with_code_of_its_own_is_refused(tmp_path: Path, stub_python: str) -> None:
    _publish(tmp_path, "org/custom", cls=["my_pipeline", "MyPipeline"], code="my_pipeline.py")
    source = _project(tmp_path, stub_python, '[models.m]\nmodel = "org/custom"\n', download=True)
    # The check before the run reads its class on the hub, and refuses.
    with pytest.raises(SettingRefused, match="wfpy runs no code that comes with a model"):
        _run(_flow(_illustrator()), tmp_path, source)
    assert _events(tmp_path, "download.files") == []
    # A pull, which no agent asks, refuses it at the download.
    with pytest.raises(ModelHostError) as err:
        gen.pull_model("m", workspace=str(Path(source).parent))
    assert err.value.code == "unsafe-model"
    assert "the model asks to run code of its own, which wfpy never does" in str(err.value)
    # diffusers reads the model's model_index.json first, fetched into the
    # cache by the hub, and refuses before the snapshot: nothing else.
    assert [e["files"] for e in _events(tmp_path, "download.files")] == [["model_index.json"]]


def test_every_look_and_download_asks_for_safetensors_and_no_code(
    tmp_path: Path, stub_python: str
) -> None:
    _publish(tmp_path, "org/vega")
    # A table's env does not undo what the host sets.
    source = _project(
        tmp_path,
        stub_python,
        '[models.m]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        HF_HUB_DISABLE_IMPLICIT_TOKEN=0,
    )
    _run(_flow(_illustrator()), tmp_path, source)
    asked = _events(tmp_path, "download")
    # In the host and in its download process.
    assert len({entry["pid"] for entry in asked}) == 2
    assert all(e["disabled"] == {"implicit_token": "1", "telemetry": "1"} for e in asked)
    # The run's check before it starts and the load's look find no folder of
    # the model in the cache, with no library (the check reads the hub's index
    # and configs, no weight); then the download, and the look after it.
    assert [entry["local_files_only"] for entry in asked if "local_files_only" in entry] == [True]
    assert len(asked) == 2
    for entry in asked:
        assert entry["use_safetensors"] is True and entry["trust_remote_code"] is False
        assert entry["token"] is False and entry["variant"] == "fp16"
    # model_index.json first (diffusers' own order), then the snapshot.
    index, fetched = _events(tmp_path, "download.files")
    assert index["files"] == ["model_index.json"]
    # The variant's weights only, and nothing that is not safetensors.
    weights = [name for name in fetched["files"] if name.endswith(".safetensors")]
    assert weights and all(".fp16." in name for name in weights)


# ── Tokens ──────────────────────────────────────────────────────────────


@pytest.mark.parametrize("named", [False, True])
def test_a_token_is_sent_only_when_token_env_names_it(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, named: bool
) -> None:
    _publish(tmp_path, "org/gated", gated=True)
    table = '[models.m]\nmodel = "org/gated"\n'
    # A token in HF_TOKEN, which the hub would find by itself, is not used.
    source = _project(
        tmp_path,
        stub_python,
        table,
        download=True,
        HF_TOKEN="hf_good",
        WFPY_TEST_HF_TOKEN="hf_good",
        WFPY_STUB_TOKEN="hf_good",
    )
    _persons_host(source, monkeypatch)
    if named:
        # The person's own file names it (tests/test_hub_token.py: whose word).
        with (tmp_path / "config" / "wfpy" / "connectors.toml").open("a") as own:
            own.write('token_env = "WFPY_TEST_HF_TOKEN"\n')
        _run(_flow(_illustrator()), tmp_path, source)
        tokens = [e["token"] for e in _events(tmp_path, "download") if "local_files_only" not in e]
        assert tokens == ["hf_good"]
        # A look into the cache sends none.
        looks = [e["token"] for e in _events(tmp_path, "download") if "local_files_only" in e]
        assert looks and set(looks) == {False}
        return
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "no-access"
    assert "The model org/gated is gated" in str(err.value)
    assert "Access to model org/gated is restricted" in str(err.value)
    assert "hf_good" not in str(err.value)
    assert {e["token"] for e in _events(tmp_path, "download")} == {False}


def test_a_token_env_that_is_not_set_is_said(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    _publish(tmp_path, "org/gated", gated=True)
    source = _project(
        tmp_path,
        stub_python,
        '[models.m]\nmodel = "org/gated"\n',
        download=True,
    )
    _persons_host(source, monkeypatch)
    with (tmp_path / "config" / "wfpy" / "connectors.toml").open("a") as own:
        own.write('token_env = "WFPY_TEST_UNSET"\n')
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == "download-failed"
    assert "token_env names WFPY_TEST_UNSET, which is not set in the environment of host" in str(
        err.value
    )


# ── The three permissions to download ───────────────────────────────────


@pytest.mark.parametrize("route", ["none", "run", "table", "pull"])
def test_a_run_downloads_only_with_one_of_three_permissions(
    tmp_path: Path,
    stub_python: str,
    route: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _publish(tmp_path, "org/vega")
    table = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    # The table's permission is the user's file's.
    source = _project(tmp_path, stub_python, table, download=route == "table")
    if route == "pull":
        monkeypatch.chdir(Path(source).parent)
        reply = gen.pull_model("vega", workspace=".")
        assert reply["cached"] and reply["downloaded"]
        assert reply["files"] > 0 and reply["path"] == str(_snapshot(tmp_path, "org/vega"))
    flow = _flow(_illustrator("vega"))
    if route == "none":
        # Refused before the run starts (`_models_needed`); started all the
        # same, its firing says the three ways.
        from wfpy._models_needed import ModelsMissing

        with pytest.raises(ModelsMissing):
            _run(flow, tmp_path, source)
        with pytest.raises(ModelHostError) as err:
            _run(flow, tmp_path, source, allow_missing_models=True)
        message = str(err.value)
        assert err.value.code == "not-cached"
        assert (
            "i: model 'vega' (org/vega) is not in the Hugging Face cache of host 'default', "
            "and this run may not download it."
        ) in message
        assert "wfpy models pull vega" in message
        assert "--allow-model-download" in message
        assert "download = true in [models.vega]" in message
        # What `wfpy models needed --json` gives as the pull, given here too.
        fields = fields_of(err.value)
        project = str(Path(source).parent)
        assert (fields["store"], fields["command"]) == ("hub", "wfpy models pull vega")
        assert fields["pull"] == ["wfpy", "models", "pull", "vega", "--workspace", project]
        assert [fields["pull"]] == _pulls_needed(flow, source)
        assert not _snapshot(tmp_path, "org/vega").exists()
        assert _events(tmp_path, "download.files") == []
        return
    capsys.readouterr()
    _run(flow, tmp_path, source, allow_model_download=route == "run")
    printed = capsys.readouterr().out
    downloads = _events(tmp_path, "download.files")
    # model_index.json, then the snapshot's files.
    assert [d["files"][:1] for d in downloads][:1] == [["model_index.json"]]
    assert len(downloads) == 2
    if route == "pull":
        assert "downloading" not in printed
    else:
        cache = tmp_path / "hf" / "hub"
        assert (
            f"i: downloading model vega (org/vega) into the Hugging Face cache of host "
            f"'default' ({cache})"
        ) in printed
        assert re.search(r"i: downloaded vega: [\d,.]+ [KMG]B in \d+ s", printed), printed


def test_a_long_download_says_how_far_it_is(
    tmp_path: Path,
    stub_python: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gen, "PROGRESS_LINE_S", 0.5)
    _publish(tmp_path, "org/vega", unet_mb=40)
    # Bytes on disk to count: the header alone is a few hundred.
    unet = tmp_path / "hub" / "org--vega" / "files" / "unet"
    unet = unet / "diffusion_pytorch_model.fp16.safetensors"
    with unet.open("ab") as fp:
        fp.write(b"\0" * (3 * MIB))
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        WFPY_STUB_DOWNLOAD_S=0.3,
    )
    _run(_flow(_illustrator("vega")), tmp_path, source)
    printed = capsys.readouterr().out
    whole = sum(p.stat().st_size for p in _snapshot(tmp_path, "org/vega").rglob("*") if p.is_file())
    assert whole > 3 * MIB
    # What it will fetch, said once the hub has answered (its dry run),
    # before the first byte; then how far it is; then its end.
    # model_index.json is in the cache before the hub's dry run: diffusers
    # fetched it first.
    index = (_snapshot(tmp_path, "org/vega") / "model_index.json").stat().st_size
    plan = (
        f"i: downloading vega: 9 files, {gen._size(whole)}; 1 of them, {gen._size(index)}, "
        f"in the cache already; {gen._size(whole - index)} to fetch"
    )
    # A hub that takes its time to answer has a line or more before the plan,
    # with the bytes on disk alone (docs/model-downloads.md): what is said of
    # how far it is, is said after it.
    assert plan in printed, printed
    printed = printed.partition(plan)[2]
    assert re.search(
        r"i: downloading vega: [\d,.]+ [KMG]B of [\d,.]+ [KMG]B \(\d+\.\d%\), \d of 9 files",
        printed,
    ), printed
    assert gen.ON_DISK_NOTE not in printed
    end = r"i: downloaded vega: [\d,.]+ MB in \d+ s, [\d,.]+ [KM]B/s on average"
    assert re.search(end, printed), printed


def _json_lines(text: str) -> list[dict[str, Any]]:
    lines = [json.loads(line) for line in text.splitlines() if line.strip()]
    assert all(line["v"] == 1 and line["name"] for line in lines), lines
    return lines


@pytest.mark.parametrize("what", [["vega"], ["--lora", "style"]], ids=["model", "lora"])
def test_a_pull_says_nothing_of_the_unfinished_file_of_another_program(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    what: list[str],
) -> None:
    """The Hugging Face cache is every program's. A file that one of them wrote
    there during the pull, and that nobody is seen to hold (another person's, a
    container's, a killed ``hf download``'s), is none that this pull left."""
    _publish(tmp_path, "org/vega")
    _publish_lora(tmp_path, "org/style")
    model = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, stub_python, f'{model}[loras.style]\nmodel = "org/style"\n')
    monkeypatch.chdir(Path(source).parent)
    blobs = tmp_path / "hf" / "hub" / "models--org--other" / "blobs"
    blobs.mkdir(parents=True)
    theirs = blobs / "a1b2.c3d4.incomplete"
    theirs.touch()
    ended = threading.Event()

    def another() -> None:
        while not ended.wait(0.01):
            os.utime(theirs)  # as a write does, and nobody holds it open

    program = threading.Thread(target=another)
    program.start()
    try:
        status = _cli(monkeypatch, "models", "pull", *what, "--json-lines")
    finally:
        ended.set()
        program.join()
    end = _json_lines(capsys.readouterr().out)[-1]
    assert (status, end["outcome"]) == (0, "done") and "left" not in end, end
    assert theirs.is_file()


def test_a_pull_says_what_it_will_fetch_and_how_far_it_is(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``wfpy models pull --json-lines``: a start, the plan before the first
    byte (the hub's dry run), progress once a second, and one end; a model
    already whole has its end alone (docs/model-downloads.md)."""
    _publish(tmp_path, "org/vega")
    unet = tmp_path / "hub" / "org--vega" / "files" / "unet"
    with (unet / "diffusion_pytorch_model.fp16.safetensors").open("ab") as fp:
        fp.write(b"\0" * (2 * MIB))
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        # Over HTTP the hub fetches a blob it has once: files of the same
        # bytes are one fetch, so each is slower for the speed's 2 s; and
        # model_index.json is fetched before the plan, so its time is not
        # in the window the speed is measured over.
        WFPY_STUB_DOWNLOAD_S=1.2,
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega", "--json-lines") == 0
    lines = _json_lines(capsys.readouterr().out)
    whole = sum(p.stat().st_size for p in _snapshot(tmp_path, "org/vega").rglob("*") if p.is_file())
    start, *progress, end = lines
    assert start["event"] == "start" and start["kind"] == "model"
    assert (start["host"], start["model"]) == ("default", "org/vega")
    assert start["cache"] == str(tmp_path / "hf" / "hub")
    assert {line["event"] for line in progress} == {"progress"}
    # diffusers fetches model_index.json into the cache before the hub's
    # dry run: a progress line before the plan says no plan, and the plan
    # counts that file as in the cache already, done.
    before = [line for line in progress if "filesTotal" not in line]
    progress = progress[len(before) :]
    assert all("filesTotal" in line for line in progress), progress
    index = (_snapshot(tmp_path, "org/vega") / "model_index.json").stat().st_size
    first = progress[0]
    assert (first["filesTotal"], first["filesCached"], first["bytesTotal"]) == (9, 1, whole)
    assert (first["bytesDone"], first["sizesUnknown"]) == (index, 0)
    assert first["percent"] == math.floor(1000 * index / whole) / 10
    assert first["largestLeft"]["name"] == "unet/diffusion_pytorch_model.fp16.safetensors"
    # Nothing continued, nothing held to its hash.
    assert (first["bytesChecked"], first["checking"]) == (0, None)
    done = [line["bytesDone"] for line in progress]
    assert done == sorted(done) and done[-1] <= whole
    assert any(line["bytesPerSecond"] for line in progress), progress
    for line in progress:
        if line["percent"] is not None:
            assert line["percent"] == math.floor(1000 * line["bytesDone"] / whole) / 10
    # Over HTTP the hub counts each chunk it receives as it writes it
    # (``http_get``'s ``update_transfer``): what was received is what was
    # written, a byte not counted twice.
    received = [line["bytesReceived"] for line in progress]
    assert any(received), progress
    for line in progress:
        assert line["bytesReceived"] in (None, line["bytesDone"] - line["bytesCached"]), line
    assert end == {
        "v": 1,
        "event": "end",
        "name": "vega",
        "kind": "model",
        "outcome": "done",
        "downloaded": True,
        "path": str(_snapshot(tmp_path, "org/vega")),
        "files": 9,
        "bytes": whole,
        "seconds": end["seconds"],
        "bytesPerSecond": end["bytesPerSecond"],
        "restarted": [],
    }
    assert end["bytesPerSecond"] == pytest.approx(whole / end["seconds"], rel=0.2)
    # Whole in the cache: said at once, its end alone.
    assert _cli(monkeypatch, "models", "pull", "vega", "--json-lines") == 0
    (again,) = _json_lines(capsys.readouterr().out)
    assert (again["event"], again["outcome"], again["downloaded"]) == ("end", "done", False)
    # model_index.json, then the snapshot: nothing more after.
    assert len(_events(tmp_path, "download.files")) == 2


def _end_fields_documented() -> dict[str, set[str]]:
    """Each ``end`` outcome of ``--json-lines`` and the fields
    docs/model-downloads.md names for it (its backquoted names, a value's
    words in parentheses left out)."""
    text = (ROOT / "docs" / "model-downloads.md").read_text()
    part = text[text.index('- `{"event": "end", "outcome": ...}`') :]
    part = part[: part.index("\n\nA process that ends")]
    said: dict[str, set[str]] = {}
    for outcome, body in re.findall(r'- `"(\w+)"`: (.*?)(?=\n  - `"|\Z)', part, re.S):
        body = re.sub(r"\([^()]*\)", "", body.replace("\n", " "))
        said[outcome] = set(re.findall(r"`([A-Za-z]+)`", body))
    return said


def test_each_end_of_a_json_lines_pull_writes_the_fields_the_document_names(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """docs/model-downloads.md held to the writer: each outcome of a real
    ``wfpy models pull --json-lines`` (a download, a model whole already, a
    Ctrl-C, ``--discard``, a refusal) writes the fields the document names
    for it, and none it does not name."""
    documented = _end_fields_documented()
    assert set(documented) == {"done", "stopped", "discarded", "failed"}, documented
    common = {"v", "event", "name", "kind", "outcome"}
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        WFPY_STUB_DOWNLOAD_S=1.5,
    )
    # Stopped: a Ctrl-C once the download is under way.
    script = tmp_path / "pull.py"
    script.write_text(_PULL_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        while json.loads(_line(proc.stdout, "{", 60)).get("filesDone") is None:
            pass
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    ends = {"stopped": _json_lines(out)[-1]}
    monkeypatch.chdir(Path(source).parent)

    def end(*argv: str) -> dict[str, Any]:
        _cli(monkeypatch, "models", "pull", *argv, "--json-lines")
        return dict(_json_lines(capsys.readouterr().out)[-1])

    ends["discarded"] = end("vega", "--discard")
    _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n')
    ends["done"] = end("vega")
    whole = end("vega")
    ends["failed"] = end("vega", "--host", "other")
    # What an editor opens for the person, only where there is one: a gated
    # model's page, a file that a server keeps back and its address.
    documented["failed"] -= {"page", "address", "file"}
    for outcome, line in ends.items():
        assert line["outcome"] == outcome, (outcome, line)
        assert set(line) - common == documented[outcome], (outcome, line)
    # A model whole already: the end of a download less what only a
    # download has (the document's "for a download").
    assert whole["downloaded"] is False
    assert set(whole) - common == {"downloaded", "path", "files", "bytes"}


def test_a_pull_of_another_revision_than_the_tables_asks_for_that_one(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:  # fmt: skip
    _publish(tmp_path, "org/vega")
    table = '[models.vega]\nmodel = "org/vega"\nrevision = "main"\n'
    source = _project(tmp_path, stub_python, table, download=True)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega", "--revision", COMMIT) == 0
    asked = [x["revision"] for x in _log(tmp_path) if "revision" in x]
    assert asked and set(asked) == {COMMIT}
    assert f"downloading vega (org/vega@{COMMIT[:7]})" in capsys.readouterr().out


def test_the_pull_of_a_refused_run_brings_the_variant_of_its_agent(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:  # fmt: skip
    """The run said `wfpy models pull m`, which fetched the model without the
    variant, and was refused again with the same line."""
    _publish(tmp_path, "org/open")
    source = _project(tmp_path, stub_python, '[models.m]\nmodel = "org/open"\n')
    monkeypatch.chdir(Path(source).parent)
    flow = _flow(_illustrator("m", options={"variant": "fp16"}))
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source, allow_missing_models=True)
    pull = fields_of(err.value)["pull"]
    assert pull[3:6] == ["m", "--variant", "fp16"]
    assert _cli(monkeypatch, *pull[1:]) == 0, capsys.readouterr()
    _run(flow, tmp_path, source)


def test_a_projects_empty_variant_leaves_the_agent_its_own(
    tmp_path: Path, stub_python: str
) -> None:
    """The project undoes the person's ``variant`` by an empty one; what the
    library is given is what the files of the run say."""
    _publish(tmp_path, "org/open")
    table = '[models.m]\nmodel = "org/open"\nvariant = ""\n'
    source = _project(tmp_path, stub_python, table, download=True)
    own = tmp_path / "config" / "wfpy" / "connectors.toml"
    own.write_text(own.read_text() + 'variant = "ema"\n')
    flow = _flow(_illustrator(options={"variant": "fp16"}))
    _run(flow, tmp_path, source, agent_debug=True)
    assert {x["variant"] for x in _events(tmp_path, "from_pretrained")} == {"fp16"}
    [said] = (tmp_path / "out").rglob("i__response__0.json")
    assert '"variant": "fp16"' in said.read_text()


def test_a_size_the_hub_does_not_give_makes_no_total(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        WFPY_STUB_NO_SIZE="unet/diffusion_pytorch_model.fp16.safetensors",
        WFPY_STUB_DOWNLOAD_S=0.3,
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega", "--json-lines") == 0
    progress = [x for x in _json_lines(capsys.readouterr().out) if x["event"] == "progress"]
    assert progress
    for line in progress:
        assert (line["sizesUnknown"], line["percent"], line["secondsLeft"]) == (1, None, None)
    shutil.rmtree(tmp_path / "hf")
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    printed = capsys.readouterr().out
    assert "  9 files, 1 of them of a size the hub does not give; " in printed, printed
    assert "; at least " in printed


def test_the_lines_of_a_download_on_a_terminal_and_elsewhere(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On a terminal one line rewritten in place at each event, whose place
    the next line anyone says takes; elsewhere a line every PROGRESS_LINE_S."""
    from wfpy import _stdio_runtime
    from wfpy.connectors import ModelTable

    class Terminal(io.StringIO):
        def isatty(self) -> bool:
            return True

    monkeypatch.setenv("TERM", "xterm-256color")  # a terminal that rewrites a line
    table = ModelTable(name="vega", model="org/vega")
    plan = {"filesTotal": 3, "filesCached": 0, "bytesTotal": 3 * MIB, "sizesUnknown": 0}
    events = [
        {"event": "downloading", "cache": "/c", "bytes": 0, "seconds": 0},
        {"event": "downloading", **plan, "filesDone": 0, "bytesDone": 0, "percent": 0.0},
        *(
            {
                "event": "downloading",
                **plan,
                "filesDone": n,
                "bytesDone": n * MIB,
                "percent": round(100 * n / 3, 1),
                "bytesPerSecond": float(MIB),
                "secondsLeft": 3 - n,
            }
            for n in (1, 2)
        ),
    ]
    terminal = Terminal()
    monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(terminal, 1))
    lines = gen._DownloadLines("", table, "default", say_line=_stdio_runtime.say)
    for event in events:
        lines.event(event)
    _stdio_runtime.say("another line")
    monkeypatch.undo()
    written = terminal.getvalue()
    assert "\r  1 MB of 3 MB (33.3%), 1 of 3 files, 1.0 MB/s, 2 s left\x1b[K" in written
    assert written.endswith(
        "\r  2 MB of 3 MB (66.7%), 2 of 3 files, 1.0 MB/s, 1 s left\x1b[K\r\x1b[Kanother line\n"
    )
    # Elsewhere: lines, and no progress line within PROGRESS_LINE_S of the
    # first.
    said: list[str] = []
    lines = gen._DownloadLines("[wfpy][agent] i", table, "default", say_line=said.append)
    for event in events:
        lines.event(event)
    lines.event(
        {
            "event": "downloaded",
            **plan,
            "bytesDone": 3 * MIB,
            "bytesCached": 0,
            "seconds": 3.2,
            "bytesPerSecond": 3 * MIB / 3.2,
            "bytes": 3 * MIB,
        }
    )
    assert said == [
        "[wfpy][agent] i: downloading model vega (org/vega) into the Hugging Face cache of host "
        "'default' (/c)",
        "[wfpy][agent] i: downloading vega: 3 files, 3 MB; 3 MB to fetch",
        "[wfpy][agent] i: downloaded vega: 3 MB in 3 s, 960 KB/s on average",
    ]


def test_a_downloads_speed_is_its_last_seconds_and_its_time_left_follows() -> None:
    rate = host_program._Rate()
    # 1 MB/s for a minute, then 10 MB/s.
    for second in range(60):
        rate.add(float(second), second * MIB)
    for second in range(60, 71):
        rate.add(float(second), 59 * MIB + (second - 59) * 10 * MIB)
    assert rate.per_second() == pytest.approx(10 * MIB, rel=0.01)
    state = {
        "filesTotal": 2,
        "filesCached": 1,
        "filesDone": 1,
        "bytesTotal": 300 * MIB,
        "sizesUnknown": 0,
        "bytesCached": 100 * MIB,
        "written": 100 * MIB,
        "received": 0,
        "largestLeft": {"name": "unet", "bytes": 200 * MIB},
    }
    fields = host_program._progress_fields(state, 10.0 * MIB)
    # Cut, never rounded up: 66.66... is 66.6.
    assert (fields["bytesDone"], fields["percent"], fields["secondsLeft"]) == (200 * MIB, 66.6, 10)
    assert fields["bytesReceived"] is None
    # No speed yet: no time left; a size unknown: no percentage, no time.
    assert host_program._progress_fields(state, None)["secondsLeft"] is None
    unknown = host_program._progress_fields({**state, "sizesUnknown": 1}, 10.0 * MIB)
    assert (unknown["percent"], unknown["secondsLeft"]) == (None, None)
    # A window that saw less than RATE_MIN_BYTES written gives a speed and
    # no time left: a pipeline's first files are a few hundred bytes each.
    small = host_program._progress_fields(state, 100.0, host_program.RATE_MIN_BYTES - 1)
    assert (small["bytesPerSecond"], small["secondsLeft"]) == (100.0, None)
    assert rate.seen() == 10 * 10 * MIB
    # Before the hub has said what it will fetch: the fields are absent.
    assert host_program._progress_fields(None, 1.0) == {}
    fresh = host_program._Rate()
    fresh.add(0.0, 0)
    fresh.add(1.0, MIB)
    assert fresh.per_second() is None


def test_a_hub_that_cannot_be_asked_is_called_as_it_is() -> None:
    """A huggingface_hub without dry_run (or tqdm_class): no plan, the
    download as it was; the host then says the bytes on disk."""

    def old_snapshot_download(repo_id: str, *, revision: str | None = None) -> str:
        return "folder"

    tally = driver._Tally({"model": "org/vega"}, lambda **far: None)
    assert tally.planned(old_snapshot_download) is old_snapshot_download
    assert tally.state() is None


_PULL_JSON = """
import signal, sys
from wfpy import cli

signal.signal(signal.SIGINT, signal.default_int_handler)
sys.argv = ["wfpy", "models", "pull", "vega", "--json-lines"]
cli.main()
"""


def test_a_stopped_pull_is_listed_unfinished_and_the_next_pull_goes_on(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A Ctrl-C ends the JSON lines with ``stopped``; ``models list --check``
    says what the cache holds of what the download wanted, read from the
    cache; the next pull fetches only the rest, and a whole model has no
    note left beside it."""
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        WFPY_STUB_DOWNLOAD_S=1.5,
    )
    script = tmp_path / "pull.py"
    script.write_text(_PULL_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        deadline = time.monotonic() + 60
        seen: list[dict[str, Any]] = []
        while time.monotonic() < deadline:
            line = json.loads(_line(proc.stdout, "{", 60))
            seen.append(line)
            # A line before the plan (model_index.json fetched first) has no count.
            if line["event"] == "progress" and (line.get("filesDone") or 0) >= 2:
                break
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=60)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGINT, err[-3000:]
    end = _json_lines(out)[-1]
    assert (end["event"], end["outcome"], end["filesTotal"]) == ("end", "stopped", 9), out
    assert end["filesDone"] >= 2 and end["bytesTotal"] == seen[-1]["bytesTotal"]
    repo = tmp_path / "hf" / "hub" / "models--org--vega"
    assert _notes_in(repo)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    (row,) = json.loads(capsys.readouterr().out)["models"]
    unfinished = row["unfinished"]
    snapshot = _snapshot(tmp_path, "org/vega")
    have = [p for p in snapshot.rglob("*") if p.is_file()]
    assert unfinished["filesTotal"] == 9
    assert unfinished["filesHave"] == len(have) >= end["filesDone"]
    assert unfinished["bytesHave"] == sum(p.stat().st_size for p in have)
    assert unfinished["bytesTotal"] == end["bytesTotal"]
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", unfinished["startedAt"])
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    assert f"did not finish: {len(have)} of 9 files" in capsys.readouterr().out
    # The next pull fetches the rest: what was whole is in the cache already.
    assert _cli(monkeypatch, "models", "pull", "vega", "--json-lines") == 0
    lines = _json_lines(capsys.readouterr().out)
    # A line before the plan (model_index.json fetched first) has no count.
    planned = (line for line in lines if line["event"] == "progress" and "filesCached" in line)
    plan = next(planned)
    assert (plan["filesCached"], plan["bytesCached"]) == (
        len(have),
        unfinished["bytesHave"],
    )
    assert lines[-1]["outcome"] == "done"
    assert not _notes_in(repo)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    (row,) = json.loads(capsys.readouterr().out)["models"]
    assert "unfinished" not in row


def test_a_pull_whose_reader_is_gone_stops_as_a_ctrl_c_does(
    tmp_path: Path, stub_python: str
) -> None:
    """``--json-lines`` read by a program that goes away (an IDE's window
    closed, ``| head -n 2``): the first line that finds no reader stops the
    pull as a Ctrl-C does, the download ended and its partial file removed,
    the note left; no traceback, ended by SIGINT."""
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        WFPY_STUB_DOWNLOAD_S=1.5,
        # The hub's own partial file (the Xet route): a model's over HTTP is
        # wfpy's, which every end keeps.
        WFPY_DOWNLOAD_XET="1",
    )
    script = tmp_path / "pull.py"
    script.write_text(_PULL_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stderr is not None
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            line = json.loads(_line(proc.stdout, "{", 60))
            # A line before the plan (model_index.json fetched first) has no count.
            if line["event"] == "progress" and (line.get("filesDone") or 0) >= 2:
                break
        proc.stdout.close()
        proc.wait(timeout=60)
        err = proc.stderr.read()
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGINT, err[-3000:]
    assert "Traceback" not in err and "Exception ignored" not in err, err[-3000:]
    assert "the reader of its lines is gone" in err, err[-3000:]
    assert _incomplete(tmp_path, "org/vega") == []
    assert _no_whole_weights(tmp_path, "org/vega")
    assert _notes_in(tmp_path / "hf" / "hub" / "models--org--vega")


def test_a_host_named_for_a_model_is_refused_as_the_contract_says(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--host`` goes with a LoRA: with a model it is a command line the
    command refuses, exit status 2, its ``end`` ``failed`` ``refused``."""
    source = _project(
        tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega", "--host", "default", "--json-lines") == 2
    (end,) = _json_lines(capsys.readouterr().out)
    assert (end["event"], end["outcome"], end["code"]) == ("end", "failed", "refused")
    contract = (ROOT / "docs" / "model-downloads.md").read_text()
    assert "exit status 2 for a command line it refuses" in " ".join(contract.split())


def test_a_note_that_cannot_be_written_leaves_the_download_as_it_is(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        WFPY_PULL_NOTE_TOKEN="0123456789abcdef",
    )
    # A folder where the download's note would go: its rename fails.
    repo = tmp_path / "hf" / "hub" / "models--org--vega"
    (repo / "wfpy-pull.0123456789abcdef.json").mkdir(parents=True)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    assert "vega: pulled: 9 files" in capsys.readouterr().out
    assert sorted(p.name for p in repo.iterdir() if p.name.startswith(".")) == []


class _Terminal(io.StringIO):
    """A stream that says it is a terminal."""

    def isatty(self) -> bool:
        return True


class _BinaryTerminal(io.TextIOWrapper):
    """A text stream over bytes, with a buffer, that says it is a terminal."""

    def __init__(self) -> None:
        super().__init__(io.BytesIO(), encoding="utf-8", write_through=True)

    def isatty(self) -> bool:
        return True

    def written(self) -> str:
        return self.buffer.getvalue().decode()  # type: ignore[attr-defined]


@pytest.mark.parametrize("where", ["pipe", "TERM=dumb", "no TERM", "a program's terminal"])
def test_a_status_line_is_written_in_place_on_a_terminal_only(
    monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    """Into a pipe (an IDE's log, ``| cat``), on a terminal that cannot
    rewrite a line (Emacs' shell, ``TERM=dumb``, no ``TERM``), and in a
    program that calls ``run()``, whose own prints wfpy does not see, no
    carriage return and no erase: the caller says its lines as lines."""
    from wfpy import _stdio_runtime

    monkeypatch.setenv("TERM", "xterm-256color")
    stream: io.StringIO = io.StringIO() if where == "pipe" else _Terminal()
    if where == "TERM=dumb":
        monkeypatch.setenv("TERM", "dumb")
    elif where == "no TERM":
        monkeypatch.delenv("TERM")
    kept = stream if where == "a program's terminal" else _stdio_runtime._Kept(stream, 1)
    monkeypatch.setattr(sys, "stdout", kept)
    assert _stdio_runtime.status_line("1 MB of 3 MB", "a download") is False
    _stdio_runtime.say("a line")
    assert stream.getvalue() == "a line\n"
    # A real terminal, of a command of `wfpy`: in place, and taken away.
    monkeypatch.setenv("TERM", "xterm-256color")
    terminal = _Terminal()
    monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(terminal, 1))
    assert _stdio_runtime.status_line("1 MB of 3 MB", "a download") is True
    _stdio_runtime.erase_status_line()
    assert terminal.getvalue() == "\r1 MB of 3 MB\x1b[K\r\x1b[K"


def test_a_status_line_is_cut_to_the_terminals_width(monkeypatch: pytest.MonkeyPatch) -> None:
    """A line longer than the terminal wraps, and a carriage return then
    rewrites its last row only: the line is cut to the width."""
    from wfpy import _stdio_runtime

    monkeypatch.setenv("TERM", "xterm-256color")
    terminal = _Terminal()
    monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(terminal, 1))
    monkeypatch.setattr(
        _stdio_runtime.shutil, "get_terminal_size", lambda fallback: os.terminal_size((20, 24))
    )
    assert _stdio_runtime.status_line("x" * 50, "a download")
    assert terminal.getvalue() == "\r" + "x" * 18 + "…\x1b[K"


@pytest.mark.parametrize("how", ["write", "writelines", "buffer"])
def test_a_kept_stream_takes_the_status_line_away_first(
    monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """Under ``wfpy run`` a task's print beside a download: whatever it
    writes through (``write``, ``writelines``, the binary buffer) takes the
    status line's place, never written into it, and leaves none of it."""
    from wfpy import _stdio_runtime

    monkeypatch.setenv("TERM", "xterm-256color")
    terminal = _BinaryTerminal()
    kept = _stdio_runtime._Kept(terminal, 1)
    monkeypatch.setattr(sys, "stdout", kept)
    assert _stdio_runtime.status_line("1 MB of 3 MB", "a download")
    if how == "write":
        kept.write("a task's line\n")
    elif how == "writelines":
        kept.writelines(["a task's ", "line\n"])
    else:
        kept.buffer.write(b"a task's line\n")
    kept.flush()
    assert terminal.written() == "\r1 MB of 3 MB\x1b[K\r\x1b[Ka task's line\n"


def _screen(written: str) -> list[str]:
    """The lines a terminal shows of *written*: a carriage return starts its
    line again, an erase clears the rest of it."""
    screen, line = [], ""
    for part in re.split(r"(\r\n|\n|\r|\x1b\[K)", written):
        if part in ("\r\n", "\n"):
            screen.append(line)
            line = ""
        elif part == "\r":
            line = ""
        elif part != "\x1b[K":
            line += part
    return [*screen, line]


@pytest.mark.parametrize("through", ["kept", "say"])
def test_a_status_line_written_inside_a_print_waits_for_its_line(
    monkeypatch: pytest.MonkeyPatch, through: str
) -> None:
    """A status line written by another thread (a download's progress)
    while a task prints: between the print's look for an open status line
    and its write, and between its text and its newline. The printed line
    is whole on the screen, and the status line is never written into it
    (the review's pseudo-terminal probe met the first of these)."""
    from wfpy import _stdio_runtime

    monkeypatch.setenv("TERM", "xterm-256color")
    statuses: list[threading.Thread] = []

    class Racing(_Terminal):
        def write(self, text: str) -> int:
            if not text.startswith("\r") and text != "\n" and not statuses:
                # Inside the print's write, after its look: the status
                # written now, by another thread, if it can be.
                status = threading.Thread(
                    target=_stdio_runtime.status_line,
                    args=("  1 MB of 52 MB", "a download"),
                )
                statuses.append(status)
                status.start()
                status.join(0.5)
            return super().write(text)

    terminal = Racing()
    if through == "kept":
        monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(terminal, 1))
        print("FIRING-LINE-000 printed by a task")
    else:
        monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(terminal, 1))
        _stdio_runtime.say("FIRING-LINE-000 said by wfpy")
    statuses[0].join(10)
    assert not statuses[0].is_alive()
    # The next rewrite, once the line is ended, is in place again.
    assert _stdio_runtime.status_line("  2 MB of 52 MB", "a download")
    monkeypatch.undo()
    screen = [line for line in _screen(terminal.getvalue()) if line]
    assert screen[0].startswith("FIRING-LINE-000 "), screen
    assert not [line for line in screen if "FIRING" in line and "MB" in line], screen
    assert screen[-1] == "  2 MB of 52 MB", screen


def test_a_percent_says_100_when_the_download_is_whole() -> None:
    """A percent is cut, never rounded up: 99.96 % of the bytes with a file
    still to fetch is 99.9; 100 only with every byte and every file; never
    more than 100 where the hub's count runs past its sizes."""
    state = {
        "filesTotal": 9,
        "filesCached": 0,
        "filesDone": 8,
        "bytesTotal": 10_000,
        "sizesUnknown": 0,
        "bytesCached": 0,
        "written": 9_996,
        "received": 0,
        "largestLeft": {"name": "unet", "bytes": 4},
    }
    assert host_program._progress_fields(state, None)["percent"] == 99.9
    whole = {**state, "filesDone": 9, "written": 10_000, "largestLeft": None}
    assert host_program._progress_fields(whole, None)["percent"] == 100.0
    # Every byte and a file not yet linked: not whole.
    assert host_program._progress_fields({**whole, "filesDone": 8}, None)["percent"] == 99.9
    past = {**whole, "written": 12_000}
    assert host_program._progress_fields(past, None)["percent"] == 100.0
    assert host_program._progress_fields({**past, "filesDone": 8}, None)["percent"] == 99.9


def _planned_calls() -> tuple[list[dict[str, Any]], Any]:
    calls: list[dict[str, Any]] = []

    def snapshot_download(
        repo_id: str,
        *,
        local_files_only: bool = False,
        dry_run: bool = False,
        tqdm_class: Any = None,
    ) -> Any:
        calls.append({"local_files_only": local_files_only, "dry_run": dry_run, "bars": tqdm_class})
        return [] if dry_run else "folder"

    return calls, snapshot_download


def test_a_look_into_the_cache_is_asked_no_plan() -> None:
    """``local_files_only`` (diffusers' look into the cache, before and
    after a download) makes no dry run: a look asks the hub nothing."""
    tally = driver._Tally({"model": "org/vega"}, lambda **far: None)
    calls, snapshot_download = _planned_calls()
    planned = tally.planned(snapshot_download)
    assert planned("org/vega", local_files_only=True) == "folder"
    assert calls == [{"local_files_only": True, "dry_run": False, "bars": None}]
    calls.clear()
    assert planned("org/vega") == "folder"
    assert [(c["dry_run"], c["bars"] is tally.bar) for c in calls] == [(True, False), (False, True)]


class _Told:
    """What a download told ``job.progress``, as the host reads it."""

    def __init__(self) -> None:
        self.states: list[dict[str, Any]] = []
        send = lambda line: self.states.append(line["progress"])  # noqa: E731
        fetching = host_program._Fetching(send, io.BytesIO(), [])
        job = types.SimpleNamespace(_of_a_fetch=lambda member: fetching)
        self._tell = functools.partial(host_program._EngineJob.progress, job)
        self._say = fetching._say
        self.tally: Any = None

    def __call__(self, **far: Any) -> None:
        self._tell(**far)

    def state(self) -> dict[str, Any]:
        """As it is now, and not as its last sample was."""
        self._tell(**((self.tally and self.tally.state()) or {}))
        self._say()
        return self.states[-1]

    @property
    def restarted(self) -> list[dict[str, str]]:
        restarted: list[dict[str, str]] = self.state()["restarted"]
        return restarted


def _planned_tally(tmp_path: Path, request: dict[str, Any]) -> Any:
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), str(request["model"])))
    (folder / "snapshots" / "c").mkdir(parents=True)
    tally = driver._Tally(request, _Told())
    tally.tell.tally = tally
    tally.cache = str(cache)
    info = types.SimpleNamespace(
        filename="a.safetensors",
        file_size=5,
        is_cached=False,
        local_path=str(folder / "snapshots" / "c" / "a.safetensors"),
    )
    tally.plan([info])
    return tally, folder


def test_a_lora_downloads_note_names_what_a_loras_pull_names(tmp_path: Path) -> None:
    """A LoRA's download notes itself as a model's, with what a LoRA's pull
    names (its file): read for that LoRA's pull, never for a model's of the
    same repository, nor for another file of it."""
    _, folder = _planned_tally(tmp_path, {"model": "org/vega"})
    assert _notes_in(folder)
    lora = {"model": "org/style", "kind": "lora", "weightName": "a.safetensors"}
    _, folder = _planned_tally(tmp_path, lora)
    assert _the_note(folder)["kind"] == "lora"
    assert _the_note(folder)["weightName"] == "a.safetensors"
    cache = str(tmp_path / "hub")
    assert driver._pull_notes(cache, lora)
    assert not driver._pull_notes(cache, {"model": "org/style"})
    assert not driver._pull_notes(cache, {**lora, "weightName": "b.safetensors"})
    assert driver._pull_notes(cache, lora, True)
    assert not driver._pull_notes(cache, {"model": "org/style", "kind": "lora"}, True)


def _write_note(folder: Path, **fields: Any) -> None:
    note = {
        "v": 1,
        "model": "org/vega",
        "revision": None,
        "variant": "fp16",
        "startedAt": "2026-12-27T10:00:00Z",
        "files": [{"name": "a", "bytes": 5, "path": "snapshots/c/a"}],
        **fields,
    }
    (folder / driver.PULL_NOTE).write_text(json.dumps(note))


def test_a_note_is_of_the_revision_and_variant_it_names(tmp_path: Path) -> None:
    """A note says a download of one revision and variant: another's whole
    copy neither lists it as its own nor removes it."""
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), "org/vega"))
    (folder / "snapshots" / "c").mkdir(parents=True)
    _write_note(folder)
    fp16 = {"model": "org/vega", "variant": "fp16"}
    assert driver._unfinished(str(cache), fp16) is not None
    for other in ({"model": "org/vega"}, {**fp16, "revision": "a" * 40}):
        assert driver._unfinished(str(cache), other) is None
        driver._drop_pull_note(str(cache), other)
        assert _notes_in(folder), other
    driver._drop_pull_note(str(cache), fp16)
    assert not _notes_in(folder)


@pytest.mark.parametrize(
    "files",
    [
        [{"name": "a", "bytes": "abc", "path": "snapshots/c/a"}],
        [{"name": "a", "bytes": [1], "path": "snapshots/c/a"}],
        [{"name": "a", "bytes": True, "path": "snapshots/c/a"}],
        [{"name": "a", "bytes": 5, "path": 7}],
        ["a"],
        "abc",
    ],
    ids=["bytes-text", "bytes-list", "bytes-bool", "path-number", "file-text", "files-text"],
)
def test_a_note_that_does_not_read_as_one_is_no_note(tmp_path: Path, files: Any) -> None:
    """A note another program wrote, or a hand edit, says nothing: the
    model is said from the cache alone, never ``unchecked``."""
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), "org/vega"))
    (folder / "snapshots" / "c").mkdir(parents=True)
    (folder / "snapshots" / "c" / "a").write_bytes(b"12345")
    _write_note(folder, files=files)
    assert driver._unfinished(str(cache), {"model": "org/vega", "variant": "fp16"}) is None


@pytest.mark.parametrize("path", ["/etc/hostname", "../../outside", "snapshots/../../x"])
def test_a_note_names_files_inside_its_models_folder_only(tmp_path: Path, path: str) -> None:
    """A path of the note that leaves the model's folder (absolute, or by
    ``..``) is never looked at: the note is no note."""
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), "org/vega"))
    (folder / "snapshots" / "c").mkdir(parents=True)
    (tmp_path / "outside").write_bytes(b"12345")
    (cache / "x").write_bytes(b"12345")
    _write_note(folder, files=[{"name": "a", "bytes": 5, "path": path}])
    assert driver._unfinished(str(cache), {"model": "org/vega", "variant": "fp16"}) is None


def _continuing(tmp_path: Path, served: bytes, fail_at: int | None = None) -> Any:
    """`_continued` with a stand-in for the hub's ``http_get``, which
    appends what ``served`` holds from ``resume_size`` (to ``fail_at``,
    where it raises, as a dropped connection does), and its own move."""
    calls: list[int] = []

    def http_get(url: str, out: Any, *, resume_size: int = 0, **kwargs: Any) -> None:
        calls.append(resume_size)
        end = len(served) if fail_at is None or len(calls) > 1 else fail_at
        out.write(served[resume_size:end])
        if end < len(served):
            raise OSError("the connection dropped")

    def move(src: Path, dst: Path) -> None:
        os.replace(src, dst)

    tally, folder = _planned_tally(tmp_path, {"model": "org/vega"})
    hub_file = types.SimpleNamespace(is_xet_available=lambda: False)
    download = driver._continued(hub_file, None, http_get, move, tally)
    return download, calls, tally, folder


def _notes_in(folder: Path) -> list[Path]:
    """The notes of wfpy's downloads in a model's folder of the cache (each
    download writes one of its own)."""
    return sorted(p for p in folder.glob("wfpy-pull*.json") if driver._is_note_name(p.name))


def _the_note(folder: Path) -> dict[str, Any]:
    (note,) = _notes_in(folder)
    return dict(json.loads(note.read_text()))


def _blob_of(folder: Path, data: bytes) -> tuple[Path, str]:
    tag = hashlib.sha256(data).hexdigest()
    (folder / "blobs").mkdir(exist_ok=True)
    return folder / "blobs" / tag, tag


def test_a_stopped_file_goes_on_from_the_bytes_kept(tmp_path: Path) -> None:
    """A file whose download dropped keeps its bytes in wfpy's partial file
    (never the hub's ``*.incomplete``), listed in the note with what
    ``models list`` says kept; the next download asks the server only for
    the rest, checks the whole against the hub's SHA-256, and makes it the
    blob, the partial and its entry gone."""
    data = os.urandom(300_000)
    download, calls, tally, folder = _continuing(tmp_path, data, fail_at=180_000)
    blob, tag = _blob_of(folder, data)
    args = dict(
        incomplete_path=Path(str(blob) + ".incomplete"), destination_path=blob,
        url_to_download="u", headers={}, expected_size=len(data), filename="a.safetensors",
        force_download=False, etag=tag, xet_file_data=None,
    )  # fmt: skip
    with pytest.raises(OSError, match="dropped"):
        download(**args)
    partial = Path(str(blob) + driver.PARTIAL_SUFFIX)
    assert partial.stat().st_size == 180_000 and not blob.exists()
    note = _the_note(folder)
    assert note["partials"] == [
        {"name": "a.safetensors", "path": f"blobs/{tag}.wfpy-partial", "bytes": len(data)}
    ]
    unfinished = driver._unfinished(str(tmp_path / "hub"), {"model": "org/vega"})
    assert (unfinished["partialsKept"], unfinished["bytesKept"]) == (1, 180_000)
    # The next download: the rest only.
    download(**args)
    assert calls == [0, 180_000]
    assert blob.read_bytes() == data and not partial.exists()
    note = _the_note(folder)
    assert note["partials"] == []


@pytest.mark.parametrize("hub", ["bars", "without-bars"])
def test_a_long_hash_check_of_a_continued_file_is_progress_whatever_the_hub(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    hub: str,
) -> None:
    """A large file continued from a part kept is read whole for its hash
    before it becomes a blob, and nothing arrives meanwhile: on a slow disk
    (``WFPY_HASH_BYTES_PER_S``) the check takes more than
    ``download_stall_s``,
    and the pull ends whole, with a hub that gives a plan and with one from
    before ``dry_run`` and ``tqdm_class`` (``without-bars``), whose events
    have no plan's fields and say the check all the same."""
    _publish(tmp_path, "org/vega")
    unet = tmp_path / "hub" / "org--vega" / "files" / "unet"
    weights = unet / "diffusion_pytorch_model.fp16.safetensors"
    with weights.open("ab") as fp:
        fp.write(os.urandom(6 * MIB))
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    _project(tmp_path, stub_python, tables)
    monkeypatch.chdir(tmp_path / "project")
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    capsys.readouterr()
    # A download that stopped in that file: its blob and link gone, half of
    # it in wfpy's partial file.
    data = weights.read_bytes()
    link = _snapshot(tmp_path, "org/vega") / "unet" / weights.name
    blob = link.resolve()
    assert blob.name == hashlib.sha256(data).hexdigest()
    link.unlink()
    blob.unlink()
    Path(str(blob) + driver.PARTIAL_SUFFIX).write_bytes(data[: len(data) // 2])
    _project(
        tmp_path,
        stub_python,
        tables,
        host="download_stall_s = 4",
        WFPY_HASH_BYTES_PER_S=MIB,
        **({"WFPY_STUB_HUB_WITHOUT_BARS": "1"} if hub == "without-bars" else {}),
    )
    started = time.monotonic()
    with _within(60, "a long hash check is progress, never a stall"):
        status = _cli(monkeypatch, "models", "pull", "vega", "--json-lines")
    took = time.monotonic() - started
    lines = _json_lines(capsys.readouterr().out)
    assert status == 0 and lines[-1]["outcome"] == "done", lines[-3:]
    assert took > 4, took
    assert blob.read_bytes() == data
    checked = [line for line in lines if line["event"] == "progress" and line.get("checking")]
    assert checked, lines
    assert checked[-1]["checking"]["name"] == f"unet/{weights.name}"
    assert checked[-1]["checking"]["bytes"] == len(data)
    if hub == "without-bars":
        assert all("filesTotal" not in line for line in lines if line["event"] == "progress")


def test_a_pull_that_goes_on_says_what_it_fetched_now(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Its last line is this download's: what an earlier one had kept of a
    file in flight is not in it, and the time and the speed beside it are
    this one's."""
    _publish(tmp_path, "org/vega")
    unet = tmp_path / "hub" / "org--vega" / "files" / "unet"
    weights = unet / "diffusion_pytorch_model.fp16.safetensors"
    with weights.open("ab") as fp:
        fp.write(os.urandom(8 * MIB))
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    _project(tmp_path, stub_python, tables)
    monkeypatch.chdir(tmp_path / "project")
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    data = weights.read_bytes()
    link = _snapshot(tmp_path, "org/vega") / "unet" / weights.name
    blob = link.resolve()
    link.unlink()
    blob.unlink()
    left = 2 * MIB
    Path(str(blob) + driver.PARTIAL_SUFFIX).write_bytes(data[:-left])
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    said = capsys.readouterr().out
    end = r"^  2 MB in \d+ s, [\d,.]+ [KM]B/s on average; 8 MB in the cache in all$"
    assert re.search(end, said, re.M), said
    assert blob.read_bytes() == data


def test_a_continued_file_held_to_its_hash_says_how_far_the_check_is(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file continued from a download that did not finish is read whole
    for its hash before it becomes a blob, and no byte arrives meanwhile:
    the tally says the file and the bytes read (``checking``, and
    ``bytesChecked`` for all files), which the events carry, the stall
    bound reads as progress and the person's line says."""
    data = os.urandom(300_000)
    download, _calls, tally, folder = _continuing(tmp_path, data, fail_at=180_000)
    blob, tag = _blob_of(folder, data)
    args = dict(
        incomplete_path=Path(str(blob) + ".incomplete"), destination_path=blob,
        url_to_download="u", headers={}, expected_size=len(data), filename="a.safetensors",
        force_download=False, etag=tag, xet_file_data=None,
    )  # fmt: skip
    with pytest.raises(OSError, match="dropped"):
        download(**args)
    seen: list[dict[str, Any]] = []
    matches = driver._matches

    def watched(path: str, size: Any, etag: Any, read: Any = None) -> bool:
        def counted(n: int) -> None:
            read(n)
            seen.append(tally.tell.state())

        return matches(path, size, etag, counted)

    monkeypatch.setattr(driver, "_matches", watched)
    monkeypatch.setattr(driver, "HASH_BLOCK", 200_000)
    download(**args)
    assert blob.read_bytes() == data
    checking = {"name": "a.safetensors", "bytes": len(data), "bytesChecked": 200_000}
    assert seen and seen[0]["checking"] == checking and seen[0]["checked"] == 200_000
    # Over once it is read: no file being checked, the bytes checked kept.
    after = tally.tell.state()
    assert (after["checking"], after["checked"]) == (None, len(data))
    fields = host_program._progress_fields(seen[0], None)
    assert (fields["bytesChecked"], fields["checking"]) == (200_000, checking)
    assert host_program._progress_fields(after, None)["checking"] is None
    # Another file of its size still to come: no time left is made of a speed
    # that falls because this one is being read.
    more = {"written": 120_000, "bytesTotal": 600_000}
    left = [
        host_program._progress_fields({**state, **more}, 1000.0)["secondsLeft"]
        for state in (seen[0], after)
    ]
    assert left == [None, 300]
    said = gen.download_progress_said(fields)
    read, size = gen._size(200_000), gen._size(len(data))
    assert said.endswith(f"; checking a.safetensors against its hash: {read} of {size}"), said


def test_a_kept_part_that_is_not_the_file_is_fetched_again_once(tmp_path: Path) -> None:
    """A partial file that went on and is not the file the hub names (a
    byte changed on disk) is fetched again from its start, once, and said;
    one that still does not match fails the download, never a blob."""
    data = os.urandom(200_000)
    download, calls, tally, folder = _continuing(tmp_path, data)
    blob, tag = _blob_of(folder, data)
    partial = Path(str(blob) + driver.PARTIAL_SUFFIX)
    partial.write_bytes(data[:99_999] + bytes([data[99_999] ^ 1]))
    args = dict(
        incomplete_path=Path(str(blob) + ".incomplete"), destination_path=blob,
        url_to_download="u", headers={}, expected_size=len(data), filename="a.safetensors",
        force_download=False, etag=tag, xet_file_data=None,
    )  # fmt: skip
    download(**args)
    assert calls == [100_000, 0] and blob.read_bytes() == data
    assert [r["name"] for r in tally.tell.restarted] == ["a.safetensors"]
    # A server whose file is not the one its etag names: no blob.
    other, _ = _blob_of(folder, b"x")
    bad = {**args, "destination_path": other, "etag": hashlib.sha256(b"y").hexdigest()}
    Path(str(other) + driver.PARTIAL_SUFFIX).write_bytes(data[:10])
    with pytest.raises(OSError, match="still not the file the hub names"):
        download(**bad)
    assert not other.exists()


def test_a_file_is_held_to_the_hubs_size_and_hash(tmp_path: Path) -> None:
    path = tmp_path / "f"
    path.write_bytes(b"hello\n")
    git = hashlib.sha1(b"blob 6\0hello\n").hexdigest()  # noqa: S324
    assert driver._matches(str(path), 6, hashlib.sha256(b"hello\n").hexdigest())
    assert driver._matches(str(path), 6, f'"{git}"')
    assert not driver._matches(str(path), 6, hashlib.sha256(b"x").hexdigest())
    assert not driver._matches(str(path), 7, None)
    assert driver._matches(str(path), 6, "W/not-a-hash")


def test_a_note_lists_only_wfpys_own_partial_files(tmp_path: Path) -> None:
    """A note's partial file is one of wfpy's, inside the model's folder;
    a note naming another (the hub's ``*.incomplete``) is no note, and a
    whole model's note takes its partial files with it."""
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), "org/vega"))
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / "e.wfpy-partial").write_bytes(b"12345")
    request = {"model": "org/vega", "variant": "fp16"}
    for path, read in (("blobs/e.incomplete", False), ("blobs/e.wfpy-partial", True)):
        _write_note(folder, partials=[{"name": "a", "bytes": 9, "path": path}])
        assert (driver._unfinished(str(cache), request) is not None) == read, path
    driver._drop_pull_note(str(cache), request)
    assert not (folder / "blobs" / "e.wfpy-partial").exists()
    assert not _notes_in(folder)


def test_the_fields_of_a_download_are_in_its_contract() -> None:
    """Every field a ``downloading`` event says of how far it is is in the
    table of docs/model-downloads.md, which an IDE reads."""
    contract = (ROOT / "docs" / "model-downloads.md").read_text()
    state = {"filesTotal": 1, "bytesTotal": 1, "written": 0}
    for field in host_program._progress_fields(state, None):
        assert f"| `{field}` |" in contract, field
    for field in host_program._downloaded_fields(state, 1.0):
        assert f"`{field}`" in contract, field


# ── A download that ends before its end ─────────────────────────────────


def _children(pid: int) -> list[int]:
    """The children of ``pid``, from /proc on Linux, from ``ps`` elsewhere:
    a wfpy's host, a host's downloads. A host's model processes (``--worker``
    on their command line) are left out: they are not what these tests
    follow."""
    found: list[int] = []
    if not _LINUX_PROC:
        listed = subprocess.run(
            ["ps", "-A", "-ww", "-o", "pid=,ppid=,args="],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return [
            int(child)
            for child, parent, *args in (
                line.split() for line in listed.splitlines() if line.strip()
            )
            if int(parent) == pid and "--worker" not in args
        ]
    for task_dir in Path(f"/proc/{pid}/task").glob("*"):
        try:
            found += [int(p) for p in (task_dir / "children").read_text().split()]
        except OSError:
            pass
    return [child for child in found if not _is_a_model_process(child)]


def _is_a_model_process(pid: int) -> bool:
    try:
        return b"--worker" in Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    except OSError:
        return False


def _children_within(pid: int, seconds: float) -> list[int]:
    """The children of ``pid`` once it has one, or none after ``seconds``."""
    deadline = time.monotonic() + seconds
    while not (found := _children(pid)) and time.monotonic() < deadline:
        time.sleep(0.01)
    return found


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    if not _LINUX_PROC:
        state = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=30
        ).stdout.strip()
        return bool(state) and not state.startswith("Z")
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
    except OSError:
        return False
    return state != "Z"


#: The longest a process of a host that was killed lives on: a download is
#: ended from outside.
_HOST_GONE_S = host_program.PARENT_POLL_S + host_program.END_FROM_OUTSIDE_S


def _gone_within(pids: list[int], seconds: float) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not any(_alive(pid) for pid in pids):
            return True
        time.sleep(0.05)
    return not any(_alive(pid) for pid in pids)


def _incomplete(tmp_path: Path, model: str) -> list[str]:
    """The partial files of a download that did not end."""
    repo = tmp_path / "hf" / "hub" / f"models--{model.replace('/', '--')}"
    return sorted(p.name for p in (repo / "blobs").glob("*.incomplete"))


@contextlib.contextmanager
def _within(seconds: float, what: str, *gates: Path) -> Iterator[None]:
    """A row's own bound on wall time: past ``seconds`` the stand-ins'
    ``gates`` are opened and this process is sent a SIGINT (the run's stop,
    the pull's Ctrl-C), so that a regression that would wait for ever fails
    within seconds, saying ``what`` should have held, never by a job's
    timeout."""
    guard = threading.Lock()
    state = {"done": False, "fired": False}

    def fire() -> None:
        with guard:
            if state["done"]:
                return
            state["fired"] = True
        for gate in gates:
            for reached in gate.glob("*.reached"):
                reached.with_suffix(".open").touch()
        os.kill(os.getpid(), signal.SIGINT)

    timer = threading.Timer(seconds, fire)
    timer.daemon = True
    started = time.monotonic()
    timer.start()
    try:
        yield
    except BaseException:
        if state["fired"]:
            pytest.fail(f"not over within {seconds} s: {what}", pytrace=False)
        raise
    finally:
        with guard:
            state["done"] = True
        timer.cancel()
    if state["fired"]:
        pytest.fail(
            f"not over within {seconds} s ({time.monotonic() - started:.1f} s): {what}",
            pytrace=False,
        )


def _download_by(
    by: str,
    tmp_path: Path,
    source: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    flow: Any = None,
) -> tuple[Any, str]:
    """A run's download before its load (``run``, with leave to download), or
    ``wfpy models pull vega`` (``pull``): what it gave, and the text of its
    error, or none."""
    if by == "run":
        try:
            return _run(flow or _flow(_illustrator("vega")), tmp_path, source), ""
        except (ModelHostTimeout, ModelHostError) as exc:
            return None, str(exc)
    monkeypatch.chdir(Path(source).parent)
    code = _cli(monkeypatch, "models", "pull", "vega")
    said = capsys.readouterr()
    return code, (said.err if code else "")


@_READS_OPEN_FILES
@pytest.mark.parametrize("by", ["run", "pull"])
def test_a_download_that_stalls_is_stopped_and_the_next_goes_on_from_it(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    by: str,
) -> None:
    """A download is bounded by its progress, never by its length: one that
    receives nothing for ``download_stall_s`` (the stand-in hub held after
    the first piece of its first file) is stopped, its message names the
    limit and the file that set it and says to pull again; the hub's partial
    files are removed, wfpy's kept, and the next download goes on from it."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    gate = tmp_path / "gate"
    gate.mkdir()
    source = _project(
        tmp_path,
        stub_python,
        tables,
        host="download_stall_s = 2",
        download=True,
        WFPY_STUB_GATE=str(gate),
        WFPY_STUB_GATED="download-piece",
    )
    started = time.monotonic()
    with _within(30, "a download that receives nothing is stopped at download_stall_s", gate):
        _gave, message = _download_by(by, tmp_path, source, monkeypatch, capsys)
    took = time.monotonic() - started
    assert (gate / "download-piece.reached").exists()
    connectors_file = Path(source).parent / ".wfpy" / "connectors.toml"
    assert (
        f"the download received nothing for download_stall_s = 2 s of host 'default', set in "
        f"{connectors_file}; it was stopped."
    ) in message, message
    assert "pull the model again (wfpy models pull)" in message
    assert "load_timeout_s" not in message and "and the host with it" not in message
    assert took < 2 + 20
    assert _incomplete(tmp_path, "org/vega") == []
    kept = _wfpy_partials(tmp_path, "org/vega")
    assert kept and all(kept.values()), kept
    assert _no_whole_weights(tmp_path, "org/vega")
    # The next one, its hub let go, goes on from the byte kept.
    (gate / "download-piece.open").touch()
    with _within(60, "the next download goes on and ends"):
        gave, message = _download_by(by, tmp_path, source, monkeypatch, capsys)
    assert not message, message
    assert not _no_whole_weights(tmp_path, "org/vega")
    if by == "run":
        assert Path(gave["Image"][0]).is_file()
    assert any(e["resume_size"] > 0 for e in _events(tmp_path, "hub.http_get"))


@pytest.mark.parametrize("by", ["run", "pull"])
def test_a_download_longer_than_load_timeout_s_that_keeps_receiving_ends_whole(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    by: str,
) -> None:
    """``load_timeout_s`` counts a load alone: a download that takes
    longer and keeps receiving ends whole (the 33 GB model stopped
    at 900 s, its continuation the only way through)."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    # 1.2 s for each file fetched: the download takes 6 s at least.
    source = _project(
        tmp_path,
        stub_python,
        tables,
        host="load_timeout_s = 4",
        download=True,
        WFPY_STUB_DOWNLOAD_S=1.2,
    )
    started = time.monotonic()
    with _within(60, "a download that receives ends whole, its load after it"):
        gave, message = _download_by(by, tmp_path, source, monkeypatch, capsys)
    assert time.monotonic() - started > 4
    assert not message, message
    assert not _no_whole_weights(tmp_path, "org/vega")
    if by == "run":
        assert Path(gave["Image"][0]).is_file()
    else:
        assert gave == 0


@pytest.mark.parametrize("by", ["run", "pull"])
@pytest.mark.parametrize("hub", ["bars", "without-bars"])
def test_a_download_longer_than_download_stall_s_that_keeps_receiving_ends_whole(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    by: str,
    hub: str,
) -> None:
    """Progress pushes the stall bound back: a download longer than
    ``download_stall_s`` that keeps receiving ends whole. A hub that says
    what it received (``bars``), and one from before ``tqdm_class`` that says
    nothing, whose download moves only by the bytes the host finds on disk
    (``without-bars``)."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    # 1.2 s for each file fetched: the download takes 6 s at least, and a
    # machine at work on others has 2.8 s to spare at each.
    source = _project(
        tmp_path,
        stub_python,
        tables,
        host="download_stall_s = 4",
        download=True,
        WFPY_STUB_DOWNLOAD_S=1.2,
        **({"WFPY_STUB_HUB_WITHOUT_BARS": "1"} if hub == "without-bars" else {}),
    )
    started = time.monotonic()
    with _within(60, "a download that receives is never stopped for its length"):
        gave, message = _download_by(by, tmp_path, source, monkeypatch, capsys)
    assert time.monotonic() - started > 4
    assert not message, message
    assert not _no_whole_weights(tmp_path, "org/vega")
    if by == "run":
        assert Path(gave["Image"][0]).is_file()
    else:
        assert gave == 0
    if hub == "without-bars":
        # The hub was asked no plan and given no bars: the events said the
        # bytes on disk alone.
        assert _events(tmp_path, "hub.dry_run") == []
        assert any(not e["local_files_only"] for e in _events(tmp_path, "hub.snapshot"))


def test_a_single_file_longer_than_download_stall_s_ends_whole(
    tmp_path: Path, stub_python: str
) -> None:
    """A file that takes longer than ``download_stall_s`` (a LoRA's one
    file, its files done 0 until its end) moves by its bytes: it ends whole."""
    _publish_lora(tmp_path, "org/style")
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n',
        host="download_stall_s = 4",
        WFPY_STUB_DOWNLOAD_S=6,
    )
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[loras.style]\ndownload = true\n")
    started = time.monotonic()
    with _within(60, "a file that receives is never stopped for its length"):
        out = _run(
            _flow(_illustrator(options={"steps": 2, "loras": {"style": 1}})), tmp_path, source
        )
    assert time.monotonic() - started > 6
    assert Path(out["Image"][0]).is_file()


def test_download_stall_s_is_at_least_twice_the_period_of_the_events() -> None:
    from wfpy import connectors

    assert connectors.DOWNLOAD_STALL_MIN_S >= 2 * host_program.DOWNLOAD_REPORT_S


_FIGURES = ("bytes", "bytesReceived", "bytesDone", "filesDone", "bytesChecked")


@pytest.mark.parametrize(
    ("before", "after", "moved"),
    [
        # Nothing rose: a stall, whatever fell.
        ((100, 50, 100, 1, 0), (100, 50, 100, 1, 0), False),
        ((100, 50, 100, 1, 0), (40, 50, 40, 1, 0), False),
        # The bytes received rose, the disk's did not (Xet writes a file
        # once its pieces are there).
        ((100, 50, 100, 1, 0), (100, 60, 100, 1, 0), True),
        # A file fetched again from its start: the disk's bytes fell, then
        # climb below their high; each rise is progress.
        ((40, None, 40, 1, 0), (70, None, 70, 1, 0), True),
        # A hub that says nothing but the bytes on disk.
        ((100, None, None, None, None), (100, None, None, None, None), False),
        ((100, None, None, None, None), (120, None, None, None, None), True),
        # A file done; bytes held to their hash, no byte arriving.
        ((100, 50, 100, 1, 0), (100, 50, 100, 2, 0), True),
        ((100, 50, 100, 1, 0), (100, 50, 100, 1, 8 * MIB), True),
        # A figure that appears.
        ((0, None, None, None, None), (0, 10, None, None, None), True),
    ],
)
def test_a_download_moves_when_a_figure_rises(
    before: tuple[Any, ...], after: tuple[Any, ...], moved: bool
) -> None:
    """Two ``downloading`` events, read as the client reads them (the
    figures `_PROGRESS` names): bytes on disk, received, done, files done,
    bytes held to their hash; a rise of one is progress, a fall is not, and
    a rise below an earlier high is (a healthy refetch)."""
    pending = _client_module._Pending(None)

    def event(figures: tuple[Any, ...]) -> tuple[Any, ...]:
        message = {"event": "downloading", **dict(zip(_FIGURES, figures))}
        return tuple(message.get(key) for key in _client_module._PROGRESS)

    pending.mark(event="downloading", progress=event(before))
    began = pending.moved_at
    time.sleep(0.01)
    pending.mark(event="downloading", progress=event(after))
    assert (pending.moved_at > began) is moved


_STILL = """
from wfpy import File, Port, agent, connect, workflow


@agent(prompt="a lighthouse", transport="local", model="vega", timeout_ms=600_000)
class Still:
    class Ports:
        Image = Port[File](direction="out", ext=".png")


@workflow(outputs={"Image": File})
def flow():
    s = Still()
    connect(s.Image, "Image")
"""


def _wfpy_run(tmp_path: Path, source: str, run_id: str) -> subprocess.CompletedProcess[str]:
    """``wfpy run <source> --allow-model-download`` in a process of its own,
    which a download bounded by its progress ends within 90 s here."""
    Path(source).write_text(_STILL)
    try:
        return _wfpy_run_once(tmp_path, source, run_id)
    except subprocess.TimeoutExpired as exc:
        pytest.fail(
            f"wfpy run not over within {exc.timeout} s: a download is bounded by its "
            f"progress (download_stall_s), its load by load_timeout_s; stderr: "
            f"{(exc.stderr or b'')[-2000:]!r}",
            pytrace=False,
        )


def _wfpy_run_once(tmp_path: Path, source: str, run_id: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-c",
            "import signal; signal.signal(signal.SIGINT, signal.default_int_handler)\n"
            "from wfpy.cli import main; main()",
            "run",
            source,
            "--out-dir",
            str(tmp_path / "out"),
            "--run-id",
            run_id,
            "--allow-model-download",
        ],
        cwd=str(Path(source).parent),
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=90,
    )


@_READS_OPEN_FILES
@pytest.mark.parametrize("how", ["receives", "stalls"])
def test_wfpy_run_allowed_to_download_is_bounded_by_the_downloads_progress(
    tmp_path: Path, stub_python: str, how: str
) -> None:
    """``wfpy run --allow-model-download`` as a process: a download longer
    than ``load_timeout_s`` that keeps receiving ends whole and the run gives
    its picture; one that stalls ends the run with the message as ``Error:``,
    wfpy's partial kept, and the next run goes on from it."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    gate = tmp_path / "gate"
    gate.mkdir()
    if how == "receives":
        source = _project(
            tmp_path, stub_python, tables, host="load_timeout_s = 4", WFPY_STUB_DOWNLOAD_S=1.2
        )
    else:
        source = _project(
            tmp_path,
            stub_python,
            tables,
            host="download_stall_s = 2",
            WFPY_STUB_GATE=str(gate),
            WFPY_STUB_GATED="download-piece",
        )
    started = time.monotonic()
    done = _wfpy_run(tmp_path, source, "first")
    took = time.monotonic() - started
    assert "Traceback" not in done.stderr, done.stderr[-3000:]
    if how == "receives":
        assert done.returncode == 0, done.stderr[-3000:]
        assert took > 4
        assert list((tmp_path / "out" / "first").rglob("*.png"))
        assert not _no_whole_weights(tmp_path, "org/vega")
        return
    assert done.returncode == 1, done.stderr[-3000:]
    connectors_file = Path(source).parent / ".wfpy" / "connectors.toml"
    (said,) = [line for line in done.stderr.splitlines() if line.startswith("Error: ")]
    assert (
        f"the download received nothing for download_stall_s = 2 s of host 'default', set in "
        f"{connectors_file}; it was stopped." in said
    ), said
    assert "pull the model again (wfpy models pull)" in said
    assert took < 2 + 30
    kept = _wfpy_partials(tmp_path, "org/vega")
    assert kept and all(kept.values()), kept
    assert _incomplete(tmp_path, "org/vega") == []
    # The next run, its hub let go, goes on from the byte kept.
    (gate / "download-piece.open").touch()
    again = _wfpy_run(tmp_path, source, "second")
    assert again.returncode == 0, again.stderr[-3000:]
    assert list((tmp_path / "out" / "second").rglob("*.png"))
    assert any(e["resume_size"] > 0 for e in _events(tmp_path, "hub.http_get"))


def test_a_download_then_a_slow_load_is_bounded_from_the_downloads_end(
    tmp_path: Path, stub_python: str
) -> None:
    """A load that downloads first: the download under its stall bound, the
    load under ``load_timeout_s``, the download's time not counted in it."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(
        tmp_path,
        stub_python,
        tables,
        host="load_timeout_s = 3",
        download=True,
        WFPY_STUB_DOWNLOAD_S=1.2,
        WFPY_STUB_LOAD_S=120,
    )
    started = time.monotonic()
    with (
        _within(60, "a load after a download is bounded by load_timeout_s"),
        pytest.raises(ModelHostTimeout) as err,
    ):
        _run(_flow(_illustrator("vega")), tmp_path, source)
    took = time.monotonic() - started
    assert "loading took longer than load_timeout_s = 3 s" in str(err.value), err.value
    assert "the model's process was stopped, and the host kept" in str(err.value)
    # The download ended whole (6 s, past the load's limit), then the load
    # had its limit.
    assert not _no_whole_weights(tmp_path, "org/vega")
    assert 6 + 1 < took < 6 + 3 + 20


def test_a_lora_download_longer_than_load_timeout_s_that_keeps_receiving_ends_whole(
    tmp_path: Path, stub_python: str
) -> None:
    """A run's LoRA fetch is a download of its load: bounded by its progress,
    not by ``load_timeout_s``."""
    _publish_lora(tmp_path, "org/style")
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n',
        host="load_timeout_s = 1",
        WFPY_STUB_DOWNLOAD_S=3,
    )
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[loras.style]\ndownload = true\n")
    started = time.monotonic()
    with _within(60, "a LoRA's download is bounded by its progress, not load_timeout_s"):
        out = _run(
            _flow(_illustrator(options={"steps": 2, "loras": {"style": 1}})), tmp_path, source
        )
    assert time.monotonic() - started > 3
    assert Path(out["Image"][0]).is_file()
    assert len(_events(tmp_path, "pipe.load_lora")) == 1


def test_a_cache_without_a_file_listing_is_checked_by_its_weights(
    tmp_path: Path, stub_python: str
) -> None:
    """A snapshot copied by hand, or left by an older hub, has no listing of
    its commit's files: a part without weights is still not a whole model."""
    _pipeline(_snapshot(tmp_path, "org/vega"))
    for weights in _snapshot(tmp_path, "org/vega").joinpath("unet").glob("*.safetensors"):
        weights.unlink()
    refs = _snapshot(tmp_path, "org/vega").parents[1] / "refs"
    refs.mkdir()
    (refs / "main").write_text(COMMIT)
    source = _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\n')
    from wfpy._models_needed import ModelsMissing

    with pytest.raises(ModelsMissing):
        _run(_flow(_illustrator("vega")), tmp_path, source)
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator("vega")), tmp_path, source, allow_missing_models=True)
    assert err.value.code == "not-cached"
    assert "the copy in the cache lacks the weights of unet" in str(err.value)


@pytest.mark.parametrize(
    ("env", "code", "said"),
    [
        (
            {"WFPY_STUB_NETWORK": "down"},
            "download-failed",
            (
                "the download failed: OSError: Cannot load model org/vega: the model is not "
                "fully cached locally",
                "(because of ConnectionError: [Errno 111] Connection refused)",
            ),
        ),
        (
            {"HF_HUB_OFFLINE": "1"},
            "download-failed",
            ("HF_HUB_OFFLINE=1 in the environment of host 'default' forbids the download",),
        ),
    ],
)
def test_a_download_that_cannot_happen_says_why(
    tmp_path: Path, stub_python: str, env: dict[str, str], code: str, said: tuple[str, ...]
) -> None:
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\n', download=True, **env
    )
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator("vega")), tmp_path, source)
    assert err.value.code == code
    for part in said:
        assert part in str(err.value)


#: A process's children and whether it runs, in a script a test starts: from
#: /proc on Linux, from ``ps`` elsewhere (macOS).
_PROCESSES = """
import subprocess as _subprocess
from pathlib import Path as _Path


def children_of(pid):
    # A host's downloads: its model processes (--worker) left out.
    if not _Path("/proc/self/task").is_dir():
        listed = _subprocess.run(
            ["ps", "-A", "-ww", "-o", "pid=,ppid=,args="],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        rows = [line.split() for line in listed.splitlines() if line.strip()]
        return [int(r[0]) for r in rows if int(r[1]) == pid and "--worker" not in r[2:]]
    found = []
    for task in _Path(f"/proc/{pid}/task").glob("*"):
        try:
            found += [int(p) for p in (task / "children").read_text().split()]
        except OSError:
            pass
    def model_process(child):
        try:
            return b"--worker" in _Path(f"/proc/{child}/cmdline").read_bytes().split(b"\\0")
        except OSError:
            return False
    return [child for child in found if not model_process(child)]


def exists(pid):
    if _Path("/proc/self").is_dir():
        return _Path(f"/proc/{pid}").exists()
    state = _subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True, timeout=30
    ).stdout.strip()
    return bool(state)
"""

_INTERRUPTED = (
    _PROCESSES
    + """
import json, os, signal, sys, threading, time
from pathlib import Path
from wfpy import File, Port, agent, connect, run, workflow
from wfpy._model_host_client import REGISTRY

signal.signal(signal.SIGINT, signal.default_int_handler)
out_dir, source, kept = sys.argv[1], sys.argv[2], sys.argv[3] == "kept"
hosts = []
REGISTRY.on_start.append(hosts.append)
if kept:
    # A run in progress the whole time: the host is not closed at the run's
    # end, so only the cancel can end the download.
    REGISTRY.run_started()

@agent(prompt="a lighthouse", transport="local", model="vega", timeout_ms=600_000)
class Still:
    class Ports:
        Image = Port[File](direction="out", ext=".png")

@workflow(outputs={"Image": File})
def flow():
    s = Still()
    connect(s.Image, "Image")

sent = {}

def interrupt():
    while not hosts:
        time.sleep(0.01)
    # That of the look the check before the run asks of the hub (``dryRun``),
    # the start of the download, and a first report of how far it is.
    hosts[0].wait_for_event("downloading", 3, timeout=60)
    sent["children"] = children_of(hosts[0].pid)
    sent["at"] = time.monotonic()
    os.kill(os.getpid(), signal.SIGINT)

threading.Thread(target=interrupt, daemon=True).start()
result = {}
try:
    run(flow, out_dir=out_dir, run_id="r", source_path=source)
    result["interrupted"] = False
except KeyboardInterrupt:
    result.update(interrupted=True, after_s=time.monotonic() - sent["at"])
children = sent.get("children") or []
result["gone_at_once"] = not any(exists(c) for c in children)
deadline = time.monotonic() + 10
while time.monotonic() < deadline and any(exists(c) for c in children):
    time.sleep(0.05)
gone = not any(exists(c) for c in children)
result.update(children=children, gone=gone, host=hosts[0].pid, status=hosts[0]._proc.poll())
if kept:
    REGISTRY.run_finished()
print(json.dumps(result))
"""
)


def _child_env(tmp_path: Path, system: str = "native") -> dict[str, str]:
    """A wfpy process's environment; with ``system`` ``macos-on-linux``, one
    that takes wfpy's macOS ways (``_EMULATED``)."""
    src = str(Path(wfpy.__file__).resolve().parent.parent)
    paths = [src, os.environ.get("PYTHONPATH", "")]
    emulated = {}
    if system == "macos-on-linux":
        paths.insert(1, str(MACOS_FAKES))
        emulated["WFPY_EMULATE_MACOS"] = "1"
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(paths),
        "PYTHONUNBUFFERED": "1",
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        **emulated,
    }


#: The first lines of a wfpy script a test runs: macOS's ways where its
#: environment asks for them (``_child_env``), before wfpy is imported.
_EMULATED = """
import os, sys
if os.environ.get("WFPY_EMULATE_MACOS") == "1":
    import macos_on_linux
"""


def _no_whole_weights(tmp_path: Path, model: str) -> bool:
    return not list(_snapshot(tmp_path, model).rglob("*.safetensors"))


# A download as the hub writes one, as fast as it can: a file is opened under
# a name of its own that ends in .incomplete, and renamed once whole.
_CHURN = """
import ctypes, os, sys
# Named as a download process names itself first, which the host stops (on
# Linux; on macOS the host stops every download).
if sys.platform.startswith("linux"):
    ctypes.CDLL(None).prctl(15, b"wfpy-download", 0, 0, 0)
folder, n = sys.argv[1], 0
while True:
    path = os.path.join(folder, f"{n}.incomplete")
    with open(path, "wb") as part:
        part.write(b"x")
        os.rename(path, path[: -len(".incomplete")])
    # A thousand names, each written again: a churn that is not ended fills
    # no disk (one left half a second an attempt took every inode of /tmp).
    n = (n + 1) % 1000
"""


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_stopped_download_leaves_no_partial_file(tmp_path: Path, on_system: str) -> None:
    """The host stops a download, waits until it is stopped, reads the files
    it has open and kills it: a file opened between the read and the kill
    would stay. A process that opens one every few microseconds opens one
    there nearly every time, unless it is stopped first."""
    for attempt in range(20):
        folder = tmp_path / str(attempt)
        folder.mkdir()
        proc = subprocess.Popen([sys.executable, "-I", "-c", _CHURN, str(folder)])
        try:
            deadline = time.monotonic() + 30
            while len(os.listdir(folder)) < 100 and time.monotonic() < deadline:
                time.sleep(0.005)
            assert len(os.listdir(folder)) >= 100
            host_program._stop_download(proc, 5.0, str(folder))
            assert proc.poll() is not None
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
        assert sorted(p.name for p in folder.glob("*.incomplete")) == [], attempt


@_READS_OPEN_FILES
@pytest.mark.parametrize("kept", [True, False], ids=["host-kept", "plain-run"])
def test_ctrl_c_during_a_runs_download_stops_it(
    tmp_path: Path, stub_python: str, kept: bool
) -> None:
    """The interrupt reaches the firing's thread from the run's: the
    download is cancelled. A host that another run keeps ends it at once. A
    plain run's end closes its host right after the cancel, which it does
    not wait for: the host ends its download and removes its partial file
    before it exits, which is before wfpy kills its process group."""
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        host="cancel_grace_s = 60",
        WFPY_STUB_DOWNLOAD_S=5,
    )
    script = tmp_path / "interrupted.py"
    script.write_text(_INTERRUPTED)
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source, "kept" if kept else "plain"],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=180,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    result = json.loads(done.stdout.strip().splitlines()[-1])
    # A file takes 5 s to download, the model about 45, and the grace is 60.
    assert result["interrupted"] and result["after_s"] < 10, result
    assert result["children"] and result["gone"], result
    if kept:
        # Ended by the cancel, while its host still ran.
        assert result["status"] is None, result
        assert _gone_within([result["host"]], 20), result
    else:
        # Ended by the host before it exited, which the close waited for.
        assert result["status"] == 0 and result["gone_at_once"], result
    assert _no_whole_weights(tmp_path, "org/vega")
    # The partial file of the file in progress is gone, when the run's
    # process has ended, with no wait.
    assert _incomplete(tmp_path, "org/vega") == []


_RUN_STOPPED_IN_ITS_DOWNLOAD = """
import os, signal, sys, threading, time
from pathlib import Path
from wfpy import File, Port, agent, connect, run, workflow

signal.signal(signal.SIGINT, signal.default_int_handler)
out_dir, source, snapshots = sys.argv[1], sys.argv[2], Path(sys.argv[3])

@agent(prompt="a lighthouse", transport="local", model="vega", timeout_ms=600_000)
class Still:
    class Ports:
        Image = Port[File](direction="out", ext=".png")

@workflow(outputs={"Image": File})
def flow():
    s = Still()
    connect(s.Image, "Image")

def interrupt():
    deadline = time.monotonic() + 120
    while time.monotonic() < deadline:
        whole = [p for p in snapshots.rglob("*") if p.is_file()] if snapshots.is_dir() else []
        if len(whole) >= 2:
            break
        time.sleep(0.02)
    os.kill(os.getpid(), signal.SIGINT)

threading.Thread(target=interrupt, daemon=True).start()
try:
    run(flow, out_dir=out_dir, run_id="r", source_path=source)
    print("finished")
except KeyboardInterrupt:
    print("interrupted")
"""


def test_a_runs_download_stopped_in_the_middle_is_listed_unfinished(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run allowed to download, stopped while it downloads, leaves the
    note as a pull does: ``models list --check`` says the model unfinished,
    with what the cache holds of it."""
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        stub_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        WFPY_STUB_DOWNLOAD_S=1.5,
    )
    script = tmp_path / "stopped.py"
    script.write_text(_RUN_STOPPED_IN_ITS_DOWNLOAD)
    repo = tmp_path / "hf" / "hub" / "models--org--vega"
    done = subprocess.run(
        [sys.executable, str(script), str(tmp_path / "out"), source, str(repo / "snapshots")],
        capture_output=True,
        text=True,
        env=_child_env(tmp_path),
        timeout=180,
    )
    assert done.stdout.strip().splitlines()[-1] == "interrupted", done.stderr[-3000:]
    assert _incomplete(tmp_path, "org/vega") == []
    assert _notes_in(repo)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    (row,) = json.loads(capsys.readouterr().out)["models"]
    have = [p for p in _snapshot(tmp_path, "org/vega").rglob("*") if p.is_file()]
    assert row["unfinished"]["filesTotal"] == 9
    assert row["unfinished"]["filesHave"] == len(have) >= 2
    assert row["unfinished"]["bytesHave"] == sum(p.stat().st_size for p in have)


_PULL = (
    _EMULATED
    + """
import signal, sys
from wfpy._model_host_client import ModelHost

signal.signal(signal.SIGINT, signal.default_int_handler)
cancel = ModelHost.cancel

def cancel_and_tell(self, *args, **kwargs):
    cancel(self, *args, **kwargs)
    print("cancel written", flush=True)

ModelHost.cancel = cancel_and_tell
sys.argv = ["wfpy", "models", "pull", "vega"]
from wfpy.cli import main
main()
"""
)


def _line(stream: Any, starts: str, seconds: float) -> str:
    """The first line of ``stream`` that starts with ``starts``."""
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        if not select.select([stream], [], [], max(0.0, deadline - time.monotonic()))[0]:
            break
        line = stream.readline()
        if not line:
            break
        if line.startswith(starts):
            return line
    raise AssertionError(f"no line starting {starts!r} within {seconds} s")


@_READS_OPEN_FILES
@_SYSTEMS
@pytest.mark.parametrize("stopping", ["no", "past-load-timeout", "second-ctrl-c"])
def test_ctrl_c_during_models_pull_stops_the_download(
    tmp_path: Path, host_python: str, on_system: str, stopping: str
) -> None:
    """In the waiting thread's own wait. A Ctrl-C cancels the download. One
    while a download stalled past download_stall_s is being stopped (the host stopped,
    so that its grace of 60 s would run out) kills the host at once, with
    its process group; a second one, after a first that cancelled the
    download of a stopped host, comes in the close of the host, and kills it
    at once. The partial file goes with the host each time."""
    _publish(tmp_path, "org/vega")
    timeout = "\ndownload_stall_s = 3" if stopping == "past-load-timeout" else ""
    limits = "cancel_grace_s = 60" + timeout
    source = _project(
        tmp_path,
        host_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        host=limits,
        # 7 s a file: the group is stopped mid-file, its partial file open.
        # At 5 s a file, the close's 10 s ended at the end of the second
        # file, and a stop between the hub's close of a whole partial file
        # and its rename, a limit wfpy keeps (the file is held by no
        # process), left it in 2 runs of 49 on the free-threaded 3.14.
        WFPY_STUB_DOWNLOAD_S=7,
        # The hub's own partial file (the Xet route, which a LoRA's takes
        # too): a model's over HTTP is wfpy's, which every end keeps
        # (test_a_stopped_pull_keeps_wfpys_partial_and_the_next_goes_on_from_it).
        WFPY_DOWNLOAD_XET="1",
    )
    script = tmp_path / "pull.py"
    script.write_text(_PULL)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path, on_system),
        start_new_session=True,
    )
    host_pid = None
    try:
        assert proc.stdout is not None
        _line(proc.stdout, "downloading vega", 60)
        (host_pid,) = _children(proc.pid)
        # The line comes before the host starts the download's process.
        download = _children_within(host_pid, 30)
        assert download
        deadline = time.monotonic() + 30
        while not _incomplete(tmp_path, "org/vega") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _incomplete(tmp_path, "org/vega"), "the download wrote no partial file"
        if stopping != "no":
            os.kill(host_pid, signal.SIGSTOP)
            if stopping == "second-ctrl-c":
                proc.send_signal(signal.SIGINT)
            # The cancel is written (at download_stall_s, or by the first
            # Ctrl-C), and its grace begins.
            _line(proc.stdout, "cancel written", 30)
        sent = time.monotonic()
        proc.send_signal(signal.SIGINT)
        _out, err = proc.communicate(timeout=90)
        took = time.monotonic() - sent
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        if host_pid is not None and _alive(host_pid):
            os.kill(host_pid, signal.SIGKILL)
    # Ended as Python ends after an interrupt, by SIGINT: a shell loop of
    # pulls stops there (a shell shows 130).
    assert proc.returncode == -signal.SIGINT, err[-3000:]
    assert "interrupted: the download was stopped" in err
    assert "Traceback" not in err, err[-3000:]
    # Closing a host that does not exit would take 10 s, and the grace 60.
    # The second Ctrl-C comes in that close, which the first one began: it
    # raises nothing there, and kills the host.
    assert took < 5
    assert _gone_within([host_pid], 10)
    assert _gone_within(download, _HOST_GONE_S)
    assert _no_whole_weights(tmp_path, "org/vega")
    # Removed by the host, which ended its download; or by wfpy, which
    # stopped the host's group and read the download's open files before
    # it killed them.
    assert _incomplete(tmp_path, "org/vega") == []


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_download_ends_with_its_host(tmp_path: Path, host_python: str, on_system: str) -> None:
    """A host killed outright runs nothing more: wfpy ends its process
    group, which holds its download process."""
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        host_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        WFPY_STUB_DOWNLOAD_S=5,
        # The hub's own partial file (the Xet route, which a LoRA's takes
        # too): a model's over HTTP is wfpy's, which every end keeps
        # (test_a_stopped_pull_keeps_wfpys_partial_and_the_next_goes_on_from_it).
        WFPY_DOWNLOAD_XET="1",
    )
    seen: dict[str, Any] = {}

    def kill_in_the_download(host: ModelHost) -> None:
        def go() -> None:
            if host.wait_for_event("downloading", 2, timeout=60):
                seen["children"] = _children(host.pid)
                os.kill(host.pid, signal.SIGKILL)

        threading.Thread(target=go, daemon=True).start()

    REGISTRY.on_start.append(kill_in_the_download)
    try:
        with pytest.raises(ModelHostDied):
            _run(_flow(_illustrator("vega")), tmp_path, source)
    finally:
        REGISTRY.on_start.remove(kill_in_the_download)
    assert seen.get("children"), seen
    assert _gone_within(seen["children"], _HOST_GONE_S)
    assert _no_whole_weights(tmp_path, "org/vega")


@contextlib.contextmanager
def _in_a_download(
    tmp_path: Path, stub_python: str, table: dict[str, Any] | None = None
) -> Iterator[tuple[ModelHost, str, list[int]]]:
    """A host of the stand-ins in a download of org/vega, with the request's
    id and the download's process, once that process has a partial file."""
    _publish(tmp_path, "org/vega")
    # The hub's own partial file (the Xet route, which a LoRA's takes too):
    # a model's over HTTP is wfpy's, which every end keeps.
    with _stub_host(
        tmp_path, stub_python, table, WFPY_STUB_DOWNLOAD_S=5, WFPY_DOWNLOAD_XET="1"
    ) as host:
        load = _load(tmp_path, key="vega", name="vega", model="org/vega", download=True)
        rid = host.submit(load)
        assert host.wait_for_event("downloading", 1, timeout=60)
        assert host.pid is not None
        download = _children_within(host.pid, 30)
        deadline = time.monotonic() + 30
        while not _incomplete(tmp_path, "org/vega") and time.monotonic() < deadline:
            time.sleep(0.01)
        assert download and _incomplete(tmp_path, "org/vega"), "the download never began"
        yield host, rid, download


def test_a_loads_time_leaves_out_its_download(tmp_path: Path, stub_python: str) -> None:
    """A load whose model is downloaded first: the download's time is the
    download's line's (the run's ``downloaded`` line), and the load's time
    (``loadMs``) is the load's own, as its wait for room is left out of it."""
    _publish(tmp_path, "org/vega")
    events: list[dict[str, Any]] = []
    with _stub_host(tmp_path, stub_python, None, WFPY_STUB_DOWNLOAD_S=0.8) as host:
        load = _load(tmp_path, key="vega", name="vega", model="org/vega", download=True)
        loaded = host.request(load, timeout=120, on_event=events.append)
        again = host.request({**load, "key": "vega-2"}, timeout=120)
    # The download's own time, as its line says it (0.8 s for each file the
    # stand-in hub fetches; over HTTP a blob already there is not fetched
    # again, so the files of the same bytes are one fetch).
    (downloaded,) = [e for e in events if e.get("event") == "downloaded"]
    download_ms = 1000 * downloaded["seconds"]
    assert download_ms > 1500, downloaded
    # A model is said to be built once its files are there.
    said = [e.get("event") for e in events]
    assert said.count("building") == 1 and said.index("downloaded") < said.index("building")
    # The load's time is a load of what is then in the cache, as the second
    # load shows: half the download's time would be in it otherwise.
    assert loaded["loadMs"] < again["loadMs"] + download_ms / 2, (loaded["loadMs"], download_ms)


def _ended_with_its_host(tmp_path: Path, host: ModelHost, download: list[int]) -> None:
    """Once the host's end has returned: no process of its download, and no
    partial file, with no wait (``_end_group`` waits for them)."""
    assert host.pid is not None and not _alive(host.pid)
    assert not any(_alive(pid) for pid in download), download
    assert _incomplete(tmp_path, "org/vega") == []
    assert _no_whole_weights(tmp_path, "org/vega")


def _churning(folder: Path) -> subprocess.Popen[bytes]:
    """A download as fast as it can (``_CHURN``), in a process group of its
    own, once it has written 100 files."""
    folder.mkdir()
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _CHURN, str(folder)], start_new_session=True
    )
    deadline = time.monotonic() + 30
    while len(os.listdir(folder)) < 100 and time.monotonic() < deadline:
        time.sleep(0.005)
    assert len(os.listdir(folder)) >= 100
    return proc


@_READS_OPEN_FILES
@_SYSTEMS
@pytest.mark.parametrize("late", [False, True], ids=["at-once", "stop-lands-late"])
def test_the_end_of_a_hosts_group_leaves_no_partial_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, late: bool, on_system: str
) -> None:
    """wfpy stops the group, waits until each process of it is stopped,
    reads their open files, kills the group, and removes them: a file
    opened between the read and the kill would stay, and a process that
    opens one every few microseconds opens one there nearly every time
    unless it is stopped first. With ``late``, a stop lands 20 ms after
    wfpy has read the group's members (some 30 ms of /proc), as on a loaded
    machine: read at once, the files would be a running process's."""
    from wfpy import _model_host_client as client

    real_killpg = os.killpg
    real_members = client._group_members
    timers: list[threading.Timer] = []
    asked: list[int] = []

    def stop(proc: subprocess.Popen[bytes]) -> None:
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                real_killpg(proc.pid, signal.SIGSTOP)

    def late_stop(group: int, sig: int) -> None:
        if sig == signal.SIGSTOP:
            asked.append(group)
        else:
            real_killpg(group, sig)

    def members_then_stop(group: int) -> list[int]:
        found = real_members(group)
        if group in asked:
            timers.append(threading.Timer(0.02, stop, (proc,)))
            timers[-1].start()
        return found

    if late:
        monkeypatch.setattr(client.os, "killpg", late_stop)
        monkeypatch.setattr(client, "_group_members", members_then_stop)
    left: list[str] = []
    for attempt in range(20):
        proc = _churning(tmp_path / str(attempt))
        try:
            client._end_group(proc.pid, "churn", [str(tmp_path)])
        finally:
            for timer in timers:
                timer.join()
            if proc.poll() is None:
                proc.wait(timeout=30)
        assert proc.returncode == -signal.SIGKILL
        left += [p.name for p in (tmp_path / str(attempt)).glob("*.incomplete")]
    assert left == []


#: A download of eight threads (a hub's ``snapshot_download`` has a pool
#: of eight), each writing files as fast as it can, while its first thread
#: sleeps: Linux's ``/proc/<pid>/stat`` says that first thread's state, which
#: is stopped while the others still run.
_CHURN_THREADS = """
import ctypes, os, sys, threading, time
if sys.platform.startswith("linux"):
    ctypes.CDLL(None).prctl(15, b"wfpy-download", 0, 0, 0)
folder = sys.argv[1]

def churn(k):
    n = 0
    while True:
        path = os.path.join(folder, f"{k}-{n}.incomplete")
        with open(path, "wb") as part:
            part.write(b"x")
            os.rename(path, path[: -len(".incomplete")])
        n = (n + 1) % 250

for k in range(8):
    threading.Thread(target=churn, args=(k,), daemon=True).start()
while True:
    time.sleep(1)
"""

#: The stops of the test below. On the code that waited for the first
#: thread only (Python 3.13, a folder on ext4), 92 of 200 stops by the host
#: left a file, and 183 of 200 by wfpy: thirty stops all pass there less
#: than once in 10**8 runs. On tmpfs an open() is over in microseconds,
#: and the same code left no file in 200.
_THREADED_STOPS = 30


def _file_system(path: Path) -> str:
    """The type of the file system that holds ``path``, as Linux's
    ``/proc/self/mountinfo`` says; nothing where there is none (macOS, whose
    temporary folder is on the disk)."""
    if not _LINUX_PROC:
        return ""
    real = os.path.realpath(path)
    best, kind = "", ""
    for line in Path("/proc/self/mountinfo").read_text().splitlines():
        left, _, right = line.partition(" - ")
        mount = re.sub(r"\\([0-7]{3})", lambda m: chr(int(m.group(1), 8)), left.split()[4])
        inside = real == mount or real.startswith(mount.rstrip("/") + "/")
        if inside and len(mount) >= len(best):
            best, kind = mount, right.split()[0]
    return kind


@contextlib.contextmanager
def _on_a_disk(tmp_path: Path) -> Iterator[Path]:
    """A folder on a file system that keeps its files on a disk: the test's
    own, or one in the checkout's ``.tmp`` when that is in memory (tmpfs,
    as ``/tmp`` is on many machines), removed after."""
    if _file_system(tmp_path) not in ("tmpfs", "ramfs"):
        yield tmp_path
        return
    scratch = ROOT / ".tmp"
    scratch.mkdir(exist_ok=True)
    if _file_system(scratch) in ("tmpfs", "ramfs"):
        pytest.skip("no folder on a disk: an open() in memory is too quick to race")
    folder = Path(tempfile.mkdtemp(prefix="threaded-stops-", dir=scratch))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


@_READS_OPEN_FILES
@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's threads, as /proc gives them")
@pytest.mark.parametrize("by", ["wfpy", "host"])
def test_a_download_of_many_threads_is_stopped_whole_before_its_files_are_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """Every thread of a download is stopped before its files are read: one
    still in an ``open()`` when the first thread says stopped gets its file
    after the read, which the kill then leaves. By wfpy's end of the host's
    group and by the host's stop of its download. Linux only: on macOS a
    stop is the process's (``test_model_host_on_macos.py``). wfpy's look for
    the group's members reads all of ``/proc``, some 40 ms in which the
    threads stop anyway: here the group is the download alone, said at
    once, as on a machine of few processes. The disk has a minute to let the
    threads go: a busy one took half a second and more, and what a stop does
    past its deadline is the next tests'."""
    from wfpy import _model_host_client as client

    if by == "wfpy":
        monkeypatch.setattr(client, "_group_members", lambda group: [group])
    left: list[str] = []
    with _on_a_disk(tmp_path) as root:
        for attempt in range(_THREADED_STOPS):
            folder = root / str(attempt)
            folder.mkdir()
            proc = subprocess.Popen(
                [sys.executable, "-I", "-c", _CHURN_THREADS, str(folder)], start_new_session=True
            )
            try:
                deadline = time.monotonic() + 120
                while len(os.listdir(folder)) < 400 and time.monotonic() < deadline:
                    time.sleep(0.002)
                assert len(os.listdir(folder)) >= 400
                if by == "wfpy":
                    client._end_group(proc.pid, "churn", [str(root)], by=time.monotonic() + 60)
                else:
                    host_program._stop_download(proc, 60.0, str(root))
                assert proc.wait(timeout=30) == -signal.SIGKILL
            finally:
                if proc.poll() is None:
                    os.killpg(proc.pid, signal.SIGKILL)
                    proc.wait(timeout=30)
            left += [f"{attempt}/{p.name}" for p in folder.glob("*.incomplete")]
    assert left == []


#: A download with one file open, and a thread that the kernel holds in the
#: ``open()`` of another until the test lets it go, as a busy disk does: no
#: signal ends that wait, nor stops the thread in it (state ``D``). It is the
#: wait of a ``vfork``, whose child shares the download's descriptors and
#: opens the partial file, here a FIFO, which has its descriptor once the test
#: opens the other end. The child is in a group of its own, which no stop
#: reaches before the download's files are read. Says the child's pid.
_HELD_IN_AN_OPEN = """
import ctypes, os, sys, threading, time
libc = ctypes.CDLL(None, use_errno=True)
libc.prctl(15, b"wfpy-download", 0, 0, 0)
opened = open(sys.argv[1], "wb")
VM, FILES, VFORK, SAY_PID, SIGCHLD = 0x100, 0x400, 0x4000, 0x100000, 17
stack = ctypes.create_string_buffer(1 << 16)
top = (ctypes.addressof(stack) + (1 << 16)) & ~15
child = ctypes.c_int(0)

def opens():
    libc.clone(
        ctypes.cast(libc.creat, ctypes.c_void_p), ctypes.c_void_p(top),
        VM | FILES | VFORK | SAY_PID | SIGCHLD, ctypes.c_char_p(os.fsencode(sys.argv[2])),
        ctypes.byref(child),
    )

threading.Thread(target=opens, daemon=True).start()
while child.value <= 0:
    time.sleep(0.001)
os.setpgid(child.value, child.value)
print(child.value, flush=True)
time.sleep(600)
"""


@contextlib.contextmanager
def _held_in_an_open(
    folder: Path,
) -> Iterator[tuple[subprocess.Popen[bytes], Path, Path, Callable[[], None]]]:
    """The process of ``_HELD_IN_AN_OPEN``, its thread held: the process, the
    file it has open, the file it waits for, and what lets the thread go."""
    opened, waited_for = folder / "a.incomplete", folder / "b.incomplete"
    os.mkfifo(waited_for)
    # The FIFO by a descriptor: its name may be gone when it is opened.
    held = [os.open(waited_for, os.O_PATH)]

    def let_go() -> None:
        if len(held) == 1:
            held.append(os.open(f"/proc/self/fd/{held[0]}", os.O_RDONLY | os.O_NONBLOCK))

    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _HELD_IN_AN_OPEN, str(opened), str(waited_for)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    assert proc.stdout is not None
    child = 0
    try:
        child = int(proc.stdout.readline())
        yield proc, opened, waited_for, let_go
    finally:
        let_go()
        proc.kill()
        proc.wait(timeout=30)
        proc.stdout.close()
        for descriptor in held:
            os.close(descriptor)
        assert not child or _gone_within([child], 30)


def _stop_or_end(by: str, proc: subprocess.Popen[bytes], folder: Path, within: float) -> float:
    """The host's stop of its download, or wfpy's end of the host's group,
    each with ``within`` seconds in all: how long it took."""
    started = time.monotonic()
    if by == "wfpy":
        _client_module._end_group(proc.pid, "vega", [str(folder)], by=started + within)
    else:
        host_program._stop_download(proc, within, str(folder))
    return time.monotonic() - started


@_READS_OPEN_FILES
@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's threads, as /proc gives them")
@pytest.mark.parametrize("by", ["wfpy", "host"])
def test_a_file_that_the_disk_opens_late_is_removed_too(tmp_path: Path, by: str) -> None:
    """A thread that a busy disk holds in an ``open()`` writes its file into
    the folder when the disk answers, stopped or killed. A stop that read the
    download's files after half a second, and killed it, left that file. Here
    the disk answers a second after the rest of the download has stopped: the
    stop waits for it, and for no longer."""
    with _held_in_an_open(tmp_path) as (proc, opened, waited_for, let_go):

        def answer() -> None:
            deadline = time.monotonic() + 30
            while _client_module._state(proc.pid) != b"T" and time.monotonic() < deadline:
                time.sleep(0.001)
            time.sleep(1.0)
            let_go()

        disk = threading.Thread(target=answer)
        disk.start()
        took = _stop_or_end(by, proc, tmp_path, 60.0)
        disk.join(timeout=60)
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert (opened.exists(), waited_for.exists()) == (False, False)
    assert 1.0 <= took < 30, took


@_READS_OPEN_FILES
@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's threads, as /proc gives them")
@pytest.mark.parametrize("by", ["wfpy", "host"])
def test_a_disk_that_does_not_answer_holds_a_stop_until_its_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """The stop ends by its deadline all the same: the download is killed,
    the files it had open are removed, and wfpy's trace names the thread that
    had not stopped. The file that the disk still owes is the one that stays.
    The deadline is the one the end of a group is given (a stop at once gives
    it its own), not the one it takes where it is given none, here a minute."""
    trace = tmp_path / "trace.txt"
    monkeypatch.setattr(_client_module, "_GROUP_END_TRACE", str(trace))
    monkeypatch.setattr(_client_module, "GROUP_END_S", 60.0)
    with _held_in_an_open(tmp_path) as (proc, opened, waited_for, _let_go):
        assert opened.exists()
        took = _stop_or_end(by, proc, tmp_path, 1.0)
        assert not opened.exists() and waited_for.exists()
        assert took < 30, took
    assert proc.returncode == -signal.SIGKILL
    if by == "wfpy":
        said = trace.read_text()
        assert re.search(rf"process {proc.pid}: threads not stopped in time: \d+ D in ", said), said


@_READS_OPEN_FILES
@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's threads, as /proc gives them")
def test_a_removal_held_past_the_stops_deadline_is_followed_by_a_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A removal waits for the folder that a thread in an ``open()`` holds.
    Where the disk answers both past the stop's deadline, the file is there
    when the removal returns: the stop reads once more before its kill."""
    remove, removed = host_program._remove, []

    def held(partials: list[tuple[str, int, int]]) -> None:
        remove(partials)
        removed.append([Path(path).name for path, _device, _inode in partials])
        let_go()
        descriptors, until = Path(f"/proc/{proc.pid}/fd"), time.monotonic() + 30
        while time.monotonic() < until and not any(
            os.path.realpath(each) == str(waited_for) for each in descriptors.iterdir()
        ):
            time.sleep(0.001)
            if len(removed) > 1:
                break

    monkeypatch.setattr(host_program, "_remove", held)
    with _held_in_an_open(tmp_path) as (proc, opened, waited_for, let_go):
        _stop_or_end("host", proc, tmp_path, 0.3)
        assert proc.wait(timeout=30) == -signal.SIGKILL
    # The child that stands for the disk is asked for its files too: none.
    assert [names for names in removed if names] == [["a.incomplete"], ["b.incomplete"]]
    assert (opened.exists(), waited_for.exists()) == (False, False)


class _InOrder(dict[Any, None]):
    """A host's downloads, in the order they were started."""

    def add(self, download: Any) -> None:
        self[download] = None

    def discard(self, download: Any) -> None:
        self.pop(download, None)


@_READS_OPEN_FILES
@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's threads, as /proc gives them")
def test_a_download_that_the_disk_holds_takes_no_time_of_the_next(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A host that ends has two downloads, each with a thread in an
    ``open()``. The disk answers the first only once the second is gone, and
    the second a moment after it has been stopped. Ended in turn, the second
    was sent its stop when the first had taken all of the time there is, and
    was read before its thread had stopped: its late file stayed."""
    monkeypatch.setattr(host_program, "_DOWNLOADS", _InOrder())
    monkeypatch.setattr(host_program, "_DOWNLOADS_ENDING", threading.Event())
    monkeypatch.setattr(host_program, "DOWNLOAD_END_S", 20.0)
    folders = [tmp_path / name for name in ("first", "second")]
    for folder in folders:
        folder.mkdir()
    with _held_in_an_open(folders[0]) as first, _held_in_an_open(folders[1]) as second:
        for (proc, *_), folder in zip((first, second), folders):
            host_program._Download(proc, host_program.PartialFiles(str(folder)))

        def answer() -> None:
            deadline = time.monotonic() + 60
            while _client_module._state(second[0].pid) != b"T" and time.monotonic() < deadline:
                time.sleep(0.001)
            time.sleep(0.5)
            second[3]()
            while second[0].poll() is None and time.monotonic() < deadline:
                time.sleep(0.001)
            first[3]()

        disk = threading.Thread(target=answer)
        disk.start()
        host_program._end_downloads()
        left = list(host_program._DOWNLOADS)
        disk.join(timeout=90)
        assert [proc.wait(timeout=30) for proc, *_ in (first, second)] == [-signal.SIGKILL] * 2
    assert left == [], "the host's end went on before its downloads had ended"
    assert [sorted(path.name for path in folder.iterdir()) for folder in folders] == [[], []]


def test_a_host_with_no_thread_to_end_its_downloads_on_ends_them_in_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A system that gives the host no thread: each download is ended all
    the same, on the thread that ends the host."""

    def none(self: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    ended = []
    monkeypatch.setattr(host_program, "_DOWNLOADS", _InOrder())
    monkeypatch.setattr(host_program, "_DOWNLOADS_ENDING", threading.Event())
    monkeypatch.setattr(host_program, "_stop_download", lambda proc, *how: ended.append(proc))
    for proc in ("first", "second"):
        host_program._Download(proc, host_program.PartialFiles(str(tmp_path)))
    monkeypatch.setattr(threading.Thread, "start", none)
    host_program._end_downloads()
    assert ended == ["first", "second"] and not host_program._DOWNLOADS


@_READS_OPEN_FILES
def test_the_end_of_a_hosts_group_has_one_deadline(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop at once gives the hosts it kills the deadline of its own waits:
    past it wfpy's process may end, and a group that is stopped then, and not
    yet killed, would stay so. A kill ends the group twice, the second time
    once the host is gone: by the same deadline, so that a disk that does not
    answer is waited for once."""
    from wfpy import _stop_runtime

    ends: list[float] = []
    end_group = _client_module._end_group

    def noted(group: int, *how: Any, by: float, **more: Any) -> None:
        ends.append(by)
        end_group(group, *how, by=by, **more)

    monkeypatch.setattr(_client_module, "_end_group", noted)
    monkeypatch.setattr(_stop_runtime, "end_descendants", lambda *_, **__: [])
    with _in_a_download(tmp_path, stub_python) as (host, _rid, _download):
        monkeypatch.setattr(_client_module.REGISTRY, "hosts", lambda: [host])
        deadline = time.monotonic() + 1.5
        _stop_runtime.end_the_processes(deadline)
        assert host.pid is not None and _gone_within([host.pid], 30)
        host.kill()
    assert len(ends) >= 2 and set(ends) == {deadline}
    ends.clear()
    with _in_a_download(tmp_path / "again", stub_python) as (host, _rid, _download):
        before = time.monotonic()
        host.kill()
        by = before + _client_module.GROUP_END_S
    assert len(ends) >= 2 and len(set(ends)) == 1 and by <= ends[0] < by + 10


#: A process that holds open the files it is given, and says so.
_HOLDER = """
import sys, time
held = [open(path, "rb") for path in sys.argv[1:]]
print("held", flush=True)
time.sleep(120)
"""


class _HostDied(BaseException):
    """The host's end, as the kill of its download returns."""


@_READS_OPEN_FILES
@_SYSTEMS
@pytest.mark.parametrize("case", ["link", "outside", "renamed"])
@pytest.mark.parametrize("by", ["wfpy", "host"])
def test_only_a_partial_file_of_the_hosts_cache_is_removed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str, case: str, on_system: str
) -> None:
    """A process of the host's group can hold open any file: a partial file
    is removed only if it is in the cache the host downloads into, and only
    while its path names the file the process holds. ``link``: a link in
    the cache to a user's file whose name ends in .incomplete; ``outside``:
    such a file outside the cache; ``renamed``: the partial file is renamed
    away after the read, and another file takes its name. The partial file
    of the cache the process holds goes in the first two cases."""
    from wfpy import _model_host_client as client

    cache = tmp_path / "hub"
    blobs = cache / "models--org--vega" / "blobs"
    blobs.mkdir(parents=True)
    partial = blobs / "a1b2.c3d4.incomplete"
    partial.write_bytes(b"part")
    held = [partial]
    kept: list[Path] = []
    if case == "link":
        thesis = tmp_path / "my notes" / "thesis.incomplete"
        thesis.parent.mkdir()
        thesis.write_text("a user's file")
        (blobs / "e5f6.a7b8.incomplete").symlink_to(thesis)
        held.append(blobs / "e5f6.a7b8.incomplete")
        kept.append(thesis)
    elif case == "outside":
        other = tmp_path / "elsewhere" / "draft.incomplete"
        other.parent.mkdir()
        other.write_text("a user's file")
        held.append(other)
        kept.append(other)
    else:
        kept.append(partial)

    def swap() -> None:
        # Renamed away, its name taken by another file.
        partial.rename(partial.with_name("moved"))
        partial.write_text("another file")

    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, *map(str, held)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"held\n"
        if by == "wfpy":
            if case == "renamed":
                read = client._open_partials

                def read_then_swap(
                    pid: int, roots: list[str], files: Any = None
                ) -> list[tuple[str, int, int]]:
                    found = read(pid, roots, files)
                    swap()
                    return found

                monkeypatch.setattr(client, "_open_partials", read_then_swap)
            client._end_group(proc.pid, "vega", [str(cache)])
        else:
            if case == "renamed":
                read_host = host_program._partials

                def host_read_then_swap(
                    pid: int, root: str, files: Any = None
                ) -> list[tuple[str, int, int]]:
                    found = read_host(pid, root, files)
                    swap()
                    return found

                monkeypatch.setattr(host_program, "_partials", host_read_then_swap)
            host_program._stop_download(proc, 5.0, str(cache))
    finally:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        proc.stdout.close()  # type: ignore[union-attr]
    assert proc.returncode == -signal.SIGKILL
    for path in kept:
        assert path.exists(), f"{path.name} was removed"
    if case == "renamed":
        assert partial.read_text() == "another file"
        assert partial.with_name("moved").exists()
    else:
        assert not partial.exists(), "the partial file of the cache was left"


@_READS_OPEN_FILES
@_SYSTEMS
def test_the_end_of_a_group_writes_the_trace_that_wfpy_group_end_trace_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_system: str
) -> None:
    """``WFPY_GROUP_END_TRACE``, read as the client is imported, names a file
    that the end of a group writes its steps to: the processes and their
    states, each partial file read and whether it was taken, each removal
    and its result."""
    from wfpy import _model_host_client as client

    trace = tmp_path / "trace.log"
    src = str(Path(client.__file__).resolve().parents[1])
    read = subprocess.run(
        [
            sys.executable,
            "-c",
            "from wfpy import _model_host_client as c; print(c._GROUP_END_TRACE)",
        ],
        env={**os.environ, "WFPY_GROUP_END_TRACE": str(trace), "PYTHONPATH": src},
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert read.stdout.strip() == str(trace), read.stderr[-2000:]
    monkeypatch.setattr(client, "_GROUP_END_TRACE", str(trace))
    cache = tmp_path / "hub"
    cache.mkdir()
    partial = cache / "a1b2.c3d4.incomplete"
    outside = tmp_path / "draft.incomplete"
    for path in (partial, outside):
        path.write_bytes(b"part")
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, str(partial), str(outside)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"held\n"
        client._end_group(proc.pid, "vega", [str(cache)])
    finally:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        proc.stdout.close()  # type: ignore[union-attr]
    text = trace.read_text()
    assert f"host vega: group {proc.pid}: members {proc.pid} T;" in text, text
    assert f"{partial}: taken" in text, text
    assert f"{outside}: outside the host's caches" in text, text
    assert f"unlink {partial}: removed" in text, text
    assert not partial.exists() and outside.exists()


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_host_killed_as_it_kills_its_download_leaves_no_partial_file(
    tmp_path: Path, on_system: str
) -> None:
    """A dead download has no descriptors to read, and a host killed once it
    has killed its download (a second Ctrl-C, a host past
    ``cancel_grace_s``) would take the paths it read with it: the host
    removes the files before the kill, while the download is stopped."""
    partial = tmp_path / "a1b2.c3d4.incomplete"
    partial.write_bytes(b"part")
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, str(partial)], stdout=subprocess.PIPE
    )
    real_kill = proc.kill

    def kill_then_die() -> None:
        real_kill()
        raise _HostDied()

    proc.kill = kill_then_die  # type: ignore[method-assign]
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"held\n"
        with pytest.raises(_HostDied):
            host_program._stop_download(proc, 5.0, str(tmp_path))
    finally:
        real_kill()
        proc.wait(timeout=30)
        proc.stdout.close()  # type: ignore[union-attr]
    assert not partial.exists()


@_READS_OPEN_FILES
def test_a_host_that_was_asked_no_download_is_killed_without_a_stop(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reading a group from /proc costs tens of milliseconds: a host asked no
    load that may download has no download to read, and its group is
    killed at once."""
    from wfpy import _model_host_client as client

    ended: list[int] = []
    end_group = client._end_group
    monkeypatch.setattr(
        client,
        "_end_group",
        lambda group, *how, **by: (ended.append(group), end_group(group, *how, **by)),
    )
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        pid = host.pid
    assert pid is not None and _gone_within([pid], 10) and ended == []
    with _in_a_download(tmp_path, stub_python) as (host, _rid, _download):
        host.kill()
    assert ended and set(ended) == {host.pid}


@_READS_OPEN_FILES
@_SYSTEMS
@pytest.mark.parametrize("how", ["past-a-close", "exited-while-closed"])
def test_a_host_ended_by_wfpy_leaves_no_partial_file(
    tmp_path: Path, host_python: str, on_system: str, how: str
) -> None:
    """The hub never takes up a partial file a killed download left, and the
    download cannot remove it when it is killed with its host's group: wfpy
    stops the group, reads the files it has open, kills it, and removes
    them. Past the wait of a close (here a stopped host, which reads no
    end), and for a host that exited while it was closed, killed alone here,
    whose download wfpy kills before its own watch of the host looks."""
    with _in_a_download(tmp_path, host_python) as (host, _rid, download):
        assert host.pid is not None
        if how == "past-a-close":
            os.kill(host.pid, signal.SIGSTOP)
            host.close(wait_s=0.2)
        else:
            os.kill(host.pid, signal.SIGKILL)
            host.close()
        _ended_with_its_host(tmp_path, host, download)


#: A group's leader with a child of its own in the group, which, unlike a
#: download, does not end with it: it prints the child's pid.
_LEADER = """
import subprocess, sys, time
child = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(120)"])
print(child.pid, flush=True)
time.sleep(120)
"""


@_READS_OPEN_FILES
@_SYSTEMS
def test_the_end_of_a_group_waits_for_a_kill_that_lands_late(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_system: str
) -> None:
    """A SIGKILL ends a process when the kernel next runs it, which on a
    loaded machine can be after its group's leader, the host, has ended:
    ``_end_group`` waits for the group's processes to be gone
    (``GROUP_GONE_WAIT_S`` at most), and none is left when it returns. Here
    the leader dies at once and the rest of its group 0.1 s later."""
    from wfpy import _model_host_client as client

    timers: list[threading.Timer] = []

    def kill_group(group: int) -> None:
        # The group, never the leader's pid again.
        with contextlib.suppress(OSError):
            os.killpg(group, signal.SIGKILL)

    def late_kill(group: int) -> None:
        with contextlib.suppress(OSError):
            os.kill(group, signal.SIGKILL)
        timers.append(threading.Timer(0.1, kill_group, (group,)))
        timers[-1].start()

    monkeypatch.setattr(client, "_kill", late_kill)
    leader = subprocess.Popen(
        [sys.executable, "-I", "-c", _LEADER], stdout=subprocess.PIPE, start_new_session=True
    )
    assert leader.stdout is not None
    child = 0
    try:
        child = int(leader.stdout.readline())
        client._end_group(leader.pid, "group", [str(tmp_path)])
        assert client._state(child) in (b"", b"Z", b"X"), "a process of the group is left"
    finally:
        for timer in timers:
            timer.join()
        # Before the leader is reaped: its pid, the group's, is no other's.
        kill_group(leader.pid)
        leader.wait(timeout=30)
        leader.stdout.close()
    assert _gone_within([child], 10)


@_READS_OPEN_FILES
def test_a_download_past_cancel_grace_s_leaves_no_partial_file(
    tmp_path: Path, stub_python: str
) -> None:
    """A host that does not end a cancelled download within cancel_grace_s
    is killed with its group: the download's partial file goes too."""
    from wfpy import _model_host_client as client

    table = {"load_timeout_s": 600.0, "cancel_grace_s": 0.5}
    with _in_a_download(tmp_path, stub_python, table) as (host, rid, download):
        assert host.pid is not None
        os.kill(host.pid, signal.SIGSTOP)
        ended = client._stop(host, rid, 0.5, host.spec.limit("cancel_grace_s"))
        assert not ended
        _ended_with_its_host(tmp_path, host, download)


_KILLED = (
    _EMULATED
    + _PROCESSES
    + """
import json, os, sys, threading, time
from pathlib import Path
from wfpy import File, Port, agent, connect, run, workflow
from wfpy._model_host_client import REGISTRY

out_dir, source, reports = sys.argv[1], sys.argv[2], int(sys.argv[3])

def say_pids(host):
    def go():
        host.wait_for_event("downloading", reports, timeout=60)
        # The first report comes before the host starts the download's
        # process: wait for the process.
        deadline = time.monotonic() + 30
        children = []
        while not children and time.monotonic() < deadline:
            children = children_of(host.pid)
            time.sleep(0.01)
        print(json.dumps({"host": host.pid, "children": children}), flush=True)
    threading.Thread(target=go, daemon=True).start()

REGISTRY.on_start.append(say_pids)

@agent(prompt="a lighthouse", transport="local", model="vega", timeout_ms=600_000)
class Still:
    class Ports:
        Image = Port[File](direction="out", ext=".png")

@workflow(outputs={"Image": File})
def flow():
    s = Still()
    connect(s.Image, "Image")

run(flow, out_dir=out_dir, run_id="r", source_path=source)
"""
)


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_stop_that_lands_late_is_waited_for(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, on_system: str
) -> None:
    """A SIGSTOP stops a process when it next leaves the kernel, which on a
    loaded machine can be long after the signal: the files are read only
    once the download is stopped. Here every stop lands 20 ms late."""
    real_kill = os.kill
    timers: list[threading.Timer] = []

    def stop(proc: subprocess.Popen[bytes]) -> None:
        # Only a process not reaped yet, whose pid is no other's.
        if proc.returncode is None:
            with contextlib.suppress(ProcessLookupError):
                real_kill(proc.pid, signal.SIGSTOP)

    def late_stop(pid: int, sig: int) -> None:
        if sig == signal.SIGSTOP and pid == proc.pid:
            timers.append(threading.Timer(0.02, stop, (proc,)))
            timers[-1].start()
        else:
            real_kill(pid, sig)

    monkeypatch.setattr(host_program.os, "kill", late_stop)
    left: list[str] = []
    for attempt in range(40):
        folder = tmp_path / str(attempt)
        folder.mkdir()
        proc = subprocess.Popen([sys.executable, "-I", "-c", _CHURN, str(folder)])
        try:
            deadline = time.monotonic() + 30
            while len(os.listdir(folder)) < 100 and time.monotonic() < deadline:
                time.sleep(0.005)
            host_program._stop_download(proc, 5.0, str(folder))
        finally:
            for timer in timers:
                timer.join()
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=30)
        left += [p.name for p in folder.glob("*.incomplete")]
    assert left == []


@_READS_OPEN_FILES
@pytest.mark.skipif(sys.platform == "darwin", reason=_NO_PDEATHSIG)
def test_a_download_that_has_not_asked_to_be_continued_is_killed_without_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A download stopped before it has asked its host's end to continue it
    would stay stopped if the host died then: the host kills it without a
    stop. A process of another name has not asked."""
    real_kill = os.kill
    sent: list[int] = []

    def kill(pid: int, sig: int) -> None:
        sent.append(sig)
        real_kill(pid, sig)

    monkeypatch.setattr(host_program.os, "kill", kill)
    proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        host_program._stop_download(proc, 5.0, str(tmp_path))
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGKILL
    assert signal.SIGSTOP not in sent


@_READS_OPEN_FILES
@_SYSTEMS
@pytest.mark.parametrize("reports", [1, 2], ids=["at-its-start", "once-it-runs"])
@pytest.mark.parametrize("killed", ["wfpy", "wfpy-and-host", "while-it-stopped-the-download"])
def test_a_download_ends_with_a_wfpy_killed_outright(
    tmp_path: Path, host_python: str, on_system: str, reports: int, killed: str
) -> None:
    """No one is left to end the host's process group. Killed alone, wfpy
    leaves the host to end by itself, and the host ends its download first.
    Killed with wfpy, the host can end nothing: the download process, which
    watches the host as the host watches wfpy, sees it gone within a second
    and has itself ended, and its partial file removed, by a process it
    starts, which ends with it. At its start, the host may be gone before
    the download process first looks; once it runs, its watch sees it go,
    and stderr has no reader left. Killed between its SIGSTOP of the
    download and its kill, the host leaves the download stopped, unable to
    run its watch: the host's end continues it (PR_SET_PDEATHSIG). macOS has
    no such call, and leaves that download stopped: a limit the proposal
    states."""
    if killed == "while-it-stopped-the-download" and (
        sys.platform == "darwin" or on_system == "macos-on-linux"
    ):
        pytest.skip(_NO_PDEATHSIG)
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path,
        host_python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n',
        download=True,
        WFPY_STUB_DOWNLOAD_S=5,
    )
    script = tmp_path / "killed.py"
    script.write_text(_KILLED)
    proc = subprocess.Popen(
        [sys.executable, str(script), str(tmp_path / "out"), source, str(reports)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        env=_child_env(tmp_path, on_system),
    )
    try:
        pids = json.loads(_line(proc.stdout, "{", 60))
        assert pids["children"], pids
        if killed != "wfpy":
            # Stopped first, the host cannot end its download when wfpy goes.
            os.kill(pids["host"], signal.SIGSTOP)
        if killed == "while-it-stopped-the-download":
            # Where the host's _stop_download leaves it before its kill: it
            # stops a download once the download has its name.
            for child in pids["children"]:
                deadline = time.monotonic() + 30
                while not host_program._continued_at_the_hosts_end(child):
                    assert time.monotonic() < deadline
                    time.sleep(0.01)
                os.kill(child, signal.SIGSTOP)
        proc.kill()
        proc.wait(timeout=30)
        if killed != "wfpy":
            os.kill(pids["host"], signal.SIGKILL)
        # The download alone would take about 45 s more.
        assert _gone_within([pids["host"], *pids["children"]], _HOST_GONE_S)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        for child in pids["children"] if "pids" in locals() else ():
            with contextlib.suppress(OSError):
                os.kill(child, signal.SIGKILL)
        assert proc.stdout is not None
        proc.stdout.close()
    assert _no_whole_weights(tmp_path, "org/vega")
    # The partial file was removed before the download process ended, and what
    # removed it is gone too.
    assert _incomplete(tmp_path, "org/vega") == []
    assert _until_none_in_the_group_of(pids["host"]) == {}


def _until_none_in_the_group_of(host: int, seconds: float = 10) -> dict[int, str]:
    """What still runs in the process group of ``host``, ``seconds`` at most
    after this asks."""
    deadline = time.monotonic() + seconds
    while (left := _in_the_groups_of({host})) and time.monotonic() < deadline:
        time.sleep(0.05)
    return left


#: A host and its download, whose fetch is this script's: the host starts the
#: download as the real one does, and the test kills the host outright. The
#: rest of the download is wfpy's: its request, its watch of the host, its
#: end. ``threads`` threads write and rename small files, as one that fetches
#: many files does, or the download holds one file open (0). ``ends`` is what
#: the download has to end it: the ``process`` wfpy starts, ``none`` (the
#: system can make no process) or one that ``fails`` at once, and says its
#: process group and its environment.
_ITS_HOST_GONE = r"""
import errno, importlib.util, json, os, subprocess, sys, threading, time
program, folder, threads, ends = sys.argv[1:5]
if len(sys.argv) == 5:
    download = subprocess.Popen(
        [*sys.orig_argv, str(os.getpid())], stdin=subprocess.PIPE, start_new_session=False
    )
    request = {"files": ["these"], "cache": folder, "partials": "*.incomplete"}
    download.communicate(json.dumps(request).encode())
    sys.exit("the download ended before its host")

spec = importlib.util.spec_from_file_location("the_host_file", program)
host = importlib.util.module_from_spec(spec)
sys.modules["the_host_file"] = host
spec.loader.exec_module(host)
host.PARENT_POLL_S = 0.05

def churn(k):
    n = 0
    while True:
        path = os.path.join(folder, f"{k}-{n}.incomplete")
        with open(path, "wb") as part:
            part.write(b"x")
            os.rename(path, path[: -len(".incomplete")])
        n = (n + 1) % 250

def fetch(request, progress):
    if ends == "none":
        def none(*args, **kwargs):
            raise BlockingIOError(errno.EAGAIN, "Resource temporarily unavailable")
        subprocess.Popen = none
    elif ends == "fails":
        sys.executable = os.path.join(folder, "fails")
        with open(sys.executable, "w") as script:
            script.write(f"#!/bin/sh\nps -o pgid= -p $$ > '{folder}/group'\n")
            script.write(f"env > '{folder}/environment'\nexit 1\n")
        os.chmod(sys.executable, 0o755)
    held = open(os.path.join(folder, "held.incomplete"), "wb") if threads == "0" else None
    for k in range(int(threads)):
        threading.Thread(target=churn, args=(k,), daemon=True).start()
    while int(threads) and len(os.listdir(folder)) < 100:
        time.sleep(0.002)
    progress({"download": os.getpid()})
    time.sleep(600)

host._fetch_listed = fetch
host._download_main(int(sys.argv[5]))
"""


def _end_a_download_by_its_hosts_death(
    python: str, folder: Path, threads: int, ends: str = "process"
) -> tuple[int, list[str]]:
    """One end of ``_ITS_HOST_GONE``: the host's process group, and the
    partial files left in ``folder``. Every process of it must be gone, and
    what the host's pipe says must have come to its end, which any process
    that held it would put off."""
    host = subprocess.Popen(
        [python, "-I", "-c", _ITS_HOST_GONE, str(host_program.__file__), str(folder)]
        + [str(threads), ends],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    try:
        download = json.loads(_line(host.stdout, "{", 120))["progress"]["download"]
        host.kill()
        host.communicate(timeout=60)
        assert _gone_within([download], host_program.END_FROM_OUTSIDE_S + 10)
        assert _until_none_in_the_group_of(host.pid) == {}
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(host.pid, signal.SIGKILL)
        host.wait(timeout=30)
        assert host.stdout is not None
        host.stdout.close()
    return host.pid, sorted(path.name for path in folder.glob("*.incomplete"))


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_download_whose_host_is_gone_is_ended_whole(tmp_path: Path, host_python: str) -> None:
    """A download that read its own open files and then ended left the file
    that another of its threads opened in between: 227 ends of 240, of eight
    threads that write small files on ext4. It has itself ended from outside
    instead, by what its host would have done: every thread stopped before
    its files are read. Nothing of it is left, that process neither. On
    macOS's ways a thread can still be in its ``open()`` when they are read:
    they are read again after each removal."""
    left = []
    with _on_a_disk(tmp_path) as root:
        for attempt in range(5):
            folder = root / f"end-{attempt}"
            folder.mkdir()
            left += _end_a_download_by_its_hosts_death(host_python, folder, 8)[1]
    assert left == []


def test_a_download_waits_for_the_process_that_ends_it_to_start() -> None:
    """Where ten downloads of eight threads shared one processor, that process
    took more than 10 s to start: 75 of 79 downloads that waited 10 s ended by
    themselves, and 19 left a file. Of 50 that waited 30 s, none."""
    runs = host_program.DOWNLOAD_END_S + host_program.END_LATE_S
    assert host_program.END_FROM_OUTSIDE_S >= runs + 20


@contextlib.contextmanager
def _orphans_come_here() -> Iterator[None]:
    """On Linux, a process whose parent ends is this process's child from
    then on, as it is ``init``'s elsewhere: its end can be waited for."""
    import ctypes

    set_child_subreaper = 36
    prctl = ctypes.CDLL(None, use_errno=True).prctl
    assert prctl(set_child_subreaper, 1, 0, 0, 0) == 0
    try:
        yield
    finally:
        prctl(set_child_subreaper, 0, 0, 0, 0)


@pytest.mark.skipif(not _LINUX_PROC, reason="Linux's way to wait for another's child")
@_SYSTEMS
def test_a_download_whose_host_is_gone_is_killed_and_what_kills_it_ends(
    tmp_path: Path, host_python: str, on_system: str
) -> None:
    """How each process of that end ends, on both systems' ways, whatever the
    disk does: the download by a SIGKILL, not by itself, once its partial file
    is removed; and what killed it by its own exit. The system reaps both, as this
    test does here: there is no third."""
    with _orphans_come_here():
        group, left = _end_a_download_by_its_hosts_death(host_python, tmp_path, 0)
        ended = []
        with contextlib.suppress(ChildProcessError):
            while True:
                ended.append(os.waitstatus_to_exitcode(os.waitpid(-group, 0)[1]))
    assert left == []
    assert sorted(ended) == [-signal.SIGKILL, 0]


@_READS_OPEN_FILES
@pytest.mark.parametrize("ends", ["none", "fails"])
def test_a_download_that_nothing_ends_from_outside_ends_by_itself(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, ends: str
) -> None:
    """Its host gone, and no process to be made, or one that does not do its
    work: the download removes the files it has open, and ends. What it
    starts is in the host's process group, which wfpy ends whole, and is given
    no secret of the person's: neither the variable of a server's token, which
    has any name, nor its value."""
    monkeypatch.setenv("HF_TOKEN", "hf_madeup")
    monkeypatch.setenv("ANY_NAME_AT_ALL", "sk-madeup")
    monkeypatch.setenv("LD_LIBRARY_PATH", str(tmp_path / "libraries"))
    group, left = _end_a_download_by_its_hosts_death(stub_python, tmp_path, 0, ends)
    assert left == []
    if ends == "fails":
        assert int((tmp_path / "group").read_text()) == group
        given = dict(
            line.split("=", 1) for line in (tmp_path / "environment").read_text().splitlines()
        )
        assert given["LD_LIBRARY_PATH"] == str(tmp_path / "libraries")
        # What a shell sets for itself, beside what it was given.
        assert set(given) <= {*host_program.END_DOWNLOAD_ENV, "PWD", "OLDPWD", "SHLVL", "_"}


#: A download whose fetch says how far it is, twice, and goes on.
_SAYS_AND_GOES_ON = """
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("the_host_file", sys.argv[1])
host = importlib.util.module_from_spec(spec)
sys.modules["the_host_file"] = host
spec.loader.exec_module(host)

def fetch(request, progress):
    for step in (1, 2):
        progress({"bytes": step})
    open(os.path.join(request["cache"], "went-on"), "w").close()
    return {"ok": True, "path": None}

host._fetch_listed = fetch
host._download_main(os.getppid())
"""


def test_a_host_that_reads_no_more_is_no_error_of_the_fetch(tmp_path: Path) -> None:
    """Between its host's death and its own end, a download's lines have no
    reader. The error of one was raised inside the fetch, which took it for
    its server's connection, dropped, and asked the server again."""
    reader, writer = os.pipe()
    os.close(reader)
    try:
        download = subprocess.run(
            [sys.executable, "-I", "-c", _SAYS_AND_GOES_ON, str(host_program.__file__)],
            input=json.dumps({"files": ["these"], "cache": str(tmp_path), "partials": "*.x"}),
            stdout=writer, stderr=subprocess.PIPE, text=True, timeout=60,
        )  # fmt: skip
    finally:
        os.close(writer)
    assert (tmp_path / "went-on").exists(), download.stderr
    assert (download.returncode, download.stderr) == (0, "")


#: A download, and the process that ends it, which a disk holds in its work.
_HELD_IN_ITS_END = """
import importlib.util, os, subprocess, sys, time
if len(sys.argv) == 4:
    subprocess.Popen([*sys.orig_argv, "ends"])
    time.sleep(600)
spec = importlib.util.spec_from_file_location("the_host_file", sys.argv[1])
host = importlib.util.module_from_spec(spec)
sys.modules["the_host_file"] = host
spec.loader.exec_module(host)
host.DOWNLOAD_END_S = 0.1
host._stop_download = lambda *held: time.sleep(600)
if sys.argv[3] == "its removal too":
    host._remove_scratch = lambda *held: time.sleep(600)
if sys.argv[3] == "its kill too":
    def waits(self, seconds):
        time.sleep(seconds)
        raise subprocess.TimeoutExpired("the download", seconds)
    host._Starter.wait = waits
folder, scratch = sys.argv[2], sys.argv[2] + "/scratch"
os.mkdir(scratch)
open(folder + "/closed.x", "w").close()
said, says = os.pipe()
os.write(says, ('{"opened": ["%s/closed.x"]}\\n' % folder).encode())
os.dup2(said, 0)
host._end_download_main(os.getppid(), host.PartialFiles(folder, "*.x"), scratch=scratch)
"""


@pytest.mark.parametrize("held", ["its stop", "its kill too", "its removal too"])
def test_what_ends_a_download_from_outside_has_a_bound(tmp_path: Path, held: str) -> None:
    """It may have stopped the download when a disk holds it: past its bound
    it kills the download, which nobody else would continue, and ends. What
    the download had closed goes all the same, and its folder to work in."""
    argv = [str(host_program.__file__), str(tmp_path), held]
    download = subprocess.Popen(
        [sys.executable, "-I", "-c", _HELD_IN_ITS_END, *argv],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    try:
        # The end of the pipe is the end of both.
        said, _ = download.communicate(timeout=60)
        assert (download.returncode, said) == (-signal.SIGKILL, b"")
        assert _until_none_in_the_group_of(download.pid) == {}
        assert os.listdir(tmp_path) == (["scratch"] if held == "its removal too" else [])
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(download.pid, signal.SIGKILL)
        download.wait(timeout=30)


#: A download whose host is gone. The process that it starts to end it is
#: ``argv[2]``, which reads nothing, as one that a disk holds; what it has to
#: say is more than a pipe holds.
_NOBODY_READS = """
import importlib.util, os, sys
spec = importlib.util.spec_from_file_location("the_host_file", sys.argv[1])
host = importlib.util.module_from_spec(spec)
sys.modules["the_host_file"] = host
spec.loader.exec_module(host)
host.__file__, host.END_FROM_OUTSIDE_S = sys.argv[2], 0.3
folder = sys.argv[3]
opened = [f"{folder}/{n}{'long' * 50}.x" for n in range(600)]
for name in opened:
    open(name, "w").close()
held = open(folder + "/held.x", "w")
def say_to(pipe):
    text = "".join(opened).encode()
    try:
        while text:
            text = text[os.write(pipe, text):]
    except BrokenPipeError:
        pass  # its reader is ended
host._end_from_outside([host.PartialFiles(folder, "*.x")], opened, "", say_to)
print("ended", end="", flush=True)
os._exit(0)
"""


def test_a_download_ends_itself_where_nobody_reads_what_it_opened(tmp_path: Path) -> None:
    """Within the bound it has on the process that is to end it, which it then
    ends, and with its files."""
    reads_nothing, folder = tmp_path / "ends.py", tmp_path / "here"
    reads_nothing.write_text("import time; time.sleep(600)")
    folder.mkdir()
    argv = [str(host_program.__file__), str(reads_nothing), str(folder)]
    download = subprocess.Popen(
        [sys.executable, "-I", "-c", _NOBODY_READS, *argv],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, start_new_session=True,
    )  # fmt: skip
    try:
        said, _ = download.communicate(timeout=60)
        assert (download.returncode, said) == (0, b"ended")
        assert _until_none_in_the_group_of(download.pid) == {}
        assert os.listdir(folder) == []
    finally:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(download.pid, signal.SIGKILL)
        download.wait(timeout=30)


def test_what_ends_a_download_from_outside_ends_its_own_starter_only() -> None:
    """A download that ended by itself meanwhile: its pid may be another
    process's by now, which is not stopped nor killed."""
    other = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        starter = host_program._Starter(other.pid)
        assert starter.poll() is not None
        host_program._stop_download(starter, 5.0, "")
        starter.kill()
        assert starter.wait(5.0) == 0
        assert _alive(other.pid) and other.poll() is None
    finally:
        other.kill()
        assert other.wait(timeout=30) == -signal.SIGKILL


# ── `wfpy models` ───────────────────────────────────────────────────────


def _cli(monkeypatch: pytest.MonkeyPatch, *argv: str) -> int:
    from wfpy import cli

    monkeypatch.setattr(sys, "argv", ["wfpy", *argv])
    try:
        cli.main()
    except SystemExit as exc:
        return int(exc.code or 0)
    return 0


def test_models_list_says_each_table_and_its_file(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/vega")
    tables = (
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
        '[models.sketch]\nengine = "fake"\n' + _folder_model(tmp_path, "local")
    )
    source = _project(tmp_path, stub_python, tables)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    names = {row["name"]: row for row in listed["models"]}
    assert set(names) == {"vega", "sketch", "local"}
    connectors_file = str(Path(source).parent / ".wfpy" / "connectors.toml")
    assert names["vega"]["file"] == connectors_file and names["vega"]["download"] is False
    assert listed["hosts"][0]["name"] == "default"
    assert listed["hosts"][0]["python"] == stub_python
    # vega is not in the cache: the check fails.
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    printed = capsys.readouterr().out
    assert "not in the cache" in printed and "a folder, loaded where it is" in printed
    assert "the fake engine downloads nothing" in printed
    assert _events(tmp_path, "download.files") == []


@pytest.mark.parametrize("command", ["list", "pull"])
def test_a_table_written_wrong_is_said_in_one_line(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    command: str,
) -> None:
    """wfpy models says an invalid table as every command says an error: one
    line, and status 1, no traceback."""
    source = _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\ndtype = 16\n')
    monkeypatch.chdir(Path(source).parent)
    args = ("models", "list") if command == "list" else ("models", "pull", "vega")
    assert _cli(monkeypatch, *args) == 1
    captured = capsys.readouterr()
    assert captured.err.startswith("Error: ") and "[models.vega]" in captured.err
    assert "Traceback" not in captured.err and len(captured.err.splitlines()) == 1


def test_models_list_check_says_whether_each_model_would_load(
    tmp_path: Path,
    stub_python: str,
    bare_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """In the cache and loadable; not in the cache; in the cache and refused
    by the check a load runs (weights that are not safetensors, which the
    library's look into the cache finds as it finds any); or not checked,
    since the host cannot start, or cannot run the engine."""
    _publish(tmp_path, "org/vega")
    # A model without safetensors, copied into the cache by hand.
    pickled = _pipeline(_snapshot(tmp_path, "org/pickled"), unet="bin")
    (pickled.parents[1] / "refs").mkdir()
    (pickled.parents[1] / "refs" / "main").write_text(COMMIT)
    tables = (
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
        '[models.nobody]\nmodel = "org/absent"\n'
        '[models.pickled]\nmodel = "org/pickled"\nvariant = "fp16"\n'
        '[models.bare]\nmodel = "org/vega"\nhost = "bare"\n'
        '[models.lost]\nmodel = "org/vega"\nhost = "lost"\n'
    )
    hosts = (
        f"[hosts.bare]\npython = {json.dumps(bare_python)}\n"
        f"[hosts.lost]\npython = {json.dumps(str(tmp_path / 'no-such-python'))}\n"
    )
    source = _project(tmp_path, stub_python, tables, host=hosts)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)["models"]}
    assert {name: (row["state"], row["ready"]) for name, row in rows.items()} == {
        "vega": ("ready", True),
        "nobody": ("not-cached", False),
        "pickled": ("refused", False),
        "bare": ("no-engine", False),
        "lost": ("no-host", False),
    }
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    said = capsys.readouterr().out
    assert "in the cache, and refused: org/pickled: the weights of unet " in said
    assert "not checked: its engine cannot be used: the engine 'diffusers' needs " in said
    # Its Python, where that is older than what the missing libraries take.
    lacks = "runs Python 3.10" if sys.version_info < (3, 11) else "does not have."
    assert re.search(rf"the model host 'bare' {lacks}", said), said
    assert "not checked: its host cannot start: model host 'lost' cannot start" in said
    # wfpy's words, as the fast path says them; never the hub's advice to
    # its caller ("pass 'local_files_only=False'").
    absent = tmp_path / "hf" / "hub" / "models--org--absent"
    assert f"not in the cache: the cache has no folder of it ({absent})" in said, said
    # Only models that would load: the check passes.
    _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n')
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    assert "in the cache\n" in capsys.readouterr().out


@pytest.mark.skipif(
    not (_LINUX_PROC or shutil.which("ps")), reason="finds a process's children: /proc or ps"
)
def test_ctrl_c_during_models_list_check_ends_quietly(tmp_path: Path, stub_python: str) -> None:
    """As a Ctrl-C during a pull: ended by SIGINT, a line, no traceback."""
    _publish(tmp_path, "org/vega")
    # A host that is slow to start: the Ctrl-C comes while wfpy waits for it.
    slow = tmp_path / "slow-python"
    slow.write_text(f'#!/bin/sh\nsleep 5\nexec {stub_python} "$@"\n')
    slow.chmod(0o755)
    source = _project(tmp_path, str(slow), '[models.vega]\nmodel = "org/vega"\n')
    # Python keeps a SIGINT that its parent ignores (a job a script put in
    # the background) ignored: the Ctrl-C of a terminal is the default.
    cli = (
        "import signal; signal.signal(signal.SIGINT, signal.default_int_handler); "
        "from wfpy.cli import main; main()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", cli, "models", "list", "--check"],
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
    assert err.strip() == "interrupted: the check was stopped"
    assert _gone_within(host, 20)


def test_models_pull_downloads_once(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish(tmp_path, "org/vega")
    source = _project(
        tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    printed = capsys.readouterr().out
    cache = tmp_path / "hf" / "hub"
    assert (
        f"downloading vega (org/vega) into the Hugging Face cache of host 'default' ({cache})"
        in printed
    )
    assert re.search(r"vega: pulled: \d+ files, [\d,]+ MB, in ", printed)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    assert "vega: in the cache already" in capsys.readouterr().out
    # One pull: model_index.json, then the snapshot (diffusers' order).
    assert [len(e["files"]) > 1 for e in _events(tmp_path, "download.files")] == [False, True]
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    assert "in the cache" in capsys.readouterr().out


def test_models_pull_of_a_folder_is_refused(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path, "local"))
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "local") == 1
    assert "which a run loads where it is: a folder is not pulled" in capsys.readouterr().err


# ── Video, options, inputs ──────────────────────────────────────────────


def test_a_video_agent_on_an_image_model_is_told_so(tmp_path: Path, stub_python: str) -> None:
    @agent(prompt="waves", transport="local", model="m")
    class Clip:
        class Ports:
            Video = Port[File](direction="out", ext=".gif")

    @workflow(outputs={"Video": File})
    def flow() -> None:
        c = Clip()
        connect(c.Video, "Video")

    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    # The run's check and the load, by one rule.
    said = "This model makes pictures, and the outputs of 'c'"
    with pytest.raises(SettingRefused, match=said) as refused:
        _run(flow, tmp_path, source)
    # By the name of its table, not its folder's.
    assert "Detail: m: StableDiffusionXLPipeline makes images" in str(refused.value)
    folder = tmp_path / "models" / "m"
    with _stub_host(tmp_path, stub_python) as host, pytest.raises(ModelHostError) as err:
        host.request(_load(folder, kind="video"), timeout=60)
    assert err.value.code == "unsupported-pipeline"
    assert "StableDiffusionXLPipeline makes images, not videos (its call takes no num_frames)" in (
        str(err.value)
    )
    # Refused before any weight is read.
    assert _events(tmp_path, "from_pretrained") == []


_HEADS = {
    ".png": b"\x89PNG",
    ".jpg": b"\xff\xd8\xff",
    ".jpeg": b"\xff\xd8\xff",
    ".webp": b"RIFF",
    ".mp4": b"\x00\x00\x00\x18ftypisom",
    ".gif": b"GIF89a",
    ".wav": b"RIFF",
    # The stand-in ffmpeg's heads (engines/diffusers/tests/model_host_stubs/bin/ffmpeg).
    ".flac": b"fLaC",
    ".mp3": b"ID3",
    ".ogg": b"OggS",
}


def test_each_kind_is_as_the_sidecar_s_feature_says_on_the_diffusers_engine(
    tmp_path: Path, stub_python: str
) -> None:
    """A kind said ``available`` is made in each of its extensions (the
    image is saved by the extension, as Pillow does, a video by diffusers'
    writers, a sound by the standard library or the host's ffmpeg). Images,
    videos and sounds are all available in this version."""
    kinds = gen.agent_transports()["transports"]["local"]["kinds"]
    assert {kind: said["status"] for kind, said in kinds.items()} == {
        "image": "available",
        "video": "available",
        "audio": "available",
    }
    from test_generation_sound import FFMPEG, _audio_model

    models = _folder_model(tmp_path) + _video_model(tmp_path, "v") + _audio_model(tmp_path, "a")
    source = _project(tmp_path, stub_python, models, IMAGEIO_FFMPEG_EXE=FFMPEG)
    for kind, said in kinds.items():
        for ext in said["extensions"]:
            model = {"image": "m", "video": "v", "audio": "a"}[kind]
            options = {
                "image": {},
                "video": {"steps": 2, "frames": 5, "size": "64x48"},
                "audio": {"seconds": 1, "steps": 2},
            }[kind]
            made = agent(prompt="{in.Subject}", transport="local", model=model, options=options)(
                type(
                    "Make",
                    (),
                    {
                        "Ports": type(
                            "Ports",
                            (),
                            {
                                "Subject": Port[str](direction="in"),
                                "Image": Port[File](direction="out", ext=ext),
                            },
                        )
                    },
                )
            )
            out_dir = tmp_path / "runs" / ext.lstrip(".")
            assert said["status"] == "available"
            out = run(_flow(made), out_dir=str(out_dir), run_id="r", source_path=source)
            assert Path(out["Image"][0]).read_bytes().startswith(_HEADS[ext]), ext


def test_a_size_the_pipeline_cannot_make_is_bad_options_in_a_run(
    tmp_path: Path, stub_python: str
) -> None:
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator(options={"size": "100x60"})), tmp_path, source)
    assert err.value.code == "bad-options"
    assert str(err.value) == (
        "i: StableDiffusionXLPipeline makes images whose width and height divide by 8, and "
        "size = 100x60 does not: give 96x56 or 104x64. This was the engine 'diffusers' with the "
        "model 'm', on the host 'default'."
    )
    assert not list((tmp_path / "out").rglob("*.png"))


def test_an_input_that_is_not_an_image_is_bad_input(tmp_path: Path, stub_python: str) -> None:
    @agent(prompt="dusk", transport="local", model="m")
    class Restyle:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Image = Port[File](direction="out", ext=".png")

    @workflow(inputs={"Reference": File}, outputs={"Image": File})
    def flow() -> None:
        r = Restyle()
        connect("Reference", r.Reference)
        connect(r.Image, "Image")

    picture = tmp_path / "street.png"
    picture.write_bytes(b"\x00 not an image")
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source, {"Reference": str(picture)})
    assert err.value.code == "bad-input" and "the reference image" in str(err.value)


# ── Each error code, as a run says it ───────────────────────────────────


@pytest.mark.parametrize(
    "code", [c for c in host_program.ERROR_CODES if c not in ("cancelled", "not-cached")]
)
@pytest.mark.parametrize("at", ["load", "generate"])
def test_each_error_code_names_the_agent_the_model_and_the_host(
    tmp_path: Path, code: str, at: str
) -> None:
    source = _plain_project(
        tmp_path, f'[models.m]\nengine = "fake"\nfail = "{code}"\nfail_at = "{at}"\n'
    )
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    assert err.value.code == code
    message = str(err.value)
    assert message.startswith(f"i: the fake engine was told to fail with {code}")
    assert "This was the engine 'fake' with the model 'm', on the host 'default'." in message


def test_not_cached_names_the_three_ways_to_allow_the_download(tmp_path: Path) -> None:
    source = _plain_project(
        tmp_path, '[models.m]\nengine = "fake"\nfail = "not-cached"\nfail_at = "load"\n'
    )
    with pytest.raises(ModelHostError) as err:
        _run(_flow(_illustrator()), tmp_path, source)
    lines = str(err.value).splitlines()
    assert err.value.code == "not-cached"
    assert lines[0].startswith("i: model 'm' (m) is not in the Hugging Face cache")
    assert lines[1].split() == ["Fetch", "it", "first:", "wfpy", "models", "pull", "m"]
    assert lines[2].split()[:6] == ["Or", "let", "this", "run", "download", "it:"]
    assert lines[2].endswith(f"{Path(source).name} --allow-model-download")
    # The user's file, the one that can allow it.
    config = Path(os.environ["XDG_CONFIG_HOME"]) / "wfpy" / "connectors.toml"
    try:
        shown = str(Path("~") / config.relative_to(Path.home()))
    except ValueError:
        shown = str(config)
    assert lines[3].split()[-7:] == ["download", "=", "true", "in", "[models.m]", "of", shown]
    assert lines[4].startswith("The host looked: ")


def _plain_project(tmp_path: Path, toml: str) -> str:
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(toml)
    source = root / "flow.py"
    source.write_text("# the run's source\n")
    return str(source)


# ── The tables ──────────────────────────────────────────────────────────


def _tables(tmp_path: Path, text: str) -> tuple[Path, Path]:
    user_file, ws_file = tmp_path / "user.toml", tmp_path / "ws.toml"
    user_file.write_text("")
    ws_file.write_text(text)
    return user_file, ws_file


def test_the_keys_of_the_diffusers_engine_are_read(tmp_path: Path) -> None:
    from wfpy import connectors

    user, ws = _tables(
        tmp_path,
        "[hosts.gpu]\nthreads = 4\nmemory_mb = 20000\nheadroom_mb = 0\n"
        "load_timeout_s = 60\ncancel_grace_s = 5\nwait_timeout_s = 600\n"
        '[models.m]\nmodel = "org/m"\nhost = "gpu"\nvae_tiling = true\n'
        'token_env = "MY_HF_TOKEN"\n',
    )
    # download counts in the user's file; token_env is read from either, and
    # whose word sends it is tests/test_hub_token.py's.
    user.write_text("[models.m]\ndownload = true\n")
    host = connectors.load_hosts(user=user, workspace=ws)["gpu"]
    assert (host.threads, host.memory_mb, host.headroom_mb) == (4, 20000, 0.0)
    assert host.origin == str(ws)
    # The file of each limit, for the message of a wait past it, and of each
    # memory setting, for the line of a generation past it.
    assert dict(host.limits_where) == {
        key: str(ws)
        for key in (
            "load_timeout_s",
            "cancel_grace_s",
            "wait_timeout_s",
            "memory_mb",
            "headroom_mb",
        )
    }
    model = connectors.load_models(user=user, workspace=ws)["m"]
    assert (model.vae_tiling, model.download, model.token_env) == (True, True, "MY_HF_TOKEN")
    assert model.origin == f"{user}, {ws}"
    default = connectors.HostTable(name="default")
    assert (default.threads, default.memory_mb, default.headroom_mb) == (None, None, 2048.0)


@pytest.mark.parametrize(
    ("text", "said"),
    [
        ("[hosts.gpu]\nthreads = 0\n", "threads must be greater than 0"),
        ('[hosts.gpu]\nthreads = "4"\n', "threads"),
        ("[hosts.gpu]\nmemory_mb = 0\n", "memory_mb must be greater than 0"),
        ("[hosts.gpu]\nheadroom_mb = -1\n", "headroom_mb must be 0 or more"),
        ('[models.m]\nvae_tiling = "yes"\n', "vae_tiling"),
        ('[models.m]\ndownload = "yes"\n', "download"),
        ('[models.m]\ntoken_env = "hf_abc def"\n', "token_env names the environment variable"),
        ('[models.m]\nengine = "fake"\ndownload = true\n', "the fake engine downloads nothing"),
        ('[models.m]\nengine = "fake"\ntoken_env = "T"\n', "the fake engine downloads nothing"),
    ],
)
def test_a_wrong_value_of_those_keys_is_refused(tmp_path: Path, text: str, said: str) -> None:
    from wfpy import connectors

    user, ws = _tables(tmp_path, text)
    with pytest.raises(ValueError, match=re.escape(said)) as err:
        connectors.load_hosts(user=user, workspace=ws)
        connectors.load_models(user=user, workspace=ws)
    assert str(ws) in str(err.value)


def test_a_project_may_not_allow_itself_a_download(tmp_path: Path) -> None:
    """download is the permission of whoever owns the machine: a workspace's
    file that gives it is refused, with the three ways that are theirs."""
    from wfpy import connectors

    user, ws = _tables(tmp_path, '[models.vega]\nmodel = "org/vega"\ndownload = true\n')
    with pytest.raises(ValueError) as err:
        connectors.load_models(user=user, workspace=ws)
    message = str(err.value)
    assert message.startswith(f"{ws}: [models.vega]: download = true is read from the user's ")
    assert f"connectors file only ({user}), since a project may not allow itself a download" in (
        message
    )
    assert "download = true in [models.vega] of the user's connectors file" in message
    assert "wfpy run --allow-model-download" in message
    assert "wfpy models pull vega" in message
    # The same key in the user's file, under the workspace's table, counts.
    user.write_text("[models.vega]\ndownload = true\n")
    ws.write_text('[models.vega]\nmodel = "org/vega"\n')
    assert connectors.load_models(user=user, workspace=ws)["vega"].download is True


def test_a_project_may_deny_itself_a_download(tmp_path: Path) -> None:
    """download = false in a workspace's file restricts the project, and wins
    over the user's true, as a workspace's value does for every key."""
    from wfpy import connectors

    user, ws = _tables(tmp_path, '[models.vega]\nmodel = "org/vega"\ndownload = false\n')
    assert connectors.load_models(user=user, workspace=ws)["vega"].download is False
    user.write_text("[models.vega]\ndownload = true\n")
    assert connectors.load_models(user=user, workspace=ws)["vega"].download is False


def _checkout(tmp_path: Path) -> Path:
    """A project with a workspace file, and a workflow in it."""
    root = tmp_path / "checkout"
    (root / ".wfpy").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text('[models.vega]\nmodel = "org/vega"\n')
    (root / "flow.py").write_text("")
    return root


@pytest.mark.parametrize("how", ["inside", "linked"])
def test_a_user_file_inside_the_project_allows_no_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, how: str
) -> None:
    """A user's connectors file that is the project's (its folder inside the
    checkout, or a link to a file there) would let a project allow itself a
    download: its download = true is refused, saying why."""
    from wfpy import connectors

    root = _checkout(tmp_path)
    if how == "inside":
        config = root / "config"
        (config / "wfpy").mkdir(parents=True)
        (config / "wfpy" / "connectors.toml").write_text("[models.vega]\ndownload = true\n")
    else:
        (root / "user.toml").write_text("[models.vega]\ndownload = true\n")
        config = tmp_path / "linked"
        (config / "wfpy").mkdir(parents=True)
        (config / "wfpy" / "connectors.toml").symlink_to(root / "user.toml")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(config))
    with pytest.raises(ValueError) as err:
        connectors.load_models(root / "flow.py")
    message = str(err.value)
    assert message.startswith(f"{config / 'wfpy' / 'connectors.toml'}: [models.vega]: the user's ")
    assert f"connectors file is inside the project at {root}, where a project's own file" in (
        message
    )
    assert "download = true does not count" in message
    assert "wfpy run --allow-model-download" in message
    # The same file outside the project counts.
    outside = tmp_path / "outside"
    (outside / "wfpy").mkdir(parents=True)
    (outside / "wfpy" / "connectors.toml").write_text("[models.vega]\ndownload = true\n")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(outside))
    assert connectors.load_models(root / "flow.py")["vega"].download is True


@pytest.mark.parametrize("marked_by", [".wfpy", ".git", "pyproject.toml"])
def test_a_home_folder_that_is_the_project_allows_no_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, marked_by: str
) -> None:
    """Where the home folder is the run's project root (a container, a CI
    job), the user's ~/.config/wfpy/connectors.toml is a file of the
    project, whether or not the project has a .wfpy folder: its download =
    true is refused, and the message names the two other ways."""
    from wfpy import connectors

    home = tmp_path / "checkout"
    (home / ".config" / "wfpy").mkdir(parents=True)
    grant = '[models.vega]\nmodel = "org/vega"\ndownload = true\n'
    (home / ".config" / "wfpy" / "connectors.toml").write_text(grant)
    if marked_by == ".wfpy":
        (home / ".git").mkdir()
        (home / ".wfpy").mkdir()
        (home / ".wfpy" / "connectors.toml").write_text("")
    elif marked_by == ".git":
        (home / ".git").mkdir()
    else:
        (home / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (home / "flow.py").write_text("")
    # ~/.config, named as the tests name a user's folder (conftest.py).
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("XDG_CONFIG_HOME", str(home / ".config"))
    assert connectors.user_file() == home / ".config" / "wfpy" / "connectors.toml"
    with pytest.raises(ValueError) as err:
        connectors.load_models(home / "flow.py")
    message = str(err.value)
    assert f"connectors file is inside the project at {home}, where" in message
    assert "wfpy run --allow-model-download" in message
    assert "wfpy models pull vega" in message
    assert "download = true in [models.vega] of the user's connectors file" not in message


def test_a_relative_xdg_config_home_is_ignored(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The XDG specification ignores a relative XDG_CONFIG_HOME: it would name
    a folder of wherever wfpy runs, a project's included."""
    from wfpy import connectors

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("XDG_CONFIG_HOME", "config")
    assert connectors.user_file() == tmp_path / "home" / ".config" / "wfpy" / "connectors.toml"
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "xdg"))
    assert connectors.user_file() == tmp_path / "xdg" / "wfpy" / "connectors.toml"


@pytest.mark.parametrize(
    ("field", "value", "said"),
    [
        ("threads", 0, "threads is a count of 1 or more"),
        ("memory_mb", 0, "memoryMb is a number of 1 or more"),
        ("headroom_mb", -1, "headroomMb is a number of 0 or more"),
    ],
)
def test_the_hello_checks_the_host_settings(field: str, value: Any, said: str) -> None:
    spec = HostSpec(name=f"bad-{field}", python=sys.executable, **{field: value})
    REGISTRY.run_started()
    try:
        with pytest.raises(Exception, match=said):
            REGISTRY.host_for(spec)
    finally:
        REGISTRY.run_finished()


# ── LoRAs ───────────────────────────────────────────────────────────────


def _lora(
    path: Path,
    *,
    layers: int = 16,
    features: int = 640,
    rank: int = 128,
    prefix: str = "lora_unet_",
    first: int = 0,
) -> Path:
    """A LoRA in kohya's form, as VegaRT is: for each layer a down and an up
    matrix and an alpha, in float32. The stand-in reads its header: the keys
    a UNet takes, and the down matrices' second side against the UNet's 640.
    Its layers are the UNet's from ``first`` on; the UNet has 64."""
    header: dict[str, Any] = {}
    at = 0
    for index in range(first, first + layers):
        layer = f"{prefix}down_blocks_1_attentions_0_proj_{index}"
        for key, shape in (
            (f"{layer}.lora_down.weight", [rank, features]),
            (f"{layer}.lora_up.weight", [features, rank]),
            (f"{layer}.alpha", []),
        ):
            size = 4 * (shape[0] * shape[1] if shape else 1)
            header[key] = {"dtype": "F32", "shape": shape, "data_offsets": [at, at + size]}
            at += size
    data = json.dumps(header).encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(struct.pack("<Q", len(data)) + data + b"\0" * 64)
    return path


#: The memory of ``_lora``'s default on the device, in float16: 16 layers of
#: two matrices of 128 by 640, and an alpha, at 2 bytes an element.
LORA_MB = (16 * (2 * 128 * 640 + 1) * 2) // MIB


def _lora_table(name: str, path: Path, extra: str = "") -> str:
    return f"[loras.{name}]\nmodel = {json.dumps(str(path))}\n{extra}\n"


def _loras(tmp_path: Path) -> list[dict[str, float]]:
    """The adapters each call ran with, by their names in the model."""
    return [call["loras"] for call in _events(tmp_path, "pipe.call")]


def test_a_lora_is_loaded_once_and_on_only_for_the_calls_of_its_agent(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Two agents on one model, one with a LoRA: one load of the model, one
    of the adapter, which is on at its weight for the one agent's calls and
    off for the other's, in the order they fire."""
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path) + _lora_table("style", lora.parent)
    )
    styled = _illustrator(options={"steps": 2, "loras": {"style": 0.75}})
    plain = _illustrator(options={"steps": 2})
    Subjects = _subjects("a lighthouse", "a harbour")

    @workflow(outputs={"Image": File, "Other": File})
    def flow() -> None:
        s, i, j = Subjects(), styled(), plain()
        connect(s.Out, i.Subject)
        connect(s.Out, j.Subject)
        connect(i.Image, "Image")
        connect(j.Image, "Other")

    out = _run(flow, tmp_path, source)
    assert len(_events(tmp_path, "from_pretrained")) == 1
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    assert loaded["folder"] == str(lora.parent) and loaded["weight_name"] == lora.name
    assert loaded["use_safetensors"] is True and loaded["local_files_only"] is True
    adapter = loaded["adapter"]
    assert adapter.startswith("wfpy_") and "." not in adapter
    calls = _loras(tmp_path)
    assert sorted(calls, key=len) == [{}, {}, {adapter: 0.75}, {adapter: 0.75}]
    # Turned off after each call that ran with it.
    kinds = [e["event"] for e in _log(tmp_path) if e["event"].startswith(("pipe.", "from_"))]
    for at, kind in enumerate(kinds):
        if kind == "pipe.call" and kinds[at - 1] == "pipe.enable_lora":
            assert "pipe.disable_lora" in kinds[at + 1 :]
    for path in out["Image"]:
        facts = _png_text(path)
        assert facts["loras"] == [{"name": "style", "model": str(lora.parent), "weight": 0.75}]
    for path in out["Other"]:
        assert "loras" not in _png_text(path)
    printed = capsys.readouterr().out
    assert printed.count("loaded LoRA style into m in") == 1
    assert f"({LORA_MB:,} MB)" in printed


def test_a_lora_loaded_through_one_form_serves_the_others(tmp_path: Path, stub_python: str) -> None:
    """Image to image is made from the loaded pipeline (``from_pipe``), with
    its UNet: an adapter loaded through text to image is in it, and is not
    loaded again; a form's call without it runs without it."""
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    styled = _illustrator(options={"steps": 2, "loras": {"style": 1}})
    restyled = _restyle({"strength": 0.5, "steps": 4, "loras": {"style": 0.5}})
    plain = _restyle({"strength": 0.5, "steps": 4})

    @workflow(inputs={"Reference": File}, outputs={"Image": File, "Other": File, "Third": File})
    def flow() -> None:
        s, i, r, p = _subjects("a lighthouse")(), styled(), restyled(), plain()
        connect(s.Out, i.Subject)
        connect("Reference", r.Reference)
        connect("Reference", p.Reference)
        connect(i.Image, "Image")
        connect(r.Image, "Other")
        connect(p.Image, "Third")

    source = _project(tmp_path, stub_python, _folder_model(tmp_path) + _lora_table("style", lora))
    out = _run(flow, tmp_path, source, {"Reference": _picture(tmp_path, "street", 64, 64)})
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    adapter = loaded["adapter"]
    ran = {(c["pipeline"], tuple(c["loras"].items())) for c in _events(tmp_path, "pipe.call")}
    assert ran == {
        ("StableDiffusionXLPipeline", ((adapter, 1.0),)),
        ("StableDiffusionXLImg2ImgPipeline", ((adapter, 0.5),)),
        ("StableDiffusionXLImg2ImgPipeline", ()),
    }
    assert _png_text(out["Other"][0])["loras"][0]["weight"] == 0.5


def _lora_request(
    tmp_path: Path, folder: Path, lora: Path, steps: int = 2, **lora_fields: Any
) -> dict[str, Any]:
    request = _generate(tmp_path, folder, steps)
    request["loras"] = [{"name": "style", "model": str(lora), "weight": 1.0, **lora_fields}]
    return request


@pytest.mark.parametrize("how", ["shapes", "keys"])
def test_a_lora_of_another_model_is_refused_and_the_model_kept(
    tmp_path: Path, stub_python: str, how: str
) -> None:
    """A LoRA whose matrices are of other sides fails inside the library's
    load, which takes the adapter out again; one with no key of the model's
    parts loads into nothing. Both are refused naming the LoRA and the
    model, and the model generates without it, not loaded again."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(
        tmp_path / "loras" / "other.safetensors",
        **({"features": 320} if how == "shapes" else {"prefix": "lora_transformer_"}),
    )
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "lora-mismatch" and err.value.lora == "style"
    message = str(err.value)
    assert message.startswith(
        "LoRA 'style' does not fit model 'm' (StableDiffusionXLPipeline): "
    )
    if how == "shapes":
        assert "diffusers refused it with RuntimeError: Error(s) in loading state_dict" in message
    else:
        assert (
            "it (diffusers found no key of its UNet2DConditionModel or CLIPTextModel or "
            "CLIPTextModelWithProjection), so it is a LoRA of another kind of model" in message
        )
    assert message.endswith("The model is kept, without the LoRA")
    assert len(_events(tmp_path, "from_pretrained")) == 1
    assert _loras(tmp_path) == [{}]


def test_a_cancel_or_a_refusal_with_a_lora_leaves_the_next_call_without_it(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STEP_S=0.05) as host:
        host.request(_load(folder), timeout=60)
        rid = host.submit(_lora_request(tmp_path, folder, lora, 100_000))
        assert host.wait_for_event("step", 2, timeout=60)
        host.cancel(rid)
        with pytest.raises(ModelHostError) as stopped:
            host.wait(rid, 30)
        host.forget(rid)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
        refused = _lora_request(tmp_path, folder, lora)
        refused["options"].update(size="100x60")
        with pytest.raises(ModelHostError) as bad:
            host.request(refused, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
        again = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
    assert stopped.value.code == "cancelled" and bad.value.code == "bad-options"
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    adapter = loaded["adapter"]
    assert _loras(tmp_path) == [{adapter: 1.0}, {}, {}, {adapter: 1.0}]
    assert "adaptersLoaded" not in again


def test_a_host_without_peft_says_so_only_for_a_lora(tmp_path: Path, no_peft_python: str) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, no_peft_python) as host:
        host.request(_load(folder), timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "engine-missing"
    assert "diffusers loads a LoRA through peft, which is not installed" in str(err.value)
    assert _events(tmp_path, "pipe.load_lora") == []


def test_a_lora_counts_in_the_budget_and_goes_with_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    """One of a model kept off the device, as that model, takes no room of it."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=40)
    big = _lora(tmp_path / "loras" / "big.safetensors", layers=200)
    small = _lora(tmp_path / "loras" / "small.safetensors")
    with _stub_host(tmp_path, stub_python, {"memory_mb": 100}, WFPY_STUB_WEIGHTS_MB=60) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, big), timeout=60)
        reply = host.request(_lora_request(tmp_path, folder, small), timeout=60)
    with _stub_host(tmp_path, stub_python, {"memory_mb": LORA_MB - 1}) as host:
        # Its weights are said, though it takes no room on the device for them.
        assert host.request(_load(folder, offload="model"), timeout=60)["weightsMb"] == 42
        assert host.request(_lora_request(tmp_path, folder, small), timeout=60)["adaptersLoaded"]
    assert err.value.code == "no-memory"
    assert "loading LoRA 'style' into 'm' needs about" in str(err.value)
    assert str(err.value).endswith(
        "Remove the LoRA from options['loras'], or give the host more memory."
    )
    assert reply["adaptersLoaded"] == [
        {"name": "style", "loadMs": reply["adaptersLoaded"][0]["loadMs"], "weightsMb": LORA_MB}
    ]


def test_a_lora_that_runs_out_of_memory_releases_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    """What the library left in the model is not known: it is not used again."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=40)
    lora = _lora(tmp_path / "loras" / "big.safetensors", layers=200)
    full = {"WFPY_STUB_FREE_MB": 100, "WFPY_STUB_FULL_DEVICE": 1, "WFPY_STUB_WEIGHTS_MB": 60}
    with _stub_host(tmp_path, stub_python, {"memory_mb": 100000}, **full) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        (built,) = _events(tmp_path, "from_pretrained")
        assert _gone_within([built["pid"]], 15)
    assert (err.value.code, err.value.lora, err.value.released) == ("out-of-memory", "style", True)
    assert "ran out of memory loading a LoRA into 'm'" in str(err.value)


def test_a_pipeline_that_makes_too_few_pictures_leaves_none(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    request = _generate(tmp_path, folder, 2)
    request["outputs"].append({**request["outputs"][0], "path": str(tmp_path / "b.png")})
    with _stub_host(tmp_path, stub_python, WFPY_STUB_IMAGES_AT_MOST=1) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="made 1 images for 2 outputs") as err:
            host.request(request, timeout=60)
    assert err.value.code == "failed" and not list(tmp_path.glob("**/*.png"))


def test_a_folder_of_several_loras_needs_its_weight_name(tmp_path: Path, stub_python: str) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    loras = tmp_path / "loras"
    _lora(loras / "a.safetensors")
    _lora(loras / "b.safetensors")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, loras), timeout=60)
        host.request(_lora_request(tmp_path, folder, loras, weightName="b.safetensors"), timeout=60)
    assert err.value.code == "bad-options"
    assert "has 2 .safetensors files at its top (a.safetensors, b.safetensors)" in str(err.value)
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    assert loaded["weight_name"] == "b.safetensors"


def _publish_lora(tmp_path: Path, repo: str) -> None:
    """A LoRA on the stand-in hub, with a file the download leaves."""
    root = tmp_path / "hub" / repo.replace("/", "--")
    _lora(root / "files" / "pytorch_lora_weights.safetensors")
    (root / "files" / "README.md").write_text("a LoRA\n")
    (root / "files" / "extra" / "other.safetensors").parent.mkdir(parents=True)
    _lora(root / "files" / "extra" / "other.safetensors")
    (root / "commit").write_text(COMMIT)


def test_a_lora_not_in_the_cache_is_not_downloaded_without_leave(
    tmp_path: Path, stub_python: str
) -> None:
    _publish_lora(tmp_path, "org/style")
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n'
    )
    from wfpy._models_needed import ModelsMissing

    with pytest.raises(ModelsMissing) as refused:
        _run(_flow(_illustrator(options={"loras": {"style": 1}})), tmp_path, source)
    said = "  The LoRA 'style' (org/style) is not on this machine. Agent 'i' needs it."
    assert said in str(refused.value)
    with pytest.raises(ModelHostError) as err:
        flow = _flow(_illustrator(options={"loras": {"style": 1}}))
        _run(flow, tmp_path, source, allow_missing_models=True)
    assert err.value.code == "not-cached" and err.value.lora == "style"
    message = str(err.value)
    assert "LoRA 'style' (org/style) is not in the Hugging Face cache of host 'default'" in message
    absent = tmp_path / "hf" / "hub" / "models--org--style"
    assert f"): the cache has no folder of it ({absent})" in message
    assert "wfpy models pull --lora style" in message
    assert "download = true in [loras.style] of" in message
    fields = fields_of(err.value)
    assert fields["lora"] == {"name": "style", "id": "org/style"}
    assert (fields["store"], fields["command"]) == ("hub", "wfpy models pull --lora style")
    # As `wfpy models needed --json` gives it, after the model's own row, a folder.
    assert [None, fields["pull"]] == _pulls_needed(flow, source)
    assert _events(tmp_path, "download.files") == []
    assert _events(tmp_path, "pipe.call") == []


def test_a_lora_whose_repository_is_here_without_its_file_is_said_once(
    tmp_path: Path, stub_python: str
) -> None:
    """The cache has the repository, for another of its files: that this one
    is not in the cache is all there is to say, and is said once."""
    cache = tmp_path / "hf" / "hub"
    repo = cache / "models--org--style"
    (repo / "snapshots" / COMMIT).mkdir(parents=True)
    (repo / "refs").mkdir()
    (repo / "refs" / "main").write_text(COMMIT)
    table = '[loras.style]\nmodel = "org/style"\nweight_name = "ink.safetensors"\n'
    source = _project(tmp_path, stub_python, _folder_model(tmp_path) + table)
    flow = _flow(_illustrator(options={"loras": {"style": 1}}))
    with pytest.raises(ModelHostError) as err:
        _run(flow, tmp_path, source, allow_missing_models=True)
    message = str(err.value)
    assert err.value.code == "not-cached" and message.count("not in the") == 1, message
    assert f"is not in the Hugging Face cache of host 'default' ({cache})" in message


def test_a_lora_is_downloaded_with_leave_then_read_from_the_cache(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    _publish_lora(tmp_path, "org/style")
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n'
    )
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[loras.style]\ndownload = true\n")
    flow = _flow(_illustrator(options={"steps": 2, "loras": {"style": 1}}))
    out = _run(flow, tmp_path, source)
    (fetched,) = _events(tmp_path, "download.files")
    # Its .safetensors files at the top only, and nothing of the folder below.
    assert fetched == {
        **fetched,
        "model": "org/style",
        "files": ["pytorch_lora_weights.safetensors"],
    }
    # The hub is asked what it will fetch (its dry run), then fetches it: no
    # token either time.
    asked = [e for e in _events(tmp_path, "hub.snapshot") if not e["local_files_only"]]
    assert [e["dry_run"] for e in asked] == [True, False]
    assert all(e["token"] is False for e in asked)
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    assert loaded["folder"] == str(_snapshot(tmp_path, "org/style"))
    assert _png_text(out["Image"][0])["loras"] == [
        {"name": "style", "model": "org/style", "weight": 1}
    ]
    printed = capsys.readouterr().out
    assert (
        "downloading LoRA style (org/style) into the Hugging Face cache of host 'default'"
        in printed
    )
    # The next run, without leave, reads the cache and downloads nothing.
    user.write_text("")
    run(flow, out_dir=str(tmp_path / "second"), run_id="r2", source_path=source)
    assert len(_events(tmp_path, "download.files")) == 1
    assert len(_events(tmp_path, "pipe.call")) == 2


def test_models_pull_fetches_a_lora_and_list_shows_it(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish_lora(tmp_path, "org/style")
    weight = "pytorch_lora_weights.safetensors"
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path) + f'[loras.style]\nmodel = "org/style"\nweight_name = "{weight}"\n',
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    printed = capsys.readouterr().out
    assert f"style            no        org/style, {weight}" in printed
    assert _cli(monkeypatch, "models", "pull", "style") == 0
    printed = capsys.readouterr().out
    assert (
        "downloading LoRA style (org/style) into the Hugging Face cache of host 'default'"
        in printed
    )
    assert "style: pulled: 1 files" in printed
    (fetched,) = _events(tmp_path, "download.files")
    assert fetched["files"] == [weight]
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    (row,) = listed["loras"]
    assert row == {**row, "name": "style", "model": "org/style", "weightName": weight}
    assert row["ready"] is True and row["file"].endswith(".wfpy/connectors.toml")
    # Pulled again: in the cache already.
    assert _cli(monkeypatch, "models", "pull", "--lora", "style") == 0
    assert "style: in the cache already" in capsys.readouterr().out
    assert len(_events(tmp_path, "download.files")) == 1


def test_a_lora_name_of_no_table_folder_or_hub_id_is_refused_at_the_firing(
    tmp_path: Path, stub_python: str
) -> None:
    source = _project(
        tmp_path, stub_python, _folder_model(tmp_path) + _lora_table("style", tmp_path)
    )
    with pytest.raises(ValueError) as err:
        _run(_flow(_illustrator(options={"loras": {"stlye": 1}})), tmp_path, source)
    message = str(err.value)
    assert "options['loras'] names 'stlye', which is no [loras.*] table of the run's" in message
    assert "(they declare style)" in message
    assert _events(tmp_path, "pipe.call") == []


def test_a_load_that_may_download_only_a_lora_marks_its_host(
    tmp_path: Path, stub_python: str
) -> None:
    """The end of a host's group removes the partial files of its downloads
    only for a host that was sent a request that may download: a load whose
    model may not, and whose LoRA may, is one."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    allowed = {"name": "style", "model": str(lora), "download": True}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder, loras=[{**allowed, "download": False}]), timeout=60)
        before = host._may_download
        host.request(_load(folder, loras=[allowed]), timeout=60)
        after = host._may_download
    assert (before, after) == (False, True)


# ── A LoRA file named twice; a LoRA the model takes in part ──


def test_one_lora_file_under_two_names_is_refused_before_any_load(
    tmp_path: Path, stub_python: str
) -> None:
    """Two names of one call that are one file, by its path or by a link to
    it, would be one adapter, which diffusers gives the last weight twice:
    refused naming both names and the file, before any load or call."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    link = tmp_path / "elsewhere" / "linked.safetensors"
    link.parent.mkdir()
    link.symlink_to(lora)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        errors = []
        for second in (lora, link):
            request = _generate(tmp_path, folder, 2)
            request["loras"] = [
                {"name": "style", "model": str(lora), "weight": 1.0},
                {"name": "again", "model": str(second), "weight": 0.0},
            ]
            with pytest.raises(ModelHostError) as err:
                host.request(request, timeout=60)
            errors.append(err.value)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    for error, second in zip(errors, (lora, link)):
        assert error.code == "bad-options" and error.lora == "again"
        message = str(error)
        assert message.startswith(
            f"options['loras'] names one LoRA file twice: 'style' ({lora}) and 'again' "
            f"({second}) are both "
        )
        assert str(lora) in message and "name it once" in message
    assert _events(tmp_path, "pipe.load_lora") == []
    assert _loras(tmp_path) == [{}]


def test_two_agents_naming_one_file_by_two_names_share_its_adapter(
    tmp_path: Path, stub_python: str
) -> None:
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path) + _lora_table("style", lora) + _lora_table("same", lora.parent),
    )
    one = _illustrator(options={"steps": 2, "loras": {"style": 1}})
    two = _illustrator(options={"steps": 2, "loras": {"same": 0.5}})

    @workflow(outputs={"Image": File, "Other": File})
    def flow() -> None:
        s, i, j = _subjects("a lighthouse")(), one(), two()
        connect(s.Out, i.Subject)
        connect(s.Out, j.Subject)
        connect(i.Image, "Image")
        connect(j.Image, "Other")

    _run(flow, tmp_path, source)
    (loaded,) = _events(tmp_path, "pipe.load_lora")
    adapter = loaded["adapter"]
    assert sorted(_loras(tmp_path), key=lambda ran: ran[adapter]) == [
        {adapter: 0.5},
        {adapter: 1.0},
    ]


def test_a_lora_the_model_takes_in_part_is_refused_and_taken_out(
    tmp_path: Path, stub_python: str
) -> None:
    """A LoRA of another model of the family: diffusers loads the layers the
    model has and only warns of the others. Refused with the counts, the
    half-loaded adapter deleted, the model kept, and the next call plain; a
    LoRA all of whose layers are in the model is taken."""
    folder = _pipeline(tmp_path / "models" / "m")
    part = _lora(tmp_path / "loras" / "part" / "part.safetensors", first=56)
    whole = _lora(tmp_path / "loras" / "whole" / "whole.safetensors", first=48)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, part), timeout=60)
        assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        host.request(_generate(tmp_path, folder, 2), timeout=60)
        # Not recorded as loaded: named again, it is loaded again, and refused.
        with pytest.raises(ModelHostError):
            host.request(_lora_request(tmp_path, folder, part), timeout=60)
        host.request(_lora_request(tmp_path, folder, whole), timeout=60)
        # The one loaded before stays off for the calls that do not name it.
        with pytest.raises(ModelHostError):
            host.request(_lora_request(tmp_path, folder, part), timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "lora-mismatch" and err.value.lora == "style"
    assert str(err.value) == (
        "LoRA 'style' does not fit model 'm' (StableDiffusionXLPipeline) whole: 8 of "
        "the 16 layers it has weights for are in the model, and diffusers found no place for "
        "the weights of 8, so it would act in part; it is a LoRA of another model. The LoRA is "
        f"{part}. The model is kept, without the LoRA"
    )
    loads = _events(tmp_path, "pipe.load_lora")
    folders = [str(lora.parent) for lora in (part, part, whole, part)]
    assert [event["folder"] for event in loads] == folders
    deleted = [event["names"] for event in _events(tmp_path, "pipe.delete_adapters")]
    assert deleted == [[loads[0]["adapter"]]] * 3
    assert _loras(tmp_path) == [{}, {loads[2]["adapter"]: 1.0}, {}]
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_lora_none_of_whose_layers_is_in_the_model_says_so_without_the_list(
    tmp_path: Path, stub_python: str
) -> None:
    """peft refuses a file none of whose layers the model has, with every
    layer's name in its message; the refusal counts them instead."""
    folder = _pipeline(tmp_path / "models" / "m")
    other = _lora(tmp_path / "loras" / "other.safetensors", first=100)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, other), timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "lora-mismatch"
    assert str(err.value) == (
        "LoRA 'style' does not fit model 'm' (StableDiffusionXLPipeline): none of "
        "the 16 layers it has weights for is in the model (peft's NoMatchingPeftModuleError), "
        f"so it is a LoRA of another kind of model. The LoRA is {other}. The model is kept, "
        "without the LoRA"
    )
    assert _loras(tmp_path) == [{}]


def test_a_shape_refusal_keeps_the_line_that_names_the_sizes(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "other.safetensors", features=320)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
    assert (
        "diffusers refused it with RuntimeError: Error(s) in loading state_dict for "
        "UNet2DConditionModel: size mismatch for lora_unet_down_blocks_1_attentions_0_proj_0"
        ".lora_down.weight: copying a param with shape torch.Size([128, 320]) from checkpoint, "
        "the shape in current model is torch.Size([128, 640]). The LoRA is "
    ) in str(err.value)


def test_a_loras_first_load_is_its_own_time_and_said_before_the_picture(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The call's time leaves out the adapter's first load, which the reply
    and the run say on their own, before the line of the picture."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_LORA_LOAD_S=1.5) as host:
        host.request(_load(folder), timeout=60)
        first = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        again = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
    (made,) = first["adaptersLoaded"]
    assert made["loadMs"] >= 1500
    assert first["inferenceMs"] < 1500 and again["inferenceMs"] < 1500
    source = _project(tmp_path, stub_python, _folder_model(tmp_path) + _lora_table("style", lora))
    _run(_flow(_illustrator(options={"steps": 2, "loras": {"style": 1}})), tmp_path, source)
    lines = [line for line in capsys.readouterr().out.splitlines() if "[wfpy][agent]" in line]
    said = [at for at, line in enumerate(lines) if "loaded LoRA style into m in" in line]
    made_at = [at for at, line in enumerate(lines) if " generated Image: " in line]
    assert len(said) == 1 and made_at and said[0] < made_at[0]


def test_a_lora_of_an_offloaded_model_is_no_weight_on_the_device(
    tmp_path: Path, stub_python: str
) -> None:
    """The host counts nothing of the model there, and of its LoRA nothing
    either: releasing it would give no room."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    load = _load(folder, offload="model")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(load, timeout=60)
        made = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        (model,) = host.request({"op": "estimate", "models": [load]}, timeout=60)["models"]
    assert made["adaptersLoaded"][0]["weightsMb"] == LORA_MB
    assert (model["loaded"], model["weightsMb"]) == (True, 0)


def test_a_loras_adapter_counts_in_its_models_weights(tmp_path: Path, stub_python: str) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python, {"memory_mb": 10_000}) as host:
        host.request(_load(folder), timeout=60)
        before = host.request(_generate(tmp_path, folder, 2), timeout=60)["peakMb"]
        host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        after = host.request(_generate(tmp_path, folder, 2), timeout=60)["peakMb"]
    assert after - before == LORA_MB


def test_a_loras_first_load_is_not_in_its_generations_figure(
    tmp_path: Path, stub_python: str
) -> None:
    """The generation that loads a LoRA adds what the next one adds: the
    LoRA's weights are the model's."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        first = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        second = host.request(_lora_request(tmp_path, folder, lora), timeout=60)
    assert first["adaptersLoaded"] and "adaptersLoaded" not in second
    assert first["peakMb"] == second["peakMb"]


def test_release_forgets_the_models_adapters() -> None:
    """A released model's pipelines and adapters go together: an adapter
    left recorded would be taken as loaded into the pipeline made again."""
    model = types.SimpleNamespace(pipelines={"text-to-image": object()}, adapters={"wfpy_x": {}})
    driver.release(model, None)
    assert model.pipelines == {} and model.adapters == {}


def test_lcm_is_refused_on_a_scheduler_that_does_not_list_eulers(
    tmp_path: Path, stub_python: str
) -> None:
    """lcm is taken where the model's scheduler lists Euler's (the discrete
    diffusion models'); Playground's EDM scheduler lists none, and is not of
    flow matching."""
    folder = _pipeline(
        tmp_path / "models" / "m", extra={"scheduler": ["diffusers", "EDMEulerScheduler"]}
    )
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        request = _generate(tmp_path, folder, 2)
        request["options"]["sampler"] = "lcm"
        with pytest.raises(ModelHostError) as err:
            host.request(request, timeout=60)
    assert err.value.code == "bad-options"
    assert str(err.value) == (
        "StableDiffusionXLPipeline runs EDMEulerScheduler, and sampler 'lcm' (LCMScheduler) is "
        "not among the schedulers it can be replaced by; the samplers this model takes are none"
    )


# ── A LoRA's download ended at any point; a refusal after a first load ──
_REVIEW_STYLE = {
    "name": "style",
    "model": "org/style",
    "revision": None,
    "weightName": None,
    "download": True,
    "tokenEnv": None,
}


@_READS_OPEN_FILES
@pytest.mark.parametrize("route", ["http", "xet"])
@pytest.mark.parametrize("how", ["cancel", "host-killed", "host-stopped-closed", "closed"])
def test_a_lora_download_ended_leaves_no_partial_file(
    tmp_path: Path, stub_python: str, how: str, route: str
) -> None:
    """A run's fetch of a LoRA (``fetchLoras``) ended by a cancel, a kill
    or a stop of its host, or the host's close: the hub's own partial file
    removed; over plain HTTP (a LoRA's download as a model's) wfpy's own
    partial kept, listed in a note of the LoRA's, which the next download
    goes on from."""
    _publish_lora(tmp_path, "org/style")
    folder = _pipeline(tmp_path / "models" / "m")
    xet = {"WFPY_DOWNLOAD_XET": "1"} if route == "xet" else {}

    def partial() -> list[str]:
        if route == "xet":
            return _incomplete(tmp_path, "org/style")
        return [n for n, size in _wfpy_partials(tmp_path, "org/style").items() if size]

    with _stub_host(tmp_path, stub_python, None, WFPY_STUB_DOWNLOAD_S=5, **xet) as host:
        assert host.request(_load(folder), timeout=60)["loadMs"] > 0
        rid = host.submit(_load(folder, loras=[_REVIEW_STYLE]))
        assert host.wait_for_event("downloading", 1, timeout=60)
        assert host.pid is not None
        download = _children_within(host.pid, 30)
        deadline = time.monotonic() + 30
        while not partial() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert download and partial(), "the download never began"
        if how == "cancel":
            host.cancel(rid)
            with pytest.raises(ModelHostError) as err:
                host.wait(rid, 60)
            assert err.value.code == "cancelled"
            assert _gone_within(download, 15)
            assert _incomplete(tmp_path, "org/style") == []
            # The model stays loaded.
            assert host.request(_load(folder), timeout=60)["loadMs"] == 0
        elif how == "host-killed":
            os.kill(host.pid, signal.SIGKILL)
            host.close()
        elif how == "host-stopped-closed":
            os.kill(host.pid, signal.SIGSTOP)
            host.close(wait_s=0.2)
        else:
            host.close()
    assert not any(_alive(pid) for pid in download), download
    assert _incomplete(tmp_path, "org/style") == []
    if route == "http":
        kept = _wfpy_partials(tmp_path, "org/style")
        assert kept and all(kept.values()), kept
        repo = tmp_path / "hf" / "hub" / "models--org--style"
        notes = [json.loads(n.read_text()) for n in _notes_in(repo)]
        assert [n["kind"] for n in notes] == ["lora"], notes


@pytest.mark.parametrize("weight_name", [None, "pytorch_lora_weights.safetensors"])
def test_a_generation_reads_the_lora_file_that_its_load_found(
    tmp_path: Path, stub_python: str, weight_name: str | None
) -> None:
    """The look of the load finds the file, and each generation reads that
    one: the hub's library is not asked again, nor for a load of a model that
    is loaded. Once the file is gone the look is asked, and the next load
    fetches it."""
    _publish_lora(tmp_path, "org/style")
    folder = _pipeline(tmp_path / "models" / "m")
    lora = {**_REVIEW_STYLE, "weightName": weight_name}
    drawn = {**_generate(tmp_path, folder, 2), "loras": [{**lora, "weight": 0.5}]}

    def of_the_hub() -> int:
        return sum(entry["event"].startswith("hub.") for entry in _log(tmp_path))

    with _stub_host(tmp_path, stub_python, None) as host:
        host.request(_load(folder, loras=[lora]), timeout=60)
        asked = of_the_hub()
        for _ in range(2):
            host.request(drawn, timeout=60)
            assert host.request(_load(folder, loras=[lora]), timeout=60)["loadMs"] == 0
        assert asked and of_the_hub() == asked
        assert len(_loras(tmp_path)) == 2 and all(_loras(tmp_path))
        root = tmp_path / "hf" / "hub" / "models--org--style" / "snapshots" / COMMIT
        (root / "pytorch_lora_weights.safetensors").unlink()
        with pytest.raises(ModelHostError) as err:
            host.request(drawn, timeout=60)
        where = f"the Hugging Face cache of host '{host.spec.name}' ("
        # The LoRA by its name: the command that fetches it is its own, not the model's.
        assert (err.value.code, err.value.lora) == ("not-cached", "style")
        assert str(err.value).startswith("LoRA 'style' (org/style") and where in str(err.value)
        assert host.request(_load(folder, loras=[lora]), timeout=60)["loadMs"] == 0
        host.request(drawn, timeout=60)
    assert len(_loras(tmp_path)) == 3


def test_a_lora_file_that_goes_from_a_folder_is_looked_for_again(
    tmp_path: Path, stub_python: str
) -> None:
    """A person's own folder: the file that is in it now is used, and a folder
    that is gone is said."""
    folder = _pipeline(tmp_path / "models" / "m")
    first = _lora(tmp_path / "loras" / "a.safetensors")
    lora = {"name": "own", "model": str(first.parent), "weight": 1.0}
    drawn = {**_generate(tmp_path, folder, 2), "loras": [lora]}
    with _stub_host(tmp_path, stub_python, None) as host:
        host.request(_load(folder, loras=[lora]), timeout=60)
        host.request(drawn, timeout=60)
        first.rename(first.with_name("b.safetensors"))
        host.request(drawn, timeout=60)
        first.parent.rename(tmp_path / "elsewhere")
        with pytest.raises(ModelHostError, match="no file or folder for LoRA 'own'") as err:
            host.request(drawn, timeout=60)
    assert err.value.code == "failed"
    loaded = [entry["weight_name"] for entry in _events(tmp_path, "pipe.load_lora")]
    assert loaded == ["a.safetensors", "b.safetensors"]


def _lora_in_the_cache(tmp_path: Path, repo: str, commit: str, *files: str) -> None:
    """A LoRA's repository in the hub's cache, whole; ``main`` is at COMMIT."""
    root = tmp_path / "hf" / "hub" / f"models--{repo.replace('/', '--')}"
    for file in files:
        _lora(root / "snapshots" / commit / file)
    for folder in ("trees", "refs"):
        (root / folder).mkdir(exist_ok=True)
    (root / "trees" / f"{commit}.json").write_text(json.dumps(files))
    (root / "refs" / "main").write_text(COMMIT)


def test_a_lora_that_is_here_does_not_wait_for_another_agents_download(
    tmp_path: Path, stub_python: str
) -> None:
    """Three agents of one loaded model. While the LoRA of the first is
    fetched, the second, whose LoRA is here, generates, and nothing says that
    a model is loading; and the third is told at once what its LoRA lacks."""
    _publish_lora(tmp_path, "org/style")
    _lora_in_the_cache(tmp_path, "org/ink", COMMIT, "a.safetensors")
    folder = _pipeline(tmp_path / "models" / "m")
    for name in ("a.safetensors", "b.safetensors"):
        _lora(tmp_path / "loras" / name)
    ink = {"name": "ink", "model": "org/ink"}
    two = {"name": "two", "model": str(tmp_path / "loras")}
    gate = tmp_path / "gate"
    gate.mkdir()
    held = {"WFPY_STUB_GATE": gate, "WFPY_STUB_GATED": "download-piece"}
    with _stub_host(tmp_path, stub_python, None, **held) as host:
        host.request(_load(folder), timeout=60)
        fetching = host.submit(_load(folder, loras=[_REVIEW_STYLE]))
        assert _until(lambda: (gate / "download-piece.reached").exists())
        events: list[dict[str, Any]] = []
        load = _load(folder, loras=[ink])
        assert host.request(load, timeout=60, on_event=events.append)["loadMs"] == 0
        assert events == []
        drawn = {**_generate(tmp_path, folder, 1), "loras": [{**ink, "weight": 1.0}]}
        host.request(drawn, timeout=60)
        with pytest.raises(ModelHostError, match="has 2 .safetensors files at its top"):
            host.request(_load(folder, loras=[two]), timeout=60)
        assert not [*_snapshot(tmp_path, "org/style").glob("*.safetensors")]
        (gate / "download-piece.open").touch()
        assert host.wait(fetching, 60)["loadMs"] == 0
        host.forget(fetching)
        drawn["loras"] = [{**_REVIEW_STYLE, "weight": 1.0}]
        host.request(drawn, timeout=60)
    assert len(_loras(tmp_path)) == 2 and all(_loras(tmp_path))


@pytest.mark.parametrize(
    "of", [{"weightName": "b.safetensors"}, {"revision": "a" * 40}], ids=["file", "revision"]
)
def test_two_loras_of_one_repository_are_two(
    tmp_path: Path, stub_python: str, of: dict[str, Any]
) -> None:
    """Two agents of one loaded model, each with a LoRA of its own from one
    repository, by the name of its file or by its revision."""
    _lora_in_the_cache(tmp_path, "org/ink", COMMIT, "a.safetensors", "b.safetensors")
    _lora_in_the_cache(tmp_path, "org/ink", "a" * 40, "a.safetensors")
    folder = _pipeline(tmp_path / "models" / "m")
    first = {"name": "ink", "model": "org/ink", "weightName": "a.safetensors", "revision": None}
    with _stub_host(tmp_path, stub_python, None) as host:
        for lora in (first, {**first, **of}, first):
            host.request(_load(folder, loras=[lora]), timeout=60)
            drawn = {**_generate(tmp_path, folder, 1), "loras": [{**lora, "weight": 1.0}]}
            host.request(drawn, timeout=60)
    ran = [tuple(call) for call in _loras(tmp_path)]
    assert len(set(ran)) == 2 and ran[0] == ran[2], ran


@pytest.mark.skipif(
    hasattr(os, "geteuid") and os.geteuid() == 0, reason="root may look into any folder"
)
def test_a_loras_folder_that_may_not_be_read_leaves_the_loaded_model(
    tmp_path: Path, stub_python: str
) -> None:
    """That firing fails, and the next agent generates with the model."""
    folder = _pipeline(tmp_path / "models" / "m")
    shut = _lora(tmp_path / "loras" / "a.safetensors").parent
    own = {"name": "own", "model": str(shut)}
    shut.chmod(0)
    try:
        with _stub_host(tmp_path, stub_python, None) as host:
            host.request(_load(folder), timeout=60)
            with pytest.raises(ModelHostError, match="PermissionError: .*Permission denied") as err:
                host.request(_load(folder, loras=[own]), timeout=60)
            host.request(_generate(tmp_path, folder, 1), timeout=60)
    finally:
        shut.chmod(0o700)
    assert err.value.code == "failed"
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_what_the_engine_does_not_have_is_a_refusal_in_words(
    tmp_path: Path, stub_python: str
) -> None:
    """A dtype, an offload, a kind or a LoRA's weight that is none of the
    engine's is an option it refuses, as any other. They were said with the
    code of a request that wfpy itself had made wrong, which is given to a
    person as a traceback."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    heavy = _lora_request(tmp_path, folder, lora, weight="heavy")
    search = {"op": "search", "engine": _engines.driver().host_said(""), "task": "a poem"}
    framed = _generate(tmp_path, folder, 1)
    framed["options"]["frames"] = 9
    said = {}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder, loras=[{"name": "style", "model": str(lora)}]), timeout=60)
        for asked in (
            _load(folder, key="d", dtype="int3"), _load(folder, key="o", offload="disk"),
            _load(folder, key="k", kind="scent"), heavy, search, framed,
        ):  # fmt: skip
            with pytest.raises(ModelHostError) as err:
                host.request(asked, timeout=60)
            said[str(err.value)] = err.value.code
        host.request(_generate(tmp_path, folder, 1), timeout=60)
    assert set(said.values()) == {"bad-options"} and len(said) == 6, said
    for word in (
        "dtype 'int3' is none of auto", "offload 'disk' is none of none",
        "kind 'scent' is none of image", "a weight is a number, not 'heavy'",
        "task 'a poem' is none of text-to-image", "takes no option frames for an image",
    ):  # fmt: skip
        assert any(word in one for one in said), said


def test_a_lora_whose_file_has_gone_since_its_load_is_said_not_to_be_here(
    tmp_path: Path, stub_python: str
) -> None:
    """The file its look found is gone at the generation: it is looked for
    again, and the failure names the LoRA, not a path that the library could
    not open. The model is kept."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    its = {"name": "style", "model": str(lora)}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder, loras=[its]), timeout=60)
        lora.unlink()
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        host.request(_generate(tmp_path, folder, 1), timeout=60)
    assert "this host has no file or folder for LoRA 'style'" in str(err.value)
    assert err.value.lora == "style" and _events(tmp_path, "pipe.load_lora") == []
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_lora_that_is_not_here_is_said_before_the_model_is_loaded(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    absent = {"name": "style", "model": str(tmp_path / "loras" / "gone.safetensors")}
    with _stub_host(tmp_path, stub_python) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folder, loras=[absent]), timeout=60)
    assert "this host has no file or folder for LoRA 'style'" in str(err.value)
    assert _events(tmp_path, "from_pretrained") == []


def test_a_picture_that_the_disk_refuses_leaves_none_and_keeps_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    """Two pictures of one call, and the second port's folder takes no file:
    the first port's picture, written well, is not left either."""
    folder = _pipeline(tmp_path / "models" / "m")
    request = _generate(tmp_path, folder, 1)
    (tmp_path / "shut").mkdir(mode=0o500)
    path = str(tmp_path / "shut" / "b.png")
    request["outputs"].append({"port": "Other", "ext": ".png", "seed": 2, "path": path})
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="PermissionError") as err:
            host.request(request, timeout=60)
        left = [path.name for path in tmp_path.iterdir() if path.suffix == ".png"]
        host.request(_generate(tmp_path, folder, 1), timeout=60)
    assert (err.value.code, err.value.released, left) == ("failed", False, [])
    assert len(_events(tmp_path, "from_pretrained")) == 1


@pytest.mark.parametrize("fails", ["oom", "error"])
def test_an_error_as_a_picture_is_written_keeps_the_model(
    tmp_path: Path, stub_python: str, fails: str
) -> None:
    """It is none of the pipeline's, which has ended its call."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WRITE_FAILS=fails) as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, folder, 1), timeout=60)
        assert not [path for path in tmp_path.iterdir() if path.suffix == ".png"]
        assert host.request(_generate(tmp_path, folder, 1), timeout=60)["outputs"]
    assert err.value.code == ("out-of-memory" if fails == "oom" else "failed")
    assert not err.value.released
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_first_lora_is_off_after_a_second_that_has_no_room(
    tmp_path: Path, stub_python: str
) -> None:
    """The first one is loaded and stays in the model: off, whatever ends the
    load of the second, so that the next agent's picture is made without it."""
    folder = _pipeline(tmp_path / "models" / "m")
    small = _lora(tmp_path / "loras" / "small.safetensors")
    big = _lora(tmp_path / "loras" / "big.safetensors", layers=400)
    with _stub_host(tmp_path, stub_python, {"memory_mb": 60}) as host:
        host.request(_load(folder), timeout=60)
        request = _generate(tmp_path, folder, 2)
        request["loras"] = [
            {"name": "small", "model": str(small), "weight": 1.0},
            {"name": "big", "model": str(big), "weight": 1.0},
        ]
        with pytest.raises(ModelHostError) as err:
            host.request(request, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
        reply = host.request(_lora_request(tmp_path, folder, small), timeout=60)
    assert (err.value.code, err.value.released) == ("no-memory", False)
    assert "loading LoRA 'big' into 'm' needs about" in str(err.value)
    assert "adaptersLoaded" not in reply  # it was in the model already
    assert [bool(loras) for loras in _loras(tmp_path)] == [False, True]


def test_loras_that_cannot_be_turned_on_end_the_model_s_process(
    tmp_path: Path, stub_python: str
) -> None:
    """What such a call left in the pipeline is not known: it is not used
    again, and the next agent's model is built anew."""
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_LORAS_ON="fails") as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="could not turn its LoRAs on") as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
        (built,) = _events(tmp_path, "from_pretrained")
        assert _gone_within([built["pid"]], 15)
    assert (err.value.code, err.value.released) == ("failed", True)
    assert not _events(tmp_path, "pipe.call")


def test_no_memory_to_turn_the_loras_on_is_said_with_what_to_do(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_LORAS_ON="memory") as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, lora), timeout=60)
    assert (err.value.code, err.value.released) == ("out-of-memory", True)
    said = str(err.value)
    assert "ran out of memory turning on the LoRAs of 'm': CUDA out of memory" in said
    assert "ask for a smaller size" in said and not _events(tmp_path, "pipe.call")


def test_review_a_first_lora_loaded_then_a_second_refused_leaves_the_next_call_plain(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _pipeline(tmp_path / "models" / "m")
    good = _lora(tmp_path / "loras" / "good.safetensors")
    bad = _lora(tmp_path / "loras" / "bad.safetensors", features=647)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        request = _generate(tmp_path, folder, 2)
        request["loras"] = [
            {"name": "good", "model": str(good), "weight": 1.0},
            {"name": "bad", "model": str(bad), "weight": 1.0},
        ]
        with pytest.raises(ModelHostError) as err:
            host.request(request, timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "lora-mismatch"
    assert _loras(tmp_path) == [{}]


def test_models_list_check_says_where_a_lora_is_in_plain_words(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A hub id not in the cache is "not in the cache", in the words said of a
    model, never the hub's of an offline look; one whose cache holds another revision says
    which; a folder or file read where it is is found or not, its file
    chosen as a run chooses it."""
    _publish_lora(tmp_path, "org/style")
    one = _lora(tmp_path / "loras" / "one" / "one.safetensors")
    two = tmp_path / "loras" / "two"
    _lora(two / "a.safetensors")
    _lora(two / "b.safetensors")
    tables = (
        _folder_model(tmp_path)
        + '[loras.style]\nmodel = "org/style"\n'
        + '[loras.old]\nmodel = "org/style"\nrevision = "'
        + "0" * 40
        + '"\n'
        + _lora_table("one", one)
        + _lora_table("folder", one.parent)
        + _lora_table("two", two)
        + _lora_table("gone", tmp_path / "loras" / "gone")
    )
    source = _project(tmp_path, stub_python, tables)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    rows = {row["name"]: row for row in json.loads(capsys.readouterr().out)["loras"]}
    absent = tmp_path / "hf" / "hub" / "models--org--style"
    assert (rows["style"]["state"], rows["style"]["reason"]) == (
        "not-cached",
        f"the cache has no folder of it ({absent})",
    )
    assert _cli(monkeypatch, "models", "pull", "style") == 0
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    lines = [line.strip() for line in capsys.readouterr().out.splitlines()]
    said = {
        lines[at - 1].split()[0]: line
        for at, line in enumerate(lines)
        if at and (line.startswith(("in the cache", "not in the cache", "found", "not found")))
    }
    assert said["style"] == "in the cache"
    assert said["old"] == (
        f"not in the cache: it holds revision {COMMIT[:7]} of org/style, not 0000000: name the "
        "revision it holds in the LoRA's table, or pull this one"
    )
    unread = "its file is found, and read only by a run"
    assert said["one"] == f"found: a .safetensors file; {unread}"
    assert (
        said["folder"]
        == f"found: a folder holding one .safetensors file, one.safetensors; {unread}"
    )
    assert said["two"] == (
        "found, and refused: the folder holds 2 .safetensors files at its top (a.safetensors, "
        "b.safetensors): name the LoRA's with weight_name"
    )
    assert said["gone"] == "not found: no such folder or file on this machine"


def test_an_offline_host_says_it_cannot_download_a_lora(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _publish_lora(tmp_path, "org/style")
    source = _project(
        tmp_path,
        stub_python,
        _folder_model(tmp_path) + '[loras.style]\nmodel = "org/style"\n',
        HF_HUB_OFFLINE="1",
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "style") == 1
    printed = capsys.readouterr()
    assert (
        "HF_HUB_OFFLINE=1 in the environment of host 'default' forbids the download of the LoRA "
        "org/style: remove it from the host's environment, or copy the LoRA's folder of the "
        "Hugging Face cache from a machine that has it"
    ) in printed.out + printed.err
    assert _events(tmp_path, "download.files") == []


def test_a_partial_load_refused_beside_a_loaded_lora_leaves_it_off(
    tmp_path: Path, stub_python: str
) -> None:
    """The stand-in's load turns its adapter on, as diffusers' does; once
    the partial one is deleted, the adapter loaded before is turned off
    again, and the next call is plain."""
    folder = _pipeline(tmp_path / "models" / "m")
    style = _lora(tmp_path / "loras" / "style" / "style.safetensors")
    part = _lora(tmp_path / "loras" / "part" / "part.safetensors", first=56)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_load(folder), timeout=60)
        host.request(_lora_request(tmp_path, folder, style), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_lora_request(tmp_path, folder, part), timeout=60)
        host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert err.value.code == "lora-mismatch"
    (adapter,) = {event["adapter"] for event in _events(tmp_path, "pipe.load_lora")} - {
        _events(tmp_path, "pipe.load_lora")[1]["adapter"]
    }
    assert _loras(tmp_path) == [{adapter: 1.0}, {}]


# ── Video: the pipeline the model names, one call per port ──────────────


def _video_pipeline(
    root: Path,
    *,
    cls: str = "CogVideoXPipeline",
    tokenizer: str = "spiece",
    transformer: dict[str, Any] | None = None,
    vae: dict[str, Any] | None = None,
    pipeline: dict[str, Any] | None = None,
    transformer_2: dict[str, Any] | None = None,
    scheduler: tuple[str, dict[str, Any]] | None = None,
) -> Path:
    """A video pipeline's folder as diffusers saves CogVideoX-2b's: a T5
    tokenizer of one SentencePiece file (``spiece``) and no tokenizer.json,
    or one with it (``json``); the components of the class ``cls``; the
    transformer's and the VAE's configs, and the pipeline's own values of
    its model_index.json (``expand_timesteps``)."""
    family = {
        "CogVideoXPipeline": ("AutoencoderKLCogVideoX", "CogVideoXTransformer3DModel"),
        "CogVideoXImageToVideoPipeline": ("AutoencoderKLCogVideoX", "CogVideoXTransformer3DModel"),
        "StubVideoPipelineWithoutTiling": ("AutoencoderKLCogVideoX", "CogVideoXTransformer3DModel"),
        "WanPipeline": ("AutoencoderKLWan", "WanTransformer3DModel"),
        "SkyReelsV2Pipeline": ("AutoencoderKLWan", "WanTransformer3DModel"),
        "WanImageToVideoPipeline": ("AutoencoderKLWan", "WanTransformer3DModel"),
        "LTXPipeline": ("AutoencoderKLLTXVideo", "LTXVideoTransformer3DModel"),
        "LTX2Pipeline": ("AutoencoderKLLTXVideo", "LTXVideoTransformer3DModel"),
        "SanaVideoPipeline": ("AutoencoderKLWan", "SanaVideoTransformer3DModel"),
        "HunyuanVideo15Pipeline": ("AutoencoderKLCogVideoX", "HunyuanVideo15Transformer3DModel"),
        "StableVideoDiffusionPipeline": (
            "AutoencoderKLTemporalDecoder",
            "UNetSpatioTemporalConditionModel",
        ),
    }
    vae_class, model = family[cls]
    index = {
        "_class_name": cls,
        "_diffusers_version": "0.43.0",
        "transformer": ["diffusers", model],
        "vae": ["diffusers", vae_class],
        "text_encoder": ["transformers", "T5EncoderModel"],
        "tokenizer": ["transformers", "T5Tokenizer"],
        "scheduler": ["diffusers", (scheduler or ("CogVideoXDDIMScheduler", {}))[0]],
        **(pipeline or {}),
    }
    root.mkdir(parents=True, exist_ok=True)
    (root / "model_index.json").write_text(json.dumps(index))
    for component in ("transformer", "vae", "text_encoder"):
        (root / component).mkdir(exist_ok=True)
        (root / component / "config.json").write_text("{}")
    (root / "transformer" / "config.json").write_text(json.dumps(transformer or {}))
    (root / "vae" / "config.json").write_text(json.dumps(vae or {}))
    if transformer_2 is not None:
        # Wan 2.2 A14B's second transformer, of the steps past boundary_ratio.
        index["transformer_2"] = ["diffusers", model]
        (root / "model_index.json").write_text(json.dumps(index))
        (root / "transformer_2").mkdir(exist_ok=True)
        (root / "transformer_2" / "config.json").write_text(json.dumps(transformer_2))
        _safetensors(root / "transformer_2" / "diffusion_pytorch_model.safetensors", 4)
    _safetensors(root / "transformer" / "diffusion_pytorch_model.safetensors", 4)
    _safetensors(root / "vae" / "diffusion_pytorch_model.safetensors", 1)
    _safetensors(root / "text_encoder" / "model.safetensors", 1)
    (root / "tokenizer").mkdir(exist_ok=True)
    (root / "tokenizer" / "spiece.model").write_bytes(b"\x0a\x0bsentencepiece")
    if tokenizer == "json":
        (root / "tokenizer" / "tokenizer.json").write_text("{}")
    (root / "scheduler").mkdir(exist_ok=True)
    (root / "scheduler" / "scheduler_config.json").write_text(
        json.dumps((scheduler or ("", {}))[1])
    )
    return root


def _video_model(tmp_path: Path, name: str = "v", table: str = "", **layout: Any) -> str:
    folder = _video_pipeline(tmp_path / "models" / name, **layout)
    return f"[models.{name}]\nmodel = {json.dumps(str(folder))}\n{table}\n"


def _video_load(folder: Path, **fields: Any) -> dict[str, Any]:
    return _load(folder, kind="video", variant=None, **fields)


def _video_generate(
    tmp_path: Path, folder: Path, options: dict[str, Any], exts: tuple[str, ...] = (".mp4",)
) -> dict[str, Any]:
    return {
        "op": "generate",
        "key": str(folder),
        "label": "a",
        "name": "m",
        "kind": "video",
        "prompt": "waves on a shore",
        "options": options,
        "outputs": [
            {"port": f"V{n}", "ext": ext, "seed": 7 + n, "path": str(tmp_path / f"v{n}{ext}")}
            for n, ext in enumerate(exts)
        ],
    }


def _director(model: str = "v", exts: tuple[str, ...] = (".mp4",), **kwargs: Any) -> Any:
    ports = {f"Video{n or ''}": Port[File](direction="out", ext=ext) for n, ext in enumerate(exts)}
    ports["Subject"] = Port[str](direction="in")
    made = type("Film", (), {"Ports": type("Ports", (), ports)})
    return agent(prompt="{in.Subject}, slow pan", transport="local", model=model, **kwargs)(made)


def _video_flow(maker: Any, exts: tuple[str, ...] = (".mp4",)) -> Any:
    Subjects = _subjects("waves on a shore")
    names = [f"Video{n or ''}" for n in range(len(exts))]

    @workflow(outputs={name: File for name in names})
    def film() -> None:
        s, f = Subjects(), maker()
        connect(s.Out, f.Subject)
        for name in names:
            connect(getattr(f, name), name)

    return film


def test_a_video_agent_makes_one_video_per_port_each_with_its_seed(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Text to video through the class the model names: one call for each
    output port, each with its own seed, a video each (CogVideoX's call
    makes one whatever it is asked), its frame count, the VAE tiled; an
    .mp4 through imageio's ffmpeg, a .gif through Pillow, at the fps."""
    source = _project(tmp_path, stub_python, _video_model(tmp_path))
    exts = (".mp4", ".gif")
    options = {"steps": 2, "frames": 9, "fps": 8, "size": "64x48", "seed": 40}
    out = _run(_video_flow(_director(exts=exts, options=options), exts), tmp_path, source)
    assert Path(out["Video"][0]).read_bytes().startswith(_HEADS[".mp4"])
    assert Path(out["Video1"][0]).read_bytes().startswith(_HEADS[".gif"])
    (loaded,) = _events(tmp_path, "from_pretrained")
    assert loaded["pipeline"] == "CogVideoXPipeline"
    calls = _events(tmp_path, "pipe.call")
    seeds = [gen.firing_seed(40, "f", 0, 0, port) for port in ("Video", "Video1")]
    assert [c["seeds"] for c in calls] == [[seeds[0]], [seeds[1]]] and seeds[0] != seeds[1]
    assert {(c["frames_asked"], c["frames"], c["videos"], c["tiling"]) for c in calls} == {
        (9, 9, 1, True)
    }
    assert {(c["width"], c["height"], c["steps"], c["output_type"]) for c in calls} == {
        (64, 48, 2, "pil")
    }
    (mp4,) = _events(tmp_path, "video.write")
    assert (mp4["frames"], mp4["fps"], mp4["sizes"]) == (9, 8, [[64, 48]])
    (gif,) = _events(tmp_path, "gif.save")
    assert (gif["frames"], gif["written"], gif["duration"], gif["loop"]) == (9, 9, 125, 0)
    printed = capsys.readouterr().out
    assert f"generated Video: 64x48, 9 frames at 8 fps, seed {seeds[0]}" in printed
    # A GIF holds 125 ms as 12 hundredths of a second: 8.33 frames a second.
    assert (
        f"generated Video1: 64x48, 9 frames at 8.33 fps (8 asked; a GIF holds a frame's time in "
        f"hundredths of a second), seed {seeds[1]}"
    ) in printed


def test_a_firing_of_the_driver_says_where_it_is(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The driver's stages in the run's stream (docs/generation-progress.md):
    the load of the library, and the steps counted across the two videos,
    each a call of its own."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(RunEventStream, "publish", lambda self, event: seen.append(dict(event)))
    exts = (".mp4", ".gif")
    options = {"steps": 2, "frames": 9, "fps": 8, "size": "64x48"}
    source = _project(tmp_path, stub_python, _video_model(tmp_path))
    _run(_video_flow(_director(exts=exts, options=options), exts), tmp_path, source)
    of_f = [e for e in seen if e.get("instance") == "f"]
    kinds = [str(e["type"]).removeprefix("agent.") for e in of_f]
    assert kinds == [
        "message.start",
        # Its process was started by the run's check of its models, before it.
        "generation.starting",
        "generation.loading",
        "generation.loaded",
        "generation.started",
        *["generation.step"] * 4,
        "message.end",
    ]
    steps = [(e["step"], e["steps"]) for e in of_f if e["type"] == "agent.generation.step"]
    assert steps == [(1, 4), (2, 4), (3, 4), (4, 4)]
    mp4, gif = of_f[-1]["generated"]
    names = ("port", "width", "height", "frames", "fps", "seconds")
    assert [mp4[name] for name in names] == ["Video", 64, 48, 9, 8, 1.125]
    # A GIF's frames last 12 hundredths of a second each, not 12.5.
    assert [gif[name] for name in names] == ["Video1", 64, 48, 9, 8, 1.08]


def test_the_load_goes_on_after_its_download(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A model that its load fetches first: ``loading`` comes after
    ``downloaded``, so that the last event is the stage."""
    seen: list[dict[str, Any]] = []
    monkeypatch.setattr(RunEventStream, "publish", lambda self, event: seen.append(dict(event)))
    _publish(tmp_path, "org/vega")
    table = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, stub_python, table, download=True)
    _run(_flow(_illustrator("vega")), tmp_path, source)
    kinds: list[str] = []
    for event in seen:
        kind = str(event.get("type"))
        if kind.startswith("agent.generation.") and kinds[-1:] != [kind.rpartition(".")[2]]:
            kinds.append(kind.rpartition(".")[2])
    assert kinds == [
        # The check found no folder of the model, and imported no library.
        "starting",
        "downloading",
        "downloaded",
        "loading",
        "loaded",
        "started",
        "step",
    ]


@pytest.mark.parametrize(("asked", "made"), [(5, 8), (10, 9), (13, 16)])
def test_a_frame_count_the_model_does_not_make_is_said(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str], asked: int, made: int
) -> None:
    """CogVideoX makes ``(n - 1) // 4 + 1`` latent frames of ``n`` asked,
    and its VAE decodes them two at a time, the first three together when
    their count is odd: 5 asked gives 8, 10 gives 9, 13 gives 16, as on the
    real model. The run says the count written, the count asked, and which
    counts come back as asked."""
    source = _project(tmp_path, stub_python, _video_model(tmp_path))
    options = {"steps": 1, "frames": asked, "size": "64x48"}
    _run(_video_flow(_director(options=options)), tmp_path, source)
    (call,) = _events(tmp_path, "pipe.call")
    assert (call["frames_asked"], call["frames"]) == (asked, made)
    assert (
        f"generated Video: 64x48, {made} frames at 8 fps (asked for {asked}; CogVideoXPipeline "
        "gives back as asked a count that is a multiple of 8 or one more (1, 8, 9, 16, 17, ..., "
        "48, 49), and changes any other)"
    ) in capsys.readouterr().out


def test_a_frame_count_rule_is_said_only_where_it_holds(tmp_path: Path, stub_python: str) -> None:
    """Wan rounds a count with a warning of its own, by its VAE's temporal
    factor (`ROUNDS_FRAMES`): the count asked, the count written and the
    rule. LTX's count is made as asked here, and no rule is said."""
    folder = _video_pipeline(tmp_path / "models" / "w", cls="WanPipeline")
    ltx = _video_pipeline(tmp_path / "models" / "l", cls="LTXPipeline")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        options = {"steps": 1, "frames": 10, "size": "64x64"}
        reply = host.request(_video_generate(tmp_path, folder, options), timeout=60)
        host.request(_video_load(ltx), timeout=60)
        plain = host.request(
            _video_generate(tmp_path, ltx, {"steps": 1, "frames": 9, "size": "64x64"}),
            timeout=60,
        )
    facts = reply["record"]
    assert facts["framesAsked"] == 10 and reply["outputs"][0]["frames"] == 9
    assert facts["framesRule"].startswith("WanPipeline gives back as asked a count that is 4")
    assert plain["record"] == {"steps": 1, "vaeTiling": True}


@pytest.mark.parametrize(
    ("cls", "argument", "frames", "made", "rate"),
    [
        # Wan rounds a count down to 4k+1, with a warning of its own.
        ("WanPipeline", "num_frames", 10, 9, None),
        # LTX takes the frame rate, and makes 8k+1 frames.
        ("LTXPipeline", "num_frames", 9, 9, 12),
        # Sana Video's call names the count ``frames``.
        ("SanaVideoPipeline", "frames", 5, 5, None),
    ],
)
def test_each_video_pipeline_is_given_its_own_arguments(
    tmp_path: Path,
    stub_python: str,
    cls: str,
    argument: str,
    frames: int,
    made: int,
    rate: int | None,
) -> None:
    folder = _video_pipeline(tmp_path / "models" / cls, cls=cls)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        options = {"steps": 1, "frames": frames, "fps": 12, "size": "64x64"}
        reply = host.request(_video_generate(tmp_path, folder, options), timeout=60)
    (call,) = _events(tmp_path, "pipe.call")
    assert (call["frames_asked"], call["frames"], call["frame_rate"]) == (frames, made, rate)
    assert reply["outputs"][0]["frames"] == made and reply["outputs"][0]["fps"] == 12
    assert reply["record"].get("framesAsked") == (frames if made != frames else None)
    assert call["pipeline"] == cls and argument
    # Sana Video's call bins its size by default, and would make 624 by 624
    # of 64 by 64 (refused by its own check): the engine turns it off.
    assert call["binned"] is None
    assert (reply["outputs"][0]["width"], reply["outputs"][0]["height"]) == (64, 64)


@pytest.mark.parametrize(
    ("cls", "size", "factor", "said"),
    [
        # CogVideoX's check says 8; its patch makes it 16.
        ("CogVideoXPipeline", "72x48", 16, "64x48 or 80x48"),
        # Wan's patch is a list ([1, 2, 2]) as its config.json gives it.
        ("WanPipeline", "72x48", 16, "64x48 or 80x48"),
        # LTX names its VAE's factor only in its video processor.
        ("LTXPipeline", "80x48", 32, "64x32 or 96x64"),
    ],
)
def test_a_video_size_the_pipeline_cannot_make_is_refused_before_a_step(
    tmp_path: Path, stub_python: str, cls: str, size: str, factor: int, said: str
) -> None:
    folder = _video_pipeline(tmp_path / "models" / cls, cls=cls)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_video_generate(tmp_path, folder, {"size": size}), timeout=60)
    assert err.value.code == "bad-options"
    assert (
        f"{cls} makes frames whose width and height divide by {factor}, and size = {size} "
        f"does not: give {said}"
    ) in str(err.value)
    assert _events(tmp_path, "pipe.call") == []


def test_the_vae_tiles_a_video_unless_the_agent_turns_it_off(
    tmp_path: Path, stub_python: str
) -> None:
    """Tiling is the call's: on by default (an untiled decode of
    CogVideoX-2b's defaults runs out of a GPU of 32 GB), off when the agent
    says ``vae_tiling: false``, and the VAE as the load left it after each.
    An out-of-memory error of a video names what makes one fit."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_UNTILED_DECODE="oom") as host:
        host.request(_video_load(folder), timeout=60)
        tiled = host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
        with pytest.raises(ModelHostError) as err:
            off = {"steps": 1, "vae_tiling": False}
            host.request(_video_generate(tmp_path, folder, off), timeout=60)
    assert tiled["record"]["vaeTiling"] is True
    assert [c["tiling"] for c in _events(tmp_path, "pipe.call")] == [True, False]
    # Each call's tiling is undone after it: the load left the VAE untiled.
    assert [e["event"] for e in _log(tmp_path) if e["event"].startswith("vae.")] == [
        "vae.enable_tiling",
        "vae.disable_tiling",
        "vae.disable_tiling",
        "vae.disable_tiling",
    ]
    assert err.value.code == "out-of-memory"
    assert str(err.value).endswith(
        "Give the host more memory, set options['vae_tiling'] to true, ask for fewer frames, ask "
        "for a smaller size, or set an offload in [models.m]."
    ), str(err.value)
    # Where it is on, nobody is told to turn it on.
    with _stub_host(tmp_path, stub_python, WFPY_STUB_OOM="generate") as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="out of memory") as tiling:
            host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
    assert "Give the host more memory, ask for fewer frames, ask for" in str(tiling.value)
    # Raised by the pipeline's own call: it is not called again.
    assert err.value.released


def test_a_vae_the_table_tiles_is_tiled_again_after_an_agent_turned_it_off(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder, vae_tiling=True), timeout=60)
        for options in ({"steps": 1, "vae_tiling": False}, {"steps": 1}):
            host.request(_video_generate(tmp_path, folder, options), timeout=60)
    assert [c["tiling"] for c in _events(tmp_path, "pipe.call")] == [False, True]
    assert [e["event"] for e in _log(tmp_path) if e["event"].startswith("vae.")] == [
        "vae.enable_tiling",  # the load's
        "vae.disable_tiling",
        "vae.enable_tiling",  # back to the load's
        "vae.enable_tiling",
        "vae.enable_tiling",
    ]


def test_vae_tiling_on_a_vae_that_cannot_tile(tmp_path: Path, stub_python: str) -> None:
    """A VAE tiles where it holds ``use_tiling``: every VAE of diffusers has
    ``enable_tiling`` (the mixin's), which raises on one that does not. The
    default on such a VAE runs untiled, and says so; a ``true`` the agent
    wrote is refused; the table's ``vae_tiling`` loads it, and says so."""
    folder = _video_pipeline(tmp_path / "models" / "v", cls="StubVideoPipelineWithoutTiling")
    with _stub_host(tmp_path, stub_python) as host:
        loaded = host.request(_video_load(folder, vae_tiling=True), timeout=60)
        reply = host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
        with pytest.raises(ModelHostError) as err:
            on = {"steps": 1, "vae_tiling": True}
            host.request(_video_generate(tmp_path, folder, on), timeout=60)
    assert loaded["notes"] == [
        "vae_tiling: StubVideoPipelineWithoutTiling has no VAE that tiles; it is not tiled"
    ]
    assert reply["record"]["vaeTiling"] is False and reply["outputs"]
    assert reply["notes"] == [
        "vae_tiling: StubVideoPipelineWithoutTiling has no VAE that tiles; it was not tiled"
    ]
    assert err.value.code == "bad-options"
    assert "has no VAE that tiles: remove options['vae_tiling']" in str(err.value)


def test_a_cancel_ends_a_video_at_a_step_and_between_two_ports(
    tmp_path: Path, stub_python: str
) -> None:
    """The steps are said across the ports (two ports of 3 steps: 1 to 6 of
    6); a cancel ends the generation at the end of a step, or after one
    port's video is written and before the next port's call; a generation
    that ends without its every video leaves none of them."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    steps: list[tuple[int, int]] = []

    def on_event(event: dict[str, Any]) -> None:
        if event.get("event") == "step":
            steps.append((event["step"], event["steps"]))

    with _stub_host(tmp_path, stub_python) as host:
        request = _video_generate(tmp_path, folder, {"steps": 3}, (".mp4", ".gif"))
        generate(host, _video_load(folder), request, timeout_s=60, on_event=on_event)
    assert steps == [(1, 6), (2, 6), (3, 6), (4, 6), (5, 6), (6, 6)]
    first = len(_events(tmp_path, "pipe.call"))
    writes = len(_events(tmp_path, "video.writing"))
    for made in (tmp_path / "v0.mp4", tmp_path / "v1.gif"):
        made.unlink()

    # Between two ports: the first port's write is slow, and the cancel
    # comes during it.
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WRITE_S=2) as host:
        host.request(_video_load(folder), timeout=60)
        request = _video_generate(tmp_path, folder, {"steps": 1}, (".mp4", ".gif"))
        rid = host.submit(request)
        deadline = time.monotonic() + 60
        while len(_events(tmp_path, "video.writing")) == writes and time.monotonic() < deadline:
            time.sleep(0.02)
        host.cancel(rid)
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 30)
        host.forget(rid)
    assert err.value.code == "cancelled"
    assert len(_events(tmp_path, "pipe.call")) == first + 1
    assert not (tmp_path / "v0.mp4").exists() and not (tmp_path / "v1.gif").exists()


def test_image_to_video_takes_the_reference_as_its_first_frame(
    tmp_path: Path, stub_python: str
) -> None:
    """A pipeline whose call takes an image is given the reference; one
    that requires it refuses a request without it, and a text-to-video
    pipeline of a family with no image-to-video form refuses a reference."""
    i2v = _video_pipeline(tmp_path / "models" / "i2v", cls="CogVideoXImageToVideoPipeline")
    t2v = _video_pipeline(tmp_path / "models" / "t2v")
    picture = _picture(tmp_path, "first", 96, 64)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(i2v), timeout=60)
        request = _video_generate(tmp_path, i2v, {"steps": 1, "size": "64x48"})
        host.request({**request, "inputs": {"reference": picture}}, timeout=60)
        with pytest.raises(ModelHostError) as needs:
            host.request(request, timeout=60)
        host.request(_video_load(t2v), timeout=60)
        plain = _video_generate(tmp_path, t2v, {"steps": 1})
        with pytest.raises(ModelHostError) as takes_none:
            host.request({**plain, "inputs": {"reference": picture}}, timeout=60)
        with pytest.raises(ModelHostError) as mask:
            host.request({**plain, "inputs": {"reference": picture, "mask": picture}}, timeout=60)
    (call,) = _events(tmp_path, "pipe.call")
    assert call["pipeline"] == "CogVideoXImageToVideoPipeline"
    assert call["image"] == [96, 64, "RGB"]
    assert needs.value.code == "bad-options"
    assert "CogVideoXImageToVideoPipeline makes a video from an image" in str(needs.value)
    assert takes_none.value.code == "unsupported-pipeline"
    assert str(takes_none.value).endswith(
        "CogVideoXPipeline takes no input image, and the engine makes "
        "no image-to-video form of CogVideoXPipeline"
    )
    assert mask.value.code == "bad-options" and "not mask, reference" in str(mask.value)


#: Wan's scheduler, as its repositories configure it: UniPC on flow sigmas,
#: its shift read as flow_shift (5.0 for the 5B, 3.0 for the 1.3B).
WAN_SCHEDULER = {"prediction_type": "flow_prediction", "use_flow_sigmas": True}
#: Wan 2.2 TI2V 5B's configs, as its repository writes them: the pipeline's
#: expand_timesteps, a transformer of 48 channels, a VAE of z_dim 48.
WAN_TI2V = {
    "scheduler": ("UniPCMultistepScheduler", {**WAN_SCHEDULER, "flow_shift": 5.0}),
    "pipeline": {"expand_timesteps": True, "boundary_ratio": None},
    "transformer": {"in_channels": 48, "out_channels": 48, "image_dim": None},
    "vae": {"z_dim": 48, "scale_factor_temporal": 4, "scale_factor_spatial": 16},
}
#: Wan 2.1 T2V 1.3B's: no expand_timesteps, 16 channels, z_dim 16.
WAN_T2V = {
    "scheduler": ("UniPCMultistepScheduler", {**WAN_SCHEDULER, "flow_shift": 3.0}),
    "pipeline": {"boundary_ratio": None, "expand_timesteps": False},
    "transformer": {"in_channels": 16, "out_channels": 16, "image_dim": None},
    "vae": {"z_dim": 16},
}


def test_a_text_to_video_model_makes_image_to_video_where_its_configs_say_it_can(
    tmp_path: Path, stub_python: str
) -> None:
    """WanPipeline's call takes no image; WanImageToVideoPipeline, made of
    its modules by its constructor once, runs the weights of a model whose
    pipeline config sets expand_timesteps (Wan 2.2 TI2V): a reference goes
    to it, a prompt alone to the loaded class, one load for both. A model
    without it (Wan 2.1 T2V) is refused before any call, in words naming
    its channels, and keeps making text to video; so is one whose
    transformer takes an image encoder's embeddings."""
    ti2v = _video_pipeline(tmp_path / "models" / "ti2v", cls="WanPipeline", **WAN_TI2V)
    t2v = _video_pipeline(tmp_path / "models" / "t2v", cls="WanPipeline", **WAN_T2V)
    encoder = {**WAN_TI2V, "transformer": {"in_channels": 48, "image_dim": 1280}}
    embeds = _video_pipeline(tmp_path / "models" / "embeds", cls="WanPipeline", **encoder)
    picture = _picture(tmp_path, "first", 96, 64)
    refused: dict[str, ModelHostError] = {}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(ti2v, dtype="float16"), timeout=60)
        plain = _video_generate(tmp_path, ti2v, {"steps": 1, "size": "64x64", "frames": 9})
        host.request({**plain, "inputs": {"reference": picture}}, timeout=60)
        host.request(plain, timeout=60)
        host.request({**plain, "inputs": {"reference": picture}}, timeout=60)
        for folder in (t2v, embeds):
            host.request(_video_load(folder), timeout=60)
            request = _video_generate(tmp_path, folder, {"steps": 1, "size": "64x64"})
            with pytest.raises(ModelHostError) as error:
                host.request({**request, "inputs": {"reference": picture}}, timeout=60)
            refused[folder.name] = error.value
            host.request(request, timeout=60)
    assert [e["path"] for e in _events(tmp_path, "from_pretrained")] == [
        str(ti2v), str(t2v), str(embeds)
    ]  # fmt: skip
    # Every module stays at the load's dtype through both forms' calls: the
    # form is made by its constructor, not by diffusers' from_pipe, whose
    # last step casts the modules it shares with the loaded pipeline (to
    # float32, the weights doubled, and every later call at it).
    half = {"vae": "torch.float16", "transformer": "torch.float16"}
    assert [c["dtypes"] for c in _events(tmp_path, "pipe.call")][:4] == [half] * 4
    assert not [e for e in _events(tmp_path, "pipe.to") if "dtype" in e]
    assert not _events(tmp_path, "from_pipe")
    assert [e["pipeline"] for e in _events(tmp_path, "pipe.made")] == ["WanImageToVideoPipeline"]
    calls = [(c["pipeline"], c["image"]) for c in _events(tmp_path, "pipe.call")]
    assert calls == [
        ("WanImageToVideoPipeline", [96, 64, "RGB"]),
        ("WanPipeline", None),
        ("WanImageToVideoPipeline", [96, 64, "RGB"]),
        ("WanPipeline", None),
        ("WanPipeline", None),
    ]
    assert [e["expand_timesteps"] for e in _events(tmp_path, "pipe.image_form")] == [True, True]
    assert refused["t2v"].code == "unsupported-pipeline"
    assert str(refused["t2v"]).endswith(
        "WanPipeline takes no input image, and its transformer takes "
        "16 channels, and WanImageToVideoPipeline gives it 36: the latents, the first frame's "
        "mask and the reference's latents (its model_index.json sets no expand_timesteps)"
    )
    assert refused["embeds"].code == "unsupported-pipeline"
    assert "its transformer takes an image encoder's embeddings (image_dim), and the model has no "
    "image encoder" in str(refused["embeds"])
    assert not _events(tmp_path, "pipe.failed")


#: What a load, an estimate and a check are told of an agent that gives
#: its video model a reference (`_generation_runtime.ask_of`).
REFERENCE = {"asks": [{"agent": "f", "inputs": ["text", "reference"], "options": {}}]}
#: The end of each refusal of a reference, the generation's words.
CANNOT_TAKE = {
    "t2v": "WanPipeline takes no input image, and its transformer "
    "takes 16 channels, and WanImageToVideoPipeline gives it 36: the latents, the first "
    "frame's mask and the reference's latents (its model_index.json sets no expand_timesteps)",
    "cog": "CogVideoXPipeline takes no input image, and the engine "
    "makes no image-to-video form of CogVideoXPipeline",
}


def test_a_reference_its_model_cannot_take_is_refused_before_any_weight_is_read(
    tmp_path: Path, stub_python: str
) -> None:
    """A load and an estimate told that an agent gives the model a reference
    ask the generation's rule of the folder's configs: Wan 2.1 T2V (16
    channels) and CogVideoX-2b (no image-to-video form) are refused with no
    weight read; Wan 2.2 TI2V loads, and so does the 1.3B for an agent of
    text alone."""
    folders = {
        "t2v": _video_pipeline(tmp_path / "models" / "t2v", cls="WanPipeline", **WAN_T2V),
        "cog": _video_pipeline(tmp_path / "models" / "cog"),
        "ti2v": _video_pipeline(tmp_path / "models" / "ti2v", cls="WanPipeline", **WAN_TI2V),
    }
    refused: dict[str, ModelHostError] = {}
    with _stub_host(tmp_path, stub_python) as host:
        estimate = host.request(
            {
                "op": "estimate",
                "models": [
                    _video_load(f, key=name, name=name, **REFERENCE) for name, f in folders.items()
                ],
            },
            timeout=60,
        )
        for name in ("t2v", "cog"):
            with pytest.raises(ModelHostError) as error:
                host.request(_video_load(folders[name], **REFERENCE), timeout=60)
            refused[name] = error.value
        host.request(_video_load(folders["ti2v"], **REFERENCE), timeout=60)
        host.request(_video_load(folders["t2v"]), timeout=60)
    assert [e["path"] for e in _events(tmp_path, "from_pretrained")] == [
        str(folders["ti2v"]), str(folders["t2v"])
    ]  # fmt: skip
    for name, said in CANNOT_TAKE.items():
        assert refused[name].code == "unsupported-pipeline"
        assert str(refused[name]).endswith(said), refused[name]
        assert str(folders[name]) in str(refused[name])  # the model, not the table's name
    t2v, cog, ti2v = estimate["models"]
    assert t2v["weightsMb"] is None and t2v["why"].endswith(CANNOT_TAKE["t2v"])
    assert cog["weightsMb"] is None and cog["why"].endswith(CANNOT_TAKE["cog"])
    assert ti2v["weightsMb"] is not None


def _asked(*inputs: str) -> list[dict[str, Any]]:
    """What one agent asks of its model, by the roles of its inputs."""
    return [{"agent": "f", "inputs": ["text", *inputs], "options": {}}]


def test_a_check_a_load_and_an_estimate_refuse_a_model_alike(
    tmp_path: Path, stub_python: str
) -> None:
    """One function says what a model or its host cannot do for an agent: the
    check before a run says it for a person, and a load and an estimate, which
    read no weight, in the words of a load."""
    models = tmp_path / "models"
    by_picture = _video_pipeline(models / "i2v", cls="CogVideoXImageToVideoPipeline")
    text_alone, pictures = _video_pipeline(models / "cog"), _pipeline(models / "xl")
    no_prompt = _video_pipeline(models / "svd", cls="StableVideoDiffusionPipeline")
    loads = {
        "its class needs a picture": _video_load(by_picture, asks=_asked()),
        "its class takes no prompt": _video_load(no_prompt, asks=_asked("reference")),
        "it makes pictures": _video_load(pictures, asks=_asked()),
        "it makes videos": _load(text_alone, variant=None, asks=_asked()),
        "it takes no picture": _video_load(text_alone, asks=_asked("reference")),
        "it has no such part": _load(pictures, dtype={"image_encoder": "float32"}, asks=_asked()),
        "its part takes no dtype": _load(pictures, dtype={"vae": "float32"}, asks=_asked()),
        "it is not there": _load(models / "gone", asks=_asked()),
    }
    # The check says the table's name, a load the model: here one word.
    loads = {why: {**load, "key": why, "name": load["model"]} for why, load in loads.items()}
    refused = {}
    with _stub_host(tmp_path, stub_python) as host:
        estimated = host.request({"op": "estimate", "models": [*loads.values()]}, timeout=60)
        for why, load in loads.items():
            with pytest.raises(ModelHostError) as error:
                host.request(load, timeout=60)
            refused[why] = error.value
        for why, load in loads.items():
            if why == "it is not there":
                with pytest.raises(ModelHostError, match="this host has no folder") as error:
                    host.request({**load, "op": "pull"}, timeout=60)
                assert str(error.value) == str(refused[why])
                continue
            (said,) = host.request({**load, "op": "pull"}, timeout=60)["refusals"]
            assert said["code"] == refused[why].code, why
            words = said["message"]
            if why == "it takes no picture":  # said for a person first, by both
                words = said["detail"].removeprefix(f"{load['model']}: ")
            assert words in str(refused[why]), why
    assert {m["key"]: (m["weightsMb"], m["why"]) for m in estimated["models"]} == {
        why: (None, str(error)) for why, error in refused.items()
    }
    assert not _events(tmp_path, "from_pretrained")


def test_the_driver_works_by_the_functions_every_engine_has() -> None:
    """What a load, a generation and a release do is in the driver's functions
    of the contract, which the door calls; it has no class of its own there."""
    functions = ("start", "weights_mb", "load", "generate", "release")
    assert all(callable(getattr(driver, name)) for name in functions)
    assert type(host_program._engine_in(diffusers_engine.FOLDER)) is host_program.FolderEngine


def test_a_run_that_gives_a_model_a_reference_it_cannot_take_is_refused_before_it_starts(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """The check before a run knows each agent's roles: an agent that gives
    Wan 2.1 T2V (in the cache) or CogVideoX-2b (a folder) a reference is
    refused as a missing model is, before the run's folder is made and with
    no weight read, whatever the run may download; ``models needed`` says
    the same and exits 1, and ``list --check`` says it of each table."""
    from wfpy._models_needed import ModelsMissing

    t2v = tmp_path / "hub" / "org--wan-t2v"
    _video_pipeline(t2v / "files", cls="WanPipeline", **WAN_T2V)
    (t2v / "commit").write_text(COMMIT)
    tables = '[models.wan]\nmodel = "org/wan-t2v"\n' + _video_model(tmp_path, "cog")
    source = _project(tmp_path, stub_python, tables)
    assert _cli(monkeypatch, "models", "pull", "wan", "--workspace", source) == 0
    capsys.readouterr()
    options = {"steps": 1, "frames": 9, "size": "64x48"}
    picture = _picture(tmp_path, "cabin", 64, 48)
    for model in ("wan", "cog"):

        @agent(prompt="the cabin", transport="local", model=model, options=options)
        class Animate:
            class Ports:
                Reference = Port[File](direction="in", ext=".png")
                Video = Port[File](direction="out", ext=".gif")

        @workflow(inputs={"Reference": File}, outputs={"Video": File})
        def moved() -> None:
            a = Animate()
            connect("Reference", a.Reference)
            connect(a.Video, "Video")

        for leave in (False, True):
            with pytest.raises(ModelsMissing) as error:
                _run(moved, tmp_path, source, {"Reference": picture},
                     allow_model_download=leave)  # fmt: skip
            said = str(error.value)
            assert said.splitlines()[:4] == [
                "this run cannot start. Nothing was downloaded or loaded.",
                f"  Agent 'a' cannot use the model '{model}'. This model makes video from text "
                "only, and 'a' gives it a picture.",
                "    Give 'a' a model that makes video from a picture, or remove its picture "
                "input.",
                "    To check a model: wfpy models inspect <org/name> --task image-to-video",
            ], said
            detail = said.splitlines()[4]
            assert detail.startswith("    Detail: ")
            assert detail.endswith(CANNOT_TAKE["t2v" if model == "wan" else "cog"])
        assert not (tmp_path / "out").exists()
    # A text-to-video agent of the same model is no refusal.
    assert _run(_video_flow(_director("wan", options=options)), tmp_path, source)["Video"]
    assert [e["path"] for e in _events(tmp_path, "from_pretrained")] == [
        str(_snapshot(tmp_path, "org/wan-t2v"))
    ]
    capsys.readouterr()
    # `models needed` reads the same agents.
    Path(source).write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="the cabin", transport="local", model="wan")\n'
        "class Animate:\n    class Ports:\n"
        '        Reference = Port[File](direction="in", ext=".png")\n'
        '        Video = Port[File](direction="out", ext=".gif")\n\n\n'
        '@workflow(inputs={"Reference": File}, outputs={"Video": File})\n'
        "def moved():\n    a = Animate()\n"
        '    connect("Reference", a.Reference)\n    connect(a.Video, "Video")\n'
    )
    assert _cli(monkeypatch, "models", "needed", source, "--json") == 1
    needed = json.loads(capsys.readouterr().out)
    assert needed["refused"] == ["wan"] and needed["startsRun"] is False
    (row,) = needed["needed"]
    assert row["referenceFrom"] == ["a"] and row["state"] == "ready"
    assert row["refusedAtLoad"]["image-to-video"].endswith(CANNOT_TAKE["t2v"])
    assert len(_events(tmp_path, "from_pretrained")) == 1


def _published_video(tmp_path: Path, model: str, **layout: Any) -> None:
    repo = tmp_path / "hub" / model.replace("/", "--")
    _video_pipeline(repo / "files", **layout)
    (repo / "commit").write_text(COMMIT)


def test_list_check_reads_what_a_load_refuses_with_no_process_of_a_model(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """``list --check`` over models whose notes hold, an image model, a video
    model with no image-to-video form (CogVideoX-2b) and one with it (Wan
    2.1 T2V), and a folder: each answered from its note or its folder with
    the standard library, no model's process started (no library
    imported); the Wan table says that a reference is refused at its load,
    a table being no agent, and the status is kept."""
    _publish(tmp_path, "org/vega")
    _published_video(tmp_path, "org/cog")
    _published_video(tmp_path, "org/wan-t2v", cls="WanPipeline", **WAN_T2V)
    tables = (
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
        '[models.cog]\nmodel = "org/cog"\n[models.wan]\nmodel = "org/wan-t2v"\n'
        + _video_model(tmp_path, "folder", cls="WanPipeline", **WAN_T2V)
    )
    source = _project(tmp_path, stub_python, tables)
    notes = Path(str(_ready_notes.notes_folder(os.environ)))
    before = set(notes.glob("*.json"))
    for name in ("vega", "cog", "wan"):
        assert _cli(monkeypatch, "models", "pull", name, "--workspace", source) == 0
    capsys.readouterr()
    # Each pull ended with its note: without one its look imports the library.
    assert len(set(notes.glob("*.json")) - before) == 3
    imported = len(_events(tmp_path, "diffusers.imported"))
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["models"]}
    assert len(_events(tmp_path, "diffusers.imported")) == imported
    assert all(rows[n]["ready"] for n in rows), rows
    assert "refusedAtLoad" not in rows["vega"] and "refusedAtLoad" not in rows["cog"]
    for name in ("wan", "folder"):
        # By the name of its table, not its repository's nor its folder's.
        said = rows[name]["refusedAtLoad"]["image-to-video"]
        assert said.startswith(f"{name}: ") and said.endswith(CANNOT_TAKE["t2v"])
    assert rows["folder"]["reason"] == "a folder, loaded where it is"
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    out = capsys.readouterr().out
    said = "a picture cannot use it. This model makes video from text only."
    assert out.count(said) == 2, out
    (refusal,) = rows["wan"]["refusals"]
    assert refusal == {
        "kind": "image-to-video", "agent": None, "agents": [], "model": "wan",
        "reason": "An agent that gives the model 'wan' a picture cannot use it. This model makes "
        "video from text only.",
        "fix": "Give such an agent a model that makes video from a picture, or remove its "
        "picture input.",
        "command": None, "check": "wfpy models inspect <org/name> --task image-to-video",
        "detail": rows["wan"]["refusedAtLoad"]["image-to-video"],
    }  # fmt: skip


def _moved_by(model: str) -> Any:
    @agent(prompt="the cabin", transport="local", model=model,
           options={"steps": 1, "frames": 9, "size": "64x64"})  # fmt: skip
    class Animate:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Video = Port[File](direction="out", ext=".gif")

    @workflow(inputs={"Reference": File}, outputs={"Video": File})
    def moved() -> None:
        a = Animate()
        connect("Reference", a.Reference)
        connect(a.Video, "Video")

    return moved


def test_a_reference_to_a_model_not_in_the_cache_is_refused_before_the_download(
    tmp_path: Path, stub_python: str
) -> None:
    """A run that may download a model its agent gives a reference it
    cannot take reads the hub's configs (as inspect does, no weight) and is
    refused before the download; a run that may not download it is told
    first that the model is missing, as before, and the hub is not asked."""
    from wfpy._models_needed import ModelsMissing

    _published_video(tmp_path, "org/wan-t2v", cls="WanPipeline", **WAN_T2V)
    source = _project(tmp_path, stub_python, '[models.wan]\nmodel = "org/wan-t2v"\n')
    picture = _picture(tmp_path, "cabin", 64, 48)
    with pytest.raises(ModelsMissing) as error:
        _run(_moved_by("wan"), tmp_path, source, {"Reference": picture},
             allow_model_download=True)  # fmt: skip
    said = str(error.value).splitlines()
    assert said[0] == "this run cannot start. Nothing was downloaded or loaded."
    assert said[1].startswith("  Agent 'a' cannot use the model 'wan'. This model makes video ")
    assert said[4].endswith(CANNOT_TAKE["t2v"])
    assert not _snapshot(tmp_path, "org/wan-t2v").exists()
    assert not _events(tmp_path, "from_pretrained")
    with pytest.raises(ModelsMissing) as missing:
        _run(_moved_by("wan"), tmp_path, source, {"Reference": picture})
    said = str(missing.value)
    assert said.startswith(
        "this run cannot start. Nothing was downloaded or loaded.\n"
        "  The model 'wan' (org/wan-t2v) is not on this machine."
    ), said
    assert "a picture" not in said
    assert not (tmp_path / "out").exists()


#: The words of a load whose class calls ftfy unguarded on a host without it.
NO_FTFY = "WanImageToVideoPipeline calls ftfy at every prompt without checking that it is installed"


def test_a_package_a_class_calls_unguarded_is_said_before_any_weight(
    tmp_path: Path,
    stub_python: str,
    no_ftfy_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    """Wan's image-to-video class calls ftfy at every prompt without
    diffusers' check (`CLASS_PACKAGES`): on a host without it, a load that
    makes that class (an agent that gives Wan 2.2 TI2V a reference, a
    model of that class) is refused (``engine-missing``) before any weight
    is read, with the line that installs it, and so are the check before a
    run, ``models needed`` and ``list --check``, the class's own package
    under ``packages`` and its form's under ``image-to-video``; a text
    agent of the same model, and a host with ftfy, load. The stand-in fails
    at its first prompt as the library does."""
    from wfpy._models_needed import ModelsMissing

    ti2v = _video_pipeline(tmp_path / "models" / "w", cls="WanPipeline", **WAN_TI2V)
    i2v = _video_pipeline(tmp_path / "models" / "i", cls="WanImageToVideoPipeline", **WAN_TI2V)
    with _stub_host(tmp_path, no_ftfy_python) as host:
        for folder, fields in ((ti2v, REFERENCE), (i2v, {})):
            with pytest.raises(ModelHostError) as error:
                host.request(_video_load(folder, **fields), timeout=60)
            assert error.value.code == "engine-missing"
            said = str(error.value)
            assert NO_FTFY in said and "would load and then fail at its first prompt" in said, said
            assert "is missing the Python package 'ftfy'" in said, said
            assert f"Install it with: {no_ftfy_python} -m pip install ftfy" in said
        host.request(_video_load(ti2v), timeout=60)
    assert [e["path"] for e in _events(tmp_path, "from_pretrained")] == [str(ti2v)]
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(ti2v, **REFERENCE), timeout=60)
    # The stand-in is the library's: without ftfy its first prompt fails.
    script = (
        "import diffusers\n"
        "p = diffusers.WanImageToVideoPipeline.__call__\n"
        "try:\n    p(None, image=None, prompt='x')\n"
        "except NameError as e:\n    print('NameError', e)\n"
        "except Exception as e:\n    print(type(e).__name__)\n"
    )
    ran = subprocess.run(
        [no_ftfy_python, "-I", "-c", script], capture_output=True, text=True, timeout=120,
        env={**os.environ, "WFPY_STUB_LOG": str(tmp_path / "stub.jsonl")},
    )  # fmt: skip
    assert "NameError name 'ftfy' is not defined" in ran.stdout, ran.stdout + ran.stderr
    # The check before a run, `models needed` and `list --check`.
    tables = (
        f'[models.w]\nmodel = {json.dumps(str(ti2v))}\n'
        f'[models.i]\nmodel = {json.dumps(str(i2v))}\n'
    )
    source = _project(tmp_path, no_ftfy_python, tables)
    picture = _picture(tmp_path, "cabin", 64, 48)
    with pytest.raises(ModelsMissing) as missing:
        _run(_moved_by("w"), tmp_path, source, {"Reference": picture})
    lines = str(missing.value).splitlines()
    assert lines[1:4] == [
        "  Agent 'a' cannot use the model 'w'. The model host 'default' is missing the Python "
        "package 'ftfy', which this model needs to make video from a picture.",
        "    Install it, or remove the picture input of 'a'.",
        f"    Install it with: {no_ftfy_python} -m pip install ftfy",
    ], lines
    assert lines[4].startswith("    Detail: ") and NO_FTFY in lines[4]
    assert not (tmp_path / "out").exists()
    assert _run(_video_flow(_director("w", options={"steps": 1, "frames": 9, "size": "64x64"})),
                tmp_path, source)["Video"]  # fmt: skip
    Path(source).write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="the cabin", transport="local", model="w")\n'
        "class Animate:\n    class Ports:\n"
        '        Reference = Port[File](direction="in", ext=".png")\n'
        '        Video = Port[File](direction="out", ext=".gif")\n\n\n'
        '@workflow(inputs={"Reference": File}, outputs={"Video": File})\n'
        "def moved():\n    a = Animate()\n"
        '    connect("Reference", a.Reference)\n    connect(a.Video, "Video")\n'
    )
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "needed", source, "--json") == 1
    needed = json.loads(capsys.readouterr().out)
    (row,) = needed["needed"]
    assert needed["refused"] == ["w"] and NO_FTFY in row["refusedAtLoad"]["image-to-video"]
    (refusal,) = row["refusals"]
    assert {k: refusal[k] for k in ("kind", "agent", "model", "command")} == {
        "kind": "image-to-video", "agent": "a", "model": "w",
        "command": f"{no_ftfy_python} -m pip install ftfy",
    }  # fmt: skip
    assert "refusedAtLoadParts" not in row
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["models"]}
    assert NO_FTFY in rows["w"]["refusedAtLoad"]["image-to-video"]
    assert NO_FTFY in rows["i"]["refusedAtLoad"]["packages"]
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    out = capsys.readouterr().out
    assert (
        "The model 'i' cannot load. The model host 'default' is missing the Python package "
        "'ftfy', which this model needs.\n"
    ) in out, out
    assert rows["i"]["refusals"][0]["kind"] == "packages"
    # A host with ftfy says nothing of it.
    _project(tmp_path, stub_python, tables)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["models"]}
    assert "refusedAtLoad" not in rows["w"] and "refusedAtLoad" not in rows["i"]


def _film_source(model: str) -> str:
    """A workflow file of one text-to-video agent of ``model``, as
    ``models needed`` reads it."""
    return (
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        f'@agent(prompt="{{in.Subject}}", transport="local", model="{model}")\n'
        "class Film:\n    class Ports:\n"
        '        Subject = Port[str](direction="in")\n'
        '        Video = Port[File](direction="out", ext=".gif")\n\n\n'
        '@workflow(inputs={"Subject": str}, outputs={"Video": File})\n'
        "def film():\n    f = Film()\n"
        '    connect("Subject", f.Subject)\n    connect(f.Video, "Video")\n'
    )


def test_a_text_agent_on_a_class_that_needs_a_missing_package_is_said_alike_everywhere(
    tmp_path: Path,
    stub_python: str,
    no_ftfy_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: Any,
) -> None:
    """A model whose own class calls ftfy unguarded (`CLASS_PACKAGES`), given
    to a text agent (nothing of its load asked), on a host without ftfy: a
    repository the run may download and a folder alike, the run is refused
    before any download or weight (the run's check reads the hub for every
    model it would download), and ``models needed`` says the same, with
    ``--sizes`` for the repository (without it the hub is not asked, and the
    repository says ``refusedUnread``); the estimate says it; on a host with
    ftfy all three start, and ``needed`` asks the hub nothing."""
    from wfpy._models_needed import ModelsMissing

    _published_video(tmp_path, "org/sky", cls="SkyReelsV2Pipeline", **WAN_TI2V)
    folder = _video_pipeline(tmp_path / "models" / "i", cls="SkyReelsV2Pipeline", **WAN_TI2V)
    tables = f'[models.hubi]\nmodel = "org/sky"\n[models.here]\nmodel = {json.dumps(str(folder))}\n'
    source = _project(tmp_path, no_ftfy_python, tables, download=True)
    options = {"steps": 1, "frames": 9, "size": "64x64"}
    for model in ("hubi", "here"):
        with pytest.raises(ModelsMissing) as error:
            _run(_video_flow(_director(model, exts=(".gif",), options=options)), tmp_path, source)
        lines = str(error.value).splitlines()
        assert lines[:3] == [
            "this run cannot start. Nothing was downloaded or loaded.",
            f"  Agent 'f' cannot use the model '{model}'. The model host 'default' is missing "
            "the Python package 'ftfy', which this model needs.",
            f"    Install it with: {no_ftfy_python} -m pip install ftfy",
        ], lines
        assert lines[3].startswith("    Detail: ftfy is not installed for ")
    assert not _snapshot(tmp_path, "org/sky").exists()
    assert not _events(tmp_path, "from_pretrained")
    monkeypatch.chdir(Path(source).parent)
    # A file of each model's own: one rewritten in place within the second,
    # at the same size, is read from its stale .pyc.
    films = {}
    for model in ("hubi", "here"):
        films[model] = str(Path(source).parent / f"film_{model}.py")
        Path(films[model]).write_text(_film_source(model))
        capsys.readouterr()
        for sizes in ((), ("--sizes",)):
            status = _cli(monkeypatch, "models", "needed", films[model], "--json", *sizes)
            said = json.loads(capsys.readouterr().out)
            (row,) = said["needed"]
            if model == "hubi" and not sizes:
                assert status == 0 and said["startsRun"] is True, said
                assert row["refusedUnread"].startswith("the hub was not asked"), row
                continue
            assert status == 1, said
            assert (said["startsRun"], said["refused"]) == (False, [model]), (sizes, said)
            (refusal,) = row["refusals"]
            assert (refusal["kind"], refusal["agent"]) == ("packages", None)
            assert refusal["agents"] == ["f"]
            assert "refusedUnread" not in row
    with _stub_host(tmp_path, no_ftfy_python) as host:
        reply = host.request(
            {"op": "estimate", "models": [_video_load(folder, key="i", name="i")]}, timeout=60
        )
    (estimate,) = reply["models"]
    assert estimate["weightsMb"] is None
    assert "is missing the Python package 'ftfy'" in estimate["why"], estimate
    # A host with ftfy: the run's check and `needed` start, the hub unasked.
    _project(tmp_path, stub_python, tables, download=True)
    looked = len(_events(tmp_path, "hub.model_info"))
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "needed", films["hubi"], "--json") == 0
    said = json.loads(capsys.readouterr().out)
    assert said["startsRun"] is True and "refusals" not in said["needed"][0], said
    assert len(_events(tmp_path, "hub.model_info")) == looked


def test_a_package_broken_at_its_import_is_said_before_any_weight(
    tmp_path: Path, no_ftfy_python: str
) -> None:
    """A package present but broken at its import passes a look at its spec,
    and the library's lazy module raises at the class's first use (the
    stand-in as diffusers 0.43.0: both Wan modules import ftfy where its
    spec is found): the load imports its classes first, its own and the
    form an agent's picture makes, and is refused (``engine-missing``)
    before any weight, in plain words with the library's after them."""
    site = subprocess.run(
        [no_ftfy_python, "-I", "-c", "import sysconfig; print(sysconfig.get_path('purelib'))"],
        check=True, capture_output=True, text=True, timeout=60,
    ).stdout.strip()  # fmt: skip
    broken = Path(site) / "ftfy"
    broken.mkdir()
    (broken / "__init__.py").write_text("raise RuntimeError('broken ftfy')\n")
    try:
        ti2v = _video_pipeline(tmp_path / "models" / "w", cls="WanPipeline", **WAN_TI2V)
        with _stub_host(tmp_path, no_ftfy_python) as host:
            with pytest.raises(ModelHostError) as error:
                host.request(_video_load(ti2v, **REFERENCE), timeout=60)
    finally:
        # The fixture's interpreter is the module's: left as it was.
        for cached in (broken / "__pycache__").glob("*.pyc"):
            cached.unlink()
        if (broken / "__pycache__").exists():
            (broken / "__pycache__").rmdir()
        (broken / "__init__.py").unlink()
        broken.rmdir()
    assert error.value.code == "engine-missing"
    said = str(error.value)
    assert "this model cannot load on model host" in said, said
    assert "A Python package of that host may be broken; reinstall it." in said
    assert (
        "Detail: diffusers.WanPipeline raised RuntimeError: Failed to import "
        "diffusers.pipelines.wan.pipeline_wan because of the following error (look up to see "
        "its traceback): broken ftfy"
    ) in said
    assert not _events(tmp_path, "from_pretrained")


def test_models_needed_says_the_runs_answer_with_sizes_and_unread_without(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """A model not in the cache that the run may download, given a
    reference its load refuses: the run is refused before the download;
    ``models needed --sizes`` reads the hub as the run does and says the
    same (``startsRun`` false, exit 1), and without ``--sizes``, which asks
    the hub nothing, it says ``refusedUnread``, not a start it cannot know."""
    from wfpy._models_needed import ModelsMissing

    _published_video(tmp_path, "org/wan-t2v", cls="WanPipeline", **WAN_T2V)
    source = _project(tmp_path, stub_python, '[models.wan]\nmodel = "org/wan-t2v"\n',
                      download=True)  # fmt: skip
    picture = _picture(tmp_path, "cabin", 64, 48)
    with pytest.raises(ModelsMissing) as error:
        _run(_moved_by("wan"), tmp_path, source, {"Reference": picture})
    assert str(error.value).splitlines()[4].endswith(CANNOT_TAKE["t2v"])
    Path(source).write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="the cabin", transport="local", model="wan")\n'
        "class Animate:\n    class Ports:\n"
        '        Reference = Port[File](direction="in", ext=".png")\n'
        '        Video = Port[File](direction="out", ext=".gif")\n\n\n'
        '@workflow(inputs={"Reference": File}, outputs={"Video": File})\n'
        "def moved():\n    a = Animate()\n"
        '    connect("Reference", a.Reference)\n    connect(a.Video, "Video")\n'
    )
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "needed", source, "--json", "--sizes") == 1
    sized = json.loads(capsys.readouterr().out)
    (row,) = sized["needed"]
    assert sized["startsRun"] is False and sized["refused"] == ["wan"]
    said = row["refusedAtLoad"]["image-to-video"]
    assert said.startswith("wan: ") and said.endswith(CANNOT_TAKE["t2v"])
    assert _cli(monkeypatch, "models", "needed", source, "--json") == 0
    plain = json.loads(capsys.readouterr().out)
    (row,) = plain["needed"]
    assert "refusedAtLoad" not in row and "--sizes" in row["refusedUnread"]
    assert not _snapshot(tmp_path, "org/wan-t2v").exists()
    assert not _events(tmp_path, "from_pretrained")


def test_a_part_at_a_dtype_its_class_does_not_take_refuses_the_run_before_any_weight(
    tmp_path: Path, stub_python: str, monkeypatch: pytest.MonkeyPatch, capsys: Any
) -> None:
    """A table whose dtype names a part its class does not cast to (an SDXL
    VAE) is refused by the check before a run, in a folder and before a
    download alike, by the load's words; `models needed` and `list --check`
    say it."""
    from wfpy._models_needed import ModelsMissing

    _publish(tmp_path, "org/vega")
    parts = 'dtype = { vae = "float32" }\n'
    hub = f'[models.hub]\nmodel = "org/vega"\nvariant = "fp16"\n{parts}'
    tables = hub + _folder_model(tmp_path, "here", parts)
    source = _project(tmp_path, stub_python, tables)
    for model in ("here", "hub"):
        with pytest.raises(ModelsMissing) as error:
            _run(_flow(_illustrator(model)), tmp_path, source, allow_model_download=True)
        said = str(error.value).splitlines()
        assert said[:3] == [
            "this run cannot start. Nothing was downloaded or loaded.",
            f"  Agent 'i' cannot use the model '{model}'. It cannot load its part 'vae' in "
            "float32.",
            f'    Give the model one dtype (dtype = "bfloat16" in [models.{model}]).',
        ], said
        assert said[3].startswith("    Detail: StableDiffusionXLPipeline does not cast "), said
    assert not _snapshot(tmp_path, "org/vega").exists()
    assert not _events(tmp_path, "from_pretrained")
    monkeypatch.chdir(Path(source).parent)
    capsys.readouterr()  # the run may have said that its check took long
    # 1: the hub's table is not in the cache; the folder's is, and its
    # dtype is said, a table being no agent.
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    rows = {r["name"]: r for r in json.loads(capsys.readouterr().out)["models"]}
    assert rows["here"]["ready"] and not rows["hub"]["ready"]
    assert "cannot run that part at a dtype" in rows["here"]["refusedAtLoad"]["dtype"]
    (said,) = rows["here"]["refusals"]
    assert (said["kind"], said["agent"], said["model"]) == ("dtype", None, "here")
    assert said["reason"] == (
        "The model 'here' cannot load as it is set up. It cannot load its part 'vae' in float32."
    )
    assert "refusedAtLoadParts" not in rows["here"]


def test_two_orders_of_the_same_dtype_parts_are_one_key(tmp_path: Path) -> None:
    """A table's parts written in two orders are one load: one key."""
    from wfpy import _generation_runtime as gen
    from wfpy import connectors

    keys = set()
    for order in ('vae = "float32", image_encoder = "float32"',
                  'image_encoder = "float32", vae = "float32"'):  # fmt: skip
        root = tmp_path / str(len(keys)) / "project"
        (root / ".wfpy").mkdir(parents=True)
        (root / ".wfpy" / "connectors.toml").write_text(
            f'[models.w]\nmodel = "org/w"\ndtype = {{ default = "float16", {order} }}\n'
        )
        table = connectors.load_models(str(root))["w"]
        keys.add(gen._model_key(table, "video", None, None))
    assert len(keys) == 1, keys


def _animate(options: dict[str, Any]) -> Any:
    @agent(prompt="the cabin, snow falling", transport="local", model="v", options=options)
    class Animate:
        class Ports:
            Reference = Port[File](direction="in", ext=".png")
            Video = Port[File](direction="out", ext=".gif")

    return Animate


def test_a_text_to_video_and_an_image_to_video_agent_of_one_table_share_one_load(
    tmp_path: Path, stub_python: str
) -> None:
    """One table of Wan 2.2 TI2V, an agent of each task: one load, the
    image-to-video form made of its modules for the agent with a
    reference."""
    options = {"steps": 1, "frames": 9, "size": "64x64"}
    film, animate = _director(exts=(".gif",), options=options), _animate(options)
    Subjects = _subjects("waves on a shore")

    @workflow(inputs={"Reference": File}, outputs={"Video": File, "Moved": File})
    def both() -> None:
        s, f, a = Subjects(), film(), animate()
        connect(s.Out, f.Subject)
        connect("Reference", a.Reference)
        connect(f.Video, "Video")
        connect(a.Video, "Moved")

    table = _video_model(tmp_path, cls="WanPipeline", **WAN_TI2V)
    picture = _picture(tmp_path, "cabin", 64, 48)
    source = _project(tmp_path, stub_python, table, WFPY_STUB_STEP_S=0.2)
    out = _run(both, tmp_path, source, {"Reference": picture})
    assert out["Video"] and out["Moved"]
    assert len(_events(tmp_path, "from_pretrained")) == 1
    assert [e["pipeline"] for e in _events(tmp_path, "pipe.made")] == ["WanImageToVideoPipeline"]
    calls = sorted((c["pipeline"], c["image"]) for c in _events(tmp_path, "pipe.call"))
    assert calls == [("WanImageToVideoPipeline", [64, 48, "RGB"]), ("WanPipeline", None)]
    # The two forms share the model's modules, so their calls take turns:
    # each call's steps and decode end before the other call begins.
    said = [e["event"] for e in _log(tmp_path) if e["event"] in ("pipe.call", "pipe.decoded")]
    assert said == ["pipe.call", "pipe.decoded"] * 2


def test_a_part_at_a_dtype_of_its_own_is_loaded_where_the_pipeline_casts_to_it(
    tmp_path: Path, stub_python: str
) -> None:
    """Wan's VAE in float32, the rest in float16: the load gives diffusers a
    dtype by part with its default, the weights are counted at each part's
    dtype, the reply says the parts, and the call decodes in float32. A part
    the pipeline has not, a part its class does not cast to, and a part of
    a class that casts to none (SDXL's VAE) are refused before any weight is
    read, in words naming the parts that can."""
    wan = _video_pipeline(tmp_path / "models" / "wan", cls="WanPipeline", **WAN_T2V)
    xl = _pipeline(tmp_path / "models" / "xl")
    refused: dict[str, ModelHostError] = {}
    with _stub_host(tmp_path, stub_python) as host:
        whole = host.request(_video_load(wan, dtype="float16"), timeout=60)
        parted = host.request(
            _video_load(wan, key="parted", dtype={"default": "float16", "vae": "float32"}),
            timeout=60,
        )
        request = _video_generate(tmp_path, wan, {"steps": 1, "size": "64x48", "frames": 5})
        host.request({**request, "key": "parted"}, timeout=60)
        for name, folder, load in (
            ("absent", wan, _video_load(wan, key="a", dtype={"image_encoder": "float32"})),
            ("uncast", wan, _video_load(wan, key="b", dtype={"text_encoder": "float32"})),
            ("xl", xl, _load(xl, key="c", dtype={"default": "float16", "vae": "float32"})),
        ):
            with pytest.raises(ModelHostError) as error:
                host.request(load, timeout=60)
            refused[name] = error.value
    # Stored in float16: the VAE's 1 MiB is 2 at float32.
    assert (whole["weightsMb"], parted["weightsMb"]) == (6, 7)
    facts = parted["record"]
    assert (facts["dtype"], facts["dtypeParts"]) == ("float16", {"vae": "float32"})
    loads = _events(tmp_path, "from_pretrained")
    assert len(loads) == 2  # the refused ones read no weight
    assert loads[1]["torch_dtype"] == {"default": "torch.float16", "vae": "torch.float32"}
    (call,) = _events(tmp_path, "pipe.call")
    assert (call["dtype"], call["vae_dtype"]) == ("torch.float16", "torch.float32")
    assert {e.code for e in refused.values()} == {"bad-options"}
    assert str(refused["absent"]).endswith(
        "the table sets a dtype for the part 'image_encoder', but this model has no part "
        "'image_encoder'. Its parts are: scheduler, text_encoder, tokenizer, transformer, vae."
    )
    assert (
        "the table sets a dtype for the part 'text_encoder', but this model cannot run that "
        'part at a dtype of its own. Give the model one dtype instead (dtype = "bfloat16" in '
        "[models.m]). Detail: WanPipeline does not cast between its text_encoder and the next "
        "part, so a part at another dtype fails at the first call or is cast back; of its "
        "parts only vae can have a dtype of its own."
    ) in str(refused["uncast"])
    assert (
        "Detail: StableDiffusionXLPipeline does not cast between its vae and the next part, so "
        "a part at another dtype fails at the first call or is cast back; none of its parts "
        "can have a dtype of its own."
    ) in str(refused["xl"])


def test_a_tables_dtype_by_part_reaches_the_load_and_its_line(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    table = 'dtype = { default = "float16", vae = "float32" }'
    source = _project(
        tmp_path, stub_python, _video_model(tmp_path, cls="WanPipeline", table=table, **WAN_T2V)
    )
    options = {"steps": 1, "frames": 5, "size": "64x48"}
    _run(_video_flow(_director(exts=(".gif",), options=options), (".gif",)), tmp_path, source)
    (load,) = _events(tmp_path, "from_pretrained")
    assert load["torch_dtype"] == {"default": "torch.float16", "vae": "torch.float32"}
    (call,) = _events(tmp_path, "pipe.call")
    assert call["vae_dtype"] == "torch.float32"
    assert "float16, vae at float32 on " in capsys.readouterr().out


def test_a_blank_video_names_the_dtypes_in_force_and_the_parts_that_can_differ(
    tmp_path: Path, stub_python: str
) -> None:
    wan = _video_pipeline(tmp_path / "models" / "wan", cls="WanPipeline", **WAN_T2V)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NONFINITE="overflow") as host:
        host.request(_video_load(wan, dtype={"default": "float16", "vae": "bfloat16"}), timeout=60)
        request = _video_generate(tmp_path, wan, {"steps": 1, "size": "64x48", "frames": 5})
        with pytest.raises(ModelHostError) as blank:
            host.request({**request, "prompt": "overflow"}, timeout=60)
    assert blank.value.code == "blank-output"
    assert (
        "the model's numbers were not finite at float16, vae at bfloat16; set dtype = "
        '"float32" (or "bfloat16", where the device runs it) in [models.m], or only a part of '
        'it (vae), as in dtype = { default = "float16", vae = "float32" }. The model stays loaded'
    ) in str(blank.value)


def test_a_video_shift_is_its_calls_and_wans_frames_rule_is_said(
    tmp_path: Path, stub_python: str
) -> None:
    """Wan's UniPC on flow sigmas reads the shift as flow_shift: the calls of
    one generation have it, the next generation the config's own (3.0).
    A frame count Wan rounds is said with its rule."""
    wan = _video_pipeline(tmp_path / "models" / "wan", cls="WanPipeline", **WAN_T2V)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(wan), timeout=60)
        options = {"steps": 1, "size": "64x48", "frames": 8, "shift": 8.0}
        shifted = host.request(
            _video_generate(tmp_path, wan, options, exts=(".gif", ".gif")), timeout=60
        )
        host.request(_video_generate(tmp_path, wan, {"steps": 1, "size": "64x48"}), timeout=60)
    calls = [c["scheduler"] for c in _events(tmp_path, "pipe.call")]
    assert [(c["_class_name"], c["flow_shift"]) for c in calls] == [
        ("UniPCMultistepScheduler", 8.0), ("UniPCMultistepScheduler", 8.0),
        ("UniPCMultistepScheduler", 3.0),
    ]  # fmt: skip
    facts = shifted["record"]
    assert facts["framesAsked"] == 8 and shifted["outputs"][0]["framesMade"] == 9
    assert facts["framesRule"] == (
        "WanPipeline gives back as asked a count that is 4 times a whole number plus one "
        "(1, 5, 9, 13, ..., 81), and makes n // 4 * 4 + 1 of any other"
    )


def test_the_image_form_rule_is_the_librarys(tmp_path: Path, stub_python: str) -> None:
    """What the engine's rule refuses is what the stand-in (and the library
    it copies) fails on at its first step, and what it lets through runs:
    the pipeline made as the engine makes it, called without its check."""
    script = (
        "import json, sys\n"
        "import diffusers\n"
        "sys.path.insert(0, sys.argv[2])\n"
        "import _model_host\n"
        "h = _model_host.FolderEngine(sys.argv[3])._load_code()\n"
        "from PIL import Image\n"
        "said = {}\n"
        "for name, folder in json.loads(sys.argv[1]).items():\n"
        "    pipe = diffusers.WanPipeline.from_pretrained(folder)\n"
        "    made = h._made_of_its_modules(diffusers.WanImageToVideoPipeline, pipe)\n"
        "    why = h._image_form_refused('WanImageToVideoPipeline', pipe.config,\n"
        "        [pipe.transformer.config], pipe.vae.config)\n"
        "    try:\n"
        "        made(image=Image.new('RGB', (64, 48)), prompt='p', height=48, width=64,\n"
        "             num_frames=5, num_inference_steps=1)\n"
        "        ran = True\n"
        "    except Exception:\n"
        "        ran = False\n"
        "    said[name] = [why is None, ran]\n"
        "print(json.dumps(said))\n"
    )
    cases = {
        "ti2v": WAN_TI2V,
        "t2v": WAN_T2V,
        "concat": {"transformer": {"in_channels": 36}, "vae": {"z_dim": 16}},
        "embeds": {**WAN_TI2V, "transformer": {"in_channels": 48, "image_dim": 1280}},
        "wide": {**WAN_TI2V, "transformer": {"in_channels": 16}},
    }
    folders = {
        name: str(_video_pipeline(tmp_path / name, cls="WanPipeline", **layout))
        for name, layout in cases.items()
    }
    env = {**_child_env(tmp_path), "WFPY_STUB_LOG": str(tmp_path / "stub.jsonl")}
    done = subprocess.run(
        [
            stub_python, "-c", script, json.dumps(folders),
            str(Path(host_program.__file__).parent), diffusers_engine.FOLDER,
        ],
        capture_output=True, text=True, env=env, timeout=60, check=False,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    said = json.loads(done.stdout.strip().splitlines()[-1])
    assert said == {
        "ti2v": [True, True],
        "t2v": [False, False],
        "concat": [True, True],
        "embeds": [False, False],
        "wide": [False, False],
    }


def test_an_mp4_needs_the_video_extra_and_is_refused_before_a_step(
    tmp_path: Path, stub_python: str, no_video_python: str
) -> None:
    """Without imageio diffusers would fall back to OpenCV, and without an
    ffmpeg it raises after the steps: the engine says what is missing before
    the first step. A .gif needs Pillow alone."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, no_video_python) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as missing:
            host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
        gif = host.request(_video_generate(tmp_path, folder, {"steps": 1}, (".gif",)), timeout=60)
    assert missing.value.code == "engine-missing"
    assert "it needs imageio and imageio-ffmpeg, which are not installed" in str(missing.value)
    assert "install wfpy[video] in it" in str(missing.value)
    assert gif["outputs"][0]["frames"] == 49
    assert len(_events(tmp_path, "pipe.call")) == 1
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NO_FFMPEG=1) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as no_exe:
            host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
    assert no_exe.value.code == "engine-missing"
    said = str(no_exe.value)
    assert "the package imageio-ffmpeg is installed there, and gives no ffmpeg. Install" in said
    assert "Detail: RuntimeError: No ffmpeg exe could be found" in said
    assert "pip install" not in said and "wfpy[video]" not in said
    assert len(_events(tmp_path, "pipe.call")) == 1


def test_a_sentencepiece_tokenizer_without_its_packages_is_engine_missing(
    tmp_path: Path,
    stub_python: str,
    no_sentencepiece_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """transformers reads a tokenizer of one SentencePiece file through
    sentencepiece and protobuf, and without them says ``tiktoken`` is
    required: the engine names the two packages and the extra before any
    weight is read, and ``wfpy models list --check`` says it too. A model
    with a tokenizer.json, or a host with the packages, loads."""
    spiece = _video_pipeline(tmp_path / "models" / "v")
    fast = _video_pipeline(tmp_path / "models" / "fast", tokenizer="json")
    with _stub_host(tmp_path, no_sentencepiece_python) as host:
        # A run's estimate has no figure for a model that its load refuses.
        asked = {"op": "estimate", "models": [_video_load(spiece), _video_load(fast)]}
        (no, yes) = host.request(asked, timeout=60)["models"]
        with pytest.raises(ModelHostError) as err:
            host.request(_video_load(spiece), timeout=60)
        host.request(_video_load(fast), timeout=60)
    assert err.value.code == "engine-missing"
    said = str(err.value)
    assert (no["weightsMb"], no["why"]) == (None, said) and yes["weightsMb"] > 0
    assert "its tokenizer is a SentencePiece file (tokenizer/spiece.model) with no" in said
    assert "tokenizer.json, which transformers reads only through sentencepiece and" in said
    assert "protobuf; they are not installed for the interpreter of host" in said
    assert "install wfpy[local] in it (or sentencepiece protobuf" in said
    assert [e["path"] for e in _events(tmp_path, "from_pretrained")] == [str(fast)]
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(spiece), timeout=60)
    # The check of a model in the cache, pulled by a host with the packages.
    repo = tmp_path / "hub" / "zai-org--CogVideoX-2b"
    _video_pipeline(repo / "files")
    (repo / "commit").write_text(COMMIT)
    table = '[models.cog]\nmodel = "zai-org/CogVideoX-2b"\n'
    source = _project(tmp_path, stub_python, table, download=True)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "cog") == 0
    _project(tmp_path, no_sentencepiece_python, table)
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    assert "which transformers reads only through sentencepiece and protobuf" in (
        capsys.readouterr().out
    )


def test_a_video_pipeline_that_cannot_be_cancelled_is_refused(
    tmp_path: Path, stub_python: str
) -> None:
    folder = _video_pipeline(tmp_path / "models" / "h", cls="HunyuanVideo15Pipeline")
    with _stub_host(tmp_path, stub_python) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_video_load(folder), timeout=60)
    assert err.value.code == "unsupported-pipeline"
    assert "HunyuanVideo15Pipeline takes no callback_on_step_end" in str(err.value)
    assert _events(tmp_path, "from_pretrained") == []


def test_an_image_agent_on_a_video_model_is_told_so(tmp_path: Path, stub_python: str) -> None:
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folder, variant=None), timeout=60)
    assert err.value.code == "unsupported-pipeline"
    says = "the model is a video model (CogVideoXPipeline), and the agent's output ports are images"
    assert says in str(err.value)


def test_a_video_refuses_a_sampler_and_the_engine_s_own_arguments(
    tmp_path: Path, stub_python: str
) -> None:
    """Refused by the engine as by the decorator: a sampler (no scheduler of
    wfpy's table fits a video model's), and in ``extra`` an argument the
    engine sets."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    errors = {}
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        for name, change in {
            "sampler": {"options": {"sampler": "euler"}},
            "num_frames": {"options": {"extra": {"num_frames": 9}}},
            "videos": {"options": {"extra": {"num_videos_per_prompt": 2}}},
        }.items():
            with pytest.raises(ModelHostError) as err:
                host.request({**_video_generate(tmp_path, folder, {}), **change}, timeout=60)
            errors[name] = err.value
    assert {e.code for e in errors.values()} == {"bad-options"}
    assert str(errors["sampler"]).startswith(
        "the diffusers engine takes no option sampler for a video; it takes size, steps, "
    )
    assert "options['extra'] gives num_frames, which the engine sets itself" in str(
        errors["num_frames"]
    )
    assert "gives num_videos_per_prompt, which the engine sets itself" in str(errors["videos"])
    assert _events(tmp_path, "pipe.call") == []


def test_a_video_has_no_name_of_its_own_before_every_video_is_made(
    tmp_path: Path, stub_python: str
) -> None:
    """While the second port's call is held, the first port's video is under a
    hidden name with the ending of its own; both have their names once both
    are made, and each says the time of its own call."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    gate, out = tmp_path / "gate", tmp_path / "out"
    gate.mkdir()
    out.mkdir()

    def names() -> list[str]:
        return sorted(path.name for path in out.iterdir())

    held = {"WFPY_STUB_GATE": gate, "WFPY_STUB_GATED": "call-2"}
    with _stub_host(tmp_path, stub_python, **held) as host:
        host.request(_video_load(folder), timeout=60)
        request = _video_generate(out, folder, {"steps": 1}, (".mp4", ".gif"))
        making = host.submit(request)
        assert _until(lambda: (gate / "call-2.reached").exists())
        assert names() == [".v0.part.mp4"]
        (gate / "call-2.open").touch()
        reply = host.wait(making, 60)
        host.forget(making)
    assert names() == ["v0.mp4", "v1.gif"]
    assert [item["path"] for item in reply["outputs"]] == [o["path"] for o in request["outputs"]]
    assert all(type(item["ms"]) is int for item in reply["outputs"])


def test_a_video_that_the_disk_refuses_leaves_none_and_keeps_its_model(
    tmp_path: Path, stub_python: str
) -> None:
    """The second port's folder takes no file: the first port's video, written
    well, is not left either, and the model is not loaded again."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    request = _video_generate(tmp_path, folder, {"steps": 1}, (".gif", ".gif"))
    (tmp_path / "shut").mkdir(mode=0o500)
    request["outputs"][1]["path"] = str(tmp_path / "shut" / "v1.gif")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError, match="PermissionError") as err:
            host.request(request, timeout=60)
        left = [path.name for path in tmp_path.iterdir() if path.suffix == ".gif"]
        host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
    assert (err.value.code, err.value.released, left) == ("failed", False, [])
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_negative_prompt_cogvideox_drops_is_said(tmp_path: Path, stub_python: str) -> None:
    """CogVideoX decides its guidance inside its call (``guidance_scale >
    1.0``) and has no attribute that says it: the engine reads the call's."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        request = {**_video_generate(tmp_path, folder, {"steps": 1}), "negativePrompt": "blur"}
        default = host.request(request, timeout=60)
        unguided = {**request, "options": {"steps": 1, "guidance": 1.0}}
        dropped = host.request(unguided, timeout=60)
    assert "notes" not in default
    [said] = dropped["notes"]
    assert said.startswith(
        "the negative prompt was not used: CogVideoXPipeline ran without classifier-free guidance "
        "at guidance 1, "
    ), said
    assert [c["negative_prompt"] for c in _events(tmp_path, "pipe.call")] == ["blur", "blur"]


def test_a_video_of_one_colour_is_not_delivered(tmp_path: Path, stub_python: str) -> None:
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_NONFINITE="overflow") as host:
        host.request(_video_load(folder), timeout=60)
        request = {**_video_generate(tmp_path, folder, {"steps": 1}), "prompt": "overflow"}
        with pytest.raises(ModelHostError) as err:
            host.request(request, timeout=60)
        # The pipeline did not raise: the model is kept.
        assert host.request(_video_load(folder), timeout=60)["loadMs"] == 0
    assert err.value.code == "blank-output"
    assert "made a video whose 49 frames are each of one colour" in str(err.value)
    assert not (tmp_path / "v0.mp4").exists()


def test_models_pull_and_list_take_a_video_model(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    repo = tmp_path / "hub" / "zai-org--CogVideoX-2b"
    _video_pipeline(repo / "files")
    (repo / "commit").write_text(COMMIT)
    source = _project(tmp_path, stub_python, '[models.cog]\nmodel = "zai-org/CogVideoX-2b"\n')
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "cog") == 0
    assert re.search(r"cog: pulled: \d+ files, [\d,]+ MB, in ", capsys.readouterr().out)
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    assert "in the cache" in capsys.readouterr().out
    folder = _snapshot(tmp_path, "zai-org/CogVideoX-2b")
    assert (folder / "tokenizer" / "spiece.model").exists()
    assert (folder / "transformer" / "diffusion_pytorch_model.safetensors").exists()


@pytest.mark.parametrize("fails", ["step", "step-value", "decode", "decode-value"])
def test_a_video_pipeline_that_raised_is_released_and_loaded_again(
    tmp_path: Path, stub_python: str, fails: str
) -> None:
    """A video pipeline that raised once a step has run, in its steps or in
    its decode, is not called again: the model is released, and the next
    generation loads it again and generates. A ValueError then is such an
    error too."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(
        tmp_path, stub_python, WFPY_STUB_VIDEO_FAILS=fails, WFPY_STUB_VIDEO_FAILS_ABOVE=9
    ) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_video_generate(tmp_path, folder, {"steps": 3}), timeout=60)
        (failed,) = _events(tmp_path, "pipe.failed")
        assert host.request(_video_load(folder), timeout=60)["loadMs"] >= 1
        request = _video_generate(tmp_path, folder, {"steps": 1, "frames": 9})
        reply = host.request(request, timeout=60)
    assert failed["at"] == fails.split("-")[0]
    assert err.value.code == "failed"
    kind = "ValueError" if fails.endswith("value") else "RuntimeError"
    assert str(err.value).startswith(f"CogVideoXPipeline raised {kind}: the stand-in's ")
    assert err.value.released
    assert len(_events(tmp_path, "from_pretrained")) == 2
    assert reply["outputs"][0]["frames"] == 9


@pytest.mark.parametrize("fails", ["oom", "error"])
def test_an_error_as_a_video_is_written_keeps_the_model(
    tmp_path: Path, stub_python: str, fails: str
) -> None:
    """It is none of the pipeline's, which has ended its call: memory, as a
    frame is made for the encoder, and an error of the encoder's own."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WRITE_FAILS=fails) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)
        assert not list(tmp_path.glob("v*.mp4")) and not list(tmp_path.glob(".v*"))
        assert host.request(_video_generate(tmp_path, folder, {"steps": 1}), timeout=60)["outputs"]
    assert not err.value.released
    if fails == "oom":
        assert err.value.code == "out-of-memory"
        assert "ran out of memory generating with" in str(err.value)
    else:
        assert err.value.code == "failed"
        said = "the file of 'V0' was not written: RuntimeError: the stand-in's encoder failed"
        assert str(err.value).startswith(said)
    assert len(_events(tmp_path, "from_pretrained")) == 1


def test_a_picture_that_cannot_be_written_is_said_by_its_output(
    tmp_path: Path, stub_python: str
) -> None:
    """The system's error names no file, and an agent may have several."""
    folder = _pipeline(tmp_path / "models" / "m")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WRITE_FAILS="disk") as host:
        host.request(_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_generate(tmp_path, folder, 1), timeout=60)
    said = "the file of 'Image' was not written: OSError: [Errno 27] File too large"
    assert (str(err.value), err.value.released) == (said, False)


def test_a_video_pipeline_s_refusal_before_a_step_keeps_the_model(
    tmp_path: Path, stub_python: str
) -> None:
    """A ValueError before the first step is the pipeline's check of the
    options: said as such, and the model kept."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(
        tmp_path, stub_python, WFPY_STUB_VIDEO_FAILS="before", WFPY_STUB_VIDEO_FAILS_ABOVE=9
    ) as host:
        host.request(_video_load(folder), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_video_generate(tmp_path, folder, {"steps": 3}), timeout=60)
        assert host.request(_video_load(folder), timeout=60)["loadMs"] == 0
    assert err.value.code == "bad-options"
    assert "CogVideoXPipeline refused the options: the stand-in's check refused the call" in str(
        err.value
    )
    assert len(_events(tmp_path, "from_pretrained")) == 1


@pytest.mark.parametrize(
    ("cls", "fps", "origin"),
    [
        # Each family's rate is the one diffusers' own example writes.
        ("CogVideoXPipeline", 8, "family"),
        ("CogVideoXImageToVideoPipeline", 8, "family"),
        ("WanPipeline", 16, "family"),
        ("SanaVideoPipeline", 16, "family"),
        # LTX's call takes its frame rate, 25 by default: the file's.
        ("LTXPipeline", 25, "call"),
        # Any other pipeline: wfpy's own 8, said as such.
        ("StubVideoPipelineWithoutTiling", 8, "wfpy"),
    ],
)
def test_a_video_without_fps_plays_at_its_family_s_rate(
    tmp_path: Path, stub_python: str, cls: str, fps: int, origin: str
) -> None:
    folder = _video_pipeline(tmp_path / "models" / cls, cls=cls)
    picture = _picture(tmp_path, "first", 64, 64)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        request = _video_generate(tmp_path, folder, {"steps": 1, "frames": 9, "size": "64x64"})
        if "ImageToVideo" in cls:
            request["inputs"] = {"reference": picture}
        reply = host.request(request, timeout=60)
    (item,) = reply["outputs"]
    (written,) = _events(tmp_path, "video.write")
    assert item["fps"] == written["fps"] == fps
    assert item["fpsFrom"] == origin


def test_the_run_says_a_rate_that_is_wfpys_own(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    source = _project(
        tmp_path, stub_python, _video_model(tmp_path, cls="StubVideoPipelineWithoutTiling")
    )
    options = {"steps": 1, "frames": 9, "size": "64x48"}
    _run(_video_flow(_director(options=options)), tmp_path, source)
    assert (
        "generated Video: 64x48, 9 frames at 8 fps (wfpy's default rate: the model's card names "
        "the rate it was made for; set options['fps'])"
    ) in capsys.readouterr().out


def test_a_video_pipeline_that_takes_no_prompt_is_refused_at_load(
    tmp_path: Path, stub_python: str
) -> None:
    """Stable Video Diffusion makes a video of an image alone: its call takes
    no prompt, which a video agent gives. Refused before any weight is read,
    not as a failure inside the call after a whole load."""
    folder = _video_pipeline(tmp_path / "models" / "svd", cls="StableVideoDiffusionPipeline")
    with _stub_host(tmp_path, stub_python) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_video_load(folder), timeout=60)
    assert err.value.code == "unsupported-pipeline"
    assert (
        "This model takes no prompt, and a wfpy agent always gives one. It makes a video from a "
        "picture alone. Choose another model. Detail: StableVideoDiffusionPipeline's call takes "
        "no prompt."
    ) in str(err.value)
    assert _events(tmp_path, "from_pretrained") == []


def test_sana_video_makes_the_size_asked(tmp_path: Path, stub_python: str) -> None:
    """Sana Video's call bins a size to its own table and resizes the frames
    back: 512 by 512 would be made at 624 by 624, which its own check refuses,
    and 1280 by 704 at 832 by 480 and scaled up. The engine turns the binning
    off, and refuses it in ``extra``."""
    folder = _video_pipeline(tmp_path / "models" / "s", cls="SanaVideoPipeline")
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(folder), timeout=60)
        made = {}
        for size in ("512x512", "1280x704"):
            options = {"steps": 1, "frames": 5, "size": size}
            made[size] = host.request(_video_generate(tmp_path, folder, options), timeout=60)
        with pytest.raises(ModelHostError) as err:
            options = {"steps": 1, "extra": {"use_resolution_binning": True}}
            host.request(_video_generate(tmp_path, folder, options), timeout=60)
    calls = _events(tmp_path, "pipe.call")
    assert [(c["width"], c["height"], c["binned"]) for c in calls] == [
        (512, 512, None),
        (1280, 704, None),
    ]
    assert [(r["outputs"][0]["width"], r["outputs"][0]["height"]) for r in made.values()] == [
        (512, 512),
        (1280, 704),
    ]
    assert err.value.code == "bad-options"
    assert "options['extra'] gives use_resolution_binning, which the engine sets itself" in str(
        err.value
    )


def test_each_port_s_line_gives_its_own_time(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """Each output port is a call of its own: its time is that call's and
    its write's, not the whole generation's, in the reply as on its line."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STEP_S=0.2) as host:
        host.request(_video_load(folder), timeout=60)
        options = {"steps": 2, "frames": 9, "size": "64x48"}
        request = _video_generate(tmp_path, folder, options, (".mp4", ".gif"))
        reply = host.request(request, timeout=60)
    mine = [item["ms"] for item in reply["outputs"]]
    assert all(ms >= 400 for ms in mine) and sum(mine) <= reply["inferenceMs"], reply
    # On the run's line: two ports of one step of 1.5 s, each said at its
    # own time, the whole generation's being at least 3 s.
    source = _project(tmp_path, stub_python, _video_model(tmp_path), WFPY_STUB_STEP_S=1.5)
    exts = (".mp4", ".mp4")
    options = {"steps": 1, "frames": 9, "fps": 8, "size": "64x48"}
    _run(_video_flow(_director(exts=exts, options=options), exts), tmp_path, source)
    said = r"generated Video1?: 64x48, 9 frames at 8 fps, seed \d+, ([\d.]+) s \("
    times = [float(s) for s in re.findall(said, capsys.readouterr().out)]
    assert len(times) == 2 and all(1.5 <= s < 3 for s in times), times


def test_a_gif_says_the_rate_and_the_frames_its_file_holds(
    tmp_path: Path, stub_python: str
) -> None:
    """A GIF holds a frame's time in hundredths of a second: 8 fps is 12
    hundredths, 8.33 frames a second; 10 fps is held as asked. Pillow writes
    a frame equal to the one before it as one frame: a still video is one
    frame in the file. A rate above 100 cannot be held, and is refused."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    replies = {}
    with _stub_host(tmp_path, stub_python, WFPY_STUB_STILL_VIDEO=1) as host:
        host.request(_video_load(folder), timeout=60)
        for fps in (8, 10):
            options = {"steps": 1, "frames": 9, "fps": fps, "size": "64x48"}
            request = _video_generate(tmp_path, folder, options, (".gif",))
            replies[fps] = host.request(request, timeout=60)["outputs"][0]
        with pytest.raises(ModelHostError) as err:
            options = {"steps": 1, "frames": 9, "fps": 120, "size": "64x48"}
            host.request(_video_generate(tmp_path, folder, options, (".gif",)), timeout=60)
    assert (replies[8]["fps"], replies[8]["fileFps"]) == (8, 8.33)
    assert replies[10]["fps"] == 10 and "fileFps" not in replies[10]
    assert (replies[8]["frames"], replies[8]["framesMade"]) == (1, 9)
    # The length the file plays: every frame made, the merged ones in it.
    assert replies[8]["seconds"] == 1.08
    # Nine frames of 125 ms merged: 1125 ms, held as 112 hundredths.
    assert [g["centiseconds"] for g in _events(tmp_path, "gif.save")] == [[112], [90]]
    assert err.value.code == "bad-options"
    assert "a .gif holds a frame's time in hundredths of a second, so no rate above 100" in str(
        err.value
    )
    figures = gen._video_figures(replies[8], None, None)
    assert figures == (
        ", 1 frames in the file (9 made; a GIF merges a frame equal to the one before it) at "
        "8.33 fps (8 asked; a GIF holds a frame's time in hundredths of a second)"
    )


def test_a_cancel_in_the_decode_is_said_as_such(tmp_path: Path, stub_python: str) -> None:
    """The decode cannot be interrupted: a cancel that lands in it ends the
    generation once the video is decoded and written. The run says the
    generation was cancelled after its last step, and keeps nothing."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    generations = _client_module.Generations()
    caught: list[BaseException] = []
    with _stub_host(tmp_path, stub_python, WFPY_STUB_DECODE_S=2) as host:
        request = _video_generate(tmp_path, folder, {"steps": 1, "frames": 9, "size": "64x48"})

        def go() -> None:
            try:
                generate(host, _video_load(folder), request, timeout_s=60, generations=generations)
            except BaseException as exc:  # noqa: BLE001 - the test reads it
                caught.append(exc)

        thread = threading.Thread(target=go, daemon=True)
        thread.start()
        deadline = time.monotonic() + 60
        while not _events(tmp_path, "pipe.decoding") and time.monotonic() < deadline:
            time.sleep(0.02)
        generations.interrupt()
        thread.join(60)
        assert not thread.is_alive()
    (error,) = caught
    assert isinstance(error, _client_module.ModelHostInterrupted)
    assert str(error) == (
        "the run was interrupted; the generation was cancelled after its last step, while what "
        "it made was decoded and written, and nothing of it was kept"
    )
    assert _events(tmp_path, "pipe.decoded") and not (tmp_path / "v0.mp4").exists()


# ── Residency: a model released for room, and the run's estimate ────────


def test_a_model_released_for_room_gives_its_memory_back_and_its_lora_comes_back(
    tmp_path: Path, stub_python: str
) -> None:
    """A load that needs an idle model's room releases it, and the device
    gets its memory back; the model's next firing loads it again, and its
    LoRA with it, which a model released keeps nothing of."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "ab"}
    lora = _lora(tmp_path / "loras" / "style.safetensors")
    with _stub_host(
        tmp_path, stub_python, {"memory_mb": 1000}, WFPY_STUB_WEIGHTS_MB=502, WFPY_STUB_CALL_MB=100
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        first = _lora_request(tmp_path, folders["a"], lora)
        first["key"] = "a"
        host.request(first, timeout=60)
        made = host.request(_load(folders["b"], key="b", name="b"), timeout=60)["madeRoom"]
        assert [m["name"] for m in made] == ["a"]
        # a's weights and its LoRA's are given back to the device: a's
        # process stays, empty, and holds nothing of it.
        assert made[0]["memoryNow"] == "PyTorch in the model's process holds 0 MB of cuda:0 now"
        assert _alive(a["pid"])
        assert made[0]["weightsMb"] == 502 + LORA_MB
        reloaded = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        again = _lora_request(tmp_path, folders["a"], lora)
        again["key"] = "a"
        reply = host.request(again, timeout=60)
    assert [m["name"] for m in reloaded["madeRoom"]] == ["b"]
    assert reloaded["reload"]["why"] == "to make room for 'b'"
    assert reply["adaptersLoaded"][0]["name"] == "style"
    assert len(_events(tmp_path, "pipe.load_lora")) == 2
    # The second call ran with the LoRA on, as the first did.
    assert _loras(tmp_path)[-1] == _loras(tmp_path)[0] != {}


def test_the_estimate_reads_the_weights_from_the_files_and_the_room_from_the_device(
    tmp_path: Path, stub_python: str
) -> None:
    """Without memory_mb, on CUDA: the room is the device's free memory and
    what the host's PyTorch holds unused, less the headroom; a model's
    weights are read from its files at the dtype it would load at, and one
    not in the cache is said as such, not guessed. Nothing is loaded."""
    folder = _pipeline(tmp_path / "models" / "a", unet_mb=1500)
    missing = {**_load(folder, key="hub", name="hub"), "model": "org/not-here"}
    models = [_load(folder, key="a", name="a"), missing, _load(folder, key="off", offload="model")]
    with _stub_host(tmp_path, stub_python, WFPY_STUB_FREE_MB=3000) as host:
        reply = host.request({"op": "estimate", "models": models}, timeout=60)
    assert _events(tmp_path, "from_pretrained") == []
    a, hub, off = reply["models"]
    assert (a["offload"], off["offload"], off["weightsMb"]) == ("none", "model", 0)
    assert a["weightsMb"] == 1502 and a["callMb"] is None
    assert hub["weightsMb"] is None
    assert hub["why"].startswith("not in the host's Hugging Face cache")
    assert reply["capacityMb"] == 3000 - 2048
    assert reply["fits"] is None and reply["device"] == "cuda:0"
    assert reply["capacity"] == (
        "3,000 MB free on the device, and 0 MB the host's PyTorch holds unused, less "
        "headroom_mb = 2,048"
    )


def test_a_model_of_less_than_one_megabyte_is_no_offloaded_one(
    tmp_path: Path, stub_python: str
) -> None:
    """Its weights are 0 MB, as those of a model kept off the device are: its
    largest generation is measured all the same."""
    folder = _pipeline(tmp_path / "models" / "a")
    for file in folder.rglob("*.safetensors"):
        _safetensors(file, 0.01)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_CALL_MB=300) as host:
        host.request(_load(folder), timeout=60)
        host.request(_generate(tmp_path, folder, 1), timeout=60)
        (item,) = host.request({"op": "estimate", "models": [_load(folder)]}, timeout=60)["models"]
    assert item["loaded"] and item["callMb"] == 300


def test_the_estimate_names_a_device_that_gives_no_figures(
    tmp_path: Path, stub_python: str
) -> None:
    """On a device with no memory figures (the CPU here, mps on a Mac) the
    estimate has no room to read, and still names the device, which the
    run's line says: "model host 'default' (mps), the run's local models"."""
    folder = _pipeline(tmp_path / "models" / "a", unet_mb=500)
    with _stub_host(tmp_path, stub_python, {"device": "cpu"}) as host:
        reply = host.request(
            {"op": "estimate", "models": [_load(folder, key="a", name="a")]}, timeout=60
        )
    assert reply["capacityMb"] is None and reply["fits"] is None
    assert reply["device"] == "cpu"


def _until(ready: Any, seconds: float = 30.0) -> bool:
    deadline = time.monotonic() + seconds
    while not ready() and time.monotonic() < deadline:
        time.sleep(0.02)
    return bool(ready())


def _keyed(tmp_path: Path, folder: Path, key: str) -> dict[str, Any]:
    request = _generate(tmp_path, folder, 2)
    request["key"] = key
    request["outputs"][0]["path"] = str(tmp_path / f"{key}-{time.monotonic_ns()}.png")
    return request


def test_a_generation_beside_a_load_gives_the_models_own_figure(
    tmp_path: Path, stub_python: str
) -> None:
    """PyTorch's allocator counts a process, not a call: the load of another
    model beside a generation is in another process, so the generation's
    peak is its own model's (its 502 MB of weights and its 100 MB), and the
    estimate has it at once."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "ab"}
    gate = tmp_path / "gate"
    gate.mkdir()
    with _stub_host(
        tmp_path,
        stub_python,
        WFPY_STUB_FREE_MB=30000,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
        WFPY_STUB_GATE=gate,
        WFPY_STUB_GATED="step",
    ) as host:
        host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        generating = host.submit(_keyed(tmp_path, folders["a"], "a"))
        assert _until(lambda: (gate / "step.reached").exists())
        host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        (gate / "step.open").touch()
        beside = host.wait(generating, 60)
        host.forget(generating)
        estimate = {"op": "estimate", "models": [_load(folders["a"], key="a", name="a")]}
        [a] = host.request(estimate, timeout=60)["models"]
    assert "overlapped" not in beside and beside["peakMb"] == 602
    assert a["callMb"] == 100


def test_two_models_that_fit_stay_loaded_together_on_cuda_without_memory_mb(
    tmp_path: Path, stub_python: str
) -> None:
    """The room is the device's free memory and all that PyTorch in the host
    holds, less the headroom: 3,300 - 2,048 = 1,252 MB, in which a and b
    (502 MB each) and a's generation (100 MB) fit."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        WFPY_STUB_FREE_MB=3300,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
    ) as host:
        host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
        reply = host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        host.request(_keyed(tmp_path, folders["b"], "b"), timeout=60)
        kept = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
    assert "madeRoom" not in reply and kept["loadMs"] == 0


def test_a_load_makes_room_for_its_process_before_its_cuda_context(
    tmp_path: Path, stub_python: str
) -> None:
    """Each model runs in a process of its own, whose CUDA context takes the
    device's memory too (400 MB here, as set). With less than a context free
    (298 MB once a is loaded) and an idle model that may be released, the
    room is made before the new process touches the device: a's process
    ends, and b loads. A host that holds nothing on the device makes the
    context first, since nothing could be released for it. The stand-in's
    card refuses a context it has no room for, as CUDA does."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=2300) for name in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 0},
        WFPY_STUB_FREE_MB=3000,
        WFPY_STUB_WEIGHTS_MB=2302,
        WFPY_STUB_CONTEXT_MB=400,
        WFPY_MODEL_HOST_CONTEXT_MB=400,
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        b = host.request(_load(folders["b"], key="b", name="b"), timeout=60)
    assert (a["contextMb"], a["contextFrom"]) == (400, "setting")
    assert "madeRoom" not in a
    assert [m["name"] for m in b["madeRoom"]] == ["a"]
    assert b["contextMb"] == 400 and b["pid"] != a["pid"]


# ── Each model in a process of its own ──────────────────────────────────


def test_a_release_keeps_the_models_process_and_gives_its_weights_back(
    tmp_path: Path, stub_python: str
) -> None:
    """A release drops the model inside its process, which stays, empty and
    warm: the device has the weights back, the release says what the
    process still holds, and the model's next load runs in that process."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_WEIGHTS_MB=502, WFPY_STUB_CALL_MB=100) as host:
        loaded = host.request(_load(folder, key="m"), timeout=60)
        host.request(_keyed(tmp_path, folder, "m"), timeout=60)
        released = host.request({"op": "release", "key": "m"}, timeout=60)
        # What the process holds of the stand-in's card: nothing.
        held = int((tmp_path / "device" / str(loaded["pid"])).read_text())
        again = host.request(_load(folder, key="m"), timeout=60)
    assert released["released"] is True
    assert released["memoryNow"] == "PyTorch in the model's process holds 0 MB of cuda:0 now"
    assert held == 0
    assert again["pid"] == loaded["pid"] and "startMs" not in again
    assert again["reload"]["why"] == "by a release"
    assert len(_events(tmp_path, "from_pretrained")) == 2


def test_empty_processes_are_ended_for_room_first_and_only_when_it_is_needed(
    tmp_path: Path, stub_python: str
) -> None:
    """An empty model process holds its CUDA context (400 MB here) and what
    PyTorch kept in it. A load that needs room ends empty processes first,
    the least recently used first, and only then releases idle models, the
    least recently used first; one that fits ends nothing. The card holds
    3,000 MB, with no headroom."""
    sizes = {"a": 1000, "b": 2000, "c": 2100, "d": 50}
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=mb) for k, mb in sizes.items()}

    def load(key: str) -> dict[str, Any]:
        return host.request(_load(folders[key], key=key, name=key), timeout=60)

    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 0},
        WFPY_STUB_FREE_MB=3000,
        WFPY_STUB_CONTEXT_MB=400,
        WFPY_MODEL_HOST_CONTEXT_MB=400,
    ) as host:
        a = load("a")
        host.request({"op": "release", "key": "a"}, timeout=60)
        # a's empty 400 MB, b's 2,002 and its 400: they fit, a's stays.
        b = load("b")
        assert "endedEmpty" not in b and _alive(a["pid"])
        host.request({"op": "release", "key": "b"}, timeout=60)
        # 400 + 400 + 2,102 + 400 does not fit: a, the older, is ended.
        c = load("c")
        assert [e["name"] for e in c["endedEmpty"]] == ["a"] and "madeRoom" not in c
        assert _gone_within([a["pid"]], 15) and _alive(b["pid"])
        # 400 + 2,502 of c, idle, and 452 of d do not fit: b's empty process
        # is ended, and c, which could have gone, stays loaded.
        d = load("d")
        assert [e["name"] for e in d["endedEmpty"]] == ["b"] and "madeRoom" not in d
        assert _gone_within([b["pid"]], 15) and _alive(d["pid"])
        assert load("c")["loadMs"] == 0


def test_a_load_has_the_room_another_models_cache_held(tmp_path: Path, stub_python: str) -> None:
    """PyTorch keeps what a generation freed as its process's cache, free to
    that process's next call only. The room counts it as room (what each
    model's process holds), so before a load's room is read each process
    gives its cache back, and the load gets it. Blocks of 1,000 MB: a's
    502 MB of weights reserve 1,000, its generation 2,000, kept after it.
    The card has 2,600 MB: b's 502 MB need a block of 1,000, which only a's
    cache given back leaves."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 0},
        WFPY_STUB_FREE_MB=2600,
        WFPY_STUB_FULL_DEVICE=1,
        WFPY_STUB_BLOCK_MB=1000,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=600,
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
        held = int((tmp_path / "device" / str(a["pid"])).read_text()) // 2**20
        b = host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        # Both stay loaded: a gave its cache back, and kept its weights.
        kept = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
    assert held == 2000
    assert "madeRoom" not in b and "endedEmpty" not in b
    assert kept["loadMs"] == 0
    trims = [
        (e["allocated_mb"], e["reserved_mb"])
        for e in _events(tmp_path, "torch.cuda.empty_cache")
        if e["pid"] == a["pid"]
    ]
    assert (502, 1000) in trims


def test_out_of_memory_in_a_load_names_the_models_of_the_other_processes(
    tmp_path: Path, stub_python: str
) -> None:
    """A load that runs out of the device's memory says what the host has
    loaded: the models of the other processes, as the host told the load's.
    The load's own holds no model, and is kept with its libraries."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"memory_mb": 100000},
        WFPY_STUB_FREE_MB=2000,
        WFPY_STUB_FULL_DEVICE=1,
        WFPY_STUB_WEIGHTS_MB=1500,
    ) as host:
        host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        built = _events(tmp_path, "from_pretrained")[-1]
        assert built["path"] == str(folders["b"]) and _alive(built["pid"])
        assert host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)["outputs"]
    assert err.value.code == "out-of-memory"
    assert "ran out of memory loading 'b'" in str(err.value)
    assert "Loaded: a (" in str(err.value)


def _build_gate(tmp_path: Path) -> Path:
    gate = tmp_path / "gate"
    gate.mkdir()
    return gate


def _reached_by(gate: Path, point: str, count: int) -> list[int]:
    """The pids that reached ``point``, once ``count`` have."""
    reached = gate / f"{point}.reached"
    assert _until(lambda: reached.exists() and len(reached.read_text().split()) >= count, 30), (
        f"{point} reached by fewer than {count}"
    )
    return [int(pid) for pid in reached.read_text().split()]


def test_two_models_build_at_once_each_in_its_own_process(tmp_path: Path, stub_python: str) -> None:
    """diffusers builds a model's modules with nn.Module.register_parameter
    replaced for the whole process: two builds in one process at once fail
    ("Cannot copy out of meta tensor"). In a process each, two models build
    at the same time, and both load."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    gate = _build_gate(tmp_path)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_GATE=gate, WFPY_STUB_GATED="build") as host:
        loads = [host.submit(_load(folders[k], key=k, name=k)) for k in "ab"]
        pids = _reached_by(gate, "build", 2)
        (gate / "build.open").touch()
        replies = [host.wait(rid, 60) for rid in loads]
    assert len(set(pids)) == 2 and set(pids) == {r["pid"] for r in replies}
    assert not _events(tmp_path, "build.overlap")


def test_a_generation_beside_a_build_gives_the_plain_picture(
    tmp_path: Path, stub_python: str
) -> None:
    """A build sets state for its whole process (torch's default dtype among
    it), which a pipeline's call on another thread reads: LCM's scalings so
    read overflow in float16 and make a grey picture, with no error. A
    generation of a while b builds, b in a process of its own, reads none."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    gate = _build_gate(tmp_path)
    with _stub_host(tmp_path, stub_python, WFPY_STUB_GATE=gate, WFPY_STUB_GATED="build") as host:
        first = host.submit(_load(folders["a"], key="a", name="a"))
        _reached_by(gate, "build", 1)
        (gate / "build.open").touch()
        host.wait(first, 60)
        for done in ("build.open", "build.reached"):
            (gate / done).unlink()
        building = host.submit(_load(folders["b"], key="b", name="b"))
        _reached_by(gate, "build", 1)
        picture = host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
        (gate / "build.open").touch()
        host.wait(building, 60)
    assert picture["outputs"]
    assert not _events(tmp_path, "pipe.read_build_state")


def test_an_offloaded_model_is_not_measured_nor_released_for_room(
    tmp_path: Path, stub_python: str
) -> None:
    """A model with an offload keeps its weights off the device between
    calls, and its generation moves them on and off: its release frees
    nothing on the device, so a load that needs room releases another
    model, and its generation gives no figure."""
    folders = {name: _pipeline(tmp_path / "models" / name, unet_mb=500) for name in "oab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"memory_mb": 1100},
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=100,
    ) as host:
        host.request(_load(folders["o"], key="o", name="o", offload="model"), timeout=60)
        offloaded = host.request(_keyed(tmp_path, folders["o"], "o"), timeout=60)
        host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
        # o is the least recently used, and a's release is the one that
        # makes room: 1,004 MB of weights and a's 100 MB pass 1,100.
        reply = host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        estimate = {"op": "estimate", "models": [_load(folders["o"], key="o", name="o")]}
        [o] = host.request(estimate, timeout=60)["models"]
    assert "peakMb" not in offloaded
    assert [made["name"] for made in reply["madeRoom"]] == ["a"]
    assert (o["loaded"], o["weightsMb"], o["callMb"]) == (True, 0, None)


def test_a_release_on_mps_gives_pytorchs_cache_back(tmp_path: Path, stub_python: str) -> None:
    """On a Mac, PyTorch's MPS allocator keeps a released model's memory in
    its cache, which no other application can use, until it is emptied: a
    release empties it, and the run says what PyTorch holds after it."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _stub_host(
        tmp_path,
        stub_python,
        {"device": "mps"},
        WFPY_STUB_CUDA=0,
        WFPY_STUB_MPS=1,
        WFPY_STUB_WEIGHTS_MB=502,
    ) as host:
        loaded = host.request(_load(folder, residency="firing"), timeout=60)
        reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
        # The model's process stays, empty, for its next load.
        kept = _alive(loaded["pid"])
    assert reply["releasedAfter"]["memoryNow"] == (
        "PyTorch in the model's process holds 0 MB of the Mac's memory (mps) now"
    )
    assert kept
    # The picture's, then the release's.
    emptied = _events(tmp_path, "torch.mps.empty_cache")[-1]
    assert (emptied["allocated_mb"], emptied["driver_mb"]) == (0, 0)


def _mps_host(
    tmp_path: Path, stub_python: str, table: dict[str, Any] | None = None, **env: Any
) -> Any:
    """A host of the stand-ins on a Mac's MPS device."""
    return _stub_host(
        tmp_path,
        stub_python,
        {"device": "mps", **(table or {})},
        WFPY_STUB_CUDA=0,
        WFPY_STUB_MPS=1,
        **env,
    )


def test_a_generation_on_mps_is_measured_and_gives_its_cache_back(
    tmp_path: Path, stub_python: str
) -> None:
    """On a Mac a model's process keeps PyTorch's MPS cache after a picture
    (12 GB held against 3.1 GB of weights on an M1 Max), and PyTorch keeps no
    peak of it: the generation's figure is the Metal driver's allocation for
    the process, read at each step's end and after the call, and the cache
    is given back once the picture is written, so that an idle model holds
    its weights. Without memory_mb nothing is checked against it."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _mps_host(
        tmp_path,
        stub_python,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_DECODE_MB=200,
    ) as host:
        loaded = host.request(_load(folder), timeout=60)
        reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
        # The cache given back: the next picture's figure is its own again.
        second = host.request(_generate(tmp_path, folder, 2), timeout=60)
        estimate = host.request({"op": "estimate", "models": [_load(folder)]}, timeout=60)
    assert (loaded["contextMb"], loaded["contextFrom"]) == (0, "mps")
    # 502 of weights, 300 for the steps and 200 for the decode beside them.
    assert reply["peakMb"] == second["peakMb"] == 1002 and "overBudget" not in reply
    assert estimate["models"][0]["callMb"] == 500 and estimate["device"] == "mps"
    # The estimate read what the process holds as a CUDA process is read,
    # from PyTorch's MPS figures: CUDA's, which a Mac's build has not, were
    # not called.
    assert "Torch not compiled with CUDA enabled" not in "\n".join(host._stderr_tail)
    log = [entry["event"] for entry in _log(tmp_path)]
    after = _log(tmp_path)[log.index("pipe.decoded") + 1 :]
    emptied = next(entry for entry in after if entry["event"] == "torch.mps.empty_cache")
    assert (emptied["allocated_mb"], emptied["driver_mb"]) == (502, 502)


def test_a_generation_on_mps_past_memory_mb_is_said(tmp_path: Path, stub_python: str) -> None:
    """Under memory_mb, a Mac's generation is checked as a CUDA one is: by
    what its process held at its peak, and the reply says it."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _mps_host(
        tmp_path,
        stub_python,
        {"memory_mb": 900},
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_DECODE_MB=200,
    ) as host:
        host.request(_load(folder), timeout=60)
        reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
    past = reply["overBudget"]
    assert (past["setting"], past["overMb"], past["peakMb"], past["heldAfterMb"]) == (
        "memory_mb",
        102,
        1002,
        502,
    )
    assert "allocatedMb" not in past
    assert past["message"] == (
        f"host 'stub-{tmp_path.name}' (mps) went past memory_mb = 900 by 102 MB: PyTorch in "
        "the model's process held 1,002 MB of the Mac's memory (mps) at this generation's "
        "peak, the model's weights included; it gave PyTorch's cache back after the "
        "generation, and holds 502 MB of the Mac's memory (mps) now"
    )


def test_an_empty_process_on_mps_is_ended_for_room_by_what_it_holds(
    tmp_path: Path, stub_python: str
) -> None:
    """A Mac's model process says what the Metal driver holds for it, so an
    empty one is counted, and ended for room as on CUDA: here each keeps
    400 MB once its cache is emptied, under memory_mb = 1,200."""
    from wfpy._generation_runtime import _ended_empty

    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "abc"}

    def load(key: str) -> dict[str, Any]:
        return host.request(_load(folders[key], key=key, name=key), timeout=60)

    with _mps_host(
        tmp_path,
        stub_python,
        {"memory_mb": 1200},
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_MPS_KEPT_MB=400,
    ) as host:
        a = load("a")
        host.request({"op": "release", "key": "a"}, timeout=60)
        # a's 400 and b's 502 fit.
        b = load("b")
        assert "endedEmpty" not in b
        host.request({"op": "release", "key": "b"}, timeout=60)
        # 400 + 400 + 502 do not: a, the older empty one, is ended.
        c = load("c")
        assert _gone_within([a["pid"]], 15) and _alive(b["pid"])
    [ended] = c["endedEmpty"]
    assert (ended["name"], ended["heldMb"], ended["device"]) == ("a", 400, "mps")
    assert _ended_empty({**ended, "idleS": 3}, "c") == (
        "ended the process of a, which held no model, to make room for c (400 MB of the "
        "Mac's memory (mps): what PyTorch kept in it; idle 3 s)"
    )


def test_a_steps_peak_on_mps_given_back_before_the_end_is_counted(
    tmp_path: Path, stub_python: str
) -> None:
    """Past its low watermark, PyTorch's MPS allocator gives its cached
    blocks back to the system before a new allocation, so a step's
    activations, given back before the step's end, may be gone from the
    driver's figure when the call ends: the reading at each step's end holds
    them. Here each step takes 400 MB in four blocks of 100, which the
    decode's block of 200 cannot reuse; past a watermark of 1,100 MB the
    decode's allocation gives the 400 back first, and the end reads 1,002."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _mps_host(
        tmp_path,
        stub_python,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_DECODE_MB=200,
        WFPY_STUB_STEP_MB=400,
        WFPY_STUB_STEP_BLOCKS=4,
        WFPY_STUB_MPS_LOW_WATERMARK_MB=1100,
    ) as host:
        host.request(_load(folder), timeout=60)
        reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
    assert [e["released_mb"] for e in _events(tmp_path, "torch.mps.released_cached")] == [400]
    # 502 of weights, 300 for the call and 400 for a step's activations.
    assert reply["peakMb"] == 1202


def test_a_video_on_mps_gives_its_cache_back(tmp_path: Path, stub_python: str) -> None:
    """As after a picture, a Mac's model process gives PyTorch's cache back
    once its video is written, so that an idle model holds its weights: once,
    after the last port's call, and not between two ports, whose calls take
    the same blocks from the cache."""
    folder = _video_pipeline(tmp_path / "models" / "v")
    with _mps_host(
        tmp_path,
        stub_python,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=80,
        WFPY_STUB_DECODE_MB=200,
    ) as host:
        loaded = host.request(_video_load(folder), timeout=60)
        options = {"steps": 2, "size": "64x64"}
        reply = host.request(
            _video_generate(tmp_path, folder, options, exts=(".mp4", ".mp4")), timeout=60
        )
    log = _log(tmp_path)
    kinds = [entry["event"] for entry in log]
    assert kinds.count("pipe.decoded") == 2
    first = kinds.index("pipe.decoded")
    last = len(kinds) - 1 - kinds[::-1].index("pipe.decoded")
    assert "torch.mps.empty_cache" not in kinds[first:last]
    emptied = next(e for e in log[last + 1 :] if e["event"] == "torch.mps.empty_cache")
    assert (emptied["allocated_mb"], emptied["driver_mb"]) == (502, 502)
    # 130 for the call of 49 frames (13 latent frames) and 200 for its decode.
    assert reply["peakMb"] - loaded["weightsMb"] == 330


def test_a_refused_picture_on_mps_leaves_the_next_ones_figure_its_own(
    tmp_path: Path, stub_python: str
) -> None:
    """A black picture, from numbers that are not finite at float16, is made
    whole before it is refused: its cache goes back to the Mac as another's
    does. Kept, it was the next picture's ground, which then measured
    nothing, and an estimate under memory_mb = 900 said that this model of
    1,002 MB fits."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _mps_host(
        tmp_path,
        stub_python,
        {"memory_mb": 900},
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_DECODE_MB=200,
        WFPY_STUB_NONFINITE="overflows",
    ) as host:
        host.request(_load(folder), timeout=60)
        black = {**_generate(tmp_path, folder, 2), "prompt": "a lighthouse that overflows"}
        with pytest.raises(ModelHostError) as err:
            host.request(black, timeout=60)
        reply = host.request(_generate(tmp_path, folder, 2), timeout=60)
        estimate = host.request({"op": "estimate", "models": [_load(folder)]}, timeout=60)
    assert err.value.code == "blank-output"
    assert reply["peakMb"] == 1002
    assert estimate["models"][0]["callMb"] == 500


def test_an_offload_on_mps_is_refused_before_anything_is_loaded(
    tmp_path: Path, stub_python: str
) -> None:
    """diffusers' offloads move a model's weights between the CPU's memory
    and a GPU's; on a Mac the two are one memory, and an offloaded model
    asks no room, so it would hold memory that nothing of the host counts.
    The load is refused before the pipeline is made, and the model's process
    holds nothing of the device."""
    folder = _pipeline(tmp_path / "models" / "m", unet_mb=500)
    with _mps_host(tmp_path, stub_python, WFPY_STUB_WEIGHTS_MB=502) as host:
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folder, offload="model"), timeout=60)
    assert err.value.code == "bad-options"
    assert (
        f"offload = 'model' needs a CUDA GPU, and host 'stub-{tmp_path.name}' runs on mps. "
        'Set offload = "none" in [models.m], or name a CUDA host for it'
    ) in str(err.value)
    assert _events(tmp_path, "from_pretrained") == []
    assert _events(tmp_path, "pipe.to") == []


# ── A worker that dies, or does not answer, while the host works for it ──


def _model_process_of(host: ModelHost, *, by_ps: bool = not _LINUX_PROC) -> list[int]:
    """The model processes (``--worker``) of ``host``: from /proc on Linux,
    from ``ps`` elsewhere, as ``_children`` reads them."""
    assert host.pid is not None
    if by_ps:
        listed = subprocess.run(
            ["ps", "-A", "-ww", "-o", "pid=,ppid=,args="],
            capture_output=True,
            text=True,
            timeout=30,
        ).stdout
        return [
            int(child)
            for child, parent, *args in (
                line.split() for line in listed.splitlines() if line.strip()
            )
            if int(parent) == host.pid and "--worker" in args
        ]
    found: list[int] = []
    for task_dir in Path(f"/proc/{host.pid}/task").glob("*"):
        with contextlib.suppress(OSError):
            found += [int(p) for p in (task_dir / "children").read_text().split()]
    return [pid for pid in found if _is_a_model_process(pid)]


@_READS_OPEN_FILES
@_SYSTEMS
def test_a_download_whose_models_process_dies_ends_with_its_partial_files(
    tmp_path: Path, host_python: str, on_system: str
) -> None:
    """The host watches the worker that asked for a download: its death ends
    the download at once, by the download's own end (its partial files
    removed), and answers the load. The worker is found as a Mac finds it,
    by ``ps``, in the case that takes macOS's ways."""
    with _in_a_download(tmp_path, host_python) as (host, rid, download):
        by_ps = on_system == "macos-on-linux" or not _LINUX_PROC
        (worker,) = _model_process_of(host, by_ps=by_ps)
        os.kill(worker, signal.SIGKILL)
        assert host.wait_until(rid, lambda p: p.done, 10).done
        with pytest.raises(ModelHostError) as err:
            host.wait(rid, 1)
        assert f"process (pid {worker}) ended by signal 9 (SIGKILL) during its load" in str(
            err.value
        )
        assert _gone_within(download, 10)
        assert _incomplete(tmp_path, "org/vega") == []
        assert _no_whole_weights(tmp_path, "org/vega")
        assert host.running()


def test_a_load_refused_for_the_cuda_contexts_names_them(tmp_path: Path, stub_python: str) -> None:
    """Under memory_mb, each process's CUDA context counts: a load that fits
    by its weights and not with the contexts is refused in figures that add
    up to the refusal, the contexts named apart from the weights."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"memory_mb": 1500},
        WFPY_STUB_CONTEXT_MB=400,
        WFPY_MODEL_HOST_CONTEXT_MB=400,
    ) as host:
        host.request(_load(folders["a"], key="a", name="a", residency="run"), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(_load(folders["b"], key="b", name="b"), timeout=60)
    assert err.value.code == "no-memory"
    assert (
        "loading 'b' needs about 502 MB of weights and 400 MB for its process's CUDA context, "
        "and 598 MB are left of memory_mb = 1,500 once the 502 MB of weights loaded and the "
        "400 MB of the CUDA contexts of the models' processes are counted."
    ) in str(err.value)


def test_a_process_that_does_not_say_what_it_holds_is_left_out_of_the_room(
    tmp_path: Path, stub_python: str
) -> None:
    """A worker that does not answer the device's reading within its bound
    (a stopped one here) is left out of the room, once: the next reading
    does not wait for it. The time is not the load's own, and the reply
    names the process left out."""
    from wfpy import _model_host as host_program

    bound = host_program._DEVICE_READ_S
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "abcd"}
    with _stub_host(
        tmp_path, stub_python, {"headroom_mb": 0, "load_timeout_s": 90.0}, WFPY_STUB_FREE_MB=3000
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        os.kill(a["pid"], signal.SIGSTOP)
        try:
            began = time.monotonic()
            b = host.request(_load(folders["b"], key="b", name="b"), timeout=60)
            b_took = time.monotonic() - began
            began = time.monotonic()
            c = host.request(_load(folders["c"], key="c", name="c"), timeout=60)
            c_took = time.monotonic() - began
        finally:
            os.kill(a["pid"], signal.SIGCONT)
        # Continued, it sends lines again (a generation's), and the next
        # reading asks it again.
        host.request({**_generate(tmp_path, folders["a"], 2), "key": "a"}, timeout=60)
        d = host.request(_load(folders["d"], key="d", name="d"), timeout=60)
    assert "leftOut" not in d
    left_out = [{"name": "a", "pid": a["pid"], "boundS": bound}]
    assert b["leftOut"] == left_out and c["leftOut"] == left_out
    # b waited for a once, and its load's time does not hold that wait.
    assert b_took >= bound and b["loadMs"] < bound * 1000
    # c did not wait for a again.
    assert c_took < bound


def test_a_wait_for_room_trims_a_generating_process_only_when_the_pool_changes(
    tmp_path: Path, stub_python: str
) -> None:
    """A load that waits for room reads the device five times a second, and
    has the holders give PyTorch's cache back when its wait begins, when the
    pool changes, and before it is let go: not at each reading, which would
    trim a generating model's cache at each of its steps."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=1000) for k in "ab"}
    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 0, "wait_timeout_s": 60.0},
        WFPY_STUB_FREE_MB=2000,
        WFPY_STUB_STEP_S=0.1,
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)
        generating = host.submit({**_generate(tmp_path, folders["a"], 40), "key": "a"})
        assert host.wait_for_event("step", 2, timeout=60)
        rid = host.submit(_load(folders["b"], key="b", name="b"))
        assert host.wait(generating, 60)["outputs"]
        b = host.wait(rid, 60)
    assert [made["name"] for made in b["madeRoom"]] == ["a"]
    log = [e for e in _log(tmp_path) if e["pid"] == a["pid"]]
    steps = [i for i, e in enumerate(log) if e["event"] == "pipe.step"]
    assert len(steps) == 40
    during = [e for e in log[steps[0] : steps[-1]] if e["event"] == "torch.cuda.empty_cache"]
    # The wait's first reading, perhaps a change of the pool as the load
    # came: not one at each of the twenty or so readings of the wait.
    assert len(during) <= 3, during


#: Three models of 502 MB, whose generations take 500 MB more, on a card
#: of 2,400 MB: each generation fits beside the other two models, and not
#: beside their caches too.
_A_FULL_CARD = {
    "WFPY_STUB_FULL_DEVICE": "1",
    "WFPY_STUB_FREE_MB": "2400",
    "WFPY_STUB_WEIGHTS_MB": "502",
    "WFPY_STUB_CALL_MB": "300",
    "WFPY_STUB_DECODE_MB": "200",
}


def _given_back_before(log: list[dict[str, Any]], pid: int, call: int) -> list[int]:
    """The processes that gave PyTorch's cache back between the end of the
    generation before ``pid``'s call number ``call`` (from 0) and that call."""
    calls = [i for i, e in enumerate(log) if e["event"] == "pipe.call" and e["pid"] == pid]
    at = calls[call]
    ends = [i for i, e in enumerate(log[:at]) if e["event"] == "image.save"]
    since = ends[-1] + 1 if ends else 0
    return [e["pid"] for e in log[since:at] if e["event"] == "torch.cuda.empty_cache"]


def test_a_generation_has_the_idle_processes_give_their_caches_back(
    tmp_path: Path, stub_python: str
) -> None:
    """Without memory_mb the room counts an idle model as its weights and the
    largest generation once, and a model's process keeps PyTorch's cache
    after it generates. A generation is given its room as a load is: before
    it, each idle process that kept the cache of its own last generation
    gives it back, and the generating one keeps its own. Three models that
    fit the card each generate, then each again: without it, the second
    round's first generation ran out of memory beside the two caches."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "abc"}
    with _stub_host(tmp_path, stub_python, {"headroom_mb": 100}, **_A_FULL_CARD) as host:
        pids: dict[str, int] = {}
        for key in "abc":
            pids[key] = host.request(_load(folders[key], key=key, name=key), timeout=60)["pid"]
            host.request(_keyed(tmp_path, folders[key], key), timeout=60)
        replies = [host.request(_keyed(tmp_path, folders[k], k), timeout=60) for k in "abc"]
    assert all(reply["outputs"] for reply in replies)
    log = _log(tmp_path)
    # Each asks the one process that generated before it, which kept its
    # cache: c before a, a before b, b before c. The loads' readings had
    # the others give theirs back already.
    assert _given_back_before(log, pids["a"], 1) == [pids["c"]]
    assert _given_back_before(log, pids["b"], 1) == [pids["a"]]
    assert _given_back_before(log, pids["c"], 1) == [pids["b"]]


def test_a_model_that_generates_again_asks_no_process_anything(
    tmp_path: Path, stub_python: str
) -> None:
    """A switch from one model to another has the one before give its cache
    back, once; the generations of one model in a row ask nothing more, and
    the model keeps its own cache from one to the next."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    with _stub_host(tmp_path, stub_python, {"headroom_mb": 100}, **_A_FULL_CARD) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)["pid"]
        b = host.request(_load(folders["b"], key="b", name="b"), timeout=60)["pid"]
        host.request(_keyed(tmp_path, folders["b"], "b"), timeout=60)
        for _ in range(4):
            host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
    log = _log(tmp_path)
    assert _given_back_before(log, a, 0) == [b]
    for call in (1, 2, 3):
        assert _given_back_before(log, a, call) == []


def test_a_generation_asks_no_busy_process(tmp_path: Path, stub_python: str) -> None:
    """Two generations at once (``max_concurrent = 2``): the second asks
    nothing of the process that generates the first, which keeps its cache
    for the rest of its steps."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    gate = tmp_path / "gate"
    gate.mkdir()
    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 0, "max_concurrent": 2},
        WFPY_STUB_FREE_MB=30000,
        WFPY_STUB_WEIGHTS_MB=502,
        WFPY_STUB_CALL_MB=300,
        WFPY_STUB_GATE=gate,
        WFPY_STUB_GATED="step",
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)["pid"]
        host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        generating = host.submit(_keyed(tmp_path, folders["a"], "a"))
        assert _until(lambda: (gate / "step.reached").exists())
        beside = host.submit(_keyed(tmp_path, folders["b"], "b"))
        # b's room is given before it starts; its steps then wait at the gate.
        assert host.wait_for_event("started", 2, timeout=60)
        log = _log(tmp_path)
        (gate / "step.open").touch()
        assert host.wait(generating, 60)["outputs"]
        assert host.wait(beside, 60)["outputs"]
    kinds = [(e["event"], e["pid"]) for e in log]
    since = kinds.index(("pipe.call", a))
    assert [e for e in log[since:] if e["event"] == "torch.cuda.empty_cache"] == []


def test_an_idle_process_that_does_not_answer_leaves_the_generation_to_go_on(
    tmp_path: Path, stub_python: str
) -> None:
    """An idle process that does not give its cache back within the reading's
    bound (a stopped one here) is left out, as a load's reading leaves it
    out: the generation goes on, and the next one does not wait for it."""
    from wfpy import _model_host as host_program

    bound = host_program._DEVICE_READ_S
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "ab"}
    with _stub_host(
        tmp_path, stub_python, {"headroom_mb": 0}, WFPY_STUB_FREE_MB=30000, WFPY_STUB_WEIGHTS_MB=502
    ) as host:
        a = host.request(_load(folders["a"], key="a", name="a"), timeout=60)["pid"]
        host.request(_load(folders["b"], key="b", name="b"), timeout=60)
        host.request(_keyed(tmp_path, folders["a"], "a"), timeout=60)
        os.kill(a, signal.SIGSTOP)
        try:
            began = time.monotonic()
            first = host.request(_keyed(tmp_path, folders["b"], "b"), timeout=60)
            first_took = time.monotonic() - began
            began = time.monotonic()
            second = host.request(_keyed(tmp_path, folders["b"], "b"), timeout=60)
            second_took = time.monotonic() - began
        finally:
            os.kill(a, signal.SIGCONT)
    assert first["outputs"] and second["outputs"]
    assert bound <= first_took < bound + 20
    assert second_took < bound


def test_the_room_is_read_once_every_process_gave_its_cache_back(
    tmp_path: Path, stub_python: str
) -> None:
    """Each process gives its cache back and reads the device's free memory
    in turn: a reading made before a later process gave its cache back
    counts that cache as used, and the lowest reading, which the host took
    before, read 896 MB free where 1,396 were. The room is the reading made
    once all have, whatever order the processes are asked in, so the load
    of c, which fits the card once the caches are given back, releases
    nothing. a and b generate at once (``max_concurrent = 2``), so that
    neither asks the other, busy, for its cache, and both keep one; with two
    generations at once the room counts two (2,506 MB), on a card of 2,900."""
    folders = {k: _pipeline(tmp_path / "models" / k, unet_mb=500) for k in "abc"}
    gate = tmp_path / "gate"
    gate.mkdir()
    with _stub_host(
        tmp_path,
        stub_python,
        {"headroom_mb": 100, "max_concurrent": 2},
        WFPY_STUB_GATE=gate,
        WFPY_STUB_GATED="step",
        **{**_A_FULL_CARD, "WFPY_STUB_FREE_MB": "2900"},
    ) as host:
        for key in "ab":
            host.request(_load(folders[key], key=key, name=key), timeout=60)
        both = [host.submit(_keyed(tmp_path, folders[key], key)) for key in "ab"]
        reached = gate / "step.reached"
        assert _until(lambda: reached.exists() and len(reached.read_text().split()) == 2)
        (gate / "step.open").touch()
        for rid in both:
            assert host.wait(rid, 60)["outputs"]
        c = host.request(_load(folders["c"], key="c", name="c"), timeout=60)
        # A model released for c's room would not be loaded for these.
        for key in "ab":
            host.request(_keyed(tmp_path, folders[key], key), timeout=60)
    assert c.get("madeRoom", []) == []
    assert len(_events(tmp_path, "from_pretrained")) == 3


#: A wfpy with a host that holds a loaded model's process and an empty one
#: (a release left it warm), which prints the three pids and waits.
_A_LOADED_AND_AN_EMPTY_PROCESS = """
import sys, time
from wfpy._engines import fake
from wfpy._model_host_client import REGISTRY, HostSpec

def load(key):
    engine = fake().host_said("")
    return {"op": "load", "key": key, "engine": engine, "name": key, "model": key, "table": {}}

REGISTRY.run_started()
host, _ = REGISTRY.host_for(HostSpec(name="two-processes", python=sys.argv[1]))
a = host.request(load("a"), timeout=60)
b = host.request(load("b"), timeout=60)
host.request({"op": "release", "key": "b"}, timeout=60)
print(host.pid, a["pid"], b["pid"], flush=True)
time.sleep(600)
"""


@_SYSTEMS
def test_wfpy_killed_outright_leaves_neither_a_loaded_nor_an_empty_process(
    tmp_path: Path, host_python: str, on_system: str
) -> None:
    """No group kill comes when wfpy is killed outright: the host's own end
    ends its processes, the empty one too. On macOS (``macos-on-linux``)
    there is no PR_SET_PDEATHSIG to end them as well."""
    script = tmp_path / "wfpy_run.py"
    script.write_text(_A_LOADED_AND_AN_EMPTY_PROCESS)
    # wfpy on this interpreter, which has it; the host on the stand-ins'.
    proc = subprocess.Popen(
        [sys.executable, str(script), host_python],
        stdout=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path, on_system),
    )
    pids: list[int] = []
    try:
        assert proc.stdout is not None
        pids = [int(word) for word in proc.stdout.readline().split()]
        assert len(pids) == 3
        os.kill(proc.pid, signal.SIGKILL)
        proc.wait(30)
        assert _gone_within(pids, 15), [pid for pid in pids if _alive(pid)]
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(30)
        if proc.stdout is not None:
            proc.stdout.close()
        for pid in pids:
            if _alive(pid):
                with contextlib.suppress(ProcessLookupError):
                    os.kill(pid, signal.SIGKILL)


# ── A user's table that defines no model ────────────────────────────────

#: The Mac's user connectors file of round 6, as it was: a grant for the
#: project's vega, and one for vega32, which no project of that round
#: defines.
_MAC_USER_FILE = (
    "# The user's side of the two models: only a user's file, outside the project,\n"
    "# may allow a download.\n"
    "[models.vega]\ndownload = true\n\n[models.vega32]\ndownload = true\n"
)


def _mac_project(tmp_path: Path, python: str, tables: str = "", host: str = "") -> str:
    """The project's vega, the Mac's user file, and on the stand-in hub
    both org/vega and somebody's repository named vega32, which a grant
    taken for a model would reach."""
    _publish(tmp_path, "org/vega")
    _publish(tmp_path, "vega32")
    source = _project(
        tmp_path,
        python,
        '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n' + tables,
        host=host,
    )
    (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(_MAC_USER_FILE)
    return source


def _asked_for(tmp_path: Path, repository: str) -> list[dict[str, Any]]:
    """What the stand-ins were asked of ``repository``: a look into the
    cache, a download process's call, a file of it."""
    said = (json.dumps(repository), "models--" + repository.replace("/", "--"))
    return [entry for entry in _log(tmp_path) if any(s in json.dumps(entry) for s in said)]


def test_a_user_table_that_only_grants_is_no_model_of_models_list(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """vega's grant joins the project's vega; vega32's is said in one line
    as a grant with no model here, is not checked, and leaves the status
    alone."""
    source = _mac_project(tmp_path, stub_python)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega") == 0
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in listed["models"]] == ["vega"]
    assert listed["models"][0]["download"] is True
    user = str(tmp_path / "config" / "wfpy" / "connectors.toml")
    assert listed["grants"] == [
        {"kind": "models", "name": "vega32", "keys": ["download"], "file": user}
    ]
    assert _cli(monkeypatch, "models", "list", "--check") == 0
    printed = capsys.readouterr().out
    assert [line for line in printed.splitlines() if "vega32" in line] == [
        f"[models.vega32] grants download to a model of that name, which no table here "
        f"defines (model = or engine =): {user}"
    ]
    assert _asked_for(tmp_path, "vega32") == []


def test_a_pull_of_a_name_that_only_has_a_grant_asks_no_hub(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    source = _mac_project(tmp_path, stub_python)
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "vega32") == 1
    err = capsys.readouterr().err
    user = str(tmp_path / "config" / "wfpy" / "connectors.toml")
    lines = err.splitlines()
    assert lines[0] == "Error: there is no model called 'vega32'."
    assert lines[1].startswith("  The models here are vega. To add this one, say which model it")
    assert lines[2:4] == ["    [models.vega32]", '    model = "org/name"']
    assert f"[models.vega32] of {user} grants download" in lines[-1] and len(lines) == 6
    assert _asked_for(tmp_path, "vega32") == []
    assert not _snapshot(tmp_path, "vega32").exists()


def test_a_run_reads_a_grant_only_for_the_model_the_project_defines(
    tmp_path: Path, stub_python: str, capsys: pytest.CaptureFixture[str]
) -> None:
    """The project's vega is downloaded by the user's grant, and the run
    says nothing of vega32; a workflow that names vega32 is refused before
    any host is asked."""
    source = _mac_project(tmp_path, stub_python)
    _run(_flow(_illustrator("vega")), tmp_path, source)
    captured = capsys.readouterr()
    assert "vega32" not in captured.out + captured.err
    fetched = [e["model"] for e in _events(tmp_path, "download") if not e.get("local_files_only")]
    assert fetched == ["org/vega"]
    with pytest.raises(ValueError) as err:
        run(
            _flow(_illustrator("vega32")),
            out_dir=str(tmp_path / "second"),
            run_id="r2",
            source_path=source,
            allow_model_download=True,
        )
    assert str(err.value).startswith("there is no model called 'vega32'. Agent ")
    assert _asked_for(tmp_path, "vega32") == []


def test_the_estimate_reads_no_table_that_only_grants(tmp_path: Path, stub_python: str) -> None:
    """Two agents on one host: the run's estimate resolves each, and the
    one that names vega32 is refused there and at its firing, never asked
    of the hub."""
    source = _mac_project(tmp_path, stub_python)
    with pytest.raises(ValueError) as err:
        _run(_flow(_illustrator("vega"), _illustrator("vega32")), tmp_path, source)
    assert str(err.value).startswith("there is no model called 'vega32'. Agent ")
    assert _asked_for(tmp_path, "vega32") == []


def test_a_table_without_a_repository_never_reaches_the_download_process(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every way wfpy reads the tables, each with leave to download: the
    download process (the stand-ins' ``download`` call without
    ``local_files_only``) is only ever given org/vega, and nothing of
    wfpy's asks anything of a repository named vega32."""
    source = _mac_project(tmp_path, stub_python)
    monkeypatch.chdir(Path(source).parent)
    _cli(monkeypatch, "models", "list", "--check")
    _cli(monkeypatch, "models", "pull", "vega32")
    _cli(monkeypatch, "models", "pull", "vega")
    for index, flow in enumerate(
        (_flow(_illustrator("vega32")), _flow(_illustrator("vega"), _illustrator("vega32")))
    ):
        with contextlib.suppress(ValueError):
            run(
                flow,
                out_dir=str(tmp_path / f"run{index}"),
                run_id=f"r{index}",
                source_path=source,
                allow_model_download=True,
            )
    capsys.readouterr()
    fetched = [e["model"] for e in _events(tmp_path, "download") if not e.get("local_files_only")]
    assert fetched == ["org/vega"]
    assert _asked_for(tmp_path, "vega32") == []


def test_a_user_lora_table_that_only_grants_is_no_lora(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``[loras.style]`` with only ``download = true``: no LoRA of the
    project, so ``options["loras"]`` naming it is refused, the hub not
    asked of somebody's repository named style, and ``models list`` says
    the grant in one line."""
    _publish_lora(tmp_path, "style")
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[loras.style]\ndownload = true\n")
    with pytest.raises(ValueError) as err:
        _run(_flow(_illustrator(options={"loras": {"style": 1}})), tmp_path, source)
    assert "options['loras'] names 'style', which is no [loras.*] table" in str(err.value)
    assert f"[loras.style] of {user} grants download" in str(err.value)
    capsys.readouterr()
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["loras"] == []
    assert listed["grants"] == [
        {"kind": "loras", "name": "style", "keys": ["download"], "file": str(user)}
    ]
    assert _asked_for(tmp_path, "style") == []


def test_a_lora_table_named_by_a_hub_id_is_that_lora(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``[loras."org/style"]`` with only ``download = true`` is no grant: a
    hub id names its repository, so the table defines the LoRA its name
    names (as ``[models."org/vega"]`` defines a model), and its
    ``download = true`` lets a run fetch it. Read as a grant, it would
    leave ``options["loras"]`` naming org/style without leave to download."""
    _publish_lora(tmp_path, "org/style")
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text('[loras."org/style"]\ndownload = true\n')
    _run(_flow(_illustrator(options={"steps": 2, "loras": {"org/style": 1}})), tmp_path, source)
    (fetched,) = _events(tmp_path, "download.files")
    assert fetched["model"] == "org/style"
    capsys.readouterr()
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert [(row["name"], row["model"], row["download"]) for row in listed["loras"]] == [
        ("org/style", "org/style", True)
    ]
    assert listed["grants"] == []


def test_a_lora_pull_of_a_grant_says_what_was_asked(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``wfpy models pull --lora style`` of a table that only grants: the
    refusal names the command, not ``options['loras']``, which it never
    read, and says that the table only grants."""
    source = _project(tmp_path, stub_python, _folder_model(tmp_path))
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[loras.style]\ndownload = true\n")
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "pull", "--lora", "style") == 1
    err = capsys.readouterr().err
    assert err.startswith(
        "Error: wfpy models pull --lora names 'style', which is no [loras.*] table of the "
        "connectors files (they declare none)"
    )
    assert "options" not in err
    assert f"[loras.style] of {user} grants download, and with no model = it defines no LoRA" in err


def test_a_table_that_turns_download_off_is_said_to_grant_nothing(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A workspace's ``[models.x]`` with only ``download = false`` grants
    nothing: it turns off a user's grant for a model x, and ``models list``
    says so."""
    source = _project(tmp_path, stub_python, "[models.x]\ndownload = false\n")
    workspace = str(Path(source).parent / ".wfpy" / "connectors.toml")
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert listed["grants"] == [
        {
            "kind": "models",
            "name": "x",
            "keys": ["download"],
            "file": workspace,
            "off": ["download"],
        }
    ]
    assert _cli(monkeypatch, "models", "list") == 0
    assert [line for line in capsys.readouterr().out.splitlines() if "[models.x]" in line] == [
        f"[models.x] turns download off for a model of that name, which no table here defines "
        f"(model = or engine =): {workspace}"
    ]


def test_a_server_table_that_only_grants_is_said_so(tmp_path: Path, stub_python: str) -> None:
    """A user's ``[models.served]`` with only ``endpoint`` and ``api_key_env``
    defines no model (no ``engine = "http"``): the run that names it is told
    the table only grants, beside how to name a server."""
    from types import SimpleNamespace

    from wfpy._http_media_runtime import resolve_server

    source = _project(tmp_path, stub_python, "")
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text('[models.served]\nendpoint = "http://127.0.0.1:9/v1"\napi_key_env = "K"\n')
    spec = SimpleNamespace(model="served", provider=None, endpoint=None)
    with pytest.raises(ValueError) as err:
        resolve_server(spec, {}, {"source_path": source})
    message = str(err.value)
    assert message.startswith("model 'served' names no server: give endpoint= on the decorator")
    assert message.endswith(
        f"; [models.served] of {user} grants endpoint, api_key_env, and with no model = or "
        "engine = it defines no model: it counts only for a model of that name that a table "
        "of the project defines"
    )


def test_a_model_no_table_defines_refuses_the_run_before_anything_fires(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """A run names its local agents' models before it starts: one that no
    table defines (here vega32, which only a grant names), inside a nested
    workflow, and on an agent no token would ever reach, refuses the run
    before any firing, the project's vega not loaded, in words that name
    the agent, the name and the files read. ``wfpy run`` prints them."""
    source = _mac_project(tmp_path, stub_python)
    Vega, Vega32 = _illustrator("vega"), _illustrator("vega32")

    @workflow(inputs={"Subject": str}, outputs={"Image": File})
    def child() -> None:
        g, never = Vega(), Vega32()
        connect("Subject", g.Subject)
        connect(g.Image, "Image")
        assert never is not None

    Subjects = _subjects("a fox")

    @workflow(outputs={"Image": File})
    def parent() -> None:
        s, c = Subjects(), child()
        connect(s.Out, c.Subject)
        connect(c.Image, "Image")

    # Before, the run loaded vega, generated, and ended well: no token
    # reaches the agent that names vega32.
    with pytest.raises(ValueError) as err:
        _run(parent, tmp_path, source)
    assert type(err.value).__name__ == "Refusal"
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    workspace = Path(source).parent / ".wfpy" / "connectors.toml"
    lines = str(err.value).splitlines()
    assert lines[0] == "there is no model called 'vega32'. Agent 'c/never' uses it."
    assert lines[1].startswith("  The models here are vega. ")
    assert lines[-1].startswith(f"  Detail: wfpy read {user} and {workspace}; ")
    assert f"[models.vega32] of {user} grants download" in lines[-1]
    assert _log(tmp_path) == []
    # wfpy run: the same, after "Error: ", and no traceback.
    flow = Path(source).parent / "named.py"
    flow.write_text(
        "from wfpy import File, Port, agent, connect, workflow\n"
        '@agent(prompt="x", transport="local", model="vega32")\n'
        "class P:\n"
        "    class Ports:\n"
        '        Out = Port[File](direction="out", ext=".png")\n'
        '@workflow(outputs={"Out": File(ext=".png")})\n'
        "def flow() -> None:\n"
        "    p = P()\n"
        '    connect(p.Out, "Out")\n'
    )
    monkeypatch.chdir(flow.parent)
    capsys.readouterr()
    assert _cli(monkeypatch, "run", str(flow)) == 1
    printed = capsys.readouterr().err
    assert printed.startswith("Error: there is no model called 'vega32'. Agent 'p' uses it.\n")
    assert "Traceback" not in printed and len(printed.strip().splitlines()) == len(lines)
    assert _log(tmp_path) == []


def test_a_grant_only_table_names_no_host_of_a_lora_pull(tmp_path: Path, stub_python: str) -> None:
    """``wfpy models pull --lora`` fills the one host the models run on: a
    table that only grants runs on none."""
    from wfpy._generation_runtime import lora_host

    hosts = f"[hosts.gpu]\npython = {json.dumps(stub_python)}\n"
    source = _mac_project(tmp_path, stub_python, 'host = "gpu"\n', host=hosts)
    assert lora_host(source).name == "gpu"
    # Nor does a server's model (engine = "http").
    _mac_project(
        tmp_path,
        stub_python,
        'host = "gpu"\n[models.served]\nengine = "http"\nendpoint = "http://127.0.0.1:9/v1"\n',
        host=hosts,
    )
    assert lora_host(source).name == "gpu"


def test_a_host_table_of_limits_alone_is_a_host_only_where_a_model_runs_on_it(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """The user's ``[hosts.gpu]`` with only ``memory_mb``: a limit of a host
    gpu, listed as a host where a model of the project runs on gpu, and
    said in one line as limits with no host here otherwise."""
    from wfpy import connectors

    source = _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\n')
    user = tmp_path / "config" / "wfpy" / "connectors.toml"
    user.write_text("[hosts.gpu]\nmemory_mb = 20000\n")
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in listed["hosts"]] == ["default"]
    assert listed["grants"] == [
        {"kind": "hosts", "name": "gpu", "keys": ["memory_mb"], "file": str(user)}
    ]
    assert _cli(monkeypatch, "models", "list") == 0
    assert [line for line in capsys.readouterr().out.splitlines() if "gpu" in line] == [
        f"[hosts.gpu] limits memory_mb of a host of that name, which no model here runs on: {user}"
    ]
    _project(tmp_path, stub_python, '[models.vega]\nmodel = "org/vega"\nhost = "gpu"\n')
    user.write_text("[hosts.gpu]\nmemory_mb = 20000\n")
    assert connectors.load_hosts(source)["gpu"].memory_mb == 20000
    assert _cli(monkeypatch, "models", "list", "--json") == 0
    listed = json.loads(capsys.readouterr().out)
    assert [row["name"] for row in listed["hosts"]] == ["default", "gpu"]
    assert listed["grants"] == []


def _wfpy_partials(tmp_path: Path, model: str) -> dict[str, int]:
    """wfpy's own partial files of a model's download, and their sizes."""
    repo = tmp_path / "hf" / "hub" / f"models--{model.replace('/', '--')}"
    return {p.name: p.stat().st_size for p in (repo / "blobs").glob("*.wfpy-partial")}


@_READS_OPEN_FILES
@pytest.mark.parametrize(
    ("stop", "then"),
    [
        ("ctrl-c", "as-kept"),
        ("ctrl-c", "changed"),
        ("ctrl-c", "corrupt"),
        ("wfpy-killed", "as-kept"),
        ("host-killed", "as-kept"),
    ],
)
def test_a_stopped_pull_keeps_wfpys_partial_and_the_next_goes_on_from_it(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    stop: str,
    then: str,
) -> None:
    """A model's file in flight is written into wfpy's partial file over
    plain HTTP (the stand-in hub's ``file_download``, as the hub's): a
    Ctrl-C, wfpy killed outright (the host's end, by its watch of wfpy) and
    the host killed outright (wfpy's end of the host's group, which reads
    the open files) keep it and remove the hub's own; the stopped pull's
    ``end`` says ``bytesKept``, and the next pull asks the hub from the byte
    kept and makes the file whole. A file changed on the hub since is
    fetched from its start and said; a kept part that is not the file is
    fetched from its start once, and said."""
    _publish(tmp_path, "org/vega")
    # diffusers fetches model_index.json before the snapshot, so the first
    # file in flight is a component's config, and the stand-in's configs
    # share their bytes (one blob, fetched once): each made a file of its
    # own, so that the partial names one file.
    for config in (tmp_path / "hub" / "org--vega" / "files").rglob("*.json"):
        name = config.relative_to(tmp_path / "hub" / "org--vega" / "files").as_posix()
        config.write_text(json.dumps({**json.loads(config.read_text()), "_file": name}))
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, stub_python, tables, download=True, WFPY_STUB_DOWNLOAD_S=20)
    script = tmp_path / "pull.py"
    script.write_text(_PULL_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    host_pid = None
    download: list[int] = []
    try:
        assert proc.stdout is not None
        deadline = time.monotonic() + 60
        flight = 0
        while not flight and time.monotonic() < deadline:
            line = proc.stdout.readline()
            if not line:
                break
            fields = json.loads(line)
            flight = fields.get("bytesInFlight") or 0
        assert flight, "no progress line said a byte in flight"
        (host_pid,) = _children(proc.pid)
        download = _children(host_pid)
        # A stop between two progress lines: the partial holds more than
        # the last line read said.
        while sum(_wfpy_partials(tmp_path, "org/vega").values()) <= flight:
            assert time.monotonic() < deadline, "the partial did not grow"
            time.sleep(0.01)
        if stop == "ctrl-c":
            proc.send_signal(signal.SIGINT)
        elif stop == "wfpy-killed":
            proc.kill()
        else:
            os.kill(host_pid, signal.SIGKILL)
        out, err = proc.communicate(timeout=90)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
        if host_pid is not None and _alive(host_pid):
            os.kill(host_pid, signal.SIGKILL)
    assert _gone_within([host_pid, *download], _HOST_GONE_S)
    if stop == "ctrl-c":
        end = json.loads(out.splitlines()[-1])
        assert (end["event"], end["outcome"]) == ("end", "stopped"), err[-3000:]
    kept = _wfpy_partials(tmp_path, "org/vega")
    if stop == "ctrl-c":
        # What the partial holds on disk once the download has ended.
        assert end["bytesKept"] == sum(kept.values()) > flight, (end, kept)
    assert len(kept) == 1 and all(kept.values()), kept
    assert _incomplete(tmp_path, "org/vega") == []
    assert _no_whole_weights(tmp_path, "org/vega")
    (partial,) = (tmp_path / "hf" / "hub" / "models--org--vega" / "blobs").glob("*.wfpy-partial")
    # The file in flight: the one whose hash names the partial.
    files = tmp_path / "hub" / "org--vega" / "files"
    digest = partial.name[: -len(driver.PARTIAL_SUFFIX)]
    (weights,) = [
        p
        for p in files.rglob("*")
        if p.is_file() and hashlib.sha256(p.read_bytes()).hexdigest() == digest
    ]
    name = weights.relative_to(files).as_posix()
    if then == "changed":
        # Still a file the engine reads (a pipeline's config is JSON).
        if weights.suffix == ".json":
            changed = {**json.loads(weights.read_text()), "_changed": True}
            weights.write_text(json.dumps(changed))
        else:
            weights.write_bytes(os.urandom(weights.stat().st_size))
    elif then == "corrupt":
        with partial.open("r+b") as fp:
            fp.write(b"\xff" * min(16, partial.stat().st_size))
    # The next pull, at once.
    (tmp_path / "stub.jsonl").unlink()
    _project(tmp_path, stub_python, tables, download=True, WFPY_STUB_DOWNLOAD_S=0)
    monkeypatch.chdir(Path(source).parent)
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "pull", "vega", "--json-lines") == 0
    lines = _json_lines(capsys.readouterr().out)
    asked = [
        e["resume_size"] for e in _events(tmp_path, "hub.http_get") if e["url"] == weights.name
    ]
    # The whole list is the end's: a restart after the last progress line
    # (a fast pull, which 3.10 makes here most times) is in no progress line.
    assert lines[-1]["outcome"] == "done", lines[-1]
    restarted = [r["name"] for r in lines[-1]["restarted"]]
    if then == "as-kept":
        assert asked == list(kept.values())
        assert restarted == []
    elif then == "changed":
        assert asked == [0]
        assert restarted == [name]
    else:
        assert asked == [*kept.values(), 0]
        assert restarted == [name]
    progress = [line for line in lines if line["event"] == "progress" and "bytesKept" in line]
    if then == "as-kept":
        # From the plan on (a kept part that is not the file is dropped
        # when it is found out, which the first line may come after).
        assert progress[0]["bytesKept"] == sum(kept.values())
    assert (_snapshot(tmp_path, "org/vega") / name).read_bytes() == weights.read_bytes()
    assert _wfpy_partials(tmp_path, "org/vega") == {}
    assert not _notes_in(tmp_path / "hf" / "hub" / "models--org--vega")


def test_a_pull_with_discard_removes_what_a_stopped_download_kept(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``wfpy models pull NAME --discard`` downloads nothing and removes the
    partial files and the note of a download that did not finish; `models
    list --check` names it where bytes are kept."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, stub_python, tables, download=True)
    folder = tmp_path / "hf" / "hub" / "models--org--vega"
    (folder / "blobs").mkdir(parents=True)
    (folder / "blobs" / "e.wfpy-partial").write_bytes(b"12345")
    (folder / driver.PULL_NOTE).write_text(
        json.dumps(
            {
                "model": "org/vega",
                "revision": None,
                "variant": "fp16",
                "startedAt": "2026-12-27T00:00:00Z",
                "files": [
                    {"name": "a.safetensors", "bytes": 10, "path": "snapshots/c/a.safetensors"}
                ],
                "partials": [
                    {"name": "a.safetensors", "path": "blobs/e.wfpy-partial", "bytes": 10}
                ],
            }
        )
    )
    monkeypatch.chdir(Path(source).parent)
    assert _cli(monkeypatch, "models", "list", "--check") == 1
    assert "`wfpy models pull vega --discard` removes what was kept" in capsys.readouterr().out
    assert _cli(monkeypatch, "models", "pull", "vega", "--discard") == 0
    said = capsys.readouterr().out
    assert said.startswith("vega: removed what the download that did not finish had kept: "), said
    assert not (folder / "blobs" / "e.wfpy-partial").exists()
    assert not _notes_in(folder)
    assert _events(tmp_path, "download.files") == []
    assert _cli(monkeypatch, "models", "pull", "vega", "--discard", "--json-lines") == 0
    end = _json_lines(capsys.readouterr().out)[-1]
    assert (end["outcome"], end["partialsKept"], end["bytesKept"]) == ("discarded", 0, 0)


def test_a_discard_beside_a_download_of_the_model_in_flight_is_refused(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """``--discard`` while another pull of the model is fetching a file it
    kept a part of (the hub holds its lock of that file) removes nothing and
    says why (``in-flight``); once that pull has stopped it removes it."""
    _publish(tmp_path, "org/vega")
    tables = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
    source = _project(tmp_path, stub_python, tables, download=True, WFPY_STUB_DOWNLOAD_S=20)
    script = tmp_path / "pull.py"
    script.write_text(_PULL_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    monkeypatch.chdir(Path(source).parent)
    try:
        deadline = time.monotonic() + 60
        while not any(_wfpy_partials(tmp_path, "org/vega").values()):
            assert time.monotonic() < deadline, "the download wrote no partial of wfpy's"
            time.sleep(0.01)
        assert _cli(monkeypatch, "models", "pull", "vega", "--discard") == 1
        err = capsys.readouterr().err
        assert "a download of it is in flight" in err and "nothing removed" in err, err
        assert _wfpy_partials(tmp_path, "org/vega")
        proc.send_signal(signal.SIGINT)
        proc.communicate(timeout=90)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGINT
    assert _cli(monkeypatch, "models", "pull", "vega", "--discard") == 0
    assert capsys.readouterr().out.startswith("vega: removed what the download")
    assert _wfpy_partials(tmp_path, "org/vega") == {}


def test_a_restart_after_the_last_progress_line_is_said_before_the_end() -> None:
    """A file fetched again from its start after the last progress event (a
    fast download has none after it) is said once, before the end's line;
    one a progress event said already is not said again."""
    from wfpy.connectors import ModelTable

    table = ModelTable(name="vega", model="org/vega")
    plan = {"filesTotal": 2, "filesCached": 0, "bytesTotal": 2 * MIB, "sizesUnknown": 0}
    first = {"name": "a.json", "why": "changed on the server"}
    second = {"name": "b.safetensors", "why": "not the file the hub names"}
    said: list[str] = []
    lines = gen._DownloadLines("", table, "default", say_line=said.append)
    for event in (
        {"event": "downloading", "cache": "/c", "bytes": 0, "seconds": 0},
        {"event": "downloading", **plan, "filesDone": 0, "bytesDone": 0, "restarted": []},
        {"event": "downloading", **plan, "filesDone": 1, "bytesDone": MIB, "restarted": [first]},
        {
            "event": "downloaded",
            **plan,
            "bytesDone": 2 * MIB,
            "bytesCached": 0,
            "seconds": 2.0,
            "bytesPerSecond": float(MIB),
            "bytes": 2 * MIB,
            "restarted": [first, second],
        },
    ):
        lines.event(event)
    assert said[2:] == [
        "  a.json: changed on the server",
        "  b.safetensors: not the file the hub names",
        "  2 MB in 2 s, 1.0 MB/s on average",
    ]


def _revision_download(
    tmp_path: Path,
    served: bytes,
    revision: str,
    *,
    size: int | None = -1,
    request: dict[str, Any] | None = None,
    **behaviour: Any,
) -> Any:
    """`_continued` of a tally of ``org/vega`` at ``revision`` that has read
    the notes before it (`_Tally.start`), with a stand-in ``http_get``:
    ``fail_at`` drops the connection there on the first call; ``whole``
    sends the whole file whatever the range (the hub then truncates);
    ``status`` raises an error of that HTTP status where a range is asked."""
    calls: list[int] = []

    def http_get(url: str, out: Any, *, resume_size: int = 0, **kwargs: Any) -> None:
        calls.append(resume_size)
        if behaviour.get("status") and resume_size:
            response = types.SimpleNamespace(status_code=behaviour["status"])
            raise _HTTPError(response)
        if behaviour.get("whole") and resume_size:
            out.seek(max(out.tell() - resume_size, 0))
            out.truncate()
            resume_size = 0
        fail_at = behaviour.get("fail_at")
        end = len(served) if fail_at is None or len(calls) > 1 else fail_at
        out.write(served[resume_size:end])
        if end < len(served):
            raise OSError("the connection dropped")

    asked = {**(request or {"model": "org/vega"}), "revision": revision}
    cache = tmp_path / "hub"
    folder = Path(driver._repo_folder(str(cache), str(asked["model"])))
    (folder / "snapshots" / revision).mkdir(parents=True, exist_ok=True)
    (folder / "blobs").mkdir(exist_ok=True)
    tally = driver._Tally(asked, _Told())
    tally.start(str(cache))
    tally.stop()
    info = types.SimpleNamespace(
        filename="a.safetensors",
        file_size=len(served) if size == -1 else size,
        is_cached=False,
        local_path=str(folder / "snapshots" / revision / "a.safetensors"),
    )
    tally.plan([info])
    hub_file = types.SimpleNamespace(is_xet_available=lambda: False)
    download = driver._continued(
        hub_file, None, http_get, lambda src, dst: os.replace(src, dst), tally
    )
    return download, calls, tally, folder


class _HTTPError(Exception):
    def __init__(self, response: Any) -> None:
        super().__init__("http")
        self.response = response


def _args_of(folder: Path, data: bytes, *, size: int | None = -1, etag: str = "") -> dict[str, Any]:
    blob, tag = _blob_of(folder, data)
    return dict(
        incomplete_path=Path(str(blob) + ".incomplete"), destination_path=blob,
        url_to_download="u", headers={}, expected_size=len(data) if size == -1 else size,
        filename="a.safetensors", force_download=False, etag=etag or tag, xet_file_data=None,
    )  # fmt: skip


def test_a_pull_of_another_revision_leaves_the_others_partial(tmp_path: Path) -> None:
    """A partial is its blob's: a pull of another revision whose file of the
    same name is another blob neither removes the first revision's partial
    nor says a change on the server, and each download writes a note of its
    own; the first revision goes on from its bytes after."""
    one, two = os.urandom(200_000), os.urandom(200_000)
    first, _calls, _tally, folder = _revision_download(tmp_path, one, "r1", fail_at=120_000)
    with pytest.raises(OSError, match="dropped"):
        first(**_args_of(folder, one))
    kept = Path(str(_blob_of(folder, one)[0]) + driver.PARTIAL_SUFFIX)
    second, _calls, tally, _ = _revision_download(tmp_path, two, "r2")
    second(**_args_of(folder, two))
    assert kept.stat().st_size == 120_000
    assert tally.tell.restarted == []
    assert len(_notes_in(folder)) == 2
    again, calls, tally, _ = _revision_download(tmp_path, one, "r1")
    again(**_args_of(folder, one))
    assert calls == [120_000] and _blob_of(folder, one)[0].read_bytes() == one
    assert tally.tell.restarted == []


def test_a_changed_files_partial_is_removed_only_where_no_download_holds_it(
    tmp_path: Path,
) -> None:
    """Of the same revision, a partial under another etag (the file changed
    on the server) is removed and said, unless a download holds its file's
    lock (the hub's), which another process's download of it does."""
    import fcntl

    old, new = os.urandom(100_000), os.urandom(100_000)
    first, _calls, _tally, folder = _revision_download(tmp_path, old, "main", fail_at=50_000)
    with pytest.raises(OSError, match="dropped"):
        first(**_args_of(folder, old))
    tag = _blob_of(folder, old)[1]
    partial = folder / "blobs" / f"{tag}{driver.PARTIAL_SUFFIX}"
    locks = tmp_path / "hub" / ".locks" / folder.name
    locks.mkdir(parents=True, exist_ok=True)
    held = os.open(locks / f"{tag}.lock", os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        changed, _calls, tally, _ = _revision_download(tmp_path, new, "main")
        changed(**_args_of(folder, new))
        assert partial.exists() and tally.tell.restarted == []
    finally:
        os.close(held)
    newer = os.urandom(100_000)
    changed, _calls, tally, _ = _revision_download(tmp_path, newer, "main")
    changed(**_args_of(folder, newer))
    assert not partial.exists()
    assert [r["why"] for r in tally.tell.restarted] == [
        "changed on the server since the last download: fetched from its start"
    ]


def test_a_whole_partial_of_a_size_the_hub_did_not_give_is_held_to_its_hash(
    tmp_path: Path,
) -> None:
    """A partial that holds the whole file, of a size the hub gave none for:
    the server answers its range with 416, and the part is held to the
    file's hash and moved, not failed for good."""
    data = os.urandom(80_000)
    download, calls, _tally, folder = _revision_download(
        tmp_path, data, "main", size=None, status=416
    )
    blob, tag = _blob_of(folder, data)
    Path(str(blob) + driver.PARTIAL_SUFFIX).write_bytes(data)
    download(**_args_of(folder, data, size=None))
    assert calls == [80_000] and blob.read_bytes() == data
    # Nothing written by this download, the part kept counted as kept.
    _tally.stop()
    assert (_tally.tell.state()["written"], _tally.resumed) == (0, 0)


def test_a_part_kept_that_cannot_be_gone_on_from_is_said(tmp_path: Path) -> None:
    """A part longer than the file, a part of a file the hub gives no hash
    for, and a server that sends the whole file for a range: each file is
    fetched from its start and said in ``restarted``, and the figures are
    what is on disk and what was written."""
    data = os.urandom(60_000)
    download, calls, tally, folder = _revision_download(tmp_path, data, "main")
    blob, tag = _blob_of(folder, data)
    partial = Path(str(blob) + driver.PARTIAL_SUFFIX)
    partial.write_bytes(data + b"more")
    download(**_args_of(folder, data))
    assert calls == [0] and blob.read_bytes() == data
    assert [r["why"] for r in tally.tell.restarted] == [
        "the part kept is longer than the file: fetched from its start"
    ]
    # No hash to hold it to: not gone on from.
    blob.unlink()
    download, calls, tally, _ = _revision_download(tmp_path, data, "main")
    partial.write_bytes(data[:30_000])
    download(**_args_of(folder, data, etag='W/"not-a-hash"'))
    assert calls == [0] and blob.read_bytes() == data
    assert [r["why"] for r in tally.tell.restarted] == [
        "the hub gives no hash to hold the part kept to: fetched from its start"
    ]
    # The whole file for a range: the hub wrote it from its start.
    blob.unlink()
    download, calls, tally, _ = _revision_download(tmp_path, data, "main", whole=True)
    partial.write_bytes(data[:30_000])
    download(**_args_of(folder, data))
    assert calls == [30_000] and blob.read_bytes() == data
    assert [r["why"] for r in tally.tell.restarted] == [
        "the server sent the whole file, not the bytes after the part kept: fetched from its start"
    ]
    assert (tally.kept["a.safetensors"], tally.resumed) == (0, 0)


def test_a_plan_with_a_kept_part_longer_than_its_file_keeps_none_of_it(tmp_path: Path) -> None:
    data = os.urandom(10_000)
    first, _calls, _tally, folder = _revision_download(tmp_path, data, "main", fail_at=5_000)
    with pytest.raises(OSError, match="dropped"):
        first(**_args_of(folder, data))
    partial = Path(str(_blob_of(folder, data)[0]) + driver.PARTIAL_SUFFIX)
    partial.write_bytes(os.urandom(20_000))
    _download, _calls, tally, _ = _revision_download(tmp_path, data, "main")
    assert tally.state()["bytes_kept"] == 0


def test_a_discard_removes_a_partial_under_its_files_lock_only(tmp_path: Path) -> None:
    """``--discard``'s removal takes each file's lock for the removal: a file
    a download holds is left with its note, and named."""
    import fcntl

    data = os.urandom(10_000)
    first, _calls, _tally, folder = _revision_download(tmp_path, data, "main", fail_at=5_000)
    with pytest.raises(OSError, match="dropped"):
        first(**_args_of(folder, data))
    tag = _blob_of(folder, data)[1]
    cache = str(tmp_path / "hub")
    locks = tmp_path / "hub" / ".locks" / folder.name
    locks.mkdir(parents=True, exist_ok=True)
    held = os.open(locks / f"{tag}.lock", os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(held, fcntl.LOCK_EX)
        busy = driver._drop_pull_note(cache, {"model": "org/vega"}, any_revision=True)
        assert busy == ["a.safetensors"]
        assert (folder / "blobs" / f"{tag}{driver.PARTIAL_SUFFIX}").exists()
        assert _notes_in(folder)
    finally:
        os.close(held)
    assert driver._drop_pull_note(cache, {"model": "org/vega"}, any_revision=True) == []
    assert not _notes_in(folder)


def test_a_file_past_the_hubs_bound_for_http_is_refused_at_the_plan(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file the hub library would refuse over plain HTTP at its first byte
    (``MAX_HTTP_DOWNLOAD_SIZE``) is refused before any byte, in words that
    name ``WFPY_DOWNLOAD_XET=1``."""
    monkeypatch.setenv("HF_HUB_DISABLE_XET", "1")
    monkeypatch.setitem(
        sys.modules, "huggingface_hub.constants", types.SimpleNamespace(MAX_HTTP_DOWNLOAD_SIZE=4)
    )
    with pytest.raises(OSError, match="WFPY_DOWNLOAD_XET=1"):
        _planned_tally(tmp_path, {"model": "org/vega"})


_PULL_LORA_JSON = _PULL_JSON.replace('"vega"', '"style"')


@_READS_OPEN_FILES
@pytest.mark.parametrize("then", ["as-kept", "changed", "discard"])
def test_a_stopped_lora_pull_goes_on_from_the_bytes_it_kept(
    tmp_path: Path,
    stub_python: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    then: str,
) -> None:
    """A LoRA's pull goes on as a model's: stopped by a Ctrl-C, its file's
    bytes stay in wfpy's partial (the hub's own removed), `models list
    --check` says the LoRA's download unfinished with the bytes kept, and
    the next pull asks the hub from the byte kept; a file changed on the hub
    since is fetched from its start and said; `--discard` removes what was
    kept and downloads nothing."""
    _publish_lora(tmp_path, "org/style")
    weight = "pytorch_lora_weights.safetensors"
    remote = tmp_path / "hub" / "org--style" / "files" / weight
    remote.write_bytes(os.urandom(300_000))
    tables = (
        _folder_model(tmp_path) + f'[loras.style]\nmodel = "org/style"\nweight_name = "{weight}"\n'
    )
    source = _project(tmp_path, stub_python, tables, WFPY_STUB_DOWNLOAD_S=20)
    script = tmp_path / "pull.py"
    script.write_text(_PULL_LORA_JSON)
    proc = subprocess.Popen(
        [sys.executable, str(script)],
        cwd=str(Path(source).parent),
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + 60
        while not any(_wfpy_partials(tmp_path, "org/style").values()):
            assert time.monotonic() < deadline, "the download wrote no partial of wfpy's"
            time.sleep(0.01)
        proc.send_signal(signal.SIGINT)
        out, err = proc.communicate(timeout=90)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=30)
    assert proc.returncode == -signal.SIGINT, err[-3000:]
    end = json.loads(out.splitlines()[-1])
    kept = _wfpy_partials(tmp_path, "org/style")
    assert len(kept) == 1 and all(kept.values()), kept
    assert (end["outcome"], end["bytesKept"]) == ("stopped", sum(kept.values()))
    assert _incomplete(tmp_path, "org/style") == []
    monkeypatch.chdir(Path(source).parent)
    capsys.readouterr()
    assert _cli(monkeypatch, "models", "list", "--check", "--json") == 1
    (row,) = json.loads(capsys.readouterr().out)["loras"]
    assert row["unfinished"]["bytesKept"] == sum(kept.values()), row
    assert "it holds revision" not in row["reason"], row
    (tmp_path / "stub.jsonl").unlink()
    _project(tmp_path, stub_python, tables, WFPY_STUB_DOWNLOAD_S=0)
    if then == "discard":
        assert _cli(monkeypatch, "models", "pull", "style", "--discard", "--json-lines") == 0
        last = _json_lines(capsys.readouterr().out)[-1]
        assert (last["outcome"], last["bytesKept"]) == ("discarded", sum(kept.values()))
        assert _wfpy_partials(tmp_path, "org/style") == {}
        assert not _notes_in(tmp_path / "hf" / "hub" / "models--org--style")
        assert _events(tmp_path, "download.files") == []
        return
    if then == "changed":
        remote.write_bytes(os.urandom(300_000))
    assert _cli(monkeypatch, "models", "pull", "style", "--json-lines") == 0
    lines = _json_lines(capsys.readouterr().out)
    asked = [e["resume_size"] for e in _events(tmp_path, "hub.http_get")]
    restarted = [r["name"] for r in lines[-1]["restarted"]]
    if then == "as-kept":
        assert (asked, restarted) == (list(kept.values()), [])
    else:
        assert (asked, restarted) == ([0], [weight])
    snapshot = tmp_path / "hf" / "hub" / "models--org--style" / "snapshots" / COMMIT
    assert (snapshot / weight).read_bytes() == remote.read_bytes()
    assert _wfpy_partials(tmp_path, "org/style") == {}
    assert not _notes_in(tmp_path / "hf" / "hub" / "models--org--style")


#: A model and two LoRAs of one repository: a LoRA's file, and a LoRA read
#: as the .safetensors file at the top of the repository (no ``weightName``).
_ONE_REPOSITORY = {
    "model": {"model": "org/m"},
    "lora-file": {"model": "org/m", "kind": "lora", "weightName": "a.safetensors"},
    "lora-folder": {"model": "org/m", "kind": "lora"},
}


def _stopped_downloads(tmp_path: Path) -> tuple[dict[str, Path], dict[str, str]]:
    """Each of ``_ONE_REPOSITORY`` stopped halfway: its partial, its tag."""
    partials, tags = {}, {}
    for which, request in _ONE_REPOSITORY.items():
        data = os.urandom(20_000)
        first, _calls, _tally, folder = _revision_download(
            tmp_path, data, "main", request=request, fail_at=10_000
        )
        with pytest.raises(OSError, match="dropped"):
            first(**_args_of(folder, data))
        tags[which] = _blob_of(folder, data)[1]
        partials[which] = folder / "blobs" / f"{tags[which]}{driver.PARTIAL_SUFFIX}"
        assert partials[which].stat().st_size == 10_000
    return partials, tags


@pytest.mark.parametrize("discarded", list(_ONE_REPOSITORY))
def test_a_discard_is_of_its_own_model_or_lora_file_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, discarded: str
) -> None:
    """A model and the LoRAs of its repository are each a download of their
    own, and so is each LoRA file: `--discard` of one removes its own kept
    part and note alone, is not refused while another of them is fetched,
    and a stopped pull's `bytesKept` counts its own bytes alone."""
    import fcntl

    from wfpy import cli

    partials, tags = _stopped_downloads(tmp_path)
    cache = str(tmp_path / "hub")
    monkeypatch.setattr(driver, "_hub_cache", lambda: cache)
    request = {**_ONE_REPOSITORY[discarded], "revision": "main"}
    said: set[tuple[str, str]] = set()
    tally = driver._Tally(request, lambda **far: None, lambda p: said.add(os.path.split(p)))
    tally.start(cache)
    tally.stop()
    assert cli._kept_on_disk({"keeps": said}) == (10_000, 1)
    locks = tmp_path / "hub" / ".locks" / "models--org--m"
    locks.mkdir(parents=True, exist_ok=True)
    held = []
    try:
        # Every other download of the repository in flight: none is this one's.
        for which, tag in tags.items():
            if which != discarded:
                held.append(os.open(locks / f"{tag}.lock", os.O_RDWR | os.O_CREAT))
                fcntl.flock(held[-1], fcntl.LOCK_EX)
        gone = driver._drop_kept(cache, request, discarded)
    finally:
        for fd in held:
            os.close(fd)
    assert (gone["partialsKept"], gone["bytesKept"]) == (1, 10_000)
    assert {w: p.exists() for w, p in partials.items()} == {w: w != discarded for w in partials}
    for which, other in _ONE_REPOSITORY.items():
        noted = driver._pull_notes(cache, other, any_revision=True)
        assert bool(noted) == (which != discarded), which


@pytest.mark.parametrize("which", ["lora-file", "lora-folder"])
def test_a_lora_found_whole_drops_its_stale_note_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: str
) -> None:
    """A LoRA whose download stopped and whose file the cache then holds
    whole (fetched by other means) drops its note when it is found, in both
    forms; the notes of the rest of its repository stay."""
    _stopped_downloads(tmp_path)
    cache = str(tmp_path / "hub")
    snapshot = tmp_path / "hub" / "models--org--m" / "snapshots" / "main"
    (snapshot / "a.safetensors").write_bytes(b"whole")
    hub = types.SimpleNamespace(
        hf_hub_download=lambda model, name, **kwargs: str(snapshot / name),
        snapshot_download=lambda model, **kwargs: str(snapshot),
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(driver, "_hub_cache", lambda: cache)
    lora = {"name": "a", **_ONE_REPOSITORY[which], "revision": "main"}
    assert driver._lora_file(lora) == (str(snapshot / "a.safetensors"), "")
    for other, request in _ONE_REPOSITORY.items():
        noted = driver._pull_notes(cache, request, any_revision=True)
        assert bool(noted) == (other != which), other


def test_a_dry_looks_events_enter_no_download_state() -> None:
    """A dry look's ``downloading`` (``dryRun``) leaves the request out of
    the download state: it is bounded as a check, by ``load_timeout_s``."""
    pending = _client_module._Pending(None)
    pending.mark(event="downloading", progress=(0, None, None, None, None), dry=True)
    assert not pending.downloading and pending.last == "downloading"
    pending.mark(event="downloading", progress=(0, None, None, None, None))
    assert pending.downloading


def test_a_video_model_that_makes_sound_says_its_mp4_is_silent(
    tmp_path: Path,
    stub_python: str,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """LTX-2's call gives the sound it made beside the frames
    (``LTX2PipelineOutput.audio``): a video agent keeps the frames, and the
    run says once, of two firings, that the agent's .mp4 has no sound."""
    source = _project(tmp_path, stub_python, _video_model(tmp_path, cls="LTX2Pipeline"))
    options = {"steps": 1, "frames": 9, "size": "64x64"}
    Subjects, Director = _subjects("waves", "rain"), _director(options=options)

    @workflow(outputs={"Video": File})
    def film() -> None:
        s, f = Subjects(), Director()
        connect(s.Out, f.Subject)
        connect(f.Video, "Video")

    out = _run(film, tmp_path, source)
    assert len(out["Video"]) == 2
    printed = capsys.readouterr().out
    line = (
        "[wfpy][agent] f: this model makes sound with its video, but a video agent keeps only "
        "the picture, so f's .mp4 has no sound. Detail: LTX2Pipeline gives its sound as "
        "`audio`, which wfpy does not write."
    )
    assert printed.count(line) == 1, printed

    # The words are the engine's, said in the model's process: wfpy's own loads
    # no code of it for them.
    monkeypatch.setattr(host_program, "FolderEngine", None)
    assert len(_run(film, tmp_path, source)["Video"]) == 2
    assert capsys.readouterr().out.count(line) == 1


@pytest.mark.parametrize(("silent", "dropped"), [("2", True), ("1", True), ("1,2", False)])
def test_the_sound_of_any_video_of_a_firing_is_said_to_be_dropped(
    tmp_path: Path, stub_python: str, silent: str, dropped: bool
) -> None:
    folder = _video_pipeline(tmp_path / "models" / "v", cls="LTX2Pipeline")
    options = {"steps": 1, "frames": 9, "size": "64x64"}
    request = _video_generate(tmp_path, folder, options, (".mp4", ".mp4"))
    with _stub_host(tmp_path, stub_python, WFPY_STUB_SILENT=silent) as host:
        host.request(_video_load(folder), timeout=60)
        reply = host.request(request, timeout=60)
    said = {"pipeline": "LTX2Pipeline"} if dropped else None
    assert reply["record"].get("soundDropped") == said


def test_wan_2_2_ti2v_takes_sides_of_32_and_says_so(tmp_path: Path, stub_python: str) -> None:
    """Wan 2.2 TI2V-5B's VAE has a spatial factor of 16, so its sides are
    multiples of 32 (16 times the transformer's patch of 2), not Wan 2.1's
    16: the pipeline would make 1280x704 of 1280x720 with a warning only;
    the engine refuses it before the call, naming the two sizes it takes."""
    ti2v = _video_pipeline(tmp_path / "models" / "ti2v", cls="WanPipeline", **WAN_TI2V)
    with _stub_host(tmp_path, stub_python) as host:
        host.request(_video_load(ti2v), timeout=60)
        with pytest.raises(ModelHostError) as err:
            host.request(
                _video_generate(tmp_path, ti2v, {"steps": 1, "size": "1280x720", "frames": 5}),
                timeout=60,
            )
    assert err.value.code == "bad-options"
    assert str(err.value) == (
        "WanPipeline makes frames whose width and height divide by 32, and size = 1280x720 does "
        "not: give 1280x704 or 1280x736"
    )
    assert _events(tmp_path, "pipe.call") == []

    configs = [{"patch_size": [1, 2, 2]}], {"scale_factor_spatial": 16}
    assert driver.wan_size_factor("WanPipeline", *configs) == 32
    assert driver.wan_size_factor("WanPipeline", [{}], {}) == 16
    assert driver.wan_size_factor("CogVideoXPipeline", *configs) is None
