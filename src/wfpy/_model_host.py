"""The model host: a process that keeps generation models loaded for wfpy.

wfpy starts this file by its path, ``<python> -I <this file>``, with the
interpreter a ``[hosts.<name>]`` table names (``_model_host_client``). It is
not imported by wfpy and imports nothing of wfpy: the interpreter that runs it
is usually another environment, one with the PyTorch build for the machine's
GPU, in which wfpy is not installed. Running the file of the wfpy that starts
it keeps both ends of the protocol at one version. It holds itself to the
standard library and to the syntax of Python 3.10. wfpy itself needs 3.11,
and the fake engine runs on wfpy's own interpreter, but a table can name an
older interpreter for a host, which is then told what is missing
(`_missing_message`) instead of failing to parse this file. An engine imports
what it needs (torch, diffusers) when it is first used.

The protocol is one JSON object per line: requests on stdin, replies and
events on stdout. Every request has an ``id`` (an integer or a string) and
every reply carries the ``id`` it answers and ``ok``. Requests may overlap:
the main thread reads them, and each ``load``, ``generate`` and ``release``
runs on a thread of its own, so that a ``cancel`` is read while a generation
runs. The host answers each request at once, with its reply or an event, so
that wfpy can tell a host that works from one that does not answer.

==========  ===============================================================
request     what the host does
==========  ===============================================================
hello       checks the protocol version; answers ``python``, ``pid``
load        loads the model of ``key`` unless it is loaded; event
            ``loading`` when it loads (or waits for another's load of the
            key); answers ``loadMs``
generate    takes the model's lock and a slot of the device, generates,
            writes each output file; events ``waiting``, ``started``,
            ``step``; answers ``outputs``, ``waitMs``, ``inferenceMs``
cancel      marks request ``target``: a generation ends with ``cancelled``
            at the end of its current step; a load stops its download, or
            does not start one, and is otherwise left to end
release     drops the model of ``key``
pull        says whether a model is in the cache, and downloads it first
            when ``download`` is true; event ``checking`` at once, then
            ``downloading`` and ``downloaded``; answers ``cached``,
            ``path``, ``files``, ``bytes``
==========  ===============================================================

A load that may download (``download`` true) and has to downloads before it
loads, with the events of a pull. The download runs in a process of its own,
the host's child (``<python> -I <this file> --download``), so that a cancel
ends it at once, which nothing inside a library's download allows, and the
models the host holds stay loaded.

An error is ``{"id": ..., "ok": false, "error": {"code": ..., "message":
...}}``, the codes those of ``ERROR_CODES``. A message the host cannot read
gets the error ``bad-request`` and the host goes on; a line that the end of
stdin cut short is not run. No image or video crosses the pipe: a request
names the files to read and to write, on the same file system. An engine
writes each file at the path it is given, with the port's extension, which an
image library reads to choose the format; wfpy removes the file of a
generation that does not succeed, whole or in part.

Standard output is the protocol's and nothing else's. At its start the host
keeps the descriptor of stdout for the protocol and points descriptor 1 at
stderr: whatever a library prints goes to stderr, which wfpy logs, and can
never break a line of the protocol.

Every line the host writes starts with the ``id`` it is of, and is at most
``MAX_LINE_BYTES`` long: an error's message is cut to its start and its end,
and a reply that would be longer is replaced by an error that says so. wfpy
reads no line past its own limit, four times as long, and fails the request
a line's start names.

The host ends when wfpy is gone, generation or not, by three watches:

- when its stdin ends (wfpy closed it, or wfpy's process ended);
- when its parent process, read at its start, is no longer its parent;
- when wfpy's process, whose id wfpy gives it in ``WFPY_MODEL_HOST_PARENT``,
  no longer exists (POSIX only, and in wfpy's pid namespace only).

The second and third are looked at once at the start, before any request is
read, and then every ``PARENT_POLL_S``. They are for a wfpy killed while a
process it forked (``multiprocessing`` forks on Linux up to Python 3.13)
holds the write end of the host's stdin, which then never ends. The parent is
the process that started the host: wfpy, or a wrapper the table names as its
interpreter, which the second does not see past and the third does. The
third also sees a wfpy that died before the host read its parent, whose
parent was by then another process already.

A process id means something only in its pid namespace. wfpy gives its own
namespace with its id (``WFPY_MODEL_HOST_PID_NS``), and the host watches the
id only when it can tell that it is in the same one: both know theirs and
they are equal, or neither has one (a system with no pid namespaces). A host
started in a namespace of its own, by a sandbox that unshares pids
(``bwrap --unshare-pid``, firejail, nsjail, ``apptainer --pid``), does not
see wfpy's process at that id; it says once on its stderr that it does not
watch it, and the other two watches are what is left. On Windows, which wfpy
does not test, a parent's id does not change when it exits, and asking
whether a process exists with ``os.kill(pid, 0)`` ends it, so only the first
holds there; Windows has no fork.
"""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import signal
import struct
import subprocess
import sys
import threading
import time
import traceback
import zlib
from typing import IO, Any, Callable

PROTOCOL = 1

#: The error codes of a reply (docs/proposals/generation-agents.md, The protocol).
ERROR_CODES = (
    "bad-request",
    "bad-options",
    "engine-missing",
    "device-unsupported",
    "unsupported-pipeline",
    "not-cached",
    "download-failed",
    "unsafe-model",
    "no-memory",
    "out-of-memory",
    "bad-input",
    "cancelled",
    "released",
    "blank-output",
    "lora-mismatch",
    "failed",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXTS = (".mp4", ".gif")

#: How long a fake step or load told to block (a negative time) blocks: long
#: past any test's limit, and still an end, so a host nobody stops ends too.
_BLOCK_CAP_S = 600.0
#: How often a request waiting for a model or a device looks at its cancel.
_POLL_S = 0.2
#: How often the host looks at its parent process and at wfpy's: a host whose
#: wfpy is gone ends within this time, even when stdin does not end.
PARENT_POLL_S = 1.0
#: The variable in which wfpy gives the host its own process id.
PARENT_ENV = "WFPY_MODEL_HOST_PARENT"
#: What a process does before it ends because its parent is gone: a host ends
#: its downloads, and a download process removes its partial files.
_AT_END: list[Callable[[], None]] = []
#: The variable in which wfpy gives the host its pid namespace (``_pid_namespace``).
PID_NS_ENV = "WFPY_MODEL_HOST_PID_NS"
#: The longest line the host writes, a quarter of what wfpy reads
#: (``_model_host_client.STDOUT_LINE_BYTES``): no reply of the host's own is
#: lost to that limit.
MAX_LINE_BYTES = 1 << 18
#: An error's message longer than this keeps its start and its end.
MAX_ERROR_CHARS = 4000
#: The cancels of ids the host has not seen (yet) that it keeps: a cancel can
#: be read before the request it names, but one of an id that never comes, or
#: has ended, is kept no longer than this many cancels.
_EARLY_CANCELS = 256
#: The most pixels the fake engine writes to one file, frames counted: two
#: thousand by two thousand, which a test never needs, and a mistyped size
#: would otherwise ask of the memory.
_FAKE_MAX_PIXELS = 2048 * 2048
#: How often a download says how far it is (the event ``downloading``).
DOWNLOAD_REPORT_S = 1.0
#: The argument that makes this file a download process (``_download_main``).
DOWNLOAD_ARG = "--download"
#: How long a host that ends (the end of its stdin, or its parent gone) waits,
#: in all, for its downloads to end and their partial files to be removed
#: (``_end_downloads``): well within the ten seconds wfpy gives a closing host
#: before it kills its process group.
DOWNLOAD_END_S = 3.0
#: How long the host waits for a download it stopped (SIGSTOP) to be stopped,
#: before it reads the files the download has open.
STOPPED_WAIT_S = 0.5
#: On macOS, the time between two reads of a stopped process's open files
#: (``_settled_open_files``): its state says stopped before the threads that
#: were off a CPU in the kernel have finished their system calls, and an
#: ``open()`` among them gives the process a file after the first read. A
#: thread that was preempted runs again within a scheduling quantum, 10 ms
#: on macOS; the reads go on until two in a row agree, within the stop's
#: own bound. A system call asleep longer than this (a slow disk) is not
#: waited for.
OPEN_FILES_SETTLE_S = 0.01
_MIB = 1024 * 1024
#: What a host does with a loaded model between firings (``residency`` of a
#: model's or a host's table): ``auto`` keeps the models that fit together,
#: and releases an idle one, the least recently used first, when a load needs
#: its room; ``firing`` releases a model once its generation ends and no
#: other generation of it is in flight or waiting; ``run`` keeps a model
#: until the host ends, and a load that does not fit is refused.
RESIDENCIES = ("auto", "firing", "run")
#: How long a model a load answered for stays kept for the generation of the
#: same firing (``firing`` of the two requests): it is not released for room
#: in between, so that two models that do not fit together, fired in
#: parallel, each run their generation before the other's load takes the
#: room. The client sends the generation as soon as the load's reply is read;
#: past this, a generation that has not come finds its model released, and
#: wfpy loads it again (``released``); a model of residency ``firing`` whose
#: hold lapses unused is released then. ``WFPY_MODEL_HOST_RESERVED_S`` sets
#: it, for the tests of a hold that lapses.
RESERVED_S = 30.0


class HostError(Exception):
    """A failure with one of ``ERROR_CODES``, said to wfpy as it is. One that
    a model's pipeline raised is ``untrusted``: the host releases the model
    before it answers (``Host._release_untrusted``). ``lora`` names the LoRA
    an error is of, which the reply's error carries."""

    def __init__(
        self, code: str, message: str, *, untrusted: bool = False, lora: str | None = None
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.untrusted = untrusted
        self.lora = lora


class Cancelled(Exception):
    """Raised at the end of a step of a request that was cancelled."""


class Request:
    """A ``generate``, ``load`` or ``pull`` in progress: what a ``cancel``
    marks."""

    def __init__(self, rid: Any, label: str) -> None:
        self.id = rid
        self.label = label
        self.cancelled = threading.Event()


class Loaded:
    """A loaded model and the lock that lets one call at a time use it: a
    diffusers pipeline keeps per-call state in its scheduler, and two calls on
    one pipeline fail. ``name`` is its table's, for a message. What it takes
    of the device is its weights there (``device_weights_mb``) and, while it
    generates, what a generation adds to them: the most any of its
    generations added (``call_mb``). A model released while a generation
    waited for it is ``released``, and ``why`` says by what."""

    def __init__(
        self,
        key: str,
        engine: Engine,
        model: Any,
        load_ms: int,
        name: str = "",
        residency: str = "auto",
    ) -> None:
        self.key = key
        self.engine = engine
        self.model = model
        self.load_ms = load_ms
        self.name = name or key
        self.call_lock = threading.Lock()
        self.holder = ""
        self.last_used = time.monotonic()
        self.released = False
        self.why = ""
        #: What the host does with it between firings (``RESIDENCIES``): the
        #: last load's, and ``run`` once any load has said ``run``.
        self.residency = residency
        #: The generations of it in flight or waiting, and the firings a load
        #: answered whose generation has not come yet (each until its
        #: deadline, ``RESERVED_S``): while either is not empty the model is
        #: in use, and never released for room. Under the host's guard.
        self.active = 0
        self.reserved: dict[str, float] = {}
        #: A hold of a ``firing`` model lapsed unused: it is released.
        self.lapsed = False
        #: A generation of it ran while a load, a release or another
        #: generation used the device: its figure was not kept.
        self.overlapped = False
        #: Its entry among the releases under way, once taken out of the
        #: pool: each release is counted by its instance, not by its key,
        #: since a model can be loaded again while its last release runs.
        self.release_tag = ""

    def weights_mb(self) -> int:
        return int(getattr(self.model, "device_weights_mb", 0) or 0)

    def call_mb(self) -> int | None:
        value = getattr(self.model, "call_mb", None)
        return None if value is None else int(value)

    def size(self) -> str:
        """What the model takes, for a message: ``3,141 MB of weights, and
        6,017 MB more at its largest generation``."""
        weights = f"{self.weights_mb():,} MB of weights"
        call = self.call_mb()
        if call is None:
            return f"{weights}, no generation measured yet"
        return f"{weights}, and {call:,} MB more at its largest generation"


class _Waiter:
    """A load that waits for room, in the host's queue: the first is the one
    room is made for, and a model it waits on (``wants``) takes no new firing
    until it has been served."""

    def __init__(self, key: str, name: str) -> None:
        self.key = key
        self.name = name
        self.wants: set[str] = set()


#: What a model named in a ``waiting`` event's ``holders`` is doing: in use
#: (a generation in flight or waiting, or a firing a load answered), loading
#: for room it has, being released (its room is coming), the load room is
#: made for first (``turn``), or a load of the same model waiting for room.
HOLDS = ("in-use", "loading", "releasing", "turn", "same-model-load")


def _holder(name: str, holds: str) -> dict[str, str]:
    """An entry of a ``waiting`` event's ``holders``."""
    return {"name": name, "holds": holds}


class Job:
    """What an engine's load or pull may use of the host: its settings, the
    request's cancel, and a way to send the request's events."""

    def __init__(self, host: Host, cancel: Request, request: dict[str, Any] | None = None) -> None:
        self.host = host
        self.cancel = cancel
        #: The load's request, for the room it asks for (``Host.make_room``).
        self.request: dict[str, Any] = request or {}
        #: The models released to make room for the load, as said in its reply.
        self.released: list[dict[str, Any]] = []
        #: The time the load waited for room, which is not the load's own.
        self.waited_s = 0.0

    def send(self, event: str, **fields: Any) -> None:
        self.host.send({"id": self.cancel.id, "event": event, **fields})


class Engine:
    """What loads a model and generates with it."""

    name = ""

    def load(self, request: dict[str, Any], job: Job) -> Any:
        raise NotImplementedError

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        """Whether the model is in the engine's cache, after a download when
        ``request["download"]``: ``cached``, ``path``, ``files``, ``bytes``."""
        raise NotImplementedError

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        """Whether a LoRA of a load's ``loras`` is not where the generation
        will read it: a load of a model that is loaded then fetches it."""
        return False

    def fetch_loras(self, request: dict[str, Any], job: Job) -> None:
        """Make sure the file of each LoRA of a load's ``loras`` is there,
        downloaded where the LoRA's ``download`` allows it."""
        return None

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        raise NotImplementedError

    def release(self, model: Any) -> None:
        return None

    def memory_now(self, model: Any) -> str:
        """What the host holds of the model's device, for a message; empty
        where the engine cannot tell."""
        return ""

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """What a load of ``request`` would take, without loading it:
        ``weightsMb`` (None where it cannot be known, with ``why``), and the
        device's figures the host's room is read from (``torch``,
        ``device``)."""
        return {"weightsMb": None, "why": f"the {self.name} engine gives no figure"}

    def room_device(self, host: Host) -> tuple[Any, str]:
        """PyTorch and the device a room is read on, once the engine has
        imported it; (None, "") for an engine without device figures."""
        return None, ""


# ── The fake engine ──────────────────────────────────────────────────────


class FakeModel:
    def __init__(self, model: str, settings: dict[str, Any]) -> None:
        self.model = model
        self.settings = settings
        #: The figures the diffusers engine measures on CUDA, as its table
        #: gives them (``weights_mb``, ``call_mb``): the second once a
        #: generation has run.
        self.device_weights_mb = int(settings.get("weights_mb") or 0)
        self.call_mb: int | None = None


class FakeEngine(Engine):
    """Writes a PNG, or an animated GIF, whose colours come from the seed.

    It loads nothing and needs nothing beyond the standard library, so wfpy's
    tests run the whole process path (the protocol, a cancel, the death of a
    host, the seeds) on every Python of CI. It writes ``.png`` and ``.gif``
    files only. Its table's keys make it slow, fail or die on cue:
    ``load_ms`` and ``step_ms`` (a negative time blocks), ``decode_ms`` (the
    time after the last step, which a cancel does not end, as a pipeline's
    decode), ``release_ms``, ``fail`` with ``fail_at``, ``crash_at_step``,
    ``ignore_cancel``, ``stdout_noise``; ``gate`` (a folder) with ``gated``
    (some of ``load``, ``generate``, ``release``, by commas) stops it at
    those points until a test opens them (``_gate``). ``weights_mb`` and
    ``call_mb`` are
    what it takes of the host's memory, as the diffusers engine measures a
    model on CUDA: a load with ``weights_mb`` is checked against the host's
    ``memory_mb`` and makes room as a diffusers load does; with no
    ``memory_mb`` its device has no figures, as a CPU has none.

    It ignores ``loras``, as it ignores ``sampler`` and ``guidance``: it has
    no weights to put an adapter into, and wfpy has resolved the LoRAs'
    names before the request (``_generation_runtime.resolve_loras``), so a
    name of no table fails a firing on it as on a real model.
    """

    name = "fake"

    def load(self, request: dict[str, Any], job: Job) -> Any:
        settings = dict(request.get("settings") or {})
        if settings.get("fail") and settings.get("fail_at") == "load":
            raise HostError(str(settings["fail"]), _told_to_fail(settings))
        if settings.get("weights_mb"):
            job.host.make_room(job, int(settings["weights_mb"]))
        _gate(settings, "load", None)
        _block(int(settings.get("load_ms", 0)), None, ignore_cancel=True)
        return FakeModel(str(request.get("model", "")), settings)

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        settings = dict(request.get("settings") or {})
        if not settings.get("weights_mb"):
            return {"weightsMb": None, "why": "its table gives no weights_mb"}
        return {"weightsMb": int(settings["weights_mb"])}

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        # Nothing to download: its model is written from the seed.
        return {"cached": True, "path": None, "files": 0, "bytes": 0, "downloaded": False}

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        settings: dict[str, Any] = model.settings
        if settings.get("fail") and settings.get("fail_at", "generate") == "generate":
            raise HostError(str(settings["fail"]), _told_to_fail(settings))
        options: dict[str, Any] = request.get("options") or {}
        # What it cannot write is refused before the steps, not after them.
        for output in request.get("outputs") or []:
            _check_fake_output(output, options)
        if settings.get("stdout_noise"):
            # A library that prints: descriptor 1 is stderr by now.
            print("fake engine: a line a library printed to stdout", flush=True)
        # The inputs are read first, as a pipeline reads them before its steps.
        references = {}
        for role, path in (request.get("inputs") or {}).items():
            references[role] = _read_image_head(str(role), str(path))
        steps = int(options.get("steps") or 4)
        ignore_cancel = bool(settings.get("ignore_cancel"))
        crash_at = settings.get("crash_at_step")
        _gate(settings, "generate", cancel)
        for step in range(1, steps + 1):
            _block(int(settings.get("step_ms", 0)), cancel, ignore_cancel=ignore_cancel)
            on_step(step, steps)
            if crash_at == step:
                sys.stderr.write(f"fake engine: crashing at step {step}, as told\n")
                sys.stderr.flush()
                os._exit(70)
        # The decode after the last step: a cancel does not end it.
        _block(int(settings.get("decode_ms", 0)), None, ignore_cancel=True)
        if settings.get("call_mb") is not None:
            model.call_mb = max(model.call_mb or 0, int(settings["call_mb"]))
        written = []
        for output in request.get("outputs") or []:
            written.append(_write_fake(model.model, request, output, steps, references))
        return {"outputs": written, "steps": steps}

    def release(self, model: Any) -> None:
        _gate(model.settings, "release", None)
        _block(int(model.settings.get("release_ms", 0)), None, ignore_cancel=True)


def _gate(settings: dict[str, Any], point: str, cancel: Request | None) -> None:
    """At ``point`` of a fake model whose ``gated`` names it: say so by the
    file ``<gate>/<point>.reached`` and wait, up to the cap, for the file
    ``<gate>/<point>.open``, which a test writes when it has seen what it
    waits for. A cancel ends the wait of a generation."""
    folder = str(settings.get("gate") or "")
    if not folder or point not in str(settings.get("gated") or "").split(","):
        return
    with open(os.path.join(folder, f"{point}.reached"), "a", encoding="utf-8") as fp:
        fp.write(f"{os.getpid()}\n")
    deadline = time.monotonic() + _BLOCK_CAP_S
    while not os.path.exists(os.path.join(folder, f"{point}.open")):
        if time.monotonic() > deadline:
            return
        if cancel is not None and cancel.cancelled.wait(_POLL_S):
            raise Cancelled()
        if cancel is None:
            time.sleep(_POLL_S)


def _told_to_fail(settings: dict[str, Any]) -> str:
    return f"the fake engine was told to fail with {settings['fail']}"


def _check_fake_output(output: dict[str, Any], options: dict[str, Any]) -> None:
    port = output.get("port")
    ext = os.path.splitext(str(output.get("path") or ""))[1].lower()
    if ext not in (".png", ".gif"):
        raise HostError(
            "bad-options",
            f"the fake engine writes .png and .gif files, and output port {port!r} asks for "
            f"{ext or 'no extension'}",
        )
    width, height = _size(options, (64, 64) if ext == ".png" else (32, 32))
    frames = int(options.get("frames") or 8) if ext == ".gif" else 1
    if width * height * frames > _FAKE_MAX_PIXELS:
        each = f" by {frames} frames" if ext == ".gif" else ""
        raise HostError(
            "bad-options",
            f"the fake engine writes at most {_FAKE_MAX_PIXELS:,} pixels to a file (2048 by "
            f"2048); output port {port!r} asks for {width}x{height}{each}",
        )


def _block(ms: int, cancel: Request | None, *, ignore_cancel: bool) -> None:
    """Spend ``ms`` milliseconds, or block (a negative ``ms``) up to the cap.
    A cancel ends the wait at once, unless the step ignores it as a GPU step
    does: then the host ends the call at the step's end (``on_step``)."""
    if ms == 0:
        return
    seconds = _BLOCK_CAP_S if ms < 0 else ms / 1000.0
    if cancel is None or ignore_cancel:
        deadline = time.monotonic() + seconds
        while time.monotonic() < deadline:
            time.sleep(min(_POLL_S, max(0.0, deadline - time.monotonic())))
        return
    if cancel.cancelled.wait(seconds):
        raise Cancelled()


def _read_image_head(role: str, path: str) -> dict[str, Any]:
    """What the fake engine reads of an input image: that it is one, and the
    file it opened, which a test compares with the token's."""
    try:
        with open(path, "rb") as fp:
            head = fp.read(16)
    except OSError as exc:
        raise HostError("bad-input", f"cannot read the {role} image {path}: {exc}") from exc
    kind = _image_kind(head)
    if kind is None:
        raise HostError("bad-input", f"the {role} image {path} is not a PNG, JPEG, WebP or GIF")
    return {
        "name": os.path.basename(path),
        "path": path,
        "kind": kind,
        "sizeBytes": os.path.getsize(path),
    }


def _image_kind(head: bytes) -> str | None:
    if head.startswith(b"\x89PNG\r\n\x1a\n"):
        return "png"
    if head.startswith(b"\xff\xd8\xff"):
        return "jpeg"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "webp"
    if head.startswith(b"GIF8"):
        return "gif"
    return None


def _size(options: dict[str, Any], default: tuple[int, int]) -> tuple[int, int]:
    text = options.get("size")
    if not text:
        return default
    width, _, height = str(text).partition("x")
    return int(width), int(height)


def _colour(seed: int, index: int) -> bytes:
    return hashlib.sha256(f"{seed}:{index}".encode()).digest()[:3]


def _write_fake(
    model: str,
    request: dict[str, Any],
    output: dict[str, Any],
    steps: int,
    references: dict[str, Any],
) -> dict[str, Any]:
    path = str(output["path"])
    ext = os.path.splitext(path)[1].lower()
    seed = int(output["seed"])
    options: dict[str, Any] = request.get("options") or {}
    facts = {
        "model": model,
        "prompt": request.get("prompt", ""),
        "negativePrompt": request.get("negativePrompt"),
        "seed": seed,
        "steps": steps,
        "port": output.get("port"),
        "inputs": references,
        **(request.get("parameters") or {}),
    }
    text = json.dumps(facts, sort_keys=True)
    if ext == ".png":
        width, height = _size(options, (64, 64))
        data = _png(width, height, _colour(seed, 0), text)
        frames = 1
    elif ext == ".gif":
        width, height = _size(options, (32, 32))
        frames = int(options.get("frames") or 8)
        fps = int(options.get("fps") or 8)
        colours = [_colour(seed, index) for index in range(frames)]
        data = _gif(width, height, colours, max(1, round(100 / fps)), text)
    else:  # pragma: no cover - refused before the steps (_check_fake_output)
        raise HostError("bad-options", f"the fake engine writes .png and .gif files, not {ext}")
    with open(path, "wb") as fp:
        fp.write(data)
    return {
        "port": output.get("port"),
        "path": path,
        "width": width,
        "height": height,
        "frames": frames,
    }


def _png(width: int, height: int, rgb: bytes, text: str) -> bytes:
    """A valid PNG of one colour with a ``parameters`` text chunk."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(kind + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", crc)

    row = b"\x00" + rgb * width
    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"tEXt", b"parameters\x00" + text.encode("latin-1", "replace"))
        + chunk(b"IDAT", zlib.compress(row * height))
        + chunk(b"IEND", b"")
    )


def _gif(width: int, height: int, colours: list[bytes], delay_cs: int, text: str) -> bytes:
    """An animated GIF, one colour per frame, looping, with a comment."""
    palette = colours[:256]
    table = b"".join(palette) + b"\x00\x00\x00" * (256 - len(palette))
    out = bytearray(b"GIF89a")
    # A global table of 256 colours: flag 1, resolution 7, size 2 ** (7 + 1).
    out += struct.pack("<HHBBB", width, height, 0xF7, 0, 0) + table
    out += b"\x21\xff\x0bNETSCAPE2.0\x03\x01\x00\x00\x00"
    out += b"\x21\xfe" + _sub_blocks(text.encode("ascii", "replace"))
    for index in range(len(colours)):
        out += b"\x21\xf9\x04\x00" + struct.pack("<H", delay_cs) + b"\x00\x00"
        out += b"\x2c" + struct.pack("<HHHHB", 0, 0, width, height, 0)
        pixels = bytes([index % 256]) * (width * height)
        out += b"\x08" + _sub_blocks(_lzw_literals(pixels))
    out += b"\x3b"
    return bytes(out)


def _sub_blocks(data: bytes) -> bytes:
    blocks = bytearray()
    for start in range(0, len(data), 255):
        part = data[start : start + 255]
        blocks += bytes([len(part)]) + part
    return bytes(blocks) + b"\x00"


def _lzw_literals(pixels: bytes) -> bytes:
    """GIF's LZW with literal codes only: nine-bit codes, and a clear code
    every 250 of them, before the decoder's table reaches 512 entries and its
    codes ten bits. Larger than real LZW, and right by construction."""
    clear, end = 256, 257
    out = bytearray()
    bits = 0
    count = 0

    def emit(code: int) -> None:
        nonlocal bits, count
        bits |= code << count
        count += 9
        while count >= 8:
            out.append(bits & 0xFF)
            bits >>= 8
            count -= 8

    emit(clear)
    for index, pixel in enumerate(pixels):
        if index and index % 250 == 0:
            emit(clear)
        emit(pixel)
    emit(end)
    if count:
        out.append(bits & 0xFF)
    return bytes(out)


# ── The diffusers engine ─────────────────────────────────────────────────

#: What the diffusers engine imports, as modules and as the distributions a
#: message names: a host that lacks one says which.
_DIFFUSERS_NEEDS = (
    ("torch", "torch"),
    ("diffusers", "diffusers"),
    ("transformers", "transformers"),
    ("accelerate", "accelerate"),
    ("safetensors", "safetensors"),
    ("PIL", "Pillow"),
)
#: An image generation's form, by the roles of its image inputs; the forms
#: other than text to image are made from the loaded pipeline by these auto
#: pipelines of diffusers, with ``from_pipe``, which shares its weights.
_FORMS = {
    frozenset(): "text-to-image",
    frozenset({"reference"}): "image-to-image",
    frozenset({"reference", "mask"}): "inpainting",
}
_FROM_PIPE = {
    "image-to-image": "AutoPipelineForImage2Image",
    "inpainting": "AutoPipelineForInpainting",
}
#: The options the engine maps onto an image pipeline's call (``extra``: its
#: arguments as written), and the sampler.
_IMAGE_OPTIONS = ("size", "steps", "guidance", "strength", "sampler", "extra")
#: The options the engine maps onto a video pipeline's call, the frame rate
#: of the file, and the VAE's tiling of the call (on unless the agent turns
#: it off). A video model takes no sampler of wfpy's table (``_NO_SAMPLER``).
_VIDEO_OPTIONS = ("size", "steps", "guidance", "frames", "fps", "strength", "vae_tiling", "extra")
#: Why a video agent takes no ``sampler``: refused by the decorator as by the
#: host, in these words.
_NO_SAMPLER = (
    "a video model takes no sampler of wfpy's table in this version: Wan's, LTX's and Sana's "
    "schedulers are of flow matching, and CogVideoX's shifts its noise schedule "
    "(snr_shift_scale), which every scheduler of the table drops"
)
#: Why a video agent takes no ``loras``: refused by the decorator as by the
#: host, in these words.
_NO_VIDEO_LORA = (
    "the engine loads LoRAs into image models only in this version: its check that a LoRA is "
    "taken whole (the layers its file has weights for, counted against the layers that took "
    "it) is held to image pipelines, and to no video model's transformer"
)
#: The frame rate a family's video is made to be played at, where the
#: agent gives no ``fps`` and the call takes no ``frame_rate``: the rate
#: diffusers 0.43.0's own example of the pipeline writes its video at (the
#: file and line of each, under ``src/diffusers/pipelines/``). A call that
#: takes ``frame_rate`` (LTX) is given the file's rate, its own default 25
#: when the agent gives none.
FAMILY_FPS = {
    "CogVideoXPipeline": 8,  # cogvideo/pipeline_cogvideox.py:63
    "CogVideoXImageToVideoPipeline": 8,  # cogvideo/pipeline_cogvideox_image2video.py:62
    "WanPipeline": 16,  # wan/pipeline_wan.py:73
    "WanImageToVideoPipeline": 16,  # wan/pipeline_wan_i2v.py:91
    "SanaVideoPipeline": 16,  # sana_video/pipeline_sana_video.py:121
    "Kandinsky5T2VPipeline": 24,  # kandinsky5/pipeline_kandinsky.py:93
    "MotifVideoPipeline": 24,  # motif_video/pipeline_motif_video.py:69
}
#: The frame rate of a video file of any other pipeline, when the agent
#: gives no ``fps``: wfpy's own, said as such on the run's line.
DEFAULT_FPS = 8
#: A GIF holds each frame's time in hundredths of a second, which Pillow
#: truncates (``int(duration / 10)``), and ``export_to_gif`` gives it
#: ``1000 // fps`` ms: no rate above 100 can be held.
GIF_MAX_FPS = 100
#: What writing an .mp4 needs (``diffusers.utils.export_to_video``), as the
#: modules and the distributions a message names.
_MP4_NEEDS = (("imageio", "imageio"), ("imageio_ffmpeg", "imageio-ffmpeg"))
#: What transformers needs to read a tokenizer that ships only a
#: SentencePiece file (``spiece.model``, ``tokenizer.model``) and no
#: ``tokenizer.json``: T5's, CogVideoX's.
_SENTENCEPIECE_NEEDS = (("sentencepiece", "sentencepiece"), ("google.protobuf", "protobuf"))
#: The arguments of a call the engine sets itself, or would, which
#: ``options["extra"]`` may not give (``_generation_runtime.OWNED_ARGUMENTS``
#: refuses them when the class is made).
_OWNED_ARGUMENTS = (
    "prompt",
    "negative_prompt",
    "width",
    "height",
    "num_inference_steps",
    "guidance_scale",
    "strength",
    "image",
    "mask_image",
    "num_images_per_prompt",
    "generator",
    "output_type",
    "return_dict",
    "callback_on_step_end",
    "callback_on_step_end_tensor_inputs",
    "callback",
    "callback_steps",
    "num_frames",
    "frames",
    "frame_rate",
    "num_videos_per_prompt",
)
#: Arguments of a video call the engine sets itself and an image call may
#: take: Sana Video's ``use_resolution_binning`` is false, so that the size
#: made is the size asked (with it, the call makes the nearest size of its
#: own table and resizes the frames back).
_VIDEO_OWNED_ARGUMENTS = ("use_resolution_binning",)
#: The samplers of ``options["sampler"]`` (``_generation_runtime.SAMPLERS``
#: holds the same names): a scheduler class of diffusers, made for one call
#: from the configuration of the pipeline's own scheduler with these values
#: set over it. A value an entry does not set is the model's own.
SAMPLERS: dict[str, tuple[str, dict[str, Any]]] = {
    "euler": ("EulerDiscreteScheduler", {"use_karras_sigmas": False}),
    "euler-a": ("EulerAncestralDiscreteScheduler", {}),
    "heun": ("HeunDiscreteScheduler", {"use_karras_sigmas": False}),
    "dpm++-2m": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": False},
    ),
    "dpm++-2m-karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "dpmsolver++", "solver_order": 2, "use_karras_sigmas": True},
    ),
    "dpm++-2m-sde": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_karras_sigmas": False},
    ),
    "dpm++-2m-sde-karras": (
        "DPMSolverMultistepScheduler",
        {"algorithm_type": "sde-dpmsolver++", "solver_order": 2, "use_karras_sigmas": True},
    ),
    "unipc": ("UniPCMultistepScheduler", {"use_karras_sigmas": False}),
    "ddim": ("DDIMScheduler", {}),
    "lcm": ("LCMScheduler", {}),
}
#: The files a component's weights may be in. Only safetensors are read; a
#: component with weights in another of these only is refused.
_WEIGHT_EXTS = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".msgpack", ".h5", ".onnx", ".gguf")
#: The bytes of one element of each floating type a safetensors header
#: names, and of each dtype a table may ask for.
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
_OFFLOADS = ("none", "model", "sequential", "group")
_HEADER_LIMIT = 100 * _MIB


class DiffusersModel:
    """A loaded pipeline, and those made from it with ``from_pipe``, which
    share its weights and so its lock (``Loaded.call_lock``). A video model
    is one pipeline, the class its ``model_index.json`` names (``video``)."""

    def __init__(
        self,
        host: Host,
        label: str,
        device: str,
        dtype: str,
        offload: str,
        pipe: Any,
        weights_mb: int,
        notes: list[str],
        kind: str = "image",
    ) -> None:
        self.host = host
        self.label = label
        self.device = device
        self.dtype = dtype
        self.offload = offload
        self.kind = kind
        #: The form of the pipeline loaded: the others are made from it.
        self.base = "video" if kind == "video" else "text-to-image"
        self.pipelines: dict[str, Any] = {self.base: pipe}
        self.weights_mb = weights_mb
        #: The weights the model keeps on the device between its calls: none
        #: with an offload, which keeps them in the CPU's memory.
        self.device_weights_mb = weights_mb if offload == "none" else 0
        #: The most memory one of its generations allocated on the device over
        #: what was allocated before it (CUDA only); None before the first.
        self.call_mb: int | None = None
        self.notes = notes
        #: The LoRAs loaded into it, by adapter name (``_adapter_name``): the
        #: table's name, the file and its memory. They stay, turned off,
        #: between the calls that run with them; they go with the model.
        self.adapters: dict[str, dict[str, Any]] = {}

    def pipeline(self, diffusers: Any, form: str) -> Any:
        """The pipeline of ``form``, made from the loaded one at its first
        use; under the model's lock."""
        if form not in self.pipelines:
            auto = getattr(diffusers, _FROM_PIPE[form])
            try:
                made = auto.from_pipe(self.pipelines[self.base])
            except ValueError as exc:
                raise HostError(
                    "unsupported-pipeline",
                    f"{self.label}: diffusers makes no {form} pipeline from "
                    f"{type(self.pipelines[self.base]).__name__}: {exc}",
                ) from None
            _check_cancellable(made, self.label)
            made.set_progress_bar_config(disable=True)
            self.pipelines[form] = made
        return self.pipelines[form]

    def describe(self, packages: dict[str, str]) -> dict[str, Any]:
        return {
            "pipeline": type(self.pipelines[self.base]).__name__,
            "weightsMb": self.weights_mb,
            "device": self.device,
            "dtype": self.dtype,
            "offload": self.offload,
            "packages": packages,
            "notes": self.notes,
        }


class DiffusersEngine(Engine):
    """Hugging Face diffusers image pipelines: text to image through
    ``AutoPipelineForText2Image``, and image to image and inpainting made
    from the loaded pipeline with ``from_pipe``.

    Its packages are imported at its first use, so that a host on an
    interpreter without them answers ``engine-missing`` with what it lacks. A
    load reads safetensors only, never runs code that comes with a model, and
    never downloads unless the request allows it; a download runs in a
    process of its own (``_download_main``), which a cancel ends."""

    name = "diffusers"

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._torch: Any = None
        self._diffusers: Any = None
        self.packages: dict[str, str] = {}

    # The packages and the device ------------------------------------------

    def _modules(self, host: Host) -> tuple[Any, Any]:
        with self._guard:
            if self._torch is None:
                missing = [
                    dist
                    for module, dist in _DIFFUSERS_NEEDS
                    if importlib.util.find_spec(module) is None
                ]
                if missing:
                    raise HostError("engine-missing", _missing_message(host, missing))
                try:
                    torch = importlib.import_module("torch")
                    diffusers = importlib.import_module("diffusers")
                except Exception as exc:  # noqa: BLE001 - a broken install says why
                    traceback.print_exc()
                    raise HostError(
                        "engine-missing",
                        f"host '{host.name}' ({sys.executable}): the packages of the diffusers "
                        f"engine are installed and do not import: {type(exc).__name__}: {exc}",
                    ) from None
                if host.threads:
                    torch.set_num_threads(int(host.threads))
                self.packages = {
                    "torch": str(getattr(torch, "__version__", "")),
                    "diffusers": str(getattr(diffusers, "__version__", "")),
                }
                self._torch, self._diffusers = torch, diffusers
            return self._torch, self._diffusers

    def _device(self, host: Host) -> str:
        """The device the host's table names, checked: one this PyTorch can
        run on, with kernels for it."""
        torch = self._torch
        wanted = (host.device or "auto").strip().lower()
        if wanted == "auto":
            if torch.cuda.is_available():
                wanted = "cuda"
            else:
                return "mps" if _mps(torch) else "cpu"
        if wanted == "cpu":
            return "cpu"
        if wanted == "mps":
            if not _mps(torch):
                raise HostError(
                    "device-unsupported",
                    f"host '{host.name}' asks for mps, and this PyTorch build "
                    f"({torch.__version__}) has no MPS device",
                )
            return "mps"
        if wanted != "cuda" and not re.fullmatch(r"cuda:\d+", wanted):
            raise HostError(
                "device-unsupported",
                f"host '{host.name}': device {host.device!r} is none of cuda, cuda:N, mps, cpu "
                "and auto",
            )
        if not torch.cuda.is_available():
            raise HostError(
                "device-unsupported",
                f"host '{host.name}' asks for {wanted}, and this PyTorch build "
                f"({torch.__version__}) sees no CUDA device (torch.cuda.is_available() is False)",
            )
        index = torch.cuda.current_device() if wanted == "cuda" else int(wanted[5:])
        count = torch.cuda.device_count()
        if index >= count:
            raise HostError(
                "device-unsupported",
                f"host '{host.name}' asks for cuda:{index}, and this PyTorch sees {count} CUDA "
                "device(s) (CUDA_VISIBLE_DEVICES renumbers them)",
            )
        device = f"cuda:{index}"
        major, minor = (int(part) for part in torch.cuda.get_device_capability(index))
        arches = [str(arch) for arch in torch.cuda.get_arch_list()]
        if not _has_kernels(arches, major, minor):
            raise HostError(
                "device-unsupported",
                f"host '{host.name}' ({device}): this PyTorch build (torch {torch.__version__}) "
                f"has kernels for {', '.join(arches) or 'no GPU'}, and none for the device, a "
                f"{torch.cuda.get_device_name(index)} of compute capability {major}.{minor} "
                f"(sm_{major}{minor}). Name an interpreter with a PyTorch build for this GPU in "
                f"[hosts.{host.name}] python =; for a Volta, Pascal or Maxwell GPU that is "
                "torch 2.14.1 from the CUDA 12.6 index",
            )
        return device

    # The cache and the download -------------------------------------------

    def _cached(self, request: dict[str, Any]) -> tuple[str | None, str]:
        """The model's folder in the Hugging Face cache, whole, or None and
        why not. Nothing is downloaded: ``local_files_only``."""
        kwargs = _hub_kwargs(request, token=False)
        try:
            folder = str(
                self._diffusers.DiffusionPipeline.download(
                    str(request.get("model")), local_files_only=True, **kwargs
                )
            )
        except Exception as exc:  # noqa: BLE001 - not cached, or not safe: said either way
            code, message = _download_failure(exc)
            if code == "unsafe-model":
                raise HostError(code, f"{_model_label(request)}: {message}") from None
            return None, _first_line(exc)
        try:
            missing = _missing_weights(folder, _model_index(folder, _model_label(request)))
        except HostError as exc:
            return None, exc.message
        if missing:
            return None, f"the copy in the cache lacks the weights of {', '.join(missing)}"
        return folder, ""

    def _folder(self, request: dict[str, Any], job: Job) -> str:
        """The folder to load: a folder ``model`` names, or the model's in
        the cache, downloaded first if it is not there and the request
        allows it."""
        model = str(request.get("model") or "")
        label = _model_label(request)
        if os.path.isabs(model):
            if not os.path.isdir(model):
                raise HostError("failed", f"the folder {model} does not exist on this host")
            return model
        folder, why = self._cached(request)
        if folder is None:
            if not request.get("download"):
                raise HostError(
                    "not-cached",
                    f"{label} is not in the Hugging Face cache of host '{job.host.name}' "
                    f"({_hub_cache()}): {why}",
                )
            self._download(request, job)
            folder, why = self._cached(request)
            if folder is None:
                raise HostError(
                    "download-failed",
                    f"{label} was downloaded, and the cache of host '{job.host.name}' still "
                    f"lacks it: {why}",
                )
        return folder

    def _download(self, request: dict[str, Any], job: Job) -> None:
        """Download the model into the cache, in a process of its own that a
        cancel ends at once. The Hugging Face hub writes each file under a
        temporary name and renames it once whole, so a download ended at any
        point leaves whole files and pieces, never a file that reads as whole:
        the cache check (``_cached``) then finds the model incomplete."""
        host = job.host
        lora = request.get("kind") == "lora"
        label = _lora_label(request) if lora else _model_label(request)
        offline = os.environ.get("HF_HUB_OFFLINE", "")
        if offline.strip().lower() in ("1", "on", "yes", "true"):
            what = "LoRA" if lora else "model"
            raise HostError(
                "download-failed",
                f"HF_HUB_OFFLINE={offline} in the environment of host '{host.name}' forbids the "
                f"download of the {what} {label}: remove it from the host's environment, or "
                f"copy the {what}'s folder of the Hugging Face cache from a machine that has it",
                lora=_lora_name(request) if lora else None,
            )
        token_env = request.get("tokenEnv")
        if token_env and not os.environ.get(str(token_env)):
            raise HostError(
                "download-failed",
                f"token_env names {token_env}, which is not set in the environment of host "
                f"'{host.name}': set it, or remove token_env if {label} needs no token",
            )
        cache = _hub_cache()
        blobs = os.path.join(_repo_folder(cache, str(request.get("model"))), "blobs")
        before = _blob_bytes(blobs)
        # A LoRA's events name it: the run says which download it is.
        of = {"lora": _lora_name(request)} if request.get("kind") == "lora" else {}
        job.send(
            "downloading",
            model=request.get("model"),
            revision=request.get("revision"),
            cache=cache,
            bytes=0,
            seconds=0,
            **of,
        )
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        started = time.monotonic()
        # The hub's progress bars would fill the host's stderr with carriage
        # returns: the events say how far the download is instead.
        env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
        proc = subprocess.Popen(
            [sys.executable, "-I", os.path.abspath(__file__), DOWNLOAD_ARG, str(os.getpid())],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        )
        download = _Download(proc, cache)
        out = b""
        try:
            assert proc.stdin is not None and proc.stdout is not None
            fields = ("model", "revision", "variant", "tokenEnv", "kind", "weightName")
            try:
                proc.stdin.write(json.dumps({k: request.get(k) for k in fields}).encode("utf-8"))
                proc.stdin.close()
            except OSError:
                pass  # it ended at once: its status says how
            next_report = started + DOWNLOAD_REPORT_S
            while proc.poll() is None:
                if job.cancel.cancelled.wait(_POLL_S):
                    raise Cancelled()
                if time.monotonic() >= next_report:
                    job.send(
                        "downloading",
                        bytes=max(0, _blob_bytes(blobs) - before),
                        seconds=round(time.monotonic() - started, 1),
                        **of,
                    )
                    next_report += DOWNLOAD_REPORT_S
            out = proc.stdout.read()
        finally:
            download.end(DOWNLOAD_END_S)
            for stream in (proc.stdin, proc.stdout):
                if stream is not None:
                    stream.close()
        answer = _last_json(out)
        if not answer.get("ok"):
            raise HostError(
                str(answer.get("code") or "download-failed"),
                f"{label}: "
                + str(
                    answer.get("message")
                    or f"the download process ended with status {proc.returncode} and no answer"
                ),
                lora=of.get("lora"),
            )
        job.send(
            "downloaded",
            bytes=max(0, _blob_bytes(blobs) - before),
            seconds=round(time.monotonic() - started, 1),
            path=answer.get("path"),
            **of,
        )

    # LoRAs: their files ----------------------------------------------------

    def _lora_file(self, lora: dict[str, Any]) -> tuple[str | None, str]:
        """The safetensors file of a LoRA, or None and why it is not there: a
        file or a folder ``model`` names, or the file in the Hugging Face
        cache, the one ``weightName`` names or else the only one at the
        top of the repository. Nothing is downloaded (``local_files_only``)."""
        model = str(lora.get("model") or "")
        weight = lora.get("weightName") or None
        label = _lora_label(lora)
        if os.path.isabs(model):
            if os.path.isfile(model):
                if not model.endswith(".safetensors"):
                    raise HostError(
                        "unsafe-model",
                        f"{label}: {model} is not a .safetensors file, and wfpy reads no other "
                        "kind of weights",
                        lora=_lora_name(lora),
                    )
                return model, ""
            if not os.path.isdir(model):
                raise HostError(
                    "failed",
                    f"{label}: the folder or file {model} does not exist on this host",
                    lora=_lora_name(lora),
                )
            return _lora_in(model, weight, lora), ""
        hub = importlib.import_module("huggingface_hub")
        revision = lora.get("revision") or None
        try:
            if weight:
                path = hub.hf_hub_download(
                    model, str(weight), revision=revision, local_files_only=True, token=False
                )
                return str(path), ""
            # The patterns of the download: the hub's look into its cache
            # checks the files of the repository's listing they leave.
            folder = hub.snapshot_download(
                model, revision=revision, local_files_only=True, token=False, **_LORA_PATTERNS
            )
        except Exception as exc:  # noqa: BLE001 - not in the cache: said by the caller
            return None, _not_cached_why(exc, model, revision)
        if not _top_safetensors(str(folder)):
            return None, "the copy in the cache holds no .safetensors file at its top"
        return _lora_in(str(folder), None, lora), ""

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        self._modules(host)
        return any(self._lora_file(lora)[0] is None for lora in request.get("loras") or [])

    def fetch_loras(self, request: dict[str, Any], job: Job) -> None:
        self._modules(job.host)
        for lora in request.get("loras") or []:
            path, why = self._lora_file(lora)
            if path is not None:
                continue
            name, label = _lora_name(lora), _lora_label(lora)
            if not lora.get("download"):
                raise HostError(
                    "not-cached",
                    f"LoRA '{name}' ({label}) is not in the Hugging Face cache of host "
                    f"'{job.host.name}' ({_hub_cache()}){_because(why)}",
                    lora=name,
                )
            self._download({**lora, "kind": "lora"}, job)
            path, why = self._lora_file(lora)
            if path is None:
                raise HostError(
                    "download-failed",
                    f"LoRA '{name}' ({label}) was downloaded, and the cache of host "
                    f"'{job.host.name}' still lacks it{_because(why)}",
                    lora=name,
                )

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        self._modules(job.host)
        if request.get("kind") == "lora":
            return self._pull_lora(request, job)
        if os.path.isabs(str(request.get("model") or "")):
            raise HostError("bad-request", "a folder is loaded where it is, and is not pulled")
        label = _model_label(request)
        folder, why = self._cached(request)
        downloaded = False
        if folder is None and request.get("download"):
            self._download(request, job)
            folder, why = self._cached(request)
            if folder is None:
                raise HostError(
                    "download-failed",
                    f"{label} was downloaded, and the cache of host '{job.host.name}' still "
                    f"lacks it: {why}",
                )
            downloaded = True
        if folder is None:
            return {"cached": False, "reason": why, "cache": _hub_cache()}
        index = _model_index(folder, label)
        _check_folder(folder, index, label, self._diffusers)
        # A tokenizer this host cannot read is said by the check too.
        _check_tokenizers(job.host, folder, index, label)
        files, size = _folder_size(folder)
        return {
            "cached": True,
            "path": folder,
            "files": files,
            "bytes": size,
            "downloaded": downloaded,
            "cache": _hub_cache(),
        }

    def _pull_lora(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        if os.path.isabs(str(request.get("model") or "")):
            raise HostError("bad-request", "a LoRA's folder or file is read where it is")
        path, why = self._lora_file(request)
        downloaded = False
        if path is None and request.get("download"):
            self._download({**request, "kind": "lora"}, job)
            path, why = self._lora_file(request)
            if path is None:
                raise HostError(
                    "download-failed",
                    f"LoRA {_lora_label(request)} was downloaded, and the cache of host "
                    f"'{job.host.name}' still lacks it{_because(why)}",
                    lora=_lora_name(request),
                )
            downloaded = True
        if path is None:
            return {"cached": False, "reason": why, "cache": _hub_cache()}
        return {
            "cached": True,
            "path": path,
            "files": 1,
            "bytes": os.path.getsize(path),
            "downloaded": downloaded,
            "cache": _hub_cache(),
        }

    # Loading ----------------------------------------------------------------

    def load(self, request: dict[str, Any], job: Job) -> Any:
        host = job.host
        torch, diffusers = self._modules(host)
        label = _model_label(request)
        name = str(request.get("name") or request.get("model") or "")
        kind = str(request.get("kind") or "image")
        if kind not in ("image", "video"):
            raise HostError("bad-request", f"kind {kind!r} is neither image nor video")
        device = self._device(host)
        offload = str(request.get("offload") or "none")
        if offload not in _OFFLOADS:
            raise HostError("bad-request", f"offload {offload!r} is none of {', '.join(_OFFLOADS)}")
        if offload != "none" and not device.startswith("cuda"):
            raise HostError(
                "bad-options",
                f"{label}: offload = {offload!r} keeps the weights in the CPU's memory between "
                f"uses of a GPU, and host '{host.name}' runs on {device}: set offload = "
                f'"none" in [models.{name}], or name a CUDA host for it',
            )
        dtype_name = _dtype_name(str(request.get("dtype") or "auto"), device)
        folder = self._folder(request, job)
        index = _model_index(folder, label)
        components = _check_folder(folder, index, label, diffusers)
        # The class the model names: a video agent loads it, and an image
        # agent is told when it names a video pipeline (no weight read yet).
        named = getattr(diffusers, str(index.get("_class_name")))
        if kind == "video":
            _check_cancellable(named, label)
            _check_video_pipeline(named, label)
        elif _makes_frames(named):
            raise HostError(
                "unsupported-pipeline",
                f"{label}: it is a video model ({named.__name__}), and the agent's output ports "
                "are images: give the agent video output ports (.mp4, .gif)",
            )
        _check_tokenizers(host, folder, index, label)
        variant = str(request.get("variant") or "") or None
        weights_mb = _weights_mb(folder, components, variant, _DTYPE_BYTES[dtype_name])
        if offload == "none":
            # A model with an offload keeps its weights off the device. The
            # room is made, or the load refused, before any weight is read.
            host.make_room(job, weights_mb, torch=torch, device=device)
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        kwargs: dict[str, Any] = {
            "torch_dtype": getattr(torch, dtype_name),
            "use_safetensors": True,
            "local_files_only": True,
            "trust_remote_code": False,
        }
        if variant:
            kwargs["variant"] = variant
        oom = _oom_types(torch)
        notes: list[str] = []
        pipe: Any = None
        failed: HostError | None = None
        try:
            if kind == "video":
                pipe = named.from_pretrained(folder, **kwargs)
            else:
                pipe = diffusers.AutoPipelineForText2Image.from_pretrained(folder, **kwargs)
            _check_cancellable(pipe, label)
            pipe.set_progress_bar_config(disable=True)
            if offload == "none":
                pipe.to(device)
            elif offload == "model":
                pipe.enable_model_cpu_offload(device=device)
            elif offload == "sequential":
                pipe.enable_sequential_cpu_offload(device=device)
            else:
                pipe.enable_group_offload(
                    onload_device=torch.device(device), offload_type="leaf_level"
                )
            if request.get("vaeTiling"):
                vae: Any = getattr(pipe, "vae", None)
                if _tiles(vae):
                    vae.enable_tiling()
                else:
                    notes.append(
                        f"vae_tiling: {type(pipe).__name__} has no VAE that tiles; it is not tiled"
                    )
        except HostError:
            raise
        except oom as exc:
            failed = HostError("out-of-memory", _oom_message(host, device, "loading", name, exc))
        except ValueError as exc:
            if kind == "image":
                # AutoPipelineForText2Image knows no text-to-image class for it.
                failed = HostError(
                    "unsupported-pipeline",
                    f"{label}: diffusers has no text-to-image pipeline for it: {exc}",
                )
            else:
                traceback.print_exc()
                failed = HostError("failed", f"{label}: the load raised ValueError: {exc}")
        except Exception as exc:  # noqa: BLE001 - said, once the memory is given back
            traceback.print_exc()
            failed = HostError("failed", f"{label}: the load raised {type(exc).__name__}: {exc}")
        if failed is not None:
            # Here, once the handler has ended: the error's traceback held
            # the load's frames, and the tensors in them.
            pipe = None
            _free_memory(torch, device)
            raise failed
        return DiffusersModel(
            host, label, device, dtype_name, offload, pipe, weights_mb, notes, kind
        )

    def describe(self, model: Any) -> dict[str, Any]:
        result: dict[str, Any] = model.describe(self.packages)
        return result

    # Generating -------------------------------------------------------------

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        if model.kind == "video":
            return self._generate_video(model, request, cancel, on_step)
        torch = self._torch
        inputs = {str(role): str(path) for role, path in (request.get("inputs") or {}).items()}
        form = _FORMS.get(frozenset(inputs))
        if form is None:
            raise HostError(
                "bad-options",
                "the diffusers engine takes a reference image, or a reference and a mask, as its "
                f"image inputs, not {', '.join(sorted(inputs))}",
            )
        options = dict(request.get("options") or {})
        unknown = sorted(set(options) - set(_IMAGE_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for an image; it "
                f"takes {', '.join(_IMAGE_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        pipe = model.pipeline(self._diffusers, form)
        pil = importlib.import_module("PIL.Image")
        ops = importlib.import_module("PIL.ImageOps")
        images = {role: _open_image(pil, ops, role, path) for role, path in inputs.items()}
        call = _call_arguments(pipe, request, options, images, outputs, model.device, torch)
        _check_size(pipe, options)
        _check_strength(pipe, call, options)
        sampler = _sampler(self._diffusers, pipe, options)
        # The LoRAs: each loaded into the model at its first call, kept,
        # turned on for this call at its weight, and off again after it.
        loras = list(request.get("loras") or [])
        files = [self._lora_path(model, lora) for lora in loras]
        _refuse_a_file_named_twice(loras, files)
        attached = [self._attach(model, pipe, lora, path) for lora, path in zip(loras, files)]
        made = [info for _, info in attached if info is not None]
        stepped = [False]

        def step_end(pipeline: Any, step: int, timestep: Any, tensors: dict[str, Any]) -> Any:
            # Called by the pipeline after each step: a cancelled request ends
            # here, before the decode an interrupt flag would still run.
            stepped[0] = True
            total = getattr(pipeline, "num_timesteps", None) or call.get("num_inference_steps") or 0
            on_step(int(step) + 1, int(total))
            return tensors

        call["callback_on_step_end"] = step_end
        cuda = model.device.startswith("cuda")
        before = 0
        if cuda:
            torch.cuda.reset_peak_memory_stats(model.device)
            before = int(torch.cuda.memory_allocated(model.device))
        oom = _oom_types(torch)
        name = type(pipe).__name__
        failed: HostError | None = None
        # The sampler is this call's: the model's own scheduler is back after
        # it, whether it ends, is cancelled or raises.
        own = pipe.scheduler if sampler is not None else None
        if attached:
            # On just before the call, whose finally turns them off; a
            # failure to turn them on turns them off itself.
            _turn_on(pipe, [adapter for adapter, _ in attached], loras)
        try:
            if sampler is not None:
                pipe.scheduler = sampler
            result = pipe(**call)
        except (Cancelled, HostError):
            # The engine's own cancel, at the end of a step, before the
            # decode: the pipeline is called again as it is (a cancel and
            # then a generation, on a real model: tests/manual).
            raise
        except oom as exc:
            said = _oom_message(
                model.host, model.device, "generating with", _name_of(model), exc, model
            )
            failed = HostError("out-of-memory", said, untrusted=True)
        except ValueError as exc:
            if stepped[0]:
                failed = HostError("failed", f"{name} raised ValueError: {exc}", untrusted=True)
            else:
                # Before its first step, a pipeline refuses the options it
                # cannot run: diffusers checks its arguments before any
                # module runs (check_inputs), and the steps a strength
                # leaves after the prompt's encoding, which changes nothing
                # of the model. The model stays loaded: were it left in a
                # bad state all the same, its next call would fail with
                # another error, which releases it.
                failed = HostError("bad-options", f"{name} refused the options: {exc}")
        except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
            traceback.print_exc()
            said = f"{name} raised {type(exc).__name__}: {exc}"
            failed = HostError("failed", said, untrusted=True)
        finally:
            if sampler is not None:
                pipe.scheduler = own
            if attached:
                # Off again, whether the call ended, was cancelled or raised:
                # the next call on the model, of any form, runs without them.
                _turn_off(pipe)
        if failed is not None:
            # Raised once the handler has ended, so that the error, whose
            # traceback holds the call's frames and the tensors in them, is
            # gone when the host releases the model.
            raise failed
        past: dict[str, Any] | None = None
        if cuda:
            added = max(0, int(torch.cuda.max_memory_allocated(model.device)) - before) // _MIB
            if model.offload == "none":
                # An offloaded model's generation moves its own weights onto
                # the device and off again: its peak is not a figure the
                # rule counts, and it is not kept (What a release keeps).
                model.call_mb = max(model.call_mb or 0, added)
            past = _past_the_budget(model.host, torch, model.device)
        pictures = list(getattr(result, "images", None) or [])
        if len(pictures) != len(outputs):
            raise HostError(
                "failed",
                f"{type(pipe).__name__} made {len(pictures)} images for {len(outputs)} outputs",
            )
        for output, image in zip(outputs, pictures):
            _check_not_blank(image, output, options, model, name)
        steps = getattr(pipe, "num_timesteps", None) or call.get("num_inference_steps")
        png = importlib.import_module("PIL.PngImagePlugin")
        written = [
            _save_image(png, image, output, request, options, model.label, form, steps)
            for output, image in zip(outputs, pictures)
        ]
        reply: dict[str, Any] = {
            "outputs": written,
            "steps": steps,
            "pipeline": name,
        }
        if loras:
            reply["loras"] = [
                {"name": _lora_name(lora), "weight": float(lora.get("weight", 1.0))}
                for lora in loras
            ]
        if made:
            reply["adaptersLoaded"] = made
        if cuda and model.offload == "none":
            # This generation's: the model's weights on the device, and what
            # the generation added to them.
            reply["peakMb"] = model.device_weights_mb + added
        unused = _negative_prompt_unused(pipe, request)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        if past is not None:
            # PyTorch keeps what it reserved until it is given back, and each
            # later generation's peak would start from it: given back now,
            # with the outputs written, a later generation is said only if
            # its own peak goes past the budget.
            del result, pictures
            _free_memory(torch, model.device)
            after = int(torch.cuda.memory_reserved(model.device)) // _MIB
            past["heldAfterMb"] = after
            past["message"] += (
                f"; it gave PyTorch's cache back after the generation, and holds {after:,} MB "
                "of the device now"
            )
            reply["overBudget"] = past
        return reply

    def _generate_video(
        self,
        model: DiffusersModel,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        """A video for each output port, each a call of the pipeline the model
        names, with the port's seed: text to video, or image to video from
        the reference where the pipeline's call takes an image. A cancel ends
        the generation at the end of a step, or between two ports."""
        torch = self._torch
        inputs = {str(role): str(path) for role, path in (request.get("inputs") or {}).items()}
        pipe = model.pipelines[model.base]
        name = type(pipe).__name__
        params = _call_parameters(pipe)
        if set(inputs) - {"reference"}:
            raise HostError(
                "bad-options",
                "the diffusers engine takes one image input for a video, its reference (the first "
                f"frame of an image-to-video model), not {', '.join(sorted(inputs))}",
            )
        image = params.get("image")
        if image is not None and image.default is inspect.Parameter.empty and not inputs:
            raise HostError(
                "bad-options",
                f"{name} makes a video from an image: give the agent an image input, the video's "
                "first frame",
            )
        if request.get("loras"):
            raise HostError(
                "bad-options", f"{_NO_VIDEO_LORA}: remove options['loras'] from the video agent"
            )
        options = dict(request.get("options") or {})
        if "sampler" in options:
            raise HostError("bad-options", f"{_NO_SAMPLER}: remove options['sampler']")
        unknown = sorted(set(options) - set(_VIDEO_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for a video; it "
                f"takes {', '.join(_VIDEO_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        if any(str(o.get("ext") or "").lower() == ".mp4" for o in outputs):
            _check_mp4_writer(model.host)
        utils = importlib.import_module("diffusers.utils")
        pil = importlib.import_module("PIL.Image")
        ops = importlib.import_module("PIL.ImageOps")
        images = {role: _open_image(pil, ops, role, path) for role, path in inputs.items()}
        # Every call is made, and so checked, before the first runs.
        calls = [
            _video_call(pipe, request, options, images, output, model.device, torch)
            for output in outputs
        ]
        _check_size(pipe, options, "frames")
        vae = getattr(pipe, "vae", None)
        tiles = _tiles(vae)
        wanted = bool(options.get("vae_tiling", True))
        if wanted and not tiles and "vae_tiling" in options:
            raise HostError(
                "bad-options",
                f"{name} has no VAE that tiles: remove options['vae_tiling']",
            )
        tiled = wanted and tiles
        cuda = model.device.startswith("cuda")
        before = 0
        if cuda:
            torch.cuda.reset_peak_memory_stats(model.device)
            before = int(torch.cuda.memory_allocated(model.device))
        oom = _oom_types(torch)
        count = len(outputs)
        written: list[dict[str, Any]] = []
        steps: Any = None
        # The VAE's tiling is this call's: the load's state is back after it.
        held = bool(getattr(vae, "use_tiling", False)) if tiles else False
        try:
            _set_tiling(vae, tiles, tiled, name)
            for index, (output, (call, fps, origin)) in enumerate(zip(outputs, calls)):
                if cancel.cancelled.is_set():
                    # Between two ports, as at the end of a step.
                    raise Cancelled()
                began = time.monotonic()
                stepped = [False]

                def step_end(
                    pipeline: Any,
                    step: int,
                    timestep: Any,
                    tensors: dict[str, Any],
                    index: int = index,
                    call: dict[str, Any] = call,
                    stepped: list[bool] = stepped,
                ) -> Any:
                    stepped[0] = True
                    total = int(
                        getattr(pipeline, "num_timesteps", None)
                        or call.get("num_inference_steps")
                        or 0
                    )
                    on_step(index * total + int(step) + 1, total * count)
                    return tensors

                call["callback_on_step_end"] = step_end
                failed: HostError | None = None
                try:
                    result = pipe(**call)
                except (Cancelled, HostError):
                    raise
                except oom as exc:
                    said = _oom_message(
                        model.host,
                        model.device,
                        "generating with",
                        _name_of(model),
                        exc,
                        model,
                        video=True,
                    )
                    failed = HostError("out-of-memory", said, untrusted=True)
                except ValueError as exc:
                    if stepped[0]:
                        failed = HostError(
                            "failed", f"{name} raised ValueError: {exc}", untrusted=True
                        )
                    else:
                        failed = HostError("bad-options", f"{name} refused the options: {exc}")
                except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
                    traceback.print_exc()
                    said = f"{name} raised {type(exc).__name__}: {exc}"
                    failed = HostError("failed", said, untrusted=True)
                if failed is not None:
                    # Raised once the handler has ended (the traceback holds
                    # the call's frames and the tensors in them).
                    raise failed
                frames = list((getattr(result, "frames", None) or [[]])[0])
                del result
                if not frames:
                    raise HostError("failed", f"{name} made no frame for output {output['port']!r}")
                _check_not_blank_video(frames, output, model, name)
                steps = getattr(pipe, "num_timesteps", None) or call.get("num_inference_steps")
                item = _write_video(utils, pil, frames, output, fps)
                item["fpsFrom"] = origin
                item["ms"] = int((time.monotonic() - began) * 1000)
                written.append(item)
                del frames
        except BaseException:
            # A generation that ends without its every video delivers none:
            # the files of the ports before are taken away.
            for item in written:
                try:
                    os.remove(item["path"])
                except OSError:
                    pass
            raise
        finally:
            _set_tiling(vae, tiles, held, name)
        reply: dict[str, Any] = {
            "outputs": written,
            "steps": steps,
            "pipeline": name,
            "vaeTiling": tiled,
        }
        if not tiles and wanted:
            reply["notes"] = [f"vae_tiling: {name} has no VAE that tiles; it was not tiled"]
        asked = options.get("frames")
        if asked is not None and any(item["framesMade"] != asked for item in written):
            reply["framesAsked"] = int(asked)
            rule = _frames_rule(pipe)
            if rule:
                reply["framesRule"] = rule
        unused = _negative_prompt_unused(pipe, request, calls[0][0] if calls else None)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        if cuda:
            added = max(0, int(torch.cuda.max_memory_allocated(model.device)) - before) // _MIB
            if model.offload == "none":
                model.call_mb = max(model.call_mb or 0, added)
                reply["peakMb"] = model.device_weights_mb + added
            past = _past_the_budget(model.host, torch, model.device)
            if past is not None:
                _free_memory(torch, model.device)
                after = int(torch.cuda.memory_reserved(model.device)) // _MIB
                past["heldAfterMb"] = after
                past["message"] += (
                    f"; it gave PyTorch's cache back after the generation, and holds {after:,} "
                    "MB of the device now"
                )
                reply["overBudget"] = past
        return reply

    def release(self, model: Any) -> None:
        model.pipelines.clear()
        model.adapters.clear()
        _free_memory(self._torch, model.device)

    def _lora_path(self, model: DiffusersModel, lora: dict[str, Any]) -> str:
        """The file of a call's LoRA, checked before any is loaded."""
        name, label = _lora_name(lora), _lora_label(lora)
        weight = lora.get("weight", 1.0)
        if isinstance(weight, bool) or not isinstance(weight, (int, float)):
            raise HostError("bad-request", f"LoRA '{name}': a weight is a number, not {weight!r}")
        path, why = self._lora_file(lora)
        if path is None:
            # Fetched by the load, and gone since.
            raise HostError(
                "not-cached",
                f"LoRA '{name}' ({label}) is not in the Hugging Face cache of host "
                f"'{model.host.name}' ({_hub_cache()}){_because(why)}",
                lora=name,
            )
        return path

    def _attach(
        self, model: DiffusersModel, pipe: Any, lora: dict[str, Any], path: str
    ) -> tuple[str, dict[str, Any] | None]:
        """The adapter name of a LoRA in ``model``, loaded first if it is not
        (under the model's lock: the generation holds it), and what its load
        took, or None when it was loaded already. The adapter goes into the
        modules the model's pipelines share (``from_pipe``), so one load
        serves every form. A LoRA that does not fit the model, whole, is
        refused (``lora-mismatch``), the model kept without it."""
        torch = self._torch
        started = time.monotonic()
        name, label = _lora_name(lora), _lora_label(lora)
        adapter = _adapter_name(path)
        if adapter in model.adapters:
            return adapter, None
        if not callable(getattr(pipe, "load_lora_weights", None)):
            raise HostError(
                "unsupported-pipeline",
                f"{type(pipe).__name__} takes no LoRA: diffusers has no LoRA loader for it; "
                "remove options['loras']",
                lora=name,
            )
        if importlib.util.find_spec("peft") is None:
            raise HostError(
                "engine-missing",
                f"host '{model.host.name}' ({sys.executable}): diffusers loads a LoRA through "
                "peft, which is not installed for this interpreter: install peft (wfpy is "
                "tested with peft 0.22) in it, or remove options['loras']",
            )
        mb = _tensor_bytes(path, _DTYPE_BYTES.get(model.dtype, 4)) // _MIB
        table = _name_of(model)
        if model.offload == "none":
            # Inside the model's own generation: an idle model may be
            # released for it, and none is waited for.
            model.host.make_room(
                None,
                mb,
                torch=torch,
                device=model.device,
                owner=model,
                what=f"loading LoRA '{name}' into '{table}'",
                advice="Remove the LoRA from options['loras'], or give the host more memory.",
            )
        said = _LibraryWarnings()
        failed: HostError | None = None
        try:
            with said:
                pipe.load_lora_weights(
                    os.path.dirname(path),
                    weight_name=os.path.basename(path),
                    adapter_name=adapter,
                    use_safetensors=True,
                    local_files_only=True,
                )
        except _oom_types(torch) as exc:
            failed = HostError(
                "out-of-memory",
                _oom_message(model.host, model.device, "loading a LoRA into", table, exc, model),
                untrusted=True,
                lora=name,
            )
        except Exception as exc:  # noqa: BLE001 - the library's refusal of the file
            traceback.print_exc()
            if type(exc).__name__ == "NoMatchingPeftModuleError":
                # Its message lists every layer of the file.
                why = (
                    f"none of the {_lora_layers(path) or 'named'} layers it has weights for is "
                    "in the model (peft's NoMatchingPeftModuleError), so it is a LoRA of "
                    "another kind of model"
                )
            else:
                why = f"diffusers refused it with {type(exc).__name__}: {_refusal(exc)}"
            failed = HostError(
                "lora-mismatch",
                f"LoRA '{name}' ({label}) does not fit model '{table}' "
                f"({type(pipe).__name__}): {why}",
                lora=name,
            )
        if failed is None and _holds(pipe, adapter):
            # Every layer the file has weights for must have taken them:
            # diffusers loads the layers whose names the model has, and only
            # warns of the others (a LoRA of another model of the family).
            layers = _lora_layers(path)
            placed = _layers_holding(pipe, adapter)
            if placed < layers or said.unplaced or said.unfilled:
                failed = HostError(
                    "lora-mismatch",
                    f"LoRA '{name}' ({label}) does not fit model '{table}' "
                    f"({type(pipe).__name__}) whole: {_placed(placed, layers, said)}, so it "
                    "would act in part; it is a LoRA of another model",
                    lora=name,
                )
        elif failed is None:
            failed = HostError(
                "lora-mismatch",
                f"LoRA '{name}' ({label}) does not fit model '{table}' "
                f"({type(pipe).__name__}): no layer of the model takes a weight of it"
                + (
                    f" (diffusers found no key of its {' or '.join(said.parts)})"
                    if said.parts
                    else ""
                )
                + ", so it is a LoRA of another kind of model",
                lora=name,
            )
        if failed is not None:
            # diffusers takes out what it put in of an adapter it could not
            # load; what another of the model's parts took is taken out here.
            # The model is kept, as it was, unless that fails too.
            try:
                if _holds(pipe, adapter):
                    pipe.delete_adapters([adapter])
                if model.adapters:
                    # The ones loaded before stay off, whatever the load and
                    # its undoing set.
                    pipe.disable_lora()
            except Exception:  # noqa: BLE001 - said by the error raised
                traceback.print_exc()
                failed.untrusted = True
            if not failed.untrusted:
                failed.message = (
                    failed.message.rstrip(".") + ". The model is kept, without the LoRA"
                )
            raise failed
        _turn_off(pipe)
        model.adapters[adapter] = {"name": name, "path": path, "mb": mb}
        model.weights_mb += mb
        if model.offload == "none":
            model.device_weights_mb += mb
        load_ms = int((time.monotonic() - started) * 1000)
        return adapter, {"name": name, "loadMs": max(1, load_ms), "weightsMb": mb}

    def memory_now(self, model: Any) -> str:
        torch = self._torch
        if torch is None:
            return ""
        if model.device == "mps":
            # What the MPS allocator holds, cache included; the unified
            # memory's other users are not in it.
            held = int(torch.mps.driver_allocated_memory()) // _MIB
            return f"PyTorch in the host holds {held:,} MB of the Mac's memory (mps) now"
        if not model.device.startswith("cuda"):
            return ""
        held = int(torch.cuda.memory_reserved(model.device)) // _MIB
        return f"PyTorch in the host holds {held:,} MB of {model.device} now"

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """The weights a load would put on the device, read from the files of
        the model in the cache at the dtype it would load at, as the load's
        own check reads them: nothing is loaded, and nothing downloaded."""
        label = _model_label(request)
        try:
            self._modules(host)
            device = self._device(host)
            model = str(request.get("model") or "")
            if os.path.isabs(model):
                if not os.path.isdir(model):
                    return {"weightsMb": None, "why": f"the folder {model} does not exist"}
                folder: str | None = model
            else:
                folder, why = self._cached(request)
                if folder is None:
                    return {
                        "weightsMb": None,
                        "cached": False,
                        "why": f"not in the host's Hugging Face cache ({why})",
                    }
            index = _model_index(str(folder), label)
            dtype = _dtype_name(str(request.get("dtype") or "auto"), device)
        except HostError as exc:
            return {"weightsMb": None, "why": exc.message}
        variant = str(request.get("variant") or "") or None
        weights = _weights_mb(str(folder), list(_components(index)), variant, _DTYPE_BYTES[dtype])
        return {"weightsMb": weights, "cached": True, "device": device, "dtype": dtype}

    def room_device(self, host: Host) -> tuple[Any, str]:
        if self._torch is None:
            return None, ""
        try:
            return self._torch, self._device(host)
        except HostError:
            return None, ""


def _missing_message(host: Host, missing: list[str]) -> str:
    version = ".".join(str(part) for part in sys.version_info[:2])
    names = ", ".join(missing)
    are = "is" if len(missing) == 1 else "are"
    head = (
        f"host '{host.name}' ({sys.executable}, Python {version}): the diffusers engine needs "
        f"{names}, which {are} not installed for this interpreter."
    )
    where = f"[hosts.{host.name}] python ="
    if sys.version_info < (3, 11):
        return (
            f"{head} diffusers, and wfpy with its local extra, need Python 3.11 or newer: name "
            f"an interpreter of Python 3.11 or newer with diffusers and the PyTorch build for "
            f"this GPU in {where}"
        )
    return (
        f"{head} Name an interpreter with diffusers and the PyTorch build for this GPU in "
        f"{where} (Python 3.11 or newer), or install them for this one: PyTorch from "
        "https://pytorch.org, then wfpy[local] (or diffusers transformers accelerate "
        "safetensors Pillow, where wfpy is not installed)"
    )


def _mps(torch: Any) -> bool:
    backend = getattr(getattr(torch, "backends", None), "mps", None)
    return bool(backend is not None and backend.is_available())


def _has_kernels(arches: list[str], major: int, minor: int) -> bool:
    """Whether a build with kernels for ``arches`` runs on a device of
    compute capability ``major.minor``: a binary for ``sm_XY`` runs on the
    devices of major X and a minor of Y or more, and PTX for ``compute_XY``
    is compiled for any device of XY or more."""
    for arch in arches:
        match = re.match(r"(sm|compute)_(\d+)", arch)
        if match is None:
            continue
        value = int(match.group(2))
        arch_major, arch_minor = divmod(value, 10)
        if match.group(1) == "sm" and arch_major == major and arch_minor <= minor:
            return True
        if match.group(1) == "compute" and value <= major * 10 + minor:
            return True
    return False


def _dtype_name(dtype: str, device: str) -> str:
    """The table's dtype; ``auto`` is float32 on the CPU and float16 on a GPU."""
    if dtype == "auto":
        return "float32" if device == "cpu" else "float16"
    if dtype not in _DTYPE_BYTES:
        raise HostError(
            "bad-request", f"dtype {dtype!r} is none of auto, {', '.join(_DTYPE_BYTES)}"
        )
    return dtype


def _hub_kwargs(request: dict[str, Any], *, token: Any) -> dict[str, Any]:
    """What a look into the cache or a download is asked with: safetensors
    only, no code of the model's own, and a token only when given."""
    kwargs: dict[str, Any] = {
        "revision": request.get("revision") or None,
        "use_safetensors": True,
        "trust_remote_code": False,
        "token": token,
    }
    if request.get("variant"):
        kwargs["variant"] = request.get("variant")
    return kwargs


#: What diffusers 0.43 says when it refuses a model for wfpy's own reasons:
#: weights that are not all safetensors (``use_safetensors=True``), and code
#: of the model's own (``trust_remote_code=False``). Matched as they are
#: written, since a message of the hub may name a safetensors file for
#: another reason (an incomplete snapshot lists the files it lacks).
_NO_SAFETENSORS = "Could not find the necessary `safetensors` weights"
_REMOTE_CODE = "Pass `trust_remote_code=True`"


def _download_failure(exc: BaseException) -> tuple[str, str]:
    """The error code and message of a failed download or look into the
    cache: a model without safetensors weights, or one that asks for code of
    its own, is unsafe; anything else is the download's failure, with what
    caused it (the network's error, which diffusers chains)."""
    text = f"{type(exc).__name__}: {exc}"
    cause = exc.__cause__ or exc.__context__
    if cause is not None and str(cause) and str(cause) not in text:
        text += f" (because of {type(cause).__name__}: {cause})"
    if _NO_SAFETENSORS in str(exc):
        return (
            "unsafe-model",
            f"it has no safetensors weights for each of its parts, and wfpy reads no other: {text}",
        )
    if _REMOTE_CODE in str(exc):
        return "unsafe-model", f"it asks to run code of its own, which wfpy never does: {text}"
    return "download-failed", f"the download failed: {text}"


def _model_label(request: dict[str, Any]) -> str:
    revision = str(request.get("revision") or "")
    return str(request.get("model") or "") + (f" at {revision[:7]}" if revision else "")


#: The files of a LoRA's repository a download fetches when its table names
#: no ``weight_name``: the .safetensors files at its top, which the engine
#: chooses among (``_lora_in``).
_LORA_PATTERNS: dict[str, Any] = {"allow_patterns": ["*.safetensors"], "ignore_patterns": ["*/*"]}


def _lora_name(lora: dict[str, Any]) -> str:
    return str(lora.get("name") or lora.get("model") or "")


def _lora_label(lora: dict[str, Any]) -> str:
    """A LoRA as a message names it: its repository or folder, its revision,
    and its file when the table names one."""
    label = _model_label(lora)
    weight = lora.get("weightName")
    return f"{label}, {weight}" if weight else label


def _not_cached_why(exc: BaseException, model: str, revision: Any) -> str:
    """What a message adds to "not in the cache" for a LoRA the hub's look
    into its cache did not find: nothing when the cache has no copy of its
    repository (the hub's own words say only that it looked offline), the
    revisions the cache holds when it has another, and the hub's error
    when the look failed for another reason (a name the hub refuses)."""
    if not isinstance(exc, FileNotFoundError):
        return f"{type(exc).__name__}: {_first_line(exc)}"
    try:
        snapshots = sorted(os.listdir(os.path.join(_repo_folder(_hub_cache(), model), "snapshots")))
    except OSError:
        return ""
    if not snapshots:
        return ""
    held = ", ".join(name[:7] for name in snapshots)
    wanted = str(revision)[:7] if revision else "main"
    return (
        f"it holds revision {held} of {model}, not {wanted}: name the revision it holds in "
        "the LoRA's table, or pull this one"
    )


def _because(why: str) -> str:
    return f": {why}" if why else ""


def _top_safetensors(folder: str) -> list[str]:
    try:
        names = sorted(os.listdir(folder))
    except OSError:
        return []
    return [
        n for n in names if n.endswith(".safetensors") and os.path.isfile(os.path.join(folder, n))
    ]


def _lora_in(folder: str, weight: Any, lora: dict[str, Any]) -> str:
    """The LoRA's file in ``folder``: ``weight``, or the only .safetensors
    file at its top; refused when there is none or several to choose among."""
    name, label = _lora_name(lora), _lora_label(lora)
    if weight:
        path = os.path.join(folder, str(weight))
        if not os.path.isfile(path):
            raise HostError("failed", f"{label}: {folder} has no file {weight}", lora=name)
        return path
    safe = _top_safetensors(folder)
    if len(safe) == 1:
        return os.path.join(folder, safe[0])
    if safe:
        raise HostError(
            "bad-options",
            f"{label}: {folder} holds {len(safe)} .safetensors files at its top "
            f"({', '.join(safe)}): name the LoRA's with weight_name in its [loras.{name}] table",
            lora=name,
        )
    others = [n for n in sorted(os.listdir(folder)) if n.endswith(_WEIGHT_EXTS)]
    if others:
        raise HostError(
            "unsafe-model",
            f"{label}: {folder} holds weights in {', '.join(others)} and no .safetensors file, "
            "and wfpy reads no other kind",
            lora=name,
        )
    raise HostError(
        "failed",
        f"{label}: {folder} holds no .safetensors file at its top: name the LoRA's file with "
        f"weight_name in its [loras.{name}] table",
        lora=name,
    )


def _name_of(model: DiffusersModel) -> str:
    for entry in model.host.loaded_entries():
        if entry.model is model:
            return entry.name
    return model.label


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return lines[0] if lines else type(exc).__name__


def _hub_cache() -> str:
    """The Hugging Face cache this host reads and downloads into, as the hub
    finds it (``HF_HUB_CACHE``, ``HF_HOME``); diffusers needs the hub, so it
    is there once the engine's packages are."""
    constants = importlib.import_module("huggingface_hub.constants")
    return str(constants.HF_HUB_CACHE)


def _repo_folder(cache: str, model: str) -> str:
    return os.path.join(cache, "models--" + model.replace("/", "--"))


def _blob_bytes(folder: str) -> int:
    """The bytes under a repository's ``blobs`` folder, files being written
    included: what a download has fetched so far. A whole file can be a link
    to the cache's shared store (huggingface_hub 2.8), and counts as the file
    it links to."""
    total = 0
    try:
        with os.scandir(folder) as entries:
            for entry in entries:
                try:
                    if entry.is_file():
                        total += entry.stat().st_size
                except OSError:
                    pass
    except OSError:
        return 0
    return total


def _partials(
    pid: int, cache: str, files: list[tuple[int, str, int, int]] | None = None
) -> list[tuple[str, int, int]]:
    """The partial files (``*.incomplete``) that process ``pid`` has open in
    the Hugging Face cache ``cache``, where ``/proc`` says, or on macOS
    libproc (``_darwin_open_files``): those of a download in progress, each
    with the device and the inode of the file the process holds.
    huggingface_hub 2.8 gives each a name of its own and removes it if the
    download raises, but never takes one up again, so a download that is
    killed must remove its own. A file outside the cache
    is none of the download's (the process can hold open a link to any
    file), and ``_remove`` takes a path only while it names the file the
    process holds: in a sandbox with a mount namespace of its own, the path
    ``/proc`` gives can name another file in the host's. Read while the
    process is stopped; on macOS from ``files`` when given (a settled read,
    ``_settled_open_files``)."""
    found = []
    root = os.path.realpath(cache) if os.path.isabs(cache) else ""
    if _DARWIN:
        if files is None:
            files = _darwin_open_files(pid)
        for _fd, target, device, inode in files or []:
            if not (target.endswith(".incomplete") and os.path.isabs(target) and root):
                continue
            real = os.path.realpath(target)
            if real == root or os.path.commonpath([real, root]) != root:
                continue
            found.append((target, device, inode))
        return found
    try:
        names = os.listdir(f"/proc/{pid}/fd")
    except OSError:
        return []
    for name in names:
        fd = f"/proc/{pid}/fd/{name}"
        try:
            target = os.readlink(fd)
        except OSError:
            continue
        if not (target.endswith(".incomplete") and os.path.isabs(target) and root):
            continue
        real = os.path.realpath(target)
        if real == root or os.path.commonpath([real, root]) != root:
            continue
        try:
            held = os.stat(fd)
        except OSError:
            continue
        found.append((target, held.st_dev, held.st_ino))
    return found


def _remove(partials: list[tuple[str, int, int]]) -> None:
    """Remove each partial file whose path still names the file read."""
    for path, device, inode in partials:
        try:
            now = os.stat(path, follow_symlinks=False)
            if (now.st_dev, now.st_ino) == (device, inode):
                os.unlink(path)
        except OSError:
            pass


# ── macOS: a process's files and state, from libproc ─────────────────────
#
# macOS has no /proc. Its libproc (libproc.h, sys/proc_info.h of xnu) says
# what another process of the same user has open and what state it is in.
# The structures are read by their offsets, from the header's declarations
# (the paragraph "On macOS" of docs/proposals/generation-agents.md names
# the headers), and every path read is taken only while it names the device
# and inode libproc gave with it.

#: Whether this is macOS: a module's name for it, which a test sets to take
#: these ways on Linux, on a libproc answered from /proc.
_DARWIN = sys.platform == "darwin"
#: proc_pidinfo's flavours, proc_pidfdinfo's, and a vnode's descriptor type.
_PROC_PIDLISTFDS = 1
_PROC_PIDTBSDINFO = 3
_PROC_PIDFDVNODEPATHINFO = 2
_PROX_FDTYPE_VNODE = 1
#: struct proc_fdinfo: int32_t proc_fd, uint32_t proc_fdtype.
_PROC_FDINFO = struct.Struct("=iI")
#: struct proc_bsdinfo, 136 bytes: pbi_status (uint32_t) at 4.
_PROC_BSDINFO_SIZE = 136
_PBI_STATUS = struct.Struct("=I")
_PBI_STATUS_AT = 4
#: pbi_status: stopped, and dead and not reaped (sys/proc.h).
_SSTOP = 4
_SZOMB = 5
#: struct vnode_fdinfowithpath, 1200 bytes: a proc_fileinfo of 24 bytes,
#: then vinfo_stat's vst_dev (uint32_t) at 24 and vst_ino (uint64_t) at 32,
#: then the path (MAXPATHLEN, 1024 bytes) at 176.
_VNODE_FDINFOWITHPATH_SIZE = 1200
_VST_DEV = struct.Struct("=I")
_VST_DEV_AT = 24
_VST_INO = struct.Struct("=Q")
_VST_INO_AT = 32
_VIP_PATH_AT = 176
_MAXPATHLEN = 1024
#: The most processes of a group, and descriptors of a process, read.
_LIBPROC_MOST = 65536

_LIBPROC: list[Any] = []


def _libproc() -> Any:
    """macOS's libproc, its three calls typed; None elsewhere, or where it
    cannot be loaded."""
    if _LIBPROC:
        return _LIBPROC[0]
    lib = None
    if _DARWIN:
        try:
            import ctypes

            try:
                lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
            except OSError:
                lib = ctypes.CDLL(None, use_errno=True)
            c_int, c_void_p = ctypes.c_int, ctypes.c_void_p
            lib.proc_pidinfo.argtypes = [c_int, c_int, ctypes.c_uint64, c_void_p, c_int]
            lib.proc_pidinfo.restype = c_int
            lib.proc_pidfdinfo.argtypes = [c_int, c_int, c_int, c_void_p, c_int]
            lib.proc_pidfdinfo.restype = c_int
            lib.proc_listpgrppids.argtypes = [c_int, c_void_p, c_int]
            lib.proc_listpgrppids.restype = c_int
        except (OSError, AttributeError):
            lib = None
    _LIBPROC.append(lib)
    return lib


def _signed_dev(value: int) -> int:
    """A ``vst_dev`` (uint32_t) as ``os.stat`` gives a ``dev_t`` on macOS,
    a signed 32-bit integer."""
    return value - (1 << 32) if value >= (1 << 31) else value


def _darwin_open_files(pid: int) -> list[tuple[int, str, int, int]] | None:
    """The files process ``pid`` has open, as libproc says: each
    descriptor's number, path, device and inode, for each that is a vnode
    with a path. None where libproc cannot be read, or not for ``pid``."""
    import ctypes

    lib = _libproc()
    if lib is None:
        return None
    need = lib.proc_pidinfo(pid, _PROC_PIDLISTFDS, 0, None, 0)
    if need <= 0:
        return None
    size = min(need + 64 * _PROC_FDINFO.size, _LIBPROC_MOST * _PROC_FDINFO.size)
    listed = ctypes.create_string_buffer(size)
    got = lib.proc_pidinfo(pid, _PROC_PIDLISTFDS, 0, listed, size)
    if got <= 0 or got > size:
        # More than the buffer holds is an answer libproc never gives: none
        # of it is read.
        return None
    found = []
    info = ctypes.create_string_buffer(_VNODE_FDINFOWITHPATH_SIZE)
    for at in range(0, got - got % _PROC_FDINFO.size, _PROC_FDINFO.size):
        fd, kind = _PROC_FDINFO.unpack_from(listed.raw, at)
        if kind != _PROX_FDTYPE_VNODE:
            continue
        ctypes.memset(info, 0, _VNODE_FDINFOWITHPATH_SIZE)
        if (
            lib.proc_pidfdinfo(pid, fd, _PROC_PIDFDVNODEPATHINFO, info, _VNODE_FDINFOWITHPATH_SIZE)
            != _VNODE_FDINFOWITHPATH_SIZE
        ):
            continue
        raw = info.raw
        path = raw[_VIP_PATH_AT : _VIP_PATH_AT + _MAXPATHLEN].split(b"\0", 1)[0]
        if not path:
            continue
        device = _signed_dev(_VST_DEV.unpack_from(raw, _VST_DEV_AT)[0])
        inode = _VST_INO.unpack_from(raw, _VST_INO_AT)[0]
        found.append((fd, os.fsdecode(path), device, inode))
    return found


def _settled_open_files(pid: int, deadline: float) -> list[tuple[int, str, int, int]] | None:
    """On macOS, the files a process that was sent SIGSTOP has open, read
    until two reads ``OPEN_FILES_SETTLE_S`` apart agree, or ``deadline``:
    every file of every read (a file seen once and gone since is in the
    list; its removal checks that its path still names it). The state says
    stopped as soon as the signal is sent, before every thread has left the
    kernel (xnu's ``psignal_internal`` sets ``SSTOP``, then suspends the
    task, waiting only for the threads on a CPU), so one read can miss a file
    an ``open()`` in progress gives it. None where libproc cannot read it."""
    files = _darwin_open_files(pid)
    if files is None:
        return None
    seen = dict.fromkeys(files)
    while time.monotonic() + OPEN_FILES_SETTLE_S <= deadline:
        time.sleep(OPEN_FILES_SETTLE_S)
        again = _darwin_open_files(pid)
        if again is None:
            break
        seen.update(dict.fromkeys(again))
        if again == files:
            break
        files = again
    return list(seen)


def _darwin_bsdinfo(pid: int) -> bytes | None:
    """Process ``pid``'s ``struct proc_bsdinfo``, a process dead and not
    reaped too; None when it is gone."""
    import ctypes

    lib = _libproc()
    if lib is None:
        return None
    info = ctypes.create_string_buffer(_PROC_BSDINFO_SIZE)
    # xnu's proc_pidinfo (bsd/kern/proc_info.c) looks a zombie up only when the argument of
    # PROC_PIDTBSDINFO is not 0 (findzomb, proc_find_zombref); with 0 it answers ESRCH for one.
    if lib.proc_pidinfo(pid, _PROC_PIDTBSDINFO, 1, info, _PROC_BSDINFO_SIZE) != _PROC_BSDINFO_SIZE:
        return None
    return info.raw


def _darwin_state(pid: int) -> bytes:
    """Process ``pid``'s state, as the letter ``/proc/<pid>/stat`` gives on
    Linux: ``T`` stopped, ``Z`` dead and not reaped, ``R`` otherwise, and
    empty when it is gone."""
    raw = _darwin_bsdinfo(pid)
    if raw is None:
        return b""
    status = _PBI_STATUS.unpack_from(raw, _PBI_STATUS_AT)[0]
    return {_SSTOP: b"T", _SZOMB: b"Z"}.get(status, b"R")


def _darwin_group_members(group: int) -> list[int]:
    """The processes of process group ``group``, as libproc lists them."""
    import ctypes

    lib = _libproc()
    if lib is None:
        return []
    size = _LIBPROC_MOST * ctypes.sizeof(ctypes.c_int)
    pids = (ctypes.c_int * _LIBPROC_MOST)()
    count = lib.proc_listpgrppids(group, pids, size)
    return [pid for pid in pids[: max(0, min(count, _LIBPROC_MOST))] if pid > 0]


def _folder_size(folder: str) -> tuple[int, int]:
    count = size = 0
    for root, _dirs, names in os.walk(folder, followlinks=True):
        for name in names:
            try:
                size += os.stat(os.path.join(root, name)).st_size
                count += 1
            except OSError:
                pass
    return count, size


def _last_json(out: bytes) -> dict[str, Any]:
    for line in reversed(out.decode("utf-8", "replace").splitlines()):
        try:
            answer = json.loads(line)
        except ValueError:
            continue
        if isinstance(answer, dict):
            return answer
    return {}


def _model_index(folder: str, label: str) -> dict[str, Any]:
    try:
        with open(os.path.join(folder, "model_index.json"), encoding="utf-8") as fp:
            index = json.load(fp)
    except (OSError, ValueError) as exc:
        raise HostError(
            "failed", f"{label}: no model_index.json can be read in {folder}: {exc}"
        ) from None
    if not isinstance(index, dict):
        raise HostError("failed", f"{label}: the model_index.json in {folder} is not an object")
    return index


def _components(index: dict[str, Any]) -> dict[str, tuple[Any, Any]]:
    """The components a pipeline's ``model_index.json`` lists, each with its
    library and class; ``[null, null]`` is a component left out."""
    found = {}
    for key, value in index.items():
        if key.startswith("_") or not isinstance(value, list) or len(value) != 2:
            continue
        if value[0] is None and value[1] is None:
            continue
        found[key] = (value[0], value[1])
    return found


def _weights_of(folder: str, component: str) -> tuple[list[str], list[str]]:
    """A component's safetensors files, and its weight files of other kinds."""
    try:
        names = os.listdir(os.path.join(folder, component))
    except OSError:
        return [], []
    safe = sorted(n for n in names if n.endswith(".safetensors"))
    other = sorted(n for n in names if n.endswith(_WEIGHT_EXTS) and not n.endswith(".safetensors"))
    return safe, other


def _is_model(folder: str, component: str) -> bool:
    """A component with a ``config.json`` is a model, which has weights; a
    scheduler, a tokenizer or a feature extractor has its own config file."""
    return os.path.isfile(os.path.join(folder, component, "config.json"))


def _missing_weights(folder: str, index: dict[str, Any]) -> list[str]:
    """The components of the folder that are not all there: a folder that is
    missing, or a model's without a weight file. A download stopped before
    its end leaves such a folder."""
    missing = []
    for component in _components(index):
        if not os.path.isdir(os.path.join(folder, component)):
            missing.append(component)
        elif _is_model(folder, component) and not any(_weights_of(folder, component)):
            missing.append(component)
    return missing


def _check_folder(folder: str, index: dict[str, Any], label: str, diffusers: Any) -> list[str]:
    """Refuse a model wfpy would not load as it is (``unsafe-model``): one
    whose pipeline or components are classes that diffusers and transformers
    do not define, which only code of the model's own would, or one with
    weights that are not safetensors, which only pickle reads. A model whose
    parts are not all there is not loaded either. The components to load."""
    pipeline = index.get("_class_name")
    version = getattr(diffusers, "__version__", "")
    if not isinstance(pipeline, str) or not isinstance(getattr(diffusers, pipeline, None), type):
        raise HostError(
            "unsafe-model",
            f"{label}: its model_index.json names the pipeline {pipeline!r}, which diffusers "
            f"{version} does not define; wfpy runs no code that comes with a model "
            "(trust_remote_code is never set)",
        )
    components = _components(index)
    for component, (library, cls) in components.items():
        known = isinstance(library, str) and (
            library in ("diffusers", "transformers") or _pipeline_module(library)
        )
        if not known or (
            library == "diffusers" and not isinstance(getattr(diffusers, str(cls), None), type)
        ):
            raise HostError(
                "unsafe-model",
                f"{label}: its model_index.json names {library}.{cls} for {component}, which "
                "neither diffusers nor transformers defines; wfpy runs no code that comes with "
                "a model (trust_remote_code is never set)",
            )
    unsafe = []
    for component in components:
        safe, other = _weights_of(folder, component)
        if other and not safe:
            unsafe.append(f"{component} ({', '.join(other)})")
    if unsafe:
        raise HostError(
            "unsafe-model",
            f"{label}: the weights of {'; '.join(unsafe)} are not safetensors, and wfpy reads no "
            "other kind, since only pickle reads them",
        )
    missing = _missing_weights(folder, index)
    if missing:
        raise HostError("failed", f"{label}: {folder} lacks the weights of {', '.join(missing)}")
    return list(components)


def _pipeline_module(library: str) -> bool:
    """Whether ``library`` names a module of ``diffusers.pipelines``, as a
    component of a pipeline that diffusers defines may (a safety checker of
    ``stable_diffusion``)."""
    if not re.fullmatch(r"[A-Za-z_]\w*", library):
        return False
    try:
        return importlib.util.find_spec(f"diffusers.pipelines.{library}") is not None
    except (ImportError, ValueError):
        return False


def _variant_of(name: str) -> str | None:
    """The variant a weight file is of: ``fp16`` of
    ``diffusion_pytorch_model.fp16.safetensors``, its shards included."""
    stem = re.sub(r"-\d{5}-of-\d{5}", "", name[: -len(".safetensors")])
    parts = stem.split(".")
    return parts[1] if len(parts) > 1 else None


def _weights_mb(folder: str, components: list[str], variant: str | None, itemsize: int) -> int:
    """The memory the weights a load reads take once loaded, in MiB: their
    tensors' sizes, from each safetensors header, at the loaded dtype."""
    total = 0
    for component in components:
        safe, _ = _weights_of(folder, component)
        chosen = [n for n in safe if _variant_of(n) == variant] if variant else []
        if not chosen:
            chosen = [n for n in safe if _variant_of(n) is None]
        for name in chosen:
            total += _tensor_bytes(os.path.join(folder, component, name), itemsize)
    return int(round(total / _MIB))


def _safetensors_header(path: str) -> dict[str, Any]:
    """A safetensors file's header, its ``__metadata__`` left out."""
    with open(path, "rb") as fp:
        (length,) = struct.unpack("<Q", fp.read(8))
        if length > _HEADER_LIMIT:
            raise ValueError(f"a header of {length} bytes")
        header = json.loads(fp.read(length))
    if not isinstance(header, dict):
        raise ValueError("a header that is not a JSON object")
    header.pop("__metadata__", None)
    return header


#: The ends of the key of a LoRA's down matrix, one for each layer it has
#: weights for, in the forms diffusers reads: kohya's, diffusers' older one
#: and peft's.
_DOWN_KEYS = (".lora_down.weight", ".lora.down.weight", ".lora_A.weight")


def _lora_layers(path: str) -> int:
    """How many layers a LoRA file has weights for: its down matrices. 0
    for a file of another form (LoKr, LoHa), which only diffusers' warnings
    then speak for."""
    try:
        return sum(1 for key in _safetensors_header(path) if key.endswith(_DOWN_KEYS))
    except (OSError, ValueError, struct.error):
        return 0


def _tensor_bytes(path: str, itemsize: int) -> int:
    """The bytes of a safetensors file's tensors at ``itemsize`` bytes an
    element for the floating ones; the file's size where its header cannot
    be read."""
    try:
        header = _safetensors_header(path)
        total = 0
        for tensor in header.values():
            start, end = tensor["data_offsets"]
            stored = _FLOAT_BYTES.get(tensor["dtype"])
            total += (end - start) * itemsize // stored if stored else end - start
        return int(total)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0


def _past_the_budget(host: Host, torch: Any, device: str) -> dict[str, Any] | None:
    """Whether the generation that has just ended took the host past its
    budget, which ``Host.make_room`` holds a load to and no generation is
    refused for (its size is known once it has run): the figures, and a
    message that says them, or None. The measure is the memory PyTorch in the
    host held of ``device`` at the generation's peak (reserved: what the
    device gave PyTorch, its cache and the loaded models' weights included),
    not what it had allocated in it: at 2048 by 2048, Vega's generation
    allocated 15,633 MB at its peak and held 26,548. It leaves out the CUDA
    context of the host's process, which nvidia-smi shows on top (400 to
    612 MiB on a Volta GPU). With ``memory_mb``: that peak above it. Without
    it: the device's memory left free at that peak below ``headroom_mb``;
    the free memory is read now, after the peak, and a program that took or
    gave back memory meanwhile moves the figure by as much. The peak is the
    one since this generation began, and holds what a generation that
    overlapped it took too, and the cache that an earlier generation inside
    the budget left. A generation past the budget gives the cache back once
    its outputs are written (``generate``), so the next one's peak is its
    own."""
    held = int(torch.cuda.max_memory_reserved(device)) // _MIB
    allocated = int(torch.cuda.max_memory_allocated(device)) // _MIB
    peak = (
        f"PyTorch in the host held {held:,} MB of the device at this generation's peak "
        f"({allocated:,} MB of it allocated), the loaded models' weights included"
    )
    figures: dict[str, Any] = {"peakMb": held, "allocatedMb": allocated, "device": device}
    if host.memory_mb is not None:
        limit = int(host.memory_mb)
        over = held - limit
        if over <= 0:
            return None
        said = f"host '{host.name}' ({device}) went past memory_mb = {limit:,} by {over:,} MB: "
        said += peak
        return {
            "setting": "memory_mb",
            "limitMb": limit,
            "overMb": over,
            **figures,
            "message": said,
        }
    free, _total = torch.cuda.mem_get_info(device)
    left = int((int(free) + int(torch.cuda.memory_reserved(device))) // _MIB) - held
    limit = int(host.headroom_mb)
    over = limit - left
    if over <= 0:
        return None
    said = (
        f"host '{host.name}' ({device}) left {max(left, 0):,} MB of the device free at this "
        f"generation's peak, {over:,} MB less than headroom_mb = {limit:,}: {peak}"
    )
    return {
        "setting": "headroom_mb",
        "limitMb": limit,
        "freeMb": max(left, 0),
        "overMb": over,
        **figures,
        "message": said,
    }


def _loaded_listing(loaded: list[Loaded]) -> str:
    now = time.monotonic()
    return (
        ", ".join(
            f"{entry.name} ({entry.size()}, last used {int(now - entry.last_used)} s ago)"
            for entry in loaded
        )
        or "nothing"
    )


def _oom_types(torch: Any) -> tuple[type[BaseException], ...]:
    found: list[type[BaseException]] = []
    for owner in (torch, getattr(torch, "cuda", None)):
        oom = getattr(owner, "OutOfMemoryError", None)
        if isinstance(oom, type) and issubclass(oom, BaseException) and oom not in found:
            found.append(oom)
    return tuple(found) or (MemoryError,)


def _oom_message(
    host: Host,
    device: str,
    doing: str,
    name: str,
    exc: BaseException,
    model: Any = None,
    *,
    video: bool = False,
) -> str:
    """The message of an out-of-memory error; what is loaded besides
    ``model``, which the host releases. A video's names the two settings to
    try: the VAE's tiling, which its decode needs on a GPU of 32 GB, and an
    offload."""
    loaded = [entry for entry in host.loaded_entries() if entry.model is not model]
    head = (
        f"host '{host.name}' ({device}) ran out of memory {doing} '{name}': {_first_line(exc)}. "
        f"Loaded{' besides it' if model is not None else ''}: {_loaded_listing(loaded)}. "
    )
    if video:
        return head + (
            "Two settings make a video fit: the VAE's tiling (options['vae_tiling'], on unless "
            f'the agent turns it off), and an offload in [models.{name}] (offload = "model", '
            'then "sequential"); fewer frames or a smaller size fit too.'
        )
    return head + (
        f"Give the host more memory, ask for a smaller size, or set an offload in [models.{name}]."
    )


def _free_memory(torch: Any, device: str) -> None:
    """Give the device's memory that nothing holds back to it: a collection
    first, for the tensors that only a cycle of references holds (a pipeline
    and its hooks, an error and its traceback), then PyTorch's cache."""
    importlib.import_module("gc").collect()
    if torch is not None and device.startswith("cuda"):
        torch.cuda.empty_cache()
    elif torch is not None and device == "mps":
        # PyTorch's MPS allocator keeps a cache as CUDA's does: without
        # this, a model released on a Mac gives nothing back to the other
        # applications of the machine.
        torch.mps.empty_cache()


def _check_cancellable(pipe: Any, label: str) -> None:
    """Refuse a pipeline that cannot be cancelled between its steps: its
    call takes no ``callback_on_step_end``."""
    if "callback_on_step_end" not in _call_parameters(pipe):
        raise HostError(
            "unsupported-pipeline",
            f"{label}: {_class_name(pipe)} takes no callback_on_step_end, so a generation "
            "could not be cancelled between its steps, and wfpy runs only pipelines that can be",
        )


def _call_parameters(pipe: Any) -> Any:
    """The parameters of a pipeline's call, of a pipeline or of its class;
    none where they cannot be read."""
    try:
        return inspect.signature(pipe.__call__).parameters
    except (TypeError, ValueError):
        return {}


def _class_name(pipe: Any) -> str:
    return pipe.__name__ if isinstance(pipe, type) else type(pipe).__name__


#: The arguments of a video pipeline's call that take the frame count:
#: ``frames`` is Sana Video's.
_FRAME_ARGUMENTS = ("num_frames", "frames")


def _makes_frames(pipe: Any) -> bool:
    """Whether a pipeline (or its class) makes videos: its call takes a
    frame count."""
    params = _call_parameters(pipe)
    return any(arg in params for arg in _FRAME_ARGUMENTS)


def _check_video_pipeline(pipe: Any, label: str) -> None:
    """Refuse (``unsupported-pipeline``) a video agent's model whose pipeline
    makes images (its call takes no frame count), or takes no prompt."""
    if not _makes_frames(pipe):
        raise HostError(
            "unsupported-pipeline",
            f"{label}: {_class_name(pipe)} makes images, not videos (its call takes no "
            "num_frames): give the agent image output ports, or name a video model",
        )
    if "prompt" not in _call_parameters(pipe):
        # Stable Video Diffusion's: an image alone makes its video.
        raise HostError(
            "unsupported-pipeline",
            f"{label}: {_class_name(pipe)} takes no prompt (its call makes a video of an image "
            "alone), and a video agent of wfpy gives its pipeline a prompt in this version",
        )


def _found(module: str) -> bool:
    """Whether ``module`` can be imported, a dotted name whose parent is
    missing included."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _check_tokenizers(host: Host, folder: str, index: dict[str, Any], label: str) -> None:
    """Refuse (``engine-missing``), before any weight is read, a model with a
    tokenizer that ships only a SentencePiece file (``spiece.model`` and no
    ``tokenizer.json``: T5's, as CogVideoX's) on an interpreter without the
    packages transformers reads such a file through. transformers would say
    that ``tiktoken`` is required, after a fallback it takes when it cannot
    read the file, which names neither of them."""
    for component, (_library, cls) in _components(index).items():
        if "Tokenizer" not in str(cls):
            continue
        try:
            names = os.listdir(os.path.join(folder, component))
        except OSError:
            continue
        pieces = sorted(n for n in names if n.endswith(".model"))
        if "tokenizer.json" in names or not pieces:
            continue
        missing = [dist for module, dist in _SENTENCEPIECE_NEEDS if not _found(module)]
        if not missing:
            continue
        are = "is" if len(missing) == 1 else "are"
        raise HostError(
            "engine-missing",
            f"{label}: its {component} is a SentencePiece file ({component}/{pieces[0]}) with no "
            f"tokenizer.json, which transformers reads only through {' and '.join(missing)}; "
            f"{'it' if len(missing) == 1 else 'they'} {are} not installed for the interpreter of "
            f"host '{host.name}' ({sys.executable}): install wfpy[local] in it (or "
            f"{' '.join(missing)}, where wfpy is not installed)",
        )


#: Pillow's modes of a 16-bit greyscale image (a 16-bit PNG), each value from
#: 0 to 65535. Converted as they are, every value above 255 is white.
_16_BIT_MODES = ("I;16", "I;16L", "I;16B", "I;16N")


def _open_image(pil: Any, ops: Any, role: str, path: str) -> Any:
    """An input image as it is shown, in the mode the pipeline takes: its
    EXIF orientation applied (a camera stores a portrait as a landscape and
    an orientation), and a 16-bit greyscale image scaled to 8 bits
    (``_to_8_bits``). An image whose white wfpy cannot know is refused."""
    try:
        with pil.open(path) as stored:
            image = ops.exif_transpose(stored)
            if image.mode in (*_16_BIT_MODES, "I", "F"):
                image = _to_8_bits(image, role, path)
            return image.convert("L" if role == "mask" else "RGB")
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - whatever the library says of the file
        raise HostError(
            "bad-input",
            f"the {role} image {path} cannot be read as an image: {type(exc).__name__}: {exc}",
        ) from None


def _to_8_bits(image: Any, role: str, path: str) -> Any:
    """A greyscale image of more than 8 bits, scaled to 0..255 from 0..65535:
    one of the 16-bit modes, or mode ``I`` (32-bit integers, which a 16-bit
    PNG opens in with some versions of Pillow) when its values are within
    0..65535. Mode ``I`` with values outside that range, and mode ``F``
    (floating point, white at 1.0 in one file and at 255 in another), are
    refused (``bad-input``): read as they are, they would be black or white."""
    convert = "save it as an 8-bit or 16-bit greyscale image, or as RGB"
    if image.mode == "F":
        low, high = image.getextrema()
        raise HostError(
            "bad-input",
            f"the {role} image {path} is of floating-point values (Pillow's mode F, here from "
            f"{low:g} to {high:g}), and wfpy cannot know which value is white: {convert}",
        )
    if image.mode != "I":
        image = image.convert("I")
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise HostError(
            "bad-input",
            f"the {role} image {path} is of 32-bit integers from {low} to {high} (Pillow's mode "
            f"I), beyond the 0 to 65535 of a 16-bit image, and wfpy cannot know which value is "
            f"white: {convert}",
        )
    return image.point(lambda value: value * (255 / 65535))


def _size_factor(pipe: Any) -> int:
    """The number a pipeline's sides are multiples of: its image and video
    processors' scale factors (16 for FLUX, whose latents are packed two by
    two; 32 for LTX, which names its VAE's factor no other way), and its
    VAE's scale factor (``vae_scale_factor``, a video pipeline's
    ``vae_scale_factor_spatial``) times its transformer's spatial patch where
    it has one: an int (2 for Stable Diffusion 3, CogVideoX and HunyuanVideo)
    or a list of the time's and the two sides' (Wan's ``[1, 2, 2]``, a list
    as its ``config.json`` gives it, or a tuple). 8 for SDXL, 16 for
    CogVideoX and Wan, 1 for a pipeline that says none."""
    factors = [1]
    for name in ("image_processor", "video_processor"):
        processor = getattr(getattr(pipe, name, None), "config", None)
        factors.append(getattr(processor, "vae_scale_factor", None) or 1)
    vae = getattr(pipe, "vae_scale_factor", None) or getattr(pipe, "vae_scale_factor_spatial", None)
    denoiser = getattr(pipe, "transformer", None) or getattr(pipe, "unet", None)
    patch = getattr(getattr(denoiser, "config", None), "patch_size", None)
    if isinstance(patch, (list, tuple)):
        # The time's patch first, then the sides': the sides' alone count.
        sides = [p for p in patch[-2:] if isinstance(p, int) and p > 0]
        patch = math.lcm(*sides) if sides else None
    if isinstance(vae, int) and vae > 0:
        factors.append(vae * (patch if isinstance(patch, int) and patch > 0 else 1))
    factor = 1
    for value in factors:
        if isinstance(value, int) and value > 0:
            factor = math.lcm(factor, value)
    return factor


def _check_size(pipe: Any, options: dict[str, Any], made: str = "images") -> None:
    """Refuse (``bad-options``) a size whose sides are not multiples of the
    pipeline's factor, before the pipeline is called: text to image and
    inpainting refuse it in their check of the arguments, and image to image
    makes an image smaller than the size asked for; a video pipeline would
    refuse it, or crop its latents."""
    if not options.get("size"):
        return
    width, height = _size(options, (0, 0))
    factor = _size_factor(pipe)
    if width % factor == 0 and height % factor == 0:
        return

    def down(side: int) -> int:
        return max(factor, side - side % factor)

    def up(side: int) -> int:
        return side + (-side) % factor

    raise HostError(
        "bad-options",
        f"{type(pipe).__name__} makes {made} whose sides are multiples of {factor}, and size = "
        f"{width}x{height} is not: give {down(width)}x{down(height)} or {up(width)}x{up(height)}",
    )


def _check_strength(pipe: Any, call: dict[str, Any], options: dict[str, Any]) -> None:
    """Refuse (``bad-options``) an image-to-image or inpainting call that
    would run none of its steps, before the pipeline is called: it runs
    ``int(steps * strength)`` of them, and with none, image to image fails
    inside PyTorch and inpainting refuses once it has encoded the image."""
    params = inspect.signature(pipe.__call__).parameters
    if "strength" not in params:
        return
    name = type(pipe).__name__
    strength = call.get("strength", params["strength"].default)
    if "num_inference_steps" in call:
        steps = call["num_inference_steps"]
    elif "num_inference_steps" in params:
        steps = params["num_inference_steps"].default
    else:
        return
    if not isinstance(strength, (int, float)) or not isinstance(steps, int):
        return
    if not 0 < strength <= 1:
        raise HostError(
            "bad-options", f"{name} takes a strength above 0 and at most 1, not {strength:g}"
        )
    if int(steps * strength) >= 1:
        return
    least = max(1, int(1 / strength))
    while int(least * strength) < 1:
        least += 1
    default = f" ({name}'s default)"
    steps_said = f"steps = {steps}" + ("" if "steps" in options else default)
    strength_said = f"strength = {strength:g}" + ("" if "strength" in options else default)
    raise HostError(
        "bad-options",
        f"{name} runs int(steps * strength) of its steps, and {steps_said} at {strength_said} "
        f"runs none: give steps = {least} or more at that strength, or a higher strength",
    )


def _call_arguments(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    images: dict[str, Any],
    outputs: list[dict[str, Any]],
    device: str,
    torch: Any,
) -> dict[str, Any]:
    """A pipeline call from a request, by the call's signature: an option the
    call does not take is refused (``bad-options``), never dropped."""
    params = inspect.signature(pipe.__call__).parameters
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    size = _size(options, (0, 0)) if options.get("size") else None
    if size is not None:
        if "height" in params and "width" in params:
            call["width"], call["height"] = size
        else:
            # An image-to-image call makes an image of its reference's size.
            for role in images:
                images[role] = images[role].resize(size)
    elif "mask" in images and "height" in params:
        # Inpainting would make an image of the model's own size: it keeps
        # the reference's, to the multiple of the pipeline's factor below it.
        width, height = images["reference"].size
        factor = _size_factor(pipe)
        call["width"], call["height"] = width - width % factor, height - height % factor
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "strength" in options:
        put("strength", float(options["strength"]), "options['strength']")
    if "reference" in images:
        put("image", images["reference"], "a reference image")
    if "mask" in images:
        put("mask_image", images["mask"], "a mask")
    put("num_images_per_prompt", len(outputs), "a firing's outputs")
    generators = [
        torch.Generator(device=device).manual_seed(int(output["seed"])) for output in outputs
    ]
    put("generator", generators, "the seeds")
    put("output_type", "pil", "the files")
    _put_extra(call, params, name, options)
    return call


def _put_extra(call: dict[str, Any], params: Any, name: str, options: dict[str, Any]) -> None:
    """options['extra']: arguments given as written, each one the call names
    (a call's **kwargs would take any name, and SDXL's drops those it does
    not know), and none the engine sets itself."""
    named = {arg for arg, p in params.items() if p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)}
    for arg, value in dict(options.get("extra") or {}).items():
        if arg in call or arg in _OWNED_ARGUMENTS:
            raise HostError(
                "bad-options", f"options['extra'] gives {arg}, which the engine sets itself"
            )
        if arg not in named:
            raise HostError("bad-options", f"{name} takes no {arg}, which options['extra'] gives")
        call[arg] = value


def _video_call(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    images: dict[str, Any],
    output: dict[str, Any],
    device: str,
    torch: Any,
) -> tuple[dict[str, Any], int, str]:
    """The call of a video pipeline that makes one output, by the call's
    signature, the frame rate of its file, and what gave that rate: the
    agent's ``fps`` (``agent``), the call's own ``frame_rate`` (``call``),
    the family's example (``family``, ``FAMILY_FPS``) or wfpy (``wfpy``,
    ``DEFAULT_FPS``). One call makes one video: a
    call's ``num_videos_per_prompt`` is 1 (CogVideoX's call sets it to 1
    whatever it is given), and each output port is a call of its own, with
    its own seed. An option the call does not take is refused."""
    params = _call_parameters(pipe)
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    if options.get("size"):
        call["width"], call["height"] = _size(options, (0, 0))
    if "frames" in options:
        arg = next(a for a in _FRAME_ARGUMENTS if a in params)
        call[arg] = int(options["frames"])
    rate = params.get("frame_rate")
    if "fps" in options:
        fps, origin = int(options["fps"]), "agent"
        if rate is not None:
            call["frame_rate"] = fps
    elif rate is not None and isinstance(rate.default, int) and rate.default > 0:
        fps, origin = rate.default, "call"
    elif name in FAMILY_FPS:
        fps, origin = FAMILY_FPS[name], "family"
    else:
        fps, origin = DEFAULT_FPS, "wfpy"
    if str(output.get("ext") or "").lower() == ".gif" and fps > GIF_MAX_FPS:
        raise HostError(
            "bad-options",
            f"a .gif holds a frame's time in hundredths of a second, so no rate above "
            f"{GIF_MAX_FPS} fps, and options['fps'] is {fps}: give a lower fps, or the output "
            "port the extension .mp4",
        )
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "strength" in options:
        put("strength", float(options["strength"]), "options['strength']")
    if "reference" in images:
        put("image", images["reference"], "a reference image")
    if "num_videos_per_prompt" in params:
        call["num_videos_per_prompt"] = 1
    call["generator"] = torch.Generator(device=device).manual_seed(int(output["seed"]))
    put("output_type", "pil", "the files")
    for arg in _VIDEO_OWNED_ARGUMENTS:
        if arg in dict(options.get("extra") or {}):
            raise HostError(
                "bad-options", f"options['extra'] gives {arg}, which the engine sets itself"
            )
    if "use_resolution_binning" in params:
        # Sana Video's: false, so that the size made is the size asked, and
        # the engine's own check of the size is the one that speaks.
        call["use_resolution_binning"] = False
    _put_extra(call, params, name, options)
    return call, fps, origin


def _frames_rule(pipe: Any) -> str | None:
    """Which frame counts a video pipeline gives back as asked, in words a
    user can plan with, where it holds for every count; None where wfpy
    knows no such rule. CogVideoX's: its call makes ``(n - 1) // 4 + 1``
    latent frames of ``n`` asked, and its VAE decodes them two at a time,
    the first three together when their count is odd
    (``AutoencoderKLCogVideoX._decode``, ``num_latent_frames_batch_size``):
    1 latent frame gives 1 frame, and 2m give 8m and 2m + 1 give 8m + 1,
    tiled or not (measured on the VAE of diffusers 0.43.0). So 1, 8, 9, 16,
    17, ... come back as asked, and 5 gives 8, 10 gives 9, 13 gives 16."""
    vae = getattr(pipe, "vae", None)
    if (
        type(vae).__name__ == "AutoencoderKLCogVideoX"
        and getattr(vae, "num_latent_frames_batch_size", None) == 2
        and getattr(pipe, "vae_scale_factor_temporal", None) == 4
    ):
        return (
            f"{type(pipe).__name__} gives back as asked a count that is a multiple of 8 or one "
            "more (1, 8, 9, 16, 17, ..., 48, 49), and changes any other"
        )
    return None


def _check_mp4_writer(host: Host) -> None:
    """Refuse (``engine-missing``), before any step, an .mp4 output on an
    interpreter that cannot write one: ``export_to_video`` falls back to
    OpenCV without imageio, and raises after the generation with imageio
    but without imageio-ffmpeg (``AttributeError: Found an existing imageio
    backend ...``)."""
    missing = [dist for module, dist in _MP4_NEEDS if not _found(module)]
    why = ""
    if not missing:
        try:
            importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
            return
        except Exception as exc:  # noqa: BLE001 - said as the reason
            why = f"imageio-ffmpeg finds no ffmpeg: {type(exc).__name__}: {_first_line(exc)}"
    else:
        are = "is" if len(missing) == 1 else "are"
        why = f"it needs {' and '.join(missing)}, which {are} not installed for this interpreter"
    raise HostError(
        "engine-missing",
        f"host '{host.name}' ({sys.executable}): an .mp4 file is written through imageio's "
        f"ffmpeg, and {why}: install wfpy[video] in it (or imageio imageio-ffmpeg, where wfpy "
        "is not installed), or give the output port the extension .gif",
    )


def _write_video(
    utils: Any, pil: Any, frames: list[Any], output: dict[str, Any], fps: int
) -> dict[str, Any]:
    """Write one video at the path the request gives, in the format of its
    extension: an .mp4 through diffusers' ``export_to_video`` (imageio's
    ffmpeg, libx264), a .gif through ``export_to_gif`` (Pillow). Its
    figures are the file's: a GIF's frame count is read back (Pillow merges
    a frame equal to the one before it, its time added to that one's), and
    its rate is the one its frame time in hundredths of a second gives
    (``export_to_gif`` writes ``1000 // fps`` ms, which Pillow truncates)."""
    path = str(output["path"])
    width, height = frames[0].size
    item: dict[str, Any] = {
        "port": output.get("port"),
        "path": path,
        "width": width,
        "height": height,
        "frames": len(frames),
        "framesMade": len(frames),
        "fps": fps,
        "seed": int(output["seed"]),
    }
    if os.path.splitext(path)[1].lower() == ".mp4":
        utils.export_to_video(frames, path, fps=fps)
        return item
    utils.export_to_gif(frames, path, fps=fps)
    with pil.open(path) as held:
        item["frames"] = int(getattr(held, "n_frames", 1))
    centis = int((1000 // fps) / 10)
    if centis * 10 * fps != 1000:
        item["fileFps"] = round(100 / centis, 2)
    return item


#: diffusers' warning of a model part a LoRA has no key of
#: (``diffusers.loaders.peft``), held to the library by the drift check.
_NO_KEYS = re.compile(r"No LoRA keys associated to (\w+) found with the prefix=")


def _adapter_name(path: str) -> str:
    """The name a LoRA's adapter has in a model: of its file, resolved, so
    that two tables that name one file share one adapter, and a name that
    peft takes (no dot)."""
    digest = hashlib.sha1(os.path.realpath(path).encode("utf-8")).hexdigest()
    return f"wfpy_{digest[:16]}"


def _holds(pipe: Any, adapter: str) -> bool:
    """Whether a part of the pipeline holds the adapter."""
    listed = pipe.get_list_adapters() or {}
    return any(adapter in names for names in listed.values())


def _layers_holding(pipe: Any, adapter: str) -> int:
    """How many layers of the pipeline's parts took weights of the adapter:
    peft's LoRA layers, whose ``lora_A`` holds a matrix for each adapter."""
    parts = getattr(pipe, "_lora_loadable_modules", None) or ()
    count = 0
    for part in parts:
        named = getattr(getattr(pipe, part, None), "named_modules", None)
        if not callable(named):
            continue
        for _, module in named():
            held = getattr(module, "lora_A", None)
            if held is not None and adapter in held:
                count += 1
    return count


def _placed(placed: int, layers: int, said: _LibraryWarnings) -> str:
    """How much of a LoRA a model took, in words: its layers that found a
    layer of the model, and what diffusers said of the others."""
    if layers:
        text = f"{placed} of the {layers} layers it has weights for are in the model"
    else:
        text = f"{placed} layers of the model took weights of it"
    if said.unplaced:
        text += f", and diffusers found no place for the weights of {said.unplaced}"
    if said.unfilled:
        text += f", and {said.unfilled} layers it made had no weights in the file"
    return text


def _refuse_a_file_named_twice(loras: list[dict[str, Any]], files: list[str]) -> None:
    """Refuse (``bad-options``) a call that names one LoRA file twice: its
    adapter is one, and diffusers would give it the last weight twice."""
    seen: dict[str, int] = {}
    for index, path in enumerate(files):
        real = os.path.realpath(path)
        if real in seen:
            first = seen[real]
            one, two = loras[first], loras[index]
            same = path if files[first] == path else f"{files[first]} and {path}"
            raise HostError(
                "bad-options",
                f"options['loras'] names one LoRA file twice: '{_lora_name(one)}' "
                f"({_lora_label(one)}) and '{_lora_name(two)}' ({_lora_label(two)}) are both "
                f"{same}, one adapter in the model; name it once, with the weight wanted",
                lora=_lora_name(two),
            )
        seen[real] = index


def _refusal(exc: BaseException) -> str:
    """The library's refusal of a LoRA: its first line, and the first that
    names the sizes of a layer that does not fit (PyTorch's load of a state
    dict lists one line for each)."""
    lines = [line.strip() for line in str(exc).strip().splitlines() if line.strip()]
    if not lines:
        return type(exc).__name__
    sizes = [line for line in lines[1:] if line.startswith("size mismatch")]
    head = lines[0] if len(lines[0]) <= _REFUSAL_CHARS else lines[0][:_REFUSAL_CHARS] + " ..."
    if not sizes:
        return head
    more = f" (and {len(sizes) - 1} more)" if len(sizes) > 1 else ""
    return f"{head} {sizes[0]}{more}"


#: The most of a line of the library's refusal a message quotes.
_REFUSAL_CHARS = 400


def _turn_on(pipe: Any, adapters: list[str], loras: list[dict[str, Any]]) -> None:
    """The call's LoRAs on, each at its weight, and no other: under the
    model's lock, before the call."""
    weights = [float(lora.get("weight", 1.0)) for lora in loras]
    try:
        pipe.set_adapters(adapters, weights)
        pipe.enable_lora()
    except Exception as exc:  # noqa: BLE001 - the pipeline is not called again
        traceback.print_exc()
        _turn_off(pipe)
        raise HostError(
            "failed",
            f"{type(pipe).__name__} could not turn its LoRAs on: {type(exc).__name__}: {exc}",
            untrusted=True,
        ) from None


def _turn_off(pipe: Any) -> None:
    """Every LoRA of the model off: the state between its calls, in which a
    call without LoRAs runs as on a model that never had one."""
    try:
        pipe.disable_lora()
    except Exception as exc:  # noqa: BLE001 - a pipeline left with a LoRA on is not trusted
        traceback.print_exc()
        raise HostError(
            "failed",
            f"{type(pipe).__name__} could not turn its LoRAs off: {type(exc).__name__}: {exc}",
            untrusted=True,
        ) from None


#: diffusers' warning of the weights of a LoRA it found no layer for, and
#: of the layers it made that the file had no weights for
#: (``diffusers.utils.peft_utils``), held to the library by the drift check.
_UNEXPECTED = "Loading adapter weights from state_dict led to unexpected keys found in the model:"
_MISSING = "Loading adapter weights from state_dict led to missing keys in the model:"


def _layers_named(text: str) -> int:
    """The layers a list of peft's keys (``<layer>.lora_A.weight, ...``)
    names."""
    layers = set()
    for key in text.split(","):
        key = key.strip().rstrip(". ")
        for mark in (".lora_", ".lokr_"):
            if mark in key:
                layers.add(key.split(mark, 1)[0])
                break
    return len(layers)


class _LibraryWarnings(logging.Handler):
    """What diffusers warns of while it loads a LoRA: the model parts it
    found no key of (``No LoRA keys associated to <class> found ...``), for
    the message of one it loads into nothing, and the layers of the file it
    found no place for, or made and found no weights for, for one it would
    load in part. diffusers' own level is lowered to its warnings for the
    load (``DIFFUSERS_VERBOSITY=error`` would hide them), and put back."""

    def __init__(self) -> None:
        super().__init__(logging.WARNING)
        self.parts: list[str] = []
        self.unplaced = 0
        self.unfilled = 0
        self._thread = threading.get_ident()

    def emit(self, record: logging.LogRecord) -> None:
        if record.thread != self._thread:
            return  # another load, into another model
        text = record.getMessage()
        found = _NO_KEYS.match(text)
        if found and found.group(1) not in self.parts:
            self.parts.append(found.group(1))
        if text.startswith(_UNEXPECTED):
            unexpected, _, missing = text[len(_UNEXPECTED) :].partition(_MISSING)
            self.unplaced += _layers_named(unexpected)
            self.unfilled += _layers_named(missing)
        elif text.startswith(_MISSING):
            self.unfilled += _layers_named(text[len(_MISSING) :])

    def __enter__(self) -> _LibraryWarnings:
        logger = logging.getLogger("diffusers")
        with _WARNINGS_LOCK:
            if not _WARNINGS_HELD:
                _WARNINGS_HELD.append(logger.level)
                if logger.getEffectiveLevel() > logging.WARNING:
                    logger.setLevel(logging.WARNING)
            else:
                _WARNINGS_HELD.append(_WARNINGS_HELD[0])
        logger.addHandler(self)
        return self

    def __exit__(self, *exc: Any) -> None:
        logger = logging.getLogger("diffusers")
        logger.removeHandler(self)
        with _WARNINGS_LOCK:
            level = _WARNINGS_HELD.pop()
            if not _WARNINGS_HELD:
                logger.setLevel(level)


#: The level diffusers' logger had before the first load of a LoRA that is
#: still running, one entry a load: the last to end puts it back.
_WARNINGS_LOCK = threading.Lock()
_WARNINGS_HELD: list[int] = []


def _check_not_blank(
    image: Any, output: dict[str, Any], options: dict[str, Any], model: Any, pipeline: str
) -> None:
    """Refuse (``blank-output``) an image of one colour, every pixel the same
    value in each band (Pillow's ``getextrema``, one pass in C): what a
    pipeline makes, without an error, of numbers that were not finite. The
    pipeline did not raise, so the model is kept; nothing is written."""
    extrema = image.getextrema()
    bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
    if any(low != high for low, high in bands):
        return
    value = ", ".join(str(low) for low, _ in bands)
    table = _name_of(model)
    given = [f"options['{key}']" for key in ("sampler", "extra") if options.get(key)]
    suits = " or ".join(given) if given else "an option of the agent"
    raise HostError(
        "blank-output",
        f"{pipeline} made an image of one colour for output {output.get('port')!r} (every pixel "
        f"{value}), and it was not delivered. Either the model's numbers were not finite at "
        f'{model.dtype}: set dtype = "float32" (or "bfloat16", where the device runs it) '
        f"in [models.{table}]; or {suits} does not suit the model: remove it. The model stays "
        "loaded",
    )


#: The pipelines that decide inside their call whether they run
#: classifier-free guidance, by ``do_classifier_free_guidance = guidance_scale
#: > 1.0``, and have no attribute that says it: CogVideoX's.
_GUIDED_ABOVE_ONE = ("CogVideoX",)


def _tiles(vae: Any) -> bool:
    """Whether a VAE tiles: it holds ``use_tiling``. Every VAE of diffusers
    has ``enable_tiling`` (``AutoencoderMixin``'s), which raises
    ``NotImplementedError`` on one that does not."""
    return (
        vae is not None
        and hasattr(vae, "use_tiling")
        and callable(getattr(vae, "enable_tiling", None))
        and callable(getattr(vae, "disable_tiling", None))
    )


def _set_tiling(vae: Any, tiles: bool, on: bool, name: str) -> None:
    """Turn a VAE's tiling on or off, where it tiles; an error of it is said
    as the VAE's, and the pipeline has not been called."""
    if not tiles:
        return
    try:
        if on:
            vae.enable_tiling()
        else:
            vae.disable_tiling()
    except Exception as exc:  # noqa: BLE001 - said, with its type
        raise HostError(
            "failed",
            f"{name}'s VAE ({type(vae).__name__}) refused to turn its tiling "
            f"{'on' if on else 'off'}: {type(exc).__name__}: {exc}",
        ) from None


def _check_not_blank_video(
    frames: list[Any], output: dict[str, Any], model: Any, name: str
) -> None:
    """Refuse (``blank-output``) a video whose every frame is of one colour:
    what a pipeline makes, without an error, of numbers that were not
    finite. The pipeline did not raise, so the model is kept; nothing is
    written."""
    for frame in frames:
        extrema = frame.getextrema()
        bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
        if any(low != high for low, high in bands):
            return
    extrema = frames[0].getextrema()
    bands = extrema if isinstance(extrema[0], tuple) else (extrema,)
    value = ", ".join(str(low) for low, _ in bands)
    table = _name_of(model)
    raise HostError(
        "blank-output",
        f"{name} made a video whose {len(frames)} frames are each of one colour for output "
        f"{output.get('port')!r} (the first every pixel {value}), and it was not delivered: the "
        f'model\'s numbers were not finite at {model.dtype}; set dtype = "float32" (or '
        f'"bfloat16", where the device runs it) in [models.{table}]. The model stays loaded',
    )


def _sampler(diffusers: Any, pipe: Any, options: dict[str, Any]) -> Any:
    """The scheduler of ``options["sampler"]`` for one call of ``pipe``, or
    None without the option: the entry's class of ``SAMPLERS``, made from
    the configuration of the pipeline's own scheduler with the entry's values
    over it. Refused (``bad-options``), before any step: every sampler on a
    flow-matching model (``_flow_matching``), whose settings the table's
    entries would break, and a class the pipeline's scheduler does not list
    among its ``compatibles``, with the samplers of the table it takes."""
    chosen = options.get("sampler")
    if chosen is None:
        return None
    name = type(pipe).__name__
    entry = SAMPLERS.get(str(chosen))
    if entry is None:
        raise HostError(
            "bad-options", f"no sampler {chosen!r}; the samplers are {', '.join(SAMPLERS)}"
        )
    own = getattr(pipe, "scheduler", None)
    compatibles = getattr(own, "compatibles", None)
    if own is None or compatibles is None:
        raise HostError(
            "bad-options",
            f"{name} has no scheduler that lists the schedulers it can be replaced by, so it "
            "takes no sampler: remove options['sampler']",
        )
    flow = _flow_matching(own)
    if flow:
        raise HostError(
            "bad-options",
            f"{name} runs a flow-matching model ({type(own).__name__} with {flow}), and a "
            f"flow-matching model takes no sampler of wfpy's table, {chosen!r} included: it "
            "runs with its own scheduler; remove options['sampler']",
        )
    listed = {getattr(cls, "__name__", "") for cls in compatibles}
    if _LCM_FROM in listed:
        # LCM's scheduler lists no other, and none lists it; diffusers makes
        # it from a discrete-time diffusion model's scheduler for an LCM
        # LoRA (LCMScheduler.from_config(pipe.scheduler.config)), and it
        # gives Vega and SDXL base a picture, a poor one at 4 steps without
        # such a LoRA.
        listed.add("LCMScheduler")
    if entry[0] not in listed:
        taken = [key for key, (cls, _) in SAMPLERS.items() if cls in listed]
        raise HostError(
            "bad-options",
            f"{name} runs {type(own).__name__}, and sampler {chosen!r} ({entry[0]}) is not "
            f"among the schedulers it can be replaced by; the samplers this model takes are "
            f"{', '.join(taken) or 'none'}",
        )
    return getattr(diffusers, entry[0]).from_config(own.config, **entry[1])


#: A scheduler that lists this one as compatible is of the discrete-time
#: diffusion models (diffusers' KarrasDiffusionSchedulers), which take
#: ``lcm`` too.
_LCM_FROM = "EulerDiscreteScheduler"
#: The schedulers of diffusers 0.43 that are flow matching by their class:
#: ``FlowMatchEulerDiscreteScheduler``, ``FlowMatchHeunDiscreteScheduler``,
#: ``FlowMatchLCMScheduler``, ``FlowMapEulerDiscreteScheduler``.
_FLOW_CLASSES = ("FlowMatch", "FlowMap")


def _flow_matching(scheduler: Any) -> str:
    """What says that ``scheduler`` runs a flow-matching model, or "": a
    flow-match class, or a configuration with ``prediction_type`` =
    ``"flow_prediction"`` or ``use_flow_sigmas`` true (diffusers' multistep
    schedulers, as Sana's ``DPMSolverMultistepScheduler`` is configured)."""
    cls = type(scheduler).__name__
    if cls.startswith(_FLOW_CLASSES):
        return "a flow-match scheduler class"
    config = getattr(scheduler, "config", None) or {}
    try:
        prediction = config.get("prediction_type")
        sigmas = config.get("use_flow_sigmas")
    except AttributeError:
        return ""
    if prediction == "flow_prediction":
        return "prediction_type = 'flow_prediction'"
    if sigmas is True:
        return "use_flow_sigmas = true"
    return ""


def _negative_prompt_unused(
    pipe: Any, request: dict[str, Any], call: dict[str, Any] | None = None
) -> dict[str, Any] | None:
    """What the reply says when a call was sent a negative prompt and ran
    without classifier-free guidance, which a diffusers pipeline needs to use
    it and turns off without a word (at a guidance of 1 or below, on SDXL).
    Read from the pipeline after its call (``do_classifier_free_guidance``,
    which diffusers sets from the call's guidance and the model); for a
    pipeline of ``_GUIDED_ABOVE_ONE``, which decides it inside its call
    (``guidance_scale > 1.0``), from ``call``'s guidance or the call's
    default. Another pipeline without that attribute is not said to have
    dropped anything."""
    if not str(request.get("negativePrompt") or "").strip():
        return None
    try:
        guided = getattr(pipe, "do_classifier_free_guidance", None)
        guidance = getattr(pipe, "guidance_scale", None)
    except Exception:  # noqa: BLE001 - a property of the pipeline's own: nothing is said
        return None
    if guided is None and call is not None and type(pipe).__name__.startswith(_GUIDED_ABOVE_ONE):
        given = call.get("guidance_scale")
        if given is None:
            default = _call_parameters(pipe).get("guidance_scale")
            given = getattr(default, "default", None)
        if isinstance(given, (int, float)) and not isinstance(given, bool):
            guidance = float(given)
            guided = guidance > 1.0
    if guided is not False:
        return None
    unused: dict[str, Any] = {"pipeline": type(pipe).__name__}
    if isinstance(guidance, (int, float)) and not isinstance(guidance, bool):
        unused["guidance"] = float(guidance)
    return unused


def _save_image(
    png: Any,
    image: Any,
    output: dict[str, Any],
    request: dict[str, Any],
    options: dict[str, Any],
    label: str,
    form: str,
    steps: Any,
) -> dict[str, Any]:
    """Write one image at the path the request gives, in the format of its
    extension; a PNG carries the generation's parameters."""
    path = str(output["path"])
    if os.path.splitext(path)[1].lower() == ".png":
        facts = {
            "model": label,
            "form": form,
            "prompt": request.get("prompt", ""),
            "negativePrompt": request.get("negativePrompt"),
            "seed": int(output["seed"]),
            "steps": steps,
            "port": output.get("port"),
            **{
                key: options[key]
                for key in ("size", "guidance", "strength", "sampler", "extra")
                if key in options
            },
            **(
                {"loras": [_lora_fact(lora) for lora in request["loras"]]}
                if request.get("loras")
                else {}
            ),
            **(request.get("parameters") or {}),
        }
        info = png.PngInfo()
        info.add_text("parameters", json.dumps(facts, sort_keys=True))
        image.save(path, pnginfo=info)
    else:
        image.save(path)
    width, height = image.size
    return {"port": output.get("port"), "path": path, "width": width, "height": height, "frames": 1}


def _lora_fact(lora: dict[str, Any]) -> dict[str, Any]:
    """A LoRA as a PNG's parameters say it: its name, where it is from, its
    weight."""
    fact = {"name": _lora_name(lora), "model": lora.get("model"), "weight": lora.get("weight")}
    for key in ("revision", "weightName"):
        if lora.get(key):
            fact[key] = lora[key]
    return fact


class _Download:
    """A download process of the host's, ended once, with its partial files:
    by its worker (done, cancelled or failed), or by the host's own end
    (``_end_downloads``), whichever comes first. A host that ends leaves no
    download to be killed with its process group, which would leave the
    partial file of each file in progress for good (the hub never reuses
    one's name)."""

    def __init__(self, proc: subprocess.Popen[bytes], cache: str) -> None:
        self.proc = proc
        self.cache = cache
        self._lock = threading.Lock()
        self._ended = False
        with _DOWNLOADS_GUARD:
            _DOWNLOADS.add(self)
        if _DOWNLOADS_ENDING.is_set():
            # The host began to end after its look at the downloads.
            self.end(DOWNLOAD_END_S)

    def end(self, timeout: float) -> None:
        """Kill the process if it runs, and remove its partial files; wait
        no longer than ``timeout`` for an end under way on another thread."""
        if not self._lock.acquire(timeout=max(0.0, timeout)):
            return
        try:
            if not self._ended:
                self._ended = True
                _stop_download(self.proc, timeout, self.cache)
        finally:
            self._lock.release()
            with _DOWNLOADS_GUARD:
                _DOWNLOADS.discard(self)


_DOWNLOADS: set[_Download] = set()
_DOWNLOADS_GUARD = threading.Lock()
_DOWNLOADS_ENDING = threading.Event()


def _stop_download(proc: subprocess.Popen[bytes], timeout: float, cache: str) -> None:
    """Stop a download process that runs, remove its partial files in
    ``cache``, and kill it. It is stopped (SIGSTOP) before its descriptors
    are read, so that it opens no file between the read and the kill: a
    dead process has no descriptors to read. The files go before the kill,
    while the process is stopped: a host killed between its kill of the
    download and the removal would leave them, and no one could read them
    from the dead process."""
    if proc.poll() is not None:
        return
    stop = getattr(signal, "SIGSTOP", None)
    # A download that has not asked to be continued by the host's end, which
    # it does before it opens a file, is killed without a stop: a host that
    # died in the stop would leave it stopped for good.
    try:
        files = None
        if stop is not None and _continued_at_the_hosts_end(proc.pid):
            try:
                os.kill(proc.pid, stop)
            except OSError:
                pass
            else:
                deadline = time.monotonic() + min(STOPPED_WAIT_S, max(0.0, timeout))
                _wait_stopped(proc.pid, max(0.0, deadline - time.monotonic()))
                if _DARWIN:
                    # Stopped, by its state: read until its files settle.
                    files = _settled_open_files(proc.pid, deadline)
        _remove(_partials(proc.pid, cache, files))
    finally:
        # Whatever the read raised, the download is killed: a stopped one
        # left alive would hold its partial files and its memory.
        proc.kill()
    try:
        proc.wait(timeout=max(0.1, timeout))
    except subprocess.TimeoutExpired:
        # Killed and not yet gone (a write the kernel finishes first): it
        # writes nothing more.
        pass


def _wait_stopped(pid: int, timeout: float) -> None:
    """Wait until process ``pid`` is stopped or gone, ``timeout`` at most: a
    SIGSTOP stops each thread of a process when it next leaves the kernel,
    not when ``kill`` returns, and a file one opens before then is one to
    remove. On Linux every thread is waited for (``_every_task_stopped``):
    ``/proc/<pid>/stat`` is the first thread's state only, and a download
    is many threads. On macOS the state says stopped before that, and the
    files are read until they settle (``_settled_open_files``)."""
    deadline = time.monotonic() + timeout
    while _DARWIN:
        if _darwin_state(pid) in (b"", b"T", b"Z") or time.monotonic() >= deadline:
            return
        time.sleep(0.001)
    while not _every_task_stopped(pid) and time.monotonic() < deadline:
        time.sleep(0.001)


def _every_task_stopped(pid: int) -> bool:
    """On Linux, whether every thread (``/proc/<pid>/task``) of process
    ``pid`` is stopped or dead, or the process is gone. The list is read
    anew at each call, so a thread started meanwhile is counted, and a
    thread that ended is not."""
    try:
        tasks = os.listdir(f"/proc/{pid}/task")
    except OSError:
        return True
    for task in tasks:
        try:
            with open(f"/proc/{pid}/task/{task}/stat", "rb") as stat:
                # The state follows the command's name, which is in brackets.
                state = stat.read().rpartition(b")")[2].split()[0]
        except (OSError, IndexError):
            continue
        if state not in (b"T", b"t", b"Z", b"X"):
            return False
    return True


def _end_downloads() -> None:
    """End every download of the host, within ``DOWNLOAD_END_S`` in all: the
    host is ending, by the end of its stdin or its parent gone."""
    _DOWNLOADS_ENDING.set()
    deadline = time.monotonic() + DOWNLOAD_END_S
    with _DOWNLOADS_GUARD:
        running = list(_DOWNLOADS)
    for download in running:
        download.end(deadline - time.monotonic())


def _continued_by_the_hosts_end() -> None:
    """Have Linux send this process SIGCONT when its host ends (prctl
    ``PR_SET_PDEATHSIG``). A host that dies between its SIGSTOP of a
    download and its kill (``_stop_download``) would leave the download
    stopped for good, its partial file open, and unable to run its watch:
    continued, the watch sees the host gone, removes the partial files and
    ends the process. The signal is sent when the thread that started the
    process ends: the host's thread of the download, which waits for it and
    ends it before it returns, or with the whole host. To a process that
    runs, SIGCONT does nothing. A host already gone when this asks is seen
    by the look that follows (``_end_if_gone``). Once asked, the process
    takes the name ``DOWNLOAD_NAME``: the host stops only a download that
    has it, so that none is left stopped before it asked."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
        if prctl(_PR_SET_PDEATHSIG, signal.SIGCONT, 0, 0, 0) == 0:
            prctl(_PR_SET_NAME, DOWNLOAD_NAME.encode(), 0, 0, 0)
    except (OSError, AttributeError):
        pass


#: Linux's prctl options: the signal a process gets when its parent ends,
#: and the process's name.
_PR_SET_PDEATHSIG = 1
_PR_SET_NAME = 15
#: The name of a download process that its host's end continues.
DOWNLOAD_NAME = "wfpy-download"


def _continued_at_the_hosts_end(pid: int) -> bool:
    """Whether download ``pid`` has asked to be continued by its host's end
    (``_continued_by_the_hosts_end``): its name says so. On macOS, where no
    process can ask that, every download is stopped before its files are
    read: a host killed outright between its stop of a download and its
    kill leaves the download stopped (a limit the proposal states)."""
    if _DARWIN:
        return _libproc() is not None
    try:
        with open(f"/proc/{pid}/comm", "rb") as comm:
            return comm.read().strip() == DOWNLOAD_NAME.encode()
    except OSError:
        return False


def _download_main(host: int) -> None:
    """A download process (``DiffusersEngine._download``): reads its request
    on stdin, downloads into the Hugging Face cache, and writes one JSON line,
    its answer, on the stdout it was given. What a library prints goes to its
    stderr, the host's. It ends with its host, pid ``host``: its parent is
    watched, as a host watches wfpy. The host gives its pid rather than this
    reading it, since a host that died before this read it would leave the
    parent this read (a subreaper, or init) and nothing to see change."""
    _continued_by_the_hosts_end()
    parent = host
    answer_fd = os.dup(1)
    os.dup2(2, 1)
    # The cache the download writes in, once the hub is imported: until
    # then it has opened no partial file.
    caches: list[str] = []

    def remove_own() -> None:
        for cache in caches:
            _remove(_partials(os.getpid(), cache))

    _AT_END.append(remove_own)
    _end_if_gone(parent, None, "the model host")
    threading.Thread(
        target=_watch_parent, args=(parent, None, "the model host"), name="parent", daemon=True
    ).start()
    try:
        request = json.loads(sys.stdin.read() or "{}")
        diffusers = importlib.import_module("diffusers")
        caches.append(_hub_cache())
        token_env = request.get("tokenEnv")
        # No token unless the table names the variable that holds one.
        token = os.environ.get(str(token_env)) if token_env else False
        if request.get("kind") == "lora":
            # A LoRA: its one file, or the .safetensors files at the top of
            # its repository, which the engine chooses among.
            hub = importlib.import_module("huggingface_hub")
            revision = request.get("revision") or None
            if request.get("weightName"):
                path = hub.hf_hub_download(
                    str(request.get("model")),
                    str(request["weightName"]),
                    revision=revision,
                    token=token,
                )
            else:
                path = hub.snapshot_download(
                    str(request.get("model")), revision=revision, token=token, **_LORA_PATTERNS
                )
        else:
            path = diffusers.DiffusionPipeline.download(
                str(request.get("model")), **_hub_kwargs(request, token=token)
            )
        answer: dict[str, Any] = {"ok": True, "path": str(path)}
    except BaseException as exc:  # noqa: BLE001 - said to the host, whatever it is
        traceback.print_exc()
        code, message = _download_failure(exc)
        if len(message) > MAX_ERROR_CHARS:
            half = MAX_ERROR_CHARS // 2
            message = message[:half] + " [cut] " + message[-half:]
        answer = {"ok": False, "code": code, "message": message}
    with os.fdopen(answer_fd, "w", encoding="utf-8") as out:
        out.write(json.dumps(answer) + "\n")
    sys.stderr.flush()
    os._exit(0)


ENGINES: dict[str, Engine] = {"fake": FakeEngine(), "diffusers": DiffusersEngine()}


# ── The host ─────────────────────────────────────────────────────────────


class Host:
    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self._write_lock = threading.Lock()
        self._guard = threading.Lock()
        self._loaded: dict[str, Loaded] = {}
        #: Woken when a model's use, load or release changes: what a load
        #: that waits for room, or for its turn, waits on.
        self._changed = threading.Condition(self._guard)
        #: A model released, by its key: its name, by what, and when.
        self._released: dict[str, tuple[str, str, float]] = {}
        #: What the host knows of each model it has loaded, by key, kept
        #: when the model is released: its name, the weights it put on the
        #: device (its LoRAs' included), its largest generation, its load's
        #: time. A load and the run's estimate are checked against them.
        self._figures: dict[str, dict[str, Any]] = {}
        #: The loads under way that have their room, by key: their weights on
        #: the device, their largest generation, their residency, their name.
        self._loading: dict[str, tuple[int, int, str, str]] = {}
        #: The models being released, by instance (``Loaded.release_tag``),
        #: with their key and weights: they hold the device until their
        #: release ends, a reload of the same model's beside them.
        self._releasing: dict[str, tuple[str, int]] = {}
        self._release_seq = 0
        #: The loads that wait for room, first come first served.
        self._queue: list[_Waiter] = []
        #: What uses the device now (a load that has its room, a release, a
        #: generation), and a count of every such start: a generation's
        #: figure is kept only when nothing else used the device while it
        #: ran (``_device_begin``, ``_device_end``).
        self._device_active = 0
        self._device_seq = 0
        self.reserved_s = float(os.environ.get("WFPY_MODEL_HOST_RESERVED_S") or RESERVED_S)
        self._load_locks: dict[str, threading.Lock] = {}
        self._requests: dict[Any, Request] = {}
        # A cancel can be read before the request it names has started.
        self._early_cancels: collections.OrderedDict[Any, None] = collections.OrderedDict()
        self._slots = threading.Semaphore(1)
        self.max_concurrent = 1
        self.name = ""
        self.device = "auto"
        # The diffusers engine's settings of the host's table: PyTorch's CPU
        # threads, and the memory budget of a load (The pool in the host).
        self.threads: int | None = None
        self.memory_mb: float | None = None
        self.headroom_mb: float = 2048.0

    # Writing ------------------------------------------------------------

    def send(self, message: dict[str, Any]) -> None:
        # The id first: a line wfpy cannot read whole still names its request.
        line = json.dumps({"id": message.get("id"), **message}, default=str)
        if len(line) > MAX_LINE_BYTES:  # ASCII: json.dumps escapes the rest
            if "event" in message:
                sys.stderr.write(f"model host: an event of {len(line)} bytes was not sent\n")
                return
            line = json.dumps(
                {
                    "id": message.get("id"),
                    "ok": False,
                    "error": {
                        "code": "failed",
                        "message": f"the host's reply was {len(line):,} bytes, more than "
                        f"the {MAX_LINE_BYTES:,} a line of the protocol may have",
                    },
                }
            )
        with self._write_lock:
            try:
                self._out.write(line + "\n")
                self._out.flush()
            except (BrokenPipeError, ValueError, OSError):
                # wfpy is gone: the main thread reads the end of stdin and exits.
                pass

    def reply(self, rid: Any, **fields: Any) -> None:
        self.send({"id": rid, "ok": True, **fields})

    def fail(self, rid: Any, code: str, message: str, lora: str | None = None) -> None:
        if len(message) > MAX_ERROR_CHARS:
            half = MAX_ERROR_CHARS // 2
            message = message[:half] + " [cut] " + message[-half:]
        error: dict[str, Any] = {"code": code, "message": message}
        if lora is not None:
            error["lora"] = lora
        self.send({"id": rid, "ok": False, "error": error})

    # Reading ------------------------------------------------------------

    def serve(self, lines: IO[bytes]) -> None:
        while True:
            raw = lines.readline()
            if not raw:
                return
            if not raw.endswith(b"\n"):
                # The end of stdin cut it: wfpy is gone mid-line, and half a
                # request is not one to run.
                sys.stderr.write("model host: a request cut by the end of stdin was not run\n")
                return
            try:
                self.handle(raw)
            except Exception as exc:  # noqa: BLE001 - one message never ends the host
                traceback.print_exc()
                self.fail(None, "bad-request", f"{type(exc).__name__}: {exc}")

    def handle(self, raw: bytes) -> None:
        try:
            message = json.loads(raw.decode("utf-8"))
        except ValueError as exc:
            self.fail(None, "bad-request", f"a request that is not JSON: {exc}")
            return
        if not isinstance(message, dict):
            self.fail(None, "bad-request", "a request that is not a JSON object")
            return
        rid = message.get("id")
        op = message.get("op")
        if not _is_id(rid):
            self.fail(None, "bad-request", f"a request's id is an integer or a string, not {rid!r}")
            return
        if op == "hello":
            self.hello(rid, message)
        elif op == "cancel":
            target = message.get("target")
            if not _is_id(target):
                self.fail(rid, "bad-request", f"a cancel's target is a request id, not {target!r}")
                return
            self.cancel(target)
            self.reply(rid)
        elif op in ("load", "generate", "release", "pull", "estimate"):
            worker = threading.Thread(
                target=self.run,
                args=(op, rid, message),
                name=f"wfpy-host-{op}-{rid}",
                daemon=True,
            )
            worker.start()
        else:
            self.fail(rid, "bad-request", f"no request {op!r}")

    def run(self, op: str, rid: Any, message: dict[str, Any]) -> None:
        try:
            if op == "load":
                result = self.load(rid, message)
            elif op == "generate":
                result = self.generate(rid, message)
            elif op == "pull":
                result = self.pull(rid, message)
            elif op == "estimate":
                result = self.estimate(message)
            else:
                result = self.release(message)
            self.reply(rid, **result)
        except HostError as exc:
            self.fail(rid, exc.code, exc.message, exc.lora)
        except Cancelled:
            self.fail(rid, "cancelled", "the request was cancelled")
        except Exception as exc:  # noqa: BLE001 - the host answers, it does not die
            traceback.print_exc()
            self.fail(rid, "failed", f"{type(exc).__name__}: {exc}")

    # Requests -----------------------------------------------------------

    def hello(self, rid: Any, message: dict[str, Any]) -> None:
        if message.get("protocol") != PROTOCOL:
            self.fail(
                rid,
                "bad-request",
                f"protocol {message.get('protocol')!r}; this host speaks {PROTOCOL}",
            )
            return
        slots = message.get("maxConcurrent", 1)
        if isinstance(slots, bool) or not isinstance(slots, int) or slots < 1:
            self.fail(rid, "bad-request", f"maxConcurrent is a count of 1 or more, not {slots!r}")
            return
        threads = message.get("threads")
        if threads is not None and (
            isinstance(threads, bool) or not isinstance(threads, int) or threads < 1
        ):
            self.fail(rid, "bad-request", f"threads is a count of 1 or more, not {threads!r}")
            return
        memory = message.get("memoryMb")
        headroom = message.get("headroomMb", 2048)
        for field, value, lowest in (("memoryMb", memory, 1), ("headroomMb", headroom, 0)):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, (int, float)) or value < lowest
            ):
                self.fail(
                    rid, "bad-request", f"{field} is a number of {lowest} or more, not {value!r}"
                )
                return
        self.name = str(message.get("host") or "")
        self.device = str(message.get("device") or "auto")
        self._slots = threading.Semaphore(slots)
        self.max_concurrent = slots
        self.threads = threads
        self.memory_mb = memory
        self.headroom_mb = float(2048 if headroom is None else headroom)
        version = ".".join(str(part) for part in sys.version_info[:3])
        self.reply(
            rid, python=version, pid=os.getpid(), protocol=PROTOCOL, executable=sys.executable
        )

    def cancel(self, target: Any) -> None:
        with self._guard:
            request = self._requests.get(target)
            if request is None:
                self._early_cancels[target] = None
                while len(self._early_cancels) > _EARLY_CANCELS:
                    self._early_cancels.popitem(last=False)
        if request is not None:
            request.cancelled.set()

    def _begin(self, rid: Any, label: str, what: str) -> Request:
        """Register request ``rid``, which a cancel can then mark; one read
        before it is kept for it."""
        request = Request(rid, label)
        with self._guard:
            if rid in self._requests:
                raise HostError("bad-request", f"a {what} with id {rid!r} is in flight")
            self._requests[rid] = request
            if rid in self._early_cancels:
                del self._early_cancels[rid]
                request.cancelled.set()
        return request

    def _end(self, rid: Any) -> None:
        with self._guard:
            self._requests.pop(rid, None)

    def loaded_entries(self) -> list[Loaded]:
        with self._guard:
            return list(self._loaded.values())

    def load(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        engine = ENGINES.get(str(message.get("engine") or ""))
        if engine is None:
            raise HostError("bad-request", f"no engine {message.get('engine')!r}")
        residency = str(message.get("residency") or "auto")
        if residency not in RESIDENCIES:
            raise HostError(
                "bad-request", f"residency {residency!r} is none of {', '.join(RESIDENCIES)}"
            )
        token = str(message.get("firing") or "")
        # A cancel stops the load before its download or in it, and not in
        # the library's load, which offers no point at which to stop.
        request = self._begin(rid, str(message.get("name") or key), "load")
        job = Job(self, request, message)
        try:
            # A load of a model that is loaded answers at once, unless one of
            # its LoRAs is not where the generation will read it (it may
            # download), or a load that waits for room waits on the model.
            loras = bool(message.get("loras"))
            kept = self._loaded_for(job, key, residency, token)
            if kept is not None and not (loras and engine.loras_missing(message, self)):
                return {"loadMs": 0, "engine": engine.name}
            with self._guard:
                lock = self._load_locks.setdefault(key, threading.Lock())
            # Two agents that name one model and fire at once load it once:
            # the second waits on the first's load, not on every other
            # model's, and stops waiting when cancelled.
            self._acquire_load_lock(job, key, lock)
            was: tuple[str, str, float] | None = None
            try:
                with self._guard:
                    loaded = self._loaded.get(key)
                    if loaded is not None:
                        self._keep(loaded, residency, token)
                if loaded is None:
                    if request.cancelled.is_set():
                        raise Cancelled()
                    started = time.monotonic()
                    name = str(message.get("name") or message.get("model") or key)
                    model = None
                    try:
                        model = engine.load(message, job)
                        # Its own time: not the time it waited for room.
                        load_ms = int((time.monotonic() - started - job.waited_s) * 1000)
                    finally:
                        # One hold of the guard: its room, held from its check
                        # to its end, becomes a loaded model's, or is given
                        # back; a load woken between the two would count it
                        # twice or not at all.
                        with self._guard:
                            self._end_loading(key)
                            if model is not None:
                                entry = Loaded(key, engine, model, load_ms, name, residency)
                                known = self._figures.get(key) or {}
                                if known.get("callMb") is not None and entry.call_mb() is None:
                                    # A model loaded again takes the largest
                                    # generation it had: a load's check
                                    # counts it.
                                    try:
                                        model.call_mb = int(known["callMb"])
                                    except AttributeError:
                                        pass
                                self._loaded[key] = entry
                                was = self._released.pop(key, None)
                                self._keep(entry, residency, token)
                                self._note_figures(entry)
                            self._changed.notify_all()
                if loras:
                    # The LoRAs' files, after the model's: the model stays
                    # loaded when one of them is not there.
                    engine.fetch_loras(message, Job(self, request, message))
            finally:
                lock.release()
        finally:
            self._end(rid)
        if loaded is not None:
            return {"loadMs": 0, "engine": engine.name}
        reply: dict[str, Any] = {"loadMs": max(1, load_ms), "engine": engine.name}
        describe = getattr(engine, "describe", None)
        if describe is not None:
            reply.update(describe(model))
        if job.released:
            reply["madeRoom"] = job.released
        if job.waited_s >= 0.001:
            reply["roomWaitMs"] = int(job.waited_s * 1000)
        if was is not None:
            reply["reload"] = {"why": was[1], "agoS": int(time.monotonic() - was[2])}
        return reply

    def _acquire_load_lock(self, job: Job, key: str, lock: Any) -> None:
        """Take the load lock of ``key``, saying what the load waits for:
        ``loading`` once the load starts, or once it joins another load of
        the model that has started (wfpy's ``load_timeout_s`` counts from
        there); ``waiting`` for room while that other load waits for room
        (``wait_timeout_s``), so that no load's own limit is spent on
        another's wait."""
        said = ""
        while not lock.acquire(timeout=0 if not said else _POLL_S):
            with self._guard:
                ahead = next((w for w in self._queue if w.key == key), None)
            now = "waiting" if ahead is not None else "loading"
            if now != said:
                if now == "waiting":
                    assert ahead is not None
                    job.send(
                        "waiting",
                        **{"for": "room", "holders": [_holder(ahead.name, "same-model-load")]},
                    )
                else:
                    job.send("loading")
                said = now
            if job.cancel.cancelled.is_set():
                raise Cancelled()
        if said != "loading":
            job.send("loading")

    def _end_loading(self, key: str) -> None:
        """Under the guard: a load that had its room has ended."""
        if self._loading.pop(key, None) is not None:
            self._device_active -= 1

    def _device_begin(self) -> tuple[int, bool]:
        """Under the guard: a generation starts on the device; its mark."""
        others = self._device_active > 0
        self._device_active += 1
        self._device_seq += 1
        return self._device_seq, others

    def _device_end(self, mark: tuple[int, bool]) -> bool:
        """Under the guard: a generation of ``mark`` has ended; whether
        anything else used the device while it ran (a load, a release,
        another generation), which makes its figure another's too."""
        self._device_active -= 1
        seq, others = mark
        return others or self._device_seq != seq

    def _loaded_for(self, job: Job, key: str, residency: str, token: str) -> Loaded | None:
        """The model of ``key`` if it is loaded, kept for the firing of
        ``token``; None if it is not. A load that waits for room waits on it
        first: a firing that comes after that load gets the model after it,
        or loads it again, so that each of two models that do not fit
        together gets its turn."""
        # No ``loading`` after the wait: the load that follows says it once
        # its own load starts (``_acquire_load_lock``), and a model kept is
        # the reply.
        said = False
        while True:
            with self._guard:
                self._expire()
                loaded = self._loaded.get(key)
                if loaded is None:
                    return None
                first = self._wanted_by(key)
                if first is None:
                    self._keep(loaded, residency, token)
                    return loaded
            if not said:
                job.send("waiting", **{"for": "room", "holders": [_holder(first, "turn")]})
                said = True
            with self._guard:
                self._changed.wait(_POLL_S)
            if job.cancel.cancelled.is_set():
                raise Cancelled()

    def _keep(self, loaded: Loaded, residency: str, token: str) -> None:
        """Under the guard: the residency a load asks for (``run`` stays
        once any load has asked for it), and the model kept for the firing
        of ``token`` until its generation comes, ``RESERVED_S`` at most."""
        loaded.residency = "run" if "run" in (residency, loaded.residency) else residency
        if token:
            loaded.reserved[token] = time.monotonic() + self.reserved_s
            loaded.lapsed = False
            if loaded.residency == "firing":
                # Released at the hold's end if its generation never comes.
                timer = threading.Timer(self.reserved_s + _POLL_S, self._reap)
                timer.daemon = True
                timer.start()

    def _expire(self) -> None:
        """Under the guard: drop the firings whose generation did not come."""
        now = time.monotonic()
        for entry in self._loaded.values():
            for token, deadline in list(entry.reserved.items()):
                if deadline <= now:
                    del entry.reserved[token]
                    entry.lapsed = True

    def _reap(self) -> None:
        """Release each model of residency ``firing`` whose hold lapsed with
        no generation of it, as its firing's end would have."""
        with self._guard:
            self._expire()
            gone = [
                entry
                for entry in self._loaded.values()
                if entry.residency == "firing" and entry.lapsed and not self._busy(entry)
            ]
            for entry in gone:
                self._take_out(entry, 'after its firing\'s hold lapsed (residency = "firing")')
        for entry in gone:
            try:
                self._release_now(entry)
            except Exception:  # noqa: BLE001 - a timer's thread: said, and the host goes on
                traceback.print_exc()

    def _busy(self, loaded: Loaded) -> bool:
        """Under the guard: whether a generation of the model is in flight or
        waiting, or a firing a load answered has not sent its generation."""
        return loaded.active > 0 or bool(loaded.reserved)

    def _wanted_by(self, key: str) -> str | None:
        """Under the guard: the name of the first load that waits for the
        room model ``key`` holds, or None."""
        for waiter in self._queue:
            if key in waiter.wants:
                return waiter.name
        return None

    def _note_figures(self, loaded: Loaded) -> None:
        """Under the guard: keep what is known of a model, for its next load
        and the run's estimate, once it is released."""
        known = self._figures.setdefault(loaded.key, {})
        known["name"] = loaded.name
        known["weightsMb"] = loaded.weights_mb()
        call = loaded.call_mb()
        if call is not None:
            known["callMb"] = max(int(known.get("callMb") or 0), call)
        if loaded.overlapped:
            known["overlapped"] = True
        if loaded.load_ms:
            known["loadMs"] = loaded.load_ms

    # The room ---------------------------------------------------------------

    def _capacity(self, torch: Any, device: str) -> tuple[int | None, str]:
        """Under the guard: the memory the host's models may take together,
        and what it is read from. With ``memory_mb``, that budget. Without
        it, on CUDA: the device's free memory and all that PyTorch in the
        host holds (the loaded models, a load under way, a generation, the
        cache), less the headroom: a figure that what the host does moves
        not, only another process on the device. None where the device
        gives no figures (a CPU, an MPS device): then nothing is checked."""
        if self.memory_mb is not None:
            budget = int(self.memory_mb)
            return budget, f"memory_mb = {budget:,}"
        if torch is None or not device.startswith("cuda"):
            return None, ""
        free, _total = torch.cuda.mem_get_info(device)
        held = int(torch.cuda.memory_reserved(device))
        unused = max(0, held - int(torch.cuda.memory_allocated(device)))
        room = int((free + held) // _MIB) - int(self.headroom_mb)
        holds = (
            f"{held // _MIB:,} MB PyTorch in the host holds (its models' included)"
            if held > unused
            else f"{unused // _MIB:,} MB the host's PyTorch holds unused"
        )
        said = (
            f"{int(free // _MIB):,} MB free on the device, and {holds}, less headroom_mb = "
            f"{int(self.headroom_mb):,}"
        )
        return room, said

    def _held(self, without: str = "") -> list[tuple[str, int, int]]:
        """Under the guard: what the host's models hold or will hold, each by
        key with its weights and largest generation: the loaded ones, the
        loads that have their room, and those being released, each of these
        by its release's tag and counted whatever ``without`` says (a model
        taken out of the pool keeps its weights on the device until its
        release ends, beside a load of the same model)."""
        held = [
            (entry.key, entry.weights_mb(), entry.call_mb() or 0)
            for entry in self._loaded.values()
            if entry.key != without
        ]
        held += [(key, w, c) for key, (w, c, _r, _n) in self._loading.items() if key != without]
        held += [(tag, w, 0) for tag, (_key, w) in self._releasing.items()]
        return held

    def _lowers(self, held: list[tuple[str, int, int]], key: str) -> bool:
        """Whether the release of model ``key`` lowers what ``held`` needs: a
        model with no weights on the device (an offload) whose generation is
        not among the largest counted frees nothing by its release."""
        return self._need([item for item in held if item[0] != key]) < self._need(held)

    def _takes_room_beside(self, held: list[tuple[str, int, int]], key: str) -> bool:
        """Whether a model of ``held`` other than ``key`` takes room on the
        device: one whose release would lower what ``held`` needs (its
        weights there, a release under way, or a generation among the
        largest counted). An offloaded model, with no weights on the device
        and no generation measured, takes none."""
        return any(k != key and self._lowers(held, k) for k, _w, _c in held)

    def _need(self, held: list[tuple[str, int, int]]) -> int:
        """The memory a set of models takes together: their weights, and the
        largest generations of them, one for each generation
        ``max_concurrent`` lets run at once."""
        calls = sorted((call for _k, _w, call in held), reverse=True)[: self.max_concurrent]
        return sum(w for _k, w, _c in held) + sum(calls)

    def make_room(
        self,
        job: Job | None,
        weights_mb: int,
        *,
        torch: Any = None,
        device: str = "",
        owner: Any = None,
        what: str = "",
        advice: str = "",
    ) -> None:
        """Make room for a load of ``weights_mb`` (``job``'s), or for a LoRA
        of that size put into the loaded model ``owner``, or refuse it
        (``no-memory``). It fits when the models that would then be loaded,
        their weights and their largest generations (``_need``), fit in the
        host's room (``_capacity``). When it does not, an idle model whose
        residency is not ``run`` is released, the least recently used first,
        until it fits. A model in use (a generation of it in flight or
        waiting, or a firing a load answered) is never released: a load
        waits for it, first come first served, under a ``waiting`` event
        whose limit is wfpy's ``wait_timeout_s``, and is refused at once when
        even the release of every model that may be released would not make
        it fit. A LoRA's load, inside a generation, waits for nothing."""
        if job is not None:
            key = str(job.request.get("key") or "")
            name = str(job.request.get("name") or job.request.get("model") or key)
            residency = str(job.request.get("residency") or "auto")
        else:
            with self._guard:
                entry = next((e for e in self._loaded.values() if e.model is owner), None)
            if entry is None:
                return
            key, name, residency = entry.key, entry.name, entry.residency
        waiter = _Waiter(key, name) if job is not None else None
        said = False
        try:
            if waiter is not None:
                with self._guard:
                    self._queue.append(waiter)
            while True:
                victim: Loaded | None = None
                holders: list[dict[str, str]] = []
                with self._guard:
                    self._expire()
                    first = waiter is None or self._queue[0] is waiter
                    if first:
                        capacity, have = self._capacity(torch, device)
                        if capacity is None:
                            if job is not None:
                                self._start_loading(key, weights_mb, 0, residency, name)
                            return
                        known = self._figures.get(key) or {}
                        call = int(known.get("callMb") or 0)
                        if owner is not None:
                            held = [
                                (k, w + weights_mb if k == key else w, c)
                                for k, w, c in self._held()
                            ]
                        else:
                            held = [*self._held(without=key), (key, weights_mb, call)]
                        need = self._need(held)
                        # Its own largest generation makes room, and never
                        # refuses a load: a model that was loaded under this
                        # budget loads again into an empty host.
                        own = [(k, w, 0 if k == key else c) for k, w, c in held]
                        movable = [
                            e
                            for e in self._loaded.values()
                            if e.key != key and e.residency != "run"
                        ]
                        idle = sorted(
                            (e for e in movable if not self._busy(e) and self._lowers(held, e.key)),
                            key=lambda e: e.last_used,
                        )
                        busy = [_holder(e.name, "in-use") for e in movable if self._busy(e)]
                        busy += [
                            _holder(n, "loading")
                            for k, (_w, _c, r, n) in self._loading.items()
                            if k != key and r != "run"
                        ]
                        coming = [
                            _holder(self._figure_name(k), "releasing")
                            for k, _w in self._releasing.values()
                        ]
                        gone = (
                            {e.key for e in movable}
                            | {k for k, (_w, _c, r, _n) in self._loading.items() if r != "run"}
                            | set(self._releasing)
                        )
                        # What would be left with every other model that may
                        # go gone. The model's own generation is left out
                        # only where nothing else takes room: beside a model
                        # that stays and takes room, it is counted as any
                        # other. A model that takes none (an offloaded one,
                        # its weights off the device and its generation not
                        # measured) leaves the model alone.
                        kept = [item for item in held if item[0] not in gone]
                        rest = self._need(
                            kept
                            if self._takes_room_beside(kept, key)
                            else [(k, w, 0 if k == key else c) for k, w, c in kept]
                        )
                        alone = not self._takes_room_beside(held, key)
                        if need <= capacity or (alone and self._need(own) <= capacity):
                            if job is not None:
                                self._start_loading(key, weights_mb, call, residency, name)
                            return
                        if rest > capacity or not (idle or ((busy or coming) and waiter)):
                            raise HostError(
                                "no-memory",
                                self._no_room(
                                    job,
                                    name,
                                    key,
                                    weights_mb,
                                    # Alone, the model's own generation was
                                    # not what refused it: its weights were.
                                    self._need(own) if alone else need,
                                    capacity,
                                    have,
                                    own if alone else held,
                                    rest,
                                    [h["name"] for h in busy],
                                    device,
                                    what,
                                    advice,
                                ),
                            )
                        if idle:
                            victim = idle[0]
                            self._take_out(victim, f"to make room for '{name}'")
                        elif waiter is not None:
                            waiter.wants = {e.key for e in movable if self._busy(e)} | {
                                k for k in self._loading if k != key
                            }
                            holders = busy + coming
                    else:
                        holders = [_holder(self._queue[0].name, "turn")]
                if victim is not None:
                    made = self._release_now(victim)
                    if job is not None:
                        job.released.append(made)
                    continue
                if job is not None and not said:
                    job.send("waiting", **{"for": "room", "holders": holders})
                    said = True
                began = time.monotonic()
                with self._guard:
                    self._changed.wait(_POLL_S)
                if job is not None:
                    job.waited_s += time.monotonic() - began
                    if job.cancel.cancelled.is_set():
                        raise Cancelled()
        finally:
            if waiter is not None:
                with self._guard:
                    self._queue.remove(waiter)
                    self._changed.notify_all()
            if said and job is not None:
                job.send("loading")

    def _start_loading(
        self, key: str, weights_mb: int, call: int, residency: str, name: str
    ) -> None:
        """Under the guard: a load has its room, and uses the device from
        here to its end (``_end_loading``)."""
        self._loading[key] = (weights_mb, call, residency, name)
        self._device_active += 1
        self._device_seq += 1

    def _figure_name(self, key: str) -> str:
        """Under the guard: a model's name, from what the host keeps of it."""
        return str((self._figures.get(key) or {}).get("name") or key)

    def _no_room(
        self,
        job: Job | None,
        name: str,
        key: str,
        weights_mb: int,
        need: int,
        capacity: int,
        have: str,
        held: list[tuple[str, int, int]],
        rest: int,
        busy: list[str],
        device: str,
        what: str,
        advice: str,
    ) -> str:
        """Under the guard: the message of a load the host cannot make room
        for: the figures, what was released for it and what was not."""
        others = [item for item in held if item[0] != key]
        # The weights of the models loaded or loading, and apart those of
        # the models being released (``_held`` names them by their tag).
        releasing = sum(w for k, w, _c in others if k in self._releasing)
        weights = sum(w for _k, w, _c in others) - releasing
        calls = need - sum(w for _k, w, _c in held)
        loaded = list(self._loaded.values())
        mc = self.max_concurrent
        counted = sorted(((c, k) for k, _w, c in held), reverse=True)[:mc]
        if any(k == key and c > 0 for c, k in counted):
            # The model's own generation, measured before: counted because
            # another model that takes room stays beside it.
            largest = (
                f"the largest generation of {name!r} itself (measured before)"
                if mc == 1
                else f"the {mc} largest generations (max_concurrent = {mc}), "
                f"{name!r}'s own among them (measured before)"
            )
        else:
            largest = (
                "the largest generation of a loaded model"
                if mc == 1
                else f"the {mc} largest generations of loaded models (max_concurrent = {mc})"
            )
        being = (
            "a model" if sum(1 for k, _w, _c in others if k in self._releasing) == 1 else "models"
        )
        spare = max(capacity - weights - releasing - calls, 0)
        if self.memory_mb is not None:
            parts = [f"the {weights:,} MB of weights loaded"] if weights or not releasing else []
            if releasing:
                parts.append(f"the {releasing:,} MB of weights of {being} being released")
            if calls:
                parts.append(f"the {calls:,} MB of {largest}")
            listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
            figures = f"{spare:,} MB are left of {have}" + (
                f" once {listed} are counted"
                if weights or releasing or calls
                else ", with no weights of another model on the device"
                if others
                else ", with nothing loaded"
            )
        else:
            figures = (
                f"{spare:,} MB are free after the headroom: {have}"
                + (f", less the {weights:,} MB of weights loaded" if weights else "")
                + (
                    f", less the {releasing:,} MB of weights of {being} being released"
                    if releasing
                    else ""
                )
                + (f", and less the {calls:,} MB of {largest}" if calls else "")
            )
        text = (
            # An engine that reads no device (the fake one) names none.
            f"host '{self.name}'{f' ({device})' if device else ''}: "
            f"{what or f'loading {name!r}'} needs about {weights_mb:,} MB of weights, and "
            f"{figures}."
        )
        text += f" Loaded: {_loaded_listing(loaded)}."
        if job is not None and job.released:
            text += (
                " Released to make room: "
                + ", ".join(
                    f"{made['name']} ({made['weightsMb']:,} MB of weights)" for made in job.released
                )
                + "."
            )
        kept = [e.name for e in self._loaded.values() if e.key != key and e.residency == "run"]
        kept += [
            f"{n} (loading)"
            for k, (_w, _c, r, n) in self._loading.items()
            if k != key and r == "run"
        ]
        if rest > capacity and kept:
            text += (
                f' Kept for the run (residency = "run", which no load releases): {", ".join(kept)}.'
            )
        elif rest > capacity and others:
            text += (
                f" It would not fit with every other model released: {rest:,} MB in {capacity:,}."
            )
        if busy and job is None:
            text += f" In use, and not waited for inside a generation: {', '.join(busy)}."
        text += " " + (
            advice
            or f"Name another host for '{name}' in [models.{name}] host =, or give the host "
            "more memory."
        )
        return text

    def _take_out(self, loaded: Loaded, why: str) -> None:
        """Under the guard: take an idle model out of the pool to release it
        (``_release_now``); its weights hold the device until then."""
        if self._loaded.get(loaded.key) is loaded:
            del self._loaded[loaded.key]
        loaded.released = True
        loaded.why = why
        self._released[loaded.key] = (loaded.name, why, time.monotonic())
        if not loaded.release_tag:
            self._release_seq += 1
            loaded.release_tag = f"releasing:{self._release_seq}"
            self._releasing[loaded.release_tag] = (loaded.key, loaded.weights_mb())
            self._device_active += 1
            self._device_seq += 1
        self._note_figures(loaded)

    def _end_releasing(self, loaded: Loaded) -> None:
        """Under the guard: the release of ``loaded`` has ended, its memory
        given back. Only its own count ends: a release of another instance
        of the same model goes on being counted."""
        if self._releasing.pop(loaded.release_tag, None) is not None:
            self._device_active -= 1
        self._changed.notify_all()

    def _release_now(self, loaded: Loaded) -> dict[str, Any]:
        """Release a model taken out of the pool, and what to say of it."""
        idle = int(time.monotonic() - loaded.last_used)
        now = ""
        try:
            with loaded.call_lock:
                loaded.engine.release(loaded.model)
                now = loaded.engine.memory_now(loaded.model)
        finally:
            with self._guard:
                self._end_releasing(loaded)
        made: dict[str, Any] = {
            "name": loaded.name,
            "weightsMb": loaded.weights_mb(),
            "idleS": idle,
            "residency": loaded.residency,
        }
        if loaded.call_mb() is not None:
            made["callMb"] = loaded.call_mb()
        if now:
            made["memoryNow"] = now
        return made

    def estimate(self, message: dict[str, Any]) -> dict[str, Any]:
        """What the models of ``models`` (load requests) would take of the
        host, without loading any: each one's weights on the device (read
        from its files, or as loaded), its largest generation and its load's
        time where the host has seen them, and whether they fit together in
        the host's room. Nothing is downloaded or loaded."""
        models = message.get("models")
        if not isinstance(models, list) or not all(isinstance(m, dict) for m in models):
            raise HostError("bad-request", "an estimate's models are a list of load requests")
        torch: Any = None
        device = ""
        items: list[dict[str, Any]] = []
        for model in models:
            engine = ENGINES.get(str(model.get("engine") or ""))
            if engine is None:
                raise HostError("bad-request", f"no engine {model.get('engine')!r}")
            key = str(model.get("key") or "")
            offload = str(model.get("offload") or "none")
            with self._guard:
                known = dict(self._figures.get(key) or {})
                loaded = key in self._loaded
            item: dict[str, Any] = {
                "key": key,
                "name": str(model.get("name") or model.get("model") or key),
                "offload": offload,
                "residency": str(model.get("residency") or "auto"),
                "loaded": loaded,
                "weightsMb": known.get("weightsMb"),
                "callMb": known.get("callMb"),
                "loadMs": known.get("loadMs"),
            }
            if known.get("overlapped") and known.get("callMb") is None:
                # Its generations ran beside a load, a release or another
                # generation: none gave a figure of its own.
                item["overlapped"] = True
            if item["weightsMb"] is None:
                found = engine.estimate(model, self)
                item["weightsMb"] = found.get("weightsMb")
                if found.get("why"):
                    item["why"] = str(found["why"])
                if offload != "none" and item["weightsMb"] is not None:
                    # Its weights stay in the CPU's memory between uses.
                    item["weightsMb"] = 0
            room_torch, room_device = engine.room_device(self)
            if room_torch is not None:
                torch, device = room_torch, room_device
            items.append(item)
        keys = {item["key"] for item in items}
        with self._guard:
            capacity, have = self._capacity(torch, device)
            # The models of other runs of the host, loaded or loading, keep
            # their weights: what is left of the room is this run's.
            others = sum(
                w for k, w, _c in self._held() if k not in keys and k not in self._releasing
            )
        if capacity is not None and others:
            capacity -= others
            have += f", less the {others:,} MB of weights of models the run does not name"
        held = [
            (item["key"], int(item["weightsMb"] or 0), int(item["callMb"] or 0)) for item in items
        ]
        need = self._need(held)
        unknown = [item["name"] for item in items if item["weightsMb"] is None]
        fits = None if capacity is None or unknown else need <= capacity
        return {
            "models": items,
            "capacityMb": capacity,
            "capacity": have,
            "needMb": need,
            "fits": fits,
            # None for an engine that reads no device (the fake one).
            "device": device or None,
            "maxConcurrent": self.max_concurrent,
        }

    def pull(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        engine = ENGINES.get(str(message.get("engine") or ""))
        if engine is None:
            raise HostError("bad-request", f"no engine {message.get('engine')!r}")
        request = self._begin(rid, str(message.get("model") or ""), "pull")
        try:
            # It answers at once, as every request does, before the engine's
            # packages are imported.
            self.send({"id": rid, "event": "checking"})
            return engine.pull(message, Job(self, request))
        finally:
            self._end(rid)

    def release(self, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        with self._guard:
            loaded = self._loaded.get(key)
        if loaded is None:
            return {"released": False}
        with loaded.call_lock:
            self._forget(loaded, "by a release")
            try:
                loaded.engine.release(loaded.model)
            finally:
                with self._guard:
                    self._end_releasing(loaded)
        return {"released": True}

    def _forget(self, loaded: Loaded, why: str) -> None:
        """Take a model out of the pool, and keep why: a generation that
        waited for it, or whose load came before the release and its request
        after, is told so (``released``), and wfpy loads the model again.
        Its weights hold the device until the caller's release ends
        (``_end_releasing``)."""
        with self._guard:
            if self._loaded.get(loaded.key) is loaded:
                self._take_out(loaded, why)
            self._changed.notify_all()

    def release_all(self) -> None:
        with self._guard:
            loaded = list(self._loaded.values())
            self._loaded.clear()
        for entry in loaded:
            try:
                entry.engine.release(entry.model)
            except Exception:  # noqa: BLE001 - exiting anyway
                traceback.print_exc()

    def generate(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        key = str(message.get("key") or "")
        token = str(message.get("firing") or "")
        request: Request | None = None
        said = False
        try:
            while True:
                with self._guard:
                    self._expire()
                    loaded = self._loaded.get(key)
                    why = self._released.get(key)
                    if loaded is None:
                        break
                    # The firing its load answered for, or one that no load
                    # waiting for room waits on: a model a load waits for
                    # takes no new firing until that load has been served.
                    kept = bool(token) and loaded.reserved.pop(token, None) is not None
                    first = None if kept else self._wanted_by(key)
                    if first is None:
                        loaded.active += 1
                        break
                if request is None:
                    request = self._begin(rid, str(message.get("label") or rid), "generation")
                if not said:
                    self.send(
                        {
                            "id": rid,
                            "event": "waiting",
                            "for": "room",
                            "holders": [_holder(first, "turn")],
                        }
                    )
                    said = True
                with self._guard:
                    self._changed.wait(_POLL_S)
                if request.cancelled.is_set():
                    raise Cancelled()
        except BaseException:
            if request is not None:
                self._end(rid)
            raise
        if loaded is None:
            if request is not None:
                self._end(rid)
            if why is not None:
                # Released between this firing's load and its generation.
                raise HostError("released", f"model '{why[0]}' was released {why[1]}")
            raise HostError("bad-request", f"no model loaded for {key!r}: send load first")
        ended: dict[str, Any] | None = None
        try:
            outputs = message.get("outputs") or []
            for output in outputs:
                _check_output(output)
            if request is None:
                request = self._begin(rid, str(message.get("label") or rid), "generation")
            result = self._generate(loaded, request, message)
        finally:
            loaded.last_used = time.monotonic()
            with self._guard:
                loaded.active -= 1
                self._note_figures(loaded)
                self._changed.notify_all()
            if request is not None:
                self._end(rid)
            try:
                ended = self._release_after(loaded)
            except Exception:  # noqa: BLE001 - the generation's own result or error stands
                traceback.print_exc()
        if ended is not None:
            result["releasedAfter"] = ended
        return result

    def _release_after(self, loaded: Loaded) -> dict[str, Any] | None:
        """A model of residency ``firing`` once its generation has ended: it is
        released when no other generation of it is in flight or waiting and
        no firing a load answered still has to send its own; what to say of
        it, or None."""
        with self._guard:
            if (
                loaded.residency != "firing"
                or self._loaded.get(loaded.key) is not loaded
                or self._busy(loaded)
            ):
                return None
            self._take_out(loaded, 'after its firing (residency = "firing")')
        return self._release_now(loaded)

    def _generate(
        self, loaded: Loaded, request: Request, message: dict[str, Any]
    ) -> dict[str, Any]:
        started = time.monotonic()
        if not loaded.call_lock.acquire(blocking=False):
            self.send(
                {"id": request.id, "event": "waiting", "for": "model", "holder": loaded.holder}
            )
            self._acquire(loaded.call_lock, request)
        try:
            if loaded.released:
                # wfpy loads it again and sends this generation again
                # (_model_host_client.generate): it fails for its own error,
                # not for another firing's.
                raise HostError(
                    "released",
                    f"model '{loaded.name}' was released while this generation waited for it, "
                    f"{loaded.why}",
                )
            if not self._slots.acquire(blocking=False):
                self.send({"id": request.id, "event": "waiting", "for": "device"})
                self._acquire(self._slots, request)
            try:
                loaded.holder = request.label
                wait_ms = int((time.monotonic() - started) * 1000)
                self.send({"id": request.id, "event": "started", "waitMs": wait_ms})
                running = time.monotonic()

                def on_step(step: int, steps: int) -> None:
                    self.send({"id": request.id, "event": "step", "step": step, "steps": steps})
                    if request.cancelled.is_set():
                        raise Cancelled()

                failed: HostError | None = None
                before = getattr(loaded.model, "call_mb", None)
                with self._guard:
                    mark = self._device_begin()
                overlapped = True
                try:
                    result = loaded.engine.generate(loaded.model, message, request, on_step)
                except HostError as exc:
                    if not exc.untrusted:
                        raise
                    failed = HostError(exc.code, exc.message)
                finally:
                    with self._guard:
                        overlapped = self._device_end(mark)
                        if overlapped and getattr(loaded.model, "call_mb", None) != before:
                            # Its peak holds what another load, release or
                            # generation did meanwhile: not its own figure.
                            try:
                                loaded.model.call_mb = before
                            except AttributeError:
                                pass
                        if overlapped:
                            loaded.overlapped = True
                if failed is not None:
                    # Once the handler has ended: the engine's error held the
                    # frames of the call, and the pipeline in them.
                    said = failed.message.rstrip()
                    failed.message = said + ("" if said.endswith(".") else ".")
                    failed.message += self._release_untrusted(loaded)
                    raise failed
                result["waitMs"] = wait_ms
                if overlapped:
                    result.pop("peakMb", None)
                    result["overlapped"] = True
                # A LoRA's first load is its own time (``adaptersLoaded``), as
                # a model's load is the load's: not the call's.
                loading = sum(
                    int(made.get("loadMs") or 0) for made in result.get("adaptersLoaded") or []
                )
                result["inferenceMs"] = max(0, int((time.monotonic() - running) * 1000) - loading)
                return result
            finally:
                loaded.holder = ""
                self._slots.release()
        finally:
            loaded.call_lock.release()

    def _release_untrusted(self, loaded: Loaded) -> str:
        """Release a model whose pipeline raised, under its lock, and say so.
        wfpy does not call such a pipeline again: an error inside it can leave
        it in a state the next call fails in (SDXL's VAE left in float32 by an
        error in the decode it was upcast for), and its tensors on the
        device. The next firing loads the model again."""
        self._forget(loaded, "after an error of the generation before it")
        try:
            loaded.engine.release(loaded.model)
            now = loaded.engine.memory_now(loaded.model)
        except Exception:  # noqa: BLE001 - the error to say is the generation's
            traceback.print_exc()
            now = ""
        finally:
            with self._guard:
                self._end_releasing(loaded)
        return (
            f" wfpy does not call a pipeline again once it has raised: '{loaded.name}' was "
            f"released, and its next firing loads it again{'; ' + now if now else ''}"
        )

    def _acquire(self, lock: Any, request: Request) -> None:
        """Wait for a model or a device, and stop waiting when cancelled."""
        while not lock.acquire(timeout=_POLL_S):
            if request.cancelled.is_set():
                raise Cancelled()


def _check_output(output: Any) -> None:
    """The host writes only the files a request names, absolute, with the
    extension of their port."""
    if not isinstance(output, dict):
        raise HostError("bad-request", "an output that is not an object")
    path = str(output.get("path") or "")
    ext = str(output.get("ext") or "").lower()
    if not os.path.isabs(path):
        raise HostError("bad-request", f"output path {path!r} is not absolute")
    if not ext or not path.lower().endswith(ext):
        raise HostError("bad-request", f"output path {path!r} does not end in {ext!r}")
    if ext not in IMAGE_EXTS + VIDEO_EXTS:
        raise HostError("bad-request", f"{ext!r} is neither an image nor a video extension")
    os.makedirs(os.path.dirname(path), exist_ok=True)


def _is_id(value: Any) -> bool:
    return isinstance(value, (int, str)) and not isinstance(value, bool)


def _pid_namespace() -> str | None:
    """This process's pid namespace, as the device and inode of
    ``/proc/self/ns/pid``; None where there is none to read. The same as
    ``_model_host_client._pid_namespace``, which this file cannot import."""
    try:
        info = os.stat("/proc/self/ns/pid")
    except OSError:
        return None
    return f"{info.st_dev}:{info.st_ino}"


def _wfpy_pid() -> int | None:
    """wfpy's process id, as wfpy gives it, when the host can tell that it is
    one of its own namespace (see the module's docstring); else None, said
    once on stderr. None on Windows, where the only question that tells
    whether a process exists, ``os.kill(pid, 0)``, ends it."""
    if os.name != "posix":  # pragma: no cover - Windows is not tested
        return None
    try:
        pid = int(os.environ.get(PARENT_ENV, ""))
    except ValueError:
        return None
    theirs = os.environ.get(PID_NS_ENV) or None
    ours = _pid_namespace()
    if theirs != ours:
        sys.stderr.write(
            f"model host: wfpy's process id {pid} is not one of this host's pid namespace "
            f"(wfpy's {theirs or 'not known'}, this host's {ours or 'not known'}); the host "
            "does not watch it, and ends with its parent or with the end of its stdin\n"
        )
        sys.stderr.flush()
        return None
    return pid


def _exists(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except OSError:  # it exists, and is not ours to signal
        return True
    return True


def _end_if_gone(parent: int, wfpy: int | None, who: str = "wfpy") -> None:
    """End the host if its parent, or wfpy, is gone (see the module's
    docstring); a download process, if its host (``who``) is."""
    if os.getppid() != parent or (wfpy is not None and not _exists(wfpy)):
        try:
            sys.stderr.write(f"model host: {who} (pid {wfpy or parent}) is gone; ending\n")
            sys.stderr.flush()
        except (OSError, ValueError):
            # The reader of stderr went with wfpy: the end must not wait on it.
            pass
        for step in _AT_END:
            try:
                step()
            except Exception:
                pass
        os._exit(0)


def _watch_parent(parent: int, wfpy: int | None, who: str = "wfpy") -> None:
    """``_end_if_gone`` every ``PARENT_POLL_S``, after ``main``'s own look."""
    while True:
        time.sleep(PARENT_POLL_S)
        _end_if_gone(parent, wfpy, who)


def main() -> None:
    # The hub sends no token it finds on the machine (a token goes only where
    # a table's token_env names it), and reports nothing: set here, so that
    # the table's env cannot undo it, and a download process inherits it.
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    if sys.argv[1:2] == [DOWNLOAD_ARG]:
        _download_main(int(sys.argv[2]))
        return
    parent = os.getppid()
    # Keep stdout for the protocol and make descriptor 1 stderr, before any
    # engine is imported: nothing printed can then reach the protocol.
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    wfpy = _wfpy_pid()
    # Before any request is read: a host whose wfpy is gone already ends now,
    # and one that answers hello has seen it alive.
    # A host whose parent is gone ends its downloads first, as one whose
    # stdin ends does.
    _AT_END.append(_end_downloads)
    _end_if_gone(parent, wfpy)
    threading.Thread(target=_watch_parent, args=(parent, wfpy), name="parent", daemon=True).start()
    host = Host(out)
    try:
        host.serve(sys.stdin.buffer)
    finally:
        _end_downloads()
        host.release_all()
        out.flush()
    # Not a return: a generation still running on a thread must not keep the
    # process, whose wfpy has gone.
    os._exit(0)


if __name__ == "__main__":
    main()
