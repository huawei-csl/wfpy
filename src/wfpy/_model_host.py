"""The model host: a process that keeps generation models loaded for wfpy.

wfpy starts this file by its path, ``<python> -I <this file>``, with the
interpreter a ``[hosts.<name>]`` table names (``_model_host_client``). It is
not imported by wfpy and imports nothing of wfpy: the interpreter that runs it
is usually another environment, one with the PyTorch build for the machine's
GPU, in which wfpy is not installed. Running the file of the wfpy that starts
it keeps both ends of the protocol at one version. It holds itself to the
standard library and to the syntax of Python 3.10, wfpy's oldest: the fake
engine runs on wfpy's own interpreter. An engine imports what it needs (torch,
diffusers) when it is first used.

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

import array
import collections
import hashlib
import importlib.util
import inspect
import io
import json
import logging
import math
import operator
import os
import queue
import re
import shlex
import shutil
import signal
import struct
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from typing import IO, Any, Callable, NamedTuple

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
    "in-flight",
    "hub-unreachable",
    "not-on-the-hub",
    "no-access",
    "failed",
)

IMAGE_EXTS = (".png", ".jpg", ".jpeg", ".webp")
VIDEO_EXTS = (".mp4", ".gif")
AUDIO_EXTS = (".wav", ".flac", ".mp3", ".ogg")
#: The kinds of agent and their outputs' extensions, as
#: ``_generation_runtime.KINDS`` says them (this file imports nothing of
#: wfpy; `tests/test_agent_transports_feature.py` holds the two equal).
KIND_EXTS = {"image": IMAGE_EXTS, "video": VIDEO_EXTS, "audio": AUDIO_EXTS}

#: How often a request waiting for a model or a device looks at its cancel.
_POLL_S = 0.2
#: How often a load reads the files placed by hand for their hash, at most,
#: where what a read found of them is not there after it (``_ListedFiles``).
CHECKS_AT_MOST = 3
#: How long the host waits for a worker to say what it holds of the device
#: (``device``). A worker answers on a thread of its own, with a few calls
#: into PyTorch, while its other request runs; one deep in a library's call
#: that holds Python's lock can be slow to. One that does not answer within
#: this is left out of the room's reading, which can only make the room
#: smaller, and is not asked again until it has sent something
#: (``_Worker.unanswered``): a stopped worker costs a load this once.
_DEVICE_READ_S = 5.0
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
#: The folders its processes may make for the links to a model's files where no
#: other place takes them, separated as ``PATH`` is; the first that can be made
#: (``_listed_files.LINKS_ENV``). The host removes it as it ends, and wfpy, that
#: of a host it killed.
LINKS_ENV = "WFPY_MODEL_HOST_LINKS"
#: The longest line the host writes, a quarter of what wfpy reads
#: (``_model_host_client.STDOUT_LINE_BYTES``): no reply of the host's own is
#: lost to that limit.
MAX_LINE_BYTES = 1 << 18
#: An error's message longer than this keeps its start and its end.
MAX_ERROR_CHARS = 4000
#: The most of a code of an engine's own that wfpy says again (``engineCode``).
MOST_CODE_CHARS = 100
#: The cancels of ids the host has not seen (yet) that it keeps: a cancel can
#: be read before the request it names, but one of an id that never comes, or
#: has ended, is kept no longer than this many cancels.
_EARLY_CANCELS = 256
#: How often a download says how far it is (the event ``downloading``).
DOWNLOAD_REPORT_S = 1.0
#: How often a download process tells its host what it has written.
DOWNLOAD_SAMPLE_S = 0.5
#: The hash check of a continued file (`_matches`) reads 8 MiB at a time.
#: ``WFPY_HASH_BYTES_PER_S`` reads it no faster than that, in blocks of a
#: quarter of a second: a slow disk, for the tests of a long check.
HASH_BLOCK = 8 * 1024 * 1024
#: The window over which a download's speed is measured: the bytes written
#: in its last seconds, not the mean since its start.
RATE_WINDOW_S = 10.0
#: The shortest span of that window that gives a speed.
RATE_MIN_SPAN_S = 2.0
#: The least a window must have seen written to give a time left: the
#: first files of a pipeline are a few hundred bytes each, and a speed
#: measured on them would say hours.
RATE_MIN_BYTES = 1024 * 1024
#: The note of a download of wfpy's, in the model's folder of the Hugging
#: Face cache (beside ``blobs``, ``refs`` and ``snapshots``, which are all
#: the hub's own tools read there): that a pull began, what it wanted, when.
#: What the cache holds is read from the cache, never from the note; the
#: note is removed beside a model that is whole (``_drop_pull_note``).
PULL_NOTE = "wfpy-pull.json"
#: The suffix of a partial file of wfpy's own, beside the blob it will be
#: (``blobs/<etag>.wfpy-partial``): a model's file that a download stopped
#: or killed in flight, which the next download goes on from (`_continued`).
#: Never the hub's ``*.incomplete``, which every end of a download removes.
PARTIAL_SUFFIX = ".wfpy-partial"
#: The Hugging Face hub's own partial files, as the downloads of the
#: diffusers engine name them to the host (``_WorkerHost.download``).
HUB_PARTIALS = "*.incomplete"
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
#: The argument that makes this file a model's worker (``_worker_main``): the
#: process that holds one model of the host, its engine's libraries and its
#: device memory. The host holds no model itself.
WORKER_ARG = "--worker"
#: The exit status of a model's process whose engine closed its pipe. No
#: ``sys.exit`` of an engine gives it (that is caught, and is the engine's
#: failure), nor Python, a shell or ``sysexits.h`` by a rule of theirs.
PIPE_CLOSED = 88
#: How long the host waits for a worker to end once its stdin is closed (a
#: release, the host's end), before it kills it.
WORKER_END_S = 10.0
#: How long the host's end waits for its workers, which release their models,
#: before it kills them: within the ten seconds wfpy gives a closing host.
WORKER_END_AT_EXIT_S = 8.0
#: How long a cancelled load is waited for before its worker is killed: a
#: load in the library has no point at which to stop, and its process holds
#: nothing of another model.
LOAD_CANCEL_KILL_S = 1.0
#: The bounds of what the host asks of a worker under no request's cancel
#: (a request's own calls are bounded by wfpy's limits, through the cancel
#: and ``kill_after_cancel``). A worker that does not answer within one is
#: killed, as one that died, and the message names the bound (but for the
#: two that run beside a model's work, below, which leave it). A release
#: (``release``): a pipeline's references dropped, a collection, PyTorch's
#: cache given back; what a worker does at its end too, which the host
#: gives ``WORKER_END_S``.
WORKER_RELEASE_S = 10.0
#: A look at a loaded model's LoRA files in the cache (``lorasMissing``): a
#: few calls to the file system. Past it the load that asked fails and the
#: worker is left as it is: its model may be generating for another firing.
WORKER_LOOK_S = 10.0
#: An estimate's reading of a model's files (``estimate``): its index and the
#: headers of its weights, nothing loaded.
WORKER_ESTIMATE_S = 60.0
#: The start of a worker that no request's cancel bounds (an estimate's): an
#: interpreter that imports PyTorch and diffusers, some seconds from a warm
#: disk and many more from a cold one.
WORKER_START_S = 300.0
#: The CUDA context an estimate's first worker makes to read the device.
#: Past it the estimate goes without the device's figures, and the worker is
#: left as it is, marked ``unanswered``.
WORKER_CONTEXT_S = 60.0
#: wfpy's ``cancel_grace_s`` when a hello gives none: wfpy's default.
CANCEL_GRACE_ASSUMED_S = 30.0
#: The variable that gives a worker's CUDA context, in MB, where NVML cannot
#: say what the process holds of the device (a container with a pid
#: namespace of its own, a machine without NVML).
CONTEXT_ENV = "WFPY_MODEL_HOST_CONTEXT_MB"
#: The CUDA context a worker is taken to hold when nothing measures it: 366
#: MiB were measured on a Tesla V100 (torch 2.14.1, CUDA 12.6), rounded up.
CONTEXT_MB_ASSUMED = 400
#: How many workers an estimate starts at once, each to read its own model's
#: files: each imports torch and diffusers, about 700 MB of memory and five
#: seconds of a CPU.
ESTIMATE_AT_ONCE = 2


class InParts:
    """What went wrong, for a person who reads a line and for an editor that
    reads fields. Both are made of the same pieces, so that the two cannot say
    different things: the line is every piece in its order (``str``), and a
    field the pieces of its name (`fields`). A piece is ``(field, text)``,
    where the field is ``reason``, ``fix``, ``detail``, or "" for what only
    the line says (who says it, what joins two parts). ``facts`` are the
    fields that are no words: ``case``, ``packages``, ``python``,
    ``command``, ``page``, ``address`` and ``file``."""

    def __init__(self, *pieces: tuple[str, str], **facts: Any) -> None:
        self.pieces = pieces
        self.facts = {name: fact for name, fact in facts.items() if fact is not None}

    def __str__(self) -> str:
        return "".join(text for _, text in self.pieces)

    def after(self, before: str) -> InParts:
        """The same, with ``before`` said first by the line alone."""
        return InParts(("", before), *self.pieces, **self.facts)

    def with_detail(self, detail: str) -> InParts:
        return InParts(*self.pieces, ("", " Detail: "), ("detail", detail), **self.facts)

    def fields(self) -> dict[str, Any]:
        said = {}
        for name in ("reason", "fix", "detail"):
            text = "".join(said for of, said in self.pieces if of == name).strip()
            if text:  # a line of its own is indented in the line alone
                said[name] = "\n".join(line.strip() for line in text.splitlines())
        return {**said, **self.facts}


class HostError(Exception):
    """A failure with one of ``ERROR_CODES``, said to wfpy as it is. One that
    a model's pipeline raised is ``untrusted``: the host releases the model
    before it answers (``Host._release_untrusted``), and says so in
    ``released``. ``lora`` names the LoRA an error is of, ``where`` the line
    of an engine's code that failed (`_place_in`), and ``engine_code`` the
    code an engine gave that wfpy does not have. The reply's error carries
    them (`in_reply`), and the message repeats none. ``parts`` are the fields
    of a message made of parts (`InParts`): an error made again of another
    one, or of a reply (`_error_of`), passes them on."""

    def __init__(
        self,
        code: str,
        message: str | InParts,
        *,
        untrusted: bool = False,
        lora: str | None = None,
        where: dict[str, Any] | None = None,
        engine_code: str | None = None,
        parts: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(str(message))
        self.code = code
        self.message = str(message)
        self.untrusted = untrusted
        self.lora = lora
        self.where = where
        self.engine_code = engine_code
        self.parts = message.fields() if isinstance(message, InParts) else parts
        self.released = False

    def in_reply(self) -> dict[str, Any]:
        """The error of a reply, but for ``untrusted``, which is between a
        worker and its host."""
        parts = {k: _cut(v) if isinstance(v, str) else v for k, v in (self.parts or {}).items()}
        more = {
            "lora": self.lora, "where": self.where, "engineCode": self.engine_code,
            "parts": parts or None,
        }  # fmt: skip
        return {
            "code": self.code,
            "message": _cut(self.message),
            **{key: value for key, value in more.items() if value is not None},
            **({"released": True} if self.released else {}),
        }


def _error_of(error: dict[str, Any], before: str = "") -> HostError:
    """The error a process of the host's said (`HostError.in_reply`), made
    again; ``before`` is said first by its line alone."""
    lora, parts = error.get("lora"), error.get("parts")
    return HostError(
        str(error.get("code") or "failed"),
        before + str(error.get("message") or ""),
        lora=lora if isinstance(lora, str) else None,
        untrusted=bool(error.get("untrusted")),
        where=error.get("where"),
        engine_code=error.get("engineCode"),
        parts=parts if isinstance(parts, dict) else None,
    )


def _this_python() -> dict[str, str]:
    """The interpreter of this process, as a failure's ``python`` says it."""
    version = ".".join(str(part) for part in sys.version_info[:3])
    return {"path": sys.executable, "version": version}


def _pip(packages: list[str]) -> str:
    """The line that installs ``packages`` for this interpreter."""
    return shlex.join([sys.executable, "-m", "pip", "install", *packages])


class Cancelled(Exception):
    """Raised at the end of a step of a request that was cancelled."""


class _WorkerKilled(Cancelled):
    """A request that was cancelled and did not end within its bound: its
    model's process was killed (``_Worker.call``): ``ended`` in the reply's
    error, so that wfpy says so."""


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

    def __init__(self, host: Any, cancel: Request, request: dict[str, Any] | None = None) -> None:
        #: The host (``Host``) in the host's process, its stand-in in a
        #: worker's (``_WorkerHost``), where an engine runs.
        self.host = host
        self.cancel = cancel
        #: The load's request, for the room it asks for (``Host.make_room``).
        self.request: dict[str, Any] = request or {}
        #: The models released to make room for the load, as said in its reply.
        self.released: list[dict[str, Any]] = []
        #: The time the load waited for room, which is not the load's own.
        self.waited_s = 0.0
        #: The empty workers ended for the load's room (``Host.make_room``).
        self.ended: list[dict[str, Any]] = []
        #: The process the model was loaded in (``WorkerEngine.load``).
        self.pid: int | None = None
        #: The time its process took to start, which is not the load's own.
        self.start_s = 0.0
        #: The time its room took to read the device from the host's other
        #: workers, which is not the load's own either, and the workers that
        #: did not answer within ``_DEVICE_READ_S``, by pid.
        self.read_s = 0.0
        self.left_out: dict[int, dict[str, Any]] = {}
        #: The time the download of its model or LoRAs took, which the
        #: download's own line says (``answer_ask``), not the load's.
        self.download_s = 0.0

    def send(self, event: str, **fields: Any) -> None:
        self.host.send({"id": self.cancel.id, "event": event, **fields})


class Engine:
    """What loads a model and generates with it."""

    name = ""

    #: Whether ``search`` and ``inspect`` that name no engine ask this one.
    answers_the_hub = False

    def start(self, host: Host) -> None:
        """Ready a worker for its requests: its libraries imported."""
        return None

    def torch(self) -> Any:
        """PyTorch, once the engine has imported it: what a model's process
        holds, a generation's peak and the room are then read from it. None
        for an engine without it."""
        return None

    def describe(self, model: Any) -> dict[str, Any]:
        """What a load's reply says of the model."""
        return {}

    def heard(self, message: dict[str, Any]) -> bool:
        """In the host: an event of this engine's worker that is not the
        protocol's. Whether it was one of this engine's own."""
        return False

    def before_the_pool(self, request: dict[str, Any]) -> None:
        """In the host: between a load's reply and its entry into the pool."""
        return None

    def checked_here(
        self, request: dict[str, Any], host: Host, label: str
    ) -> dict[str, Any] | None:
        """In the host: a check's answer (a ``pull`` that neither downloads
        nor discards) that needs no worker and no library. None where the
        model's worker has to look."""
        return None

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
        return _torch_memory_now(self.torch(), str(getattr(model, "device", "") or ""))

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """What a load of ``request`` would take, without loading it:
        ``weightsMb`` (None where it cannot be known, with ``why``), and the
        device's figures the host's room is read from (``torch``,
        ``device``)."""
        return {"weightsMb": None, "why": f"the {self.name} engine gives no figure"}

    def room_device(self, host: Host) -> tuple[Any, str]:
        """PyTorch and the device a room is read on, once the engine has
        imported it; (None, "") for an engine without device figures."""
        torch = self.torch()
        if torch is None:
            return None, ""
        try:
            return torch, _torch_device(torch, host)
        except HostError:
            return None, ""

    def hub(self, op: str, request: dict[str, Any], job: Job) -> dict[str, Any]:
        """A question to the hub of models (``search``, ``inspect``): no
        weight fetched, nothing written to the cache."""
        raise HostError("bad-request", f"the {self.name} engine asks no hub")


def _size(options: dict[str, Any], default: tuple[int, int]) -> tuple[int, int]:
    text = options.get("size")
    if not text:
        return default
    width, _, height = str(text).partition("x")
    return int(width), int(height)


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
_IMAGE_OPTIONS = ("size", "steps", "guidance", "strength", "sampler", "shift", "extra")
#: The options the engine maps onto a video pipeline's call, the frame rate
#: of the file, and the VAE's tiling of the call (on unless the agent turns
#: it off). A video model takes no sampler of wfpy's table (``_NO_SAMPLER``).
_VIDEO_OPTIONS = (
    "size", "steps", "guidance", "frames", "fps", "strength", "vae_tiling", "shift", "extra"
)  # fmt: skip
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
    "num_waveforms_per_prompt",
    "audio_end_in_s",
    "audio_length_in_s",
    "audio_duration_s",
    "audio_duration",
    "duration",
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
_OFFLOADS = ("none", "model", "sequential", "group")
#: The parts of a pipeline class that a table may load at a dtype of their
#: own (``dtype = { default = "bfloat16", vae = "float32" }``), each with
#: the lines of the libraries' code that cast what goes into that part to its
#: dtype and what comes out of it to the next part's, as diffusers 0.43.0 and
#: transformers 5.27.1 write them (module, line): only there does a part at
#: another dtype run. diffusers gives each part its own dtype at the load
#: (``dtype.get(name, dtype.get("default", torch.float32))``), but a
#: pipeline that does not cast between its parts fails at the first call
#: (SDXL's decode, on CUDA) or casts the part back (SDXL's on ``mps``). Every
#: other class, and every other part of these, takes the model's one dtype.
#: The drift check holds each line to the library.
PART_DTYPES: dict[str, dict[str, tuple[tuple[str, str], ...]]] = {
    "WanPipeline": {
        "vae": (
            (
                "diffusers.pipelines.wan.pipeline_wan",
                "latents = latents.to(get_module_execution_device(self.vae), dtype=self.vae.dtype)",
            ),
        ),
    },
    "WanImageToVideoPipeline": {
        "vae": (
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "video_condition = video_condition.to(device=get_module_execution_device(self.vae)"
                ", dtype=self.vae.dtype)",
            ),
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "latents = latents.to(device=get_module_execution_device(self.vae), "
                "dtype=self.vae.dtype)",
            ),
        ),
        "image_encoder": (
            (
                "transformers.models.clip.modeling_clip",
                "patch_embeds = self.patch_embedding(pixel_values.to(dtype=target_dtype))",
            ),
            (
                "diffusers.pipelines.wan.pipeline_wan_i2v",
                "image_embeds = image_embeds.to(transformer_dtype)",
            ),
        ),
    },
}


class DiffusersModel:
    """A loaded pipeline, and those made from it with ``from_pipe``, which
    share its weights and so its lock (``Loaded.call_lock``). A video model
    is one pipeline, the class its ``model_index.json`` names (``video``)."""

    def __init__(
        self,
        host: Any,
        label: str,
        device: str,
        dtype: str,
        offload: str,
        pipe: Any,
        weights_mb: int,
        notes: list[str],
        kind: str = "image",
        dtype_parts: dict[str, str] | None = None,
    ) -> None:
        self.host = host
        self.label = label
        self.device = device
        self.dtype = dtype
        #: The parts the table loads at a dtype of their own (`PART_DTYPES`).
        self.dtype_parts = dict(dtype_parts or {})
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
            if self.kind == "video":
                # image-to-video, of a model whose class takes no image.
                made = _image_form_of(diffusers, self.pipelines[self.base], self.label)
            else:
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
            "dtypeParts": self.dtype_parts,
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
    answers_the_hub = True

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._torch: Any = None
        self._diffusers: Any = None
        self.packages: dict[str, str] = {}

    # The packages and the device ------------------------------------------

    def torch(self) -> Any:
        return self._torch

    def start(self, host: Any) -> None:
        """A worker's start: PyTorch and diffusers imported before its first
        request, so that its load's time is the load's."""
        self._modules(host)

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
                    said = InParts(
                        ("", f"host '{host.name}' ({sys.executable}): "),
                        ("reason", "the diffusers engine cannot start: the packages of the "
                         "diffusers engine are installed and do not import: "
                         f"{type(exc).__name__}: {exc}"),
                        case="does-not-import", python=_this_python(),
                    )  # fmt: skip
                    raise HostError("engine-missing", said) from None
                if host.threads:
                    torch.set_num_threads(int(host.threads))
                self.packages = {
                    "torch": str(getattr(torch, "__version__", "")),
                    "diffusers": str(getattr(diffusers, "__version__", "")),
                }
                self._torch, self._diffusers = torch, diffusers
            return self._torch, self._diffusers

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
            _drop_ready_note(_hub_cache(), request)
            code, message = _download_failure(exc)
            if code == "unsafe-model":
                raise HostError(code, f"{_model_label(request)}: {message}") from None
            return None, _not_cached_said(exc, request)
        try:
            missing = _missing_weights(folder, _model_index(folder, _model_label(request)))
        except HostError as exc:
            _drop_ready_note(_hub_cache(), request)
            return None, exc.message
        if missing:
            _drop_ready_note(_hub_cache(), request)
            only = _index_only(_repo_folder(_hub_cache(), str(request.get("model"))))
            lacks = ", ".join(map(_plain, missing))
            return None, only or f"the copy in the cache lacks the weights of {lacks}"
        # Whole: a note of a download that did not finish is no longer true.
        _drop_pull_note(_hub_cache(), request)
        return folder, ""

    def _folder(self, request: dict[str, Any], job: Job) -> str:
        """The folder to load: a folder ``model`` names, or the model's in
        the cache, downloaded first if it is not there and the request
        allows it."""
        model = str(request.get("model") or "")
        label = _model_label(request)
        if os.path.isabs(model):
            if not os.path.isdir(model):
                raise HostError("failed", f"this host has no folder {model}")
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
                    f"the cache of host '{job.host.name}' still lacks {label} after its "
                    f"download: {why}",
                )
        return folder

    def _download(self, request: dict[str, Any], job: Job) -> None:
        """Download the model into the cache: the host runs the download, in
        a process of its own (``_run_download``), and this worker waits for
        its end; a cancel ends it at once."""
        cache = _hub_cache()
        blobs = os.path.join(_repo_folder(cache, str(request.get("model"))), "blobs")
        job.host.download(request, job, cache, HUB_PARTIALS, blobs)

    # LoRAs: their files ----------------------------------------------------

    def _lora_file(self, lora: dict[str, Any]) -> tuple[str | None, str]:
        """The safetensors file of a LoRA, or None and why it is not there: a
        file or a folder ``model`` names, or the file in the Hugging Face
        cache, the one ``weightName`` names or else the only one at the
        top of the repository. Nothing is downloaded (``local_files_only``)."""
        model = str(lora.get("model") or "")
        weight = lora.get("weightName") or None
        if os.path.isabs(model):
            if os.path.isfile(model):
                if not model.endswith(".safetensors"):
                    raise HostError(
                        "unsafe-model",
                        f"LoRA '{_lora_name(lora)}' is not a .safetensors file, and wfpy reads no "
                        f"other kind of weights: {model}",
                        lora=_lora_name(lora),
                    )
                return model, ""
            if not os.path.isdir(model):
                raise HostError(
                    "failed",
                    f"this host has no file or folder for LoRA '{_lora_name(lora)}': {model}",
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
                _drop_pull_note(_hub_cache(), {**lora, "kind": "lora"})
                return str(path), ""
            # The patterns of the download: the hub's look into its cache
            # checks the files of the repository's listing they leave.
            folder = hub.snapshot_download(
                model, revision=revision, local_files_only=True, token=False, **_LORA_PATTERNS
            )
        except Exception as exc:  # noqa: BLE001 - not in the cache: said by the caller
            _drop_ready_note(_hub_cache(), {**lora, "kind": "lora"})
            return None, _not_cached_why(exc, model, revision)
        if not _top_safetensors(str(folder)):
            _drop_ready_note(_hub_cache(), {**lora, "kind": "lora"})
            return None, "the copy in the cache holds no .safetensors file at its top"
        # Whole: a note of a download of it that did not finish is no longer true.
        _drop_pull_note(_hub_cache(), {**lora, "kind": "lora"})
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
                    f"the cache of host '{job.host.name}' still lacks LoRA '{name}' ({label}) "
                    f"after its download{_because(why)}",
                    lora=name,
                )

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        self._modules(job.host)
        if request.get("kind") == "lora":
            return self._pull_lora(request, job)
        label = _model_label(request)
        model = str(request.get("model") or "")
        if os.path.isabs(model):
            if request.get("download") or request.get("discard"):
                raise HostError("bad-request", "a folder is loaded where it is, and is not pulled")
            # A check of the forms its agents ask, and of the packages its
            # classes call (a run's check, `models needed`), read where it
            # is: nothing is fetched.
            if not os.path.isdir(model):
                return {"cached": False, "reason": "a folder that does not exist"}
            said: dict[str, Any] = {"cached": True, "path": model}
            index = _model_index(model, label)
            refused = refused_before_load(
                self._diffusers,
                request,
                index,
                lambda: _folder_configs(model, index),
                label,
                job.host.name,
            )
            return put_refusals(said, refused)
        if request.get("discard"):
            return _discard(request, label)
        folder, why = self._cached(request)
        downloaded = False
        if folder is None and request.get("download"):
            self._download(request, job)
            folder, why = self._cached(request)
            if folder is None:
                raise HostError(
                    "download-failed",
                    f"the cache of host '{job.host.name}' still lacks {label} after its "
                    f"download: {why}",
                )
            downloaded = True
        if folder is None:
            reply: dict[str, Any] = {"cached": False, "reason": why, "cache": _hub_cache()}
            unfinished = _unfinished(_hub_cache(), request)
            if unfinished is not None:
                reply["unfinished"] = unfinished
            if request.get("hubLook"):
                # A run that may download it (``models needed --sizes``):
                # what its load would refuse, read from the hub's index and
                # configs, no weight fetched.
                looked = _hub_refusals(self, request, job, label)
                reply["hubLooked"] = True
                if isinstance(looked, HostError):
                    reply["refusedUnread"] = looked.message
                    reply["refusedUnreadCode"] = looked.code
                    if (looked.parts or {}).get("page"):
                        reply["page"] = looked.parts["page"]  # type: ignore[index]
                else:
                    put_refusals(reply, looked)
            _dry_look(self, request, job)
            return reply
        index = _model_index(folder, label)
        _check_folder(folder, index, label, self._diffusers)
        # A tokenizer this host cannot read is said by the check too.
        _check_tokenizers(job.host, folder, index, label)
        # The library's verdict, for a look without it (`noted_ready`).
        _note_ready(_hub_cache(), request, folder, _tasks_run(self._diffusers, index))
        files, size = _folder_size(folder)
        said = {
            "cached": True,
            "path": folder,
            "files": files,
            "bytes": size,
            "downloaded": downloaded,
            "cache": _hub_cache(),
        }
        # What its load would refuse of the forms and dtypes its agents ask.
        read = folder
        refused = refused_before_load(
            self._diffusers,
            request,
            index,
            lambda: _folder_configs(read, index),
            label,
            job.host.name,
        )
        return put_refusals(said, refused)

    def checked_here(
        self, request: dict[str, Any], host: Host, label: str
    ) -> dict[str, Any] | None:
        missing = [dist for module, dist in _DIFFUSERS_NEEDS if not _found(module)]
        if missing:
            raise HostError("engine-missing", _missing_message(host, missing))
        cache = hub_cache_of(os.environ)
        # What its load would refuse (a form, a dtype by part) is
        # read from the noted folder without the library where it
        # can be (`refused_before_load`), else in the worker; a
        # folder is read where it is.
        folder_read = os.path.isabs(str(request.get("model") or ""))
        noted = noted_ready(cache, request)
        if noted is not None and request.get("kind") != "lora":
            # A tokenizer this interpreter cannot read is said as the
            # worker would (the note is the library's verdict in
            # another interpreter, maybe); the standard library only.
            try:
                noted_index = _model_index(str(noted["path"]), label)
            except HostError:
                noted = None
            else:
                _check_tokenizers(host, str(noted["path"]), noted_index, label)
        if noted is not None:
            # A package a class of it calls unguarded is said of
            # every model, asked or not: this interpreter's to say.
            runs = noted.pop("tasks", None)
            refused = folder_refusals(str(noted["path"]), request, label, host.name, runs)
            noted = None if refused is None else put_refusals(dict(noted), refused)
        if folder_read:
            refused = folder_refusals(
                str(request.get("model")), request, label, host.name
            )
            if refused is not None and os.path.isdir(str(request.get("model"))):
                return put_refusals(
                    {"cached": True, "path": request.get("model")}, refused
                )
        if noted is not None:
            return {
                "cached": True,
                **noted,
                "downloaded": False,
                "cache": cache,
                "noted": True,
            }
        folder = _repo_folder(cache, str(request.get("model") or ""))
        hub_look = bool(request.get("hubLook"))
        if (
            not folder_read
            and not hub_look
            and not request.get("sizes")
            and not os.path.isdir(folder)
        ):
            return {
                "cached": False,
                "reason": f"the cache has no folder of it ({folder})",
                "cache": cache,
            }
        only = (
            None
            if request.get("sizes") or folder_read or hub_look
            else _index_only(folder)
        )
        if only is not None:
            # As the library's look would say it (`_cached`).
            return {"cached": False, "reason": only, "cache": cache}
        return None

    def _pull_lora(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        if os.path.isabs(str(request.get("model") or "")):
            raise HostError("bad-request", "a LoRA's folder or file is read where it is")
        if request.get("discard"):
            return _discard({**request, "kind": "lora"}, f"LoRA {_lora_label(request)}")
        path, why = self._lora_file(request)
        downloaded = False
        if path is None and request.get("download"):
            self._download({**request, "kind": "lora"}, job)
            path, why = self._lora_file(request)
            if path is None:
                raise HostError(
                    "download-failed",
                    f"the cache of host '{job.host.name}' still lacks LoRA "
                    f"{_lora_label(request)} after its download{_because(why)}",
                    lora=_lora_name(request),
                )
            downloaded = True
        if path is None:
            reply: dict[str, Any] = {"cached": False, "reason": why, "cache": _hub_cache()}
            unfinished = _unfinished(_hub_cache(), {**request, "kind": "lora"})
            if unfinished is not None:
                reply["unfinished"] = unfinished
            _dry_look(self, {**request, "kind": "lora"}, job)
            return reply
        _note_ready(_hub_cache(), {**request, "kind": "lora"}, path)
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
        job.send("building")
        torch, diffusers = self._modules(host)
        label = _model_label(request)
        name = str(request.get("name") or request.get("model") or "")
        kind = str(request.get("kind") or "image")
        if kind not in KIND_EXTS:
            raise HostError("bad-request", f"kind {kind!r} is none of {', '.join(KIND_EXTS)}")
        device = _torch_device(torch, host)
        offload = str(request.get("offload") or "none")
        if offload not in _OFFLOADS:
            raise HostError("bad-request", f"offload {offload!r} is none of {', '.join(_OFFLOADS)}")
        if offload != "none" and not device.startswith("cuda"):
            raise HostError(
                "bad-options",
                f"{label}: offload = {offload!r} needs a CUDA GPU, and host '{host.name}' runs "
                f'on {device}. Set offload = "none" in [models.{name}], or name a CUDA host '
                "for it",
            )
        dtype_name = _dtype_name(str(request.get("dtype") or "auto"), device)
        folder = self._folder(request, job)
        index = _model_index(folder, label)
        _import_classes(diffusers, request, str(index.get("_class_name")), label, host.name)
        components = _check_folder(folder, index, label, diffusers)
        # The class the model names: a video agent loads it, and an image
        # agent is told when it names a video pipeline (no weight read yet).
        named = getattr(diffusers, str(index.get("_class_name")))
        task = str(request.get("task") or "")
        if task not in HUB_TASKS or HUB_TASKS[task][1] != kind:
            task = {"image": "text-to-image", "audio": "text-to-audio"}.get(kind, IMAGE_TO_VIDEO)
        _check_class(diffusers, named.__name__, task, label)
        _check_reference(diffusers, request, folder, index, label)
        _check_packages(host, request, named.__name__, label, index)
        parts = _part_dtypes(request, device, named.__name__, components, label)
        _check_tokenizers(host, folder, index, label)
        if not os.path.isabs(str(request.get("model") or "")):
            # The library's verdict, for a look without it (`noted_ready`).
            _note_ready(_hub_cache(), request, folder, _tasks_run(diffusers, index))
        variant = str(request.get("variant") or "") or None
        weights_mb = _weights_mb(
            folder, components, variant, _DTYPE_BYTES[dtype_name], _part_bytes(parts)
        )
        if offload == "none":
            # A model with an offload keeps its weights off the device. The
            # room is made, or the load refused, before any weight is read.
            host.make_room(job, weights_mb, torch=torch, device=device)
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        torch_dtype: Any = getattr(torch, dtype_name)
        if parts:
            # diffusers loads a part the dict does not name at float32: the
            # default is always given.
            torch_dtype = {
                "default": torch_dtype,
                **{part: getattr(torch, dtype) for part, dtype in parts.items()},
            }
        kwargs: dict[str, Any] = {
            "torch_dtype": torch_dtype,
            "use_safetensors": True,
            "local_files_only": True,
            "trust_remote_code": False,
        }
        if variant:
            kwargs["variant"] = variant
        # Out of memory is said by the worker (``_load_in_the_worker``).
        passed: tuple[type[BaseException], ...] = (HostError, *_oom_types(torch))
        notes: list[str] = []
        pipe: Any = None
        failed: HostError | None = None
        try:
            if kind in ("video", "audio"):
                pipe = named.from_pretrained(folder, **kwargs)
            else:
                pipe = diffusers.AutoPipelineForText2Image.from_pretrained(folder, **kwargs)
            if kind == "audio":
                _check_sound_cancellable(pipe, label)
            else:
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
        except passed:
            raise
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
            # the load's frames, and the tensors in them, which the worker
            # then gives back to the device.
            pipe = None
            raise failed
        return DiffusersModel(
            host, label, device, dtype_name, offload, pipe, weights_mb, notes, kind, parts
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
        if model.kind == "audio":
            return self._generate_audio(model, request, cancel, on_step)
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
        # A sampler of wfpy's table, or the model's own scheduler with the
        # shift asked: the one a flow-matching model refuses, the other is
        # refused by any other, so that at most one is made.
        # The shift first: it refuses every scheduler that is not flow
        # matching, and `_sampler` every one that is, so at most one is made
        # and neither option is dropped without a word.
        shifted = _shifted(pipe, options)
        sampler = _sampler(self._diffusers, pipe, options) or shifted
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
            # Said by the worker (``_generate_in_the_worker``).
            _not_called_again(exc)
            raise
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
        unused = _negative_prompt_unused(pipe, request)
        if unused is not None:
            reply["negativePromptUnused"] = unused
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
        if set(inputs) - {"reference"}:
            raise HostError(
                "bad-options",
                "the diffusers engine takes one image input for a video, its reference (the first "
                f"frame of an image-to-video model), not {', '.join(sorted(inputs))}",
            )
        if inputs and "image" not in _call_parameters(pipe):
            # A text-to-video model given a reference: its image-to-video
            # form, made of the same modules where its configs allow it.
            pipe = model.pipeline(self._diffusers, "image-to-video")
        name = type(pipe).__name__
        params = _call_parameters(pipe)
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
        oom = _oom_types(torch)
        count = len(outputs)
        written: list[dict[str, Any]] = []
        sound_dropped = False
        steps: Any = None
        # The VAE's tiling and the shift's scheduler are this call's: the
        # load's state is back after it.
        held = bool(getattr(vae, "use_tiling", False)) if tiles else False
        shifted = _shifted(pipe, options)
        own = pipe.scheduler if shifted is not None else None
        try:
            _set_tiling(vae, tiles, tiled, name)
            if shifted is not None:
                pipe.scheduler = shifted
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
                    _not_called_again(exc)
                    raise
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
                if getattr(result, "audio", None) is not None:
                    # LTX-2's call gives the sound it made with the video
                    # (`LTX2PipelineOutput.audio`): not kept, and said.
                    sound_dropped = True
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
            if shifted is not None:
                pipe.scheduler = own
        reply: dict[str, Any] = {
            **({"soundDropped": {"pipeline": name}} if sound_dropped else {}),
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
        return reply

    def _generate_audio(
        self,
        model: DiffusersModel,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        """A sound for each output port, each a call of the pipeline the model
        names with the port's seed (``num_waveforms_per_prompt`` 1): its
        length ``options["seconds"]`` (the pipeline's own where not given),
        written from the waveform the call gives at the rate its VAE says.
        A cancel ends it at the end of a step (the call's ``callback``), or
        between two ports; a port's file is written only once every check of
        its sound has passed, and none is left if the generation ends early."""
        torch = self._torch
        pipe = model.pipelines[model.base]
        name = type(pipe).__name__
        if request.get("inputs"):
            raise HostError(
                "bad-options",
                f"{name} makes a sound from text: an audio agent takes no image input",
            )
        if request.get("loras"):
            raise HostError(
                "bad-options", "a sound model takes no LoRA in this version of wfpy: remove "
                "options['loras'] from the audio agent",
            )  # fmt: skip
        options = dict(request.get("options") or {})
        unknown = sorted(set(options) - set(_AUDIO_OPTIONS))
        if unknown:
            raise HostError(
                "bad-options",
                f"the diffusers engine takes no option {', '.join(unknown)} for a sound; it "
                f"takes {', '.join(_AUDIO_OPTIONS)}",
            )
        outputs = list(request.get("outputs") or [])
        _check_sound_writer(model.host, outputs)
        # Every call is made, and so checked, before the first runs.
        calls = [
            _audio_call(pipe, request, options, output, model.device, torch) for output in outputs
        ]
        _check_sound_length(pipe, name, options)
        rate = _sampling_rate(pipe)
        # The shift's scheduler is this generation's: the model's own comes
        # back after it, however it ends.
        shifted = _shifted(pipe, options)
        own = pipe.scheduler if shifted is not None else None
        if shifted is not None:
            pipe.scheduler = shifted
        oom = _oom_types(torch)
        count = len(outputs)
        written: list[dict[str, Any]] = []
        steps: Any = None
        try:
            for index, (output, call) in enumerate(zip(outputs, calls)):
                if cancel.cancelled.is_set():
                    raise Cancelled()
                began = time.monotonic()
                stepped = [False]
                total = int(
                    call.get("num_inference_steps") or _default_of(pipe, "num_inference_steps") or 0
                )

                def callback(
                    step: int,
                    timestep: Any,
                    latents: Any,
                    index: int = index,
                    total: int = total,
                    stepped: list[bool] = stepped,
                ) -> None:
                    # The pipeline's older callback, after each step: a
                    # cancel raises here, before the decode.
                    stepped[0] = True
                    on_step(index * total + int(step) + 1, total * count)

                if "callback_on_step_end" in _call_parameters(pipe):

                    def step_end(
                        pipeline: Any, step: int, timestep: Any, tensors: dict[str, Any],
                        callback: Any = callback,
                    ) -> Any:  # fmt: skip
                        callback(step, timestep, None)
                        return tensors

                    call["callback_on_step_end"] = step_end
                else:
                    call["callback"] = callback
                    call["callback_steps"] = 1
                failed: HostError | None = None
                try:
                    result = pipe(**call)
                except (Cancelled, HostError):
                    raise
                except oom as exc:
                    _not_called_again(exc)
                    raise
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
                    raise failed
                audios = getattr(result, "audios", None)
                del result
                if audios is None or len(audios) < 1:
                    raise HostError("failed", f"{name} made no sound for output {output['port']!r}")
                sound = _sound_samples(audios[0], output, name, torch)
                del audios
                _check_sound(sound, output, model, name, rate)
                steps = getattr(pipe, "num_timesteps", None) or total or None
                item = _write_sound(
                    sound, rate, output, request, options, model.label, steps,
                    cancel.cancelled.is_set,
                )  # fmt: skip
                item["ms"] = int((time.monotonic() - began) * 1000)
                written.append(item)
                del sound
        except BaseException:
            # A generation that ends without its every sound delivers none.
            for item in written:
                try:
                    os.remove(item["path"])
                except OSError:
                    pass
            raise
        finally:
            if shifted is not None:
                pipe.scheduler = own
        reply: dict[str, Any] = {"outputs": written, "steps": steps, "pipeline": name}
        unused = _negative_prompt_unused(pipe, request, calls[0] if calls else None)
        if unused is not None:
            reply["negativePromptUnused"] = unused
        return reply

    def release(self, model: Any) -> None:
        model.pipelines.clear()
        model.adapters.clear()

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
            lacks = InParts(
                ("", f"host '{model.host.name}' ({sys.executable}): "),
                ("reason", "diffusers loads a LoRA through peft, which is not installed for this "
                 "interpreter"),
                ("", ": "),
                ("fix", "install peft (wfpy is tested with peft 0.22) in it, or remove "
                 "options['loras']"),
                case="lora", packages=["peft"], python=_this_python(), command=_pip(["peft"]),
            )  # fmt: skip
            raise HostError("engine-missing", lacks)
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
                f"LoRA '{name}' does not fit model '{table}' ({type(pipe).__name__}): "
                f"{why.rstrip('.')}. "
                f"The LoRA is {label}",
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
                    f"LoRA '{name}' does not fit model '{table}' ({type(pipe).__name__}) whole: "
                    f"{_placed(placed, layers, said)}, so it would act in part; it is a LoRA of "
                    f"another model. The LoRA is {label}",
                    lora=name,
                )
        elif failed is None:
            failed = HostError(
                "lora-mismatch",
                f"LoRA '{name}' does not fit model '{table}' "
                f"({type(pipe).__name__}): no layer of the model takes a weight of it"
                + (
                    f" (diffusers found no key of its {' or '.join(said.parts)})"
                    if said.parts
                    else ""
                )
                + f", so it is a LoRA of another kind of model. The LoRA is {label}",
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
        # The model's own from now on, not what this generation adds.
        model.host.measure_from_now()
        load_ms = int((time.monotonic() - started) * 1000)
        return adapter, {"name": name, "loadMs": max(1, load_ms), "weightsMb": mb}

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """The weights a load would put on the device, read from the files of
        the model in the cache at the dtype it would load at, as the load's
        own check reads them: nothing is loaded, and nothing downloaded."""
        label = _model_label(request)
        try:
            torch, _ = self._modules(host)
            device = _torch_device(torch, host)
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
            _check_reference(self._diffusers, request, str(folder), index, label)
            _check_packages(host, request, str(index.get("_class_name")), label, index)
            dtype = _dtype_name(str(request.get("dtype") or "auto"), device)
            components = list(_components(index))
            parts = _part_dtypes(
                request, device, str(index.get("_class_name")), components, label
            )
        except HostError as exc:
            return {"weightsMb": None, "why": exc.message}
        variant = str(request.get("variant") or "") or None
        weights = _weights_mb(
            str(folder), components, variant, _DTYPE_BYTES[dtype], _part_bytes(parts)
        )
        said = {"weightsMb": weights, "cached": True, "device": device, "dtype": dtype}
        if parts:
            said["dtypeParts"] = parts
        return said

    def hub(self, op: str, request: dict[str, Any], job: Job) -> dict[str, Any]:
        if op == "search":
            return _hub_search(self, request, job)
        return _hub_inspect(self, request, job)


def _missing_message(host: Host, missing: list[str]) -> InParts:
    version = ".".join(str(part) for part in sys.version_info[:2])
    names = ", ".join(missing)
    are = "is" if len(missing) == 1 else "are"
    who = f"host '{host.name}' ({sys.executable}, Python {version}): "
    where = f"[hosts.{host.name}] python ="
    if sys.version_info < (3, 11):
        # Nothing to install here helps: the Python is the reason.
        return InParts(
            ("", who),
            ("reason", "the diffusers engine needs Python 3.11 or newer, and this host runs on "
             f"Python {version}, without {names}."),
            ("", " "),
            ("fix", f"Name, in {where}, an interpreter of Python 3.11 or newer with diffusers "
             "and the PyTorch build for this GPU"),
            case="python-too-old", packages=missing, python=_this_python(),
        )  # fmt: skip
    return InParts(
        ("", who),
        ("reason", f"the diffusers engine needs {names}, which {are} not installed for this "
         "interpreter."),
        ("", " "),
        ("fix", f"Name an interpreter with diffusers and the PyTorch build for this GPU in {where} "
         "(Python 3.11 or newer), or install them for this one: PyTorch from "
         "https://pytorch.org, then wfpy[local] (or diffusers transformers accelerate "
         "safetensors Pillow, where wfpy is not installed)"),
        case="libraries", packages=missing, python=_this_python(),
        # Which PyTorch depends on the GPU: no one line installs it.
        command=None if "torch" in missing else _pip(missing),
    )  # fmt: skip


def _torch_device(torch: Any, host: Host) -> str:
    """The device the host's table names, checked: one this PyTorch can
    run on, with kernels for it."""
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
                f"this PyTorch build has no MPS device, and host '{host.name}' asks for mps "
                f"(torch {torch.__version__})",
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
            f"this PyTorch build sees no CUDA device, and host '{host.name}' asks for {wanted} "
            f"(torch {torch.__version__}: torch.cuda.is_available() is False)",
        )
    index = torch.cuda.current_device() if wanted == "cuda" else int(wanted[5:])
    count = torch.cuda.device_count()
    if index >= count:
        raise HostError(
            "device-unsupported",
            f"this PyTorch sees {count} CUDA device(s), and host '{host.name}' asks for "
            f"cuda:{index} (CUDA_VISIBLE_DEVICES renumbers them)",
        )
    device = f"cuda:{index}"
    major, minor = (int(part) for part in torch.cuda.get_device_capability(index))
    arches = [str(arch) for arch in torch.cuda.get_arch_list()]
    if not _has_kernels(arches, major, minor):
        raise HostError(
            "device-unsupported",
            f"this PyTorch build has no kernels for the GPU of host '{host.name}'. {device} is a "
            f"{torch.cuda.get_device_name(index)} of compute capability {major}.{minor} "
            f"(sm_{major}{minor}), and torch {torch.__version__} has kernels for "
            f"{', '.join(arches) or 'no GPU'}. Name an interpreter with a PyTorch build for this "
            f"GPU in [hosts.{host.name}] python =; for a Volta, Pascal or Maxwell GPU that is "
            "torch 2.14.1 from the CUDA 12.6 index",
        )
    return device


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


def _part_refusal(pipeline: str, part: str, name: str) -> str:
    """Why ``part`` of a pipeline of the class ``pipeline`` takes no dtype
    of its own (`PART_DTYPES`), and what the table writes instead."""
    takes = sorted(PART_DTYPES.get(pipeline, {}))
    can = (
        f"of its parts only {', '.join(takes)} can have a dtype of its own"
        if takes
        else "none of its parts can have a dtype of its own"
    )
    return (
        f"the table sets a dtype for the part '{part}', but this model cannot run that part "
        f"at a dtype of its own. Give the model one dtype instead (dtype = \"bfloat16\" in "
        f"[models.{name}]). Detail: {pipeline} does not cast between its {part} and the next "
        f"part, so a part at another dtype fails at the first call or is cast back; {can}."
    )


def _part_dtypes(
    request: dict[str, Any],
    device: str,
    pipeline: str,
    components: list[str] | None,
    label: str,
) -> dict[str, str]:
    """The dtype of each part the table's ``dtype`` names beside its
    ``default`` (``dtypeParts``), resolved for ``device``; refused
    (``bad-options``), before any weight is read, for a part the pipeline
    has not (``components``, where known) or one its class does not cast to
    (`PART_DTYPES`)."""
    parts = request.get("dtypeParts") or {}
    if not isinstance(parts, dict):
        raise HostError("bad-request", "dtypeParts is not an object")
    name = str(request.get("name") or request.get("model") or "")
    resolved: dict[str, str] = {}
    for part, value in sorted(parts.items()):
        if components is not None and part not in components:
            raise HostError(
                "bad-options",
                f"{label}: the table sets a dtype for the part {part!r}, but this model has no "
                f"part {part!r}. Its parts are: {', '.join(sorted(components))}.",
            )
        if part not in PART_DTYPES.get(pipeline, {}):
            raise HostError("bad-options", f"{label}: {_part_refusal(pipeline, part, name)}")
        resolved[part] = _dtype_name(str(value), device)
    return resolved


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


def _download_failure(
    exc: BaseException, request: dict[str, Any] | None = None
) -> tuple[str, str | InParts]:
    """The error code and message of a failed download or look into the
    cache: a model without safetensors weights, or one that asks for code of
    its own, is unsafe; a gated one whose files the hub refused is
    ``no-access``, in words that say what to do (`gated_said`); anything
    else is the download's failure, with what caused it (the network's
    error, which diffusers chains)."""
    text = f"{type(exc).__name__}: {exc}"
    if request is not None and _gated(exc):
        said = gated_said(str(request.get("model")), request.get("tokenEnv"), request=request)
        return "no-access", said.with_detail(_first_line(exc))
    cause = exc.__cause__ or exc.__context__
    if cause is not None and str(cause) and str(cause) not in text:
        text += f" (because of {type(cause).__name__}: {cause})"
    if _NO_SAFETENSORS in str(exc):
        return (
            "unsafe-model",
            "the model has no safetensors weights for each of its parts, and wfpy reads no other: "
            + text,
        )
    if _REMOTE_CODE in str(exc):
        return (
            "unsafe-model",
            f"the model asks to run code of its own, which wfpy never does: {text}",
        )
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


def _not_cached_said(exc: BaseException, request: dict[str, Any]) -> str:
    """Why a model is not in the cache, in wfpy's words, the same as the
    check's fast path where the library found it so: the hub's own text
    ("outgoing traffic has been disabled ... pass 'local_files_only=False'")
    is advice to the code that called it, which a person cannot follow.
    An error of another kind (a name the hub refuses) is said as it is."""
    model = str(request.get("model") or "")
    if not isinstance(exc, FileNotFoundError):
        return f"{type(exc).__name__}: {_first_line(exc)}"
    incomplete = re.search(r"\bis incomplete: (.+)", _first_line(exc))
    if incomplete:
        # The hub's listing of the snapshot names files it lacks (its
        # ``IncompleteSnapshotError``): a download that did not finish.
        return f"the copy in the cache is incomplete: {incomplete.group(1)}"
    folder = _repo_folder(_hub_cache(), model)
    if not os.path.isdir(folder):
        return f"the cache has no folder of it ({folder})"
    other = _not_cached_why(exc, model, request.get("revision"), "model's")
    return other or f"the cache has no copy of this revision of it ({folder})"


def _not_cached_why(exc: BaseException, model: str, revision: Any, whose: str = "LoRA's") -> str:
    """What a message adds to "not in the cache" for a LoRA the hub's look
    into its cache did not find: nothing when the cache has no copy of its
    repository (the hub's own words say only that it looked offline), the
    revisions the cache holds when it has another, and the hub's error
    when the look failed for another reason (a name the hub refuses)."""
    if not isinstance(exc, FileNotFoundError):
        return f"{type(exc).__name__}: {_first_line(exc)}"
    repo = _repo_folder(_hub_cache(), model)
    try:
        snapshots = sorted(os.listdir(os.path.join(repo, "snapshots")))
    except OSError:
        return ""
    ref = str(revision) if revision else "main"
    try:
        with open(os.path.join(repo, "refs", ref), encoding="utf-8") as named:
            commit = named.read().strip()
    except (OSError, ValueError):
        commit = ""
    if not snapshots or ref in snapshots or commit in snapshots:
        # The revision asked is the one held, without the file (a download
        # that did not finish): nothing to add.
        return ""
    held = ", ".join(name[:7] for name in snapshots)
    wanted = str(revision)[:7] if revision else "main"
    return (
        f"it holds revision {held} of {model}, not {wanted}: name the revision it holds in "
        f"the {whose} table, or pull this one"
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
    name = _lora_name(lora)
    if weight:
        path = os.path.join(folder, str(weight))
        if not os.path.isfile(path):
            raise HostError("failed", f"LoRA '{name}' has no file {weight} in {folder}", lora=name)
        return path
    safe = _top_safetensors(folder)
    if len(safe) == 1:
        return os.path.join(folder, safe[0])
    if safe:
        raise HostError(
            "bad-options",
            f"LoRA '{name}' has {len(safe)} .safetensors files at its top ({', '.join(safe)}). "
            f"Name one with weight_name in its [loras.{name}] table. They are in {folder}",
            lora=name,
        )
    others = [n for n in sorted(os.listdir(folder)) if n.endswith(_WEIGHT_EXTS)]
    if others:
        raise HostError(
            "unsafe-model",
            f"LoRA '{name}' has no .safetensors file, and wfpy reads no other kind of weights. "
            f"{folder} holds {', '.join(others)}",
            lora=name,
        )
    raise HostError(
        "failed",
        f"LoRA '{name}' has no .safetensors file at its top. Name its file with weight_name in "
        f"its [loras.{name}] table. The folder is {folder}",
        lora=name,
    )


def _name_of(model: DiffusersModel) -> str:
    for entry in model.host.loaded_entries():
        if entry.model is model:
            return str(entry.name)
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


def _index_only(folder: str) -> str | None:
    """Why the model is not in the cache, where its folder holds only what
    diffusers fetches before the snapshot (its ``model_index.json``, in a
    snapshot or more) and no note of a download that did not finish: a pull
    stopped before the hub's plan, or a look of another program. None
    otherwise, the library's look then saying it."""
    snapshots = os.path.join(folder, "snapshots")
    try:
        if any(n.startswith(PULL_NOTE[: -len(".json")]) for n in os.listdir(folder)):
            return None
        revisions = os.listdir(snapshots)
    except OSError:
        return None
    held = []
    for revision in revisions:
        for root, _dirs, names in os.walk(os.path.join(snapshots, revision)):
            held += [os.path.join(root, n) for n in names]
    if not held or any(os.path.basename(p) != "model_index.json" for p in held):
        return None
    return (
        f"the cache holds only its model_index.json, which diffusers fetches before the "
        f"model's files ({folder}): the model was never fetched"
    )


# ── The note of a model found whole ──────────────────────────────────────
#
# The library decides whether a model or a LoRA is in the cache, whole (its
# look with ``local_files_only``: `DiffusersEngine._cached`, `_lora_file`),
# and its process takes seconds to import. Where it finds one whole, at a
# check, at a pull's end or at a load, after the checks a pull makes
# (`_check_folder`, `_check_tokenizers`), its worker notes that verdict in
# the model's folder of the cache (``wfpy-ready.<hex>.json``, beside the
# pull's notes and written as they are, beside and renamed): what was asked
# (its revision, variant, a LoRA's file), the commit it resolved to, the
# cache the library read, and the files of the snapshot with their sizes
# and blobs. `noted_ready`, the standard library only, holds the note to the
# disk: the ref names that commit still, every file is there at its size and
# points to its blob. Where it holds, the model is ready without the
# library (the host answers a check's ``pull`` without a worker, and wfpy
# reads it before it starts a host, `_models_needed`); where it does not,
# the library looks again, and its look writes the note again or removes
# it. A note says no more than the library's look said: the files' bytes
# are no more read than by ``local_files_only``.

#: The note's name, before its ``.<hex>.json``.
READY_NOTE = "wfpy-ready"

_COMMIT = re.compile(r"[0-9a-f]{40}")


def hub_cache_of(environ: Any) -> str:
    """The Hugging Face cache a process of ``environ`` reads, by the hub's
    own rule (``huggingface_hub.constants``: ``HF_HUB_CACHE``, the older
    ``HUGGINGFACE_HUB_CACHE``, ``HF_HOME``, ``XDG_CACHE_HOME``, each read as
    ``os.getenv`` reads it, ``~`` and ``$VAR`` expanded), without importing
    it; ``check_real_model.py --drift`` holds it to the hub's value."""

    def expanded(path: str) -> str:
        if path.startswith("~") and (path == "~" or path[1] == os.sep):
            home = environ.get("HOME")
            path = (home if home is not None else os.path.expanduser("~")) + path[1:]

        def var(match: re.Match[str]) -> str:
            name = match.group(1) or match.group(2)
            value = environ.get(name)
            return match.group(0) if value is None else value

        return re.sub(r"\$(?:(\w+)|\{([^}]*)\})", var, path, flags=re.ASCII)

    default_home = os.path.join(expanded("~"), ".cache")
    home = expanded(
        environ.get(
            "HF_HOME", os.path.join(environ.get("XDG_CACHE_HOME", default_home), "huggingface")
        )
    )
    legacy = environ.get("HUGGINGFACE_HUB_CACHE", os.path.join(home, "hub"))
    return expanded(environ.get("HF_HUB_CACHE", legacy))


def _ready_ask(request: dict[str, Any]) -> dict[str, Any]:
    """What a look was asked: the note is the verdict of that ask only."""
    lora = request.get("kind") == "lora"
    ask: dict[str, Any] = {
        "kind": "lora" if lora else "model",
        "model": str(request.get("model") or ""),
        "revision": request.get("revision") or None,
        "variant": None if lora else request.get("variant") or None,
    }
    if lora:
        ask["weightName"] = request.get("weightName") or None
    return ask


def _ready_note_path(cache: str, request: dict[str, Any]) -> str:
    ask = _ready_ask(request)
    digest = hashlib.sha256(json.dumps(ask, sort_keys=True).encode()).hexdigest()[:16]
    return os.path.join(_repo_folder(cache, ask["model"]), f"{READY_NOTE}.{digest}.json")


def _ref_of(ask: dict[str, Any]) -> str | None:
    """The ref whose file names the commit, or None for a commit asked."""
    revision = ask.get("revision")
    if revision is None:
        return "main"
    return None if _COMMIT.fullmatch(str(revision)) else str(revision)


def _note_ready(
    cache: str, request: dict[str, Any], found: str, tasks: list[str] | None = None
) -> None:
    """Note what the library found whole: ``found`` is the snapshot's
    folder of a model, or a LoRA's file in it; ``tasks``, what the library's
    class of the model runs (`_tasks_run`), which a look without the library
    then knows: another task is asked of the library. Nothing is noted for a
    folder outside the cache's snapshots, a ref that names another commit,
    or a cache this process cannot write (the next look is the library's)."""
    ask = _ready_ask(request)
    repo = _repo_folder(cache, ask["model"])
    lora = ask["kind"] == "lora"
    snapshot = os.path.dirname(found) if lora else found
    commit = os.path.basename(snapshot)
    try:
        inside = os.path.samefile(os.path.dirname(snapshot), os.path.join(repo, "snapshots"))
    except OSError:
        inside = False
    if not inside or not _COMMIT.fullmatch(commit):
        return
    ref = _ref_of(ask)
    if ref is None:
        if ask["revision"] != commit:
            return
    elif _read_ref(repo, ref) != commit:
        return
    paths = (
        [found]
        if lora
        else [
            os.path.join(root, name)
            for root, _dirs, names in os.walk(snapshot, followlinks=True)
            for name in names
        ]
    )
    files: list[dict[str, Any]] = []
    try:
        for path in sorted(paths):
            blob = os.path.basename(os.readlink(path)) if os.path.islink(path) else None
            files.append(
                {
                    "path": os.path.relpath(path, snapshot),
                    "size": os.stat(path).st_size,
                    "blob": blob,
                }
            )
    except OSError:
        return
    if not files:
        return
    note = {
        "v": 1,
        "ask": ask,
        "commit": commit,
        "cache": cache,
        "files": files,
        **({"tasks": tasks} if tasks is not None else {}),
        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    target = _ready_note_path(cache, request)
    beside = os.path.join(repo, f".{os.path.basename(target)}.{os.getpid()}.tmp")
    try:
        with open(beside, "w", encoding="utf-8") as fp:
            json.dump(note, fp)
        os.replace(beside, target)
    except OSError:
        _unlink(beside)


def _drop_ready_note(cache: str, request: dict[str, Any]) -> None:
    """The library found it not whole: its note, if any, is no longer true."""
    _unlink(_ready_note_path(cache, request))


def _read_ref(repo: str, ref: str) -> str | None:
    try:
        with open(os.path.join(repo, "refs", ref), encoding="utf-8") as fp:
            return fp.read().strip()
    except (OSError, ValueError):
        return None


def noted_ready(cache: str, request: dict[str, Any]) -> dict[str, Any] | None:
    """The model or the LoRA ``request`` asks for, ready by its note held to
    the disk (see above): ``path`` (a model's snapshot, a LoRA's file),
    ``files``, ``bytes``, ``tasks`` (what its class runs, None where the
    note does not say); or None, and the library is to look. The standard
    library only: wfpy reads it too, before it starts a host."""
    ask = _ready_ask(request)
    if not ask["model"] or os.path.isabs(ask["model"]):
        return None
    try:
        with open(_ready_note_path(cache, request), encoding="utf-8") as fp:
            note = json.load(fp)
    except (OSError, ValueError):
        return None
    if not isinstance(note, dict) or note.get("v") != 1 or note.get("ask") != ask:
        return None
    commit, files, noted_cache = note.get("commit"), note.get("files"), note.get("cache")
    if not isinstance(commit, str) or not _COMMIT.fullmatch(commit):
        return None
    if not isinstance(noted_cache, str) or not isinstance(files, list) or not files:
        return None
    try:
        if not os.path.samefile(noted_cache, cache):
            return None
    except OSError:
        return None
    repo = _repo_folder(cache, ask["model"])
    ref = _ref_of(ask)
    if (ask["revision"] != commit) if ref is None else (_read_ref(repo, ref) != commit):
        return None
    snapshot = os.path.join(repo, "snapshots", commit)
    total = 0
    for entry in files:
        if not isinstance(entry, dict):
            return None
        rel, size, blob = entry.get("path"), entry.get("size"), entry.get("blob")
        if not isinstance(rel, str) or not rel or os.path.isabs(rel):
            return None
        if ".." in rel.split(os.sep) or type(size) is not int or size < 0:
            return None
        if blob is not None and not isinstance(blob, str):
            return None
        path = os.path.join(snapshot, rel)
        try:
            if os.stat(path).st_size != size:
                return None
            if blob is not None and (
                not os.path.islink(path) or os.path.basename(os.readlink(path)) != blob
            ):
                return None
        except OSError:
            return None
        total += size
    first = os.path.join(snapshot, files[0]["path"])
    return {
        "path": first if ask["kind"] == "lora" else snapshot,
        "files": len(files),
        "bytes": total,
        "tasks": note.get("tasks") if isinstance(note.get("tasks"), list) else None,
    }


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


class PartialFiles(NamedTuple):
    """Where a download's unfinished files are and how they are named, as
    its engine says: what a kill of the download removes of the files it
    holds open."""

    folder: str
    #: ``*.`` and a suffix, nothing else (``partial_files``).
    pattern: str = HUB_PARTIALS


#: The endings of a model's own files, which are never a partial file's.
MODEL_FILE_ENDS = frozenset(
    ".bin .ckpt .gguf .json .model .msgpack .onnx .pt .pth .safetensors .txt".split()
)


def partial_files(where: tuple[str, str] | str) -> tuple[str, str]:
    """The folder of ``where`` and the end its files' names have; no end,
    which removes nothing, for a pattern that is not ``*.`` and a suffix: one
    that matched more, or a model's own files (``MODEL_FILE_ENDS``), could
    name weights that a process of the host's group holds open. A bare folder
    is a Hugging Face cache."""
    folder, pattern = PartialFiles(where) if isinstance(where, str) else where
    if not re.fullmatch(r"\*\.[\w-]+", pattern) or pattern[1:].lower() in MODEL_FILE_ENDS:
        return folder, ""
    return folder, pattern[1:]


def _partials(
    pid: int, where: tuple[str, str] | str, files: list[tuple[int, str, int, int]] | None = None
) -> list[tuple[str, int, int]]:
    """The partial files (``where``: their folder and pattern) that process
    ``pid`` has open, where ``/proc`` says, or on macOS
    libproc (``_darwin_open_files``): those of a download in progress, each
    with the device and the inode of the file the process holds.
    huggingface_hub 2.8 gives each a name of its own and removes it if the
    download raises, but never takes one up again, so a download that is
    killed must remove its own. A file outside the folder
    is none of the download's (the process can hold open a link to any
    file), and ``_remove`` takes a path only while it names the file the
    process holds: in a sandbox with a mount namespace of its own, the path
    ``/proc`` gives can name another file in the host's. Read while the
    process is stopped; on macOS from ``files`` when given (a settled read,
    ``_settled_open_files``)."""
    found = []
    folder, ending = partial_files(where)
    root = os.path.realpath(folder) if ending and os.path.isabs(folder) else ""
    if _DARWIN:
        if files is None:
            files = _darwin_open_files(pid)
        for _fd, target, device, inode in files or []:
            if not (target.endswith(ending) and os.path.isabs(target) and root):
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
        if not (target.endswith(ending) and os.path.isabs(target) and root):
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


def _plain(text: Any) -> str:
    """A name a model's files give (a class, a library, a component, a file
    name), as an error says it: as written where every character prints,
    else with its escapes shown (``repr``), so that no control sequence of
    a publisher's reaches a terminal through wfpy's words."""
    text = str(text)
    return text if text.isprintable() else repr(text)


def _model_index(folder: str, label: str, where: str | None = None) -> dict[str, Any]:
    """A model's ``model_index.json``, refused (``failed``) where none can be
    read or it is not an object; ``where`` names the folder in the words
    (``inspect`` reads a repository's through a folder of its own)."""
    where = where or folder
    try:
        with open(os.path.join(folder, "model_index.json"), encoding="utf-8") as fp:
            index = json.load(fp)
    except (OSError, ValueError, RecursionError) as exc:
        why = "it nests deeper than JSON is read" if isinstance(exc, RecursionError) else exc
        raise HostError(
            "failed", f"{label}: no model_index.json can be read in {where}: {why}"
        ) from None
    if not isinstance(index, dict):
        raise HostError("failed", f"{label}: model_index.json is not an object, in {where}")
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


#: The files of each component of a model, by its folder's name: None for
#: a component with no folder. A folder's on the disk (`_listing_of`), or a
#: repository's on the hub (`_hub_listing`), so that one check reads both.
Listing = Callable[[str], "list[str] | None"]


def _listing_of(folder: str) -> Listing:
    def names(component: str) -> list[str] | None:
        try:
            return os.listdir(os.path.join(folder, component))
        except OSError:
            return None

    return names


def _weights_among(names: list[str] | None) -> tuple[list[str], list[str]]:
    """A component's safetensors files, and its weight files of other kinds."""
    safe = sorted(n for n in names or [] if n.endswith(".safetensors"))
    other = sorted(
        n for n in names or [] if n.endswith(_WEIGHT_EXTS) and not n.endswith(".safetensors")
    )
    return safe, other


def _weights_of(folder: str, component: str) -> tuple[list[str], list[str]]:
    """A component's safetensors files, and its weight files of other kinds."""
    return _weights_among(_listing_of(folder)(component))


def _is_model(folder: str, component: str) -> bool:
    """A component with a ``config.json`` is a model, which has weights; a
    scheduler, a tokenizer or a feature extractor has its own config file."""
    return os.path.isfile(os.path.join(folder, component, "config.json"))


def _missing_weights(folder: str, index: dict[str, Any]) -> list[str]:
    """The components of the folder that are not all there: a folder that is
    missing, or a model's without a weight file. A download stopped before
    its end leaves such a folder."""
    return _missing_among(_listing_of(folder), index)


def _missing_among(listing: Listing, index: dict[str, Any]) -> list[str]:
    missing = []
    for component in _components(index):
        names = listing(component)
        if names is None:
            missing.append(component)
        elif "config.json" in names and not any(_weights_among(names)):
            missing.append(component)
    return missing


def _check_folder(folder: str, index: dict[str, Any], label: str, diffusers: Any) -> list[str]:
    """Refuse a model wfpy would not load as it is (``unsafe-model``): one
    whose pipeline or components are classes that diffusers and transformers
    do not define, which only code of the model's own would, or one with
    weights that are not safetensors (`_not_safetensors`: pickle's, which
    can run code, or another kind wfpy does not read). A model whose
    parts are not all there is not loaded either. The components to load."""
    return _check_listing(_listing_of(folder), index, label, diffusers, folder)


def _check_listing(
    listing: Listing, index: dict[str, Any], label: str, diffusers: Any, where: str
) -> list[str]:
    """`_check_folder` of a model's files as ``listing`` gives them: those of
    a folder, or of a repository on the hub (``wfpy models inspect``), whose
    weights are not fetched to be checked; ``where`` names it."""
    components = _check_classes(index, label, diffusers)
    unsafe = []
    files: list[str] = []
    for component in components:
        safe, other = _weights_among(listing(component))
        if other and not safe:
            unsafe.append(f"{_plain(component)} ({', '.join(_plain(o) for o in other)})")
            files += other
    if unsafe:
        raise HostError(
            "unsafe-model",
            f"{label}: the weights of {'; '.join(unsafe)} are not safetensors"
            + _not_safetensors(files),
        )
    missing = _missing_among(listing, index)
    if missing:
        raise HostError(
            "failed",
            f"{label}: weights are missing for {', '.join(map(_plain, missing))}, in {where}",
        )
    return list(components)


#: The weight files only pickle reads (PyTorch's, and a pickle file), by
#: their extension; and the other kinds a weight file's extension names.
_PICKLE_EXTS = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_OTHER_KINDS = {".gguf": "GGUF", ".onnx": "ONNX", ".msgpack": "Flax", ".h5": "Keras HDF5"}


def _not_safetensors(files: list[str]) -> str:
    """Why weights that are not safetensors are refused, from what they
    are: pickle's, which can run code as it reads them; or another kind,
    named where the extension says it, which wfpy does not read either."""
    pickled = [f for f in files if f.endswith(_PICKLE_EXTS)]
    kinds = sorted(
        {kind for f in files for ext, kind in _OTHER_KINDS.items() if f.endswith(ext)}
    )
    said = ", and wfpy reads safetensors and no other kind"
    if kinds:
        said = f" but {' and '.join(kinds)}" + said
    if pickled:
        said += (
            ", since only pickle reads them"
            if len(pickled) == len(files)
            else f"; only pickle reads {', '.join(map(_plain, pickled))}"
        )
    return said


def _check_classes(index: dict[str, Any], label: str, diffusers: Any) -> dict[str, tuple[Any, Any]]:
    """The part of `_check_folder` that reads ``model_index.json`` alone:
    the pipeline and each component a class that diffusers or transformers
    defines (``unsafe-model``). The components."""
    pipeline = index.get("_class_name")
    version = getattr(diffusers, "__version__", "")
    if not isinstance(pipeline, str) or not isinstance(getattr(diffusers, pipeline, None), type):
        raise HostError(
            "unsafe-model",
            f"{label}: diffusers {version} has no pipeline {pipeline!r}, which the model's "
            "model_index.json names. wfpy runs no code that comes with a model "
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
                f"{label}: neither diffusers nor transformers has {_plain(f'{library}.{cls}')}, "
                f"which the model's model_index.json names for {_plain(component)}. wfpy runs no "
                "code that comes with a model (trust_remote_code is never set)",
            )
    return components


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


def _weights_mb(
    folder: str,
    components: list[str],
    variant: str | None,
    itemsize: int,
    parts: dict[str, int] | None = None,
) -> int:
    """The memory the weights a load reads take once loaded, in MiB: their
    tensors' sizes, from each safetensors header, at the loaded dtype, a
    part's own where ``parts`` gives it (its bytes an element)."""
    total = 0
    for component in components:
        safe, _ = _weights_of(folder, component)
        size = (parts or {}).get(component, itemsize)
        for name in _chosen_weights(safe, variant):
            total += _tensor_bytes(os.path.join(folder, component, name), size)
    return int(round(total / _MIB))


def _part_bytes(parts: dict[str, str]) -> dict[str, int]:
    """The bytes an element of each part's dtype."""
    return {part: _DTYPE_BYTES[dtype] for part, dtype in parts.items()}


def _chosen_weights(safe: list[str], variant: str | None) -> list[str]:
    """The safetensors files of a component a load reads: the variant's,
    where it has them, else those of no variant."""
    chosen = [n for n in safe if _variant_of(n) == variant] if variant else []
    return chosen or [n for n in safe if _variant_of(n) is None]


#: The bytes of one element of each floating type a safetensors header
#: names, and of each dtype a table may ask for.
_FLOAT_BYTES = {"F64": 8, "F32": 4, "F16": 2, "BF16": 2}
_DTYPE_BYTES = {"float32": 4, "float16": 2, "bfloat16": 2}
_HEADER_LIMIT = 100 * _MIB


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
        return _header_bytes(_safetensors_header(path), itemsize)
    except (OSError, ValueError, KeyError, TypeError, struct.error):
        try:
            return os.path.getsize(path)
        except OSError:
            return 0


def _header_bytes(header: dict[str, Any], itemsize: int) -> int:
    """The bytes of the tensors a safetensors header lists (``dtype``,
    ``data_offsets``) once loaded at ``itemsize`` bytes an element for the
    floating ones: what a load counts of a file in the cache and
    ``inspect`` of a file on the hub."""
    total = 0
    for tensor in header.values():
        start, end = tensor["data_offsets"]
        stored = _FLOAT_BYTES.get(tensor["dtype"])
        total += (end - start) * itemsize // stored if stored else end - start
    return int(total)


def _process_memory(torch: Any, device: str) -> tuple[int, int] | None:
    """What PyTorch in this process holds of ``device`` and what its tensors
    take of it, in bytes; None where neither is known (a CPU). On CUDA, its
    caching allocator's reserved and allocated memory. On a Mac (``mps``),
    the Metal driver's allocation for the process
    (``torch.mps.driver_allocated_memory``: PyTorch's MPS cache included, and
    what MPS and MPSGraph allocate of their own) and the tensors'
    (``current_allocated_memory``, no cache in it)."""
    if torch is None:
        return None
    if device.startswith("cuda"):
        return int(torch.cuda.memory_reserved(device)), int(torch.cuda.memory_allocated(device))
    if device == "mps":
        mps = torch.mps
        return int(mps.driver_allocated_memory()), int(mps.current_allocated_memory())
    return None


def _torch_memory_now(torch: Any, device: str) -> str:
    """What PyTorch in this process holds of ``device``, in words; empty
    where that is not known."""
    if torch is None:
        return ""
    if device == "mps":
        # What the MPS allocator holds, cache included; the unified
        # memory's other users are not in it.
        held = int(torch.mps.driver_allocated_memory()) // _MIB
        return f"PyTorch in the model's process holds {held:,} MB of the Mac's memory (mps) now"
    if not device.startswith("cuda"):
        return ""
    held = int(torch.cuda.memory_reserved(device)) // _MIB
    return f"PyTorch in the model's process holds {held:,} MB of {device} now"


def _device_said(device: str) -> str:
    """A device as a line says what is held of it."""
    return "the Mac's memory (mps)" if device == "mps" else "the device"


class _Peak:
    """What a generation adds to what PyTorch in the model's process holds,
    for the model's figure (``call_mb``) and the budget's check. On CUDA, the
    caching allocator's peak statistics since the call began. On a Mac
    (``mps``), which keeps none, the Metal driver's allocation for the
    process, read before the call, at each step's end and at the
    generation's end: PyTorch's MPS allocator keeps a block a tensor gave
    back for a later tensor until its cache is emptied, so the reading at
    the end holds the decode's peak, and the reading at a step's end a
    step's peak that the allocator gave back to the system before the end,
    past its low watermark. A video's ports are each the same call, whose
    blocks the next port takes from the cache: the reading at the end holds
    every port's decode. Elsewhere nothing is measured."""

    def __init__(self, torch: Any, device: str) -> None:
        self.torch = torch
        self.device = device
        self.cuda = device.startswith("cuda")
        self.mps = device == "mps"
        self.measured = self.cuda or self.mps
        self.before = 0
        self.top = 0
        self.begin()

    def begin(self) -> None:
        """Measure from now."""
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats(self.device)
            self.before = int(self.torch.cuda.memory_allocated(self.device))
        elif self.mps:
            self.before = self.top = int(self.torch.mps.driver_allocated_memory())

    def sample(self) -> None:
        if self.mps:
            self.top = max(self.top, int(self.torch.mps.driver_allocated_memory()))

    def added_mb(self) -> int:
        """What the generation added: on CUDA to what was allocated, on a
        Mac to what the driver had allocated for the process."""
        if self.cuda:
            peak = int(self.torch.cuda.max_memory_allocated(self.device))
            return max(0, peak - self.before) // _MIB
        self.sample()
        return max(0, self.top - self.before) // _MIB

    def held(self) -> tuple[int, int | None]:
        """What the process held at the peak, and what its tensors took of
        it (not known on a Mac), in MB."""
        if self.cuda:
            return (
                int(self.torch.cuda.max_memory_reserved(self.device)) // _MIB,
                int(self.torch.cuda.max_memory_allocated(self.device)) // _MIB,
            )
        self.sample()
        return self.top // _MIB, None


def _held_after(past: dict[str, Any], torch: Any, device: str) -> None:
    """What a generation past the budget holds once its cache is given
    back, said in its message."""
    after = ((_process_memory(torch, device) or (0, 0))[0]) // _MIB
    past["heldAfterMb"] = after
    past["message"] += (
        f"; it gave PyTorch's cache back after the generation, and holds {after:,} MB "
        f"of {_device_said(device)} now"
    )


def _gives_its_cache_back(host: Any, peak: _Peak) -> bool:
    """Whether a model's process gives PyTorch's cache back after each
    generation, within the budget too. On a Mac (``mps``), whose memory is
    the machine's own. Under ``memory_mb``, which counts each loaded model as
    its weights and the largest generation once: each model has a process of
    its own, and a cache each idle process kept would be room no count sees
    (a host of ``memory_mb = 20000`` with three models of Vega at 1024 by 1024
    went past 29 GB of a GV100 by nvidia-smi, each process keeping some 6 GB
    of its last generation). On CUDA without it, the reading of the device
    before a load has each process give its cache back (``device`` with
    ``trim``), and the cache is the next generation's."""
    return peak.mps or (peak.cuda and getattr(host, "memory_mb", None) is not None)


def _past_the_budget(host: Any, torch: Any, device: str, peak: _Peak) -> dict[str, Any] | None:
    """Whether the generation that has just ended took the host past its
    budget, which ``Host.make_room`` holds a load to and no generation is
    refused for (its size is known once it has run): the figures, and a
    message that says them, or None. The measure is the memory PyTorch in the
    model's process held of ``device`` at the generation's peak (reserved:
    what the device gave PyTorch, its cache and the model's weights
    included), not what it had allocated in it: at 2048 by 2048, Vega's
    generation allocated 15,633 MB at its peak and held 26,548. It leaves out
    the process's CUDA context, which nvidia-smi shows on top (366 to 612 MiB
    on a Volta GPU). With ``memory_mb``: that peak, and what the host's other
    model processes held as they last said it (``othersMb``), above it. Without
    it: the device's memory left free at that peak below ``headroom_mb``;
    the free memory is read now, after the peak, and a program that took or
    gave back memory meanwhile moves the figure by as much. The peak is the
    one since this generation began, in the model's own process, and holds
    the cache that an earlier generation of the model inside
    the budget left. A generation past the budget gives the cache back once
    its outputs are written (``generate``), so the next one's peak is its
    own. On a Mac (``mps``) the measure is the Metal driver's allocation for
    the process (``_Peak``), checked against ``memory_mb`` only: the device
    gives no free memory to hold ``headroom_mb`` to."""
    held, allocated = peak.held()
    if allocated is None:
        said_peak = (
            f"PyTorch in the model's process held {held:,} MB of {_device_said(device)} at "
            "this generation's peak, the model's weights included"
        )
    else:
        said_peak = (
            f"PyTorch in the host held {held:,} MB of the device at this generation's peak "
            f"({allocated:,} MB of it allocated), the loaded models' weights included"
        )
    figures: dict[str, Any] = {"peakMb": held, "device": device}
    if allocated is not None:
        figures["allocatedMb"] = allocated
    if host.memory_mb is not None:
        limit = int(host.memory_mb)
        # The host's other models, each in a process of its own, as their
        # processes last said (``Host.others_mb``).
        others = int(getattr(host, "others_mb", 0) or 0)
        over = held + others - limit
        if over <= 0:
            return None
        said = f"host '{host.name}' ({device}) went past memory_mb = {limit:,} by {over:,} MB: "
        said += said_peak
        if others:
            said += f", and the host's other models' processes held {others:,} MB"
            figures["othersMb"] = others
        return {
            "setting": "memory_mb",
            "limitMb": limit,
            "overMb": over,
            **figures,
            "message": said,
        }
    if not peak.cuda:
        return None
    free, _total = torch.cuda.mem_get_info(device)
    left = int((int(free) + int(torch.cuda.memory_reserved(device))) // _MIB) - held
    limit = int(host.headroom_mb)
    over = limit - left
    if over <= 0:
        return None
    said = (
        f"host '{host.name}' ({device}) left {max(left, 0):,} MB of the device free at this "
        f"generation's peak, {over:,} MB less than headroom_mb = {limit:,}: {said_peak}"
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


def _not_called_again(exc: Any) -> None:
    """Mark an out-of-memory error the pipeline's own call raised, as a
    ``HostError`` is (``untrusted``): the host releases the model. One raised
    elsewhere in a generation (an output's writing) says nothing of the
    pipeline, and the model is kept."""
    exc.untrusted = True


def _oom_message(
    host: Host,
    device: str,
    doing: str,
    name: str,
    exc: BaseException,
    model: Any = None,
    *,
    video: bool = False,
    advice: str = "",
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
    if advice:
        return head + advice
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


class ClassRefused(HostError):
    """A load's refusal of the class a model names, for what an agent asks
    of it (`_check_class`), with what a check says of it: its ``kind``
    (``inputs``, ``task``) and its facts (``refusedAtLoadParts``), the
    ``case`` first."""

    def __init__(self, message: str, case: str, kind: str = "task", **facts: Any) -> None:
        super().__init__("unsupported-pipeline", message)
        self.kind = kind
        self.facts: dict[str, Any] = {"case": case, **facts}


def _check_cancellable(pipe: Any, label: str) -> None:
    """Refuse a pipeline that cannot be cancelled between its steps: its
    call takes no ``callback_on_step_end``."""
    if "callback_on_step_end" not in _call_parameters(pipe):
        raise ClassRefused(
            f"{label}: {_class_name(pipe)} takes no callback_on_step_end, so a generation "
            "could not be cancelled between its steps, and wfpy runs only pipelines that can be",
            "not-cancellable",
        )


def _check_sound_cancellable(pipe: Any, label: str) -> None:
    """Refuse a sound pipeline that cannot be cancelled between its steps:
    its call takes neither ``callback_on_step_end`` nor the older
    ``callback`` with ``callback_steps`` (Stable Audio's, AudioLDM's)."""
    params = _call_parameters(pipe)
    if "callback_on_step_end" in params or ("callback" in params and "callback_steps" in params):
        return
    raise ClassRefused(
        f"{label}: wfpy cannot run this model: it could not be stopped part way through a "
        f"sound. Choose another sound model. Detail: the call of {_class_name(pipe)} takes "
        "neither callback_on_step_end nor callback with callback_steps",
        "not-cancellable",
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


#: The arguments of a sound pipeline's call that take its length in
#: seconds (``options["seconds"]``): Stable Audio's ``audio_end_in_s``,
#: AudioLDM's and MusicLDM's ``audio_length_in_s``, LongCat's
#: ``audio_duration_s``, ACE-Step's ``audio_duration``, Stable Audio 3's
#: ``duration``. The drift check holds each to a class of diffusers.
_SECONDS_ARGUMENTS = (
    "audio_end_in_s",
    "audio_length_in_s",
    "audio_duration_s",
    "audio_duration",
    "duration",
)


def _makes_sound(pipe: Any) -> bool:
    """Whether a pipeline (or its class) makes sounds: its call takes a
    length in seconds, and no frame count."""
    params = _call_parameters(pipe)
    return not _makes_frames(pipe) and any(arg in params for arg in _SECONDS_ARGUMENTS)


def _medium_of(named: Any) -> str:
    """What a pipeline class makes: ``video``, ``audio`` or ``image``."""
    return "video" if _makes_frames(named) else "audio" if _makes_sound(named) else "image"


def _check_kind(named: Any, kind: str, label: str) -> None:
    """Refuse (``unsupported-pipeline``) the class a model names for an
    agent of ``kind``: it must make what the agent's output ports are, and
    a video or a sound agent's, whose call is its own, must take what an
    agent gives (`_check_inputs_given`) and be cancellable between its
    steps. An image agent's call is the auto class's (`_check_class`)."""
    makes = _medium_of(named)
    if makes != kind:
        if kind == "audio":
            what = "a video model" if makes == "video" else "an image model"
            said = (
                f"the agent's output ports are sounds, but this is {what} ({named.__name__}). "
                f"Give the agent a sound model, or output ports of {makes}s."
            )
        elif makes == "audio":
            said = (
                f"the model is a sound model ({named.__name__}), and the agent's output ports are "
                f"{kind}s: give the agent audio output ports ({', '.join(AUDIO_EXTS)})"
            )
        elif makes == "video":
            said = (
                f"the model is a video model ({named.__name__}), and the agent's output ports are "
                "images: give the agent video output ports (.mp4, .gif)"
            )
        else:
            said = (
                f"{_class_name(named)} makes images, not videos (its call takes no "
                "num_frames): give the agent image output ports, or name a video model"
            )
        raise ClassRefused(f"{label}: {said}", "makes", makes=makes)
    if kind == "image":
        return
    _check_inputs_given(named, _class_name(named), label)
    if kind == "audio":
        _check_sound_cancellable(named, label)
    else:
        _check_cancellable(named, label)


def _check_class(diffusers: Any, name: str, task: str, label: str) -> Any:
    """The one rule of the class ``name`` a model names, for an agent of
    ``task`` (`HUB_TASKS`: what it makes, and from what): the class its call
    is, or `ClassRefused`. No weight and no config is read, so the load, the
    check of the cache, the look on the hub before a download
    (`refused_before_load`), ``inspect`` and ``search`` all ask it. An image
    agent's model is loaded by diffusers' auto class for text to image, and
    its form for a picture made by ``from_pipe``: a class without one is
    refused. A picture given to a video class whose call takes none is
    another rule's (`_reference_refused`), which reads the model's configs."""
    named = getattr(diffusers, name)
    kind = HUB_TASKS[task][1]
    if kind != "image" and _medium_of(named) == "image":
        if _auto_class(diffusers, "text-to-image", name) is None:
            # Nothing says that it makes images: a video class whose call
            # takes no frame count (Wan Animate) is read so too.
            _check_inputs_given(named, name, label)
            raise ClassRefused(
                f"{label}: {name} makes no {kind} in a way wfpy knows (its call takes no "
                f"{'length in seconds' if kind == 'audio' else 'num_frames'}): name another model",
                "makes",
                makes=None,
            )
    _check_kind(named, kind, label)
    if kind == "video":
        image = _call_parameters(named).get("image")
        if (
            task == "text-to-video"
            and image is not None
            and image.default is inspect.Parameter.empty
        ):
            raise ClassRefused(
                f"{label}: {name} makes a video from an image: give the agent an image input, "
                "the video's first frame",
                "needs-picture",
            )
        return named
    if kind != "image":
        return named
    made = _auto_class(diffusers, "text-to-image", name)
    _check_inputs_given(made or named, name, label)
    if made is None:
        raise ClassRefused(
            f"{label}: diffusers has no text-to-image pipeline for it ({name})",
            "not-text-to-image",
            fromPicture="image" in _call_parameters(named),
        )
    _check_cancellable(made, label)
    if task != "text-to-image":
        formed = _auto_class(diffusers, task, made.__name__)
        if formed is None:
            raise ClassRefused(
                f"{label}: diffusers has no {task} pipeline for {made.__name__}, "
                f"which an agent with {_FORM_INPUTS[task]} makes of it",
                "no-such-form",
                form=task,
            )
        made = formed
    return made


def _own_task(named: Any) -> str:
    """The task a class is asked where no agent asks one (``models list
    --check``, a pull): what it makes, from what its call must be given."""
    makes = _medium_of(named)
    if makes != "video":
        return "text-to-audio" if makes == "audio" else "text-to-image"
    image = _call_parameters(named).get("image")
    needs = image is not None and image.default is inspect.Parameter.empty
    return IMAGE_TO_VIDEO if needs else "text-to-video"


def _tasks_run(diffusers: Any, index: dict[str, Any]) -> list[str]:
    """The tasks the class of a model's ``index`` runs (`_check_class`), as
    a note of the model keeps them (`_note_ready`): of what it makes only."""
    name = str(index.get("_class_name"))
    named = getattr(diffusers, name, None)
    if not isinstance(named, type):
        return []
    runs = []
    for task, (_tag, kind) in HUB_TASKS.items():
        if kind == _medium_of(named):
            try:
                _check_class(diffusers, name, task, "")
            except HostError:
                continue
            runs.append(task)
    return runs


#: The arguments of a pipeline's call that an agent of wfpy can give: its
#: prompt, its reference picture, and its mask.
_GIVEN_ARGUMENTS = ("prompt", "image", "mask_image")

#: What the signature of a class's call does not say, and no other rule of
#: the load refuses: the call has a default for the argument and raises where
#: it is None, whatever else it is given (the library's line is beside the
#: entry), so that it would fail after every weight is read. All else is read
#: from the library itself (`_check_class`). The drift check holds the table
#: to the source of each class's call and its ``check_inputs``
#: (`tests/manual/check_real_model.py`, `_never_given_hold`).
NEVER_GIVEN: dict[str, tuple[str, ...]] = {
    # `if latents is None or keyframes_latents is None or keyframe_positions
    # is None or audio_latents is None: raise ValueError`
    "LTX2DFRTemporalRefinePipeline": ("latents", "keyframes_latents", "audio_latents"),
    # `if audio is None: raise ValueError`
    "StableAudio3AudioToAudioPipeline": ("audio",),
    "StableAudio3InpaintPipeline": ("audio",),
}

#: What a class whose call takes no ``prompt`` is for, where its name says
#: it: words for the person only, no rule (`_check_inputs_given` reads the
#: call).
WHAT_IT_DOES: dict[str, str] = {
    "LDMSuperResolutionPipeline": "It enlarges a picture.",
    "LTX2LatentUpsamplePipeline": "It enlarges a video.",
    "LTXLatentUpsamplePipeline": "It enlarges a video.",
    "MarigoldDepthPipeline": "It measures the depth in a picture.",
    "MarigoldIntrinsicsPipeline": "It separates a picture into its materials and its light.",
    "MarigoldNormalsPipeline": "It finds which way each surface in a picture faces.",
    "RePaintPipeline": "It repaints a part of a picture.",
    "ShapEImg2ImgPipeline": "It makes a 3D object from a picture.",
    "StableDiffusionImageVariationPipeline": "It makes variations of a picture.",
    "StableVideoDiffusionPipeline": "It makes a video from a picture alone.",
    "UnCLIPImageVariationPipeline": "It makes variations of a picture.",
    "VersatileDiffusionImageVariationPipeline": "It makes variations of a picture.",
}


def listed(names: Any) -> str:
    """Names as a person reads them: ``'a'``, ``'a' and 'b'``, ``'a', 'b'
    and 'c'``."""
    quoted = [f"'{name}'" for name in names]
    return " and ".join([", ".join(quoted[:-1]), quoted[-1]] if len(quoted) > 1 else quoted)


def _check_inputs_given(called: Any, name: str, label: str) -> None:
    """Refuse a model whose call, of the class ``called``, needs an input
    no agent gives (`_arguments_never_given`), or takes no prompt, which
    wfpy's call always gives; ``name`` is the class the model names."""
    needs = _arguments_never_given(called)
    if needs:
        only = "a sound model only a prompt" if _makes_sound(called) else (
            "a model only a prompt, a picture or a mask"
        )  # fmt: skip
        said = f"This model needs {listed(needs)}. wfpy's diffusers engine can give {only}."
        case, detail = "never-given", f"{name}'s call raises without {listed(needs)}"
    elif "prompt" not in _call_parameters(called):
        said = "This model takes no prompt, and a wfpy agent always gives one."
        said = f"{said} {WHAT_IT_DOES.get(name, '')}".rstrip()
        case, detail = "no-prompt", f"{name}'s call takes no prompt"
    else:
        return
    raise ClassRefused(
        f"{label}: {said} Choose another model. Detail: {detail}.",
        case, "inputs", reason=said, arguments=needs,
    )  # fmt: skip


def _arguments_never_given(called: Any) -> list[str]:
    """The arguments a class's call cannot do without and that no agent of
    wfpy gives: those its signature has no default for (Cosmos 2.5
    Transfer's ``controls``, Lucy Edit's ``video``), and those of
    `NEVER_GIVEN`; such a call fails at once, after every weight is read. A
    sound agent gives a prompt alone. ``options["extra"]`` gives a call
    text, numbers and lists of them (`_extra_gives`), so an argument of such
    a type is not counted, but of a class that takes a ``prompt`` only: any
    other fails whatever ``extra`` says."""
    given = ("prompt",) if _makes_sound(called) else _GIVEN_ARGUMENTS
    params = _call_parameters(called)
    needs = [
        name
        for name, param in params.items()
        if name != "self"
        and param.kind not in (param.VAR_POSITIONAL, param.VAR_KEYWORD)
        and param.default is inspect.Parameter.empty
        and name not in given
        and not ("prompt" in params and _extra_gives(param.annotation))
    ]
    return [*needs, *(a for a in NEVER_GIVEN.get(_class_name(called), ()) if a not in needs)]


def _extra_gives(annotation: Any) -> bool:
    """Whether ``options["extra"]`` can carry an argument of this type:
    text, a number, or a list of them, as JSON has them."""
    if annotation is inspect.Parameter.empty:
        return False
    text = annotation if isinstance(annotation, str) else inspect.formatannotation(annotation)
    text = re.sub(r"typing\.|\s|'|\"", "", text).replace("List[", "list[")
    text = re.sub(r"^Optional\[(.*)\]$|^Union\[(.*)\]$", lambda m: m[1] or m[2], text)
    simple = r"(str|int|float|bool)"
    one = rf"({simple}|list\[{simple}\]|list\[list\[{simple}\]\])"
    return re.search(rf"(^|[|,]){one}($|[|,])", text) is not None


def _found(module: str) -> bool:
    """Whether ``module`` can be imported, a dotted name whose parent is
    missing included."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


def _check_tokenizers(
    host: Host, folder: str, index: dict[str, Any], label: str, listing: Listing | None = None
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a model with a
    tokenizer that ships only a SentencePiece file (``spiece.model`` and no
    ``tokenizer.json``: T5's, as CogVideoX's) on an interpreter without the
    packages transformers reads such a file through. transformers would say
    that ``tiktoken`` is required, after a fallback it takes when it cannot
    read the file, which names neither of them."""
    names_of = listing or _listing_of(folder)
    for component, (_library, cls) in _components(index).items():
        if "Tokenizer" not in str(cls):
            continue
        names = names_of(component)
        if names is None:
            continue
        pieces = sorted(n for n in names if n.endswith(".model"))
        if "tokenizer.json" in names or not pieces:
            continue
        missing = [dist for module, dist in _SENTENCEPIECE_NEEDS if not _found(module)]
        if not missing:
            continue
        are = "is" if len(missing) == 1 else "are"
        said = InParts(
            ("", f"{label}: "),
            ("reason", f"this host cannot read the model's tokenizer: its {component} is a "
             f"SentencePiece file ({component}/{pieces[0]}) with no tokenizer.json, which "
             f"transformers reads only through {' and '.join(missing)}; "
             f"{'it' if len(missing) == 1 else 'they'} {are} not installed for the interpreter of "
             f"host '{host.name}' ({sys.executable})"),
            ("", ": "),
            ("fix", f"install wfpy[local] in it (or {' '.join(missing)}, where wfpy is not "
             "installed)"),
            case="tokenizer", packages=missing, python=_this_python(), command=_pip(missing),
        )  # fmt: skip
        raise HostError("engine-missing", said)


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
            f"the {role} image cannot be read as an image: {path}. Detail: "
            f"{type(exc).__name__}: {exc}",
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
            f"the {role} image is of floating-point values (Pillow's mode F, here from {low:g} "
            f"to {high:g}), and wfpy cannot know which value is white: {convert}. The image is "
            f"{path}",
        )
    if image.mode != "I":
        image = image.convert("I")
    low, high = image.getextrema()
    if low < 0 or high > 65535:
        raise HostError(
            "bad-input",
            f"the {role} image is of 32-bit integers from {low} to {high} (Pillow's mode I), "
            "beyond the 0 to 65535 of a 16-bit image, and wfpy cannot know which value is white: "
            f"{convert}. The image is {path}",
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
    takes = " or ".join(_sides_taken(width, height, factor))
    raise HostError(
        "bad-options",
        f"{type(pipe).__name__} makes {made} whose width and height divide by {factor}, and "
        f"size = {width}x{height} does not: give {takes}",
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


#: The options the engine maps onto a sound pipeline's call.
_AUDIO_OPTIONS = ("seconds", "steps", "guidance", "shift", "extra")
#: The longest sound a request may ask of a port, in seconds: a bound on
#: what one generation writes (`SOUND_MAX_BYTES` holds the file's), far
#: above any model's own (Stable Audio Open's is 47.55 s).
SOUND_MAX_SECONDS = 600
#: The most bytes one sound's samples may take (16-bit): 600 s of 8
#: channels at 48 kHz is 460,800,000.
SOUND_MAX_BYTES = 512 * 1024 * 1024
#: The most seconds ffmpeg may take to write one sound in a compressed
#: format.
SOUND_ENCODE_S = 300


def _audio_call(
    pipe: Any,
    request: dict[str, Any],
    options: dict[str, Any],
    output: dict[str, Any],
    device: str,
    torch: Any,
) -> dict[str, Any]:
    """The call of a sound pipeline that makes one output, by the call's
    signature: its length in seconds under the argument its class takes
    (`_SECONDS_ARGUMENTS`; the pipeline's own length where the agent gives
    none), steps, guidance, the negative prompt, one waveform, its own
    seed. An option the call does not take is refused."""
    params = _call_parameters(pipe)
    name = type(pipe).__name__
    call: dict[str, Any] = {"prompt": str(request.get("prompt") or "")}

    def put(arg: str, value: Any, given_by: str) -> None:
        if arg not in params:
            raise HostError("bad-options", f"{name} takes no {arg}, which {given_by} gives")
        call[arg] = value

    if request.get("negativePrompt") is not None:
        put("negative_prompt", str(request["negativePrompt"]), "the negative prompt")
    if "seconds" in options:
        seconds = float(options["seconds"])
        if not 0 < seconds <= SOUND_MAX_SECONDS:
            raise HostError(
                "bad-options",
                f"the agent asks for {seconds:g} seconds of sound (options['seconds']). wfpy "
                f"makes more than 0 and at most {SOUND_MAX_SECONDS}. Ask for "
                f"{SOUND_MAX_SECONDS} or less.",
            )
        arg = next(a for a in _SECONDS_ARGUMENTS if a in params)
        call[arg] = seconds
    if "steps" in options:
        put("num_inference_steps", int(options["steps"]), "options['steps']")
    if "guidance" in options:
        put("guidance_scale", float(options["guidance"]), "options['guidance']")
    if "num_waveforms_per_prompt" in params:
        call["num_waveforms_per_prompt"] = 1
    call["generator"] = torch.Generator(device=device).manual_seed(int(output["seed"]))
    if "output_type" in params:
        # A tensor: its samples scaled and interleaved by PyTorch (`_sound_samples`).
        call["output_type"] = "pt"
    _put_extra(call, params, name, options)
    return call


def _check_sound_length(pipe: Any, name: str, options: dict[str, Any]) -> None:
    """Refuse (``bad-options``), before the call, a length past the model's
    longest sound (`longest_sound`, from the loaded pipeline's configs): the
    pipeline would refuse it in its own words."""
    if "seconds" not in options:
        return

    def configs() -> tuple[Any, list[Any], Any]:
        transformer = getattr(pipe, "transformer", None)
        vae = getattr(pipe, "vae", None)
        return None, [getattr(transformer, "config", None) or {}], getattr(vae, "config", {})

    try:
        longest = longest_sound(name, configs)
    except ConfigNotRead:
        return
    seconds = float(options["seconds"])
    if longest is not None and seconds > longest[0]:
        most = _seconds_said(longest[0])
        raise HostError(
            "bad-options",
            f"the model makes at most {most} seconds of sound, and the agent asks for "
            f"{seconds:g} (options['seconds']). Ask for {most} or less. Detail: {longest[1]}",
        )


def _default_of(pipe: Any, arg: str) -> Any:
    """The default of an argument of a pipeline's call, or None."""
    param = _call_parameters(pipe).get(arg)
    if param is None or param.default is inspect.Parameter.empty:
        return None
    return param.default


def _sampling_rate(pipe: Any) -> int:
    """The rate of a sound pipeline's waveforms: its VAE's (Stable Audio's
    ``AutoencoderOobleck.sampling_rate``, its config's), else its vocoder's
    (AudioLDM's)."""
    for part in ("vae", "vocoder"):
        module = getattr(pipe, part, None)
        if module is None:
            continue
        rate = getattr(module, "sampling_rate", None)
        if rate is None:
            config = getattr(module, "config", None)
            rate = getattr(config, "sampling_rate", None)
            if rate is None and isinstance(config, dict):
                rate = config.get("sampling_rate")
        if isinstance(rate, int) and rate > 0:
            return rate
    raise HostError(
        "unsupported-pipeline",
        f"{type(pipe).__name__} says no sampling rate (its vae's or vocoder's sampling_rate), so "
        "its sound could not be written",
    )


class _Sound:
    """One sound as the writer takes it: its channels, its samples a channel,
    whether every sample was finite, its loudest sample (of a full scale of
    1), and its 16-bit little-endian samples, interleaved (left, right,
    left, ...), as a WAV's ``data`` holds them."""

    def __init__(self, channels: int, length: int, finite: bool, loudest: float) -> None:
        self.channels, self.length = channels, length
        self.finite, self.loudest = finite, loudest
        self.pcm = b""


def _sound_samples(waveform: Any, output: dict[str, Any], name: str, torch: Any) -> _Sound:
    """One waveform of a call's ``audios`` (a tensor of (channels, samples),
    or (samples,) for a mono pipeline, AudioLDM's), its size checked before
    anything is converted (``SOUND_MAX_BYTES``), clamped to the full scale,
    scaled to 16 bits, rounded (half to even), and interleaved by PyTorch:
    no Python number is made of a sample."""
    if not hasattr(waveform, "numel"):
        waveform = torch.as_tensor(waveform)
    if waveform.dim() == 1:
        waveform = waveform.unsqueeze(0)
    port = output.get("port")
    if waveform.dim() != 2:
        raise HostError(
            "failed",
            f"{name} made a sound of the shape {tuple(waveform.shape)} for output {port!r}, "
            "which wfpy does not read as channels of samples, so nothing was saved",
        )
    count, length = (int(n) for n in waveform.shape)
    if count * length == 0:
        raise HostError("failed", f"{name} made an empty sound for output {port!r}")
    if count * length * 2 > SOUND_MAX_BYTES:
        raise HostError(
            "bad-options",
            f"the sound for output {port!r} is {count * length * 2 // (1024 * 1024)} MiB, more "
            f"than the {SOUND_MAX_BYTES // (1024 * 1024)} MiB wfpy writes, so nothing was saved. "
            "Ask for fewer seconds in options['seconds'].",
        )
    read = waveform.detach().float().cpu()
    finite = bool(torch.isfinite(read).all())
    loudest = float(read.abs().max()) if finite else 0.0
    sound = _Sound(count, length, finite, loudest)
    if finite and loudest > SILENT:
        scaled = (read.clamp(-1.0, 1.0) * 32767).round().to(torch.int16)
        sound.pcm = scaled.T.contiguous().numpy().astype("<i2", copy=False).tobytes()
    return sound


def _check_sound(sound: _Sound, output: dict[str, Any], model: Any, name: str, rate: int) -> None:
    """Refuse (``blank-output``) a sound whose samples are not finite (the
    model broke down at its dtype) or are all silent (a prompt or seed
    that gives nothing, or the same breakdown where the pipeline makes zeros
    of it). The model is kept; nothing is written."""
    if sound.finite and sound.loudest > SILENT:
        return
    table = _name_of(model)
    port = output.get("port")
    dtype = _dtype_of(model)
    detail = (
        f"Detail: {name} made {sound.channels} channels of {sound.length / rate:g} s at {rate} "
        f"Hz, the loudest sample {sound.loudest:g}, at {dtype}"
    )
    if not sound.finite:
        cure = (
            f'Set dtype = "float32" in [models.{table}].'
            if dtype != "float32"
            else "Try another prompt or seed."
        )
        said = f"the model broke down at {dtype} for output {port!r}, so nothing was saved. {cure}"
    else:
        said = f"the model made only silence for output {port!r}, so nothing was saved. "
        said += "Try another prompt or seed."
        if dtype != "float32":
            said += f' If it happens every time, set dtype = "float32" in [models.{table}].'
    raise HostError("blank-output", f"{said} The model stays loaded. {detail}")


#: The loudest sample, of a full scale of 1, below which a sound is silence:
#: one step of a 16-bit file.
SILENT = 1.0 / 32768


def _check_sound_writer(host: Host, outputs: list[dict[str, Any]]) -> None:
    """Refuse (``engine-missing``), before any step, a .flac, .mp3 or .ogg
    output on an interpreter without imageio-ffmpeg's ffmpeg, which writes
    them; a .wav is written by the standard library."""
    exts = sorted(
        {str(o.get("ext") or os.path.splitext(str(o.get("path")))[1]).lower() for o in outputs}
        - {".wav"}
    )
    if not exts:
        return
    try:
        importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
        return
    except Exception as exc:  # noqa: BLE001 - said as the detail
        why = f"{type(exc).__name__}: {_first_line(exc)}"
    cannot = f"model host '{host.name}' cannot write a {' or '.join(exts)} file"
    instead = "give the output port the extension .wav, which wfpy writes itself"
    if _found("imageio_ffmpeg"):
        raise HostError("engine-missing", _no_ffmpeg(cannot, instead, why))
    command = _pip(["imageio-ffmpeg"])
    said = InParts(
        ("reason", f"{cannot}: it has no ffmpeg."),
        ("", " "),
        ("fix", f"Install it with: {command}, or {instead}."),
        ("", " Detail: "),
        ("detail", why),
        case="sound-writer", packages=["imageio-ffmpeg"], python=_this_python(), command=command,
    )  # fmt: skip
    raise HostError("engine-missing", said)


def _no_ffmpeg(cannot: str, instead: str, why: str) -> InParts:
    """A sound or a video that is not written for want of an ffmpeg, though the
    package that brings one is installed: to install the package again would
    not mend it, and no command is given."""
    return InParts(
        ("reason", f"{cannot}: the package imageio-ffmpeg is installed there, and gives no "
         "ffmpeg."),
        ("", " "),
        ("fix", "Install ffmpeg on that machine, or name one with IMAGEIO_FFMPEG_EXE in the "
         f"host's env, or {instead}."),
        ("", " Detail: "),
        ("detail", why),
        case="no-ffmpeg", python=_this_python(),
    )  # fmt: skip


def sound_parts(path: str) -> list[str]:
    """The hidden parts a sound at ``path`` is written through
    (`_write_sound`): its WAV, and the file ffmpeg makes of it. A firing
    that does not deliver its sound removes them, with the sound's own
    path, whoever made them (``_generation_runtime``)."""
    folder, base = os.path.split(path)
    ext = os.path.splitext(path)[1].lower()
    return [os.path.join(folder, f".{base}.wfpy-part{e}") for e in dict.fromkeys((".wav", ext))]


#: How often the writer looks at the cancel while ffmpeg runs.
SOUND_ENCODE_POLL_S = 0.1


def _ended_with_this_thread() -> Callable[[], None] | None:
    """On Linux, what a child calls before it runs its program so that the
    kernel kills it when the thread that started it ends (prctl
    ``PR_SET_PDEATHSIG``): ffmpeg dies with a worker killed outright. The
    function is found before the fork, so the child calls into C only."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None

    def ask() -> None:
        prctl(_PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0)

    return ask


def _encode_sound(
    ffmpeg: str, part: str, made: str, facts: str, port: Any, ext: str,
    cancelled: Callable[[], bool],
) -> None:  # fmt: skip
    """Make ``made`` of the WAV ``part`` by ffmpeg, its comment ``facts``.
    ffmpeg is the worker's child, in its process group (a kill of the
    host's group ends it), and on Linux killed by the kernel when the
    worker's thread ends; the writer kills it at a cancel (looked at every
    `SOUND_ENCODE_POLL_S`), past `SOUND_ENCODE_S`, and at any error. Its
    command (which holds the prompt) is in no message; its error text is
    read as UTF-8 with replacement."""
    import subprocess

    proc = subprocess.Popen(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-nostdin", "-y", "-i", part,
         "-metadata", f"comment={facts}", made],
        stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE,
        preexec_fn=_ended_with_this_thread(),
    )  # fmt: skip
    deadline = time.monotonic() + SOUND_ENCODE_S
    try:
        while True:
            try:
                _, err = proc.communicate(timeout=SOUND_ENCODE_POLL_S)
                break
            except subprocess.TimeoutExpired:
                if cancelled():
                    raise Cancelled() from None
                if time.monotonic() > deadline:
                    raise HostError(
                        "failed",
                        f"the host's ffmpeg did not finish writing the {ext} file for output "
                        f"{port!r} within {SOUND_ENCODE_S} seconds, so nothing was saved. Give "
                        "the port the extension .wav, which wfpy writes itself.",
                    ) from None
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    if proc.returncode != 0 or not os.path.isfile(made):
        said = (err or b"").decode("utf-8", "replace").strip().splitlines()
        raise HostError(
            "failed",
            f"the host's ffmpeg could not write the {ext} file for output {port!r}, so nothing "
            f"was saved. Give the port the extension .wav, which wfpy writes itself. Detail: "
            f"ffmpeg ended with {proc.returncode}: {said[-1] if said else 'no error text'}",
        )


def _write_sound(
    sound: _Sound,
    rate: int,
    output: dict[str, Any],
    request: dict[str, Any],
    options: dict[str, Any],
    label: str,
    steps: Any,
    cancelled: Callable[[], bool],
) -> dict[str, Any]:
    """Write one sound at the path the request gives: a 16-bit WAV of its
    samples at ``rate`` by the standard library, with the generation's
    facts in its ``LIST``/``ICMT`` chunk; a .flac, .mp3 or .ogg made of it by
    imageio-ffmpeg's ffmpeg (`_encode_sound`), the facts its ``comment``.
    Written beside its name as a hidden part and renamed (`sound_parts`),
    so that a path is a whole file or none."""
    import wave

    path = str(output["path"])
    ext = os.path.splitext(path)[1].lower()
    facts = json.dumps(
        {
            "model": label,
            "prompt": request.get("prompt", ""),
            "negativePrompt": request.get("negativePrompt"),
            "seed": int(output["seed"]),
            "steps": steps,
            "port": output.get("port"),
            **{key: options[key] for key in ("seconds", "guidance", "extra") if key in options},
            **(request.get("parameters") or {}),
        },
        sort_keys=True,
    )
    part, made = (sound_parts(path) + [""])[:2]
    length, count = sound.length, sound.channels
    try:
        with wave.open(part, "wb") as out:
            out.setnchannels(count)
            out.setsampwidth(2)
            out.setframerate(rate)
            out.writeframes(sound.pcm)
        if ext == ".wav":
            _append_wav_comment(part, facts)
            os.replace(part, path)
        else:
            ffmpeg = importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
            try:
                _encode_sound(ffmpeg, part, made, facts, output.get("port"), ext, cancelled)
                os.replace(made, path)
            finally:
                if os.path.exists(made):
                    os.remove(made)
    finally:
        if os.path.exists(part):
            os.remove(part)
    return {
        "port": output.get("port"),
        "path": path,
        "seconds": round(length / rate, 6),
        "sampleRate": rate,
        "channels": count,
        "samples": length,
        "format": ext.lstrip("."),
        "seed": int(output["seed"]),
        "bytes": os.path.getsize(path),
    }


def _append_wav_comment(path: str, text: str) -> None:
    """Append a ``LIST``/``INFO``/``ICMT`` chunk of ``text`` to a WAV file,
    and its RIFF size, as the fake engine's file has it."""
    comment = text.encode("ascii", "replace") + b"\x00"
    if len(comment) % 2:
        comment += b"\x00"
    chunk = b"ICMT" + struct.pack("<I", len(comment)) + comment
    listed = b"LIST" + struct.pack("<I", 4 + len(chunk)) + b"INFO" + chunk
    with open(path, "r+b") as fp:
        fp.seek(0, os.SEEK_END)
        fp.write(listed)
        size = fp.tell()
        fp.seek(4)
        fp.write(struct.pack("<I", size - 8))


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
    wan = _wan_frames_rule(type(pipe).__name__, getattr(vae, "config", None) or {})
    if wan is not None:
        return wan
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


#: The pipelines whose call rounds a frame count that is not ``t * k + 1``
#: to ``n // t * t + 1``, ``t`` their VAE's ``scale_factor_temporal``
#: (``pipeline_wan.py`` and ``pipeline_wan_i2v.py`` of diffusers 0.43.0,
#: whose line the drift check holds); the VAE decodes ``k + 1`` latent
#: frames to ``t * k + 1`` frames.
ROUNDS_FRAMES = ("WanPipeline", "WanImageToVideoPipeline")


def _wan_frames_rule(pipeline: str, vae: Any) -> str | None:
    """`_frames_rule` of a pipeline of `ROUNDS_FRAMES`, from its VAE's
    config alone (which ``inspect`` reads on the hub), or None."""
    if pipeline not in ROUNDS_FRAMES:
        return None
    try:
        t = _config_number(vae, "scale_factor_temporal", "VAE's")
    except ConfigNotRead:
        return None
    if t < 1:
        return None
    counts = ", ".join(str(t * k + 1) for k in range(4))
    return (
        f"{pipeline} gives back as asked a count that is {t} times a whole number plus one "
        f"({counts}, ..., {t * 20 + 1}), and makes n // {t} * {t} + 1 of any other"
    )


def _sides_taken(width: int, height: int, factor: int) -> list[str]:
    """The two sizes nearest ``width`` x ``height`` whose sides are
    multiples of ``factor``: each side down, and each side up; one where
    they are the same."""

    def down(side: int) -> int:
        return max(factor, side - side % factor)

    def up(side: int) -> int:
        return side + (-side) % factor

    return list(dict.fromkeys((f"{down(width)}x{down(height)}", f"{up(width)}x{up(height)}")))


def wan_size_factor(pipeline: Any, transformers: list[Any], vae: Any) -> int | None:
    """The number a video's sides must be multiples of for a pipeline of
    `ROUNDS_FRAMES`, from its configs alone (which ``inspect`` reads on the
    hub), as the call computes it (``pipeline_wan.py``: the VAE's
    ``scale_factor_spatial`` times the transformer's patch on each side;
    it rounds any other size down, with a warning only). 16 for Wan 2.1 and
    Wan 2.2 A14B, 32 for Wan 2.2 TI2V-5B, whose VAE's factor is 16. None
    where a config is not read as the library reads it."""
    if pipeline not in ROUNDS_FRAMES or not transformers:
        return None
    try:
        spatial = _config_number(vae, "scale_factor_spatial", "VAE's")
    except ConfigNotRead:
        return None
    patch = _config_value(transformers[0], "patch_size")
    if not isinstance(patch, (list, tuple)) or len(patch) != 3:
        return None
    sides = [p for p in patch[1:] if isinstance(p, int) and not isinstance(p, bool) and p > 0]
    if spatial < 1 or len(sides) != 2:
        return None
    return spatial * math.lcm(*sides)


#: A video pipeline whose call takes no image, and the class of its family
#: that makes a video from a reference out of the same modules
#: (`_made_of_its_modules`), where the model's configs say that class can run its
#: weights (`_image_form_refused`). diffusers' auto mapping of image to
#: video names Wan's ``wan-i2v``, not ``wan``, so its look-up does not join
#: the two (``AUTO_IMAGE2VIDEO_PIPELINES_MAPPING``).
VIDEO_IMAGE_FORMS = {"WanPipeline": "WanImageToVideoPipeline"}
#: The packages a pipeline class uses outside diffusers' guard of them, as
#: (module, distribution) pairs: its module imports the package only where
#: it is installed (``if is_ftfy_available(): import ftfy``), and a function
#: of the module the class calls for every prompt uses it unguarded, so a
#: host without it loads the whole model and then fails at its first
#: prompt (``NameError: name 'ftfy' is not defined``; Wan 2.2's
#: ``WanImageToVideoPipeline``, where ``WanPipeline`` guards the same call).
#: The drift check holds each entry to the library's unguarded use and
#: every such class of the library to an entry
#: (``tests/manual/check_real_model.py``, ``_unguarded_packages``).
#: The packages of `CLASS_PACKAGES` a pipeline makes an object of when it is
#: made, not at a prompt: Cosmos's ``CosmosSafetyChecker``, which a pipeline's
#: ``__init__`` builds when it is given none, and which diffusers replaces,
#: without ``cosmos_guardrail``, by a class whose ``__init__`` raises
#: ImportError. The drift check reads it (`_unguarded_packages`'s second
#: reading).
MADE_AT_THE_LOAD = {"cosmos_guardrail": "CosmosSafetyChecker"}
#: What such a package fetches itself when its object is made, which wfpy
#: neither shows nor bounds: read in cosmos_guardrail 0.3.2's source
#: (``CosmosSafetyChecker.__init__``: ``Blocklist`` and ``RetinaFaceFilter``
#: call ``huggingface_hub.snapshot_download``, ``Qwen3Guard`` calls
#: ``from_pretrained``), said by the refusal so that "install it" is not
#: taken for the end of it.
FETCHES_AT_THE_LOAD = {
    "cosmos_guardrail": (
        "Installed, cosmos_guardrail downloads models of its own from the hub when the "
        "pipeline is made (nvidia/Cosmos-1.0-Guardrail, whose face filter is a .pth file it "
        "reads with torch.load, and Qwen/Qwen3Guard-Gen-0.6B), which wfpy neither shows nor "
        "bounds, outside its rule of safetensors only."
    )
}
_FTFY: tuple[tuple[str, str], ...] = (("ftfy", "ftfy"),)
_COSMOS_GUARDRAIL: tuple[tuple[str, str], ...] = (("cosmos_guardrail", "cosmos_guardrail"),)
CLASS_PACKAGES: dict[str, tuple[tuple[str, str], ...]] = {
    name: _FTFY
    for name in (
        "ChronoEditPipeline",
        "HeliosPipeline",
        "HeliosPyramidPipeline",
        "PRXPipeline",
        "PRXPixelPipeline",
        "SkyReelsV2DiffusionForcingImageToVideoPipeline",
        "SkyReelsV2DiffusionForcingPipeline",
        "SkyReelsV2ImageToVideoPipeline",
        "SkyReelsV2Pipeline",
        "WanImageToVideoPipeline",
        "WanVACEPipeline",
        "WanVideoToVideoPipeline",
    )
} | {
    # Each builds its safety checker at its start where the model's folder
    # gives none: the library's stand-in of `CosmosSafetyChecker` without
    # cosmos_guardrail raises ImportError there, once every weight is read.
    name: _COSMOS_GUARDRAIL
    for name in (
        "Cosmos2TextToImagePipeline",
        "Cosmos2VideoToWorldPipeline",
        "Cosmos2_5_PredictBasePipeline",
        "Cosmos3OmniPipeline",
        "CosmosTextToWorldPipeline",
        "CosmosVideoToWorldPipeline",
    )
}


#: The components a model's ``model_index.json`` may name whose class
#: diffusers guards behind a package: without it, the library's class is a
#: stand-in that raises ``ImportError`` when the load makes it
#: (``utils/dummy_torch_and_torchsde_objects.py``), after the parts before
#: it are read. Stable Audio Open's scheduler is one. Said before the load,
#: and before a download, as `CLASS_PACKAGES` is; the drift check holds each
#: entry to the library's stand-in and its backends.
COMPONENT_PACKAGES: dict[str, tuple[tuple[str, str], ...]] = {
    "CosineDPMSolverMultistepScheduler": (("torchsde", "torchsde"),),
    "DPMSolverSDEScheduler": (("torchsde", "torchsde"),),
}


def _component_classes(index: Any) -> list[str]:
    """The classes of the components a ``model_index.json`` names that
    `COMPONENT_PACKAGES` holds."""
    if not isinstance(index, dict):
        return []
    named = {
        value[1]
        for value in index.values()
        if isinstance(value, list) and len(value) == 2 and isinstance(value[1], str)
    }
    return sorted(named & set(COMPONENT_PACKAGES))


def _packages_of(cls: str) -> tuple[tuple[str, str], ...]:
    """What a pipeline class (`CLASS_PACKAGES`) or a component's class
    (`COMPONENT_PACKAGES`) needs beyond the engine's packages."""
    return CLASS_PACKAGES.get(cls, ()) or COMPONENT_PACKAGES.get(cls, ())


def _classes_loaded(request: dict[str, Any], name: str) -> list[str]:
    """The pipeline classes a load of ``request`` makes of a model whose
    class is ``name``: its own, and its image-to-video form where an agent
    gives it a reference."""
    forms = list(request.get("forms") or [])
    if IMAGE_TO_VIDEO in forms and name in VIDEO_IMAGE_FORMS:
        return [name, VIDEO_IMAGE_FORMS[name]]
    return [name]


def packages_needed(
    request: dict[str, Any], name: str, index: Any = None
) -> list[dict[str, str]]:
    """What the classes a load of ``request`` makes of a model of the class
    ``name`` need beyond the engine's packages (`CLASS_PACKAGES`), and the
    components its ``index`` names (`COMPONENT_PACKAGES`): one ``{"class",
    "module", "package"}`` each."""
    return [
        {"class": cls, "module": module, "package": dist}
        for cls in _classes_loaded(request, name) + _component_classes(index)
        for module, dist in _packages_of(cls)
    ]


def packages_refused(
    classes: list[str], label: str, host_name: str, purpose: str = ""
) -> InParts | None:
    """Why a load that makes ``classes`` on this interpreter, host
    ``host_name``'s, would fail at its first prompt for a package one of
    them calls unguarded (`CLASS_PACKAGES`), with the line that installs it;
    None where nothing is missing. The standard library only."""
    facts = packages_lacking(classes, host_name)
    if facts is None:
        return None
    dists = facts["packages"]
    named = " and ".join(f"'{d}'" for d in dists)
    return InParts(
        ("", f"{label}: "),
        ("reason", f"model host '{host_name}' is missing the Python "
         f"package{'s' if len(dists) > 1 else ''} {named}, which this model needs{purpose}."),
        ("", " "),
        ("fix", f"Install it with: {facts['install']}"),
        ("", "  Detail: "),
        ("detail", facts["detail"]),
        case=facts["case"], packages=dists, python=_this_python(), command=facts["install"],
    )  # fmt: skip


def packages_lacking(classes: list[str], host_name: str) -> dict[str, Any] | None:
    """The facts of `packages_refused` (``refusedAtLoadParts``): the
    packages missing, the host, the line that installs them, and the detail
    (which class calls them, outside diffusers' check)."""
    missing = [
        {"class": cls, "package": dist}
        for cls in classes
        for module, dist in _packages_of(cls)
        if not _found(module)
    ]
    if not missing:
        return None
    dists = sorted({n["package"] for n in missing})
    classes = sorted({n["class"] for n in missing})
    are = "is" if len(dists) == 1 else "are"
    at_load = sorted({d for d in dists if d in MADE_AT_THE_LOAD})
    parts = [n for n in missing if n["class"] in COMPONENT_PACKAGES]
    of_parts = sorted({n["package"] for n in parts})
    at_prompt = [d for d in dists if d not in MADE_AT_THE_LOAD and d not in of_parts]
    why = []
    if at_prompt:
        users = sorted({n["class"] for n in missing if n["package"] in at_prompt})
        why.append(
            f"{' and '.join(users)} calls {' and '.join(at_prompt)} at every prompt without "
            "checking that it is installed, so the model would load and then fail at its "
            "first prompt."
        )
    if at_load:
        users = sorted({n["class"] for n in missing if n["package"] in at_load})
        why.append(
            f"{' and '.join(users)} makes {' and '.join(at_load)}'s "
            f"{' and '.join(MADE_AT_THE_LOAD[d] for d in at_load)} when the pipeline is made; "
            "without the package, diffusers gives a stand-in of that class that raises "
            "ImportError there, so the load would read every weight and then fail."
        )
        why += [FETCHES_AT_THE_LOAD[d] for d in at_load if d in FETCHES_AT_THE_LOAD]
    if parts:
        # A component's class: the library's stand-in raises at the load.
        users = sorted({n["class"] for n in parts})
        it = "it" if of_parts == dists else " and ".join(of_parts)
        why.append(
            f"The model's {' and '.join(users)} needs {it}, and without it diffusers makes a "
            "stand-in of that class that raises ImportError at the load."
        )
    return {
        "case": "package",
        "packages": dists,
        "host": host_name,
        "python": sys.executable,
        "install": _pip(dists),
        "fix": f"Install it in the Python of model host '{host_name}'.",
        "detail": f"{' and '.join(dists)} {are} not installed for {sys.executable}. "
        + " ".join(why),
        **(
            {"fetches": " ".join(FETCHES_AT_THE_LOAD[d] for d in at_load)}
            if any(d in FETCHES_AT_THE_LOAD for d in at_load)
            else {}
        ),
    }


#: What a model's image-to-video form needs a package for, as said.
_TO_VIDEO_FROM_A_PICTURE = " to make video from a picture"


def _import_classes(
    diffusers: Any, request: dict[str, Any], name: str, label: str, host_name: str
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a load whose
    classes the library cannot import: its own, and its image-to-video form
    where an agent gives it a picture (`_classes_loaded`). A package present
    but broken at its import passes a look at its spec (`_found`), and the
    library's lazy module raises at the class's first use: the form's at the
    first generation, after the load. Each class is one module of the
    library, imported here once."""
    for cls in _classes_loaded(request, name):
        try:
            getattr(diffusers, cls, None)
        except Exception as exc:  # noqa: BLE001 - the library's words, said
            purpose = " make video from a picture" if cls != name else " load"
            said = InParts(
                ("", f"{label}: "),
                ("reason", f"this model cannot{purpose} on model host '{host_name}': the library "
                 "could not import its code."),
                ("", " "),
                ("fix", "A Python package of that host may be broken; reinstall it."),
                ("", " Detail: "),
                ("detail", f"diffusers.{cls} raised {type(exc).__name__}: "
                 f"{_start_of(' '.join(str(exc).split()), 500)}"),
                case="does-not-import", python=_this_python(),
            )  # fmt: skip
            raise HostError("engine-missing", said) from None


def _check_packages(
    host: Host, request: dict[str, Any], name: str, label: str, index: Any = None
) -> None:
    """Refuse (``engine-missing``), before any weight is read, a load or an
    estimate whose classes call a package this interpreter lacks, or whose
    components' classes need one (`COMPONENT_PACKAGES`)."""
    said = packages_refused([name, *_component_classes(index)], label, host.name)
    for form in _classes_loaded(request, name)[1:]:
        said = said or packages_refused([form], label, host.name, _TO_VIDEO_FROM_A_PICTURE)
    if said is not None:
        raise HostError("engine-missing", said)
#: The defaults of the configs `_image_form_refused` reads, as diffusers
#: 0.43.0 writes them (``WanTransformer3DModel.__init__``'s ``in_channels``
#: and ``image_dim``, ``AutoencoderKLWan.__init__``'s ``z_dim`` and
#: ``scale_factor_temporal``, ``WanImageToVideoPipeline.__init__``'s
#: ``expand_timesteps``): a config that leaves one out has the default. The
#: drift check holds them to the library.
WAN_CONFIG_DEFAULTS = {
    "in_channels": 16,
    "image_dim": None,
    "z_dim": 16,
    "scale_factor_temporal": 4,
    "scale_factor_spatial": 8,
    "patch_size": (1, 2, 2),
    "expand_timesteps": False,
}


def _config_value(config: Any, key: str) -> Any:
    """``key`` of a configuration (a dict, or an object of attributes), the
    library's default where it has none."""
    if isinstance(config, dict):
        value = config.get(key, WAN_CONFIG_DEFAULTS[key])
    else:
        value = getattr(config, key, WAN_CONFIG_DEFAULTS[key])
    return WAN_CONFIG_DEFAULTS[key] if value is None and key != "image_dim" else value


class ConfigNotRead(ValueError):
    """A config value `_image_form_refused` reads that is not of the type
    the library reads it as: ``inspect`` says it does not know, a
    generation refuses the form."""


def _config_number(config: Any, key: str, where: str) -> int:
    value = _config_value(config, key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise ConfigNotRead(f"its {where} {key} is not a whole number ({value!r})")
    return value


def _image_form_refused(
    form: str, pipeline: Any, transformers: list[Any], vae: Any
) -> str | None:
    """Why ``form`` (`VIDEO_IMAGE_FORMS`) cannot run the weights of a
    text-to-video model, from the model's configs alone (the pipeline's
    ``model_index.json``, each transformer's and the VAE's
    ``config.json``); None where it can. WanImageToVideoPipeline
    (``pipeline_wan_i2v.py``, diffusers 0.43.0): with ``expand_timesteps``
    (Wan 2.2's TI2V) the reference's latents take the first latent frame's
    place, and the transformer takes the VAE's ``z_dim`` channels as a
    text-to-video one does (``prepare_latents``, the loop's
    ``latent_model_input``); without it the transformer is given the
    latents, the first frame's mask and the reference's latents together,
    ``2 * z_dim + scale_factor_temporal`` channels, which a text-to-video
    transformer of ``z_dim`` does not take. A transformer with an
    ``image_dim`` is given the embeddings of an image encoder, which a
    text-to-video model has not (``encode_image``). Each transformer
    (Wan 2.2 A14B's second, ``transformer_2``, is given the same input) is
    held to it. A value not of the type the library reads raises
    `ConfigNotRead`."""
    if form != "WanImageToVideoPipeline":
        return f"the engine knows no rule of {form}"
    z_dim = _config_number(vae, "z_dim", "VAE's")
    expand = _config_value(pipeline, "expand_timesteps")
    if not isinstance(expand, bool):
        raise ConfigNotRead("its model_index.json's expand_timesteps is not true or false")
    wanted = z_dim if expand else 2 * z_dim + _config_number(vae, "scale_factor_temporal", "VAE's")
    for number, transformer in enumerate(transformers):
        which = "transformer" if number == 0 else f"transformer_{number + 1}"
        if _config_value(transformer, "image_dim") is not None:
            return (
                f"its {which} takes an image encoder's embeddings (image_dim), and the model "
                "has no image encoder"
            )
        channels = _config_number(transformer, "in_channels", f"{which}'s")
        if channels != wanted:
            how = (
                "the latents with the reference's in the first frame's place (expand_timesteps)"
                if expand
                else "the latents, the first frame's mask and the reference's latents "
                "(its model_index.json sets no expand_timesteps)"
            )
            return f"its {which} takes {channels} channels, and {form} gives it {wanted}: {how}"
    return None


#: The form a request names (``forms``) for an agent that gives a video
#: model a reference image.
IMAGE_TO_VIDEO = "image-to-video"


def _reference_refused(
    diffusers: Any, name: str, configs: Callable[[], tuple[Any, list[Any], Any]]
) -> str | None:
    """The one rule of a reference given to a video model of the class
    ``name``: None where its call takes an image, or where its family's
    image-to-video class runs its weights by its configs (`configs`, read
    only then: the loaded pipeline's, its folder's, or the hub's); else why
    not. Asked by the generation, the load, the estimate, the check of the
    cache (a run's check before it starts, ``models needed``, ``list
    --check``) and ``inspect``. A config of another type raises
    `ConfigNotRead`."""
    named = getattr(diffusers, name, None) if diffusers is not None else None
    if named is not None and "image" in _call_parameters(named):
        return None
    form = VIDEO_IMAGE_FORMS.get(name)
    if form is None:
        return f"the engine makes no image-to-video form of {name}"
    return _image_form_refused(form, *configs())


def _reference_detail(label: str, name: str, why: str) -> str:
    """The technical facts of a reference a model cannot take."""
    return f"{label}: {name} takes no input image, and {why}"


def _reference_refusal(label: str, name: str, why: str, agent: bool = True) -> HostError:
    """A load refused for a reference image its model cannot take, or
    (``agent`` false, ``inspect``'s form) a model that makes no video from
    a picture: the person's words first, the facts after."""
    said = (
        "this model makes video from text only, but the agent gives it a picture. Use "
        "a model that makes video from a picture, or remove the agent's picture input."
        if agent
        else "this model makes video from text only: it cannot make video from a picture."
    )
    return HostError(
        "unsupported-pipeline", f"{label}: {said} Detail: {name} takes no input image, and {why}"
    )


def _folder_configs(folder: str, index: dict[str, Any]) -> tuple[Any, list[Any], Any]:
    """The configs `_image_form_refused` reads, from a model's folder: its
    ``model_index.json`` (read already), each transformer's ``config.json``
    and the VAE's; no weight is read. One not there, or not a JSON object,
    raises `ConfigNotRead`."""
    names = []
    for component in ("transformer", "transformer_2"):
        entry = index.get(component)
        if entry is None:
            continue
        if not isinstance(entry, list) or len(entry) != 2:
            raise ConfigNotRead(
                f"its model_index.json's {component} is not a [library, class] pair"
            )
        if entry[0] is not None:
            names.append(component)
    read: dict[str, Any] = {}
    for component in [*names, "vae"]:
        path = os.path.join(folder, component, "config.json")
        try:
            with open(path, encoding="utf-8") as fp:
                value = json.load(fp)
        except (OSError, ValueError) as exc:
            raise ConfigNotRead(f"its {component}/config.json was not read: {exc}") from None
        if not isinstance(value, dict):
            raise ConfigNotRead(f"its {component}/config.json is not a JSON object")
        read[component] = value
    return index, [read[c] for c in names], read["vae"]


class Refusals(dict):  # type: ignore[type-arg]
    """What `refused_before_load` found: each kind's detail, the load's
    words (``refusedAtLoad``), and in ``parts`` each kind's facts
    (``refusedAtLoadParts``: ``case`` and what wfpy builds its plain words
    from: a package and its install line, a part and the parts that take a
    dtype)."""

    def __init__(self) -> None:
        super().__init__()
        self.parts: dict[str, dict[str, Any]] = {}

    def add(self, kind: str, message: str, **facts: Any) -> None:
        """``message`` the load's words; ``facts`` its parts, whose
        ``detail`` (the technical facts alone) is, where not given, what
        the message says after ``Detail:``, or the message."""
        self[kind] = message
        detail = facts.pop("detail", None) or message.partition(" Detail: ")[2] or message
        self.parts[kind] = {"detail": detail, **facts}


def put_refusals(reply: dict[str, Any], refused: Any) -> dict[str, Any]:
    """``reply`` with ``refusedAtLoad`` and ``refusedAtLoadParts`` where
    ``refused`` holds anything."""
    if refused:
        reply["refusedAtLoad"] = dict(refused)
        reply["refusedAtLoadParts"] = dict(getattr(refused, "parts", {}) or {})
    return reply


#: The pipelines whose longest sound their configs say, and the defaults the
#: library gives a value a config leaves out (``StableAudioDiTModel``'s
#: ``sample_size``, ``AutoencoderOobleck``'s ``downsampling_ratios`` and
#: ``sampling_rate``; the drift check holds them and the pipeline's line).
LONGEST_SOUND_FROM = ("StableAudioPipeline",)
SOUND_CONFIG_DEFAULTS = {
    "sample_size": 1024,
    "downsampling_ratios": (2, 4, 4, 8, 8),
    "sampling_rate": 44100,
}


def longest_sound(
    pipeline: str, configs: Callable[[], tuple[Any, list[Any], Any]]
) -> tuple[float, str] | None:
    """The longest sound a pipeline of `LONGEST_SOUND_FROM` makes, in
    seconds, from its configs alone, as its call computes it
    (``pipeline_stable_audio.py``: the transformer's ``sample_size`` times
    the VAE's hop length, the product of its ``downsampling_ratios``, over
    its ``sampling_rate``), with the detail that says so; None for another
    class. A value of another type raises `ConfigNotRead`."""
    if pipeline not in LONGEST_SOUND_FROM:
        return None
    _index, transformers, vae = configs()
    if not transformers:
        raise ConfigNotRead("it has no transformer config")

    def value(config: Any, key: str) -> Any:
        got = config.get(key) if isinstance(config, dict) else getattr(config, key, None)
        return SOUND_CONFIG_DEFAULTS[key] if got is None else got

    size = value(transformers[0], "sample_size")
    ratios = value(vae, "downsampling_ratios")
    rate = value(vae, "sampling_rate")
    numbers = [size, rate, *(ratios if isinstance(ratios, (list, tuple)) else [None])]
    if not all(isinstance(n, int) and not isinstance(n, bool) and n > 0 for n in numbers):
        raise ConfigNotRead("its sample_size, downsampling_ratios or sampling_rate is not read")
    hop = math.prod(ratios)
    return size * hop / rate, (
        f"its transformer's sample_size {size} times its VAE's hop length {hop}, over its "
        f"sampling rate {rate}"
    )


def _seconds_said(seconds: float) -> str:
    """A length as the person reads it: cut, never rounded up, to 0.01 s."""
    return f"{math.floor(seconds * 100) / 100:g}"


def asks_the_load(request: dict[str, Any]) -> bool:
    """Whether a check's ``pull`` asks what a load of it would refuse before
    any weight is read: a form (a reference), a dtype by part, a video's
    size (``frameSizes``, by agent), or a sound's length (``seconds``, by
    agent)."""
    return any(request.get(k) for k in ("forms", "dtypeParts", "frameSizes", "seconds"))


def refused_before_load(
    diffusers: Any,
    request: dict[str, Any],
    index: dict[str, Any],
    configs: Callable[[], tuple[Any, list[Any], Any]],
    label: str,
    host_name: str | None = None,
    runs: list[str] | None = None,
) -> Refusals | None:
    """What a load of ``request`` would refuse of the model whose
    ``model_index.json`` is ``index``, before any weight is read, by the
    load's own rules: a dtype by part (`_part_dtypes`), as ``dtype``, a
    reference its class cannot take (`_reference_refused`, on ``configs``),
    as ``image-to-video``, and a package a class it makes calls unguarded
    and this interpreter lacks (`packages_refused`), as ``packages``, the
    rule of its class for what each agent asks of it (`_check_class`, the
    request's ``tasks`` by agent; where none is named, its own task), as
    ``inputs`` (an input its call needs and no agent gives, or a call that
    takes no prompt) or ``task`` (every other), a video's size it does not
    make (`wan_size_factor`), as ``size``, and a sound longer than it makes
    (`longest_sound`), as ``length``; each with the load's words.
    ``host_name`` is the host's whose interpreter this is; without it
    (wfpy's own look), None where a class needs a package, which only the
    host's interpreter can say. Without
    ``diffusers`` (the host's look or wfpy's, no library imported), None
    where the answer needs the library: a reference asked of a class
    `VIDEO_IMAGE_FORMS` does not name (with ``formsWhereNamed``, as ``list
    --check`` asks, such a class is not asked), and a task that ``runs``,
    what the model's note says its class runs, does not hold
    (`_tasks_known`). The standard library only."""
    said = Refusals()
    name = str(index.get("_class_name"))
    components = list(_components(index))
    try:
        _part_dtypes(request, "cpu", name, components, label)
    except HostError as exc:
        parts = sorted(request.get("dtypeParts") or {})
        takes = sorted(PART_DTYPES.get(name, {}))
        absent = [p for p in parts if p not in components]
        if absent:
            said.add("dtype", exc.message, case="no-such-part", part=absent[0],
                     parts=sorted(components))  # fmt: skip
        else:
            part = next((p for p in parts if p not in takes), parts[0] if parts else "")
            said.add("dtype", exc.message, case="part-takes-no-dtype", part=part, takes=takes,
                     dtype=str((request.get("dtypeParts") or {}).get(part) or ""))  # fmt: skip
    if diffusers is not None:
        _class_refusals(said, diffusers, index, request, label)
        if "task" in said:
            return said
    elif not _tasks_known(request, runs):
        return None
    sizes = request.get("frameSizes")
    if isinstance(sizes, dict) and sizes and name in ROUNDS_FRAMES:
        try:
            read = configs()
            factor = wan_size_factor(name, read[1], read[2])
        except (ConfigNotRead, HostError):
            factor = None
        off = {}
        for agent, size in sorted(sizes.items()):
            width, _, height = str(size).partition("x")
            if factor and width.isdigit() and height.isdigit():
                if int(width) % factor or int(height) % factor:
                    off[str(agent)] = (int(width), int(height))
        if factor and off:
            said.add(
                "size",
                f"{label}: {name} makes videos whose width and height divide by {factor}; "
                + "; ".join(f"{a!r} asks for {w}x{h}" for a, (w, h) in off.items()),
                case="not-a-multiple", multiple=factor,
                asked={a: f"{w}x{h}" for a, (w, h) in off.items()},
                takes={a: _sides_taken(w, h, factor) for a, (w, h) in off.items()},
            )  # fmt: skip
    if packages_needed(request, name, index):
        if host_name is None:
            return None
        # The model's own class and its components: every load of it; its
        # image-to-video form, an agent that gives it a reference (below).
        own = [name, *_component_classes(index)]
        lacking = packages_lacking(own, host_name)
        if lacking is not None:
            said.add("packages", str(packages_refused(own, label, host_name) or ""), **lacking)
    lengths = request.get("seconds")
    if isinstance(lengths, dict) and lengths:
        try:
            longest = longest_sound(name, configs)
        except ConfigNotRead:
            longest = None
        over = {str(a): float(s) for a, s in lengths.items() if longest and float(s) > longest[0]}
        if longest is not None and over:
            most, detail = longest
            asked = ", ".join(f"{a!r} {s:g}" for a, s in sorted(over.items()))
            said.add(
                "length",
                f"{label}: the model makes at most {_seconds_said(most)} seconds of sound, and "
                f"options['seconds'] asks for more ({asked}). Detail: {detail}",
                case="too-long", longest=_seconds_said(most), asked=over, detail=detail,
            )  # fmt: skip
    if IMAGE_TO_VIDEO not in list(request.get("forms") or []):
        return said
    if name not in VIDEO_IMAGE_FORMS:
        if request.get("formsWhereNamed"):
            return said
        if diffusers is None:
            return None
        named = getattr(diffusers, name, None)
        if named is None or not _makes_frames(named):
            return said  # not a video model: its kind is the load's to refuse
    case = "no-image"
    try:
        why = _reference_refused(diffusers, name, configs)
    except ConfigNotRead as exc:
        case = "unread"
        why = f"its configs do not say whether its image-to-video form runs its weights: {exc}"
    if why is not None:
        said.add(IMAGE_TO_VIDEO, _reference_detail(label, name, why), case=case)
    elif host_name is not None and name in VIDEO_IMAGE_FORMS:
        form = VIDEO_IMAGE_FORMS[name]
        lacking = packages_lacking([form], host_name)
        if lacking is not None:
            refusal = packages_refused([form], label, host_name, _TO_VIDEO_FROM_A_PICTURE)
            said.add(IMAGE_TO_VIDEO, str(refusal or ""), **lacking)
    return said


def _class_refusals(
    said: Refusals, diffusers: Any, index: dict[str, Any], request: dict[str, Any], label: str
) -> None:
    """Into ``said``, what the load's rule of the model's class refuses of
    what each agent asks of it (`_check_class`): ``inputs``, of any agent,
    or ``task``, with each refused agent's own facts (``agents``)."""
    name = str(index.get("_class_name"))
    tasks = {str(a): str(t) for a, t in (request.get("tasks") or {}).items() if t in HUB_TASKS}
    if tasks:
        try:
            _check_classes(index, label, diffusers)
        except HostError as exc:
            said.add("task", exc.message, case="no-such-class",
                     agents={agent: {"case": "no-such-class"} for agent in tasks})  # fmt: skip
            return
    elif not isinstance(getattr(diffusers, name, None), type):
        return  # the look at its files says so
    refused: dict[str, dict[str, Any]] = {}
    first = ""
    for agent, task in sorted(tasks.items()) or [("", _own_task(getattr(diffusers, name)))]:
        try:
            _check_class(diffusers, name, task, label)
        except ClassRefused as exc:
            if exc.kind == "inputs":
                said.add("inputs", exc.message, **exc.facts)
                return
            first = first or exc.message
            refused[agent] = {**exc.facts, "task": task}
    if refused:
        facts = next(iter(refused.values()))
        said.add("task", first, case=facts["case"], agents=refused if tasks else {},
                 **{k: v for k, v in facts.items() if k != "case"})  # fmt: skip


def _tasks_known(request: dict[str, Any], runs: list[str] | None) -> bool:
    """Whether a look without the library can say that the class of a model
    runs what is asked of it: ``runs`` is what the library noted it runs
    (`_note_ready`), None where nothing says (a folder, an older note). A
    class noted to run nothing is the library's to refuse, asked by an agent
    or not; one nothing says of, with no agent named (``list --check`` of a
    folder), is left to a run's check and to the load."""
    tasks = {str(task) for task in (request.get("tasks") or {}).values()}
    return tasks <= set(runs or ()) and runs != []


def folder_refusals(
    folder: str,
    request: dict[str, Any],
    label: str,
    host_name: str | None = None,
    runs: list[str] | None = None,
) -> Refusals | None:
    """`refused_before_load` of a folder on this machine's disk (a folder a
    table names, a model's snapshot in the cache), without the library;
    None where it needs it or the host's interpreter (`refused_before_load`'s
    ``host_name`` and ``runs``), or where the folder has no index to read."""
    try:
        index = _model_index(folder, label)
    except HostError:
        return None
    return refused_before_load(
        None, request, index, lambda: _folder_configs(folder, index), label, host_name, runs
    )


def _check_reference(
    diffusers: Any, request: dict[str, Any], folder: str, index: dict[str, Any], label: str
) -> None:
    """Refuse (``unsupported-pipeline``), before any weight is read, a load
    or an estimate whose request names the image-to-video form (an agent
    that gives a reference) of a video model the rule refuses."""
    if IMAGE_TO_VIDEO not in list(request.get("forms") or []):
        return
    name = str(index.get("_class_name"))
    named = getattr(diffusers, name, None)
    if named is None or not _makes_frames(named):
        return
    try:
        why = _reference_refused(diffusers, name, lambda: _folder_configs(folder, index))
    except ConfigNotRead as exc:
        why = f"its configs do not say whether its image-to-video form runs its weights: {exc}"
    if why is not None:
        raise _reference_refusal(label, name, why)


def _image_form_of(diffusers: Any, pipe: Any, label: str) -> Any:
    """The image-to-video form of a loaded text-to-video pipeline, made of
    its modules (shared, `_made_of_its_modules`), or ``unsupported-pipeline``
    in words where the model's configs say its family's form cannot run
    its weights, or it has none."""
    name = type(pipe).__name__
    form = VIDEO_IMAGE_FORMS.get(name)
    try:
        why = _reference_refused(diffusers, name, lambda: _pipe_configs(pipe))
    except ConfigNotRead as exc:
        why = f"its configs do not say whether {form} runs its weights: {exc}"
    if form is None or why is not None:
        raise _reference_refusal(label, name, why or f"no {form} is made of it")
    try:
        made = _made_of_its_modules(getattr(diffusers, form), pipe)
    except (TypeError, ValueError) as exc:
        raise HostError(
            "unsupported-pipeline", f"{label}: diffusers makes no {form} from {name}: {exc}"
        ) from None
    return made


def _pipe_configs(pipe: Any) -> tuple[Any, list[Any], Any]:
    """The configs `_image_form_refused` reads, of a loaded pipeline."""
    return (
        getattr(pipe, "config", {}),
        [
            getattr(t, "config", {})
            for t in (getattr(pipe, "transformer", None), getattr(pipe, "transformer_2", None))
            if t is not None
        ],
        getattr(getattr(pipe, "vae", None), "config", {}),
    )


def _made_of_its_modules(cls: Any, pipe: Any) -> Any:
    """``cls`` made by its constructor of ``pipe``'s modules and of the
    values of ``pipe``'s configuration its constructor takes, an optional
    module ``pipe`` has not left at its default: what diffusers'
    ``DiffusionPipeline.from_pipe`` passes the constructor, without that
    method's last step, ``new_pipeline.to(dtype=dtype)``, which casts the
    modules the two pipelines share in place, to float32 where no dtype is
    given (a loaded float16 model's weights doubled), and with a dtype
    given, the parameters a load keeps in float32 too. The auto pipelines'
    ``from_pipe`` of an image model's forms makes no such cast."""
    components = dict(getattr(pipe, "components", None) or {})
    config = dict(getattr(pipe, "config", None) or {})
    optional = set(getattr(cls, "_optional_components", None) or ())
    given: dict[str, Any] = {}
    for name, parameter in inspect.signature(cls.__init__).parameters.items():
        if name == "self" or parameter.kind in (parameter.VAR_POSITIONAL, parameter.VAR_KEYWORD):
            continue
        if name in components:
            given[name] = components[name]
        elif name in optional:
            continue
        elif name in config:
            given[name] = config[name]
        elif f"_{name}" in config:
            given[name] = config[f"_{name}"]
        elif parameter.default is parameter.empty:
            raise ValueError(f"{cls.__name__} needs {name}, which {type(pipe).__name__} has not")
    return cls(**given)


#: What writing an .mp4 needs (``diffusers.utils.export_to_video``), as the
#: modules and the distributions a message names.
_MP4_NEEDS = (("imageio", "imageio"), ("imageio_ffmpeg", "imageio-ffmpeg"))


def _check_mp4_writer(host: Host) -> None:
    """Refuse (``engine-missing``), before any step, an .mp4 output on an
    interpreter that cannot write one: ``export_to_video`` falls back to
    OpenCV without imageio, and raises after the generation with imageio
    but without imageio-ffmpeg (``AttributeError: Found an existing imageio
    backend ...``)."""
    missing = [dist for module, dist in _MP4_NEEDS if not _found(module)]
    if not missing:
        try:
            importlib.import_module("imageio_ffmpeg").get_ffmpeg_exe()
            return
        except Exception as exc:  # noqa: BLE001 - said as the detail
            why = f"{type(exc).__name__}: {_first_line(exc)}"
        cannot = f"model host '{host.name}' cannot write an .mp4 file"
        instead = "give the output port the extension .gif"
        raise HostError("engine-missing", _no_ffmpeg(cannot, instead, why))
    are = "is" if len(missing) == 1 else "are"
    said = InParts(
        ("", f"host '{host.name}' ({sys.executable}): "),
        ("reason", "this host cannot write the video: an .mp4 file is written through imageio's "
         f"ffmpeg, and it needs {' and '.join(missing)}, which {are} not installed for this "
         "interpreter"),
        ("", ": "),
        ("fix", "install wfpy[video] in it (or imageio imageio-ffmpeg, where wfpy is not "
         "installed), or give the output port the extension .gif"),
        case="video-writer", packages=missing, python=_this_python(), command=_pip(missing),
    )  # fmt: skip
    raise HostError("engine-missing", said)


#: The components a video pipeline's index names that make sound with its
#: frames (LTX-2's ``audio_vae`` and ``vocoder``): its call gives the sound
#: beside the frames, which a video agent does not keep.
VIDEO_SOUND_PARTS = ("audio_vae", "vocoder")


def _sound_dropped(pipeline: str, whose: str = "its") -> str:
    """The words of a video model that makes sound with its frames, which a
    video agent does not keep: said by the run's line (``whose`` the
    agent's name, once a run) and by ``inspect``."""
    return (
        f"this model makes sound with its video, but a video agent keeps only the picture, so "
        f"{whose} .mp4 has no sound. Detail: {pipeline} gives its sound as `audio`, which wfpy "
        "does not write."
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
        item["seconds"] = round(len(frames) / fps, 3)
        return item
    utils.export_to_gif(frames, path, fps=fps)
    with pil.open(path) as held:
        item["frames"] = int(getattr(held, "n_frames", 1))
    centis = int((1000 // fps) / 10)
    if centis * 10 * fps != 1000:
        item["fileFps"] = round(100 / centis, 2)
    # A merged frame's time is the one's before it: the length is all of them.
    item["seconds"] = round(len(frames) * centis / 100, 3)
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
    head = _start_of(lines[0], _REFUSAL_CHARS)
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


def _dtype_said(default: str, parts: dict[str, str]) -> str:
    """A model's dtypes as the run's lines say them: ``float16``, or
    ``bfloat16, vae at float32``."""
    if not parts:
        return default
    return default + "".join(f", {part} at {dtype}" for part, dtype in sorted(parts.items()))


def _dtype_of(model: Any) -> str:
    """A loaded model's dtypes, said (`_dtype_said`)."""
    return _dtype_said(str(model.dtype), dict(getattr(model, "dtype_parts", None) or {}))


def _parts_hint(model: Any, pipeline: str) -> str:
    """Where the pipeline takes a dtype for a part (`PART_DTYPES`), the
    part a blank output's words can name: the model's one dtype is the cure
    otherwise."""
    takes = sorted(PART_DTYPES.get(pipeline, {}))
    if not takes:
        return ""
    example = f'dtype = {{ default = "{model.dtype}", {takes[-1]} = "float32" }}'
    return f", or only a part of it ({', '.join(takes)}), as in {example}"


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
        f'{_dtype_of(model)}: set dtype = "float32" (or "bfloat16", where the device runs it) '
        f"in [models.{table}]{_parts_hint(model, pipeline)}; or {suits} does not suit the "
        "model: remove it. The model stays loaded",
    )


#: The pipelines that decide inside their call whether they run
#: classifier-free guidance, by ``do_classifier_free_guidance = guidance_scale
#: > 1.0``, and have no attribute that says it: CogVideoX's and Stable
#: Audio's (the drift check holds the line in each).
_GUIDED_ABOVE_ONE = ("CogVideoX", "StableAudio")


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
        f"model's numbers were not finite at {_dtype_of(model)}; set dtype = \"float32\" (or "
        f'"bfloat16", where the device runs it) in [models.{table}]{_parts_hint(model, name)}. '
        "The model stays loaded",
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


#: The schedulers whose configuration a flow ``shift`` is read from, by
#: class: the key it is read as, whether the scheduler reads it only with
#: ``use_flow_sigmas`` true, and the library's line that reads it, which the
#: drift check holds. A scheduler with ``use_dynamic_shifting`` shifts by the
#: picture's size (``mu``, which the pipeline computes) and reads none.
SHIFTS: dict[str, tuple[str, bool, tuple[str, str]]] = {
    "FlowMatchEulerDiscreteScheduler": (
        "shift",
        False,
        (
            "diffusers.schedulers.scheduling_flow_match_euler_discrete",
            "sigmas = self.shift * sigmas / (1 + (self.shift - 1) * sigmas)",
        ),
    ),
    "UniPCMultistepScheduler": (
        "flow_shift",
        True,
        (
            "diffusers.schedulers.scheduling_unipc_multistep",
            "sigmas = self.config.flow_shift * sigmas / (1 + (self.config.flow_shift - 1) * "
            "sigmas)",
        ),
    ),
    "DPMSolverMultistepScheduler": (
        "flow_shift",
        True,
        (
            "diffusers.schedulers.scheduling_dpmsolver_multistep",
            "sigmas = np.flip(self.config.flow_shift * sigmas / (1 + (self.config.flow_shift - 1) "
            "* sigmas))[:-1].copy()",
        ),
    ),
}


#: The flags of a scheduler's config that its ``set_timesteps`` reads before
#: ``use_flow_sigmas``, each a branch that then reads no ``flow_shift``
#: (diffusers 0.43.0; the drift check holds the order).
SHIFT_BEFORE: dict[str, tuple[str, ...]] = {
    "UniPCMultistepScheduler": (
        "use_karras_sigmas", "use_exponential_sigmas", "use_beta_sigmas"
    ),
    "DPMSolverMultistepScheduler": (
        "use_karras_sigmas", "use_lu_lambdas", "use_exponential_sigmas", "use_beta_sigmas"
    ),
}  # fmt: skip


def _shift_refused(cls: str, config: Any) -> str | None:
    """Why a scheduler of the class ``cls`` and the configuration ``config``
    reads no ``shift`` (`SHIFTS`), or None where it reads one."""
    entry = SHIFTS.get(cls)
    if entry is None:
        return (
            f"it runs {cls}, which reads no flow shift; a shift is read by "
            "FlowMatchEulerDiscreteScheduler, and by UniPCMultistepScheduler and "
            "DPMSolverMultistepScheduler with use_flow_sigmas"
        )
    try:
        sigmas, dynamic = config.get("use_flow_sigmas"), config.get("use_dynamic_shifting")
    except AttributeError:
        return f"its {cls} has no configuration wfpy reads"
    if entry[1] and sigmas is not True:
        return f"it runs {cls} without use_flow_sigmas, which then reads no flow_shift"
    # Read before use_flow_sigmas by `set_timesteps` (`SHIFT_BEFORE`), so
    # that flow_shift is then not read.
    before = [flag for flag in SHIFT_BEFORE.get(cls, ()) if config.get(flag) is True]
    if before:
        return (
            f"its {cls} sets {' and '.join(before)}, which its set_timesteps reads before "
            "use_flow_sigmas, and then reads no flow_shift"
        )
    if dynamic is True:
        return (
            f"its {cls} sets use_dynamic_shifting: it shifts by the picture's size (mu), which "
            "the pipeline computes, and reads no shift"
        )
    return None


def _shifted(pipe: Any, options: dict[str, Any]) -> Any:
    """The scheduler of ``options["shift"]`` for one call of ``pipe``, or
    None without the option: the pipeline's own, made again from its
    configuration with the shift under the key its class reads (`SHIFTS`).
    Refused (``bad-options``), before any step, where the scheduler reads
    none, and for a shift that is not more than 0."""
    if options.get("shift") is None:
        return None
    value = options["shift"]
    name = type(pipe).__name__
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not value > 0:
        raise HostError("bad-options", f"shift must be a number more than 0, not {value!r}")
    own: Any = getattr(pipe, "scheduler", None)
    cls = type(own).__name__
    why = (
        _shift_refused(cls, getattr(own, "config", None) or {})
        if own is not None
        else "it has no scheduler"
    )
    if why is not None:
        raise HostError(
            "bad-options",
            f"this model cannot take options['shift']: its noise schedule has no shift to set. "
            f"Remove options['shift'] from the agent. Detail: {name} takes no shift: {why}.",
        )
    return type(own).from_config(own.config, **{SHIFTS[cls][0]: float(value)})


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


def no_network_said(environ: collections.abc.Mapping[str, str]) -> str:
    """What wfpy says of a fetch where ``environ``, a host's, says to use no
    network (``HF_HUB_OFFLINE``, read as the hub's library reads it); "" where
    it does not."""
    offline = environ.get("HF_HUB_OFFLINE", "").strip()
    if offline.lower() not in ("1", "on", "yes", "true"):
        return ""
    return (
        f"wfpy downloaded nothing: HF_HUB_OFFLINE={offline} says to use no network. To download "
        "it, remove that variable."
    )


def _run_download(
    request: dict[str, Any],
    job: Job,
    partials: PartialFiles,
    written: str,
    asker: _Worker | None = None,
) -> None:
    """Download a model or a LoRA into the folder of ``partials`` (the
    cache the asking worker's hub reads), in a process of the host's own that
    a cancel, or the death of the worker that asked (``asker``), ends at
    once, with its partial files. Its bytes so far are those in the folder
    ``written``. The Hugging Face hub writes each file under a
    temporary name and renames it once whole, so a download ended at any
    point leaves whole files and pieces, never a file that reads as whole:
    the cache check (``_cached``) then finds the model incomplete.

    A model whose files its engine lists (``files`` in the request,
    `_listed_request`) is fetched by wfpy's own store into its own folder,
    in the same process, with the same events and the same ends, and the store
    itself says its bytes so far. ``HF_HUB_OFFLINE`` forbids it too: who sets
    it means no network. With ``check`` (bytes) nothing is fetched: the
    files placed there by hand are read for their hash, as long a read as a
    download is, and the events say ``checkOnly``, with where what is found is
    kept, if not beside them (``Listed.notes_said``): ``notesIn`` a folder, or
    ``notKept``, by this process alone (`_ListedFiles`), until the host
    ends."""
    host = job.host
    lora = request.get("kind") == "lora"
    listed = bool(request.get("files"))
    label = _lora_label(request) if lora else _model_label(request)
    if listed:
        label = str(request.get("name") or label)
    check = request.get("check")
    no_network = "" if check else no_network_said(os.environ)
    if no_network and listed:
        raise HostError("download-failed", f"{label}: {no_network}")
    if no_network:
        what = "LoRA" if lora else "model"
        offline = os.environ["HF_HUB_OFFLINE"]
        raise HostError(
            "download-failed",
            f"HF_HUB_OFFLINE={offline} in the environment of host '{host.name}' forbids the "
            f"download of the {what} {label}: remove it from the host's environment, or "
            f"copy the {what}'s folder of the Hugging Face cache from a machine that has it",
            lora=_lora_name(request) if lora else None,
        )
    token_env = request.get("tokenEnv")
    if token_env and not os.environ.get(str(token_env)):
        why = InParts(
            ("reason", f"token_env names {token_env}, which is not set in the environment of "
             f"host '{host.name}'"),
            ("", ": "),
            ("fix", f"set it, or remove token_env if {label} needs no token"),
        )  # fmt: skip
        raise HostError("download-failed", why)
    before = 0 if listed else _blob_bytes(written)
    # A LoRA's events name it: the run says which download it is.
    of = (
        {"lora": _lora_name(request), "weightName": request.get("weightName")}
        if request.get("kind") == "lora"
        else {}
    )
    # A dry look's events say so (``dryRun``): it fetches nothing, so the
    # client bounds it as the check it is (``load_timeout_s``), never by a
    # download's progress, and a reader of a download's lines passes it by.
    if request.get("dryRun"):
        of = {**of, "dryRun": True}
    if check:
        of = {**of, "checkOnly": True}
        of.update((key, request[key]) for key in ("notesIn", "notKept") if key in request)
    job.send(
        "downloading",
        model=request.get("model"),
        revision=request.get("revision"),
        cache=partials.folder,
        partials=partials.pattern,
        bytes=0,
        seconds=0,
        **of,
        **({"bytesToCheck": check} if check else {}),
    )
    if job.cancel.cancelled.is_set():
        raise Cancelled()
    if asker is not None and asker.ended:
        raise asker._gone("download")
    started = time.monotonic()
    # The hub's progress bars would fill the host's stderr with carriage
    # returns: the events say how far the download is instead.
    env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1")
    if request.get("dryRun") and request.get("dryCache"):
        # A dry look through a cache of its own (`_dry_look`).
        env["HF_HUB_CACHE"] = str(request["dryCache"])
    proc = subprocess.Popen(
        [sys.executable, "-I", os.path.abspath(__file__), DOWNLOAD_ARG, str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env=env,
    )
    download = _Download(
        proc, partials, scratch=str(request["dryCache"]) if request.get("dryCache") else None
    )
    assert proc.stdout is not None
    said = _DownloadSaid(proc.stdout)
    rate = _Rate()

    def added() -> int:
        """What the download has added on disk."""
        if listed:
            return int((said.state or {}).get("written") or 0)
        return max(0, _blob_bytes(written) - before)

    told: dict[str, Any] | None = None

    def report() -> None:
        nonlocal told
        now = time.monotonic()
        state = told = said.state
        if state is None and listed:
            return  # its process starts: it asks no one what it will fetch
        if state is not None:
            rate.add(now, int(state.get("written") or 0))
        checks = said.checks if state is None else None
        job.send(
            "downloading",
            bytes=added(),
            seconds=round(now - started, 1),
            **_progress_fields(state, rate.per_second(), rate.seen()),
            # With no plan, the hash checks alone: progress all the same.
            **(
                {
                    "bytesChecked": int(checks.get("checked") or 0),
                    "checking": checks.get("checking"),
                }
                if checks
                else {}
            ),
            **of,
        )

    try:
        assert proc.stdin is not None
        fields = (
            "model", "revision", "variant", "tokenEnv", "kind", "weightName", "dryRun", "name"
        )
        asked = {k: request.get(k) for k in fields}
        if listed:
            asked.update(
                files=request["files"], engine=request.get("engine"), check=check,
                tokenOrigin=request.get("tokenOrigin"), cache=partials.folder,
                partials=partials.pattern, **job.host.listed_files.said(),
            )  # fmt: skip
        try:
            proc.stdin.write(json.dumps(asked).encode("utf-8"))
            proc.stdin.close()
        except OSError:
            pass  # it ended at once: its status says how
        next_report = started + DOWNLOAD_REPORT_S
        planned = False
        while proc.poll() is None:
            if job.cancel.cancelled.wait(_POLL_S):
                raise Cancelled()
            if asker is not None and asker.ended:
                # Its worker is gone: the download is ended, its partial files
                # removed (``download.end``), and the load answered.
                raise asker._gone("download")
            if not planned and said.state is not None:
                # What the download will fetch is said before its first byte.
                planned = True
                report()
            elif time.monotonic() >= next_report:
                report()
                next_report += DOWNLOAD_REPORT_S
        said.join(DOWNLOAD_END_S)
        if said.state is not told:
            # What it said between the last look at it and its end: a check of
            # a small file, or a fast download, is whole within one look.
            report()
    finally:
        download.end(DOWNLOAD_END_S)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()
    answer = said.answer
    if listed:
        job.host.listed_files.remember(answer)
    if not answer.get("ok"):
        no_answer = {
            "code": "download-failed",
            "message": f"the download process ended with status {proc.returncode} and no answer",
        }
        its = {**no_answer, **{k: v for k, v in answer.items() if v}, "lora": of.get("lora")}
        raise _error_of(its, before=f"{label}: ")
    if request.get("dryRun"):
        # A dry look (``wfpy models needed --sizes``): what a download would
        # fetch, said once; nothing was fetched.
        look = answer.get("planned")
        job.send(
            "planned",
            **(_progress_fields(look, None) if isinstance(look, dict) else {}),
            **of,
        )
        # Its end, as every ``downloading`` has one: nothing fetched.
        job.send(
            "downloaded",
            bytes=0,
            seconds=round(time.monotonic() - started, 1),
            **of,
        )
        return
    seconds = time.monotonic() - started
    job.send(
        "downloaded",
        bytes=added(),
        seconds=round(seconds, 1),
        path=answer.get("path"),
        **_downloaded_fields(said.state, seconds),
        **of,
    )


class _DownloadSaid:
    """What a download process says on its stdout, read on a thread of its
    own: a ``progress`` line every ``DOWNLOAD_SAMPLE_S`` once it knows what
    it will fetch (``state``, the last one), where it does not a ``check``
    line of its hash checks (``checks``), and its answer, the last line."""

    def __init__(self, stream: IO[bytes]) -> None:
        self.state: dict[str, Any] | None = None
        self.checks: dict[str, Any] | None = None
        self.answer: dict[str, Any] = {}
        self._thread = threading.Thread(
            target=self._read, args=(stream,), name="download-said", daemon=True
        )
        self._thread.start()

    def _read(self, stream: IO[bytes]) -> None:
        try:
            for raw in stream:
                try:
                    line = json.loads(raw.decode("utf-8", "replace"))
                except ValueError:
                    continue
                if not isinstance(line, dict):
                    continue
                if isinstance(line.get("progress"), dict):
                    self.state = line["progress"]
                elif isinstance(line.get("check"), dict):
                    self.checks = line["check"]
                elif "ok" in line:
                    self.answer = line
        except (OSError, ValueError):
            pass  # the stream closed under the read: the download was ended

    def join(self, timeout: float) -> None:
        self._thread.join(timeout)


class _Rate:
    """A download's speed over its last ``RATE_WINDOW_S``: the bytes written
    between the window's first reading and its last, over the time between."""

    def __init__(self) -> None:
        self._readings: collections.deque[tuple[float, int]] = collections.deque()

    def add(self, now: float, written: int) -> None:
        self._readings.append((now, written))
        while len(self._readings) > 2 and now - self._readings[1][0] >= RATE_WINDOW_S:
            self._readings.popleft()

    def per_second(self) -> float | None:
        if len(self._readings) < 2:
            return None
        (first, was), (last, now) = self._readings[0], self._readings[-1]
        if last - first < RATE_MIN_SPAN_S:
            return None
        return round(max(0, now - was) / (last - first), 1)

    def seen(self) -> int:
        """The bytes written over the window."""
        if len(self._readings) < 2:
            return 0
        return max(0, self._readings[-1][1] - self._readings[0][1])


def _progress_fields(
    state: dict[str, Any] | None, per_second: float | None, seen: int | None = None
) -> dict[str, Any]:
    """The fields of a ``downloading`` event that say how far the download
    is, from its process's last ``progress`` line; none before it has one
    (before the hub has said what it will fetch, or a hub without
    ``dry_run``). A percentage and a time left only where every file's size
    is known: no total is invented; a time left only from a window that saw
    ``RATE_MIN_BYTES`` written (``seen``)."""
    if state is None:
        return {}
    total = int(state.get("bytesTotal") or 0)
    kept = int(state.get("bytesKept") or 0)
    done = int(state.get("bytesCached") or 0) + kept + int(state.get("written") or 0)
    done += int(state.get("placed") or 0)  # read by a check, of files placed by hand
    known = not state.get("sizesUnknown")
    whole = done >= total and state.get("filesDone") == state.get("filesTotal")
    percent: float | None = None
    if known and total:
        # Cut, never rounded up, and 100 only once the download is whole:
        # every byte and every file (a file is done once it is linked).
        percent = min(99.9, math.floor(1000 * done / total) / 10)
    if known and whole:
        percent = 100.0
    left = None
    if percent is not None and per_second and (seen is None or seen >= RATE_MIN_BYTES):
        left = math.ceil(max(0, total - done) / per_second)
    if state.get("checking"):
        # A file is read for its hash, the hub's or an engine's: little or
        # nothing arrives, so the speed falls and a time made from it would
        # only grow.
        left = None
    received = state.get("received")
    return {
        "filesTotal": state.get("filesTotal"),
        "filesCached": state.get("filesCached"),
        "filesDone": state.get("filesDone"),
        "bytesTotal": total,
        "sizesUnknown": state.get("sizesUnknown"),
        "bytesCached": state.get("bytesCached"),
        "bytesDone": done,
        "percent": percent,
        "bytesPerSecond": per_second,
        "secondsLeft": left,
        "largestLeft": state.get("largestLeft"),
        "bytesReceived": received if received else None,
        "bytesKept": kept,
        "partialsKept": int(state.get("partialsKept") or 0),
        "bytesInFlight": int(state.get("inFlight") or 0),
        "restarted": list(state.get("restarted") or []),
        # A continued file held to its hash: no byte arrives meanwhile.
        "bytesChecked": int(state.get("checked") or 0),
        "checking": state.get("checking"),
        # wfpy's own fetch alone says these (``_listed_files``).
        **{key: state[key] for key in ("saving", "waiting") if key in state},
        **({"bytesToCheck": state["toCheck"]} if "toCheck" in state else {}),
    }


def _downloaded_fields(state: dict[str, Any] | None, seconds: float) -> dict[str, Any]:
    """What the ``downloaded`` event adds of the plan: the sizes, and the
    mean speed over the whole download."""
    if state is None:
        return {}
    written = int(state.get("written") or 0)
    kept = int(state.get("bytesKept") or 0)
    return {
        "filesTotal": state.get("filesTotal"),
        "filesCached": state.get("filesCached"),
        "bytesTotal": int(state.get("bytesTotal") or 0),
        "bytesCached": int(state.get("bytesCached") or 0),
        "bytesDone": int(state.get("bytesCached") or 0) + kept + written
        + int(state.get("placed") or 0),
        "bytesKept": kept,
        "bytesPerSecond": round(written / seconds, 1) if seconds > 0 else None,
        # Every file fetched again from its start: one after the last
        # progress event is said here only.
        "restarted": list(state.get("restarted") or []),
        **({"bytesChecked": int(state.get("checked") or 0)} if "toCheck" in state else {}),
    }


class _Download:
    """A download process of the host's, ended once, with its partial files:
    by its worker (done, cancelled or failed), or by the host's own end
    (``_end_downloads``), whichever comes first. A host that ends leaves no
    download to be killed with its process group, which would leave the
    partial file of each file in progress for good (the hub never reuses
    one's name). A dry look's cache of its own (``scratch``, `_dry_look`)
    is removed with it: the host's end, which a Ctrl-C of ``models needed
    --sizes`` brings at once, ends the look's thread with the process."""

    def __init__(
        self, proc: subprocess.Popen[bytes], partials: PartialFiles, scratch: str | None = None
    ) -> None:
        self.proc = proc
        self.partials = partials
        self.scratch = scratch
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
                _stop_download(self.proc, timeout, self.partials)
                if self.scratch:
                    shutil.rmtree(self.scratch, ignore_errors=True)
        finally:
            self._lock.release()
            with _DOWNLOADS_GUARD:
                _DOWNLOADS.discard(self)


_DOWNLOADS: set[_Download] = set()
_DOWNLOADS_GUARD = threading.Lock()
_DOWNLOADS_ENDING = threading.Event()


def _stop_download(
    proc: subprocess.Popen[bytes], timeout: float, where: tuple[str, str] | str
) -> None:
    """Stop a download process that runs, remove its partial files
    (``where``), and kill it. It is stopped (SIGSTOP) before its descriptors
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
        _remove(_partials(proc.pid, where, files))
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
    _print_by_lines()
    # The cache the download writes in, once the hub is imported: until
    # then it has opened no partial file.
    caches: list[PartialFiles] = []

    def remove_own() -> None:
        for partials in caches:
            _remove(_partials(os.getpid(), partials))

    _AT_END.append(remove_own)
    _end_if_gone(parent, None, "the model host")
    threading.Thread(
        target=_watch_parent, args=(parent, None, "the model host"), name="parent", daemon=True
    ).start()
    out = os.fdopen(answer_fd, "w", encoding="utf-8")
    out_lock = threading.Lock()
    tally: _Tally | None = None

    def send(line: dict[str, Any]) -> None:
        with out_lock:
            out.write(json.dumps(line) + "\n")
            out.flush()

    try:
        with _own_stdin() as asked:
            request = json.loads(asked.read().decode("utf-8") or "{}")
        if request.get("files"):
            caches.append(PartialFiles(str(request["cache"]), str(request["partials"])))
            send(_fetch_listed(request, lambda state: send({"progress": state})))
            sys.stderr.flush()
            os._exit(0)
        if os.environ.get("WFPY_DOWNLOAD_XET") != "1":
            # A model's or a LoRA's files over plain HTTP, which a download goes on
            # from (`_continued`); the Xet downloader keeps nothing of a
            # file it did not finish (hf_xet 1.8.2: chunk cache 0 bytes).
            os.environ["HF_HUB_DISABLE_XET"] = "1"
        # The hub first, and its snapshot download made one that says what
        # it will fetch, before diffusers binds it by name at its import.
        hub = importlib.import_module("huggingface_hub")
        tally = _Tally(request, send)
        setattr(hub, "snapshot_download", tally.planned(hub.snapshot_download))  # noqa: B010
        _install_continuation(tally)
        diffusers = importlib.import_module("diffusers")
        caches.append(PartialFiles(_hub_cache(), HUB_PARTIALS))
        tally.start(_hub_cache())
        token_env = request.get("tokenEnv")
        # No token unless the table names the variable that holds one.
        token = os.environ.get(str(token_env)) if token_env else False
        if request.get("kind") == "lora":
            # A LoRA: its one file, or the .safetensors files at the top of
            # its repository, which the engine chooses among.
            revision = request.get("revision") or None
            if request.get("weightName"):
                path = tally.planned(hub.hf_hub_download)(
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
    except _PlannedOnly:
        # A dry look: what the download would fetch, and nothing fetched.
        answer = {"ok": True, "path": "", "planned": tally.state() if tally else None}
    except BaseException as exc:  # noqa: BLE001 - said to the host, whatever it is
        traceback.print_exc()
        answer = {"ok": False, **HostError(*_download_failure(exc, request)).in_reply()}
    try:
        # The last state first: the host's figures at the end are the
        # download's whole.
        if tally is not None:
            tally.stop()
        send(answer)
    except (OSError, ValueError):
        pass  # the host is gone: no one reads the answer
    _flush_prints()
    os._exit(0)


def _fetch_listed(
    request: dict[str, Any], progress: Callable[[dict[str, Any]], None]
) -> dict[str, Any]:
    """In the download process, the fetch of the files an engine lists
    (``_listed_files``), and its answer. The value of the token is read here
    and is in nothing this process says: a server that was sent it can put it
    in the address it sends wfpy on to, which an error names."""
    import urllib.parse

    variable = str(request.get("tokenEnv") or "")
    token = os.environ.get(variable, "").strip() if variable else ""

    def hidden(text: str, by: str = variable) -> str:
        for form in {token, urllib.parse.quote(token, safe="")} - {""}:
            text = re.sub(re.escape(form), f"<{by}>", text, flags=re.IGNORECASE)
        return text

    listed_files = _ListedFiles()
    listed_files.remember(request)
    try:
        listed = listed_files.of(
            str(request.get("engine")), str(request.get("model")), request["files"],
            str(request["cache"]),
        )  # fmt: skip
        if request.get("check"):
            listed.check(progress=progress)
            return {"ok": True, "path": None, **listed_files.said()}
        made = listed.fetch(
            token=token or None, token_origin=request.get("tokenOrigin"), progress=progress
        )
    except listed_files.store.Refused as exc:
        parts = {name: hidden(fact, "hidden") for name, fact in exc.facts.items()}
        return {"ok": False, "code": exc.code, "message": hidden(exc.message), "parts": parts}
    except BaseException as exc:  # noqa: BLE001 - said to the host, whatever it is
        sys.stderr.write(hidden(traceback.format_exc()))
        said = hidden(f"{type(exc).__name__}: {exc}")
        return {"ok": False, "code": "download-failed", "message": said}
    return {"ok": True, "path": made["folder"], **listed_files.said()}


def _dry_look(engine: Any, request: dict[str, Any], job: Job) -> None:
    """With ``sizes`` (``wfpy models needed --sizes``), what a download of a
    model or a LoRA not in the cache would fetch, asked of the hub by a
    download process that stops once the hub has said it (``dryRun``) and
    said as a ``planned`` event; a look that fails leaves the sizes unknown,
    and the pull's answer as it is."""
    if not request.get("sizes") or request.get("download"):
        return
    # diffusers' look writes the model's model_index.json into the cache it
    # asks through, which leaves a folder of the model that a check reads
    # as a copy that lacks its weights: a model with no folder in the cache
    # yet is asked through a cache of its own, removed after (nothing of it
    # can be cached, so what it would fetch is the same).
    own = None
    if request.get("kind") != "lora" and not os.path.isdir(
        _repo_folder(_hub_cache(), str(request.get("model") or ""))
    ):
        own = tempfile.mkdtemp(prefix="wfpy-dry-look-")
    try:
        engine._download({**request, "dryRun": True, **({"dryCache": own} if own else {})}, job)
    except HostError:
        pass
    finally:
        if own is not None:
            shutil.rmtree(own, ignore_errors=True)


class _PlannedOnly(BaseException):
    """A dry look's end, once the hub has said what it would fetch (or that
    it cannot say): a ``BaseException``, so that no library's ``except
    Exception`` goes on to the download."""


class _Tally:
    """What a download process will fetch and has written, said to its host
    as a ``progress`` line every ``DOWNLOAD_SAMPLE_S`` once known.

    What it will fetch is the hub's own answer, asked before the download by
    the same call with ``dry_run=True`` (huggingface_hub 1.x and 2.x): each
    file, its size where the hub gives one, and whether it is in the cache.
    What it has written is counted by the progress bars the hub is given
    (``tqdm_class``, ``_bar_class``): a snapshot's bar of the bytes written,
    to which each file's download adds its size and its bytes, or a single
    file's own bar. A hub without ``dry_run`` or ``tqdm_class`` is called
    as it is, and the host then says what it can see on disk."""

    def __init__(self, request: dict[str, Any], send: Callable[[dict[str, Any]], None]) -> None:
        self.request = request
        self.send = send
        self.lock = threading.Lock()
        self.files: dict[str, dict[str, Any]] = {}
        self.bars: list[Any] = []
        self.bar = _bar_class(self)
        self.cache = ""
        self.noted = False
        self.started_at = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self._stopped = threading.Event()
        self._last: dict[str, Any] | None = None
        self._last_checks: dict[str, Any] | None = None
        #: This download's partial files, by file name (`partial`): what
        #: its own note lists.
        self.partials: dict[str, dict[str, Any]] = {}
        #: The partial files the notes of the downloads before of the same
        #: revision and variant list, by file name: what this one goes on
        #: from (a partial is its blob's: one of another revision is never
        #: this download's).
        self.earlier: dict[str, dict[str, Any]] = {}
        #: This download's note, a file of its own: no two downloads write
        #: one note.
        #: (``WFPY_PULL_NOTE_TOKEN`` names it for a test that must know it.)
        token = os.environ.get("WFPY_PULL_NOTE_TOKEN") or os.urandom(8).hex()
        self.note_name = f"wfpy-pull.{token}.json"
        #: The bytes kept of each file in flight, by name.
        self.kept: dict[str, int] = {}
        #: The kept bytes the bars were given as their start (``initial``).
        self.resumed = 0
        self.restarted: list[dict[str, str]] = []
        #: A dry look (``wfpy models needed --sizes``): the plan, and no
        #: byte fetched nor note written after it.
        self.dry = bool(request.get("dryRun"))
        #: The bytes of continued files held to their hash so far (`_matches`),
        #: all files together, and the file being held now: a long check
        #: at the end of a large file is said, and is progress.
        self.checked = 0
        self.checking: dict[str, Any] | None = None

    def planned(self, download: Callable[..., Any]) -> Callable[..., Any]:
        """``download`` (the hub's ``snapshot_download`` or
        ``hf_hub_download``), asked first what it will fetch, then called
        with the tally's progress bars; as it is where the hub cannot be
        asked, and for a look into the cache."""
        try:
            parameters = inspect.signature(download).parameters
        except (TypeError, ValueError):
            parameters = {}  # type: ignore[assignment]
        if "dry_run" not in parameters or "tqdm_class" not in parameters:
            if self.dry:
                # A hub that cannot be asked: a dry look fetches nothing.
                def unasked(*args: Any, **kwargs: Any) -> Any:
                    if kwargs.get("local_files_only"):
                        return download(*args, **kwargs)
                    raise _PlannedOnly()

                return unasked
            return download

        def planned_download(*args: Any, **kwargs: Any) -> Any:
            if kwargs.get("local_files_only") or kwargs.get("dry_run") or kwargs.get("tqdm_class"):
                return download(*args, **kwargs)
            try:
                plan = download(*args, **{**kwargs, "dry_run": True})
            except Exception:  # noqa: BLE001 - the download that follows says it
                plan = None
            if plan is not None:
                self.plan(plan if isinstance(plan, list) else [plan])
            if self.dry:
                raise _PlannedOnly()  # what it would fetch, or None: unknown
            return download(*args, **{**kwargs, "tqdm_class": self.bar})

        planned_download.__wrapped__ = download  # type: ignore[attr-defined]
        return planned_download

    def plan(self, infos: list[Any]) -> None:
        """The files of a download (the hub's ``DryRunFileInfo``), added to
        those of the downloads before it in this process (a pipeline whose
        card names another repository)."""
        with self.lock:
            for info in infos:
                path = str(getattr(info, "local_path", "") or "")
                size = getattr(info, "file_size", None)
                name = str(getattr(info, "filename", ""))
                cached = bool(getattr(info, "is_cached", False))
                self.files[path or str(len(self.files))] = {
                    "name": name,
                    "bytes": int(size) if isinstance(size, int) else None,
                    "cached": cached,
                    "path": path,
                }
                last = self.earlier.get(name)
                if last is not None and not cached and name not in self.kept:
                    try:
                        held = os.path.getsize(last["path"])
                    except OSError:
                        held = 0
                    # A part longer than the file is no part of it.
                    if size is None or not isinstance(size, int) or held <= size:
                        self.kept[name] = held
            too_large = self._past_http_bound()
        if too_large is not None:
            name, size, bound = too_large
            raise OSError(
                f"{name} is {size:,} bytes, past the {bound:,} the hub library fetches over plain "
                "HTTP, which wfpy's downloads use so that a stopped one goes on; set "
                "WFPY_DOWNLOAD_XET=1 in the host's env to fetch it by Xet (a stopped download "
                "then starts its files in flight over)"
            )
        self._say()

    def _past_http_bound(self) -> tuple[str, int, int] | None:
        """A file to fetch over plain HTTP from its start whose size is past
        the hub's bound for it (``MAX_HTTP_DOWNLOAD_SIZE``, 50 GB in 2.8),
        which ``http_get`` refuses at its first byte: (name, size, bound)."""
        if os.environ.get("HF_HUB_DISABLE_XET") != "1":
            return None
        constants = sys.modules.get("huggingface_hub.constants")
        bound = getattr(constants, "MAX_HTTP_DOWNLOAD_SIZE", None)
        if not isinstance(bound, int):
            return None
        for f in self.files.values():
            if f["cached"] or not isinstance(f["bytes"], int) or self.kept.get(f["name"]):
                continue
            if f["bytes"] > bound:
                return f["name"], f["bytes"], bound
        return None

    def start(self, cache: str) -> None:
        self.cache = cache
        notes = _pull_notes(cache, self.request)
        for entry in _notes_partials(cache, notes):
            self.earlier[entry["name"]] = entry
        threading.Thread(target=self._sample, name="download-tally", daemon=True).start()

    def partial(self, name: str, path: str, size: int | None, kept: int, resumed: int) -> None:
        """A file the download fetches into wfpy's partial file ``path``,
        ``kept`` bytes of it there already. A partial of the same file that
        an earlier download of this revision and variant kept under another
        etag (the file changed on the server) is removed, unless a download
        fetches it now (`_unlink_unless_locked`), and said. The note is
        written again."""
        with self.lock:
            last = self.earlier.pop(name, None)
            self.partials[name] = {"name": name, "path": path, "bytes": size}
            self.kept[name] = kept
            self.resumed += resumed
        if last is not None and last["path"] != path and os.path.lexists(last["path"]):
            if _unlink_unless_locked(self.cache, str(self.request.get("model")), last["path"]):
                self.say_restarted(
                    name, "changed on the server since the last download: fetched from its start"
                )
        self.note(again=True)

    def no_bar_from(self, had: int) -> None:
        """Kept bytes no bar was given as its start (the hub asked a range
        and made no bar: the server had no byte past them)."""
        with self.lock:
            self.resumed -= had

    def from_its_start(self, name: str, had: int, why: str) -> None:
        """A file whose kept bytes were given up (``had`` of them, which the
        bars were given as their start: the server sent the whole file),
        said in ``restarted``."""
        with self.lock:
            self.kept[name] = 0
            self.resumed -= had
        self.say_restarted(name, why)

    def partial_done(self, name: str) -> None:
        with self.lock:
            self.partials.pop(name, None)
        self.note(again=True)

    def say_restarted(self, name: str, why: str) -> None:
        with self.lock:
            self.restarted.append({"name": name, "why": why})

    def stop(self) -> None:
        self._stopped.set()
        self._say()

    def _sample(self) -> None:
        while not self._stopped.wait(DOWNLOAD_SAMPLE_S):
            self._say()

    def _say(self) -> None:
        state = self.state()
        if state is None:
            # A hub that gives no plan: the hash check of a continued file
            # is said all the same, since no byte arrives during it and the
            # client counts it as progress (`bytesChecked`).
            checks = self.checks()
            if checks is not None and checks != self._last_checks:
                self._last_checks = checks
                try:
                    self.send({"check": checks})
                except (OSError, ValueError):
                    pass
            return
        if state == self._last:
            return
        self._last = state
        self.note()
        try:
            self.send({"progress": state})
        except (OSError, ValueError):
            pass

    def state(self) -> dict[str, Any] | None:
        with self.lock:
            if not self.files:
                return None
            files = list(self.files.values())
            written = sum(bar.n for bar in self.bars if bar.counts == "written") - self.resumed
            received = sum(bar.n for bar in self.bars if bar.counts == "received")
            kept = {name: n for name, n in self.kept.items() if n}
            restarted = list(self.restarted)
            in_flight = [entry["path"] for entry in self.partials.values()]
            checked = self.checked
            checking = dict(self.checking) if self.checking else None
        left = [f for f in files if not f["cached"] and not os.path.lexists(f["path"])]
        largest = max(left, key=lambda f: f["bytes"] or -1, default=None)
        return {
            "filesTotal": len(files),
            "filesCached": sum(1 for f in files if f["cached"]),
            "filesDone": len(files) - len(left),
            "bytesTotal": sum(f["bytes"] or 0 for f in files),
            "sizesUnknown": sum(1 for f in files if f["bytes"] is None),
            "bytesCached": sum(f["bytes"] or 0 for f in files if f["cached"]),
            "written": int(written),
            "received": int(received),
            "bytesKept": sum(kept.values()),
            "partialsKept": len(kept),
            "inFlight": sum(_size_of(path) or 0 for path in in_flight),
            "restarted": restarted,
            "largestLeft": (
                {"name": largest["name"], "bytes": largest["bytes"]} if largest else None
            ),
            "checked": checked,
            "checking": checking,
        }

    def check(self, name: str, size: int) -> Callable[[int], None]:
        """A continued file ``name`` of ``size`` bytes being held to its hash:
        the count `_matches` calls after each block it read."""
        with self.lock:
            self.checking = {"name": name, "bytes": size, "bytesChecked": 0}

        def read(n: int) -> None:
            with self.lock:
                self.checked += n
                if self.checking is not None:
                    self.checking["bytesChecked"] += n

        return read

    def checked_all(self) -> None:
        with self.lock:
            self.checking = None

    def checks(self) -> dict[str, Any] | None:
        """The hash checks so far (``checked``, ``checking``), or None before
        the first: what is said of them where the hub gave no plan."""
        with self.lock:
            if not self.checked and self.checking is None:
                return None
            return {
                "checked": self.checked,
                "checking": dict(self.checking) if self.checking else None,
            }

    def note(self, again: bool = False) -> None:
        """Write the note of this download in the model's folder of the
        cache, once that folder is the hub's (it has made it for its first
        file), and ``again`` when its partial files change: a model's, never
        a LoRA's. Written beside and renamed; a note that cannot be written
        leaves the download as it is."""
        if (self.noted and not again) or not self.cache or self.dry:
            return
        folder = _repo_folder(self.cache, str(self.request.get("model")))
        if not os.path.isdir(folder):
            return
        with self.lock:
            # diffusers fetches the model's model_index.json before the
            # snapshot's plan: a folder that holds only it is not a download
            # that did not finish, and a note with no plan and no partial
            # file would make it one ("0 MB of 0 MB here").
            nothing = not self.files and not self.partials
        if nothing:
            if self.noted:
                try:
                    os.unlink(os.path.join(folder, self.note_name))
                except OSError:
                    pass
                self.noted = False
            return
        self.noted = True
        with self.lock:
            files = [
                {
                    "name": f["name"],
                    "bytes": f["bytes"],
                    "path": os.path.relpath(f["path"], folder) if f["path"] else "",
                }
                for f in self.files.values()
            ]
            partials = [
                {"name": p["name"], "path": os.path.relpath(p["path"], folder), "bytes": p["bytes"]}
                for p in self.partials.values()
            ]
        note = {
            "v": 1,
            "model": self.request.get("model"),
            "revision": self.request.get("revision"),
            "variant": self.request.get("variant"),
            # A LoRA's note names what a LoRA's pull names: its file too.
            **(
                {"kind": "lora", "weightName": self.request.get("weightName")}
                if self.request.get("kind") == "lora"
                else {}
            ),
            "startedAt": self.started_at,
            "files": files,
            "partials": partials,
        }
        beside = os.path.join(folder, f".{self.note_name}.tmp")
        try:
            with open(beside, "w", encoding="utf-8") as fp:
                json.dump(note, fp)
            os.replace(beside, os.path.join(folder, self.note_name))
        except OSError:
            try:
                os.unlink(beside)
            except OSError:
                pass


#: The arguments of the hub's ``file_download._download_to_tmp_and_move``
#: (huggingface_hub 2.8) that `_continued` takes in its place.
_TMP_AND_MOVE = (
    "incomplete_path",
    "destination_path",
    "url_to_download",
    "headers",
    "expected_size",
    "filename",
    "force_download",
    "etag",
    "xet_file_data",
)


def _install_continuation(tally: _Tally) -> bool:
    """Put `_continued` in place of the hub's ``_download_to_tmp_and_move``,
    which its download into the cache calls by its module's name; False,
    and the hub as it is, where the hub has not the calls it takes."""
    try:
        hub_file = importlib.import_module("huggingface_hub.file_download")
        original = getattr(hub_file, "_download_to_tmp_and_move")  # noqa: B009
        http_get = getattr(hub_file, "http_get")  # noqa: B009
        move = getattr(hub_file, "_chmod_and_move")  # noqa: B009
        if not set(_TMP_AND_MOVE) <= set(inspect.signature(original).parameters):
            return False
        if "resume_size" not in inspect.signature(http_get).parameters:
            return False
    except (ImportError, AttributeError, TypeError, ValueError):
        return False
    continued = _continued(hub_file, original, http_get, move, tally)
    setattr(hub_file, "_download_to_tmp_and_move", continued)  # noqa: B010
    return True


def _continued(
    hub_file: Any, original: Any, http_get: Any, move: Any, tally: _Tally
) -> Callable[..., None]:
    """The hub's download of one file into the cache, with a partial file
    of wfpy's (``<blob>.wfpy-partial``) in place of its own: opened to
    append, the bytes it holds asked of the server no more (``http_get``'s
    ``resume_size``, a ``Range`` request; a server that answers the whole
    file has it written again from its start), kept at any end but the
    file's, and moved to the blob once whole. A file that went on is held
    to the hub's size and, where the ``etag`` is one, its SHA-256 or git
    hash before it becomes a blob; one that does not match is fetched again
    from its start, once, and said. The Xet downloader, where it is in use,
    is called as the hub calls it."""

    def download(
        incomplete_path: Any,
        destination_path: Any,
        url_to_download: str,
        headers: dict[str, str],
        expected_size: int | None,
        filename: str,
        force_download: bool,
        etag: str | None,
        xet_file_data: Any,
        tqdm_class: Any = None,
    ) -> None:
        xet = getattr(hub_file, "is_xet_available", lambda: False)
        if xet_file_data is not None and xet():
            original(
                incomplete_path=incomplete_path,
                destination_path=destination_path,
                url_to_download=url_to_download,
                headers=headers,
                expected_size=expected_size,
                filename=filename,
                force_download=force_download,
                etag=etag,
                xet_file_data=xet_file_data,
                tqdm_class=tqdm_class,
            )
            return
        destination = str(destination_path)
        if os.path.exists(destination) and not force_download:
            return
        partial = destination + PARTIAL_SUFFIX
        kept = _size_of(partial)
        given_up = None
        if kept and not _hashed(etag):
            given_up = "the hub gives no hash to hold the part kept to"
        elif kept and expected_size is not None and kept > expected_size:
            given_up = "the part kept is longer than the file"
        if kept and (force_download or given_up):
            _unlink(partial)
            if given_up and not force_download:
                tally.say_restarted(filename, f"{given_up}: fetched from its start")
            kept = 0
        _check_space(hub_file, expected_size, kept, destination)
        went_on = kept > 0
        for attempt in (1, 2):
            have = _size_of(partial)
            resumed = have if expected_size is None or have < expected_size else 0
            tally.partial(filename, partial, expected_size, have if attempt == 1 else 0, resumed)
            if expected_size is None or have < expected_size:
                with open(partial, "ab") as raw:
                    out = _Truncations(raw)
                    try:
                        http_get(
                            url_to_download,
                            out,
                            resume_size=have,
                            headers=headers,
                            expected_size=expected_size,
                            displayed_filename=filename,
                            tqdm_class=tqdm_class,
                        )
                    except Exception as exc:
                        # 416: the part kept is all there is (a size the
                        # hub did not give); its hash says whether it is.
                        if not (have and _status_of(exc) == 416):
                            raise
                        tally.no_bar_from(resumed)  # the hub made no bar
                if out.truncated and have:
                    # The server sent the whole file, not the bytes after
                    # the part kept: the hub wrote it again from its start.
                    tally.from_its_start(
                        filename,
                        resumed,
                        "the server sent the whole file, not the bytes after the part kept: "
                        "fetched from its start",
                    )
            if not went_on:
                break
            # The whole file is read for its hash, a long time for a large
            # one: said, so that a download stopped by no byte arriving is
            # not stopped for it (`_progress_fields`' ``bytesChecked``).
            try:
                same = _matches(
                    partial, expected_size, etag, tally.check(filename, _size_of(partial))
                )
            finally:
                tally.checked_all()
            if same:
                break
            if attempt == 2:
                raise OSError(
                    f"{filename}: fetched again from its start, and still not the file the hub "
                    "names (its size or its hash)"
                )
            tally.say_restarted(
                filename,
                "the part kept from the last download is not the file the hub names: fetched "
                "again from its start",
            )
            _unlink(partial)
        # The hub's own move (its permissions, its rename), given paths as it
        # is given them.
        move(type(destination_path)(partial), destination_path)
        tally.partial_done(filename)

    download.__wrapped__ = original  # type: ignore[attr-defined]
    return download


def _size_of(path: str) -> int:
    try:
        return os.path.getsize(path)
    except OSError:
        return 0


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


def _hashed(etag: str | None) -> bool:
    """Whether an ``etag`` is a hash a file can be held to (`_matches`): a
    file's SHA-256 or its git blob hash. A mirror may give neither."""
    tag = (etag or "").strip('"').lower()
    return bool(re.fullmatch(r"[0-9a-f]{64}|[0-9a-f]{40}", tag))


def _status_of(exc: BaseException) -> int | None:
    """The HTTP status of the hub's error, where it has a response."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    return status if isinstance(status, int) else None


class _Truncations:
    """A partial file as ``http_get`` is given it, which notes a truncate:
    the hub's answer to a server that sent the whole file for a ``Range``."""

    def __init__(self, raw: Any) -> None:
        self._raw = raw
        self.truncated = False

    def truncate(self, *args: Any) -> int:
        self.truncated = True
        return int(self._raw.truncate(*args))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._raw, name)


def _check_space(hub_file: Any, size: int | None, kept: int, destination: str) -> None:
    """The hub's warning of too little disk space for a file
    (``_check_disk_space``, which its own download into the cache gives and
    `_continued` takes the place of), for what is left of it."""
    import pathlib

    check = getattr(hub_file, "_check_disk_space", None)
    if size is None or not callable(check):
        return
    try:
        check(size - kept, pathlib.Path(destination).parent)
    except Exception:  # noqa: BLE001 - a warning only, as the hub's
        pass


def _matches(
    path: str, size: int | None, etag: str | None, read: Callable[[int], None] | None = None
) -> bool:
    """Whether the file ``path`` is the one the hub names: its size, and
    its SHA-256 (a large file's ``etag``) or its git blob hash (a small
    file's), where the ``etag`` is one of those; ``read`` is told the bytes
    of each block hashed."""
    have = _size_of(path)
    if size is not None and have != size:
        return False
    tag = (etag or "").strip('"').lower()
    if re.fullmatch(r"[0-9a-f]{64}", tag):
        digest = hashlib.sha256()
    elif re.fullmatch(r"[0-9a-f]{40}", tag):
        digest = hashlib.sha1()  # noqa: S324 - git's own hash of a blob
        digest.update(b"blob %d\0" % have)
    else:
        return True
    rate = float(os.environ.get("WFPY_HASH_BYTES_PER_S") or 0)
    size_of_block = max(1, int(rate / 4)) if rate > 0 else HASH_BLOCK
    with open(path, "rb") as fp:
        for block in iter(lambda: fp.read(size_of_block), b""):
            digest.update(block)
            if read is not None:
                read(len(block))
            if rate > 0:
                time.sleep(len(block) / rate)
    return digest.hexdigest() == tag


def _bar_class(tally: _Tally) -> type:
    """The progress bar a download process gives the hub (``tqdm_class``):
    it draws nothing and counts. The hub makes one with ``unit="B"`` for the
    bytes written (a snapshot's ``Reconstructing ...``, a file's own) and
    one for the bytes its Xet downloader receives (``Downloading bytes``,
    ``<file>: downloading bytes``), and one for the files done, which is not
    counted here: a file is done when its link in the snapshot is there."""

    def _nothing(*args: Any, **kwargs: Any) -> None:
        return None

    class Bar:
        def __init__(self, iterable: Any = None, *args: Any, **kwargs: Any) -> None:
            self.iterable = iterable
            self.total = kwargs.get("total")
            self.n = kwargs.get("initial") or 0
            self.desc = str(kwargs.get("desc") or "")
            self.unit = kwargs.get("unit")
            self.counts: str | None = None
            if self.unit == "B":
                self.counts = "received" if "downloading bytes" in self.desc.lower() else "written"
                with tally.lock:
                    tally.bars.append(self)

        def update(self, n: Any = 1) -> None:
            with tally.lock:
                self.n += n or 0

        def __iter__(self) -> Any:
            return iter(self.iterable or ())

        def __enter__(self) -> Any:
            return self

        def __exit__(self, *exc: Any) -> None:
            return None

        @property
        def format_dict(self) -> dict[str, Any]:
            return {"n": self.n, "total": self.total, "rate": None, "elapsed": 0}

        def __getattr__(self, name: str) -> Any:
            # A method of tqdm's that draws (refresh, close, set_postfix_str,
            # set_description, ...): nothing to draw.
            if name.startswith("__"):
                raise AttributeError(name)
            return _nothing

    return Bar


def _is_note_name(name: str) -> bool:
    """A file name of a note of wfpy's: each download writes one of its own,
    ``wfpy-pull.<hex>.json`` (`_Tally.note_name`); ``wfpy-pull.json`` is the
    one name of the notes before, read as one of them."""
    if name == PULL_NOTE:
        return True
    head, _, rest = name.partition(".")
    token, _, ext = rest.partition(".")
    return (
        head == PULL_NOTE[: -len(".json")]
        and ext == "json"
        and 8 <= len(token) <= 32
        and all(c in "0123456789abcdef" for c in token)
    )


def _pull_notes(
    cache: str, request: dict[str, Any], any_revision: bool = False
) -> list[tuple[str, dict[str, Any]]]:
    """The notes of wfpy's downloads of the model ``request`` names, in its
    folder of the cache, each a file of its download's (path, note), the
    newest last: those of the same revision and variant, or with
    ``any_revision`` every one of the model; a LoRA's (``kind``) apart from
    a model's, and each of its own weight file (``weightName``). A note that does not read as
    one (`_note_files`), another program's or a hand edit, is no note."""
    folder = _repo_folder(cache, str(request.get("model")))
    try:
        names = [n for n in os.listdir(folder) if _is_note_name(n)]
    except OSError:
        return []
    found = []
    for name in names:
        path = os.path.join(folder, name)
        try:
            with open(path, encoding="utf-8") as fp:
                note = json.load(fp)
            when = os.path.getmtime(path)
        except (OSError, ValueError):
            continue
        if not isinstance(note, dict) or _note_files(note.get("files")) is None:
            continue
        if _note_partials(note.get("partials")) is None:
            continue
        # A LoRA's note is of its weight file, whatever the revision (a
        # model's and a snapshot LoRA's have none).
        keys: tuple[str, ...] = ("model", "weightName")
        if not any_revision:
            keys += ("revision", "variant")
        if any((note.get(key) or None) != (request.get(key) or None) for key in keys):
            continue
        # A LoRA's notes and a model's are of two pulls, whatever the names.
        if (note.get("kind") == "lora") != (request.get("kind") == "lora"):
            continue
        found.append((when, path, note))
    return [(path, note) for _when, path, note in sorted(found, key=lambda f: (f[0], f[1]))]


def _pull_note(cache: str, request: dict[str, Any]) -> dict[str, Any] | None:
    """The newest note of the model's revision and variant (`_pull_notes`)."""
    notes = _pull_notes(cache, request)
    return notes[-1][1] if notes else None


def _notes_partials(cache: str, notes: list[tuple[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    """The partial files the notes list, each once (by its path), with the
    path made the cache's."""
    seen: dict[str, dict[str, Any]] = {}
    for path, note in notes:
        folder = os.path.dirname(path)
        for partial in _note_partials(note.get("partials")) or []:
            where = os.path.join(folder, partial["path"])
            seen.setdefault(where, {**partial, "path": where})
    return list(seen.values())


def _unlink_unless_locked(cache: str, model: str, path: str) -> bool:
    """Remove wfpy's partial file ``path`` unless a download is fetching its
    file now, in any process: holding the hub's own lock of that file
    (``<cache>/.locks/<repo>/<etag>.lock``, the ``flock`` of its
    ``filelock``) across the removal, taken without a wait, so that no
    download takes it between the look and the removal. False, and the
    file left, where the lock is another's. Where ``flock`` is not
    (Windows) the file is removed unchecked."""
    try:
        import fcntl
    except ImportError:
        _unlink(path)
        return True
    etag = os.path.basename(path)[: -len(PARTIAL_SUFFIX)]
    locks = os.path.join(cache, ".locks", os.path.basename(_repo_folder(cache, model)))
    try:
        os.makedirs(locks, exist_ok=True)
        fd = os.open(os.path.join(locks, f"{etag}.lock"), os.O_RDWR | os.O_CREAT, 0o664)
    except OSError:
        return False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            return False
        _unlink(path)
        return True
    finally:
        os.close(fd)  # the lock goes with the descriptor


def _note_files(files: Any) -> list[dict[str, Any]] | None:
    """A note's files, each a name, a size (an int, or None where the hub
    gave none) and a path inside the model's folder (relative, and no
    ``..`` leaves it); None when one does not read so."""
    if not isinstance(files, list):
        return None
    read = []
    for entry in files:
        if not isinstance(entry, dict):
            return None
        size, path = entry.get("bytes"), entry.get("path", "")
        if size is not None and (isinstance(size, bool) or not isinstance(size, int)):
            return None
        if not isinstance(path, str) or os.path.isabs(path):
            return None
        if path and os.path.normpath(path).split(os.sep)[0] == os.pardir:
            return None
        read.append({"name": str(entry.get("name") or ""), "bytes": size, "path": path})
    return read


def _note_partials(partials: Any) -> list[dict[str, Any]] | None:
    """A note's partial files of wfpy's, each a name, a size and a path
    inside the model's folder that ends in `PARTIAL_SUFFIX`; None when one
    does not read so (no list: none)."""
    if partials is None:
        return []
    read = _note_files(partials)
    if read is None or any(not p["path"].endswith(PARTIAL_SUFFIX) for p in read):
        return None
    return read


def _unfinished(
    cache: str, request: dict[str, Any], any_revision: bool = False
) -> dict[str, Any] | None:
    """What the cache holds of what wfpy's downloads that did not finish
    wanted: read from the cache now, the notes saying only what was wanted
    and when (the newest's files and start; the partial files of every
    note of the revision and variant, or with ``any_revision`` of the
    model, each once)."""
    notes = _pull_notes(cache, request, any_revision)
    if not notes:
        return None
    folder, note = os.path.dirname(notes[-1][0]), notes[-1][1]
    files = _note_files(note.get("files")) or []
    kept = [_size_of(p["path"]) for p in _notes_partials(cache, notes)]
    have = [f for f in files if f["path"] and os.path.exists(os.path.join(folder, f["path"]))]
    started = note.get("startedAt")
    return {
        "filesTotal": len(files),
        "filesHave": len(have),
        "bytesTotal": sum(f["bytes"] or 0 for f in files),
        "bytesHave": sum(f["bytes"] or 0 for f in have),
        "sizesUnknown": sum(1 for f in files if f["bytes"] is None),
        "startedAt": started if isinstance(started, str) else None,
        "partialsKept": sum(1 for n in kept if n),
        "bytesKept": sum(kept),
    }


def _discard(request: dict[str, Any], label: str) -> dict[str, Any]:
    """``wfpy models pull NAME --discard`` (``--lora`` too): what downloads
    of the model or LoRA that did not finish kept (their partial files,
    their notes), removed, for a download nobody will go on with; refused
    while one of its files is being fetched."""
    busy = _partials_in_flight(_hub_cache(), request)
    if busy:
        raise HostError(
            "in-flight",
            f"{label}: a download of it is in flight ({busy[0]} is being fetched): "
            "nothing removed. Stop that pull, or let it finish, then discard",
        )
    # Every note of the model, each partial removed under its file's
    # lock (a pull that takes it after the look above keeps its own).
    kept = _unfinished(_hub_cache(), request, any_revision=True)
    busy = _drop_pull_note(_hub_cache(), request, any_revision=True)
    if busy:
        raise HostError(
            "in-flight",
            f"{label}: a download of it began while it was discarded ({busy[0]} is "
            "being fetched): that file and its note left. Stop that pull, or let it "
            "finish, then discard",
        )
    return {"cached": False, "discarded": kept, "cache": _hub_cache()}


def _partials_in_flight(cache: str, request: dict[str, Any]) -> list[str]:
    """The files of the model's notes' partials (every revision's) that a
    download is fetching now, in any process: the hub holds its lock of the
    file (``<cache>/.locks/<repo>/<etag>.lock``, ``filelock``'s ``flock``)
    while it downloads it, so a lock this process cannot take at once is a
    download in flight. Where ``flock`` is not (Windows) nothing is found."""
    partials = _notes_partials(cache, _pull_notes(cache, request, any_revision=True))
    try:
        import fcntl
    except ImportError:
        return []
    busy = []
    repo = os.path.basename(_repo_folder(cache, str(request.get("model"))))
    for partial in partials:
        etag = os.path.basename(partial["path"])[: -len(PARTIAL_SUFFIX)]
        lock = os.path.join(cache, ".locks", repo, f"{etag}.lock")
        try:
            fd = os.open(lock, os.O_RDWR)
        except OSError:
            continue  # no lock file: no download has it
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(fd, fcntl.LOCK_UN)
        except OSError:
            busy.append(partial["name"])
        finally:
            os.close(fd)
    return busy


def _drop_pull_note(cache: str, request: dict[str, Any], any_revision: bool = False) -> list[str]:
    """Remove the notes of wfpy's downloads of the model ``request`` names
    and the partial files they list: those of its revision and variant, now
    whole (another's whole copy does not make them true), or with
    ``any_revision`` every one (``--discard``). A partial file whose file a
    download is fetching now is left (`_unlink_unless_locked`), with every
    note that lists it; the names of those files."""
    model = str(request.get("model"))
    busy: list[str] = []
    for path, note in _pull_notes(cache, request, any_revision):
        folder = os.path.dirname(path)
        left = [
            p["name"]
            for p in _note_partials(note.get("partials")) or []
            if not _unlink_unless_locked(cache, model, os.path.join(folder, p["path"]))
        ]
        if left:
            busy += left
        else:
            _unlink(path)
    return busy


# ── A model of the hub, asked about (``wfpy models search``, ``inspect``) ──
#
# What a person needs to choose a model before any weight is fetched: the
# hub's listing, and one repository's facts, read by the hub's library in a
# worker of their own, and the load's own checks (`_check_classes`,
# `_check_listing`, `_check_tokenizers`, `_check_kind`, and the class that
# ``AutoPipelineForText2Image`` and ``from_pipe`` would make, by diffusers'
# own `_get_task_class`) applied to ``model_index.json`` and the
# repository's file listing as the hub gives them. Nothing is written into
# the person's cache here: a small file (``model_index.json``, the card) is
# read through a cache of its own, removed after (`_hub_file`); what a pull
# would fetch is the dry look of ``models needed --sizes`` (`_dry_look`), a
# download process that fetches no weight. The token is the library's to
# find, as for a download: wfpy gives none.

#: The forms ``wfpy models search --task`` takes, each with the hub's
#: pipeline tag its models are listed under and the kind of agent that runs
#: it. An image-to-image or inpainting agent loads a text-to-image model and
#: makes its form with ``from_pipe`` (`_FROM_PIPE`): its models are listed
#: as text to image.
HUB_TASKS = {
    "text-to-image": ("text-to-image", "image"),
    "image-to-image": ("text-to-image", "image"),
    "inpainting": ("text-to-image", "image"),
    "text-to-video": ("text-to-video", "video"),
    "image-to-video": ("image-to-video", "video"),
    "text-to-audio": ("text-to-audio", "audio"),
}
#: The mapping of diffusers' ``auto_pipeline`` each auto pipeline of the
#: engine makes its class by: ``AutoPipelineForText2Image.from_pretrained``
#: for a load, and ``from_pipe`` of the others (`_FROM_PIPE`).
_AUTO_MAPPINGS = {
    "text-to-image": "AUTO_TEXT2IMAGE_PIPELINES_MAPPING",
    "image-to-image": "AUTO_IMAGE2IMAGE_PIPELINES_MAPPING",
    "inpainting": "AUTO_INPAINT_PIPELINES_MAPPING",
}
#: What an image agent of each form made by ``from_pipe`` is given.
_FORM_INPUTS = {
    "image-to-image": "a reference image",
    "inpainting": "a reference image and a mask",
}
#: The bytes of a model's card ``inspect`` gives; the rest is cut.
CARD_BYTES = 20_000
#: The most bytes of a card, or of a ``model_index.json``, ``inspect``
#: fetches, by the size the hub lists: a larger one is not fetched.
HUB_FILE_MOST = 1_000_000
#: The most rows a search gives.
SEARCH_MOST = 100
#: How long the hub's listing (``search``) and its facts of one repository
#: (``inspect``) are waited for, each.
LISTING_S = 30.0
INFO_S = 30.0
#: The most weight files at the top of a repository with no
#: ``model_index.json`` whose header ``inspect`` reads to tell a LoRA.
LORA_FILES_MOST = 8
#: A variant's name as ``inspect`` says it, from a weight file's name.
_VARIANT_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}")
#: How long ``inspect`` reads the headers of a model's weight files on the
#: hub, in all, and each; and the most files it reads. Past either, the
#: memory is counted from the files' sizes, and says so.
HEADERS_S = 60.0
HEADER_S = 10.0
HEADERS_MOST = 64
#: What a search asks the hub of each model it lists.
_LISTED = [
    "cardData",
    "siblings",
    "downloads",
    "likes",
    "lastModified",
    "gated",
    "pipeline_tag",
    "library_name",
    "config",
    "tags",
]
#: The names, in a hub error's classes, of a hub that could not be reached:
#: httpx's (the hub's client) and the standard library's.
_UNREACHED = (
    "OfflineModeIsEnabled",
    "ConnectError",
    "ConnectTimeout",
    "ReadTimeout",
    "WriteTimeout",
    "PoolTimeout",
    "TimeoutException",
    "NetworkError",
    "TransportError",
    "ConnectionError",
    "TimeoutError",
)


def _class_names(exc: BaseException) -> list[str]:
    return [cls.__name__ for cls in type(exc).__mro__]


def _gated(exc: BaseException | None) -> bool:
    """Whether the hub refused a gated repository's file (its 401 without a
    token, its 403 with the token of an account that did not accept the
    model's conditions): a ``GatedRepoError`` in the error or what it was
    raised from (diffusers chains the hub's error under its own)."""
    seen = 0
    while exc is not None and seen < 8:
        if "GatedRepoError" in _class_names(exc):
            return True
        exc = exc.__cause__ or exc.__context__
        seen += 1
    return False


def gated_said(
    model: str, token_env: Any, option: bool = False, request: dict[str, Any] | None = None
) -> InParts:
    """What a person reads when the hub refused a gated model's files: the
    model first, then what to do, in the order it is done; with ``option``,
    the variable is named by ``--token-env`` (``inspect``, ``search``), else
    by the table of the request (a LoRA's ``[loras.<name>]``, a model's
    ``[models.<name>]``). The token's value is never said, only the name of
    the variable that holds it."""
    page = f"https://huggingface.co/{model}"
    lora = (request or {}).get("kind") == "lora"
    table_name = (request or {}).get("name")
    kind = "loras" if lora else "models"
    table = f"[{kind}.{table_name}]" if table_name else f"the {'LoRA' if lora else 'model'}'s table"
    if token_env:
        return InParts(
            ("reason", f"The hub refused the token in {token_env} for the model {model}. The "
             "account that token belongs to has not accepted the model's licence, or the token "
             "cannot read it."),
            ("", " "),
            ("fix", f"Open {page} while signed in as that account, and accept the licence. Then "
             "try again."),
            page=page,
        )  # fmt: skip
    name = (
        "give its name to --token-env: --token-env HF_TOKEN"
        if option
        else f'name that variable in {table}: token_env = "HF_TOKEN"'
    )
    return InParts(
        ("reason", f"The model {model} is gated: the hub gives its files only to an account that "
         "accepted its licence, and wfpy sent no token."),
        ("", " "),
        ("fix", f"Open {page} while signed in, and accept the licence. Then make a read token at "
         "https://huggingface.co/settings/tokens, put it in a variable of the host's environment "
         f"(HF_TOKEN, for example), and {name}."),
        page=page,
    )  # fmt: skip


def _hub_token(request: dict[str, Any], host: Any, label: str) -> Any:
    """The token ``inspect`` gives the hub, as a pull does: the value of the
    variable ``tokenEnv`` names (``--token-env``, a table's ``token_env``),
    else ``False``, none: a token in ``HF_TOKEN`` or the hub's token file is
    never sent."""
    token_env = request.get("tokenEnv")
    if not token_env:
        return False
    value = os.environ.get(str(token_env))
    if not value:
        raise HostError(
            "bad-options",
            f"{label}: --token-env names {token_env}, which is not set in the environment of "
            f"host '{host.name}': set it there (the environment wfpy runs in, or the host's "
            f"env), or leave --token-env out",
        )
    return value


def _hub_failure(
    exc: BaseException, what: str, host: Any, request: dict[str, Any] | None = None
) -> HostError:
    """A question to the hub that failed, as an error the person reads in
    one line: ``hub-unreachable`` (offline, no network, a timeout),
    ``no-access`` (a gated repository whose files the hub refused, said
    before the no such repository its error class derives from),
    ``not-on-the-hub`` (no such repository or revision, which is what the
    hub says of a private one too), else ``failed`` with the hub's words."""
    names = _class_names(exc)
    first = _first_line(exc)
    if _gated(exc):
        model = str((request or {}).get("model") or what)
        token_env = (request or {}).get("tokenEnv")
        # `search` and `inspect` ask: the variable is named by --token-env.
        said = gated_said(model, token_env, option=True)
        return HostError("no-access", said.with_detail(first))
    if "OfflineModeIsEnabled" in names:
        return HostError(
            "hub-unreachable",
            f"{what}: the hub is not asked, since HF_HUB_OFFLINE is set for host "
            f"'{host.name}': unset it to ask the hub",
        )
    if "RevisionNotFoundError" in names:
        return HostError("not-on-the-hub", f"{what}: the hub has no such revision ({first})")
    if "RepositoryNotFoundError" in names:
        return HostError(
            "not-on-the-hub",
            f"{what}: the hub has no such repository, or none this machine may see ({first})",
        )
    if any(name in _UNREACHED for name in names) or (
        "LocalEntryNotFoundError" in names and exc.__cause__ is not None
    ):
        return HostError("hub-unreachable", f"{what}: the hub could not be reached: {first}")
    return HostError("failed", f"{what}: the hub answered {type(exc).__name__}: {first}")


def _bounded(call: Callable[[], Any], seconds: float, bound: str, what: str) -> Any:
    """``call()``, waited for ``seconds`` at most, on a thread of its own:
    the hub library's listing takes no timeout. Past it, ``hub-unreachable``
    naming the bound; the thread is left to the question's process, which
    ends with the question."""
    done: dict[str, Any] = {}
    ended = threading.Event()

    def run() -> None:
        try:
            done["value"] = call()
        except BaseException as exc:  # noqa: BLE001 - raised on the caller's thread
            done["error"] = exc
        finally:
            ended.set()

    threading.Thread(target=run, name=f"wfpy-hub-{bound}", daemon=True).start()
    if not ended.wait(seconds):
        raise HostError(
            "hub-unreachable", f"{what}: the hub did not answer within {bound} = {seconds:g} s"
        )
    if "error" in done:
        raise done["error"]
    return done.get("value")


def _keep_off_xet() -> None:
    """A question's reads over plain HTTP: the Xet downloader's chunk cache
    is in the person's ``HF_HOME``, and nothing of a search or an inspect
    is left there. Set before the hub's library is imported in the
    question's process, and on its constants where it was."""
    os.environ["HF_HUB_DISABLE_XET"] = "1"
    constants = sys.modules.get("huggingface_hub.constants")
    if constants is not None and hasattr(constants, "HF_HUB_DISABLE_XET"):
        setattr(constants, "HF_HUB_DISABLE_XET", True)  # noqa: B010 - the library's module


def _sibling_names(info: Any) -> list[str] | None:
    """The files the hub lists of a repository, or None where it gave no
    list."""
    siblings = getattr(info, "siblings", None)
    if siblings is None:
        return None
    names = []
    for sibling in siblings:
        name = sibling.get("rfilename") if isinstance(sibling, dict) else None
        name = name or getattr(sibling, "rfilename", None)
        if isinstance(name, str):
            names.append(name)
    return names


def _no_index(label: str) -> str:
    """The load's words for a repository with no ``model_index.json``
    (`_model_index`)."""
    return f"{label}: no model_index.json can be read in the repository: it has none"


def _auto_class(diffusers: Any, form: str, name: str) -> Any:
    """The class diffusers' auto pipeline of ``form`` makes of a pipeline
    of the class ``name``, by its own `_get_task_class`; None where it has
    none (where the load, or ``from_pipe``, raises ValueError)."""
    auto = importlib.import_module("diffusers.pipelines.auto_pipeline")
    mapping = getattr(auto, _AUTO_MAPPINGS[form])
    made = auto._get_task_class(mapping, name, False)
    return made if isinstance(made, type) else None


def _form_verdict(
    diffusers: Any,
    name: Any,
    form: str,
    label: str,
    configs: Callable[[], tuple[Any, list[Any], Any] | str] | None = None,
) -> dict[str, Any]:
    """Whether the engine runs a pipeline of the class ``name`` for an agent
    of ``form``, by the load's checks of the class (no weight read): the
    class it would call, and its call's arguments, where it does. A
    text-to-video class whose family has an image-to-video form
    (`VIDEO_IMAGE_FORMS`) runs image to video where the model's configs say
    so: ``configs`` gives them (the pipeline's, each transformer's, the
    VAE's), or why they were not read; without them (a search's row) the
    verdict is ``unknown``."""
    try:
        _check_classes({"_class_name": name}, label, diffusers)
        named = getattr(diffusers, str(name))
        called = _check_class(diffusers, named.__name__, form, label)
        if form == "image-to-video" and "image" not in _call_parameters(named):
            made_of = VIDEO_IMAGE_FORMS.get(named.__name__)
            if made_of is None:
                why = _reference_refused(diffusers, named.__name__, lambda: ({}, [], {}))
                raise _reference_refusal(label, named.__name__, str(why), agent=False)
            read = configs() if configs is not None else "inspect reads them"
            if isinstance(read, str):
                return {
                    "verdict": "unknown",
                    "reason": f"{named.__name__} takes no image; {made_of}, made of its "
                    f"modules, runs its weights where its configs say so: {read}",
                    "class": made_of,
                }
            try:
                configs_read = read
                why = _reference_refused(diffusers, named.__name__, lambda: configs_read)
            except ConfigNotRead as exc:
                return {
                    "verdict": "unknown",
                    "reason": f"{named.__name__} takes no image; {made_of}, made of its "
                    f"modules, runs its weights where its configs say so, and {exc}",
                    "class": made_of,
                }
            if why is not None:
                raise _reference_refusal(label, named.__name__, why, agent=False)
            called = getattr(diffusers, made_of)
    except HostError as exc:
        return {"verdict": "refused", "code": exc.code, "reason": exc.message}
    params = _call_parameters(called)
    taken = sorted(
        arg
        for arg, p in params.items()
        if arg != "self" and p.kind not in (p.VAR_KEYWORD, p.VAR_POSITIONAL)
    )
    return {"verdict": "runs", "class": called.__name__, "callParameters": taken}


def _hub_listing(files: list[str]) -> Listing:
    """`Listing` of a repository's files as the hub lists them."""
    folders: dict[str, list[str]] = {}
    for path in files:
        if "/" in path:
            folder, name = path.split("/", 1)
            if "/" not in name:
                folders.setdefault(folder, []).append(name)

    def names(component: str) -> list[str] | None:
        return folders.get(component)

    return names


def _hub_file(
    hub: Any, model: str, name: str, revision: str, most: int | None, token: Any
) -> bytes:
    """A small file of a repository, read through a cache of its own,
    removed after: none of it is left in the person's cache, where a
    model's folder with no weights would read as a model not whole."""
    folder = tempfile.mkdtemp(prefix="wfpy-hub-")
    try:
        path = hub.hf_hub_download(
            model, name, revision=revision, cache_dir=folder, token=token
        )
        with open(path, "rb") as fp:
            return fp.read() if most is None else fp.read(most + 1)
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _hub_configs(
    hub: Any, model: str, revision: str, token: Any, index: dict[str, Any], sizes: dict[str, Any]
) -> tuple[Any, list[Any], Any] | str:
    """The configs `_image_form_refused` reads of a repository: its
    ``model_index.json`` (read already), each transformer's ``config.json``
    and the VAE's, each read through a cache of its own as ``model_index.json``
    is; or why they were not read."""
    names = []
    for component in ("transformer", "transformer_2"):
        entry = index.get(component)
        if entry is None:
            continue
        if not isinstance(entry, list) or len(entry) != 2:
            return f"its model_index.json's {component} is not a [library, class] pair"
        if entry[0] is not None:
            names.append(component)
    read: dict[str, Any] = {}
    for component in [*names, "vae"]:
        path = f"{component}/config.json"
        size = sizes.get(path)
        if path not in sizes:
            return f"the repository has no {path}"
        if not isinstance(size, int) or size > HUB_FILE_MOST:
            return (
                f"its {path} is not within the HUB_FILE_MOST = {HUB_FILE_MOST} bytes inspect "
                "fetches"
            )
        try:
            value = json.loads(_hub_file(hub, model, path, revision, HUB_FILE_MOST, token))
        except Exception as exc:  # noqa: BLE001 - not read, said
            return f"its {path} was not read: {_first_line(exc)}"
        if not isinstance(value, dict):
            return f"its {path} is not a JSON object"
        read[component] = value
    return index, [read[c] for c in names], read["vae"]


def _hub_shift(
    hub: Any, model: str, revision: str, token: Any, index: dict[str, Any], sizes: dict[str, Any]
) -> dict[str, Any]:
    """Whether the repository's scheduler reads ``options["shift"]``, from its
    ``scheduler/scheduler_config.json`` on the hub: ``takes`` with the key
    its class reads and the value its config gives (the library's default,
    1.0, where it gives none), ``refused`` with why, or ``unknown`` with
    why it was not read."""
    entry = index.get("scheduler")
    if not isinstance(entry, list) or len(entry) != 2 or not isinstance(entry[1], str):
        return {"verdict": "unknown", "reason": "its model_index.json names no scheduler class"}
    cls = entry[1]
    if cls not in SHIFTS:
        return {"verdict": "refused", "class": cls, "reason": _shift_refused(cls, {})}
    path = "scheduler/scheduler_config.json"
    size = sizes.get(path)
    if not isinstance(size, int) or size > HUB_FILE_MOST:
        return {
            "verdict": "unknown",
            "class": cls,
            "reason": f"its {path} is not listed within the HUB_FILE_MOST = {HUB_FILE_MOST} "
            "bytes inspect fetches",
        }
    try:
        config = json.loads(_hub_file(hub, model, path, revision, HUB_FILE_MOST, token))
    except Exception as exc:  # noqa: BLE001 - not read, said
        return {"verdict": "unknown", "class": cls, "reason": f"its {path} was not read: {exc}"}
    if not isinstance(config, dict):
        return {"verdict": "unknown", "class": cls, "reason": f"its {path} is not a JSON object"}
    why = _shift_refused(cls, config)
    if why is not None:
        return {"verdict": "refused", "class": cls, "reason": why}
    key = SHIFTS[cls][0]
    default = config.get(key, 1.0)
    if isinstance(default, bool) or not isinstance(default, (int, float)):
        return {
            "verdict": "unknown",
            "class": cls,
            "reason": f"its {path} gives {key} as {json.dumps(default)}, not a number",
        }
    return {"verdict": "takes", "class": cls, "key": key, "default": default}


def _hub_refusals(
    engine: Any, request: dict[str, Any], job: Job, label: str
) -> Refusals | HostError:
    """`refused_before_load` of a model not in the cache, from its
    repository's ``model_index.json`` and configs on the hub, as ``inspect``
    reads them (no weight fetched); or why they were not read, as the error
    a question to the hub ends with (`_hub_failure`)."""
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    model = str(request.get("model") or "")
    revision = str(request.get("revision") or "") or None
    try:
        token = _hub_token(request, job.host, label)
        info = _bounded(
            lambda: hub.HfApi().model_info(
                model, revision=revision, files_metadata=True, token=token, timeout=INFO_S
            ),
            INFO_S + 5,
            "INFO_S",
            model,
        )
        commit = str(getattr(info, "sha", "") or "") or revision or "main"
        sizes = {
            str(s.rfilename): getattr(s, "size", None)
            for s in getattr(info, "siblings", None) or []
        }
        index = _hub_index(hub, model, commit, token, label)
    except HostError as exc:
        why = f"the hub's files were not read: {exc.message}"
        return HostError(exc.code, why, parts=exc.parts)
    except Exception as exc:  # noqa: BLE001 - not read, said
        if _gated(exc):
            said = gated_said(model, request.get("tokenEnv"), request=request)
            said = said.after("the hub's files were not read. ").with_detail(_first_line(exc))
            return HostError("no-access", said)
        code = _hub_failure(exc, model, job.host, request).code
        return HostError(code, f"the hub's files were not read: {_first_line(exc)}")

    def configs() -> tuple[Any, list[Any], Any]:
        read = _hub_configs(hub, model, commit, token, index, sizes)
        if isinstance(read, str):
            raise ConfigNotRead(read)
        return read

    return (
        refused_before_load(engine._diffusers, request, index, configs, label, job.host.name)
        or Refusals()
    )


def _hub_index(hub: Any, model: str, revision: str, token: Any, label: str) -> dict[str, Any]:
    """A repository's ``model_index.json``, read as a load reads it
    (`_model_index`, its words), through a cache of its own, removed
    after."""
    folder = tempfile.mkdtemp(prefix="wfpy-hub-")
    try:
        path = hub.hf_hub_download(
            model, "model_index.json", revision=revision, cache_dir=folder, token=token
        )
        return _model_index(os.path.dirname(path), label, "the repository")
    finally:
        shutil.rmtree(folder, ignore_errors=True)


def _top_weights(
    hub: Any, model: str, commit: str | None, sizes: dict[str, Any], token: Any, access: Any
) -> dict[str, Any] | None:
    """For a repository with no ``model_index.json``, its safetensors files
    at its top, and whether they are a LoRA's: a file whose header names a
    LoRA's layers (`_DOWN_KEYS`, as a load counts them) is one; ``lora``
    null where the headers were not read. ``weightName`` where exactly one
    file is a LoRA's: the file a ``[loras.*]`` table names."""
    files = sorted(n for n in sizes if "/" not in n and n.endswith(".safetensors"))
    if not files:
        return None
    said: dict[str, Any] = {"files": files, "lora": None, "loraFiles": [], "weightName": None}
    if access == "refused" or not commit:
        said["why"] = "the headers of a gated model's files are read only with access to it"
        return said
    if len(files) > LORA_FILES_MOST:
        said["why"] = f"{len(files)} files, more than the {LORA_FILES_MOST} inspect reads"
        return said
    api = hub.HfApi()
    lora_files = []
    for name in files:
        try:
            meta = api.parse_safetensors_file_metadata(
                model, name, revision=commit, token=token, timeout=HEADER_S
            )
        except Exception as exc:  # noqa: BLE001 - not read, said
            said["why"] = f"the header of {_plain(name)} was not read: {_first_line(exc)}"
            return said
        if any(str(key).endswith(_DOWN_KEYS) for key in meta.tensors):
            lora_files.append(name)
    said["lora"] = bool(lora_files)
    said["loraFiles"] = lora_files
    if len(lora_files) == 1:
        said["weightName"] = lora_files[0]
    elif lora_files:
        said["why"] = "more than one file of LoRA weights: a [loras.*] table names one of them"
    else:
        said["why"] = "no file's header names a LoRA's layers: a model in one file, not loaded"
    return said


def _hub_loaded(
    hub: Any,
    model: str,
    commit: str | None,
    weights: dict[str, Any],
    dtype: Any,
    token: Any,
    access: Any,
    parts: dict[str, str] | None = None,
) -> dict[str, Any]:
    """``loadedBytes``: the bytes the weights take loaded at ``dtype`` (a
    part's own where ``parts`` gives it), from
    the headers of the files a load reads, each read on the hub without its
    weights (the hub library's ``parse_safetensors_file_metadata``) and
    counted as a load counts a file in the cache (`_header_bytes`);
    ``loadedFrom`` ``headers``. Where they cannot all be read within
    ``HEADERS_S``, ``loadedBytes`` is null, ``loadedFrom`` ``sizes`` and
    ``loadedWhy`` says why."""
    parts = parts or {}
    at = _dtype_said(dtype, parts) if isinstance(dtype, str) else dtype

    def rough(why: str) -> dict[str, Any]:
        return {"loadedBytes": None, "loadedAt": at, "loadedFrom": "sizes", "loadedWhy": why}

    if not isinstance(dtype, str) or dtype not in _DTYPE_BYTES:
        return rough("the host's device, and so the dtype a load takes, is not known")
    if access == "refused":
        return rough("the headers of a gated model's files are read only with access to it")
    if not weights or not commit:
        return rough("no weight file of the model is known")
    files = [f"{c}/{n}" for c, w in weights.items() for n in w["files"]]
    if len(files) > HEADERS_MOST:
        return rough(f"{len(files)} weight files, more than the {HEADERS_MOST} inspect reads")
    api = hub.HfApi()
    deadline = time.monotonic() + HEADERS_S
    total = 0
    by_component: dict[str, int] = {}
    for name in files:
        left = deadline - time.monotonic()
        if left <= 0:
            return rough(f"the headers took longer than {HEADERS_S:g} s")
        try:
            meta = api.parse_safetensors_file_metadata(
                model, name, revision=commit, token=token, timeout=min(HEADER_S, left)
            )
            header = {
                key: {"dtype": t.dtype, "data_offsets": list(t.data_offsets)}
                for key, t in meta.tensors.items()
            }
            component = name.split("/", 1)[0]
            size = _header_bytes(header, _DTYPE_BYTES[parts.get(component, dtype)])
        except Exception as exc:  # noqa: BLE001 - the sizes, said why
            return rough(f"the header of {name} was not read: {_first_line(exc)}")
        total += size
        by_component[component] = by_component.get(component, 0) + size
    for component, size in by_component.items():
        weights[component]["loadedBytes"] = size
    said: dict[str, Any] = {"loadedBytes": total, "loadedAt": at, "loadedFrom": "headers"}
    if parts:
        said["loadedAtParts"] = {"default": dtype, **parts}
    return said


def _licence_named(info: Any, model: str, revision: str) -> dict[str, Any]:
    """The licence's own name and link, where the card's metadata gives
    them (``license_name``, ``license_link``): what a licence the hub calls
    ``other`` is. A link to a file of the repository is made the file's
    address on the hub; a link is kept only where it is http or https."""
    card = getattr(info, "card_data", None)
    name = getattr(card, "license_name", None) if card is not None else None
    link = getattr(card, "license_link", None) if card is not None else None
    if isinstance(link, str) and link and "://" not in link and ":" not in link and model:
        link = f"https://huggingface.co/{model}/blob/{revision}/{link.lstrip('./')}"
    if not (isinstance(link, str) and re.fullmatch(r"https?://[!-~]+", link)):
        link = None  # a file, a script, anything but a web page: not said
    return {
        "licenseName": name if isinstance(name, str) and name else None,
        "licenseLink": link,
        # Both are the card's metadata: the publisher's word, as the card is.
        "licenseBy": "publisher",
    }


def _licence(info: Any) -> str | None:
    card = getattr(info, "card_data", None)
    said = getattr(card, "license", None) if card is not None else None
    if isinstance(said, str) and said:
        return said
    for tag in getattr(info, "tags", None) or []:
        if isinstance(tag, str) and tag.startswith("license:"):
            return tag[len("license:") :]
    return None


def _when(value: Any) -> str | None:
    if value is None:
        return None
    iso = getattr(value, "isoformat", None)
    return str(iso() if callable(iso) else value)


def _listed_class(info: Any) -> Any:
    """The pipeline class the hub's listing says a model's
    ``model_index.json`` names, or None where it says none."""
    config = getattr(info, "config", None)
    said = config.get("diffusers") if isinstance(config, dict) else None
    return said.get("_class_name") if isinstance(said, dict) else None


def _memory_of(torch: Any, device: str) -> tuple[int | None, str]:
    """The memory a model's weights go in on ``device``, in bytes, and what
    it is: a CUDA card's, the Mac's working set for MPS, the machine's."""
    if device.startswith("cuda"):
        return int(torch.cuda.mem_get_info(device)[1]), "the card's memory"
    if device == "mps":
        recommended = getattr(getattr(torch, "mps", None), "recommended_max_memory", None)
        if callable(recommended):
            return int(recommended()), "the Mac's recommended working set for MPS"
    return _machine_memory(), "the machine's memory"


def _machine_memory() -> int | None:
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, ValueError, OSError):
        return None


def _hub_search(engine: Any, request: dict[str, Any], job: Job) -> dict[str, Any]:
    """``wfpy models search``: the hub's listing of diffusers models for
    the words and the form, most downloaded first, each with the engine's
    verdict on the class the listing names."""
    _keep_off_xet()
    _torch, diffusers = engine._modules(job.host)
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    form = str(request.get("task") or "text-to-image")
    if form not in HUB_TASKS:
        raise HostError("bad-request", f"task {form!r} is none of {', '.join(HUB_TASKS)}")
    words = " ".join(str(w) for w in request.get("words") or []) or None
    limit = max(1, min(int(request.get("limit") or 20), SEARCH_MOST))
    try:
        listed = _bounded(
            lambda: list(
                hub.HfApi().list_models(
                    filter="diffusers",
                    search=words,
                    pipeline_tag=HUB_TASKS[form][0],
                    sort="downloads",
                    limit=limit,
                    expand=_LISTED,
                    token=False,
                )
            ),
            LISTING_S,
            "LISTING_S",
            "the hub's listing",
        )
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - said in one line
        raise _hub_failure(exc, "the hub's listing", job.host, request) from None
    rows = []
    for info in listed:
        name = _listed_class(info)
        label = str(getattr(info, "id", ""))
        files = _sibling_names(info)
        if files is not None and "model_index.json" not in files:
            # What inspect says of it, from the listing's files: the load's
            # refusal of a repository with no model_index.json.
            said: dict[str, Any] = {
                "verdict": "refused",
                "code": "failed",
                "reason": _no_index(label),
            }
        elif name is None:
            said = {
                "verdict": "unknown",
                "reason": "the listing names no pipeline class: inspect reads its model_index.json",
            }
        else:
            said = _form_verdict(diffusers, name, form, label)
            if said["verdict"] == "runs":
                said = {
                    "verdict": "candidate",
                    "reason": f"its pipeline, {name}, is one the engine runs for {form}: "
                    "inspect checks its weights and its size",
                    "class": said["class"],
                }
        gated = getattr(info, "gated", None)
        rows.append(
            {
                "model": label,
                "listedAs": getattr(info, "pipeline_tag", None),
                "downloads": getattr(info, "downloads", None),
                "likes": getattr(info, "likes", None),
                "lastModified": _when(getattr(info, "last_modified", None)),
                "license": _licence(info),
                **_licence_named(info, str(getattr(info, "id", "") or ""), "main"),
                "gated": bool(gated),
                "pipeline": name if isinstance(name, str) else None,
                **said,
            }
        )
    return {"task": form, "words": request.get("words") or [], "models": rows}


def _hub_inspect(engine: Any, request: dict[str, Any], job: Job) -> dict[str, Any]:
    """``wfpy models inspect``: one repository's facts, and the engine's
    verdict on it, from its listing, its ``model_index.json`` and its card;
    no weight is fetched."""
    _keep_off_xet()
    torch, diffusers = engine._modules(job.host)
    hub = importlib.import_module("huggingface_hub")
    _keep_off_xet()
    model = str(request.get("model") or "")
    revision = str(request.get("revision") or "") or None
    variant = str(request.get("variant") or "") or None
    label = model
    token = _hub_token(request, job.host, label)
    try:
        info = _bounded(
            lambda: hub.HfApi().model_info(
                model, revision=revision, files_metadata=True, token=token, timeout=INFO_S
            ),
            INFO_S + 5,
            "INFO_S",
            model,
        )
    except HostError:
        raise
    except Exception as exc:  # noqa: BLE001 - said in one line
        if any("Timeout" in name for name in _class_names(exc)):
            raise HostError(
                "hub-unreachable", f"{model}: the hub did not answer within INFO_S = {INFO_S:g} s"
            ) from None
        raise _hub_failure(exc, model, job.host, request) from None
    commit = str(getattr(info, "sha", "") or "") or None
    sizes = {
        str(s.rfilename): getattr(s, "size", None) for s in getattr(info, "siblings", None) or []
    }
    listing = _hub_listing(list(sizes))
    gated = getattr(info, "gated", None)
    reply: dict[str, Any] = {
        "model": model,
        "revisionAsked": revision,
        "revision": commit,
        "lastModified": _when(getattr(info, "last_modified", None)),
        "downloads": getattr(info, "downloads", None),
        "likes": getattr(info, "likes", None),
        "license": _licence(info),
        **_licence_named(info, model, commit or "main"),
        "gated": bool(gated),
        "gatedHow": gated if isinstance(gated, str) else None,
        # ``open``; for a gated model ``granted`` where its files were read
        # with the token given, ``refused`` where they were not.
        "access": "granted" if gated else "open",
        "listedAs": getattr(info, "pipeline_tag", None),
        "library": getattr(info, "library_name", None),
    }
    index: dict[str, Any] | None = None
    index_why = ""
    # A repository the load refuses for its model_index.json: none, one that
    # is not JSON or not an object (`_model_index`, the load's words).
    index_refused: HostError | None = None
    index_size = sizes.get("model_index.json")
    if "model_index.json" not in sizes:
        index_refused = HostError("failed", _no_index(label))
    elif not isinstance(index_size, int) or index_size > HUB_FILE_MOST:
        index_why = (
            f"its model_index.json is {index_size} bytes, more than the HUB_FILE_MOST = "
            f"{HUB_FILE_MOST} inspect fetches"
            if isinstance(index_size, int)
            else "the hub lists no size of its model_index.json, which inspect fetches only "
            "within HUB_FILE_MOST"
        )
    else:
        try:
            index = _hub_index(hub, model, commit or "main", token, label)
        except HostError as exc:
            index_refused = exc
        except Exception as exc:  # noqa: BLE001 - gated, or the hub gone: said
            if "GatedRepoError" in _class_names(exc):
                index_why = str(gated_said(model, request.get("tokenEnv"), option=True))
                reply["access"] = "refused"
            else:
                raise _hub_failure(exc, model, job.host, request) from None
    pipeline = index.get("_class_name") if index is not None else _listed_class(info)
    reply["pipeline"] = pipeline if isinstance(pipeline, str) else None
    reply["pipelineFrom"] = (
        "model_index.json" if index is not None else ("listing" if pipeline is not None else None)
    )
    # The load's own checks of the files, without the weights.
    checked: dict[str, Any] = {"verdict": "runs", "code": None, "reason": ""}
    components: list[str] = []
    if index_refused is not None:
        checked = {
            "verdict": "refused",
            "code": index_refused.code,
            "reason": index_refused.message,
        }
        if "model_index.json" not in sizes:
            top = _top_weights(hub, model, commit, sizes, token, reply.get("access"))
            if top is not None:
                reply["topWeights"] = top
    elif index is None:
        checked = {"verdict": "unknown", "code": None, "reason": index_why}
    else:
        try:
            components = _check_listing(listing, index, label, diffusers, "the repository")
            _check_tokenizers(job.host, "", index, label, listing)
        except HostError as exc:
            checked = {"verdict": "refused", "code": exc.code, "reason": exc.message}
    if index is None and index_refused is None and isinstance(pipeline, str):
        # What the class alone says, for a model whose files are not read.
        try:
            _check_classes({"_class_name": pipeline}, label, diffusers)
        except HostError as exc:
            checked = {"verdict": "refused", "code": exc.code, "reason": exc.message}
    kind = None
    forms: dict[str, Any] = {}
    if isinstance(pipeline, str) or isinstance(pipeline, list):
        named = getattr(diffusers, str(pipeline), None) if isinstance(pipeline, str) else None
        kind = "video" if named is not None and _makes_frames(named) else "image"
        if named is not None and _makes_sound(named):
            kind = "audio"
        configs: Callable[[], tuple[Any, list[Any], Any] | str] | None = None
        if index is not None and checked["verdict"] == "runs":
            read_index = index
            once: list[tuple[Any, list[Any], Any] | str] = []

            def configs() -> tuple[Any, list[Any], Any] | str:
                # Read once, for the image-to-video form and the frames.
                if not once:
                    once.append(
                        _hub_configs(hub, model, commit or "main", token, read_index, sizes)
                    )
                return once[0]
        for form, (_tag, of_kind) in HUB_TASKS.items():
            if of_kind == kind:
                forms[form] = _form_verdict(diffusers, pipeline, form, label, configs)
    reply["kind"] = kind
    reply["forms"] = forms
    if isinstance(pipeline, str):
        # What its class, and its image-to-video form, call beyond the
        # engine's packages, and whether this host's interpreter has it.
        needs = packages_needed({"forms": [IMAGE_TO_VIDEO]}, pipeline, index)
        component_classes = _component_classes(index)
        reply["packages"] = [
            {
                "class": n["class"],
                "form": None if n["class"] in (pipeline, *component_classes) else IMAGE_TO_VIDEO,
                "package": n["package"],
                "installed": _found(n["module"]),
            }
            for n in needs
        ]
        lacking = packages_refused([pipeline, *component_classes], label, job.host.name)
        if lacking is not None and checked["verdict"] == "runs":
            checked = {"verdict": "refused", "code": "engine-missing", "reason": str(lacking)}
        # A form is refused as its load is: by its own class's packages, and
        # the model's (one rule with the run's check, `_check_packages`).
        for form, verdict in forms.items():
            if verdict.get("verdict") != "runs":
                continue
            made = str(verdict.get("class") or pipeline)
            said = lacking or (
                packages_refused([made], label, job.host.name, _TO_VIDEO_FROM_A_PICTURE)
                if made != pipeline
                else None
            )
            if said is not None:
                refusal = {"verdict": "refused", "code": "engine-missing", "reason": str(said)}
                forms[form] = refusal
    reply["checks"] = checked
    if index is not None and checked["verdict"] == "runs" and kind is not None:
        # The shift its scheduler reads (`SHIFTS`), from the scheduler's
        # config on the hub, and the frame counts a video comes back as.
        reply["shift"] = _hub_shift(hub, model, commit or "main", token, index, sizes)
        if isinstance(pipeline, str) and pipeline in ROUNDS_FRAMES:
            read = configs() if configs is not None else "not read"
            rule = None if isinstance(read, str) else _wan_frames_rule(pipeline, read[2])
            if rule is not None:
                reply["framesRule"] = rule
            factor = None if isinstance(read, str) else wan_size_factor(pipeline, read[1], read[2])
            if factor is not None:
                reply["sizeMultipleOf"] = factor
        if (
            isinstance(pipeline, str)
            and index is not None
            and kind == "video"
            and any(
                isinstance(index.get(part), list) and index[part] and index[part][0] is not None
                for part in VIDEO_SOUND_PARTS
            )
        ):
            reply["soundDropped"] = _sound_dropped(pipeline)
        if isinstance(pipeline, str) and pipeline in LONGEST_SOUND_FROM and configs is not None:
            read = configs()
            if not isinstance(read, str):
                try:
                    longest = longest_sound(pipeline, lambda: read)
                except ConfigNotRead:
                    longest = None
                if longest is not None:
                    reply["longestSound"] = {
                        "seconds": float(_seconds_said(longest[0])), "from": longest[1]
                    }  # fmt: skip
    # Its weights: safetensors only, by component, and their variants.
    safetensors = True
    variants: set[str] = set()
    weights: dict[str, Any] = {}
    found: dict[str, list[str]] = {}
    for component in components or sorted(
        {p.split("/", 1)[0] for p in sizes if "/" in p and p.endswith(_WEIGHT_EXTS)}
    ):
        safe, other = _weights_among(listing(component))
        if not safe and not other:
            continue  # a scheduler, a tokenizer: no weights
        if other and not safe:
            safetensors = False
        named = (_variant_of(n) for n in safe)
        variants.update(v for v in named if v and _VARIANT_NAME.fullmatch(v))
        found[component] = safe
    if variant is None and request.get("preferVariant") in variants:
        # The variant a table names where the repository has it (fp16): the
        # weights, the memory and the fetch said are that variant's.
        variant = str(request["preferVariant"])
    for component, safe in found.items():
        chosen = _chosen_weights(safe, variant)
        known = [sizes.get(f"{component}/{n}") for n in chosen]
        weights[component] = {
            "files": chosen,
            "bytes": sum(int(b) for b in known if isinstance(b, int))
            if all(isinstance(b, int) for b in known)
            else None,
        }
    reply["safetensors"] = safetensors
    reply["variants"] = sorted(variants)
    reply["variant"] = variant
    every = [w["bytes"] for w in weights.values()]
    reply["weights"] = {
        "components": weights,
        "bytes": sum(every) if every and all(b is not None for b in every) else None,
        "variantFound": variant is None or variant in variants,
    }
    # This machine: the host's device and its memory.
    machine: dict[str, Any] = {"device": None, "memoryBytes": None, "memoryOf": None}
    try:
        device = _torch_device(torch, job.host)
        total, of = _memory_of(torch, device)
        machine.update(
            device=device,
            memoryBytes=total,
            memoryOf=of,
            ramBytes=_machine_memory(),
            loadDtype=_dtype_name("auto", device),
        )
    except HostError as exc:
        machine["why"] = exc.message
    except Exception as exc:  # noqa: BLE001 - the memory unknown, said
        machine["why"] = f"{type(exc).__name__}: {exc}"
    reply["machine"] = machine
    # The parts of its pipeline a table may give a dtype of their own
    # (`PART_DTYPES`), among those it has.
    takes = PART_DTYPES.get(str(pipeline), {}) if isinstance(pipeline, str) else {}
    reply["partsWithDtype"] = [p for p in sorted(takes) if not components or p in components]
    # The memory the weights take once loaded, at the dtype a load takes
    # there (the table's ``auto``), or at the dtype asked (``--dtype``),
    # from each file's header on the hub.
    dtype = request.get("dtype") or machine.get("loadDtype")
    parts: dict[str, str] = {}
    if request.get("dtypeParts"):
        parts = _part_dtypes(
            request, str(machine.get("device") or "cpu"), str(pipeline),
            components or None, label,
        )  # fmt: skip
    reply["weights"].update(
        _hub_loaded(hub, model, commit, weights, dtype, token, reply.get("access"), parts)
    )
    # The card: the publisher's text, cut.
    card = None
    card_size = sizes.get("README.md")
    if "README.md" in sizes and (not isinstance(card_size, int) or card_size > HUB_FILE_MOST):
        card = {
            "text": None,
            "cut": False,
            "bytes": card_size,
            "why": f"the card is {card_size} bytes, more than the HUB_FILE_MOST = {HUB_FILE_MOST} "
            "inspect fetches"
            if isinstance(card_size, int)
            else "the hub lists no size of the card, which inspect fetches only within "
            "HUB_FILE_MOST",
        }
    elif "README.md" in sizes:
        try:
            data = _hub_file(hub, model, "README.md", commit or "main", CARD_BYTES, token)
            card = {
                "text": data[:CARD_BYTES].decode("utf-8", "ignore"),
                "cut": len(data) > CARD_BYTES,
                "bytes": sizes.get("README.md"),
            }
        except Exception as exc:  # noqa: BLE001 - a card not read: said
            card = {"text": None, "cut": False, "why": _first_line(exc)}
    reply["card"] = card
    if checked["verdict"] != "refused" and commit:
        # What a pull would fetch, by the dry look of `models needed
        # --sizes`: said as its ``planned`` event.
        _dry_look(
            engine,
            {
                "model": model,
                "revision": commit,
                "variant": variant,
                "sizes": True,
                "tokenEnv": request.get("tokenEnv"),
            },
            job,
        )
    return reply


# ── The model's worker ───────────────────────────────────────────────────
#
# Each model of the host runs in a process of its own, the worker, which this
# file is too (``<python> -I <this file> --worker <engine> <host pid>``): its
# engine's libraries, its pipelines and its memory on the device are its
# own, and nothing of one model's library state reaches another's (a build's
# default dtype, ``nn.Module.register_parameter``, a scheduler's tensors).
# The host keeps the pool, the room, the residency and the downloads; it
# imports no engine library and holds nothing of the device. A worker reads
# its requests on stdin and writes its replies and events on stdout, as the
# host does with wfpy, and asks the host for what is the host's to give
# (room, a download) by an ``ask`` event that the host answers. Its end is
# its model's: a release, a load that is cancelled, a generation that does
# not stop within its bound, and a pipeline that raised each end the
# process, and with it all that it held.


def _write_line(out: IO[str], lock: Any, message: dict[str, Any]) -> None:
    """Write one line of the protocol, at most ``MAX_LINE_BYTES`` long: a
    reply that would be longer is replaced by an error that says so, and an
    event that would be is not sent."""
    # The id first: a line the reader cannot read whole still names its request.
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
    with lock:
        try:
            out.write(line + "\n")
            out.flush()
        except (BrokenPipeError, ValueError, OSError):
            # The reader is gone: the main thread reads the end of stdin and exits.
            pass


class _Listed:
    """A model of the host as a worker's messages list it (``_loaded_listing``):
    its own, or another worker's as the host said it."""

    def __init__(self, name: str, size: str, idle_s: float, model: Any = None) -> None:
        self.name = name
        # Another worker's model is none of this worker's: never the model a
        # message leaves out as its own (a load's is None until it loads).
        self.model = model if model is not None else self
        self._size = size
        self.last_used = time.monotonic() - idle_s

    def size(self) -> str:
        return self._size


#: The worker's own host, once ``_worker_main`` has made it: the fake engine
#: ends the host through it on cue (``crash_at_step``).
_WORKER_HOST: _WorkerHost | None = None


class _WorkerHost:
    """What an engine sees of the host from inside a model's worker: the
    host's settings, a way to send its events, and the room and the
    downloads, which it asks the host for (``ask``) and waits on."""

    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self.listed_files = _ListedFiles()
        self._write_lock = threading.Lock()
        self._guard = threading.Lock()
        self._answers: dict[Any, queue.Queue[dict[str, Any]]] = {}
        self._asks = 0
        self._local = threading.local()
        self.name = ""
        self.device = "auto"
        self.threads: int | None = None
        self.memory_mb: float | None = None
        self.headroom_mb = 2048.0
        self.max_concurrent = 1
        #: What the host's other processes held of the device when the
        #: generation in flight was sent (``_past_the_budget``).
        self.others_mb = 0
        #: PyTorch and the device, once this process holds a CUDA context,
        #: and what that context takes (``_context_mb``).
        self.torch: Any = None
        self.cuda = ""
        self.context_mb: int | None = None
        self.context_from = ""
        #: The worker's model, once loaded, and the host's other models as
        #: the host listed them with the request.
        self.model: Any = None
        self.label = ""
        #: The measure of the generation in flight (``_generate_in_the_worker``).
        self.peak: _Peak | None = None
        self.besides: list[dict[str, Any]] = []

    def send(self, message: dict[str, Any]) -> None:
        if "ok" in message:
            _flush_prints()
        _write_line(self._out, self._write_lock, message)

    def request_id(self) -> Any:
        """The request the calling thread runs."""
        return getattr(self._local, "rid", None)

    def ask(self, rid: Any, fields: dict[str, Any]) -> dict[str, Any]:
        """Ask the host, for request ``rid``, and wait for its answer: the
        host bounds and cancels what it does for it. Each ask has a number,
        which its answer carries: two threads of an engine may ask at once."""
        answers: queue.Queue[dict[str, Any]] = queue.Queue()
        with self._guard:
            self._asks += 1
            number = self._asks
            self._answers[number] = answers
        try:
            self.send({"id": rid, "event": "ask", "number": number, **fields})
            return answers.get()
        finally:
            with self._guard:
                self._answers.pop(number, None)

    def answer(self, message: dict[str, Any]) -> None:
        with self._guard:
            answers = self._answers.get(message.get("number"))
        if answers is not None:
            answers.put(message)

    @staticmethod
    def _raise_for(answer: dict[str, Any]) -> None:
        if answer.get("ok"):
            return
        if answer.get("code") == "cancelled":
            raise Cancelled()
        raise _error_of(answer)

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
        rid: Any = None,
    ) -> None:
        """Ask the host for room (``Host.make_room``): for a load's weights,
        or a LoRA's put into this worker's model (``owner``). On CUDA the
        process's context counts too: made after the room when another
        process of the host holds one (the host knows its size, and makes
        room for it), and before it, when asked, in a host that holds
        nothing on the device, where nothing could be released for it.
        ``rid`` is the request it is for, on a thread that is not the
        request's own."""
        if rid is None:
            rid = job.cancel.id if job is not None else self.request_id()
        if torch is not None and device == "mps" and self.context_mb is None:
            # A Mac's process makes no context: from its first room on, it
            # says what PyTorch's MPS allocator holds in it, as a CUDA
            # process says what its allocator reserves (``device_figures``).
            self.torch, self.cuda = torch, "mps"
            self.context_mb, self.context_from = 0, "mps"
        fields: dict[str, Any] = {
            "ask": "room",
            "weightsMb": int(weights_mb),
            "device": device,
            "what": what,
            "advice": advice,
            "lora": owner is not None,
        }
        while True:
            if self.context_mb is not None:
                fields["contextMb"] = self.context_mb
                fields["contextFrom"] = self.context_from
            answer = self.ask(rid, fields)
            if answer.get("context") and torch is not None and self.context_mb is None:
                self.make_context(torch, device)
                continue
            self._raise_for(answer)
            if torch is not None and device.startswith("cuda") and self.context_mb is None:
                self.make_context(torch, device)
            return

    def make_context(self, torch: Any, device: str) -> None:
        """Make this process's CUDA context and run a first small operation
        on the device, which loads the kernels every context holds once it
        has run anything (308 MiB at the context's making, 368 MiB after a
        first operation, on a V100); then measure it (``_context_mb``)."""
        torch.cuda.mem_get_info(device)
        try:
            probe = torch.ones(16, device=device)
            float((probe * 2).sum().item())
            del probe
        except Exception:  # noqa: BLE001 - measured as it is then
            traceback.print_exc()
        self.torch, self.cuda = torch, device
        self.context_mb, self.context_from = _context_mb(torch, device)

    def measure_from_now(self) -> None:
        """A generation loaded weights into its model (a LoRA's): they are
        the model's own, and the generation's peak is measured past them."""
        if self.peak is not None:
            self.peak.begin()

    def device_figures(self) -> dict[str, Any]:
        """What this process and the device hold, for the host's room."""
        torch, device = self.torch, self.cuda
        if torch is None:
            return {"freeMb": None}
        if device == "mps":
            # The machine's free memory is no figure of PyTorch's: the room
            # is memory_mb's, counted from what each process said after its
            # last load, generation or release (``_figures_of``), so no
            # figure of the process is sent here.
            return {
                "free": None,
                "contextMb": 0,
                "contextFrom": self.context_from,
                "device": device,
            }
        free, _total = torch.cuda.mem_get_info(device)
        return {
            "free": int(free),
            "reserved": int(torch.cuda.memory_reserved(device)),
            "allocated": int(torch.cuda.memory_allocated(device)),
            "contextMb": self.context_mb,
            "contextFrom": self.context_from,
            "device": device,
        }

    def download(
        self, request: dict[str, Any], job: Job, cache: str, partials: str, written: str
    ) -> None:
        """Have the host download into ``cache`` (``_run_download``): the
        download is the host's child, which ends with the host. ``partials``
        is the pattern of its unfinished files there, which a kill removes,
        and ``written`` the folder whose bytes are what it has fetched."""
        fields = {"request": request, "cache": cache, "partials": partials, "written": written}
        answer = self.ask(job.cancel.id, {"ask": "download", **fields})
        self._raise_for(answer)
        self.listed_files.remember(answer)

    def loaded_entries(self) -> list[Any]:
        """The host's models, this worker's among them, for a message."""
        listed = [
            _Listed(str(b.get("name")), str(b.get("size")), float(b.get("idleS") or 0))
            for b in self.besides
        ]
        if self.model is not None:
            size = f"{int(getattr(self.model, 'device_weights_mb', 0) or 0):,} MB of weights"
            listed.append(_Listed(self.label, size, 0.0, self.model))
        return listed


def _context_mb(torch: Any, device: str) -> tuple[int, str]:
    """What this process's CUDA context takes of the device, in MB, and how it
    is known: ``CONTEXT_ENV``; else NVML's figure of this process, less what
    PyTorch reserves; else ``CONTEXT_MB_ASSUMED``."""
    told = os.environ.get(CONTEXT_ENV)
    if told:
        try:
            return max(0, int(float(told))), "setting"
        except ValueError:
            pass
    try:
        import ctypes

        index = int(device.split(":")[1]) if ":" in device else 0
        props = torch.cuda.get_device_properties(index)
        bus = f"{props.pci_domain_id:08X}:{props.pci_bus_id:02X}:{props.pci_device_id:02X}.0"
        nvml = ctypes.CDLL("libnvidia-ml.so.1")
        if nvml.nvmlInit_v2() != 0:
            raise OSError("nvmlInit")
        handle = ctypes.c_void_p()
        if nvml.nvmlDeviceGetHandleByPciBusId_v2(bus.encode(), ctypes.byref(handle)) != 0:
            raise OSError("nvmlDeviceGetHandleByPciBusId")

        class _Info(ctypes.Structure):
            _fields_ = [
                ("pid", ctypes.c_uint),
                ("usedGpuMemory", ctypes.c_ulonglong),
                ("gpuInstanceId", ctypes.c_uint),
                ("computeInstanceId", ctypes.c_uint),
            ]

        count = ctypes.c_uint(256)
        infos = (_Info * 256)()
        if nvml.nvmlDeviceGetComputeRunningProcesses_v3(handle, ctypes.byref(count), infos):
            raise OSError("nvmlDeviceGetComputeRunningProcesses")
        for index in range(count.value):
            if infos[index].pid == os.getpid():
                used = int(infos[index].usedGpuMemory)
                reserved = int(torch.cuda.memory_reserved(device))
                return max(0, (used - reserved) // _MIB), "nvml"
    except Exception:  # noqa: BLE001 - no NVML, or not this process's figure: assumed
        pass
    return CONTEXT_MB_ASSUMED, "assumed"


def _die_with_the_host() -> None:
    """On Linux, have the kernel kill this worker when the host's thread that
    started it ends (prctl ``PR_SET_PDEATHSIG``): the host's ``_Spawner``,
    which lives as long as the host, so that a host killed outright leaves
    no worker even while the worker is inside a library's call. Elsewhere
    the end of its stdin and the watch of its parent end it."""
    if not sys.platform.startswith("linux"):
        return
    try:
        import ctypes

        ctypes.CDLL(None, use_errno=True).prctl(
            _PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0
        )
    except (OSError, AttributeError):
        pass


def _figures_of(whost: _WorkerHost, model: Any) -> dict[str, Any]:
    """What a worker's reply tells the host of its model and its process."""
    figures: dict[str, Any] = {
        "deviceWeightsMb": int(getattr(model, "device_weights_mb", 0) or 0),
        "callMb": getattr(model, "call_mb", None),
        "contextMb": whost.context_mb,
        "contextFrom": whost.context_from,
    }
    if whost.torch is not None:
        figures["reservedMb"] = (_process_memory(whost.torch, whost.cuda) or (0, 0))[0] // _MIB
        if whost.context_from == "nvml":
            # Measured again: a context grows with the libraries' kernels a
            # call loads (cuBLAS, cuDNN), and the room counts the largest.
            measured, how = _context_mb(whost.torch, whost.cuda)
            if how == "nvml" and measured > (whost.context_mb or 0):
                whost.context_mb = measured
                figures["contextMb"] = measured
    return figures


def _without_its_frames(exc: Exception) -> HostError | Cancelled:
    """An engine's error, for the worker to raise once its handler has
    ended: its traceback, and that of the error it was raised in, hold the
    engine's frames and the tensors in them, which would keep the memory the
    worker gives back. An error the engine does not name is said as
    ``failed``, its traceback in the log."""
    if isinstance(exc, (HostError, Cancelled)):
        exc.__context__ = exc.__cause__ = None
        return exc.with_traceback(None)
    traceback.print_exc()
    return HostError("failed", _error_words(exc))


def _load_in_the_worker(whost: _WorkerHost, engine: Engine, job: Job) -> Any:
    """An engine's load, with what wfpy does around every engine's: PyTorch
    out of memory said in the host's words, and the memory a load that
    failed held given back to the device, however it failed."""
    host: Any = whost
    failed: HostError | Cancelled
    try:
        return engine.load(job.request, job)
    except _oom_of(engine) as exc:
        said = _oom_message(host, engine.room_device(host)[1], "loading", whost.label, exc)
        failed = HostError("out-of-memory", said)
    except Exception as exc:  # noqa: BLE001 - raised below
        failed = _without_its_frames(exc)
    torch, device = engine.room_device(host)
    if torch is not None:
        _free_memory(torch, device)
    raise failed


def _generate_in_the_worker(
    whost: _WorkerHost,
    engine: Engine,
    request: dict[str, Any],
    cancel: Request,
    on_step: Callable[[int, int], None],
) -> dict[str, Any]:
    """An engine's generation, with what wfpy does around every engine's
    that uses PyTorch: its peak measured (``peakMb``, the model's
    ``call_mb``), the budget's check (``overBudget``), PyTorch's cache given
    back, and out of memory said in the host's words."""
    model = whost.model
    torch, device = engine.torch(), str(getattr(model, "device", "") or "")
    peak = whost.peak = _Peak(torch, device if torch is not None else "")

    def step(done: int, total: int) -> None:
        peak.sample()
        on_step(done, total)

    failed: HostError | Cancelled | None = None
    reply: dict[str, Any] = {}
    try:
        reply = engine.generate(model, request, cancel, step)
    except _oom_of(engine) as exc:
        video = getattr(model, "kind", "") == "video"
        host: Any = whost
        said = _oom_message(host, device, "generating with", whost.label, exc, model, video=video)
        # Only the engine knows whether its pipeline raised it.
        untrusted = bool(getattr(exc, "untrusted", False))
        if not untrusted:
            traceback.print_exc()
        failed = HostError("out-of-memory", said, untrusted=untrusted)
    except Exception as exc:  # noqa: BLE001 - raised below
        failed = _without_its_frames(exc)
    finally:
        whost.peak = None
    if failed is not None:
        # The handler has ended: the error, whose traceback held the call's
        # frames and the tensors in them, is gone when the memory is given
        # back, or when the host releases the model.
        if peak.measured and not getattr(failed, "untrusted", False):
            # The model stays: what the generation left goes back as after one
            # that ended well (below). On a Mac the next one, which takes the
            # same blocks, would else be measured as nothing.
            try:
                if _gives_its_cache_back(whost, peak) or _past_the_budget(
                    whost, torch, device, peak
                ):
                    _free_memory(torch, device)
            except Exception:  # noqa: BLE001 - the error to say is the generation's
                traceback.print_exc()
        raise failed
    if not peak.measured:
        return reply
    added = peak.added_mb()
    if getattr(model, "offload", "none") == "none":
        # This generation's: the model's weights on the device, and what the
        # generation added to them. An offloaded model's generation moves its
        # own weights onto the device and off again: its peak is not a figure
        # the rule counts, and it is not kept (What a release keeps).
        model.call_mb = max(model.call_mb or 0, added)
        reply["peakMb"] = model.device_weights_mb + added
    past = _past_the_budget(whost, torch, device, peak)
    if past is not None or _gives_its_cache_back(whost, peak):
        # PyTorch keeps what it reserved until it is given back, and each
        # later generation's peak would start from it: given back now, with
        # the outputs written, a later generation is said only if its own
        # peak goes past the budget. Under memory_mb, and on a Mac, it is
        # given back after every generation (``_gives_its_cache_back``).
        _free_memory(torch, device)
    if past is not None:
        _held_after(past, torch, device)
        reply["overBudget"] = past
    return reply


def _release_in_the_worker(engine: Engine, model: Any) -> None:
    """An engine's release of its model, and the memory it held given back
    to the device and to the system."""
    engine.release(model)
    _free_memory(engine.torch(), str(getattr(model, "device", "") or ""))
    _free_the_heap()


def _free_the_heap() -> None:
    """Have the C library give the system what nothing holds any more. glibc
    keeps a freed block of up to 32 MB for the next one, apart for each thread,
    and each load is on a thread of its own: MMAudio, which holds no tensor
    after its release, kept 4 to 5 GB more of the computer's memory at each one,
    17 GB after five, and 0.5 GB with this (2026-12-29). Another C library has
    no such call, and nothing is done there."""
    try:
        import ctypes

        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, ImportError, OSError, TypeError):
        pass


def _oom_of(engine: Engine) -> tuple[type[BaseException], ...]:
    """PyTorch's errors of a device out of memory; none for an engine
    without PyTorch."""
    torch = engine.torch()
    return _oom_types(torch) if torch is not None else ()


def _worker_run(
    whost: _WorkerHost,
    engine: Engine,
    requests: dict[Any, Request],
    op: str,
    rid: Any,
    message: dict[str, Any],
) -> None:
    """One request of a worker, on a thread of its own."""
    request = requests[rid]
    whost._local.rid = rid
    try:
        whost.listed_files.remember(message)
        asked = dict(message.get("request") or {})
        if "besides" in message:
            whost.besides = list(message.get("besides") or [])
        result: dict[str, Any] = {}
        if op == "load":
            whost.label = str(asked.get("name") or asked.get("model") or asked.get("key") or "")
            model = _load_in_the_worker(whost, engine, Job(whost, request, asked))
            whost.model = model
            device = str(getattr(model, "device", "") or "")
            torch = engine.torch()
            if whost.context_mb is None and device.startswith("cuda") and torch is not None:
                # A model with an offload asked no room: its context, made by
                # its load, is measured now.
                whost.make_context(torch, device)
            result.update(engine.describe(model))
            result["figures"] = _figures_of(whost, model)
        elif op == "generate":
            whost.others_mb = int(message.get("othersMb") or 0)

            def on_step(step: int, steps: int) -> None:
                whost.send({"id": rid, "event": "step", "step": step, "steps": steps})
                if request.cancelled.is_set():
                    raise Cancelled()

            result = _generate_in_the_worker(whost, engine, asked, request, on_step)
            result["figures"] = _figures_of(whost, whost.model)
        elif op == "release":
            # The model dropped, the process kept: what it still holds is
            # said, and is the empty worker's hold.
            model = whost.model
            if model is not None:
                _release_in_the_worker(engine, model)
                result["memoryNow"] = engine.memory_now(model)
            if whost.model is model:
                whost.model = None
            result["figures"] = _figures_of(whost, None)
        elif op == "estimate":
            result = engine.estimate(asked, whost)  # type: ignore[arg-type]
        elif op == "pull":
            result = engine.pull(asked, Job(whost, request))
        elif op in ("search", "inspect"):
            result = engine.hub(op, asked, Job(whost, request))
        elif op == "lorasMissing":
            result = {"missing": engine.loras_missing(asked, whost)}  # type: ignore[arg-type]
        elif op == "fetchLoras":
            engine.fetch_loras(asked, Job(whost, request, asked))
        elif op == "device":
            if message.get("trim") and whost.torch is not None and whost.cuda.startswith("cuda"):
                # PyTorch's cache, which a model's generation leaves: free
                # for this process's next call, not for another process's
                # load, which the host's room counts it as. A Mac's process
                # gives its cache back itself, after each generation and
                # each release, and its reply gives no figure to read.
                whost.torch.cuda.empty_cache()
            named = ""
            if message.get("create") and whost.torch is None:
                torch, device = engine.room_device(whost)  # type: ignore[arg-type]
                if torch is not None and device.startswith("cuda"):
                    whost.make_context(torch, device)
                elif torch is not None:
                    # A device with no figures (mps, cpu): its name, which
                    # the run's estimate line says.
                    named = device
            result = whost.device_figures()
            if named and result.get("device") is None:
                result["device"] = named
        else:
            raise HostError("bad-request", f"no worker request {op!r}")
        whost.send({"id": rid, "ok": True, **result})
    except HostError as exc:
        whost.send({"id": rid, "ok": False, "error": _error_said(exc)})
    except Cancelled:
        whost.send(
            {"id": rid, "ok": False, "error": {"code": "cancelled", "message": "cancelled"}}
        )
    except Exception as exc:  # noqa: BLE001 - the worker answers, it does not die
        traceback.print_exc()
        whost.send(
            {
                "id": rid,
                "ok": False,
                "error": {"code": "failed", "message": _cut(_error_words(exc))},
            }
        )
    finally:
        requests.pop(rid, None)


def _error_said(exc: HostError) -> dict[str, Any]:
    """The error of a worker's reply, as `_Worker.call` reads it."""
    return {**exc.in_reply(), **({"untrusted": True} if exc.untrusted else {})}


_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f\u2028\u2029\ud800-\udfff]")


def _text_of(value: Any) -> str:
    """``value`` as text, whatever its class does when it is asked."""
    try:
        return str(value)
    except Exception:  # noqa: BLE001 - an engine's class, or a library's
        return f"(a {type(value).__name__} whose text cannot be read)"


def _error_words(exc: BaseException) -> str:
    """The class and the words of an error that wfpy has no words for."""
    said = _text_of(exc)
    return f"{type(exc).__name__}: {said or 'it gave no reason'}"


def _shown(text: Any, lines: bool = False) -> str:
    """An engine's text as a person's terminal is given it: one line, a
    control character shown (``\\x1b``) and never run. With ``lines`` (an
    error's message) its lines are kept, each but the first two spaces in, so
    that none reads as a line of wfpy's."""
    parts = [part.strip() for part in re.split(r"[\r\n]+", _text_of(text))]
    said = ("\n  " if lines else " ").join(part for part in parts if part)
    return _CONTROLS.sub(lambda m: m.group().encode("unicode_escape").decode(), said)


def _start_of(text: str, most: int) -> str:
    """The first ``most`` characters. A cut is marked, for wfpy masks a secret
    that lies across it by that mark (``_agent_text.HostText``)."""
    return text if len(text) <= most else f"{text[:most]} [cut]"


def _cut(message: str) -> str:
    if len(message) > MAX_ERROR_CHARS:
        half = MAX_ERROR_CHARS // 2
        message = message[:half] + " [cut] " + message[-half:]
    return message


def _worker_main(engine_name: str, host: int) -> None:
    """A model's worker: its engine, its model, its requests from the host.
    It ends with the end of its stdin (the host's end, or the host's end of
    it once it is empty and its room is needed), with its
    host (``_die_with_the_host``, and its watch of its parent), or killed by
    the host."""
    global _WORKER_HOST
    _die_with_the_host()
    protocol_fd = os.dup(1)
    os.dup2(2, 1)
    _print_by_lines()
    out = os.fdopen(protocol_fd, "w", encoding="utf-8", buffering=1)
    _end_if_gone(host, None, "the model host")
    threading.Thread(
        target=_watch_parent, args=(host, None, "the model host"), name="parent", daemon=True
    ).start()
    whost = _WorkerHost(out)
    _WORKER_HOST = whost
    engine = LIBRARY_ENGINES.get(engine_name)
    if engine is None and os.path.isabs(engine_name):
        engine = _engine_in(engine_name)
    requests: dict[Any, Request] = {}
    lines = _own_stdin()
    _kept_from_its_forks(protocol_fd, lines.fileno())
    while True:
        try:
            raw = lines.readline()
        except OSError:
            # An engine's code closed the pipe (``os.closerange``) while no
            # read of it waited: one that waits goes on, and the host ends
            # this process.
            os._exit(PIPE_CLOSED)
        if not raw or not raw.endswith(b"\n"):
            break
        try:
            message = json.loads(raw.decode("utf-8"))
        except ValueError:
            continue
        op = message.get("op")
        rid = message.get("id")
        if op == "cancel":
            target = requests.get(message.get("target"))
            if target is not None:
                target.cancelled.set()
        elif op == "answer":
            whost.answer(message)
        elif op == "setup":
            whost.name = str(message.get("host") or "")
            whost.device = str(message.get("device") or "auto")
            whost.threads = message.get("threads")
            whost.memory_mb = message.get("memoryMb")
            whost.headroom_mb = float(message.get("headroomMb") or 0)
            whost.max_concurrent = int(message.get("maxConcurrent") or 1)
            try:
                if engine is None:
                    raise HostError("bad-request", f"no engine {engine_name!r}")
                if isinstance(engine, FolderEngine):
                    engine.about = dict(message.get("about") or {})
                # Its libraries now, before its first request: the process's
                # start is said apart from its load (``startMs``).
                engine.start(whost)  # type: ignore[arg-type]
                whost.send({"id": rid, "ok": True, "pid": os.getpid()})
            except HostError as exc:
                whost.send({"id": rid, "ok": False, "error": _error_said(exc)})
            except Exception as exc:  # noqa: BLE001 - the host is told, whatever it is
                traceback.print_exc()
                failed = HostError("failed", _error_words(exc))
                whost.send({"id": rid, "ok": False, "error": _error_said(failed)})
        elif engine is not None:
            requests[rid] = Request(rid, str(op))
            threading.Thread(
                target=_worker_run,
                args=(whost, engine, requests, str(op), rid, message),
                name=f"wfpy-worker-{op}-{rid}",
                daemon=True,
            ).start()
    if engine is not None and whost.model is not None:
        # The host's end: its model released as a host released its models,
        # within the time the host waits for it (``WORKER_END_AT_EXIT_S``).
        try:
            _release_in_the_worker(engine, whost.model)
        except Exception:  # noqa: BLE001 - exiting anyway
            traceback.print_exc()
    _flush_prints()
    os._exit(0)


def _print_by_lines() -> None:
    """What this process prints, an engine's ``print`` included, goes to the
    host's log a line at a time. Python would hold it back, since the log is
    a pipe, and lose it: a process of the host's ends by ``os._exit``, or is
    killed. A character that the machine's encoding has not is written all
    the same, and fails no generation."""
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", line_buffering=True)


def _flush_prints() -> None:
    """Write out what was printed with no line end: before a reply, and
    before this process ends."""
    for stream in (sys.stdout, sys.stderr, sys.__stdout__, sys.__stderr__):
        try:
            if stream is not None:
                stream.flush()
        except Exception:  # noqa: BLE001 - closed, or an engine's own object
            pass  # a reply is never lost for it


def _own_stdin() -> IO[bytes]:
    """The pipe this process reads its requests from, on a descriptor no
    program it starts inherits; descriptor 0 is the null device from now on.
    A program an engine starts without a stdin of its own would otherwise
    read the requests: ffmpeg does, and took half of a cancel."""
    lines = os.fdopen(os.dup(0), "rb")
    null = os.open(os.devnull, os.O_RDONLY)
    os.dup2(null, 0)
    os.close(null)
    return lines


def _kept_from_its_forks(*pipes: int) -> None:
    """A process that an engine forks (``multiprocessing`` does, on Linux up
    to Python 3.13) has the null device where this process has the ``pipes``
    it speaks to the host by. The host reads the end of this process as the
    end of its pipe, which a helper that outlives it would hold open."""
    if not hasattr(os, "register_at_fork"):  # pragma: no cover - Windows
        return

    def let_go() -> None:
        null = os.open(os.devnull, os.O_RDWR)
        for pipe in pipes:
            os.dup2(null, pipe, inheritable=False)
        os.close(null)

    os.register_at_fork(after_in_child=let_go)


def _crash_the_host(status: int) -> None:
    """The fake engine's ``crash_at_step``: the host ends with ``status``,
    as a host that crashes does (its worker tells it so, and ends too)."""
    whost = _WORKER_HOST
    if whost is not None:
        whost.send({"id": whost.request_id(), "event": "crash", "status": status})
        time.sleep(0.2)
    os._exit(status)


# The host's side of the workers ---------------------------------------------


class _PastBound(HostError):
    """A worker killed because a call of the host's got no answer within its
    bound (``_Worker._past``): ``said`` says so."""

    def __init__(self, code: str, message: str, *, said: str) -> None:
        super().__init__(code, message)
        self.said = said


class _Spawner:
    """Starts every worker of the host, on one thread that lives as long as
    the host: on Linux a worker asks to be killed when the thread that
    started it ends (``_die_with_the_host``), which must then be the host's
    own end."""

    def __init__(self) -> None:
        self._jobs: queue.Queue[tuple[list[str], dict[str, Any], queue.Queue[Any]]] = (
            queue.Queue()
        )
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def popen(self, argv: list[str], **kwargs: Any) -> subprocess.Popen[bytes]:
        with self._lock:
            if self._thread is None:
                self._thread = threading.Thread(target=self._run, name="spawner", daemon=True)
                self._thread.start()
        done: queue.Queue[Any] = queue.Queue()
        self._jobs.put((argv, kwargs, done))
        made = done.get()
        if isinstance(made, BaseException):
            raise made
        proc: subprocess.Popen[bytes] = made
        return proc

    def _run(self) -> None:
        while True:
            argv, kwargs, done = self._jobs.get()
            try:
                done.put(subprocess.Popen(argv, **kwargs))
            except BaseException as exc:  # noqa: BLE001 - the caller raises it
                done.put(exc)


_SPAWNER = _Spawner()
#: Every worker of the host that runs: what the host's end ends.
_WORKERS: set[_Worker] = set()
_WORKERS_GUARD = threading.Lock()


def _how_ended(status: int) -> str:
    """How a process ended, from its exit status: a signal's is negative."""
    if status < 0:
        try:
            name = signal.Signals(-status).name
        except ValueError:
            name = "a signal"
        return f"by signal {-status} ({name})"
    return f"with status {status}"


def _end_workers(wait_s: float) -> None:
    """End every worker of the host: their stdin closed, then killed past
    ``wait_s`` in all (at once with 0)."""
    with _WORKERS_GUARD:
        workers = list(_WORKERS)
    for worker in workers:
        worker.ending = True
        if wait_s > 0:
            worker.close_stdin()
        else:
            worker.kill()
    deadline = time.monotonic() + wait_s
    for worker in workers:
        if not worker.wait(max(0.0, deadline - time.monotonic())):
            if wait_s > 0:
                sys.stderr.write(
                    f"model host: the process of '{worker.label}' (pid {worker.pid}) did not end "
                    f"within {wait_s:g} s, its model's release included, and was killed\n"
                )
                sys.stderr.flush()
            worker.kill()
            worker.wait(WORKER_END_S)


class _Worker:
    """The host's side of a worker: its process, its requests in flight,
    and what it holds of the device."""

    def __init__(
        self,
        host: Host,
        key: str,
        engine: WorkerEngine,
        label: str,
        cancel: Request | None = None,
    ) -> None:
        self.host = host
        self.key = key
        #: The name of its engine, or the folder of the engine's code.
        self.engine = engine.runs
        self.label = label
        #: The host ends it (a release, a cancel past its bound, the host's
        #: end), and why, for a generation that waited for its model.
        self.ending = False
        self.why = ""
        #: How its process ended, once it has.
        self.ended = ""
        self.context_mb: int | None = None
        self.context_from = ""
        self.reserved_mb = 0
        #: Its CUDA device, once it holds a context.
        self.cuda = ""
        #: The requests that use it as their model's (``Host.worker_for``),
        #: the releases of its model under way, and when it was last used:
        #: an empty worker none of these hold may be ended for room, the
        #: least recently used first.
        self.claims = 0
        self.releases = 0
        self.idle_since = time.monotonic()
        #: A call with a bound that left it in place got no answer, and the
        #: worker has sent nothing since: a reading of the device leaves it
        #: out at once (``Host._device_figures``).
        self.unanswered = False
        #: Its model generated on CUDA without memory_mb, and it kept
        #: PyTorch's cache since: the next generation of another model has it
        #: give the cache back (``Host._give_room_to_generate``).
        self.cache_kept = False
        self._guard = threading.Lock()
        self._write_lock = threading.Lock()
        self._calls: dict[int, queue.Queue[dict[str, Any]]] = {}
        self._seq = 0
        self._exited = threading.Event()
        began = time.monotonic()
        try:
            self.proc = _SPAWNER.popen(
                [
                    sys.executable,
                    "-I",
                    os.path.abspath(__file__),
                    WORKER_ARG,
                    self.engine,
                    str(os.getpid()),
                ],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
        except OSError as exc:
            raise HostError(
                "failed", f"host '{host.name}' could not start the process of '{label}': {exc}"
            ) from None
        self.pid = self.proc.pid
        with _WORKERS_GUARD:
            _WORKERS.add(self)
        threading.Thread(target=self._read, name=f"worker-{self.pid}", daemon=True).start()
        try:
            # A load's start is bounded by the load's cancel; an estimate's
            # by a bound of its own.
            self.call(
                "setup",
                {**host.worker_settings(), "about": engine.about},
                what="start",
                cancel=cancel,
                kill_after=0.0,
                timeout=WORKER_START_S if cancel is None else None,
                bound="WORKER_START_S",
                end_past=True,
            )
        except BaseException:
            self.ending = True
            self.kill()
            self.wait(WORKER_END_S)
            raise
        self.start_s = time.monotonic() - began

    def _read(self) -> None:
        stdout = self.proc.stdout
        assert stdout is not None
        for raw in iter(stdout.readline, b""):
            try:
                message = json.loads(raw.decode("utf-8"))
            except ValueError:
                sys.stderr.write(f"model host: worker {self.pid} wrote a line that is not JSON\n")
                continue
            with self._guard:
                answers = self._calls.get(message.get("id"))
            if answers is not None:
                answers.put(message)
            # After the put: a call past its bound that finds no answer in
            # its queue has its mark cleared here, never before.
            self.unanswered = False
        try:
            status = self.proc.wait(WORKER_END_S)
        except subprocess.TimeoutExpired:
            # Its engine closed the pipe (``os.closerange``), and no answer
            # can come of it.
            self.why = self.why or "after its code closed the pipe to the host"
            self.kill()
            status = self.proc.wait()
        if status == PIPE_CLOSED:
            self.why = self.why or "after its code closed the pipe to the host"
        self.ended = _how_ended(status)
        self._exited.set()
        with self._guard:
            waiting = list(self._calls.values())
        for answers in waiting:
            answers.put({"_ended": self.ended})
        with _WORKERS_GUARD:
            _WORKERS.discard(self)
        self.host._worker_ended(self)

    def _write(self, message: dict[str, Any]) -> None:
        stdin = self.proc.stdin
        with self._write_lock:
            try:
                assert stdin is not None
                stdin.write((json.dumps(message, default=str) + "\n").encode("utf-8"))
                stdin.flush()
            except (BrokenPipeError, OSError, ValueError):
                pass  # its end is said by its reader

    def call(
        self,
        op: str,
        fields: dict[str, Any] | None = None,
        *,
        on_event: Callable[[dict[str, Any]], None] | None = None,
        on_ask: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
        cancel: Request | None = None,
        kill_after: float | None = None,
        timeout: float | None = None,
        bound: str = "",
        end_past: bool = False,
        what: str = "",
    ) -> dict[str, Any]:
        """Send request ``op`` and wait for its reply, its events to
        ``on_event`` and its asks answered by ``on_ask``. A cancel is passed
        on; past ``kill_after`` the worker is killed (``_WorkerKilled``).
        Past ``timeout`` (the constant ``bound``) the worker is killed as one
        that died (``end_past``), or left as it is and marked ``unanswered``."""
        with self._guard:
            if self.ended:
                raise self._gone(what or op)
            self._seq += 1
            wid = self._seq
            answers: queue.Queue[dict[str, Any]] = queue.Queue()
            self._calls[wid] = answers
        try:
            self._write({"id": wid, "op": op, **self.host.listed_files.said(), **(fields or {})})
            deadline = None if timeout is None else time.monotonic() + timeout
            cancelled_at: float | None = None
            killed = False
            while True:
                if cancel is not None and cancel.cancelled.is_set():
                    now = time.monotonic()
                    if cancelled_at is None:
                        cancelled_at = now
                        self._write({"op": "cancel", "target": wid})
                    elif kill_after is not None and not killed and now - cancelled_at >= kill_after:
                        killed = True
                        self.why = self.why or "after it did not stop once cancelled"
                        self.ending = True
                        self.kill()
                try:
                    message = answers.get(timeout=_POLL_S)
                except queue.Empty:
                    if deadline is not None and time.monotonic() > deadline:
                        assert timeout is not None
                        if not answers.empty():
                            # Its answer came after the last look: read it.
                            continue
                        raise self._past(what or op, timeout, bound, end_past) from None
                    continue
                if "_ended" in message:
                    if killed:
                        raise _WorkerKilled()
                    raise self._gone(what or op)
                event = message.get("event")
                if event == "ask":
                    answer = (
                        on_ask(message)
                        if on_ask is not None
                        else {"ok": False, "code": "failed", "message": f"no ask in a {op}"}
                    )
                    number = message.get("number")
                    self._write({"op": "answer", "target": wid, "number": number, **answer})
                    continue
                if event is not None and _in_the_host(self.engine).heard(message):
                    continue
                if event is not None:
                    if on_event is not None:
                        on_event(message)
                    continue
                if message.get("ok"):
                    return message
                error = message.get("error") or {}
                if error.get("code") == "cancelled":
                    raise Cancelled()
                raise _error_of(error)
        finally:
            with self._guard:
                self._calls.pop(wid, None)

    def _past(self, what: str, timeout: float, bound: str, end: bool) -> HostError:
        """A call that got no answer within its bound: the worker killed, as
        one that died (``end``), or left as it is, marked ``unanswered``."""
        within = f"within {timeout:g} s" + (f" ({bound})" if bound else "")
        did = f"process (pid {self.pid}) did not answer its {what} {within}"
        said, whole = f"its {did}", f"the model's {did}"
        if not end:
            self.unanswered = True
            return HostError("failed", whole)
        self.why = self.why or f"after {said}"
        self.ending = True
        self.kill()
        self.wait(WORKER_END_S)
        sys.stderr.write(f"model host: model '{self.label}': {said}, and was killed\n")
        sys.stderr.flush()
        return _PastBound("failed", f"{whole}, and was killed", said=said)

    def _gone(self, what: str) -> HostError:
        return HostError(
            "failed",
            f"the model's process (pid {self.pid}) ended {self.ended or 'unseen'} "
            f"during its {what}{', ' + self.why if self.why else ''}",
        )

    def hold_mb(self) -> int:
        """What its process holds of the device beside its model's weights:
        its context and what PyTorch in it reserves, as it said last."""
        return (self.context_mb or 0) + self.reserved_mb

    def note(self, figures: dict[str, Any]) -> None:
        """What a reply said of the process: its context and its memory."""
        if figures.get("contextMb") is not None:
            self.context_mb = int(figures["contextMb"])
            self.context_from = str(figures.get("contextFrom") or "")
        if figures.get("reservedMb") is not None:
            self.reserved_mb = int(figures["reservedMb"])
        self.host._note_context(self)

    def close_stdin(self) -> None:
        with self._write_lock:
            try:
                if self.proc.stdin is not None:
                    self.proc.stdin.close()
            except OSError:
                pass

    def wait(self, timeout: float) -> bool:
        return self._exited.wait(timeout)

    def kill(self) -> None:
        self.ending = True
        if self.proc.returncode is None:
            try:
                os.kill(self.pid, signal.SIGKILL)
            except OSError:
                pass

    def end(self, why: str = "") -> None:
        """End the worker: its stdin closed, so that it exits, and killed
        past ``WORKER_END_S``. Its memory is the device's again once it has
        exited."""
        self.ending = True
        if why and not self.why:
            self.why = why
        self.close_stdin()
        if not self.wait(WORKER_END_S):
            self.kill()
            self.wait(WORKER_END_S)


class _WorkerModel:
    """A model in its worker, as the host's pool keeps it: the figures its
    worker gave of it."""

    def __init__(self, worker: _Worker, label: str, reply: dict[str, Any]) -> None:
        self.worker = worker
        self.label = label
        figures = reply.pop("figures", None) or {}
        self.described = {k: v for k, v in reply.items() if k not in ("id", "ok")}
        self.device_weights_mb = int(figures.get("deviceWeightsMb") or 0)
        self.call_mb: int | None = figures.get("callMb")
        #: What its process held of the device once its release had ended.
        self.memory_now = ""
        worker.note(figures)

    def took(self, figures: dict[str, Any]) -> None:
        if figures.get("callMb") is not None:
            self.call_mb = int(figures["callMb"])
        if figures.get("deviceWeightsMb") is not None:
            self.device_weights_mb = int(figures["deviceWeightsMb"])
        self.worker.note(figures)


def _context_of(entry: Loaded) -> int:
    """The CUDA context of a loaded model's worker, which its room counts."""
    model = entry.model
    return (model.worker.context_mb or 0) if isinstance(model, _WorkerModel) else 0


class WorkerEngine(Engine):
    """An engine whose models run each in a worker of their own: the host's
    side of the engine of that name (``LIBRARY_ENGINES``), which runs in
    the workers; or, for an engine of a folder, of the one a request names,
    made for that request (`_engine_of`)."""

    def __init__(
        self, name: str, folder: str = "", about: dict[str, Any] | None = None
    ) -> None:
        self.name = name
        #: The folder of its code, and what its request says of it; "" for
        #: the engine of this file. ``runs`` is what a worker is told.
        self.folder = folder
        self.runs = folder or name
        self.about = about or {}

    def load(self, request: dict[str, Any], job: Job) -> Any:
        host = job.host
        key = str(request.get("key") or "")
        label = str(request.get("name") or request.get("model") or key)
        # Its warm worker if it has one: one that an estimate started, or
        # that a release of the model left empty.
        worker = host.worker_for(key, self, label, job)
        try:
            reply = worker.call(
                "load",
                {"request": request, "besides": host.listing(key)},
                on_event=host.relay(job.cancel.id),
                on_ask=lambda ask: host.answer_ask(ask, job, worker, None),
                cancel=job.cancel,
                kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                what="load",
            )
        except HostError as exc:
            if exc.untrusted:
                # An engine's code raised what is no refusal: its process is
                # not used again.
                host.end_worker(worker, "", kill=True)
            raise
        finally:
            # A load that failed leaves its worker empty and warm; one the
            # host killed for a cancel left none (``_Worker.call``).
            host.unclaim(worker)
        job.pid = worker.pid
        _in_the_host(self.folder or self.name).before_the_pool(request)
        # The time its engine took to import its library (``start``) is the
        # process's, and not the load's own.
        job.start_s += float(reply.pop("engineStartMs", 0)) / 1000
        return _WorkerModel(worker, label, reply)

    def describe(self, model: Any) -> dict[str, Any]:
        described: dict[str, Any] = dict(model.described)
        worker: _Worker = model.worker
        if worker.context_mb is not None:
            # Its process's CUDA context, and whether it was measured
            # (``nvml``), set (``setting``) or assumed.
            described["contextMb"] = worker.context_mb
            described["contextFrom"] = worker.context_from
        return described

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        worker: _Worker = model.worker
        host = worker.host

        def on_event(message: dict[str, Any]) -> None:
            if message.get("event") == "step":
                try:
                    on_step(int(message.get("step") or 0), int(message.get("steps") or 0))
                except Cancelled:
                    pass  # passed on to the worker by the call's own look
                return
            host.send({**message, "id": cancel.id})

        reply = worker.call(
            "generate",
            {
                "request": request,
                "othersMb": host.others_mb(worker),
                "besides": host.listing(worker.key),
            },
            on_event=on_event,
            on_ask=lambda ask: host.answer_ask(ask, None, worker, model),
            cancel=cancel,
            kill_after=host.kill_after_cancel(),
            what="generation",
        )
        model.took(reply.pop("figures", None) or {})
        return {k: v for k, v in reply.items() if k not in ("id", "ok")}

    def release(self, model: Any) -> None:
        """Drop the model inside its worker, which stays, empty and warm: its
        libraries imported, its context kept, and what it still holds of the
        device said in the reply (``memoryNow``) and counted as its hold."""
        worker: _Worker = model.worker
        try:
            reply = worker.call(
                "release",
                what="release",
                timeout=WORKER_RELEASE_S,
                bound="WORKER_RELEASE_S",
                end_past=True,
            )
        except _PastBound as exc:
            model.memory_now = f"{exc.said}, and was killed: what it held is free"
            return
        except (HostError, Cancelled) as exc:
            # Its process ended, or its engine's ``release`` raised, and what
            # it still holds is not known: it ends, and all it held is free.
            if isinstance(exc, HostError):
                model.release_failed = _error_said(exc)
            worker.host.end_worker(worker, "", kill=True)
            return
        model.memory_now = str(reply.get("memoryNow") or "")
        worker.note(reply.get("figures") or {})

    def memory_now(self, model: Any) -> str:
        now: str = getattr(model, "memory_now", "")
        return now

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        """The model's files read in its own worker, which stays as the
        model's, warm for its first load. The first of an estimate that finds
        no context on the device makes one to read it."""
        key = str(request.get("key") or "")
        label = str(request.get("name") or request.get("model") or key)
        worker: _Worker | None = None
        try:
            worker = host.worker_for(key, self, label, None)
            reply = worker.call(
                "estimate",
                {"request": request},
                what="estimate",
                # An engine of a folder imports its library in its ``start``,
                # which is asked here; the one of this file at the setup.
                timeout=WORKER_START_S if self.folder else WORKER_ESTIMATE_S,
                bound="WORKER_START_S" if self.folder else "WORKER_ESTIMATE_S",
                end_past=True,
            )
            host.estimate_device(worker)
        except HostError as exc:
            if exc.untrusted and worker is not None:
                # As after a load: its code raised, and its next load is in a
                # process of its own.
                host.end_worker(worker, "", kill=True)
            code = {} if exc.engine_code is None else {"engineCode": exc.engine_code}
            return {"weightsMb": None, "why": exc.message, **code}
        finally:
            if worker is not None:
                host.unclaim(worker)
        return {k: v for k, v in reply.items() if k not in ("id", "ok")}

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        host = job.host
        label = str(request.get("name") or request.get("model") or "")
        key = str(request.get("key") or "")
        about = request.get("engine")
        if isinstance(about, dict) and about.get("files"):
            return self._pull_listed(request, about["files"], job)
        listed = bool(request.get("formsWhereNamed"))
        if (key or listed) and not request.get("download") and not request.get("discard"):
            # A run's check (``wfpy models needed``, ``run()``), or ``list
            # --check``'s (``formsWhereNamed``, no key). A note of the
            # library's verdict that holds, or no folder of the model in the
            # cache at all, answers it here: no worker, no library. A host
            # whose interpreter lacks the engine's packages says that first,
            # as the worker would (their specs found, nothing imported).
            answer = _in_the_host(self.folder or self.name).checked_here(request, host, label)
            if answer is not None:
                return answer
        if key and not request.get("download") and not request.get("discard"):
            # Else the library's look, in the model's own worker, which
            # stays, empty and warm, for its load.
            owned = host.worker_for(key, self, label, None)
            try:
                reply = owned.call(
                    "pull",
                    {"request": request},
                    on_event=host.relay(job.cancel.id),
                    on_ask=lambda ask: host.answer_ask(ask, job, owned, None),
                    cancel=job.cancel,
                    kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                    what="pull",
                )
            finally:
                host.unclaim(owned)
            return {k: v for k, v in reply.items() if k not in ("id", "ok")}
        # A worker of its own, which loads nothing and ends with the pull.
        worker = _Worker(host, f"pull:{request.get('model')}", self, label)
        try:
            reply = worker.call(
                "pull",
                {"request": request},
                on_event=host.relay(job.cancel.id),
                on_ask=lambda ask: host.answer_ask(ask, job, worker, None),
                cancel=job.cancel,
                kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                what="pull",
            )
        finally:
            host.end_worker(worker, "")
        return {k: v for k, v in reply.items() if k not in ("id", "ok")}

    def _pull_listed(
        self, request: dict[str, Any], files: dict[str, Any], job: Job
    ) -> dict[str, Any]:
        """The files the engine lists of a model, checked where they were
        placed by hand, and fetched where they are not here and the request
        may. None of the engine's code is run and none of its packages is
        needed, so no worker is started: the download process does it."""
        listed_files = job.host.listed_files
        listed_files.remember(request)
        partials = listed_files.partials()
        asked = _listed_request(self.name, request, files)
        try:
            listed = listed_files.of(self.name, str(request.get("model") or ""), files)
            found, fetched = listed_files.brought(
                listed,
                bool(request.get("download")),
                lambda more: _run_download({**asked, **more}, job, partials, ""),
                checks_all=True,
            )
        except listed_files.store.Refused as exc:
            raise HostError(exc.code, exc.message, parts=exc.facts) from None
        if not found["here"]:
            return {
                "cached": False, "reason": listed_missing(found), "cache": listed.cache,
                **listed_files.said(),
            }  # fmt: skip
        return {
            "cached": True, "path": listed.where(), "files": found["filesTotal"],
            "bytes": found["bytesTotal"], "downloaded": fetched, "cache": listed.cache,
            **listed_files.said(),
        }  # fmt: skip

    def hub(self, op: str, request: dict[str, Any], job: Job) -> dict[str, Any]:
        # A worker of its own, which loads nothing and ends with the question.
        host = job.host
        label = str(request.get("model") or op)
        worker = _Worker(host, f"{op}:{label}", self, label)
        try:
            reply = worker.call(
                op,
                {"request": request},
                on_event=host.relay(job.cancel.id),
                on_ask=lambda ask: host.answer_ask(ask, job, worker, None),
                cancel=job.cancel,
                kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                what=op,
            )
        finally:
            host.end_worker(worker, "")
        return {k: v for k, v in reply.items() if k not in ("id", "ok")}

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        worker = host.model_worker(str(request.get("key") or ""))
        if worker is None:
            return True
        reply = worker.call(
            "lorasMissing",
            {"request": request},
            what="look at its LoRAs",
            timeout=WORKER_LOOK_S,
            bound="WORKER_LOOK_S",
            # Its model is loaded, and may be generating for another firing:
            # past the bound the load that asked fails, and the worker stays.
            end_past=False,
        )
        return bool(reply.get("missing"))

    def fetch_loras(self, request: dict[str, Any], job: Job) -> None:
        host = job.host
        worker = host.model_worker(str(request.get("key") or ""))
        if worker is None:
            return
        worker.call(
            "fetchLoras",
            {"request": request},
            on_event=host.relay(job.cancel.id),
            on_ask=lambda ask: host.answer_ask(ask, job, worker, None),
            cancel=job.cancel,
            # Its model is loaded: killed only past half of the grace.
            kill_after=host.kill_after_cancel(),
            what="fetch of its LoRAs",
        )


def _left_out(worker: _Worker) -> dict[str, Any]:
    """A worker left out of a reading of the device, as a reply says it."""
    return {"name": worker.label, "pid": worker.pid, "boundS": _DEVICE_READ_S}


class _NeedContext(Exception):
    """A room asked on CUDA by a worker with no context, in a host that holds
    nothing on the device: the worker makes its context first."""


# ── An engine of a folder (docs/proposals/engines.md) ─────────────────────
#
# ``engine.toml`` is wfpy's to read, and a request carries what it says
# (``engine``). Here a model's process loads ``engine.py`` by its path, gives
# each of its functions a plain request and a `_EngineJob`, and does around
# them what every engine needs. The host runs none of its code.

#: The package a model's process makes of an engine's folder, so that
#: ``engine.py`` imports a file beside it with a dot.
_ENGINE_PACKAGE = "wfpy_engine"
#: wfpy's own engine, beside this file.
_FAKE_FOLDER = os.path.join(os.path.dirname(os.path.realpath(__file__)), "engines", "fake")


def engine_part(path: str) -> str:
    """The hidden file an engine of a folder writes in place of ``path``,
    with the ending of the real one. It is renamed once every output of the
    generation is there; a firing that delivers none removes it
    (``_generation_runtime``)."""
    folder, name = os.path.split(path)
    stem, ext = os.path.splitext(name)
    return os.path.join(folder, f".{stem}.part{ext}")


class _EngineModel:
    """A model an engine of a folder loaded, with what the host counts of it."""

    def __init__(
        self, value: Any, label: str, host: Any, device: str, call_mb: int | None
    ) -> None:
        self.value, self.label, self.host, self.device = value, label, host, device
        self.device_weights_mb = 0
        self.call_mb = call_mb
        #: ``weights_mb`` said 0: its weights are kept off the device, and a
        #: generation's peak is no figure of the model.
        self.offload = "none"
        self.described: dict[str, Any] = {}


#: The most characters of one note of an engine's, and the most bytes of all
#: its notes and facts of one reply: a line of the protocol holds four times
#: that, and a finished generation is not lost for what was said about it.
NOTE_CHARS = 2000
SAID_BYTES = MAX_LINE_BYTES // 4
#: The facts of an output that a line of the run reads as numbers.
_NUMBERS = frozenset((
    "width", "height", "frames", "framesMade", "fps", "fileFps", "seconds", "sampleRate",
    "channels", "samples", "ms",
))  # fmt: skip


class _NotRead(Exception):
    """A fact of an engine's that wfpy cannot read."""


def _number(value: Any) -> int | float:
    """The number ``value`` is, of whatever library's class (numpy's, a tensor
    of one element, a ``Decimal``): by Python's own ``__index__`` and
    ``__float__``. Raises `_NotRead` where it is none, or not finite."""
    whole: int | None = None
    real: float | None = None
    try:
        whole = int(operator.index(value))
    except Exception:  # noqa: BLE001 - a class of an engine's or a library's
        pass
    if hasattr(type(value), "__float__"):
        try:
            real = float(value)
        except Exception:  # noqa: BLE001
            pass
    if whole is not None and (real is None or real == whole):
        if whole.bit_length() > 64:
            raise _NotRead
        return whole
    if real is None or not math.isfinite(real):
        raise _NotRead
    return real


def _fact(value: Any, depth: int = 0) -> Any:
    """A fact of an engine's as the run's record keeps it: a number, a text,
    true, false or None, or a list or a dict of them."""
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (str, os.PathLike)):
        return str(value).encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, (list, tuple, dict)):
        if depth == 4:
            raise _NotRead
        if isinstance(value, dict):
            return {str(key): _fact(each, depth + 1) for key, each in value.items()}
        return [_fact(each, depth + 1) for each in value]
    return _number(value)


def _loras_said(value: Any) -> list[dict[str, Any]]:
    """``adaptersLoaded``, which wfpy takes the time of: a list of dicts,
    each with a ``name``, their ``loadMs`` and ``weightsMb`` numbers where
    they are given."""
    said = _fact(value)
    if not isinstance(said, list) or not all(
        isinstance(each, dict) and each.get("name") for each in said
    ):
        raise _NotRead
    for each in said:
        for key in ("loadMs", "weightsMb"):
            if each.get(key) is not None:
                each[key] = _number(each[key])
    return said


class _EngineJob:
    """What an engine's functions are handed, in place of an import."""

    Cancelled = Cancelled

    def __init__(
        self,
        engine: FolderEngine,
        host: Any,
        cancel: Request,
        asked: dict[str, Any],
        on_step: Callable[[int, int], None] | None = None,
        model: _EngineModel | None = None,
    ) -> None:
        self._engine, self._host, self._cancel = engine, host, cancel
        self._asked, self._on_step, self._model = asked, on_step, model
        #: The device, once `torch_device` chose it.
        self.device: str = model.device if model is not None else ""
        self.weights_mb: int | None = None
        self.call_mb: int | None = None
        self.steps = 0
        self.notes: list[str] = []
        self.notes_once: list[str] = []
        self.facts: dict[str, Any] = {}
        self.written: dict[str, dict[str, Any]] = {}
        #: What was said and not read, and what there is still room for.
        self._left_out: list[str] = []
        self._room_left = SAID_BYTES

    @property
    def host(self) -> dict[str, Any]:
        host = self._host
        return {
            "name": host.name,
            "device": host.device,
            "threads": host.threads,
            "memory_mb": host.memory_mb,
            "headroom_mb": host.headroom_mb,
        }

    def cancelled(self, wait: float = 0) -> bool:
        return self._cancel.cancelled.wait(wait) if wait else self._cancel.cancelled.is_set()

    def step(self, done: int, total: int = 0) -> None:
        self.steps = int(total or done)
        if self._on_step is not None:
            self._on_step(int(done), int(total))
        elif self.cancelled():
            raise Cancelled()

    def error(
        self, code: str, message: str, *, untrusted: bool = False, lora: str | None = None
    ) -> HostError:
        said = "" if message is None else _text_of(message)
        return HostError(str(code), said, untrusted=untrusted, lora=lora)

    def option(self, name: str) -> Any:
        options = self._asked.get("options") or {}
        for given in (options, options.get("extra") or {}, self._engine.about.get("defaults")):
            if given and name in given:
                return given[name]
        return None

    def torch_device(self, torch: Any) -> str:
        device = _torch_device(torch, self._host)
        if self._host.threads:
            torch.set_num_threads(int(self._host.threads))
        self._engine._torch, self._engine._device = torch, device
        self.device = device
        return device

    def holds(self, weights_mb: int | None = None, call_mb: int | None = None) -> None:
        if weights_mb is not None:
            self.weights_mb = int(weights_mb)
            if self._model is not None:
                # What was added is the model's own: the generation's peak is
                # measured past it.
                self._model.device_weights_mb = self.weights_mb
                self._host.measure_from_now()
        if call_mb is not None:
            self.call_mb = int(call_mb)

    def room(self, mb: int, what: str, advice: str = "") -> None:
        # For the request, whatever thread of the engine's asks.
        try:
            self._host.make_room(
                None, int(mb), torch=self._engine._torch, device=self.device,
                owner=self._model, what=_shown(what), advice=_shown(advice),
                rid=self._cancel.id,
            )  # fmt: skip
        except Cancelled:
            # The host's answer can come before the cancel itself.
            self._cancel.cancelled.set()
            raise

    def note(self, text: str, once: bool = False) -> None:
        said = _shown(text)
        if len(said) > NOTE_CHARS:
            said = f"{said[:NOTE_CHARS]} [cut]"
        if self._fits(said):
            (self.notes_once if once else self.notes).append(said)
        else:
            self._leave_out("a note")

    def record(self, **facts: Any) -> None:
        self.facts.update(self._read(facts))

    def _read(self, facts: dict[str, Any], of: str = "") -> dict[str, Any]:
        """The ``facts`` wfpy can read, each held to what it is read as. What
        an engine says of a finished generation never loses it: a fact that
        is not read is left out, and said (`_left_out_said`)."""
        read: dict[str, Any] = {}
        for name, value in facts.items():
            try:
                if of and name in _NUMBERS:
                    said = _number(value)
                    # A size or a count of 64.0 is 64; 2.0 seconds stay so.
                    whole = name not in ("seconds", "ms", "fps", "fileFps")
                    fact: Any = int(said) if whole and said == int(said) else said
                elif name == "adaptersLoaded":
                    fact = _loras_said(value)
                else:
                    fact = _fact(value)
            except Exception:  # noqa: BLE001 - its class may raise anything
                self._leave_out(f"{name}{of}, of type {type(value).__name__}")
                continue
            if self._fits({name: fact}):
                read[name] = fact
            else:
                self._leave_out(f"{name}{of}, which is too long")
        return read

    def _fits(self, said: Any) -> bool:
        size = len(json.dumps(said))
        if size > self._room_left:
            return False
        self._room_left -= size
        return True

    def _leave_out(self, what: str) -> None:
        if what not in self._left_out:
            self._left_out.append(what)

    def _left_out_said(self) -> list[str]:
        """The one line that says what was not read; none where all was."""
        if not self._left_out:
            return []
        more = len(self._left_out) - 5
        named = "; ".join(self._left_out[:5]) + (f"; and {more} more" if more > 0 else "")
        return [
            f"the engine '{self._engine.name}' said something wfpy cannot use, so it is not in the "
            f"record: {_start_of(_shown(named), NOTE_CHARS)}. A fact is a number or a text, or "
            "a list or a dict of them"
        ]

    def steps_asked(self) -> int | None:
        """The steps of one output, where the engine takes the option: what
        `step` counts is all of them together."""
        steps = self.option("steps")
        return steps if isinstance(steps, int) and not isinstance(steps, bool) else None

    def wrote(self, output: dict[str, Any], **facts: Any) -> None:
        port = str(output.get("port") if isinstance(output, dict) else _text_of(output))
        if port in {o["port"] for o in self._asked.get("outputs") or []}:
            self.written[port] = self._read(facts, f" of output {port!r}")
        else:
            self._leave_out(f"what it wrote for {port!r}, which is no output of this agent")

    def write_sound(self, output: dict[str, Any], samples: Any, rate: int) -> None:
        port = output["port"]
        if hasattr(samples, "numel"):
            torch = sys.modules["torch"]
            sound = _sound_samples(samples, output, f"the engine '{self._engine.name}'", torch)
        else:
            sound = _sound_of_numbers(samples, port)
        if not sound.finite or sound.loudest <= SILENT:
            what = "only silence" if sound.finite else "a sound whose samples are no numbers"
            cure = "Try another prompt or seed."
            if not sound.finite and "dtype" in (self._engine.about.get("takes") or []):
                cure += f' If it happens every time, set dtype = "float32" in {self._table()}.'
            raise HostError(
                "blank-output",
                f"the model made {what} for output {port!r}, so nothing was saved. {cure} The "
                "model stays loaded.",
            )
        made = _write_sound(
            sound, int(rate), output, self._asked["_message"], self._asked["options"],
            str(self._asked["name"]), self.steps_asked(), self._cancel.cancelled.is_set,
        )  # fmt: skip
        self.wrote(output, **{k: v for k, v in made.items() if k not in ("port", "path", "bytes")})

    def _table(self) -> str:
        return f"[models.{self._asked.get('name')}]"


def _sound_of_numbers(samples: Any, port: Any) -> _Sound:
    """A sound of an array or a list of numbers, as `_sound_samples` reads a
    tensor: ``(channels, samples)``, or ``(samples,)`` for one channel."""
    rows = samples.tolist() if hasattr(samples, "tolist") else list(samples)
    if rows and isinstance(rows[0], (int, float)):
        rows = [rows]
    count, length = len(rows), len(rows[0]) if rows else 0
    if not length or any(len(row) != length for row in rows):
        raise HostError("failed", f"the engine made no sound for output {port!r}: it is empty")
    if count * length * 2 > SOUND_MAX_BYTES:
        raise HostError(
            "bad-options",
            f"the sound for output {port!r} is longer than the "
            f"{SOUND_MAX_BYTES // (1024 * 1024)} MiB wfpy writes. Ask for fewer seconds in "
            "options['seconds'].",
        )
    finite = all(math.isfinite(sample) for row in rows for sample in row)
    loudest = max(abs(sample) for row in rows for sample in row) if finite else 0.0
    sound = _Sound(count, length, finite, float(loudest))
    if finite:
        pcm = array.array(
            "h", (round(max(-1.0, min(1.0, s)) * 32767) for frame in zip(*rows) for s in frame)
        )
        if sys.byteorder == "big":
            pcm.byteswap()
        sound.pcm = pcm.tobytes()
    return sound


class FolderEngine(Engine):
    """The engine of a folder, in a model's process: `Engine`'s calls made
    of the functions of its ``engine.py``."""

    #: The codes that are the host's to give: an engine that gives one failed.
    hosts_codes: tuple[str, ...] = ("bad-request", "cancelled", "released")

    def __init__(self, folder: str) -> None:
        self.folder = folder
        self.name = os.path.basename(folder)
        #: What wfpy says of it (``engine`` of a request).
        self.about: dict[str, Any] = {}
        self._module: Any = None
        self._torch: Any = None
        self._device = ""
        self._ready = threading.Lock()
        self._started = False
        #: The time of its own ``start``, which is not the load's.
        self.start_s = 0.0

    def torch(self) -> Any:
        return self._torch

    # Its code ---------------------------------------------------------------

    def start(self, host: Host) -> None:
        """Its packages looked for and its code loaded: the process's start."""
        self.name = str(self.about.get("name") or self.name)
        needed = re.search(r"3\.(\d+)", str(self.about.get("python") or ""))
        version = ".".join(str(part) for part in sys.version_info[:2])
        if needed is not None and sys.version_info[:2] < (3, int(needed.group(1))):
            said = InParts(
                ("reason", f"the engine '{self.name}' needs Python 3.{needed.group(1)} or newer, "
                 f"and the model host '{host.name}' runs Python {version} ({sys.executable})."),
                ("", " "),
                ("fix", f"Name another one in [hosts.{host.name}] python ="),
                case="python-too-old", python=_this_python(),
            )  # fmt: skip
            raise HostError("engine-missing", said)
        missing = [p for p in self.about.get("packages") or [] if not _found(str(p["module"]))]
        if missing:
            names = ", ".join(str(p["module"]) for p in missing)
            pips = [str(p["pip"]) for p in missing if p.get("pip")]
            command = _pip(pips) if pips else None
            how = [f"{p['module']}: {p['say']}" for p in missing if p.get("say")]
            if command:
                how.append(f"To install {'it' if len(missing) == 1 else 'them'}: {command}")
            said = InParts(
                ("reason", f"the engine '{self.name}' needs {names}, which the model host "
                 f"'{host.name}' does not have."),
                *(("fix", f"\n  {line}") for line in how),
                case="libraries", packages=[str(p.get("pip") or p["module"]) for p in missing],
                python=_this_python(), command=command,
            )  # fmt: skip
            raise HostError("engine-missing", said)
        if self.about.get("files"):
            # Its files are listed: a library that wants another says so at
            # the load, and downloads nothing unseen.
            os.environ.setdefault("HF_HUB_OFFLINE", "1")
        self._module = self._load_code()

    def _load_code(self) -> Any:
        file = os.path.join(self.folder, "engine.py")
        machinery = importlib.import_module("importlib.machinery")
        loader = _read_from_source(machinery, self.folder)
        package = machinery.ModuleSpec(_ENGINE_PACKAGE, None, is_package=True)
        package.submodule_search_locations = [self.folder]
        sys.modules[_ENGINE_PACKAGE] = importlib.util.module_from_spec(package)
        name = f"{_ENGINE_PACKAGE}.engine"
        spec = importlib.util.spec_from_file_location(name, file, loader=loader(name, file))
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        where, place = "", None
        try:
            spec.loader.exec_module(module)
        except BaseException as exc:  # noqa: BLE001 - said, whatever its code raises
            traceback.print_exc()
            where, place = _where_it_failed(exc, self.folder), _place_in(self.folder, exc)
        else:
            for called in ("load", "generate", *(self.about.get("answers") or [])):
                if not callable(getattr(module, str(called), None)):
                    where = f"{file} has no function {called}"
                    break
            for called in ("start", "weights_mb", "release"):
                value = getattr(module, called, None)
                if not where and value is not None and not callable(value):
                    where = f"{file} gives {called} a value, and it must be a function"
        if where:
            said = InParts(
                ("reason", f"the engine '{self.name}' has a mistake in its code. Nothing was "
                 "downloaded or loaded."),
                ("", "\n  "),
                ("detail", where),
                case="engine-code", python=_this_python(),
            )  # fmt: skip
            raise HostError("engine-missing", said, where=place)
        return module

    def _call(self, function: str, *given: Any) -> Any:
        """Call one of its functions. Whatever it raises is said as the
        host's: `Cancelled`; a refusal, which is any exception with a
        ``code`` of the contract's and a ``message``; PyTorch out of memory;
        and any other, `SystemExit` included, after which its process is not
        used again."""
        try:
            return getattr(self._module, function)(*given)
        except Cancelled as exc:
            if given[-1].cancelled():
                raise
            failed = self._fault("the engine raised job.Cancelled, and nothing was stopped", exc)
        except BaseException as exc:  # noqa: BLE001 - answered, never left without a reply
            failed = self._said(function, exc)
        # Once the handler has ended: the error held the call's frames, and
        # the tensors in them.
        raise failed

    def _said(self, function: str, exc: BaseException) -> HostError:
        given: dict[str, Any] = {}
        for name in ("code", "message", "lora", "untrusted"):
            try:
                given[name] = getattr(exc, name, None)
            except Exception:  # noqa: BLE001 - a property of its class
                given[name] = None
        code, message, lora = given["code"], given["message"], given["lora"]
        if isinstance(code, str) and code in ERROR_CODES and isinstance(message, str):
            untrusted = given["untrusted"] is True
            message = _shown(message, lines=True) or self._no_words()
            if code in self.hosts_codes:
                code, untrusted = "failed", True
            return HostError(
                code, message, untrusted=untrusted, lora=lora if isinstance(lora, str) else None,
                where=_place_in(self.folder, exc) if code == "failed" else None,
            )  # fmt: skip
        host = _WORKER_HOST
        if self._torch is not None and isinstance(exc, _oom_types(self._torch)):
            doing = {"load": "loading", "generate": "generating with"}.get(function, function)
            label, model = getattr(host, "label", ""), getattr(host, "model", None)
            in_host: Any = host
            said = _oom_message(
                in_host, self._device, doing, label, exc, model, advice=self._advice(label)
            )
            return HostError("out-of-memory", said, untrusted=True)
        traceback.print_exc()
        if isinstance(exc, SystemExit):
            said = f"the engine's code called sys.exit({_text_of(exc.code)}), "
            said += "which an engine may not do"
        elif isinstance(exc, HostError):
            # `job.error`, with a code of the engine's own: a mistake for
            # whoever writes the engine, so its message does not say it.
            failed = self._fault(_text_of(message), exc)
            failed.engine_code = _start_of(_shown(code), MOST_CODE_CHARS)
            return failed
        else:
            said = _error_words(exc)
        return self._fault(said, exc)

    def _no_words(self) -> str:
        return f"the engine '{self.name}' failed, and gave no reason"

    def _fault(self, said: str, exc: BaseException | None = None) -> HostError:
        """A fault of the engine's code, after which its process is not used
        again."""
        where = _place_in(self.folder, exc) if exc is not None else None
        said = _shown(said, lines=True)
        said = f"the engine '{self.name}' failed: {said}" if said else self._no_words()
        return HostError("failed", said, untrusted=True, where=where)

    def _answered(self, function: str, answer: Any, takes: str) -> HostError:
        """An answer of one of its functions that is not of the shape the
        contract has for it."""
        said = _shown(_text_of(answer))
        said = _start_of(said, 100)
        return self._fault(f"{function} returned {said}, of type {type(answer).__name__}. {takes}")

    def _advice(self, name: str) -> str:
        """What makes a model fit, of what this engine takes."""
        takes = self.about.get("takes") or []
        ways = ["give the host more memory"]
        ways += ["ask for a smaller size"] if "size" in takes else []
        ways += ["ask for fewer seconds"] if "seconds" in takes else []
        ways += [f"set an offload in [models.{name}]"] if "offload" in takes else []
        ways += [f"set a smaller dtype in [models.{name}]"] if "dtype" in takes else []
        said = ways[0] if len(ways) == 1 else f"{', '.join(ways[:-1])}, or {ways[-1]}"
        return f"{said[:1].upper()}{said[1:]}."

    def _asked(self, message: dict[str, Any]) -> dict[str, Any]:
        """What ``load``, ``weights_mb`` and ``look`` are given: the request
        in the contract's words."""
        return {
            "name": str(message.get("name") or message.get("model") or ""),
            "model": str(message.get("model") or ""),
            "kind": str(message.get("kind") or ""),
            "table": dict(message.get("table") or {}),
            "folder": None,
            "asks": list(message.get("asks") or []),
            "loras": [_lora_asked(lora) for lora in message.get("loras") or []],
            "token": message.get("tokenEnv"),
        }

    def _start_once(self, job: _EngineJob) -> None:
        with self._ready:
            if self._started:
                return
            if callable(getattr(self._module, "start", None)):
                began = time.monotonic()
                self._call("start", job)
                self.start_s = time.monotonic() - began
            self._started = True

    def _weights(self, asked: dict[str, Any], job: _EngineJob) -> int | None:
        if not callable(getattr(self._module, "weights_mb", None)):
            return None
        answer = self._call("weights_mb", asked, job)
        try:
            mb = None if answer is None else _number(answer)
        except _NotRead:
            mb = -1
        if mb is not None and mb < 0:
            raise self._answered(
                "weights_mb", answer, "It must return a number of MB, 0 or more, or None."
            )
        packages = [str(p.get("module")) for p in self.about.get("packages") or []]
        if mb and not job.device and "torch" in packages:
            # The room is read on the device: chosen here for an engine that
            # did not.
            job.torch_device(importlib.import_module("torch"))
        # 0 says the model is kept off the device: a figure under 1 MiB is not
        # cut to it.
        return None if mb is None else math.ceil(mb)

    # Its model --------------------------------------------------------------

    def _find_folder(
        self,
        asked: dict[str, Any],
        job: _EngineJob,
        may_fetch: bool = False,
        download: Callable[[dict[str, Any]], None] | None = None,
    ) -> None:
        """The folder of a model that is one, or whose files the engine lists;
        a refusal where one of them is not here. A load gives the host's
        ``download``: its listed files that are not here are fetched first,
        where it may, and those placed by hand are checked."""
        files = self.about.get("files") or {}
        if os.path.isabs(asked["model"]):
            asked["folder"] = asked["model"]
        elif files:
            asked["folder"] = job._host.listed_files.folder(
                self.name, asked["model"], files, job.cancelled, may_fetch, download
            )

    def _find(
        self,
        asked: dict[str, Any],
        job: _EngineJob,
        may_fetch: bool,
        download: Callable[[dict[str, Any]], None],
    ) -> None:
        """Whether the model is here, before anything is loaded: a folder it
        is loaded from, its listed files, or its engine's own look."""
        self._find_folder(asked, job, may_fetch, download)
        if "look" not in (self.about.get("answers") or []):
            return
        answer = self._call("look", {**asked, "what": "model", "remote": False}, job)
        found = {} if answer is None else answer
        refusals = (found.get("refusals") or []) if isinstance(found, dict) else None
        if not isinstance(refusals, (list, tuple)) or not all(
            isinstance(refusal, dict) for refusal in refusals
        ):
            raise self._answered(
                "look", answer, "It must return a dict, and its refusals must be a list of dicts."
            )
        for refusal in refusals:
            code = refusal.get("code")
            words = [refusal.get("message")] if refusal.get("message") else [
                refusal[key] for key in ("reason", "fix") if refusal.get(key)
            ]  # fmt: skip
            said = " ".join(_shown(each, lines=True) for each in words)
            raise HostError(
                code if isinstance(code, str) and code in ERROR_CODES else "bad-options",
                said or f"the engine '{self.name}' does not take this model, and does not say why",
            )
        if found.get("why"):
            raise HostError("not-cached", _shown(found["why"], lines=True))
        folder = found.get("folder") or asked["folder"]
        if folder is not None and not isinstance(folder, (str, os.PathLike)):
            raise self._answered("look", answer, "Its folder must be a path.")
        asked["folder"] = None if folder is None else os.fspath(folder)

    def load(self, request: dict[str, Any], job: Job) -> Any:
        self.about = dict(request.get("engine") or self.about)
        host = job.host
        asked = self._asked(request)
        door = _EngineJob(self, host, job.cancel, asked)

        def download(more: dict[str, Any]) -> None:
            files = self.about["files"]
            wanted = {**_listed_request(self.name, request, files), **more}
            host.download(wanted, job, *host.listed_files.partials(), "")

        self._find(asked, door, bool(request.get("download")), download)
        if not self._started and callable(getattr(self._module, "start", None)):
            job.send("starting")
        self._start_once(door)
        job.send("building")
        weights = self._weights(asked, door)
        if weights:
            host.make_room(job, weights, torch=self._torch, device=door.device)
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        value = self._call("load", asked, door)
        model = _EngineModel(value, asked["name"], host, door.device, door.call_mb)
        model.offload = "model" if weights == 0 else "none"
        figure = weights if door.weights_mb is None else door.weights_mb
        if figure is None and self._torch is not None:
            figure = (_process_memory(self._torch, door.device) or (0, 0))[1] // _MIB
        model.device_weights_mb = int(figure or 0)
        notes = door.notes + door.notes_once + door._left_out_said()
        links = _links_in(asked["folder"])
        model.described = {
            **({"linksIn": links} if links else {}),
            **({"weightsMb": model.device_weights_mb} if model.device_weights_mb else {}),
            **({"device": door.device} if door.device else {}),
            **{k: _shown(door.facts[k]) for k in ("pipeline", "dtype") if door.facts.get(k)},
            **({"notes": notes} if notes else {}),
            **({"record": door.facts} if door.facts else {}),
        }
        return model

    def describe(self, model: Any) -> dict[str, Any]:
        described: dict[str, Any] = dict(model.described)
        if self.start_s:
            described["engineStartMs"] = int(self.start_s * 1000)
            self.start_s = 0.0
        return described

    def estimate(self, request: dict[str, Any], host: Host) -> dict[str, Any]:
        self.about = dict(request.get("engine") or self.about)
        asked = self._asked(request)
        door = _EngineJob(self, host, Request(_this_request(host), "estimate"), asked)
        # Its files are here, or the run would have been refused. Where its
        # engine alone knows the folder (its ``look``), it is None.
        self._find_folder(asked, door)
        self._start_once(door)
        mb = self._weights(asked, door)
        if mb is None:
            return {"weightsMb": None, "why": f"the {self.name} engine gives no figure"}
        return {"weightsMb": mb}

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        # An engine with nothing to fetch: its model is here.
        return {"cached": True, "path": None, "files": 0, "bytes": 0, "downloaded": False}

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        return False

    # A generation -----------------------------------------------------------

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        outputs: list[dict[str, Any]] = [
            {
                "port": str(o.get("port")),
                "path": engine_part(str(o["path"])),
                "ext": str(o.get("ext") or os.path.splitext(str(o["path"]))[1]).lower(),
                "seed": int(o["seed"]),
            }
            for o in request.get("outputs") or []
        ]
        said = request.get("parameters") or {}
        asked = {
            "name": str(request.get("name") or model.label),
            "model": str(request.get("model") or ""),
            "kind": str(request.get("kind") or ""),
            "agent": str(said.get("instance") or request.get("label") or ""),
            "fire": int(said.get("fireCount") or 0),
            "attempt": int(said.get("attempt") or 0),
            "prompt": str(request.get("prompt") or ""),
            "negative_prompt": request.get("negativePrompt"),
            "options": dict(request.get("options") or {}),
            "inputs": dict(request.get("inputs") or {}),
            "loras": [_lora_asked(lora) for lora in request.get("loras") or []],
            "outputs": outputs,
        }
        self._check_extensions(outputs)
        if not self.about.get("writesSound"):
            sounds = [o for o in outputs if o["ext"] in AUDIO_EXTS]
            _check_sound_writer(model.host, sounds)
        door = _EngineJob(self, model.host, cancel, {**asked, "_message": request}, on_step, model)
        try:
            for o in outputs:
                # What a process killed in this place left.
                _remove_whatever(o["path"])
            self._call("generate", model.value, asked, door)
            # A library may have swallowed a cancel: wfpy removes what a
            # generation wrote after one, and says that it ended late.
            for o in outputs:
                if os.path.islink(o["path"]) or os.path.isdir(o["path"]):
                    what = "a link" if os.path.islink(o["path"]) else "a folder"
                    raise HostError(
                        "failed",
                        f"the engine '{self.name}' wrote {what} for output {o['port']!r}, and it "
                        'must write a file at output["path"]',
                    )
                if not os.path.isfile(o["path"]) or not os.path.getsize(o["path"]):
                    raise HostError(
                        "failed",
                        f"the engine '{self.name}' wrote no file for output {o['port']!r}",
                    )
            written = []
            for o, to in zip(outputs, request["outputs"]):
                os.replace(o["path"], str(to["path"]))
                written.append({
                    **door.written.get(o["port"], {}), "port": to.get("port"), "path": to["path"],
                    "sizeBytes": os.path.getsize(str(to["path"])),
                })  # fmt: skip
        finally:
            for o in outputs:
                _remove_whatever(o["path"])
        steps = door.steps_asked() or door.steps or None
        reply: dict[str, Any] = {"outputs": written, "steps": steps}
        once = door.notes_once + door._left_out_said()
        for key, value in (("notes", door.notes), ("notesOnce", once)):
            if value:
                reply[key] = value
        if door.facts:
            reply["record"] = {k: v for k, v in door.facts.items() if k != "adaptersLoaded"}
            if "adaptersLoaded" in door.facts:
                reply["adaptersLoaded"] = door.facts["adaptersLoaded"]
        if door.call_mb is not None:
            model.call_mb = max(model.call_mb or 0, door.call_mb)
        return reply

    def _check_extensions(self, outputs: list[dict[str, Any]]) -> None:
        """A file the engine does not write is refused before the first step,
        never written as another kind under that name."""
        writes = [str(ext) for ext in self.about.get("extensions") or []]
        for output in outputs:
            if output["ext"] not in writes:
                ext = output["ext"] or "file with no extension"
                said = " and ".join(filter(None, [", ".join(writes[:-1]), *writes[-1:]]))
                raise HostError(
                    "bad-options",
                    f"output port {output['port']!r} asks for a {ext} file, but the {self.name} "
                    f"engine writes only {said} files. Give the port "
                    f"{'that extension' if len(writes) == 1 else 'one of those extensions'}.",
                )

    def release(self, model: Any) -> None:
        value, model.value = model.value, None
        if callable(getattr(self._module, "release", None)):
            request = Request(_this_request(model.host), "release")
            job = _EngineJob(self, model.host, request, {}, None, model)
            self._call("release", value, job)


def _this_request(host: Any) -> Any:
    """The id of the request that this thread runs in a model's process."""
    return host.request_id() if isinstance(host, _WorkerHost) else None


def _remove_whatever(path: str) -> None:
    """Remove what an engine left at an output's hidden path: a file, a link,
    or a folder with all in it."""
    try:
        if os.path.isdir(path) and not os.path.islink(path):
            shutil.rmtree(path)
        elif os.path.lexists(path):
            os.remove(path)
    except OSError:
        traceback.print_exc()


def _lora_asked(lora: dict[str, Any]) -> dict[str, Any]:
    names = {"name": "name", "model": "model", "revision": "revision", "weightName": "weight_name",
             "file": "file", "weight": "weight"}  # fmt: skip
    return {to: lora[key] for key, to in names.items() if key in lora}


class _ListedFiles:
    """wfpy's store of the files an engine lists, as one process of a run has
    it: ``_listed_files.py`` beside this file, loaded by its path since a host's
    Python has no wfpy, and what is known of files whose note no folder takes
    (a cache mounted read-only, and a home that cannot be written either).

    The host has one, and each worker, made with it, before any thread that
    asks for it; the download process makes its own. No module holds any of
    it, so two loads that start together have the one store and the one set of
    notes, whichever is first. Another process is told of the notes in the
    field ``unwritten`` of a message (`said`), and takes them (`remember`)."""

    def __init__(self) -> None:
        file = os.path.join(os.path.dirname(os.path.realpath(__file__)), "_listed_files.py")
        spec = importlib.util.spec_from_file_location("wfpy_listed_files", file)
        assert spec is not None and spec.loader is not None
        self.store: Any = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.store)
        self._unwritten: dict[str, Any] = {}

    def of(self, engine: str, model: str, files: dict[str, Any], cache: str = "") -> Any:
        """The model's files in ``cache``, or in this process's own."""
        cache = cache or self.store.cache_root(os.environ)
        return self.store.Listed(engine, model, files, cache, os.environ, self._unwritten)

    def said(self) -> dict[str, Any]:
        """The notes as a field of a message; none where there is nothing."""
        notes = dict(self._unwritten)
        return {"unwritten": notes} if notes else {}

    def remember(self, message: dict[str, Any]) -> None:
        """Take what another process says of them (`said`)."""
        self._unwritten.update(message.get("unwritten") or {})

    def partials(self) -> PartialFiles:
        """Where the unfinished files of a listed fetch are, and the only ones a
        kill of it removes: those that no later fetch goes on from."""
        return PartialFiles(self.store.cache_root(os.environ), "*" + self.store.OWN_SUFFIX)

    def brought(
        self, listed: Any, may_fetch: bool, download: Callable[[dict[str, Any]], None],
        checks_all: bool = False,
    ) -> tuple[dict[str, Any], bool]:  # fmt: skip
        """A look at the files once ``download``, which asks the host's download
        process, has read those placed by hand (``check``) and, where it may,
        fetched those that are not here; and whether it fetched. Files of which
        some are missing, and stay so, are read with ``checks_all`` alone.

        A file with no note is one to read, whatever became of its note: it is
        read again, `CHECKS_AT_MOST` times in all, and never said to be missing
        or changed for want of one."""
        found, checks, fetched = listed.look(), 0, False
        while not found["here"]:
            missing = bool(found["missing"])
            to_read = found["bytesUnchecked"] and (may_fetch or checks_all or not missing)
            if to_read and checks < CHECKS_AT_MOST:
                checks += 1
                download(_check_asked(listed, found))
            elif missing and may_fetch and not fetched:
                fetched = True
                download({})
            elif missing:
                break
            else:
                raise HostError("failed", _not_confirmed(found, listed.cache))
            found = listed.look()
        return found, fetched

    def folder(
        self,
        engine: str,
        model: str,
        files: dict[str, Any],
        cancelled: Callable[[], bool],
        may_fetch: bool,
        download: Callable[[dict[str, Any]], None] | None,
    ) -> str:
        """The folder of a model whose files the engine lists, every one of them
        in it and held to its hash (`brought`). Without a fetch, a refusal says
        which are not here. An estimate gives no ``download``: it reads no file
        for its hash, and has no folder until the load has."""
        try:
            listed = self.of(engine, model, files)
            if download is not None:
                found, _ = self.brought(listed, may_fetch, download)
            else:
                found = listed.look()
                if found["bytesUnchecked"] and not found["missing"]:
                    raise HostError("not-cached", "its files are checked as it loads")
            if not found["here"]:
                raise HostError("not-cached", listed_missing(found))
            made: str = listed.make_folder(cancelled=cancelled)
            return made
        except self.store.Cancelled:
            raise Cancelled() from None
        except self.store.Refused as exc:
            raise HostError(exc.code, exc.message, parts=exc.facts) from None


def _listed_request(
    engine: str, request: dict[str, Any], files: dict[str, Any]
) -> dict[str, Any]:
    """What a load or a pull asks of the download process for the files an
    engine lists: the list, and the variable of the token with the one server
    the engine's data file says it is for. wfpy sends no variable where the
    rule on tokens does not let it go there (``_generation_runtime.token_fault``)."""
    asked = {key: request.get(key) for key in ("name", "model", "tokenEnv", "tokenOrigin")}
    return {**asked, "engine": engine, "files": files}


def _check_asked(listed: Any, found: dict[str, Any]) -> dict[str, Any]:
    """What asks the download process to read the files placed by hand for
    their hash (``found``, a look at them)."""
    return {"check": found["bytesUnchecked"], **listed.notes_said()}


def _links_folders() -> list[str]:
    """The temporary folders this host's processes may make (`LINKS_ENV`)."""
    return [folder for folder in os.environ.get(LINKS_ENV, "").split(os.pathsep) if folder]


def _links_in(folder: Any) -> str:
    """The temporary folder that the model's ``folder`` is in, or ""."""
    inside = f"{folder or ''}"
    return next((each for each in _links_folders() if inside.startswith(each + os.sep)), "")


def _remove_links() -> None:
    """Remove the temporary folder of the host's links, once no process of the
    host is left that uses it: links alone, never what they lead to."""
    for folder in _links_folders():
        shutil.rmtree(folder, ignore_errors=True)


def _not_confirmed(found: dict[str, Any], cache: str) -> InParts:
    """What is said of files that were read `CHECKS_AT_MOST` times and have no
    note that fits them all the same."""
    names = [str(name) for name in found["unchecked"]]
    return InParts(
        ("reason", f"wfpy could not confirm {len(names)} of its {found['filesTotal']} files "
         f"({', '.join(names[:3])}). It checked them {CHECKS_AT_MOST} times, and each time the "
         "result was lost, or the file was touched after."),
        ("", " "),
        ("fix", f"Try again when no other program is working in {cache}"),
    )  # fmt: skip


def listed_missing(found: dict[str, Any]) -> str:
    """What is not here of the files an engine lists, by the store's look:
    said by a load, and by wfpy before a run."""
    closed = str(found["closed"])
    if closed and os.path.isdir(closed):
        return f"you may not open the folder {closed}, so wfpy cannot see the model's files"
    wrong = [str(file["name"]) for file in found["wrong"]]
    gone = [str(name) for name in found["missing"] if name not in wrong]
    total, said = found["filesTotal"], []
    for names, one, more in (
        (gone, "is missing", "are missing"),
        (wrong, "is not the right one", "are not the right ones"),
    ):
        if names:
            shown = ", ".join(names[:3]) + (f" and {len(names) - 3} more" if names[3:] else "")
            count = f"{len(names)} of its {total} files"
            said.append(f"{count} {one if len(names) == 1 else more} ({shown})")
    size = size_said(found["bytesTotal"] - found["bytesHave"] - found["bytesUnchecked"])
    if found["unchecked"]:
        size += f", and {size_said(found['bytesUnchecked'])} of files placed by hand are not "
        size += "checked yet"
    where = "".join(
        f". The file {file['path']} is not {file['name']}: the engine lists other content for it"
        + (
            f". If you have put the right file there since, remove {file['note']} and wfpy checks "
            "the file again"
            if file["note"]
            else ""
        )
        for file in found["wrong"][:3]
    )
    lead = ""
    if closed:
        lead = f"you may not read the file {closed}, so wfpy counts it as missing: "
    elif found["absent"]:
        lead = f"the folder {found['absent']} is not there: "
    return f"{lead}{', and '.join(said)}, {size}{where}"


def size_said(count: int) -> str:
    """A size as a person reads it, wherever wfpy says one: KB below a MB, MB
    below a GB, GB with two decimals, each 1024 of the one before."""
    if count >= 1024**3:
        return f"{count / 1024**3:,.2f} GB"
    if 0 < count < 1024**2:
        return f"{max(1, round(count / 1024))} KB"
    return f"{count / 1024**2:,.0f} MB"


def _where_it_failed(exc: BaseException, folder: str) -> str:
    """The file, the line and the words of what an engine's code raised as it
    was loaded."""
    if isinstance(exc, SyntaxError) and exc.filename:
        return f"{exc.filename}, line {exc.lineno}: {exc.msg}"
    frames = traceback.extract_tb(exc.__traceback__)
    ours = [f for f in frames if os.path.realpath(f.filename).startswith(folder + os.sep)]
    at = (ours or list(frames))[-1]
    return f"{at.filename}, line {at.lineno}: {_shown(_error_words(exc), lines=True)}"


def _read_from_source(machinery: Any, folder: str) -> Any:
    """Every import of a file under an engine's ``folder`` read from its
    source, however it is imported, with no bytecode read or written there:
    Python knows bytecode is old by the time and the size of the source, and
    would run the old code after an edit made within the same second. Returns
    the loader. A library installed in the folder is imported as anywhere."""

    class FromSource(machinery.SourceFileLoader):  # type: ignore[misc]
        def get_code(self, fullname: str) -> Any:
            path = self.get_filename(fullname)
            return self.source_to_code(self.get_data(path), path)

    finder = machinery.FileFinder.path_hook(
        (machinery.ExtensionFileLoader, machinery.EXTENSION_SUFFIXES),
        (FromSource, machinery.SOURCE_SUFFIXES),
    )

    def hook(path: str) -> Any:
        if not _is_its_code(folder, os.path.realpath(path)):
            raise ImportError("not the engine's", path=path)
        return finder(path)

    sys.path_hooks.insert(0, hook)
    return FromSource


def _is_its_code(folder: str, path: str) -> bool:
    """Whether the real ``path`` is of an engine's own code: in its
    ``folder``, and not in a library installed there."""
    inside = path[len(folder) :]
    under = path.startswith(folder) and inside[:1] in ("", os.sep)
    return under and "site-packages" not in inside


def _place_in(folder: str, exc: BaseException) -> dict[str, Any] | None:
    """The line of an engine's own code where ``exc`` came from, for whoever
    writes the engine (``where`` in a reply's error): ``file``, its path in
    ``folder``, ``line``, and ``function``, none for a file Python cannot
    read. The last line of the engine's before a library's, or None where no
    line of it is in the error."""

    def inside(file: Any) -> str:
        path = os.path.realpath(str(file))
        return path[len(folder) + 1 :] if _is_its_code(folder, path) else ""

    if isinstance(exc, SyntaxError) and exc.filename and inside(exc.filename):
        return {"file": inside(exc.filename), "line": exc.lineno}
    place = None
    for frame, line in traceback.walk_tb(exc.__traceback__):
        file = inside(frame.f_code.co_filename)
        if file:
            place = {"file": file, "line": line, "function": frame.f_code.co_name}
    return place


class _FakeCues(FolderEngine):
    """Test hooks of wfpy's own ``fake`` engine, outside the contract: what
    its table asks that is about the host or about a look, and not about a
    model. Only its folder gets them (`_engine_in`)."""

    #: ``fail`` gives every code, so that a test sees what wfpy says of each.
    hosts_codes = ()

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        """``look_ms``: a slow look at the LoRAs' files (a cold cache)."""
        time.sleep(max(0, int((request.get("table") or {}).get("look_ms") or 0)) / 1000)
        return False

    def generate(
        self,
        model: Any,
        request: dict[str, Any],
        cancel: Request,
        on_step: Callable[[int, int], None],
    ) -> dict[str, Any]:
        crash_at = model.value["table"].get("crash_at_step")

        def step(done: int, total: int) -> None:
            on_step(done, total)
            if crash_at == done:
                sys.stderr.write(f"fake engine: crashing at step {done}, as told\n")
                sys.stderr.flush()
                _crash_the_host(70)

        return super().generate(model, request, cancel, step)

    def heard(self, message: dict[str, Any]) -> bool:
        if message.get("event") != "crash":
            return False
        # Its crash_at_step: the host ends, as told.
        sys.stderr.flush()
        os._exit(int(message.get("status") or 70))

    def before_the_pool(self, request: dict[str, Any]) -> None:
        """The word ``pool`` in ``gated`` waits there for a test."""
        table = request.get("table") or {}
        folder = str(table.get("gate") or "")
        if not folder or "pool" not in str(table.get("gated") or "").split(","):
            return
        with open(os.path.join(folder, "pool.reached"), "a", encoding="utf-8") as fp:
            fp.write(f"{os.getpid()}\n")
        deadline = time.monotonic() + 600
        while not os.path.exists(os.path.join(folder, "pool.open")):
            if time.monotonic() > deadline:
                return
            time.sleep(_POLL_S)


def _engine_in(folder: str) -> FolderEngine:
    return _FakeCues(folder) if folder == _FAKE_FOLDER else FolderEngine(folder)


def _in_the_host(engine: str) -> Engine:
    """What answers in the host for an engine, by its name or its folder:
    `Engine`'s calls that say "In the host". None of a folder's code is
    loaded for it."""
    return LIBRARY_ENGINES.get(engine) or _engine_in(engine)


def _engine_of(said: Any) -> Engine:
    """The host's side of the engine a request names: by its name, the one in
    this file; by what wfpy says of a folder, one of its own. What is said of
    an engine is of the request's model (its files), so two models of one
    folder share nothing here."""
    if isinstance(said, dict):
        folder = str(said.get("folder") or "")
        if not os.path.isabs(folder):
            raise HostError("bad-request", f"the engine's folder {folder!r} is not absolute")
        return WorkerEngine(str(said.get("name")), folder, said)
    found = ENGINES.get(str(said or ""))
    if found is None:
        raise HostError("bad-request", f"no engine {said!r}")
    return found


#: The engines of this file that a worker runs, by name; every other is a
#: folder's (`_engine_in`).
LIBRARY_ENGINES: dict[str, Engine] = {"diffusers": DiffusersEngine()}
#: The same in the host: each runs its models in workers.
ENGINES: dict[str, Engine] = {name: WorkerEngine(name) for name in LIBRARY_ENGINES}



# ── The host ─────────────────────────────────────────────────────────────


class Host:
    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self.listed_files = _ListedFiles()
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
        #: Of what ``_loading`` and ``_releasing`` count, what is not a
        #: model's weights: a process's CUDA context, or all that an empty
        #: process being ended holds (``_no_room`` names them apart).
        self._loading_contexts: dict[str, int] = {}
        self._releasing_beside: dict[str, int] = {}
        #: The loads that wait for room, first come first served.
        self._queue: list[_Waiter] = []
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
        #: wfpy's ``cancel_grace_s``: a generation that does not end within
        #: half of it once cancelled has its process killed (``_Worker.call``).
        self.cancel_grace_s: float | None = None
        #: The worker of each model, by key (``worker_for``), and the lock
        #: that starts one of a key at a time.
        self._workers: dict[str, _Worker] = {}
        #: The engines' patterns said to be refused (``_say_a_pattern_refused``).
        self._patterns_said: set[tuple[str, str]] = set()
        self._starting: dict[str, threading.Lock] = {}
        #: A CUDA context of a worker of the host, as last measured, and how.
        self._context_mb: int | None = None
        self._context_from = ""
        #: One estimate at a time, and what its workers read of the device.
        self._estimating = threading.Lock()
        self._estimate_lock = threading.Lock()
        self._estimate_box: dict[str, Any] | None = None

    # Workers ------------------------------------------------------------

    def worker_settings(self) -> dict[str, Any]:
        """The host's settings, as a worker's engine reads them."""
        return {
            "host": self.name,
            "device": self.device,
            "threads": self.threads,
            "memoryMb": self.memory_mb,
            "headroomMb": self.headroom_mb,
            "maxConcurrent": self.max_concurrent,
        }

    def worker_for(self, key: str, engine: WorkerEngine, label: str, job: Job | None) -> _Worker:
        """The worker of model ``key``, started if it has none: two agents
        that name one model share it, and its model."""
        with self._guard:
            starting = self._starting.setdefault(key, threading.Lock())
        with starting:
            with self._guard:
                worker = self._workers.get(key)
                if worker is not None and not worker.ending and not worker.ended:
                    # Claimed: an empty worker in use is not ended for room.
                    worker.claims += 1
                    return worker
            if job is not None:
                # Its process is started before its load: said as it begins.
                job.send("starting")
            worker = _Worker(self, key, engine, label, job.cancel if job is not None else None)
            if job is not None:
                job.start_s = worker.start_s
            with self._guard:
                self._workers[key] = worker
                worker.claims += 1
            return worker

    def unclaim(self, worker: _Worker) -> None:
        """A request of ``worker_for``'s has ended with its worker."""
        with self._guard:
            worker.claims -= 1
            worker.idle_since = time.monotonic()
            self._changed.notify_all()

    def _endable(self, worker: _Worker, key: str) -> bool:
        """Under the guard: whether ``worker`` is an empty worker that a load
        of ``key`` may end for room: no model, none loading or being
        released, no request of its own in flight."""
        return (
            worker.key != key
            and worker.key not in self._loaded
            and worker.key not in self._loading
            and worker.claims == 0
            and worker.releases == 0
            and not worker.ending
            and not worker.ended
        )

    def model_worker(self, key: str) -> _Worker | None:
        """The worker of the loaded model ``key``; None if it is not loaded."""
        with self._guard:
            loaded = self._loaded.get(key)
        model = loaded.model if loaded is not None else None
        return model.worker if isinstance(model, _WorkerModel) else None

    def end_worker(self, worker: _Worker, why: str, *, kill: bool = False) -> None:
        """End a worker the host has no more use for: by the end of its
        stdin, or at once (``kill``)."""
        with self._guard:
            if self._workers.get(worker.key) is worker:
                del self._workers[worker.key]
        if kill:
            worker.why = worker.why or why
            worker.kill()
            worker.wait(WORKER_END_S)
        else:
            worker.end(why)

    def _worker_ended(self, worker: _Worker) -> None:
        """A worker's process has ended. A model it held that is still in the
        pool (its process died, or was killed for a cancel it did not heed)
        leaves it: a generation that waited for it is told it was released,
        and the next firing loads it again."""
        with self._guard:
            if self._workers.get(worker.key) is worker:
                del self._workers[worker.key]
            loaded = self._loaded.get(worker.key)
            if (
                loaded is not None
                and isinstance(loaded.model, _WorkerModel)
                and loaded.model.worker is worker
            ):
                self._take_out(
                    loaded,
                    worker.why or f"after its process (pid {worker.pid}) ended {worker.ended}",
                )
                self._end_releasing(loaded)
            self._changed.notify_all()
        if not worker.ending:
            sys.stderr.write(
                f"model host: the process of '{worker.label}' (pid {worker.pid}) ended "
                f"{worker.ended}\n"
            )
            sys.stderr.flush()

    def _note_context(self, worker: _Worker) -> None:
        if worker.context_mb is not None:
            with self._guard:
                self._context_mb = worker.context_mb
                self._context_from = worker.context_from

    def _context_figure(self) -> tuple[int, str]:
        """What a new worker's CUDA context will take: as measured in another
        worker of the host, else as set or assumed (``_context_mb``)."""
        with self._guard:
            if self._context_mb is not None:
                return self._context_mb, self._context_from
        told = os.environ.get(CONTEXT_ENV)
        if told:
            try:
                return max(0, int(float(told))), "setting"
            except ValueError:
                pass
        return CONTEXT_MB_ASSUMED, "assumed"

    def relay(self, rid: Any) -> Callable[[dict[str, Any]], None]:
        """Send a worker's events on as request ``rid``'s."""

        def relay(message: dict[str, Any]) -> None:
            self.send({**message, "id": rid})

        return relay

    def listing(self, key: str) -> list[dict[str, Any]]:
        """The host's models other than ``key``, for a worker's messages."""
        now = time.monotonic()
        with self._guard:
            return [
                {"name": e.name, "size": e.size(), "idleS": round(now - e.last_used, 1)}
                for e in self._loaded.values()
                if e.key != key
            ]

    def others_mb(self, worker: _Worker) -> int:
        """What the host's other workers hold of the device, as last said."""
        with self._guard:
            return sum(
                w.reserved_mb + (w.context_mb or 0)
                for w in self._workers.values()
                if w is not worker
            )

    def kill_after_cancel(self, at_most: float | None = None) -> float | None:
        """How long a cancelled request may go on before its model's process
        is killed: half of wfpy's ``cancel_grace_s``, so that the host
        answers within it and is kept, and ``at_most``."""
        grace = CANCEL_GRACE_ASSUMED_S if self.cancel_grace_s is None else self.cancel_grace_s
        half = grace / 2
        return half if at_most is None else min(half, at_most)

    def answer_ask(
        self, ask: dict[str, Any], job: Job | None, worker: _Worker, model: Any
    ) -> dict[str, Any]:
        """Answer what a worker asks of the host: room, or a download."""
        kind = ask.get("ask")
        try:
            if kind == "room":
                return self._room_for(ask, job, worker, model)
            if kind == "download":
                if job is None:
                    raise HostError("failed", "a download asked outside a load or a pull")
                # Ended at once, with its partial files, if the worker that
                # asked for it dies: no one would read what it downloads.
                began = time.monotonic()
                partials = PartialFiles(
                    str(ask.get("cache") or ""), str(ask.get("partials") or "")
                )
                self._say_a_pattern_refused(worker.engine, partials)
                try:
                    _run_download(
                        dict(ask.get("request") or {}),
                        job,
                        partials,
                        str(ask.get("written") or ""),
                        worker,
                    )
                finally:
                    job.download_s += time.monotonic() - began
                return {"ok": True, **self.listed_files.said()}
            raise HostError("bad-request", f"no ask {kind!r}")
        except Cancelled:
            return {"ok": False, "code": "cancelled"}
        except HostError as exc:
            return {"ok": False, **exc.in_reply()}

    def _say_a_pattern_refused(self, engine: str, partials: PartialFiles) -> None:
        """Say once, in the host's log, that an engine's pattern of its
        partial files is not taken (``partial_files``): nothing is removed
        by it, and no other sign says so."""
        said = (engine, partials.pattern)
        if partial_files(partials)[1]:
            return
        with self._guard:
            if said in self._patterns_said:
                return
            self._patterns_said.add(said)
        sys.stderr.write(
            f"model host: engine '{engine}' names its unfinished downloads {partials.pattern!r}, "
            "which wfpy does not use: it must be '*.' and an ending that no model file has, "
            f"such as {HUB_PARTIALS!r}. A download that is stopped leaves its unfinished files "
            "on the disk\n"
        )
        sys.stderr.flush()

    def _room_for(
        self, ask: dict[str, Any], job: Job | None, worker: _Worker, model: Any
    ) -> dict[str, Any]:
        """A worker's room. On CUDA the room is made before the new worker's
        context, its figure counted, when another worker of the host holds a
        context to read the device from; in a host that holds nothing on the
        device the worker makes its context first (``context``), since
        nothing could be released for it."""
        weights = int(ask.get("weightsMb") or 0)
        device = str(ask.get("device") or "")
        lora = bool(ask.get("lora"))
        context = ask.get("contextMb")
        if lora:
            self.make_room(
                None,
                weights,
                device=device,
                owner=model,
                asker=worker,
                what=str(ask.get("what") or ""),
                advice=str(ask.get("advice") or ""),
            )
            return {"ok": True}
        if context is not None and worker.context_mb is None:
            # It made its context, as this host asked: its figure, measured
            # (on a Mac, none: 0).
            worker.context_mb = int(context)
            worker.context_from = str(ask.get("contextFrom") or "")
            worker.cuda = worker.cuda or device
            self._note_context(worker)
        coming = 0
        if device.startswith("cuda") and worker.context_mb is None:
            if not self._context_holders(worker):
                return {"ok": True, "context": True}
            coming, _how = self._context_figure()
        try:
            self.make_room(
                job,
                weights,
                device=device,
                asker=worker,
                context_mb=coming,
                what=str(ask.get("what") or ""),
                advice=str(ask.get("advice") or ""),
            )
        except _NeedContext:
            return {"ok": True, "context": True}
        return {"ok": True}

    def _context_holders(self, asker: _Worker | None) -> list[_Worker]:
        """The workers whose figures say what the host holds of the device:
        those that hold a CUDA context and are not ending (the asker's own
        once it has one)."""
        with _WORKERS_GUARD:
            # Every process of the host that runs: one whose model is being
            # released holds the device until it has ended.
            workers = [w for w in _WORKERS if w.host is self]
        if asker is not None and asker not in workers:
            workers.append(asker)
        return [w for w in workers if w.context_mb is not None and not w.ended]

    def _device_figures(
        self, asker: _Worker | None, *, trim: bool = True, among: list[_Worker] | None = None
    ) -> dict[str, Any] | None:
        """What the device has free and what the host's workers hold of it,
        read from each worker that holds a context (or of ``among``); None
        if none does. With ``trim`` each gives PyTorch's cache back first: a
        cache is free to its own process only, and the room counts what a
        worker holds as room that a load in another process can have. The
        device's free memory is the last reading, made once every worker
        asked before it had given its cache back, whatever their order: an
        earlier one still counts a later worker's cache as used. A worker
        that does not
        answer within ``_DEVICE_READ_S``, or has not answered since one such
        reading, is left out (``leftOut``), which can only make the room
        smaller: what it holds is not counted, and is not free."""
        holders = self._context_holders(asker) if among is None else among
        if not holders:
            return None
        free: int | None = None
        held = allocated = contexts = 0
        left_out: list[dict[str, Any]] = []
        for worker in holders:
            if worker.unanswered and worker is not asker:
                left_out.append(_left_out(worker))
                continue
            try:
                figures = worker.call(
                    "device",
                    {"trim": trim},
                    timeout=_DEVICE_READ_S,
                    bound="_DEVICE_READ_S",
                    what="device's figures",
                )
            except (HostError, Cancelled):
                # Gone meanwhile, its memory free again, or too busy to say.
                if worker.unanswered:
                    left_out.append(_left_out(worker))
                continue
            if trim:
                worker.cache_kept = False
            if figures.get("free") is None:
                continue
            free = int(figures["free"])
            held += int(figures.get("reserved") or 0)
            allocated += int(figures.get("allocated") or 0)
            contexts += int(figures.get("contextMb") or 0)
            worker.reserved_mb = int(figures.get("reserved") or 0) // _MIB
        if free is None:
            return None
        return {
            "free": free,
            "held": held,
            "allocated": allocated,
            "contexts": contexts,
            "leftOut": left_out,
        }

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

    def fail(
        self,
        rid: Any,
        code: str,
        message: str,
        ended: bool = False,
    ) -> None:
        error: dict[str, Any] = {"code": code, "message": _cut(message)}
        if ended:
            error["ended"] = True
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
        elif op in ("load", "generate", "release", "pull", "estimate", "search", "inspect"):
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
            elif op in ("search", "inspect"):
                result = self.hub(op, rid, message)
            else:
                result = self.release(message)
            self.reply(rid, **result)
        except HostError as exc:
            self.send({"id": rid, "ok": False, "error": exc.in_reply()})
        except Cancelled as exc:
            killed = isinstance(exc, _WorkerKilled)
            self.fail(rid, "cancelled", "the request was cancelled", ended=killed)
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
        grace = message.get("cancelGraceS")
        if grace is not None and (
            isinstance(grace, bool) or not isinstance(grace, (int, float)) or grace < 0
        ):
            self.fail(rid, "bad-request", f"cancelGraceS is a number of 0 or more, not {grace!r}")
            return
        self.cancel_grace_s = None if grace is None else float(grace)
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
        engine = _engine_of(message.get("engine"))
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
                    gone: HostError | None = None
                    try:
                        model = engine.load(message, job)
                        # Its own time: not the time it waited for room (an
                        # empty process's end for it included), nor its
                        # process's start (``startMs``), nor the reading of
                        # the other processes for its room, nor the download
                        # of its files, which the download's line says.
                        load_ms = int(
                            (
                                time.monotonic()
                                - started
                                - job.waited_s
                                - job.start_s
                                - job.read_s
                                - job.download_s
                            )
                            * 1000
                        )
                    finally:
                        # One hold of the guard: its room, held from its check
                        # to its end, becomes a loaded model's, or is given
                        # back; a load woken between the two would count it
                        # twice or not at all.
                        with self._guard:
                            self._end_loading(key)
                            if isinstance(model, _WorkerModel) and model.worker.ended:
                                # Its process ended after its reply, and its
                                # end (``_worker_ended``, which comes after
                                # ``ended`` is set) found no entry to take
                                # out: none is made for a dead process.
                                gone = model.worker._gone("load")
                                model = None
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
                    if gone is not None:
                        raise gone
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
        reply.update(engine.describe(model))
        if job.released:
            reply["madeRoom"] = job.released
        if job.ended:
            reply["endedEmpty"] = job.ended
        if job.pid is not None:
            reply["pid"] = job.pid
        if job.start_s > 0:
            reply["startMs"] = int(job.start_s * 1000)
        if job.waited_s >= 0.001:
            reply["roomWaitMs"] = int(job.waited_s * 1000)
        if job.left_out:
            # Processes that did not say what they hold of the device in
            # time: the room was read without them.
            reply["leftOut"] = list(job.left_out.values())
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
                    # Another request's load of the model, under way: this
                    # one's process says no ``building``.
                    job.send("loading", joined=True)
                said = now
            if job.cancel.cancelled.is_set():
                raise Cancelled()
        if said != "loading":
            job.send("loading")

    def _end_loading(self, key: str) -> None:
        """Under the guard: a load that had its room has ended."""
        self._loading.pop(key, None)
        self._loading_contexts.pop(key, None)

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
        if loaded.load_ms:
            known["loadMs"] = loaded.load_ms

    # The room ---------------------------------------------------------------

    def _capacity(self, figures: dict[str, Any] | None) -> tuple[int | None, str]:
        """Under the guard: the memory the host's models may take together,
        and what it is read from. With ``memory_mb``, that budget. Without
        it, on CUDA: the device's free memory and all that the host's
        workers hold (PyTorch's memory in each, the loaded models, a load
        under way, a generation, the cache, and their CUDA contexts, which
        the models' figures count: ``_held``), less the headroom: a figure
        that what the host does moves not, only another process on the
        device. None where the device gives no figures (a CPU, an MPS
        device, ``figures`` None): then nothing is checked."""
        if self.memory_mb is not None:
            budget = int(self.memory_mb)
            return budget, f"memory_mb = {budget:,}"
        if figures is None:
            return None, ""
        free = int(figures["free"])
        held = int(figures["held"])
        contexts = int(figures.get("contexts") or 0)
        unused = max(0, held - int(figures["allocated"]))
        room = int((free + held) // _MIB) + contexts - int(self.headroom_mb)
        holds = (
            f"{held // _MIB:,} MB PyTorch in the host holds (its models' included)"
            if held > unused
            else f"{unused // _MIB:,} MB the host's PyTorch holds unused"
        )
        if contexts:
            holds += f", and {contexts:,} MB of its processes' CUDA contexts"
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
            (entry.key, entry.weights_mb() + _context_of(entry), entry.call_mb() or 0)
            for entry in self._loaded.values()
            if entry.key != without
        ]
        held += [(key, w, c) for key, (w, c, _r, _n) in self._loading.items() if key != without]
        held += [(tag, w, 0) for tag, (_key, w) in self._releasing.items()]
        # A worker with no model (one a release left empty, an estimate's,
        # a load's before its room): what it holds, its context and what
        # PyTorch in it kept, as it said last.
        held += [
            (key, worker.hold_mb(), 0)
            for key, worker in self._workers.items()
            if worker.hold_mb()
            and key != without
            and key not in self._loaded
            and key not in self._loading
            and worker.releases == 0
            and not worker.ended
        ]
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
        device: str = "",
        owner: Any = None,
        asker: _Worker | None = None,
        context_mb: int = 0,
        what: str = "",
        advice: str = "",
    ) -> None:
        """Make room for a load of ``weights_mb`` (``job``'s), and the CUDA
        context of its process (``context_mb``) when it has yet to be made,
        or for a LoRA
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
        # The use the asker's room serves, should its process die meanwhile.
        use = "load" if job is not None else "generation"
        # PyTorch's caches are given back at the first reading of the room,
        # when the pool changes (``_changed``), and before a load is let go
        # on a reading made without it: not at each look of a wait, which
        # would have a generating worker give its cache back five times a
        # second.
        trim = True
        try:
            if waiter is not None:
                with self._guard:
                    self._queue.append(waiter)
            while True:
                if asker is not None and asker.ended:
                    # The process that asked is gone: nothing is released for
                    # it, and its request is answered now.
                    raise asker._gone(use)
                victim: Loaded | None = None
                ending: _Worker | None = None
                ending_tag = ""
                holders: list[dict[str, str]] = []
                figures = None
                trimmed = False
                if (
                    self.memory_mb is None
                    and device.startswith("cuda")
                    and (waiter is None or (self._queue and self._queue[0] is waiter))
                ):
                    # Read outside the guard: each worker that holds a
                    # context says what it holds. The time is not the load's
                    # own (``Job.read_s``).
                    read_began = time.monotonic()
                    figures = self._device_figures(asker, trim=trim)
                    trimmed, trim = trim, False
                    if job is not None:
                        job.read_s += time.monotonic() - read_began
                        for out in (figures or {}).get("leftOut") or []:
                            job.left_out[int(out["pid"])] = out
                    if figures is None and asker is not None and asker.context_mb is None:
                        # The models it released held the last context: the
                        # host now holds nothing of the device, and the
                        # load's process makes its own to read it.
                        raise _NeedContext()
                with self._guard:
                    if asker is not None and asker.ended:
                        raise asker._gone(use)
                    self._expire()
                    first = waiter is None or self._queue[0] is waiter
                    if first:
                        capacity, have = self._capacity(figures)
                        if capacity is None:
                            if job is not None:
                                self._start_loading(
                                    key, weights_mb, 0, residency, name, context=context_mb
                                )
                            return
                        known = self._figures.get(key) or {}
                        call = int(known.get("callMb") or 0)
                        if owner is not None:
                            held = [
                                (k, w + weights_mb if k == key else w, c)
                                for k, w, c in self._held()
                            ]
                        else:
                            held = [
                                *self._held(without=key),
                                (key, weights_mb + context_mb + self._own_context(asker), call),
                            ]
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
                        # The empty workers it may end, which go first.
                        endable = [w for w in self._workers.values() if self._endable(w, key)]
                        empties = sorted(
                            (w for w in endable if self._lowers(held, w.key)),
                            key=lambda w: w.idle_since,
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
                            | {w.key for w in endable}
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
                        # The new process's CUDA context, which a load needs.
                        asked_context = (
                            0 if owner is not None else context_mb + self._own_context(asker)
                        )
                        if need <= capacity or (alone and self._need(own) <= capacity):
                            if figures is not None and not trimmed:
                                # It fits on a reading made with the caches
                                # held: read again, given back, before the
                                # load allocates.
                                trim = True
                                continue
                            if job is not None:
                                self._start_loading(
                                    key,
                                    weights_mb,
                                    call,
                                    residency,
                                    name,
                                    context=context_mb + self._own_context(asker),
                                )
                            return
                        if rest > capacity or not (
                            empties or idle or ((busy or coming) and waiter)
                        ):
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
                                    asked_context,
                                ),
                            )
                        if empties:
                            # An empty worker is ended before any model is
                            # released: it serves no firing, and comes back
                            # at the cost of a start only.
                            ending = empties[0]
                            ending_tag = self._end_empty(ending)
                        elif idle:
                            victim = idle[0]
                            self._take_out(victim, f"to make room for '{name}'")
                        elif waiter is not None:
                            waiter.wants = {e.key for e in movable if self._busy(e)} | {
                                k for k in self._loading if k != key
                            }
                            holders = busy + coming
                    else:
                        holders = [_holder(self._queue[0].name, "turn")]
                if ending is not None:
                    # The time an empty worker takes to end is the room's, as
                    # a wait for room is: not the load's own.
                    ending_began = time.monotonic()
                    ended = self._ended_empty(ending, ending_tag, name)
                    if job is not None:
                        job.ended.append(ended)
                        job.waited_s += time.monotonic() - ending_began
                    continue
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
                    if self._changed.wait(_POLL_S):
                        # The pool changed: the next reading gives the caches
                        # back.
                        trim = True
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

    def _end_empty(self, worker: _Worker) -> str:
        """Under the guard: take an empty worker out to end it for room; its
        hold stays counted until it has ended (``_ended_empty``)."""
        if self._workers.get(worker.key) is worker:
            del self._workers[worker.key]
        worker.ending = True
        self._release_seq += 1
        tag = f"ending:{self._release_seq}"
        self._releasing[tag] = (worker.key, worker.hold_mb())
        self._releasing_beside[tag] = worker.hold_mb()
        return tag

    def _ended_empty(self, worker: _Worker, tag: str, name: str) -> dict[str, Any]:
        """End an empty worker taken out for ``name``'s room, and what to say."""
        idle = int(time.monotonic() - worker.idle_since)
        held = worker.hold_mb()
        try:
            worker.end(f"to make room for '{name}'")
        finally:
            with self._guard:
                self._releasing.pop(tag, None)
                self._releasing_beside.pop(tag, None)
                self._changed.notify_all()
        return {
            "name": worker.label,
            "heldMb": held,
            "idleS": idle,
            "pid": worker.pid,
            "device": worker.cuda or None,
        }

    def _own_context(self, asker: _Worker | None) -> int:
        """The context a load's worker already holds, which its room counts."""
        return (asker.context_mb or 0) if asker is not None else 0

    def _start_loading(
        self, key: str, weights_mb: int, call: int, residency: str, name: str, *, context: int = 0
    ) -> None:
        """Under the guard: a load has its room, its weights and its
        process's CUDA context (``context``), and holds it from here to its
        end (``_end_loading``)."""
        self._loading[key] = (weights_mb + context, call, residency, name)
        self._loading_contexts[key] = context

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
        context: int = 0,
    ) -> str:
        """Under the guard: the message of a load the host cannot make room
        for: the figures, what was released for it and what was not. Each
        figure apart, so that they add up to the refusal: the weights of the
        models loaded or loading, those of the models being released
        (``_held`` names them by their tag), the CUDA contexts of their
        processes, what processes with no model hold, and the new process's
        own context (``context``)."""
        others = [item for item in held if item[0] != key]
        weights = releasing = contexts = empty = being_released = 0
        for k, w, _c in others:
            loaded_entry = self._loaded.get(k)
            if k in self._releasing:
                beside = self._releasing_beside.get(k, 0)
                if k.startswith("ending:"):
                    empty += w
                else:
                    being_released += 1
                    releasing += w - beside
                    contexts += beside
            elif loaded_entry is not None:
                beside = _context_of(loaded_entry)
                weights += w - beside
                contexts += beside
            elif k in self._loading:
                beside = self._loading_contexts.get(k, 0)
                weights += w - beside
                contexts += beside
            else:
                empty += w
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
        being = "a model" if being_released == 1 else "models"
        spare = max(capacity - weights - releasing - contexts - empty - calls, 0)
        beside_said = []
        if contexts:
            beside_said.append(f"the {contexts:,} MB of the CUDA contexts of the models' processes")
        if empty:
            beside_said.append(f"the {empty:,} MB that processes of the host with no model hold")
        if self.memory_mb is not None:
            parts = (
                [f"the {weights:,} MB of weights loaded"]
                if weights or not (releasing or contexts or empty)
                else []
            )
            if releasing:
                parts.append(f"the {releasing:,} MB of weights of {being} being released")
            parts += beside_said
            if calls:
                parts.append(f"the {calls:,} MB of {largest}")
            listed = parts[0] if len(parts) == 1 else ", ".join(parts[:-1]) + " and " + parts[-1]
            figures = f"{spare:,} MB are left of {have}" + (
                f" once {listed} are counted"
                if weights or releasing or contexts or empty or calls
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
                + "".join(f", less {said}" for said in beside_said)
                + (f", and less the {calls:,} MB of {largest}" if calls else "")
            )
        own = f" and {context:,} MB for its process's CUDA context" if context else ""
        text = (
            # An engine that reads no device (the fake one) names none.
            f"host '{self.name}'{f' ({device})' if device else ''}: "
            f"{what or f'loading {name!r}'} needs about {weights_mb:,} MB of weights{own}, and "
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
            self._releasing[loaded.release_tag] = (
                loaded.key,
                loaded.weights_mb() + _context_of(loaded),
            )
            self._releasing_beside[loaded.release_tag] = _context_of(loaded)
            if isinstance(loaded.model, _WorkerModel):
                # Its process stays, and holds its context and the rest of
                # its memory as an empty worker once the release has ended.
                loaded.model.worker.releases += 1
        self._note_figures(loaded)

    def _end_releasing(self, loaded: Loaded) -> None:
        """Under the guard: the release of ``loaded`` has ended, its memory
        given back. Only its own count ends: a release of another instance
        of the same model goes on being counted."""
        self._releasing_beside.pop(loaded.release_tag, None)
        if self._releasing.pop(loaded.release_tag, None) is not None:
            if isinstance(loaded.model, _WorkerModel):
                worker = loaded.model.worker
                worker.releases -= 1
                worker.idle_since = time.monotonic()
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
        items: list[dict[str, Any]] = []
        lookups: list[tuple[dict[str, Any], dict[str, Any], Engine]] = []
        for model in models:
            engine = _engine_of(model.get("engine"))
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
            if item["weightsMb"] is None:
                lookups.append((model, item, engine))
            items.append(item)
        # Each model's files are read in its own worker, which stays as the
        # model's: ``ESTIMATE_AT_ONCE`` start at once.
        gate = threading.Semaphore(ESTIMATE_AT_ONCE)

        def look(model: dict[str, Any], item: dict[str, Any], engine: Engine) -> None:
            with gate:
                found = engine.estimate(model, self)
            item["weightsMb"] = found.get("weightsMb")
            if found.get("why"):
                item["why"] = str(found["why"])
            if found.get("engineCode"):
                item["engineCode"] = found["engineCode"]
            if item["offload"] != "none" and item["weightsMb"] is not None:
                # Its weights stay in the CPU's memory between uses.
                item["weightsMb"] = 0

        threads = [
            threading.Thread(target=look, args=lookup, name="estimate", daemon=True)
            for lookup in lookups
        ]
        with self._estimating:
            self._estimate_box = {}
            try:
                for thread in threads:
                    thread.start()
                for thread in threads:
                    thread.join()
                box = self._estimate_box
            finally:
                self._estimate_box = None
        if "figures" in box:
            figures, device = box["figures"], str(box["device"] or "")
        else:
            figures = self._device_figures(None)
            # A Mac's processes give no figures and still name their device.
            holders = self._context_holders(None)
            device = (holders[0].cuda or ("cuda" if figures is not None else "")) if holders else ""
        keys = {item["key"] for item in items}
        with self._guard:
            capacity, have = self._capacity(figures)
            # The models of other runs of the host, loaded or loading, keep
            # their weights: what is left of the room is this run's.
            others = sum(
                w for k, w, _c in self._held() if k not in keys and k not in self._releasing
            )
        if capacity is not None and others:
            capacity -= others
            have += f", less the {others:,} MB of weights of models the run does not name"
        # On CUDA each model's process holds a context beside its weights.
        context = self._context_figure()[0] if device.startswith("cuda") else 0
        held = [
            (item["key"], int(item["weightsMb"] or 0) + context, int(item["callMb"] or 0))
            for item in items
        ]
        need = self._need(held)
        unknown = [item["name"] for item in items if item["weightsMb"] is None]
        fits = None if capacity is None or unknown else need <= capacity
        return {
            "contextMb": context,
            "models": items,
            "capacityMb": capacity,
            "capacity": have,
            "needMb": need,
            "fits": fits,
            # None for an engine that reads no device (the fake one).
            "device": device or None,
            "maxConcurrent": self.max_concurrent,
        }

    def estimate_device(self, worker: _Worker) -> None:
        """An estimate's worker, which stays its model's: the device's figures for the
        estimate, read once, from the workers that hold a context, or from
        this one, which then makes its own (``_estimate_box``)."""
        box = self._estimate_box
        if box is None:
            return
        with self._estimate_lock:
            if "figures" in box:
                return
            figures = self._device_figures(None)
            if figures is not None:
                box["figures"] = figures
                box["device"] = self._context_holders(None)[0].cuda or "cuda"
                return
            try:
                said = worker.call(
                    "device",
                    {"create": True},
                    timeout=WORKER_CONTEXT_S,
                    bound="WORKER_CONTEXT_S",
                    what="CUDA context",
                )
            except (HostError, Cancelled):
                return
            if said.get("free") is None:
                box["figures"], box["device"] = None, str(said.get("device") or "")
                return
            worker.cuda = str(said.get("device") or "cuda")
            worker.note(
                {"contextMb": said.get("contextMb"), "contextFrom": said.get("contextFrom")}
            )
            box["figures"], box["device"] = self._device_figures(worker), worker.cuda

    def pull(self, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        engine = _engine_of(message.get("engine"))
        request = self._begin(rid, str(message.get("model") or ""), "pull")
        try:
            # It answers at once, as every request does, before the engine's
            # packages are imported.
            self.send({"id": rid, "event": "checking"})
            return engine.pull(message, Job(self, request))
        finally:
            self._end(rid)

    def hub(self, op: str, rid: Any, message: dict[str, Any]) -> dict[str, Any]:
        """``search`` and ``inspect``: a question to the hub of models, in a
        worker of its own (the hub's library and diffusers are an engine's),
        which a cancel kills."""
        asked = message.get("engine") or next(
            (name for name, engine in LIBRARY_ENGINES.items() if engine.answers_the_hub), ""
        )
        engine = _engine_of(asked)
        request = self._begin(rid, str(message.get("model") or op), op)
        try:
            return engine.hub(op, message, Job(self, request))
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
                now = loaded.engine.memory_now(loaded.model)
            finally:
                with self._guard:
                    self._end_releasing(loaded)
        # What the model's process, which stays, holds once it is released; or
        # how its engine's release failed, for which the process was ended.
        failed = getattr(loaded.model, "release_failed", None)
        return {
            "released": True,
            **({"memoryNow": now} if now else {}),
            **({"failed": failed} if failed else {}),
        }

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
        """The host's end: every worker ends, and its models with it."""
        with self._guard:
            self._loaded.clear()
        _end_workers(WORKER_END_AT_EXIT_S)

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
                self._give_room_to_generate(loaded)
                wait_ms = int((time.monotonic() - started) * 1000)
                self.send({"id": request.id, "event": "started", "waitMs": wait_ms})
                running = time.monotonic()

                def on_step(step: int, steps: int) -> None:
                    self.send({"id": request.id, "event": "step", "step": step, "steps": steps})
                    if request.cancelled.is_set():
                        raise Cancelled()

                failed: HostError | None = None
                # Its peak is its own process's: what another model loads,
                # releases or generates meanwhile is another process's.
                try:
                    result = loaded.engine.generate(loaded.model, message, request, on_step)
                except HostError as exc:
                    if not exc.untrusted:
                        raise
                    failed = HostError(
                        exc.code, exc.message, where=exc.where, engine_code=exc.engine_code,
                        parts=exc.parts,
                    )  # fmt: skip
                if failed is not None:
                    # Once the handler has ended: the engine's error held the
                    # frames of the call, and the pipeline in them.
                    self._release_untrusted(loaded)
                    failed.released = True
                    raise failed
                result["waitMs"] = wait_ms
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

    def _give_room_to_generate(self, loaded: Loaded) -> None:
        """A generation is given its room as a load is (``_device_figures``):
        before a model generates on CUDA without ``memory_mb``, each idle
        model's process that kept the cache of its last generation gives it
        back. The room counts an idle model as its weights and the largest
        generation once, and a cache an idle process kept is room no count
        sees: three models of a card that fits them, each having generated,
        leave the next generation too little. The generating model's own
        process keeps its cache, its next generation's, so a model that
        generates again and again beside idle ones pays nothing after the
        first, and a switch to another model pays once: on Vega at 1024 by
        1024, a GV100's next picture of the process that gave its cache back
        took about 0.33 s more. A model busy with a generation, or kept for a
        firing, is not asked; a process that does not answer within
        ``_DEVICE_READ_S`` is left out, and the generation goes on. Under
        ``memory_mb`` each process gives its cache back after every
        generation (``_gives_its_cache_back``), and nothing is asked here."""
        model = loaded.model
        if self.memory_mb is not None or not isinstance(model, _WorkerModel):
            return
        own = model.worker
        if not str(model.described.get("device") or own.cuda).startswith("cuda"):
            return
        own.cache_kept = True
        with self._guard:
            idle = {
                entry.model.worker
                for entry in self._loaded.values()
                if isinstance(entry.model, _WorkerModel) and not self._busy(entry)
            }
        among = [
            worker
            for worker in self._context_holders(None)
            if worker is not own and worker.cache_kept and worker in idle
        ]
        if among:
            self._device_figures(None, trim=True, among=among)

    def _release_untrusted(self, loaded: Loaded) -> None:
        """Release a model whose pipeline raised, under its lock (the reply's
        error says ``released``). wfpy does not call such a pipeline again: an
        error inside it can leave it in a state the next call fails in (SDXL's
        VAE left in float32 by an error in the decode it was upcast for), and
        its tensors on the device. The next firing loads the model again."""
        self._forget(loaded, "after an error of the generation before it")
        try:
            # Its process ends with it: what the error left in the library's
            # state, or on the device, goes with the process.
            if isinstance(loaded.model, _WorkerModel):
                self.end_worker(loaded.model.worker, "", kill=True)
            else:
                loaded.engine.release(loaded.model)
        except Exception:  # noqa: BLE001 - the error to say is the generation's
            traceback.print_exc()
        finally:
            with self._guard:
                self._end_releasing(loaded)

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
    if ext not in IMAGE_EXTS + VIDEO_EXTS + AUDIO_EXTS:
        raise HostError("bad-request", f"{ext!r} is no image, video or audio extension")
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
    if sys.argv[1:2] == [WORKER_ARG]:
        _worker_main(sys.argv[2], int(sys.argv[3]))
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
    _AT_END.append(lambda: _end_workers(0))
    _AT_END.append(_remove_links)
    _end_if_gone(parent, wfpy)
    threading.Thread(target=_watch_parent, args=(parent, wfpy), name="parent", daemon=True).start()
    host = Host(out)
    try:
        host.serve(sys.stdin.buffer)
    finally:
        _end_downloads()
        host.release_all()
        _remove_links()
        out.flush()
    # Not a return: a generation still running on a thread must not keep the
    # process, whose wfpy has gone.
    os._exit(0)


if __name__ == "__main__":
    main()
