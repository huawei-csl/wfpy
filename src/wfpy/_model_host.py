"""The model host: a process that keeps generation models loaded for wfpy.

wfpy starts this file by its path, ``<python> -I <this file>``, with the
interpreter a ``[hosts.<name>]`` table names (``_model_host_client``). It is
not imported by wfpy and imports nothing of wfpy: the interpreter that runs it
is usually another environment, one with the PyTorch build for the machine's
GPU, in which wfpy is not installed. Running the file of the wfpy that starts
it keeps both ends of the protocol at one version. It holds itself to the
standard library and to the syntax of Python 3.10, wfpy's oldest: the fake
engine runs on wfpy's own interpreter. An engine is a file apart, loaded by its
path in the process that needs it, and imports what it needs (torch, diffusers)
when it is first used: that of diffusers is in a package of its own.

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
models the host holds stay loaded. One whose host is gone starts this file
once more (``--end-download``) to be stopped by it as its host would have.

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
import builtins
import collections
import contextlib
import errno
import functools
import gc
import importlib.util
import io
import json
import math
import operator
import os
import queue
import re
import shlex
import shutil
import signal
import stat
import struct
import subprocess
import sys
import threading
import time
import traceback
import types
import weakref
from typing import IO, Any, Callable, Iterable, NamedTuple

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

#: How often a request waiting for a model or a device looks at its cancel.
_POLL_S = 0.2
#: A file's time is written by a clock that may be this late, in seconds: a file
#: that changed so little before a look is as one that changed after it.
CLOCK_S = 0.01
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
#: its downloads, and a download process has itself ended from outside.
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
#: How often a download process says how far an engine's own ``fetch`` is.
FETCH_SAMPLE_S = 0.5
#: The longest name of a file, or command, that is said.
MOST_FILE_CHARS = 1000
#: The name of the folder a host makes for what its engines work in
#: (``job.scratch``), in the temporary folder, with a random end.
SCRATCH_NAME = "wfpy-scratch-"
#: The window over which a download's speed is measured: the bytes written
#: in its last seconds, not the mean since its start.
RATE_WINDOW_S = 10.0
#: The shortest span of that window that gives a speed.
RATE_MIN_SPAN_S = 2.0
#: The least a window must have seen written to give a time left: the
#: first files of a pipeline are a few hundred bytes each, and a speed
#: measured on them would say hours.
RATE_MIN_BYTES = 1024 * 1024
#: The Hugging Face hub's own partial files, as the downloads of the
#: diffusers engine name them to the host (``_WorkerHost.download``).
HUB_PARTIALS = "*.incomplete"
#: The argument that makes this file a download process (``_download_main``).
DOWNLOAD_ARG = "--download"
#: The argument that makes this file the process that ends a download whose
#: host is gone (``_end_download_main``).
END_DOWNLOAD_ARG = "--end-download"
#: How long such a download waits for that process to end it, its start
#: included, before it ends by itself (``_end_from_outside``), which can leave
#: a file: longer than the process's own bound (``DOWNLOAD_END_S``, and
#: ``END_LATE_S`` past it), and than its start on a computer with far too much
#: to do, which took more than 10 s where the threads of ten downloads shared
#: one processor.
END_FROM_OUTSIDE_S = 30.0
#: How long a host that ends (the end of its stdin, or its parent gone) waits,
#: in all, for its downloads to end and their partial files to be removed
#: (``_end_downloads``): well within the ten seconds wfpy gives a closing host
#: before it kills its process group.
DOWNLOAD_END_S = 3.0
#: How long an ended download's folders are read for the unfinished files that
#: it left (``_left_by_a_download``), and how many are said by their path.
LEFT_LOOK_S = 1.0
LEFT_SAID = 3
#: How long the end of an engine's programs (``_end_programs``) waits for those
#: it stopped (SIGSTOP) to be stopped, before it reads the files they have open.
PROGRAMS_STOPPED_WAIT_S = 0.5
#: How long past ``DOWNLOAD_END_S`` the process that ends a download from
#: outside may run, before it kills the download as it is and ends.
END_LATE_S = 2.0
#: All that process is given of the download's environment: what a Python
#: needs to start (where its libraries are, how the system writes a file's
#: name). The rest holds the person's secrets, the token of the download's
#: server among them, and it asks no server.
END_DOWNLOAD_ENV = (
    "LANG", "LC_ALL", "LC_CTYPE", "LD_LIBRARY_PATH", "DYLD_LIBRARY_PATH",
    "DYLD_FRAMEWORK_PATH", "DYLD_FALLBACK_LIBRARY_PATH",
    "DYLD_FALLBACK_FRAMEWORK_PATH", "SYSTEMROOT",
)  # fmt: skip
#: On macOS, the time between two reads of a stopped process's open files
#: (``_settled_open_files``): its state says stopped before the threads that
#: were off a CPU in the kernel have finished their system calls, and an
#: ``open()`` among them gives the process a file after the first read. A
#: thread that was preempted runs again within a scheduling quantum, 10 ms
#: on macOS; the reads go on until two in a row agree, within the stop's
#: own bound. A system call asleep longer than this (a slow disk) is waited
#: for by the removal of what those reads found, after which the files are
#: read again (``_stop_download``).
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
#: Whether the LoRAs of a load of a loaded model are here (``lorasMissing``):
#: the engine's look for each that has no file yet, and a call to the file
#: system for the others. Past it the load that asked fails and the worker is
#: left as it is: its model may be generating for another firing.
WORKER_LOOK_S = 10.0
#: What no request's cancel bounds of an estimate: the start of its worker,
#: and its reading of a model's files (``estimate``), in which an engine
#: imports its library: some seconds from a warm disk, and many more from a
#: cold one.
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
    them (`in_reply`), and the message repeats none. ``looked``: it is the
    answer of an engine's own ``look`` at a load, that the model is not here or
    what it refuses, which a note of wfpy's says no more. ``parts`` are the fields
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
        looked: bool = False,
    ) -> None:
        super().__init__(str(message))
        self.code = code
        self.message = str(message)
        self.untrusted = untrusted
        self.lora = lora
        self.where = where
        self.engine_code = engine_code
        self.looked = looked
        self.parts = message.fields() if isinstance(message, InParts) else parts
        self.released = False

    def in_reply(self) -> dict[str, Any]:
        """The error of a reply, but for ``untrusted``, which is between a
        worker and its host."""
        parts = {k: _cut(v) if isinstance(v, str) else v for k, v in (self.parts or {}).items()}
        more = {
            "lora": self.lora, "where": self.where, "engineCode": self.engine_code,
            "parts": parts or None, "looked": self.looked or None,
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
        looked=bool(error.get("looked")),
    )


def _this_python() -> dict[str, str]:
    """The interpreter of this process, as a failure's ``python`` says it."""
    version = ".".join(str(part) for part in sys.version_info[:3])
    return {"path": sys.executable, "version": version}


def _pip(packages: list[str]) -> str:
    """The line that installs ``packages`` for this interpreter."""
    return shlex.join([sys.executable, "-m", "pip", "install", *packages])


class _SaidByAnEngine(HostError):
    """What ``job.error`` gives an engine. Its parts are what `_in_its_parts`
    made of what the engine said: one that it makes of this class by itself,
    or changes, has no others, since an editor offers a ``command`` as
    wfpy's."""

    def __init__(
        self, code: str, message: str | InParts, *, made: Any = None, parts: Any = None, **more: Any
    ) -> None:
        self._made = made
        super().__init__(code, message, **more)

    @property
    def parts(self) -> dict[str, Any] | None:
        return dict(self._made) if self._made is not None else None

    @parts.setter
    def parts(self, parts: Any) -> None:
        pass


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
        #: Why its process is not used again, once what runs in it has ended.
        self.untrusted = ""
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
        #: Told how far that download is, for the loads that wait for this one
        #: (``Host._note_download``).
        self.heard: Callable[[str, dict[str, Any]], None] | None = None

    def send(self, event: str, **fields: Any) -> None:
        self.host.send({"id": self.cancel.id, "event": event, **fields})
        if self.heard is not None:
            self.heard(event, fields)


class Engine:
    """What loads a model and generates with it."""

    name = ""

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

    def load(self, request: dict[str, Any], job: Job) -> Any:
        raise NotImplementedError

    def pull(self, request: dict[str, Any], job: Job) -> dict[str, Any]:
        """Whether the model is in the engine's cache, after a download when
        ``request["download"]``: ``cached``, ``path``, ``files``, ``bytes``."""
        raise NotImplementedError

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        """Whether a LoRA of a load's ``loras`` has no file that the
        generation will read: a load of a model that is loaded then looks for
        it (`fetch_loras`)."""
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
        """A question about models that no table names (``search``,
        ``inspect``): no weight fetched, nothing written to its cache. The
        answer is the engine's own dict, with any key, so a line of the
        protocol has it under one key, ``answer``, beside its own words."""
        raise HostError("bad-request", f"the engine '{self.name}' has no {op}")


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


def _model_label(request: dict[str, Any]) -> str:
    revision = str(request.get("revision") or "")
    return str(request.get("model") or "") + (f" at {revision[:7]}" if revision else "")


def _lora_name(lora: dict[str, Any]) -> str:
    return str(lora.get("name") or lora.get("model") or "")


def _lora_label(lora: dict[str, Any]) -> str:
    """A LoRA as a message names it: its repository or folder, its revision,
    and its file when the table names one."""
    label = _model_label(lora)
    weight = lora.get("weightName")
    return f"{label}, {weight}" if weight else label


def _first_line(exc: BaseException) -> str:
    lines = str(exc).strip().splitlines()
    return lines[0] if lines else type(exc).__name__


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


def _held_partials(folder: Any, remove: Any, keep: Any) -> dict[str, str]:
    """Where an engine's unfinished files are, as its ``look`` or its
    ``fetch`` says it: the ``folder``, and the patterns of those to ``remove``
    when a download is ended and of those to ``keep``, or the name of one file
    to keep where the others there are another download's. A ``ValueError``
    says what is wrong with it, for whoever wrote the engine: a wrong pattern
    could take a file that another process reads."""
    if not isinstance(folder, (str, os.PathLike)) or not os.path.isabs(folder):
        raise ValueError("The folder of its partials must be a whole path.")
    where = {"folder": os.fspath(folder)}
    for name, pattern in (("remove", remove), ("keep", keep)):
        if pattern is None or pattern == "":
            continue
        ending = ""
        if isinstance(pattern, str):
            one = name == "keep" and pattern == os.path.basename(pattern) and "*" not in pattern
            its = "*" + os.path.splitext(pattern)[1] if one else pattern
            ending = partial_files((where["folder"], its))[1]
        if not ending:
            raise ValueError(
                f"The {name} of its partials is {_start_of(_shown(repr(pattern)), 80)}, and it "
                "must be '*.' and an ending that no model file has, as '*.part'"
                + (", or the name of one such file." if name == "keep" else ".")
            )
        where[name] = pattern
    if len(where) == 1:
        raise ValueError("Its partials must say which files to remove, to keep, or both.")
    if where.get("remove") == where.get("keep"):
        raise ValueError("The remove and the keep of its partials must be two endings.")
    return where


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
    for path, *file in partials:
        try:
            if _is_still(path, *file):
                os.unlink(path)
        except OSError:
            pass


def _is_still(path: str, device: int, inode: int) -> bool:
    """Whether ``path`` names the file that was read there."""
    try:
        now = os.lstat(path)
    except OSError:
        return False
    return (now.st_dev, now.st_ino) == (device, inode)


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
#: pbi_ppid, a uint32_t too.
_PBI_PPID_AT = 16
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
    """macOS's libproc, its four calls typed; None elsewhere, or where it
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
            lib.proc_listallpids.argtypes = [c_void_p, c_int]
            lib.proc_listallpids.restype = c_int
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


def _darwin_group_members(group: int | None) -> list[int]:
    """The processes of process group ``group``, as libproc lists them, or
    with None every process."""
    import ctypes

    lib = _libproc()
    if lib is None:
        return []
    size = _LIBPROC_MOST * ctypes.sizeof(ctypes.c_int)
    pids = (ctypes.c_int * _LIBPROC_MOST)()
    if group is None:
        count = lib.proc_listallpids(pids, size)
    else:
        count = lib.proc_listpgrppids(group, pids, size)
    return [pid for pid in pids[: max(0, min(count, _LIBPROC_MOST))] if pid > 0]


# ── The programs of a process ────────────────────────────────────────────


def _pids() -> list[int]:
    """Every process of this computer."""
    if _DARWIN:
        return _darwin_group_members(None)
    try:
        return [int(name) for name in os.listdir("/proc") if name.isdigit()]
    except OSError:
        return []


def _parent_and_group(pid: int) -> tuple[int, int]:
    """The parent of process ``pid`` and its process group; 0 and 0 for one
    that is gone."""
    try:
        if _DARWIN:
            raw = _darwin_bsdinfo(pid)
            if raw is None:
                return 0, 0
            return int(_PBI_STATUS.unpack_from(raw, _PBI_PPID_AT)[0]), os.getpgid(pid)
        with open(f"/proc/{pid}/stat", "rb") as told:
            fields = told.read().rpartition(b")")[2].split()
        return int(fields[1]), int(fields[2])
    except (OSError, IndexError):
        return 0, 0


def _started_by(pid: int) -> list[int]:
    """What process ``pid`` started and has not outlived, and what that did,
    but this process."""
    parents = {each: _parent_and_group(each)[0] for each in _pids()}
    found: list[int] = []
    looked = {pid}
    while looked:
        looked = {each for each, parent in parents.items() if parent in looked}
        found += looked
    return [each for each in found if each != os.getpid()]


def _left_in_the_group() -> list[int]:
    """What is left of the process group that this process, a host, leads:
    nothing of one started by hand, in the group of another program."""
    own = os.getpid()
    if os.name != "posix" or os.getpgrp() != own:
        return []
    return [pid for pid in _pids() if pid != own and _parent_and_group(pid)[1] == own]


def _end_the_group() -> None:
    """The last of a host: no process of wfpy's is left to end what goes on."""
    by = time.monotonic() + PROGRAMS_STOPPED_WAIT_S
    _end_programs(_left_in_the_group, list(_PLACES), by)


def _end_programs(
    running: Callable[[], list[int]], places: Iterable[tuple[str, str] | str], by: float
) -> None:
    """End the programs that an engine started and that go on (``running``),
    and with them the unfinished files of a download, in ``places``, that they
    hold open. Each is stopped before any is killed, and they are looked for
    again until none is new, since one may start another before it is stopped.
    ``by``: when the waits for them to be stopped end."""
    known: list[int] = []
    try:
        while new := [pid for pid in running() if pid not in known]:
            known += new
            for pid in new:
                _signalled(pid, signal.SIGSTOP)
            for pid in new:
                _wait_stopped(pid, max(0.0, by - time.monotonic()))
                for place in places:
                    _remove(_partials(pid, place))
            if time.monotonic() >= by:
                break
    finally:
        for pid in known:
            _signalled(pid, signal.SIGKILL)


def _signalled(pid: int, what: int) -> None:
    try:
        os.kill(pid, what)
    except OSError:
        pass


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


def _oom_message(
    host: Host,
    device: str,
    doing: str,
    name: str,
    exc: BaseException,
    model: Any = None,
    *,
    advice: str = "",
) -> str:
    """The message of an out-of-memory error; what is loaded besides
    ``model``, which the host releases. A download's process knows none of what
    is loaded, and a search is of no model, so neither is said. The computer's
    own memory is told from the device's, of which the rest is."""
    on = f" ({device})" if device else ""  # of an engine that chose none by wfpy
    what = f"{doing} '{name}'" if name else doing
    if _of_the_computer(exc):
        head = f"the computer of host '{host.name}' ran out of memory {what}: {_first_line(exc)}. "
        return head + (advice or "Close other programs on it.")
    head = f"host '{host.name}'{on} ran out of memory {what}: {_first_line(exc)}. "
    entries = host.loaded_entries()
    if entries is not None:
        loaded = [entry for entry in entries if entry.model is not model]
        head += f"Loaded{' besides it' if model is not None else ''}: {_loaded_listing(loaded)}. "
    if advice:
        return head + advice
    return head + (
        f"Give the host more memory, ask for a smaller size, or set an offload in [models.{name}]."
    )


def _of_the_computer(exc: BaseException) -> bool:
    """Whether the computer's own memory ran out, and not its card's."""
    return isinstance(exc, MemoryError) or getattr(exc, "errno", None) == errno.ENOMEM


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


def _found(module: str) -> bool:
    """Whether ``module`` can be imported, a dotted name whose parent is
    missing included."""
    try:
        return importlib.util.find_spec(module) is not None
    except (ImportError, ValueError):
        return False


#: The most bytes one sound's samples may take (16-bit): 600 s of 8
#: channels at 48 kHz is 460,800,000.
SOUND_MAX_BYTES = 512 * 1024 * 1024
#: The most seconds ffmpeg may take to write one sound in a compressed
#: format.
SOUND_ENCODE_S = 300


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


# The hub's cache, as its library lays it out: for the driver, and for wfpy
# before it starts a host. The standard library only.

#: The note of a download of wfpy's, in the model's folder of the Hugging
#: Face cache (beside ``blobs``, ``refs`` and ``snapshots``, which are all
#: the hub's own tools read there): that a pull began, what it wanted, when.
#: What the cache holds is read from the cache, never from the note; the
#: note is removed beside a model that is whole (``_drop_pull_note``).
PULL_NOTE = "wfpy-pull.json"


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


def _repo_folder(cache: str, model: str) -> str:
    return os.path.join(cache, "models--" + model.replace("/", "--"))


def never_fetched(cache: str, model: str) -> str:
    """Why a model or a LoRA of the hub is not in ``cache``, where nothing of
    it is: no folder, or a model's index alone. Empty where something is, and
    the library's look says what. wfpy asks it, with no host started, of what
    it may not download (`_generation_runtime._never_fetched`)."""
    folder = _repo_folder(cache, model)
    if not os.path.isdir(folder):
        return f"the cache has no folder of it ({folder})"
    return _index_only(folder) or ""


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


def _run_download(
    request: dict[str, Any],
    job: Job,
    partials: PartialFiles,
    asker: _Worker | None = None,
    keep: str = "",
) -> dict[str, Any] | None:
    """Download a model or a LoRA into the folder of ``partials``, in a
    process of the host's own that a cancel, or the death of the worker that
    asked (``asker``), ends at once, with its partial files.

    A model whose files its engine lists (``files`` in the request,
    `_listed_request`) is fetched by wfpy's own store into its own folder,
    in the same process, with the same events and the same ends, and the store
    itself says its bytes so far. ``HF_HUB_OFFLINE`` forbids it too: who sets
    it means no network. With ``check`` (bytes) nothing is fetched: the
    files placed there by hand are read for their hash, as long a read as a
    download is, and the events say ``checkOnly``, with where what is found is
    kept, if not beside them (``Listed.notes_said``): ``notesIn`` a folder, or
    ``notKept``, by this process alone (`_ListedFiles`), until the host ends.

    Every other is fetched by its engine's ``fetch`` (``fetch`` in the request,
    what the function is given), the driver's from the hub, in the same process. How
    far it is, and what may be on the disk that ``partials`` does not name, it
    says itself (`_Fetching`); ``keep`` is the pattern of what a stop leaves
    for the next download. With ``dryRun`` its ``look`` is asked there in
    place of it, which may ask its hub: what it found is returned."""
    host = job.host
    listed = bool(request.get("files"))
    #: What its engine's own ``fetch`` is given.
    its_own = request.get("fetch")
    label = str(request.get("label") or request.get("name") or _model_label(request))
    check = request.get("check")
    # Of its own hub, an engine says it itself.
    no_network = no_network_said(os.environ) if listed and not check else ""
    if no_network:
        raise HostError("download-failed", f"{label}: {no_network}")
    token_env = request.get("tokenEnv")
    if token_env and not os.environ.get(str(token_env)):
        why = InParts(
            ("reason", f"token_env names {token_env}, which is not set in the environment of "
             f"host '{host.name}'"),
            ("", ": "),
            ("fix", f"set it, or remove token_env if {label} needs no token"),
        )  # fmt: skip
        raise HostError("download-failed", why)
    # A LoRA's events name it: the run says which download it is.
    of = (
        {"lora": _lora_name(request), "weightName": request.get("weightName")}
        if request.get("kind") == "lora"
        else {}
    )
    if its_own and not request.get("hub"):
        # An engine makes this download itself, and says how far it is.
        of = {**of, "engine": request["engine"]["name"]}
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
        cache=partials.folder or None,
        partials=partials.pattern or None,
        bytes=0,
        seconds=0,
        **({"keep": keep} if keep else {}),
        **of,
        **({"bytesToCheck": check} if check else {}),
    )
    if job.cancel.cancelled.is_set():
        raise Cancelled()
    if asker is not None and asker.ended:
        raise asker._gone("download")
    started = time.monotonic()
    began = time.time()

    def tell(left: dict[str, Any]) -> None:
        """What a download that was stopped left: no message of its own does."""
        job.send("left", **left, **of)

    proc = subprocess.Popen(
        [sys.executable, "-I", os.path.abspath(__file__), DOWNLOAD_ARG, str(os.getpid())],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
    )
    download = _Download(proc, partials, scratch=str(request.get("scratch") or ""))
    if its_own:
        download.began, download.tell = began, tell

    def told_where(where: dict[str, Any]) -> None:
        """The ``fetch`` says where its unfinished files will be, and opens
        none until it is answered: the host's end, and wfpy's, remove them."""
        folder, remove = str(where.get("folder") or ""), str(where.get("remove") or "")
        download.add(PartialFiles(folder, remove))
        kept = where.get("keep")
        job.send("partials", cache=folder, partials=remove or None,
                 **({"keep": kept} if kept else {}), **of)  # fmt: skip
        try:
            assert proc.stdin is not None
            proc.stdin.write(b"{}\n")
            proc.stdin.flush()
        except (OSError, ValueError):
            pass  # it ended meanwhile

    assert proc.stdout is not None
    said = _DownloadSaid(proc.stdout, told_where) if its_own else _DownloadSaid(proc.stdout)
    download.said = said
    rate = _Rate()

    def added() -> int:
        """What the download has added on disk."""
        return int((said.state or {}).get("written") or 0)

    told: dict[str, Any] | None = None

    def planned() -> dict[str, Any] | None:
        """How far it is; of a hub's download only once the hub has said what
        it will fetch."""
        state = said.state
        if state is not None and request.get("hub") and state.get("filesTotal") is None:
            return None
        return state

    def report() -> None:
        nonlocal told
        now = time.monotonic()
        told, state = said.state, planned()
        if state is None and listed:
            return  # its process starts: it asks no one what it will fetch
        if state is not None:
            rate.add(now, int(state.get("written") or 0))
        # With no plan, a hub's hash checks: progress all the same.
        checks = state is None and told and (told.get("checked") or told.get("checking"))
        job.send(
            "downloading",
            bytes=added(),
            seconds=round(now - started, 1),
            **_progress_fields(state, rate.per_second(), rate.seen()),
            **(
                {"bytesChecked": told["checked"], "checking": told["checking"]}
                if told and checks
                else {}
            ),
            **of,
        )

    stopped = True
    try:
        assert proc.stdin is not None
        keys = ("model", "tokenEnv", "kind", "dryRun", "sizes", "name")
        asked = {k: request.get(k) for k in keys}
        if listed:
            asked.update(
                files=request["files"], engine=request.get("engine"), check=check,
                tokenOrigin=request.get("tokenOrigin"), cache=partials.folder,
                partials=partials.pattern, **job.host.listed_files.said(),
            )  # fmt: skip
        if its_own:
            asked.update(
                fetch=its_own, engine=request.get("engine"), host=host.worker_settings(),
                scratch=request.get("scratch"), folder=partials.folder, remove=partials.pattern,
            )  # fmt: skip
        try:
            proc.stdin.write(json.dumps(asked).encode("utf-8") + b"\n")
            if its_own:
                proc.stdin.flush()  # it may ask (``told_where``)
            else:
                proc.stdin.close()
        except OSError:
            pass  # it ended at once: its status says how
        next_report = started + DOWNLOAD_REPORT_S
        plan_said = False
        while proc.poll() is None:
            if job.cancel.cancelled.wait(_POLL_S):
                raise Cancelled()
            if asker is not None and asker.ended:
                # Its worker is gone: the download is ended, its partial files
                # removed (``download.end``), and the load answered.
                raise asker._gone("download")
            if not plan_said and planned() is not None:
                # What the download will fetch is said before its first byte.
                plan_said = True
                report()
            elif time.monotonic() >= next_report:
                report()
                next_report += DOWNLOAD_REPORT_S
        said.join(DOWNLOAD_END_S)
        if said.state is not told:
            # What it said between the last look at it and its end: a check of
            # a small file, or a fast download, is whole within one look.
            report()
        stopped = False
    finally:
        download.end(DOWNLOAD_END_S, stopped)
        for stream in (proc.stdin, proc.stdout):
            if stream is not None:
                stream.close()
    answer = said.answer
    if listed:
        job.host.listed_files.remember(answer)
    if not answer.get("ok"):
        who = f"the engine '{of['engine']}'" if "engine" in of else "the download process"
        how = f"status {proc.returncode}"
        if proc.returncode < 0:
            how = f"signal {-proc.returncode}"
        no_answer = {
            "code": "download-failed",
            "message": f"{who} ended in the middle of its download ({how}), and gave no reason",
        }
        its = {**no_answer, **{k: v for k, v in answer.items() if v}, "lora": of.get("lora")}
        if its_own:
            _said_of_its_own(its, download.left)
        # What a look says is said of its model already, in its row.
        raise _error_of(its, before="" if request.get("dryRun") else f"{label}: ")
    if request.get("dryRun"):
        # A dry look (``wfpy models needed --sizes``): what a download would
        # fetch, said once; nothing was fetched.
        size = (answer.get("found") or {}).get("to_fetch") or {}
        plan = {
            "filesTotal": size.get("files"), "bytesTotal": size.get("bytes"),
            "sizesUnknown": int(size.get("bytes") is None),
        }  # fmt: skip
        job.send("planned", **(plan if size else {}), **of)
        # Its end, as every ``downloading`` has one: nothing fetched.
        job.send(
            "downloaded",
            bytes=0,
            seconds=round(time.monotonic() - started, 1),
            **of,
        )
        return answer.get("found")
    seconds = time.monotonic() - started
    job.send(
        "downloaded",
        bytes=added(),
        seconds=round(seconds, 1),
        path=answer.get("path"),
        **_downloaded_fields(planned(), seconds),
        **download.left,
        **of,
    )
    return None


def _said_of_its_own(its: dict[str, Any], left: dict[str, Any]) -> None:
    """The failure of an engine's own ``fetch``, as a run and a pull say it:
    not that nothing may be downloaded, which is what ``not-cached`` says of a
    load, and with the unfinished files that nobody removed."""
    if its["code"] == "not-cached":
        its["code"] = "download-failed"
    if not left:
        return
    said = left_said(left)
    parts = its.get("parts") or {"reason": its["message"]}
    detail = "\n".join(filter(None, [parts.get("detail"), said]))
    its.update(message=f"{its['message']}\n  {said}", parts={**parts, "detail": detail})


def left_said(left: dict[str, Any]) -> str:
    """The line for the files a download left (`_left_by_a_download`), in the
    message of one that failed, and wfpy's own at every other end."""
    files, count = left["left"], int(left["leftCount"])
    more = f" and {count - len(files)} more" if count > len(files) else ""
    what = "an unfinished file" if count == 1 else "unfinished files"
    return f"The download left {what} that wfpy did not remove: {', '.join(files)}{more}"


class _DownloadSaid:
    """What a download process says on its stdout, read on a thread of its
    own: a ``progress`` line every ``DOWNLOAD_SAMPLE_S`` once it knows what
    it will fetch (``state``, the last one), and its answer, the last line. A
    ``partials`` line of an engine's ``fetch`` goes to ``told_where``, and
    each unfinished file it opens is in ``opened`` before it does. ``whole``
    is set once a download whose host is gone has said all of them in one
    line, to the process that ends it (`_end_from_outside`)."""

    def __init__(
        self, stream: IO[bytes], told_where: Callable[[dict[str, Any]], None] | None = None
    ) -> None:
        self._told_where = told_where
        self.state: dict[str, Any] | None = None
        self.answer: dict[str, Any] = {}
        self.opened: list[str] = []
        self.whole = threading.Event()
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
                elif isinstance(line.get("partials"), dict) and self._told_where is not None:
                    self._told_where(line["partials"])
                elif isinstance(line.get("opened"), str):
                    self.opened.append(line["opened"])
                elif isinstance(line.get("opened"), list):
                    self.opened += line["opened"]
                    self.whole.set()
                elif "ok" in line:
                    self.answer = line
        except (OSError, ValueError):
            pass  # the stream closed under the read: the download was ended
        finally:
            self.whole.set()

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
    one's name). The folder it works in (``scratch``: ``job.scratch``'s, of a
    ``fetch`` or of a look at a hub) is removed with it: the host's
    end, which a Ctrl-C of ``models needed --sizes`` brings at once, ends the
    look's thread with the process."""

    def __init__(
        self,
        proc: subprocess.Popen[bytes] | _Starter,
        partials: PartialFiles,
        scratch: str = "",
    ) -> None:
        self.proc = proc
        #: Each place its unfinished files may be: an engine's ``fetch`` may
        #: say another as it goes.
        self.partials: list[PartialFiles] = []
        self.add(partials)
        #: What its process said, the unfinished files it opened among it.
        self.said: _DownloadSaid | None = None
        self.scratch = scratch
        #: When an engine's own ``fetch`` began (``time.time``); what is there
        #: of its unfinished files once it has ended (`_left_by_a_download`),
        #: and who is told where it was stopped, within the end: the host may
        #: be ending too.
        self.began: float | None = None
        self.left: dict[str, Any] = {}
        self.tell: Callable[[dict[str, Any]], None] | None = None
        self._lock = threading.Lock()
        self._ended = False
        with _DOWNLOADS_GUARD:
            _DOWNLOADS.add(self)
        if _DOWNLOADS_ENDING.is_set():
            # The host began to end after its look at the downloads.
            self.end(DOWNLOAD_END_S)

    def add(self, partials: PartialFiles) -> None:
        self.partials.append(partials)
        _PLACES.add(partials)

    def end(self, timeout: float, stopped: bool = True) -> None:
        """Kill the process if it runs, and remove its partial files, those
        it had closed too; wait no longer than ``timeout`` for an end under
        way on another thread. ``stopped``: it did not end by itself."""
        if not self._lock.acquire(timeout=max(0.0, timeout)):
            return
        try:
            if not self._ended:
                self._ended = True
                deadline = time.monotonic() + timeout
                _stop_download(self.proc, timeout, self.partials)
                if self.said is not None:
                    self.said.join(max(0.1, deadline - time.monotonic()))
                    _remove(_opened_partials(self.said.opened, self.partials))
                if self.began is not None:
                    by = max(deadline, time.monotonic() + 0.1)
                    self.left = _left_by_a_download(self.partials, self.began, by)
                _remove_scratch(self.scratch)
                if stopped and self.left and self.tell is not None:
                    self.tell(self.left)
        finally:
            self._lock.release()
            with _DOWNLOADS_GUARD:
                _DOWNLOADS.discard(self)


_DOWNLOADS: set[_Download] = set()
#: Each place the host's downloads had unfinished files in.
_PLACES: set[PartialFiles] = set()
_DOWNLOADS_GUARD = threading.Lock()
_DOWNLOADS_ENDING = threading.Event()


def _remove_scratch(place: str) -> None:
    """Remove the folder ``place`` that a process of the host's worked in, and
    the host's own for all of them (`SCRATCH_NAME`) once it is empty."""
    if not place:
        return
    shutil.rmtree(place, ignore_errors=True)
    above = os.path.dirname(place)
    if os.path.basename(above).startswith(SCRATCH_NAME):
        try:
            os.rmdir(above)
        except OSError:
            pass  # another process of the host's works in it, or it was never made


def _scratch_in(place: str) -> str:
    """A new folder in ``place``, a process's own (`_remove_scratch`), for one
    call of an engine's function; no one else may read it."""
    import tempfile

    while True:
        try:
            for folder in (os.path.dirname(place), place):
                try:
                    os.mkdir(folder, 0o700)
                except FileExistsError:
                    pass
            return tempfile.mkdtemp(dir=place)
        except FileNotFoundError:
            # Another process of the host's removed the one above, empty.
            if not os.path.isdir(os.path.dirname(os.path.dirname(place))):
                raise


def _opened_partials(paths: list[str], places: list[PartialFiles]) -> list[tuple[str, int, int]]:
    """Of the files a download that has ended opened (``paths``, as its process
    said each before it did, `_note_what_it_opens`), those of its places that
    it left: a file with one of their endings under their folder, and no link,
    that no process holds open now. One that another holds is of a download
    that goes on with it."""
    left = []
    for path in paths:
        try:
            found = os.lstat(path)
        except OSError:
            continue  # renamed, or removed
        if stat.S_ISREG(found.st_mode) and any(_is_in(path, place) for place in places):
            left.append((path, found.st_dev, found.st_ino))
    held = _held_open({(device, inode) for _, device, inode in left}) if left else set()
    return [file for file in left if file[1:] not in held]


def _left_by_a_download(
    places: list[PartialFiles], since: float, by: float = math.inf
) -> dict[str, Any]:
    """The unfinished files that are there once a download has ended, by the
    names its engine gave: those written ``since`` it began, that no process
    holds open and that are there still, since a program may go on. wfpy could
    not remove them, or did not know whose they are (a program or a library in
    C opened them). The fields an event says them in, ``LEFT_SAID`` by name;
    none where there is none. A folder of many is read for ``LEFT_LOOK_S``, and
    not past ``by``: the download's end waits."""
    found = {}
    until = min(by, time.monotonic() + LEFT_LOOK_S)
    for place in _its_own(places):
        folder, ending = partial_files(place)
        for root, _, names in os.walk(folder) if ending and os.path.isabs(folder) else ():
            if time.monotonic() > until:
                break
            for name in names:
                if not name.endswith(ending):
                    continue
                if time.monotonic() > until:
                    break
                path = os.path.join(root, name)
                try:
                    its = os.lstat(path)
                except OSError:
                    continue
                # A file's time is written by a clock that may be a little late.
                if stat.S_ISREG(its.st_mode) and its.st_ctime >= since - 0.01:
                    found[path] = (its.st_dev, its.st_ino)
    held = _held_open(set(found.values())) if found else set()
    left = sorted(p for p, file in found.items() if file not in held and _is_still(p, *file))
    if not left:
        return {}
    # A name may hold a line break, or bytes that are no text.
    said = [
        "".join(c if c.isprintable() else c.encode("unicode_escape").decode() for c in path)
        for path in left[:LEFT_SAID]
    ]
    return {"left": said, "leftCount": len(left)}


def _its_own(places: list[PartialFiles]) -> list[PartialFiles]:
    """Of the places of a download's unfinished files, those that hold no
    other: a ``fetch`` that says a folder within the one its ``look`` gave (a
    model's own in a whole cache) says where its files are, and those beside it
    may be another program's. One that only names a file to keep is none."""
    folders = {
        place: os.path.realpath(folder)
        for place in places
        for folder, ending in [partial_files(place)]
        if ending and os.path.isabs(folder)
    }
    return [
        place
        for place, folder in folders.items()
        if not any(
            inner != folder and os.path.commonpath([inner, folder]) == folder
            for inner in folders.values()
        )
    ]


def _is_in(path: str, place: PartialFiles) -> bool:
    folder, ending = partial_files(place)
    if not ending or not path.endswith(ending) or not os.path.isabs(folder):
        return False
    root = os.path.realpath(folder)
    return os.path.commonpath([os.path.realpath(path), root]) == root


def _held_open(files: set[tuple[int, int]]) -> set[tuple[int, int]]:
    """Which of ``files`` (each a device and an inode) a process of this
    computer that may be read has open."""
    held = set()
    if _DARWIN:
        for pid in _pids():
            held |= {(device, inode) for _, _, device, inode in _darwin_open_files(pid) or []}
        return held & files
    for pid in _pids():
        try:
            open_now = os.listdir(f"/proc/{pid}/fd")
        except OSError:
            continue
        for fd in open_now:
            try:
                found = os.stat(f"/proc/{pid}/fd/{fd}")
            except OSError:
                continue
            held.add((found.st_dev, found.st_ino))
    return held & files


def _stop_download(
    proc: subprocess.Popen[bytes] | _Starter,
    timeout: float,
    where: tuple[str, str] | str | list[PartialFiles],
) -> None:
    """Stop a download process that runs, remove its partial files
    (``where``, or each of several places), and kill it. It is stopped
    (SIGSTOP) before its descriptors are read, so that it opens no file
    between the read and the kill: a dead process has no descriptors to
    read. The files go before the kill, while the process is stopped: a host
    killed between its kill of the download and the removal would leave them,
    and no one could read them from the dead process.

    The stop has one deadline, ``timeout`` from now, and the wait for every
    thread to be stopped has all of it. A thread that the disk holds in an
    ``open()`` writes its file into the folder when the disk answers, stopped
    or killed: read sooner, that file is not seen, and stays. On a local disk
    the stop would be over no sooner, since such a thread cannot end either;
    where a kill ends the wait and a stop does not (a network drive can be
    one), it takes its whole time for it.

    A process can be said stopped while a thread of it is still in an
    ``open()``: on macOS always, on Linux past the deadline. That thread
    waits for its folder, and so does the removal of a file there, so the
    files are read again after each removal, until a read finds none new.
    One more read costs a stop on macOS 12 ms (``OPEN_FILES_SETTLE_S``), on
    Linux less than one. A thread that is in the ``open()`` when the first
    read finds no partial file at all is not waited for by anything.

    The programs it started end with it (``_end_programs``), found while it is
    stopped, when it can start no more: a fetch may start one again that has
    ended, and once it is dead nothing says which were its own."""
    if proc.poll() is not None:
        return
    deadline = time.monotonic() + max(0.0, timeout)
    stop = getattr(signal, "SIGSTOP", None)
    stopped = False
    taken: set[tuple[str, int, int]] = set()
    places = where if isinstance(where, list) else [where]
    # A download that has not asked to be continued by the host's end, which
    # it does before it opens a file, is killed without a stop: a host that
    # died in the stop would leave it stopped for good.
    try:
        if stop is not None and _continued_at_the_hosts_end(proc.pid):
            try:
                os.kill(proc.pid, stop)
            except OSError:
                pass
            else:
                stopped = True
                _wait_stopped(proc.pid, max(0.0, deadline - time.monotonic()))
        # Read again after each removal, until nothing is new; past the
        # deadline once more, since a removal the disk held is where a new
        # one comes from. One not stopped is read once: it opens files on.
        last = not stopped
        while True:
            # On macOS, stopped by its state alone: read until they settle.
            files = _settled_open_files(proc.pid, deadline) if stopped and _DARWIN else None
            held = [part for each in places for part in _partials(proc.pid, each, files)]
            new = [part for part in dict.fromkeys(held) if part not in taken]
            _remove(new)
            taken.update(new)
            if last or not new:
                break
            last = time.monotonic() >= deadline
    finally:
        # Whatever the read raised, the download is killed: a stopped one
        # left alive would hold its partial files and its memory.
        try:
            if stopped:
                _end_programs(lambda: _started_by(proc.pid), places, deadline)
        finally:
            proc.kill()
    try:
        proc.wait(timeout=max(0.1, deadline - time.monotonic()))
    except subprocess.TimeoutExpired:
        # Killed and not yet gone: the disk has not answered one of its
        # calls. It writes nothing more, but for the file that call opens.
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
    host is ending, by the end of its stdin or its parent gone. Each is ended
    on a thread of its own: ended in turn, one that the disk holds took the
    whole of that time, and the next was read before it had stopped."""
    _DOWNLOADS_ENDING.set()
    deadline = time.monotonic() + DOWNLOAD_END_S
    with _DOWNLOADS_GUARD:
        running = list(_DOWNLOADS)

    def end(download: _Download) -> None:
        download.end(deadline - time.monotonic())

    threads, in_turn = [], []
    for download in running:
        thread = threading.Thread(target=end, args=(download,), name="end", daemon=True)
        try:
            thread.start()
        except RuntimeError:  # the system has no thread to give
            in_turn.append(download)
        else:
            threads.append(thread)
    for download in in_turn:
        end(download)
    for thread in threads:
        thread.join()


def _continued_by_the_hosts_end() -> None:
    """Have Linux send this process SIGCONT when its host ends (prctl
    ``PR_SET_PDEATHSIG``). A host that dies between its SIGSTOP of a
    download and its kill (``_stop_download``) would leave the download
    stopped for good, its partial file open, and unable to run its watch:
    continued, the watch sees the host gone, and has the process ended and its
    partial files removed (``_end_from_outside``). The signal is sent when the
    thread that started the process ends: the host's thread of the download,
    which waits for it and ends it before it returns, or with the whole host.
    To a process that runs, SIGCONT does nothing. A host already gone when
    this asks is seen by the look that follows (``_end_if_gone``). Once asked,
    the process takes the name ``DOWNLOAD_NAME``: the host stops only a
    download that has it, so that none is left stopped before it asked."""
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


class _Starter:
    """The process that started this one, with what ``_stop_download`` asks of
    a ``Popen``. It is no child of this one, so its end is read from this
    one's parent, which changes once every thread of it is gone. That is
    asked before the kill: its pid may be another process's by then."""

    def __init__(self, pid: int) -> None:
        self.pid = pid

    def poll(self) -> int | None:
        return None if os.getppid() == self.pid else 0

    def kill(self) -> None:
        if self.poll() is None:
            try:
                os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            except ProcessLookupError:
                pass  # gone since

    def wait(self, timeout: float) -> int:
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(f"pid {self.pid}", timeout)
            time.sleep(0.005)
        return 0


def _end_from_outside(
    caches: list[PartialFiles],
    opened: list[str],
    scratch: str,
    say_to: Callable[[int], None],
) -> None:
    """The end of a download whose host is gone. It cannot read its own open
    files and be sure of them: its other threads go on, and open one between
    the read and the end. So it starts a process that does to it what its
    host would have done (``_end_download_main``), and waits for that, which
    ends it: this returns only where no process could be started, or that one
    did not end it in time. It then removes the files it has open, and those
    it had closed, and ends, and a file that a thread of it opens in between
    stays.

    That process is in the host's group, as the download is, so that wfpy's
    end of that group ends it too. It is given ``END_DOWNLOAD_ENV`` alone of
    the environment, and what the download says from then on, as its host was
    (``say_to``): each unfinished file that Python opens in it (``opened``),
    written on a thread of its own, since a process that a disk holds reads
    nothing, and the names may be more than a pipe holds. ``caches``: where the
    partial files are, and ``scratch`` the folder an engine works in; neither,
    and there is nothing to remove, but for the programs that a fetch started."""
    places = list(caches)
    program = [sys.executable, "-I", os.path.abspath(__file__), END_DOWNLOAD_ARG]
    if places or scratch:
        try:
            ends = subprocess.Popen(
                [*program, str(os.getpid()), *(text for each in places for text in each), scratch],
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                env={name: os.environ[name] for name in END_DOWNLOAD_ENV if name in os.environ},
            )
            pipe = ends.stdin
            assert pipe is not None

            def say() -> None:
                say_to(pipe.fileno())
                pipe.close()  # a fork of this process would hold it open

            threading.Thread(target=say, name="opened", daemon=True).start()
            ends.wait(timeout=END_FROM_OUTSIDE_S)
        except Exception:  # whatever kept it from that end, it ends all the same
            pass
    by = time.monotonic() + PROGRAMS_STOPPED_WAIT_S
    _end_programs(lambda: _started_by(os.getpid()), places, by)
    for place in places:
        _remove(_partials(os.getpid(), place))
    _remove(_opened_partials(opened, places))
    _remove_scratch(scratch)


def _end_download_main(download: int, *places: PartialFiles, scratch: str = "") -> None:
    """The process that ends ``download``, which started it, its host gone:
    by the host's own end of one (``_Download.end``), whose deadline is the
    same, once the download has said on this one's stdin what it opened: said
    in part, the rest would stay. It ends with it. Should a disk hold it
    longer, in a look at a path, or a computer with much to do, it kills the
    download, which would stay stopped, removes what the download had closed
    and the folder it worked in, for ``END_LATE_S`` at most, and ends. Nobody
    waits for it: the download that started it is gone first, and the system
    (``init``) reaps both."""
    starter = _Starter(download)
    ended = _Download(starter, PartialFiles("", ""), scratch)
    for place in places:
        ended.add(place)

    def tidy() -> None:
        try:
            starter.wait(END_LATE_S / 2)
        except subprocess.TimeoutExpired:
            pass  # killed, and the disk holds a thread of it
        if ended.said is not None:
            _remove(_opened_partials(ended.said.opened, ended.partials))
        _remove_scratch(scratch)

    def late() -> None:
        try:
            starter.kill()
            tidies = threading.Thread(target=tidy, name="tidy", daemon=True)
            tidies.start()
            tidies.join(END_LATE_S)
        finally:
            os._exit(1)

    bound = threading.Timer(DOWNLOAD_END_S + END_LATE_S, late)
    bound.daemon = True
    bound.start()
    deadline = time.monotonic() + DOWNLOAD_END_S
    ended.said = _DownloadSaid(sys.stdin.buffer)
    ended.said.whole.wait(DOWNLOAD_END_S)
    ended.end(deadline - time.monotonic())
    os._exit(0)


def _download_main(host: int) -> None:
    """A download process: reads its request on stdin, fetches what it asks
    for (``_fetch_listed``, ``_fetch_by_its_engine``), and writes one JSON
    line, its answer, on the stdout it was given. What a library prints
    goes to its stderr, the host's. It ends with its host, pid
    ``host``: its parent is watched, as a host watches wfpy. The host gives
    its pid rather than this reading it, since a host that died before this
    read it would leave the parent this read (a subreaper, or init) and
    nothing to see change."""
    _continued_by_the_hosts_end()
    parent = host
    answer_fd = os.dup(1)
    os.dup2(2, 1)
    _print_by_lines()
    # Where the download's partial files are, once it says so: until then
    # it has opened none.
    caches: list[PartialFiles] = []
    #: Each of them that it opened, and its request.
    opened: list[str] = []
    request: dict[str, Any] = {}
    out = os.fdopen(answer_fd, "w", encoding="utf-8")
    out_lock = threading.Lock()

    def send(line: dict[str, Any]) -> None:
        """A line for the host. One that is gone reads none, which is nothing
        to say to the fetch: it took the error of this write for one of its
        server's connection, and asked the server again."""
        with out_lock:
            try:
                out.write(json.dumps(line) + "\n")
                out.flush()
            except (OSError, ValueError):
                pass

    def say_to(pipe: int) -> None:
        """Have ``pipe`` get what this process says in place of its host: what
        it has opened, in one line, and then what its threads open yet."""
        with out_lock:
            os.dup2(pipe, answer_fd, inheritable=False)
        send({"opened": list(opened)})

    def end() -> None:
        _end_from_outside(caches, opened, str(request.get("scratch") or ""), say_to)

    _AT_END.append(end)
    _end_if_gone(parent, None, "the model host")
    threading.Thread(
        target=_watch_parent, args=(parent, None, "the model host"), name="parent", daemon=True
    ).start()
    asked = _own_stdin()
    request.update(json.loads(asked.readline().decode("utf-8") or "{}"))
    try:
        if request.get("fetch"):
            _kept_from_its_forks(answer_fd, asked.fileno())
            _note_what_it_opens(send, caches, opened)
            answer = _fetch_by_its_engine(request, send, asked, caches)
        else:
            caches.append(PartialFiles(str(request["cache"]), str(request["partials"])))
            answer = _fetch_listed(request, lambda state: send({"progress": state}))
    except HostError as exc:  # a file of wfpy's that does not load
        answer = {"ok": False, **exc.in_reply()}
    send(answer)
    _flush_prints()
    os._exit(0)


def _note_what_it_opens(
    send: Callable[[dict[str, Any]], None], places: list[PartialFiles], opened: list[str]
) -> None:
    """Tell the host of each unfinished file of ``places`` that Python opens in
    this process to write it, before it does: one that is closed when the
    download ends, by an error most often, is no open file of it any more, and
    a process that crashed can say nothing (`_opened_partials`)."""
    own = os.getpid()

    def on_event(event: str, args: tuple[Any, ...]) -> None:
        if event != "open" or os.getpid() != own:
            return
        try:
            path, flags = args[0], args[2]
            if not isinstance(path, (str, bytes)) or not flags & (os.O_WRONLY | os.O_RDWR):
                return
            path = os.path.abspath(os.fsdecode(path))
            if path not in opened and any(_is_in(path, place) for place in places):
                opened.append(path)
                send({"opened": path})
        except (TypeError, ValueError, OSError):
            pass  # no path, or the host is gone

    sys.addaudithook(on_event)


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
    store = listed_files.store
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
    except store.Refused as exc:
        parts = {name: hidden(fact, "hidden") for name, fact in exc.facts.items()}
        return {"ok": False, "code": exc.code, "message": hidden(exc.message), "parts": parts}
    except BaseException as exc:  # noqa: BLE001 - said to the host, whatever it is
        sys.stderr.write(hidden(traceback.format_exc()))
        said = hidden(f"{type(exc).__name__}: {exc}")
        return {"ok": False, "code": "download-failed", "message": said}
    return {"ok": True, "path": made["folder"], **listed_files.said()}


#: The figures of `job.progress` that say what a fetch will fetch.
_TOTALS = ("files", "bytes_total")


class _Fetching:
    """What an engine's ``fetch`` says as it goes, in the download process, on
    its way to the host: where its unfinished files are, and how far it is."""

    def __init__(
        self, send: Callable[[dict[str, Any]], None], asked: IO[bytes], caches: list[PartialFiles]
    ) -> None:
        self.send = send
        self._asked, self._caches = asked, caches
        self._asking = threading.Lock()
        self._guard = threading.Lock()
        self._figures: dict[str, int] = {}
        #: The files fetched again from their start, each with the last reason,
        #: and the largest one left.
        self._restarted: dict[str, str] = {}
        self._largest: dict[str, Any] | None = None
        #: The files held to their hash, the last one said at the end: two may
        #: be read at once. And the bytes of a reading that began again.
        self._checks: dict[str, dict[str, Any]] = {}
        self._read_before = 0
        self._sent_at = -math.inf
        self._unsent = False
        #: Says what the period held back, where no figure comes after it.
        self._later: threading.Timer | None = None

    def partials(self, where: dict[str, str]) -> None:
        """Returns once the host knows, and has told wfpy: no file is open
        meanwhile that neither would remove."""
        with self._asking:
            self._caches.append(PartialFiles(where["folder"], where.get("remove", "")))
            self.send({"partials": where})
            if not self._asked.readline():
                raise HostError("download-failed", "the model host ended")

    def progress(
        self,
        figures: dict[str, int],
        checking: tuple[str, int, int] | None = None,
        restarted: tuple[str, str] | None = None,
        largest_left: tuple[str, int | None] | None = None,
    ) -> None:
        with self._guard:
            # What it will fetch is said at once.
            first = any(name in figures and name not in self._figures for name in _TOTALS)
            self._figures.update(figures)
            if checking is not None:
                name, size, done = checking
                was = self._checks.pop(name, {"bytesChecked": 0})["bytesChecked"]
                if was > done:
                    self._read_before += was
                self._checks[name] = {"name": name, "bytes": size, "bytesChecked": done}
            if restarted is not None:
                name, why = restarted
                self._restarted[name] = why
                # What was read of it was read, and it is held to its hash no more.
                given_up = self._checks.pop(name, {"bytesChecked": 0})
                self._read_before += given_up["bytesChecked"]
            if largest_left is not None:
                self._largest = dict(zip(("name", "bytes"), largest_left))
            self._unsent = True
            wait = self._sent_at + FETCH_SAMPLE_S - time.monotonic()
            if first or wait <= 0:
                self._say()
            elif self._later is None:
                later = threading.Timer(wait, self.last)
                later.daemon = True
                try:
                    later.start()
                except RuntimeError:
                    return  # no thread to be had: the next figure says it
                self._later = later

    def last(self) -> None:
        """Its last figures, said whenever the ones before them were."""
        with self._guard:
            self._later = None
            if self._unsent:
                self._say()

    def _say(self) -> None:
        now = self._figures
        files, size = now.get("files"), now.get("bytes_total")
        here, done = now.get("bytes_here", 0), now.get("files_here", 0)
        kept, checks = now.get("bytes_kept", 0), list(self._checks.values())
        checked = self._read_before + sum(one["bytesChecked"] for one in checks)
        reading = [one for one in checks if one["bytesChecked"] < one["bytes"]]
        if files is not None and now.get("files_done") == files:
            # Every file is here: none is left, and one whose reading ended
            # short of its size is not read on.
            largest, reading = None, []
        else:
            largest = self._largest
        self._sent_at, self._unsent = time.monotonic(), False
        self.send({"progress": {
            "filesTotal": files,
            "filesCached": None if files is None else done,
            "filesDone": now.get("files_done", None if files is None else done),
            "bytesTotal": size or 0,
            "sizesUnknown": now.get("sizes_unknown", (files or 1) if size is None else 0),
            # What was here before it began, where the engine says so: its
            # first figure may be of a file that is fetched already.
            "bytesCached": here,
            "written": max(0, now.get("bytes_done", 0) - here - kept),
            "received": now.get("bytes_received", 0),
            "bytesKept": kept,
            "partialsKept": now.get("files_kept", 0),
            "inFlight": now.get("bytes_in_flight", 0),
            "restarted": [{"name": name, "why": why} for name, why in self._restarted.items()],
            "largestLeft": largest,
            "checked": checked,
            "checking": reading[-1] if reading else None,
        }})  # fmt: skip


class _EnginesHost:
    """The host as an engine sees it from the download process: its settings."""

    def __init__(self, said: dict[str, Any], scratch: str) -> None:
        self.name = str(said.get("host") or "")
        self.device = str(said.get("device") or "auto")
        self.threads = said.get("threads")
        self.memory_mb = said.get("memoryMb")
        self.headroom_mb = float(said.get("headroomMb") or 0)
        self.scratch = scratch
        self.looks = True

    def loaded_entries(self) -> None:
        """The models of the host, which this process does not know."""

    def make_room(self, *_asked: Any, **_of: Any) -> None:
        """``job.room``: there is no model beside which to ask for it."""
        raise RuntimeError(
            "job.room is for a function that has the model's device, and a download has none"
        )


def _fetch_by_its_engine(
    request: dict[str, Any],
    send: Callable[[dict[str, Any]], None],
    asked: IO[bytes],
    caches: list[PartialFiles],
) -> dict[str, Any]:
    """In the download process, an engine's own ``fetch``, or with ``dryRun``
    its ``look`` that may ask its hub, and the answer. What either raises is
    said as in the model's process (`FolderEngine._call`). Its notes go to the
    host's log."""
    engine = _engine_in(_folder_said(request["engine"]))
    engine.about = dict(request["engine"])
    host: Any = _EnginesHost(request["host"], str(request.get("scratch") or ""))
    engine.start(host)
    given: dict[str, Any] = request["fetch"]
    dry = bool(request.get("dryRun"))
    if request.get("folder"):
        caches.append(PartialFiles(str(request["folder"]), str(request.get("remove") or "")))
    fetching = None if dry else _Fetching(send, asked, caches)
    door = _EngineJob(engine, host, Request(None, "fetch"), given, fetching=fetching)
    try:
        if dry:
            sizes = bool(request.get("sizes"))
            found = engine._looked(given, door, str(given["what"]), remote=True, sizes=sizes)
            return {"ok": True, "found": found}
        assert fetching is not None
        try:
            path = engine._call("fetch", given, door)
        finally:
            fetching.last()
        return {"ok": True, "path": path if isinstance(path, str) else None}
    finally:
        for note in door.notes + door.notes_once:
            sys.stderr.write(f"{engine.name}: {note}\n")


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
        #: Where its engine's functions work (``job.scratch``).
        self.scratch = ""
        #: Started to look for its model, which may never be loaded.
        self.looks = False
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
    def _raise_for(answer: dict[str, Any]) -> dict[str, Any]:
        if answer.get("ok"):
            return answer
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
        self,
        request: dict[str, Any],
        job: Job,
        cache: str,
        partials: str,
        keep: str = "",
    ) -> dict[str, Any]:
        """Have the host download into ``cache`` (``_run_download``): the
        download is the host's child, which ends with the host. ``partials``
        is the pattern of its unfinished files there, which a kill removes,
        and ``keep`` of those a stop leaves for the next one. The host's answer,
        with what an engine's look ``found`` that was asked in its place."""
        fields = {"request": request, "cache": cache, "partials": partials, "keep": keep}
        answer = self._raise_for(self.ask(job.cancel.id, {"ask": "download", **fields}))
        self.listed_files.remember(answer)
        return answer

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
        said = _oom_message(
            host, engine.room_device(host)[1], "loading", whost.label, exc,
            advice="" if _of_the_computer(exc) else "Give the host more memory.",
        )  # fmt: skip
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
        # Raised by none of the engine's functions (`FolderEngine._said` says
        # theirs), so beside its model, which stays.
        host: Any = whost
        traceback.print_exc()
        said = _oom_message(host, device, "generating with", whost.label, exc, model)
        failed = HostError("out-of-memory", said)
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
            result = {"answer": engine.hub(op, asked, Job(whost, request))}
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


#: What an engine may say apart of an error's message (`_in_its_parts`): its
#: sentences, and what an editor uses as it is.
_SENTENCES = ("reason", "fix", "detail")
_PARTS = (*_SENTENCES, "command", "page", "packages", "case")
#: A package by its name, with extras, versions and a marker, as pip reads it.
_A_VERSION = r"(?:[<>!=~]=|===|[<>])\s*[\w.*+!\-]+"
_A_MARKERS = r"\w\s.<>=!~()"  # between its quotes a `,`, a `+` and a `-` too
_BY_NAME = re.compile(
    rf"[A-Z0-9][\w.\-]*\s*(\[[\w.\-,\s]*\])?\s*({_A_VERSION}(\s*,\s*{_A_VERSION})*)?"
    rf"\s*(;(?:[{_A_MARKERS}]|'[{_A_MARKERS},+\-]*'|\"[{_A_MARKERS},+\-]*\")*)?",
    re.ASCII | re.IGNORECASE,
)
#: What pip opens as a file of the folder it is run in, and as no name.
_A_FILE = re.compile(
    r"\.(whl|zip|t[bglx]z|tar(\.\w+)?)\s*(\[[^\]]*\])?\s*(;.*)?\Z", re.ASCII | re.IGNORECASE
)
#: One at an address: a folder or a file by its path, which may have spaces, or
#: an address that has none, with a name before it and a marker after it as pip
#: reads them. Two addresses, or a line for a shell, are none.
_AT_AN_ADDRESS = re.compile(
    r"(\.{0,2}/|~|[A-Z]:\\).*|([A-Z0-9][\w.\-]*\s*(\[[\w.\-,\s]*\])?\s*@\s*)?"
    r"[^\s|<>`$;&]*[/:][^\s|<>`$]*(\s+;[^|`$&]*)?",
    re.ASCII | re.IGNORECASE,
)
#: The longest command that is printed: a message's middle is cut
#: (``MAX_ERROR_CHARS``), and half a command is none.
MOST_COMMAND_CHARS = 2500
#: How a package that is none of these is said, which `wfpy engines check` reads.
NOT_INSTALLED = "wfpy has no command for "
#: What wfpy alone says that a host lacks. Every other word of
#: docs/model-downloads.md an engine may say of its own.
_OWN_CASES = ("libraries", "python-too-old", "engine-code", "sound-writer", "wfpy-file")


def _is_a_package(text: str) -> bool:
    """Whether ``pip install`` takes it as one package, by its name or at an
    address, and not as an option of its own. A data file's ``pip`` is held to
    it too."""
    if re.search(r"(?:^|\s)-", text) or _shown(text) != text or len(text) > MOST_FILE_CHARS:
        return False
    return _by_name(text) or bool(_AT_AN_ADDRESS.fullmatch(text))


def _by_name(package: str) -> bool:
    """Whether it is one of an index, which its name alone says."""
    return bool(_BY_NAME.fullmatch(package)) and not _A_FILE.search(package)


def _in_its_parts(
    message: str, given: dict[str, Any], code: str, engine: str
) -> tuple[str, dict[str, Any] | None]:
    """An engine's message as a person reads it, and the parts of it that an
    editor shows apart, which the engine gave beside it. The line and the parts
    say the same words: a ``fix`` or a ``detail`` that the message has not is
    put after it, and a ``reason`` that it has not is not read. With no
    ``reason``, what comes before the first of the two is it.

    What installs the ``packages`` of an ``engine-missing`` is wfpy's to say,
    in one sentence whoever the engine is (`_to_install`), and is the only
    ``command`` of the parts, which an editor offers as wfpy's advice: one of
    the engine's own is said in the ``fix``, and to be the engine's, in place
    of wfpy's where a package is at an address. Where one of the ``packages``
    is none (an option of pip), there is no command of wfpy's, and the ``fix``
    says which."""

    def text_of(name: str) -> str:
        text = given.get(name)
        return "" if text is None else _text_of(text).strip()  # `in_reply` has the bound

    parts = {name: text_of(name) for name in _SENTENCES}
    # To be used as it is: one that a bound would cut, or that has a control
    # character, is none.
    whole = {name: _text_of(given.get(name) or "").strip() for name in ("command", "page", "case")}
    whole = {n: "" if len(t) > MOST_FILE_CHARS or _shown(t) != t else t for n, t in whole.items()}
    if whole["case"] in _OWN_CASES:
        whole["case"] = ""
    its, whole["command"], packages = whole["command"], "", given.get("packages")
    more = f"The engine '{engine}' says to run: {its}" if its else ""
    if code != "engine-missing" or not isinstance(packages, (list, tuple)):
        packages = []
    named = [name for name in (_text_of(package).strip() for package in packages) if name]
    packages = [name for name in named if _is_a_package(name)]
    left = [_shown(name) for name in named if name not in packages]
    if left and not its:
        more = f"{NOT_INSTALLED}{_some_of(left)}: ask who wrote the engine '{engine}' for one."
        if packages:
            more += f" {_to_install(packages, engine, others=True)[0]}"
    elif packages and not left:
        sentence, command = _to_install(packages, engine)
        whole["command"] = command or ""
        # At an address, the engine may know more: an option that it needs.
        if command or not its:
            more = "" if command and command in f"{message} {parts['fix']}" else sentence
    said = {name: text for name, text in parts.items() if text}
    before = message
    for name, joined in (("fix", " "), ("detail", " Detail: ")):
        text = said.get(name)
        if text and text in message:
            before = min(before, message[: message.index(text)], key=len)
        elif text and more and name == "detail":
            message = f"{message}\n{joined.strip()} {text}"  # a command ends its line
        elif text:
            message = f"{_ended(message)}{joined}{text}"
        if more and name == "fix":
            message = f"{_ended(message)} {more}"
            said["fix"] = f"{text}\n{more}" if text else more
    if said and said.get("reason", "") not in message:
        del said["reason"]
    if said:
        said.setdefault("reason", before.strip() or message)
    shown: dict[str, Any] = {
        name: _shown(text, lines=True).replace("\n  ", "\n") for name, text in said.items()
    }
    shown.update({name: text for name, text in whole.items() if text})
    if packages and not left:
        shown["packages"] = packages
    if shown and code == "engine-missing":
        shown["python"] = _this_python()
    return _shown(message, lines=True), shown or None


def _ended(sentence: str) -> str:
    """With its full stop, where another sentence follows it."""
    sentence = sentence.rstrip()
    return sentence if sentence.endswith((".", "!", "?", ":")) or not sentence else f"{sentence}."


def _known_as(package: dict[str, Any]) -> str:
    """What a person knows a package of a data file by: what pip installs,
    without its version, and what Python calls it where that is another name:
    ``Pillow (PIL)``."""
    module = str(package["module"])
    # An address alone, ``git+https://...``, has no name.
    named = re.match(r"[A-Za-z0-9][\w.\-]*(?![\w.\-+:/])", str(package.get("pip") or ""), re.ASCII)
    if named is None:
        return module
    same = re.sub(r"[-_.]+", "-", named.group()).lower() == re.sub(r"[-_.]+", "-", module).lower()
    return named.group() if same else f"{named.group()} ({module})"


def _to_install(
    packages: list[str], engine: str, others: bool = False, lead: str = "To", some: Any = ()
) -> tuple[str, str | None]:
    """The sentence that installs ``packages`` with this Python, and its command
    where an editor may offer it: where one is at an address, that is the
    engine's own word, which the sentence says, and there is none.
    ``others``: beside some that pip does not install, said before. ``some``:
    what only some models need, which the command brings too."""
    one, many = ("the other", "the others") if others else ("it", "them")
    them = one if len(packages) == 1 else many
    every = [*packages, *some]
    command, whose = _pip(every), ""
    known = all(map(_by_name, every))
    if not known:
        among = "" if len(every) == 1 else "one or more "
        whose = f", {among}from an address that the engine '{engine}' gives and wfpy does not know"
    also = ", and what only some models need" if some else ""
    if len(command) > MOST_COMMAND_CHARS:
        return (
            f"{lead} install {them}{also}, run {_pip([])} with the names of the {len(every)} "
            f"packages that the engine '{engine}' gives, which are too long to show here.",
            None,
        )
    return f"{lead} install {them}{also}{whose}: {command}", command if known else None


def _some_of(names: list[str]) -> str:
    """The first five, each cut where it is long."""
    more = f" and {len(names) - 5} more" if len(names) > 5 else ""
    return ", ".join(_start_of(name, 200) for name in names[:5]) + more


def _oldest(needs: Any) -> int:
    """The ``11`` of the ``>=3.11`` that an engine or a package says it needs."""
    return max([int(minor) for minor in re.findall(r"3\.(\d+)", str(needs or ""))], default=0)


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
    engine: Engine | None = None
    no_engine = HostError("bad-request", f"no engine {engine_name!r}")
    try:
        if os.path.isabs(engine_name):
            engine = _engine_in(engine_name)
    except HostError as exc:
        no_engine = exc  # the answer of its setup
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
            whost.scratch = str(message.get("scratch") or "")
            whost.looks = bool(message.get("looks"))
            try:
                if engine is None:
                    raise no_engine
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
        looks: bool = False,
    ) -> None:
        self.host = host
        self.key = key
        #: The name of its engine, or the folder of the engine's code.
        self.engine = engine.folder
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
        #: Where its engine works, removed once its process has ended.
        self.scratch = host.scratch_place()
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
                {**host.worker_settings(), "scratch": self.scratch, "about": engine.about,
                 "looks": looks},  # fmt: skip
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
        _remove_scratch(self.scratch)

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
                if event is not None and _cues_in(self.engine).heard(message):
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
    """The host's side of the engine a request names, made for that request
    (`_engine_of`): its models run each in a worker of their own."""

    def __init__(self, name: str, folder: str, about: dict[str, Any]) -> None:
        self.name = name
        #: The folder of its code, which its workers are told, and what its
        #: request says of it.
        self.folder = folder
        self.about = about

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
        _cues_in(self.folder).before_the_pool(request)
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
                timeout=WORKER_START_S,
                bound="WORKER_START_S",
                end_past=True,
            )
            host.estimate_device(worker)
        except HostError as exc:
            if exc.untrusted and worker is not None:
                # As after a load: its code raised, and its next load is in a
                # process of its own.
                host.end_worker(worker, "", kill=True)
            elif worker is not None:
                # A model with no figure, as one still to be downloaded: the
                # run's line says the device and its room all the same.
                host.estimate_device(worker)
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
        what = "pull"
        if isinstance(about, dict):
            what = "discard" if request.get("discard") else "look"
        if key and not request.get("download") and not request.get("discard"):
            # In the model's own worker, which stays, empty and warm, for its
            # load.
            owned = host.worker_for(key, self, label, None, looks=True)
            try:
                reply = owned.call(
                    "pull",
                    {"request": request},
                    on_event=host.relay(job.cancel.id),
                    on_ask=lambda ask: host.answer_ask(ask, job, owned, None),
                    cancel=job.cancel,
                    kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                    what=what,
                )
            except HostError as exc:
                if exc.untrusted:
                    # As a load's: its engine's look raised what is no refusal.
                    host.end_worker(owned, "", kill=True)
                raise
            finally:
                host.unclaim(owned)
            return {k: v for k, v in reply.items() if k not in ("id", "ok")}
        # A worker of its own, which loads nothing and ends with the pull.
        worker = _Worker(host, f"pull:{request.get('model')}", self, label, looks=True)
        try:
            reply = worker.call(
                "pull",
                {"request": request},
                on_event=host.relay(job.cancel.id),
                on_ask=lambda ask: host.answer_ask(ask, job, worker, None),
                cancel=job.cancel,
                kill_after=host.kill_after_cancel(LOAD_CANCEL_KILL_S),
                what=what,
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
                lambda more: _run_download({**asked, **more}, job, partials),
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
        return dict(reply["answer"])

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
#: wfpy's folder, which holds this file.
_WFPY_FOLDER = os.path.dirname(os.path.realpath(__file__))
#: wfpy's own engine.
_FAKE_FOLDER = os.path.join(_WFPY_FOLDER, "engines", "fake")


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
        #: The model of its table, with its revision, as a file says it.
        self.of = label
        self.device_weights_mb = 0
        self.call_mb = call_mb
        #: ``weights_mb`` said 0: its weights are kept off the device, and a
        #: generation's peak is no figure of the model.
        self.offload = "none"
        self.described: dict[str, Any] = {}
        #: What its load was given as its table.
        self.table: dict[str, Any] = {}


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


def _not_taken(name: str, given: Any, takes: str) -> ValueError:
    said = _start_of(_shown(repr(given)), 80)
    return ValueError(f"job.progress was given {name} = {said}, and it takes {takes}")


def _figure(name: str, given: Any) -> int:
    """A figure of ``job.progress``: a whole number, whatever its class."""
    try:
        figure = int(_number(given))
    except _NotRead:
        figure = -1
    if figure < 0:
        raise _not_taken(name, given, "a number, 0 or more")
    return figure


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
        fetching: _Fetching | None = None,
    ) -> None:
        self._engine, self._host, self._cancel = engine, host, cancel
        self._fetching = fetching
        self._scratch = ""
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
        #: What wfpy knows of each file it wrote itself (`write_sound`), and
        #: which file that was.
        self._of_wfpy: dict[str, tuple[dict[str, Any], Any]] = {}
        #: The function that runs (`FolderEngine._call`).
        self._function = ""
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
        self, code: str, message: str, *, untrusted: bool = False, lora: str | None = None,
        cause: BaseException | None = None, reason: str | None = None, fix: str | None = None,
        detail: str | None = None, command: str | None = None, page: str | None = None,
        packages: Any = None, case: str | None = None,
    ) -> HostError:  # fmt: skip
        given = {"reason": reason, "fix": fix, "detail": detail, "command": command,
                 "page": page, "packages": packages, "case": case}  # fmt: skip
        said = "" if message is None else _text_of(message)
        # With a ``cause`` the message is what was being done: any other error
        # of memory that the engine says so (the computer's) reads whole too.
        said_so = code == "out-of-memory" and cause is not None
        if cause is not None and (said_so or isinstance(cause, self._engine._memory_errors())):
            name = str(self._asked.get("name") or getattr(self._model, "label", ""))
            said = _oom_message(
                self._host, self.device or self._engine._device, said, name, cause, self._model,
                advice=self._engine._advice(name, self, cause),
            )  # fmt: skip
        said, parts = _in_its_parts(said, given, code, self._engine.name)
        return _SaidByAnEngine(str(code), said, untrusted=untrusted, lora=lora, made=parts)

    def option(self, name: str) -> Any:
        options = self._asked.get("options") or {}
        for given in (options, options.get("extra") or {}, self._engine.about.get("defaults")):
            if given and name in given:
                return given[name]
        return None

    def torch_device(self, torch: Any) -> str:
        # Each function of an engine may ask: one load chooses it once.
        if not self.device:
            self.device = _torch_device(torch, self._host)
            if self._host.threads:
                torch.set_num_threads(int(self._host.threads))
            self._engine._torch, self._engine._device = torch, self.device
        return self.device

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

    def scratch(self) -> str:
        """The folder this call works in, the same at each ask: gone once the
        function has returned, or its process has ended."""
        if not self._scratch:
            if not self._host.scratch:
                raise RuntimeError("this computer has no temporary folder that can be written to")
            self._scratch = _scratch_in(self._host.scratch)
        return self._scratch

    def _left(self) -> None:
        """The function it was handed has returned, or raised."""
        folder, self._scratch = self._scratch, ""
        if folder:
            shutil.rmtree(folder, ignore_errors=True)
            for above in (self._host.scratch, os.path.dirname(self._host.scratch)):
                try:
                    os.rmdir(above)
                except OSError:
                    break  # another call works in it

    def partials(self, folder: Any, remove: Any = None, keep: Any = None) -> None:
        self._of_a_fetch("partials").partials(_held_partials(folder, remove, keep))

    def progress(
        self,
        files: Any = None,
        files_done: Any = None,
        bytes_total: Any = None,
        bytes_done: Any = None,
        files_here: Any = None,
        bytes_here: Any = None,
        *,
        files_kept: Any = None,
        bytes_kept: Any = None,
        bytes_received: Any = None,
        bytes_in_flight: Any = None,
        sizes_unknown: Any = None,
        checking: Any = None,
        restarted: Any = None,
        largest_left: Any = None,
    ) -> None:
        fetching = self._of_a_fetch("progress")
        figures: dict[str, int] = {}
        for name, given in (("files", files), ("files_done", files_done),
                            ("bytes_total", bytes_total), ("bytes_done", bytes_done),
                            ("files_here", files_here), ("bytes_here", bytes_here),
                            ("files_kept", files_kept), ("bytes_kept", bytes_kept),
                            ("bytes_received", bytes_received),
                            ("bytes_in_flight", bytes_in_flight),
                            ("sizes_unknown", sizes_unknown)):  # fmt: skip
            if given is not None:
                figures[name] = _figure(name, given)
        said: dict[str, Any] = {}
        for name, value, takes in (
            ("checking", checking, "a file's name, its bytes, and those that were read"),
            ("restarted", restarted, "a file's name, and why"),
            ("largest_left", largest_left, "a file's name, and its bytes"),
        ):
            if value is None:
                continue
            numbers = name != "restarted"
            whole = {"checking": 3}.get(name, 2)
            if not isinstance(value, (list, tuple)) or len(value) != whole:
                raise _not_taken(name, value, takes)
            named, *rest = value
            said[name] = (
                _start_of(_shown(named), MOST_FILE_CHARS),
                # The size of the largest file left may be known to nobody.
                *(None if n is None and name == "largest_left" else _figure(name, n)
                  if numbers else _cut(_shown(n)) for n in rest),
            )  # fmt: skip
        if figures or said:
            fetching.progress(figures, **said)

    def _of_a_fetch(self, member: str) -> _Fetching:
        if self._fetching is None:
            raise RuntimeError(f"job.{member} is for fetch, and this is another function")
        return self._fetching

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
        """The steps of one output, as the engine said them (`record`), else as
        the agent asks for them: what `step` counts is all of them together."""
        for steps in (self.facts.get("steps"), self.option("steps")):
            if isinstance(steps, int) and not isinstance(steps, bool):
                return steps
        return None

    def wrote(self, output: dict[str, Any], **facts: Any) -> None:
        port = str(output.get("port") if isinstance(output, dict) else _text_of(output))
        if self._is_output(port):
            self.written.setdefault(port, {}).update(self._read(facts, f" of output {port!r}"))

    def _is_output(self, port: str) -> bool:
        if port in {o["port"] for o in self._asked.get("outputs") or []}:
            return True
        self._leave_out(f"what it wrote for {port!r}, which is no output of this agent")
        return False

    def _said_of_file(self, port: str, path: str) -> dict[str, Any]:
        """What the record says of the file at ``path``: what the engine said,
        over what wfpy knows of the file it wrote, where it is still that file
        and the engine wrote no other in its place."""
        known, was = self._of_wfpy.get(port, ({}, None))
        return {**(known if was == _which_file(path) else {}), **self.written.get(port, {})}

    def write_sound(self, output: dict[str, Any], samples: Any, rate: int) -> None:
        # What fails here is none of the model's, which has made its sound: it
        # stays loaded, and an engine has nothing to say of it. Each error is
        # raised in its handler: a name for it here would keep the engine's
        # frame, and the tensors in it (`_empty_its_frames`).
        try:
            made = self._sound_written(output, samples, rate)
        except OSError as exc:
            said = f"the file of '{output['port']}' was not written: {_error_words(exc)}"
            raise HostError("failed", said) from exc
        except MemoryError as exc:
            traceback.print_exc()
            said = "the computer has too little memory left to write this sound. "
            said += "Close other programs, or make a shorter sound."
            raise HostError("failed", said) from exc
        except self._engine._memory_errors() as exc:
            traceback.print_exc()
            raise self.error("out-of-memory", "generating with", cause=exc) from exc
        port = output["port"]
        if self._is_output(port):
            known = {k: v for k, v in made.items() if k not in ("port", "path")}
            before = self.written.get(port, {})
            self.written[port] = {k: v for k, v in before.items() if k not in known}
            self._of_wfpy[port] = known, _which_file(output["path"])

    def _sound_written(self, output: dict[str, Any], samples: Any, rate: int) -> dict[str, Any]:
        port = output["port"]
        if hasattr(samples, "numel"):
            torch = sys.modules["torch"]
            sound = _sound_samples(samples, output, f"the engine '{self._engine.name}'", torch)
        else:
            sound = _sound_of_numbers(samples, port)
        if not sound.finite or sound.loudest <= SILENT:
            raise HostError("blank-output", self._nothing_heard(sound, port, rate))
        return _write_sound(
            sound, int(rate), output, self._asked["_message"], self._asked["options"],
            str(getattr(self._model, "of", "")), self.steps_asked(),
            self._cancel.cancelled.is_set,
        )  # fmt: skip

    def _nothing_heard(self, sound: _Sound, port: Any, rate: int) -> str:
        """What is wrong with a ``sound`` of silence, or whose samples are not
        finite: a prompt or a seed that gives nothing, or a model that broke
        down at its dtype, for which float32 is the cure."""
        said = getattr(self._model, "described", {})
        dtype = str(said.get("dtype") or "")
        may = "float32" in (self._engine.about.get("dtypes") or []) and dtype != "float32"
        float32 = f'dtype = "float32" in {self._table()}.'
        cure = "Try another prompt or seed."
        if not sound.finite and dtype:
            what = f"the model broke down at {dtype}"
            cure = f"Set {float32}" if may else cure
        else:
            made = "only silence" if sound.finite else "a sound whose samples are no numbers"
            what = f"the model made {made}"
            cure += f" If it happens every time, set {float32}" if may else ""
        detail = (
            f"Detail: {said.get('pipeline') or 'the engine'} made {sound.channels} channels of "
            f"{sound.length / rate:g} s at {rate} Hz, the loudest sample {sound.loudest:g}"
        )
        return (
            f"{what} for output {port!r}, so nothing was saved. {cure} The model stays loaded. "
            f"{detail}{f', at {dtype}' if dtype else ''}"
        )

    def _table(self) -> str:
        return f"[models.{self._asked.get('name')}]"


def _which_file(path: Any) -> tuple[int, ...] | None:
    """What tells the file at ``path`` from another written there."""
    try:
        now = os.stat(path)
    except OSError:
        return None
    return now.st_dev, now.st_ino, now.st_size, now.st_mtime_ns


def _sound_of_numbers(samples: Any, port: Any) -> _Sound:
    """A sound of an array or a list of numbers, as `_sound_samples` reads a
    tensor: ``(channels, samples)``, or ``(samples,)`` for one channel. One
    that is not made yet (a generator) is refused: what fails as it is made
    is the model's, and said here it would be the writing's."""
    if not hasattr(samples, "tolist") and not hasattr(samples, "__len__"):
        raise TypeError(
            "job.write_sound takes a tensor, an array or a list of samples, and was given a "
            f"{type(samples).__name__}"
        )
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


#: The most files a look may rest on and be noted by wfpy
#: (``_ready_notes.MOST_FILES``). They are said in `looked` events, as many as
#: their names need; past it, their number alone.
MOST_LOOKED_FILES = 5_000
#: The longest path a look may name: none of Linux or macOS is longer.
MOST_PATH_CHARS = 4096
#: What a ``look`` answers, by which of three it says.
_LOOKED = {"folder": "here", "file": "here", "files": "here", "why": "not here",
           "unfinished": "not here", "to_fetch": "not here", "partials": "not here",
           "unknown": "not known"}  # fmt: skip
#: Its two texts, and what each says. One that says nothing would read as a yes.
_SAYS_WHY = {"why": "what is missing", "unknown": "why look cannot tell"}
#: What may stand beside any answer of a ``look``, for the sentences wfpy makes.
_NAMED = {"called": "how a person knows the model", "where": "the place it was looked for"}
#: What a refusal of a ``look`` says, beside its ``facts``, each a text.
_REFUSAL = ("kind", "agent", "reason", "fix", "command", "check", "detail", "message", "code",
            "head")  # fmt: skip
#: What else an ``unfinished`` may count, beside its ``bytes`` and ``of``, as
#: the JSON of the commands says each; ``since`` is the time its download began.
_UNFINISHED = {"files": "filesHave", "of_files": "filesTotal", "no_size": "sizesUnknown",
               "kept_files": "partialsKept", "kept_bytes": "bytesKept"}  # fmt: skip


#: What a command calls a model that is not here (`cli._CHECK_SAID`).
NOT_IN_CACHE = "not in the cache"


def _because(found: dict[str, Any]) -> str:
    """The reason of a look, behind a sentence that says the state already."""
    return "" if found["why"] == NOT_IN_CACHE else f": {found['why']}"


def _say_files(job: Job, files: list[str]) -> None:
    """The files a look named, in as many events as a line's bound needs."""
    piece: list[str] = []
    size = 0
    for file in files:
        piece.append(file)
        size += len(json.dumps(file)) + 2
        if size > MAX_LINE_BYTES // 2:
            job.send("looked", restsOn=piece)
            piece, size = [], 0
    if piece:
        job.send("looked", restsOn=piece)


#: The longest answer of a ``search`` or an ``inspect``, as JSON: a line of the
#: protocol holds it, and the words around it.
ANSWER_CHARS = MAX_LINE_BYTES - 1000


def _is_count(number: Any) -> bool:
    """Whether it is a whole number that a size, or a count of files, can be."""
    return type(number) is int and 0 <= number < 1 << 63


def _odd_number(value: Any, at: str = "", size: bool = False) -> str:
    """What is wrong with the first number of an answer that no JSON holds
    (nan, an infinity), that no float does, or that is no size where its key
    says one (``bytes``, ``...Bytes``, ``files``); or empty."""
    if isinstance(value, list):
        each = [(f"{at}[{n}]", False, one) for n, one in enumerate(value)]
    elif isinstance(value, dict):
        each = [
            (f"{at}.{key}".lstrip("."), key in ("bytes", "files") or key.endswith("Bytes"), one)
            for key, one in value.items()
        ]
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        if size and not 0 <= value < 1 << 63:
            return f"Its {_start_of(at, 80)} must be a size, a number of 0 or more."
        if not abs(value) <= sys.float_info.max:
            return f"Its {_start_of(at, 80)} must be a finite number, or None."
        return ""
    else:
        return ""
    return next((said for where, its, one in each if (said := _odd_number(one, where, its))), "")


def _search_takes(found: dict[str, Any]) -> str:
    """What a ``search`` must return, where ``found`` is not that; or empty."""
    rows = found.get("models")
    for row in rows if isinstance(rows, list) else [None]:
        if not isinstance(row, dict) or not (row.get("model") and isinstance(row["model"], str)):
            return "Its models must be a list of dicts, each with the model's name in model."
        if not isinstance(row.get("kinds") or [], list):
            return "The kinds of a model must be a list."
        if row.get("verdict", "candidate") not in ("candidate", "refused", "unknown"):
            return "The verdict of a model must be candidate, refused or unknown."
    return ""


def _inspect_takes(found: dict[str, Any]) -> str:
    """The same of an ``inspect``: the parts of it that wfpy reads."""
    for key in ("checks", "forms", "weights", "machine", "card", "toFetch"):
        if not isinstance(found.get(key) or {}, dict):
            return f"Its {key} must be a dict."
    for key in ("kind", "revision", "variant"):
        if not isinstance(found.get(key) or "", str):
            return f"Its {key} must be a text, or None."
    checks, forms = found.get("checks") or {}, found.get("forms") or {}
    for one in (checks, *forms.values()):
        if not isinstance(one, dict) or one.get("verdict") not in (
            "runs", "refused", "unknown", *([None] if one is checks else []),
        ):  # fmt: skip
            return "The verdict of its checks and of each form must be runs, refused or unknown."
    return ""


#: What an engine that ran out of memory was doing, by its function.
_DOING = {
    "start": "starting the engine for", "look": "looking for", "fetch": "downloading",
    "discard": "removing the files of", "weights_mb": "reading the size of",
    "load": "loading", "generate": "generating with", "search": "searching",
    "inspect": "reading about",
}  # fmt: skip
#: What a loop that gives its work step by step is, and its frame while it can
#: go on.
_LOOPS = {
    types.GeneratorType: "gi_frame",
    types.CoroutineType: "cr_frame",
    types.AsyncGeneratorType: "ag_frame",
}


#: ``BaseExceptionGroup``, of Python 3.11 on.
_A_GROUP: Any = getattr(builtins, "BaseExceptionGroup", ())
#: What Python had put out of its collector's sight as this file was loaded,
#: before any engine's code: Python 3.12 starts with some hundreds of objects
#: of its own there, and no other does.
_FROZEN_AT_START = gc.get_freeze_count()


def _empty_its_frames(exc: BaseException) -> None:
    """The frames of the engine's that ``exc``, each error it was raised in and
    each of a group's (``ExceptionGroup``) holds by its traceback: emptied, and
    the tensors in them go. A frame that has a name for its own error
    (``failed = ...``, ``raise failed``, or ``kept = error``) is held by it as
    it holds it, and the two would stay on the device until Python's collector
    runs. What is still running is left, and so is a loop that the engine keeps
    for its next call. From Python 3.13 its frame says so itself. Before it the
    end of the frame would be the loop's own, so the loops are looked for, once
    for the whole error, and one that is still kept when the other frames are
    empty is left. One that ``gc.freeze`` has put out of Python's own sight is
    not found, and is left too: a loop ended by mistake fails its engine's next
    call. That is asked of the count since this file was loaded
    (`_FROZEN_AT_START`), since Python 3.12 has frozen objects of its own from
    its start. Called once the error is said: its place is read from these."""
    seen: set[int] = set()
    left: list[BaseException | None] = [exc]
    loops: list[Any] = []
    while left:
        one = left.pop()
        if one is not None and id(one) not in seen:
            seen.add(id(one))
            left += [one.__context__, one.__cause__]
            if isinstance(one, _A_GROUP):
                left += one.exceptions
            for frame, _ in traceback.walk_tb(one.__traceback__):
                # The code of one of the three.
                if sys.version_info < (3, 13) and frame.f_code.co_flags & 0x2A0:
                    loops.append(frame)
                else:
                    _empty(frame)
    kept = _loops_by_frame() if loops else {}
    frozen = bool(loops) and gc.get_freeze_count() > _FROZEN_AT_START
    for frame in loops:
        loop = kept.get(id(frame))
        if loop() is None if loop is not None else not frozen:
            _empty(frame)


def _empty(frame: Any) -> None:
    with contextlib.suppress(RuntimeError):  # still running, or it can go on
        frame.clear()


def _loops_by_frame() -> dict[int, Any]:
    """Each generator and coroutine of the process that has not ended, held
    weakly, by its frame. It reads every object of the process, millions of
    them beside a model."""
    return {
        id(getattr(one, _LOOPS[type(one)])): weakref.ref(one)
        for one in gc.get_objects()
        if type(one) in _LOOPS
    }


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
        #: The file of each LoRA its look found (`_lora_key`), "" of one it
        #: named none of.
        self._loras: dict[str, str] = {}
        #: When its last look began.
        self._looked_at = 0.0

    def torch(self) -> Any:
        return self._torch

    def _answers(self, function: str) -> bool:
        return function in (self.about.get("answers") or [])

    # Its code ---------------------------------------------------------------

    def start(self, host: Host) -> None:
        """Its packages looked for and its code loaded: the process's start."""
        self.name = str(self.about.get("name") or self.name)
        absent = [p for p in self.about.get("packages") or [] if not _found(str(p["module"]))]
        # What only some models need stops nothing: wfpy's command brings it.
        missing = [p for p in absent if not p.get("for")]
        lacks = [str(p.get("pip") or p["module"]) for p in missing]
        # Its own, and that of a package to install: one that is here runs.
        needed = max(_oldest(one.get("python")) for one in (self.about, *missing))
        version = ".".join(str(part) for part in sys.version_info[:2])
        if sys.version_info[:2] < (3, needed):
            said = InParts(
                ("reason", f"the engine '{self.name}' needs Python 3.{needed} or newer, "
                 f"and the model host '{host.name}' runs Python {version} ({sys.executable})."),
                ("", " "),
                ("fix", f"Name {'one that has ' + ', '.join(lacks) if lacks else 'another one'} "
                 f"in [hosts.{host.name}] python ="),
                case="python-too-old", packages=lacks or None, python=_this_python(),
            )  # fmt: skip
            raise HostError("engine-missing", said)
        if missing:
            names = ", ".join(_known_as(p) for p in missing)
            pips = [str(p["pip"]) for p in missing if p.get("pip")]
            some = [p for p in absent if p.get("for") and p.get("pip")]
            more = [str(p["pip"]) for p in some if _oldest(p.get("python")) <= sys.version_info[1]]
            by_hand = [f"{p['module']}: {p['say']}" for p in missing if p.get("say")]
            them = "it" if len(missing) == 1 else "them"
            here = f"[hosts.{host.name}] python ="
            how = [f"If another Python has {them}, name that one in {here}"]
            how += [f"First, {said}" if pips else said for said in by_hand]
            command = None
            if pips:
                lead = "Then" if by_hand else "To"
                line, command = _to_install(pips, self.name, bool(by_hand), lead, more)
                how.append(line)
                # An address is one to see, whatever needs it.
                lacks += [name for name in more if not _by_name(name)]
            said = InParts(
                ("reason", f"the engine '{self.name}' needs {names}, which the model host "
                 f"'{host.name}' does not have."),
                *(("fix", f"\n  {line}") for line in how),
                case="libraries", packages=lacks, python=_this_python(),
                command=None if by_hand else command,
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
            not_read = isinstance(exc, OSError) and exc.filename == file
            if isinstance(exc, Exception) and (not_read or self._of_wfpy()):
                raise self._file_refused(file, exc) from None
            where, place = _where_it_failed(exc, self.folder), _place_in(self.folder, exc)
        else:
            _trace_a_load(self.folder)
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

    def _of_wfpy(self) -> bool:
        return self.folder.startswith(_WFPY_FOLDER + os.sep)

    def _file_refused(self, file: str, exc: Exception) -> HostError:
        """A file wfpy has and its host cannot read, or of wfpy's own that does
        not load: a host may be shown less of a folder than wfpy has."""
        if self._of_wfpy():
            return _own_file_refused(file, exc)
        whose = f"the file {file} of the engine '{self.name}'"
        return _own_file_refused(file, exc, whose, f"the engine's folder, {self.folder}",
                                 f"install the engine '{self.name}' again")  # fmt: skip

    def _call(self, function: str, *given: Any) -> Any:
        """Call one of its functions. Whatever it raises is said as the
        host's: `Cancelled`; a refusal, which is any exception with a
        ``code`` of the contract's and a ``message``; PyTorch out of memory;
        and any other, `SystemExit` included, after which its process is not
        used again."""
        given[-1]._function = function
        try:
            return getattr(self._module, function)(*given)
        except Cancelled as exc:
            if given[-1].cancelled():
                raise
            failed = self._fault("the engine raised job.Cancelled, and nothing was stopped", exc)
        except BaseException as exc:  # noqa: BLE001 - answered, never left without a reply
            failed = self._said(function, exc, given[-1])
            _empty_its_frames(exc)
        finally:
            given[-1]._left()
        # Once the handler has ended: the error held the call's frames, and
        # the tensors in them.
        raise failed

    def _said(self, function: str, exc: BaseException, job: _EngineJob) -> HostError:
        given: dict[str, Any] = {}
        for name in ("code", "message", "lora", "untrusted", *_PARTS):
            try:
                given[name] = getattr(exc, name, None)
            except Exception:  # noqa: BLE001 - a property of its class
                given[name] = None
        code, message, lora = given["code"], given["message"], given["lora"]
        if isinstance(code, str) and code in ERROR_CODES and isinstance(message, str):
            untrusted = given["untrusted"] is True
            if code in self.hosts_codes:
                code, untrusted = "failed", True
            if isinstance(exc, HostError):  # `job.error`, or wfpy's own of a member
                message, parts = _shown(message, lines=True), exc.parts
            else:
                message, parts = _in_its_parts(message, given, code, self.name)
            return HostError(
                code, message or self._no_words(), untrusted=untrusted, parts=parts,
                lora=lora if isinstance(lora, str) else None,
                where=_place_in(self.folder, exc) if code == "failed" else None,
            )  # fmt: skip
        if isinstance(exc, self._memory_errors()):
            # The model goes: an engine that knows the error to be from beside
            # it raises `job.error` with it as its `cause`.
            doing = _DOING.get(function, function)
            return job.error("out-of-memory", doing, untrusted=True, cause=exc)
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

    def _memory_errors(self) -> tuple[type[BaseException], ...]:
        """PyTorch's errors of a device out of memory: of the one the engine
        chose its device by (`job.torch_device`), else of the one it has
        imported."""
        torch = self._torch or sys.modules.get("torch")
        return _oom_types(torch) if torch is not None else ()

    def _no_words(self) -> str:
        return f"the engine '{self.name}' failed, and gave no reason"

    def _fault(
        self, said: str, exc: BaseException | None = None, *, untrusted: bool = True
    ) -> HostError:
        """A fault of the engine's code, after which its process is not used
        again (``untrusted``)."""
        where = _place_in(self.folder, exc) if exc is not None else None
        said = _shown(said, lines=True)
        said = f"the engine '{self.name}' failed: {said}" if said else self._no_words()
        return HostError("failed", said, untrusted=untrusted, where=where)

    def _answered(self, function: str, answer: Any, takes: str) -> HostError:
        """An answer of one of its functions that is not of the shape the
        contract has for it: what is wrong, then what it was."""
        said = _start_of(_shown(_text_of(answer)), 100)
        return self._fault(
            f"wfpy cannot use what its {function} returned. {takes}\n"
            f"Detail: {function} returned {said}, of type {type(answer).__name__}"
        )

    def _advice(self, name: str, job: _EngineJob, exc: BaseException) -> str:
        """What makes what a ``job`` was asked fit, of what this engine takes
        and the model's table does not have yet. What an agent asks for takes
        its memory as it is made: less of it does not load a model. An offload
        takes more of the computer's own."""
        takes = self.about.get("takes") or []
        makes = job._function == "generate"
        kind = str(job._asked.get("kind") or "") if makes else ""
        computer = _of_the_computer(exc)
        # A search is of no model, and a LoRA has no table of a model's.
        of_a_model = bool(name) and job._asked.get("what") != "lora"
        table = (job._asked.get("table") or {}) if job._model is None else job._model.table
        offload, dtype = table.get("offload", "none"), table.get("dtype")
        dtype = dtype.get("default") if isinstance(dtype, dict) else dtype
        halves = {"float16", "bfloat16"} & {*(self.about.get("dtypes") or [])}
        ways = ["close other programs on it" if computer else "give the host more memory"]
        if kind == "video":
            # Its decode takes the most: 32 GB is not enough for one of some
            # models where the VAE does not tile.
            if "vae_tiling" in takes and not job.option("vae_tiling"):
                ways.append("set options['vae_tiling'] to true")
            ways += ["ask for fewer frames"] if "frames" in takes else []
        ways += ["ask for a smaller size"] if "size" in takes and kind not in ("", "audio") else []
        ways += ["ask for fewer seconds"] if "seconds" in takes and kind == "audio" else []
        if "offload" in takes and offload == "none" and of_a_model and not computer:
            ways.append(f"set an offload in [models.{name}]")
        if halves and dtype == "float32" and of_a_model:
            ways.append(f"set a smaller dtype in [models.{name}]")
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
        door: _EngineJob,
        may_fetch: bool,
        download: Callable[[dict[str, Any]], None],
        job: Job,
    ) -> None:
        """Whether the model is here, before anything is loaded: a folder it
        is loaded from, its listed files, or its engine's own look, after its
        engine's ``fetch`` where it is not and this load may download it."""
        self._find_folder(asked, door, may_fetch, download)
        if not self._answers("look"):
            return
        found = self._found(asked, door, job, may_fetch)
        # A look that could not tell refuses nothing: the load says the rest.
        asked["folder"] = found["folder"] or asked["folder"]

    def _found(
        self, asked: dict[str, Any], door: _EngineJob, job: Job | None, may_fetch: bool,
        what: str = "model",
    ) -> dict[str, Any]:  # fmt: skip
        """What the look of a load says of the model or of a LoRA, fetched
        first where it is not here and may be, for the load's ``job``; what
        refuses the load is raised, before a byte is fetched for it."""
        lora = asked["name"] if what == "lora" else None
        found = self._refused(self._looked(asked, door, what, loading=True), lora)
        if found["why"] and job is not None and may_fetch and self._fetches(asked):
            try:
                self._fetch(asked, job, what, found)
            except HostError as exc:
                exc.looked = True  # its look has said that it is not here
                raise
            found = self._refused(self._looked(asked, door, what, loading=True), lora)
            if found["why"]:
                said = self._not_fetched(asked, what, found)
                raise HostError("download-failed", said, lora=lora, looked=True)
        if found["why"]:
            said = self._not_cached(asked, what, found)
            raise HostError("not-cached", said, lora=lora, looked=True)
        return found

    def _refused(self, found: dict[str, Any], lora: str | None) -> dict[str, Any]:
        """What a look found, where it refuses nothing of the load."""
        for refusal in found["refusals"]:
            code, given = refusal.get("code"), [k for k in ("reason", "fix") if k in refusal]
            pieces = [(key, refusal[key]) for key in given]
            if len(pieces) == 2:
                pieces.insert(1, ("", " "))
            raise HostError(
                code if code in ERROR_CODES else "bad-options",
                refusal.get("message") or InParts(*pieces),
                lora=lora,
                looked=True,
            )
        return found

    def _fetches(self, asked: dict[str, Any]) -> bool:
        """Whether it can download this: never what is a folder of the person's."""
        return self._answers("fetch") and not os.path.isabs(asked["model"])

    def _not_cached(self, asked: dict[str, Any], what: str, found: dict[str, Any]) -> str:
        """What a load is told of what its ``look`` does not find: ``why`` in
        the look's words, after what is not where, for one that names both."""
        if not (found["called"] and found["where"]):
            return str(found["why"])
        return f"{self._named(asked, what, found)} is not in {found['where']}{_because(found)}"

    def _not_fetched(self, asked: dict[str, Any], what: str, found: dict[str, Any]) -> str:
        """Its ``fetch`` returned, and its ``look`` finds nothing."""
        if found["called"] and found["where"]:
            named = self._named(asked, what, found)
            return (
                f"{named} is still not in {found['where']} after its download{_because(found)}"
            )
        named = f"the {'LoRA' if what == 'lora' else 'model'} '{asked['name']}'"
        return (
            f"{named} is not here after its download: {found['why'].rstrip('.')}. The engine "
            f"'{self.name}' said that the download was done"
        )

    def _named(self, asked: dict[str, Any], what: str, found: dict[str, Any]) -> str:
        called = str(found["called"])
        return f"LoRA '{asked['name']}' ({called})" if what == "lora" else called

    def _fetch(
        self, asked: dict[str, Any], job: Job, what: str, found: dict[str, Any], dry: bool = False,
        sizes: bool = False,
    ) -> dict[str, Any]:  # fmt: skip
        """Its ``fetch`` (``dry``: its look that may ask its hub, and with
        ``sizes`` what it would fetch), run by the host in a process of its
        own, given what the look before it was."""
        where = found["partials"] or {}
        wanted = {
            "fetch": {**asked, "what": what}, "engine": self.about, "kind": what,
            "name": asked["name"], "model": asked["model"],
            "revision": asked.get("revision") or asked["table"].get("revision"),
            "weightName": asked.get("weight_name"), "tokenEnv": asked["token"],
            **({"dryRun": True, "sizes": sizes} if dry else {}),
            # What it is called where the name of its table is not enough.
            **({"label": found["called"]} if found.get("called") else {}),
            **({"hub": True} if self.about.get("hub") else {}),
        }  # fmt: skip
        answer: dict[str, Any] = job.host.download(
            wanted, job, where.get("folder", ""), where.get("remove", ""), where.get("keep", "")
        )
        return answer

    def _looked(
        self, asked: dict[str, Any], job: _EngineJob, what: str = "model", remote: bool = False,
        sizes: bool = False, loading: bool = False,
    ) -> dict[str, Any]:  # fmt: skip
        """Its own look, with no word to its hub but for a ``remote`` one, in
        the download process, and its answer held to the contract's shape
        (docs/proposals/engines.md, "`look`"), each key there:
        ``folder`` or a LoRA's ``file``, and the ``files`` it rests on, where
        it is here; ``why``, ``unfinished``, ``to_fetch`` and ``partials``
        where it is not; ``unknown`` where the look cannot tell; ``refusals``,
        ``called`` and ``where`` beside any of them. ``loading``: a load asks it,
        or a generation for a LoRA, and not a check."""
        its = {"what": what, "remote": remote, "loading": loading,
               **({"sizes": sizes} if remote else {})}  # fmt: skip
        self._looked_at = time.time()
        answer = self._call("look", {**asked, **its}, job)

        def must(holds: bool, takes: str) -> None:
            if not holds:
                raise self._answered("look", answer, takes)

        def keys(given: dict[Any, Any], takes: Any, of: str) -> None:
            for key in given:
                has = f"has no {_start_of(_shown(key), 40)!r}: it has {', '.join(takes)}."
                must(key in takes, f"{of} {has}")

        def path(given: Any, takes: str) -> str:
            try:
                said = os.fsdecode(given)
            except Exception:  # noqa: BLE001 - no path, or one of a class of its own
                said = ""
            must(0 < len(said) <= MOST_PATH_CHARS, takes)
            return said

        must(isinstance(answer, dict), "It must return a dict.")
        given: dict[str, Any] = {k: v for k, v in answer.items() if v is not None or k in _SAYS_WHY}
        keys(given, (*_LOOKED, *_NAMED, "refusals"), "An answer of look")
        says = {_LOOKED[key] for key in given if key in _LOOKED}
        must(
            len(says) < 2,
            "It must say one thing: the model is here (folder, file, files), it is not (why), or "
            "look cannot tell (unknown).",
        )
        found: dict[str, Any] = {
            key: path(given[key], f"Its {key} must be a path.") if key in given else None
            for key in ("folder", "file")
        }
        files, whole = given.get("files", []), "Its files must be a list of whole paths."
        must(isinstance(files, (list, tuple)), whole)
        found["files"] = [path(file, whole) for file in files]
        must(all(map(os.path.isabs, found["files"])), whole)
        for key, says_what in _SAYS_WHY.items():
            said = given.get(key, "")
            must(
                key not in given or isinstance(said, str) and bool(said.strip()),
                f"Its {key} must be a text that says {says_what}.",
            )
            found[key] = _cut(_shown(said, lines=True))
        for key, says_what in _NAMED.items():
            said = given.get(key, "")
            must(isinstance(said, str), f"Its {key} must be a text: {says_what}.")
            found[key] = _cut(_shown(said))
        unfinished = given.get("unfinished")
        counts = "Its unfinished must be a dict with bytes and of, two whole numbers."
        for key in ("unfinished", "to_fetch", "partials"):
            must(key not in given or "why" in given, f"An answer with {key} must say why too.")
        must(unfinished is None or isinstance(unfinished, dict), counts)
        if unfinished is not None:
            must(all(_is_count(unfinished.get(key)) for key in ("bytes", "of")), counts)
            keys(unfinished, ("bytes", "of", *_UNFINISHED, "since"), "Its unfinished")
            more = [unfinished[key] for key in _UNFINISHED if key in unfinished]
            must(all(map(_is_count, more)), "The rest are whole numbers too.")
            must(
                isinstance(unfinished.get("since", ""), str),
                "Its since must be the time its download began, a text.",
            )
        found["unfinished"] = unfinished
        refusals = given.get("refusals", [])
        must(
            isinstance(refusals, (list, tuple)) and all(isinstance(no, dict) for no in refusals),
            "Its refusals must be a list of dicts.",
        )
        size = given.get("to_fetch")
        must(
            size is None
            or (
                isinstance(size, dict)
                and all(n is None or _is_count(n) for n in size.values())
            ),
            "Its to_fetch must be a dict with files and bytes, two whole numbers.",
        )
        keys(size or {}, ("files", "bytes"), "Its to_fetch")
        found["to_fetch"] = {k: n for k, n in (size or {}).items() if n is not None}
        where = given.get("partials")
        must(where is None or isinstance(where, dict), "Its partials must be a dict.")
        keys(where or {}, ("folder", "remove", "keep"), "Its partials")
        try:
            found["partials"] = where and _held_partials(
                where.get("folder"), where.get("remove"), where.get("keep")
            )
        except ValueError as exc:
            raise self._answered("look", where, str(exc)) from None
        agents = [ask.get("agent") for ask in asked["asks"]]
        found["refusals"] = []
        for refusal in refusals:
            keys(refusal, (*_REFUSAL, "facts"), "A refusal")
            agent = refusal.get("agent")
            must(
                agent is None or agent in agents,
                f"A refusal of it is about the agent {_start_of(_shown(agent), 40)!r}, "
                "which was not asked.",
            )
            facts = refusal.get("facts") or {}
            must(isinstance(facts, dict), "The facts of a refusal must be a dict.")
            what_it_says: dict[str, Any] = {
                key: _cut(_shown(refusal[key], lines=True)) for key in _REFUSAL if refusal.get(key)
            }
            if not {"message", "reason", "fix"} & what_it_says.keys():
                what_it_says["reason"] = (
                    f"The engine '{self.name}' does not take this model, and does not say why."
                )
            if facts:
                what_it_says["facts"] = job._read({str(name): fact for name, fact in facts.items()})
            found["refusals"].append(what_it_says)
        return found

    def load(self, request: dict[str, Any], job: Job) -> Any:
        self.about = dict(request.get("engine") or self.about)
        host = job.host
        asked = self._asked(request)
        door = _EngineJob(self, host, job.cancel, asked)

        def download(more: dict[str, Any]) -> None:
            files = self.about["files"]
            wanted = {**_listed_request(self.name, request, files), **more}
            host.download(wanted, job, *host.listed_files.partials())

        # Its library first: one that does not import, or a device it does not
        # run on, is said before a byte is fetched for it.
        if not self._started and callable(getattr(self._module, "start", None)):
            job.send("starting")
        self._start_once(door)
        self._find(asked, door, bool(request.get("download")), download, job)
        self.fetch_loras(request, job)
        asked["loras"] = self._loras_found(request)
        job.send("building")
        weights = self._weights(asked, door)
        if weights:
            host.make_room(job, weights, torch=self._torch, device=door.device)
        if job.cancel.cancelled.is_set():
            raise Cancelled()
        value = self._call("load", asked, door)
        model = _EngineModel(value, asked["name"], host, door.device, door.call_mb)
        model.table = asked["table"]
        model.offload = "model" if weights == 0 else "none"
        figure = weights if door.weights_mb is None else door.weights_mb
        if figure is None and self._torch is not None:
            figure = (_process_memory(self._torch, door.device) or (0, 0))[1] // _MIB
        model.device_weights_mb = int(figure or 0)
        revision = asked["table"].get("revision")
        model.of = _model_label({"model": asked["model"], "revision": revision})
        taken = model.device_weights_mb or door.facts.get("weightsMb")
        notes = door.notes + door.notes_once + door._left_out_said()
        links = _links_in(asked["folder"])
        packages = _versions_of(self.about.get("packages") or [])
        model.described = {
            **({"linksIn": links} if links else {}),
            # Of a model kept off the device, what its engine says they are.
            **({"weightsMb": taken} if taken else {}),
            **({"device": door.device} if door.device else {}),
            **{k: _shown(door.facts[k]) for k in ("pipeline", "dtype") if door.facts.get(k)},
            **({"packages": packages} if packages else {}),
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
        """Whether a model, or a LoRA, is here, by its engine's own look; and
        what a load would refuse of the ``asks``. ``folder`` is where a note of
        wfpy's says it is: the refusals alone are asked then. An engine with no
        look has nothing to fetch: its model is here. With ``download`` what is
        not here is fetched first (its ``fetch``); with ``hubLook`` or
        ``sizes`` its look is asked again, and may ask its hub what it would
        fetch; with ``discard`` what a stopped download left is removed."""
        self.about = dict(request.get("engine") or self.about)
        reply: dict[str, Any] = {
            "cached": True, "path": None, "files": 0, "bytes": 0, "downloaded": False,
        }  # fmt: skip
        if not self._answers("look"):
            return reply
        what = "lora" if request.get("kind") == "lora" else "model"
        asked = self._asked({**request, "kind": None} if what == "lora" else request)
        if what == "lora":
            asked.update(_lora_asked(request), what=what)
        door = _EngineJob(self, job.host, job.cancel, asked)
        if request.get("discard"):
            return self._discard({**asked, "what": what}, door)
        if request.get("folder"):
            asked["folder"] = str(request["folder"])
            asked["answered"] = list(request.get("answered") or [])
        elif what == "model":
            self._find_folder(asked, door)
        found = self._looked(asked, door, what)
        if not self._fetches(asked):
            pass
        elif request.get("download") and (found["why"] or found["unknown"]):
            self._fetch(asked, job, what, found)
            # A download ends as it writes its last file, and wfpy notes no
            # file as young as its look (`_ready_notes.write`).
            time.sleep(2 * CLOCK_S)
            found = self._looked(asked, door, what)
            reply["downloaded"] = True
            if found["why"]:
                said = self._not_fetched(asked, what, found)
                raise HostError("download-failed", said)
        elif found["why"] and (request.get("hubLook") or request.get("sizes")):
            # Said before its hub is asked, which may never answer.
            job.send("looked", why=found["why"])
            found, more = self._asked_its_hub(asked, job, what, found, bool(request.get("sizes")))
            reply.update(more)
        if found["refusals"]:
            reply["refusals"] = found["refusals"]
        if found["unknown"]:
            return {**reply, "cached": False, "unknown": found["unknown"]}
        if found["why"]:
            left = found["unfinished"]
            more = {}
            if left:
                more = {"bytesHave": left["bytes"], "bytesTotal": left["of"]}
                more.update({to: left[key] for key, to in _UNFINISHED.items() if key in left})
                more.update({"startedAt": _shown(left["since"])} if "since" in left else {})
                more = {"unfinished": more}
            # What only says the state again is no reason.
            why = "" if found["why"] == NOT_IN_CACHE else found["why"]
            return {**reply, "cached": False, "reason": why, **more}
        path = found["file"] if what == "lora" else found["folder"] or asked["folder"]
        if len(found["files"]) <= MOST_LOOKED_FILES:
            _say_files(job, found["files"])
        return {
            **reply, "path": path and os.path.abspath(path), "files": len(found["files"]),
            "lookedAt": self._looked_at,
        }  # fmt: skip

    def _asked_its_hub(
        self, asked: dict[str, Any], job: Job, what: str, found: dict[str, Any], sizes: bool
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        """What its look says that may ask its hub, of what is not here: what
        a load would refuse is known before the download then, and with
        ``sizes`` what the download would fetch. Where the hub
        could not be asked, what the look here said, and why."""
        try:
            looked = self._fetch(asked, job, what, found, dry=True, sizes=sizes)["found"]
        except HostError as exc:
            page = (exc.parts or {}).get("page")
            more = {"refusedUnread": exc.message, "refusedUnreadCode": exc.code}
            return found, {**more, **({"page": page} if page else {})}
        if looked["unknown"]:
            return found, {"refusedUnread": looked["unknown"]}
        # It is still not here, whatever that look says of its hub.
        looked["why"] = found["why"]
        looked["unfinished"] = looked["unfinished"] or found["unfinished"]
        size = looked["to_fetch"]
        whole = {to: size[key] for key, to in (("files", "filesTotal"), ("bytes", "bytesTotal"))
                 if key in size}  # fmt: skip
        return looked, {"hubLooked": True, **whole}

    def _discard(self, asked: dict[str, Any], door: _EngineJob) -> dict[str, Any]:
        """What its downloads that did not finish left, removed by itself."""
        answer = self._call("discard", asked, door)
        gone = answer if isinstance(answer, dict) else {}
        if not all(_is_count(gone.get(key)) for key in ("files", "bytes")):
            takes = "It must return a dict with files and bytes, two whole numbers."
            raise self._answered("discard", answer, takes)
        kept = {"partialsKept": gone["files"], "bytesKept": gone["bytes"]}
        return {"cached": False, "discarded": kept if gone["files"] else None}

    def hub(self, op: str, request: dict[str, Any], job: Job) -> dict[str, Any]:
        """Its ``search`` or its ``inspect``. What a download of an inspected
        model would fetch (``toFetch``), its ``look`` that may ask its hub
        says, of the revision and the variant its ``inspect`` settled on."""
        self.about = dict(request.get("engine") or self.about)
        if not self._answers(op):
            return super().hub(op, request, job)
        asked: dict[str, Any]
        if op == "search":
            asked = {key: request.get(key) for key in ("words", "task", "limit")}
            asked["token"] = request.get("tokenEnv")
            answer = self._call("search", asked, _EngineJob(self, job.host, job.cancel, asked))
        else:
            asked = {**self._asked(request), "prefer_variant": bool(request.get("preferVariant"))}
            answer = self._call("inspect", asked, _EngineJob(self, job.host, job.cancel, asked))
        takes = ""
        try:
            said = json.loads(json.dumps(answer)) if isinstance(answer, dict) else None
            takes = _odd_number(said)
        except (TypeError, ValueError, RecursionError):
            said = None
        if said is None:
            takes = "It must return a dict of texts, numbers, true or false, lists and dicts."
            raise self._answered(op, answer, takes)
        found: dict[str, Any] = said
        takes = takes or (_search_takes(found) if op == "search" else _inspect_takes(found))
        if takes:
            raise self._answered(op, answer, takes)
        if op == "search":
            found["models"] = found["models"][: asked["limit"]]
        refused = (found.get("checks") or {}).get("verdict") == "refused"
        if op == "inspect" and self._answers("look") and self._fetches(asked) and not refused:
            its = {key: found[key] for key in ("revision", "variant") if key in found}
            table = {k: v for k, v in {**asked["table"], **its}.items() if v is not None}
            asked = {**asked, "table": table}
            try:
                it = self._fetch(asked, job, "model", {"partials": None}, dry=True, sizes=True)
                looked = it["found"]
                found["toFetch"] = looked["to_fetch"] or None
            except HostError:
                pass  # its size is not known
        size = len(json.dumps(found))
        if size > ANSWER_CHARS:
            most = f"It is {size:,} characters as JSON, and may be {ANSWER_CHARS:,} at most."
            raise self._answered(op, answer, most)
        return found

    # Its LoRAs --------------------------------------------------------------

    def loras_missing(self, request: dict[str, Any], host: Host) -> bool:
        """Whether a LoRA of a load's is not here. One that has no file yet is
        looked for, beside what else runs in this process: a load waits for
        another's download only where it has a file to fetch itself."""
        if not self._answers("look"):
            return False
        for lora in request.get("loras") or []:
            if self._lora_here(lora):
                continue
            cancel = Request(_this_request(host), "look")
            asked, door = self._asked_of_a_lora(request, lora, host, cancel)
            try:
                found = self._looked(asked, door, "lora", loading=True)
                self._refused(found, asked["name"])
            except HostError as exc:
                if exc.untrusted:
                    # Its process is not used again: said by the load's own
                    # look, when no other load is at work in it.
                    return True
                raise
            if found["why"]:
                return True
            self._loras[_lora_key(lora)] = found["file"] or ""
        return False

    def _asked_of_a_lora(
        self, request: dict[str, Any], lora: dict[str, Any], host: Host, cancel: Request
    ) -> tuple[dict[str, Any], _EngineJob]:
        asked = self._asked({"table": request.get("table"), "asks": request.get("asks"),
                             "tokenEnv": lora.get("tokenEnv")})  # fmt: skip
        asked.update(_lora_asked(lora), what="lora")
        return asked, _EngineJob(self, host, cancel, asked)

    def fetch_loras(self, request: dict[str, Any], job: Job) -> None:
        """The file of each LoRA of a load's, found by the engine's look, and
        fetched first where it is not here and may be."""
        self._find_loras(request, job.host, job.cancel, job)

    def _find_loras(
        self, request: dict[str, Any], host: Host, cancel: Request, job: Job | None = None
    ) -> None:
        """Those with no file yet, or whose file is gone since. A generation,
        which has no ``job``, downloads nothing."""
        if not self._answers("look"):
            return
        for lora in request.get("loras") or []:
            if self._lora_here(lora):
                continue
            asked, door = self._asked_of_a_lora(request, lora, host, cancel)
            found = self._found(asked, door, job, bool(lora.get("download")), "lora")
            self._loras[_lora_key(lora)] = found["file"] or ""

    def _lora_here(self, lora: dict[str, Any]) -> bool:
        file = self._loras.get(_lora_key(lora))
        return file == "" or (file is not None and os.path.isfile(file))

    def _loras_found(self, request: dict[str, Any]) -> list[dict[str, Any]]:
        """The LoRAs of a request, each with its ``file``."""
        found = []
        for lora in request.get("loras") or []:
            file = self._loras.get(_lora_key(lora))
            found.append(_lora_asked({**lora, **({"file": file} if file else {})}))
        return found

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
        self._find_loras(request, model.host, cancel)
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
            "loras": self._loras_found(request),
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
                said_of_it = door._said_of_file(o["port"], o["path"])
                os.replace(o["path"], str(to["path"]))
                written.append({
                    **said_of_it, "port": to.get("port"), "path": to["path"],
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


def _versions_of(packages: list[dict[str, Any]]) -> dict[str, str]:
    """The version of each of an engine's packages that a load imported."""
    said = {}
    for name in (str(package.get("module")) for package in packages):
        version = getattr(sys.modules.get(name), "__version__", None)
        if version is not None:
            said[name] = _start_of(_shown(version), 100)
    return said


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


def _lora_key(lora: dict[str, Any]) -> str:
    return json.dumps([lora.get(name) for name in ("model", "revision", "weightName")])


def _lora_asked(lora: dict[str, Any]) -> dict[str, Any]:
    names = {"name": "name", "model": "model", "revision": "revision", "weightName": "weight_name",
             "file": "file", "weight": "weight"}  # fmt: skip
    return {to: lora[key] for key, to in names.items() if key in lora}


#: The code of the store, beside this file.
LISTED_FILES = os.path.join(_WFPY_FOLDER, "_listed_files.py")


class _ListedFiles:
    """wfpy's store of the files an engine lists, as one process of a run has
    it: ``_listed_files.py`` beside this file, loaded by its path since a host's
    Python has no wfpy (`_own_file`), and what is known of files whose note no
    folder takes (a cache mounted read-only, and a home that cannot be written
    either).

    The host has one, and each worker, made with it, before any thread that
    asks for it; the download process makes its own. No module holds any of
    it, so two loads that start together have the one store and the one set of
    notes, whichever is first. Another process is told of the notes in the
    field ``unwritten`` of a message (`said`), and takes them (`remember`).

    A store that does not load is said to each request that asks for it
    (`store`), and stops no other: most models have no use for it."""

    def __init__(self) -> None:
        self._store: Any = None
        self._refused: HostError | None = None
        try:
            self._store = _own_file("wfpy_listed_files", LISTED_FILES)
        except HostError as exc:
            self._refused = exc.with_traceback(None)
        self._unwritten: dict[str, Any] = {}

    @property
    def store(self) -> Any:
        no = self._refused
        if no is not None:  # made again: many threads may ask
            raise HostError(no.code, no.message, parts=no.parts, where=no.where)
        return self._store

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
        store = self.store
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
        except store.Cancelled:
            raise Cancelled() from None
        except store.Refused as exc:
            raise HostError(exc.code, exc.message, parts=exc.facts) from None


def _own_file(name: str, file: str) -> Any:
    """The module ``name`` of a ``file`` of wfpy's beside this one, loaded by
    its path, from its source. One that is not there, cannot be read or does
    not load is said to the person: a host may be shown less of wfpy's folder
    than wfpy has."""
    loader = _source_loader(importlib.import_module("importlib.machinery"))
    spec = importlib.util.spec_from_file_location(name, file, loader=loader(name, file))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - said, whatever it is
        if __name__ == "__main__":
            traceback.print_exc()  # in the host's log
        raise _own_file_refused(file, exc) from None
    return module


def _trace_a_load(folder: str) -> None:
    """A line for each engine's code this process loads, in the file that
    ``WFPY_ENGINE_TRACE`` names: which engine, and what the process is."""
    trace = os.environ.get("WFPY_ENGINE_TRACE")
    if trace:
        roles = {WORKER_ARG: "worker", DOWNLOAD_ARG: "download"}
        role = roles.get("".join(sys.argv[1:2]), "host") if __name__ == "__main__" else "wfpy"
        said = {"engine": os.path.basename(folder), "process": role, "pid": os.getpid()}
        with open(trace, "a", encoding="utf-8") as lines:
            lines.write(json.dumps(said) + "\n")


def _own_file_refused(
    file: str, exc: Exception, whose: str = "", folder: str = "", again: str = "install wfpy again"
) -> HostError:
    """Why a file of wfpy's, or ``whose`` it is, did not load, then what to
    do."""
    whose = whose or f"wfpy's file {file}"
    folder = folder or f"wfpy's whole folder, {_WFPY_FOLDER}, not _model_host.py alone"
    place = None
    if isinstance(exc, OSError) and exc.filename == file:
        gone = isinstance(exc, FileNotFoundError)
        said = "is not there" if gone else f"cannot be read: {exc.strerror}"
        fix = (
            f"If this model host is shut in (a container, bwrap), let it see {folder}. "
            f"Otherwise, {again}."
        )
    else:
        place = _place_in(os.path.dirname(file), exc)
        line = f"line {place['line']}: " if place and place["line"] else ""
        words = str(exc.msg) if isinstance(exc, SyntaxError) else _error_words(exc)
        said = f"does not load: {line}{_shown(words, lines=True)}"
        fix = f"{again[0].upper()}{again[1:]}."
    parts = InParts(
        ("reason", f"{whose} {said}."),
        ("", "\n  "),
        ("fix", fix),
        case="wfpy-file", python=_this_python(),
    )  # fmt: skip
    return HostError("engine-missing", parts, where=place)


def _listed_request(
    engine: str, request: dict[str, Any], files: dict[str, Any]
) -> dict[str, Any]:
    """What a load or a pull asks of the download process for the files an
    engine lists: the list, and the variable of the token with the one server
    the engine's data file says it is for. wfpy sends no variable where the
    rule on tokens does not let it go there (``_secret_pairs``)."""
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


def _source_loader(machinery: Any) -> Any:
    """A loader that reads a file's source each time, with no bytecode read or
    written: Python knows bytecode is old by the time and the size of the
    source, and would run the old code after an edit made within the same
    second; and a host's Python would leave a file of its own in wfpy's
    folder, which no uninstall removes."""

    class FromSource(machinery.SourceFileLoader):  # type: ignore[misc]
        def get_code(self, fullname: str) -> Any:
            path = self.get_filename(fullname)
            return self.source_to_code(self.get_data(path), path)

    return FromSource


def _read_from_source(machinery: Any, folder: str) -> Any:
    """Every import of a file under an engine's ``folder`` read from its
    source (`_source_loader`), however it is imported. Returns the loader. A
    library installed in the folder is imported as anywhere."""
    FromSource = _source_loader(machinery)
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


def _cues_in(folder: str) -> Engine:
    """What answers in the host for an engine, by its folder: `Engine`'s calls
    that say "In the host", which the fake engine's test hooks alone have. No
    engine's code is loaded for it."""
    return _FakeCues(folder) if folder == _FAKE_FOLDER else Engine()


def _folder_said(about: dict[str, Any]) -> str:
    """The folder of the engine a request names: whole, or from the folder that
    holds this wfpy, for one that is installed beside it
    (`_engines._beside_wfpy`). A host that is shown them at another path has
    its own."""
    folder = about.get("folder")
    if not isinstance(folder, str) or not folder or os.pardir in folder.split(os.sep):
        raise HostError("bad-request", f"the engine's folder {folder!r} is no path of a folder")
    return os.path.join(os.path.dirname(_WFPY_FOLDER), folder)


def _engine_of(said: Any) -> Engine:
    """The host's side of the engine a request names, by what wfpy says of
    it, which is of the request's model (its files), so two models of one
    folder share nothing here."""
    about = said if isinstance(said, dict) else {}
    return WorkerEngine(str(about.get("name")), _folder_said(about), about)


# ── The host ─────────────────────────────────────────────────────────────


def _scratch_of_the_host() -> str:
    """The path of a folder no one has, in the temporary folder; "" where
    there is none that can be written to."""
    import tempfile

    try:
        above = os.path.abspath(tempfile.gettempdir())
    except OSError:
        return ""
    return os.path.join(above, SCRATCH_NAME + os.urandom(8).hex())


class Host:
    def __init__(self, out: IO[str]) -> None:
        self._out = out
        self.listed_files = _ListedFiles()
        self._write_lock = threading.Lock()
        self._guard = threading.Lock()
        #: What the host's processes work in (``job.scratch``), which wfpy
        #: removes where the host was killed: it is in the ``hello``.
        self.scratch = _scratch_of_the_host()
        self._places = 0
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
        #: How far the download is of the load that holds that lock.
        self._downloads: dict[str, dict[str, Any]] = {}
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
        self._starting: dict[str, threading.Lock] = {}
        #: A CUDA context of a worker of the host, as last measured, and how.
        self._context_mb: int | None = None
        self._context_from = ""
        #: One estimate at a time, and what its workers read of the device.
        self._estimating = threading.Lock()
        self._estimate_lock = threading.Lock()
        self._estimate_box: dict[str, Any] | None = None

    # Workers ------------------------------------------------------------

    def scratch_place(self) -> str:
        """Where a new process of the host's may work (``job.scratch``): a
        folder of its own in the host's, neither of them made until an engine
        asks; "" where there is no temporary folder."""
        with self._guard:
            self._places += 1
            return self.scratch and os.path.join(self.scratch, str(self._places))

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

    def worker_for(
        self, key: str, engine: WorkerEngine, label: str, job: Job | None, looks: bool = False
    ) -> _Worker:
        """The worker of model ``key``, started if it has none: two agents
        that name one model share it, and its model. ``looks``: it is asked
        only whether the model is here."""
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
            cancel = job.cancel if job is not None else None
            worker = _Worker(self, key, engine, label, cancel, looks)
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
                request = dict(ask.get("request") or {})
                if request.get("fetch"):
                    request["scratch"] = self.scratch_place()
                try:
                    found = _run_download(
                        request,
                        job,
                        partials,
                        worker,
                        keep=str(ask.get("keep") or ""),
                    )
                finally:
                    job.download_s += time.monotonic() - began
                said = {"found": found} if found else {}
                return {"ok": True, **said, **self.listed_files.said()}
            raise HostError("bad-request", f"no ask {kind!r}")
        except Cancelled:
            return {"ok": False, "code": "cancelled"}
        except HostError as exc:
            return {"ok": False, **exc.in_reply()}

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
                result = {"answer": self.hub(op, rid, message)}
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
            rid, python=version, pid=os.getpid(), protocol=PROTOCOL, executable=sys.executable,
            scratch=self.scratch,
        )  # fmt: skip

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
            # its LoRAs has no file yet (its look is asked, and it may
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
            job.heard = functools.partial(self._note_download, key)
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
                    of_loras = Job(self, request, message)
                    of_loras.heard = job.heard
                    engine.fetch_loras(message, of_loras)
            except HostError as exc:
                if exc.untrusted:
                    self._not_used_again(key)
                raise
            finally:
                self._downloads.pop(key, None)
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

    def _note_download(self, key: str, event: str, fields: dict[str, Any]) -> None:
        """What a load of ``key`` says of its download, by its last event."""
        if event == "downloading":
            of_its_own = ("cache", "partials", "keep")
            self._downloads[key] = {k: v for k, v in fields.items() if k not in of_its_own}
        elif event == "downloaded":
            self._downloads.pop(key, None)

    def _acquire_load_lock(self, job: Job, key: str, lock: Any) -> None:
        """Take the load lock of ``key``, saying what the load waits for:
        ``loading`` once the load starts, or once it joins another load of
        the model that has started (wfpy's ``load_timeout_s`` counts from
        there); ``waiting`` for room while that other load waits for room
        (``wait_timeout_s``), so that no load's own limit is spent on
        another's wait; nor on another's download, whose events it has too
        (``joined``), so that it is bounded as that download is, by its
        progress."""
        said = ""
        download: dict[str, Any] | None = None
        while not lock.acquire(timeout=0 if not said else _POLL_S):
            with self._guard:
                ahead = next((w for w in self._queue if w.key == key), None)
            its = self._downloads.get(key)
            if download is not None and its is None:
                # First: what it waits for now is the last event wfpy has.
                job.send("downloaded", joined=True)
                download = None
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
            if its is not None and its is not download:
                job.send("downloading", **its, joined=True)
                download = its
            if job.cancel.cancelled.is_set():
                raise Cancelled()
        if download is not None:
            job.send("downloaded", joined=True)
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
            offload = str((model.get("table") or {}).get("offload") or "none")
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
                # One that names no device has read none (an engine without
                # PyTorch): the next worker is asked.
                if said.get("device"):
                    box["figures"], box["device"] = None, str(said["device"])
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
        """``search`` and ``inspect``: a question to an engine, in a worker
        of its own (the hub's library and diffusers are an engine's), which a
        cancel kills."""
        engine = _engine_of(message.get("engine"))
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
            if loaded.untrusted and not loaded.released:
                self._release_untrusted(loaded, loaded.untrusted)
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
                        exc.code, exc.message, lora=exc.lora, where=exc.where,
                        engine_code=exc.engine_code, parts=exc.parts,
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
            self._release_once_idle(loaded)

    def _not_used_again(self, key: str) -> None:
        """An engine's look for a LoRA of the loaded model ``key`` raised what
        is no refusal: the model's process is not used again, but a generation
        that runs in it, another agent's, ends first."""
        with self._guard:
            loaded = self._loaded.get(key)
        if loaded is not None:
            loaded.untrusted = "after an error of its engine in the look for a LoRA"
            self._release_once_idle(loaded)

    def _release_once_idle(self, loaded: Loaded) -> None:
        """Release a model that is not to be used again, if nothing generates
        with it: else the end of that generation does (its call comes after it
        gave the lock back, and the mark was set before this one asked for it)."""
        if loaded.untrusted and loaded.call_lock.acquire(blocking=False):
            try:
                if not loaded.released:
                    self._release_untrusted(loaded, loaded.untrusted)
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

    def _release_untrusted(
        self, loaded: Loaded, why: str = "after an error of the generation before it"
    ) -> None:
        """Release a model whose pipeline raised, under its lock (the reply's
        error says ``released``). wfpy does not call such a pipeline again: an
        error inside it can leave it in a state the next call fails in (SDXL's
        VAE left in float32 by an error in the decode it was upcast for), and
        its tensors on the device. The next firing loads the model again."""
        self._forget(loaded, why)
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
    if sys.argv[1:2] == [END_DOWNLOAD_ARG]:
        pid, *places, scratch = sys.argv[2:]
        _end_download_main(
            int(pid), *map(PartialFiles, places[::2], places[1::2]), scratch=scratch
        )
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
    _AT_END.append(lambda: shutil.rmtree(host.scratch, ignore_errors=True))
    # Last: a wfpy that was killed ends no process of the host's group.
    _AT_END.append(_end_the_group)
    try:
        host.serve(sys.stdin.buffer)
    finally:
        _end_downloads()
        host.release_all()
        shutil.rmtree(host.scratch, ignore_errors=True)
        _remove_links()
        try:
            out.flush()
        except (OSError, ValueError):
            pass  # a word for a wfpy that was gone is still in it
        _end_the_group()
    # Not a return: a generation still running on a thread must not keep the
    # process, whose wfpy has gone.
    os._exit(0)


if __name__ == "__main__":
    main()
