"""wfpy's side of a model host (``_model_host.py``): starting, asking, ending.

A model host is the first process wfpy keeps alive between firings: an ACP
agent's process ends with each firing, and an MCP connection with each call.
Its lifecycle is therefore its own, and lives here:

- a host is started at the first firing that needs it (``HostRegistry.
  host_for``), never when a plan is built, and one per ``[hosts.<name>]``
  table (interpreter, device, environment) per wfpy process, shared by every
  run in the process;
- ``run()`` counts the runs in progress (``run_started``, ``run_finished``);
  when the count returns to zero every host is closed. A process may run
  several workflows at once, hence a count and not a flag. A host started
  outside any ``run()`` (a plan executed directly) is closed at exit;
- a host that is being closed is never handed out again: a firing that needs
  its table waits for it to end and starts another, so two hosts of one table
  never hold a model at once. A host whose process has exited holds no model,
  and is replaced at once. A run interrupted while it waits, for a close or
  for another run's start of the table, stops waiting and starts no host;
- a run that is interrupted (Ctrl-C) cancels the requests it has in flight,
  and no other run's, before its executor waits for its firings
  (``Generations``). A Ctrl-C raised in the firing's own wait (a firing in a
  control body runs on the scheduler's thread) does the same;
- a host that dies fails every request in flight with ``ModelHostDied`` and
  the end of its stderr; the next firing that needs one starts a new one;
- however a host ends (closed, killed or dead), its pipes are closed and its
  reader threads end, and the registry forgets it: the registry holds the
  running hosts only.

Every wait on a host is bounded. A firing's own limit, its ``timeout_ms``,
counts every wait but two, which have limits of their own (docs/proposals/
generation-agents.md, Timeouts and cancel): the load, from the host's
``loading`` event, bounded by the table's ``load_timeout_s``, and the wait for
the model and the device, from its ``waiting`` event, bounded by
``wait_timeout_s``. At ``timeout_ms`` a generation is cancelled, and the
firing waits at most ``cancel_grace_s`` more for the host to end it, a write
included, after which the host is killed.

The main thread waits here too (a firing in a control body, ``wfpy models
pull``, a run's close of its hosts), and a Ctrl-C raises KeyboardInterrupt
between any two of its instructions. No wait of this module sleeps in a
``threading.Condition`` or ``threading.Event``, and no lock of it is left
held, wherever CPython raises the interrupt (``_Guard``, ``_Wakers``,
``_Latch``, ``_Claim``). The standard library's own locks, in ``Popen.wait`` as a host
is reaped and in ``logging``, are not this module's to change.

On POSIX a host is killed with its process group, the helpers its engine
started included. A group is signalled only while its leader, the host, has
not been reaped: a reaped process id can be another process's by then. wfpy
therefore waits for a host's exit without reaping it (``os.waitid`` with
``WNOWAIT``), signals the group, then reaps. Where ``os.waitid`` is missing
(macOS before Python 3.13), the exit is seen by reaping it, and the group of
a host that exited by itself is not signalled: its helpers are left to end
with their pipes.

A model's download runs in a process of the host's group, and the Hugging
Face hub never takes up a partial file (``*.incomplete``) that a killed
download leaves. On Linux and macOS the group is therefore stopped first
(SIGSTOP), the partial files its processes have open are read from ``/proc``
(on macOS from libproc, ``_model_host._darwin_open_files``), the group is
killed, and those files are removed (``_end_group``), whichever way wfpy
kills the host: a Ctrl-C while a download is being stopped, a host past
``cancel_grace_s`` or past the 10 s of a close, or one that died. A file is
removed only if it is in a Hugging Face cache that the host named for a
download (its ``downloading`` event), and only if its path still names the
file the process has open (the same device and inode): a process of the
group can hold open any file, and in a sandbox with a mount namespace of its
own, the path ``/proc`` gives can name another file in wfpy's.

A host's exit is read with ``os.waitid(WEXITED | WNOHANG | WNOWAIT)``, and
only an exit, a kill or a core dump counts as one (``_exit_status``): macOS
answers that call for a stopped child too, with ``CLD_STOPPED``.
"""

from __future__ import annotations

import _thread
import atexit
import collections
import dataclasses
import errno
import functools
import json
import logging
import os
import re
import select
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from pathlib import Path
from typing import IO, Any, Callable, Collection, Iterator

from wfpy._agent_text import HostText, secret_values
from wfpy._failure_fields import parts_read
from wfpy._stdio_runtime import LINE_WAIT_S, say_at_a_stop, within

logger = logging.getLogger("wfpy.model_host")

#: The host program, run by its path (``<python> -I <HOST_FILE>``).
HOST_FILE = Path(__file__).with_name("_model_host.py")
PROTOCOL = 1
#: The variable that gives the host wfpy's process id: the host ends when that
#: process is gone, also when it was gone before the host could see its parent.
PARENT_ENV = "WFPY_MODEL_HOST_PARENT"
#: The variable that gives the host wfpy's pid namespace (``_pid_namespace``),
#: empty where wfpy has none: a process id means something to the host only
#: in the same namespace, which a sandbox that unshares pids leaves.
PID_NS_ENV = "WFPY_MODEL_HOST_PID_NS"
#: How long a new host has to answer ``hello``.
HELLO_TIMEOUT_S = 60.0
#: How long ``close`` waits for a host to exit once its stdin is closed, and
#: how long ending a host waits for its reader threads.
CLOSE_WAIT_S = 10.0
#: How often a reader looks up from its pipe: the longest the death of a host
#: takes to be seen when a process the host started still holds the pipe.
READ_POLL_S = 0.25
#: A host's stderr as kept for the message of a failure: its last lines, each
#: cut to its start and its end, so that a library that writes megabytes with
#: no newline costs neither memory nor a message nobody can read.
STDERR_TAIL = 50
STDERR_LINE_BYTES = 1000
#: A protocol line longer than this is no reply wfpy can read: it is dropped,
#: and the request its start names fails. The host keeps its own lines far
#: below it (``_model_host.MAX_LINE_BYTES``).
STDOUT_LINE_BYTES = 1 << 20
#: How long a cancel may take to be written: past it the host reads nothing.
CANCEL_WRITE_S = 5.0
#: The time ``wfpy models search`` and ``inspect`` wait for their answer,
#: the start of the question's process (its libraries imported) and the
#: hub's answers included; past it the question is cancelled, its process
#: killed.
HUB_ANSWER_S = 180.0
#: PyTorch's variables that force ``torch.load`` to read weights only, and
#: not to; with both set it refuses every load.
WEIGHTS_ONLY_ENV = ("TORCH_FORCE_WEIGHTS_ONLY_LOAD", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD")
_CHUNK = 65536
#: How long the last lines of a host's log are waited for (``log_tail``).
LOG_READ_S = 2.0
#: The most of a host's log read once the host has ended: a pipe holds 64 KiB,
#: and 1 MiB at the most a person may give one on Linux.
_LEFT_IN_THE_PIPE = 1 << 20
#: What stands for the middle of a line too long to keep.
_CUT = b" [cut] "
#: The start of a reply: the host writes the id first.
_REPLY_HEAD = re.compile(rb'\{"id":\s*(-?\d+),\s*"ok":')
#: Whether a child's exit can be waited for without reaping it.
_WAIT_WITHOUT_REAP = os.name == "posix" and hasattr(os, "waitid") and hasattr(os, "WNOWAIT")
#: How often a wait that has no event of its own for an interrupt (a lock,
#: another run's close) looks at whether the run was interrupted, and how
#: long every wait of this module sleeps at a time (``_Wakers.wait_for``): on
#: a free-threaded Python, a SIGINT that reaches the main thread just before
#: it sleeps does not wake it, and is raised only once the sleep ends.
_INTERRUPT_POLL_S = 0.1


def _pid_namespace() -> str | None:
    """This process's pid namespace, as the device and inode of
    ``/proc/self/ns/pid`` (two processes are in one namespace when both are
    equal); None where there is none to read. ``_model_host`` has its own
    copy: it imports nothing of wfpy."""
    try:
        info = os.stat("/proc/self/ns/pid")
    except OSError:
        return None
    return f"{info.st_dev}:{info.st_ino}"


def engine_code_said(code: Any) -> str:
    """What ``wfpy engines check`` and ``wfpy run --verbose`` say of a code of
    an engine's that wfpy does not have (``engineCode`` in a host's reply);
    "" where it gave none."""
    return f"The engine gave the code '{code}', which wfpy does not have." if code else ""


class ModelHostError(RuntimeError):
    """A host answered a request with an error (``_model_host.ERROR_CODES``).
    ``lora`` names the LoRA of ``options["loras"]`` an error is of (a LoRA
    not in the cache, or one that does not fit the model), when it is.
    ``where`` says the line of an engine's code that failed, when one did:
    ``file`` (in the engine's folder), ``line`` and ``function``.
    ``released``: the host unloaded the model for it, and the next firing
    loads it again. ``engine_code``: the code an engine gave that wfpy does
    not have, a mistake for whoever writes the engine, which the message
    leaves out (`code_said`). ``parts``: the fields the host made of the
    pieces of its message (`_model_host.InParts`), which a firing's failure
    says in ``failure`` (`_failure_fields`). ``looked``: its engine's own look
    said it at a load, that the model is not here or what it refuses."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        lora: str | None = None,
        where: dict[str, Any] | None = None,
        released: bool = False,
        engine_code: str | None = None,
        parts: dict[str, Any] | None = None,
        looked: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.lora = lora
        self.where = where
        self.released = released
        self.engine_code = engine_code
        self.parts = parts or {}
        self.looked = looked

    def code_said(self) -> str:
        return engine_code_said(self.engine_code)


class ModelHostDied(RuntimeError):
    """The host's process ended while a request was in flight."""


class ModelHostTimeout(TimeoutError):
    """A load, a wait, a write or a generation took longer than its limit.
    ``parts``: the fields its message was made of, as `ModelHostError`'s."""

    def __init__(self, message: str, parts: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.parts = parts or {}


class ModelHostStartError(RuntimeError):
    """The host's interpreter could not be started, or ended before ``hello``."""


class ModelHostInterrupted(RuntimeError):
    """The run was interrupted while the request was in flight."""


@dataclasses.dataclass(frozen=True)
class HostSpec:
    """What makes two hosts different: one process per spec per wfpy process."""

    name: str
    python: str
    device: str = "auto"
    env: tuple[tuple[str, str], ...] = ()
    max_concurrent: int = 1
    #: A load's own time: the time it spends downloading is not counted.
    load_timeout_s: float = 900.0
    #: A download is stopped when nothing of it has moved for that long
    #: (`_PROGRESS`), never for its length.
    download_stall_s: float = 300.0
    cancel_grace_s: float = 30.0
    wait_timeout_s: float = 3600.0
    #: The diffusers engine's: PyTorch's CPU threads, and a load's memory budget.
    threads: int | None = None
    memory_mb: float | None = None
    headroom_mb: float = 2048.0
    #: Where ``python`` was given, for the message of a host that cannot start.
    python_source: str = dataclasses.field(default="", compare=False)
    #: The file that set each limit, for the message of a wait past it, and
    #: each memory setting, for the line of a generation past it.
    limits_where: tuple[tuple[str, str], ...] = dataclasses.field(default=(), compare=False)

    def limit(self, key: str) -> str:
        """``key = value s of host 'name'``, and the file that set it, or that
        it is wfpy's default."""
        return f"{key} = {getattr(self, key):g} s of host '{self.name}'{self.source(key)}"

    def source(self, key: str) -> str:
        """``, set in <file>`` for a setting a connectors file set,
        ``, wfpy's default`` for one at its default, else nothing."""
        where = dict(self.limits_where).get(key)
        if where:
            return f", set in {where}"
        if getattr(self, key) == HostSpec.__dataclass_fields__[key].default:
            return ", wfpy's default"
        return ""


class _Guard(_thread.RLock):  # type: ignore[misc]  # final in typeshed alone
    """The lock of this module, taken by ``with`` alone, never while a thread
    waits, and never twice by one thread.

    From Python 3.14 a ``with`` calls ``__enter__`` as a call of its own,
    and CPython handles a pending signal as that call returns, before the
    ``with`` has begun: with a ``threading.Lock``, a Ctrl-C there leaves the
    lock held, the ``with``'s exit never runs, and the host's reader blocks
    for ever at its next mark (2,264 of 5,000 interrupts of a loop of
    ``with lock:`` on 3.14.4). Before 3.14 the lock was taken in the
    instruction that begins the ``with``, which also opens its protected
    block: on 3.10, where a call of a Python ``__enter__`` is a call of the
    interpreter's own, it still returns inside that one instruction. Here
    ``__enter__`` is Python: a signal is handled as it begins, before the
    lock is taken, and after the acquire, inside its ``try``, which gives
    the lock back. From 3.11 a call from Python to Python runs in the
    caller's loop and has no check as it returns. A frame evaluator of PEP
    523 (some debuggers and profilers install one) makes that return a
    return from C again, which reopens the window on 3.14. ``__exit__`` is
    the C lock's own release, which an interrupt does not cut; an ``RLock``
    knows its owner, so the release of a lock the thread does not hold
    raises rather than releasing another thread's."""

    def __enter__(self, blocking: bool = True, timeout: float = -1) -> bool:
        try:
            return self.acquire(blocking, timeout)
        except BaseException:
            try:
                self.release()
            except RuntimeError:  # interrupted in the acquire: not taken
                pass
            raise


class _Wakers:
    """The threads that wait for a state another thread changes, each on a
    lock of its own: the waits of this module that the main thread can be
    in, which a Ctrl-C interrupts.

    A ``KeyboardInterrupt`` is raised between any two instructions of the
    main thread. Raised in ``threading.Condition.wait`` after it has given
    its lock up and before it takes it back, it makes the ``with`` around the
    wait release a lock it does not hold, and ``RuntimeError: cannot release
    un-acquired lock`` replaces the interrupt; raised just after
    ``Condition.__enter__`` took the lock, it leaves the lock held, and the
    reader that marks the request next blocks for ever. ``threading.Event``
    waits on such a ``Condition``. Here no lock that another thread takes
    is held while a thread waits: the waiter holds a lock of its own, made
    for the wait, sleeps in ``acquire(True, timeout)`` on it, and reads the
    state bare; the thread that changes the state releases every waiter's
    lock (``wake``). A lock of the waiter's own that an interrupt leaves
    either way is dropped with the wait, and a wake that an interrupt loses
    costs nothing: the state is read again.

    Not ``queue.SimpleQueue.get(timeout=...)``, which a first version used:
    on CPython up to 3.12, under SIGINTs from another process, the first
    ``get`` of a new queue with a timeout of 10 µs was found blocked for
    minutes, in this module and in a loop that did nothing else (1 to 2 of
    20,000 interrupts on each of 3.10, 3.11 and 3.12, none on 3.13 and
    3.14). A lock's ``acquire`` with a timeout was not, in the same runs."""

    def __init__(self) -> None:
        self._waiters: list[_thread.LockType] = []

    def wake(self) -> None:
        """Wake every waiter, after the state it waits on has changed."""
        for waiter in list(self._waiters):
            try:
                waiter.release()
            except RuntimeError:  # woken already, and not yet asleep again
                pass

    def wait_for(self, ready: Callable[[], bool], timeout: float | None) -> bool:
        """Whether ``ready`` holds, at once or within ``timeout`` (None: no
        limit). Sleeps ``_INTERRUPT_POLL_S`` at a time."""
        deadline = None if timeout is None else time.monotonic() + timeout
        # Taken at once (it is new): a wake releases it, and the sleep, which
        # takes it again, ends.
        waiter = _thread.allocate_lock()
        waiter.acquire()
        try:
            # Before the state is read: a change after the read wakes it.
            self._waiters.append(waiter)
            while not ready():
                left = _INTERRUPT_POLL_S
                if deadline is not None:
                    left = min(left, deadline - time.monotonic())
                    if left <= 0:
                        return False
                waiter.acquire(True, left)
            return True
        finally:
            try:
                self._waiters.remove(waiter)
            except ValueError:  # interrupted before it was added
                pass


class _Latch:
    """``threading.Event``'s set, is_set and wait, waited on as ``_Wakers``
    waits, and set under a ``_Guard``."""

    def __init__(self) -> None:
        self._lock = _Guard()
        self._set = False
        self._wakers = _Wakers()

    def set(self) -> None:
        with self._lock:
            self._set = True
        self._wakers.wake()

    def is_set(self) -> bool:
        return self._set

    def wait(self, timeout: float | None = None) -> bool:
        return self._wakers.wait_for(self.is_set, timeout)


class _Claim:
    """A lock held across a span that a ``finally`` ends, on a thread that a
    Ctrl-C interrupts. ``threading.Lock.acquire`` returns True and the
    interrupt is raised before the caller has stored it: the caller cannot
    tell that it holds the lock, which nobody releases then. Here the holder
    is a token the caller made before it asked, inside its ``try``, and its
    ``finally`` gives back what that token holds, wherever the interrupt
    landed: ``held.pop(token, False)``, written in the ``finally`` itself,
    one call into C, which an interrupt does not cut (a method of Python
    can be interrupted as it begins, the lock still held), then ``wake``.
    A token that holds nothing gives back nothing."""

    def __init__(self) -> None:
        self._lock = _Guard()
        #: The token that holds the claim, its one key.
        self.held: dict[object, bool] = {}
        self._wakers = _Wakers()

    def acquire(self, token: object, timeout: float | None) -> bool:
        """Whether ``token`` holds the claim, taken within ``timeout``."""

        def take() -> bool:
            with self._lock:
                if not self.held:
                    self.held[token] = True
                return token in self.held

        return self._wakers.wait_for(take, timeout)

    def wake(self) -> None:
        """Wake the waiters, after ``held.pop``: one that is not woken (an
        interrupt between the two) sees it within ``_INTERRUPT_POLL_S``."""
        self._wakers.wake()

    def locked(self) -> bool:
        return bool(self.held)


#: What of a ``downloading`` event says that the download moves: the bytes
#: the host finds on disk under the repository's blobs (every hub: the host
#: measures them itself), the bytes received from the server and the bytes
#: written (where the hub says them), the files done, and the bytes of
#: continued files held to their hash (wfpy's own check, during which no
#: byte arrives). The download moves when one of them is greater than at the
#: event before (`_moved`); one whose figures only stay or fall for
#: ``download_stall_s`` is stopped. A fall is no progress: a partial file
#: removed. A rise below an earlier high is: a file fetched again from its
#: start writes its bytes again (on a hub that says no bytes received, the
#: disk's are all there is), and the bytes received only grow.
_PROGRESS = ("bytes", "bytesReceived", "bytesDone", "filesDone", "bytesChecked")


def _moved(before: tuple[Any, ...], now: tuple[Any, ...]) -> bool:
    """Whether a figure of ``now`` is greater than the same of ``before``
    (`_PROGRESS`); a figure an event does not give is no progress."""
    return any(
        (isinstance(new, (int, float)) and isinstance(old, (int, float)) and new > old)
        or (isinstance(new, (int, float)) and new > 0 and old is None)
        for old, new in zip(before, now)
    )


class _Pending:
    """A request in flight: its events, its reply, and who waits on them."""

    def __init__(self, on_event: Callable[[dict[str, Any]], None] | None) -> None:
        self.on_event = on_event
        #: Taken by ``mark`` alone, never while a thread waits (``_Wakers``).
        self.lock = _Guard()
        self.wakers = _Wakers()
        self.events: set[str] = set()
        #: The last event: a load that waits for room says ``waiting``, and
        #: ``loading`` again once it has the room.
        self.last = ""
        self.done = False
        self.interrupted = False
        #: Its line is written, or being written: the host has it, or will
        #: have it, and a cancel is what ends it. False while not a byte of it
        #: is written: then a cancel would wait for a request the host never
        #: got.
        self.sent = False
        self.reply: dict[str, Any] | None = None
        self.error: BaseException | None = None
        #: The files an engine's look named, said before its reply (``restsOn``
        #: of the `looked` events): they need more room than a line may have.
        self.rests_on: list[str] = []
        #: A download of it is under way: a ``downloading`` event came, and
        #: no ``downloaded`` after it (a load can download its model, then
        #: each LoRA it names).
        self.downloading = False
        #: What the last ``downloading`` event said of its progress
        #: (`_PROGRESS`), and when it last changed, or the download began.
        self.progress: tuple[Any, ...] = ()
        self.moved_at = 0.0
        #: What it waited for by that event, and the file: ``saving`` (the
        #: disk) or ``waiting`` (another wfpy). Said by `_stalled`; neither
        #: is progress, or a disk that hangs would be waited for for ever. Or
        #: ``checking``, in a check of files placed by hand, which only reads,
        #: and ``another-checks`` where another wfpy reads the file. Whether it
        #: is such a check is last.
        self.held_up: tuple[str, str, bool] | None = None
        #: The engine that makes the download itself, by the same event.
        self.engine = ""
        #: The unfinished files that its download left when it was stopped, as
        #: the message of its failure ends with them (`_and_left`).
        self.left = ""

    def mark(
        self,
        *,
        event: str = "",
        done: bool = False,
        interrupted: bool = False,
        progress: tuple[Any, ...] = (),
        held_up: tuple[str, str, bool] | None = None,
        dry: bool = False,
        engine: str = "",
    ) -> None:
        with self.lock:
            if event == "downloading" and not dry:
                self.held_up, self.engine = held_up, engine
                if not self.downloading or _moved(self.progress, progress):
                    self.moved_at = time.monotonic()
                self.progress = progress
                self.downloading = True
            elif event == "downloaded":
                self.downloading = False
            if event:
                self.events.add(event)
                self.last = event
            if done:
                self.done = True
            if interrupted:
                self.interrupted = True
        self.wakers.wake()

    def answered(self) -> bool:
        return self.done or bool(self.events)


class ModelHost:
    """One host process and the requests in flight on it."""

    #: A request that may download was sent: the host's group may hold a
    #: download, whose partial files its end removes (``_end_group``).
    _may_download = False
    #: When the end of the host's group is over, once it has begun.
    _group_end: float | None = None
    #: The folders the host named for its downloads, each with the pattern
    #: of a download's partial files there (the ``cache`` and ``partials`` of
    #: a ``downloading`` event): the only files the end of its group removes.
    #: Replaced, never changed in place, so that the end reads it without a
    #: lock.
    _download_caches: frozenset[tuple[str, str]] = frozenset()
    #: The folder its engines work in, as its ``hello`` says it: removed once
    #: the host has ended, which it does itself unless it was killed.
    _scratch = ""

    def __init__(self, spec: HostSpec, on_end: Callable[[ModelHost], None] | None = None) -> None:
        self.spec = spec
        self.pid: int | None = None
        self.python_version = ""
        self._on_end = on_end
        self._proc: subprocess.Popen[bytes] | None = None
        #: Held by one writer at a time: a ``_Claim``, for the main thread
        #: writes too, and an interrupt must not leave it held.
        self._write_lock = _Claim()
        self._guard = _Guard()
        #: Held to signal the host's group and to reap the host: no signal
        #: after the reap, whose process id may be another process's by then.
        self._reap_lock = _Guard()
        #: Its processes that were killed and that the disk has not let go.
        self._held: set[int] = set()
        self._pending: dict[int, _Pending] = {}
        self._next_id = 0
        self._dead: ModelHostDied | None = None
        # Latches, not threading.Event: the main thread sets and waits on
        # them, and an Event's lock can be left held by an interrupt there.
        self._stopping = _Latch()
        #: Being closed or killed: never handed out again.
        self._closing = _Latch()
        self._finished = False
        #: ``_finish`` has run: the host has ended, its readers with it.
        self._ended_event = _Latch()
        self._stderr_tail: collections.deque[str] = collections.deque(maxlen=STDERR_TAIL)
        #: The environment the host was given, the variables the requests
        #: named for a token, and the door each text of the host goes through:
        #: its log and its errors may quote a value of either.
        self._env: dict[str, str] = {}
        #: The temporary folders its processes may make (``LINKS_ENV``).
        self._links: list[str] = []
        self._token_names: frozenset[str] = frozenset()
        self._text = HostText()
        #: How many times the log's reader found nothing more to read.
        self._log_idle = 0
        self._readers: list[threading.Thread] = []
        # Every event the host sent, counted by kind: tests wait on these, the
        # protocol's own order, rather than on a sleep being long enough.
        self._events = _Guard()
        self._event_wakers = _Wakers()
        self.event_counts: collections.Counter[str] = collections.Counter()

    # Starting and ending ------------------------------------------------

    def start(self, generations: Generations | None = None) -> None:
        """Start the process and say hello. A run interrupted meanwhile
        (``generations``) stops the start at once and kills the process."""
        from wfpy._listed_files import LINKS_ENV, temporary_folders

        env = dict(os.environ)
        env.update(dict(self.spec.env))
        # A Hugging Face token found on the machine is never sent by default.
        env.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
        env.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
        # PyTorch reads a pickled file as data and runs no code of it, in every
        # model's process, whatever an engine's library asks. Whoever sets one
        # of the two in the host's table has what they set.
        if not any(key in dict(self.spec.env) for key in WEIGHTS_ONLY_ENV):
            env[WEIGHTS_ONLY_ENV[0]] = "1"
            env.pop(WEIGHTS_ONLY_ENV[1], None)
        # Not the table's to change: the host ends when this process is gone,
        # when it can tell that this process id is one of its own namespace.
        env[PARENT_ENV] = str(os.getpid())
        env[PID_NS_ENV] = _pid_namespace() or ""
        # Named here, so that wfpy finds it again after a kill of the host.
        self._links = temporary_folders(env, f"wfpy-links-{os.urandom(8).hex()}")
        env[LINKS_ENV] = os.pathsep.join(self._links)
        self._env = env
        self._hide_the_tokens_of({})
        kwargs: dict[str, Any] = {}
        if os.name == "posix":
            # Its own session: the Ctrl-C a terminal sends to wfpy does not
            # reach the host in the middle of a step; wfpy cancels the run's
            # generations itself. Its own process group too, which a kill
            # ends with every helper the engine started.
            kwargs["start_new_session"] = True
        else:  # pragma: no cover - Windows is not tested
            kwargs["creationflags"] = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        where = self.spec.python_source or "the host's interpreter"
        try:
            self._proc = subprocess.Popen(
                [self.spec.python, "-I", str(HOST_FILE)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                env=env,
                **kwargs,
            )
        except OSError as exc:
            raise ModelHostStartError(
                f"model host '{self.spec.name}' cannot start {self.spec.python!r}, given by "
                f"{where}: {exc.strerror or exc}"
            ) from exc
        self.pid = self._proc.pid
        if os.name == "posix" and self._proc.stdin is not None:
            # Writes wait on poll() with a limit: a host that stops reading
            # cannot hold a firing, or close(), for longer than that.
            os.set_blocking(self._proc.stdin.fileno(), False)
        # The log's first: the other ends a host that is gone already, and says
        # its last lines (`_ended`).
        for stream, on_line, limit, kind in (
            (self._proc.stderr, self._on_stderr, STDERR_LINE_BYTES, "stderr"),
            (self._proc.stdout, self._on_stdout, STDOUT_LINE_BYTES, "stdout"),
        ):
            assert stream is not None
            reader = threading.Thread(
                target=self._read,
                args=(stream, on_line, limit, kind == "stdout"),
                name=f"wfpy-model-host-{self.spec.name}-{kind}",
                daemon=True,
            )
            reader.start()
            self._readers.append(reader)
        try:
            hello = self._hello(generations)
        except ModelHostDied as exc:
            self.kill()
            raise ModelHostStartError(
                f"model host '{self.spec.name}' ran {self.spec.python!r}, given by {where}, "
                f"and it ended before it answered: {exc}"
            ) from exc
        except BaseException:
            self.kill()
            raise
        self.python_version = str(hello.get("python") or "")
        self._scratch = str(hello.get("scratch") or "")

    def _hide_the_tokens_of(self, request: dict[str, Any]) -> None:
        """Have what the host says from now on hold no value of the variables
        that ``request`` names for a token (``tokenEnv``, a LoRA's too), nor of
        those whose name says they are secrets."""
        asks = [request, *(request.get("loras") or [])]
        named = {str(a["tokenEnv"]) for a in asks if isinstance(a, dict) and a.get("tokenEnv")}
        if request and named <= self._token_names:
            return
        self._token_names |= named
        # PWD is no password: the folder wfpy runs in, which errors name.
        env = {name: value for name, value in self._env.items() if name != "PWD"}
        given = {name: env[name].strip() for name in self._token_names if name in env}
        self._text = HostText(secret_values(env, given))

    def _hello(self, generations: Generations | None) -> dict[str, Any]:
        limit = f"HELLO_TIMEOUT_S = {HELLO_TIMEOUT_S:g} s"
        rid = self.register()
        try:
            if generations is not None:
                # A run interrupted already marks the request at once, and the
                # wait below returns at once: the hello, a short line into an
                # empty pipe, costs nothing to send.
                generations.add(self, rid)
            self.send(
                rid,
                {
                    "op": "hello",
                    "protocol": PROTOCOL,
                    "host": self.spec.name,
                    "device": self.spec.device,
                    "maxConcurrent": self.spec.max_concurrent,
                    "threads": self.spec.threads,
                    "memoryMb": self.spec.memory_mb,
                    "headroomMb": self.spec.headroom_mb,
                    "cancelGraceS": self.spec.cancel_grace_s,
                },
                timeout=HELLO_TIMEOUT_S,
                limit=limit,
            )
            pending = self.wait_until(rid, lambda p: p.done or p.interrupted, HELLO_TIMEOUT_S)
            if not pending.done:
                if pending.interrupted:
                    raise ModelHostInterrupted(
                        f"the run was interrupted while model host '{self.spec.name}' started"
                    )
                raise ModelHostTimeout(
                    f"model host '{self.spec.name}' did not answer hello within {limit}"
                )
            return self.result(rid)
        finally:
            self.forget(rid)
            if generations is not None:
                generations.remove(self, rid)

    def alive(self) -> bool:
        """Whether the host may be handed a request: running, and not being
        closed or killed."""
        if self._closing.is_set():
            return False
        with self._guard:
            if self._dead is not None:
                return False
        return self.running()

    def running(self) -> bool:
        """Whether the host's process has not exited."""
        return self._proc is not None and not self._exited()

    def begin_closing(self) -> None:
        """From now on the host is not handed out (``HostRegistry``)."""
        self._closing.set()

    def closing(self) -> bool:
        """Whether the host is being closed or killed, or has ended."""
        return self._closing.is_set()

    def wait_ended(
        self, timeout: float = 3 * CLOSE_WAIT_S, generations: Generations | None = None
    ) -> None:
        """Wait for the host to have ended, as its closing bounds it: a close
        waits for the write lock, then for the exit, then for the readers.
        Past ``timeout`` it is killed. A run interrupted meanwhile
        (``generations``) stops waiting at once, and leaves the host to the
        close under way."""
        deadline = time.monotonic() + timeout
        while not self._ended_event.wait(min(_INTERRUPT_POLL_S, timeout)):
            _refuse_if_interrupted(generations, self.spec, "closed")
            if time.monotonic() >= deadline:
                self.kill()
                return

    def close(self, wait_s: float = CLOSE_WAIT_S) -> None:
        """End the host: close its stdin, which it reads as the end, then
        kill it if it has not exited after ``wait_s``."""
        proc = self._proc
        if proc is None:
            return
        self._closing.set()
        # A writer holds the lock for at most its own limit; one that holds it
        # longer is stuck on a host that reads nothing, which a kill ends.
        token = object()
        taken = False
        try:
            taken = self._write_lock.acquire(token, CLOSE_WAIT_S)
            if taken and proc.stdin is not None:
                proc.stdin.close()
        except OSError:
            pass
        finally:
            if self._write_lock.held.pop(token, False):
                self._write_lock.wake()
        if not taken:
            self.kill()
            return
        if not self._wait_exit(wait_s):
            self.kill()
            return
        self._finish()

    def kill(self, by: float | None = None) -> None:
        """Kill the host, and on POSIX every process of its group: an engine's
        helper that held a pipe of the host would keep its reader waiting.
        ``by``: when the caller's own wait ends, and may end this process,
        which would leave a group stopped and not yet killed so for good."""
        proc = self._proc
        if proc is None:
            return
        self._closing.set()
        if os.name == "posix":
            self._kill_group(by)
        else:  # pragma: no cover - Windows is not tested
            try:
                proc.kill()
            except OSError:
                pass
        if not self._wait_exit(CLOSE_WAIT_S):  # pragma: no cover - a kill ignored
            logger.warning(
                "model host %s (pid %s) did not end after a kill", self.spec.name, proc.pid
            )
        self._finish()

    def _kill_group(self, by: float | None = None) -> None:
        """On POSIX, kill the host's process group: the host, and the helpers
        its engine started, which hold its pipes and have no use without it.
        Only while the host is not reaped (see the module's docstring)."""
        with self._reap_lock:
            self._signal_group(by)

    def _signal_group(self, by: float | None = None) -> None:
        """``_kill_group``, under ``_reap_lock``: on Linux, with the partial
        files of the group's downloads removed (``_end_group``). The end of a
        host's group has one deadline, however often this is called: what a
        first call killed and the disk still holds is not waited for again."""
        proc = self._proc
        if _GROUP_END_TRACE:
            _trace(
                f"host {self.spec.name}: _signal_group from "
                f"{' < '.join(_callers(2, 6))}; returncode "
                f"{None if proc is None else proc.returncode}; _may_download "
                f"{self._may_download}; caches {sorted(self._download_caches)}"
            )
        if os.name != "posix" or proc is None or proc.returncode is not None:
            return
        if self._group_end is None:
            self._group_end = time.monotonic() + GROUP_END_S
        if by is not None:
            self._group_end = min(self._group_end, by)
        end = self._group_end
        if not self._may_download:
            _kill(proc.pid)
        elif not _GROUP_END_TRACE:
            _end_group(proc.pid, self.spec.name, self._download_caches, self._held, by=end)
        else:
            try:
                _end_group(proc.pid, self.spec.name, self._download_caches, self._held, by=end)
            except BaseException as exc:
                _trace(f"host {self.spec.name}: _end_group raised {exc!r}")
                raise
            _trace(f"host {self.spec.name}: _end_group returned")

    def _status(self) -> int | None:
        """The host's exit status (a signal's is negative), without reaping
        it; None while it runs, stopped included."""
        proc = self._proc
        if proc is None or proc.returncode is not None:
            return proc.returncode if proc is not None else None
        if not _WAIT_WITHOUT_REAP:
            with self._reap_lock:
                return proc.poll()
        try:
            info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
        except ChildProcessError:
            # Reaped meanwhile: Popen has its status, or says it was lost.
            with self._reap_lock:
                return proc.poll()
        return _exit_status(info)

    def _exited(self) -> bool:
        return self._status() is not None

    def _wait_exit(self, timeout: float) -> bool:
        """Whether the host has exited within ``timeout``, without reaping it."""
        deadline = time.monotonic() + timeout
        delay = 0.001
        while not self._exited():
            left = deadline - time.monotonic()
            if left <= 0:
                return False
            time.sleep(min(delay, left))
            delay = min(delay * 2, 0.05)
        return True

    def _finish(self) -> None:
        """The host has ended: end what it left, reap it, stop its readers,
        close its pipes, and let the registry forget it. Each path a host ends
        by comes here; the first runs it, and the others wait for it to be
        done, but for a reader, which the first one joins."""
        with self._guard:
            first = not self._finished
            self._finished = True
        if not first:
            if threading.current_thread() not in self._readers:
                self._ended_event.wait(3 * CLOSE_WAIT_S)
            return
        try:
            proc = self._proc
            with self._reap_lock:
                self._signal_group()
                if proc is not None:
                    try:
                        proc.wait(timeout=CLOSE_WAIT_S)
                    except subprocess.TimeoutExpired:  # pragma: no cover - a kill ignored
                        pass
            _remove_scratch(self._scratch)
            self._stopping.set()
            for reader in self._readers:
                if reader is not threading.current_thread():
                    reader.join(timeout=CLOSE_WAIT_S)
            if proc is not None and proc.stdin is not None:
                token = object()
                try:
                    if self._write_lock.acquire(token, CLOSE_WAIT_S):
                        proc.stdin.close()
                except OSError:
                    pass
                finally:
                    if self._write_lock.held.pop(token, False):
                        self._write_lock.wake()
            if self._on_end is not None:
                self._on_end(self)
        finally:
            try:
                # A host that was killed could not: none of its processes is
                # left, and the folder holds links alone.
                for folder in self._links:
                    shutil.rmtree(folder, ignore_errors=True)
            finally:
                self._ended_event.set()

    # Writing ------------------------------------------------------------

    def _write(
        self, data: bytes, timeout: float, limit: str | None, pending: _Pending | None = None
    ) -> None:
        """Write ``data`` to the host's stdin within ``timeout``: past it the
        host is killed, as one that reads nothing. A line written in part, by
        a limit or an interrupt, would break the next one: it kills the host
        too. ``pending`` is marked sent unless not a byte of it was written.
        An interrupt raised as ``os.write`` returns loses the count of what it
        wrote: that line's fate is not known, and the host is killed too."""
        proc = self._proc
        if proc is None or proc.stdin is None:
            raise ModelHostDied(f"model host '{self.spec.name}' was never started")
        deadline = time.monotonic() + max(0.0, timeout)
        view = memoryview(data)
        broken = unknown = False
        # Asked inside the try: the finally gives back what the token holds,
        # also when an interrupt comes as the lock is taken.
        token = object()
        try:
            if not self._write_lock.acquire(token, max(0.0, timeout)):
                self._stuck(timeout, limit)
            if pending is not None:
                # Before the first byte: an interrupt after the last one finds
                # the request sent, and cancels it. Unmarked below if not a
                # byte of it was written.
                pending.sent = True
            if os.name != "posix":  # pragma: no cover - Windows is not tested
                proc.stdin.write(data)
                proc.stdin.flush()
                view = view[len(view) :]
                return
            fd = proc.stdin.fileno()
            poller = select.poll()
            poller.register(fd, select.POLLOUT)
            while view:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    break
                if not poller.poll(int(min(remaining, READ_POLL_S) * 1000) + 1):
                    continue
                unknown = True  # until the count os.write returns is stored
                try:
                    view = view[os.write(fd, view) :]
                except BlockingIOError:
                    pass
                unknown = False
        except BaseException:
            broken = unknown or 0 < len(view) < len(data)
            if pending is not None and len(view) == len(data) and not unknown:
                pending.sent = False
            raise
        finally:
            # One call into C (``_Claim``): given back wherever it was cut.
            if self._write_lock.held.pop(token, False):
                self._write_lock.wake()
            if broken:
                self.kill()
        if view:
            self._stuck(timeout, limit)

    def _stuck(self, timeout: float, limit: str | None) -> None:
        self.kill()
        of = f" ({limit})" if limit else ""
        raise ModelHostTimeout(
            f"model host '{self.spec.name}' did not read a request in {timeout:.1f} s{of}; "
            "the host was stopped"
        )

    # Requests -----------------------------------------------------------

    def register(self, on_event: Callable[[dict[str, Any]], None] | None = None) -> int:
        """A new request's id, before it is sent: what an interrupt marks."""
        pending = _Pending(on_event)
        with self._guard:
            if self._dead is not None:
                raise self._dead
            self._next_id += 1
            rid = self._next_id
            self._pending[rid] = pending
        return rid

    def send(
        self,
        rid: int,
        message: dict[str, Any],
        *,
        timeout: float,
        limit: str | None = None,
    ) -> None:
        """Write request ``rid`` within ``timeout``, which ``limit`` names in
        the message of a host that does not read it."""
        line = json.dumps({**message, "id": rid}, default=str) + "\n"
        self._hide_the_tokens_of(message)
        loras = message.get("loras")
        if message.get("download") or (
            isinstance(loras, list)
            and any(isinstance(x, dict) and x.get("download") for x in loras)
        ):
            # Before the write: the host may start a download once it reads it,
            # of the model or of a LoRA.
            self._may_download = True
        with self._guard:
            pending = self._pending.get(rid)
        try:
            self._write(line.encode("utf-8"), timeout, limit, pending)
        except ModelHostTimeout:  # an OSError: before the clause below
            self.forget(rid)
            raise
        except (OSError, ValueError) as exc:
            # The host reads no more: it has died, or its stdin was closed.
            with self._guard:
                self._pending.pop(rid, None)
                dead = self._dead
            raise dead or ModelHostDied(
                f"model host '{self.spec.name}' (pid {self.pid}) reads no more requests: "
                f"{type(exc).__name__}: {exc}"
            ) from None

    def submit(
        self,
        message: dict[str, Any],
        on_event: Callable[[dict[str, Any]], None] | None = None,
        *,
        timeout: float = HELLO_TIMEOUT_S,
        limit: str | None = None,
    ) -> int:
        """Send a request within ``timeout`` and return its id; its reply is
        read by ``wait``."""
        rid = self.register(on_event)
        try:
            self.send(rid, message, timeout=timeout, limit=limit)
        except BaseException:
            self.forget(rid)
            raise
        return rid

    def wait_until(
        self, rid: int, ready: Callable[[_Pending], bool], timeout: float | None
    ) -> _Pending:
        """Request ``rid`` once ``ready`` holds of it, or after ``timeout``.
        The main thread waits here, and a Ctrl-C interrupts it: the wait
        holds no lock (``_Wakers``), and sleeps ``_INTERRUPT_POLL_S`` at a
        time, for on a free-threaded Python a SIGINT that reaches the main
        thread just before it sleeps does not wake it, and is raised only
        once the sleep ends, which would be the grace's end, or
        ``timeout_ms``'s."""
        pending = self._get(rid)
        pending.wakers.wait_for(lambda: ready(pending), timeout)
        return pending

    def result(self, rid: int) -> dict[str, Any]:
        """The reply of request ``rid``, which has ended: an error raises."""
        pending = self._get(rid)
        if pending.error is not None:
            raise pending.error
        reply = pending.reply or {}
        if not reply.get("ok"):
            error = reply.get("error") or {}
            lora, where = error.get("lora"), error.get("where")
            engine_code = error.get("engineCode")
            raise ModelHostError(
                str(error.get("code") or "failed"),
                self._text.masked(str(error.get("message") or "")) + _and_left(pending),
                lora=lora if isinstance(lora, str) else None,
                where=where if isinstance(where, dict) else None,
                released=error.get("released") is True,
                engine_code=(
                    self._text.masked(engine_code) if isinstance(engine_code, str) else None
                ),
                parts=parts_read(error.get("parts"), self._text.masked),
                looked=error.get("looked") is True,
            )
        reply = _masked(reply, self._text.masked)
        if pending.rests_on:
            reply["restsOn"] = pending.rests_on
        return reply

    def wait(self, rid: int, timeout: float) -> dict[str, Any]:
        """The reply to request ``rid``; ``ModelHostTimeout`` after ``timeout``."""
        if not self.wait_until(rid, lambda p: p.done, timeout).done:
            raise ModelHostTimeout(f"no answer from model host '{self.spec.name}' in {timeout:g} s")
        return self.result(rid)

    def wait_started(self, rid: int, timeout: float) -> bool:
        """Whether request ``rid`` took its model and device (or ended)
        within ``timeout``."""
        pending = self.wait_until(rid, lambda p: p.done or "started" in p.events, timeout)
        return pending.done or "started" in pending.events

    def request(
        self,
        message: dict[str, Any],
        *,
        timeout: float,
        on_event: Callable[[dict[str, Any]], None] | None = None,
    ) -> dict[str, Any]:
        rid = self.submit(message, on_event, timeout=timeout)
        try:
            return self.wait(rid, timeout)
        finally:
            self.forget(rid)

    def cancel(self, rid: int, timeout: float = CANCEL_WRITE_S, limit: str | None = None) -> None:
        """Ask the host to stop request ``rid`` at the end of its step. The
        cancel's own reply is not waited for: the request's is."""
        try:
            cancel_id = self.submit(
                {"op": "cancel", "target": rid},
                timeout=timeout,
                limit=limit or f"CANCEL_WRITE_S = {CANCEL_WRITE_S:g} s",
            )
        except (ModelHostDied, ModelHostTimeout):
            return
        self.forget(cancel_id)

    def interrupt(self, rid: int) -> None:
        """Wake whoever waits on request ``rid``: its run was interrupted.
        The waiter cancels a generation (``generate``); the thread that
        interrupts writes nothing, so a host that reads nothing cannot hold
        it."""
        with self._guard:
            pending = self._pending.get(rid)
        if pending is not None:
            pending.mark(interrupted=True)

    def interrupted(self, rid: int) -> bool:
        with self._guard:
            pending = self._pending.get(rid)
        return pending is not None and pending.interrupted

    def in_flight(self, rid: int) -> bool:
        """Whether request ``rid`` reached the host and has not ended."""
        with self._guard:
            pending = self._pending.get(rid)
        return pending is not None and pending.sent and not pending.done

    def forget(self, rid: int) -> None:
        """Drop request ``rid``: a reply that comes later is discarded."""
        with self._guard:
            self._pending.pop(rid, None)

    def _get(self, rid: int) -> _Pending:
        with self._guard:
            pending = self._pending.get(rid)
            dead = self._dead
        if pending is None:
            raise dead or ModelHostDied(f"model host '{self.spec.name}': no request {rid}")
        return pending

    def wait_for_event(self, kind: str, count: int = 1, timeout: float = 30.0) -> bool:
        """Whether the host has sent ``count`` events of ``kind`` within
        ``timeout``: what a test waits on before it acts."""
        return self._event_wakers.wait_for(lambda: self.event_counts[kind] >= count, timeout)

    # Reading ------------------------------------------------------------

    def _read(
        self,
        stream: IO[bytes],
        on_line: Callable[[bytes, bool], None],
        limit: int,
        is_stdout: bool,
    ) -> None:
        """Read ``stream`` in pieces of at most 64 KiB and hand each line to
        ``on_line``; of a line longer than ``limit``, its start and its end,
        which says why a process died, whether it came in one piece or many.
        The reader stops at the end of the pipe, or once the host has exited
        and the pipe has nothing more: a process the host started may hold the
        pipe open."""
        keep = max(1, limit // 2)
        buffer = bytearray()
        head: bytes | None = None  # the start of a line longer than limit
        try:
            for chunk in self._chunks(stream, to_its_end=not is_stdout):
                buffer += chunk
                while True:
                    end = buffer.find(b"\n")
                    if end < 0:
                        break
                    line = bytes(buffer[:end])
                    del buffer[: end + 1]
                    if head is not None:
                        on_line(head + _CUT + line[-keep:], True)
                        head = None
                    elif len(line) > limit:
                        on_line(line[:keep] + _CUT + line[-keep:], True)
                    else:
                        on_line(line, False)
                if head is None and len(buffer) > limit:
                    head = bytes(buffer[:keep])
                if head is not None and len(buffer) > keep:
                    del buffer[: len(buffer) - keep]
            if (buffer or head is not None) and not is_stdout:
                if head is not None:
                    on_line(head + _CUT + bytes(buffer), True)
                else:
                    on_line(bytes(buffer), False)
        finally:
            try:
                stream.close()
            except OSError:
                pass
            if is_stdout:
                self._ended()

    def _chunks(self, stream: IO[bytes], to_its_end: bool) -> Iterator[bytes]:
        """What comes of ``stream``; ``to_its_end``, what it still holds once
        wfpy has ended the host too, and no wait for more."""
        if os.name != "posix":  # pragma: no cover - Windows is not tested
            while True:
                chunk = stream.read1(_CHUNK)  # type: ignore[attr-defined]
                if not chunk:
                    return
                yield chunk
        fd = stream.fileno()
        os.set_blocking(fd, False)
        poller = select.poll()
        poller.register(fd, select.POLLIN)
        while not self._stopping.is_set():
            if poller.poll(int(READ_POLL_S * 1000)):
                try:
                    chunk = os.read(fd, _CHUNK)
                except BlockingIOError:
                    continue
                if not chunk:
                    return
                yield chunk
            else:
                if to_its_end:
                    self._log_idle += 1
                if self._exited():
                    # What it wrote between the look that found nothing
                    # and this one is still in the pipe: read below.
                    break
        for _ in range(_LEFT_IN_THE_PIPE // _CHUNK if to_its_end else 0):
            try:
                chunk = os.read(fd, _CHUNK)
            except BlockingIOError:
                return
            if not chunk:
                return
            yield chunk

    def _on_stdout(self, raw: bytes, cut: bool) -> None:
        if cut:
            self._too_long(raw)
            return
        try:
            message = json.loads(raw.decode("utf-8"))
        except ValueError:
            logger.warning("model host %s: a line that is not JSON: %r", self.spec.name, raw[:200])
            return
        if not isinstance(message, dict):
            return
        rid = message.get("id")
        if "event" in message:
            self._event(rid, message)
            return
        with self._guard:
            pending = self._pending.get(rid) if isinstance(rid, int) else None
        if pending is None:
            # A request wfpy gave up on (a cancel's own reply, or one past its
            # limit): its answer is no news.
            logger.debug("model host %s: a reply nobody waits for: %.200s", self.spec.name, raw)
            return
        pending.reply = message
        pending.mark(done=True)

    def _too_long(self, raw: bytes) -> None:
        """A protocol line past ``STDOUT_LINE_BYTES``: not read. A reply's
        start names its request, which fails with what the line starts with."""
        head = _REPLY_HEAD.match(raw)
        pending = None
        if head is not None:
            with self._guard:
                pending = self._pending.get(int(head.group(1)))
        if pending is None:
            logger.warning(
                "model host %s: a line of more than %d bytes on the protocol, dropped",
                self.spec.name,
                STDOUT_LINE_BYTES,
            )
            return
        start = raw[:300].decode("utf-8", "replace")
        pending.error = ModelHostError(
            "failed",
            f"model host '{self.spec.name}' answered with a line of more than "
            f"{STDOUT_LINE_BYTES:,} bytes, the protocol's limit, which wfpy does not read; "
            f"it starts: {self._text.masked(start)}",
        )
        pending.mark(done=True)

    def _event(self, rid: Any, message: dict[str, Any]) -> None:
        cache, partials = message.get("cache"), message.get("partials")
        if message.get("event") in ("downloading", "partials") and cache and partials:
            # Sent before the host starts the download's process, which
            # opens its first partial file after its imports; or, where an
            # engine's own fetch says it (``job.partials``), before the host
            # answers it, and it opens none until then.
            self._download_caches = self._download_caches | {(str(cache), str(partials))}
        with self._guard:
            pending = self._pending.get(rid) if isinstance(rid, int) else None
        if message.get("event") == "left":
            self._left(pending, message)
        elif pending is not None:
            event = str(message.get("event"))
            if event == "looked":
                pending.rests_on += message.get("restsOn") or []
            progress = (
                tuple(message.get(key) for key in _PROGRESS) if event == "downloading" else ()
            )
            read, only = message.get("checking"), bool(message.get("checkOnly"))
            held_up = next(((k, str(message[k]), only) for k in ("saving", "waiting")
                            if message.get(k)), None)  # fmt: skip
            if isinstance(read, dict) and (held_up is not None or only):
                held_up = ("another-checks" if held_up else "checking", str(read.get("name")), only)
            # A dry look (``models needed --sizes``) fetches nothing: no
            # download state, its request bounded as a check.
            pending.mark(event=event, progress=progress, held_up=held_up,
                         dry=bool(message.get("dryRun")),
                         engine=str(message.get("engine") or ""))  # fmt: skip
            if pending.on_event is not None:
                try:
                    pending.on_event(_masked(message, self._text.masked))
                except Exception:  # noqa: BLE001 - a listener does not stop the reader
                    logger.warning(
                        "model host %s: an event listener failed", self.spec.name, exc_info=True
                    )
        with self._events:
            self.event_counts[str(message.get("event"))] += 1
        self._event_wakers.wake()

    def _left(self, pending: _Pending | None, message: dict[str, Any]) -> None:
        """What a download that was stopped left on the disk and wfpy did not
        remove: said by the failure of its request, or here where an interrupt
        stopped it and nobody waits for its end."""
        from wfpy._model_host import left_said

        said = self._text.masked(left_said(message))
        if pending is None or pending.interrupted:
            say_at_a_stop(f"wfpy: {said}")
        else:
            pending.left = said

    def log_tail(self) -> list[str]:
        """The last lines of the host's log (``STDERR_TAIL``): what it and its
        models' processes printed, which ``wfpy run --verbose`` shows as it
        comes, and the message of a host that died quotes. What was printed
        before an answer is in it once the answer has come: the log is another
        pipe, so its reader is given the time to have read it."""
        idle, until = self._log_idle, time.monotonic() + LOG_READ_S
        # Twice: the first may have begun before the answer came.
        while self._log_idle < idle + 2 and time.monotonic() < until:
            if not any(reader.is_alive() for reader in self._readers[:1]):
                break
            time.sleep(READ_POLL_S / 10)
        with self._guard:
            return list(self._stderr_tail)

    def _on_stderr(self, raw: bytes, cut: bool) -> None:
        line = self._text.masked(raw.decode("utf-8", "replace").rstrip())
        # Under the guard: the tail is read by another thread when the host
        # dies, and a deque changed while it is read raises.
        with self._guard:
            self._stderr_tail.append(line)
        logger.debug("model host %s: %s", self.spec.name, line)

    def _ended(self) -> None:
        """Stdout ended, or the host exited: fail what is in flight."""
        exited = self._wait_exit(CLOSE_WAIT_S)
        status = self._status() if exited else None
        # The stderr reader may be behind: give it the time to read the last
        # lines, which say why the host died.
        for reader in self._readers[:1]:
            reader.join(timeout=2.0)
        how = (
            "is still running"
            if status is None
            else (
                f"was killed by signal {-status}" if status < 0 else f"exited with status {status}"
            )
        )
        # Again, whole: a secret broken over two lines is in neither of them.
        tail = self._text.masked("\n".join(self.log_tail())).strip()
        message = f"model host '{self.spec.name}' (pid {self.pid}) {how}"
        if tail:
            message += f"; the end of its stderr:\n{tail}"
        died = ModelHostDied(message)
        with self._guard:
            self._dead = died
            pending = list(self._pending.values())
            self._pending.clear()
        for item in pending:
            item.error = died
            item.mark(done=True)
        if not exited:  # pragma: no cover - stdout closed, process alive
            self.kill()
        else:
            self._finish()


#: How long the end of a host's group takes, in all: the wait for its
#: processes to be stopped, before their files are read, and then the wait for
#: the killed ones to be gone, which has what the first left of it, and
#: ``GROUP_GONE_WAIT_S`` at least.
GROUP_END_S = 2.5
GROUP_GONE_WAIT_S = 0.5
#: Where Linux says which processes there are, and what each has open.
_PROC = Path("/proc")
#: Whether this is macOS, where libproc says it (``_model_host._libproc``).
_DARWIN = sys.platform == "darwin"
#: A file that the end of a host's group writes its steps to, when set: the
#: way it was called, the processes it saw and their states, each file it
#: read and whether it took it, each removal and its result.
_GROUP_END_TRACE = os.environ.get("WFPY_GROUP_END_TRACE", "")


def _trace(text: str) -> None:
    """A line of the group end's trace (``WFPY_GROUP_END_TRACE``)."""
    try:
        with open(_GROUP_END_TRACE, "a", encoding="utf-8") as trace:
            trace.write(f"{time.time():.6f} pid {os.getpid()} {text}\n")
    except OSError:
        pass


def _and_left(pending: _Pending | None) -> str:
    return f"\n  {pending.left}" if pending is not None and pending.left else ""


def _callers(skip: int, depth: int) -> list[str]:
    """The names of the functions that called, nearest first."""
    names: list[str] = []
    frame: Any = sys._getframe(skip)
    while frame is not None and len(names) < depth:
        names.append(f"{frame.f_code.co_name}:{frame.f_lineno}")
        frame = frame.f_back
    return names


#: What is said as it came in a reply or an event: wfpy's own names and words
#: of the protocol, which it compares, and those it reads as a path, where they
#: are one; and in each item of a list of the host's. Each in its own place and
#: no other: an engine may give a fact any name.
_NAMES = frozenset("agent event id keep key kind partials port".split())
_PATHS = frozenset("cache file folder notesIn path restsOn scratch".split())
_ITEMS = {"models": {"key"}, "outputs": {"port", "path"}, "refusals": {"agent", "kind"}}


def _masked(message: dict[str, Any], masked: Callable[[str], str]) -> dict[str, Any]:
    """A reply of a host's, or an event, with no value of a secret in any text
    of it: an engine's reason, a note, and the facts it gives of a model and of
    what it wrote, by their names too, are said again as an error's message
    is."""

    def whole(said: Any) -> Any:
        if isinstance(said, dict):
            return {whole(name): whole(each) for name, each in said.items()}
        if isinstance(said, list):
            return [whole(each) for each in said]
        return masked(said) if isinstance(said, str) else said

    def of(name: str, said: Any) -> Any:
        if isinstance(said, list) and name in _PATHS:
            return [of(name, each) for each in said]
        if isinstance(said, list) and name in _ITEMS:
            own = _ITEMS[name]
            return [
                {whole(k): of(k, v) if k in own else whole(v) for k, v in each.items()}
                if isinstance(each, dict)
                else whole(each)
                for each in said
            ]
        if isinstance(said, str) and (name in _NAMES or name in _PATHS and os.path.isabs(said)):
            return said
        return whole(said)

    return {name: of(name, said) for name, said in message.items()}


def _exit_status(info: Any) -> int | None:
    """The exit status ``os.waitid`` gives (a signal's negative), or None
    for a child that has not ended. Only an exit, a kill and a core dump end
    a child: macOS answers ``WEXITED`` with a stopped child too
    (``CLD_STOPPED``, the stop's signal in ``si_status``), which is not an
    end, nor is a continue or a trap."""
    if info is None:
        return None
    if info.si_code in (os.CLD_KILLED, os.CLD_DUMPED):
        return -int(info.si_status)
    if info.si_code == os.CLD_EXITED:
        return int(info.si_status)
    return None


def _remove_scratch(folder: str) -> None:
    """Remove the folder a host that was killed worked in (``job.scratch``):
    one that has the name a host gives it."""
    from wfpy._model_host import SCRATCH_NAME

    if os.path.basename(folder).startswith(SCRATCH_NAME) and os.path.isabs(folder):
        shutil.rmtree(folder, ignore_errors=True)  # which goes through no link


def _kill(group: int) -> None:
    """SIGKILL to process group ``group`` and to its leader."""
    for send in (os.killpg, os.kill):
        try:
            send(group, signal.SIGKILL)
        except OSError:
            pass


def _end_group(
    group: int,
    host: str,
    caches: Collection[tuple[str, str] | str],
    held: set[int] | None = None,
    by: float | None = None,
) -> None:
    """Kill process group ``group``, a host's, and remove the partial files
    of the downloads in it. The Hugging Face hub gives each
    file in progress a partial file of its own and never takes one up again,
    and a download killed with the group cannot remove its own: on Linux and
    macOS the group is stopped first, so that no process of it opens a file
    between the read and the kill, then its processes' open partial files are
    read from ``/proc`` (on macOS, from libproc), the group is killed, and
    the files are removed: those in one of ``caches`` (the folders the host
    named for its downloads, each with its partial files' pattern; a bare
    folder is a Hugging Face cache) whose path names the file the process
    holds (``_open_partials``, ``_unlink_partial``). The killed
    processes are waited for, and one that is there at the end of that wait
    is said and noted in ``held``, whose processes are not waited for again.
    Elsewhere, and
    where neither can be read, the group is killed and nothing removed. Called only while the
    host, the group's leader, is not reaped: its process id and its group's
    are no other's.

    Both waits end by one deadline, ``by`` or ``GROUP_END_S`` from now. The
    first has all of it but ``GROUP_GONE_WAIT_S``: a thread that the disk
    holds in an ``open()`` writes its file into the folder when the disk
    answers, stopped or killed, and read sooner that file is not seen, and
    stays. On macOS, which says a group stopped while a thread of it is still
    in an ``open()``, the files are removed before the kill, and read again
    after each removal (the host's ``_stop_download`` says why of both)."""
    deadline = time.monotonic() + GROUP_END_S if by is None else by
    stopped_by = deadline - GROUP_GONE_WAIT_S
    held = set() if held is None else held
    members: list[int] = []
    # Each partial file read, and what came of its removal. One held on two
    # descriptors, or by two processes, is removed, and said, once.
    partials: dict[tuple[str, int, int], str] = {}

    def remove(files: list[tuple[str, int, int]]) -> None:
        for path, device, inode in files:
            result = partials[path, device, inode] = _unlink_partial(path, device, inode)
            if _GROUP_END_TRACE:
                _trace(f"host {host}: group {group}: unlink {path}: {result}")

    try:
        if _open_files_readable():
            roots = _real_folders(caches)
            try:
                os.killpg(group, signal.SIGSTOP)
            except OSError as exc:
                if _GROUP_END_TRACE:
                    _trace(f"host {host}: group {group}: {_no_stop(group, exc)}")
            else:
                members = _group_members(group)
                for pid in members:
                    if pid not in held:  # killed before, and it cannot stop
                        _wait_stopped(pid, stopped_by)
                if _GROUP_END_TRACE:
                    states = ", ".join(f"{pid} {_state(pid).decode() or 'gone'}" for pid in members)
                    _trace(f"host {host}: group {group}: members {states}; caches {roots}")
                    for pid in members:
                        if running := _running_threads(pid):
                            _trace(f"process {pid}: threads not stopped in time: {running}")
                while True:
                    settled = _settled_files(members, stopped_by, host, group)
                    read = [
                        part for pid in members
                        for part in _open_partials(pid, roots, settled.get(pid))
                    ]  # fmt: skip
                    new = [part for part in dict.fromkeys(read) if part not in partials]
                    partials.update(dict.fromkeys(new, ""))
                    if not (_DARWIN and new) or time.monotonic() >= stopped_by:
                        break
                    # On a thread: the disk can hold a removal, and the kill
                    # does not wait for it past its time.
                    within(stopped_by - time.monotonic(), functools.partial(remove, new))
    finally:
        # Whatever came of the read: a group left stopped would hold its
        # files, and its host, for good.
        _kill(group)
    remove([part for part, result in partials.items() if not result])
    left = [pid for pid in members if pid != group and pid not in held]
    while left := [pid for pid in left if not _let_go(pid)]:
        if time.monotonic() >= deadline:
            break
        time.sleep(0.01)
    if left:
        held.update(left)
        many = len(left) > 1
        # Written on a thread: nobody may read stderr, and this can be the
        # stop of a command.
        within(
            LINE_WAIT_S,
            lambda: logger.warning(
                "model host '%s': its process%s %s %s ended, but the disk has not let go of %s "
                "yet. %s nothing more, and %s gone once the disk has answered",
                host,
                "es" if many else "",
                ", ".join(map(str, left)),
                "are" if many else "is",
                "them" if many else "it",
                "They do" if many else "It does",
                "are" if many else "is",
            ),
        )


def _let_go(pid: int) -> bool:
    """Whether a killed process has ended, each thread of it. One that waits
    in the kernel for the disk (an ``fsync``: 44 s of 512 MB on a busy one)
    dies when the disk answers, and no signal ends it sooner. It keeps its
    process, its files and its locks until then, while the first thread, the
    one ``/proc/<pid>/stat`` tells of, is dead already."""
    dead = (b"", b"Z", b"X")
    if _state(pid) not in dead:
        return False
    try:
        tasks = [] if _DARWIN else os.listdir(_PROC / str(pid) / "task")
    except OSError:
        return True
    return all(_state(f"{pid}/task/{task}") in dead for task in tasks)


def _no_stop(group: int, exc: OSError) -> str:
    """The trace's words for a stop of group ``group`` that ``killpg``
    refused with ``exc``. macOS refuses a signal (EPERM) to a group whose
    every process is dead and not reaped, where Linux sends it: that is no
    refusal, and is said as what it is. Any other error, or EPERM where a
    member lives, is said as it came."""
    if exc.errno == errno.EPERM:
        states = [(pid, _state(pid)) for pid in _group_members(group)]
        if all(state in (b"", b"Z", b"X") for _pid, state in states):
            said = ", ".join(f"{pid} {state.decode() or 'gone'}" for pid, state in states)
            return f"no stop: the group holds no live process ({said or 'no member listed'})"
    return f"no stop ({exc})"


def _open_files_readable() -> bool:
    """Whether another process's open files can be read here: Linux's
    ``/proc``, or macOS's libproc."""
    if _DARWIN:
        from wfpy import _model_host

        return _model_host._libproc() is not None
    return (_PROC / "self" / "fd").is_dir()


def _group_members(group: int) -> list[int]:
    """The processes of process group ``group``, as ``/proc`` lists them,
    or on macOS libproc."""
    if _DARWIN:
        from wfpy import _model_host

        return _model_host._darwin_group_members(group)
    found = []
    for entry in _PROC.iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_bytes().rpartition(b")")[2].split()
        except OSError:
            continue
        # After the name: the state, the parent, the process group.
        if len(fields) > 2 and fields[2] == str(group).encode():
            found.append(int(entry.name))
    return found


def _state(pid: int | str) -> bytes:
    """Process ``pid``'s state letter (``T`` stopped, ``Z`` dead and not
    reaped); empty when it is gone."""
    if _DARWIN:
        from wfpy import _model_host

        return _model_host._darwin_state(int(pid))
    try:
        fields = (_PROC / str(pid) / "stat").read_bytes().rpartition(b")")[2].split()
    except OSError:
        return b""
    return fields[0] if fields else b""


def _wait_stopped(pid: int, deadline: float) -> None:
    """Wait until process ``pid`` is stopped or gone, ``deadline`` at most: a
    SIGSTOP stops each thread of a process when it next leaves the kernel,
    not when ``killpg`` returns, and a file one opens before then is one to
    remove. On Linux every thread is waited for (the host's
    ``_every_task_stopped``: ``/proc/<pid>/stat`` is the first thread's
    state only, and a download is many threads). On macOS the state says
    stopped before that, and the files are read until they settle
    (``_settled_files``)."""
    if _DARWIN:
        while _state(pid) not in (b"", b"T", b"t", b"Z", b"X") and time.monotonic() < deadline:
            time.sleep(0.001)
        return
    from wfpy import _model_host

    while not _model_host._every_task_stopped(pid) and time.monotonic() < deadline:
        time.sleep(0.001)


def _running_threads(pid: int) -> str:
    """On Linux, the threads of process ``pid`` that are neither stopped nor
    dead, each with its state and where in the kernel it is, for the trace."""
    if _DARWIN:
        return ""
    said = []
    for task in sorted((_PROC / str(pid) / "task").glob("*")):
        state = _state(f"{pid}/task/{task.name}")
        if state not in (b"", b"T", b"t", b"Z", b"X"):
            try:
                where = (task / "wchan").read_text()
            except OSError:
                where = "?"
            said.append(f"{task.name} {state.decode()} in {where}")
    return ", ".join(said)


def _settled_files(
    members: list[int], deadline: float, host: str, group: int
) -> dict[int, list[tuple[int, str, int, int]] | None]:
    """On macOS, the open files of each process of a stopped group, read
    until two reads of the whole group ``OPEN_FILES_SETTLE_S`` apart agree,
    or ``deadline``: every file of every read, by process (as the host's
    ``_settled_open_files``, which says why). Elsewhere, nothing: ``/proc``
    is read once, its ``T`` the process stopped."""
    if not _DARWIN:
        return {}
    from wfpy import _model_host

    def read() -> dict[int, list[tuple[int, str, int, int]] | None]:
        return {pid: _model_host._darwin_open_files(pid) for pid in members}

    files = read()
    seen = {pid: dict.fromkeys(files[pid] or []) for pid in members}
    reads, settled = 1, False
    settle = _model_host.OPEN_FILES_SETTLE_S
    while not settled and time.monotonic() + settle <= deadline:
        time.sleep(settle)
        again = read()
        reads += 1
        for pid in members:
            seen[pid].update(dict.fromkeys(again[pid] or []))
        settled = again == files
        files = again
    if _GROUP_END_TRACE:
        how = "settled" if settled else "not settled by the deadline"
        _trace(f"host {host}: group {group}: files read {reads} times, {how}")
    # A process none of whose reads libproc answered is read again by the
    # caller, which says so in the trace.
    return {
        pid: list(seen[pid]) if seen[pid] or files[pid] is not None else None for pid in members
    }


def _real_folders(folders: Collection[tuple[str, str] | str]) -> list[tuple[str, str]]:
    """``folders``, each with its links resolved and the end its partial
    files' names have (the host's ``partial_files``): absolute ones only."""
    from wfpy import _model_host

    named = [_model_host.partial_files(where) for where in folders]
    return sorted({(os.path.realpath(f), end) for f, end in named if end and os.path.isabs(f)})


def _is_under(path: str, roots: list[str]) -> bool:
    """Whether ``path``, its links resolved, is in one of ``roots``."""
    real = os.path.realpath(path)
    for root in roots:
        try:
            if os.path.commonpath([real, root]) == root and real != root:
                return True
        except ValueError:
            continue
    return False


def _open_partials(
    pid: int, roots: list[tuple[str, str]], files: list[tuple[int, str, int, int]] | None = None
) -> list[tuple[str, int, int]]:
    """The partial files that process ``pid`` has open in one of ``roots``
    (``_real_folders``), by the end of their names there, each with the device and
    the inode of the file the process holds, read while it is stopped: the
    removal takes a path only while it names that file (``_unlink_partial``).
    ``/proc`` gives the path in the process's mount namespace, which in a
    sandbox can name another file in wfpy's. On macOS ``files`` are the
    process's files when read already (``_settled_files``)."""
    if _DARWIN:
        return _darwin_open_partials(pid, roots, files)
    found = []
    fds = _PROC / str(pid) / "fd"
    try:
        names = os.listdir(fds)
    except OSError as exc:
        if _GROUP_END_TRACE:
            _trace(f"process {pid}: no descriptors read ({exc})")
        return []
    for name in names:
        try:
            target = os.readlink(fds / name)
        except OSError:
            continue
        folders = [root for root, end in roots if target.endswith(end)]
        if not (folders and os.path.isabs(target)):
            continue
        why = "taken"
        if not _is_under(target, folders):
            why = "outside the host's caches"
        else:
            try:
                held = os.stat(fds / name)
            except OSError as exc:
                why = f"not read ({exc.strerror})"
            else:
                found.append((target, held.st_dev, held.st_ino))
        if _GROUP_END_TRACE:
            _trace(f"process {pid}: fd {name} {target}: {why}")
    return found


def _darwin_open_partials(
    pid: int, roots: list[tuple[str, str]], files: list[tuple[int, str, int, int]] | None = None
) -> list[tuple[str, int, int]]:
    """``_open_partials`` on macOS: the files libproc says process ``pid``
    has open (``files`` when read already), each with the device and inode
    libproc gives with its path."""
    from wfpy import _model_host

    if files is None:
        files = _model_host._darwin_open_files(pid)
    if files is None:
        if _GROUP_END_TRACE:
            _trace(f"process {pid}: no descriptors read (libproc)")
        return []
    found = []
    for fd, target, device, inode in files:
        folders = [root for root, end in roots if target.endswith(end)]
        if not (folders and os.path.isabs(target)):
            continue
        why = "taken"
        if not _is_under(target, folders):
            why = "outside the host's caches"
        else:
            found.append((target, device, inode))
        if _GROUP_END_TRACE:
            _trace(f"process {pid}: fd {fd} {target}: {why}")
    return found


def _unlink_partial(path: str, device: int, inode: int) -> str:
    """Remove ``path`` if it is still file ``inode`` of ``device``; what came
    of it, for the trace."""
    try:
        now = os.stat(path, follow_symlinks=False)
    except OSError as exc:
        return f"left: {exc.strerror}"
    if (now.st_dev, now.st_ino) != (device, inode):
        return "left: the path names another file now"
    try:
        os.unlink(path)
    except OSError as exc:
        return f"failed: {exc.strerror}"
    return "removed"


class HostRegistry:
    """The running model hosts of this process, and the count of runs that
    use them. A host that ends leaves it (``ModelHost._finish``)."""

    def __init__(self) -> None:
        #: What its hosts found of files placed by hand and could write in no
        #: folder: wfpy's own looks at them read it, and the next host is told
        #: (`_generation_runtime._store_of`, `_listed_pull`).
        self.unwritten: dict[str, Any] = {}
        self._guard = _Guard()
        #: One start at a time per table, each bounded by HELLO_TIMEOUT_S; not
        #: under the guard, which a host that ends takes to leave the registry.
        self._starting: dict[HostSpec, _Claim] = {}
        self._hosts: dict[HostSpec, ModelHost] = {}
        self._runs = 0
        #: Runs counted by a token of their own (`run_started(token)`): the
        #: run's check before it starts (`_models_needed.Hold`), whose
        #: ``finally`` gives its count back by ``run_tokens.pop(token,
        #: False)``, one call into C, wherever an interrupt landed, and then
        #: `close_if_idle`; the run's body takes it over (`take_over`).
        self.run_tokens: dict[object, bool] = {}
        #: Called with each host before it starts. The registry holds no host
        #: that has ended; a test that must see every host it started, ended
        #: or not, keeps them with a listener.
        self.on_start: list[Callable[[ModelHost], None]] = []

    def host_for(
        self,
        spec: HostSpec,
        generations: Generations | None = None,
        on_wait: Callable[[], None] | None = None,
    ) -> tuple[ModelHost, bool]:
        """The running host for ``spec``, and whether it was started now. A
        host being closed is not handed out: this waits for it to end, and
        starts another; one whose process has exited already is replaced at
        once. A run interrupted meanwhile (``generations``), while another
        run's start of the table or a close is waited for, stops waiting at
        once, and starts no host. ``on_wait`` is called first where no host
        is ready: one is started, or its start is waited for."""
        with self._guard:
            ready = self._hosts.get(spec)
        if on_wait is not None and (ready is None or not ready.alive()):
            on_wait()
        with self._guard:
            # One lock per table for the life of the process: a lock dropped
            # while a run waits on it would let a second start begin.
            starting = self._starting.setdefault(spec, _Claim())
        # Asked inside the try: the finally gives back what the token holds,
        # also when an interrupt comes as the lock is taken.
        token = object()
        try:
            while not starting.acquire(token, _INTERRUPT_POLL_S):
                _refuse_if_interrupted(generations, spec, "started")
            with self._guard:
                host = self._hosts.get(spec)
                # Under the guard, which run_finished marks the hosts it closes
                # under: a host is handed out, or known to be closing.
                if host is not None and host.alive():
                    return host, False
            if host is not None:
                # A process that has exited holds no model: its reader ends
                # it. One still running is waited for, as its close bounds it.
                if host.running():
                    host.wait_ended(generations=generations)
                self.discard(host)
            _refuse_if_interrupted(generations, spec, "was to start")
            host = ModelHost(spec, on_end=self.discard)
            for listener in list(self.on_start):
                listener(host)
            host.start(generations)
            with self._guard:
                self._hosts[spec] = host
            return host, True
        finally:
            # One call into C (``_Claim``): given back wherever it was cut.
            if starting.held.pop(token, False):
                starting.wake()

    def discard(self, host: ModelHost) -> None:
        """Forget ``host``, which has ended: the next firing starts another."""
        with self._guard:
            if self._hosts.get(host.spec) is host:
                del self._hosts[host.spec]

    def hosts(self) -> list[ModelHost]:
        with self._guard:
            return list(self._hosts.values())

    def run_started(self, token: object | None = None) -> None:
        """A run in progress; with ``token``, counted by it (``run_tokens``):
        the count is the one store under the guard."""
        with self._guard:
            if token is None:
                self._runs += 1
            else:
                self.run_tokens[token] = True

    def run_finished(self, token: object | None = None) -> None:
        """The last run in the process to finish ends every host. One that
        another run's end is closing already, or that is being killed, is
        left to it: a run that never had a host of its own, one interrupted
        while it waited for that close, does not wait for it again. A
        ``token`` that counts no run (given back already) changes nothing."""
        if token is not None:
            if not self.run_tokens.pop(token, False):
                return
        else:
            with self._guard:
                self._runs = max(0, self._runs - 1)
        self.close_if_idle()

    def take_over(self, token: object, by: object) -> bool:
        """The count ``token`` holds, now ``by``'s; False where it was given
        back first (``by`` then counts itself)."""
        with self._guard:
            if not self.run_tokens.pop(token, False):
                return False
            self.run_tokens[by] = True
            return True

    def runs(self) -> int:
        with self._guard:
            return self._runs + len(self.run_tokens)

    def close_if_idle(self) -> None:
        """Every host ended where no run is in progress."""
        with self._guard:
            if self._runs or self.run_tokens:
                return
            hosts = self._closing(already=False)
        for host in hosts:
            host.close()

    def close_all(self) -> None:
        """Every host, closing or not: what wfpy waits for before it exits."""
        with self._guard:
            hosts = self._closing(already=True)
        for host in hosts:
            host.close()

    def _closing(self, *, already: bool) -> list[ModelHost]:
        """The hosts to close, marked as closing, with those being closed
        already when ``already``; under the guard, so that no firing is
        handed one of them from here (``host_for``)."""
        hosts = [h for h in self._hosts.values() if already or not h.closing()]
        for host in hosts:
            host.begin_closing()
        return hosts


def _refuse_if_interrupted(generations: Generations | None, spec: HostSpec, doing: str) -> None:
    """Raise ``ModelHostInterrupted`` if the run was interrupted while model
    host ``spec`` was ``doing`` what the run waited for."""
    if generations is not None and generations.interrupted:
        raise ModelHostInterrupted(
            f"the run was interrupted while model host '{spec.name}' {doing}"
        )


REGISTRY = HostRegistry()
# A plan executed outside run() is not counted; its hosts end with wfpy, which
# waits for them to exit, so that their models are released when it has.
atexit.register(REGISTRY.close_all)


class Generations:
    """The requests a run has on its hosts: an interrupt of the run cancels
    them, and no other run's, before the run's executor waits for its firings
    (``runner.execute_plan``). One per run, shared by its nested workflows."""

    def __init__(self) -> None:
        self._guard = _Guard()
        self._requests: dict[tuple[int, int], tuple[ModelHost, int]] = {}
        #: The requests of the run that are on no host (``http-media``'s),
        #: each by a token of its own, with the call that cancels it.
        self._cancels: dict[int, Callable[[], None]] = {}
        self.interrupted = False
        #: What the run's lines say once a run (an agent's video model that
        #: makes sound it does not keep), by what and whose.
        self.said_once: set[tuple[str, str]] = set()

    def is_first(self, what: str, whose: str) -> bool:
        """Whether the run says this now for the first time (``said_once``):
        of two firings at once, one is told so."""
        with self._guard:
            first = (what, whose) not in self.said_once
            self.said_once.add((what, whose))
        return first

    def add_cancel(self, token: int, cancel: Callable[[], None]) -> None:
        """Count a request on no host: ``cancel`` ends it, from any thread,
        when the run is interrupted (at once if it is already)."""
        with self._guard:
            interrupted = self.interrupted
            if not interrupted:
                self._cancels[token] = cancel
        if interrupted:
            cancel()

    def remove_cancel(self, token: int) -> None:
        with self._guard:
            self._cancels.pop(token, None)

    def add(self, host: ModelHost, rid: int) -> None:
        with self._guard:
            interrupted = self.interrupted
            if not interrupted:
                self._requests[(id(host), rid)] = (host, rid)
        if interrupted:
            host.interrupt(rid)

    def remove(self, host: ModelHost, rid: int) -> None:
        with self._guard:
            self._requests.pop((id(host), rid), None)

    def interrupt(self) -> None:
        with self._guard:
            self.interrupted = True
            requests = list(self._requests.values())
            cancels = list(self._cancels.values())
        for cancel in cancels:
            cancel()
        for host, rid in requests:
            host.interrupt(rid)


class _Clock:
    """A firing's own time. It runs through every wait but the load and the
    wait for the model and the device, which have limits of their own; at its
    limit the firing gives up, and it waits at most the grace after that."""

    def __init__(self, limit_s: float, grace_s: float) -> None:
        self.limit_s = limit_s
        self.grace_s = grace_s
        self._spent = 0.0
        self._since: float | None = time.monotonic()

    def _used(self) -> float:
        since = self._since
        return self._spent + (time.monotonic() - since if since is not None else 0.0)

    def pause(self) -> None:
        self._spent = self._used()
        self._since = None

    def resume(self) -> None:
        self._since = time.monotonic()

    def remaining(self) -> float:
        return max(0.0, self.limit_s - self._used())

    def to_the_end(self) -> float:
        """The time left to the limit and the grace after it."""
        return max(0.0, self.limit_s + self.grace_s - self._used())


#: How many times one generation loads its model again when the model is
#: released under it (the error of another generation released it while
#: this one waited): past it, the generation fails, saying how many times.
RELOADS_AT_MOST = 2


def generate(
    host: ModelHost,
    load: dict[str, Any],
    request: dict[str, Any],
    *,
    timeout_s: float,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    on_loaded: Callable[[dict[str, Any]], None] | None = None,
    generations: Generations | None = None,
    on_load_event: Callable[[dict[str, Any]], None] | None = None,
    on_released: Callable[[str, int], None] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load (once per host) and generate; the replies to both. ``on_loaded``
    gets the load's reply before the generation is asked for, so that a log
    says the load when it happened.

    The host answers each request at once: a load with its reply, or with a
    ``loading`` event; a generation with ``started``, or with ``waiting``.
    A load from its ``loading`` event is bounded by ``load_timeout_s``, a
    download it makes included, and the time it waits for room (from a
    ``waiting`` event to the next ``loading``, while a model that must be
    released for it is in use) by ``wait_timeout_s`` instead. The library's
    load offers no point at which to stop it, so a load past its limit kills
    the host; a download is
    cancelled, and a host that does not end it within the grace is killed. An
    interrupt cancels the load: a download ends at once, and a load in the
    library ends on the host, where the next firing finds the model loaded;
    ``on_load_event`` gets the load's events (``loading``, ``starting``,
    ``building``, ``waiting``, ``downloading``, ``downloaded``). The wait
    for the model and the device, from ``waiting``, is bounded by
    ``wait_timeout_s``.
    Everything else counts against ``timeout_s``: at that limit a generation
    is cancelled, and a host that does not end it within ``cancel_grace_s``
    is killed, with every model it held. An interrupt of the run cancels it
    the same way, at once, whether it comes from another thread
    (``generations``) or is raised in this one's wait; a second interrupt
    during the grace kills the host.

    A model released under the generation (``released``: the error of the
    generation before it released it while this one waited) is loaded again
    and the generation sent again, ``RELOADS_AT_MOST`` times at most, each
    load and wait with its own limit as above and the generation's time
    counted against ``timeout_s`` across them; ``on_released`` gets the
    host's message and the count before each load.
    """
    spec = host.spec
    clock = _Clock(timeout_s, spec.cancel_grace_s)
    limit = f"timeout_ms = {int(timeout_s * 1000)}"
    grace = spec.limit("cancel_grace_s")
    both = f"{limit} and {grace}"
    released = 0
    # One firing's load and generation: the host keeps the model the load
    # answered for until this generation comes (``RESERVED_S``), so that no
    # other firing's load releases it for room in between.
    firing = uuid.uuid4().hex
    load = {**load, "firing": firing}
    request = {**request, "firing": firing}
    while True:
        loaded = _load_once(host, load, clock, generations, both, on_load_event)
        if on_loaded is not None:
            on_loaded(loaded)
        try:
            reply = _generate_once(host, request, clock, generations, limit, grace, both, on_event)
        except ModelHostError as exc:
            if exc.code != "released":
                raise
            released += 1
            if released > RELOADS_AT_MOST:
                raise ModelHostError(
                    "released",
                    f"{str(exc).rstrip('.')}. It was released {released} times under this "
                    f"generation, and wfpy loads a model again for one generation "
                    f"{RELOADS_AT_MOST} times at most",
                ) from None
            if on_released is not None:
                on_released(str(exc), released)
            continue
        return loaded, reply


def _load_once(
    host: ModelHost,
    load: dict[str, Any],
    clock: _Clock,
    generations: Generations | None,
    both: str,
    on_load_event: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    """The load of ``generate``: its reply."""
    spec = host.spec
    rid = host.register(on_load_event)
    stopping: list[bool] = []
    try:
        _send(host, rid, load, clock, generations, both)
        pending = host.wait_until(rid, lambda p: p.answered() or p.interrupted, clock.remaining())
        if pending.events and not pending.done:
            clock.pause()
            try:
                pending = _wait_loaded(host, rid, pending, stopping)
            finally:
                clock.resume()
        if not pending.answered() and not pending.interrupted:
            pending = host.wait_until(
                rid, lambda p: p.answered() or p.interrupted, clock.to_the_end()
            )
            if not pending.answered() and not pending.interrupted:
                host.kill()
                raise ModelHostTimeout(
                    f"model host '{spec.name}' did not answer the load within {both}; "
                    "the host was stopped"
                )
        if not pending.done and not pending.interrupted:
            pending = host.wait_until(rid, lambda p: p.done or p.interrupted, clock.to_the_end())
        if pending.interrupted and not pending.done:
            stopping.append(True)
            raise ModelHostInterrupted(_stop_load(host, rid))
        if not pending.done:
            raise ModelHostTimeout(f"model host '{spec.name}' answered the load after {both}")
        loaded = host.result(rid)
    except BaseException as exc:
        if not isinstance(exc, Exception):
            _load_interrupted(host, rid, generations, stopping)
        raise
    finally:
        _drop(host, rid, generations)
    return loaded


def _generate_once(
    host: ModelHost,
    request: dict[str, Any],
    clock: _Clock,
    generations: Generations | None,
    limit: str,
    grace: str,
    both: str,
    on_event: Callable[[dict[str, Any]], None] | None,
) -> dict[str, Any]:
    """The generation of ``generate``: its reply."""
    spec = host.spec
    rid = host.register(on_event)
    # Once a cancel is under way: when the firing stops waiting for its end.
    stop_until: list[float] = []
    try:
        _send(host, rid, request, clock, generations, both)
        pending = host.wait_until(rid, lambda p: p.answered() or p.interrupted, clock.remaining())
        if "waiting" in pending.events and not ("started" in pending.events or pending.done):
            clock.pause()
            pending = host.wait_until(
                rid,
                lambda p: p.done or p.interrupted or "started" in p.events,
                spec.wait_timeout_s,
            )
            clock.resume()
            if not (pending.done or pending.interrupted or "started" in pending.events):
                ended = _stop(host, rid, spec.cancel_grace_s, grace, stop_until)
                raise ModelHostTimeout(
                    f"the generation waited longer than {spec.limit('wait_timeout_s')}, for the "
                    "model and the device, or for the turn of a load that waits for room on the "
                    "host"
                    + ("" if ended is not None else "; the host was stopped")
                )
        if not pending.done and not pending.interrupted:
            pending = host.wait_until(rid, lambda p: p.done or p.interrupted, clock.remaining())
        if pending.done:
            return host.result(rid)
        if pending.interrupted:
            ended = _stop(host, rid, spec.cancel_grace_s, grace, stop_until)
            if ended is None:
                how = "stopped with its host"
            elif ended.get("ok"):
                # The cancel came after the last step, in the decode or the
                # write, which a cancel does not stop: what it made is not
                # delivered.
                for output in request.get("outputs") or []:
                    try:
                        os.unlink(str(output["path"]))
                    except (OSError, KeyError, TypeError):
                        pass
                how = (
                    "cancelled after its last step, while what it made was decoded and "
                    "written, and nothing of it was kept"
                )
            else:
                how = _how_cancelled(ended)
            raise ModelHostInterrupted(f"the run was interrupted; the generation was {how}")
        ended = _stop(host, rid, clock.to_the_end(), both, stop_until)
        if ended is None:
            raise ModelHostTimeout(
                f"the generation took longer than {limit}, and did not stop within {grace}, after "
                "it was cancelled; the host was stopped, and its models with it"
            )
        if ended.get("ok"):
            raise ModelHostTimeout(
                f"the generation took longer than {limit}: it ended after the limit, and its files "
                "are removed"
            )
        raise ModelHostTimeout(
            f"the generation took longer than {limit} and was {_how_cancelled(ended)}"
        )
    except BaseException as exc:
        if not isinstance(exc, Exception):
            # An interrupt raised in this thread's own wait: a firing in a
            # control body runs on the scheduler's thread, which a Ctrl-C
            # reaches. It does what an interrupt from another thread does,
            # the run's other generations included; a second one, while the
            # first is waited on, ends the host at once.
            if generations is not None:
                generations.interrupt()
            _stop_interrupted(host, rid, spec.cancel_grace_s, grace, stop_until)
        raise
    finally:
        _drop(host, rid, generations)


def _how_cancelled(ended: dict[str, Any]) -> str:
    """How a cancelled generation ended, from its reply: by itself, or with
    its model's process (``ended`` of the error)."""
    if (ended.get("error") or {}).get("ended"):
        return "cancelled; it did not stop by itself, so its model's process was ended"
    return "cancelled at the end of a step"


def _wait_loaded(host: ModelHost, rid: int, pending: _Pending, stopping: list[bool]) -> _Pending:
    """The load ``rid`` from its first event to its end: ``load_timeout_s``
    of loading in all, its downloads not counted (`_loaded_or_past`), and
    each wait for room (from ``waiting`` to the next ``loading``)
    ``wait_timeout_s``. Past either the load is stopped."""
    spec = host.spec
    left = spec.load_timeout_s
    while not pending.done and not pending.interrupted:
        if pending.last == "waiting":
            pending = host.wait_until(
                rid,
                lambda p: p.done or p.interrupted or p.last != "waiting",
                spec.wait_timeout_s,
            )
            if not (pending.done or pending.interrupted or pending.last != "waiting"):
                stopping.append(True)
                ended = _stop(host, rid, spec.cancel_grace_s, spec.limit("cancel_grace_s"))
                raise ModelHostTimeout(
                    f"the load waited longer than {spec.limit('wait_timeout_s')}, for room on the "
                    "host, which a model in use held"
                    + ("" if ended is not None else "; the host was stopped")
                )
            continue
        pending, left = _loaded_or_past(
            host, rid, lambda p: p.done or p.last == "waiting", left, stopping
        )
    return pending


def _loaded_or_past(
    host: ModelHost,
    rid: int,
    ready: Callable[[_Pending], bool],
    left: float,
    stopping: list[bool],
    late: str | None = None,
    again: bool = False,
) -> tuple[_Pending, float]:
    """Request ``rid`` (a load or a pull) once ``ready`` holds of it or it is
    interrupted, and what is left of ``left``, its ``load_timeout_s``.

    The time it spends downloading is not counted against ``left``: a
    download is bounded by its progress, never by its length, and stopped
    once nothing of it has moved for ``download_stall_s`` (`_stalled`). The
    rest of its time is, and past it the request is stopped
    (`_past_load_timeout`). The main thread waits here (``wfpy models
    pull``): each wait is `ModelHost.wait_until`'s, and the state is read
    without a lock. ``again``: ``left`` is the time of each look of an
    engine's, the one after its download too."""
    spec, whole = host.spec, left
    pending = host.wait_until(rid, lambda p: True, 0)
    while not (ready(pending) or pending.interrupted):
        if pending.downloading:
            bound = pending.moved_at + spec.download_stall_s - time.monotonic()
            if bound <= 0:
                stopping.append(True)
                _stalled(host, rid)
            pending = host.wait_until(
                rid, lambda p: ready(p) or p.interrupted or not p.downloading, bound
            )
            left = whole if again else left
            continue
        began = time.monotonic()
        pending = host.wait_until(
            rid, lambda p: ready(p) or p.interrupted or p.downloading, max(0.0, left)
        )
        left -= time.monotonic() - began
        if not (ready(pending) or pending.interrupted or pending.downloading):
            stopping.append(True)
            _past_load_timeout(host, rid, late)
    return pending, left


def estimate(
    host: ModelHost,
    models: list[dict[str, Any]],
    *,
    timeout_s: float,
    generations: Generations | None = None,
) -> dict[str, Any]:
    """What the run's models of ``host`` (load requests) would take of it,
    and whether they fit together: the host's reply to ``estimate``, which
    loads and downloads nothing. Bounded as a generation's every wait but
    the load's and the turn's: the firing's ``timeout_s`` and the host's
    grace. A host that does not answer in time is left as it is: the load
    after it has its own bound, and stops it."""
    spec = host.spec
    bound = timeout_s + spec.cancel_grace_s
    limit = f"timeout_ms = {int(timeout_s * 1000)} and {spec.limit('cancel_grace_s')}"
    rid = host.register()
    try:
        if generations is not None:
            generations.add(host, rid)
            if host.interrupted(rid):
                raise ModelHostInterrupted("the run was interrupted before the estimate was sent")
        host.send(
            rid,
            {"op": "estimate", "models": models},
            timeout=min(CANCEL_WRITE_S, bound),
            limit=limit,
        )
        pending = host.wait_until(rid, lambda p: p.done or p.interrupted, bound)
        if pending.interrupted and not pending.done:
            raise ModelHostInterrupted("the run was interrupted during the host's estimate")
        if not pending.done:
            raise ModelHostTimeout(f"model host '{spec.name}' gave no estimate within {limit}")
        return host.result(rid)
    finally:
        _drop(host, rid, generations)


def _downloading(host: ModelHost, rid: int) -> bool:
    """Whether request ``rid`` is downloading: its host said that a download
    began, and has not said that it ended."""
    with host._guard:
        pending = host._pending.get(rid)
    if pending is None:
        return False
    with pending.lock:
        return pending.downloading and not pending.done


def _stalled(host: ModelHost, rid: int) -> None:
    """A download of load or pull ``rid`` that has not moved for
    ``download_stall_s`` (`_PROGRESS`): it is cancelled, and the host kept if
    it answers within the grace. What it fetched is kept, and the next pull
    goes on from it."""
    spec = host.spec
    limit = spec.limit("download_stall_s")
    with host._guard:
        pending = host._pending.get(rid)
    held_up = pending.held_up if pending is not None else None
    why = f"the download received nothing for {limit}"
    if held_up is not None:
        what, name, _ = held_up
        why = {
            "saving": f"the disk did not finish writing {name!r} within {limit}",
            "checking": f"the disk gave no more of {name!r}, which wfpy was checking, for {limit}",
            "another-checks": f"another wfpy is checking {name!r}, and read no more of it for "
            f"{limit}",
        }.get(what, f"another wfpy is fetching {name!r}, and nothing of it arrived for {limit}")
    ended = _stop(host, rid, spec.cancel_grace_s, spec.limit("cancel_grace_s"))
    stopped = "" if ended is not None else ", and the host with it"
    if pending is not None and pending.engine:
        said = (
            f"the engine '{pending.engine}' reported no progress of its download for {limit}; "
            f"it was stopped{stopped}. Pull the model again (wfpy models pull): how much of it is "
            "kept is the engine's to say"
        )
        parts = {"reason": said, "detail": pending.left} if pending.left else None
        raise ModelHostTimeout(said + _and_left(pending), parts)
    if held_up is not None and held_up[2]:
        look = "look at that disk" if held_up[0] == "checking" else "let the other finish"
        raise ModelHostTimeout(
            f"{why}; the check was stopped{stopped}. A file it read to its end is not read "
            f"again: {look}, then run the same command again"
        )
    raise ModelHostTimeout(
        f"{why}; {'it' if held_up is None else 'the download'} was stopped{stopped}"
        + ". The files it completed stay in the cache, with what it had of the files in "
        "flight: pull the model again (wfpy models pull) and the download goes on from them"
    )


def _past_load_timeout(host: ModelHost, rid: int, late: str | None = None) -> None:
    """A load or a pull past ``load_timeout_s``, its downloads not counted, or
    past the bound ``late`` says: it is cancelled, and the host kept if it
    answers within the grace. A load in the library, which cannot be stopped,
    ends with the model's own process, which the host kills, and nothing
    else."""
    spec = host.spec
    limit = spec.limit("load_timeout_s")
    ended = _stop(host, rid, spec.cancel_grace_s, spec.limit("cancel_grace_s"))
    if late is not None:
        raise ModelHostTimeout(late)
    raise ModelHostTimeout(
        f"loading took longer than {limit}; "
        + (
            "the model's process was stopped, and the host kept"
            if ended is not None
            else "the host was stopped"
        )
    )


def _stop_load(host: ModelHost, rid: int, who: str = "the run") -> str:
    """Cancel load ``rid`` of a run (``who``) that was interrupted, and say
    what it was doing. The cancel is not waited for: the host ends a
    download at once (it kills the process that downloads), a load that has
    not begun its download does not begin it, and one in the library's load
    ends with the model's process, which the host kills."""
    spec = host.spec
    downloading = _downloading(host, rid)
    grace = spec.limit("cancel_grace_s")
    host.interrupt(rid)  # nobody waits for what its download left (``_left``)
    host.cancel(rid, timeout=min(CANCEL_WRITE_S, max(spec.cancel_grace_s, 0.1)), limit=grace)
    if downloading:
        return f"{who} was interrupted while the model was downloading; the download was cancelled"
    return f"{who} was interrupted while the model was loading"


def _load_interrupted(
    host: ModelHost, rid: int, generations: Generations | None, stopping: list[bool]
) -> None:
    """An interrupt raised in the thread that waits for load or pull
    ``rid``: as one from another thread, the run's other generations
    included, and the load is cancelled (``_stop_load``); one that never
    reached the host needs nothing. An interrupt while the load is being
    stopped (``stopping``: a download past its limit, whose end is waited
    for up to the grace), or while this cancels it, kills the host."""
    if generations is not None:
        generations.interrupt()
    if stopping:
        host.kill()
        return
    try:
        if host.in_flight(rid):
            _stop_load(host, rid)
    except BaseException:
        host.kill()
        raise


def pull(
    host: ModelHost,
    request: dict[str, Any],
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    generations: Generations | None = None,
    late: tuple[float, str] | None = None,
) -> dict[str, Any]:
    """Whether a model is in its host's cache, after a download when
    ``request["download"]`` (``wfpy models pull`` and ``list --check``).
    Bounded by the host's ``load_timeout_s`` from the request, the time it
    spends downloading not counted, and its download by
    ``download_stall_s`` without progress (`_loaded_or_past`); an
    interrupt, from another thread (``generations``) or in this one, stops a
    download as a run's does. ``late``: the most an engine's own look may
    take, in place of ``load_timeout_s``, and what is said past it; the one
    after its download has as long."""
    spec = host.spec
    rid = host.register(on_event)
    stopping: list[bool] = []
    try:
        if generations is not None:
            generations.add(host, rid)
            if host.interrupted(rid):
                raise ModelHostInterrupted("interrupted before the request was sent")
        host.send(
            rid,
            request,
            timeout=spec.load_timeout_s,
            limit=spec.limit("load_timeout_s"),
        )
        most, said = late or (spec.load_timeout_s, None)
        pending, _ = _loaded_or_past(
            host, rid, lambda p: p.done, most, stopping, said, again=late is not None
        )
        if pending.interrupted and not pending.done:
            stopping.append(True)
            raise ModelHostInterrupted(_stop_load(host, rid, "the pull"))
        return host.result(rid)
    except BaseException as exc:
        if not isinstance(exc, Exception):
            _load_interrupted(host, rid, generations, stopping)
        raise
    finally:
        _drop(host, rid, generations)


def ask_hub(
    host: ModelHost,
    request: dict[str, Any],
    *,
    on_event: Callable[[dict[str, Any]], None] | None = None,
    generations: Generations | None = None,
) -> dict[str, Any]:
    """A question to the hub of models (``search``, ``inspect``), asked in a
    process of the host's that fetches no weight, within ``HUB_ANSWER_S``:
    past it, or at an interrupt, the question is cancelled and its process
    killed (`pull`'s ways)."""
    rid = host.register(on_event)
    stopping: list[bool] = []
    what = f"wfpy models {request.get('op')}"
    try:
        if generations is not None:
            generations.add(host, rid)
            if host.interrupted(rid):
                raise ModelHostInterrupted(f"{what} was interrupted before it was sent")
        host.send(rid, request, timeout=HUB_ANSWER_S, limit=f"{HUB_ANSWER_S:g} s")
        pending = host.wait_until(rid, lambda p: p.done or p.interrupted, HUB_ANSWER_S)
        if not pending.done and not pending.interrupted:
            stopping.append(True)
            spec = host.spec
            ended = _stop(host, rid, spec.cancel_grace_s, spec.limit("cancel_grace_s"))
            engine = request.get("engine") or {}
            # wfpy's own engine, which has no folder here, asks the hub alone.
            whose = "the hub's answer"
            if engine.get("folder"):
                whose = f"the answer of the engine '{engine['name']}'"
            raise ModelHostTimeout(
                f"{whose} took longer than {HUB_ANSWER_S:g} s, wfpy's bound on {what}; "
                "the question was stopped"
                + ("" if ended is not None else ", and the host with it")
                + ". Nothing was fetched"
            )
        if pending.interrupted and not pending.done:
            stopping.append(True)
            host.cancel(rid, timeout=CANCEL_WRITE_S, limit=f"{CANCEL_WRITE_S:g} s")
            raise ModelHostInterrupted(f"{what} was interrupted")
        return host.result(rid)
    except BaseException as exc:
        if not isinstance(exc, Exception):
            _load_interrupted(host, rid, generations, stopping)
        raise
    finally:
        _drop(host, rid, generations)


def _send(
    host: ModelHost,
    rid: int,
    message: dict[str, Any],
    clock: _Clock,
    generations: Generations | None,
    limit: str,
) -> None:
    """Send request ``rid``, known to the run first: an interrupt that came
    before it is not sent at all."""
    if generations is not None:
        generations.add(host, rid)
        if host.interrupted(rid):
            raise ModelHostInterrupted("the run was interrupted before the request was sent")
    host.send(rid, message, timeout=clock.to_the_end(), limit=f"the time left of {limit}")


def _drop(host: ModelHost, rid: int, generations: Generations | None) -> None:
    host.forget(rid)
    if generations is not None:
        generations.remove(host, rid)


def _stop(
    host: ModelHost, rid: int, grace_s: float, limit: str, until: list[float] | None = None
) -> dict[str, Any] | None:
    """Cancel request ``rid`` and wait for its end, the cancel's write
    included, ``grace_s`` in all: its reply (``ok`` when it ended anyway), or
    None when the host had to be killed. ``until`` gets the deadline."""
    deadline = time.monotonic() + grace_s
    if until is not None:
        until.append(deadline)
    host.cancel(rid, timeout=max(grace_s, 0.1), limit=limit)
    return _stopped(host, rid, deadline)


def _stopped(host: ModelHost, rid: int, deadline: float) -> dict[str, Any] | None:
    """The end of request ``rid``, cancelled, by ``deadline``; else the host
    is killed."""
    try:
        pending = host.wait_until(rid, lambda p: p.done, max(0.0, deadline - time.monotonic()))
    except ModelHostDied:
        return None
    if not pending.done:
        host.kill()
        return None
    if pending.error is not None:
        return None
    return pending.reply or {}


def _stop_interrupted(
    host: ModelHost, rid: int, grace_s: float, limit: str, until: list[float]
) -> None:
    """Stop request ``rid`` of a run interrupted in this thread: cancel it, or
    wait out the cancel already under way (``until``). One that never reached
    the host needs nothing; one written in part has killed it. An interrupt
    during that wait kills the host."""
    try:
        if until:
            _stopped(host, rid, until[0])
        elif host.in_flight(rid):
            _stop(host, rid, grace_s, limit)
    except BaseException:
        host.kill()
        raise


def host_python(table_python: str | None) -> str:
    """The interpreter of a host: its table's ``python``, else the variable
    ``WFPY_MODEL_PYTHON``, else wfpy's own."""
    return table_python or os.environ.get("WFPY_MODEL_PYTHON") or sys.executable


def host_python_source(table_python: str | None, table_where: str) -> str:
    """Where ``host_python`` found the interpreter, for a message."""
    if table_python:
        return table_where
    if os.environ.get("WFPY_MODEL_PYTHON"):
        return "the variable WFPY_MODEL_PYTHON"
    return "wfpy's own interpreter"
