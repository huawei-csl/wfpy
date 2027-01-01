"""A run's stop on Ctrl-C: the scheduler runs off the main thread.

``run()``, called on the main thread, builds the plan there and then runs it
on a thread of its own (``wfpy-run``); the main thread only waits for that
thread, and a Ctrl-C there is a request, never an exception inside the run.
For the time ``run()`` blocks the main thread, SIGINT's handler is one that
counts the request, put in place of whatever Python handler was there
(Python's own, asyncio's, a program's) and put back after; ``SIG_IGN`` and
``SIG_DFL`` are left as they are. A ``KeyboardInterrupt`` that reaches the
wait all the same (raised by another handler) is counted the same way. The
wait reads plain attributes and sleeps on a lock of its own: it takes no
lock that another thread can hold, so an interrupt at any point of it leaves
nothing held (``tests/test_run_interrupts.py``). An interrupt before the
handler is in place leaves the run as if it had never begun: nothing ran,
and its live files are gone.

The first request stops the run: a watcher thread (``wfpy-stop``) cancels
the run's generations (``Generations.interrupt``, the local ones and the
``http-media`` requests), and the scheduler submits nothing more; it waits for
the firings in flight, whose results are kept, and raises
``KeyboardInterrupt``, so that the run writes its record, its trace and its
checkpoint as a run that failed does. Within a second the watcher says, in one
line, which firings the run waits for.

The second request stops it at once (``hard_stop``): the run's generations
are cancelled, and the record and the trace are written as they stand (no
checkpoint: the plan is not between two firings), side by side with what
follows; every wait of the stop ends within ``STOP_WAITS_S`` of the second
request, and the main thread's own bound is ``END_S`` past it, ``LATE_S``
more where what follows the waits has begun; the last writes of ``wfpy run``
end by the same time (``RunControl.ends_by``). A line of either stop is
waited for ``LINE_WAIT_S`` at most (``_stdio_runtime.say_at_a_stop``), never
for a reader that has stopped reading. Under ``wfpy run``, where the
process is the run (``the_process_is_the_run``), the model hosts are killed
through their own path (which removes a download's partial files) and, side
by side with them, every other process wfpy started that is still its
descendant gets a SIGTERM, then a SIGKILL; the command then ends by SIGINT.
A library caller gets ``RunStopped`` at once, naming the firings left to
their threads: no process is signalled, the hosts are left to the registry's
rules (they end with the last run of the process), and another run of the
process keeps its hosts and its generations.

Nothing in this module may block the main thread on a lock another thread
holds, nor signal a process that is not wfpy's descendant: processes are
found by their parent (``/proc`` on Linux, ``ps`` elsewhere), and each is
checked to be the same process before it is signalled (on Linux by a
pidfd).
"""

from __future__ import annotations

import contextvars
import dataclasses
import os
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

from wfpy._failure_fields import fields_of
from wfpy._stdio_runtime import say_at_a_stop

if TYPE_CHECKING:
    from wfpy._viewer_files import ViewerFiles

#: The longest the main thread sleeps between two looks at the run: the
#: time a request takes to be seen when the signal woke another thread.
POLL_S = 0.05
#: One deadline the waits of a stop at once share, from the second request
#: (`RunControl.stop_deadline`): its wait for a record the run's thread is
#: writing, its wait for the firings closing at its look, its writes, and
#: the end of the processes, each cut at it. What it then does without a
#: wait (the writes given up, the ledger's line, the live files, its line)
#: has ``END_S``: the main thread returns ``STOP_WAITS_S + END_S`` after the
#: second request (`waited`), and the process ends.
STOP_WAITS_S = 1.5
#: What a stop at once has past ``STOP_WAITS_S`` for what follows its waits.
END_S = 0.5
#: How much longer the main thread waits for what follows the waits once it
#: has begun (`RunControl.ending`): no wait, but work a run's threads can
#: slow, when they keep the interpreter's lock busy (a firing making large
#: values), past ``END_S``; the ledger's line and the live files are what
#: it does first. All together, `RunControl.ends_by`: under ``wfpy run`` the
#: process has ended ``STOP_WAITS_S + END_S + LATE_S`` (3.0 s) after the
#: second request, whatever its reader or its disk does.
LATE_S = 1.0
#: What of ``LATE_S`` the main thread leaves the command under ``wfpy run``
#: for its own last writes (`cli._interrupted`), which end by the same time.
LAST_WRITES_S = 0.25

#: The interpreter's switch interval during a stop at once under ``wfpy
#: run``, whose process ends after it (`hard_stop`).
STOP_SWITCH_S = 0.0005
#: How long the processes wfpy started have between the SIGTERM and the
#: SIGKILL of a stop at once, within its deadline.
TERM_WAIT_S = 0.5
#: How long a stop at once waits, within its deadline, for a record the
#: run's own thread is writing already.
RECORD_WAIT_S = 0.5
#: How long the record writer of a stop at once waits, within its
#: deadline, for the firings that had ended at its look to have written
#: their end (`StopRequest.wait_for_closing`): a journal line and the
#: queueing of their outputs. Its writes have the rest.
CLOSING_WAIT_S = 0.5

#: Set by ``wfpy run`` around its ``run()`` (``the_process_is_the_run``):
#: the process is the run, and a stop at once may end what it started. A
#: library caller never sets it.
_PROCESS_IS_THE_RUN: contextvars.ContextVar[the_process_is_the_run | None] = (
    contextvars.ContextVar("wfpy_process_is_the_run", default=None)
)


class the_process_is_the_run:  # noqa: N801 - a context manager, read as a phrase
    """``with the_process_is_the_run(): run(...)``: what ``wfpy run`` says of
    its ``run()``. A stop at once then ends the model hosts and the
    processes the process started; without it, none. What it gives holds
    what ``wfpy run`` says at the end of a finished run beside its outputs:
    ``viewer_files``, the files its viewers were given, which ``run()`` puts
    there before the first firing (`_viewer_files.ViewerFiles`), and
    ``still_waiting``, a line for each ``if_`` that waits for what did not come
    (`_constructs.still_waiting`)."""

    def __init__(self) -> None:
        self.viewer_files: ViewerFiles | None = None
        self.still_waiting: list[str] = []
        self._claimed = False

    def claim(self) -> bool:
        """Whether the caller's run is the one ``wfpy run`` is: the first to
        ask, which ``run()`` does before the workflow's body runs, since that
        body, as a task, may start a run of its own."""
        first, self._claimed = not self._claimed, True
        return first

    def __enter__(self) -> the_process_is_the_run:
        self._token = _PROCESS_IS_THE_RUN.set(self)
        return self

    def __exit__(self, *exc: object) -> None:
        _PROCESS_IS_THE_RUN.reset(self._token)


def process_of_the_run() -> the_process_is_the_run | None:
    """What ``wfpy run`` entered around the run, on any thread that has the
    run's context; None in a library caller's process."""
    return _PROCESS_IS_THE_RUN.get()


def _sigint_pending() -> bool:
    """Whether a SIGINT has been sent to the process and no thread has taken
    it yet: the kernel may hand it to a thread a loaded machine has not run
    yet, while the firing's own child, which had it too, has already ended."""
    pending = getattr(signal, "sigpending", None)
    if pending is None:  # pragma: no cover - Windows
        return False
    try:
        return signal.SIGINT in pending()
    except OSError:  # pragma: no cover
        return False


#: How a firing ended (the events' ``outcome``, `_agent_firing_events`).
ENDED, FAILED, STOPPED = "ended", "failed", "stopped"


def error_line(error: BaseException) -> str:
    """The first line of what *error* says, or its type's name: what a
    firing's event and the run's record give of a firing's error."""
    text = str(error).strip() or type(error).__name__
    return text.splitlines()[0]


class Copies:
    """The files a firing copies into a parent's folder (a nested workflow's
    `File` output, `runner._streamed_output_path`), each written through a
    hidden part beside its name and renamed once whole.

    A firing the stop at once cuts writes nothing at its end, and under
    ``wfpy run`` its process ends before that end: the look that cuts it
    has its copies removed (`remove`, by `StopRequest.remove_cut_copies`,
    on a thread the stop waits for until its deadline), and from then on
    the firing makes no name. Under the guard are only the check of the cut and
    the note of a path, never a call into the file system, so that the
    stop's look never waits behind a disk that hangs: a part is noted, then
    created (`open`), a name noted, then renamed to (`place`), and the cut
    checked again after each, the file removed by the firing itself where
    the look came in between. A part is written through the file `open`
    returned, never by its name: a copy still being written once its part
    is removed writes into a file no folder holds. What the process can
    leave, ended between a rename and the check after it, is a name made
    after the look, with the firing's thread between two instructions."""

    def __init__(self, firing: Firing | None = None) -> None:
        self._firing = firing
        # Taken by the firing's thread and the stop at once's, around no
        # call that can block: re-entrant, so that a firing on the main
        # thread (`execute_plan` without `run()`, which has no stop at
        # once) cannot be left holding it.
        self._guard = threading.RLock()
        self.paths: list[str] = []

    def _cut(self) -> bool:
        return self._firing is not None and self._firing.cut

    def _noted(self, path: str) -> bool:
        """*path* noted for `remove`, unless the firing is cut."""
        with self._guard:
            if self._cut():
                return False
            self.paths.append(path)
            return True

    def open(self, part: str) -> Any:
        """The part's file, opened for writing, or None when the firing is
        cut: nothing is left."""
        if not self._noted(part):
            return None
        out = open(part, "wb")  # noqa: SIM115 - closed by the caller
        if self._cut():  # the look came while it was made
            out.close()
            _unlink(part)
            return None
        return out

    def place(self, part: str, name: str) -> bool:
        """Rename the whole *part* to *name*, unless the firing is cut: the
        part is removed then, and a name the rename made after the look.
        Whether *name* was made."""
        if not self._noted(name):
            _unlink(part)
            return False
        try:
            os.replace(part, name)
        except OSError:
            if self._cut():  # the look removed the part first
                return False
            raise
        if self._cut():  # the look came while it was renamed
            _unlink(name)
            return False
        return True

    def remove(self) -> None:
        """Every file of its copies, made or in part, gone: the firing did
        not happen, or was cut."""
        with self._guard:
            paths = list(self.paths)
        for path in paths:
            _unlink(path)


def _unlink(path: str) -> None:
    try:
        os.unlink(path)
    except OSError:
        pass


@dataclasses.dataclass(eq=False)
class Firing:
    """One firing of a run, as the run's record says it: its instance path
    from the run's root (a nested one's included), its fire number (the
    events' ``fire``), and how it ended, None while it runs. The record's
    ``firingsInFlight``, ``firingsLeftRunning`` and
    ``firingsFailedOrStopped`` are made of these same objects, so they agree
    by construction."""

    path: tuple[str, ...]
    fire: int
    actor: Any
    #: How it ended, settled once (`settle`): ``(outcome, error line,
    #: exception type, cut, fields)``, ``cut`` when the stop at once settled
    #: it, ``fields`` the error's (`_failure_fields.fields_of`).
    _end: dict[str, tuple[str, str | None, str | None, bool, dict[str, Any]]] = dataclasses.field(
        default_factory=dict
    )
    #: The tokens it has taken so far, ``(queue, value)`` in order (the
    #: runner's `_atomic_firing.taken`, the same list); None for a firing
    #: that takes none through it.
    tokens: list[tuple[Any, Any]] | None = None
    #: What it had taken when the stop at once cut it, ``{queueId, count}``
    #: as the trace's ``leftovers`` name a queue: its, not a queue's.
    taken: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The files it copies into a parent's folder (the runner's
    #: `_atomic_firing.copied`, the same object): removed by the look that
    #: cuts it (`cut_at_once`). None for a firing that copies none.
    copies: Copies | None = None
    #: What an agent's firing that failed, or that the first stop ended, had
    #: said and been told: its history gave these turns back with its tokens,
    #: and no resume reads them here. Each secret masked (`_agent_text`). Kept
    #: on the firing's own thread before its end is settled (the runner's
    #: `_keep_turns`), so that every list of the record says the same.
    turns: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def settle(self, outcome: str, error: BaseException | None = None) -> str:
        """How the firing ended, decided once: the first to say it (the
        firing's own end, or the stop at once's look, `cut_at_once`) wins,
        in one call into C, and every later reader gets the same. Returns
        the outcome settled."""
        said = (
            outcome,
            error_line(error) if error is not None and outcome != ENDED else None,
            type(error).__name__ if error is not None and outcome != ENDED else None,
            False,
            fields_of(error) if error is not None and outcome != ENDED else {},
        )
        return self._end.setdefault("end", said)[0]

    @property
    def outcome(self) -> str | None:
        end = self._end.get("end")
        return end[0] if end is not None else None

    @property
    def error(self) -> str | None:
        end = self._end.get("end")
        return end[1] if end is not None else None

    @property
    def error_type(self) -> str | None:
        end = self._end.get("end")
        return end[2] if end is not None else None

    @property
    def fields(self) -> dict[str, Any]:
        """What its error says in fields (`_failure_fields.fields_of`)."""
        end = self._end.get("end")
        return dict(end[4]) if end is not None else {}

    @property
    def cut(self) -> bool:
        """Whether the stop at once found it running: it was stopped, and
        whatever its end raises after is the stop's own doing."""
        end = self._end.get("end")
        return end is not None and end[3]

    @property
    def instance(self) -> str:
        return "/".join(self.path)

    def said(self) -> dict[str, Any]:
        """The record's entry: a firing that still runs when the record is
        written (a stop at once) is ``stopped``."""
        entry: dict[str, Any] = {
            "instance": self.instance,
            "entityInstanceName": self.path[-1] if self.path else "",
            "entityInstancePath": list(self.path),
            "fire": self.fire,
            "outcome": self.outcome or STOPPED,
        }
        if self.error is not None:
            entry["error"] = self.error
            entry.update(self.fields)
        if self.taken:
            entry["taken"] = [dict(queue) for queue in self.taken]
        if self.turns and self.outcome is not None and not self.cut:
            # One the look cut gave no turn back: its history has them.
            entry["turns"] = list(self.turns)
        return entry

    def note_taken(self) -> None:
        """What it has taken now, kept as `taken`: read by the look that
        cuts it, after which it takes no more (an action takes its tokens
        before its body, a tool or an agent on entry)."""
        counted: dict[str, dict[str, Any]] = {}
        nested = list(self.path[:-1])
        for queue, _value in list(self.tokens or ()):
            # A connection into a branch is one, whatever part of it the token
            # was on; the turns of a construct are no connection (`_constructs`).
            edge = getattr(queue, "edge_id", "")
            if edge is None and not queue.waits_at:
                continue
            qid = str(edge or getattr(queue, "id", queue))
            key = f"{'/'.join(nested)}:{qid}" if nested else qid
            entry = counted.setdefault(
                key,
                {"queueId": key, "count": 0, **({"instancePath": nested} if nested else {})},
            )
            entry["count"] += 1
        self.taken = list(counted.values())


class StopRequest:
    """The Ctrl-C's a run has had. ``level`` is their count: one stops the
    run when its firings in flight end, two stop it at once.

    A request is an append to a list (one call into C, whole or not at all),
    so that a handler run again inside itself, or an interrupt between two
    instructions of the waiting thread, never loses one. Read without a lock
    from every thread."""

    def __init__(self) -> None:
        self._requests: list[int] = []
        #: The firings running now, by a token of each: what the first stop
        #: waits for and names.
        self.firings: dict[object, Firing] = {}
        #: The firings that ended failed or stopped, in the order they
        #: ended: the run's record says them (``firingsFailedOrStopped``).
        self.not_well: list[Firing] = []
        #: The firings in flight when the first stop was seen (the
        #: watcher's look, which its line names): the run's record says
        #: them (``firingsInFlight``). None before a stop.
        self.in_flight: list[Firing] | None = None
        #: The firings that had ended at the stop at once's look and were
        #: still writing their end (`cut_at_once`, `wait_for_closing`), and
        #: those of them still writing it past `CLOSING_WAIT_S`: the record
        #: says them (``firingsStillClosing``), each with what it had taken.
        self.closing: list[tuple[object, Firing]] = []
        self.still_closing: list[Firing] = []
        #: The copies of the firings the look cut, removed after it
        #: (`remove_cut_copies`), within the stop's deadline: a removal is a
        #: call into the file system, which a disk that hangs holds.
        self.cut_copies: list[Copies] = []
        #: The read end of the pipe that ``signal.set_wakeup_fd`` writes a
        #: SIGINT's number to the moment it reaches the process, before the
        #: main thread runs its handler (`arrived`); None without one.
        self.arrivals: int | None = None
        #: The wakeup descriptor the process had before the run (a program's
        #: own: asyncio's, Twisted's, a Qt program's socket), which gets the
        #: byte of every signal but SIGINT that arrives during the run, as
        #: CPython would have written it (`_take`); None when it had none.
        self.forward_to: int | None = None
        self._arrived: list[int] = []

    @property
    def level(self) -> int:
        return len(self._requests)

    def arrived(self) -> bool:
        """Whether a SIGINT has reached the process, its handler run or not.
        A Ctrl-C to the process group ends a firing's own child at once,
        while the main thread may not have run the handler yet: the
        scheduler, which looks here, then starts no firing after it."""
        if self._arrived:
            return True
        self.drain()
        if not self._arrived and _sigint_pending():
            self._arrived.append(1)
        return bool(self._arrived)

    def drain(self) -> None:
        """Read what the pipe holds (`_take`). Two threads may read it at
        once (the scheduler's look, the watcher's): each takes the bytes it
        read, with no lock."""
        fd = self.arrivals
        while fd is not None:
            try:
                data = os.read(fd, 512)
            except OSError:  # nothing written (non-blocking), or closed
                return
            if not data:
                return
            self._take(data)

    def _take(self, data: bytes) -> None:
        """A SIGINT's byte is the run's; every other goes on to the
        program's own descriptor, written as CPython writes it: at once,
        never blocking, a full buffer or a closed descriptor ignored."""
        others = data.replace(bytes([signal.SIGINT]), b"")
        if len(others) < len(data):
            self._arrived.append(1)
        target = self.forward_to
        if others and target is not None:
            try:
                os.write(target, others)
            except OSError:
                pass

    def request(self) -> None:
        self._requests.append(1)

    def firing_started(self, path: list[str], actor: Any, fire: int) -> object:
        token = object()
        self.firings[token] = Firing(tuple(path), fire, actor)
        return token

    def firing_ended(
        self, token: object, outcome: str = ENDED, error: BaseException | None = None
    ) -> None:
        """A firing's end. A failed or stopped one is put in `not_well`
        before it leaves `firings`, so that a reader that copies `firings`
        and then `not_well` (`not_ended_well`) never misses it."""
        firing = self.firings.get(token)
        if firing is not None:
            # A firing the stop at once found running is its, `stopped`,
            # and in the stop's `left` already, whatever its end says.
            if firing.settle(outcome, error) != ENDED and not firing.cut:
                self.not_well.append(firing)
        self.firings.pop(token, None)

    def firing(self, token: object) -> Firing | None:
        return self.firings.get(token)

    def cut_at_once(self) -> list[Firing]:
        """The stop at once's one look: every firing running now is settled
        `stopped` by it (`Firing.settle`), and is the list it leaves running;
        one whose own end was settled first is not (it ended before the
        stop). After this, the kill of the run's processes cannot make one
        of them `failed`."""
        cut: Any = (STOPPED, None, None, True, {})
        left: list[Firing] = []
        closing: list[tuple[object, Firing]] = []
        for token, firing in self.firings.copy().items():
            if firing._end.setdefault("end", cut) is cut:
                firing.note_taken()
                if firing.copies is not None:
                    # Its copies into a parent's folder: none is queued, and
                    # the process may end before its own end removes them
                    # (`remove_cut_copies`, after the look: the look makes
                    # no call into the file system).
                    self.cut_copies.append(firing.copies)
                left.append(firing)
            else:
                closing.append((token, firing))
        # Ended before the look, and not yet out of `firings`: their outputs
        # and entries are being written (`wait_for_closing`).
        self.closing = closing
        return left

    def remove_cut_copies(self) -> None:
        """The copies of the firings the look cut, gone (`Copies.remove`)."""
        for copies in self.cut_copies:
            copies.remove()

    def wait_for_closing(self, bound_s: float) -> None:
        """Wait, *bound_s* at most, for the firings that had ended at the
        stop at once's look to have written their end (their entry, their
        outputs), so that the files of the stop hold each whole: what the
        look found. A firing it cut writes nothing (`cut_at_once`)."""
        deadline = time.monotonic() + bound_s
        while any(token in self.firings for token, _firing in self.closing):
            if time.monotonic() >= deadline:
                # Past the bound: what the files may hold of each only in
                # part, said in the record.
                still = [f for token, f in self.closing if token in self.firings]
                for firing in still:
                    firing.note_taken()
                self.still_closing = still
                return
            time.sleep(0.005)

    def not_ended_well(self, running: list[Firing] | None = None) -> list[Firing]:
        """Every firing of the run that failed or was stopped: those that
        ended so, in order, then *running* (the firings still running: a
        stop at once, which waits for none of them; by default those
        running now), each once. Read with no lock and no wait."""
        still = list(self.firings.copy().values()) if running is None else running
        ended = list(self.not_well)
        seen = {id(firing) for firing in ended}
        return ended + [firing for firing in still if id(firing) not in seen]


class RunStopped(KeyboardInterrupt):
    """A run stopped by Ctrl-C (a ``KeyboardInterrupt``).

    ``run_dir`` is the run's directory; ``at_once`` says the second Ctrl-C
    stopped it without waiting for its firings (no checkpoint: resume it at
    a step of its trace, ``steps`` the last), and ``left_running`` names the
    firings it left to their threads; ``finished`` says the run had ended,
    outputs and record written, before the stop could take hold, and
    ``outputs`` are its outputs then (``None`` otherwise). ``ends_by`` is
    when a stop at once has ended (``time.monotonic``), the last writes of
    ``wfpy run`` too; ``None`` for a stop that is not at once."""

    def __init__(
        self,
        run_dir: Path,
        *,
        at_once: bool = False,
        finished: bool = False,
        steps: int = 0,
        left_running: list[str] | None = None,
        outputs: dict[str, Any] | None = None,
        ends_by: float | None = None,
        resume_by: str | None = None,
        resumed_from_checkpoint: str | None = None,
    ) -> None:
        left = list(left_running or [])
        if at_once:
            what = f"run {run_dir.name} stopped at once (no checkpoint written)"
            if left:
                what += "; left running: " + ", ".join(left)
        elif finished:
            what = f"run {run_dir.name} had finished when it was interrupted"
        elif resume_by in (None, "checkpoint"):
            what = f"run {run_dir.name} stopped; its checkpoint is in {run_dir}"
        else:
            what = f"run {run_dir.name} stopped; no checkpoint a resume takes was written"
        super().__init__(what)
        self.run_dir = run_dir
        self.at_once = at_once
        self.finished = finished
        self.steps = steps
        self.left_running = left
        self.outputs = outputs
        self.ends_by = ends_by
        #: How the stopped run is resumed, as its record's ``resumeBy`` says
        #: (`_journal_runtime.resume_by`), and the checkpoint it was itself
        #: resumed from (``resumedFromCheckpoint``).
        self.resume_by = resume_by
        self.resumed_from_checkpoint = resumed_from_checkpoint


class RunControl:
    """What the caller's thread, the run's thread and the watcher share: plain
    attributes, each written by one side, and two locks used as wakers only
    (each acquired by the thread it wakes, released by the other)."""

    def __init__(self, stop: StopRequest, run_dir: Path, generations: Any) -> None:
        self.stop = stop
        self.run_dir = run_dir
        self.generations = generations
        self.done = False
        self.result: Any = None
        self.error: BaseException | None = None
        self.watcher_done = False
        self.hard_started = False
        self.hard_done = False
        self.hard_since: float | None = None
        #: The stop at once is past its waits, doing what follows them.
        self.ending = False
        self.steps = 0
        #: The firings a stop at once left running, by their paths.
        self.left_running: list[str] = []
        #: The same firings, for the run's record (``firingsLeftRunning``).
        self.left: list[Firing] = []
        #: Whether the process is the run (``wfpy run``): read on the
        #: caller's thread, where ``the_process_is_the_run`` was entered.
        self.owns_process = process_of_the_run() is not None
        #: Whether the run's body has begun; each of the two threads runs
        #: once, whatever count of them is started (``_launch``).
        self.began = False
        self._run_once = threading.Lock()
        self._watch_once = threading.Lock()
        self.launched = False
        #: Who writes the run's record: the run's thread, or a stop at once.
        self._record = threading.Lock()
        self.record_written = False
        self.record_by_run = False
        self._main_waker = threading.Lock()
        self._watch_waker = threading.Lock()
        #: Set by run(): writes the record and trace of a run stopped at once
        #: (when given True: the run's thread has not taken them), ends its
        #: live files, and returns the last step a resume can start at, as
        #: the files on disk say it (`_journal_runtime.resumable_step`).
        self.write_stopped: Callable[[bool, float], int] | None = None
        #: Set by run(): gives up on the record's and trace's writes past
        #: the stop's deadline (nothing half written left), and returns the
        #: step a resume can start at, as the files left on disk say it
        #: (`_journal_runtime.resumable_step`): 0, the run's start (its
        #: journal holds its inputs), when the trace is not on disk.
        self.cut_writes: Callable[[], int] | None = None
        #: The step a stop at once's record names (``resumableAtStep``), set
        #: where the record is written; None before.
        self.resumable_at: int | None = None
        #: How the run stopped at once is resumed (`_journal_runtime.resume_by`),
        #: read with its step; the checkpoint the run was resumed from.
        self.resume_by: str | None = None
        self.resumed_from_checkpoint: str | None = None
        #: Set by run(): removes the live files again at the end of a stop
        #: at once (a firing still running may have been writing one).
        self.clean_live: Callable[[], None] | None = None
        #: Set by run(): undoes what the run's setup did (its live files,
        #: ``WF_RUN_OUT_DIR``) when an interrupt came before it began.
        self.not_started: Callable[[], None] | None = None

    def stop_deadline(self) -> float:
        """When every wait of a stop at once has ended: ``STOP_WAITS_S``
        from the second request, as the main thread first saw it, or as
        the stop does, whichever looks first (``hard_since``): the main
        thread returns ``END_S`` after it."""
        if self.hard_since is None:
            self.hard_since = time.monotonic()
        return self.hard_since + STOP_WAITS_S

    def ends_by(self) -> float:
        """When a stop at once has ended, all of it: the last writes of
        ``wfpy run`` too (``RunStopped.ends_by``)."""
        return self.stop_deadline() + END_S + LATE_S

    def claim_record(self, *, by_run: bool) -> bool:
        """Whether the caller writes the run's record: one side only does."""
        if not self._record.acquire(blocking=False):
            return False
        self.record_by_run = by_run
        return True

    def wake(self) -> None:
        for waker in (self._main_waker, self._watch_waker):
            try:
                waker.release()
            except RuntimeError:
                pass  # not taken: its thread has not slept on it yet, or is awake


def in_force(stop: StopRequest | None) -> bool:
    """Whether a stop was asked for (the scheduler's look, between firings):
    a request counted, or a SIGINT that has reached the process and whose
    handler has not run yet (`StopRequest.arrived`)."""
    return stop is not None and (stop.level > 0 or stop.arrived())


def run_off_the_main_thread(body: Callable[[], Any], control: RunControl) -> Any:
    """``body()``, on a thread of its own when called on the main thread:
    the result it returns, or the exception it raised (the same object), or
    ``RunStopped`` when a Ctrl-C stopped it. Off the main thread, where no
    Ctrl-C arrives, ``body()`` itself."""
    if threading.current_thread() is not threading.main_thread():
        control.began = True
        return body()
    stop = control.stop
    waiting = sys._getframe()
    previous: Any = None

    def _in_the_run(frame: Any) -> bool:
        while frame is not None:
            if frame is waiting:
                return True
            frame = frame.f_back
        return False

    def _on_sigint(signum: int, frame: Any) -> None:
        if _in_the_run(frame):
            stop.request()
            return
        # Left in place after the run (an exception raised from outside into
        # the `finally` below, before it put the previous one back): the
        # previous one, from now on.
        signal.signal(signal.SIGINT, previous)
        if callable(previous):
            previous(signum, frame)

    _on_sigint._wfpy_over = lambda: not _in_the_run(sys._getframe())  # type: ignore[attr-defined]

    # An interrupt before ours is in place is the previous handler's: it
    # leaves this function before anything was started, and `run()` undoes
    # its setup (`RunControl.not_started`). From the moment ours is in place
    # a Ctrl-C is a request, the threads' start included (`_launch`).
    previous = signal.getsignal(signal.SIGINT)
    pipe: tuple[int, int] | None = None
    wakeup_before: int | None = None
    try:
        if callable(previous):
            try:
                signal.signal(signal.SIGINT, _on_sigint)
            except ValueError:  # pragma: no cover - not the main interpreter
                pass
            else:
                # A SIGINT's number, written by the C handler the moment it
                # arrives (`StopRequest.arrived`).
                pipe = _arrival_pipe()
                if pipe is not None:
                    _forget_in_a_forked_child()
                    try:
                        wakeup_before = signal.set_wakeup_fd(pipe[1])
                    except ValueError:  # pragma: no cover - not the main interpreter
                        pass
                    else:
                        _IN_PLACE[pipe[1]] = wakeup_before
                        stop.forward_to = wakeup_before if wakeup_before >= 0 else None
                        stop.arrivals = pipe[0]
        # The wait: each KeyboardInterrupt that reaches it is a request (with
        # ours in place, none does unless another thread's code raises one).
        # It is written here, not in a function of its own, whose entry
        # would be a point outside the handlers; one that comes while a
        # request is being counted is counted by the outer handler.
        while True:
            try:
                try:
                    if not control.launched:
                        _launch(body, control)
                    if waited(control):
                        break
                except KeyboardInterrupt:
                    stop.request()
            except KeyboardInterrupt:
                stop.request()
    finally:
        if wakeup_before is not None:
            # The program's descriptor, put back. Its ``warn_on_full_buffer``
            # is not: Python has no call that reads it, and every call that
            # tells the descriptor sets it, so it is the default (True,
            # asyncio's) after a run. A program that set False (trio does)
            # and whose buffer is full then sees CPython's "Exception ignored
            # while trying to write to the signal wakeup fd" for each signal
            # after the run, where it saw nothing (held by
            # `test_a_program_s_quiet_descriptor_is_put_back_with_the_default_flag`).
            signal.set_wakeup_fd(wakeup_before)
            wakeup_before = None
        elif pipe is not None:
            # An interrupt as the pipe was put in place: the process's own,
            # if the pipe is not there yet. One that came as `set_wakeup_fd`
            # returned (with the run's handler in place, only an exception
            # of another thread's raises there) lost the descriptor it
            # returned: none is put back.
            current = signal.set_wakeup_fd(-1)
            if current != pipe[1]:
                signal.set_wakeup_fd(current)
        if signal.getsignal(signal.SIGINT) is _on_sigint:
            signal.signal(signal.SIGINT, previous)
        if pipe is not None:
            _IN_PLACE.pop(pipe[1], None)
            # What came before the descriptor was put back goes on to it.
            stop.drain()
            stop.forward_to = None
            _close_arrivals(pipe, stop, control)
    return outcome(control)


#: The wakeup descriptor of each run in place, by its pipe's write end: the
#: one the process had before it (`_forget_in_a_forked_child`).
_IN_PLACE: dict[int, int] = {}
_AT_FORK: list[bool] = []


def _forget_in_a_forked_child() -> None:
    """Have the child of a fork during a run (a firing's helper,
    ``multiprocessing``'s fork start, a thread's fork) take the wakeup
    descriptor the process had before the run: with the run's pipe, a
    SIGINT sent to the child alone wrote its byte into the run's pipe, and
    the run read it as its own Ctrl-C. Registered once in a process. The
    child's SIGINT handler is the run's, which, outside the run's wait, is
    the previous handler (Python's: the helper is interrupted). A fork
    that runs no Python's after-fork hooks (a C library's own ``fork()``,
    ``_posixsubprocess`` between its fork and its exec) keeps the run's
    pipe until it execs."""
    if _AT_FORK or not hasattr(os, "register_at_fork"):
        return
    _AT_FORK.append(True)

    def in_the_child() -> None:
        try:
            current = signal.set_wakeup_fd(-1)
        except ValueError:  # pragma: no cover - not the main interpreter
            return
        before = _IN_PLACE.get(current)
        try:
            signal.set_wakeup_fd(current if before is None else before)
        except (ValueError, OSError):  # pragma: no cover
            pass
        _IN_PLACE.clear()

    os.register_at_fork(after_in_child=in_the_child)


def _arrival_pipe() -> tuple[int, int] | None:
    """A pipe for ``signal.set_wakeup_fd``, both ends non-blocking; None
    where none can be made."""
    try:
        read, write = os.pipe()
    except OSError:
        return None
    for fd in (read, write):
        os.set_blocking(fd, False)
    return read, write


def _close_arrivals(pipe: tuple[int, int], stop: StopRequest, control: RunControl) -> None:
    """The pipe's write end closed; its read end too once the run's thread
    has ended (a run stopped at once leaves it running, and it still looks
    at `StopRequest.arrived`: a descriptor closed under it could be another
    file's by then, so it is left open)."""
    os.close(pipe[1])
    if control.done or not control.launched:
        stop.arrivals = None
        os.close(pipe[0])


def _launch(body: Callable[[], Any], control: RunControl) -> None:
    """Start the watcher and the run's thread. Called again when an
    interrupt cut it short: each thread's work is claimed by the first of
    its kind to begin, and another returns at once."""
    control._main_waker.acquire(False)
    control._watch_waker.acquire(False)
    context = contextvars.copy_context()
    try:
        threading.Thread(target=_watch, args=(control,), name="wfpy-stop", daemon=True).start()
        threading.Thread(
            target=_run_body, args=(body, control, context), name="wfpy-run", daemon=True
        ).start()
    except Exception:
        # A thread that cannot start ("can't start new thread"): the run's
        # body never runs, and a watcher that did start ends at once. The
        # error reaches the caller, and run() undoes its setup.
        control.done = True
        control.wake()
        raise
    control.launched = True


def _run_body(body: Callable[[], Any], control: RunControl, context: contextvars.Context) -> None:
    if not control._run_once.acquire(blocking=False):
        return
    control.began = True
    try:
        control.result = context.run(body)
    except BaseException as exc:  # noqa: BLE001 - handed to the caller as it is
        control.error = exc
    finally:
        control.done = True
        control.wake()


def waited(control: RunControl) -> bool:
    """The main thread's wait, until the run's thread and the watcher have
    ended, or a stop at once is done (or past ``STOP_WAITS_S + END_S``,
    whose waits end by ``STOP_WAITS_S``; ``LATE_S`` more where it is doing
    what follows them, less, under ``wfpy run``, what the command's own last
    writes have of it): whether it has. Reads plain attributes, sleeps on
    its own waker, takes no other lock."""
    late_s = LATE_S - (LAST_WRITES_S if control.owns_process else 0.0)
    while True:
        if control.hard_started or control.stop.level >= 2:
            # Bounded from the first look, whether or not the watcher has
            # begun the stop yet.
            if control.hard_since is None:
                control.hard_since = time.monotonic()
            if control.hard_started and control.hard_done:
                return True
            past = time.monotonic() - control.hard_since - STOP_WAITS_S - END_S
            if past > 0 and not (control.ending and past < late_s):
                return True
            if not control.hard_started and control.done and control.watcher_done:
                return True
        elif control.done and control.watcher_done:
            return True
        control._main_waker.acquire(True, POLL_S)


def outcome(control: RunControl) -> Any:
    """What ``run()`` gives its caller once the wait has returned."""
    stop = control.stop
    if not control.done or control.hard_started:
        raise RunStopped(
            control.run_dir,
            at_once=True,
            steps=control.steps,
            left_running=control.left_running,
            ends_by=control.ends_by(),
            resume_by=control.resume_by,
            resumed_from_checkpoint=control.resumed_from_checkpoint,
        )
    error = control.error
    control.error = None
    try:
        if isinstance(error, KeyboardInterrupt):
            # As its record says it is resumed (`resumeBy`): from its
            # checkpoint, or, where none could be written, as a stop at once.
            raise RunStopped(
                control.run_dir,
                steps=control.resumable_at or 0,
                resume_by=control.resume_by,
                resumed_from_checkpoint=control.resumed_from_checkpoint,
            ) from error
        if error is not None:
            raise error
        if stop.level:
            raise RunStopped(control.run_dir, finished=True, outputs=control.result)
        return control.result
    finally:
        error = None


# ── The watcher ──────────────────────────────────────────────────────────


def _watch(control: RunControl) -> None:
    """Act on the requests: the first cancels the run's generations and says
    what the run waits for, the second stops it at once."""
    if not control._watch_once.acquire(blocking=False):
        return
    said = False
    try:
        while True:
            level = control.stop.level
            if level >= 2 and not control.done:
                control.hard_started = True
                hard_stop(control)
                control.hard_done = True
                return
            if level >= 1 and not said:
                said = True
                # One look before the cancel: what the line names, and
                # whether the run was still going. A generation the cancel
                # ends at once (and a run that then ends) is still named,
                # as the record's `firingsInFlight` names it.
                going = not control.done
                in_flight = list(control.stop.firings.copy().values())
                control.stop.in_flight = in_flight
                if control.generations is not None:
                    try:
                        # A question's cancel ends its prompt's line itself,
                        # before the stop's line.
                        control.generations.interrupt()
                    except Exception:  # noqa: BLE001 - the stop goes on
                        pass
                if going:
                    _say_waiting(in_flight)
            if control.done:
                return
            # A program's own signals go on to its descriptor within a poll.
            control.stop.drain()
            control._watch_waker.acquire(True, POLL_S)
    finally:
        control.watcher_done = True
        try:
            control._main_waker.release()
        except RuntimeError:
            pass


#: What each kind of firing is, for the line of the first stop.
def describe(actor: Any) -> str:
    kind = getattr(actor, "kind", "")
    if kind == "external":
        return "a tool"
    if kind == "agent":
        spec = getattr(getattr(actor, "meta", None), "agent_spec", None)
        transport = str(getattr(spec, "transport", None) or "http").strip().lower()
        if transport in ("local", "http-media"):
            return "a generation, cancelled"
        return f"an agent on {transport}"
    if kind == "streamblocks":
        return "a streamblocks run"
    if kind == "viewer":
        return "a viewer"
    if kind in ("control-if", "control-loop"):
        return "an if_" if kind == "control-if" else "a loop"
    return "an action"


def _say_waiting(firings: list[Firing]) -> None:
    """The first stop's line: the firings in flight at its look."""
    if not firings:
        return
    names = ", ".join(f"{f.instance} ({describe(f.actor)})" for f in firings[:6])
    if len(firings) > 6:
        names += f" and {len(firings) - 6} more"
    say_at_a_stop(f"wfpy: stopping: waiting for {names} to end; press Ctrl-C again to stop at once")


# ── A stop at once ───────────────────────────────────────────────────────


def hard_stop(control: RunControl) -> None:
    """The second Ctrl-C: cancel the run's generations, write the record and
    the trace as they stand, on a thread of their own; under ``wfpy run``
    (``control.owns_process``), side by side with that write, end the model
    hosts and wfpy's other descendants. Every wait ends by one deadline
    (`RunControl.stop_deadline`), and what follows has ``END_S`` before the
    main thread returns: the writes given up past it, the ledger's line,
    the live files gone, and the line that says so. A step that fails does
    not stop the next."""
    deadline = control.stop_deadline()
    if control.owns_process:
        # The process ends after this stop: a short switch interval, so that
        # the stop's many short waits (a file opened, written, removed) are
        # not each made as long as the default interval (5 ms) by the run's
        # threads still busy (a large token written or made).
        sys.setswitchinterval(STOP_SWITCH_S)
    left = control.stop.cut_at_once()
    control.left_running = [f"{f.instance} ({describe(f.actor)})" for f in left]
    control.left = left
    if control.stop.in_flight is None:  # both requests seen at one look
        control.stop.in_flight = list(left)
    claimed = control.claim_record(by_run=False)
    if control.generations is not None:
        try:
            control.generations.interrupt()
        except Exception:  # noqa: BLE001
            pass
    # The record and the trace are written on a thread of their own, side by
    # side with the end of the processes, and waited for until the deadline:
    # a disk that does not keep up neither keeps the processes running nor
    # holds the stop past its bound.
    # The cut firings' copies removed on a thread of their own, waited for
    # until the deadline as the writes are: a disk that hangs in a removal
    # holds that thread, never the stop.
    removing = threading.Thread(
        target=control.stop.remove_cut_copies, name="wfpy-stop-copies", daemon=True
    )
    remover: threading.Thread | None = removing
    try:
        removing.start()
    except RuntimeError:  # "can't start new thread"
        remover = None
        control.stop.remove_cut_copies()
    written: list[int] = []
    writer = _start_writing(control, claimed, written, deadline)
    ender = None
    if control.owns_process:
        # On a thread of its own too: its reads of the process table are
        # many short waits, each of which a thread of the run that keeps the
        # interpreter's lock busy (a large token written or made) can make
        # last up to the interpreter's switch interval, so that the table of
        # a machine of many processes takes seconds. Past the deadline the
        # process ends all the same, and what it started ends with it (the
        # warden, the host's watch).
        ender = threading.Thread(
            target=end_the_processes, args=(deadline,), name="wfpy-stop-end", daemon=True
        )
        try:
            ender.start()
        except RuntimeError:  # "can't start new thread"
            ender = None
            end_the_processes(deadline)
    for waited_for in (remover, writer, ender):
        while waited_for is not None and waited_for.is_alive() and time.monotonic() < deadline:
            waited_for.join(min(POLL_S, max(0.0, deadline - time.monotonic())))
    control.ending = True
    if control.clean_live is not None:
        # First: a few removals, which nothing that follows needs.
        try:
            control.clean_live()
        except Exception:  # noqa: BLE001
            pass
    if writer is not None:
        alive = writer.is_alive()
        # Read once, before the cut: a writer in its record's write at the
        # deadline has that write given up by the cut and returns, its step
        # counted, while the cut waits for the write to end; its record is
        # not on disk all the same, and the line says so as the ledger does.
        wrote = bool(written)
        if wrote:
            control.steps = written[0]
        elif control.cut_writes is not None:
            # Past its bound, or ended by an error it said: the writes given
            # up, and the ledger's line appended as the folder then stands.
            try:
                control.steps = control.cut_writes()
            except Exception:  # noqa: BLE001 - the stop still ends
                pass
        if not wrote and alive and not (control.run_dir / "run.wf-run.json").is_file():
            say_at_a_stop(
                f"wfpy: the run's record and trace were not written within {STOP_WAITS_S} s "
                "(STOP_WAITS_S of a stop at once: a slow disk, or a trace too large to "
                "write in it): what was not written is left out, nothing half written is "
                "kept, and the run's journal holds every firing that ended"
            )


def _start_writing(
    control: RunControl, claimed: bool, written: list[int], deadline: float
) -> threading.Thread | None:
    """``control.write_stopped(claimed, deadline)`` on a thread of its own,
    after, where the run's thread holds the record, a wait of
    ``RECORD_WAIT_S`` at most for it to write it; its count of steps
    appended to ``written`` when it returns; written here, at once, when no
    thread can be started. None when there is nothing to write."""
    write = control.write_stopped
    if write is None:
        return None

    def _write() -> None:
        try:
            if not claimed:
                # The run's thread is writing it: give it a moment.
                until = min(time.monotonic() + RECORD_WAIT_S, deadline)
                while not control.record_written and time.monotonic() < until:
                    time.sleep(0.01)
            written.append(write(claimed, deadline))
        except Exception as exc:  # noqa: BLE001 - the processes still end
            from wfpy._run_artifacts import WritesGivenUp

            if isinstance(exc, WritesGivenUp):
                return  # past the deadline: `hard_stop` says the writes given up
            say_at_a_stop(f"wfpy: the run's record was not written: {exc}")

    writer = threading.Thread(target=_write, name="wfpy-stop-record", daemon=True)
    try:
        writer.start()
    except RuntimeError:  # "can't start new thread": the write, unbounded
        _write()
        return None
    return writer


def end_the_processes(deadline: float) -> None:
    """What ``wfpy run`` started, when the process is the run: each model
    host killed through its own path, on a thread of its own (it removes
    a download's partial files, and may wait for the host's end), and side
    by side with them every other descendant of this process, the hosts'
    own trees left to the hosts' path; waited for until *deadline* (a
    process the SIGTERM leaves gets its SIGKILL by then)."""
    hosts: list[Any] = []
    try:
        from wfpy import _model_host_client

        hosts = _model_host_client.REGISTRY.hosts()
    except Exception:  # noqa: BLE001 - the other processes still end
        pass
    pids = (getattr(getattr(host, "_proc", None), "pid", None) for host in hosts)
    spared = {pid for pid in pids if pid}
    killers = [
        threading.Thread(
            target=_kill_host, args=(host, deadline), name="wfpy-stop-host", daemon=True
        )
        for host in hosts
    ]
    for killer in killers:
        killer.start()
    term_wait_s = min(TERM_WAIT_S, max(0.0, deadline - time.monotonic() - 0.1))
    if end_descendants(term_wait_s, spare=spared) is None:
        say_at_a_stop(
            "wfpy: the processes this run started could not be listed: none of them was ended"
        )
    for killer in killers:
        killer.join(max(0.0, deadline - time.monotonic()))


def _kill_host(host: Any, by: float) -> None:
    try:
        host.kill(by=by)
    except Exception:  # noqa: BLE001 - the other hosts still end
        pass


def end_descendants(
    term_wait_s: float = TERM_WAIT_S, spare: set[int] | frozenset[int] = frozenset()
) -> list[int] | None:
    """SIGTERM, then SIGKILL after ``term_wait_s``, every process that is a
    descendant of this one now, found by its parent, but those of ``spare``
    and their descendants; each checked to be the same process before it is
    signalled. The pids signalled; None when the processes could not be
    listed (nothing signalled)."""
    if os.name != "posix":  # pragma: no cover - Windows is not tested
        return []
    me = os.getpid()
    table = _process_table()
    if table is None:
        return None
    first = _Targets(table, _descendants(table, me, spare))
    first.send(signal.SIGTERM)
    deadline = time.monotonic() + term_wait_s
    while time.monotonic() < deadline:
        now = _process_table()
        if now is None or not first.alive(now):
            break
        time.sleep(0.02)
    now = _process_table()
    if now is not None:
        # Those still running, and any the first ones started meanwhile.
        later = _Targets(now, [p for p in _descendants(now, me, spare) if p not in first.pids])
        first.send(signal.SIGKILL, now)
        later.send(signal.SIGKILL)
        later.close()
    first.close()
    return sorted(first.pids)


#: pid -> (parent pid, state, start time), as ``/proc`` or ``ps`` says them.
_Table = dict[int, tuple[int, str, str]]


def _process_table() -> _Table | None:
    """Every process: on Linux from ``/proc`` (the start time in clock ticks
    since boot), elsewhere by ``ps`` (to the second). None if neither can
    be read: a container with no ``ps`` and no ``/proc``."""
    if sys.platform.startswith("linux") and os.path.isdir("/proc/self"):
        table = _proc_table()
        if table is not None:
            return table
    return _ps_table()


def _proc_table() -> _Table | None:
    try:
        names = os.listdir("/proc")
    except OSError:
        return None
    table: _Table = {}
    for name in names:
        if not name.isdigit():
            continue
        try:
            with open(f"/proc/{name}/stat", "rb") as f:
                raw = f.read()
        except OSError:
            continue  # gone meanwhile
        # The command, in parentheses, may hold anything: the fields are
        # after its last closing one.
        fields = raw[raw.rfind(b")") + 2 :].split()
        try:
            table[int(name)] = (int(fields[1]), fields[0].decode(), fields[19].decode())
        except (IndexError, ValueError):
            continue
    return table


def _ps_table() -> _Table | None:
    try:
        proc = subprocess.Popen(
            # `-ww`: no line cut to a width (COLUMNS, a terminal's).
            ["ps", "-ww", "-A", "-o", "pid=", "-o", "ppid=", "-o", "stat=", "-o", "lstart="],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            env={**os.environ, "LC_ALL": "C"},
        )
    except OSError:
        return None
    try:
        out, _ = proc.communicate(timeout=2.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.communicate()
        return None
    table: _Table = {}
    for line in out.decode("utf-8", "replace").splitlines():
        parts = line.split(None, 3)
        if len(parts) < 4:
            continue
        try:
            pid, ppid = int(parts[0]), int(parts[1])
        except ValueError:
            continue
        if pid == proc.pid:
            continue
        table[pid] = (ppid, parts[2], parts[3].strip())
    return table


def _descendants(
    table: _Table, root: int, spare: set[int] | frozenset[int] = frozenset()
) -> list[int]:
    children: dict[int, list[int]] = {}
    for pid, (ppid, _state, _start) in table.items():
        children.setdefault(ppid, []).append(pid)
    found: list[int] = []
    todo = [pid for pid in children.get(root, []) if pid not in spare]
    while todo:
        pid = todo.pop()
        if pid in found or pid == root:
            continue
        found.append(pid)
        todo.extend(child for child in children.get(pid, []) if child not in spare)
    return found


class _Targets:
    """Processes to signal, each as the table saw it: its parent and its
    start. On Linux, a pidfd of each, opened and then checked against the
    table again: a signal sent through it reaches that process, or none."""

    def __init__(self, table: _Table, pids: list[int]) -> None:
        self.seen = {pid: table[pid] for pid in pids if not table[pid][1].startswith("Z")}
        self.pids = set(self.seen)
        self._fds: dict[int, int] = {}
        if hasattr(os, "pidfd_open") and hasattr(signal, "pidfd_send_signal"):
            for pid in list(self.seen):
                try:
                    self._fds[pid] = os.pidfd_open(pid)
                except OSError:
                    self.seen.pop(pid, None)
            if self._fds:
                again = _process_table()
                for pid in list(self._fds):
                    if again is None or not _same(again, pid, self.seen.get(pid)):
                        os.close(self._fds.pop(pid))
                        self.seen.pop(pid, None)

    def send(self, sig: int, table: _Table | None = None) -> None:
        """Signal each process: through its pidfd, or after checking that the
        table (``table``, else a new one) shows the same process."""
        check = None
        if any(pid not in self._fds for pid in self.seen):
            check = table if table is not None else _process_table()
        for pid, seen in list(self.seen.items()):
            fd = self._fds.get(pid)
            try:
                if fd is not None:
                    if not _exited(fd):
                        signal.pidfd_send_signal(fd, sig)
                elif check is not None and _same(check, pid, seen):
                    os.kill(pid, sig)
            except (ProcessLookupError, PermissionError, OSError):
                pass

    def alive(self, table: _Table) -> bool:
        for pid, seen in self.seen.items():
            fd = self._fds.get(pid)
            if fd is not None:
                if not _exited(fd) and not _zombie(table, pid, seen):
                    return True
            elif _same(table, pid, seen) and not _zombie(table, pid, seen):
                return True
        return False

    def close(self) -> None:
        for fd in self._fds.values():
            try:
                os.close(fd)
            except OSError:
                pass
        self._fds.clear()


def _same(table: _Table, pid: int, seen: tuple[int, str, str] | None) -> bool:
    now = table.get(pid)
    return seen is not None and now is not None and (now[0], now[2]) == (seen[0], seen[2])


def _zombie(table: _Table, pid: int, seen: tuple[int, str, str]) -> bool:
    now = table.get(pid)
    return now is None or now[1].startswith("Z") or (now[0], now[2]) != (seen[0], seen[2])


def _exited(fd: int) -> bool:
    """Whether the process of a pidfd has exited (its fd reads as ready)."""
    try:
        ready, _, _ = select.select([fd], [], [], 0)
    except (OSError, ValueError):
        return True
    return bool(ready)
