"""A Ctrl-C in a wait of the model host client leaves nothing held.

The main thread waits on a model host: ``wfpy models pull`` and ``wfpy
models list --check`` run there, the closing of the hosts at the process's
exit, and a firing of ``execute_plan`` called on the main thread without
``run()`` (``run()`` itself runs the plan on a thread of its own, and a
firing of a ``loop()`` or ``if_()`` body with it). A ``KeyboardInterrupt`` is raised
between any two instructions of that thread. Raised inside
``threading.Condition.wait`` after it has given its lock up, it made the
``with`` around the wait release a lock it did not hold: ``RuntimeError:
cannot release un-acquired lock`` replaced the interrupt, which wfpy then
took for an ordinary error and cancelled nothing. Raised just after a lock
was taken, it left the lock held, and the host's reader blocked for ever at
its next mark.

The first test raises the interrupt at each point of each wait in turn where
CPython handles a signal (``sys.settrace`` with opcode events, and
``sys.setprofile``'s return from a function of C): every point a signal can
land on, deterministically. The second sends real SIGINTs from another
process into ``ModelHost.wait_until``, the way a terminal does.
"""

from __future__ import annotations

import _thread
import contextlib
import dis
import gc
import os
import subprocess
import sys
import textwrap
import threading
import time
import types
from pathlib import Path
from typing import Any, Callable

import pytest

from wfpy import _generation_runtime as gen
from wfpy import _model_host_client as client
from wfpy._generation_progress import Looking, Progress

#: The longest a check may take: each is microseconds when nothing is held,
#: and for ever when something is.
BOUND_S = 10.0


class _Injected(KeyboardInterrupt):
    """The interrupt raised at a point a signal is handled."""


#: The instructions after which CPython handles a pending signal: a call,
#: and a backward jump; and a frame's entry. From Python 3.11 on, a call
#: from Python to a Python function has no check as it returns, but one into
#: C that calls Python (a ``__hash__``) has, and a tracer cannot tell the two
#: apart: the points after every call are a few more than a signal can land
#: on, never fewer.
_CALLS = {
    name for name in dis.opname if name.startswith("CALL") and not name.startswith("CALL_INTRINSIC")
}
_BACKWARD = {
    name
    for name in dis.opname
    if name in ("JUMP_BACKWARD", "JUMP_ABSOLUTE") or name.startswith("POP_JUMP_BACKWARD")
}

_HANDLERS: dict[types.CodeType, list[tuple[int, int, int]]] = {}


def _handler(code: types.CodeType, offset: int) -> int | None:
    """The handler of the exception table of ``code`` that an exception at
    ``offset`` goes to (None: none; always None before Python 3.11, whose
    blocks are pushed and popped by instructions)."""
    if code not in _HANDLERS:
        entries = getattr(dis.Bytecode(code), "exception_entries", [])
        _HANDLERS[code] = [(e.start, e.end, e.target) for e in entries]
    for start, end, target in _HANDLERS[code]:
        if start <= offset < end:
            return target
    return None


#: False while a case waits for a thread of its own (`_no_points`).
_counting = True


def _no_points(call: Callable[[], None]) -> None:
    """``call`` with no point counted and no interrupt raised: a case's own
    wait for a thread, as long as that thread takes."""
    global _counting
    _counting = False
    try:
        call()
    finally:
        _counting = True


def _interrupt_at(n: int, action: Callable[[], Any]) -> tuple[bool, BaseException | None]:
    """Run ``action`` with a KeyboardInterrupt raised at the ``n``-th point
    of it where CPython handles a pending signal (none if ``n`` is 0): a
    frame's entry, the instruction after a call or a backward jump, and the
    return of a function of C. The count of points is in
    ``_interrupt_at.points``. Whether it was raised, and what ``action``
    raised.

    A point is an ``opcode`` event of ``sys.settrace``: raised there, the
    exception is the one a signal handler raises as that instruction
    begins, the previous one done. Not every instruction is a point: one a
    signal cannot land on (the loads that begin the exit of a ``with``)
    would show a fault no Ctrl-C can make. A point is also a ``c_return``
    event of ``sys.setprofile``: raised there, the exception is the call's
    own, its work done, as CPython raises a signal handled as a call into C
    ends. The two differ where the call ends a block: from Python 3.14 a
    ``with`` calls ``__enter__`` as a call of its own, and an interrupt as
    it returns is outside the ``with``, the lock taken."""
    points = 0
    hit = False

    # Its own calls (the tracer's and the profiler's setting) are no points.
    own = sys._getframe()

    def profiler(frame: types.FrameType, event: str, arg: Any) -> None:
        nonlocal points, hit
        if event == "c_return" and frame is not own and _counting:
            points += 1
            if points == n:
                hit = True
                raise _Injected()

    # Per frame: the instruction before, and its offset.
    before: dict[int, tuple[str, int] | None] = {}

    def tracer(frame: types.FrameType, event: str, arg: Any) -> Any:
        nonlocal points, hit
        if not _counting:
            return tracer
        # On every event: Python 3.13 drops it, set on the call alone, for
        # the frames a C function calls.
        frame.f_trace_opcodes = True
        if event == "call":
            before[id(frame)] = None
            return tracer
        if event == "return":
            before.pop(id(frame), None)
            return tracer
        if event != "opcode":
            return tracer
        last = before.get(id(frame))
        code = frame.f_code
        before[id(frame)] = (dis.opname[code.co_code[frame.f_lasti]], frame.f_lasti)
        # Raised here, the exception is this instruction's; a signal handled
        # as a call ends raises it as the call's, from Python 3.11 by the
        # call's place in the exception table. Where the two places have
        # different handlers (a call that ends a ``try``), this is no point:
        # the return of a function of C is (``profiler``).
        after_call = last is not None and last[0] in _CALLS
        if after_call and _handler(code, last[1]) != _handler(code, frame.f_lasti):
            after_call = False
        # A backward jump checks as it jumps; one not taken (Python 3.11's
        # conditional ones) checks nothing.
        jumped_back = last is not None and last[0] in _BACKWARD and frame.f_lasti < last[1]
        if last is None or after_call or jumped_back:
            points += 1
            if points == n:
                hit = True
                raise _Injected()
        return tracer

    previous = sys.gettrace()
    previous_profile = sys.getprofile()
    # No collection during the action: one would run finalizers and weakref
    # callbacks there (a thread of an earlier pass leaving threading's
    # WeakSet of threads), whose points are not the wait's, and an interrupt
    # raised in one is ignored as unraisable.
    collecting = gc.isenabled()
    gc.collect()
    gc.disable()
    sys.setprofile(profiler)
    sys.settrace(tracer)
    try:
        action()
        raised = None
    except BaseException as exc:  # noqa: BLE001 - what the action raised is the result
        raised = exc
    finally:
        sys.settrace(previous)
        sys.setprofile(previous_profile)
        if collecting:
            gc.enable()
    _interrupt_at.points = points  # type: ignore[attr-defined]
    return hit, raised


def _opcode_events_work() -> bool:
    def probe() -> int:
        total = 0
        for i in range(3):
            total += abs(i)
        return total

    # Python 3.12 traces the opcodes of a code object from its second run.
    _interrupt_at(0, probe)
    _interrupt_at(0, probe)
    return bool(getattr(_interrupt_at, "points", 0))


def _in_thread(call: Callable[[], Any], bound: float = BOUND_S) -> bool:
    """Whether ``call`` returned within ``bound`` in another thread."""
    worker = threading.Thread(target=call, daemon=True)
    worker.start()
    worker.join(bound)
    return not worker.is_alive()


def _wakers_in(root: object) -> list[client._Wakers]:
    """The ``_Wakers`` that ``root`` reaches through the attributes of the
    client's objects and of this file's, and through containers."""
    seen: set[int] = set()
    found: list[client._Wakers] = []
    stack: list[object] = [root]
    while stack:
        obj = stack.pop()
        if id(obj) in seen:
            continue
        seen.add(id(obj))
        if isinstance(obj, client._Wakers):
            found.append(obj)
        elif isinstance(obj, dict):
            stack.extend(obj.values())
        elif isinstance(obj, (list, tuple, set)):
            stack.extend(obj)
        elif type(obj).__module__ in (client.__name__, __name__) and hasattr(obj, "__dict__"):
            stack.extend(vars(obj).values())
    return found


def _check(case: _Case) -> str:
    """``case.check()``, on a thread of its own: the client's locks are
    ``RLock``s, which the thread an interrupt left holding one takes again,
    and only another thread finds held."""
    said: list[str] = []
    if not _in_thread(lambda: said.append(case.check()), 3 * BOUND_S):
        return "the check is blocked: a lock was left held"
    return said[0] if said else "the check raised"


class _Case:
    """One wait: ``setup`` makes its objects, ``run`` waits, ``check`` says
    what is wrong after an interrupt (empty: nothing)."""

    #: Each pass with no interrupt has the same points: the case says when
    #: every other thread goes on.
    same_points = False

    def setup(self) -> None:
        raise NotImplementedError

    def run(self) -> None:
        raise NotImplementedError

    def check(self) -> str:
        raise NotImplementedError

    def ended(self, raised: BaseException | None) -> bool:
        """Whether ``raised`` is the wait's own end, with no interrupt."""
        return raised is None


class _WaitUntil(_Case):
    """``ModelHost.wait_until``: a request's wait, three looks at it."""

    def setup(self) -> None:
        self.host = client.ModelHost(client.HostSpec(name="waits", python=sys.executable))
        self.rid = self.host.register()
        self.looks = 0

    def run(self) -> None:
        def ready(pending: client._Pending) -> bool:
            self.looks += 1
            return self.looks > 2

        self.host.wait_until(self.rid, ready, 60)

    def check(self) -> str:
        pending = self.host._get(self.rid)
        if not _in_thread(lambda: pending.mark(done=True)):
            return "the reader's mark is blocked: a lock was left held"
        if not self.host.wait_until(self.rid, lambda p: p.done, BOUND_S).done:
            return "the next wait does not see the mark"
        return ""


class _Flipping:
    """A run's ``Generations``, interrupted from its second look on."""

    def __init__(self) -> None:
        self.looks = 0

    @property
    def interrupted(self) -> bool:
        self.looks += 1
        return self.looks > 1


class _WaitEnded(_Case):
    """``ModelHost.wait_ended``: the wait for another run's close of a host,
    on the host's latch, which a run interrupted leaves."""

    def setup(self) -> None:
        self.host = client.ModelHost(client.HostSpec(name="waits", python=sys.executable))
        self.generations = _Flipping()

    def run(self) -> None:
        self.host.wait_ended(60, generations=self.generations)  # type: ignore[arg-type]

    def ended(self, raised: BaseException | None) -> bool:
        return isinstance(raised, client.ModelHostInterrupted)

    def check(self) -> str:
        ended = self.host._ended_event
        if not _in_thread(ended.set):
            return "the end's set() is blocked: a lock was left held"
        if not ended.wait(BOUND_S):
            return "the next wait does not see the end"
        return ""


class _StartLock(_Case):
    """``HostRegistry.host_for``: the lock of a table's start, taken and
    given back with a host that runs already."""

    def setup(self) -> None:
        self.registry = client.HostRegistry()
        self.spec = client.HostSpec(name="waits", python=sys.executable)
        host = types.SimpleNamespace(alive=lambda: True)
        self.registry._hosts[self.spec] = host  # type: ignore[assignment]

    def run(self) -> None:
        self.registry.host_for(self.spec)

    def check(self) -> str:
        done: list[Any] = []
        if not _in_thread(lambda: done.append(self.registry.host_for(self.spec))) or not done:
            return "the table's start lock was left held"
        return ""


class _FakeProc:
    """A host process for ``_write`` and ``close``: a pipe for its stdin,
    and an exit that is already there."""

    def __init__(self) -> None:
        self.read_fd, write_fd = os.pipe()
        os.set_blocking(write_fd, False)
        self.stdin = os.fdopen(write_fd, "wb", buffering=0)
        self.pid = -1
        self.returncode: int | None = None

    def wait(self, timeout: float | None = None) -> int:
        self.returncode = 0
        return 0

    def drain(self) -> None:
        os.set_blocking(self.read_fd, False)
        try:
            while os.read(self.read_fd, 65536):
                pass
        except BlockingIOError:
            pass

    def free(self) -> None:
        self.stdin.close()
        os.close(self.read_fd)


class _Write(_Case):
    """``ModelHost._write``: a request's line, under the write lock."""

    def setup(self) -> None:
        self.host = client.ModelHost(client.HostSpec(name="waits", python=sys.executable))
        self.proc = _FakeProc()
        self.host._proc = self.proc  # type: ignore[assignment]
        # A line written in part kills the host: nothing to kill here.
        self.host.kill = lambda: None  # type: ignore[method-assign]

    def run(self) -> None:
        self.host._write(b'{"op": "hello"}\n', 60, None)

    def check(self) -> str:
        try:
            if self.host._write_lock.locked():
                return "the write lock was left held"
            return ""
        finally:
            self.proc.drain()
            self.proc.free()


class _WriteBehind(_Write):
    """``ModelHost._write`` while another writer holds the write claim: the
    wait for it ends at its limit, and whatever the interrupt cut, the claim
    stays with its holder."""

    def setup(self) -> None:
        super().setup()
        self.holder = object()
        self.host._write_lock.held[self.holder] = True

    def run(self) -> None:
        # A limit of 0: one look at the claim, the same in every pass.
        self.host._write(b'{"op": "hello"}\n', 0, None)

    def ended(self, raised: BaseException | None) -> bool:
        return isinstance(raised, client.ModelHostTimeout)

    def check(self) -> str:
        try:
            if self.host._write_lock.held != {self.holder: True}:
                return "the claim of the writer that held it was taken from it"
            return ""
        finally:
            self.proc.drain()
            self.proc.free()


class _Close(_Case):
    """``ModelHost.close`` of a host that has exited: the write lock, the
    closing latch, and ``_finish``'s end."""

    def setup(self) -> None:
        self.host = client.ModelHost(client.HostSpec(name="waits", python=sys.executable))
        self.proc = _FakeProc()
        self.proc.returncode = 0
        self.host._proc = self.proc  # type: ignore[assignment]

    def run(self) -> None:
        self.host.close(wait_s=60)

    def check(self) -> str:
        try:
            if self.host._write_lock.locked():
                return "the write lock was left held"
            for name in ("_closing", "_stopping", "_ended_event"):
                if not _in_thread(getattr(self.host, name).set):
                    return f"{name}.set() is blocked: a lock was left held"
            return ""
        finally:
            if not self.proc.stdin.closed:
                self.proc.free()
            else:
                os.close(self.proc.read_fd)


class _Phased(client._Pending):
    """A load's request as the host's events move it: it waits for room
    (``waiting``), has it (``loading``), and ends, one step a few looks."""

    def __init__(self) -> None:
        self.looks = 0
        self._done = False
        super().__init__(None)
        self.events = {"loading", "waiting"}
        self.reply = {"ok": True}

    @property  # type: ignore[override]
    def last(self) -> str:
        self.looks += 1
        return "waiting" if self.looks <= 2 else "loading"

    @last.setter
    def last(self, value: str) -> None:
        pass

    @property  # type: ignore[override]
    def done(self) -> bool:
        return self._done or self.looks > 5

    @done.setter
    def done(self, value: bool) -> None:
        self._done = value


class _WaitLoaded(_Case):
    """``_wait_loaded``: a load from its first event to its reply, through a
    wait for room."""

    def setup(self) -> None:
        self.host = client.ModelHost(client.HostSpec(name="waits", python=sys.executable))
        self.rid = self.host.register()
        self.pending = _Phased()
        self.host._pending[self.rid] = self.pending

    def run(self) -> None:
        client._wait_loaded(self.host, self.rid, self.pending, [])

    def check(self) -> str:
        if not _in_thread(lambda: self.pending.mark(done=True)):
            return "the reader's mark is blocked: a lock was left held"
        if not self.host.wait_until(self.rid, lambda p: p.done, BOUND_S).done:
            return "the next wait does not see the mark"
        return ""


class _Downloading(client._Pending):
    """A request whose download moves (its progress said at each look), then
    ends, then whose load ends, one step a few looks."""

    def __init__(self) -> None:
        self.looks = 0
        super().__init__(None)
        self.events = {"loading", "downloading"}
        self.reply = {"ok": True}

    @property  # type: ignore[override]
    def downloading(self) -> bool:
        self.looks += 1
        return self.looks <= 3

    @downloading.setter
    def downloading(self, value: bool) -> None:
        pass

    @property  # type: ignore[override]
    def moved_at(self) -> float:
        return time.monotonic()

    @moved_at.setter
    def moved_at(self, value: float) -> None:
        pass

    @property  # type: ignore[override]
    def done(self) -> bool:
        return self.looks > 5

    @done.setter
    def done(self, value: bool) -> None:
        pass


class _WaitDownloaded(_WaitLoaded):
    """``_loaded_or_past`` (a load's, and ``models pull``'s): a download under
    its stall bound, then the rest under ``load_timeout_s``."""

    def setup(self) -> None:
        super().setup()
        self.pending = _Downloading()
        self.host._pending[self.rid] = self.pending

    def check(self) -> str:
        if not _in_thread(lambda: client._Pending.mark(self.pending, event="downloaded")):
            return "the reader's mark is blocked: a lock was left held"
        return ""


class _Estimate(_Write):
    """``estimate``: the run's question to a host before its first load, its
    line written and its reply waited for."""

    def setup(self) -> None:
        super().setup()
        register = self.host.register

        def answered(on_event: Any = None) -> int:
            rid = register(on_event)
            pending = self.host._pending[rid]
            pending.reply = {"ok": True, "models": []}
            pending.done = True
            return rid

        self.host.register = answered  # type: ignore[method-assign]

        # What a run gives it: the run's requests, which an interrupt cancels.
        self.generations = client.Generations()

    def run(self) -> None:
        client.estimate(self.host, [], timeout_s=BOUND_S, generations=self.generations)

    def check(self) -> str:
        try:
            # As for a load: an interrupt between the request's register and
            # its try leaves it listed until the host ends, and holds nothing.
            if self.host._write_lock.locked():
                return "the write lock was left held"
            if not _in_thread(lambda: self.generations.remove(self.host, 0)):
                return "the run's requests' lock was left held"
            return ""
        finally:
            self.proc.drain()
            self.proc.free()


class _LookedAt(client._Latch):
    """An estimate another firing asks for, said on the third look."""

    def __init__(self) -> None:
        super().__init__()
        self.looks = 0

    def is_set(self) -> bool:
        self.looks += 1
        return self.looks > 2


class _LocalModels(_Case):
    """``LocalModels.say_once`` of a firing that reaches a host while another
    firing asks it for the estimate: the run's guard of what it has said,
    and the wait for that estimate. A firing runs on the main thread when
    ``execute_plan`` is called there without ``run()``."""

    def setup(self) -> None:
        self.local = gen.LocalModels()
        spec = client.HostSpec(name="estimated", python=sys.executable, cancel_grace_s=1.0)
        self.local.by_host[spec] = {"a": ({}, None), "b": ({}, None)}  # type: ignore[dict-item]
        self.latch = _LookedAt()
        self.local._said[spec] = self.latch
        self.host = types.SimpleNamespace(spec=spec)

    def run(self) -> None:
        self.local.say_once(self.host, None, "[test]", BOUND_S)

    def check(self) -> str:
        if not _in_thread(lambda: self.local.note_reload("estimated", 1)):
            return "the guard of the run's local models was left held"
        return ""


class _Question(_Case):
    """A question's wait on the main thread (`_elicitation_runtime.QuestionStop`,
    when ``execute_plan`` runs there without ``run()``): its pipe made, a
    socket watched, the line of its cancel set, then closed. The cancel is
    the stop's watcher's, on another thread: it must not find the guard
    left held, nor write into a descriptor the close gave back."""

    def setup(self) -> None:
        import socket

        from wfpy._elicitation_runtime import QuestionStop

        self.stop = QuestionStop()
        self.ours, self.theirs = socket.socketpair()

    def run(self) -> None:
        self.stop.wake_fd()
        self.stop.watch(self.ours)
        self.stop.say_when_cancelled(None)
        self.stop.close()

    def check(self) -> str:
        try:
            if not _in_thread(self.stop.cancel):
                return "QuestionStop.cancel() is blocked: its guard was left held"
            if not _in_thread(self.stop.close):
                return "QuestionStop.close() is blocked: its guard was left held"
            return ""
        finally:
            self.ours.close()
            self.theirs.close()


class _LastLine(_Case):
    """A pull's last line on the main thread (`_stdio_runtime.LineWriter.make`),
    waited for while the writer's thread makes the one before it. The
    command's next line, the stop's, must be made after it."""

    def setup(self) -> None:
        from wfpy._stdio_runtime import LineWriter

        self.writer = LineWriter()
        self.made: list[str] = []

    def run(self) -> None:
        self.writer.put(lambda: self.made.append("before"))
        self.writer.make(lambda: self.made.append("last"))

    def check(self) -> str:
        if not _in_thread(lambda: self.writer.make(lambda: self.made.append("the stop's"))):
            return "the writer makes no line any more, or its guard was left held"
        self.writer.close()
        # Each line once at most, in the order they were left.
        order = ["before", "last", "the stop's"]
        if self.made != [line for line in order if line in self.made]:
            return f"lines out of order or made twice: {self.made}"
        return "" if self.made[-1] == "the stop's" else f"no line of the stop: {self.made}"


#: `_Wakers.wait_for` with a code of its own, for a second thread: Python 3.13
#: and 3.14 keep in the code what is traced, and lose an event of the traced
#: thread, or do not, as another thread runs the same code beside it.
_wait_for_untraced = types.FunctionType(
    client._Wakers.wait_for.__code__.replace(), client._Wakers.wait_for.__globals__
)


class _Turns(client._Wakers):
    """The waits of a line and of its thread, the thread going on only when
    the case gives it its turn (`settle`), until ``open``. Left to the
    machine, the thread has ended before `close` looks for it, or some
    rounds of the wait later: a pass has other points each time, and one
    with fewer than the last ends the row before every point had its
    interrupt."""

    def __init__(self, line: Looking | Progress) -> None:
        super().__init__()
        self.line = line
        self.waits = threading.get_ident()
        self.open = False
        self._turn = False

    def wait_for(self, ready: Callable[[], bool], timeout: float | None) -> bool:
        if self.open:
            return super().wait_for(ready, timeout)
        if threading.get_ident() == self.waits:
            looks = 0

            def third() -> bool:
                # Two looks before the thread goes on, and so two sleeps.
                nonlocal looks
                looks += 1
                if looks > 2:
                    self.settle()
                return ready()

            return super().wait_for(third, BOUND_S)

        def in_turn() -> bool:
            while not self.open:
                if self._turn:
                    if ready():
                        return True
                    self._turn = False  # nothing more for it to do
                time.sleep(1e-5)
            return ready()

        # Not listed as a waiter before its turn either.
        while not self._turn and not self.open:
            time.sleep(1e-4)
        return bool(_wait_for_untraced(self, in_turn, None))

    def settle(self) -> None:
        """The thread's turn, until it has nothing to do or has ended."""

        def turn() -> None:
            self._turn = True
            deadline = time.monotonic() + BOUND_S
            while self._turn and self.line._running and time.monotonic() < deadline:
                time.sleep(1e-5)
            self._turn = False

        _no_points(turn)


class _LineOfAStage(_Case):
    """The line of a run's check of its models, whose stages, first of which
    its thread begins, and whose end are the main thread's
    (`_generation_progress.Looking`)."""

    same_points = True

    def line(self) -> Looking | Progress:
        return Looking()

    def setup(self) -> None:
        self.looking = self.line()
        self.wakers = self.looking._wakers = _Turns(self.looking)

    def run(self) -> None:
        assert isinstance(self.looking, Looking)
        try:
            self.looking.at("model", "m")
            self.wakers.settle()
            # `close` wakes a thread woken already.
            self.looking.at("lora", "n")
        finally:
            self.looking.closed = True
            self.looking.close()

    def check(self) -> str:
        self.wakers.open = True
        if not _in_thread(self.looking.close):
            return "close() is blocked"
        deadline = time.monotonic() + BOUND_S
        while any(_is_of(frame, self.looking) for frame in sys._current_frames().values()):
            if time.monotonic() > deadline:
                return "the thread of the line goes on"
            time.sleep(0.001)
        return ""


class _LineOfAFiring(_LineOfAStage):
    """The lines of a firing's stages (`_generation_progress.Progress`), where
    the firing is on the main thread: `execute_plan` called without `run()`."""

    def line(self) -> Looking | Progress:
        return Progress("a", "m", None)

    def run(self) -> None:
        progress = self.looking
        assert isinstance(progress, Progress)
        try:
            progress.starting("host")
            self.wakers.settle()
            progress.quiet()
            progress.load_event({"event": "building"})
            self.wakers.settle()
            progress.loaded({"loadMs": 1})
            progress.event({"event": "started"})
            progress.event({"event": "step", "step": 1, "steps": 1})
            self.wakers.settle()
        finally:
            progress.closed = True
            progress.close()


def _is_of(frame: types.FrameType | None, looking: Looking | Progress) -> bool:
    while frame is not None:
        if frame.f_code is Looking._run.__code__ and frame.f_locals.get("self") is looking:
            return True
        frame = frame.f_back
    return False


CASES: dict[str, Callable[[], _Case]] = {
    "line of a stage": _LineOfAStage,
    "line of a firing": _LineOfAFiring,
    "wait_until": _WaitUntil,
    "wait_ended": _WaitEnded,
    "start lock": _StartLock,
    "write": _Write,
    "write behind another": _WriteBehind,
    "close": _Close,
    "load waiting for room": _WaitLoaded,
    "load downloading": _WaitDownloaded,
    "estimate": _Estimate,
    "local models": _LocalModels,
    "question": _Question,
    "last line of a pull": _LastLine,
}


@pytest.mark.skipif(not _opcode_events_work(), reason="no opcode events from sys.settrace")
@pytest.mark.parametrize("name", list(CASES))
def test_an_interrupt_at_any_point_of_a_wait_leaves_nothing_held(
    name: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each pass raises the interrupt at the next point, until a pass ends
    with no interrupt: every point of the wait, once."""
    if name in ("write", "write behind another", "close", "estimate", "question") and (
        os.name != "posix"
    ):
        pytest.skip("a pipe and poll")
    # Short sleeps: each wait goes round its loop, and sleeps, in a pass.
    monkeypatch.setattr(client, "_INTERRUPT_POLL_S", 1e-6)

    # Every wait leaves its waiters' list as it found it: a lock left in it
    # is a lock more for every wait of a host's life.
    def left() -> str:
        waiting = sum(len(wakers._waiters) for wakers in _wakers_in(case))
        return f"{waiting} waiter(s) left listed" if waiting else ""

    make = CASES[name]
    # Two passes with no interrupt: the points of one pass, the shorter one's.
    # A pass that waits for a thread goes round its wait for as long as the
    # thread is not run: more often on a loaded machine.
    passes = []
    for _ in range(2):
        case = make()
        case.setup()
        _, raised = _interrupt_at(0, case.run)
        assert case.ended(raised), raised
        assert _check(case) == ""
        assert left() == ""
        passes.append(getattr(_interrupt_at, "points", 0))
    points = min(passes)
    assert points > 0
    if case.same_points:
        assert passes[0] == passes[1], passes
    n = 0
    while True:
        n += 1
        assert n <= 10 * points, f"{name} is still interrupted at point {n} of about {points}"
        case = make()
        case.setup()
        hit, raised = _interrupt_at(n, case.run)
        if not hit:
            # Past the last point: the wait ended by itself.
            assert case.ended(raised), raised
            assert _check(case) == ""
            assert left() == ""
            break
        assert isinstance(raised, _Injected), (
            f"an interrupt at point {n} of {points} of {name} raised {raised!r} in its place"
        )
        wrong = _check(case) or left()
        assert wrong == "", f"an interrupt at point {n} of {points} of {name}: {wrong}"
    assert n > points * 0.9, (n, points)
    if case.same_points:
        assert n == points + 1, (n, points)


#: The child of the second test: a SIGINT from another process, as a
#: terminal sends it, at a random moment of ``ModelHost.wait_until``.
_SIGINTS = textwrap.dedent(
    """
    import os, signal, subprocess, sys, threading
    from wfpy import _model_host_client as client

    signal.signal(signal.SIGINT, signal.default_int_handler)
    client._INTERRUPT_POLL_S = 1e-5  # many trips round the wait per signal
    host = client.ModelHost(client.HostSpec(name="sigint", python=sys.executable))
    rid = host.register()
    sender = subprocess.Popen(
        [sys.executable, "-c", '''
    import os, random, signal, sys, time
    pid = int(sys.argv[1])
    while sys.stdin.read(1):
        until = time.perf_counter() + random.uniform(0, 0.0003)
        while time.perf_counter() < until:
            pass
        os.kill(pid, signal.SIGINT)
    ''', str(os.getpid())],
        stdin=subprocess.PIPE, text=True, bufsize=0,
    )
    counts = {}
    for _ in range(int(sys.argv[1])):
        try:
            sender.stdin.write("x")
            # Ended by the signal only: 60 s is far past its 0.3 ms.
            host.wait_until(rid, lambda p: False, 60)
            what = "no interrupt"
        except KeyboardInterrupt:
            what = "KeyboardInterrupt"
        except BaseException as exc:
            what = type(exc).__name__ + ": " + str(exc)
        counts[what] = counts.get(what, 0) + 1
    sender.stdin.close()
    sender.wait(30)
    pending = host._get(rid)
    marker = threading.Thread(target=pending.mark, kwargs={"done": True}, daemon=True)
    marker.start()
    marker.join(10)
    if marker.is_alive():
        counts["lock left held"] = 1
    print(counts, flush=True)
    """
)


@pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "kill"), reason="a SIGINT from another process"
)
def test_a_sigint_from_another_process_into_wait_until_is_a_keyboard_interrupt(
    tmp_path: Path,
) -> None:
    interrupts = 3000
    script = tmp_path / "sigints.py"
    script.write_text(_SIGINTS)
    env = dict(os.environ)
    source = str(Path(client.__file__).resolve().parents[1])
    env["PYTHONPATH"] = os.pathsep.join([source, env.get("PYTHONPATH", "")]).rstrip(os.pathsep)
    done = subprocess.run(
        [sys.executable, *_interpreter_flags(), str(script), str(interrupts)],
        capture_output=True,
        text=True,
        env=env,
        timeout=300,
    )
    assert done.returncode == 0, done.stderr[-3000:]
    assert done.stdout.strip() == str({"KeyboardInterrupt": interrupts}), done.stdout


def _interpreter_flags() -> list[str]:
    """The flags that make a child the interpreter this one is: without
    the GIL, when this one runs without it."""
    if not getattr(sys, "_is_gil_enabled", lambda: True)():
        return ["-X", "gil=0"]
    return []


@pytest.mark.parametrize("what", ["mark", "latch", "claim", "event"])
def test_a_change_wakes_its_waiter_at_once(what: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """A waiter sleeps on a lock of its own: the change of what it waits on
    releases it, and it does not sleep out its poll."""
    monkeypatch.setattr(client, "_INTERRUPT_POLL_S", 60.0)
    host = client.ModelHost(client.HostSpec(name="wakes", python=sys.executable))
    rid = host.register()
    pending = host._get(rid)
    latch = client._Latch()
    claim = client._Claim()
    holder = object()
    assert claim.acquire(holder, 0)
    waiters = {
        "mark": pending.wakers,
        "latch": latch._wakers,
        "claim": claim._wakers,
        "event": host._event_wakers,
    }[what]
    done: list[bool] = []

    def wait() -> None:
        if what == "mark":
            done.append(host.wait_until(rid, lambda p: p.done, 120).done)
        elif what == "latch":
            done.append(latch.wait(120))
        elif what == "claim":
            done.append(claim.acquire(object(), 120))
        else:
            done.append(host.wait_for_event("loading", 1, 120))

    waiter = threading.Thread(target=wait, daemon=True)
    waiter.start()
    deadline = time.monotonic() + BOUND_S
    while not waiters._waiters and time.monotonic() < deadline:
        time.sleep(0.001)
    assert waiters._waiters, "the waiter never began to wait"
    if what == "mark":
        pending.mark(done=True)
    elif what == "latch":
        latch.set()
    elif what == "claim":
        if claim.held.pop(holder, False):
            claim.wake()
    else:
        host._event(rid, {"event": "loading", "id": rid})
    waiter.join(BOUND_S)
    assert not waiter.is_alive() and done == [True]


def test_a_change_as_the_state_is_read_wakes_the_waiter(monkeypatch: pytest.MonkeyPatch) -> None:
    """A waiter's lock is listed before it first reads the state: a change
    that comes between that read and its sleep releases it, and the sleep
    ends at once rather than at the end of its poll."""
    monkeypatch.setattr(client, "_INTERRUPT_POLL_S", 60.0)
    wakers = client._Wakers()
    reads: list[bool] = []

    def ready() -> bool:
        if not reads:
            # The state as read: not ready; then the change, and its wake.
            reads.append(False)
            wakers.wake()
            return False
        reads.append(True)
        return True

    started = time.monotonic()
    assert wakers.wait_for(ready, 120)
    assert time.monotonic() - started < BOUND_S and reads == [False, True]


def test_a_wait_reads_its_state_again_every_poll(monkeypatch: pytest.MonkeyPatch) -> None:
    """A state that changes with no wake (another thread's flag) is seen
    within ``_INTERRUPT_POLL_S``; on a free-threaded Python a SIGINT that
    comes just before the sleep is raised only when the sleep ends, and the
    poll bounds that too."""
    monkeypatch.setattr(client, "_INTERRUPT_POLL_S", 0.01)
    reads: list[None] = []

    def ready() -> bool:
        reads.append(None)
        return len(reads) > 3

    started = time.monotonic()
    assert client._Wakers().wait_for(ready, BOUND_S)
    assert time.monotonic() - started < BOUND_S / 2


def test_a_waiter_woken_twice_before_it_sleeps_again_is_no_error() -> None:
    """Two changes can come before a waiter has read the state again: the
    second wake finds its lock released already, which is no error, or the
    thread that changes the state (the host's reader) would raise."""
    wakers = client._Wakers()
    waiter = _thread.allocate_lock()
    waiter.acquire()
    wakers._waiters.append(waiter)
    wakers.wake()
    wakers.wake()
    assert not waiter.locked()


class _Meeting(dict):  # type: ignore[type-arg]
    """A claim's ``held``: each look at whether it is empty waits, 0.5 s at
    most, until the other thread looks too. Two threads that took the claim
    unguarded would both find it empty; with the claim's lock, the second
    look waits for the first to be done, and the meeting times out."""

    def __init__(self) -> None:
        super().__init__()
        self.looks = threading.Barrier(2)

    def __len__(self) -> int:
        with contextlib.suppress(threading.BrokenBarrierError):
            self.looks.wait(0.5)
        return dict.__len__(self)


def test_two_threads_that_contend_for_a_claim_never_both_hold_it() -> None:
    """Two threads ask for a claim at once: one holds it, and the other
    only once it is given back. Each, once it holds the claim, waits 0.5 s
    at most for the other to hold it too, then reads who holds it."""
    claim = client._Claim()
    claim.held = _Meeting()
    holding = threading.Barrier(2)
    seen: list[list[object]] = []
    errors: list[BaseException] = []

    def contend() -> None:
        token = object()
        try:
            assert claim.acquire(token, BOUND_S)
            with contextlib.suppress(threading.BrokenBarrierError):
                holding.wait(0.5)
            seen.append(list(claim.held))
        except BaseException as exc:  # noqa: BLE001 - reported below
            errors.append(exc)
        finally:
            if claim.held.pop(token, False):
                claim.wake()

    threads = [threading.Thread(target=contend, daemon=True) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(3 * BOUND_S)
    assert not any(thread.is_alive() for thread in threads)
    assert errors == []
    assert [len(holders) for holders in seen] == [1, 1], "two threads held the claim at once"
    assert dict(claim.held) == {} and claim._wakers._waiters == []


class _Gate:
    """A latch's lock, which holds the setter until the waiter has read the
    state once after a wake that came before the set: an order the threads
    take only now and then, made to happen every time."""

    def __init__(self, latch: client._Latch) -> None:
        self.real = latch._lock
        self.woken = threading.Event()
        self.read_after = threading.Event()
        wake = latch._wakers.wake

        def woke() -> None:
            self.woken.set()
            wake()

        latch._wakers.wake = woke  # type: ignore[method-assign]

    def __enter__(self) -> None:
        if self.woken.is_set():
            self.read_after.wait(BOUND_S)
        self.real.__enter__()

    def __exit__(self, *exc: object) -> None:
        self.real.__exit__(*exc)


def test_a_latch_is_set_before_its_waiters_are_woken(monkeypatch: pytest.MonkeyPatch) -> None:
    """A wake before the set would let the waiter read the latch unset and
    sleep out its poll: the set comes first."""
    monkeypatch.setattr(client, "_INTERRUPT_POLL_S", 60.0)
    latch = client._Latch()
    gate = _Gate(latch)
    latch._lock = gate  # type: ignore[assignment]
    read = latch.is_set

    def is_set() -> bool:
        value = read()
        if gate.woken.is_set():
            gate.read_after.set()
        return value

    latch.is_set = is_set  # type: ignore[method-assign]
    done: list[bool] = []
    waiter = threading.Thread(target=lambda: done.append(latch.wait(120)), daemon=True)
    waiter.start()
    deadline = time.monotonic() + BOUND_S
    while not latch._wakers._waiters and time.monotonic() < deadline:
        time.sleep(0.001)
    assert latch._wakers._waiters, "the waiter never began to wait"
    latch.set()
    waiter.join(BOUND_S)
    assert not waiter.is_alive() and done == [True]
