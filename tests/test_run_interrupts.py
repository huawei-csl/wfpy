"""A Ctrl-C during ``run()`` and ``wfpy run``: the scheduler off the main thread.

``run()`` on the main thread builds the plan there and runs it on a thread
of its own (``_stop_runtime``); the main thread waits, and a Ctrl-C there is
a request: the first stops the run once its firings in flight have ended,
the second stops it at once.

The first test raises the interrupt at each point of the main thread's
wait where CPython handles a signal, and a second one inside the handling
of the first: one request each, the caller gets a ``KeyboardInterrupt``,
no lock of the plan or of the process is left held, and the next ``run()``
works. The storm sends real SIGINTs from another process
(``tests/manual/storm_run_interrupts.py``, a short form here). The rest are
the rows of the design, each in a child process sent a real SIGINT, by its
pid or to its process group: an action of a node, one in a loop's body,
the second Ctrl-C, ``run()`` as a library, the import, a ``local``
generation on the fake engine, an ``http-media`` request at a stand-in;
the files each leaves, and a resume that gives an uninterrupted run's
outputs.
"""

from __future__ import annotations

import _thread
import concurrent.futures.thread as cft
import contextvars
import dis
import gc
import http.server
import json
import logging
import os
import re
import shlex
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
import types
from pathlib import Path
from typing import Any, Callable

import pytest

import wfpy
from wfpy import Port, action, connect, guard, loop, runner, task, workflow
from wfpy import _journal_runtime as journal_runtime
from wfpy import _stop_runtime as stop_runtime

BOUND_S = 10.0
POSIX = os.name == "posix" and hasattr(os, "killpg")

# ── The main thread's wait, interrupted at every point ──────────────────

_STOPS: list[stop_runtime.StopRequest] = []
_PLANS: list[Any] = []
_RELEASE = threading.Event()


class _Recorded(stop_runtime.StopRequest):
    def __init__(self) -> None:
        super().__init__()
        _STOPS.append(self)


@task
class _One:
    _sent: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._sent)
    def go(self) -> int:
        self._sent = True
        return 1


@task
class _Held:
    """Ends when the run is asked to stop, or when the test lets it go."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> int:
        while not _RELEASE.is_set() and not (_STOPS and _STOPS[-1].level):
            time.sleep(0.0005)
        return In + 1


@workflow(outputs={"Out": int})
def _held() -> None:
    one, held = _One(), _Held()
    connect(one.Out, held.In)
    connect(held.Out, "Out")


class _Injected(KeyboardInterrupt):
    """The interrupt raised at a point a signal is handled."""


_CALLS = {n for n in dis.opname if n.startswith("CALL") and not n.startswith("CALL_INTRINSIC")}
_BACKWARD = {
    n
    for n in dis.opname
    if n in ("JUMP_BACKWARD", "JUMP_ABSOLUTE") or n.startswith("POP_JUMP_BACKWARD")
}
_HANDLERS: dict[types.CodeType, list[tuple[int, int, int]]] = {}


def _handler(code: types.CodeType, offset: int) -> int | None:
    if code not in _HANDLERS:
        entries = getattr(dis.Bytecode(code), "exception_entries", [])
        _HANDLERS[code] = [(e.start, e.end, e.target) for e in entries]
    for start, end, target in _HANDLERS[code]:
        if start <= offset < end:
            return target
    return None


def _lines_of_the_wait() -> tuple[int, int, int]:
    """The lines of ``run_off_the_main_thread`` from the read of the handler
    it replaces (the window before the threads start) to its ``finally``:
    the first line, the first inside the guarded loop, the ``finally``."""
    source = Path(stop_runtime.__file__).read_text().splitlines()
    first = stop_runtime.run_off_the_main_thread.__code__.co_firstlineno

    def line(text: str, after: int) -> int:
        return next(n for n in range(after, len(source)) if source[n - 1].strip() == text)

    begin = line("previous = signal.getsignal(signal.SIGINT)", first)
    guarded = line("if not control.launched:", begin)
    return begin, guarded, line("finally:", guarded)


_BEGIN, _GUARDED, _FINALLY = _lines_of_the_wait()
_RUN_OFF = stop_runtime.run_off_the_main_thread.__code__
_COUNTING = {
    stop_runtime.waited.__code__,
    stop_runtime._launch.__code__,
    stop_runtime.StopRequest.request.__code__,
    stop_runtime.StopRequest.level.fget.__code__,  # type: ignore[attr-defined]
}


def _line_at(code: types.CodeType, offset: int) -> int:
    """The line of the instruction at ``offset``; for one of no line (the
    cleanup of a handler), the line of the instruction before it."""
    if code not in _LINES:
        lines: dict[int, int] = {}
        line = code.co_firstlineno
        for start, number in dis.findlinestarts(code):
            if number is not None:
                lines[start] = number
        table: list[tuple[int, int]] = []
        for instruction in dis.get_instructions(code):
            line = lines.get(instruction.offset, line)
            table.append((instruction.offset, line))
        _LINES[code] = table
    found = _LINES[code][0][1]
    for at, number in _LINES[code]:
        if at > offset:
            break
        found = number
    return found


_LINES: dict[types.CodeType, list[tuple[int, int]]] = {}


def _in_the_wait(frame: types.FrameType) -> bool:
    """The main thread's code from the read of SIGINT's handler on: the
    threads' start, the wait, the request, the outcome, and the rest of
    ``run_off_the_main_thread``."""
    code = frame.f_code
    if code in _COUNTING or code is stop_runtime.outcome.__code__:
        return True
    return code is _RUN_OFF and _line_at(code, frame.f_lasti) >= _BEGIN


_TRACED = {*_COUNTING, _RUN_OFF, stop_runtime.outcome.__code__}
_HELPERS = {
    stop_runtime.StopRequest.request.__code__,
    stop_runtime.StopRequest.level.fget.__code__,  # type: ignore[attr-defined]
}


def _counted(where: tuple[types.CodeType, int]) -> bool:
    """Whether an interrupt raised there is one the wait counts: inside the
    guarded loop. One before it is the replaced handler's, before anything
    was started."""
    code, line = where
    return code in _COUNTING or (code is _RUN_OFF and _GUARDED <= line < _FINALLY)


_Place = tuple[types.CodeType, int]


def _interrupts_at(
    at: tuple[int, ...], call: Callable[[], Any], aim: _Place | None = None
) -> tuple[list[_Place], BaseException | None, Any, int, set[_Place]]:
    """Run ``call`` with a KeyboardInterrupt raised at each point of ``at``
    (counted among the points of the main thread's wait only) where CPython
    handles a pending signal: a frame's entry, the instruction after a call
    or a backward jump, the return of a function of C (as
    ``tests/test_model_host_client_interrupts.py`` counts them); or, given
    ``aim``, at the first point of that place (its function and line). The
    places they were raised in, what ``call`` raised or returned, the count
    of points, and the places of every point of the pass."""
    points = 0
    hit: list[_Place] = []
    places: set[_Place] = set()
    own = sys._getframe()

    def fire(frame: types.FrameType) -> None:
        nonlocal points
        points += 1
        # A request or a look at the level counts as where it was made.
        at_frame = frame.f_back if frame.f_code in _HELPERS and frame.f_back else frame
        place = (at_frame.f_code, _line_at(at_frame.f_code, at_frame.f_lasti))
        places.add(place)
        if (points in at) if aim is None else (place == aim and not hit):
            hit.append(place)
            raise _Injected()

    def profiler(frame: types.FrameType, event: str, arg: Any) -> None:
        if event == "c_return" and frame is not own and _in_the_wait(frame):
            fire(frame)

    before: dict[int, tuple[str, int] | None] = {}

    def tracer(frame: types.FrameType, event: str, arg: Any) -> Any:
        if event == "call" and frame.f_code not in _TRACED:
            # The plan's build and the rest of run(): not the wait, and
            # traced instruction by instruction, slow.
            return None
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
        if not _in_the_wait(frame):
            return tracer
        after_call = last is not None and last[0] in _CALLS
        if after_call and _handler(code, last[1]) != _handler(code, frame.f_lasti):  # type: ignore[index]
            after_call = False
        jumped_back = last is not None and last[0] in _BACKWARD and frame.f_lasti < last[1]
        if last is None or after_call or jumped_back:
            fire(frame)
        return tracer

    collecting = gc.isenabled()
    gc.collect()
    gc.disable()
    sys.setprofile(profiler)
    sys.settrace(tracer)
    result: Any = None
    try:
        result = call()
        raised = None
    except BaseException as exc:  # noqa: BLE001 - the result
        raised = exc
    finally:
        sys.settrace(None)
        sys.setprofile(None)
        if collecting:
            gc.enable()
    return hit, raised, result, points, places


def _free(lock: Any) -> bool:
    got: list[bool] = []

    def take() -> None:
        ok = lock.acquire(timeout=BOUND_S)
        if ok:
            lock.release()
        got.append(ok)

    _thread.start_new_thread(take, ())
    deadline = time.monotonic() + BOUND_S + 1
    while not got and time.monotonic() < deadline:
        time.sleep(0.001)
    return bool(got and got[0])


def _left_behind(plans: list[Any]) -> list[str]:
    """A thread of the run still alive, a lock of a plan or of the process
    held, SIGINT's handler not Python's own."""
    wrong: list[str] = []
    deadline = time.monotonic() + BOUND_S
    while True:
        alive = [
            t.name
            for t in threading.enumerate()
            if t.name.startswith(("wfpy-run", "wfpy-stop", "ThreadPoolExecutor"))
        ]
        if not alive or time.monotonic() > deadline:
            break
        time.sleep(0.002)
    if alive:
        _RELEASE.set()
        wrong.append(f"threads left: {alive}")
    for plan in plans:
        locks = [plan._scheduler_condition, plan._parallel_lock, plan._context_lock]
        locks += [q._lock for q in (*plan.all_queues, *plan.inner_queues)]
        if not all(_free(lock) for lock in locks):
            wrong.append("a lock of the plan held")
    for module, name in (
        (cft, "_global_shutdown_lock"),
        (threading, "_active_limbo_lock"),
        (threading, "_shutdown_locks_lock"),
        (logging, "_lock"),
    ):
        lock = getattr(module, name, None)
        if lock is not None and not _free(lock):
            wrong.append(f"{module.__name__}.{name} held")
    handler = signal.getsignal(signal.SIGINT)
    # The wakeup descriptor the process had (none) is put back with it.
    wakeup = signal.set_wakeup_fd(-1)
    if handler is not signal.default_int_handler:
        # An interrupt in the `finally` that puts it back leaves the run's
        # own, which acts as Python's once the wait is over.
        if not getattr(handler, "_wfpy_over", lambda: False)():
            wrong.append(f"SIGINT's handler is {handler!r}")
        signal.signal(signal.SIGINT, signal.default_int_handler)
    elif wakeup != -1:
        wrong.append(f"the wakeup descriptor is the run's ({wakeup}), not the process's")
    return wrong


def _opcode_events_work() -> bool:
    def probe() -> int:
        return sum(abs(i) for i in range(3))

    seen: list[str] = []

    def tracer(frame: types.FrameType, event: str, arg: Any) -> Any:
        frame.f_trace_opcodes = True
        seen.append(event)
        return tracer

    for _ in range(2):
        sys.settrace(tracer)
        try:
            probe()
        finally:
            sys.settrace(None)
    return "opcode" in seen


#: The longest one pass of the every-point test may take: past it the child
#: prints every thread's stack and ends (`faulthandler`), so that a
#: deadlock of the wait fails the test, and pytest goes on.
PASS_BOUND_S = 20.0


def _every_point(second: bool, out: Path, stacks: Path) -> dict[str, int]:
    """The every-point check, in a child process of its own (the test below
    starts it): each pass raises the interrupt at the next point of the main
    thread's code from the read of SIGINT's handler on (with ``second``, and
    another at each of the next points inside the handling of the first).
    Inside the guarded loop: one request each, a ``KeyboardInterrupt`` to
    the caller after the run has ended (or once a stop at once is done).
    Before it: the handler's own interrupt, before anything was started,
    the run's setup undone. Nothing left held either way, the next run as
    ever. Each pass bounded by ``PASS_BOUND_S``."""
    import faulthandler

    stop_runtime.StopRequest = _Recorded  # type: ignore[misc]
    stop_runtime.POLL_S = 0.002
    build_plan = runner.build_plan

    def recorded(*args: Any, **kwargs: Any) -> Any:
        plan = build_plan(*args, **kwargs)
        _PLANS.append(plan)
        return plan

    runner.build_plan = recorded  # type: ignore[assignment]
    sys.stdout = open(os.devnull, "w")  # noqa: SIM115
    sys.stderr = open(os.devnull, "w")  # noqa: SIM115
    dump = stacks.open("w")
    gc.collect()
    gc.freeze()
    passes = [0]
    # What the process had before any run: the variable a run sets is put
    # back to it (a suite can leave one set: this process inherits it).
    out_dir_before = os.environ.get("WF_RUN_OUT_DIR")

    def one(
        at: tuple[int, ...], aim: _Place | None = None
    ) -> tuple[list[_Place], BaseException | None, Any, int, list[str], set[_Place]]:
        passes[0] += 1
        _RELEASE.clear()
        _STOPS.clear()
        _PLANS.clear()
        faulthandler.dump_traceback_later(PASS_BOUND_S, exit=True, file=dump)
        # Uninterrupted, the run ends when the test lets it go.
        timer = threading.Timer(0.01, _RELEASE.set)
        timer.start()
        try:
            hit, raised, result, count, places = _interrupts_at(
                at, lambda: runner.run(_held, out_dir=out, run_id=f"p{passes[0]}"), aim
            )
            timer.cancel()
            _RELEASE.set()
            wrong = _left_behind(_PLANS)
        finally:
            faulthandler.cancel_dump_traceback_later()
        return hit, raised, result, count, wrong, places

    # The count of points of an uninterrupted pass (the fewest of three, as
    # a pass the machine slows down waits longer, around more of the loop),
    # and the places every one of them went through.
    counts = []
    every: set[_Place] | None = None
    for _ in range(3):
        hit, raised, result, count, wrong, places = one(())
        assert not hit and raised is None and result == {"Out": [2]}, raised
        assert wrong == [], wrong
        counts.append(count)
        every = places if every is None else every & places
    points = min(counts)
    assert points > 5 and every
    interrupted: set[_Place] = set()

    def check(at: tuple[int, ...], aim: _Place | None = None) -> tuple[bool, bool, Any]:
        """One pass; whether its first interrupt was raised, whether it was
        counted, and where it was raised."""
        hit, raised, result, count, wrong, _ = one(at, aim)
        interrupted.update(hit[:1])
        aimed = f" aimed at {aim[0].co_name}:{aim[1]}" if aim else ""
        where = f"interrupt(s) at {at}{aimed} of about {points}, raised in " + ", ".join(
            f"{code.co_name}:{line}" for code, line in hit
        )
        if aim is not None:
            assert hit, (where, "a place every pass went through was not reached")
        if not hit:
            # The pass ended before its point `at`: whole, and with fewer
            # points than that (`at` past its last), not one the trace missed.
            assert raised is None and result == {"Out": [2]} and wrong == [], (where, raised)
            assert count < at[0], (where, count)
            return False, False, None
        assert isinstance(raised, KeyboardInterrupt), (where, raised)
        assert wrong == [], (where, wrong)
        stop = _STOPS[-1]
        run_dir = out / f"p{passes[0]}"
        code, line = hit[0]
        if code is _RUN_OFF and line < _GUARDED:
            # Before the guarded loop: nothing was started, and the setup of
            # the run is undone (no live file, no record, the variable back).
            assert not isinstance(raised, stop_runtime.RunStopped), (where, raised)
            assert stop.level == 0, (where, stop.level)
            assert os.environ.get("WF_RUN_OUT_DIR") == out_dir_before, where
            assert not list(out.glob("*.live.json")), where
            assert not list(run_dir.glob("*.live.json")), where
            assert not (run_dir / "run.wf-run.json").exists(), where
            return True, False, hit[0]
        counted = sum(_counted(place) for place in hit)
        # One request each, or one for two when the second came before the
        # first was counted: never none, never more than were raised.
        assert (counted == 0) == (stop.level == 0), (where, stop.level)
        assert stop.level <= len(hit), (where, stop.level)
        if isinstance(raised, stop_runtime.RunStopped) and not raised.at_once:
            if not raised.finished:
                assert (run_dir / "run.wf-checkpoint.json").is_file(), where
        return True, True, hit[0]

    n = 0
    seconds = 0
    swept: set[Any] = set()
    while True:
        n += 1
        assert n <= 10 * points, f"still interrupted at point {n} of about {points}"
        raised, counted, place = check((n,))
        if not raised:
            break
        if second and counted and place not in swept:
            # The second at each of the next points, inside the handling of
            # the first and just after it: after the first point of each
            # line, not after every point. What a second meets depends on
            # the handler that caught the first, the same for every point
            # of a line. (A sweep after every point took most of the
            # file's time.)
            swept.add(place)
            for m in range(1, 6):
                seconds += 1
                if not check((n, n + m))[0]:
                    break
    # The sweep met every point of the pass that ended it (`check`). How many
    # points a pass has moves with the machine's speed (they are the main
    # thread's wait, around its loop until the run ends), so no count of
    # them bounds the sweep: under load the passes before it had 96 points,
    # and the sweep's, the load gone, 47 (a bound of half of the first
    # count failed so, at 74 of 150). What the sweep is for is held instead:
    # every place each uninterrupted pass went through was interrupted, and
    # one the sweep's points missed (their places move with the timing) is
    # interrupted by aiming at it.
    assert n > 5, (n, points)
    aimed = 0
    for place in sorted(every - interrupted, key=lambda p: (p[0].co_name, p[1])):
        aimed += 1
        assert check((), place)[0], place
    assert every <= interrupted, sorted(f"{c.co_name}:{line}" for c, line in every - interrupted)
    # The next run, uninterrupted, as ever.
    _, raised, result, _, wrong, _ = one(())
    assert raised is None and result == {"Out": [2]} and wrong == []
    return {
        "points": points,
        "first": n,
        "second": seconds,
        "passes": passes[0],
        "places": len(every),
        "aimed": aimed,
    }


@pytest.mark.skipif(not _opcode_events_work(), reason="no opcode events from sys.settrace")
@pytest.mark.parametrize("second", [False, True], ids=["once", "twice"])
def test_an_interrupt_at_any_point_of_the_main_threads_wait(tmp_path: Path, second: bool) -> None:
    """``_every_point`` in a child process: a pass that deadlocks ends the
    child with every thread's stack, and the test fails with them."""
    stacks = tmp_path / "stacks.txt"
    tests = str(Path(__file__).resolve().parent)
    env = _env(tmp_path)
    env["PYTHONPATH"] = os.pathsep.join([env["PYTHONPATH"], tests])
    code = (
        _BOOT.replace("sys.argv = sys.argv[1:]; ", "")
        + "import json, traceback; from pathlib import Path; import test_run_interrupts as t\n"
        + "try:\n"
        + f"    got = t._every_point({second}, Path(sys.argv[1]), Path(sys.argv[2]))\n"
        + "except BaseException:\n"
        + "    traceback.print_exc(file=sys.__stderr__)\n"
        + "    raise SystemExit(3)\n"
        + "print(json.dumps(got), file=sys.__stdout__)\n"
    )
    try:
        proc = subprocess.run(
            [sys.executable, "-c", code, str(tmp_path / "out"), str(stacks)],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
        )
    except subprocess.TimeoutExpired as exc:  # pragma: no cover - a bound past the passes'
        raise AssertionError(f"no end in 600 s\n{stacks.read_text()}") from exc
    assert proc.returncode == 0, (proc.stderr[-4000:], stacks.read_text()[-6000:])
    result = json.loads(proc.stdout.strip().splitlines()[-1])
    # Every place of the wait was interrupted (`_every_point`); how many
    # points a pass had is the machine's, not the code's.
    assert result["places"] > 5 and result["first"] > 5, result


def test_a_run_off_the_main_thread_runs_on_its_callers_thread(tmp_path: Path) -> None:
    """Off the main thread no Ctrl-C arrives: ``run()`` runs the plan on the
    caller's thread, as it always has."""
    seen: dict[str, Any] = {}

    @task
    class Where:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, In: int) -> int:
            return In

    @workflow(outputs={"Out": int})
    def flow() -> None:
        one, where = _One(), Where()
        connect(one.Out, where.In)
        connect(where.Out, "Out")

    execute = runner.execute_plan

    def recorded(*args: Any, **kwargs: Any) -> Any:
        seen["thread"] = threading.current_thread()
        return execute(*args, **kwargs)

    def call() -> None:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(runner, "execute_plan", recorded)
            seen["out"] = runner.run(flow, out_dir=tmp_path)
        seen["caller"] = threading.current_thread()

    caller = threading.Thread(target=call)
    caller.start()
    caller.join(BOUND_S)
    assert seen["out"] == {"Out": [1]} and seen["thread"] is seen["caller"]


_VAR: contextvars.ContextVar[str] = contextvars.ContextVar("wfpy_test_var", default="unset")


def test_a_failure_reaches_the_caller_as_the_same_object_and_leaves_their_context(
    tmp_path: Path,
) -> None:
    """On the main thread: an exception of the run is the very object the
    action raised, its traceback through the action. Every firing is on a
    worker's thread, one in a loop's body too: it sees none of the caller's
    context variables, and what it sets there is no one else's."""
    raised: list[BaseException] = []
    seen: list[str] = []

    @task
    class Looks:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, In: int) -> int:
            seen.append(_VAR.get())
            _VAR.set("a worker's")
            return In

    @task
    class Fails:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, In: int) -> str:
            error = ValueError("from the action")
            raised.append(error)
            raise error

    @workflow(outputs={"Out": int})
    def looks() -> None:
        lp = loop([1])
        with lp:
            look = Looks()
            connect(lp.item, look.In)
            connect(look.Out, "Out")

    @workflow(outputs={"Out": str})
    def fails() -> None:
        one, fail = _One(), Fails()
        connect(one.Out, fail.In)
        connect(fail.Out, "Out")

    assert threading.current_thread() is threading.main_thread()
    token = _VAR.set("the caller's")
    try:
        assert runner.run(looks, out_dir=tmp_path) == {"Out": [1]}
        assert seen == ["unset"] and _VAR.get() == "the caller's"
    finally:
        _VAR.reset(token)
    with pytest.raises(ValueError) as caught:
        runner.run(fails, out_dir=tmp_path)
    assert caught.value is raised[0]
    names = [frame.name for frame in traceback.extract_tb(caught.value.__traceback__)]
    assert "go" in names and "_execute" in names, names
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# ── Real SIGINTs from another process ────────────────────────────────────


def _env(tmp_path: Path) -> dict[str, str]:
    """A child's environment: this wfpy, no connectors file of whoever runs
    the tests, a stand-in's key."""
    src = str(Path(wfpy.__file__).resolve().parent.parent)
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "WFPY_TEST_MEDIA_KEY": "stand-in",
        "MARKS": str(tmp_path / "marks"),
        # Its lines as they are printed: the tests wait for some of them.
        "PYTHONUNBUFFERED": "1",
    }


#: A child as a terminal starts it: SIGINT's handler Python's own (a job a
#: script puts in the background ignores SIGINT, and its children too).
_BOOT = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; "
)


class _Child:
    """A child process, its stdout and stderr in files (read while it runs)."""

    def __init__(
        self,
        tmp_path: Path,
        argv: list[str],
        env: dict[str, str],
        stdin: int | None = None,
        cwd: Path | None = None,
    ) -> None:
        _Child.count += 1
        self.out = tmp_path / f"child-{_Child.count}.out"
        self.err = tmp_path / f"child-{_Child.count}.err"
        with self.out.open("w") as out, self.err.open("w") as err:
            self.proc = subprocess.Popen(
                argv,
                stdin=stdin,
                stdout=out,
                stderr=err,
                env=env,
                start_new_session=True,
                cwd=cwd,
            )
        self.pid = self.proc.pid
        _Child.started.append(self)

    count = 0
    #: Every child of this module's tests: one a failed test leaves running
    #: is ended after it (`_end_children`).
    started: list[_Child] = []

    def poll(self) -> int | None:
        return self.proc.poll()

    def stderr(self) -> str:
        return self.err.read_text(errors="replace")

    def stdout(self) -> str:
        return self.out.read_text(errors="replace")


def _wfpy(
    tmp_path: Path,
    *args: str,
    env: dict[str, str] | None = None,
    stdin: int | None = None,
    cwd: Path | None = None,
) -> _Child:
    return _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + "from wfpy.cli import main; main()", "wfpy", *args],
        env or _env(tmp_path),
        stdin,
        cwd,
    )


@pytest.fixture(autouse=True)
def _python_handles_sigint() -> Any:
    """SIGINT's handler is Python's own for each test, and what was there
    after it: a pytest that a script put in the background starts with
    SIGINT ignored, which ``run()`` leaves as it is."""
    previous = signal.getsignal(signal.SIGINT)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.fixture(autouse=True)
def _end_children() -> Any:
    """A child a test left running (a failed assertion before it ended) is
    killed with its process group, and its descendants after it, by pid."""
    yield
    while _Child.started:
        child = _Child.started.pop()
        if child.proc.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            child.proc.wait(10)


def _python(tmp_path: Path, script: Path, *args: str) -> _Child:
    return _Child(
        tmp_path,
        [
            sys.executable,
            "-c",
            _BOOT + "import runpy; runpy.run_path(sys.argv[0], run_name='__main__')",
            str(script),
            *args,
        ],
        _env(tmp_path),
    )


def _until(ready: Callable[[], bool], child: _Child, what: str, bound: float = 60.0) -> None:
    deadline = time.monotonic() + bound
    while not ready():
        if child.poll() is not None:
            raise AssertionError(
                f"ended before {what}: {child.poll()}\n{child.stdout()}\n{child.stderr()}"
            )
        assert time.monotonic() < deadline, f"no {what}: {child.stderr()}"
        time.sleep(0.01)


def _wait_for(path: Path, child: _Child, bound: float = 60.0) -> None:
    _until(path.exists, child, path.name, bound)


def _interrupt(child: _Child, how: str) -> None:
    if how == "group":
        os.killpg(child.pid, signal.SIGINT)
    else:
        os.kill(child.pid, signal.SIGINT)


def _ended(child: _Child, bound: float) -> tuple[int, str, str, float]:
    started = time.monotonic()
    try:
        code = child.proc.wait(timeout=bound)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.proc.wait()
        raise AssertionError(
            f"still running after {bound} s\n{child.stdout()}\n{child.stderr()}"
        ) from None
    return code, child.stdout(), child.stderr(), time.monotonic() - started


def _outputs(stdout: str) -> str:
    return stdout.split("=== Workflow outputs ===", 1)[1].strip() if "===" in stdout else ""


def _alive(pid: int) -> bool:
    """Whether process ``pid`` lives and is not a zombie: its state from
    ``/proc`` where there is one, from ``ps`` elsewhere (macOS)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    if Path("/proc/self/stat").exists():
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return False
    else:
        listed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        if not listed:
            return False
        state = listed[0]
    return state != "Z"


_FLOW = '''
import os, subprocess, sys, time
from pathlib import Path
from wfpy import File, Port, action, agent, connect, guard, loop, task, workflow

MARKS = Path(os.environ["MARKS"])
MARKS.mkdir(parents=True, exist_ok=True)
if os.environ.get("IMPORT_SLEEP"):
    (MARKS / "importing").touch()
    time.sleep(60)
#: Where a test gives one, a file: a firing of Slow, and Spawn's child, end
#: once it is there, not after a time.
HOLD = os.environ.get("HOLD_UNTIL")


@task
class Src:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def emit(self) -> int:
        self._n += 1
        return self._n


@task
class Slow:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> str:
        (MARKS / f"slow-{In}").touch()
        if HOLD:
            deadline = time.monotonic() + 120
            while not os.path.exists(HOLD) and time.monotonic() < deadline:
                time.sleep(0.01)
        else:
            time.sleep(float(os.environ.get("SLOW_S", "1")))
        (MARKS / f"slow-{In}-ended").touch()
        return f"{In} slept"


@task
class Spawn:
    """A child process of its own, which it waits for."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> str:
        held = 'n=0; until [ -e "$0" ] || [ $n = 2400 ]; do sleep 0.05; n=$((n + 1)); done'
        child = subprocess.Popen(
            ["sh", "-c", held, HOLD] if HOLD else ["sleep", os.environ.get("SPAWN_S", "60")]
        )
        # Written whole under another name, then renamed: the test reads the
        # mark as soon as it exists, and a file being written can be empty.
        (MARKS / f".child-{In}.part").write_text(str(child.pid))
        os.replace(MARKS / f".child-{In}.part", MARKS / f"child-{In}")
        child.wait()
        return f"{In} waited"


@agent(prompt="a harbour, {in.In}", transport="local", model="slow",
       options={"steps": 100000}, timeout_ms=600_000)
class Draw:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@agent(prompt="a harbour, {in.In}", transport="http-media", model="media", timeout_ms=600_000)
class Media:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@task
class Text:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> str:
        return f"number {In}"


@workflow(outputs={"Out": str})
def worker():
    s, w = Src(), Slow()
    connect(s.Out, w.In)
    connect(w.Out, "Out")


@workflow(outputs={"Out": str})
def body():
    lp = loop([1, 2, 3])
    with lp:
        w = Slow()
        connect(lp.item, w.In)
        connect(w.Out, "Out")


@workflow(outputs={"Out": str})
def spawn():
    s, p = Src(), Spawn()
    connect(s.Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": File})
def draw():
    s, t, d = Src(), Text(), Draw()
    connect(s.Out, t.In)
    connect(t.Out, d.In)
    connect(d.Out, "Out")


@agent(prompt="a quay, {in.In}", transport="local", model="brief", options={"steps": 20})
class Brief:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@task
class Pair:
    _sent: bool = False

    class Ports:
        A = Port[int](direction="out")
        B = Port[int](direction="out")

    @action(consumes={}, produces={"A": 1, "B": 1})
    @guard(lambda self: not self._sent)
    def go(self):
        self._sent = True
        return 1, 2


@task
class Bug:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> str:
        (MARKS / "bug-started").touch()
        while not (MARKS / "stopping").exists():
            time.sleep(0.01)
        raise ValueError("a real bug, not the Ctrl-C")


@workflow(outputs={"Out": File})
def brief():
    s, t, d = Src(), Text(), Brief()
    connect(s.Out, t.In)
    connect(t.Out, d.In)
    connect(d.Out, "Out")


@workflow(outputs={"A": str, "B": str}, max_workers=2)
def failing():
    p, b, w = Pair(), Bug(), Slow()
    connect(p.A, b.In)
    connect(p.B, w.In)
    connect(b.Out, "A")
    connect(w.Out, "B")


@workflow(outputs={"A": str, "B": File}, max_workers=2)
def both():
    p, c, t, d = Pair(), Spawn(), Text(), Draw()
    connect(p.A, c.In)
    connect(p.B, t.In)
    connect(t.Out, d.In)
    connect(c.Out, "A")
    connect(d.Out, "B")


@workflow(outputs={"Out": File})
def media():
    s, t, m = Src(), Text(), Media()
    connect(s.Out, t.In)
    connect(t.Out, m.In)
    connect(m.Out, "Out")


@task
class Repeat:
    """As many numbers as its input says."""

    _left: int = 0
    _n: int = 0

    class Ports:
        Times = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"Times": 1}, produces={})
    def take(self, Times: int) -> None:
        self._left = Times

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._left > 0)
    def emit(self) -> int:
        self._left -= 1
        self._n += 1
        return self._n


@workflow(inputs={"Times": int}, outputs={"Out": str})
def times():
    r, w = Repeat(), Slow()
    connect("Times", r.Times)
    connect(r.Out, w.In)
    connect(w.Out, "Out")


@workflow(inputs={"Times": int}, outputs={"Out": str})
def spawned():
    r, p = Repeat(), Spawn()
    connect("Times", r.Times)
    connect(r.Out, p.In)
    connect(p.Out, "Out")
'''


def _project(tmp_path: Path, endpoint: str = "http://127.0.0.1:9/v1") -> Path:
    """The project of the rows, in a folder whose name has a space (the
    resume line is a command a shell runs as printed)."""
    root = tmp_path / "a project"
    (root / ".wfpy").mkdir(parents=True, exist_ok=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (root / ".wfpy" / "connectors.toml").write_text(
        '[models.slow]\nengine = "fake"\nstep_ms = 100\n'
        '[models.brief]\nengine = "fake"\nstep_ms = 100\n'
        f'[models.media]\nengine = "http"\nmodel = "x"\nendpoint = "{endpoint}"\n'
        'api_key_env = "WFPY_TEST_MEDIA_KEY"\napi = "openai"\n'
    )
    # The person's own file sends the key there (`_secret_pairs`).
    own = tmp_path / "config" / "wfpy" / "connectors.toml"
    own.parent.mkdir(parents=True, exist_ok=True)
    own.write_text(
        f'[models.media]\nendpoint = "{endpoint}"\napi_key_env = "WFPY_TEST_MEDIA_KEY"\n'
    )
    source = root / "flow.py"
    source.write_text(_FLOW)
    return source


def _last_json(stdout: str) -> Any:
    """The last line a child printed as JSON (its log lines may follow)."""
    return json.loads([line for line in stdout.splitlines() if line.startswith("{")][-1])


def _lines(stderr: str) -> list[str]:
    """What wfpy said on stderr, without its logging's lines."""
    return [line for line in stderr.splitlines() if line.startswith("wfpy: ")]


def _record(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "run.wf-run.json").read_text())


pytestmark_posix = pytest.mark.skipif(not POSIX, reason="SIGINT to a process and its group")


def _as_printed(tmp_path: Path, line: str, env: dict[str, str] | None = None) -> _Child:
    """The command a ``wfpy: ...`` line ends with, run as a shell would run
    it (its words split as a shell splits them), ``wfpy`` being this one."""
    words = shlex.split(line.split(": ", 2)[-1])
    assert words[:2] == ["wfpy", "run"], words
    return _wfpy(tmp_path, *words[1:], env=env)


@pytestmark_posix
@pytest.mark.parametrize("how", ["pid", "group"])
def test_one_ctrl_c_waits_for_the_firing_on_a_worker_and_resumes(tmp_path: Path, how: str) -> None:
    """The firing in flight ends and is kept, the next never begins; wfpy
    ends by SIGINT with two lines, the second a command that resumes the
    run when a shell runs it as printed: the run's folder and the file's
    have a space in their names, and the file has several workflows."""
    source = _project(tmp_path)
    out = tmp_path / "out dir"
    proc = _wfpy(
        tmp_path, "run", str(source), "--workflow", "worker", "--out-dir", str(out), "--run-id", "r"
    )
    _wait_for(tmp_path / "marks" / "slow-1", proc)
    _interrupt(proc, how)
    code, stdout, stderr, after = _ended(proc, 30)
    assert code == -signal.SIGINT, stderr
    assert "Traceback" not in stderr, stderr
    said = _lines(stderr)
    assert len(said) == 2, stderr
    assert "waiting for w (an action)" in said[0] and "Ctrl-C again" in said[0], said
    assert said[1].startswith("wfpy: run r stopped; resume it: wfpy run "), said
    # The firing in flight ended and was kept; the next one never began.
    assert "w finished" in stdout and not (tmp_path / "marks" / "slow-2").exists()
    run_dir = out / "r"
    assert (run_dir / "run.wf-checkpoint.json").is_file()
    assert _record(run_dir)["error"]["message"] == "KeyboardInterrupt"
    assert not list(out.glob("*.live.json")) and not list(run_dir.glob("*.live.json"))
    if how == "group":
        return

    quick = {**_env(tmp_path), "SLOW_S": "0.05"}
    resumed = _as_printed(tmp_path, said[1], env=quick)
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    whole = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--workflow",
        "worker",
        "--out-dir",
        str(out),
        "--run-id",
        "whole",
        env=quick,
    )
    whole_code, whole_out, whole_err, _ = _ended(whole, 60)
    assert whole_code == 0, whole_err
    assert _outputs(stdout) == _outputs(whole_out) != ""


@pytestmark_posix
def test_one_ctrl_c_in_a_loop_body_stops_between_two_of_its_firings(tmp_path: Path) -> None:
    """The body's firing is not interrupted, and the run stops after it,
    before the same node takes its next item."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    proc = _wfpy(
        tmp_path, "run", str(source), "--workflow", "body", "--out-dir", str(out), "--run-id", "r"
    )
    _wait_for(tmp_path / "marks" / "slow-1", proc)
    _interrupt(proc, "pid")
    code, stdout, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    said = _lines(stderr)
    assert len(said) == 2 and "waiting for w (an action)" in said[0], said
    assert "w finished" in stdout and not (tmp_path / "marks" / "slow-2").exists()
    run_dir = out / "r"
    assert (run_dir / "run.wf-checkpoint.json").is_file()
    quick = {**_env(tmp_path), "SLOW_S": "0.05"}
    resumed = _as_printed(tmp_path, said[1], env=quick)
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    whole = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--workflow",
        "body",
        "--out-dir",
        str(out),
        "--run-id",
        "whole",
        env=quick,
    )
    _, whole_out, _, _ = _ended(whole, 60)
    assert _outputs(stdout) == _outputs(whole_out) != ""


#: A main thread slow to run SIGINT's handler, as on a loaded machine: the
#: request is counted half a second after the signal reached the process.
_LATE_HANDLER = """
import time
from wfpy import _stop_runtime
_request = _stop_runtime.StopRequest.request
def _late(self):
    time.sleep(0.5)
    _request(self)
_stop_runtime.StopRequest.request = _late
"""


@pytestmark_posix
def test_a_ctrl_c_to_the_group_starts_no_firing_before_its_handler_runs(tmp_path: Path) -> None:
    """A Ctrl-C to the group ends the firing's own child at once; on a
    loaded machine the main thread ran SIGINT's handler later, and in
    between the scheduler started the next firing, whose child (60 s) the
    first stop then waited for: "still running after 30 s". The scheduler
    sees the SIGINT the moment it reaches the process (`arrived`)."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _LATE_HANDLER + "from wfpy.cli import main; main()", "wfpy"]
        + ["run", str(source), "--workflow", "spawn", "--out-dir", str(out), "--run-id", "r"],
        _env(tmp_path),
    )
    _wait_for(tmp_path / "marks" / "child-1", proc)
    _interrupt(proc, "group")
    code, _, stderr, took = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert not (tmp_path / "marks" / "child-2").exists(), "a firing started after the Ctrl-C"
    assert took < 15, took
    assert "stopped; resume it" in _lines(stderr)[-1], stderr


#: The stop's deadline past any write of a fast disk: its writes end first,
#: by that order and not by chance, and the stop ends as soon as they have.
_WRITES_FIRST = "import wfpy._stop_runtime as _stops; _stops.STOP_WAITS_S = 30.0\n"


@pytestmark_posix
@pytest.mark.parametrize("how", ["pid", "pid, a slow disk", "group", "with-a-host"])
def test_a_second_ctrl_c_ends_the_process_and_what_it_started(tmp_path: Path, how: str) -> None:
    """A firing that waits for a process of its own: the first Ctrl-C waits
    for it; the second ends wfpy by SIGINT, and the process with it. The
    record and the trace are written, no checkpoint; the run is continued by
    the command the line prints. To the group, the first Ctrl-C reaches the
    child too. With a model host beside the child, the two are ended side
    by side. On a fast disk the writes end before the stop's deadline (held
    past them here: `_WRITES_FIRST`), and the stop says two lines and leaves
    a whole record. A disk that does not keep up (the trace's and the
    record's writes held past the deadline) has the writes given up within
    STOP_WAITS_S + END_S: the ledger's line, no live file, the line that
    says so, and a line that continues the run from what is on disk."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    workflow = "both" if how == "with-a-host" else "spawn"
    argv = ["run", str(source), "--workflow", workflow, "--out-dir", str(out), "--run-id", "r"]
    boot = {"pid, a slow disk": _SLOW_DISK, "group": ""}.get(how, _WRITES_FIRST)
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + boot + "from wfpy.cli import main; main()", "wfpy", *argv],
        {**_env(tmp_path), "SLOW_WRITE_S": "30"},
    )
    _wait_for(tmp_path / "marks" / "child-1", proc)
    child = int((tmp_path / "marks" / "child-1").read_text())
    if how == "with-a-host":
        _until(lambda: "loaded slow" in proc.stdout() + proc.stderr(), proc, "the model loaded")
        (host,) = _hosts_of(proc.pid)
        # The model loaded in a process of its own, the host's child.
        models = _model_processes_of(host)
        assert len(models) == 1, models
    _interrupt(proc, "group" if how == "group" else "pid")
    if how == "group":
        # The child had the SIGINT too, and ended: the run stops after it.
        code, stdout, stderr, _ = _ended(proc, 30)
        assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
        assert len(_lines(stderr)) <= 2 and "stopped; resume it" in _lines(stderr)[-1], stderr
        assert not _alive(child)
        return
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    second = time.monotonic()
    _interrupt(proc, "pid")
    code, stdout, stderr, _ = _ended(proc, 30)
    took = time.monotonic() - second
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    said = _lines(stderr)
    given_up = (
        f"wfpy: the run's record and trace were not written within "
        f"{stop_runtime.STOP_WAITS_S} s (STOP_WAITS_S of a stop at once"
    )
    if how == "pid, a slow disk":
        assert len(said) == 3 and said[1].startswith(given_up), stderr
        # The stop's bound, and the end of the process: a wider bound here
        # for a loaded machine's start of the signal's handling.
        assert took < stop_runtime.STOP_WAITS_S + stop_runtime.END_S + 1.0, took
    else:
        assert len(said) == 2, stderr
    assert "stopped at once, without a checkpoint" in said[-1], stderr
    deadline = time.monotonic() + 10
    while _alive(child) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not _alive(child), "the firing's process outlived wfpy"
    if how == "with-a-host":
        while _alive(host) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _alive(host), "the model host outlived wfpy"
        while any(_alive(pid) for pid in models) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not any(_alive(pid) for pid in models), "the model's process outlived wfpy"
        return
    run_dir = out / "r"
    assert not (run_dir / "run.wf-checkpoint.json").exists()
    assert not list(out.glob("*.live.json")) and not list(run_dir.glob("*.live.json"))
    assert not list(run_dir.glob("*.tmp")), list(run_dir.iterdir())
    # Continued from its journal: the line names no step.
    words = shlex.split(said[-1][said[-1].index("wfpy run ") :])
    assert f"--resume-from={run_dir.resolve()}" in words, said
    assert not any(w.startswith("--at-step") for w in words), said
    assert "resume it from its journal, every firing that ended kept" in said[-1], said
    entry = _ledger_line(out, "r")
    step = journal_runtime.resumable_step(run_dir)
    if how == "pid":
        error = _record(run_dir)["error"]
        assert error["message"] == "KeyboardInterrupt" and error["stoppedAtOnce"] is True
        assert error["resumeBy"] == "journal" and error["resumableAtStep"] == step, error
        assert "recordWritten" not in entry and entry["error"] == error, entry
    else:
        # No trace on disk: a run again starts at step 0.
        assert not (run_dir / "run.wf-queues.json").exists()
        assert not (run_dir / "run.wf-run.json").exists()
        assert step == 0
        assert entry["recordWritten"] is False, entry
        assert entry["error"]["resumeBy"] == "journal", entry
        assert entry["error"]["resumableAtStep"] == 0, entry
    env = {**_env(tmp_path), "SPAWN_S": "0.1"}
    resumed = _as_printed(tmp_path, said[-1], env=env)
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    whole = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--workflow",
        "spawn",
        "--out-dir",
        str(out),
        "--run-id",
        "whole",
        env=env,
    )
    _, whole_out, _, _ = _ended(whole, 60)
    assert _outputs(stdout) == _outputs(whole_out) != ""


_CLOSING_FLOW = """
from wfpy import Port, action, connect, guard, task, workflow


@task
class Src:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def go(self):
        self._n += 1
        return self._n


@task
class Work:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x * 10


@workflow(outputs={"Out": int})
def flow():
    s = Src()
    w = Work()
    connect(s.Out, w.In)
    connect(w.Out, "Out")
"""

#: `w`'s first journal line held 3 s (a firing closing at the look, past
#: CLOSING_WAIT_S); with SLOW_RECORD, the record's write held 3 s too.
_CLOSING_BOOT = """
import os, pathlib, time
from wfpy import _journal_runtime
_record = _journal_runtime.Journal.record
def _held(self, plan, actor, *args, **kwargs):
    reached = pathlib.Path(os.environ["MARKS"], "reached")
    if actor.name == "w" and not reached.exists():
        reached.parent.mkdir(parents=True, exist_ok=True)
        reached.touch()
        time.sleep(3.0)
    return _record(self, plan, actor, *args, **kwargs)
_journal_runtime.Journal.record = _held
_write_text = pathlib.Path.write_text
def _slow(self, text, *args, **kwargs):
    if os.environ.get("SLOW_RECORD") and self.name.startswith("run.wf-run.json") \\
            and self.name.endswith("tmp"):
        _write_text(self, text[: len(text) // 2], *args, **kwargs)
        time.sleep(3.0)
    return _write_text(self, text, *args, **kwargs)
pathlib.Path.write_text = _slow
"""


#: A run whose tokens are *BIG* characters each: two made, one held by a
#: firing that never ends, and both given out as the workflow's outputs.
_BIG_FLOW = """
import os, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow


@task
class Big:
    _n: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def go(self):
        self._n += 1
        return str(self._n) * int(os.environ["BIG"])


@task
class Hold:
    _seen: bool = False

    class Ports:
        In = Port[str](direction="in")

    @action(consumes={"In": 1}, produces={})
    def go(self, x):
        if self._seen:
            return None
        self._seen = True
        (Path(os.environ["MARKS"]) / "holding").touch()
        while True:
            time.sleep(0.1)


@workflow(outputs={"Out": str})
def flow():
    b = Big()
    h = Hold()
    connect(b.Out, "Out")
    connect(b.Out, h.In)
"""


@pytestmark_posix
@pytest.mark.parametrize("size", [300_000, 30_000_000], ids=["300 KB", "30 MB"])
def test_a_stop_at_once_with_large_tokens_keeps_its_bound_and_its_line(
    tmp_path: Path, size: int
) -> None:
    """A stop at once of a run whose tokens are tens of MB: its writes of
    them held the interpreter's lock for a text's whole escape, the live
    file's removal waited for a firing's write of it, and the process table
    was read between those, so that the process ended at its bound with no
    ledger line, its live files and a ``.tmp`` left. Whatever the size: the
    ledger's one line (the outputs counted, not written), no live file,
    nothing half written, and the run continued from its journal; a record
    whole, or the line that says it was not written."""
    flow = tmp_path / "flow.py"
    flow.write_text(_BIG_FLOW)
    out = tmp_path / "out"
    (tmp_path / "marks").mkdir()
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + "from wfpy.cli import main; main()",
         "wfpy", "run", str(flow), "--workflow", "flow", "--out-dir", str(out), "--run-id", "r"],
        {**_env(tmp_path), "BIG": str(size)},
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "holding", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    second = time.monotonic()
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    took = time.monotonic() - second
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    # On this machine 0.2 s (300 KB) and 2.0 to 2.5 s (30 MB: the process's
    # own end of its memory comes after the bound).
    bound = stop_runtime.STOP_WAITS_S + stop_runtime.END_S + stop_runtime.LATE_S
    assert took < bound + 1.0, took
    files = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())
    assert not [f for f in files if f.endswith(".tmp") or ".live." in f], files
    entry = _ledger_line(out, "r")  # one line
    assert len(json.dumps(entry)) < 4096 and entry["outputTokens"]["Out"] >= 1, entry
    assert entry["error"]["resumeBy"] == "journal", entry
    run_dir = out / "r"
    said = _lines(stderr)
    if (run_dir / "run.wf-run.json").exists():
        assert len(said) == 2 and "recordWritten" not in entry, said
        assert _record(run_dir)["error"] == entry["error"]
    else:
        assert len(said) == 3 and "were not written within" in said[1], said
        assert entry["recordWritten"] is False, entry
    assert entry["error"]["resumableAtStep"] == journal_runtime.resumable_step(run_dir)
    assert "resume it from its journal" in said[-1] and "--at-step" not in said[-1], said


_MAIN = "from wfpy.cli import main; main()"

#: The live file's write (``run.wf-viewer.live.json``, the thread
#: ``wfpy-live``) held by the disk, from the firing that never ends on.
_LIVE_WRITE_HELD = """
import os, pathlib, threading, time

_write_text = pathlib.Path.write_text


def _held(self, text, *args, **kwargs):
    marks = pathlib.Path(os.environ["MARKS"])
    if threading.current_thread().name == "wfpy-live" and (marks / "holding").exists():
        (marks / "live-held").touch()
        time.sleep(60)
    return _write_text(self, text, *args, **kwargs)


pathlib.Path.write_text = _held
"""


@pytestmark_posix
def test_a_stop_at_once_waits_for_no_write_of_the_live_file(tmp_path: Path) -> None:
    """The live file's last state is asked for and not waited for: a disk
    that holds its write costs the stop neither its record nor its bound,
    and no live file is left."""
    flow = tmp_path / "flow.py"
    flow.write_text(_BIG_FLOW)
    out = tmp_path / "out"
    (tmp_path / "marks").mkdir()
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _LIVE_WRITE_HELD + _MAIN,
         "wfpy", "run", str(flow), "--workflow", "flow", "--out-dir", str(out), "--run-id", "r"],
        {**_env(tmp_path), "BIG": "1000"},
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "live-held", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    second = time.monotonic()
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    took = time.monotonic() - second
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert took < stop_runtime.STOP_WAITS_S + stop_runtime.END_S + 1.0, took
    error = _record(out / "r")["error"]
    assert [f["instance"] for f in error["firingsLeftRunning"]] == ["h"], error
    assert "recordWritten" not in _ledger_line(out, "r")
    assert "were not written within" not in stderr, stderr
    assert json.loads((out / "r" / "run.wf-queues.json").read_text())["stepCount"] == 2
    assert not list(out.rglob("*.live.json*")) and not list(out.rglob("*.tmp"))


#: The stop's writer's record (``run.wf-run.json``) written half, then held
#: until the stop at once, past its deadline, gives up on the writes into
#: the run's folder; then written whole, which the cut refuses: the writer
#: returns, its step counted, while the stop's cut waits for that write.
_RECORD_AT_THE_DEADLINE = """
import os, pathlib, threading, time
import wfpy._run_artifacts as _art

_write_text = pathlib.Path.write_text


def _held(self, text, *args, **kwargs):
    if self.name.startswith("run.wf-run.json") and self.name.endswith("tmp") and (
        threading.current_thread().name == "wfpy-stop-record"
    ):
        _write_text(self, text[: len(text) // 2], *args, **kwargs)
        pathlib.Path(os.environ["MARKS"], "record-held").touch()
        deadline = time.monotonic() + 60
        while str(self.parent) not in _art._CUT and time.monotonic() < deadline:
            time.sleep(0.005)
    return _write_text(self, text, *args, **kwargs)


pathlib.Path.write_text = _held
"""


@pytestmark_posix
def test_a_stop_at_once_whose_record_write_ends_at_the_cut_says_it_was_not_written(
    tmp_path: Path,
) -> None:
    """The stop's writer in its record's write at the deadline: the cut
    gives the write up and the writer returns, its step counted, while the
    cut waits for it. The run ended with no record, the ledger's line saying
    so (``recordWritten``), and no line on stderr, since the line was said
    from the writer's return (CI, 3.10 and 3.12, 30 MB tokens). The line is
    said from what the cut left: the record is not on disk."""
    flow = tmp_path / "flow.py"
    flow.write_text(_BIG_FLOW)
    out = tmp_path / "out"
    (tmp_path / "marks").mkdir()
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _RECORD_AT_THE_DEADLINE + _MAIN,
         "wfpy", "run", str(flow), "--workflow", "flow", "--out-dir", str(out), "--run-id", "r"],
        {**_env(tmp_path), "BIG": "1000"},
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "holding", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert (tmp_path / "marks" / "record-held").exists(), stderr
    run_dir = out / "r"
    assert not (run_dir / "run.wf-run.json").exists()
    files = sorted(str(f.relative_to(out)) for f in out.rglob("*") if f.is_file())
    assert not [f for f in files if f.endswith("tmp") or ".live." in f], files
    entry = _ledger_line(out, "r")
    assert entry["recordWritten"] is False and entry["error"]["resumeBy"] == "journal", entry
    said = _lines(stderr)
    assert len(said) == 3 and "were not written within" in said[1], said
    assert "resume it from its journal" in said[-1], said


@pytestmark_posix
@pytest.mark.parametrize("disk", ["fast", "slow"])
def test_a_stop_at_once_with_a_firing_closing_ends_within_its_bound(
    tmp_path: Path, disk: str
) -> None:
    """A stop at once whose look finds a firing closing (its journal line
    held past CLOSING_WAIT_S), then a record's write that does not keep up:
    the process ended at 1.85 s with no record, no ledger line, no line of
    the writes given up, its live files left, and a line naming step 0
    while the trace on disk held 3. The waits share one deadline: the
    process ends within STOP_WAITS_S + END_S, with the ledger's line, no
    live file, the line that says so, and a line that continues the run
    from what is on disk. On a fast disk, the record is whole and names the
    firing still closing."""
    flow = tmp_path / "flow.py"
    flow.write_text(_CLOSING_FLOW)
    out = tmp_path / "out"
    env = {**_env(tmp_path), **({"SLOW_RECORD": "1"} if disk == "slow" else {})}
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _CLOSING_BOOT + "from wfpy.cli import main; main()",
         "wfpy", "run", str(flow), "--workflow", "flow", "--out-dir", str(out), "--run-id", "b"],
        env,
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "reached", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    second = time.monotonic()
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    took = time.monotonic() - second
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    # A wider bound than the stop's for a loaded machine's start of the
    # handling; on this machine it ends at 1.6 s (slow) or 0.6 s (fast).
    assert took < stop_runtime.STOP_WAITS_S + stop_runtime.END_S + 1.0, took
    said = _lines(stderr)
    run_dir = out / "b"
    step = journal_runtime.resumable_step(run_dir)
    entry = _ledger_line(out, "b")
    assert not list(out.glob("*.live.json")) and not list(run_dir.glob("*.live.json"))
    assert not list(run_dir.glob("*.tmp")), list(run_dir.iterdir())
    assert "resume it from its journal, every firing that ended kept" in said[-1], said
    assert entry["error"]["resumeBy"] == "journal", entry
    assert entry["error"]["resumableAtStep"] == step, (entry, step)
    if disk == "slow":
        assert len(said) == 3 and "were not written within" in said[1], said
        assert not (run_dir / "run.wf-run.json").exists()
        assert entry["recordWritten"] is False, entry
    else:
        assert len(said) == 2, said
        error = _record(run_dir)["error"]
        assert error["resumableAtStep"] == step, error
        assert [f["instance"] for f in error["firingsStillClosing"]] == ["w"], error
        assert "recordWritten" not in entry


@pytestmark_posix
@pytest.mark.parametrize("stops", ["once", "at-once"])
def test_the_resume_line_keeps_the_runs_folder_and_options_and_its_record_the_inputs(
    tmp_path: Path, stops: str
) -> None:
    """The line a stopped run prints resumes the same run: run as printed in
    the folder the run was started in, the resumed run's folder is beside
    the stopped one's (not in that folder's ./wf-out), the options the run
    was given go with it, its inputs and id do not, and the resumed run's
    record says the inputs the run had. After one Ctrl-C (a checkpoint) and
    after two (its journal)."""
    source = _project(tmp_path)
    out = tmp_path / "out dir"
    workflow = "times" if stops == "once" else "spawned"
    proc = _wfpy(
        tmp_path, "run", str(source), "--workflow", workflow, "-i", "Times=2",
        "--out-dir", str(out), "--run-id", "r", "--validate", "warn", "--keep-intermediates",
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / ("slow-1" if stops == "once" else "child-1"), proc)
    _interrupt(proc, "pid")
    if stops == "at-once":
        _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
        _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    line = _lines(stderr)[-1]
    assert "--at-step" not in line, line  # a checkpoint, or the journal
    words = shlex.split(line.split(": ", 2)[-1])
    assert f"--out-dir={out}" in words, words
    assert "--validate=warn" in words, words
    assert "--keep-intermediates" in words, words
    assert not any(w.startswith(("-i", "--input", "--run-id")) for w in words), words
    stopped = _record(out / "r")
    assert stopped["inputs"] == {"Times": 2}

    env = {**_env(tmp_path), "SLOW_S": "0.05", "SPAWN_S": "0.1"}
    resumed = _as_printed(tmp_path, line, env=env)
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    assert not (tmp_path / "wf-out").exists()
    (again,) = [p for p in out.iterdir() if p.is_dir() and p.name != "r"]
    record = _record(again)
    assert record["resumedFrom" if stops == "once" else "resumedFromJournal"]
    assert record["inputs"] == stopped["inputs"]
    assert _outputs(stdout) != ""


_LATE_STEP = """
import os, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow

MARKS = Path(os.environ["MARKS"])


def wait_for(name):
    deadline = time.monotonic() + 60
    while not (MARKS / name).exists() and time.monotonic() < deadline:
        time.sleep(0.02)


@task
class Steps:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def go(self):
        self._n += 1
        (MARKS / f"steps-{self._n}{os.environ['HOLD']}").touch()
        return self._n


@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        (MARKS / f"holding{os.environ['HOLD']}").touch()
        wait_for(f"go{os.environ['HOLD']}")
        if os.environ.get("RAISES"):
            raise RuntimeError("its end raised")
        return 7


@workflow(outputs={"A": int, "B": int}, max_workers=2)
def flow():
    steps = Steps()
    holds = Holds()
    connect(steps.Out, "A")
    connect(holds.Out, "B")
"""

#: The orders a stop at once meets, forced: ``late``, the held firing let go
#: after the first stop and ended before the second, its step taken by the
#: scheduler only once the stop at once has written the trace, which waits
#: until it is (in memory, in no file); ``cut``, the held firing let go
#: once the stop at once has written the trace, and ended before the
#: process (a firing the stop cut, which returns, or raises, all the
#: same); ``half``, the held firing's journal line written half and the
#: writer held there (as a process killed in its write leaves it), and the
#: last step of `steps` taken once that line's number is counted, so that
#: the trace has a step whose firings the journal does not hold whole.
_STOP_ORDERS = """
import os, pathlib, threading, time
import wfpy._journal_runtime as _journal
import wfpy._run_artifacts as _artifacts
import wfpy._run_finalization as _fin
import wfpy._stop_runtime as _stop

_MARKS = pathlib.Path(os.environ["MARKS"])
_HOLD = os.environ["HOLD"]
_ORDER = os.environ.get("ORDER", "")
_HOLDS_FIRST = bool(os.environ.get("HOLDS_FIRST"))


def _until(test):
    deadline = time.monotonic() + 30
    while not test() and time.monotonic() < deadline:
        time.sleep(0.01)
    return test()


_write_trace = _fin._write_queue_trace


def _trace_then_a_late_step(plan, run_out_dir, finished_at, **kwargs):
    _write_trace(plan, run_out_dir, finished_at, **kwargs)
    if threading.current_thread().name != "wfpy-stop-record":
        return
    if _ORDER == "late":
        written = len(plan.queue_trace.steps)
        (_MARKS / ("trace-written" + _HOLD)).touch()
        if _until(lambda: len(plan.queue_trace.steps) > written):
            (_MARKS / ("late-step" + _HOLD)).touch()
    elif _ORDER == "cut":
        (_MARKS / ("go" + _HOLD)).touch()
        if _until((_MARKS / ("ended-holds" + _HOLD)).exists):
            (_MARKS / ("cut-ended" + _HOLD)).touch()


_fin._write_queue_trace = _trace_then_a_late_step

_journal_write = _journal.Journal._write


def _half_written(self, line):
    if _ORDER == "half" and line.get("actor") == "holds":
        text = __import__("json").dumps(line) + "\\n"
        self._file.write(text[: len(text) // 2])
        self._file.flush()
        (_MARKS / ("half" + _HOLD)).touch()
        time.sleep(120)
    return _journal_write(self, line)


_journal.Journal._write = _half_written

_journal_record = _journal.Journal.record


# Each journal line marked once written (journalled-<actor>-<fire>). With
# HOLDS_FIRST, the order a worker descheduled between its body's end and
# its line gives on a loaded machine: the line of holds first, then the
# third line of steps and its step, then the rest of the firing of holds.
def _record_in_order(self, plan, actor, *args, **kwargs):
    if _HOLDS_FIRST and actor.name == "steps" and actor.fire_count == 3:
        _until((_MARKS / ("journalled-holds-1" + _HOLD)).exists)
    seq = _journal_record(self, plan, actor, *args, **kwargs)
    (_MARKS / f"journalled-{actor.name}-{actor.fire_count}{_HOLD}").touch()
    if _HOLDS_FIRST and actor.name == "holds":
        _until((_MARKS / ("stepped-steps-3" + _HOLD)).exists)
    return seq


_journal.Journal.record = _record_in_order

_record_fire = _artifacts.QueueTraceCollector.record_fire


def _step_after_the_half_line(self, plan, actor):
    if _ORDER == "half" and actor.name == "steps" and actor.fire_count == 3:
        (_MARKS / ("go" + _HOLD)).touch()
        _until((_MARKS / ("half" + _HOLD)).exists)
    if _ORDER == "late" and actor.name == "holds":
        _until((_MARKS / ("trace-written" + _HOLD)).exists)
    fired = _record_fire(self, plan, actor)
    (_MARKS / f"stepped-{actor.name}-{actor.fire_count}{_HOLD}").touch()
    return fired


_artifacts.QueueTraceCollector.record_fire = _step_after_the_half_line

_request = _stop.StopRequest.request


def _request_marked(self):
    _request(self)
    (_MARKS / f"request-{self.level}{_HOLD}").touch()


_stop.StopRequest.request = _request_marked
_firing_ended = _stop.StopRequest.firing_ended


def _ended_marked(self, token, *args, **kwargs):
    firing = self.firings.get(token)
    _firing_ended(self, token, *args, **kwargs)
    if firing is not None:
        (_MARKS / ("ended-" + firing.path[-1] + _HOLD)).touch()


_stop.StopRequest.firing_ended = _ended_marked
"""


def _stop_at_once_in_order(
    tmp_path: Path, argv: list[str], hold: str, order: str
) -> tuple[str, Path]:
    """`wfpy run` of `_LATE_STEP` with *argv*, stopped at once in *order*:
    its last line, and its run's folder."""
    env = {**_env(tmp_path), "HOLD": hold, "ORDER": order.split(", ")[0]}
    if order == "cut, raising":
        env["RAISES"] = "1"
    holds_first = order == "late, holds first"
    if holds_first:
        env["HOLDS_FIRST"] = "1"
    order = env["ORDER"]
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _STOP_ORDERS + "from wfpy.cli import main; main()", "wfpy"]
        + argv,
        env,
    )
    marks = tmp_path / "marks"
    if order == "half":
        _wait_for(marks / f"half{hold}", proc)
    else:
        _wait_for(marks / f"holding{hold}", proc)
        if hold == "-1":  # a resumed run replays the steps, its marks untouched
            # The third line of `steps` in the journal, not its body's end:
            # a worker descheduled between the two let the line of `holds`
            # come first, which is the order `late, holds first` forces.
            third = f"steps-3{hold}" if holds_first else f"journalled-steps-3{hold}"
            _wait_for(marks / third, proc)
    _interrupt(proc, "pid")
    if order != "half":
        _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
        if order == "late":
            # The held firing ends before the stop at once: not cut by it.
            (marks / f"go{hold}").touch()
            _wait_for(marks / f"ended-holds{hold}", proc)
            if holds_first:
                # Its third step taken, after the line of `holds`.
                _wait_for(marks / f"stepped-steps-3{hold}", proc)
    else:
        # Its journal line held half written, the held firing has ended for
        # the stop, which names nothing in flight and says no line: the
        # first request is waited for by its mark (two SIGINTs that come
        # before the handler runs are one).
        _wait_for(marks / f"request-1{hold}", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    if order == "late":
        # The order was met: a step was taken after the trace was written.
        assert (marks / f"late-step{hold}").exists(), stderr
    if order == "cut":
        # The order was met: the firing the stop cut ended before the process,
        # and its end, raising or not, is said as no failure.
        assert (marks / f"cut-ended{hold}").exists(), stderr
        assert "Action holds.go raised" not in stderr, stderr
    line = _lines(stderr)[-1]
    (resume_from,) = [
        w for w in shlex.split(line.split(": ", 2)[-1]) if w.startswith("--resume-from=")
    ]
    return line, Path(resume_from.split("=", 1)[1])


def _the_step_is_on_disk(line: str, run_dir: Path) -> int:
    """The line continues the run from its journal, and the step the record
    names for a run again is one the trace and the journal on disk hold
    whole."""
    assert "--at-step" not in line and "resume it from its journal" in line, line
    step = _record(run_dir)["error"]["resumableAtStep"]
    assert step == journal_runtime.resumable_step(run_dir)
    assert _record(run_dir)["error"]["resumeBy"] == "journal"
    steps = json.loads((run_dir / "run.wf-queues.json").read_text())["steps"]
    _, entries = journal_runtime.load_journal(run_dir)
    assert 1 <= step <= len(steps), (step, len(steps))
    assert steps[step - 1]["journalSeq"] <= entries[-1]["seq"]
    return step


@pytestmark_posix
@pytest.mark.parametrize("order", ["late", "late, holds first", "cut", "cut, raising", "half"])
def test_a_stop_at_once_names_a_step_its_files_hold(tmp_path: Path, order: str) -> None:
    """The line of a stop at once named the scheduler's count of steps, read
    after the trace was written: a firing that ended meanwhile (its child
    ended by the stop) had a step in no file, and the line, run as printed,
    was refused (`has no step 4; its steps are 1 to 3`, both Python 3.12
    jobs of CI). The line and the record now name the last step the trace
    and the journal on disk hold whole, so a step whose firing's journal
    line was cut is not named either. Each run is resumed by its line as
    printed; the resumed run is stopped at once again the same way and
    resumed again by its own line; the outputs are a whole run's. A firing
    that ended before the stop at once, its line whole and its step in no
    file (``late``), is replayed by that continuation, not fired again."""
    source = tmp_path / "late.py"
    source.write_text(_LATE_STEP)
    (tmp_path / "marks").mkdir()
    out = tmp_path / "out"
    line, run_dir = _stop_at_once_in_order(
        tmp_path, ["run", str(source), "--out-dir", str(out), "--run-id", "r"], "-1", order
    )
    assert run_dir == out / "r"
    step = _the_step_is_on_disk(line, run_dir)
    _, entries = journal_runtime.load_journal(run_dir)
    left = _record(run_dir)["error"]["firingsLeftRunning"]
    if order.startswith("cut"):
        # `holds`, running at the stop at once, was cut by it: stopped in
        # the record, and neither journalled nor a step, though it returned
        # after (a resume would replay as its result what came of the stop).
        assert [(f["instance"], f["outcome"]) for f in left] == [("holds", "stopped")]
        assert not [e for e in entries if e["actor"] == "holds"], entries
    if order.startswith("late"):
        # `holds` ended before the stop at once: journalled, not left
        # running; its step, taken after the trace was written, is in no
        # file, and the line names the trace's last.
        assert left == []
        assert [e["actor"] for e in entries].count("holds") == 1, entries
        assert step == 3
    if order == "half":
        # The cut line is on disk, and is no step: the last step of `steps`
        # counts it, so the step named is the one before.
        assert not (run_dir / journal_runtime.JOURNAL).read_text().endswith("\n")
        assert step == 2
    if order.startswith("late"):
        # `holds` has happened past the step, whichever of its line and the
        # third of `steps` came first (`late, holds first`: CI's 3.12 job,
        # once, on a loaded runner): no step of the trace holds its firing.
        # The record names it, and a run again at the step fires it again,
        # with the code as it is, in both orders.
        past = _record(run_dir)["error"]["firingsEndedPastTheStep"]
        assert [(f["instance"], f["outcome"]) for f in past] == [("holds", "ended")], past
        (tmp_path / "marks" / "go-4").touch()
        again = _wfpy(
            tmp_path, "run", str(source), "--out-dir", str(out), "--run-id", "at3",
            f"--resume-from={run_dir}", "--at-step=3", env={**_env(tmp_path), "HOLD": "-4"},
        )  # fmt: skip
        code, _, stderr, _ = _ended(again, 60)
        assert code == 0, stderr
        assert (tmp_path / "marks" / "holding-4").exists(), stderr
        # The resume as printed (the continuation) replays it and fires it no more.
        resumed = _as_printed(tmp_path, line, env={**_env(tmp_path), "HOLD": "-2"})
        code, stdout, stderr, _ = _ended(resumed, 60)
        assert code == 0, stderr
        assert not (tmp_path / "marks" / "holding-2").exists()
    else:
        # Resumed as printed, and stopped at once again in the same order:
        # its line reads the same fact of its own files.
        words = shlex.split(line.split(": ", 2)[-1])
        line, again = _stop_at_once_in_order(tmp_path, words[1:], "-2", order)
        assert again.parent == out and again != run_dir
        _the_step_is_on_disk(line, again)
        (tmp_path / "marks" / "go-3").touch()
        resumed = _as_printed(tmp_path, line, env={**_env(tmp_path), "HOLD": "-3"})
        code, stdout, stderr, _ = _ended(resumed, 60)
        assert code == 0, stderr
    (tmp_path / "marks" / "go-3").touch()
    whole = _wfpy(
        tmp_path, "run", str(source), "--out-dir", str(out), "--run-id", "whole",
        env={**_env(tmp_path), "HOLD": "-3"},
    )  # fmt: skip
    _, whole_out, _, _ = _ended(whole, 60)
    assert _outputs(stdout) == _outputs(whole_out) != ""


def _step(actor: str, seq: int, kind: str = "internal") -> dict[str, Any]:
    return {"actorInstanceName": actor, "actorKind": kind, "journalSeq": seq}


@pytest.mark.parametrize(
    ("steps", "entries", "held"),
    [
        pytest.param(
            [_step("x", 1), _step("x", 3)],
            ["x", "u", "x"],
            {1: ["x"], 2: ["x", "x"]},
            id="top-level-its-step-in-no-file",
        ),
        pytest.param(
            [_step("x", 1), _step("x", 3)],
            ["x", "child/leaf", "x"],
            {1: ["x"], 2: ["x", "x"]},
            id="inside-a-nested-workflow-with-no-step",
        ),
        pytest.param(
            [_step("x", 1), _step("x", 2)],
            ["x", "x", "u"],
            {1: ["x"], 2: ["x", "x"]},
            id="after-the-last-step",
        ),
        pytest.param(
            [_step("x", 1), _step("lp", 3, "control-loop"), _step("x", 4)],
            ["x", "body", "lp", "x"],
            {1: ["x"], 2: ["x", "lp"], 3: ["x", "lp", "x"]},
            id="before-a-loop-s-step",
        ),
    ],
)
def test_a_firing_no_step_holds_is_past_every_step(
    tmp_path: Path, steps: list[dict[str, Any]], entries: list[str], held: dict[int, list[str]]
) -> None:
    """An actor the trace never shows is held by no step, a loop's neither: a
    top-level firing whose step a stop at once kept out of the trace, or a
    firing inside a nested workflow that has no step, came before a later
    step's line and was replayed at that step, though no step holds it (and
    the record did not list it past the step)."""
    (tmp_path / "run.wf-queues.json").write_text(json.dumps({"steps": steps}))
    lines = [{"actor": actor, "seq": seq} for seq, actor in enumerate(entries, start=1)]
    for step, actors in held.items():
        replayed = journal_runtime.entries_at_step(tmp_path, step, lines)
        assert [e["actor"] for e in replayed] == actors, step
        past = journal_runtime.past_the_step(tmp_path, step, lines)
        assert sorted(e["seq"] for e in replayed + past) == list(range(1, len(lines) + 1))


_CUT_FLOW = """
import os, time
from pathlib import Path
from wfpy import Port, action, connect, task, workflow

MARKS = Path(os.environ["MARKS"])
RUN = os.environ["RUN"]


def wait_for(name):
    deadline = time.monotonic() + 60
    while not (MARKS / name).exists() and time.monotonic() < deadline:
        time.sleep(0.01)


@task
class Ask:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        return In + "?"


@task
class Holds:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        (MARKS / f"holding-{RUN}").touch()
        wait_for(f"go-{RUN}")
        if os.environ.get("RAISES"):
            raise RuntimeError("its end raised")
        (MARKS / f"returned-{RUN}").touch()
        return In + "!"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def chain():
    a, b, c = Ask(), Holds(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, c.In)
    connect(c.Out, "Out")
"""

#: The ends a firing running at a stop at once meets, forced: ``never``,
#: held until the process ends; ``raises`` and ``returns``, let go after
#: the stop's look and ended before its trace is written (the trace's
#: write waits for its end), raising or returning its output; ``closing``,
#: ended before the look (its body returned, its end settled), its output
#: queued only once the look has been made; ``held-at-journal``,
#: ``held-at-publish`` and ``held-at-step``, ended before the look and
#: held, until the process ends, before its journal line, before its
#: output is queued, and before its step is recorded (past CLOSING_WAIT_S).
_CUT_ORDERS = """
import os, pathlib, threading, time
import wfpy._run_finalization as _fin
import wfpy._stop_runtime as _stop
import wfpy.runner as _runner

_MARKS = pathlib.Path(os.environ["MARKS"])
_RUN = os.environ["RUN"]
_ORDER = os.environ.get("ORDER", "")


def _until(test):
    deadline = time.monotonic() + 30
    while not test() and time.monotonic() < deadline:
        time.sleep(0.005)
    return test()


_write_trace = _fin._write_queue_trace


def _trace_after_the_end(plan, run_out_dir, finished_at, **kwargs):
    if threading.current_thread().name == "wfpy-stop-record" and _ORDER in ("raises", "returns"):
        (_MARKS / ("go-" + _RUN)).touch()
        if _until((_MARKS / ("ended-b-" + _RUN)).exists):
            (_MARKS / ("ended-before-the-trace-" + _RUN)).touch()
    return _write_trace(plan, run_out_dir, finished_at, **kwargs)


_fin._write_queue_trace = _trace_after_the_end

_cut_at_once = _stop.StopRequest.cut_at_once


def _looked(self):
    left = _cut_at_once(self)
    (_MARKS / ("looked-" + _RUN)).touch()
    return left


_stop.StopRequest.cut_at_once = _looked

_publish = _runner.Queue.publish


def _held():
    (_MARKS / ("holding-its-end-" + _RUN)).touch()
    time.sleep(60)


def _published_after_the_look(self, value):
    if _ORDER == "held-at-publish" and self.from_actor == "b":
        _held()
    if _ORDER == "closing" and self.from_actor == "b":
        if _until((_MARKS / ("looked-" + _RUN)).exists):
            (_MARKS / ("published-after-the-look-" + _RUN)).touch()
    return _publish(self, value)


_runner.Queue.publish = _published_after_the_look

import wfpy._journal_runtime as _journal
import wfpy._run_artifacts as _artifacts

_journal_record = _journal.Journal.record


def _journal_held(self, plan, actor, *args, **kwargs):
    if _ORDER == "held-at-journal" and actor.name == "b":
        _held()
    return _journal_record(self, plan, actor, *args, **kwargs)


_journal.Journal.record = _journal_held

_record_fire = _artifacts.QueueTraceCollector.record_fire


def _step_held(self, plan, actor, *args, **kwargs):
    if _ORDER == "held-at-step" and actor.name == "b":
        _held()
    return _record_fire(self, plan, actor, *args, **kwargs)


_artifacts.QueueTraceCollector.record_fire = _step_held

_firing_ended = _stop.StopRequest.firing_ended


def _ended_marked(self, token, *args, **kwargs):
    firing = self.firings.get(token)
    _firing_ended(self, token, *args, **kwargs)
    if firing is not None:
        (_MARKS / ("ended-" + firing.path[-1] + "-" + _RUN)).touch()


_stop.StopRequest.firing_ended = _ended_marked
"""


@pytestmark_posix
@pytest.mark.parametrize(
    "order",
    ["never", "raises", "returns", "closing", "held-at-journal", "held-at-publish", "held-at-step"],
)
def test_the_queues_of_a_stop_at_once_are_what_its_look_found(tmp_path: Path, order: str) -> None:
    """What the files of a stop at once say of the queues is what its look
    found, whenever the end of a firing it cut comes: none, a raise (its
    input was given back to its queue), a return (its output was queued).
    The input the cut firing had taken is said as taken by it, in its entry
    of the record (`taken`), and on no queue; it has no journal line and no
    step. A firing that had ended at the look, its output queued only after
    the look, is in the files whole (its output in the leftovers, its
    entry in the journal). One whose end is held past CLOSING_WAIT_S may be
    in the files in part: no journal line (held before it), a journal line
    and its output on no queue (held before its output is queued); the
    record lists it in ``firingsStillClosing``, with what it had taken. One
    held after its output was queued and before its step is in the files
    whole but for its step, which the trace's steps end before. Each run,
    resumed by its line as printed, gives a whole run's output, once."""
    source = tmp_path / "chain.py"
    source.write_text(_CUT_FLOW)
    marks = tmp_path / "marks"
    marks.mkdir()
    out = tmp_path / "out"
    env = {**_env(tmp_path), "RUN": "r", "ORDER": order}
    if order == "raises":
        env["RAISES"] = "1"
    argv = ["run", str(source), "--out-dir", str(out), "--run-id", "r", "--input", "Text=x"]
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _CUT_ORDERS + "from wfpy.cli import main; main()", "wfpy"]
        + argv,
        env,
    )
    _wait_for(marks / "holding-r", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    if order == "closing":
        # Its body returns before the stop at once: not cut by it.
        (marks / "go-r").touch()
        _wait_for(marks / "returned-r", proc)
    elif order.startswith("held"):
        # Its end settled (`ended`) and held there.
        (marks / "go-r").touch()
        _wait_for(marks / "holding-its-end-r", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    run_dir = out / "r"
    error = _record(run_dir)["error"]
    trace = json.loads((run_dir / "run.wf-queues.json").read_text())
    _, entries = journal_runtime.load_journal(run_dir)
    journalled = [e["actor"] for e in entries]
    if order == "closing":
        assert (marks / "published-after-the-look-r").exists(), stderr
        assert error["firingsLeftRunning"] == []
        assert trace["leftovers"] == [{"queueId": "b.Out-->c.In", "count": 1}], trace
        assert journalled == ["a", "b"], entries
        assert error["resumableAtStep"] in (1, 2), error
    elif order.startswith("held"):
        assert error["firingsLeftRunning"] == []
        steps = [step["actorInstanceName"] for step in trace["steps"]]
        assert steps == ["a"], trace["steps"]
        assert error["resumableAtStep"] == 1, error
        if order == "held-at-step":
            # Out of the firings, its output queued: whole but for its step.
            assert "firingsStillClosing" not in error, error
            assert trace["leftovers"] == [{"queueId": "b.Out-->c.In", "count": 1}], trace
            assert journalled == ["a", "b"], entries
        else:
            (closing,) = error["firingsStillClosing"]
            assert closing["instance"] == "b" and closing["outcome"] == "ended", closing
            assert closing["taken"] == [{"queueId": "a.Out-->b.In", "count": 1}], closing
            assert trace["leftovers"] == [], trace
            assert journalled == (["a"] if order == "held-at-journal" else ["a", "b"]), entries
    else:
        if order != "never":
            # The order was met: its end came after the look, before the trace.
            assert (marks / "ended-before-the-trace-r").exists(), stderr
        assert "Action b.go raised" not in stderr, stderr
        (left,) = error["firingsLeftRunning"]
        assert left["instance"] == "b" and left["outcome"] == "stopped", left
        assert left["taken"] == [{"queueId": "a.Out-->b.In", "count": 1}], left
        assert "error" not in left
        assert trace["leftovers"] == [], trace
        assert journalled == ["a"], entries
        assert error["resumableAtStep"] == 1, error
    # Resumed by its line, as printed: a whole run's output, once.
    line = _lines(stderr)[-1]
    (marks / "go-resumed").touch()
    resumed = _as_printed(tmp_path, line, env={**_env(tmp_path), "RUN": "resumed"})
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: x?!?", stdout


#: `_CUT_FLOW`'s tasks, ``b`` inside a nested workflow, and beside it a
#: firing (``h``) that holds the run until the stop at once.
_NESTED_FLOW = (
    _CUT_FLOW.split("@workflow")[0]
    + """
@task
class Stays:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        (MARKS / f"staying-{RUN}").touch()
        wait_for(f"release-{RUN}")
        return In + "."


@workflow(inputs={"In": str}, outputs={"Out": str})
def inner():
    b = Holds()
    connect("In", b.In)
    connect(b.Out, "Out")


@workflow(inputs={"Text": str}, outputs={"Out": str, "Side": str}, max_workers=3)
def nested():
    a, i, c, h = Ask(), inner(), Ask(), Stays()
    connect("Text", a.In)
    connect(a.Out, i.In)
    connect(i.Out, c.In)
    connect(c.Out, "Out")
    connect("Text", h.In)
    connect(h.Out, "Side")
"""
)

#: The nested workflow's boundary against the stop at once's look, forced.
#: Its output port has no queue: ``b``'s firing puts its token on the
#: parent's queue (``i.Out-->c.In``) and queues it at its end, as any
#: output. ``before``: ``b`` ended whole before the look; ``closing``: its
#: body returned before the look, its output queued after it; ``cut``: it
#: runs at the look, its return let go after the look and come before the
#: trace; ``held-at-publish``: its body returned before the look, its
#: output held past CLOSING_WAIT_S. ``feed-cut``: the input side, the look
#: made while the nested workflow's feed has taken its token from the
#: parent's queue (``a.Out-->i.In``) and not yet put it on the child's.
_BOUNDARY = """
import os, pathlib, threading, time
import wfpy._run_finalization as _fin
import wfpy._stop_runtime as _stop
import wfpy.runner as _runner

_MARKS = pathlib.Path(os.environ["MARKS"])
_RUN = os.environ["RUN"]
_ORDER = os.environ.get("ORDER", "")


def _until(test, bound=30):
    deadline = time.monotonic() + bound
    while not test() and time.monotonic() < deadline:
        time.sleep(0.005)
    return test()


_cut_at_once = _stop.StopRequest.cut_at_once


def _looked(self):
    left = _cut_at_once(self)
    (_MARKS / ("looked-" + _RUN)).touch()
    return left


_stop.StopRequest.cut_at_once = _looked
_firing_ended = _stop.StopRequest.firing_ended


def _ended_marked(self, token, *args, **kwargs):
    firing = self.firings.get(token)
    _firing_ended(self, token, *args, **kwargs)
    if firing is not None:
        (_MARKS / ("ended-" + firing.path[-1] + "-" + _RUN)).touch()


_stop.StopRequest.firing_ended = _ended_marked
_write_trace = _fin._write_queue_trace


def _trace_after_the_end(plan, run_out_dir, finished_at, **kwargs):
    if threading.current_thread().name == "wfpy-stop-record" and _ORDER == "cut":
        (_MARKS / ("go-" + _RUN)).touch()
        if _until((_MARKS / ("ended-b-" + _RUN)).exists):
            (_MARKS / ("ended-before-the-trace-" + _RUN)).touch()
    return _write_trace(plan, run_out_dir, finished_at, **kwargs)


_fin._write_queue_trace = _trace_after_the_end
_publish = _runner.Queue.publish
_enqueue = _runner.Queue.enqueue


def _published(self, value):
    if self.id == "i.Out-->c.In":
        if _ORDER == "held-at-publish":
            (_MARKS / ("holding-its-end-" + _RUN)).touch()
            time.sleep(60)
        if _ORDER == "closing" and _until((_MARKS / ("looked-" + _RUN)).exists):
            (_MARKS / ("published-after-the-look-" + _RUN)).touch()
    return _publish(self, value)


def _fed(self, value):
    if _ORDER == "feed-cut" and self.id == "WF.In-->b.In" and _RUN == "r":
        (_MARKS / "feeding").touch()
        _until((_MARKS / ("looked-" + _RUN)).exists)
    return _enqueue(self, value)


_runner.Queue.publish = _published
_runner.Queue.enqueue = _fed
"""


@pytestmark_posix
@pytest.mark.parametrize("order", ["before", "closing", "cut", "held-at-publish", "feed-cut"])
def test_a_nested_workflows_output_is_where_the_look_found_it(tmp_path: Path, order: str) -> None:
    """A nested workflow's output port has no queue of its own: the firing
    of its producer (``b``) puts the token on the parent's queue
    (``i.Out-->c.In``) at its end, so what the files of a stop at once say
    of it follows from that firing's end alone, as for any firing (`_cut`
    rows of `test_the_queues_of_a_stop_at_once_are_what_its_look_found`):
    ended before the look, or ended and queued after it within
    CLOSING_WAIT_S, it is on the parent's queue; cut, it is on none and
    ``b``'s record entry says the token it had taken; held past the bound,
    ``b`` is in ``firingsStillClosing``. The nested workflow's feed is a
    firing too: cut between its take and its put, its entry says the token
    taken (``a.Out-->i.In``), on no queue, and nothing ran in the child.
    The trace names no queue of the child's output port. Each run, resumed
    by its line as printed, gives a whole run's outputs, once."""
    source = tmp_path / "nested.py"
    source.write_text(_NESTED_FLOW)
    marks = tmp_path / "marks"
    marks.mkdir()
    out = tmp_path / "out"
    env = {**_env(tmp_path), "RUN": "r", "ORDER": order}
    argv = ["run", str(source), "--workflow", "nested", "--out-dir", str(out), "--run-id", "r"]
    argv += ["--input", "Text=x"]
    boot = _BOOT + _BOUNDARY + "from wfpy.cli import main; main()"
    proc = _Child(tmp_path, [sys.executable, "-c", boot, "wfpy", *argv], env)
    _wait_for(marks / ("feeding" if order == "feed-cut" else "holding-r"), proc)
    _wait_for(marks / "staying-r", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    if order == "before":
        (marks / "go-r").touch()
        _wait_for(marks / "ended-b-r", proc)
    elif order == "closing":
        (marks / "go-r").touch()
        _wait_for(marks / "returned-r", proc)
    elif order == "held-at-publish":
        (marks / "go-r").touch()
        _wait_for(marks / "holding-its-end-r", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    run_dir = out / "r"
    error = _record(run_dir)["error"]
    trace = json.loads((run_dir / "run.wf-queues.json").read_text())
    _, entries = journal_runtime.load_journal(run_dir)
    journalled = [e["actor"] for e in entries]
    left = {firing["instance"]: firing for firing in error["firingsLeftRunning"]}
    assert left["h"]["taken"] == [{"queueId": "WF.Text-->h.In", "count": 1}], left
    ids = {q["queueId"] for step in trace["steps"] for q in step["queueSizes"]}
    assert "b.Out-->WF.Out" not in ids, ids
    on_the_parents = [{"queueId": "i.Out-->c.In", "count": 1}]
    if order in ("before", "closing"):
        if order == "closing":
            assert (marks / "published-after-the-look-r").exists(), stderr
        assert set(left) == {"h"}, left
        assert trace["leftovers"] == on_the_parents, trace
        assert journalled == ["a", "i/b"], entries
        # The child's entry names the parent's queue it put the token on.
        assert entries[1]["produced"] == [[":i.Out-->c.In", ["x?!"]]], entries
        assert "firingsStillClosing" not in error, error
    elif order == "cut":
        assert (marks / "ended-before-the-trace-r").exists(), stderr
        assert set(left) == {"h", "i/b"}, left
        assert left["i/b"]["taken"] == [
            {"queueId": "i:WF.In-->b.In", "count": 1, "instancePath": ["i"]}
        ], left
        assert trace["leftovers"] == [], trace
        assert journalled == ["a"], entries
    elif order == "held-at-publish":
        assert set(left) == {"h"}, left
        (closing,) = error["firingsStillClosing"]
        assert closing["instance"] == "i/b" and closing["outcome"] == "ended", closing
        assert trace["leftovers"] == [], trace
        assert journalled == ["a", "i/b"], entries
    else:
        assert set(left) == {"h", "i"}, left
        assert left["i"]["taken"] == [{"queueId": "a.Out-->i.In", "count": 1}], left
        assert trace["leftovers"] == [], trace
        assert not (marks / "holding-r").exists(), "the child ran"
        assert journalled == ["a"], entries
    assert "outputsStillForwarding" not in error, error

    line = _lines(stderr)[-1]
    (marks / "go-resumed").touch()
    (marks / "release-resumed").touch()
    resumed = _as_printed(tmp_path, line, env={**_env(tmp_path), "RUN": "resumed"})
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: x?!?\n  Side: x.", stdout


_TOOL_FLOW = """
import os
from wfpy import File, Port, connect, tool, workflow

MARKS = os.environ["MARKS"]


@tool(cmd="sh", args=["-c", f": > {MARKS}/tool-started; sleep 30; echo {{in.In}} > {{out.Out}}"])
class Waits:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@workflow(inputs={"Text": str}, outputs={"Out": File(ext=".txt")})
def flow():
    w = Waits()
    connect("Text", w.In)
    connect(w.Out, "Out")
"""

#: The tool's writes to the shared context, logged as they are made; the
#: trace of the stop at once written once the tool's firing has ended (the
#: stop's kill of the tool, side by side with the writer, ends it).
_TOOL_CONTEXT = """
import json, os, pathlib, threading, time
import wfpy._run_finalization as _fin
import wfpy._step_external_runtime as _ext
import wfpy._stop_runtime as _stop

_MARKS = pathlib.Path(os.environ["MARKS"])
_apply = _ext._apply_context_patch


def _logged(plan, actor, policy, patch, **kwargs):
    with open(_MARKS / "context.jsonl", "a") as said:
        for op in patch.get("ops", []):
            said.write(json.dumps(op.get("value"), default=str) + "\\n")
    return _apply(plan, actor, policy, patch, **kwargs)


_ext._apply_context_patch = _logged
_write_trace = _fin._write_queue_trace


def _after_the_tool(plan, run_out_dir, finished_at, **kwargs):
    if threading.current_thread().name == "wfpy-stop-record":
        deadline = time.monotonic() + 30
        while not (_MARKS / "ended-w").exists() and time.monotonic() < deadline:
            time.sleep(0.005)
    return _write_trace(plan, run_out_dir, finished_at, **kwargs)


_fin._write_queue_trace = _after_the_tool
_firing_ended = _stop.StopRequest.firing_ended


def _ended_marked(self, token, *args, **kwargs):
    firing = self.firings.get(token)
    _firing_ended(self, token, *args, **kwargs)
    if firing is not None:
        (_MARKS / ("ended-" + firing.path[-1])).touch()


_stop.StopRequest.firing_ended = _ended_marked
"""


@pytestmark_posix
def test_a_tool_the_stop_at_once_cut_says_its_call_stopped(tmp_path: Path) -> None:
    """A tool node with no terminal, running at a stop at once: the stop's
    kill ends its child, and its call's result in the shared context
    (`tools.calls.<name>`) says `stopped`, as the record does, not
    `failed` with the exit code the kill gave it."""
    source = tmp_path / "tool.py"
    source.write_text(_TOOL_FLOW)
    marks = tmp_path / "marks"
    marks.mkdir()
    argv = ["run", str(source), "--out-dir", str(tmp_path / "out"), "--run-id", "r"]
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _TOOL_CONTEXT + "from wfpy.cli import main; main()", "wfpy"]
        + [*argv, "--input", "Text=x"],
        _env(tmp_path),
    )
    _wait_for(marks / "tool-started", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert (marks / "ended-w").exists(), stderr
    (left,) = _record(tmp_path / "out" / "r")["error"]["firingsLeftRunning"]
    assert (left["instance"], left["outcome"]) == ("w", "stopped"), left
    said = [json.loads(line) for line in (marks / "context.jsonl").read_text().splitlines()]
    assert [call["phase"] for call in said] == ["request", "result"], said
    assert said[-1]["status"] == "stopped", said


#: A disk that does not keep up with the end of a run: the trace's and the
#: record's files are written half, then the rest after SLOW_WRITE_S. The
#: trace is written in parts (`_run_artifacts._write_parts`).
_SLOW_DISK = """
import os, pathlib, time
import wfpy._run_artifacts as _slow_art
_write_text = pathlib.Path.write_text
def _slow(self, text, *args, **kwargs):
    if self.name == "run.wf-run.json.tmp":
        _write_text(self, text[: len(text) // 2], *args, **kwargs)
        pathlib.Path(os.environ["MARKS"], "writing-" + self.name).touch()
        time.sleep(float(os.environ["SLOW_WRITE_S"]))
    return _write_text(self, text, *args, **kwargs)
pathlib.Path.write_text = _slow
_write_parts = _slow_art._write_parts
def _slow_parts(tmp, parts, given_up):
    def half_then_the_rest(parts=list(parts)):
        yield from parts[: len(parts) // 2]
        if tmp.name == "run.wf-queues.json.tmp":
            pathlib.Path(os.environ["MARKS"], "writing-" + tmp.name).touch()
            time.sleep(float(os.environ["SLOW_WRITE_S"]))
        yield from parts[len(parts) // 2 :]
    return _write_parts(tmp, half_then_the_rest(), given_up)
_slow_art._write_parts = _slow_parts
"""


@pytest.mark.parametrize("held_by", ["the stop", "the run's thread"])
def test_a_stop_at_once_ends_its_waits_by_one_deadline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    held_by: str,
) -> None:
    """Every wait of a stop at once ends by one deadline, STOP_WAITS_S from
    the second request, whatever each would take: the wait for a record the
    run's thread is writing (RECORD_WAIT_S), the wait for the firings
    closing at its look (CLOSING_WAIT_S), the end of the processes
    (TERM_WAIT_S) and its writes; what follows (the live files, the writes
    given up, the ledger's line, its line) is done in the END_S the main
    thread gives past it. Each wait here is held at its longest, and the
    writes past the deadline."""
    control = stop_runtime.RunControl(stop_runtime.StopRequest(), tmp_path / "r", None)
    control.owns_process = True
    seen: list[str] = []
    release = threading.Event()

    def write(claimed: bool, deadline: float) -> int:
        seen.append(f"writing at {time.monotonic() - control.hard_since:.2f}")
        time.sleep(max(0.0, min(stop_runtime.CLOSING_WAIT_S, deadline - time.monotonic())))
        release.wait(10)  # a disk that does not keep up
        return 7

    def processes(deadline: float) -> None:
        seen.append("ended")
        time.sleep(max(0.0, min(stop_runtime.TERM_WAIT_S, deadline - time.monotonic())))

    control.write_stopped = write
    control.cut_writes = lambda: seen.append("cut") or 3
    control.clean_live = lambda: seen.append("live")
    monkeypatch.setattr(stop_runtime, "end_the_processes", processes)
    intervals: list[float] = []  # the process's own, kept for the next tests
    monkeypatch.setattr(sys, "setswitchinterval", intervals.append)
    if held_by == "the run's thread":
        assert control.claim_record(by_run=True)
    control.stop.request()
    control.stop.request()
    control.hard_since = time.monotonic()
    try:
        stop_runtime.hard_stop(control)
        took = time.monotonic() - control.hard_since
    finally:
        release.set()
    assert stop_runtime.STOP_WAITS_S <= took < stop_runtime.STOP_WAITS_S + 0.2, took
    # The live files first: a few removals, which nothing after needs.
    assert seen[-2:] == ["live", "cut"] and control.steps == 3, seen
    assert intervals == [stop_runtime.STOP_SWITCH_S], intervals
    assert "not written within" in capsys.readouterr().err
    if held_by == "the run's thread":
        # Its record wait came first, RECORD_WAIT_S of the deadline.
        (writing,) = [x for x in seen if x.startswith("writing")]
        assert float(writing.split()[-1]) >= stop_runtime.RECORD_WAIT_S, seen
    # The main thread's bound is END_S past the stop's deadline, and
    # LATE_S more where what follows the waits has begun and not ended (a
    # run's threads busy with the interpreter's lock slow it).
    assert control.ending and not control.hard_done
    control.hard_started = True
    started = time.monotonic()
    assert stop_runtime.waited(control)
    took_main = time.monotonic() - started
    # Under `wfpy run` the command's own last writes end by the same time.
    late = control.ends_by() - control.hard_since - stop_runtime.LAST_WRITES_S - took
    assert control.ends_by() - control.hard_since == pytest.approx(
        stop_runtime.STOP_WAITS_S + stop_runtime.END_S + stop_runtime.LATE_S
    )
    assert late - 0.05 < took_main < late + 0.2, (took_main, late)
    control.ending = False  # its waits not yet past: END_S alone
    started = time.monotonic()
    assert stop_runtime.waited(control)
    assert time.monotonic() - started < 0.2


@pytestmark_posix
def test_a_stop_at_once_past_the_records_bound_leaves_nothing_half_written(
    tmp_path: Path,
) -> None:
    """Past the bound of a stop at once the process ended in the middle of
    the trace's write: `run.wf-queues.json.tmp` was left half written, and
    the line said the run could not be resumed at a step, which its journal
    can. The writes are given up, their files removed, and the line
    continues the run from its journal, the firing it holds whole kept."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    env = {**_env(tmp_path), "SPAWN_S": "1", "SLOW_WRITE_S": "30"}
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _SLOW_DISK + "from wfpy.cli import main; main()", "wfpy"]
        + ["run", str(source), "--workflow", "spawned", "-i", "Times=2", "--out-dir", str(out)]
        + ["--run-id", "r"],
        env,
    )
    _wait_for(tmp_path / "marks" / "child-1", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    _interrupt(proc, "pid")
    code, _, stderr, took = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert (tmp_path / "marks" / "writing-run.wf-queues.json.tmp").exists()
    assert took < 20, took
    left = sorted(p.name for p in (out / "r").iterdir() if p.name.endswith(".tmp"))
    assert left == [], left
    said = _lines(stderr)
    assert said[-2] == (
        f"wfpy: the run's record and trace were not written within "
        f"{stop_runtime.STOP_WAITS_S} s (STOP_WAITS_S of a stop at once: a slow disk, "
        "or a trace too large to write in it): what was not written is left out, nothing "
        "half written is kept, and the run's journal holds every firing that ended"
    ), said
    # No trace on disk, so no step; the journal holds the firing that ended
    # whole, which step 0 replays.
    assert said[-1].startswith(
        "wfpy: run r stopped at once, without a checkpoint; resume it from its journal, "
        "every firing that ended kept: wfpy run "
    ), said
    assert not any(w.startswith("--at-step") for w in shlex.split(said[-1])), said
    # The ledger has the run, says its folder has no record, and how it is
    # resumed, as the line does: the stop's own line, its writer held before
    # its record.
    entry = _ledger_line(out, "r")
    assert entry["recordWritten"] is False, entry
    assert entry["error"]["stoppedAtOnce"] is True
    assert entry["error"]["resumeBy"] == "journal", entry
    assert entry["error"]["resumableAtStep"] == 0, entry
    resumed = _as_printed(tmp_path, said[-1], env={**_env(tmp_path), "SPAWN_S": "0.1"})
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: ['1 waited', '2 waited']", stdout


def _ledger_line(out: Path, run_id: str) -> dict[str, Any]:
    """The one line of *run_id* in the ledger (``run-log.jsonl``) of *out*."""
    lines = [json.loads(line) for line in (out / "run-log.jsonl").read_text().splitlines()]
    (entry,) = [line for line in lines if line["runId"] == run_id]
    return entry


#: The record's write of a stop at once held past its deadline: let go
#: once the stop has given up on it (``writer-first``, the stop's line
#: waiting until the writer's write, refused, has returned), or held until
#: the process ends (``stop-first``).
_RECORD_HELD = """
import os, pathlib, time
import wfpy._run_artifacts as _art
import wfpy._run_finalization as _fin

_MARKS = pathlib.Path(os.environ["MARKS"])
_LEDGER = os.environ["LEDGER"]


def _until(test, bound):
    deadline = time.monotonic() + bound
    while not test() and time.monotonic() < deadline:
        time.sleep(0.005)


_write = _fin._write_text_atomic


def _held_record(path, text, *args, **kwargs):
    if path.name == "run.wf-run.json":
        (_MARKS / "record-held").touch()
        _until(lambda: str(path.parent) in _art._CUT, 30)
        if _LEDGER == "stop-first":
            time.sleep(60)
        written = _write(path, text, *args, **kwargs)
        (_MARKS / "writer-returned").touch()
        return written
    return _write(path, text, *args, **kwargs)


_fin._write_text_atomic = _held_record
_once = _fin.Ledger.once


def _once_after_the_writer(self, who):
    if _LEDGER == "writer-first" and who == "cut":
        _until((_MARKS / "writer-returned").exists, 10)
    return _once(self, who)


_fin.Ledger.once = _once_after_the_writer
"""


@pytestmark_posix
@pytest.mark.parametrize("ledger", ["writer-first", "stop-first"])
def test_a_stop_at_once_whose_record_was_given_up_says_so_in_the_ledger(
    tmp_path: Path, ledger: str
) -> None:
    """A stop at once that gave up on its record (past its deadline) left
    the run in the ledger (``run-log.jsonl``) as a run whose folder has its
    record. The ledger's line is appended once, by the stop that gave the
    write up, whether the writer's refused write returns first or never; it
    says the record was not written (``recordWritten``) and how the run is
    resumed, as the line printed says it; a resume built from the ledger's
    line alone gives a whole run's output."""
    source = tmp_path / "chain.py"
    source.write_text(_CUT_FLOW)
    marks = tmp_path / "marks"
    marks.mkdir()
    out = tmp_path / "out"
    env = {**_env(tmp_path), "RUN": "r", "ORDER": "never", "LEDGER": ledger}
    argv = ["run", str(source), "--out-dir", str(out), "--run-id", "r", "--input", "Text=x"]
    boot = _BOOT + _CUT_ORDERS + _RECORD_HELD + "from wfpy.cli import main; main()"
    proc = _Child(tmp_path, [sys.executable, "-c", boot, "wfpy", *argv], env)
    _wait_for(marks / "holding-r", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert (marks / "record-held").exists(), stderr
    assert (marks / "writer-returned").exists() == (ledger == "writer-first"), stderr
    assert not (out / "r" / "run.wf-run.json").exists()
    entry = _ledger_line(out, "r")
    assert entry["recordWritten"] is False, entry
    error = entry["error"]
    # The writer's line, as the record would have said the stop.
    assert [f["instance"] for f in error["firingsLeftRunning"]] == ["b"], error
    assert error["resumeBy"] == "journal", error
    line = _lines(stderr)[-1]
    assert f"--resume-from={entry['outDir']}" in shlex.split(line), line

    (marks / "go-resumed").touch()
    resumed = _wfpy(
        tmp_path, "run", str(source), "--out-dir", str(out), "--run-id", "again",
        "--resume-from", entry["outDir"], env={**_env(tmp_path), "RUN": "resumed"},
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(resumed, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: x?!?", stdout
    assert "recordWritten" not in _ledger_line(out, "again")


#: One file of the run's own thread's writes after a first stop (``HELD``:
#: its trace, its checkpoint or its record) written half, then held: until
#: the stop at once has given up on the run's writes (``until-the-cut``,
#: after which the write ends whole), or until the process ends (``held``).
_RUNS_WRITE_HELD = """
import os, pathlib, threading, time
import wfpy._run_artifacts as _art

_MARKS = pathlib.Path(os.environ["MARKS"])
_HELD = os.environ["HELD"] + ".tmp"
_HOLD = os.environ["HOLD"]
_write_text = pathlib.Path.write_text
_write_parts = _art._write_parts


def _half_written(tmp):
    (_MARKS / "runs-write-held").touch()
    deadline = time.monotonic() + 60
    while str(tmp.parent) not in _art._CUT and time.monotonic() < deadline:
        time.sleep(0.005)
    if _HOLD == "held":
        time.sleep(60)


def _held(self, text, *args, **kwargs):
    if self.name == _HELD and threading.current_thread().name == "wfpy-run":
        _write_text(self, text[: len(text) // 2], *args, **kwargs)
        _half_written(self)
    return _write_text(self, text, *args, **kwargs)


# The trace is written in parts.
def _held_parts(tmp, parts, given_up):
    def half_then_the_rest(parts=list(parts)):
        yield from parts[: len(parts) // 2]
        if tmp.name == _HELD and threading.current_thread().name == "wfpy-run":
            _half_written(tmp)
        yield from parts[len(parts) // 2 :]

    return _write_parts(tmp, half_then_the_rest(), given_up)


pathlib.Path.write_text = _held
_art._write_parts = _held_parts
"""


@pytestmark_posix
@pytest.mark.parametrize("hold", ["until-the-cut", "held"])
@pytest.mark.parametrize(
    ("held", "resume_by"),
    [
        ("run.wf-queues.json", "journal"),
        ("run.wf-checkpoint.json", "journal"),
        ("run.wf-run.json", "checkpoint"),
    ],
    ids=["trace", "checkpoint", "record"],
)
def test_a_stop_at_once_during_the_runs_own_writes_leaves_its_folder_whole(
    tmp_path: Path, held: str, resume_by: str, hold: str
) -> None:
    """A stop at once that came while the run's own thread wrote a first
    stop's files (past RECORD_WAIT_S) left a checkpoint cut in the middle,
    no record, and a record's or trace's ``.tmp``; the ledger had no line
    for the run, or one that said a checkpoint the folder did not hold
    whole. The stop gives up on the run's writes (none lands after, the
    file each was writing is removed, the checkpoint's too: it is written
    beside and renamed, as the record) and writes its own record and
    trace, with the ledger's one line: every file of the folder whole, the
    record's and the line's resume what the folder holds (a checkpoint
    written whole before the record is the resume's), and the printed line
    and the ledger's line each resume the run to a whole run's output."""
    source = tmp_path / "chain.py"
    source.write_text(_CUT_FLOW)
    marks = tmp_path / "marks"
    marks.mkdir()
    out = tmp_path / "out"
    env = {**_env(tmp_path), "RUN": "r", "HELD": held, "HOLD": hold}
    argv = ["run", str(source), "--out-dir", str(out), "--run-id", "r", "--input", "Text=x"]
    boot = _BOOT + _RUNS_WRITE_HELD + "from wfpy.cli import main; main()"
    proc = _Child(tmp_path, [sys.executable, "-c", boot, "wfpy", *argv], env)
    _wait_for(marks / "holding-r", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    (marks / "go-r").touch()
    _wait_for(marks / "runs-write-held", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    run_dir = out / "r"
    files = sorted(p.name for p in run_dir.iterdir())
    assert not [name for name in files if name.endswith(".tmp")], files
    for name in files:
        if name.endswith(".json"):
            json.loads((run_dir / name).read_text())  # whole
    assert ("run.wf-checkpoint.json" in files) == (resume_by == "checkpoint"), files
    error = _record(run_dir)["error"]
    assert error["stoppedAtOnce"] is True, error
    assert error["resumeBy"] == resume_by, error
    entry = _ledger_line(out, "r")  # one line
    assert "recordWritten" not in entry, entry
    assert entry["error"] == error, entry
    line = _lines(stderr)[-1]
    words = shlex.split(line.split(": ", 2)[-1])
    assert f"--resume-from={run_dir.resolve()}" in words, line
    assert not any(word.startswith("--at-step") for word in words), line
    assert ("resumableAtStep" in error) == (resume_by == "journal"), error

    (marks / "go-resumed").touch()
    resumed_env = {**_env(tmp_path), "RUN": "resumed"}
    by_line = _as_printed(tmp_path, line, env=resumed_env)
    code, stdout, stderr, _ = _ended(by_line, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: x?!?", stdout
    by_ledger = _wfpy(
        tmp_path, "run", str(source), "--out-dir", str(out), "--run-id", "again",
        "--resume-from", entry["outDir"], env=resumed_env,
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(by_ledger, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == "Out: x?!?", stdout


#: The checkpoint of a run that did not finish not written (a full disk).
_NO_CHECKPOINT = """
import wfpy._checkpoint_runtime as _checkpoint


def _disk_full(*args, **kwargs):
    raise OSError("no space left on device")


_checkpoint.write_checkpoint = _disk_full
"""


@pytestmark_posix
@pytest.mark.parametrize("checkpoint", ["written", "not-written"])
def test_a_first_stop_says_how_it_is_resumed(tmp_path: Path, checkpoint: str) -> None:
    """The record of a first stop says how the run is resumed
    (``error.resumeBy``), and the line wfpy prints is built from it: from its
    checkpoint, or, where none could be written, from its journal (the line
    named a checkpoint that was not there). Resumed from the record alone,
    and by the line as printed, the run gives a whole run's outputs."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    boot = _BOOT + (_NO_CHECKPOINT if checkpoint == "not-written" else "")
    proc = _Child(
        tmp_path,
        [sys.executable, "-c", boot + "from wfpy.cli import main; main()", "wfpy"]
        + ["run", str(source), "--workflow", "spawned", "-i", "Times=3", "--out-dir", str(out)]
        + ["--run-id", "a"],
        {**_env(tmp_path), "SPAWN_S": "1"},
    )
    _wait_for(tmp_path / "marks" / "child-1", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    error = _record(out / "a")["error"]
    line = _lines(stderr)[-1]
    words = shlex.split(line.split(": ", 2)[-1])
    if checkpoint == "written":
        assert error["resumeBy"] == "checkpoint", error
        assert "resumableAtStep" not in error
        assert line.startswith("wfpy: run a stopped; resume it: wfpy run "), line
        assert f"--resume-from={(out / 'a').resolve()}" in words, line
    else:
        assert not (out / "a" / "run.wf-checkpoint.json").exists()
        assert error["resumeBy"] == "journal", error
        assert line.startswith(
            "wfpy: run a stopped, without a checkpoint a resume takes; resume it from its "
            "journal, every firing that ended kept: wfpy run "
        ), line
        assert f"--resume-from={(out / 'a').resolve()}" in words, line
        assert not any(word.startswith("--at-step") for word in words), line
    by_record = _wfpy(
        tmp_path, *_resume_by_the_record(tmp_path, source, out / "a", "b"),
        env={**_env(tmp_path), "SPAWN_S": "0.1"},
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(by_record, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout
    by_line = _as_printed(tmp_path, line, env={**_env(tmp_path), "SPAWN_S": "0.1"})
    code, stdout, stderr, _ = _ended(by_line, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout


@pytestmark_posix
def test_a_resumed_run_stopped_at_once_prints_a_line_that_resumes_it(tmp_path: Path) -> None:
    """A run resumed from a checkpoint cannot be resumed at a step (its
    journal has no inputs to start again from): stopped at once, the line it
    prints continues it from its journal, the checkpoint it started from
    restored first, and runs as printed."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    proc = _wfpy(
        tmp_path, "run", str(source), "--workflow", "spawned", "-i", "Times=3",
        "--out-dir", str(out), "--run-id", "r", env={**_env(tmp_path), "SPAWN_S": "1"},
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "child-1", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT, stderr
    first = _lines(stderr)[-1]
    assert "--at-step" not in first, first

    resumed = _as_printed(tmp_path, first)
    _wait_for(tmp_path / "marks" / "child-2", resumed)
    _interrupt(resumed, "pid")
    _until(lambda: "Ctrl-C again" in resumed.stderr(), resumed, "the line of the first stop", 30)
    _interrupt(resumed, "pid")
    code, _, stderr, _ = _ended(resumed, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    line = _lines(stderr)[-1]
    words = shlex.split(line.split(": ", 2)[-1])
    assert not any(w.startswith("--at-step") for w in words), line
    # Its own folder: its journal names the checkpoint it was resumed from.
    (resumed_dir,) = [p for p in out.iterdir() if p.is_dir() and p.name != "r"]
    assert f"--resume-from={resumed_dir.resolve()}" in words, line

    again = _as_printed(tmp_path, line, env={**_env(tmp_path), "SPAWN_S": "0.1"})
    code, stdout, stderr, _ = _ended(again, 60)
    assert code == 0, stderr
    assert _outputs(stdout) != ""


def _stop_at_once(child: _Child, mark: Path) -> tuple[str, list[str]]:
    """Two Ctrl-C's once *mark* exists: the child's stderr and the line it
    ended with, after it ended by SIGINT with no traceback."""
    _wait_for(mark, child)
    _interrupt(child, "pid")
    _until(lambda: "Ctrl-C again" in child.stderr(), child, "the line of the first stop", 30)
    _interrupt(child, "pid")
    code, _, stderr, _ = _ended(child, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    return stderr, _lines(stderr)


def _only_run(out: Path, but: set[str]) -> Path:
    """The one run folder of *out* not named in *but*."""
    (run_dir,) = [p for p in out.iterdir() if p.is_dir() and p.name not in but]
    return run_dir


def _resume_by_the_record(
    tmp_path: Path, source: Path, run_dir: Path, run_id: str, cwd: Path | None = None
) -> list[str]:
    """The arguments of a resume of *run_dir*'s run built from its record
    alone (what a reader of its files has: no line read), and checked
    against what the record says of its resume."""
    record = _record(run_dir)
    error = record["error"]
    resume_by = error["resumeBy"]
    args = ["run", str(source), "--workflow", "spawned", "--out-dir", str(run_dir.parent)]
    args += ["--run-id", run_id]
    if resume_by == "checkpoint":
        args += ["--resume-from", str(run_dir)]
    elif resume_by == "resumedFromCheckpoint":
        args += ["--resume-from", record["resumedFromCheckpoint"]]
    elif resume_by == "journal":
        args += ["--resume-from", str(run_dir)]
    else:
        raise AssertionError(f"no resume: {record}")
    return args


#: The outputs of a whole run of `spawned` with ``Times=3``.
_SPAWNED_WHOLE = "Out: ['1 waited', '2 waited', '3 waited']"


def _first_stopped(tmp_path: Path, source: Path, out: Path) -> tuple[Path, str]:
    """Run ``a`` of `spawned`, stopped by one Ctrl-C at its first child:
    its folder, holding its checkpoint, and the line it ended with."""
    first = _wfpy(
        tmp_path, "run", str(source), "--workflow", "spawned", "-i", "Times=3",
        "--out-dir", str(out), "--run-id", "a", env={**_env(tmp_path), "SPAWN_S": "1"},
    )  # fmt: skip
    _wait_for(tmp_path / "marks" / "child-1", first)
    _interrupt(first, "pid")
    code, _, stderr, _ = _ended(first, 30)
    assert code == -signal.SIGINT, stderr
    assert (out / "a" / "run.wf-checkpoint.json").is_file()
    return out / "a", _lines(stderr)[-1]


@pytestmark_posix
@pytest.mark.parametrize("when", ["before-its-first-step", "after-a-step"])
@pytest.mark.parametrize("given", ["folder", "file", "relative", "symlink", "outside"])
def test_a_resumed_run_stopped_at_once_says_its_resume_in_its_record(
    tmp_path: Path, when: str, given: str
) -> None:
    """A run resumed from a checkpoint and stopped at once says in its record
    the checkpoint it was resumed from (resolved: ``resumedFromCheckpoint``)
    and how it is resumed (``resumeBy``: from its journal, that checkpoint
    restored first): its line is built from the same facts and says the
    same; a resume built from the record alone, from another working
    folder, gives a whole run's outputs. The checkpoint is
    given as the run's folder, the file, a relative path, a path through a
    symlink (gone before the resume), or a file outside the output folder."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    a, _ = _first_stopped(tmp_path, source, out)
    checkpoint = a / "run.wf-checkpoint.json"
    cwd = tmp_path / "here"
    cwd.mkdir()
    if given == "folder":
        resume_from = str(a)
    elif given == "file":
        resume_from = str(checkpoint)
    elif given == "relative":
        resume_from = os.path.relpath(checkpoint, cwd)
    elif given == "symlink":
        (tmp_path / "link").symlink_to(a, target_is_directory=True)
        resume_from = str(tmp_path / "link")
    else:
        elsewhere = tmp_path / "kept"
        elsewhere.mkdir()
        shutil.copy(checkpoint, elsewhere / "saved.json")
        shutil.copy(a / "run.wf-run.json", elsewhere / "run.wf-run.json")
        checkpoint = elsewhere / "saved.json"
        resume_from = str(checkpoint)
    expected = str(checkpoint.resolve())

    b = _wfpy(
        tmp_path, "run", str(source), "--workflow", "spawned", "--out-dir", str(out),
        "--run-id", "b", "--resume-from", resume_from,
        env={**_env(tmp_path), "SPAWN_S": "1"}, cwd=cwd,
    )  # fmt: skip
    mark = "child-2" if when == "before-its-first-step" else "child-3"
    _, said = _stop_at_once(b, tmp_path / "marks" / mark)
    record = _record(out / "b")
    assert record["resumedFrom"] == "a"
    assert record["resumedFromCheckpoint"] == expected
    assert "resumedFromRunFolder" not in record
    header = json.loads((out / "b" / "run.wf-journal.jsonl").read_text().splitlines()[0])
    assert header["header"]["resumedFromCheckpoint"] == expected
    error = record["error"]
    assert error["stoppedAtOnce"] is True
    assert error["resumeBy"] == "journal"
    # No step to run it again at is said: it has no inputs to start from.
    assert "resumableAtStep" not in error, error
    # Its spawning firings (`Repeat` may emit its last number in it, on a
    # slow machine): none ended, or one.
    _, entries = journal_runtime.load_journal(out / "b")
    spawned = [e for e in entries if e["actor"] == "p"]
    if when == "before-its-first-step":
        assert spawned == [], entries
    else:
        assert len(spawned) >= 1, entries
    words = shlex.split(said[-1].split(": ", 2)[-1])
    assert f"--resume-from={(out / 'b').resolve()}" in words, said[-1]
    assert not any(w.startswith("--at-step") for w in words), said[-1]

    if given == "symlink":
        (tmp_path / "link").unlink()
    elsewhere_cwd = tmp_path / "elsewhere"
    elsewhere_cwd.mkdir()
    again = _wfpy(
        tmp_path, *_resume_by_the_record(tmp_path, source, out / "b", "c"),
        env={**_env(tmp_path), "SPAWN_S": "0.1"}, cwd=elsewhere_cwd,
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(again, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout


@pytestmark_posix
def test_a_resumed_run_of_a_resumed_run_stopped_at_once_resumes_from_the_first(
    tmp_path: Path,
) -> None:
    """B, resumed from A's checkpoint and stopped at once, prints a line that
    continues it from its journal, A's checkpoint restored first; C, run
    from that line and stopped at once again, says the same checkpoint in
    its record and continues from its own journal, and a resume built from
    C's record gives a whole run's outputs. A stop at once of a run resumed
    at a step (E) says its run's folder, and is continued from its journal,
    which holds the inputs."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    a, first_line = _first_stopped(tmp_path, source, out)
    expected = str((a / "run.wf-checkpoint.json").resolve())
    b = _as_printed(tmp_path, first_line, env={**_env(tmp_path), "SPAWN_S": "1"})
    _, said = _stop_at_once(b, tmp_path / "marks" / "child-2")
    b_dir = _only_run(out, {"a"})
    assert _record(b_dir)["resumedFromCheckpoint"] == expected

    (tmp_path / "marks" / "child-2").unlink()
    c = _as_printed(tmp_path, said[-1], env={**_env(tmp_path), "SPAWN_S": "1"})
    _, said = _stop_at_once(c, tmp_path / "marks" / "child-2")
    c_dir = _only_run(out, {"a", b_dir.name})
    record = _record(c_dir)
    assert record["resumedFrom"] == b_dir.name
    assert record["resumedFromCheckpoint"] == expected
    assert record["resumedFromJournal"] == str(b_dir.resolve() / "run.wf-journal.jsonl")
    assert record["error"]["resumeBy"] == "journal"
    words = shlex.split(said[-1].split(": ", 2)[-1])
    assert f"--resume-from={c_dir.resolve()}" in words, said[-1]

    d = _wfpy(
        tmp_path, *_resume_by_the_record(tmp_path, source, c_dir, "d"),
        env={**_env(tmp_path), "SPAWN_S": "0.1"},
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(d, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout

    # A run resumed at a step of a run of its own inputs: its record names
    # that run's folder, and its stop at once resumes at its own step.
    whole = _wfpy(
        tmp_path, "run", str(source), "--workflow", "spawned", "-i", "Times=3",
        "--out-dir", str(out), "--run-id", "w", env={**_env(tmp_path), "SPAWN_S": "0.1"},
    )  # fmt: skip
    assert _ended(whole, 60)[0] == 0
    for name in ("child-2", "child-3"):
        (tmp_path / "marks" / name).unlink(missing_ok=True)
    e = _wfpy(
        tmp_path, "run", str(source), "--workflow", "spawned", "--out-dir", str(out),
        "--run-id", "e", "--resume-from", str(out / "w"), "--at-step", "2",
        env={**_env(tmp_path), "SPAWN_S": "1"},
    )  # fmt: skip
    _, said = _stop_at_once(e, tmp_path / "marks" / "child-3")
    record = _record(out / "e")
    assert record["resumedFromRunFolder"] == str((out / "w").resolve())
    assert "resumedFromCheckpoint" not in record
    assert record["error"]["resumeBy"] == "journal", record["error"]
    assert "resumableAtStep" in record["error"], record["error"]
    assert "--at-step" not in said[-1], said[-1]
    f = _wfpy(
        tmp_path, *_resume_by_the_record(tmp_path, source, out / "e", "f"),
        env={**_env(tmp_path), "SPAWN_S": "0.1"},
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(f, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout


@pytestmark_posix
def test_a_first_stop_of_a_resumed_run_without_its_checkpoint_resumes_from_the_first(
    tmp_path: Path,
) -> None:
    """A run resumed from a checkpoint and stopped by one Ctrl-C, whose own
    checkpoint could not be written, has no step to be run again at (its
    journal holds no inputs): its record says ``resumedFromCheckpoint`` and
    is continued from its journal, that checkpoint restored first. Resumed
    from the record alone, and by the line as printed, it gives a whole
    run's outputs."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    a, _ = _first_stopped(tmp_path, source, out)
    expected = str((a / "run.wf-checkpoint.json").resolve())
    b = _Child(
        tmp_path,
        [sys.executable, "-c", _BOOT + _NO_CHECKPOINT + "from wfpy.cli import main; main()"]
        + ["wfpy", "run", str(source), "--workflow", "spawned", "--out-dir", str(out)]
        + ["--run-id", "b", "--resume-from", str(a)],
        {**_env(tmp_path), "SPAWN_S": "1"},
    )
    _wait_for(tmp_path / "marks" / "child-2", b)
    _interrupt(b, "pid")
    code, _, stderr, _ = _ended(b, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    assert not (out / "b" / "run.wf-checkpoint.json").exists()
    record = _record(out / "b")
    assert record["resumedFromCheckpoint"] == expected, record
    assert record["error"]["resumeBy"] == "journal", record["error"]
    assert "resumableAtStep" not in record["error"]
    line = _lines(stderr)[-1]
    assert line.startswith(
        "wfpy: run b stopped, without a checkpoint a resume takes; resume it from its "
        "journal, every firing that ended kept: "
    ), line
    words = shlex.split(line.split(": ", 2)[-1])
    assert f"--resume-from={(out / 'b').resolve()}" in words, line

    by_record = _wfpy(
        tmp_path, *_resume_by_the_record(tmp_path, source, out / "b", "c"),
        env={**_env(tmp_path), "SPAWN_S": "0.1"},
    )  # fmt: skip
    code, stdout, stderr, _ = _ended(by_record, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout
    by_line = _as_printed(tmp_path, line, env={**_env(tmp_path), "SPAWN_S": "0.1"})
    code, stdout, stderr, _ = _ended(by_line, 60)
    assert code == 0, stderr
    assert _outputs(stdout) == _SPAWNED_WHOLE, stdout


_ASKS = """
import os
from pathlib import Path

import wfpy.runner as _runner
from wfpy import Port, agent, connect, workflow
from wfpy._agent_tools_runtime import AgentToolCall
from wfpy._invoke_runtime import _run_ask_user_tool

MARKS = Path(os.environ["MARKS"])
MARKS.mkdir(parents=True, exist_ok=True)


def _stand_in(spec, payload, verbose, **kwargs):
    # An agent whose model calls ask_user at once: the tool call goes where
    # a real agent's goes (`_invoke_runtime._run_ask_user_tool`), and what it
    # raises ends the firing as the agent's tool loop ends it.
    (MARKS / "asking").touch()
    try:
        call = AgentToolCall(id="c1", name="ask_user", arguments={"question": "Which colour?"})
        result = _run_ask_user_tool(call, kwargs.get("plan_options") or {})
    except Exception as exc:
        return "", [], exc, {}
    return f"the answer: {result.stdout}", [], None, {}


_runner._invoke_agent = _stand_in


@agent(prompt="ask", transport="mock", ask_user=True)
class Asks:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def asks():
    a = Asks()
    connect("In", a.In)
    connect(a.Out, "Out")
"""


#: `_ASKS`, and beside the question a task that fails once let go.
_ASKS_AND_FAILS = (
    _ASKS.split("@workflow")[0]
    + """
import time
from wfpy import action, guard, task


@task
class Fails:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        (MARKS / "fails.began").touch()
        deadline = time.monotonic() + 60
        while not (MARKS / "fails.go").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        raise RuntimeError("the failing firing")


@workflow(inputs={"In": str}, outputs={"Out": str, "F": int}, max_workers=2)
def asks():
    a = Asks()
    f = Fails()
    connect("In", a.In)
    connect(a.Out, "Out")
    connect(f.Out, "F")
"""
)


@pytestmark_posix
def test_the_cause_of_a_stop_is_a_firing_that_failed_not_one_it_stopped(
    tmp_path: Path,
) -> None:
    """The first Ctrl-C cancels the question at once, and its firing, which
    ends first, is the exception the scheduler raises the stop from; the
    task beside it fails while the stop waits. The record's cause was the
    cancelled question, a firing it says `stopped`; it is the task that
    failed, its node the error's."""
    source = tmp_path / "asks.py"
    source.write_text(_ASKS_AND_FAILS)
    argv = ["run", str(source), "-i", "In=x", "--out-dir", str(tmp_path / "out")]
    proc = _wfpy(tmp_path, *argv, "--run-id", "r", "--interactive", stdin=subprocess.PIPE)
    marks = tmp_path / "marks"
    try:
        _wait_for(marks / "asking", proc)
        _wait_for(marks / "fails.began", proc)
        _until(lambda: "your answer" in proc.stderr(), proc, "the prompt", 30)
        _interrupt(proc, "pid")
        _until(lambda: "a stopped on fire #0" in proc.stdout(), proc, "the question's end", 30)
        (marks / "fails.go").touch()
        code, stdout, stderr, _ = _ended(proc, 30)
    finally:
        (marks / "fails.go").touch()
        if proc.proc.stdin is not None:
            proc.proc.stdin.close()
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    error = _record(tmp_path / "out" / "r")["error"]
    assert error["cause"] == {
        "type": "RuntimeError",
        "message": "the failing firing",
        "entityInstancePath": ["f"],
    }, error
    assert error["entityInstancePath"] == ["f"]
    outcomes = sorted((f["instance"], f["outcome"]) for f in error["firingsFailedOrStopped"])
    assert outcomes == [("a", "stopped"), ("f", "failed")]


class _Silent:
    """A listener on the elicit socket that takes the question and never
    answers it."""

    def __init__(self, path: Path) -> None:
        import socket

        self.server = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.server.bind(str(path))
        self.server.listen(1)
        self.taken: list[Any] = []
        threading.Thread(target=self._take, daemon=True).start()

    def _take(self) -> None:
        try:
            conn, _ = self.server.accept()
        except OSError:
            return
        self.taken.append(conn)

    def close(self) -> None:
        for conn in self.taken:
            conn.close()
        self.server.close()


@pytestmark_posix
@pytest.mark.parametrize("where", ["console", "socket"])
def test_a_first_ctrl_c_ends_an_agents_question_at_once(tmp_path: Path, where: str) -> None:
    """A question an agent put to the person (``ask_user``) waits up to
    ``--elicit-timeout-ms`` for the answer: the first Ctrl-C ends that wait
    at once, the firing is stopped as the run's stop (not failed), and the
    run stops with its checkpoint, the question asked again on its resume."""
    source = tmp_path / "asks.py"
    source.write_text(_ASKS)
    argv = ["run", str(source), "-i", "In=x", "--out-dir", str(tmp_path / "out"), "--run-id", "r"]
    silent = None
    if where == "console":
        argv += ["--interactive"]
    else:
        sock = tmp_path / "e.sock"
        silent = _Silent(sock)
        argv += ["--elicit-socket", str(sock)]
    proc = _wfpy(tmp_path, *argv, stdin=subprocess.PIPE)
    try:
        _wait_for(tmp_path / "marks" / "asking", proc)
        if where == "console":
            _until(lambda: "your answer" in proc.stderr(), proc, "the prompt", 30)
        else:
            _until(lambda: bool(silent and silent.taken), proc, "the question", 30)
            time.sleep(0.2)  # the question is written, and its reply awaited
        _interrupt(proc, "pid")
        code, stdout, stderr, took = _ended(proc, 30)
    finally:
        if proc.proc.stdin is not None:
            proc.proc.stdin.close()
        if silent is not None:
            silent.close()
    assert code == -signal.SIGINT, stderr
    assert took < 10, (took, stderr)
    assert "Traceback" not in stderr, stderr
    assert "a stopped on fire #0 by the run's stop (Ctrl-C)" in stdout, stdout
    assert "FAILED" not in stdout, stdout
    assert (tmp_path / "out" / "r" / "run.wf-checkpoint.json").is_file()
    if where == "console":
        # The prompt's line is ended, and says the question went unanswered,
        # before the stop's own line.
        said = stderr.split("└─ your answer (empty to decline): ", 1)[1].splitlines()
        assert said[:3] == [
            "",
            "│ not answered: the run is stopping (Ctrl-C)",
            "wfpy: stopping: waiting for a (an agent on mock) to end; press Ctrl-C again to "
            "stop at once",
        ], stderr
    line = _lines(stderr)[-1]
    assert line.startswith("wfpy: run r stopped; resume it: "), stderr
    if where == "console":
        # Resumed as printed, the question is asked again, and answered.
        words = shlex.split(line.split(": ", 2)[-1])
        resumed = _wfpy(tmp_path, *words[1:], stdin=subprocess.PIPE)
        assert resumed.proc.stdin is not None
        _until(lambda: "your answer" in resumed.stderr(), resumed, "the prompt again", 30)
        resumed.proc.stdin.write(b"blue\n")
        resumed.proc.stdin.close()
        code, stdout, stderr, _ = _ended(resumed, 30)
        assert code == 0, stderr
        assert "the answer: blue" in stdout, stdout


@pytestmark_posix
@pytest.mark.parametrize("verbose", [False, True])
def test_a_ctrl_c_during_the_import_is_one_line(tmp_path: Path, verbose: bool) -> None:
    source = _project(tmp_path)
    env = {**_env(tmp_path), "IMPORT_SLEEP": "1"}
    proc = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--out-dir",
        str(tmp_path / "out"),
        *(["--verbose"] if verbose else []),
        env=env,
    )
    _wait_for(tmp_path / "marks" / "importing", proc)
    _interrupt(proc, "pid")
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT
    assert _lines(stderr)[-1] == f"wfpy: interrupted while importing {source}; nothing ran"
    assert ("Traceback" in stderr) is verbose, stderr
    if not verbose:
        assert stderr.strip().splitlines() == _lines(stderr), stderr


_LIBRARY = """
import json, sys, threading, time, os, signal
from pathlib import Path
import runpy
flow = runpy.run_path(sys.argv[1])
from wfpy import run
from wfpy import RunStopped

marks = Path(os.environ["MARKS"])
times = int(sys.argv[3])

def interrupt():
    while not (marks / "slow-1").exists():
        time.sleep(0.01)
    for _ in range(times):
        os.kill(os.getpid(), signal.SIGINT)
        time.sleep(0.3)

threading.Thread(target=interrupt, daemon=True).start()
result = {}
began = time.monotonic()
try:
    run(flow["worker"], out_dir=sys.argv[2], run_id="r")
except RunStopped as exc:
    result.update(raised="RunStopped", at_once=exc.at_once, run_dir=str(exc.run_dir),
                  cause=type(exc.__cause__).__name__, left=exc.left_running,
                  slow_ended=(marks / "slow-1-ended").exists())
except BaseException as exc:
    result.update(raised=repr(exc))
result["handler"] = signal.getsignal(signal.SIGINT) is signal.default_int_handler
result["threads"] = sorted(t.name for t in threading.enumerate() if t.name.startswith("wfpy-"))
os.environ["SLOW_S"] = "0.05"
for p in marks.glob("slow-*"):
    p.unlink()
result["again"] = run(flow["worker"], out_dir=sys.argv[2], run_id="again")
print(json.dumps(result))
"""


@pytestmark_posix
@pytest.mark.parametrize("times", [1, 2])
def test_run_as_a_library_raises_run_stopped(tmp_path: Path, times: int) -> None:
    """Once: ``RunStopped`` once the firing in flight ended, chained to the
    run's interrupt, the handler put back, and the next ``run()`` in the
    process as ever. Twice: ``RunStopped`` at once, the firing left to its
    thread, which ends on its own."""
    source = _project(tmp_path)
    script = tmp_path / "lib.py"
    script.write_text(_LIBRARY)
    proc = _python(tmp_path, script, str(source), str(tmp_path / "out"), str(times))
    code, stdout, stderr, _ = _ended(proc, 60)
    assert code == 0, stderr
    result = json.loads(next(line for line in stdout.splitlines() if line.startswith("{")))
    assert result["raised"] == "RunStopped" and result["handler"], result
    assert result["again"] == {"Out": ["1 slept", "2 slept"]}, result
    if times == 1:
        assert not result["at_once"] and result["cause"] == "KeyboardInterrupt", result
        assert result["threads"] == [], result
        assert (tmp_path / "out" / "r" / "run.wf-checkpoint.json").is_file()
    else:
        # At once: before the firing in flight ended, which it names.
        assert result["at_once"] and not result["slow_ended"], result
        assert result["left"] == ["w (an action)"], result


_OTHERS = """
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path
import runpy
flow = runpy.run_path(sys.argv[1])
from wfpy import RunStopped, run
from wfpy import _model_host_client as hosts

marks = Path(os.environ["MARKS"])
out = sys.argv[2]
mine = subprocess.Popen(["sleep", "60"])
results = {}

def other(name, wf):
    try:
        results[name] = ["ok", run(flow[wf], out_dir=out, run_id=name)]
    except BaseException as exc:
        results[name] = ["raised", f"{type(exc).__name__}: {exc}"]

def until(ready, what):
    deadline = time.monotonic() + 60
    while not ready():
        assert time.monotonic() < deadline, what
        time.sleep(0.01)

draw = threading.Thread(target=other, args=("other-draw", "brief"))
draw.start()
until(lambda: (marks / "generate.reached").exists(), "the other run's generation")
spawn = threading.Thread(target=other, args=("other-spawn", "spawn"))
spawn.start()
until(lambda: (marks / "child-1").exists(), "the other run's child")
child = int((marks / "child-1").read_text())

def interrupt():
    until(lambda: (marks / "slow-1").exists(), "the main run's firing")
    os.kill(os.getpid(), signal.SIGINT)
    until(lambda: (marks / "stopping").exists(), "the first stop")
    os.kill(os.getpid(), signal.SIGINT)

threading.Thread(target=interrupt, daemon=True).start()
said = {}
try:
    run(flow["worker"], out_dir=out, run_id="main")
except RunStopped as exc:
    said.update(at_once=exc.at_once, left=exc.left_running)

def alive(pid):
    # Living and not a zombie: /proc where there is one, ps elsewhere (macOS).
    if Path("/proc/self/stat").exists():
        try:
            state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        except OSError:
            return False
    else:
        listed = subprocess.run(
            ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
        ).stdout.strip()
        if not listed:
            return False
        state = listed[0]
    return state != "Z"

said["mine"] = mine.poll() is None
said["their_child"] = alive(child)
said["hosts"] = len(hosts.REGISTRY.hosts())
# Seen: what was held, the generation, the child and the main run's firing,
# ends now.
(marks / "generate.open").touch()
Path(os.environ["HOLD_UNTIL"]).touch()
draw.join(60)
spawn.join(60)
said["others"] = results
mine.kill()
mine.wait()
print(json.dumps(said))
"""


@pytestmark_posix
def test_a_stop_at_once_in_a_library_signals_no_process_of_the_program(tmp_path: Path) -> None:
    """``run()`` as a library, in a program with a child of its own and two
    other runs on threads (one with a tool's child, one with a generation
    on a model host): two Ctrl-C's stop the run on the main thread at once,
    and nothing else. The program's child lives, the other run's child and
    the host live, and both other runs end as they would have. Each of the
    three runs is held in its firing until the program has looked: none ends
    by itself before, on a machine however slow."""
    source = _project(tmp_path)
    config = source.parent / ".wfpy" / "connectors.toml"
    brief = '[models.brief]\nengine = "fake"\n'
    held = f"gate = {json.dumps(str(tmp_path / 'marks'))}\ngated = \"generate\"\n"
    text = config.read_text()
    assert brief in text
    config.write_text(text.replace(brief, brief + held))
    script = tmp_path / "others.py"
    script.write_text(_OTHERS)
    env = {**_env(tmp_path), "HOLD_UNTIL": str(tmp_path / "marks" / "seen")}
    proc = _Child(
        tmp_path,
        [
            sys.executable,
            "-c",
            _BOOT + "import runpy; runpy.run_path(sys.argv[0], run_name='__main__')",
            str(script),
            str(source),
            str(tmp_path / "out"),
        ],
        env,
    )
    # The first stop's line is the sign the second Ctrl-C may come.
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the first stop", 60)
    (tmp_path / "marks" / "stopping").touch()
    code, stdout, stderr, _ = _ended(proc, 90)
    assert code == 0, stderr
    said = _last_json(stdout)
    assert said["at_once"] and said["left"] == ["w (an action)"], said
    assert said["mine"] and said["their_child"] and said["hosts"] == 1, said
    assert said["others"]["other-spawn"] == ["ok", {"Out": ["1 waited", "2 waited"]}], said
    status, outputs = said["others"]["other-draw"]
    assert status == "ok" and len(outputs["Out"]) == 2, said


@pytestmark_posix
def test_a_local_generation_is_cancelled_by_the_first_ctrl_c(tmp_path: Path) -> None:
    """On the fake engine, 100,000 steps of 100 ms: the first Ctrl-C cancels
    it at its step's end; the run stops with its checkpoint and resumes."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    proc = _wfpy(
        tmp_path, "run", str(source), "--workflow", "draw", "--out-dir", str(out), "--run-id", "r"
    )
    # The model loaded: its generation is sent, and runs.
    _until(lambda: "loaded slow" in proc.stdout() + proc.stderr(), proc, "the model loaded")
    _interrupt(proc, "pid")
    # Uncancelled, the firing would take hours: the bound of the wait is the check.
    code, stdout, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    said = _lines(stderr)
    assert "(a generation, cancelled)" in said[0] and "stopped; resume it" in said[1], said
    # The firing the stop cancelled is said stopped, as asked; it did not fail.
    firing = [line for line in stdout.splitlines() if " on fire #0" in line]
    assert len(firing) == 1 and "FAILED" not in firing[0] and "request" not in firing[0], firing
    assert firing[0].startswith("[wfpy][agent] d stopped on fire #0 by the run's stop (Ctrl-C): ")
    assert (out / "r" / "run.wf-checkpoint.json").is_file()
    assert not list((out / "r").rglob("*.png"))


def _hosts_of(pid: int) -> list[int]:
    """The model hosts wfpy ``pid`` has running: its children whose command
    line names ``_model_host.py``."""
    try:
        listing = subprocess.run(
            # `-ww`: the command line whole, whatever COLUMNS says (pytest
            # may set it, and `ps` cuts the last column to it).
            ["ps", "-ww", "-A", "-o", "pid=", "-o", "ppid=", "-o", "args="],
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return []
    found = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == str(pid) and "_model_host.py" in parts[2]:
            found.append(int(parts[0]))
    return found


def _model_processes_of(host: int) -> list[int]:
    """The model processes of host ``host``: its children whose command line
    names ``_model_host.py --worker``."""
    listing = subprocess.run(
        ["ps", "-ww", "-A", "-o", "pid=", "-o", "ppid=", "-o", "args="],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    return [
        int(parts[0])
        for parts in (line.split(None, 2) for line in listing.splitlines())
        if len(parts) == 3
        and parts[1] == str(host)
        and "_model_host.py" in parts[2]
        and "--worker" in parts[2].split()
    ]


class _HeldImages(http.server.BaseHTTPRequestHandler):
    """An images endpoint that answers nothing until the client goes."""

    protocol_version = "HTTP/1.1"
    seen: list[str] = []

    def log_message(self, *args: Any) -> None:
        pass

    def do_POST(self) -> None:  # noqa: N802
        self.rfile.read(int(self.headers.get("Content-Length") or 0))
        _HeldImages.seen.append("request")
        self.connection.settimeout(0.05)
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            try:
                if self.connection.recv(1) == b"":
                    _HeldImages.seen.append("client gone")
                    return
            except TimeoutError:
                continue
            except OSError:
                _HeldImages.seen.append("client gone")
                return


@pytestmark_posix
def test_an_http_media_request_is_cancelled_by_the_first_ctrl_c(tmp_path: Path) -> None:
    pytest.importorskip("httpx", reason="http-media needs httpx, from the agent extra")
    _HeldImages.seen = []
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HeldImages)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        source = _project(tmp_path, f"http://127.0.0.1:{server.server_address[1]}/v1")
        out = tmp_path / "out"
        proc = _wfpy(
            tmp_path,
            "run",
            str(source),
            "--workflow",
            "media",
            "--out-dir",
            str(out),
            "--run-id",
            "r",
        )
        _until(lambda: bool(_HeldImages.seen), proc, "the request")
        _interrupt(proc, "pid")
        # Uncancelled, the request would be held for a minute.
        code, stdout, stderr, _ = _ended(proc, 30)
        assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
        assert "(a generation, cancelled)" in _lines(stderr)[0], stderr
        firing = [line for line in stdout.splitlines() if " on fire #0" in line]
        assert len(firing) == 1 and "FAILED" not in firing[0], firing
        assert firing[0].startswith(
            "[wfpy][agent] m stopped on fire #0 by the run's stop (Ctrl-C): "
        )
        assert "the request was cancelled (a server may still finish, and bill, it)" in firing[0]
        assert (out / "r" / "run.wf-checkpoint.json").is_file()
        # The firing the stop cancelled is no cause of the stop: it did not fail.
        error = _record(out / "r")["error"]
        assert "cause" not in error, error
        assert [(f["instance"], f["outcome"]) for f in error["firingsFailedOrStopped"]] == [
            ("m", "stopped")
        ]
        deadline = time.monotonic() + 5
        while "client gone" not in _HeldImages.seen and time.monotonic() < deadline:
            time.sleep(0.02)
        assert _HeldImages.seen == ["request", "client gone"], _HeldImages.seen
    finally:
        server.shutdown()
        server.server_close()


@pytestmark_posix
def test_end_descendants_ends_only_this_processs_descendants(tmp_path: Path) -> None:
    """A child, its own child, and a process that is not a descendant: the
    two first end (one that ignores SIGTERM by the SIGKILL), the third
    lives. Run in a process of its own: in pytest's it would end every
    child the suite has."""
    script = tmp_path / "ender.py"
    script.write_text(
        "import json, signal, subprocess, sys, time\n"
        "import wfpy._stop_runtime as stop_runtime\n"
        "stubborn = subprocess.Popen([sys.executable, '-c', "
        "'import signal, subprocess, sys, time; "
        "signal.signal(signal.SIGTERM, signal.SIG_IGN); "
        'c = subprocess.Popen(["sleep", "60"]); print(c.pid, flush=True); time.sleep(60)\'], '
        "stdout=subprocess.PIPE, text=True)\n"
        "grandchild = int(stubborn.stdout.readline())\n"
        "signalled = stop_runtime.end_descendants(term_wait_s=0.3)\n"
        "print(json.dumps({'stubborn': stubborn.pid, 'code': stubborn.wait(5), "
        "'grandchild': grandchild, 'signalled': signalled}), flush=True)\n"
    )
    # Not a descendant of the ender: started by the test, before it.
    outsider = subprocess.Popen(["sleep", "60"])
    try:
        child = _python(tmp_path, script)
        code, stdout, stderr, _ = _ended(child, 30)
        assert code == 0, stderr
        seen = _last_json(stdout)
        assert seen["code"] == -signal.SIGKILL
        deadline = time.monotonic() + 2
        while _alive(seen["grandchild"]) and time.monotonic() < deadline:
            time.sleep(0.02)
        assert not _alive(seen["grandchild"])
        assert outsider.poll() is None and outsider.pid not in seen["signalled"]
        assert {seen["stubborn"], seen["grandchild"]} <= set(seen["signalled"])
    finally:
        outsider.kill()
        outsider.wait()


# ── How `wfpy run` ends, and a shell around it ──────────────────────────

_PTY_DRIVER = """
import json, os, pty, select, sys, time
marks, command = sys.argv[1], sys.argv[2]
pid, fd = pty.fork()
if pid == 0:
    # A terminal's shell: SIGINT's default action, whatever this driver was
    # started with (a background job's ignores it, and so would bash).
    import signal
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.execvp("bash", ["bash", "-c", command])
seen = b""

def pump(seconds):
    global seen
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if ready:
            try:
                data = os.read(fd, 65536)
            except OSError:
                return False
            if not data:
                return False
            seen += data
    return True

deadline = time.monotonic() + 60
while not os.path.exists(os.path.join(marks, "slow-1")):
    if time.monotonic() > deadline:
        break
    pump(0.05)
os.write(fd, b"\\x03")  # the terminal's interrupt character: SIGINT to the foreground group
status = None
deadline = time.monotonic() + 60
while status is None and time.monotonic() < deadline:
    pump(0.1)
    done, code = os.waitpid(pid, os.WNOHANG)
    if done:
        status = code
if status is None:
    os.kill(pid, 9)
    os.waitpid(pid, 0)
pump(0.2)
text = seen.decode(errors="replace").replace("\\r", "")
print(json.dumps({
    "signalled": status is not None and os.WIFSIGNALED(status),
    "signal": os.WTERMSIG(status) if status is not None and os.WIFSIGNALED(status) else None,
    "lines": [
        line for line in text.splitlines() if line.startswith(("start ", "after ", "loop-done"))
    ],
}))
"""


@pytestmark_posix
@pytest.mark.skipif(shutil.which("bash") is None, reason="a bash loop")
def test_a_ctrl_c_stops_a_bash_loop_of_wfpy_runs(tmp_path: Path) -> None:
    """``for f in a b c; do wfpy run ...; done`` on a terminal: the Ctrl-C
    stops the run, and the loop with it. bash goes on after a child that
    exits by itself (130 or not) and stops after one killed by SIGINT: wfpy
    ends by SIGINT once its lines are printed and its files written."""
    source = _project(tmp_path)
    env = _env(tmp_path)
    wrapper = tmp_path / "wf.sh"
    boot = _BOOT + "from wfpy.cli import main; main()"
    wrapper.write_text(
        "#!/bin/sh\n"
        f"exec {shlex.quote(sys.executable)} -c {shlex.quote(boot)} wfpy run "
        f"{shlex.quote(str(source))} --workflow worker "
        f'--out-dir {shlex.quote(str(tmp_path / "out"))} --run-id "$1" >/dev/null 2>&1\n'
    )
    wrapper.chmod(0o755)
    loop = (
        f"for f in a b c; do echo start $f; {shlex.quote(str(wrapper))} $f; "
        'echo "after $f: $?"; done; echo loop-done'
    )
    driver = tmp_path / "pty_driver.py"
    driver.write_text(_PTY_DRIVER)
    proc = _Child(tmp_path, [sys.executable, str(driver), str(tmp_path / "marks"), loop], env)
    code, stdout, stderr, _ = _ended(proc, 120)
    assert code == 0, stderr
    seen = _last_json(stdout)
    assert seen["lines"] == ["start a"], seen
    assert seen["signalled"] and seen["signal"] == signal.SIGINT, seen
    # The run itself stopped as a first Ctrl-C stops it: its checkpoint.
    assert (tmp_path / "out" / "a" / "run.wf-checkpoint.json").is_file()


# ── A failure while the first stop waits ─────────────────────────────────


@pytestmark_posix
def test_a_firing_that_fails_while_the_stop_waits_is_kept_beside_it(tmp_path: Path) -> None:
    """Two firings in flight at the first Ctrl-C, one of which then fails
    on its own: the run is stopped (its checkpoint written), the failure's
    own line is printed between the stop's two, and the record keeps the
    failure as the stop's cause."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    proc = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--workflow",
        "failing",
        "--out-dir",
        str(out),
        "--run-id",
        "r",
    )
    _wait_for(tmp_path / "marks" / "bug-started", proc)
    _wait_for(tmp_path / "marks" / "slow-2", proc)
    _interrupt(proc, "pid")
    _until(lambda: "Ctrl-C again" in proc.stderr(), proc, "the line of the first stop", 30)
    (tmp_path / "marks" / "stopping").touch()
    code, _, stderr, _ = _ended(proc, 30)
    assert code == -signal.SIGINT and "Traceback" not in stderr, stderr
    said = _lines(stderr)
    assert len(said) == 3, said
    assert "waiting for" in said[0] and "a real bug, not the Ctrl-C" in said[1], said
    assert "stopped; resume it" in said[2], said
    run_dir = out / "r"
    assert (run_dir / "run.wf-checkpoint.json").is_file()
    error = _record(run_dir)["error"]
    assert error["message"] == "KeyboardInterrupt", error
    assert error["cause"]["type"] == "ValueError", error
    assert error["cause"]["message"] == "a real bug, not the Ctrl-C", error
    assert error["cause"]["entityInstancePath"][-1] == "b", error


# ── Another SIGINT handler: a program's own, asyncio's ──────────────────

_UNDER_HANDLERS = """
import asyncio, json, os, signal, sys, threading, time
from pathlib import Path
import runpy
flow = runpy.run_path(sys.argv[1])
from wfpy import RunStopped, run

marks = Path(os.environ["MARKS"])
out = sys.argv[2]
seen = {}

def named(handler):
    return getattr(handler, "__qualname__", None) or repr(handler)

def once_when_it_fires(name):
    deadline = time.monotonic() + 60
    while not (marks / "slow-1").exists() and time.monotonic() < deadline:
        time.sleep(0.01)
    seen[name + "-during"] = named(signal.getsignal(signal.SIGINT))
    os.kill(os.getpid(), signal.SIGINT)

def own(signum, frame):
    raise KeyboardInterrupt("the program's own handler")

def attempt(name):
    for p in marks.glob("slow-*"):
        p.unlink()
    threading.Thread(target=once_when_it_fires, args=(name,), daemon=True).start()
    try:
        run(flow["worker"], out_dir=out, run_id=name)
        return "returned"
    except RunStopped as exc:
        return "RunStopped at once" if exc.at_once else "RunStopped"
    except BaseException as exc:
        return repr(exc)

signal.signal(signal.SIGINT, own)
seen["own"] = attempt("own")
seen["own-after"] = signal.getsignal(signal.SIGINT) is own

async def main():
    seen["asyncio"] = attempt("asyncio")
    seen["asyncio-after"] = named(signal.getsignal(signal.SIGINT))

signal.signal(signal.SIGINT, signal.default_int_handler)
asyncio.run(main())
seen["after-asyncio"] = signal.getsignal(signal.SIGINT) is signal.default_int_handler
signal.signal(signal.SIGINT, signal.SIG_IGN)
seen["ignored"] = attempt("ignored")
seen["ignored-after"] = signal.getsignal(signal.SIGINT) is signal.SIG_IGN
print(json.dumps(seen))
"""


@pytestmark_posix
def test_run_replaces_any_python_handler_while_it_waits(tmp_path: Path) -> None:
    """Under a program's own handler, and under ``asyncio.run`` (whose
    handler only cancels the main task, which a blocking ``run()`` does not
    give back to): one Ctrl-C stops the run as under Python's own, and the
    handler that was there is put back. ``SIG_IGN`` is left as it is: the
    Ctrl-C is ignored, as the program asked."""
    source = _project(tmp_path)
    script = tmp_path / "handlers.py"
    script.write_text(_UNDER_HANDLERS)
    env = {**_env(tmp_path), "SLOW_S": "0.5"}
    proc = _Child(
        tmp_path,
        [
            sys.executable,
            "-c",
            _BOOT + "import runpy; runpy.run_path(sys.argv[0], run_name='__main__')",
            str(script),
            str(source),
            str(tmp_path / "out"),
        ],
        env,
    )
    code, stdout, stderr, _ = _ended(proc, 60)
    assert code == 0, stderr
    seen = _last_json(stdout)
    assert seen["own"] == "RunStopped" and seen["own-after"], seen
    assert "run_off_the_main_thread" in seen["own-during"], seen
    assert seen["asyncio"] == "RunStopped", seen
    assert "run_off_the_main_thread" in seen["asyncio-during"], seen
    assert seen["asyncio-after"] != seen["asyncio-during"] and seen["after-asyncio"], seen
    assert seen["ignored"] == "returned" and seen["ignored-after"], seen


# ── RunStopped ───────────────────────────────────────────────────────────


def test_run_stopped_is_exported_and_carries_a_finished_runs_outputs(tmp_path: Path) -> None:
    """``wfpy.RunStopped``; a run that had finished when the stop came
    hands its outputs on it."""
    assert wfpy.RunStopped is stop_runtime.RunStopped and "RunStopped" in wfpy.__all__
    control = stop_runtime.RunControl(stop_runtime.StopRequest(), tmp_path / "r", None)

    def body() -> dict[str, Any]:
        control.stop.request()
        return {"Out": [1]}

    with pytest.raises(stop_runtime.RunStopped) as caught:
        stop_runtime.run_off_the_main_thread(body, control)
    assert caught.value.finished and caught.value.outputs == {"Out": [1]}
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler


# ── A thread that cannot start ───────────────────────────────────────────


@workflow(outputs={"Out": int})
def _just_one() -> None:
    one = _One()
    connect(one.Out, "Out")


@pytest.mark.parametrize("name", ["wfpy-stop", "wfpy-run"])
def test_a_run_whose_thread_cannot_start_leaves_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """``Thread.start`` raising (a process out of threads): the error reaches
    the caller as it was raised, and nothing of the run is left: SIGINT's
    handler and ``WF_RUN_OUT_DIR`` as they were, no thread of the run, no
    live file, no record. The next run runs."""
    before = os.environ.get("WF_RUN_OUT_DIR")
    real = threading.Thread.start
    refused = RuntimeError("can't start new thread")

    def start(self: threading.Thread) -> None:
        if self.name == name:
            raise refused
        real(self)

    monkeypatch.setattr(threading.Thread, "start", start)
    with pytest.raises(RuntimeError) as caught:
        runner.run(_just_one, out_dir=tmp_path, run_id="refused")
    monkeypatch.setattr(threading.Thread, "start", real)
    assert caught.value is refused
    assert signal.getsignal(signal.SIGINT) is signal.default_int_handler
    assert os.environ.get("WF_RUN_OUT_DIR") == before
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        alive = [t.name for t in threading.enumerate() if t.name.startswith("wfpy-")]
        if not alive:
            break
        time.sleep(0.01)
    assert alive == []
    assert not list(tmp_path.rglob("*.live.json"))
    assert not (tmp_path / "refused" / "run.wf-run.json").exists()
    assert runner.run(_just_one, out_dir=tmp_path, run_id="next") == {"Out": [1]}
    assert os.environ.get("WF_RUN_OUT_DIR") == before


# ── A machine with no `ps` ───────────────────────────────────────────────


@pytestmark_posix
@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="/proc")
def test_the_process_table_is_read_from_proc_on_linux(tmp_path: Path) -> None:
    """On Linux the table needs no ``ps``: a child and its parent as
    ``/proc`` gives them."""
    child = subprocess.Popen(["sleep", "30"], env={"PATH": os.environ.get("PATH", "")})
    try:
        table = stop_runtime._process_table()
        assert table is not None and table[child.pid][0] == os.getpid()
        assert stop_runtime._descendants(table, os.getpid()).count(child.pid) == 1
        assert child.pid not in stop_runtime._descendants(table, os.getpid(), {child.pid})
    finally:
        child.kill()
        child.wait()


def test_with_no_table_a_stop_at_once_says_nothing_was_ended(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Neither ``/proc`` nor ``ps``: one line, and no process signalled."""
    monkeypatch.setattr(stop_runtime, "_proc_table", lambda: None)
    monkeypatch.setattr(stop_runtime, "_ps_table", lambda: None)
    sent: list[int] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: sent.append(pid))
    stop_runtime.end_the_processes(time.monotonic() + 1.0)
    assert sent == []
    assert capsys.readouterr().err == (
        "wfpy: the processes this run started could not be listed: none of them was ended\n"
    )


@pytest.mark.parametrize("disk", ["slow", "quick"])
def test_a_stop_at_once_waits_for_the_record_beside_the_processes_end_and_for_a_bound(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], disk: str
) -> None:
    """The record and the trace are written on a thread of their own, side
    by side with the end of the processes: a disk that does not keep up
    neither keeps wfpy's processes running nor holds the stop past its
    deadline, STOP_WAITS_S, which its line names; the writes are then given up
    (`cut_writes`, which says the step a resume starts at). A record written
    in time gives the count of steps."""
    release = threading.Event()
    seen: list[str] = []

    def write(claimed: bool, deadline: float) -> int:
        seen.append("writing")
        if disk == "slow":
            release.wait(10)
        seen.append("written")
        return 7

    control = stop_runtime.RunControl(stop_runtime.StopRequest(), tmp_path / "r", None)
    control.write_stopped = write
    control.cut_writes = lambda: seen.append("cut") or 3
    control.owns_process = True
    monkeypatch.setattr(stop_runtime, "end_the_processes", lambda _: seen.append("ended"))
    monkeypatch.setattr(sys, "setswitchinterval", lambda _: None)  # the process's own kept
    started = time.monotonic()
    try:
        stop_runtime.hard_stop(control)
        took = time.monotonic() - started
    finally:
        release.set()
    err = capsys.readouterr().err
    if disk == "slow":
        assert seen[:2] == ["writing", "ended"] or seen[:2] == ["ended", "writing"], seen
        assert took < stop_runtime.STOP_WAITS_S + 0.3, took
        assert control.steps == 3 and seen.count("cut") == 1, seen
        assert err == (
            f"wfpy: the run's record and trace were not written within "
            f"{stop_runtime.STOP_WAITS_S} s (STOP_WAITS_S of a stop at once: a slow disk, "
            "or a trace too large to write in it): what was not written is left out, nothing "
            "half written is kept, and the run's journal holds every firing that ended\n"
        )
    else:
        assert sorted(seen) == ["ended", "writing", "written"]
        assert control.steps == 7 and err == ""


# ── The storm ────────────────────────────────────────────────────────────


@pytestmark_posix
@pytest.mark.parametrize("shape", ["worker", "loop"])
def test_a_storm_of_sigints_leaves_nothing_held(tmp_path: Path, shape: str) -> None:
    """``tests/manual/storm_run_interrupts.py``, short: a SIGINT at a random
    moment of each of sixty runs, a fifth of them two."""
    script = Path(__file__).resolve().parent / "manual" / "storm_run_interrupts.py"
    proc = _python(
        tmp_path,
        script,
        str(tmp_path / "out"),
        "--shape",
        shape,
        "--passes",
        "60",
        "--twice",
        "0.2",
    )
    code, stdout, stderr, _ = _ended(proc, 300)
    assert code == 0, (stdout, stderr[-3000:])
    result = _last_json(stdout)
    assert result["bad"] == {}, result


@pytestmark_posix
def test_a_question_on_the_socket_names_its_run(tmp_path: Path) -> None:
    """The question's message on the elicit socket carries the run's id
    (it carried ``""``)."""
    source = tmp_path / "asks.py"
    source.write_text(_ASKS)
    sock = tmp_path / "e.sock"
    silent = _Silent(sock)
    argv = ["run", str(source), "-i", "In=x", "--out-dir", str(tmp_path / "out")]
    proc = _wfpy(tmp_path, *argv, "--run-id", "r", "--elicit-socket", str(sock))
    try:
        _until(lambda: bool(silent.taken), proc, "the question", 30)
        conn = silent.taken[0]
        conn.settimeout(30)
        data = b""
        while not data.endswith(b"\n"):
            chunk = conn.recv(4096)
            if not chunk:
                break
            data += chunk
        message = json.loads(data.decode().splitlines()[0])
        _interrupt(proc, "pid")
        _ended(proc, 30)
    finally:
        silent.close()
    assert message["type"] == "question", message
    assert message["run_id"] == "r", message


@pytestmark_posix
def test_the_lines_of_a_stopped_run_are_in_order_in_one_log(tmp_path: Path) -> None:
    """With stdout and stderr in one file (``2>&1``), the agent's ``start``
    line (stdout, a block that is not a terminal's) came after the run's
    ``stopped`` line (stderr, written at once): each line of the stop is
    now written after what stdout holds."""
    source = tmp_path / "asks.py"
    source.write_text(_ASKS)
    log = tmp_path / "both.log"
    argv = ["run", str(source), "-i", "In=x", "--out-dir", str(tmp_path / "out")]
    env = {**_env(tmp_path), "MARKS": str(tmp_path / "marks")}
    # As a shell's `2>&1` into a file runs it: stdout a block.
    env.pop("PYTHONUNBUFFERED", None)
    with log.open("w") as both:
        proc = subprocess.Popen(
            [sys.executable, "-c", _BOOT + "from wfpy.cli import main; main()", "wfpy"]
            + [*argv, "--run-id", "r", "--interactive"],
            stdin=subprocess.PIPE,
            stdout=both,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 30
        while "your answer" not in log.read_text(errors="replace"):
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.05)
        os.kill(proc.pid, signal.SIGINT)
        proc.wait(30)
    finally:
        if proc.stdin is not None:
            proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    text = log.read_text(errors="replace")
    places = [
        text.find("[wfpy][agent] a (Asks) start: "),
        text.find("└─ your answer"),
        text.find("wfpy: run r stopped; resume it: "),
    ]
    assert -1 not in places and places == sorted(places), text


_EARLY_AND_HELD = """
import os, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow

MARKS = Path(os.environ["MARKS"])


def wait_for(name):
    deadline = time.monotonic() + 60
    while not (MARKS / name).exists() and time.monotonic() < deadline:
        time.sleep(0.02)


@task
class Early:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        print("the early firing's line")  # stdout: a block, not a terminal's
        return 1


@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        # Printed once the early firing's end has flushed stdout (its
        # `finished` line): nothing flushes it again before the stop's line.
        # Neither print ends its line: under `wfpy run` a line that is ended
        # is written as it is printed.
        wait_for("may-print")
        print("the held firing began", end=" ")
        (MARKS / "began").touch()
        wait_for("said")
        print("the held firing goes on", end=" ")
        (MARKS / "printed").touch()
        wait_for("go")
        if (MARKS / "fail").exists():
            # Raised: no line of a firing's end flushes what it printed.
            raise RuntimeError("the held firing fails")
        return 1


@workflow(outputs={"A": int, "B": int}, max_workers=2)
def flow():
    early = Early()
    holds = Holds()
    connect(early.Out, "A")
    connect(holds.Out, "B")
"""


@pytestmark_posix
@pytest.mark.parametrize("stops", ["once", "once, the held firing failing", "twice"])
def test_each_line_of_a_stop_comes_after_what_the_run_printed_before_it(
    tmp_path: Path, stops: str
) -> None:
    """In one log of both streams (``2>&1`` into a file: stdout a block),
    each line of a stop on stderr comes after what stdout held when it was
    written: a firing that ended printed a line, another printed one and is
    held; the first Ctrl-C's waiting line comes after both, the held firing
    prints a line after it, and the run's last line (stopped, or stopped at
    once at the second Ctrl-C) comes after that. Held by the flush of stdout
    before the waiting line (`_stop_runtime._say_waiting`) and before the
    last line (`cli._interrupted`): without either, a line of stdout comes
    after the stop's. A firing that ends well flushes stdout itself (its
    ``finished`` line), so the last line's flush shows where the held one
    fails, or is cut by a stop at once."""
    source = tmp_path / "early.py"
    source.write_text(_EARLY_AND_HELD)
    marks = tmp_path / "marks"
    marks.mkdir()
    log = tmp_path / "both.log"
    env = {**_env(tmp_path), "MARKS": str(marks)}
    env.pop("PYTHONUNBUFFERED", None)
    argv = ["run", str(source), "--out-dir", str(tmp_path / "out"), "--run-id", "r"]
    with log.open("w") as both:
        proc = subprocess.Popen(
            [sys.executable, "-c", _BOOT + "from wfpy.cli import main; main()", "wfpy", *argv],
            stdin=subprocess.DEVNULL,
            stdout=both,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )

    def until(what: Any) -> None:
        deadline = time.monotonic() + 60
        while not what():
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.02)

    try:
        until(lambda: "[wfpy][task] early finished" in log.read_text(errors="replace"))
        (marks / "may-print").touch()
        until((marks / "began").exists)
        os.kill(proc.pid, signal.SIGINT)
        until(lambda: "wfpy: stopping: waiting for " in log.read_text(errors="replace"))
        (marks / "said").touch()
        until((marks / "printed").exists)
        if stops == "twice":
            os.kill(proc.pid, signal.SIGINT)
        else:
            if stops != "once":
                (marks / "fail").touch()
            (marks / "go").touch()
        proc.wait(60)
    finally:
        for name in ("may-print", "said", "go"):
            (marks / name).touch()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    text = log.read_text(errors="replace")
    last = "wfpy: run r stopped at once" if stops == "twice" else "wfpy: run r stopped; resume it: "
    places = [
        text.find("the early firing's line"),
        text.find("the held firing began"),
        text.find("wfpy: stopping: waiting for holds"),
        text.find("the held firing goes on"),
        text.find(last),
    ]
    assert -1 not in places and places == sorted(places), text


class _Block:
    """stdout as it is in a file (a block): what is written reaches the one
    log only when flushed."""

    def __init__(self, log: list[str]) -> None:
        self.log, self.held = log, []

    def write(self, text: str) -> int:
        self.held.append(text)
        return len(text)

    def flush(self) -> None:
        if self.held:
            self.log.append("".join(self.held))
            self.held = []


class _AtOnce:
    """stderr: each write reaches the one log at once."""

    def __init__(self, log: list[str]) -> None:
        self.log = log

    def write(self, text: str) -> int:
        self.log.append(text)
        return len(text)

    def flush(self) -> None:
        pass


@pytest.mark.parametrize(
    "line", ["waiting", "record past its bound", "record not written", "processes not listed"]
)
def test_a_line_of_the_stop_comes_after_what_stdout_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, line: str
) -> None:
    """Every line the stop writes on stderr flushes stdout first, so that in
    a log of both streams it comes after what the run printed before it:
    the first stop's waiting line, and the stop at once's lines of a record
    not written within STOP_WAITS_S, of a record whose write raised, and
    of processes that could not be listed. Before, the last three were
    written ahead of what stdout held."""
    log: list[str] = []
    monkeypatch.setattr(sys, "stdout", _Block(log))
    monkeypatch.setattr(sys, "stderr", _AtOnce(log))
    print("what the run printed")  # held in stdout's block
    control = stop_runtime.RunControl(stop_runtime.StopRequest(), tmp_path / "r", None)
    release = threading.Event()
    if line == "waiting":
        stop = control.stop
        stop.firing_started(["holds"], types.SimpleNamespace(kind="internal"), 0)
        stop_runtime._say_waiting(list(stop.firings.values()))
        said = "wfpy: stopping: waiting for holds"
    elif line == "processes not listed":
        monkeypatch.setattr(stop_runtime, "_proc_table", lambda: None)
        monkeypatch.setattr(stop_runtime, "_ps_table", lambda: None)
        stop_runtime.end_the_processes(time.monotonic() + 1.0)
        said = "wfpy: the processes this run started could not be listed"
    else:
        monkeypatch.setattr(stop_runtime, "STOP_WAITS_S", 0.2)

        def write(claimed: bool, deadline: float) -> int:
            if line == "record not written":
                raise OSError("the disk is gone")
            release.wait(10)
            return 0

        control.write_stopped = write
        try:
            stop_runtime.hard_stop(control)
        finally:
            release.set()
        said = (
            "wfpy: the run's record was not written: the disk is gone"
            if line == "record not written"
            else "wfpy: the run's record and trace were not written within"
        )
    places = [
        next(i for i, text in enumerate(log) if "what the run printed" in text),
        next(i for i, text in enumerate(log) if text.startswith(said)),
    ]
    assert places == sorted(places), log


def test_the_first_stop_names_a_generation_its_cancel_ends_at_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The first stop's line was read after the stop cancelled the run's
    generations: an ``http-media`` request, which the cancel ends at once,
    had left the firings (and the run could be done) by then, and the line
    was not said, while the record named the firing in ``firingsInFlight``
    (seen once in 49 passes of the request's test under load). The line now
    names what the stop's look, taken before the cancel, found in flight,
    and is said after the cancel (a question's cancel ends its prompt's line
    first). Here the cancel ends the firing and the run before it returns."""
    stop = stop_runtime.StopRequest()
    spec = types.SimpleNamespace(transport="http-media")
    actor = types.SimpleNamespace(kind="agent", meta=types.SimpleNamespace(agent_spec=spec))
    token = stop.firing_started(["m"], actor, 0)
    control = stop_runtime.RunControl(stop, tmp_path / "r", None)

    def cancel() -> None:
        stop.firing_ended(token, stop_runtime.STOPPED)
        control.done = True

    control.generations = types.SimpleNamespace(interrupt=cancel)
    stop.request()
    watcher = threading.Thread(target=stop_runtime._watch, args=(control,), daemon=True)
    watcher.start()
    watcher.join(10)
    assert not watcher.is_alive()
    assert capsys.readouterr().err == (
        "wfpy: stopping: waiting for m (a generation, cancelled) to end; "
        "press Ctrl-C again to stop at once\n"
    )
    assert [firing.instance for firing in stop.in_flight or []] == ["m"]


_HOLDS = """
import os, sys, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow

MARKS = Path(os.environ["MARKS"])


@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        print("the action began")  # stdout: a block when it is not a terminal
        (MARKS / "began").write_text("1")
        deadline = time.monotonic() + 30
        while not (MARKS / "go").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return 1


@workflow(outputs={"Out": int})
def flow():
    h = Holds()
    connect(h.Out, "Out")
"""


def test_the_stop_s_waiting_line_comes_after_what_the_run_printed(tmp_path: Path) -> None:
    """The first Ctrl-C's line naming the firings in flight (stderr, at
    once) is written after what stdout holds, so that a log of both streams
    has a firing's own lines before the stop that waits for it."""
    source = tmp_path / "holds.py"
    source.write_text(_HOLDS)
    marks = tmp_path / "marks"
    marks.mkdir()
    log = tmp_path / "both.log"
    env = {**_env(tmp_path), "MARKS": str(marks)}
    env.pop("PYTHONUNBUFFERED", None)
    argv = ["run", str(source), "--out-dir", str(tmp_path / "out"), "--run-id", "r"]
    with log.open("w") as both:
        proc = subprocess.Popen(
            [sys.executable, "-c", _BOOT + "from wfpy.cli import main; main()", "wfpy", *argv],
            stdin=subprocess.DEVNULL,
            stdout=both,
            stderr=subprocess.STDOUT,
            env=env,
            start_new_session=True,
        )
    try:
        deadline = time.monotonic() + 30
        while not (marks / "began").exists():
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.02)
        os.kill(proc.pid, signal.SIGINT)
        while "wfpy: stopping: waiting for " not in log.read_text(errors="replace"):
            assert proc.poll() is None and time.monotonic() < deadline, log.read_text()
            time.sleep(0.02)
        (marks / "go").write_text("1")
        proc.wait(30)
    finally:
        (marks / "go").write_text("1")
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    text = log.read_text(errors="replace")
    places = [text.find("the action began"), text.find("wfpy: stopping: waiting for ")]
    assert -1 not in places and places == sorted(places), text


def test_the_ledger_counts_the_inputs_as_it_counts_the_outputs(tmp_path: Path) -> None:
    """The ledger's line says how many tokens each input was given
    (``inputTokens``), not their values, which are the record's: a stop at
    once appends the line within its bound whatever the inputs' size, as for
    the outputs (a 2 MB input made a line of 2 MB)."""

    @task
    class Echo:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action
        def go(self, In: str) -> dict[str, str]:
            return {"Out": In[:3]}

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def flow() -> None:
        e = Echo()
        connect("In", e.In)
        connect(e.Out, "Out")

    big = "x" * 2_000_000
    wfpy.run(flow, inputs={"In": big}, out_dir=str(tmp_path), run_id="r")
    entry = _ledger_line(tmp_path, "r")
    assert len(json.dumps(entry)) < 4096, len(json.dumps(entry))
    assert (entry["inputTokens"], entry["outputTokens"]) == ({"In": 1}, {"Out": 1})
    assert "inputs" not in entry
    record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text())
    assert record["inputs"]["In"] == big
