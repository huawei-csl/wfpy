"""Real SIGINTs from another process into ``run()``, as a terminal sends them.

Not collected by pytest (no ``test_`` name): ``tests/test_run_interrupts.py``
runs it with a few passes; the long form is run by hand, a thousand passes
or more on each Python::

    python tests/manual/storm_run_interrupts.py --shape worker --passes 1000 <folder>
    python tests/manual/storm_run_interrupts.py --shape loop --passes 1000 <folder>

Each pass calls ``run()`` on a small workflow (``worker``: Src -> A -> B,
three tokens, four workers, A sleeping 5 ms; ``loop``: A and B in a
``loop()`` body, every firing on the scheduler's thread); a sender process,
told the pass began, waits a random time within the length of a pass and
sends one SIGINT, now and then a second one at once after it. What each pass
ended with is counted: the run's outputs, ``RunStopped``, another
``KeyboardInterrupt`` (one that came before the run started or after it
ended, or in this script's own code between two passes), or anything
else. After each pass, from another thread: a lock of the plan left held,
a lock of the process (``concurrent.futures``', ``threading``'s,
``logging``'s) left held, a thread of the run still alive, SIGINT's handler
not Python's own again; a pass that does not end within ``HANG_S`` ends the
storm with what it has counted.

Prints one JSON line; exits 0 when nothing but the outcomes above was seen.
"""

from __future__ import annotations

import _thread
import argparse
import collections
import concurrent.futures.thread as cft
import json
import logging
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

from wfpy import Port, action, connect, guard, loop, runner, task, workflow
from wfpy._stop_runtime import RunStopped

BOUND_S = 5.0
HANG_S = 30.0

SENDER = r"""
import os, random, signal, sys, time
pid, span, twice = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3])
while sys.stdin.read(1):
    until = time.perf_counter() + random.uniform(0, span)
    while time.perf_counter() < until:
        pass
    os.kill(pid, signal.SIGINT)
    if random.random() < twice:
        os.kill(pid, signal.SIGINT)
    sys.stdout.write("s"); sys.stdout.flush()
"""


@task
class Src:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def emit(self) -> int:
        self._n += 1
        return self._n


@task
class A:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> int:
        time.sleep(0.005)
        return In * 10


@task
class B:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: int) -> int:
        return In + 1


@workflow(outputs={"Out": int}, max_workers=4)
def flat() -> None:
    s, a, b = Src(), A(), B()
    connect(s.Out, a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@workflow(outputs={"Out": int}, max_workers=4)
def looped() -> None:
    lp = loop([1, 2, 3])
    with lp:
        a, b = A(), B()
        connect(lp.item, a.In)
        connect(a.Out, b.In)
        connect(b.Out, "Out")


PLANS: list[Any] = []
#: stderr as it was, for this script's own traceback.
_SAID_ERR: list[int] = []
_build_plan = runner.build_plan


def _recorded_build_plan(*args: Any, **kwargs: Any) -> Any:
    plan = _build_plan(*args, **kwargs)
    PLANS.append(plan)
    return plan


runner.build_plan = _recorded_build_plan  # type: ignore[assignment]


def _free(lock: Any) -> bool:
    """Whether another thread takes ``lock`` within BOUND_S (a thread of
    ``_thread``'s: ``threading.Thread.start`` takes a lock looked at here)."""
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


def check(plans: list[Any]) -> list[str]:
    wrong: list[str] = []
    for plan in plans:
        locks = [
            ("scheduler condition", plan._scheduler_condition),
            ("parallel lock", plan._parallel_lock),
            ("context lock", plan._context_lock),
        ] + [(f"queue {q.id}", q._lock) for q in plan.all_queues]
        wrong += [f"held: {name}" for name, lock in locks if not _free(lock)]
    for module, name in (
        (cft, "_global_shutdown_lock"),
        (threading, "_active_limbo_lock"),
        (threading, "_shutdown_locks_lock"),
        (logging, "_lock"),
    ):
        lock = getattr(module, name, None)
        if lock is not None and not _free(lock):
            wrong.append(f"held: {module.__name__}.{name} (process-wide)")
            # Replaced, so that the passes after it are counted as theirs.
            setattr(module, name, type(lock)())
    deadline = time.monotonic() + BOUND_S
    while True:
        left = [
            t.name
            for t in threading._enumerate()  # type: ignore[attr-defined]
            if t.is_alive() and (t.name.startswith(("ThreadPoolExecutor", "wfpy-run", "wfpy-stop")))
        ]
        if not left or time.monotonic() > deadline:
            break
        time.sleep(0.005)
    if left:
        wrong.append("thread left: " + ", ".join(sorted(set(n.split("_")[0] for n in left))))
    if signal.getsignal(signal.SIGINT) is not signal.default_int_handler:
        wrong.append("SIGINT's handler not put back")
        signal.signal(signal.SIGINT, signal.default_int_handler)
    return wrong


GOOD = {
    "outputs",
    "RunStopped",
    "RunStopped at once",
    "RunStopped finished",
    "KeyboardInterrupt outside the run",
    "KeyboardInterrupt in the script, between two passes",
}


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("folder")
    parser.add_argument("--shape", choices=("worker", "loop"), default="worker")
    parser.add_argument("--passes", type=int, default=1000)
    parser.add_argument("--twice", type=float, default=0.1, help="share of passes sent two SIGINTs")
    args = parser.parse_args()
    signal.signal(signal.SIGINT, signal.default_int_handler)
    logging.disable(logging.WARNING)
    # A library's run: a stop at once signals no process (the sender, a
    # child of this one, lives through every pass).
    wf = flat if args.shape == "worker" else looped
    out = Path(args.folder)
    out.mkdir(parents=True, exist_ok=True)

    # The run's own lines (the stop's) go to a null device, by descriptor,
    # once: swapping ``sys.stdout`` around each pass is code an interrupt can
    # cut, and leave the swap half done.
    said = os.dup(1)
    _SAID_ERR.append(os.dup(2))
    null = os.open(os.devnull, os.O_WRONLY)
    os.dup2(null, 1)
    os.dup2(null, 2)

    def say(line: str) -> None:
        os.write(said, (line + "\n").encode())

    def quiet_run(rid: str) -> Any:
        return runner.run(wf, out_dir=out, run_id=rid)

    spans = []
    for i in range(5):
        t = time.perf_counter()
        quiet_run(f"t{i}")
        spans.append(time.perf_counter() - t)
    span = sorted(spans)[2]
    sender = subprocess.Popen(
        [sys.executable, "-c", SENDER, str(os.getpid()), str(span * 1.1), str(args.twice)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        bufsize=0,
    )
    counts: collections.Counter[str] = collections.Counter()
    box: dict[str, float] = {}

    def watchdog() -> None:
        while True:
            time.sleep(1)
            started = box.get("started")
            if started and time.monotonic() - started > HANG_S:
                frames = sys._current_frames()
                stacks = "; ".join(
                    f"{t.name}: {frames[t.ident].f_code.co_name}"  # type: ignore[index]
                    for t in threading.enumerate()
                    if t.ident in frames
                )
                say(
                    json.dumps(
                        {
                            "python": sys.version.split()[0],
                            "shape": args.shape,
                            "passes": sum(counts.values()),
                            "counts": dict(counts),
                            "hang": stacks[:800],
                        }
                    )
                )
                os._exit(3)

    threading.Thread(target=watchdog, daemon=True).start()
    acks = [0]

    def read_acks() -> None:
        while sender.stdout.read(1):  # type: ignore[union-attr]
            acks[0] += 1

    threading.Thread(target=read_acks, daemon=True).start()
    state = {"sent": 0, "done": 0}

    def one_pass(i: int) -> str:
        what = "?"
        try:
            state["sent"] += 1
            sender.stdin.write(b"x")  # type: ignore[union-attr]
            box["started"] = time.monotonic()
            quiet_run(f"p{i}")
            what = "outputs"
        except RunStopped as exc:
            what = "RunStopped" + (
                " at once" if exc.at_once else " finished" if exc.finished else ""
            )
        except KeyboardInterrupt:
            what = "KeyboardInterrupt outside the run"
        except BaseException as exc:  # noqa: BLE001 - what came in its place is counted
            what = f"{type(exc).__name__}: {str(exc)[:80]}"
        return what

    def absorb() -> None:
        # This pass's signals, if they have not come yet, taken here: the
        # sender acknowledges each pass once it has sent.
        try:
            while acks[0] < state["sent"]:
                time.sleep(0.0005)
            time.sleep(0.002)
        except KeyboardInterrupt:
            absorb()

    def passes() -> None:
        while state["done"] < args.passes:
            i = state["done"]
            PLANS.clear()
            what = one_pass(i)
            box["started"] = 0.0
            absorb()
            wrong = check(list(PLANS))
            counts[what + ("" if not wrong else " + " + "; ".join(sorted(set(wrong))))] += 1
            state["done"] = i + 1

    # A SIGINT of a pass that comes in this script's own code between two
    # passes (a jump back of its loop, an ``except`` clause's end) is the
    # script's, not the run's: the pass goes on from where it was, in a
    # second layer for a second SIGINT.
    while state["done"] < args.passes:
        try:
            try:
                passes()
            except KeyboardInterrupt:
                counts["KeyboardInterrupt in the script, between two passes"] += 1
                absorb()
        except KeyboardInterrupt:
            counts["KeyboardInterrupt in the script, between two passes"] += 1
            absorb()
    sender.stdin.close()  # type: ignore[union-attr]
    sender.wait(10)
    bad = {k: v for k, v in counts.items() if k not in GOOD}
    say(
        json.dumps(
            {
                "python": sys.version.split()[0],
                "gil": getattr(sys, "_is_gil_enabled", lambda: True)(),
                "shape": args.shape,
                "passes": args.passes,
                "span_ms": round(span * 1000, 1),
                "counts": dict(counts),
                "bad": bad,
            }
        )
    )
    return 1 if bad else 0


if __name__ == "__main__":
    try:
        code = main()
    except BaseException:
        import traceback

        if _SAID_ERR:
            os.write(_SAID_ERR[0], traceback.format_exc().encode())
        raise
    sys.exit(code)
