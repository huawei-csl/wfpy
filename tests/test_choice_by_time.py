"""Time on tokens, phase 3: the choice by time (docs/proposals/timed-tokens.md).

An actor whose actions read different input ports chooses between them. In a
timed run it chooses by time: among its activated actions the one whose
firing would start earliest fires, and priority, then the order of
declaration, decide between two that would start together. The earliest is
safe only if no earlier token can still arrive for another action, so the
actor reads a bound on the ports it does not have a token on, and waits while
that bound is not later. When nothing else can fire at an instant, the
earliest waiting choice goes. What these check is that rule, that the choice
is the same with one worker and with many, and that an actor whose actions
read the same ports, and a workflow that declares no time, fire as before.
"""

from __future__ import annotations

import functools
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy.graph as graph
import wfpy.runner as runner
from wfpy import (
    File,
    Port,
    RunStopped,
    Tick,
    _journal_runtime,
    action,
    agent,
    connect,
    context,
    guard,
    hours,
    if_,
    loop,
    minutes,
    seconds,
    task,
    timer,
    tool,
    workflow,
)
from wfpy import run as wall_run
from wfpy._time_runtime import FiringTime

SECOND = 1_000_000
MINUTE = 60 * SECOND
WORKERS = (1, 4)


def run(*args: Any, **kwargs: Any) -> Any:
    """A run on the logical clock: an hour takes no time here."""
    kwargs.setdefault("clock", "logical")
    return wall_run(*args, **kwargs)


def _journal(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = (run_dir / "run.wf-journal.jsonl").read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    return lines[0]["header"], lines[1:]


@timer(every=hours(1))
class Hourly:
    class Ports:
        Tick = Port[Tick](direction="out")


@timer(every=minutes(20))
class Every20:
    class Ports:
        Tick = Port[Tick](direction="out")


def _once(value: Any) -> Any:
    """A source that gives *value* once, at the start of the run."""

    @task
    class Once:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def emit(self) -> Any:
            self._done = True
            return value

    return Once


def _chooser(order: list[Any], first: str = "a") -> Any:
    """An actor with one action on port A and one on port B, which notes
    what it fires. *first* is the action declared first."""

    def note(self: Any, name: str, value: Any, ctx: Any) -> str:
        order.append((name, value, ctx.tag))
        return name

    if first == "a":

        @task
        class Chooser:
            class Ports:
                A = Port[Any](direction="in")
                B = Port[Any](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1}, produces={"Out": 1})
            def a(self, x: Any, ctx: Any) -> str:
                return note(self, "a", x, ctx)

            @action(consumes={"B": 1}, produces={"Out": 1})
            def b(self, x: Any, ctx: Any) -> str:
                return note(self, "b", x, ctx)

        return Chooser

    @task
    class ChooserB:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any, ctx: Any) -> str:
            return note(self, "b", x, ctx)

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any, ctx: Any) -> str:
            return note(self, "a", x, ctx)

    return ChooserB


def _plan(flow: Any, *, timed: bool = True) -> Any:
    """The plan of *flow* on the logical clock, to put tagged tokens in by hand."""
    definition = flow._wfpy_workflow
    plan = runner.build_plan(runner._build_workflow_graph(definition), definition)
    plan.clock.mode = "logical"
    plan.clock.timed = timed
    plan.epoch = 1_000_000 * SECOND
    return plan


def _two_ports(order: list[Any], first: str = "a") -> Any:
    Chooser = _chooser(order, first)

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def flow() -> None:
        c = Chooser()
        connect("A", c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    return flow


def _put(plan: Any, port: str, value: Any, at: int) -> None:
    for queue in plan.wf_input_queues[port]:
        queue.enqueue(value, tag=plan.epoch + at)


# ── The rule ──────────────────────────────────────────────────────────────


def test_the_action_that_starts_earliest_fires_first(tmp_path: Path) -> None:
    # Both ports hold a token the actor may take, and the one on B is the
    # earlier. `a` is declared first, and without time it would go first.
    order: list[Any] = []
    plan = _plan(_two_ports(order))
    _put(plan, "A", "late", 2 * SECOND)
    _put(plan, "B", "early", 1 * SECOND)
    plan.clock.logical = plan.epoch + 5 * SECOND

    outputs = runner.execute_plan(plan, out_dir=tmp_path)

    assert outputs["Out"] == ["b", "a"]
    assert [(name, tag - plan.epoch) for name, _value, tag in order] == [
        ("b", 1 * SECOND),
        ("a", 2 * SECOND),
    ]


def test_the_order_of_declaration_decides_at_the_same_time(tmp_path: Path) -> None:
    for first in ("a", "b"):
        order: list[Any] = []
        plan = _plan(_two_ports(order, first))
        _put(plan, "A", 1, 1 * SECOND)
        _put(plan, "B", 2, 1 * SECOND)
        plan.clock.logical = plan.epoch + 5 * SECOND

        outputs = runner.execute_plan(plan, out_dir=tmp_path / first)

        other = "b" if first == "a" else "a"
        assert outputs["Out"] == [first, other], first


def test_priority_decides_at_the_same_time_before_declaration(tmp_path: Path) -> None:
    @task
    class Ranked:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        class Priority:
            rules = [["b", "a"]]

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            return "a"

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            return "b"

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def flow() -> None:
        c = Ranked()
        connect("A", c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    # At the same time the priority decides; an earlier token goes before it.
    for a_at, b_at, expected in ((1, 1, ["b", "a"]), (1, 2, ["a", "b"])):
        plan = _plan(flow)
        _put(plan, "A", 1, a_at * SECOND)
        _put(plan, "B", 2, b_at * SECOND)
        plan.clock.logical = plan.epoch + 5 * SECOND
        outputs = runner.execute_plan(plan, out_dir=tmp_path / f"{a_at}{b_at}")
        assert outputs["Out"] == expected, (a_at, b_at)


def test_an_actor_that_was_busy_starts_what_waited_at_its_clock(tmp_path: Path) -> None:
    # Two tokens came while the actor was busy. Both firings would start when
    # it is free, at the same time: the order of declaration decides, and
    # not the tags, which are both in the past of the actor.
    order: list[Any] = []

    @task
    class Slow:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"A": 1}, produces={"Out": 1}, delay=seconds(10))
        def a(self, x: Any, ctx: Any) -> str:
            order.append(("a", x, ctx.tag))
            return "a"

        @action(consumes={"B": 1}, produces={"Out": 1}, delay=seconds(10))
        def b(self, x: Any, ctx: Any) -> str:
            order.append(("b", x, ctx.tag))
            return "b"

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def flow() -> None:
        c = Slow()
        connect("A", c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    plan = _plan(flow)
    _put(plan, "B", "first", 0)
    _put(plan, "A", "second", 3 * SECOND)
    _put(plan, "B", "third", 2 * SECOND)

    runner.execute_plan(plan, out_dir=tmp_path)

    # B at 0; busy until 10, where A (tagged 3) and B (tagged 2) both start.
    assert [(name, value, (tag - plan.epoch) // SECOND) for name, value, tag in order] == [
        ("b", "first", 0),
        ("a", "second", 10),
        ("b", "third", 20),
    ]


def test_actions_that_read_the_same_ports_fire_as_before(tmp_path: Path) -> None:
    # `pair` is declared first and takes two tokens; `single` would start
    # earlier, with the first token alone. Nothing is chosen between ports
    # here, so the actor fires as it always did: `pair`, both tokens there.
    @task
    class Pairs:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 2}, produces={"Out": 1})
        def pair(self, x: int, y: int) -> Any:
            return ("pair", x, y)

        @action(consumes={"In": 1}, produces={"Out": 1})
        def single(self, x: int) -> Any:
            return ("single", x)

    @workflow(inputs={"In": int}, outputs={"Out": Any})
    def flow() -> None:
        p = Pairs()
        connect("In", p.In)
        connect(p.Out, "Out")

    plan = _plan(flow)
    _put(plan, "In", 1, 1 * SECOND)
    _put(plan, "In", 2, 2 * SECOND)
    _put(plan, "In", 3, 3 * SECOND)
    plan.clock.logical = plan.epoch + 5 * SECOND

    outputs = runner.execute_plan(plan, out_dir=tmp_path)

    assert outputs["Out"] == [("pair", 1, 2), ("single", 3)]
    assert not next(a for a in plan.actors if a.name == "p").chooses


def test_a_workflow_that_declares_no_time_chooses_as_before(tmp_path: Path) -> None:
    # The same tokens as in the first test, in a run nothing made timed: no
    # tag is compared, and the order of declaration decides as it did.
    order: list[Any] = []
    plan = _plan(_two_ports(order), timed=False)
    _put(plan, "A", "late", 2 * SECOND)
    _put(plan, "B", "early", 1 * SECOND)

    outputs = runner.execute_plan(plan, out_dir=tmp_path)

    assert outputs["Out"] == ["a", "b"]


# ── The bound: what can still arrive ──────────────────────────────────────


def _requests(count: int) -> Any:
    @task
    class Requests:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < count)
        def emit(self) -> int:
            self._n += 1
            return self._n

    return Requests


@task
class Ask:
    """Answers request 1 in three minutes, and any other in twenty."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1}, delay=minutes(3))
    @guard(lambda self, r: r == 1)
    def fast(self, r: int) -> int:
        return r

    @action(consumes={"In": 1}, produces={"Out": 1}, delay=minutes(20))
    @guard(lambda self, r: r != 1)
    def slow(self, r: int) -> int:
        return r


def _review(log: list[Any]) -> Any:
    @task
    class Review:
        """Takes the answer of a request, or gives up at its limit."""

        _answered: Any = None
        _given_up: Any = None

        class Ports:
            Answer = Port[int](direction="in")
            Late = Port[int](direction="in")
            Out = Port[int](direction="out")
            Escalate = Port[int](direction="out")

        @action(consumes={"Answer": 1}, produces={"Out": 1})
        def take(self, r: int, ctx: Any) -> Any:
            log.append(("answer", r, ctx.tag))
            if r in (self._given_up or ()):
                return None
            self._answered = [*(self._answered or []), r]
            return r

        @action(consumes={"Late": 1}, produces={"Escalate": 1})
        def limit(self, r: int, ctx: Any) -> Any:
            log.append(("limit", r, ctx.tag))
            if r in (self._answered or ()):
                return None
            self._given_up = [*(self._given_up or []), r]
            return r

    return Review


def _limit_flow(log: list[Any], ask: Any = Ask) -> Any:
    Requests, Review = _requests(2), _review(log)

    @workflow(outputs={"Out": int, "Escalate": int})
    def flow() -> None:
        q = Requests()
        a = ask()
        r = Review()
        connect(q.Out, a.In)
        connect(q.Out, r.Late, after=minutes(10))
        connect(a.Out, r.Answer)
        connect(r.Out, "Out")
        connect(r.Escalate, "Escalate")

    return flow


def _minutes_of(log: list[Any], start: int) -> list[tuple[str, int, int]]:
    return [(what, r, (tag - start) // MINUTE) for what, r, tag in log]


def test_a_limit_is_two_actions_on_two_ports(tmp_path: Path) -> None:
    # A request goes to the one who answers, and to the other port of the
    # reviewer ten minutes later. The first answer comes at 3 minutes and is
    # taken. The second is asked at 3 and answered at 23: its limit, at 10,
    # comes first, and the answer is late.
    for workers in WORKERS:
        log: list[Any] = []
        outputs = run(
            _limit_flow(log), out_dir=str(tmp_path), run_id=f"w{workers}", max_workers=workers
        )
        start = _journal(tmp_path / f"w{workers}")[0]["start"]

        assert outputs == {"Out": [1], "Escalate": [2]}, workers
        assert _minutes_of(log, start) == [
            ("answer", 1, 3),
            ("limit", 1, 10),
            ("limit", 2, 10),
            ("answer", 2, 23),
        ], workers


def test_the_one_who_answers_may_be_a_nested_workflow(tmp_path: Path) -> None:
    # What can still arrive from a nested workflow is read inside it.
    @workflow(inputs={"In": int}, outputs={"Out": int})
    def asked() -> None:
        a = Ask()
        connect("In", a.In)
        connect(a.Out, "Out")

    for workers in WORKERS:
        log: list[Any] = []
        outputs = run(
            _limit_flow(log, asked),
            out_dir=str(tmp_path),
            run_id=f"w{workers}",
            max_workers=workers,
        )
        assert outputs == {"Out": [1], "Escalate": [2]}, workers


def _sleeper(pause: float) -> Any:
    """A tool that takes *pause* seconds and writes what it was given."""
    code = (
        f"import sys, time; time.sleep({pause}); "
        "open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    return Sleeper


def _tool_review(log: list[Any], first: str = "take") -> Any:
    """A reviewer of one request: the answer of a tool, or its limit."""

    def take(self: Any, ctx: Any) -> Any:
        log.append(("answer", ctx.tag, time.monotonic()))
        if self._state:
            return None
        self._state = "answered"
        return "answered"

    def limit(self: Any, ctx: Any) -> Any:
        log.append(("limit", ctx.tag, time.monotonic()))
        if self._state:
            return None
        self._state = "late"
        return "late"

    if first == "take":

        @task
        class Review:
            _state: str = ""

            class Ports:
                Answer = Port[File](direction="in")
                Late = Port[File](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"Answer": 1}, produces={"Out": 1})
            def take(self, answer: Any, ctx: Any) -> Any:
                return take(self, ctx)

            @action(consumes={"Late": 1}, produces={"Out": 1})
            def limit(self, request: Any, ctx: Any) -> Any:
                return limit(self, ctx)

        return Review

    @task
    class ReviewLimitFirst:
        _state: str = ""

        class Ports:
            Answer = Port[File](direction="in")
            Late = Port[File](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"Late": 1}, produces={"Out": 1})
        def limit(self, request: Any, ctx: Any) -> Any:
            return limit(self, ctx)

        @action(consumes={"Answer": 1}, produces={"Out": 1})
        def take(self, answer: Any, ctx: Any) -> Any:
            return take(self, ctx)

    return ReviewLimitFirst


def _tool_flow(log: list[Any], pause: float, limit: float) -> Any:
    Sleeper, Review = _sleeper(pause), _tool_review(log)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str})
    def flow() -> None:
        t = Sleeper()
        r = Review()
        connect("In", t.In)
        connect("In", r.Late, after=seconds(limit))
        connect(t.Out, r.Answer)
        connect(r.Out, "Out")

    return flow


def _payload(tmp_path: Path) -> str:
    path = tmp_path / "payload.txt"
    path.write_text("payload")
    return str(path)


@pytest.mark.parametrize("clock", ["logical", "wall"])
def test_a_limit_on_a_tool_follows_the_time_the_tool_took(tmp_path: Path, clock: str) -> None:
    # Nobody knows how long a tool takes: its answer is tagged with the time
    # it took. A tool slower than the limit is late, a faster one is not,
    # on either clock and with one worker as with four (with one, the worker
    # is held by the tool, and the reviewer finds both tokens when it is
    # asked: the limit is the earlier, and goes first).
    for pause, limit, expected in ((0.6, 0.2, "late"), (0.1, 1.0, "answered")):
        for workers in WORKERS:
            log: list[Any] = []
            outputs = wall_run(
                _tool_flow(log, pause, limit),
                inputs={"In": _payload(tmp_path)},
                out_dir=str(tmp_path),
                run_id=f"{expected}{workers}",
                clock=clock,
                max_workers=workers,
            )
            assert outputs["Out"] == [expected], (pause, workers)
            assert [what for what, _tag, _at in log] == (
                ["limit", "answer"] if expected == "late" else ["answer", "limit"]
            ), (pause, workers)


def test_a_limit_fires_while_the_tool_still_runs(tmp_path: Path) -> None:
    # On the wall clock, with a worker to spare: the limit comes at 0.2 s
    # and the tool runs for 0.6 s. The reviewer does not wait for the tool
    # (what the tool will give is later than the time it has run already),
    # and it is asked again by itself when that time has passed the limit.
    log: list[Any] = []
    wall_run(
        _tool_flow(log, 0.6, 0.2),
        inputs={"In": _payload(tmp_path)},
        out_dir=str(tmp_path),
        run_id="r",
        max_workers=4,
    )
    (limit_at,) = [at for what, _tag, at in log if what == "limit"]
    (answer_at,) = [at for what, _tag, at in log if what == "answer"]
    assert answer_at - limit_at > 0.1


def test_a_tool_that_starts_late_still_answers_in_time(tmp_path: Path) -> None:
    # One worker, held for a second by an actor that has nothing to do with
    # the request: the limit (0.8 s) is released before the tool has even
    # started. But the tool takes a tenth of a second, and its answer is
    # tagged a tenth of a second after the request: it is in time. The
    # reviewer, asked first, waits for what the tool can still give, and the
    # choice is the one four workers make.
    @task
    class Unrelated:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def work(self) -> int:
            self._done = True
            time.sleep(1.0)
            return 1

    for workers in WORKERS:
        log: list[Any] = []
        Sleeper, Review = _sleeper(0.05), _tool_review(log, first="limit")

        @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str, "Other": int})
        def flow() -> None:
            u = Unrelated()
            r = Review()
            t = Sleeper()
            connect("In", t.In)
            connect("In", r.Late, after=seconds(0.8))
            connect(t.Out, r.Answer)
            connect(r.Out, "Out")
            connect(u.Out, "Other")

        outputs = wall_run(
            flow,
            inputs={"In": _payload(tmp_path)},
            out_dir=str(tmp_path),
            run_id=f"w{workers}",
            max_workers=workers,
        )
        assert outputs["Out"] == ["answered"], workers


# ── A digest and a debounce ───────────────────────────────────────────────


@task
class Digest:
    """Keeps what comes on Item, and gives the lot at each Flush."""

    _batch: Any = None

    class Ports:
        Item = Port[Any](direction="in")
        Flush = Port[Any](direction="in")
        Out = Port[Any](direction="out")

    @action(consumes={"Item": 1}, produces={})
    def add(self, item: Any) -> None:
        self._batch = [*(self._batch or []), item.index]

    @action(consumes={"Flush": 1}, produces={"Out": 1})
    def flush(self, tick: Any) -> Any:
        batch, self._batch = self._batch or [], []
        return batch


def test_a_digest_gives_what_came_before_each_flush(tmp_path: Path) -> None:
    # An item every twenty minutes and a flush every hour. The item of the
    # hour and the flush have the same time: `add` is declared first, so the
    # item is in the lot of that hour.
    @workflow(outputs={"Out": Any})
    def flat() -> None:
        i = Every20()
        h = Hourly()
        d = Digest()
        connect(i.Tick, d.Item)
        connect(h.Tick, d.Flush)
        connect(d.Out, "Out")

    @workflow(outputs={"Out": Any})
    def nested() -> None:
        n = flat()
        connect(n.Out, "Out")

    for name, flow in (("flat", flat), ("nested", nested)):
        for workers in WORKERS:
            outputs = run(
                flow,
                out_dir=str(tmp_path),
                run_id=f"{name}{workers}",
                until=hours(3.5),
                max_workers=workers,
            )
            assert outputs["Out"] == [[0, 1, 2], [3, 4, 5], [6, 7, 8]], (name, workers)


def test_a_debounce_is_a_token_that_comes_back_later(tmp_path: Path) -> None:
    # Each event arms a token that comes back five minutes later on another
    # port of the same actor. It gives the last event if none came since.
    # The cycle has a delay (the latency of the connection), and what the
    # actor's own firing causes is never waited for.
    @task
    class Events:
        """Events at 1, 2 and 3 minutes, then at 11 and 12."""

        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=minutes(1))
        @guard(lambda self: self._n < 3 or 3 < self._n < 6)
        def emit(self) -> int:
            self._n += 1
            return self._n

        @action(consumes={}, produces={}, delay=minutes(7))
        @guard(lambda self: self._n == 3)
        def gap(self) -> None:
            self._n += 1

    @task
    class Debounce:
        _seq: int = 0
        _last: Any = None

        class Ports:
            Event = Port[int](direction="in")
            Quiet = Port[int](direction="in")
            Arm = Port[int](direction="out")
            Out = Port[Any](direction="out")

        @action(consumes={"Event": 1}, produces={"Arm": 1})
        def event(self, value: int) -> int:
            self._seq += 1
            self._last = value
            return self._seq

        @action(consumes={"Quiet": 1}, produces={"Out": 1})
        def quiet(self, seq: int, ctx: Any) -> Any:
            return (self._last, ctx.tag) if seq == self._seq else None

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        e = Events()
        d = Debounce()
        connect(e.Out, d.Event)
        connect(d.Arm, d.Quiet, after=minutes(5))
        connect(d.Out, "Out")

    for workers in WORKERS:
        outputs = run(flow, out_dir=str(tmp_path), run_id=f"w{workers}", max_workers=workers)
        start = _journal(tmp_path / f"w{workers}")[0]["start"]
        # The third event at 3 minutes is given at 8; the last, at 12, at 17.
        assert [(value, (tag - start) // MINUTE) for value, tag in outputs["Out"]] == [
            (3, 8),
            (6, 17),
        ], workers


# ── The quiet instant ─────────────────────────────────────────────────────


@task
class Gate:
    """Holds a token it never lets through: something that could still give."""

    class Ports:
        In = Port[Any](direction="in")
        Out = Port[Any](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, x: False)
    def never(self, x: Any) -> Any:
        return x


def test_the_earliest_waiting_choice_goes_when_nothing_else_can_fire(tmp_path: Path) -> None:
    # `b` is declared first, and its port is fed by an actor that holds a
    # token of the same time: it could still give one, so `a` waits. Nothing
    # else can fire at that instant: `a` goes, before the clock moves to the
    # tick. The same inside a nested workflow, and in the body of a loop.
    order: list[Any] = []
    Chooser, One = _chooser(order, first="b"), _once(1)

    @workflow(outputs={"Out": str, "Ticks": Any})
    def top() -> None:
        one = One()
        two = One()
        g = Gate()
        c = Chooser()
        h = Hourly()
        connect(one.Out, c.A)
        connect(two.Out, g.In)
        connect(g.Out, c.B)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    @workflow(inputs={"A": Any, "G": Any}, outputs={"Out": str})
    def inside() -> None:
        g = Gate()
        c = Chooser()
        connect("A", c.A)
        connect("G", g.In)
        connect(g.Out, c.B)
        connect(c.Out, "Out")

    @workflow(outputs={"Out": str, "Ticks": Any})
    def nested() -> None:
        one = One()
        two = One()
        n = inside()
        h = Hourly()
        connect(one.Out, n.A)
        connect(two.Out, n.G)
        connect(n.Out, "Out")
        connect(h.Tick, "Ticks")

    Items = _once(["x", "y"])

    @workflow(outputs={"Out": str, "Ticks": Any})
    def in_a_loop() -> None:
        items = Items()
        two = One()
        g = Gate()
        h = Hourly()
        each = loop(None)
        with each:
            c = Chooser()
            connect(each.item, c.A)
            connect(g.Out, c.B)
            connect(c.Out, "Out")
        connect(items.Out, each.iter)
        connect(two.Out, g.In)
        connect(h.Tick, "Ticks")

    for name, flow, expected in (
        ("top", top, ["a"]),
        ("nested", nested, ["a"]),
        ("loop", in_a_loop, ["a", "a"]),
    ):
        for workers in WORKERS:
            order.clear()
            outputs = run(
                flow,
                out_dir=str(tmp_path),
                run_id=f"{name}{workers}",
                activations=1,
                max_workers=workers,
            )
            start = _journal(tmp_path / f"{name}{workers}")[0]["start"]
            assert outputs["Out"] == expected, (name, workers)
            # At the start of the run, not at the tick an hour later.
            assert all(tag == start for _name, _value, tag in order), (name, workers)


def test_a_source_that_has_nothing_more_is_not_waited_for(tmp_path: Path, monkeypatch: Any) -> None:
    # The port of `b` is fed by a source that never gives. Once it has had
    # nothing to fire it gives nothing until it fires again, and `a` does not
    # wait for the instant to be quiet: with that way out closed, it fires.
    monkeypatch.setattr(runner, "_waiting_choices", lambda *args, **kwargs: iter(()))
    order: list[Any] = []
    Chooser, One = _chooser(order, first="b"), _once(1)

    @task
    class Silent:
        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: False)
        def emit(self) -> Any:
            return 1

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        one = One()
        s = Silent()
        c = Chooser()
        h = Hourly()
        connect(one.Out, c.A)
        connect(s.Out, c.B)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    for workers in WORKERS:
        outputs = run(
            flow, out_dir=str(tmp_path), run_id=f"w{workers}", activations=1, max_workers=workers
        )
        assert outputs["Out"] == ["a"], workers


def test_what_its_own_firing_causes_is_not_waited_for(tmp_path: Path, monkeypatch: Any) -> None:
    # A loop with no delay through one actor that chooses: `again` is
    # declared first, and its token can only come from a firing of `start`.
    # That token cannot be before the firing that causes it, so `start` does
    # not wait (the way out of the quiet instant is closed here).
    monkeypatch.setattr(runner, "_waiting_choices", lambda *args, **kwargs: iter(()))

    @task
    class Count:
        class Ports:
            Seed = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")
            Done = Port[str](direction="out")

        @action(consumes={"Back": 1}, produces={"Out": 1, "Done": 1})
        def again(self, n: int) -> Any:
            return {"Out": n} if n > 0 else {"Done": "done"}

        @action(consumes={"Seed": 1}, produces={"Out": 1})
        def start(self, n: int) -> int:
            return n

    @task
    class Less:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def one_less(self, n: int) -> int:
            return n - 1

    Seed = _once(4)

    @workflow(outputs={"Done": str, "Ticks": Any})
    def flow() -> None:
        s = Seed()
        c = Count()
        w = Less()
        h = Hourly()
        connect(s.Out, c.Seed)
        connect(c.Out, w.In)
        connect(w.Out, c.Back)
        connect(c.Done, "Done")
        connect(h.Tick, "Ticks")

    for workers in WORKERS:
        outputs = run(
            flow, out_dir=str(tmp_path), run_id=f"w{workers}", activations=1, max_workers=workers
        )
        assert outputs["Done"] == ["done"], workers


def test_two_actors_that_choose_on_a_cycle_with_no_delay_go_on(tmp_path: Path) -> None:
    # Each waits on a port the other feeds, and nothing on the cycle takes
    # time. Neither is refused: when both wait at the same instant, the
    # first in the workflow goes.
    @task
    class Ping:
        class Ports:
            Seed = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")
            Done = Port[str](direction="out")

        @action(consumes={"Back": 1}, produces={"Out": 1, "Done": 1})
        def again(self, n: int) -> Any:
            return {"Out": n} if n > 0 else {"Done": "done"}

        @action(consumes={"Seed": 1}, produces={"Out": 1})
        def start(self, n: int) -> int:
            return n

    @task
    class Pong:
        class Ports:
            In = Port[int](direction="in")
            Stop = Port[Any](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"Stop": 1}, produces={"Out": 1})
        def halt(self, tick: Any) -> Any:
            return None

        @action(consumes={"In": 1}, produces={"Out": 1})
        def work(self, n: int) -> int:
            return n - 1

    Seed = _once(5)

    @workflow(outputs={"Done": str})
    def flow() -> None:
        s = Seed()
        a = Ping()
        b = Pong()
        h = Hourly()
        connect(s.Out, a.Seed)
        connect(a.Out, b.In)
        connect(b.Out, a.Back)
        connect(h.Tick, b.Stop)
        connect(a.Done, "Done")

    for workers in WORKERS:
        outputs = run(
            flow, out_dir=str(tmp_path), run_id=f"w{workers}", activations=2, max_workers=workers
        )
        assert outputs["Done"] == ["done"], workers


def test_a_token_that_comes_after_all_is_taken_at_the_clock_of_the_actor(tmp_path: Path) -> None:
    # The actor fired at 5 seconds. A token tagged 1 second comes after: it
    # is late, and it is taken at the clock of the actor, never before it.
    order: list[Any] = []
    plan = _plan(_two_ports(order))
    _put(plan, "A", "on time", 5 * SECOND)
    plan.clock.logical = plan.epoch + 9 * SECOND
    runner.execute_plan(plan, out_dir=tmp_path / "one")
    _put(plan, "B", "late", 1 * SECOND)

    runner.execute_plan(plan, out_dir=tmp_path / "two")

    assert [(name, (tag - plan.epoch) // SECOND) for name, _value, tag in order] == [
        ("a", 5),
        ("b", 5),
    ]


# ── A replay and a resumed run ────────────────────────────────────────────


def test_a_run_that_chose_by_time_is_replayed_as_it_went(tmp_path: Path) -> None:
    log: list[Any] = []
    flow = _limit_flow(log)
    expected = run(flow, out_dir=str(tmp_path), run_id="r", max_workers=4)
    trace = json.loads((tmp_path / "r" / "run.wf-queues.json").read_text())

    for step in range(len(trace["steps"]) + 1):
        again = run(
            flow,
            out_dir=str(tmp_path),
            run_id=f"at{step}",
            resume_from=str(tmp_path / "r"),
            at_step=step,
            max_workers=4,
        )
        assert again == expected, step


def test_a_run_that_failed_at_a_choice_resumes_to_the_same_end(tmp_path: Path) -> None:
    # The reviewer fails the first time it gives up. The run stops there,
    # with the token back on its port, and the run resumed chooses again.
    log: list[Any] = []
    fail = {"once": True}
    Requests = _requests(2)

    @task
    class Review:
        _answered: Any = None

        class Ports:
            Answer = Port[int](direction="in")
            Late = Port[int](direction="in")
            Out = Port[int](direction="out")
            Escalate = Port[int](direction="out")

        @action(consumes={"Answer": 1}, produces={"Out": 1})
        def take(self, r: int, ctx: Any) -> Any:
            log.append(("answer", r))
            self._answered = [*(self._answered or []), r]
            return r if r == 1 else None

        @action(consumes={"Late": 1}, produces={"Escalate": 1})
        def limit(self, r: int, ctx: Any) -> Any:
            if r in (self._answered or ()):
                return None
            if fail.pop("once", False):
                raise RuntimeError("no one to tell")
            log.append(("limit", r))
            return r

    @workflow(outputs={"Out": int, "Escalate": int})
    def flow() -> None:
        q = Requests()
        a = Ask()
        r = Review()
        connect(q.Out, a.In)
        connect(q.Out, r.Late, after=minutes(10))
        connect(a.Out, r.Answer)
        connect(r.Out, "Out")
        connect(r.Escalate, "Escalate")

    with pytest.raises(RuntimeError, match="no one to tell"):
        run(flow, out_dir=str(tmp_path), run_id="r")

    outputs = run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(tmp_path / "r"))

    assert outputs == {"Out": [1], "Escalate": [2]}
    assert log == [("answer", 1), ("limit", 2), ("answer", 2)]


# ── What the bound is read from ───────────────────────────────────────────


def test_the_floor_of_a_firing_under_way_is_never_past_its_end() -> None:
    # A measured firing: what it has taken so far, which only rises, and
    # the end once it is fixed.
    measured = FiringTime(1000, None, None)
    first = measured.floor()
    time.sleep(0.002)
    second = measured.floor()
    end = measured.fix_end()
    assert 1000 <= first < second <= end == measured.floor()

    # A declared delay: the smallest one its actor declares, until the end.
    declared = FiringTime(1000, 5000, 0)
    assert declared.floor(least=30) == 5030
    declared.take(7000)
    declared.delay = 100
    assert declared.floor(least=30) == 7030
    assert declared.fix_end() == 7100 == declared.floor(least=30)


def test_a_waiting_choice_on_a_tool_does_not_spin(tmp_path: Path, monkeypatch: Any) -> None:
    # While it waits for the time a tool has taken to pass its limit, the
    # reviewer is asked again when that is due, and not in a loop.
    asked = {"count": 0}
    choose = runner._choose_by_time

    def counted(*args: Any, **kwargs: Any) -> Any:
        asked["count"] += 1
        return choose(*args, **kwargs)

    monkeypatch.setattr(runner, "_choose_by_time", counted)
    log: list[Any] = []
    wall_run(
        _tool_flow(log, 0.5, 0.25),
        inputs={"In": _payload(tmp_path)},
        out_dir=str(tmp_path),
        run_id="r",
        max_workers=4,
    )
    assert [what for what, _tag, _at in log] == ["limit", "answer"]
    assert asked["count"] < 40


# ── What an independent review found, each held by a test ─────────────────


def test_a_limit_fires_while_a_tool_that_started_late_still_runs(tmp_path: Path) -> None:
    # The tool starts 0.3 s after its request, behind an action that takes
    # real time and no logical time. Its answer cannot be before the time the
    # tool has run, counted from the request: the limit (0.5 s) is certain
    # once the tool has run for 0.5 s, at 0.8 s of the run. Nothing happens
    # in the run at that moment: the reviewer is asked again by the clock.
    @task
    class Slow:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def work(self, request: Any) -> Any:
            time.sleep(0.3)
            return request

    log: list[Any] = []
    Sleeper, Review = _sleeper(0.9), _tool_review(log)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str})
    def flow() -> None:
        s = Slow()
        t = Sleeper()
        r = Review()
        connect("In", s.In)
        connect(s.Out, t.In)
        connect("In", r.Late, after=seconds(0.5))
        connect(t.Out, r.Answer)
        connect(r.Out, "Out")

    outputs = wall_run(
        flow, inputs={"In": _payload(tmp_path)}, out_dir=str(tmp_path), run_id="r", max_workers=4
    )

    assert outputs["Out"] == ["late"]
    assert [what for what, _tag, _at in log] == ["limit", "answer"]
    (limit_at,) = [at for what, _tag, at in log if what == "limit"]
    (answer_at,) = [at for what, _tag, at in log if what == "answer"]
    # About 0.45 s apart; they were 2 ms apart when the limit waited for the
    # tool to end.
    assert answer_at - limit_at > 0.2


def test_an_action_that_gives_nothing_does_not_use_up_the_quiet_instant(tmp_path: Path) -> None:
    # `poll` reads no port, passes its guard and gives nothing. Let go at the
    # quiet instant, the actor runs it first; the word of the scheduler must
    # still hold for `a`, or the clock moves on and the run ends with the
    # token of `a` on its port.
    @task
    class Polls:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1})
        def poll(self) -> Any:
            return None

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            return "b"

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            return "a"

    One = _once(1)

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        one = One()
        two = One()
        g = Gate()
        c = Polls()
        h = Hourly()
        connect(one.Out, c.A)
        connect(two.Out, g.In)
        connect(g.Out, c.B)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    for workers in WORKERS:
        outputs = run(
            flow, out_dir=str(tmp_path), run_id=f"w{workers}", activations=1, max_workers=workers
        )
        assert outputs["Out"] == ["a"], workers


def test_a_source_whose_action_ran_and_gave_nothing_is_still_waited_for(tmp_path: Path) -> None:
    # `poller` has no input and gives its token once the shared context says
    # so, which `opener` does after 0.3 s of real time and no logical time.
    # Until then its action runs and gives nothing. That is not an actor
    # whose guards left it nothing to fire: another firing changes what it
    # reads, so it is still waited for. Both tokens of the actor that
    # chooses have the time of the start, and `b` is declared first.
    @context(read=["runtime.*"], write=["runtime.open"])
    @task
    class Opener:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def open(self, x: Any, ctx: Any) -> Any:
            time.sleep(0.3)
            ctx.set("runtime.open", True)
            return x

    @context(read=["runtime.*"], write=[])
    @task
    class Poller:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def poll(self, ctx: Any) -> Any:
            if not ctx.get("runtime.open", False):
                return None
            self._done = True
            return "polled"

    for workers in WORKERS:
        order: list[Any] = []
        Chooser, One = _chooser(order, first="b"), _once(1)

        @workflow(outputs={"Out": str, "Opened": Any, "Ticks": Any})
        def flow() -> None:
            one = One()
            two = One()
            opener = Opener()
            poller = Poller()
            c = Chooser()
            h = Hourly()
            connect(one.Out, c.A)
            connect(two.Out, opener.In)
            connect(opener.Out, "Opened")
            connect(poller.Out, c.B)
            connect(c.Out, "Out")
            connect(h.Tick, "Ticks")

        outputs = run(
            flow, out_dir=str(tmp_path), run_id=f"w{workers}", activations=1, max_workers=workers
        )
        assert outputs["Out"] == ["b", "a"], workers


def test_an_agent_that_has_fired_its_once_is_not_waited_for(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # An agent with no input fires once. After that it gives nothing more,
    # and `a`, whose token comes a minute later, does not wait for the
    # instant to be quiet (that way out is closed here).
    monkeypatch.setattr(runner, "_waiting_choices", lambda *args, **kwargs: iter(()))

    @agent(prompt="say hello", transport="mock", mock_outputs={"Out": "hello"})
    class Greeter:
        class Ports:
            Out = Port[str](direction="out")

    @task
    class Later:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=minutes(1))
        @guard(lambda self: not self._done)
        def emit(self) -> int:
            self._done = True
            return 1

    for workers in WORKERS:
        order: list[Any] = []
        Chooser = _chooser(order, first="b")

        @workflow(outputs={"Out": str})
        def flow() -> None:
            g = Greeter()
            later = Later()
            c = Chooser()
            connect(g.Out, c.B)
            connect(later.Out, c.A)
            connect(c.Out, "Out")

        outputs = run(flow, out_dir=str(tmp_path), run_id=f"w{workers}", max_workers=workers)
        assert outputs["Out"] == ["b", "a"], workers


def test_actions_on_the_same_ports_keep_their_order_beside_another_port(tmp_path: Path) -> None:
    # As `test_actions_that_read_the_same_ports_fire_as_before`, in an actor
    # that has an action on another port as well. `single` would start
    # earlier than `pair`; between two actions that read the same ports the
    # first activated in their order fires, as it always did, and time
    # decides between them and `flush` only.
    @task
    class Pairs:
        class Ports:
            In = Port[int](direction="in")
            Flush = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 2}, produces={"Out": 1})
        def pair(self, x: int, y: int) -> Any:
            return ("pair", x, y)

        @action(consumes={"In": 1}, produces={"Out": 1})
        def single(self, x: int) -> Any:
            return ("single", x)

        @action(consumes={"Flush": 1}, produces={"Out": 1})
        def flush(self, x: Any) -> Any:
            return ("flush",)

    @workflow(inputs={"In": int, "Flush": Any}, outputs={"Out": Any})
    def flow() -> None:
        p = Pairs()
        connect("In", p.In)
        connect("Flush", p.Flush)
        connect(p.Out, "Out")

    for flush_at, expected in (
        (None, [("pair", 1, 2), ("single", 3)]),
        (2.5, [("pair", 1, 2), ("flush",), ("single", 3)]),
        (0.5, [("flush",), ("pair", 1, 2), ("single", 3)]),
    ):
        plan = _plan(flow)
        _put(plan, "In", 1, 1 * SECOND)
        _put(plan, "In", 2, 2 * SECOND)
        _put(plan, "In", 3, 3 * SECOND)
        if flush_at is not None:
            _put(plan, "Flush", "now", int(flush_at * SECOND))
        plan.clock.logical = plan.epoch + 5 * SECOND

        outputs = runner.execute_plan(plan, out_dir=tmp_path / str(flush_at))

        assert outputs["Out"] == expected, flush_at
        assert next(a for a in plan.actors if a.name == "p").chooses


def test_a_cycle_that_is_let_go_for_ever_meets_the_limit_of_steps(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # A loop with no delay that never ends, through an actor that waits at
    # each turn and is let go at the quiet instant, beside a timer on the
    # wall clock. The limit there is on the firings of one actor at one tag,
    # and a choice let go fires at the tag it waited with: the limit is met
    # after a few ticks, and not once the timer has given them all.
    monkeypatch.setattr(runner, "MAX_STEPS", 6)
    ticks: list[int] = []

    @timer(every=seconds(0.05))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Count:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1}, produces={})
        def count(self, tick: Tick) -> None:
            ticks.append(tick.index)

    @task
    class Round:
        class Ports:
            Other = Port[Any](direction="in")
            Seed = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"Other": 1}, produces={"Out": 1})
        def other(self, x: Any) -> Any:
            return None

        @action(consumes={"Seed": 1}, produces={"Out": 1})
        def start(self, n: int) -> int:
            return n

        @action(consumes={"Back": 1}, produces={"Out": 1})
        def again(self, n: int) -> int:
            return n + 1

    @task
    class Pass:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, n: int) -> int:
            return n

    One = _once(1)

    @workflow
    def flow() -> None:
        one = One()
        two = One()
        g = Gate()
        r = Round()
        p = Pass()
        f = Fast()
        n = Count()
        connect(one.Out, r.Seed)
        connect(r.Out, p.In)
        connect(p.Out, r.Back)
        connect(two.Out, g.In)
        connect(g.Out, r.Other)
        connect(f.Tick, n.In)

    with pytest.raises(RuntimeError, match="steps at one instant"):
        wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=120, max_workers=4)
    # A few ticks have gone by, and not the hundred and twenty of the run.
    assert 0 < len(ticks) < 60


@task
class Pass:
    """Hands a token on, after two milliseconds of real time and none of
    the run's: what it gives has the tag of what it took."""

    class Ports:
        In = Port[Any](direction="in")
        Out = Port[Any](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: Any) -> Any:
        time.sleep(0.002)
        return x


def _tie_through_a_chain(Chooser: Any, One: Any) -> Any:
    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        x1 = Pass()
        x2 = Pass()
        c = Chooser()
        h = Hourly()
        connect(s.Out, c.A)
        connect(s.Out, x1.In)
        connect(x1.Out, x2.In)
        connect(x2.Out, c.B)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_through_a_nested_workflow(Chooser: Any, One: Any) -> Any:
    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def innermost() -> None:
        x = Pass()
        connect("In", x.In)
        connect(x.Out, "Out")

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def inner() -> None:
        x0 = Pass()
        m = innermost()
        x2 = Pass()
        connect("In", x0.In)
        connect(x0.Out, m.In)
        connect(m.Out, x2.In)
        connect(x2.Out, "Out")

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        n = inner()
        c = Chooser()
        h = Hourly()
        connect(s.Out, c.A)
        connect(s.Out, n.In)
        connect(n.Out, c.B)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_through_an_if(Chooser: Any, One: Any) -> Any:
    Yes = _once(True)

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        y = Yes()
        p = Pass()
        c = Chooser()
        h = Hourly()
        cond = if_(None)
        with cond.then:
            x = Pass()
            connect(s.Out, x.In)
            connect(x.Out, c.B)
        connect(y.Out, p.In)
        connect(p.Out, cond.cond)
        connect(s.Out, c.A)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_through_the_end_of_a_loop(Chooser: Any, One: Any) -> Any:
    Items = _once(["x"])

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        items = Items()
        p = Pass()
        c = Chooser()
        h = Hourly()
        each = loop(None)
        with each:
            x = Pass()
            connect(each.item, x.In)
        connect(items.Out, p.In)
        connect(p.Out, each.iter)
        connect(each.out, c.B)
        connect(s.Out, c.A)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_through_a_join(Chooser: Any, One: Any) -> Any:
    @task
    class Join:
        class Ports:
            X = Port[Any](direction="in")
            Y = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"X": 1, "Y": 1}, produces={"Out": 1})
        def go(self, x: Any, y: Any) -> Any:
            time.sleep(0.002)
            return x

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        x = Pass()
        x2 = Pass()
        j = Join()
        c = Chooser()
        h = Hourly()
        connect(s.Out, j.X)
        connect(s.Out, x.In)
        connect(x.Out, x2.In)
        connect(x2.Out, j.Y)
        connect(j.Out, c.B)
        connect(s.Out, c.A)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_through_another_choice(Chooser: Any, One: Any) -> Any:
    First = _chooser([], first="b")

    @task
    class Silent:
        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: False)
        def emit(self) -> Any:
            return 1

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        q = Silent()
        p = Pass()
        c1 = First()
        p2 = Pass()
        c = Chooser()
        h = Hourly()
        connect(s.Out, p.In)
        connect(p.Out, c1.A)
        connect(q.Out, c1.B)
        connect(c1.Out, p2.In)
        connect(p2.Out, c.B)
        connect(s.Out, c.A)
        connect(c.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


def _tie_of_one_tick(Chooser: Any, One: Any) -> Any:
    @workflow(outputs={"Out": str})
    def flow() -> None:
        x1 = Pass()
        x2 = Pass()
        c = Chooser()
        h = Hourly()
        connect(h.Tick, c.A)
        connect(h.Tick, x1.In)
        connect(x1.Out, x2.In)
        connect(x2.Out, c.B)
        connect(c.Out, "Out")

    return flow


def _tie_into_a_nested_choice(Chooser: Any, One: Any) -> Any:
    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def inner() -> None:
        c = Chooser()
        connect("A", c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    @workflow(outputs={"Out": str, "Ticks": Any})
    def flow() -> None:
        s = One()
        x1 = Pass()
        x2 = Pass()
        n = inner()
        h = Hourly()
        connect(s.Out, n.A)
        connect(s.Out, x1.In)
        connect(x1.Out, x2.In)
        connect(x2.Out, n.B)
        connect(n.Out, "Out")
        connect(h.Tick, "Ticks")

    return flow


@pytest.mark.parametrize(
    "build",
    [
        _tie_through_a_chain,
        _tie_through_a_nested_workflow,
        _tie_through_an_if,
        _tie_through_the_end_of_a_loop,
        _tie_through_a_join,
        _tie_through_another_choice,
        _tie_of_one_tick,
        _tie_into_a_nested_choice,
    ],
    ids=lambda build: build.__name__.removeprefix("_tie_"),
)
def test_a_token_on_its_way_is_waited_for_whatever_it_goes_through(
    tmp_path: Path, build: Any
) -> None:
    # A token is on port A at once. One of the same tag reaches port B later
    # in real time: its path takes a few milliseconds and none of the run's
    # time. Two actions that would start together go in the order they are
    # declared, and `b` is declared first, so `b` fires first, with one
    # worker and with four. `a` first is an actor that fired while a token of
    # an action declared before it was still on its way: in a queue upstream,
    # in a firing under way, at the boundary of a nested workflow, or in an
    # if or a loop.
    for workers, repeats in ((1, 1), (4, 4)):
        for turn in range(repeats):
            order: list[Any] = []
            flow = build(_chooser(order, first="b"), _once(1))
            outputs = run(
                flow,
                out_dir=str(tmp_path),
                run_id=f"w{workers}t{turn}",
                activations=1,
                max_workers=workers,
            )
            assert outputs["Out"] == ["b", "a"], (workers, turn)


# ── What a choice must not wait for, and what it must not miss ────────────


def _held(pause: float) -> Any:
    """A task that hands a file on after *pause* seconds of real time and
    none of the run's: what comes after it starts late."""

    @task
    class Held:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def work(self, request: Any) -> Any:
            time.sleep(pause)
            return request

    return Held


def test_a_limit_inside_a_branch_fires_and_the_run_ends(tmp_path: Path) -> None:
    # The reviewer is in a workflow nested in the branch of an if, and the
    # tool it waits for is two workflows above it. The second request starts
    # late, so the limit is certain only once the tool has run for as long,
    # and the reviewer asks to be asked again then. When that time had come,
    # the workflow that holds the if said so in every pass and asked its own
    # actors again, a source among them that is always worth asking: it never
    # had a pass with nothing to do, never went into the branch, and the run
    # never ended.
    code = (
        "import sys, time; pause = float(open(sys.argv[2]).read()); time.sleep(pause); "
        "open(sys.argv[1], 'w').write(str(pause))"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    quick, slow = tmp_path / "quick.txt", tmp_path / "slow.txt"
    quick.write_text("0.05")
    slow.write_text("0.6")

    @task
    class Requests:
        _n: int = 0

        class Ports:
            Out = Port[File](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 2)
        def emit(self) -> str:
            self._n += 1
            return str(quick if self._n == 1 else slow)

    @task
    class Held:
        _n: int = 0

        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out")

        # The second request only, for real time and none of the run's.
        @action(consumes={"In": 1}, produces={"Out": 1})
        def work(self, request: Any) -> Any:
            self._n += 1
            if self._n == 2:
                time.sleep(0.4)
            return request

    @task
    class Review:
        class Ports:
            Answer = Port[File](direction="in")
            Late = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"Answer": 1}, produces={"Out": 1})
        def take(self, answer: Any) -> str:
            return "answer"

        @action(consumes={"Late": 1}, produces={"Out": 1})
        def limit(self, late: Any) -> str:
            return "limit"

    Yes, Late = _once(True), _once("late")

    @workflow(inputs={"Answer": File(ext=".txt")}, outputs={"Out": str})
    def reviewed() -> None:
        r = Review()
        late = Late()
        connect("Answer", r.Answer)
        connect(late.Out, r.Late, after=seconds(0.3))
        connect(r.Out, "Out")

    @workflow(inputs={"Answer": File(ext=".txt")}, outputs={"Out": str})
    def branched() -> None:
        y = Yes()
        cond = if_(None)
        with cond.then:
            n = reviewed()
            connect("Answer", n.Answer)
            connect(n.Out, "Out")
        connect(y.Out, cond.cond)

    @workflow(outputs={"Out": str})
    def flow() -> None:
        q = Requests()
        h = Held()
        t = Sleeper()
        w = branched()
        connect(q.Out, h.In)
        connect(h.Out, t.In)
        connect(t.Out, w.Answer)
        connect(w.Out, "Out")

    stop = threading.Event()
    watchdog = threading.Timer(20, stop.set)
    watchdog.start()
    try:
        outputs = wall_run(
            flow, out_dir=str(tmp_path / "out"), run_id="r", max_workers=4, stop=stop
        )
    finally:
        watchdog.cancel()

    # The run ended by itself, and the limit fired on its way.
    assert not stop.is_set()
    assert outputs["Out"].count("limit") == 1


def test_a_source_that_is_only_asked_does_not_hold_a_limit(tmp_path: Path) -> None:
    # An actor was shown as firing from the moment it was asked, before it
    # was known whether it had anything to fire. The source here has given
    # its one token, and its guard takes thirty milliseconds to say that it
    # has no other. The actor that chooses was asked in the same pass, when
    # the token on B was released: it read the source as a firing that could
    # still give a token on A, and waited. Nothing says when such an asking
    # is over, and `b` fired only when the tool beside them, which has
    # nothing to do with either, came to its end.
    fired: dict[str, float] = {}

    def no_more(self: Any) -> bool:
        if self._done:
            time.sleep(0.03)
        return not self._done

    @task
    class Source:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(no_more)
        def emit(self) -> Any:
            self._done = True
            return "data"

    @task
    class Chooser:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            fired["a"] = time.monotonic()
            return "a"

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            fired["b"] = time.monotonic()
            return "b"

    Sleeper = _sleeper(1.5)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str, "Other": File(ext=".txt")})
    def flow() -> None:
        s = Source()
        c = Chooser()
        t = Sleeper()
        connect(s.Out, c.A)
        connect("In", c.B, after=seconds(0.2))
        connect("In", t.In)
        connect(t.Out, "Other")
        connect(c.Out, "Out")

    outputs = wall_run(
        flow, inputs={"In": _payload(tmp_path)}, out_dir=str(tmp_path), run_id="r", max_workers=4
    )
    ended = time.monotonic()

    assert outputs["Out"] == ["a", "b"]
    # `b` fires 0.2 s into the run, and the tool runs for 1.5 s: more than a
    # second apart, where they were a few milliseconds apart.
    assert ended - fired["b"] > 0.4


def test_a_source_that_is_only_asked_does_not_change_the_order(tmp_path: Path) -> None:
    # The same on the logical clock, where it changed what the run gives.
    # `silent` never gives anything. `first` holds a token for `x` and fires
    # it once `silent` can give nothing for `y`; that token reaches `second`
    # with the tag of the one that waits there on B, and `a`, declared first,
    # goes first. Asked while `silent` was being asked, `first` waited for
    # it, and nobody asked it again: the run went quiet with both waiting,
    # `second` was let go, and `b` went first. With one worker nobody is
    # asked while another is, so one worker and four gave two orders.
    asking = threading.Event()
    together = {"on": False}

    def never(self: Any) -> bool:
        asking.set()
        time.sleep(0.03)
        asking.clear()
        return False

    def while_asked(self: Any, v: Any) -> bool:
        # With several workers: held until `silent` is being asked, so that
        # the reading that follows is made at that moment, and not by luck.
        if together["on"]:
            asking.wait(0.2)
        return True

    @task
    class Silent:
        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(never)
        def emit(self) -> Any:
            return 1

    @task
    class First:
        class Ports:
            X = Port[Any](direction="in")
            Y = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"Y": 1}, produces={"Out": 1})
        def y(self, v: Any) -> Any:
            return v

        @action(consumes={"X": 1}, produces={"Out": 1})
        @guard(while_asked)
        def x(self, v: Any) -> Any:
            return v

    One, Two = _once(1), _once(2)

    for workers, repeats in ((1, 1), (4, 2)):
        together["on"] = workers > 1
        for turn in range(repeats):
            Second = _chooser([], first="a")

            @workflow(outputs={"Out": str, "Ticks": Any})
            def flow() -> None:
                c2 = Second()
                one = One()
                silent = Silent()
                c1 = First()
                two = Two()
                h = Hourly()
                connect(one.Out, c1.X)
                connect(silent.Out, c1.Y)
                connect(c1.Out, c2.A)
                connect(two.Out, c2.B)
                connect(c2.Out, "Out")
                connect(h.Tick, "Ticks")

            outputs = run(
                flow,
                out_dir=str(tmp_path),
                run_id=f"w{workers}t{turn}",
                activations=1,
                max_workers=workers,
            )
            assert outputs["Out"] == ["a", "b"], (workers, turn)


def test_a_tool_that_carries_actions_is_seen_while_it_runs(tmp_path: Path) -> None:
    # A tool runs its command, whatever actions its class carries. Two of
    # them on two ports made it an actor that chooses, which shows its firing
    # only once it has chosen, and a tool never chooses: its token was out of
    # every queue with no firing to show for it. The reviewer read that
    # nothing could come any more and fired its limit while the tool ran,
    # before an answer tagged earlier.
    code = (
        "import sys, time; time.sleep(0.05); open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Hint = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def on_in(self, x: Any) -> Any:
            return x

        @action(consumes={"Hint": 1}, produces={"Out": 1})
        def on_hint(self, x: Any) -> Any:
            return x

    log: list[Any] = []
    Held, Review = _held(0.5), _tool_review(log)

    @workflow(inputs={"In": File(ext=".txt"), "Hint": File(ext=".txt")}, outputs={"Out": str})
    def flow() -> None:
        h = Held()
        t = Sleeper()
        r = Review()
        connect("In", h.In)
        connect(h.Out, t.In)
        connect("Hint", t.Hint)
        connect("In", r.Late, after=seconds(0.3))
        connect(t.Out, r.Answer)
        connect(r.Out, "Out")

    wall_run(
        flow,
        inputs={"In": _payload(tmp_path), "Hint": _payload(tmp_path)},
        out_dir=str(tmp_path),
        run_id="r",
        max_workers=4,
    )

    # The tool starts half a second late and takes a few hundredths: its
    # answer is tagged well before the limit (0.3 s) and is taken first, at
    # its own tag. Taken after the limit, it fired at the clock the limit
    # had left, and the two firings had one tag.
    assert sorted(what for what, _tag, _at in log) == ["answer", "limit"]
    (_first, first_tag, _), (_second, second_tag, _) = log
    assert first_tag < second_tag


def test_a_choice_that_is_level_with_a_tool_is_not_asked_in_a_loop(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # The reviewer is busy until 0.6 s, and the limit would start then. The
    # tool started half a second late: what it can still give is earlier
    # than 0.6 s until it has run for as long, at 1.1 s. For that half
    # second the answer and the limit would start together, at the clock of
    # the reviewer, and the answer is declared first: the reviewer waits. It
    # asked to be asked again once the time the tool has run would pass the
    # start it waits with, and counted what was left from its own clock,
    # where nothing is left: again at once, every half a millisecond.
    asked = {"count": 0}
    choose = runner._choose_by_time

    def counted(actor: Any, *args: Any, **kwargs: Any) -> Any:
        if actor.name == "r":
            asked["count"] += 1
        return choose(actor, *args, **kwargs)

    monkeypatch.setattr(runner, "_choose_by_time", counted)
    fired: list[str] = []

    @task
    class Review:
        class Ports:
            Kick = Port[File](direction="in")
            Answer = Port[File](direction="in")
            Late = Port[File](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"Kick": 1}, produces={"Out": 1}, delay=seconds(0.6))
        def warm(self, x: Any) -> str:
            fired.append("warm")
            return "warm"

        @action(consumes={"Answer": 1}, produces={"Out": 1})
        def take(self, answer: Any) -> str:
            fired.append("answer")
            return "answer"

        @action(consumes={"Late": 1}, produces={"Out": 1})
        def limit(self, request: Any) -> str:
            fired.append("limit")
            return "limit"

    Held, Sleeper = _held(0.5), _sleeper(0.9)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str})
    def flow() -> None:
        h = Held()
        t = Sleeper()
        r = Review()
        connect("In", h.In)
        connect(h.Out, t.In)
        connect("In", r.Kick)
        connect("In", r.Late, after=seconds(0.3))
        connect(t.Out, r.Answer)
        connect(r.Out, "Out")

    wall_run(
        flow, inputs={"In": _payload(tmp_path)}, out_dir=str(tmp_path), run_id="r", max_workers=4
    )

    assert fired == ["warm", "limit", "answer"]
    # A handful of times, where it was some four hundred.
    assert asked["count"] < 60


def test_a_long_line_of_actors_before_a_choice_is_read(tmp_path: Path, monkeypatch: Any) -> None:
    # What can still arrive is read by going upstream, a few calls an actor:
    # with some 260 actors in a line before it, the actor that chooses ended
    # the run with a RecursionError. Past a depth the answer is "not known",
    # and the actor waits for its token as it does behind a short line.
    @task
    class Hand:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            return x

    Chooser, One = _chooser([], first="b"), _once(1)

    @workflow(outputs={"Out": str})
    def flow() -> None:
        s = One()
        c = Chooser()
        connect(s.Out, c.A)
        previous = s.Out
        for _ in range(300):
            p = Hand()
            connect(previous, p.In)
            previous = p.Out
        connect(previous, c.B)
        connect(c.Out, "Out")

    # Where a class is declared is read from its file for every actor made
    # of it: once here, and not three hundred times.
    located = functools.cache(graph._definition_location)
    monkeypatch.setattr(graph, "_definition_location", located)

    plan = _plan(flow)
    outputs = runner.execute_plan(plan, out_dir=tmp_path, max_workers=1)

    # The token on B has the tag of the one on A, and `b` is declared first.
    assert outputs["Out"] == ["b", "a"]


def _slow_asking(monkeypatch: Any, pause: float) -> None:
    """Have an agent take *pause* seconds to copy the shared context, which
    it does before it looks at its inputs: a large context, made short."""
    view = runner._build_context_view

    def slow_view(plan: Any, actor: Any, policy: Any) -> Any:
        time.sleep(pause)
        return view(plan, actor, policy)

    monkeypatch.setattr(runner, "_build_context_view", slow_view)


def _slow_agent(monkeypatch: Any, pause: float, ended: list[float]) -> None:
    """Have the mock agent take *pause* seconds, and note when it ends."""
    import wfpy._invoke_runtime as invoke_runtime

    mock = invoke_runtime.invoke_mock_agent

    def slow_mock(*args: Any, **kwargs: Any) -> Any:
        time.sleep(pause)
        ended.append(time.monotonic())
        return mock(*args, **kwargs)

    monkeypatch.setattr(invoke_runtime, "invoke_mock_agent", slow_mock)


def test_an_agent_that_is_only_asked_does_not_hold_a_limit(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # The agent needs a token on both its ports and has one on X only: it
    # is asked, and answers that it has nothing to fire. While it was asked
    # it was shown as a firing under way, one that began at its clock (the
    # start of the run): the actor that chooses, asked in the same pass,
    # took the limit for too early by half a second, and asked to be asked
    # again that much later, when the two were asked together once more.
    # An agent is under way once it takes a token, and not before.
    _slow_asking(monkeypatch, 0.02)
    fired: dict[str, float] = {}

    @task
    class Never:
        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: False)
        def emit(self) -> Any:
            return None

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Both:
        class Ports:
            X = Port[Any](direction="in")
            Y = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @task
    class Chooser:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            fired["b"] = time.monotonic()
            return "b"

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            return "a"

    Sleeper = _sleeper(2.5)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str, "Other": File(ext=".txt")})
    def flow() -> None:
        n = Never()
        g = Both()
        c = Chooser()
        t = Sleeper()
        connect("In", c.B, after=seconds(0.5))
        connect("In", g.X, after=seconds(0.5))
        connect(n.Out, g.Y)
        connect(g.Out, c.A)
        connect("In", t.In)
        connect(t.Out, "Other")
        connect(c.Out, "Out")

    outputs = wall_run(
        flow, inputs={"In": _payload(tmp_path)}, out_dir=str(tmp_path), run_id="r", max_workers=4
    )
    ended = time.monotonic()

    assert outputs["Out"] == ["b"]
    # `b` fires half a second into the run and the tool runs for 2.5 s: two
    # seconds apart. Asked again half a second late, once, it is 1.5 s.
    assert ended - fired["b"] > 1.75


def test_an_agent_that_fires_out_of_its_budget_is_seen_while_it_runs(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # The agent has its input connected and fires without a token, out of
    # its budget: nothing it takes says that it is under way. Read by its
    # tokens alone it gives nothing once the budget is spent, and `a`, an
    # hour later than what the agent is about to give, fired before it. The
    # agent says that it is under way before it spends its budget.
    _slow_agent(monkeypatch, 0.4, [])

    @task
    class Eat:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            return None

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"}, fireable_without_input=1)
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @task
    class Nudge:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            # It ends while the agent is in its call, and has the actor
            # that chooses asked again then.
            time.sleep(0.15)
            return x

    @task
    class Sink:
        class Ports:
            In = Port[Any](direction="in")

        @action(consumes={"In": 1})
        def go(self, x: Any) -> None:
            return None

    @workflow(inputs={"Go": Any}, outputs={"Out": Any})
    def child() -> None:
        e = Eat()
        s = Say()
        connect("Go", e.In)
        connect(e.Out, s.In)
        connect(s.Out, "Out")

    One = _once("go")

    for index, workers in enumerate((4, 4, 1)):
        order: list[Any] = []
        Chooser = _chooser(order, first="a")

        @workflow(outputs={"Out": str})
        def flow() -> None:
            one = One()
            inner = child()
            n = Nudge()
            k = Sink()
            c = Chooser()
            connect(one.Out, inner.Go, after=hours(1))
            connect(one.Out, c.A, after=hours(1))
            connect(one.Out, n.In, after=hours(1))
            connect(n.Out, k.In)
            connect(inner.Out, c.B)
            connect(c.Out, "Out")

        outputs = run(flow, out_dir=str(tmp_path), run_id=f"r{index}", max_workers=workers)
        assert outputs["Out"] == ["b", "a"], workers


def test_a_choice_is_asked_again_when_an_agent_takes_its_token(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # The actor that chooses is asked while the agent, which has a token
    # 0.1 s earlier than its own, has not taken it yet (it copies the shared
    # context first): the agent may still give something earlier, and the
    # actor waits. Once the agent has taken its token its end rises with the
    # clock, and is past the token on A at once. No token moves to say so:
    # the take itself has the actor asked again, and `a` does not wait for
    # the second the agent takes.
    _slow_asking(monkeypatch, 0.2)
    agent_ended: list[float] = []
    _slow_agent(monkeypatch, 1.0, agent_ended)
    fired: dict[str, float] = {}

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @task
    class Chooser:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            return "b"

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            fired["a"] = time.monotonic()
            return "a"

    One = _once("go")

    @workflow(outputs={"Out": str})
    def flow() -> None:
        one = One()
        g = Say()
        c = Chooser()
        connect(one.Out, g.In, after=seconds(1.0))
        connect(one.Out, c.A, after=seconds(1.1))
        connect(g.Out, c.B)
        connect(c.Out, "Out")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", max_workers=4)

    assert outputs["Out"] == ["a", "b"]
    # `a` fires when the agent takes its token, a second before it ends.
    assert agent_ended[0] - fired["a"] > 0.6


def test_a_choice_in_a_running_nested_workflow_is_asked_again_from_outside(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # As the test before, with the actor that chooses in a nested workflow
    # that has a long firing in flight of its own: its scheduler is in its
    # wait, and hears nothing of the plan around it, where the agent is.
    # The agent's take was told to that plan and to those around it only,
    # and `a` fired when the long firing inside ended. It is told to every
    # plan of the run.
    _slow_asking(monkeypatch, 0.05)
    _slow_agent(monkeypatch, 1.0, [])
    fired: dict[str, float] = {}

    @timer(every=seconds(0.5))
    class Slow:
        class Ports:
            Tick = Port[Tick](direction="out")

    @timer(every=seconds(0.25))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @task
    class Busy:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1})
        def go(self, tick: Tick) -> None:
            if tick.index == 0:
                time.sleep(2.0)
                fired["busy"] = time.monotonic()

    @task
    class Chooser:
        class Ports:
            A = Port[Tick](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            return "b"

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, tick: Tick) -> str:
            fired[f"a{tick.index}"] = time.monotonic()
            return "a"

    @workflow(inputs={"B": str}, outputs={"Out": Any})
    def inner() -> None:
        t = Fast()
        busy = Busy()
        c = Chooser()
        connect(t.Tick, c.A)
        connect(t.Tick, busy.In)
        connect("B", c.B)
        connect(c.Out, "Out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = Slow()
        s = Say()
        w = inner()
        connect(t.Tick, s.In)
        connect(s.Out, w.B)
        connect(w.Out, "Out")

    # Three ticks: the fast one at 0.25 s, then one of each at 0.5 s.
    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=3, max_workers=4)

    assert outputs["Out"] == ["a", "a", "b"]
    # The second `a` fires as the agent takes its tick, at about 0.55 s, and
    # the long firing inside ends at 2.25 s.
    assert fired["busy"] - fired["a1"] > 1.0


def test_an_actor_is_not_under_way_for_being_asked(tmp_path: Path) -> None:
    # A firing is shown on its actor as soon as the actor is asked, and is
    # under way only once it takes a token, or says itself that it fires
    # with none. One that is merely asked may answer that it has nothing to
    # fire, and read as under way meanwhile it is a firing that began at its
    # actor's clock: a tool or a design with no input, asked again at every
    # step of the run after it has fired its once, was read so.
    @tool(cmd=sys.executable, args=["-c", "pass", "{out.Out}"])
    class Alone:
        class Ports:
            Out = Port[File](direction="out", ext=".txt")

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    Chooser = _chooser([])

    @workflow(inputs={"In": Any}, outputs={"Out": str})
    def flow() -> None:
        t = Alone()
        s = Say()
        c = Chooser()
        connect("In", s.In)
        connect(t.Out, c.A)
        connect(s.Out, c.B)
        connect(c.Out, "Out")

    plan = _plan(flow)
    assert plan.clock.choosing
    for name in ("t", "s"):
        actor = next(a for a in plan.actors if a.name == name)
        with runner._atomic_firing(actor, plan):
            assert actor.firing is not None
            assert not actor.firing.under_way, name
            if name == "t":
                # Where a tool with no input is certain to fire.
                plan.fires_with_no_token()
                assert actor.firing.under_way
        assert actor.firing is None


@pytest.mark.parametrize("workers", WORKERS)
def test_a_firing_is_never_read_under_way_from_before_its_token(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    # A firing is under way from its first take, and its start rises by the
    # token it takes before it says so (`_taking`, with the queue held). The
    # take is logged once the queue is let go (`_log_taken`), and the start
    # rises there too; raised there only, a choice that read the run between
    # the two found the firing under way from its actor's clock, and an end
    # earlier than the one it can have. The take is held between the two
    # here, and the bound of the firing is read from another thread, as a
    # choice reads it: under the lock of the choice, with nothing moving.
    plans: dict[str, tuple[Any, Any]] = {}
    step_actor = runner._step_actor

    def noting(actor: Any, plan: Any, *args: Any, **kwargs: Any) -> Any:
        plans.setdefault(actor.name, (actor, plan))
        return step_actor(actor, plan, *args, **kwargs)

    taken = threading.Event()
    read = threading.Event()
    readings: list[Any] = []
    log_taken = runner._log_taken

    def holding(queue: Any, values: list[Any], tags: list[Any]) -> None:
        if queue.to_actor == "p" and not taken.is_set():
            _producer, plan = plans["p"]
            at = runner._token_tag(plan, queue, tags[0]) - runner._plan_epoch(plan)
            readings.append(("taken", at))
            taken.set()
            if not read.wait(timeout=10):
                readings.append("never read")
        log_taken(queue, values, tags)

    def reader() -> None:
        if not taken.wait(timeout=10):
            readings.append("never taken")
            return
        try:
            producer, plan = plans["p"]
            chooser = next(a for a in plan.actors if a.name == "c")
            with plan.clock.choice_lock:
                activity = plan.clock.activity
                bound = runner._actor_bound(plan, producer, "Out", runner._Look(chooser))
                still = plan.clock.activity == activity
            readings.append((producer.firing.under_way, bound - runner._plan_epoch(plan), still))
        finally:
            read.set()

    monkeypatch.setattr(runner, "_step_actor", noting)
    monkeypatch.setattr(runner, "_log_taken", holding)

    @task
    class Slow:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=hours(1))
        def go(self, x: Any) -> Any:
            return x

    order: list[Any] = []
    Chooser = _chooser(order)

    @workflow(inputs={"In": Any, "Other": Any}, outputs={"Out": str})
    def flow() -> None:
        p = Slow()
        c = Chooser()
        connect("In", p.In, after=hours(1))
        connect(p.Out, c.A)
        connect("Other", c.B)
        connect(c.Out, "Out")

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    outputs = run(
        flow,
        inputs={"In": 1, "Other": 2},
        out_dir=str(tmp_path),
        run_id="r",
        max_workers=workers,
    )
    thread.join(timeout=10)

    hour = 60 * MINUTE
    # The token is the one of the run's input, an hour late on its way.
    assert readings[0] == ("taken", hour)
    # Under way from that hour, and its end an hour after: never from the
    # start of the run, its clock.
    assert readings[1:] == [(True, 2 * hour, True)]
    assert outputs["Out"] == ["b", "a"]


def test_only_the_actors_that_choose_are_asked_again_for_a_take(tmp_path: Path) -> None:
    # What `_ask_choices_again` says goes to every plan of the run, and is
    # not progress: said as progress, each token a tool took had every
    # waiting actor of every running workflow asked again, and a run with
    # six workflows beside a line of tools took four times as long. Only an
    # actor that chooses, or a nested workflow that holds one, is asked
    # again for it.
    @task
    class Pass:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            return x

    Chooser = _chooser([])

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def choosing() -> None:
        c = Chooser()
        connect("A", c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def plain() -> None:
        p = Pass()
        connect("In", p.In)
        connect(p.Out, "Out")

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str, "Other": Any})
    def flow() -> None:
        w = choosing()
        q = plain()
        p = Pass()
        connect("A", w.A)
        connect("B", p.In)
        connect(p.Out, w.B)
        connect("A", q.In)
        connect(w.Out, "Out")
        connect(q.Out, "Other")

    plan = _plan(flow)
    actors = {a.name: a for a in plan.actors}
    assert {name: a.holds_chooser for name, a in actors.items()} == {
        "w": True,
        "q": False,
        "p": False,
    }
    inner, beside = actors["w"].sub_plan, actors["q"].sub_plan
    assert [a.holds_chooser for a in inner.actors] == [True]

    # Said from the workflow beside the one that holds the actor.
    runner._ask_choices_again(beside)

    for each in (plan, inner, beside):
        assert each._scheduler_choices_seq == 1
        assert each._scheduler_progress_seq == 0


def test_the_last_counted_tick_is_said_to_the_actors_that_choose(tmp_path: Path) -> None:
    # With `activations` the tick that spends the count ends the ticks of
    # every timer of the run, in every plan: what an actor that chooses read
    # of a timer elsewhere ("its next tick may still come") is no longer
    # so, and no token says it in that actor's plan. The timer that gave
    # the tick says it, once.
    Chooser = _chooser([])

    @workflow(inputs={"B": Any}, outputs={"Out": str})
    def flow() -> None:
        t = Hourly()
        c = Chooser()
        connect(t.Tick, c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    plan = _plan(flow)
    plan.clock.activations = 2
    runner._check_timers(plan)
    timer_actor = next(a for a in plan.actors if a.name == "t")

    plan.clock.logical = plan.epoch + 3 * 3600 * SECOND
    assert runner._step_timer(timer_actor, plan)
    assert plan._scheduler_choices_seq == 0

    assert runner._step_timer(timer_actor, plan)
    assert plan.clock.activations == 0
    assert plan._scheduler_choices_seq == 1

    assert not runner._step_timer(timer_actor, plan)
    assert plan._scheduler_choices_seq == 1


def test_the_last_counted_tick_given_again_is_said_too(tmp_path: Path) -> None:
    # A replay gives the ticks of the run it replays from the journal, and
    # each counts against `activations` as it did. The one that spends the
    # count ends the ticks of every timer as the live one does, and it was
    # not said: an actor that chooses in another plan waited with what it
    # had read until something else in its plan moved.
    Chooser = _chooser([])

    @workflow(inputs={"B": Any}, outputs={"Out": str})
    def flow() -> None:
        t = Hourly()
        c = Chooser()
        connect(t.Tick, c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    run(flow, inputs={"B": "y"}, out_dir=str(tmp_path), run_id="r", activations=2)
    header, entries = _journal(tmp_path / "r")
    ticks = [entry for entry in entries if entry["actor"] == "t"]
    assert len(ticks) == 2

    # The plan of a replay: the start of the run it replays, and a clock
    # that has passed its two ticks.
    plan = _plan(flow)
    plan.epoch = header["start"]
    plan.clock.logical = plan.epoch + 3 * 3600 * SECOND
    plan.clock.activations = 2
    runner._check_timers(plan)
    plan.journal = _journal_runtime.Journal(tmp_path / "again.jsonl")
    try:
        plan.journal.load_replay(ticks)
        timer_actor = next(a for a in plan.actors if a.name == "t")

        assert runner._step_actor(timer_actor, plan, tmp_path, False)
        assert timer_actor.replayed
        assert plan.clock.activations == 1
        assert plan._scheduler_choices_seq == 0

        assert runner._step_actor(timer_actor, plan, tmp_path, False)
        assert timer_actor.replayed
        assert plan.clock.activations == 0
        assert plan._scheduler_choices_seq == 1
    finally:
        plan.journal.close()


def test_the_end_of_a_firing_that_a_choice_read_is_said(tmp_path: Path) -> None:
    # An actor that chooses reads what another can still give it, and waits.
    # That actor then fires and gives nothing (a filter that drops its
    # token): what was read is no longer so, and no token says it. In the
    # same plan the firing is progress. In another plan nothing was said,
    # and the choice waited until a firing in flight beside it ended. The
    # actor that was read is marked, and the end of its firing is said.
    @task
    class Drop:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> None:
            return None

    order: list[Any] = []
    Chooser = _chooser(order)

    @workflow(inputs={"A": Any, "B": Any}, outputs={"Out": str})
    def flow() -> None:
        d = Drop()
        c = Chooser()
        connect("A", d.In)
        connect(d.Out, c.A)
        connect("B", c.B)
        connect(c.Out, "Out")

    plan = _plan(flow)
    plan.clock.logical = plan.epoch + 60 * SECOND
    plan.work_dir = str(tmp_path)
    _put(plan, "A", "x", 10 * SECOND)
    _put(plan, "B", "y", 10 * SECOND)
    drop = next(a for a in plan.actors if a.name == "d")
    chooser = next(a for a in plan.actors if a.name == "c")

    # A tie at 10 s that `a` wins, and its token can still come: it waits.
    assert not drop.watched
    assert not runner._step_actor(chooser, plan, tmp_path, False)
    assert chooser.choice is not None
    assert drop.watched

    said = plan._scheduler_choices_seq
    assert runner._step_actor(drop, plan, tmp_path, False)
    assert plan._scheduler_choices_seq == said + 1
    assert not drop.watched

    # Said once: a firing nothing read says nothing.
    _put(plan, "A", "x", 20 * SECOND)
    assert runner._step_actor(drop, plan, tmp_path, False)
    assert plan._scheduler_choices_seq == said + 1

    assert runner._step_actor(chooser, plan, tmp_path, False)
    assert [name for name, _value, _tag in order] == ["b"]


@pytest.mark.parametrize("nested", ["the filter", "the choice"])
def test_a_token_dropped_in_another_workflow_lets_the_choice_go(
    tmp_path: Path, nested: str
) -> None:
    # The same on the wall clock, with the filter and the actor that chooses
    # in two workflows, and a long firing in flight beside the actor: `b`
    # fired when that firing ended, a second and a half late.
    fired: dict[str, float] = {}

    @timer(every=seconds(0.3))
    class Every:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Drop:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> None:
            time.sleep(0.1)
            return None

    @task
    class Busy:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1})
        def go(self, tick: Tick) -> None:
            if tick.index == 0:
                time.sleep(1.5)
                fired["busy"] = time.monotonic()

    @task
    class Chooser:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"A": 1}, produces={"Out": 1})
        def a(self, x: Any) -> str:
            return "a"

        @action(consumes={"B": 1}, produces={"Out": 1})
        def b(self, x: Any) -> str:
            fired["b"] = time.monotonic()
            return "b"

    if nested == "the filter":

        @workflow(outputs={"A": Any})
        def inner() -> None:
            t = Every()
            d = Drop()
            busy = Busy()
            connect(t.Tick, d.In)
            connect(t.Tick, busy.In)
            connect(d.Out, "A")

        @workflow(outputs={"Out": Any})
        def flow() -> None:
            t = Every()
            w = inner()
            c = Chooser()
            connect(w.A, c.A)
            connect(t.Tick, c.B)
            connect(c.Out, "Out")

    else:

        @workflow(inputs={"A": Any}, outputs={"Out": Any})
        def inner() -> None:
            t = Every()
            busy = Busy()
            c = Chooser()
            connect("A", c.A)
            connect(t.Tick, c.B)
            connect(t.Tick, busy.In)
            connect(c.Out, "Out")

        @workflow(outputs={"Out": Any})
        def flow() -> None:
            t = Every()
            d = Drop()
            w = inner()
            connect(t.Tick, d.In)
            connect(d.Out, w.A)
            connect(w.Out, "Out")

    # One tick of each timer, both at 0.3 s: a tie that `a` wins while the
    # token of the filter can still come.
    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=2, max_workers=4)

    assert outputs["Out"] == ["b"]
    # `b` fires as the filter ends, at about 0.4 s; the long firing beside
    # the actor ends at 1.8 s.
    assert fired["busy"] - fired["b"] > 0.7


# ── What no review had covered: a replay under a count, a stop, a nested tick ──


def _ticks_and_a_chain(order: list[Any]) -> Any:
    """Two timers into the two ports of an actor that chooses, one of them
    through a task that takes three minutes."""
    Chooser = _chooser(order)

    @timer(every=minutes(5))
    class Five:
        class Ports:
            Tick = Port[Tick](direction="out")

    @timer(every=minutes(7))
    class Seven:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Slow:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=minutes(3))
        def go(self, tick: Tick) -> int:
            return tick.index

    @task
    class Index:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> int:
            return tick.index

    @workflow(outputs={"Out": str})
    def flow() -> None:
        five = Five()
        seven = Seven()
        slow = Slow()
        index = Index()
        c = Chooser()
        connect(five.Tick, slow.In)
        connect(seven.Tick, index.In)
        connect(slow.Out, c.A)
        connect(index.Out, c.B)
        connect(c.Out, "Out")

    return flow


@pytest.mark.parametrize("workers", WORKERS)
def test_a_run_bounded_by_a_count_of_ticks_is_replayed_as_it_chose(
    tmp_path: Path, workers: int
) -> None:
    # A replay of a run with `activations`: a tick given again counts
    # against the count as it did, the last one ends the ticks of every
    # timer as it did, and the actor that chooses meets the same tokens
    # with the same tags, at whichever step the replay hands over.
    order: list[Any] = []
    flow = _ticks_and_a_chain(order)
    expected = run(flow, out_dir=str(tmp_path), run_id="r", activations=9, max_workers=workers)
    # Ticks at 5, 7, 10, 14, 15, 20, 21, 25 and 28 minutes; `a` has those of
    # the first timer three minutes later.
    start = _journal(tmp_path / "r")[0]["start"]
    went = [(name, value, (tag - start) // (60 * SECOND)) for name, value, tag in order]
    assert went == [
        ("b", 0, 7),
        ("a", 0, 8),
        ("a", 1, 13),
        ("b", 1, 14),
        ("a", 2, 18),
        ("b", 2, 21),
        ("a", 3, 23),
        ("a", 4, 28),
        ("b", 3, 28),
    ]
    assert expected["Out"] == [name for name, _value, _minute in went]

    # Taken up again at one step in three (each replay builds the graph of
    # this file again, which is most of what a run here costs), the first
    # and the last among them.
    trace = json.loads((tmp_path / "r" / "run.wf-queues.json").read_text())
    last = len(trace["steps"])
    for step in sorted({*range(0, last + 1, 3), last}):
        del order[:]
        again = run(
            flow,
            out_dir=str(tmp_path),
            run_id=f"at{step}",
            resume_from=str(tmp_path / "r"),
            at_step=step,
            max_workers=workers,
        )
        assert again == expected, step
        # What the replay left to fire live chose as the first run did.
        live = [(name, value, (tag - start) // (60 * SECOND)) for name, value, tag in order]
        assert live == went[len(went) - len(live) :], step


def test_a_run_stopped_while_a_choice_waits_is_resumed_to_the_same_choice(
    tmp_path: Path,
) -> None:
    # Two workers, both held for a second by actors that have nothing to do
    # with the request. The limit (0.8 s) is released before the tool has
    # started; the tool then runs for 1.2 s, and the reviewer waits for what
    # it can still give, until the time it has run passes the limit (1.8 s).
    # The run is asked to stop at 1.4 s, while the reviewer waits. The tool
    # ends, as a firing in flight does in a run that stops, and nothing new
    # starts: the reviewer is left with its limit and with the answer, and
    # has chosen nothing. What it waited with is not in the checkpoint. The
    # resumed run chooses by the tags, as the run that was never stopped
    # did: the limit, then the answer that came late.
    def build(log: list[Any], stop: threading.Event | None = None) -> Any:
        Sleeper, Review = _sleeper(1.2), _tool_review(log, first="limit")

        @task
        class Unrelated:
            _done: bool = False

            class Ports:
                Out = Port[int](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: not self._done)
            def work(self) -> int:
                self._done = True
                time.sleep(1.0)
                if stop is not None:
                    # Counted from the run itself, whatever it took to start.
                    threading.Timer(0.4, stop.set).start()
                return 1

        @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str, "Other": int})
        def flow() -> None:
            u = Unrelated()
            v = Unrelated()
            r = Review()
            t = Sleeper()
            connect("In", t.In)
            connect("In", r.Late, after=seconds(0.8))
            connect(t.Out, r.Answer)
            connect(r.Out, "Out")
            connect(u.Out, "Other")
            connect(v.Out, "Other")

        return flow

    whole: list[Any] = []
    outputs = wall_run(
        build(whole),
        inputs={"In": _payload(tmp_path)},
        out_dir=str(tmp_path),
        run_id="whole",
        max_workers=2,
    )
    assert outputs["Out"] == ["late"]
    assert [what for what, _tag, _at in whole] == ["limit", "answer"]
    # The limit went while the tool still ran.
    assert whole[1][2] - whole[0][2] > 0.15

    log: list[Any] = []
    stop = threading.Event()
    flow = build(log, stop)
    with pytest.raises(RunStopped):
        wall_run(
            flow,
            inputs={"In": _payload(tmp_path)},
            out_dir=str(tmp_path),
            run_id="first",
            max_workers=2,
            stop=stop,
        )
    # Nothing was chosen, and both tokens are on the reviewer's ports.
    assert log == []
    checkpoint = json.loads((tmp_path / "first" / "run.wf-checkpoint.json").read_text())
    waiting = {q["id"].split("-->")[-1]: len(q["tokens"]) for q in checkpoint["plan"]["queues"]}
    assert (waiting["t.In"], waiting["r.Late"], waiting["r.Answer"]) == (0, 1, 1)

    outputs = wall_run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        max_workers=2,
    )
    assert outputs["Out"] == ["late"]
    assert [what for what, _tag, _at in log] == ["limit", "answer"]
    # The tags are those of the run that was never stopped, each counted
    # from its own request: the limit at 0.8 s, the answer when the tool
    # had run.
    for (_what, tag, _at), (_same, other, _then) in zip(
        _since_request(tmp_path / "first", log), _since_request(tmp_path / "whole", whole)
    ):
        assert abs(tag - other) < 0.3


def _since_request(run_dir: Path, log: list[Any]) -> list[tuple[str, float, float]]:
    """Each firing of the reviewer with its tag, in seconds since the start
    of the run that took the request."""
    start = _journal(run_dir)[0]["start"]
    return [(what, (tag - start) / SECOND, at) for what, tag, at in log]


@pytest.mark.parametrize("workers", WORKERS)
@pytest.mark.parametrize("nested", ["the last tick", "the choice"])
def test_the_last_counted_tick_of_another_workflow_lets_a_choice_go_on_the_logical_clock(
    tmp_path: Path, workers: int, nested: str
) -> None:
    # The tie of `test_a_token_dropped_in_another_workflow_lets_the_choice_go`
    # on the logical clock, where no time passes by itself: the last tick of
    # the run is given in one workflow, the actor that waited for it is in
    # another, and `b` goes once nothing more can come on A.
    order: list[Any] = []
    Chooser = _chooser(order)

    @timer(every=minutes(5))
    class Every:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Drop:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> None:
            return None

    if nested == "the last tick":

        @workflow(outputs={"A": Any})
        def inner() -> None:
            t = Every()
            d = Drop()
            connect(t.Tick, d.In)
            connect(d.Out, "A")

        @workflow(outputs={"Out": Any})
        def flow() -> None:
            t = Every()
            w = inner()
            c = Chooser()
            connect(w.A, c.A)
            connect(t.Tick, c.B)
            connect(c.Out, "Out")

    else:

        @workflow(inputs={"A": Any}, outputs={"Out": Any})
        def inner() -> None:
            t = Every()
            c = Chooser()
            connect("A", c.A)
            connect(t.Tick, c.B)
            connect(c.Out, "Out")

        @workflow(outputs={"Out": Any})
        def flow() -> None:
            t = Every()
            d = Drop()
            w = inner()
            connect(t.Tick, d.In)
            connect(d.Out, w.A)
            connect(w.Out, "Out")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", activations=2, max_workers=workers)
    assert outputs["Out"] == ["b"]
    start = _journal(tmp_path / "r")[0]["start"]
    assert [(name, (tag - start) // (60 * SECOND)) for name, _value, tag in order] == [("b", 5)]
