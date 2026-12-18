"""Time on tokens, phase 2: the run that waits (docs/proposals/timed-tokens.md).

A run has a clock. A token whose tag is later is held, and an actor whose last
firing has not ended is busy: a ``delay`` or an ``after`` is a wait. On the
wall clock the run waits for real; on the logical clock it jumps to the next
tag when nothing can fire. A timer emits a tick at each of its tags, an
``At`` says when a produced token is released, and a run that goes idle writes
its checkpoint first. What these check is that rule on both clocks, where it
meets a nested workflow, a loop and an if (only the top scheduler moves time),
and that a run stopped or killed while it waits resumes without losing a tick.
"""

from __future__ import annotations

import json
import re
import signal
import subprocess
import sys
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

import wfpy.runner as runner
from wfpy import (
    At,
    File,
    Port,
    RunStopped,
    Tick,
    _time_runtime,
    action,
    connect,
    days,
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
from wfpy._time_runtime import RunClock, parse_until, tag_of, time_of, timer_spec

SECOND = 1_000_000
HOUR = 3600 * SECOND


def run(*args: Any, **kwargs: Any) -> Any:
    """A run on the logical clock: an hour takes no time here."""
    kwargs.setdefault("clock", "logical")
    return wall_run(*args, **kwargs)


def _journal(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = (run_dir / "run.wf-journal.jsonl").read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    return lines[0]["header"], lines[1:]


def _hours(start: int, tag: int) -> float:
    return round((tag - start) / HOUR, 4)


@timer(every=hours(1))
class Hourly:
    class Ports:
        Tick = Port[Tick](direction="out")


def _note(seen: list[Any], delay: timedelta | None = None) -> Any:
    """A task that notes what it takes and the tag it fires at, and passes it on."""

    @task
    class Note:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=delay)
        def go(self, x: Any, ctx: Any) -> Any:
            seen.append((x.index if isinstance(x, Tick) else x, ctx.tag))
            return x

    return Note


def _ticking(seen: list[Any], clock: Any = Hourly) -> Any:
    Note = _note(seen)

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = clock()
        n = Note()
        connect(t.Tick, n.In)
        connect(n.Out, "Out")

    return flow


# ── A timer ───────────────────────────────────────────────────────────────


def test_a_timer_ticks_every_period_from_the_start_of_the_run(tmp_path: Path) -> None:
    seen: list[Any] = []
    outputs = run(_ticking(seen), out_dir=str(tmp_path), run_id="r", activations=3)
    start = _journal(tmp_path / "r")[0]["start"]

    # The first tick is one period after the start; each carries its number
    # and the time it stands for.
    assert [(index, _hours(start, tag)) for index, tag in seen] == [(0, 1.0), (1, 2.0), (2, 3.0)]
    ticks = outputs["Out"]
    assert [tick.index for tick in ticks] == [0, 1, 2]
    assert [tick.tag for tick in ticks] == [start + (n + 1) * HOUR for n in range(3)]
    assert ticks[0].time == time_of(start + HOUR) and ticks[0].time.tzinfo is not None


def test_a_time_of_day_follows_the_clocks_of_its_time_zone() -> None:
    # A period of 24 hours drifts by an hour when the clocks change; a time of
    # day does not. Europe/Zurich went from +01:00 to +02:00 on 29 March 2026.
    spec = timer_spec(at="07:00", every=None, tz="Europe/Zurich", what="@timer")
    epoch = tag_of(datetime(2026, 3, 27, 9, 0, tzinfo=timezone.utc))
    ticks = [Tick(spec.tag(epoch, n), n, spec.tz).time.isoformat() for n in range(3)]
    assert ticks == [
        "2026-03-28T07:00:00+01:00",
        "2026-03-29T07:00:00+02:00",
        "2026-03-30T07:00:00+02:00",
    ]
    # A run that starts before 07:00 ticks the same day; at 07:00 sharp, then.
    early = tag_of(datetime(2026, 6, 1, 4, 0, tzinfo=timezone.utc))  # 06:00 in Zurich
    assert Tick(spec.tag(early, 0), 0, spec.tz).time.isoformat() == "2026-06-01T07:00:00+02:00"
    sharp = tag_of(datetime(2026, 6, 1, 5, 0, tzinfo=timezone.utc))
    assert spec.tag(sharp, 0) == sharp


def test_a_daily_workflow_passes_a_month_in_seconds(tmp_path: Path) -> None:
    @timer(at="07:00", tz="Europe/Zurich")
    class Morning:
        class Ports:
            Tick = Port[Tick](direction="out")

    seen: list[Any] = []
    began = time.perf_counter()
    outputs = run(_ticking(seen, Morning), out_dir=str(tmp_path), run_id="r", until=days(30))
    elapsed = time.perf_counter() - began

    ticks = outputs["Out"]
    assert len(ticks) == 30 and elapsed < 20
    assert {(tick.time.hour, tick.time.minute) for tick in ticks} == {(7, 0)}
    dates = [tick.time.date() for tick in ticks]
    assert [(b - a).days for a, b in zip(dates, dates[1:])] == [1] * 29


def test_until_ends_the_run_at_a_time_and_activations_after_a_number_of_ticks(
    tmp_path: Path,
) -> None:
    seen: list[Any] = []
    flow = _ticking(seen)
    # A duration counts from the start. The run ends there: the tick due at
    # that very time is not given (what it started would be cut short).
    assert len(run(flow, out_dir=str(tmp_path), run_id="a", until=hours(5))["Out"]) == 4
    assert len(run(flow, out_dir=str(tmp_path), run_id="a2", until=hours(5.5))["Out"]) == 5
    assert len(run(flow, out_dir=str(tmp_path), run_id="b", until=minutes(90))["Out"]) == 1
    # A time names its time zone.
    when = datetime.now(timezone.utc) + timedelta(hours=3, minutes=30)
    assert len(run(flow, out_dir=str(tmp_path), run_id="c", until=when)["Out"]) == 3
    with pytest.raises(ValueError, match="names no time zone"):
        run(flow, out_dir=str(tmp_path), run_id="d", until=datetime(2030, 1, 1))
    # Activations count the ticks of every timer of the run together.
    assert run(flow, out_dir=str(tmp_path), run_id="e", activations=0)["Out"] is None

    both: list[Any] = []
    Note = _note(both)

    @timer(every=minutes(40))
    class Often:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"A": Any, "B": Any})
    def two() -> None:
        a = Hourly()
        b = Often()
        n = Note()
        m = Note()
        connect(a.Tick, n.In)
        connect(b.Tick, m.In)
        connect(n.Out, "A")
        connect(m.Out, "B")

    run(two, out_dir=str(tmp_path), run_id="f", activations=4, max_workers=1)
    start = _journal(tmp_path / "f")[0]["start"]
    # 40 min, 60 min, 80 min, 120 min: four ticks, whichever timer gives them.
    assert sorted(_hours(start, tag) for _index, tag in both) == [0.6667, 1.0, 1.3333, 2.0]


def test_the_logical_clock_refuses_a_timer_with_no_end(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="give until= or activations="):
        run(_ticking([]), out_dir=str(tmp_path), run_id="r")
    with pytest.raises(ValueError, match="clock must be one of wall, logical"):
        wall_run(_ticking([]), out_dir=str(tmp_path), run_id="s", clock="fast")


def test_what_a_timer_must_declare() -> None:
    def declare(**spec: Any) -> None:
        @timer(**spec)
        class T:
            class Ports:
                Tick = Port[Tick](direction="out")

    with pytest.raises(TypeError, match="either at= .* or every="):
        declare()
    with pytest.raises(TypeError, match="either at= .* or every="):
        declare(at="07:00", every=hours(1), tz="UTC")
    with pytest.raises(TypeError, match="at= needs tz="):
        declare(at="07:00")
    with pytest.raises(ValueError, match="no time zone named"):
        declare(at="07:00", tz="Mars/Olympus")
    with pytest.raises(ValueError, match='written "HH:MM"'):
        declare(at="7 o'clock", tz="UTC")
    with pytest.raises(TypeError, match="every takes a duration"):
        declare(every=300)
    with pytest.raises(ValueError, match="longer than nothing"):
        declare(every=seconds(0))
    with pytest.raises(TypeError, match="tz= goes with at="):
        declare(every=hours(1), tz="UTC")

    with pytest.raises(TypeError, match="no input and exactly one output port"):

        @timer(every=hours(1))
        class WithInput:
            class Ports:
                In = Port[int](direction="in")
                Tick = Port[Tick](direction="out")

    with pytest.raises(TypeError, match="a timer declares no action"):

        @timer(every=hours(1))
        class WithAction:
            class Ports:
                Tick = Port[Tick](direction="out")

            @action
            def go(self) -> Tick | None:
                return None


def test_the_graph_says_what_a_timer_is(tmp_path: Path) -> None:
    import libcst as cst

    from wfpy.rewrite import RewriteEngine

    source = (
        "from wfpy import Port, Tick, action, connect, task, timer, workflow\n\n\n"
        '@timer(at="07:00", tz="Europe/Zurich")\n'
        "class Morning:\n"
        "    class Ports:\n"
        '        Tick = Port[Tick](direction="out")\n\n\n'
        "@task\n"
        "class Report:\n"
        "    class Ports:\n"
        '        In = Port[Tick](direction="in")\n'
        '        Out = Port[str](direction="out")\n\n'
        "    @action\n"
        "    def go(self, In: Tick) -> str:\n"
        "        return In.time.isoformat()\n\n\n"
        '@workflow(outputs={"Out": str})\n'
        "def daily() -> None:\n"
        "    m = Morning()\n"
        "    r = Report()\n"
        "    connect(m.Tick, r.In)\n"
        '    connect(r.Out, "Out")\n'
    )
    path = tmp_path / "daily.py"
    path.write_text(source)

    # The runtime's graph: a task like another, with what its decorator says.
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "plan", str(path), "--format", "graph"],
        capture_output=True,
        text=True,
        check=True,
    )
    document = json.loads(done.stdout)
    nodes = {node.get("name") or node["id"]: node for node in document["graph"]["nodes"]}
    morning = next(node for node in nodes.values() if node["id"].endswith(":m"))
    assert morning["kind"] == "internal"
    assert morning["meta"]["annotations"]["timer"] == {"at": "07:00", "tz": "Europe/Zurich"}

    # The sidecar draws it from the source alone, and its edge.
    graph = RewriteEngine(str(path), cst.parse_module(source), source).export_workflow_graph(
        workflow="daily"
    )
    assert {node["id"] for node in graph["nodes"]} >= {"m", "r"}
    assert len(graph["edges"]) == 2


# ── Held and busy ─────────────────────────────────────────────────────────


@pytest.mark.parametrize("workers", [1, 4])
def test_firings_happen_in_the_order_of_their_times(tmp_path: Path, workers: int) -> None:
    # Two lines that never meet. On the logical clock the run fires what is
    # due, then jumps: the firings come in the order of their times, whatever
    # the number of workers.
    order: list[tuple[str, float]] = []
    began: list[int] = []

    def stage(name: str, delay: timedelta) -> Any:
        @task
        class Stage:
            class Ports:
                In = Port[Any](direction="in")
                Out = Port[Any](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1}, delay=delay)
            def go(self, x: Any, ctx: Any) -> Any:
                began.append(ctx.tag)
                order.append((name, ctx.tag))
                return x

        return Stage

    Slow, Fast = stage("slow", hours(3)), stage("fast", hours(1))

    @workflow(inputs={"In": int}, outputs={"A": Any, "B": Any})
    def flow() -> None:
        a1, a2 = Slow(), Slow()
        b1, b2, b3 = Fast(), Fast(), Fast()
        connect("In", a1.In)
        connect(a1.Out, a2.In)
        connect(a2.Out, "A")
        connect("In", b1.In)
        connect(b1.Out, b2.In)
        connect(b2.Out, b3.In)
        connect(b3.Out, "B")

    run(flow, inputs={"In": 1}, out_dir=str(tmp_path), run_id="r", max_workers=workers)
    start = _journal(tmp_path / "r")[0]["start"]
    timeline = [(name, _hours(start, tag)) for name, tag in order]
    # Both lines start at 0 (in either order); after that, by time.
    assert sorted(timeline[:2]) == [("fast", 0.0), ("slow", 0.0)]
    assert timeline[2:] == [("fast", 1.0), ("fast", 2.0), ("slow", 3.0)]


def test_an_actor_is_busy_until_the_end_of_its_firing(tmp_path: Path) -> None:
    # Three tokens wait at an action that takes two hours. Each firing starts
    # when the one before has ended, and a firing that takes no time and reads
    # another line gets its turn in between.
    order: list[tuple[str, Any, int]] = []

    @task
    class Feed:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 3)
        def emit(self) -> int:
            self._n += 1
            return self._n

    @task
    class Slow:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=hours(2))
        def go(self, x: int, ctx: Any) -> int:
            order.append(("slow", x, ctx.tag))
            return x

    @task
    class Seen:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            order.append(("seen", x.index if isinstance(x, Tick) else x, ctx.tag))
            return x

    @workflow(outputs={"Out": Any, "Ticks": Any})
    def flow() -> None:
        f = Feed()
        w = Slow()
        s = Seen()
        t = Hourly()
        k = Seen()
        connect(f.Out, w.In)
        connect(w.Out, s.In)
        connect(s.Out, "Out")
        connect(t.Tick, k.In)
        connect(k.Out, "Ticks")

    run(flow, out_dir=str(tmp_path), run_id="r", until=hours(6.5), max_workers=1)
    start = _journal(tmp_path / "r")[0]["start"]
    timeline = [(name, value, _hours(start, tag)) for name, value, tag in order]
    # Every firing is there at its own time, and they come in the order of
    # time. Which of two actors goes first at one instant is not fixed.
    assert sorted(timeline) == sorted(
        [
            ("slow", 1, 0.0),
            ("seen", 0, 1.0),  # the tick of the first hour
            ("slow", 2, 2.0),
            ("seen", 1, 2.0),
            ("seen", 1, 2.0),  # the tick of the second hour
            ("seen", 2, 3.0),
            ("slow", 3, 4.0),
            ("seen", 2, 4.0),
            ("seen", 3, 4.0),
            ("seen", 4, 5.0),
            ("seen", 3, 6.0),
            ("seen", 5, 6.0),
        ]
    )
    assert [at for _, _, at in timeline] == sorted(at for _, _, at in timeline)


def test_a_token_returned_in_an_at_is_released_at_its_time(tmp_path: Path) -> None:
    seen: list[Any] = []
    Note = _note(seen)

    @task
    class Plan:
        _n: int = 0

        class Ports:
            Out = Port[str](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=hours(1))
        @guard(lambda self: self._n < 3)
        def emit(self, ctx: Any) -> Any:
            self._n += 1
            if self._n == 1:
                return At("in five hours", ctx.time + timedelta(hours=5))
            if self._n == 2:
                # A time that is past by the end of the firing: the token is
                # released at the end, never before it.
                return At("already past", ctx.time - timedelta(hours=9))
            return "plain"

    @workflow(outputs={"Out": str})
    def flow() -> None:
        p = Plan()
        n = Note()
        connect(p.Out, n.In)
        connect(n.Out, "Out")

    out = tmp_path
    assert run(flow, out_dir=str(out), run_id="r", max_workers=1)["Out"] == [
        "in five hours",
        "already past",
        "plain",
    ]
    header, entries = _journal(out / "r")
    start = header["start"]
    # The first token is released at the fifth hour. A queue is first in,
    # first out: the two behind it wait for it, and are read at its time.
    assert [(value, _hours(start, tag)) for value, tag in seen] == [
        ("in five hours", 5.0),
        ("already past", 5.0),
        ("plain", 5.0),
    ]
    # The journal names the token that is released later than its firing ends.
    later = [entry.get("later") for entry in entries if entry["actor"] == "p"]
    assert later == [[["p.Out-->n.In", 0, start + 5 * HOUR]], None, None]

    # And a replay releases it at the same time.
    again: list[Any] = []
    seen.clear()
    run(flow, out_dir=str(out), run_id="s", resume_from=str(out / "r"), at_step=3, max_workers=1)
    again_header, again_entries = _journal(out / "s")
    assert again_header["clock"] == "logical"
    assert [entry.get("replayed", False) for entry in again_entries][:3] == [True, True, True]
    assert [(value, _hours(start, tag)) for value, tag in seen] == [
        ("in five hours", 5.0),
        ("already past", 5.0),
        ("plain", 5.0),
    ]
    assert again == []


def test_at_takes_a_time_that_names_its_zone(tmp_path: Path) -> None:
    @task
    class Plan:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: int) -> Any:
            return At(x, datetime(2030, 1, 1))

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        p = Plan()
        connect("In", p.In)
        connect(p.Out, "Out")

    with pytest.raises(ValueError, match="names no time zone"):
        run(flow, inputs={"In": 1}, out_dir=str(tmp_path), run_id="r")


# ── Only the top scheduler moves time ─────────────────────────────────────


@pytest.mark.parametrize("workers", [1, 4])
def test_a_loop_fed_by_a_timer_ends_each_iteration_in_its_own_time(
    tmp_path: Path, workers: int
) -> None:
    # The body of the loop takes ten minutes an item. The timer is outside the
    # loop: its next tick must not keep an iteration from ending, and an
    # iteration that waits must not keep the timer from ticking.
    worked: list[Any] = []
    Work = _note(worked, delay=minutes(10))

    @task
    class Items:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[list](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> list[str]:
            return [f"{tick.index}a", f"{tick.index}b"]

    @workflow(outputs={"Out": str})
    def flow() -> None:
        t = Hourly()
        items = Items()
        each = loop(None)
        with each:
            w = Work()
            connect(each.item, w.In)
            connect(w.Out, "Out")
        connect(t.Tick, items.In)
        connect(items.Out, each.iter)

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", activations=3, max_workers=workers)
    start = _journal(tmp_path / "r")[0]["start"]
    assert outputs["Out"] == ["0a", "0b", "1a", "1b", "2a", "2b"]
    assert [(value, round((tag - start) / (60 * SECOND))) for value, tag in worked] == [
        ("0a", 60),
        ("0b", 70),
        ("1a", 120),
        ("1b", 130),
        ("2a", 180),
        ("2b", 190),
    ]


@pytest.mark.parametrize("workers", [1, 4])
def test_a_nested_workflow_that_waits_stays_under_way(tmp_path: Path, workers: int) -> None:
    inner: list[Any] = []
    after: list[Any] = []
    Stage, Sink = _note(inner, delay=minutes(10)), _note(after)

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def child() -> None:
        a = Stage()
        b = Stage()
        connect("In", a.In)
        connect(a.Out, b.In)
        connect(b.Out, "Out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = Hourly()
        c = child()
        s = Sink()
        connect(t.Tick, c.In)
        connect(c.Out, s.In)
        connect(s.Out, "Out")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", activations=2, max_workers=workers)
    start = _journal(tmp_path / "r")[0]["start"]

    def at(seen: list[Any]) -> list[tuple[Any, int]]:
        return [(value, round((tag - start) / (60 * SECOND))) for value, tag in seen]

    assert [tick.index for tick in outputs["Out"]] == [0, 1]
    assert at(inner) == [(0, 60), (0, 70), (1, 120), (1, 130)]
    assert at(after) == [(0, 80), (1, 140)]


def test_a_timer_inside_a_nested_workflow_ticks_through_it(tmp_path: Path) -> None:
    seen: list[Any] = []
    Sink = _note(seen)

    @workflow(outputs={"Out": Any})
    def beat() -> None:
        t = Hourly()
        connect(t.Tick, "Out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        b = beat()
        s = Sink()
        connect(b.Out, s.In)
        connect(s.Out, "Out")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", until=hours(3.5), max_workers=1)
    start = _journal(tmp_path / "r")[0]["start"]
    assert [tick.index for tick in outputs["Out"]] == [0, 1, 2]
    assert [(index, _hours(start, tag)) for index, tag in seen] == [(0, 1.0), (1, 2.0), (2, 3.0)]


def test_an_if_ends_when_what_its_branch_waits_for_has_come(tmp_path: Path) -> None:
    inside: list[Any] = []
    done: list[Any] = []
    Slow, Done = _note(inside, delay=hours(2)), _note(done)

    @task
    class Decide:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[bool](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Any) -> bool:
            return True

    @workflow(outputs={"Out": Any, "Done": Any})
    def flow() -> None:
        t = Hourly()
        d = Decide()
        connect(t.Tick, d.In)
        branch = if_(None)
        with branch.then:
            a = Slow()
            b = Slow()
            connect(d.Out, a.In)
            connect(a.Out, b.In)
            connect(b.Out, "Out")
        connect(d.Out, branch.cond)
        e = Done()
        connect(branch.out, e.In)
        connect(e.Out, "Done")

    run(flow, out_dir=str(tmp_path), run_id="r", activations=1, max_workers=1)
    start = _journal(tmp_path / "r")[0]["start"]
    assert [(value, _hours(start, tag)) for value, tag in inside] == [(True, 1.0), (True, 3.0)]
    # The if passes its token on when its branch has ended: at the fifth hour.
    assert [(value, _hours(start, tag)) for value, tag in done] == [(True, 5.0)]


def test_the_step_limit_counts_the_firings_of_one_activation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Ten ticks, two firings each: more than the limit in all, never in one
    # activation. A run that lives for weeks is not an infinite loop.
    monkeypatch.setattr(runner, "MAX_STEPS", 8)
    assert len(run(_ticking([]), out_dir=str(tmp_path), run_id="r", activations=10)["Out"]) == 10

    @task
    class Spin:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 50)
        def emit(self) -> int:
            self._n += 1
            return self._n

    @workflow(outputs={"Out": int})
    def spinning() -> None:
        s = Spin()
        connect(s.Out, "Out")

    with pytest.raises(RuntimeError, match="Exceeded 8 steps"):
        run(spinning, out_dir=str(tmp_path), run_id="s")


# ── The wall clock ────────────────────────────────────────────────────────


def test_on_the_wall_clock_a_delay_is_a_wait(tmp_path: Path) -> None:
    calls: list[tuple[int, int]] = []

    @task
    class Feed:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 3)
        def emit(self) -> int:
            self._n += 1
            return self._n

    @task
    class Call:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=seconds(0.25))
        def go(self, x: int, ctx: Any) -> int:
            # When the call starts (its tag) and when it runs, on the clock
            # the run reads.
            calls.append((ctx.tag, _time_runtime.now()))
            return x

    @workflow(outputs={"Out": int})
    def flow() -> None:
        f = Feed()
        c = Call()
        connect(f.Out, c.In)
        connect(c.Out, "Out")

    began = time.perf_counter()
    assert wall_run(flow, out_dir=str(tmp_path), run_id="r")["Out"] == [1, 2, 3]
    elapsed = time.perf_counter() - began

    # Three calls a quarter of a second apart, and the last one ends a quarter
    # of a second after it began: each starts when the one before ends, and
    # none runs before it starts. A call that runs late under load runs later
    # than its start, never earlier. Read as the gap between two calls, a
    # first call that ran late made the gap short (by 30 µs on a loaded
    # machine).
    tags = [tag for tag, _now in calls]
    assert [tag - tags[0] for tag in tags] == [0, SECOND // 4, SECOND // 2]
    assert all(now >= tag for tag, now in calls), [now - tag for tag, now in calls]
    assert 0.74 <= elapsed < 10
    assert _journal(tmp_path / "r")[0]["clock"] == "wall"


def test_a_workflow_that_declares_no_time_never_waits(tmp_path: Path) -> None:
    seen: list[Any] = []
    Note = _note(seen)

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        a, b, c = Note(), Note(), Note()
        connect("In", a.In)
        connect(a.Out, b.In)
        connect(b.Out, c.In)
        connect(c.Out, "Out")

    waited: list[int] = []
    plan = runner.build_plan(runner._build_workflow_graph(flow._wfpy_workflow))
    plan.on_idle = waited.append
    proceed = plan.clock.proceed
    asked: list[int | None] = []

    def watching(wake: int | None, on_wait: Any = None) -> bool:
        asked.append(wake)
        return proceed(wake, on_wait)

    plan.clock.proceed = watching  # type: ignore[method-assign]
    outputs = runner.execute_plan(plan, inputs={"In": 7}, out_dir=tmp_path, max_workers=1)

    assert outputs["Out"] == [7]
    # Every tag is the start of the run: nothing is ever held, and the run
    # ends the first time it has nothing to fire.
    assert asked == [None] and waited == []
    assert {tag for _value, tag in seen} == {plan.epoch}


def test_the_clock_of_a_run_never_goes_back(monkeypatch: pytest.MonkeyPatch) -> None:
    clock = RunClock()
    first = clock.horizon()
    # The time of day is set back an hour under the run.
    real_now = _time_runtime.now
    monkeypatch.setattr(_time_runtime, "now", lambda: real_now() - HOUR)
    # It stands still: it waits for the time of day to catch up with it, and
    # a time of day in a timer is not given an hour early from then on.
    stood = clock.horizon()
    assert first <= stood < first + SECOND
    time.sleep(0.02)
    assert clock.horizon() == stood
    # And forward a night (a machine that slept): the run follows it.
    monkeypatch.setattr(_time_runtime, "now", lambda: real_now() + 8 * HOUR)
    assert clock.horizon() >= first + 8 * HOUR - SECOND


def test_lateness_is_read_on_the_clock_of_the_run(tmp_path: Path) -> None:
    late: list[timedelta] = []

    @task
    class Read:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick, ctx: Any) -> int:
            late.append(ctx.lateness)
            return tick.index

    @workflow(outputs={"Out": int})
    def flow() -> None:
        t = Hourly()
        r = Read()
        connect(t.Tick, r.In)
        connect(r.Out, "Out")

    # On the logical clock a firing happens at its own time.
    run(flow, out_dir=str(tmp_path), run_id="r", activations=3)
    assert late == [timedelta(0)] * 3


# ── Idle, stopped, killed ─────────────────────────────────────────────────


def _beating(seen: list[Any]) -> Any:
    Note = _note(seen)

    @timer(every=seconds(1.5))
    class Beat:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = Beat()
        n = Note()
        # The tick is on its way for a moment: a checkpoint holds it then.
        connect(t.Tick, n.In, after=seconds(0.01))
        connect(n.Out, "Out")

    return flow


def test_a_run_asked_to_stop_writes_its_checkpoint_and_resumes(tmp_path: Path) -> None:
    seen: list[Any] = []
    flow = _beating(seen)
    stop = threading.Event()
    result: dict[str, Any] = {}

    def first() -> None:
        try:
            result["outputs"] = wall_run(
                flow, out_dir=str(tmp_path), run_id="first", activations=3, stop=stop
            )
        except RunStopped as exc:
            result["stopped"] = exc

    thread = threading.Thread(target=first)
    thread.start()
    # The run has nothing to fire for a second and a half: it is idle, and
    # says so in a checkpoint that names the tag it waits for.
    path = tmp_path / "first" / "run.wf-checkpoint.json"
    idle: dict[str, Any] = {}
    deadline = time.time() + 20
    while time.time() < deadline and "idle" not in idle:
        if path.is_file():
            idle = json.loads(path.read_text())
        time.sleep(0.02)
    assert idle["resumable"] and "failed" not in idle
    assert idle["idle"]["wake"] == idle["epoch"] + int(1.5 * SECOND)
    assert idle["clock"] == {"mode": "wall", "timed": True, "activations": 3}

    stop.set()
    thread.join(20)
    assert not thread.is_alive() and isinstance(result.get("stopped"), RunStopped)
    stopped = json.loads(path.read_text())
    assert stopped["failed"]["message"] == "the run was asked to stop"
    assert stopped["resumable"] and stopped["clock"]["activations"] == 3

    # Resumed (on the logical clock, so that the test does not wait): the
    # three ticks come, each with its own tag, and the run ends where the one
    # it resumes was told to.
    outputs = run(flow, out_dir=str(tmp_path), run_id="second", resume_from=str(tmp_path / "first"))
    start = stopped["epoch"]
    assert [tick.index for tick in outputs["Out"]] == [0, 1, 2]
    assert [tick.tag - start for tick in outputs["Out"]] == [
        int(1.5 * SECOND),
        3 * SECOND,
        int(4.5 * SECOND),
    ]
    # A run that ended leaves no checkpoint behind.
    assert not (tmp_path / "second" / "run.wf-checkpoint.json").exists()


def test_a_checkpoint_keeps_the_clock_and_where_the_run_ends(tmp_path: Path) -> None:
    seen: list[Any] = []
    state = {"broken": True}

    @task
    class Check:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick, ctx: Any) -> int:
            if state["broken"] and tick.index == 2:
                raise ValueError("broken on the third tick")
            seen.append((tick.index, ctx.tag))
            return tick.index

    @workflow(outputs={"Out": int})
    def flow() -> None:
        t = Hourly()
        k = Check()
        connect(t.Tick, k.In, after=minutes(30))
        connect(k.Out, "Out")

    with pytest.raises(ValueError, match="broken on the third tick"):
        run(flow, out_dir=str(tmp_path), run_id="first", activations=5, max_workers=1)
    checkpoint = json.loads((tmp_path / "first" / "run.wf-checkpoint.json").read_text())
    start = checkpoint["epoch"]
    # Three ticks are given, two are left; the clock stands where the third
    # tick arrived, half an hour after it was given.
    assert checkpoint["clock"] == {
        "mode": "logical",
        "timed": True,
        "logical": start + 3 * HOUR + HOUR // 2,
        "activations": 2,
    }
    queue = next(q for q in checkpoint["plan"]["queues"] if q["id"] == "t.Tick-->k.In")
    assert queue["tags"] == [start + 3 * HOUR + HOUR // 2]
    assert checkpoint["plan"]["actors"]["t"]["state"]["_wfpy_timer_index"] == 3

    state["broken"] = False
    outputs = wall_run(
        flow, out_dir=str(tmp_path), run_id="second", resume_from=str(tmp_path / "first")
    )
    # The clock is the logical one again, without being asked: the run does
    # not wait two hours, and it ends after the two ticks that were left.
    assert outputs["Out"] == [0, 1, 2, 3, 4]
    assert [(index, _hours(start, tag)) for index, tag in seen] == [
        (0, 1.5),
        (1, 2.5),
        (2, 3.5),
        (3, 4.5),
        (4, 5.5),
    ]
    assert _journal(tmp_path / "second")[0]["clock"] == "logical"


WORKFLOW_FILE = """
from typing import Any

from wfpy import Port, Tick, action, connect, seconds, task, timer, workflow


@timer(every=seconds(1.5))
class Beat:
    class Ports:
        Tick = Port[Tick](direction="out")


@task
class Note:
    class Ports:
        In = Port[Tick](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, tick: Tick, ctx: Any) -> str:
        print(f"NOTE {tick.index}", flush=True)
        return f"{tick.index} {ctx.lateness.total_seconds():.3f}"


@workflow(outputs={"Out": str})
def beat() -> None:
    t = Beat()
    n = Note()
    connect(t.Tick, n.In)
    connect(n.Out, "Out")
"""


def _wfpy(*args: str) -> list[str]:
    return [sys.executable, "-m", "wfpy.cli", *args]


@pytest.mark.skipif(sys.platform == "win32", reason="kills a process with SIGKILL")
def test_a_run_killed_while_idle_resumes_without_losing_a_tick(tmp_path: Path) -> None:
    source = tmp_path / "beat.py"
    source.write_text(WORKFLOW_FILE)
    out = tmp_path / "out"
    first = subprocess.Popen(
        _wfpy("run", str(source), "--out-dir", str(out), "--run-id", "first", "--activations", "4"),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    try:
        assert first.stdout is not None
        for line in first.stdout:
            if line.startswith("NOTE 0"):
                break
        # The first tick is noted; the next is a second and a half away, and
        # the run writes its checkpoint before it waits.
        checkpoint = out / "first" / "run.wf-checkpoint.json"
        deadline = time.time() + 20
        idle: dict[str, Any] = {}
        while time.time() < deadline:
            if checkpoint.is_file():
                idle = json.loads(checkpoint.read_text())
                if (
                    idle.get("plan", {})
                    .get("actors", {})
                    .get("t", {})
                    .get("state", {})
                    .get("_wfpy_timer_index")
                    == 1
                    and "idle" in idle
                ):
                    break
            time.sleep(0.02)
        assert "idle" in idle, idle.get("failed")
    finally:
        first.send_signal(signal.SIGKILL)
        first.wait(20)
    assert first.returncode == -signal.SIGKILL

    # Nothing runs while the second and the third tick come due.
    time.sleep(3.2)
    second = subprocess.run(
        _wfpy(
            "run",
            str(source),
            "--out-dir",
            str(out),
            "--run-id",
            "second",
            "--resume-from",
            str(out / "first"),
        ),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert second.returncode == 0, second.stderr[-2000:]
    notes = [line for line in second.stdout.splitlines() if line.startswith("NOTE")]
    # The ticks it missed are given, one after the other, and then the
    # fourth: four in all, as the first run was told.
    assert notes == ["NOTE 1", "NOTE 2", "NOTE 3"]
    record = json.loads((out / "second" / "run.wf-run.json").read_text())
    given = [line.split() for line in record["outputs"]["Out"]]
    assert [index for index, _late in given] == ["0", "1", "2", "3"]
    # Each stands for its own time, not for the time it was given at: the two
    # that were missed are given together and are late by a period's
    # difference, and the workflow reads it.
    late = [float(seconds_late) for _index, seconds_late in given]
    assert late[2] > 0.1 and 1.2 < late[1] - late[2] < 1.8, late
    assert not (out / "second" / "run.wf-checkpoint.json").exists()


# ── The command line ──────────────────────────────────────────────────────


def test_the_command_line_takes_the_clock_and_the_end_of_the_run(tmp_path: Path) -> None:
    source = tmp_path / "beat.py"
    source.write_text(WORKFLOW_FILE)

    def notes(*args: str) -> tuple[int, list[str], str]:
        done = subprocess.run(
            _wfpy("run", str(source), "--out-dir", str(tmp_path / "out"), *args),
            capture_output=True,
            text=True,
            timeout=120,
        )
        lines = [line for line in done.stdout.splitlines() if line.startswith("NOTE")]
        return done.returncode, lines, done.stderr

    assert notes("--logical-time", "--activations", "3")[:2] == (0, ["NOTE 0", "NOTE 1", "NOTE 2"])
    # A tick every second and a half: four of them before the seventh second.
    assert notes("--logical-time", "--until", "7s")[:2] == (0, [f"NOTE {n}" for n in range(4)])
    code, _lines, stderr = notes("--logical-time")
    assert code != 0 and "give until= or activations=" in stderr
    # What cannot be read is said in a line, with no traceback.
    for bad, said in (
        (("--until", "tomorrow"), "--until takes a duration"),
        (("--until", "infs"), "--until takes a duration"),
        (("--until=-5s",), "not negative"),
        (("--activations=-1",), "0 or more"),
        (("--activations", "2.5"), "0 or more"),
    ):
        code, _lines, stderr = notes("--logical-time", *bad)
        assert code == 2 and said in stderr and "Traceback" not in stderr, (bad, stderr)


def test_what_until_reads() -> None:
    assert parse_until("45s") == seconds(45)
    assert parse_until("90m") == minutes(90)
    assert parse_until("12h") == hours(12)
    assert parse_until("1.5d") == days(1.5)
    assert parse_until("2027-01-31T00:00:00+01:00") == datetime(
        2027, 1, 31, tzinfo=timezone(timedelta(hours=1))
    )
    assert parse_until("2027-01-31T00:00:00Z") == datetime(2027, 1, 31, tzinfo=timezone.utc)
    for bad in ("", "soon", "2027-01-31T00:00:00", "12 parsecs"):
        with pytest.raises(ValueError, match="--until takes a duration"):
            parse_until(bad)


# ── What a review of the run that waits found ─────────────────────────────
# Each of these gave a wrong result, or none, before it was corrected.


def _pass(delay: timedelta | None = None) -> Any:
    @task
    class Pass:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=delay)
        def go(self, x: Any) -> Any:
            return x.index if isinstance(x, Tick) else x

    return Pass


def test_no_token_is_lost_when_a_wait_ends_while_the_run_looks(tmp_path: Path) -> None:
    # On the wall clock, time moves between two looks at the run. "Can
    # anything fire?" and "what is there to wait for?" were asked at two
    # instants: a wait that ended in between was counted by neither, and a
    # loop, a nested workflow or the run itself ended with a token queued.
    Work = _pass(timedelta(milliseconds=1))

    @workflow(inputs={"In": list}, outputs={"Out": Any})
    def looping() -> None:
        each = loop(None)
        with each:
            w = Work()
            connect(each.item, w.In)
            connect(w.Out, "Out")
        connect("In", each.iter)

    Slow, Then = _pass(timedelta(milliseconds=5)), _pass()

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def child() -> None:
        a = Slow()
        b = Then()
        connect("In", a.In)
        connect(a.Out, b.In)
        connect(b.Out, "Out")

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def outer() -> None:
        c = child()
        connect("In", c.In)
        connect(c.Out, "Out")

    for trial in range(4):
        looped = wall_run(
            looping,
            inputs={"In": list(range(30))},
            out_dir=str(tmp_path),
            run_id=f"loop{trial}",
            max_workers=1,
        )
        assert looped["Out"] == list(range(30))
        nested = wall_run(
            outer, inputs={"In": "x"}, out_dir=str(tmp_path), run_id=f"nested{trial}", max_workers=1
        )
        assert nested["Out"] == ["x"]


def test_what_a_composite_gives_while_it_waits_goes_on_at_once(tmp_path: Path) -> None:
    # A nested workflow gives one output at once and another a second later.
    # What it gave was seen only when its firing ended: the actor after it
    # fired a second late, and not at all in a run that ends before.
    arrived: list[float] = []
    Instant, Slow = _pass(), _pass(seconds(1))

    @task
    class Sink:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            arrived.append(ctx.lateness.total_seconds())
            return x

    @workflow(inputs={"In": Any}, outputs={"Out": Any, "Done": Any})
    def child() -> None:
        a = Instant()
        b = Slow()
        connect("In", a.In)
        connect(a.Out, "Out")
        connect(a.Out, b.In)
        connect(b.Out, "Done")

    @workflow(inputs={"In": list}, outputs={"Out": Any})
    def flow() -> None:
        each = loop(None)
        with each:
            x = Sink()  # declared before the nested workflow that feeds it
            w = child()
            connect(each.item, w.In)
            connect(w.Out, x.In)
            connect(x.Out, "Out")
        connect("In", each.iter)

    began = time.perf_counter()
    outputs = wall_run(flow, inputs={"In": ["a"]}, out_dir=str(tmp_path), run_id="r", max_workers=1)
    assert outputs["Out"] == ["a"] and time.perf_counter() - began >= 1.0
    assert arrived[0] < 0.5
    # And in a run that ends before the second is over, it is delivered.
    early = wall_run(
        flow,
        inputs={"In": ["a"]},
        out_dir=str(tmp_path),
        run_id="early",
        max_workers=1,
        until=seconds(0.3),
    )
    assert early["Out"] == ["a"]


def test_what_is_outside_a_loop_that_waits_fires_as_it_always_does(tmp_path: Path) -> None:
    # While a loop's firing waited, every actor of the workflow around it was
    # fired inside that firing: one by one, and with no step in the trace, so
    # a run resumed at a step fired them again. They go to the workers.
    threads: set[str] = set()
    Work = _pass(hours(2))

    @task
    class Items:
        _done: bool = False

        class Ports:
            Out = Port[list](direction="out")

        @action(consumes={}, produces={"Out": 1})
        def emit(self) -> Any:
            if self._done:
                return None
            self._done = True
            return ["a", "b"]

    @task
    class Outside:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> int:
            threads.add(threading.current_thread().name.split("_")[0])
            return tick.index

    @workflow(outputs={"Out": Any, "Ticks": Any})
    def flow() -> None:
        items = Items()
        each = loop(None)
        with each:
            w = Work()
            connect(each.item, w.In)
            connect(w.Out, "Out")
        connect(items.Out, each.iter)
        t = Hourly()
        o = Outside()
        connect(t.Tick, o.In)
        connect(o.Out, "Ticks")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", activations=3, max_workers=2)
    assert outputs == {"Out": ["a", "b"], "Ticks": [0, 1, 2]}
    assert threads and all(name.startswith("ThreadPoolExecutor") for name in threads)
    trace = json.loads((tmp_path / "r" / "run.wf-queues.json").read_text())
    stepped = [step["actorInstanceName"] for step in trace["steps"]]
    assert stepped.count("o") == 3 and stepped.count("t") == 3

    # Resumed at each of its steps, the run gives what it gave.
    for step in range(len(trace["steps"]) + 1):
        again = run(
            flow,
            out_dir=str(tmp_path),
            run_id=f"at{step}",
            resume_from=str(tmp_path / "r"),
            at_step=step,
            max_workers=2,
        )
        assert again == outputs, step


def test_a_workflow_with_a_timer_inside_takes_its_inputs_as_they_come(tmp_path: Path) -> None:
    # A timer inside made the firing of the nested workflow endless: it took
    # its first input and never another. A tick to come keeps no firing under
    # way; a tick that is due starts one, as a token on each input does.
    joined: list[tuple[str, int]] = []

    @task
    class Jobs:
        _given: int = 0

        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def give(self, tick: Tick) -> str:
            self._given += 1
            return f"job{self._given}"

    @task
    class Join:
        class Ports:
            Job = Port[str](direction="in")
            Beat = Port[Tick](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"Job": 1, "Beat": 1}, produces={"Out": 1})
        def go(self, job: str, beat: Tick) -> Any:
            joined.append((job, beat.index))
            return f"{job}@{beat.index}"

    @workflow(inputs={"In": str}, outputs={"Out": Any})
    def worker() -> None:
        t = Hourly()
        j = Join()
        connect("In", j.Job)
        connect(t.Tick, j.Beat)
        connect(j.Out, "Out")

    @timer(every=minutes(50))
    class Feed:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        feed = Feed()
        jobs = Jobs()
        w = worker()
        connect(feed.Tick, jobs.In)
        connect(jobs.Out, w.In)
        connect(w.Out, "Out")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", until=hours(3.5), max_workers=1)
    assert outputs["Out"] == ["job1@0", "job2@1", "job3@2"]
    assert joined == [("job1", 0), ("job2", 1), ("job3", 2)]


def test_a_timer_inside_an_if_or_a_loop_is_refused(tmp_path: Path) -> None:
    # A timer runs for the whole run, and a body only while its loop fires:
    # an iteration would never end. Said before the run starts.
    Work = _pass()

    @workflow(inputs={"In": list}, outputs={"Out": Any})
    def in_a_loop() -> None:
        each = loop(None)
        with each:
            t = Hourly()
            w = Work()
            connect(t.Tick, w.In)
            connect(w.Out, "Out")
        connect("In", each.iter)

    @workflow(outputs={"Out": Any})
    def beat() -> None:
        t = Hourly()
        connect(t.Tick, "Out")

    @workflow(inputs={"In": bool}, outputs={"Out": Any})
    def in_a_branch() -> None:
        branch = if_(None)
        with branch.then:
            b = beat()
            connect(b.Out, "Out")
        connect("In", branch.cond)

    with pytest.raises(ValueError, match="t is a timer inside an if or a loop"):
        run(in_a_loop, inputs={"In": [1]}, out_dir=str(tmp_path), run_id="a", activations=2)
    with pytest.raises(ValueError, match="b is a workflow that has a timer inside an if or a loop"):
        run(in_a_branch, inputs={"In": True}, out_dir=str(tmp_path), run_id="b", activations=2)
    # Nothing says such a run failed, and nothing offers to resume it.
    for name in ("a", "b"):
        left = {path.name for path in (tmp_path / name).iterdir()}
        assert "run.wf-run.json" not in left and "run.wf-checkpoint.json" not in left


def test_a_run_with_a_timer_is_replayed_to_the_end_it_was_given(tmp_path: Path) -> None:
    # The journal kept the clock of the run and not where it ends: resumed at
    # a step, a run of three activations was refused (the logical clock with
    # no end), or ran on past them, a tick replayed counting for none.
    seen: list[Any] = []
    flow = _ticking(seen)
    first = run(flow, out_dir=str(tmp_path), run_id="first", activations=3, max_workers=1)
    header, entries = _journal(tmp_path / "first")
    assert header["activations"] == 3 and "until" not in header

    for step in (0, 2, len(entries)):
        again = run(
            flow,
            out_dir=str(tmp_path),
            run_id=f"again{step}",
            resume_from=str(tmp_path / "first"),
            at_step=step,
            max_workers=1,
        )
        assert [tick.index for tick in again["Out"]] == [tick.index for tick in first["Out"]]

    timed = run(flow, out_dir=str(tmp_path), run_id="timed", until=hours(2.5), max_workers=1)
    header, _entries = _journal(tmp_path / "timed")
    assert header["until"] == header["start"] + int(2.5 * HOUR)
    again = run(
        flow,
        out_dir=str(tmp_path),
        run_id="timed-again",
        resume_from=str(tmp_path / "timed"),
        at_step=1,
        max_workers=1,
    )
    assert [tick.index for tick in again["Out"]] == [tick.index for tick in timed["Out"]] == [0, 1]


def test_a_cycle_with_a_delay_meets_the_step_limit_on_the_logical_clock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The count of steps started again at every jump of the clock, so a cycle
    # that takes time ran for ever on the logical clock. It starts again at a
    # tick, and when the run is idle for real: a jump is neither.
    @task
    class Ping:
        class Ports:
            Kick = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"Kick": 1}, produces={"Out": 1})
        def start(self, x: int) -> int:
            return x

        @action(consumes={"Back": 1}, produces={"Out": 1}, delay=seconds(1))
        def go(self, x: int) -> int:
            return x + 1

    Pong = _pass()

    @workflow(inputs={"In": int})
    def flow() -> None:
        a = Ping()
        b = Pong()
        connect("In", a.Kick)
        connect(a.Out, b.In)
        connect(b.Out, a.Back)

    stop = threading.Event()
    watchdog = threading.Timer(20, stop.set)
    watchdog.start()
    monkeypatch.setattr(runner, "MAX_STEPS", 200)
    try:
        with pytest.raises(RuntimeError, match="possible infinite loop"):
            run(flow, inputs={"In": 0}, out_dir=str(tmp_path), run_id="r", max_workers=1, stop=stop)
    finally:
        watchdog.cancel()


def test_a_workflow_with_no_time_is_not_held_by_a_clock_that_is_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A run that failed where the clock was an hour ahead, resumed here: its
    # tokens and its actors carry times an hour from now. In a workflow that
    # declares no time nothing is compared with the clock, and it carries on.
    state = {"broken": True}

    @task
    class Step:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: int) -> int:
            if state["broken"] and x == 2:
                raise ValueError("broken")
            return x + 1

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        a = Step()
        b = Step()
        c = Step()
        connect("In", a.In)
        connect(a.Out, b.In)
        connect(b.Out, c.In)
        connect(c.Out, "Out")

    real_now = _time_runtime.now
    monkeypatch.setattr(_time_runtime, "now", lambda: real_now() + HOUR)
    with pytest.raises(ValueError, match="broken"):
        wall_run(flow, inputs={"In": 1}, out_dir=str(tmp_path), run_id="first", max_workers=1)
    monkeypatch.setattr(_time_runtime, "now", real_now)
    state["broken"] = False

    stop = threading.Event()
    watchdog = threading.Timer(10, stop.set)
    watchdog.start()
    try:
        began = time.perf_counter()
        resumed = wall_run(
            flow,
            out_dir=str(tmp_path),
            run_id="second",
            resume_from=str(tmp_path / "first"),
            max_workers=1,
            stop=stop,
        )
        assert resumed == {"Out": [4]} and time.perf_counter() - began < 5
        replayed = wall_run(
            flow,
            out_dir=str(tmp_path),
            run_id="third",
            resume_from=str(tmp_path / "first"),
            at_step=1,
            max_workers=1,
            stop=stop,
        )
        assert replayed == {"Out": [4]}
    finally:
        watchdog.cancel()


def test_a_run_ends_at_until_with_nothing_started_for_nothing(tmp_path: Path) -> None:
    # The run's clock stops at `until`: what is tagged later is not delivered,
    # from the run or from a workflow nested in it, on either clock. And the
    # tick due at `until` itself is not given: on the logical clock the tool
    # after it ran, and its result (a few milliseconds later) was dropped.
    tool_runs: list[int] = []

    @task
    class Measured:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=None)
        def go(self, tick: Tick) -> str:
            tool_runs.append(tick.index)
            return f"tick {tick.index}"

    @workflow(outputs={"Out": Any})
    def measured() -> None:
        t = Hourly()
        m = Measured()
        connect(t.Tick, m.In)
        connect(m.Out, "Out")

    outputs = run(measured, out_dir=str(tmp_path), run_id="m", until=hours(3), max_workers=1)
    assert outputs["Out"] == ["tick 0", "tick 1"] and tool_runs == [0, 1]

    @task
    class Later:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            return At(x, ctx.time + timedelta(hours=5))

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def top() -> None:
        later = Later()
        connect("In", later.In)
        connect(later.Out, "Out")

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def around() -> None:
        inner = top()
        connect("In", inner.In)
        connect(inner.Out, "Out")

    for name, flow in (("top", top), ("around", around)):
        ended = run(flow, inputs={"In": "x"}, out_dir=str(tmp_path), run_id=name, until=hours(1))
        assert ended == {"Out": None}, name
        whole = run(
            flow, inputs={"In": "x"}, out_dir=str(tmp_path), run_id=name + "6", until=hours(6)
        )
        assert whole == {"Out": ["x"]}, name

    # On the wall clock as well: twenty ticks a second, each delivered 50 ms
    # after it. Whatever the time it is when the last firing ends, the run
    # gives what is tagged at or before its end, and the same at every run.
    @timer(every=seconds(0.05))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    Work = _pass(seconds(0.03))
    Quick = _pass()

    @workflow(outputs={"Out": Any})
    def beating() -> None:
        t = Fast()
        w = Work()
        q = Quick()
        connect(t.Tick, w.In)
        connect(w.Out, q.In, after=seconds(0.02))
        connect(q.Out, "Out")

    for workers in (1, 4):
        beaten = wall_run(
            beating,
            out_dir=str(tmp_path),
            run_id=f"beat{workers}",
            until=seconds(0.5),
            max_workers=workers,
        )
        # Ticks at 0.05 .. 0.45 (not the one at 0.5), delivered at 0.10 .. 0.50.
        assert beaten["Out"] == list(range(9)), workers


def test_where_a_run_ends_is_checked_as_it_is_given(tmp_path: Path) -> None:
    flow = _ticking([])
    for bad in ("45s", 3600):
        with pytest.raises(TypeError, match=r"run\(until=...\) takes a datetime"):
            run(flow, out_dir=str(tmp_path), run_id="u", until=bad)
    for bad in (2.5, True, "3"):
        with pytest.raises(TypeError, match=r"run\(activations=...\) takes a whole number"):
            run(flow, out_dir=str(tmp_path), run_id="a", activations=bad)
    with pytest.raises(ValueError, match="0 or more"):
        run(flow, out_dir=str(tmp_path), run_id="n", activations=-1)
    for bad in ("infs", "nans", "1e400d", "5"):
        with pytest.raises(ValueError, match="--until takes a duration"):
            parse_until(bad)
    with pytest.raises(ValueError, match="not negative"):
        parse_until("-5s")
    # The logical clock with no end is refused before the run has a record.
    with pytest.raises(ValueError, match="give until= or activations="):
        run(flow, out_dir=str(tmp_path), run_id="endless")
    left = {path.name for path in (tmp_path / "endless").iterdir()}
    assert "run.wf-run.json" not in left and "run.wf-checkpoint.json" not in left


def test_two_timers_due_together_tick_in_the_order_of_the_workflow(tmp_path: Path) -> None:
    # With one activation left and two ticks due, which timer got it depended
    # on the worker that came first. A tick is given by the scheduler itself.
    @timer(every=hours(1))
    class Other:
        class Ports:
            Tick = Port[Tick](direction="out")

    First, Second = _pass(), _pass()

    @workflow(outputs={"A": Any, "B": Any})
    def flow() -> None:
        a = Hourly()
        b = Other()
        x = First()
        y = Second()
        connect(a.Tick, x.In)
        connect(b.Tick, y.In)
        connect(x.Out, "A")
        connect(y.Out, "B")

    for trial in range(5):
        outputs = run(flow, out_dir=str(tmp_path), run_id=f"r{trial}", activations=3, max_workers=4)
        assert outputs == {"A": [0, 1], "B": [0]}, trial


def test_a_run_asked_to_stop_is_not_an_actor_that_failed(tmp_path: Path) -> None:
    stop = threading.Event()
    threading.Timer(0.3, stop.set).start()
    with pytest.raises(RunStopped):
        wall_run(_ticking([]), out_dir=str(tmp_path), run_id="r", activations=2, stop=stop)
    record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text())
    assert record["error"] == {"message": "the run was asked to stop", "stopped": True}
    checkpoint = json.loads((tmp_path / "r" / "run.wf-checkpoint.json").read_text())
    assert checkpoint["resumable"] and checkpoint["failed"]["stopped"] is True
    assert "entityInstanceName" not in checkpoint["failed"]


# ── What a second review found, of the corrections above ──────────────────


def test_an_answer_that_comes_back_after_a_wait_has_ended_holds_nobody(tmp_path: Path) -> None:
    # With two workers or more. X is asked while the token of its port A is
    # still held, and its answer ("nothing to fire", true when it looked)
    # comes back after the wait for that token has ended: its guard takes
    # 80 ms to say no. The answer was taken as fresh, X was held until there
    # is progress, time releasing a token is none, and the run ended with X's
    # two tokens queued.
    def slow_false(pause: float) -> Any:
        def check(self: Any, *tokens: Any) -> bool:
            time.sleep(pause)
            return False

        return check

    @task
    class Src:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 1)
        def emit(self) -> int:
            self._n += 1
            return self._n

    A = _pass(seconds(0.06))

    @task
    class P:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            time.sleep(0.01)
            return x

    @task
    class X:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        def join(self, a: Any, b: Any) -> Any:
            return f"{a}+{b}"

        @action(consumes={"B": 1}, produces={"Out": 1})
        @guard(slow_false(0.08))
        def alone(self, b: Any) -> Any:
            return b

    @task
    class Y:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(slow_false(0.065))
        def never(self, x: Any) -> Any:
            return x

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        s = Src()
        a = A()
        p = P()
        x = X()
        y = Y()
        connect(s.Out, a.In)
        connect(a.Out, x.A)
        connect(s.Out, p.In)
        connect(p.Out, x.B)
        connect(p.Out, y.In)
        connect(x.Out, "Out")

    for workers in (2, 4):
        for trial in range(2):
            outputs = wall_run(
                flow, out_dir=str(tmp_path), run_id=f"r{workers}{trial}", max_workers=workers
            )
            assert outputs["Out"] == ["1+1"], workers


def test_an_output_of_a_nested_workflow_is_delivered_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The plan of a nested workflow took its outputs and then read what it
    # waits for. A token that came due between the two was neither taken (it
    # was held) nor waited for (it was due): the firing ended with it queued,
    # handed it on as a left-over, and the next firing handed it on again.
    # A pause where the thread switched stands for the switch.
    real = runner._next_wake

    def paused(plan: Any, scopes: Any, **how: Any) -> Any:
        if plan.workflow_output_handler is not None and not how.get("strict"):
            time.sleep(0.002)
        return real(plan, scopes, **how)

    monkeypatch.setattr(runner, "_next_wake", paused)

    @task
    class Jobs:
        _n: int = 0

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 12)
        def emit(self) -> int:
            self._n += 1
            return self._n

    Slow, Sink = _pass(seconds(0.016)), _pass()

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def child() -> None:
        s = Slow()
        connect("In", s.In)
        connect(s.Out, "Out")

    @workflow(outputs={"Out": int})
    def flow() -> None:
        j = Jobs()
        c = child()
        k = Sink()
        connect(j.Out, c.In)
        connect(c.Out, k.In)
        connect(k.Out, "Out")

    for workers in (1, 4):
        outputs = wall_run(flow, out_dir=str(tmp_path), run_id=f"r{workers}", max_workers=workers)
        assert outputs["Out"] == list(range(1, 13)), workers


def test_an_at_that_is_the_only_time_of_a_run_is_waited_for_where_it_is_made(
    tmp_path: Path,
) -> None:
    # Nothing in these workflows declares time: the run learns that it has
    # some when the `At` is put, in the middle of a pass of its scheduler.
    # Made in the body of a loop or the branch of an if, the `At` was not
    # waited for, and the run ended at once with nothing delivered.
    @task
    class Later:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            return At(x, ctx.time + timedelta(hours=1))

    @workflow(outputs={"Out": Any})
    def in_a_loop() -> None:
        each = loop([1, 2, 3])
        with each:
            later = Later()
            connect(each.item, later.In)
            connect(later.Out, "Out")

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def in_a_branch() -> None:
        branch = if_(True)
        with branch.then:
            later = Later()
            connect("In", later.In)
            connect(later.Out, "Out")

    @workflow(outputs={"Out": Any})
    def nested() -> None:
        inner = in_a_loop()
        connect(inner.Out, "Out")

    stop = threading.Event()
    watchdog = threading.Timer(30, stop.set)
    watchdog.start()
    try:
        for clock in ("logical", "wall"):
            # On the wall clock the hour is the run's to wait: one case there.
            for name, flow, inputs, expected in (
                ("loop", in_a_loop, None, [1, 2, 3]),
                ("branch", in_a_branch, {"In": "x"}, ["x"]),
                ("nested", nested, None, [1, 2, 3]),
            ):
                if clock == "wall":
                    continue
                outputs = wall_run(
                    flow,
                    inputs=inputs,
                    out_dir=str(tmp_path),
                    run_id=f"{name}-{clock}",
                    clock=clock,
                    stop=stop,
                )
                assert outputs["Out"] == expected, (name, clock)
    finally:
        watchdog.cancel()


def test_a_firing_that_only_takes_time_keeps_its_branch_under_way(tmp_path: Path) -> None:
    # An action that takes no token and whose output goes nowhere, with a
    # delay: its firing moves nothing but the clock of its actor. The count
    # of what moves in the run did not see it, and the run ended before the
    # branch did (the actor after the if never fired).
    calls: list[str] = []

    @task
    class Poll:
        _n: int = 0

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=minutes(5))
        @guard(lambda self: self._n < 1)
        def go(self) -> Any:
            self._n += 1
            calls.append("poll")
            return "polled"

    @task
    class After:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            calls.append("after")
            return ctx.tag

    @workflow(outputs={"Done": Any})
    def flow() -> None:
        branch = if_(True)
        with branch.then:
            Poll()
        after = After()
        connect(branch.out, after.In)
        connect(after.Out, "Done")

    for workers in (1, 4):
        calls.clear()
        outputs = run(flow, out_dir=str(tmp_path), run_id=f"r{workers}", max_workers=workers)
        start = _journal(tmp_path / f"r{workers}")[0]["start"]
        # The if ends when its branch does: five minutes after the start.
        assert calls == ["poll", "after"]
        assert outputs["Done"] == [start + 300 * SECOND]


def test_a_nested_workflow_runs_in_time_as_it_would_laid_flat(tmp_path: Path) -> None:
    # A slow actor inside a nested workflow kept the workflow's firing under
    # way, and the workflow took no token meanwhile: the quick actor beside
    # it waited for the slow one, and with `until` lost what it never got.
    Quick, Slow = _pass(), _pass(hours(2.5))

    @task
    class Jobs:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def give(self, tick: Tick) -> str:
            return f"job{tick.index}"

    @workflow(inputs={"In": str}, outputs={"Quick": Any, "Slow": Any})
    def child() -> None:
        q = Quick()
        s = Slow()
        connect("In", q.In)
        connect("In", s.In)
        connect(q.Out, "Quick")
        connect(s.Out, "Slow")

    @workflow(outputs={"Quick": Any, "Slow": Any})
    def nested() -> None:
        t = Hourly()
        jobs = Jobs()
        c = child()
        connect(t.Tick, jobs.In)
        connect(jobs.Out, c.In)
        connect(c.Quick, "Quick")
        connect(c.Slow, "Slow")

    @workflow(outputs={"Quick": Any, "Slow": Any})
    def flat() -> None:
        t = Hourly()
        jobs = Jobs()
        q = Quick()
        s = Slow()
        connect(t.Tick, jobs.In)
        connect(jobs.Out, q.In)
        connect(jobs.Out, s.In)
        connect(q.Out, "Quick")
        connect(s.Out, "Slow")

    expected = {"Quick": [f"job{n}" for n in range(8)], "Slow": ["job0", "job1"]}
    for workers in (1, 4):
        laid_flat = run(
            flat,
            out_dir=str(tmp_path),
            run_id=f"flat{workers}",
            until=hours(8.25),
            max_workers=workers,
        )
        in_a_workflow = run(
            nested,
            out_dir=str(tmp_path),
            run_id=f"nested{workers}",
            until=hours(8.25),
            max_workers=workers,
        )
        assert laid_flat == expected and in_a_workflow == expected, workers


def test_counted_ticks_are_given_in_the_order_of_their_tags(tmp_path: Path) -> None:
    # `activations` says how many ticks a run gives, so it says which: the
    # first ones in time. Late ticks were given a timer at a turn (five of
    # each here, where eight and two are due), and between two workflows
    # that each hold a timer the last one went to the worker that came first.
    @timer(every=seconds(0.02))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @timer(every=seconds(0.08))
    class Slow:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Busy:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        # A firing that is measured, and takes long enough for every tick of
        # the run to be late when it ends.
        @action(consumes={}, produces={"Out": 1}, delay=None)
        @guard(lambda self: not self._done)
        def work(self) -> Any:
            self._done = True
            time.sleep(0.3)
            return "worked"

    Seen = _pass()

    @workflow(outputs={"Out": Any})
    def beat() -> None:
        s = Slow()
        connect(s.Tick, "Out")

    def late(nested: bool) -> Any:
        @workflow(outputs={"F": Any, "S": Any})
        def flow() -> None:
            Busy()
            f = Fast()
            s = beat() if nested else Slow()
            a = Seen()
            b = Seen()
            connect(f.Tick, a.In)
            connect(s.Out if nested else s.Tick, b.In)
            connect(a.Out, "F")
            connect(b.Out, "S")

        return flow

    for nested in (False, True):
        for workers in (1, 4):
            name = f"late{int(nested)}{workers}"
            outputs = run(
                late(nested),
                out_dir=str(tmp_path),
                run_id=name,
                activations=10,
                max_workers=workers,
            )
            assert outputs == {"F": list(range(8)), "S": [0, 1]}, name
            given = [
                (entry["actor"].split("/")[-1], round((entry["end"] - header["start"]) / 20_000))
                for header, entries in [_journal(tmp_path / name)]
                for entry in entries
                if entry["actor"].split("/")[-1] in ("f", "s")
            ]
            # Each at its time, the fast one first where two fall together.
            assert given == [
                ("f", 1), ("f", 2), ("f", 3), ("f", 4), ("s", 4),
                ("f", 5), ("f", 6), ("f", 7), ("f", 8), ("s", 8),
            ], name  # fmt: skip

    @workflow(outputs={"A": Any, "B": Any})
    def two() -> None:
        a = beat()
        b = beat()
        connect(a.Out, "A")
        connect(b.Out, "B")

    for trial in range(8):
        outputs = run(
            two, out_dir=str(tmp_path), run_id=f"two{trial}", activations=1, max_workers=4
        )
        assert [tick.index for tick in outputs["A"]] == [0] and outputs["B"] is None, trial
        trace = json.loads((tmp_path / f"two{trial}" / "run.wf-queues.json").read_text())
        # Each workflow has the one firing of a workflow with no inputs, and
        # the first a second one, for its tick. The other has no step for a
        # firing that a tick it did not get would have started. The two first
        # firings run side by side, so which is traced first is not fixed.
        stepped = [step["actorInstanceName"] for step in trace["steps"]]
        assert sorted(stepped) == ["a", "a", "b"], (trial, stepped)


def test_a_cycle_with_no_delay_meets_the_step_limit_beside_a_timer(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # On the wall clock the limit is on the firings of one actor at one tag:
    # the ticks of a timer beside it, each at a later tag, neither hide a
    # cycle that never ends nor are taken for one.
    @timer(every=seconds(0.05))
    class Often:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Ping:
        class Ports:
            Kick = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"Kick": 1}, produces={"Out": 1})
        def start(self, x: int) -> int:
            return x

        @action(consumes={"Back": 1}, produces={"Out": 1})
        def go(self, x: int) -> int:
            return x + 1

    Pong, Seen = _pass(), _pass()

    @workflow(inputs={"In": int}, outputs={"Ticks": Any})
    def flow() -> None:
        t = Often()
        seen = Seen()
        a = Ping()
        b = Pong()
        connect(t.Tick, seen.In)
        connect(seen.Out, "Ticks")
        connect("In", a.Kick)
        connect(a.Out, b.In)
        connect(b.Out, a.Back)

    monkeypatch.setattr(runner, "MAX_STEPS", 100)
    began = time.perf_counter()
    with pytest.raises(RuntimeError, match="at one instant — possible infinite loop"):
        wall_run(
            flow,
            inputs={"In": 0},
            out_dir=str(tmp_path),
            run_id="r",
            until=seconds(30),
            max_workers=1,
        )
    # Well before the run ends: it is the cycle that is seen, not `until`.
    assert time.perf_counter() - began < 15


def test_what_a_timer_and_a_stop_take_is_checked(tmp_path: Path) -> None:
    # "24:00" is midnight for one version of Python and an error for another.
    with pytest.raises(ValueError, match='written "HH:MM"'):
        timer_spec(at="24:00", every=None, tz="UTC", what="@timer")
    with pytest.raises(TypeError, match=r"run\(stop=...\) takes a threading.Event"):
        run(_ticking([]), out_dir=str(tmp_path), run_id="r", activations=1, stop="yes")


# ── What a busy run kept waiting, and what it took for a loop ─────────────


def _busy_once(pause: float, ended: list[Any]) -> Any:
    """A source whose one firing takes *pause* seconds of real time on a
    worker, and notes in *ended* that it is over."""

    @task
    class Busy:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def once(self) -> int:
            self._done = True
            time.sleep(pause)
            ended.append("busy")
            return 1

    return Busy


def _beat_every(period: float) -> Any:
    """A workflow that holds a timer, and gives its ticks."""

    @timer(every=seconds(period))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"Out": Any})
    def beat() -> None:
        f = Fast()
        connect(f.Tick, "Out")

    return beat


def test_a_timer_in_a_nested_workflow_ticks_while_a_long_firing_runs(tmp_path: Path) -> None:
    # A workflow nested in the run holds a timer, and one firing at the top
    # takes half a second on a worker. A tick that was due in the nested
    # workflow and not given yet stayed the earliest thing the run waited
    # for: nothing looked new to the scheduler, which asked the workflow
    # again only at an event, and its ticks came when the long firing ended.
    ended: list[Any] = []
    during: list[int] = []

    @task
    class Count:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> int:
            if not ended:
                during.append(tick.index)
            return tick.index

    Busy, beat = _busy_once(0.5, ended), _beat_every(0.025)

    @workflow(outputs={"Out": Any, "Busy": Any})
    def flow() -> None:
        b = beat()
        c = Count()
        z = Busy()
        connect(b.Out, c.In)
        connect(c.Out, "Out")
        connect(z.Out, "Busy")

    wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(0.6), max_workers=4)

    # Nineteen ticks are due while the long firing runs, where none was
    # taken before it ended.
    assert len(during) >= 5


def test_a_token_released_beside_a_nested_timer_is_not_held_behind_its_tick(
    tmp_path: Path,
) -> None:
    # The same tick hid whatever came due behind it. The join has one token
    # at once and the other 0.1 s later: asked before that, it had nothing
    # to fire, and such an actor is asked again when the earliest time the
    # run waits for changes. With a tick always due in the nested workflow,
    # that time stood still, and the join fired when the long firing ended.
    # The token is released between two ticks (at 0.08 and 0.12 s): released
    # at the time of a tick, the join was asked in time now and then.
    order: list[Any] = []

    @task
    class Join:
        class Ports:
            A = Port[Any](direction="in")
            B = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        def join(self, a: Any, b: Any) -> Any:
            order.append("join")
            return (a, b)

    @task
    class One:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def emit(self) -> int:
            self._done = True
            return 1

    Busy, beat, Seen = _busy_once(0.6, order), _beat_every(0.04), _pass()

    @workflow(outputs={"Out": Any, "Busy": Any, "Beat": Any})
    def flow() -> None:
        s = One()
        j = Join()
        z = Busy()
        b = beat()
        k = Seen()
        connect(s.Out, j.B)
        connect(s.Out, j.A, after=seconds(0.1))
        connect(j.Out, "Out")
        connect(z.Out, "Busy")
        connect(b.Out, k.In)
        connect(k.Out, "Beat")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(0.7), max_workers=4)

    assert outputs["Out"] == [(1, 1)]
    # At 0.1 s, half a second before the long firing ends.
    assert order == ["join", "busy"]


def test_a_pipeline_that_is_never_quiet_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The limit of steps counted the firings between two moments the run was
    # quiet. A timer feeds two stages here, each busy for three quarters of
    # its period: one is always in flight when the next tick comes, the run
    # is never quiet, and the count never started again. A run in good
    # health met "possible infinite loop" after a number of ticks.
    monkeypatch.setattr(runner, "MAX_STEPS", 20)

    @timer(every=seconds(0.02))
    class Often:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Stage:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        # Real time, and none of the run's.
        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any) -> Any:
            time.sleep(0.015)
            return x

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = Often()
        a = Stage()
        b = Stage()
        connect(t.Tick, a.In)
        connect(a.Out, b.In)
        connect(b.Out, "Out")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(0.6), max_workers=4)

    # The ticks at 0.02 .. 0.58 s, three steps each: four times the limit.
    assert [tick.index for tick in outputs["Out"]] == list(range(29))


def test_a_task_that_feeds_itself_with_a_short_delay_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A poll written as a cycle with a delay, and not with a timer. The run
    # waits between two rounds, but a wait of less than a second was not the
    # run being idle, and the count of steps never started again: the poll
    # met the limit, a step a round.
    monkeypatch.setattr(runner, "MAX_STEPS", 20)

    @task
    class Poll:
        class Ports:
            Kick = Port[int](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")
            Loop = Port[int](direction="out")

        @action(consumes={"Kick": 1}, produces={"Loop": 1})
        def start(self, x: int) -> int:
            return x

        @action(consumes={"Back": 1}, produces={"Loop": 1, "Out": 1}, delay=seconds(0.01))
        def go(self, x: int) -> tuple[int, int]:
            return x + 1, x + 1

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        p = Poll()
        connect("In", p.Kick)
        connect(p.Loop, p.Back)
        connect(p.Out, "Out")

    outputs = wall_run(
        flow,
        inputs={"In": 0},
        out_dir=str(tmp_path),
        run_id="r",
        until=seconds(0.8),
        max_workers=2,
    )

    # A round every hundredth of a second: four times the limit.
    assert outputs["Out"] == list(range(1, 81))


def test_a_run_that_catches_up_with_late_ticks_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A machine that slept: the time of day jumps a hundred seconds forward
    # under a timer that ticks every second. The run gives the ticks it
    # missed one after the other, and is never quiet until it has caught up:
    # the count of steps did not start again between them, and enough missed
    # ticks met the limit.
    monkeypatch.setattr(runner, "MAX_STEPS", 50)
    slept = {"for": 0}
    real_now = _time_runtime.now
    monkeypatch.setattr(_time_runtime, "now", lambda: real_now() + slept["for"])

    @timer(every=seconds(1))
    class Each:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Sleeps:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        # Fires once the run has started, and the time of day jumps.
        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def sleep(self) -> int:
            self._done = True
            slept["for"] = 100 * SECOND
            return 1

    Seen = _pass()

    @workflow(outputs={"Out": Any, "Slept": int})
    def flow() -> None:
        t = Each()
        seen = Seen()
        z = Sleeps()
        connect(t.Tick, seen.In)
        connect(seen.Out, "Out")
        connect(z.Out, "Slept")

    stop = threading.Event()
    watchdog = threading.Timer(20, stop.set)
    watchdog.start()
    try:
        outputs = wall_run(
            flow,
            out_dir=str(tmp_path),
            run_id="r",
            until=seconds(100.5),
            max_workers=4,
            stop=stop,
        )
    finally:
        watchdog.cancel()

    # A hundred ticks, two steps each: four times the limit.
    assert outputs["Out"] == list(range(100))


def test_until_ends_a_run_that_declares_no_time(tmp_path: Path) -> None:
    # No timer, no delay, no `after`: nothing in this workflow is later than
    # the clock, and nothing was compared with it, the end of the run
    # included. `until` was ignored, and all that a tool gave after it was
    # delivered.
    code = (
        "import sys, time; time.sleep(0.15); open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    request = tmp_path / "request.txt"
    request.write_text("request")

    @task
    class Requests:
        _n: int = 0

        class Ports:
            Out = Port[File](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 3)
        def emit(self) -> str:
            self._n += 1
            return str(request)

    @workflow(outputs={"Out": File(ext=".txt")})
    def flow() -> None:
        q = Requests()
        t = Sleeper()
        connect(q.Out, t.In)
        connect(t.Out, "Out")

    outputs = run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(0.25), max_workers=4)

    # The tool takes 0.15 s and more a request, one after the other: the
    # second answer is later than the end of the run, whatever the machine.
    assert len(outputs["Out"] or []) <= 1


def test_the_first_tick_of_a_time_of_day_in_the_hour_the_clocks_change() -> None:
    # Whether the time of day has passed on the day the run starts was read
    # from two times of day as they are written, and not as instants. In the
    # hour that autumn repeats, a run that starts at the second 02:15 was
    # given the first 02:30, three quarters of an hour before its start; and
    # after the hour that spring skips, a run that starts at 03:10 missed
    # the tick of that day, which 02:30 gives at 03:30.
    spec = timer_spec(at="02:30", every=None, tz="Europe/Zurich", what="@timer")

    def first_tick(start: str) -> str:
        epoch = tag_of(datetime.fromisoformat(start))
        tag = spec.tag(epoch, 0)
        assert tag >= epoch, start
        return Tick(tag, 0, spec.tz).time.isoformat()

    # Europe/Zurich went back from +02:00 to +01:00 on 31 October 2027.
    assert first_tick("2027-10-31T02:15:00+02:00") == "2027-10-31T02:30:00+02:00"
    assert first_tick("2027-10-31T02:15:00+01:00") == "2027-11-01T02:30:00+01:00"
    assert first_tick("2027-10-31T02:45:00+01:00") == "2027-11-01T02:30:00+01:00"
    # And forward from +01:00 to +02:00 on 28 March 2027, at 02:00.
    assert first_tick("2027-03-28T01:50:00+01:00") == "2027-03-28T03:30:00+02:00"
    assert first_tick("2027-03-28T03:10:00+02:00") == "2027-03-28T03:30:00+02:00"
    assert first_tick("2027-03-28T03:40:00+02:00") == "2027-03-29T02:30:00+02:00"


def test_hour_24_is_refused_wherever_it_is_written() -> None:
    # Hour 24 is the next midnight for one version of Python and an error
    # for another. It was refused only at the very start of a time of day:
    # behind a "T", and in the time a run ends at, the version decided.
    for at in ("T24:00", "T2400", "2400"):
        with pytest.raises(ValueError, match='written "HH:MM"'):
            timer_spec(at=at, every=None, tz="UTC", what="@timer")
    for until in (
        "2027-01-31T24:00:00+01:00",
        "2027-01-31 24:00:00+01:00",
        "2027-01-31T24+01:00",
        # Any one character may stand between the date and the time.
        "2027-01-31_24:00+01:00",
        "20270131T2400+0100",
    ):
        with pytest.raises(ValueError, match="--until takes a duration"):
            parse_until(until)
    # A 24 that is not the hour is no reason to refuse: a duration, the day
    # of the month, the minutes, the seconds, the zone.
    assert parse_until("24h") == timedelta(hours=24)
    for until in (
        "2026-12-24T10:00+01:00",
        "2026-12-24T00:24:24+00:24",
        "2024-12-24 23:24:24Z",
        # A date with no hyphens, and 24 for the minutes two places further
        # on than the hour of a date that has them.
        "20270131T1224Z",
        "20270131T002400+01:00",
        "2027-W05-1T00:24+01:00",
    ):
        try:
            lawful = datetime.fromisoformat(until.replace("Z", "+00:00"))
        except ValueError:
            # A form this version of Python does not read at all.
            continue
        assert parse_until(until) == lawful, until


def test_a_nested_timer_that_is_late_keeps_its_turn_among_counted_ticks(tmp_path: Path) -> None:
    # `activations` counts the ticks of the whole run, in the order of their
    # tags. On the wall clock with one worker, held by a long firing, the
    # workflow that holds the slow timer cannot be asked, and its ticks are
    # late, while the fast timer at the top gets its own on time. No test
    # held, on that clock, that the fast one waits its turn: if it does not,
    # it takes all ten.
    @timer(every=seconds(0.02))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    Busy, beat, Seen = _busy_once(0.3, []), _beat_every(0.08), _pass()

    @workflow(outputs={"F": Any, "S": Any})
    def flow() -> None:
        Busy()
        f = Fast()
        s = beat()
        a = Seen()
        b = Seen()
        connect(f.Tick, a.In)
        connect(s.Out, b.In)
        connect(a.Out, "F")
        connect(b.Out, "S")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=10, max_workers=1)

    # Eight fast ticks and two slow ones are the first ten in time.
    assert outputs == {"F": list(range(8)), "S": [0, 1]}


@pytest.mark.parametrize("turn", ["during", "after"])
def test_a_tick_that_waits_for_its_turn_is_not_held_behind_a_long_firing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, turn: str
) -> None:
    # With `activations` the ticks of the run go in the order of their tags,
    # and of the workflow for two at one tag. A timer at the top and one in a
    # nested workflow tick together here, the top one first: the nested
    # workflow finds its tick due and not its to give yet. Nothing tells it
    # when the top gives its own (that tick goes to an output of the run),
    # and its scheduler waits beside a firing of two seconds. A scheduler
    # with firings in flight reads its own timers again after its pass, for
    # either of two moments of the top's tick, each held here in turn:
    # - *during* the pass, after the nested workflow found its tick waiting
    #   and before it read its timers again: the tick is due, and its to
    #   give now, so the scheduler looks again at once;
    # - *after* the pass, once that reading found the tick waiting still: a
    #   tick that is due and not its turn has it look again 10 ms later.
    # Without the reading it waited for what it knew of when its pass began,
    # and the tick was given when the long firing ended. The patience of that
    # wait is raised to a minute, so that nothing else looks again in time.
    monkeypatch.setattr(runner, "_IN_FLIGHT_PATIENCE", 60.0)
    ended: list[Any] = []
    given: list[list[Any]] = []
    not_given: list[str] = []
    # The top may give its tick; the top has given it.
    may_give = threading.Event()
    top_gave = threading.Event()
    step_timer = runner._step_timer
    tick_to_give = runner._tick_to_give

    def first_due(actor: Any, plan: Any, name: str) -> bool:
        tag = runner._timer_next(plan, actor)
        index = int(getattr(actor.instance, "_wfpy_timer_index", 0))
        return actor.name == name and index == 0 and tag is not None and plan.clock.due(tag)

    def giving(actor: Any, plan: Any) -> bool:
        if first_due(actor, plan, "f") and not may_give.wait(timeout=1.5):
            not_given.append("the nested workflow never found its tick waiting")
        nested = first_due(actor, plan, "s")
        fired = step_timer(actor, plan)
        if actor.name == "f" and fired:
            top_gave.set()
        if nested and fired:
            # What had ended when the nested tick was given.
            given.append(list(ended))
        elif nested and turn == "during":
            may_give.set()
        return fired

    def reading(plan: Any, actor: Any) -> Any:
        # Only the reading of a scheduler with firings in flight, made in
        # `execute_plan` itself, and not that of `_step_timer` nor of the
        # checks of what is ready.
        again = sys._getframe(1).f_code.co_name == "execute_plan"
        if not (again and first_due(actor, plan, "s")):
            return tick_to_give(plan, actor)
        if turn == "during" and not top_gave.wait(timeout=1.5):
            not_given.append("the top never gave its tick")
        tag = tick_to_give(plan, actor)
        if turn == "after" and tag is None:
            may_give.set()
        return tag

    monkeypatch.setattr(runner, "_step_timer", giving)
    monkeypatch.setattr(runner, "_tick_to_give", reading)

    @timer(every=seconds(0.1))
    class Top:
        class Ports:
            Tick = Port[Tick](direction="out")

    @timer(every=seconds(0.1))
    class Nested:
        class Ports:
            Tick = Port[Tick](direction="out")

    Busy = _busy_once(2.0, ended)

    @workflow(outputs={"Ticks": Any, "Busy": Any})
    def inner() -> None:
        s = Nested()
        z = Busy()
        connect(s.Tick, "Ticks")
        connect(z.Out, "Busy")

    @workflow(outputs={"F": Any, "S": Any, "Busy": Any})
    def flow() -> None:
        f = Top()
        n = inner()
        connect(f.Tick, "F")
        connect(n.Ticks, "S")
        connect(n.Busy, "Busy")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=2, max_workers=4)

    assert not_given == []
    assert [tick.index for tick in outputs["F"]] == [0]
    assert [tick.index for tick in outputs["S"]] == [0]
    # Given at 0.1 s, while the long firing still ran (until 2 s).
    assert given == [[]]


def test_a_workflow_that_holds_a_long_delay_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: Any
) -> None:
    # The clock of a nested workflow is the latest clock of the actors in
    # it. One of them here has a delay of an hour, so that clock stands an
    # hour ahead while the workflow goes on firing, once for every tick it
    # handles, and the run is never quiet between two ticks (the stage after
    # it takes longer than the period): many firings of one actor at one tag
    # with no wait between them, and no cycle. A nested workflow is not
    # counted in the limit of steps on the wall clock; a cycle through it
    # goes through an actor that is.
    monkeypatch.setattr(runner, "MAX_STEPS", 15)

    @timer(every=seconds(0.02))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Note:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> int:
            return tick.index

    @task
    class Stage:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, index: int) -> int:
            time.sleep(0.03)
            return index

    @task
    class Daily:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1}, delay=hours(1))
        def go(self, tick: Tick) -> None:
            return None

    @workflow(outputs={"Out": Any})
    def child() -> None:
        t = Fast()
        n = Note()
        d = Daily()
        connect(t.Tick, n.In)
        connect(n.Out, "Out")
        connect(t.Tick, d.In)

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        c = child()
        s = Stage()
        connect(c.Out, s.In)
        connect(s.Out, "Out")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(1), max_workers=4)

    # A tick every 20 ms and a stage of 30 ms for a second: some thirty go
    # through, twice the limit of 15.
    assert len(outputs["Out"]) > 20


def test_a_run_taken_up_again_at_a_step_keeps_its_end(tmp_path: Path) -> None:
    # As `test_until_ends_a_run_that_declares_no_time`, then the same run
    # taken up again at one of its steps. It is not given `until` again: it
    # reads it in the journal's header, and it must be a timed run for that
    # as the first one was, or it delivers what comes after its end.
    code = (
        "import sys, time; time.sleep(0.15); open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    request = tmp_path / "request.txt"
    request.write_text("request")

    @task
    class Requests:
        _n: int = 0

        class Ports:
            Out = Port[File](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._n < 3)
        def emit(self) -> str:
            self._n += 1
            return str(request)

    @workflow(outputs={"Out": File(ext=".txt")})
    def flow() -> None:
        q = Requests()
        t = Sleeper()
        connect(q.Out, t.In)
        connect(t.Out, "Out")

    for clock in ("logical", "wall"):
        out = tmp_path / clock
        wall_run(
            flow, out_dir=str(out), run_id="r", until=seconds(0.25), clock=clock, max_workers=4
        )
        outputs = wall_run(
            flow, out_dir=str(out), run_id="s", resume_from=str(out / "r"), at_step=1, max_workers=4
        )

        assert len(outputs["Out"] or []) <= 1, clock


def test_a_tick_is_on_time_after_one_given_while_its_consumer_is_busy(tmp_path: Path) -> None:
    # The wait while firings are in flight is bounded by what was still to
    # come when the pass began. A pass that gives a tick read that tick as
    # due, so the next one was in neither, and with the consumer busy (no
    # event) the pass slept its tenth of a second: a timer of 20 ms gave six
    # ticks in 0.6 s. The wait reads the next tick of the plan's timers
    # again, after the pass gave its own.
    @timer(every=seconds(0.02))
    class Fast:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Slow:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1})
        def go(self, tick: Tick) -> None:
            if tick.index == 0:
                time.sleep(0.6)

    @workflow
    def flow() -> None:
        t = Fast()
        s = Slow()
        connect(t.Tick, s.In)

    wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(0.9), max_workers=4)

    header, entries = _journal(tmp_path / "r")
    given = [(e["wall"] - header["start"]) / SECOND for e in entries if e["actor"] == "t"]
    # Thirty ticks are due while the first firing sleeps; six were given.
    assert len([at for at in given if at <= 0.6]) >= 20


# ── The step limit in a branch, and beside what never lets the run wait ───


def _cycle_in(control: str, delay: timedelta | None = None) -> Any:
    """A workflow whose if (or whose loop) holds two tasks that feed each
    other for ever, each lap taking *delay*."""

    @task
    class Start:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def once(self) -> Any:
            self._done = True
            return ["go"]

    @task
    class Ping:
        class Ports:
            Kick = Port[Any](direction="in")
            Back = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"Kick": 1}, produces={"Out": 1})
        def start(self, x: Any) -> int:
            return 0

        @action(consumes={"Back": 1}, produces={"Out": 1}, delay=delay)
        def go(self, x: int) -> int:
            return x + 1

    Pong = _pass()

    if control == "if":

        @workflow
        def flow() -> None:
            s = Start()
            branch = if_(None)
            with branch.then:
                a = Ping()
                b = Pong()
                connect(s.Out, a.Kick)
                connect(a.Out, b.In)
                connect(b.Out, a.Back)
            connect(s.Out, branch.cond)

        return flow

    @workflow
    def flow() -> None:
        s = Start()
        each = loop(None)
        with each:
            a = Ping()
            b = Pong()
            connect(each.item, a.Kick)
            connect(a.Out, b.In)
            connect(b.Out, a.Back)
        connect(s.Out, each.iter)

    return flow


@pytest.mark.parametrize("control", ["if", "loop"])
@pytest.mark.parametrize("time_of_run", ["none", "logical", "wall"])
def test_a_cycle_inside_a_branch_or_a_body_meets_the_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, control: str, time_of_run: str
) -> None:
    # The limit of steps was not applied inside the branch of an if or the
    # body of a loop: a cycle there ran for ever, with no error. In a run
    # with no time and on the logical clock it is the count of the firings
    # of one branch or one iteration (kept over the waits of that firing: on
    # the logical clock each lap of a cycle with a delay is a wait). On the
    # wall clock it is the count of one actor at one tag, as outside.
    monkeypatch.setattr(runner, "MAX_STEPS", 200)
    stop = threading.Event()
    watchdog = threading.Timer(20, stop.set)
    watchdog.start()
    try:
        if time_of_run == "none":
            with pytest.raises(RuntimeError, match=r"steps inside \S+ — possible infinite loop"):
                wall_run(
                    _cycle_in(control), out_dir=str(tmp_path), run_id="r", max_workers=1, stop=stop
                )
        elif time_of_run == "logical":
            with pytest.raises(RuntimeError, match=r"steps inside \S+ — possible infinite loop"):
                run(
                    _cycle_in(control, seconds(1)),
                    out_dir=str(tmp_path),
                    run_id="r",
                    max_workers=1,
                    stop=stop,
                )
        else:
            with pytest.raises(RuntimeError, match="at one instant — possible infinite loop"):
                wall_run(
                    _cycle_in(control),
                    out_dir=str(tmp_path),
                    run_id="r",
                    until=seconds(30),
                    max_workers=1,
                    stop=stop,
                )
    finally:
        watchdog.cancel()


def test_each_iteration_of_a_loop_has_its_own_count_of_steps(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The count inside a body is of one iteration: five iterations of four
    # firings each are twenty firings, under a limit of twelve.
    monkeypatch.setattr(runner, "MAX_STEPS", 12)
    Stage = _pass()

    @task
    class Items:
        _done: bool = False

        class Ports:
            Out = Port[list](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def emit(self) -> Any:
            self._done = True
            return [1, 2, 3, 4, 5]

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        items = Items()
        each = loop(None)
        with each:
            a = Stage()
            b = Stage()
            c = Stage()
            d = Stage()
            connect(each.item, a.In)
            connect(a.Out, b.In)
            connect(b.Out, c.In)
            connect(c.Out, d.In)
            connect(d.Out, "Out")
        connect(items.Out, each.iter)

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", max_workers=1)
    assert outputs["Out"] == [1, 2, 3, 4, 5]


@pytest.mark.parametrize("workers", [1, 4])
def test_work_a_timer_feeds_into_a_branch_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    # No timer stands inside an if, so periodic work in a branch is fed from
    # a timer outside. Two stages of 0.6 of the period each: when a tick
    # comes, the one before it is still in the second stage, so the branch
    # is under way from one tick to the next and its firing never ends. The
    # count of that one firing grew over the whole run and ended it with
    # "possible infinite loop" (the same two stages outside an if ran). It
    # starts again at each tick, as the count of the plan does.
    monkeypatch.setattr(runner, "MAX_STEPS", 40)
    Stage = _pass(seconds(0.6))

    @timer(every=seconds(1))
    class Every:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        t = Every()
        branch = if_(None)
        with branch.then:
            a = Stage()
            b = Stage()
            connect(t.Tick, a.In)
            connect(a.Out, b.In)
            connect(b.Out, "Out")
        connect(t.Tick, branch.cond)

    # 150 ticks are 300 firings in the branch, under a limit of 40.
    outputs = run(
        flow, out_dir=str(tmp_path), run_id="r", until=seconds(150.5), max_workers=workers
    )
    assert len(outputs["Out"]) == 149


def test_a_task_with_no_input_that_waits_for_the_outside_is_not_taken_for_a_loop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A task with no input fires at one tag, whenever its guard lets it: here
    # each time something outside the run has put an item in a box. Beside a
    # firing that takes a second, the run never waits, and the limit of
    # steps counted every one of those firings: a run in good health met
    # "possible infinite loop". Between two of them the task was asked and
    # had nothing to fire, which no cycle has: the count starts again there.
    monkeypatch.setattr(runner, "MAX_STEPS", 10)
    box: list[int] = []
    seen: list[Any] = []
    Busy = _busy_once(1.0, seen)

    @timer(every=seconds(0.005))
    class Often:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class Ticks:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1})
        def go(self, tick: Tick) -> None:
            return None

    @task
    class Poll:
        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: bool(box))
        def take(self) -> int:
            seen.append("poll")
            return box.pop()

    @workflow(outputs={"Out": Any, "Done": Any})
    def flow() -> None:
        t = Often()
        ticks = Ticks()
        busy = Busy()
        p = Poll()
        connect(t.Tick, ticks.In)
        connect(busy.Out, "Done")
        connect(p.Out, "Out")

    over = threading.Event()

    def feed() -> None:
        # One item at a time, some ticks after the box was seen empty: the
        # task is asked in between (each tick is progress), and finds
        # nothing.
        count = 0
        while not over.is_set():
            if not box:
                time.sleep(0.03)
                box.append(count)
                count += 1
            time.sleep(0.001)

    feeder = threading.Thread(target=feed, daemon=True)
    feeder.start()
    try:
        outputs = wall_run(
            flow, out_dir=str(tmp_path), run_id="r", until=seconds(1.3), max_workers=4
        )
    finally:
        over.set()
        feeder.join()

    # More firings than the limit while the long one was in flight, with no
    # wait of the run between them.
    assert seen.index("busy") > 2 * 10
    assert outputs["Out"] == list(range(len(outputs["Out"])))


def test_a_source_that_never_stops_still_meets_the_step_limit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # What the rule above must not let through: a task with no input that
    # always has something to fire is never asked in vain. The error names
    # the task itself. The sink behind it is counted on its own and would
    # meet the limit too, never before the task: it alone met it when the
    # count of the task started again after each of its firings.
    monkeypatch.setattr(runner, "MAX_STEPS", 100)

    @task
    class Flood:
        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        def more(self) -> int:
            return 1

    Sink = _pass()

    @workflow
    def flow() -> None:
        f = Flood()
        s = Sink()
        connect(f.Out, s.In)

    began = time.perf_counter()
    with pytest.raises(
        RuntimeError,
        match=re.escape("at one instant — possible infinite loop. Last actor: f") + "$",
    ):
        wall_run(flow, out_dir=str(tmp_path), run_id="r", until=seconds(30), max_workers=4)
    assert time.perf_counter() - began < 15
