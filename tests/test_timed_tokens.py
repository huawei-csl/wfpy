"""Time on tokens, phase 1: the tags are carried (docs/proposals/timed-tokens.md).

Every token has a tag, a time in microseconds. A firing starts at the latest
tag among the tokens it takes, or at its actor's clock when that is later, and
ends after its delay; what it produces carries the end. What these check is
the rule itself, where a tag crosses a boundary (a nested workflow, a loop, an
if), and that the journal and the checkpoint keep the tags: a replay
reproduces them, and a resumed run carries on in the time of the run it
resumes.

They run on the logical clock (``run`` below), where a delay of an hour takes
no time. What the clock of a run does with a tag (a token held, an actor busy,
a timer) is ``tests/test_run_clock.py``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import pytest

from wfpy import (
    File,
    Port,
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
    tool,
    workflow,
)
from wfpy import run as wall_run
from wfpy._time_runtime import duration_us, tag_of, time_of
from wfpy.runner import Queue, _atomic_firing, _build_workflow_graph, build_plan, execute_plan

SECOND = 1_000_000  # a tag counts microseconds


def run(*args: Any, **kwargs: Any) -> Any:
    """A run on the logical clock: a delay of ten minutes takes no time here."""
    kwargs.setdefault("clock", "logical")
    return wall_run(*args, **kwargs)


@task
class Count:
    """Emits 1, 2, 3, one per firing, each firing taking no time."""

    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def emit(self) -> int:
        self._n += 1
        return self._n


def _stamp(seen: list[tuple[Any, int]]) -> Any:
    """A task that passes its token on and notes the tag it fired at."""

    @task
    class Stamp:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: Any, ctx: Any) -> Any:
            seen.append((x, ctx.tag))
            return x

    return Stamp


def _slow(delay: timedelta, seen: list[tuple[Any, int]] | None = None) -> Any:
    """A task whose firing takes *delay*."""

    @task
    class Slow:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=delay)
        def go(self, x: int, ctx: Any) -> int:
            if seen is not None:
                seen.append((x, ctx.tag))
            return x

    return Slow


def _journal(run_dir: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    text = (run_dir / "run.wf-journal.jsonl").read_text()
    lines = [json.loads(line) for line in text.splitlines()]
    return lines[0]["header"], lines[1:]


def _since(start: int, seen: list[tuple[Any, int]]) -> list[tuple[Any, float]]:
    """*seen* with each tag as seconds since *start*."""
    return [(value, (tag - start) / SECOND) for value, tag in seen]


# ── The rule ──────────────────────────────────────────────────────────────


def test_a_workflow_without_time_stays_at_the_start_of_the_run(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    Stamp = _stamp(seen)

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        s = Stamp()
        connect(c.Out, s.In)
        connect(s.Out, "Out")

    before = tag_of(datetime.now(timezone.utc))
    assert run(flow, out_dir=str(tmp_path), run_id="r")["Out"] == [1, 2, 3]
    after = tag_of(datetime.now(timezone.utc))

    header, entries = _journal(tmp_path / "r")
    assert header["version"] == 2
    assert before <= header["start"] <= after
    # No delay anywhere: every firing starts and ends when the run started.
    assert [tag for _value, tag in seen] == [header["start"]] * 3
    assert {(e["start"], e["end"]) for e in entries} == {(header["start"], header["start"])}
    assert all(before <= e["wall"] <= after for e in entries)


@pytest.mark.parametrize("workers", [1, None])
def test_a_delay_spaces_the_firings_of_an_actor(tmp_path: Path, workers: int | None) -> None:
    at_slow: list[tuple[Any, int]] = []
    seen: list[tuple[Any, int]] = []
    Slow, Stamp = _slow(seconds(2), at_slow), _stamp(seen)

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        w = Slow()
        s = Stamp()
        connect(c.Out, w.In)
        connect(w.Out, s.In)
        connect(s.Out, "Out")

    run(flow, out_dir=str(tmp_path), run_id="r", max_workers=workers)
    start = _journal(tmp_path / "r")[0]["start"]

    # The three tokens are there from the start; the actor is busy two
    # seconds with each, so its firings start at 0, 2 and 4, and what it
    # produces arrives at 2, 4 and 6. The same with one worker and with many.
    assert _since(start, at_slow) == [(1, 0.0), (2, 2.0), (3, 4.0)]
    assert _since(start, seen) == [(1, 2.0), (2, 4.0), (3, 6.0)]


def test_after_is_latency_on_the_edge(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    Stamp = _stamp(seen)

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        s = Stamp()
        connect(c.Out, s.In, after=minutes(10))
        connect(s.Out, "Out")

    run(flow, out_dir=str(tmp_path), run_id="r")
    header, entries = _journal(tmp_path / "r")

    assert _since(header["start"], seen) == [(1, 600.0), (2, 600.0), (3, 600.0)]
    # The producer is free meanwhile: its own clock has not moved.
    assert {e["end"] for e in entries if e["actor"] == "c"} == {header["start"]}


def test_a_join_fires_at_the_later_of_its_tokens(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    Slow = _slow(seconds(5))

    @task
    class Join:
        class Ports:
            A = Port[int](direction="in")
            B = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        def go(self, a: int, b: int, ctx: Any) -> int:
            seen.append((a + b, ctx.tag))
            return a + b

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        w = Slow()
        j = Join()
        connect("In", w.In)
        connect("In", j.B)
        connect(w.Out, j.A)
        connect(j.Out, "Out")

    assert run(flow, inputs={"In": 4}, out_dir=str(tmp_path), run_id="r")["Out"] == [8]
    start = _journal(tmp_path / "r")[0]["start"]
    assert _since(start, seen) == [(8, 5.0)]


def test_an_action_reads_the_time_of_its_firing(tmp_path: Path) -> None:
    read: list[tuple[int, datetime, timedelta]] = []

    @task
    class Read:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: int, ctx: Any) -> int:
            read.append((ctx.tag, ctx.time, ctx.lateness))
            return x

    @workflow(inputs={"In": int, "Later": int}, outputs={"Out": int})
    def flow() -> None:
        now = Read()
        later = Read()
        connect("In", now.In)
        connect("Later", later.In, after=hours(1))
        connect(now.Out, "Out")
        connect(later.Out, "Out")

    run(flow, inputs={"In": 1, "Later": 2}, out_dir=str(tmp_path), run_id="r", max_workers=1)
    start = _journal(tmp_path / "r")[0]["start"]
    (tag, time, lateness), (later_tag, later_time, later_lateness) = sorted(read)

    assert tag == start and time == time_of(start) and time.tzinfo is not None
    assert later_tag == start + 3600 * SECOND and later_time - time == timedelta(hours=1)
    # Lateness is read on the clock of the run. On the logical clock a firing
    # happens at its own time, an hour later as well as at the start.
    assert lateness == later_lateness == timedelta(0)


def _sleeper(tmp_path: Path) -> Any:
    """A tool that takes a fifth of a second and writes what it was given."""
    code = (
        "import sys, time; time.sleep(0.2); "
        "open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Sleeper:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    return Sleeper


def _tool_flow(tmp_path: Path, seen: list[tuple[Any, int]]) -> Any:
    Sleeper, Stamp = _sleeper(tmp_path), _stamp(seen)

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": File(ext=".txt")})
    def flow() -> None:
        t = Sleeper()
        s = Stamp()
        connect("In", t.In)
        connect(t.Out, s.In)
        connect(s.Out, "Out")

    return flow


def _payload(tmp_path: Path) -> str:
    path = tmp_path / "payload.txt"
    path.write_text("payload")
    return str(path)


def test_a_tool_takes_the_time_it_ran(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    flow = _tool_flow(tmp_path, seen)

    run(flow, inputs={"In": _payload(tmp_path)}, out_dir=str(tmp_path / "out"), run_id="r")
    header, entries = _journal(tmp_path / "out" / "r")
    (fired,) = [e for e in entries if e["actor"] == "t"]

    # Nobody declared how long the tool takes: its firing lasts what it took
    # on the wall clock, and the task after it starts when it ended.
    assert fired["start"] == header["start"]
    assert 0.2 * SECOND <= fired["end"] - fired["start"] < 60 * SECOND
    assert [tag for _value, tag in seen] == [fired["end"]]


# ── Boundaries ────────────────────────────────────────────────────────────


def test_a_nested_workflow_passes_the_tags_along(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    Slow, Stamp = _slow(seconds(2)), _stamp(seen)

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def child() -> None:
        w = Slow()
        connect("In", w.In)
        connect(w.Out, "Out")

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        inner = child()
        s = Stamp()
        connect(c.Out, inner.In, after=seconds(1))
        connect(inner.Out, s.In)
        connect(s.Out, "Out")

    assert run(flow, out_dir=str(tmp_path), run_id="r", max_workers=1)["Out"] == [1, 2, 3]
    start = _journal(tmp_path / "r")[0]["start"]
    # In at 1 (the edge), then the actor inside spaces them: 3, 5, 7.
    assert _since(start, seen) == [(1, 3.0), (2, 5.0), (3, 7.0)]


def test_a_loop_runs_its_iterations_one_after_the_other(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    done: list[tuple[Any, int]] = []
    Slow, Stamp, Done = _slow(seconds(2), seen), _stamp([]), _stamp(done)

    @workflow(outputs={"Out": int, "Done": int})
    def flow() -> None:
        lp = loop([1, 2, 3])
        with lp:
            w = Slow()
            s = Stamp()
            connect(lp.item, w.In)
            connect(w.Out, s.In)
            connect(s.Out, "Out")
        d = Done()
        connect(lp.out, d.In)
        connect(d.Out, "Done")

    assert run(flow, out_dir=str(tmp_path), run_id="r")["Out"] == [1, 2, 3]
    start = _journal(tmp_path / "r")[0]["start"]
    # An iteration starts where the one before it ended, and the loop is over
    # when the last one is.
    assert _since(start, seen) == [(1, 0.0), (2, 2.0), (3, 4.0)]
    assert _since(start, done) == [(None, 6.0)]


def test_an_if_ends_when_its_branch_does(tmp_path: Path) -> None:
    done: list[tuple[Any, int]] = []
    Slow, Done = _slow(seconds(3)), _stamp(done)

    @task
    class Yes:
        _sent: bool = False

        class Ports:
            Out = Port[bool](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=seconds(1))
        @guard(lambda self: not self._sent)
        def emit(self) -> bool:
            self._sent = True
            return True

    @workflow(inputs={"In": int}, outputs={"Out": int, "Done": bool})
    def flow() -> None:
        y = Yes()
        cond = if_(None)
        connect(y.Out, cond.cond)
        with cond.then:
            w = Slow()
            connect("In", w.In)
            connect(w.Out, "Out")
        d = Done()
        connect(cond.out, d.In)
        connect(d.Out, "Done")

    outputs = run(flow, inputs={"In": 7}, out_dir=str(tmp_path), run_id="r")
    assert outputs["Out"] == [7] and outputs["Done"] == [True]
    start = _journal(tmp_path / "r")[0]["start"]
    # The condition arrives at 1; the branch's actor, fed from the start, ends
    # at 3; the if is over at the later of the two.
    assert _since(start, done) == [(True, 3.0)]


def test_a_loop_and_an_if_take_the_time_of_a_nested_workflow(tmp_path: Path) -> None:
    # The actor that takes time is inside a nested workflow, which has no
    # firing of its own to read a clock from: the loop and the if still end
    # when it does.
    at_slow: list[tuple[Any, int]] = []
    done: list[tuple[Any, int]] = []
    Slow, Done = _slow(seconds(2), at_slow), _stamp(done)

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def child() -> None:
        w = Slow()
        connect("In", w.In)
        connect(w.Out, "Out")

    @workflow(outputs={"Out": int, "Done": int})
    def looped() -> None:
        lp = loop([1, 2, 3])
        with lp:
            inner = child()
            connect(lp.item, inner.In)
            connect(inner.Out, "Out")
        d = Done()
        connect(lp.out, d.In)
        connect(d.Out, "Done")

    assert run(looped, out_dir=str(tmp_path), run_id="loop")["Out"] == [1, 2, 3]
    start = _journal(tmp_path / "loop")[0]["start"]
    assert _since(start, at_slow) == [(1, 0.0), (2, 2.0), (3, 4.0)]
    assert _since(start, done) == [(None, 6.0)]

    @workflow(inputs={"In": int}, outputs={"Out": int, "Done": bool})
    def branched() -> None:
        cond = if_(True)
        with cond.then:
            inner = child()
            connect("In", inner.In)
            connect(inner.Out, "Out")
        d = Done()
        connect(cond.out, d.In)
        connect(d.Out, "Done")

    done.clear()
    assert run(branched, inputs={"In": 7}, out_dir=str(tmp_path), run_id="if")["Out"] == [7]
    start = _journal(tmp_path / "if")[0]["start"]
    assert _since(start, done) == [(True, 2.0)]


def test_a_token_put_before_the_run_keeps_the_latency_of_its_edge(tmp_path: Path) -> None:
    # It carries no tag, which reads as the start of the run plus the latency
    # of the queue it waits on. That holds across the boundary of a nested
    # workflow too, where the tag is handed over and no firing reads it.
    seen: list[tuple[Any, int]] = []
    Stamp = _stamp(seen)

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def child() -> None:
        s = Stamp()
        connect("In", s.In)
        connect(s.Out, "Out")

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        inner = child()
        connect("In", inner.In, after=seconds(5))
        connect(inner.Out, "Out")

    wf_def = flow._wfpy_workflow
    plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    (queue,) = plan.wf_input_queues["In"]
    queue.enqueue(7)
    assert queue.tagged() == [(7, None)]

    plan.clock.mode = "logical"
    execute_plan(plan, out_dir=tmp_path, max_workers=1)
    assert _since(plan.epoch, seen) == [(7, 5.0)]


def test_where_two_streams_merge_the_tokens_arrive_in_the_order_of_their_tags(
    tmp_path: Path,
) -> None:
    # Two actors feed one output port of a nested workflow, and the slower one
    # is connected first. Each token is held until the run's clock reaches its
    # tag, so the token of the faster actor leaves first, whatever the order
    # of the connections.
    seen: list[tuple[Any, int]] = []
    Slower, Faster, Stamp = _slow(seconds(5)), _slow(seconds(1)), _stamp(seen)

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def child() -> None:
        x = Slower()
        y = Faster()
        connect("In", x.In)
        connect("In", y.In)
        connect(x.Out, "Out")
        connect(y.Out, "Out")

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def flow() -> None:
        inner = child()
        s = Stamp()
        connect("In", inner.In)
        connect(inner.Out, s.In)
        connect(s.Out, "Out")

    run(flow, inputs={"In": 7}, out_dir=str(tmp_path), run_id="r", max_workers=1)
    header, entries = _journal(tmp_path / "r")
    ends = {e["actor"]: (e["end"] - header["start"]) / SECOND for e in entries}
    assert (ends["inner/x"], ends["inner/y"]) == (5.0, 1.0)
    assert _since(header["start"], seen) == [(7, 1.0), (7, 5.0)]


def test_an_action_that_does_nothing_leaves_no_delay_behind(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    Stamp = _stamp(seen)

    @task
    class Mixed:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        # Tried first at every firing: it passes its guard, produces nothing,
        # and so does not fire. Its delay is not the next action's.
        @action(consumes={}, produces={"Out": 1}, delay=seconds(5))
        def idle(self) -> None:
            return None

        @action(consumes={"In": 1}, produces={"Out": 1})
        def forward(self, x: int) -> int:
            return x

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        m = Mixed()
        s = Stamp()
        connect(c.Out, m.In)
        connect(m.Out, s.In)
        connect(s.Out, "Out")

    assert run(flow, out_dir=str(tmp_path), run_id="r", max_workers=1)["Out"] == [1, 2, 3]
    start = _journal(tmp_path / "r")[0]["start"]
    assert _since(start, seen) == [(1, 0.0), (2, 0.0), (3, 0.0)]


# ── The journal and the checkpoint ────────────────────────────────────────


def _times(entries: list[dict[str, Any]]) -> list[tuple[str, int, int, int]]:
    return sorted((e["actor"], e["fireCount"], e["start"], e["end"]) for e in entries)


def test_a_replay_reproduces_the_tags(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    flow = _tool_flow(tmp_path, seen)
    out = tmp_path / "out"
    run(flow, inputs={"In": _payload(tmp_path)}, out_dir=str(out), run_id="first", max_workers=1)
    header, entries = _journal(out / "first")
    first_seen = list(seen)

    # At step 1 the tool has fired and the task after it has not: the tool is
    # replayed, and the task fires live, at the tag the first run gave it --
    # the duration the journal recorded, not the one a clock would give now.
    seen.clear()
    run(flow, out_dir=str(out), run_id="second", resume_from=str(out / "first"), at_step=1)
    again_header, again = _journal(out / "second")

    assert again_header["start"] == header["start"]
    assert [e.get("replayed", False) for e in again] == [True, False]
    assert _times(again) == _times(entries)
    assert [tag for _value, tag in seen] == [tag for _value, tag in first_seen]


def _breakable(seen: list[tuple[Any, int]], state: dict[str, bool]) -> Any:
    Slow, Stamp = _slow(seconds(2)), _stamp(seen)

    @task
    class Check:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: int) -> int:
            if state["broken"] and x == 3:
                raise ValueError("broken on 3")
            return x

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        w = Slow()
        k = Check()
        s = Stamp()
        connect(c.Out, w.In)
        connect(w.Out, k.In)
        connect(k.Out, s.In)
        connect(s.Out, "Out")

    return flow


def test_a_resumed_run_carries_on_in_the_time_of_the_run_it_resumes(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    state = {"broken": True}
    flow = _breakable(seen, state)
    with pytest.raises(ValueError, match="broken on 3"):
        run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)
    start = _journal(tmp_path / "first")[0]["start"]

    checkpoint = json.loads((tmp_path / "first" / "run.wf-checkpoint.json").read_text())
    assert checkpoint["version"] == 2 and checkpoint["epoch"] == start
    queues = {q["id"]: q for q in checkpoint["plan"]["queues"]}
    # The token the failed firing gave back still has its tag.
    assert queues["w.Out-->k.In"]["tokens"] == [3]
    assert queues["w.Out-->k.In"]["tags"] == [start + 6 * SECOND]
    assert checkpoint["plan"]["actors"]["w"]["clock"] == start + 6 * SECOND

    state["broken"] = False  # the fix
    outputs = run(flow, out_dir=str(tmp_path), run_id="second", resume_from=str(tmp_path / "first"))

    assert outputs["Out"] == [1, 2, 3]
    assert _journal(tmp_path / "second")[0]["start"] == start
    assert _since(start, seen) == [(1, 2.0), (2, 4.0), (3, 6.0)]


def test_a_checkpoint_written_before_tags_still_resumes(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    state = {"broken": True}
    flow = _breakable(seen, state)
    with pytest.raises(ValueError, match="broken on 3"):
        run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)

    # As a wfpy before tags wrote it: version 1, no time anywhere.
    path = tmp_path / "first" / "run.wf-checkpoint.json"
    checkpoint = json.loads(path.read_text())
    checkpoint["version"] = 1
    del checkpoint["epoch"]
    del checkpoint["clock"]
    for queue in checkpoint["plan"]["queues"]:
        queue.pop("tags")
        queue.pop("lastTag", None)
    for actor in checkpoint["plan"]["actors"].values():
        actor.pop("clock", None)
    path.write_text(json.dumps(checkpoint))

    state["broken"] = False
    seen.clear()
    outputs = run(flow, out_dir=str(tmp_path), run_id="second", resume_from=str(tmp_path / "first"))

    assert outputs["Out"] == [1, 2, 3]
    # Every tag is at the start of the resumed run: the token the failed
    # firing gave back is the one left to pass.
    resumed = _journal(tmp_path / "second")[0]["start"]
    assert seen == [(3, resumed)]


def test_a_journal_written_before_tags_still_replays(tmp_path: Path) -> None:
    seen: list[tuple[Any, int]] = []
    flow = _breakable(seen, {"broken": False})
    run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)
    steps = json.loads((tmp_path / "first" / "run.wf-queues.json").read_text())["steps"]

    # As a wfpy before tags wrote it: version 1, no time anywhere.
    path = tmp_path / "first" / "run.wf-journal.jsonl"
    lines = [json.loads(line) for line in path.read_text().splitlines()]
    lines[0]["header"]["version"] = 1
    del lines[0]["header"]["start"]
    for entry in lines[1:]:
        for key in ("start", "end", "wall", "clock"):
            entry.pop(key, None)
    path.write_text("".join(json.dumps(line) + "\n" for line in lines))

    seen.clear()
    outputs = run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        at_step=len(steps) - 1,
    )

    assert outputs["Out"] == [1, 2, 3]
    record = json.loads((tmp_path / "second" / "run.wf-run.json").read_text())
    assert "replayStopped" not in record
    # The one firing left to run starts where the replayed ones are: at the
    # start of this run.
    assert seen == [(3, _journal(tmp_path / "second")[0]["start"])]


# ── Durations ─────────────────────────────────────────────────────────────


def test_a_duration_is_written_with_its_unit() -> None:
    assert duration_us(seconds(2), "delay") == 2 * SECOND
    assert duration_us(minutes(1.5), "delay") == 90 * SECOND
    assert duration_us(hours(1), "delay") == 3600 * SECOND
    assert duration_us(days(1), "delay") == 86400 * SECOND
    assert duration_us(timedelta(milliseconds=3), "delay") == 3000


def test_a_bare_number_is_not_a_duration() -> None:
    refused = r"@action\(delay=\.\.\.\) takes a duration, not 2: write seconds"
    with pytest.raises(TypeError, match=refused):
        action(consumes={"In": 1}, delay=2)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="cannot be negative"):
        action(consumes={"In": 1}, delay=seconds(-1))

    Stamp = _stamp([])

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Count()
        s = Stamp()
        connect(c.Out, s.In, after=600)  # type: ignore[arg-type]
        connect(s.Out, "Out")

    with pytest.raises(TypeError, match=r"connect\(after=\.\.\.\) takes a duration, not 600"):
        run(flow)


def test_a_tag_is_a_time_in_utc() -> None:
    when = datetime(2026, 12, 17, 7, 0, tzinfo=timezone(timedelta(hours=1)))
    assert time_of(tag_of(when)) == when
    assert time_of(0) == datetime(1970, 1, 1, tzinfo=timezone.utc)
    with pytest.raises(ValueError, match="names no time zone"):
        tag_of(datetime(2026, 12, 17, 7, 0))


# ── The queue ─────────────────────────────────────────────────────────────


def test_a_queue_keeps_a_tag_beside_each_value() -> None:
    q = Queue("q")
    q.enqueue("a", tag=10)
    q.enqueue("b", tag=30)

    assert list(q.items) == ["a", "b"]  # bare values, as ever
    assert q.tagged() == [("a", 10), ("b", 30)]
    assert q.peek(2) == ["a", "b"]
    assert q.dequeue_tagged() == ("a", 10)
    assert q.dequeue() == "b"
    assert q.tagged() == []


def test_the_tags_of_a_queue_never_decrease() -> None:
    q = Queue("q")
    q.after = 5
    q.enqueue("a", tag=10)  # 15, with the latency of the edge
    q.enqueue("b", tag=3)  # earlier: raised to the last tag put
    q.enqueue("c")  # no tag, outside a firing: the last tag put

    assert q.tagged() == [("a", 15), ("b", 15), ("c", 15)]


def test_a_token_put_before_the_run_is_at_its_start() -> None:
    q = Queue("q")
    q.enqueue("a")
    assert q.tagged() == [("a", None)]

    # A firing that takes it starts at its actor's clock: the token moves
    # nothing, and what the firing puts carries its end.
    out = Queue("out")
    with _atomic_firing() as firing:
        start = firing.time.start
        q.dequeue()
        out.enqueue("b")
    assert firing.time.start == start
    assert out.tagged() == [("b", start)]


def test_a_firing_that_fails_gives_the_tag_back_with_the_token() -> None:
    q = Queue("q")
    q.enqueue("a", tag=10)
    q.enqueue("b", tag=20)

    with pytest.raises(RuntimeError):
        with _atomic_firing():
            q.dequeue()
            q.dequeue()
            raise RuntimeError("fail")

    assert q.tagged() == [("a", 10), ("b", 20)]


def test_an_item_appended_past_the_queue_gets_the_last_tag() -> None:
    q = Queue("q")
    q.enqueue("a", tag=10)
    q.items.append("b")  # code that reaches the deque directly

    assert q.tagged() == [("a", 10), ("b", 10)]
    assert q.try_dequeue_tagged(2) == [("a", 10), ("b", 10)]


# ── The sidecar ───────────────────────────────────────────────────────────

TIMED_SOURCE = '''
from wfpy import Port, action, connect, minutes, seconds, task, workflow


@task
class A:
    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1}, delay=seconds(2))
    def emit(self) -> int:
        return 1


@task
class B:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x


@workflow(outputs={"Out": int})
def demo():
    a = A()
    b = B()
    connect(a.Out, b.In, after=minutes(10))
    connect(b.Out, "Out")
'''


def _engine(tmp_path: Path) -> Any:
    import libcst as cst

    from wfpy.rewrite import RewriteEngine

    path = tmp_path / "wf.py"
    path.write_text(TIMED_SOURCE, encoding="utf-8")
    return RewriteEngine(str(path), cst.parse_module(TIMED_SOURCE), TIMED_SOURCE)


def _ends(edge: dict[str, Any]) -> tuple[Any, Any]:
    return (
        (edge["from"].get("nodeId"), edge["from"]["port"]),
        (edge["to"].get("nodeId"), edge["to"]["port"]),
    )


def test_the_sidecar_draws_an_edge_that_has_a_latency(tmp_path: Path) -> None:
    graph = _engine(tmp_path).export_workflow_graph(workflow="demo")

    assert sorted(_ends(edge) for edge in graph["edges"]) == [
        (("a", "Out"), ("b", "In")),
        (("b", "Out"), (None, "Out")),
    ]


def test_the_sidecar_removes_an_edge_that_has_a_latency(tmp_path: Path) -> None:
    engine = _engine(tmp_path)
    engine.delete_edge(workflow="demo", from_expr="a.Out", to_expr="b.In")
    engine.save()
    assert "after=" not in Path(engine.file_path).read_text(encoding="utf-8")

    # And with the node it is on: an edge left behind names a node that is gone.
    engine = _engine(tmp_path)
    engine.delete_node(workflow="demo", name="a")
    engine.save()
    updated = Path(engine.file_path).read_text(encoding="utf-8")
    assert "a = A()" not in updated and "after=" not in updated
    assert 'connect(b.Out, "Out")' in updated
