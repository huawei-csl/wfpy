"""Time on tokens: the shared context carries time (docs/proposals/timed-tokens.md).

The context is no token, and a value in it was read at once by any firing,
whatever their tags: one written by a firing that ends at 90 was read by one
that starts at 70. A write now carries the tag of its firing (its end), a
write whose time has not come is held until then, as a token is, and a firing
that reads a path starts no earlier than the tag the path was written at.
What these check is that rule, where it meets the run's clock, a checkpoint,
a replay and an agent, and that the version check of two writers is not
moved by it.
"""

from __future__ import annotations

import copy
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy.runner as runner
from wfpy import (
    File,
    Port,
    RunStopped,
    Tick,
    _context_runtime,
    _journal_runtime,
    _time_runtime,
    action,
    agent,
    connect,
    context,
    guard,
    minutes,
    seconds,
    task,
    timer,
    tool,
    workflow,
)
from wfpy import run as wall_run

SECOND = 1_000_000
MINUTE = 60 * SECOND


def run(*args: Any, **kwargs: Any) -> Any:
    """A run on the logical clock: an hour takes no time here."""
    kwargs.setdefault("clock", "logical")
    return wall_run(*args, **kwargs)


def _plan(flow: Any) -> Any:
    """The plan of *flow* on the logical clock, to put tagged tokens in by hand."""
    definition = flow._wfpy_workflow
    plan = runner.build_plan(runner._build_workflow_graph(definition), definition)
    plan.clock.mode = "logical"
    plan.clock.timed = True
    plan.epoch = 1_000_000 * SECOND
    return plan


def _put(plan: Any, port: str, value: Any, at: int) -> None:
    for queue in plan.wf_input_queues[port]:
        queue.enqueue(value, tag=plan.epoch + at)


def _actor(plan: Any, name: str) -> Any:
    return next(a for a in plan.actors if a.name == name)


def _writer(delay: Any = None, path: str = "global.plan") -> Any:
    @context(read=["global.*"], write=["global.*"])
    @task
    class Writer:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1}, delay=delay)
        def write(self, x: Any, ctx: Any) -> Any:
            ctx.set(path, x.index if isinstance(x, Tick) else x)
            return x

    return Writer


def _reader(seen: list[Any], path: str = "global.plan", how: str = "get") -> Any:
    """A task that notes what it reads at *path*, with the tag of its firing
    before the read and after it."""

    @context(read=["global.*"], write=[])
    @task
    class Reader:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def read(self, x: Any, ctx: Any) -> Any:
            before = ctx.tag
            if how == "get":
                value = ctx.get(path)
            else:
                value = ctx.view().get("global", {}).get(path.split(".")[-1])
            seen.append((x.index if isinstance(x, Tick) else x, value, before, ctx.tag))
            return value

    return Reader


def _two(seen: list[Any], **reader: Any) -> Any:
    Writer, Reader = _writer(), _reader(seen, **reader)

    @workflow(inputs={"W": Any, "R": Any}, outputs={"Out": Any, "Wrote": Any})
    def flow() -> None:
        w = Writer()
        r = Reader()
        connect("W", w.In)
        connect("R", r.In)
        connect(w.Out, "Wrote")
        connect(r.Out, "Out")

    return flow


@pytest.mark.parametrize("how", ["get", "view"])
def test_a_firing_that_reads_a_value_starts_no_earlier_than_its_write(
    tmp_path: Path, how: str
) -> None:
    # The case the proposal named: a value written by a firing that ends at
    # 90 was read by one that starts at 70, and what that one gave carried
    # 70. It starts at 90, and its token carries 90.
    seen: list[Any] = []
    plan = _plan(_two(seen, how=how))
    plan.clock.logical = plan.epoch + 100 * MINUTE
    plan.work_dir = str(tmp_path)
    _put(plan, "W", "p", 90 * MINUTE)
    _put(plan, "R", "r", 70 * MINUTE)

    assert runner._step_actor(_actor(plan, "w"), plan, tmp_path, False)
    assert runner._step_actor(_actor(plan, "r"), plan, tmp_path, False)

    at = plan.epoch
    assert seen == [("r", "p", at + 70 * MINUTE, at + 90 * MINUTE)]
    (queue,) = plan.wf_output_queues["Out"]
    assert list(queue.tags) == [at + 90 * MINUTE]
    assert _actor(plan, "r").clock == at + 90 * MINUTE


def test_a_path_nobody_wrote_moves_no_firing(tmp_path: Path) -> None:
    # Only what the firing read: a write to another path leaves it where
    # its tokens put it, and so does a path that was there from the start.
    seen: list[Any] = []
    plan = _plan(_two(seen, path="global.other"))
    plan.clock.logical = plan.epoch + 100 * MINUTE
    plan.work_dir = str(tmp_path)
    plan.context_store["global"] = {"other": "seeded"}
    _put(plan, "W", "p", 90 * MINUTE)
    _put(plan, "R", "r", 70 * MINUTE)

    assert runner._step_actor(_actor(plan, "w"), plan, tmp_path, False)
    assert runner._step_actor(_actor(plan, "r"), plan, tmp_path, False)

    at = plan.epoch + 70 * MINUTE
    assert seen == [("r", "seeded", at, at)]


def test_the_tag_of_a_path_never_decreases() -> None:
    # As the tags of a queue: a write that carries an earlier tag than the
    # last is raised to it. A path stands for what is under it and is under
    # what holds it.
    stamps = _context_runtime.ContextTime()
    _context_runtime._stamp(stamps, "global.plan.steps", 50)
    _context_runtime._stamp(stamps, "global.other", 20)
    assert _context_runtime._tag_of_path(stamps, "global.plan") == 50
    assert _context_runtime._tag_of_path(stamps, "global.plan.steps.first") == 50
    assert _context_runtime._tag_of_path(stamps, "global") == 50
    assert _context_runtime._tag_of_path(stamps, "global.other") == 20
    assert _context_runtime._tag_of_path(stamps, "agent.x") is None

    _context_runtime._stamp(stamps, "global.plan", 90)
    _context_runtime._stamp(stamps, "global.plan.steps", 30)
    assert stamps.tags == {"global.plan": 90, "global.plan.steps": 90, "global.other": 20}
    _context_runtime._stamp(stamps, "global.plan", 95)
    assert stamps.tags == {"global.plan": 95, "global.other": 20}


@timer(every=minutes(60))
class Hourly:
    class Ports:
        Tick = Port[Tick](direction="out")


@timer(every=minutes(10))
class Often:
    class Ports:
        Tick = Port[Tick](direction="out")


def _planner_and_reporter(seen: list[Any]) -> Any:
    """Each hour a planner that takes half an hour writes the plan; every ten
    minutes a reporter reads it."""
    Planner, Reporter = _writer(minutes(30)), _reader(seen)

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        h = Hourly()
        o = Often()
        p = Planner()
        r = Reporter()
        connect(h.Tick, p.In)
        connect(o.Tick, r.In)
        connect(r.Out, "Out")

    return flow


@pytest.mark.parametrize("workers", [1, 4])
def test_a_write_is_held_until_the_end_of_its_firing(tmp_path: Path, workers: int) -> None:
    # The planner fires at the first hour and ends half an hour later. Its
    # write was in the context at once, and the reporter read at 1:00 a plan
    # that is ready at 1:30. The write waits for its time, as the planner's
    # token does, and the reporter is not moved: each reading has the tag of
    # its own tick.
    seen: list[Any] = []
    run(
        _planner_and_reporter(seen),
        out_dir=str(tmp_path),
        run_id="r",
        until=minutes(125),
        max_workers=workers,
    )

    start = seen[0][2] - 10 * MINUTE
    read = {round((before - start) / MINUTE): value for _tick, value, before, _after in seen}
    assert read == {
        **{at: None for at in range(10, 90, 10)},
        **{at: 0 for at in range(90, 121, 10)},
    }
    # No reading was moved: the plan it read had been written by then.
    assert all(before == after for _tick, _value, before, after in seen)


@pytest.mark.parametrize("nested", ["the writer", "the reader"])
def test_a_nested_workflow_has_the_time_of_the_run_s_context(tmp_path: Path, nested: str) -> None:
    # One context for the run, and one time for it: what a nested workflow
    # writes is read at its tag outside it, and what is written outside is
    # read at its tag inside.
    seen: list[Any] = []
    Writer, Reader = _writer(), _reader(seen)

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def inner() -> None:
        a = (Writer if nested == "the writer" else Reader)()
        connect("In", a.In)
        connect(a.Out, "Out")

    @workflow(inputs={"W": Any, "R": Any}, outputs={"Out": Any, "Wrote": Any})
    def flow() -> None:
        w = inner() if nested == "the writer" else Writer()
        r = Reader() if nested == "the writer" else inner()
        connect("W", w.In)
        connect("R", r.In)
        connect(w.Out, "Wrote")
        connect(r.Out, "Out")

    plan = _plan(flow)
    plan.clock.logical = plan.epoch + 100 * MINUTE
    plan.work_dir = str(tmp_path)
    _put(plan, "W", "p", 90 * MINUTE)
    _put(plan, "R", "r", 70 * MINUTE)

    assert runner._step_actor(_actor(plan, "w"), plan, tmp_path, False)
    assert runner._step_actor(_actor(plan, "r"), plan, tmp_path, False)

    at = plan.epoch
    assert seen == [("r", "p", at + 70 * MINUTE, at + 90 * MINUTE)]
    (queue,) = plan.wf_output_queues["Out"]
    assert list(queue.tags) == [at + 90 * MINUTE]


def test_held_writes_land_in_the_order_of_their_tags(tmp_path: Path) -> None:
    # Two planners write one path. The slow one fires at 1:00 and ends at
    # 1:30; the quick one fires at 1:05 and ends at 1:15. The quick one wrote
    # last and its write is the earlier: it lands first, and the slow one's
    # is what stands in the end.
    seen: list[Any] = []
    Reporter = _reader(seen)

    def planner(name: str, delay: Any) -> Any:
        @context(read=["global.*"], write=["global.*"])
        @task
        class Planner:
            class Ports:
                In = Port[Tick](direction="in")

            @action(consumes={"In": 1}, delay=delay)
            def write(self, tick: Tick, ctx: Any) -> None:
                ctx.set("global.plan", name)

        return Planner

    Slow, Quick = planner("slow", minutes(30)), planner("quick", minutes(10))

    @timer(every=minutes(65))
    class Later:
        class Ports:
            Tick = Port[Tick](direction="out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        h = Hourly()
        later = Later()
        o = Often()
        slow = Slow()
        quick = Quick()
        r = Reporter()
        connect(h.Tick, slow.In)
        connect(later.Tick, quick.In)
        connect(o.Tick, r.In)
        connect(r.Out, "Out")

    run(flow, out_dir=str(tmp_path), run_id="r", until=minutes(105))

    start = seen[0][2] - 10 * MINUTE
    read = {round((before - start) / MINUTE): value for _tick, value, before, _after in seen}
    assert read == {
        **{at: None for at in range(10, 71, 10)},
        80: "quick",
        90: "slow",
        100: "slow",
    }
    record = json.loads((tmp_path / "r" / "run.wf-context.json").read_text())
    assert record["contextStore"]["global"] == {"plan": "slow"}


@pytest.mark.parametrize("how", ["get", "view"])
def test_a_reading_does_not_wait_for_the_scheduler_to_see_a_write(tmp_path: Path, how: str) -> None:
    # A write whose time has come is in what is read, whoever looks first:
    # no pass of a scheduler is between the moment the clock passes its tag
    # and a reading (here there is no scheduler at all). And a value whose
    # time comes while an action runs is in what the action reads after.
    seen: list[Any] = []
    Planner, Reporter = _writer(minutes(30)), _reader(seen, how=how)

    @workflow(inputs={"W": Any, "R": Any}, outputs={"Out": Any, "Wrote": Any})
    def flow() -> None:
        w = Planner()
        r = Reporter()
        connect("W", w.In)
        connect("R", r.In)
        connect(w.Out, "Wrote")
        connect(r.Out, "Out")

    plan = _plan(flow)
    plan.work_dir = str(tmp_path)
    plan.clock.logical = plan.epoch + 60 * MINUTE
    _put(plan, "W", "p", 60 * MINUTE)
    assert runner._step_actor(_actor(plan, "w"), plan, tmp_path, False)
    assert plan.context_store.get("global", {}).get("plan") is None
    assert [entry["tag"] for entry in plan.context_time.held] == [plan.epoch + 90 * MINUTE]

    # An action under way since 1:20, which looks once the clock is at 1:35.
    reader = _actor(plan, "r")
    policy = _context_runtime._actor_context_policy(reader)
    plan.clock.logical = plan.epoch + 80 * MINUTE
    under_way = _context_runtime._ActionContextFacade(
        plan, reader, policy, _context_runtime._build_context_view(plan, reader, policy)
    )
    assert under_way.get("global.plan") is None
    plan.clock.logical = plan.epoch + 95 * MINUTE
    if how == "get":
        assert under_way.get("global.plan") == "p"
    assert plan.context_time.held == [] or how == "view"

    # A firing that starts after it.
    _put(plan, "R", "r", 92 * MINUTE)
    assert runner._step_actor(reader, plan, tmp_path, False)
    at = plan.epoch + 92 * MINUTE
    assert seen == [("r", "p", at, at)]
    assert plan.context_time.held == []


def test_a_run_waits_for_a_write_that_is_held(tmp_path: Path) -> None:
    # With nothing else to come, the run does not end before the write has
    # landed: it is waited for, as a token held on a queue is.
    Planner = _writer(minutes(30))

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        h = Hourly()
        p = Planner()
        connect(h.Tick, p.In)
        connect(p.Out, "Out")

    run(flow, out_dir=str(tmp_path), run_id="r", activations=1, max_workers=1)
    record = json.loads((tmp_path / "r" / "run.wf-context.json").read_text())
    assert record["contextStore"]["global"] == {"plan": 0}


def test_a_write_held_past_the_end_of_the_run_is_reported(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The clock stops at `until`. A write tagged after it never lands, as a
    # token tagged after it is never released, and a verbose run says so as
    # it does for a token left on a queue.
    seen: list[Any] = []
    with caplog.at_level("WARNING", logger="wfpy.runner"):
        run(
            _planner_and_reporter(seen),
            out_dir=str(tmp_path),
            run_id="r",
            until=minutes(80),
            verbose=True,
        )

    # (The tick due at `until` is not given: seven readings.)
    assert [value for _tick, value, _before, _after in seen] == [None] * 7
    record = json.loads((tmp_path / "r" / "run.wf-context.json").read_text())
    assert record["contextStore"].get("global", {}).get("plan") is None
    assert [r.getMessage() for r in caplog.records if "Leftover write" in r.getMessage()] == [
        "Leftover write to the shared context, held for a time the run did not reach: global.plan"
    ]


def test_a_held_write_is_waited_for_by_itself(tmp_path: Path) -> None:
    # The run waits for the write, as it waits for a token that is held, and
    # not for the actor that made it to be free again: here no actor is busy
    # behind it, and it is all there is to wait for.
    seen: list[Any] = []
    plan = _plan(_two(seen))
    at = plan.epoch + 10 * MINUTE
    plan.context_time.held.append(
        {"tag": at, "ops": [{"op": "set", "path": "global.plan", "value": "p"}]}
    )

    runner.execute_plan(plan, out_dir=tmp_path)

    assert plan.context_store["global"] == {"plan": "p"}
    assert plan.context_time.held == []
    assert plan.context_time.tags == {"global.plan": at}
    assert plan.clock.horizon() == at


def test_a_write_that_lands_is_time_that_moved_in_a_nested_workflow_too(tmp_path: Path) -> None:
    # A task with no input, inside a nested workflow, gives its token once
    # the plan is in the context. The plan is written outside that workflow
    # at 0.1 s by a firing that ends at 0.4 s, while a firing inside it is in
    # flight for a second: its scheduler runs, and nothing in it is
    # progress. The landing of the write is time that moved, there as in the
    # top workflow, and the task is asked again then: it reads the plan when
    # the plan lands, and not when the long firing ends.
    went: dict[str, float] = {}

    @timer(every=seconds(0.1))
    class Once:
        class Ports:
            Tick = Port[Tick](direction="out")

    @context(read=["global.*"], write=["global.*"])
    @task
    class Planner:
        class Ports:
            In = Port[Tick](direction="in")

        @action(consumes={"In": 1}, delay=seconds(0.3))
        def write(self, tick: Tick, ctx: Any) -> None:
            ctx.set("global.plan", "p")

    @task
    class Start:
        _done: bool = False

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def go(self) -> int:
            self._done = True
            return 1

    @task
    class Busy:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def work(self, x: int) -> int:
            time.sleep(1.0)
            went["busy"] = time.monotonic()
            return x

    @context(read=["global.*"], write=[])
    @task
    class Poll:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def look(self, ctx: Any) -> Any:
            plan = ctx.get("global.plan")
            if plan is None:
                return None
            self._done = True
            went["poll"] = time.monotonic()
            return plan

    @workflow(inputs={"In": int}, outputs={"Out": int, "Seen": Any})
    def inner() -> None:
        b = Busy()
        p = Poll()
        connect("In", b.In)
        connect(b.Out, "Out")
        connect(p.Out, "Seen")

    @workflow(outputs={"Out": int, "Seen": Any})
    def flow() -> None:
        once = Once()
        planner = Planner()
        s = Start()
        w = inner()
        connect(once.Tick, planner.In)
        connect(s.Out, w.In)
        connect(w.Out, "Out")
        connect(w.Seen, "Seen")

    outputs = wall_run(flow, out_dir=str(tmp_path), run_id="r", activations=1, max_workers=4)

    assert outputs == {"Out": [1], "Seen": ["p"]}
    assert went["busy"] - went["poll"] > 0.3


def test_a_held_write_is_kept_by_a_checkpoint_and_lands_in_the_resumed_run(
    tmp_path: Path,
) -> None:
    # A run stopped between the write and its time: the checkpoint keeps the
    # write as held, with its tag, and the resumed run lets it land.
    seen: list[Any] = []
    Planner, Reporter = _writer(seconds(0.6)), _reader(seen)

    @timer(every=seconds(0.1))
    class Once:
        class Ports:
            Tick = Port[Tick](direction="out")

    @timer(every=seconds(0.2))
    class Beat:
        class Ports:
            Tick = Port[Tick](direction="out")

    @task
    class First:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, tick: Tick) -> Any:
            return "plan" if tick.index == 0 else None

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        once = Once()
        beat = Beat()
        first = First()
        p = Planner()
        r = Reporter()
        connect(once.Tick, first.In)
        connect(first.Out, p.In)
        connect(beat.Tick, r.In)
        connect(r.Out, "Out")

    # Stopped at the first reading (0.2 s): the write was made at 0.1 s, and
    # its time is 0.7 s.
    stop = threading.Event()

    def stop_at_the_first_reading() -> None:
        while not seen:
            time.sleep(0.005)
        stop.set()

    threading.Thread(target=stop_at_the_first_reading, daemon=True).start()
    with pytest.raises(RunStopped):
        wall_run(flow, out_dir=str(tmp_path), run_id="first", until=seconds(1.2), stop=stop)

    checkpoint = json.loads((tmp_path / "first" / "run.wf-checkpoint.json").read_text())
    kept = checkpoint["context"]["time"]
    assert [entry["ops"][0]["path"] for entry in kept["held"]] == ["global.plan"]
    assert checkpoint["context"]["store"].get("global", {}).get("plan") is None
    # What was read before the stop: no plan yet.
    assert seen and all(value is None for _tick, value, _before, _after in seen)

    del seen[:]
    time.sleep(0.8)
    wall_run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        until=seconds(1.2),
    )
    landed = kept["held"][0]["tag"]
    # Its time passed while the run was down: every reading of the resumed
    # run sees it, and one whose tick is earlier starts at the write.
    assert seen and all(value == "plan" for _tick, value, _before, _after in seen)
    assert all(after >= landed for _tick, _value, _before, after in seen)
    assert any(before < landed for _tick, _value, before, _after in seen)


def test_a_write_that_lands_does_not_fail_a_firing_under_way(tmp_path: Path) -> None:
    # A patch is checked against the version of the context it was made
    # from. That version moves when a write is made, held or not, and not
    # when it lands: a firing in flight at that moment is not a firing that
    # wrote beside another.
    Planner, Other = _writer(minutes(30)), _writer(path="global.other")

    @workflow(inputs={"P": Any, "O": Any}, outputs={"A": Any, "B": Any})
    def flow() -> None:
        p = Planner()
        o = Other()
        connect("P", p.In)
        connect("O", o.In)
        connect(p.Out, "A")
        connect(o.Out, "B")

    plan = _plan(flow)
    plan.clock.logical = plan.epoch + 60 * MINUTE
    plan.work_dir = str(tmp_path)
    _put(plan, "P", "p", 60 * MINUTE)
    _put(plan, "O", "o", 60 * MINUTE)

    assert runner._step_actor(_actor(plan, "p"), plan, tmp_path, False)
    assert plan.context_store.get("global") is None
    assert [entry["tag"] - plan.epoch for entry in plan.context_time.held] == [90 * MINUTE]
    version = plan.context_version

    # A patch made from the context as it is now, applied after the landing.
    plan.clock.logical = plan.epoch + 95 * MINUTE
    assert _context_runtime.next_held(plan) is None
    assert plan.context_store["global"] == {"plan": "p"}
    assert plan.context_version == version
    assert runner._step_actor(_actor(plan, "o"), plan, tmp_path, False)
    assert plan.context_store["global"] == {"plan": "p", "other": "o"}


def test_a_replay_holds_the_write_again(tmp_path: Path) -> None:
    # A firing replayed from the journal is not run: what it wrote comes
    # from its entry, held as it was, and lands at its time in the replay.
    seen: list[Any] = []
    flow = _planner_and_reporter(seen)
    run(flow, out_dir=str(tmp_path), run_id="first", until=minutes(125), max_workers=1)
    lines = (tmp_path / "first" / "run.wf-journal.jsonl").read_text().splitlines()
    entries = [json.loads(line) for line in lines[1:]]
    wrote = next(e for e in entries if e["actor"] == "p")
    assert [h["tag"] for h in wrote["context"]["time"]["held"]] == [wrote["end"]]
    first = list(seen)

    # Resumed just after the planner fired: its firing is replayed, and
    # every reading from 1:00 on is made live.
    steps = json.loads((tmp_path / "first" / "run.wf-queues.json").read_text())["steps"]
    step = next(i for i, e in enumerate(steps, 1) if e["actorInstanceName"] == "p")
    replayed = sum(1 for e in steps[:step] if e["actorInstanceName"] == "r")
    del seen[:]
    run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        at_step=step,
        until=minutes(125),
        max_workers=1,
    )
    # They are those of the first run: none before 1:30 saw the plan.
    assert seen == first[replayed:]
    assert [value for _tick, value, _before, _after in seen].count(None) >= 3


def test_the_journal_reads_the_context_with_its_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The entry of a firing that wrote keeps the store, its version and the
    # held writes: one reading, with the lock of the context held. Read with
    # none, a write on another thread changed the store under the reading
    # (a run with a large store ended at random with "dictionary changed
    # size during iteration"), and a held write that landed between the
    # store and the held ones was in neither.
    held: list[bool] = []
    plans: list[Any] = []
    record = _journal_runtime.Journal.record
    encode = _journal_runtime.encode

    def recording(self: Any, plan: Any, *args: Any, **kwargs: Any) -> Any:
        plans.append(plan)
        try:
            return record(self, plan, *args, **kwargs)
        finally:
            plans.pop()

    def encoding(value: Any, where: str) -> Any:
        if where == "context" and plans:
            held.append(plans[-1]._context_lock.locked())
        return encode(value, where)

    monkeypatch.setattr(_journal_runtime.Journal, "record", recording)
    monkeypatch.setattr(_journal_runtime, "encode", encoding)

    run(
        _planner_and_reporter([]),
        out_dir=str(tmp_path),
        run_id="r",
        until=minutes(125),
        max_workers=1,
    )

    # The store and the time of the context, for each entry that keeps them.
    assert held and all(held)


def test_an_agent_starts_no_earlier_than_what_its_view_shows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # An agent is given a view of the context with its request: it read all
    # that the view shows, and nothing of what it does not.
    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @workflow(inputs={"In": Any}, outputs={"Out": str})
    def flow() -> None:
        s = Say()
        connect("In", s.In)
        connect(s.Out, "Out")

    for path, moved in (("global.plan", True), ("agent.other.notes", False)):
        plan = _plan(flow)
        plan.clock.logical = plan.epoch + 100 * MINUTE
        plan.work_dir = str(tmp_path)
        _context_runtime._context_set(plan.context_store, path, ["x"])
        _context_runtime._stamp(plan.context_time, path, plan.epoch + 90 * MINUTE)
        _put(plan, "In", "x", 70 * MINUTE)
        said = _actor(plan, "s")
        with runner._atomic_firing(said, plan) as firing:
            assert runner._dispatch_step(said, plan, tmp_path, False, None)
            start = firing.time.start
        assert (start == plan.epoch + 90 * MINUTE) is moved, path
        assert (start == plan.epoch + 70 * MINUTE) is not moved, path


def test_the_log_of_a_tool_call_raises_no_agent(tmp_path: Path) -> None:
    # The runtime notes each call of a tool in the context (`tools.calls`),
    # and an agent's default view shows `tools.*`. That log is the runtime's
    # record, no value passed from one firing to another: it carries no
    # time. Stamped with the end of the call, it made every agent of the run
    # start no earlier than the last tool call it was shown, and so what
    # came after an agent depended on the number of workers.
    code = (
        "import sys, time; time.sleep(0.2); open(sys.argv[1], 'w').write(open(sys.argv[2]).read())"
    )

    @tool(cmd=sys.executable, args=["-c", code, "{out.Out}", "{in.In}"])
    class Build:
        class Ports:
            In = Port[File](direction="in")
            Out = Port[File](direction="out", ext=".txt")

    @task
    class Start:
        _done: bool = False

        class Ports:
            Out = Port[Any](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: not self._done)
        def once(self) -> Any:
            self._done = True
            return "go"

    @agent(prompt="say", transport="mock", mock_outputs={"Out": "hello"})
    class Say:
        class Ports:
            In = Port[Any](direction="in")
            Out = Port[str](direction="out")

    @workflow(inputs={"In": File(ext=".txt")}, outputs={"Out": str, "Built": File(ext=".txt")})
    def flow() -> None:
        build = Build()
        s = Start()
        say = Say()
        connect("In", build.In)
        connect(build.Out, "Built")
        connect(s.Out, say.In)
        connect(say.Out, "Out")

    source = tmp_path / "source.txt"
    source.write_text("source")
    for workers in (1, 4):
        run(
            flow,
            inputs={"In": str(source)},
            out_dir=str(tmp_path),
            run_id=f"r{workers}",
            max_workers=workers,
        )
        lines = (tmp_path / f"r{workers}" / "run.wf-journal.jsonl").read_text().splitlines()
        start = json.loads(lines[0])["header"]["start"]
        entries = [json.loads(line) for line in lines[1:]]
        actors = [entry.get("actor") for entry in entries]
        if workers == 1:
            # The tool's call ended before the agent began, and its log was
            # in the view the agent was given.
            assert actors.index("build") < actors.index("say")
        (said,) = [entry for entry in entries if entry.get("actor") == "say"]
        # The agent's token is at the start of the run, and so is its firing:
        # the tool, which ran for 0.2 s, has nothing to do with it.
        assert said["start"] == start, workers


def test_an_action_that_gives_nothing_does_not_hold_its_write(tmp_path: Path) -> None:
    # A task with no input whose action writes and gives nothing did not
    # fire: there is no firing whose end the write could wait for. Held for
    # the delay of the action, the write landed as time that moved, the
    # action was asked again, read what it had written (which raised its
    # start), wrote again, and the run never ended.
    ran: list[int] = []

    @context(read=["global.*"], write=["global.*"])
    @task
    class Counter:
        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1}, delay=minutes(5))
        def count(self, ctx: Any) -> None:
            ran.append(1)
            ctx.set("global.count", (ctx.get("global.count") or 0) + 1)

    @workflow(outputs={"Out": int})
    def flow() -> None:
        c = Counter()
        connect(c.Out, "Out")

    # Ten hours would be a hundred and twenty rounds.
    run(flow, out_dir=str(tmp_path), run_id="r", until=minutes(600))

    assert len(ran) == 1
    record = json.loads((tmp_path / "r" / "run.wf-context.json").read_text())
    assert record["contextStore"]["global"] == {"count": 1}


@pytest.mark.parametrize("writer", ["measured, ahead of the clock", "after the clock passed it"])
def test_a_write_lands_behind_what_is_held_for_an_earlier_tag(tmp_path: Path, writer: str) -> None:
    # The context takes its writes in the order of their tags. A write made
    # at once first lets land what is held up to its own tag. That is the
    # clock for most, but a measured firing (an agent) writes at the time it
    # has taken, which on the logical clock is later than the run's clock
    # until its end has moved it.
    Planner = _writer(minutes(30))

    @workflow(inputs={"W": Any}, outputs={"Wrote": Any})
    def flow() -> None:
        w = Planner()
        connect("W", w.In)
        connect(w.Out, "Wrote")

    plan = _plan(flow)
    plan.work_dir = str(tmp_path)
    plan.clock.logical = plan.epoch
    _put(plan, "W", "held", 0)
    planner = _actor(plan, "w")
    assert runner._step_actor(planner, plan, tmp_path, False)
    assert [entry["tag"] for entry in plan.context_time.held] == [plan.epoch + 30 * MINUTE]

    if writer == "measured, ahead of the clock":
        # A firing with no declared delay that began 45 minutes ago, while
        # the logical clock has not moved.
        firing = _time_runtime.FiringTime(plan.epoch, None, None)
        firing._began -= 45 * 60 * 1_000_000_000
        expected = plan.epoch + 45 * MINUTE
    else:
        # The clock has passed the held write, and nobody has read since.
        plan.clock.logical = plan.epoch + 50 * MINUTE
        firing = _time_runtime.FiringTime(plan.epoch, plan.epoch + 50 * MINUTE, 0)
        expected = plan.epoch + 50 * MINUTE
    before = _time_runtime.set_current(firing)
    try:
        _context_runtime._apply_context_patch(
            plan,
            planner,
            _context_runtime._actor_context_policy(planner),
            {"ops": [{"op": "set", "path": "global.plan", "value": "last"}]},
            source="agent",
        )
    finally:
        _time_runtime.set_current(before)

    assert plan.context_time.held == []
    assert plan.context_store["global"] == {"plan": "last"}
    assert plan.context_time.tags["global.plan"] - expected in range(0, SECOND)


def test_the_tags_are_read_and_changed_with_the_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The tags are a tree (`ContextTime`) that a stamp changes in several
    # places. Each reading and each change is made with the context's lock
    # held: a reading on another thread found less than one before it did
    # between two changes of a stamp (`view_tag`, on a free-threaded build:
    # one reading in twenty-five), and no tag at all while a replay put the
    # tags back (two readings in five).
    accesses: list[tuple[str, bool]] = []
    within = {"_tag_of_path", "_stamp", "tags", "state", "restore", "__getattribute__"}

    class Owned:
        """The context's lock, which knows the thread that holds it."""

        def __init__(self) -> None:
            self._lock = threading.Lock()
            self.owner: int | None = None

        def __enter__(self) -> None:
            self._lock.acquire()
            self.owner = threading.get_ident()

        def __exit__(self, *exc: Any) -> None:
            self.owner = None
            self._lock.release()

        def locked(self) -> bool:
            return self._lock.locked()

    def note(lock: Owned | None) -> None:
        if lock is None:
            return
        frame = sys._getframe(2)
        while frame.f_back is not None and frame.f_code.co_name in within:
            frame = frame.f_back
        accesses.append((frame.f_code.co_name, lock.owner == threading.get_ident()))

    class Watched(_context_runtime.ContextTime):
        lock: Owned | None = None

        def __getattribute__(self, name: str) -> Any:
            if name == "_index":
                note(self.lock)
            return super().__getattribute__(name)

        def __setattr__(self, name: str, value: Any) -> None:
            if name == "_index":
                note(self.lock)
            super().__setattr__(name, value)

    init = runner.FifoPlan.__init__

    def watched(self: Any, *args: Any, **kwargs: Any) -> None:
        init(self, *args, **kwargs)
        self._context_lock = Owned()
        self.context_time = Watched()
        self.context_time.lock = self._context_lock

    monkeypatch.setattr(runner.FifoPlan, "__init__", watched)

    stop = threading.Event()

    @context(read=["global.*"], write=["global.*"])
    @task
    class Noter:
        class Ports:
            In = Port[Tick](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def note(self, tick: Tick, ctx: Any) -> int:
            ctx.set("global.note", tick.index)
            return tick.index

    @context(read=["global.*"], write=[])
    @task
    class Reader:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def read(self, index: int, ctx: Any) -> Any:
            ctx.view()
            plan = ctx.get("global.plan")
            if plan is not None:
                stop.set()
            return plan

    Planner = _writer(minutes(30))

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        h = Hourly()
        o = Often()
        p = Planner()
        n = Noter()
        r = Reader()
        connect(h.Tick, p.In)
        connect(o.Tick, n.In)
        connect(n.Out, r.In)
        connect(r.Out, "Out")

    # Stopped once the plan is read: a checkpoint. Then resumed from it, and
    # from the journal at the planner's first firing.
    first = tmp_path / "first"
    with pytest.raises(RunStopped):
        run(flow, out_dir=str(tmp_path), run_id="first", until=minutes(185), stop=stop)
    run(flow, out_dir=str(tmp_path), run_id="second", resume_from=str(first), until=minutes(185))
    steps = json.loads((first / "run.wf-queues.json").read_text())["steps"]
    step = next(i for i, e in enumerate(steps, 1) if e["actorInstanceName"] == "p")
    run(
        flow,
        out_dir=str(tmp_path),
        run_id="third",
        resume_from=str(first),
        at_step=step,
        until=minutes(185),
    )

    assert [where for where, held in accesses if not held] == []
    assert {where for where, _held in accesses} >= {
        "view_tag",
        "get",
        "_land",
        "_apply_context_patch",
        "record",
        "replay_firing",
        "write_checkpoint",
        "restore_checkpoint",
    }


def test_a_stamp_takes_time_in_the_length_of_its_path() -> None:
    # A path is stamped, and its tag read, in the length of the path and not
    # in the number of paths written: every write is stamped with the lock
    # of the context held, which each other worker waits for. With a walk
    # over every path written, ten thousand keys under one path took 37 s.
    stamps = _context_runtime.ContextTime()
    plan = type(
        "Plan",
        (),
        {
            "context_time": stamps,
            "context_config": {"mode": "scoped"},
            "_context_lock": threading.Lock(),
        },
    )()
    policy = {"read": ["global.*"]}
    began = time.perf_counter()
    for index in range(20_000):
        _context_runtime._stamp(stamps, f"global.notes.k{index}", index)
        assert _context_runtime._tag_of_path(stamps, f"global.notes.k{index}") == index
        assert _context_runtime.view_tag(plan, policy) == index
        if time.perf_counter() - began > 10:
            pytest.fail(f"{index} paths stamped in 10 s")
    assert _context_runtime._tag_of_path(stamps, "global.notes.k7") == 7
    assert _context_runtime._tag_of_path(stamps, "global") == 19_999
    # A stamp of what holds them stands for them all from here.
    _context_runtime._stamp(stamps, "global.notes", 5)
    assert stamps.tags == {"global.notes": 19_999}


def test_the_tags_are_kept_flat() -> None:
    # A checkpoint and a journal entry keep the tags by path, as they did
    # before the tags were a tree, and give back the same readings.
    stamps = _context_runtime.ContextTime()
    _context_runtime._stamp(stamps, "global.plan", 90)
    _context_runtime._stamp(stamps, "global.plan.steps", 30)
    _context_runtime._stamp(stamps, "agent.a.notes", 10)
    state = stamps.state()
    assert state["tags"] == {"global.plan": 90, "global.plan.steps": 90, "agent.a.notes": 10}

    again = _context_runtime.ContextTime()
    again.restore(json.loads(json.dumps(state)))
    assert again.tags == state["tags"]
    for path in ("", "global", "global.plan.steps.first", "agent", "agent.a.notes.x", "other"):
        assert _context_runtime._tag_of_path(again, path) == _context_runtime._tag_of_path(
            stamps, path
        ), path


@pytest.mark.parametrize("mode", ["scoped", "full"])
def test_a_view_is_copied_with_the_lock_held(mode: str) -> None:
    # A view is a copy of the store, made on the firing's worker thread while
    # another worker may write. Copied with no lock, a run whose store is
    # large ended with "dictionary changed size during iteration" (on a
    # free-threaded build, in every run).
    seen: list[Any] = []
    plan = _plan(_two(seen))
    plan.context_config["mode"] = mode
    held: list[bool] = []
    lock = plan._context_lock

    class Noted(dict):  # type: ignore[type-arg]
        def items(self) -> Any:
            held.append(lock.locked())
            return super().items()

        def __deepcopy__(self, memo: dict[int, Any]) -> Any:
            held.append(lock.locked())
            return copy.deepcopy(dict(self), memo)

    plan.context_store = Noted({"global": {"plan": "p"}})
    reader = _actor(plan, "r")
    policy = _context_runtime._actor_context_policy(reader)
    view = _context_runtime._build_context_view(plan, reader, policy)

    assert view == {"global": {"plan": "p"}}
    assert held and all(held)


def test_a_replay_puts_the_context_back_with_its_lock_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A replayed firing puts back what its entry keeps of the context: the
    # store, its version, its commit sequence and its time, all with the lock
    # held, as the journal read them. Put back with none beside other
    # workers, a firing journalled meanwhile kept the store of one entry
    # with the version of another, and a reading of the time found no tag at
    # all. The entry is decoded before the lock is taken.
    flow = _planner_and_reporter([])
    run(flow, out_dir=str(tmp_path), run_id="first", until=minutes(125), max_workers=1)
    steps = json.loads((tmp_path / "first" / "run.wf-queues.json").read_text())["steps"]
    step = next(i for i, e in enumerate(steps, 1) if e["actorInstanceName"] == "p")

    noted: list[tuple[str, bool]] = []
    replaying: list[Any] = []

    def note(what: str) -> None:
        if replaying:
            noted.append((what, replaying[-1]._context_lock.locked()))

    class Noted(dict):  # type: ignore[type-arg]
        def clear(self) -> None:
            note("store")
            super().clear()

        def update(self, *args: Any, **kwargs: Any) -> None:
            note("store")
            super().update(*args, **kwargs)

    replay = _journal_runtime.Journal.replay_firing
    decode = _journal_runtime.decode
    restore = _context_runtime.ContextTime.restore

    def replay_firing(self: Any, plan: Any, actor: Any) -> Any:
        replaying.append(plan)
        try:
            return replay(self, plan, actor)
        finally:
            replaying.pop()

    def decoding(value: Any) -> Any:
        note("decode")
        return decode(value)

    def restoring(self: Any, state: Any) -> None:
        note("time")
        restore(self, state)

    def setting(self: Any, name: str, value: Any) -> None:
        if name in ("context_version", "context_commit_seq"):
            note(name)
        if name == "context_store" and type(value) is dict:
            value = Noted(value)
        object.__setattr__(self, name, value)

    monkeypatch.setattr(_journal_runtime.Journal, "replay_firing", replay_firing)
    monkeypatch.setattr(_journal_runtime, "decode", decoding)
    monkeypatch.setattr(_context_runtime.ContextTime, "restore", restoring)
    monkeypatch.setattr(runner.FifoPlan, "__setattr__", setting)

    run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        at_step=step,
        until=minutes(125),
        max_workers=1,
    )

    assert {what for what, _held in noted} == {
        "decode",
        "store",
        "context_version",
        "context_commit_seq",
        "time",
    }
    assert all(held is (what != "decode") for what, held in noted), noted


def test_a_replay_in_a_nested_workflow_puts_the_context_back_for_the_run(
    tmp_path: Path,
) -> None:
    # A nested workflow's plan shares the run's store. A replay of a writer
    # inside it put the store of its entry on that plan alone: the run, and
    # the next firing of the nested workflow, went on with the store as it
    # was before, and the replayed writes were lost.
    seen: list[Any] = []

    @task
    class Source:
        _left: int = 5

        class Ports:
            Out = Port[int](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: self._left > 0)
        def give(self) -> int:
            self._left -= 1
            return 5 - self._left

    @context(read=["global.*"], write=["global.*"])
    @task
    class Writer:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def write(self, x: int, ctx: Any) -> int:
            ctx.set(f"global.k{x}", x)
            return x

    @context(read=["global.*"], write=[])
    @task
    class Reader:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[Any](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def read(self, x: int, ctx: Any) -> Any:
            keys = sorted((ctx.view().get("global") or {}).keys())
            seen.append((x, keys))
            return keys

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def inner() -> None:
        w = Writer()
        connect("In", w.In)
        connect(w.Out, "Out")

    @workflow(outputs={"Out": Any})
    def flow() -> None:
        s = Source()
        n = inner()
        r = Reader()
        connect(s.Out, n.In)
        connect(n.Out, r.In)
        connect(r.Out, "Out")

    run(flow, out_dir=str(tmp_path), run_id="first", max_workers=1)
    first = list(seen)
    steps = json.loads((tmp_path / "first" / "run.wf-queues.json").read_text())["steps"]
    # Just after the third firing of the nested workflow: three writes of its
    # writer are replayed, the last two are made live.
    step = [i for i, e in enumerate(steps, 1) if e["actorInstanceName"] == "n"][2]
    del seen[:]
    run(
        flow,
        out_dir=str(tmp_path),
        run_id="second",
        resume_from=str(tmp_path / "first"),
        at_step=step,
        max_workers=1,
    )

    def store(run_id: str) -> Any:
        return json.loads((tmp_path / run_id / "run.wf-context.json").read_text())["contextStore"]

    assert store("first")["global"] == {f"k{x}": x for x in range(1, 6)}
    assert store("second") == store("first")
    assert seen == first


def test_a_write_made_at_once_lets_nothing_land_past_until(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    # The clock stops at `until`, and a write held for a later time never
    # lands. A measured firing writes at once, at the time it has taken,
    # which on the logical clock can be past `until`: what is held lands
    # before its write up to `until`, not up to its tag, and what is held
    # past `until` is reported as a leftover.
    Planner = _writer(minutes(30))

    @workflow(inputs={"W": Any}, outputs={"Wrote": Any})
    def flow() -> None:
        w = Planner()
        connect("W", w.In)
        connect(w.Out, "Wrote")

    plan = _plan(flow)
    plan.work_dir = str(tmp_path)
    plan.clock.logical = plan.epoch
    plan.clock.until = plan.epoch + 20 * MINUTE
    _put(plan, "W", "held", 0)
    planner = _actor(plan, "w")
    assert runner._step_actor(planner, plan, tmp_path, False)
    assert [entry["tag"] for entry in plan.context_time.held] == [plan.epoch + 30 * MINUTE]

    # A firing with no declared delay that began 45 minutes ago.
    firing = _time_runtime.FiringTime(plan.epoch, None, None)
    firing._began -= 45 * 60 * 1_000_000_000
    before = _time_runtime.set_current(firing)
    try:
        _context_runtime._apply_context_patch(
            plan,
            planner,
            _context_runtime._actor_context_policy(planner),
            {"ops": [{"op": "set", "path": "global.other", "value": "last"}]},
            source="agent",
        )
    finally:
        _time_runtime.set_current(before)

    assert [entry["tag"] for entry in plan.context_time.held] == [plan.epoch + 30 * MINUTE]
    assert plan.context_store["global"] == {"other": "last"}
    with caplog.at_level("WARNING", logger="wfpy.runner"):
        runner._report_leftover_tokens(plan)
    assert [r.getMessage() for r in caplog.records if "Leftover write" in r.getMessage()] == [
        "Leftover write to the shared context, held for a time the run did not reach: global.plan"
    ]


def test_a_run_with_no_time_holds_no_write(tmp_path: Path) -> None:
    # Nothing is compared with the clock until the run is timed.
    Writer = _writer()
    seen: list[Any] = []
    Reader = _reader(seen)

    @workflow(inputs={"In": Any}, outputs={"Out": Any})
    def flow() -> None:
        w = Writer()
        r = Reader()
        connect("In", w.In)
        connect(w.Out, r.In)
        connect(r.Out, "Out")

    outputs = wall_run(flow, inputs={"In": "p"}, out_dir=str(tmp_path), run_id="r")
    assert outputs["Out"] == ["p"]
    assert _time_runtime.current() is None
