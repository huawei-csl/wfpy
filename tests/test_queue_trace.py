"""The queue trace says which edge each queue is.

The IDE's stepper draws, at each step, every queue's size and last token on
its edge. It finds the edge the way it finds the run overlay's: by the queue's
source path or its endpoints. A trace entry without them has a size and a
token and no edge to show them on.

The file has every queue at every step, since the stepper reads one step
alone. The run keeps of a step only what changed, and makes the file of that:
it is held here to a look at every queue at each step.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest

from wfpy import (
    Port,
    _run_artifacts,
    _run_finalization,
    action,
    connect,
    guard,
    if_,
    loop,
    run,
    task,
    workflow,
)
from wfpy._run_artifacts import QueueTraceCollector
from wfpy.runner import FifoPlan, Queue


@task
class Count:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def emit(self) -> int:
        self._n += 1
        return self._n


@task
class Double:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x * 2


@workflow(outputs={"Out": int})
def flow():
    c = Count()
    d = Double()
    connect(c.Out, d.In)
    connect(d.Out, "Out")


def test_each_queue_in_the_trace_names_the_edge_the_overlay_does(tmp_path: Path) -> None:
    run(flow, out_dir=str(tmp_path), run_id="r", max_workers=1)
    run_dir = tmp_path / "r"
    steps = json.loads((run_dir / "run.wf-queues.json").read_text())["steps"]
    overlay = json.loads((run_dir / "run.wf-viewer.json").read_text())["edges"]
    by_queue = {edge["queueId"]: edge for edge in overlay.values()}

    identity = ("fromEntity", "outPort", "toEntity", "inPort")
    for step in steps:
        for queue in step["queueSizes"]:
            edge = by_queue[queue["queueId"]]
            assert {k: queue.get(k) for k in identity} == {k: edge.get(k) for k in identity}

    first = {q["queueId"]: q for q in steps[0]["queueSizes"]}
    assert first["c.Out-->d.In"]["fromEntity"] == "c"
    assert first["c.Out-->d.In"]["toEntity"] == "d"
    # A queue into the workflow's own output has no entity at that end.
    assert "toEntity" not in first["d.Out-->WF.Out"]


def test_a_queue_no_token_has_reached_carries_no_last_token(tmp_path: Path) -> None:
    run(flow, out_dir=str(tmp_path), run_id="r", max_workers=1)
    steps = json.loads((tmp_path / "r" / "run.wf-queues.json").read_text())["steps"]

    first = {q["queueId"]: q for q in steps[0]["queueSizes"]}
    # After the first firing (Count), nothing has reached the output yet: the
    # stepper shows that edge as not carried, and must be able to tell.
    assert steps[0]["actorInstanceName"] == "c"
    assert "lastToken" not in first["d.Out-->WF.Out"]
    assert "lastToken" in first["c.Out-->d.In"]


@task
class Pairs:
    """Emits a different list three times: tokens that go to edge-tokens/ files.

    Not a dict: a dict returned for one output is read as ``{port: value}``.
    """

    _n: int = 0

    class Ports:
        Out = Port[list](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def emit(self) -> list[int]:
        self._n += 1
        return [self._n]


@task
class Keep:
    class Ports:
        In = Port[list](direction="in")
        Out = Port[list](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: list[int]) -> list[int]:
        return x


@workflow(outputs={"Out": list})
def pairs():
    p = Pairs()
    k = Keep()
    connect(p.Out, k.In)
    connect(k.Out, "Out")


def test_the_last_token_at_each_step_is_the_token_then(tmp_path: Path) -> None:
    run(pairs, out_dir=str(tmp_path), run_id="r", max_workers=1)
    steps = json.loads((tmp_path / "r" / "run.wf-queues.json").read_text())["steps"]

    # What the stepper opens for the edge into Keep, step by step: each token
    # as it was when it was the last one, not the run's final token.
    seen = []
    for step in steps:
        queue = next(q for q in step["queueSizes"] if q["queueId"] == "p.Out-->k.In")
        content = json.loads(Path(queue["lastToken"]).read_text())
        if not seen or seen[-1] != content:
            seen.append(content)
    assert seen == [[1], [2], [3]]


# ── The file, held to a look at every queue at each step ─────────────────


def _every_queue(plan: Any, path: tuple[str, ...] = ()) -> Iterator[dict[str, Any]]:
    """Each queue of *plan* and of its nested workflows, as a step says it."""
    for queue in plan.all_queues:
        entry: dict[str, Any] = {
            "scope": plan.name,
            "queueId": queue.id,
            "size": queue.waiting(),
        }
        if path:
            entry["instancePath"] = list(path)
        if queue.overlay_ast_path:
            entry["overlayAstPath"] = queue.overlay_ast_path
        edge = plan.edge_info_by_queue_id[queue.id]
        for key in ("fromEntity", "outPort", "toEntity", "inPort"):
            if edge.get(key):
                entry[key] = edge[key]
        if queue.id in plan.edge_last_token_by_queue_id:
            entry["lastToken"] = plan.edge_last_token_by_queue_id[queue.id]
        yield entry
    for actor in plan.actors:
        if actor.kind == "workflow":
            yield from _every_queue(actor.sub_plan, (*path, actor.name))


@task
class Say:
    """A text and an object that JSON has no form of, in turn."""

    _n: int = 0

    class Ports:
        Out = Port[object](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 4)
    def say(self) -> object:
        self._n += 1
        return [None, 'a "quoted"\n\u00e9 \U0001f600 text', {1, 2}, "y" * 50][self._n - 1]


@task
class Pass:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: object) -> object:
        return x


@task
class Breaks:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: object) -> object:
        raise RuntimeError("no more")


@workflow(inputs={"In": object}, outputs={"Out": object})
def child():
    a = Pass()
    b = Pass()
    connect("In", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


@workflow(inputs={"In": object}, outputs={"Out": object})
def child_of_children():
    one = child()
    two = child()
    connect("In", one.In)
    connect(one.Out, two.In)
    connect(two.Out, "Out")


@workflow(outputs={"Out": object})
def plain():
    s = Say()
    p = Pass()
    connect(s.Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": object})
def nested():
    s = Say()
    first = child_of_children()
    again = child()
    connect(s.Out, first.In)
    connect(first.Out, again.In)
    connect(again.Out, "Out")


@workflow()
def constructs():
    each = loop([1, 2, 3])
    with each:
        p = Pass()
        connect(each.item, p.In)
        choice = if_(p.Out)
        with choice.then:
            inner = loop(["a", "b"])
            with inner:
                q = Pass()
                connect(inner.item, q.In)


@workflow(outputs={"Out": object})
def broken():
    s = Say()
    b = Breaks()
    p = Pass()
    connect(s.Out, p.In)
    connect(p.Out, b.In)
    connect(b.Out, "Out")


@workflow()
def nothing_fires():
    p = Pass()
    q = Pass()
    connect(p.Out, q.In)


@pytest.mark.parametrize("part", [None, 16], ids=["a-step-at-once", "a-step-queue-by-queue"])
@pytest.mark.parametrize(
    "flow_of", [plain, nested, constructs, broken, nothing_fires], ids=lambda wf: wf.__name__
)
def test_a_step_says_every_queue_as_a_look_at_them_all_then(
    flow_of: Any, part: int | None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """One worker, so that nothing fires between the run's look and the
    test's. With *part*, every text is a long one (`_TEXT_PART`): a step is
    written queue by queue, and its texts a part at a time."""
    if part:
        monkeypatch.setattr(_run_artifacts, "_TEXT_PART", part)
    looks: list[dict[str, Any]] = []
    record_fire = QueueTraceCollector.record_fire

    def recorded(self: QueueTraceCollector, plan: Any, actor: Any) -> None:
        record_fire(self, plan, actor)
        looks.append(
            {
                "step": len(looks) + 1,
                "workflowName": flow_of.__name__,
                "actorInstanceName": actor.name,
                "actorKind": actor.kind,
                "actorFireCount": actor.fire_count,
                "queueSizes": list(_every_queue(plan)),
                "journalSeq": plan.journal.seq,
            }
        )

    monkeypatch.setattr(QueueTraceCollector, "record_fire", recorded)
    try:
        run(flow_of, out_dir=str(tmp_path), run_id="r", max_workers=1)
    except RuntimeError:
        assert flow_of is broken
    text = (tmp_path / "r" / "run.wf-queues.json").read_text()
    said = json.loads(text)
    assert said["steps"] == json.loads(_run_artifacts._runtime_json_dumps(looks))
    assert " ".join(said) == "version workflowName finishedAt stepCount steps leftovers"
    assert (said["version"], said["workflowName"]) == (1, flow_of.__name__)
    assert said["stepCount"] == len(looks) and bool(looks) == (flow_of is not nothing_fires)
    # A step is one line of the file, for whoever greps it.
    assert sum('"actorInstanceName"' in line for line in text.splitlines()) == len(looks)


def test_a_run_keeps_of_a_step_what_changed_alone(tmp_path: Path, monkeypatch: Any) -> None:
    """The file grows with the number of queues at each step; what the run
    keeps of a step is the two queues a firing takes from and puts on."""
    kept: list[QueueTraceCollector] = []
    text = QueueTraceCollector.text
    monkeypatch.setattr(
        QueueTraceCollector, "text", lambda self, *a: (kept.append(self), text(self, *a))[1]
    )

    def many() -> None:
        last = Count().Out
        for _ in range(30):
            node = Pass()
            connect(last, node.In)
            last = node.Out

    run(workflow(many), out_dir=str(tmp_path), run_id="r", max_workers=1)
    (collector,) = kept
    assert len(collector.steps) == 62
    assert len(collector.steps[0].changed) == 30  # every queue, once
    assert max(len(step.changed) for step in collector.steps[1:]) == 2


def _one_queue(token: object, make_actor: Any) -> tuple[FifoPlan, Any]:
    """A plan of one queue that *token* passed, and an actor that fired."""
    plan = FifoPlan(name="wf")
    queue = Queue(queue_id="q")
    plan.all_queues = [queue]
    plan.edge_last_token_by_queue_id[queue.id] = token
    plan.queue_trace = QueueTraceCollector(enabled=True, workflow_name="wf")
    actor = make_actor("a")
    plan.queue_trace.record_fire(plan, actor)
    return plan, actor


def test_a_step_that_comes_while_the_file_is_written_is_not_in_it(
    tmp_path: Path, make_actor: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A stop at once writes the file while a firing it left may still end."""
    plan, actor = _one_queue("then", make_actor)
    write_parts = _run_artifacts._write_parts

    def and_a_step(tmp: Path, parts: Iterator[str], given_up: Any) -> None:
        def each() -> Iterator[str]:
            for part in parts:
                plan.edge_last_token_by_queue_id[plan.all_queues[0].id] = "later"
                plan.queue_trace.record_fire(plan, actor)
                yield part

        write_parts(tmp, each(), given_up)

    monkeypatch.setattr(_run_artifacts, "_write_parts", and_a_step)
    _run_finalization._write_queue_trace(plan, tmp_path, datetime.now(timezone.utc))
    said = json.loads((tmp_path / "run.wf-queues.json").read_text())
    assert said["stepCount"] == 1
    assert [[q["lastToken"] for q in step["queueSizes"]] for step in said["steps"]] == [["then"]]


def test_a_long_token_of_the_trace_is_given_up_within_it(make_actor: Any) -> None:
    """A text is escaped a part at a time inside the trace too: a stop at
    once that gives the write up waits for a part, never for the text."""
    plan, _ = _one_queue("x" * (_run_artifacts._TEXT_PART + 1), make_actor)
    collector = plan.queue_trace
    with _run_artifacts.given_up_when(lambda: True), pytest.raises(_run_artifacts.WritesGivenUp):
        list(collector.text(collector.steps, "t", []))


def test_a_file_written_in_parts_is_whole_or_not_there(tmp_path: Path) -> None:
    """Given up between two parts, or a part that cannot be made: the file
    there before stays, and nothing half written is beside it."""
    path = tmp_path / "run.wf-queues.json"
    write = _run_artifacts._write_text_atomic
    assert write(path, iter(["one ", "whole"])) and path.read_text() == "one whole"

    made: list[int] = []

    def parts(fails: bool) -> Iterator[str]:
        for n in range(5):
            if fails and n == 2:
                raise ValueError("no such part")
            made.append(n)
            yield str(n)

    assert not write(path, parts(fails=False), abandoned=lambda: len(made) > 2)
    assert made == [0, 1, 2], "parts are made on after the write was given up"
    with pytest.raises(ValueError, match="no such part"):
        write(path, parts(fails=True))
    assert path.read_text() == "one whole"
    assert [f.name for f in tmp_path.iterdir()] == ["run.wf-queues.json"]
