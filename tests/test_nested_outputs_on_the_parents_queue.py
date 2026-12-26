"""A nested workflow's output port has no queue of its own.

The firing of the producer inside the child puts its token on the parent's
queue for that edge (one a consumer where the output fans out), and queues
it at its end, as any output (`runner._Outlet`, `_atomic_firing`): where the
token is follows from that firing's end alone, and nothing moves tokens
between two queues outside a firing. A `File` output is copied into the
parent's folder inside that firing, so the copy happens or fails with it.

Here: the plan's queues, each shape's outputs (a fan-out, an output nothing
reads, the parent's own output, a child in a child, several tokens, a file,
a workflow instance, an `if_` branch, a `loop` body), and the resumes of a
run stopped inside the child and at its boundary, at every step and from a
checkpoint: whole outputs, none twice.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

import pytest

from wfpy import File, Port, action, connect, guard, if_, loop, run, run_out_dir, task, workflow
from wfpy.runner import _build_workflow_graph, _Outlet, build_plan


class Calls:
    """How many times each task's body ran, and where a test breaks one."""

    def __init__(self) -> None:
        self.by_actor: dict[str, int] = {}
        self.broken: set[str] = set()

    def fired(self, name: str, token: Any) -> None:
        if name in self.broken:
            raise ValueError(f"{name} is broken")
        self.by_actor[name] = self.by_actor.get(name, 0) + 1


CALLS = Calls()


@pytest.fixture(autouse=True)
def _calls() -> Any:
    CALLS.by_actor.clear()
    CALLS.broken.clear()
    yield
    CALLS.broken.clear()


@task
class Count:
    _n: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 3)
    def go(self) -> str:
        self._n += 1
        CALLS.fired("count", self._n)
        return f"t{self._n}"


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        CALLS.fired("up", x)
        return x.upper()


@task
class Bang:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        CALLS.fired("bang", x)
        return x + "!"


@task
class Write:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        CALLS.fired("write", x)
        path = Path(run_out_dir()) / "scratch" / f"{x}.txt"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(x)
        return str(path)


@task
class Read:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, path: Any) -> str:
        CALLS.fired("read", path)
        return f"{Path(str(path)).name}={Path(str(path)).read_text()}"


@workflow(inputs={"In": str}, outputs={"Out": str, "Unread": str})
def child():
    u = Up()
    b = Bang()
    connect("In", u.In)
    connect(u.Out, "Out")
    connect("In", b.In)
    connect(b.Out, "Unread")


@workflow(inputs={"In": str}, outputs={"Out": str})
def grand():
    c = child()
    connect("In", c.In)
    connect(c.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": File(ext=".txt")})
def files():
    w = Write()
    connect("In", w.In)
    connect(w.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def passed():
    connect("In", "Out")


@workflow(outputs={"Direct": str, "Fanned": str, "Deep": str, "Read": str, "Passed": str})
def top():
    n = Count()
    c = child()
    g = grand()
    f = files()
    p = passed()
    after = Bang()
    r = Read()
    connect(n.Out, c.In)
    connect(n.Out, g.In)
    connect(n.Out, f.In)
    connect(n.Out, p.In)
    connect(c.Out, "Direct")
    connect(c.Out, after.In)
    connect(after.Out, "Fanned")
    connect(g.Out, "Deep")
    connect(f.Out, r.In)
    connect(r.Out, "Read")
    connect(p.Out, "Passed")


_WHOLE = {
    "Direct": ["T1", "T2", "T3"],
    "Fanned": ["T1!", "T2!", "T3!"],
    "Deep": ["T1", "T2", "T3"],
    "Read": ["f__Out__0.txt=t1", "f__Out__1.txt=t2", "f__Out__2.txt=t3"],
    "Passed": ["t1", "t2", "t3"],
}


def _plan(wf: Any) -> Any:
    wf_def = wf._wfpy_workflow
    return build_plan(_build_workflow_graph(wf_def), wf_def)


def _queue_ids(plan: Any) -> list[str]:
    return [q.id for q in plan.all_queues]


def _trace(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "run.wf-queues.json").read_text())


def test_a_nested_output_port_has_no_queue_and_puts_on_the_parents() -> None:
    plan = _plan(top)
    by_name = {a.name: a for a in plan.actors}
    child_plan = by_name["c"].sub_plan
    # The child's queues are its input side only.
    assert _queue_ids(child_plan) == ["WF.In-->u.In", "WF.In-->b.In"]
    assert child_plan.wf_output_queues == {"Out": [], "Unread": []}
    up = {a.name: a for a in child_plan.actors}["u"]
    (outlet,) = up.out_queues["Out"]
    assert isinstance(outlet, _Outlet) and outlet.id == "u.Out-->WF.Out"
    # One queue a consumer of the parent's, the queues the parent's plan has.
    assert [t.id for t in outlet.targets] == ["c.Out-->WF.Direct", "c.Out-->after.In"]
    assert all(t in plan.all_queues for t in outlet.targets)
    # An output nothing reads: no queue at all.
    (unread,) = {a.name: a for a in child_plan.actors}["b"].out_queues["Out"]
    assert unread.targets == []
    # A child in a child: the grandchild's producer puts through two edges
    # onto the top's queue.
    inner = {a.name: a for a in by_name["g"].sub_plan.actors}["c"].sub_plan
    (deep,) = {a.name: a for a in inner.actors}["u"].out_queues["Out"]
    (middle,) = deep.targets
    assert isinstance(middle, _Outlet) and middle.id == "c.Out-->WF.Out"
    assert [t.id for t in middle.targets] == ["g.Out-->WF.Deep"]
    # An input passed straight to the output: the feed puts on the parent's.
    (straight,) = by_name["p"].sub_plan.wf_input_queues["In"]
    assert isinstance(straight, _Outlet)
    assert [t.id for t in straight.targets] == ["p.Out-->WF.Passed"]


@pytest.mark.parametrize("workers", [1, 4])
def test_every_shape_gives_its_outputs(tmp_path: Path, workers: int) -> None:
    outputs = run(top, out_dir=str(tmp_path), run_id="r", max_workers=workers)
    read = sorted(outputs["Read"])
    assert {**{k: sorted(v) for k, v in outputs.items()}, "Read": read} == _WHOLE
    trace = _trace(tmp_path / "r")
    assert trace["leftovers"] == []
    ids = {q["queueId"] for step in trace["steps"] for q in step["queueSizes"]}
    assert not ids & {"u.Out-->WF.Out", "b.Out-->WF.Unread", "w.Out-->WF.Out"}, ids
    # Each file copied once, beside its siblings, for the instance and token.
    copied = sorted(p.name for p in (tmp_path / "r" / "work").glob("f__Out__*.txt"))
    assert copied == ["f__Out__0.txt", "f__Out__1.txt", "f__Out__2.txt"]


def test_the_overlay_keeps_the_childs_boundary_edge_and_the_parents(tmp_path: Path) -> None:
    run(top, out_dir=str(tmp_path), run_id="r", max_workers=1)
    edges = json.loads((tmp_path / "r" / "run.wf-viewer.json").read_text())["edges"]
    assert edges["queue:c/u.Out-->WF.Out"]["lastToken"] == "T3"
    assert edges["queue:c.Out-->after.In"]["lastToken"] == "T3"
    assert edges["queue:c.Out-->WF.Direct"]["lastToken"] == "T3"
    assert edges["queue:g/c/u.Out-->WF.Out"]["lastToken"] == "T3"
    assert edges["queue:g/c.Out-->WF.Out"]["lastToken"] == "T3"
    assert edges["queue:c/b.Out-->WF.Unread"]["lastToken"] == "t3!"


def test_a_producers_entry_names_the_parents_queue(tmp_path: Path) -> None:
    run(top, out_dir=str(tmp_path), run_id="r", max_workers=1)
    lines = (tmp_path / "r" / "run.wf-journal.jsonl").read_text().splitlines()[1:]
    produced = {(e["actor"], qid) for e in map(json.loads, lines) for qid, _tokens in e["produced"]}
    assert ("c/u", "c.Out-->WF.Direct") in produced
    assert ("c/u", "c.Out-->after.In") in produced
    assert ("g/c/u", "g.Out-->WF.Deep") in produced
    assert not any(actor == "c/b" for actor, _ in produced)  # an output nothing reads


@pytest.mark.parametrize("broken", ["up", "after"], ids=["inside-the-child", "at-its-boundary"])
def test_a_run_failed_inside_or_beside_a_child_resumes_whole(tmp_path: Path, broken: str) -> None:
    """A failure in the child's producer (``up``) or in the parent's
    consumer of its output (``after`` is a `Bang`, ``bang``): resumed from
    its checkpoint and at every step of its trace, each output whole and
    none twice."""
    CALLS.broken = {"up" if broken == "up" else "bang"}
    with pytest.raises(ValueError, match="is broken"):
        run(top, out_dir=str(tmp_path), run_id="first", max_workers=1)
    CALLS.broken = set()
    first = tmp_path / "first"
    checkpoint = json.loads((first / "run.wf-checkpoint.json").read_text())
    assert checkpoint["failed"]
    outputs = run(top, out_dir=str(tmp_path), run_id="again", resume_from=str(first))
    assert {k: sorted(v) for k, v in outputs.items()} == _WHOLE
    for step in range(len(_trace(first)["steps"]) + 1):
        outputs = run(
            top, out_dir=str(tmp_path), run_id=f"at{step}", resume_from=str(first), at_step=step
        )
        assert {k: sorted(v) for k, v in outputs.items()} == _WHOLE, step


def test_a_run_resumed_at_each_step_replays_the_childs_outputs_once(tmp_path: Path) -> None:
    run(top, out_dir=str(tmp_path), run_id="first", max_workers=1)
    first = tmp_path / "first"
    steps = len(_trace(first)["steps"])
    for step in range(steps + 1):
        CALLS.by_actor.clear()
        outputs = run(
            top, out_dir=str(tmp_path), run_id=f"at{step}", resume_from=str(first), at_step=step
        )
        assert {k: sorted(v) for k, v in outputs.items()} == _WHOLE, step
        assert all(n <= 9 for n in CALLS.by_actor.values()), (step, CALLS.by_actor)
    # At the last step every firing is replayed: none runs again.
    assert CALLS.by_actor == {}


@workflow(outputs={"Then": str, "Items": str})
def controls():
    n = Count()
    cond = if_(True)
    with cond.then:
        c = child()
        connect(n.Out, c.In)
        connect(c.Out, "Then")
    items = loop(["x", "y"])
    with items:
        g = grand()
        connect(items.item, g.In)
        connect(g.Out, "Items")


def test_a_child_in_an_if_branch_and_a_loop_body(tmp_path: Path) -> None:
    outputs = run(controls, out_dir=str(tmp_path), run_id="r", max_workers=2)
    assert sorted(outputs["Then"]) == ["T1", "T2", "T3"]
    assert sorted(outputs["Items"]) == ["X", "Y"]
    assert _trace(tmp_path / "r")["leftovers"] == []


@workflow(outputs={"Out": str})
def source():
    n = Count()
    u = Up()
    connect(n.Out, u.In)
    connect(u.Out, "Out")


def test_a_workflow_instance_puts_its_outputs_as_a_firing(tmp_path: Path) -> None:
    """A workflow instance hands on the outputs its run recorded by a firing
    of its own, held and queued at its end as a live child's producers
    queue theirs: the parent's consumer gets each once, in order."""
    run(source, out_dir=str(tmp_path), run_id="recorded")

    @workflow(outputs={"Out": str})
    def parent():
        i = source(instance=str(tmp_path / "recorded"))
        b = Bang()
        connect(i.Out, b.In)
        connect(b.Out, "Out")

    CALLS.by_actor.clear()
    assert run(parent, out_dir=str(tmp_path), run_id="r", max_workers=1)["Out"] == [
        "T1!", "T2!", "T3!",
    ]  # fmt: skip
    assert CALLS.by_actor == {"bang": 3}
    trace = _trace(tmp_path / "r")
    assert trace["leftovers"] == []
    sizes = [
        [q["size"] for q in step["queueSizes"] if q["queueId"] == "i.Out-->b.In"]
        for step in trace["steps"]
    ]
    assert sizes[:2] == [[3], [2]], sizes  # all three queued by one firing


def test_a_files_copy_into_the_parents_folder_fails_with_its_firing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The copy of a nested workflow's `File` output into the parent's
    folder is part of its producer's firing: a copy that fails fails that
    firing (its input given back, the copy's file removed, the run's
    error the firing's), and the run resumed from its checkpoint gives
    each output once."""
    import wfpy.runner as runner

    copy = runner._copy_file_safe
    calls: list[str] = []

    def fails_the_second(src: str, dst: str) -> None:
        calls.append(dst)
        copy(src, dst)
        if len(calls) == 2:
            raise OSError("the disk is full")

    monkeypatch.setattr(runner, "_copy_file_safe", fails_the_second)
    with pytest.raises(OSError, match="the disk is full"):
        run(top, out_dir=str(tmp_path), run_id="first", max_workers=1)
    first = tmp_path / "first"
    work = first / "work"
    assert sorted(p.name for p in work.glob("f__Out__*.txt")) == ["f__Out__0.txt"]
    error = json.loads((first / "run.wf-run.json").read_text())["error"]
    (failed,) = error["firingsFailedOrStopped"]
    assert failed["instance"] == "f/w" and failed["outcome"] == "failed", failed
    lines = (first / "run.wf-journal.jsonl").read_text().splitlines()[1:]
    assert [e["actor"] for e in map(json.loads, lines)].count("f/w") == 1

    monkeypatch.setattr(runner, "_copy_file_safe", copy)
    outputs = run(top, out_dir=str(tmp_path), run_id="again", resume_from=str(first))
    assert sorted(outputs["Read"])[0].endswith("=t1")
    assert sorted(v.split("=")[1] for v in outputs["Read"]) == ["t1", "t2", "t3"]
    assert {k: sorted(v) for k, v in outputs.items() if k != "Read"} == {
        k: v for k, v in _WHOLE.items() if k != "Read"
    }


_CONSUMED = threading.Event()


@task
class Lingers:
    """Ends only once the parent's consumer has fired: the child's
    composite firing ends after its consumer's step."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        CALLS.fired("lingers", x)
        _CONSUMED.wait(10)
        return x


@task
class Signals:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        CALLS.fired("signals", x)
        _CONSUMED.set()
        return x + "."


@workflow(inputs={"In": str}, outputs={"Out": str, "Late": str})
def lingering():
    u = Up()
    s = Lingers()
    connect("In", u.In)
    connect(u.Out, "Out")
    connect("In", s.In)
    connect(s.Out, "Late")


@workflow(inputs={"Text": str}, outputs={"Out": str, "Late": str})
def early():
    c = lingering()
    sig = Signals()
    connect("Text", c.In)
    connect(c.Out, sig.In)
    connect(sig.Out, "Out")
    connect(c.Late, "Late")


def test_a_consumer_that_steps_before_its_child_ends_resumes_at_every_step(
    tmp_path: Path,
) -> None:
    """In parallel the parent's consumer fires on a child's output as soon
    as the producer's firing has queued it, so its step can come before
    the step of the child's composite firing: a resume at each step,
    between the two included, gives each output once."""
    _CONSUMED.clear()
    outputs = run(early, inputs={"Text": "x"}, out_dir=str(tmp_path), run_id="first", max_workers=2)
    assert outputs == {"Out": ["X."], "Late": ["x"]}
    first = tmp_path / "first"
    steps = [s["actorInstanceName"] for s in _trace(first)["steps"]]
    assert steps == ["sig", "c"], steps
    _CONSUMED.set()  # the resumes' order is theirs: no wait
    for step in range(len(steps) + 1):
        CALLS.by_actor.clear()
        outputs = run(
            early, out_dir=str(tmp_path), run_id=f"at{step}", resume_from=str(first),
            at_step=step, max_workers=2,
        )  # fmt: skip
        assert outputs == {"Out": ["X."], "Late": ["x"]}, step
        assert all(n == 1 for n in CALLS.by_actor.values()), (step, CALLS.by_actor)
        record = json.loads((tmp_path / f"at{step}" / "run.wf-run.json").read_text())
        assert "replayStopped" not in record, (step, record["replayStopped"])
