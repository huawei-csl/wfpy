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
    # A queue of another plan, by its plan's instance path (the top's is
    # empty), ``:`` and its id.
    assert ("c/u", ":c.Out-->WF.Direct") in produced
    assert ("c/u", ":c.Out-->after.In") in produced
    assert ("g/c/u", ":g.Out-->WF.Deep") in produced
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

    copy = runner._copy_into
    calls: list[str] = []

    def fails_the_second(src: str, out: Any) -> None:
        calls.append(src)
        copy(src, out)
        if len(calls) == 2:
            raise OSError("the disk is full")

    monkeypatch.setattr(runner, "_copy_into", fails_the_second)
    with pytest.raises(OSError, match="the disk is full"):
        run(top, out_dir=str(tmp_path), run_id="first", max_workers=1)
    first = tmp_path / "first"
    work = first / "work"
    assert sorted(p.name for p in work.iterdir() if "f__Out__" in p.name) == ["f__Out__0.txt"]
    error = json.loads((first / "run.wf-run.json").read_text())["error"]
    (failed,) = error["firingsFailedOrStopped"]
    assert failed["instance"] == "f/w" and failed["outcome"] == "failed", failed
    lines = (first / "run.wf-journal.jsonl").read_text().splitlines()[1:]
    assert [e["actor"] for e in map(json.loads, lines)].count("f/w") == 1

    monkeypatch.setattr(runner, "_copy_into", copy)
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


# ── A queue of the child and one of the parent with the same id ──────────


@task
class Times10:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x * 10


@task
class Plus1000:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x + 1000


@task
class PlusOne:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: int) -> int:
        return x + 1


@task
class TwoNumbers:
    _n: int = 0

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 2)
    def go(self) -> int:
        self._n += 1
        return self._n


@workflow(inputs={"In": int}, outputs={"Out": int, "Side": int})
def same_names():
    i = Times10()
    c = Plus1000()
    connect("In", i.In)
    connect(i.Out, c.In)  # the child's i.Out-->c.In
    connect(i.Out, "Out")
    connect(c.Out, "Side")


@workflow(outputs={"Out": int, "Side": int})
def same_names_above():
    s = TwoNumbers()
    i = same_names()
    c = PlusOne()
    connect(s.Out, i.In)
    connect(i.Out, c.In)  # the parent's i.Out-->c.In
    connect(c.Out, "Out")
    connect(i.Side, "Side")


def test_a_childs_queue_and_its_parents_of_one_id_are_two_queues_of_the_journal(
    tmp_path: Path,
) -> None:
    """The child's producer ``i/i`` puts on the child's ``i.Out-->c.In`` and,
    through its output port, on the parent's ``i.Out-->c.In``. Its journal
    entry names a queue of its own plan by its id and a queue of another
    plan by that plan's instance path, ``:`` and its id (the run's top
    level an empty path): ``[["i.Out-->c.In", [10]], [":i.Out-->c.In",
    [10]]]``. A resume at each step puts each token back on its queue."""
    whole = run(same_names_above, out_dir=str(tmp_path), run_id="first", max_workers=1)
    assert whole == {"Out": [11, 21], "Side": [1010, 1020]}
    first = tmp_path / "first"
    lines = (first / "run.wf-journal.jsonl").read_text().splitlines()[1:]
    produced = [e["produced"] for e in map(json.loads, lines) if e["actor"] == "i/i"]
    assert produced == [
        [["i.Out-->c.In", [10]], [":i.Out-->c.In", [10]]],
        [["i.Out-->c.In", [20]], [":i.Out-->c.In", [20]]],
    ], produced
    for step in range(len(_trace(first)["steps"]) + 1):
        outputs = run(
            same_names_above, out_dir=str(tmp_path), run_id=f"at{step}",
            resume_from=str(first), at_step=step, max_workers=1,
        )  # fmt: skip
        assert outputs == whole, step
        record = json.loads((tmp_path / f"at{step}" / "run.wf-run.json").read_text())
        assert "replayStopped" not in record, (step, record["replayStopped"])


def test_an_entry_naming_a_queue_its_actor_has_not_stops_the_replay_in_words(
    tmp_path: Path,
) -> None:
    run(top, out_dir=str(tmp_path), run_id="first", max_workers=1)
    journal = tmp_path / "first" / "run.wf-journal.jsonl"
    journal.write_text(journal.read_text().replace(":c.Out-->after.In", ":c.Out-->gone.In"))
    steps = len(_trace(tmp_path / "first")["steps"])
    outputs = run(
        top, out_dir=str(tmp_path), run_id="again", resume_from=str(tmp_path / "first"),
        at_step=steps, max_workers=1,
    )  # fmt: skip
    assert {k: sorted(v) for k, v in outputs.items()} == _WHOLE
    record = json.loads((tmp_path / "again" / "run.wf-run.json").read_text())
    assert record["replayStopped"] == "c/u: no output queue :c.Out-->gone.In"


# ── The graph covers which inner node feeds a nested output ──────────────


_WIRE = {"to": "x"}


@workflow(inputs={"In": str}, outputs={"Out": str})
def rewired():
    x = Up()
    y = Bang()
    connect("In", x.In)
    connect("In", y.In)
    if _WIRE["to"] == "x":
        connect(x.Out, "Out")
    else:
        connect(y.Out, "Out")


@workflow(outputs={"Out": str})
def around_rewired():
    n = Count()
    k = rewired()
    connect(n.Out, k.In)
    connect(k.Out, "Out")


@pytest.mark.parametrize("at_step", [None, 2, 4], ids=["checkpoint", "step-2", "step-4"])
def test_a_child_whose_output_is_fed_by_another_node_is_a_changed_graph(
    tmp_path: Path, at_step: int | None
) -> None:
    _WIRE["to"] = "x"
    try:
        before = _plan(around_rewired)
        CALLS.broken = {"bang"}
        with pytest.raises(ValueError, match="is broken"):
            run(around_rewired, out_dir=str(tmp_path), run_id="first", max_workers=1)
        CALLS.broken = set()
        _WIRE["to"] = "y"
        from wfpy._checkpoint_runtime import graph_fingerprint

        assert graph_fingerprint(_plan(around_rewired)) != graph_fingerprint(before)
        with pytest.raises(ValueError, match="the workflow's graph changed since the run"):
            run(
                around_rewired, out_dir=str(tmp_path), resume_from=str(tmp_path / "first"),
                at_step=at_step, max_workers=1,
            )  # fmt: skip
    finally:
        _WIRE["to"] = "x"


# ── A copy is whole or absent ─────────────────────────────────────────────


_CUT_COPY = """
import os, sys
from pathlib import Path
sys.path.insert(0, {tests!r})
import wfpy.runner as runner
import test_nested_outputs_on_the_parents_queue as t
from wfpy import run


def copy(src, out):
    data = Path(src).read_bytes()
    out.write(data[: len(data) // 2])
    out.flush()
    os._exit(9)  # the process ends with the copy half made


runner._copy_into = copy
run(t.files_only, out_dir={out!r}, run_id="cut", max_workers=1)
"""


@workflow(outputs={"Out": File(ext=".txt")})
def files_only():
    n = Count()
    f = files()
    connect(n.Out, f.In)
    connect(f.Out, "Out")


def test_a_copy_cut_half_way_leaves_no_file_a_token_names(tmp_path: Path) -> None:
    """A nested `File` output is copied beside its name and renamed, so a
    process ended in the middle of the copy leaves the name absent, never
    half a file under it."""
    import subprocess
    import sys

    code = _CUT_COPY.format(tests=str(Path(__file__).parent), out=str(tmp_path))
    ended = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert ended.returncode == 9, ended.stderr
    work = tmp_path / "cut" / "work"
    assert (tmp_path / "cut" / "scratch" / "t1.txt").read_text() == "t1"
    assert not list(work.glob("f__Out__*.txt")), list(work.iterdir())


_STOPPED_IN_A_COPY = """
import os, signal, sys, threading, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.default_int_handler)
sys.path.insert(0, {tests!r})
import wfpy.runner as runner
from wfpy import cli

ctl = Path({ctl!r})


def copy(src, out):
    data = Path(src).read_bytes()
    out.write(data[: len(data) // 2])
    out.flush()
    (ctl / "reached").write_text("1")
    while True:  # the copy never ends: the stop at once ends the process
        time.sleep(0.05)


def poke():
    while not (ctl / "reached").exists():
        time.sleep(0.02)
    time.sleep(0.2)
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.5)
    os.kill(os.getpid(), signal.SIGINT)


runner._copy_into = copy
threading.Thread(target=poke, daemon=True).start()
sys.argv = ["wfpy", "run", {source!r}, "--workflow", "files_only", "--out-dir", {out!r},
            "--run-id", "cut"]
cli.main()
"""


def test_a_copy_a_stop_at_once_cuts_leaves_no_file_of_any_name(tmp_path: Path) -> None:
    """`wfpy run` stopped at once while a nested `File` output is copied
    into the parent's folder: the process ends with the copy half made,
    and the look that cut its firing removed the copy's part, so the
    run's `work/` holds no file of the copy, under its name or any other;
    a resume at the step the record names makes it whole."""
    import subprocess
    import sys

    ctl = tmp_path / "ctl"
    ctl.mkdir()
    code = _STOPPED_IN_A_COPY.format(
        tests=str(Path(__file__).parent), ctl=str(ctl), source=__file__, out=str(tmp_path)
    )
    ended = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=120
    )
    assert ended.returncode == -2, ended.stderr  # ended by SIGINT, at once
    assert (ctl / "reached").exists()
    work = tmp_path / "cut" / "work"
    assert not [p.name for p in work.iterdir() if "f__Out__" in p.name], list(work.iterdir())
    record = json.loads((tmp_path / "cut" / "run.wf-run.json").read_text())
    assert record["error"]["stoppedAtOnce"] is True
    (cut,) = record["error"]["firingsLeftRunning"]
    assert cut["instance"] == "f/w", cut
    outputs = run(
        files_only, out_dir=str(tmp_path), run_id="again", resume_from=str(tmp_path / "cut"),
        at_step=record["error"]["resumableAtStep"], max_workers=1,
    )  # fmt: skip
    assert sorted(Path(p).read_text() for p in outputs["Out"]) == ["t1", "t2", "t3"]
    for folder in (tmp_path / "cut" / "work", tmp_path / "again" / "work"):
        assert not [p.name for p in folder.iterdir() if p.name.endswith(".part")]


# ── A feed that fails is said of its nested workflow ─────────────────────


def test_a_feed_that_fails_names_its_nested_workflow(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wfpy.runner as runner

    def fails(actor: Any, sub_plan: Any) -> None:
        actor.in_queues["In"][0].dequeue()
        raise RuntimeError("feed fails")

    monkeypatch.setattr(runner, "_feed_sub_plan", fails)
    with pytest.raises(RuntimeError, match="feed fails"):
        run(files_only, out_dir=str(tmp_path), run_id="r", max_workers=1)
    error = json.loads((tmp_path / "r" / "run.wf-run.json").read_text())["error"]
    assert (error["entityInstanceName"], error["entityInstancePath"]) == ("f", ["f"]), error
    checkpoint = json.loads((tmp_path / "r" / "run.wf-checkpoint.json").read_text())
    (queue,) = [q for q in checkpoint["plan"]["queues"] if q["id"] == "n.Out-->f.In"]
    assert len(queue["tokens"]) == 3  # the one the feed took given back


@pytest.mark.parametrize("held", ["open", "replace"])
def test_the_looks_removal_never_waits_behind_a_copys_disk(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, held: str
) -> None:
    """A copy's `open` of its part and `os.replace` of it to its name ran
    under the guard the stop at once's look takes to remove the firing's
    copies: on a disk that hangs, the look waited behind them, and the
    stop's writes were lost. Only the check of the cut and the note of a
    path are under it now: the look removes at once, and the copy, once its
    call returns, finds the cut and removes what it made."""
    import os
    import time

    from wfpy import _stop_runtime as stop_runtime

    firing = stop_runtime.Firing(("k", "w"), 0, None)
    copies = stop_runtime.Copies(firing)
    part, name = str(tmp_path / ".f.part"), str(tmp_path / "f.txt")
    entered, release = threading.Event(), threading.Event()
    if held == "open":
        real_open = open

        def hanging_open(path: str, mode: str) -> object:
            entered.set()
            release.wait(10)
            return real_open(path, mode)

        monkeypatch.setattr(stop_runtime, "open", hanging_open, raising=False)
        work = lambda: copies.open(part)  # noqa: E731
    else:
        Path(part).write_bytes(b"whole")
        real_replace = os.replace

        def hanging_replace(src: str, dst: str) -> None:
            entered.set()
            release.wait(10)
            real_replace(src, dst)

        monkeypatch.setattr(stop_runtime.os, "replace", hanging_replace)
        work = lambda: copies.place(part, name)  # noqa: E731
    got: list[object] = []
    copier = threading.Thread(target=lambda: got.append(work()), daemon=True)
    copier.start()
    assert entered.wait(10)
    started = time.monotonic()
    # The look: the firing cut, its copies removed.
    firing._end.setdefault("end", (stop_runtime.STOPPED, None, None, True))
    copies.remove()
    assert time.monotonic() - started < 0.5
    release.set()
    copier.join(10)
    assert got == [None if held == "open" else False], got
    assert sorted(p.name for p in tmp_path.iterdir()) == [], list(tmp_path.iterdir())


def test_the_stop_at_once_s_look_removes_no_file_itself(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The look of a stop at once removed a cut firing's copies itself, a
    call into the file system with no bound before the stop's deadline was
    set: a removal that hangs held the whole stop. The look notes them and
    returns; `remove_cut_copies`, on a thread the stop waits for until its
    deadline, removes them."""
    import time

    from wfpy import _stop_runtime as stop_runtime

    stop = stop_runtime.StopRequest()
    firing = stop_runtime.Firing(("k", "w"), 0, None)
    firing.copies = stop_runtime.Copies(firing)
    copied = tmp_path / "f.txt"
    copied.write_bytes(b"whole")
    firing.copies.paths.append(str(copied))
    stop.firings[object()] = firing
    entered, release = threading.Event(), threading.Event()
    real_unlink = stop_runtime._unlink

    def hanging_unlink(path: str) -> None:
        entered.set()
        release.wait(10)
        real_unlink(path)

    monkeypatch.setattr(stop_runtime, "_unlink", hanging_unlink)
    started = time.monotonic()
    assert stop.cut_at_once() == [firing]
    assert time.monotonic() - started < 0.5 and not entered.is_set()
    remover = threading.Thread(target=stop.remove_cut_copies, daemon=True)
    remover.start()
    assert entered.wait(10)
    assert copied.exists()
    release.set()
    remover.join(10)
    assert not copied.exists()


def test_a_stop_at_once_returns_once_the_cut_copies_are_gone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`hard_stop` waits for the thread that removes the cut firings' copies
    until its deadline: a process that ends after the stop would otherwise
    leave a copy its look found half made. The removal is slowed, so a stop
    that did not wait returns with the copy still there."""
    import time

    from wfpy import _stop_runtime as stop_runtime

    stop = stop_runtime.StopRequest()
    firing = stop_runtime.Firing(("k", "w"), 0, None)
    firing.copies = stop_runtime.Copies(firing)
    copied = tmp_path / "f.txt"
    copied.write_bytes(b"whole")
    firing.copies.paths.append(str(copied))
    stop.firings[object()] = firing
    real_unlink = stop_runtime._unlink

    def slow_unlink(path: str) -> None:
        time.sleep(0.5)
        real_unlink(path)

    monkeypatch.setattr(stop_runtime, "_unlink", slow_unlink)
    control = stop_runtime.RunControl(stop, tmp_path, None)
    started = time.monotonic()
    stop_runtime.hard_stop(control)
    assert not copied.exists()
    assert time.monotonic() - started < stop_runtime.STOP_WAITS_S + stop_runtime.END_S


@task
class NamesAGoneFile:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        return str(Path(run_out_dir()) / "never-written.txt")


@workflow(inputs={"In": str}, outputs={"Out": File})
def _gives_a_gone_file() -> None:
    w = NamesAGoneFile()
    connect("In", w.In)
    connect(w.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": File})
def _holds_a_gone_file() -> None:
    g = _gives_a_gone_file()
    connect("In", g.In)
    connect(g.Out, "Out")


def test_a_file_a_token_names_that_is_gone_fails_its_firing_naming_it(tmp_path: Path) -> None:
    """A nested workflow's `File` output naming a file that is not there (a
    run continued from its journal whose stopped run's file was removed):
    the copy into the parent's folder was skipped with a warning and the
    token named a copy never made, so a later firing failed naming the new
    run's `work/` path. Its producer's firing fails, naming the file, as
    wfpy's message to the person."""
    from wfpy._validation_runtime import FileGone, told_to_the_person

    with pytest.raises(FileGone) as gone:
        run(_holds_a_gone_file, inputs={"In": "x"}, out_dir=str(tmp_path), run_id="r")
    said = str(gone.value)
    assert "never-written.txt" in said and "work" not in said.split("names the file")[0], said
    assert told_to_the_person(gone.value) == said
    assert not [p for p in (tmp_path / "r").rglob("*") if p.name.startswith("g__Out")]
    # A first run says what is known, the file not there, and no journal.
    assert said.endswith("which does not exist: nothing to copy into the run's folder"), said
    # A run continued from its journal says so: its firings' files are read
    # where they wrote them.
    (tmp_path / "r" / "run.wf-checkpoint.json").unlink()
    with pytest.raises(FileGone) as again:
        run(
            _holds_a_gone_file,
            out_dir=str(tmp_path),
            run_id="r2",
            resume_from=str(tmp_path / "r"),
        )
    assert str(again.value).endswith(
        "(this run continues another from its journal, and reads each file its firings "
        "gave where they wrote it: was it moved or removed?)"
    ), str(again.value)
