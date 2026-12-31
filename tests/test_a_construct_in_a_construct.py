"""An `if_` or a `loop` in the branch or the body of another.

A construct that runs opens its own branch or body, and nothing below it: an
`if_` in a loop's body is one node of that body, and runs one of its branches
when it fires. Its two branches were open for as long as the loop's body ran,
so both ran for every item, whatever the condition.

Each shape runs whole, and then stopped by a failure at each of its firings
in turn: a construct is one step of the run, at its end, and what had ended
inside it is kept by a continuation, from the checkpoint and from the journal.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import wfpy._checkpoint_runtime as checkpoints
import wfpy.runner as runner
from wfpy import Port, action, connect, guard, if_, loop, run, task, workflow

#: The firings of the run, `name:value`, and the one that fails.
FIRED: list[str] = []
FAILS: list[str] = []


def _fire(said: str) -> None:
    if said in FAILS:
        raise RuntimeError(f"{said} is not ready")
    FIRED.append(said)


@task
class Say:
    """What it is given, under its name."""

    name: str

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def say(self, value: object) -> object:
        _fire(f"{self.name}:{value}")
        return value


@task
class Over:
    """Whether a value is over a limit; always so for a limit of 0."""

    limit: int

    class Ports:
        In = Port[int](direction="in")
        Out = Port[bool](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def compare(self, value: int) -> bool:
        _fire(f"over{self.limit}:{value}")
        return value > self.limit


@task
class Sort:
    """A value on the port of its side, and which side it is."""

    class Ports:
        In = Port[int](direction="in")
        IsOdd = Port[bool](direction="out")
        Odd = Port[int](direction="out")
        Even = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"IsOdd": 1, "Odd": 1})
    @guard(lambda self, value: value % 2 == 1)
    def odd(self, value: int) -> tuple[bool, int]:
        _fire(f"sort:{value}")
        return True, value

    @action(consumes={"In": 1}, produces={"IsOdd": 1, "Even": 1})
    @guard(lambda self, value: value % 2 == 0)
    def even(self, value: int) -> tuple[bool, int]:
        _fire(f"sort:{value}")
        return False, value


def _branches(c: Any, then: Any, else_: Any) -> None:
    with c.then:
        t = Say(name="then")
        connect(then, t.In)
        connect(t.Out, "Then")
    with c.else_:
        e = Say(name="else")
        connect(else_, e.In)
        connect(e.Out, "Else")


def _over(limit: int, value: Any) -> Any:
    o, c = Over(limit=limit), if_(None)
    connect(value, o.In)
    connect(o.Out, c.cond)
    return c


def if_in_a_loop() -> None:
    items = loop([1, 2, 3])
    with items:
        _branches(_over(0, items.item), items.item, items.item)


def if_in_a_loop_never_true() -> None:
    items = loop([1, 2, 3])
    with items:
        _branches(_over(9, items.item), items.item, items.item)


def if_in_a_loop_by_item() -> None:
    items = loop([1, 2, 3])
    with items:
        s, c = Sort(), if_(None)
        connect(items.item, s.In)
        connect(s.IsOdd, c.cond)
        _branches(c, s.Odd, s.Even)


def if_of_a_value_in_a_loop() -> None:
    items = loop([1, 2, 3])
    with items:
        _branches(if_(True), items.item, items.item)


def loop_in_an_if() -> None:
    c = if_(True)
    with c.then:
        items = loop([1, 2])
        with items:
            k = Say(name="then")
            connect(items.item, k.In)
            connect(k.Out, "Then")
    with c.else_:
        m = loop([3, 4])
        with m:
            n = Say(name="else")
            connect(m.item, n.In)
            connect(n.Out, "Else")


def if_in_an_if() -> None:
    c, items = if_(True), loop([5])
    with c.then:
        _branches(if_(False), items.item, items.item)


def loop_in_a_loop() -> None:
    items = loop([[1, 2], [3]])
    with items:
        m = loop(None)
        connect(items.item, m.iter)
        with m:
            k = Say(name="then")
            connect(m.item, k.In)
            connect(k.Out, "Then")


def loop_of_a_value_in_a_loop() -> None:
    items = loop(["a", "b"])
    with items:
        o, m = Say(name="else"), loop([1, 2])
        connect(items.item, o.In)
        connect(o.Out, "Else")
        with m:
            k = Say(name="then")
            connect(m.item, k.In)
            connect(k.Out, "Then")


def loop_if_loop() -> None:
    items = loop([1, 2, 3])
    with items:
        c = _over(1, items.item)
        with c.then:
            m = loop([7, 8])
            with m:
                k = Say(name="then")
                connect(m.item, k.In)
                connect(k.Out, "Then")
        with c.else_:
            m2 = loop([9])
            with m2:
                e = Say(name="else")
                connect(m2.item, e.In)
                connect(e.Out, "Else")


def loop_loop_if_given_ports() -> None:
    items = loop([[1, 2], [3]])
    with items:
        m = loop(items.item)
        with m:
            s = Sort()
            connect(m.item, s.In)
            _branches(if_(s.IsOdd), s.Odd, s.Even)


def if_loop_if() -> None:
    c = if_(True)
    with c.then:
        items = loop([1, 2])
        with items:
            _branches(_over(0, items.item), items.item, items.item)
    with c.else_:
        x = loop([4])
        with x:
            n = Say(name="never")
            connect(x.item, n.In)


#: Each shape, and what its two outputs give.
SHAPES: dict[str, tuple[Callable[[], None], list[Any], list[Any]]] = {
    "if-in-a-loop": (if_in_a_loop, [1, 2, 3], []),
    "if-in-a-loop-never-true": (if_in_a_loop_never_true, [], [1, 2, 3]),
    "if-in-a-loop-by-item": (if_in_a_loop_by_item, [1, 3], [2]),
    "if-of-a-value-in-a-loop": (if_of_a_value_in_a_loop, [1, 2, 3], []),
    "loop-in-an-if": (loop_in_an_if, [1, 2], []),
    "if-in-an-if": (if_in_an_if, [], [5]),
    "loop-in-a-loop": (loop_in_a_loop, [1, 2, 3], []),
    "loop-of-a-value-in-a-loop": (loop_of_a_value_in_a_loop, [1, 2, 1, 2], ["a", "b"]),
    "loop-if-loop": (loop_if_loop, [7, 8, 7, 8], [9]),
    "if-loop-if": (if_loop_if, [1, 2], []),
    "loop-loop-if-given-ports": (loop_loop_if_given_ports, [1, 3], [2]),
}


@pytest.fixture(autouse=True)
def _afresh() -> None:
    FIRED.clear()
    FAILS.clear()


def _flow(shape: str) -> Any:
    return workflow(outputs={"Then": object, "Else": object})(SHAPES[shape][0])


def _given(outputs: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    return outputs.get("Then") or [], outputs.get("Else") or []


@pytest.mark.parametrize("workers", [1, None], ids=["one-worker", "workers"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_construct_runs_its_own_branch_or_body_alone(
    tmp_path: Path, shape: str, workers: int | None
) -> None:
    more = {"max_workers": workers} if workers else {}
    outputs = run(_flow(shape), out_dir=str(tmp_path), **more)
    assert _given(outputs) == SHAPES[shape][1:]
    fired = Counter(said.split(":")[0] for said in FIRED)
    assert (fired["then"], fired["else"]) == tuple(len(given) for given in SHAPES[shape][1:])
    assert not fired["never"]


@pytest.mark.parametrize("how", ["checkpoint", "journal", "at-a-step"])
@pytest.mark.parametrize("shape", SHAPES)
def test_a_run_stopped_inside_goes_on_where_it_stopped(
    tmp_path: Path, shape: str, how: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    flow = _flow(shape)
    run(flow, out_dir=str(tmp_path / "whole"), max_workers=1)
    whole = list(FIRED)
    for number, said in enumerate(dict.fromkeys(whole)):
        FIRED.clear()
        FAILS[:] = [said]
        out = tmp_path / f"out{number}"
        with pytest.raises(RuntimeError, match="is not ready"):
            run(flow, out_dir=str(out), run_id="stopped", max_workers=1)
        FAILS.clear()
        before, folder = list(FIRED), out / "stopped"
        FIRED.clear()
        steps: list[int | None] = [None]
        if how == "journal":
            (folder / "run.wf-checkpoint.json").unlink()
        elif how == "at-a-step":
            trace = folder / "run.wf-queues.json"
            taken = len(json.loads(trace.read_text())["steps"]) if trace.exists() else 0
            steps = list(range(taken + 1))
        for step in steps:
            FIRED.clear()
            outputs = run(
                flow,
                out_dir=str(out),
                run_id=f"again{step}",
                resume_from=str(folder),
                at_step=step,
                max_workers=1,
            )
            assert _given(outputs) == SHAPES[shape][1:], (said, step)
            if step is None:
                # Every firing once, across the stop and the continuation.
                assert Counter(before) + Counter(FIRED) == Counter(whole), said
            else:
                assert not Counter(FIRED) - Counter(whole), said


# ── A checkpoint of an earlier wfpy ──────────────────────────────────────


def _opened_from_above(plan: Any, scope_id: str) -> list[str]:
    """What an earlier wfpy ran for a body or a branch: every scope below it
    too, a value written in a construct there read once in the run."""
    scopes = [scope_id]
    for scope in plan.scopes.values():
        if scope.parent_id in scopes:
            scopes.append(scope.id)
    return scopes


def written_if() -> None:
    items = loop([1, 2, 3])
    with items:
        a, c, z = Say(name="a"), if_(True), Say(name="z")
        connect(items.item, a.In)
        with c.then:
            t = Say(name="then")
            connect(a.Out, t.In)
            connect(t.Out, "Then")
        connect(items.item, z.In)
        connect(z.Out, "Else")


def written_loop() -> Any:
    items = loop([1, 2, 3])
    with items:
        a, m = Say(name="a"), loop(["x", "y"])
        connect(items.item, a.In)
        connect(a.Out, "Else")
        with m:
            t = Say(name="then")
            connect(m.item, t.In)
            connect(t.Out, "Then")
    return items


def in_a_child() -> None:
    c = workflow(outputs={"Then": object, "Else": object})(written_if)()
    connect(c.Then, "Then")
    connect(c.Else, "Else")


#: Each shape, and its two outputs.
EARLIER = {
    "if": (written_if, [1, 2, 3], [1, 2, 3]),
    "loop": (written_loop, ["x", "y"] * 3, [1, 2, 3]),
    "if-in-a-child": (in_a_child, [1, 2, 3], [1, 2, 3]),
}


def _stopped_by_an_earlier_wfpy(flow: Any, out: Path, at: str, **options: Any) -> Path:
    """The folder of a run an earlier wfpy made, *at* the firing that failed."""
    FAILS[:] = [at]
    with pytest.MonkeyPatch.context() as earlier:
        earlier.setattr(runner, "_start_scope", _opened_from_above)
        earlier.setattr(checkpoints, "CONTROL_SCHEME", None)
        with pytest.raises(RuntimeError, match="is not ready"):
            run(flow, out_dir=str(out), run_id="stopped", max_workers=1, **options)
    FAILS.clear()
    return out / "stopped"


@pytest.mark.parametrize("item", [1, 2, 3])
@pytest.mark.parametrize("given", ["folder", "file"])
@pytest.mark.parametrize("shape", EARLIER)
def test_a_run_an_earlier_wfpy_stopped_inside_goes_on_from_its_journal(
    tmp_path: Path, shape: str, given: str, item: int
) -> None:
    """Its checkpoint holds the scopes below the loop's body as running, and a
    value written in an inner construct as used. Taken as it stands, nothing
    ran the inner construct for the item the run stopped at, and the run ended
    as if it had."""
    body, then, else_ = EARLIER[shape]
    flow = workflow(outputs={"Then": object, "Else": object})(body)
    folder = _stopped_by_an_earlier_wfpy(flow, tmp_path, f"a:{item}")
    held = (folder / "run.wf-checkpoint.json").read_text()
    before = list(FIRED)
    FIRED.clear()
    source = folder if given == "folder" else folder / "run.wf-checkpoint.json"
    outputs = run(
        flow, out_dir=str(tmp_path), run_id="again", resume_from=str(source), max_workers=1
    )
    record = json.loads((tmp_path / "again" / "run.wf-run.json").read_text())
    assert "resumedFromJournal" in record and "resumedFromCheckpoint" not in record
    assert (folder / "run.wf-checkpoint.json").read_text() == held
    trace = json.loads((tmp_path / "again" / "run.wf-queues.json").read_text())
    assert trace["leftovers"] == []
    # Every firing once, across the stop and the continuation; and the inner
    # list for each item, which the earlier wfpy read for the first alone.
    assert _given(outputs) == (then, else_)
    fired = Counter(said.split(":")[0] for said in before + FIRED)
    assert (fired["a"], fired["then"]) == (3, len(then))


def test_what_an_earlier_wfpy_left_out_of_an_ended_loop_is_done(tmp_path: Path) -> None:
    """The failure comes after the loop ended, so nothing is running: its
    checkpoint looks as this wfpy's would."""

    @task
    class Last:
        class Ports:
            In = Port[object](direction="in")

        @action(consumes={"In": 1})
        def end(self, value: object) -> None:
            _fire(f"last:{value}")

    def flow() -> None:
        n = Last()
        connect(written_loop().out, n.In)

    made = workflow(outputs={"Then": object, "Else": object})(flow)
    folder = _stopped_by_an_earlier_wfpy(made, tmp_path, "last:None")
    assert FIRED == ["a:1", "then:x", "then:y", "a:2", "a:3"]
    outputs = run(made, out_dir=str(tmp_path), resume_from=str(folder), max_workers=1)
    assert _given(outputs) == (["x", "y"] * 3, [1, 2, 3])


def test_with_no_journal_such_a_run_is_refused(tmp_path: Path) -> None:
    flow = workflow(outputs={"Then": object, "Else": object})(written_if)
    folder = _stopped_by_an_earlier_wfpy(flow, tmp_path, "a:3", queue_trace=False)
    FIRED.clear()
    with pytest.raises(ValueError, match="this wfpy cannot go on from this checkpoint") as refused:
        run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(folder))
    assert "The run has no journal beside it to go on from." in str(refused.value)
    assert "or run the workflow again from its start" in str(refused.value)
    assert not FIRED and not (tmp_path / "again").exists()


def test_a_run_that_went_on_from_such_a_checkpoint_names_the_first(tmp_path: Path) -> None:
    """The earlier wfpy continued it itself, and stopped again: its second
    journal starts at the first checkpoint, which this wfpy cannot take."""
    flow = workflow(outputs={"Then": object, "Else": object})(written_if)
    first = _stopped_by_an_earlier_wfpy(flow, tmp_path, "a:2")
    FAILS[:] = ["a:3"]
    with pytest.MonkeyPatch.context() as earlier:
        earlier.setattr(runner, "_start_scope", _opened_from_above)
        earlier.setattr(checkpoints, "CONTROL_SCHEME", None)
        earlier.setattr(checkpoints, "_stopped_in_scopes_below", lambda *_: False)
        with pytest.raises(RuntimeError, match="is not ready"):
            run(flow, out_dir=str(tmp_path), run_id="second", resume_from=str(first))
    FAILS.clear()
    FIRED.clear()
    with pytest.raises(ValueError, match="this wfpy cannot go on from this checkpoint") as refused:
        run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(tmp_path / "second"))
    assert f"Continue the run that made it, {first}, whose journal" in str(refused.value)
    assert not FIRED and not (tmp_path / "again").exists()
    outputs = run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(first))
    assert _given(outputs) == ([1, 2, 3], [1, 2, 3])


def test_this_wfpys_own_checkpoint_is_taken(tmp_path: Path) -> None:
    flow = workflow(outputs={"Then": object, "Else": object})(written_if)
    FAILS[:] = ["a:3"]
    with pytest.raises(RuntimeError, match="is not ready"):
        run(flow, out_dir=str(tmp_path), run_id="stopped", max_workers=1)
    FAILS.clear()
    outputs = run(
        flow, out_dir=str(tmp_path), run_id="again", resume_from=str(tmp_path / "stopped")
    )
    assert _given(outputs) == ([1, 2, 3], [1, 2, 3])
    record = json.loads((tmp_path / "again" / "run.wf-run.json").read_text())
    assert "resumedFromCheckpoint" in record and "resumedFromJournal" not in record
