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

from wfpy import Port, action, connect, if_, loop, run, task, workflow
from wfpy.runner import _build_workflow_graph, build_plan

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

    @action(consumes={"In": 1}, produces={"IsOdd": 1, "Odd": 1, "Even": 1})
    def sort(self, value: int) -> dict[str, object]:
        _fire(f"sort:{value}")
        return {"IsOdd": value % 2 == 1, "Odd" if value % 2 else "Even": value}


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


def test_a_checkpoint_of_an_earlier_reading_opens_no_scope_below(tmp_path: Path) -> None:
    """It holds the scopes below the loop's body as well."""
    flow = _flow("if-in-a-loop")
    FAILS[:] = ["over0:2"]
    with pytest.raises(RuntimeError, match="is not ready"):
        run(flow, out_dir=str(tmp_path), run_id="stopped", max_workers=1)
    FAILS.clear()
    definition = flow._wfpy_workflow
    scopes = build_plan(_build_workflow_graph(definition), definition).scopes
    path = tmp_path / "stopped" / "run.wf-checkpoint.json"
    held = json.loads(path.read_text())
    waits = held["plan"]["actors"]["items"]
    assert waits["pending"]["scopes"] == [i for i, s in scopes.items() if s.kind == "loop-body"]
    waits["pending"]["scopes"] = sorted(i for i in scopes if i != "scope:root")
    path.write_text(json.dumps(held))
    outputs = run(flow, out_dir=str(tmp_path), resume_from=str(tmp_path / "stopped"), max_workers=1)
    assert _given(outputs) == ([1, 2, 3], [])
