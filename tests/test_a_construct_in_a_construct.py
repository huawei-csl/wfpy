"""An `if_` or a `loop` in the branch or the body of another.

A construct is one node of the branch or the body it is in, and nothing is ever
"open": an `if_` in a loop's body takes one condition at a time, and lets one
token of each connection into the branch it chooses.

Each shape runs whole, and then stopped by a failure at each of its firings in
turn: what had ended, a construct's own firings among it, is kept by a
continuation, from the checkpoint and from the journal.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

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


@task
class Back:
    """A new value, or one more than a value that comes back."""

    class Ports:
        New = Port[int](direction="in")
        Again = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"New": 1}, produces={"Out": 1})
    def new(self, value: int) -> int:
        _fire(f"new:{value}")
        return value

    @action(consumes={"Again": 1}, produces={"Out": 1})
    def again(self, value: int) -> int:
        _fire(f"again:{value}")
        return value + 1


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
    """A node that sends each value to one side only, into both branches of an
    `if_`, which takes one token of each connection for a condition: the third
    value waits for one on the other side. Such a node has chosen already, and
    needs no `if_`."""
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
            _branches(if_(s.IsOdd), m.item, m.item)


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


def rejoined() -> None:
    """The branches come back through the `if_`, in the order of the conditions."""
    items = loop([1, 2, 3, 4])
    c = _over(2, items.item)
    with c.then:
        t = Say(name="then")
        connect(items.item, t.In)
        connect(t.Out, c.from_then)
    connect(items.item, c.from_else)
    last = Say(name="else")
    connect(c.result, last.In)
    connect(last.Out, "Else")
    connect(t.Out, "Then")


def rejoined_in_a_loop() -> None:
    """An `if_` in the body, with a node before its branches and one after."""
    items = loop([3, 1, 2])
    with items:
        n, c = Say(name="n"), _over(1, items.item)
        connect(items.item, n.In)
        with c.then:
            m = loop(["x"])
            with m:
                t = Say(name="then")
                connect(m.item, t.In)
                connect(t.Out, c.from_then)
            connect(t.Out, "Then")
        with c.else_:
            e = Say(name="e")
            connect(n.Out, e.In)
            connect(e.Out, c.from_else)
        last = Say(name="else")
        connect(c.result, last.In)
    connect(last.Out, "Else")


def back_until_over() -> None:
    """A branch whose result goes back to the node before the `if_`, until the
    other is chosen."""
    items, b = loop([1]), Back()
    connect(items.item, b.New)
    c = _over(3, b.Out)
    _branches(c, b.Out, b.Out)
    with c.else_:
        k = Say(name="k")
        connect(b.Out, k.In)
    connect(k.Out, b.Again)


#: Each shape, and what its two outputs give.
SHAPES: dict[str, tuple[Callable[[], None], list[Any], list[Any]]] = {
    "if-in-a-loop": (if_in_a_loop, [1, 2, 3], []),
    "if-in-a-loop-never-true": (if_in_a_loop_never_true, [], [1, 2, 3]),
    "if-in-a-loop-by-item": (if_in_a_loop_by_item, [1], []),
    "if-of-a-value-in-a-loop": (if_of_a_value_in_a_loop, [1, 2, 3], []),
    "loop-in-an-if": (loop_in_an_if, [1, 2], []),
    "if-in-an-if": (if_in_an_if, [], [5]),
    "loop-in-a-loop": (loop_in_a_loop, [1, 2, 3], []),
    "loop-of-a-value-in-a-loop": (loop_of_a_value_in_a_loop, [1, 2, 1, 2], ["a", "b"]),
    "loop-if-loop": (loop_if_loop, [7, 8, 7, 8], [9]),
    "if-loop-if": (if_loop_if, [1, 2], []),
    "rejoined": (rejoined, [3, 4], [1, 2, 3, 4]),
    "rejoined-in-a-loop": (rejoined_in_a_loop, ["x", "x"], ["x", 1, "x"]),
    "loop-loop-if-given-ports": (loop_loop_if_given_ports, [1, 3], [2]),
    "back-until-over": (back_until_over, [4], [1, 2, 3]),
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


# ── A run of an earlier wfpy ─────────────────────────────────────────────


def one_if() -> None:
    n = Say(name="n")
    connect("In", n.In)
    _branches(if_(True), n.Out, n.Out)


def one_loop() -> None:
    n, items = Say(name="n"), loop(None)
    connect("In", n.In)
    connect(n.Out, items.iter)
    with items:
        k = Say(name="then")
        connect(items.item, k.In)
        connect(k.Out, "Then")


def in_a_child() -> None:
    c = workflow(outputs={"Then": object, "Else": object})(if_in_a_loop)()
    n = Say(name="n")
    connect("In", n.In)
    connect(n.Out, "Then")
    connect(c.Else, "Else")


def no_construct() -> None:
    n, t = Say(name="n"), Say(name="then")
    connect("In", n.In)
    connect(n.Out, t.In)
    connect(t.Out, "Then")


def _stopped(body: Callable[[], None], out: Path, at: str, **options: Any) -> tuple[Any, Path]:
    flow = workflow(inputs={"In": object}, outputs={"Then": object, "Else": object})(body)
    FAILS[:] = [at]
    with pytest.raises(RuntimeError, match="is not ready"):
        run(flow, {"In": [1, 2]}, out_dir=str(out), run_id="stopped", max_workers=1, **options)
    FAILS.clear()
    FIRED.clear()
    return flow, out / "stopped"


def _made_by_another_wfpy(folder: Path, scheme: int | None, **changed: Any) -> None:
    """Its checkpoint and its journal record how its wfpy ran a construct: by a
    number that is not this one's, or, before there was one, by none."""
    checkpoint = folder / "run.wf-checkpoint.json"
    journal = folder / "run.wf-journal.jsonl"
    saved = json.loads(checkpoint.read_text())
    head, *lines = journal.read_text().splitlines()
    first = json.loads(head)
    for said in (saved, first["header"]):
        assert said.pop("controlScheme") == 3
        said.update({"controlScheme": scheme} if scheme is not None else {}, **changed)
    checkpoint.write_text(json.dumps(saved))
    journal.write_text("\n".join([json.dumps(first), *lines]) + "\n")


@pytest.mark.parametrize("scheme, when", [(None, "an earlier"), (2, "an earlier"), (99, "a later")])
@pytest.mark.parametrize("how", ["checkpoint", "journal", "at-a-step"])
@pytest.mark.parametrize("body", [one_if, one_loop, in_a_child])
def test_a_run_of_another_wfpy_with_a_construct_is_refused(
    tmp_path: Path, body: Callable[[], None], how: str, scheme: int | None, when: str
) -> None:
    """What it had left to do its files say in another way."""
    flow, folder = _stopped(body, tmp_path, "n:[1, 2]")
    _made_by_another_wfpy(folder, scheme, graph="another")
    if how == "journal":
        (folder / "run.wf-checkpoint.json").unlink()
    step = 1 if how == "at-a-step" else None
    with pytest.raises(ValueError) as refused:
        run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(folder), at_step=step)
    said = str(refused.value)
    assert said.startswith("This run cannot go on: it has an if_ or a loop, and ")
    assert f"and {when} wfpy made it" in said
    assert "Run the workflow again from its start." in said and str(folder) in said
    assert not FIRED and not (tmp_path / "again").exists()


def test_a_run_of_another_wfpy_with_a_construct_runs_again_from_its_start(tmp_path: Path) -> None:
    """Nothing of it is replayed: its inputs alone are taken."""
    flow, folder = _stopped(one_if, tmp_path, "n:[1, 2]")
    _made_by_another_wfpy(folder, None, graph="another")
    outputs = run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(folder), at_step=0)
    assert outputs["Then"] == [[1, 2]] and FIRED == ["n:[1, 2]", "then:[1, 2]"]


@pytest.mark.parametrize("how", ["checkpoint", "journal"])
def test_a_run_of_another_wfpy_with_no_construct_goes_on(tmp_path: Path, how: str) -> None:
    flow, folder = _stopped(no_construct, tmp_path, "then:[1, 2]")
    _made_by_another_wfpy(folder, None)
    if how == "journal":
        (folder / "run.wf-checkpoint.json").unlink()
    outputs = run(flow, out_dir=str(tmp_path), run_id="again", resume_from=str(folder))
    assert outputs["Then"] == [[1, 2]] and FIRED == ["then:[1, 2]"]
