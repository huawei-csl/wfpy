"""Nodes share nothing but queues: once a firing has sent a value, nothing its
node does later and nothing another consumer does changes what a consumer
reads. The value is copied as it is sent, and again for each task's code that
reads it (`wfpy._tokens`), so the token a failed firing gives back, a checkpoint
saves and the journal records is the one that was sent."""

from __future__ import annotations

import ast
import asyncio
import builtins
import collections
import collections.abc
import copy
import dataclasses
import datetime
import decimal
import enum
import fractions
import functools
import inspect
import io
import ipaddress
import json
import operator
import os
import pathlib
import re
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import types
import uuid
import weakref
import zoneinfo
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import wfpy
import wfpy._tokens as tokens
from wfpy import (
    File,
    Port,
    _action_runtime,
    action,
    connect,
    guard,
    if_,
    loop,
    run,
    streamblocks,
    task,
    workflow,
)
from wfpy._checkpoint_runtime import decode
from wfpy._step_streamblocks_runtime import CALPY_COMMAND_ENV

# ── The nodes ────────────────────────────────────────────────────────────


@task
class Source:
    """Sends its value once."""

    value: object

    class Ports:
        Out = Port[object](direction="out")

    class Schedule:
        initial = "first"
        transitions = [("first", "go", "done")]

    @action(consumes={}, produces={"Out": 1})
    def go(self) -> object:
        return self.value


@task
class Adds:
    """Changes the value it is given, and sends it on."""

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: Any) -> object:
        value.append("added")
        return value


@task
class Reads:
    """Says the value it is given."""

    class Ports:
        In = Port[object](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: Any) -> str:
        return repr(value)


def _both(source: Any) -> None:
    """*source* read by a node that changes what it is given, and by one that
    fires after it."""
    adds, reads = Adds(), Reads()
    connect(source, adds.In)
    connect(source, reads.In)
    connect(adds.Out, "Added")
    connect(reads.Out, "Read")


BOTH: dict[str, Any] = {"Added": object, "Read": str}
AS_SENT = {"Added": [[1, "added"]], "Read": ["[1]"]}


def _run(flow: Any, tmp_path: Path, run_id: str = "one", **options: Any) -> dict[str, Any]:
    """The run's outputs, one firing at a time: `Adds` before `Reads`."""
    options = {"max_workers": 1, **options}
    return run(flow, out_dir=str(tmp_path / "out"), run_id=run_id, **options)


def _checkpoint(tmp_path: Path, run_id: str) -> dict[str, Any]:
    path = tmp_path / "out" / run_id / "run.wf-checkpoint.json"
    said: dict[str, Any] = json.loads(path.read_text())
    return said


def _queues(checkpoint: dict[str, Any]) -> dict[str, list[Any]]:
    queues = checkpoint["plan"]["queues"]
    return {entry["id"]: [decode(token) for token in entry["tokens"]] for entry in queues}


# ── Each crossing ────────────────────────────────────────────────────────


@workflow(outputs=BOTH)
def fan_out() -> None:
    source = Source(value=[1])
    _both(source.Out)


@workflow(inputs={"In": object}, outputs=BOTH)
def an_input() -> None:
    _both("In")


@workflow(inputs={"In": object}, outputs=BOTH)
def reads_twice() -> None:
    _both("In")


@workflow(outputs=BOTH)
def fed_child() -> None:
    source, child = Source(value=[1]), reads_twice()
    connect(source.Out, child.In)
    connect(child.Added, "Added")
    connect(child.Read, "Read")


@workflow(outputs={"Out": object})
def gives() -> None:
    source = Source(value=[1])
    connect(source.Out, "Out")


@workflow(outputs={"Out": object})
def gives_a_childs() -> None:
    child = gives()
    connect(child.Out, "Out")


@workflow(outputs=BOTH)
def childs_output() -> None:
    child = gives()
    _both(child.Out)


@workflow(outputs=BOTH)
def childs_childs_output() -> None:
    child = gives_a_childs()
    _both(child.Out)


@workflow(outputs=BOTH)
def loop_item() -> None:
    items = loop([[1]])
    _both(items.item)


@workflow(inputs={"In": object}, outputs=BOTH)
def loop_of_a_token() -> None:
    items = loop(None)
    connect("In", items.iter)
    _both(items.item)


@workflow(outputs=BOTH)
def ifs_condition() -> None:
    condition = if_([1])
    _both(condition.out)


@workflow(inputs={"In": object}, outputs=BOTH)
def ifs_token() -> None:
    condition = if_(None)
    connect("In", condition.cond)
    _both(condition.out)


@pytest.mark.parametrize(
    "flow, inputs",
    [
        (fan_out, None),
        (an_input, {"In": [1]}),
        (fed_child, None),
        (childs_output, None),
        (childs_childs_output, None),
        (loop_item, None),
        (loop_of_a_token, {"In": [[1]]}),
        (ifs_condition, None),
        (ifs_token, {"In": [1]}),
    ],
    ids=lambda given: getattr(given, "__name__", ""),
)
def test_a_consumer_reads_what_was_sent(flow: Any, inputs: Any, tmp_path: Path) -> None:
    assert _run(flow, tmp_path, inputs=inputs) == AS_SENT


def test_a_workflow_instances_output_is_each_consumers_own(tmp_path: Path) -> None:
    _run(gives, tmp_path, "recorded")
    recorded = str(tmp_path / "out" / "recorded")

    @workflow(outputs=BOTH)
    def from_an_instance() -> None:
        child = gives(instance=recorded)
        _both(child.Out)

    assert _run(from_an_instance, tmp_path) == AS_SENT


def test_a_streamblocks_design_reads_a_value_of_its_own(tmp_path: Path) -> None:
    """It fires as a task does."""

    @streamblocks(facade="design")
    class Design:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: Any) -> object:
            value.append("added")
            return value

    @workflow(outputs=BOTH)
    def flow() -> None:
        source, design, reads = Source(value=[1]), Design(), Reads()
        connect(source.Out, design.In)
        connect(source.Out, reads.In)
        connect(design.Out, "Added")
        connect(reads.Out, "Read")

    assert _run(flow, tmp_path) == AS_SENT


def test_a_streamblocks_instance_is_given_what_was_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As a word of the command it runs: the text of the token, after another
    consumer has changed its own."""
    said = tmp_path / "argv.txt"
    calpy = tmp_path / "calpy"
    calpy.write_text(
        f"#!{sys.executable}\nimport sys\nopen({str(said)!r}, 'a').write(sys.argv[-1])\n"
    )
    calpy.chmod(0o755)
    monkeypatch.setenv(CALPY_COMMAND_ENV, str(calpy))

    @streamblocks(facade="instance", network="adder.py")
    class Adder:
        class Ports:
            In = Port[object](direction="in")

    @workflow(outputs={"Added": object})
    def flow() -> None:
        source, adds, adder = Source(value=[1]), Adds(), Adder()
        connect(source.Out, adds.In)
        connect(source.Out, adder.In)
        connect(adds.Out, "Added")

    assert _run(flow, tmp_path) == {"Added": [[1, "added"]]}
    assert said.read_text() == "[1]"


def test_what_a_producer_does_after_it_sent_a_value_changes_no_token(tmp_path: Path) -> None:
    @task
    class Grows:
        seen: list[int]

        class Ports:
            Out = Port[list](direction="out")

        @action(consumes={}, produces={"Out": 1})
        @guard(lambda self: len(self.seen) < 3)
        def go(self) -> list[int]:
            self.seen.append(len(self.seen) + 1)
            return self.seen

    @workflow(outputs={"Read": str, "Out": list})
    def flow() -> None:
        grows, reads = Grows(seen=[]), Reads()
        connect(grows.Out, reads.In)
        connect(grows.Out, "Out")
        connect(reads.Out, "Read")

    each = [[1], [1, 2], [1, 2, 3]]
    assert _run(flow, tmp_path) == {"Read": [repr(value) for value in each], "Out": each}


def test_the_callers_own_values_are_neither_changed_nor_read_again(tmp_path: Path) -> None:
    """`run(inputs=...)` copies what it is given, and gives its outputs as
    copies: two outputs of one value are two values."""
    mine = [1]
    assert _run(an_input, tmp_path, inputs={"In": mine}) == AS_SENT
    assert mine == [1]
    record = json.loads((tmp_path / "out" / "one" / "run.wf-run.json").read_text())
    assert record["inputs"] == {"In": [1]}

    @workflow(outputs={"A": object, "B": object})
    def two() -> None:
        source = Source(value=[1])
        connect(source.Out, "A")
        connect(source.Out, "B")

    given = _run(two, tmp_path, "two")
    given["A"][0].append("mine")
    assert given["B"] == [[1]]


def test_a_loop_over_an_iterator_leaves_it_whole_for_the_others(tmp_path: Path) -> None:
    """Going through an iterator uses it up: the loop goes through its own."""

    @task
    class Lists:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[list](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: Any) -> list[int]:
            return list(value)

    @workflow(inputs={"In": object}, outputs={"Each": int, "All": list})
    def flow() -> None:
        items, lists, ticks = loop(None), Lists(), Ticks()
        connect("In", items.iter)
        connect("In", lists.In)
        connect(items.item, ticks.In)
        connect(ticks.Out, "Each")
        connect(lists.Out, "All")

    assert _run(flow, tmp_path, inputs={"In": iter([1, 2])}) == {"Each": [1, 2], "All": [[1, 2]]}


def test_a_loop_sends_each_item_as_it_was_given(tmp_path: Path) -> None:
    """A generator that yields one list, longer each time."""

    def grows() -> Any:
        items: list[int] = []
        for number in range(3):
            items.append(number)
            yield items

    @workflow(outputs={"Out": list})
    def flow() -> None:
        items = loop(grows())
        connect(items.item, "Out")

    assert _run(flow, tmp_path) == {"Out": [[0], [0, 1], [0, 1, 2]]}


def test_an_if_hands_on_the_condition_it_read(tmp_path: Path) -> None:
    """Its branch runs before the condition is handed on, and may change what
    the workflow's file wrote as the condition."""
    written = [1]

    @task
    class Appends:
        class Ports:
            Out = Port[int](direction="out")

        class Schedule:
            initial = "first"
            transitions = [("first", "go", "done")]

        @action(consumes={}, produces={"Out": 1})
        def go(self) -> int:
            written.append(2)
            return len(written)

    @workflow(outputs={"Out": list, "Length": int})
    def flow() -> None:
        condition = if_(written)
        with condition.then:
            appends = Appends()
            connect(appends.Out, "Length")
        connect(condition.out, "Out")

    assert _run(flow, tmp_path) == {"Out": [[1]], "Length": [2]}


def test_two_values_of_one_firing_are_two(tmp_path: Path) -> None:
    """The same list sent on two ports, and taken by one node: what the node
    does to one leaves the other."""

    @task
    class Twice:
        class Ports:
            A = Port[list](direction="out")
            B = Port[list](direction="out")

        class Schedule:
            initial = "first"
            transitions = [("first", "go", "done")]

        @action(consumes={}, produces={"A": 1, "B": 1})
        def go(self) -> dict[str, list[int]]:
            one = [1]
            return {"A": one, "B": one}

    @task
    class Takes:
        class Ports:
            A = Port[list](direction="in")
            B = Port[list](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        def go(self, a: list[Any], b: list[Any]) -> str:
            a.append("a")
            return repr((a, b))

    @workflow(outputs={"Out": str})
    def flow() -> None:
        twice, takes = Twice(), Takes()
        connect(twice.A, takes.A)
        connect(twice.B, takes.B)
        connect(takes.Out, "Out")

    assert _run(flow, tmp_path) == {"Out": ["([1, 'a'], [1])"]}


# ── A firing that fails, and a run again ─────────────────────────────────

BROKEN = {"on": False}


@task
class AddsThenFails:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: Any) -> object:
        value.append("added")
        if BROKEN["on"]:
            raise RuntimeError("broken")
        return value


@workflow(inputs={"In": object}, outputs={"Out": object})
def fails() -> None:
    adds = AddsThenFails()
    connect("In", adds.In)
    connect(adds.Out, "Out")


def test_a_firing_that_changed_its_token_and_failed_gives_back_what_was_sent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(BROKEN, "on", True)
    with pytest.raises(RuntimeError, match="broken"):
        _run(fails, tmp_path, "failed", inputs={"In": [1]})
    assert _queues(_checkpoint(tmp_path, "failed"))["WF.In-->adds.In"] == [[1]]

    monkeypatch.setitem(BROKEN, "on", False)
    resumed = _run(fails, tmp_path, "resumed", resume_from=str(tmp_path / "out" / "failed"))
    assert resumed == {"Out": [[1, "added"]]}


def test_a_run_again_at_a_step_replays_a_firing_that_changed_its_input(tmp_path: Path) -> None:
    """The journal's digest of an input is of the token, not of what the
    action made of it, so the replay finds the same one."""
    _run(an_input, tmp_path, "first", inputs={"In": [1]})
    again = _run(
        an_input, tmp_path, "again", resume_from=str(tmp_path / "out" / "first"), at_step=2
    )
    assert again == AS_SENT
    record = json.loads((tmp_path / "out" / "again" / "run.wf-run.json").read_text())
    assert "replayStopped" not in record


@workflow(outputs={"Out": object, "Read": str})
def fails_beside() -> None:
    source, adds, reads = Source(value=[1]), AddsThenFails(), Reads()
    connect(source.Out, adds.In)
    connect(source.Out, reads.In)
    connect(adds.Out, "Out")
    connect(reads.Out, "Read")


def test_a_restored_token_is_each_consumers_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(BROKEN, "on", True)
    with pytest.raises(RuntimeError, match="broken"):
        _run(fails_beside, tmp_path, "failed")
    queues = _queues(_checkpoint(tmp_path, "failed"))
    assert queues["source.Out-->adds.In"] == queues["source.Out-->reads.In"] == [[1]]

    monkeypatch.setitem(BROKEN, "on", False)
    resumed = _run(fails_beside, tmp_path, "resumed", resume_from=str(tmp_path / "out" / "failed"))
    assert resumed == {"Out": [[1, "added"]], "Read": ["[1]"]}


def test_a_replayed_token_is_each_consumers_own(tmp_path: Path) -> None:
    """At step 1 the source alone is replayed: its tokens are read from the
    journal, by a node that changes its own."""
    _run(fan_out, tmp_path, "first")
    again = _run(fan_out, tmp_path, "again", resume_from=str(tmp_path / "out" / "first"), at_step=1)
    assert again == AS_SENT


# ── A guard ──────────────────────────────────────────────────────────────


@task
class Guarded:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, value: value.append(9) or len(value) > 2)
    def long(self, value: Any) -> object:
        return ["long", *value]

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, value: value.append(9) or len(value) == 2)
    def short(self, value: Any) -> object:
        return ["short", *value]


def test_a_guard_that_changes_its_value_changes_nobody_elses(tmp_path: Path) -> None:
    """Not the action's, not the other guard's, not the other consumer's."""

    @workflow(inputs={"In": object}, outputs={"Out": object, "Read": str})
    def flow() -> None:
        guarded, reads = Guarded(), Reads()
        connect("In", guarded.In)
        connect("In", reads.In)
        connect(guarded.Out, "Out")
        connect(reads.Out, "Read")

    assert _run(flow, tmp_path, inputs={"In": [1]}) == {"Out": [["short", 1]], "Read": ["[1]"]}


@task
class Ticks:
    """A node that fires beside the one that waits."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: int) -> int:
        if value == STATE.get("fails"):
            del STATE["fails"]
            raise RuntimeError("on purpose")
        if value % 3 == 2:
            STATE["permits"] = STATE.get("permits", 0) + 1
        return value


#: What a guard sees that is no token: how often it was asked, the permits.
STATE: dict[str, int] = {}
#: Each question to a guard, with what it was given and what it answered.
ASKED: list[tuple[str, str, Any]] = []


@pytest.fixture(autouse=True)
def _nothing_asked_yet() -> None:
    STATE.clear()
    ASKED.clear()


def _noted(ask: Callable[..., Any]) -> Callable[..., Any]:
    """*ask* as a guard, each question to it noted in `ASKED`."""

    def noted(self: Any, *values: Any) -> Any:
        given = json.dumps(values, default=repr)
        ASKED.append((ask.__name__, given, "raised"))
        said = ask(self, *values)
        ASKED[-1] = (ask.__name__, given, said)
        return said

    return noted


def _waits_beside(ask: Callable[..., Any], steps: int, noted: bool = True) -> Any:
    """A value that waits on a guard while another node fires *steps* times.
    The guard is *ask* itself where it is not *noted*."""

    @task
    class Waits:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[object](direction="out")

        value: int = 0

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(_noted(ask) if noted else ask)
        def go(self, value: Any) -> object:
            return value

    @workflow(inputs={"In": object}, outputs={"Out": object, "Ticks": int})
    def flow() -> None:
        items, ticks, waits = loop(list(range(steps))), Ticks(), Waits()
        connect(items.item, ticks.In)
        connect("In", waits.In)
        connect(ticks.Out, "Ticks")
        connect(waits.Out, "Out")

    return flow


def refuses(self: Any, value: Any) -> bool:
    return False


def at_every_other_time(self: Any, value: Any) -> bool:
    STATE["asked"] = STATE.get("asked", 0) + 1
    return STATE["asked"] % 2 == 0


def takes_a_permit(self: Any, value: Any) -> bool:
    """A yes spends what let it say so, as a rate limit does."""
    if not STATE.get("permits"):
        return False
    STATE["permits"] -= 1
    return True


def raises_twice(self: Any, value: Any) -> bool:
    STATE["asked"] = STATE.get("asked", 0) + 1
    if STATE["asked"] < 3:
        raise ValueError("not yet")
    return True


def looks_elsewhere(self: Any, value: Any) -> bool:
    """It never reads the value, so it is given the token as it is."""
    STATE["asked"] = STATE.get("asked", 0) + 1
    ASKED.append(("looks_elsewhere", "", STATE["asked"]))
    return STATE["asked"] % 4 == 0


def _several() -> Any:
    """Several actions by priority: on one port, on two, and on the node's own
    state, which the last changes."""

    @task
    class Several:
        turn: int = 0

        class Ports:
            In = Port[object](direction="in")
            Tick = Port[int](direction="in")
            Out = Port[object](direction="out")

        class Priority:
            rules = [["both", "at_the_third"], ["counts"]]

        @action(consumes={"Tick": 1})
        @guard(_noted(lambda self, tick: tick != 4))
        def counts(self, tick: int) -> None:
            self.turn += 1

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(_noted(lambda self, value: self.turn % 4 == 3))
        def at_the_third(self, value: Any) -> object:
            self.turn += 1
            return {"Out": ["alone", value]}

        @action(consumes={"In": 1, "Tick": 1}, produces={"Out": 1})
        @guard(_noted(lambda self, value, tick: tick == 4 and len(value) == 2))
        def both(self, value: Any, tick: int) -> object:
            return {"Out": ["both", value, tick]}

    @workflow(inputs={"In": object}, outputs={"Out": object, "Ticks": int})
    def flow() -> None:
        ticks, several, again = loop(list(range(12))), Several(), Ticks()
        values = loop([STATE_VALUE[0]] * 3)
        connect(ticks.item, several.Tick)
        connect(ticks.item, again.In)
        connect(values.item, several.In)
        connect(several.Out, "Out")
        connect(again.Out, "Ticks")

    return flow


#: The value `_several` sends three times.
STATE_VALUE: list[Any] = [None]

SHAPES: dict[str, Callable[[], Any]] = {
    "refuses": lambda: _waits_beside(refuses, 10),
    "at every other time": lambda: _waits_beside(at_every_other_time, 10),
    "takes a permit": lambda: _waits_beside(takes_a_permit, 10),
    "raises twice": lambda: _waits_beside(raises_twice, 10),
    "looks elsewhere": lambda: _waits_beside(looks_elsewhere, 10, noted=False),
    "several actions": _several,
}


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("how", ["run", "run again at a step", "continued"])
def test_a_guard_is_asked_as_often_as_if_nothing_were_copied(
    shape: str, how: str, tmp_path: Path
) -> None:
    """Once each time. The same questions, answers and outputs for a list,
    which it is given a copy of, as for the tuple of the same items, which goes
    as it is: a guard that spends something as it says yes says it once."""
    seen: list[Any] = []
    for name, value in (("list", [1, [2]]), ("tuple", (1, (2,)))):
        STATE.clear()
        ASKED.clear()
        STATE_VALUE[0] = value
        flow, options = SHAPES[shape](), {} if shape == "several actions" else {"In": value}
        if how == "continued":
            STATE["fails"] = 5
            with pytest.raises(RuntimeError, match="on purpose"):
                _run(flow, tmp_path, name, inputs=options)
            given = _run(flow, tmp_path, f"{name}-2", resume_from=str(tmp_path / "out" / name))
        else:
            given = _run(flow, tmp_path, name, inputs=options)
        if how == "run again at a step":
            STATE.clear()
            trace = json.loads((tmp_path / "out" / name / "run.wf-queues.json").read_text())
            again = {"resume_from": str(tmp_path / "out" / name)}
            given = _run(flow, tmp_path, f"{name}-2", at_step=trace["stepCount"] // 2, **again)
        seen.append((json.dumps(given), list(ASKED)))
    assert seen[0] == seen[1]
    assert len(ASKED) > 1
    out = json.loads(seen[0][0])["Out"]
    if shape == "several actions" and how == "run":
        assert out == [["alone", [1, [2]]], ["both", [1, [2]], 4], ["alone", [1, [2]]]]
    elif shape in ("at every other time", "takes a permit", "raises twice", "looks elsewhere"):
        assert out == [[1, [2]]], "its token was read"


class Plain:
    """Of a class with no ``==``: equal to itself alone."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.items})"


class Column(Plain):
    """As a column of a table or an array: compared, it gives a column, which
    has no one truth."""

    def __eq__(self, other: object) -> Any:
        return Column([True])

    def __gt__(self, other: int) -> Any:
        return Column([item > other for item in self.items])

    def __bool__(self) -> bool:
        raise ValueError("The truth value of a Column is ambiguous")


class Equal(Plain):
    """Of a class with an ``==``, which counts the copies made of it."""

    made: list[int] = []

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Equal) and self.items == other.items

    def __deepcopy__(self, memo: dict[int, Any]) -> Equal:
        type(self).made.append(1)
        return type(self)(copy.deepcopy(self.items, memo))


@pytest.mark.parametrize("when", ["at once", "later"])
@pytest.mark.parametrize("make", [list, Plain, Column, Equal])
def test_a_guard_looks_at_the_token_as_it_was_sent_each_time(
    make: Callable[[list[Any]], Any], when: str, tmp_path: Path
) -> None:
    """Whatever it did to what it looked at before, and whenever it did it: so
    no answer is of a value nobody sent."""

    def adds(self: Any, value: Any) -> bool:
        items = value if isinstance(value, list) else value.items
        if when == "at once" or len(ASKED) > 5:
            items.append(9)
        return len(items) > 4

    given = _run(_waits_beside(adds, 10), tmp_path, inputs={"In": make([1])}, queue_trace=False)
    assert given["Out"] is None and len(given["Ticks"]) == 10
    assert len(ASKED) > 10 and len({question for _name, question, _said in ASKED}) == 1


class Unequal(Equal):
    """Of a class with no ``==``, which counts the copies made of it."""

    __eq__ = object.__eq__


class Buffer(io.BytesIO):
    """It keeps what it holds where no ``__dict__`` says it."""


class Bare:
    __slots__ = ("items",)


def _linked() -> Any:
    one, other = Plain([1]), Plain([2])
    one.next, other.next = other, one  # type: ignore[attr-defined]
    return one


@pytest.mark.parametrize(
    "make, change, look",
    [
        (lambda: Buffer(b"a"), lambda value: value.write(b"b"), lambda value: value.getvalue()),
        (
            lambda: [setattr(bare := Bare(), "items", 1), bare][1],
            lambda value: setattr(value, "items", 2),
            lambda value: value.items,
        ),
        (
            _linked,
            lambda value: value.next.items.append(3),
            lambda value: (value.items, value.next.items),
        ),
        (
            _linked,
            lambda value: setattr(value, "next", value),
            lambda value: value.next is value,
        ),
        (
            lambda: {"a": Plain([1])},
            lambda value: value.update(b=value.pop("a")),
            lambda value: list(value),
        ),
        (
            lambda: {"a": Plain([1]), "b": Plain([2])},
            lambda value: value.pop("a"),
            lambda value: list(value),
        ),
        (
            lambda: (Plain([1]), Plain([1, 2])),
            lambda value: value[1].items.pop(),
            lambda value: repr(value),
        ),
        (lambda: Plain([1]), lambda value: vars(value).update(more=1), lambda value: vars(value)),
        (
            lambda: Plain([1]),
            lambda value: setattr(value, "items", tuple(value.items)),
            lambda value: value.items,
        ),
        (
            lambda: [Plain([1]), [Plain([2])], [3, 4]],
            lambda value: value[1].append(value[2].pop(0)),
            lambda value: repr(value[1:]),
        ),
    ],
    ids=[
        *("a buffer", "slots", "a ring", "a ring cut", "a key", "a key gone"),
        *("a tuple", "an attribute", "a list made a tuple", "an item moved"),
    ],
)
def test_a_guards_change_is_seen_whatever_it_changed(
    make: Callable[[], Any], change: Any, look: Any, tmp_path: Path
) -> None:
    seen: list[str] = []

    def ask(self: Any, value: Any) -> bool:
        seen.append(str(look(value)))
        if len(seen) > 2:
            change(value)
        return False

    _run(_waits_beside(ask, 4), tmp_path, inputs={"In": make()}, queue_trace=False)
    assert len(seen) > 5 and set(seen) == {str(look(make()))}


def raises(self: Any, value: Any) -> bool:
    ASKED.append(1)
    raise ValueError("not yet")


@pytest.mark.parametrize("guard", [refuses, raises])
@pytest.mark.parametrize("cls", [Equal, Unequal])
@pytest.mark.parametrize(
    "holds",
    [
        lambda value: {"held": [value]},
        lambda value: Plain([(value, {"held": value})]),
        lambda value: [value, _linked()],
    ],
    ids=["a dict", "an object", "a ring"],
)
def test_a_guard_that_refuses_is_not_given_a_copy_at_each_step(
    guard: Any,
    cls: type[Equal],
    holds: Callable[[Any], Any],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """It is asked again each time any node fires, and a copy of a long list
    at each of those was most of a run. One copy is kept for it, as long as it
    equals the token, an object of a class with no ``==`` by what it holds."""
    monkeypatch.setattr(Equal, "made", [])
    value = holds(cls([1]))
    given = _run(_waits_beside(guard, 40), tmp_path, inputs={"In": value}, queue_trace=False)
    assert given["Out"] is None and len(given["Ticks"]) == 40
    assert len(ASKED) > 40
    assert len(Equal.made) == 2, "one at the send, one for the guard"


def never(self: Any, value: Any) -> bool:
    """It never reads the value, and says so (locals, vars, eval)."""
    ASKED.append(("never", "", False))
    return False


def _spoils(value: Any) -> bool:
    """A yes at the third question. It changes what it is given each time."""
    ASKED.append(("spoils", repr(value), None))
    value.items.append(9)
    return len(ASKED) > 2


def _of_the_caller(name: str) -> Any:
    """As duckdb and numexpr find a table that a query names."""
    return sys._getframe(1).f_locals[name]


def _spoils_the_table(query: str) -> bool:
    return _spoils(sys._getframe(1).f_locals[query.split()[-1]])


def _spoils_one_of(variables: Any) -> bool:
    """Whichever of a call's variables the value is: no name is said."""
    return _spoils(next(one for one in variables.values() if isinstance(one, Equal)))


NEVER_READ: dict[str, Any] = {
    "a function": never,
    "a lambda": lambda self, value: never(self, None),
    "an attribute of its name": lambda self, value: never(self, None) or self.value > 0,
    "a text of another": lambda self, value: never(self, None) or self.value == "a valued one",
    "a default": lambda self, value, more=0: never(self, None) or more > 0,
    "a call of the clock": lambda self, value: never(self, None) or time.monotonic() < 0,
    "a function in it": lambda self, value: any(never(self, one) for one in "ab"),
    "a raise": lambda self, value: never(self, None) or self.no_such_name,
}


@pytest.mark.parametrize("form", NEVER_READ)
def test_a_guard_that_never_reads_its_token_is_given_no_copy(
    form: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nothing in it can change what it does not look at. A picture that waits
    for a place was copied each time another node fired."""
    monkeypatch.setattr(Equal, "made", [])
    flow = _waits_beside(NEVER_READ[form], 10, noted=False)
    given = _run(flow, tmp_path, inputs={"In": Equal([1])}, queue_trace=False)
    assert given["Out"] is None and len(given["Ticks"]) == 10
    assert len(ASKED) > 10
    assert len(Equal.made) == 1, "at the send alone"


def _in_a_function(self: Any, value: Any) -> bool:
    def inside() -> bool:
        return _spoils(value)

    return inside()


def _by_exec(self: Any, value: Any) -> bool:
    exec("".join(["STATE['said'] = _spoils(val", "ue)"]))
    return bool(STATE["said"])


def _by_its_own_frame(self: Any, value: Any) -> bool:
    frame = inspect.currentframe()
    assert frame is not None
    return _spoils_one_of(frame.f_locals)


def _with_an_alias_in_its_closure() -> Any:
    mine = locals
    return lambda self, value: _spoils_one_of(mine())


def _with_an_alias_by_keyword(self: Any, value: Any, *, mine: Any = locals) -> bool:
    return _spoils_one_of(mine())


@functools.wraps(refuses)
def _wraps(self: Any, value: Any) -> bool:
    return _spoils(value)


class Asks:
    def __call__(self, node: Any, value: Any) -> bool:
        return _spoils(value)

    def of_another(self, node: Any, value: Any) -> bool:
        return _spoils(value)


variables, frame_at = locals, sys._getframe

#: Each way a guard comes at its token, and changes it.
READ: dict[str, Any] = {
    "by its name": lambda self, value: _spoils(value),
    "among all": lambda self, *values: _spoils(values[0]),
    "locals": lambda self, value: _spoils_one_of(locals()),
    "vars": lambda self, value: _spoils_one_of(vars()),
    "eval": lambda self, value: _spoils(eval("".join(["val", "ue"]))),
    "exec": _by_exec,
    "its own frame": _by_its_own_frame,
    "a frame by its number": lambda self, value: _spoils_one_of(frame_at().f_locals),
    "the stack": lambda self, value: _spoils_one_of(inspect.stack()[0].frame.f_locals),
    "arguments of a frame": lambda self, value: _spoils_one_of(
        inspect.getargvalues(frame_at()).locals
    ),
    "a function in it": _in_a_function,
    "a comprehension": lambda self, value: [_spoils(value) for _ in "a"][0],
    "a generator": lambda self, value: any(_spoils(value) for _ in "a"),
    "a frame in a function in it": lambda self, value: (
        lambda: _spoils_one_of(sys._getframe(1).f_locals)
    )(),
    "locals by another name": lambda self, value: _spoils_one_of(variables()),
    "locals in its closure": _with_an_alias_in_its_closure(),
    "locals as a default": lambda self, value, mine=locals: _spoils_one_of(mine()),
    "locals by keyword": _with_an_alias_by_keyword,
    "locals by getattr": lambda self, value: _spoils_one_of(getattr(builtins, "locals")()),
    "a query that names it": lambda self, value: _spoils_the_table("select * from value"),
    "a partial": functools.partial(lambda more, self, value: _spoils(value), 0),
    "an object": Asks(),
    "a method of another": Asks().of_another,
    "a wrapper": _wraps,
}


@pytest.mark.parametrize("way", READ)
def test_a_guard_that_comes_at_its_token_any_way_has_a_copy(
    way: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The action reads the value as it was sent, and so does the guard each
    time, whatever it did to it the time before."""
    monkeypatch.setattr(Equal, "made", [])
    assert tokens.unread_by(READ[way]) == frozenset()
    flow = _waits_beside(READ[way], 10, noted=False)
    given = _run(flow, tmp_path, inputs={"In": Equal([1])}, queue_trace=False)
    assert given["Out"] == [Equal([1])]
    assert ASKED == [("spoils", repr(Equal([1])), None)] * 3
    assert len(Equal.made) >= 1 + 3, "at the send, and for each question"


def _one_by_keyword(self: Any, value: Any, *, more: int = 1) -> bool:
    return True


def _yields(self: Any, value: Any) -> Any:
    yield True


async def _waits(self: Any, value: Any) -> bool:
    return True


async def _waits_and_yields(self: Any, value: Any) -> Any:
    yield True


def _with_nothing_in_its_closure() -> Any:
    def ask(self: Any, value: Any) -> bool:
        return bool(later)

    if ASKED:
        later = True
    return ask


@pytest.mark.parametrize(
    "ask, places",
    [
        (lambda self, a, b: not a, {1}),
        (lambda self, a, b: not b, {0}),
        (lambda self, a, b: a is b, set()),
        (lambda self, a, b, more=1: True, {0, 1, 2}),
        (lambda self, a, b: self.a or self.of(b), {0}),
        (lambda self, a, b: self.mode in ("not a one", "bb"), {1}),
        (lambda self, a, b: self.mode in {"not a one", "bb"}, {1}),
        (lambda self, a, b: any(f"{one} b" for one in self.all), {0}),
        (lambda self, a, b: self.by("<locals> a"), {1}),
        (lambda self, a, b: any(self.by(one) for one in ("from a",)), {1}),
        (lambda self, a, b, **more: True, set()),
        (lambda self, a, *b: True, set()),
        (lambda self: True, set()),
        (lambda self, a: [a for a in "ab"], {0} if sys.version_info < (3, 12) else set()),
        (operator.is_, set()),
        (_one_by_keyword, {0}),
        (_yields, set()),
        (_waits, set()),
        (_waits_and_yields, set()),
        (functools.wraps(never)(lambda self, a: True), set()),
        (_with_nothing_in_its_closure(), {0}),
    ],
)
def test_which_tokens_a_guard_never_reads(ask: Any, places: set[int]) -> None:
    """Each by its place after ``self``. In doubt it is read."""
    assert tokens.unread_by(ask) == places


@pytest.mark.parametrize(
    "way",
    [
        *(locals, vars, eval, exec, breakpoint, sys._getframe, sys._current_frames),
        *(inspect.currentframe, inspect.stack, inspect.trace, inspect.getargvalues),
        *("set_trace", "f_locals", "f_back", "tb_frame"),
    ],
    ids=lambda way: getattr(way, "__name__", way),
)
def test_a_way_to_all_variables_is_known_by_its_name_and_by_any_other(way: Any) -> None:
    """Whatever the guard does with it, it may come at each of its tokens."""
    name = getattr(way, "__name__", way)
    asks = [f"self.of.{name}", f"getattr(self, '{name}')", f"any({name} for one in self.of)"]
    if callable(way):
        asks.append("another")
    for ask in asks:
        assert tokens.unread_by(eval(f"lambda self, a: {ask}", {"another": way})) == set(), ask


@pytest.mark.parametrize("name", ["set", "del", "both"])
def test_a_parameter_a_guard_writes_is_taken_as_read(name: str) -> None:
    body = {"set": "a = 1", "del": "del a", "both": "a, b = b, 1"}[name]
    held: dict[str, Any] = {}
    exec(f"def ask(self, a, b):\n    {body}\n    return True", held)
    assert 0 not in tokens.unread_by(held["ask"])


def test_a_guard_that_reads_one_token_has_a_copy_of_that_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Of the two its action takes, whichever it is and whatever it does to it."""
    monkeypatch.setattr(Equal, "made", [])
    monkeypatch.setattr(Unequal, "made", [])

    @task
    class Waits:
        class Ports:
            A = Port[object](direction="in")
            B = Port[object](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        @guard(lambda self, a, b: _spoils(b))
        def go(self, a: Any, b: Any) -> object:
            return [a.items, b.items]

    @workflow(inputs={"A": object, "B": object}, outputs={"Out": object, "Ticks": int})
    def flow() -> None:
        items, ticks, waits = loop(list(range(10))), Ticks(), Waits()
        connect(items.item, ticks.In)
        connect("A", waits.A)
        connect("B", waits.B)
        connect(ticks.Out, "Ticks")
        connect(waits.Out, "Out")

    given = _run(flow, tmp_path, inputs={"A": Equal([1]), "B": Unequal([2])}, queue_trace=False)
    assert given["Out"] == [[[1], [2]]] and len(ASKED) == 3
    assert len(Equal.made) == 2, "at the send, and for the action"
    assert len(Unequal.made) == 2 + 3, "and for each question"


def test_a_function_that_reads_its_callers_variables_finds_what_was_sent(tmp_path: Path) -> None:
    """The guard does not name the value: a query it makes does."""

    def ask(self: Any, value: Any) -> bool:
        found = _of_the_caller("".join(["val", "ue"]))
        ASKED.append(("asks", repr(found), None))
        return len(ASKED) > 2 and found == Equal([1])

    assert tokens.unread_by(ask) == {0}
    given = _run(_waits_beside(ask, 10, noted=False), tmp_path, inputs={"In": Equal([1])})
    assert given["Out"] == [Equal([1])]
    assert ASKED == [("asks", repr(Equal([1])), None)] * 3


def test_a_guard_given_other_code_in_a_run_is_read_again() -> None:
    """A tool that loads an edited file into a running program does that."""

    def ask(self: Any, value: Any) -> bool:
        return False

    actor = types.SimpleNamespace(guard_unread={})
    adef = types.SimpleNamespace(name="go", guard_fn=ask)
    found = _action_runtime._unread(actor, adef)  # type: ignore[arg-type]
    assert found == {0}
    assert _action_runtime._unread(actor, adef) is found, "read once"  # type: ignore[arg-type]
    ask.__code__ = _edited.__code__
    assert _action_runtime._unread(actor, adef) == set()  # type: ignore[arg-type]


def _edited(self: Any, value: Any) -> bool:
    return _spoils(value)


def _is_edited(self: Any, value: Any) -> bool:
    STATE["asked"] = STATE.get("asked", 0) + 1
    if STATE["asked"] == 2:
        _is_edited.__code__ = _edited.__code__
    return False


def test_a_guard_given_other_code_while_its_token_waits_has_a_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_is_edited, "__code__", _is_edited.__code__)  # put back at the end
    given = _run(_waits_beside(_is_edited, 10, noted=False), tmp_path, inputs={"In": Equal([1])})
    assert given["Out"] == [Equal([1])]
    assert ASKED == [("spoils", repr(Equal([1])), None)] * 3


@pytest.mark.parametrize("sent", [5, [5]], ids=["as it is", "a copy"])
def test_a_guard_whose_answer_has_no_truth_stops_the_run(
    sent: Any, tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """``x > 0`` of an array: neither a yes nor a refusal, so the token would
    wait with no word of it."""
    flow = _waits_beside(lambda self, value: Column([1]) > 0, 1)
    with pytest.raises(ValueError, match="truth value of a Column is ambiguous"):
        _run(flow, tmp_path, inputs={"In": sent})
    assert "not fireable" not in caplog.text


def test_a_guards_copy_goes_with_its_token(tmp_path: Path) -> None:
    """The next token is read as it is, and none is kept after a firing."""

    @task
    class Skips:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(lambda self, value: value[0] == "take")
        def take(self, value: Any) -> object:
            return value

        @action(consumes={"In": 1}, produces={})
        @guard(lambda self, value: value[0] != "take")
        def drop(self, value: Any) -> None:
            return None

    @workflow(outputs={"Out": object})
    def flow() -> None:
        items, skips = loop([["no", 1], ["take", 2], ["no", 3], ["take", 4]]), Skips()
        connect(items.item, skips.In)
        connect(skips.Out, "Out")

    assert _run(flow, tmp_path) == {"Out": [["take", 2], ["take", 4]]}


def test_a_guards_copy_is_gone_as_its_action_starts(tmp_path: Path) -> None:
    """A picture is in memory as the token and as the action's copy, and not
    as what a guard looked at too: the one that refused, or the one that said
    yes, whatever it answered with."""
    living: weakref.WeakSet[Any] = weakref.WeakSet()

    class Picture:
        def __init__(self) -> None:
            living.add(self)

        def __deepcopy__(self, memo: dict[int, Any]) -> Picture:
            return Picture()

        def __eq__(self, other: object) -> bool:
            return True

        __hash__ = object.__hash__

    @task
    class Waits:
        asked: int = 0

        class Ports:
            In = Port[object](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(lambda self, value: False)
        def never(self, value: Any) -> int:
            return 0

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(lambda self, value: value)
        def go(self, value: Any) -> int:
            return len(living)

    @workflow(inputs={"In": object}, outputs={"Out": int})
    def flow() -> None:
        waits = Waits()
        connect("In", waits.In)
        connect(waits.Out, "Out")

    mine = Picture()
    given = _run(flow, tmp_path, inputs={"In": mine}, queue_trace=False)
    assert given == {"Out": [3]}, "the caller's own, the token and the action's"


def test_a_copy_that_fails_at_a_guard_stops_the_run(tmp_path: Path) -> None:
    """It is no refusal of the guard: the token would wait for good."""

    class Once:
        def __init__(self, copied: bool = False) -> None:
            self.copied = copied

        def __deepcopy__(self, memo: dict[int, Any]) -> Once:
            if self.copied:
                raise ValueError("copied once")
            return Once(copied=True)

    flow = _waits_beside(lambda self, value: True, 1)
    said = "An Once cannot be read by the guard of waits.go: .* ValueError: copied once"
    with pytest.raises(tokens.TokenNotCopied, match=said):
        _run(flow, tmp_path, inputs={"In": Once()})


# ── What cannot be copied ────────────────────────────────────────────────


class Holds:
    def __init__(self) -> None:
        self.lock = threading.Lock()


class NoCopy(collections.abc.Mapping[str, int]):
    """A mapping of a person's own, with no ``copy()``."""

    def __getitem__(self, key: str) -> int:
        return 1

    def __iter__(self) -> Any:
        return iter("a")

    def __len__(self) -> int:
        return 1


def _items() -> Any:
    yield 1


_EACH = "wfpy gives each node its own copy of a token"
_DATA = "Send data (text, numbers, a list, a dict, a dataclass, a File), and make the"
#: A value, what it is, what it holds that has no copy (none: it is it), and
#: what to send.
REFUSED: list[tuple[Callable[[], Any], str, str, str]] = [
    (_items, "A generator", "", "Send a list of its items."),
    (lambda: open(os.devnull), "An open file", "", "Send its path (a File), or what it holds."),
    (threading.Lock, "A lock", "", f"{_DATA} lock in the node that uses it."),
    (threading.RLock, "A lock", "", f"{_DATA} lock in the node that uses it."),
    (Holds, "A Holds", "a lock", f"{_DATA} Holds in the node that uses it."),
    (threading.Event, "An Event", "a lock", f"{_DATA} Event in the node that uses it."),
    (lambda: [_items()], "A list", "a generator", "Send a list of its items."),
    (lambda: {"a": [threading.Lock()]}, "A dict", "a lock", f"{_DATA} lock in the node"),
    (lambda: memoryview(b"a"), "A memoryview", "", "Send bytes(it)."),
    (lambda: os.scandir("."), "A ScandirIterator", "", "Send a list of its items."),
    (
        tempfile.TemporaryDirectory,  # its folder goes with the first one
        "A TemporaryDirectory",
        "a clean-up of its own",
        f"{_DATA} TemporaryDirectory in the node that uses it.",
    ),
    (
        lambda: ValueError(threading.Lock()),
        "A ValueError",
        "a lock",
        "Send its text, str(error), or an exception that holds only data.",
    ),
    (
        lambda: types.MappingProxyType(collections.UserDict(a=threading.Lock())),
        "A mappingproxy",
        "a lock",
        f"{_DATA} lock in the node that uses it.",
    ),
    (
        lambda: types.MappingProxyType(NoCopy()),
        "A mappingproxy",
        "",
        f"{_DATA} mappingproxy in the node that uses it. Python says: AttributeError",
    ),
    (
        lambda: sys._getframe(),
        "A frame",
        "",
        f"{_DATA} frame in the node that uses it. Python says: TypeError: cannot pickle",
    ),
]


@pytest.mark.parametrize("make, kind, held, advice", REFUSED, ids=[row[1] for row in REFUSED])
@pytest.mark.parametrize("trace", [True, False], ids=["journal", "no-journal"])
def test_a_value_that_cannot_be_copied_is_said_and_its_firing_does_not_happen(
    make: Callable[[], Any], kind: str, held: str, advice: str, trace: bool, tmp_path: Path
) -> None:
    """The error says the kind, the node and the port in its first 65
    characters (what an editor shows of a line) and what to send instead."""

    @task
    class Makes:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[object](direction="out")

        class Schedule:
            initial = "first"
            transitions = [("first", "go", "done")]

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> object:
            return {"Out": make()}

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def flow() -> None:
        makes, reads = Makes(), Reads()
        connect("In", makes.In)
        connect(makes.Out, reads.In)
        connect(reads.Out, "Out")

    with pytest.raises(tokens.TokenNotCopied) as caught:
        _run(flow, tmp_path, inputs={"In": "x"}, queue_trace=trace)
    said = str(caught.value)
    why = f"it holds {held}, and {_EACH}." if held else f"{_EACH}, and this has none."
    assert said.startswith(f"{kind} cannot go on a port (makes.Out): {why} {advice}")
    assert "(makes.Out)" in said[:65]
    # The firing did not happen: its input is back and its schedule is where
    # it was, so a resume fires it again.
    checkpoint = _checkpoint(tmp_path, "one")
    assert _queues(checkpoint)["WF.In-->makes.In"] == ["x"]
    makes = checkpoint["plan"]["actors"]["makes"]
    assert makes["fireCount"] == 0
    assert '"done"' not in json.dumps(makes)


def test_a_value_that_cannot_be_copied_leaves_the_context_as_it_was(tmp_path: Path) -> None:
    @wfpy.context(read=["seen"], write=["seen"])
    @task
    class Notes:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str, ctx: Any) -> object:
            ctx.set("seen", value)
            return threading.Lock()

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def flow() -> None:
        notes, reads = Notes(), Reads()
        connect("In", notes.In)
        connect(notes.Out, reads.In)
        connect(reads.Out, "Out")

    with pytest.raises(tokens.TokenNotCopied):
        _run(flow, tmp_path, inputs={"In": "x"})
    assert not _checkpoint(tmp_path, "one")["context"]["store"]


def test_a_nested_nodes_port_is_said_by_its_path(tmp_path: Path) -> None:
    @workflow(outputs={"Out": object})
    def inner() -> None:
        source = Source(value=threading.Lock())
        connect(source.Out, "Out")

    @workflow(outputs={"Out": str})
    def outer() -> None:
        child, reads = inner(), Reads()
        connect(child.Out, reads.In)
        connect(reads.Out, "Out")

    with pytest.raises(tokens.TokenNotCopied, match=re.escape("(child/source.Out)")):
        _run(outer, tmp_path)


def test_a_port_nothing_reads_takes_any_value(tmp_path: Path) -> None:
    @task
    class Two:
        class Ports:
            Out = Port[int](direction="out")
            Spare = Port[object](direction="out")

        class Schedule:
            initial = "first"
            transitions = [("first", "go", "done")]

        @action(consumes={}, produces={"Out": 1, "Spare": 1})
        def go(self) -> dict[str, Any]:
            return {"Out": 1, "Spare": threading.Lock()}

    @workflow(outputs={"Out": int})
    def flow() -> None:
        two = Two()
        connect(two.Out, "Out")

    assert _run(flow, tmp_path) == {"Out": [1]}


def test_an_input_that_cannot_be_copied_is_refused_before_the_run(tmp_path: Path) -> None:
    said = f"A generator cannot be the input 'In' of workflow 'an_input': {_EACH}"
    with pytest.raises(tokens.TokenNotCopied, match=re.escape(said)) as caught:
        _run(an_input, tmp_path, inputs={"In": _items()})
    assert wfpy._validation_runtime.refusal(caught.value) == str(caught.value)
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("wraps", [lambda held: [held], lambda held: Record("x", held)])
def test_a_value_nested_too_deeply_says_so(wraps: Callable[[Any], Any]) -> None:
    deep: Any = []
    for _ in range(20_000):
        deep = wraps(deep)
    said = r"A (list|Record) cannot go on a port \(a.Out\): it is nested too deeply to copy, and "
    with pytest.raises(tokens.TokenNotCopied, match=said):
        tokens.sealed(deep, "go on a port (a.Out)")


# ── What a copy is ───────────────────────────────────────────────────────


@dataclasses.dataclass
class Record:
    name: str
    items: list[Any]


@dataclasses.dataclass(frozen=True)
class Frozen:
    name: str
    items: list[Any]


class Slotted:
    __slots__ = ("items", "never")

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Slotted) and self.items == other.items


class Stateful(Record):
    def __getstate__(self) -> dict[str, Any]:
        return {"name": self.name.upper(), "items": self.items}

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)


class Named(list[Any]):
    name = ""


class Colour(enum.Enum):
    RED = "red"


Pair = collections.namedtuple("Pair", "one other")


def _named() -> Named:
    named = Named([[1], 2])
    named.name = "x"
    return named


@pytest.mark.parametrize(
    "value",
    [
        [1, [2, {"a": [3]}], (4, [5]), {6}, frozenset({7})],
        {"a": {"b": [1]}, (1, 2): [3]},
        Record("x", [1, [2]]),
        Frozen("x", [1, [2]]),
        Slotted([1, [2]]),
        Stateful("x", [1]),
        _named(),
        Pair(1, [2]),
        Colour.RED,
        File("a.md", ext=".md", validate=["one"]),
        collections.OrderedDict(b=[1], a=[2]),
        collections.defaultdict(list, a=[1]),
        collections.deque([[1], [2]], maxlen=3),
        collections.Counter("aab"),
        bytearray(b"abc"),
        {(1, Colour.RED): Record("x", [Record("y", [])])},
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_copy_is_the_one_python_makes(value: Any) -> None:
    """Held to `copy.deepcopy`: equal to it, of the same types all through,
    and sharing nothing that can change with the first."""
    mine, pythons = tokens.own(value), copy.deepcopy(value)
    assert type(mine) is type(value) and mine == pythons
    assert repr(mine) == repr(pythons) or " object at 0x" in repr(mine)
    assert not (_changeable(mine) & _changeable(value))


def _changeable(value: Any, seen: dict[int, Any] | None = None) -> set[int]:
    """The ids of every list, dict, set and object with state in *value*."""
    seen = {} if seen is None else seen
    if id(value) in seen or isinstance(value, (str, bytes, int, float, enum.Enum, type(None))):
        return set()
    seen[id(value)] = value
    inside: list[Any] = [*vars(value).values()] if hasattr(value, "__dict__") else []
    if isinstance(value, dict):
        inside += [*value.keys(), *value.values()]
    elif isinstance(value, (list, tuple, set, frozenset, collections.deque)):
        inside += list(value)
    elif isinstance(value, Slotted):
        inside.append(value.items)
    own = set() if isinstance(value, (tuple, frozenset)) else {id(value)}
    return own.union(*(_changeable(item, seen) for item in inside))


#: One value of each type of `tokens._NEVER_CHANGE`, and a time zone.
NEVER_CHANGE: list[Any] = [
    *(None, True, 5, 1.5, 1j, "text", b"bytes", range(3), object(), ..., NotImplemented),
    *(re.compile("a"), re.match("a", "ab"), Path("a")),
    *(pathlib.PurePosixPath("a"), pathlib.PureWindowsPath("a")),
    *(datetime.date(2026, 1, 1), datetime.timedelta(1), datetime.timezone.utc),
    datetime.timezone(datetime.timedelta(hours=1), "X"),
    *(zoneinfo.ZoneInfo("UTC"), decimal.Decimal("1.50"), fractions.Fraction(1, 3)),
    *(uuid.uuid4(), ipaddress.ip_address("127.0.0.1"), ipaddress.ip_address("::1")),
]


class Holder:
    def __init__(self, items: list[Any]) -> None:
        self.items = items


class OfObjects(enum.Enum):
    ONE = Holder([1])


def _closed() -> Any:
    opened = open(os.devnull)
    opened.close()
    return opened


@pytest.mark.parametrize(
    "value",
    [
        *NEVER_CHANGE,
        *(datetime.datetime(2026, 1, 1, tzinfo=zone) for zone in (None, datetime.timezone.utc)),
        *(datetime.time(1, tzinfo=zone) for zone in (None, zoneinfo.ZoneInfo("UTC"))),
        zoneinfo.ZoneInfo.no_cache("UTC"),  # Python's own copy of one is another
        *((1, "a", (2.5, None)), frozenset({1, 2}), Colour.RED, OfObjects.ONE),
        *(len, _items, Record, json, _closed()),
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_value_nothing_can_change_is_handed_on_as_it_is(value: Any) -> None:
    assert tokens.own(value) is value
    assert tokens.own([value])[0] is value


def test_what_goes_as_it_is_has_nothing_to_set() -> None:
    """Of each type wfpy hands on as it is: a type is not added to the list
    for being called immutable."""
    others = {pathlib.WindowsPath, pathlib.PosixPath}
    known = tokens._NEVER_CHANGE | {zoneinfo.ZoneInfo}
    assert {type(value) for value in NEVER_CHANGE} | others == known
    for value in NEVER_CHANGE:
        for name in [name for name in dir(value) if not name.startswith("_")] + ["another"]:
            with pytest.raises((AttributeError, TypeError)):
                setattr(value, name, getattr(value, name, None))
        assert not hasattr(value, "__setitem__") and not hasattr(value, "append")


def test_a_time_in_a_zone_of_a_persons_own_is_copied_with_it() -> None:
    class Zone(datetime.tzinfo):
        def __init__(self, minutes: int = 0) -> None:
            self.shift = [minutes]

        def utcoffset(self, moment: Any) -> datetime.timedelta:
            return datetime.timedelta(minutes=self.shift[0])

    zone = Zone(5)
    for value in (datetime.datetime(2026, 1, 1, tzinfo=zone), datetime.time(1, tzinfo=zone)):
        copied = tokens.own([value])[0]
        zone.shift[0] = 60
        assert type(copied) is type(value) and copied.tzinfo is not zone
        assert copied.utcoffset() == datetime.timedelta(minutes=5)
        zone.shift[0] = 5


def test_a_class_says_by_its_own_copy_what_a_token_of_it_is() -> None:
    """``__deepcopy__`` is asked, and one that gives the value itself says
    that nothing can change it."""

    class Model:
        def __deepcopy__(self, memo: dict[int, Any]) -> Model:
            return self

    model = Model()
    assert tokens.own(model) is model
    assert tokens.own({"model": [model]})["model"][0] is model


class Attributes(dict[str, Any]):
    """A dict whose keys are its attributes: it raises a `KeyError` for any
    other name."""

    __getattr__ = dict.__getitem__


class Quiet(dict[str, Any]):
    """A dict that gives None for a name it does not have."""

    def __getattr__(self, name: str) -> Any:
        return self.get(name)


class QuietList(list[Any]):
    def __getattr__(self, name: str) -> Any:
        return None


class QuietLocal(threading.local):
    """It keeps what it holds where Python does not say it."""

    def __getattr__(self, name: str) -> Any:
        return None


class HandsOn:
    """An object that hands its attributes on to another."""

    def __init__(self, inner: Any) -> None:
        self._inner = inner

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class SlotsHandOn:
    __slots__ = ("inner", "never")

    def __init__(self, inner: Any) -> None:
        self.inner = inner

    def __getattr__(self, name: str) -> Any:
        if name in ("inner", "never"):
            raise AttributeError(name)
        return getattr(self.inner, name)


class NumberHandsOn(int):
    def __getattr__(self, name: str) -> Any:
        raise KeyError(name)


class MadeByName:
    """Made again from what it says of itself, by name."""

    def __new__(cls, *, inner: Any) -> MadeByName:
        made = super().__new__(cls)
        made.inner = inner  # type: ignore[attr-defined]
        return made

    def __getnewargs_ex__(self) -> Any:
        return (), {"inner": self.inner}

    def __getattr__(self, name: str) -> Any:
        raise KeyError(name)


@pytest.mark.parametrize(
    "value, held",
    [
        (Attributes(a=[1]), lambda value: value["a"]),
        (Quiet(a=[1]), lambda value: value["a"]),
        (QuietList([[1]]), lambda value: value[0]),
        (HandsOn([1]), lambda value: value._inner),
        (HandsOn(HandsOn([1])), lambda value: value._inner._inner),
        (HandsOn(Stateful("x", [1])), lambda value: value.items),
        (SlotsHandOn([1]), lambda value: value.inner),
        (MadeByName(inner=[1]), lambda value: value.inner),
    ],
    ids=lambda given: type(given).__name__,
)
def test_a_value_that_answers_for_any_name_is_copied_whole(value: Any, held: Any) -> None:
    """The class is asked how it is copied, and not the value: that one says
    how the object it stands before is copied, or raises."""
    copied = tokens.sealed(value, "go on a port (a.Out)")
    assert type(copied) is type(value)
    assert held(copied) == [1] and held(copied) is not held(value)
    if isinstance(copied, SlotsHandOn):
        with pytest.raises(AttributeError):  # as the first: nothing was put there
            _ = copied.never


def test_a_value_that_answers_for_any_name_is_refused_where_python_cannot_say_it() -> None:
    value = QuietLocal()
    value.held = [1]
    with pytest.raises(tokens.TokenNotCopied, match="A QuietLocal cannot go on a port"):
        tokens.sealed(value, "go on a port (a.Out)")


def test_a_number_that_answers_for_any_name_keeps_its_value_and_its_state() -> None:
    value = NumberHandsOn(5)
    value.held = [1]  # type: ignore[attr-defined]
    copied = tokens.own(value)
    assert copied == 5 and type(copied) is NumberHandsOn
    assert copied.held == [1] and copied.held is not value.held  # type: ignore[attr-defined]


def test_a_value_changed_while_it_is_copied_says_so() -> None:
    held: dict[str, Any] = {}

    class Changes:
        def __deepcopy__(self, memo: dict[int, Any]) -> Changes:
            held["more"] = 1
            return self

    held["a"] = Changes()
    said = "A dict cannot go on a port (a.Out): it was changed while wfpy copied it. Send it once"
    with pytest.raises(tokens.TokenNotCopied, match=re.escape(said)):
        tokens.sealed(held, "go on a port (a.Out)")


# ── A picture of Pillow ──────────────────────────────────────────────────


class Pixels:
    """As Pillow's own: only itself makes a copy of it."""

    def __init__(self, data: bytes) -> None:
        self.data = bytearray(data)

    def copy(self) -> Pixels:
        return Pixels(self.data)

    def __reduce_ex__(self, protocol: Any) -> Any:
        raise TypeError("cannot pickle 'ImagingCore' object")


class Picture:
    """As a picture Pillow opened: its pixels read when they are asked for,
    and a state of its own that leaves out what is beside them."""

    n_frames = 1

    def __init__(self, file: Any) -> None:
        self._im: Pixels | None = None
        self.fp = self._fp = file
        self.info = {"dpi": [72]}
        self.text = {"prompt": "a cat"}

    @property
    def im(self) -> Pixels | None:
        return self._im

    def load(self) -> None:
        if self._im is None:
            self._im = Pixels(self.fp.read())

    def __getstate__(self) -> Any:
        return [self.info]

    def __setstate__(self, state: Any) -> None:
        (self.info,) = state


def test_a_picture_is_copied_whole_or_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """With a stand-in for Pillow, which these tests do not have."""
    pillow = types.ModuleType("PIL.Image")
    pillow.Image = Picture  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL.Image", pillow)
    (tmp_path / "a").write_bytes(b"abc")
    with open(tmp_path / "a", "rb") as file:
        picture = Picture(file)
        picture.mine = {"seen": [1]}  # type: ignore[attr-defined]
        copied = tokens.sealed([picture], "go on a port (a.Out)")[0]
        assert type(copied) is Picture and copied.fp is None and copied._fp is None
        assert (copied.im.data, copied.info, copied.text) == (b"abc", *(picture.info, picture.text))
        copied.im.data[0] = 0
        copied.info["dpi"].append(1)
        copied.mine["seen"].append(2)
        assert picture.im is not None and picture.im.data == b"abc"
        assert picture.info == {"dpi": [72]} and picture.mine == {"seen": [1]}  # type: ignore[attr-defined]

        made = Picture(None)
        del made.fp, made._fp
        made._im, made.map = Pixels(b"x"), [1]  # type: ignore[attr-defined]
        assert tokens.own(made).map == [1], "a name that is a file's in an opened one alone"

        picture.n_frames = 3
        said = f"A picture file of 3 frames cannot go on a port (a.Out): {_EACH}, and this has "
        said += "none. Send its path (a File), or the frame you need, picture.copy()."
        with pytest.raises(tokens.TokenNotCopied, match=re.escape(said)):
            tokens.sealed(picture, "go on a port (a.Out)")
        picture.n_frames = 1
        picture.mine = threading.Lock()  # type: ignore[attr-defined]
        with pytest.raises(tokens.TokenNotCopied, match="A Picture cannot .* it holds a lock"):
            tokens.sealed(picture, "go on a port (a.Out)")


def test_a_guard_looks_at_a_new_copy_of_a_picture_and_compares_none(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Two pictures are compared by the bytes of both, in more time than one
    is copied."""

    compared: list[int] = []

    class Counts(Picture):
        def __eq__(self, other: object) -> bool:
            compared.append(1)
            return True

    pillow = types.ModuleType("PIL.Image")
    pillow.Image = Picture  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "PIL.Image", pillow)
    copies: list[Any] = []

    def looks(self: Any, value: Any) -> bool:
        copies.append(value["picture"])
        return False

    value = {"picture": Counts(io.BytesIO(b"abc"))}
    _run(_waits_beside(looks, 3), tmp_path, inputs={"In": value}, queue_trace=False)
    assert len(copies) == len({id(copied) for copied in copies}) > 3
    assert compared == []


def test_a_picture_pillow_opened_is_whole(tmp_path: Path) -> None:
    image = pytest.importorskip("PIL.Image", reason="Pillow is not installed")
    png = pytest.importorskip("PIL.PngImagePlugin")
    red, blue = image.new("RGB", (8, 8), "red"), image.new("RGB", (8, 8), "blue")
    text = png.PngInfo()
    text.add_text("prompt", "a cat")
    red.save(tmp_path / "a.png", pnginfo=text)
    red.save(tmp_path / "a.gif")
    red.save(tmp_path / "a.jpg", quality=70)
    red.save(tmp_path / "a.tif")
    red.save(tmp_path / "two.gif", save_all=True, append_images=[blue])

    def sent(name: str) -> tuple[Any, Any]:
        opened = image.open(tmp_path / name)
        return opened, tokens.sealed(opened, "go on a port (a.Out)")

    for name in ("a.png", "a.gif", "a.jpg", "a.tif"):
        first, copied = sent(name)
        assert type(copied) is type(first) and copied == first
        assert (copied.filename, copied.info) == (first.filename, first.info)
        assert getattr(copied, "n_frames", 1) == 1
        copied.putpixel((0, 0), 9 if copied.mode == "P" else (1, 2, 3))
        assert copied != first and image.open(tmp_path / name) == first
    first, copied = sent("a.png")
    assert copied.text == {"prompt": "a cat"} and copied.text is not first.text
    first, copied = sent("a.jpg")
    copied.save(tmp_path / "again.jpg", quality="keep")
    first, copied = sent("a.tif")
    assert dict(copied.tag_v2) == dict(first.tag_v2)
    with pytest.raises(tokens.TokenNotCopied, match="A picture file of 2 frames cannot go"):
        sent("two.gif")
    assert tokens.own(blue) == blue and tokens.own(blue) is not blue


# ── One value held twice ─────────────────────────────────────────────────


def test_one_value_held_twice_is_one_in_the_copy_and_a_loop_ends() -> None:
    one = [1]
    twice = tokens.own([one, one, (one,)])
    assert twice[0] is twice[1] is twice[2][0] and twice[0] is not one

    pairs = {"a": 1}
    twice = tokens.own([pairs, {"again": pairs}])
    assert twice[0] is twice[1]["again"] and twice[0] is not pairs
    pairs["self"] = pairs  # type: ignore[assignment]
    copied = tokens.own(pairs)
    assert copied["self"] is copied and copied is not pairs

    ring: list[Any] = []
    ring.append((ring, {"ring": ring}))
    copied = tokens.own(ring)
    assert copied is not ring
    assert copied[0][0] is copied and copied[0][1]["ring"] is copied

    knot: Any = ([],)
    knot[0].append(knot)
    copied = tokens.own(knot)
    assert copied[0][0] is copied and copied is not knot

    record = Record("x", [])
    record.items.append(record)
    copied = tokens.own(record)
    assert copied.items[0] is copied and copied is not record


def test_a_long_list_is_copied_whole_a_part_at_a_time(monkeypatch: pytest.MonkeyPatch) -> None:
    """Whatever part holds what must be copied, and at a part's end."""
    monkeypatch.setattr(tokens, "_AT_ONCE", 4)
    for length in range(14):
        for place in range(length):
            value: list[Any] = list(range(length))
            value[place] = [place]
            for whole in (value, tuple(value)):
                copied = tokens.own(whole)
                assert copied == whole and copied[place] is not value[place]
        assert tokens.own(list(range(length))) == list(range(length))
        numbers = tuple(range(length))
        assert tokens.own(numbers) is numbers


def test_a_value_made_on_the_way_is_not_taken_for_another() -> None:
    """What a class reduces to may be made for the copy alone and gone after:
    the next one, at the same address, is not the one before."""

    class Parts:
        def __init__(self) -> None:
            self.items: list[Any] = []
            self.pairs: dict[int, Any] = {}

        def append(self, part: Any) -> None:
            self.items.append(part)

        def __setitem__(self, key: int, part: Any) -> None:
            self.pairs[key] = part

        def __reduce_ex__(self, protocol: Any) -> Any:
            made = (([number],) for number in range(50))
            return Parts, (), None, made, ((number, ([number],)) for number in range(50))

    copied = tokens.own(Parts())
    assert copied.items == [([number],) for number in range(50)]
    assert copied.pairs == {number: ([number],) for number in range(50)}


def test_the_views_of_a_dict_are_views_of_a_copy() -> None:
    held = {"a": [1]}
    views = tokens.own([held.keys(), held.values(), held.items(), types.MappingProxyType(held)])
    held["a"].append(2)
    held["b"] = [3]
    assert [type(view) for view in views] == [
        type({}.keys()),
        type({}.values()),
        type({}.items()),
        types.MappingProxyType,
    ]
    assert [list(view) for view in views] == [["a"], [[1]], [("a", [1])], ["a"]]
    assert views[3]["a"] == [1]


# ── An exception ─────────────────────────────────────────────────────────


class TakesTwo(Exception):
    def __init__(self, port: str, reason: str) -> None:
        super().__init__(f"{port}: {reason}")
        self.port, self.reasons = port, [reason]


class TakesAName(Exception):
    def __init__(self, name: str) -> None:
        super().__init__(f"no {name}")


class TakesAKeyword(OSError):
    def __init__(self, path: str, *, why: str) -> None:
        super().__init__(2, why, path)


class WithSlots(Exception):
    __slots__ = ("never", "parts")

    def __init__(self, one: int, other: int) -> None:
        self.parts = [one, other]


class SaysHow(Exception):
    """Says what it is made again of, without its lock."""

    def __init__(self, path: str) -> None:
        super().__init__(path)
        self.lock = threading.Lock()

    def __reduce__(self) -> Any:
        return SaysHow, self.args


def _raised(make: Callable[[], BaseException], how: str = "from") -> BaseException:
    """An error raised while another was handled: from it, beside it (its
    context alone) or from None (its context, not to be shown)."""
    try:
        try:
            raise KeyError("first")
        except KeyError as first:
            if how == "beside":
                raise make()  # noqa: B904 - the form this is a row of
            raise make() from (first if how == "from" else None)
    except BaseException as error:  # noqa: BLE001 - the value this test is of
        return error


@pytest.mark.parametrize(
    "make",
    [
        lambda: TakesTwo("Out", "bad"),
        lambda: TakesAName("x"),
        lambda: TakesAKeyword("/a", why="gone"),
        lambda: WithSlots(1, 2),
        lambda: ValueError([1], "a"),
        lambda: FileNotFoundError(2, "gone", "/x"),
        lambda: subprocess.CalledProcessError(3, ["a"], output="o", stderr="e"),
        lambda: json.JSONDecodeError("bad", "doc", 1),
        lambda: UnicodeDecodeError("utf-8", b"\xff", 0, 1, "bad"),
        lambda: AttributeError("no x", name="x", obj=threading.Lock()),
        lambda: SyntaxError("bad", ("f.py", 1, 2, "text")),
        lambda: SystemExit(3),
        lambda: asyncio.CancelledError(),
    ],
    ids=lambda make: type(make()).__name__,
)
def test_an_exception_is_copied_by_its_state(make: Callable[[], BaseException]) -> None:
    """Whatever its constructor takes: its text, its arguments, its fields,
    its cause and the traceback a node that prints it reads are the first's."""
    error = _raised(make)
    copied = tokens.own(error)
    assert copied is not error and type(copied) is type(error)
    assert copied.__cause__ is not error.__cause__ is not None
    assert _said(copied) == _said(error)


@pytest.mark.parametrize("how", ["beside", "none"])
def test_an_exceptions_context_is_copied_as_it_is_shown(how: str) -> None:
    error = _raised(lambda: TakesTwo("Out", "bad"), how)
    copied = tokens.own(error)
    assert copied.__context__ is not error.__context__ is not None
    assert repr(copied.__context__) == "KeyError('first')"
    assert _said(copied) == _said(error)


def test_an_exception_that_says_how_it_is_made_again_is_believed() -> None:
    error = _raised(lambda: SaysHow("a"))
    copied = tokens.own(error)
    assert copied.args == ("a",) and copied.lock is not error.lock
    assert copied.__traceback__ is error.__traceback__


def _said(error: BaseException) -> Any:
    names = ("errno", "filename", "returncode", "cmd", "stderr", "pos", "object", "code", "name")
    fields = {name: repr(getattr(error, name, None)) for name in (*names, "parts", "lineno")}
    lines = traceback.format_exception(type(error), error, error.__traceback__)
    return str(error), error.args, vars(error), fields, lines


def test_a_node_that_changes_an_error_changes_its_own(tmp_path: Path) -> None:
    @task
    class Marks:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, error: Any) -> object:
            error.reasons.append("marked")
            error.args = ("marked",)
            return error.reasons

    @workflow(outputs={"Out": object, "Read": str})
    def flow() -> None:
        source, marks, reads = Source(value=TakesTwo("Out", "bad")), Marks(), Reads()
        connect(source.Out, marks.In)
        connect(source.Out, reads.In)
        connect(marks.Out, "Out")
        connect(reads.Out, "Read")

    given = _run(flow, tmp_path)
    assert given == {"Out": [["bad", "marked"]], "Read": ["TakesTwo('Out: bad')"]}


@pytest.mark.skipif(sys.version_info < (3, 11), reason="ExceptionGroup is of Python 3.11")
def test_a_group_of_exceptions_holds_copies() -> None:
    group = ExceptionGroup("two", [TakesTwo("a", "b"), ValueError([1])])  # noqa: F821
    copied = tokens.own(group)
    assert repr(copied) == repr(group)
    assert copied.exceptions[0] is not group.exceptions[0]
    copied.exceptions[1].args[0].append(2)
    assert group.exceptions[1].args == ([1],)


# ── Nothing else touches a queue ─────────────────────────────────────────


def test_every_use_of_a_queue_is_one_that_keeps_a_token_whole() -> None:
    """The functions of wfpy that put on a queue, take off one or look at
    one. A new one either sends a value (`_tokens.send`, `sealed`) and copies
    what it gives a task's code (`sealed`, `own`), or hands a token on
    untouched, and says so here."""
    hands_on = {
        "_tokens.hand_on",  # the token itself, from `send` or wfpy's own hand-over
        "runner.enqueue",  # `_Outlet`: a nested workflow's output, on its parent's queues
        "runner._feed_sub_plan",
        "runner._step_control_if",
        "runner._step_workflow_instance",  # read from the record, its own already
        "_journal_runtime.replay_firing",  # read from the journal, its own already
    }
    reads = {
        "_action_runtime._try_fire_action",  # sealed again for the guard, and for the action
        "runner._step_control_loop",  # sealed again: going through it may change it
        "runner.execute_plan",  # the outputs, sealed again for the caller
        "runner._given_outputs",  # to the run's record, as JSON
        "runner._step_viewer",  # shown
        "_plan_outputs_runtime._materialize_outputs",  # paths
        "_agent_staging_runtime._dequeue_agent_inputs",  # to the prompt, as text
        "_step_external_runtime._step_external",  # to the command, as text
        "_step_streamblocks_runtime._step_streamblocks_instance",  # to the command, as text
        "_step_streamblocks_runtime._hand_on_network",  # dropped
        "_checkpoint_runtime.capture",  # as JSON
        "_checkpoint_runtime.restore",  # read from the checkpoint, its own already
    }
    found: set[str] = set()
    source = Path(wfpy.__file__).parent
    for path in source.glob("*.py"):
        if path.name.startswith(
            ("_sure", "_unread", "_agent_source", "rewrite", "types", "_port_types")
        ):
            continue  # they read `with` statements' items, or a type's, of no queue
        module = ast.parse(path.read_text(encoding="utf-8"))
        for function in ast.walk(module):
            if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for node in ast.walk(function):
                if _is_a_use_of_a_queue(node):
                    found.add(f"{path.stem}.{function.name}")
    queues_own = {f"runner.{name}" for name in ("publish", "dequeue", "give_back", "peek", "size")}
    queues_own |= {"runner.clear", "runner.try_dequeue", "runner.__init__"}
    assert found - queues_own == hands_on | reads


def _is_a_use_of_a_queue(node: ast.AST) -> bool:
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
        return node.func.attr in ("enqueue", "dequeue", "try_dequeue", "peek")
    if not isinstance(node, ast.Attribute) or node.attr != "items":
        return False
    return isinstance(node.value, ast.Name) and node.value.id in ("q", "queue", "self")
