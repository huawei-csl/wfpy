"""Nodes share nothing but queues: once a firing has sent a value, nothing its
node does later and nothing another consumer does changes what a consumer
reads. The value is copied as it is sent, and again for each task's code that
reads it (`wfpy._tokens`), so the token a failed firing gives back, a checkpoint
saves and the journal records is the one that was sent."""

from __future__ import annotations

import ast
import asyncio
import collections
import collections.abc
import copy
import dataclasses
import enum
import json
import os
import re
import subprocess
import sys
import tempfile
import threading
import traceback
import types
import weakref
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

import wfpy
import wfpy._tokens as tokens
from wfpy import (
    File,
    Port,
    action,
    connect,
    guard,
    if_,
    loop,
    run,
    task,
    workflow,
)
from wfpy._checkpoint_runtime import decode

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
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: int) -> int:
        return value


class Counted:
    """A value that counts the copies made of it."""

    made: list[int] = []

    def __init__(self, items: list[Any]) -> None:
        self.items = items

    def __deepcopy__(self, memo: dict[int, Any]) -> Counted:
        Counted.made.append(1)
        return Counted(copy.deepcopy(self.items, memo))


ASKED: list[Any] = []


def _waits_beside(ask: Callable[[Any, Any], Any], steps: int) -> Any:
    """A value that waits on a guard while another node fires *steps* times."""

    @task
    class Waits:
        class Ports:
            In = Port[object](direction="in")
            Out = Port[object](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        @guard(ask)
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


def test_a_guard_that_refuses_is_not_given_a_copy_at_each_step(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It is asked again each time any node fires. One copy is kept for it as
    long as the same token waits: with a picture a copy at each of those was
    most of a run."""
    monkeypatch.setattr(Counted, "made", [])
    monkeypatch.setattr(sys.modules[__name__], "ASKED", [])
    flow = _waits_beside(lambda self, value: ASKED.append(value.items) or False, 40)
    given = _run(flow, tmp_path, inputs={"In": Counted([1])}, queue_trace=False)
    assert given["Out"] is None and len(given["Ticks"]) == 40
    assert len(ASKED) > 40
    assert len(Counted.made) == 2, "one at the send, one for the guard"


def test_a_guards_change_to_its_kept_copy_never_fires_the_action(tmp_path: Path) -> None:
    """The fourth time it is asked on the copy it lengthened, it says yes:
    asked again on the token as it was sent, it says no."""
    flow = _waits_beside(lambda self, value: value.append(9) or len(value) > 4, 10)
    given = _run(flow, tmp_path, inputs={"In": [1]})
    assert given["Out"] is None and len(given["Ticks"]) == 10


def test_a_guard_that_emptied_its_kept_copy_is_asked_on_the_token(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """The second time, the copy it emptied makes it raise: it is asked again
    on the token as it was sent, so the firing it allows then is not lost, and
    no fault of the guard is said."""
    seen: list[int] = []

    def ask(self: Any, value: list[str]) -> bool:
        word = value.pop()
        seen.append(1)
        return word == "go" and len(seen) > 3

    given = _run(_waits_beside(ask, 10), tmp_path, inputs={"In": ["go"]})
    assert given["Out"] == [["go"]]
    assert "Guard" not in caplog.text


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
    as what the guard looked at too."""
    living: weakref.WeakSet[Any] = weakref.WeakSet()

    class Picture:
        def __init__(self) -> None:
            living.add(self)

        def __deepcopy__(self, memo: dict[int, Any]) -> Picture:
            return Picture()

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


@pytest.mark.parametrize(
    "value",
    [
        *(None, True, 5, 1.5, "text", b"bytes", range(3), object(), ...),
        *((1, "a", (2.5, None)), frozenset({1, 2}), Path("a"), Colour.RED),
        *(len, _items, Record, json, re.compile("a")),
    ],
    ids=lambda value: type(value).__name__,
)
def test_a_value_nothing_can_change_is_handed_on_as_it_is(value: Any) -> None:
    assert tokens.own(value) is value
    assert tokens.own([value])[0] is value


def test_a_class_says_by_its_own_copy_what_a_token_of_it_is() -> None:
    """``__deepcopy__`` is asked, and one that gives the value itself says
    that nothing can change it."""

    class Model:
        def __deepcopy__(self, memo: dict[int, Any]) -> Model:
            return self

    model = Model()
    assert tokens.own(model) is model
    assert tokens.own({"model": [model]})["model"][0] is model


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
        if path.name.startswith(("_sure", "_unread", "_agent_source", "rewrite", "types")):
            continue  # they read `with` statements' items, of no queue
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
