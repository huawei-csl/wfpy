"""An `if_` and a `loop` are two nodes that fire as any other does.

An `if_` takes one condition, lets one value of each connection into the branch
it chooses, and gives on `result` what that branch gave, in the order of the
conditions. A `loop` takes one list and gives its items. Nothing is ever open,
nothing waits for a body to end, and what a run has left to do is on its queues.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import _constructs, run
from wfpy._graph_export import export_graph_json
from wfpy._port_value import PortIsNoValue
from wfpy._stop_runtime import the_process_is_the_run
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import ConnectionRefused, NoSuchPort
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = '''from __future__ import annotations

from wfpy import Port, action, agent, connect, guard, if_, loop, task, workflow


@task
class Over:
    """Whether a number is over 10."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[bool](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def compare(self, number: int) -> bool:
        return number > 10


@task
class Say:
    """What it is given, with its word before it."""

    word: str

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def say(self, value: object) -> object:
        return f"{self.word}{value}"


@task
class Slow:
    """What it is given, the later the smaller it is."""

    class Ports:
        In = Port[int](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def wait(self, value: int) -> object:
        import time

        time.sleep(0.02 / value)
        return f"slow{value}"


@task
class Count:
    """How many it was given, once there are `of` of them."""

    of: int

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    seen: int = 0

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, value: self.seen + 1 == self.of)
    def last(self, value: object) -> object:
        self.seen = 0
        return self.of

    @action(consumes={"In": 1})
    @guard(lambda self, value: self.seen + 1 < self.of)
    def count(self, value: object) -> None:
        self.seen += 1


@task
class Back:
    """A new number, or twice one that comes back."""

    class Ports:
        New = Port[int](direction="in")
        Again = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"New": 1}, produces={"Out": 1})
    def new(self, number: int) -> int:
        return number

    @action(consumes={"Again": 1}, produces={"Out": 1})
    def again(self, number: int) -> int:
        return number * 2


@task
class Plain:
    """What it is given, by an action that wfpy infers."""

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    def action(self, value: object) -> object:
        return value


@agent(transport="mock", prompt="Say it.", mock_outputs={"Out": "said"})
class Talk:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[str](direction="out")


@task
class First:
    """One, and then what it is given."""

    sent: bool = False

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self.sent)
    def first(self) -> int:
        self.sent = True
        return 1

    @action(consumes={"In": 1}, produces={"Out": 1})
    def then(self, number: int) -> int:
        return number


@task
class Once:
    """A source: its word, once."""

    word: str
    sent: bool = False

    class Ports:
        Out = Port[object](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self.sent)
    def send(self) -> object:
        self.sent = True
        return self.word


@task
class Sort:
    """A number over 10 on one port, any other on another, and which it was."""

    class Ports:
        In = Port[int](direction="in")
        Good = Port[int](direction="out")
        Bad = Port[int](direction="out")
        Is = Port[bool](direction="out")

    @action(consumes={"In": 1}, produces={"Good": 1, "Is": 1})
    @guard(lambda self, number: number > 10)
    def good(self, number: int) -> tuple[int, bool]:
        return number, True

    @action(consumes={"In": 1}, produces={"Bad": 1, "Is": 1})
    @guard(lambda self, number: number <= 10)
    def bad(self, number: int) -> tuple[int, bool]:
        return number, False


@task
class Keep:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def keep(self, number: int) -> int:
        return number


'''
DEF = (
    '@workflow(inputs={"Number": int}, outputs={"Result": object, "Other": object})\n'
    "def flow() -> None:\n"
)
#: Two branches of one `if_` for each number of a list, in the order they come.
NUMBERS = """
n = loop([30, 4, 50, 6])
o = Over()
connect(n.item, o.In)
c = if_(o.Out)
"""


def written(body: str, head: str = HEAD) -> str:
    lines = body.strip("\n").split("\n")
    return head + DEF + "".join(f"    {line}\n" if line else "\n" for line in lines)


def _file(tmp_path: Path, body: str, name: str = "wf") -> Path:
    path = tmp_path / f"{name}.py"
    path.write_text(written(body), encoding="utf-8")
    return path


def _flow(path: Path) -> Any:
    return _find_workflows(_load_module(str(path)))["flow"]


def _ran(path: Path, tmp_path: Path, **more: Any) -> dict[str, Any]:
    more.setdefault("max_workers", 1)
    out = run(_flow(path), out_dir=str(tmp_path / "out"), run_id="one", **more)
    return {port: values for port, values in out.items() if values}


def _trace(tmp_path: Path) -> dict[str, Any]:
    text = (tmp_path / "out" / "one" / "run.wf-queues.json").read_text()
    trace: dict[str, Any] = json.loads(text)
    return trace


# ── What a run gives ─────────────────────────────────────────────────────

GIVES: dict[str, tuple[str, dict[str, Any]]] = {
    "the-two-branches-rejoin": (
        NUMBERS
        + """
with c.then:
    t = Slow()
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
with c.else_:
    e = Say(word="else")
    connect(n.item, e.In)
    connect(e.Out, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["slow30", "else4", "slow50", "else6"]},
    ),
    "connected-after-the-with": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
with c.else_:
    e = Slow()
    connect(n.item, e.In)
connect(e.Out, c.from_else)
connect(t.Out, c.from_then)
connect(c.result, "Result")
""",
        {"Result": ["then30", "slow4", "then50", "slow6"]},
    ),
    "a-value-goes-past-a-branch": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["then30", 4, "then50", 6]},
    ),
    "one-branch-is-left-out": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
connect(c.result, "Result")
""",
        {"Result": ["then30", "then50"]},
    ),
    "a-branch-gives-two-places": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
    connect(t.Out, "Other")
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["then30", 4, "then50", 6], "Other": ["then30", "then50"]},
    ),
    "two-nodes-of-one-branch": (
        NUMBERS
        + """
with c.then:
    t, u = Slow(), Say(word="u")
    connect(n.item, t.In)
    connect(t.Out, u.In)
    connect(u.Out, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["uslow30", 4, "uslow50", 6]},
    ),
    "the-result-of-one-into-another": (
        NUMBERS
        + """
connect(n.item, c.from_then)
with c.else_:
    d = if_(o.Out)
    with d.else_:
        e = Say(word="both")
        connect(n.item, e.In)
        connect(e.Out, d.from_else)
    connect(d.result, c.from_else)
connect(c.result, "Result")
""",
        {"Result": [30, "both4", 50, "both6"]},
    ),
    "a-source-waits-until-its-branch-is-taken": (
        """
n = loop([4])
o = Over()
connect(n.item, o.In)
c = if_(o.Out)
with c.then:
    s = Once(word="s")
    connect(s.Out, "Result")
with c.else_:
    t = Once(word="t")
    connect(t.Out, "Other")
""",
        {"Other": ["t"]},
    ),
    "a-source-in-a-branch-that-is-never-taken": (
        """
c = if_(False)
with c.then:
    l = loop([1])
    with l:
        s = Once(word="s")
        connect(s.Out, "Result")
""",
        {},
    ),
    "a-source-in-the-body-of-a-loop-with-no-items": (
        """
l = loop([])
with l:
    s = Once(word="s")
    connect(s.Out, "Result")
""",
        {},
    ),
    "a-source-in-a-body-fires-as-it-does-anywhere": (
        """
l = loop([1, 2])
with l:
    s = Once(word="s")
    connect(s.Out, "Result")
""",
        {"Result": ["s"]},
    ),
    "a-branch-goes-back-until-it-is-over": (
        """
n = loop([2])
b = Back()
connect(n.item, b.New)
o = Over()
connect(b.Out, o.In)
c = if_(o.Out)
with c.else_:
    k = Keep()
    connect(b.Out, k.In)
    connect(k.Out, b.Again)
connect(b.Out, c.from_then)
connect(c.result, "Result")
""",
        {"Result": [16]},
    ),
    "a-loop-in-a-branch-gives-one-for-each": (
        NUMBERS
        + """
with c.then:
    l = loop([1, 2, 3])
    with l:
        t = Say(word="then")
        connect(l.item, t.In)
    k = Count(of=3)
    connect(t.Out, k.In)
    connect(k.Out, "Other")
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        # A condition that chooses `then`, whose `from_then` is not connected,
        # has no result.
        {"Result": [4, 6], "Other": [3, 3]},
    ),
    "a-written-condition": (
        """
n = loop([30, 4, 50, 6])
c = if_(0)
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
with c.else_:
    e = Slow()
    connect(n.item, e.In)
    connect(e.Out, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["slow30", "slow4", "slow50", "slow6"]},
    ),
    "a-body-gives-more-than-one": (
        # One value of the branch for each condition: the second waits for the
        # next condition of that branch, as in any select.
        NUMBERS
        + """
with c.then:
    connect(loop(["a", "b"]).item, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": ["a", 4, "b", 6]},
    ),
    "a-loop-gives-its-items-at-once": (
        """
l = loop([3, 1, 2])
with l:
    t = Slow()
    connect(l.item, t.In)
k = Count(of=3)
connect(t.Out, k.In)
connect(t.Out, "Other")
connect(k.Out, "Result")
""",
        {"Other": ["slow3", "slow1", "slow2"], "Result": [3]},
    ),
}


@pytest.mark.parametrize("workers", [1, 4])
@pytest.mark.parametrize("row", GIVES)
def test_what_a_run_gives(tmp_path: Path, row: str, workers: int) -> None:
    body, gives = GIVES[row]
    assert _ran(_file(tmp_path, body), tmp_path, max_workers=workers) == gives


@pytest.mark.parametrize("row", GIVES)
def test_a_drawing_says_no_fault_of_it(tmp_path: Path, row: str) -> None:
    file = _file(tmp_path, GIVES[row][0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        graph = export_graph_json(_build_workflow_graph(_flow(file)._wfpy_workflow))["graph"]
    sidecar = _sidecar(file)
    assert "errors" not in sidecar and "partial" not in sidecar
    drawn = {
        node["id"]: [(port["name"], port["direction"], port["type"]) for port in node["ports"]]
        for node in sidecar["nodes"]
        if node.get("ref") in ("if_", "loop")
    }
    assert drawn == {
        node["label"]: [(port["name"], port["direction"], port["type"]) for port in node["ports"]]
        for node in graph["nodes"]
        if node["kind"] in ("if", "loop")
    }
    for ports in drawn.values():
        assert [name for name, *_ in ports] in (
            ["cond", "from_then", "from_else", "result"],
            ["iter", "item"],
        )


# ── What waits ───────────────────────────────────────────────────────────


def test_a_connection_into_a_branch_is_one_and_says_where_it_waits(tmp_path: Path) -> None:
    """Three numbers and one condition: two wait at the `if_`."""
    body = """
n = loop([30, 4, 50])
one = loop([30])
o = Over()
connect(one.item, o.In)
c = if_(o.Out)
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, "Result")
"""
    assert _ran(_file(tmp_path, body), tmp_path) == {"Result": ["then30"]}
    trace = _trace(tmp_path)
    assert trace["leftovers"] == [{"queueId": "n.item-->t.In", "count": 2, "waitsAt": "c"}]
    queues = [entry["queueId"] for entry in trace["steps"][-1]["queueSizes"]]
    assert len(queues) == len(set(queues)) and not [q for q in queues if "@" in q]
    assert {"queueId": "n.item-->t.In", "size": 2}.items() <= next(
        entry for entry in trace["steps"][-1]["queueSizes"] if entry["queueId"] == "n.item-->t.In"
    ).items()


def test_a_token_into_a_branch_is_recorded_once_on_its_edge(tmp_path: Path) -> None:
    """As it is sent, and not again where the `if_` lets it through: in a run, and
    in one that replays it."""
    file = _file(tmp_path, GIVES["the-two-branches-rejoin"][0])
    _ran(file, tmp_path)

    def recorded(folder: Path) -> list[str]:
        return sorted(path.name for path in folder.rglob("edge-tokens/*.json"))

    first = recorded(tmp_path / "out" / "one")
    assert [name for name in first if "t.In" in name] == [
        f"n.item--_t.In__{n}.json" for n in range(4)
    ]
    assert not [name for name in first if "@" in name or name.startswith("c--_")]
    steps = _trace(tmp_path)["stepCount"]
    run(
        _flow(file),
        out_dir=str(tmp_path / "again"),
        run_id="two",
        max_workers=1,
        resume_from=str(tmp_path / "out" / "one"),
        at_step=steps,
    )
    assert recorded(tmp_path / "again" / "two") == first


#: Each body whose run ends with an `if_` that waits: what it gives, the entry
#: of the leftovers that says why, and the line of `wfpy run`, where it has one.
#: `HOLDS` is the cure of a line that says which port sent nothing.
HOLDS = (
    " For each condition, the if_ takes one value of every connection into its branches. Let {0} "
    "send one each time, or connect another port that does."
)
WAITS: dict[str, tuple[str, dict[str, Any], dict[str, Any], str | None]] = {
    "a-node-between-two-of-a-branch-made-outside": (
        NUMBERS
        + """
f = Say(word="f")
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
    connect(t.Out, f.In)
    u = Say(word="u")
    connect(f.Out, u.In)
connect(u.Out, "Result")
""",
        {},
        {"queueId": "o.Out-->c.cond", "count": 4, "waitsFor": ["f.Out-->u.In"]},
        'The if_ "c" still waits: no value came from f.Out for 4 conditions.'
        + HOLDS.format("f.Out"),
    ),
    "a-node-that-sends-to-one-side": (
        """
n = loop([30, 4, 50])
s = Sort()
connect(n.item, s.In)
c = if_(s.Is)
with c.then:
    t = Say(word="then")
    connect(s.Good, t.In)
    connect(t.Out, "Result")
with c.else_:
    e = Say(word="else")
    connect(s.Bad, e.In)
    connect(e.Out, "Other")
""",
        {"Result": ["then30"]},
        {"queueId": "s.Is-->c.cond", "count": 2, "waitsFor": ["s.Bad-->e.In"]},
        'The if_ "c" still waits: no value came from s.Bad for 2 conditions.'
        + HOLDS.format("s.Bad"),
    ),
    "its-result-into-its-own-branch": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
    z = Say(word="z")
    connect(c.result, z.In)
connect(z.Out, "Result")
""",
        {},
        {"queueId": "o.Out-->c.cond", "count": 4, "waitsFor": ["c.result-->z.In"]},
        'The if_ "c" still waits: no value came from c.result for 4 conditions.'
        + HOLDS.format("c.result"),
    ),
    "two-connections-of-two-ports": (
        NUMBERS
        + """
f = Say(word="f")
k = loop([1])
with c.then:
    t = Back()
    connect(k.item, t.New)
    connect(n.item, t.Again)
    u = Say(word="u")
    connect(t.Out, f.In)
    connect(f.Out, u.In)
with c.else_:
    e = Say(word="else")
    connect(f.Out, e.In)
""",
        {},
        {
            "queueId": "o.Out-->c.cond",
            "count": 4,
            "waitsFor": ["f.Out-->u.In", "f.Out-->e.In"],
        },
        'The if_ "c" still waits: no value came from f.Out for 4 conditions.'
        + HOLDS.format("f.Out"),
    ),
    "an-input-of-the-workflow-given-once": (
        NUMBERS
        + """
with c.then:
    t = Say(word="t")
    connect("Number", t.In)
connect(t.Out, "Result")
""",
        {"Result": ["t7"]},
        {"queueId": "o.Out-->c.cond", "count": 3, "waitsFor": ["WF.Number-->t.In"]},
        'The if_ "c" still waits: no value came from "Number" for 3 conditions.'
        + HOLDS.format('"Number"'),
    ),
    "a-branch-in-a-branch": (
        NUMBERS
        + """
f = Say(word="f")
with c.then:
    p = Over()
    connect(n.item, p.In)
    d = if_(p.Out)
    with d.then:
        t = Say(word="t")
        connect(n.item, t.In)
        connect(t.Out, f.In)
        u = Say(word="u")
        connect(f.Out, u.In)
connect(u.Out, "Result")
""",
        {},
        {"queueId": "o.Out-->c.cond", "count": 4, "waitsFor": ["f.Out-->u.In"]},
        'The if_ "c" still waits: no value came from f.Out for 4 conditions.'
        + HOLDS.format("f.Out"),
    ),
    "fewer-conditions-than-values": (
        """
n = loop([30, 4, 50])
one = loop([30])
o = Over()
connect(one.item, o.In)
c = if_(o.Out)
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    connect(t.Out, "Result")
""",
        {"Result": ["then30"]},
        {"queueId": "n.item-->t.In", "count": 2, "waitsAt": "c"},
        'The if_ "c" still waits: no condition came for 2 values of n.item. Each condition lets '
        "one value of a connection into a branch. Connect a port to c.cond that sends one "
        "condition for each value.",
    ),
    "a-branch-that-gives-nothing-for-a-condition": (
        NUMBERS
        + """
with c.then:
    t = Count(of=2)
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": [2, 4]},
        {"queueId": "c.cond-->c.result", "count": 2, "waitsAt": "c"},
        'The if_ "c" still waits: its then branch gave 1 value too few. Its next value '
        "is used in the place of the missing one, so the results may not match the conditions. "
        "Have each branch give one value for each condition.",
    ),
    "the-one-branch-that-gives-and-not-each-time": (
        NUMBERS
        + """
with c.then:
    t = Count(of=2)
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
connect(c.result, "Result")
""",
        {"Result": [2]},
        {"queueId": "c.cond-->c.result", "count": 1, "waitsAt": "c"},
        None,
    ),
    "a-branch-that-gives-two-for-a-condition": (
        NUMBERS
        + """
with c.then:
    i = loop([1, 2])
    connect(i.item, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
""",
        {"Result": [1, 4, 2, 6]},
        {"queueId": "i.item-->c.from_then", "count": 2},
        'The if_ "c" still waits: its then branch gave 2 values too many, so the results '
        "may not match the conditions. Have each branch give one value for each condition.",
    ),
    "the-last-value-of-a-feedback": (
        """
n = loop([30, 40])
c = if_(n.item)
first = First()
with c.then:
    t = Keep()
    connect(first.Out, t.In)
connect(t.Out, c.from_then)
connect(c.result, first.In)
connect(c.result, "Result")
""",
        {"Result": [1, 1]},
        {"queueId": "first.Out-->t.In", "count": 1, "waitsAt": "c"},
        None,
    ),
    "the-last-condition-of-a-feedback": (
        """
n = loop([30, 40])
c = if_()
first = First()
with c.then:
    t = Keep()
    connect(n.item, t.In)
connect(t.Out, c.from_then)
connect(c.result, first.In)
connect(first.Out, c.cond)
connect(c.result, "Result")
""",
        {"Result": [30, 40]},
        {"queueId": "first.Out-->c.cond", "count": 1, "waitsFor": ["n.item-->t.In"]},
        None,
    ),
}


def _wfpy_run(file: Path, *more: str) -> subprocess.CompletedProcess[str]:
    """`wfpy run` of a file, in a process of its own."""
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", "run", file.name, *more],
        capture_output=True,
        text=True,
        cwd=file.parent,
        timeout=120,
    )


@pytest.mark.parametrize("row", WAITS)
def test_an_if_that_still_waits_says_for_what(tmp_path: Path, row: str) -> None:
    """In the leftovers, and in one line below the outputs of `wfpy run`, its
    point in the first 65 characters, which an editor shows."""
    body, gives, entry, line = WAITS[row]
    given = {"Number": 7} if '"Number"' in body else None
    file = _file(tmp_path, body)
    with the_process_is_the_run() as process:
        out = _ran(file, tmp_path, inputs=given)
    assert out == gives
    assert [e for e in _trace(tmp_path)["leftovers"] if e["queueId"] == entry["queueId"]] == [entry]
    assert process.still_waiting == ([] if line is None else [line])
    done = _wfpy_run(file, "--out-dir", "cli", *(["-i", "Number=7"] if given else []))
    assert done.returncode == 0, done.stderr
    said = [one for one in done.stderr.splitlines() if "still wait" in one]
    assert said == process.still_waiting and "still wait" not in done.stdout


def test_an_if_of_a_nested_workflow_that_still_waits_says_which(tmp_path: Path) -> None:
    child = WAITS["a-node-between-two-of-a-branch-made-outside"][0].strip("\n").split("\n")
    nested = '@workflow(outputs={"Result": object})\ndef child() -> None:\n'
    nested += "".join(f"    {line}\n" for line in child)
    file = tmp_path / "wf.py"
    file.write_text(written('m = child()\nconnect(m.Result, "Result")', HEAD + nested + "\n\n"))
    with the_process_is_the_run() as process:
        assert _ran(file, tmp_path) == {}
    waits = [e for e in _trace(tmp_path)["leftovers"] if "waitsFor" in e]
    assert waits == [
        {
            "queueId": "m:o.Out-->c.cond",
            "count": 4,
            "instancePath": ["m"],
            "waitsFor": ["m:f.Out-->u.In"],
        }
    ]
    assert [line[: line.index(" For")] for line in process.still_waiting] == [
        'The if_ "c" in "m" still waits: no value came from f.Out for 4 conditions.'
    ]


@pytest.mark.parametrize(
    "number, rest",
    [
        (5, []),
        (6, ["1 more if_ still waits. The run's run.wf-queues.json names it under leftovers."]),
        (7, ["2 more if_ still wait. The run's run.wf-queues.json names them under leftovers."]),
    ],
)
def test_many_that_wait_are_said_by_their_number(
    tmp_path: Path, number: int, rest: list[str]
) -> None:
    """Five lines, and one for the rest."""
    lines = ["n = loop([30, 4])", "f = Say(word='f')"]
    for c in (f"c{n}" for n in range(number)):
        lines += [f"{c} = if_(n.item)", f"with {c}.then:", f"    t{c} = Say(word='t')"]
        lines += [f"    connect(f.Out, t{c}.In)"]
    file = _file(tmp_path, "\n".join(lines))
    done = _wfpy_run(file, "--out-dir", "cli")
    said = [line for line in done.stderr.splitlines() if "still wait" in line]
    assert [line[:12] for line in said[:5]] == [f'The if_ "c{n}"' for n in range(5)]
    assert said[5:] == rest
    if rest:  # no trace is written: nothing is said of a file that is not there
        done = _wfpy_run(file, "--out-dir", "bare", "--no-queue-trace")
        assert "still wait" in done.stderr and "run.wf-queues.json" not in done.stderr


def test_a_run_that_failed_says_what_its_condition_lacks(tmp_path: Path) -> None:
    """In its leftovers, which say what was on the queues as it ended; no line
    of a construct beside the error."""
    body = WAITS["a-node-between-two-of-a-branch-made-outside"][0]
    file = _file(
        tmp_path,
        body.replace('f = Say(word="f")', 'f = Say(word="f")\nx = Slow()\nconnect("Number", x.In)'),
    )
    with the_process_is_the_run() as process, pytest.raises(ZeroDivisionError):
        _ran(file, tmp_path, inputs={"Number": 0})
    entry = next(e for e in _trace(tmp_path)["leftovers"] if e["queueId"] == "o.Out-->c.cond")
    assert entry["waitsFor"] == ["f.Out-->u.In"]
    assert process.still_waiting == []


def test_a_written_choice_keeps_nothing_of_what_goes_into_the_other(tmp_path: Path) -> None:
    """Nothing waits for a branch that no condition can choose."""
    body = """
n = loop([1, 2, 3])
c = if_(False)
with c.then:
    t = Keep()
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
with c.else_:
    e = Keep()
    connect(n.item, e.In)
    connect(e.Out, c.from_else)
connect(c.result, "Result")
"""
    assert _ran(_file(tmp_path, body), tmp_path) == {"Result": [1, 2, 3]}
    trace = _trace(tmp_path)
    assert trace["leftovers"] == []
    assert all(q["size"] == 0 for q in trace["steps"][0]["queueSizes"] if "-->t.In" in q["queueId"])


def test_the_nodes_of_a_body_are_no_endless_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound on the steps of a run is for a graph that goes round for ever:
    a loop over a long list fires its body as often as the list is long."""
    monkeypatch.setattr("wfpy.runner.MAX_STEPS", 20)
    body = """
l = loop(list(range(30)))
with l:
    k = Keep()
    connect(l.item, k.In)
connect(k.Out, "Result")
"""
    assert _ran(_file(tmp_path, body), tmp_path) == {"Result": list(range(30))}


def test_each_firing_is_a_step_of_its_own(tmp_path: Path) -> None:
    body = GIVES["the-two-branches-rejoin"][0]
    _ran(_file(tmp_path, body), tmp_path)
    trace = _trace(tmp_path)
    steps = [(step["actorInstanceName"], step["actorKind"]) for step in trace["steps"]]
    assert steps.count(("n", "control-loop")) == 1
    # Four conditions, and four results.
    assert steps.count(("c", "control-if")) == 8
    assert steps.count(("t", "internal")) == steps.count(("e", "internal")) == 2
    assert trace["stepCount"] == len(steps) == 17
    lines = (tmp_path / "out" / "one" / "run.wf-journal.jsonl").read_text().splitlines()
    assert len(lines) == 1 + len(steps)


# ── What a run refuses ───────────────────────────────────────────────────


def _sidecar(path: Path) -> dict[str, Any]:
    args = {"workflow": "flow"}
    reply = _handle_request({"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": args})
    assert reply.status == "ok", reply.message
    graph: dict[str, Any] = (reply.diagnostic or {})["graph"]
    return graph


def _said_in_each_drawing(file: Path, name: str) -> list[list[dict[str, Any]]]:
    """What is said on the node `name`: in the runtime's drawing, in that of the
    file where it does not import, whose lines are the same, and in the
    sidecar's."""
    broken = file.with_name("broken") / file.name
    broken.parent.mkdir()
    text = file.read_text()
    broken.write_text(text.replace("from wfpy import", "import nowhere; from wfpy import", 1))
    ran = export_graph_json(_build_workflow_graph(_flow(file)._wfpy_workflow))
    unread = build_partial_graph(str(broken), "flow", ImportError("nowhere"), imports=False)
    said = [
        (node.get("meta") or {}).get("diagnostics") or []
        for drawn in (ran, unread)
        for node in drawn["graph"]["nodes"]
        if node["label"] == name
    ]
    [node] = [node for node in _sidecar(file)["nodes"] if node["id"] == name]
    return [*said, node.get("metadata", {}).get("diagnostics") or []]


TWO = """
n = loop([30, 4])
c = if_(True)
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
with c.else_:
    e = Say(word="e")
    connect(n.item, e.In)
"""

#: A body, its last line the one a run refuses, and the code and the words.
REFUSED: dict[str, tuple[str, str, str]] = {
    "the-out-of-an-if": (
        TWO + 'connect(c.out, "Result")',
        "control_out_removed",
        "c.out does not exist: an if_ does not say when its work has ended. See line {0} of "
        "wf.py. To use what the branches give, connect them to c.from_then and c.from_else, and "
        "read c.result.",
    ),
    "the-out-of-a-loop": (
        'l = loop([1])\ns = Say(word="s")\nconnect(l.out, s.In)',
        "control_out_removed",
        "l.out does not exist: a loop does not say when its work has ended. See line {0} of "
        "wf.py. To wait for the work, connect what the body gives to a node that counts the "
        "results.",
    ),
    "the-out-given-to-an-if": (
        "l = loop([1])\nc = if_(l.out)",
        "control_out_removed",
        "l.out does not exist: a loop does not say when its work has ended. See line {0} of "
        "wf.py. To wait for the work, connect what the body gives to a node that counts the "
        "results.",
    ),
    "into-the-out-of-a-loop": (
        'l = loop([1])\nwith l:\n    s = Say(word="s")\n    connect(s.Out, l.out)',
        "control_out_removed",
        "l.out does not exist: a loop does not say when its work has ended. See line {0} of "
        "wf.py. To wait for the work, connect what the body gives to a node that counts the "
        "results.",
    ),
    "the-two-branches-into-one-port": (
        TWO + 's = Say(word="s")\nconnect(t.Out, s.In)\nconnect(e.Out, s.In)',
        "second_producer",
        "e.Out cannot go into s.In: t.Out is already connected to it. See lines {-1} and {0} of "
        "wf.py. Only one connection can go into a port. They are in the two branches of c: "
        "connect t.Out to c.from_then, e.Out to c.from_else, and c.result to s.In.",
    ),
    "the-two-branches-into-one-output-the-else-first": (
        TWO + 'connect(e.Out, "Result")\nconnect(t.Out, "Result")',
        "second_producer",
        't.Out cannot go into "Result": e.Out is already connected to it. See lines {-1} and {0} '
        "of wf.py. Only one connection can go into a port. They are in the two branches of c: "
        'connect e.Out to c.from_else, t.Out to c.from_then, and c.result to "Result".',
    ),
    "a-branch-into-the-port-of-the-other": (
        TWO + "connect(e.Out, c.from_then)",
        "cross_scope_disallowed",
        "e.Out cannot go into c.from_then: e is in the else branch of c. See line {0} of wf.py. "
        "Connect it to c.from_else.",
    ),
    "the-then-branch-into-from-else": (
        TWO + "connect(t.Out, c.from_else)",
        "cross_scope_disallowed",
        "t.Out cannot go into c.from_else: t is in the then branch of c. See line {0} of wf.py. "
        "Connect it to c.from_then.",
    ),
    "a-branch-into-the-port-of-another-if": (
        TWO + "d = if_(True)\nconnect(t.Out, d.from_then)",
        "cross_scope_disallowed",
        "t.Out cannot go into d.from_then: t is in another if_ branch or loop. See line {0} of "
        "wf.py. It may not run each time d chooses. Connect it to a node outside that one, and the "
        "node to d.from_then.",
    ),
    "the-result-into-itself": (
        TWO + "connect(t.Out, c.result)",
        "invalid_target_direction",
        "c.result cannot take a value: it is an output of c. See line {0} of wf.py. Use c.cond, "
        "c.from_then or c.from_else.",
    ),
    "a-branch-for-the-port-of-what-it-gives": (
        TWO + "connect(n.item, c.then)",
        "port_not_found",
        "c.then is a branch, not a port. See line {0} of wf.py. Use c.from_then for what the "
        "branch gives, or connect to a node in the branch.",
    ),
    "the-else-branch-for-a-port": (
        TWO + "connect(t.Out, c.else_)",
        "port_not_found",
        "c.else_ is a branch, not a port. See line {0} of wf.py. Use c.from_else for what the "
        "branch gives, or connect to a node in the branch.",
    ),
    "a-branch-for-the-result": (
        TWO + 'connect(c.then, "Result")',
        "port_not_found",
        "c.then is a branch, not a port. See line {0} of wf.py. Connect what the branch gives to "
        "c.from_then, and use c.result.",
    ),
    "a-branch-given-to-a-loop": (
        TWO + "l = loop(c.else_)",
        "port_not_found",
        "c.else_ is a branch, not a port. See line {0} of wf.py. Connect what the branch gives "
        "to c.from_else, and use c.result.",
    ),
    "a-side-is-no-value": (
        TWO + "connect(c.from_then, t.In)",
        "invalid_source_direction",
        "c.from_then cannot give a value: it is an input of c. See line {0} of wf.py. Use "
        "c.result.",
    ),
    "two-into-one-side": (
        TWO + "connect(t.Out, c.from_then)\nconnect(n.item, c.from_then)",
        "second_producer",
        "n.item cannot go into c.from_then: t.Out is already connected to it. See lines {-1} and "
        "{0} of wf.py. Only one connection can go into a port. ",
    ),
}


def _said(row: str) -> tuple[str, str, str, int]:
    body, code, words = REFUSED[row]
    line = len(written(body).splitlines())
    return body, code, words.replace("{0}", str(line)).replace("{-1}", str(line - 1)), line


@pytest.mark.parametrize("row", REFUSED)
def test_a_run_and_each_drawing_refuse_it_in_one_text(tmp_path: Path, row: str) -> None:
    body, code, words, line = _said(row)
    file = _file(tmp_path, body)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ConnectionRefused) as refused:
            _ran(file, tmp_path)
        assert refused.value.code == code
        said = str(refused.value)
        assert words in said, said
        assert not (tmp_path / "out").exists()
        drawn = build_partial_graph(str(file), "flow", refused.value)
    assert [e["message"] for e in drawn["errors"]] == [said]
    assert drawn["errors"][0]["line"] == line
    sidecar = _sidecar(file)
    told = [(e["code"], e["message"], e["location"]["line"]) for e in sidecar["errors"]]
    assert told == [(code, said, line)] and sidecar["partial"] is True
    broken = tmp_path / "broken.py"
    head = HEAD.replace("from wfpy import", "import nowhere\nfrom wfpy import", 1)
    broken.write_text(written(body, head))
    unread = build_partial_graph(str(broken), "flow", ImportError("nowhere"), imports=False)
    of_it = [
        entry["message"]
        for node in unread["graph"]["nodes"]
        for entry in (node.get("meta") or {}).get("diagnostics") or []
        if entry["code"] == code
    ]
    if row == "the-two-branches-into-one-port":
        assert len(of_it) == 1 and "connect t.Out to c.from_then, e.Out to c.from_else" in of_it[0]
    # Every drawing has the edge, marked, and both its ends on a port.
    for document in (drawn["graph"], unread["graph"]):
        ports = {port["id"] for node in document["nodes"] for port in node["ports"]}
        assert all({edge["from"], edge["to"]} <= ports for edge in document["edges"])
        assert [edge for edge in document["edges"] if (edge.get("meta") or {}).get("isErrored")]
    ports = {port["id"] for node in sidecar["nodes"] for port in node["ports"]}
    for edge in sidecar["edges"]:
        assert {edge["from"]["portId"], edge["to"]["portId"]} <= ports
    # One that the construct does not have is marked, and no other port is.
    lacks = (
        {re.split(r"[. ]", said)[1]} if code in ("port_not_found", "control_out_removed") else set()
    )
    for document in (drawn["graph"], unread["graph"], sidecar):
        marked = [
            port for node in document["nodes"] for port in node["ports"] if port.get("isErrored")
        ]
        assert {port["name"] for port in marked} == lacks


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", [row for row in REFUSED if "-given-to-a" not in row])
def test_an_edit_refuses_it_in_that_text(tmp_path: Path, row: str, op: str) -> None:
    body, code, words, line = _said(row)
    lines = body.split("\n")
    source, target = lines[-1].strip()[len("connect(") : -1].split(", ")
    kept = [*lines[:-1], *(["    pass"] if lines[-2].endswith(":") else [])]
    file = _file(tmp_path, "\n".join(kept))
    before = file.read_bytes()
    args = {"workflow": "flow", "from_expr": source, "to_expr": target}
    reply = _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})
    assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", code), reply.message
    # An edit says no line of its own, which is not in the file.
    start, _, end = words.partition(f" See line {line} of wf.py.")
    if end:
        assert reply.message == start + end
    else:
        assert str(reply.message).startswith(words.partition(" See lines ")[0])
    assert file.read_bytes() == before


def test_an_edit_takes_the_out_of_an_older_workflow_away(tmp_path: Path) -> None:
    """It is how an editor mends a workflow written before."""
    file = _file(tmp_path, TWO + 'connect(c.out, "Result")')
    args = {"workflow": "flow", "from_expr": "c.out", "to_expr": '"Result"'}
    reply = _handle_request({"file": str(file), "op": "wfpy.deleteEdge", "args": args})
    assert reply.status == "ok", reply.message
    assert ".out" not in file.read_text() and "errors" not in _sidecar(file)


# ── A branch given for a port, and a name that is none ───────────────────

#: What a body has in its last line that an `if_` or a `loop` does not have, and
#: what a run says of it there; `{0}` is the line.
OF_AN_IF = "Use c.cond, c.from_then, c.from_else, c.result, or a branch: c.then or c.else_."
NO_SUCH: dict[str, tuple[str, str]] = {
    "the-side-of-a-branch-mistyped": (
        TWO + "connect(t.Out, c.from_the)",
        "c.from_the does not exist. See line {0} of wf.py. " + OF_AN_IF,
    ),
    "the-result-mistyped": (
        TWO + 'connect(c.results, "Result")',
        "c.results does not exist. See line {0} of wf.py. " + OF_AN_IF,
    ),
    "the-item-of-a-loop-mistyped": (
        TWO + 'connect(n.items, "Result")',
        "n.items does not exist. See line {0} of wf.py. Use n.iter or n.item.",
    ),
    "the-body-of-a-loop": (
        TWO + 'connect(n.body, "Result")',
        'n.body does not exist: a loop\'s body is written "with n:". See line {0} of wf.py. Use '
        "n.iter or n.item.",
    ),
    "given-to-an-if": (
        TWO + "d = if_(c.reslt)",
        "c.reslt does not exist. See line {0} of wf.py. " + OF_AN_IF,
    ),
}


@pytest.mark.parametrize("use", ["c.out == 3", "t.Out == c.out", "c.out >> t.In", "not n.out"])
def test_the_out_that_is_gone_is_said_so_where_it_is_used_as_a_value(
    tmp_path: Path, use: str
) -> None:
    """Not "Write connect(c.out, t.In)", which is refused too."""
    body = TWO + f"x = {use}"
    file = _file(tmp_path, body)
    with pytest.raises(PortIsNoValue) as refused:
        _ran(file, tmp_path)
    of = "n.out" if "n.out" in use else "c.out"
    line = len(written(body).splitlines())
    said = str(refused.value)
    assert said.startswith(f"{of} does not exist: ") and f"See line {line} of wf.py." in said
    [error] = _sidecar(file)["errors"]
    assert (error["message"], error["location"]["line"]) == (said, line)


@pytest.mark.parametrize("row", NO_SUCH)
def test_a_name_that_a_construct_does_not_have_is_said_in_plain_words(
    tmp_path: Path, row: str
) -> None:
    body, words = NO_SUCH[row]
    line = len(written(body).splitlines())
    words = words.format(line)
    file = _file(tmp_path, body)
    with pytest.raises(NoSuchPort) as refused:
        _ran(file, tmp_path)
    assert str(refused.value) == words and told_to_the_person(refused.value) == words
    drawing = json.dumps(build_partial_graph(str(file), "flow", refused.value))
    assert json.dumps(words)[1:-1] in drawing and "NoSuchPort" not in drawing
    told = [(e["code"], e["message"], e["location"]["line"]) for e in _sidecar(file)["errors"]]
    assert told == [("port_not_found", words, line)]
    last = body.split("\n")[-1]
    if not last.startswith("connect("):
        return
    source, target = last[len("connect(") : -1].split(", ")
    ends = {"workflow": "flow", "from_expr": source, "to_expr": target}
    edited = _file(tmp_path, body.rpartition("\n")[0], "edited")
    before = edited.read_bytes()
    for op in ("connect", "checkConnection"):
        reply = _handle_request({"file": str(edited), "op": f"wfpy.{op}", "args": ends})
        assert reply.status == "error" and edited.read_bytes() == before
        assert reply.message == words.replace(f" See line {line} of wf.py.", "")
    reply = _handle_request({"file": str(file), "op": "wfpy.deleteEdge", "args": ends})
    assert reply.status == "ok", reply.message
    assert last not in file.read_text()


def test_a_mistyped_branch_is_said_as_it_is_read(tmp_path: Path) -> None:
    """By `wfpy run`, with no traceback."""
    file = _file(tmp_path, TWO + "with c.thn:\n    x = Say(word='x')")
    done = _wfpy_run(file)
    line = len(file.read_text().splitlines()) - 1
    assert done.returncode == 1
    assert done.stderr.splitlines()[-1] == (
        f"Error: c.thn does not exist. See line {line} of wf.py. {OF_AN_IF}"
    )
    assert "Traceback" not in done.stderr


def test_a_construct_is_asked_for_a_name_as_any_object_is(tmp_path: Path) -> None:
    """By `hasattr` and `copy`, and for one that a line gave it, of which a
    drawing says nothing."""
    body = (
        TWO
        + """
assert not hasattr(c, "nothing") and not hasattr(n, "nothing")
assert getattr(c, "nothing", 3) == 3
assert [str(x) for x in (c, n, c.then)] == ["<an if_>", "<a loop>", "<the then branch of an if_>"]
assert str(c.else_) == "<the else branch of an if_>"
import copy
copy.copy(c)
assert not hasattr(type(c).__new__(type(c)), "_record")  # as `copy` makes one, empty
for x in (c, n):
    for name in ("_nothing", "__len__"):  # asked by Python or a library: no port mistyped
        try:
            getattr(x, name)
        except AttributeError as exc:
            assert (type(exc), str(exc).split("object ")[-1]) == (
                AttributeError, f"has no attribute {name!r}"
            )
        else:
            raise AssertionError(name)
c.mine = t.Out
connect(c.mine, "Result")
"""
    )
    file = _file(tmp_path, body)
    assert _ran(file, tmp_path) == {"Result": ["t30", "t4"]}
    assert not _sidecar(file).get("errors")


def test_a_name_that_another_file_gives_a_construct_is_no_error(tmp_path: Path) -> None:
    """A drawing says no error that a run does not raise."""
    (tmp_path / "marks.py").write_text("def mark(c, port):\n    c.mine = port\n")
    body = "from marks import mark\n" + TWO + 'mark(c, t.Out)\nconnect(c.mine, "Result")'
    file = _file(tmp_path, body)
    assert not _sidecar(file).get("errors")
    done = _wfpy_run(file, "--out-dir", "out")
    assert done.returncode == 0, done.stderr


# ── What an edit leaves ──────────────────────────────────────────────────

#: A body, an edit that leaves one that gives nothing or that a run refuses,
#: and what the edit says of it: the code, the words, and the connection.
LEAVES: dict[str, tuple[str, str, dict[str, Any], str, str, str]] = {
    "a-node-into-the-other-branch": (
        TWO + "connect(e.Out, c.from_else)",
        "moveNode",
        {"name": "e", "target_control": "c", "target_scope": "then"},
        "cross_scope_disallowed",
        "Moved, but now e.Out cannot go into c.from_else: e is in the then branch of c. See line "
        "{0} of wf.py. Connect it to c.from_then.",
        "e.Out-->c.from_else",
    ),
    "a-node-out-of-a-branch-into-another-if": (
        TWO + "d = if_(False)\nwith d.then:\n    pass\nz = Say(word='z')\nconnect(t.Out, z.In)",
        "moveNode",
        {"name": "z", "target_control": "d", "target_scope": "then"},
        "cross_scope_disallowed",
        "Moved, but now t.Out cannot go into z.In: t and z are in different if_ branches or "
        "loops. See line {0} of wf.py. One may run without the other. Connect each to a node "
        "outside both.",
        "t.Out-->z.In",
    ),
    "the-reader-of-the-result-into-a-branch": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
connect(t.Out, c.from_then)
z = Say(word="z")
connect(z.Out, "Result")
connect(c.result, z.In)""",
        "moveNode",
        {"name": "z", "target_control": "c", "target_scope": "then"},
        "waits_for_itself",
        "Moved, but now c waits for itself: c.result goes into a branch of c, and has no value "
        "until one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to z.In a port that does not wait for c.",
        "c.result-->z.In",
    ),
    "a-node-between-two-of-a-branch-out-of-it": (
        NUMBERS
        + """
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
    f = Say(word="f")
    u = Say(word="u")
connect(u.Out, "Result")
connect(t.Out, f.In)
connect(f.Out, u.In)""",
        "moveNode",
        {"name": "f", "target_control": "", "target_scope": "root"},
        "waits_for_itself",
        "Moved, but now c waits for itself: f.Out goes into a branch of c, and has no value until "
        "one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to u.In a port that does not wait for c.",
        "f.Out-->u.In",
    ),
    "a-plain-node-between-two-of-a-branch-out-of-it": (
        NUMBERS
        + """
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
    f = Plain()
    u = Say(word="u")
connect(u.Out, "Result")
connect(t.Out, f.In)
connect(f.Out, u.In)""",
        "moveNode",
        {"name": "f", "target_control": "", "target_scope": "root"},
        "waits_for_itself",
        "Moved, but now c waits for itself: f.Out goes into a branch of c, and has no value until "
        "one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to u.In a port that does not wait for c.",
        "f.Out-->u.In",
    ),
    "an-agent-between-two-of-a-branch-out-of-it": (
        NUMBERS
        + """
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
    f = Talk()
    u = Say(word="u")
connect(u.Out, "Result")
connect(t.Out, f.In)
connect(f.Out, u.In)""",
        "moveNode",
        {"name": "f", "target_control": "", "target_scope": "root"},
        "waits_for_itself",
        "Moved, but now c waits for itself: f.Out goes into a branch of c, and has no value until "
        "one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to u.In a port that does not wait for c.",
        "f.Out-->u.In",
    ),
    "two-nodes-wrapped-and-not-the-one-between": (
        """
n = loop([30, 4])
o = Over()
connect(n.item, o.In)
t = Say(word="t")
f = Say(word="f")
u = Say(word="u")
connect(n.item, t.In)
connect(u.Out, "Result")
connect(t.Out, f.In)
connect(f.Out, u.In)""",
        "wrapInIf",
        {"node_names": ["t", "u"], "condition_expr": "o.Out"},
        "waits_for_itself",
        "Wrapped, but now if_1 waits for itself: f.Out goes into a branch of if_1, and has no "
        "value until one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to u.In a port that does not wait for if_1.",
        "f.Out-->u.In",
    ),
    "the-node-of-the-condition-into-a-branch": (
        """
n = loop([30, 4])
c = if_()
with c.then:
    t = Say(word="t")
connect(n.item, t.In)
connect(t.Out, "Result")
o = Over()
connect(n.item, o.In)
connect(o.Out, c.cond)""",
        "moveNode",
        {"name": "o", "target_control": "c", "target_scope": "then"},
        "waits_for_itself",
        "Moved, but now c waits for itself: o.Out gives its conditions, and has no value until "
        "one branch has run. See line {0} of wf.py. So neither branch ever runs. Connect to "
        "c.cond a port that does not wait for c.",
        "o.Out-->c.cond",
    ),
    "the-connection-itself": (
        NUMBERS
        + """
with c.then:
    t = Say(word="then")
    connect(n.item, t.In)
    z = Say(word="z")
connect(t.Out, c.from_then)
connect(z.Out, "Result")""",
        "connect",
        {"from_expr": "c.result", "to_expr": "z.In"},
        "waits_for_itself",
        "Connected, but now c waits for itself: c.result goes into a branch of c, and has no "
        "value until one branch has run. See line {0} of wf.py. So neither branch ever runs. "
        "Connect to z.In a port that does not wait for c.",
        "c.result-->z.In",
    ),
}


@pytest.mark.parametrize("row", LEAVES)
def test_an_edit_says_what_it_leaves_broken(tmp_path: Path, row: str) -> None:
    """The body runs before the edit; after it a run refuses it in the words of
    the edit, or leaves the condition waiting for that very connection."""
    body, op, args, code, words, join = LEAVES[row]
    file = _file(tmp_path, body)
    _ran(file, tmp_path)
    assert not [e for e in _trace(tmp_path)["leftovers"] if "waitsFor" in e]
    reply = _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {**args, "workflow": "flow"}}
    )
    assert reply.status == "ok", reply.message
    source, _, target = join.partition("-->")
    text = file.read_text()
    line = text[: text.index(f"connect({source}, {target})")].count("\n") + 1
    warned = [w for w in (reply.diagnostic or {})["warnings"] if w["code"] == code]
    assert warned == [{"code": code, "message": words.format(line), "line": line}]
    if code == "waits_for_itself":
        said = words.format(line).partition("but now ")[2]
        for entries in _said_in_each_drawing(file, said.split()[0]):
            [entry] = entries
            assert (entry["severity"], entry["code"]) == ("warning", code)
            assert (entry["message"], entry["location"]["line"]) == (said, line)
        out = run(_flow(file), out_dir=str(tmp_path / "out"), run_id="two", max_workers=1)
        assert out["Result"] is None
        trace = json.loads((tmp_path / "out" / "two" / "run.wf-queues.json").read_text())
        waits = [e["waitsFor"] for e in trace["leftovers"] if "waitsFor" in e]
        assert waits == ([] if target.endswith(".cond") else [[join]])
        named = {step["actorInstanceName"]: step["actorKind"] for step in trace["steps"]}
        assert "control-if" not in named.values()
    else:
        with pytest.raises(ConnectionRefused) as refused:
            _flow(file)
            run(_flow(file), out_dir=str(tmp_path / "out"), run_id="two", max_workers=1)
        assert words.format(line).endswith(f"but now {refused.value}")


def test_a_connection_that_is_asked_for_says_what_it_would_leave(tmp_path: Path) -> None:
    """In the words of the one that is made, and the file is left as it is."""
    body, _op, args, code, words, _join = LEAVES["the-connection-itself"]
    file = _file(tmp_path, body)
    before = file.read_bytes()
    asked = {"file": str(file), "op": "wfpy.checkConnection", "args": {**args, "workflow": "flow"}}
    reply = _handle_request(asked)
    [warned] = (reply.diagnostic or {})["warnings"]
    start = words[: words.index(" See line")].replace(
        "Connected, but now", "Can be connected, but then"
    )
    assert (reply.status, warned["code"]) == ("ok", code)
    assert warned["message"].startswith(start) and file.read_bytes() == before


#: The nearest edits that leave a body that runs: a node outside that has a
#: value of its own first, one whose ports another connection feeds, a choice
#: written in the call, and a body that was broken before.
LEAVES_RIGHT: dict[str, tuple[str, str, dict[str, Any], dict[str, Any]]] = {
    "a-node-that-has-another-source": (
        """
n = loop([3])
o = Over()
b = Back()
connect(n.item, b.New)
connect(b.Out, o.In)
c = if_(o.Out)
with c.then:
    done = Say(word="done")
with c.else_:
    t = Keep()
connect(b.Out, done.In)
connect(t.Out, b.Again)
connect(done.Out, "Result")""",
        "connect",
        {"from_expr": "b.Out", "to_expr": "t.In"},
        {"Result": ["done12"]},
    ),
    "a-choice-written-in-the-call": (
        """
n = loop([30, 4])
c = if_(True)
with c.then:
    t = Say(word="then")
connect(n.item, t.In)
connect(t.Out, c.from_then)
z = Say(word="z")
connect(c.result, z.In)
connect(z.Out, "Result")""",
        "moveNode",
        {"name": "z", "target_control": "c", "target_scope": "then"},
        {"Result": ["zthen30", "zthen4"]},
    ),
    "a-node-that-gives-a-value-of-its-own-first": (
        """
n = loop([30, 40])
c = if_(n.item)
with c.then:
    t = Keep()
    first = First()
connect(t.Out, first.In)
connect(first.Out, t.In)
connect(t.Out, "Result")""",
        "moveNode",
        {"name": "first", "target_control": "", "target_scope": "root"},
        {"Result": [1, 1]},
    ),
}


@pytest.mark.parametrize("row", LEAVES_RIGHT)
def test_an_edit_says_nothing_of_a_body_that_runs(tmp_path: Path, row: str) -> None:
    body, op, args, gives = LEAVES_RIGHT[row]
    file = _file(tmp_path, body)
    reply = _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {**args, "workflow": "flow"}}
    )
    assert (reply.status, (reply.diagnostic or {}).get("warnings")) == ("ok", None), reply
    assert _ran(file, tmp_path) == gives


def test_an_edit_says_of_a_connection_that_waited_that_it_is_now_refused(tmp_path: Path) -> None:
    """One for which `c` waited for itself, and the edit puts its node in a branch
    of another `if_`: the run gave nothing, and is now refused."""
    body = (
        NUMBERS
        + """
with c.then:
    t = Say(word="t")
    connect(n.item, t.In)
    u = Say(word="u")
f = Say(word="f")
connect(t.Out, f.In)
connect(f.Out, u.In)"""
    )
    file = _file(tmp_path, body)
    args = {"workflow": "flow", "node_names": ["f"], "condition_expr": "True"}
    reply = _handle_request({"file": str(file), "op": "wfpy.wrapInIf", "args": args})
    warned = [w["message"] for w in (reply.diagnostic or {}).get("warnings") or []]
    refused = [e["message"] for e in _sidecar(file)["errors"]]
    assert [words.split(":")[0] for words in refused] == [
        "t.Out cannot go into f.In",
        "f.Out cannot go into u.In",
    ]
    assert warned == [f"Wrapped, but now {words}" for words in refused]


def test_an_edit_says_nothing_of_what_was_broken_before_it(tmp_path: Path) -> None:
    body = TWO + "connect(e.Out, c.from_then)\nz = Say(word='z')\nconnect(n.item, z.In)"
    file = _file(tmp_path, body)
    args = {"workflow": "flow", "name": "z", "target_control": "c", "target_scope": "then"}
    reply = _handle_request({"file": str(file), "op": "wfpy.moveNode", "args": args})
    assert (reply.status, (reply.diagnostic or {}).get("warnings")) == ("ok", None)


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize(
    "ends", [("t.Out", "c.from_then"), ("n.item", "c.from_else"), ("c.result", '"Result"')]
)
def test_an_edit_connects_each_of_the_new_ports(
    tmp_path: Path, ends: tuple[str, str], op: str
) -> None:
    file = _file(tmp_path, TWO)
    args = {"workflow": "flow", "from_expr": ends[0], "to_expr": ends[1]}
    reply = _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})
    assert reply.status == "ok", reply.message
    assert (f"connect({ends[0]}, {ends[1]})" in file.read_text()) == (op == "connect")


def test_a_result_that_no_branch_gives_to_is_said(tmp_path: Path) -> None:
    body = TWO + 'connect(c.result, "Result")'
    file = _file(tmp_path, body)
    line = len(written(body).splitlines())
    said = (
        "c.result gives nothing, since no branch is connected to it. Connect a port to "
        "c.from_then or c.from_else."
    )
    with pytest.warns(UserWarning) as caught:
        assert _ran(file, tmp_path) == {}
    assert [(str(w.message), w.lineno) for w in caught] == [(said, line)]
    for entries in _said_in_each_drawing(file, "c"):
        [entry] = entries
        assert (entry["severity"], entry["code"]) == ("warning", "no_branch")
        assert (entry["message"], entry["location"]["line"]) == (said, line)


# ── The items of a loop ──────────────────────────────────────────────────


@pytest.mark.parametrize("given", ["range(51)", "list(range(51))", "iter(range(50))"])
def test_a_list_is_taken_whole_whatever_its_length(
    tmp_path: Path, given: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bound is for what does not say its length."""
    monkeypatch.setattr(_constructs, "MOST_OF_AN_ITERATOR", 50)
    file = _file(tmp_path, f'l = loop({given})\nconnect(l.item, "Result")')
    assert _ran(file, tmp_path)["Result"] == list(range(51 if "iter" not in given else 50))


def test_an_iterator_with_no_end_is_refused(tmp_path: Path) -> None:
    head = HEAD.replace("from wfpy import", "import itertools\n\nfrom wfpy import", 1)
    file = tmp_path / "wf.py"
    file.write_text(written('l = loop(itertools.count())\nconnect(l.item, "Result")', head))
    with pytest.raises(TypeError) as refused:
        _ran(file, tmp_path)
    line = len(file.read_text().splitlines()) - 1
    assert str(refused.value) == (
        f"The loop l was given an iterator that gave more than 100000 items. See line {line} of "
        "wf.py. A loop takes its items at once, so wfpy cannot tell whether an iterator ends. "
        "Give it a list."
    )


# ── What the documents show ──────────────────────────────────────────────

NUMBER_TASKS = "\n\n".join(
    f"""
@task
class {name}:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[{gives}](direction="out")

    def action(self, number: int) -> {gives}:
        return {does}
"""
    for name, gives, does in (
        ("Big", "bool", "number > 10"),
        ("Halve", "int", "number // 2"),
        ("Double", "int", "number * 2"),
    )
)


def _block(document: str, holding: str) -> str:
    """The Python of *document* that holds *holding*, at the left margin."""
    text = (Path(__file__).resolve().parent.parent / document).read_text(encoding="utf-8")
    blocks = re.findall(r"^( *)```python\n(.*?)^\1```", text, re.S | re.M)
    [found] = [textwrap.dedent(block) for _margin, block in blocks if holding in block]
    return found


def test_the_readme_s_example_gives_what_it_says(tmp_path: Path) -> None:
    example = _block("README.md", "halve.Out, c.from_then")
    assert "# 30, 4 gives 15, 8" in example
    file = tmp_path / "wf.py"
    file.write_text(
        f"from wfpy import Port, connect, if_, loop, task, workflow\n\n{NUMBER_TASKS}\n\n{example}"
    )
    flow = _load_module(str(file)).fit
    for workers in (1, 4):
        given = run(flow, {"Numbers": [30, 4]}, out_dir=tmp_path / "out", max_workers=workers)
        assert given == {"Result": [15, 8]}


def test_the_concept_page_s_counting_node_waits_for_the_work(tmp_path: Path) -> None:
    file = tmp_path / "wf.py"
    file.write_text(
        "from wfpy import Port, action, connect, guard, loop, task, workflow\n\n"
        + NUMBER_TASKS
        + _block("docs/dataflow-concepts.md", "class AllDone")
        + """

@workflow(outputs={"Twice": int, "Done": int})
def both():
    l = loop([1, 2, 3, 4, 5, 6])
    with l:
        d = Double()
        connect(l.item, d.In)
    a = AllDone(of=3)
    connect(d.Out, a.In)
    connect(d.Out, "Twice")
    connect(a.Out, "Done")
"""
    )
    given = run(_load_module(str(file)).both, out_dir=tmp_path / "out")
    assert given == {"Twice": [2, 4, 6, 8, 10, 12], "Done": [3, 3]}


@pytest.mark.parametrize(("number", "gives"), [(30, 15), (4, 8)])
def test_the_concept_page_s_example_gives_what_it_says(
    tmp_path: Path, number: int, gives: int
) -> None:
    body = _block("docs/dataflow-concepts.md", "halve.Out, c.from_then")
    file = tmp_path / "wf.py"
    file.write_text(
        f"from wfpy import Port, connect, if_, task, workflow\n\n{NUMBER_TASKS}\n\n"
        '@workflow(inputs={"Number": int}, outputs={"Result": int})\ndef fit():\n'
        + textwrap.indent('big = Big()\nconnect("Number", big.In)\n' + body, "    ")
    )
    flow = _load_module(str(file)).fit
    assert run(flow, {"Number": number}, out_dir=tmp_path / "out") == {"Result": [gives]}
