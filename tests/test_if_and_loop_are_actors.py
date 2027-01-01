"""An `if_` and a `loop` are two nodes that fire as any other does.

An `if_` takes one condition, lets one value of each connection into the branch
it chooses, and gives on `result` what that branch gave, in the order of the
conditions. A `loop` takes one list and gives its items. Nothing is ever open,
nothing waits for a body to end, and what a run has left to do is on its queues.
"""

from __future__ import annotations

import json
import re
import textwrap
import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import _constructs, run
from wfpy._graph_export import export_graph_json
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import ConnectionRefused
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = '''from __future__ import annotations

from wfpy import Port, action, connect, guard, if_, loop, task, workflow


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


def test_a_condition_whose_branch_gives_nothing_says_so(tmp_path: Path) -> None:
    """The branch has a node that gives one value for three: the conditions whose
    result did not come are waiting, by the name of the `if_`."""
    body = (
        NUMBERS
        + """
with c.then:
    t = Count(of=2)
    connect(n.item, t.In)
    connect(t.Out, c.from_then)
connect(n.item, c.from_else)
connect(c.result, "Result")
"""
    )
    assert _ran(_file(tmp_path, body), tmp_path) == {"Result": [2, 4]}
    assert {"queueId": "c.cond-->c.result", "count": 2, "waitsAt": "c"} in _trace(tmp_path)[
        "leftovers"
    ]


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


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", [row for row in REFUSED if row != "the-out-given-to-an-if"])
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
    [node] = [node for node in _sidecar(file)["nodes"] if node["id"] == "c"]
    [entry] = node["metadata"]["diagnostics"]
    assert (entry["severity"], entry["code"], entry["message"]) == ("warning", "no_branch", said)
    assert entry["location"]["line"] == line and "isErrored" not in node["metadata"]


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
