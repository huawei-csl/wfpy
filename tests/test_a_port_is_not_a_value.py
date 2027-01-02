"""A port used as the value it sends, in a workflow's body.

`if p.Out == "PASS":` compares the port: a body runs once, before any node
fires, so the condition would be `False` for the whole run, and `not p.Out` and
`p.Out and q.Out` constants too, without a word. A run refuses each at
its line, and both drawings and the edits say the same words. So is
`p.Out >> q.In`, which connects nothing, and `for x in p.Out:`, which was an
error of Python's that named no port, and that no drawing of the source said.
"""

from __future__ import annotations

import ast
import sys
import warnings
from pathlib import Path
from typing import Any

import libcst as cst
import pytest

from wfpy import run
from wfpy._port_value import CODE, SAME_CODE, PortIsNoValue
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _load_module
from wfpy.graph import WorkflowGraph
from wfpy.partial import build_partial_graph
from wfpy.rewrite import RewriteEngine
from wfpy.sidecar import _handle_request

HEAD = '''\
import collections
import collections.abc
import contextlib
import operator
from dataclasses import dataclass

import wfpy
from wfpy import Port, action, connect, task, workflow


@task
class Send:
    given: object

    class Ports:
        Out = Port[object](name="Sent", direction="out")
        Same = Out

    @action(consumes={}, produces={"Out": 1})
    def send(self) -> object:
        return {"Out": self.given}

    class Schedule:
        initial = "a"
        transitions = [("a", "send", "b")]


@task
class Named:
    """`node.Out` is the field, which hides the port."""

    Out: str = "x"

    class Ports:
        Out = Port[object](direction="out")

    @action(consumes={}, produces={})
    def send(self) -> None:
        return None

    class Schedule:
        initial = "a"
        transitions = [("a", "send", "b")]


@task
class Two:
    class Ports:
        In = Port[int](name="X", direction="in")
        Out = Port[int](name="X", direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: int) -> int:
        return value


@dataclass
class Pair:
    first: object


class Row(collections.abc.Sequence):
    def __init__(self, *items):
        self.items = items

    def __getitem__(self, at):
        return self.items[at]

    def __len__(self):
        return len(self.items)


@workflow(outputs={"Res": object})
def child(k: object = 0) -> None:
    s = Send(given=[1])
    connect(s.Out, "Res")


@workflow(inputs={"X": object}, outputs={"X": object})
def both() -> None:
    connect("X", "X")


def wired(port=None):
    if port:
        connect(port, "Seen")


def wired_well(port=None):
    if port is not None:
        connect(port, "Seen")


@workflow(outputs={"Seen": object})
def flow() -> None:
    p, q = Send(given="PASS"), Send(given=1)
    p2 = Send(given=2)
'''
FIRST = len(HEAD.splitlines()) + 1
NONE = 'To ask whether there is a port at all, write "is not None".'
ONE_PORT = "To ask whether both are the same port, compare their texts: str(a) == str(b)."
HOW = {
    "compared": "It cannot be compared here. Let a node compare the value and send the result.",
    "tested": "It is neither true nor false here. To choose by a value it sends, write a node "
    f"whose action has a guard. {NONE}",
    "compared with None": NONE,
    "compared with a port": "It cannot be compared here. Let a node compare the two values and "
    f"send the result. {ONE_PORT}",
    "computed with": "Nothing can be computed with it here. Let a node compute with the value and "
    "send the result.",
    "gone over": "It has nothing to go over here, since no node has sent a value yet. Let a node "
    "read the values: it fires as they come.",
}
#: The line of a `for x in (` whose port is on the next, as each Python says it.
OVER = 2 if sys.version_info >= (3, 12) else 1

#: What a body writes, the port it is said of, its use and its line in the
#: body; the node a drawing shows it on.
REFUSED: dict[str, tuple[str, str, Any, int, str]] = {
    "equal": ('if p.Out == "PASS":\n    pass', "p.Out", "compared", 1, "p"),
    "a-value-first": ('if "PASS" == p.Out:\n    pass', "p.Out", "compared", 1, "p"),
    "unequal": ("if p.Out != 3:\n    pass", "p.Out", "compared", 1, "p"),
    "less": ("if p.Out < 3:\n    pass", "p.Out", "compared", 1, "p"),
    "more-or-equal": ("if 3 >= p.Out:\n    pass", "p.Out", "compared", 1, "p"),
    "two-ports": ("if p.Out == q.Out:\n    pass", "p.Out", "compared with a port", 1, "p"),
    "one-port-twice": ("if p.Out == p.Out:\n    pass", "p.Out", "compared with a port", 1, "p"),
    "one-port-by-a-name": (
        "o = p.Out\nif o == o:\n    pass", "p.Out", "compared with a port", 2, "p",
    ),
    "two-ports-in-order": ("if p.Out < q.Out:\n    pass", "p.Out", "compared", 1, "p"),
    "a-list-of-ports": ("if p.Out in [q.Out]:\n    pass", "q.Out", "compared with a port", 1, "q"),
    "none-in-a-list": (
        "if p.Out in [None]:\n    pass", "p.Out", "compared with None", 1, "p",
    ),
    "none": ("if p.Out != None:\n    pass", "p.Out", "compared with None", 1, "p"),
    "none-first": ("if None == p.Out:\n    pass", "p.Out", "compared with None", 1, "p"),
    "none-by-a-name": ("o = None\nif p.Out == o:\n    pass", "p.Out", "compared with None", 2, "p"),
    "in-a-list": ('if p.Out in ["PASS", "OK"]:\n    pass', "p.Out", "compared", 1, "p"),
    "not-in": ('if p.Out not in ("PASS",):\n    pass', "p.Out", "compared", 1, "p"),
    "contains": ('if "A" in p.Out:\n    pass', "p.Out", "compared", 1, "p"),
    "not": ("if not p.Out:\n    pass", "p.Out", "tested", 1, "p"),
    "and": ("k = Send(given=p.Out and q.Out)", "p.Out", "tested", 1, "p"),
    "or": ("if p.Out or q.Out:\n    pass", "p.Out", "tested", 1, "p"),
    "bool": ("if bool(p.Out):\n    pass", "p.Out", "tested", 1, "p"),
    "a-choice": ("if 1 if p.Out else 2:\n    pass", "p.Out", "tested", 1, "p"),
    "plus": ("if p.Out + 1:\n    pass", "p.Out", "computed with", 1, "p"),
    "a-text-plus": ('if "a" + p.Out:\n    pass', "p.Out", "computed with", 1, "p"),
    "minus": ("if -p.Out:\n    pass", "p.Out", "computed with", 1, "p"),
    "remainder": ("if p.Out % 2 == 0:\n    pass", "p.Out", "computed with", 1, "p"),
    "bits": ("if p.Out & q.Out:\n    pass", "p.Out", "computed with", 1, "p"),
    "kept-by-a-name": ("o = p.Out\nn = o\nif n == 3:\n    pass", "p.Out", "compared", 3, "p"),
    "a-node-by-two-names": ("r = p2\nif r.Out == 3:\n    pass", "p2.Out", "compared", 2, "p2"),
    "another-attribute": ("if p.Same == 3:\n    pass", "p.Out", "compared", 1, "p"),
    "a-nested-workflow-s": ("k = child()\nif k.Res == 3:\n    pass", "k.Res", "compared", 2, "k"),
    "many-lines": ("if (\n    p.Out\n    == 3\n):\n    pass", "p.Out", "compared", 2, "p"),
    "an-if-statement": ("if p.Out:\n    pass", "p.Out", "tested", 1, "p"),
    "a-while": ("while p.Out:\n    pass", "p.Out", "tested", 1, "p"),
    "an-assert": ("assert p.Out", "p.Out", "tested", 1, "p"),
    "a-match": ('match p.Out:\n    case "PASS":\n        pass', "p.Out", "compared", 2, "p"),
    "a-match-of-two": (
        'match p.Out:\n    case "A" | "B":\n        pass', "p.Out", "compared", 2, "p",
    ),
    "a-for-s-head": ("for n in [p.Out == 3]:\n    pass", "p.Out", "compared", 1, "p"),
    "a-parameter": ("k = Send(given=[p.Out == 3])", "p.Out", "compared", 1, "p"),
    "a-for": ("for x in p.Out:\n    pass", "p.Out", "gone over", 1, "p"),
    "a-for-that-makes-a-node": (
        'for x in p.Out:\n    k = Send(given=x)\n    connect(k.Out, "Seen")',
        "p.Out", "gone over", 1, "p",
    ),
    "a-for-by-a-name": ("o = p.Out\nfor x in o:\n    pass", "p.Out", "gone over", 2, "p"),
    "a-for-of-two-lines": ("for x in (\n    p.Out):\n    pass", "p.Out", "gone over", OVER, "p"),
    "a-comprehension-over-it": ("x = [n for n in p.Out]", "p.Out", "gone over", 1, "p"),
    "one-of-two-lines": ("x = {n for n in\n    p.Out}", "p.Out", "gone over", OVER, "p"),
    "taken-apart": ("a, b = p.Out", "p.Out", "gone over", 1, "p"),
    "put-in-a-list": ("x = [\n    1, *p.Out]", "p.Out", "gone over", 1, "p"),
    "an-item": ("k = Send(given=p.Out[0])", "p.Out", "gone over", 1, "p"),
}  # fmt: skip


def _into(port: str) -> str:
    """What is said of ``port`` beside what is no port."""
    return f"To connect {port}, write connect({port}, b.In), where b.In is the port it goes into"


def _from(port: str) -> str:
    return f"To connect {port}, write connect(a.Out, {port}), where a.Out is the port it comes from"


#: How this Python writes an f-string.
ONE = ast.unparse(ast.parse('f"{1}"'))

#: `>>` and `<<`: the sign and what the refusal says to write, as `use`.
SHIFTS = {
    "a-shift": ("p.Out >> t.In", "p.Out", (">>", "connect(p.Out, t.In)"), 1, "p"),
    "a-shift-to-the-left": ("t.In << p.Out", "t.In", ("<<", "connect(p.Out, t.In)"), 1, "t"),
    "a-chain": ("p.Out >> t.In >> t.Out", "p.Out", (">>", "connect(p.Out, t.In)"), 1, "p"),
    "a-chain-from-the-right": (
        "p.Out >> (q.Out >> t.In)", "q.Out", (">>", "connect(q.Out, t.In)"), 1, "q",
    ),
    "into-the-workflow-s-own": (
        'p.Out >> "Seen"', "p.Out", (">>", 'connect(p.Out, "Seen")'), 1, "p",
    ),
    "from-the-workflow-s-own": (
        '"Go" >> t.In', "t.In", (">>", 'connect("Go", t.In)'), 1, "t",
    ),
    "the-workflow-s-own-to-the-left": (
        '"Seen" << p.Out', "p.Out", ("<<", 'connect(p.Out, "Seen")'), 1, "p",
    ),
    "a-name-of-the-workflow-s-own": (
        'o = "Seen"\np.Out >> o', "p.Out", (">>", "connect(p.Out, o)"), 2, "p",
    ),
    "the-wrong-way-round": ("t.In >> p.Out", "t.In", (">>", "connect(p.Out, t.In)"), 1, "t"),
    "the-wrong-way-to-the-left": (
        "p.Out << t.In", "p.Out", ("<<", "connect(p.Out, t.In)"), 1, "p",
    ),
    "the-workflow-s-own-the-wrong-way": (
        '"Seen" >> p.Out', "p.Out", (">>", 'connect(p.Out, "Seen")'), 1, "p",
    ),
    "two-of-one-side": ("p.Out >> q.Out", "p.Out", (">>", "connect(p.Out, q.Out)"), 1, "p"),
    "an-input-beside-a-node": ("t.In >> p", "t.In", (">>", _from("t.In")), 1, "t"),
    "a-port-of-either-name": (
        "w = both()\nw.X >> p.Out", "w.X", (">>", "connect(p.Out, w.X)"), 2, "w",
    ),
    "two-of-no-known-side": (
        "w = both()\nv = both()\nw.X >> v.X", "w.X", (">>", "connect(w.X, v.X)"), 3, "w",
    ),
    "a-made-up-text-to-the-left": (
        'f"{1}" >> t.In', "t.In", (">>", f"connect({ONE}, t.In)"), 1, "t",
    ),
    "a-shift-by-names": (
        "o = p.Out\nn = t.In\no >> n", "p.Out", (">>", "connect(p.Out, t.In)"), 3, "p",
    ),
    "a-node-for-its-port": ("p.Out >> t", "p.Out", (">>", _into("p.Out")), 1, "p"),
    "many-ports": ("p.Out >> [t.In]", "p.Out", (">>", _into("p.Out")), 1, "p"),
    "nothing-to-the-right": ("None >> t.In", "t.In", (">>", _from("t.In")), 1, "t"),
    "given-to-a-node": (
        "k = Send(given=p.Out >> t.In)", "p.Out", (">>", "connect(p.Out, t.In)"), 1, "p",
    ),
    "by-a-number": ("if p.Out >> 2:\n    pass", "p.Out", "computed with", 1, "p"),
    "by-a-negative-number": ("if p.Out >> -1:\n    pass", "p.Out", "computed with", 1, "p"),
    "by-a-number-of-a-name": ("n = -1\nif p.Out << n:\n    pass", "p.Out", "computed with", 2, "p"),
    "a-number-by-it": ("if 2 << p.Out:\n    pass", "p.Out", "computed with", 1, "p"),
}  # fmt: skip
REFUSED |= {
    form: (f"t = Two()\n{body}", port, use, line + 1, on)
    for form, (body, port, use, line, on) in SHIFTS.items()
}


def _said(port: str, use: str | tuple[str, str], line: int, file: str = "flow.py") -> str:
    if isinstance(use, tuple):
        sign, write = use
        see = f"See line {FIRST + line - 1} of {file}."
        write = write if write.startswith("To ") else f"Write {write}"
        return f'"{sign}" connects no ports. {see} {write}.'
    return (
        f"{port} is a port, not the value it sends. See line {FIRST + line - 1} of {file}. "
        f"{HOW[use]}"
    )


def _file(tmp_path: Path, body: str, head: str = HEAD) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(head + "".join(f"    {line}\n" for line in body.split("\n")))
    return path


def _runs(path: Path) -> dict[str, Any]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return run(_load_module(str(path)).flow, out_dir=str(path.parent / "out"))


def _refused(path: Path) -> PortIsNoValue:
    with pytest.raises(PortIsNoValue) as refused:
        _runs(path)
    return refused.value


def _shown(nodes: list[dict[str, Any]], meta: str, name: str) -> dict[str, list[str]]:
    """The nodes in error by their names, with what is said on each."""
    return {
        node[name]: [
            d["message"] for d in node[meta]["diagnostics"] if d["severity"] == "error"
        ]
        for node in nodes
        if (node.get(meta) or {}).get("isErrored")
    }  # fmt: skip


def _sidecar(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8")
    return RewriteEngine(str(path), cst.parse_module(text), text).export_workflow_graph(
        workflow="flow"
    )


def _errors(graph: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (e["message"], e["location"]["line"])
        for e in graph.get("errors") or []
        if e["severity"] == "error"
    ]


@pytest.mark.parametrize("form", REFUSED)
def test_a_port_used_as_a_value_is_refused_and_drawn_so(tmp_path: Path, form: str) -> None:
    body, port, use, line, on = REFUSED[form]
    path, said = _file(tmp_path, body), _said(port, use, line)
    refused = _refused(path)
    assert told_to_the_person(refused) == said
    assert not (tmp_path / "out").exists()

    # `wfpy plan --format graph --best-effort`, which replays the body.
    replayed = build_partial_graph(str(path), "flow", refused)
    assert [(e["message"], e["line"]) for e in replayed["errors"]][:1] == [(said, FIRST + line - 1)]
    shown = _shown(replayed["graph"]["nodes"], "meta", "label")
    if use != "computed with":
        # What a comparison gives is known not to matter: the rest is drawn.
        assert len(replayed["errors"]) == 1 and shown == {on: [said]}
    else:
        assert shown == {port.partition(".")[0]: [said]}
        assert not [e for e in replayed["errors"] if "unsupported operand" in e["message"]]

    # The sidecar's, read from the source.
    graph = _sidecar(path)
    assert _errors(graph) == [(said, FIRST + line - 1)]
    assert _shown(graph["nodes"], "metadata", "id") == {on: [said]}

    # And of a file that does not import.
    path.write_text(path.read_text().replace("import operator\n", "import nowhere\n", 1))
    drawn = build_partial_graph(str(path), "flow", ImportError("nowhere"), imports=False)
    assert said in [e["message"] for e in drawn["errors"]]
    assert _shown(drawn["graph"]["nodes"], "meta", "label") == {on: [said]}


def test_ports_joined_by_an_operator_have_no_edge_in_a_drawing(tmp_path: Path) -> None:
    """And what follows them is drawn, by the replay too."""
    body = (
        "t = Two()\np.Out >> t.In >> t.Out\n"
        "t.In << q.Out\np.Out >> t.In << 'Go'\n'Go' >> (q.Out >> t.In)\n"
        "'Go' << (q.Out >> t.In)\nk = Send(given=1)"
    )
    path = _file(tmp_path, body)
    said = [
        _said("p.Out", (">>", "connect(p.Out, t.In)"), 2),
        _said("t.In", ("<<", "connect(q.Out, t.In)"), 3),
        _said("p.Out", (">>", "connect(p.Out, t.In)"), 4),
        _said("q.Out", (">>", "connect(q.Out, t.In)"), 5),
        _said("q.Out", (">>", "connect(q.Out, t.In)"), 6),
    ]
    replayed = build_partial_graph(str(path), "flow", _refused(path))
    assert [e["message"] for e in replayed["errors"]] == said
    assert "k" in {node["label"] for node in replayed["graph"]["nodes"]}
    assert replayed["graph"]["edges"] == []
    graph = _sidecar(path)
    assert [message for message, _line in _errors(graph)] == said
    assert graph["edges"] == []


@pytest.mark.parametrize(
    "body",
    [
        "wired(p.Out >> t.In)",
        "k = Send(given=p.Out >> t.In)",
        "print((p.Out >> t.In).name)",
        "for x in p.Out >> t.In:\n    pass",
        'if True:\n    x = p.Out >> t.In\n    connect(x, "Seen")',
        'x = p.Out >> t.In\ny = [x][0]\nconnect(y, "Seen")',
        "x = p.Out == 3\nfor n in x:\n    pass",
        "x = p.Out >> t.In\nx += 1",
        "[a.Out == 3 for a in (p,)]",
        "[a.Out >> t.In for a in (p,)]",
        'd = {}\nd["a"] = p.Out >> t.In\nconnect(d["a"], "Seen")',
    ],
)  # fmt: skip
def test_a_drawing_says_no_error_of_the_answer_it_gave_for_a_run(tmp_path: Path, body: str) -> None:
    """A run stops at the operator, so what follows of it is no run's error."""
    path = _file(tmp_path, f"t = Two()\n{body}")
    refused = _refused(path)
    drawn = build_partial_graph(str(path), "flow", refused)
    assert [e["message"] for e in drawn["errors"]] == [str(refused)]
    said = {node["meta"].get("errorMessage") for node in drawn["graph"]["nodes"]}
    assert said == {None, str(refused)} and "_Nothing" not in str(drawn)


@pytest.mark.parametrize(
    "body, on",
    [("x = p.Out == 3\nif x:\n    pass\nx = q\nconnect(x, t.In)", "t"),
     ("x = p.Out == 3\nconnect(q, t.In)", "t"),
     ("if True:\n    k = Send(given=1)\n    wired(p.Out >> t.In)\n"
      "connect(k, t.In)", "t"),
     ("print([(p.Out >> t.In).name for q in (p, q)])\nconnect(q, t.In)", "t")],
)  # fmt: skip
def test_a_drawing_still_says_another_error_of_the_file(tmp_path: Path, body: str, on: str) -> None:
    """One that has nothing to do with the port, on its node: the next run's."""
    path = _file(tmp_path, f"t = Two()\n{body}")
    refused = _refused(path)
    drawn = build_partial_graph(str(path), "flow", refused)
    assert [e["message"] for e in drawn["errors"]] == [str(refused)]
    [(label, said)] = [
        (node["label"], node["meta"]["errorMessage"])
        for node in drawn["graph"]["nodes"]
        if node["meta"].get("errorMessage") not in (None, str(refused))
    ]
    assert label == on and "not one of its ports" in said


def test_a_drawing_gives_a_parameter_its_default(tmp_path: Path) -> None:
    """As a run does, so that the name is no error of the drawing's."""
    head = HEAD.replace("def flow() -> None:", 'def flow(dest: str = "Seen") -> None:')
    path = _file(tmp_path, "p.Out >> dest", head)
    refused = _refused(path)
    drawn = build_partial_graph(str(path), "flow", refused)
    assert [e["message"] for e in drawn["errors"]] == [str(refused)]
    assert str(refused) == _said("p.Out", (">>", "connect(p.Out, dest)"), 1)


#: What says nothing of the port's value, or only some runs come to.
LEFT = {
    "is-none": "if p.Out is None:\n    pass",
    "is-not-none": "if p.Out is not None:\n    pass",
    "one-object-by-its-names": "o = p.Out\nn = o\nif o is n:\n    pass",
    "the-last-of-an-and": "if 0 and p.Out:\n    pass",
    "not-called": "same = lambda: p.Out == 3",
    "its-text": 'print(f"{p.Out} {p.Out!r}", "%s" % p.Out)',
    "given-to-a-node": "k = Send(given=p.Out)",
    "given-to-a-nested-workflow": "k = child(k=p.Out)",
    "in-a-list": "ports = [p.Out, q.Out]\nfor port in ports:\n    pass",
    # What a helper that takes one port or many asks.
    "is-it-a-list": (
        "assert not isinstance(p.Out, collections.abc.Iterable)\n"
        "assert not hasattr(p.Out, '__iter__')"
    ),
    "connected": 'connect(p.Out, "Seen")',
    "a-helper-that-asks-for-none": "wired_well(p.Out)\nwired_well()",
    "a-field-of-the-name": 'n = Named()\nif n.Out == "x":\n    pass',
}


@pytest.mark.parametrize("form", LEFT)
def test_what_asks_nothing_of_the_value_is_left(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, LEFT[form])
    _runs(path)
    graph = _sidecar(path)
    assert _errors(graph) == [] and SAME_CODE not in str(graph)


#: What runs, and has one answer for every value: a drawing warns of it, since
#: Python asks nothing of the port.
SAME = {
    "is-true": ("if p.Out is True:\n    pass", "is", None),
    "is-not-true": ("if p.Out is not True:\n    pass", "is not", None),
    "is-false": ("o = p.Out\nif o is False:\n    pass", "is", None),
    "true-is": ("if True is p.Out:\n    pass", "is", None),
    "in-an-and": ("if 0 and p.Out is True:\n    pass", "is", None),
    "in-a-block": ("c = Send(given=1)\nif 1:\n    c = [p.Out is True]", "is", None),
    "a-case": ("match p.Out:\n    case True:\n        pass", "is", None),
    "is-the-port": ("if p.Out is q.Out:\n    pass", "is", "q.Out"),
    "is-itself": ("if p.Out is not p.Out:\n    pass", "is not", "p.Out"),
}


@pytest.mark.parametrize("form", SAME)
def test_a_port_that_is_a_value_is_warned_of_in_the_drawings(tmp_path: Path, form: str) -> None:
    body, word, other = SAME[form]
    path = _file(tmp_path, body)
    _runs(path)
    line = next(n for n, text in enumerate(body.split("\n")) if " is " in text or "case" in text)
    see = f"See line {FIRST + line} of flow.py."
    answer = "false" if word == "is" else "true"
    said = (
        f"'p.Out {word} {other}' is always {answer}, for one port too. {see} {ONE_PORT}"
        if other
        else f'p.Out is a port, not the value it sends. {see} "{word}" is {answer} here for every '
        "value it sends. Let a node compare the value and send the result."
    )

    def warned(nodes: list[dict[str, Any]], meta: str, name: str) -> dict[str, list[str]]:
        found = {
            node[name]: [
                d["message"]
                for d in (node.get(meta) or {}).get("diagnostics", [])
                if (d["code"], d["severity"]) == (SAME_CODE, "warning")
            ]
            for node in nodes
        }
        return {name: messages for name, messages in found.items() if messages}

    graph = _sidecar(path)
    assert _errors(graph) == []
    assert warned(graph["nodes"], "metadata", "id") == {"p": [said]}
    path.write_text(path.read_text().replace("import operator\n", "import nowhere\n", 1))
    drawn = build_partial_graph(str(path), "flow", ImportError("nowhere"), imports=False)
    assert warned(drawn["graph"]["nodes"], "meta", "label") == {"p": [said]}


def test_the_texts_of_ports_tell_them_apart(tmp_path: Path) -> None:
    """What the messages say to write: in a body, for a node's port and a
    nested workflow's, and of two ports of one name."""
    path = _file(
        tmp_path,
        "k, j = child(), child()\n"
        "t, u = Two(), Two()\n"
        "ports = [p.Out, q.Out, k.Res, j.Res, t.In, t.Out, u.In, u.Out]\n"
        "assert len({str(port) for port in ports}) == len(ports)\n"
        "assert str(p.Out) == str(p.Out) and str(k.Res) == str(k.Res)\n"
        "seen = []\n"
        "for port in (p.Out, q.Out, p.Out):\n"
        "    if str(port) not in [str(one) for one in seen]:\n"
        "        seen.append(port)\n"
        "assert len(seen) == 2",
    )
    _runs(path)


#: Refused by a run, and not said by a drawing of the source, which does not
#: know that a run comes to it.
UNREAD = {
    "a-helper": ("wired(p.Out)", "p.Out", "tested", None),
    "a-function-of-python": ("operator.eq(p.Out, 3)", "p.Out", "compared", 1),
    "a-comprehension": ("[n for n in (1, 2) if p.Out]", "p.Out", "tested", 1),
    # The body's name for the node, on each Python.
    "a-name-of-a-comprehension": ("[x.Out == 3 for x in [p]]", "p.Out", "compared", 1),
    "a-name-of-a-generator": ("list(x.Out == 3 for x in [p])", "p.Out", "compared", 1),
    "a-block": ("if True:\n    p.Out == 3", "p.Out", "compared", 2),
    "a-for-in-a-block": ("if True:\n    for x in p.Out:\n        pass", "p.Out", "gone over", 2),
    "a-list-by-a-function": ("list(p.Out)", "p.Out", "gone over", 1),
    "a-with-s-head": (
        "with contextlib.nullcontext(p.Out == 3):\n    pass", "p.Out", "compared", 1,
    ),
    "a-name-bound-twice": ("p = Send(given=1)\np.Out == 3", "p.Out", "compared", 2),
    "an-underscore": ("_n = Send(given=1)\n_n.Out == 3", "_n.Out", "compared", 2),
    "a-library-in-between": (
        "import functools\nfunctools.reduce(operator.eq, [p.Out, 3])", "p.Out", "compared", 2,
    ),
    "a-library-s-frame": (
        "\ncollections.UserList([p.Out]).index(3)", "p.Out", "compared", 2,
    ),
    "a-frozen-library-s-frame": ("\n3 in Row(p.Out)", "p.Out", "compared", 2),
    "a-generated-method": ("\nPair(p.Out) == Pair(3)", "p.Out", "compared", 2),
    "the-index-of-a-port": ("[q.Out].index(p.Out)", "q.Out", "compared with a port", 1),
    "a-shift-by-a-function": (
        "operator.rshift(p.Out, q.Out)", "p.Out", (">>", "connect(p.Out, q.Out)"), 1,
    ),
    "a-shift-in-a-block": (
        "for x in [q]:\n    p.Out >> x.Out", "p.Out", (">>", "connect(p.Out, q.Out)"), 2,
    ),
    "a-name-of-a-helper": (
        "def wire(port, dest='Seen'):\n    port >> dest\nwire(p.Out)",
        "p.Out", (">>", 'connect(p.Out, "Seen")'), 2,
    ),
    "beside-another-of-its-line": (
        "[operator.rshift(p.Out, 'Seen'), lambda: q.Out >> 'No']",
        "p.Out", (">>", 'connect(p.Out, "Seen")'), 1,
    ),
    "in-place-beside-another": (
        "for d in ['Seen']:\n    o = p.Out; o >>= d; q.Out >> 'No'",
        "p.Out", (">>", "connect(p.Out, d)"), 2,
    ),
    "a-name-of-a-loop": (
        "for dest in ['Seen']:\n    p.Out >> dest", "p.Out", (">>", "connect(p.Out, dest)"), 2,
    ),
    "two-on-one-line": (
        "for d, e in [('Seen', 'No')]:\n    x = [p.Out >> d, q.Out >> e]",
        "p.Out", (">>", "connect(p.Out, d)"), 2,
    ),
    "a-text-by-a-function": (
        "def other():\n    q.Out >> 'No'\noperator.rshift(p.Out, 'Seen')",
        "p.Out", (">>", 'connect(p.Out, "Seen")'), 3,
    ),
    "a-shift-in-place": ("o = p.Out\no >>= q.Out", "p.Out", (">>", "connect(p.Out, q.Out)"), 2),
    "a-node-shifted": ("p >> q.Out", "q.Out", (">>", _into("q.Out")), 1),
    "a-node-of-two-names": ("_n = Send(given=1)\nn = _n\nn.Out == 3", "n.Out", "compared", 3),
}  # fmt: skip


@pytest.mark.parametrize("form", UNREAD)
def test_a_use_only_a_run_can_say_is_refused_by_the_run(tmp_path: Path, form: str) -> None:
    body, port, use, line = UNREAD[form]
    path = _file(tmp_path, body)
    # A helper's own line, which is what to change.
    at = line or HEAD.splitlines().index("    if port:") + 1 - FIRST + 1
    assert str(_refused(path)) == _said(port, use, at)
    assert _errors(_sidecar(path)) == []


@pytest.mark.parametrize(
    "body",
    [
        "p, q = 1, 2\nif q == 2:\n    pass",
        "def bool(x): return x\nbool(p.Out)",
        "import contextlib\nwith contextlib.suppress(TypeError):\n    p.Out == 3",
        "if q:\n    return\np.Out == 3",
        "p.Out = 5\nif p.Out == 5:\n    pass",
        "r = p2\nr.Out = 5\nif p2.Out == 5:\n    pass",
        "k = child()\nk.Res = 5\nif k.Res == 5:\n    pass",
        "setattr(p, 'Out', 5)\nif p.Out == 5:\n    pass",
        "p.__dict__['Out'] = 5\nif p.Out == 5:\n    pass",
        "vars(p).update(Out=5)\nif p.Out == 5:\n    pass",
        "others.fill([p])\nif p.Out == 5:\n    pass",
        "r = p2\nothers.fill([r])\nif p2.Out == 5:\n    pass",
        "o = p.Out\nif o in [o]:\n    pass",
        "o = p.Out\nn = o\nif o in (n, 3):\n    pass",
        "p.Out in []",
        "none = [None][:0]\np.Out in [*none]",
        "Two = others.Sets\nr = Two(given=5)\nif r.Out == 5:\n    pass",
    ],
    ids=[
        "no-port",
        "a-bool-of-its-own",
        "an-error-taken",
        "after-a-return",
        "an-attribute-written",
        "one-written-by-another-name",
        "a-nested-workflow-s-written",
        "one-written-by-setattr",
        "one-written-in-the-dict",
        "one-written-by-vars",
        "one-written-in-another-file",
        "one-of-another-name-written-in-another-file",
        "one-object",
        "one-object-of-two-names",
        "in-an-empty-list",
        "in-what-a-list-spreads",
        "a-class-the-body-names",
    ],
)
def test_a_drawing_says_only_what_a_run_does(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str
) -> None:
    path = _file(tmp_path, body, _with_others(tmp_path, monkeypatch))
    _runs(path)
    assert _errors(_sidecar(path)) == []


#: What the file `others` has: classes, and what writes a node's attribute.
OTHERS = """
from wfpy import Port, action, task


def fill(nodes):
    for node in nodes:
        setattr(node, "Out", 5)


def fill_one(node):
    fill([node])


@task
class Sets:
    given: object

    class Ports:
        Out = Port[object](direction="out")
        Alt = Port[object](direction="out")

    def __init__(self, given=None):
        self.Out = given

    @action(consumes={}, produces={})
    def send(self) -> None:
        return None

    class Schedule:
        initial = "a"
        transitions = [("a", "send", "b")]
"""


def _with_others(folder: Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """The head of a file beside `others`, which it imports."""
    (folder / "others.py").write_text(OTHERS)
    monkeypatch.syspath_prepend(str(folder))
    monkeypatch.delitem(sys.modules, "others", raising=False)
    return HEAD.replace("import wfpy\n", "import others\nimport wfpy\n", 1)


#: A task's class whose `s.Out` is 5, not its port.
HIDES = {
    "a-field": "class Own:\n    Out: int = 5",
    "an-init": "class Own:\n    def __init__(self):\n        self.Out = 5",
    "an-init-that-hands-it-on": (
        "class Own:\n    def __init__(self):\n        others.fill_one(self)"
    ),
    "a-method-that-sets-it": (
        "class Own:\n    def __init__(self):\n        self.later()\n\n"
        "    def later(self):\n        setattr(self, 'Out', 5)"
    ),
    "a-method-that-says-no-name": (
        "class Own:\n    def __init__(self):\n        self.later()\n\n"
        "    def later(self):\n        vars(self).update(Out=5)"
    ),
    "an-init-s-method": (
        "class Own:\n    def __init__(self):\n        self.later()\n\n"
        "    def later(self):\n        self.Out = 5"
    ),
    "a-base": (
        "class Base:\n    def __getattribute__(self, name):\n"
        "        return 5 if name == 'Out' else object.__getattribute__(self, name)\n\n\n"
        "@task\nclass Own(Base):"
    ),
    "a-base-not-read": "class Own(others.Far):",
    "a-base-of-another-file": "class Own(Mixin):",
    "an-init-of-another-file": (
        "class Own(Writes):\n    def __init__(self):\n        super().__init__()"
    ),
}


@pytest.mark.parametrize("form", HIDES)
def test_an_attribute_that_hides_the_port_is_no_port(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    head = _with_others(tmp_path, monkeypatch)
    (tmp_path / "others.py").write_text(
        OTHERS + "\n\nclass Far:\n    Out = 5\n\n\nclass Mixin:\n    Out = 5\n"
        "\n\nclass Writes:\n    def __init__(self):\n        self.Out = 5\n"
    )
    written = HIDES[form] if "@task" in HIDES[form] else f"@task\n{HIDES[form]}"
    own = (
        f"from others import Mixin, Writes\n\n\n{written}\n\n"
        '    class Ports:\n        Out = Port[object](direction="out")\n\n'
        "    @action(consumes={}, produces={})\n    def send(self) -> None:\n"
        '        return None\n\n    class Schedule:\n        initial = "a"\n'
        '        transitions = [("a", "send", "b")]\n\n\n'
    )
    head = head.replace('@workflow(outputs={"Res"', own + '@workflow(outputs={"Res"', 1)
    path = _file(tmp_path, "s = Own()\nassert s.Out == 5", head)
    _runs(path)
    assert _errors(_sidecar(path)) == []


def test_a_bool_of_the_module_is_not_python_s(tmp_path: Path) -> None:
    head = HEAD.replace("@task\n", "def bool(x):\n    return x\n\n\n@task\n", 1)
    path = _file(tmp_path, "c = Send(given=bool(p.Out))\nk = Send(given=1)", head)
    _runs(path)
    assert _errors(_sidecar(path)) == []
    args = {"workflow": "flow", "entity": "k", "parameterName": "given", "newValue": "bool(q.Out)"}
    reply = _handle_request({"file": str(path), "op": "wfpy.updateNodeParameter", "args": args})
    assert reply.status == "ok", reply.message


def test_the_line_said_of_a_package_s_code_is_the_body_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A person cannot change the package; a helper of their own they can."""
    packages = tmp_path / "lib" / "site-packages"
    packages.mkdir(parents=True)
    (packages / "asks_ports.py").write_text("def same(a, b):\n    return a == b\n")
    monkeypatch.syspath_prepend(str(packages))
    path = _file(tmp_path, "import asks_ports\nasks_ports.same(p.Out, 3)")
    assert str(_refused(path)) == _said("p.Out", "compared", 2)


def test_a_use_in_another_file_is_shown_on_the_port_s_node(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its line there is the number of a line here that makes another node."""
    head = _with_others(tmp_path, monkeypatch)
    lines = len(head.splitlines())
    (tmp_path / "others.py").write_text("def ask(port):" + "\n" * lines + "    return port == 3\n")
    path = _file(tmp_path, "k = Send(given=1)\nothers.ask(p.Out)", head)
    refused = _refused(path)
    assert refused.line == lines + 1
    drawn = build_partial_graph(str(path), "flow", refused)
    assert _shown(drawn["graph"]["nodes"], "meta", "label") == {"p": [str(refused)]}


def test_every_use_is_drawn_with_the_node_of_its_statement(tmp_path: Path) -> None:
    nodes = ", ".join(f"n{n}" for n in range(12))
    made = f"{nodes} = (Send(given=n) for n in range(12))"
    body = "\n".join([made, *(f"n{n}.Out == {n}" for n in range(12))])
    path = _file(tmp_path, body)
    drawn = build_partial_graph(str(path), "flow", _refused(path))
    shown = _shown(drawn["graph"]["nodes"], "meta", "label")
    assert shown == {f"n{n}": [_said(f"n{n}.Out", "compared", n + 2)] for n in range(12)}


def test_what_a_drawing_reads_does_not_grow_with_what_is_compared(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The body is walked once for all its names, and an edit draws the
    workflow only for a value that may use a port."""
    walked: list[ast.AST] = []
    walk = ast.walk

    def counted(node: ast.AST) -> Any:
        if getattr(node, "name", "") == "flow":
            walked.append(node)
        return walk(node)

    def walks(value: str) -> int:
        lines = [f"n{n} = Send(given={value.format(n=n)})" for n in range(20)]
        path = _file(tmp_path, "\n".join(["base = 3", *lines]))
        walked.clear()
        _sidecar(path)
        return len(walked)

    monkeypatch.setattr(ast, "walk", counted)
    plain = walks("{n}")
    asks = "[base == {n}, not base, base < 2, base + {n}, base and 1, base in [{n}], p.Out is None]"
    assert walks(asks) <= plain + 3

    drawn: list[str] = []
    draw = RewriteEngine.export_workflow_graph
    monkeypatch.setattr(
        RewriteEngine,
        "export_workflow_graph",
        lambda self, **named: drawn.append("") or draw(self, **named),
    )
    path = _file(tmp_path, "base = 3\nk = Send(given=1)")
    said = {}
    for value in ("5", "[5]", "[base + 1, not base]", "[p.Out]", "p.Out is None"):
        args = {"workflow": "flow", "entity": "k", "parameterName": "given", "newValue": value}
        drawn.clear()
        reply = _handle_request({"file": str(path), "op": "wfpy.updateNodeParameter", "args": args})
        assert reply.status == "ok", reply.message
        said[value] = len(drawn)
    assert len(set(said.values())) == 1, said


def test_a_loop_of_the_body_that_never_ends_is_drawn(tmp_path: Path) -> None:
    path = _file(tmp_path, "while p.Out:\n    pass\nk = Send(given=1)\nk.Out == 1")
    drawn = build_partial_graph(str(path), "flow", _refused(path))
    assert [e["message"] for e in drawn["errors"]] == [
        _said("p.Out", "tested", 1),
        _said("k.Out", "compared", 4),
    ]


def test_a_port_is_what_it_was_outside_a_body() -> None:
    """A test or a tool that reads a graph compares its ports, which are true
    as any object, and has Python's own errors for the rest."""
    from wfpy import Port, task

    @task
    class One:
        class Ports:
            Out = Port[int](direction="out")
            In = Port[int](direction="in")

        def action(self, In: int) -> int:
            return In

    with WorkflowGraph("w") as graph:
        n, m = One(), One()
    assert graph.values_asked is None
    assert n.Out == n.Out and n.Out != m.Out and n.Out != n.In and n.Out != "Out"
    assert n.Out in [m.Out, n.Out] and bool(n.Out)
    for port in (n.Out, n.In):
        with pytest.raises(TypeError, match="unhashable"):
            hash(port)
        for ask in (
            lambda p: p < 1, lambda p: 1 + p, lambda p: p % 2, lambda p: -p, lambda p: 1 in p,
            lambda p: p >> m.In, lambda p: m.In << p, lambda p: p >> "Out", lambda p: "In" >> p,
            lambda p: list(p), lambda p: p[0],
        ):  # fmt: skip
            with pytest.raises(TypeError) as python_s:
                ask(port)
            assert not isinstance(python_s.value, PortIsNoValue)
    assert graph.connections == []


# ── The edits ──────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    ("op", "args"),
    [
        (
            "updateNodeParameter",
            {"entity": "k", "parameterName": "given", "newValue": "[p.Out > 3]"},
        ),
        ("createNode", {"name": "d", "type": "Send", "expressions": {"given": "bool(p.Out)"}}),
        ("createNode", {"name": "d", "type": "Send", "expressions": {"given": "[*p.Out]"}}),
        ("createScope", {"kind": "for", "title": "x in p.Out"}),
    ],
    ids=["a-parameter", "a-node", "a-list-of-it", "a-new-for"],
)
def test_an_edit_that_would_use_a_port_as_a_value_is_refused(
    tmp_path: Path, op: str, args: dict[str, Any]
) -> None:
    path = _file(tmp_path, "k = Send(given=1)")
    before = path.read_bytes()
    reply = _handle_request(
        {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )
    assert reply.status == "error", reply
    assert (reply.diagnostic or {}).get("code") == CODE
    assert reply.message.startswith("p.Out is a port, not the value it sends. ")
    assert path.read_bytes() == before


def test_an_edit_that_would_join_ports_by_an_operator_is_refused(tmp_path: Path) -> None:
    path = _file(tmp_path, "t = Two()\nk = Send(given=1)")
    before = path.read_bytes()
    for op, args in (
        ("createNode", {"name": "d", "type": "Send", "expressions": {"given": "[t.In << p.Out]"}}),
        (
            "updateNodeParameter",
            {"entity": "k", "parameterName": "given", "newValue": "p.Out >> t.In"},
        ),
    ):
        reply = _handle_request(
            {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
        )
        assert reply.status == "error", reply
        assert (reply.diagnostic or {}).get("code") == CODE
        sign = "<<" if "<<" in str(args) else ">>"
        assert reply.message == f'"{sign}" connects no ports. Write connect(p.Out, t.In).'
        assert path.read_bytes() == before


def test_an_edit_takes_a_value_and_a_port(tmp_path: Path) -> None:
    path = _file(tmp_path, "k = Send(given=1)")
    for value in ("p.Out", "p.Out is None", "3 == 3"):
        args = {"workflow": "flow", "entity": "k", "parameterName": "given", "newValue": value}
        reply = _handle_request({"file": str(path), "op": "wfpy.updateNodeParameter", "args": args})
        assert reply.status == "ok", reply.message
        assert f"k = Send(given={value})" in path.read_text()
