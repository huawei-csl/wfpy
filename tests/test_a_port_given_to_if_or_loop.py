"""A port given to `if_()` or `loop()` is its producer.

`c = if_(p.Out)` is `c = if_()` with `connect(p.Out, c.cond)`, and `l =
loop(s.Out)` is `connect(s.Out, l.iter)`: in the run, in every drawing and in
what an edit writes and reads back. The port object itself was taken for the
value: `if_(p.Out)` took `then` whatever `p` sent, and `loop(s.Out)` went
through nothing, without a word.

Each form stands beside its twin written with `connect()`, and is held to it.
"""

from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import libcst as cst
import pytest

from wfpy import run
from wfpy._checkpoint_runtime import graph_fingerprint
from wfpy._stop_runtime import RunStopped
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _find_workflows, _load_module, _stopped_line
from wfpy.graph import ConnectionRefused, export_graph_json
from wfpy.partial import build_partial_graph
from wfpy.rewrite import RewriteEngine
from wfpy.runner import _build_workflow_graph, build_plan
from wfpy.sidecar import _handle_request

HEAD = '''\
import wfpy
from wfpy import Port, action, connect, guard, if_, loop, task, workflow
from wfpy import if_ as branch


@task
class Send:
    """Each of `values`, one a firing, on a port named otherwise."""

    values: list
    sent: int = 0

    class Ports:
        Out = Port[object](name="Sent", direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self.sent < len(self.values))
    def send(self) -> object:
        self.sent += 1
        return {"Out": self.values[self.sent - 1]}


@task
class Tag:
    tag: str

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def mark(self, value: object) -> object:
        return f"{self.tag}{value!r}"


@workflow(outputs={"Res": object})
def child() -> None:
    s = Send(values=[False])
    connect(s.Out, "Res")


def chosen(port):
    c = if_(port)
    connect(port, c.from_else)
    connect(c.result, "Seen")


def through(port):
    return loop(port)


'''
DEF = (
    '@workflow(inputs={"Go": object}, outputs={"Then": object, "Else": object, '
    '"Item": object, "Seen": object})\ndef flow() -> None:\n'
)
BRANCHES = """
a, b = Send(values=["a"]), Send(values=["b"])
with c.then:
    t = Tag(tag="t")
    connect(a.Out, t.In)
    connect(t.Out, "Then")
with c.else_:
    e = Tag(tag="e")
    connect(b.Out, e.In)
    connect(e.Out, "Else")
"""
BODY = """
with l:
    k = Tag(tag="k")
    connect(l.item, k.In)
    connect(k.Out, "Item")
"""
#: What a loop gives, whatever the condition it is.
EITHER = """
connect(l.item, c.from_then)
connect(l.item, c.from_else)
connect(c.result, "Seen")"""


def written(body: str, head: str = HEAD) -> str:
    return head + DEF + "".join(f"    {line}\n" if line else "\n" for line in body.split("\n"))


#: Each value an `if_` can be sent, and the branch it takes.
CONDITIONS = {
    "true": ("True", "then"),
    "false": ("False", "else"),
    "zero": ("0", "else"),
    "a-text": ('"no"', "then"),
    "an-empty-text": ('""', "else"),
    "an-empty-list": ("[]", "else"),
    "a-list": ("[0]", "then"),
}

#: Each list a `loop` can be sent, and what its body is given.
ITERABLES = {
    "a-list": ("[1, 2]", ["k1", "k2"]),
    "an-empty-list": ("[]", []),
    "a-tuple": ("(1, None)", ["k1", "kNone"]),
    "a-text": ('"xy"', ["k'x'", "k'y'"]),
    "a-dict": ('{"q": 1}', ["k'q'"]),
}

#: A body with a port given to a construct, its twin written with a
#: `connect()` in the same place, and what the run gives. The twin of a
#: `connect()` keeps the line count, so that the lines of both are the same.
FORMS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "if": (
        "p = Send(values=[False])\nc = if_(p.Out)" + BRANCHES,
        "p = Send(values=[False])\nc = if_(); connect(p.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "if-by-its-keyword": (
        "p = Send(values=[False])\nc = if_(condition=p.Out)" + BRANCHES,
        "p = Send(values=[False])\nc = if_(); connect(p.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "loop": (
        "s = Send(values=[[1, 2]])\nl = loop(s.Out)" + BODY,
        "s = Send(values=[[1, 2]])\nl = loop(); connect(s.Out, l.iter)" + BODY,
        {"Item": ["k1", "k2"]},
    ),
    "loop-by-its-keyword": (
        "s = Send(values=[[1, 2]])\nl = loop(iterable=s.Out)" + BODY,
        "s = Send(values=[[1, 2]])\nl = loop(); connect(s.Out, l.iter)" + BODY,
        {"Item": ["k1", "k2"]},
    ),
    "each-token-sent": (
        "s = Send(values=[[1], [2, 3]])\nl = loop(s.Out)\nc = if_(l.item)" + EITHER + BODY,
        "s = Send(values=[[1], [2, 3]])\nl = loop(); connect(s.Out, l.iter)\n"
        "c = if_(); connect(l.item, c.cond)" + EITHER + BODY,
        {"Item": ["k1", "k2", "k3"], "Seen": [1, 2, 3]},
    ),
    "a-construct-s-port": (
        "p = Send(values=[0])\nc0 = if_(p.Out)\nconnect(p.Out, c0.from_else)\n"
        "c = if_(c0.result)" + BRANCHES,
        "p = Send(values=[0])\nc0 = if_(); connect(p.Out, c0.cond)\n"
        "connect(p.Out, c0.from_else)\nc = if_(); connect(c0.result, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "a-nested-workflow-s-port": (
        "n = child()\nc = if_(n.Res)" + BRANCHES,
        "n = child()\nc = if_(); connect(n.Res, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "in-a-loop-s-body": (
        "l = loop([True, False])\nwith l:\n    c = if_(l.item)\n    with c.then:\n"
        '        t = Send(values=["t"])\n        connect(t.Out, "Then")\n    with c.else_:\n'
        '        e = Send(values=["e"])\n        connect(e.Out, "Else")',
        "l = loop([True, False])\nwith l:\n    c = if_(); connect(l.item, c.cond)\n"
        '    with c.then:\n        t = Send(values=["t"])\n        connect(t.Out, "Then")\n'
        '    with c.else_:\n        e = Send(values=["e"])\n        connect(e.Out, "Else")',
        {"Then": ["t"], "Else": ["e"]},
    ),
    "in-a-branch": (
        "p = Send(values=[1])\nc = if_(p.Out)\nwith c.then:\n"
        "    s = Send(values=[[7]])\n    l = loop(s.Out)\n    with l:\n"
        '        k = Tag(tag="k")\n        connect(l.item, k.In)\n'
        '        connect(k.Out, "Item")',
        "p = Send(values=[1])\nc = if_(); connect(p.Out, c.cond)\nwith c.then:\n"
        "    s = Send(values=[[7]])\n    l = loop(); connect(s.Out, l.iter)\n    with l:\n"
        '        k = Tag(tag="k")\n        connect(l.item, k.In)\n'
        '        connect(k.Out, "Item")',
        {"Item": ["k7"]},
    ),
    "a-node-made-in-the-call": (
        "l = loop(Send(values=[[4]]).Out)" + BODY,
        "s = Send(values=[[4]]); l = loop(); connect(s.Out, l.iter)" + BODY,
        {"Item": ["k4"]},
    ),
    "by-getattr": (
        'p = Send(values=[0])\nc = if_(getattr(p, "Out"))' + BRANCHES,
        "p = Send(values=[0])\nc = if_(); connect(p.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "by-a-second-name": (
        "p = Send(values=[0])\nq = p\nc = if_(q.Out)" + BRANCHES,
        "p = Send(values=[0])\nq = p\nc = if_(); connect(q.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "through-the-module": (
        "p = Send(values=[0])\nc = wfpy.if_(p.Out)" + BRANCHES,
        "p = Send(values=[0])\nc = wfpy.if_(); connect(p.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "by-an-imported-name": (
        "p = Send(values=[0])\nc = branch(p.Out)" + BRANCHES,
        "p = Send(values=[0])\nc = branch(); connect(p.Out, c.cond)" + BRANCHES,
        {"Else": ["e'b'"]},
    ),
    "two-at-once": (
        "p, s = Send(values=[0]), Send(values=[[5]])\nc, l = if_(p.Out), loop(s.Out)"
        + BRANCHES
        + BODY,
        "p, s = Send(values=[0]), Send(values=[[5]])\nc, l = if_(), loop(); "
        "connect(p.Out, c.cond); connect(s.Out, l.iter)" + BRANCHES + BODY,
        {"Else": ["e'b'"], "Item": ["k5"]},
    ),
    "in-a-helper": (
        "p = Send(values=[0])\nchosen(p.Out)",
        "p = Send(values=[0])\nc = if_(); connect(p.Out, c.cond); "
        'connect(p.Out, c.from_else); connect(c.result, "Seen")',
        {"Seen": [0]},
    ),
    "a-helper-that-returns-it": (
        "s = Send(values=[[6]])\nl = through(s.Out)" + BODY,
        "s = Send(values=[[6]])\nl = loop(); connect(s.Out, l.iter)" + BODY,
        {"Item": ["k6"]},
    ),
    "a-construct-made-in-a-connect": (
        's = Send(values=[[0]])\nconnect(loop(s.Out).item, "Seen")',
        's = Send(values=[[0]])\nl = loop(); connect(s.Out, l.iter); connect(l.item, "Seen")',
        {"Seen": [0]},
    ),
    "the-name-of-its-producer-again": (
        'x = Send(values=[[0]])\nx = loop(x.Out)\nconnect(x.item, "Seen")',
        'y = Send(values=[[0]])\nx = loop(); connect(y.Out, x.iter)\nconnect(x.item, "Seen")',
        {"Seen": [0]},
    ),
}
#: The forms whose twin names or makes its nodes otherwise: the run is the
#: twin's, the drawing its own.
NAMED_OTHERWISE = {
    "a-node-made-in-the-call",
    "in-a-helper",
    "a-helper-that-returns-it",
    "a-construct-made-in-a-connect",
    "the-name-of-its-producer-again",
}


def _wf(path: Path) -> Any:
    return _find_workflows(_load_module(str(path)))["flow"]


def _file(tmp_path: Path, body: str, name: str = "wf") -> Path:
    path = tmp_path / f"{name}.py"
    path.write_text(written(body), encoding="utf-8")
    return path


def _run_folder(tmp_path: Path, name: str = "wf") -> Path:
    return next(path for path in (tmp_path / f"out-{name}").iterdir() if path.is_dir())


def _waiting(folder: Path) -> dict[str, int]:
    """The queues with tokens on them in a failed run's checkpoint, but those on
    which a construct keeps what it has taken (``s-->``)."""
    held = json.loads((folder / "run.wf-checkpoint.json").read_text())["plan"]["queues"]
    return {
        queue["id"]: len(queue["tokens"])
        for queue in held
        if queue["tokens"] and not queue["id"].endswith("-->")
    }


def _ran(path: Path, tmp_path: Path, **more: Any) -> dict[str, Any]:
    out = run(_wf(path), out_dir=str(tmp_path / f"out-{path.stem}"), max_workers=1, **more)
    return {port: values for port, values in out.items() if values}


def _runtime(path: Path) -> dict[str, Any]:
    graph: dict[str, Any] = export_graph_json(_build_workflow_graph(_wf(path)._wfpy_workflow))
    return graph


def _sidecar(path: Path) -> dict[str, Any]:
    reply = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert reply.status == "ok", reply.message
    graph: dict[str, Any] = (reply.diagnostic or {})["graph"]
    return graph


def _static(tmp_path: Path, body: str) -> dict[str, Any]:
    """The drawing of the file where it does not import."""
    path = tmp_path / "broken.py"
    path.write_text(
        written(body, HEAD.replace("import wfpy\n", "import wfpy; import nowhere\n", 1))
    )
    return build_partial_graph(str(path), "flow", ImportError("nowhere"), imports=False)


def _shape(document: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    """The nodes in their order by the names they are drawn by, and the
    edges by the names of their ends, each with its line."""
    graph = document["graph"]
    named = {node["id"]: node["label"] for node in graph["nodes"]}
    ports = {
        port["id"]: (node["label"], port["name"])
        for node in graph["nodes"]
        for port in node["ports"]
    }
    nodes = [(named[node["id"]], node["kind"]) for node in graph["nodes"]]
    return nodes, [
        (ports[e["from"]], ports[e["to"]], (e.get("source") or {}).get("line"))
        for e in graph["edges"]
    ]


def _shape_of_sidecar(graph: dict[str, Any]) -> tuple[list[str], list[Any]]:
    nodes = [
        str(node.get("label") if "wf-" in str(node["kind"]) else node["id"])
        for node in graph["nodes"]
    ]
    names = {port["id"]: port["name"] for node in graph["nodes"] for port in node["ports"]}

    def end(side: dict[str, Any]) -> tuple[str, str]:
        port = str(names[side["portId"]])
        return (port if side["kind"] == "workflow" else str(side["nodeId"])), port

    return nodes, [(end(e["from"]), end(e["to"]), e["location"]["line"]) for e in graph["edges"]]


@pytest.mark.parametrize("value", CONDITIONS)
def test_an_if_given_a_port_takes_the_branch_of_what_it_sends(tmp_path: Path, value: str) -> None:
    text, branch = CONDITIONS[value]
    file = _file(tmp_path, f"p = Send(values=[{text}])\nc = if_(p.Out)" + BRANCHES)
    assert _ran(file, tmp_path) == ({"Then": ["t'a'"]} if branch == "then" else {"Else": ["e'b'"]})


@pytest.mark.parametrize("wired", ["c = if_(n.item)", "c = if_(None)\nconnect(n.item, c.cond)"])
def test_a_none_an_if_is_sent_is_false(tmp_path: Path, wired: str) -> None:
    """A task may send None, on a port whose type takes it; a loop sends an
    item that is None."""
    file = _file(tmp_path, "n = loop([None])\n" + wired + BRANCHES)
    assert _ran(file, tmp_path) == {"Else": ["e'b'"]}
    nothing = _file(tmp_path, "p = Send(values=[None])\nc = if_(p.Out)" + BRANCHES, "nothing")
    assert _ran(nothing, tmp_path) == {"Else": ["e'b'"]}


@pytest.mark.parametrize("value", ITERABLES)
def test_a_loop_given_a_port_goes_through_what_it_sends(tmp_path: Path, value: str) -> None:
    text, items = ITERABLES[value]
    file = _file(tmp_path, f"s = Send(values=[{text}])\nl = loop(s.Out)" + BODY)
    assert _ran(file, tmp_path) == ({"Item": items} if items else {})


@pytest.mark.parametrize("form", FORMS)
def test_each_form_runs_as_its_connect_does(tmp_path: Path, form: str) -> None:
    given, twin, outputs = FORMS[form]
    assert _ran(_file(tmp_path, given), tmp_path) == outputs
    assert _ran(_file(tmp_path, twin, "twin"), tmp_path) == outputs


@pytest.mark.parametrize("form", FORMS)
def test_each_form_is_drawn_alike_and_as_its_connect_is(tmp_path: Path, form: str) -> None:
    given, twin, _outputs = FORMS[form]
    file = _file(tmp_path, given)
    runtime = _runtime(file)
    nodes, edges = _shape(runtime)
    into = {to for _from, to, _line in edges}
    constructs = [name for name, kind in nodes if kind in ("if", "loop")]
    for name in constructs:
        if (name, "item") not in {source for source, _to, _line in edges} or form != (
            "in-a-loop-s-body"
        ):
            assert into & {(name, "cond"), (name, "iter")}, f"nothing goes into {name}"

    if form not in NAMED_OTHERWISE:
        assert _shape(_runtime(_file(tmp_path, twin, "twin"))) == (nodes, edges)
    static = _static(tmp_path, given)
    assert static["partial"] is True
    if form == "in-a-helper":
        # A connection of a helper is drawn at the helper's line by both.
        assert {line for *_ends, line in edges} < set(range(len(written("").splitlines())))
    assert _shape(static) == (nodes, edges)
    sidecar = _sidecar(file)
    assert "errors" not in sidecar, sidecar["errors"]
    assert _shape_of_sidecar(sidecar) == ([name for name, _kind in nodes], edges)


def test_a_construct_made_in_the_list_of_a_for_is_drawn_as_it_runs(tmp_path: Path) -> None:
    """The nodes such a list makes are drawn, its body is not read."""
    body = "p = Send(values=[[0]])\nfor c in [loop(p.Out)]:\n    pass\nconnect(c.item, 'Seen')"
    file = _file(tmp_path, body)
    assert _ran(file, tmp_path) == {"Seen": [0]}
    drawn = _shape(_runtime(file))
    assert (("p", "Sent"), ("c", "iter")) in [edge[:2] for edge in drawn[1]]
    assert _shape(_static(tmp_path, body)) == drawn
    assert _shape_of_sidecar(_sidecar(file))[1] == drawn[1]


def test_the_plan_of_a_body_that_fails_has_the_connection(tmp_path: Path) -> None:
    file = _file(tmp_path, "p = Send(values=[1])\nc = if_(p.Out)\nconnect(p.Nope, c.cond)")
    document = build_partial_graph(str(file), "flow", AttributeError("Nope"))
    ends = [ends[:2] for ends in _shape(document)[1]]
    assert ends == [(("p", "Sent"), ("c", "cond")), (("p", "Nope"), ("c", "cond"))]


@pytest.mark.parametrize("second", ["q", "p"], ids=["a-second-producer", "the-same-again"])
def test_a_connection_beside_the_given_port_is_said_as_beside_its_connect(
    tmp_path: Path, second: str
) -> None:
    """The port given is a connection as any other: one more into `cond` is
    a second producer, the same one again the same connection, and what is
    said of either is what is said of two `connect()` calls."""
    said = []
    for number, wired in enumerate(["c = if_(p.Out)", "c = if_(); connect(p.Out, c.cond)"]):
        folder = tmp_path / str(number)
        folder.mkdir()
        body = f"p, q = Send(values=[0]), Send(values=[1])\n{wired}\nconnect({second}.Out, c.cond)"
        flow = _wf(_file(folder, body))._wfpy_workflow
        with warnings.catch_warnings(record=True) as warned:
            warnings.simplefilter("always")
            try:
                edges = len(_build_workflow_graph(flow).connections)
            except Exception as refused:
                said.append((type(refused).__name__, str(refused).replace(str(folder), "")))
                continue
        said.append((edges, [str(w.message).replace(str(folder), "") for w in warned]))
    assert said[0] == said[1]
    assert "c.cond" in str(said[0])


# ── What is no port ──────────────────────────────────────────────────


def test_a_value_is_a_value_a_parameter_and_a_text_too(tmp_path: Path) -> None:
    """A node's parameter is no port of it, and a string names no port of
    the workflow here: it is the value, as `loop("xy")` goes through it."""
    file = _file(
        tmp_path,
        's = Send(values=["v"])\nl = loop(s.values)\nm = loop("xy")\nc = if_("Go")\n'
        'connect(m.item, c.from_then)\nconnect(c.result, "Seen")' + BODY,
    )
    assert _ran(file, tmp_path) == {"Item": ["k'v'"], "Seen": ["x", "y"]}
    into = [to for _from, to, _line in _shape(_runtime(file))[1]]
    assert not {name for _node, name in into} & {"iter", "cond"}
    assert _shape_of_sidecar(_sidecar(file))[1] == _shape(_runtime(file))[1]
    assert "errors" not in _sidecar(file)


def test_the_workflow_s_own_input_is_connected(tmp_path: Path) -> None:
    file = _file(tmp_path, 'c = if_()\nconnect("Go", c.cond)' + BRANCHES)
    assert _ran(file, tmp_path, inputs={"Go": False}) == {"Else": ["e'b'"]}


def test_a_name_that_holds_a_port_runs_and_is_said_not_drawn(tmp_path: Path) -> None:
    """As an end of a `connect()` by such a name (`end_not_read`)."""
    file = _file(tmp_path, "p = Send(values=[0])\no = p.Out\nc = if_(o)" + BRANCHES)
    assert _ran(file, tmp_path) == {"Else": ["e'b'"]}
    graph = _sidecar(file)
    line = len(written("").splitlines()) + 2
    assert [(e["code"], e["severity"], e["location"]["line"]) for e in graph["errors"]] == [
        ("end_not_read", "warning", line)
    ]
    assert "partial" not in graph
    either = _file(
        tmp_path, "p, q = Send(values=[0]), Send(values=[1])\nc = if_(p.Out if NOW else q.Out)"
    )
    assert [e["code"] for e in _sidecar(either)["errors"]] == ["end_not_read"]


REFUSED = {
    "a-node": (
        "p = Send(values=[0])\nc = if_(p)",
        "if_() is given the node 'p', not one of its ports: give an output port (p.Out).",
        "node_not_port",
    ),
    "a-node-to-a-loop": (
        "p = Tag(tag='t')\nl = loop(p)",
        "loop() is given the node 'p', not one of its ports: give an output port (p.Out).",
        "node_not_port",
    ),
    "a-construct": (
        "l = loop([1])\nc = if_(l)",
        "if_() is given the node 'l', not one of its ports: give an output port (l.item).",
        "node_not_port",
    ),
    "a-nested-workflow": (
        "n = child()\nc = if_(n)",
        "if_() is given the node 'n', not one of its ports: give an output port (n.Res).",
        "node_not_port",
    ),
    "a-number-to-a-loop": (
        "l = loop(5)",
        "loop() needs a list, and it was given 5.",
        "not_iterable",
    ),
    "a-bool-to-a-loop": (
        "l = loop(True)",
        "loop() needs a list, and it was given True.",
        "not_iterable",
    ),
}


@pytest.mark.parametrize("row", REFUSED)
def test_what_can_be_no_condition_is_refused_and_drawn_so(tmp_path: Path, row: str) -> None:
    body, message, code = REFUSED[row]
    file = _file(tmp_path, body)
    with pytest.raises(TypeError) as refused:
        _build_workflow_graph(_wf(file)._wfpy_workflow)
    line = len(written(body).rstrip("\n").splitlines())
    message += f" See line {line} of wf.py."
    assert str(refused.value) == message
    assert told_to_the_person(refused.value) == message
    graph = _sidecar(file)
    assert graph["partial"] is True
    assert [(e["code"], e["message"], e["location"]["line"]) for e in graph["errors"]] == [
        (code, message, line)
    ]
    construct = next(n for n in graph["nodes"] if n["id"] == body.split("\n")[-1][0])
    assert construct["metadata"]["errorMessage"] == message


@pytest.mark.parametrize("call", ["if_", "loop"])
def test_a_port_of_another_graph_or_of_none_is_refused_as_connect_does(
    tmp_path: Path, call: str
) -> None:
    text = HEAD + (
        "kept = Send(values=[1])\nheld = []\n\n\n"
        "@workflow()\ndef first() -> None:\n    s, l = Send(values=[1]), loop([1])\n"
        "    held.extend([s, l])\n\n\n"
        f"@workflow()\ndef of_none() -> None:\n    {call}(kept.Out)\n\n\n"
        f"@workflow()\ndef of_another() -> None:\n    {call}(held[0].Out)\n\n\n"
        f"@workflow()\ndef of_its_loop() -> None:\n    {call}(held[1].item)\n"
    )
    file = tmp_path / "other.py"
    file.write_text(text, encoding="utf-8")
    flows = _find_workflows(_load_module(str(file)))
    first = _build_workflow_graph(flows["first"]._wfpy_workflow)
    for name, said in (
        ("of_none", "made outside any workflow's body"),
        ("of_another", "is a port of a node of first's graph"),
        ("of_its_loop", "is a port of a control construct of another workflow's graph"),
    ):
        with pytest.raises(TypeError) as refused:
            _build_workflow_graph(flows[name]._wfpy_workflow)
        line = next(i for i, t in enumerate(text.split("\n"), 1) if f"def {name}" in t) + 1
        assert str(refused.value).startswith(f"{call}() at {file}:{line}: "), refused.value
        assert said in str(refused.value)
    assert first.name == "first"


@pytest.mark.parametrize("given", [True, False], ids=["given", "connected"])
@pytest.mark.parametrize("value", ["5", "None", "1.5"])
def test_a_loop_sent_what_is_no_list_stops_the_run(tmp_path: Path, value: str, given: bool) -> None:
    wired = "l = loop(s.item)" if given else "l = loop(None)\nconnect(s.item, l.iter)"
    file = _file(tmp_path, f"s = loop([{value}])\n{wired}" + BODY)
    with pytest.raises(TypeError) as refused:
        _ran(file, tmp_path)
    line = file.read_text().split("\n").index("    " + wired.split("\n")[-1]) + 1
    said = f"s.item sent {value} to the loop l, which needs a list. See line {line} of wf.py."
    assert str(refused.value) == said
    assert told_to_the_person(refused.value) == said
    folder = _run_folder(tmp_path)
    record = json.loads((folder / "run.wf-run.json").read_text())
    assert record["error"]["entityInstanceName"] == "l"
    # The token is on its queue still, and nothing is lost.
    assert _waiting(folder) == {"s.item-->l.iter": 1}


def test_an_if_sent_a_value_with_no_truth_stops_the_run_with_its_token(tmp_path: Path) -> None:
    head = HEAD.replace("@task\nclass Send", CLOUDY + "\n\n@task\nclass Send", 1)
    file = tmp_path / "wf.py"
    file.write_text(written("p = Send(values=[Cloudy()])\nc = if_(p.Out)" + BRANCHES, head))
    with pytest.raises(ValueError, match="neither true nor false"):
        _ran(file, tmp_path)
    folder = _run_folder(tmp_path)
    assert _waiting(folder)["p.Sent-->c.cond"] == 1
    record = json.loads((folder / "run.wf-run.json").read_text())
    assert record["error"]["entityInstanceName"] == "c"


CLOUDY = """class Cloudy:
    def __bool__(self) -> bool:
        raise ValueError("neither true nor false")
"""


# ── Edits ────────────────────────────────────────────────────────────


def _edit(file: Path, op: str, **args: Any) -> Any:
    return _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})


def _body(file: Path) -> str:
    text = file.read_text(encoding="utf-8")
    return "\n".join(line[4:] for line in text.split(DEF)[1].rstrip("\n").split("\n"))


NODES = 'p, s = Send(values=[0]), Send(values=[[1, 2]])\nt = Tag(tag="t")'


@pytest.mark.parametrize("word", ["Out", "Sent"], ids=["the-attribute", "the-name"])
def test_a_construct_made_of_a_port_runs_and_is_read_back(tmp_path: Path, word: str) -> None:
    file = _file(tmp_path, NODES)
    made = _edit(file, "createIf", workflow="flow", name="c", condition_expr=f"p.{word}")
    assert made.status == "ok", made.message
    made = _edit(file, "createLoop", workflow="flow", name="l", iterable_expr=f"s.{word}")
    assert made.status == "ok", made.message
    assert "c = if_(p.Out)" in _body(file) and "l = loop(s.Out)" in _body(file)
    wires = [
        (f"p.{word}", "c.from_else"),
        ("c.result", '"Seen"'),
        ("l.item", "t.In"),
        ("t.Out", '"Item"'),
    ]
    for source, target in wires:
        done = _edit(file, "connect", workflow="flow", from_expr=source, to_expr=target)
        assert done.status == "ok", done.message
    assert _ran(file, tmp_path) == {"Seen": [0], "Item": ["t1", "t2"]}
    assert _shape_of_sidecar(_sidecar(file))[1] == _shape(_runtime(file))[1]


def test_a_wrap_in_a_port_s_loop_runs(tmp_path: Path) -> None:
    file = _file(tmp_path, NODES + '\nconnect(t.Out, "Item")')
    done = _edit(file, "wrapInLoop", workflow="flow", node_names=["t"], iterable_expr="s.Sent")
    assert done.status == "ok", done.message
    done = _edit(file, "connect", workflow="flow", from_expr="loop_1.item", to_expr="t.In")
    assert done.status == "ok", done.message
    assert _ran(file, tmp_path) == {"Item": ["t1", "t2"]}


@pytest.mark.parametrize("given", ["p.Out", "p.Sent", '"Go"', "YES"])
@pytest.mark.parametrize("op", ["createIf", "createLoop", "wrapInIf", "wrapInLoop"])
def test_a_workflow_no_drawing_finds_takes_these_edits_still(
    tmp_path: Path, op: str, given: str
) -> None:
    """`@w.workflow()`: a run and an edit find it, the static drawing does
    not, so that nothing can be said of what the construct is given."""
    head = HEAD.replace("import wfpy\n", "import wfpy as w\n\nYES = [1]\n", 1)
    text = (
        head
        + DEF.replace("@workflow", "@w.workflow")
        + "    p, t = Send(values=[[1]]), Tag(tag='t')\n"
    )
    text = text.replace("p, t = Send(values=[[1]]), ", "p = Send(values=[[1]])\n    t = ")
    file = tmp_path / "wf.py"
    file.write_text(text, encoding="utf-8")
    key = "condition_expr" if op.endswith("If") else "iterable_expr"
    where: dict[str, Any] = {"node_names": ["t"]} if op.startswith("wrap") else {"name": "c"}
    reply = _edit(file, op, workflow="flow", **{key: given}, **where)
    assert reply.status == "ok", reply.message
    call = "if_" if op.endswith("If") else "loop"
    assert f"= {call}({given.replace('Sent', 'Out')})" in file.read_text(encoding="utf-8")
    into = {to[1] for _from, to, _line in _shape(_runtime(file))[1]}
    assert into == (({"cond"} if call == "if_" else {"iter"}) if "p." in given else set())


@pytest.mark.parametrize(
    ("op", "args", "code"),
    [
        ("createIf", {"name": "c", "condition_expr": "t.In"}, "invalid_source_direction"),
        ("createLoop", {"name": "l", "iterable_expr": "t.In"}, "invalid_source_direction"),
        ("createIf", {"name": "c", "condition_expr": "p"}, "node_not_port"),
        ("createLoop", {"name": "l", "iterable_expr": "5"}, "not_iterable"),
        ("wrapInLoop", {"node_names": ["t"], "iterable_expr": "5"}, "not_iterable"),
        ("wrapInIf", {"node_names": ["t"], "condition_expr": "p"}, "node_not_port"),
    ],
)
def test_an_edit_writes_no_construct_a_run_refuses(
    tmp_path: Path, op: str, args: dict[str, Any], code: str
) -> None:
    file = _file(tmp_path, NODES)
    before = file.read_bytes()
    reply = _edit(file, op, workflow="flow", **args)
    assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", code)
    assert file.read_bytes() == before


#: A port given that no `connect()` may join to the construct, and what an edit
#: that would give it starts from.
FORBIDDEN: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "an-input": (
        'p = Send(values=[1])\nt = Tag(tag="t")\nc = if_(t.In)',
        'p = Send(values=[1])\nt = Tag(tag="t")\nc = if_(True)',
        {"entity": "c", "parameterName": "condition", "newValue": "t.In"},
        "invalid_source_direction",
    ),
    "of-the-other-branch": (
        "i = if_(True)\nwith i.then:\n    p = Send(values=[1])\nwith i.else_:\n    c = if_(p.Out)",
        "i = if_(True)\nwith i.then:\n    p = Send(values=[1])\nwith i.else_:\n    pass",
        {
            "name": "c",
            "condition_expr": "p.Out",
            "scope_control": "i",
            "scope_branch": "else",
        },
        "cross_scope_disallowed",
    ),
}


@pytest.mark.parametrize("row", FORBIDDEN)
def test_a_port_given_is_held_to_the_rules_of_a_connection(tmp_path: Path, row: str) -> None:
    """A run, a drawing and an edit refuse it as they refuse the `connect()`."""
    body, before, args, code = FORBIDDEN[row]
    file = _file(tmp_path, body)
    with pytest.raises(ConnectionRefused) as refused:
        _runtime(file)
    assert refused.value.code == code
    [said] = [error for error in _sidecar(file)["errors"] if error["severity"] == "error"]
    assert (said["code"], said["message"]) == (code, str(refused.value))

    file = _file(tmp_path, before)
    kept = file.read_bytes()
    op = "createIf" if "name" in args else "updateNodeParameter"
    reply = _edit(file, op, workflow="flow", **args)
    assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", code)
    assert file.read_bytes() == kept


GIVEN = """p = Send(values=[0])
s = Send(values=[[1, 2]])
c = if_(p.Out)  # by p
connect(s.Out, c.from_then)
connect(s.Out, c.from_else)
connect(c.result, "Seen")"""

DELETES: dict[str, dict[str, Any]] = {
    "by-expressions": {"from_expr": "p.Out", "to_expr": "c.cond"},
    "by-the-name-shown": {"from_expr": "p.Sent", "to_expr": "c.cond"},
    "by-ids": {"sourceId": "n:p:p:Out", "targetId": "n:c:p:cond"},
    "by-ports": {
        "from_port": {"type": "actor", "actor": "p", "port": "Sent"},
        "to_port": {"type": "control", "control": "c", "port": "cond"},
    },
}


@pytest.mark.parametrize("form", DELETES)
def test_deleting_the_connection_leaves_the_construct_with_nothing(
    tmp_path: Path, form: str
) -> None:
    file = _file(tmp_path, GIVEN)
    reply = _edit(file, "deleteEdge", workflow="flow", **DELETES[form])
    assert reply.status == "ok", reply.message
    assert _body(file) == GIVEN.replace("if_(p.Out)", "if_()")
    assert _ran(file, tmp_path) == {}
    # Another producer in its place, as an editor reconnects it.
    reply = _edit(file, "connect", workflow="flow", from_expr="s.Out", to_expr="c.cond")
    assert reply.status == "ok", reply.message
    assert _ran(file, tmp_path) == {"Seen": [[1, 2]]}


def test_deleting_one_of_two_on_a_line_keeps_the_other(tmp_path: Path) -> None:
    body = "p, s = Send(values=[0]), Send(values=[[1]])\nc, l = if_(p.Out), loop(iterable=s.Out)"
    file = _file(tmp_path, body)
    reply = _edit(file, "deleteEdge", workflow="flow", from_expr="s.Out", to_expr="l.iter")
    assert reply.status == "ok", reply.message
    assert _body(file) == body.replace("loop(iterable=s.Out)", "loop()")
    reply = _edit(file, "deleteEdge", workflow="flow", from_expr="s.Out", to_expr="c.cond")
    assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", "edge_not_found")


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
def test_connecting_what_it_is_given_again_is_refused(tmp_path: Path, op: str) -> None:
    file = _file(tmp_path, GIVEN)
    reply = _edit(file, op, workflow="flow", from_expr="p.Sent", to_expr="c.cond")
    said = reply.diagnostic or {}
    assert (reply.status, said["code"]) == ("error", "duplicate_connection")
    assert said["details"]["line"] == len(written("").splitlines()) + 2


def test_deleting_and_renaming_its_producer_leave_a_file_that_runs(tmp_path: Path) -> None:
    file = _file(tmp_path, GIVEN)
    reply = _edit(file, "renameNode", workflow="flow", old="p", new="q")
    assert reply.status == "ok", reply.message
    assert "c = if_(q.Out)" in _body(file)
    assert _ran(file, tmp_path) == {"Seen": [[1, 2]]}
    apart = _file(tmp_path, GIVEN)
    reply = _edit(apart, "deleteNode", workflow="flow", name="p")
    assert reply.status == "ok", reply.message
    assert _body(apart) == GIVEN.partition("\n")[2].replace("if_(p.Out)", "if_()")
    assert _ran(apart, tmp_path) == {}


def test_a_port_a_construct_is_given_is_connected_to_a_rename_and_a_delete(tmp_path: Path) -> None:
    file = _file(tmp_path, "n = child()\nc = if_(n.Res)")
    refused = _edit(file, "deletePort", workflow="child", direction="output", portName="Res")
    assert (refused.status, (refused.diagnostic or {})["code"]) == ("error", "port_in_use")
    assert "delete its connections first" in str(refused.message)
    file = _file(
        tmp_path,
        'p = Send(values=[0])\nt = Tag(tag="t")\nconnect(p.Out, t.In)\n'
        'c = if_(t.Out)\nconnect(t.Out, c.from_then)\nconnect(c.result, "Seen")',
    )
    renamed = _edit(
        file,
        "renamePort",
        entity="Tag",
        portDirection="output",
        portName="Out",
        newValue="Given",
    )
    assert renamed.status == "ok", renamed.message
    assert "c = if_(t.Given)" in _body(file)
    assert _ran(file, tmp_path) == {"Seen": ["t0"]}


def test_only_the_port_a_construct_is_given_counts_as_connected(tmp_path: Path) -> None:
    file = _file(
        tmp_path,
        "p, q = Send(values=[0]), Send(values=[1])\nc = if_(p.Out)\nprint(q.Out)\n"
        "l = loop(getattr(q, 'Out'))",
    )
    text = file.read_text(encoding="utf-8")
    engine = RewriteEngine(str(file), cst.parse_module(text), text)
    line = len(written("").splitlines()) + 2
    assert engine.instance_port_mentions("flow", ["p", "q"], "Out") == (["p", "q"], [("q", line)])
    # As the source of a connection: an input of the name stands at the other end.
    assert engine.instance_port_mentions("flow", ["p"], "Out", end=0) == (["p"], [])
    assert engine.instance_port_mentions("flow", ["p"], "Out", end=1) == ([], [])


# ── One source: a value written, or a producer connected ──────────────

SOURCES = "p, s = Send(values=[1]), Send(values=[[1, 2]])\n"
#: A call with a value written in it, and a connection into it.
TWO = {
    "a-bool": ("c = if_(True)", "connect(p.Out, c.cond)"),
    "false": ("c = if_(False)", "connect(p.Out, c.cond)"),
    "a-text": ('c = if_("Go")', "connect(p.Out, c.cond)"),
    "by-its-keyword": ("c = if_(condition=0)", "connect(p.Out, c.cond)"),
    "a-comparison": ("c = if_(FLAG == 1)", "connect(p.Out, c.cond)"),
    "a-boundary-input": ("c = if_(True)", 'connect("Go", c.cond)'),
    "a-list": ("l = loop([1, 2])", "connect(s.Out, l.iter)"),
    "an-empty-list": ("l = loop([])", "connect(s.Out, l.iter)"),
    "in-a-branch": (
        "d = if_(True)\nwith d.then:\n    c = if_(True)",
        "    connect(p.Out, c.cond)",
    ),
    "by-a-second-name": ("c = d = if_(True)", "connect(p.Out, d.cond)"),
    # May be None, which only a run can say: a warning in a drawing.
    "a-name": ("c = if_(FLAG)", "connect(p.Out, c.cond)"),
}
FLAGGED = HEAD.replace("\n\n@task", "\n\nFLAG = 1\n\n\n@task", 1)


def _said(node: dict[str, Any]) -> list[dict[str, Any]]:
    """What a drawing says on a node: the sidecar's, or the runtime's."""
    held = (node.get("metadata") or {}).get("diagnostics") or (node.get("meta") or {}).get(
        "diagnostics"
    )
    return list(held or [])


def _two(tmp_path: Path, row: str, connected: bool = True) -> tuple[Path, str]:
    made, joined = TWO[row]
    body = SOURCES + made + ("\n" + joined if connected else "")
    file = tmp_path / "wf.py"
    file.write_text(written(body, FLAGGED))
    lines = file.read_text().splitlines()
    first = len(lines) - connected
    producer, into = joined.strip()[len("connect(") : -1].split(", ")
    last = made.split("\n")[-1].strip()
    kept = ("condition", "if_") if "if_(" in last else ("list", "loop")
    # The construct is named by the first name bound to it.
    name = last.split(" = ")[0]
    into = f"{name}.{into.split('.')[1]}"
    return file, (
        f"{producer} cannot go into {into}: {name} already has the {kept[0]} written in "
        f"{kept[1]}(...). See lines {first} and {first + 1} of wf.py. It can have one or the "
        f"other. Write {kept[1]}() to use what {producer} sends, or take the connection out."
    )


@pytest.mark.parametrize("row", TWO)
def test_a_value_written_and_a_producer_connected_are_refused(tmp_path: Path, row: str) -> None:
    """Both were used, the value at whichever firing found the queue empty."""
    file, said = _two(tmp_path, row)
    with pytest.raises(ValueError) as refused:
        _ran(file, tmp_path)
    assert str(refused.value) == said
    assert told_to_the_person(refused.value) == said
    assert not (tmp_path / "out-wf").exists()

    drawn = build_partial_graph(str(file), "flow", refused.value)
    broken = tmp_path / "broken.py"
    broken.write_text(file.read_text().replace("import wfpy\n", "import wfpy; import nowhere\n", 1))
    unread = build_partial_graph(str(broken), "flow", ImportError("nowhere"), imports=False)
    sidecar = _sidecar(file)
    line = len(file.read_text().splitlines())
    level = "warning" if row == "a-name" else "error"
    for document, by in ((drawn["graph"], "run"), (unread["graph"], "source"), (sidecar, "source")):
        told = [
            entry
            for node in document["nodes"]
            for entry in _said(node)
            if entry.get("code") == "two_sources"
        ]
        words = said if document is not unread["graph"] else said.replace("wf.py", "broken.py")
        if by == "run" or level == "error":
            assert {(e["severity"], e["message"]) for e in told} == {("error", words)}
        else:
            words += " Only where FLAG is None is nothing written."
            assert {(e["severity"], e["message"]) for e in told} == {("warning", words)}
        assert len(document["edges"]) == 1  # what is refused is drawn
    if level == "error":
        assert sidecar["partial"] is True
        [entry] = [e for e in sidecar["errors"] if e["code"] == "two_sources"]
        assert (entry["message"], entry["location"]["line"]) == (said, line)
    assert [e["message"] for e in drawn["errors"]] == [said]


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", [row for row in TWO if row != "by-a-second-name"])
def test_an_edit_gives_no_construct_a_second_source(tmp_path: Path, op: str, row: str) -> None:
    file, said = _two(tmp_path, row, connected=False)
    if row == "in-a-branch":
        file.write_text(file.read_text() + "        connect(c.result, 'Seen')\n")
    producer, into = TWO[row][1].strip()[len("connect(") : -1].split(", ")
    before = file.read_bytes()
    reply = _edit(file, op, workflow="flow", from_expr=producer, to_expr=into)
    assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", "two_sources")
    start, _, end = said.partition(" See lines ")
    made_at = end.split(" ")[0]
    assert reply.message == f"{start} See line {made_at} of wf.py.{end.split('wf.py.')[1]}"
    assert file.read_bytes() == before


@pytest.mark.parametrize(
    ("entity", "parameter", "value", "code", "said"),
    [
        ("l", "iterable", "5", "not_iterable", "loop() needs a list, and it was given 5."),
        ("l", "iterable", "s", "node_not_port", "loop() is given the node 's', not one of its"),
        ("c", "condition", "p", "node_not_port", "if_() is given the node 'p', not one of its"),
        (
            "c",
            "condition",
            "t.In",
            "invalid_source_direction",
            "t.In cannot give a value: it is an input of t.",
        ),
    ],
)
def test_an_edit_of_a_construct_writes_nothing_a_run_refuses(
    tmp_path: Path, entity: str, parameter: str, value: str, code: str, said: str
) -> None:
    file = _file(tmp_path, SOURCES + 't = Tag(tag="t")\nc = if_(True)\nl = loop([1])')
    before = file.read_bytes()
    edited = {"entity": entity, "parameterName": parameter, "newValue": value}
    reply = _edit(file, "updateNodeParameter", workflow="flow", **edited)
    assert (reply.status, (reply.diagnostic or {}).get("code")) == ("error", code), reply
    assert reply.message.startswith(said)
    assert file.read_bytes() == before


def test_an_edit_of_a_construct_writes_the_port_a_diagram_shows(tmp_path: Path) -> None:
    file = _file(tmp_path, SOURCES + "c = if_(True)")
    edited = {"entity": "c", "parameterName": "condition", "newValue": "p.Sent"}
    assert _edit(file, "updateNodeParameter", workflow="flow", **edited).status == "ok"
    assert _body(file).endswith("c = if_(p.Out)")


#: Two classes that write the port `Sent` each by a word of its own.
TWO_WORDS = "\n\n".join(
    f"""@task
class {name}:
    class Ports:
        {word} = Port[str](name="Sent", direction="out")

    @action(consumes={{}}, produces={{"{word}": 1}})
    def go(self) -> str:
        return "a"
"""
    for name, word in (("Va", "P"), ("Vb", "Q"))
)


@pytest.mark.parametrize(
    ("entity", "parameter"), [("c", "condition"), ("l", "iterable")], ids=["an-if", "a-loop"]
)
@pytest.mark.parametrize(
    "body",
    [
        "k = [Va()][0]\n{made}",
        "k = Va()\nif 1:\n    k = Vb()\n{made}",
        # The edit takes lines away above the second one.
        "k = Va()\n{made}\nif 1:\n    k = Vb()",
    ],
    ids=["not-read", "two-classes", "two-classes-one-below"],
)
def test_an_edit_of_a_construct_says_the_lines_of_a_port_that_is_not_read(
    tmp_path: Path, entity: str, parameter: str, body: str
) -> None:
    """Its lines are those of the file as the edit leaves it, and they are
    two, so nothing is said of giving each node a line."""
    head = f"from wfpy import Port, action, if_, loop, task, workflow\n\n\n{TWO_WORDS}\n\n"
    made = "c = if_(\n    [\n        1,\n    ]\n)\nl = loop(\n    [\n        1,\n    ]\n)"
    lines = "".join(f"    {line}\n" for line in body.format(made=made).split("\n"))
    file = tmp_path / "flow.py"
    file.write_text(f"{head}@workflow\ndef flow() -> None:\n{lines}")
    edited = {"entity": entity, "parameterName": parameter, "newValue": "k.Sent"}
    reply = _edit(file, "updateNodeParameter", workflow="flow", **edited)
    assert reply.status == "ok", reply.message
    after = file.read_text().splitlines()
    at = [number for number, line in enumerate(after, 1) if line.strip().startswith("k = ")]
    [said] = [w for w in reply.diagnostic["warnings"] if w["code"] == "port_not_read"]
    assert said["line"] == at[0]
    if len(at) == 1:
        assert said["message"].startswith(
            f"Changed, but wfpy cannot read how 'k' is made (line {at[0]}). The line says 'k.Sent'."
        )
    else:
        assert said["message"] == (
            f"Changed, but 'Sent' is 'k.P' for Va (line {at[0]}) and 'k.Q' for Vb (line {at[1]}), "
            "and the line says 'k.Sent'. Put one connection below each of those lines instead, "
            "with its own word."
        )


@pytest.mark.parametrize("call", ["if_(t.In)", "loop(t.In)"])
def test_an_input_port_given_to_a_construct_is_refused(tmp_path: Path, call: str) -> None:
    """The connection goes through `WorkflowGraph.connect`, as that of
    `connect(t.In, c.cond)`."""
    file = _file(tmp_path, SOURCES + f't = Tag(tag="t")\nc = {call}')
    with pytest.raises(ConnectionRefused, match="t.In"):
        _ran(file, tmp_path)


@pytest.mark.parametrize("call", ["if_()", "if_(None)", "loop()", "loop(None)"])
def test_a_call_with_nothing_written_is_connected(tmp_path: Path, call: str) -> None:
    file = _file(tmp_path, SOURCES + f'x = {call}\nconnect(p.Out, "Then")')
    source, port = ("p.Out", "cond") if call.startswith("if_") else ("s.Out", "iter")
    reply = _edit(file, "connect", workflow="flow", from_expr=source, to_expr=f"x.{port}")
    assert reply.status == "ok", reply.message
    assert not _sidecar(file).get("errors")
    assert _ran(file, tmp_path)["Then"] == [1]


@pytest.mark.parametrize(
    ("made", "parameter", "refused"),
    [
        ("c = if_()\nconnect(p.Out, c.cond)", "condition", True),
        ("c = loop()\nconnect(s.Out, c.iter)", "iterable", True),
        ("c = if_(p.Out)", "condition", False),
        ("c = if_(True)", "condition", False),
        ("c = if_()", "condition", False),
    ],
)
def test_a_value_written_beside_a_connection_is_refused(
    tmp_path: Path, made: str, parameter: str, refused: bool
) -> None:
    file = _file(tmp_path, SOURCES + made)
    before = file.read_text()
    reply = _edit(
        file,
        "updateNodeParameter",
        workflow="flow",
        entity="c",
        parameterName=parameter,
        newValue="False" if parameter == "condition" else "[]",
    )
    if refused:
        assert (reply.status, (reply.diagnostic or {})["code"]) == ("error", "two_sources")
        # The file has no condition: what is said is what `c` reads.
        producer, line = made.rpartition("(")[2].partition(",")[0], len(before.splitlines())
        assert reply.message == (
            f"c already reads {producer}. See line {line} of wf.py. It can have one or the other: "
            "take that connection out to write a value."
        )
        assert file.read_text() == before
        return
    # The value takes the place of the port, which is one argument still.
    assert reply.status == "ok", reply.message
    assert _body(file).split("\n")[-1] in ("c = if_(False)", "c = if_(condition=False)")
    _ran(file, tmp_path)


@pytest.mark.parametrize("call", ["if_", "loop"])
def test_a_construct_that_nothing_feeds_is_said(tmp_path: Path, call: str) -> None:
    """It was a ``TypeError`` for the argument: an editor leaves this state
    between two edits, so it runs, does nothing, and is said."""
    port = "cond" if call == "if_" else "iter"
    file = _file(tmp_path, SOURCES + f"c = {call}()")
    said = (
        f"{call}() has nothing to read, so it does nothing: connect a port to c.{port}, "
        f"or give it one ({call}(p.Out))."
    )
    with pytest.warns(UserWarning) as caught:
        _build_workflow_graph(_wf(file)._wfpy_workflow)
    line = len(file.read_text().splitlines())
    assert [(str(w.message), w.lineno) for w in caught] == [(said, line)]
    [node] = [n for n in _sidecar(file)["nodes"] if n["id"] == "c"]
    assert [d["message"] for d in _said(node)] == [said]
    for drawn in (_runtime(file), _static(tmp_path, SOURCES + f"c = {call}()")):
        [node] = [n for n in drawn["graph"]["nodes"] if n["label"] == "c"]
        [entry] = _said(node)
        assert (entry["code"], entry["message"]) == ("no_source", said)
        assert entry["location"]["line"] == line
    # Nothing is said where a value is written as None, nor where a line the
    # drawing does not read may feed it.
    quiet = _file(tmp_path, SOURCES + f"c = {call}(None)", "quiet")
    fed = _file(tmp_path, SOURCES + f"c = {call}()\nfor _ in [1]:\n    connect(p.Out, c.{port})")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for path in (quiet, fed):
            _build_workflow_graph(_wf(path)._wfpy_workflow)
            [node] = [n for n in _sidecar(path)["nodes"] if n["id"] == "c"]
            assert "no_source" not in [d["code"] for d in _said(node)]


@pytest.mark.parametrize(
    ("body", "value"),
    [
        ("c = if_(p.Out)", None),
        ("c = if_()\nconnect(p.Out, c.cond)", None),
        ("c = loop(s.Out)", None),
        ("c = if_(True)", ("condition", "True")),
        ("c = if_(condition=False)", ("condition", "False")),
        ("c = loop([1, 2])", ("iterable", "[1, 2]")),
    ],
)
def test_a_drawing_says_the_value_a_construct_is_written_with(
    tmp_path: Path, body: str, value: tuple[str, str] | None
) -> None:
    """And no value where there is none: an editor shows what is there, and
    showed `c: None` for an `if_` that reads a port."""
    file = _file(tmp_path, SOURCES + body)
    for drawn in (_runtime(file), _static(tmp_path, SOURCES + body)):
        [node] = [n for n in drawn["graph"]["nodes"] if n["label"] == "c"]
        held = {key: node["meta"][key] for key in ("condition", "iterable") if key in node["meta"]}
        assert held == dict([value] if value else [])


def test_a_drawing_looks_at_the_value_before_it_walks_the_body(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whether every run comes to a line is a walk of the whole body, once for
    each construct at each drawing: twenty `if_(True)` took 36 s."""
    from wfpy import _unread_blocks

    walks = 0
    walk = _unread_blocks._every_run_comes_to

    def counted(*args: Any) -> bool:
        nonlocal walks
        walks += 1
        return walk(*args)

    monkeypatch.setattr(_unread_blocks, "_every_run_comes_to", counted)
    _sidecar(_file(tmp_path, "\n".join(f"c{n} = if_(True)\nl{n} = loop([1])" for n in range(6))))
    assert walks == 0
    fed = "\n".join(f"c{n} = if_()\nconnect(p.Out, c{n}.cond)" for n in range(6))
    _sidecar(_file(tmp_path, SOURCES + fed))
    assert walks == 0
    # Two lines each, and no more for the drawing being made more than once.
    twice = "\n".join(f"c{n} = if_(True)\nconnect(p.Out, c{n}.cond)" for n in range(6))
    _sidecar(_file(tmp_path, SOURCES + twice))
    assert walks == 12


# ── A `loop` of the project's own ─────────────────────────────────────

OWN = """

@task
class Rep:
    n: int

    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value) -> object:
        return [value] * self.n


def loop(n):
    return Rep(n=n)


def if_(n):
    return Rep(n=n)
"""


@pytest.mark.parametrize("call", ["loop(2)", "steps.loop(2)", "if_(2)", "steps.if_(2)"])
@pytest.mark.parametrize("where", ["here", "imported"])
def test_a_loop_of_the_project_s_own_is_no_construct(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str, call: str
) -> None:
    if where == "here" and "." in call:
        pytest.skip("a function of the file has no module before it")
    head = HEAD.replace("guard, if_, loop, task", "guard, task")
    if where == "here":
        head = head.replace("\n\n@task", OWN + "\n\n@task", 1)
    else:
        (tmp_path / "steps.py").write_text("from wfpy import Port, action, task\n" + OWN)
        head = head.replace(
            "\n\n@task", "\nimport steps\nfrom steps import if_, loop\n\n\n@task", 1
        )
        monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "steps", raising=False)
    file = tmp_path / "wf.py"
    file.write_text(
        written(
            f'p = Send(values=[1])\nx = {call}\nconnect(p.Out, x.In)\nconnect(x.Out, "Seen")', head
        )
    )
    assert _ran(file, tmp_path) == {"Seen": [[1, 1]]}
    graph = _sidecar(file)
    # A node that a function of another file makes is said, whatever the
    # function is named; it is not said to be a construct.
    name = call.partition("(")[0]
    line = 1 + file.read_text().split("x = ")[0].count("\n")
    assert [said["message"] for said in graph.get("errors") or ()] == (
        []
        if where == "here"
        else [
            f"This drawing may lack the nodes of `{name}(...)` at line {line}: they are not read "
            "without running the file."
        ]
    )
    assert _shape_of_sidecar(graph)[0] == [n for n, _kind in _shape(_runtime(file))[0]]
    [node] = [n for n in graph["nodes"] if n["id"] == "x"]
    assert _said(node) == []
    before = file.read_text()
    reply = _edit(file, "deleteEdge", workflow="flow", from_expr="p.Out", to_expr="x.iter")
    assert reply.status == "error"
    assert file.read_text() == before


def test_a_method_named_loop_is_no_construct(tmp_path: Path) -> None:
    kit = "class Kit:\n    def loop(self, port: object) -> object:\n        return port\n"
    file = tmp_path / "wf.py"
    head = HEAD.replace("@task\nclass Send", kit + "\n\n@task\nclass Send", 1)
    file.write_text(written("kit = Kit()\np = Send(values=[1])\nx = kit.loop(p.Out)", head))
    assert _ran(file, tmp_path) == {}
    graph = _sidecar(file)
    assert graph["edges"] == [] and not graph.get("errors")


# ── Rows of the review ────────────────────────────────────────────────


def test_a_loop_goes_through_an_object_with_getitem_alone(tmp_path: Path) -> None:
    """Python goes through it, so a loop does, given or sent."""
    old = (
        "class Old:\n    def __getitem__(self, at: int) -> int:\n"
        "        if at > 1:\n            raise IndexError\n        return at\n"
    )
    head = HEAD.replace("@task\nclass Send", old + "\n\n@task\nclass Send", 1)
    for name, body in {
        "given": "l = loop(Old())" + BODY,
        "sent": "s = Send(values=[Old()])\nl = loop(s.Out)" + BODY,
    }.items():
        file = tmp_path / f"{name}.py"
        file.write_text(written(body, head))
        assert _ran(file, tmp_path) == {"Item": ["k0", "k1"]}


@pytest.mark.parametrize("name", ["c", "d"])
def test_the_edge_of_a_construct_of_two_names_is_deleted(tmp_path: Path, name: str) -> None:
    file = _file(tmp_path, 'p = Send(values=[0])\nc = d = if_(p.Out)\nconnect(c.result, "Seen")')
    reply = _edit(file, "deleteEdge", workflow="flow", from_expr="p.Out", to_expr=f"{name}.cond")
    assert reply.status == "ok", reply.message
    assert _body(file) == 'p = Send(values=[0])\nc = d = if_()\nconnect(c.result, "Seen")'


def test_a_port_of_a_type_the_source_does_not_tell_is_connected(tmp_path: Path) -> None:
    head = HEAD.replace("import wfpy\n", "import wfpy\nimport outside\n", 1)
    text = written("x = outside.Thing()\nc = if_(x.Res)", head)
    file = tmp_path / "wf.py"
    file.write_text(text)
    [edge] = _sidecar(file)["edges"]
    assert (edge["from"]["nodeId"], edge["from"]["port"]) == ("x", "Res")
    assert (edge["to"]["nodeId"], edge["to"]["port"]) == ("c", "cond")


@pytest.mark.parametrize("between", ["\n", "; "], ids=["two-lines", "one-line"])
def test_deleting_the_producer_of_two_constructs_empties_both(tmp_path: Path, between: str) -> None:
    file = _file(tmp_path, f"p = Send(values=[0])\nc = if_(p.Out){between}d = if_(p.Out)")
    reply = _edit(file, "deleteNode", workflow="flow", name="p")
    assert reply.status == "ok", reply.message
    assert _body(file) == f"c = if_(){between}d = if_()"


# ── A run stopped by what a loop was sent ─────────────────────────────


@pytest.mark.parametrize("workers", [1, 4])
def test_a_run_stopped_by_no_list_says_how_it_is_run_again(tmp_path: Path, workers: int) -> None:
    """Its record said to go on from the checkpoint, which stopped in the same
    place every time: the 5 waits on the loop's queue."""
    body = (
        "s = Send(values=[[1], 5])\nq = Send(values=[1, 2, 3])\n"
        'connect(q.Out, "Seen")\nl = loop(s.Out)'
    ) + BODY
    file = _file(tmp_path, body)
    with pytest.raises(TypeError, match="s.Out sent 5 to the loop l"):
        run(_wf(file), out_dir=str(tmp_path / "out-wf"), max_workers=workers)
    folder = _run_folder(tmp_path)
    error = json.loads((folder / "run.wf-run.json").read_text())["error"]
    assert error["resumeBy"] == "none"
    with pytest.raises(ValueError) as refused:
        run(_wf(file), out_dir=str(tmp_path / "again"), resume_from=str(folder))
    assert (
        "cannot be resumed: what s.Out sent to the loop l is no list, and it is still on the "
        "loop's queue, so the run would stop there again. Change what sends it, then run the "
        "workflow again from its start, or at a step before it was sent"
    ) in str(refused.value)
    # The step it names is the last before the 5 was sent: with a list in its
    # place the run ends, and from each step after it, it does not.
    at = error["resumableAtStep"]
    steps = len(json.loads((folder / "run.wf-queues.json").read_text())["steps"])
    # A Ctrl-C that comes as the loop stops prints the same step, and why.
    line = _stopped_line(
        RunStopped(folder, resume_by="none"), SimpleNamespace(file=str(file), workflow="flow")
    )
    assert "it cannot be continued (what s.Out sent to the loop l is no list" in line
    assert line.endswith(f"--at-step={at}")
    file.write_text(file.read_text().replace("[[1], 5]", "[[1], [2]]"))
    again = run(_wf(file), out_dir=str(tmp_path / "at"), resume_from=str(folder), at_step=at)
    assert {k: v for k, v in again.items() if v} == {"Item": ["k1", "k2"], "Seen": [1, 2, 3]}
    for later in range(at + 1, steps + 1):
        with pytest.raises(TypeError, match="sent 5 to the loop l"):
            run(_wf(file), out_dir=str(tmp_path / "on"), resume_from=str(folder), at_step=later)


#: The ways from `s`, which sends a list and then a 5, to the loop `l`.
TWICE = "s = Send(values=[[1], 5])\np = Send(values=[True, True])\nc = if_(p.Out)\n"
SIDE = "connect(s.Out, c.from_then)\n"
HANDED_ON = {
    "into-a-branch": TWICE
    + """with c.then:
    l = loop(s.Out)
    with l:
        k = Tag(tag="k")
        connect(l.item, k.In)
        connect(k.Out, "Item")""",
    "through-the-result": TWICE + SIDE + "l = loop(c.result)" + BODY,
    "through-two-results": TWICE
    + SIDE
    + "d = if_(c.result)\nconnect(c.result, d.from_then)\nl = loop(d.result)"
    + BODY,
    "out-of-a-nested-workflow": 'q = Send(values=[1])\nconnect(q.Out, "Seen")\n'
    "h = inside()\nl = loop(h.Res)" + BODY,
}
INSIDE = (
    '@workflow(outputs={"Res": object})\ndef inside() -> None:\n'
    + "".join(f"    {line}\n" for line in (TWICE + SIDE).splitlines())
    + '    connect(c.result, "Res")\n\n\n'
)


@pytest.mark.parametrize("row", HANDED_ON)
def test_the_step_named_is_before_the_node_that_made_the_value(tmp_path: Path, row: str) -> None:
    """An `if_` between the two makes nothing: a run again at a step that holds
    the firing of `s` is given the 5 again, whoever handed it on since."""
    file = tmp_path / "wf.py"
    file.write_text(written(HANDED_ON[row], HEAD + INSIDE), encoding="utf-8")
    with pytest.raises(TypeError, match="sent 5 to the loop l"):
        run(_wf(file), out_dir=str(tmp_path / "out-wf"), max_workers=1)
    folder = _run_folder(tmp_path)
    at = json.loads((folder / "run.wf-run.json").read_text())["error"]["resumableAtStep"]
    steps = json.loads((folder / "run.wf-queues.json").read_text())["steps"]
    sends = [n for n, step in enumerate(steps) if step["actorInstanceName"] in ("s", "h")]
    assert at == sends[-1]
    file.write_text(file.read_text().replace("[[1], 5]", "[[1], [2]]"))
    again = run(_wf(file), out_dir=str(tmp_path / "at"), resume_from=str(folder), at_step=at)
    assert again["Item"] == ["k1", "k2"]
    for later in range(at + 1, len(steps) + 1):
        with pytest.raises(TypeError, match="sent 5 to the loop l"):
            run(_wf(file), out_dir=str(tmp_path / "on"), resume_from=str(folder), at_step=later)


# ── A run of the earlier reading ─────────────────────────────────────


@pytest.mark.parametrize("at_step", [None, 1], ids=["checkpoint", "at-step"])
def test_a_run_of_the_earlier_reading_is_told_so(tmp_path: Path, at_step: int | None) -> None:
    """Its graph had no edge into `cond`: a build of the same version from
    before is refused as another build, never as a change of the wiring."""
    file = _file(
        tmp_path, "p, s = Send(values=[0]), Send(values=[5])\nc = if_(p.Out)\nl = loop(s.Out)"
    )
    before = _file(
        tmp_path, "p, s = Send(values=[0]), Send(values=[5])\nc = if_(True)\nl = loop([])", "old"
    )
    definition = _wf(before)._wfpy_workflow
    earlier = graph_fingerprint(build_plan(_build_workflow_graph(definition), definition))
    with pytest.raises(TypeError, match="s.Out sent 5 to the loop l"):
        _ran(file, tmp_path)
    folder = _run_folder(tmp_path)
    checkpoint = folder / "run.wf-checkpoint.json"
    held = json.loads(checkpoint.read_text())
    assert held["graph"] != earlier
    checkpoint.write_text(json.dumps({**held, "graph": earlier, "graphScheme": 2}))
    journal = folder / "run.wf-journal.jsonl"
    head, *rest = journal.read_text().splitlines()
    header = {**json.loads(head)["header"], "graph": earlier, "graphScheme": 2}
    journal.write_text("\n".join([json.dumps({"header": header}), *rest]) + "\n")
    with pytest.raises(ValueError) as refused:
        run(_wf(file), out_dir=str(tmp_path / "again"), resume_from=str(folder), at_step=at_step)
    said = str(refused.value)
    assert "made by another build of wfpy" in said
    assert "connects a port given to if_() or loop()" in said
    assert "changed since the run" not in said


def test_a_run_stopped_with_a_condition_on_its_queue_resumes(tmp_path: Path) -> None:
    """The port's queue is in the checkpoint as any other's."""
    fails = HEAD.replace(
        '        return f"{self.tag}{value!r}"',
        "        import pathlib\n\n"
        "        if not pathlib.Path(__file__).with_name('ready').exists():\n"
        "            raise RuntimeError('not ready')\n"
        '        return f"{self.tag}{value!r}"',
    )
    file = tmp_path / "wf.py"
    file.write_text(written("p = Send(values=[False])\nc = if_(p.Out)" + BRANCHES, fails))
    with pytest.raises(RuntimeError, match="not ready"):
        _ran(file, tmp_path)
    (tmp_path / "ready").write_text("")
    folder = _run_folder(tmp_path)
    again = run(_wf(file), out_dir=str(tmp_path / "again"), resume_from=str(folder))
    assert {k: v for k, v in again.items() if v} == {"Else": ["e'b'"]}
