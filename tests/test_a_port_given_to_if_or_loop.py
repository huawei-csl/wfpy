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
import warnings
from pathlib import Path
from typing import Any

import libcst as cst
import pytest

from wfpy import run
from wfpy._checkpoint_runtime import graph_fingerprint
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import export_graph_json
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
    connect(c.out, "Seen")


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
        's = Send(values=[[1], [2, 3]])\nl = loop(s.Out)\nc = if_(l.item)\nconnect(c.out, "Seen")'
        + BODY,
        "s = Send(values=[[1], [2, 3]])\nl = loop(); connect(s.Out, l.iter)\n"
        'c = if_(); connect(l.item, c.cond)\nconnect(c.out, "Seen")' + BODY,
        {"Item": ["k1", "k2", "k3"], "Seen": [1, 2, 3]},
    ),
    "a-construct-s-port": (
        "p = Send(values=[0])\nc0 = if_(p.Out)\nc = if_(c0.out)" + BRANCHES,
        "p = Send(values=[0])\nc0 = if_(); connect(p.Out, c0.cond)\n"
        "c = if_(); connect(c0.out, c.cond)" + BRANCHES,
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
        'p = Send(values=[0])\nc = if_(); connect(p.Out, c.cond); connect(c.out, "Seen")',
        {"Seen": [0]},
    ),
    "a-helper-that-returns-it": (
        "s = Send(values=[[6]])\nl = through(s.Out)" + BODY,
        "s = Send(values=[[6]])\nl = loop(); connect(s.Out, l.iter)" + BODY,
        {"Item": ["k6"]},
    ),
    "a-construct-made-in-a-connect": (
        'p = Send(values=[0])\nconnect(if_(p.Out).out, "Seen")',
        'p = Send(values=[0])\nc = if_(); connect(p.Out, c.cond); connect(c.out, "Seen")',
        {"Seen": [0]},
    ),
    "the-name-of-its-producer-again": (
        'x = Send(values=[0])\nx = if_(x.Out)\nconnect(x.out, "Seen")',
        'y = Send(values=[0])\nx = if_(); connect(y.Out, x.cond)\nconnect(x.out, "Seen")',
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
    """The queues with tokens on them in a failed run's checkpoint."""
    held = json.loads((folder / "run.wf-checkpoint.json").read_text())["plan"]["queues"]
    return {queue["id"]: len(queue["tokens"]) for queue in held if queue["tokens"]}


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


@pytest.mark.parametrize("wired", ["c = if_(n.{0})", "c = if_(None)\nconnect(n.{0}, c.cond)"])
@pytest.mark.parametrize("port", ["item", "out"])
def test_a_none_an_if_is_sent_is_false(tmp_path: Path, wired: str, port: str) -> None:
    """A task that gives None sends nothing; a loop sends an item that is
    None, and None from its `out` once it is done. Either was taken off its
    queue and no branch ran."""
    file = _file(tmp_path, "n = loop([None])\n" + wired.format(port) + BRANCHES)
    assert _ran(file, tmp_path) == {"Else": ["e'b'"]}
    nothing = _file(tmp_path, "p = Send(values=[None])\nc = if_(p.Out)" + BRANCHES, "nothing")
    assert _ran(nothing, tmp_path) == {}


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
    body = "p = Send(values=[0])\nfor c in [if_(p.Out)]:\n    pass\nconnect(c.out, 'Seen')"
    file = _file(tmp_path, body)
    assert _ran(file, tmp_path) == {"Seen": [0]}
    drawn = _shape(_runtime(file))
    assert (("p", "Sent"), ("c", "cond")) in [edge[:2] for edge in drawn[1]]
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
        'connect(c.out, "Seen")\nconnect(m.item, "Then")' + BODY,
    )
    assert _ran(file, tmp_path) == {"Item": ["k'v'"], "Then": ["x", "y"], "Seen": ["Go"]}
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
    either = _file(tmp_path, "p, q = Send(values=[0]), Send(values=[1])\nc = if_(p.Out or q.Out)")
    assert [e["code"] for e in _sidecar(either)["errors"]] == ["end_not_read"]


REFUSED = {
    "a-node": (
        "p = Send(values=[0])\nc = if_(p)",
        "if_() is given the node 'p', not one of its ports: give an output port (p.Out)",
        "node_not_port",
    ),
    "a-node-to-a-loop": (
        "p = Tag(tag='t')\nl = loop(p)",
        "loop() is given the node 'p', not one of its ports: give an output port (p.Out)",
        "node_not_port",
    ),
    "a-construct": (
        "l = loop([1])\nc = if_(l)",
        "if_() is given the node 'l', not one of its ports: give an output port (l.item, l.out)",
        "node_not_port",
    ),
    "a-nested-workflow": (
        "n = child()\nc = if_(n)",
        "if_() is given the node 'n', not one of its ports: give an output port (n.Res)",
        "node_not_port",
    ),
    "a-number-to-a-loop": (
        "l = loop(5)",
        "loop() is given int, not a list or another iterable: 5",
        "not_iterable",
    ),
    "a-bool-to-a-loop": (
        "l = loop(True)",
        "loop() is given bool, not a list or another iterable: True",
        "not_iterable",
    ),
}


@pytest.mark.parametrize("row", REFUSED)
def test_what_can_be_no_condition_is_refused_and_drawn_so(tmp_path: Path, row: str) -> None:
    body, message, code = REFUSED[row]
    file = _file(tmp_path, body)
    with pytest.raises(TypeError) as refused:
        _build_workflow_graph(_wf(file)._wfpy_workflow)
    assert str(refused.value) == message
    graph = _sidecar(file)
    assert graph["partial"] is True
    line = len(written(body).rstrip("\n").splitlines())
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
    kind = {"5": "int", "None": "NoneType", "1.5": "float"}[value]
    assert str(refused.value) == (
        f"l.iter was sent {kind}, not a list or another iterable: {value} (from s.item)"
    )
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
    for source, target in (("c.out", '"Seen"'), ("l.item", "t.In"), ("t.Out", '"Item"')):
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


GIVEN = (
    'p, s = Send(values=[0]), Send(values=[[1, 2]])\nc = if_(p.Out)  # by p\nconnect(c.out, "Seen")'
)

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
    assert said["details"]["line"] == len(written("").splitlines()) + 1


def test_deleting_and_renaming_its_producer_leave_a_file_that_runs(tmp_path: Path) -> None:
    file = _file(tmp_path, GIVEN)
    reply = _edit(file, "renameNode", workflow="flow", old="p", new="q")
    assert reply.status == "ok", reply.message
    assert "c = if_(q.Out)" in _body(file)
    assert _ran(file, tmp_path) == {"Seen": [0]}
    # `q, s = ...` is one line of two nodes, which the edit does not take.
    apart = _file(
        tmp_path,
        GIVEN.replace("p, s = Send(values=[0]), Send(values=[[1, 2]])", "p = Send(values=[0])"),
    )
    reply = _edit(apart, "deleteNode", workflow="flow", name="p")
    assert reply.status == "ok", reply.message
    assert _body(apart) == 'c = if_()  # by p\nconnect(c.out, "Seen")'
    assert _ran(apart, tmp_path) == {}


def test_a_port_a_construct_is_given_is_connected_to_a_rename_and_a_delete(tmp_path: Path) -> None:
    file = _file(tmp_path, "n = child()\nc = if_(n.Res)")
    refused = _edit(file, "deletePort", workflow="child", direction="output", portName="Res")
    assert (refused.status, (refused.diagnostic or {})["code"]) == ("error", "port_in_use")
    assert "delete its connections first" in str(refused.message)
    file = _file(
        tmp_path,
        'p = Send(values=[0])\nt = Tag(tag="t")\nconnect(p.Out, t.In)\n'
        'c = if_(t.Out)\nconnect(c.out, "Seen")',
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
    with pytest.raises(TypeError, match=r"l\.iter was sent int"):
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
