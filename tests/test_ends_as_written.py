"""An end of a connection is read as the file writes it, in every reading.

The runtime's graph, the drawing of a file that does not import
(`_static_plan`) and the sidecar's `exportGraph` join the same ports, whatever
way Python has to write an end; what only a run can say is not drawn, and the
graph says so. An edit takes an end by what a diagram shows, by its id or as an
expression, and by the side it is asked for. An action with a key that names no
port of its node's class is warned of, by a run and by the graph, and stops
nothing.
"""

from __future__ import annotations

import subprocess
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any

import libcst as cst
import pytest

import wfpy
from wfpy import run
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.partial import build_partial_graph
from wfpy.rewrite import RewriteEngine, RewriteError
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

UP = """
from wfpy import Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        return x.upper()

"""


def _file(folder: Path, body: str, name: str = "ends.py") -> str:
    path = folder / name
    path.write_text(UP + textwrap.dedent(body), encoding="utf-8")
    return str(path)


def _ask(path: str, op: str, workflow: str | None = "flow", **args: Any) -> Any:
    of = {"workflow": workflow} if workflow else {}
    return _handle_request({"file": path, "op": f"wfpy.{op}", "args": {**of, **args}})


def _run(path: str, **inputs: str) -> dict[str, Any]:
    flow = _find_workflows(_load_module(path))["flow"]
    return dict(run(flow, inputs, out_dir=Path(path).parent / "out"))


def _runtime(path: str) -> dict[str, Any]:
    flow = _find_workflows(_load_module(path))["flow"]
    return dict(export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"])


def _static(path: str) -> dict[str, Any]:
    document = static_graph_document(path, "flow", ImportError("not imported"))
    assert document is not None
    return dict(document["graph"], errors=document["errors"])


def _sidecar(path: str) -> dict[str, Any]:
    answer = _ask(path, "exportGraph")
    assert answer.status == "ok", answer.message
    return dict(answer.diagnostic["graph"])


def _drawn(graph: dict[str, Any]) -> tuple[list[str], list[str]]:
    """Every port of a graph (`a.Out`, and `"In"` for the workflow's own) and
    every edge by the two ports it joins: an end on no port of the graph
    fails."""
    names = {
        port["id"]: f'"{port["name"]}"'
        if node["kind"].startswith("wf-")
        else f"{node.get('label') or node['id']}.{port['name']}"
        for node in graph["nodes"]
        for port in node["ports"]
    }

    def end(value: Any) -> str:
        return names[value["portId"] if isinstance(value, dict) else value]

    return (
        sorted(names.values()),
        sorted(f"{end(edge['from'])} -> {end(edge['to'])}" for edge in graph["edges"]),
    )


# ── A string is the workflow's own port ────────────────────────────────

DOTTED = """
@workflow(
    inputs={"a.b": str, "up.In": str, "spare": str}, outputs={"R.x": str, "a.Out": str}
)
def flow():
    a = Up()
    up = Up()
"""


@pytest.mark.parametrize(
    ("body", "edges"),
    [
        (
            """
    connect("a.b", up.In)
    connect(up.Out, "R.x")
""",
            ['"a.b" -> up.In', 'up.Out -> "R.x"'],
        ),
        # A port of a node, in quotes: the workflow's, as a run makes it.
        (
            """
    connect("up.In", up.In)
    connect(up.Out, "a.Out")
""",
            ['"up.In" -> up.In', 'up.Out -> "a.Out"'],
        ),
        (
            """
    connect('a' '.b', up.In)
    connect(up.Out, \"\"\"R.x\"\"\")
""",
            ['"a.b" -> up.In', 'up.Out -> "R.x"'],
        ),
        (
            """
    wire("a.b", up.In)
    wire(up.Out, "R.x")
""",
            ['"a.b" -> up.In', 'up.Out -> "R.x"'],
        ),
    ],
    ids=["declared", "a node's port in quotes", "other quotes", "through a helper"],
)
def test_a_name_with_a_dot_is_a_port_of_the_workflow(
    tmp_path: Path, body: str, edges: list[str]
) -> None:
    helper = "\n\ndef wire(source, target):\n    connect(source, target)\n\n"
    path = _file(tmp_path, helper + DOTTED + body)

    readings = [_drawn(graph) for graph in (_runtime(path), _static(path), _sidecar(path))]

    assert readings[0] == readings[1] == readings[2]
    assert readings[0][1] == sorted(edges)
    source = edges[0].split('"')[1]
    assert ["X"] in _run(path, **{source: "x"}).values()


@pytest.mark.parametrize(
    "ends",
    [
        {"from_expr": '"a.b"', "to_expr": "up.In"},
        {"sourceId": "wf:a.b", "targetId": "n:up:p:In"},
        {"from_port": {"type": "workflow", "name": "a.b"}, "to_expr": "up.In"},
    ],
)
def test_a_port_with_a_dot_is_connected_and_deleted(tmp_path: Path, ends: dict[str, Any]) -> None:
    path = _file(tmp_path, DOTTED)
    before = Path(path).read_text(encoding="utf-8")

    checked = _ask(path, "checkConnection", **ends)
    assert checked.status == "ok", checked.message
    assert checked.diagnostic["sourceExpr"] == '"a.b"'
    assert _ask(path, "connect", **ends).status == "ok"
    assert 'connect("a.b", up.In)' in Path(path).read_text(encoding="utf-8")
    assert _ask(path, "connect", **ends).diagnostic["code"] == "duplicate_connection"

    assert _ask(path, "deleteEdge", from_expr='"a.b"', to_expr="up.In").status == "ok"
    assert Path(path).read_text(encoding="utf-8") == before


def test_an_expression_with_a_dot_is_the_port_of_a_node(tmp_path: Path) -> None:
    """Without its quotes `up.In` is Python for the node's port, and `b.c`
    for a node there is none of, whatever the workflow's ports are named."""
    path = _file(tmp_path, DOTTED.replace('"spare"', '"b.c"'))
    refused = _ask(path, "connect", from_expr="b.c", to_expr="up.In")
    assert (refused.status, refused.message) == ("error", "unknown node: b")
    assert _ask(path, "connect", from_expr="a.Out", to_expr="up.In").status == "ok"
    assert "connect(a.Out, up.In)" in Path(path).read_text(encoding="utf-8")


def test_a_failed_connection_from_a_port_with_a_dot_marks_the_other_end(tmp_path: Path) -> None:
    """`wfpy plan --best-effort` marks the node whose port there is none of,
    and draws nothing on the node `a` for the port `a.b`."""
    path = _file(tmp_path, DOTTED + '    connect("a.b", up.Nope)\n')
    with pytest.raises(AttributeError) as raised:
        _runtime(path)

    graph = build_partial_graph(path, "flow", raised.value)["graph"]

    marked = {node["label"]: node for node in graph["nodes"]}
    assert marked["up"]["meta"]["isErrored"]
    assert not (marked["a"].get("meta") or {}).get("isErrored")
    assert [port["name"] for port in marked["a"]["ports"]] == ["In", "Out"]
    assert graph["edges"] == []


# ── A port given by `getattr` ──────────────────────────────────────────

FLOW = """
@workflow(inputs={"Go": str}, outputs={"R": str})
def flow():
    a = Up()
    b = Up()
"""

WIRE = """

def wire(source, target):
    connect(source, target)

"""

ODD = """

@workflow(inputs={"a-b": str}, outputs={"c.d": str})
def child():
    up = Up()
    connect("a-b", up.In)
    connect(up.Out, "c.d")

"""

NAMED = """

@task
class Named:
    class Ports:
        A = Port[str](direction="in", name="X")
        B = Port[str](direction="out", name="X")

    @action(consumes={"X": 1}, produces={"X": 1})
    def go(self, x: str) -> str:
        return x.upper()

"""


@pytest.mark.parametrize(
    ("above", "body", "edges"),
    [
        (
            "",
            """
    connect("Go", getattr(a, "In"))
    connect(getattr(a, "Out"), b.In)
    connect(getattr(b, "O" "ut", None), "R")
""",
            ['"Go" -> a.In', "a.Out -> b.In", 'b.Out -> "R"'],
        ),
        (
            "",
            """
    connect("Go", getattr(c := Up(), "In"))
    connect(c.Out, a.In)
    connect(getattr(Up(), "Out"), b.In)
    connect(a.Out, "R")
""",
            [
                '"Go" -> c.In',
                "c.Out -> a.In",
                "up_3.Out -> b.In",
                'a.Out -> "R"',
            ],
        ),
        (
            WIRE,
            """
    wire("Go", getattr(a, "In"))
    wire(getattr(a, "Out"), "R")
""",
            ['"Go" -> a.In', 'a.Out -> "R"'],
        ),
        (
            ODD,
            """
    n = child()
    connect("Go", getattr(n, "a-b"))
    connect(getattr(n, "c.d"), "R")
""",
            ['"Go" -> n.a-b', 'n.c.d -> "R"'],
        ),
        (
            NAMED,
            """
    n = Named()
    connect("Go", getattr(n, "A"))
    connect(getattr(n, "B"), "R")
""",
            ['"Go" -> n.X', 'n.X -> "R"'],
        ),
    ],
    ids=["plain", "a node made there", "through a helper", "no plain name", "name="],
)
def test_getattr_of_a_literal_name_is_that_port(
    tmp_path: Path, above: str, body: str, edges: list[str]
) -> None:
    path = _file(tmp_path, above + FLOW + body)

    readings = [_drawn(graph) for graph in (_runtime(path), _static(path), _sidecar(path))]

    assert readings[0] == readings[1] == readings[2]
    assert readings[0][1] == sorted(edges)
    assert _run(path, Go="x")["R"][0] == "X"
    assert "end_not_read" not in str(_sidecar(path))


@pytest.mark.parametrize(
    ("line", "text", "nodes"),
    [
        ('connect(getattr(a, "O" + "ut"), b.In)', 'getattr(a, "O" + "ut")', ["a", "b"]),
        ('connect("Go", getattr(a, NAME))', "getattr(a, NAME)", ["a"]),
        ('connect(ends["x"], b.In)', 'ends["x"]', ["b"]),
        ("connect(src, b.In)", "src", ["b"]),
        ('connect(f"{GO}", b.In)', 'f"{GO}"', ["b"]),
        ('wire(f"{GO}", b.In)', 'f"{GO}"', ["b"]),
        ('connect(a.Out if GO else b.Out, "R")', "a.Out if GO else b.Out", []),
        ('connect(getattr(a if GO else b, "Out"), "R")', 'getattr(a if GO else b, "Out")', []),
        ('connect(getattr(c := a, "Out"), "R")', 'getattr(c := a, "Out")', []),
        ('connect(ends["x"], src)', 'ends["x"]` and `src', []),
    ],
)
def test_an_end_only_a_run_can_say_is_not_drawn_and_said(
    tmp_path: Path, line: str, text: str, nodes: list[str]
) -> None:
    made = """    ends = {"x": a.Out}
    src = b.In if "src)" in LINE and "ends" in LINE else a.Out
"""
    names = f"\nNAME = 'In'\nGO = 'Go'\nLINE = {line!r}\n"
    path = _file(tmp_path, names + WIRE + FLOW + made + f"    {line}\n")
    written = Path(path).read_text(encoding="utf-8").splitlines()
    at = written.index(f"    {line}") + 1
    if line.startswith("wire"):
        at = written.index("    connect(source, target)") + 1
    assert len(_drawn(_runtime(path))[1]) == 1

    says = "say" if " and " in text else "says"
    why = f"is not drawn: `{text}` {says} which port only when the file runs."
    for graph, flags in ((_static(path), "meta"), (_sidecar(path), "metadata")):
        assert _drawn(graph)[1] == []
        ports = [n["ports"][0]["name"] for n in graph["nodes"] if n["kind"].startswith("wf-")]
        assert ports == ["Go", "R"]  # none is made of the text
        said = [e for e in graph["errors"] if e.get("code") == "end_not_read"]
        assert [(e["severity"], e["message"]) for e in said] == [
            ("warning", f"The connection at line {at} {why}")
        ]
        assert (said[0].get("location") or said[0])["line"] == at
        assert {
            node.get("label") or node["id"]: [d["message"] for d in node[flags]["diagnostics"]]
            for node in graph["nodes"]
            if (node.get(flags) or {}).get("diagnostics")
        } == {name: [f"The connection of this node at line {at} {why}"] for name in nodes}


NO_PORT = """
import contextlib

from wfpy import if_, loop


@task
class Sink:
    class Ports:
        In = Port[str](direction="in")

    @action(consumes={"In": 1})
    def go(self, x: str) -> None:
        pass


@task
class Heir(Up):
    pass


@workflow(inputs={"X": str}, outputs={"Y": str})
def kid():
    k = Up()
    connect("X", k.In)
    connect(k.Out, "Y")


def its_input(kind):
    return lambda: kind().In


@its_input
@task
class Odd(Up):
    pass


def wire(x):
    connect("Go", x)


def later(x):
    x = x.In
    connect("Go", x)


def maybe(x, stop):
    if stop:
        return
    connect("Go", x)


@workflow(inputs={"Go": str}, outputs={"R": str})
def flow():
    a = Up()
    b = Up()
    many = [1]
    LINE
    connect("Go", b.In)
    connect(b.Out, "R")
"""


#: wfpy's `connect` under other names, and helpers that call it.
CONNECTS = """
import wfpy
import wfpy as w
from wfpy import connect as link

joined = link
read_of = wfpy.connect


def short(x):
    connect(x.Out, to="R")


def by(x, given):
    given(x.Out, to="R")


"""


def _errored(nodes: list[dict[str, Any]], noted: str) -> dict[str, str]:
    """The nodes marked with an error, each with what it says; `noted` is where
    the sidecar's graph and the document keep it."""
    return {
        node.get("label", node["id"]): node[noted]["errorMessage"]
        for node in nodes
        if (node.get(noted) or {}).get("isErrored")
    }


def _refusals(graph: dict[str, Any]) -> list[dict[str, Any]]:
    """The errors of a graph, without what it only warns of (`with loop([1]):`,
    whose construct it does not draw)."""
    return [error for error in graph["errors"] if error.get("severity") != "warning"]


def _refused_by_a_run(path: str) -> str | None:
    with pytest.raises(TypeError) as raised:
        _runtime(path)
    return str(raised.value)


@pytest.mark.parametrize(
    ("line", "node"),
    [
        ('connect("Go", a)', "a"),
        ('connect(a, "R")', "a"),
        ("connect(a, b)", "a"),
        ("connect(a.Out, b)", "b"),
        ('connect(target=a, source="Go")', "a"),
        ('other = a; connect("Go", other)', "a"),
        ('connect("Go", other := a)', "a"),
        ('_hidden = Up(); connect("Go", _hidden)', "_hidden"),
        ('s = Sink(); connect(s, "R")', "s"),
        ('h = Heir(); connect(h, "R")', "h"),
        ('k = kid(); connect("Go", k)', "k"),
        ('connect("Go", Up())', None),
        ('connect("Go", kid())', None),
        ("wire(a)", "a"),
        ('turns = loop([1]); connect("Go", turns)', "turns"),
        ('asked = if_("Go"); connect(asked, "R")', "asked"),
        ('with loop([1]):\n        connect("Go", a)', "a"),
        ('asked = if_("Go")\n    with asked.then:\n        connect("Go", a)', "a"),
        ('connect("Go", 3)', None),
        ("connect(None, a.In)", None),
        ('connect(b"Go", a.In)', None),
    ],
)
def test_an_end_that_is_no_port_is_said_as_a_run_refuses_it(
    tmp_path: Path, line: str, node: str | None
) -> None:
    path = _file(tmp_path, NAMED + NO_PORT.replace("LINE", line))
    refusal = _refused_by_a_run(path)
    of_a_node = "is the node" in str(refusal)

    graph = _sidecar(path)
    # A `with loop([1]):` is a call that is not read: a warning beside it.
    (said,) = [entry for entry in graph["errors"] if entry["severity"] == "error"]
    assert graph["partial"] is True
    assert (said["severity"], said["message"]) == ("error", refusal)
    assert said["code"] == ("node_not_port" if of_a_node else "not_a_port")
    wrong = "x)" if line == "wire(a)" else line.rpartition("\n")[2].strip()
    assert (
        wrong in Path(path).read_text(encoding="utf-8").splitlines()[said["location"]["line"] - 1]
    )
    # A run gives a node held by no public name its class's, numbered.
    node = "up_2" if node == "_hidden" else node
    assert _errored(graph["nodes"], "metadata") == ({node: refusal} if node else {})
    document = _static(path)
    assert [e["message"] for e in _refusals(document)][1:] == [refusal]
    if node not in ("turns", "asked"):  # the document marks no `if_` or `loop`
        assert _errored(document["nodes"], "meta") == ({node: refusal} if node else {})


@pytest.mark.parametrize(
    ("line", "nodes"),
    [
        ("connect(a.Out, to=b.In)", ["a", "b"]),
        ("connect(source=a.Out, to=b.In)", ["a", "b"]),
        ("connect(a.Out, source=b.In)", ["a", "b"]),
        ("connect(a.Out, b.In, a.In)", ["a", "b"]),
        ("connect(b.In)", ["b"]),
        ('connect(getattr(a, "Out"), to="R")', ["a"]),
        ('connect("Go", to="R")', []),
        ("connect()", []),
        ("short(b)", ["b"]),
        ("with loop([1]):\n        connect(a.Out, to=b.In)", ["a", "b"]),
        # By another name, and with what it gives back kept.
        ("wfpy.connect(a.Out, to=b.In)", ["a", "b"]),
        ("w.connect(b.In)", ["b"]),
        ("link(a.Out, b.In, a.In)", ["a", "b"]),
        ("joined(a.Out, to=b.In)", ["a", "b"]),
        ("read_of(a.Out, to=b.In)", ["a", "b"]),
        ("c = connect(a.Out, to=b.In)", ["a", "b"]),
        ("c = d = connect(a.Out, to=b.In)", ["a", "b"]),
        ("c: object = wfpy.connect(b.In)", ["b"]),
        ("c, d = 1, link(a.Out, to=b.In)", ["a", "b"]),
        ('kept = {}; kept["c"] = connect(b.In)', ["b"]),
        ("c = short(b)", ["b"]),
        ("by(b, link)", ["b"]),
    ],
)
def test_a_connection_of_no_source_and_target_is_said_as_a_run_refuses_it(
    tmp_path: Path, line: str, nodes: list[str]
) -> None:
    """It is not drawn, and the graph says why."""
    text = NO_PORT.replace("LINE", line)
    path = _file(tmp_path, NAMED + CONNECTS + text)
    refusal = _refused_by_a_run(path)
    assert str(refusal).startswith("connect() ")

    graph = _sidecar(path)
    (said,) = _refusals(graph)
    assert graph["partial"] is True
    assert (said["severity"], said["message"]) == ("error", refusal)
    assert said["code"] == "wrong_arguments"
    wrong = line.rpartition("\n")[2].strip()
    if "(b)" in line or line.startswith("by("):
        wrong = 'given(x.Out, to="R")' if line.startswith("by(") else 'connect(x.Out, to="R")'
    written = Path(path).read_text(encoding="utf-8").splitlines()
    assert written[said["location"]["line"] - 1].strip() == wrong
    assert len(graph["edges"]) == 2

    document = _static(path)
    assert [e["message"] for e in _refusals(document)][1:] == [refusal]
    flagged = dict.fromkeys(nodes, refusal)
    assert _errored(graph["nodes"], "metadata") == flagged
    assert _errored(document["nodes"], "meta") == flagged


@pytest.mark.parametrize(
    "line",
    [
        "def connect(x, to): pass\n    connect(a.Out, to=b.In)",
        "if many: return\n    connect(a.Out, to=b.In)",
        "with contextlib.suppress(TypeError):\n        connect(a.Out, to=b.In)",
        "connect(*[a.Out, b.In])",
        "connect(a.Out, *[b.In])",
        'connect(a.Out, **{"target": b.In})',
        "connect(source=a.Out, target=b.In)",
        "c = connect(a.Out, b.In)",
        "wfpy.connect(source=a.Out, target=b.In)",
        "def link(x, to): pass\n    link(a.Out, to=b.In)",
        "import sqlite3 as wfpy; db = wfpy.connect(':memory:', timeout=1.0); db.close()",
        "with contextlib.suppress(TypeError):\n        c = connect(a.Out, to=b.In)",
        "print(a, sep='')",
    ],
)
def test_no_arguments_a_run_takes_are_said_to_be_refused(tmp_path: Path, line: str) -> None:
    text = NO_PORT.replace("LINE", line).replace('    connect("Go", b.In)\n', "")
    if "def connect" in line:  # the workflow's other connection is that one's too
        text = text.replace('    connect(b.Out, "R")\n', "")
    path = _file(tmp_path, NAMED + CONNECTS + text)
    _runtime(path)
    graph = _sidecar(path)
    assert not graph.get("partial")
    assert {e["severity"] for e in graph.get("errors") or []} <= {"warning"}


@pytest.mark.parametrize(
    ("above", "line"),
    [
        ("def link(x, to): pass", "link(a.Out, to=b.In)"),
        ("link = other", "link(a.Out, to=b.In)"),
        ("if True: link = other", "link(a.Out, to=b.In)"),
        ("near = connect; near = other", "near(a.Out, to=b.In)"),
        ("near = other\nif False: near = connect", "near(a.Out, to=b.In)"),
        ("near, more = other, connect", "near(a.Out, to=b.In)"),
        ("near = other", "near(a.Out, to=b.In)"),
        ("near = (lambda given: other)(connect)", "near(a.Out, to=b.In)"),
        ("near = {'connect': other}['connect']", "near(a.Out, to=b.In)"),
        ("import sqlite3", "db = sqlite3.connect(':memory:', timeout=1.0); db.close()"),
        ("from sqlite3 import connect as link", "link(':memory:', timeout=1.0).close()"),
        ("wfpy.connect = other", "wfpy.connect(a.Out, to=b.In)"),
        ("w.connect = other", "c = wfpy.connect(a.Out, to=b.In)"),
        ("wfpy.connect = other; from wfpy import connect as link", "link(a.Out, to=b.In)"),
        ("setattr(wfpy, 'connect', other)", "wfpy.connect(a.Out, to=b.In)"),
        (
            "from unittest import mock; mock.patch('wfpy.connect', other).start()",
            "w.connect(a.Out, to=b.In)",
        ),
    ],
)
def test_a_connect_the_file_does_not_show_to_be_wfpys_is_left_to_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, above: str, line: str
) -> None:
    """The workflow runs."""
    monkeypatch.setattr(wfpy, "connect", wfpy.connect)  # as it was, after the file's
    text = NO_PORT.replace("LINE", line).replace('    connect("Go", b.In)\n', "")
    names = f"{CONNECTS}def other(x, to): pass\n\n\n{above}\n\n\n"
    path = _file(tmp_path, NAMED + names + text)
    _runtime(path)
    graph = _sidecar(path)
    assert not graph.get("partial")
    assert {e["severity"] for e in graph.get("errors") or []} <= {"warning"}


@pytest.mark.parametrize(
    ("line", "text"),
    [
        ('connect("Go", Up)', "type: Up"),
        ('connect("Go", kid)', "function: kid"),
        ('connect("Go", [a.In])', "list: [a.In]"),
        ('connect("Go", (a.In, b.In))', "tuple: (a.In, b.In)"),
        ('connect("Go", lambda: a.In)', "function: lambda: a.In"),
    ],
)
def test_an_end_that_is_no_port_is_said_by_its_text(tmp_path: Path, line: str, text: str) -> None:
    """Where the run shows the value it holds."""
    path = _file(tmp_path, NAMED + NO_PORT.replace("LINE", line))
    says = "connect() target must be a port (node.Port) or a workflow port name, not "
    assert str(_refused_by_a_run(path)).startswith(says + text.partition(" ")[0])
    assert [e["message"] for e in _sidecar(path)["errors"]] == [says + text]


@pytest.mark.parametrize(
    "line",
    [
        'a = a.In; connect("Go", a)',
        'if many: a = a.In\n    connect("Go", a)',
        'for a in [a.In]: pass\n    connect("Go", a)',
        'if many: a = a.In\n    other = a; connect("Go", other)',
        'odd = Odd(); connect("Go", odd)',
        'connect("Go", Odd())',
        "later(a)",
        "maybe(a, many)",
        'if many: return\n    connect("Go", a)',
        'with contextlib.suppress(TypeError):\n        connect("Go", a)',
        'def connect(x, y): pass\n    connect("Go", a)',
        'connect("Go", a.In if many else b.In)',
    ],
)
def test_no_end_a_run_takes_is_said_to_be_refused(tmp_path: Path, line: str) -> None:
    text = NO_PORT.replace("LINE", line)
    if "def connect" in line:  # the workflow's other connections are that one's too
        text = text.replace('    connect("Go", b.In)\n    connect(b.Out, "R")\n', "")
    path = _file(tmp_path, NAMED + text)
    _runtime(path)
    graph = _sidecar(path)
    assert not graph.get("partial")
    assert {e["severity"] for e in graph.get("errors") or []} <= {"warning"}


def test_an_end_of_no_name_is_drawn_as_a_run_draws_it(tmp_path: Path) -> None:
    line = 'connect("", a.In); connect(a.Out, "")'
    text = NAMED + NO_PORT.replace("LINE", line)
    for keyword in ("inputs", "outputs"):
        text = text.replace(f"{keyword}={{", f'{keyword}={{"": str, ')
    path = _file(tmp_path, text)
    readings = [_drawn(graph) for graph in (_runtime(path), _static(path), _sidecar(path))]
    assert readings[0] == readings[1] == readings[2]
    assert '"" -> a.In' in readings[0][1] and 'a.Out -> ""' in readings[0][1]
    assert "errors" not in _sidecar(path)


def test_a_string_is_a_port_though_a_local_has_its_name(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        """
        @workflow
        def flow():
            a = Up()
            connect("a", a.In)
        """,
    )
    readings = [_drawn(graph) for graph in (_runtime(path), _static(path), _sidecar(path))]
    assert readings[0] == readings[1] == readings[2] == (['"a"', "a.In", "a.Out"], ['"a" -> a.In'])


BY_GETATTR = (
    FLOW
    + """    NAME = "In"
    connect("Go", getattr(a, NAME))
    connect(getattr(a, "Out"), b.In)
    connect(b.Out, "R")
"""
)


def test_the_edits_find_a_connection_written_with_getattr(tmp_path: Path) -> None:
    for source in ("a.Out", "getattr(a, 'Out')"):
        path = _file(tmp_path, BY_GETATTR)
        ends = {"from_expr": source, "to_expr": "b.In"}
        for op in ("checkConnection", "connect"):
            assert _ask(path, op, **ends).diagnostic["code"] == "duplicate_connection"

        assert _ask(path, "deleteEdge", **ends).status == "ok"
        text = Path(path).read_text(encoding="utf-8")
        assert "b.In" not in text and "getattr(a, NAME)" in text

    path = _file(tmp_path, BY_GETATTR)
    assert _ask(path, "renameNode", old="a", new="first").status == "ok"
    text = Path(path).read_text(encoding="utf-8")
    assert "getattr(first, NAME)" in text and 'getattr(first, "Out")' in text

    assert _ask(path, "deleteNode", name="first").status == "ok"
    assert "getattr" not in Path(path).read_text(encoding="utf-8")
    assert _drawn(_runtime(path))[1] == ['b.Out -> "R"']


def test_an_end_given_with_getattr_is_written_as_that_port(tmp_path: Path) -> None:
    path = _file(tmp_path, FLOW)
    refused = _ask(path, "connect", from_expr='getattr(a, "Nope")', to_expr="b.In")
    assert (refused.status, refused.diagnostic["code"]) == ("error", "port_not_found")
    assert _ask(path, "connect", from_expr='getattr(a, "Out")', to_expr="b.In").status == "ok"
    assert "    connect(a.Out, b.In)\n" in Path(path).read_text(encoding="utf-8")

    # The one way to write a port whose name is no plain word.
    path = _file(tmp_path, ODD + FLOW + "    n = child()\n")
    ends = {"from_expr": 'getattr(n, "c.d")', "to_expr": '"R"'}
    answer = _ask(path, "connect", **ends)
    assert answer.status == "ok", answer.message
    assert '    connect(getattr(n, "c.d"), "R")\n' in Path(path).read_text(encoding="utf-8")
    assert _ask(path, "connect", **ends).diagnostic["code"] == "duplicate_connection"


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
def test_getattr_of_no_node_is_refused_as_an_unknown_node(tmp_path: Path, op: str) -> None:
    """The node of `getattr(x, "Out")` is `x`: refused where the workflow
    binds no `x`, and connected below the line that makes it."""
    path = _file(
        tmp_path,
        """
        @workflow(inputs={"In": str}, outputs={"R": str})
        def flow():
            b = Up()
            connect("In", b.In)
            a: Up = Up()
        """,
    )
    before = Path(path).read_text(encoding="utf-8")
    refused = _ask(path, op, from_expr='getattr(x, "Out")', to_expr="a.In")
    assert (refused.status, refused.message) == ("error", "unknown node: x")
    engine = RewriteEngine(path, cst.parse_module(before), before)
    with pytest.raises(RewriteError, match="unknown node: x"):
        engine.connect(from_expr='getattr(x, "Out")', to_expr="a.In")
    assert Path(path).read_text(encoding="utf-8") == before
    answer = _ask(path, op, from_expr="b.Out", to_expr='getattr(a, "In")')
    assert (answer.status, (answer.diagnostic or {}).get("warnings")) == ("ok", None)
    if op == "connect":
        assert "b.Out -> a.In" in _drawn(_runtime(path))[1]


def test_a_name_python_cannot_write_is_no_subtraction(tmp_path: Path) -> None:
    """Of a class the source does not hold, one connection names the port."""
    path = _file(
        tmp_path,
        """
        from not_installed import enhance


        @workflow
        def flow():
            n = enhance()
            b = Up()
            connect(getattr(n, "a-b"), "R")
        """,
    )
    before = Path(path).read_text(encoding="utf-8")
    spec = {"type": "actor", "actor": "n", "port": "a-b"}
    for end in ({"from_port": spec}, {"sourceId": "n:n:p:a-b"}):
        answer = _ask(path, "connect", **end, to_expr="b.In")
        assert (answer.status, answer.diagnostic["code"]) == ("error", "invalid_expression")
        assert answer.message.endswith("with getattr(n, 'a-b')")
    assert Path(path).read_text(encoding="utf-8") == before
    assert _ask(path, "deleteEdge", from_expr="n.a-b", to_expr='"R"').status == "ok"
    assert "getattr" not in Path(path).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    "line",
    ['connect(getattr(a, "Nope"), b.In)', "connect(target=b.In, source=a.Nope)"],
)
def test_a_failed_connection_marks_its_node_however_it_is_written(
    tmp_path: Path, line: str
) -> None:
    path = _file(tmp_path, FLOW + f"    {line}\n")
    with pytest.raises(AttributeError) as raised:
        _runtime(path)

    graph = build_partial_graph(path, "flow", raised.value)["graph"]

    marked = {node["label"]: bool(node["meta"].get("isErrored")) for node in graph["nodes"]}
    assert marked == {"a": True, "b": False}
    [edge] = graph["edges"]
    assert edge["meta"]["isErrored"]
    assert (edge["fromNode"][-2:], edge["toNode"][-2:]) == (":a", ":b")


# ── A key of an action's consumes and produces ─────────────────────────

SHOWN = """
@task
class Shown:
    class Ports:
        A = Port[str](direction="in", name="X")
        B = Port[str](direction="in")
        C = Port[str](direction="out", name="Y")
        D = Port[str](direction="out")

    @action(consumes=CONSUMES, produces=PRODUCES)
    def go(self, x: str, b: str) -> dict:
        return RETURNS


@workflow(inputs={"In": str, "Other": str}, outputs={"R": str, "S": str})
def flow():
    n = Shown()
    connect("In", n.A)
    connect("Other", n.B)
    connect(n.C, "R")
    connect(n.D, "S")
"""


def _keys(
    consumes: str = '{"X": 1, "B": 1}',
    produces: str = '{"Y": 1, "D": 1}',
    returns: str = '{"Y": x, "D": b}',
) -> str:
    text = SHOWN.replace("CONSUMES", consumes).replace("PRODUCES", produces)
    return text.replace("RETURNS", returns)


@pytest.mark.parametrize(
    "keys",
    [
        {},
        {"consumes": '{"A": 1, "B": 1}'},
        {"produces": '{"C": 1, "D": 1}'},
        {"returns": '{"C": x, "D": b}'},
        {"produces": '{"C": 1, "D": 1}', "returns": '{"C": x, "D": b}'},
        {"produces": '{"C": 1, "D": 1}', "returns": "(x, b)"},
    ],
    ids=["names", "consumes", "produces", "returned", "both", "a tuple"],
)
def test_a_key_of_an_action_is_the_ports_name_or_its_attribute(
    tmp_path: Path, keys: dict[str, str], capfd: pytest.CaptureFixture[str]
) -> None:
    path = _file(tmp_path, _keys(**keys))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        outputs = _run(path, In="x", Other="b")
    assert outputs == {"R": ["x"], "S": ["b"]}
    assert "went nowhere" not in capfd.readouterr().out


def test_a_key_that_is_a_name_is_not_another_ports_attribute(tmp_path: Path) -> None:
    """`B` of `A = Port(name="B")` beside `B = Port(name="A")` is the port
    named so, as before attributes were read."""
    path = _file(
        tmp_path,
        """
        @task
        class Crossed:
            class Ports:
                A = Port[str](direction="in", name="B")
                B = Port[str](direction="in", name="A")
                Out = Port[str](direction="out")

            @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
            def go(self, a: str, b: str) -> str:
                return a + b


        @workflow(inputs={"One": str, "Two": str}, outputs={"R": str})
        def flow():
            n = Crossed()
            connect("One", n.A)
            connect("Two", n.B)
            connect(n.Out, "R")
        """,
    )
    assert _run(path, One="1", Two="2") == {"R": ["21"]}


def test_a_returned_key_that_is_a_name_is_not_another_ports_attribute(tmp_path: Path) -> None:
    """The same of a dict that gives one of two ports: `C` is the port named
    so, whose attribute is `D`."""
    text = _keys(produces='{"C": 1, "D": 1}', returns='{"C": x}')
    text = text.replace('direction="out")', 'direction="out", name="C")').replace('"Y"', '"D"')
    assert _run(_file(tmp_path, text), In="x", Other="b") == {"R": None, "S": ["x"]}


def _said_of_keys(graph: dict[str, Any], flags: str, node: str = "n") -> list[tuple[str, str, int]]:
    """What a graph says of the keys of a node's actions, on the node; nowhere
    is it an error."""
    found = next(n for n in graph["nodes"] if (n.get("label") or n["id"]) == node)
    said = [
        d for d in (found.get(flags) or {}).get("diagnostics") or [] if d["code"] == "action_key"
    ]
    assert not (found.get(flags) or {}).get("isErrored")
    assert not graph.get("partial")
    assert "can never fire" not in str(graph.get("errors") or [])
    return [(d["severity"], d["message"], d["location"]["line"]) for d in said]


@pytest.mark.parametrize(
    ("consumes", "words"),
    [
        (
            '{"Nope": 1, "B": 1}',
            "Shown.go can never fire: Shown has no port 'Nope'. "
            "Its input ports are 'X' (or 'A') and 'B'.",
        ),
        (
            '{"D": 1}',
            "Shown.go can never fire: 'D' is an output port of Shown. "
            "Its input ports are 'X' (or 'A') and 'B'.",
        ),
        (
            '{"C": 1}',
            "Shown.go can never fire: 'C' is an output port of Shown. "
            "Its input ports are 'X' (or 'A') and 'B'.",
        ),
        (
            '{"A": 1, "X": 1}',
            "Shown.go can never fire: consumes names the port 'X' twice, as 'X' and as 'A'. "
            "Write it once.",
        ),
    ],
    ids=["none", "an output", "an output by its attribute", "twice"],
)
def test_a_node_whose_action_reads_no_port_of_its_is_warned_of(
    tmp_path: Path, consumes: str, words: str
) -> None:
    """Once a class, at the action's line, in the run's words and in the
    drawings': the node waits, and the run goes on. Of the class alone, which
    is made, nothing is said."""
    text = _keys(consumes=consumes)
    path = _file(tmp_path, text.replace("    n = Shown()\n", "    n = Shown()\n    m = Shown()\n"))
    line = _line_of(path, "@action(consumes={", last=True)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _load_module(path)
    with pytest.warns(UserWarning) as warned:
        assert _run(path, In="x", Other="b") == {"R": None, "S": None}
    assert {(w.filename, w.lineno, str(w.message)) for w in warned} == {(path, line, words)}
    assert _said_of_keys(_sidecar(path), "metadata") == [("warning", words, line)]
    assert _said_of_keys(_static(path), "meta") == [("warning", words, line)]

    ended = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "run", path, "-i", "In=x"],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert (ended.returncode, ended.stderr.count(words)) == (0, 1), ended.stderr


def _line_of(path: str, text: str, last: bool = False) -> int:
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    found = [at for at, line in enumerate(lines, 1) if text in line]
    return found[-1 if last else 0]


BASE = """
@task
class Base:
    @action(consumes={"In": 1}, produces={"Named": 1})
    def go(self, x: str) -> str:
        return x.upper()


@task
class Kid(Base):
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out", name="Named")


@workflow(inputs={"Go": str}, outputs={"R": str})
def flow():
    k = MADE()
"""


def test_an_action_of_a_base_may_name_the_ports_of_a_subclass(tmp_path: Path) -> None:
    """A base class that is a task runs by the ports of the class of the
    node: nothing is said of the base alone, nor in a drawing."""
    joined = '    connect("Go", k.In)\n    connect(k.Out, "R")\n'
    path = _file(tmp_path, BASE.replace("MADE", "Kid") + joined)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _run(path, Go="x") == {"R": ["X"]}
    for graph in (_static(path), _sidecar(path)):
        assert "action_key" not in str(graph)
        assert _drawn(graph)[1] == ['"Go" -> k.In', 'k.Named -> "R"']

    # The base itself, as a node, waits for a port it does not have.
    path = _file(tmp_path, BASE.replace("MADE", "Base"))
    words = (
        "Base.go can never fire: Base has no port 'In'. "
        "Base has no input port: declare one in its class Ports."
    )
    with pytest.warns(UserWarning) as warned:
        _runtime(path)
    assert words in [str(w.message) for w in warned]
    assert words in [message for _s, message, _l in _said_of_keys(_sidecar(path), "metadata", "k")]

    # Its keys, held to the ports of a subclass that has others.
    path = _file(tmp_path, BASE.replace("MADE", "Kid").replace("        In = ", "        Text = "))
    words = (
        "Kid.go can never fire: Kid has no port 'In'. Its input port is 'Text'. "
        "The action is written in Base."
    )
    with pytest.warns(UserWarning) as warned:
        _runtime(path)
    assert [str(w.message) for w in warned] == [words]
    assert [m for _s, m, _l in _said_of_keys(_sidecar(path), "metadata", "k")] == [words]


RESETS = """
class Resets:
    @action(consumes={"Reset": 1}, produces={})
    def reset(self, _: str) -> None:
        self._n = 0


@task
class Count(Resets):
    _n: int = 0

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        self._n += 1
        if x == "boom" and not MENDED:
            raise RuntimeError("boom")
        return f"{x}{self._n}"


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    c = Count()
    connect("In", c.In)
    connect(c.Out, "Out")
"""

FEWER = """
@task
class Merge:
    class Ports:
        A = Port[str](direction="in")
        B = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"A": 1}, produces={"Out": 1})
    def one(self, x: str) -> str:
        return "a:" + x

    @action(consumes={"B": 1}, produces={"Out": 1})
    def two(self, x: str) -> str:
        return "b:" + x


@task
class OnlyA(Merge):
    class Ports:
        A = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    c = OnlyA()
    connect("In", c.A)
    connect(c.Out, "Out")
"""


@pytest.mark.parametrize(
    ("body", "gives", "words"),
    [
        (
            RESETS.replace("MENDED", "True"),
            "hi1",
            "Count.reset can never fire: Count has no port 'Reset'. Its input port is 'In'. "
            "The action is written in Resets.",
        ),
        (
            FEWER,
            "a:hi",
            "OnlyA.two can never fire: OnlyA has no port 'B'. Its input port is 'A'. "
            "The action is written in Merge.",
        ),
    ],
    ids=["a mixin", "fewer ports than its base"],
)
def test_a_node_with_an_action_for_a_port_it_does_not_have_runs(
    tmp_path: Path, body: str, gives: str, words: str
) -> None:
    """Its other actions fire, and the result is whole."""
    path = _file(tmp_path, body)
    with pytest.warns(UserWarning) as warned:
        assert _run(path, In="hi") == {"Out": [gives]}
    assert [str(w.message) for w in warned] == [words]
    assert [m for _s, m, _l in _said_of_keys(_sidecar(path), "metadata", "c")] == [words]


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_a_failed_run_of_a_node_with_such_an_action_resumes(tmp_path: Path) -> None:
    path = _file(tmp_path, RESETS.replace("MENDED", "False"))
    flow = _find_workflows(_load_module(path))["flow"]
    with pytest.raises(RuntimeError, match="boom"):
        run(flow, {"In": "boom"}, out_dir=tmp_path / "out")
    (checkpoint,) = (tmp_path / "out").rglob("run.wf-checkpoint.json")
    path = _file(tmp_path, RESETS.replace("MENDED", "True"))
    mended = _find_workflows(_load_module(path))["flow"]
    again = run(mended, {}, out_dir=tmp_path / "again", resume_from=checkpoint)
    assert dict(again)["Out"] in (["boom1"], ["boom2"])


PARENT = """

@workflow(inputs={"Go": str})
def flow():
    c = child()
    connect("Go", c.In)
"""


def test_a_node_of_a_nested_workflow_is_held_to_its_keys(tmp_path: Path) -> None:
    child = _keys(consumes='{"Nope": 1}').replace("def flow():", "def child():")
    path = _file(tmp_path, child + PARENT)
    with pytest.warns(UserWarning, match="^Shown.go can never fire: Shown has no port 'Nope'."):
        _run(path, Go="x")


PORTS = """    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
"""
GO = """    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x): return x
"""
OLD = """    @action(consumes={"Old": 1}, produces={"Out": 1})
    def old(self, x): return x
"""
MADE = """
@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    n = T()
    connect("In", n.In)
    connect(n.Out, "Out")
"""
BASED = "@task\nclass B:\n" + PORTS + OLD
EXTRA = 'Port[str](direction="in")'

#: Forms of a class with an action `old` for a port `Old`, and whether the
#: drawing says that it can never fire: a run does wherever the drawing does.
FORMS = {
    "its own": (f"@task\nclass T:\n{PORTS}{GO}{OLD}", True),
    "of a base": (f"{BASED}@task\nclass T(B):\n{PORTS}{GO}", True),
    "of a mixin": (f"class B:\n{OLD}@task\nclass T(B):\n{PORTS}{GO}", True),
    "of a base of a base": (f"{BASED}class C(B): pass\n@task\nclass T(C):\n{GO}", True),
    "a base's, None in the class": (f"{BASED}@task\nclass T(B):\n    old = None\n{GO}", True),
    "a base's, a method in the class": (
        f"{BASED}@task\nclass T(B):\n    def old(self): ...\n{GO}",
        True,
    ),
    "wfpy by another name": (
        f"import wfpy as w\n@w.task\nclass T:\n{PORTS}{GO}{OLD.replace('@action', '@w.action')}",
        True,
    ),
    "an action by another name": (
        "from wfpy import action as act\n"
        f"@task\nclass T:\n{PORTS}{GO}{OLD.replace('@action', '@act')}",
        True,
    ),
    "a guard above it": (
        "from wfpy import guard\n"
        f"@task\nclass T:\n{PORTS}{GO}    @guard(lambda self, x: True)\n{OLD}",
        True,
    ),
    "made good by an action of another name": (
        f"from wfpy import action as act\n{BASED}@task\nclass T(B):\n"
        + GO.replace("@action", "@act").replace("go", "old"),
        False,
    ),
    "a port a decorator adds": (
        f"def more(c):\n    c.Ports.Old = {EXTRA}\n    return c\n"
        f"@task\n@more\nclass T:\n{PORTS}{GO}{OLD}",
        False,
    ),
    "a port a base's decorator adds": (
        f"def more(c):\n    c.Ports.Old = {EXTRA}\n    return c\n"
        f"@more\nclass B:\n{PORTS}{OLD}@task\nclass T(B):\n{GO}",
        False,
    ),
    "a port a base class adds": (
        f"class B:\n    def __init_subclass__(cls): cls.Ports.Old = {EXTRA}\n"
        f"@task\nclass T(B):\n{PORTS}{GO}{OLD}",
        False,
    ),
    "a port a metaclass adds": (
        "class M(type):\n    def __init__(cls, *a, **k):\n"
        f"        cls.Ports.Old = {EXTRA}\n@task\nclass T(metaclass=M):\n{PORTS}{GO}{OLD}",
        False,
    ),
    "a port a line below its base adds": (
        f"class B:\n{PORTS}{OLD}B.Ports.Old = {EXTRA}\n@task\nclass T(B):\n{GO}",
        False,
    ),
    "a port setattr adds": (
        f"class B:\n{PORTS}{OLD}setattr(B.Ports, 'Old', {EXTRA})\n@task\nclass T(B):\n{GO}",
        False,
    ),
    "a port a decorator of Ports adds": (
        f"def more(c):\n    c.Old = {EXTRA}\n    return c\n"
        f"@task\nclass T:\n    @more\n{PORTS}{GO}{OLD}",
        False,
    ),
    "del below it": (f"@task\nclass T:\n{PORTS}{OLD}    del old\n{GO}", False),
    "del of a base's": (f"{BASED}del B.old\n@task\nclass T(B):\n{GO}", False),
    "None below it": (f"@task\nclass T:\n{PORTS}{OLD}    old = None\n{GO}", False),
    "a base's, another's in its place": (
        f"{BASED}class C:\n{GO}@task\nclass T(B):\n    old = C.go\n",
        False,
    ),
    "under a decorator of the file": (
        f"def bare(f): return f.__wrapped__ if 0 else (lambda s, x: x)\n"
        f"@task\nclass T:\n{PORTS}{GO}    @bare\n{OLD}",
        False,
    ),
    "in an if of the class": (
        f"@task\nclass T:\n{PORTS}{GO}    if 0:\n" + textwrap.indent(OLD, "    "),
        False,
    ),
    "a class in place of it": (
        f"@task\nclass T:\n{PORTS}{GO}{OLD}\nclass _U:\n{PORTS}{GO}T = task(_U)\n",
        False,
    ),
    "two classes of the name": (
        "try:\n    import nope_nope\nexcept ImportError:\n    @task\n    class T:\n"
        + textwrap.indent(PORTS + GO, "    ")
        + "else:\n    @task\n    class T:\n"
        + textwrap.indent(PORTS + GO + OLD, "    "),
        False,
    ),
    "a base outside the project": (
        f"from abc import ABC\n@task\nclass T(ABC):\n{PORTS}{GO}{OLD}",
        False,
    ),
    "one of two bases": (
        f"class B:\n{OLD}class C: ...\n@task\nclass T(C, B):\n{PORTS}{GO}",
        False,
    ),
    "an action that is not wfpy's": (
        "def action(**_): return lambda f: f\n"
        f"@task\nclass T:\n{PORTS}{OLD}    def action(self, x) -> str: return x\n",
        False,
    ),
    "keys by a name": (
        f'KEYS = {{"Old": 1}}\n@task\nclass T:\n{PORTS}{GO}{OLD}'.replace('{"Old": 1},', "KEYS,"),
        False,
    ),
}


@pytest.mark.parametrize("form", FORMS)
def test_a_drawing_says_of_a_key_only_what_a_run_says(tmp_path: Path, form: str) -> None:
    """Of a class the source does not wholly tell, nothing."""
    body, says = FORMS[form]
    path = _file(tmp_path, body + MADE)
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        _runtime(path)
    ran = {(str(w.message), w.lineno) for w in warned if "never fire" in str(w.message)}
    drawn = {(message, line) for _s, message, line in _said_of_keys(_sidecar(path), "metadata")}
    assert drawn == {(m, line) for _s, m, line in _said_of_keys(_static(path), "meta")}
    assert drawn <= ran
    assert bool(drawn) == says, ran


def test_a_drawing_says_nothing_of_a_class_the_workflow_binds(tmp_path: Path) -> None:
    """`T` of the workflow's own body hides the module's."""
    inner = textwrap.indent(f"@task\nclass T:\n{PORTS}{GO}", "    ")
    body = f"@task\nclass T:\n{PORTS}{GO}{OLD}{MADE}".replace(
        "def flow():\n", f"def flow():\n{inner}"
    )
    assert "action_key" not in str(_sidecar(_file(tmp_path, body)))


def test_a_drawing_says_nothing_of_keys_it_cannot_read(tmp_path: Path) -> None:
    """What only a run knows: keys or a port's name written by a name, an
    action that a second one of its name or another decorator takes away."""
    wrong = _keys(consumes='{"Nope": 1}')
    at_action = "    @action(consumes={"
    assert "action_key" in str(_sidecar(_file(tmp_path, wrong)))
    for above, old, new in (
        ('KEYS = {"X": 1, "B": 1}\n', '{"Nope": 1}', "KEYS"),
        ('KEYS = {"X": 1, "B": 1}\n', '{"Nope": 1}', "{**KEYS}"),
        ('NAME = "Nope"\n', 'direction="in", name="X"', 'direction="in", name=NAME'),
        ("", "@workflow(", "    def go(self): ...\n\n\n@workflow("),
        ("", "@workflow(", "    go = None\n\n\n@workflow("),
        ("def other(made): ...\n", at_action, f"    @other\n{at_action}"),
    ):
        assert old in wrong
        path = _file(tmp_path, above + wrong.replace(old, new, 1))
        assert "action_key" not in str(_sidecar(path)), new


def test_a_node_that_runs_no_action_is_not_held_to_its_keys(tmp_path: Path) -> None:
    """An agent fires by its transport, so an action of its class with such
    a key takes nothing from it."""
    text = _keys(consumes='{"Nope": 1}').replace("@task", '@agent(transport="mock")')
    path = _file(tmp_path, "from wfpy import agent\n" + text)
    assert [n["label"] for n in _runtime(path)["nodes"] if n["label"] == "n"]
    for graph in (_static(path), _sidecar(path)):
        assert "action_key" not in str(graph)


def test_a_warning_of_a_key_may_be_made_an_error(tmp_path: Path) -> None:
    path = _file(tmp_path, _keys(produces='{"Nope": 1, "D": 1}'))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(UserWarning, match="^Shown.go: produces=.'Nope': 1. names no port"):
            _runtime(path)


@pytest.mark.parametrize(
    ("produces", "words"),
    [
        (
            '{"Nope": 1, "D": 1}',
            "Shown.go: produces={'Nope': 1} names no port of Shown. "
            "Its output ports are 'Y' (or 'C') and 'D'.",
        ),
        (
            '{"C": 1, "Y": 1}',
            "Shown.go: produces names the port 'Y' twice, as 'Y' and as 'C'. Write it once.",
        ),
    ],
)
def test_a_key_of_produces_that_names_no_output_is_warned_of(
    tmp_path: Path, produces: str, words: str
) -> None:
    """The action fires and its other ports are served, so it stays."""
    path = _file(tmp_path, _keys(produces=produces))
    with pytest.warns(UserWarning) as warned:
        assert _run(path, In="x", Other="b")
    assert [(w.lineno, str(w.message)) for w in warned if "produces" in str(w.message)] == [
        (_line_of(path, "@action(consumes={", last=True), words)
    ]
    for graph, flags in ((_static(path), "meta"), (_sidecar(path), "metadata")):
        node = next(n for n in graph["nodes"] if (n.get("label") or n["id"]) == "n")
        assert [(d["severity"], d["message"]) for d in node[flags]["diagnostics"]] == [
            ("warning", words)
        ]
        assert not node[flags].get("isErrored")


def test_a_port_of_no_direction_an_action_reads_is_said_nothing_of(tmp_path: Path) -> None:
    """`Report` is an output by its name, and the action reads it. No key is
    faulted; the connection into it says what to write."""
    text = """
        @task
        class Reader:
            class Ports:
                Report = Port[str]()
                Out = Port[str](direction="out")

            @action(consumes={"Report": 1}, produces={"Out": 1})
            def go(self, text: str) -> str:
                return text


        @workflow(inputs={"In": str}, outputs={"R": str})
        def flow():
            n = Reader()
            connect("In", n.Report)
            connect(n.Out, "R")
        """
    path = _file(tmp_path, text)
    with pytest.raises(ValueError, match=r'n\.Report cannot take a value.*direction="in"'):
        _run(path, In="x")
    assert "action_key" not in str(_sidecar(path))
    path = _file(tmp_path, text.replace("Port[str]()", 'Port[str](direction="in")'))
    assert _run(path, In="x") == {"R": ["x"]}
    assert "action_key" not in str(_sidecar(path))


def test_the_edits_read_an_actions_keys_as_a_run_does(tmp_path: Path) -> None:
    """A port is found by the key that is its name as by the one that is its
    attribute, and a word that is another port's name stays."""
    path = _file(tmp_path, _keys(consumes='{"A": 1, "B": 1}'))
    for name, action_key in (("A", "read"), ("C", "written")):
        answer = _ask(path, "deleteEntityPort", None, entityType="Shown", portName=name)
        assert answer.diagnostic["code"] == "port_in_use"
        assert f"is {action_key} by action 'go'" in answer.message

    assert (
        _ask(path, "renamePort", None, entity="Shown", portName="A", newValue="First").status
        == "ok"
    )
    assert (
        _ask(path, "renamePort", None, entity="Shown", portName="C", newValue="Last").status == "ok"
    )
    text = Path(path).read_text(encoding="utf-8")
    assert '@action(consumes={"First": 1, "B": 1}, produces={"Y": 1, "D": 1})' in text
    assert 'return {"Y": x, "D": b}' in text
    assert _run(path, In="x", Other="b") == {"R": ["x"], "S": ["b"]}

    # The output `A` is the port of the attribute `D`.
    crossed = _keys('{"A": 1, "B": 1}', '{"Y": 1, "A": 1}', '{"Y": x, "A": b}')
    crossed = crossed.replace("D = Port[str](", 'D = Port[str](name="A", ')
    path = _file(tmp_path, crossed)
    assert _run(path, In="x", Other="b") == {"R": ["x"], "S": ["b"]}
    of = {"entity": "Shown", "portName": "A", "portDirection": "input"}
    answer = _ask(path, "renamePort", None, **of, newValue="First")
    assert answer.status == "ok", answer.message
    text = Path(path).read_text(encoding="utf-8")
    assert '@action(consumes={"First": 1, "B": 1}, produces={"Y": 1, "A": 1})' in text
    assert 'return {"Y": x, "A": b}' in text
    assert _run(path, In="x", Other="b") == {"R": ["x"], "S": ["b"]}


# ── The ends of an edit ────────────────────────────────────────────────

CROSSED = (
    NAMED
    + """
@task
class Crossed:
    class Ports:
        A = Port[str](direction="in", name="B")
        B = Port[str](direction="in", name="A")
        Out = Port[str](direction="out")

    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
    def go(self, a: str, b: str) -> str:
        return a + b

"""
    + ODD
    + """
@workflow(inputs={"Go": str, "a.b": str, "R": str}, outputs={"R": str})
def flow():
    a = Up()
    n = Named()
    x = Crossed()
    c = child()
    connect("Go", a.In)
    connect("a.b", n.A)
    connect(a.Out, x.A)
    connect(a.Out, x.B)
    connect(n.B, getattr(c, "a-b"))
    connect(getattr(c, "c.d"), "R")
    connect(n.A, a.Out)
"""
)


def test_a_connection_is_deleted_by_the_ids_of_its_ends(tmp_path: Path) -> None:
    """Each of them, and that one alone: two names that stand crossed, a
    name with a dot, one no Python word is, an end the wrong way round."""
    path = _file(tmp_path, CROSSED)
    whole = Path(path).read_text(encoding="utf-8")
    edges = _sidecar(path)["edges"]
    assert len(edges) == 7
    for edge in edges:
        line = whole.splitlines()[edge["location"]["line"] - 1]
        for source, target in (("sourceId", "targetId"), ("from_expr", "to_expr")):
            ids = {source: edge["from"]["portId"], target: edge["to"]["portId"]}
            answer = _ask(path, "deleteEdge", **ids)
            assert answer.status == "ok", (answer.message, line)
            left = Path(path).read_text(encoding="utf-8")
            assert left == whole.replace(line + "\n", ""), line
            Path(path).write_text(whole, encoding="utf-8")


def test_a_connection_is_deleted_by_its_ports(tmp_path: Path) -> None:
    path = _file(tmp_path, CROSSED)
    a_out = {"type": "actor", "actor": "a", "port": "Out"}
    # The name a diagram shows: `B` is the attribute `A`.
    shown = {"type": "actor", "actor": "x", "port": "B"}
    assert _ask(path, "deleteEdge", from_port=a_out, to_port=shown).status == "ok"
    text = Path(path).read_text(encoding="utf-8")
    assert "connect(a.Out, x.A)" not in text and "connect(a.Out, x.B)" in text

    dotted = {"type": "workflow", "name": "a.b"}
    assert _ask(path, "deleteEdge", from_port=dotted, to_expr="n.A").status == "ok"
    assert 'connect("a.b", n.A)' not in Path(path).read_text(encoding="utf-8")


#: A line with a connection on it, what of it `deleteEdge` leaves, and what the
#: file then gives.
ON_ONE_LINE = [
    ('a = Up(); connect("Go", a.In)', "a = Up()", None),
    ('a = Up(); connect("Go", a.In);', "a = Up();", None),
    ('a = Up(); connect("Go", a.In)  # fed', "a = Up()  # fed", None),
    ('a = Up() ; connect("Go", a.In) ; b = Up()', "a = Up() ; b = Up()", None),
    ('connect("Go", a.In); connect(a.Out, "S")', 'connect(a.Out, "S")', None),
    ('connect(a.Out, "S"); connect("Go", a.In)', 'connect(a.Out, "S")', None),
    ('connect("Go", a.In); connect("Go", a.In)', 'connect("Go", a.In)', "HI"),
    ('connect("Go", a.In); connect("Go", b.In)', 'connect("Go", b.In)', None),
    ('connect("Go", a.In)', None, None),
    ('connect("Go", a.In)  # fed', None, None),
]


@pytest.mark.parametrize("form", ["ids", "ports", "expressions"])
@pytest.mark.parametrize(("line", "left", "gives"), ON_ONE_LINE)
def test_a_deletion_leaves_what_else_is_on_its_line(
    tmp_path: Path, line: str, left: str | None, gives: str | None, form: str
) -> None:
    made = "" if line.startswith("a = ") else "    a = Up()\n"
    path = _file(
        tmp_path,
        '\n@workflow(inputs={"Go": str}, outputs={"R": str, "S": str, "T": str})\ndef flow():\n'
        f"{made}    b, c = Up(), Up()\n    # what goes in\n    {line}\n    # what comes out\n"
        '    connect(a.Out, "R")\n    connect("Go", c.In)\n    connect(c.Out, "T")\n',
    )
    before = Path(path).read_text(encoding="utf-8")
    ends: dict[str, Any] = {
        "ids": {"sourceId": "wf:Go", "targetId": "n:a:p:In"},
        "ports": {"from_port": _own("Go"), "to_port": _actor("a", "In")},
        "expressions": {"from_expr": '"Go"', "to_expr": "a.In"},
    }[form]
    answer = _ask(path, "deleteEdge", **ends)
    assert answer.status == "ok", answer.message
    # The comment above a line that goes is the line's own.
    whole = f"    # what goes in\n    {line}\n"
    expected = before.replace(whole, "" if left is None else whole.replace(line, left))
    assert Path(path).read_text(encoding="utf-8") == expected
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        given = _run(path, Go="hi")
    assert (given["R"], given["T"]) == ([gives] if gives else None, ["HI"])


@pytest.mark.parametrize(
    ("line", "left"),
    [
        ("b = Up(); a = Up()", "b = Up()"),
        ('a = Up(); connect("Go", a.In); b = Up()', "b = Up()"),
        ('b = Up(); a = Up(); connect("Go", a.In)  # both', "b = Up()  # both"),
    ],
)
def test_a_deleted_node_leaves_what_else_is_on_its_line(
    tmp_path: Path, line: str, left: str
) -> None:
    path = _file(
        tmp_path,
        '\n@workflow(inputs={"Go": str}, outputs={"R": str})\ndef flow():\n'
        f'    {line}\n    connect("Go", b.In)\n    connect(b.Out, "R")\n',
    )
    before = Path(path).read_text(encoding="utf-8")
    assert _ask(path, "deleteNode", name="a").status == "ok"
    assert Path(path).read_text(encoding="utf-8") == before.replace(line, left)
    assert _run(path, Go="hi") == {"R": ["HI"]}


def test_a_deletion_that_names_no_connection_writes_nothing(tmp_path: Path) -> None:
    path = _file(tmp_path, CROSSED)
    before = Path(path).read_text(encoding="utf-8")
    for ends, code in (
        ({"sourceId": "n:a:p:Out", "targetId": "n:n:p:A"}, "edge_not_found"),
        ({"sourceId": "wf:in:R", "targetId": "n:a:p:In"}, "edge_not_found"),
        ({"sourceId": "n:a:p:Out"}, "parse_error"),
        # By its names, `x.A` may be either.
        ({"from_expr": "a.Out", "to_expr": "x.A"}, "ambiguous_port"),
    ):
        answer = _ask(path, "deleteEdge", **ends)
        assert (answer.status, answer.diagnostic["code"]) == ("error", code), ends
    assert Path(path).read_text(encoding="utf-8") == before


def test_a_deletion_that_may_mean_two_of_one_line_writes_nothing(tmp_path: Path) -> None:
    on_one = "    connect(a.Out, x.A); connect(a.Out, x.B)\n"
    lines = "    connect(a.Out, x.A)\n    connect(a.Out, x.B)\n"
    path = _file(tmp_path, CROSSED.replace(lines, on_one))
    before = Path(path).read_text(encoding="utf-8")
    assert on_one in before
    answer = _ask(path, "deleteEdge", from_expr="a.Out", to_expr="x.A")
    assert (answer.status, answer.diagnostic["code"]) == ("error", "ambiguous_port")
    at = _line_of(path, "connect(a.Out, x.A)")
    assert f"either of two connections (line {at})" in str(answer.message)
    assert Path(path).read_text(encoding="utf-8") == before


TWO_OF_A_NAME = """
@workflow(inputs={"Go": str, "Both": str}, outputs={"R": str, "Both": str})
def flow():
    a = Up()
    b = Up()
    connect("Go", a.In)
    connect(a.Out, "R")
    connect("Both", b.In)
    connect(b.Out, "Both")
"""


@pytest.mark.parametrize(
    ("source", "target", "gone"),
    [
        ("wf:Go", "n:a:p:In", 'connect("Go", a.In)'),
        ("wf:in:Go", "n:a:p:In", 'connect("Go", a.In)'),
        ("wf:input:Go", "n:a:in:p:In", 'connect("Go", a.In)'),
        # `Go` is no output, `a.In` no output, `R` no input.
        ("wf:out:Go", "n:a:p:In", None),
        ("wf:output:Go", "n:a:p:In", None),
        ("wf:Go", "n:a:out:p:In", None),
        ("n:a:in:p:Out", "wf:R", None),
        ("n:a:p:Out", "wf:in:R", None),
        # Each of two ports of one name has the connections of its side.
        ("wf:in:Both", "n:b:p:In", 'connect("Both", b.In)'),
        ("wf:out:Both", "n:b:p:In", None),
        ("n:b:p:Out", "wf:out:Both", 'connect(b.Out, "Both")'),
        ("n:b:p:Out", "wf:in:Both", None),
    ],
)
def test_an_id_of_a_side_its_port_does_not_have_names_no_connection(
    tmp_path: Path, source: str, target: str, gone: str | None
) -> None:
    path = _file(tmp_path, TWO_OF_A_NAME)
    before = Path(path).read_text(encoding="utf-8")
    answer = _ask(path, "deleteEdge", sourceId=source, targetId=target)
    if gone is None:
        assert (answer.status, answer.diagnostic["code"]) == ("error", "edge_not_found")
        assert Path(path).read_text(encoding="utf-8") == before
    else:
        assert answer.status == "ok", answer.message
        assert Path(path).read_text(encoding="utf-8") == before.replace(f"    {gone}\n", "")


@pytest.mark.parametrize(
    ("line", "turned"),
    [
        ('connect(a.Out, "R")', 'connect("R", a.Out)'),
        ('connect("Go", a.In)', 'connect(a.In, "Go")'),
        ('connect("Go", a.In)', 'connect("R", a.In)'),
        ('connect(a.Out, "R")', "connect(b.In, a.Out)"),
        ('connect(b.Out, "Both")', 'connect("Both", a.Out)'),
    ],
)
def test_every_connection_of_a_graph_is_deleted_by_its_ids(
    tmp_path: Path, line: str, turned: str
) -> None:
    """One the wrong way round too: the ids of its ends say the sides it is
    drawn on."""
    path = _file(tmp_path, TWO_OF_A_NAME.replace(line, turned))
    before = Path(path).read_text(encoding="utf-8")
    gone = set()
    for edge in _sidecar(path)["edges"]:
        ids = {"sourceId": edge["from"]["portId"], "targetId": edge["to"]["portId"]}
        answer = _ask(path, "deleteEdge", **ids)
        assert answer.status == "ok", (ids, answer.message)
        left = Path(path).read_text(encoding="utf-8").splitlines()
        gone |= {text.strip() for text in before.splitlines() if text not in left}
        Path(path).write_text(before, encoding="utf-8")
    assert len(gone) == 4 and turned in gone


SIDES = """
@workflow(inputs={"Go": str, "in:Text": str, "Both": str}, outputs={"R": str, "Both": str})
def flow():
    a = Up()
    n = Named()
"""


def _actor(actor: str, port: str) -> dict[str, str]:
    return {"type": "actor", "actor": actor, "port": port}


def _own(name: str) -> dict[str, str]:
    return {"type": "workflow", "name": name}


@pytest.mark.parametrize(
    ("ends", "code"),
    [
        ({"from_port": _actor("a", "In"), "to_port": _own("R")}, "invalid_source_direction"),
        ({"from_port": _own("Go"), "to_port": _actor("a", "Out")}, "invalid_target_direction"),
        ({"from_expr": 'getattr(a, "In")', "to_expr": '"R"'}, "invalid_source_direction"),
        ({"sourceId": "wf:R", "targetId": "n:a:p:In"}, "invalid_source_direction"),
        ({"from_expr": "a.Out", "to_expr": "wf:in:in:Text"}, "invalid_target_direction"),
    ],
)
def test_a_port_given_on_the_wrong_side_is_refused(
    tmp_path: Path, ends: dict[str, Any], code: str
) -> None:
    path = _file(tmp_path, NAMED + SIDES)
    before = Path(path).read_text(encoding="utf-8")
    for op in ("checkConnection", "connect"):
        answer = _ask(path, op, **ends)
        assert (answer.status, answer.diagnostic["code"]) == ("error", code)
    assert Path(path).read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("ends", "line"),
    [
        ({"from_port": _own("Go"), "to_port": _actor("a", "In")}, 'connect("Go", a.In)'),
        ({"from_port": _own("in:Text"), "to_port": _actor("a", "In")}, 'connect("in:Text", a.In)'),
        # One name on both sides: each end has the port of its side.
        ({"from_port": _own("Both"), "to_port": _actor("n", "X")}, 'connect("Both", n.A)'),
        ({"from_port": _actor("n", "X"), "to_port": _own("Both")}, 'connect(n.B, "Both")'),
    ],
)
def test_a_port_given_on_its_side_is_connected(
    tmp_path: Path, ends: dict[str, Any], line: str
) -> None:
    path = _file(tmp_path, NAMED + SIDES)
    assert _ask(path, "checkConnection", **ends).status == "ok"
    answer = _ask(path, "connect", **ends)
    assert answer.status == "ok", answer.message
    assert f"    {line}\n" in Path(path).read_text(encoding="utf-8")


NOT_DECLARED = "port_not_declared"
ON_THE_WRONG_SIDE = [
    ({"from_port": _own("R"), "to_port": _actor("a", "In")}, "invalid_source_direction"),
    ({"from_expr": '"R"', "to_expr": "a.In"}, "invalid_source_direction"),
    ({"from_port": _actor("a", "Out"), "to_port": _own("in:Text")}, "invalid_target_direction"),
    ({"from_expr": "a.Out", "to_port": _own("Go")}, "invalid_target_direction"),
    ({"from_port": _own("New"), "to_port": _actor("a", "In")}, NOT_DECLARED),
    ({"from_expr": "a.Out", "to_expr": '"New"'}, NOT_DECLARED),
    ({"sourceId": "n:a:p:Out", "targetId": "wf:New"}, NOT_DECLARED),
]


@pytest.mark.parametrize(("ends", "code"), ON_THE_WRONG_SIDE)
def test_a_port_the_workflow_does_not_have_on_that_side_is_refused(
    tmp_path: Path, ends: dict[str, Any], code: str
) -> None:
    """An output of the workflow is no source, nor is a name it does not
    declare, in each form of an end."""
    path = _file(tmp_path, NAMED + SIDES)
    before = Path(path).read_text(encoding="utf-8")
    for op in ("checkConnection", "connect"):
        answer = _ask(path, op, **ends)
        assert (answer.status, answer.diagnostic["code"]) == ("error", code)
    assert Path(path).read_text(encoding="utf-8") == before


def test_a_workflow_that_declares_no_port_has_those_its_connections_name(tmp_path: Path) -> None:
    path = _file(tmp_path, "@workflow\ndef flow():\n    a = Up()\n")
    for ends in (
        {"from_port": _own("New"), "to_port": _actor("a", "In")},
        {"from_expr": "a.Out", "to_expr": '"Made"'},
    ):
        assert _ask(path, "checkConnection", **ends).status == "ok"
        assert _ask(path, "connect", **ends).status == "ok"
    assert _run(path, New="hi") == {"Made": ["HI"]}


CHILD = """
@workflow(inputs={"X": str}, outputs={"Y": str})
def child():
    k = Up()
    connect("X", k.In)
    connect(k.Out, "Y")


@workflow(inputs={"Go": str}, outputs={"R": str})
def flow():
    a = Up()
    c = child()
"""


@pytest.mark.parametrize(
    ("ends", "code"),
    [
        ({"from_port": _own("Go"), "to_port": _actor("c", "Y")}, "invalid_target_direction"),
        ({"from_port": _actor("c", "X"), "to_port": _own("R")}, "invalid_source_direction"),
        ({"from_expr": '"Go"', "to_expr": "c.Y"}, "invalid_target_direction"),
        ({"sourceId": "n:c:p:X", "targetId": "wf:R"}, "invalid_source_direction"),
        # A port the child does not have: before, answered as a good connection.
        ({"from_port": _own("Go"), "to_port": _actor("c", "Nope")}, "port_not_found"),
        ({"from_expr": "c.Nope", "to_expr": '"R"'}, "port_not_found"),
        ({"sourceId": "wf:Go", "targetId": "n:c:p:Nope"}, "port_not_found"),
    ],
)
def test_a_port_a_nested_workflow_does_not_have_on_that_side_is_refused(
    tmp_path: Path, ends: dict[str, Any], code: str
) -> None:
    path = _file(tmp_path, NAMED + CHILD)
    before = Path(path).read_text(encoding="utf-8")
    for op in ("checkConnection", "connect"):
        answer = _ask(path, op, **ends)
        assert (answer.status, answer.diagnostic["code"]) == ("error", code)
    assert Path(path).read_text(encoding="utf-8") == before


EITHER = """
@task
class Pass:
    class Ports:
        Data = Port[str](SIDE)

    @action(consumes={"Data": 1}, produces={"Data": 1})
    def go(self, x: str) -> str:
        return x + "!"


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow():
    a = Pass()
    connect("In", a.Data)
"""
FORMS_OF_AN_END: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {
    "ports": (
        {"from_port": _own("In"), "to_port": _actor("a", "Data")},
        {"from_port": _actor("a", "Data"), "to_port": _own("Out")},
    ),
    "expressions": (
        {"from_expr": '"In"', "to_expr": "a.Data"},
        {"from_expr": "a.Data", "to_expr": '"Out"'},
    ),
    "ids": (
        {"sourceId": "wf:In", "targetId": "n:a:p:Data"},
        {"sourceId": "n:a:p:Data", "targetId": "wf:Out"},
    ),
}


@pytest.mark.parametrize("form", FORMS_OF_AN_END)
def test_a_port_of_both_sides_is_connected_on_either(tmp_path: Path, form: str) -> None:
    """In every form, without a word of it, and the graph has no fault."""
    path = _file(tmp_path, EITHER.replace("SIDE", 'direction="inout"'))
    whole = Path(path).read_text(encoding="utf-8") + '    connect(a.Data, "Out")\n'
    Path(path).write_text(whole, encoding="utf-8")
    into, out = FORMS_OF_AN_END[form]
    for ends in (out, into):
        assert _ask(path, "deleteEdge", **ends).status == "ok"
    for ends in (into, out):
        assert _ask(path, "checkConnection", **ends).status == "ok"
        answer = _ask(path, "connect", **ends)
        assert (answer.status, answer.diagnostic) == ("ok", None), answer.message
    assert Path(path).read_text(encoding="utf-8") == whole
    graph = _sidecar(path)
    assert not graph.get("partial") and not any(e.get("meta") for e in graph["edges"])
    assert _run(path, In="hi") == {"Out": ["hi!"]}


def test_a_port_with_no_direction_is_held_to_the_side_its_name_gives(tmp_path: Path) -> None:
    """In every form of an end; the message says what to write."""
    path = _file(tmp_path, EITHER.replace("SIDE", ""))
    before = Path(path).read_text(encoding="utf-8")
    said = (
        "a.Data cannot give a value: by its name it is an input of a. It declares no direction. "
        'If it gives one, write direction="out" where the port is declared.'
    )
    of_one = {"from_expr": "a.Data", "to_port": _own("Out")}
    for ends in (*(FORMS_OF_AN_END[form][1] for form in FORMS_OF_AN_END), of_one):
        for op in ("checkConnection", "connect"):
            answer = _ask(path, op, **ends)
            assert (answer.status, answer.message) == ("error", said)
            assert answer.diagnostic["code"] == "invalid_source_direction"
    assert Path(path).read_text(encoding="utf-8") == before
    # On the side its name gives, nothing is said.
    path = _file(tmp_path, EITHER.replace("SIDE", "").replace('    connect("In", a.Data)\n', ""))
    answer = _ask(path, "connect", **FORMS_OF_AN_END["ports"][0])
    assert (answer.status, answer.diagnostic) == ("ok", None)


AGAINST = """
@task
class Loop:
    class Ports:
        In = Port[str](direction="in", name="Fed")
        State = Port[str](direction="out", name="Kept")
        Out = Port[str](direction="out")

    ACTION
    def go(self, x: str) -> str:
        return x + "7"


@workflow(inputs={"In": str}, outputs={"R": str})
def flow():
    a = Up()
    n = Loop()
"""


@pytest.mark.parametrize(
    "action",
    [
        '@action(consumes={"Kept": 1}, produces={"Out": 1})',
        '@action(produces={"Out": 1})',
        '@action(consumes={"In": 1}, produces={"Fed": 1})',
    ],
)
def test_no_action_turns_a_port_round(tmp_path: Path, action: str) -> None:
    """An action that reads an output, or gives on an input, makes no input or
    output of it: a run refuses the connection, so an edit does not write it."""
    path = _file(tmp_path, AGAINST.replace("ACTION", action))
    for ends, code in (
        ({"from_port": _actor("a", "Out"), "to_port": _actor("n", "Kept")}, "target"),
        ({"from_port": _actor("n", "Fed"), "to_port": _actor("a", "In")}, "source"),
    ):
        answer = _ask(path, "connect", **ends)
        assert (answer.status, answer.diagnostic["code"]) == ("error", f"invalid_{code}_direction")


# ── A file an action gives, by the name of its port ────────────────────

FILES = """
from wfpy import File


@task
class Writer:
    class Ports:
        In = Port[str](direction="in")
        A = Port[File](direction="out", name="B")
        B = Port[str](direction="out", name="A")

    @action(consumes={"In": 1}, produces=PRODUCES)
    def go(self, folder: str):
        written = f"{folder}/written.txt"
        with open(written, "w") as out:
            out.write("text")
        return RETURNS


@task
class Where:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, given: File) -> str:
        return f"at {given.path}"


@task
class Told:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, given: str) -> str:
        return f"at {given}"


@workflow(inputs={"In": str}, outputs={"File": File, "Path": str, "Text": str})
def flow():
    w = Writer()
    at = Where()
    told = Told()
    connect("In", w.In)
    connect(w.A, at.In)
    connect(w.A, "File")
    connect(at.Out, "Path")
    connect(w.B, told.In)
    connect(told.Out, "Text")
"""


@pytest.mark.parametrize(
    ("produces", "returns"),
    [
        ('{"B": 1, "A": 1}', '{"B": File(written), "A": written}'),
        ('{"B": 1, "A": 1}', "(File(written), written)"),
        ('{"B": 1}', "File(written)"),
        ('{"Report": 1}', '{"File": File(written)}'),
    ],
    ids=["a dict", "a tuple", "alone", "by its attribute"],
)
def test_a_file_of_a_named_port_is_copied_into_the_run(
    tmp_path: Path, produces: str, returns: str
) -> None:
    """As the file of a port with no `name=` is: a later firing that writes
    the same path must not change what this one gave. A path on a `str` port
    is text, though its attribute is the file port's name."""
    text = FILES.replace("PRODUCES", produces).replace("RETURNS", returns)
    if "Report" in produces:  # the port `File = Port[File](name="Report")`
        text = text.replace('A = Port[File](direction="out", name="B")', "REPORT")
        text = text.replace("REPORT", 'File = Port[File](direction="out", name="Report")')
        text = text.replace("w.A,", "w.File,")
    path = _file(tmp_path, text)

    given = _run(path, In=str(tmp_path))

    copied = Path(given["Path"][0].removeprefix("at "))
    assert copied.name in ("w__B__0.txt", "w__Report__0.txt")
    assert (tmp_path / "out") in copied.parents
    assert copied.read_text() == "text"
    if '"A"' in produces:
        assert given["Text"] == [f"at {tmp_path}/written.txt"]
