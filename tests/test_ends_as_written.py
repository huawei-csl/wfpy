"""An end of a connection is read as the file writes it, in every reading.

The runtime's graph, the drawing of a file that does not import
(`_static_plan`) and the sidecar's `exportGraph` join the same ports, whatever
way Python has to write an end; what only a run can say is not drawn, and the
graph says so. An edit takes an end by what a diagram shows, by its id or as an
expression, and by the side it is asked for. An action names a port of its
class, or the class is refused.
"""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.partial import build_partial_graph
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


def _ask(path: str, op: str, **args: Any) -> Any:
    return _handle_request({"file": path, "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}})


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
@workflow(inputs={"a.b": str, "up.In": str, "spare": str}, outputs={"R.x": str})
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
    connect(a.Out, b.In)
    connect(b.Out, "R")
    connect(getattr(Up(), "Out"), "R")
""",
            [
                '"Go" -> c.In',
                "c.Out -> a.In",
                "a.Out -> b.In",
                'b.Out -> "R"',
                'up_3.Out -> "R"',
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


def test_a_failed_connection_by_getattr_marks_its_node(tmp_path: Path) -> None:
    path = _file(tmp_path, FLOW + '    connect(getattr(a, "Nope"), b.In)\n')
    with pytest.raises(AttributeError) as raised:
        _runtime(path)

    graph = build_partial_graph(path, "flow", raised.value)["graph"]

    marked = {node["label"]: bool(node["meta"].get("isErrored")) for node in graph["nodes"]}
    assert marked == {"a": True, "b": False}
    assert [edge["meta"]["isErrored"] for edge in graph["edges"]] == [True]
