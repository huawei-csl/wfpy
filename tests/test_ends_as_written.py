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
