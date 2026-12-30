"""A node, an `if_` and a `loop` are named by one rule, in a run and in every
reading of the graph: the name the statement that makes the node binds it to;
where that name no longer holds it when the body returns, or the statement
binds no single name, the first-bound of the names that still hold it; with
none, the name it was made with, numbered on where a name of the body took it.

Before, the run took the order of the builder's locals (a name a closure
captures came last, a name written earlier for something else counted), the
sidecar's graph gave a name bound again two nodes, each with both edges, and
the static readings did not draw a node made in a `:=` or a `for`'s list.
A static reading that does not follow the flow that names a node says so on
it (`nameWithheld`), never another node's name, never two nodes of one name.
"""

from __future__ import annotations

import json
import warnings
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

FLOW = """\
from wfpy import Port, action, connect, task, workflow

G = None


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()


def helper():
    inner = Up()
    return inner


def making():
    return Up()


@workflow(inputs={"data": str}, outputs={"res": str})
def in_an_if() -> None:
    p = Up()
    if True:
        q = p
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def rebound_in_an_if() -> None:
    p = Up()
    if True:
        p = Up()
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str, "res2": str})
def deleted_in_an_if() -> None:
    p = Up()
    connect("data", p.In)
    connect(p.Out, "res")
    q = Up()
    connect("data", q.In)
    connect(q.Out, "res2")
    r = q
    if True:
        del q


@workflow(inputs={"data": str}, outputs={"res": str})
def in_a_with() -> None:
    import contextlib

    with contextlib.nullcontext():
        p = Up()
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def rebound_in_a_loop() -> None:
    p = Up()
    for _ in range(1):
        p = Up()
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def deleted() -> None:
    p = Up()
    q = p
    del p
    connect("data", q.In)
    connect(q.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def a_global() -> None:
    global G
    G = Up()
    p = G
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def annotated() -> None:
    p: Up = Up()
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def chained() -> None:
    a = b = Up()
    connect("data", b.In)
    connect(a.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def from_a_helper() -> None:
    e = helper()
    connect("data", e.In)
    connect(e.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def made_by_a_helper() -> None:
    e = making()
    connect("data", e.In)
    connect(e.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def default_name_taken() -> None:
    connect("data", Up().In)
    up = Up()
    connect(up.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def swapped() -> None:
    p = Up()
    q = Up()
    p, q = q, p
    connect("data", p.In)
    connect(p.Out, q.In)
    connect(q.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def underscore() -> None:
    _p = Up()
    q = _p
    connect("data", q.In)
    connect(q.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def earlier_placeholder() -> None:
    last = None
    p = Up()
    last = p
    connect("data", p.In)
    connect(last.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def captured_by_a_closure() -> None:
    p = Up()
    q = p
    connect("data", q.In)
    connect(q.Out, "res")
    describe = lambda: p  # noqa: E731
    del describe


@workflow(inputs={"data": str}, outputs={"res": str, "res2": str})
def rebound() -> None:
    p = Up()
    q = p
    p = Up()
    connect("data", q.In)
    connect(q.Out, "res")
    connect("data", p.In)
    connect(p.Out, "res2")


@workflow(inputs={"data": str}, outputs={"res": str})
def a_tuple() -> None:
    first, second = Up(), None
    second = first
    connect("data", second.In)
    connect(second.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def a_walrus() -> None:
    connect("data", (q := Up()).In)
    p = q
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def a_loop_variable() -> None:
    for x in [Up()]:
        pass
    head = x
    connect("data", head.In)
    connect(head.Out, "res")


@workflow(inputs={"data": str}, outputs={"r1": str, "r2": str})
def a_loop_over_two() -> None:
    a = Up()
    h = Up()
    for x in (a, h):
        pass
    connect("data", a.In)
    connect("data", x.In)
    connect(a.Out, "r1")
    connect(h.Out, "r2")
"""

# The names each reading gives, in the order the body makes the nodes.
NAMES = {
    "earlier_placeholder": ["p"],
    "captured_by_a_closure": ["p"],
    "rebound": ["q", "p"],
    "a_tuple": ["first"],
    "a_walrus": ["q"],
    "a_loop_variable": ["x"],
    "a_loop_over_two": ["a", "h"],
    "annotated": ["p"],
    "chained": ["a"],
    "from_a_helper": ["e"],
    "made_by_a_helper": ["e"],
    "default_name_taken": ["up_2", "up"],
    "deleted": ["q"],
    "a_global": ["p"],
    "swapped": ["q", "p"],
    "underscore": ["q"],
    "in_an_if": ["p"],
    "in_a_with": ["p"],
}
# The edges each reading draws, by the names of their ends.
EDGES = {
    "rebound": ["data>q.In", "q.Out>res", "data>p.In", "p.Out>res2"],
    "a_walrus": ["data>q.In", "q.Out>res"],
    "a_loop_variable": ["data>x.In", "x.Out>res"],
    "a_loop_over_two": ["data>a.In", "data>h.In", "a.Out>r1", "h.Out>r2"],
    "swapped": ["data>p.In", "p.Out>q.In", "q.Out>res"],
    "chained": ["data>a.In", "a.Out>res"],
}
# A name bound inside an `if` or a loop's body: the static readings withhold
# the name of the node it may stand for; the run knows it.
WITHHELD = {"rebound_in_an_if": ["up", "p"], "rebound_in_a_loop": ["up", "p"]}
# A `del` inside an `if`: whether `q` still holds its node at the return is
# the flow's to say; the static readings withhold that node's name (it is
# called by the name it was made with) and keep `p`'s, which nothing in a
# flow touches. A name only read inside a flow (`for node in (a, b):
# connect(..., node.In)`) is no such case.
DELETED = {"deleted_in_an_if": (["p", "r"], ["p", "up_1"], ["up_1"])}


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("names")
    (folder / "pyproject.toml").write_text("", encoding="utf-8")
    path = folder / "names_flow.py"
    path.write_text(FLOW, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return path, _find_workflows(_load_module(str(path)))


def _end(end: str) -> str:
    # `port:node:scope:root:p:In` -> `p.In`; `port:wf:input:data:out` -> `data`
    parts = end.split(":")
    return parts[3] if parts[1] == "wf" else f"{parts[-2]}.{parts[-1]}"


def _runtime(flow: tuple[Path, dict[str, Any]], name: str) -> tuple[list[str], list[str]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = export_graph_json(_build_workflow_graph(flow[1][name]._wfpy_workflow))["graph"]
    nodes = [n["label"] for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]
    edges = [f"{_end(e['from'])}>{_end(e['to'])}" for e in graph["edges"]]
    return nodes, edges


def _static(flow: tuple[Path, dict[str, Any]], name: str) -> tuple[list[str], list[str], list[str]]:
    graph = static_graph_document(str(flow[0]), name, RuntimeError("drawn"))["graph"]
    inside = [n for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]
    edges = [f"{_end(e['from'])}>{_end(e['to'])}" for e in graph["edges"]]
    withheld = [n["label"] for n in inside if (n.get("meta") or {}).get("nameWithheld")]
    return [n["label"] for n in inside], edges, withheld


def _sidecar(
    flow: tuple[Path, dict[str, Any]], name: str
) -> tuple[list[str], list[str], list[str]]:
    reply = _handle_request(
        {"file": str(flow[0]), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    assert reply.status == "ok", reply.message
    graph = reply.diagnostic["graph"]
    inside = [n for n in graph["nodes"] if not str(n["id"]).startswith("wf:")]

    def end(side: dict[str, Any]) -> str:
        return f"{side['nodeId']}.{side['port']}" if side.get("kind") == "node" else side["port"]

    edges = [f"{end(e['from'])}>{end(e['to'])}" for e in graph["edges"]]
    withheld = [n["id"] for n in inside if (n.get("metadata") or {}).get("nameWithheld")]
    return [n["id"] for n in inside], edges, withheld


def _best_effort(flow: tuple[Path, dict[str, Any]], name: str) -> list[str]:
    """`wfpy plan --format graph --best-effort`'s reading of a workflow
    whose build raised: its body replayed a statement at a time."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = build_partial_graph(str(flow[0]), name, RuntimeError("raised"))["graph"]
    return [n["label"] for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]


def _ran(flow: tuple[Path, dict[str, Any]], name: str, tmp_path: Path) -> list[str]:
    workflow = flow[1][name]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(workflow, {"data": "hi"}, out_dir=str(tmp_path), run_id="r")
    record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    return [actor["instanceName"] for actor in record["actors"]]


@pytest.mark.parametrize("name", list(NAMES))
def test_the_run_and_every_reading_name_the_nodes_alike(
    flow: tuple[Path, dict[str, Any]], name: str, tmp_path: Path
) -> None:
    expected = NAMES[name]
    runtime, runtime_edges = _runtime(flow, name)
    static, static_edges, static_withheld = _static(flow, name)
    sidecar, sidecar_edges, sidecar_withheld = _sidecar(flow, name)
    assert runtime == expected
    assert static == expected
    assert sidecar == expected
    assert _best_effort(flow, name) == expected
    assert static_withheld == sidecar_withheld == []
    assert _ran(flow, name, tmp_path) == expected
    if name in EDGES:
        assert sorted(runtime_edges) == sorted(EDGES[name])
        assert sorted(static_edges) == sorted(EDGES[name])
        assert sorted(sidecar_edges) == sorted(EDGES[name])


@pytest.mark.parametrize("name", list(WITHHELD))
def test_a_name_the_static_reading_does_not_follow_is_withheld_and_said(
    flow: tuple[Path, dict[str, Any]], name: str
) -> None:
    runtime, _ = _runtime(flow, name)
    assert runtime == _best_effort(flow, name) == WITHHELD[name]
    static, static_edges, static_withheld = _static(flow, name)
    sidecar, sidecar_edges, sidecar_withheld = _sidecar(flow, name)
    # The node drawn (the one made outside the `if`) is called by the name
    # it was made with, and says that its name is not known here.
    assert static == sidecar == static_withheld == sidecar_withheld == ["up"]
    # No edge is drawn on it through `p`, which may stand for another node.
    assert static_edges == []
    assert all(not e.startswith("up.") and ">up." not in e for e in sidecar_edges)
    reply = _handle_request(
        {"file": str(flow[0]), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    [node] = [n for n in reply.diagnostic["graph"]["nodes"] if n["id"] == "up"]
    [said] = [d for d in node["metadata"]["diagnostics"] if d["code"] == "name_withheld"]
    assert "`p` is bound at line" in said["message"]


@pytest.mark.parametrize("name", list(DELETED))
def test_a_name_deleted_inside_a_flow_is_withheld(
    flow: tuple[Path, dict[str, Any]], name: str
) -> None:
    ran, drawn, withheld = DELETED[name]
    assert _runtime(flow, name)[0] == _best_effort(flow, name) == ran
    static, _, static_withheld = _static(flow, name)
    sidecar, _, sidecar_withheld = _sidecar(flow, name)
    assert static == sidecar == drawn
    assert static_withheld == sidecar_withheld == withheld
    reply = _handle_request(
        {"file": str(flow[0]), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    [node] = [n for n in reply.diagnostic["graph"]["nodes"] if n["id"] == withheld[0]]
    [said] = [d for d in node["metadata"]["diagnostics"] if d["code"] == "name_withheld"]
    assert "`q` is deleted at line" in said["message"]


@pytest.mark.parametrize("name", [*NAMES, *WITHHELD, *DELETED])
def test_no_reading_gives_two_nodes_one_name(flow: tuple[Path, dict[str, Any]], name: str) -> None:
    for names in (
        _runtime(flow, name)[0],
        _static(flow, name)[0],
        _sidecar(flow, name)[0],
        _best_effort(flow, name),
    ):
        assert len(names) == len(set(names))
