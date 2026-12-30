"""A connection's ends name nodes of the workflow, in whatever form they come.

An editor gives an end as an expression (`from_expr`), as an object
(`from_port`, the form Dialogram sends when a person draws, moves or pastes an
edge) or as an id (`sourceId`, `source`). `connect` checked the ends only when
both were expressions, so an object that named a node the workflow does not
have was written, and the file failed with a NameError when it was next built.
`checkConnection` read ids only and answered `connection_ok` for any other form.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import export_graph_json
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """from wfpy import Port, connect, if_, loop, task, workflow


@task
class Make:
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError  # planned, never run


@task
class Take:
    class Ports:
        In = Port[str](direction="in")

    def action(self, x: str) -> None:
        return None


def pair():
    return Make(), Make()


@workflow(inputs={"Items": list, "Go": bool}, outputs={"Text": str})
def flow() -> None:
    a = Make()
    b = Take()
    size = len("abc")
    each = loop("Items")
    cond = if_("Go")
"""


def _actor(name: str, port: str) -> dict[str, str]:
    return {"type": "actor", "actor": name, "port": port}


def _control(name: str, port: str) -> dict[str, str]:
    return {"type": "control", "control": name, "port": port}


#: Each form of an end, as the arguments of a request, for `from` and `to`.
FORMS: dict[str, Any] = {
    "expression": lambda side, name, port: {f"{side}_expr": f"{name}.{port}"},
    "actor": lambda side, name, port: {f"{side}_port": _actor(name, port)},
    "control": lambda side, name, port: {f"{side}_port": _control(name, port)},
    "text-port": lambda side, name, port: {f"{side}_port": f"{name}.{port}"},
    "id": lambda side, name, port: {
        {"from": "sourceId", "to": "targetId"}[side]: f"n:{name}:p:{port}"
    },
    "short": lambda side, name, port: {{"from": "source", "to": "target"}[side]: f"{name}.{port}"},
    "short-object": lambda side, name, port: {
        {"from": "source", "to": "target"}[side]: _actor(name, port)
    },
}


@pytest.fixture
def file(tmp_path: Path) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(HEAD, encoding="utf-8")
    return path


def _ask(file: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("name", ["nobody", "size"], ids=["bound-nowhere", "makes-no-node"])
@pytest.mark.parametrize("other", ["expression", "actor"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("side", ["from", "to"])
def test_an_end_that_names_no_node_is_refused_in_every_form(
    file: Path, side: str, form: str, other: str, name: str, op: str
) -> None:
    ends = {"from": ("a", "Out"), "to": ("b", "In")}
    port = ends[side][1]
    good = "to" if side == "from" else "from"
    before = file.read_bytes()

    reply = _ask(file, op, **FORMS[form](side, name, port), **FORMS[other](good, *ends[good]))

    if name == "size" and form not in ("expression", "id", "short"):
        # By port the end comes from the drawing, which is the runtime's: a
        # name the body binds is taken as it is, whatever this file makes of it.
        assert (reply.status, reply.message) == ("ok", "ok")
        return
    assert reply.status == "error"
    assert reply.message == f"unknown node: {name}"
    assert reply.diagnostic == {"code": "parse_error", "details": {"endpoint": f"{name}.{port}"}}
    assert file.read_bytes() == before


@pytest.mark.parametrize("form", FORMS)
def test_a_connection_of_two_nodes_is_written_in_every_form(file: Path, form: str) -> None:
    ends = {**FORMS[form]("from", "a", "Out"), **FORMS[form]("to", "b", "In")}
    assert _ask(file, "checkConnection", **ends).diagnostic["code"] == "connection_ok"
    assert _ask(file, "connect", **ends).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + "    connect(a.Out, b.In)\n"


def test_a_workflow_s_own_port_and_a_control_are_ends_too(file: Path) -> None:
    items = {"type": "workflow", "name": "Items"}
    assert _ask(file, "connect", from_port=items, to_port=_control("each", "iter")).status == "ok"
    reply = _ask(
        file, "connect", from_port=_control("each", "item"), to_port=_control("cond", "cond")
    )
    assert reply.status == "ok"
    text = {"type": "workflow", "name": "Text"}
    assert _ask(file, "connect", from_port=_actor("a", "Out"), to_port=text).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + (
        '    connect("Items", each.iter)\n'
        "    connect(each.item, cond.cond)\n"
        '    connect(a.Out, "Text")\n'
    )


@pytest.mark.parametrize(
    "body",
    ["    x, y = pair()\n", "    made = [Make()]\n    x = made[0]\n", "    x = a\n"],
    ids=["a-tuple", "an-item", "an-alias"],
)
def test_a_node_only_the_runtime_sees_is_connected_as_before(file: Path, body: str) -> None:
    """The IDE draws the runtime's graph, which has nodes the static reading
    does not: an edge drawn from one is right, and is not refused."""
    file.write_text(HEAD + body, encoding="utf-8")
    ends = {"from_port": _actor("x", "Out"), "to_port": _actor("b", "In")}
    assert _ask(file, "connect", **ends).status == "ok"
    assert file.read_text(encoding="utf-8").endswith(body + "    connect(x.Out, b.In)\n")
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]
    assert [edge["to"] for edge in graph["edges"]].count("port:node:scope:root:b:In") == 1


@pytest.mark.parametrize(
    "ends",
    [{}, {"from_expr": "a.Out"}, {"to_port": _actor("b", "In")}, {"source": "", "target": "b.In"}],
    ids=["none", "no-target", "no-source", "empty-source"],
)
def test_a_check_with_an_end_left_out_is_no_connection_that_is_fine(
    file: Path, ends: dict[str, Any]
) -> None:
    reply = _ask(file, "checkConnection", **ends)
    assert (reply.status, reply.message) == ("error", "missing source or target endpoint")


@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("deleteEdge", {"from_expr": "a.Out", "to_expr": "nobody.In"}),
        ("deleteNode", {"name": "nobody"}),
        ("renameNode", {"old": "nobody", "new": "c"}),
        ("updateNodeParameter", {"entity": "nobody", "parameterName": "k", "newValue": "1"}),
        ("moveNode", {"name": "nobody", "target_control": "each", "target_scope": "body"}),
        ("wrapInIf", {"node_names": ["nobody"], "condition_expr": "True"}),
        ("wrapInLoop", {"node_names": ["nobody"], "iterable_expr": "[1]"}),
        ("unwrapControl", {"name": "nobody"}),
        (
            "createNode",
            {"type": "Make", "name": "c", "scope_control": "nobody", "scope_branch": "then"},
        ),
    ],
)
def test_no_other_op_writes_for_a_node_that_is_not_there(
    file: Path, op: str, args: dict[str, Any]
) -> None:
    before = file.read_bytes()
    assert _ask(file, op, **args).status == "error"
    assert file.read_bytes() == before
