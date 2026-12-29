"""The id of a port is its own.

A workflow may have an input and an output of one name (an image in, an image
out), and a task's two ports one ``name=``. `connect()` reads which is meant
from the end the port is at. An id did not: the two ports had one, in the
runtime's export, in the sidecar's and in the drawing of a file that does not
import, and an editor refuses a graph with two elements of one id. Where a
name is on both sides the id says its side now; every other id is unchanged.
"""

from __future__ import annotations

import ast
import json
import textwrap
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

TASKS = """
from wfpy import File, Port, action, connect, if_, loop, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, x: str) -> str:
        return x.upper()
"""

# A child with `Text` on both sides, and a parent that has it so too.
PAIR = (
    TASKS
    + """

@workflow(
    inputs={"Text": str, "Hint": str},
    outputs={"Text": str, "Said": str},
)
def child():
    up, note = Up(), Up()
    connect("Text", up.In)
    connect(up.Out, "Text")
    connect("Hint", note.In)
    connect(note.Out, "Said")


@workflow(inputs={"Text": str, "Hint": str}, outputs={"Text": str, "Said": str})
def parent():
    a = child()
    b = child()
    connect("Text", a.Text)
    connect("Hint", a.Hint)
    connect(a.Text, b.Text)
    connect(a.Said, b.Hint)
    connect(b.Text, "Text")
    connect(b.Said, "Said")
"""
)

FORMS = {
    "a chain of a workflow, in a workflow that has the pair too": (PAIR, "parent"),
    "the workflow's own pair": (PAIR, "child"),
    "a task's two ports of one name=": (
        TASKS
        + """

@task
class Both:
    class Ports:
        A = Port[str](direction="in", name="X")
        B = Port[str](direction="out", name="X")

    @action(consumes={"A": 1}, produces={"B": 1})
    def go(self, x: str) -> str:
        return x


@workflow(inputs={"Go": str}, outputs={"Out": str})
def parent():
    b = Both()
    connect("Go", b.A)
    connect(b.B, "Out")
""",
        "parent",
    ),
    "an output connected to the input of its own node": (
        TASKS
        + """

@workflow(inputs={"Text": str}, outputs={"Text": str})
def child():
    up = Up()
    connect("Text", up.In)
    connect(up.Out, "Text")


@workflow()
def parent():
    a = child()
    connect(a.Text, a.Text)
""",
        "parent",
    ),
    "sides that declare different extensions": (
        TASKS
        + """

@workflow(inputs={"Image": File(ext=".png")}, outputs={"Image": File(ext=".webp")})
def child():
    connect("Image", "Image")


@workflow(
    inputs={"Image": File(ext=".png")},
    outputs={"Image": File(ext=".webp")},
)
def parent():
    a = child()
    connect("Image", a.Image)
    connect(a.Image, "Image")
""",
        "parent",
    ),
    "a workflow written as a class": (
        TASKS
        + """

@workflow
class Flow:
    class Ports:
        A = Port[str](direction="in", name="Text")
        B = Port[str](direction="out", name="Text")

    connections = [("Text", "Text")]
""",
        "Flow",
    ),
    "in the scopes of an if_ and a loop": (
        TASKS
        + """

@workflow(inputs={"Text": str}, outputs={"Text": str})
def child():
    up = Up()
    connect("Text", up.In)
    connect(up.Out, "Text")


@workflow(inputs={"Which": bool, "Text": str}, outputs={"Text": str})
def parent():
    a = child()
    turns = loop(["x", "y"])
    with turns:
        b = child()
        connect(turns.item, b.Text)
    branch = if_("Which")
    with branch.then:
        c = child()
        connect("Text", c.Text)
    connect(b.Text, a.Text)
    connect(a.Text, "Text")
""",
        "parent",
    ),
}


def _written(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(textwrap.dedent(text).lstrip("\n"), encoding="utf-8")
    return path


def _runtime(path: Path, workflow: str) -> dict[str, Any]:
    found = _find_workflows(_load_module(str(path)))[workflow]
    document = export_graph_json(_build_workflow_graph(found._wfpy_workflow))
    graph: dict[str, Any] = json.loads(json.dumps(document))["graph"]
    return graph


def _static(path: Path, workflow: str) -> dict[str, Any]:
    document = static_graph_document(str(path), workflow, ValueError("no import"))
    assert document is not None
    graph: dict[str, Any] = document["graph"]
    return graph


def _sidecar(path: Path, workflow: str) -> dict[str, Any]:
    answer = _asked(path, "exportGraph", workflow=workflow)
    assert answer.status == "ok", answer.message
    graph: dict[str, Any] = answer.diagnostic["graph"]
    return graph


def _asked(path: Path, op: str, **args: Any) -> Any:
    return _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})


def _ports(graph: dict[str, Any]) -> list[tuple[str, str, str, str | None]]:
    return sorted(
        (port["id"], port["name"], port["direction"], port.get("ext"))
        for node in graph["nodes"]
        for port in node["ports"]
    )


def _ends(graph: dict[str, Any]) -> list[tuple[str, str]]:
    """What each edge joins, by the ports whose ids its ends carry."""

    def named(node: dict[str, Any]) -> str:
        return "WF" if node["kind"].startswith("wf-") else str(node.get("label", node["id"]))

    owner = {
        port["id"]: " ".join((named(node), port["name"], port["direction"]))
        for node in graph["nodes"]
        for port in node["ports"]
    }

    def end(value: Any) -> str:
        return owner[value["portId"] if isinstance(value, dict) else value]

    return [(end(edge["from"]), end(edge["to"])) for edge in graph["edges"]]


# ── The three readings ─────────────────────────────────────────────────


@pytest.mark.parametrize("form", FORMS)
def test_no_two_ports_share_an_id_in_any_reading(tmp_path: Path, form: str) -> None:
    text, workflow = FORMS[form]
    path = _written(tmp_path, text)

    readings = {
        "runtime": _runtime(path, workflow),
        "static": _static(path, workflow),
        "sidecar": _sidecar(path, workflow),
    }

    for reading, graph in readings.items():
        ids = Counter(port["id"] for node in graph["nodes"] for port in node["ports"])
        assert [i for i, count in ids.items() if count > 1] == [], reading
        # Each end is a port of the graph, an output's at `from`, an input's
        # at `to` (a workflow's own input is where tokens come out, inside it).
        for source, target in _ends(graph):
            assert source.endswith(" out") and target.endswith(" in"), (reading, source, target)
        # Nor two edges: the sidecar's `id`, by which an editor names the
        # edge, counted from `e1` again in each scope of an `if_` or a `loop`.
        for key in ("id", "edgeId"):
            edge_ids = [edge[key] for edge in graph["edges"] if key in edge]
            assert len(edge_ids) == len(set(edge_ids)), (reading, key)
    assert _ports(readings["static"]) == _ports(readings["runtime"])
    assert sorted(e["id"] for e in readings["static"]["edges"]) == sorted(
        e["id"] for e in readings["runtime"]["edges"]
    )
    assert sorted(_ends(readings["sidecar"])) == sorted(_ends(readings["runtime"]))


def test_only_a_name_on_both_sides_says_its_side_in_the_runtime_s_graph(tmp_path: Path) -> None:
    graph = _runtime(_written(tmp_path, PAIR), "parent")

    ids = {node["label"]: [port["id"] for port in node["ports"]] for node in graph["nodes"]}
    assert ids["a"] == [
        "port:in:node:scope:root:a:Text",
        "port:node:scope:root:a:Hint",
        "port:out:node:scope:root:a:Text",
        "port:node:scope:root:a:Said",
    ]
    assert [edge["id"] for edge in graph["edges"]] == [
        "edge:port:wf:input:Text:out->port:in:node:scope:root:a:Text",
        "edge:port:wf:input:Hint:out->port:node:scope:root:a:Hint",
        "edge:port:out:node:scope:root:a:Text->port:in:node:scope:root:b:Text",
        "edge:port:node:scope:root:a:Said->port:node:scope:root:b:Hint",
        "edge:port:out:node:scope:root:b:Text->port:wf:output:Text:in",
        "edge:port:node:scope:root:b:Said->port:wf:output:Said:in",
    ]


def test_only_a_name_on_both_sides_says_its_side_in_the_sidecar_s_graph(tmp_path: Path) -> None:
    graph = _sidecar(_written(tmp_path, PAIR), "parent")

    ids = {node["id"]: [port["id"] for port in node["ports"]] for node in graph["nodes"]}
    assert ids == {
        "wf:input:Hint": ["wf:Hint"],
        "wf:input:Text": ["wf:in:Text"],
        "wf:output:Said": ["wf:Said"],
        "wf:output:Text": ["wf:out:Text"],
        "a": ["n:a:in:p:Text", "n:a:p:Hint", "n:a:out:p:Text", "n:a:p:Said"],
        "b": ["n:b:in:p:Text", "n:b:p:Hint", "n:b:out:p:Text", "n:b:p:Said"],
    }
    assert [edge["edgeId"] for edge in graph["edges"]] == [
        "e:wf:in:Text->n:a:in:p:Text",
        "e:wf:Hint->n:a:p:Hint",
        "e:n:a:out:p:Text->n:b:in:p:Text",
        "e:n:a:p:Said->n:b:p:Hint",
        "e:n:b:out:p:Text->wf:out:Text",
        "e:n:b:p:Said->wf:Said",
    ]


def test_a_port_of_a_pair_has_its_own_extension_and_line(tmp_path: Path) -> None:
    text, workflow = FORMS["sides that declare different extensions"]
    path = _written(tmp_path, text)

    for graph in (_runtime(path, workflow), _static(path, workflow)):
        said = {
            (node["kind"], port["direction"]): (port.get("ext"), port.get("source", {}).get("line"))
            for node in graph["nodes"]
            for port in node["ports"]
        }
        lines = path.read_text(encoding="utf-8").splitlines()
        declared = len(lines) - lines[::-1].index("def parent():")
        assert said["wf-input", "out"] == (".png", declared - 3)
        assert said["wf-output", "in"] == (".webp", declared - 2)
        assert said["workflow", "in"][0] == ".png"
        assert said["workflow", "out"][0] == ".webp"


def test_a_pair_only_connections_tell_of_is_two_ports(tmp_path: Path) -> None:
    """A workflow of a package this file does not hold, and a workflow's own
    names that `inputs=` and `outputs=` leave out."""
    path = _written(
        tmp_path,
        """
        from not_installed import enhance
        from wfpy import connect, workflow


        @workflow
        def parent():
            n = enhance()
            connect("Image", n.Image)
            connect(n.Image, "Image")
        """,
    )

    graph = _sidecar(path, "parent")

    assert _ports(graph) == [
        ("n:n:in:p:Image", "Image", "in", None),
        ("n:n:out:p:Image", "Image", "out", None),
        ("wf:in:Image", "Image", "out", None),
        ("wf:out:Image", "Image", "in", None),
    ]
    assert _ends(graph) == [("WF Image out", "n Image in"), ("n Image out", "WF Image in")]
    drawn = _static(path, "parent")
    assert [port[0] for port in _ports(drawn) if ":n:" in port[0]] == [
        "port:in:node:scope:root:n:Image",
        "port:out:node:scope:root:n:Image",
    ]


def test_a_broken_connection_is_drawn_on_the_port_of_its_side(tmp_path: Path) -> None:
    """The drawing of a body that raises at a `connect()` puts that connection
    on a real port where the node has one."""
    path = _written(
        tmp_path,
        PAIR.replace("    connect(a.Text, b.Text)\n", "    connect(a.Text, b.Nothing)\n"),
    )
    found = _find_workflows(_load_module(str(path)))["parent"]
    with pytest.raises(Exception) as raised:
        _build_workflow_graph(found._wfpy_workflow)

    document = build_partial_graph(str(path), "parent", raised.value)

    graph = document["graph"]
    ids = [port["id"] for node in graph["nodes"] for port in node["ports"]]
    assert len(ids) == len(set(ids))
    broken = [
        (edge["from"], edge["to"])
        for edge in graph["edges"]
        if (edge.get("meta") or {}).get("isErrored")
    ]
    assert [ends for ends in broken if ends[0] == "port:out:node:scope:root:a:Text"]


# ── The edits ──────────────────────────────────────────────────────────


def _lines(path: Path) -> set[str]:
    return {line.strip() for line in path.read_text(encoding="utf-8").splitlines()}


def test_connect_by_the_ids_of_a_pair_joins_the_ports_they_name(tmp_path: Path) -> None:
    text = PAIR.replace("    connect(a.Text, b.Text)\n", "").replace(
        '    connect("Text", a.Text)\n', ""
    )
    path = _written(tmp_path, text)

    for source, target in (("n:a:out:p:Text", "n:b:in:p:Text"), ("wf:in:Text", "n:a:in:p:Text")):
        ends = {"workflow": "parent", "sourceId": source, "targetId": target}
        assert _asked(path, "checkConnection", **ends).status == "ok"
        assert _asked(path, "connect", **ends).status == "ok"

    assert {"connect(a.Text, b.Text)", 'connect("Text", a.Text)'} <= _lines(path)
    ast.parse(path.read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("source", "target", "code"),
    [
        ("n:a:in:p:Text", "n:b:p:Hint", "invalid_source_direction"),
        ("wf:out:Text", "n:b:p:Hint", "invalid_source_direction"),
        ("n:a:p:Said", "n:b:out:p:Text", "invalid_target_direction"),
        ("n:a:p:Said", "wf:in:Text", "invalid_target_direction"),
    ],
)
def test_an_id_at_the_wrong_end_is_refused_not_read_as_the_other_port(
    tmp_path: Path, source: str, target: str, code: str
) -> None:
    path = _written(tmp_path, PAIR)
    before = path.read_bytes()

    for op in ("checkConnection", "connect"):
        answer = _asked(path, op, workflow="parent", sourceId=source, targetId=target)
        assert answer.status == "error", op
        assert answer.diagnostic["code"] == code, op

    assert path.read_bytes() == before


def test_a_connection_of_a_pair_is_taken_out_alone(tmp_path: Path) -> None:
    path = _written(tmp_path, PAIR)

    gone = _asked(path, "deleteEdge", workflow="parent", from_expr="a.Text", to_expr="b.Text")

    assert gone.status == "ok", gone.message
    lines = _lines(path)
    assert "connect(a.Text, b.Text)" not in lines
    assert {'connect("Text", a.Text)', 'connect(b.Text, "Text")'} <= lines


def test_renaming_a_name_on_both_sides_is_refused(tmp_path: Path) -> None:
    """The request names a port, not its side: renaming both was a guess."""
    path = _written(tmp_path, PAIR)
    before = path.read_bytes()

    refused = _asked(path, "renameNode", workflow="child", old="Text", new="Words")

    assert refused.status == "error"
    assert refused.diagnostic["code"] == "ambiguous_port"
    assert refused.message == (
        "'Text' is both an input and an output of 'child'. "
        "Rename the one you mean in the file, and where it is connected."
    )
    assert path.read_bytes() == before
    # A name on one side is renamed as before.
    assert _asked(path, "renameNode", workflow="child", old="Hint", new="Tip").status == "ok"
    assert {'connect("Tip", note.In)', "connect(a.Said, b.Tip)"} <= _lines(path)


@pytest.mark.parametrize(
    ("direction", "connected", "held"),
    [
        ("input", 'connect("Go", a.Text)', True),
        ("input", 'connect(a.Text, "Out")', False),
        ("output", 'connect("Go", a.Text)', False),
        ("output", 'connect(a.Text, "Out")', True),
        ("output", 'connect(source=a.Text, target="Out")', True),
        ("input", 'connect(target="Out", source=a.Text)', False),
        # Outside a `connect` nothing says which of the two is meant.
        ("input", "print(a.Text)", True),
        ("output", "print(a.Text)", True),
    ],
)
def test_a_port_of_a_pair_is_deleted_where_only_the_other_is_connected(
    tmp_path: Path, direction: str, connected: str, held: bool
) -> None:
    path = _written(
        tmp_path,
        TASKS
        + f"""

@workflow(inputs={{"Text": str}}, outputs={{"Text": str}})
def child():
    pass


@workflow(inputs={{"Go": str}}, outputs={{"Out": str}})
def parent():
    a = child()
    {connected}
""",
    )
    before = path.read_bytes()

    answer = _asked(path, "deletePort", workflow="child", direction=direction, portName="Text")

    if held:
        assert answer.status == "error"
        assert answer.diagnostic["code"] == "port_in_use"
        assert path.read_bytes() == before
    else:
        assert answer.status == "ok", answer.message
        kept = "outputs" if direction == "input" else "inputs"
        assert f'@workflow({kept}={{"Text": str}})' in path.read_text(encoding="utf-8")
        assert connected in _lines(path)
