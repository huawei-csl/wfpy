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
    "names that hold what an id is made of": (
        TASKS
        + """

@workflow(
    inputs={"in:p:x": str, "in:Text": str, "Text": str, "a:b": str, "input:Text": str},
    outputs={"in:p:x": str, "Text": str, "out:p:x": str},
)
def child():
    connect("in:p:x", "in:p:x")
    connect("Text", "Text")
    connect("in:Text", "out:p:x")


@workflow(
    inputs={"in:p:x": str, "in:Text": str, "Text": str, "input:Text": str},
    outputs={"in:p:x": str, "Text": str},
)
def parent():
    a = child()
    connect("Text", a.Text)
    connect(a.Text, "Text")
    connect("in:Text", "in:p:x")
""",
        "parent",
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


def _shared_ids(graph: dict[str, Any]) -> list[str]:
    """The ids more than one element of the graph has, a node or a port: an
    editor holds them all by their ids."""
    ids = Counter(
        [port["id"] for node in graph["nodes"] for port in node["ports"]]
        + [node["id"] for node in graph["nodes"]]
    )
    return [i for i, count in ids.items() if count > 1]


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
        assert _shared_ids(graph) == [], reading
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


@pytest.mark.parametrize(
    "form",
    {
        "a connection written by name=": """
@task
class N:
    class Ports:
        A = Port[str](direction="in", name="alpha")
        B = Port[str](direction="out", name="A")

    def action(self, x: str) -> str:
        return x


@workflow(inputs={"Go": str}, outputs={"Out": str})
def parent():
    n = N()
    connect("Go", n.alpha)
    connect(n.B, "Out")
""",
        "two inputs of one name=, and a third with the name the id would have": """
@task
class Two:
    class Ports:
        A = Port[str](direction="in", name="X")
        B = Port[str](direction="in", name="X")
        C = Port[str](direction="in", name="X.A")
        Out = Port[str](direction="out", name="X")

    def action(self, a: str, b: str, c: str) -> str:
        return a


@workflow(inputs={"Go": str}, outputs={"Out": str})
def parent():
    t = Two()
    connect("Go", t.A)
    connect("Go", t.B)
    connect(t.Out, "Out")
""",
        "a class workflow with a pair of name=, as a node": """
@workflow
class Flow:
    class Ports:
        A = Port[str](direction="in", name="Text")
        B = Port[str](direction="out", name="Text")

    connections = [("Text", "Text")]


@workflow(inputs={"Go": str}, outputs={"Out": str})
def parent():
    f = Flow()
    connect("Go", f.Text)
    connect(f.Text, "Out")
""",
    }.items(),
    ids=lambda form: form[0],
)
def test_no_two_ports_share_an_id_in_the_drawing_of_a_file_no_run_takes(
    tmp_path: Path, form: tuple[str, str]
) -> None:
    path = _written(tmp_path, TASKS + form[1])
    with pytest.raises(Exception):
        _runtime(path, "parent")

    for graph in (_static(path, "parent"), _sidecar(path, "parent")):
        assert _shared_ids(graph) == []
        edges = [edge.get("edgeId", edge["id"]) for edge in graph["edges"]]
        assert len(_ends(graph)) == len(set(edges)) == form[1].count("connect(")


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


def test_each_port_of_a_class_workflow_has_its_own_extension_and_line(tmp_path: Path) -> None:
    """Of a pair each side's, and of a port with no direction the declaration's."""
    path = _written(
        tmp_path,
        TASKS
        + """

@workflow
class Flow:
    class Ports:
        A = Port[File](direction="in", name="Image", ext=".png")
        B = Port[File](direction="out", name="Image", ext=".webp")
        Clip = Port[File](ext=".gif")
        Result = Port[File](ext=".mp4")

    connections = [("Image", "Image"), ("Clip", "Result")]
""",
    )
    lines = path.read_text(encoding="utf-8").splitlines()

    def at(attribute: str) -> int:
        return next(n for n, line in enumerate(lines, 1) if line.strip().startswith(attribute))

    for graph in (_runtime(path, "Flow"), _static(path, "Flow")):
        said = {
            (node["kind"], port["name"]): (port["ext"], port["source"]["line"])
            for node in graph["nodes"]
            for port in node["ports"]
        }
        assert said == {
            ("wf-input", "Image"): (".png", at("A = ")),
            ("wf-output", "Image"): (".webp", at("B = ")),
            ("wf-input", "Clip"): (".gif", at("Clip = ")),
            ("wf-output", "Result"): (".mp4", at("Result = ")),
        }


def test_a_port_of_no_direction_beside_one_of_its_name_is_on_the_side_it_is_read_on(
    tmp_path: Path,
) -> None:
    path = _written(
        tmp_path,
        TASKS
        + """

@task
class Both:
    class Ports:
        A = Port[str](name="X")
        B = Port[str](direction="out", name="X")
        Result = Port[str]()
        C = Port[str](direction="in", name="Result")

    @action(consumes={"X": 1}, produces={"X": 1})
    def go(self, x: str) -> str:
        return x


@workflow(inputs={"Go": str}, outputs={"Out": str, "More": str})
def parent():
    b = Both()
    connect("Go", b.A)
    connect("Go", b.C)
    connect(b.B, "Out")
    connect(b.Result, "More")
""",
    )
    for graph in (_runtime(path, "parent"), _static(path, "parent")):
        assert [port[0] for port in _ports(graph) if ":b:" in port[0]] == [
            "port:in:node:scope:root:b:Result",
            "port:in:node:scope:root:b:X",
            "port:out:node:scope:root:b:Result",
            "port:out:node:scope:root:b:X",
        ]
        assert [(edge["from"], edge["to"]) for edge in graph["edges"]] == [
            ("port:wf:input:Go:out", "port:in:node:scope:root:b:X"),
            ("port:wf:input:Go:out", "port:in:node:scope:root:b:Result"),
            ("port:out:node:scope:root:b:X", "port:wf:output:Out:in"),
            ("port:out:node:scope:root:b:Result", "port:wf:output:More:in"),
        ]
    assert _shared_ids(_sidecar(path, "parent")) == []


def test_a_connection_the_wrong_way_round_draws_no_second_port(tmp_path: Path) -> None:
    """The class is read: its input at a source is that input, not another
    port of the name."""
    path = _written(
        tmp_path,
        TASKS
        + """

@workflow()
def parent():
    a = Up()
    b = Up()
    connect(a.In, b.In)
""",
    )
    for graph in (_static(path, "parent"), _sidecar(path, "parent")):
        assert [port[1:3] for port in _ports(graph)] == [("In", "in"), ("Out", "out")] * 2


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


ODD = (
    TASKS
    + """

@workflow(
    inputs={"in:p:x": str, "Text": str, "Hint": str, "a-b": str, "in": str},
    outputs={"in:p:x": str, "Text": str},
)
def child():
    pass


@workflow(
    inputs={"in:p:x": str, "in:Text": str, "Text": str, "Go": str},
    outputs={"in:p:x": str, "Text": str},
)
def parent():
    up = Up()
    a = child()
"""
)


@pytest.mark.parametrize(
    ("source", "target", "written"),
    [
        ("wf:in:in:p:x", "n:up:p:In", 'connect("in:p:x", up.In)'),
        ("wf:in:in:Text", "n:up:p:In", 'connect("in:Text", up.In)'),
        ("wf:in:Text", "n:up:p:In", 'connect("Text", up.In)'),
        ("n:up:p:Out", "wf:out:in:p:x", 'connect(up.Out, "in:p:x")'),
        # An id of a diagram that says no side, and the id of the port's node.
        ("wf:Text", "n:a:p:Text", 'connect("Text", a.Text)'),
        ("wf:input:Text", "n:up:p:In", 'connect("Text", up.In)'),
        ("n:up:p:Out", "wf:output:Text", 'connect(up.Out, "Text")'),
        ("n:a:out:p:Text", "n:a:p:Hint", "connect(a.Text, a.Hint)"),
    ],
)
def test_an_end_is_read_from_the_port_that_has_the_id(
    tmp_path: Path, source: str, target: str, written: str
) -> None:
    path = _written(tmp_path, ODD)

    answer = _asked(path, "connect", workflow="parent", sourceId=source, targetId=target)

    assert answer.status == "ok", answer.message
    assert written in _lines(path)


@pytest.mark.parametrize(
    ("source", "target", "code"),
    [
        ("wf:out:in:p:x", "n:up:p:In", "invalid_source_direction"),
        ("n:up:p:Out", "wf:in:in:p:x", "invalid_target_direction"),
        ("n:a:in:p:in:p:x", "n:up:p:In", "invalid_source_direction"),
        ("n:up:p:Out", "n:a:out:p:in:p:x", "invalid_target_direction"),
        # The id says no side; the port that has it does.
        ("n:a:p:Hint", "n:up:p:In", "invalid_source_direction"),
        ("a.Hint", "n:up:p:In", "invalid_source_direction"),
        ("n:up:p:Out", "wf:in:in:Text", "invalid_target_direction"),
        ("n:up:p:Out", "wf:Go", "invalid_target_direction"),
        ("n:up:p:Out", "wf:input:Text", "invalid_target_direction"),
        # Of a diagram drawn when `Hint` was on both sides.
        ("n:a:out:p:Hint", "n:up:p:In", "invalid_source_direction"),
        ("n:a:out:p:Text", "n:a:out:p:Hint", "invalid_target_direction"),
        # A name Python writes only by `getattr`: `n.a-b` would be a subtraction.
        ("wf:in:Text", "n:a:p:a-b", "invalid_expression"),
        ("wf:in:Text", "n:a:in:p:in:p:x", "invalid_expression"),
        ("wf:in:Text", "n:a:p:in", "invalid_expression"),
    ],
)
def test_an_end_that_cannot_be_written_is_refused(
    tmp_path: Path, source: str, target: str, code: str
) -> None:
    path = _written(tmp_path, ODD)
    before = path.read_bytes()

    for op in ("checkConnection", "connect"):
        answer = _asked(path, op, workflow="parent", sourceId=source, targetId=target)
        assert (answer.status, answer.diagnostic["code"]) == ("error", code), op
        assert code != "invalid_expression" or answer.message.startswith("Python cannot write a.")

    assert path.read_bytes() == before


def test_a_side_only_connections_tell_of_refuses_nothing(tmp_path: Path) -> None:
    path = _written(
        tmp_path,
        """
        from not_installed import enhance
        from wfpy import connect, workflow


        @workflow
        def parent():
            n = enhance()
            connect("Image", n.Image)
        """,
    )
    for ends in (
        {"sourceId": "n:n:p:Image", "targetId": "wf:Image"},
        {"sourceId": "wf:in:Image", "targetId": "n:n:p:Mask"},
    ):
        answer = _asked(path, "connect", workflow="parent", **ends)
        assert answer.status == "ok", answer.message
    assert {'connect(n.Image, "Image")', 'connect("Image", n.Mask)'} <= _lines(path)


OUT, TEXT = {"type": "actor", "actor": "a", "port": "Text"}, {"type": "workflow", "name": "Text"}
#: `PAIR` with no producer into `b.Hint`: a connection can go into it.
FREE = PAIR.replace("    connect(a.Said, b.Hint)\n", "")


@pytest.mark.parametrize(
    "ends",
    [
        {"from_expr": "a.Text", "to_expr": "b.Hint"},
        {"from_expr": "a.Text", "to_expr": "b.Text"},
        {"from_expr": "a.Text", "to_expr": "wf:in:Text"},
        {"from_expr": "n:a:in:p:Text", "to_expr": "n:b:p:Hint"},
        {"from_expr": "n:a:out:p:Text", "to_expr": "n:b:p:Hint"},
        {"from_expr": "a.Text +", "to_expr": "b.Hint"},
        {"from_expr": "nobody.Text", "to_expr": "b.Hint"},
        {"from_expr": "a.Text"},
        {"source": "a.Text", "target": ""},
        {"source": "a.Text", "target": "b.Hint", "expectedRevision": "0" * 64},
        {"source": "a.Text", "to_port": {"type": "actor", "actor": "b", "port": "Hint"}},
        {"from_port": OUT, "to_port": TEXT},
        {"from_port": TEXT, "to_port": {"type": "actor", "actor": "b", "port": "Hint"}},
        {"from_port": OUT, "to_port": {"type": "elsewhere"}},
        {"from_port": TEXT, "to_expr": "b.Hint", "scope_control": "nothing"},
    ],
)
def test_a_connection_is_checked_as_it_is_written(tmp_path: Path, ends: dict[str, Any]) -> None:
    """`checkConnection` answers what `connect` does to the same request, and
    writes nothing."""
    path = _written(tmp_path, FREE)
    before = path.read_bytes()

    checked = _asked(path, "checkConnection", workflow="parent", **ends)
    assert path.read_bytes() == before
    written = _asked(path, "connect", workflow="parent", **ends)

    assert checked.status == written.status
    if written.status == "ok":
        said = checked.diagnostic
        assert f"connect({said['sourceExpr']}, {said['targetExpr']})" in _lines(path)
    elif "from_expr" in ends and "to_expr" not in ends or ends.get("target") == "":
        assert checked.diagnostic["code"] == "parse_error"  # no end at all
    else:
        assert (checked.message, checked.diagnostic) == (written.message, written.diagnostic)


def test_a_connection_is_checked_as_its_file_is_written(tmp_path: Path) -> None:
    """A file of another encoding is written only for a caller that says it
    can take it."""
    path = tmp_path / "flow.py"
    path.write_bytes(("# -*- coding: latin-1 -*-\n# é" + FREE).encode("latin-1"))
    ends = {"workflow": "parent", "from_expr": "a.Text", "to_expr": "b.Hint"}
    for more, status in (({}, "error"), ({"nonUtf8Writes": True}, "ok")):
        checked = _asked(path, "checkConnection", **ends, **more)
        written = _asked(path, "connect", **ends, **more)
        assert (checked.status, written.status) == (status, status), checked.message
        assert status == "ok" or checked.message == written.message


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


@pytest.mark.parametrize("ends", ["both", "one"])
def test_renaming_a_name_only_connections_tell_of(tmp_path: Path, ends: str) -> None:
    """`inputs=` and `outputs=` leave it out: its sides are its connections'."""
    path = _written(
        tmp_path,
        TASKS
        + """

@workflow
def parent():
    up = Up()
    connect("Text", up.In)
"""
        + ('    connect(up.Out, "Text")\n' if ends == "both" else ""),
    )
    answer = _asked(path, "renameNode", workflow="parent", old="Text", new="Words")
    if ends == "both":
        assert (answer.status, answer.diagnostic["code"]) == ("error", "ambiguous_port")
    else:
        assert answer.status == "ok", answer.message
        assert 'connect("Words", up.In)' in _lines(path)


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
