"""A port has a name and an attribute, and they may differ: `A = Port[str](
name="X")` is drawn as `X`, reached as `node.A`, and named `X` in an action's
`consumes`. Two ports of one side cannot share a name: the class is refused
where it is made, and the readings of the source say so on its node. An edit
that is given the name a diagram shows writes the attribute."""

from __future__ import annotations

import textwrap
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.runner import _build_workflow_graph, run
from wfpy.sidecar import _handle_request

HEAD = "from wfpy import Port, action, connect, if_, loop, task, workflow\n\n\n"

# `Both` has an input and an output drawn as `X`, `Plain` ports of no `name=`,
# `Two` two inputs and an output each drawn by another word than it is written.
NAMED = HEAD + textwrap.dedent(
    """
    @task
    class Plain:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value):
            return value + "p"


    @task
    class Both:
        class Ports:
            A = Port[str](direction="in", name="X")
            B = Port[str](direction="out", name="X")

        @action(consumes={"X": 1}, produces={"X": 1})
        def go(self, value):
            return value + "b"


    @task
    class Two:
        class Ports:
            Left = Port[str]("L", direction="in")
            Right = Port[str](direction="in", name="R")
            Joined = Port[str](direction="out", name="J")

        @action(consumes={"L": 1, "R": 1}, produces={"J": 1})
        def go(self, left, right):
            return left + "|" + right


    @workflow(inputs={"P": str, "Q": str}, outputs={"Res": str})
    def flow():
        a = Plain()
        b = Both()
        t = Two()
        connect("P", a.In)
        connect("Q", t.Right)
        connect(t.Joined, "Res")
    """
)

# Two inputs of one name, the second a different port: refused.
SHARED = HEAD + textwrap.dedent(
    """
    @task
    class Two:
        class Ports:
            A = Port[str](direction="in", name="X")
            B = Port[str](direction="in", name="X")
            Out = Port[str](direction="out")

        @action(consumes={"X": 1}, produces={"Out": 1})
        def go(self, value):
            return value


    @workflow(inputs={"P": str, "Q": str}, outputs={"R": str})
    def flow():
        b = Two()
        connect("P", b.A)
        connect("Q", b.B)
        connect(b.Out, "R")
    """
)


def _file(folder: Path, text: str) -> str:
    path = folder / "named.py"
    path.write_text(text, encoding="utf-8")
    return str(path)


def _ask(path: str, op: str, **args: Any) -> Any:
    return _handle_request({"file": path, "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}})


def _edit(path: str, op: str, **args: Any) -> list[str]:
    """The lines the edit `op` adds to the file."""
    before = Path(path).read_text(encoding="utf-8").splitlines()
    answer = _ask(path, op, **args)
    assert answer.status == "ok", answer.message
    after = Path(path).read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in after if line not in before]


def _run(path: str, **inputs: str) -> dict[str, Any]:
    flow = _find_workflows(_load_module(path))["flow"]
    return dict(run(flow, inputs, out_dir=Path(path).parent / "out"))


def _ports(graph: dict[str, Any]) -> dict[str, tuple[str, str, str]]:
    """Each port of a graph by its id: its node, its name, its direction. No
    two of a graph have one id."""
    held = {
        port["id"]: (node.get("label", node["id"]), port["name"], port["direction"])
        for node in graph["nodes"]
        for port in node["ports"]
    }
    assert len(held) == sum(len(node["ports"]) for node in graph["nodes"])
    return held


def _ends(graph: dict[str, Any]) -> list[tuple[str, str]]:
    """The ids of the ports each edge of a graph joins."""

    def end(value: Any) -> str:
        return str(value["portId"] if isinstance(value, dict) else value)

    return [(end(edge["from"]), end(edge["to"])) for edge in graph["edges"]]


def _end(node: str, port: str) -> dict[str, str]:
    return {"type": "actor", "actor": node, "port": port}


# ── Two ports of one side with one name ────────────────────────────────


@pytest.mark.parametrize(
    ("ports", "said"),
    [
        (
            ['A = Port[str](direction="in", name="X")', 'B = Port[str](direction="in", name="X")'],
            "K.Ports.A and K.Ports.B are two inputs named 'X' (line 8)",
        ),
        (
            ['A = Port[str](direction="out", name="X")', 'X = Port[str](direction="out")'],
            "K.Ports.A and K.Ports.X are two outputs named 'X' (line 8)",
        ),
        (
            ['A = Port[str]("X")', 'B = Port[str]("X")'],
            "K.Ports.A and K.Ports.B are two inputs named 'X' (line 8)",
        ),
        (
            ['A = Port[str](name="result")', 'B = Port[str](direction="out", name="result")'],
            "K.Ports.A and K.Ports.B are two outputs named 'result' (line 8)",
        ),
    ],
)
def test_two_ports_of_one_side_with_one_name_are_refused(
    tmp_path: Path, ports: list[str], said: str
) -> None:
    body = "@task\nclass K:\n    class Ports:\n" + "".join(f"        {p}\n" for p in ports)
    body += "    @action(consumes={})\n    def go(self): raise NotImplementedError\n"
    text = f"{HEAD}{body}\n\n@workflow\ndef flow():\n    b = K()\n"
    path = _file(tmp_path, text)
    with pytest.raises(TypeError) as refused:
        _load_module(path)
    message = str(refused.value)
    assert message.startswith(said + ". Give each a name of its own")

    # The readings of the source say the same words on the node.
    graph = _ask(path, "exportGraph").diagnostic["graph"]
    [node] = graph["nodes"]
    [notice] = [d for d in node["metadata"]["diagnostics"] if d["severity"] == "error"]
    assert (notice["code"], notice["message"]) == ("port_name_shared", message)
    assert notice["location"]["line"] == 8
    assert node["metadata"]["isErrored"] and graph["partial"]
    assert [e["message"] for e in graph["errors"]] == [message]

    document = static_graph_document(path, "flow", refused.value)
    assert document is not None
    [drawn] = document["graph"]["nodes"]
    assert [d["message"] for d in drawn["meta"]["diagnostics"] if d["severity"] == "error"] == [
        message
    ]
    assert message in drawn["meta"]["errorMessage"]
    assert "SyntaxError" not in drawn["meta"]["errorMessage"]
    assert [e["message"] for e in document["errors"]] == [f"TypeError: {message}"]


def test_a_name_a_base_has_is_refused_in_the_class_that_takes_it(tmp_path: Path) -> None:
    text = HEAD + textwrap.dedent(
        """
        class Base:
            class Ports:
                In = Port[str](direction="in")


        @task
        class K(Base):
            class Ports(Base.Ports):
                Other = Port[str](direction="in", name="In")


        @workflow
        def flow():
            b = K()
        """
    )
    path = _file(tmp_path, text)
    with pytest.raises(TypeError) as refused:
        _load_module(path)
    assert "Base.Ports.In and K.Ports.Other are two inputs named 'In' (line 13)" in str(
        refused.value
    )
    [node] = _ask(path, "exportGraph").diagnostic["graph"]["nodes"]
    assert node["metadata"]["errorMessage"] == str(refused.value)


def test_a_refused_class_is_drawn_with_an_id_for_each_port(tmp_path: Path) -> None:
    path = _file(tmp_path, SHARED)
    sidecar = _ask(path, "exportGraph").diagnostic["graph"]
    document = static_graph_document(path, "flow", ValueError("not imported"))
    assert document is not None
    for graph in (sidecar, document["graph"]):
        ends = [end for edge in _ends(graph) for end in edge]
        assert sorted(ends) == sorted(_ports(graph))  # each port with its own edge


@pytest.mark.parametrize(
    "ports",
    [
        "In = Port[str](direction='in')\n        Input = In",
        "In = Input = Port[str](direction='in')",
    ],
)
def test_two_attributes_of_one_port_are_one_port(tmp_path: Path, ports: str) -> None:
    text = HEAD + textwrap.dedent(
        """
        @task
        class K:
            class Ports:
                PORTS
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def go(self, value):
                return value


        @workflow(inputs={"P": str}, outputs={"R": str})
        def flow():
            b = K()
            connect("P", b.Input)
            connect(b.Out, "R")
        """
    ).replace("PORTS", ports)
    path = _file(tmp_path, text)
    assert _run(path, P="x") == {"R": ["x"]}
    flow = _find_workflows(_load_module(path))["flow"]
    runtime = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"]
    document = static_graph_document(path, "flow", ValueError("not imported"))
    assert document is not None
    sidecar = _ask(path, "exportGraph").diagnostic["graph"]
    drawn = []
    for graph in (runtime, document["graph"], sidecar):
        [ports_of] = [n["ports"] for n in graph["nodes"] if len(n["ports"]) > 1]
        assert set(_ports(graph)) == {end for edge in _ends(graph) for end in edge}
        at = [(p.get("source") or p.get("location"))["line"] for p in ports_of]
        drawn.append([(p["name"], p["direction"], line) for p, line in zip(ports_of, at)])
    assert drawn[0] == drawn[1] == drawn[2]
    assert [name for name, _side, _line in drawn[0]] == ["In", "Out"]
    # The port is one, so a second connection of the pair is one too.
    again = _ask(path, "connect", from_expr='"P"', to_port=_end("b", "In"))
    assert again.diagnostic["code"] == "duplicate_connection"
    assert _edit(path, "deleteEdge", from_expr='"P"', to_expr="b.In") == []
    assert "b.Input" not in Path(path).read_text(encoding="utf-8")


# ── The three readings of ports named otherwise than they are written ──


def test_the_readings_agree_on_ports_named_otherwise(tmp_path: Path) -> None:
    text = NAMED + "    connect(a.Out, b.A)\n    connect(b.B, t.Left)\n"
    path = _file(tmp_path, text)
    flow = _find_workflows(_load_module(path))["flow"]
    runtime = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"]
    document = static_graph_document(path, "flow", ValueError("not imported"))
    assert document is not None
    sidecar = _ask(path, "exportGraph").diagnostic["graph"]

    drawn = []
    for graph in (runtime, document["graph"], sidecar):
        ports = _ports(graph)
        edges = [(ports[source], ports[target]) for source, target in _ends(graph)]
        # The runtime says a side as it is written, the sidecar as it is drawn.
        drawn.append((sorted(ports.values()), sorted(edges)))
    assert drawn[0] == drawn[1] == drawn[2]
    assert ("b", "X", "in") in drawn[0][0] and ("b", "X", "out") in drawn[0][0]
    assert _ports(document["graph"]) == _ports(runtime)


# ── An edit given the name ─────────────────────────────────────────────


def test_a_connection_asked_for_by_name_is_written_by_attribute_and_runs(tmp_path: Path) -> None:
    path = _file(tmp_path, NAMED)
    assert _edit(path, "connect", from_port=_end("a", "Out"), to_port=_end("b", "X")) == [
        "connect(a.Out, b.A)"
    ]
    assert _edit(path, "connect", from_port=_end("b", "X"), to_port=_end("t", "L")) == [
        "connect(b.B, t.Left)"
    ]
    assert _run(path, P="x", Q="q") == {"Res": ["xpb|q"]}
    # Asked again, by either word, it is the connection the file has.
    for port in ("L", "Left"):
        again = _ask(path, "connect", from_expr="b.X", to_expr=f"t.{port}")
        assert (again.status, again.diagnostic["code"]) == ("error", "duplicate_connection")
        dry = _ask(path, "checkConnection", source="b.X", target=f"t.{port}")
        assert dry.diagnostic["code"] == "duplicate_connection"


@pytest.mark.parametrize(
    "ends",
    [
        {"from_expr": "a.Out", "to_expr": "b.X"},
        {"from_expr": "a.Out", "to_port": _end("b", "X")},
        {"from_expr": "a.Out", "to_expr": "b.A"},
        {"source": "a.Out", "target": "b.X"},
        {"sourceId": "n:a:p:Out", "targetId": "n:b:p:A"},
        {"sourceId": "n:a:p:Out", "targetId": "n:b:in:p:X"},
    ],
)
def test_every_form_of_an_end_writes_the_attribute(tmp_path: Path, ends: dict[str, Any]) -> None:
    path = _file(tmp_path, NAMED)
    if "source" in ends or "sourceId" in ends:
        assert _ask(path, "checkConnection", **ends).status == "ok"
    assert _edit(path, "connect", **ends) == ["connect(a.Out, b.A)"]


def test_a_connection_is_deleted_by_the_names_a_diagram_shows(tmp_path: Path) -> None:
    text = NAMED + "    connect(a.Out, b.A)\n    connect(b.B, t.Left)\n"
    path = _file(tmp_path, text)
    for source, target, line in (("b.X", "t.L", "connect(b.B"), ("a.Out", "b.X", "connect(a.Out")):
        assert _edit(path, "deleteEdge", from_expr=source, to_expr=target) == []
        assert line not in Path(path).read_text(encoding="utf-8")
    assert _ask(path, "deleteEdge", from_expr="b.X", to_expr="t.L").status == "error"


def test_a_connection_the_wrong_way_round_is_deleted(tmp_path: Path) -> None:
    path = _file(tmp_path, NAMED + "    connect(a.Out, b.B)\n")  # a run makes it
    assert _edit(path, "deleteEdge", from_expr="a.Out", to_expr="b.X") == []
    assert Path(path).read_text(encoding="utf-8") == NAMED


@pytest.mark.parametrize("name", ["my port", "v1.2", "a-b", "class"])
def test_a_name_python_could_not_write_is_written_by_the_attribute(
    tmp_path: Path, name: str
) -> None:
    text = NAMED.replace('Left = Port[str]("L"', f'Left = Port[str]("{name}"')
    path = _file(tmp_path, text.replace('consumes={"L"', f'consumes={{"{name}"'))
    added = _edit(path, "connect", from_port=_end("a", "Out"), to_port=_end("t", name))
    assert added == ["connect(a.Out, t.Left)"]
    assert _run(path, P="x", Q="q") == {"Res": ["xp|q"]}
    assert _edit(path, "deleteEdge", from_expr="a.Out", to_expr=f"t.{name}") == []
    assert "t.Left" not in Path(path).read_text(encoding="utf-8")


@pytest.mark.parametrize(
    ("op", "args", "written"),
    [
        ("createIf", {"name": "c", "condition_expr": "b.X"}, "c = if_(b.B)"),
        ("createLoop", {"name": "c", "iterable_expr": "b.X"}, "c = loop(b.B)"),
        ("wrapInIf", {"node_names": ["t"], "condition_expr": "b.X"}, "if_1 = if_(b.B)"),
        ("wrapInLoop", {"node_names": ["t"], "iterable_expr": "b.X"}, "loop_1 = loop(b.B)"),
    ],
)
def test_a_construct_reads_the_output_of_the_name(
    tmp_path: Path, op: str, args: dict[str, Any], written: str
) -> None:
    assert written in _edit(_file(tmp_path, NAMED), op, **args)


@pytest.mark.parametrize("form", ["port", "object", "expression", "id"])
def test_a_named_port_of_a_node_below_is_written_by_its_attribute_below_it(
    tmp_path: Path, form: str
) -> None:
    """The line goes below what makes both nodes, however it is written, and
    an unknown node is refused as one, whatever its port's word is."""
    text = NAMED.replace("    t = Two()\n", "").replace('    connect("Q", t.Right)\n', "")
    text = text.replace(
        "    connect(t.Joined",
        '    t: Two = Two()\n    connect("Q", t.Right)\n    connect(t.Joined',
    )
    path = _file(tmp_path, text)

    def ends(source: str, target: str) -> dict[str, Any]:
        if form == "port":
            return {"from_port": _end(source, "Out"), "to_port": _end(target, "L")}
        if form == "object":
            return {"source": _end(source, "Out"), "target": _end(target, "L")}
        if form == "expression":
            return {"from_expr": f"{source}.Out", "to_expr": f"{target}.L"}
        return {"sourceId": f"n:{source}:p:Out", "targetId": f"n:{target}:p:L"}

    for op in ("checkConnection", "connect"):
        refused = _ask(path, op, **ends("a", "nobody"))
        assert (refused.status, refused.message) == ("error", "unknown node: nobody")
    assert _edit(path, "connect", **ends("a", "t")) == ["connect(a.Out, t.Left)"]
    assert _run(path, P="x", Q="q") == {"Res": ["xp|q"]}


SWAPPED = HEAD + textwrap.dedent(
    """
    @task
    class K:
        class Ports:
            A = Port[str](direction="in", name="B")
            B = Port[str](direction="in", name="A")
            Out = Port[str](direction="out")

        @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
        def go(self, a, b):
            return "A=" + a + " B=" + b


    @workflow(inputs={"P": str, "Q": str}, outputs={"R": str})
    def flow():
        b = K()
        connect(b.Out, "R")
    """
)


def test_a_name_that_is_another_ports_attribute(tmp_path: Path) -> None:
    """What a diagram shows is a name; an expression and an id are Python."""
    path = _file(tmp_path, SWAPPED)
    p, q = {"type": "workflow", "name": "P"}, {"type": "workflow", "name": "Q"}
    assert _edit(path, "connect", from_port=p, to_port=_end("b", "A")) == ['connect("P", b.B)']
    assert _edit(path, "connect", sourceId="wf:Q", targetId="n:b:p:A") == ['connect("Q", b.A)']
    assert _run(path, P="p", Q="q") == {"R": ["A=p B=q"]}
    # `Q` into both: `P` goes first, since a port takes one connection.
    _edit(path, "deleteEdge", from_expr='"P"', to_expr="b.B")
    _edit(path, "connect", from_port=q, to_port=_end("b", "A"))
    # `Q` to `b.A` is one connection as a diagram shows it, another in Python.
    before = Path(path).read_text(encoding="utf-8")
    either = _ask(path, "deleteEdge", from_expr='"Q"', to_expr="b.A")
    assert (either.status, either.diagnostic["code"]) == ("error", "ambiguous_port")
    assert Path(path).read_text(encoding="utf-8") == before


def test_the_attribute_a_class_has_is_the_port_meant(tmp_path: Path) -> None:
    """`b.A` is an input, though the output `B` is named `A`: it is refused, and
    the other port is not written in its place. By the name a diagram shows, `A`
    is that output."""
    text = """\
from wfpy import Port, action, connect, task, workflow


@task
class K:
    class Ports:
        A = Port[str](direction="in", name="L")
        B = Port[str](direction="out", name="A")

    @action(consumes={"A": 1}, produces={"B": 1})
    def go(self, a):
        return a


@workflow
def flow():
    b, c = K(), K()
"""
    path = _file(tmp_path, text)
    said = "b.A cannot give a value: it is an input of b. Use b.B."
    for ends in (
        {"from_expr": "b.A", "to_expr": "c.A"},
        {"sourceId": "n:b:p:A", "targetId": "n:c:p:L"},
    ):
        for op in ("connect", "checkConnection"):
            answer = _ask(path, op, **ends)
            assert (answer.status, answer.message) == ("error", said), ends
    assert Path(path).read_text(encoding="utf-8") == text
    shown = {"from_port": _end("b", "A"), "to_port": _end("c", "L")}
    assert _edit(path, "connect", **shown) == ["connect(b.B, c.A)"]


# ── Refused, and never a guess ─────────────────────────────────────────

_NO_SOURCE = "b.A cannot give a value: it is an input of b. Use b.B."
_NO_TARGET = "b.B cannot take a value: it is an output of b. Use b.A."

@pytest.mark.parametrize(
    ("source", "target", "code", "said"),
    [
        ("a.Out", "b.Nothing", "port_not_found", "'Both' has no port 'Nothing'"),
        ("a.Nothing", "b.X", "port_not_found", "'Plain' has no port 'Nothing'"),
        ("b.A", "t.L", "invalid_source_direction", _NO_SOURCE),
        ("a.Out", "b.B", "invalid_target_direction", _NO_TARGET),
    ],
)
def test_an_end_that_is_no_port_is_refused(
    tmp_path: Path, source: str, target: str, code: str, said: str
) -> None:
    path = _file(tmp_path, NAMED)
    for op, ends in (
        ("connect", {"from_expr": source, "to_expr": target}),
        ("checkConnection", {"source": source, "target": target}),
    ):
        answer = _ask(path, op, **ends)
        assert (answer.status, answer.diagnostic["code"], answer.message) == ("error", code, said)
    assert Path(path).read_text(encoding="utf-8") == NAMED


def test_the_type_of_a_port_is_held_by_its_name_too(tmp_path: Path) -> None:
    path = _file(tmp_path, NAMED.replace('Left = Port[str]("L"', 'Left = Port[int]("L"'))
    for port in ("L", "Left"):
        for op, ends in (
            ("connect", {"from_expr": "a.Out", "to_expr": f"t.{port}"}),
            ("checkConnection", {"source": "a.Out", "target": f"t.{port}"}),
        ):
            assert _ask(path, op, **ends).diagnostic["code"] == "type_mismatch"


def test_a_name_two_ports_share_is_refused_in_the_words_of_the_class(tmp_path: Path) -> None:
    path = _file(tmp_path, SHARED)
    answer = _ask(
        path, "connect", from_port={"type": "workflow", "name": "P"}, to_port=_end("b", "X")
    )
    assert answer.diagnostic["code"] == "ambiguous_port"
    assert answer.message.startswith("Two.Ports.A and Two.Ports.B are two inputs named 'X'")


UNREAD = {
    "a class of an installed package": ("from elsewhere import K", ""),
    "a port a function makes": (
        "",
        "@task\nclass K:\n    class Ports:\n        A = make()\n",
    ),
    "a name written by a name": (
        "SHOWN = 'X'",
        "@task\nclass K:\n    class Ports:\n        A = Port[str](direction='in', name=SHOWN)\n",
    ),
    "ports held by a name": (
        "from elsewhere import Shared",
        "@task\nclass K:\n    Ports = Shared\n",
    ),
}


@pytest.mark.parametrize("form", UNREAD)
def test_a_name_of_a_class_that_is_not_read_is_refused(tmp_path: Path, form: str) -> None:
    before, written = UNREAD[form]
    text = (
        f'{HEAD}{before}\n\n{written}\n\n@workflow(inputs={{"P": str}})\ndef flow():\n    b = K()\n'
    )
    path = _file(tmp_path, text)
    p = {"type": "workflow", "name": "P"}
    answer = _ask(path, "connect", from_port=p, to_port=_end("b", "X"))
    assert (answer.status, answer.diagnostic["code"]) == ("error", "port_not_read")
    assert answer.message.startswith("wfpy cannot read the ports of K, ")
    assert Path(path).read_text(encoding="utf-8") == text
    # An expression is the caller's Python, and a word the file writes of the
    # class is an attribute of it.
    assert _edit(path, "connect", from_expr='"P"', to_expr="b.A") == ['connect("P", b.A)']
    _edit(path, "deleteEdge", from_expr='"P"', to_expr="b.A")
    again = text + '    c = K()\n    connect("P", c.X)\n'
    Path(path).write_text(again, encoding="utf-8")
    assert _edit(path, "connect", from_port=p, to_port=_end("b", "X")) == ['connect("P", b.X)']


# ── Edits of the class, given the name a diagram shows ─────────────────


@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("renamePort", {"entity": "Both", "newValue": "Y"}),
        ("deleteEntityPort", {"entityType": "Both"}),
    ],
)
def test_a_port_named_by_name_is_renamed_and_deleted_in_the_file(
    tmp_path: Path, op: str, args: dict[str, Any]
) -> None:
    path = _file(tmp_path, NAMED)
    answer = _handle_request(
        {
            "file": path,
            "op": f"wfpy.{op}",
            "args": {"portName": "X", "portDirection": "out", **args},
        }
    )
    assert (answer.status, answer.diagnostic["code"]) == ("error", "named_port")
    assert answer.message.startswith("port 'X' of Both is written as Both.Ports.B, with name='X'")
    assert Path(path).read_text(encoding="utf-8") == NAMED


def test_the_type_of_a_port_named_by_name_is_changed(tmp_path: Path) -> None:
    path = _file(tmp_path, NAMED)
    args = {"entity": "Both", "portDirection": "out", "portName": "X", "newValue": "int"}
    answer = _handle_request({"file": path, "op": "wfpy.updatePortType", "args": args})
    assert answer.status == "ok", answer.message
    assert 'B = Port[int](direction="out", name="X")' in Path(path).read_text(encoding="utf-8")


def test_a_node_with_a_pair_is_pasted_with_its_connections(tmp_path: Path) -> None:
    """What an editor sends for a paste: the node, then each connection by the
    names it shows."""
    path = _file(tmp_path, NAMED)
    assert _edit(path, "createNode", type="Both", name="c") == ["c = Both()"]
    for source, target, line in (
        (_end("a", "Out"), _end("c", "X"), "connect(a.Out, c.A)"),
        (_end("c", "X"), _end("t", "L"), "connect(c.B, t.Left)"),
    ):
        said = _ask(path, "checkConnection", from_port=source, to_port=target).diagnostic
        assert f"connect({said['sourceExpr']}, {said['targetExpr']})" == line
        assert _edit(path, "connect", from_port=source, to_port=target) == [line]
    assert _run(path, P="x", Q="q") == {"Res": ["xpb|q"]}


def test_one_port_of_a_pair_is_renamed_or_retyped_alone(tmp_path: Path) -> None:
    path = _file(tmp_path, NAMED + "    connect(a.Out, b.A)\n    connect(b.B, t.Left)\n")

    def edit(op: str, **args: Any) -> None:
        given = {"entity": "Both", **args}
        answer = _handle_request({"file": path, "op": f"wfpy.{op}", "args": given})
        assert answer.status == "ok", answer.message

    edit("renamePort", portDirection="out", portName="B", newValue="Said")
    edit("updatePortType", portDirection="in", portName="X", newValue="object")
    text = Path(path).read_text(encoding="utf-8")
    assert 'A = Port[object](direction="in", name="X")' in text
    assert 'Said = Port[str](direction="out", name="X")' in text
    assert "connect(a.Out, b.A)" in text and "connect(b.Said, t.Left)" in text
    assert _run(path, P="x", Q="q") == {"Res": ["xpb|q"]}


@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("createEntityPort", {"entityType": "Two", "portName": "L", "portType": "str"}),
        ("renamePort", {"entity": "Three", "portName": "Free", "newValue": "L"}),
    ],
)
def test_no_edit_gives_a_port_the_name_of_another(
    tmp_path: Path, op: str, args: dict[str, Any]
) -> None:
    text = NAMED + textwrap.dedent(
        """

        @task
        class Three:
            class Ports:
                Left = Port[str](direction="in", name="L")
                Free = Port[str](direction="in")
        """
    )
    path = _file(tmp_path, text)
    given = {"portDirection": "in", **args}
    answer = _handle_request({"file": path, "op": f"wfpy.{op}", "args": given})
    assert (answer.status, answer.diagnostic["code"]) == ("error", "port_exists")
    assert Path(path).read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("renamePort", {"entity": "K", "portDirection": "in", "portName": "In", "newValue": "Y"}),
        ("deleteEntityPort", {"entityType": "K", "portDirection": "in", "portName": "In"}),
        ("reorderEntityPorts", {"entity": "K", "order": ["Out", "In"]}),
    ],
)
def test_a_port_with_a_second_attribute_is_edited_in_the_file(
    tmp_path: Path, op: str, args: dict[str, Any]
) -> None:
    text = HEAD + textwrap.dedent(
        """
        @task
        class K:
            class Ports:
                In = Port[str](direction="in")
                Input = In
                Out = Port[str](direction="out")
        """
    )
    path = _file(tmp_path, text)
    answer = _handle_request({"file": path, "op": f"wfpy.{op}", "args": args})
    assert answer.status == "error" and "in the file" in answer.message
    assert Path(path).read_text(encoding="utf-8") == text
