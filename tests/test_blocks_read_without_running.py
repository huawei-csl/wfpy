"""What the `if`s and `for`s of a body make, in a drawing of the source.

The sidecar's export and the document of a file that does not import read each
part of an `if`, and the body of a `for` once, as the body's own statements.
Each row of `BODIES` is a body, the arguments of its runs, and the edges that
the reading draws: held to be those of the runs, all of them together, but for
the edges that are written in the row as left out or as drawn beside.
"""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from test_port_edits_follow_nodes import _calls
from wfpy import rewrite
from wfpy._block_frames import Sources
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import FEATURES, _handle_request

HEAD = """\
from contextlib import nullcontext

from wfpy import Port, connect, task, workflow


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
        More = Port[str](direction="out")

    def action(self, In: str) -> tuple[str, str]:
        return In, In


class B(A):
    pass


class C(A):
    pass


class D(A):
    pass


def after(source, made):
    connect(source, made.In)
    return made


@workflow(
    inputs={"X": str, "Y": str},
    outputs={"R": str, "S": str, "T": str},
)
"""

BOTH_ARMS = """
if f:
    model = A()
else:
    model = B()
connect("X", model.In)
connect(model.Out, "R")
"""
CHAIN = """
last = "X"
for i in range(f):
    a = A()
    connect(last, a.In)
    last = a.Out
connect(last, "R")
"""

# A body; the values of `f` and of `g` in its runs; and its edges. One that no
# run of those makes begins with `+`, and one of them that is not drawn with `-`.
BODIES: dict[str, tuple[str, str, str]] = {
    "a name of both arms": (
        BOTH_ARMS,
        "0 1",
        "X>then:model X>else:model then:model>R else:model>R",
    ),
    "a name one arm binds again": (
        """
        a = A()
        if f:
            b = B()
            connect(a.Out, b.In)
            a = b
        c = C()
        connect(a.Out, c.In)
        """,
        "0 1",
        "a>b b>c a>c",
    ),
    "two names that go together": (
        """
        if f == 1:
            p, q = A(), B()
        elif f:
            p = q = C()
        else:
            p, q = B(), D()
        connect("X", p.In)
        connect(q.Out, "R")
        """,
        "0 1 2",
        "X>then:p X>elif1:p X>else:p then:q>R elif1:p>R else:q>R",
    ),
    "the two of one arm, and never one of each": (
        """
        if f:
            p, q = A(), B()
        else:
            p, q = C(), D()
        connect(p.Out, q.In)
        """,
        "0 1",
        "then:p>then:q else:p>else:q",
    ),
    "a name that holds a port": (
        """
        a = A()
        if f:
            given = a.Out
        elif g:
            given = a.More
        else:
            given = "X"
        connect(given, "R")
        """,
        "0 1 0,1",
        "a>R a.More>R X>R",
    ),
    "two blocks that ask two things": (
        """
        if f:
            p = A()
        else:
            p = B()
        if g:
            q = C()
        else:
            q = D()
        connect(p.Out, q.In)
        """,
        "0,0 0,1 1,0 1,1",
        "block:1.then:p>block:2.then:q block:1.then:p>block:2.else:q "
        "block:1.else:p>block:2.then:q block:1.else:p>block:2.else:q",
    ),
    "the same port in each arm": (
        """
        a = A()
        if f:
            connect("X", a.In)
        else:
            connect("Y", a.In)
        """,
        "0 1",
        "X>a Y>a",
    ),
    "an arm that returns": (
        """
        a = A()
        connect("X", a.In)
        if f:
            connect(a.Out, "R")
            return
        b = B()
        connect(a.Out, b.In)
        """,
        "0 1",
        "X>a a>R a>b",
    ),
    "a name bound only in the arm that goes on": (
        """
        if f:
            return
        else:
            a = A()
        connect("X", a.In)
        """,
        "0 1",
        "X>a",
    ),
    "a helper in an arm, and one of its node": (
        """
        a = A()
        if f:
            a = after(a.Out, D())
        last = after(a.Out, B())
        """,
        "0 1",
        "a_1>a a>last a_1>last",
    ),
    "a name the arm deletes": (
        """
        a = b = A()
        if f:
            del a
        connect("X", b.In)
        """,
        "0 1",
        "X>a",
    ),
    "a block in a `with`": (
        """
        with nullcontext():
            if f:
                a = A()
                connect("X", a.In)
        """,
        "0 1",
        "X>a",
    ),
    "a `for` over nodes": (
        """
        a, b = A(), B()
        for x in (a, b):
            connect("X", x.In)
        """,
        "0",
        "X>a X>b",
    ),
    "a chain of them": (
        """
        a, b, c = A(), B(), C()
        last = a
        for i, x in enumerate([b, c]):
            connect(last.Out, x.In)
            last = x
        connect(last.Out, "R")
        """,
        "0",
        "a>b b>c c>R",
    ),
    "pairs of them": (
        """
        for made, out in zip((A(), B()), ("R", "S")):
            connect(made.Out, out)
        """,
        "0",
        "a>R made>S",
    ),
    "a chain of nodes the turns make": (
        CHAIN,
        "0 1 3",
        # Two turns are one node in this drawing: what joins them is no edge.
        "X>a a>R X>R -a>a",
    ),
    "one node a turn, each joined to nodes above": (
        """
        a, b = A(), B()
        for x in (a, b):
            c = C()
            connect(x.Out, c.In)
        connect(c.Out, "R")
        """,
        "0",
        "a>c b>c c>R",
    ),
    "a `for` left by a `break`": (
        """
        a = A()
        for i in range(f):
            if i == g:
                connect(a.Out, "R")
                break
            b = B()
            a = b
        else:
            connect(a.Out, "S")
        connect("X", a.In)
        """,
        "0 2,5 2,0 2,1",
        # The body of a `for` is drawn as its first turn has it: in it, `a` is
        # the node above.
        "a>R -b>R a>S b>S X>a X>b",
    ),
    "a turn that a `continue` ends": (
        """
        a = A()
        for i in range(f):
            if i == g:
                continue
            a = B()
        connect("X", a.In)
        """,
        "0 1,0 1,5",
        "X>a_1 X>a",
    ),
    "an `if` in a `for`": (
        """
        last = "X"
        for i in range(f):
            if i == g:
                a = A()
            else:
                a = B()
            connect(last, a.In)
            last = a.Out
        connect(last, "R")
        """,
        "0 1,0 1,1 2,0 2,1",
        "X>R X>then:a X>else:a then:a>R else:a>R -then:a>else:a -else:a>then:a",
    ),
    "a name with no value in an arm": (
        """
        a = None
        if f:
            a = A()
        if a is not None:
            connect("X", a.In)
        """,
        "0 1",
        "X>a",
    ),
    "a part that reads what another binds": (
        """
        if f:
            a = A()
        if f:
            connect("X", a.In)
        """,
        "0 1",
        "X>a",
    ),
}


def _flow(body: str, head: str = HEAD) -> str:
    lines = textwrap.indent(textwrap.dedent(body).strip("\n"), "    ")
    return f"{head}def flow(f: int = 0, g: int = 0):\n{lines}\n"


def _edges(graph: dict[str, Any], names: dict[str, str]) -> set[str]:
    """`a>b`, and the port where it is not `Out`, by the names of the nodes."""
    ports = {
        port["id"]: names.get(node["id"], node["label"])
        + ("" if node["kind"] != "internal" or port["name"] in ("In", "Out") else ".More")
        for node in graph["nodes"]
        for port in node["ports"]
    }
    return {f"{ports[edge['from']]}>{ports[edge['to']]}" for edge in graph["edges"]}


@pytest.mark.parametrize("name", BODIES)
def test_the_edges_read_are_those_of_the_runs(tmp_path: Path, name: str) -> None:
    file = tmp_path / "flow.py"
    file.write_text(_flow(BODIES[name][0]), encoding="utf-8")
    drawn = static_graph_document(str(file), "flow", RuntimeError("drawn"))
    assert drawn is not None
    read = drawn["graph"]
    # A node by the line that makes it, and its type: as the row says it.
    lines: dict[tuple[int, str], str] = {}
    names: dict[str, str] = {}
    for node in read["nodes"]:
        if node["kind"] == "internal":
            short = node["id"].removeprefix("node:scope:root:")
            if "block:2" not in BODIES[name][2]:
                short = short.rpartition(".")[2]
            names[node["id"]] = lines[node["location"]["line"], node["type"]] = short
    made: set[str] = set()
    for given in BODIES[name][1].split():
        values = dict(zip("fg", map(int, given.split(","))))
        workflow = _load_module(str(file)).flow._wfpy_workflow
        ran = export_graph_json(_build_workflow_graph(workflow, (), values))["graph"]
        by_line = {
            node["id"]: lines[node["location"]["line"], node["type"]]
            for node in ran["nodes"]
            if node["kind"] == "internal"
        }
        made |= _edges(ran, by_line)

    said = BODIES[name][2].split()
    assert _edges(read, names) == {edge.lstrip("+") for edge in said if edge[0] != "-"}
    assert made == {edge.lstrip("-") for edge in said if edge[0] != "+"}
    # No run raises at a line of these: the drawing says no error but the one
    # that it was asked with.
    assert [error["message"] for error in drawn["errors"]] == ["RuntimeError: drawn"]


def _sidecar(folder: Path, body: str, head: str = HEAD) -> dict[str, Any]:
    file = folder / "flow.py"
    file.write_text(_flow(body, head), encoding="utf-8")
    reply = _handle_request({"file": str(file), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert reply.status == "ok", reply.message
    graph: dict[str, Any] = (reply.diagnostic or {})["graph"]
    return graph


# ── Names and ids ─────────────────────────────────────────────────────


def test_two_nodes_of_one_name_have_the_part_in_their_ids(tmp_path: Path) -> None:
    graph = _sidecar(tmp_path, BOTH_ARMS)

    made = [node for node in graph["nodes"] if node["kind"] not in ("wf-input", "wf-output")]
    assert [(n["id"], n["label"], n["scope"], n["ref"]) for n in made] == [
        ("block:1.then:model", "model", "block:1.then", "A"),
        ("block:1.else:model", "model", "block:1.else", "B"),
    ]
    assert [port["id"] for port in made[1]["ports"]] == [
        "n:block:1.else:model:p:In",
        "n:block:1.else:model:p:Out",
        "n:block:1.else:model:p:More",
    ]
    ends = [edge["to"] for edge in graph["edges"]][:2]
    assert [(end["nodeId"], end["label"], end["portId"]) for end in ends] == [
        ("block:1.then:model", "model", "n:block:1.then:model:p:In"),
        ("block:1.else:model", "model", "n:block:1.else:model:p:In"),
    ]


@pytest.mark.parametrize(
    ("body", "drawn_as", "said"),
    [
        # Both the names that the run may give it.
        ("a = b = A()\nif f:\n    a = B()", ["a_1", "a"], ["a_1"]),
        ("if f:\n    one = after('X', A())\nafter('Y', A())", ["one", "a_1"], ["a_1"]),
        # Each way through the body gives it the one name.
        ("a = A()\nif f:\n    b = a", ["a"], []),
        ("if f:\n    a = A()\n    return\na = B()", ["then:a", "a"], []),
        ("q = A()\nfor i in range(f):\n    p = B()", ["q", "p"], []),
        # One turn of a `for` makes an `a`, and two a `p_1` and a `p_2`; a
        # later `for` counts on from there, and a name goes from one node to
        # the other with each turn.
        ("for i in range(f):\n    p = A()\np = B()", ["p_1", "p"], ["p_1"]),
        (
            "for i in range(f):\n    p = A()\nfor i in range(f):\n    p = B()",
            ["p", "p_1"],
            ["p", "p_1"],
        ),
        ("p, q = A(), B()\nfor i in range(f):\n    p, q = q, p", ["a", "b"], ["a", "b"]),
    ],
)
def test_a_name_that_depends_on_the_way_is_said_not_to_be_known(
    tmp_path: Path, body: str, drawn_as: list[str], said: list[str]
) -> None:
    graph = _sidecar(tmp_path, body)
    made = [node for node in graph["nodes"] if node["kind"] not in ("wf-input", "wf-output")]

    assert [
        node["id"].removeprefix("block:1.").removeprefix("block:1:") for node in made
    ] == drawn_as
    told = [n["id"] for n in made if (n.get("metadata") or {}).get("nameWithheld")]
    assert told == said


# ── What is said ──────────────────────────────────────────────────────


def _said(graph: dict[str, Any]) -> list[tuple[str, str, int]]:
    entries = graph.get("errors") or []
    return [(e["severity"], e["code"], e["location"]["line"] - LINE) for e in entries]


LINE = HEAD.count("\n") + 1


@pytest.mark.parametrize(
    ("body", "said"),
    [
        # What a run refuses only if it comes to the line.
        ("a = A()\nif f:\n    connect(a, 'R')", [("warning", "node_not_port", 3)]),
        ("a = A()\nif f:\n    connect(a.Out)", [("warning", "wrong_arguments", 3)]),
        ("a = A()\nif f:\n    connect(a.In, 'R')", []),
        ("a = A()\nif f:\n    connect('X', a.In)\nconnect('Y', a.In)", []),
        ("a = A()\nfor i in range(f):\n    connect('X', a.In)\n    connect('X', a.In)", []),
        # The same outside a block is refused whatever happens.
        ("a = A()\nconnect(a, 'R')", [("error", "node_not_port", 2)]),
        ("a = A()\nconnect(a.In, 'R')", [("error", "invalid_source_direction", 2)]),
        # What only a run can say, beside what is drawn, and alone.
        (
            "a = A()\nif f:\n    a = [a][0]\nconnect(a.Out, 'R')",
            [("warning", "end_not_read", 4)],
        ),
        # A block that is not read, in one that is.
        (
            "a = A()\nif f:\n    while g:\n        connect('X', a.In)",
            [("warning", "block_not_read", 3)],
        ),
        (
            "a = A()\nwhile g:\n    if f:\n        connect('X', a.In)",
            [("warning", "block_not_read", 2)],
        ),
    ],
)
def test_a_line_of_a_part_is_no_error(
    tmp_path: Path, body: str, said: list[tuple[str, str, int]]
) -> None:
    graph = _sidecar(tmp_path, body)

    assert _said(graph) == said
    wrong = [
        e for e in [*graph["nodes"], *graph["edges"]] if (e.get("metadata") or {}).get("isErrored")
    ]
    assert bool(wrong) == any(severity == "error" for severity, _code, _line in said)


def test_a_rule_that_a_class_breaks_is_said_of_its_node_in_a_part(tmp_path: Path) -> None:
    """As a warning: a run that does not build the part is not refused."""
    broken = HEAD.replace(
        "class B(A):\n    pass",
        "@task\nclass B:\n    class Ports:\n        In = Port[str](direction='in')\n\n"
        "    @action(consumes={'Inn': 1})\n    def go(self, text):\n        pass",
    ).replace("import Port,", "import Port, action,")
    assert broken.count("Inn") == 1

    graph = _sidecar(tmp_path, "if f:\n    b = B()", broken)

    (node,) = [node for node in graph["nodes"] if node["id"] == "b"]
    (said,) = node["metadata"]["diagnostics"]
    assert (said["severity"], said["code"]) == ("warning", "action_key")
    assert said["message"].startswith('B.go consumes "Inn", which is no port of B.')


@pytest.mark.parametrize(
    ("op", "source", "target", "gone", "written"),
    [
        ("connect", "n:block:1.then:model:p:More", "wf:S", "", '    connect(model.More, "S")'),
        ("connect", "a.More", "n:block:1.else:model:p:In", "", "    connect(a.More, model.In)"),
        ("deleteEdge", "n:a:p:Out", "n:block:1.then:model:p:In", "a.Out, model.In", ""),
        ("deleteEdge", "n:block:1.else:model:p:Out", "wf:R", "model.Out, 'R'", ""),
    ],
)
def test_an_edit_takes_the_id_of_a_port_in_a_part(
    tmp_path: Path, op: str, source: str, target: str, gone: str, written: str
) -> None:
    body = (
        "a = A()\nif f:\n    model = B()\n    connect(a.Out, model.In)\n"
        "else:\n    model = C()\nconnect(model.Out, 'R')"
    )
    file = tmp_path / "flow.py"
    file.write_text(_flow(body), encoding="utf-8")
    before = file.read_text(encoding="utf-8").splitlines()

    args = {"workflow": "flow", "source": source, "target": target}
    answer = _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})

    assert answer.status == "ok", answer.message
    after = file.read_text(encoding="utf-8").splitlines()
    assert [line for line in after if line not in before] == ([written] if written else [])
    left = [line.strip() for line in before if line not in after]
    assert left == ([f"connect({gone})"] if gone else [])


@pytest.mark.parametrize("ends", [("model.In", "a.In"), ("a.Out", "model.Out"), ("one.In", "'S'")])
def test_an_edit_refuses_what_each_run_with_the_line_would(
    tmp_path: Path, ends: tuple[str, str]
) -> None:
    """A drawing says no error of such a line, since no run may have it: the
    one that an edit is about to write is wrong whichever node the name holds."""
    body = "a = A()\nif f:\n    model = A()\n    one = A()\nelse:\n    model = A()"
    file = tmp_path / "flow.py"
    file.write_text(_flow(body), encoding="utf-8")

    args = {"workflow": "flow", "from_expr": ends[0], "to_expr": ends[1]}
    answer = _handle_request({"file": str(file), "op": "wfpy.connect", "args": args})

    assert answer.status == "error" and answer.diagnostic is not None
    assert answer.diagnostic["code"] in ("invalid_source_direction", "invalid_target_direction")
    assert file.read_text(encoding="utf-8") == _flow(body)


# ── The side that a run did not build ─────────────────────────────────

SKETCH = HEAD.replace('"X": str, "Y": str', '"Text": str').replace(
    '"R": str, "S": str, "T": str', '"Result": str'
)
UNBUILT = f"""{SKETCH}def flow(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        shorten = A()
        connect("Text", shorten.In)
        connect(shorten.Out, "Result")
    else:
        praise = B()
        connect("Text", praise.In)
        connect(praise.Out, "Result")


@workflow(inputs={{"Text": str}}, outputs={{"Result": str}})
def parent(more: bool = False):
    short = flow(limit=2)
    connect("Text", short.Text)
    connect(short.Result, "Result")
    if more:
        beside = A()
        connect("Text", beside.In)
"""


def _plan(file: Path, *options: str) -> dict[str, Any]:
    command = [sys.executable, "-m", "wfpy.cli", "plan", str(file), "--format", "graph", *options]
    done = subprocess.run(command, capture_output=True, text=True, check=True)
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def _unbuilt(graph: dict[str, Any]) -> tuple[list[dict[str, Any]], list[str]]:
    """The nodes and the edges that no run made, the ends of an edge by the
    ids of their nodes."""
    nodes = [node for node in graph["nodes"] if node.get("inactive")]
    edges = [edge for edge in graph["edges"] if edge.get("inactive")]
    return nodes, [f"{edge['fromNode']}>{edge['toNode']}" for edge in edges]


def _without_the_unbuilt(graph: dict[str, Any]) -> dict[str, Any]:
    """`graph` as a plan without the option has it."""
    gone = {part["id"] for part in (*graph["nodes"], *graph["edges"]) if part.get("inactive")}
    gone -= {frame["id"] for frame in graph["subgraphs"]}
    return {
        **graph,
        **{key: [p for p in graph[key] if p["id"] not in gone] for key in ("nodes", "edges")},
        "subgraphs": [
            {
                **frame,
                **{
                    key: [one for one in frame[key] if one not in gone]
                    for key in ("nodes", "edges")
                    if key in frame
                },
            }
            for frame in graph["subgraphs"]
        ],
    }


# The options an editor asks for its drawing with.
EDITORS = ("--hierarchy", "--best-effort")


@pytest.mark.parametrize(
    ("options", "name", "part", "line"),
    [
        (("--workflow", "flow"), "praise", "block:1.else", "praise = B()"),
        (("--workflow", "flow", *EDITORS), "praise", "block:1.else", "praise = B()"),
        # A parent's call gives the child a limit of 2.
        (("--workflow", "parent", *EDITORS), "shorten", "block:1.then", "shorten = A()"),
    ],
)
def test_the_side_that_was_not_built_is_given_when_asked(
    tmp_path: Path, options: tuple[str, ...], name: str, part: str, line: str
) -> None:
    file = tmp_path / "flow.py"
    file.write_text(UNBUILT, encoding="utf-8")
    plain, asked = (_plan(file, *options, *more) for more in ((), ("--unbuilt",)))
    if "parent" in options:
        # Each workflow has the side of its own body.
        (beside,), edges = _unbuilt(asked["graph"])
        assert beside["id"] == "unbuilt:block:1.then:beside"
        assert edges == [f"wf:input:Text>{beside['id']}"]
        assert asked["hierarchy"]["nodeCount"] == 1
        assert _without_the_unbuilt(asked["graph"]) == plain["graph"]
        (of_plain,), (of_asked,) = (d["hierarchy"]["children"] for d in (plain, asked))
        assert of_plain["nodeCount"] == of_asked["nodeCount"] == 1
        plain, asked = of_plain["graph"], of_asked["graph"]

    (node,), edges = _unbuilt(asked["graph"])
    assert (node["id"], node["label"], node["scope"]) == (f"unbuilt:{part}:{name}", name, part)
    written = UNBUILT[: UNBUILT.index(line)].count("\n") + 1
    assert node["location"] == {"file": str(file), "line": written}
    assert [port["id"] for port in node["ports"]] == [
        f"port:unbuilt:{part}:{name}:{port}" for port in ("In", "Out", "More")
    ]
    assert edges == [f"wf:input:Text>{node['id']}", f"{node['id']}>wf:output:Result"]
    frames = {frame["id"]: frame for frame in asked["graph"]["subgraphs"]}
    assert frames[part]["inactive"] is True
    assert frames[part]["nodes"] == [node["id"]]
    assert _without_the_unbuilt(asked["graph"]) == plain["graph"]


@pytest.mark.parametrize("stops", ["import not_there", "raise ValueError('here')"])
def test_a_file_that_does_not_run_whole_has_no_side_that_was_not_built(
    tmp_path: Path, stops: str
) -> None:
    """Of a file that does not import every side is drawn, and of a body that
    stopped nobody knows."""
    file = tmp_path / "flow.py"
    end = '\n\n@workflow(inputs={"Text": str}, outputs={"Result": str})\ndef parent'
    here = UNBUILT.index(end)
    file.write_text(
        f"{stops}\n{UNBUILT}"
        if stops.startswith("import")
        else f"{UNBUILT[:here]}    {stops}\n{UNBUILT[here:]}",
        encoding="utf-8",
    )
    options = ("--workflow", "flow", *EDITORS)

    asked = _plan(file, *options, "--unbuilt")

    assert asked == _plan(file, *options)
    assert _unbuilt(asked["graph"]) == ([], [])
    assert [f["id"] for f in asked["graph"]["subgraphs"]][1:] == [
        "block:1",
        "block:1.then",
        "block:1.else",
    ]


def test_an_editor_is_told_that_a_plan_takes_the_option() -> None:
    assert FEATURES["unbuiltSide"] is True


AGAIN = """
a = A()
if f:
    b = B()
    connect(a.Out, b.In)
    a = b
if g:
    connect(a.Out, "R")
"""

# A body, the arguments of its run, and the nodes and edges that it did not make.
SIDES = {
    "an `elif` chain": (
        """
        if f > 1:
            a = A()
        elif f:
            b = B()
        else:
            c = C()
        """,
        "0",
        "1.then:a 1.elif1:b",
        "",
    ),
    "a part joined to nodes above it, and to a node of a turn": (
        """
        last = "X"
        for i in range(f):
            a = A()
            connect(last, a.In)
            last = a.Out
        if g:
            b = B()
            connect(last, b.In)
            connect(a.More, "S")
        else:
            connect(last, "R")
        """,
        "3",
        "2.then:b",
        # The last turn's is the one that the name holds below.
        "a_2>2.then:b a_2>S",
    ),
    "a `for` of no turn": (
        """
        a = A()
        for i in range(f):
            b = B()
            connect(a.Out, b.In)
        """,
        "0",
        "1:b",
        "a>1:b",
    ),
    "a part in a part": (
        """
        if f:
            a = A()
            for i in range(g):
                b = B()
                connect(a.Out, b.In)
        """,
        "0",
        "1.then:a 2:b",
        "1.then:a>2:b",
    ),
    "a connection that the run made too": (
        """
        a, b = A(), B()
        if f:
            connect(a.Out, b.In)
        else:
            connect(a.Out, b.In)
            connect("X", a.In)
        """,
        "1",
        "",
        "X>a",
    ),
    "a name that a part above, which was not built, binds again": (
        AGAIN,
        "0,0",
        "1.then:b",
        "a>1.then:b a>R",
    ),
    "a name that a part above, which was built, binds again": (AGAIN, "1,0", "", "b>R"),
    "a name of two parts, of which the code below joins the one built": (
        BOTH_ARMS,
        "1",
        "1.else:model",
        "",
    ),
    "a node that a helper makes in the part": (
        """
        a = A()
        if f:
            b = after(a.Out, B())
        """,
        "0",
        "1.then:b",
        "a>1.then:b",
    ),
}


def _asked(folder: Path, text: str, **values: int) -> tuple[dict[str, Any], dict[str, Any]]:
    """The drawing of a run of `text`, and the one that has the parts that the
    run did not build too."""
    file = folder / "flow.py"
    file.write_text(text, encoding="utf-8")
    graph = _build_workflow_graph(_load_module(str(file)).flow._wfpy_workflow, (), values)
    plain = export_graph_json(graph, ((), values))["graph"]
    return plain, export_graph_json(graph, ((), values), Sources(unbuilt=True))["graph"]


@pytest.mark.parametrize("name", SIDES)
def test_a_part_that_was_not_built_says_what_the_source_writes(tmp_path: Path, name: str) -> None:
    body, given, nodes, edges = SIDES[name]
    values = dict(zip("fg", map(int, given.split(","))))

    plain, asked = _asked(tmp_path, _flow(body), **values)

    made, joined = _unbuilt(asked)
    assert [node["id"].removeprefix("unbuilt:block:") for node in made] == nodes.split()
    shown = [
        edge.replace("node:scope:root:", "")
        .replace("unbuilt:block:", "")
        .replace("wf:input:", "")
        .replace("wf:output:", "")
        for edge in joined
    ]
    assert shown == edges.split()
    assert _without_the_unbuilt(asked) == plain
    every = [part["id"] for part in (*asked["nodes"], *asked["edges"])]
    assert len(set(every)) == len(every)
    ports = {port["id"] for node in asked["nodes"] for port in node["ports"]}
    assert {edge[side] for edge in asked["edges"] for side in ("from", "to")} <= ports


def test_a_node_that_was_not_built_has_the_parameters_of_one_that_was(tmp_path: Path) -> None:
    """Each as the call writes it: only a run knows its value."""
    of_its_own = """
@task
class Say(A):
    times: int
    word: str


@workflow(inputs={"In": str}, outputs={"Out": str})
def child(k: int = 2, *more):
    connect("In", "Out")


def factory(size: int):
    @workflow(inputs={"In": str}, outputs={"Out": str})
    def inner():
        connect("In", "Out")

    return inner


def after("""
    head = HEAD.replace("\ndef after(", of_its_own)
    body = (
        'if f:\n    a = Say(word="x" * 2, times=f + 1)\n    b = A()\n'
        "    c = child(f, 3)\n    d = child()\n    e = factory(size=f)()"
    )
    built, _ = _asked(tmp_path, _flow(body, head), f=1, g=0)
    _, asked = _asked(tmp_path, _flow(body, head), f=0, g=0)

    made = {n["label"]: n["meta"] for n in built["nodes"] if not n["kind"].startswith("wf-")}
    nodes, _edges = _unbuilt(asked)
    assert [node["label"] for node in nodes] == list(made) == ["a", "b", "c", "d", "e"]
    for node in nodes:
        for key in ("parameters", "definitionParams", "variadicParameters"):
            of_a_run = made[node["label"]].get(key)
            for entry in of_a_run or ():
                entry.pop("value", None)
            assert node["meta"].get(key) == of_a_run, (node["label"], key)
    given = [[p.get("expression") for p in node["meta"]["parameters"]] for node in nodes]
    assert given == [["f + 1", '"x" * 2'], [], ["f"], [None], ["f"]]


def test_what_only_a_run_can_say_of_such_a_part_is_a_note_and_no_fault(tmp_path: Path) -> None:
    """The file ran: an editor lists the diagnostics of a node as problems. What
    a run through the part would refuse is one."""
    broken = HEAD.replace(
        "class B(A):\n    pass",
        "@task\nclass B(A):\n    @action(consumes={'Inn': 1})\n"
        "    def go(self, text):\n        pass",
    ).replace("import Port,", "import Port, action,")
    body = (
        "a = A()\nlast = [a]\nif not f:\n    b = B()\n    c = C()\n"
        "    connect(last[0].Out, c.In)\n    connect(c.Out, 'R')"
    )
    plain, asked = _asked(tmp_path, _flow(body, broken), f=1, g=0)

    line = _flow(body, broken).split("    connect(last[0]")[0].count("\n") + 1
    (wrong, right), _edges = _unbuilt(asked)
    assert right["note"] == (
        f"The connection of this node at line {line} is not drawn: `last[0].Out` says which "
        "port only in a run that builds this part."
    )
    assert "diagnostics" not in right["meta"]
    (said,) = wrong["meta"]["diagnostics"]
    assert (said["code"], "note" in wrong) == ("action_key", False)
    assert _without_the_unbuilt(asked) == plain


def test_another_workflow_of_the_name_is_not_read_for_it(tmp_path: Path) -> None:
    """The one of a factory has a place of its own: nothing is said of it that
    the other writes."""
    file = tmp_path / "flow.py"
    inner = textwrap.indent(f"{SKETCH[SKETCH.index('@workflow') :]}def flow():\n", "    ")
    file.write_text(
        f"{UNBUILT}\n\ndef factory(f):\n{inner}        if f:\n            other = C()\n\n"
        "    return flow\n",
        encoding="utf-8",
    )
    workflow = _load_module(str(file)).factory(0)._wfpy_workflow
    graph = _build_workflow_graph(workflow)

    asked = export_graph_json(graph, ((), {}), Sources(unbuilt=True))

    assert asked == export_graph_json(graph)


#: The body of a workflow of so many blocks, or of so many nodes and no block.
SIZED = {
    "ifs": lambda n: "last = A()\n" + "".join(
        f"if f > {i}:\n    b{i} = A()\n    connect(last.Out, b{i}.In)\n"
        f"else:\n    b{i} = B()\n    connect(last.Out, b{i}.In)\nlast = b{i}\n"
        for i in range(n)
    ),
    "elifs": lambda n: (
        "a = A()\nif f == 0:\n    b = A()\n"
        + "".join(f"elif f == {i + 1}:\n    b = B()\n    connect(a.Out, b.In)\n" for i in range(n))
    ),
    "fors": lambda n: "a = A()\n" + "".join(
        f"for i in range(f):\n    b{i} = B()\n    connect(a.Out, b{i}.In)\n" for i in range(n)
    ),
    "nodes": lambda n: "a = A()\n" + "".join(
        f"b{i} = B()\nconnect(a.Out, b{i}.In)\n" for i in range(n)
    ),
}  # fmt: skip
#: What an editor asks of such a body: its drawing, and one connection more.
ASKED: dict[str, dict[str, Any]] = {
    "exportWorkflowGraph": {},
    "connect": {
        "from_port": {"type": "workflow", "name": "Y"},
        "to_port": {"type": "actor", "actor": "z", "port": "In"},
    },
}


@pytest.mark.parametrize(
    ("form", "op"),
    [*((form, "exportWorkflowGraph") for form in SIZED), ("ifs", "connect"), ("elifs", "connect")],
)
def test_the_work_grows_with_the_body(tmp_path: Path, form: str, op: str) -> None:
    """Twice the blocks are twice the calls, and not four times: each node had
    the whole file written out and read again, and every statement looked at."""
    work = []
    for size in (1, 15, 30):  # the first has the imports
        path = tmp_path / f"{size}.py"
        body = textwrap.indent(SIZED[form](size) + "z = C()\n", "    ")
        path.write_text(f"{HEAD}def flow(f: int = 1) -> None:\n{body}", encoding="utf-8")
        request = {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **ASKED[op]}}
        count, reply = _calls(lambda: _handle_request(request))
        assert reply.status == "ok", reply.message
        work.append(count)

    assert work[2] < 2.3 * work[1], work


def test_a_file_that_has_the_tasks_is_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """It was read again for each node, to ask whether its type is a workflow."""
    tasks, _, flow = HEAD.rpartition("@workflow(")
    (tmp_path / "tasks.py").write_text(tasks, encoding="utf-8")
    top = f"from tasks import A, B, C\nfrom wfpy import connect, workflow\n\n\n@workflow({flow}"
    path = tmp_path / "flow.py"
    body = textwrap.indent(SIZED["ifs"](10), "    ")
    path.write_text(f"{top}def flow(f: int = 1) -> None:\n{body}", encoding="utf-8")
    read, load = [], rewrite.load_drawable_module
    monkeypatch.setattr(
        rewrite, "load_drawable_module", lambda file: read.append(file) or load(file)
    )

    request = {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    reply = _handle_request(request)

    assert reply.status == "ok", reply.message
    refs = [node.get("ref") for node in reply.diagnostic["graph"]["nodes"]]
    assert (refs.count("A"), refs.count("B")) == (11, 10)
    assert read.count(str(tmp_path / "tasks.py")) == 1
