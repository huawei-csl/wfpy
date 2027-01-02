"""The `if` and `for` of a workflow's body are frames of the drawing of its run.

`wfpy plan --format graph` says each block of the body as an entry of
`subgraphs` (`_block_frames`). The two bodies of the agreed sketch are held
field for field; each row of `BODIES` is a body and its frames, a line for each:
the id, the title, the nodes made in it, and after a dash what is said beside
the title; and then the frames of a drawing of the source, which no run made.
"""

from __future__ import annotations

import json
import textwrap
from pathlib import Path
from typing import Any

import pytest

from wfpy import _graph_export
from wfpy._block_frames import Sources, frames_of
from wfpy._checkpoint_runtime import _graph_shape
from wfpy._graph_export import export_graph_json
from wfpy._hierarchy_export import export_hierarchy
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module, _workflow_to_draw
from wfpy.graph import ConnectionRefused
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph, build_plan
from wfpy.sidecar import _handle_request

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"

HEAD = """\
from wfpy import Port, connect, task, workflow


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In: str) -> str:
        return In


class B(A):
    pass


class C(A):
    pass


def make(kind):
    return A() if kind else B()


def join(source, target):
    connect(source, target)


"""
IO = '@workflow(inputs={"Text": str}, outputs={"Result": str})\n'

SKETCH_IF = f"""{HEAD}{IO}def flow(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        shorten = A()
        connect("Text", shorten.In)
        connect(shorten.Out, "Result")
    else:
        praise = B()
        connect("Text", praise.In)
        connect(praise.Out, "Result")


{IO}def parent():
    short = flow(limit=2)
    connect("Text", short.Text)
    connect(short.Result, "Result")
"""
SKETCH_FOR = f"""{HEAD}{IO}def flow(n: int = 3):
    previous = "Text"
    for i in range(n):
        stage = A()
        connect(previous, stage.In)
        previous = stage.Out
    connect(previous, "Result")
"""
LINE = HEAD.count("\n") + 3  # the first line of a body


def _workflow(folder: Path, text: str, name: str = "flow") -> Any:
    file = folder / "flow.py"
    file.write_text(text, encoding="utf-8")
    return getattr(_load_module(str(file)), name)._wfpy_workflow


def _graph(folder: Path, text: str) -> dict[str, Any]:
    drawn: dict[str, Any] = export_graph_json(_build_workflow_graph(_workflow(folder, text)))
    return drawn["graph"]


def _frames(graph: dict[str, Any]) -> list[str]:
    """Each frame in a line; what two fields say of one thing is held here."""
    root, *frames = graph["subgraphs"]
    lines = []
    for scope in (root, *frames):
        inner = [frame["id"] for frame in frames if frame["parent"] == scope["id"]]
        held = [node["id"] for node in graph["nodes"] if node["scope"] == scope["id"]]
        assert (scope["children"], scope["nodes"]) == (inner, held)
    for frame in frames:
        kinds = [node["type"] for node in graph["nodes"] if node["id"] in frame["nodes"]]
        line = f"{frame['id']} {frame['label']}{': ' if kinds else ''}{' '.join(kinds)}"
        assert frame["titled"] is True  # else drawn in capitals
        assert frame["label"].startswith(frame.get("titleLead", ""))
        note, inactive = frame.get("note"), frame.get("inactive", False)
        assert inactive == str(note).startswith("not built")
        lines.append(f"{line} - {note}" if note else line)
    return lines


# ── The two bodies of the sketch ──────────────────────────────────────


ADD_ELIF = {"id": "add-elif", "label": "Add elif…", "ask": "Condition, for example: n > 1"}
ADD_ELSE = {"id": "add-else", "label": "Add else"}
DELETE_PART = {"id": "delete-part", "label": "Delete this part"}


def test_an_if_is_a_frame_with_one_for_each_arm(tmp_path: Path) -> None:
    graph = _graph(tmp_path, SKETCH_IF)

    file = str(tmp_path / "flow.py")
    assert graph["subgraphs"] == [
        {
            "id": "scope:root",
            "kind": "root",
            "parent": None,
            "controlNodeId": None,
            "children": ["block:1"],
            "nodes": ["wf:input:Text", "wf:output:Result"],
            "edges": [edge["id"] for edge in graph["edges"]],
        },
        {
            "id": "block:1",
            "kind": "group",
            "parent": "scope:root",
            "label": "if fast and limit > 3",
            "titled": True,
            "edgesThrough": True,
            "titleStyle": "code",
            "titleLead": "if",
            "editTitle": "fast and limit > 3",
            "editTitlePrompt": "Condition",
            "column": True,
            "source": {"file": file, "line": LINE, "endLine": LINE + 7},
            "edits": [ADD_ELIF],
            "children": ["block:1.then", "block:1.else"],
            "nodes": [],
        },
        {
            "id": "block:1.then",
            "kind": "group",
            "parent": "block:1",
            "label": "then",
            "titled": True,
            "edgesThrough": True,
            "source": {"file": file, "line": LINE + 1, "endLine": LINE + 3},
            "accepts": True,
            "children": [],
            "nodes": ["node:scope:root:shorten"],
        },
        {
            "id": "block:1.else",
            "kind": "group",
            "parent": "block:1",
            "label": "else",
            "titled": True,
            "edgesThrough": True,
            "source": {"file": file, "line": LINE + 5, "endLine": LINE + 7},
            "accepts": True,
            "edits": [DELETE_PART],
            "inactive": True,
            "note": "not built: the condition is true",
            "children": [],
            "nodes": [],
        },
    ]
    assert graph["nodes"][-1]["scope"] == "block:1.then"
    assert {edge["scope"] for edge in graph["edges"]} == {"scope:root"}


def test_the_arm_a_parents_call_builds_is_the_one_that_holds_the_node(tmp_path: Path) -> None:
    document = export_hierarchy(_workflow(tmp_path, SKETCH_IF, "parent"))

    assert len(document["graph"]["subgraphs"]) == 1  # the parent has no block
    (child,) = document["hierarchy"]["children"]
    assert _frames(child["graph"]["graph"]) == [
        "block:1 if fast and limit > 3",
        "block:1.then then - not built: the condition is false",
        "block:1.else else: B",
    ]


def test_a_for_is_one_frame_with_the_nodes_of_every_turn(tmp_path: Path) -> None:
    graph = _graph(tmp_path, SKETCH_FOR)

    made = [node["id"] for node in graph["nodes"] if node["kind"] == "internal"]
    assert len(made) == 3
    assert graph["subgraphs"][1:] == [
        {
            "id": "block:1",
            "kind": "group",
            "parent": "scope:root",
            "label": "for i in range(n)",
            "titled": True,
            "edgesThrough": True,
            "titleStyle": "code",
            "titleLead": "for",
            "editTitle": "i in range(n)",
            "editTitlePrompt": "Loop, for example: i in range(n)",
            "titleKeywords": ["in"],
            "source": {"file": str(tmp_path / "flow.py"), "line": LINE + 1, "endLine": LINE + 4},
            "note": "n = 3",
            "accepts": True,
            "children": [],
            "nodes": made,
        }
    ]


# ── Other bodies ──────────────────────────────────────────────────────

BODIES = {
    "an elif chain": (
        "limit=5",
        """
        if limit > 10:
            a = A()
        elif limit > 3:
            b = B()
        else:
            c = C()
        """,
        """
        block:1 if limit > 10
        block:1.then then - not built
        block:1.elif1 elif limit > 3: B
        block:1.else else - not built
        """,
        """
        block:1 if limit > 10
        block:1.then then: A
        block:1.elif1 elif limit > 3: B
        block:1.else else: C
        """,
    ),
    "an if in a for, each arm built by a turn": (
        "n=2",
        """
        for i in range(n):
            if i:
                a = A()
            else:
                b = B()
        """,
        """
        block:1 for i in range(n) - n = 2
        block:2 if i
        block:2.then then: A
        block:2.else else: B
        """,
        """
        block:1 for i in range(n) - drawn once: the file does not run
        block:2 if i
        block:2.then then: A
        block:2.else else: B
        """,
    ),
    "a for of no turn, whose if was never asked": (
        "n=0",
        """
        for i in range(n):
            if i:
                a = A()
            else:
                b = B()
        """,
        """
        block:1 for i in range(n) - n = 0
        block:2 if i
        block:2.then then - not built
        block:2.else else - not built
        """,
        """
        block:1 for i in range(n) - drawn once: the file does not run
        block:2 if i
        block:2.then then: A
        block:2.else else: B
        """,
    ),
    "connections only, in an arm and in a helper it calls": (
        "fast=True",
        """
        a, b = A(), B()
        if fast:
            join("Text", a.In)
        else:
            connect("Text", b.In)
        """,
        """
        block:1 if fast
        block:1.then then
        block:1.else else - not built: the condition is true
        """,
        """
        block:1 if fast
        block:1.then then
        block:1.else else
        """,
    ),
    "a for left by a break, whose else no condition chose": (
        "n=2",
        """
        for i in range(n):
            a = A()
            break
        else:
            b = B()
        """,
        """
        block:1 for i in range(n): A - n = 2
        block:1.else else
        """,
        """
        block:1 for i in range(n): A - drawn once: the file does not run
        block:1.else else: B
        """,
    ),
    "a pass in each arm, of which neither made anything": (
        "fast=True",
        """
        if fast:
            pass
        else:
            pass
        """,
        """
        block:1 if fast
        block:1.then then
        block:1.else else
        """,
        """
        block:1 if fast
        block:1.then then
        block:1.else else
        """,
    ),
    "an arm with nothing in it, beside the one that was built": (
        "fast=True",
        """
        if fast:
            a = A()
        else:
            pass
        """,
        """
        block:1 if fast
        block:1.then then: A
        block:1.else else - not built: the condition is true
        """,
        """
        block:1 if fast
        block:1.then then: A
        block:1.else else
        """,
    ),
    "the same in a for, whose other turn may have taken it": (
        "n=2",
        """
        for i in range(n):
            if i:
                a = A()
            else:
                pass
        """,
        """
        block:1 for i in range(n) - n = 2
        block:2 if i
        block:2.then then: A
        block:2.else else
        """,
        """
        block:1 for i in range(n) - drawn once: the file does not run
        block:2 if i
        block:2.then then: A
        block:2.else else
        """,
    ),
    "a node that a helper makes": (
        "fast=True",
        """
        if fast:
            a = make(1)
        else:
            b = make(0)
        """,
        # Whatever the helper would have made, the other arm was built.
        """
        block:1 if fast
        block:1.then then: A
        block:1.else else - not built: the condition is true
        """,
        # The same helper, which gives one node or another: none is drawn.
        """
        block:1 if fast
        block:1.then then
        block:1.else else
        """,
    ),
    "a block that writes nothing of the graph, around the numbers of two that do": (
        "fast=True",
        """
        if fast:
            a = A()
        for name in ("x", "y"):
            len(name)
        if not fast:
            b = B()
        """,
        """
        block:1 if fast
        block:1.then then: A
        block:3 if not fast
        block:3.then then - not built
        """,
        """
        block:1 if fast
        block:1.then then: A
        block:3 if not fast
        block:3.then then: B
        """,
    ),
    "the values a header names, and those not known": (
        'n=2, k=3, kinds=("a", "b"), long=("x" * 50,), other=object()',
        """
        k = k + 1
        for i, kind in zip(range(n), kinds):
            a = A()
        for i in range(k):
            b = B()
        for i in (long, other):
            c = C()
        """,
        """
        block:1 for i, kind in zip(range(n), kinds): A A - n = 2, kinds = ("a", "b")
        block:2 for i in range(k): B B B B
        block:3 for i in (long, other): C C
        """,
        """
        block:1 for i, kind in zip(range(n), kinds): A - drawn once: the file does not run
        block:2 for i in range(k): B - drawn once: the file does not run
        block:3 for i in (long, other): C - drawn once: the file does not run
        """,
    ),
}


def _text(name: str) -> str:
    given, body, _frames_of_a_run, _frames_read = BODIES[name]
    lines = "".join(line[4:] + "\n" for line in body.strip("\n").split("\n")[:-1])
    return f"{HEAD}{IO}def flow({given}):\n{lines}"


def _lines(frames: str) -> list[str]:
    return [line.strip() for line in frames.strip().split("\n")]


@pytest.mark.parametrize("name", BODIES)
def test_a_body_has_these_frames(tmp_path: Path, name: str) -> None:
    assert _frames(_graph(tmp_path, _text(name))) == _lines(BODIES[name][2])


def test_an_if_in_a_while_says_nothing_of_an_arm_with_nothing_in_it(tmp_path: Path) -> None:
    """As in a `for`; the drawing of a file that does not run reads no `while`."""
    body = (
        "left = [0, 1]\nwhile left:\n    if left.pop():\n        a = A()\n    else:\n        pass"
    )
    graph = _graph(tmp_path, f"{HEAD}{IO}def flow():\n{textwrap.indent(body, '    ')}\n")

    assert _frames(graph) == ["block:1 if left.pop()", "block:1.then then: A", "block:1.else else"]


# ── A file that does not run ──────────────────────────────────────────


def _read(folder: Path, text: str) -> dict[str, Any]:
    """The graph of a file that does not import, and never was."""
    file = folder / "flow.py"
    file.write_text(text + "\n\nimport no_module_of_this_name\n", encoding="utf-8")
    drawn = static_graph_document(str(file), "flow", ModuleNotFoundError("no module"))
    assert drawn is not None
    graph: dict[str, Any] = drawn["graph"]
    return graph


def _said_apart(frame: dict[str, Any], *fields: str) -> dict[str, Any]:
    return {key: value for key, value in frame.items() if key not in fields}


@pytest.mark.parametrize("name", BODIES)
def test_a_body_that_does_not_run_has_the_same_frames(tmp_path: Path, name: str) -> None:
    ran, read = _graph(tmp_path, _text(name)), _read(tmp_path, _text(name))

    assert _frames(read) == _lines(BODIES[name][3])
    for of_a_run, of_the_source in zip(ran["subgraphs"][1:], read["subgraphs"][1:], strict=True):
        depends = ("nodes", "note", "inactive")
        assert _said_apart(of_a_run, *depends) == _said_apart(of_the_source, *depends)


@pytest.mark.parametrize("name", BODIES)
def test_a_body_that_stops_at_an_error_says_what_it_built(tmp_path: Path, name: str) -> None:
    """Each statement of it is run: as in a run, but that nothing is said of
    what was not built."""
    ran = _graph(tmp_path, _text(name))
    file = tmp_path / "flow.py"
    file.write_text(_text(name) + "    no_name_of_this_file()\n", encoding="utf-8")

    stopped = build_partial_graph(str(file), "flow", NameError("no_name_of_this_file"))["graph"]

    assert _frames(stopped) == [line.partition(" - not built")[0] for line in _frames(ran)]
    for of_a_run, replayed in zip(ran["subgraphs"][1:], stopped["subgraphs"][1:], strict=True):
        assert replayed == _said_apart(
            of_a_run, *(("note", "inactive") if "inactive" in of_a_run else ())
        )


@pytest.mark.parametrize("sketch", [SKETCH_IF, SKETCH_FOR], ids=["if", "for"])
def test_a_node_of_a_block_is_the_one_a_run_has(tmp_path: Path, sketch: str) -> None:
    ran, read = _graph(tmp_path, sketch), _read(tmp_path, sketch)

    def told(node: dict[str, Any]) -> dict[str, Any]:
        return _said_apart(node, "meta", "ports") | {
            "ports": {port["id"]: (port["direction"], port["type"]) for port in node["ports"]},
            "source": node.get("meta", {}).get("source"),
        }

    there = {node["id"]: told(node) for node in read["nodes"]}
    first = [node for node in ran["nodes"] if not node["id"].endswith(("stage_1", "stage_2"))]
    assert len(first) == 3
    assert [there[node["id"]] for node in first] == [told(node) for node in first]
    edges = {edge["id"]: edge for edge in read["edges"]}
    between = [edge for edge in ran["edges"] if "stage_" not in edge["id"]]
    assert between
    assert [edges[edge["id"]] for edge in between] == between


def test_the_sidecar_says_the_same_frames(tmp_path: Path) -> None:
    file = tmp_path / "flow.py"
    file.write_text(SKETCH_IF, encoding="utf-8")
    asked = {"file": str(file), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}

    drawn = (_handle_request(asked).diagnostic or {})["graph"]

    root, *frames = drawn["scopes"]
    assert (root["id"], root["children"]) == ("scope:root", ["block:1"])
    assert root["edges"] == [edge["id"] for edge in drawn["edges"]]
    assert [(frame["id"], frame["nodes"]) for frame in frames] == [
        ("block:1", []),
        ("block:1.then", ["shorten"]),
        ("block:1.else", ["praise"]),
    ]
    document = _read(tmp_path, SKETCH_IF)["subgraphs"][1:]
    assert [_said_apart(frame, "nodes") for frame in frames] == [
        _said_apart(frame, "nodes") for frame in document
    ]


OFFERED = f"""{HEAD}{IO}def flow(n: int = 3, fast: bool = True):
    if fast:
        a = A()
    elif n > 2:
        for i in range(n):
            b = B()
        else:
            c = A()
    else:
        d = B()
    if n: e = A()
"""


def test_every_drawing_offers_the_edits_a_frame_can_take(tmp_path: Path) -> None:
    """A part that was not built is edited as one that was. Nothing is offered
    of a file with a fault, which no edit takes."""
    file = tmp_path / "flow.py"

    def offered(frames: list[dict[str, Any]]) -> dict[str, Any]:
        return {frame["id"]: frame["edits"] for frame in frames if "edits" in frame}

    def sidecar() -> list[dict[str, Any]]:
        asked = {"file": str(file), "op": "wfpy.exportWorkflowGraph"}
        reply = _handle_request({**asked, "args": {"workflow": "flow"}})
        frames: list[dict[str, Any]] = (reply.diagnostic or {})["graph"]["scopes"]
        return frames

    graph = _build_workflow_graph(_workflow(tmp_path, OFFERED))
    unbuilt = export_graph_json(graph, sources=Sources(unbuilt=True))["graph"]
    drawings = [_graph(tmp_path, OFFERED)["subgraphs"], unbuilt["subgraphs"], sidecar()]
    drawings.append(_read(tmp_path, OFFERED)["subgraphs"])
    assert [offered(frames) for frames in drawings] == [
        {
            "block:1": [ADD_ELIF],
            "block:1.elif1": [DELETE_PART],
            "block:1.else": [DELETE_PART],
            "block:2.else": [DELETE_PART],
            "block:3": [ADD_ELIF, ADD_ELSE],
        }
    ] * 4

    fault = _read(tmp_path, OFFERED + "    x = (\n")
    assert len(fault["subgraphs"]) == len(drawings[0])
    assert (offered(fault["subgraphs"]), offered(sidecar())) == ({}, {})


def test_each_workflow_of_a_hierarchy_has_the_frames_of_its_own_body(tmp_path: Path) -> None:
    text = f"""{HEAD}{IO}def child(size: int = 1):
    for i in range(size):
        a = A()


{IO}def flow(n: int = 2):
    for i in range(n):
        one = child(size=3)
"""
    document = export_hierarchy(_workflow(tmp_path, text))

    assert _frames(document["graph"]) == ["block:1 for i in range(n): child child - n = 2"]
    for child in document["hierarchy"]["children"]:
        assert _frames(child["graph"]["graph"]) == [
            "block:1 for i in range(size): A A A - size = 3"
        ]


def test_nothing_is_said_of_an_arm_where_the_body_did_not_run_to_its_end(tmp_path: Path) -> None:
    graph = _build_workflow_graph(_workflow(tmp_path, SKETCH_IF))
    code = graph.builder_code
    body = Sources().body(code.co_filename, code.co_firstlineno)
    assert body is not None

    for ran, unbuilt in ((True, ["block:1.then", "block:1.else"]), (False, [])):
        frames = frames_of(body, {}, (), ran=ran)
        assert [frame["id"] for frame in frames if "inactive" in frame] == unbuilt


def test_an_arm_whose_one_connection_refuses_the_workflow_was_built(tmp_path: Path) -> None:
    text = f"""{HEAD}{IO}def flow(fast: bool = True):
    a = A()
    connect("Text", a.In)
    if fast:
        connect("Text", a.In)
"""
    with pytest.raises(ConnectionRefused) as refused:
        _build_workflow_graph(_workflow(tmp_path, text))

    drawn = export_graph_json(refused.value.graph)["graph"]
    assert _frames(drawn) == ["block:1 if fast", "block:1.then then"]


# ── What does not change ──────────────────────────────────────────────


def test_the_fingerprint_of_a_graph_knows_no_block(tmp_path: Path) -> None:
    wf_def = _workflow(tmp_path, SKETCH_IF)
    graph = _build_workflow_graph(wf_def)
    export_graph_json(graph)

    # As before there were frames: a run stopped then is resumed now.
    assert _graph_shape(build_plan(graph, wf_def)) == {
        "actors": [["shorten", "internal", "A"]],
        "queues": ["WF.Text-->shorten.In", "shorten.Out-->WF.Result"],
    }


def test_the_document_of_a_body_with_no_block_is_what_it_was(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    files = sorted(EXAMPLES.glob("[0-9]*.py"))
    assert files
    for file in files:
        module = _load_module(str(file))
        wf_def = _workflow_to_draw(module, _find_workflows(module))._wfpy_workflow
        graph = _build_workflow_graph(wf_def)
        now = json.dumps(export_graph_json(graph))
        with monkeypatch.context() as before:
            before.setattr(_graph_export, "_add_blocks", lambda *_: None)
            assert now == json.dumps(export_graph_json(graph)), file.name
