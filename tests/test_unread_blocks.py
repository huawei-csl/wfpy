"""A block of a workflow's body the static readings do not read says so.

The sidecar's export and the document of a file that does not import read a
body without running it: the body of a `while`, a `try`, a `match`, a `with`
on one line, a `def` or a `class` written in the body are not read. (Those of
an `if` and of a `for` are: `test_blocks_read_without_running.py`.)
Where such a block writes anything of the graph, the graph says it
(a warning of code `block_not_read` in its `errors`, at the block's line) and
so does each node the block uses; a block that writes nothing of the graph
says nothing, nothing is guessed (no node, no edge is drawn for it), and the
runtime's graph, which runs the body, says nothing. Before, such connections
were missing from the drawing without a word.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

FLOW = """\
import json

from wfpy import Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()


class Kept(Up):
    pass


def wire(node):
    connect("data", node.In)


@workflow(inputs={"data": str}, outputs={"r1": str, "r2": str})
def over_two() -> None:
    a = Up()
    h = Up()
    for x in (a, h):
        connect("data", x.In)
    connect(a.Out, "r1")
    connect(h.Out, "r2")


@workflow(inputs={"data": str}, outputs={"r1": str})
def in_a_while() -> None:
    a = Up()
    left = 1
    while left:
        connect("data", a.In)
        left -= 1
    connect(a.Out, "r1")


@workflow(inputs={"data": str}, outputs={"r1": str})
def makes_without_connecting() -> None:
    a = Up()
    connect("data", a.In)
    connect(a.Out, "r1")
    for _ in range(1):
        extra = Kept()


@workflow(inputs={"data": str}, outputs={"r1": str})
def no_graph_call() -> None:
    a = Up()
    connect("data", a.In)
    connect(a.Out, "r1")
    seen = []
    for word in ("x", "y"):
        seen.append(json.dumps(word))
    if seen:
        print(len(seen), a)


@workflow(inputs={"data": str}, outputs={"r1": str})
def by_a_helper_in_an_if() -> None:
    a = Up()
    if True:
        wire(a)
    connect(a.Out, "r1")


@workflow(inputs={"data": str}, outputs={"r1": str})
def a_def_and_a_with_on_one_line() -> None:
    a = Up()

    def inner():
        connect("data", a.In)

    inner()
    with open(__file__): connect(a.Out, "r1")


@workflow(inputs={"data": str}, outputs={"r1": str})
def a_list_that_makes_nodes() -> None:
    for made in [Up(), Kept()]:
        pass
    connect("data", made.In)
    connect(made.Out, "r1")


@workflow(inputs={"data": str}, outputs={"res": str})
def child() -> None:
    a = Up()
    for _ in range(1):
        connect("data", a.In)
    connect(a.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def parent() -> None:
    c = child()
    connect("data", c.data)
    connect(c.res, "res")


def staged():
    @workflow(inputs={"data": str}, outputs={"res": str})
    def stage() -> None:
        connect("data", "res")

    return stage


@workflow(inputs={"data": str}, outputs={"r1": str})
def makes_by_a_factory() -> None:
    a = Up()
    connect("data", a.In)
    connect(a.Out, "r1")
    for _ in range(1):
        extra = staged()()


@workflow(inputs={"data": str}, outputs={"r1": str})
def makes_by_a_factory_in_a_while() -> None:
    while True:
        extra = staged()()
        break


@workflow(inputs={"data": str}, outputs={"r1": str})
def an_if_and_a_for_in_a_while() -> None:
    a = Up()
    left = 1
    while left:
        if left:
            connect("data", a.In)
        for _ in range(1):
            connect(a.Out, "r1")
        left -= 1


@workflow(inputs={"data": str}, outputs={"r1": str})
def parent_of_a_while() -> None:
    c = in_a_while()
    connect("data", c.data)
    connect(c.r1, "r1")
"""

# workflow -> (the warnings of the graph: (line, what it says is written),
#              the nodes that carry it, the edges drawn)
EXPECTED: dict[str, tuple[list[tuple[int, str]], list[str], int]] = {
    "over_two": ([], [], 4),
    "in_a_while": ([(39, "The connections written in the `while`")], ["a"], 1),
    "makes_without_connecting": ([], [], 2),
    "no_graph_call": ([], [], 2),
    "by_a_helper_in_an_if": ([], [], 2),
    "a_def_and_a_with_on_one_line": (
        [
            (78, "The connections written in the `def`"),
            (82, "The connections written in the `with`"),
        ],
        ["a"],
        0,
    ),
    "a_list_that_makes_nodes": ([], [], 2),
    "child": ([], [], 2),
    "parent": ([], [], 2),
    "makes_by_a_factory": ([], [], 2),
    "makes_by_a_factory_in_a_while": ([(127, "The nodes written in the `while`")], [], 0),
    "an_if_and_a_for_in_a_while": (
        [(136, "The connections written in the `while`")],
        ["a"],
        0,
    ),
    "parent_of_a_while": ([], [], 2),
}


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, dict[str, Any]]:
    folder = tmp_path_factory.mktemp("unread")
    (folder / "pyproject.toml").write_text("", encoding="utf-8")
    path = folder / "unread_flow.py"
    path.write_text(FLOW, encoding="utf-8")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return path, _find_workflows(_load_module(str(path)))


def _sidecar(path: Path, name: str) -> dict[str, Any]:
    reply = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    assert reply.status == "ok", reply.message
    graph: dict[str, Any] = reply.diagnostic["graph"]
    return graph


def _said(entries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entries if e.get("code") == "block_not_read"]


@pytest.mark.parametrize("name", list(EXPECTED))
def test_the_sidecar_says_each_block_it_does_not_read_that_writes_the_graph(
    flow: tuple[Path, dict[str, Any]], name: str
) -> None:
    said, carriers, edges = EXPECTED[name]
    graph = _sidecar(flow[0], name)
    warned = _said(graph.get("errors") or [])
    assert [(e["location"]["line"], e["severity"]) for e in warned] == [
        (line, "warning") for line, _ in said
    ]
    for entry, (_, words) in zip(warned, said):
        assert entry["message"].startswith(words)
        assert entry["message"].endswith(
            "are not read without running the file: this drawing may lack them."
        )
        assert entry["location"]["file"] == str(flow[0])
    # A warning, no fault.
    assert "partial" not in graph
    marked = [
        n["id"] for n in graph["nodes"] if _said((n.get("metadata") or {}).get("diagnostics") or [])
    ]
    assert marked == carriers
    # Nothing guessed: only the edges the body writes outside the blocks.
    assert len(graph["edges"]) == edges


@pytest.mark.parametrize("name", list(EXPECTED))
def test_the_document_of_a_file_that_does_not_import_says_the_same(
    flow: tuple[Path, dict[str, Any]], name: str
) -> None:
    said, carriers, edges = EXPECTED[name]
    document = static_graph_document(str(flow[0]), name, RuntimeError("drawn"))["graph"]
    errors = static_graph_document(str(flow[0]), name, RuntimeError("drawn"))["errors"]
    assert [(e["line"], e["severity"]) for e in _said(errors)] == [
        (line, "warning") for line, _ in said
    ]
    marked = [
        n["label"]
        for n in document["nodes"]
        if _said((n.get("meta") or {}).get("diagnostics") or [])
    ]
    assert marked == carriers
    assert len(document["edges"]) == edges


@pytest.mark.parametrize("name", list(EXPECTED))
def test_the_runtime_s_graph_says_nothing_of_it(
    flow: tuple[Path, dict[str, Any]], name: str
) -> None:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        document = export_graph_json(_build_workflow_graph(flow[1][name]._wfpy_workflow))
    assert "block_not_read" not in str(document)


def test_a_nested_workflow_s_block_is_said_in_its_own_graph(
    flow: tuple[Path, dict[str, Any]],
) -> None:
    graph = _sidecar(flow[0], "parent_of_a_while")
    assert _said(graph.get("errors") or []) == []
    [nested] = graph["children"]
    assert [e["location"]["line"] for e in _said(nested["graph"].get("errors") or [])] == [39]


def test_each_code_the_document_lists_for_a_graph_is_given() -> None:
    root = Path(__file__).resolve().parents[1]
    doc = (root / "docs" / "sidecar.md").read_text(encoding="utf-8")
    listed = doc[doc.index("The codes of a graph's warnings:") :].split("\n\n", 1)[0]
    codes = {part.strip("`.,: \n") for part in listed.split("`")[1::2]}
    assert {"block_not_read", "name_withheld", "syntax_error"} <= codes
    source = "".join(
        path.read_text(encoding="utf-8") for path in (root / "src" / "wfpy").glob("*.py")
    )
    assert {code for code in codes if f'"{code}"' not in source} == set()
