"""`wfpy plan --format graph --best-effort` draws a file it cannot import.

The command imports the file to ask the runtime for its graph. A file that
does not import (a misspelt name, a failing import, a syntax fault) left it
nothing to ask, and it ended on the traceback with `--best-effort` or without.
It now draws the file from the source, and says where the error is: at its
line, and on the nodes it belongs to. These tests hold that document against
the one the runtime gives for the same file when it does import.
"""

from __future__ import annotations

import ast
import json
import re
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path
from typing import Any

import pytest

from wfpy._block_frames import Sources
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

ROOT = Path(__file__).resolve().parent.parent
EXAMPLES_DIR = ROOT / "examples"
EXAMPLE_FILES = sorted(EXAMPLES_DIR.glob("[0-9][0-9]_*.py")) + sorted(
    (EXAMPLES_DIR / "advanced").glob("*.py")
)

PIPELINE = '''from wfpy import Port, action, connect, task, workflow

LIMIT = int("10")


@task
class Scale:
    scale: int

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def apply(self, x: int) -> int:
        return self.scale * x


@task
class Add:
    class Ports:
        A = Port[int](direction="in")
        B = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
    def add(self, a: int, b: int) -> int:
        return a + b


@workflow(inputs={"A": int}, outputs={"Out": int})
def scaled_sum():
    scale_a = Scale(scale=2)
    scale_b, add = Scale(scale=3), Add()
    connect(scale_a.Out, scale_b.In)
    connect("A", scale_a.In)
    connect(scale_a.Out, add.A)
    connect(scale_b.Out, add.B)
    connect(add.Out, "Out")
'''


def _plan(path: Path, *flags: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "plan", str(path), "--format", "graph", *flags],
        capture_output=True,
        text=True,
        cwd=str(path.parent),
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
    )


def _best_effort(path: Path) -> dict[str, Any]:
    done = _plan(path, "--best-effort")
    assert done.returncode == 0, done.stderr
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def _written(tmp_path: Path, good: str = "", bad: str = "", name: str = "wf.py") -> Path:
    """The pipeline in a file, with the line `good` written as `bad`."""
    text = PIPELINE
    if good:
        assert text.count(good) == 1, good
        text = text.replace(good, bad)
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


def _shape(document: dict[str, Any]) -> tuple[Any, Any, Any]:
    """The nodes with their ports, the edges and the scopes, by their ids;
    the nodes, and each scope's, in their order (an `OrderedDict` is equal
    only to one of the same order): the body's."""
    graph = document["graph"]
    nodes = OrderedDict(
        (node["id"], (
            node["kind"],
            node["label"],
            node.get("type"),
            node["scope"],
            sorted(
                (p["id"], p["name"], p["direction"], p["type"], p.get("ext"), p["role"])
                for p in node["ports"]
            ),
        ))
        for node in graph["nodes"]
    )
    edges = {
        edge["id"]: (edge["from"], edge["to"], edge["scope"], edge["fromNode"], edge["toNode"])
        for edge in graph["edges"]
    }
    scopes = {
        scope["id"]: (
            scope["kind"],
            scope["parent"],
            scope.get("controlNodeId"),
            scope["children"],
            list(scope["nodes"]),
            sorted(scope.get("edges", [])),
        )
        for scope in graph["subgraphs"]
    }
    return nodes, edges, scopes


def _flagged(document: dict[str, Any]) -> list[str]:
    graph = document["graph"]
    return sorted(
        element["id"]
        for element in [*graph["nodes"], *graph["edges"]]
        if (element.get("meta") or {}).get("isErrored")
    )


@pytest.fixture
def good(tmp_path: Path) -> dict[str, Any]:
    """The document the runtime gives for the pipeline as it is written."""
    folder = tmp_path / "good"
    folder.mkdir()
    done = _plan(_written(folder))
    assert done.returncode == 0, done.stderr
    document: dict[str, Any] = json.loads(done.stdout)
    return document


# ── A file that does not import ────────────────────────────────────────


def test_a_misspelt_name_in_a_class_is_an_error_on_the_nodes_of_that_class(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    path = _written(tmp_path, 'B = Port[int](direction="in")', 'B = Prot[int](direction="in")')

    document = _best_effort(path)

    # The document of the file as it was before the fault, by every id.
    assert _shape(document)[1:] == _shape(good)[1:]
    nodes, good_nodes = _shape(document)[0], _shape(good)[0]
    assert list(nodes) == list(good_nodes)
    # `Add.B` is not read as a port any more; the connection to it names it.
    assert {port[1] for port in nodes["node:scope:root:add"][4]} == {"A", "B", "Out"}
    assert {name: nodes[name] for name in nodes if not name.endswith(":add")} == {
        name: good_nodes[name] for name in good_nodes if not name.endswith(":add")
    }

    assert document["partial"] is True
    assert document["errors"] == [
        {
            "message": "NameError: name 'Prot' is not defined",
            "file": str(path),
            "line": 23,
            "column": None,
        }
    ]
    # The error is in the body of `Add`: the node of `Add` carries it.
    assert _flagged(document) == ["node:scope:root:add"]
    add = next(n for n in document["graph"]["nodes"] if n["label"] == "add")
    assert add["meta"]["errorMessage"] == "NameError: name 'Prot' is not defined"
    assert "diagnostics" not in add["meta"]  # reported once, in `errors`


def test_without_best_effort_the_error_is_still_the_answer(tmp_path: Path) -> None:
    path = _written(tmp_path, 'B = Port[int](direction="in")', 'B = Prot[int](direction="in")')

    done = _plan(path)

    assert done.returncode != 0
    assert done.stdout == ""
    assert "NameError: name 'Prot' is not defined" in done.stderr


def test_an_error_at_the_top_of_the_module_is_the_file_s_and_no_node_s(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    path = _written(tmp_path, 'LIMIT = int("10")', 'LIMIT = int("ten")')

    document = _best_effort(path)

    assert _shape(document) == _shape(good)
    assert [(e["message"], e["line"]) for e in document["errors"]] == [
        ("ValueError: invalid literal for int() with base 10: 'ten'", 3)
    ]
    assert _flagged(document) == []


def test_a_failing_import_is_at_its_line_and_the_graph_is_drawn(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    path = _written(tmp_path, 'LIMIT = int("10")', "import a_module_nobody_has")

    document = _best_effort(path)

    assert _shape(document) == _shape(good)
    assert [(e["message"], e["line"]) for e in document["errors"]] == [
        ("ModuleNotFoundError: No module named 'a_module_nobody_has'", 3)
    ]


def test_an_error_raised_in_a_module_the_file_imports_is_at_the_import(tmp_path: Path) -> None:
    (tmp_path / "broken_helper.py").write_text("VALUE = undefined_name\n", encoding="utf-8")
    path = _written(tmp_path, 'LIMIT = int("10")', "from broken_helper import VALUE")

    document = _best_effort(path)

    assert [(e["message"], Path(e["file"]).name, e["line"]) for e in document["errors"]] == [
        ("NameError: name 'undefined_name' is not defined", "wf.py", 3)
    ]
    assert len(document["graph"]["edges"]) == 5


def test_a_file_that_is_not_there_is_still_an_error(tmp_path: Path) -> None:
    done = _plan(tmp_path / "nowhere.py", "--best-effort")

    assert done.returncode != 0
    assert "file not found" in done.stderr


# ── A file that does not parse ─────────────────────────────────────────


def test_a_syntax_fault_on_a_node_s_line_is_on_that_node(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    path = _written(tmp_path, "scale_a = Scale(scale=2)", "scale_a = Scale(scale=2")

    document = _best_effort(path)

    assert _shape(document) == _shape(good)
    with pytest.raises(SyntaxError) as python:
        ast.parse(path.read_text(encoding="utf-8"))
    assert document["errors"] == [
        {
            "message": f"SyntaxError: {python.value.msg}",
            "file": str(path),
            "line": 33,
            "column": python.value.offset,
        }
    ]
    assert _flagged(document) == ["node:scope:root:scale_a"]


def test_a_syntax_fault_on_a_connection_s_line_is_on_that_edge(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    path = _written(tmp_path, "connect(scale_a.Out, add.A)", "connect(scale_a.Out add.A)")

    document = _best_effort(path)

    assert _shape(document) == _shape(good)
    assert _flagged(document) == [
        "edge:port:node:scope:root:scale_a:Out->port:node:scope:root:add:A"
    ]
    assert [e["line"] for e in document["errors"]] == [37]


def test_a_fault_on_a_later_line_of_a_node_s_statement_is_on_that_node(
    tmp_path: Path, good: dict[str, Any]
) -> None:
    # Python stops on the second line of the statement, which the repair
    # leaves empty: the node is the one of the statement, not of that line.
    path = _written(
        tmp_path, "    scale_a = Scale(scale=2)\n", "    scale_a = Scale(\n        scale=2 +)\n"
    )

    document = _best_effort(path)

    assert _shape(document) == _shape(good)
    assert [e["line"] for e in document["errors"]] == [34]
    assert _flagged(document) == ["node:scope:root:scale_a"]
    response = _handle_request({"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert response.diagnostic is not None
    assert [
        node["id"]
        for node in response.diagnostic["graph"]["nodes"]
        if (node.get("metadata") or {}).get("isErrored")
    ] == ["scale_a"]


@pytest.mark.parametrize(
    ("good_line", "bad_line", "flagged"),
    [
        (
            '        In = Port[int](direction="in")',
            '        In = Port[int](direction="in"',
            ["scale_a", "scale_b"],
        ),
        ("class Add:", "class Add", ["add"]),
        (
            '    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})',
            '    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1)',
            ["add"],
        ),
        ("        return a + b", "        return a +", ["add"]),
        ("def scaled_sum():", "def scaled_sum(:", []),
    ],
    ids=["port", "class header", "decorator of a method", "method body", "workflow header"],
)
def test_a_syntax_fault_in_a_class_is_on_every_node_of_that_class(
    tmp_path: Path, good: dict[str, Any], good_line: str, bad_line: str, flagged: list[str]
) -> None:
    path = _written(tmp_path, good_line, bad_line)

    document = _best_effort(path)

    assert _shape(document)[1:] == _shape(good)[1:]
    assert _flagged(document) == [f"node:scope:root:{name}" for name in sorted(flagged)]
    # The sidecar's static graph of the same file flags the same nodes.
    response = _handle_request({"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert response.diagnostic is not None
    static = response.diagnostic["graph"]
    assert [
        node["id"] for node in static["nodes"] if (node.get("metadata") or {}).get("isErrored")
    ] == flagged
    assert len(static["errors"]) == len(document["errors"]) == 1
    assert static["errors"][0]["location"]["line"] == document["errors"][0]["line"]


# ── What cannot be drawn ───────────────────────────────────────────────


def test_of_two_workflows_the_one_calling_the_other_is_drawn(tmp_path: Path) -> None:
    """The helper comes first, by name and in the file; the entry uses it."""
    path = tmp_path / "wf.py"
    path.write_text(
        "from wfpy import workflow\n"
        "from missing_module import nothing\n\n\n"
        "@workflow(inputs={'In': str}, outputs={'Out': str})\n"
        "def a_helper() -> None:\n    pass\n\n\n"
        "@workflow(inputs={'In': str}, outputs={'Out': str})\n"
        "def support() -> None:\n    h = a_helper()\n",
        encoding="utf-8",
    )

    document = _best_effort(path)

    assert document["partial"] is True
    assert document["graph"]["id"] == "wf:support"
    assert "node:scope:root:h" in [node["id"] for node in document["graph"]["nodes"]]


def test_of_several_entries_the_first_by_name_is_drawn_never_a_helper(tmp_path: Path) -> None:
    path = tmp_path / "wf.py"
    path.write_text(
        "from wfpy import workflow\n"
        "from missing_module import nothing\n\n\n"
        "@workflow(inputs={'In': str}, outputs={'Out': str})\n"
        "def a_helper() -> None:\n    pass\n\n\n"
        "@workflow(inputs={'In': str}, outputs={'Out': str})\n"
        "def zeta() -> None:\n    h = a_helper()\n\n\n"
        "@workflow(inputs={'In': str}, outputs={'Out': str})\n"
        "def beta() -> None:\n    h = a_helper()\n",
        encoding="utf-8",
    )

    assert _best_effort(path)["graph"]["id"] == "wf:beta"


def test_a_file_with_nothing_to_draw_is_an_empty_document_with_the_error(tmp_path: Path) -> None:
    path = tmp_path / "wf.py"
    path.write_text("VALUE = undefined_name\n", encoding="utf-8")

    assert static_graph_document(str(path), None, NameError("undefined_name")) is None
    document = build_partial_graph(str(path), None, NameError("undefined_name"), imports=False)

    assert document["partial"] is True
    assert document["graph"]["nodes"] == []
    assert document["errors"][0]["message"] == "NameError: undefined_name"


# ── Every example ──────────────────────────────────────────────────────


# ── Where the static reading and the runtime could differ ───────────────
#
# Each of these is a file the examples do not have. The static document of
# the file with an import that fails must be the runtime's of the file as it
# is: the ids, the kinds, the ports with their names and directions, the edges.

UP = """

@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()

"""

VARIADIC = (
    "from wfpy import Port, action, connect, task, workflow\n"
    + UP
    + """
XS = [2, 3]
KW = {"z": 4}


@workflow(inputs={"data": str}, outputs={"res": str})
def child(k: int = 1, *rest: int, tag: str = "d", **extra: int) -> None:
    u = Up()
    connect("data", u.In)
    connect(u.Out, "res")


alias = child


def helper(n: int):
    return child(n, tag="helper")


@workflow(
    inputs={"data": str},
    outputs={"A": str, "C": str, "S": str, "T": str, "U": str, "M": str, "D": str, "E": str},
)
def main() -> None:
    a = child(5)
    c = child(1, 2, 3, z=9)
    s = child(1, *XS)
    t = child(*XS)
    u = child(1, **KW)
    m = child(
        1,
        (2 +
         3),
        z=4,  y = 5,
    )
    d = alias(7, 8)
    e = helper(8)
    connect("data", a.data)
    connect("data", c.data)
    connect("data", s.data)
    connect("data", t.data)
    connect("data", u.data)
    connect("data", m.data)
    connect("data", d.data)
    connect("data", e.data)
    connect(a.res, "A")
    connect(c.res, "C")
    connect(s.res, "S")
    connect(t.res, "T")
    connect(u.res, "U")
    connect(m.res, "M")
    connect(d.res, "D")
    connect(e.res, "E")
"""
)

CASES = {
    # `Port[T]("Text")` and `Port[T](name="Shout")`: the port goes by that name.
    "a port declared with its own name": """from wfpy import Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str]("Text", direction="in")
        Out = Port[str](name="Shout", direction="out")

    @action(consumes={"Text": 1}, produces={"Shout": 1})
    def up(self, text: str) -> str:
        return text.upper()


@workflow(inputs={"data": str}, outputs={"res": str})
def flow() -> None:
    u = Up()
    v = Up()
    connect("data", u.In)
    connect(u.Out, v.In)
    connect(v.Out, "res")
""",
    # `Port[T]()`: the runtime's graph says `inout`, as it is written.
    "a port with no direction": """from wfpy import Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str]()
        Out = Port[str]()

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()


@workflow(inputs={"data": str}, outputs={"res": str})
def flow() -> None:
    a = Up()
    b = Up()
    connect("data", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "res")
""",
    "a source": """from wfpy import File, Port, action, connect, source, task, workflow


@source
class Frames:
    path: File

    class Ports:
        Out = Port[File](direction="out")


@task
class Take:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def take(self, f: File) -> str:
        return str(f)


@workflow(outputs={"res": str})
def flow() -> None:
    f = Frames(path=File("a.txt"))
    t = Take()
    connect(f.Out, t.In)
    connect(t.Out, "res")
""",
    # The name `z` is bound twice: two nodes, and each connection ends on the
    # one its name stood for where it is written.
    "a name bound twice": "from wfpy import Port, action, connect, task, workflow\n"
    + UP
    + """
@workflow(inputs={"data": str}, outputs={"res": str, "other": str})
def flow() -> None:
    a = Up()
    b = Up()
    connect("data", a.In)
    connect("data", b.In)
    z = Up()
    connect(a.Out, z.In)
    connect(z.Out, "other")
    z = Up()
    connect(b.Out, z.In)
    connect(z.Out, "res")
""",
    # A node made in the `connect()` itself has the name the runtime gives it.
    "a node made in a connect()": "from wfpy import Port, action, connect, task, workflow\n"
    + UP
    + """
@workflow(inputs={"data": str}, outputs={"res": str, "other": str})
def flow() -> None:
    a = Up()
    connect("data", a.In)
    connect("data", Up().In)
    connect(Up().Out, "res")
    connect(a.Out, "other")
""",
    # `q = p` names no node: the node is `p`, and `q.In` its port.
    "a node reached by another name": "from wfpy import Port, action, connect, task, workflow\n"
    + UP
    + """
@workflow(inputs={"data": str}, outputs={"res": str})
def flow() -> None:
    p = Up()
    q = p
    connect("data", q.In)
    connect(q.Out, "res")
""",
    # A workflow called by an alias of it, and one a helper returns.
    "a workflow called by an alias, and one a helper returns": VARIADIC,
    # With no `--workflow`, the command takes the first by name of several.
    "two workflows, the first by name second in the file": (
        "from wfpy import Port, action, connect, task, workflow\n"
        + UP
        + """
@workflow(inputs={"x": str}, outputs={"y": str})
def prep() -> None:
    u = Up()
    connect("x", u.In)
    connect(u.Out, "y")


@workflow(inputs={"data": str}, outputs={"res": str})
def main() -> None:
    a = Up()
    b = Up()
    p = prep()
    connect("data", a.In)
    connect(a.Out, b.In)
    connect(b.Out, p.x)
    connect(p.y, "res")
"""
    ),
}


def _drawn(document: dict[str, Any]) -> tuple[Any, Any]:
    """The nodes in their order, with kind and ports, and the edges."""
    graph = document["graph"]
    nodes = [
        (
            node["id"],
            node.get("kind"),
            (node.get("meta") or {}).get("taskKind"),
            (node.get("meta") or {}).get("external"),
            [(port["id"], port["name"], port["direction"]) for port in node.get("ports") or []],
        )
        for node in graph["nodes"]
    ]
    return nodes, [(edge["id"], edge["from"], edge["to"], edge["scope"]) for edge in graph["edges"]]


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_static_document_is_the_runtime_s_where_they_could_differ(
    tmp_path: Path, case: str
) -> None:
    good = tmp_path / "good.py"
    good.write_text(CASES[case], encoding="utf-8")
    broken = tmp_path / "broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + CASES[case], encoding="utf-8")

    runtime = _best_effort(good)
    static = _best_effort(broken)

    assert "partial" not in runtime
    assert static["partial"] is True
    assert _drawn(static) == _drawn(runtime)


def test_a_file_type_reads_alike_whatever_quotes_the_source_writes(tmp_path: Path) -> None:
    """The runtime gives a `File(...)` type as a file writes it, double quotes and
    the fields that are not the default; the source may write single quotes or
    `Resource(".md")`. Both documents give one text, and the one written."""
    text = """from wfpy import File, Port, Resource, action, connect, task, workflow


@task
class Note:
    class Ports:
        In = Port[Resource('.md')](direction="in")
        Out = Port[File(ext='.html')](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def note(self, path: str) -> str:
        return path


@workflow(inputs={"In": Resource('.md')}, outputs={"Out": File(ext='.html')})
def flow() -> None:
    n = Note()
    connect("In", n.In)
    connect(n.Out, "Out")
"""
    good = tmp_path / "good.py"
    good.write_text(text, encoding="utf-8")
    broken = tmp_path / "broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + text, encoding="utf-8")

    runtime = _best_effort(good)
    static = _best_effort(broken)

    assert static["partial"] is True
    assert _shape(static) == _shape(runtime)
    types = {
        port["name"]: port["type"]
        for node in runtime["graph"]["nodes"]
        for port in node.get("ports") or []
    }
    assert types == {"In": 'Resource(ext=".md")', "Out": 'File(ext=".html")'}


def test_a_workflow_the_file_does_not_have_is_not_found_importable_or_not(
    tmp_path: Path,
) -> None:
    text = CASES["two workflows, the first by name second in the file"]
    good = tmp_path / "good.py"
    good.write_text(text, encoding="utf-8")
    broken = tmp_path / "broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + text, encoding="utf-8")

    for path in (good, broken):
        done = _plan(path, "--best-effort", "--workflow", "nothere")
        assert done.returncode == 1, path.name
        assert done.stdout == ""
        assert "workflow 'nothere' not found" in done.stderr

    # One it has is drawn, by its name.
    done = _plan(broken, "--best-effort", "--workflow", "prep")
    assert done.returncode == 0, done.stderr
    assert [node["id"] for node in json.loads(done.stdout)["graph"]["nodes"]] == [
        "wf:input:x",
        "wf:output:y",
        "node:scope:root:u",
    ]


TASKS = """from wfpy import Port, action, task


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()


@task
class Down:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def down(self, text: str) -> str:
        return text.lower()
"""

TOP = """from tasks import Down, Up
from wfpy import connect, workflow


@workflow(inputs={"data": str}, outputs={"res": str})
def flow() -> None:
    a = Up()
    d = Down()
    connect("data", a.In)
    connect(a.Out, d.In)
    connect(d.Out, "res")
"""


def test_a_fault_in_a_class_of_another_file_is_said_and_is_on_its_nodes(tmp_path: Path) -> None:
    # The class is read from the repaired text of its file, which has lost
    # the port declared on the faulty line. The drawing must not look whole.
    tasks = tmp_path / "tasks.py"
    tasks.write_text(
        TASKS.replace('Out = Port[str](direction="out")', 'Out = Port[str](direction="out"', 1),
        encoding="utf-8",
    )
    top = tmp_path / "top.py"
    top.write_text(TOP, encoding="utf-8")

    response = _handle_request({"file": str(top), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert response.diagnostic is not None
    graph = response.diagnostic["graph"]
    assert graph["partial"] is True
    assert [
        (error["code"], error["location"]["file"], error["location"]["line"])
        for error in graph["errors"]
    ] == [("syntax_error", str(tasks), 8)]
    assert [
        node["id"] for node in graph["nodes"] if (node.get("metadata") or {}).get("isErrored")
    ] == ["a"]

    document = _best_effort(top)
    assert [(Path(e["file"]).name, e["line"]) for e in document["errors"]] == [("tasks.py", 8)]
    assert _flagged(document) == ["node:scope:root:a"]
    assert len(document["graph"]["edges"]) == 3


def test_a_fault_elsewhere_in_that_file_is_not_this_graph_s(tmp_path: Path) -> None:
    # `Down` is at fault and this workflow makes no node of it.
    tasks = tmp_path / "tasks.py"
    tasks.write_text(TASKS.replace("return text.lower()", "return text.lower("), encoding="utf-8")
    top = tmp_path / "top.py"
    top.write_text(TOP.replace("d = Down()", "d = Up()"), encoding="utf-8")

    response = _handle_request({"file": str(top), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert response.diagnostic is not None
    graph = response.diagnostic["graph"]
    assert "partial" not in graph
    assert "errors" not in graph
    assert all("metadata" not in node for node in graph["nodes"])


def test_a_local_name_that_holds_a_port_is_no_port_of_the_workflow(tmp_path: Path) -> None:
    path = tmp_path / "wf.py"
    path.write_text(
        "from wfpy import Port, action, connect, task, workflow\n"
        + UP
        + """
@workflow(inputs={"data": str}, outputs={"res": str})
def flow() -> None:
    a = Up()
    b = Up()
    connect("data", a.In)
    src = a.Out
    connect(src, b.In)
    connect(b.Out, "res")
""",
        encoding="utf-8",
    )

    response = _handle_request({"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {}})
    assert response.diagnostic is not None
    ids = [node["id"] for node in response.diagnostic["graph"]["nodes"]]
    assert ids == ["wf:input:data", "wf:output:res", "a", "b"]


def _own_workflows(path: Path) -> list[str]:
    module = _load_module(str(path))
    names = []
    for name, wf in _find_workflows(module).items():
        builder = getattr(wf._wfpy_workflow, "builder_fn", None)
        if builder is not None and Path(builder.__code__.co_filename).resolve() == path.resolve():
            names.append(name)
    return sorted(names)


def _defined_twice(path: Path) -> set[str]:
    """The classes a file defines under a condition, once on each side: which
    one a name is bound to is known only when the file runs."""
    seen: dict[str, int] = {}
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.ClassDef):
            seen[node.name] = seen.get(node.name, 0) + 1
    return {name for name, count in seen.items() if count > 1}


def _with_every_part(workflow: Any) -> tuple[dict[str, Any], list[str]]:
    """The run's document with each part of the body that the run did not build,
    as a static document has them, and the nodes of these parts."""
    graph = _build_workflow_graph(workflow)
    text = json.dumps(export_graph_json(graph, sources=Sources(unbuilt=True)))
    document = json.loads(re.sub(r"unbuilt:block:[\w.]+:", "node:scope:root:", text))
    return document, [node["id"] for node in document["graph"]["nodes"] if node.get("inactive")]


@pytest.mark.parametrize("example", EXAMPLE_FILES, ids=lambda path: path.stem)
def test_the_static_document_of_an_example_is_the_runtime_s(example: Path) -> None:
    conditional = set()
    for imported in EXAMPLE_FILES:
        if imported.parent == example.parent:
            conditional |= _defined_twice(imported)
    module = _load_module(str(example))
    workflows = _find_workflows(module)
    names = _own_workflows(example)
    if not names:
        pytest.skip("no workflow of its own to draw")
    for name in names:
        runtime, not_built = _with_every_part(workflows[name]._wfpy_workflow)

        static = static_graph_document(str(example), name, RuntimeError("not imported"))

        assert static is not None
        assert static["graph"]["id"] == runtime["graph"]["id"]
        nodes, edges, scopes = _shape(static)
        runtime_nodes, runtime_edges, runtime_scopes = _shape(runtime)
        assert edges == runtime_edges
        assert scopes == runtime_scopes
        # In the same order: the body's, inputs and outputs first.
        built = [node for node in nodes if node not in not_built]
        assert [*built, *not_built] == list(runtime_nodes)
        for node_id, node in nodes.items():
            if node[2] in conditional:
                # The ports are the same on both sides of the condition.
                assert node[4] == runtime_nodes[node_id][4]
                continue
            assert node == runtime_nodes[node_id], node_id
        # Where each node is written and what it is an instance of.
        for drawn in static["graph"]["nodes"]:
            real = next(n for n in runtime["graph"]["nodes"] if n["id"] == drawn["id"])
            assert drawn["location"] == real["location"], drawn["id"]
            if drawn["kind"] in ("wf-input", "wf-output"):
                continue
            assert drawn["meta"]["source"] == real["meta"]["source"] == drawn["location"]
            if drawn.get("type") not in conditional:
                assert drawn["meta"].get("referencedSource") == real["meta"].get(
                    "referencedSource"
                ), drawn["id"]
                _same_agent(drawn["meta"].get("agent"), real["meta"].get("agent"), drawn["id"])
                _same_annotation(drawn["meta"], real["meta"], drawn["id"])


def _same_agent(read: dict[str, Any] | None, real: dict[str, Any] | None, where: str) -> None:
    """What the static document says of an agent (`meta.agent`) is the
    runtime's, where the source writes it so that it can be read; what it
    cannot read it names under `expressions` instead (`_agent_source`)."""
    assert (read is None) is (real is None), where
    if read is None or real is None:
        return
    unread = read.get("expressions", {})
    for key, value in read.items():
        if key != "expressions":
            assert real[key] == value, (where, key)
    for key in real:
        if key != "expressions":
            assert key in read or key in unread, (where, key)


def _same_annotation(read: dict[str, Any], real: dict[str, Any], where: str) -> None:
    """The ``agent`` annotation the static document gives an agent says
    what the runtime's says, argument by argument, or leaves the argument
    out (`_agent_source.static_annotation`): all of it for a class the check
    makes (the runtime's export always gives ``usePrompt``), and otherwise
    only the arguments copied from one keyword."""
    from wfpy._agent_source import _COPIED

    if read.get("agent") is None:
        return
    (annotation,) = read["definitionAnnotations"]
    (at_run,) = [a for a in real["definitionAnnotations"] if a["name"] == "agent"]
    said = {a["name"]: a["value"] for a in annotation.get("arguments", [])}
    real_said = {a["name"]: a["value"] for a in at_run.get("arguments", [])}
    if "usePrompt" in said:
        assert annotation == at_run, where
        return
    assert set(said) <= set(_COPIED), where
    for name, value in said.items():
        assert real_said[name] == value, (where, name)


_W = "from wfpy import workflow\n\n\n@workflow\ndef helper():\n    pass\n\n\n"


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # A comprehension's, a lambda's or a nested function's own name hides
        # a call only inside it: `main`'s own call to `helper` still counts.
        (_W + "@workflow\ndef main(items=()):\n    helper()\n    names = [helper for helper in items]\n",
         ["main"]),
        (_W + "@workflow\ndef main(xs=()):\n    helper()\n    sorted(xs, key=lambda helper: helper)\n",
         ["main"]),
        (_W + "@workflow\ndef main():\n    helper()\n\n    def inner(helper):\n        helper()\n",
         ["main"]),
        # A call by the comprehension's own name calls what it iterates.
        (_W + "@workflow\ndef main(fs=()):\n    [helper() for helper in fs]\n", ["helper", "main"]),
        # `global` in a nested function makes the name the module's there only.
        (_W + "@workflow\ndef main(helper=None):\n    helper()\n\n    def f():\n        global helper\n",
         ["helper", "main"]),
        # Decorator arguments and defaults run as the module is read: no call.
        ("from wfpy import workflow\n\n\ndef spec_of(x):\n    return {}\n\n\n"
         "@workflow\ndef other():\n    pass\n\n\n"
         "@workflow(inputs=spec_of(other()))\ndef main(cfg=other()):\n    pass\n",
         ["other", "main"]),
        # A name the module gives a workflow calls it.
        (_W + "@workflow\ndef main():\n    short()\n\n\nshort = helper\n", ["main"]),
        # A function defined under `try` at the module's top is followed.
        (_W + "try:\n    def _go():\n        return helper()\nexcept ImportError:\n    pass\n\n\n"
         "@workflow\ndef support():\n    _go()\n", ["support"]),
        # A class's own names do not reach its methods.
        (_W + "@workflow\nclass Main:\n    helper = None\n\n    def run(self):\n        helper()\n",
         ["Main"]),
    ],
)
def test_a_call_counts_in_the_scope_python_gives_it(source: str, expected: list[str]) -> None:
    import ast

    from wfpy._static_plan import entry_workflows

    tree = ast.parse(source)
    names = [
        s.name
        for s in tree.body
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
        and any("workflow" in ast.unparse(d) for d in s.decorator_list)
    ]
    assert entry_workflows(tree, names) == expected


@pytest.mark.parametrize(
    ("source", "expected"),
    [
        # A class's own name does not reach a comprehension in its body.
        (_W + "@workflow\ndef main():\n    class K:\n        helper = None\n        xs = [helper() for _ in range(3)]\n",
         ["main"]),
        # ... but its first iterable, read in the class's scope, sees it.
        (_W + "@workflow\ndef main():\n    class K:\n        helper = list\n        xs = [x for x in helper()]\n",
         ["helper", "main"]),
        # An alias holds until the name is bound again.
        (_W + "def make():\n    return None\n\n\n@workflow\ndef main():\n    short()\n\n\n"
         "short = helper\nshort = make()\n", ["helper", "main"]),
        # A function defined in a loop at the module's top is the module's.
        (_W + "while True:\n    def _go():\n        return helper()\n    break\n\n\n"
         "@workflow\ndef support():\n    _go()\n", ["support"]),
    ],
)
def test_a_call_counts_in_the_scope_python_gives_it_in_a_class_and_after_a_rebinding(
    source: str, expected: list[str]
) -> None:
    test_a_call_counts_in_the_scope_python_gives_it(source, expected)


EXTENSIONS = """\
from wfpy import File, Port, action, connect, task, viewer, workflow

PNG = ".png"


@task
class Base:
    class Ports:
        In = Port[File](direction="in", ext=".png")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def name(self, path: str) -> str:
        return path


@task
class Kid(Base):
    pass


@task
class Make:
    class Ports:
        Name = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")
        Typed = Port[File(ext=".md")](direction="out")
        Named = Port[File](direction="out", ext=PNG)
        Plain = Port[File](direction="out", ext="")

    @action(consumes={"Name": 1}, produces={"Out": 1})
    def make(self, name: str) -> str:
        return name


@viewer
class Show:
    class Ports:
        In = Port[File](direction="in", ext=".png")


@workflow(inputs={"Doc": File(ext=".txt")}, outputs={"Pic": File(ext=".png"), "Any": File})
def child() -> None:
    connect("Doc", "Pic")


@workflow(inputs={"Name": str, "Doc": File(".txt")}, outputs={"Pic": File(ext=".png")})
def flow() -> None:
    m, s, k, c = Make(), Show(), Kid(), child()
    connect("Name", m.Name)
    connect(m.Out, s.In)
    connect(m.Out, k.In)
    connect("Doc", c.Doc)
    connect(c.Pic, "Pic")


@workflow
class Boxed:
    class Ports:
        In = Port[File](direction="in", ext=".txt")
        Out = Port[File](direction="out", ext=".png")

    connections = []
"""


def _exts(graph: dict[str, Any]) -> dict[tuple[str, str], str | None]:
    """The `ext` of each port, by its node's label and its name."""
    return {
        (str(node.get("label") or node["id"]), port["name"]): port.get("ext")
        for node in graph["nodes"]
        for port in node.get("ports") or []
        if port.get("role", "data") == "data"
    }


def test_a_port_says_its_extension_in_every_export(tmp_path: Path) -> None:
    """The `ext` a port declares is a field of its own beside its `type`, in
    the runtime's graph, the sidecar's static one and the document of a file
    that does not import: a node's port (its own or inherited), a workflow's
    boundary port (`File(ext=...)` in `inputs=`/`outputs=`, a class
    workflow's `Ports`) and a nested workflow's. A port of none has none, and
    the static reading withholds one written by a name."""
    good = tmp_path / "port_extensions.py"
    good.write_text(EXTENSIONS, encoding="utf-8")
    broken = tmp_path / "port_extensions_broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + EXTENSIONS, encoding="utf-8")

    expected: dict[tuple[str, str], str | None] = {
        ("Name", "Name"): None,
        ("Doc", "Doc"): ".txt",
        ("Pic", "Pic"): ".png",
        ("m", "Name"): None,
        ("m", "Out"): ".png",
        # A port's extension is its declaration's, by `ext=` or by its type.
        ("m", "Typed"): ".md",
        ("m", "Named"): ".png",
        ("m", "Plain"): None,
        ("s", "In"): ".png",
        ("k", "In"): ".png",
        ("k", "Out"): None,
        ("c", "Doc"): ".txt",
        ("c", "Pic"): ".png",
        ("c", "Any"): None,
    }
    module = _load_module(str(good))
    runtime = export_graph_json(_build_workflow_graph(module.flow._wfpy_workflow))
    assert _exts(runtime["graph"]) == expected
    port = next(p for n in runtime["graph"]["nodes"] if n["label"] == "m" for p in n["ports"])
    assert list(port) == ["id", "name", "direction", "type", "role", "source"]
    out = next(
        p
        for n in runtime["graph"]["nodes"]
        if n["label"] == "m"
        for p in n["ports"]
        if p["name"] == "Out"
    )
    assert (out["type"], out["ext"]) == ("File", ".png")
    assert list(out)[:5] == ["id", "name", "direction", "type", "ext"]

    # From the source: a name is not followed to its value.
    withheld = {**expected, ("m", "Named"): None}
    answer = _handle_request(
        {"file": str(good), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    assert _exts((answer.diagnostic or {})["graph"]) == withheld
    for path, said in ((broken, withheld), (good, expected)):
        done = _plan(path, "--best-effort", "--workflow", "flow")
        assert done.returncode == 0, done.stderr
        document = json.loads(done.stdout)
        assert ("partial" in document) is (path == broken)
        assert _exts(document["graph"]) == said, path.name

    boxed = export_graph_json(_build_workflow_graph(module.Boxed._wfpy_workflow))
    assert _exts(boxed["graph"]) == {("In", "In"): ".txt", ("Out", "Out"): ".png"}


CLASS_FIRST = """\
from wfpy import File, Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text.upper()


@workflow(inputs={"Doc": str}, outputs={"Pic": str})
def child() -> None:
    connect("Doc", "Pic")


@workflow
class Boxed:
    class Ports:
        In = Port[File](direction="in", ext=".txt")
        Copy = Port[File](direction="out", ext=".txt")
        Out = Port[File](direction="out")

    connections = [("In", "Copy"), ("In", "Out")]


@workflow(inputs={"In": str}, outputs={"Out": str})
def flow() -> None:
    u = Up()
    connect("In", u.In)
    connect(u.Out, "Out")
"""


def test_a_class_workflow_first_by_name_is_drawn_as_a_run_draws_it(tmp_path: Path) -> None:
    """Before, a file that does not import whose first workflow by name is a
    class fell back to the AST stub: another workflow (`child`) was drawn as
    `wf:workflow`, its boundary labels in quotes (`'Doc'`)."""
    good = tmp_path / "class_first.py"
    good.write_text(CLASS_FIRST, encoding="utf-8")
    broken = tmp_path / "class_first_broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + CLASS_FIRST, encoding="utf-8")

    # In this process, on the source it imports.
    module = _load_module(str(good))
    read = static_graph_document(str(broken), None, RuntimeError("not imported"))
    assert read is not None
    real = export_graph_json(_build_workflow_graph(module.Boxed._wfpy_workflow))
    assert _shape(read) == _shape(real)

    runtime = _best_effort(good)
    static = _best_effort(broken)
    assert "partial" not in runtime
    assert static["partial"] is True
    assert runtime["graph"]["id"] == static["graph"]["id"] == "wf:Boxed"
    assert _shape(static) == _shape(runtime)
    labels = sorted(node["label"] for node in static["graph"]["nodes"])
    assert labels == ["Copy", "In", "Out"]
    # By name too, and a function workflow of the same file as before.
    for name in ("Boxed", "flow"):
        drawn = [
            json.loads(_plan(path, "--best-effort", "--workflow", name).stdout)
            for path in (good, broken)
        ]
        assert _shape(drawn[1]) == _shape(drawn[0]), name


def test_a_file_of_class_workflows_only_is_drawn_too(tmp_path: Path) -> None:
    """With no function at all in the file, the stub found no workflow and
    drew none."""
    only = (
        "from wfpy import File, Port, workflow\n"
        "\n"
        "\n"
        "@workflow\n"
        "class Boxed:\n"
        "    class Ports:\n"
        '        In = Port[File](direction="in", ext=".txt")\n'
        '        Out = Port[File](direction="out")\n'
        "\n"
        '    connections = [("In", "Out")]\n'
    )
    good = tmp_path / "only_classes.py"
    good.write_text(only, encoding="utf-8")
    broken = tmp_path / "only_classes_broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + only, encoding="utf-8")
    assert "def " not in only
    runtime, static = _best_effort(good), _best_effort(broken)
    assert static["graph"]["id"] == "wf:Boxed"
    assert _shape(static) == _shape(runtime)


def test_the_stub_names_a_workflow_port_as_the_runtime_does() -> None:
    from wfpy.partial import _expr_text

    assert _expr_text(ast.parse('"Doc"', mode="eval").body) == "Doc"
    assert _expr_text(ast.parse("a.Out", mode="eval").body) == "a.Out"


# What a nested workflow's `*rest` and `**extra` take, as the call writes it:
# the same in the sidecar's static export, in the document of a file that
# does not import, and in the runtime's (which adds the value the body ran
# with). Absent where the source does not say which arguments they take.
VARIADIC_TEXTS = {
    "a": {"rest": "", "extra": ""},
    "c": {"rest": "2, 3", "extra": "z=9"},
    "s": {"rest": "*XS", "extra": ""},
    "t": {"extra": ""},
    "u": {"rest": ""},
    "m": {"rest": "(2 +\n         3)", "extra": "z=4, y = 5"},
    "d": {"rest": "8", "extra": ""},
    # Made in a helper: the call's text is the helper's, not the workflow's.
    "e": {},
}


def test_a_variadic_parameter_says_the_call_s_text_in_every_export(tmp_path: Path) -> None:
    good = tmp_path / "good.py"
    good.write_text(VARIADIC, encoding="utf-8")
    broken = tmp_path / "broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + VARIADIC, encoding="utf-8")

    def said(entries: list[dict[str, Any]] | None) -> list[tuple[str, str, str]]:
        return [(e["name"], e["variadic"], e["type"]) for e in entries or []]

    def texts(entries: list[dict[str, Any]] | None) -> dict[str, str]:
        return {e["name"]: e["expression"] for e in entries or [] if "expression" in e}

    runtime = {
        n["id"].rsplit(":", 1)[-1]: n["meta"].get("variadicParameters")
        for n in _best_effort(good)["graph"]["nodes"]
        if n["kind"] == "workflow"
    }
    static = {
        n["id"].rsplit(":", 1)[-1]: n["meta"].get("variadicParameters")
        for n in _best_effort(broken)["graph"]["nodes"]
        if n["kind"] == "workflow"
    }
    answer = _handle_request(
        {"file": str(good), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "main"}}
    )
    assert answer.diagnostic is not None
    sidecar = {
        n["id"]: (n.get("metadata") or {}).get("variadicParameters")
        for n in answer.diagnostic["graph"]["nodes"]
        if n.get("ref")
    }
    assert set(runtime) == set(static) == set(sidecar) == set(VARIADIC_TEXTS)
    for name, expected in VARIADIC_TEXTS.items():
        whole = [("rest", "positional", "tuple"), ("extra", "keyword", "dict")]
        assert said(runtime[name]) == said(static[name]) == said(sidecar[name]) == whole, name
        assert texts(runtime[name]) == texts(static[name]) == texts(sidecar[name]) == expected, name
        assert all("value" in e for e in runtime[name] or [])
        assert not any("value" in e for e in [*(static[name] or []), *(sidecar[name] or [])])
    values = {e["name"]: e["value"] for e in runtime["c"] or []}
    assert values == {"rest": "(2, 3)", "extra": "{'z': 9}"}


PLACES = """\
from wfpy import Port, connect, task, workflow


@task
class Pass:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

    def action(self, In: object) -> object:
        return In


@workflow
class Boxed:
    class Ports:
        Given = Port[object](direction="in")
        Sent = Port[object](direction="out")

    connections = [("Given", "Sent")]


def passed(port):
    made = Pass()
    connect(port, made.In)
    return made


@workflow(inputs={"X": object})
def flow() -> None:
    p = Pass()
    connect("X", p.In)
    q = Pass(
    )
    h = passed(p.Out)
"""
BLOCKS = f"""{PLACES}

@workflow
def blocks(n: int = 2, fast: bool = True) -> None:
    if fast:
        a = Pass()
        b = passed(a.Out)
    for i in range(n):
        c = Pass()
"""

# The nodes of each workflow, by what the line that each is written at says.
WRITTEN_AT = {
    "flow": {"X": "@workflow(inputs=", "p": "p = Pass()", "q": "q = Pass("},
    "Boxed": {"Given": "Given = Port", "Sent": "Sent = Port"},
}

# A node that a helper makes, `h` of `flow`, in each export: the line of the
# body that calls the helper, since the helper's own is the same for each call.
HELPERS_NODE = {
    "a run": "h = passed(p.Out)",
    "a body that fails": "h = passed(p.Out)",
    "a file that does not import": "h = passed(p.Out)",
    "the sidecar": "h = passed(p.Out)",
}
ENDS = {
    "a body that fails": "    not_a_name_of_this_file()\n",
    "a file that does not import": "\n\nimport not_a_module_of_this_test\n",
}


def _line(text: str, at: str) -> int:
    return text[: text.index(at)].count("\n") + 1


def _nodes(path: Path, text: str, export: str, workflow: str) -> list[dict[str, Any]]:
    """The nodes of a workflow in one export of a file, which all are of it."""
    path.write_text(text + ENDS.get(export, ""), encoding="utf-8")
    if export == "the sidecar":
        answer = _handle_request(
            {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": workflow}}
        )
        document = answer.diagnostic or {}
    else:
        done = _plan(path, "--best-effort", "--workflow", workflow)
        assert done.returncode == 0, done.stderr
        document = json.loads(done.stdout)
    nodes: list[dict[str, Any]] = document["graph"]["nodes"]
    assert {node["location"]["file"] for node in nodes} == {str(path)}
    return nodes


@pytest.mark.parametrize("export", HELPERS_NODE)
@pytest.mark.parametrize("workflow", WRITTEN_AT)
def test_a_node_says_where_it_is_written_in_every_export(
    tmp_path: Path, workflow: str, export: str
) -> None:
    """Each node has one `location`, its file and its line, where an editor
    lists what is said of it. In a plan, `meta.source`, where an editor's jump
    to a node goes, is the line that makes the node, a helper's own too."""
    nodes = _nodes(tmp_path / "flow.py", PLACES, export, workflow)

    lines = {name: _line(PLACES, at) for name, at in WRITTEN_AT[workflow].items()}
    if workflow == "flow":
        lines["h"] = _line(PLACES, HELPERS_NODE[export])
    assert {node["id"].rsplit(":", 1)[-1]: node["location"]["line"] for node in nodes} == lines
    for node in nodes:
        if export == "the sidecar":
            # Beside the place of the body's call, for a helper's node alone.
            helpers = node.get("madeAt", {}).get("line")
            assert helpers == (_line(PLACES, "made = ") if node["id"] == "h" else None)
        elif node["kind"] == "internal":
            made_at = _line(PLACES, "made = ") if node["label"] == "h" else lines[node["label"]]
            assert node["meta"]["source"] == {**node["location"], "line": made_at}


@pytest.mark.parametrize("export", HELPERS_NODE)
def test_a_node_made_in_a_block_says_the_line_of_its_statement(
    tmp_path: Path, export: str
) -> None:
    """A node in an arm of an `if`; one that a helper makes, called in the arm,
    at the line of the call; and those of a `for`, which have one line: a
    reading of the source draws one of them."""
    nodes = _nodes(tmp_path / "flow.py", BLOCKS, export, "blocks")

    ran = export in ("a run", "a body that fails")
    made_by = ["a = Pass()", "b = passed(a.Out)", "c = Pass()", *(["c = Pass()"] if ran else [])]
    assert [node["location"]["line"] for node in nodes] == [_line(BLOCKS, at) for at in made_by]
