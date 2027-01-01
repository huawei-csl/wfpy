"""A connection is one by whatever name the file has for wfpy's `connect`.

A run makes the connection of `wfpy.connect(a.Out, b.In)`, of an alias, of `c =
connect(...)` and of a `connect` in a list as it makes a plain one. The drawing
of the sidecar and the one of a file that does not import draw it so, hold it
to the same rules, and the edits find it, take it out and place a line beside
it the same. One question says which name is wfpy's, for every reading
(`_connect_calls`). Where the source does not show it, nothing is drawn and the
graph says so.

Each row is held to a run of the same file: `DRAWN` has the forms that are
drawn, `SAID` those that are only said.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy._connect_calls import ConnectNames
from wfpy._graph_export import export_graph_json
from wfpy._project_index import ProjectIndex
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import ConnectionRefused, ControlRefused
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """import functools
import sqlite3

import wfpy
from wfpy import Port, action, connect, if_, loop, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: str) -> str:
        return value


"""

FLOW = """

@workflow(inputs={"A": str}, outputs={"Y": str})
def flow(many=False):
    a = Up()
    b = Up()
    c = Up()
"""

#: Another file of the project, `joins.py`.
JOINS = """import wfpy
from wfpy import connect
from wfpy.graph import connect as link


def wrapped(x, y):
    wfpy.connect(x, y)


def wire(x, y):
    connect(x.Out, y.In)


def staged(k):
    @wfpy.workflow(inputs={"X": str}, outputs={"Z": str})
    def stage():
        connect("X", "Z")

    return stage
"""

LINK = "from wfpy import connect as link\n"
WIRE = "def wire(x, y):\n    connect(x, y)\n"
NODES = "def wire(x, y):\n    connect(x.Out, y.In)\n"
PICK = "def pick(x):\n    return if_(x)\n"

#: What is above the workflow, and the lines of its body.
Form = tuple[str, str]

#: The forms that make `a.Out -> b.In`, and the line of each that says it.
BY_NAME: dict[str, Form] = {
    "plain": ("", "connect(a.Out, b.In)"),
    "wfpy.connect": ("", "wfpy.connect(a.Out, b.In)"),
    "module-alias": ("import wfpy as w\n", "w.connect(a.Out, b.In)"),
    "import-alias": (LINK, "link(a.Out, b.In)"),
    "assigned-alias": ("link = connect\n", "link(a.Out, b.In)"),
    "annotated-alias": ("link: object = wfpy.connect\n", "link(a.Out, b.In)"),
    "alias-of-an-alias": (LINK + "far = link\n", "far(a.Out, b.In)"),
    "wfpy.graph": ("import wfpy.graph\n", "wfpy.graph.connect(a.Out, b.In)"),
    "graph-alias": ("import wfpy.graph as g\n", "g.connect(a.Out, b.In)"),
    "graph-imported": ("from wfpy import graph\n", "graph.connect(a.Out, b.In)"),
    "from-graph": ("from wfpy.graph import connect\n", "connect(a.Out, b.In)"),
    "from-graph-alias": ("from wfpy.graph import connect as link\n", "link(a.Out, b.In)"),
    "either-import": (
        f"if True:\n    {LINK}else:\n    from wfpy.graph import connect as link\n",
        "link(a.Out, b.In)",
    ),
    "of-another-file": ("from joins import link\n", "link(a.Out, b.In)"),
    "another-file-dotted": ("import joins\n", "joins.connect(a.Out, b.In)"),
    "star-import": ("from joins import *\n", "connect(a.Out, b.In)"),
    "star-import-of-an-alias": ("from joins import *\n", "link(a.Out, b.In)"),
    "a-helper-has-a-parameter-of-the-name": (
        "def use(connect):\n    connect(1, 2)\n",
        "connect(a.Out, b.In)",
    ),
    "by-keyword": ("", "wfpy.connect(target=b.In, source=a.Out)"),
    "kept": ("", "k = connect(a.Out, b.In)"),
    "kept-twice": ("", "k = m = connect(a.Out, b.In)"),
    "kept-annotated": ("", "k: object = connect(a.Out, b.In)"),
    "alias-kept": (LINK, "k = link(a.Out, b.In)"),
    "returned": ("", "return connect(a.Out, b.In)"),
    "alias-returned": (LINK, "return link(a.Out, b.In)"),
    "one-round": ("", "[connect(a.Out, b.In) for _ in range(1)]"),
}

#: The forms the body itself binds the name in.
IN_THE_BODY: dict[str, Form] = {
    "body-import": ("", "from wfpy import connect as link\n    link(a.Out, b.In)"),
    "body-import-of-graph": ("", "from wfpy.graph import connect\n    connect(a.Out, b.In)"),
    "body-import-of-wfpy": ("", "import wfpy as w\n    w.connect(a.Out, b.In)"),
    "body-alias": ("", "link = wfpy.connect\n    far = link\n    far(a.Out, b.In)"),
    "body-import-in-an-if": (
        "",
        "if not many:\n        from wfpy import connect as link\n    link(a.Out, b.In)",
    ),
}

#: The word has another meaning where no line of the body reads it, or no value.
ELSEWHERE: dict[str, Form] = {
    "a-lambda-s-parameter": ("", "k = lambda connect: connect\n    connect(a.Out, b.In)"),
    "a-comprehension-s-name": ("", "k = [connect for connect in ()]\n    connect(a.Out, b.In)"),
    "an-inner-function-s-parameter": (
        "",
        "def k(connect):\n        return connect\n    connect(a.Out, b.In)",
    ),
    "an-inner-function-s-local": (
        "",
        "def k():\n        connect = 1\n        return connect\n    connect(a.Out, b.In)",
    ),
    "a-method": (
        "",
        "class K:\n        def connect(self):\n            pass\n    connect(a.Out, b.In)",
    ),
    "a-class-s-value": ("", "class K:\n        connect = 1\n    connect(a.Out, b.In)"),
    "none-where-wfpy-is-not-there": (
        "try:\n    from wfpy import connect\nexcept ImportError:\n    connect = None\n",
        "connect(a.Out, b.In)",
    ),
    "none-in-the-body": (
        "",
        "try:\n        from wfpy import connect as link\n    except ImportError:\n"
        "        link = None\n    link(a.Out, b.In)",
    ),
    "a-method-of-the-workflow-s-name": (
        "class K:\n    def flow(self, connect):\n        return connect\n",
        "connect(a.Out, b.In)",
    ),
    "an-alias-that-is-none-first": (f"link: object = None\n{LINK}", "link(a.Out, b.In)"),
}

#: The other forms that are drawn, some of them of two connections.
DRAWN: dict[str, Form] = {
    **BY_NAME,
    **IN_THE_BODY,
    **ELSEWHERE,
    "one-of-a-tuple": ("", "k, m = 1, connect(a.Out, b.In)"),
    "put-there-by-a-function": (
        "link = None\ndef setup():\n    global link\n    link = connect\nsetup()\n",
        "link(a.Out, b.In)",
    ),
    "one-of-its-own-that-calls-the-first": (
        "first = connect\n@functools.wraps(first)\ndef connect(x, y):\n    first(x, y)\n",
        "connect(a.Out, b.In)",
    ),
    "two-of-a-tuple": ("", "connect(a.Out, b.In), wfpy.connect(b.Out, c.In)"),
    "two-returned": ("", "return connect(a.Out, b.In), connect(b.Out, c.In)"),
    "a-list": ("", "k = [connect(a.Out, b.In), connect(b.Out, c.In)]"),
    "two-on-a-line": ("", "k = connect(a.Out, b.In); wfpy.connect(b.Out, c.In)"),
    "an-item": ("", "k = {}\n    k['c'] = connect(a.Out, b.In)"),
    "given-to-a-call": ("", "print(connect(a.Out, b.In))"),
    "asserted": ("", "assert connect(a.Out, b.In) is None"),
    "walrus": ("", "(k := connect(a.Out, b.In))"),
    "an-end-named-there": ("", "connect((q := Up()).Out, b.In)\n    connect(b.Out, q.In)"),
    "an-end-made-there": ("", "k = wfpy.connect(Up().Out, b.In)"),
    "the-name-of-an-end-taken-after": ("", "b = connect(a.Out, b.In)"),
    "in-a-scope": ("", "l = loop([1])\n    with l:\n        k = wfpy.connect(a.Out, b.In)"),
    "after-a-bare-return": ("", "if many: return\n    return wfpy.connect(a.Out, b.In)"),
    "comprehension": ("", "[connect(a.Out, x.In) for x in (b, c)]"),
    "comprehension-kept": (LINK, "k = [link(a.Out, x.In) for x in [b, c]]"),
    "comprehension-of-pairs": ("", "[connect(x.Out, y.In) for x, y in ((a, b), (b, c))]"),
    "comprehension-of-ends": ("", "[connect(*e) for e in ()], connect(a.Out, b.In)"),
    "comprehension-from-a-port": ("", "[connect('A', x) for x in (a.In, b.In)]"),
    "comprehension-of-a-set": ("", "{connect(a.Out, x.In) for x in (b, c)}"),
    "comprehension-taking-a-node-s-name": ("", "[connect(a.Out, b.In) for b in (c,)]"),
    "comprehension-of-a-port-s-name": ("", "[connect(a.Out, In.In) for In in (b, c)]"),
    "comprehension-of-a-keyword-s-name": (
        "",
        "[connect(loop(iterable=iterable).item, b.In) for iterable in (a.Out,)]",
    ),
    "helper-of-ends": (WIRE, "wire(a.Out, b.In)"),
    "helper-of-nodes": (NODES, "wire(a, b)"),
    "helper-of-nodes-swapped": ("def wire(a, b):\n    connect(a.Out, b.In)\n", "wire(b, a)"),
    "helper-kept": (WIRE, "k = wire(a.Out, b.In)"),
    "helper-returned": (WIRE, "return wire(a.Out, b.In)"),
    "helper-that-returns-it": (
        "def wire(x, y):\n    return wfpy.connect(x, y)\n",
        "wire(a.Out, b.In)",
    ),
    "helper-given-connect": (
        LINK + "def wire(x, y, by):\n    by(x, y)\n",
        "wire(a.Out, b.In, link)",
    ),
    "helper-called-connect": (
        "def connect(x, y):\n    wfpy.connect(x, y)\n",
        "connect(a.Out, b.In)",
    ),
    "another-file-s-helper": ("from joins import wire\n", "wire(a, b)"),
    "another-file-s-helper-kept": ("from joins import wire\n", "k = wire(a, b)"),
    "another-file-s-helper-called-connect": (
        "from joins import wrapped as connect\n",
        "connect(a.Out, b.In)",
    ),
    # A port given to a construct is a connection too.
    "into-a-construct": ("", "i = if_()\n    k = wfpy.connect(a.Out, i.cond)"),
    "from-a-construct-made-there": ("", "k = wfpy.connect(loop(a.Out).item, b.In)"),
    "comprehension-of-constructs-ends": ("", "[connect(loop(x.Out).item, c.In) for x in (a,)]"),
    "construct-of-a-helper": (PICK, "i = pick(a.Out)"),
    "construct-of-a-helper-s-node": ("def pick(x):\n    return if_(x.Out)\n", "i = pick(a)"),
    "construct-of-a-helper-swapped": ("def pick(a, b):\n    return if_(a.Out)\n", "i = pick(b, a)"),
    "construct-of-a-helper-s-name": (
        "def pick(x):\n    o = x\n    return if_(o)\n",
        "i = pick(a.Out)",
    ),
    "construct-of-a-helper-s-helper": (
        PICK + "def on(y):\n    k = pick(y)\n    return k\n",
        "i = on(a.Out)",
    ),
}

BLOCK, END = "block_not_read", "end_not_read"
#: The forms only a run can say: the warning's code, and the edges drawn of
#: those the run makes.
SAID: dict[str, tuple[str, str, str]] = {
    "spread": ("", "k = connect(*(a.Out, b.In))", END),
    "spread-keyword": ("", "wfpy.connect(a.Out, **{'target': b.In})", END),
    "an-item-that-is-an-end": ("", "[connect(*e) for e in ((a.Out, b.In),)]", BLOCK),
    "comprehension-with-a-test": ("", "[connect(a.Out, x.In) for x in (b, c) if x is b]", BLOCK),
    "comprehension-of-a-name": (
        "",
        "both = [b, c]\n    [connect(a.Out, x.In) for x in both]",
        BLOCK,
    ),
    "comprehension-of-a-call": ("", "[connect(a.Out, b.In) for _ in range(len('a'))]", BLOCK),
    "generator": ("", "list(connect(a.Out, x.In) for x in (b, c))", BLOCK),
    "if-else": ("", "connect(a.Out, b.In) if not many else None", BLOCK),
    "or": ("", "many or connect(a.Out, b.In)", BLOCK),
    "lambda": ("", "k = lambda: connect(a.Out, b.In)\n    k()", BLOCK),
    "for": (LINK, "for x in (b, c):\n        link(a.Out, x.In)", BLOCK),
    "for-with-a-body-alias": (
        "",
        "link = connect\n    for x in (b, c):\n        link(a.Out, x.In)",
        BLOCK,
    ),
    "for-with-a-body-import": (
        "",
        "import wfpy as w\n    for x in (b, c):\n        w.connect(a.Out, x.In)",
        BLOCK,
    ),
    "if": (LINK, "if not many:\n        link(a.Out, b.In)", BLOCK),
    "an-if-s-test": ("", "if wfpy.connect(a.Out, b.In) is None:\n        pass", BLOCK),
    "partial": ("", "k = functools.partial(connect, a.Out)\n    k(b.In)", BLOCK),
    "map": ("", "list(map(connect, (a.Out,), (b.In,)))", BLOCK),
    "getattr": ("", "getattr(wfpy, 'connect')(a.Out, b.In)", BLOCK),
    "in-a-list": ("", "by = [connect]\n    by[0](a.Out, b.In)", BLOCK),
    "a-method": ("Up.join = staticmethod(connect)\n", "Up.join(a.Out, b.In)", BLOCK),
    "a-try-s-import": (
        f"try:\n    {LINK}except ImportError:\n    def link(x, y):\n        connect(x, y)\n",
        "link(a.Out, b.In)",
        BLOCK,
    ),
    "deleted-and-imported-again": (LINK + "del link\n" + LINK, "link(a.Out, b.In)", BLOCK),
    "construct-of-a-helper-with-a-local-of-the-name": (
        "def pick(x):\n    o = 1\n    return if_(x)\n",
        "o = a.Out\n    i = pick(o)",
        BLOCK,
    ),
}

STAGE = """@workflow(inputs={"X": str}, outputs={"Z": str})
    def stage():
        u = Up()
        connect("X", u.In)
        connect(u.Out, "Z")
"""
FACTORY = f"def staged(k):\n    {STAGE}    return stage\n"
OF_A_FACTORY = "s = staged(3)()\n    connect(a.Out, s.X)\n    connect(s.Z, b.In)"

#: What makes the type of a node, a workflow with connections of its own: the
#: drawing lacks none.
FACTORIES: dict[str, Form] = {
    "a-workflow": (FACTORY, OF_A_FACTORY),
    "another-file-s": ("from joins import staged\n", OF_A_FACTORY),
    "another-file-s-module": ("import joins\n", OF_A_FACTORY.replace("staged", "joins.staged")),
    "by-another-name-of-workflow": (
        "from wfpy import workflow as wf\n" + FACTORY.replace("@workflow", "@wf"),
        OF_A_FACTORY,
    ),
    "a-helper-that-makes-the-node": (
        FACTORY + "def made(k):\n    return staged(k)()\n",
        OF_A_FACTORY.replace("staged(3)()", "made(3)"),
    ),
    "a-workflow-made-by-a-call": (
        FACTORY.replace(STAGE, STAGE.partition("\n")[2].strip(" ")).replace(
            "return stage", 'return workflow(inputs={"X": str}, outputs={"Z": str})(stage)'
        ),
        OF_A_FACTORY,
    ),
    "a-function-of-the-factory-s": (
        "def staged(k):\n    def wire(x, y):\n        connect(x, y)\n\n    "
        + STAGE.replace("connect(", "wire(")
        + "    return stage\n",
        OF_A_FACTORY,
    ),
    "a-factory-in-a-factory": (
        "def staged(k):\n    def inner():\n        "
        + STAGE.replace("\n    ", "\n        ")
        + "        return stage\n\n    return inner()\n",
        OF_A_FACTORY,
    ),
    "a-task-s-own-connect": (
        "def staged(k):\n    @task\n    class Dial(Up):\n        def dial(self):\n"
        "            connect(1, 2)\n\n    return Dial\n",
        "s = staged(3)()\n    connect(a.Out, s.In)\n    connect(s.Out, b.In)",
    ),
}

#: What makes a node's type, or a function, and connects `a` to `b` itself.
CONNECTING: dict[str, Form] = {
    "by-a-function-in-it": (
        "def staged(x, y):\n    def join():\n        connect(x.Out, y.In)\n\n"
        f"    join()\n    {STAGE}    return stage\n",
        "s = staged(a, b)()",
    ),
    "by-a-function-of-a-function-in-it": (
        "def staged(x, y):\n    def join():\n        connect(x.Out, y.In)\n\n"
        "    def both():\n        join()\n\n    both()\n    return Up\n",
        "s = staged(a, b)()",
    ),
    "by-a-function-its-decorator-calls": (
        "def now(f):\n    return f()\ndef staged(x, y):\n    @now\n    def join():\n"
        "        connect(x.Out, y.In)\n\n    return Up\n",
        "s = staged(a, b)()",
    ),
    "by-a-function-it-returns": (
        "def staged():\n    def join(x, y):\n        connect(x.Out, y.In)\n\n    return join\n",
        "staged()(a, b)",
    ),
    "under-a-decorator": (
        "def one(f):\n    return lambda *nodes: f(*nodes)\n@one\ndef staged(x, y):\n"
        "    connect(x.Out, y.In)\n    return Up\n",
        "s = staged(a, b)()",
    ),
    "by-a-class-in-it": (
        "def staged(x, y):\n    class Join:\n        def __init__(self):\n"
        f"            connect(x.Out, y.In)\n\n    Join()\n    {STAGE}    return stage\n",
        "s = staged(a, b)()",
    ),
}

#: A `connect` of somebody else's: no edge, and not a word.
NOT_WFPYS: dict[str, Form] = {
    "a-module-s": ("", "db = sqlite3.connect(':memory:', timeout=1.0)\n    db.close()"),
    "a-module-s-by-an-alias": (
        "from sqlite3 import connect as join\n",
        "db = join(':memory:', timeout=1.0)\n    db.close()",
    ),
    "a-module-s-in-a-for": ("", "for x in (1,):\n        sqlite3.connect(':memory:').close()"),
    "a-value-s": (
        "class Sock:\n    def connect(self, at, port):\n        pass\n",
        "s = Sock()\n    s.connect('h', 1)",
    ),
    "a-function-of-the-file": ("def connect(x, y):\n    pass\n", "connect(a.Out, b.In)"),
}


@pytest.fixture(autouse=True)
def _joins(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (tmp_path / "pyproject.toml").write_text("")
    (tmp_path / "joins.py").write_text(JOINS)
    (tmp_path / "own.py").write_text("def connect(x, y):\n    return None\n")
    monkeypatch.setattr(sys, "path", list(sys.path))
    for name in ("joins", "own"):
        monkeypatch.delitem(sys.modules, name, raising=False)


def _file(folder: Path, above: str, lines: str) -> Path:
    path = folder / "flow.py"
    path.write_text(f"{HEAD}{above}{FLOW}    {lines}\n", encoding="utf-8")
    return path


def _body(path: Path) -> str:
    """The lines of the workflow below its three nodes."""
    return path.read_text(encoding="utf-8").split("    c = Up()\n")[1]


def _ask(path: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _edges(graph: dict[str, Any]) -> list[str]:
    names = {
        port["id"]: f'"{port["name"]}"'
        if node["kind"].startswith("wf-")
        else f"{node.get('label') or node['id']}.{port['name']}"
        for node in graph["nodes"]
        for port in node["ports"]
    }

    def end(value: Any) -> str:
        return names[value["portId"] if isinstance(value, dict) else value]

    return sorted(f"{end(edge['from'])} -> {end(edge['to'])}" for edge in graph["edges"])


def _run(path: Path) -> list[str]:
    """The connections a run of the file makes."""
    sys.modules.pop("joins", None)
    flow = _find_workflows(_load_module(str(path)))["flow"]
    return _edges(export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"])


def _refusal(path: Path) -> str:
    """What a run says of the file, which it refuses."""
    with pytest.raises(ConnectionRefused) as refused:
        _run(path)
    return str(refused.value)


def _sidecar(path: Path) -> dict[str, Any]:
    answer = _ask(path, "exportGraph")
    assert answer.status == "ok", answer.message
    return dict(answer.diagnostic["graph"])


def _document(path: Path) -> dict[str, Any]:
    document = static_graph_document(str(path), "flow", ImportError("not imported"))
    assert document is not None
    return dict(document["graph"], errors=document["errors"])


def _said(graph: dict[str, Any]) -> list[tuple[str, int]]:
    """The code and the line of each thing the graph says of itself."""
    return [
        (error["code"], (error.get("location") or error)["line"])
        for error in graph.get("errors") or []
        if error.get("code")
    ]


# ── The drawing ───────────────────────────────────────────────────────


@pytest.mark.parametrize("form", DRAWN)
def test_a_connection_is_drawn_as_a_run_makes_it(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *DRAWN[form])
    made = _run(path)
    assert made
    graph, document = _sidecar(path), _document(path)
    assert (_edges(graph), _edges(document)) == (made, made)
    assert _said(graph) == _said(document) == []


@pytest.mark.parametrize("form", SAID)
def test_a_connection_only_a_run_can_say_is_said(tmp_path: Path, form: str) -> None:
    above, lines, code = SAID[form]
    path = _file(tmp_path, above, lines)
    made = _run(path)
    graph, document = _sidecar(path), _document(path)
    assert made
    assert _edges(graph) == _edges(document) == []
    assert {found for found, _line in _said(graph)} == {code}
    assert {found for found, _line in _said(document)} == {code}
    first = path.read_text(encoding="utf-8").splitlines().index("    c = Up()") + 2
    # A helper of the file is above the workflow: its line is said.
    assert all(line >= first for _code, line in _said(graph)) or "return if_" in above
    assert {error["severity"] for error in graph["errors"]} == {"warning"}
    assert not graph.get("partial")


@pytest.mark.parametrize("form", FACTORIES)
def test_a_node_s_type_made_by_a_call_is_no_connection(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *FACTORIES[form])
    made = _run(path)
    assert len(made) == 2
    graph, document = _sidecar(path), _document(path)
    assert (_edges(graph), _edges(document)) == (made, made)
    said = [*graph.get("errors", []), *document["errors"]]
    assert [error["message"] for error in said if error.get("code") == BLOCK] == []
    [stage] = [node for node in graph["nodes"] if node["id"] == "s"]
    # Its type is one the drawing knows.
    assert "diagnostics" not in (stage.get("metadata") or {})


def test_a_factory_that_connects_what_it_is_given_is_read(tmp_path: Path) -> None:
    connecting = "    connect(x.Out, y.In)\n    return"
    above = FACTORY.replace("(k)", "(x, y)").replace("    return", connecting)
    path = _file(tmp_path, above, "s = staged(a, b)()")
    assert _run(path) == ["a.Out -> b.In"]
    for graph in (_sidecar(path), _document(path)):
        assert (_edges(graph), _said(graph)) == (["a.Out -> b.In"], [])


@pytest.mark.parametrize("form", CONNECTING)
def test_what_makes_a_type_and_connects_is_said(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *CONNECTING[form])
    assert _run(path) == ["a.Out -> b.In"]
    for graph in (_sidecar(path), _document(path)):
        assert _edges(graph) == []
        assert "connections" in " ".join(
            e["message"] for e in graph["errors"] if e.get("code") == BLOCK
        )


@pytest.mark.parametrize("form", NOT_WFPYS)
def test_a_connect_of_somebody_else_s_is_no_connection(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *NOT_WFPYS[form])
    assert _run(path) == []
    graph = _sidecar(path)
    assert (_edges(graph), _said(graph)) == ([], [])


@pytest.mark.parametrize(
    ("above", "lines"),
    [
        ("", "link = connect\n    for link in (print,):\n        pass\n    link(a.Out, b.In)"),
        (
            "link = connect\ndef setup():\n    global link\n    link = print\nsetup()\n",
            "link(a.Out, b.In)",
        ),
        ("", "link = connect\n    link = print\n    link(a.Out, b.In)"),
        (
            "",
            "link = connect\n    def k():\n        nonlocal link\n        link = print\n"
            "    k()\n    link(a.Out, b.In)",
        ),
        ("", "link = connect\n    [link := print for _ in (1,)]\n    link(a.Out, b.In)"),
        # `connect` itself: by the project's file, and by each binding of a body.
        ("from own import *\n", "connect(a.Out, b.In)"),
        ("import own\n", "connect = own.connect\n    connect(a.Out, b.In)"),
        ("", "for connect in (print,):\n        pass\n    connect(a.Out, b.In)"),
        ("", "def connect(x, y):\n        pass\n    connect(a.Out, b.In)"),
        (
            "import contextlib\n",
            "with contextlib.nullcontext(print) as connect:\n        connect(a.Out, b.In)",
        ),
        # A `range` of the file's own goes round as it likes.
        ("def range(n):\n    return ()\n", "[connect(a.Out, b.In) for _ in range(1)]"),
    ],
)
def test_a_name_that_is_given_another_value_too_is_not_drawn(
    tmp_path: Path, above: str, lines: str
) -> None:
    path = _file(tmp_path, above, lines)
    assert _run(path) == []
    assert (_edges(_sidecar(path)), _edges(_document(path))) == ([], [])


def test_a_connect_the_file_does_not_import_yet_is_drawn(tmp_path: Path) -> None:
    """A file being written: the import comes later."""
    path = _file(tmp_path, "", "connect(a.Out, b.In)")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("action, connect, if_", "action, if_"), encoding="utf-8")
    with pytest.raises(NameError):
        _run(path)
    assert _edges(_sidecar(path)) == _edges(_document(path)) == ["a.Out -> b.In"]


def test_a_comprehension_of_many_rounds_is_said_and_not_read(tmp_path: Path) -> None:
    graph = _sidecar(_file(tmp_path, "", "[connect(a.Out, b.In) for _ in range(101)]"))
    assert _edges(graph) == [] and [code for code, _line in _said(graph)] == [BLOCK]


def test_no_rule_is_held_where_the_file_may_replace_connect(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run calls another, which refuses nothing."""
    monkeypatch.setattr(wfpy, "connect", wfpy.connect)
    above = "def setup():\n    wfpy.connect = print\nsetup()\n"
    path = _file(tmp_path, above, "wfpy.connect(b.In, a.Out)")
    assert _run(path) == []
    assert not [e for e in _sidecar(path).get("errors") or [] if e["severity"] == "error"]


@pytest.mark.parametrize(
    ("above", "lines"),
    [(LINK + "link = None\n", "link(a.Out, to=b.In)"), ("", f"{LINK}    link = None\n    link(a)")],
)
def test_a_name_that_is_none_is_no_wrong_call(tmp_path: Path, above: str, lines: str) -> None:
    """The run's words are of None, which it cannot call."""
    path = _file(tmp_path, above, lines)
    with pytest.raises(TypeError, match="not callable"):
        _run(path)
    assert "wrong_arguments" not in [code for code, _line in _said(_sidecar(path))]


def test_a_name_that_is_only_none_is_no_connect(tmp_path: Path) -> None:
    path = _file(tmp_path, "connect = None\n", "connect(a.Out, b.In)")
    path.write_text(path.read_text(encoding="utf-8").replace("action, connect, if_", "action, if_"))
    assert _edges(_sidecar(path)) == []


def test_a_name_bound_below_the_line_is_no_wrong_call(tmp_path: Path) -> None:
    """A run does not come to the arguments: the name has no value yet."""
    path = _file(tmp_path, "", f"link(a.Out, to=b.In)\n    {LINK}")
    with pytest.raises(UnboundLocalError):
        _run(path)
    assert "wrong_arguments" not in [code for code, _line in _said(_sidecar(path))]


@pytest.mark.parametrize("name", ["wfpy.connect", "connect"])
def test_a_connect_the_file_replaces_is_not_drawn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    """`wfpy.connect = other` above the workflow: what the name of the module
    gives after it is not wfpy's, and the name imported before it is."""
    monkeypatch.setattr(wfpy, "connect", wfpy.connect)
    path = _file(tmp_path, "wfpy.connect = print\n", f"{name}(a.Out, b.In)")
    assert _edges(_sidecar(path)) == _run(path)


@pytest.mark.parametrize(
    "lines",
    [
        "connect(a.Out, b.In)\n    wfpy.connect(a.Out, b.In)",
        "connect(a.Out, b.In)\n    return link(a.Out, b.In)",
        "k = connect(a.Out, b.In), link(a.Out, b.In)",
        "[wfpy.connect(a.Out, b.In) for _ in range(2)]",
        "connect(a.Out, c.In)\n    k = wfpy.connect(b.Out, c.In)",
        "[link(x.Out, c.In) for x in (a, b)]",
        "k = wfpy.connect(b.In, a.Out)",
        "return link(a, b.In)",
        "k = link(a.Out)",
        "[wfpy.connect(a.Out, x) for x in (b,)]",
        "k = (\n        connect(a.Out, b.In),\n        link(a.Out, b.In),\n    )",
    ],
)
def test_a_connection_by_another_name_is_held_to_the_rules_of_a_run(
    tmp_path: Path, lines: str
) -> None:
    path = _file(tmp_path, LINK, lines)
    with pytest.raises((ConnectionRefused, TypeError)) as refused:
        _run(path)
    (error,) = _sidecar(path)["errors"]
    assert (error["severity"], error["message"]) == ("error", str(refused.value))


@pytest.mark.parametrize("form", ["plain", "wfpy.connect", "body-alias", "kept", "returned"])
def test_a_failed_connection_marks_its_node_by_whatever_name(tmp_path: Path, form: str) -> None:
    """The replay of `wfpy plan --format graph --best-effort`."""
    above, lines = DRAWN[form]
    path = _file(tmp_path, above, lines.replace("a.Out", "a.Oops"))
    document = build_partial_graph(str(path), "flow", ValueError("it failed"))
    assert document is not None
    assert _edges(document["graph"]) == ["a.Oops -> b.In"]
    errored = [n["label"] for n in document["graph"]["nodes"] if n["meta"].get("isErrored")]
    assert errored == ["a"]


def test_the_replay_makes_nothing_below_a_return(tmp_path: Path) -> None:
    lines = "connect(b.Oops, c.In)\n    return wfpy.connect(a.Out, b.In)\n    connect(a.Out, c.In)"
    document = build_partial_graph(str(_file(tmp_path, "", lines)), "flow", ValueError("failed"))
    assert document is not None
    assert _edges(document["graph"]) == ["a.Out -> b.In", "b.Oops -> c.In"]


@pytest.mark.parametrize("form", ["plain", "wfpy.connect", "import-alias", "body-alias", "kept"])
def test_the_plainest_drawing_reads_a_connection_by_whatever_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    """The one of a file that neither imports nor has a static reading."""
    monkeypatch.setattr("wfpy.partial.static_graph_document", lambda *_given: None)
    above, lines = DRAWN[form]
    path = _file(tmp_path, f"{above}import no_module_has_this_name\n", lines)
    document = build_partial_graph(str(path), "flow", ImportError("not there"), imports=False)
    assert len(document["graph"]["edges"]) == 1


# ── The edits ─────────────────────────────────────────────────────────

JOINED = {"from_expr": "a.Out", "to_expr": "b.In"}
EDITED = {**BY_NAME, **IN_THE_BODY, **ELSEWHERE}


@pytest.mark.parametrize("form", EDITED)
def test_a_connection_written_by_another_name_is_not_written_again(
    tmp_path: Path, form: str
) -> None:
    path = _file(tmp_path, *EDITED[form])
    before = path.read_text(encoding="utf-8")
    for op in ("checkConnection", "connect"):
        answer = _ask(path, op, **JOINED)
        assert (answer.status, answer.diagnostic["code"]) == ("error", "duplicate_connection")
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("form", EDITED)
def test_a_connection_is_written_beside_one_of_another_name(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *EDITED[form])
    answer = _ask(path, "connect", from_expr="b.Out", to_expr="c.In")
    assert answer.status == "ok", answer.message
    both = ["a.Out -> b.In", "b.Out -> c.In"]
    assert (_run(path), _edges(_sidecar(path))) == (both, both)


@pytest.mark.parametrize("form", EDITED)
def test_a_connection_by_another_name_is_deleted(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *EDITED[form])
    assert _ask(path, "deleteEdge", **JOINED).status == "ok"
    assert (_run(path), _edges(_sidecar(path))) == ([], [])
    assert "a.Out" not in _body(path)


@pytest.mark.parametrize("form", EDITED)
def test_a_node_goes_with_its_connections_by_another_name(tmp_path: Path, form: str) -> None:
    path = _file(tmp_path, *EDITED[form])
    assert _ask(path, "deleteNode", name="b").status == "ok"
    assert (_run(path), _edges(_sidecar(path))) == ([], [])


#: What a deletion of `a.Out -> b.In` leaves of a line, a run of which gives
#: the same.
LEFT = {
    "connect(a.Out, b.In), connect(b.Out, c.In)": "connect(b.Out, c.In)",
    "[connect(b.Out, c.In), connect(a.Out, b.In)]": "connect(b.Out, c.In)",
    "connect(a.Out, b.In), connect(b.Out, c.In), connect(c.Out, 'Y')": (
        "connect(b.Out, c.In), connect(c.Out, 'Y')"
    ),
    "k = [connect(a.Out, b.In), connect(b.Out, c.In)]": "k = [None, connect(b.Out, c.In)]",
    "return connect(a.Out, b.In), connect(b.Out, c.In)": "return None, connect(b.Out, c.In)",
    "k = connect(a.Out, b.In); connect(b.Out, c.In)": "connect(b.Out, c.In)",
    "k = connect(a.Out, b.In)\n    print(k)": "k = None\n    print(k)",
    "k = connect(a.Out, b.In)\n    k = 2\n    print(k)": "k = None\n    k = 2\n    print(k)",
    "k = {}\n    k['c'] = connect(a.Out, b.In)": "k = {}\n    k['c'] = None",
    "print(connect(a.Out, b.In))": "print(None)",
    "if many: return\n    return wfpy.connect(a.Out, b.In)": "if many: return",
}


@pytest.mark.parametrize("lines", LEFT)
def test_a_deleted_connection_leaves_the_rest_of_its_line(tmp_path: Path, lines: str) -> None:
    path = _file(tmp_path, "", lines)
    made = _run(path)
    assert _ask(path, "deleteEdge", **JOINED).status == "ok"
    assert _body(path) == f"    {LEFT[lines]}\n"
    assert _run(path) == [edge for edge in made if edge != "a.Out -> b.In"]


def test_a_workflow_in_a_factory_is_not_read_as_another_function_of_its_name(
    tmp_path: Path,
) -> None:
    """The other's parameter is the word `connect`."""
    path = _file(tmp_path, "", "connect(a.Out, b.In)")
    head, flow = path.read_text(encoding="utf-8").split("@workflow")
    other = "class K:\n    def flow(self, connect):\n        return connect\n\n\n"
    inside = f"    @workflow{flow}\nreturn flow".replace("\n", "\n    ")
    path.write_text(f"{head}{other}def make():\n{inside}\n", encoding="utf-8")
    assert _ask(path, "deleteEdge", **JOINED).status == "ok"
    assert "connect(a.Out" not in path.read_text(encoding="utf-8")


def test_a_return_above_other_lines_stays_one(tmp_path: Path) -> None:
    path = _file(tmp_path, "", "return connect(a.Out, b.In)\n    connect(b.Out, c.In)")
    assert _ask(path, "deleteEdge", **JOINED).status == "ok"
    assert _body(path) == "    return\n    connect(b.Out, c.In)\n"


@pytest.mark.parametrize(
    ("op", "args"), [("deleteEdge", JOINED), ("deleteNode", {"name": "b"})], ids=["edge", "node"]
)
def test_one_of_the_connections_of_a_comprehension_is_not_taken_out(
    tmp_path: Path, op: str, args: dict[str, str]
) -> None:
    path = _file(tmp_path, "", "[connect(a.Out, x.In) for x in (b, c)]")
    before = path.read_text(encoding="utf-8")
    line = before.splitlines().index("    [connect(a.Out, x.In) for x in (b, c)]") + 1
    answer = _ask(path, op, **args)
    assert (answer.status, answer.diagnostic["code"]) == ("error", "edge_not_alone")
    assert answer.message.startswith(f"Line {line} makes this connection and others. ")
    assert path.read_text(encoding="utf-8") == before


def test_a_node_all_of_a_comprehension_joins_takes_it_along(tmp_path: Path) -> None:
    path = _file(tmp_path, "", "[connect(a.Out, x.In) for x in (b, c)]\n    connect(c.Out, 'Y')")
    assert _ask(path, "deleteNode", name="a").status == "ok"
    assert _run(path) == ['c.Out -> "Y"']


#: The word a new connection is written by, where the file has its own use for
#: `connect`.
WRITTEN = {
    "a-function": ("def connect(x, y):\n    pass\n", "pass", "wfpy.connect(a.Out, b.In)"),
    "a-parameter-elsewhere": ("def use(connect):\n    pass\n", "pass", "connect(a.Out, b.In)"),
    "a-module-s": ("from sqlite3 import connect\n", "pass", "wfpy.connect(a.Out, b.In)"),
    "the-body-s-own-import": (
        "",
        "from wfpy import connect\n    connect(b.Out, c.In)",
        "connect(a.Out, b.In)",
    ),
    "the-body-s-other-connect": (
        LINK,
        "from sqlite3 import connect\n    connect(':memory:').close()",
        "link(a.Out, b.In)",
    ),
}


@pytest.mark.parametrize("row", WRITTEN)
def test_a_connection_is_written_by_a_name_that_is_wfpys(tmp_path: Path, row: str) -> None:
    above, lines, written = WRITTEN[row]
    path = _file(tmp_path, above, lines)
    before = _run(path)
    answer = _ask(path, "connect", **JOINED)
    assert answer.status == "ok", answer.message
    assert f"    {written}\n" in _body(path)
    assert _run(path) == sorted([*before, "a.Out -> b.In"]) == _edges(_sidecar(path))


@pytest.mark.parametrize("form", EDITED)
def test_a_wrapped_node_keeps_its_connection_by_another_name(tmp_path: Path, form: str) -> None:
    """The line of the connection goes below the node an edit moves down."""
    path = _file(tmp_path, *EDITED[form])
    answer = _ask(path, "wrapInLoop", node_names=["b"], iterable_expr="[1]")
    assert answer.status == "ok", answer.message
    assert _run(path) == ["a.Out -> b.In"] == _edges(_sidecar(path))


# A port given by keyword is refused by the rename, whatever `connect` is called.
@pytest.mark.parametrize("form", [form for form in EDITED if form != "by-keyword"])
def test_a_port_of_the_workflow_is_edited_in_a_connection_by_another_name(
    tmp_path: Path, form: str
) -> None:
    above, lines = EDITED[form]
    path = _file(tmp_path, above, lines.replace("a.Out", "'A'"))
    before = path.read_text(encoding="utf-8")
    renamed = _ask(path, "renameNode", old="A", new="Z")
    assert renamed.status == "ok", renamed.message
    assert _run(path) == ['"Z" -> b.In'] == _edges(_sidecar(path))
    path.write_text(before, encoding="utf-8")
    deleted = _ask(path, "deletePort", direction="input", portName="A")
    assert deleted.status == "ok", deleted.message
    assert (_run(path), _edges(_sidecar(path))) == ([], [])


def test_a_node_given_to_a_construct_in_a_helper_is_named_as_a_run_names_it(
    tmp_path: Path,
) -> None:
    path = _file(tmp_path, PICK, "i = pick(a)")
    with pytest.raises(ControlRefused) as refused:
        _run(path)
    [said] = [error for error in _sidecar(path)["errors"] if error["severity"] == "error"]
    assert (said["code"], said["message"]) == ("node_not_port", str(refused.value))


def test_a_name_an_if_binds_is_drawn_the_same_through_a_helper(tmp_path: Path) -> None:
    """Which node the name holds is not known: the port is the name's, never
    another node's."""
    above, lines = "def pick(x):\n    return if_(x.Out)\n", "if many:\n        a = b\n    i = "
    [plain] = _sidecar(_file(tmp_path, above, f"{lines}if_(a.Out)"))["edges"]
    [through] = _sidecar(_file(tmp_path, above, f"{lines}pick(a)"))["edges"]
    assert through["from"] == plain["from"]


def test_a_deleted_node_leaves_the_rest_of_a_line_with_a_construct(tmp_path: Path) -> None:
    """Its connection by another name goes, and the construct is given nothing."""
    line = "i = if_(a.Out); wfpy.connect(b.Out, c.In); [connect(x.Out, a.In) for x in (c,)]"
    path = _file(tmp_path, "", line)
    assert _ask(path, "deleteNode", name="a").status == "ok"
    assert _body(path) == "    i = if_(); wfpy.connect(b.Out, c.In)\n"
    with pytest.warns(UserWarning, match="nothing to read"):
        assert _run(path) == ["b.Out -> c.In"]


@pytest.mark.parametrize(
    ("line", "name"),
    [
        ("[connect(a.Out, x) for x in (b,)]", "b"),
        ("list(connect(a.Out, x) for x in (b,))", "b"),
        ("{connect(a.Out, x) for y in (1,) for x in [b]}", "b"),
        ("[connect(a.Out, x) for x in (Up(),)]", "x"),
        ("[if_(x) for x in (b,)]", "b"),
    ],
)
def test_a_refused_node_has_the_name_of_the_body(tmp_path: Path, line: str, name: str) -> None:
    """On every Python: a comprehension of 3.11 has its own name for it."""
    with pytest.raises((TypeError, ControlRefused), match=f"the node '{name}'"):
        _run(_file(tmp_path, "", line))


def test_the_names_are_read_from_the_files_an_edit_has_read(tmp_path: Path) -> None:
    """The reader of `connect` names starts from the edit's index: a file is
    read once, and the copy the reader repairs is not one the edit acts on."""
    whole, broken, flow = (tmp_path / name for name in ("whole.py", "broken.py", "flow.py"))
    whole.write_text("from wfpy import connect as link\n", encoding="utf-8")
    broken.write_text("from wfpy import connect\nx = (\n", encoding="utf-8")
    flow.write_text("from whole import link\n", encoding="utf-8")
    index = ProjectIndex(tmp_path)
    assert index.tree(whole) is not None and index.tree(broken) is None
    drawn = index.drawn_with(flow, "from broken import connect\n")
    assert drawn.tree(whole) is index.tree(whole)
    assert ConnectNames(flow, drawn).is_connect("connect", 9)
    assert index.tree(broken) is None and "x = (" in (index.text(broken) or "")
    assert index.text(flow) == "from whole import link\n"
