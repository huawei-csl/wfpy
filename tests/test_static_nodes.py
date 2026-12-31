"""A call of a workflow's body is a node of a static reading only where it can
make one, read by the reader of the unread blocks (`_unread_blocks.Reader`),
so that what a block's warning counts as a node is what is drawn outside a
block.

Before, every call the body assigned was a node of the sidecar's graph and
of the static document: `n = len("abc")`, `where = Path("x")`, `home =
os.getcwd()` were each a node beside the run's only one. A call known to make
none (a builtin, the standard library, wfpy's own names that are no node's
type, a method of a value, a class or a function of the project that is no
node's type) is no node anywhere: no edge, no name withheld, no entry in the
names the edit ops know, which refuse it as an unknown node. A call whose type
is not known (a name a package outside the project binds, a name of the body)
is drawn as before, and says so (`type_not_read`).
"""

from __future__ import annotations

import json
import sys
import warnings
from collections.abc import Iterator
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

HELPERS = """\
from wfpy import Port, action, task


def scale(x):
    return x


class Holder:
    pass


@task
class Remote:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, text: str) -> str:
        return text
"""

# A package outside the project: on the run's path, not in its index.
OUTSIDE = """\
from wfpy import Port, action, task


@task
class Ext:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, text: str) -> str:
        return text


def ext_value():
    return 1
"""

HEAD = """\
import json
import os
from dataclasses import dataclass
from pathlib import Path

from helpers import Holder, Remote, scale
from wfpy import Port, action, connect, context, source, task, workflow
from wfpy_outside_lib import Ext, ext_value


@task
class Scaled:
    n: int

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def up(self, text: str) -> str:
        return text * self.n


@dataclass
class Settings:
    size: int = 1


class Plain:
    @staticmethod
    def build():
        return Plain()


def plain(x):
    return x


def factory():
    @workflow(inputs={"data": str}, outputs={"res": str})
    def inner() -> None:
        q = Scaled(n=1)
        connect("data", q.In)
        connect(q.Out, "res")

    return inner


@source
class Frames:
    path: str

    class Ports:
        Out = Port[str](direction="out")


@context(read=["notes"])
class Shared:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, text: str) -> str:
        return text
"""

FLOW = (
    HEAD
    + """

@workflow(inputs={"data": str}, outputs={"res": str})
def known_none() -> None:
    n = len("abc")
    where = Path("x")
    home = os.getcwd()
    d = dict(a=1)
    handle = open(os.devnull)
    handle.close()
    loaded = json.loads("1")
    settings = Settings()
    thing = Plain()
    held = Holder()
    k = plain(2)
    s = scale(3)
    port = Port[str](direction="in")
    joined = home.join(["a"])
    stem = Path("x").with_suffix(".y")
    built = Plain.build()
    p = Scaled(n=n)
    connect("data", p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def known_nodes() -> None:
    r = Remote()
    f = factory()()
    p = Scaled(n=len("ab"))
    connect("data", r.In)
    connect(r.Out, f.data)
    connect(f.res, p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def not_known() -> None:
    e = Ext()
    v = ext_value()
    T = [Scaled][0]
    t = T(n=1)
    P = Scaled
    p = P(n=v)
    connect("data", e.In)
    connect(e.Out, t.In)
    connect(t.Out, p.In)
    connect(p.Out, "res")


@workflow(inputs={"data": str}, outputs={"res": str})
def wired_to_a_value() -> None:
    where = Path("x")
    k = plain(2)
    p = Scaled(n=1)
    connect(where.Out, p.In)
    connect(k.Out, p.In)
    connect(len("x").Out, p.In)
    connect(p.Out, "res")
"""
)

EDGES = {
    "known_none": ["data>p.In", "p.Out>res"],
    "known_nodes": ["data>r.In", "r.Out>f.data", "f.res>p.In", "p.Out>res"],
    "not_known": ["data>e.In", "e.Out>t.In", "t.Out>p.In", "p.Out>res"],
}


@pytest.fixture(scope="module")
def flow(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Path, dict[str, Any]]]:
    root = tmp_path_factory.mktemp("static-nodes")
    project = root / "project"
    project.mkdir()
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (project / "helpers.py").write_text(HELPERS, encoding="utf-8")
    path = project / "flow.py"
    path.write_text(FLOW, encoding="utf-8")
    outside = root / "outside"
    (outside / "wfpy_outside_lib").mkdir(parents=True)
    (outside / "wfpy_outside_lib" / "__init__.py").write_text(OUTSIDE, encoding="utf-8")
    sys.path.insert(0, str(outside))
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            yield path, _find_workflows(_load_module(str(path)))
    finally:
        sys.path.remove(str(outside))
        for name in ("helpers", "wfpy_outside_lib"):
            sys.modules.pop(name, None)


def _end(end: str) -> str:
    # `port:node:scope:root:p:In` -> `p.In`; `port:wf:input:data:out` -> `data`
    parts = end.split(":")
    return parts[3] if parts[1] == "wf" else f"{parts[-2]}.{parts[-1]}"


def _runtime(flow: tuple[Path, dict[str, Any]], name: str) -> tuple[list[str], list[str]]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = export_graph_json(_build_workflow_graph(flow[1][name]._wfpy_workflow))["graph"]
    nodes = [n["label"] for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]
    return nodes, [f"{_end(e['from'])}>{_end(e['to'])}" for e in graph["edges"]]


def _static(flow: tuple[Path, dict[str, Any]], name: str) -> dict[str, Any]:
    graph = static_graph_document(str(flow[0]), name, RuntimeError("drawn"))["graph"]
    inside = [n for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]
    return {
        "nodes": [n["label"] for n in inside],
        "edges": [f"{_end(e['from'])}>{_end(e['to'])}" for e in graph["edges"]],
        "withheld": [n["label"] for n in inside if (n.get("meta") or {}).get("nameWithheld")],
        "said": {
            n["label"]: [d["code"] for d in (n.get("meta") or {}).get("diagnostics") or []]
            for n in inside
        },
    }


def _sidecar(path: Path, name: str) -> dict[str, Any]:
    reply = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    assert reply.status == "ok", reply.message
    graph = reply.diagnostic["graph"]
    inside = [n for n in graph["nodes"] if not str(n["id"]).startswith("wf:")]

    def end(side: dict[str, Any]) -> str:
        return f"{side['nodeId']}.{side['port']}" if side.get("kind") == "node" else side["port"]

    return {
        "nodes": [n["id"] for n in inside],
        "edges": [f"{end(e['from'])}>{end(e['to'])}" for e in graph["edges"]],
        "withheld": [n["id"] for n in inside if (n.get("metadata") or {}).get("nameWithheld")],
        "said": {
            n["id"]: [d["code"] for d in (n.get("metadata") or {}).get("diagnostics") or []]
            for n in inside
        },
        "messages": {
            n["id"]: [d["message"] for d in (n.get("metadata") or {}).get("diagnostics") or []]
            for n in inside
        },
        "errors": [e.get("code") for e in graph.get("errors") or []],
    }


def _best_effort(flow: tuple[Path, dict[str, Any]], name: str) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        graph = build_partial_graph(str(flow[0]), name, RuntimeError("raised"))["graph"]
    return [n["label"] for n in graph["nodes"] if n["kind"] not in ("wf-input", "wf-output")]


def _ran(flow: tuple[Path, dict[str, Any]], name: str, tmp_path: Path) -> list[str]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        run(flow[1][name], {"data": "hi"}, out_dir=str(tmp_path), run_id="r")
    record = json.loads((tmp_path / "r" / "run.wf-run.json").read_text(encoding="utf-8"))
    return [actor["instanceName"] for actor in record["actors"]]


@pytest.mark.parametrize(
    ("name", "expected"), [("known_none", ["p"]), ("known_nodes", ["r", "f", "p"])]
)
def test_a_call_known_to_make_no_node_is_no_node_of_any_reading(
    flow: tuple[Path, dict[str, Any]], name: str, expected: list[str], tmp_path: Path
) -> None:
    runtime, runtime_edges = _runtime(flow, name)
    static = _static(flow, name)
    sidecar = _sidecar(flow[0], name)
    assert runtime == expected
    assert static["nodes"] == expected
    assert sidecar["nodes"] == expected
    assert _best_effort(flow, name) == expected
    assert _ran(flow, name, tmp_path) == expected
    assert sorted(runtime_edges) == sorted(static["edges"]) == sorted(EDGES[name])
    assert sorted(sidecar["edges"]) == sorted(EDGES[name])
    assert static["withheld"] == sidecar["withheld"] == []
    assert all(not codes for codes in [*static["said"].values(), *sidecar["said"].values()])
    assert "name_withheld" not in sidecar["errors"]


def test_a_call_whose_type_is_not_known_is_drawn_and_says_so(
    flow: tuple[Path, dict[str, Any]], tmp_path: Path
) -> None:
    runtime, runtime_edges = _runtime(flow, "not_known")
    assert runtime == _ran(flow, "not_known", tmp_path) == ["e", "t", "p"]
    static = _static(flow, "not_known")
    sidecar = _sidecar(flow[0], "not_known")
    # `v = ext_value()` is no node of the run, but what it is is not read:
    # withheld, the edges it may have would be dropped with it.
    assert static["nodes"] == sidecar["nodes"] == ["e", "v", "t", "p"]
    assert sorted(static["edges"]) == sorted(sidecar["edges"]) == sorted(runtime_edges)
    for said in (static["said"], sidecar["said"]):
        assert said == {
            "e": ["type_not_read"],
            "v": ["type_not_read"],
            "t": ["type_not_read"],
            "p": [],
        }
    messages = sidecar["messages"]
    assert "`wfpy_outside_lib`, a module outside the project" in messages["e"][0]
    assert "`T` is a name of the workflow's body" in messages["t"][0]


def test_no_connection_is_drawn_through_a_call_that_makes_no_node(
    flow: tuple[Path, dict[str, Any]],
) -> None:
    static = _static(flow, "wired_to_a_value")
    sidecar = _sidecar(flow[0], "wired_to_a_value")
    assert static["nodes"] == sidecar["nodes"] == ["p"]
    assert static["edges"] == sidecar["edges"] == ["p.Out>res"]
    assert static["withheld"] == sidecar["withheld"] == []


@pytest.mark.parametrize("name", ["n", "where", "home", "settings", "k", "s", "port", "built"])
@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("connect", lambda name: {"from_expr": f"{name}.Out", "to_expr": "p.In"}),
        ("checkConnection", lambda name: {"source": f"{name}.Out", "target": "p.In"}),
        (
            "updateNodeParameter",
            lambda name: {"entity": name, "parameterName": "x", "newValue": "1"},
        ),
        ("deleteNode", lambda name: {"name": name}),
        ("renameNode", lambda name: {"old": name, "new": "renamed"}),
        ("moveNode", lambda name: {"name": name, "target_control": "c", "target_scope": "then"}),
        ("wrapInIf", lambda name: {"node_names": [name], "condition_expr": "True"}),
        ("wrapInLoop", lambda name: {"node_names": [name], "iterable_expr": "[1]"}),
    ],
)
def test_an_edit_that_names_a_call_that_makes_no_node_is_refused_as_an_unknown_node(
    flow: tuple[Path, dict[str, Any]], tmp_path: Path, name: str, op: str, args: Any
) -> None:
    path = tmp_path / "flow.py"
    path.write_text(FLOW, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (tmp_path / "helpers.py").write_text(HELPERS, encoding="utf-8")
    reply = _handle_request(
        {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "known_none", **args(name)}}
    )
    assert reply.status == "error"
    assert reply.message == f"unknown node: {name}"
    assert path.read_text(encoding="utf-8") == FLOW


def test_the_edits_still_take_a_node_beside_them(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(FLOW, encoding="utf-8")
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (tmp_path / "helpers.py").write_text(HELPERS, encoding="utf-8")
    for op, args in (
        ("updateNodeParameter", {"entity": "p", "parameterName": "n", "newValue": "2"}),
        ("renameNode", {"old": "p", "new": "q"}),
    ):
        reply = _handle_request(
            {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "known_none", **args}}
        )
        assert reply.status == "ok", reply.message
    assert "    q = Scaled(n=2)\n" in path.read_text(encoding="utf-8")


# What a block's warning counts as a node is what is drawn outside a block.
CALLS = {
    'len("a")': False,
    'Path("x")': False,
    "os.getcwd()": False,
    "dict()": False,
    "open(os.devnull)": False,
    'json.loads("1")': False,
    "Settings()": False,
    "Plain()": False,
    "Plain.build()": False,
    "Holder()": False,
    "plain(2)": False,
    "scale(3)": False,
    'Port[str](direction="in")': False,
    'Path("x").with_suffix(".y")': False,
    "Scaled(n=1)": True,
    "Remote()": True,
    'Frames(path="a")': True,
    "Shared()": True,
    "known_nodes()": True,
    "factory()()": True,
    "Remote.go(1)": None,
    "Ext()": None,
    "ext_value()": None,
}


@pytest.mark.parametrize("call", list(CALLS))
def test_a_block_counts_as_a_node_what_is_drawn_as_one_outside_a_block(
    tmp_path: Path, call: str
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'p'\n", encoding="utf-8")
    (tmp_path / "helpers.py").write_text(HELPERS, encoding="utf-8")
    path = tmp_path / "flow.py"
    path.write_text(
        FLOW
        + f"""

@workflow(inputs={{"data": str}}, outputs={{"res": str}})
def outside() -> None:
    x = {call}


@workflow(inputs={{"data": str}}, outputs={{"res": str}})
def inside() -> None:
    for _ in range(1):
        x = {call}
""",
        encoding="utf-8",
    )
    drawn = _sidecar(path, "outside")
    warned = _sidecar(path, "inside")
    assert ("x" in drawn["nodes"]) == (CALLS[call] is not False)
    assert ("block_not_read" in warned["errors"]) == (CALLS[call] is not False)
    assert drawn["said"].get("x", []) == ([] if CALLS[call] is not None else ["type_not_read"])
