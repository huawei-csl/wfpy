"""A branch of a workflow is Python's own ``if``, and a loop Python's own ``for``.

A workflow is a network, and its body runs when the network is built: what is
under ``if fast:`` is made where the workflow's arguments say so, and what is
under ``for i in range(n):`` once for each item. ``if_()`` and ``loop()`` are
gone, and a call of either is refused in words that say what to write.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import run
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _load_module
from wfpy.graph import ControlRefused, if_gone_message, loop_gone_message
from wfpy.runner import _build_workflow_graph, build_plan
from wfpy.sidecar import _handle_request

FILE = """\
from wfpy import Port, action, connect, if_, loop, task, workflow


@task
class Shorten:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def cut(self, text):
        return text[:5]


@task
class Praise:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def praise(self, text):
        return text + "!"


@workflow(inputs={"Text": str}, outputs={"Result": str})
def branch(limit: int = 5, fast: bool = True):
    if fast and limit > 3:
        short = Shorten()
        connect("Text", short.In)
        connect(short.Out, "Result")
    else:
        loud = Praise()
        connect("Text", loud.In)
        connect(loud.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def chain(n: int = 3):
    stages = [Praise() for _ in range(n)]
    connect("Text", stages[0].In)
    for i in range(n - 1):
        connect(stages[i].Out, stages[i + 1].In)
    connect(stages[-1].Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Short": str, "Loud": str, "Long": str})
def parent():
    short, loud, five = branch(), branch(limit=2), chain(n=5)
    for child in (short, loud, five):
        connect("Text", child.Text)
    connect(short.Result, "Short")
    connect(loud.Result, "Loud")
    connect(five.Result, "Long")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def joined(fast: bool = True):
    last = Praise()
    if fast:
        first = Shorten()
        connect(first.Out, last.In)
    else:
        first = Praise()
        connect(first.Out, last.In)
    connect("Text", first.In)
    connect(last.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def an_if_():
    step, last = Praise(), Praise()
    connect("Text", step.In)
    c = if_(step.Out)
    with c.then:
        short = Shorten()
        connect(step.Out, short.In)
        connect(short.Out, c.from_then)
    given = c.result
    connect(given, last.In)
    connect(c.then.Out, last.In)
    connect(last.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def a_loop():
    step, last = Praise(), Praise()
    connect("Text", step.In)
    each = loop([1, 2, 3])
    with each:
        connect(each.item, last.In)
    connect(last.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def a_loop_named_by_its_with():
    step, last = Praise(), Praise()
    connect("Text", step.In)
    with loop([1, 2, 3]) as each:
        connect(each.item, last.In)
    connect(last.Out, "Result")


def choose(step):
    return if_(step.Out)


@workflow(inputs={"Text": str}, outputs={"Result": str})
def by_a_helper():
    step, last = Praise(), Praise()
    connect("Text", step.In)
    chosen = choose(step)
    connect(chosen.result, last.In)
    connect(last.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def one_that_may_not_run(fast: bool = False):
    step, last = Praise(), Praise()
    connect("Text", step.In)
    if fast:
        c = if_(step.Out)
    connect(last.Out, "Result")
"""


@pytest.fixture
def path(tmp_path: Path) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(FILE, encoding="utf-8")
    return path


def _kinds(graph: Any) -> list[str]:
    """The classes of the nodes that the network has."""
    return [type(record.instance).__name__ for record in graph.actors.values()]


#: Each construct that is gone: its workflow, its call, and what is said of it.
GONE = {
    "if_": ("an_if_", "c = if_(step.Out)", if_gone_message),
    "loop": ("a_loop", "each = loop([1, 2, 3])", loop_gone_message),
    "loop in a with": (
        "a_loop_named_by_its_with",
        "with loop([1, 2, 3]) as each:",
        loop_gone_message,
    ),
    "if_ in a helper": ("by_a_helper", "return if_(step.Out)", if_gone_message),
}


@pytest.mark.parametrize("name", GONE)
def test_a_call_of_a_construct_says_what_to_write(path: Path, name: str) -> None:
    flow, call, message = GONE[name]
    line = [text.strip() for text in FILE.splitlines()].index(call) + 1
    said = message({"file": str(path), "line": line})
    assert f"See line {line} of flow.py." in said
    with pytest.raises(ControlRefused) as refused:
        run(getattr(_load_module(str(path)), flow), {"Text": "a"}, out_dir=path.parent / "out")
    assert told_to_the_person(refused.value) == str(refused.value) == said
    assert not (path.parent / "out").exists()

    env = {**os.environ, "PYTHONPATH": str(Path(wfpy.__file__).resolve().parents[1])}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "run", "flow.py", "--workflow", flow, "-i", "Text=a"],
        capture_output=True,
        text=True,
        env=env,
        cwd=path.parent,
        timeout=120,
    )
    assert done.returncode == 1, done.stderr
    assert done.stderr.splitlines()[-1] == f"Error: {said}"
    assert "Traceback" not in done.stderr


def _sidecars(path: Path, flow: str) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """The nodes, the edges and what is said of them, as the sidecar reads the
    source: the labels, and each error as its severity, line and words."""
    args = {"workflow": flow}
    reply = _handle_request({"file": str(path), "op": "wfpy.exportGraph", "args": args})
    graph = reply.diagnostic["graph"]
    said = [(e["severity"], e["location"]["line"], e["message"]) for e in graph.get("errors", [])]
    about = [n for n in graph["nodes"] if (n.get("metadata") or {}).get("diagnostics")]
    return [n["id"] for n in graph["nodes"]], graph["edges"], {"graph": said, "nodes": about}


def _plans(path: Path, flow: str) -> tuple[list[str], list[dict[str, Any]], dict[str, Any]]:
    """The same of `wfpy plan --format graph --best-effort`."""
    env = {**os.environ, "PYTHONPATH": str(Path(wfpy.__file__).resolve().parents[1])}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.cli", "plan", path.name, "--workflow", flow]
        + ["--format", "graph", "--best-effort"],
        capture_output=True,
        text=True,
        env=env,
        cwd=path.parent,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    document = json.loads(done.stdout)
    graph = document["graph"]
    said = [
        (e.get("severity", "error"), e["line"], e["message"]) for e in document.get("errors", [])
    ]
    about = [n for n in graph["nodes"] if (n.get("meta") or {}).get("diagnostics")]
    return [n["label"] for n in graph["nodes"]], graph["edges"], {"graph": said, "nodes": about}


#: The line that keeps a file from being imported, which a drawing says too.
NO_IMPORT = "import nothing_of_this_name\n"


@pytest.mark.parametrize("drawing", ["sidecar", "best-effort", "does-not-import"])
@pytest.mark.parametrize("name", GONE)
def test_a_drawing_says_the_call_in_the_words_of_the_run(
    path: Path, name: str, drawing: str
) -> None:
    """One error, at the line of the call, and nothing of the lines that fail
    only because it gave nothing (`with c.then:`, `c.result`). No part of the
    construct is drawn, and the nodes and the connections beside it are."""
    flow, call, message = GONE[name]
    if drawing == "does-not-import":
        path.write_text(FILE + NO_IMPORT, encoding="utf-8")
    line = [text.strip() for text in FILE.splitlines()].index(call) + 1
    nodes, edges, said = (_sidecars if drawing == "sidecar" else _plans)(path, flow)
    of_the_call = ("error", line, message({"file": str(path), "line": line}))
    found = [one for one in said["graph"] if "nothing_of_this_name" not in one[2]]
    assert (found, said["nodes"]) == ([of_the_call], [])
    assert len(said["graph"]) == (2 if drawing == "does-not-import" else 1)
    assert {"step", "last"} <= set(nodes)
    assert not {"c", "each", "given", "chosen", "if", "loop"} & set(nodes)
    # Those of the node `short`, in the block of `c.then`, are the source's.
    beside = 3 if name == "if_" and drawing != "best-effort" else 2
    assert len(edges) == beside


def test_a_call_that_a_run_may_not_make_is_a_warning_of_the_source(path: Path) -> None:
    assert _build_workflow_graph(_load_module(str(path)).one_that_may_not_run._wfpy_workflow)
    line = FILE.splitlines().index("        c = if_(step.Out)") + 1
    said = if_gone_message({"file": str(path), "line": line})
    assert _sidecars(path, "one_that_may_not_run")[2]["graph"] == [("warning", line, said)]
    path.write_text(FILE + NO_IMPORT, encoding="utf-8")
    assert ("warning", line, said) in _plans(path, "one_that_may_not_run")[2]["graph"]


def test_an_if_makes_the_nodes_of_the_side_it_takes(path: Path) -> None:
    """Over the workflow's arguments, which have their defaults in a run."""
    flow = _load_module(str(path)).branch
    graph = _build_workflow_graph(flow._wfpy_workflow)
    assert (list(graph.actors), _kinds(graph)) == (["short"], ["Shorten"])
    assert len(graph.connections) == 2
    given = run(flow, {"Text": "a long text"}, out_dir=path.parent / "out")
    assert given == {"Result": ["a lon"]}


def test_a_for_makes_its_nodes_once_for_each_item(path: Path) -> None:
    flow = _load_module(str(path)).chain
    graph = _build_workflow_graph(flow._wfpy_workflow)
    assert _kinds(graph) == ["Praise"] * 3
    assert len(graph.connections) == 4
    assert run(flow, {"Text": "a"}, out_dir=path.parent / "out") == {"Result": ["a!!!"]}


def test_a_parents_call_gives_the_arguments_that_an_if_and_a_for_read(path: Path) -> None:
    """Each child's network is built by its own arguments."""
    flow = _load_module(str(path)).parent
    plan = build_plan(_build_workflow_graph(flow._wfpy_workflow), flow._wfpy_workflow)
    made = {
        actor.name: [type(one.instance).__name__ for one in actor.sub_plan.actors]
        for actor in plan.actors
        if actor.sub_plan is not None
    }
    assert made == {"short": ["Shorten"], "loud": ["Praise"], "five": ["Praise"] * 5}
    given = run(flow, {"Text": "a long text"}, out_dir=path.parent / "out")
    assert given == {
        "Short": ["a lon"],
        "Loud": ["a long text!"],
        "Long": ["a long text!!!!!"],
    }


def test_a_producer_in_each_side_of_an_if_is_one_producer_of_a_port(path: Path) -> None:
    """One side alone is in the network, so the port has one connection."""
    flow = _load_module(str(path)).joined
    graph = _build_workflow_graph(flow._wfpy_workflow)
    assert sorted(_kinds(graph)) == ["Praise", "Shorten"]
    assert len(graph.connections) == 3
    given = run(flow, {"Text": "a long text"}, out_dir=path.parent / "out")
    assert given == {"Result": ["a lon!"]}
