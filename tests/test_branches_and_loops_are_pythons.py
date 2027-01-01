"""A branch of a workflow is Python's own ``if``, and a loop Python's own ``for``.

A workflow is a network, and its body runs when the network is built: what is
under ``if fast:`` is made where the workflow's arguments say so, and what is
under ``for i in range(n):`` once for each item. ``if_()`` and ``loop()`` are
gone, and a call of either is refused in words that say what to write.
"""

from __future__ import annotations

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
    step = Praise()
    connect("Text", step.In)
    c = if_(step.Out)
    connect(step.Out, "Result")


@workflow(inputs={"Text": str}, outputs={"Result": str})
def a_loop():
    step = Praise()
    connect("Text", step.In)
    each = loop([1, 2, 3])
    connect(step.Out, "Result")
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
