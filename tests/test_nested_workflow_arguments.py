"""The arguments a parent's call gives a nested function workflow.

`child(k=5)` inside a parent's body makes a node; the child's body runs when
the plan is built (`runner.build_plan`), and runs with what the call wrote,
for each instance its own. Before, it ran with its defaults and the call's
arguments were dropped without a word: the parent below gave 6, not 15.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, connect, run, task, workflow
from wfpy.graph import export_graph_json
from wfpy.runner import _build_workflow_graph, build_plan


@task
class Times:
    k: int

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def times(self, n: int) -> int:
        return n * self.k


@workflow(inputs={"N": int}, outputs={"Out": int})
def child(k: int = 2) -> None:
    t = Times(k=k)
    connect("N", t.In)
    connect(t.Out, "Out")


@workflow(inputs={"N": int}, outputs={"Out": int})
def by_keyword() -> None:
    c = child(k=5)
    connect("N", c.N)
    connect(c.Out, "Out")


@workflow(inputs={"N": int}, outputs={"Out": int})
def by_position() -> None:
    c = child(5)
    connect("N", c.N)
    connect(c.Out, "Out")


@workflow(inputs={"N": int}, outputs={"A": int, "B": int})
def two_instances() -> None:
    a, b = child(k=3), child(k=7)
    connect("N", a.N)
    connect("N", b.N)
    connect(a.Out, "A")
    connect(b.Out, "B")


@workflow(inputs={"N": int}, outputs={"Out": int})
def middle(k: int, extra: int = 1) -> None:
    inner = child(k=k * extra)
    connect("N", inner.N)
    connect(inner.Out, "Out")


@workflow(inputs={"N": int}, outputs={"Out": int})
def two_deep() -> None:
    m = middle(5, extra=2)
    connect("N", m.N)
    connect(m.Out, "Out")


def test_a_keyword_argument_is_the_one_the_child_runs_with(tmp_path: Path) -> None:
    assert run(by_keyword, {"N": 3}, out_dir=tmp_path) == {"Out": [15]}


def test_a_positional_argument_is_the_one_the_child_runs_with(tmp_path: Path) -> None:
    assert run(by_position, {"N": 3}, out_dir=tmp_path) == {"Out": [15]}


def test_two_instances_of_one_child_keep_their_own_arguments(tmp_path: Path) -> None:
    assert run(two_instances, {"N": 2}, out_dir=tmp_path) == {"A": [6], "B": [14]}


def test_arguments_reach_a_child_two_levels_down(tmp_path: Path) -> None:
    assert run(two_deep, {"N": 3}, out_dir=tmp_path) == {"Out": [30]}


def test_a_child_run_on_its_own_takes_its_defaults(tmp_path: Path) -> None:
    assert run(child, {"N": 3}, out_dir=tmp_path) == {"Out": [6]}


@pytest.mark.parametrize(
    ("call", "message"),
    [
        (lambda: child(z=1), r"^child\(\) got unexpected parameter\(s\): 'z'$"),
        (lambda: child(k=1, y=2, x=3), r"^child\(\) got unexpected parameter\(s\): 'x', 'y'$"),
        (lambda: child(1, 2), r"^child\(\) takes 1 positional parameter\(s\) but 2 were given$"),
        (lambda: child(1, k=2), r"^child\(\) got more than one value for parameter 'k'$"),
        (lambda: middle(), r"^middle\(\) missing required parameter 'k'$"),
    ],
)
def test_a_call_the_child_does_not_take_is_refused_when_the_graph_is_built(
    call: Any, message: str
) -> None:
    @workflow(inputs={"N": int}, outputs={"Out": int})
    def parent() -> None:
        c = call()
        connect("N", c.N)
        connect(c.Out, "Out")

    with pytest.raises(TypeError, match=message):
        _build_workflow_graph(parent._wfpy_workflow)


def _graph(wf: Any) -> dict[str, Any]:
    return export_graph_json(_build_workflow_graph(wf._wfpy_workflow))["graph"]


def test_the_graph_says_the_arguments_of_a_nested_workflow_as_a_task_s() -> None:
    [node] = [n for n in _graph(two_deep)["nodes"] if n["kind"] == "workflow"]
    assert node["meta"]["parameters"] == [
        {"name": "k", "kind": "value", "type": "int", "value": "5", "expression": "5"},
        {"name": "extra", "kind": "value", "type": "int", "value": "2", "expression": "2"},
    ]
    assert node["meta"]["definitionParams"] == [
        {"name": "k", "kind": "value", "type": "int"},
        {"name": "extra", "kind": "value", "type": "int", "defaultValue": "1"},
    ]
    # A child whose `def` takes no parameter says none, as before.
    flow_nodes = _graph(_no_parameters)["nodes"]
    [plain] = [n for n in flow_nodes if n["kind"] == "workflow"]
    assert "parameters" not in plain["meta"]


@workflow(inputs={"N": int}, outputs={"Out": int})
def _plain_child() -> None:
    t = Times(k=4)
    connect("N", t.In)
    connect(t.Out, "Out")


@workflow(inputs={"N": int}, outputs={"Out": int})
def _no_parameters() -> None:
    c = _plain_child()
    connect("N", c.N)
    connect(c.Out, "Out")


def test_the_hierarchy_elaborates_each_instance_with_its_own_arguments() -> None:
    from wfpy._hierarchy_export import export_hierarchy

    hierarchy = export_hierarchy(two_instances._wfpy_workflow)["hierarchy"]
    given = {}
    for entry in hierarchy["children"]:
        [times] = [n for n in entry["graph"]["graph"]["nodes"] if n["kind"] == "internal"]
        [k] = [p for p in times["meta"]["parameters"] if p["name"] == "k"]
        given[entry["path"][-1]] = k["value"]
    assert given == {"a": "3", "b": "7"}


def test_a_sub_plan_is_built_with_the_arguments() -> None:
    plan = build_plan(_build_workflow_graph(two_deep._wfpy_workflow), two_deep._wfpy_workflow)
    [m] = [a for a in plan.actors if a.name == "m"]
    [inner] = [a for a in m.sub_plan.actors if a.name == "inner"]
    [t] = [a for a in inner.sub_plan.actors if a.name == "t"]
    assert t.instance.k == 10


class _Gate:
    broken = True


@task
class Gate:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, n: int) -> int:
        if _Gate.broken:
            raise ValueError("gate is broken")
        return n


@workflow(inputs={"N": int}, outputs={"Out": int})
def gated_child(k: int = 2) -> None:
    g, t = Gate(), Times(k=k)
    connect("N", g.In)
    connect(g.Out, t.In)
    connect(t.Out, "Out")


@workflow(inputs={"N": int}, outputs={"Out": int})
def gated() -> None:
    c = gated_child(k=5)
    connect("N", c.N)
    connect(c.Out, "Out")


def test_a_resumed_run_builds_the_child_with_the_same_arguments(tmp_path: Path) -> None:
    _Gate.broken = True
    try:
        with pytest.raises(ValueError, match="gate is broken"):
            run(gated, {"N": 3}, out_dir=tmp_path, run_id="first", max_workers=1)
        _Gate.broken = False
        outputs = run(gated, out_dir=tmp_path, run_id="second", resume_from=str(tmp_path / "first"))
    finally:
        _Gate.broken = True
    assert outputs == {"Out": [15]}


def test_a_run_replayed_at_each_step_builds_the_child_with_the_same_arguments(
    tmp_path: Path,
) -> None:
    _Gate.broken = False
    try:
        assert run(gated, {"N": 3}, out_dir=tmp_path, run_id="first") == {"Out": [15]}
        steps = json.loads((tmp_path / "first" / "run.wf-queues.json").read_text())["steps"]
        for step in range(len(steps) + 1):
            outputs = run(
                gated,
                out_dir=tmp_path,
                run_id=f"at{step}",
                resume_from=str(tmp_path / "first"),
                at_step=step,
            )
            assert outputs == {"Out": [15]}, step
    finally:
        _Gate.broken = True


def test_the_ide_s_three_readings_agree_on_a_nested_call(tmp_path: Path) -> None:
    """The sidecar's static export says the call's arguments as it says a
    task's (`args`, `kwargs`), and the runtime's graph the same text as each
    parameter's `expression`; an edit of one writes the call."""
    from wfpy.rewrite import RewriteEngine, load_module

    path = tmp_path / "flow.py"
    path.write_text(
        "from wfpy import Port, action, connect, task, workflow\n"
        "\n"
        "@task\n"
        "class Times:\n"
        "    k: int\n"
        "    class Ports:\n"
        '        In = Port[int](direction="in")\n'
        '        Out = Port[int](direction="out")\n'
        '    @action(consumes={"In": 1}, produces={"Out": 1})\n'
        "    def times(self, n: int) -> int:\n"
        "        return n * self.k\n"
        "\n"
        '@workflow(inputs={"N": int}, outputs={"Out": int})\n'
        "def child(k: int = 2) -> None:\n"
        "    t = Times(k=k)\n"
        '    connect("N", t.In)\n'
        '    connect(t.Out, "Out")\n'
        "\n"
        '@workflow(inputs={"N": int}, outputs={"Out": int})\n'
        "def parent() -> None:\n"
        "    c = child(k=5)\n"
        '    connect("N", c.N)\n'
        '    connect(c.Out, "Out")\n',
        encoding="utf-8",
    )
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    static = engine.export_workflow_graph(workflow="parent", include_nested=False)
    [node] = [n for n in static["nodes"] if n.get("ref") == "child"]
    assert (node["args"], node["kwargs"]) == ([], {"k": "5"})

    from wfpy.cli import _load_module

    loaded = _load_module(str(path))
    [drawn] = [n for n in _graph(loaded.parent)["nodes"] if n["kind"] == "workflow"]
    [k] = drawn["meta"]["parameters"]
    assert (k["value"], k["expression"]) == ("5", "5")

    engine.update_node_parameter(workflow="parent", entity="c", parameterName="k", newValue="9")
    assert "    c = child(k=9)\n" in engine.module.code
