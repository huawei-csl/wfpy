"""A node belongs to one graph, and a connection joins ports of the graph
being built.

The graph being built is the graph of the workflow whose body runs; an
``if_``'s branches and a ``loop``'s body are scopes of that graph, not
graphs of their own, so a node of the enclosing body is used in them as
anywhere in it. A sub-workflow's body builds a graph of its own, when the
parent's plan is built.

Before, ``connect()`` registered a node of another graph in the graph being
built: a sub-workflow handed a parent's node in a dataclass (or reaching it
by a closure, a module global, ...) wired the parent's own object, one node
in two plans, and the run's output was wrong without a word
(``{'Direct': [4], 'Out': None}``). A walk of the call's arguments refused
some of it and could never see every holder; it is gone, and the one check
is ``WorkflowGraph.connect`` (with ``register_actor``).
"""

from __future__ import annotations

import dataclasses
import inspect
from pathlib import Path
from typing import Any
from unittest import mock

import pytest

from wfpy import Port, action, connect, if_, loop, run, task, workflow
from wfpy.runner import _build_workflow_graph, build_plan


@task
class Once:
    _fired: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    def go(self) -> int | None:
        if self._fired:
            return None
        self._fired = True
        return 4


@task
class Pass:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, n: int) -> int:
        return n


@dataclasses.dataclass
class Holder:
    node: Any


class Attribute:
    def __init__(self, node: Any) -> None:
        self.inner = node


#: The `connect()` of each child below that takes the parent's node.
_LINES: dict[str, int] = {}


def _here(name: str) -> None:
    frame = inspect.currentframe()
    assert frame is not None and frame.f_back is not None
    _LINES[name] = frame.f_back.f_lineno + 1


@workflow(outputs={"Out": int})
def in_a_dataclass(h: Any = None) -> None:
    p = Pass()
    _here("in_a_dataclass")
    connect(h.node.Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": int})
def in_an_attribute(h: Any = None) -> None:
    p = Pass()
    _here("in_an_attribute")
    connect(h.inner.Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": int})
def in_a_list(h: Any = None) -> None:
    p = Pass()
    _here("in_a_list")
    connect(h[0].Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": int})
def as_a_port(h: Any = None) -> None:
    p = Pass()
    _here("as_a_port")
    connect(h, p.In)
    connect(p.Out, "Out")


@pytest.mark.parametrize(
    ("child", "given"),
    [
        (in_a_dataclass, lambda s: Holder(s)),
        (in_an_attribute, lambda s: Attribute(s)),
        (in_a_list, lambda s: [s]),
        (as_a_port, lambda s: s.Out),
    ],
    ids=["dataclass", "attribute", "list", "port"],
)
def test_a_parent_s_node_in_any_holder_is_refused_at_the_child_s_connect(
    child: Any, given: Any
) -> None:
    @workflow(outputs={"Out": int, "Direct": int})
    def parent() -> None:
        s = Once()
        c = child(given(s))
        connect(s.Out, "Direct")
        connect(c.Out, "Out")

    with pytest.raises(TypeError) as refused:
        _build_workflow_graph(parent._wfpy_workflow)  # the parent's graph
        build_plan(
            _build_workflow_graph(parent._wfpy_workflow), parent._wfpy_workflow
        )  # the child's, built with the plan
    name = child._wfpy_workflow.name
    assert str(refused.value) == (
        f"connect() at {__file__}:{_LINES[name]}: s.Out is a port of a node of parent's "
        f"graph, not of {name}'s, which this connect() builds. A node belongs to the graph "
        "of the workflow body that made it, and a sub-workflow's graph is its own. To take "
        f"a value across, give {name} an input port (@workflow(inputs={{...}})) and, in "
        f"parent, connect the node's port to it: c = {name}(); connect(s.Out, c.In)."
    )


def test_the_run_of_a_parent_handing_its_node_over_is_refused(tmp_path: Path) -> None:
    @workflow(outputs={"Out": int, "Direct": int})
    def parent() -> None:
        s = Once()
        c = in_a_dataclass(Holder(s))
        connect(s.Out, "Direct")
        connect(c.Out, "Out")

    with pytest.raises(TypeError, match=r"s\.Out is a port of a node of parent's graph"):
        run(parent, out_dir=tmp_path)


def test_a_node_held_but_not_connected_by_the_child_runs(tmp_path: Path) -> None:
    """No argument is looked into: only a connection is refused."""

    @workflow(outputs={"Out": int})
    def keeps(h: Any = None) -> None:
        kept = h.node  # a local of the child's that is a parent's node
        assert kept is not None
        s, p = Once(), Pass()
        connect(s.Out, p.In)
        connect(p.Out, "Out")

    @workflow(outputs={"Out": int, "Direct": int})
    def parent() -> None:
        s = Once()
        c = keeps(Holder(s))
        connect(s.Out, "Direct")
        connect(c.Out, "Out")

    assert run(parent, out_dir=tmp_path) == {"Out": [4], "Direct": [4]}
    # The locals of the child's body name only its own nodes: the parent's
    # node keeps its name and is no node of the child's plan.
    plan = build_plan(_build_workflow_graph(parent._wfpy_workflow), parent._wfpy_workflow)
    [c] = [a for a in plan.actors if a.name == "c"]
    assert sorted(a.name for a in plan.actors) == ["c", "s"]
    assert sorted(a.name for a in c.sub_plan.actors) == ["p", "s"]
    [outer] = [a for a in plan.actors if a.name == "s"]
    assert all(a.instance is not outer.instance for a in c.sub_plan.actors)


def test_a_closure_over_the_parent_s_node_is_refused() -> None:
    @workflow(outputs={"Out": int})
    def parent() -> None:
        s = Once()

        @workflow(outputs={"Out": int})
        def inner() -> None:
            p = Pass()
            connect(s.Out, p.In)
            connect(p.Out, "Out")

        c = inner()
        connect(c.Out, "Out")

    graph = _build_workflow_graph(parent._wfpy_workflow)
    with pytest.raises(
        TypeError, match=r"s\.Out is a port of a node of parent's graph, not of inner's"
    ):
        build_plan(graph, parent._wfpy_workflow)


MADE_AT_IMPORT = Once()


@workflow(outputs={"Out": int})
def uses_a_module_node() -> None:
    p = Pass()
    connect(MADE_AT_IMPORT.Out, p.In)
    connect(p.Out, "Out")


@workflow(outputs={"Out": int})
def uses_it_too() -> None:
    connect(MADE_AT_IMPORT.Out, "Out")


@pytest.mark.parametrize("wf", [uses_a_module_node, uses_it_too])
def test_a_node_made_at_import_belongs_to_no_graph(wf: Any) -> None:
    """Before, it was one object in every graph that used it, its state
    kept from one run to the next."""
    for _ in range(2):  # the same every time, not only after a first build
        with pytest.raises(TypeError) as refused:
            _build_workflow_graph(wf._wfpy_workflow)
        assert "Once.Out is a port of a Once node made outside any workflow's body" in str(
            refused.value
        )
        assert f"make it in the body of {wf._wfpy_workflow.name}." in str(refused.value)


KEPT: list[Any] = []


@workflow(outputs={"Out": int})
def keeps_its_node() -> None:
    s = Once()
    KEPT.append(s)
    connect(s.Out, "Out")


@workflow(outputs={"Out": int})
def takes_a_kept_node() -> None:
    connect(KEPT[-1].Out, "Out")


def test_a_node_of_a_graph_built_before_is_refused() -> None:
    KEPT.clear()
    _build_workflow_graph(keeps_its_node._wfpy_workflow)
    with pytest.raises(TypeError, match=r"s\.Out is a port of a node of keeps_its_node's graph"):
        _build_workflow_graph(takes_a_kept_node._wfpy_workflow)


def test_the_same_workflow_builds_and_runs_again(tmp_path: Path) -> None:
    """Each build runs the body again, and its nodes are its own."""
    for i in range(2):
        _build_workflow_graph(keeps_its_node._wfpy_workflow)
        assert run(keeps_its_node, out_dir=tmp_path / str(i)) == {"Out": [4]}


def test_an_if_and_a_loop_body_use_a_node_of_the_enclosing_body(tmp_path: Path) -> None:
    @workflow(outputs={"Then": int, "Each": int})
    def flow() -> None:
        s = Once()
        cond = if_(True)
        with cond.then:
            t = Pass()
            connect(s.Out, t.In)
            connect(t.Out, "Then")
        each = loop([1, 2])
        with each:
            q = Pass()
            connect(each.item, q.In)
            connect(q.Out, each.out)
        connect(each.out, "Each")

    outputs = run(flow, out_dir=tmp_path)
    assert outputs["Then"] == [4]


def test_a_control_construct_of_the_parent_is_refused_in_the_child() -> None:
    @workflow(outputs={"Out": int})
    def parent() -> None:
        each = loop([1, 2])

        @workflow(outputs={"Out": int})
        def inner() -> None:
            p = Pass()
            connect(each.item, p.In)
            connect(p.Out, "Out")

        c = inner()
        connect(c.Out, "Out")

    graph = _build_workflow_graph(parent._wfpy_workflow)
    with pytest.raises(TypeError, match=r"is a port of a control construct of another workflow"):
        build_plan(graph, parent._wfpy_workflow)


def test_a_branch_of_the_parent_s_if_is_refused_in_the_child() -> None:
    @workflow(outputs={"Out": int})
    def parent() -> None:
        cond = if_(True)

        @workflow(outputs={"Out": int})
        def inner() -> None:
            with cond.then:
                p = Once()
                connect(p.Out, "Out")

        c = inner()
        connect(c.Out, "Out")

    graph = _build_workflow_graph(parent._wfpy_workflow)
    with pytest.raises(TypeError, match=r"this if_ or loop was made in parent's body"):
        build_plan(graph, parent._wfpy_workflow)


class Lookalike:
    def __getattr__(self, name: str) -> str:
        return f"attr:{name}"


@workflow(outputs={"Out": int})
def configured(cfg: Any = None) -> None:
    s = Once()
    connect(s.Out, "Out")


@pytest.mark.parametrize(
    "cfg", [mock.MagicMock(), Lookalike()], ids=["magicmock", "getattr-answers-all"]
)
def test_an_object_that_answers_every_name_is_no_node(cfg: Any, tmp_path: Path) -> None:
    """Before, `child(cfg=mock.MagicMock())` was refused as `a node of ...`:
    the marker was read from the instance, whose `__getattr__` answers it."""

    @workflow(outputs={"Out": int})
    def parent() -> None:
        c = configured(cfg=cfg)
        connect(c.Out, "Out")

    assert run(parent, out_dir=tmp_path) == {"Out": [4]}


def test_a_module_global_that_answers_every_name_is_no_workflow() -> None:
    import types

    from wfpy.cli import _find_workflows

    module = types.ModuleType("m")
    module.cfg = mock.MagicMock()  # type: ignore[attr-defined]
    module.look = Lookalike()  # type: ignore[attr-defined]
    module.flow = configured  # type: ignore[attr-defined]
    assert _find_workflows(module) == {"flow": configured}
    with pytest.raises(TypeError, match="is not a @workflow-decorated function or class"):
        run(mock.MagicMock())
