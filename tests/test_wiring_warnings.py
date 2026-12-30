"""What is one queue and one node of a wiring, and the names it is said by.

What a wiring may not be is an error: `tests/test_a_port_has_one_producer.py`
and `tests/test_a_connection_is_held_to_its_ports.py`.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from wfpy import Port, action, connect, run, task, workflow
from wfpy.cli import _load_module
from wfpy.sidecar import _handle_request


def test_two_pairs_that_would_share_a_queue_id_are_refused() -> None:
    @task
    class Up:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            return value

    @workflow(inputs={"A": str}, outputs={"In": str})
    def flow() -> None:
        a, WF = Up(), Up()  # noqa: N806 - the name is the case
        connect("A", a.In)
        connect(a.Out, WF.In)
        connect(a.Out, "In")

    from wfpy.runner import _build_workflow_graph, build_plan

    graph = _build_workflow_graph(flow._wfpy_workflow)
    with pytest.raises(ValueError, match=r"one queue id, 'a\.Out-->WF\.In'"):
        build_plan(graph, flow._wfpy_workflow)


MORE = """\
from wfpy import Port, action, connect, guard, if_, loop, task, workflow


@task
class Src:
    value: int

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: False)
    def go(self):
        return self.value


@task
class Pass:
    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x


@task
class Reads:
    class Ports:
        In = Port[int](direction="in")
        Also = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x


@workflow(outputs={"Output": int, "Other": int})
def samename():
    a = Src(value=1); b = Src(value=2)
    cond = if_(True)
    with cond.then:
        p = Pass()
        connect(a.Out, p.In)
        connect(p.Out, "Output")
    with cond.else_:
        p = Pass()
        connect(b.Out, p.In)
        connect(p.Out, "Other")


@workflow(outputs={"Output": int, "Other": int})
def rebound():
    a = Src(value=1); b = Src(value=2)
    p = Pass()
    connect(a.Out, p.In)
    connect(p.Out, "Output")
    p = Pass()
    connect(b.Out, p.In)
    connect(p.Out, "Other")


@workflow(outputs={"Output": int})
def twoloops():
    p = Reads()
    l1 = loop([1, 2])
    with l1:
        connect(l1.item, p.In)
    l2 = loop([10, 20])
    with l2:
        connect(l2.item, p.Also)
    connect(p.Out, "Output")


@workflow(outputs={"Output": int})
def anonymous():
    p = Reads()
    connect(Src(value=1).Out, p.In)
    connect(Src(value=2).Out, p.Also)
    connect(p.Out, "Output")

"""


@pytest.fixture
def more(tmp_path: Path) -> Path:
    path = tmp_path / "more.py"
    path.write_text(MORE, encoding="utf-8")
    return path


@pytest.mark.parametrize("name", ["samename", "rebound"])
def test_one_name_bound_to_two_nodes_is_two_nodes(more: Path, name: str) -> None:
    """Each `p` has one producer: a run builds it, and the sidecar's graph
    says no error on either."""
    from wfpy.runner import _build_workflow_graph

    built = _build_workflow_graph(getattr(_load_module(str(more)), name)._wfpy_workflow)
    assert len(built.connections) == 4
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": name}}
    )
    graph = (answer.diagnostic or {})["graph"]
    assert len(graph["edges"]) == 4
    assert not graph.get("errors")


def test_a_node_made_in_a_connect_has_the_runtime_s_name_in_both(more: Path) -> None:
    """Before, the runtime said `source_1.Out` (here `src_1.Out`) and the
    sidecar's graph `Src(value=2).Out`, with no node of that name."""
    from wfpy.runner import _build_workflow_graph

    built = _build_workflow_graph(_load_module(str(more)).anonymous._wfpy_workflow)
    assert sorted(built.actors) == ["p", "src", "src_1"]
    answer = _handle_request(
        {"file": str(more), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "anonymous"}}
    )
    graph = (answer.diagnostic or {})["graph"]
    assert {n["id"]: n.get("ref") for n in graph["nodes"] if n.get("ref")} == {
        "p": "Reads",
        "src": "Src",
        "src_1": "Src",
    }
    assert [e["edgeId"] for e in graph["edges"]] == [
        "e:n:src:p:Out->n:p:p:In",
        "e:n:src_1:p:Out->n:p:p:Also",
        "e:n:p:p:Out->wf:Output",
    ]


def test_a_control_construct_has_its_body_s_name_in_every_text(more: Path, tmp_path: Path) -> None:
    """Before, the leftovers, the queue ids and the run's records said
    `loop_1.item-->p.In` of the loop the body names `l2`."""
    import json

    from wfpy.runner import _build_workflow_graph, build_plan

    module = _load_module(str(more))
    wf_def = module.twoloops._wfpy_workflow
    plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    assert sorted(q.id for q in plan.all_queues) == [
        "l1.item-->p.In",
        "l2.item-->p.Also",
        "p.Out-->WF.Output",
    ]
    assert sorted(a.name for a in plan.actors) == ["l1", "l2", "p"]
    out = tmp_path / "out"
    run(module.twoloops, out_dir=out, run_id="r")
    trace = json.loads((out / "r" / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert [left["queueId"] for left in trace["leftovers"]] == ["l2.item-->p.Also"]
    from wfpy.graph import export_graph_json

    graph = export_graph_json(_build_workflow_graph(wf_def))["graph"]
    assert sorted(n["label"] for n in graph["nodes"] if n["kind"] == "loop") == ["l1", "l2"]
