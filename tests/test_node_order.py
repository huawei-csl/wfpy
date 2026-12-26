"""A workflow's graph lists its nodes in the order its body makes them.

The workflow's own inputs, then its outputs, then each node and each `if_`
or `loop` in the order the body makes it, whatever it is named and whenever
it is renamed: in the runtime's export (`wfpy plan --format graph`, the
hierarchy's graph of a nested instance), in the sidecar's static export, and
in the document of a file that does not import; and the plan (the scheduler's
round) has the same order. Before, a node the body names otherwise than its
class's default (`first = Copy()`, default `copy`) was renamed at the body's
return and moved to the end of the runtime's table, and an `if_` or a `loop`
came before every node.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy.sidecar import _handle_request

ROOT = Path(__file__).resolve().parent.parent

ORDER = """\
from wfpy import Port, action, agent, connect, if_, loop, task, workflow


@task
class Copy:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def copy(self, x: str) -> str:
        return x


@agent(prompt="Say {in.In}.", transport="mock", mock_outputs={"Out": "said"})
class Speaker:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def child() -> None:
    inner = Copy()
    connect("X", inner.In)
    connect(inner.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def renamed_inside() -> None:
    second = Copy()
    speaker = Speaker()
    connect("X", second.In)
    connect(second.Out, speaker.In)
    connect(speaker.Out, "Out")


def helper():
    return Copy()


@workflow(inputs={"X": str}, outputs={"Out": str})
def renamed_task() -> None:
    first = Copy()
    speaker = Speaker()
    connect("X", first.In)
    connect(first.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def nested_first() -> None:
    nested = child()
    speaker = Speaker()
    connect("X", nested.X)
    connect(nested.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def nested_named_as_default() -> None:
    child_1 = child()
    speaker = Speaker()
    connect("X", child_1.X)
    connect(child_1.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def with_if() -> None:
    first = Copy()
    speaker = Speaker()
    connect("X", first.In)
    cond = if_(True)
    with cond.then:
        yes = Copy()
        connect(first.Out, yes.In)
        connect(yes.Out, speaker.In)
    with cond.else_:
        no = Copy()
        connect(first.Out, no.In)
    last = Copy()
    connect(speaker.Out, last.In)
    connect(last.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def with_loop() -> None:
    first = Copy()
    speaker = Speaker()
    connect("X", first.In)
    stream = loop(["a", "b"])
    with stream:
        each = Copy()
        connect(stream.item, each.In)
        connect(each.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def with_helper() -> None:
    first = Copy()
    speaker = Speaker()
    made = helper()
    connect("X", first.In)
    connect(first.Out, made.In)
    connect(made.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def two_names() -> None:
    p = Copy()
    speaker = Speaker()
    q = p
    connect("X", q.In)
    connect(p.Out, speaker.In)
    connect(speaker.Out, "Out")


@workflow(inputs={"X": str}, outputs={"Out": str})
def nested_renamed_inside() -> None:
    speaker = Speaker()
    inside = renamed_inside()
    connect("X", speaker.In)
    connect(speaker.Out, inside.X)
    connect(inside.Out, "Out")
"""

# What each body makes, in its order, after the workflow's own ports.
EXPECTED: dict[str, list[str]] = {
    "renamed_task": ["first", "speaker"],
    "nested_first": ["nested", "speaker"],
    "nested_named_as_default": ["child_1", "speaker"],
    "renamed_inside": ["second", "speaker"],
    "with_if": ["first", "speaker", "cond", "yes", "no", "last"],
    "with_loop": ["first", "speaker", "stream", "each"],
    "with_helper": ["first", "speaker", "made"],
    "two_names": ["p", "speaker"],
    "nested_renamed_inside": ["speaker", "inside"],
}
PORTS = ["wf:input:X", "wf:output:Out"]


def _plan(path: Path, workflow: str, *flags: str) -> dict[str, Any]:
    done = subprocess.run(
        [
            sys.executable,
            "-m",
            "wfpy.cli",
            "plan",
            str(path),
            "-w",
            workflow,
            "--format",
            "graph",
            *flags,
        ],
        capture_output=True,
        text=True,
        cwd=str(path.parent),
        env={**__import__("os").environ, "PYTHONPATH": str(ROOT / "src")},
    )
    assert done.returncode == 0, done.stderr
    document: dict[str, Any] = json.loads(done.stdout)
    return document


def _names(document: dict[str, Any]) -> list[str]:
    """Each node of a graph document by its name: a node's id ends in it, a
    control construct's is its label."""
    names = []
    for node in document["graph"]["nodes"]:
        if node["kind"] in ("if", "loop"):
            names.append(node["label"])
        elif node["id"].startswith("node:"):
            names.append(node["id"].rsplit(":", 1)[-1])
        else:
            names.append(node["id"])
    return names


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("order")
    good = folder / "good.py"
    good.write_text(ORDER, encoding="utf-8")
    broken = folder / "broken.py"
    broken.write_text("import not_a_module_of_this_test\n" + ORDER, encoding="utf-8")
    return good, broken


@pytest.mark.parametrize("workflow", sorted(EXPECTED))
def test_the_runtime_s_graph_lists_the_nodes_as_the_body_makes_them(
    files: tuple[Path, Path], workflow: str
) -> None:
    good, _broken = files
    assert _names(_plan(good, workflow)) == PORTS + EXPECTED[workflow]


@pytest.mark.parametrize("workflow", sorted(EXPECTED))
def test_a_file_that_does_not_import_lists_them_alike(
    files: tuple[Path, Path], workflow: str
) -> None:
    _good, broken = files
    document = _plan(broken, workflow, "--best-effort")
    assert document["partial"] is True
    assert _names(document) == PORTS + EXPECTED[workflow]


@pytest.mark.parametrize("workflow", sorted(EXPECTED))
def test_the_sidecar_s_graph_lists_them_alike(files: tuple[Path, Path], workflow: str) -> None:
    good, _broken = files
    answer = _handle_request(
        {"file": str(good), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": workflow}}
    )
    assert answer.diagnostic is not None
    ids = [node["id"] for node in answer.diagnostic["graph"]["nodes"]]
    assert ids == PORTS + EXPECTED[workflow]


@pytest.mark.parametrize("workflow", sorted(EXPECTED))
def test_the_plan_s_round_is_the_same_order(files: tuple[Path, Path], workflow: str) -> None:
    from wfpy.cli import _find_workflows, _load_module
    from wfpy.runner import _build_workflow_graph, build_plan

    good, _broken = files
    wf = _find_workflows(_load_module(str(good)))[workflow]._wfpy_workflow
    graph = _build_workflow_graph(wf)
    assert [actor.name for actor in build_plan(graph, wf).actors] == EXPECTED[workflow]
    # The graph's own table, which `summary()` and the exports read.
    controls = {record.node_id: record.name for record in graph.control_nodes.values()}
    made = [controls.get(name, name) for _kind, name in graph._creation_order]
    assert made == EXPECTED[workflow]
    assert list(graph.actors) == [n for n in EXPECTED[workflow] if n not in controls.values()]


def test_a_nested_instance_s_graph_lists_its_own_nodes_as_its_body_makes_them(
    files: tuple[Path, Path],
) -> None:
    """`wfpy plan --hierarchy`: the graph of `inside` (a `renamed_inside`)."""
    from wfpy._hierarchy_export import export_hierarchy
    from wfpy.cli import _find_workflows, _load_module

    good, _broken = files
    wf = _find_workflows(_load_module(str(good)))["nested_renamed_inside"]._wfpy_workflow
    exported = export_hierarchy(wf)
    assert _names(exported) == PORTS + EXPECTED["nested_renamed_inside"]
    [inside] = exported["hierarchy"]["children"]
    assert inside["path"] == ["inside"]
    assert _names(inside["graph"]) == PORTS + EXPECTED["renamed_inside"]
