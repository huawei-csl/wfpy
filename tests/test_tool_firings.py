"""An external tool with no input is a finite source of files."""

import sys
from pathlib import Path

import pytest

from wfpy import File, Port, action, connect, guard, run, tool, workflow


@pytest.mark.parametrize("max_workers", [1, None])
@pytest.mark.parametrize(("options", "expected"), [({}, 1), ({"fireable_without_input": 3}, 3)])
def test_a_tool_with_no_input_stops_after_its_last_file(tmp_path, max_workers, options, expected):
    calls = tmp_path / "calls"
    # Bound even a broken run: the fourth subprocess fails instead of firing forever.
    script = """
import sys
from pathlib import Path
calls = Path(sys.argv[1])
with calls.open("a") as log:
    log.write("x")
assert calls.stat().st_size <= 3, "tool did not stop firing"
Path(sys.argv[2]).write_text("tick")
"""

    @tool(cmd=sys.executable, args=["-c", script, str(calls), "{out.Out}"], **options)
    class Make:
        class Ports:
            Out = Port[File](direction="out", ext=".txt")

    @workflow(outputs={"Out": File(ext=".txt")})
    def wf():
        connect(Make().Out, "Out")

    outputs = run(wf, out_dir=tmp_path / "runs", max_workers=max_workers)
    assert calls.read_text() == "x" * expected
    assert [Path(p).read_text() for p in outputs["Out"]] == ["tick"] * expected


@pytest.mark.parametrize("count", [0, -1])
def test_a_tool_without_input_needs_a_positive_count(count):
    with pytest.raises(TypeError, match="Make: fireable_without_input"):

        @tool(cmd="echo", fireable_without_input=count)
        class Make:
            pass


@pytest.mark.parametrize("decorate", [action, guard(lambda self: False)])
def test_a_tool_rejects_unused_actions_and_guards(decorate):
    with pytest.raises(TypeError, match="@task"):

        @tool(cmd="echo")
        class Make:
            @decorate
            def go(self):
                pass


def test_graph_shows_the_tool_firing_count():
    from wfpy.graph import WorkflowGraph, export_graph_json

    @tool(cmd="echo", fireable_without_input=3)
    class Make:
        class Ports:
            Out = Port[File](direction="out", ext=".txt")

    graph = WorkflowGraph("wf")
    with graph:
        Make()

    (node,) = export_graph_json(graph)["graph"]["nodes"]
    annotation = next(a for a in node["meta"]["definitionAnnotations"] if a["name"] == "tool")
    assert {"name": "fireableWithoutInput", "value": "3"} in annotation["arguments"]
