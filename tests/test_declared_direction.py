"""The direction a port declares is its side, whatever the port is called.

`Report = Port[str](direction="in")` is an input: for an inferred `action`,
for what is said of one, and for the outputs of a workflow class. The names
that make an output (`out`, `output`, `result`, `report`, `summary`) are read
for a port that states no side alone (`types.port_side`).
"""

from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy.cli import _find_workflows, _load_module
from wfpy.sidecar import _handle_request

TASK = """
from wfpy import File, Port, connect, task, workflow


@task
class Up:
    class Ports:
        PORTS

    def action(self, given)RETURNS:
        return given.upper()


@workflow(inputs={"Given": str}, outputs={"Said": str})
def flow():
    up = Up()
    connect("Given", up.TAKES)
    connect(up.GIVES, "Said")
"""

NAMES = ["Out", "Output", "result", "Report", "SUMMARY"]


def _flow(path: Path, name: str = "flow") -> Any:
    return _find_workflows(_load_module(str(path)))[name]


def _task(folder: Path, ports: list[str], takes: str, gives: str, returns: str = " -> str") -> Path:
    path = folder / "sides.py"
    text = TASK.replace("PORTS", "\n        ".join(ports)).replace("RETURNS", returns)
    path.write_text(text.replace("TAKES", takes).replace("GIVES", gives), encoding="utf-8")
    return path


@pytest.mark.parametrize("name", NAMES)
@pytest.mark.parametrize("by", ["attribute", "name"])
def test_an_input_named_as_an_output_is_consumed(tmp_path: Path, name: str, by: str) -> None:
    attr, keyword = (name, "") if by == "attribute" else ("Text", f', name="{name}"')
    path = _task(
        tmp_path,
        [f'{attr} = Port[str](direction="in"{keyword})', 'Done = Port[str](direction="out")'],
        attr,
        "Done",
    )

    out = run(_flow(path), {"Given": "a"}, out_dir=tmp_path / "out")

    assert out == {"Said": ["A"]}
    (trace,) = (tmp_path / "out").rglob("run.wf-queues.json")
    assert json.loads(trace.read_text(encoding="utf-8"))["leftovers"] == []


@pytest.mark.parametrize(
    ("ports", "consumes", "produces"),
    [
        pytest.param(
            ['Report = Port[str](direction="in")', 'Text = Port[str](direction="in")'],
            {"Report": 1},
            {},
            id="the arguments are the inputs in their order",
        ),
        pytest.param(
            ["Report = Port[str]()", "Text = Port[str]()"],
            {"Text": 1},
            {"Report": 1},
            id="the name decides for a port with no direction",
        ),
        pytest.param(
            ['Report = Port[str](direction="output")', 'Text = Port[str](direction="input")'],
            {"Text": 1},
            {"Report": 1},
            id="and for a direction that is neither",
        ),
        pytest.param(
            ['Text = Port[str](direction="out")', 'Report = Port[str](direction="in")'],
            {"Report": 1},
            {"Text": 1},
            id="each the other's word",
        ),
    ],
)
@pytest.mark.filterwarnings("ignore:.*a port declared without direction")
def test_what_an_inferred_action_takes_and_gives(
    tmp_path: Path, ports: list[str], consumes: dict[str, int], produces: dict[str, int]
) -> None:
    path = _task(tmp_path, ports, "Text", "Report")

    (action,) = _load_module(str(path)).Up._wfpy_meta.actions

    assert (action.consumes, action.produces) == (consumes, produces)


def test_what_is_said_of_an_inferred_action_names_its_sides(tmp_path: Path) -> None:
    """The runtime's warning, and the sidecar's on the node, in one text."""
    path = _task(
        tmp_path,
        ['Report = Port[str](direction="in")', 'Done = Port[str](direction="out")'],
        "Report",
        "Done",
        returns="",
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _load_module(str(path))
    (said,) = [str(w.message) for w in caught]
    assert '@action(consumes={"Report": 1}, produces={"Done": 1})' in said

    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    nodes = (answer.diagnostic or {})["graph"]["nodes"]
    (node,) = [n for n in nodes if n["id"] == "up"]
    assert [d["message"] for d in node["metadata"]["diagnostics"]] == [said]


def test_a_sink_whose_input_is_named_as_an_output_drops_no_token(tmp_path: Path) -> None:
    """It has no output: what its action returns was meant for nobody."""
    path = _task(tmp_path, ['Report = Port[str](direction="in")'], "Report", "Report", returns="")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _load_module(str(path))
    assert caught == []


def test_an_input_named_as_an_output_is_no_source_of_an_inferred_action(tmp_path: Path) -> None:
    """A connection from it would carry nothing, so `connect` refuses it."""
    ports = ['Report = Port[str](direction="in")', 'Text = Port[str](direction="out")']
    path = _task(tmp_path, ports, "Report", "Text")
    before = path.read_text(encoding="utf-8")
    ends = {
        "from_port": {"type": "actor", "actor": "up", "port": "Report"},
        "to_port": {"type": "workflow", "name": "Also"},
    }
    for op in ("checkConnection", "connect"):
        request = {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **ends}}
        answer = _handle_request(request)
        code = (answer.diagnostic or {}).get("code")
        assert (answer.status, code) == ("error", "invalid_source_direction")
    assert path.read_text(encoding="utf-8") == before


CLASS = """
from wfpy import File, Port, workflow


@workflow
class flow:
    class Ports:
        Made = Port[File](direction="out", name="Report", ext=".md")
        Given = Port[str](direction="in", name="Report")

    connections = [("Report", "Report")]
"""


def test_an_input_of_a_workflow_class_is_not_read_for_its_output(tmp_path: Path) -> None:
    """Of an input and an output of one name, the output's file is written as
    the output declares it."""
    path = tmp_path / "boxed.py"
    path.write_text(CLASS, encoding="utf-8")
    given = tmp_path / "given.txt"
    given.write_text("text", encoding="utf-8")

    run(_flow(path), {"Report": str(given)}, out_dir=tmp_path / "out")

    (made,) = (tmp_path / "out").rglob("*Report*.md")
    assert made.read_text(encoding="utf-8") == "text"
