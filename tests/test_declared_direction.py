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
from wfpy._node_rules import NodeRuleBroken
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


# ── What a run that changed says ──────────────────────────────────────
#
# A file written before the declared direction was the side runs, and may
# give less than it did: the class, the run and the drawing say so.

FLOW = """
from wfpy import Port, action, connect, task, workflow


@task
class T:
    class Ports:
        PORTS

    ACTION


@task
class Upper:
    class Ports:
        X = Port[str](direction="in")
        Y = Port[str](direction="out")

    def action(self, X: str) -> str:
        return X.upper()


@workflow(inputs={"Go": str, "Two": str}, outputs={"S": str, "R": str})
def flow():
    t = T()
    LINES
"""
IN, REPORT = 'In = Port[str](direction="in")', 'Report = Port[str](direction="in")'
OUT = 'Out = Port[str](direction="out")'
TAKES_ONE = 'def action(self, In) -> str:\n        return In + "r"'
GIVES_NONE = "def action(self, In) -> None:\n        self.seen = In"


def _changed(folder: Path, ports: list[str], lines: list[str], action: str = TAKES_ONE) -> Path:
    path = folder / "changed.py"
    text = FLOW.replace("PORTS", "\n        ".join(ports)).replace("ACTION", action)
    path.write_text(text.replace("LINES", "\n    ".join(lines)), encoding="utf-8")
    return path


def _run(path: Path, inputs: dict[str, str]) -> tuple[dict[str, Any], list[tuple[str, int]]]:
    """What a run gives, and what it warns of, each with its line."""
    with warnings.catch_warnings(record=True) as warned:
        warnings.simplefilter("always")
        given = run(_flow(path), inputs, out_dir=path.parent / "out")
    assert all(w.filename == str(path) for w in warned)
    return given, [(str(w.message), w.lineno) for w in warned]


def _drawn(path: Path, node: str) -> list[tuple[str, str, int]]:
    """What the drawing says on a node: the code, the text and the line."""
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok" and answer.diagnostic is not None, answer
    (drawn,) = [n for n in answer.diagnostic["graph"]["nodes"] if n["id"] == node]
    said = (drawn.get("metadata") or {}).get("diagnostics") or []
    return [(one["code"], one["message"], one["location"]["line"]) for one in said]


def _line(path: Path, text: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return next(i for i, line in enumerate(lines, 1) if text in line)


@pytest.mark.parametrize(
    ("ports", "lines", "end", "cure"),
    [
        (
            [IN, REPORT, OUT],
            ['connect("Go", t.In)', 'connect(t.Report, "S")', 'connect(t.Out, "R")'],
            't.Report gives "S"',
            "Connect t.Out instead.",
        ),
        (
            [IN, REPORT, OUT],
            ['connect("Go", t.In)', "u = Upper()", "connect(t.Report, u.X)", 'connect(u.Y, "S")'],
            "t.Report gives u.X",
            "Connect t.Out instead.",
        ),
        (
            [IN, REPORT],
            ['connect("Go", t.In)', 'connect(t.Report, "S")'],
            't.Report gives "S"',
            "T has none: declare one.",
        ),
        (
            [IN, REPORT, OUT, 'Kept = Port[str](direction="out", name="More")'],
            ['connect("Go", t.In)', 'connect(t.Report, "S")', 'connect(t.Out, "R")'],
            't.Report gives "S"',
            "Connect t.Out or t.Kept instead.",
        ),
        (
            [IN, 'Kept = Port[str](direction="in", name="Report")', OUT],
            ['connect("Go", t.In)', 'connect(t.Kept, "S")', 'connect(t.Out, "R")'],
            't.Kept gives "S"',
            "Connect t.Out instead.",
        ),
    ],
    ids=["a workflow's output", "a node", "no output", "two outputs", "a named port"],
)
def test_a_connection_that_carries_nothing_is_said(
    tmp_path: Path, ports: list[str], lines: list[str], end: str, cure: str
) -> None:
    # An action that returns a value needs an output: without one it is refused.
    path = _changed(tmp_path, ports, lines, TAKES_ONE if OUT in ports else GIVES_NONE)

    given, warned = _run(path, {"Go": "a"})

    assert given["S"] is None
    (said,) = [one for one in warned if "nothing" in one[0]]
    line = _line(path, f"connect({end.partition(' ')[0]}")
    assert said == (
        f"{end} nothing: 'Report' is an input of T. "
        f"What T.action returns goes to its output ports. {cure}",
        line,
    )
    assert ("nothing_carried", *said) in _drawn(path, "t")


@pytest.mark.parametrize(
    ("ports", "action", "lines"),
    [
        ([IN, OUT], TAKES_ONE, ['connect("Go", t.In)', 'connect(t.Out, "S")']),
        # One name on both sides: the value goes out by the name, whichever
        # port the connection is written with.
        (
            [IN, 'Took = Port[str](direction="in", name="Out")', OUT],
            TAKES_ONE.replace("In)", "In, Took)"),
            ['connect("Go", t.In)', 'connect("Two", t.Took)', 'connect(t.Out, "S")'],
        ),
        (
            [IN, 'Took = Port[str](direction="in", name="Out")', OUT],
            TAKES_ONE.replace("In)", "In, Took)"),
            ['connect("Go", t.In)', 'connect("Two", t.Took)', 'connect(t.Took, "S")'],
        ),
    ],
    ids=["an output", "one name on both sides", "one name, from the input"],
)
def test_a_connection_that_carries_is_not_said(
    tmp_path: Path, ports: list[str], action: str, lines: list[str]
) -> None:
    path = _changed(tmp_path, ports, lines, action)

    given, warned = _run(path, {"Go": "a", **({"Two": "b"} if len(lines) == 3 else {})})

    assert given["S"] == ["ar"]
    assert not [said for said, _line in warned if "gives" in said]
    assert "nothing_carried" not in [code for code, _said, _line in _drawn(path, "t")]


def test_an_action_that_says_it_gives_to_an_input_is_refused(tmp_path: Path) -> None:
    """An input is no port of its `produces`, by the direction it declares:
    where the action is written, by the run and in the drawing."""
    action = '@action(consumes={"In": 1}, produces={"Report": 1})\n    ' + TAKES_ONE
    lines = ['connect("Go", t.In)', 'connect(t.Report, "S")']
    path = _changed(tmp_path, [IN, REPORT, OUT], lines, action)
    line = _line(path, "@action(")

    with pytest.raises(NodeRuleBroken) as refused:
        _run(path, {"Go": "a"})

    said = (
        f'T.action produces "Report", which is an input port of T. See line {line} of changed.py. '
        'Its output port is "Out".'
    )
    assert str(refused.value) == said
    assert _drawn(path, "t") == [("action_key", said, line)]


@pytest.mark.parametrize(
    ("ports", "action", "said"),
    [
        (
            [IN, REPORT, OUT],
            TAKES_ONE,
            "T.action never reads the input 'Report': it has no parameter for it. ",
        ),
        (
            [REPORT, IN, OUT],
            TAKES_ONE,
            "T.action never reads the input 'In': its parameter 'In' waits for 'Report'. ",
        ),
        (
            [REPORT, IN, 'Third = Port[str](direction="in")', OUT],
            TAKES_ONE,
            "T.action never reads the inputs 'In' and 'Third': "
            "its parameter 'In' waits for 'Report'. ",
        ),
    ],
    ids=["the last", "the first is taken", "two left"],
)
def test_an_input_an_inferred_action_never_reads_is_said(
    tmp_path: Path, ports: list[str], action: str, said: str
) -> None:
    path = _changed(tmp_path, ports, ['connect("Go", t.In)', 'connect(t.Out, "R")'], action)

    given, warned = _run(path, {"Go": "a"})

    whole = said + (
        "wfpy gives the parameters the inputs in the order the class declares them. "
        "Write a parameter for each input, or say which it reads: "
        '@action(consumes={"In": 1}, produces={"Out": 1}).'
    )
    line = _line(path, "def action(self, In)")
    assert warned == [(whole, line)]
    assert _drawn(path, "t") == [("inferred_action_reads_less", whole, line)]
    # What the text says holds: the action fired where it waits for `In` alone.
    assert given["R"] == (["ar"] if ports[0] == IN else None)
    # And what it says to write reads the input of its name.
    text = path.read_text(encoding="utf-8")
    cure = '@action(consumes={"In": 1}, produces={"Out": 1})\n    def action(self, In)'
    path.write_text(text.replace("def action(self, In)", cure), encoding="utf-8")
    assert _run(path, {"Go": "a"}) == ({"R": ["ar"]}, [])


def test_an_action_with_a_parameter_for_each_input_is_not_warned_of(tmp_path: Path) -> None:
    for number, action in enumerate(
        ["def action(self, In, Report) -> str:", "def action(self, *every) -> str:"]
    ):
        folder = tmp_path / str(number)
        folder.mkdir()
        ports = [IN, REPORT, OUT] if number == 0 else [IN, OUT]
        path = _changed(folder, ports, ['connect("Go", t.In)'], action + '\n        return "a"')
        assert _run(path, {"Go": "a"})[1] == []
        assert _drawn(path, "t") == []


def test_an_action_that_reads_less_and_gives_nothing_is_said_twice(tmp_path: Path) -> None:
    """Without a return annotation the inferred action gives its outputs
    nothing, and what the first warning says to write keeps that. (A firing
    that returns a value then fails: `tests/test_node_rules.py`.)"""
    action = "def action(self, In):\n        self.seen = In"
    path = _changed(tmp_path, [IN, REPORT, OUT], ['connect("Go", t.In)'], action)

    given, warned = _run(path, {"Go": "a"})

    line = _line(path, "def action(self, In)")
    drawn = _drawn(path, "t")
    assert [(code, at) for code, _said, at in drawn] == [
        ("inferred_action_reads_less", line),
        ("inferred_action_without_output", line),
    ]
    assert warned == [(said, at) for _code, said, at in drawn]
    assert 'reads: @action(consumes={"In": 1}, produces={}).' in warned[0][0]
