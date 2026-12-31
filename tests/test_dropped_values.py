"""A value an actor's code returns that goes to no port is said, never
dropped without a word, and the rates stay as they are.

Where the class alone shows it, wfpy warns where the class is made, at the
method's line (as it warns of a port without a direction), and the
sidecar's graph carries the same words on the node; at a firing, one
``wfpy:`` line for each node and each kind of loss, the first time it
happens in a run. A class that drops nothing is said nothing: no output
port, an action that returns ``None``, a viewer, an agent, a tool.
"""

from __future__ import annotations

import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import run
from wfpy.cli import _load_module
from wfpy.sidecar import _handle_request

REPO = Path(__file__).resolve().parents[1]

# The shape of the coordinator's probe: one task returns a port map, the
# other a plain value, and neither method says what it returns.
PROBE = """\
from wfpy import Port, connect, task, workflow


@task
class Show:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In):
        return {"Out": f"str:{In!r}"}


@task
class Show2:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In):
        return f"str:{In!r}"


@workflow(inputs={"Prompt": str}, outputs={"Out": str, "Out2": str})
def flow():
    s = Show()
    t = Show2()
    connect("Prompt", s.In)
    connect("Prompt", t.In)
    connect(s.Out, "Out")
    connect(t.Out, "Out2")
"""


def _said_of(owner: str, consumes: str = '{"In": 1}', ports: str = "Out") -> str:
    names = [p.strip() for p in ports.split(",")]
    where = " and ".join(f"{owner}.Ports.{p}" for p in names)
    produces = "{" + ", ".join(f'"{p}": 1' for p in names) + "}"
    return (
        f"{owner}.action has no return annotation, so the action wfpy infers from it "
        f"produces nothing, and a value it returns is dropped: {where} "
        f"{'is' if len(names) == 1 else 'are'} never written. Write the type it returns "
        "on the method (def action(...) -> T:), or declare the action: "
        f"@action(consumes={consumes}, produces={produces})."
    )


def _file(tmp_path: Path, text: str, name: str = "flow.py") -> Path:
    path = tmp_path / name
    path.write_text(text, encoding="utf-8")
    return path


_OURS = ("return annotation", "is never called", "at each firing, and wfpy sends one")


def _loaded(path: Path) -> tuple[Any, list[warnings.WarningMessage]]:
    """The module of a workflow file, loaded as `wfpy run` loads it, and the
    warnings of what it drops."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        module = _load_module(str(path))
    return module, [w for w in caught if any(word in str(w.message) for word in _OURS)]


def _graph(path: Path) -> dict[str, Any]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    return (answer.diagnostic or {})["graph"]


def _notices(node: dict[str, Any]) -> list[dict[str, Any]]:
    return [
        n
        for n in (node.get("metadata") or {}).get("diagnostics") or []
        if n.get("code") != "port_without_direction"
    ]


# --- the class --------------------------------------------------------------


def test_an_inferred_action_with_no_annotation_is_warned_of_at_its_line(tmp_path: Path) -> None:
    path = _file(tmp_path, PROBE)
    module, warned = _loaded(path)
    assert [(str(w.message), w.filename, w.lineno, w.category) for w in warned] == [
        (_said_of("Show"), str(path), 10, UserWarning),
        (_said_of("Show2"), str(path), 20, UserWarning),
    ]
    # The rates are as they were: the plan, the graph and the schedule read them.
    (inferred,) = module.Show._wfpy_meta.actions
    assert inferred.produces == {}
    assert inferred.consumes == {"In": 1}


def test_the_sidecar_says_it_on_the_node_in_the_runtime_s_words(tmp_path: Path) -> None:
    path = _file(tmp_path, PROBE)
    _module, warned = _loaded(path)
    assert len(warned) == 2
    nodes = {n["id"]: n for n in _graph(path)["nodes"]}
    for node, said in zip(("s", "t"), warned):
        assert _notices(nodes[node]) == [
            {
                "severity": "warning",
                "code": "inferred_action_without_output",
                "message": str(said.message),
                "location": {"file": str(path), "line": said.lineno},
            }
        ]


def test_several_output_ports_and_a_class_of_another_file(tmp_path: Path) -> None:
    tasks = _file(
        tmp_path,
        "from wfpy import Port, guard, task\n"
        "\n"
        "\n"
        "@task\n"
        "class Split:\n"
        "    class Ports:\n"
        '        Text = Port[str](direction="in")\n'
        '        Left = Port[str](direction="out")\n'
        '        Right = Port[str](direction="out")\n'
        "\n"
        "    @guard(lambda self, Text: True)\n"
        "    def action(self, Text):\n"
        "        return Text, Text\n",
        "tasks.py",
    )
    top = _file(
        tmp_path,
        "from wfpy import connect, workflow\n"
        "from tasks import Split\n"
        "\n"
        "\n"
        '@workflow(inputs={"T": str}, outputs={"L": str})\n'
        "def flow():\n"
        "    a = Split()\n"
        '    connect("T", a.Text)\n'
        '    connect(a.Left, "L")\n',
    )
    _module, warned = _loaded(top)
    expected = _said_of("Split", '{"Text": 1}', "Left, Right")
    assert [(str(w.message), w.lineno) for w in warned] == [(expected, 11)]
    (notice,) = _notices({n["id"]: n for n in _graph(top)["nodes"]}["a"])
    assert notice["message"] == expected
    assert notice["location"] == {"file": str(tasks.resolve()), "line": 11}


NOT_DROPPED = {
    "no output port": """
@task
class Sink:
    class Ports:
        In = Port[str](direction="in")

    def action(self, In):
        return In
""",
    "a return annotation": """
@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In) -> str:
        return In.upper()
""",
    "says it returns None": """
@task
class Note:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In) -> None:
        print(In)
""",
    "an @action of its own": """
@task
class Own:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={})
    def action(self, In):
        print(In)
""",
    "a viewer": """
@viewer
class Show:
    class Ports:
        In = Port[File](direction="in", ext=".md")
""",
    "an agent": """
@agent(prompt="Say it.")
class Writer:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In):
        return In
""",
    "a tool": """
@tool(cmd="echo", args=["{In}"])
class Echo:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In):
        return In
""",
    "a source": """
@source
class Frames:
    path: File

    class Ports:
        Out = Port[File](direction="out")
""",
}


@pytest.mark.parametrize("text", list(NOT_DROPPED.values()), ids=list(NOT_DROPPED))
def test_a_class_that_drops_nothing_is_said_nothing(tmp_path: Path, text: str) -> None:
    head = "from wfpy import File, Port, action, agent, source, task, tool, viewer\n"
    path = _file(tmp_path, head + text)
    _module, warned = _loaded(path)
    assert warned == []


def test_a_produces_count_other_than_one_is_warned_of(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        "from wfpy import Port, action, task\n"
        "\n"
        "\n"
        "@task\n"
        "class Pair:\n"
        "    class Ports:\n"
        '        In = Port[str](direction="in")\n'
        '        Out = Port[str](direction="out")\n'
        "\n"
        '    @action(consumes={"In": 1}, produces={"Out": 2})\n'
        "    def pair(self, In: str) -> list[str]:\n"
        "        return [In, In]\n",
    )
    _module, warned = _loaded(path)
    assert [(str(w.message), w.lineno) for w in warned] == [
        (
            'Pair.pair: produces={"Out": 2} asks for 2 tokens on Out at each firing, and '
            "wfpy sends one: a firing sends one token on each port it produces, whatever "
            "the count (a returned list is one token). Write 1.",
            10,
        )
    ]


def test_a_method_a_source_or_a_viewer_never_calls_is_warned_of(tmp_path: Path) -> None:
    path = _file(
        tmp_path,
        "from wfpy import File, Port, source, viewer\n"
        "\n"
        "\n"
        "@source\n"
        "class Frames:\n"
        "    path: File\n"
        "\n"
        "    class Ports:\n"
        '        Out = Port[File](direction="out")\n'
        "\n"
        "    def action(self):\n"
        "        return File('other.yuv')\n"
        "\n"
        "\n"
        "@viewer\n"
        "class Show:\n"
        "    class Ports:\n"
        '        In = Port[File](direction="in", ext=".md")\n'
        "\n"
        "    def action(self, In):\n"
        "        print(In)\n",
    )
    _module, warned = _loaded(path)
    assert [(str(w.message), w.lineno) for w in warned] == [
        (
            "Frames.action is never called: a @source emits its path by an action wfpy "
            "writes, and runs one of its own only when @action is written on it.",
            11,
        ),
        (
            "Show.action is never called: a @viewer runs no action. wfpy takes the tokens "
            "it is sent, and the IDE opens what they name; code to run on each token goes "
            "in a @task.",
            20,
        ),
    ]


def test_the_examples_raise_none(tmp_path: Path) -> None:
    examples = sorted((REPO / "examples").glob("*.py")) + sorted(
        (REPO / "examples" / "advanced").glob("*.py")
    )
    assert len(examples) > 15
    for example in examples:
        _module, warned = _loaded(example)
        assert warned == [], example


# --- the firing -------------------------------------------------------------

FEED = '''\
from wfpy import Port, action, connect, guard, task, workflow


@task
class Twice:
    """Sends two tokens, one a firing."""

    _sent: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._sent < 2)
    def emit(self) -> str:
        self._sent += 1
        return f"t{self._sent}"

'''


def _ran(tmp_path: Path, body: str, capsys: pytest.CaptureFixture[str]) -> tuple[Any, list[str]]:
    """The run's result, and the lines it printed of what an action's result
    dropped (the run's `[wfpy][task]` lines of an action, not of a finish)."""
    path = _file(tmp_path, FEED + body)
    module, _warned = _loaded(path)
    capsys.readouterr()
    result = run(module.flow, {}, out_dir=tmp_path / "out")
    out = capsys.readouterr().out
    return result, [
        line
        for line in out.splitlines()
        if line.startswith("[wfpy][task] ") and " finished: " not in line
    ]


WIRED = """
@workflow(outputs={"Result": str})
def flow():
    feed = Twice()
    d = Drop()
    connect(feed.Out, d.In)
    connect(d.Out, "Result")
"""

INFERRED_LINE = (
    "[wfpy][task] d.action returned a value, and emitted nothing: Drop.action has no "
    "return annotation, so the action wfpy infers from it produces no token. Write the "
    "type it returns on the method (def action(...) -> T:), or declare the action: "
    '@action(consumes={"In": 1}, produces={"Out": 1}).'
)


def test_a_dropped_value_is_said_once_an_action_of_a_node(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = (
        """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In):
        return In.upper()
"""
        + WIRED
    )
    result, lines = _ran(tmp_path, body, capsys)
    # Two firings, one line; and the rates as they were: nothing is sent.
    assert result == {"Result": None}
    assert lines == [INFERRED_LINE]


def test_an_action_that_produces_nothing_and_returns_a_value_is_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = (
        """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={})
    def look(self, In):
        return In
"""
        + WIRED
    )
    _result, lines = _ran(tmp_path, body, capsys)
    assert lines == [
        "[wfpy][task] d.look returned a value, and emitted nothing: the action produces no "
        "token (produces={}). Name its port in produces, or return None."
    ]


@pytest.mark.parametrize(
    "body",
    [
        pytest.param(
            """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={})
    def look(self, In):
        print(In)
"""
            + WIRED,
            id="produces nothing and returns None",
        ),
        pytest.param(
            """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")

    def action(self, In):
        return In


@workflow(outputs={"Result": str})
def flow():
    feed = Twice()
    d = Drop()
    connect(feed.Out, d.In)
""",
            id="no output port",
        ),
        pytest.param(
            """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def look(self, In):
        return {"Out": In}
"""
            + WIRED,
            id="a port map",
        ),
    ],
)
def test_a_firing_that_drops_nothing_says_nothing(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], body: str
) -> None:
    _result, lines = _ran(tmp_path, body, capsys)
    assert lines == []


def test_a_key_beside_the_only_port_s_is_said(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = (
        """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def look(self, In):
        return {"Out": In, "Note": "x"}
"""
        + WIRED
    )
    result, lines = _ran(tmp_path, body, capsys)
    assert result == {"Result": ["t1", "t2"]}
    assert lines == [
        "[wfpy][task] d.look returned a dict, which wfpy reads as a port map, and its key "
        "'Note' names no port it produces ('Out'), so its value went nowhere. Key each "
        "value by the name of its port."
    ]



def test_a_key_beside_a_dict_port_s_says_how_to_send_the_dict(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    body = (
        """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[dict](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def look(self, In):
        return {"Out": In, "Note": "x"}
"""
        + WIRED.replace('{"Result": str}', '{"Result": dict}')
    )
    _, lines = _ran(tmp_path, body, capsys)
    assert lines == [
        "[wfpy][task] d.look returned a dict, which wfpy reads as a port map, and its key "
        "'Note' names no port it produces ('Out'), so its value went nowhere. To send a "
        "dict through 'Out', return {'Out': value}."
    ]


def test_a_dict_without_the_only_port_s_key_is_said_by_one_line(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """The line of a dict without its port's key (the composition fix's)
    says it; the line of a key that names no port does not say it again."""
    body = (
        """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def look(self, In):
        return {"Note": In}
"""
        + WIRED
    )
    _, lines = _ran(tmp_path, body, capsys)
    assert lines == [
        "[wfpy][task] d.look returned a dict with no key 'Out', its only output port, so it "
        "emitted nothing (the dict's keys: 'Note'). Return the value itself, or "
        "{'Out': value}."
    ]


SPLIT = """
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        A = Port[str](direction="out")
        B = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"A": 1, "B": 1})
    def split(self, In):
        return RETURNED


@workflow(outputs={"Ra": str, "Rb": str})
def flow():
    feed = Twice()
    d = Drop()
    connect(feed.Out, d.In)
    connect(d.A, "Ra")
    connect(d.B, "Rb")
"""


@pytest.mark.parametrize(
    ("returned", "said"),
    [
        pytest.param(
            '{"A": In, "C": In, "D": In}',
            "[wfpy][task] d.split returned a dict, which wfpy reads as a port map, and its "
            "keys 'C', 'D' name no port it produces ('A', 'B'), so their values went nowhere. "
            "Key each value by the name of its port.",
            id="keys that are no port",
        ),
        pytest.param(
            "(In, In, In)",
            "[wfpy][task] d.split returned a tuple of 3 values for its 2 output ports "
            "('A', 'B'), handed out by position, so the value past them went nowhere. "
            "Return a dict keyed by port.",
            id="a tuple too long",
        ),
        pytest.param(
            "[In]",
            "[wfpy][task] d.split returned a list of 1 value for its 2 output ports "
            "('A', 'B'), handed out by position, so 'B' received no token. Return a dict "
            "keyed by port.",
            id="a list too short",
        ),
        pytest.param('{"A": In, "B": In}', None, id="a port map"),
        pytest.param('{"A": In}', None, id="a port map that leaves a port out"),
        pytest.param("(In, In)", None, id="a tuple of the ports"),
    ],
)
def test_a_port_map_or_a_tuple_for_several_ports(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], returned: str, said: str | None
) -> None:
    _result, lines = _ran(tmp_path, SPLIT.replace("RETURNED", returned), capsys)
    assert lines == ([said] if said else [])


def _always(kind: str) -> str:
    return (
        f"[wfpy][task] d.look has a guard that returned a {kind}, which is true whatever "
        "it holds, so the action fires every time: a guard is read by its truth, and is "
        "not awaited, iterated or called. Return a value whose truth says whether it fires."
    )


@pytest.mark.parametrize(
    ("verdict", "said", "fired"),
    [
        # Read by its truth, as Python's `if` reads it: no word.
        pytest.param("In == 't1'", None, ["T1"], id="a bool"),
        pytest.param('"no"', None, ["T1", "T2"], id="a text"),
        pytest.param("None", None, None, id="None"),
        pytest.param("[In] if In == 't1' else []", None, ["T1"], id="a list"),
        pytest.param("len(In) - 2", None, None, id="a number"),
        pytest.param("{}", None, None, id="a dict"),
        # True whatever it holds: the mistake worth a line.
        pytest.param("(c for c in In)", _always("generator"), ["T1", "T2"], id="a generator"),
        pytest.param("In.isupper", _always("builtin_function_or_method"), ["T1", "T2"],
                     id="a method not called"),  # fmt: skip
        pytest.param("object()", _always("object"), ["T1", "T2"], id="a plain object"),
    ],
)
def test_a_guard_s_return_is_said_only_when_true_whatever_it_holds(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    verdict: str,
    said: str | None,
    fired: list[str] | None,
) -> None:
    body = (
        f"""
@task
class Drop:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={{"In": 1}}, produces={{"Out": 1}})
    @guard(lambda self, In: {verdict})
    def look(self, In):
        return In.upper()
"""
        + WIRED
    )
    result, lines = _ran(tmp_path, body, capsys)
    assert lines == ([said] if said else [])
    assert result == {"Result": fired}


def test_wfpy_run_says_it_in_its_own_form(tmp_path: Path) -> None:
    path = _file(tmp_path, PROBE)
    # The wfpy this test imports, whichever tree that is.
    env = {**os.environ, "PYTHONPATH": str(Path(wfpy.__file__).resolve().parents[1])}
    done = subprocess.run(
        [
            sys.executable,
            "-c",
            "from wfpy.cli import main; main()",
            "run",
            str(path),
            "--input",
            "Prompt=hello",
            "--out-dir",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        env=env,
        cwd=tmp_path,
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    said = [
        line
        for line in done.stdout.splitlines()
        if line.startswith("[wfpy][task] ") and " finished: " not in line
    ]
    assert said == [
        INFERRED_LINE.replace("d.action", "s.action").replace("Drop.", "Show."),
        INFERRED_LINE.replace("d.action", "t.action").replace("Drop.", "Show2."),
    ]
    # And the class's warning, at the method's line, before the run.
    assert f"{path}:10: UserWarning: {_said_of('Show')}" in done.stderr
