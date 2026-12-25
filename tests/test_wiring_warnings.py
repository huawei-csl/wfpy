"""Two mistakes that run as written and are said.

A second producer connected into one input port: the node reads the one
connected first, and the other's tokens are never read. wfpy warns when the
graph is built, at the second `connect()`, and the sidecar's graph puts the
same text on the node.

An action with one output port that returns a dict with no key of that port:
wfpy reads the dict as a port map, so nothing is emitted. The run prints one
line, the first time each action of a node does it.

Neither changes what runs; both were silent before.
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, connect, run, task, workflow
from wfpy.cli import _load_module
from wfpy.graph import second_producer_notice
from wfpy.sidecar import _handle_request

FLOW = """\
from wfpy import Port, action, connect, task, viewer, workflow


@task
class Up:
    tag: str

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return f"{self.tag}:{value}"


@viewer
class Show:
    class Ports:
        In = Port[str](direction="in")


@workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
def flow():
    a, b, t, show = Up(tag="a"), Up(tag="b"), Up(tag="t"), Show()
    connect("A", a.In)
    connect("B", b.In)
    connect(a.Out, t.In)
    connect(b.Out, t.In)
    connect("A", t.In)
    connect(a.Out, show.In)
    connect(b.Out, show.In)
    connect(t.Out, "Out")
"""


def _file(tmp_path: Path, text: str = FLOW) -> Path:
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    return path


def _line(path: Path, text: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return lines.index(text) + 1


def _built(path: Path) -> list[warnings.WarningMessage]:
    """What building the workflow of `path` warns of, as `wfpy run` builds it."""
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(path))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        _build_workflow_graph(module.flow._wfpy_workflow)
    return [w for w in caught if "connected into this input port" in str(w.message)]


def test_a_second_producer_is_warned_of_at_its_connect(tmp_path: Path) -> None:
    path = _file(tmp_path)
    second, third = _built(path)
    assert (second.category, second.filename, second.lineno) == (
        UserWarning,
        str(path),
        _line(path, "    connect(b.Out, t.In)"),
    )
    assert str(second.message) == second_producer_notice("t.In", "a.Out", "b.Out")
    assert str(second.message) == (
        "t.In: b.Out is connected into this input port after a.Out. An input port reads "
        "one producer: the node reads a.Out and never reads what b.Out sends. Give the "
        "node an input port for each producer, or put a node that merges them in front "
        "of it."
    )
    # A boundary input is named as the `connect()` writes it.
    assert third.lineno == _line(path, '    connect("A", t.In)')
    assert str(third.message) == second_producer_notice("t.In", "a.Out", '"A"')


def test_the_run_is_unchanged(tmp_path: Path) -> None:
    module = _load_module(str(_file(tmp_path)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        outputs = run(module.flow, {"A": "x", "B": "y"}, out_dir=tmp_path / "out")
    assert outputs == {"Out": ["t:a:x"]}


def test_one_producer_connected_into_several_inputs_is_no_second_producer(
    tmp_path: Path,
) -> None:
    text = FLOW.replace("    connect(b.Out, t.In)\n", "").replace('    connect("A", t.In)\n', "")
    text = text.replace(
        '    connect(t.Out, "Out")\n', '    connect(a.Out, b.In)\n    connect(t.Out, "Out")\n'
    )
    path = _file(tmp_path, text)
    # `b.In` is fed by "B" and by `a.Out`: one warning, of `b.In`; the fan-out
    # of `a.Out` to three inputs and the viewer's two producers are none.
    [said] = _built(path)
    assert str(said.message) == second_producer_notice("b.In", '"B"', "a.Out")


def test_a_nested_workflow_s_input_and_a_child_s_own_wiring_are_warned_of(
    tmp_path: Path,
) -> None:
    @task
    class Up:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, value: str) -> str:
            return value

    @workflow(inputs={"X": str}, outputs={"Out": str})
    def child() -> None:
        u, v, w = Up(), Up(), Up()
        connect("X", u.In)
        connect("X", v.In)
        connect(u.Out, w.In)
        connect(v.Out, w.In)  # the child's own
        connect(w.Out, "Out")

    @workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
    def parent() -> None:
        c = child()
        connect("A", c.X)
        connect("B", c.X)  # into the child's boundary
        connect(c.Out, "Out")

    with pytest.warns(UserWarning) as warned:
        run(parent, {"A": "a", "B": "b"}, out_dir=tmp_path)
    said = {str(w.message).split(":")[0] for w in warned if "connected into" in str(w.message)}
    assert said == {"c.X", "w.In"}


# --- the sidecar ----------------------------------------------------------


def _graph(path: Path) -> dict[str, Any]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    return (answer.diagnostic or {})["graph"]


def test_the_graph_says_it_on_the_node_in_the_runtime_s_words(tmp_path: Path) -> None:
    path = _file(tmp_path)
    warned = _built(path)
    nodes = {n["id"]: n for n in _graph(path)["nodes"]}
    notices = nodes["t"]["metadata"]["diagnostics"]
    assert [(n["severity"], n["code"], n["message"], n["location"]["line"]) for n in notices] == [
        ("warning", "second_producer", str(w.message), w.lineno) for w in warned
    ]
    assert all(n["location"]["file"] == str(path) for n in notices)
    # The viewer reads both of its producers: nothing on it, nor elsewhere.
    assert [name for name, n in nodes.items() if "metadata" in n] == ["t"]


def test_a_node_whose_class_is_not_read_is_not_said_to_be_wrong(tmp_path: Path) -> None:
    """A class the sidecar does not follow may be a viewer, which reads every
    producer: it is not warned of."""
    text = FLOW.replace(
        "from wfpy import Port, action, connect, task, viewer, workflow\n",
        "from wfpy import Port, action, connect, task, viewer, workflow\n"
        "from elsewhere import Unknown\n",
    ).replace('Up(tag="t")', "Unknown()")
    nodes = {n["id"]: n for n in _graph(_file(tmp_path, text))["nodes"]}
    assert "metadata" not in nodes["t"]


# --- a dict with no key of the only output port ----------------------------


@task
class Prepare:
    class Ports:
        Kernel = Port[str](direction="in")
        Job = Port[object](direction="out")

    @action(consumes={"Kernel": 1}, produces={"Job": 1})
    def prepare(self, kernel: str) -> Any:
        return {"kernel": kernel, "name": "x"}


@task
class Keyed:
    class Ports:
        Kernel = Port[str](direction="in")
        Job = Port[object](direction="out")

    @action(consumes={"Kernel": 1}, produces={"Job": 1})
    def prepare(self, kernel: str) -> Any:
        return {"Job": None} if kernel == "none" else None


@task
class Quiet:
    class Ports:
        Kernel = Port[str](direction="in")

    @action(consumes={"Kernel": 1}, produces={})
    def note(self, kernel: str) -> Any:
        return {"kernel": kernel}


def _said(out: str) -> list[str]:
    return [line for line in out.splitlines() if "no key" in line]


def test_said_once_for_each_node_and_action_in_a_run(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @workflow(inputs={"K": str}, outputs={})
    def inner() -> None:
        p = Prepare()
        connect("K", p.Kernel)

    @workflow(inputs={"K": str, "L": str}, outputs={})
    def flow() -> None:
        p, q, c = Prepare(), Prepare(), inner()
        connect("K", p.Kernel)
        connect("L", q.Kernel)
        connect("K", c.K)

    from wfpy.runner import _build_workflow_graph, build_plan, execute_plan

    plan = build_plan(_build_workflow_graph(flow._wfpy_workflow), flow._wfpy_workflow)
    for kernels in (["k1", "k2"], ["k3"]):
        for kernel in kernels:
            execute_plan(plan, out_dir=tmp_path, inputs={"K": kernel, "L": kernel})
    said = _said(capsys.readouterr().out)
    assert sorted(line.split(" returned")[0] for line in said) == [
        "[wfpy][task] c/p.prepare",
        "[wfpy][task] p.prepare",
        "[wfpy][task] q.prepare",
    ]

    # Another run says it again.
    run(flow, {"K": "k", "L": "l"}, out_dir=tmp_path / "again")
    assert len(_said(capsys.readouterr().out)) == 3


def test_not_said_of_none_of_a_keyed_dict_or_of_an_action_with_no_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    @workflow(inputs={"K": str}, outputs={"Out": object})
    def flow() -> None:
        keyed, quiet = Keyed(), Quiet()
        connect("K", keyed.Kernel)
        connect("K", quiet.Kernel)
        connect(keyed.Job, "Out")

    for kernel in ("none", "other"):
        assert run(flow, {"K": kernel}, out_dir=tmp_path / kernel) == {"Out": None}
    assert _said(capsys.readouterr().out) == []
