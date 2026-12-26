"""A stop at once inside a composite firing, and its resume.

A nested workflow, an `if_` branch and a `loop` body are composites: the
trace has one step for the composite's firing, at its end, and none for the
firings inside it. A stop at once that cuts a firing inside one leaves the
composite's firing without a step, and the firings that ended inside it
whole in the journal. They have happened: the record names each
(``firingsEndedPastTheStep``), and a resume at the record's step replays
them from the journal, so that only the firing the stop cut runs again.

Each shape is `wfpy run` in a process of its own, stopped by two SIGINTs
once its holding task has started (`H`, `D2`, after the firings before it
ended), then resumed by the line it printed; every task's body, and every
mock agent's turn, is counted across the two.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import pytest

from wfpy import Port, action, agent, connect, guard, if_, loop, run, task, workflow


def _count(name: str) -> None:
    with open(os.environ["WF_TEST_COUNT"], "a", encoding="utf-8") as f:
        f.write(name + "\n")


def _step(name: str, text: str, wait: list[str] | None) -> str:
    _count(name)
    if wait is not None and not os.environ.get("WF_TEST_NO_HOLD"):
        counted = Path(os.environ["WF_TEST_COUNT"])
        wait = os.environ.get("WF_TEST_WAIT", " ".join(wait)).split()
        while not all(w in counted.read_text(encoding="utf-8").split() for w in wait):
            time.sleep(0.02)
        Path(os.environ["WF_TEST_MARK"]).write_text(name)
        while True:  # ended by the stop at once, with the process
            time.sleep(0.1)
    return f"{text} {name.lower()}"


def _task(name: str, wait: list[str] | None = None) -> type:
    @task
    class Step:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: str) -> str:
            return _step(name, x, wait)

    Step.__name__ = Step.__qualname__ = name
    return Step


A = _task("A")
B = _task("B")
C = _task("C")
E = _task("E")
D1 = _task("D1")
H = _task("H", ["B", "M", "E"])
D2 = _task("D2", ["B", "M", "E", "D1", "M2"])


@agent(prompt="say {in.In}", transport="mock", mock_outputs={"Out": "m"})
class M:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="say {in.In}", transport="mock", mock_outputs={"Out": "m2"})
class M2:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@task
class P:
    _n: int = 0

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 1)
    def go(self) -> str:
        self._n += 1
        _count("P")
        return "p"


@workflow(inputs={"In": str}, outputs={"Out": str})
def chain() -> None:
    b = B()
    m = M()
    e = E()
    h = H()
    connect("In", b.In)
    connect(b.Out, m.In)
    connect(m.Out, e.In)
    connect(e.Out, h.In)
    connect(h.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def one_level() -> None:
    a = A()
    i = chain()
    c = C()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, c.In)
    connect(c.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def deepest() -> None:
    d1 = D1()
    m2 = M2()
    d2 = D2()
    connect("In", d1.In)
    connect(d1.Out, m2.In)
    connect(m2.Out, d2.In)
    connect(d2.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str, "Note": str})
def middle() -> None:
    b = B()
    m = M()
    e = E()
    deep = deepest()
    connect("In", b.In)
    connect(b.Out, m.In)
    connect(m.Out, e.In)
    connect(e.Out, deep.In)
    connect(deep.Out, "Out")
    connect(e.Out, "Note")


@workflow(inputs={"In": str}, outputs={"Out": str, "Note": str})
def two_levels() -> None:
    a = A()
    i = middle()
    c = C()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, c.In)
    connect(c.Out, "Out")
    connect(i.Note, "Note")


@workflow(inputs={"In": str}, outputs={"Out": str})
def in_a_branch() -> None:
    a = A()
    connect("In", a.In)
    cond = if_(True)
    with cond.then:
        b = B()
        m = M()
        e = E()
        h = H()
        connect(a.Out, b.In)
        connect(b.Out, m.In)
        connect(m.Out, e.In)
        connect(e.Out, h.In)
        connect(h.Out, "Out")


@workflow(outputs={"Out": str})
def in_a_body() -> None:
    items = loop(["x"])
    with items:
        b = B()
        m = M()
        e = E()
        h = H()
        connect(items.item, b.In)
        connect(b.Out, m.In)
        connect(m.Out, e.In)
        connect(e.Out, h.In)
        connect(h.Out, "Out")


@workflow(outputs={"Out": str})
def recorded() -> None:
    p = P()
    connect(p.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def with_an_instance() -> None:
    a = A()
    k = recorded(instance=os.environ.get("WF_TEST_INSTANCE", "none"))
    e = E()
    h = H()
    connect("In", a.In)
    connect(k.Out, e.In)
    connect(e.Out, h.In)
    connect(h.Out, "Out")
    connect(a.Out, "Out")


_DRIVE = """
import os, signal, sys, threading, time
from pathlib import Path
signal.signal(signal.SIGINT, signal.default_int_handler)
import wfpy._mock_agent_runtime as mock
from wfpy import cli

made = mock.build_mock_outputs


def counted(spec, ports):
    out = made(spec, ports)
    with open(os.environ["WF_TEST_COUNT"], "a", encoding="utf-8") as f:
        f.write(str(out["Out"]).upper() + "\\n")
    return out


mock.build_mock_outputs = counted
mark = Path(os.environ["WF_TEST_MARK"])


def poke():
    while not mark.exists():
        time.sleep(0.02)
    time.sleep(0.3)
    os.kill(os.getpid(), signal.SIGINT)
    time.sleep(0.6)
    os.kill(os.getpid(), signal.SIGINT)


if sys.argv[1] == "stop":
    threading.Thread(target=poke, daemon=True).start()
sys.argv = ["wfpy", *sys.argv[2:]]
cli.main()
"""


def _wfpy(tmp_path: Path, how: str, argv: list[str], env: dict[str, str]) -> Any:
    return subprocess.run(
        [sys.executable, "-c", _DRIVE, how, *argv],
        env={**os.environ, **env}, capture_output=True, text=True, timeout=120,
    )  # fmt: skip


def _stopped_and_resumed(
    tmp_path: Path, workflow_name: str, inputs: list[str], env: dict[str, str]
) -> tuple[Counter[str], Counter[str], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """`wfpy run` of *workflow_name* stopped at once, then resumed by the line
    it printed: the counts of each run, the stopped run's record and trace,
    and the resumed run's record."""
    tmp_path.mkdir(exist_ok=True)
    count = tmp_path / "count"
    env = {"WF_TEST_COUNT": str(count), "WF_TEST_MARK": str(tmp_path / "mark"), **env}
    argv = ["run", __file__, "--workflow", workflow_name, *inputs,
            "--out-dir", str(tmp_path / "runs"), "--run-id", "stopped"]  # fmt: skip
    first = _wfpy(tmp_path, "stop", argv, env)
    assert first.returncode == -2, first.stderr  # ended by SIGINT, at once
    stopped = Counter(count.read_text().split())
    (line,) = [x for x in first.stderr.splitlines() if "--resume-from" in x]
    command = shlex.split(line[line.index("wfpy run ") :])
    count.write_text("")
    second = _wfpy(tmp_path, "resume", command[1:], {**env, "WF_TEST_NO_HOLD": "1"})
    assert second.returncode == 0, second.stderr
    resumed = Counter(count.read_text().split())
    folder = tmp_path / "runs" / "stopped"
    record = json.loads((folder / "run.wf-run.json").read_text())
    trace_path = folder / "run.wf-queues.json"
    trace = json.loads(trace_path.read_text()) if trace_path.is_file() else {}
    (again,) = [p for p in (tmp_path / "runs").iterdir() if p.is_dir() and p.name != "stopped"]
    return stopped, resumed, record, trace, json.loads((again / "run.wf-run.json").read_text())


def _past(record: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (f["instance"], f["journalSeq"]) for f in record["error"].get("firingsEndedPastTheStep", [])
    ]


@pytest.mark.parametrize(
    ("shape", "inputs", "cut", "past", "fired", "given", "outputs"),
    [
        pytest.param(
            "one_level", ["-i", "In=hi"], "i/h",
            [("i/b", 2), ("i/m", 3), ("i/e", 4)],
            {"A": 1, "B": 1, "M": 1, "E": 1, "H": 2, "C": 1},
            {}, {"Out": ["m e h c"]},
            id="a-nested-workflow",
        ),
        pytest.param(
            "two_levels", ["-i", "In=hi"], "i/deep/d2",
            [("i/b", 2), ("i/m", 3), ("i/e", 4), ("i/deep/d1", 5), ("i/deep/m2", 6)],
            {"A": 1, "B": 1, "M": 1, "E": 1, "D1": 1, "M2": 1, "D2": 2, "C": 1},
            {"Note": ["m e"]}, {"Out": ["m2 d2 c"], "Note": ["m e"]},
            id="a-workflow-in-a-nested-one",
        ),
        pytest.param(
            "in_a_branch", ["-i", "In=hi"], "h",
            [("a", 1), ("b", 2), ("m", 3), ("e", 4)],
            {"A": 1, "B": 1, "M": 1, "E": 1, "H": 2},
            {}, {"Out": ["m e h"]},
            id="an-if-branch",
        ),
        pytest.param(
            "in_a_body", [], "h",
            [("b", 1), ("m", 2), ("e", 3)],
            {"B": 1, "M": 1, "E": 1, "H": 2},
            {}, {"Out": ["m e h"]},
            id="a-loop-body",
        ),
    ],
)  # fmt: skip
def test_a_firing_that_ended_inside_a_cut_composite_does_not_fire_again(
    tmp_path: Path,
    shape: str,
    inputs: list[str],
    cut: str,
    past: list[tuple[str, int]],
    fired: dict[str, int],
    given: dict[str, list[str]],
    outputs: dict[str, list[str]],
) -> None:
    stopped, resumed, record, trace, again = _stopped_and_resumed(tmp_path, shape, inputs, {})
    error = record["error"]
    assert [f["instance"] for f in error["firingsLeftRunning"]] == [cut]
    assert error["resumeBy"] == "step", error
    # Each firing the journal holds whole, past the step, by its path and
    # its line: the composite's firing that holds them has no step.
    assert _past(record) == past, error
    assert all(f["outcome"] == "ended" for f in error["firingsEndedPastTheStep"])
    held = {s["actorInstanceName"] for s in trace.get("steps", [])}
    assert not {instance.split("/")[0] for instance, _ in past if "/" in instance} & held
    # Every firing ran once across the stop and the resume; the cut one
    # twice: started, cut, and fired again.
    assert dict(stopped + resumed) == fired, (stopped, resumed)
    # The outputs the stopped run had given, as its record says them.
    assert record["outputs"] == given
    assert again["outputs"] == outputs
    assert "replayStopped" not in again


def test_a_workflow_instance_cut_after_its_outputs(tmp_path: Path) -> None:
    """A workflow instance runs no firing of its own: its outputs are its
    recorded run's, handed on by its own firing (a step). A stop at once
    after it, inside the consumer, fires only the cut firing again."""
    count = tmp_path / "count"
    os.environ["WF_TEST_COUNT"] = str(count)
    try:
        run(recorded, out_dir=str(tmp_path), run_id="recorded")
    finally:
        del os.environ["WF_TEST_COUNT"]
    stopped, resumed, record, _trace, again = _stopped_and_resumed(
        tmp_path / "parent", "with_an_instance", ["-i", "In=hi"],
        {"WF_TEST_INSTANCE": str(tmp_path / "recorded"), "WF_TEST_WAIT": "A E"},
    )  # fmt: skip
    assert dict(stopped + resumed) == {"A": 1, "E": 1, "H": 2}
    assert record["outputs"] == {"Out": ["hi a"]}
    assert _past(record) == []
    assert sorted(again["outputs"]["Out"]) == ["hi a", "p e h"]


def test_a_finished_runs_steps_hold_every_firing(tmp_path: Path) -> None:
    """A run that finished has nothing past its last step: a resume at any
    of its steps replays what it did before."""
    from wfpy._journal_runtime import entries_at_step, load_journal, past_the_step

    os.environ["WF_TEST_COUNT"] = str(tmp_path / "count")
    os.environ["WF_TEST_NO_HOLD"] = "1"
    try:
        for name, flow, inputs in (
            ("one", one_level, {"In": "hi"}), ("two", two_levels, {"In": "hi"}),
            ("branch", in_a_branch, {"In": "hi"}), ("body", in_a_body, None),
        ):  # fmt: skip
            folder = tmp_path / name
            run(flow, inputs=inputs, out_dir=str(tmp_path), run_id=name)
            _, entries = load_journal(folder)
            steps = json.loads((folder / "run.wf-queues.json").read_text())["steps"]
            assert past_the_step(folder, len(steps), entries) == []
            assert entries_at_step(folder, len(steps), entries) == entries
    finally:
        del os.environ["WF_TEST_COUNT"], os.environ["WF_TEST_NO_HOLD"]
