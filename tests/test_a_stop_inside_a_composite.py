"""A stop at once inside a composite firing, and its resume.

A nested workflow is a composite: the trace has one step for its firing, at
its end, and none for the firings inside it. An `if_` and a `loop` are none:
the nodes of a branch and of a body have their own steps, so nothing that
ended there is past the last step. A stop at once that cuts a firing inside a
nested workflow leaves that one's firing without a step, and the firings that
ended inside it whole in the journal. They have happened: the record names each
(``firingsEndedPastTheStep``), and the run is continued from its journal
(``resumeBy`` ``journal``, ``--resume-from`` with no ``--at-step``), which
takes every firing that ended as done, so that only the firing the stop cut
runs again. Run again at a step (``--at-step``), it replays what the trace's
steps up to it hold, and runs the rest, an edited node included.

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

import wfpy
from wfpy import Port, action, agent, connect, context, guard, if_, loop, run, task, workflow


def _count(name: str) -> None:
    with open(os.environ["WF_TEST_COUNT"], "a", encoding="utf-8") as f:
        f.write(name + "\n")


def _step(name: str, text: str, wait: list[str] | None) -> str:
    _count(name)
    if os.environ.get("WF_TEST_FAIL") == name:
        raise ValueError(f"{name} failed")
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


@task
class V:
    """Its output says its code's version: an edit between two runs."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        _count("V")
        return f"{x} v{os.environ.get('WF_TEST_VERSION', '1')}"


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


@task
class S:
    """Beside a nested workflow: it ends once the journal holds the line of
    ``i/b``, the firing inside ``i`` that ends first, so its step is taken
    after that line (read from the run's journal, no sleep)."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str) -> str:
        journal = wfpy.run_out_dir() / "run.wf-journal.jsonl"
        while '"actor": "i/b"' not in journal.read_text(encoding="utf-8"):
            time.sleep(0.02)
        _count("S")  # `h` holds once this is counted (WF_TEST_WAIT)
        return f"{x} s"


@workflow(inputs={"In": str}, outputs={"Out": str, "Side": str}, max_workers=2)
def beside() -> None:
    a = A()
    i = chain()
    c = C()
    s = S()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, c.In)
    connect(c.Out, "Out")
    connect("In", s.In)
    connect(s.Out, "Side")


@workflow(inputs={"In": str}, outputs={"Out": str})
def versioned() -> None:
    v = V()
    h = H()
    connect("In", v.In)
    connect(v.Out, h.In)
    connect(h.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def edited() -> None:
    a = A()
    i = versioned()
    c = C()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, c.In)
    connect(c.Out, "Out")


@context(write=["notes"])
class Noted:
    """Writes its code's version into the run's shared context."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str, ctx: Any) -> str:
        _count("NOTED")
        ctx.set("notes.noted", f"v{os.environ.get('WF_TEST_VERSION', '1')}")
        return x


@context(read=["notes"])
class Reads:
    """Says what the shared context holds."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x: str, ctx: Any) -> str:
        _count("READS")
        return f"{x} {ctx.get('notes.noted')}"


@workflow(inputs={"In": str}, outputs={"Out": str})
def noting() -> None:
    n = Noted()
    h = H()
    connect("In", n.In)
    connect(n.Out, h.In)
    connect(h.Out, "Out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def with_a_context() -> None:
    a = A()
    i = noting()
    r = Reads()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, r.In)
    connect(r.Out, "Out")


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


@workflow(inputs={"In": str}, outputs={"Out": str, "Note": str})
def with_an_instance() -> None:
    a = A()
    k = recorded(instance=os.environ.get("WF_TEST_INSTANCE", "none"))
    e = E()
    h = H()
    connect("In", a.In)
    connect(k.Out, e.In)
    connect(e.Out, h.In)
    connect(h.Out, "Out")
    connect(a.Out, "Note")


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


if sys.argv[1] == "stop":  # "fail" and "resume" are not stopped
    threading.Thread(target=poke, daemon=True).start()
sys.argv = ["wfpy", *sys.argv[2:]]
cli.main()
"""


class _Runs:
    """`wfpy run` of this file in processes of their own, under one folder
    (``runs``), each with its count of the bodies and turns that ran."""

    def __init__(self, tmp_path: Path, env: dict[str, str] | None = None) -> None:
        tmp_path.mkdir(exist_ok=True)
        self.root = tmp_path / "runs"
        self.count = tmp_path / "count"
        self.env = {"WF_TEST_COUNT": str(self.count), "WF_TEST_MARK": str(tmp_path / "mark"),
                    **(env or {})}  # fmt: skip

    def wfpy(
        self, how: str, argv: list[str], env: dict[str, str] | None = None
    ) -> tuple[Any, Counter[str]]:
        """*how*: ``stop`` (two SIGINTs once the holding task holds), or
        not (``fail``, ``resume``, ``finish``)."""
        self.count.write_text("")
        done = subprocess.run(
            [sys.executable, "-c", _DRIVE, how, *argv],
            env={**os.environ, **self.env, **(env or {})},
            capture_output=True, text=True, timeout=120,
        )  # fmt: skip
        return done, Counter(self.count.read_text().split())

    def first(
        self, how: str, workflow_name: str, inputs: list[str], env: dict[str, str] | None = None
    ) -> tuple[Any, Counter[str]]:
        argv = ["run", __file__, "--workflow", workflow_name, *inputs,
                "--out-dir", str(self.root), "--run-id", "stopped"]  # fmt: skip
        return self.wfpy(how, argv, env)

    def again(
        self, command: list[str], run_id: str, env: dict[str, str] | None = None
    ) -> tuple[Counter[str], dict[str, Any]]:
        """*command* (``wfpy run ...``) run to its end as *run_id*: its count
        and its record."""
        done, counted = self.wfpy("resume", [*command[1:], f"--run-id={run_id}"],
                                  {"WF_TEST_NO_HOLD": "1", **(env or {})})  # fmt: skip
        assert done.returncode == 0, done.stderr
        return counted, self.record(run_id)

    def record(self, run_id: str) -> dict[str, Any]:
        return json.loads((self.root / run_id / "run.wf-run.json").read_text())

    def trace(self, run_id: str) -> dict[str, Any]:
        path = self.root / run_id / "run.wf-queues.json"
        return json.loads(path.read_text()) if path.is_file() else {}


def _resume_line(stderr: str) -> tuple[str, list[str]]:
    """The line naming the resume, and its command (``wfpy run ...``)."""
    (line,) = [x for x in stderr.splitlines() if "--resume-from" in x]
    return line, shlex.split(line[line.index("wfpy run ") :])


def _at_step(command: list[str], step: int) -> list[str]:
    """*command*, a continuation, as a run again at *step* of the same run."""
    assert not any(word.startswith("--at-step") for word in command), command
    return [*command, f"--at-step={step}"]


def _past(record: dict[str, Any]) -> list[tuple[str, int]]:
    return [
        (f["instance"], f["journalSeq"]) for f in record["error"].get("firingsEndedPastTheStep", [])
    ]


def _fired(instances: list[str]) -> Counter[str]:
    """The count each instance's firing adds: a task counts its class's name,
    a mock agent its output (`M`, `M2`), each the instance's own name upper."""
    return Counter(instance.split("/")[-1].upper() for instance in instances)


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
            [],
            {"A": 1, "B": 1, "M": 1, "E": 1, "H": 2},
            {}, {"Out": ["m e h"]},
            id="an-if-branch",
        ),
        pytest.param(
            "in_a_body", [], "h",
            [],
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
    runs = _Runs(tmp_path)
    first, stopped = runs.first("stop", shape, inputs)
    assert first.returncode == -2, first.stderr  # ended by SIGINT, at once
    record, trace = runs.record("stopped"), runs.trace("stopped")
    error = record["error"]
    assert [f["instance"] for f in error["firingsLeftRunning"]] == [cut]
    # Continued from its journal: a resume of its own, by no step.
    assert error["resumeBy"] == "journal", error
    line, command = _resume_line(first.stderr)
    assert "resume it from its journal, every firing that ended kept" in line, line
    assert f"--resume-from={runs.root / 'stopped'}" in command, command
    # Each firing the journal holds whole, past the step, by its path and
    # its line: the composite's firing that holds them has no step.
    assert _past(record) == past, error
    assert all(f["outcome"] == "ended" for f in error.get("firingsEndedPastTheStep", []))
    held = {s["actorInstanceName"] for s in trace.get("steps", [])}
    assert not {instance.split("/")[0] for instance, _ in past if "/" in instance} & held
    # The outputs the stopped run had given, as its record says them.
    assert record["outputs"] == given

    # Continued: every firing ran once across the stop and the continuation;
    # the cut one twice: started, cut, and fired again.
    resumed, again = runs.again(command, "continued")
    assert dict(stopped + resumed) == fired, (stopped, resumed)
    assert again["outputs"] == outputs
    assert "replayStopped" not in again
    assert again["resumedFromJournal"] == str(runs.root / "stopped" / "run.wf-journal.jsonl")

    # Run again at the record's step: what the trace's steps up to it hold
    # is replayed, and the firings past it, ended or not, fire again.
    step = error["resumableAtStep"]
    at_step, rerun = runs.again(_at_step(command, step), "at-step")
    assert at_step == resumed + _fired([instance for instance, _ in past]), at_step
    assert rerun["outputs"] == outputs
    # At step 0: the run's start, every firing fired again, none replayed.
    at_start, from_start = runs.again(_at_step(command, 0), "at-start")
    assert at_start == Counter(dict.fromkeys(fired, 1)), at_start
    assert from_start["outputs"] == outputs


def test_a_firing_inside_a_cut_nested_workflow_is_past_a_step_taken_after_it(
    tmp_path: Path,
) -> None:
    """A top-level firing beside the nested workflow (``s``) takes its step
    after the journal line of ``i/b``, a firing inside ``i``, and the stop at
    once then cuts ``i/h``: ``i`` has no step, so no step holds ``i/b``. Its
    line comes before the step of ``s``, and the rule for an actor the trace
    never shows held it at that step (the cut-off of the step itself), so a
    run again at the step replayed it with its old output. Now it is past
    the step: the record names it, a run again at the step fires it again,
    and the continuation keeps it."""
    runs = _Runs(tmp_path)
    first, stopped = runs.first("stop", "beside", ["-i", "In=hi"], {"WF_TEST_WAIT": "B M E S"})
    assert first.returncode == -2, first.stderr
    record, trace = runs.record("stopped"), runs.trace("stopped")
    error = record["error"]
    assert [f["instance"] for f in error["firingsLeftRunning"]] == ["i/h"]
    steps = [(s["actorInstanceName"], s["journalSeq"]) for s in trace["steps"]]
    _, entries = _journal(runs.root / "stopped")
    b_seq = next(e["seq"] for e in entries if e["actor"] == "i/b")
    # The order the test is about: the step of `s` taken after the line of `i/b`.
    assert [name for name, _ in steps] == ["a", "s"] and steps[1][1] >= b_seq, (steps, b_seq)
    step = error["resumableAtStep"]
    assert step == 2, error
    past = sorted(instance for instance, _ in _past(record))
    assert past == ["i/b", "i/e", "i/m"], error
    line, command = _resume_line(first.stderr)
    # The continuation keeps every firing that ended: only the cut one runs.
    resumed, again = runs.again(command, "continued")
    assert resumed == Counter({"H": 1, "C": 1}), resumed
    assert again["outputs"] == {"Out": ["m e h c"], "Side": ["hi s"]}
    # Run again at the step: `a` and `s` replayed, everything inside `i`
    # fired again, `i/b` included.
    at_step, rerun = runs.again(_at_step(command, step), "at-step")
    assert at_step == Counter({"B": 1, "M": 1, "E": 1, "H": 1, "C": 1}), at_step
    assert rerun["outputs"] == {"Out": ["m e h c"], "Side": ["hi s"]}


def _journal(run_dir: Path) -> tuple[Any, list[dict[str, Any]]]:
    from wfpy import _journal_runtime

    return _journal_runtime.load_journal(run_dir)


def _edit_rows(runs: _Runs, command: list[str], step: int, old: str) -> dict[str, Any]:
    """The edited code (``WF_TEST_VERSION=2``) run by *command*, a
    continuation, then again at *step* and at step 0: each one's output and
    whether ``V`` fired."""
    edited = {"WF_TEST_VERSION": "2"}
    said = {}
    for name, argv in (("continued", command), (f"at {step}", _at_step(command, step)),
                       ("at 0", _at_step(command, 0))):  # fmt: skip
        counted, record = runs.again(argv, name.replace(" ", "-"), edited)
        said[name] = (record["outputs"]["Out"], counted["V"])
    return said


def test_an_edited_node_is_kept_by_a_continuation_and_runs_in_a_run_again(
    tmp_path: Path,
) -> None:
    """An inner node edited after a stop at once: continued, the firing it
    had ended is taken from the journal as done (the old code's output, as a
    checkpoint keeps it); run again at the record's step or at step 0, the
    edited code runs."""
    runs = _Runs(tmp_path, {"WF_TEST_WAIT": "V"})
    first, _ = runs.first("stop", "edited", ["-i", "In=hi"])
    assert first.returncode == -2, first.stderr
    error = runs.record("stopped")["error"]
    assert error["resumeBy"] == "journal", error
    assert error["resumableAtStep"] == 1, error  # A's
    assert _past(runs.record("stopped")) == [("i/v", 2)]
    _line, command = _resume_line(first.stderr)
    assert _edit_rows(runs, command, 1, "v1") == {
        "continued": (["hi a v1 h c"], 0),
        "at 1": (["hi a v2 h c"], 1),
        "at 0": (["hi a v2 h c"], 1),
    }


def test_an_edited_node_of_a_failed_run_runs_in_a_run_again(tmp_path: Path) -> None:
    """The same of a run that failed inside the nested workflow: resumed
    from its checkpoint, the firing that ended is kept; run again at its
    last step or at step 0, the edited code runs."""
    runs = _Runs(tmp_path, {"WF_TEST_NO_HOLD": "1"})
    first, _ = runs.first("fail", "edited", ["-i", "In=hi"], {"WF_TEST_FAIL": "H"})
    assert first.returncode == 1, first.stderr
    error = runs.record("stopped")["error"]
    assert error["resumeBy"] == "checkpoint", error
    steps = len(runs.trace("stopped")["steps"])
    assert steps == 1, runs.trace("stopped")  # A's
    command = ["wfpy", "run", __file__, "--workflow=edited", f"--out-dir={runs.root}",
               f"--resume-from={runs.root / 'stopped'}"]  # fmt: skip
    assert _edit_rows(runs, command, steps, "v1") == {
        "continued": (["hi a v1 h c"], 0),
        "at 1": (["hi a v2 h c"], 1),
        "at 0": (["hi a v2 h c"], 1),
    }


@pytest.mark.parametrize("how", ["finish", "fail", "stop"])
def test_step_0_is_the_runs_start_whatever_its_end(tmp_path: Path, how: str) -> None:
    """``--at-step=0`` runs every firing again, of a run that finished, one
    that failed and one stopped at once: nothing is replayed."""
    from wfpy._journal_runtime import entries_at_step, load_journal

    env = {"finish": {"WF_TEST_NO_HOLD": "1"}, "fail": {"WF_TEST_NO_HOLD": "1"},
           "stop": {"WF_TEST_WAIT": "V"}}[how]  # fmt: skip
    runs = _Runs(tmp_path, env)
    failing = {"WF_TEST_FAIL": "H"} if how == "fail" else {}
    first, _ = runs.first(how, "edited", ["-i", "In=hi"], failing)
    assert first.returncode == {"finish": 0, "fail": 1, "stop": -2}[how], first.stderr
    folder = runs.root / "stopped"
    assert entries_at_step(folder, 0, load_journal(folder)[1]) == []
    command = ["wfpy", "run", __file__, "--workflow=edited", f"--out-dir={runs.root}",
               f"--resume-from={folder}", "--at-step=0"]  # fmt: skip
    counted, record = runs.again(command, "at-0", {"WF_TEST_VERSION": "2"})
    assert counted == Counter({"A": 1, "V": 1, "H": 1, "C": 1}), counted
    assert record["outputs"] == {"Out": ["hi a v2 h c"]}
    journal = (runs.root / "at-0" / "run.wf-journal.jsonl").read_text()
    assert '"replayed": true' not in journal


def test_a_run_resumed_from_a_checkpoint_and_stopped_at_once_is_continued(
    tmp_path: Path,
) -> None:
    """A run that failed inside a nested workflow, resumed from its
    checkpoint, then stopped at once inside it: it has no inputs of its own
    to start from, and is continued from the checkpoint it started from and
    its own journal, the firings it ended inside the nested workflow kept."""
    runs = _Runs(tmp_path)
    failed, _ = runs.first("fail", "one_level", ["-i", "In=hi"],
                           {"WF_TEST_FAIL": "B", "WF_TEST_NO_HOLD": "1"})  # fmt: skip
    assert failed.returncode == 1, failed.stderr
    assert runs.record("stopped")["error"]["resumeBy"] == "checkpoint"
    command = ["wfpy", "run", __file__, "--workflow=one_level", f"--out-dir={runs.root}",
               f"--resume-from={runs.root / 'stopped'}", "--run-id=resumed"]  # fmt: skip
    second, resumed = runs.wfpy("stop", command[1:])
    assert second.returncode == -2, second.stderr
    assert resumed == Counter({"B": 1, "M": 1, "E": 1, "H": 1}), resumed
    error = runs.record("resumed")["error"]
    assert error["resumeBy"] == "journal", error
    # No inputs to start from: no step to run it again at.
    assert "resumableAtStep" not in error and "firingsEndedPastTheStep" not in error
    _line, again = _resume_line(second.stderr)
    assert f"--resume-from={runs.root / 'resumed'}" in again, again
    counted, record = runs.again(again, "continued")
    assert counted == Counter({"H": 1, "C": 1}), counted
    assert record["outputs"] == {"Out": ["m e h c"]}
    checkpoint = str((runs.root / "stopped" / "run.wf-checkpoint.json").resolve())
    assert record["resumedFromCheckpoint"] == checkpoint
    assert record["resumedFromJournal"] == str(runs.root / "resumed" / "run.wf-journal.jsonl")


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
    runs = _Runs(
        tmp_path / "parent", {"WF_TEST_INSTANCE": str(tmp_path / "recorded"), "WF_TEST_WAIT": "A E"}
    )
    first, stopped = runs.first("stop", "with_an_instance", ["-i", "In=hi"])
    assert first.returncode == -2, first.stderr
    record = runs.record("stopped")
    resumed, again = runs.again(_resume_line(first.stderr)[1], "continued")
    assert dict(stopped + resumed) == {"A": 1, "E": 1, "H": 2}
    assert record["outputs"] == {"Note": ["hi a"]}
    assert _past(record) == []
    assert again["outputs"] == {"Out": ["p e h"], "Note": ["hi a"]}


def test_a_finished_runs_steps_hold_every_firing(tmp_path: Path) -> None:
    """A run that finished has nothing past its last step: a run again at
    its last step replays what it did, every firing."""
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


def test_a_continuation_keeps_what_a_firing_wrote_into_the_context(tmp_path: Path) -> None:
    """A firing inside the cut nested workflow wrote the run's shared
    context (`@context`): continued, its line is replayed with the context
    it left, and a node after the nested workflow reads it, the old code's
    value (as a checkpoint keeps it); run again at step 0, the edited code
    writes it anew."""
    runs = _Runs(tmp_path, {"WF_TEST_WAIT": "NOTED"})
    first, _ = runs.first("stop", "with_a_context", ["-i", "In=hi"])
    assert first.returncode == -2, first.stderr
    assert _past(runs.record("stopped")) == [("i/n", 2)]
    _line, command = _resume_line(first.stderr)
    edited = {"WF_TEST_VERSION": "2"}
    counted, record = runs.again(command, "continued", edited)
    assert counted == Counter({"H": 1, "READS": 1}), counted
    assert record["outputs"] == {"Out": ["hi a h v1"]}
    counted, record = runs.again(_at_step(command, 0), "at-0", edited)
    assert counted == Counter({"A": 1, "NOTED": 1, "H": 1, "READS": 1}), counted
    assert record["outputs"] == {"Out": ["hi a h v2"]}


_GENERATED = """
import os, sys
sys.path.insert(0, {tests!r})
from wfpy import File, Port, agent, connect, workflow
from test_a_stop_inside_a_composite import A, H


@agent(transport="local", model="fake", prompt="{{in.In}}", options={{"seed": 7}})
class G:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@workflow(inputs={{"In": str}}, outputs={{"Out": File, "Note": str}})
def drawn():
    g = G()
    h = H()
    connect("In", g.In)
    connect(g.Out, "Out")
    connect(g.Out, h.In)
    connect(h.Out, "Note")


@workflow(inputs={{"In": str}}, outputs={{"Out": File, "Note": str}})
def drawing():
    a = A()
    i = drawn()
    connect("In", a.In)
    connect(a.Out, i.In)
    connect(i.Out, "Out")
    connect(i.Note, "Note")
"""


def test_a_continuation_keeps_a_generated_picture_and_its_seed(tmp_path: Path) -> None:
    """A generation agent (the fake engine) that ended inside the cut nested
    workflow: continued, its picture is the stopped run's, not made again,
    with its seed; run again at step 0, it is made again with the same seed
    (`_generation_runtime.firing_seed`: the seed, the instance path, the
    firing's count)."""
    from test_generation_agents import _png_facts
    from wfpy._generation_runtime import firing_seed

    project = tmp_path / "project"
    (project / ".wfpy").mkdir(parents=True)
    (project / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    (project / ".wfpy" / "connectors.toml").write_text('[models.fake]\nengine = "fake"\n')
    flow = project / "flow.py"
    flow.write_text(_GENERATED.format(tests=str(Path(__file__).parent)))
    runs = _Runs(tmp_path, {"WF_TEST_WAIT": "A", "XDG_CONFIG_HOME": str(tmp_path / "config")})
    argv = ["run", str(flow), "--workflow", "drawing", "-i", "In=a cat",
            "--out-dir", str(runs.root), "--run-id", "stopped"]  # fmt: skip
    first, _ = runs.wfpy("stop", argv)
    assert first.returncode == -2, first.stderr
    assert _past(runs.record("stopped")) == [("i/g", 2)]
    _line, command = _resume_line(first.stderr)
    seed = firing_seed(7, "i/g", 0, 0, "Out")
    for run_id, argv, made_in in (("continued", command, "stopped"),
                                  ("at-0", _at_step(command, 0), "at-0")):  # fmt: skip
        _, record = runs.again(argv, run_id)
        journal = (runs.root / run_id / "run.wf-journal.jsonl").read_text().splitlines()
        (made,) = [json.loads(x) for x in journal if '"i/g"' in x]
        # Continued, replayed: the stopped run's picture. At step 0, made.
        assert bool(made.get("replayed")) is (run_id == "continued"), made
        (picture,) = made["produced"][0][1]
        assert str(runs.root / made_in) in str(picture), picture
        assert _png_facts(picture)["seed"] == seed
        (given,) = record["outputs"]["Out"]
        assert _png_facts(given)["seed"] == seed
