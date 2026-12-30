"""A run in which no node fired writes its queue trace.

`run.wf-queues.json` was left out for a run of no step, and it is the one file
that says what waits on the queues (its ``leftovers``): a new run given part
of its inputs, and a run continued from a checkpoint with nothing left to
fire, ended with nothing said of the tokens nobody read.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import textwrap
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import Port, action, connect, guard, run, task, workflow

#: What the next firing of `Send` does: "stop" (a Ctrl-C), "fail", or None.
DOES: list[str | None] = [None]


@task
class Send:
    done: bool = False

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self.done)
    def send(self) -> str:
        if DOES[0] == "stop":
            os.kill(os.getpid(), signal.SIGINT)
            # The signal is the process's: it reaches it in its own time.
            time.sleep(0.3)
        if DOES[0] == "fail":
            raise RuntimeError("on purpose")
        self.done = True
        return "x"


@task
class Join:
    class Ports:
        A = Port[str](direction="in")
        B = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"A": 1, "B": 1}, produces={"Out": 1})
    def join(self, a: str, b: str) -> str:
        return a + b


@workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
def joined() -> None:
    j = Join()
    connect("A", j.A)
    connect("B", j.B)
    connect(j.Out, "Out")


@workflow(inputs={"B": str}, outputs={"Out": str})
def waits() -> None:
    a, j = Send(), Join()
    connect(a.Out, j.A)
    connect("B", j.B)
    connect(j.Out, "Out")


@workflow(inputs={"B": str}, outputs={"Out": str})
def nested() -> None:
    c = waits()
    connect("B", c.B)
    connect(c.Out, "Out")


@workflow(outputs={"Out": str})
def whole() -> None:
    a = Send()
    connect(a.Out, "Out")


@task
class Last:
    class Ports:
        In = Port[str](direction="in")

    @action(consumes={"In": 1}, produces={})
    def take(self, text: str) -> None:
        if DOES[0] == "stop":
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.3)


@workflow(inputs={"C": str}, outputs={"Out": str})
def child() -> None:
    """It ends with a node of its own waiting."""
    j = Join()
    connect("C", j.A)
    connect("C", "Out")


@workflow(inputs={"C": str})
def around() -> None:
    c, last = child(), Last()
    connect("C", c.C)
    connect(c.Out, last.In)


@pytest.fixture(autouse=True)
def _as_a_shell_starts_it() -> Iterator[None]:
    """A job a script starts in the background ignores SIGINT."""
    DOES[0] = None
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


def _trace(folder: Path) -> dict[str, Any]:
    trace: dict[str, Any] = json.loads((folder / "run.wf-queues.json").read_text(encoding="utf-8"))
    assert trace["stepCount"] == len(trace["steps"])
    return trace


def _leftovers(folder: Path) -> dict[str, int]:
    """What a run in which nothing fired left on its queues."""
    trace = _trace(folder)
    assert trace["steps"] == []
    return {entry["queueId"]: entry["count"] for entry in trace["leftovers"]}


@pytest.mark.parametrize(
    ("inputs", "left"),
    [({"A": "a"}, {"WF.A-->j.A": 1}), ({}, {})],
    ids=["one-of-two-inputs", "no-input"],
)
def test_a_new_run_says_what_waits(
    tmp_path: Path, inputs: dict[str, str], left: dict[str, int]
) -> None:
    assert run(joined, inputs, out_dir=str(tmp_path), run_id="r") == {"Out": None}
    assert _leftovers(tmp_path / "r") == left


def test_a_run_with_no_queue_trace_writes_none(tmp_path: Path) -> None:
    run(joined, {"A": "a"}, out_dir=str(tmp_path), run_id="r", queue_trace=False)
    assert not (tmp_path / "r" / "run.wf-queues.json").exists()


@pytest.mark.parametrize(
    ("flow", "left"),
    [(waits, {"WF.B-->j.B": 1}), (nested, {"c:WF.B-->j.B": 1})],
    ids=["top-level", "nested"],
)
def test_a_run_whose_first_firing_failed(tmp_path: Path, flow: Any, left: dict[str, int]) -> None:
    DOES[0] = "fail"
    with pytest.raises(RuntimeError, match="on purpose"):
        run(flow, {"B": "b"}, out_dir=str(tmp_path), run_id="r")
    held = _leftovers(tmp_path / "r")
    assert held == left
    # Run again at a step it has not: what is so, and what can be done.
    DOES[0] = None
    with pytest.raises(ValueError) as refused:
        run(flow, out_dir=str(tmp_path), resume_from=str(tmp_path / "r"), at_step=1)
    assert str(refused.value) == (
        f"{tmp_path / 'r'} has no step 1: no firing of it completed a step; it can be run "
        "again from its start, at step 0"
    )
    again = run(flow, out_dir=str(tmp_path), resume_from=str(tmp_path / "r"), at_step=0)
    assert again == {"Out": ["xb"]}


def test_a_run_whose_trace_is_not_there_is_not_said_to_have_kept_none(tmp_path: Path) -> None:
    DOES[0] = "fail"
    with pytest.raises(RuntimeError, match="on purpose"):
        run(waits, {"B": "b"}, out_dir=str(tmp_path), run_id="r")
    DOES[0] = None
    (tmp_path / "r" / "run.wf-queues.json").unlink()  # an earlier wfpy's run
    with pytest.raises(FileNotFoundError, match="It can be run again from its start, at step 0"):
        run(waits, out_dir=str(tmp_path), resume_from=str(tmp_path / "r"), at_step=1)
    again = run(waits, out_dir=str(tmp_path), resume_from=str(tmp_path / "r"), at_step=0)
    assert again == {"Out": ["xb"]}


@pytest.mark.parametrize(
    ("flow", "inputs", "left", "outputs"),
    [
        (waits, {}, {"a.Out-->j.A": 1}, {"Out": None}),
        (around, {"C": "c"}, {"c:WF.C-->j.A": 1}, {}),
        (whole, {}, {}, {"Out": ["x"]}),
    ],
    ids=["top-level", "nested", "nothing-waits"],
)
def test_a_continuation_with_nothing_left_to_fire(
    tmp_path: Path, flow: Any, inputs: dict[str, str], left: dict[str, int], outputs: Any
) -> None:
    """Stopped by a Ctrl-C in its last firing, then continued from its
    checkpoint: what waited then waits still, and is said again."""
    DOES[0] = "stop"
    with pytest.raises(KeyboardInterrupt):
        run(flow, inputs, out_dir=str(tmp_path), run_id="stopped", max_workers=1)
    DOES[0] = None
    stopped = _trace(tmp_path / "stopped")
    assert {e["queueId"]: e["count"] for e in stopped["leftovers"]} == left
    again = run(flow, out_dir=str(tmp_path), run_id="on", resume_from=str(tmp_path / "stopped"))
    assert again == outputs
    assert "resumedFromCheckpoint" in json.loads((tmp_path / "on" / "run.wf-run.json").read_text())
    assert _leftovers(tmp_path / "on") == left


def test_a_run_stopped_at_once_in_its_first_firing(tmp_path: Path) -> None:
    """Its trace is written by the stop: no step, and what waits as the stop
    found it. What the cut firing had taken is on no queue: the record says
    it (`taken`)."""
    project = tmp_path / "project"
    project.mkdir()
    (project / "flow.py").write_text(
        textwrap.dedent(
            """
            import time
            from pathlib import Path
            from wfpy import Port, action, connect, task, workflow

            @task
            class Hold:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[str](direction="out")

                @action(consumes={"In": 1}, produces={"Out": 1})
                def hold(self, text: str) -> str:
                    Path(__file__).with_name("held").touch()
                    time.sleep(60)
                    return text

            @task
            class Join:
                class Ports:
                    A = Port[str](direction="in")
                    B = Port[str](direction="in")

                @action(consumes={"A": 1, "B": 1}, produces={})
                def join(self, a: str, b: str) -> None:
                    pass

            @workflow(inputs={"A": str, "B": str})
            def flow() -> None:
                h, j = Hold(), Join()
                connect("A", h.In)
                connect(h.Out, j.A)
                connect("B", j.B)
            """
        ),
        encoding="utf-8",
    )
    starts = (
        "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
        "from wfpy.cli import main; sys.exit(main())"
    )
    package = str(Path(wfpy.__file__).resolve().parents[1])
    child = subprocess.Popen(
        [sys.executable, "-c", starts, "run", str(project / "flow.py"), "--out-dir",
         str(tmp_path / "out"), "--run-id", "r", "--input", "A=a",
         "--input", "B=" + "b" * 100_000],
        env={**os.environ, "PYTHONPATH": package},
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )  # fmt: skip
    try:
        deadline = time.monotonic() + 60
        while not (project / "held").exists():
            assert child.poll() is None and time.monotonic() < deadline, child.communicate()
            time.sleep(0.02)
        child.send_signal(signal.SIGINT)
        time.sleep(0.3)
        child.send_signal(signal.SIGINT)
        asked = time.monotonic()
        _out, err = child.communicate(timeout=60)
        assert time.monotonic() - asked < 10
    finally:
        child.kill()
        child.wait()
    folder = tmp_path / "out" / "r"
    assert _leftovers(folder) == {"WF.B-->j.B": 1}
    # A count, not the value that waits: small whatever its size.
    assert (folder / "run.wf-queues.json").stat().st_size < 1000
    error = json.loads((folder / "run.wf-run.json").read_text())["error"]
    assert error["stoppedAtOnce"] is True
    # As it was when the file was left out: from the journal, or at step 0.
    assert (error["resumeBy"], error["resumableAtStep"]) == ("journal", 0)
    assert "firingsEndedPastTheStep" not in error
    assert "resume it from its journal" in err
