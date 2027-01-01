"""What a run writes for a reader of its firings: the live file and the record.

The live overlay (``run.wf-viewer.live.json``) lists in ``active`` what is
running now: a firing leaves it when it ends, however it ends. Before, a
firing that raised stayed there for as long as the run went on (other
firings in flight, a stop that waits), so a reader saw a failed node
running.

The record of a stopped run (``error`` of ``run.wf-run.json``) named its node
by a guess, the last firing seen active: with a ``cause`` (a firing that
failed while the first stop waited) maybe not the cause's own, and with
several firings in flight one of them only. It says now what is true: the
firings that were in flight at the stop (``firingsInFlight``, as the stop's
line names them), and for a failure met during the stop the failing
firing's own node as the error's (``entityInstanceName``,
``entityInstancePath``, the cause's).
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy._agent_text import TurnText

SRC = Path(wfpy.__file__).resolve().parents[1]
BOOT = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "from wfpy.cli import main; sys.argv[0] = 'wfpy'; main()"
)

TWO = """\
import os, time
from pathlib import Path
from wfpy import Port, action, connect, guard, task, workflow

MARKS = Path(os.environ["MARKS"])


def hold(name):
    (MARKS / f"{name}.began").write_text("1")
    deadline = time.monotonic() + 60
    while not (MARKS / f"{name}.go").exists() and time.monotonic() < deadline:
        time.sleep(0.02)


@task
class Fails:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        hold("fails")
        raise RuntimeError("the failing firing")


@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        hold("holds")
        return 1


@workflow(outputs={"A": int, "B": int}, max_workers=2)
def flow():
    fails = Fails()
    holds = Holds()
    connect(fails.Out, "A")
    connect(holds.Out, "B")
"""


class _Run:
    def __init__(
        self,
        tmp_path: Path,
        flow: str = TWO,
        args: tuple[str, ...] = (),
        held: tuple[str, ...] = ("fails", "holds"),
        boot: str = "",
    ) -> None:
        self.tmp = tmp_path
        self.held = held
        self.marks = tmp_path / "marks"
        self.marks.mkdir()
        (tmp_path / "flow.py").write_text(flow, encoding="utf-8")
        self.out = tmp_path / "out"
        self.log = (tmp_path / "log.txt").open("w")
        env = {**os.environ, "PYTHONPATH": str(SRC), "MARKS": str(self.marks)}
        env["XDG_CONFIG_HOME"] = str(tmp_path / "config")
        self.proc = subprocess.Popen(
            [sys.executable, "-c", boot + BOOT, "run", "flow.py", "--out-dir", str(self.out)]
            + ["--run-id", "r", *args],
            cwd=tmp_path,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=self.log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    def wait_for(self, what: Any, bound_s: float = 60.0) -> None:
        deadline = time.monotonic() + bound_s
        while not what():
            assert self.proc.poll() is None, self.text()
            assert time.monotonic() < deadline, self.text()
            time.sleep(0.02)

    def began(self, name: str) -> bool:
        return (self.marks / f"{name}.began").exists()

    def go(self, name: str) -> None:
        (self.marks / f"{name}.go").write_text("1")

    def live(self) -> dict[str, Any] | None:
        try:
            return json.loads((self.out / "run.wf-viewer.live.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    def active(self) -> list[str] | None:
        live = self.live()
        if live is None:
            return None
        return sorted(entry["entityInstanceName"] for entry in live.get("active") or [])

    def text(self) -> str:
        self.log.flush()
        return (self.tmp / "log.txt").read_text(errors="replace")

    def end(self) -> int:
        for name in self.held:
            self.go(name)
        try:
            return self.proc.wait(60)
        finally:
            if self.proc.poll() is None:
                os.killpg(self.proc.pid, signal.SIGKILL)
                self.proc.wait()
            self.log.close()

    def record(self) -> dict[str, Any]:
        loaded: dict[str, Any] = json.loads(
            (self.out / "r" / "run.wf-run.json").read_text(encoding="utf-8")
        )
        return loaded


pytestmark = pytest.mark.skipif(os.name != "posix", reason="a SIGINT to a process")


def test_a_firing_that_raised_leaves_the_live_files_active(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    try:
        run.wait_for(lambda: run.began("fails") and run.began("holds"))
        run.wait_for(lambda: run.active() == ["fails", "holds"])
        run.go("fails")
        # The other firing still runs: the failed one is listed no more.
        run.wait_for(lambda: run.active() == ["holds"], bound_s=30)
    finally:
        code = run.end()
    assert code == 1, run.text()
    # At its end the run removes the live file.
    assert not (run.out / "run.wf-viewer.live.json").exists()
    error = run.record()["error"]
    assert error["entityInstanceName"] == "fails"
    assert error["entityInstancePath"] == ["fails"]


def test_a_stop_names_the_firings_in_flight_and_a_cause_s_own_node(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    try:
        run.wait_for(lambda: run.began("fails") and run.began("holds"))
        os.kill(run.proc.pid, signal.SIGINT)
        run.wait_for(lambda: "wfpy: stopping: waiting for " in run.text())
        run.go("fails")
        run.wait_for(lambda: run.active() == ["holds"], bound_s=30)
        run.go("holds")
    finally:
        run.end()
    error = run.record()["error"]
    # What an older reader takes stays: the message, the node, the cause.
    assert error["message"] == "KeyboardInterrupt"
    assert error["cause"]["message"] == "the failing firing"
    assert error["cause"]["entityInstancePath"] == ["fails"]
    # The error's node is the cause's own, not the last firing seen active.
    assert error["entityInstanceName"] == "fails"
    assert error["entityInstancePath"] == ["fails"]
    assert sorted(f["entityInstanceName"] for f in error["firingsInFlight"]) == ["fails", "holds"]
    assert all(
        f["entityInstancePath"] == [f["entityInstanceName"]] for f in error["firingsInFlight"]
    )
    assert "stoppedAtOnce" not in error


def test_a_stop_with_no_cause_names_no_node_but_the_firings_in_flight(tmp_path: Path) -> None:
    run = _Run(tmp_path)
    try:
        run.wait_for(lambda: run.began("fails") and run.began("holds"))
        os.kill(run.proc.pid, signal.SIGINT)
        run.wait_for(lambda: "wfpy: stopping: waiting for " in run.text())
        run.go("holds")
        run.wait_for(lambda: run.active() == ["fails"], bound_s=30)
        # The second Ctrl-C: stopped at once, `fails` left to its thread.
        os.kill(run.proc.pid, signal.SIGINT)
        run.proc.wait(60)
    finally:
        run.end()
    error = run.record()["error"]
    assert error["stoppedAtOnce"] is True
    # No firing is the stop's node: none is named by a guess.
    assert "entityInstanceName" not in error
    assert "cause" not in error
    assert sorted(f["entityInstanceName"] for f in error["firingsInFlight"]) == ["fails", "holds"]
    assert [f["entityInstanceName"] for f in error["firingsLeftRunning"]] == ["fails"]


def _left_active_at_the_end(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """What the live file listed as running when each run ended (the
    writer's last state before its stopped one)."""
    from wfpy import _run_artifacts

    seen: list[list[str]] = []
    mark_stopped = _run_artifacts._ViewerOverlayWriter.mark_stopped

    def recorded(self: Any) -> None:
        seen.append(sorted(self._active_map))
        mark_stopped(self)

    monkeypatch.setattr(_run_artifacts._ViewerOverlayWriter, "mark_stopped", recorded)
    return seen


@pytest.mark.parametrize("where", ["a node", "a nested workflow's node", "a loop's body"])
def test_no_firing_that_raised_is_left_active(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    from wfpy import Port, action, connect, loop, run, task, workflow

    seen = _left_active_at_the_end(monkeypatch)

    @task
    class Boom:
        class Ports:
            In = Port[int](direction="in")
            Out = Port[int](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, In: int) -> int:
            raise RuntimeError("boom")

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def inner() -> None:
        b = Boom()
        connect("In", b.In)
        connect(b.Out, "Out")

    @workflow(inputs={"In": int}, outputs={"Out": int})
    def outer() -> None:
        if where == "a node":
            b = Boom()
        elif where == "a nested workflow's node":
            b = inner()
        else:
            each = loop([1])
            with each:
                b = Boom()
        connect("In", b.In)
        connect(b.Out, "Out")

    with pytest.raises(Exception, match="boom"):
        run(outer, {"In": 1}, out_dir=str(tmp_path), run_id="r")
    assert seen == [[]]


def test_the_stream_s_discovery_file_is_never_seen_half_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mock_invoke_agent: dict[str, Any]
) -> None:
    """``run.wf-stream.live.json`` (the port and token of the run's event
    stream, which the IDE reads once) is written beside and renamed, as the
    other live files are: before, it was written in place, and a reader that
    saw the file as soon as it existed could read it empty."""
    from wfpy import Port, agent, connect, run, workflow

    @agent(prompt="say {in.In}")
    class Says:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

    @workflow(inputs={"In": str}, outputs={"Out": str})
    def flow() -> None:
        s = Says()
        connect("In", s.In)
        connect(s.Out, "Out")

    written: list[str] = []
    replaced: list[str] = []
    write_text, replace = Path.write_text, os.replace

    def recorded_write(self: Path, *args: Any, **kwargs: Any) -> int:
        written.append(self.name)
        return write_text(self, *args, **kwargs)

    def recorded_replace(src: Any, dst: Any, *args: Any, **kwargs: Any) -> None:
        replaced.append(Path(dst).name)
        replace(src, dst, *args, **kwargs)

    monkeypatch.setattr(Path, "write_text", recorded_write)
    monkeypatch.setattr(os, "replace", recorded_replace)
    run(flow, {"In": "x"}, out_dir=str(tmp_path), run_id="r")
    assert mock_invoke_agent["calls"] == 1
    assert "run.wf-stream.live.json" not in written
    assert "run.wf-stream.live.json" in replaced


# ── What the record says of each firing that did not end well ─────────────

#: The case the IDE met: an agent of a nested workflow (``team/writer``)
#: fails its output's validation while another agent and a task are held.
TEAM = """\
import os, time
from pathlib import Path
from wfpy import File, Port, action, agent, connect, guard, task, workflow

MARKS = Path(os.environ["MARKS"])


@agent(prompt="WRITE the draft", transport="claude-cli")
class Writer:
    class Ports:
        Out = Port[File](direction="out", ext=".json", validate=["json.parse"])


@agent(prompt="help", transport="claude-cli")
class Helper:
    class Ports:
        Out = Port[int](direction="out")


@task
class Holds:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._done)
    def go(self):
        self._done = True
        (MARKS / "holds.began").write_text("1")
        deadline = time.monotonic() + 60
        while not (MARKS / "holds.go").exists() and time.monotonic() < deadline:
            time.sleep(0.02)
        return 1


@workflow(outputs={"Out": File})
def team():
    writer = Writer()
    connect(writer.Out, "Out")


@workflow(outputs={"A": File, "B": int, "C": int}, max_workers=3)
def flow():
    team_ = team()
    helper = Helper()
    holds = Holds()
    connect(team_.Out, "A")
    connect(helper.Out, "B")
    connect(holds.Out, "C")
"""

#: The ``claude`` the agents run: the writer answers a file that is not
#: JSON once ``writer.go`` is there, the helper 1 once ``helper.go`` is.
CLAUDE = """\
import json, os, sys, time
from pathlib import Path

marks = Path(os.environ["MARKS"])
said = " ".join(sys.argv[1:])
try:
    said += sys.stdin.read()
except OSError:
    pass
name = "writer" if "WRITE" in said else "helper"
(marks / f"{name}.began").write_text("1")
while not (marks / f"{name}.go").exists():
    time.sleep(0.02)
if name == "writer":
    draft = marks / "draft.json"
    draft.write_text("this is not json")
    print(json.dumps({"content": json.dumps({"outputs": {"Out": str(draft)}})}))
else:
    print(json.dumps({"content": json.dumps({"outputs": {"Out": 1}})}))
"""

_WRITER_FAILED = {
    "instance": "team_/writer",
    "entityInstanceName": "writer",
    "entityInstancePath": ["team_", "writer"],
    "fire": 0,
    "outcome": "failed",
    "error": "[validation] Output validation failed on writer.Out (validator=json.parse): "
    "Expecting value: line 1 column 1 (char 0)",
}


def _but_the_writer_s_turns(listed: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """``listed`` without the writer's ``turns``: what it was asked, and the
    answer that its port refused."""
    (writer,) = [entry for entry in listed if entry["entityInstanceName"] == "writer"]
    asked, answered = writer["turns"]
    assert (asked["role"], answered["role"]) == ("user", "assistant")
    assert "draft.json" in answered["content"]
    return [{k: v for k, v in entry.items() if k != "turns"} for entry in listed]


def _team(tmp_path: Path, boot: str = "") -> _Run:
    claude = tmp_path / "claude.py"
    claude.write_text(CLAUDE, encoding="utf-8")
    command = f"{sys.executable} {claude}"
    return _Run(
        tmp_path,
        TEAM,
        ("--agent-cli-claude-command", command),
        held=("writer", "helper", "holds"),
        boot=boot,
    )


def _the_writer_fails_beside_the_held_ones(run: _Run) -> None:
    run.wait_for(lambda: all(run.began(name) for name in run.held))
    run.go("writer")
    run.wait_for(lambda: run.active() == ["helper", "holds"], bound_s=30)


def _held(name: str, outcome: str) -> dict[str, Any]:
    return {
        "instance": name,
        "entityInstanceName": name,
        "entityInstancePath": [name],
        "fire": 0,
        "outcome": outcome,
    }


def _named_by_the_stop_s_line(text: str) -> list[str]:
    """The firings the first stop's line names, in its order."""
    lead = "wfpy: stopping: waiting for "
    (line,) = [line for line in text.splitlines() if line.startswith(lead)]
    return [part.split(" (")[0] for part in line[len(lead) :].split(" to end;")[0].split(", ")]


def _agrees(error: dict[str, Any]) -> None:
    """The record says each firing once: the list of firings that failed
    or were stopped, ``firingsInFlight``, ``firingsLeftRunning``, the cause
    and the error's node agree. A record where they do not is a fault."""
    listed = error["firingsFailedOrStopped"]
    keys = [(entry["instance"], entry["fire"]) for entry in listed]
    assert len(keys) == len(set(keys)), listed
    by_key = {(entry["instance"], entry["fire"]): entry for entry in listed}
    for name in ("firingsInFlight", "firingsLeftRunning"):
        for entry in error.get(name, []):
            key = (entry["instance"], entry["fire"])
            if entry["outcome"] == "ended":
                assert key not in by_key, (name, entry, listed)
            else:
                assert by_key.get(key) == entry, (name, entry, listed)
    for entry in error.get("firingsLeftRunning", []):
        assert entry["outcome"] == "stopped", entry
    failed = [entry["entityInstancePath"] for entry in listed if entry["outcome"] == "failed"]
    if "cause" in error:
        assert error["cause"]["entityInstancePath"] in failed, error
    if not error.get("firingsInFlight") and "entityInstancePath" in error:
        # A failed run: its node is a firing that failed.
        assert error["entityInstancePath"] in failed, error


def test_a_failed_run_says_each_firing_that_failed(tmp_path: Path) -> None:
    run = _team(tmp_path)
    try:
        _the_writer_fails_beside_the_held_ones(run)
        run.go("helper")
        run.go("holds")
    finally:
        code = run.end()
    assert code == 1, run.text()
    error = run.record()["error"]
    _agrees(error)
    assert error["entityInstancePath"] == ["team_", "writer"]
    assert _but_the_writer_s_turns(error["firingsFailedOrStopped"]) == [_WRITER_FAILED]


def test_a_first_stop_keeps_the_failure_it_waited_beside(tmp_path: Path) -> None:
    run = _team(tmp_path)
    try:
        _the_writer_fails_beside_the_held_ones(run)
        os.kill(run.proc.pid, signal.SIGINT)
        run.wait_for(lambda: "wfpy: stopping: waiting for " in run.text())
        run.go("helper")
        run.go("holds")
        run.proc.wait(60)
    finally:
        code = run.end()
    assert code == -signal.SIGINT, run.text()
    error = run.record()["error"]
    _agrees(error)
    assert _but_the_writer_s_turns(error["firingsFailedOrStopped"]) == [_WRITER_FAILED]
    # In flight at the stop, and waited for: each ended well; in the order
    # they started, which is the stop's line's, not the graph's.
    assert sorted(error["firingsInFlight"], key=lambda f: f["instance"]) == [
        _held("helper", "ended"),
        _held("holds", "ended"),
    ]
    named = _named_by_the_stop_s_line((tmp_path / "log.txt").read_text(errors="replace"))
    assert [f["instance"] for f in error["firingsInFlight"]] == named


def test_a_stop_at_once_keeps_the_failure_and_says_the_firings_it_cut(tmp_path: Path) -> None:
    """The IDE's case: after a window's reload only the record is read, and
    it said the stop and the firings in flight but not the writer's
    failure, which only ``validation-events.jsonl`` held."""
    run = _team(tmp_path)
    try:
        _the_writer_fails_beside_the_held_ones(run)
        os.kill(run.proc.pid, signal.SIGINT)
        run.wait_for(lambda: "wfpy: stopping: waiting for " in run.text())
        os.kill(run.proc.pid, signal.SIGINT)
        run.proc.wait(60)
    finally:
        code = run.end()
    assert code == -signal.SIGINT, run.text()
    error = run.record()["error"]
    _agrees(error)
    assert error["stoppedAtOnce"] is True
    cut = [_held("helper", "stopped"), _held("holds", "stopped")]
    listed = _but_the_writer_s_turns(error["firingsFailedOrStopped"])
    assert listed[0] == _WRITER_FAILED
    assert sorted(listed[1:], key=lambda f: f["instance"]) == cut
    assert sorted(error["firingsLeftRunning"], key=lambda f: f["instance"]) == cut
    assert sorted(error["firingsInFlight"], key=lambda f: f["instance"]) == cut
    # The order: the failed and stopped ones as they ended, then those left
    # running in the order they started, the stop's line's.
    named = _named_by_the_stop_s_line((tmp_path / "log.txt").read_text(errors="replace"))
    assert [f["instance"] for f in error["firingsInFlight"]] == named
    assert [f["instance"] for f in error["firingsLeftRunning"]] == named
    assert [f["instance"] for f in listed[1:]] == named


#: The order CI met, forced: the stop at once's record is written only once
#: the firing of ``helper`` has ended, its CLI child killed by the same stop
#: (`end_the_processes`, side by side with the write). Every event of the
#: run's stream is kept in ``MARKS/events.jsonl``.
CUT_AFTER_THE_LOOK = """
import json, os, pathlib, threading, time
import wfpy._run_event_stream as _stream
import wfpy._stop_runtime as _stop
import wfpy.runner as _runner

_MARKS = pathlib.Path(os.environ["MARKS"])
_publish = _stream.RunEventStream.publish


def _kept(self, event):
    with open(_MARKS / "events.jsonl", "a", encoding="utf-8") as kept:
        kept.write(json.dumps(event, default=str) + "\\n")
    return _publish(self, event)


_stream.RunEventStream.publish = _kept
_ended = _stop.StopRequest.firing_ended


def _marked(self, token, *args, **kwargs):
    firing = self.firings.get(token)
    _ended(self, token, *args, **kwargs)
    if firing is not None:
        (_MARKS / ("ended-" + firing.path[-1])).write_text("1")


_stop.StopRequest.firing_ended = _marked
_said = _runner._firings_said


def _after_the_kill(firings):
    if threading.current_thread().name == "wfpy-stop-record":
        deadline = time.monotonic() + 20
        while not (_MARKS / "ended-helper").exists() and time.monotonic() < deadline:
            time.sleep(0.01)
    return _said(firings)


_runner._firings_said = _after_the_kill
"""


def test_a_firing_the_stop_at_once_cut_is_stopped_whatever_its_end_raises(
    tmp_path: Path,
) -> None:
    """A firing running when the stop at once was asked was stopped by it:
    the kill of its CLI child makes it raise, and that end came, on CI's
    Python 3.10 with the agent extra, before the record was written, which
    then said ``helper`` `failed` in ``firingsLeftRunning``, its event
    `failed`, and its line `FAILED`. Settled once at the stop's look, it is
    `stopped` in the record's three lists, in its one ``agent.message.end``
    and in its line, and no error is said with it; the writer, which failed
    before the stop, stays `failed`."""
    run = _team(tmp_path, boot=CUT_AFTER_THE_LOOK)
    try:
        _the_writer_fails_beside_the_held_ones(run)
        os.kill(run.proc.pid, signal.SIGINT)
        run.wait_for(lambda: "wfpy: stopping: waiting for " in run.text())
        os.kill(run.proc.pid, signal.SIGINT)
        run.proc.wait(60)
    finally:
        code = run.end()
    assert code == -signal.SIGINT, run.text()
    # The order was met: the helper's firing ended before the record.
    assert (run.marks / "ended-helper").exists(), run.text()
    error = run.record()["error"]
    _agrees(error)
    # In the order the stop's line names them (the order they started).
    text = (tmp_path / "log.txt").read_text(errors="replace")
    named = _named_by_the_stop_s_line(text)
    cut = [_held(name, "stopped") for name in named]
    assert sorted(named) == ["helper", "holds"]
    assert _but_the_writer_s_turns(error["firingsFailedOrStopped"]) == [_WRITER_FAILED, *cut]
    assert error["firingsLeftRunning"] == cut
    assert "helper FAILED" not in text, text
    assert "[wfpy][agent] helper stopped on fire #0 by the run's stop (Ctrl-C)\n" in text, text
    events = [
        json.loads(line)
        for line in (run.marks / "events.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    (end,) = [
        e for e in events if e.get("type") == "agent.message.end" and e["instance"] == "helper"
    ]
    assert (end["outcome"], end["stopReason"], "error" in end) == ("stopped", "cancelled", False)


# ── What an agent said in a firing that did not happen ────────────────────

#: A model whose first reply its port refuses, with a secret of its
#: environment in it. Asked again, it says the same, or asks the person a
#: question that the first stop ends, as an agent's tool loop ends it.
REFUSED = """\
import os, time
from pathlib import Path

import wfpy.runner as runner
from wfpy import Port, agent, connect, workflow
from wfpy._elicitation_runtime import ElicitationCancelled
from wfpy._stop_runtime import in_force

MARKS = Path(os.environ["MARKS"])
asked = []


def model(spec, payload, verbose, **options):
    asked.append(payload)
    if os.environ["ENDS"] == "stopped" and len(asked) == 2:
        (MARKS / "asks.began").write_text("1")
        deadline = time.monotonic() + 60
        while not in_force(options["plan_options"]["_wf_stop"]) and time.monotonic() < deadline:
            time.sleep(0.02)
        return "", [], ElicitationCancelled("the run is stopping (Ctrl-C)"), {}
    text = f"about twenty, by the key {os.environ['SOME_API_KEY']}, " + "and so on. " * 20
    turns = [{"role": "user", "content": payload}, {"role": "assistant", "content": text}]
    return text, turns, None, {}


runner._invoke_agent = model


@agent(prompt="Rate it.", transport="http", stateful=True)
class Rater:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[int](direction="out")


@workflow(inputs={"In": str}, outputs={"Out": int})
def flow():
    r = Rater()
    connect("In", r.In)
    connect(r.Out, "Out")
"""


@pytest.mark.parametrize(("ends", "replies"), [("failed", 3), ("stopped", 1)])
def test_the_record_keeps_what_an_agent_said_in_a_firing_that_did_not_happen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, ends: str, replies: int
) -> None:
    """Its history gives the turns back, and its error quotes the start of a
    reply: the whole is in the firing's entry of the record, with no secret,
    and in no other file of the run."""
    monkeypatch.setenv("ENDS", ends)
    monkeypatch.setenv("SOME_API_KEY", "sk-made-up-0123456789")
    run = _Run(tmp_path, REFUSED, ("-i", "In=x"), held=("asks",))
    try:
        if ends == "stopped":
            run.wait_for(lambda: run.began("asks"))
            os.kill(run.proc.pid, signal.SIGINT)
    finally:
        code = run.end()
    assert code == (1 if ends == "failed" else -signal.SIGINT), run.text()
    record = run.record()
    _agrees(record["error"])
    (entry,) = record["error"]["firingsFailedOrStopped"]
    assert (entry["instance"], entry["outcome"]) == ("r", ends)
    said = [turn["content"] for turn in entry["turns"] if turn["role"] == "assistant"]
    assert said == ["about twenty, by the key <SOME_API_KEY>, " + "and so on. " * 20] * replies
    assert [turn["role"] for turn in entry["turns"]] == ["user", "assistant"] * replies
    (rater,) = [each for each in record["actors"] if each["instanceName"] == "r"]
    assert "chatHistory" not in rater
    texts = {
        path.name: path.read_text(encoding="utf-8", errors="replace")
        for path in run.out.rglob("*")
        if path.is_file()
    }
    assert [name for name, text in texts.items() if "and so on. and" in text] == ["run.wf-run.json"]
    assert [name for name, text in texts.items() if "sk-made-up" in text] == []


KEY = "sk-made-up-0123456789"


@pytest.mark.parametrize(
    ("text", "kept"),
    [
        (f"by {KEY}, then", "by <K>, then"),
        # wfpy's own requests quote a reply, and cut it
        (f'gave it the text "by {KEY[:12]}...".', 'gave it the text "by <K>...".'),
        (f"by {KEY[:12]}\n... (truncated)", "by <K>\n... (truncated)"),
        (f"sk-{KEY[:5]}... (truncated)", "sk-<K>... (truncated)"),
        # no cut, or too little of it to be one
        (f"by {KEY[:12]}, then", f"by {KEY[:12]}, then"),
        ('"by sk-..."', '"by sk-..."'),
        # a text of any length is cut first
        ("x" * (TurnText.MOST - 9) + KEY, "x" * (TurnText.MOST - 9) + "<K>... (truncated)"),
    ],
)
def test_a_kept_turn_has_no_part_of_a_secret_beside_a_cut(text: str, kept: str) -> None:
    turns = [{"role": "assistant", "content": text, "calls": [{text: 1}]}]
    assert TurnText({"K": KEY}).within(turns) == [
        {"role": "assistant", "content": kept, "calls": [{kept: 1}]}
    ]
