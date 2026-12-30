"""Where a generation is, said while it is there (docs/generation-progress.md).

A model's load is the longest part of its first firing, and wfpy said nothing
from "started" to "loaded", nor from "loaded" to "generated". Each stage is now
an event of the run's stream as it begins, and a line: one rewritten in place
on a terminal, elsewhere one as a stage has lasted a second and one every
``PROGRESS_LINE_S`` after it.

The runs here have the fake engine, held at a point (its ``gated``) until the
test has read the line and the event that say where it is. What is read is a
pseudo-terminal, or a pipe, that stands for the program's stdout.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Iterator

import pytest

import test_agent_firing_events as firing_tests
import test_model_residency as residency_tests
from test_agent_firing_events import _drawer, _flow, _project
from test_model_residency import _Gate, _until
from wfpy import (
    File,
    Port,
    _elicitation_runtime,
    _generation_progress,
    _generation_runtime,
    _model_host_client,
    _stdio_runtime,
    action,
    connect,
    guard,
    run,
    task,
    tool,
    workflow,
)
from wfpy._run_event_stream import _RECENT, _SUBSCRIBER_QUEUE_MAX, RunEventStream
from wfpy.connectors import ModelTable

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pseudo-terminals")

_no_model_host_left = residency_tests._no_model_host_left
_no_host_interpreter_from_the_tester = residency_tests._no_host_interpreter_from_the_tester
events = firing_tests.events


class _Reader:
    """A stdout of the kind asked, and what has come out of it."""

    def __init__(self, kind: str) -> None:
        if kind == "terminal":
            self.end, side = os.openpty()
        else:
            self.end, side = os.pipe()
        # As `wfpy run` keeps its stdout.
        made = os.fdopen(side, "w", buffering=1 if kind == "terminal" else -1)
        self.stdout = _stdio_runtime._Kept(made, side)
        self._parts: list[bytes] = []
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        # A pseudo-terminal whose other side is closed is an error (EIO).
        with contextlib.suppress(OSError):
            while part := os.read(self.end, 65536):
                self._parts.append(part)

    def text(self) -> str:
        return b"".join(self._parts).decode(errors="replace").replace("\r\n", "\n")

    def close(self) -> None:
        self.stdout.close()
        self._thread.join(30)
        os.close(self.end)


@pytest.fixture
def stdout_of(monkeypatch: pytest.MonkeyPatch) -> Iterator[Callable[[str], _Reader]]:
    made: list[_Reader] = []

    def make(kind: str) -> _Reader:
        reader = _Reader(kind)
        made.append(reader)
        monkeypatch.setenv("TERM", "xterm-256color")
        monkeypatch.setenv("COLUMNS", "200")
        monkeypatch.setattr(sys, "stdout", reader.stdout)
        return reader

    yield make
    monkeypatch.undo()
    for reader in made:
        reader.close()


#: What a test that failed left held: its runs and their gates.
_HELD: list[tuple[_Gate, tuple[str, ...]]] = []
_RUNS: list[_Run] = []


@pytest.fixture(autouse=True)
def _a_run_a_failed_test_left_is_let_go(tmp_path: Path) -> Iterator[None]:
    yield
    for gate, points in _HELD:
        for point in points:
            gate.open(point)
    for held in _RUNS:
        held.thread.join(60)
    _HELD.clear()
    _RUNS.clear()


class _Run:
    """A run on a thread of its own, which the test holds and lets go."""

    def __init__(self, flow: Any, tmp_path: Path, source: str, **kwargs: Any) -> None:
        self.failure: BaseException | None = None

        def target() -> None:
            self.failure = firing_tests._ran(flow, tmp_path, source_path=source, **kwargs)

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()
        _RUNS.append(self)

    def ended(self) -> None:
        self.thread.join(60)
        assert not self.thread.is_alive() and self.failure is None, self.failure


def _held(tmp_path: Path, *points: str, table: str = "") -> tuple[_Gate, str]:
    gate = _Gate(tmp_path)
    _HELD.append((gate, points))
    keys = f'gate = "{gate.folder}"\ngated = "{",".join(points)}"\n'
    return gate, _project(tmp_path, f'[models.m]\nengine = "fake"\n{keys}{table}')


def _stages(seen: list[dict[str, Any]], instance: str = "a") -> list[str]:
    """The firing's events by their last word, a run of steps as one."""
    said: list[str] = []
    for event in list(seen):
        kind = str(event.get("type"))
        if event.get("instance") == instance and kind.startswith("agent."):
            word = kind.rpartition(".")[2]
            if word != "step" or said[-1:] != ["step"]:
                said.append(word)
    return said


def _of(seen: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [e for e in list(seen) if e.get("type") == f"agent.generation.{kind}"]


@task
class _Subjects:
    """Two tokens, one a firing."""

    class Ports:
        Out = Port[str](direction="out")

    at: int = 0

    @action(produces={"Out": 1})
    @guard(lambda self: self.at < 2)
    def give(self) -> str:
        self.at += 1
        return f"subject {self.at}"


# ── The events ──────────────────────────────────────────────────────────


def test_a_firing_says_each_stage_as_it_begins(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """A first firing with its host, its model's process and its load; then
    one of the model that is loaded: no start and no load."""
    source = _project(tmp_path, '[models.m]\nengine = "fake"\n')
    drawer = _drawer("m")

    @workflow(outputs={"Out": File})
    def wf() -> None:
        s, a = _Subjects(), drawer()
        connect(s.Out, a.In)
        connect(a.Out, "Out")

    began = time.time()
    run(wf, out_dir=str(tmp_path / "out"), run_id="r", source_path=source)
    second = ["start", "loaded", "started", "step", "end"]
    assert _stages(events) == ["start", "starting", "starting", "loading", *second[1:], *second]
    assert [e["what"] for e in _of(events, "starting")] == ["host", "model"]
    generation = [e for e in events if str(e.get("type")).startswith("agent.generation.")]
    assert all(began - 1 <= e["at"] <= time.time() for e in generation), generation
    assert all(e["instance"] == "a" for e in generation)
    (loading,) = _of(events, "loading")
    assert (loading["name"], loading["seconds"]) == ("m", 0.0)
    first, again = _of(events, "loaded")
    assert first["name"] == again["name"] == "m"
    assert first["loadMs"] >= 1 and first["startMs"] >= 1
    assert again["loadMs"] == 0 and "startMs" not in again
    assert [(e["step"], e["steps"]) for e in _of(events, "step")] == [
        (n, 4) for n in (1, 2, 3, 4)
    ] * 2


def test_the_look_at_the_run_s_models_is_a_stage(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """A run of two models asks the host what they take before the first
    load, which starts each model's process: seconds that said nothing."""
    source = _project(
        tmp_path, '[models.m]\nengine = "fake"\nweights_mb = 5\n[models.n]\nengine = "fake"\n'
    )
    A, B = _drawer("m"), _drawer("n")

    @workflow(inputs={"In": str}, outputs={"Out": File, "Other": File})
    def wf() -> None:
        a, b = A(), B()
        connect("In", a.In)
        connect("In", b.In)
        connect(a.Out, "Out")
        connect(b.Out, "Other")

    assert firing_tests._ran(wf, tmp_path, source_path=source, max_workers=1) is None
    looks = [e for e in _of(events, "starting") if e["what"] == "look"]
    assert [e["instance"] for e in looks] == ["a"], looks


def test_a_wait_in_a_load_is_followed_by_the_load_with_the_time_it_had(
    tmp_path: Path,
    events: list[dict[str, Any]],
    stdout_of: Callable[[str], _Reader],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two models that do not fit together, both agents firing: one is
    generating, the other waits for its room; each says its own."""
    monkeypatch.setattr(_generation_progress, "PROGRESS_LINE_S", 0.5)
    out = stdout_of("pipe")
    gate = _Gate(tmp_path)
    keys = f'engine = "fake"\nweights_mb = 600\ngate = "{gate.folder}"\ngated = "generate"\n'
    source = _project(
        tmp_path, f"[hosts.default]\nmemory_mb = 1000\n[models.m]\n{keys}[models.n]\n{keys}"
    )
    A, B = _drawer("m"), _drawer("n")

    @workflow(inputs={"In": str}, outputs={"Out": File, "Other": File})
    def wf() -> None:
        a, b = A(), B()
        connect("In", a.In)
        connect("In", b.In)
        connect(a.Out, "Out")
        connect(b.Out, "Other")

    held = _Run(wf, tmp_path, source, max_workers=2)
    assert _until(lambda: bool(_of(events, "waiting")) and bool(_of(events, "started"))), events
    waits = str(_of(events, "waiting")[0]["instance"])
    other = "b" if waits == "a" else "a"
    said = (f"{waits}: waiting for room, ", f"{other}: generating")
    assert _until(lambda: all(f"[wfpy][agent] {line}" in out.text() for line in said)), out.text()
    gate.open("generate")
    held.ended()
    loadings = [e for e in _of(events, "loading") if e["instance"] == waits]
    assert [e["seconds"] >= 0 for e in loadings] == [True, True]
    stages = _stages(events, waits)
    assert stages[stages.index("waiting") + 1 :] == ["loading", "loaded", "started", "step", "end"]
    # The wait is not in the load's time: it is said apart.
    assert loadings[1]["seconds"] < _of(events, "waiting")[0]["at"] - loadings[0]["at"] + 0.2


def test_two_agents_of_one_model_both_say_its_load(
    tmp_path: Path, events: list[dict[str, Any]]
) -> None:
    """The second one's load joins the first one's: it has no process of its
    own to say, and its firing is loading all the same."""
    gate, source = _held(tmp_path, "load")
    A, B = _drawer("m"), _drawer("m")

    @workflow(inputs={"In": str}, outputs={"Out": File, "Other": File})
    def wf() -> None:
        a, b = A(), B()
        connect("In", a.In)
        connect("In", b.In)
        connect(a.Out, "Out")
        connect(b.Out, "Other")

    held = _Run(wf, tmp_path, source, max_workers=2)
    assert _until(lambda: {e["instance"] for e in _of(events, "loading")} == {"a", "b"}), events
    assert not _of(events, "loaded")
    gate.open("load")
    held.ended()
    assert sorted(e["loadMs"] > 0 for e in _of(events, "loaded")) == [False, True]


def test_the_time_of_a_load_leaves_out_its_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    """30 s of loading, 10 s of waiting for room, 4 s of loading: 34 s."""
    now = [1000.0]

    class Clock:
        monotonic = staticmethod(lambda: now[0])
        time = staticmethod(lambda: now[0])

    monkeypatch.setattr(_generation_progress, "time", Clock)
    monkeypatch.setattr(_generation_progress.Progress, "_show", _shown_only)
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    for event, took in (("loading", 0), ("building", 30), ("waiting", 10), ("loading", 4)):
        progress.load_event({"event": event, "for": "room"})
        now[0] += took
    assert [e["seconds"] for e in _of(seen, "loading")] == [0.0, 30.0]
    assert progress._stage.text(now[0]) == "loading the model, 34 s"


def test_a_model_loaded_again_is_loaded_from_its_start(monkeypatch: pytest.MonkeyPatch) -> None:
    """A load of 100 s, with a wait for room in its middle; then another
    firing's error releases the model while this one's generation waits for
    it, and it is loaded again: the second load has its own time, and does not
    begin before its process has."""
    now = [1000.0]

    class Clock:
        monotonic = staticmethod(lambda: now[0])
        time = staticmethod(lambda: now[0])

    monkeypatch.setattr(_generation_progress, "time", Clock)
    monkeypatch.setattr(_generation_progress.Progress, "_show", _shown_only)
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    said = []
    for kind, took in (("loading", 0), ("building", 90), ("waiting", 7), ("loading", 10)):
        progress.load_event({"event": kind, "for": "room"})
        now[0] += took
    progress.loaded({"loadMs": 100_000})
    progress.event({"event": "waiting", "for": "model", "holder": "b"})
    now[0] += 30
    for kind, took in (("loading", 1), ("starting", 5), ("building", 2)):
        progress.load_event({"event": kind})
        now[0] += took
        said.append(progress._stage.text(now[0]))
    assert [(e["type"].rpartition(".")[2], e.get("seconds")) for e in seen] == [
        ("loading", 0.0),
        ("waiting", None),
        ("loading", 90.0),
        ("loaded", None),
        ("waiting", None),
        ("starting", None),
        ("loading", 0.0),
    ]
    assert said[1:] == ["starting the model's process, 5 s", "loading the model, 2 s"]


def _shown_only(self: Any, stage: Any) -> None:
    self._stage = stage


def test_a_download_in_a_load_is_no_time_of_the_load(monkeypatch: pytest.MonkeyPatch) -> None:
    """3 s of loading, 50 s of a download, 2 s of loading. While it downloads
    no stage is said (the download's own lines are), and the load's going on
    is one event, though the host says it twice."""
    now = [1000.0]

    class Clock:
        monotonic = staticmethod(lambda: now[0])
        time = staticmethod(lambda: now[0])

    monkeypatch.setattr(_generation_progress, "time", Clock)
    monkeypatch.setattr(_generation_progress.Progress, "_show", _shown_only)
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    for kind, took in (("loading", 0), ("building", 3), ("downloading", 50)):
        progress.load_event({"event": kind})
        assert (progress._stage is None) == (kind != "building")
        now[0] += took
    for kind in ("downloaded", "building"):
        progress.load_event({"event": kind})
        now[0] += 1
    assert [(e["type"].rpartition(".")[2], e.get("seconds")) for e in seen] == [
        ("loading", 0.0),
        ("downloading", None),
        ("downloaded", None),
        ("loading", 3.0),
    ]
    assert progress._stage.text(now[0]) == "loading the model, 5 s"


def test_an_engine_that_starts_after_its_files_came_is_no_time_of_the_load(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An engine that lists its files has them fetched, then starts, then
    builds its model."""
    now = [1000.0]

    class Clock:
        monotonic = staticmethod(lambda: now[0])
        time = staticmethod(lambda: now[0])

    monkeypatch.setattr(_generation_progress, "time", Clock)
    monkeypatch.setattr(_generation_progress.Progress, "_show", _shown_only)
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    for kind, took in (("loading", 0), ("downloading", 50), ("downloaded", 0), ("starting", 20)):
        progress.load_event({"event": kind})
        now[0] += took
    progress.load_event({"event": "building"})
    said = [(e["type"].rpartition(".")[2], e.get("seconds")) for e in seen]
    assert said[1:] == [
        ("downloaded", None),
        ("loading", 0.0),
        ("starting", None),
        ("loading", 0.0),
    ]


# ── A reader of the stream that missed events ───────────────────────────


def _given(stream: RunEventStream) -> tuple[Any, list[dict[str, Any]]]:
    """A reader that connects now, and what it is given at once."""
    reader = stream._subscribe()
    return reader, _read(reader)


def _read(reader: Any) -> list[dict[str, Any]]:
    given = [reader.get_nowait() for _ in range(reader.qsize())]
    numbers = [e["seq"] for e in given]
    assert numbers == sorted(set(numbers)), "a reader drops an event not after the last"
    return given


def _said_of(given: list[dict[str, Any]], instance: str) -> list[str]:
    return [str(e["type"]).rpartition(".")[2] for e in given if e.get("instance") == instance]


def test_a_reader_that_connects_late_is_given_the_stage_of_each_agent() -> None:
    """One agent has loaded for as long as another took for 5000 steps: the
    reader is given where both stand, marked as said before, and no more than
    the last events and those, however long the run."""
    stream = RunEventStream("r")
    stream.publish({"type": "run.started"})

    def say(instance: str, kind: str, **fields: Any) -> None:
        stream.publish({"type": f"agent.{kind}", "instance": instance, **fields})

    for instance in ("ended", "asks", "loads", "draws"):
        say(instance, "message.start", fire=0)
    say("ended", "generation.started")
    say("ended", "message.end", outcome="failed")
    say("told", "message.start", fire=0)
    say("told", "question.requested", id="answered")
    say("told", "question.answered", id="answered")
    say("asks", "question.requested", id="open")
    say("loads", "generation.starting", what="host")
    say("loads", "generation.loading", seconds=0.0, at=5.0)
    for step in range(1, 5001):
        say("draws", "generation.step", step=step, steps=5000)
    reader, given = _given(stream)
    assert given[0]["type"] == "run.started" and all(e["replay"] is True for e in given)
    assert _said_of(given, "loads") == ["start", "loading"]
    assert [e["at"] for e in given if e["type"] == "agent.generation.loading"] == [5.0]
    assert _said_of(given, "ended") == ["end"]
    assert _said_of(given, "asks") == ["start", "requested"]
    assert _said_of(given, "told") == ["start"]
    assert [e.get("id") for e in given if "question" in str(e["type"])] == ["open"]
    draws = _said_of(given, "draws")
    assert draws == ["start", *["step"] * _RECENT] and given[-1]["step"] == 5000
    assert len(given) == _RECENT + 8
    # What comes after is live, and its number is the next.
    say("loads", "generation.loaded")
    (live,) = _read(reader)
    assert "replay" not in live and live["seq"] == given[-1]["seq"] + 1
    # The next firing of an agent has nothing of its last one.
    say("loads", "message.end", outcome="ended")
    say("loads", "message.start", fire=1)
    for step in range(_RECENT):
        say("draws", "generation.step", step=step, steps=5000)
    assert _said_of(_given(stream)[1], "loads") == ["start"]


def test_a_reader_that_fell_behind_hears_the_end_of_a_firing() -> None:
    """Its queue is full: the events it loses are the oldest, but for those
    that say where an agent is."""
    stream = RunEventStream("r")
    reader = stream._subscribe()
    stream.publish({"type": "agent.message.start", "instance": "short", "fire": 0})
    stream.publish({"type": "agent.message.end", "instance": "short", "outcome": "ended"})
    stream.publish({"type": "agent.message.start", "instance": "loads", "fire": 0})
    stream.publish({"type": "agent.generation.loading", "instance": "loads", "seconds": 0.0})
    many = 3 * _SUBSCRIBER_QUEUE_MAX
    for step in range(many):
        stream.publish({"type": "agent.generation.step", "instance": "draws", "step": step})
    given = _read(reader)
    assert _said_of(given, "short") == ["end"]
    assert _said_of(given, "loads") == ["start", "loading"]
    assert given[-1]["step"] == many - 1 and len(given) <= _SUBSCRIBER_QUEUE_MAX
    # What it had read already is not given again.
    first = stream._subscribe()
    _read(first)
    for step in range(_SUBSCRIBER_QUEUE_MAX + 1):
        stream.publish({"type": "agent.generation.step", "instance": "draws", "step": step})
    assert not _said_of(_read(first), "loads")


def test_two_agents_events_reach_a_reader_in_their_order() -> None:
    """The first event's way to the reader is held while a second agent says
    one: the reader has them by their number, or it drops the first."""
    stream = RunEventStream("r")
    reader = stream._subscribe()
    held, other = threading.Event(), threading.Event()
    put = reader.put_nowait

    def slow(event: Any) -> None:
        if event["instance"] == "a":
            held.set()
            other.wait(0.5)
        put(event)
        if event["instance"] == "b":
            other.set()

    reader.put_nowait = slow
    first = threading.Thread(target=stream.publish, args=({"type": "x", "instance": "a"},))
    first.start()
    assert held.wait(30)
    stream.publish({"type": "x", "instance": "b"})
    first.join(30)
    assert [e["instance"] for e in _read(reader)] == ["a", "b"]


def test_a_reader_of_a_run_that_connects_late_is_given_its_stage(
    tmp_path: Path, events: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The same of a run: it connects as the model loads."""
    streams: list[RunEventStream] = []
    start = RunEventStream.start
    monkeypatch.setattr(
        RunEventStream, "start", lambda self: (streams.append(self), start(self))[1]
    )
    gate, source = _held(tmp_path, "load")
    held = _Run(_flow(_drawer("m"), File), tmp_path, source)
    assert _until(lambda: bool(_of(events, "loading"))), events
    given = _given(streams[0])[1]
    gate.open("load")
    held.ended()
    assert _said_of(given, "a")[0] == "start" and _said_of(given, "a")[-1] == "loading"
    assert given[-1]["replay"] is True and given[-1]["at"] <= time.time()


# ── The lines ───────────────────────────────────────────────────────────


def test_a_terminal_has_one_line_that_moves(
    tmp_path: Path, events: list[dict[str, Any]], stdout_of: Callable[[str], _Reader]
) -> None:
    """The load's time moves while nothing else does; the step's line is in
    the same place; the run's own line takes that place at the end."""
    screen = stdout_of("terminal")
    gate, source = _held(tmp_path, "load", "step2")
    held = _Run(_flow(_drawer("m"), File), tmp_path, source)
    moved = re.compile(r"\r\[wfpy\]\[agent\] a: loading the model, (\d+) s\x1b\[K")
    assert _until(lambda: len(set(moved.findall(screen.text()))) >= 2), screen.text()
    assert _of(events, "loading") and not _of(events, "loaded")
    gate.open("load")
    assert _until(lambda: "\r[wfpy][agent] a: step 2 of 4, " in screen.text()), screen.text()
    assert _of(events, "step")[-1]["step"] == 2 and "generated" not in screen.text()
    gate.open("step2")
    held.ended()
    text = screen.text()
    # Each line of the run where the stage's was, and none left behind.
    assert "\r\x1b[K[wfpy][agent] a: loaded m in " in text
    assert "\r\x1b[K[wfpy][agent] a generated Out: " in text
    assert not re.search(r"(loading the model|step \d of \d), \d+ s\x1b\[K\n", text), text


def test_a_pipe_has_a_line_a_stage_and_one_a_period(
    tmp_path: Path,
    events: list[dict[str, Any]],
    stdout_of: Callable[[str], _Reader],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(_generation_progress, "PROGRESS_LINE_S", 1.5)
    out = stdout_of("pipe")
    gate, source = _held(tmp_path, "load", "step2", "step4")
    held = _Run(_flow(_drawer("m"), File), tmp_path, source)
    for line in (r"loading the model\n", r"loading the model, \d+ s\n"):
        assert _until(lambda line=line: re.search(line, out.text()) is not None), out.text()
    assert _of(events, "loading") and not _of(events, "loaded")
    gate.open("load")
    for line in (r"step 2 of 4\n", r"step 2 of 4, \d+ s\n"):
        assert _until(lambda line=line: re.search(line, out.text()) is not None), out.text()
    assert _of(events, "step")[-1]["step"] == 2 and "generated" not in out.text()
    gate.open("step2")
    # Every step is done, and what it made is being written.
    assert _until(lambda: "a: finishing\n" in out.text()), out.text()
    assert _of(events, "step")[-1]["step"] == 4 and "generated" not in out.text()
    gate.open("step4")
    held.ended()
    assert "\r" not in out.text() and "\x1b" not in out.text()


def test_a_thousand_steps_are_not_a_thousand_lines(
    tmp_path: Path, events: list[dict[str, Any]], stdout_of: Callable[[str], _Reader]
) -> None:
    out = stdout_of("pipe")
    source = _project(tmp_path, '[models.m]\nengine = "fake"\nstep_ms = 2\n')
    began = time.monotonic()
    _Run(_flow(_drawer("m", options={"steps": 1000}), File), tmp_path, source).ended()
    took = time.monotonic() - began
    assert len(_of(events, "step")) == 1000
    lines = re.findall(r"a: step \d+ of 1000.*", out.text())
    assert 1 <= len(lines) <= 1 + took / _generation_progress.PROGRESS_LINE_S, lines


def test_a_picture_made_in_an_instant_says_no_stage(
    tmp_path: Path, stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 60.0)
    screen = stdout_of("terminal")
    source = _project(tmp_path, '[models.m]\nengine = "fake"\n')
    _Run(_flow(_drawer("m"), File), tmp_path, source).ended()
    assert "generated Out" in screen.text()
    assert "\r\x1b" not in screen.text() and "loading the model" not in screen.text()


def test_models_found_in_an_instant_are_not_a_line_each(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """A run's check that has said one model that took long: the ones found
    at once after it are not said, the next that takes long is."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    monkeypatch.setattr(_generation_progress, "_TICK_S", 0.5)
    out = stdout_of("pipe")
    looking = _generation_progress.Looking()
    looking.at("model", "m")
    assert _until(lambda: out.text() == "[wfpy] looking for the model m\n"), out.text()
    for n in range(50):
        looking.at("model", f"found{n}")
        assert looking._stage.after == 0.5
    looking.at("lora", "style")
    assert _until(lambda: "style" in out.text()), out.text()
    looking.close()
    assert out.text().splitlines()[1:] == ["[wfpy] looking for the LoRA style"]


def test_a_wait_the_run_has_said_is_not_said_twice(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The run's own line says what it waits for, and who has it, as the wait
    begins: the stage's lines are those of the time after it."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    monkeypatch.setattr(_generation_progress, "PROGRESS_LINE_S", 1.2)
    out = stdout_of("pipe")
    progress = _progress([])
    progress.event({"event": "waiting", "for": "device", "holder": "b"})
    try:
        assert _until(lambda: "waiting" in out.text()), out.text()
    finally:
        progress.close()
    assert out.text() == "[wfpy][agent] a: waiting for the device, 1 s\n"


def test_a_stage_that_lasts_has_a_line_a_period(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The period is from the last line, not from the stage's start."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    monkeypatch.setattr(_generation_progress, "PROGRESS_LINE_S", 0.4)
    monkeypatch.setattr(_generation_progress, "_TICK_S", 0.01)
    out = stdout_of("pipe")
    progress = _progress([])
    began = time.monotonic()
    progress.event({"event": "started"})
    try:
        assert _until(lambda: out.text().count("\n") >= 4), out.text()
    finally:
        progress.close()
    took = time.monotonic() - began
    assert out.text().count("\n") <= 1 + took / 0.4, out.text()


def test_a_thread_that_cannot_start_costs_the_lines_alone(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The process is at its limit of threads: the firing goes on, its events
    are said, and no wait is for a thread that is not there."""
    monkeypatch.setattr(_generation_progress, "_QUIET_S", 60.0)

    def refused(*_args: Any) -> int:
        raise RuntimeError("can't start new thread")

    thread = SimpleNamespace(start_new_thread=refused)
    monkeypatch.setattr(_generation_progress, "_thread", thread)
    out = stdout_of("pipe")
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    began = time.monotonic()
    progress.load_event({"event": "building"})
    progress.loaded({"loadMs": 3})
    progress.event({"event": "started"})
    progress.close()
    assert time.monotonic() - began < 30 and not progress._running
    assert [str(e["type"]).rpartition(".")[2] for e in seen] == ["loading", "loaded", "started"]
    assert out.text() == ""


# ── What else is written on the terminal ────────────────────────────────


def test_a_line_takes_the_place_of_the_status_which_comes_back_under_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A task that prints beside a generation, and a download beside both:
    nothing of a stage stays above, and the stage is there after each line
    without waiting for the agent's next word."""
    screen = _on_a_screen(monkeypatch)
    clock = _Clock(monkeypatch)
    lines = []
    for n in range(6):
        clock.now += 1.0
        _stdio_runtime.status_line(f"step {n}, {n} s", "a", lead="a: ")
        _stdio_runtime.status_line(f"loading, {n} s", "b", lead="b: ")
        clock.now += 0.5
        lines.append(f"task line {n}")
        print(lines[-1])
        assert screen.line() in (f"a: step {n}, {n} s", f"b: loading, {n} s"), screen.lines()
    assert screen.lines()[:-1] == lines
    # A task that prints without a pause does not have it drawn at each line.
    drawn = screen.getvalue().count("\x1b[K")
    for _ in range(1000):
        print("x")
    assert screen.getvalue().count("\x1b[K") - drawn <= 2
    # Nor is it drawn into a line that is not ended, whichever stream wrote it.
    clock.now += 1.0
    sys.stdout.write("half")
    _stdio_runtime.status_line("step 9", "a")
    assert screen.line() == "half"
    print()
    assert screen.lines()[-2:] == ["half", "step 9"] or screen.lines()[-1].startswith("b: ")
    # The words of one that said nothing for long do not come back.
    clock.now += 2 * _stdio_runtime._GONE_S
    print("the last")
    assert screen.lines()[-2:] == ["the last", ""]


def test_a_task_that_prints_beside_a_generation_leaves_no_stage_above(
    tmp_path: Path, events: list[dict[str, Any]], stdout_of: Callable[[str], _Reader]
) -> None:
    """The same of a run, with its own threads."""
    screen = stdout_of("terminal")
    gate, source = _held(tmp_path, "step2")
    held = _Run(_flow(_drawer("m"), File), tmp_path, source)
    for n in range(4):
        was = screen.text().count("a: step 2 of 4, ")
        assert _until(lambda was=was: screen.text().count("a: step 2 of 4, ") > was), screen.text()
        print(f"task line {n}")
    gate.open("step2")
    held.ended()
    shown = [_seen(line) for line in screen.text().split("\n")]
    assert not [x for x in shown if re.search(r"step \d|loading the|finishing|starting", x)], shown
    assert [x for x in shown if x.startswith("task")] == [f"task line {n}" for n in range(4)]


def test_a_program_that_calls_run_has_its_lines_as_on_a_pipe(
    tmp_path: Path,
    events: list[dict[str, Any]],
    stdout_of: Callable[[str], _Reader],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Its stdout is a terminal, and its own: wfpy does not see its prints, so
    a line rewritten in place would be written into them."""
    monkeypatch.setattr(_generation_progress, "PROGRESS_LINE_S", 1.5)
    screen = stdout_of("terminal")
    monkeypatch.setattr(sys, "stdout", screen.stdout._stream)
    gate, source = _held(tmp_path, "step2")
    held = _Run(_flow(_drawer("m"), File), tmp_path, source)
    for line in (r"a: step 2 of 4\n", r"a: step 2 of 4, \d+ s\n"):
        assert _until(lambda line=line: re.search(line, screen.text()) is not None), screen.text()
        print("the program's own")
    gate.open("step2")
    held.ended()
    download = _download_lines("get")
    monkeypatch.setattr(_generation_runtime, "PROGRESS_LINE_S", 0.0)
    _download(download, 9)
    assert _until(lambda: "9 MB of 90 MB" in screen.text()), screen.text()
    assert "\r" not in screen.text() and "\x1b" not in screen.text(), screen.text()
    assert screen.text().count("\nthe program's own\n") == 2, screen.text()


@pytest.mark.parametrize("what", ["a question", "a tool"])
def test_nothing_is_drawn_while_something_else_has_the_terminal(
    tmp_path: Path,
    events: list[dict[str, Any]],
    stdout_of: Callable[[str], _Reader],
    monkeypatch: pytest.MonkeyPatch,
    what: str,
) -> None:
    """An agent's question to the person, and a tool given the terminal, beside
    a generation: from the prompt to the answer the terminal is theirs, and the
    generation's line comes back after it."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    screen = stdout_of("terminal")
    monkeypatch.setattr(sys, "stderr", _stdio_runtime._Kept(sys.stdout._stream, 2))
    has_it, answered = tmp_path / "has-it", tmp_path / "answered"
    answer, person = os.pipe()

    if what == "a tool":
        waits = 'touch "$1"; while [ ! -e "$2" ]; do sleep 0.05; done; echo x > "$3"'

        @tool(
            cmd="sh",
            args=["-c", waits, "sh", str(has_it), str(answered), "{out.Out}"],
            inherit_stdio=True,
        )
        class Asks:
            class Ports:
                In = Port[str](direction="in")
                Out = Port[File](direction="out", ext=".txt")

    else:

        @task
        class Asks:  # type: ignore[no-redef]
            class Ports:
                In = Port[str](direction="in")
                Out = Port[str](direction="out")

            @action(consumes={"In": 1}, produces={"Out": 1})
            def ask(self, In: str) -> str:
                has_it.touch()
                asked = _elicitation_runtime.ElicitationRequest(question="Which colour?")
                return str(_elicitation_runtime.console_elicitation_handler(asked).answer)

    A = _drawer("m")

    @workflow(inputs={"In": str}, outputs={"Out": File, "Other": File if what == "a tool" else str})
    def wf() -> None:
        a, b = A(), Asks()
        connect("In", a.In)
        connect("In", b.In)
        connect(a.Out, "Out")
        connect(b.Out, "Other")

    gate, source = _held(tmp_path, "step2")
    with os.fdopen(answer) as stdin:
        monkeypatch.setattr(sys, "stdin", stdin)
        held = _Run(wf, tmp_path, source, max_workers=2)
        try:
            assert _until(has_it.exists)
            if what == "a question":
                assert _until(lambda: "your answer (" in screen.text()), screen.text()
            assert _until(
                lambda: bool(_of(events, "step")) and _of(events, "step")[-1]["step"] == 2
            )
            words = lambda: [text for _, text, _ in list(_stdio_runtime._saying.values())]  # noqa: E731
            assert _until(lambda: any(w.startswith("step 2 of 4") for w in words())), words()
            before, said = screen.text(), words()
            # Its writer goes on, and what it says is not drawn.
            assert _until(lambda: words() != said and "step 2 of 4, 0 s" not in words()), words()
            assert screen.text() == before and "step 2" not in before, screen.text()
        finally:
            answered.touch()
            os.write(person, b"blue\n")
            os.close(person)
        assert _until(lambda: "a: step 2 of 4, " in screen.text()[len(before) :]), screen.text()
        gate.open("step2")
        held.ended()


@pytest.mark.parametrize("reply", ["", "blue\n"])
def test_the_line_is_the_stages_again_once_a_question_is_over(
    monkeypatch: pytest.MonkeyPatch, reply: str
) -> None:
    """Answered, the terminal has ended the prompt's line itself; with nobody
    there to answer, wfpy ends it, and what is said next is not after it."""
    screen = _on_a_screen(monkeypatch)
    monkeypatch.setattr(sys, "stderr", _stdio_runtime._Kept(screen, 2))
    monkeypatch.setattr(sys, "stdin", io.StringIO(reply))
    asked = _elicitation_runtime.ElicitationRequest(question="Which colour?")
    answered = _elicitation_runtime.console_elicitation_handler(asked)
    assert (answered.answer or "") == reply.strip()
    _stdio_runtime.status_line("step 1", "a")
    assert screen.getvalue().endswith("step 1\x1b[K"), screen.getvalue()
    if not reply:
        assert screen.line() == "step 1" and "your answer" in screen.lines()[-2], screen.lines()


def test_a_print_beside_a_question_draws_no_stage_over_it(monkeypatch: pytest.MonkeyPatch) -> None:
    screen = _on_a_screen(monkeypatch)
    clock = _Clock(monkeypatch)
    _stdio_runtime.status_line("step 1", "a")
    with _stdio_runtime.terminal_given():
        assert screen.line() == ""
        clock.now += 1.0
        _stdio_runtime.status_line("step 2", "a")
        print("a task's own")
        assert screen.lines() == ["a task's own", ""]
        clock.now += 1.0
    print("the next")
    assert screen.lines() == ["a task's own", "the next", "step 2"]


@pytest.mark.parametrize(
    ("width", "seen"),
    [
        (200, "[wfpy][agent] studio/scene_two/the_painter: loading the model, 1 min 12 s"),
        (60, "…tudio/scene_two/the_painter: loading the model, 1 min 12 s"),
        (40, "…painter: loading the model, 1 min 12 s"),
        (32, "loading the model, 1 min 12 s"),
        (24, "loading th…, 1 min 12 s"),
        (6, "load…"),
    ],
)
def test_a_long_name_is_cut_never_the_stage(
    monkeypatch: pytest.MonkeyPatch, width: int, seen: str
) -> None:
    screen = _on_a_screen(monkeypatch)
    monkeypatch.setenv("COLUMNS", str(width))
    lead = "[wfpy][agent] studio/scene_two/the_painter: "
    _stdio_runtime.status_line("loading the model, 1 min 12 s", "a", lead=lead)
    assert screen.line() == seen and len(seen) < width


# ── A stop, and a reader that does not read ─────────────────────────────


def _progress(seen: list[dict[str, Any]], generations: Any = None) -> Any:
    return _generation_progress.Progress("a", "m", seen.append, generations)


def test_a_reader_that_stopped_reading_holds_no_step(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its pipe is full: the line waits on a thread of its own, and neither
    the thread that reads the host nor the firing's waits with it."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    writing = threading.Event()
    go = threading.Event()

    class Full:
        def isatty(self) -> bool:
            return False

        def write(self, text: str) -> int:
            writing.set()
            go.wait(60)
            return len(text)

        def flush(self) -> None:
            return None

    monkeypatch.setattr(sys, "stdout", Full())
    seen: list[dict[str, Any]] = []
    progress = _progress(seen)
    progress.event({"event": "started", "waitMs": 0})
    assert writing.wait(30)
    try:
        began = time.monotonic()
        for step in range(1, 101):
            progress.event({"event": "step", "step": step, "steps": 100})
        progress.quiet()
        progress.close()
        assert time.monotonic() - began < 5
        assert len(_of(seen, "step")) == 100
    finally:
        go.set()
    assert _until(lambda: not progress._running)


def test_an_interrupted_run_says_no_more_stages(
    stdout_of: Callable[[str], _Reader], monkeypatch: pytest.MonkeyPatch
) -> None:
    """The stop's own line is the last: no stage's is drawn over it while the
    generation that is being cancelled ends."""

    class Generations:
        interrupted = False

    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    screen = stdout_of("terminal")
    generations = Generations()
    progress = _progress([], generations)
    progress.event({"event": "started", "waitMs": 0})
    assert _until(lambda: "a: generating, " in screen.text()), screen.text()
    generations.interrupted = True
    assert _until(lambda: screen.text().endswith("\r\x1b[K")), screen.text()
    _stdio_runtime.say("wfpy: stopping")
    progress.event({"event": "step", "step": 1, "steps": 9})
    progress.event({"event": "started", "waitMs": 0})
    # The thread has seen the new stage once it has answered a `quiet`.
    progress.quiet()
    progress.close()
    assert _until(lambda: screen.text().endswith("wfpy: stopping\n")), screen.text()


class _Clock:
    """The time of the turns, moved by the test."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.now = 1000.0
        monkeypatch.setattr(_stdio_runtime, "time", SimpleNamespace(monotonic=lambda: self.now))


class _Screen(io.StringIO):
    """A terminal: what a person sees on it, and on its last line."""

    def isatty(self) -> bool:
        return True

    def lines(self) -> list[str]:
        return [_seen(line) for line in self.getvalue().split("\n")]

    def line(self) -> str:
        return self.lines()[-1]


def _seen(line: str) -> str:
    """What is left on a terminal of the writes of one line."""
    return line.rpartition("\r")[2].removeprefix("\x1b[K").removesuffix("\x1b[K")


def _on_a_screen(monkeypatch: pytest.MonkeyPatch) -> _Screen:
    made = _Screen()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(sys, "stdout", _stdio_runtime._Kept(made, 1))
    return made


def _download(lines: Any, megabytes: int) -> None:
    """A download's event, about one a second."""
    known = {"filesTotal": 3, "filesCached": 0, "bytesTotal": 90 * 1024**2, "sizesUnknown": 0}
    done = {"filesDone": 0, "bytesDone": megabytes * 1024**2, "percent": float(megabytes)}
    lines.event({"event": "downloading", **known, **done})


def _download_lines(instance: str) -> Any:
    lines = _generation_runtime._DownloadLines(
        f"[wfpy][agent] {instance}", ModelTable(name="m", model="org/m"), "h"
    )
    lines.event({"event": "downloading", "cache": "/c"})
    _download(lines, 0)  # what it will fetch: a line, no status
    return lines


def test_those_that_have_something_to_say_take_turns(monkeypatch: pytest.MonkeyPatch) -> None:
    """Two generations, whose lines are said again every quarter of a second,
    and a download, whose events come once a second: each holds the one line
    for two seconds, and what is seen of each is what it says then."""
    screen = _on_a_screen(monkeypatch)
    clock = _Clock(monkeypatch)
    download = _download_lines("get")
    seen: list[tuple[str, float]] = []
    for tick in range(4 * 24):
        clock.now = 1000.0 + tick / 4
        for name in ("draw", "paint"):
            _stdio_runtime.status_line(f"{name}: step {tick}", name)
        if tick % 4 == 0:
            _download(download, tick // 4 + 1)
        line = screen.line()
        who, _, said = line.removeprefix("[wfpy][agent] ").partition(": ")
        if who == "get":
            # The last thing the download said, a second old at most.
            assert said.startswith(f"downloading m: {tick // 4 + 1} MB of 90 MB"), line
        else:
            # The second generation's text is of the last look, or this one's.
            assert int(said.removeprefix("step ")) in (tick - 1, tick), line
        if not seen or seen[-1][0] != who:
            seen.append((who, clock.now - 1000))
    assert seen == [(who, 2.0 * turn) for turn, who in enumerate(("draw", "paint", "get") * 4)], (
        seen
    )
    assert screen.getvalue().count("\n") == 2, "a turn starts no line"


@pytest.mark.parametrize("term", ["xterm-256color", "dumb"])
def test_a_command_whose_stdout_is_its_answer_looks_on_a_terminals_stderr(
    monkeypatch: pytest.MonkeyPatch, term: str
) -> None:
    """``wfpy models needed`` and ``models list --check``: nothing on stdout,
    and nothing at all on a stderr that a program reads."""
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    monkeypatch.setattr(_generation_progress, "_TICK_S", 0.01)
    stdout = _on_a_screen(monkeypatch)
    monkeypatch.setenv("TERM", term)
    piped = io.StringIO()
    silent = _generation_progress.Looking(piped)
    silent.at("model", "vega")
    assert not silent._running
    stderr = _Screen()
    looking = _generation_progress.Looking(_stdio_runtime._Kept(stderr, 2))
    looking.at("lora", "style")
    try:
        told = "\r[wfpy] looking for the LoRA style, 0 s\x1b[K"
        told = told if term != "dumb" else "[wfpy] looking for the LoRA style\n"
        assert _until(lambda: stderr.getvalue() == told), stderr.getvalue()
    finally:
        looking.close()
    assert _until(lambda: not looking._running)
    assert stderr.getvalue() == told + ("\r\x1b[K" if term != "dumb" else "")
    assert stdout.getvalue() == piped.getvalue() == ""


def test_one_alone_keeps_the_line(monkeypatch: pytest.MonkeyPatch) -> None:
    screen = _on_a_screen(monkeypatch)
    clock = _Clock(monkeypatch)
    for tick in range(40):
        clock.now += 0.25
        _stdio_runtime.status_line(f"a: step {tick}", "a")
        assert screen.line() == f"a: step {tick}"
    # Its turn was over long ago: one that comes has the line at once.
    _stdio_runtime.status_line("b: step 1", "b")
    assert screen.line() == "b: step 1"


def test_the_end_of_one_gives_its_turn_to_the_next_at_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The clock stands still: no turn is over. The line said of an end takes
    the place of the words it ends, as with one agent alone."""
    screen = _on_a_screen(monkeypatch)
    _Clock(monkeypatch)
    for name in "abc":
        _stdio_runtime.status_line(f"{name}: step 1", name)
    assert screen.line() == "a: step 1"
    _stdio_runtime.remove_status_line("b")  # one that waits: nothing is seen of it
    assert screen.line() == "a: step 1"
    _stdio_runtime.remove_status_line("a")
    _stdio_runtime.say("a generated")
    assert screen.getvalue() == "\ra: step 1\x1b[K\r\x1b[Ka generated\n"
    _stdio_runtime.status_line("c: step 2", "c")
    assert screen.line() == "c: step 2"
    # A download's end, and one that failed: neither its words nor its turn
    # stay.
    for closes in (False, True):
        _stdio_runtime.remove_status_line("c")
        download = _download_lines("get")
        _download(download, 9)
        _stdio_runtime.status_line("c: step 3", "c")
        assert "9 MB of 90 MB" in screen.line()
        if closes:
            download.close()
            _download(download, 10)  # an event that was on its way
        else:
            download.event({"event": "downloaded", "bytes": 9, "seconds": 1})
            assert "downloaded m: " in screen.lines()[-2]
        assert not [line for line in screen.lines() if "9 MB of 90 MB" in line]
        _stdio_runtime.status_line("c: step 4", "c")
        assert screen.line() == "c: step 4"


def test_a_firing_whose_download_failed_holds_no_turn(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The firing's end gives up the turn of a download that had none."""
    source = _project(tmp_path, '[models.m]\nengine = "fake"\n')
    said: list[bool] = []

    def generate(*args: Any, on_load_event: Any, **kwargs: Any) -> Any:
        for event in ({"cache": "/c"}, {"filesTotal": 1}, {"filesTotal": 1, "percent": 5.0}):
            on_load_event({"event": "downloading", **event})
        said.append(len(_stdio_runtime._saying) == 1)
        raise RuntimeError("the hub is gone")

    monkeypatch.setattr(_model_host_client, "generate", generate)
    screen = _on_a_screen(monkeypatch)
    failure = firing_tests._ran(_flow(_drawer("m"), File), tmp_path, source_path=source)
    assert said == [True] and "the hub is gone" in str(failure), screen.getvalue()
    assert not _stdio_runtime._saying


def test_one_that_went_without_a_word_holds_no_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    screen = _on_a_screen(monkeypatch)
    clock = _Clock(monkeypatch)
    _stdio_runtime.status_line("gone: 1 MB", "gone")
    shown = set()
    for _ in range(80):
        clock.now += 0.25
        _stdio_runtime.status_line("a: step", "a")
        _stdio_runtime.status_line("b: step", "b")
        if clock.now > 1000 + 2 * _stdio_runtime._GONE_S:
            shown.add(screen.line())
    assert shown == {"a: step", "b: step"}


def test_a_firing_that_fails_says_no_more_stages(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Its thread ends with it, in the middle of a stage."""
    source = _project(tmp_path, '[models.m]\nengine = "fake"\n')
    made: list[Any] = []

    def generate(*args: Any, on_load_event: Any, **kwargs: Any) -> Any:
        on_load_event({"event": "building"})
        (progress,) = made
        assert _until(lambda: progress._running)
        raise RuntimeError("the host is gone")

    class Kept(_generation_progress.Progress):
        def __init__(self, *args: Any) -> None:
            super().__init__(*args)
            made.append(self)

    monkeypatch.setattr(_generation_runtime, "Progress", Kept)
    monkeypatch.setattr(_model_host_client, "generate", generate)
    failure = firing_tests._ran(_flow(_drawer("m"), File), tmp_path, source_path=source)
    (progress,) = made
    try:
        assert "the host is gone" in str(failure)
        assert progress.closed and _until(lambda: not progress._running)
    finally:
        progress.closed = True


def test_a_stage_that_ends_gives_its_turn_up(monkeypatch: pytest.MonkeyPatch) -> None:
    """The firings' own threads, where a turn is never over by its time: the
    second is seen when the first has nothing to say yet of its next stage,
    and the first again when the second has made its picture."""
    screen = _on_a_screen(monkeypatch)
    monkeypatch.setattr(_stdio_runtime, "TURN_S", 1e9)
    monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 0.0)
    first, second = (_generation_progress.Progress(name, "m", None) for name in "ab")
    try:
        first.event({"event": "started"})
        first.event({"event": "step", "step": 1, "steps": 2})
        assert _until(lambda: "a: step 1 of 2" in screen.line()), screen.getvalue()
        second.event({"event": "started"})
        assert _until(lambda: second in _stdio_runtime._saying)
        assert "a: step 1 of 2" in screen.line()
        monkeypatch.setattr(_generation_progress, "SAID_AFTER_S", 1.0)
        first.event({"event": "step", "step": 2, "steps": 2})
        assert _until(lambda: "b: generating" in screen.line()), screen.getvalue()
        assert _until(lambda: first in _stdio_runtime._saying)  # "finishing", a second later
        assert "b: generating" in screen.line()
        second.close()
        assert _until(lambda: "a: finishing" in screen.line()), screen.getvalue()
    finally:
        second.close()
        first.close()
    assert _until(lambda: screen.line() == "" and not _stdio_runtime._saying)


_CHILD = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "sys.path.insert(0, {src!r}); from wfpy.cli import main; main()"
)


@contextlib.contextmanager
def _wfpy_run(tmp_path: Path, source: str, kind: str) -> Iterator[tuple[Any, Callable[[], str]]]:
    """``wfpy run`` of a flow of the agent ``a``, its stdout and stderr one
    terminal or one pipe, and what has come out of it. The test opens its
    gates before it leaves."""
    Path(source).write_text(
        "from wfpy import File, Port, agent, connect, workflow\n\n\n"
        '@agent(prompt="{in.In}", transport="local", model="m")\n'
        "class Draw:\n    class Ports:\n"
        '        In = Port[str](direction="in")\n'
        '        Out = Port[File](direction="out", ext=".png")\n\n\n'
        '@workflow(inputs={"In": str}, outputs={"Out": File})\n'
        "def flow() -> None:\n"
        '    a = Draw()\n    connect("In", a.In)\n    connect(a.Out, "Out")\n'
    )
    end, side = os.openpty() if kind == "terminal" else os.pipe()
    src = str(Path(_stdio_runtime.__file__).resolve().parents[1])
    out = ["--out-dir", str(tmp_path / "out"), "--run-id", "r", "--input", "In=x"]
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD.format(src=src), "run", source, *out],
        stdin=side if kind == "terminal" else subprocess.DEVNULL,
        stdout=side,
        stderr=side,
        env={**os.environ, "TERM": "xterm-256color", "COLUMNS": "200", "PYTHONPATH": src},
        start_new_session=True,
    )
    os.close(side)
    parts: list[bytes] = []

    def read() -> None:
        with contextlib.suppress(OSError):
            while part := os.read(end, 65536):
                parts.append(part)

    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    try:
        yield child, lambda: b"".join(parts).decode(errors="replace").replace("\r\n", "\n")
    finally:
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        reader.join(30)
        os.close(end)


@pytest.mark.parametrize("kind", ["terminal", "pipe"])
def test_a_failure_s_line_starts_a_line_of_its_own(tmp_path: Path, kind: str) -> None:
    """The generation fails while its stage is said: the terminal's line is
    taken away before the failure's comes, and a pipe's was a whole line."""
    gate, source = _held(tmp_path, "step2", table="exit_at_step = 2\n")
    with _wfpy_run(tmp_path, source, kind) as (child, text):
        stage = "a: step 2 of 4, " if kind == "terminal" else "a: step 2 of 4\n"
        try:
            assert _until(lambda: stage in text(), 60), text()
        finally:
            gate.open("step2")
        assert child.wait(60) == 1
    seen = [_seen(line) for line in text().split("\n")]
    failed = [line for line in seen if "the engine 'fake' with the model 'm'" in line]
    assert [line.partition(": ")[0] for line in failed] == [
        "[wfpy][agent] a FAILED on fire #0 after 0 API request(s)",
        "Error",
    ], seen
    # What a person sees of the stage: nothing on the terminal, a line in a log.
    left = [line for line in seen if "step 2 of 4" in line]
    assert left == ([] if kind == "terminal" else ["[wfpy][agent] a: step 2 of 4"])


@pytest.mark.parametrize("signals", [1, 2])
def test_a_ctrl_c_in_a_generation_on_a_terminal(tmp_path: Path, signals: int) -> None:
    """``wfpy run`` on a terminal, stopped while the line of its steps is
    there: the stop's line starts a line of its own, no stage's comes after
    it, and the process ends by SIGINT."""
    gate, source = _held(tmp_path, "step2", table="ignore_cancel = true\n" * (signals == 2))
    with _wfpy_run(tmp_path, source, "terminal") as (child, text):
        try:
            assert _until(lambda: "\r[wfpy][agent] a: step 2 of 4, " in text(), 60), text()
            os.killpg(child.pid, signal.SIGINT)
            assert _until(lambda: "wfpy: stopping: waiting for a " in text()), text()
            if signals == 2:
                os.killpg(child.pid, signal.SIGINT)
            assert child.wait(60) == -signal.SIGINT
        finally:
            gate.open("step2")
    before, _, after = text().partition("wfpy: stopping: waiting for a ")
    assert before.endswith(("\n", "\r\x1b[K")), before[-80:]
    assert "step 2 of 4" not in after and "\x1b" not in after, after
