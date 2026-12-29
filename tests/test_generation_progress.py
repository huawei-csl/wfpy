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
    _generation_progress,
    _generation_runtime,
    _model_host_client,
    _stdio_runtime,
    action,
    connect,
    guard,
    run,
    task,
    workflow,
)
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
        self.stdout = os.fdopen(side, "w", buffering=1 if kind == "terminal" else -1)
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


class _Run:
    """A run on a thread of its own, which the test holds and lets go."""

    def __init__(self, flow: Any, tmp_path: Path, source: str, **kwargs: Any) -> None:
        self.failure: BaseException | None = None

        def target() -> None:
            self.failure = firing_tests._ran(flow, tmp_path, source_path=source, **kwargs)

        self.thread = threading.Thread(target=target, daemon=True)
        self.thread.start()

    def ended(self) -> None:
        self.thread.join(60)
        assert not self.thread.is_alive() and self.failure is None, self.failure


def _held(tmp_path: Path, *points: str, table: str = "") -> tuple[_Gate, str]:
    gate = _Gate(tmp_path)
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
    """A terminal: `line` is what a person sees on its last line."""

    def isatty(self) -> bool:
        return True

    def line(self) -> str:
        return self.getvalue().rpartition("\n")[2].rpartition("\r")[2].removesuffix("\x1b[K")


def _on_a_screen(monkeypatch: pytest.MonkeyPatch) -> _Screen:
    made = _Screen()
    monkeypatch.setenv("TERM", "xterm-256color")
    monkeypatch.setenv("COLUMNS", "200")
    monkeypatch.setattr(sys, "stdout", made)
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
    looking = _generation_progress.Looking(stderr)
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
    # A download's end, and one that failed: its last words stay, as they do
    # with one alone, and its turn does not.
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
            assert "9 MB of 90 MB" in screen.getvalue().splitlines()[-2]
            assert "downloaded m: " in screen.getvalue().splitlines()[-1]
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


@pytest.mark.parametrize("signals", [1, 2])
def test_a_ctrl_c_in_a_generation_on_a_terminal(tmp_path: Path, signals: int) -> None:
    """``wfpy run`` on a terminal, stopped while the line of its steps is
    there: the stop's line starts a line of its own, no stage's comes after
    it, and the process ends by SIGINT."""
    gate, source = _held(tmp_path, "step2", table="ignore_cancel = true\n" * (signals == 2))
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
    end, side = os.openpty()
    src = str(Path(_stdio_runtime.__file__).resolve().parents[1])
    out = ["--out-dir", str(tmp_path / "out"), "--run-id", "r", "--input", "In=x"]
    child = subprocess.Popen(
        [sys.executable, "-c", _CHILD.format(src=src), "run", source, *out],
        stdin=side,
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

    def text() -> str:
        return b"".join(parts).decode(errors="replace").replace("\r\n", "\n")

    try:
        assert _until(lambda: "\r[wfpy][agent] a: step 2 of 4, " in text(), 60), text()
        os.killpg(child.pid, signal.SIGINT)
        assert _until(lambda: "wfpy: stopping: waiting for a " in text()), text()
        if signals == 2:
            os.killpg(child.pid, signal.SIGINT)
        assert child.wait(60) == -signal.SIGINT
    finally:
        gate.open("step2")
        if child.poll() is None:
            os.killpg(child.pid, signal.SIGKILL)
            child.wait()
        reader.join(30)
        os.close(end)
    before, _, after = text().partition("wfpy: stopping: waiting for a ")
    assert before.endswith(("\n", "\r\x1b[K")), before[-80:]
    assert "step 2 of 4" not in after and "\x1b" not in after, after
