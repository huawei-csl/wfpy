"""``wfpy models`` commands whose output nobody reads any more, stopped.

A reader that has stopped reading and keeps its pipe open (a pager on its
first page, a terminal held by Ctrl-S) holds back a write for as long as it
likes. A pull's lines were written on the thread that reads its model host:
that thread waited in the write with the stream's lock, the host's next
lines and its answer to a cancel were not read, and the command's last line
waited for the lock on the main thread, where Python handles no signal: no
number of Ctrl-C ended ``wfpy models pull``. Its lines are written by a
thread of their own now (`_stdio_runtime.LineWriter`), and the last writes
of a stop are each given up within a bound (`cli._models_interrupted`).

Each row is the command in a child process of its own session, its host and
the download the stand-ins' (``tests/model_host_stubs``), its streams pipes
filled to their last byte before it starts, or a pseudo-terminal.
"""

from __future__ import annotations

import json
import os
import re
import select
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator

import pytest

import test_generation_diffusers as diffusers_tests
from test_generation_diffusers import (
    _child_env,
    _children_within,
    _gone_within,
    _incomplete,
    _no_whole_weights,
    _notes_in,
    _project,
    _publish,
    _wfpy_partials,
)
from wfpy import _model_host as host_program
from wfpy import _model_host_client, _stdio_runtime, cli

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pipes, terminals and SIGINT")

stub_python = diffusers_tests.stub_python

#: What a bound is given beside its own length, for a machine whose
#: processors are all taken: the bound itself is the code's.
_LOADED_S = 4.0
#: What a pull whose lines nobody reads says of it, once, after its stop.
_UNREAD = re.compile(
    r"wfpy: nothing reads the lines of this pull\. The pull (is stopped|had ended)\. wfpy waits "
    r"[1-3] more seconds? for a reader, then ends without sending the rest\. Press Ctrl-C again "
    r"to end it now\.\n"
)
#: How long the end of a host and its download takes at most here: neither
#: is stuck.
_HOST_END_S = 3.0
_VEGA = '[models.vega]\nmodel = "org/vega"\nvariant = "fp16"\n'
_FILLER = b"."

#: The command, with its terminal its own where it has one, and what a row
#: waits for before it goes on written to a file: each rewrite of the status
#: line as it begins and returns, the main thread's wait for the last line
#: of a pull, each write of the command's own to a stream, and each Ctrl-C as a handler
#: has it, wfpy's or Python's own.
_COMMAND = """
import faulthandler, fcntl, itertools, os, signal, sys, termios, time
signal.signal(signal.SIGINT, signal.default_int_handler)
faulthandler.dump_traceback_later(120, exit=True, file=open(sys.argv[1] + "/stacks", "w"))
if os.isatty(0):
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
from wfpy import _generation_runtime, _stdio_runtime, cli

from wfpy._model_host_client import ModelHost

marks, argv = sys.argv[1], sys.argv[2:]

set_to, handler = signal.signal, signal.getsignal

def noted(by):
    if not callable(by):
        return by
    whose = "python " if by is signal.default_int_handler else "wfpy "
    def _noted(signum, frame):
        with open(marks + "/ctrl-c", "a") as fp:
            fp.write(whose)
        return by(signum, frame)
    _noted.by = by
    return _noted

signal.signal = lambda signum, by: set_to(signum, noted(by))
signal.getsignal = lambda signum: getattr(handler(signum), "by", handler(signum))
signal.signal(signal.SIGINT, signal.default_int_handler)
for bound in ("_UNREAD_S", "_LAST_WRITES_S"):
    if "TEST" + bound in os.environ:
        setattr(cli, bound, float(os.environ["TEST" + bound]))

def marked(name, call):
    def _marked(*args, **how):
        with open(f"{marks}/{name}", "a") as fp:
            fp.write("(")
        given = call(*args, **how)
        with open(f"{marks}/{name}", "a") as fp:
            fp.write(")")
        return given
    return _marked

status_line, rewrites = _generation_runtime.status_line, itertools.count()

def rewritten(text, *args, **how):
    # Another text each time: one that is there already is not written again.
    return status_line(f"{text} {next(rewrites)}", *args, **how)

_generation_runtime.status_line = marked("rewrites", rewritten)
cli.print = marked("answer", print)
if "LineWriter" in vars(_stdio_runtime):
    _stdio_runtime.LineWriter.make = marked("make", _stdio_runtime.LineWriter.make)
    cli.flush_stdout = marked("answer", cli.flush_stdout)
if os.environ.get("SLOW_TO_FINISH"):
    finish = ModelHost._finish

    def finished_and_slept(host):
        finish(host)
        time.sleep(1.5)

    ModelHost._finish = marked("finish", finished_and_slept)
if os.environ.get("STOPPED_AT_ITS_CLOSE"):
    close = ModelHost.close

    def stopped_and_closed(host):
        os.kill(host.pid, signal.SIGSTOP)
        close(host)

    ModelHost.close = marked("close", stopped_and_closed)
sys.argv = ["wfpy", *argv]
cli.main()
"""


def _fill(fd: int) -> None:
    """Write into *fd* until it takes not one byte more."""
    os.set_blocking(fd, False)
    for piece in (_FILLER * 4096, _FILLER):
        try:
            while True:
                os.write(fd, piece)
        except BlockingIOError:
            pass
    os.set_blocking(fd, True)


def _terminal_until(master: int, text: str, seconds: float = 60) -> str:
    """What a terminal shows until *text* is there."""
    shown, deadline = b"", time.monotonic() + seconds
    while text.encode() not in shown:
        assert time.monotonic() < deadline, (text, shown)
        if select.select([master], [], [], 0.1)[0]:
            shown += os.read(master, 65536)
    return shown.decode(errors="replace")


class _Pipe:
    """A pipe for a child's stream: with *stalled*, filled to its last byte,
    and not read until `read` is called."""

    def __init__(self, stalled: bool) -> None:
        self.end, self.given = os.pipe()
        self.parts: list[bytes] = []
        self._thread: threading.Thread | None = None
        if stalled:
            _fill(self.given)

    def read(self) -> None:
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while part := os.read(self.end, 65536):
            self.parts.append(part)

    def text(self) -> str:
        return b"".join(self.parts).lstrip(_FILLER).decode(errors="replace")

    def whole(self) -> str:
        if self._thread is None:
            self.read()
        assert self._thread is not None
        self._thread.join(30)
        return self.text()


class _Command:
    """``wfpy models ...`` (or *of* another command) in a child process, the
    streams named in *stalled* held back."""

    started: list[_Command] = []

    def __init__(
        self,
        tmp_path: Path,
        source: str,
        *argv: str,
        of: str = "models",
        stalled: tuple[str, ...] = (),
        terminal: int | None = None,
        more: dict[str, str] | None = None,
    ) -> None:
        script = tmp_path / "models.py"
        script.write_text(_COMMAND)
        self.marks = tmp_path / "marks"
        self.marks.mkdir(exist_ok=True)
        self.out, self.err = _Pipe("stdout" in stalled), _Pipe("stderr" in stalled)
        env = _child_env(tmp_path)
        env.pop("PYTHONUNBUFFERED", None)  # written as Python has it
        env.update(more or {})
        if terminal is not None:
            env["TERM"] = "xterm"
        given = (self.out.given, self.err.given) if terminal is None else (terminal, terminal)
        self.proc = subprocess.Popen(
            [sys.executable, str(script), str(self.marks), of, *argv],
            cwd=str(Path(source).parent),
            stdin=subprocess.DEVNULL if terminal is None else terminal,
            stdout=given[0],
            stderr=given[1],
            env=env,
            start_new_session=True,
        )
        os.close(self.out.given)
        os.close(self.err.given)
        for name, pipe in (("stdout", self.out), ("stderr", self.err)):
            if name not in stalled:
                pipe.read()
        self.pids: list[int] = []
        _Command.started.append(self)

    def until(self, ready: Any, what: str, seconds: float = 60) -> None:
        deadline = time.monotonic() + seconds
        while not ready():
            assert self.proc.poll() is None, (what, self.proc.returncode, self.err.text())
            assert time.monotonic() < deadline, f"no {what}"
            time.sleep(0.01)

    def until_held(self, name: str) -> None:
        """Until the call *name* marks (`_COMMAND`) has begun and does not
        return: it waits for a reader."""
        mark, since = self.marks / name, time.monotonic()

        def _held() -> bool:
            nonlocal since
            if not mark.exists() or not mark.read_text().endswith("("):
                since = time.monotonic()
            return time.monotonic() - since > 0.5

        self.until(_held, f"{name} held")

    def host_and_download(self) -> list[int]:
        """The pids of its model host and of the host's download."""
        (host,) = _children_within(self.proc.pid, 60)
        self.pids += [host, *_children_within(host, 60)]
        assert len(self.pids) == 2, self.pids
        return self.pids

    def ctrl_c(self) -> None:
        """One more, and until its handler has it: of two that come before
        the main thread runs again, as on a loaded machine, Python calls the
        handler for one alone. Nothing where the command has ended."""
        noted = self.marks / "ctrl-c"
        had = noted.stat().st_size if noted.exists() else 0
        self.proc.send_signal(signal.SIGINT)
        deadline = time.monotonic() + 30
        while self.proc.poll() is None and not (noted.exists() and noted.stat().st_size > had):
            assert time.monotonic() < deadline, "the Ctrl-C reached no handler"
            time.sleep(0.005)

    def ended_by_sigint(self, seconds: float) -> None:
        """Within *seconds*, its host and download gone too."""
        try:
            code = self.proc.wait(seconds)
        except subprocess.TimeoutExpired:
            raise AssertionError(f"still running after {seconds:g} s") from None
        assert code == -signal.SIGINT, (code, self.err.text()[-3000:])
        handled = self.marks / "ctrl-c"
        assert not handled.exists() or "python" not in handled.read_text()
        assert _gone_within(self.pids, host_program.PARENT_POLL_S + 10), self.pids

    def end(self) -> None:
        for pid in (self.proc.pid, *self.pids[:1]):
            try:
                os.killpg(pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
        self.proc.wait(10)
        for pipe in (self.out, self.err):
            if pipe._thread is None:
                os.close(pipe.end)


@pytest.fixture(autouse=True)
def _end_commands() -> Iterator[None]:
    """A command a failed test left running is ended, with its host."""
    yield
    while _Command.started:
        _Command.started.pop().end()


def _events(text: str) -> list[dict[str, Any]]:
    return [json.loads(line) for line in text.splitlines()]


def _in_flight(tmp_path: Path, command: _Command) -> int:
    """The bytes wfpy's partial file of the download holds, once it has some."""
    command.until(lambda: sum(_wfpy_partials(tmp_path, "org/vega").values()), "partial file")
    return sum(_wfpy_partials(tmp_path, "org/vega").values())


def _pull(
    tmp_path: Path,
    python: str,
    *argv: str,
    stalled: tuple[str, ...] = (),
    terminal: int | None = None,
    host: str = "",
    more: dict[str, str] | None = None,
    **env: Any,
) -> _Command:
    _publish(tmp_path, "org/vega")
    source = _project(tmp_path, python, _VEGA, host=host, **env)
    return _Command(
        tmp_path, source, "pull", "vega", *argv, stalled=stalled, terminal=terminal, more=more
    )


@pytest.mark.parametrize("presses", [1, 4])
@pytest.mark.parametrize("stalled", [("stdout",), ("stderr",), ("stdout", "stderr")], ids="+".join)
@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_ctrl_c_ends_a_pull_whose_reader_stopped_reading(
    tmp_path: Path, stub_python: str, how: tuple[str, ...], stalled: tuple[str, ...], presses: int
) -> None:
    """One ends it: the download stopped, the line nobody reads given up,
    the process ended by SIGINT, wfpy's partial file kept and no other; the
    line on a stream that is read is there. More of them end it sooner."""
    command = _pull(tmp_path, stub_python, *how, stalled=stalled, WFPY_STUB_DOWNLOAD_S=20)
    flight = _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    for _ in range(presses - 2):
        time.sleep(0.1)  # while the host ends, and after
        command.ctrl_c()
    if presses > 1:
        # The last one once the host is gone: only the lines are waited for.
        assert _gone_within(command.pids, 30)
        command.ctrl_c()
        command.ended_by_sigint(cli._LAST_WRITES_S / 2)
    command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
    kept = _wfpy_partials(tmp_path, "org/vega")
    assert len(kept) == 1 and sum(kept.values()) >= flight, kept
    assert _incomplete(tmp_path, "org/vega") == []
    assert _no_whole_weights(tmp_path, "org/vega")
    assert _notes_in(tmp_path / "hf" / "hub" / "models--org--vega")
    for name, pipe in (("stdout", command.out), ("stderr", command.err)):
        said = pipe.whole()
        assert "Traceback" not in said and "Fatal Python error" not in said, said
        if name in stalled:
            assert said == "", said
        elif name == "stdout" and how:
            ends = [e for e in _events(said) if e["event"] == "end"]
            assert len(ends) == 1 or (presses > 1 and not ends), said
            for end in ends:
                assert end["outcome"] == "stopped"
                assert end["bytesKept"] == sum(kept.values())
        elif name == "stderr" and not how and presses == 1:
            assert "interrupted: the download was stopped" in said, said
            assert re.search(r"with .* of 1 file in flight", said), said
        elif name == "stderr" and how and presses == 1:
            # The person is told why it does not end yet.
            line = _UNREAD.fullmatch(said)
            assert line is not None and line[1] == "is stopped", said
        elif name == "stderr" and how:
            assert said == "", said  # a stop that waits no longer


@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_reader_that_reads_on_has_every_line_of_a_stopped_pull(
    tmp_path: Path, stub_python: str, how: tuple[str, ...]
) -> None:
    """Within the bound of the last writes: in their order, the stop's line
    last, and Python's own end, as soon as they are read. One that is slow,
    but reads, is not said to take nothing."""
    command = _pull(
        tmp_path,
        stub_python,
        *how,
        stalled=("stdout",),
        more={"TEST_UNREAD_S": "30", "TEST_LAST_WRITES_S": "60"},
        WFPY_STUB_DOWNLOAD_S=20,
    )
    _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    command.until_held("make")
    command.out.read()
    command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    said = command.out.whole()
    if not how:
        assert said.startswith("downloading vega (org/vega) into"), said
        assert "interrupted: the download was stopped" in command.err.whole()
        return
    events = _events(said)
    assert command.err.whole() == ""
    assert events[0]["event"] == "start" and events[-1]["outcome"] == "stopped", events
    assert events[-1]["bytesKept"] == sum(_wfpy_partials(tmp_path, "org/vega").values())


def test_a_pulls_lines_are_read_as_they_are_said(tmp_path: Path, stub_python: str) -> None:
    """Into a pipe too, while the download goes on (Python writes a pipe a
    block at a time)."""
    command = _pull(tmp_path, stub_python, WFPY_STUB_DOWNLOAD_S=3)
    command.until(lambda: "\n  9 files, " in command.out.text(), "the plan's line")
    assert "downloading vega (org/vega) into" in command.out.text().splitlines()[0]
    command.host_and_download()
    command.ctrl_c()
    command.ended_by_sigint(_HOST_END_S + _LOADED_S)
    assert command.err.whole().startswith("interrupted: the download was stopped")


@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_reader_that_stopped_reading_does_not_hold_the_download(
    tmp_path: Path, stub_python: str, how: tuple[str, ...]
) -> None:
    """The host is read all the same, so that a download that goes well is
    not taken for one that receives nothing (``download_stall_s``). A reader
    that reads on has the lines, the last line of how far it was alone among
    those, and the pull's end is waited for as long as it likes."""
    command = _pull(
        tmp_path,
        stub_python,
        *how,
        stalled=("stdout",),
        host="download_stall_s = 4",
        WFPY_STUB_DOWNLOAD_S=2,
    )
    host, _ = command.host_and_download()
    assert _gone_within([host], 60)
    command.until_held("make")
    assert not _no_whole_weights(tmp_path, "org/vega")
    command.out.read()
    assert command.proc.wait(30) == 0, command.err.text()
    said = command.out.whole()
    assert command.err.whole() == ""
    if not how:
        lines = said.splitlines()
        assert lines[0].startswith("downloading vega (org/vega) into"), said
        assert lines[-1].startswith("vega: pulled: 9 files"), said
        assert any(" on average" in line for line in lines[1:-1]), said
        return
    events = _events(said)
    assert [e["event"] for e in events] == ["start", "progress", "end"], events
    assert events[2]["outcome"] == "done" and events[2]["files"] == 9, events


@pytest.mark.parametrize("reads_on", [False, True], ids=["not read", "read on"])
@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_ctrl_c_ends_a_pull_whose_last_line_nobody_reads(
    tmp_path: Path, stub_python: str, how: tuple[str, ...], reads_on: bool
) -> None:
    """The download has ended and its last line waits for its reader. The
    lines of JSON have one ``end`` whatever comes after it, for a reader
    that reads on before the process is gone or after."""
    command = _pull(tmp_path, stub_python, *how, stalled=("stdout",))
    command.until_held("make")
    command.ctrl_c()
    if reads_on:
        command.out.read()
    command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    assert not _no_whole_weights(tmp_path, "org/vega")
    err, out = command.err.whole(), command.out.whole()
    if not how:
        assert err == "interrupted: the pull had ended, and nothing of it was stopped\n"
    elif reads_on:
        events = _events(out)
        assert [e.get("outcome") for e in events if e["event"] == "end"] == ["done"], events
        assert events[-1]["event"] == "end" and err == "", err
    else:
        line = _UNREAD.fullmatch(err)
        assert line is not None and line[1] == "had ended" and out == "", err


def test_a_pull_whose_reader_is_gone_stops_with_nobody_reading_stderr(
    tmp_path: Path, stub_python: str
) -> None:
    """The first line that finds no reader stops the pull, and the line that
    says so on stderr does not hold the stop."""
    command = _pull(
        tmp_path, stub_python, "--json-lines", stalled=("stderr",), WFPY_STUB_DOWNLOAD_S=20
    )
    flight = _in_flight(tmp_path, command)
    command.host_and_download()
    os.close(command.out.end)
    command.out.end = os.open(os.devnull, os.O_RDONLY)
    command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
    assert sum(_wfpy_partials(tmp_path, "org/vega").values()) >= flight
    assert _incomplete(tmp_path, "org/vega") == []


@pytest.mark.parametrize("presses", [1, 4])
@pytest.mark.parametrize("stalled", [("stdout",), ("stderr",), ("stdout", "stderr")], ids="+".join)
@pytest.mark.parametrize(
    ("of", "argv"),
    [("models", ["list", "--check"]), ("engines", ["check", "fake", "--real", "--json"])],
    ids=["models", "engines"],
)
def test_a_ctrl_c_ends_a_check_whose_reader_stopped_reading(
    tmp_path: Path,
    stub_python: str,
    of: str,
    argv: list[str],
    stalled: tuple[str, ...],
    presses: int,
) -> None:
    """While it waits for its host."""
    _publish(tmp_path, "org/vega")
    slow = tmp_path / "slow-python"
    slow.write_text(f'#!/bin/sh\nsleep 5\nexec {stub_python} "$@"\n')
    slow.chmod(0o755)
    source = _project(tmp_path, str(slow), _VEGA)
    command = _Command(tmp_path, source, *argv, of=of, stalled=stalled)
    command.pids = _children_within(command.proc.pid, 60)
    assert command.pids
    for _ in range(presses):
        command.ctrl_c()
        time.sleep(0.4 if presses > 1 else 0)
    command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
    if "stderr" not in stalled:
        assert command.err.whole() == "interrupted: the check was stopped\n"


@pytest.mark.parametrize(
    ("of", "argv", "stopped"),
    [("models", ["list", "--check"], "check"), ("engines", ["list"], "list")],
    ids=["models", "engines"],
)
def test_a_ctrl_c_ends_a_list_nobody_reads(
    tmp_path: Path, stub_python: str, of: str, argv: list[str], stopped: str
) -> None:
    """The check has ended, and the main thread writes the list itself."""
    source = _project(tmp_path, stub_python, '[models.sketch]\nengine = "fake"\n')
    command = _Command(tmp_path, source, *argv, of=of, stalled=("stdout",))
    command.until_held("answer")
    command.ctrl_c()
    command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    assert command.err.whole() == f"interrupted: the {stopped} was stopped\n"


@pytest.mark.parametrize("held", ["ctrl-s", "not read"])
@pytest.mark.parametrize("presses", [1, 4])
def test_a_ctrl_c_ends_a_pull_on_a_terminal_that_is_held(
    tmp_path: Path, stub_python: str, held: str, presses: int
) -> None:
    """Its status line, rewritten in place, waits for a terminal that shows
    nothing more (Ctrl-S typed; a window that is not read), with the lock
    of the status line: a SIGINT ends the pull all the same."""
    ours, theirs = os.openpty()
    try:
        command = _pull(tmp_path, stub_python, terminal=theirs, WFPY_STUB_DOWNLOAD_S=20)
        _terminal_until(ours, "\r  ")
        flight = _in_flight(tmp_path, command)
        command.host_and_download()
        if held == "ctrl-s":
            os.write(ours, b"\x13")
        else:
            _fill(theirs)
        command.until_held("rewrites")
        for _ in range(presses):
            command.ctrl_c()
            time.sleep(0.4 if presses > 1 else 0)
        command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
        assert sum(_wfpy_partials(tmp_path, "org/vega").values()) >= flight
        assert _incomplete(tmp_path, "org/vega") == []
    finally:
        os.close(ours)
        os.close(theirs)


def test_a_ctrl_c_typed_on_a_terminal_held_by_ctrl_s_shows_the_stop(
    tmp_path: Path, stub_python: str
) -> None:
    """The Ctrl-C itself lets the terminal go on: the lines that waited are
    shown, the stop's last, on a line of its own."""
    ours, theirs = os.openpty()
    try:
        command = _pull(tmp_path, stub_python, terminal=theirs, WFPY_STUB_DOWNLOAD_S=20)
        _terminal_until(ours, "\r  ")
        _in_flight(tmp_path, command)
        command.host_and_download()
        os.write(ours, b"\x13")
        command.until_held("rewrites")
        os.write(ours, b"\x03")
        said = _terminal_until(ours, "goes on from them")
        command.ended_by_sigint(cli._LAST_WRITES_S + _HOST_END_S + _LOADED_S)
        # In the place of the line that said how far it was, and none after.
        assert "\x1b[Kinterrupted: the download was stopped" in said, said
        assert said.rstrip().endswith("goes on from them"), said
    finally:
        os.close(ours)
        os.close(theirs)


def test_a_stopped_pull_whose_reader_goes_away_ends(tmp_path: Path, stub_python: str) -> None:
    """While the stop's last lines wait for it: it stopped nothing, and it is
    not waited for."""
    command = _pull(
        tmp_path,
        stub_python,
        "--json-lines",
        stalled=("stdout",),
        more={"TEST_UNREAD_S": "4"},
        WFPY_STUB_DOWNLOAD_S=20,
    )
    _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    command.until_held("make")
    os.close(command.out.end)
    command.out.end = os.open(os.devnull, os.O_RDONLY)
    command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    assert command.err.whole() == ""


def test_a_ctrl_c_in_the_close_of_a_host_closes_it_again(tmp_path: Path, stub_python: str) -> None:
    """The first one comes as the pull, done, closes a host that does not
    end; the second kills it: none is left behind, stopped."""
    command = _pull(tmp_path, stub_python, more={"STOPPED_AT_ITS_CLOSE": "1"})
    command.pids = _children_within(command.proc.pid, 60)
    command.until_held("close")
    command.ctrl_c()
    command.until(lambda: "((" in (command.marks / "close").read_text(), "the second close")
    command.ctrl_c()
    command.ended_by_sigint(_HOST_END_S + _LOADED_S)
    assert command.err.whole().startswith("interrupted: ")


def test_a_ctrl_c_while_the_hosts_are_killed_is_kept(tmp_path: Path, stub_python: str) -> None:
    """The third one, before the kill the second began has ended: the
    process ends with the kill, and not 5 seconds later with its lines."""
    command = _pull(
        tmp_path,
        stub_python,
        stalled=("stdout",),
        more={"SLOW_TO_FINISH": "1"},
        WFPY_STUB_DOWNLOAD_S=20,
    )
    _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    command.until((command.marks / "finish").exists, "the host's end")
    command.ctrl_c()
    command.until(lambda: (command.marks / "finish").read_text().count("(") > 1, "the kill")
    command.ctrl_c()
    command.ended_by_sigint(cli._LAST_WRITES_S)
    assert "Traceback" not in command.err.whole()


_SWALLOWED = """
import signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
from wfpy import cli

with cli._interrupted_once():
    said = "begun"
    while True:
        try:
            if said:
                print(said, flush=True)
                said = ""
            while True:
                time.sleep(0.05)
        except KeyboardInterrupt:
            said = "swallowed"
"""


def test_a_command_that_loses_its_interrupt_is_ended_by_the_next_ones(tmp_path: Path) -> None:
    """The first Ctrl-C raised where nothing takes it (a ``__del__``): the
    ones after it raise nothing, and end the process."""
    proc = subprocess.Popen(
        [sys.executable, "-c", _SWALLOWED],
        stdout=subprocess.PIPE,
        text=True,
        env=_child_env(tmp_path),
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None
        assert proc.stdout.readline() == "begun\n"
        proc.send_signal(signal.SIGINT)
        assert proc.stdout.readline() == "swallowed\n"
        deadline = time.monotonic() + 30
        while proc.poll() is None and time.monotonic() < deadline:
            proc.send_signal(signal.SIGINT)
            time.sleep(0.1)
        assert proc.wait(1) == -signal.SIGINT
        assert proc.stdout.read() == ""
    finally:
        proc.kill()
        proc.wait(10)


@pytest.mark.parametrize("reader", ["slow", "held", "nothing to write"])
def test_only_a_line_held_for_the_whole_bound_is_said_not_to_be_read(
    capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    """A reader that takes a line now and then is not said to take none,
    however long they take together; nor is one that had every line there
    was, while the last is not made yet."""
    monkeypatch.setattr(cli, "_UNREAD_S", 1.0)
    writer, sent, go = _stdio_runtime.LineWriter(), [], threading.Event()
    began = time.monotonic()
    if reader == "nothing to write":
        writer.make(lambda: None)
    else:
        for _ in range(20):
            writer.put(lambda: go.wait(0.1 if reader == "slow" else 30))
        writer.put(lambda: sent.append(True))
    cli._say_unread(writer, sent, "The pull is stopped.", by=began + 2.9)
    said, took = capsys.readouterr().err, time.monotonic() - began
    go.set()
    writer.close()
    if reader == "held":
        assert _UNREAD.fullmatch(said) and took >= 1.0, said
    else:
        assert said == "" and took >= 1.9


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc")
def test_a_killed_process_the_disk_holds_is_said_once_and_not_waited_for_twice(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A thread of it waits for the disk (an ``fsync``), which no signal
    ends, while its first thread, whose state ``/proc/<pid>/stat`` gives, is
    dead already: it is still there, with its files and its locks."""
    proc = subprocess.Popen(["sleep", "60"], start_new_session=True)
    held = 4_000_000  # past any pid
    for path, state in ((f"{held}", "Z"), (f"{held}/task/{held}", "Z"), (f"{held}/task/1", "D")):
        (tmp_path / path).mkdir(parents=True)
        (tmp_path / path / "stat").write_text(f"1 (python) {state} 1 {proc.pid} 0")
    (tmp_path / "self" / "fd").mkdir(parents=True)
    monkeypatch.setattr(_model_host_client, "_PROC", tmp_path)
    monkeypatch.setattr(_model_host_client, "GROUP_GONE_WAIT_S", 0.5)
    there: set[int] = set()
    try:
        _model_host_client._end_group(proc.pid, "gpu", [], there)
        assert there == {held}
        assert f"model host 'gpu': its process {held} is ended, but the disk" in caplog.text
        monkeypatch.setattr(_model_host_client, "GROUP_GONE_WAIT_S", 60.0)
        began = time.monotonic()
        _model_host_client._end_group(proc.pid, "gpu", [], there)
        assert time.monotonic() - began < 30 and len(caplog.records) == 1, caplog.text
    finally:
        proc.kill()
        proc.wait(10)
    (tmp_path / f"{held}/task/1/stat").write_text("1 (python) X 1 1 0")
    assert _model_host_client._let_go(held)


def test_a_line_writer_makes_each_write_in_its_order(caplog: pytest.LogCaptureFixture) -> None:
    """One that waits and is replaced by the next of its kind is not made, a
    write that fails does not keep the next, and one left before the close
    is made after it."""
    writer, made, hold = _stdio_runtime.LineWriter(), [], threading.Event()
    begun = threading.Event()

    def held() -> None:
        begun.set()
        hold.wait(30)
        made.append("first")

    def broken() -> None:
        made.append("broken")
        raise RuntimeError("no such line")

    writer.put(held, replaces=True)
    assert begun.wait(30)
    for n in range(3):  # the first is being made: it is not replaced
        writer.put(lambda n=n: made.append(f"far {n}"), replaces=True)
    writer.put(broken)
    writer.put(lambda: made.append("far 3"), replaces=True)
    hold.set()
    with pytest.raises(ZeroDivisionError):
        writer.make(lambda: 1 / 0)
    assert made == ["first", "far 2", "broken", "far 3"]
    assert "a line could not be written" in caplog.text
    last = threading.Event()
    writer.put(last.set)
    writer.close()
    assert last.wait(30)
