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
the download the stand-ins' (``engines/diffusers/tests/model_host_stubs``), its streams pipes
filled to their last byte before it starts, or a pseudo-terminal.
"""

from __future__ import annotations

import argparse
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
from typing import Any, Callable, Iterator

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
#: What a pull whose lines nobody reads says of it, once, after its stop,
#: and the time it says it waits: what is left of the two bounds.
_UNREAD = re.compile(
    r"wfpy: nothing reads the lines of this pull\. The pull (is stopped|had ended|had failed)\. "
    rf"wfpy waits {cli._LAST_WRITES_S - cli._UNREAD_S:g} more seconds for a reader, then ends "
    r"without sending the rest\. Press Ctrl-C again to end it now\.\n"
)
_SLOW = "wfpy: the reader of this pull's lines is slow. The pull is stopped. "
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
import argparse, faulthandler, fcntl, itertools, os, signal, sys, termios, time
signal.signal(signal.SIGINT, signal.default_int_handler)
faulthandler.dump_traceback_later(120, exit=True, file=open(sys.argv[1] + "/stacks", "w"))
if os.isatty(0):
    fcntl.ioctl(0, termios.TIOCSCTTY, 0)
from wfpy import _generation_runtime, _stdio_runtime, cli

from wfpy._model_host_client import ModelHost

if os.environ.get("IGNORES_SIGINT"):
    signal.signal(signal.SIGINT, signal.SIG_IGN)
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
if not os.environ.get("IGNORES_SIGINT"):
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

if hasattr(_generation_runtime, "_pull_events"):
    pull_events = _generation_runtime._pull_events

    def noted_events(*given, **how):
        on_event = pull_events(*given, **how)

        def _noted(event):
            on_event(event)
            if event.get("filesTotal"):
                open(marks + "/figures", "w").close()

        return _noted

    _generation_runtime._pull_events = noted_events
status_line, rewrites = _generation_runtime.status_line, itertools.count()

def rewritten(text, *args, **how):
    # Another text each time: one that is there already is not written again.
    return status_line(f"{text} {next(rewrites)}", *args, **how)

_generation_runtime.status_line = marked("rewrites", rewritten)
cli.print = marked("answer", print)
if "LineWriter" in vars(_stdio_runtime):
    _stdio_runtime.LineWriter.make = marked("make", _stdio_runtime.LineWriter.make)
    cli.flush_stdout = marked("answer", cli.flush_stdout)
if hasattr(cli, "_Pull"):
    cli._Pull._hand_over_the_end = marked("make", cli._Pull._hand_over_the_end)
if os.environ.get("SLOW_AT"):
    # A step of the start that takes long, for a Ctrl-C in it.
    of, step = (cli, "_is_lora") if os.environ["SLOW_AT"] == "lookup" else (
        argparse.ArgumentParser, "parse_args")
    began = getattr(of, step)

    def taken(*args, **how):
        given = began(*args, **how)
        if not os.path.exists(marks + "/start"):
            open(marks + "/start", "w").close()
            time.sleep(1.0)
        return given

    setattr(of, step, taken)
if os.environ.get("SLOW_TO_COUNT"):
    kept = cli._kept_on_disk

    def counted(where):
        time.sleep(0.5)
        return kept(where)

    cli._kept_on_disk = counted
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
    """Write into *fd* until it takes not one byte more, a moment later
    either: a terminal hands on what it was given on a thread of the
    kernel's. Through an opening of its own (Linux), so that a write of the
    child's to the same terminal does not find it non-blocking."""
    own = os.open(f"/dev/fd/{fd}", os.O_WRONLY | os.O_NOCTTY | os.O_NONBLOCK)
    os.set_blocking(own, False)
    try:
        full = 0
        while full < 3:
            full += 1
            for piece in (_FILLER * 4096, _FILLER):
                try:
                    while os.write(own, piece):
                        full = 0
                except BlockingIOError:
                    pass
            time.sleep(0.02)
    finally:
        os.set_blocking(own, True)
        os.close(own)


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
        self._gone = False
        if stalled:
            _fill(self.given)

    def read(self) -> None:
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def go(self) -> None:
        """The reader goes away, and what is written after it finds none."""
        self._gone = True
        assert self._thread is not None
        self._thread.join(30)
        os.close(self.end)

    def _read(self) -> None:
        while not self._gone:
            if select.select([self.end], [], [], 0.05)[0]:
                if not (part := os.read(self.end, 65536)):
                    return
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
    there: bool = True,
    **env: Any,
) -> _Command:
    """``wfpy models pull vega``, of a model the hub has, or has not."""
    if there:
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
    command.until((command.marks / "figures").exists, "the first figures")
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
    # Its figures are the last the host said, whose lines were not written.
    assert events[-1]["filesTotal"] == 9, events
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


@pytest.mark.parametrize("then", ["read on", "ctrl-c", "ctrl-c, read on"])
@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_failed_pull_says_its_error_whoever_stopped_reading(
    tmp_path: Path, stub_python: str, how: tuple[str, ...], then: str
) -> None:
    """The hub has no such model, and nobody reads stdout: the error is on
    stderr before any Ctrl-C, once, and the stop says that the pull had
    failed. The lines of JSON have their ``end`` too for a reader that reads
    on, the failure in it."""
    command = _pull(tmp_path, stub_python, *how, stalled=("stdout",), there=False)
    command.until(lambda: command.err.text().endswith("\n"), "the error")
    error = command.err.text()
    assert error.startswith("Error: ") and "org/vega" in error, error
    if "ctrl-c" in then:
        command.ctrl_c()
    if "read on" in then:
        command.out.read()
    if then == "read on":
        assert command.proc.wait(30) == 1
    else:
        command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    out, err = command.out.whole(), command.err.whole()
    assert err.startswith(error), err
    after = err[len(error) :]
    if "read on" in then and how:
        end = _events(out)[-1]
        assert end["event"] == "end" and end["outcome"] == "failed", end
        assert error == f"Error: {end['message']}\n" and after == "", err
    elif then == "read on":
        assert after == "", err
    elif how:
        line = _UNREAD.fullmatch(after)
        assert line is not None and line[1] == "had failed" and out == "", err
    else:
        assert after == (
            "interrupted: the pull had failed already, and nothing of it was stopped\n"
        )


@pytest.mark.parametrize("at", ["arguments", "lookup"])
@pytest.mark.parametrize("how", [(), ("--json-lines",)], ids=["lines", "json-lines"])
def test_a_ctrl_c_before_the_download_began_says_so(
    tmp_path: Path, stub_python: str, how: tuple[str, ...], at: str
) -> None:
    """While the command reads its arguments, or looks up the name: the lines
    of JSON have their one ``end`` all the same."""
    command = _pull(tmp_path, stub_python, *how, more={"SLOW_AT": at})
    command.until((command.marks / "start").exists, "its start")
    command.ctrl_c()
    command.ended_by_sigint(_LOADED_S)
    out, err = command.out.whole(), command.err.whole()
    if not how:
        assert err == "interrupted: the pull was stopped before its download began\n"
        assert out == ""
        return
    (end,) = _events(out)
    assert err == "" and end.pop("v") == 1
    assert end == {
        "event": "end",
        "name": "vega",
        "kind": "model",
        "outcome": "stopped",
        **dict.fromkeys(["filesDone", "filesTotal", "bytesDone", "bytesTotal", "bytesKept"]),
    }


@pytest.mark.parametrize("ended", ["done", "failed", "done, SIGINT ignored"])
def test_a_reader_that_goes_once_the_pull_has_ended_stopped_nothing(
    tmp_path: Path, stub_python: str, ended: str
) -> None:
    """Its last lines wait for a reader that closes the pipe: the pull did
    what it did, and its status says it. Where SIGINT is ignored (a script's
    job in the background) a reader that goes stops no pull at all."""
    ignored = "ignored" in ended
    command = _pull(
        tmp_path,
        stub_python,
        "--json-lines",
        stalled=() if ignored else ("stdout",),
        there=ended != "failed",
        more={"IGNORES_SIGINT": "1"} if ignored else None,
        WFPY_STUB_DOWNLOAD_S=3 if ignored else 0,
    )
    if ignored:
        command.until(lambda: '"start"' in command.out.text(), "its first line")
        command.out.go()
    else:
        if ended == "done":
            command.until_held("make")
        else:
            command.until(lambda: command.err.text().endswith("\n"), "the error")
        os.close(command.out.end)
        command.out.end = os.open(os.devnull, os.O_RDONLY)
    code = command.proc.wait(60)
    err = command.err.whole()
    if ended == "failed":
        assert code == 1 and err.startswith("Error: ") and err.count("\n") == 1, err
        return
    assert (code, err) == (
        0,
        "wfpy: the pull had ended. The reader of its last lines is gone\n",
    )
    assert not _no_whole_weights(tmp_path, "org/vega")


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


def test_a_second_ctrl_c_leaves_the_end_its_moment(tmp_path: Path, stub_python: str) -> None:
    """Pressed again while what the download kept is counted for the ``end``,
    which its reader is there to take."""
    command = _pull(
        tmp_path, stub_python, "--json-lines", more={"SLOW_TO_COUNT": "1"}, WFPY_STUB_DOWNLOAD_S=20
    )
    _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    command.until((command.marks / "make").exists, "the last line")
    command.ctrl_c()
    command.ended_by_sigint(cli._LAST_WRITES_S)
    end = _events(command.out.whole())[-1]
    assert end["event"] == "end" and end["outcome"] == "stopped", end
    assert end["bytesKept"] == sum(_wfpy_partials(tmp_path, "org/vega").values())


_SWALLOWED = """
import signal, sys, time
signal.signal(signal.SIGINT, signal.default_int_handler)
from wfpy import cli

def command():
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

cli._Interrupts().until(command, cli._models_interrupted)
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


_SWEPT = """
import atexit, os, signal, sys
signal.signal(signal.SIGINT, signal.default_int_handler)
from wfpy import _generation_runtime, _model_host_client, _stdio_runtime, cli
folder, ends = sys.argv[1:]
sys.argv = ["wfpy", "models", "pull", "vega", "--json-lines"]
whose = {cli.__file__, _stdio_runtime.__file__}
at = seen = 0

def point():
    # Where CPython handles a signal: as a function begins, and as a call
    # into C ends.
    global seen
    seen += 1
    if seen == at:
        sys.settrace(None)
        sys.setprofile(None)
        signal.raise_signal(signal.SIGINT)

def begins(frame, event, arg):
    if frame.f_code.co_filename in whose:
        point()

def ended(frame, event, arg):
    if event == "c_return" and frame.f_code.co_filename in whose:
        point()

def _pulled(*given, **how):
    os.write(2, b"ended ")
    if ends == "failed":
        failed = ValueError("vega: a gated model")
        failed.parts = {"page": "https://hub/vega"}
        raise failed
    return {"downloaded": True, "path": "there", "files": 1, "bytes": 1}

def swept(args, command=cli.cmd_models):
    sys.setprofile(ended)
    sys.settrace(begins)
    command(args)

cli._pulled, cli.cmd_models = _pulled, swept
while True:
    pid = os.fork()
    if pid == 0:
        break
    code = os.waitstatus_to_exitcode(os.waitpid(pid, 0)[1])
    with open(f"{folder}/codes", "a") as fp:
        fp.write(f"{code} ")
    if at and code in (0, 1):
        os._exit(0)  # there is no such point: all were swept
    at += 1
for fd in (1, 2):
    os.dup2(os.open(f"{folder}/{at}-{fd}", os.O_WRONLY | os.O_CREAT), fd)
if at == 0:
    atexit.register(signal.raise_signal, signal.SIGINT)
cli.main()
"""


@pytest.mark.skipif(not hasattr(os, "fork"), reason="forks a process a point")
@pytest.mark.parametrize("ends", ["done", "failed"])
def test_a_ctrl_c_at_any_point_of_a_pull_ends_it_with_its_one_last_line(
    tmp_path: Path, ends: str
) -> None:
    """At each point of the command's own code, from its begin to its end,
    where Python handles a signal, and in the interpreter's own end (the
    first process): it ends by SIGINT, with one ``end`` that says what the
    pull did, and no traceback."""
    script = tmp_path / "swept.py"
    script.write_text(_SWEPT)
    ran = subprocess.run(
        [sys.executable, str(script), str(tmp_path), ends],
        cwd=tmp_path,
        env=_child_env(tmp_path),
        capture_output=True,
        text=True,
        timeout=600,
        start_new_session=True,
    )
    assert ran.returncode == 0, ran.stderr
    *codes, last = map(int, (tmp_path / "codes").read_text().split())
    assert len(codes) > 50 and last == (ends == "failed"), (codes, last)
    outcomes = []
    for at, code in enumerate(codes):
        out, err = ((tmp_path / f"{at}-{fd}").read_text() for fd in (1, 2))
        (end,) = _events(out) or [{}]
        outcomes.append(end.get("outcome"))
        assert code == -signal.SIGINT and "Traceback" not in err, (at, code, out, err)
        assert outcomes[-1] == (ends if "ended " in err else "stopped"), (at, out, err)
        # A failure's facts beside its message, whoever says it.
        assert (end.get("page") == "https://hub/vega") is (outcomes[-1] == "failed"), end
    assert set(outcomes) == {"stopped", ends}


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
    monkeypatch.setattr(_model_host_client, "GROUP_END_S", 1.0)
    there: set[int] = set()
    try:
        _model_host_client._end_group(proc.pid, "gpu", [], there)
        assert there == {held}
        assert f"model host 'gpu': its process {held} is ended, but the disk" in caplog.text
        monkeypatch.setattr(_model_host_client, "GROUP_END_S", 60.0)
        began = time.monotonic()
        _model_host_client._end_group(proc.pid, "gpu", [], there)
        assert time.monotonic() - began < 30 and len(caplog.records) == 1, caplog.text
    finally:
        proc.kill()
        proc.wait(10)
    (tmp_path / f"{held}/task/1/stat").write_text("1 (python) X 1 1 0")
    assert _model_host_client._let_go(held)


def _said_of_a_reader(
    monkeypatch: pytest.MonkeyPatch, reads: Callable[[int], None], kept_s: float = 0
) -> tuple[bool, list[str], str]:
    """`_Pull._hand_over_the_end` of a pull whose stdout is a full pipe that
    *reads* reads: whether the ``end`` was written, what stderr was told,
    and what the pipe had after its filler."""
    ours, theirs = os.pipe()
    _fill(theirs)
    told: list[str] = []
    monkeypatch.setattr(cli, "_on_err", told.append)
    monkeypatch.setattr(cli, "_kept_on_disk", lambda where: time.sleep(kept_s))
    monkeypatch.setattr(cli, "_UNREAD_S", 1.5)
    monkeypatch.setattr(cli, "_LAST_WRITES_S", 2.5)
    stream = os.fdopen(theirs, "w")
    monkeypatch.setattr(sys, "stdout", stream)
    pull = cli._Pull(argparse.Namespace(name="vega", lora=False, json_lines=True))
    reader = threading.Thread(target=reads, args=(ours,), daemon=True)
    reader.start()
    was = signal.getsignal(signal.SIGINT)
    try:
        written = pull._hand_over_the_end()
    finally:
        signal.signal(signal.SIGINT, was)
    pull.err.make(lambda: None)
    rest = b""
    if written:
        reader.join(60)
        stream.close()
        while part := os.read(ours, 65536):
            rest += part
    # What the writer still holds goes nowhere, and not into a closed pipe.
    if not written:
        nowhere = os.open(os.devnull, os.O_WRONLY)
        os.dup2(nowhere, theirs)
        os.close(nowhere)
    os.close(ours)
    return written, told, rest.lstrip(_FILLER).decode()


@pytest.mark.parametrize("reader", ["slow", "stops", "none", "all read"])
def test_a_reader_is_said_to_read_nothing_only_where_it_does(
    monkeypatch: pytest.MonkeyPatch, reader: str
) -> None:
    """By what the pipe holds, not by a write that has not returned: that one
    waits for a page of it, 4096 bytes, which a slow reader takes long to
    read. The bound is counted from the last byte taken, and what is slow by
    itself is not the reader's."""
    stop = threading.Event()

    def reads(fd: int) -> None:
        if reader == "all read":
            while select.select([fd], [], [], 0.5)[0] and os.read(fd, 65536) != b"":
                pass
            return
        # A byte at a time, longer than both bounds and far from a page.
        until = time.monotonic() + {"slow": 4.0, "stops": 2.0, "none": 0}[reader]
        while time.monotonic() < until:
            os.read(fd, 1)
            time.sleep(0.05)
        if reader == "slow":
            os.read(fd, 8192)
        stop.wait(0.1)

    began = time.monotonic()
    written, told, rest = _said_of_a_reader(monkeypatch, reads, 2.0 if reader == "all read" else 0)
    took = time.monotonic() - began
    nothing = [line for line in told if "nothing reads" in line]
    if reader in ("slow", "all read"):
        assert written and '"outcome": "stopped"' in rest and nothing == [], told
        assert [line[: len(_SLOW)] for line in told] == ([_SLOW] if reader == "slow" else [])
    else:
        assert not written and len(nothing) == 1, told
        assert "waits 1 more second for a reader" in nothing[0], nothing
        # From the last byte, which came a moment before the 2 seconds.
        assert took >= (4.2 if reader == "stops" else 2.5), took


def test_a_slow_reader_of_a_stopped_pull_has_its_end(tmp_path: Path, stub_python: str) -> None:
    """The command itself: 500 bytes a second, so that no write of its lines
    returns for longer than both bounds. It is waited for, and said to be
    slow, once."""
    command = _pull(
        tmp_path, stub_python, "--json-lines", stalled=("stdout",), WFPY_STUB_DOWNLOAD_S=20
    )
    _in_flight(tmp_path, command)
    command.host_and_download()
    command.ctrl_c()
    until = time.monotonic() + cli._LAST_WRITES_S + 3.0
    while time.monotonic() < until:
        command.out.parts.append(os.read(command.out.end, 50))
        time.sleep(0.1)
    command.out.read()
    command.ended_by_sigint(cli._LAST_WRITES_S + _LOADED_S)
    err = command.err.whole()
    assert err.startswith(_SLOW) and err.count("\n") == 1, err
    end = _events(command.out.whole())[-1]
    assert end["event"] == "end" and end["outcome"] == "stopped", end


def test_what_a_pull_says_of_its_reader_has_the_codes_figures() -> None:
    """The document's example is the line the code says, and the times beside
    it, there and in the changelog, are the bounds."""
    root = Path(__file__).resolve().parents[1]
    unread, left = f"{cli._UNREAD_S:g}", f"{cli._LAST_WRITES_S - cli._UNREAD_S:g}"
    document = (root / "docs" / "model-downloads.md").read_text(encoding="utf-8")
    assert _UNREAD.search(document), "the example is not the line"
    said = " ".join(document.split())
    assert f"has taken nothing for {unread} seconds" in said
    assert f"taken nothing for {cli._LAST_WRITES_S:g} seconds" in said
    changes = " ".join((root / "CHANGELOG.md").read_text(encoding="utf-8").split())
    assert f"after {unread} seconds that nothing reads the lines" in changes
    assert f"{left} more seconds" in changes


def test_a_fault_of_wfpys_own_has_its_end_and_its_traceback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    def _pulled(*given: Any) -> dict[str, Any]:
        raise KeyError("size")

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cli, "_pulled", _pulled)
    monkeypatch.setattr(sys, "argv", ["wfpy", "models", "pull", "vega", "--json-lines"])
    monkeypatch.setattr(sys, "stdout", sys.stdout)
    monkeypatch.setattr(sys, "stderr", sys.stderr)
    with pytest.raises(KeyError):
        cli.main()
    (end,) = _events(capfd.readouterr().out)
    assert (end["outcome"], end["code"], end["message"]) == ("failed", "failed", "KeyError: 'size'")


def test_what_stderr_is_told_is_never_written_to_stdout(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """``print(file=None)`` takes stdout, whose lines are JSON alone."""
    monkeypatch.setattr(sys, "stderr", None)
    cli._on_err("Error: no")
    assert capsys.readouterr().out == ""


def test_a_line_that_says_the_end_goes_before_the_progress_that_waits() -> None:
    """Where a reader holds the line being written alone: a line that is
    only being written now keeps those after it."""
    writer, made, begun = _stdio_runtime.LineWriter(), [], threading.Event()
    hold = threading.Event()

    def held() -> None:
        begun.set()
        hold.wait(30)
        made.append("held")

    for held_s, order in ((0.0, ["held", "start", "far", "end"]), (0.5, ["held", "start", "end"])):
        made.clear()
        begun.clear()
        hold.clear()
        writer.HELD_S = 0.4 if held_s else 60.0
        writer.put(held)
        assert begun.wait(30)
        writer.put(lambda: made.append("start"))
        writer.put(lambda: made.append("far"), replaces=True)
        time.sleep(held_s)
        end = writer.leave(lambda: made.append("end"), last=True)
        assert not end(0.01)
        hold.set()
        assert end(30)
        assert made == order
    writer.close()


def test_an_error_beside_a_held_line_is_said_after_it() -> None:
    """The lines of how far a check is, on stderr (`cli._lines_beside`): the
    main thread says the error, and would wait for the stream behind the
    line that is held, where Python handles no Ctrl-C."""
    made: list[str] = []
    for error in (ValueError, SystemExit):
        with pytest.raises(error):
            with cli._lines_beside() as lines:
                lines.put(lambda: (time.sleep(0.3), made.append("far")))
                raise error("no such engine")
        assert made.pop() == "far"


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
