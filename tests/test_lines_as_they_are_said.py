"""A run's line reaches its reader when it is said.

Python writes a pipe or a file a block at a time, so an agent's ``start``
line, or a task's ``print``, reached the editor that ran ``wfpy run`` when
the block was full or the next flush came: the end of a firing of a minute.
wfpy's own lines are flushed as they are said (`_stdio_runtime.say`), and
under ``wfpy run`` the streams are written a line at a time, a task's prints
too (`keep_the_streams`).

Each row holds a firing until the test lets it go, and lets it go only once
it has read the line. The last rows are a reader that stops reading and
keeps its pipe open (a pager on its first page): a write to it blocks, and
the process ends all the same, by itself after one Ctrl-C once its firings
have ended, and at once at a further one.
"""

from __future__ import annotations

import argparse
import io
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import test_run_without_a_reader as harness
from test_run_without_a_reader import _Piped, _project, _record, _release, _until
from wfpy import _stdio_runtime, cli
from wfpy import _stop_runtime as stops

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pipes and SIGINT to a group")

_end_children = harness._end_children

#: What a bound is given beside its own length, for a machine whose
#: processors are all taken: the bound itself is the code's.
_LOADED_S = 3.0


@pytest.fixture(autouse=True)
def _buffered_as_python_has_it(monkeypatch: pytest.MonkeyPatch) -> None:
    """The tester's ``PYTHONUNBUFFERED`` would deliver every line."""
    monkeypatch.delenv("PYTHONUNBUFFERED", raising=False)


class _Read:
    """What has come of a child's stream so far, read on a thread."""

    def __init__(self, stream: Any) -> None:
        self._parts: list[bytes] = []
        self._stream = stream
        self._thread = threading.Thread(target=self._read, daemon=True)
        self._thread.start()

    def _read(self) -> None:
        while part := os.read(self._stream.fileno(), 65536):
            self._parts.append(part)

    def text(self) -> str:
        return b"".join(self._parts).decode(errors="replace")

    def whole(self) -> str:
        self._thread.join(30)
        return self.text()


#: The first stop's line, and the command's last writes, marked as each
#: begins.
_ENDING = (
    "_waiting = _stop._say_waiting; _stop._say_waiting = lambda firings: "
    "((_marks / 'saying').touch(), _waiting(firings)); "
    "import wfpy.cli as _cli; _last = _cli.last_writes; "
    "_cli.last_writes = lambda *writes, **bounds: "
    "((_marks / 'ending').touch(), _last(*writes, **bounds))[1]; "
)


def _run(tmp_path: Path, workflow: str, *more: str, stdin: int | None = None) -> _Piped:
    """``wfpy run`` of the project's *workflow*, its stop's requests marked
    (`harness._requests`), and its last writes."""
    return _Piped(
        tmp_path,
        harness._MARKED + _ENDING + "from wfpy.cli import main; main()",
        ["wfpy", "run", str(_project(tmp_path)), "--workflow", workflow]
        + ["--out-dir", str(tmp_path / "out"), "--run-id", "r", "--input", 'Text="x"', *more],
        stdin,
    )


#: A task that prints without a flush and is then held.
_SAYS = """

@task
class Says:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        print("printed on stdout")
        print("printed on stderr", file=sys.stderr)
        _held("held")
        return In


@workflow(inputs={"Text": str}, outputs={"Out": str})
def says() -> None:
    a = Says()
    connect("Text", a.In)
    connect(a.Out, "Out")
"""


def test_a_generations_lines_are_read_while_it_generates(tmp_path: Path) -> None:
    child = _run(tmp_path, "drawn")
    out, err = _Read(child.proc.stdout), _Read(child.proc.stderr)
    gate = tmp_path / "gate"
    for line in ("[wfpy][agent] a (Draw) start:", "model host 'default' started", "loaded gated"):
        _until(lambda line=line: line in out.text(), child, f"{line!r} while it is held")
    assert "generated" not in out.text() and not (gate / "generate.open").exists()
    (gate / "generate.open").touch()
    assert child.ended() == 0, err.whole()
    assert "generated Out" in out.whole()


@pytest.mark.parametrize("to", ["pipes", "a file"])
def test_a_tasks_prints_are_read_while_it_is_held(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, to: str
) -> None:
    """Its own ``print``, with no flush, on both streams; into a file too
    (``wfpy run x.py > log``, read by a ``tail -f``)."""
    monkeypatch.setattr(harness, "_FLOW", harness._FLOW + _SAYS)
    if to == "pipes":
        child = _run(tmp_path, "says")
        out, err = _Read(child.proc.stdout), _Read(child.proc.stderr)
        _until(lambda: "printed on stdout\n" in out.text(), child, "the task's print")
        _until(lambda: "printed on stderr\n" in err.text(), child, "the task's print on stderr")
        _release(tmp_path)
        assert child.ended() == 0
        return
    log = tmp_path / "log"
    with log.open("wb") as file, monkeypatch.context() as patched:
        popen = subprocess.Popen
        patched.setattr(
            subprocess,
            "Popen",
            lambda *a, **kw: popen(*a, **{**kw, "stdout": file, "stderr": subprocess.STDOUT}),
        )
        child = _run(tmp_path, "says")
    for line in ("printed on stdout\n", "printed on stderr\n"):
        _until(lambda line=line: line in log.read_text(), child, f"{line!r} in the file")
    _release(tmp_path)
    assert child.proc.wait(60) == 0


_LIBRARY = """
import sys
sys.path.insert(0, sys.argv[1])
import flow
from wfpy import run
before = (sys.stdout, sys.stdout.line_buffering, sys.stdout.write_through)
run(flow.drawn, {"Text": "x"}, out_dir=sys.argv[2], run_id="r")
print("same", before == (sys.stdout, sys.stdout.line_buffering, sys.stdout.write_through))
print("a block", not sys.stdout.line_buffering)
"""


def test_wfpys_lines_are_read_as_they_are_said_under_a_library_caller(tmp_path: Path) -> None:
    """``run()`` from a program: wfpy's lines are delivered, and the
    program's streams stay as they are."""
    source = _project(tmp_path)
    child = _Piped(
        tmp_path, f"exec({_LIBRARY!r})", ["caller", str(source.parent), str(tmp_path / "out")]
    )
    out, err = _Read(child.proc.stdout), _Read(child.proc.stderr)
    _until(lambda: "a (Draw) start:" in out.text(), child, "the start line")
    _until(lambda: "loaded gated" in out.text(), child, "the loaded line")
    (tmp_path / "gate" / "generate.open").touch()
    assert child.ended() == 0, err.whole()
    assert "same True\na block True\n" in out.whole()


def test_say_writes_to_a_stream_that_has_no_flush(monkeypatch: pytest.MonkeyPatch) -> None:
    class Tee:
        def __init__(self) -> None:
            self.text = ""

        def write(self, text: str) -> int:
            self.text += text
            return len(text)

    tee = Tee()
    _stdio_runtime.say("a line", file=tee)
    monkeypatch.setattr(sys, "stdout", tee)
    _stdio_runtime.say("another")
    assert tee.text == "a line\nanother\n"
    monkeypatch.setattr(sys, "stdout", None)
    _stdio_runtime.say("no stream at all")


def test_what_stdout_held_when_its_reader_went_does_not_stop_the_start(tmp_path: Path) -> None:
    """Setting the streams writes out what they hold: a reader gone by then
    is as one that goes later."""
    code = (
        "import sys; sys.stdout.write('held'); sys.stdin.readline(); "
        "from wfpy._stdio_runtime import keep_the_streams; keep_the_streams(); "
        "print('x'); sys.stderr.write(str((sys.stdout.line_buffering, sys.stdout.lost)))"
    )
    child = _kept_child(tmp_path, code)
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    child.stdout.close()
    child.stdin.write(b"\n")
    child.stdin.close()
    said = child.stderr.read().decode()
    child.stderr.close()
    assert (child.wait(60), said) == (0, "(True, True)")


def _kept_child(tmp_path: Path, code: str) -> subprocess.Popen[bytes]:
    """*code*, run with its streams kept, its stdout a pipe."""
    return subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=harness._env(tmp_path),
    )


@pytest.mark.parametrize("call", ["write(b'raw\\n')", "writelines([b'r', b'aw\\n'])"])
def test_a_line_of_bytes_is_read_as_it_is_written(tmp_path: Path, call: str) -> None:
    child = _kept_child(
        tmp_path,
        "import sys; from wfpy._stdio_runtime import keep_the_streams; keep_the_streams(); "
        f"sys.stdout.buffer.{call}; sys.stdin.readline()",
    )
    assert child.stdout is not None
    read = _Read(child.stdout)
    deadline = time.monotonic() + 60
    try:
        while read.text() != "raw\n":
            assert child.poll() is None and time.monotonic() < deadline, read.text()
            time.sleep(0.01)
    finally:
        child.communicate(b"\n", timeout=60)
    assert child.returncode == 0


def test_a_programs_own_stream_does_not_stop_the_start(tmp_path: Path) -> None:
    """One over stdout's descriptor (a ``sitecustomize``'s), whose
    ``reconfigure`` is not Python's: written as it is."""
    child = _kept_child(
        tmp_path,
        """
import sys
class Tee:
    def __init__(self, stream): self.stream = stream
    def write(self, text): return self.stream.write(text)
    def flush(self): self.stream.flush()
    def fileno(self): return 1
    def reconfigure(self): raise AssertionError("never called so")
sys.stdout = Tee(sys.stdout)
from wfpy._stdio_runtime import keep_the_streams
keep_the_streams()
print("a line")
""",
    )
    out, err = child.communicate(timeout=60)
    assert (child.returncode, out, err) == (0, b"a line\n", b"")


# ── A reader that stops reading ──────────────────────────────────────────

#: A task that prints more than a pipe holds, on the stream named.
_FLOODS = """

@task
class Floods:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        (MARKS / "flooding").touch()
        for _ in range(4096):
            print("x" * 255, file=getattr(sys, os.environ["FLOODED"]))
        (MARKS / "flooded").touch()
        return In


@workflow(inputs={"Text": str}, outputs={"Out": str})
def floods() -> None:
    a = Floods()
    connect("Text", a.In)
    connect(a.Out, "Out")
"""


def _bytes_waiting(stream: Any) -> int:
    import array
    import fcntl
    import termios

    held = array.array("i", [0])
    fcntl.ioctl(stream.fileno(), termios.FIONREAD, held)
    return held[0]


def _until_full(child: _Piped, stream: Any) -> None:
    """Until no more comes into the pipe: the print that would is blocked."""
    seen = [-1]

    def _full() -> bool:
        before, seen[0] = seen[0], _bytes_waiting(stream)
        time.sleep(0.2)
        return seen[0] > 4096 and before == seen[0]

    _until(_full, child, "the pipe full")


def _one_more(child: _Piped, tmp_path: Path, n: int) -> float:
    """A Ctrl-C, the run's *n*-th, waited for until the run has it alone, not
    until its stop has said its line; when it was sent."""
    sent = time.monotonic()
    os.killpg(child.pid, signal.SIGINT)
    _until((tmp_path / "marks" / f"request-{n}").exists, child, f"request {n}")
    return sent


@pytest.mark.parametrize("flooded", ["stdout", "stderr"])
def test_two_ctrl_c_end_a_run_whose_reader_stopped_reading(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flooded: str
) -> None:
    """The firing is blocked in its print, with the stream's lock: the
    stop's own lines do not wait for it, the run's record is written, and
    the process ends by SIGINT, within the one bound a stop at once has, the
    command's last writes included. The lines are read on the stream that is
    still read."""
    monkeypatch.setattr(harness, "_FLOW", harness._FLOW + _FLOODS)
    monkeypatch.setenv("FLOODED", flooded)
    child = _run(tmp_path, "floods")
    other = _Read(child.proc.stderr if flooded == "stdout" else child.proc.stdout)
    _until((tmp_path / "marks" / "flooding").exists, child, "the prints")
    _until_full(child, getattr(child.proc, flooded))
    assert not (tmp_path / "marks" / "flooded").exists()
    _one_more(child, tmp_path, 1)
    _until((tmp_path / "marks" / "saying").exists, child, "the first stop's line begun")
    second = _one_more(child, tmp_path, 2)
    assert child.proc.wait(30) == -signal.SIGINT
    took = time.monotonic() - second
    assert took < stops.STOP_WAITS_S + stops.END_S + stops.LATE_S + _LOADED_S, took
    error = _record(tmp_path / "out" / "r")["error"]
    assert error["stoppedAtOnce"] is True and error["resumeBy"] == "journal", error
    if flooded == "stdout":
        said = other.whole()
        assert "wfpy: stopping: waiting for a (an action) to end" in said, said
        assert "--resume-from=" in said, said


#: A task that fills the pipe of its stderr to the last byte, then is held
#: and prints nothing more: the run is blocked by no firing.
_FILLS = """

@task
class Fills:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        os.set_blocking(2, False)
        for size in (4096, 1):
            try:
                while True:
                    os.write(2, b"x" * size)
            except BlockingIOError:
                pass
        os.set_blocking(2, True)
        _held("held")
        return In


@workflow(inputs={"Text": str}, outputs={"Out": str})
def fills() -> None:
    a = Fills()
    connect("Text", a.In)
    connect(a.Out, "Out")
"""


@pytest.mark.parametrize("further", [False, True], ids=["by itself", "at a further Ctrl-C"])
def test_a_stopped_run_ends_whose_last_line_nobody_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, further: bool
) -> None:
    """One Ctrl-C, and the firing ends: the run is stopped, its checkpoint
    written, and only the command's last line is left to say, on a stream
    whose lock the stop's own first line holds. No Ctrl-C ended the process:
    Python handles no signal while it waits for that lock."""
    monkeypatch.setattr(harness, "_FLOW", harness._FLOW + _FILLS)
    child = _run(tmp_path, "fills")
    out = _Read(child.proc.stdout)
    _until((tmp_path / "marks" / "held").exists, child, "the pipe full and the firing held")
    harness._requests(child, tmp_path, 1)
    _release(tmp_path)
    _until((tmp_path / "marks" / "ending").exists, child, "the command's last writes")
    began = time.monotonic()
    if further:
        time.sleep(0.5)
        os.killpg(child.pid, signal.SIGINT)
    assert child.proc.wait(30) == -signal.SIGINT
    took = time.monotonic() - began
    if further:
        assert took < cli._LAST_WRITES_S - 1.0, took
    else:
        assert cli._LAST_WRITES_S - 0.5 < took < cli._LAST_WRITES_S + _LOADED_S, took
    error = _record(tmp_path / "out" / "r")["error"]
    assert error["resumeBy"] == "checkpoint" and "stoppedAtOnce" not in error, error
    assert "[wfpy][task] a finished" in out.whole()


#: An agent whose model asks the person at once, by the path a real agent's
#: question takes, beside `Floods`, which prints once the question is put.
_ASKS_AND_FLOODS = (
    _FLOODS.split("@workflow")[0].replace(
        '(MARKS / "flooding")',
        "while not (MARKS / 'asked').exists(): time.sleep(0.01)\n        " + '(MARKS / "flooding")',
    )
    + """
import wfpy.runner as _runner
from wfpy._agent_tools_runtime import AgentToolCall
from wfpy._invoke_runtime import _run_ask_user_tool


def _stand_in(spec, payload, verbose, **kwargs):
    try:
        call = AgentToolCall(id="c1", name="ask_user", arguments={"question": "Which?"})
        result = _run_ask_user_tool(call, kwargs.get("plan_options") or {})
    except Exception as exc:
        return "", [], exc, {}
    return result.stdout, [], None, {}


_runner._invoke_agent = _stand_in


@agent(prompt="ask", transport="mock", ask_user=True)
class Asks:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"Text": str}, outputs={"Out": str, "Said": str}, max_workers=2)
def asks_and_floods() -> None:
    a, b = Floods(), Asks()
    connect("Text", a.In)
    connect("Text", b.In)
    connect(a.Out, "Out")
    connect(b.Out, "Said")
"""
)


def test_a_question_is_cancelled_beside_a_print_nobody_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``wfpy run ... | less``, a question open on the terminal: the first
    Ctrl-C ends it and says so, though stdout, which its line comes after,
    is blocked by the other firing, and the second stops the run at once,
    its record and its line of the ledger written."""
    monkeypatch.setattr(harness, "_FLOW", harness._FLOW + _ASKS_AND_FLOODS)
    monkeypatch.setenv("FLOODED", "stdout")
    child = _run(tmp_path, "asks_and_floods", "--interactive", stdin=subprocess.PIPE)
    err = _Read(child.proc.stderr)
    _until(lambda: "your answer" in err.text(), child, "the question")
    (tmp_path / "marks" / "asked").touch()
    _until((tmp_path / "marks" / "flooding").exists, child, "the prints")
    _until_full(child, child.proc.stdout)
    harness._requests(child, tmp_path, 1)
    second = _one_more(child, tmp_path, 2)
    assert child.proc.wait(30) == -signal.SIGINT
    took = time.monotonic() - second
    assert took < stops.STOP_WAITS_S + stops.END_S + stops.LATE_S + _LOADED_S, took
    said = err.whole()
    places = [
        said.find(line)
        for line in (
            "not answered: the run is stopping",
            "wfpy: stopping: waiting",
            "--resume-from=",
        )
    ]
    assert -1 not in places and places == sorted(places), said
    assert _record(tmp_path / "out" / "r")["error"]["stoppedAtOnce"] is True
    assert len((tmp_path / "out" / "run-log.jsonl").read_text().splitlines()) == 1


class _Said:
    """A stream that keeps what is written to it and by whom."""

    encoding = "utf-8"

    def __init__(self) -> None:
        self.by: list[tuple[bool, str]] = []

    def write(self, text: str) -> int:
        self.by.append((threading.current_thread() is threading.main_thread(), text))
        return len(text)

    def flush(self) -> None:
        self.write("")


class _Ended(Exception):
    pass


@pytest.mark.parametrize("stop", ["first", "finished", "at once", "before the run"])
def test_the_main_thread_writes_nothing_itself_after_a_stop(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    """Every write of the command's end, the outputs of a run that had
    finished and the traceback of ``--verbose`` too, is on a thread the main
    one waits for: it can wait for a stream's lock for good, and be told of
    no Ctrl-C."""
    out, err = _Said(), _Said()
    monkeypatch.setattr(sys, "stdout", out)
    monkeypatch.setattr(sys, "stderr", err)

    def ended(**_: Any) -> None:
        raise _Ended

    monkeypatch.setattr(cli, "_end_by_sigint", ended)
    monkeypatch.setattr(cli, "_end_as_python_does", ended)
    monkeypatch.setattr(cli.logging, "shutdown", lambda: print("logs", file=sys.stderr))
    exc: KeyboardInterrupt = KeyboardInterrupt()
    if stop != "before the run":
        exc = stops.RunStopped(
            tmp_path / "r",
            at_once=stop == "at once",
            finished=stop == "finished",
            outputs={"Out": ["given"]} if stop == "finished" else None,
        )
    before = signal.getsignal(signal.SIGINT)
    try:
        with pytest.raises(_Ended):
            cli._interrupted(argparse.Namespace(verbose=True), exc, "the last line")
        assert signal.getsignal(signal.SIGINT) is cli._end_at_once
    finally:
        signal.signal(signal.SIGINT, before)
    assert not [text for main, text in out.by + err.by if main]
    said = "".join(text for _, text in err.by)
    assert "KeyboardInterrupt" in said or "RunStopped" in said, said
    assert "the last line\n" in said and ("logs" in said) == (stop == "at once"), said
    assert ("  Out: given\n" in "".join(text for _, text in out.by)) == (stop == "finished")


def test_the_last_writes_after_a_stop_at_once_end_by_the_stops_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Whatever their own bound: the stop has one end. A write that is not
    made holds back neither stream's next for longer than its share."""
    monkeypatch.setattr(cli, "_LAST_WRITES_AT_ONCE_S", 60.0)
    let_go = threading.Event()
    made: list[str] = []
    began = time.monotonic()
    try:
        assert not _stdio_runtime.last_writes(
            lambda: let_go.wait(60), lambda: made.append("line"), each_s=0.1, by=began + 0.5
        )
        assert made == ["line"] and 0.5 <= time.monotonic() - began < 0.5 + _LOADED_S
        assert _stdio_runtime.last_writes(lambda: made.append("x"), each_s=60, by=began + 60)
        # With little time left, half of it is the next write's.
        by, begun = time.monotonic() + 2.0, []
        assert not _stdio_runtime.last_writes(
            lambda: let_go.wait(60), lambda: begun.append(time.monotonic()), each_s=60, by=by
        )
        assert begun and begun[0] < by, (begun, by)

        class Stuck(io.StringIO):
            def write(self, text: str) -> int:
                let_go.wait(60)
                return len(text)

        def ended() -> None:
            raise _Ended

        monkeypatch.setattr(sys, "stdout", Stuck())
        monkeypatch.setattr(sys, "stderr", Stuck())
        monkeypatch.setattr(cli, "_end_by_sigint", ended)
        monkeypatch.setattr(cli.logging, "shutdown", lambda: None)
        before = signal.getsignal(signal.SIGINT)
        began = time.monotonic()
        exc = stops.RunStopped(tmp_path / "r", at_once=True, ends_by=began + 0.5)
        try:
            with pytest.raises(_Ended):
                cli._interrupted(argparse.Namespace(verbose=False), exc, "the last line")
        finally:
            signal.signal(signal.SIGINT, before)
        assert time.monotonic() - began < 0.5 + _LOADED_S
    finally:
        let_go.set()


def test_a_stops_write_with_no_thread_to_be_had_is_dropped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Made by its caller, the main thread at the end of a stop, it would
    have no bound."""

    def start(*args: Any) -> None:
        raise RuntimeError("can't start new thread")

    monkeypatch.setattr(_stdio_runtime._thread, "start_new_thread", start)
    made: list[str] = []
    assert not _stdio_runtime.within(60, lambda: made.append("a line"))
    assert not _stdio_runtime.last_writes(
        lambda: made.append("a line"), each_s=60, by=time.monotonic() + 60
    )
    assert made == []


def test_a_line_on_a_stream_that_is_read_does_not_wait_for_one_that_is_not() -> None:
    """`say` holds no lock across its write where no status line can be."""
    let_go, writing = threading.Event(), threading.Event()

    class Stuck(io.StringIO):
        def write(self, text: str) -> int:
            writing.set()
            let_go.wait(60)
            return len(text)

    first = threading.Thread(target=_stdio_runtime.say, args=("x",), kwargs={"file": Stuck()})
    read = io.StringIO()
    second = threading.Thread(target=_stdio_runtime.say, args=("y",), kwargs={"file": read})
    first.start()
    try:
        assert writing.wait(30)
        second.start()
        second.join(30)
        assert read.getvalue() == "y\n"
    finally:
        let_go.set()
        first.join(30)
