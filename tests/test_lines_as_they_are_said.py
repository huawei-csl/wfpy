"""A run's line reaches its reader when it is said.

Python writes a pipe or a file a block at a time, so an agent's ``start``
line, or a task's ``print``, reached the editor that ran ``wfpy run`` when
the block was full or the next flush came: the end of a firing of a minute.
wfpy's own lines are flushed as they are said (`_stdio_runtime.say`), and
under ``wfpy run`` the streams are written a line at a time, a task's prints
too (`keep_the_streams`).

Each row holds a firing until the test lets it go, and lets it go only once
it has read the line.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import pytest

import test_run_without_a_reader as harness
from test_run_without_a_reader import _Piped, _project, _release, _until

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pipes and SIGINT to a group")

_end_children = harness._end_children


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


def _run(tmp_path: Path, workflow: str) -> _Piped:
    """``wfpy run`` of the project's *workflow*, its stop's requests marked
    (`harness._requests`)."""
    return _Piped(
        tmp_path,
        harness._MARKED + "from wfpy.cli import main; main()",
        ["wfpy", "run", str(_project(tmp_path)), "--workflow", workflow]
        + ["--out-dir", str(tmp_path / "out"), "--run-id", "r", "--input", 'Text="x"'],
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
    from wfpy import _stdio_runtime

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
    child = subprocess.Popen(
        [sys.executable, "-c", code],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        env=harness._env(tmp_path),
    )
    assert child.stdin is not None and child.stdout is not None and child.stderr is not None
    child.stdout.close()
    child.stdin.write(b"\n")
    child.stdin.close()
    said = child.stderr.read().decode()
    child.stderr.close()
    assert (child.wait(60), said) == (0, "(True, True)")
