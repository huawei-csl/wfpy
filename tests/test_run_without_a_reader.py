"""``wfpy run`` whose output nobody reads any more.

An IDE stops a run by SIGINT and may close its window, and the pipes of the
run's stdout and stderr with it, before the firing in flight ends. A print
to a pipe with no reader fails (`BrokenPipeError`): it failed the firing
(wfpy's own line at its end, or the task's own print), the stop was no
longer the stop asked, no trace was written, and the interpreter's flush at
exit ended the process with 120. Under ``wfpy run`` the streams are kept
now (`_stdio_runtime.keep_the_streams`): a reader that goes changes nothing
of the run. Under a library caller, wfpy's own lines are written by `say`,
which loses a line rather than the firing, and a tool's output is read to
its end whatever its sink does.

Each row is a ``wfpy run`` (or a library caller) in a child process of its
own session, started as a terminal starts it (SIGINT's handler Python's
own), bounded by ``faulthandler``, whose pipes the test closes while a
firing is held, then sends SIGINT to its group, none, once or twice, and
lets the firing go.
"""

from __future__ import annotations

import errno
import json
import os
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy._checkpoint_runtime import decode

pytestmark = pytest.mark.skipif(os.name != "posix", reason="pipes and SIGINT to a group")

#: The longest a child may run: past it, ``faulthandler`` writes its stacks
#: and ends it, and the test fails with them.
BOUND_S = 60.0

_FLOW = '''
import os, sys, time
from pathlib import Path
from wfpy import File, Port, action, agent, connect, task, tool, workflow

MARKS = Path(os.environ["MARKS"])


def _held(name):
    (MARKS / name).touch()
    deadline = time.monotonic() + 60
    while not (MARKS / "release").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("never released")
        time.sleep(0.01)


@task
class Hold:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        print(f"hold takes {In}", flush=True)
        _held("held")
        print(f"hold gives {In}!")
        print(f"hold gives {In}! on stderr", file=sys.stderr, flush=True)
        return In + "!"


@task
class Ask:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, In: str) -> str:
        return In + "?"


@workflow(inputs={"Text": str}, outputs={"Out": str})
def held() -> None:
    a, b = Hold(), Ask()
    connect("Text", a.In)
    connect(a.Out, b.In)
    connect(b.Out, "Out")


LOUD = (
    "import os, sys, time\\n"
    "marks = sys.argv[1]\\n"
    "open(os.path.join(marks, 'tool-started'), 'w').close()\\n"
    "while not os.path.exists(os.path.join(marks, 'release')):\\n"
    "    time.sleep(0.01)\\n"
    "line = 'x' * 1023 + '\\\\n'\\n"
    "for _ in range(256):\\n"
    "    sys.stdout.write(line)\\n"
    "    sys.stderr.write(line)\\n"
    "open(sys.argv[3], 'w').write(sys.argv[2] + '!')\\n"
)


@tool(
    cmd=sys.executable,
    args=["-c", LOUD, str(MARKS), "{in.In}", "{out.Out}"],
    inherit_stdio=True,
)
class Loud:
    """Prints 256 KiB on each stream, four times a pipe's buffer."""

    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@workflow(inputs={"Text": str}, outputs={"Out": File(ext=".txt")})
def loud() -> None:
    a = Loud()
    connect("Text", a.In)
    connect(a.Out, "Out")


@agent(prompt="a quay, {in.In}", transport="local", model="gated", options={"steps": 2})
class Draw:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".png")


@workflow(inputs={"Text": str}, outputs={"Out": File(ext=".png")})
def drawn() -> None:
    a = Draw()
    connect("Text", a.In)
    connect(a.Out, "Out")
'''

#: SIGINT's handler Python's own (a job a script puts in the background
#: ignores SIGINT, and its children too), and the bound: past it the
#: child's stacks are written to the file named, and it ends.
_BOOT = (
    "import faulthandler, signal, sys; "
    "signal.signal(signal.SIGINT, signal.default_int_handler); "
    "_stacks = open(sys.argv[2], 'w'); "
    "faulthandler.dump_traceback_later(float(sys.argv[1]), exit=True, file=_stacks); "
    "sys.argv = sys.argv[3:]; "
)


def _project(tmp_path: Path) -> Path:
    root = tmp_path / "project"
    (root / ".wfpy").mkdir(parents=True)
    (root / "pyproject.toml").write_text("[project]\nname = 'p'\n")
    gate = tmp_path / "gate"
    gate.mkdir()
    (root / ".wfpy" / "connectors.toml").write_text(
        f'[models.gated]\nengine = "fake"\nstep_ms = 10\ngate = "{gate}"\ngated = "generate"\n'
    )
    (tmp_path / "marks").mkdir()
    source = root / "flow.py"
    source.write_text(_FLOW)
    return source


def _env(tmp_path: Path) -> dict[str, str]:
    """This wfpy, no connectors file of whoever runs the tests."""
    src = str(Path(wfpy.__file__).resolve().parent.parent)
    return {
        **os.environ,
        "PYTHONPATH": os.pathsep.join([src, os.environ.get("PYTHONPATH", "")]).rstrip(os.pathsep),
        "XDG_CONFIG_HOME": str(tmp_path / "config"),
        "MARKS": str(tmp_path / "marks"),
    }


class _Piped:
    """A child whose stdout and stderr are pipes this test holds, and may
    close: a stream kept open is read to its end on a thread."""

    count = 0
    started: list[_Piped] = []

    def __init__(self, tmp_path: Path, code: str, args: list[str]) -> None:
        _Piped.count += 1
        self.stacks = tmp_path / f"stacks-{_Piped.count}.txt"
        self.proc = subprocess.Popen(
            [sys.executable, "-c", _BOOT + code, str(BOUND_S), str(self.stacks), *args],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=_env(tmp_path),
            start_new_session=True,
        )
        self.pid = self.proc.pid
        self.read: dict[str, bytes] = {}
        self._readers: list[threading.Thread] = []
        _Piped.started.append(self)

    def close(self, *names: str) -> None:
        """Close the pipes named; read the others to their end."""
        for name in ("stdout", "stderr"):
            stream = getattr(self.proc, name)
            if name in names:
                stream.close()
                continue
            reader = threading.Thread(target=self._drain, args=(name, stream), daemon=True)
            reader.start()
            self._readers.append(reader)

    def _drain(self, name: str, stream: Any) -> None:
        self.read[name] = stream.read()

    def interrupt(self, times: int) -> None:
        for n in range(times):
            if n:
                time.sleep(0.05)
            os.killpg(self.pid, signal.SIGINT)

    def ended(self) -> int:
        try:
            code = self.proc.wait(timeout=BOUND_S + 15)
        except subprocess.TimeoutExpired:
            os.killpg(self.pid, signal.SIGKILL)
            self.proc.wait()
            raise AssertionError("still running past its bound") from None
        for reader in self._readers:
            reader.join(10)
        stacks = self.stacks.read_text() if self.stacks.exists() else ""
        assert "Timeout" not in stacks, stacks
        return code

    def text(self, name: str) -> str:
        return self.read.get(name, b"").decode(errors="replace")


@pytest.fixture(autouse=True)
def _end_children() -> Any:
    """A child a failed test left running is killed with its group."""
    yield
    while _Piped.started:
        child = _Piped.started.pop()
        if child.proc.poll() is None:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
            child.proc.wait(10)


def _wfpy(tmp_path: Path, *args: str) -> _Piped:
    return _Piped(tmp_path, "from wfpy.cli import main; main()", ["wfpy", *args])


def _until(ready: Any, child: _Piped, what: str) -> None:
    deadline = time.monotonic() + BOUND_S
    while not ready():
        if child.proc.poll() is not None:
            raise AssertionError(f"ended before {what}: {child.proc.returncode}")
        assert time.monotonic() < deadline, f"no {what}"
        time.sleep(0.01)


def _release(tmp_path: Path) -> None:
    (tmp_path / "marks" / "release").touch()


def _record(run_dir: Path) -> dict[str, Any]:
    return json.loads((run_dir / "run.wf-run.json").read_text())


def _queues(run_dir: Path) -> dict[str, list[Any]]:
    saved = json.loads((run_dir / "run.wf-checkpoint.json").read_text())["plan"]
    return {q["id"]: [decode(t) for t in q["tokens"]] for q in saved["queues"]}


def _resumed(tmp_path: Path, source: Path, workflow: str, run_dir: Path) -> dict[str, Any]:
    """The outputs of the run resumed from *run_dir*, with a reader."""
    child = _wfpy(
        tmp_path,
        "run",
        str(source),
        "--workflow",
        workflow,
        "--out-dir",
        str(run_dir.parent),
        "--run-id",
        "resumed",
        "--resume-from",
        str(run_dir),
    )
    child.close()
    assert child.ended() == 0, child.text("stderr")
    return dict(_record(run_dir.parent / "resumed")["outputs"])


def _run_held(tmp_path: Path, signals: int, closed: tuple[str, ...]) -> tuple[_Piped, Path, Path]:
    source = _project(tmp_path)
    out = tmp_path / "out"
    child = _wfpy(
        tmp_path, "run", str(source), "--workflow", "held", "--out-dir", str(out),
        "--run-id", "r", "--input", 'Text="x"',
    )  # fmt: skip
    _until((tmp_path / "marks" / "held").exists, child, "the firing held")
    child.close(*closed)
    child.interrupt(signals)
    if signals < 2:
        # After two, the process ends with the firing still held.
        _release(tmp_path)
    return child, source, out / "r"


@pytest.mark.parametrize("signals", [0, 1, 2])
def test_a_reader_gone_before_the_firing_ends_changes_nothing(tmp_path: Path, signals: int) -> None:
    """Both pipes closed while the firing is held, then no SIGINT, one, or
    two: the run ends as it does with a reader."""
    child, source, run_dir = _run_held(tmp_path, signals, ("stdout", "stderr"))
    code = child.ended()
    record = _record(run_dir)
    assert not list(run_dir.glob("*.live.json"))
    # A trace has the steps the run made: none for a run stopped at once
    # in its first firing, with a reader as without.
    assert (run_dir / "run.wf-queues.json").is_file() == (signals < 2)
    if signals == 0:
        # No signal: the run goes on, and finishes.
        assert code == 0
        assert not record.get("error") and record["outputs"] == {"Out": ["x!?"]}
        assert not (run_dir / "run.wf-checkpoint.json").exists()
        return
    assert code == -signal.SIGINT
    error = record["error"]
    assert error["message"] == "KeyboardInterrupt" and "cause" not in error, error
    if signals == 2:
        # Stopped at once: no checkpoint, as with a reader.
        assert error.get("stoppedAtOnce") is True
        assert not (run_dir / "run.wf-checkpoint.json").exists()
        return
    # The first stop: the firing in flight ended and is kept, whole.
    queues = _queues(run_dir)
    assert queues["WF.Text-->a.In"] == [] and queues["a.Out-->b.In"] == ["x!"]
    assert _resumed(tmp_path, source, "held", run_dir) == {"Out": ["x!?"]}


@pytest.mark.parametrize("closed", ["stdout", "stderr"])
def test_one_stream_gone_leaves_the_other_whole(tmp_path: Path, closed: str) -> None:
    """One pipe closed, one SIGINT: the stream still read has its lines,
    the task's and wfpy's, to the stop's last."""
    child, source, run_dir = _run_held(tmp_path, 1, (closed,))
    assert child.ended() == -signal.SIGINT
    assert "cause" not in _record(run_dir)["error"]
    assert (run_dir / "run.wf-checkpoint.json").is_file()
    if closed == "stdout":
        said = child.text("stderr")
        assert "hold gives x! on stderr" in said
        assert "wfpy: run r stopped; resume it: wfpy run " in said, said
    else:
        printed = child.text("stdout")
        assert "hold gives x!" in printed and "[wfpy][task] a finished" in printed, printed


def test_a_tool_that_prints_after_the_reader_went(tmp_path: Path) -> None:
    """A tool's output is streamed through wfpy's: 256 KiB on each stream
    after the pipes closed. The tool is read to its end, and the run
    finishes."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    child = _wfpy(
        tmp_path, "run", str(source), "--workflow", "loud", "--out-dir", str(out),
        "--run-id", "r", "--input", 'Text="x"',
    )  # fmt: skip
    _until((tmp_path / "marks" / "tool-started").exists, child, "the tool")
    child.close("stdout", "stderr")
    _release(tmp_path)
    assert child.ended() == 0
    record = _record(out / "r")
    assert not record.get("error")
    (path,) = record["outputs"]["Out"]
    assert Path(path).read_text() == "x!"


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if Path("/proc/self/stat").exists():
        try:
            return Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0] != "Z"
        except OSError:
            return False
    listed = subprocess.run(
        ["ps", "-o", "stat=", "-p", str(pid)], capture_output=True, text=True
    ).stdout.strip()
    return bool(listed) and not listed.startswith("Z")


def _hosts_of(pid: int) -> list[int]:
    listing = subprocess.run(
        ["ps", "-ww", "-A", "-o", "pid=", "-o", "ppid=", "-o", "args="],
        capture_output=True,
        text=True,
        timeout=10,
    ).stdout
    found = []
    for line in listing.splitlines():
        parts = line.split(None, 2)
        if len(parts) == 3 and parts[1] == str(pid) and "_model_host.py" in parts[2]:
            found.append(int(parts[0]))
    return found


@pytest.mark.parametrize("signals", [0, 1])
def test_a_model_host_after_the_reader_went(tmp_path: Path, signals: int) -> None:
    """A generation on the fake engine, held at its gate: the pipes closed,
    no SIGINT or one, the gate opened. The run ends as with a reader, and
    leaves no host running."""
    source = _project(tmp_path)
    out = tmp_path / "out"
    child = _wfpy(
        tmp_path, "run", str(source), "--workflow", "drawn", "--out-dir", str(out),
        "--run-id", "r", "--input", 'Text="x"',
    )  # fmt: skip
    gate = tmp_path / "gate"
    _until((gate / "generate.reached").exists, child, "the generation at its gate")
    hosts = _hosts_of(child.pid)
    assert len(hosts) == 1, hosts
    child.close("stdout", "stderr")
    child.interrupt(signals)
    (gate / "generate.open").touch()
    code = child.ended()
    run_dir = out / "r"
    record = _record(run_dir)
    if signals == 0:
        assert code == 0 and not record.get("error")
        assert (run_dir / "run.wf-queues.json").is_file()
        (path,) = record["outputs"]["Out"]
        assert Path(path).read_bytes().startswith(b"\x89PNG")
    else:
        # The first stop cancels the generation: the firing did not happen
        # (and with no step, there is no trace, as with a reader).
        assert code == -signal.SIGINT
        error = record["error"]
        assert error["message"] == "KeyboardInterrupt"
        assert error["cause"]["type"] == "ModelHostInterrupted", error
        assert _queues(run_dir)["WF.Text-->a.In"] == ["x"]
    deadline = time.monotonic() + 30
    while any(_alive(pid) for pid in hosts):
        assert time.monotonic() < deadline, f"a host left running: {hosts}"
        time.sleep(0.05)


_LIBRARY = """
import json, os, sys
from pathlib import Path
sys.path.insert(0, os.environ["PROJECT"])
import flow
from wfpy import run

result = Path(os.environ["RESULT"])
kept = type(sys.stdout).__name__
try:
    outputs = run(flow.loud, {"Text": "x"}, out_dir=os.environ["OUT"], run_id="r")
    said = {"outputs": {k: [str(v) for v in vs] for k, vs in outputs.items()}}
except BaseException as exc:
    said = {"error": repr(exc)}
said["stdout"] = [kept, type(sys.stdout).__name__]
result.write_text(json.dumps(said))
os._exit(0)
"""


def test_a_library_caller_whose_reader_went(tmp_path: Path) -> None:
    """A library caller's streams are its own: wfpy does not replace them.
    Its own lines are lost rather than the firing, and a tool's output,
    which its sink no longer takes, is read to its end all the same."""
    source = _project(tmp_path)
    result = tmp_path / "result.json"
    script = tmp_path / "caller.py"
    script.write_text(_LIBRARY)
    child = _Piped(
        tmp_path,
        "import os, runpy; "
        f"os.environ.update(PROJECT={str(source.parent)!r}, RESULT={str(result)!r}, "
        f"OUT={str(tmp_path / 'out')!r}); "
        "runpy.run_path(sys.argv[0], run_name='__main__')",
        [str(script)],
    )
    _until((tmp_path / "marks" / "tool-started").exists, child, "the tool")
    child.close("stdout", "stderr")
    _release(tmp_path)
    assert child.ended() == 0
    said = json.loads(result.read_text())
    assert said["stdout"] == ["TextIOWrapper", "TextIOWrapper"], said
    assert "error" not in said, said
    (path,) = said["outputs"]["Out"]
    assert Path(path).read_text() == "x!"


def test_a_kept_stream_points_its_descriptor_at_the_null_device() -> None:
    """In process, on a pipe of the test's own: the write that finds the
    reader gone is made again on the null device, the text stream's and
    its buffer's, and every later one with it; a stream closed by the
    program is not a reader gone, and raises."""
    from wfpy._stdio_runtime import _Kept

    read, write = os.pipe()
    stream = open(write, "w", buffering=1, closefd=True)
    kept = _Kept(stream, write)
    kept.write("read\n")
    assert os.read(read, 100) == b"read\n"
    os.close(read)
    assert kept.write("nobody reads this\n") == len("nobody reads this\n")
    assert kept.lost
    assert os.path.samestat(os.fstat(write), os.stat(os.devnull))
    kept.buffer.write(b"nor this\n")
    kept.flush()
    assert kept.fileno() == write and kept.isatty() is False
    stream.close()
    with pytest.raises(ValueError):
        kept.write("closed by the program\n")


class _Failing:
    """A stream whose first write fails with *code*, as a write to a
    terminal hung up does (EIO, ENXIO); the later ones are kept."""

    def __init__(self, code: int) -> None:
        self.code = code
        self.written: list[str] = []

    def write(self, text: str) -> int:
        if not self.written and self.code:
            code, self.code = self.code, 0
            raise OSError(code, os.strerror(code))
        self.written.append(text)
        return len(text)

    def flush(self) -> None:
        pass


@pytest.mark.parametrize("code", [errno.EIO, errno.ENXIO])
def test_a_terminal_hung_up_is_a_reader_gone(code: int) -> None:
    """EIO and ENXIO, a terminal's, are a reader gone as EPIPE is: the
    descriptor is pointed at the null device and the write made again."""
    from wfpy._stdio_runtime import _Kept

    read, write = os.pipe()
    try:
        stream = _Failing(code)
        kept = _Kept(stream, write)
        assert kept.write("after the hang-up\n") == len("after the hang-up\n")
        assert kept.lost and stream.written == ["after the hang-up\n"]
        assert os.path.samestat(os.fstat(write), os.stat(os.devnull))
    finally:
        os.close(read)
        os.close(write)


def test_a_full_disk_is_not_a_reader_gone() -> None:
    """ENOSPC is a fault of the program's own, said as it comes."""
    from wfpy._stdio_runtime import _Kept

    read, write = os.pipe()
    try:
        kept = _Kept(_Failing(errno.ENOSPC), write)
        with pytest.raises(OSError) as raised:
            kept.write("no room\n")
        assert raised.value.errno == errno.ENOSPC and not kept.lost
        assert not os.path.samestat(os.fstat(write), os.stat(os.devnull))
    finally:
        os.close(read)
        os.close(write)
