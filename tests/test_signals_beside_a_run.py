"""The signals of a program that calls ``run()`` on its main thread.

For the time ``run()`` waits, ``signal.set_wakeup_fd`` points at a pipe of
the run's (`_stop_runtime.StopRequest.arrivals`): a SIGINT's byte there says
a Ctrl-C has arrived before its handler has run. A program that handles a
signal through its own wakeup descriptor (asyncio's ``add_signal_handler``,
Twisted, a Qt program's socket) would get no byte of it during the run, and
its handler would never be called; and a process forked during the run (a
firing's helper, ``multiprocessing``'s fork start) inherited the pipe, so a
SIGINT sent to the helper alone was read by the run as its own Ctrl-C and
stopped it. Each script here is the confirmation's probe, run in a child
Python; each fails on wfpy before the fix.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
from pathlib import Path

import pytest

import wfpy

pytestmark = pytest.mark.skipif(os.name != "posix", reason="POSIX signals")

SRC = Path(wfpy.__file__).resolve().parent.parent


#: A child as a terminal starts it: SIGINT's handler Python's own. A job a
#: script puts in the background, its pytest too, starts with SIGINT ignored,
#: and so do its children; ``run()`` then takes no wakeup descriptor.
_BOOT = (
    "import signal, sys, runpy; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
)


def _python(tmp_path: Path, script: str, *args: str) -> dict:
    """Run ``script`` in a child Python with SIGINT's default Python handler,
    and the JSON its last line prints."""
    path = tmp_path / "probe.py"
    path.write_text(script)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    done = subprocess.run(
        [sys.executable, "-c", _BOOT, str(path), *args],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env=env,
        timeout=120,
    )
    lines = done.stdout.strip().splitlines()
    assert done.returncode == 0 and lines, done.stdout + done.stderr
    return json.loads(lines[-1])


_ASYNCIO = """
import asyncio, json, os, signal, sys, time
from wfpy import Port, action, connect, guard, task, workflow, run

@task
class Poke:
    _d: bool = False
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._d)
    def go(self):
        self._d = True
        os.kill(os.getpid(), signal.SIGUSR1)
        time.sleep(0.3)
        return 1

@workflow(outputs={"Out": int})
def wf():
    p = Poke()
    connect(p.Out, "Out")

got = []
async def main():
    loop = asyncio.get_running_loop()
    loop.add_signal_handler(signal.SIGUSR1, lambda: got.append("usr1"))
    out = run(wf, out_dir="out", run_id="r")
    await asyncio.sleep(0.5)
    print(json.dumps({"out": out, "got": got}))

asyncio.run(main())
"""


def test_a_signal_asyncio_handles_during_a_run_reaches_its_handler(tmp_path: Path) -> None:
    assert _python(tmp_path, _ASYNCIO) == {"out": {"Out": [1]}, "got": ["usr1"]}


_OWN_FD = """
import json, os, signal, socket, sys, threading, time
from wfpy import Port, action, connect, guard, task, workflow, run, RunStopped

ours, theirs = socket.socketpair()
ours.setblocking(False)
theirs.setblocking(False)
signal.signal(signal.SIGUSR1, lambda *a: None)
signal.signal(signal.SIGUSR2, lambda *a: None)
signal.set_wakeup_fd(ours.fileno())
release = threading.Event()
how = {"how": ""}

@task
class Poke:
    _d: bool = False
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._d)
    def go(self):
        self._d = True
        os.kill(os.getpid(), signal.SIGUSR1)
        os.kill(os.getpid(), signal.SIGUSR2)
        if how["how"] == "fails":
            raise RuntimeError("told to fail")
        if how["how"] in ("first stop", "stop at once"):
            os.kill(os.getpid(), signal.SIGINT)
            time.sleep(0.2)
        if how["how"] == "stop at once":
            os.kill(os.getpid(), signal.SIGINT)
            release.wait(30)
        time.sleep(0.2)
        return 1

@workflow(outputs={"Out": int})
def wf():
    p = Poke()
    connect(p.Out, "Out")

seen = {}
for n, case in enumerate(["ends", "fails", "first stop", "stop at once"]):
    how["how"] = case
    try:
        run(wf, out_dir="out", run_id=f"r{n}")
        ended = "ended"
    except RunStopped as exc:
        ended = "at once" if exc.at_once else "stopped"
    except RuntimeError:
        ended = "failed"
    release.set()
    time.sleep(0.3)
    got = b""
    try:
        while True:
            got += theirs.recv(64)
    except BlockingIOError:
        pass
    back = signal.set_wakeup_fd(ours.fileno())
    seen[case] = {
        "ended": ended,
        "put back": back == ours.fileno(),
        "bytes": sorted(set(got)),
    }
    release.clear()
print(json.dumps(seen))
"""


def test_the_wakeup_fd_is_put_back_and_gets_every_byte_but_sigint_s(tmp_path: Path) -> None:
    """At each way a run ends, the program's own wakeup descriptor is put
    back (``set_wakeup_fd`` returns it), and the bytes of the signals that
    arrived during the run reached it, as CPython writes them: every one but
    SIGINT's, which is the run's while its handler is in place."""
    seen = _python(tmp_path, _OWN_FD)
    expected = sorted({signal.SIGUSR1, signal.SIGUSR2})
    assert seen == {
        "ends": {"ended": "ended", "put back": True, "bytes": expected},
        "fails": {"ended": "failed", "put back": True, "bytes": expected},
        "first stop": {"ended": "stopped", "put back": True, "bytes": expected},
        "stop at once": {"ended": "at once", "put back": True, "bytes": expected},
    }


_FORKED = """
import json, multiprocessing, os, signal, sys, time
from wfpy import Port, action, connect, guard, task, workflow, run

def helper():
    time.sleep(5)

@task
class Count:
    _n: int = 0
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self._n < 4)
    def go(self):
        self._n += 1
        if self._n == 1:
            if sys.argv[1] == "fork":
                pid = os.fork()
                if pid == 0:
                    try:
                        time.sleep(5)
                    finally:
                        os._exit(0)
                time.sleep(0.2)
                os.kill(pid, signal.SIGINT)
                os.waitpid(pid, 0)
            else:
                proc = multiprocessing.get_context("fork").Process(target=helper)
                proc.start()
                time.sleep(0.2)
                os.kill(proc.pid, signal.SIGINT)
                proc.join(10)
        time.sleep(0.1)
        return self._n

@workflow(outputs={"Out": int})
def wf():
    c = Count()
    connect(c.Out, "Out")

try:
    print(json.dumps({"run": run(wf, out_dir="out", run_id="r")}))
except BaseException as e:
    print(json.dumps({"raised": type(e).__name__}))
"""


@pytest.mark.parametrize("how", ["fork", "multiprocessing"])
def test_a_sigint_to_a_forked_helper_does_not_stop_the_run(tmp_path: Path, how: str) -> None:
    """The child of a fork during the run has the wakeup descriptor the
    process had before the run (`os.register_at_fork`), and the SIGINT
    handler Python's: the helper is interrupted, the run goes on."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        assert _python(tmp_path, _FORKED, how) == {"run": {"Out": [1, 2, 3, 4]}}


_AT_THE_END = """
import json, os, select, signal, time
from pathlib import Path
from wfpy import _stop_runtime as stop_runtime

# The watcher reads the run's pipe at each poll and the scheduler between
# firings: with neither (a body of no firings, a poll longer than the run),
# a signal that arrives as the run ends is read by the run's end alone.
stop_runtime.POLL_S = 30.0
signal.signal(signal.SIGUSR1, lambda *_: None)
read_end, write_end = os.pipe()
os.set_blocking(read_end, False)
os.set_blocking(write_end, False)
signal.set_wakeup_fd(write_end)
control = stop_runtime.RunControl(stop_runtime.StopRequest(), Path("r"), None)

def body():
    os.kill(os.getpid(), signal.SIGUSR1)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline:
        if select.select([control.stop.arrivals], [], [], 0.01)[0]:
            break
    return "done"

result = stop_runtime.run_off_the_main_thread(body, control)
got = os.read(read_end, 16) if select.select([read_end], [], [], 0)[0] else b""
back = signal.set_wakeup_fd(-1) == write_end
print(json.dumps({"result": result, "got": list(got), "back": back}))
"""


def test_a_signal_that_arrives_as_the_run_ends_goes_on_to_the_program(tmp_path: Path) -> None:
    """The run's end reads its pipe once more, after the program's
    descriptor is put back and before the pipe is closed: a byte no look
    read during the run (it came after the watcher's last) goes on."""
    assert _python(tmp_path, _AT_THE_END) == {
        "result": "done",
        "got": [int(signal.SIGUSR1)],
        "back": True,
    }


_QUIET = """
import json, os, signal, sys
from wfpy import Port, action, connect, guard, task, workflow, run

signal.signal(signal.SIGUSR1, lambda *_: None)
read_end, write_end = os.pipe()
os.set_blocking(write_end, False)
signal.set_wakeup_fd(write_end, warn_on_full_buffer=False)
try:
    while True:
        os.write(write_end, b"x" * 4096)
except BlockingIOError:
    pass

@task
class One:
    _d: bool = False
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: not self._d)
    def go(self):
        self._d = True
        return 1

@workflow(outputs={"Out": int})
def wf():
    o = One()
    connect(o.Out, "Out")

os.kill(os.getpid(), signal.SIGUSR1)
print("-- before", file=sys.stderr, flush=True)
result = run(wf, out_dir="out", run_id="r")
print("-- after", file=sys.stderr, flush=True)
os.kill(os.getpid(), signal.SIGUSR1)
print("-- end", file=sys.stderr, flush=True)
print(json.dumps({"run": result, "back": signal.set_wakeup_fd(-1) == write_end}))
"""


def _quiet(tmp_path: Path, boot: str) -> tuple[str, str]:
    """What the script says on stderr before its run, and after it."""
    path = tmp_path / "quiet.py"
    path.write_text(_QUIET)
    done = subprocess.run(
        [sys.executable, "-c", boot, str(path)],
        capture_output=True,
        text=True,
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(SRC)},
        timeout=120,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout.strip().splitlines()[-1]) == {"run": {"Out": [1]}, "back": True}
    before, after = done.stderr.split("-- before")[0], done.stderr.split("-- after")[1]
    return before, after.split("-- end")[0]


def test_a_program_s_quiet_descriptor_is_put_back_with_the_default_flag(tmp_path: Path) -> None:
    """What a run cannot keep: Python has no call that reads a descriptor's
    ``warn_on_full_buffer``, so the program's descriptor is put back with
    the default, and a full buffer is said after the run, not before."""
    before, after = _quiet(tmp_path, _BOOT)
    assert "signal wakeup fd" not in before
    assert "signal wakeup fd" in after


def test_a_program_that_ignores_sigint_keeps_its_descriptor_as_it_is(tmp_path: Path) -> None:
    """A run takes no descriptor where SIGINT is ignored (a job a script put
    in the background): the program's stays, its flag too."""
    before, after = _quiet(tmp_path, _BOOT.replace("default_int_handler", "SIG_IGN"))
    assert "signal wakeup fd" not in before + after
