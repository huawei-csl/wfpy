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


def _python(tmp_path: Path, script: str, *args: str) -> dict:
    """Run ``script`` in a child Python with SIGINT's default Python handler,
    and the JSON its last line prints."""
    path = tmp_path / "probe.py"
    path.write_text(script)
    env = {**os.environ, "PYTHONPATH": str(SRC)}
    boot = (
        "import signal, sys, runpy; signal.signal(signal.SIGINT, signal.default_int_handler); "
        "sys.argv = sys.argv[1:]; runpy.run_path(sys.argv[0], run_name='__main__')"
    )
    done = subprocess.run(
        [sys.executable, "-c", boot, str(path), *args],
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
from wfpy import Port, action, connect, task, workflow, run

@task
class Poke:
    _d: bool = False
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    def go(self):
        if self._d: return None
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
from wfpy import Port, action, connect, task, workflow, run, RunStopped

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
    def go(self):
        if self._d: return None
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
from wfpy import Port, action, connect, task, workflow, run

def helper():
    time.sleep(5)

@task
class Count:
    _n: int = 0
    class Ports:
        Out = Port[int](direction="out")
    @action(consumes={}, produces={"Out": 1})
    def go(self):
        if self._n >= 4: return None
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
