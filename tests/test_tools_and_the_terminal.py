"""A child of a firing shares wfpy's terminal and its Ctrl-C, or has none.

`wfpy run` runs in a terminal as a person's shell runs it: the foreground
job of a pseudo-terminal here. A tool given the terminal by declaration
(``@tool(..., inherit_stdio=True)``) is a foreground program beside wfpy,
in wfpy's process group with wfpy's stdin: it sets and reads the terminal
(``stty``), and the terminal's Ctrl-C reaches it. Every other child (a
tool, a CLI agent, an ACP agent) has no terminal, on every Python: a
session of its own, stdin ``/dev/null``, ``/dev/tty`` refused at once.
Before, such a child was a background group of wfpy's session from Python
3.11 (``process_group=0``), which the kernel stops when it touches the
terminal (SIGTTOU, SIGTTIN): ``stty sane < /dev/tty`` hung until the tool's
timeout, and a tool given the terminal could not use it; on 3.10 a session
of its own already, so the two differed.
"""

from __future__ import annotations

import errno
import json
import os
import select
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Callable

import pytest

import wfpy

pytestmark = pytest.mark.skipif(os.name != "posix", reason="terminals are POSIX's")
pytest.importorskip("termios")

HERE = Path(__file__).resolve().parent
FACTS = HERE / "terminal_facts.py"
FAKE_ACP = HERE / "fake_acp_agent.py"
SRC = Path(wfpy.__file__).resolve().parents[1]

LAUNCH = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "from wfpy.cli import main; sys.argv[0] = 'wfpy'; main()"
)


class Ran:
    def __init__(self, pid: int, status: int | None, took: float, shown: str) -> None:
        self.pid, self.status, self.took, self.shown = pid, status, took, shown

    def exit_code(self) -> int | None:
        return None if self.status is None else os.waitstatus_to_exitcode(self.status)


#: Made the session leader of a pseudo-terminal it takes as its controlling
#: terminal (its group the terminal's foreground group), then ``wfpy``:
#: done in the child by ``subprocess``, not by ``pty.fork`` in this process,
#: whose other threads make a fork's child unsafe until it execs.
TERMINAL_LAUNCH = (
    "import fcntl, os, signal, sys, termios; os.setsid(); "
    "fcntl.ioctl(0, termios.TIOCSCTTY, 0); " + LAUNCH
)


def _in_a_terminal(
    tmp_path: Path,
    argv: list[str],
    *,
    bound_s: float = 60.0,
    env: dict[str, str] | None = None,
    then: Callable[[int], None] | None = None,
) -> Ran:
    """``wfpy run`` as the foreground job of a fresh pseudo-terminal (it
    leads the terminal's session and its foreground group): its pid, its
    wait status (None when it outlived ``bound_s`` and was killed), the
    seconds it took, and what the terminal showed. ``then(master)`` is
    called at each look while it runs, to type into the terminal."""
    master, slave = os.openpty()
    proc = subprocess.Popen(
        [sys.executable, "-c", TERMINAL_LAUNCH, *argv],
        cwd=tmp_path,
        env={**os.environ, "PYTHONPATH": str(SRC), **(env or {})},
        stdin=slave,
        stdout=slave,
        stderr=slave,
        close_fds=True,
    )
    os.close(slave)
    pid = proc.pid
    shown, status, started = b"", None, time.monotonic()
    try:
        while time.monotonic() - started < bound_s:
            ready, _, _ = select.select([master], [], [], 0.05)
            if ready:
                try:
                    shown += os.read(master, 65536)
                except OSError:
                    pass
            if then is not None:
                then(master)
            done, got = os.waitpid(pid, os.WNOHANG)
            if done:
                status = got
                proc.returncode = os.waitstatus_to_exitcode(got)
                break
    finally:
        took = time.monotonic() - started
        if status is None:
            try:
                os.killpg(pid, signal.SIGKILL)
            except OSError:
                pass
            proc.wait()
        while True:
            ready, _, _ = select.select([master], [], [], 0.05)
            if not ready:
                break
            try:
                more = os.read(master, 65536)
            except OSError:
                break
            if not more:
                break
            shown += more
        os.close(master)
    return Ran(pid, status, took, shown.decode(errors="replace").replace("\r\n", "\n"))


TOOL_FLOW = """\
import json

from wfpy import Port, action, connect, task, tool, workflow

CMD = {cmd!r}


@tool(cmd="sh", args=["-c", CMD], inherit_stdio={inherit}, timeout={timeout})
def run_it() -> None: ...


@task
class Step:
    _done: bool = False

    class Ports:
        Out = Port[str](direction="out")

    @action(consumes={{}}, produces={{"Out": 1}})
    def go(self):
        if self._done:
            return None
        self._done = True
        done = run_it()
        return json.dumps([done.returncode, done.stdout, done.stderr])


@workflow(outputs={{"Out": str}})
def flow():
    s = Step()
    connect(s.Out, "Out")
"""


def _tool_flow(tmp_path: Path, cmd: str, *, inherit: bool, timeout: int = 10) -> None:
    text = TOOL_FLOW.format(cmd=cmd, inherit=inherit, timeout=timeout)
    (tmp_path / "flow.py").write_text(text, encoding="utf-8")


def _tool_call_said(tmp_path: Path, name: str) -> dict[str, Any]:
    """The last record of tool *name*'s call in the shared context, as the
    run's checkpoint keeps it (`tools.calls.<name>`, the tool's own write)."""
    from wfpy._checkpoint_runtime import decode

    saved = json.loads((tmp_path / "out" / "r" / "run.wf-checkpoint.json").read_text())
    calls = decode(saved["context"]["store"])["tools"]["calls"][name]
    assert [call["phase"] for call in calls] == ["request", "result"], calls
    return dict(calls[-1])


def _run_record(tmp_path: Path) -> dict[str, Any]:
    (record,) = (tmp_path / "out").glob("*/run.wf-run.json")
    loaded: dict[str, Any] = json.loads(record.read_text(encoding="utf-8"))
    return loaded


def _result(tmp_path: Path) -> list[Any]:
    out = _run_record(tmp_path)["outputs"]["Out"]
    loaded: list[Any] = json.loads(out[0])
    return loaded


def test_a_tool_given_the_terminal_sets_it(tmp_path: Path) -> None:
    """``stty`` on the terminal: before, stopped by SIGTTOU until the tool's
    timeout on 3.11 and later, refused on 3.10."""
    _tool_flow(tmp_path, "stty sane < /dev/tty && echo tool-done", inherit=True)
    ran = _in_a_terminal(tmp_path, ["run", "flow.py", "--out-dir", "out"])
    assert ran.exit_code() == 0, ran.shown
    assert "tool-done" in ran.shown
    assert ran.took < 8, f"{ran.took:.1f} s:\n{ran.shown}"


def test_a_tool_not_given_the_terminal_has_none_and_does_not_hang(tmp_path: Path) -> None:
    """The system's own refusal at once, on every Python; before, from 3.11,
    the kernel stopped the tool until its timeout."""
    _tool_flow(tmp_path, "stty sane < /dev/tty; echo tool-done", inherit=False)
    ran = _in_a_terminal(tmp_path, ["run", "flow.py", "--out-dir", "out"])
    assert ran.exit_code() == 0, ran.shown
    returncode, stdout, stderr = _result(tmp_path)
    assert (returncode, stdout) == (0, "tool-done\n")
    assert "/dev/tty" in stderr  # the shell's report of the system's refusal
    assert ran.took < 8, f"{ran.took:.1f} s:\n{ran.shown}"


def test_the_terminal_s_ctrl_c_reaches_a_tool_given_the_terminal(tmp_path: Path) -> None:
    """The terminal's Ctrl-C is a SIGINT to wfpy's group, the tool in it:
    the tool ends on it, its firing ends with the tool (the action is given
    the tool's status, -SIGINT, and returns it: the firing is whole, its
    token made), and the run stops after the firings in flight, saying so,
    with the line that resumes it. A tool that fails its firing on the
    SIGINT has its tokens given back, as every failed firing does."""
    ready = tmp_path / "ready"
    _tool_flow(
        tmp_path,
        f"stty -echo < /dev/tty; : > {shlex.quote(str(ready))}; sleep 30; echo late",
        inherit=True,
        timeout=40,
    )
    typed: list[bool] = []

    def ctrl_c(master: int) -> None:
        if ready.exists() and not typed:
            typed.append(True)
            os.write(master, b"\x03")

    argv = ["run", "flow.py", "--out-dir", "out", "--run-id", "r"]
    ran = _in_a_terminal(tmp_path, argv, then=ctrl_c)
    assert typed, ran.shown
    assert ran.status is not None and os.WIFSIGNALED(ran.status), ran.shown
    assert os.WTERMSIG(ran.status) == signal.SIGINT
    assert ran.took < 25, f"{ran.took:.1f} s:\n{ran.shown}"
    assert "late" not in ran.shown
    assert "wfpy: run r stopped; resume it: " in ran.shown
    assert _run_record(tmp_path)["error"]["message"] == "KeyboardInterrupt"
    # The firing ended as the tool did, whole: journalled with the token it
    # made (kept by the checkpoint for the resume), the tool's -SIGINT.
    journal = (tmp_path / "out" / "r" / "run.wf-journal.jsonl").read_text(encoding="utf-8")
    (firing,) = [json.loads(line) for line in journal.splitlines() if '"actor"' in line]
    assert firing["fireCount"] == 1
    ((_edge, (token,)),) = firing["produced"]
    assert json.loads(token)[0] == -signal.SIGINT
    assert (tmp_path / "out" / "r" / "run.wf-checkpoint.json").exists()


#: A tool node given the terminal, which waits until the terminal's Ctrl-C
#: ends it.
WAITS_FLOW = """\
from wfpy import File, Port, connect, tool, workflow


@tool(cmd="sh", args=["-c", {cmd!r}], inherit_stdio=True, timeout=40)
class Waits:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@workflow(inputs={{"Text": str}}, outputs={{"Out": File}})
def flow():
    waits = Waits()
    connect("Text", waits.In)
    connect(waits.Out, "Out")
"""


def test_a_tool_node_the_terminal_s_ctrl_c_ended_was_stopped(tmp_path: Path) -> None:
    """A tool node given the terminal ends on the terminal's Ctrl-C with
    wfpy: the person stopped it. Its firing was said `failed`, and its
    exit by SIGINT the stop's `cause`, as if the tool had failed by itself
    while the stop waited; it is `stopped`, and the stop has no cause."""
    ready = tmp_path / "ready"
    cmd = f"stty -echo < /dev/tty; : > {shlex.quote(str(ready))}; sleep 30; echo late"
    (tmp_path / "flow.py").write_text(WAITS_FLOW.format(cmd=cmd), encoding="utf-8")
    typed: list[bool] = []

    def ctrl_c(master: int) -> None:
        if ready.exists() and not typed:
            typed.append(True)
            os.write(master, b"\x03")

    argv = ["run", "flow.py", "-i", "Text=x", "--out-dir", "out", "--run-id", "r"]
    ran = _in_a_terminal(tmp_path, argv, then=ctrl_c)
    assert typed, ran.shown
    assert ran.status is not None and os.WIFSIGNALED(ran.status), ran.shown
    assert os.WTERMSIG(ran.status) == signal.SIGINT
    assert "late" not in ran.shown
    assert "wfpy: run r stopped; resume it: " in ran.shown
    error = _run_record(tmp_path)["error"]
    assert error["message"] == "KeyboardInterrupt"
    assert "cause" not in error, error
    assert "entityInstancePath" not in error, error
    listed = [(f["instance"], f["outcome"]) for f in error["firingsFailedOrStopped"]]
    assert listed == [("waits", "stopped")], error
    # The tool may end on the SIGINT before the stop's look: then the stop
    # found nothing in flight, and its line and the record say none.
    assert [(f["instance"], f["outcome"]) for f in error["firingsInFlight"]] in ([], listed)
    # The call's result in the shared context says the same end.
    assert _tool_call_said(tmp_path, "waits")["status"] == "stopped"
    # Stopped by the first stop: its input is given back, for a resume.
    from wfpy._checkpoint_runtime import decode

    saved = json.loads((tmp_path / "out" / "r" / "run.wf-checkpoint.json").read_text())
    queues = {q["id"]: [decode(t) for t in q["tokens"]] for q in saved["plan"]["queues"]}
    assert queues["WF.Text-->waits.In"] == ["x"], queues


@pytest.mark.parametrize("seen", ["after the tool's end", "never"])
def test_a_tool_node_ended_by_sigint_was_stopped_only_by_a_ctrl_c_wfpy_had(
    tmp_path: Path, seen: str
) -> None:
    """The terminal's Ctrl-C reaches the tool and wfpy in one call, but wfpy
    sees it only once its main thread has run the signal's handler, which a
    loaded machine delays past the tool's end (once in 61 passes of the row
    above under load): the tool's end then read no stop, and was said
    `failed`. The order forced: the tool ends by a SIGINT of its own, and
    wfpy is sent one 0.3 s later, within `SIGINT_SEEN_S`; the tool was
    stopped. A SIGINT wfpy never has is the tool's own: it failed."""
    if seen == "never":
        cmd = "kill -INT $$"
    else:
        # The sender holds none of the tool's pipes, which wfpy reads to
        # their end before it looks at how the tool ended.
        cmd = 'w=$PPID; (sleep 0.3; kill -INT "$w") </dev/null >/dev/null 2>&1 & kill -INT $$'
    (tmp_path / "flow.py").write_text(WAITS_FLOW.format(cmd=cmd), encoding="utf-8")
    argv = ["run", "flow.py", "-i", "Text=x", "--out-dir", "out", "--run-id", "r"]
    ran = _in_a_terminal(tmp_path, argv)
    assert "exit_code=-2" in ran.shown, ran.shown
    error = _run_record(tmp_path)["error"]
    listed = [(f["instance"], f["outcome"]) for f in error["firingsFailedOrStopped"]]
    if seen == "never":
        assert ran.exit_code() == 1, ran.shown
        assert listed == [("waits", "failed")], error
    else:
        assert ran.status is not None and os.WIFSIGNALED(ran.status), ran.shown
        assert error["message"] == "KeyboardInterrupt"
        assert "cause" not in error, error
        assert listed == [("waits", "stopped")], error
    # The call's result in the shared context says the same end.
    assert _tool_call_said(tmp_path, "waits")["status"] == listed[0][1]


# ── Each kind of child, its terminal ─────────────────────────────────────────

FACTS_TOOL = """\
import sys

from wfpy import Port, action, connect, task, tool, workflow


@tool(cmd=sys.executable, args=[{facts!r}], inherit_stdio={inherit}, timeout=30)
def look() -> None: ...


@task
class Step:
    _done: bool = False

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={{}}, produces={{"Out": 1}})
    def go(self):
        if self._done:
            return None
        self._done = True
        return look().returncode


@workflow(outputs={{"Out": int}})
def flow():
    s = Step()
    connect(s.Out, "Out")
"""

FACTS_CLASS_TOOL = """\
import sys

from wfpy import File, Port, connect, tool, workflow


@tool(cmd=sys.executable, args=["-c", {code!r}, "{{out.Out}}"], inherit_stdio={inherit})
class Look:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@workflow(inputs={{"Text": str}}, outputs={{"Out": File}})
def flow():
    t = Look()
    connect("Text", t.In)
    connect(t.Out, "Out")
"""

CLASS_TOOL_CODE = (
    "import runpy, sys; runpy.run_path({facts!r}, run_name='__main__'); "
    "open(sys.argv[1], 'w').write('looked')"
)

FACTS_AGENT = """\
from wfpy import Port, agent, connect, workflow


@agent(prompt="Answer.", transport="{transport}")
class Writer:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={{"Text": str}}, outputs={{"Result": str}})
def flow():
    w = Writer()
    connect("Text", w.In)
    connect(w.Out, "Result")
"""

CLAUDE_STAND_IN = """\
import json, runpy
runpy.run_path({facts!r}, run_name="__main__")
print(json.dumps({{"content": json.dumps({{"outputs": {{"Out": "answered"}}}})}}))
"""

KINDS = [
    "function tool",
    "function tool given the terminal",
    "subprocess tool",
    "subprocess tool given the terminal",
    "claude-cli",
    "acp",
]


def _facts_project(tmp_path: Path, kind: str) -> list[str]:
    flow = tmp_path / "flow.py"
    given = "given the terminal" in kind
    argv = ["run", "flow.py", "--out-dir", "out"]
    if kind.startswith("function tool"):
        flow.write_text(FACTS_TOOL.format(facts=str(FACTS), inherit=given), encoding="utf-8")
        return argv
    if kind.startswith("subprocess tool"):
        code = CLASS_TOOL_CODE.format(facts=str(FACTS))
        flow.write_text(FACTS_CLASS_TOOL.format(code=code, inherit=given), encoding="utf-8")
        return [*argv, "-i", "Text=x"]
    flow.write_text(FACTS_AGENT.format(transport=kind), encoding="utf-8")
    argv = [*argv, "-i", "Text=x"]
    if kind == "claude-cli":
        stand_in = tmp_path / "claude_stand_in.py"
        stand_in.write_text(CLAUDE_STAND_IN.format(facts=str(FACTS)), encoding="utf-8")
        return [*argv, "--agent-cli-claude-command", shlex.join([sys.executable, str(stand_in)])]
    pytest.importorskip("acp")
    command = [sys.executable, str(FAKE_ACP), str(tmp_path / "acp.jsonl"), "--facts", "1"]
    return [*argv, "--agent-cli-acp-command", shlex.join(command)]


@pytest.mark.parametrize("kind", KINDS)
def test_each_child_shares_the_terminal_or_has_none(tmp_path: Path, kind: str) -> None:
    argv = _facts_project(tmp_path, kind)
    env = {"WFPY_TEST_FACTS": str(tmp_path), "WFPY_TEST_KIND": "child"}
    ran = _in_a_terminal(tmp_path, argv, env=env)
    assert ran.exit_code() == 0, ran.shown
    facts = json.loads((tmp_path / "child.json").read_text(encoding="utf-8"))
    # Every one is wfpy's own child, whatever its group.
    assert facts["ppid"] == ran.pid
    if "given the terminal" in kind:
        # A foreground program beside wfpy: wfpy's group, wfpy's terminal.
        assert facts["leads_a_session"] is False
        assert facts["pgid"] == ran.pid
        assert facts["stdin_devnull"] is False
        assert facts["tty"] == "opened"
    else:
        assert facts["leads_a_session"] is True
        assert facts["pgid"] == facts["pid"]
        # An ACP agent's stdin is the protocol's pipe; every other's is empty.
        assert facts["stdin_devnull"] is (kind != "acp")
        assert facts["tty"] in (errno.ENXIO, errno.ENOTTY, errno.EIO)


# ── A child that stops itself ────────────────────────────────────────────────


def test_a_child_with_no_terminal_that_sends_itself_sigtstp_is_not_stopped(
    tmp_path: Path,
) -> None:
    """Its group is orphaned (its parent is in another session): the kernel
    does not stop it for SIGTSTP, as it would a job of the terminal's."""
    _tool_flow(tmp_path, "kill -TSTP $$; echo after", inherit=False, timeout=20)
    ran = _in_a_terminal(tmp_path, ["run", "flow.py", "--out-dir", "out"])
    assert ran.exit_code() == 0, ran.shown
    assert _result(tmp_path)[:2] == [0, "after\n"]
    assert ran.took < 15, f"{ran.took:.1f} s:\n{ran.shown}"


def test_a_child_that_sends_itself_sigstop_ends_at_its_timeout(tmp_path: Path) -> None:
    """SIGSTOP stops any process: its firing waits for the tool's timeout,
    and its group is killed with SIGKILL, which a stopped process takes."""
    _tool_flow(tmp_path, "kill -STOP $$; echo after", inherit=False, timeout=2)
    ran = _in_a_terminal(tmp_path, ["run", "flow.py", "--out-dir", "out"])
    assert ran.exit_code() == 1, ran.shown
    assert "timed out after 2 seconds" in ran.shown
    assert ran.took < 15, f"{ran.took:.1f} s:\n{ran.shown}"
