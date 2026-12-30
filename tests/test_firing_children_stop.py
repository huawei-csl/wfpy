"""A Ctrl-C reaches wfpy, not the children its firings wait for.

A terminal sends a Ctrl-C to its whole foreground process group, and an
IDE's Stop sends SIGINT to the run's group. An agent's process (a CLI
agent's, an ACP agent's) and a tool's were in wfpy's group: each got the
SIGINT wfpy got, and one that ends on it (an agent in Node, or in Python
with SIGINT's default action) failed its firing, where the first stop is
to let the firings in flight end. Each is now in a group of its own
(`wfpy._child_group`): the first Ctrl-C lets its turn end, the second ends
it with the run's other processes, and a kill of wfpy's group (the IDE's
last press) ends it through the warden that holds its group.

Each case runs `wfpy run` in a session of its own, as a terminal runs a
command, and signals its group as the terminal does.
"""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

import wfpy

pytestmark = pytest.mark.skipif(
    os.name != "posix" or not hasattr(os, "killpg"), reason="process groups are POSIX"
)

HERE = Path(__file__).resolve().parent
FAKE_ACP = HERE / "fake_acp_agent.py"
SRC = Path(wfpy.__file__).resolve().parents[1]

# `wfpy run` as a terminal starts it: SIGINT's handler is Python's own,
# whatever the test runner's job control left (a background job ignores it).
LAUNCH = (
    "import signal, sys; signal.signal(signal.SIGINT, signal.default_int_handler); "
    "from wfpy.cli import main; sys.argv[0] = 'wfpy'; main()"
)

# What a stand-in does over its turn: it says it started, waits for `go`
# (60 s at most) and says it is done. SIGINT has its default action.
HOLD = """\
import os, signal, sys, time
from pathlib import Path

signal.signal(signal.SIGINT, signal.SIG_DFL)
held = Path(os.environ["WFPY_TEST_HOLD"])
# Written beside and renamed: a test that sees the file reads the whole pid.
(held / ".started.part").write_text(str(os.getpid()))
os.replace(held / ".started.part", held / "started")
deadline = time.monotonic() + 60
while not (held / "go").exists() and time.monotonic() < deadline:
    time.sleep(0.05)
(held / "done").write_text("1")
"""

# `claude --print`, answering with its JSON.
CLAUDE_STAND_IN = (
    HOLD
    + """
import json
print(json.dumps({"content": json.dumps({"outputs": {"Out": "answered"}})}))
"""
)

# A tool that writes its output file.
TOOL_STAND_IN = (
    HOLD
    + """
Path(sys.argv[1]).write_text("answered")
"""
)

AGENT_FLOW = """\
from wfpy import Port, action, agent, connect, task, workflow


@agent(prompt="Answer.", transport="{transport}")
class Writer:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@task
class Shout:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={{"In": 1}}, produces={{"Out": 1}})
    def go(self, In: str) -> str:
        return In.upper()


@workflow(inputs={{"Text": str}}, outputs={{"Result": str}})
def flow():
    w = Writer()
    s = Shout()
    connect("Text", w.In)
    connect(w.Out, s.In)
    connect(s.Out, "Result")
"""

TOOL_FLOW = """\
import sys
from pathlib import Path

from wfpy import File, Port, action, connect, task, tool, workflow


@tool(cmd=sys.executable, args=[{stand_in!r}, "{{out.Out}}"])
class Slow:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[File](direction="out", ext=".txt")


@task
class Shout:
    class Ports:
        In = Port[File](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={{"In": 1}}, produces={{"Out": 1}})
    def go(self, In) -> str:
        return Path(str(In)).read_text().upper()


@workflow(inputs={{"Text": str}}, outputs={{"Result": str}})
def flow():
    w = Slow()
    s = Shout()
    connect("Text", w.In)
    connect(w.Out, s.In)
    connect(s.Out, "Result")
"""

KINDS = ["claude-cli", "acp", "tool"]


def _project(tmp_path: Path, kind: str) -> tuple[Path, list[str]]:
    """The workflow file of ``kind`` and the options its run takes."""
    if kind == "acp":
        pytest.importorskip("acp")
    held = tmp_path / "held"
    held.mkdir()
    flow = tmp_path / "flow.py"
    if kind == "tool":
        stand_in = tmp_path / "slow_tool.py"
        stand_in.write_text(TOOL_STAND_IN, encoding="utf-8")
        flow.write_text(TOOL_FLOW.format(stand_in=str(stand_in)), encoding="utf-8")
        return flow, []
    flow.write_text(AGENT_FLOW.format(transport=kind), encoding="utf-8")
    if kind == "claude-cli":
        stand_in = tmp_path / "claude_stand_in.py"
        stand_in.write_text(CLAUDE_STAND_IN, encoding="utf-8")
        return flow, ["--agent-cli-claude-command", shlex.join([sys.executable, str(stand_in)])]
    command = [sys.executable, str(FAKE_ACP), str(tmp_path / "acp.jsonl"), "--hold", str(held)]
    return flow, ["--agent-cli-acp-command", shlex.join(command)]


def _env(tmp_path: Path) -> dict[str, str]:
    return {**os.environ, "PYTHONPATH": str(SRC), "WFPY_TEST_HOLD": str(tmp_path / "held")}


def _start(tmp_path: Path, argv: list[str]) -> subprocess.Popen[str]:
    return subprocess.Popen(
        [sys.executable, "-c", LAUNCH, *argv],
        cwd=tmp_path,
        env=_env(tmp_path),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )


def _wait_for(path: Path, bound_s: float = 60.0) -> None:
    deadline = time.monotonic() + bound_s
    while not path.exists():
        assert time.monotonic() < deadline, f"no {path.name} within {bound_s} s"
        time.sleep(0.05)


def _alive(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except OSError:
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True
        return True
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _gone_within(pid: int, bound_s: float) -> bool:
    deadline = time.monotonic() + bound_s
    while _alive(pid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _ended(proc: subprocess.Popen[str], bound_s: float = 60.0) -> str:
    try:
        out, _ = proc.communicate(timeout=bound_s)
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        out, _ = proc.communicate()
        pytest.fail(f"wfpy run did not end within {bound_s} s:\n{out}")
    return out


def _end(proc: subprocess.Popen[str], child: int | None) -> None:
    if proc.poll() is None:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait()
    if child is not None and _alive(child):
        try:
            os.killpg(child, signal.SIGKILL)
        except OSError:
            pass


@pytest.mark.parametrize("kind", KINDS)
def test_the_first_ctrl_c_lets_the_turn_end_and_the_run_resumes(tmp_path: Path, kind: str) -> None:
    flow, options = _project(tmp_path, kind)
    held = tmp_path / "held"
    out_dir = tmp_path / "out"
    proc = _start(
        tmp_path, ["run", str(flow), "--input", "Text=x", "--out-dir", str(out_dir), *options]
    )
    child = None
    try:
        _wait_for(held / "started")
        child = int((held / "started").read_text())
        os.killpg(proc.pid, signal.SIGINT)
        time.sleep(0.5)
        # The child got no SIGINT: it is in a group of its own.
        assert _alive(child), "the SIGINT to wfpy's group ended the firing's child"
        (held / "go").write_text("1")
        out = _ended(proc)
    finally:
        _end(proc, child)
    assert (held / "done").exists()
    # wfpy ends as Python does after an interrupt; the firing ended well.
    assert proc.returncode == -signal.SIGINT, out
    assert "FAILED" not in out, out
    (line,) = [line for line in out.splitlines() if "stopped; resume it: " in line]
    command = shlex.split(line.split("stopped; resume it: ", 1)[1])
    assert command[0] == "wfpy"
    resumed = subprocess.run(
        [sys.executable, "-c", LAUNCH, *command[1:], *options],
        cwd=tmp_path,
        env=_env(tmp_path),
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert resumed.returncode == 0, resumed.stdout + resumed.stderr
    # The fake ACP agent answers `reply N`; the stand-ins `answered`.
    answer = "REPLY 1" if kind == "acp" else "ANSWERED"
    assert f"Result: {answer}" in resumed.stdout, resumed.stdout
    # The resume went on from the firing's token: the child was not asked again.
    if kind == "acp":
        assert len((tmp_path / "acp.jsonl").read_text().splitlines()) == 1


@pytest.mark.parametrize("kind", KINDS)
def test_the_second_ctrl_c_ends_the_child(tmp_path: Path, kind: str) -> None:
    flow, options = _project(tmp_path, kind)
    held = tmp_path / "held"
    proc = _start(
        tmp_path,
        ["run", str(flow), "--input", "Text=x", "--out-dir", str(tmp_path / "o"), *options],
    )
    child = None
    try:
        _wait_for(held / "started")
        child = int((held / "started").read_text())
        os.killpg(proc.pid, signal.SIGINT)
        time.sleep(0.3)
        os.killpg(proc.pid, signal.SIGINT)
        out = _ended(proc)
        assert proc.returncode == -signal.SIGINT, out
        assert _gone_within(child, 10.0), f"the child {child} outlived the second Ctrl-C"
    finally:
        _end(proc, child)
    assert not (held / "done").exists()


@pytest.mark.parametrize("kind", KINDS)
def test_a_kill_of_wfpy_s_group_ends_the_child(tmp_path: Path, kind: str) -> None:
    """What an IDE does at its last press of Stop: SIGKILL to the run's
    group. The child is not in it; the warden that holds its group ends it."""
    flow, options = _project(tmp_path, kind)
    held = tmp_path / "held"
    proc = _start(
        tmp_path,
        ["run", str(flow), "--input", "Text=x", "--out-dir", str(tmp_path / "o"), *options],
    )
    child = None
    try:
        _wait_for(held / "started")
        child = int((held / "started").read_text())
        os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        assert _gone_within(child, 15.0), f"the child {child} outlived wfpy killed with its group"
    finally:
        _end(proc, child)
    assert not (held / "done").exists()


def test_a_child_in_a_group_of_its_own_stays_wfpy_s_child() -> None:
    """Found by parent, as the second Ctrl-C's end of the run's processes
    finds it: no double fork, no session that reparents it. The warden ends
    with the last group it holds."""
    from wfpy import _child_group

    proc = _child_group.popen([sys.executable, "-c", "import time; time.sleep(30)"])
    try:
        assert os.getpgid(proc.pid) == proc.pid != os.getpgid(0)
        if Path("/proc").is_dir():
            stat = Path(f"/proc/{proc.pid}/stat").read_text()
            assert int(stat.rsplit(")", 1)[1].split()[1]) == os.getpid()
        warden = _child_group._HELD.proc
        assert warden is not None and warden.poll() is None
    finally:
        _child_group.kill_group(proc)
        proc.wait()
        _child_group.ended(proc)
    assert _child_group._HELD.proc is None
    assert warden.wait(timeout=10) == 0


def test_a_run_with_no_ctrl_c_is_as_before(tmp_path: Path) -> None:
    flow, options = _project(tmp_path, "claude-cli")
    (tmp_path / "held" / "go").write_text("1")
    proc = _start(
        tmp_path,
        ["run", str(flow), "--input", "Text=x", "--out-dir", str(tmp_path / "o"), *options],
    )
    out = _ended(proc)
    assert proc.returncode == 0, out
    (record,) = list((tmp_path / "o").rglob("run.wf-run.json"))
    assert not json.loads(record.read_text()).get("error")
    assert "Result: ANSWERED" in out, out


# Where wfpy starts a process itself, and why it is not through `_child_group`.
STARTS_OF_THEIR_OWN = {
    "_child_group.py": "the helper itself",
    "acp_client.py": "an asyncio start, with `_child_group.GROUP` and `hold`",
    "sidecar_cli.py": "the sidecar's command, not a firing's child",
    "_model_host.py": "the host's workers, its downloads and their end, in its group",
    "_model_host_client.py": "the model host, in a session of its own",
    "_stop_runtime.py": "`ps`, read by the second Ctrl-C",
}


def test_every_child_a_firing_waits_for_starts_through_the_helper() -> None:
    import re

    start = re.compile(
        r"subprocess\.(Popen|run|call|check_call|check_output)\(|create_subprocess_(exec|shell)\("
    )
    found = {
        path.name
        for path in (SRC / "wfpy").glob("*.py")
        if start.search(path.read_text(encoding="utf-8"))
    }
    assert found <= set(STARTS_OF_THEIR_OWN), sorted(found - set(STARTS_OF_THEIR_OWN))
