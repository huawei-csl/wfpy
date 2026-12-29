"""A child process a firing waits for: it shares wfpy's terminal and the
terminal's Ctrl-C, or it has no terminal at all.

A Ctrl-C in a terminal is a SIGINT to every process of the foreground
process group, and an IDE's Stop sends SIGINT to the run's group: a child
in wfpy's group (an agent's CLI or ACP process, a tool, a validator, a
skill's script, an LSP or MCP server) gets the SIGINT wfpy got, and one
that ends on it fails the firing that the first stop was to let end. A
process either shares the terminal, and then shares its Ctrl-C, or has
none:

- A child given the terminal by declaration (a ``@tool`` with
  ``inherit_stdio=True``: `foreground_run`, `foreground_popen`) is a
  foreground program beside wfpy, as on 1.4: in wfpy's process group, with
  wfpy's stdin, so that it can set and read the terminal (``stty``, a
  pager, a password prompt), and the terminal's Ctrl-C reaches it as the
  terminal sends it. It is ended by what ends wfpy's group (an IDE's kill
  of the group, the terminal's SIGHUP) and, by parent, by the second
  Ctrl-C.
- Every other child (`popen`, `run`) has no terminal, on every Python:
  a session of its own (`GROUP`; a group alone, as ``process_group=0``
  makes, would be a background group of wfpy's session, which the kernel
  stops with SIGTTOU or SIGTTIN when it touches the terminal, until its
  timeout or for ever), so that opening ``/dev/tty`` fails at once with
  the system's own error, and its stdin is ``/dev/null`` unless the caller
  gives one. It stays wfpy's child (no double fork) and wfpy's
  descendant, found by parent by the second Ctrl-C's end of the run's
  processes (`_stop_runtime`). A wait that should end at the first stop
  has a cancel the stop's watcher calls, never the terminal's signal
  reaching it by accident. Its group is orphaned (its parent is in another
  session), so a SIGTSTP it sends itself, or a SIGTTIN, does not stop it;
  a SIGSTOP does, and its firing then waits for its timeout (the group is
  killed with SIGKILL, which a stopped process takes) or, with none, for
  the second Ctrl-C.

What a group of its own costs is the end that wfpy's group brought: an
IDE kills the run by killing wfpy's group (SIGKILL to ``-pid``), and a
terminal's close sends SIGHUP to its foreground group, neither of which
now reaches the child. So wfpy holds each such group with a warden: this
file run by its path (``<python> -I _child_group.py --warden <wfpy pid>``),
stdlib only, wfpy's child in a group of its own, told on its stdin each
group wfpy starts (``+<pgid>``) and each it has reaped (``-<pgid>``). When
wfpy is gone (its stdin ends, or its parent changes) it ends every group
it still holds: SIGTERM, then SIGKILL after `TERM_WAIT_S`. It lives while
wfpy holds a group and ends with the last one; a SIGTERM (the second
Ctrl-C's) ends its groups as wfpy's death does.

On Windows a child with no terminal gets ``CREATE_NEW_PROCESS_GROUP``,
which leaves it out of the console's Ctrl-C (it still gets Ctrl-Break and
the console's close), and its stdin is ``NUL``; it keeps the console
itself (it could open ``CONIN$``). The same rule as on POSIX there would
be ``DETACHED_PROCESS`` (no console: ``CONIN$`` fails to open), not taken
because every console program such a child starts would then open a
console window of its own, and none of it is tested on Windows. A child
given the terminal shares the console and its Ctrl-C, as on POSIX. There
is no warden there."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
import threading
import time
from typing import IO, Any, Iterator

#: The arguments of `subprocess.Popen` (and `asyncio.create_subprocess_exec`)
#: that start a child with no terminal: a session of its own (and so a
#: process group of its own), made in the child before its program runs,
#: the same on every Python, without a ``preexec_fn`` (Python code run in a
#: forked child of a process with threads), as the model host's start does.
#: It does not reparent the child.
GROUP: dict[str, Any]
if os.name == "posix":
    GROUP = {"start_new_session": True}
else:  # pragma: no cover - Windows is not tested
    GROUP = {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)}

#: Seconds between the warden's SIGTERM of the groups it holds and its SIGKILL.
TERM_WAIT_S = 2.0
#: Seconds between two looks of the warden at its parent.
PARENT_POLL_S = 0.5


# --- wfpy's side --------------------------------------------------------------


class _Held:
    """The warden of this process and the groups it holds."""

    def __init__(self) -> None:
        self.proc: subprocess.Popen[bytes] | None = None
        self.owner = 0
        self.groups: set[int] = set()


_HELD = _Held()
_GUARD: Any = None


def _guard() -> Any:
    global _GUARD
    if _GUARD is None:
        from wfpy._model_host_client import _Guard

        _GUARD = _Guard()
    return _GUARD


def _say(line: str) -> None:
    proc = _HELD.proc
    if proc is None or proc.stdin is None:
        return
    try:
        proc.stdin.write(line.encode() + b"\n")
        proc.stdin.flush()
    except (OSError, ValueError):
        pass


def _reap(proc: subprocess.Popen[bytes]) -> None:
    threading.Thread(target=proc.wait, name="wfpy-warden-reap", daemon=True).start()


def hold(pid: int) -> None:
    """Have the warden end the group of child ``pid`` (its leader) if wfpy
    dies before it has reaped it. Nothing on Windows."""
    if os.name != "posix":  # pragma: no cover
        return
    with _guard():
        if _HELD.owner != os.getpid():
            # A fork of wfpy holds no group of its parent's.
            _HELD.proc, _HELD.owner, _HELD.groups = None, os.getpid(), set()
        if _HELD.proc is None or _HELD.proc.poll() is not None:
            try:
                _HELD.proc = subprocess.Popen(
                    [sys.executable, "-I", os.path.abspath(__file__), "--warden", str(os.getpid())],
                    stdin=subprocess.PIPE,
                    stdout=subprocess.DEVNULL,
                    **GROUP,
                )
            except OSError:
                _HELD.proc = None
                return
            for held in _HELD.groups:
                _say(f"+{held}")
        _HELD.groups.add(pid)
        _say(f"+{pid}")


def release(pid: int) -> None:
    """Child ``pid`` is reaped: its group is not the warden's to end. The
    warden ends with the last group it held."""
    if os.name != "posix":  # pragma: no cover
        return
    with _guard():
        if _HELD.owner != os.getpid() or pid not in _HELD.groups:
            return
        _HELD.groups.discard(pid)
        _say(f"-{pid}")
        if not _HELD.groups and _HELD.proc is not None:
            proc, _HELD.proc = _HELD.proc, None
            if proc.stdin is not None:
                try:
                    proc.stdin.close()
                except OSError:
                    pass
            _reap(proc)


def popen(args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
    """`subprocess.Popen` of a child with no terminal (a session of its own,
    stdin ``/dev/null`` unless given), held by the warden until `release`
    (`ended`, `run`)."""
    kwargs.setdefault("stdin", subprocess.DEVNULL)
    proc: subprocess.Popen[Any] = subprocess.Popen(args, **GROUP, **kwargs)
    hold(proc.pid)
    return proc


def foreground_popen(args: Any, **kwargs: Any) -> subprocess.Popen[Any]:
    """`subprocess.Popen` of a child given the terminal: in wfpy's process
    group, with wfpy's stdin unless given. The terminal's Ctrl-C reaches it,
    and what ends wfpy's group ends it: no warden holds it. The caller waits
    for it inside `_stdio_runtime.terminal_given`, as `foreground_run` does."""
    return subprocess.Popen(args, **kwargs)


def foreground_run(args: Any, **kwargs: Any) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run` of a child given the terminal (`foreground_popen`):
    past its ``timeout`` the child is killed, as `subprocess.run` does."""
    # Here: this file is run by its path too, as the warden, outside wfpy.
    from wfpy._stdio_runtime import terminal_given

    with terminal_given():
        return subprocess.run(args, **kwargs)


def ended(proc: subprocess.Popen[Any]) -> None:
    """``proc``, started by `popen`, is reaped (or given up)."""
    release(proc.pid)


def run(
    args: Any,
    *,
    input: Any = None,
    capture_output: bool = False,
    timeout: float | None = None,
    check: bool = False,
    **kwargs: Any,
) -> subprocess.CompletedProcess[Any]:
    """`subprocess.run` of a child in a group of its own. A child past its
    ``timeout`` is killed with its group, then `subprocess.TimeoutExpired`
    is raised as `subprocess.run` raises it."""
    if capture_output:
        kwargs["stdout"] = subprocess.PIPE
        kwargs["stderr"] = subprocess.PIPE
    if input is not None:
        kwargs["stdin"] = subprocess.PIPE
    proc = popen(args, **kwargs)
    try:
        try:
            stdout, stderr = proc.communicate(input, timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            kill_group(proc)
            proc.wait()
            exc.stdout, exc.stderr = proc.communicate() if capture_output else (None, None)
            raise
        except BaseException:
            kill_group(proc)
            proc.wait()
            raise
    finally:
        ended(proc)
    done = subprocess.CompletedProcess(proc.args, proc.returncode, stdout, stderr)
    if check:
        done.check_returncode()
    return done


def kill_group(proc: Any) -> None:
    """Kill child ``proc`` and the group it leads, if it is still running."""
    if proc.returncode is not None:
        return
    if os.name == "posix":
        try:
            os.killpg(proc.pid, signal.SIGKILL)
            return
        except OSError:
            pass
    try:
        proc.kill()
    except OSError:
        pass


# --- the warden -----------------------------------------------------------------


def _lines(stream: IO[bytes]) -> Iterator[str]:
    for raw in stream:
        yield raw.decode("ascii", "replace").strip()


def _end(groups: set[int]) -> None:
    alive = set()
    for group in groups:
        try:
            os.killpg(group, signal.SIGTERM)
            alive.add(group)
        except OSError:
            pass
    deadline = time.monotonic() + TERM_WAIT_S
    while alive and time.monotonic() < deadline:
        for group in list(alive):
            try:
                os.killpg(group, 0)
            except OSError:
                alive.discard(group)
        time.sleep(0.05)
    for group in alive:
        try:
            os.killpg(group, signal.SIGKILL)
        except OSError:
            pass


def _warden_main(parent: int) -> int:
    groups: set[int] = set()
    lock = threading.Lock()
    gone = threading.Event()

    def read() -> None:
        try:
            for line in _lines(sys.stdin.buffer):
                if len(line) < 2 or not line[1:].isdigit():
                    continue
                with lock:
                    (groups.add if line[0] == "+" else groups.discard)(int(line[1:]))
        except OSError:
            pass
        gone.set()

    def on_term(_signum: int, _frame: Any) -> None:
        gone.set()

    signal.signal(signal.SIGTERM, on_term)
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    reader = threading.Thread(target=read, daemon=True)
    reader.start()
    while not gone.wait(PARENT_POLL_S):
        if os.getppid() != parent:
            break
    # The end of wfpy's pipe with nothing held is wfpy's own release.
    with lock:
        held = set(groups)
    _end(held)
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--warden":
        sys.exit(_warden_main(int(sys.argv[2])))
    sys.exit(2)
