"""What an engine's process holds and what it leaves, for ``wfpy engines
check``: its memory on a graphics card and off it, and the programs it
started."""

from __future__ import annotations

import os
import re
import signal
import subprocess
import time
import uuid
from pathlib import Path
from typing import Iterable

from wfpy import _child_group, _stop_runtime

#: The variable a check sets for the processes it starts, which their own
#: programs inherit: a program is found by it once nothing else ties it to the
#: engine.
MARK = "WFPY_ENGINE_CHECK"
#: How long a program has to end by itself, once the process that started it
#: has ended.
ENDS_S = 3.0


def on_the_card(pid: int | None) -> int | None:
    """What the NVIDIA cards hold for a process, in MB; None where nothing
    says it (another card, no card, a process it does not name)."""
    try:
        said = _child_group.run(
            ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout
    except (OSError, subprocess.TimeoutExpired):
        return None
    rows = re.findall(r"^(\d+), *(\d+)$", said, re.M)
    mine = [int(mb) for who, mb in rows if int(who) == pid]
    return sum(mine) if mine else None


def off_the_card(pid: int | None) -> int | None:
    """What a process holds of the computer's own memory, in kB, without the
    files it reads in place; None where the system is not Linux, whose own C
    library alone gives back what a release freed (`_free_the_heap`).

    In kB as Linux says it, since what is said is the difference of two: each
    cut to whole MB first, a growth of 100 MB and one page is 101 now and
    then. ``status`` is inaccurate by Linux's own word (proc_pid_status(5)):
    it is read only where ``smaps_rollup``, which is not, cannot be."""
    for file, name in (("smaps_rollup", "Anonymous"), ("status", "RssAnon")):
        try:
            said = Path(f"/proc/{pid}/{file}").read_text(encoding="utf-8")
            return int(re.findall(rf"^{name}:\s*(\d+) kB$", said, re.M)[0])
        except (OSError, IndexError):
            continue
    return None


def _ps(what: str, pid: int | None) -> str:
    try:
        said: str = _child_group.run(
            ["ps", "-ww", "-o", what, "-p", str(pid)],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            errors="replace",
            timeout=10,
        ).stdout
        return said.strip()
    except (OSError, subprocess.TimeoutExpired):
        return ""


class Programs:
    """The programs an engine started that are running, each by its process id
    and its start. They are found by their parent, and on Linux by `MARK` too,
    which a program keeps in a session of its own and after its parent's end."""

    def __init__(self) -> None:
        self.mark = uuid.uuid4().hex
        #: What a process of the check is given, to know its programs by.
        self.env = {MARK: self.mark}
        #: Every one seen, so that one whose parent has ended is known again.
        self._seen: dict[int, str] = {}

    def running(
        self, model: int | None, wfpys: Iterable[int] = (), group: int | None = None
    ) -> dict[int, str]:
        """Those of the engine whose model's process is ``model``. ``wfpys``:
        the model hosts, which with their own processes are wfpy's.
        ``group``: a process group that is the engine's code's alone."""
        table = _stop_runtime._process_table() or {}
        hosts = set(wfpys)
        found = {pid for pid in self._seen if pid in table}.union(self._marked(table))
        if group is not None:
            found |= {pid for pid in table if _group_of(pid) == group}
        if model in table:
            found |= set(_stop_runtime._descendants(table, model))
        now = {}
        for pid in found:
            parent, state, start = table[pid]
            wfpy = pid == model or pid in hosts or parent in hosts
            if not wfpy and not state.startswith("Z") and self._seen.get(pid, start) == start:
                now[pid] = start
        self._seen.update(now)
        return now

    def _marked(self, table: Iterable[int]) -> Iterable[int]:
        mark = f"{MARK}={self.mark}".encode()
        for pid in table:
            try:
                if mark in Path(f"/proc/{pid}/environ").read_bytes().split(b"\0"):
                    yield pid
            except OSError:  # another person's, gone meanwhile, or no /proc
                continue

    def left(self, group: int | None = None) -> list[str]:
        """The programs still running once the engine's processes have ended,
        as typed. Each is ended here."""
        until = time.monotonic() + ENDS_S
        while (still := self.running(None, group=group)) and time.monotonic() < until:
            time.sleep(0.1)
        said = names(still)
        table = _stop_runtime._process_table() or {}
        mine = [pid for pid, start in still.items() if pid in table and table[pid][2] == start]
        targets = _stop_runtime._Targets(table, mine)
        targets.send(signal.SIGTERM)
        until = time.monotonic() + 1.0
        while targets.alive(_stop_runtime._process_table() or {}) and time.monotonic() < until:
            time.sleep(0.05)
        targets.send(signal.SIGKILL)
        targets.close()
        return said


def _group_of(pid: int) -> int | None:
    try:
        return os.getpgid(pid)
    except OSError:
        return None


def names(pids: Iterable[int]) -> list[str]:
    """Programs as typed, each once, cut where they are long."""
    said = []
    for pid in pids:
        try:
            typed = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ")
            text = typed.decode("utf-8", "replace").strip()
        except OSError:
            text = _ps("command=", pid)
        if text and text not in said:
            said.append(text)
    return [text if len(text) <= 80 else f"{text[:77]}..." for text in said]
