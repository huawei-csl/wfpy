"""How a download ends on this machine, with what wfpy takes for granted of
the system: for a Mac, where no test of wfpy's own runs yet. Not collected by
pytest (no ``test_`` name). Runs on Linux too.

    python tests/manual/check_download_ends.py
    python tests/manual/check_download_ends.py --busy
    python tests/manual/check_download_ends.py --python /path/to/another/python3 --ends 20

It asks no server and loads no model: its downloads are processes that write
small files on eight threads, as a download of many files does. Each line
begins with ``right``, ``WRONG`` or ``not shown``, says what was seen, and
ends with what a right answer looks like. ``not shown`` is no fault: something
else kept the computer or its disk busy, and the line says what to do. The
exit status is 1 if a line says ``WRONG``.

``--busy`` keeps the disk busy meanwhile (about 1 GB, written again and
again), and says how long the disk held the slowest ``open()``: a run in which
it held none shows nothing about a slow disk, and says so. ``--python`` is the
Python a model host would run on: python.org's, Homebrew's and uv's can each be
given. ``--ends`` is how many downloads are ended in each of the three ways.
Everything is written in a new temporary folder (``TMPDIR`` says where), and
removed. With 240 ends it takes some five minutes, and longer with ``--busy``.
"""

from __future__ import annotations

import argparse
import bisect
import contextlib
import errno
import json
import os
import platform
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / folder) for folder in ("src", "tests", "engines/diffusers/tests")]
import test_generation_diffusers as rows  # noqa: E402
from wfpy import _model_host as host  # noqa: E402
from wfpy import _model_host_client as client  # noqa: E402

#: An ``open()`` that takes longer is one the disk held: the time between the
#: two reads of a stopped process's files on macOS.
HELD_S = host.OPEN_FILES_SETTLE_S

#: The start of a program that has the host file's names, as a host's own
#: processes do: by its path, on the Python given.
_THE_HOST_FILE = """
import importlib.util, json, os, signal, subprocess, sys, time
spec = importlib.util.spec_from_file_location("the_host_file", sys.argv[1])
host = importlib.util.module_from_spec(spec)
sys.modules["the_host_file"] = host
spec.loader.exec_module(host)
"""

#: A parent, and its child that waits for the parent's end.
_SEES_THE_END = """
import os, subprocess, sys, time
if len(sys.argv) == 1:
    subprocess.Popen([*sys.orig_argv, str(os.getpid())])
    time.sleep(600)
parent = int(sys.argv[1])
assert os.getppid() == parent
print("ready", flush=True)
until = time.monotonic() + 30
while os.getppid() == parent and time.monotonic() < until:
    time.sleep(0.001)
print(time.monotonic() if os.getppid() != parent else "never", flush=True)
"""

#: A parent that has a file open, and its child that stops it, reads its files
#: and kills it, as what ends a download from outside does.
_ENDS_ITS_PARENT = (
    _THE_HOST_FILE
    + """
folder = sys.argv[2]
if len(sys.argv) == 3:
    held = open(os.path.join(folder, "held.incomplete"), "wb")
    subprocess.Popen([*sys.orig_argv, "ends"])
    time.sleep(600)
parent = os.getppid()
starter = host._Starter(parent)
said = {"python": sys.version.split()[0], "program": sys.executable, "stopped": False}
os.kill(parent, signal.SIGSTOP)
host._wait_stopped(parent, 5.0)
if host._DARWIN:
    said["stopped"] = host._darwin_state(parent) == b"T"
else:
    said["stopped"] = open(f"/proc/{parent}/stat").read().rpartition(")")[2].split()[0] == "T"
said["files"] = [os.path.basename(path) for path, *_ in host._partials(parent, folder)]
starter.kill()
try:
    starter.wait(5.0)
    said["ended"] = True
except subprocess.TimeoutExpired:
    said["ended"] = False
print(json.dumps(said), flush=True)
"""
)

#: Makes files in a folder until it is told to stop, and says when each
#: ``open()`` began and ended.
_MAKES_FILES = """
import json, os, sys, time
folder, stop = sys.argv[1:3]
now, took, n = time.monotonic_ns, [], 0
print("ready", flush=True)
while not os.path.exists(stop):
    for _ in range(200):
        path = f"{folder}/made-{n}"
        began = now()
        made = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        ended = now()
        os.close(made)
        took.append((began, ended))
        n += 1
print(json.dumps(took))
"""

#: Removes the files of a folder, and says when each removal began and ended.
_REMOVES_FILES = """
import json, os, sys, time
folder, now, took = sys.argv[1], time.monotonic_ns, []
for n in range(int(sys.argv[2])):
    path = f"{folder}/old-{n}"
    began = now()
    os.unlink(path)
    took.append((began, now()))
print(json.dumps(took))
"""

#: Keeps the disk busy: a large file, then many small ones, each asked to be
#: on the disk itself (macOS's ``fsync`` alone does not ask for that).
_KEEPS_THE_DISK_BUSY = """
import os, sys, time
folder, me = sys.argv[1], sys.argv[2]
def on_the_disk(file):
    file.flush()
    try:
        import fcntl
        fcntl.fcntl(file.fileno(), fcntl.F_FULLFSYNC)
    except (ImportError, AttributeError, OSError):
        os.fsync(file.fileno())
block = os.urandom(1 << 20)
parent = os.getppid()
while os.getppid() == parent:
    with open(os.path.join(folder, f"large-{me}"), "wb") as large:
        for _ in range(256):
            large.write(block)
        on_the_disk(large)
    for n in range(100):
        with open(os.path.join(folder, f"small-{me}-{n}"), "wb") as small:
            small.write(block[:4096])
            on_the_disk(small)
"""

_WRONG: list[str] = []
_NOT_SHOWN: list[str] = []


def say(right: bool | None, what: str, seen: str, wanted: str) -> None:
    mark = {True: "right", False: "WRONG", None: "not shown"}[right]
    if right is not True:
        (_NOT_SHOWN if right is None else _WRONG).append(what)
    print(f"{mark:9}  {what}: {seen}.\n{'':9}  A right answer: {wanted}.", flush=True)


def _ms(seconds: float) -> str:
    return f"{seconds:.1f} s" if seconds >= 1 else f"{seconds * 1000:.1f} ms"


def _said(program: str, python: str, *args: str) -> tuple[subprocess.Popen[str], Callable[[], str]]:
    proc = subprocess.Popen(
        [python, "-I", "-c", program, *args],
        stdout=subprocess.PIPE, text=True, start_new_session=True,
    )  # fmt: skip
    assert proc.stdout is not None
    return proc, proc.stdout.readline


# ── What wfpy takes for granted of the system ───────────────────────────


def a_process_sees_its_parents_end(python: str) -> None:
    proc, line = _said(_SEES_THE_END, python)
    ready = line().strip()
    killed = time.monotonic()
    proc.kill()
    changed = line().strip()
    proc.wait(30)
    seen = ready == "ready" and changed != "never" and changed != ""
    after = float(changed) - killed if seen else 0.0
    say(
        seen and after < 1.0,
        "1. A process sees the end of the one that started it",
        f"{_ms(after)} after the kill" if seen else "it never did",
        "within a second",
    )


def a_child_ends_its_parent(python: str, root: Path) -> None:
    folder = root / "parent"
    folder.mkdir()
    proc, line = _said(_ENDS_ITS_PARENT, python, str(host.__file__), str(folder))
    told = line()
    with contextlib.suppress(ProcessLookupError):
        os.killpg(proc.pid, signal.SIGKILL)
    code = proc.wait(30)
    said: dict[str, Any] = json.loads(told) if told.strip() else {}
    say(
        bool(said.get("stopped") and said.get("ended")) and code == -signal.SIGKILL,
        "2. A process may stop and kill the one that started it",
        f"stopped {said.get('stopped', 'not said')}, ended {said.get('ended', 'not said')}, "
        f"exit status {code}",
        f"stopped True, ended True, exit status {-signal.SIGKILL}",
    )
    say(
        said.get("files") == ["held.incomplete"],
        "3. It can read which files that one has open",
        f"{said.get('files', 'nothing said')}, on Python {said.get('python', '?')} "
        f"({said.get('program', python)})",
        "['held.incomplete'], with each Python you use wfpy with (--python)",
    )


def _waited(root: Path, same: bool, count: int = 20000) -> dict[int, tuple[int, float]]:
    """A process makes files in a folder while another removes older ones, in
    the ``same`` folder or in one beside it. For each of ``_INTO`` (how far
    into an ``open()`` a removal began, at least): the number of ``open()``s
    in which one began, and the share of them that the first of these did not
    end before. Each call is some 30 millionths of a second, and both read the
    system's one clock.

    An ``open()`` counts once. One that another program interrupts, outside
    the folder's lock, lasts some milliseconds, and thousands of removals
    begin and end in it: counted each, they hid the answer on a busy
    computer."""
    folder, other, stop = root / "made-in", root / "beside-it", root / "stop"
    folder.mkdir()
    other.mkdir()
    removed_in = folder if same else other
    for n in range(count):
        (removed_in / f"old-{n}").touch()
    maker, line = _said(_MAKES_FILES, sys.executable, str(folder), str(stop))
    line()
    remover, _ = _said(_REMOVES_FILES, sys.executable, str(removed_in), str(count))
    removals = json.loads(remover.communicate()[0])
    stop.touch()
    opens = json.loads(maker.communicate()[0])
    for each in (folder, other):
        shutil.rmtree(each)
    stop.unlink()
    starts = [began for began, _ended in opens]
    shares = {}
    for into in _INTO:
        first: dict[int, bool] = {}
        for began, ended in removals:
            at = bisect.bisect_right(starts, began) - 1
            if at >= 0 and opens[at][0] + into < began < opens[at][1]:
                first.setdefault(at, opens[at][1] <= ended + 1000)
        shares[into] = len(first), sum(first.values()) / max(1, len(first))
    return shares


#: In billionths of a second. An ``open()`` has its folder only once it has
#: read its path, which takes longer on one system than on another.
_INTO = (2000, 5000, 10000)
#: Fewer ``open()``s than this, of some 20,000, and the two processes did not
#: run side by side: the few are those that another program interrupted.
_ENOUGH_OPENS = 1000


def a_removal_waits_for_an_open(root: Path, tries: int = 5) -> None:
    """Tried again until it is seen: a computer busy with something else can
    hide it, and shows nothing that is not there."""
    what = "4. A removal in a folder waits for an open() under way there"
    wanted = (
        "95 % or more in the same folder, and far fewer in another. If both are alike, "
        "a file that a slow disk opens late can stay"
    )
    alike = 0
    seen = "the two processes never ran side by side; close what keeps the computer busy, "
    seen += "and run it again with --ends 1, which takes seconds"
    for _ in range(tries):
        here, beside = _waited(root, same=True), _waited(root, same=False)
        both = [
            (here[into][1], beside[into][1], here[into][0])
            for into in _INTO
            if min(here[into][0], beside[into][0]) >= _ENOUGH_OPENS
        ]
        if both:
            share, other, opens = max(both, key=lambda each: each[0] - each[1])
            seen = f"{share:.1%} did in the same folder, {other:.1%} in another ({opens} open()s)"
            if share >= 0.95 and share > other + 0.3:
                say(True, what, seen, wanted)
                return
            alike += share <= other + 0.3
        time.sleep(1)
    if alike > tries // 2:
        say(False, what, f"{seen}, and it was so in {alike} of {tries} tries", wanted)
    else:
        say(None, what, seen, wanted)


@contextlib.contextmanager
def _writer(folder: Path, python: str = sys.executable) -> Iterator[subprocess.Popen[bytes]]:
    """A process of eight threads that write and rename small files."""
    folder.mkdir()
    proc = subprocess.Popen(
        [python, "-I", "-c", rows._CHURN_THREADS, str(folder)], start_new_session=True
    )
    try:
        until = time.monotonic() + 60
        while len(os.listdir(folder)) < 100 and time.monotonic() < until:
            time.sleep(0.002)
        yield proc
    finally:
        if proc.poll() is None:
            proc.kill()
        proc.wait(60)


def how_late_a_file_appears(root: Path, stops: int) -> None:
    late = []
    for n in range(stops):
        folder = root / f"late-{n}"
        with _writer(folder) as proc:
            os.kill(proc.pid, signal.SIGSTOP)
            while client._state(proc.pid) not in (b"T", b"Z", b""):
                time.sleep(0.0002)
            stopped = time.monotonic()
            seen = set(host._partials(proc.pid, str(folder)))
            last = 0.0
            while time.monotonic() < stopped + 0.3:
                now = set(host._partials(proc.pid, str(folder)))
                if now - seen:
                    seen |= now
                    last = time.monotonic() - stopped
                time.sleep(0.0005)
            late.append(last)
        shutil.rmtree(folder)
    past = sum(each > HELD_S for each in late)
    what = "5. A stopped process gets no file later than 10 ms after the stop"
    seen = f"{past} of {stops} had one later, the latest {_ms(max(late))} after the stop"
    if _BUSY:
        say(True, what, seen, "any: a busy disk does this. Lines 7 to 9 say if wfpy removed them")
    elif 0 < past <= max(1, stops // 20):
        seen += "; if something else used the disk, run it again without it"
        say(None, what, seen, "none later while the disk is quiet")
    else:
        say(past == 0, what, seen, "none later while the disk is quiet")


def a_signal_to_a_dead_group() -> None:
    proc = subprocess.Popen(["sleep", "600"], start_new_session=True)
    proc.kill()
    until = time.monotonic() + 30
    while client._state(proc.pid) != b"Z" and time.monotonic() < until:
        time.sleep(0.001)
    try:
        os.killpg(proc.pid, signal.SIGSTOP)
        refused, read = "sent", "nothing to read"
    except OSError as exc:
        refused = errno.errorcode.get(exc.errno or 0, str(exc.errno))
        read = client._no_stop(proc.pid, exc)
    began = time.monotonic()
    client._end_group(proc.pid, "check", [])
    took = time.monotonic() - began
    proc.wait(30)
    mac = sys.platform == "darwin"
    say(
        (refused == "EPERM" and "no live process" in read if mac else refused == "sent")
        and took < client.GROUP_END_S,
        "6. A signal to a group whose processes are all dead",
        f"{refused} ({read}); wfpy ended that group in {_ms(took)}",
        "EPERM (no stop: the group holds no live process)" if mac else "sent, on Linux",
    )


# ── The count of the ends ───────────────────────────────────────────────


@contextlib.contextmanager
def _slowest_open(root: Path) -> Iterator[list[float]]:
    """How long an ``open()`` of a new file takes meanwhile, on the same disk."""
    took: list[float] = []
    over = threading.Event()
    folder = root / "sampled"
    folder.mkdir()

    def sample() -> None:
        n = 0
        while not over.wait(0.005):
            path = folder / str(n)
            began = time.monotonic()
            descriptor = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            took.append(time.monotonic() - began)
            os.close(descriptor)
            path.unlink()
            n += 1

    thread = threading.Thread(target=sample, daemon=True)
    thread.start()
    try:
        yield took
    finally:
        over.set()
        thread.join(60)


def _by_its_hosts_death(root: Path, n: int, python: str) -> tuple[Path, float]:
    """The time is from the start of both to the end of the download: it has
    ten seconds after its host's death, or this says it never ended."""
    folder = root / f"gone-{n}"
    folder.mkdir()
    began = time.monotonic()
    try:
        rows._end_a_download_by_its_hosts_death(python, folder, 8)
    except AssertionError:
        return folder, float("inf")
    return folder, time.monotonic() - began


def _by(end: Callable[[subprocess.Popen[bytes], str], None]) -> Callable[..., tuple[Path, float]]:
    def ended(root: Path, n: int, python: str) -> tuple[Path, float]:
        folder = root / f"ended-{n}"
        with _writer(folder, python) as proc:
            began = time.monotonic()
            end(proc, str(folder))
            took = time.monotonic() - began
        return folder, took

    return ended


def the_ends(root: Path, ends: int, python: str) -> None:
    ways: list[tuple[str, Callable[..., tuple[Path, float]], float]] = [
        ("7. The download's host is killed", _by_its_hosts_death, 10.0),
        (
            "8. The host stops its download",
            _by(lambda proc, folder: host._stop_download(proc, host.DOWNLOAD_END_S, folder)),
            host.DOWNLOAD_END_S,
        ),
        (
            "9. wfpy ends the host and its download",
            _by(lambda proc, folder: client._end_group(proc.pid, "check", [folder])),
            client.GROUP_END_S,
        ),
    ]
    with _slowest_open(root) as opens:
        for what, end, bound in ways:
            left, files, took, before = 0, 0, [], len(opens)
            for n in range(ends):
                folder, seconds = end(root, n, python)
                took.append(seconds)
                found = len(list(folder.glob("*.incomplete")))
                left, files = left + bool(found), files + found
                shutil.rmtree(folder)
            never = took.count(float("inf"))
            seen = f"{left} of {ends} ends left a partial file ({files} files); "
            seen += f"{never} did not end in time; " if never else ""
            seen += f"the middle one took {_ms(statistics.median(took))}, the longest "
            seen += _ms(max(took))
            # The removals wait for the disk, one after the other.
            held = [each for each in opens[before:] if each > HELD_S]
            in_time = max(took) < bound + sum(held)
            wanted = f"0 of {ends}, the longest under {bound} s and what the disk held (line 10)"
            right: bool | None = in_time and left <= max(1, ends // 50)
            if _BUSY:
                wanted += ". A disk that holds a file longer than that can leave a few"
            elif left and right:
                # wfpy's stated limit where something else keeps the disk busy.
                right = None if held else False
                seen += "; the disk held a file meanwhile: run it again" if held else ""
            say(right, what, seen, wanted)
    held = [each for each in opens if each > HELD_S]
    what = "10. The disk held an open() during these ends"
    seen = f"{len(held)} of {len(opens)} took more than 10 ms, the slowest {_ms(max(opens))}"
    if _BUSY:
        wanted = "at least a few did. If none did, lines 7 to 9 say nothing about a slow disk"
        say(True if len(held) >= 5 else None, what, seen, wanted)
    else:
        say(True, what, seen, "any: the disk was left as it is. --busy keeps it busy")


def _of_these_downloads(root: Path) -> list[str]:
    """The processes that name ``root`` on their command line, as each of
    these downloads and what ends one do: pid, parent, state, command."""
    listed = subprocess.run(
        ["ps", "-A", "-ww", "-o", "pid,ppid,stat,args"],
        capture_output=True, text=True, check=False,
    ).stdout.splitlines()[1:]  # fmt: skip
    # Without the dead ones that their parent has not read yet.
    return [
        " ".join(line.split())
        for line in listed
        if str(root) in line and not line.split()[2].startswith("Z")
    ]


def nothing_is_left(root: Path) -> None:
    # One that is there to be seen: a list that cannot show it shows nothing.
    there = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(600)", str(root)]
    )
    seen = any(line.startswith(f"{there.pid} ") for line in _of_these_downloads(root))
    there.kill()
    there.wait(30)
    until = time.monotonic() + 15
    while (left := _of_these_downloads(root)) and time.monotonic() < until:
        time.sleep(0.1)
    for line in left:
        print(f"{'':9}  left: {line[:200]}")
    say(
        not left if seen else None,
        "11. No process of these downloads is left, running or stopped",
        f"{len(left)} left" if seen else "ps does not show a process started to be seen",
        "0 left",
    )


@contextlib.contextmanager
def _a_busy_disk(root: Path) -> Iterator[None]:
    if not _BUSY:
        yield
        return
    folder = root / "busy"
    folder.mkdir()
    writers = [
        subprocess.Popen([sys.executable, "-I", "-c", _KEEPS_THE_DISK_BUSY, str(folder), str(n)])
        for n in range(4)
    ]
    try:
        time.sleep(3)
        yield
    finally:
        for writer in writers:
            writer.kill()
        for writer in writers:
            writer.wait(120)


_BUSY = False


def main() -> int:
    global _BUSY
    ap = argparse.ArgumentParser(description="How a download ends on this machine.")
    ap.add_argument("--python", default=sys.executable, help="the Python of a model host")
    ap.add_argument("--ends", type=int, default=240, help="how many downloads to end in each way")
    ap.add_argument("--busy", action="store_true", help="keep the disk busy meanwhile")
    args = ap.parse_args()
    _BUSY = args.busy
    if not client._open_files_readable():
        print("This system does not say which files another process has open: nothing to check.")
        return 1
    root = Path(os.path.realpath(tempfile.mkdtemp(prefix="wfpy-ends-")))
    print(f"{platform.platform()}, Python {platform.python_version()} ({sys.executable})")
    print(f"In {root}, {'with the disk kept busy' if _BUSY else 'the disk as it is'}\n", flush=True)
    try:
        a_process_sees_its_parents_end(args.python)
        a_child_ends_its_parent(args.python, root)
        a_removal_waits_for_an_open(root)
        with _a_busy_disk(root):
            how_late_a_file_appears(root, max(5, args.ends // 4))
            a_signal_to_a_dead_group()
            the_ends(root, args.ends, args.python)
        nothing_is_left(root)
    finally:
        shutil.rmtree(root, ignore_errors=True)
    print(f"\n{len(_WRONG)} wrong, {len(_NOT_SHOWN)} not shown")
    for mark, lines in (("wrong", _WRONG), ("not shown", _NOT_SHOWN)):
        for what in lines:
            print(f"  {mark}: {what}")
    return 1 if _WRONG else 0


if __name__ == "__main__":
    sys.exit(main())
