"""What the model host and its client do on macOS, run on Linux.

macOS has no ``/proc``: a process's open files, its state and its process
group are read from libproc (``_model_host._darwin_open_files``,
``_darwin_state``, ``_darwin_group_members``), and ``os.waitid`` answers a
call for exited children with a stopped child too. Here these are answered
from Linux's ``/proc`` as macOS answers them (``tests/macos_fakes``: the
structures as xnu's ``sys/proc_info.h`` declares them, a ``waitid`` that
reports a stop). That the real calls answer so is for a run on a Mac to
show: the second Mac kit's probes check each fact these tests assume.
"""

from __future__ import annotations

import contextlib
import ctypes
import errno
import os
import signal
import subprocess
import sys
import threading
import time
import types
from pathlib import Path
from typing import Any, Iterator

import pytest

from wfpy import _model_host as host_program
from wfpy import _model_host_client as client
from wfpy._model_host_client import HostSpec, ModelHost

FAKES = Path(__file__).resolve().parent / "macos_fakes"
sys.path.insert(0, str(FAKES))
import libproc_on_linux as fake  # noqa: E402
import macos_on_linux  # noqa: E402

sys.path.remove(str(FAKES))

_LINUX = sys.platform.startswith("linux") and Path("/proc/self/fd").is_dir()
pytestmark = pytest.mark.skipif(not _LINUX, reason="macOS's calls are answered from Linux's /proc")

#: A process that holds open the files it is given, and says so.
_HOLDER = """
import sys, time
held = [open(path, "rb") for path in sys.argv[1:]]
print("held", flush=True)
time.sleep(120)
"""


@pytest.mark.parametrize("module", ["wfpy.cli", "wfpy.sidecar"])
def test_wfpy_is_imported_where_python_cannot_say_how_it_was_built(module: str) -> None:
    """The stand-in's Python has no file of macOS's build settings, so a module
    that reads them as it is imported (``sysconfig``, by ``zoneinfo`` too) ends
    every wfpy process of these tests with nothing said."""
    env = {**os.environ, "WFPY_EMULATE_MACOS": "1"}
    env["PYTHONPATH"] = os.pathsep.join([str(Path(client.__file__).parents[1]), str(FAKES)])
    code = f"import macos_on_linux, sys, {module}; print(sys.platform)"
    done = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    assert (done.stdout, done.returncode) == ("darwin\n", 0), done.stderr


@pytest.fixture
def libproc(monkeypatch: pytest.MonkeyPatch) -> fake.LibprocOnLinux:
    """The host's and the client's macOS ways, on a libproc answered from
    /proc."""
    lib = fake.LibprocOnLinux()
    fake.on_this_python(monkeypatch, host_program, client, lib)
    return lib


@contextlib.contextmanager
def _holding(*paths: Path) -> Iterator[subprocess.Popen[bytes]]:
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", _HOLDER, *map(str, paths)],
        stdout=subprocess.PIPE,
        start_new_session=True,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline() == b"held\n"
        yield proc
    finally:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)
        if proc.stdout is not None:
            proc.stdout.close()


def _cache(tmp_path: Path) -> tuple[Path, Path]:
    cache = tmp_path / "hub"
    blobs = cache / "models--org--vega" / "blobs"
    blobs.mkdir(parents=True)
    partial = blobs / "a1b2.c3d4.incomplete"
    partial.write_bytes(b"part")
    return cache, partial


# ── os.waitid: a stopped child is not an exit ────────────────────────────


def _info(code: int, status: int) -> Any:
    return types.SimpleNamespace(si_code=code, si_status=status, si_pid=1)


@pytest.mark.parametrize(
    ("code", "status", "exit"),
    [
        ("CLD_EXITED", 0, 0),
        ("CLD_EXITED", 3, 3),
        ("CLD_KILLED", 9, -9),
        ("CLD_DUMPED", 6, -6),
        # macOS's SIGSTOP is 17, Linux's 19: either is a stop, not an exit.
        ("CLD_STOPPED", 17, None),
        ("CLD_STOPPED", 19, None),
        ("CLD_CONTINUED", 18, None),
        ("CLD_TRAPPED", 5, None),
    ],
)
def test_only_an_exit_a_kill_or_a_dump_ends_a_host(
    code: str, status: int, exit: int | None
) -> None:
    assert client._exit_status(_info(getattr(os, code), status)) == exit
    assert client._exit_status(None) is None


@pytest.mark.skipif(not hasattr(os, "waitid"), reason="os.waitid")
def test_a_stopped_host_is_not_taken_for_dead_when_waitid_reports_the_stop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The call wfpy makes, answered as macOS 26.5.1 answered it for the
    first Mac run: a stopped child as ``CLD_STOPPED``. The host runs again
    after SIGCONT, and its exit is read once it exits."""
    monkeypatch.setattr(os, "waitid", macos_on_linux.waitid_as_on_macos(os.waitid))
    host = ModelHost(HostSpec(name="stopped", python=sys.executable))
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", "import sys; sys.stdin.read(); sys.exit(7)"],
        stdin=subprocess.PIPE,
    )
    host._proc = proc
    try:
        os.kill(proc.pid, signal.SIGSTOP)
        deadline = time.monotonic() + 30
        info = None
        while info is None and time.monotonic() < deadline:
            info = os.waitid(os.P_PID, proc.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            time.sleep(0.01)
        # The call answers for the stopped child, as macOS's does.
        assert info is not None and info.si_code == os.CLD_STOPPED
        assert info.si_status == signal.SIGSTOP
        assert host._status() is None and not host._exited()
        os.kill(proc.pid, signal.SIGCONT)
        assert proc.stdin is not None
        proc.stdin.close()
        assert host._wait_exit(30)
        assert host._status() == 7
        # Not reaped by the reads: the group may still be signalled.
        assert proc.returncode is None
    finally:
        with contextlib.suppress(OSError):
            os.kill(proc.pid, signal.SIGKILL)
        proc.wait(timeout=30)


# ── libproc: the structures, by the header's declarations ───────────────


def test_the_offsets_wfpy_reads_are_those_of_the_headers_structures() -> None:
    """``fake`` declares each structure field by field as xnu's
    ``sys/proc_info.h`` does; ctypes lays them out as the C compiler does."""
    assert ctypes.sizeof(fake.proc_fdinfo) == host_program._PROC_FDINFO.size == 8
    assert ctypes.sizeof(fake.proc_bsdinfo) == host_program._PROC_BSDINFO_SIZE == 136
    assert fake.proc_bsdinfo.pbi_status.offset == host_program._PBI_STATUS_AT
    assert fake.proc_bsdinfo.pbi_ppid.offset == host_program._PBI_PPID_AT
    with_path = fake.vnode_fdinfowithpath
    assert ctypes.sizeof(with_path) == host_program._VNODE_FDINFOWITHPATH_SIZE == 1200
    stat_at = with_path.pvip.offset + fake.vnode_info_path.vip_vi.offset
    stat_at += fake.vnode_info.vi_stat.offset
    assert stat_at + fake.vinfo_stat.vst_dev.offset == host_program._VST_DEV_AT
    assert stat_at + fake.vinfo_stat.vst_ino.offset == host_program._VST_INO_AT
    path_at = with_path.pvip.offset + fake.vnode_info_path.vip_path.offset
    assert path_at == host_program._VIP_PATH_AT
    assert fake.vnode_info_path.vip_path.size == host_program._MAXPATHLEN
    assert (host_program._SSTOP, host_program._SZOMB) == (fake.SSTOP, fake.SZOMB)


def test_libproc_says_the_files_a_process_holds(
    tmp_path: Path, libproc: fake.LibprocOnLinux
) -> None:
    _cache_root, partial = _cache(tmp_path)
    other = tmp_path / "notes.txt"
    other.write_text("a user's file")
    with _holding(partial, other) as proc:
        files = host_program._darwin_open_files(proc.pid)
    assert files is not None
    by_path = {path: (device, inode) for _fd, path, device, inode in files}
    for path in (partial, other):
        held = os.stat(path)
        assert by_path[str(path)] == (held.st_dev, held.st_ino)
    # The list's size was asked first, with no buffer.
    assert libproc.calls[0] == ("proc_pidinfo", fake.PROC_PIDLISTFDS)


def test_libproc_says_a_process_is_stopped_dead_or_gone(libproc: fake.LibprocOnLinux) -> None:
    proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        assert host_program._darwin_state(proc.pid) == b"R"
        os.kill(proc.pid, signal.SIGSTOP)
        host_program._wait_stopped(proc.pid, 30)
        assert host_program._darwin_state(proc.pid) == b"T"
        assert client._state(proc.pid) == b"T"
        os.kill(proc.pid, signal.SIGKILL)
        deadline = time.monotonic() + 30
        while host_program._darwin_state(proc.pid) != b"Z" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert host_program._darwin_state(proc.pid) == b"Z"
    finally:
        with contextlib.suppress(OSError):
            proc.kill()
        proc.wait(timeout=30)
    assert host_program._darwin_state(proc.pid) == b""
    assert host_program._darwin_open_files(proc.pid) is None


def test_libproc_lists_a_process_group(libproc: fake.LibprocOnLinux) -> None:
    with _holding() as proc:
        assert client._group_members(proc.pid) == [proc.pid]


@contextlib.contextmanager
def _dead_not_reaped() -> Iterator[int]:
    """A child, the leader of a group of its own, killed and not yet
    reaped: Linux's ``/proc`` says ``Z``."""
    proc = subprocess.Popen(
        [sys.executable, "-I", "-c", "import time; time.sleep(60)"], start_new_session=True
    )
    try:
        proc.send_signal(signal.SIGKILL)
        deadline = time.monotonic() + 30
        while (fake._stat_fields(proc.pid) or [b""])[0] != b"Z":
            assert time.monotonic() < deadline, "the killed child never read as Z"
            time.sleep(0.01)
        yield proc.pid
    finally:
        proc.wait(timeout=30)


def test_a_process_dead_and_not_reaped_is_read_as_such(libproc: fake.LibprocOnLinux) -> None:
    """macOS's libproc finds a process dead and not reaped only when asked
    to: ``proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, ...)`` answers 0 and ESRCH,
    the argument 1 answers ``SZOMB`` (seen on a Mac, macOS 26.5.1; xnu's
    ``proc_info.c``, ``findzomb``), and ``proc_listpgrppids`` still lists it.
    wfpy asks with 1, and reads ``Z`` where Linux's ``/proc`` says ``Z``;
    with 0 it read such a process as gone."""
    with _dead_not_reaped() as pid:
        info = ctypes.create_string_buffer(ctypes.sizeof(fake.proc_bsdinfo))
        ctypes.set_errno(0)
        assert libproc.proc_pidinfo(pid, fake.PROC_PIDTBSDINFO, 0, info, len(info)) == 0
        assert ctypes.get_errno() == errno.ESRCH
        assert libproc.proc_pidinfo(pid, fake.PROC_PIDTBSDINFO, 1, info, len(info)) == len(info)
        assert fake.proc_bsdinfo.from_buffer_copy(info.raw).pbi_status == fake.SZOMB
        assert host_program._darwin_state(pid) == b"Z"
        assert client._state(pid) == b"Z"
        assert client._group_members(pid) == [pid]
        # Its descriptors are not read: it has none.
        assert host_program._darwin_open_files(pid) is None


def _traced(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Path:
    trace = tmp_path / "trace.log"
    monkeypatch.setattr(client, "_GROUP_END_TRACE", str(trace))
    return trace


def test_a_stop_refused_for_a_group_with_no_live_process_is_said_as_such(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, libproc: fake.LibprocOnLinux
) -> None:
    """macOS refuses a signal (EPERM) to a group whose only process is dead
    and not reaped, where Linux sends it (seen on a Mac): the trace says the
    group holds no live process, not that a stop failed."""
    trace = _traced(monkeypatch, tmp_path)
    killpg = os.killpg

    def as_macos(group: int, sig: int) -> None:
        if sig == signal.SIGSTOP:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(group, sig)

    monkeypatch.setattr(client.os, "killpg", as_macos)
    with _dead_not_reaped() as pid:
        client._end_group(pid, "vega", [str(tmp_path)])
    said = trace.read_text()
    assert f"group {pid}: no stop: the group holds no live process ({pid} Z)" in said
    assert "Operation not permitted" not in said


def test_a_stop_refused_where_a_process_lives_is_said_as_it_came(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, libproc: fake.LibprocOnLinux
) -> None:
    trace = _traced(monkeypatch, tmp_path)
    killpg = os.killpg

    def refused(group: int, sig: int) -> None:
        if sig == signal.SIGSTOP:
            raise PermissionError(errno.EPERM, "Operation not permitted")
        killpg(group, sig)

    monkeypatch.setattr(client.os, "killpg", refused)
    with _holding() as proc:
        client._end_group(proc.pid, "vega", [str(tmp_path)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    said = trace.read_text()
    assert f"group {proc.pid}: no stop ([Errno 1] Operation not permitted)" in said
    assert "no live process" not in said


@pytest.mark.parametrize("darwin", [True, False], ids=["macos", "linux"])
def test_a_partial_file_held_on_two_descriptors_is_removed_and_said_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, darwin: bool
) -> None:
    if darwin:
        fake.on_this_python(monkeypatch, host_program, client, fake.LibprocOnLinux())
    trace = _traced(monkeypatch, tmp_path)
    cache, partial = _cache(tmp_path)
    with _holding(partial, partial) as proc:
        client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert not partial.exists()
    unlinks = [line for line in trace.read_text().splitlines() if " unlink " in line]
    assert len(unlinks) == 1 and unlinks[0].endswith(f"unlink {partial}: removed")


def test_a_device_past_two_to_the_31_is_read_as_os_stat_gives_it() -> None:
    """``vst_dev`` is a uint32_t, macOS's ``dev_t`` an int32_t, which
    ``os.stat`` gives signed: a device number with its top bit set (APFS
    volumes have them) is read as the negative number ``os.stat`` says."""
    assert host_program._signed_dev(0xFFFFFFFF) == -1
    assert host_program._signed_dev(0x80000001) == -(2**31) + 1
    assert host_program._signed_dev(0x7FFFFFFF) == 2**31 - 1
    assert host_program._signed_dev(16777232) == 16777232


# ── The rule: in the host's cache, and the same file ────────────────────


@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_a_partial_file_whose_device_libproc_gives_otherwise_is_left_alone(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """If libproc's device number were not the one ``os.stat`` gives (an
    assumption about macOS proven false), no path would name the file read:
    nothing is removed."""
    lib = fake.LibprocOnLinux(as_dev=lambda dev: (dev + 1) & 0xFFFFFFFF)
    fake.on_this_python(monkeypatch, host_program, client, lib)
    cache, partial = _cache(tmp_path)
    with _holding(partial) as proc:
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
    assert partial.exists()


@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_the_rule_holds_on_macos(tmp_path: Path, libproc: fake.LibprocOnLinux, by: str) -> None:
    """A partial file of the cache goes; a link in the cache to a user's
    file, and a user's file outside the cache, stay."""
    cache, partial = _cache(tmp_path)
    thesis = tmp_path / "my notes" / "thesis.incomplete"
    thesis.parent.mkdir()
    thesis.write_text("a user's file")
    link = partial.with_name("e5f6.a7b8.incomplete")
    link.symlink_to(thesis)
    outside = tmp_path / "elsewhere" / "draft.incomplete"
    outside.parent.mkdir()
    outside.write_text("a user's file")
    with _holding(partial, link, outside) as proc:
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert not partial.exists()
    assert thesis.read_text() == "a user's file" and link.is_symlink()
    assert outside.read_text() == "a user's file"


@pytest.mark.parametrize("lists", [1, 2], ids=["at-the-first-read", "past-two-that-agree"])
@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_a_file_whose_open_ends_after_macos_says_stopped_is_removed(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    libproc: fake.LibprocOnLinux,
    by: str,
    lists: int,
) -> None:
    """macOS says a process is stopped (``SSTOP``) as soon as it is sent
    SIGSTOP, while a thread of it that was in the kernel still finishes its
    system call: an ``open()`` then gives it a descriptor after a read that
    took the state at its word, and the file stays once the process is
    killed (a Mac saw it in 2 of about 1,220 stops). Here the first list of
    the process's descriptors after the stop leaves out its newest; the
    files are read until two reads agree, and both go. So they do where the
    first two lists leave it out, as they agree when the disk holds the
    ``open()`` longer than the time between them: the files are read again
    once the first has been removed."""
    cache, partial = _cache(tmp_path)
    newest = partial.with_name("e5f6.a7b8.incomplete")
    newest.write_bytes(b"part")
    real_kill, real_killpg = os.kill, os.killpg

    def stopping(signal_it: Any) -> Any:
        def send(pid: int, sig: int) -> None:
            if sig == signal.SIGSTOP:
                libproc.unlisted[pid] = lists
            signal_it(pid, sig)

        return send

    monkeypatch.setattr(os, "kill", stopping(real_kill))
    monkeypatch.setattr(os, "killpg", stopping(real_killpg))
    with _holding(partial, newest) as proc:
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert libproc.unlisted == {proc.pid: 0}, "the stop was not sent through os.kill or killpg"
    assert not partial.exists() and not newest.exists()


def test_a_removal_that_the_disk_holds_does_not_hold_the_kill_of_a_group(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, libproc: fake.LibprocOnLinux
) -> None:
    """The removal before the last read is made while the group is stopped,
    and waits for the disk. A wfpy that ends at its stop's deadline would
    leave the group stopped for good if the kill waited too: the kill comes
    by the group's deadline, and the file goes once the disk answers."""
    cache, partial = _cache(tmp_path)
    answers = threading.Event()
    unlink, held = client._unlink_partial, []

    def waits(path: str, device: int, inode: int) -> str:
        if not held:
            held.append(threading.get_ident())
            answers.wait(60)
        elif len(held) == 1:
            held.append(threading.get_ident())
            assert killed(), "the group is killed before another removal is made"
        return unlink(path, device, inode)

    def killed() -> bool:
        return proc.wait(timeout=30) == -signal.SIGKILL

    monkeypatch.setattr(client, "_unlink_partial", waits)
    with _holding(partial) as proc:
        began = time.monotonic()
        try:
            client._end_group(proc.pid, "vega", [str(cache)], by=began + 1.5)
            took = time.monotonic() - began
        finally:
            answers.set()
    assert took < 30 and held[1:] == [threading.get_ident()] != held[:1]
    assert not partial.exists()


class _Overlong(fake.LibprocOnLinux):
    """A libproc that answers ``answered(n)`` where it wrote ``n`` bytes:
    of the list of descriptors (``proc_pidinfo``) or of a descriptor's
    vnode and path (``proc_pidfdinfo``)."""

    def __init__(self, call: str, answered: Any) -> None:
        super().__init__()
        self.answered = answered
        if call == "proc_pidinfo":
            listing = self._pidinfo

            def pidinfo(pid: int, flavor: int, arg: int, buffer: Any, size: int) -> int:
                n = listing(pid, flavor, arg, buffer, size)
                listed = flavor == fake.PROC_PIDLISTFDS and buffer is not None
                return int(self.answered(n)) if listed and n > 0 else n

            self.proc_pidinfo = fake._Call(pidinfo)
        else:
            vnode = self._pidfdinfo

            def pidfdinfo(pid: int, fd: int, flavor: int, buffer: Any, size: int) -> int:
                n = vnode(pid, fd, flavor, buffer, size)
                return int(self.answered(n)) if n > 0 else n

            self.proc_pidfdinfo = fake._Call(pidfdinfo)


@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_a_list_of_descriptors_longer_than_its_buffer_is_not_read_and_the_download_dies(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """``proc_pidinfo`` saying it wrote more than the buffer holds: the
    review found ``struct.error`` raised from the host's stop of a download,
    which then left the download stopped and alive. Now such a list is not
    read (``_darwin_open_files`` answers None), and the host kills the
    download whatever its read raised (the ``finally`` of ``_stop_download``)."""
    lib = _Overlong("proc_pidinfo", lambda n: n + 4096)
    fake.on_this_python(monkeypatch, host_program, client, lib)
    cache, partial = _cache(tmp_path)
    with _holding(partial) as proc:
        assert host_program._darwin_open_files(proc.pid) is None
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert partial.exists()


def test_a_download_is_killed_whatever_the_read_of_its_files_raises(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Any exception between the stop and the kill: the kill comes first."""

    def broken(pid: int, cache: str, files: Any = None) -> list[tuple[str, int, int]]:
        raise RuntimeError("a read that failed")

    monkeypatch.setattr(host_program, "_partials", broken)
    cache, partial = _cache(tmp_path)
    with _holding(partial) as proc:
        with pytest.raises(RuntimeError, match="a read that failed"):
            host_program._stop_download(proc, 5.0, str(cache))
        assert proc.wait(timeout=30) == -signal.SIGKILL


@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_a_vnode_answer_of_another_size_than_1200_bytes_is_not_read(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """``proc_pidfdinfo`` answering 1216 bytes for a ``vnode_fdinfowithpath``
    of 1200. Without the check that the answer is exactly the structure's
    size, an answer of any size would be read at the header's offsets: a
    libproc whose structure grew or moved would give a path, a device and an
    inode read from the wrong places, and a file could be removed by them."""
    lib = _Overlong("proc_pidfdinfo", lambda n: n + 16)
    fake.on_this_python(monkeypatch, host_program, client, lib)
    cache, partial = _cache(tmp_path)
    with _holding(partial) as proc:
        assert host_program._darwin_open_files(proc.pid) == []
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert partial.exists()


@pytest.mark.parametrize("system", ["linux", "macos"])
@pytest.mark.parametrize("by", ["host", "wfpy"])
def test_a_held_file_of_the_cache_that_is_no_partial_file_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str, system: str
) -> None:
    """A download holds a whole file of the cache too (a blob it reads, a
    lock). Only a name ending ``.incomplete`` is a partial file. Without that
    test in the host's ``_partials`` or the client's ``_open_partials``
    (each has one for ``/proc`` and one for libproc), every file the
    download held in the cache would be removed: a model's finished blob,
    which the next run would then download again, or a lock another process
    relies on."""
    if system == "macos":
        fake.on_this_python(monkeypatch, host_program, client, fake.LibprocOnLinux())
    cache, partial = _cache(tmp_path)
    blob = partial.with_name("f00d")
    blob.write_bytes(b"a whole blob")
    lock = cache / ".locks" / "models--org--vega" / "f00d.lock"
    lock.parent.mkdir(parents=True)
    lock.write_bytes(b"")
    with _holding(partial, blob, lock) as proc:
        if by == "host":
            host_program._stop_download(proc, 5.0, str(cache))
        else:
            client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert not partial.exists()
    assert blob.read_bytes() == b"a whole blob" and lock.exists()


def test_a_download_removes_its_own_partial_files_through_libproc(
    tmp_path: Path, libproc: fake.LibprocOnLinux
) -> None:
    """The download's own removal, when its host is gone, reads its own
    descriptors (``_partials`` of its own pid)."""
    cache, partial = _cache(tmp_path)
    with partial.open("rb"):
        found = host_program._partials(os.getpid(), str(cache))
        held = os.stat(partial)
        assert found == [(str(partial), held.st_dev, held.st_ino)]
        host_program._remove(found)
    assert not partial.exists()


@pytest.mark.parametrize("system", ["linux", "macos"])
def test_an_unfinished_file_that_a_process_holds_is_not_what_a_download_left(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, system: str
) -> None:
    """Of the files an ended download said it opened, those that go are the
    unfinished ones of its place that nobody has open."""
    if system == "macos":
        fake.on_this_python(monkeypatch, host_program, client, fake.LibprocOnLinux())
    began = time.time()
    files = [tmp_path / name for name in ("a.part", "b.part", "whole.bin")]
    for file in files:
        file.write_bytes(b"p")
    (tmp_path / "link.part").symlink_to(files[2])
    said = [str(file) for file in [*files, tmp_path / "link.part", tmp_path / "gone.part"]]
    places = [host_program.PartialFiles(str(tmp_path), "*.part")]
    with _holding(files[1]):
        left = host_program._opened_partials(said, places)
        assert [path for path, *_ in left] == [str(files[0])]
        left_said = {"left": [str(files[0])], "leftCount": 1}
        assert host_program._left_by_a_download(places, began) == left_said


#: What a host does last (``group``), or a download whose host is gone: a
#: program it started, with an unfinished file, is ended.
_LEADER = """
import importlib.util, os, subprocess, sys, time
host_file, fakes, folder, system, whose = sys.argv[1:]
if system == "macos":
    sys.path.insert(0, fakes)
    import macos_on_linux
    macos_on_linux.install()
spec = importlib.util.spec_from_file_location("host", host_file)
host = sys.modules["host"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(host)
assert host._DARWIN == (system == "macos")
group = whose == "group"
with open(folder + "/a.part", "wb") as held:
    program = subprocess.Popen(["sleep", "600"], stdout=held, start_new_session=not group)
print(program.pid, flush=True)
host._PLACES.add(host.PartialFiles(folder, "*.part"))
if group:
    host._end_the_group()
else:
    by = time.monotonic() + 30
    host._end_programs(lambda: host._started_by(os.getpid()), host._PLACES, by)
print(program.wait(30), flush=True)
"""


@pytest.mark.parametrize("whose", ["group", "own"])
@pytest.mark.parametrize("system", ["linux", "macos"])
def test_a_program_an_engine_started_ends_with_its_file(
    tmp_path: Path, system: str, whose: str
) -> None:
    argv = [host_program.__file__, str(FAKES), str(tmp_path), system, whose]
    done = subprocess.run(
        [sys.executable, "-I", "-c", _LEADER, *argv],
        start_new_session=True, capture_output=True, text=True, timeout=60,
    )  # fmt: skip
    assert done.returncode == 0, done.stderr
    program, status = map(int, done.stdout.split())
    assert status == -signal.SIGKILL and not Path(f"/proc/{program}").exists()
    assert not (tmp_path / "a.part").exists()


def test_without_libproc_nothing_is_read_and_the_group_is_killed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A macOS whose libproc cannot be loaded: no file is read or removed,
    no download is stopped, and the group is killed at once."""
    monkeypatch.setattr(host_program, "_DARWIN", True)
    monkeypatch.setattr(host_program, "_LIBPROC", [None])
    monkeypatch.setattr(client, "_DARWIN", True)
    cache, partial = _cache(tmp_path)
    assert not client._open_files_readable()
    with _holding(partial) as proc:
        assert not host_program._continued_at_the_hosts_end(proc.pid)
        assert host_program._partials(proc.pid, str(cache)) == []
        client._end_group(proc.pid, "vega", [str(cache)])
        assert proc.wait(timeout=30) == -signal.SIGKILL
    assert partial.exists()


def test_libproc_is_loaded_only_on_macos(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(host_program, "_LIBPROC", [])
    assert host_program._libproc() is None
    assert host_program._LIBPROC == [None]


def test_on_macos_every_download_is_stopped_before_its_files_are_read(
    libproc: fake.LibprocOnLinux,
) -> None:
    """No process can ask macOS to be continued when its parent ends, so the
    host cannot tell a download that asked: it stops every one. A host
    killed outright between that stop and its kill leaves the download
    stopped (the proposal states the limit)."""
    proc = subprocess.Popen([sys.executable, "-I", "-c", "import time; time.sleep(60)"])
    try:
        assert host_program._continued_at_the_hosts_end(proc.pid)
    finally:
        proc.kill()
        proc.wait(timeout=30)
