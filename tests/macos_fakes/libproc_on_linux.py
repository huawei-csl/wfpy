"""macOS's libproc, answered on Linux from ``/proc``: the three calls wfpy
makes (``_model_host._libproc``), with the structures macOS gives.

The structures are declared here field by field as xnu's
``bsd/sys/proc_info.h`` declares them (read from
https://github.com/apple-oss-distributions/xnu, main, 2026-12-22), as
``ctypes`` structures, so that ctypes lays them out as a C compiler does;
wfpy reads them by offsets of its own. A test that passes here holds
wfpy's offsets to the header's declarations. That the real calls answer as
these do (a size asked with no buffer, the bytes written as the result,
``vst_dev`` and ``vst_ino`` those of ``stat``) is a fact about macOS that
only a run there shows: the second Mac kit's ``probe_libproc.py`` checks it.

``proc_listpgrppids`` answers the number of processes (libproc.c divides
the bytes ``proc_listpids`` gives by ``sizeof(int)``); ``proc_pidinfo`` and
``proc_pidfdinfo`` the bytes written, 0 when the process or descriptor
cannot be read, and ``proc_pidinfo(PROC_PIDLISTFDS)`` with no buffer the
bytes a list would take.

A process dead and not reaped is answered as xnu answers it (seen on a Mac,
macOS 26.5.1, and in ``bsd/kern/proc_info.c``): ``PROC_PIDTBSDINFO`` with
the argument 0 refuses it (0, ESRCH), with any other gives ``SZOMB``; its
descriptors are not read; and ``proc_listpgrppids`` still lists it in its
group, as Linux's ``/proc`` does.
"""

from __future__ import annotations

import ctypes
import errno
import os
from pathlib import Path
from typing import Any

MAXCOMLEN = 16
MAXPATHLEN = 1024
PROC_PIDLISTFDS = 1
PROC_PIDTBSDINFO = 3
PROC_PIDFDVNODEPATHINFO = 2
PROX_FDTYPE_VNODE = 1
PROX_FDTYPE_SOCKET = 2
SRUN, SSLEEP, SSTOP, SZOMB = 2, 3, 4, 5


class proc_fdinfo(ctypes.Structure):  # noqa: N801 - the header's name
    _fields_ = [("proc_fd", ctypes.c_int32), ("proc_fdtype", ctypes.c_uint32)]


class proc_bsdinfo(ctypes.Structure):  # noqa: N801
    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * MAXCOMLEN),
        ("pbi_name", ctypes.c_char * (2 * MAXCOMLEN)),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


class proc_fileinfo(ctypes.Structure):  # noqa: N801
    _fields_ = [
        ("fi_openflags", ctypes.c_uint32),
        ("fi_status", ctypes.c_uint32),
        ("fi_offset", ctypes.c_int64),  # off_t
        ("fi_type", ctypes.c_int32),
        ("fi_guardflags", ctypes.c_uint32),
    ]


class vinfo_stat(ctypes.Structure):  # noqa: N801
    _fields_ = [
        ("vst_dev", ctypes.c_uint32),
        ("vst_mode", ctypes.c_uint16),
        ("vst_nlink", ctypes.c_uint16),
        ("vst_ino", ctypes.c_uint64),
        ("vst_uid", ctypes.c_uint32),
        ("vst_gid", ctypes.c_uint32),
        ("vst_atime", ctypes.c_int64),
        ("vst_atimensec", ctypes.c_int64),
        ("vst_mtime", ctypes.c_int64),
        ("vst_mtimensec", ctypes.c_int64),
        ("vst_ctime", ctypes.c_int64),
        ("vst_ctimensec", ctypes.c_int64),
        ("vst_birthtime", ctypes.c_int64),
        ("vst_birthtimensec", ctypes.c_int64),
        ("vst_size", ctypes.c_int64),  # off_t
        ("vst_blocks", ctypes.c_int64),
        ("vst_blksize", ctypes.c_int32),
        ("vst_flags", ctypes.c_uint32),
        ("vst_gen", ctypes.c_uint32),
        ("vst_rdev", ctypes.c_uint32),
        ("vst_qspare", ctypes.c_int64 * 2),
    ]


class fsid_t(ctypes.Structure):  # noqa: N801
    _fields_ = [("val", ctypes.c_int32 * 2)]


class vnode_info(ctypes.Structure):  # noqa: N801
    _fields_ = [
        ("vi_stat", vinfo_stat),
        ("vi_type", ctypes.c_int),
        ("vi_pad", ctypes.c_int),
        ("vi_fsid", fsid_t),
    ]


class vnode_info_path(ctypes.Structure):  # noqa: N801
    _fields_ = [("vip_vi", vnode_info), ("vip_path", ctypes.c_char * MAXPATHLEN)]


class vnode_fdinfowithpath(ctypes.Structure):  # noqa: N801
    _fields_ = [("pfi", proc_fileinfo), ("pvip", vnode_info_path)]


def _write(buffer: Any, data: bytes, size: int) -> int:
    n = min(len(data), size)
    ctypes.memmove(buffer, data, n)
    return n


def _stat_fields(pid: int) -> list[bytes] | None:
    try:
        return Path(f"/proc/{pid}/stat").read_bytes().rpartition(b")")[2].split()
    except OSError:
        return None


class _Call:
    """A function of the library: callable, and with the ``argtypes`` and
    ``restype`` that wfpy sets on it."""

    def __init__(self, function: Any) -> None:
        self.function = function
        self.argtypes: Any = None
        self.restype: Any = None

    def __call__(self, *args: Any) -> int:
        answer = int(self.function(*args))
        log = os.environ.get("WFPY_FAKE_LIBPROC_LOG")
        if log:
            # Which process asked what, for a check that a process took these ways.
            with open(log, "a", encoding="utf-8") as fp:
                fp.write(f"{os.getpid()} {self.function.__name__} {args[:3]!r} -> {answer}\n")
        return answer


class LibprocOnLinux:
    """libproc's calls, answered from Linux's ``/proc``. ``as_dev`` turns a
    Linux device number into the 32 bits ``vst_dev`` holds (a test can give
    one past 2**31, as macOS's can be). ``calls`` records each call, and a
    file that ``WFPY_FAKE_LIBPROC_LOG`` names each call of every process.

    ``unlisted[pid] = n``: the next ``n`` lists of process ``pid``'s
    descriptors leave out its newest (the highest), as macOS lists a process
    it already says is stopped while a thread of it still finishes an
    ``open()`` (xnu's ``psignal_internal`` sets ``SSTOP``, then suspends the
    task, which waits only for the threads on a CPU)."""

    def __init__(self, as_dev: Any = None) -> None:
        self.as_dev = as_dev or (lambda dev: dev & 0xFFFFFFFF)
        self.calls: list[tuple[str, int]] = []
        self.unlisted: dict[int, int] = {}
        self.proc_pidinfo = _Call(self._pidinfo)
        self.proc_pidfdinfo = _Call(self._pidfdinfo)
        self.proc_listpgrppids = _Call(self._listpgrppids)
        self.proc_listallpids = _Call(self._listallpids)

    def _fds(self, pid: int) -> list[tuple[int, int]]:
        found = []
        for name in os.listdir(f"/proc/{pid}/fd"):
            try:
                target = os.readlink(f"/proc/{pid}/fd/{name}")
            except OSError:
                continue
            kind = PROX_FDTYPE_VNODE if target.startswith("/") else PROX_FDTYPE_SOCKET
            found.append((int(name), kind))
        return found

    def _pidinfo(self, pid: int, flavor: int, arg: int, buffer: Any, size: int) -> int:
        self.calls.append(("proc_pidinfo", flavor))
        if flavor == PROC_PIDLISTFDS:
            try:
                fds = self._fds(pid)
            except OSError:
                return 0
            if buffer is None:
                return (len(fds) + 20) * ctypes.sizeof(proc_fdinfo)
            if self.unlisted.get(pid, 0) > 0 and fds:
                self.unlisted[pid] -= 1
                newest = max(fd for fd, _kind in fds)
                fds = [(fd, kind) for fd, kind in fds if fd != newest]
            items = (proc_fdinfo * len(fds))(*fds)
            return _write(buffer, bytes(items), size)
        if flavor == PROC_PIDTBSDINFO:
            fields = _stat_fields(pid)
            if not fields or fields[0] in (b"X",):
                ctypes.set_errno(errno.ESRCH)
                return 0
            state = fields[0]
            if state == b"Z" and not arg:
                # xnu finds a process dead and not reaped only when asked to
                # (the argument not 0, proc_find_zombref); otherwise ESRCH.
                ctypes.set_errno(errno.ESRCH)
                return 0
            status = {b"T": SSTOP, b"t": SSTOP, b"Z": SZOMB, b"R": SRUN}.get(state, SSLEEP)
            try:
                comm = Path(f"/proc/{pid}/comm").read_bytes().strip()[: MAXCOMLEN - 1]
            except OSError:
                comm = b""
            info = proc_bsdinfo(
                pbi_status=status,
                pbi_pid=pid,
                pbi_ppid=int(fields[1]),
                pbi_pgid=int(fields[2]),
                pbi_comm=comm,
            )
            if size < ctypes.sizeof(info):
                return 0
            return _write(buffer, bytes(info), size)
        return 0

    def _pidfdinfo(self, pid: int, fd: int, flavor: int, buffer: Any, size: int) -> int:
        self.calls.append(("proc_pidfdinfo", flavor))
        if flavor != PROC_PIDFDVNODEPATHINFO or size < ctypes.sizeof(vnode_fdinfowithpath):
            return 0
        try:
            target = os.readlink(f"/proc/{pid}/fd/{fd}")
            held = os.stat(f"/proc/{pid}/fd/{fd}")
        except OSError:
            return 0
        if not target.startswith("/"):
            return 0
        info = vnode_fdinfowithpath()
        info.pvip.vip_vi.vi_stat.vst_dev = self.as_dev(held.st_dev)
        info.pvip.vip_vi.vi_stat.vst_ino = held.st_ino
        info.pvip.vip_vi.vi_stat.vst_size = held.st_size
        info.pvip.vip_path = os.fsencode(target)[: MAXPATHLEN - 1]
        return _write(buffer, bytes(info), size)

    def _listallpids(self, buffer: Any, size: int) -> int:
        self.calls.append(("proc_listallpids", 0))
        found = [int(name) for name in os.listdir("/proc") if name.isdigit()]
        items = (ctypes.c_int * len(found))(*found)
        return _write(buffer, bytes(items), size) // ctypes.sizeof(ctypes.c_int)

    def _listpgrppids(self, group: int, buffer: Any, size: int) -> int:
        self.calls.append(("proc_listpgrppids", group))
        found = []
        for entry in Path("/proc").iterdir():
            if not entry.name.isdigit():
                continue
            fields = _stat_fields(int(entry.name))
            if fields and len(fields) > 2 and fields[2] == str(group).encode():
                found.append(int(entry.name))
        items = (ctypes.c_int * len(found))(*found)
        return _write(buffer, bytes(items), size) // ctypes.sizeof(ctypes.c_int)


def on_this_python(monkeypatch: Any, host_program: Any, client: Any, libproc: Any) -> None:
    """Have ``host_program`` and ``client`` take their macOS ways in this
    process, on ``libproc``."""
    monkeypatch.setattr(host_program, "_DARWIN", True)
    monkeypatch.setattr(host_program, "_LIBPROC", [libproc])
    monkeypatch.setattr(client, "_DARWIN", True)
