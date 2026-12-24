"""A run's output when nobody reads it any more.

An IDE that closes its window, a `wfpy run x.py | head -1` whose `head` has
had its line: the pipe that `wfpy run` writes its stdout or stderr to has no
reader. Every write to it then fails (`BrokenPipeError`), and a print inside
a firing failed the firing: the firing was lost, a Ctrl-C's stop was no
longer the stop asked, no trace was written, and the interpreter's own flush
at exit ended the process with status 120.

Two parts, one for each side of the line between wfpy and the program
around it:

- `say`, the `print` of wfpy's own lines, everywhere a run prints: a line
  that cannot be written is lost, never the firing it was written in. It is
  all a library caller of `run()` gets: wfpy does not replace the streams of
  a process that is not its own.
- `keep_the_streams`, for `wfpy run` alone (the process is the run): the
  first write that finds its reader gone points the stream's descriptor at
  the null device, so that this write and every later one succeed, a task's
  own prints, the bytes the stream still holds and the interpreter's flush
  at exit included, and a child started after it inherits the null device.
"""

from __future__ import annotations

import errno
import os
import sys
from typing import Any

#: The errors of a write that say its reader is gone: a pipe or a socket
#: closed at the other end (EPIPE, ECONNRESET), a terminal hung up (EIO,
#: ENXIO). A full disk, a closed or bad descriptor are not: they are faults
#: of the program, said as they come.
READER_GONE = frozenset({errno.EPIPE, errno.ECONNRESET, errno.EIO, errno.ENXIO})


def reader_gone(exc: BaseException) -> bool:
    """Whether *exc* is a write's failure because its reader is gone."""
    return isinstance(exc, OSError) and exc.errno in READER_GONE


def say(
    *values: object,
    sep: str | None = " ",
    end: str | None = "\n",
    file: Any = None,
    flush: bool = False,
) -> None:
    """`print`, for a line of wfpy's own: one that cannot be written is lost.

    Whatever the stream says (a reader gone, a full disk, a stream closed by
    the program), the run goes on: a line of wfpy's never fails a firing or
    the end of a run."""
    try:
        print(*values, sep=sep, end=end, file=file, flush=flush)
    except (OSError, ValueError):
        pass


def _to_the_null_device(fd: int) -> None:
    """Point *fd* at the null device, once its reader is gone."""
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, fd)
    finally:
        os.close(null)


class _Kept:
    """A stream of `wfpy run` whose reader may go: its writes and flushes
    that find the reader gone point the descriptor at the null device and
    are made again there. Everything else is the stream's own."""

    def __init__(self, stream: Any, fd: int) -> None:
        self._stream = stream
        self._fd = fd
        self.lost = False

    def _kept(self, call: Any, *args: Any) -> Any:
        try:
            return call(*args)
        except OSError as exc:
            if not reader_gone(exc):
                raise
        # No lock: two threads that find the reader gone at once point the
        # descriptor at the null device twice, which is the same.
        self.lost = True
        try:
            _to_the_null_device(self._fd)
        except OSError:
            # No null device to open: the bytes are dropped by the stream,
            # whose writes fail from now on, and the firing goes on.
            return None
        try:
            return call(*args)
        except OSError:
            return None

    def write(self, text: str) -> int:
        written = self._kept(self._stream.write, text)
        return len(text) if written is None else int(written)

    def writelines(self, lines: Any) -> None:
        self._kept(self._stream.writelines, lines)

    def flush(self) -> None:
        self._kept(self._stream.flush)

    @property
    def buffer(self) -> Any:
        return _KeptBuffer(self._stream.buffer, self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


class _KeptBuffer:
    """The binary buffer of a kept stream (`sys.stdout.buffer.write`), with
    its text stream's rule."""

    def __init__(self, buffer: Any, kept: _Kept) -> None:
        self._buffer = buffer
        self._text = kept

    def write(self, data: Any) -> int:
        written = self._text._kept(self._buffer.write, data)
        return len(memoryview(data)) if written is None else int(written)

    def flush(self) -> None:
        self._text._kept(self._buffer.flush)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._buffer, name)


def keep_the_streams() -> None:
    """Make `sys.stdout` and `sys.stderr` kept streams, for the rest of the
    process: only where the process is the run (`wfpy run`), since the
    descriptors a kept stream changes are the process's. A stream that is
    missing, or has no descriptor, is left as it is."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        stream = getattr(sys, name)
        if stream is None or isinstance(stream, _Kept):
            continue
        try:
            if stream.fileno() != fd:
                continue
        except (AttributeError, OSError, ValueError):
            continue
        setattr(sys, name, _Kept(stream, fd))
