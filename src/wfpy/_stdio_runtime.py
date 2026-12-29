"""A run's output: a line reaches its reader when it is said, and a reader
that goes changes nothing of the run.

An IDE that closes its window, a `wfpy run x.py | head -1` whose `head` has
had its line: the pipe that `wfpy run` writes its stdout or stderr to has no
reader. Every write to it then fails (`BrokenPipeError`), and a print inside
a firing failed the firing: the firing was lost, a Ctrl-C's stop was no
longer the stop asked, no trace was written, and the interpreter's own flush
at exit ended the process with status 120.

A reader that stays has each line as it is said. Python writes a pipe or a
file a block (8 KiB) at a time: an agent's ``start`` line, or a task's
``print``, reached an IDE when the block was full or the next flush came,
which was the end of a firing of minutes.

Two parts, one for each side of the line between wfpy and the program
around it:

- `say`, the `print` of wfpy's own lines, everywhere a run prints: a line
  that cannot be written is lost, never the firing it was written in. It
  flushes its line, whatever the stream. It is all a library caller of
  `run()` gets: wfpy neither replaces nor sets the streams of a process
  that is not its own, whose own prints come as that program has them.
- `status_line`, a line of wfpy's rewritten in place on a terminal (a
  download's progress, a generation's step), which the next write of anyone
  through `say` or a kept stream ends first with a newline, so no other line
  is written over it. A terminal has one: its writers take turns.
- `keep_the_streams`, for `wfpy run` alone (the process is the run): each
  stream is written a line at a time, as on a terminal, so that a task's own
  ``print`` is delivered as it is made; and the first write that finds its
  reader gone points the stream's descriptor at the null device, so that
  this write and every later one succeed, a task's own prints, the bytes the
  stream still holds and the interpreter's flush at exit included, and a
  child started after it inherits the null device.
"""

from __future__ import annotations

import _thread
import contextlib
import errno
import functools
import os
import shutil
import sys
import time
from typing import Any, Callable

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
    flush: bool = True,
) -> None:
    """`print`, for a line of wfpy's own: delivered as it is said, and lost
    where it cannot be written.

    Whatever the stream says (a reader gone, a full disk, a stream closed by
    the program), the run goes on: a line of wfpy's never fails a firing or
    the end of a run. A stream of the program's that has no ``flush`` is
    written all the same."""
    try:
        # The open status line ended and the line written in one hold of
        # the lock: no status line is written between them. Only where one
        # can be open: a line held back by a reader that does not read keeps
        # no line of another stream waiting.
        with _status_lock if _status_line_possible() else contextlib.nullcontext():
            end_status_line()
            print(*values, sep=sep, end=end, file=file)
            now = getattr(sys.stdout if file is None else file, "flush", None)
            if flush and now is not None:
                now()
    except (OSError, ValueError):
        pass


def flush_stdout() -> None:
    """Write out what stdout holds: a line not ended yet, or the block of a
    library caller's pipe."""
    try:
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError):
        pass


#: How long a line of a stop is waited for, and what stdout holds before it:
#: a reader that has stopped reading holds back the line, never the stop.
LINE_WAIT_S = 0.2
#: The longest one sleep of a wait for a write: on a free-threaded Python a
#: SIGINT that comes just before a sleep does not wake it.
_POLL_S = 0.05


def _begun(write: Callable[[], object]) -> Callable[[float], bool]:
    """*write* begun on a thread of its own, and the wait for it: called with
    a number of seconds, whether it was made within them. Where no thread can
    be started the write is dropped, since made here it would have no bound.

    The wait can be the main thread's, which a Ctrl-C interrupts between any
    two instructions: it sleeps on a lock that is its own, as
    `_model_host_client._Wakers.wait_for`, never in a `threading.Thread`'s
    start or join."""
    made = _thread.allocate_lock()
    made.acquire()

    def _write() -> None:
        try:
            write()
        except (OSError, ValueError):
            pass
        finally:
            made.release()

    try:
        _thread.start_new_thread(_write, ())
    except RuntimeError:  # "can't start new thread"
        return lambda seconds: False

    def _wait(seconds: float) -> bool:
        until = time.monotonic() + seconds
        while not made.acquire(True, min(_POLL_S, max(0.0, until - time.monotonic()))):
            if time.monotonic() >= until:
                return False
        made.release()
        return True

    return _wait


def within(seconds: float, write: Callable[[], object]) -> bool:
    """Make a stop's write to a stream on a thread of its own, waited for
    *seconds* at most; whether it was made by then.

    A reader that has stopped reading (a pager on its first page) is not one
    that is gone: its pipe fills, a write to it blocks for as long as it
    likes, and so does every other write and flush of that stream, which
    wait for the first, a wait in which Python handles no signal. A stop
    never waits so; past the bound the write is left to its thread, and is
    made if the reader reads again."""
    return _begun(write)(seconds)


def say_at_a_stop(text: str, end: str = "\n") -> None:
    """A line of a stop, on stderr, after what stdout holds (a line not ended
    yet, or a library caller's block), so that in a log of both streams it
    comes after what the run printed before it. Each of the two is waited
    for `LINE_WAIT_S` at most: every write of the stop's watcher, and of a
    cancel it calls, is made by this."""
    within(LINE_WAIT_S, flush_stdout)
    within(LINE_WAIT_S, lambda: say(text, end=end, file=sys.stderr))


def last_writes(*writes: Callable[[], object], each_s: float, by: float) -> bool:
    """Make a command's last writes after a stop, in their order, each as
    `within` makes one: the next begins once it is made, or *each_s* after
    it began, or at half of the time left (a stream that is not read holds
    back its own writes, not the other stream's), and all are waited for
    until *by* (``time.monotonic``) at most. Whether all were made: where one
    was not, its thread may hold the stream's lock for good, and the
    interpreter's own end, which flushes the streams, is not to be waited
    for."""
    waits = []
    for write in writes:
        waits.append(_begun(write))
        waits[-1](min(each_s, (by - time.monotonic()) / 2))
    return all([wait(by - time.monotonic()) for wait in waits])


def print_writable(text: str) -> None:
    """`print`, for what a finished run gave: a character the stream's
    encoding has not (a file's name on a terminal of ASCII, a name that is
    not text) is written escaped, and never ends the command in an error."""
    try:
        print(text)
    except UnicodeEncodeError:
        # Nothing of it was written: a stream encodes a text whole, first.
        encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
        print(text.encode(encoding, "backslashreplace").decode(encoding))


class _StatusGuard(_thread.RLock):  # type: ignore[misc]  # final in typeshed alone
    """The lock of the status line, taken by ``with`` alone, by its own
    thread again inside (a line `say` writes through a kept stream). Its
    ``__enter__`` is Python, so that a Ctrl-C on the main thread as the
    lock is taken gives it back (as ``_model_host_client._Guard``)."""

    def __enter__(self, blocking: bool = True, timeout: float = -1) -> bool:
        try:
            return self.acquire(blocking, timeout)
        except BaseException:
            try:
                self.release()
            except RuntimeError:  # interrupted in the acquire: not taken
                pass
            raise


#: How long a writer holds the status line while another has something to say:
#: long enough to read it.
TURN_S = 2.0
#: A writer that has written nothing for this long has gone without giving
#: its turn up (a download writes about once a second, a stage more often).
_GONE_S = 5.0

#: The stream a status line is open on, if one is (``status_line``).
_status_on: Any = None
#: The text of the open status line.
_status_text = ""
#: Whose line it is, or was last: its turn lasts while it is in `_saying`.
_status_owner: Any = None
#: When its turn began.
_turn_at = 0.0
#: Each writer that has something to say, in the order the turns go: its text
#: now, and when it wrote it. A writer is taken out by one call into C, with
#: no lock (`give_up_turn`), so a reader of it takes a copy first.
_saying: dict[Any, tuple[str, float]] = {}
#: Held by a status line's write and its end, and by a kept stream's write
#: on a terminal from its look for an open status line to its own write.
_status_lock = _StatusGuard()
#: The kept streams on a terminal whose last write did not end its line (a
#: ``print`` writes its text, then its newline): no status line is written
#: into it (`status_line` leaves that rewrite out).
_lines_open: set[int] = set()


def _status_line_possible() -> bool:
    """Whether a status line is open, or stdout is where one is written."""
    if _status_on is not None:
        return True
    if isinstance(sys.stdout, _Kept):
        return sys.stdout.terminal
    return is_terminal(sys.stdout)


def is_terminal(stream: Any) -> bool:
    """Whether *stream* says it is a terminal; not where there is none, or it
    is closed."""
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _raw(stream: Any) -> Any:
    return stream._stream if isinstance(stream, _Kept) else stream


def status_line(text: str, owner: Any, stream: Any = None) -> bool:
    """Say *text* as ``owner``'s on the one line that is rewritten in place,
    where stdout (or ``stream``) is a terminal that can rewrite a line; False
    elsewhere (a pipe, a file, ``TERM`` unset or ``dumb``: an IDE's log,
    Emacs' shell), and the caller says its lines as lines.

    A terminal has one such line, and its writers take turns: a writer holds
    it for `TURN_S`, then the next that has something to say, and one alone
    keeps it. No thread turns them: each call, whoever makes it, gives the
    turn on where it is due and writes the text of the writer whose turn it
    is. So a writer calls this again and again while it has something to say,
    and `remove_status_line` or `give_up_turn` when it has not.

    The text is cut to the terminal's width: a line that wraps is not
    rewritten whole by a carriage return."""
    stream = sys.stdout if stream is None else stream
    if os.environ.get("TERM", "dumb") == "dumb" or not is_terminal(stream):
        return False
    with _status_lock:
        now = time.monotonic()
        _saying[owner] = (text, now)
        if _lines_open:
            return True  # a line being written: this rewrite is left out
        if _status_owner not in _saying or now - _turn_at >= TURN_S:
            _next_turn(now)
        _write_status(_raw(stream))
    return True


def _next_turn(now: float) -> None:
    """The turn to the writer after the one that has it, those gone left
    out. Where no other has something to say it stays, and is over still: the
    first that comes has it at once."""
    global _status_owner, _turn_at
    for owner, (_, at) in list(_saying.items()):
        if now - at > _GONE_S:
            _saying.pop(owner, None)
    order = list(_saying)
    after = order.index(_status_owner) + 1 if _status_owner in order else 0
    following = (order[after:] + order)[:1]
    if following and following[0] is not _status_owner:
        _status_owner, _turn_at = following[0], now


def _write_status(raw: Any) -> None:
    """The text of the writer whose turn it is, where it is not there yet."""
    global _status_on, _status_text
    text, _ = _saying.get(_status_owner, ("", 0.0))
    width = shutil.get_terminal_size((80, 24)).columns
    if len(text) >= width:
        text = text[: max(1, width - 2)] + "…"
    if not text or (raw is _status_on and text == _status_text):
        return
    try:
        raw.write("\r" + text + "\x1b[K")
        raw.flush()
    except (OSError, ValueError):
        return
    _status_on, _status_text = raw, text


def give_up_turn(owner: Any) -> None:
    """``owner`` has nothing to say now: the turn goes to the next at the
    next write of any. Its words stay until another's, or a line, come."""
    _saying.pop(owner, None)


def remove_status_line(owner: Any) -> None:
    """Give ``owner``'s turn up and take its words away, so that the line said
    next takes their place; another writer's are left."""
    global _status_on, _status_owner
    with _status_lock:
        give_up_turn(owner)
        if _status_on is None or _status_owner is not owner:
            return
        stream, _status_on, _status_owner = _status_on, None, None
        try:
            stream.write("\r\x1b[K")
            stream.flush()
        except (OSError, ValueError):
            pass


def end_status_line() -> None:
    """End an open status line with a newline, so that what is written next
    starts on a line of its own; nothing when none is open."""
    global _status_on
    if _status_on is None:
        return
    with _status_lock:
        stream, _status_on = _status_on, None
        if stream is not None:
            try:
                stream.write("\n")
                stream.flush()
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
        try:
            #: Whether a status line can be open on it: its writes and the
            #: status line's are then one at a time (`_status_lock`).
            self.terminal = bool(stream.isatty())
        except (AttributeError, OSError, ValueError):
            self.terminal = False

    def _beside_the_status(self, call: Any, data: Any, ends_its_line: bool) -> Any:
        """``call(data)`` on a terminal: an open status line ended first,
        and none written from that look to the end of the write, nor into
        a line it leaves open."""
        with _status_lock:
            end_status_line()
            try:
                return self._kept(call, data)
            finally:
                if ends_its_line:
                    _lines_open.discard(id(self))
                else:
                    _lines_open.add(id(self))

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
        if text and self.terminal:
            written = self._beside_the_status(self._stream.write, text, text.endswith("\n"))
        else:
            written = self._kept(self._stream.write, text)
        return len(text) if written is None else int(written)

    def writelines(self, lines: Any) -> None:
        lines = list(lines)
        if self.terminal and any(lines):
            last = next(line for line in reversed(lines) if line)
            self._beside_the_status(self._stream.writelines, lines, last.endswith("\n"))
        else:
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
        size = len(memoryview(data))
        if size and self._text.terminal:
            ends = bytes(memoryview(data)[-1:]) == b"\n"
            written = self._text._beside_the_status(self._buffer.write, data, ends)
        else:
            written = self._text._kept(self._buffer.write, data)
        # A line of bytes is delivered as a line of text is: Python's
        # ``line_buffering`` is the text stream's alone.
        if b"\n" in (data if isinstance(data, (bytes, bytearray)) else bytes(memoryview(data))):
            self.flush()
        return size if written is None else int(written)

    def writelines(self, lines: Any) -> None:
        for line in lines:
            self.write(line)

    def flush(self) -> None:
        self._text._kept(self._buffer.flush)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._buffer, name)


def keep_the_streams() -> None:
    """Make `sys.stdout` and `sys.stderr` kept streams, for the rest of the
    process: only where the process is the run (`wfpy run`), since the
    descriptors a kept stream changes are the process's. A stream that is
    missing, or has no descriptor, is left as it is.

    Each is written a line at a time from then on, whatever it is (a pipe, a
    file), as Python writes a terminal: `say` flushes wfpy's own lines, and
    a task's ``print`` is not wfpy's to flush."""
    for name, fd in (("stdout", 1), ("stderr", 2)):
        stream = getattr(sys, name)
        if stream is None or isinstance(stream, _Kept):
            continue
        try:
            if stream.fileno() != fd:
                continue
        except (AttributeError, OSError, ValueError):
            continue
        kept = _Kept(stream, fd)
        try:
            # It writes out what the stream holds first: through the kept
            # stream, for a reader gone already.
            kept._kept(functools.partial(stream.reconfigure, line_buffering=True))
        except Exception:  # noqa: BLE001 - the call is the program's stream's
            pass  # not a text stream of Python's own: written as it is
        setattr(sys, name, kept)
