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

Its parts, on either side of the line between wfpy and the program around
it:

- `say`, the `print` of wfpy's own lines, everywhere a run prints: a line
  that cannot be written is lost, never the firing it was written in. It
  flushes its line, whatever the stream. It is all a library caller of
  `run()` gets: wfpy neither replaces nor sets the streams of a process
  that is not its own, whose own prints come as that program has them.
- `status_line`, a line of wfpy's rewritten in place on a terminal (a
  download's progress, a generation's step). It exists only where `wfpy` keeps
  the streams, since a write of anyone through a kept stream, or through
  `say`, takes it away first and puts it back after: no other line is written
  over it, and none of it stays above them. A terminal has one: its writers
  take turns, and all are silent while something else has the terminal
  (`terminal_given`).
- `prints_on_stderr`, for a command whose stdout is its answer (the JSON of
  ``wfpy plan``): what a person's file prints while it is imported and its
  graph is built goes to stderr, and leaves the answer whole.
- `LineWriter`, the lines of a command that waits for something else
  (``wfpy models pull``), written by a thread of their own: a reader that
  has stopped reading holds that thread alone. `Reader` says whether it has.
- `keep_the_streams`, for a command of `wfpy` alone (the process is wfpy's): each
  stream is written a line at a time, as on a terminal, so that a task's own
  ``print`` is delivered as it is made; and the first write that finds its
  reader gone points the stream's descriptor at the null device, so that
  this write and every later one succeed, a task's own prints, the bytes the
  stream still holds and the interpreter's flush at exit included, and a
  child started after it inherits the null device.
"""

from __future__ import annotations

import _thread
import collections
import contextlib
import errno
import functools
import logging
import os
import shutil
import sys
import time
from typing import Any, Callable, Iterator

logger = logging.getLogger(__name__)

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
        # The status line taken away and the line written in one hold of
        # the lock: no status line is written between them. Only where one
        # can be open: a line held back by a reader that does not read keeps
        # no line of another stream waiting.
        with _status_lock if _status_line_possible() else contextlib.nullcontext():
            erase_status_line()
            print(*values, sep=sep, end=end, file=file)
            now = getattr(sys.stdout if file is None else file, "flush", None)
            if flush and now is not None:
                now()
            _draw_again()
    except (OSError, ValueError):
        pass


def flush_stdout() -> None:
    """Write out what stdout holds: a line not ended yet, or the block of a
    library caller's pipe."""
    try:
        sys.stdout.flush()
    except (AttributeError, OSError, ValueError):
        pass


@contextlib.contextmanager
def prints_on_stderr() -> Iterator[None]:
    """While a command whose stdout is its answer runs the code of a person's
    file: what that code prints goes to stderr, however it prints it, by
    ``print`` or through a program it starts. After it, stdout is as it was."""
    given, aside = sys.stdout, sys.stderr
    flush_stdout()
    try:
        kept: int | None = os.dup(1)
    except OSError:
        kept = None  # no such descriptor: only `sys.stdout` is there to move
    if kept is not None:
        with contextlib.suppress(OSError):
            os.dup2(2, 1)
    sys.stdout = aside
    try:
        yield
    finally:
        left = sys.stdout
        if left is not aside:
            # The code put a stream of its own there, over stderr's: thrown
            # away, it would close stderr with it.
            _put_by_the_code.append(left)
        sys.stdout = given
        # What is still held, here or past `sys.stdout`, goes there too.
        for stream in (left, given, sys.__stdout__):
            with contextlib.suppress(AttributeError, OSError, ValueError):
                stream.flush()  # type: ignore[union-attr]  # None under pythonw
        if kept is not None:
            os.dup2(kept, 1)
            os.close(kept)


#: The streams that a person's code put in the place of stdout.
_put_by_the_code: list[Any] = []


def flush_stderr() -> None:
    """The same of stderr: made at all, it says that no write of another
    thread holds the stream."""
    try:
        sys.stderr.flush()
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
    return _wait_for(made)


def _wait_for(made: _thread.LockType) -> Callable[[float], bool]:
    """The wait for a write whose thread releases *made* once it is made."""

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
    cancel it calls, is made by this. No status line comes back after it: a
    stage of a run that stops is not said."""
    _saying.clear()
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


def _no_more() -> None:
    """What a `LineWriter` is left as its last write."""


class LineWriter:
    """The lines a command writes while it waits for something else, each
    made in its order on one thread that does nothing else.

    ``wfpy models pull`` has its lines from the thread that reads its model
    host. Written there, one held back by a reader that has stopped reading
    (a pager on its first page, a terminal held by Ctrl-S) kept that thread:
    the host's next events were not read, so that the download was taken for
    one that received nothing, nor its answer to a cancel; and the main
    thread's own last line waited for the stream behind it, for good. Here
    whoever has a line leaves it (`put`) and goes on. The command ends with
    `make`, which waits for its reader as a ``print`` does, but for a lock of
    its own, a wait that a Ctrl-C interrupts, or with `leave`, whose wait has
    a bound."""

    #: How long a write is being made before it is taken for one that its
    #: reader holds (`put`, ``last``).
    HELD_S = 0.2

    def __init__(self) -> None:
        self._guard = _Guard()
        self._waiting: collections.deque[tuple[Callable[[], object], bool]] = collections.deque()
        #: Released by whoever leaves a write; held while there is none.
        self._more = _thread.allocate_lock()
        #: When the write being made began (``time.monotonic``), for whoever
        #: asks how long its reader holds it; None between two.
        self.began: float | None = None
        #: How many writes were made: a reader took them (`Reader`).
        self.made = 0
        self._more.acquire()
        _thread.start_new_thread(self._write_them, ())

    def _write_them(self) -> None:
        while True:
            with self._guard:
                write = self._waiting.popleft()[0] if self._waiting else None
            if write is None:
                self._more.acquire()
                continue
            if write is _no_more:
                return
            self.began = time.monotonic()
            try:
                write()
            except Exception:  # noqa: BLE001 - a line does not stop the next
                logger.warning("a line could not be written", exc_info=True)
            self.made += 1
            self.began = None

    def put(
        self, write: Callable[[], object], *, replaces: bool = False, last: bool = False
    ) -> None:
        """Leave *write* to be made after those before it. One that
        *replaces* takes the place of the last one waiting where that one
        does too (how far a download is: the figures of the line before it
        are past), so that what waits for a reader stays small. The *last*
        one, which says that it was stopped or failed, goes before those:
        they are left out where a reader holds the line being written, so
        that it has that first when it reads again."""
        with self._guard:
            if replaces and self._waiting and self._waiting[-1][1]:
                self._waiting.pop()
            began = self.began
            if last and began is not None and time.monotonic() - began > self.HELD_S:
                self._waiting = collections.deque(w for w in self._waiting if not w[1])
            self._waiting.append((write, replaces))
        try:
            self._more.release()
        except RuntimeError:  # woken already
            pass

    def leave(
        self, write: Callable[[], object], *, last: bool = False
    ) -> Callable[[float], bool]:
        """Leave *write* as `put` does, and give the wait for it: called with
        a number of seconds, whether it was made within them."""
        made = _thread.allocate_lock()
        made.acquire()

        def _made() -> None:
            try:
                write()
            finally:
                made.release()

        self.put(_made, last=last)
        return _wait_for(made)

    def make(self, write: Callable[[], object]) -> None:
        """*write*, made after those before it, and waited for as long as
        its reader takes; what it raises is raised here. The main thread's
        wait, which a Ctrl-C ends (the write is left to its thread)."""
        raised: list[BaseException] = []

        def _made() -> None:
            try:
                write()
            except BaseException as exc:  # noqa: BLE001 - the caller's to handle
                raised.append(exc)

        made = self.leave(_made)
        while not made(_POLL_S):
            pass
        if raised:
            raise raised[0]

    def close(self) -> None:
        """No write comes any more: the thread ends after the last one."""
        self.put(_no_more)


def unread(stream: Any) -> int | None:
    """How many bytes written to *stream* its reader has not taken yet, where
    it is a pipe or a socket and the system says it (Linux); else None."""
    if not sys.platform.startswith("linux"):
        return None
    import fcntl
    import stat
    import termios

    try:
        fd = stream.fileno()
        kind = os.fstat(fd).st_mode
        if stat.S_ISFIFO(kind):
            asks = termios.FIONREAD
        elif stat.S_ISSOCK(kind):
            asks = termios.TIOCOUTQ
        else:
            return None
        return int.from_bytes(fcntl.ioctl(fd, asks, bytes(4)), sys.byteorder)
    except (AttributeError, OSError, ValueError):
        return None


class Reader:
    """Whether the reader of the lines a `LineWriter` writes to a stream takes
    anything of them. It is seen by what the stream holds (`unread`), which
    each read makes less: a write to a full pipe returns only once a page of
    it (4096 bytes) is free, long after a slow reader has begun to take it.
    A socket says it a line at a time. Where the system does not say what a
    stream holds, a line written is what a reader is seen to take."""

    def __init__(self, writer: LineWriter, stream: Any) -> None:
        self._writer = writer
        self._stream = stream
        self._seen: tuple[int, int | None] = (writer.made, unread(stream))
        self._since = time.monotonic()

    def idle(self) -> float:
        """For how many seconds nothing was taken, and nothing written, as
        far as this was asked: it is asked often."""
        seen, now = (self._writer.made, unread(self._stream)), time.monotonic()
        if seen != self._seen:
            self._seen, self._since = seen, now
        return now - self._since

    def holds(self) -> bool:
        """Whether a line waits for the reader now, not for what it says: a
        reader that has taken all there was holds nothing."""
        return self._writer.began is not None and self._seen[1] != 0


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


class _Guard(_thread.RLock):  # type: ignore[misc]  # final in typeshed alone
    """A lock of this module (the status line's, a `LineWriter`'s), taken by
    ``with`` alone, by its own thread again inside (a line `say` writes
    through a kept stream). Its ``__enter__`` is Python, so that a Ctrl-C on
    the main thread as the lock is taken gives it back (as
    ``_model_host_client._Guard``)."""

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
#: How soon the status line comes back after a line that took it away: a task
#: that prints a thousand lines a second does not have it redrawn at each.
_AGAIN_S = 0.25

#: The stream the status line is on, while it is there (``status_line``).
_status_on: Any = None
#: The stream it was drawn on last, its text there, and when.
_status_raw: Any = None
_status_text = ""
_drawn_at = 0.0
#: Whose line it is, or was last: its turn lasts while it is in `_saying`.
_status_owner: Any = None
#: When its turn began.
_turn_at = 0.0
#: Each writer that has something to say, in the order the turns go: its lead
#: and its text now, and when it wrote them. A writer is taken out by one call into C, with
#: no lock (`give_up_turn`), so a reader of it takes a copy first.
_saying: dict[Any, tuple[str, str, float]] = {}
#: Held by a status line's write and its end, and by a kept stream's write
#: on a terminal from its look for a status line to its own write.
_status_lock = _Guard()
#: Whether the last write to the terminal by a kept stream left its line open
#: (a ``print`` writes its text, then its newline): no status line is written
#: into it. The terminal's, whichever stream wrote: the next whole line of
#: either ends it.
_line_open = False
#: What has the terminal now (`terminal_given`), one token each.
_given: set[object] = set()


def _status_line_possible() -> bool:
    """Whether a status line is there, or can come while a line is written."""
    streams = (sys.stdout, sys.stderr)
    return _status_on is not None or any(isinstance(s, _Kept) and s.terminal for s in streams)


def is_terminal(stream: Any) -> bool:
    """Whether *stream* says it is a terminal; not where there is none, or it
    is closed."""
    try:
        return bool(stream.isatty())
    except (AttributeError, OSError, ValueError):
        return False


def _raw(stream: Any) -> Any:
    return stream._stream if isinstance(stream, _Kept) else stream


def status_line(text: str, owner: Any, *, lead: str = "", stream: Any = None) -> bool:
    """Say *lead* and *text* as ``owner``'s on the one line that is rewritten
    in place, where stdout (or ``stream``) is a terminal that can rewrite a
    line and wfpy keeps it (`keep_the_streams`: a command of ``wfpy``). False
    elsewhere, and the caller says its lines as lines: a pipe, a file,
    ``TERM`` unset or ``dumb`` (an IDE's log, Emacs' shell), and a program that
    calls ``run()``, whose own prints wfpy does not see and would write into.

    A terminal has one such line, and its writers take turns: a writer holds
    it for `TURN_S`, then the next that has something to say, and one alone
    keeps it. No thread turns them: each call, whoever makes it, gives the
    turn on where it is due and writes the text of the writer whose turn it
    is. So a writer calls this again and again while it has something to say,
    and `remove_status_line` or `give_up_turn` when it has not. While
    something else has the terminal (`terminal_given`) nothing is drawn.

    A line that wraps is not rewritten whole by a carriage return: one longer
    than the terminal is wide loses the left of its *lead* first (`_fitted`)."""
    stream = sys.stdout if stream is None else stream
    if os.environ.get("TERM", "dumb") == "dumb":
        return False
    if not isinstance(stream, _Kept) or not stream.terminal:
        return False
    with _status_lock:
        now = time.monotonic()
        _saying[owner] = (lead, text, now)
        if _line_open or _given:
            return True  # a line being written: this rewrite is left out
        if _status_owner not in _saying or now - _turn_at >= TURN_S:
            _next_turn(now)
        _write_status(stream._stream, now)
    return True


def _next_turn(now: float) -> None:
    """The turn to the writer after the one that has it, those gone left
    out. Where no other has something to say it stays, and is over still: the
    first that comes has it at once."""
    global _status_owner, _turn_at
    for owner, (_, _, at) in list(_saying.items()):
        if now - at > _GONE_S:
            _saying.pop(owner, None)
    order = list(_saying)
    after = order.index(_status_owner) + 1 if _status_owner in order else 0
    following = (order[after:] + order)[:1]
    if following and following[0] is not _status_owner:
        _status_owner, _turn_at = following[0], now


def _fitted(lead: str, text: str, width: int) -> str:
    """*lead* and *text* on one line shorter than *width*. What is said is
    kept whole: the lead (an agent's path) is cut from its left, to its end
    that tells it from the others. A text too long by itself keeps its end
    after the last comma, the time."""
    room = max(1, width - 1)
    if len(lead) + len(text) <= room:
        return lead + text
    left = room - len(text)
    if left >= 0:
        return ("…" + lead[len(lead) - left + 1 :] if left >= 4 else "") + text
    head, comma, last = text.rpartition(", ")
    end = "…" + (comma + last if head and len(last) + 3 < room else "")
    return text[: room - len(end)] + end


def _write_status(raw: Any, now: float) -> None:
    """The text of the writer whose turn it is, where it is not there yet."""
    global _status_on, _status_raw, _status_text, _drawn_at
    said = _saying.get(_status_owner)
    if said is None:
        return
    # Before Python 3.11 a terminal that says no size (0) has 0 columns there.
    width = shutil.get_terminal_size((80, 24)).columns or 80
    text = _fitted(said[0], said[1], width)
    if raw is _status_on and text == _status_text:
        return
    try:
        raw.write("\r" + text + "\x1b[K")
        raw.flush()
    except (OSError, ValueError):
        return
    _status_on, _status_raw, _status_text, _drawn_at = raw, raw, text, now


def _draw_again() -> None:
    """After a line that took the status line away, in the same hold of its
    lock: the words it had come back under the line. Left to its writer's next
    where one was drawn just now, and where nobody has said it lately."""
    if _status_on is not None or _line_open or _given or _status_raw is None:
        return
    now = time.monotonic()
    said = _saying.get(_status_owner)
    if said is not None and now - _drawn_at >= _AGAIN_S and now - said[2] <= _GONE_S:
        _write_status(_status_raw, now)


def give_up_turn(owner: Any) -> None:
    """``owner`` has nothing to say now: the turn goes to the next at the
    next write of any. Its words stay until another's, or a line, come."""
    _saying.pop(owner, None)


def remove_status_line(owner: Any) -> None:
    """Give ``owner``'s turn up and take its words away, so that the line said
    next takes their place; another writer's are left."""
    global _status_owner
    with _status_lock:
        give_up_turn(owner)
        if _status_owner is owner:
            erase_status_line()
            _status_owner = None


def erase_status_line() -> None:
    """Take the status line away, whoever's it is, so that what is written
    next has its place and nothing of it stays; nothing where none is."""
    global _status_on
    if _status_on is None:
        return
    with _status_lock:
        stream, _status_on = _status_on, None
        if stream is not None:
            try:
                stream.write("\r\x1b[K")
                stream.flush()
            except (OSError, ValueError):
                pass


@contextlib.contextmanager
def terminal_given() -> Iterator[None]:
    """While something else has the terminal: a question a person answers
    there, a tool given it (``inherit_stdio``). The status line is taken away
    and none is drawn, whoever's turn it is, so that nothing is written over
    what the person reads and types; its writers go on, and are seen again
    after it."""
    token = object()
    try:
        with _status_lock:
            _given.add(token)
            erase_status_line()
        yield
    finally:
        _given.discard(token)


def line_ended() -> None:
    """The terminal's line was ended by the person, who pressed Enter after a
    prompt: no write of wfpy's says so."""
    global _line_open
    with _status_lock:
        _line_open = False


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
            #: Whether a status line can be on it: its writes and the
            #: status line's are then one at a time (`_status_lock`).
            self.terminal = bool(stream.isatty())
        except (AttributeError, OSError, ValueError):
            self.terminal = False

    def _beside_the_status(self, call: Any, data: Any, ends_its_line: bool) -> Any:
        """``call(data)`` on a terminal: the status line taken away first,
        and none written from that look to the end of the write, nor into
        a line it leaves open; back once the line is ended."""
        global _line_open
        with _status_lock:
            erase_status_line()
            try:
                return self._kept(call, data)
            finally:
                _line_open = not ends_its_line
                _draw_again()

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
    process: only where the process is wfpy's (`wfpy run`, and the commands
    that say where they are: `wfpy models pull`, `needed`, `list --check`),
    since the descriptors a kept stream changes are the process's. A stream that is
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
