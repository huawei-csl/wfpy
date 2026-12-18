"""Time on tokens: tags, durations, and the time of a firing.

A *tag* is a time: an integer number of microseconds since the Unix epoch, in
UTC. Every token carries one. A firing has a start (the latest tag among the
tokens it takes, or its actor's clock when that is later) and an end (its
start plus its delay); every token it puts carries the end, and the actor's
clock moves to it.

This module holds what the queues, the firing log, the journal and the
checkpoint share: the conversions, the durations a workflow writes
(``seconds(2)``), and :class:`FiringTime`, the time of the firing running on
a thread. The order by tags itself (the choice by time) is in the
runner, which reads the queues and the firings of the run.

See ``docs/proposals/timed-tokens.md``.
"""

from __future__ import annotations

import dataclasses
import threading
import time as _clock
from datetime import date, datetime, time, timedelta, timezone
from typing import Any, Callable
from zoneinfo import ZoneInfo

EPOCH = datetime(1970, 1, 1, tzinfo=timezone.utc)
_MICROSECOND = timedelta(microseconds=1)


# ── Durations ─────────────────────────────────────────────────────────────


def seconds(count: float) -> timedelta:
    """A duration of *count* seconds, for ``delay=`` and ``after=``."""
    return timedelta(seconds=count)


def minutes(count: float) -> timedelta:
    """A duration of *count* minutes, for ``delay=`` and ``after=``."""
    return timedelta(minutes=count)


def hours(count: float) -> timedelta:
    """A duration of *count* hours, for ``delay=`` and ``after=``."""
    return timedelta(hours=count)


def days(count: float) -> timedelta:
    """A duration of *count* days, for ``delay=`` and ``after=``."""
    return timedelta(days=count)


def duration_us(value: object, what: str) -> int:
    """*value* as microseconds, for the ``delay=`` or ``after=`` named *what*.

    A bare number is refused: ``delay=2`` does not say two of what, and a tag
    counts microseconds.
    """
    if not isinstance(value, timedelta):
        raise TypeError(
            f"{what} takes a duration, not {value!r}: write seconds(...), minutes(...), "
            "hours(...) or days(...), or a datetime.timedelta"
        )
    if value < timedelta(0):
        raise ValueError(f"{what} cannot be negative: {value!r}")
    return value // _MICROSECOND


# ── Tags ──────────────────────────────────────────────────────────────────


def now() -> int:
    """The wall clock, as a tag."""
    return _clock.time_ns() // 1000


def tag_of(when: datetime) -> int:
    """The tag of *when*, which must say its time zone."""
    if when.tzinfo is None or when.utcoffset() is None:
        raise ValueError(f"{when!r} names no time zone: a tag is a time in UTC")
    return (when - EPOCH) // _MICROSECOND


def time_of(tag: int) -> datetime:
    """The time *tag* stands for, in UTC."""
    return EPOCH + timedelta(microseconds=tag)


# ── The time of a firing ──────────────────────────────────────────────────


class FiringTime:
    """The logical time of one firing.

    ``start`` is the latest tag among the tokens the firing has taken, or its
    actor's clock when that is later. ``end`` is ``start`` plus the delay: the
    one declared, or, when ``delay`` is ``None``, the time the firing took on
    the wall clock (a tool, an agent).

    The end is fixed the first time the firing puts a token, and not when it
    returns: with parallel workers a consumer may take that token while the
    producer is still running, so the tag it carries cannot change afterwards.
    Every actor kind puts its tokens once it has its result, so for a measured
    delay this is the duration of the work. A firing that puts nothing gets
    its end when it completes. A token taken after the first put no longer
    moves the start.
    """

    __slots__ = ("epoch", "start", "delay", "end", "wall", "_began", "under_way")

    def __init__(self, epoch: int, clock: int | None, delay: int | None) -> None:
        # The start of the run: the tag of a token that carries none.
        self.epoch = epoch
        self.start = epoch if clock is None else clock
        self.delay = delay
        self.end: int | None = None
        # The wall clock when the firing began, for the journal.
        self.wall = now()
        self._began = _clock.perf_counter_ns()
        # Whether the firing has begun for an actor that reads it from
        # another thread (a choice by time): set when it takes its first
        # token, with the queue held and its start already raised by that
        # token. Until then its actor is only asked whether it can fire, and
        # may well answer that it cannot.
        self.under_way = False

    def take(self, tag: int) -> None:
        """Note the tag of a token the firing took."""
        if self.end is None and tag > self.start:
            self.start = tag

    def fix_end(self) -> int:
        """The end of the firing, fixed from the first call on."""
        if self.end is None:
            delay = self.delay
            if delay is None:
                delay = (_clock.perf_counter_ns() - self._began) // 1000
            self.end = self.start + delay
        return self.end

    def floor(self, least: int = 0) -> int:
        """The earliest its end can still be, read from another thread.

        The end, once it is fixed. Before that, the start so far plus the
        time the firing has taken (a measured one), or plus *least*, the
        smallest delay an action of its actor declares. Never later than the
        end the firing will have: its start only rises, and the time taken is
        read before the end is, so a firing that fixes its end meanwhile is
        read as fixed or as shorter.
        """
        taken = (_clock.perf_counter_ns() - self._began) // 1000
        end = self.end
        if end is not None:
            return end
        return self.start + (taken if self.delay is None else least)


_current = threading.local()


def current() -> FiringTime | None:
    """The time of the firing running on this thread, if one is."""
    return getattr(_current, "firing", None)


def set_current(firing: FiringTime | None) -> FiringTime | None:
    """Make *firing* this thread's; returns the one it replaces."""
    previous = current()
    _current.firing = firing
    return previous


_UNITS = {"s": seconds, "m": minutes, "h": hours, "d": days}


def _writes_hour_24(text: str, when: datetime) -> bool:
    """Whether *when*, read from *text*, is the midnight that the text writes
    as hour 24 of the day before, whatever stands between its date and its
    time (any one character may).

    The parser is asked, and the text is not taken apart by guess: hour 24
    is read as the next midnight, so the date the text begins with is then
    the day before the one that was read. A 24 anywhere else (the day, the
    minutes, the seconds, the zone) leaves the two the same day.
    """
    if (when.hour, when.minute, when.second, when.microsecond) != (0, 0, 0, 0):
        return False
    for length in (10, 8, 7):
        if text[length + 1 : length + 3] != "24":
            continue
        try:
            written = date.fromisoformat(text[:length])
        except ValueError:
            continue
        if written + timedelta(days=1) == when.date():
            return True
    return False


def begins_with_no_token(plan: Any) -> None:
    """Say that the firing on this thread is under way though it takes no
    token (a tool or a design with no input connected), for a plan that
    reads it (`FifoPlan.fires_with_no_token`)."""
    begun = getattr(plan, "fires_with_no_token", None)
    if begun is not None:
        begun()


def parse_until(text: str) -> datetime | timedelta:
    """What ``wfpy run --until`` takes: a duration from the start of the run
    (``45s``, ``90m``, ``12h``, ``30d``) or a time that names its time zone
    (``2027-01-31T00:00:00+01:00``)."""
    text = text.strip()
    if text[-1:] in _UNITS:
        try:
            length = _UNITS[text[-1]](float(text[:-1]))
        except (ValueError, OverflowError):
            length = None
        if length is not None and length >= timedelta(0):
            return length
        if length is not None:
            raise ValueError(f"--until takes a duration that is not negative, not {text!r}")
    try:
        when = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        when = None
    # Hour 24 is read as the next midnight by some versions of Python and
    # refused by others: refused here, by all.
    if when is not None and _writes_hour_24(text, when):
        when = None
    if when is None or when.tzinfo is None:
        raise ValueError(
            f"--until takes a duration (45s, 90m, 12h, 30d) or a time with its "
            f"time zone (2027-01-31T00:00:00+01:00), not {text!r}"
        )
    return when


# ── The clock of a run ────────────────────────────────────────────────────


class RunStopped(Exception):
    """The run was asked to stop, and did: at a moment between two firings.

    Its checkpoint is written, and ``run(resume_from=...)`` carries on from it.
    """


class RunClock:
    """The clock of a run, which a tag is compared with.

    A token whose tag is later than the clock is *held*: its consumer does
    not see it yet. An actor whose own clock (the end of its last firing) is
    later is *busy*: it does not fire yet. So a ``delay`` or an ``after`` is a
    wait, and not only a number on a token.

    On the **wall** clock (the default) the clock is the time of day, and a
    run with nothing to fire waits for the next tag. On the **logical** clock
    it stands still while something can fire and jumps to the next tag when
    nothing can: a run then takes only the time of its firings, which is how
    a test or a simulation runs a month in seconds.

    One clock is shared by a plan and its sub-plans, and it holds the start of
    the run (``epoch``). Only the scheduler of the top plan moves it
    (:meth:`proceed`): a nested workflow, the branch of an if or the body of a
    loop runs what can fire now and gives the hand back, so that time passes
    in one place and for the whole run at once. The clock never makes a tag:
    tags come from tokens and from actors' clocks, and this one only says
    when they are due.
    """

    MODES = ("wall", "logical")

    def __init__(self, mode: str = "wall") -> None:
        self.mode = self._checked(mode)
        self.epoch: int | None = None
        # The logical clock; None until the run starts, when nothing is held.
        self.logical: int | None = None
        # The run does not go past this tag.
        self.until: int | None = None
        # How many ticks its timers may still deliver; None: no limit.
        self.activations: int | None = None
        # Set to ask the run to stop (`run(stop=...)`); a wait ends at once.
        self.stop = threading.Event()
        # Whether anything in the run can be later than the clock: a timer, a
        # declared delay, a latency, an `At`. While nothing can, no tag is
        # compared with the clock at all: a workflow that declares no time
        # holds nothing, whatever the clock of the machine says (a run
        # resumed where the clock is behind included).
        self.timed = False
        # Counts what changes the state of the run: a token put or taken, a
        # firing. A scheduler that saw nothing fire reads it to know that
        # nothing moved under it either (inside a nested workflow, a branch).
        self.activity = 0
        # Counts the ticks given: the step limit counts the firings between
        # two of them, on the logical clock and in a run that declares no
        # time (see `_count_step_on_the_wall` for a timed run on the wall).
        self.ticks = 0
        # Counts the times the run waited for a tag on the wall clock,
        # however briefly: the step limit there counts what fires with no
        # such wait between.
        self.waits = 0
        # Every timer of the run, with the plan it is in, in the order of the
        # workflow (the nested ones where their workflow stands). The top
        # scheduler fills it; with ``activations`` it is what orders the
        # ticks of the run.
        self.timers: list[tuple[Any, Any]] = []
        # Whether an actor of the run chooses between ports (its actions do
        # not all read the same ones): in a timed run it chooses by time.
        self.choosing = False
        # Held by an actor while it chooses, and by whatever carries a token
        # over a boundary without a firing: one choice reads the queues and
        # the firings of the run at a time, and no token is between two
        # queues while it does.
        self.choice_lock = threading.RLock()
        # The actor the top scheduler lets fire the action it waits with, and
        # the count of activity it said so at: nothing else can fire at this
        # instant. Void once anything has moved.
        self.release: tuple[Any, int] | None = None
        self._lock = threading.Lock()
        # The wall clock as the run reads it: the time of day, which follows
        # a machine that slept (a steady clock stops for the night, and a
        # timer would tick late by its length), except that it never goes
        # back. When the time of day is set back under the run, its clock
        # stands still until the time of day has caught up: a time of day in
        # a timer is then given at that time of day again, and not early by
        # the correction for as long as the run lives.
        self._high = now()

    @classmethod
    def _checked(cls, mode: str) -> str:
        if mode not in cls.MODES:
            raise ValueError(f"clock must be one of {', '.join(cls.MODES)}, not {mode!r}")
        return mode

    def start(self) -> int:
        """Fix the start of the run, at first use; returns it."""
        epoch = self.epoch
        if epoch is not None and self.logical is not None:
            return epoch
        with self._lock:
            if self.epoch is None:
                self.epoch = now()
            if self.logical is None:
                self.logical = self.epoch
            return self.epoch

    def bounded(self) -> bool:
        """Whether the run is told where to end (``until``, ``activations``)."""
        return self.until is not None or self.activations is not None

    def may_tick(self, tag: int) -> bool:
        """Whether a timer may still deliver a tick at *tag*.

        Not at ``until`` itself: the run ends there, and what that tick
        started (a tool, an agent) would run for a result that is never
        delivered.
        """
        if self.until is not None and tag >= self.until:
            return False
        return self.activations is None or self.activations > 0

    def take_tick(self) -> bool:
        """Count one tick against ``activations``; ``False``: none is left."""
        with self._lock:
            if self.activations is not None:
                if self.activations <= 0:
                    return False
                self.activations -= 1
            self.ticks += 1
            return True

    def note(self) -> None:
        """Something moved: a token was put or taken, an actor fired.

        Counted only once the run is timed: until then no scheduler reads the
        count (a pass in which the run becomes timed is never taken as its
        last), and a workflow that declares no time pays nothing for it.
        """
        if self.timed:
            with self._lock:
                self.activity += 1

    def lived(self, end: int | None) -> None:
        """A firing that was measured ended at *end*.

        The time it took has passed for real, on either clock. The wall clock
        has moved by it already; the logical clock, which moves by jumps
        only, is set forward to it. So what a tool or an agent gives is
        released on both without a jump, and none (which ``until`` could
        refuse) stands between a measured firing and what follows it.
        """
        if end is None or self.mode != "logical":
            return
        with self._lock:
            if self.logical is None or end > self.logical:
                self.logical = end

    def horizon(self) -> int:
        """The time of the run: a tag at or before it is due.

        It stops at ``until``: a token tagged later is never released and an
        actor busy past it never fires again, whatever the time it is when
        the last firings under way end. So what a run with ``until`` delivers
        is what is tagged at or before it, on either clock.
        """
        if self.mode == "logical":
            value = self.logical if self.logical is not None else self.start()
        else:
            value = now()
            with self._lock:
                if value > self._high:
                    self._high = value
                else:
                    value = self._high
        until = self.until
        return value if until is None or value < until else until

    def due(self, tag: int | None) -> bool:
        """Whether *tag* (an actor's clock, a token's tag) has come."""
        return tag is None or not self.timed or tag <= self.horizon()

    def proceed(self, wake: int | None, on_wait: Callable[[int], None] | None = None) -> bool:
        """Whether the run, with nothing to fire, goes on.

        *wake* is the earliest tag it waits for: a held token's, a busy
        actor's, a timer's. ``False``: there is none, or it is past ``until``,
        or the run is asked to stop. ``True``: the clock has reached it, by a
        jump on the logical clock and by waiting on the wall clock. *on_wait*
        is called first with *wake* when that wait is long enough for the run
        to be called idle (``IDLE_AFTER``).
        """
        if wake is None or self.stop.is_set():
            return False
        if self.until is not None and wake > self.until:
            return False
        if self.mode == "logical":
            with self._lock:
                if self.logical is None or wake > self.logical:
                    self.logical = wake
            return True
        told = False
        waited = False
        while True:
            remaining = wake - self.horizon()
            if remaining <= 0:
                return True
            if not waited:
                waited = True
                with self._lock:
                    self.waits += 1
            if not told and remaining >= IDLE_AFTER:
                told = True
                if on_wait is not None:
                    on_wait(wake)
                continue
            # In slices: the time of day can jump (a machine that slept), and
            # only reading it again shows that the wake has come.
            if self.stop.wait(min(remaining, 1_000_000) / 1_000_000):
                return False


# A wait this long (microseconds) makes the run idle: it writes its checkpoint
# before it waits, and a run killed while it waits resumes from there.
IDLE_AFTER = 1_000_000


# ── What a workflow says of time ──────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class At:
    """A produced token that is not released before *when*.

    An action returns ``At(report, when)`` instead of ``report``: the token
    is tagged at ``when`` (a ``datetime`` that names its time zone), or at
    the end of the firing when that is later.
    """

    value: Any
    when: datetime

    def tag(self) -> int:
        if not isinstance(self.when, datetime):
            raise TypeError(f"At(value, when): when must be a datetime, not {self.when!r}")
        return tag_of(self.when)


@dataclasses.dataclass(frozen=True)
class Tick:
    """What a timer emits: the time it stands for, and its number (from 0)."""

    tag: int
    index: int
    tz: str | None = None

    @property
    def time(self) -> datetime:
        """The time the tick stands for, in the timer's time zone (UTC when
        it names none). Not the time it was delivered at: a tick that comes
        late still stands for its own time."""
        when = time_of(self.tag)
        return when.astimezone(ZoneInfo(self.tz)) if self.tz else when


@dataclasses.dataclass(frozen=True)
class TimerSpec:
    """When a timer ticks: every period, or at a time of day in a time zone."""

    every: int | None = None  # microseconds
    at: tuple[int, int, int] | None = None  # hour, minute, second
    tz: str | None = None

    def written(self) -> dict[str, Any]:
        """The spec as the decorator writes it: ``at`` and ``tz``, or ``every``
        in seconds."""
        if self.every is not None:
            return {"every": self.every / 1_000_000}
        assert self.at is not None
        hour, minute, second = self.at
        at = f"{hour:02d}:{minute:02d}" + (f":{second:02d}" if second else "")
        return {"at": at, "tz": self.tz}

    def tag(self, epoch: int, index: int) -> int:
        """The tag of tick number *index* of a run that started at *epoch*.

        A period counts from the start of the run, and its first tick is one
        period after it. A time of day is taken in the timer's time zone, day
        by day: a period of 24 hours would drift by an hour at each change of
        the clocks.
        """
        if self.every is not None:
            return epoch + (index + 1) * self.every
        assert self.at is not None and self.tz is not None
        zone = ZoneInfo(self.tz)
        start = time_of(epoch).astimezone(zone)
        of_day = time(*self.at)
        first = start.date()
        # Compared as instants: two times of day in one zone compare as they
        # are written, which is wrong inside the hour a change of the clocks
        # repeats or skips.
        if tag_of(datetime.combine(first, of_day, tzinfo=zone)) < epoch:
            first += timedelta(days=1)
        return tag_of(datetime.combine(first + timedelta(days=index), of_day, tzinfo=zone))


def timer_spec(*, at: object, every: object, tz: object, what: str) -> TimerSpec:
    """The spec ``@timer(at=..., every=..., tz=...)`` declares, checked."""
    if (at is None) == (every is None):
        raise TypeError(f"{what}: give either at= (a time of day) or every= (a period)")
    if every is not None:
        if tz is not None:
            raise TypeError(f"{what}: tz= goes with at=; a period has no time zone")
        period = duration_us(every, f"{what}: every")
        if period <= 0:
            raise ValueError(f"{what}: every= must be longer than nothing")
        return TimerSpec(every=period)
    if not isinstance(at, str):
        raise TypeError(f'{what}: at= is a time of day written "HH:MM", not {at!r}')
    try:
        of_day = time.fromisoformat(at)
    except ValueError:
        raise ValueError(f'{what}: at= is a time of day written "HH:MM", not {at!r}') from None
    # "24:00" is read as midnight by some versions of Python and refused by
    # others: refused here, by all.
    if of_day.tzinfo is not None or of_day.microsecond or at.strip().lstrip("Tt").startswith("24"):
        raise ValueError(f'{what}: at= is a time of day written "HH:MM", not {at!r}')
    if not isinstance(tz, str) or not tz:
        raise TypeError(
            f'{what}: at= needs tz=, the time zone the time of day is in (tz="Europe/Zurich")'
        )
    try:
        ZoneInfo(tz)
    except Exception:
        raise ValueError(f"{what}: no time zone named {tz!r}") from None
    return TimerSpec(at=(of_day.hour, of_day.minute, of_day.second), tz=tz)
