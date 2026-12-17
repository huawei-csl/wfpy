"""Time on tokens: tags, durations, and the time of a firing.

A *tag* is a time: an integer number of microseconds since the Unix epoch, in
UTC. Every token carries one. A firing has a start (the latest tag among the
tokens it takes, or its actor's clock when that is later) and an end (its
start plus its delay); every token it puts carries the end, and the actor's
clock moves to it.

This module holds what the queues, the firing log, the journal and the
checkpoint share: the conversions, the durations a workflow writes
(``seconds(2)``), and :class:`FiringTime`, the time of the firing running on
a thread. Nothing here orders anything by a tag: that is the choice by time,
a later phase.

See ``docs/proposals/timed-tokens.md``.
"""

from __future__ import annotations

import threading
import time as _clock
from datetime import datetime, timedelta, timezone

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

    __slots__ = ("epoch", "start", "delay", "end", "wall", "_began")

    def __init__(self, epoch: int, clock: int | None, delay: int | None) -> None:
        # The start of the run: the tag of a token that carries none.
        self.epoch = epoch
        self.start = epoch if clock is None else clock
        self.delay = delay
        self.end: int | None = None
        # The wall clock when the firing began, for the journal.
        self.wall = now()
        self._began = _clock.perf_counter_ns()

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


_current = threading.local()


def current() -> FiringTime | None:
    """The time of the firing running on this thread, if one is."""
    return getattr(_current, "firing", None)


def set_current(firing: FiringTime | None) -> FiringTime | None:
    """Make *firing* this thread's; returns the one it replaces."""
    previous = current()
    _current.firing = firing
    return previous
