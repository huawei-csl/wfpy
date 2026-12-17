"""18 — Time: a workflow that runs by the clock.

Every token carries a **tag**, a time. A firing starts at the latest tag among
the tokens it takes (or when the actor's last firing ended, if that is later),
and what it produces carries its end. Three declarations put time in a
workflow:

    @timer(every=minutes(15))            # a source of time: one Tick a period
    @action(..., delay=seconds(30))      # the firing takes half a minute
    connect(a.Out, b.In, after=minutes(1))   # the token arrives a minute later

A run has a clock. A token whose tag is later is *held*, and an actor whose
firing has not ended is *busy*, so on the default **wall clock** this workflow
really checks every fifteen minutes. On the **logical clock** the run jumps to
the next tag whenever nothing can fire: the three activations below take the
time of their firings, which is how a workflow that runs by the clock is tested.

``Poll`` is a ``@timer``: it has no input, and the runtime emits a ``Tick`` on
its port at each of its tags. A tick stands for its own time (``tick.time``,
``tick.index``), whenever it is delivered. ``Check`` takes half a minute, and
its result travels a minute to ``Notify``, which reads the time of its own
firing from the context object (``ctx.time``).

A run with a timer does not end by itself: it is given a number of ticks
(``activations``) or a time (``until``).

Run it::

    wfpy run examples/18_time.py --logical-time --activations 3
    python examples/18_time.py

Without ``--logical-time`` the same command waits for real, forty-five minutes
for three ticks. Stopped or killed while it waits, it is resumed with
``--resume-from`` and delivers the ticks it missed.

Expected output — each check is told a minute and a half after its tick, and
the checks are a quarter of an hour apart::

    {'Out': ['check 1: told 0:01:30 after its tick',
             'check 2: told 0:01:30 after its tick, 0:15:00 after check 1',
             'check 3: told 0:01:30 after its tick, 0:15:00 after check 2']}
"""

from datetime import datetime
from typing import Any

from wfpy import Port, Tick, action, connect, minutes, run, seconds, task, timer, workflow


@timer(every=minutes(15))
class Poll:
    """One tick every fifteen minutes, counted from the start of the run."""

    class Ports:
        Tick = Port[Tick](direction="out")


@task
class Check:
    """Look at the service. A check takes half a minute."""

    class Ports:
        In = Port[Tick](direction="in")
        Out = Port[tuple](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1}, delay=seconds(30))
    def check(self, tick: Tick) -> tuple[int, datetime]:
        return (tick.index + 1, tick.time)


@task
class Notify:
    """Say when each check was told, against its tick and the check before."""

    last: datetime | None = None  # default -> state

    class Ports:
        In = Port[tuple](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def tell(self, result: tuple[int, datetime], ctx: Any) -> str:
        number, tick_time = result
        line = f"check {number}: told {ctx.time - tick_time} after its tick"
        if self.last is not None:
            line += f", {ctx.time - self.last} after check {number - 1}"
        self.last = ctx.time
        return line


@workflow(outputs={"Out": str})
def monitor() -> None:
    poll = Poll()
    check = Check()
    notify = Notify()
    connect(poll.Tick, check.In)
    connect(check.Out, notify.In, after=minutes(1))
    connect(notify.Out, "Out")


if __name__ == "__main__":
    print(run(monitor, clock="logical", activations=3))
