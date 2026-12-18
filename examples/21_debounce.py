"""21 — A debounce: act once the events have stopped.

A file is edited in bursts, and it should be saved once per burst: when no
edit has come for five minutes. ``Debounce`` sends itself a token at each
edit, on a connection with a latency::

    connect(edits.Out, debounce.Edit)
    connect(debounce.Arm, debounce.Quiet, after=minutes(5))

The token carries the number of the edit that armed it. When it comes back
five minutes later, ``quiet`` saves only if no edit came since: the number
is still the last one. A token an edit has overtaken is dropped.

``Debounce`` has two input ports and one action on each, so it chooses **by
time** (see ``19_timeout.py``): an edit made before a token comes back is
counted before that token is read. A loop from an actor to itself is no
obstacle. What a firing causes cannot come before that firing, so the actor
never waits for its own token; and the latency on the loop is what moves it
on in time.

The edits come at 1, 2 and 3 minutes, and again at 11 and 12. The first
burst is saved at 8 minutes, five after its last edit, and the second at 17.

Run it::

    wfpy run examples/21_debounce.py --logical-time
    python examples/21_debounce.py

Expected output::

    {'Out': ['saved "draft 3" at 0:08:00',
             'saved "draft 5" at 0:17:00']}
"""

from datetime import datetime
from typing import Any

from wfpy import Port, action, connect, guard, minutes, run, task, workflow


@task
class Edits:
    """Three edits a minute apart, a pause, and two more."""

    made: int = 0  # default -> state
    paused: bool = False
    started: datetime | None = None

    class Ports:
        Out = Port[tuple](direction="out")

    @action(consumes={}, produces={"Out": 1}, delay=minutes(1))
    @guard(lambda self: self.made < 3 or (self.paused and self.made < 5))
    def edit(self, ctx: Any) -> tuple[str, datetime]:
        if self.started is None:
            self.started = ctx.time
        self.made += 1
        return (f"draft {self.made}", self.started)

    @action(consumes={}, produces={}, delay=minutes(7))
    @guard(lambda self: self.made == 3 and not self.paused)
    def pause(self) -> None:
        self.paused = True


@task
class Debounce:
    """Save the last edit once none has come for the latency of its loop."""

    count: int = 0  # default -> state
    last: tuple | None = None

    class Ports:
        Edit = Port[tuple](direction="in")
        Quiet = Port[int](direction="in")
        Arm = Port[int](direction="out")
        Out = Port[str](direction="out")

    @action(consumes={"Edit": 1}, produces={"Arm": 1})
    def edit(self, edit: tuple[str, datetime]) -> int:
        self.count += 1
        self.last = edit
        return self.count

    @action(consumes={"Quiet": 1}, produces={"Out": 1})
    def quiet(self, number: int, ctx: Any) -> str | None:
        if number != self.count or self.last is None:
            return None  # an edit came since: its own token will come
        text, started = self.last
        return f'saved "{text}" at {ctx.time - started}'


@workflow(outputs={"Out": str})
def save_when_quiet() -> None:
    edits = Edits()
    debounce = Debounce()
    connect(edits.Out, debounce.Edit)
    connect(debounce.Arm, debounce.Quiet, after=minutes(5))
    connect(debounce.Out, "Out")


if __name__ == "__main__":
    print(run(save_when_quiet, clock="logical"))
