"""07 — Priorities: ordering actions that could both fire.

Sometimes several actions are activated at once and you want a definite
precedence among them. **Priorities** declare that ordering: a nested
``Priority`` class whose ``rules`` list ranks action names from highest to
lowest.

The classic use is a deterministic case-statement. ``Route`` sends even numbers
to ``X``, remaining multiples of three to ``Y``, and everything else to ``Z``.
The guards deliberately overlap (6 is both even and a multiple of three), but
the priority ``toX > toY > toZ`` resolves it: 6 goes to ``X``. Without the
priority this task would be nondeterministic on such inputs.

``toZ`` has no guard — it is the fallback, and being last in the priority order
it only fires when the others cannot.

``Numbers``, the source from 03, sends the stream 4, 9, 5, 6.

Run it::

    wfpy run examples/07_priorities.py
    python examples/07_priorities.py

Expected output — 4 and 6 to X, 9 to Y, 5 to Z::

    {'X': [4, 6], 'Y': [9], 'Z': [5]}

Next: 08_networks.py — sources, sinks, fan-out, and feedback loops.
"""

from wfpy import Port, action, connect, guard, run, task, workflow


@task
class Numbers:
    """A source: send the numbers it is given, one at each firing."""

    values: list[int]  # parameter
    _sent: int = 0  # state: how many it has sent

    class Ports:
        Out = Port[int](direction="out")

    @action(consumes={}, produces={"Out": 1})  # consumes={}: fires without input
    @guard(lambda self: self._sent < len(self.values))
    def send(self) -> int:
        value = self.values[self._sent]
        self._sent = self._sent + 1
        return value


@task
class Route:
    """Route by divisibility, made deterministic by a priority order."""

    class Ports:
        In = Port[int](direction="in")
        X = Port[int](direction="out")
        Y = Port[int](direction="out")
        Z = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"X": 1})
    @guard(lambda self, v: v % 2 == 0)
    def toX(self, v: int) -> int:
        return v

    @action(consumes={"In": 1}, produces={"Y": 1})
    @guard(lambda self, v: v % 3 == 0)
    def toY(self, v: int) -> int:
        return v

    @action(consumes={"In": 1}, produces={"Z": 1})
    def toZ(self, v: int) -> int:  # no guard — the fallback
        return v

    class Priority:
        rules = [["toX", "toY", "toZ"]]  # highest to lowest


@workflow(inputs={}, outputs={"X": int, "Y": int, "Z": int})
def routing() -> None:
    stream = Numbers(values=[4, 9, 5, 6])
    route = Route()
    connect(stream.Out, route.In)
    connect(route.X, "X")
    connect(route.Y, "Y")
    connect(route.Z, "Z")


if __name__ == "__main__":
    print(run(routing, max_workers=1))
