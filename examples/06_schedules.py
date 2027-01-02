"""06 — Schedules: sequencing actions with a state machine.

Often you want a task's actions to fire in a controlled order rather than
nondeterministically. You could track a state field and gate each action with a
guard on it — but that is exactly the pattern a **schedule** captures directly.

A schedule is a finite state machine over action names, declared as a nested
``Schedule`` class with an ``initial`` state and ``transitions`` — triples of
``(state, action, next_state)``. An action is eligible only if the current state
has a transition on it; firing it moves the machine to the next state.

``FairMerge`` alternates strictly between its two inputs: fire ``a`` (from state
``s1``, going to ``s2``), then only ``b`` is eligible (going back to ``s1``), and
so on. The nondeterminism of 03's ``Merge`` is gone — the order is fixed by the
machine. The two streams come from two ``Numbers``, the source from 03.

Run it::

    wfpy run examples/06_schedules.py
    python examples/06_schedules.py

Expected output — strict alternation of the two streams::

    {'Out': [1, 2, 3, 4, 5, 6]}

Next: 07_priorities.py — ordering actions that could otherwise both fire.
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
class FairMerge:
    """Alternate between reading Input A and Input B."""

    class Ports:
        A = Port[int](direction="in")
        B = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"A": 1}, produces={"Out": 1})
    def a(self, x: int) -> int:
        return x

    @action(consumes={"B": 1}, produces={"Out": 1})
    def b(self, x: int) -> int:
        return x

    class Schedule:
        initial = "s1"
        transitions = [
            ("s1", "a", "s2"),  # in s1, fire a, go to s2
            ("s2", "b", "s1"),  # in s2, fire b, back to s1
        ]


@workflow(inputs={}, outputs={"Out": int})
def alternating() -> None:
    stream_a = Numbers(values=[1, 3, 5])
    stream_b = Numbers(values=[2, 4, 6])
    merge = FairMerge()
    connect(stream_a.Out, merge.A)
    connect(stream_b.Out, merge.B)
    connect(merge.Out, "Out")


if __name__ == "__main__":
    # max_workers=1 for a reproducible interleaving in the printed output.
    print(run(alternating, max_workers=1))
