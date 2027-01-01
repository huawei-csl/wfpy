"""04 — Guarded actions: firing conditions on values and state.

A **guard** adds a firing condition beyond "enough tokens are present" — a
predicate on the token values, the task's state, or both. An action fires only
when its guard is true.

``@guard(...)`` takes a lambda whose parameters mirror the action: ``self`` plus
one per consumed port. It **peeks** at tokens without consuming them, so if the
guard is false the token stays on the queue for another action to take.
It answers ``True`` or ``False`` and changes nothing: a guard that answers
anything else, raises, or writes a field of its node stops the run.

``Split`` routes each token to a different output port by sign. This is how a
workflow chooses by the value of a token: the choice is a node's own, made at
each firing. An ``if`` in the workflow's body cannot make it, because the body
runs once, when the network is built, before there is any token. Note that the
two guards are *exhaustive* (every value satisfies one) and *disjoint* (never
both), so ``Split`` is deterministic even though it has two actions.

``Numbers``, the source from 03, has a guard on its state: it fires as long as
it has a number left to send.

Decorator order: ``@action`` on the outside, ``@guard`` directly above the
method.

Run it::

    wfpy run examples/04_guarded_actions.py
    python examples/04_guarded_actions.py

Expected output — non-negatives to P, negatives to N::

    {'P': [1, 0, 4], 'N': [-2]}

Next: 05_state.py — remembering across firings.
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
class Split:
    """Route each token to P (>= 0) or N (< 0)."""

    class Ports:
        In = Port[int](direction="in")
        P = Port[int](direction="out")
        N = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"P": 1})
    @guard(lambda self, x: x >= 0)
    def positive(self, x: int) -> int:
        return x

    @action(consumes={"In": 1}, produces={"N": 1})
    @guard(lambda self, x: x < 0)
    def negative(self, x: int) -> int:
        return x


@workflow(inputs={}, outputs={"P": int, "N": int})
def splitting() -> None:
    stream = Numbers(values=[1, -2, 0, 4])
    split = Split()
    connect(stream.Out, split.In)
    connect(split.P, "P")
    connect(split.N, "N")


if __name__ == "__main__":
    print(run(splitting))
