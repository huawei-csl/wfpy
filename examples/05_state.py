"""05 — Tasks with state.

A firing can leave information behind for later firings by writing to a **state
field**. In wfpy — which is plain Python, not a compiled language — a state
field is simply an annotated field **with a default** (its initial value):

    total: int = 0      # has a default  -> state, persists across firings

Contrast with a parameter (annotated, *no* default; see 02). Fields whose name
starts with ``_`` are also state. State is where a running total lives — or, for
an agent task, its conversation history.

``Sum`` accumulates every token it consumes. Because the action body is ordinary
Python, *where* you read the field decides which value you get: reading
``self.total`` after the update emits the running sum including the current
token; reading it before would emit the sum of everything prior.

``Numbers``, the source from 03, sends four tokens, so ``Sum`` fires four times,
carrying ``total`` across firings. ``Numbers`` has state too: ``_sent`` is how it
knows which number comes next.

Run it::

    wfpy run examples/05_state.py
    python examples/05_state.py

Expected output — the running total after each token::

    {'Out': [1, 3, 6, 10]}

Next: 06_schedules.py — sequencing a task's actions with a state machine.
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
class Sum:
    """Accumulate the sum of all tokens consumed so far."""

    total: int = 0  # default -> state

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def step(self, x: int) -> int:
        self.total = self.total + x
        return self.total


@workflow(inputs={}, outputs={"Out": int})
def running_total() -> None:
    stream = Numbers(values=[1, 2, 3, 4])
    accumulator = Sum()
    connect(stream.Out, accumulator.In)
    connect(accumulator.Out, "Out")


if __name__ == "__main__":
    print(run(running_total))
