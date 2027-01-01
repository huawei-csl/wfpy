"""03 — Streams, and tasks with more than one action.

So far each task had one action. A task may have **several** — and more than one
can be ready to fire at the same moment. When that happens the model does not
say which fires first: the choice is **nondeterministic**. (This runtime breaks
ties by action-declaration order, but you should not rely on that; a
deterministic order is what schedules and priorities are for — see 06 and 07.)

``Merge`` copies whichever input has a token to a shared output. With tokens
waiting on *both* inputs, either action could fire, so the interleaving of the
output stream is not specified — only that every token comes through.

This example also needs a **stream** of tokens rather than a single value.
``run(inputs=...)`` seeds one token per port; several tokens come from a node
that sends them. ``Numbers`` is such a node, a **source**: it has no input port,
and each of its firings sends the next number of its list. Two of them feed the
two inputs here. Its ``@guard`` says whether there is one more number to send,
and ``_sent`` counts those already sent: 04 explains guards, 05 state, and 08
sources.

A ``for`` in the workflow's body would not do this. The body is plain Python and
runs once, when the network is built, so a ``for`` there makes more nodes and
connections, not more tokens.

Run it::

    wfpy run examples/03_streams_and_nondeterminism.py
    python examples/03_streams_and_nondeterminism.py

Expected output — all six tokens, in *some* order (one possibility)::

    {'Out': [1, 10, 20, 30, 2, 3]}

Next: 04_guarded_actions.py — firing conditions on token values.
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
class Merge:
    """Two actions, one output — a nondeterministic merge of two streams."""

    class Ports:
        A = Port[int](direction="in")
        B = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"A": 1}, produces={"Out": 1})
    def from_a(self, x: int) -> int:
        return x

    @action(consumes={"B": 1}, produces={"Out": 1})
    def from_b(self, x: int) -> int:
        return x


@workflow(inputs={}, outputs={"Out": int})
def merging() -> None:
    stream_a = Numbers(values=[1, 2, 3])
    stream_b = Numbers(values=[10, 20, 30])
    merge = Merge()
    connect(stream_a.Out, merge.A)
    connect(stream_b.Out, merge.B)
    connect(merge.Out, "Out")


if __name__ == "__main__":
    result = run(merging)
    print(result)
    # The order is nondeterministic; the multiset of tokens is not:
    print("all tokens:", sorted(result["Out"]))
