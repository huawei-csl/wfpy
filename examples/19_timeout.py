"""19 — A limit on an answer: two actions on two ports.

A timeout needs no construct of its own. The request goes to the one who
answers, and it goes a second time, ten minutes later, to another port of the
task that waits for the answer::

    connect(requests.Out, ask.In)
    connect(requests.Out, review.Late, after=minutes(10))
    connect(ask.Out, review.Answer)

``Review`` has one action on each port, so it **chooses between ports**. In a
run that declares time it chooses **by time**: of the actions that can fire,
the one whose firing would start earliest goes, and the order of declaration
decides between two that would start together. Whichever comes first, the
answer or the limit, is therefore taken first, however late the run is and
however many workers it has.

"Earliest" is only safe when nothing earlier can still arrive on the other
port. So before it gives up on a request, ``Review`` asks the runtime what
``Ask`` can still give, and it waits while an answer could still be in time.
Nothing has to be written for that.

Here ``Ask`` answers the first request in three minutes and the second in
twenty. The first answer is taken. The second request reaches its limit
first, and its answer, which comes after all, is told to be late.

Run it::

    wfpy run examples/19_timeout.py --logical-time
    python examples/19_timeout.py

Without ``--logical-time`` the same run waits for real, twenty-three minutes.

Expected output::

    {'Out': ['request 1 answered after 0:03:00'],
     'Escalated': ['request 2 has no answer after 0:10:00']}
"""

from datetime import datetime
from typing import Any

from wfpy import Port, action, connect, guard, minutes, run, task, workflow


@task
class Requests:
    """Two requests, both made at the start of the run."""

    count: int = 0  # default -> state

    class Ports:
        Out = Port[tuple](direction="out")

    @action(consumes={}, produces={"Out": 1})
    @guard(lambda self: self.count < 2)
    def emit(self, ctx: Any) -> tuple[int, datetime]:
        self.count += 1
        return (self.count, ctx.time)


@task
class Ask:
    """Answer a request: the first in three minutes, the others in twenty."""

    class Ports:
        In = Port[tuple](direction="in")
        Out = Port[tuple](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1}, delay=minutes(3))
    @guard(lambda self, request: request[0] == 1)
    def quick(self, request: tuple[int, datetime]) -> tuple[int, datetime]:
        return request

    @action(consumes={"In": 1}, produces={"Out": 1}, delay=minutes(20))
    @guard(lambda self, request: request[0] != 1)
    def slow(self, request: tuple[int, datetime]) -> tuple[int, datetime]:
        return request


@task
class Review:
    """Take the answer of a request, or give up when its limit comes first."""

    answered: tuple = ()  # default -> state
    given_up: tuple = ()

    class Ports:
        Answer = Port[tuple](direction="in")
        Late = Port[tuple](direction="in")
        Out = Port[str](direction="out")
        Escalated = Port[str](direction="out")

    @action(consumes={"Answer": 1}, produces={"Out": 1})
    def take(self, answer: tuple[int, datetime], ctx: Any) -> str | None:
        number, asked = answer
        if number in self.given_up:
            return None  # the limit came first: this answer is late
        self.answered += (number,)
        return f"request {number} answered after {ctx.time - asked}"

    @action(consumes={"Late": 1}, produces={"Escalated": 1})
    def give_up(self, request: tuple[int, datetime], ctx: Any) -> str | None:
        number, asked = request
        if number in self.answered:
            return None  # answered in time: nothing to do
        self.given_up += (number,)
        return f"request {number} has no answer after {ctx.time - asked}"


@workflow(outputs={"Out": str, "Escalated": str})
def answers_with_a_limit() -> None:
    requests = Requests()
    ask = Ask()
    review = Review()
    connect(requests.Out, ask.In)
    connect(requests.Out, review.Late, after=minutes(10))
    connect(ask.Out, review.Answer)
    connect(review.Out, "Out")
    connect(review.Escalated, "Escalated")


if __name__ == "__main__":
    print(run(answers_with_a_limit, clock="logical"))
