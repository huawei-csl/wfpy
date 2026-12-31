"""12 — Generate, check, and revise until good.

The pattern people most want from agent orchestration: produce a candidate,
check it, and if it falls short, send it back for another pass — a feedback
loop. This is the feedback edge from 08, now seeded by an agent.

A `Drafter` agent proposes an initial candidate (here, a quality score). The
`Refine` task takes it into the loop, and each pass has two exits, an action
for each with a guard (04) that says which one it is: below the bar, `improve`
raises the score and feeds it back; once the bar is met, `finish` emits the
result. An action sends a value on every port it produces, so what goes one
way or the other is two actions, never one that returns nothing for a port.
The loop **self-terminates** (08: no backpressure, so it must), because the
score strictly rises to the target.

The agent seeds the loop; the refinement step here is a deterministic task so
the example is reproducible. In a real workflow the refiner is itself an
`@agent` re-drafting from the critique — the wiring is identical.

`transport="mock"` keeps it offline: the `Drafter` returns a fixed starting
score.

Run it::

    wfpy run examples/12_repair_loop.py --input "Brief=write a haiku about autumn"
    python examples/12_repair_loop.py

Expected output — seeded at 3, refined to the bar of 8::

    {'Final': [8]}

From here, swap any `transport="mock"` agent for a real one (`"http"` with an
API key, or a CLI backend) — the graphs do not change. 17 closes the same loop
with an agent on both sides.

Next: 13_nested_workflows.py — a workflow as a node of another workflow.
"""

from wfpy import Port, action, agent, connect, guard, run, task, workflow


@agent(prompt="Draft an answer to the brief and rate its quality from 1 to 10.",
       transport="mock", mock_outputs={"Score": 3}, stateful=False)
class Drafter:
    class Ports:
        Brief = Port[str](direction="in")
        Score = Port[int](direction="out")


@task
class Refine:
    """Raise the score until it meets `target`, then finish."""

    target: int  # parameter

    class Ports:
        Start = Port[int](direction="in")  # the agent's initial score
        Back = Port[int](direction="in")  # the fed-back score
        Again = Port[int](direction="out")  # wired back into Back
        Final = Port[int](direction="out")

    @action(consumes={"Start": 1}, produces={"Again": 1})
    def begin(self, score: int) -> int:
        return score  # into the loop, where the guards decide

    @action(consumes={"Back": 1}, produces={"Again": 1})
    @guard(lambda self, score: score < self.target)
    def improve(self, score: int) -> int:
        return score + 1

    @action(consumes={"Back": 1}, produces={"Final": 1})
    @guard(lambda self, score: score >= self.target)
    def finish(self, score: int) -> int:
        return score


@workflow(inputs={"Brief": str}, outputs={"Final": int})
def refine_until_good() -> None:
    drafter = Drafter()
    refine = Refine(target=8)

    connect("Brief", drafter.Brief)
    connect(drafter.Score, refine.Start)
    connect(refine.Again, refine.Back)  # feedback edge
    connect(refine.Final, "Final")


if __name__ == "__main__":
    print(run(refine_until_good, inputs={"Brief": "write a haiku about autumn"}))
