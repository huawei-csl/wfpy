"""17 — A writer and a critic in a loop.

12 closed its loop with a deterministic task. Here both sides are agents: a
`Writer` drafts, a `Critic` reviews the draft against the brief, and the
`Editor` task sits between them. It keeps the brief and the last draft as
state (05), sends each draft to the critic, and sends the notes of the
critic back to the writer, until the critic answers APPROVED. Two
parameters bound the loop: it makes at least `min_rounds` drafts and at
most `rounds`, each reviewed once, so it ends whatever the critic says (08).
What the critic says has two exits, an action for each, and their guards (04)
ask one question, `done`: `publish` gives the draft, `revise` sends the notes
back. A third guard holds a second brief on its queue until the first one has
given its `Final`.

The two feedback edges, `editor.ToWriter → writer.In` and
`editor.ToCritic → critic.In`, run against the flow, and wfpy-ide draws them
in their own colour.

`transport="mock"` keeps it offline: the writer returns a fixed haiku and the
critic approves it, so the editor asks for the one revision `min_rounds=2`
requires and then publishes. With a real model on both agents, for example
`transport="acp", connector="opencode", model="ollama/qwen4:latest"`, the
critic sends back what falls short of the brief.

Run it::

    wfpy run examples/17_writer_critic.py --input "Brief=A haiku on dataflow tokens, strict 5-7-5"
    python examples/17_writer_critic.py

Expected output::

    {'Final': ['Tokens drift and flow,\\ncarried through the waiting ports,\\ndata finds its way.']}

This is the last tutorial example. The `advanced/` folder holds workflows
that write workflows.
"""

from wfpy import Port, action, agent, connect, guard, run, task, workflow

HAIKU = "Tokens drift and flow,\ncarried through the waiting ports,\ndata finds its way."


@agent(prompt="Write what the request asks for. Reply with the text only.",
       transport="mock", mock_outputs={"Out": HAIKU})
class Writer:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Review the text against its brief. Reply APPROVED if it meets every point "
              "of the brief; otherwise reply with the one fix it needs most.",
       transport="mock", mock_outputs={"Out": "APPROVED"})
class Critic:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


def approves(notes: str) -> bool:
    return notes.strip().upper().startswith("APPROVED")


@task
class Editor:
    """Send the brief to the writer, each draft to the critic, and the notes back to the writer."""

    rounds: int  # parameter: the most drafts
    min_rounds: int  # parameter: the fewest drafts
    brief: str = ""
    draft: str = ""
    round: int = 0
    busy: bool = False

    class Ports:
        Brief = Port[str](direction="in")
        Draft = Port[str](direction="in")
        Notes = Port[str](direction="in")
        ToWriter = Port[str](direction="out")
        ToCritic = Port[str](direction="out")
        Final = Port[str](direction="out")

    @action(consumes={"Brief": 1}, produces={"ToWriter": 1})
    @guard(lambda self, brief: not self.busy)
    def start(self, brief: str) -> str:
        self.brief = brief
        self.draft = ""
        self.round = 0
        self.busy = True
        return brief

    @action(consumes={"Draft": 1}, produces={"ToCritic": 1})
    def review(self, draft: str) -> str:
        self.draft = draft
        self.round += 1
        return f"Brief: {self.brief}\n\nText:\n{draft}"

    def done(self, notes: str) -> bool:
        """Whether the draft these notes are about is the last one."""
        approved = approves(notes) and self.round >= self.min_rounds
        return approved or self.round >= self.rounds

    @action(consumes={"Notes": 1}, produces={"Final": 1})
    @guard(lambda self, notes: self.done(notes))
    def publish(self, notes: str) -> str:
        self.busy = False
        return self.draft

    @action(consumes={"Notes": 1}, produces={"ToWriter": 1})
    @guard(lambda self, notes: not self.done(notes))
    def revise(self, notes: str) -> str:
        fix = "Make it sharper without breaking the brief." if approves(notes) else notes
        return f"{self.brief}\n\nRevise this draft:\n{self.draft}\n\nFix: {fix}"


@workflow(inputs={"Brief": str}, outputs={"Final": str})
def writer_critic() -> None:
    editor = Editor(rounds=3, min_rounds=2)
    writer = Writer()
    critic = Critic()
    connect("Brief", editor.Brief)
    connect(editor.ToWriter, writer.In)
    connect(writer.Out, editor.Draft)
    connect(editor.ToCritic, critic.In)
    connect(critic.Out, editor.Notes)
    connect(editor.Final, "Final")


if __name__ == "__main__":
    print(run(writer_critic, inputs={"Brief": "A haiku on dataflow tokens, strict 5-7-5"}))
