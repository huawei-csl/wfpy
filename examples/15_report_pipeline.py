"""15 — A larger graph: fan out, join, chain, and join again.

Eleven nodes that put the earlier shapes together. A plan fans out to three
researchers running side by side (10), the `Notes` task joins them, a chain
of four agents turns the notes into polished text while a fifth makes the
figures, and `Publish` joins text and figures into the report.

Nothing here is new to the runtime. The example is sized for the layouts of
wfpy-ide: right-click the canvas and try **Layout** > Default, Compact,
Serpentine Mesh, Untangled and Free Ports on the same graph.

`transport="mock"` keeps it offline: each agent returns its canned answer.

Run it::

    wfpy run examples/15_report_pipeline.py --input "In=dataflow workflows"
    python examples/15_report_pipeline.py

Expected output::

    {'Out': ['A polished report on the question.\\nFigure 1: tokens per agent.']}

Next: 16_chat_start.py — a one-agent workflow to grow with the agent chat.
"""

from wfpy import Port, action, agent, connect, run, task, workflow


@agent(prompt="Turn the topic into three research questions.", transport="mock",
       mock_outputs={"Out": "Three questions on the topic."}, stateful=False)
class Plan:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Answer the questions from the web.", transport="mock",
       mock_outputs={"Out": "What the web says."}, stateful=False)
class Search:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Answer the questions from papers.", transport="mock",
       mock_outputs={"Out": "What the papers say."}, stateful=False)
class Papers:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Answer the questions from code repositories.", transport="mock",
       mock_outputs={"Out": "What the code says."}, stateful=False)
class Repos:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@task
class Notes:
    """Join the three findings into one set of notes."""

    class Ports:
        Web = Port[str](direction="in")
        Papers = Port[str](direction="in")
        Code = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Web": 1, "Papers": 1, "Code": 1}, produces={"Out": 1})
    def merge(self, web: str, papers: str, code: str) -> str:
        return "\n".join([web, papers, code])


@agent(prompt="Outline a report from the notes.", transport="mock",
       mock_outputs={"Out": "An outline."}, stateful=False)
class Outline:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Write the report from the outline.", transport="mock",
       mock_outputs={"Out": "A draft report."}, stateful=False)
class Draft:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Check every fact of the draft against the notes.", transport="mock",
       mock_outputs={"Out": "A checked report."}, stateful=False)
class Check:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Polish the text for a reader new to the topic.", transport="mock",
       mock_outputs={"Out": "A polished report on the question."}, stateful=False)
class Polish:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Make the figures the notes call for.", transport="mock",
       mock_outputs={"Out": "Figure 1: tokens per agent."}, stateful=False)
class Figures:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@task
class Publish:
    """Put the text and the figures together."""

    class Ports:
        Text = Port[str](direction="in")
        Figures = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Text": 1, "Figures": 1}, produces={"Out": 1})
    def publish(self, text: str, figures: str) -> str:
        return text + "\n" + figures


@workflow(inputs={"In": str}, outputs={"Out": str})
def report_pipeline() -> None:
    plan = Plan()
    search = Search()
    papers = Papers()
    repos = Repos()
    notes = Notes()
    outline = Outline()
    draft = Draft()
    check = Check()
    polish = Polish()
    figures = Figures()
    publish = Publish()
    connect("In", plan.In)
    connect(plan.Out, search.In)
    connect(plan.Out, papers.In)
    connect(plan.Out, repos.In)
    connect(search.Out, notes.Web)
    connect(papers.Out, notes.Papers)
    connect(repos.Out, notes.Code)
    connect(notes.Out, outline.In)
    connect(outline.Out, draft.In)
    connect(draft.Out, check.In)
    connect(check.Out, polish.In)
    connect(notes.Out, figures.In)
    connect(polish.Out, publish.Text)
    connect(figures.Out, publish.Figures)
    connect(publish.Out, "Out")


if __name__ == "__main__":
    print(run(report_pipeline, inputs={"In": "dataflow workflows"}))
