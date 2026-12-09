"""The workflow that 13_nested_workflows.py uses as a node: read a support ticket.

Two agents read the ticket side by side, one for its sentiment and one for a
one-line summary, and the `Brief` task joins their answers. It lives in its
own module so that 13 shows a workflow imported and used as a node.
"""

from wfpy import Port, action, agent, connect, task, workflow


@agent(prompt="Classify the sentiment of the ticket.", transport="mock",
       mock_outputs={"Out": "negative"}, stateful=False)
class Sentiment:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@agent(prompt="Summarize the ticket in one sentence.", transport="mock",
       mock_outputs={"Out": "The order arrived two weeks late."}, stateful=False)
class Summary:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@task
class Brief:
    """Join the sentiment and the summary into one line."""

    class Ports:
        Sentiment = Port[str](direction="in")
        Summary = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"Sentiment": 1, "Summary": 1}, produces={"Out": 1})
    def combine(self, sentiment: str, summary: str) -> str:
        return f"{sentiment}: {summary}"


@workflow(inputs={"In": str}, outputs={"Out": str})
def triage_ticket() -> None:
    sentiment = Sentiment()
    summary = Summary()
    brief = Brief()
    connect("In", sentiment.In)
    connect("In", summary.In)
    connect(sentiment.Out, brief.Sentiment)
    connect(summary.Out, brief.Summary)
    connect(brief.Out, "Out")
