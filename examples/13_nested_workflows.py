"""13 — A workflow is a node of another workflow.

Calling a `@workflow` function inside another workflow makes it one node of
that workflow. The node has the input and output ports of the inner workflow,
and the inner graph runs inside it. Here `triage_ticket`, imported from
`triage.py` beside this file, reads a ticket with two agents and joins their
answers, and `support` uses it as a single step before a third agent drafts
the reply.

In wfpy-ide, double-click the `triage` node to open the inner workflow in
place. After a run its edges show the tokens they carried, and the
breadcrumb leads back to `support`.

`transport="mock"` keeps it offline: each agent returns its canned answer.

Run it::

    wfpy run examples/13_nested_workflows.py --input "In=My order came two weeks late"
    python examples/13_nested_workflows.py

Expected output::

    {'Out': ['Sorry for the delay, a refund is on its way.']}

Next: 14_html_report.py — an agent writes a file, and a viewer opens it.
"""

from triage import triage_ticket

from wfpy import Port, agent, connect, run, workflow


@agent(prompt="Draft a reply to the customer from the brief of the ticket.", transport="mock",
       mock_outputs={"Out": "Sorry for the delay, a refund is on its way."}, stateful=False)
class Reply:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def support() -> None:
    triage = triage_ticket()
    reply = Reply()
    connect("In", triage.In)
    connect(triage.Out, reply.In)
    connect(reply.Out, "Out")


if __name__ == "__main__":
    print(run(support, inputs={"In": "My order came two weeks late"}))
