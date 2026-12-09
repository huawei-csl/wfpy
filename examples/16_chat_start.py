"""16 — One agent, ready to grow with the agent chat.

The smallest agent workflow: a ticket goes in, a one-sentence summary comes
out. It is the starting point of the agent chat of wfpy-ide. Open its
diagram, open the chat and ask, for example::

    Add an agent named translate that reads the summary's output and
    translates it into French.

The chat agent adds the node and its connection, and the Python source
follows. `git checkout` this file to start again.

`transport="mock"` keeps it offline: the agent returns its canned summary.

Run it::

    wfpy run examples/16_chat_start.py --input "In=My order came two weeks late"
    python examples/16_chat_start.py

Expected output::

    {'Out': ['The order arrived two weeks late.']}

Next: 17_writer_critic.py — two agents in a loop.
"""

from wfpy import Port, agent, connect, run, workflow


@agent(prompt="Summarize the ticket in one sentence.", transport="mock",
       mock_outputs={"Out": "The order arrived two weeks late."}, stateful=False)
class Summary:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@workflow(inputs={"In": str}, outputs={"Out": str})
def ticket_summary() -> None:
    summary = Summary()
    connect("In", summary.In)
    connect(summary.Out, "Out")


if __name__ == "__main__":
    print(run(ticket_summary, inputs={"In": "My order came two weeks late"}))
