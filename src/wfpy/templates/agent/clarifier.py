"""Clarifier
Turns a rough request into a complete brief, asking the user what only they can decide.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "inputs.In is a rough request. Find what it leaves open that only the "
        "user can decide: the audience, the scope, the format, a deadline. Ask "
        "about each with the ask_user tool, one short question at a time, with "
        "choices when the answer is one of a few. Ask at most three questions; "
        "if the user does not answer, choose and say so. Reply with the complete "
        "brief: the request and every answer."
    ),
    transport="acp",
    ask_user=True,
    stateful=False,
)
class Clarifier:
    class Ports:
        In = Port[str](direction="in")
        Brief = Port[str](direction="out")
