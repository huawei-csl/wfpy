"""Blank agent
One text input, one text output, and a prompt to write.
"""
from wfpy import Port, agent


@agent(
    prompt="Do what the request in inputs.In asks. Reply with the result only.",
    transport="acp",
)
class Agent:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
