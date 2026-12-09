"""Blank agent
One text input, one text output, and a prompt to write.
"""
from wfpy import Port, agent


@agent(
    prompt="Do what the request you are given asks.",
    transport="acp",
)
class Agent:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
