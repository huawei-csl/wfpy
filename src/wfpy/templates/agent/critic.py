"""Critic
Reviews a text against its brief: APPROVED, or the one fix it needs most.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "inputs.In holds a brief and a text written for it. Reply APPROVED if "
        "the text meets every point of the brief. Otherwise reply with the one "
        "fix it needs most, in one or two sentences."
    ),
    transport="acp",
)
class Critic:
    """A @task reads the verdict and bounds the rounds (wfpy example 17)."""

    class Ports:
        In = Port[str](direction="in")  # the brief and the text, in one request
        Verdict = Port[str](direction="out")
