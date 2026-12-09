"""Classifier
Gives each input one of the labels the node is given, for a guard to route on.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "Classify the text in inputs.In. Answer with exactly one label from "
        "parameters.labels, written as it is there, and nothing else. If no "
        "label fits, answer with the last one."
    ),
    transport="acp",
    stateful=False,
)
class Classifier:
    """One label per input. Route on it in a @task with guards, not in the prompt."""

    labels: list[str]  # parameter: each node its own, e.g. ["bug", "feature", "other"]

    class Ports:
        In = Port[str](direction="in")
        Label = Port[str](direction="out")
