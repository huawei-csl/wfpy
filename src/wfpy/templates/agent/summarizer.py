"""Summarizer
Text in, shorter text out, each input on its own. Also for translating or rewriting.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "Summarize the text in inputs.In in at most three sentences. Keep names, "
        "numbers and dates as written. Reply with the summary only."
    ),
    transport="acp",
    stateful=False,
)
class Summarizer:
    """Summarizes each text on its own, with no memory of the ones before."""

    class Ports:
        In = Port[str](direction="in")
        Summary = Port[str](direction="out")
