"""Writer
Drafts what a brief asks for, and revises the draft when feedback comes back.
"""
from wfpy import Port, agent


@agent(
    prompt=(
        "Write what the request in inputs.In asks for. When the request also "
        "holds a draft and feedback on it, revise that draft: fix what the "
        "feedback names and keep everything the brief asks for. Reply with the "
        "text only."
    ),
    transport="acp",
)
class Writer:
    """Keeps its conversation (the default), so a revision reaches the same session."""

    class Ports:
        In = Port[str](direction="in")  # the brief; later the brief, the draft and the feedback
        Draft = Port[str](direction="out")
