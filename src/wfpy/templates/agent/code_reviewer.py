"""Code reviewer
Reviews a source file and writes a Markdown review, reading the project around it.
"""
from wfpy import File, Port, agent


@agent(
    prompt=(
        "Review the source file in fileInputs.Source. Read the files around it "
        "in the project when you need them, and change none. List the problems "
        "that matter most first: bugs, then risky behaviour, then readability. "
        "For each, give the line, what is wrong and the fix. Write the review "
        "in Markdown."
    ),
    transport="acp",
    cli_tools_mode="native",
    stateful=False,
)
class CodeReviewer:
    class Ports:
        Source = Port[File](direction="in")
        Review = Port[File](direction="out", ext=".md")
