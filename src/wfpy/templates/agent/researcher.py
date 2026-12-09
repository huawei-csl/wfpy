"""Researcher
Answers a question with the tools of the agent it runs on: web, files, its MCP servers.
"""
from wfpy import File, Port, agent


@agent(
    prompt=(
        "Answer the question in inputs.In. Use your tools to find sources: the "
        "web, the files of the project and the MCP servers you have. Write a "
        "Markdown report: the answer first, then the evidence, each claim with "
        "its source (a URL or a file path). Say what you could not find."
    ),
    transport="acp",
    cli_tools_mode="native",
    stateful=False,
)
class Researcher:
    class Ports:
        In = Port[str](direction="in")
        Report = Port[File](direction="out", ext=".md")
