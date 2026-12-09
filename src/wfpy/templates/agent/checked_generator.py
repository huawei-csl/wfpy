"""Checked generator
Writes a file from a spec and repairs it until a check passes (here: it compiles).
"""
import sys

from wfpy import File, Port, agent


@agent(
    prompt=(
        "Write the Python module that the spec in inputs.In describes. Give the "
        "whole file as the value of Code, with no fences and no prose."
    ),
    transport="acp",
    cli_tools_mode="native",
    output_validators=[
        {
            "cmd": sys.executable,
            "args": ["-m", "py_compile", "{file}"],
            "ports": ["Code"],
            "max_repair_attempts": 3,
        }
    ],
)
class Generator:
    """Swap the check for your compiler, linter or tests. It gets the file as {file}."""

    class Ports:
        In = Port[str](direction="in")
        Code = Port[File](direction="out", ext=".py")
