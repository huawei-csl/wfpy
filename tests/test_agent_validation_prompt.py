"""What an agent that checks its own output is told (ACP, CLI).

The instructions name, for each check, the port it checks and the file the
agent saves that output to: the port's name with the port's extension, in
the agent's working directory. They said "the kernel" and `kernel.cpp` for
every agent, so an agent asked for a Python module was told to run
`py_compile` on `kernel.cpp`.
"""

from __future__ import annotations

import shlex
import subprocess
import sys
from pathlib import Path

from wfpy import File, Port, agent
from wfpy._agent_validation_runtime import construct_agent_validation_prompt
from wfpy.core import AgentOutputValidator


@agent(prompt="Write it.", transport="acp")
class Generator:
    class Ports:
        In = Port[str](direction="in")
        Code = Port[File](direction="out", ext=".py")
        Notes = Port[File](direction="out", ext=".md")
        Summary = Port[str](direction="out")


OUTPUTS = Generator._wfpy_meta.output_ports  # type: ignore[attr-defined]


def _prompt(work_dir: Path, *validators: AgentOutputValidator) -> str:
    return construct_agent_validation_prompt(
        original_prompt="Write it.",
        validators=list(validators),
        max_attempts=3,
        output_ports=OUTPUTS,
        work_dir=str(work_dir),
    )


def _command_for(prompt: str, port: str) -> str:
    """The command the prompt gives for `port`: the fenced block under its line."""
    after = prompt.split(f"Output `{port}`, saved as ", 1)[1]
    return after.split("```sh\n", 1)[1].split("\n```", 1)[0]


def test_each_check_names_its_port_and_the_file_of_that_port(tmp_path: Path) -> None:
    compile_check = AgentOutputValidator(
        cmd=sys.executable, args=["-m", "py_compile", "{file}"], ports=["Code"]
    )
    prompt = _prompt(tmp_path, compile_check)
    code_file = tmp_path.resolve() / "Code.py"
    assert f"Output `Code`, saved as `{code_file}`:" in prompt
    assert shlex.split(_command_for(prompt, "Code")) == [
        sys.executable, "-m", "py_compile", str(code_file)
    ]
    assert "kernel" not in prompt.lower()
    assert "Fix the output to address the issues" in prompt
    # Only the port the check names.
    assert "`Notes`" not in prompt


def test_a_check_that_names_no_port_checks_every_file_port(tmp_path: Path) -> None:
    prompt = _prompt(tmp_path, AgentOutputValidator(cmd="wc", args=["-c", "{file}"]))
    assert f"`{tmp_path.resolve() / 'Code.py'}`" in prompt
    assert f"`{tmp_path.resolve() / 'Notes.md'}`" in prompt
    # A text port is no file to check.
    assert "`Summary`" not in prompt


def test_the_command_is_one_shell_line_whatever_its_arguments(tmp_path: Path) -> None:
    script = "import sys\nsys.exit(0 if open(sys.argv[1]).read().strip() else 'empty file')"
    check = AgentOutputValidator(cmd=sys.executable, args=["-c", script, "{file}"], ports=["Notes"])
    prompt = _prompt(tmp_path, check)
    command = _command_for(prompt, "Notes")
    notes = tmp_path / "Notes.md"
    assert shlex.split(command) == [sys.executable, "-c", script, str(notes.resolve())]

    # The line runs in a shell as the agent runs it, and checks the file it names.
    notes.write_text("# Notes\n", encoding="utf-8")
    assert subprocess.run(command, shell=True, check=False).returncode == 0
    notes.write_text("", encoding="utf-8")
    failed = subprocess.run(command, shell=True, capture_output=True, text=True, check=False)
    assert failed.returncode != 0 and "empty file" in failed.stderr


def test_an_lsp_check_adds_no_instructions(tmp_path: Path) -> None:
    lsp = AgentOutputValidator(cmd="clangd", kind="lsp", ports=["Code"])
    assert _prompt(tmp_path, lsp) == "Write it."
