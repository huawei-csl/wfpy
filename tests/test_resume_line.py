"""The line `wfpy run` prints to resume a stopped run is a command that runs.

Every option of `wfpy run` that takes a value is printed as one word,
`--flag=value`: printed as two, a value that begins with `-`
(`--agent-cli-claude-args=--verbose`) was read again as an option, and
argparse refused the line. The workflow file and every option that is a path
are absolute, so the line runs from any folder.
"""

from __future__ import annotations

import argparse
import os
import shlex
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy import cli
from wfpy._stop_runtime import RunStopped

#: The options of `wfpy run` whose value is a path.
_PATHS = (
    "work_dir",
    "agent_tool_registry",
    "agent_tool_policy",
    "resume_chat_from",
    "elicit_socket",
    "skill_hook_policy",
    "resume_context_from",
)


def _parsed(argv: list[str], monkeypatch: pytest.MonkeyPatch) -> argparse.Namespace:
    """`argv` as `wfpy` reads it, by its own parser, `cmd_run` not called."""
    got: dict[str, argparse.Namespace] = {}
    monkeypatch.setattr(cli, "cmd_run", lambda args: got.setdefault("args", args))
    monkeypatch.setattr(sys, "argv", ["wfpy", *argv])
    cli.main()
    return got["args"]


def _value_options(monkeypatch: pytest.MonkeyPatch) -> list[argparse.Action]:
    parser = _parsed(["run", "flow.py"], monkeypatch)._run_parser
    return [
        action
        for action in parser._actions
        if action.option_strings
        and action.nargs != 0
        and not isinstance(action, argparse.BooleanOptionalAction)
        and action.dest not in ("help",)
    ]


def _a_value(action: argparse.Action) -> str:
    """A value of the option that begins with `-`, where the option takes one."""
    if action.choices:
        return str(next(iter(action.choices)))
    if action.type is int:
        return "-3"
    return "--verbose"


def _line(args: argparse.Namespace, run_dir: Path, **stop: Any) -> list[str]:
    line = cli._stopped_line(RunStopped(run_dir, **stop), args)
    return shlex.split(line.split(": ", 2)[-1])


@pytest.mark.parametrize("stop", ["once", "at-once"])
def test_every_option_with_a_value_is_read_again_as_it_was_given(
    stop: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "out" / "r"
    run_dir.mkdir(parents=True)
    options = _value_options(monkeypatch)
    argv = ["run", "flow.py"]
    for action in options:
        if action.dest in ("resume_from", "at_step", "out_dir", "input", "run_id"):
            continue
        argv.append(f"{action.option_strings[-1]}={_a_value(action)}")
    given = _parsed(argv, monkeypatch)
    # As its record says it is resumed (`resumeBy`): from its journal, or
    # from its checkpoint.
    resume_by = "journal" if stop == "at-once" else "checkpoint"
    words = _line(given, run_dir, at_once=stop == "at-once", steps=4, resume_by=resume_by)
    assert words[:2] == ["wfpy", "run"]
    again = _parsed(words[1:], monkeypatch)
    for action in options:
        if action.dest in ("resume_from", "at_step", "out_dir", "input", "run_id"):
            continue
        value = getattr(given, action.dest)
        if action.dest in _PATHS:
            value = os.path.abspath(value)
        assert getattr(again, action.dest) == value, action.dest
    assert again.file == str(tmp_path / "flow.py")
    assert again.out_dir == str(run_dir.parent)
    assert again.resume_from == str(run_dir)
    assert again.at_step is None  # a continuation, by no step


def test_the_file_and_each_path_are_absolute(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.chdir(tmp_path)
    run_dir = tmp_path / "out" / "r"
    run_dir.mkdir(parents=True)
    argv = ["run", "flows/flow.py", "--workflow=w", "-o", "out"]
    for dest in _PATHS:
        flag = "--" + dest.replace("_", "-")
        argv.append(f"{flag}=rel/{dest}")
    words = _line(_parsed(argv, monkeypatch), run_dir, resume_by="checkpoint")
    again = _parsed(words[1:], monkeypatch)
    assert again.file == str(tmp_path / "flows" / "flow.py")
    assert again.workflow == "w"
    for dest in _PATHS:
        assert getattr(again, dest) == str(tmp_path / "rel" / dest), dest
    assert all(not w.startswith("-") or "=" in w for w in words[2:]), words
    assert set(_PATHS) == cli._PATH_OPTIONS
