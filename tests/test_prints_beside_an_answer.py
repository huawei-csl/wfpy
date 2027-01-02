"""A command whose stdout is its answer keeps it whole: what the person's file
prints while it is imported and its graph is built goes to stderr.

A ``print`` at the top of a workflow's file, or in its body, was written before
the JSON of ``wfpy plan``, and an editor could not read the drawing.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

#: Each way a file prints: by `print`, past `sys.stdout`, straight to the
#: descriptor, through a program it starts, and by a stream put in stdout's place.
FLOW = """import io, os, subprocess, sys
from wfpy import connect, workflow

print("said at the top", flush=True)
print("said past stdout", file=sys.__stdout__, flush=True)
os.write(1, b"said to the descriptor\\n")
subprocess.run([sys.executable, "-c", "print('said by a program')"], check=True)
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
print("said by a stream of its own", flush=True)


@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow():
    print("said in the body", flush=True)
    connect("Text", "Result")
"""
SAID = {
    "said at the top",
    "said past stdout",
    "said to the descriptor",
    "said by a program",
    "said by a stream of its own",
    "said in the body",
}


def _wfpy(file: Path, *command: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "wfpy.cli", *command],
        cwd=file.parent,
        env=dict(os.environ),
        capture_output=True,
        text=True,
        timeout=120,
    )


@pytest.fixture
def file(tmp_path: Path) -> Path:
    file = tmp_path / "printing_flow.py"
    file.write_text(FLOW, encoding="utf-8")
    return file


@pytest.mark.parametrize(
    "command",
    [
        ("plan", "printing_flow.py", "--format", "graph"),
        ("plan", "printing_flow.py"),
        ("models", "needed", "printing_flow.py", "--json"),
    ],
    ids=["graph", "plan", "models-needed"],
)
def test_an_answer_on_stdout_holds_no_print_of_the_file(
    file: Path, command: tuple[str, ...]
) -> None:
    done = _wfpy(file, *command)
    assert done.returncode == 0, done.stderr
    assert isinstance(json.loads(done.stdout), dict)
    assert SAID <= set(done.stderr.splitlines())


def test_a_file_that_does_not_import_prints_beside_its_drawing(file: Path) -> None:
    file.write_text('print("said at the top")\nimport not_there\n' + FLOW, encoding="utf-8")
    done = _wfpy(file, "plan", file.name, "--format", "graph", "--best-effort")
    assert json.loads(done.stdout)["partial"] is True
    assert "said at the top" in done.stderr.splitlines()


@pytest.mark.parametrize(
    "command",
    [
        ("plan", "printing_flow.py", "--format", "graph", "--output", "flow.json"),
        ("run", "printing_flow.py", "-i", "Text=a"),
    ],
    ids=["a-plan-in-a-file", "a-run"],
)
def test_where_stdout_is_no_answer_a_print_stays_on_it(
    file: Path, command: tuple[str, ...]
) -> None:
    done = _wfpy(file, *command)
    assert done.returncode == 0, done.stderr
    assert SAID <= set(done.stdout.splitlines())
    assert not SAID & set(done.stderr.splitlines())
