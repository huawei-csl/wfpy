"""A workflow input given as text is read by the type the workflow declares.

`wfpy run -i Name=value` used to turn a value that names an existing file or
folder into its absolute path, and one that looks like a number into a number,
whatever the input's type: a prompt `inputs` became the path of the folder
`inputs/`, a prompt `1.5` the float 1.5. Now a `str` input is the text as
typed, a `File` input a path, a number, a `bool`, a list or a dict is read as
one and refused when it is not, and an input of no such type is read as
before. `run(inputs=...)` reads a text value the same way, so the command and
the library agree.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional

import pytest

from wfpy import File, Port, action, connect, run, task, workflow


@task
class Echo:
    """The value it is given, with its type, as text."""

    class Ports:
        In = Port[object](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: object) -> str:
        return f"{type(value).__name__}:{value!r}"


def _flow(declared: Any) -> Any:
    @workflow(inputs={"X": declared}, outputs={"Out": str})
    def flow() -> None:
        echo = Echo()
        connect("X", echo.In)
        connect(echo.Out, "Out")

    return flow


@pytest.mark.parametrize(
    ("declared", "text", "value"),
    [
        (str, "inputs", "inputs"),
        (str, "1.5", "1.5"),
        (str, "42", "42"),
        (str, '{"a": 1}', '{"a": 1}'),
        (Optional[str], "7", "7"),
        (int, "42", 42),
        (int, " -3 ", -3),
        (float, "1.5", 1.5),
        (float, "2", 2.0),
        (bool, "true", True),
        (bool, "No", False),
        (list, '["a", 1]', ["a", 1]),
        (list[str], '["a"]', ["a"]),
        (dict, '{"a": 1}', {"a": 1}),
        (File(ext=".txt"), "1.5", "1.5"),
        (File, "no such file", "no such file"),
        # No type wfpy reads: as before, a number is a number.
        (object, "42", 42),
        (Any, "1.5", 1.5),
    ],
)
def test_a_text_is_read_by_the_declared_type(declared: Any, text: str, value: Any) -> None:
    from wfpy.cli import _input_from_text

    got = _input_from_text("X", text, _flow(declared)._wfpy_workflow)
    assert got == value and type(got) is type(value)


def test_a_file_input_that_names_a_file_is_its_absolute_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from wfpy.cli import _input_from_text

    monkeypatch.chdir(tmp_path)
    (tmp_path / "inputs").mkdir()
    for declared in (File, File(ext=".txt")):
        got = _input_from_text("X", "inputs", _flow(declared)._wfpy_workflow)
        assert got == str(tmp_path / "inputs")
    # A str input that names the same folder is the text.
    assert _input_from_text("X", "inputs", _flow(str)._wfpy_workflow) == "inputs"


@pytest.mark.parametrize(
    ("declared", "text", "said"),
    [
        (int, "1.5", "declared int: '1.5' is not an integer"),
        (int, "true", "declared int: 'true' is not an integer"),
        (float, "abc", "declared float: 'abc' is not a number"),
        (
            bool,
            "maybe",
            "declared bool: 'maybe' is not true or false (yes or no, on or off, 1 or 0)",
        ),
        (list, '{"a": 1}', "declared list: '{\"a\": 1}' is not a JSON list"),
        (dict, "[1]", "declared dict: '[1]' is not a JSON object"),
    ],
)
def test_a_text_that_is_not_of_its_type_is_refused_naming_the_input(
    declared: Any, text: str, said: str, tmp_path: Path
) -> None:
    from wfpy.cli import _input_from_text

    flow = _flow(declared)
    with pytest.raises(ValueError) as cli:
        _input_from_text("X", text, flow._wfpy_workflow)
    assert str(cli.value) == f"input 'X' of workflow 'flow' is {said}"
    # run() refuses the same text with the same words, before it makes a folder.
    with pytest.raises(ValueError) as library:
        run(flow, {"X": text}, out_dir=tmp_path / "out", run_id="r")
    assert str(library.value) == str(cli.value)
    assert not (tmp_path / "out").exists()


def test_run_reads_a_text_as_the_command_does_and_keeps_any_other_value(tmp_path: Path) -> None:
    assert run(_flow(int), {"X": "42"}, out_dir=tmp_path, run_id="a")["Out"] == ["int:42"]
    assert run(_flow(str), {"X": "1.5"}, out_dir=tmp_path, run_id="b")["Out"] == ["str:'1.5'"]
    # A value that is no text is the caller's, as given.
    assert run(_flow(str), {"X": 1.5}, out_dir=tmp_path, run_id="c")["Out"] == ["float:1.5"]
    assert run(_flow(float), {"X": 2}, out_dir=tmp_path, run_id="d")["Out"] == ["int:2"]


_COMMAND_FLOW = """
from wfpy import File, Port, action, connect, task, workflow


@task
class Echo:
    class Ports:
        In = Port[object](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: object) -> str:
        return f"{type(value).__name__}:{value!r}"


@workflow(inputs={"Prompt": str}, outputs={"Out": str})
def prompt() -> None:
    echo = Echo()
    connect("Prompt", echo.In)
    connect(echo.Out, "Out")


@workflow(inputs={"Steps": int}, outputs={"Out": str})
def steps() -> None:
    echo = Echo()
    connect("Steps", echo.In)
    connect(echo.Out, "Out")
"""


def _wfpy(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *args],
        capture_output=True,
        text=True,
        cwd=cwd,
        timeout=120,
    )


def test_wfpy_run_gives_a_str_input_the_text_typed(tmp_path: Path) -> None:
    """The reproduction of the fault: typed in a folder that has `inputs/`,
    `-i Prompt=inputs` gave the prompt the folder's absolute path, and
    `-i Prompt=1.5` the float 1.5."""
    (tmp_path / "flow.py").write_text(_COMMAND_FLOW)
    (tmp_path / "inputs").mkdir()
    out = tmp_path / "out"
    for run_id, text, echoed in (("a", "inputs", "str:'inputs'"), ("b", "1.5", "str:'1.5'")):
        done = _wfpy(
            tmp_path,
            "run",
            "flow.py",
            "-w",
            "prompt",
            "-i",
            f"Prompt={text}",
            "--out-dir",
            str(out),
            "--run-id",
            run_id,
        )
        assert done.returncode == 0, done.stderr
        assert f"Out: {echoed}" in done.stdout
        record = json.loads((out / run_id / "run.wf-run.json").read_text())
        assert record["inputs"] == {"Prompt": text}


def test_wfpy_run_refuses_a_text_that_is_not_of_its_type_without_a_traceback(
    tmp_path: Path,
) -> None:
    (tmp_path / "flow.py").write_text(_COMMAND_FLOW)
    done = _wfpy(
        tmp_path,
        "run",
        "flow.py",
        "-w",
        "steps",
        "-i",
        "Steps=many",
        "--out-dir",
        str(tmp_path / "out"),
        "--run-id",
        "r",
    )
    assert done.returncode == 1
    assert done.stderr.strip().splitlines() == [
        "Error: input 'Steps' of workflow 'steps' is declared int: 'many' is not an integer"
    ]
    assert not (tmp_path / "out" / "r").exists()
