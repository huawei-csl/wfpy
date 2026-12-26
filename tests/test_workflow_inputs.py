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
from typing import Any, Literal, Optional, Union

import pytest

from wfpy import File, Port, Resource, action, connect, run, task, workflow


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
        # No type wfpy reads: as before, a number is a number.
        (object, "42", 42),
        (Any, "1.5", 1.5),
        # The IDE gives a str input as one JSON string: decoded, as before.
        (str, '"hello world"', "hello world"),
        (
            str,
            json.dumps('a "quote", a \\ backslash,\na new line, é 😀'),
            'a "quote", a \\ backslash,\na new line, é 😀',
        ),
        (str, '"only begins with a quote', '"only begins with a quote'),
        (str, '"two" "strings"', '"two" "strings"'),
        (str, "null", "null"),
        # None for `X | None`: `null`, or the empty text unless X takes a str.
        (Optional[int], "null", None),
        (Optional[int], "", None),
        (Optional[int], "3", 3),
        (Optional[str], "", ""),
        (Optional[str], "null", None),
        # A union: the first member that reads it; never a path.
        (Union[int, str], "inputs", "inputs"),
        (Union[int, str], "7", 7),
        (Any, "inputs", "inputs"),
        (Path, "no such file", "no such file"),
        (Literal["a", "b"], "b", "b"),
        (tuple[int, str], '[1, "a"]', (1, "a")),
        (list[str], '["a", "b"]', ["a", "b"]),
        (dict[str, int], '{"a": 1}', {"a": 1}),
        (float, "1e3", 1000.0),
        (int, "+7", 7),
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
    # A `str` input that names the same folder is the text: a path is a
    # File's or a Path's reading, and that of an input of no declared type,
    # which an `Any` or `object` input is read as (as wfpy 1.4 read it).
    for other in (str, Union[int, str], Optional[str]):
        assert _input_from_text("X", "inputs", _flow(other)._wfpy_workflow) == "inputs"
    for undeclared in (Any, object, Union[int, Any]):
        got = _input_from_text("X", "inputs", _flow(undeclared)._wfpy_workflow)
        assert got == str(tmp_path / "inputs")
    assert _input_from_text("X", "inputs", _flow(Path)._wfpy_workflow) == str(tmp_path / "inputs")


_INTEGER = "an integer (ASCII digits, a sign before them)"
_NUMBER = "a finite number (ASCII digits, a decimal point, an exponent)"


@pytest.mark.parametrize(
    ("declared", "text", "said"),
    [
        (int, "1.5", f"declared int: '1.5' is not {_INTEGER}"),
        (int, "true", f"declared int: 'true' is not {_INTEGER}"),
        (int, "١٢", f"declared int: '١٢' is not {_INTEGER}"),
        (int, "1_000", f"declared int: '1_000' is not {_INTEGER}"),
        (float, "abc", f"declared float: 'abc' is not {_NUMBER}"),
        (float, "nan", f"declared float: 'nan' is not {_NUMBER}"),
        (float, "inf", f"declared float: 'inf' is not {_NUMBER}"),
        (float, "1e400", f"declared float: '1e400' is not {_NUMBER}"),
        (Optional[int], "x", f"declared int | None: 'x' is not {_INTEGER} or null"),
        (list[str], "[1, 2]", "declared list[str]: '[1, 2]' is not a JSON list of str"),
        (list[float], "[NaN]", "declared list[float]: '[NaN]' is not a JSON list of float"),
        (list[int], "[true]", "declared list[int]: '[true]' is not a JSON list of int"),
        (Literal["a", "b"], "c", "declared Literal['a', 'b']: 'c' is not one of \"a\", \"b\""),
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
        f"Error: input 'Steps' of workflow 'steps' is declared int: 'many' is not {_INTEGER}"
    ]
    assert not (tmp_path / "out" / "r").exists()


@pytest.mark.parametrize(
    "typed",
    [
        "hello world",
        'a "quote", a \\ backslash,\na new line, é 😀',
        "",
    ],
)
def test_wfpy_run_decodes_the_json_string_the_ide_gives_a_str_input(
    typed: str, tmp_path: Path
) -> None:
    """The IDE gives a `str` input as `JSON.stringify` of the text typed
    (Dialogram's `runInputValue`): the run reads the text, not its quotes."""
    (tmp_path / "flow.py").write_text(_COMMAND_FLOW)
    out = tmp_path / "out"
    done = _wfpy(
        tmp_path,
        "run",
        "flow.py",
        "-w",
        "prompt",
        "--input",
        f"Prompt={json.dumps(typed)}",
        "--out-dir",
        str(out),
        "--run-id",
        "r",
    )
    assert done.returncode == 0, done.stderr
    outputs = json.loads((out / "r" / "run.wf-run.json").read_text())["outputs"]
    assert outputs["Out"] == [f"str:{typed!r}"]


def _takes_none(declared: Any) -> bool:
    return type(None) in getattr(declared, "__args__", ())


@pytest.mark.parametrize(
    ("declared", "kind"),
    [
        (File, "file"),
        (File(ext=".txt"), "file"),
        (Resource(kind="file"), "file"),
        (Resource(kind="folder"), "folder"),
        (Optional[File], "file"),
    ],
)
def test_a_file_input_that_names_no_file_is_its_path_said_before_the_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    declared: Any, kind: str,
) -> None:  # fmt: skip
    """A file the run is to make, a folder a tool fills: the path is given,
    made absolute, and one line says nothing is there. An empty text names
    no path, and is refused."""
    from wfpy.cli import _input_from_text

    monkeypatch.chdir(tmp_path)
    got = _input_from_text("X", "no such file", _flow(declared)._wfpy_workflow)
    assert got == str(tmp_path / "no such file")
    assert capsys.readouterr().err.splitlines() == [
        f"wfpy: input 'X' names {tmp_path / 'no such file'}, where there is no {kind}; "
        "the run is given that path"
    ]
    if not _takes_none(declared):  # `X | None` reads the empty text as none
        with pytest.raises(ValueError, match=f"'' is not the path of a {kind}$"):
            _input_from_text("X", "", _flow(declared)._wfpy_workflow)


def test_run_keeps_a_file_input_s_value_as_given(tmp_path: Path) -> None:
    # run() is given the caller's value: a path it may make before the run.
    flow = _flow(File)
    assert run(flow, {"X": "later.txt"}, out_dir=tmp_path, run_id="r")["Out"] == ["str:'later.txt'"]


@pytest.mark.parametrize(
    ("declared", "text", "read"),
    [
        (str, '"a b"', "a b"),
        (Optional[str], '"a b"', "a b"),
        (Union[int, str], '"5"', "5"),
        (Literal["a", "b"], '"a"', "a"),
        (Literal["a", "b"], "a", "a"),
        (Literal[1, "a"], '"a"', "a"),
        (Literal[1, "a"], "1", 1),
        (str, '"a" "b"', '"a" "b"'),
        (Any, '"a"', "a"),
    ],
)
def test_one_whole_json_string_is_that_string(declared: Any, text: str, read: Any) -> None:
    """A text that is one whole JSON string (the IDE's ``"a b"``) is that
    string for a `str`, the `str` of a union, and a `Literal` of strings;
    an input of no declared type (`Any`) reads JSON."""
    from wfpy.cli import _input_from_text

    assert _input_from_text("X", text, _flow(declared)._wfpy_workflow) == read


@pytest.mark.parametrize(
    ("declared", "text"),
    [(Literal["a", "b"], '"c"'), (list[str], '"a"'), (int, '"5"'), (Literal[1, 2], '"1"')],
)
def test_a_json_string_is_no_other_type_s(declared: Any, text: str) -> None:
    from wfpy.cli import _input_from_text

    with pytest.raises(ValueError, match="is not"):
        _input_from_text("X", text, _flow(declared)._wfpy_workflow)


@pytest.mark.parametrize(
    ("declared", "read"),
    [
        (File, "home"),
        (File(ext=".png"), "home"),
        (Resource(kind="folder"), "home"),
        (Path, "home"),
        (Optional[File], "home"),
        (str, "typed"),
        (Resource(kind=""), "typed"),
        (Any, "home"),
        (object, "home"),
    ],
)
def test_a_leading_tilde_is_the_home_folder_for_a_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, declared: Any, read: str
) -> None:
    """A shell can leave ``~`` as typed (zsh's ``-i X=~/x.png``): an input
    declared as a path reads it as a shell would; a ``str`` is untouched;
    an input of no declared type reads it so when the path exists."""
    from wfpy.cli import _input_from_text

    home = tmp_path / "home"
    (home / "pics").mkdir(parents=True)
    (home / "pics" / "x.png").write_bytes(b"png")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.chdir(tmp_path)
    got = _input_from_text("X", "~/pics/x.png", _flow(declared)._wfpy_workflow)
    assert got == (str(home / "pics" / "x.png") if read == "home" else "~/pics/x.png")


def test_a_tilde_path_with_nothing_there_is_the_home_folder_s(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from wfpy.cli import _input_from_text

    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir(tmp_path)
    got = _input_from_text("X", "~/later.png", _flow(File)._wfpy_workflow)
    assert got == str(tmp_path / "home" / "later.png")
    # An undeclared input names nothing there: the text, as typed.
    assert _input_from_text("X", "~/later.png", _flow(Any)._wfpy_workflow) == "~/later.png"
    assert "where there is no file" in capsys.readouterr().err
