"""A rename or a deletion of a port, and the words that name it in the text of
its class's decorator: a tool's command, an agent's `mock_outputs` and the
`ports` of what checks its outputs.

An edit changes the words it can, in the same step, and is refused at the
line of one it cannot: never `ok` with the old word left.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy.cli import _find_workflows, _load_module
from wfpy.sidecar import _handle_request

HEAD = """
import sys

from wfpy import File, Port, agent, connect, tool, workflow
"""

FLOW = """

@workflow(inputs={"Given": File}, outputs={"Said": File})
def flow():
    c = CLASS()
    connect("Given", c.A)
    connect(c.B, "Said")
"""

COPY = """

@tool(cmd="cp", args=["{in.A}", "{out.B}"])
class Copy:
    class Ports:
        A = Port[File](direction="in")
        B = Port[File](direction="out", ext=".txt")
"""


def _file(folder: Path, text: str, name: str = "edited.py") -> Path:
    path = folder / name
    path.write_text(text, encoding="utf-8")
    return path


def _edit(path: Path, op: str, **args: Any) -> Any:
    return _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})


def _rename(path: Path, port: str, new: str, entity: str = "Copy", **args: Any) -> Any:
    return _edit(path, "renamePort", entity=entity, portName=port, newValue=new, **args)


def _refused(path: Path, answer: Any, line: int, *words: str) -> dict[str, Any]:
    assert answer.status == "error", answer
    said, diagnostic = str(answer.message), dict(answer.diagnostic or {})
    assert (diagnostic["code"], diagnostic["line"]) == ("port_used_by_name", line), answer
    assert f"line {line}" in said
    for word in words:
        assert word in said
    return diagnostic


def _line(text: str, start: str) -> int:
    (found,) = [n for n, line in enumerate(text.splitlines(), 1) if line.startswith(start)]
    return found


def _delivers(folder: Path, path: Path, given: str = "text") -> None:
    source = folder / "given.txt"
    source.write_text(given, encoding="utf-8")
    flow = _find_workflows(_load_module(str(path)))["flow"]
    out = run(flow, {"Given": str(source)}, out_dir=folder / "out")
    assert [Path(str(value)).read_text() for value in out["Said"]] == [given]


# --- a tool's command, renamed ----------------------------------------------


COMMANDS = {
    "a list": ('args=["{in.A}", "{out.B}"]', 'args=["{in.Doc}", "{out.Made}"]'),
    "a tuple": ('args=("{in.A}", "{out.B}")', 'args=("{in.Doc}", "{out.Made}")'),
    "raw, and in parts": (
        """args=[r'{in.A}', "" '{out.B}']""",
        """args=[r'{in.Doc}', "" '{out.Made}']""",
    ),
    "laid out over lines, with comments": (
        'args=[\n    "{in.A}",  # the input {in.A}\n    "{out.B}",\n]',
        'args=[\n    "{in.Doc}",  # the input {in.A}\n    "{out.Made}",\n]',
    ),
    "beside what names no port": (
        'args=[*FLAGS, "{in.A}", TARGET, "{out.B}"]',
        'args=[*FLAGS, "{in.Doc}", TARGET, "{out.Made}"]',
    ),
}


@pytest.mark.parametrize(("written", "renamed"), COMMANDS.values(), ids=COMMANDS.keys())
def test_a_tool_s_command_is_renamed_with_its_port(
    tmp_path: Path, written: str, renamed: str
) -> None:
    constants = '\nFLAGS = ["-f"]\nTARGET = "--"\n' if "FLAGS" in written else ""
    text = HEAD + constants + COPY.replace('args=["{in.A}", "{out.B}"]', written)
    path = _file(tmp_path, text + FLOW.replace("CLASS", "Copy"))

    assert _rename(path, "A", "Doc").status == "ok"
    assert _rename(path, "B", "Made").status == "ok"

    edited = path.read_text(encoding="utf-8")
    assert f'@tool(cmd="cp", {renamed})' in edited
    assert "connect(c.Made" in edited
    if "TARGET" not in written:
        _delivers(tmp_path, path)


SIDES = """

@tool(cmd="{in.A}", args=["{in.A}={in.A}", "{out.A}", "{in.B}", "{param.A}", "{in}", "in.A"])
class Copy:
    A: str

    class Ports:
        A = Port[File](direction="in")
        B = Port[File](direction="in")
        C = Port[File](direction="out", name="A")
"""


def test_only_the_words_of_the_port_are_renamed(tmp_path: Path) -> None:
    """The program is a part of the command, `{out.A}` is another port."""
    path = _file(tmp_path, HEAD + SIDES)
    assert _rename(path, "A", "Doc").status == "ok"
    decorator = next(line for line in path.read_text().splitlines() if line.startswith("@tool"))
    assert decorator == (
        '@tool(cmd="{in.Doc}", '
        'args=["{in.Doc}={in.Doc}", "{out.A}", "{in.B}", "{param.A}", "{in}", "in.A"])'
    )


NAMED = """

@tool(cmd="cp", args=["WORD", "{out.B}"])
class Copy:
    class Ports:
        A = Port[File](direction="in", name="Text")
        B = Port[File](direction="out", ext=".txt")
"""


@pytest.mark.parametrize(
    ("word", "after"), [("{in.A}", "{in.Doc}"), ("{in.Text}", "{in.Text}")], ids=["attr", "name"]
)
def test_the_name_of_a_port_stays_as_its_attribute_is_renamed(
    tmp_path: Path, word: str, after: str
) -> None:
    text = HEAD + NAMED.replace("WORD", word) + FLOW.replace("CLASS", "Copy")
    path = _file(tmp_path, text)
    assert _rename(path, "A", "Doc").status == "ok"
    assert f'args=["{after}", "{{out.B}}"]' in path.read_text()
    _delivers(tmp_path, path)


SPELLED = {
    "another name": ("from wfpy import tool as command", "command"),
    "the module": ("import wfpy", "wfpy.tool"),
    "the module by another name": ("import wfpy as w", "w.tool"),
    "a module of the project": ("from kit import tool", "tool"),
}


@pytest.mark.parametrize(("line", "decorator"), SPELLED.values(), ids=SPELLED.keys())
def test_wfpy_s_tool_is_found_by_any_name(tmp_path: Path, line: str, decorator: str) -> None:
    _file(tmp_path, "", "pyproject.toml")
    _file(tmp_path, "from wfpy import tool\n", "kit.py")
    head = HEAD.replace(" tool,", "") + line + "\n"
    path = _file(tmp_path, head + COPY.replace("@tool", f"@{decorator}"))
    assert _rename(path, "A", "Doc").status == "ok"
    assert f'@{decorator}(cmd="cp", args=["{{in.Doc}}", "{{out.B}}"])' in path.read_text()


def test_a_tool_of_the_project_s_own_is_not_wfpy_s(tmp_path: Path) -> None:
    """What such a decorator reads of its text is not known."""
    own = "\n\ndef tool(cmd, args):\n    return lambda cls: cls\n"
    path = _file(tmp_path, HEAD.replace(" tool,", "") + own + COPY)
    assert _rename(path, "A", "Doc").status == "ok"
    assert 'args=["{in.A}", "{out.B}"]' in path.read_text()


def test_a_subclass_s_own_command_is_renamed_too(tmp_path: Path) -> None:
    sub = '\n\n@tool(cmd="mv", args=["{in.A}", "{out.B}"])\nclass Move(Copy):\n    pass\n'
    own = sub.replace("Move", "Other").replace(
        "    pass", '    class Ports:\n        A = Port[File](direction="in")'
    )
    path = _file(tmp_path, HEAD + COPY + sub + own)
    assert _rename(path, "A", "Doc").status == "ok"
    lines = [line for line in path.read_text().splitlines() if line.startswith("@tool")]
    assert ["{in.Doc}" in line for line in lines] == [True, True, False]


# --- a command the file computes --------------------------------------------


READ = {
    "Python's own": ("", "sys.executable, __file__"),
    "a text of the file": ('NOTE = "{in.B} {in.AA} A"\n', "NOTE"),
    "a list of the file": ('REST = ["x", 3]\nREST += ["{out.C}"]\n', "*REST"),
    "a path of another module": ("from kit import RUN\n", "RUN"),
    "a name made of others": ("from kit import SAME\n", 'SAME + "/x", str(SAME)'),
    "names the parts lack": ('NAMES = ("C", "D")\n', '*(f"{n}={{in.{n}}}" for n in NAMES)'),
    "a text with no brace": ('A = "A"\n', 'f"{A}.txt", "--" + A'),
}


@pytest.mark.parametrize(("above", "items"), READ.values(), ids=READ.keys())
def test_a_part_that_names_no_port_stops_no_rename(tmp_path: Path, above: str, items: str) -> None:
    _file(tmp_path, "", "pyproject.toml")
    kit = "from pathlib import Path\n\nRUN = str(Path(__file__).resolve())\nSAME = RUN\n"
    _file(tmp_path, kit, "kit.py")
    text = HEAD + above + COPY.replace('"{in.A}", ', f'"{{in.A}}", {items}, ')
    path = _file(tmp_path, text)
    answer = _rename(path, "A", "Doc")
    assert answer.status == "ok", answer
    assert path.read_text() == text.replace("{in.A}", "{in.Doc}").replace(
        "        A = Port", "        Doc = Port"
    )


# The refusal names the line of the text the item reads (True), or the item's.
COMPUTED = {
    "a text of the file": ('WORD = "{in.A}"', '"x", WORD', True, "is named in the command"),
    "a list of the file": ('WORD = ["x", "{in.A}"]', "*WORD", True, "is named in the command"),
    "a name for it": ('WORD = "{in.A}"; SAME = WORD', "SAME", True, "is named in the command"),
    "a list added to": ('WORD = []; WORD += ["{in.A}"]', "*WORD", False, "cannot tell"),
    "a list changed": ('WORD = ["x"]; WORD.append("{in.A}")', "*WORD", False, "cannot tell"),
    "a text put together": ('WORD = "A"', '"{in." + WORD + "}"', False, "cannot tell"),
    "an f-string": ('WORD = "in"', 'f"{{{WORD}.A}}"', False, "cannot tell"),
    "a format": ("", '"{{{}.{}}}".format("in", "A")', False, "cannot tell"),
    "the ports, one by one": (
        'WORD = ("A", "C")',
        '*(f"{p}={{in.{p}}}" for p in WORD)',
        False,
        "cannot tell",
    ),
    "the keys of a call": (
        "WORD = dict(A=1)",
        '*("{in." + p + "}" for p in WORD)',
        False,
        "cannot tell",
    ),
    "a function of the project": ("def word(): return 'x'", "word()", False, "cannot tell"),
    "a package outside it": ("import nowhere", "nowhere.WORD", False, "cannot tell"),
    "a name nothing binds": ("", "WORD", False, "cannot tell"),
    "a file": ("", 'open("x").read()', False, "cannot tell"),
    "an escape": ("", '"\\x7bin.A}"', False, "is named in the command"),
    "cut in two": ("", '"{in" ".A}"', False, "is named in the command"),
}

ITEM = """

@tool(
    cmd="cp",
    args=[ITEM],
)
class Copy:
    class Ports:
        A = Port[File](direction="in")
        B = Port[File](direction="out", ext=".txt")
"""


@pytest.mark.parametrize(("above", "item", "there", "says"), COMPUTED.values(), ids=COMPUTED.keys())
def test_a_part_that_names_the_port_or_may_refuses_the_rename(
    tmp_path: Path, above: str, item: str, there: bool, says: str
) -> None:
    text = HEAD + "\n" + above + ITEM.replace("ITEM", item)
    line = _line(text, above if there else "    args=[")
    path = _file(tmp_path, text)
    _refused(path, _rename(path, "A", "Doc"), line, "port 'A' of 'Copy'", says)
    assert path.read_text() == text


@pytest.mark.parametrize(
    "written", ["args=WORD", 'args=WORD + ["x"]', '**{"args": WORD}', "args=[], cmd=WORD"]
)
def test_a_command_that_is_computed_whole(tmp_path: Path, written: str) -> None:
    decorator = ITEM.replace('    cmd="cp",\n    args=[ITEM]', f"    {written}")
    text = HEAD + "\nfrom nowhere import WORD" + decorator
    path = _file(tmp_path, text)
    _refused(path, _rename(path, "A", "Doc"), _line(text, f"    {written}"), "cannot tell")
    assert path.read_text() == text


def test_a_text_of_another_file_is_said_with_its_file(tmp_path: Path) -> None:
    _file(tmp_path, "", "pyproject.toml")
    kit = _file(tmp_path, '\n\nWORDS = [\n    "x",\n    "{in.A}",\n]\n', "kit.py")
    path = _file(tmp_path, HEAD + "from kit import WORDS" + ITEM.replace("ITEM", "*WORDS"))
    said = _refused(path, _rename(path, "A", "Doc"), 5, "line 5 of kit.py")
    assert said["file"] == str(kit)


def test_a_subclass_in_another_file_that_names_the_port_refuses(tmp_path: Path) -> None:
    _file(tmp_path, "", "pyproject.toml")
    path = _file(tmp_path, HEAD + COPY)
    other = _file(
        tmp_path,
        HEAD
        + "from edited import Copy\n"
        + '\n\n@tool(cmd="mv", args=["{in.A}", "{out.B}"])\nclass Move(Copy):\n    pass\n'
        + FLOW.replace("CLASS", "Copy"),
        "other.py",
    )
    before = path.read_text(), other.read_text()
    used = [{"file": str(other), "workflow": "flow", "instances": ["c"]}]
    answer = _rename(path, "A", "Doc", usedIn=used)
    said = _refused(path, answer, 8, "port 'A' of 'Copy'", "'Move'", "line 8 of other.py")
    assert (said["class"], said["file"]) == ("Move", str(other))
    assert (path.read_text(), other.read_text()) == before


def test_a_class_that_may_have_the_port_refuses(tmp_path: Path) -> None:
    """`Mixed` takes `A` of a base this file does not show, or of `Copy`."""
    mixed = (
        "\n\nfrom nowhere import Unknown\n"
        '\n\n@tool(cmd="mv", args=["{in.A}", "{out.B}"])\nclass Mixed(Unknown, Copy):\n    pass\n'
    )
    path = _file(tmp_path, HEAD + COPY + mixed)
    said = _refused(path, _rename(path, "A", "Doc"), 17, "'Mixed'")
    assert said["class"] == "Mixed"
