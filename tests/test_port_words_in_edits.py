"""A rename or a deletion of a port, and the words that name it in the text of
its class's decorator: a tool's command, an agent's `mock_outputs`, the `ports`
and the `args` of what checks its outputs, and what a viewer or a design shows.

Both change the words they can, in the same step. Of a word it cannot change,
a rename is refused at the line, never `ok` with the old word left. A deletion
is written, and its reply says each place the word is left in.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._agent_validation_runtime import _ports_checked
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


def _left(answer: Any) -> list[tuple[int, str]]:
    """The line and the words of each warning of a word a deletion left."""
    assert answer.status == "ok", answer
    said = [
        warning
        for warning in (answer.diagnostic or {}).get("warnings", [])
        if warning["code"] == "deleted_port_named"
    ]
    for warning in said:
        assert f", on line {warning['line']}" in warning["message"]
    return [(warning["line"], warning["message"]) for warning in said]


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
    "a star import": ("from wfpy import *", "tool"),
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


def test_a_word_that_is_another_port_s_name_in_a_subclass_stays(tmp_path: Path) -> None:
    """`{in.A}` is the port named `A` first: in `Sub`, the port of attribute `X`."""
    sub = (
        '\n\n@tool(cmd="cp", args=["{in.A}", "{in.Text}"])\nclass Sub(Copy):\n'
        '    class Ports(Copy.Ports):\n        X = Port[File](direction="in", name="A")\n'
    )
    path = _file(tmp_path, HEAD + NAMED.replace("WORD", "{in.A}") + sub)
    assert _rename(path, "A", "Doc").status == "ok"
    assert path.read_text().count("{in.Doc}") == 1
    assert path.read_text().endswith(sub)


def test_a_direction_written_by_a_name_leaves_both_sides(tmp_path: Path) -> None:
    """`Report` is read as an output by its name, and `SIDE` may say `in`."""
    ports = COPY.replace("{in.A}", "{in.Report}").replace(
        'A = Port[File](direction="in")', "Report = Port[File](direction=SIDE)"
    )
    path = _file(tmp_path, HEAD + '\nSIDE = "in"\n' + ports)
    assert _rename(path, "Report", "Doc").status == "ok"
    assert 'args=["{in.Doc}", "{out.B}"]' in path.read_text()


# --- a command the file computes --------------------------------------------


READ = {
    "Python's own": ("", "sys.executable, __file__"),
    "a text of the file": ('NOTE = "{in.B} {in.AA} A"\n', "NOTE"),
    "a list of the file": ('REST = ["x", 3]\nREST += ["{out.C}"]\n', "*REST"),
    "a path of another module": ("from kit import RUN\n", "RUN"),
    "a name made of others": ("from kit import SAME\n", 'SAME + "/x", str(SAME)'),
    "names the parts lack": ('NAMES = ("C", "D")\n', '*(f"{n}={{in.{n}}}" for n in NAMES)'),
    "a text with no brace": ('A = "A"\n', 'f"{A}.txt", "--" + A'),
    "a longer word": ('PRE = "x"\n', 'f"{PRE}{{in.AA}}", PRE + "{in.B_A}"'),
    "a list of itself": ("LOOP = [*LOOP]\n", "*LOOP"),
    "two texts of each other": ('LOOP = f"{BACK}x"\nBACK = f"{LOOP}x"\n', "LOOP"),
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


# The refusal names the line of the text the item reads, or that is not read
# (True), or the item's.
COMPUTED = {
    "a text of the file": ('WORD = "{in.A}"', '"x", WORD', True, "is named in the command"),
    "a list of the file": ('WORD = ["x", "{in.A}"]', "*WORD", True, "is named in the command"),
    "a name for it": ('WORD = "{in.A}"; SAME = WORD', "SAME", True, "is named in the command"),
    "a list added to": ('WORD = []; WORD += ["{in.A}"]', "*WORD", True, "cannot tell"),
    "a list changed": ('WORD = ["x"]; WORD.append("{in.A}")', "*WORD", True, "cannot tell"),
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
    "the lines of a file": ("", '*open("x")', False, "cannot tell"),
    "a path's text": (
        "from pathlib import Path",
        '*Path("x").read_text().split()',
        False,
        "cannot tell",
    ),
    "a list in a list": (
        'WORD = ["{in.A}"]',
        '*["x", *WORD]',
        True,
        "is named in the command",
    ),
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


# --- what checks an agent's outputs, given an input -------------------------


CHECKED = """

@agent(
    prompt="x",
    transport="mock",
    WRITTEN
)
class Asked:
    class Ports:
        A = Port[File](direction="in", name="Text")
        AA = Port[File](direction="in")
        B = Port[File](direction="out")
"""
CHECKS = {
    "a list": ('["{input_A}", "{file}"]', '["{input_Doc}", "{file}"]'),
    "a tuple, twice in one": ('("-i={input_A}:{input_A}",)', '("-i={input_Doc}:{input_Doc}",)'),
    "in parts": (
        """["{input" "_AA}", 'x' "{input_A}"]""",
        """["{input" "_AA}", 'x' "{input_Doc}"]""",
    ),
    "other words": (
        '["{input_Text}", "{input_AA}", "{in.A}", "input_A", "{A}"]',
        '["{input_Text}", "{input_AA}", "{in.A}", "input_A", "{A}"]',
    ),
    "beside what names no port": (
        '[*FLAGS, "{input_A}", f"{WORD}/{{file}}"]',
        '[*FLAGS, "{input_Doc}", f"{WORD}/{{file}}"]',
    ),
}


@pytest.mark.parametrize("setting", ["output_validators", "outputValidators"])
@pytest.mark.parametrize(("args", "after"), CHECKS.values(), ids=CHECKS.keys())
def test_a_check_s_input_is_renamed_with_its_port(
    tmp_path: Path, setting: str, args: str, after: str
) -> None:
    written = f'{setting}=[{{"cmd": "{{input_A}}", "args": {args}}}, {{"cmd": "x"}}],'
    text = HEAD + '\nWORD = "x"\nFLAGS = ["-f", WORD]\n' + CHECKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    answer = _rename(path, "A", "Doc", "Asked")
    assert answer.status == "ok", answer
    renamed = text.replace(args, after).replace("        A = Port", "        Doc = Port")
    assert path.read_text() == renamed


def test_a_renamed_check_reads_its_input(tmp_path: Path) -> None:
    """The program is given the input's file after the rename, as before it."""
    seen = tmp_path / "seen"
    program = f"import sys; open({str(seen)!r}, 'a').write(open(sys.argv[1]).read())"
    check = f'{{"cmd": sys.executable, "args": ["-c", {program!r}, "{{input_A}}"], "ports": ["B"]}}'
    written = f"output_validators=[{check}],"
    text = HEAD + CHECKED.replace("WRITTEN", written).replace(
        '        AA = Port[File](direction="in")\n', ""
    )
    path = _file(tmp_path, text + FLOW.replace("CLASS", "Asked"))
    assert _rename(path, "A", "Doc", "Asked").status == "ok"
    source = tmp_path / "given.txt"
    source.write_text("the input", encoding="utf-8")
    flow = _find_workflows(_load_module(str(path)))["flow"]
    run(flow, {"Given": str(source)}, out_dir=tmp_path / "out")
    assert "the input" in seen.read_text()


# What the decorator writes, the start of the line it is said at, and whether
# the word can be told there.
CHECKS_COMPUTED = {
    "an argument": ('[{"cmd": "x", "args": [GIVEN]}]', "GIVEN", True),
    "a list of arguments": ('[{"cmd": "x", "args": ALL}]', "ALL", True),
    "a check": ("[CHECK]", "CHECK", True),
    "each check": ("EACH", "EACH", True),
    "a check made of another": ('[{**CHECK, "cmd": "x"}]', "CHECK", True),
    "an f-string": ('[{"cmd": "x", "args": [f"{WORD}{{input_A}}"]}]', "    output_", False),
    "the ports, one by one": (
        '[{"cmd": "x", "args": ["{input_" + p + "}" for p in ("A", "AA")]}]',
        "    output_",
        False,
    ),
    "a function": ("made()", "    output_", False),
    "a function's arguments": ('[{"cmd": "x", "args": made()}]', "    output_", False),
}
GIVENS = """
WORD = "x"
GIVEN = "-i={input_A}"
ALL = ["{file}", "{input_A}"]
CHECK = {"cmd": "x", "args": ["{input_A}"]}
EACH = [{"cmd": "x", "args": ["{input_A}"]}]


def made():
    return []
"""


@pytest.mark.parametrize(
    ("written", "at", "told"), CHECKS_COMPUTED.values(), ids=CHECKS_COMPUTED.keys()
)
def test_a_check_the_file_computes(tmp_path: Path, written: str, at: str, told: bool) -> None:
    """A rename is refused at the line; a deletion is written, and says it."""
    text = HEAD + GIVENS + CHECKED.replace("WRITTEN", f"output_validators={written},")
    path = _file(tmp_path, text)
    line = _line(text, at)
    says = "is named in a check of 'Asked'" if told else "a part of a check of 'Asked'"
    _refused(path, _rename(path, "A", "Doc", "Asked"), line, says)
    assert path.read_text() == text
    # An output is no word of a check's arguments.
    assert _rename(path, "B", "Made", "Asked").status == "ok"
    said = (
        f"A check of 'Asked' still uses {{input_A}}, on line {line}. "
        "Change it: a run gives the check that text in place of a file."
        if told
        else f"A check of 'Asked' may still use the port 'A', on line {line}. wfpy cannot read "
        "that part: look there, and take the port out if it is named."
    )
    assert _left(_delete(path, "A")) == [(line, said)]


def test_all_of_an_agent_that_is_not_read(tmp_path: Path) -> None:
    text = HEAD + GIVENS + CHECKED.replace("WRITTEN", "**made(),")
    path = _file(tmp_path, text)
    line = _line(text, "    **made")
    _refused(path, _rename(path, "A", "Doc", "Asked"), line, "a part of the @agent of 'Asked'")
    ((at, said),) = _left(_delete(path, "A"))
    assert (at, said.split(". ")[0]) == (
        line,
        f"'Asked' may still name 'A' in the @agent, on line {line}",
    )


@pytest.mark.parametrize("servers", ['[{"command": "x", "args": ["{input_A}"]}]', "made()"])
def test_a_language_server_s_arguments_take_no_input(tmp_path: Path, servers: str) -> None:
    """A run gives them as they are written."""
    text = HEAD + GIVENS + CHECKED.replace("WRITTEN", f"lsp_servers={servers},")
    path = _file(tmp_path, text)
    assert _rename(path, "A", "Doc", "Asked").status == "ok"
    assert path.read_text() == text.replace("        A = Port", "        Doc = Port")
    assert _left(_delete(path, "Doc")) == []


@pytest.mark.parametrize("word", ["{input_A}", "{input_Text}"])
def test_a_check_that_reads_a_deleted_input_is_said(tmp_path: Path, word: str) -> None:
    written = f'output_validators=[{{"cmd": "x", "args": ["{{file}}", "-i={word}"]}}],'
    text = HEAD + CHECKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    line = _line(text, "    output_")
    said = f"A check of 'Asked' still uses {word}, on line {line}. "
    said += "Change it: a run gives the check that text in place of a file."
    assert _left(_delete(path, "A")) == [(line, said)]
    assert written in path.read_text()


# --- a port deleted ---------------------------------------------------------


def _delete(path: Path, port: str, entity: str = "Asked", **args: Any) -> Any:
    return _edit(path, "deleteEntityPort", entityType=entity, portName=port, **args)


ASKED = """

@agent(
    prompt="x",
    transport="mock",
    WRITTEN
)
class Asked:
    class Ports:
        A = Port[File](direction="in")
        B = Port[File](direction="out")
        Gone = Port[File](direction="out", name="Text")
        Code = Port[File](direction="out")
"""

KEPT = {
    "the first key": (
        'mock_outputs={"Gone": "g", "B": "b"},',
        'mock_outputs={"B": "b"},',
    ),
    "a key that is the name": (
        "mock_outputs={'B': 'b', 'Text': 'g', 'Code': 'Gone'},",
        "mock_outputs={'B': 'b', 'Code': 'Gone'},",
    ),
    "the only key": ('mock_outputs={"Gone": "g"},', "mock_outputs={},"),
    "the only key, with a comment": (
        """mock_outputs={  # said
        # of Gone
        "Gone": "g",  # g
    },""",
        "mock_outputs={},",
    ),
    "a key among comments": (
        """mockOutputs={
        # of B
        "B": "b",  # b
        # of Gone
        "Gone": "g",  # g
        # of Code
        "Code": "c",  # c
    },""",
        """mockOutputs={
        # of B
        "B": "b",  # b
        # of Code
        "Code": "c",  # c
    },""",
    ),
    "a word of a check": (
        'output_validators=[{"cmd": "true", "ports": ["Gone", "Code"]}],',
        'output_validators=[{"cmd": "true", "ports": ["Code"]}],',
    ),
    "each word of each check": (
        'outputValidators=({"cmd": "Gone", "ports": ("B", "Gone", "Text")}, {"cmd": "true"}),',
        'outputValidators=({"cmd": "Gone", "ports": ("B",)}, {"cmd": "true"}),',
    ),
    "a word of two checks": (
        'output_validators=[{"cmd": "true", "ports": ["Gone", "B"]}, '
        '{"cmd": "true", "ports": ["Code", "Gone"]}],',
        'output_validators=[{"cmd": "true", "ports": ["B"]}, {"cmd": "true", "ports": ["Code"]}],',
    ),
    "a word among comments": (
        """output_validators=[
        {
            "cmd": "true",
            "ports": [
                "B",  # b
                "Gone",  # g
                # of Code
                "Code",
            ],
        },
    ],""",
        """output_validators=[
        {
            "cmd": "true",
            "ports": [
                "B",  # b
                # of Code
                "Code",
            ],
        },
    ],""",
    ),
    "the first word among comments": (
        """output_validators=[
        {
            "cmd": "true",
            "ports": [  # read
                # of Gone
                "Gone",  # g
                # of B
                "B",  # b
            ],
        },
    ],""",
        """output_validators=[
        {
            "cmd": "true",
            "ports": [  # read
                # of B
                "B",  # b
            ],
        },
    ],""",
    ),
    "the last word among comments": (
        """output_validators=[
        {
            "cmd": "true",
            "ports": [
                "B",  # b
                # of Gone
                "Gone",  # g
            ],
        },
    ],""",
        """output_validators=[
        {
            "cmd": "true",
            "ports": [
                "B",  # b
            ],
        },
    ],""",
    ),
    "words of a tuple among comments": (
        """output_validators=[
        {
            "cmd": "true",
            "ports": (  # read
                "Text",
                # of B
                "B",  # b
                "Gone",  # g
            ),
        },
    ],""",
        """output_validators=[
        {
            "cmd": "true",
            "ports": (  # read
                # of B
                "B",  # b
            ),
        },
    ],""",
    ),
    "a word of a language server": (
        'lspServers=[{"command": "x", "ports": ["Code", "Gone"]}],',
        'lspServers=[{"command": "x", "ports": ["Code"]}],',
    ),
    "what names other ports": (
        'mock_outputs=MOCK, output_validators=[CHECK, {**CHECK, "ports": ["B", KEPT]}],',
        'mock_outputs=MOCK, output_validators=[CHECK, {**CHECK, "ports": ["B", KEPT]}],',
    ),
}
CONSTANTS = """
KEPT = "Code"
MOCK = {"B": "b"}
CHECK = {"cmd": "true", "ports": [KEPT]}
"""


@pytest.mark.parametrize(("written", "after"), KEPT.values(), ids=KEPT.keys())
def test_what_an_agent_says_of_a_deleted_port_goes_with_it(
    tmp_path: Path, written: str, after: str
) -> None:
    text = HEAD + CONSTANTS + ASKED.replace("WRITTEN", written) + FLOW.replace("CLASS", "Asked")
    path = _file(tmp_path, text)

    assert _left(_delete(path, "Gone")) == []

    expected = text.replace(written, after)
    line = '        Gone = Port[File](direction="out", name="Text")\n'
    assert path.read_text() == expected.replace(line, "")
    if "lsp" not in written:
        flow = _find_workflows(_load_module(str(path)))["flow"]
        assert len(run(flow, {"Given": str(path)}, out_dir=tmp_path / "out")["Said"]) == 1


NAMES = "'Asked' still names '{}' in {}, on line {}. Take it out: the agent has no output '{}'."
MAY = (
    "'Asked' may still name 'Gone' in {}, on line {}. wfpy cannot read that part: look there, "
    "and take the port out if it is named."
)
# What the decorator writes, the start of the line the warning names, the word
# it names there (None where it cannot be told), and the part it is in.
LEFT = {
    "a dict of the file": ("mock_outputs=NAMING,", "NAMING", "Gone", "mock_outputs"),
    "a dict of dicts": (
        'mock_outputs={"B": "b", **NAMING},',
        "NAMING",
        "Gone",
        "mock_outputs",
    ),
    "a key that is a name": ('mock_outputs={WORD: "g"},', "WORD", "Text", "mock_outputs"),
    "a dict put together": ('mock_outputs=dict(Gone="g"),', "    mock_", None, "mock_outputs"),
    "a dict that is not read": ("mock_outputs=made(),", "    mock_", None, "mock_outputs"),
    "a check of the file": (
        "output_validators=[CHECKING],",
        "CHECKING",
        "Gone",
        "output_validators",
    ),
    "checks that are not read": (
        "output_validators=made(),",
        "    output_",
        None,
        "output_validators",
    ),
    "a check's ports": (
        'output_validators=[{"cmd": "true", "ports": made()}],',
        "    output_",
        None,
        "output_validators",
    ),
    "a port of a check": (
        'output_validators=[{"cmd": "true", "ports": ["B", WORD]}],',
        "WORD",
        "Text",
        "output_validators",
    ),
    "a text spread into its letters": (
        'output_validators=[{"cmd": "true", "ports": ["B", *"Gone"]}],',
        "    output_",
        "Gone",
        "output_validators",
    ),
    "a check made of another": (
        'output_validators=[{**CHECKING, "cmd": "true"}],',
        "CHECKING",
        "Gone",
        "output_validators",
    ),
    "a language server": ("lsp_servers=made(),", "    lsp_", None, "lsp_servers"),
    "all of the decorator": ("**made(),", "    **made", None, "the @agent"),
}
NAMING = """
WORD = "Text"
NAMING = {"Gone": "g"}
CHECKING = {"cmd": "true", "ports": ["B", "Gone"]}


def made():
    return {}
"""


@pytest.mark.parametrize(("written", "at", "word", "part"), LEFT.values(), ids=LEFT.keys())
def test_what_a_deletion_leaves_is_said(
    tmp_path: Path, written: str, at: str, word: str | None, part: str
) -> None:
    text = HEAD + NAMING + ASKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    line = _line(text, at)
    said = MAY.format(part, line) if word is None else NAMES.format(word, part, line, word)
    assert _left(_delete(path, "Gone")) == [(line, said)]
    gone = '        Gone = Port[File](direction="out", name="Text")\n'
    assert path.read_text() == text.replace(gone, "")


@pytest.mark.parametrize(
    ("ports", "after"),
    [('["Gone"]', "[]"), ('("Text",)', "()"), ('[\n        "Gone", "Text",  # both\n    ]', "[]")],
)
@pytest.mark.parametrize("setting", ["output_validators", "lsp_servers"])
def test_a_check_left_with_no_port_is_said(
    tmp_path: Path, setting: str, ports: str, after: str
) -> None:
    """Such a check reads every File output (`_ports_checked`), and wfpy's
    decorator takes it without a word."""
    first = 'mock_outputs={\n        "Gone": "g",\n        "B": "b",\n    },\n    '
    written = first + f'{setting}=[{{"cmd": "x", "command": "x", "ports": {ports}}}],'
    text = HEAD + ASKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    said = _left(_delete(path, "Gone"))
    edited = path.read_text()
    assert f'"ports": {after}}}],' in edited
    # The line of the edited file: one of the text above it went.
    line = _line(edited, f"    {setting}")
    assert line == _line(text, f"    {setting}") - 1
    assert said == [
        (
            line,
            f"A check of 'Asked' now reads every File output, on line {line}: its only port was "
            "'Gone'. Name another port there, or take the check out.",
        )
    ]
    agent_spec = _load_module(str(path)).Asked._wfpy_meta.agent_spec
    outputs = _load_module(str(path)).Asked._wfpy_meta.output_ports
    (check,) = getattr(agent_spec, setting)
    assert _ports_checked(check, outputs) == ["B", "Code"]


@pytest.mark.parametrize("written", ["mock_outputs=made(),", 'mock_outputs={"A": "a"},'])
def test_an_input_is_no_word_of_an_agent_s_outputs(tmp_path: Path, written: str) -> None:
    text = HEAD + NAMING + ASKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    assert _left(_delete(path, "A")) == []
    assert written in path.read_text()


def test_a_subclass_s_own_mock_loses_the_port_too(tmp_path: Path) -> None:
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t", "B": "b"})\n'
    text = HEAD + ASKED.replace("WRITTEN", "") + sub + "class Again(Asked):\n    pass\n"
    path = _file(tmp_path, text)
    assert _left(_delete(path, "Gone")) == []
    assert 'mock_outputs={"B": "b"})\nclass Again' in path.read_text()


USES = (
    "The command of 'Copy' still uses {}, on line {}. "
    "Change it: a run gives the tool that text in place of a file."
)
MAY_USE = (
    "The command of 'Copy' may still use the port 'A', on line {}. wfpy cannot read that part: "
    "look there, and take the port out if it is named."
)


@pytest.mark.parametrize(
    ("command", "at", "word"),
    [
        ('args=["{in.A}", "{out.B}"]', "@tool", "{in.A}"),
        ('args=["x={in.Doc}", "{out.B}"]', "@tool", "{in.Doc}"),
        ('args=["{in}", "{out}"]', "@tool", "{in}"),
        ('args=[ONE, "{out}"]', "ONE", "{in}"),
        ('args=[f"{WORD}{{in.A}}"]', "@tool", None),
        ('args=[f"{WORD}{{in}}"]', "@tool", None),
    ],
)
def test_a_command_that_names_a_deleted_port_is_said(
    tmp_path: Path, command: str, at: str, word: str | None
) -> None:
    """A command does not lose a word by a guess."""
    copy = COPY.replace('args=["{in.A}", "{out.B}"]', command).replace(
        'A = Port[File](direction="in")', 'A = Port[File](direction="in", name="Doc")'
    )
    text = HEAD + '\nWORD = "x"\nONE = "{in}"\n' + copy
    path = _file(tmp_path, text)
    line = _line(text, at)
    said = USES.format(word, line) if word else MAY_USE.format(line)
    assert _left(_delete(path, "A", "Copy")) == [(line, said)]
    port = '        A = Port[File](direction="in", name="Doc")\n'
    assert path.read_text() == text.replace(port, "")


def test_each_place_a_deleted_port_is_named_is_said_once(tmp_path: Path) -> None:
    """In the order of the lines, each that of the edited file, where the
    port's own line, above the second tool, is gone."""
    long = COPY.replace(
        '(cmd="cp", args=["{in.A}", "{out.B}"])',
        '(\n    cmd="{in.A}",\n    args=["{in.A}", "a={in.A}", *WORDS,\n    "{out.B}"],\n)',
    )
    sub = '\n\n@tool(cmd="mv", args=["{in.A}"])\nclass Move(Copy):\n    pass\n'
    words = '\nWORDS = [\n    "{in.A}/x",\n    "{in.A}/y",\n]\n'
    path = _file(tmp_path, HEAD + long + sub + words)
    answer = _delete(path, "A", "Copy")
    edited = path.read_text().splitlines()
    held = [n for n, line in enumerate(edited, 1) if "{in.A}" in line]
    assert [line for line, _message in _left(answer)] == held
    assert len(held) == 5
    assert [w["entity"] for w in answer.diagnostic["warnings"]] == ["Copy"] * 2 + ["Move"] + [
        "Copy"
    ] * 2


def test_a_deletion_that_leaves_no_word_says_nothing(tmp_path: Path) -> None:
    path = _file(tmp_path, HEAD + ASKED.replace("WRITTEN", 'mock_outputs={"Gone": "g"},'))
    answer = _delete(path, "Gone")
    assert (answer.status, answer.diagnostic) == ("ok", None)


def test_a_port_no_command_names_is_deleted(tmp_path: Path) -> None:
    more = COPY.replace('"{in.A}", ', '"{in.A}", *EXTRA, ') + '        C = Port[File]("in")\n'
    text = HEAD + '\nEXTRA = ["{in.B}", "{param.C}"]\n' + more.replace('("in")', '(direction="in")')
    path = _file(tmp_path, text)
    assert _left(_delete(path, "C", "Copy")) == []
    assert path.read_text() == text.replace('        C = Port[File](direction="in")\n', "")


def test_the_bare_word_of_two_inputs_is_no_port(tmp_path: Path) -> None:
    more = COPY.replace("{in.A}", "{in}") + '        C = Port[File](direction="in")\n'
    path = _file(tmp_path, HEAD + more)
    assert _left(_delete(path, "C", "Copy")) == []
    assert path.read_text() == HEAD + COPY.replace("{in.A}", "{in}")


def test_a_subclass_in_another_file_is_said_with_its_file(tmp_path: Path) -> None:
    _file(tmp_path, "", "pyproject.toml")
    shared = '\n\nLATE = {"Text": "t"}\n'
    path = _file(tmp_path, HEAD + ASKED.replace("WRITTEN", "") + shared)
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t", **LATE})\n'
    text = HEAD + "from edited import LATE, Asked" + sub + "class Again(Asked):\n    pass\n"
    other = _file(tmp_path, text + FLOW.replace("CLASS", "Asked"), "other.py")
    used = [{"file": str(other), "workflow": "flow", "instances": ["c"]}]
    answer = _delete(path, "Gone", usedIn=used)
    here, there = _line(path.read_text(), "LATE"), _line(text, "@agent")
    said = "'Again' still names 'Text' in mock_outputs, on line {} of {}. "
    said += "Take it out: the agent has no output 'Text'."
    assert _left(answer) == [
        (here, said.format(here, "edited.py")),
        (there, said.format(there, "other.py")),
    ]
    assert [w.get("file") for w in answer.diagnostic["warnings"]] == [None, str(other)]
    assert other.read_text() == text + FLOW.replace("CLASS", "Asked")


@pytest.mark.parametrize("bases", ["Unknown, Asked", "made(Asked)"])
def test_a_class_that_may_have_the_port_is_said(tmp_path: Path, bases: str) -> None:
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t"})\n'
    text = (
        HEAD
        + "from nowhere import Unknown, made"
        + ASKED.replace("WRITTEN", "")
        + sub
        + f"class Again({bases}):\n    pass\n"
    )
    path = _file(tmp_path, text)
    left = _left(_delete(path, "Gone"))
    line = _line(path.read_text(), '@agent(prompt="y"')
    said = f"'Again' still names 'Text' in mock_outputs, on line {line}. "
    assert left == [(line, said + "Change it if that is the port of 'Asked'.")]
    assert sub in path.read_text()


# A list filled where its module's own statements do not: the start of the line
# that fills it.
FILLED = {
    "in a loop": ('for p in ("A", "C"):\n    WORD.append("{in." + p + "}")', "    WORD.append"),
    "in a loop over letters": ('for p in "AB":\n    WORD += ["{in.%s}" % p]', "    WORD +="),
    "in a while": ('while not WORD:\n    WORD.append("{in.A}")', "    WORD.append"),
    "in a with": ('with open(__file__):\n    WORD = ["{in.A}"]', "    WORD = "),
    "in a match": ('match 1:\n    case _:\n        WORD += ["{in.A}"]', "        WORD +="),
    "in a try in a loop": (
        'for p in "x":\n    try:\n        WORD[0:0] = ["{in.A}"]\n    finally:\n        pass',
        "        WORD[0:0]",
    ),
    "in an if": ('if WORD == []:\n    WORD.insert(0, "{in.A}")', "    WORD.insert"),
    "in a function": ('def fill():\n    WORD.append("{in.A}")\n\nfill()', "    WORD.append"),
    "by a global": ('def fill():\n    global WORD\n    WORD = ["{in.A}"]\n\nfill()', "    WORD = "),
    "by a function given it": (
        'def fill(it):\n    it.append("{in.A}")\n\nfill(WORD)',
        "fill(WORD)",
    ),
    "by a function given it by name": (
        'def fill(*, it):\n    it[0].append("{in.A}")\n\nfill(it=[WORD])',
        "fill(it=",
    ),
    "by a function that gives it on": (
        'def add(to):\n    to.append("{in.A}")\n\ndef fill(it):\n    add(it)\n\nfill(WORD)',
        "fill(WORD)",
    ),
    "by a function's other name of it": (
        "def fill(it=None):\n    to = [] if it is None else it\n"
        '    to.append("{in.A}")\n\nfill(WORD)',
        "fill(WORD)",
    ),
    "by a function's other name of a full one": (
        'WORD.append("-v")\n\ndef fill(it):\n    to = it or []\n'
        '    to.append("{in.A}")\n\nfill(WORD)',
        "fill(WORD)",
    ),
    "by a function given any number": (
        'def fill(*every):\n    for one in every:\n        one.append("{in.A}")\n\nfill(WORD)',
        "fill(WORD)",
    ),
    "by a function given it after a star": (
        'def fill(a, b, it):\n    it.append("{in.A}")\n\nfill(*[1, 2], WORD)',
        "fill(*[1, 2]",
    ),
    "by a function that takes it out of a list": (
        'def fill(both):\n    it = both[0]\n    it.append("{in.A}")\n\nfill([WORD])',
        "fill([WORD]",
    ),
    "under another name": ('SAME = WORD\nSAME.append("{in.A}")', "SAME.append"),
    "in a list of lists": ('BOTH = [WORD, []]\nBOTH[0].append("{in.A}")', "BOTH[0]"),
}


@pytest.mark.parametrize(("fills", "at"), FILLED.values(), ids=FILLED.keys())
def test_a_list_filled_in_a_block_is_said_at_the_line_that_fills_it(
    tmp_path: Path, fills: str, at: str
) -> None:
    """The run's command has the port, and no edit is `ok` without a word."""
    text = HEAD + "\nWORD = []\n" + fills + ITEM.replace("[ITEM]", "WORD")
    path = _file(tmp_path, text)
    held = _load_module(str(path)).Copy._wfpy_meta.tool_spec.args
    assert "{in.A}" in held

    _refused(path, _rename(path, "A", "Doc"), _line(text, at), "port 'A' of 'Copy'", "cannot tell")
    assert path.read_text() == text
    assert _left(_delete(path, "A", "Copy")) == [(_line(text, at), MAY_USE.format(_line(text, at)))]


def test_an_imported_list_filled_here_is_said_here(tmp_path: Path) -> None:
    _file(tmp_path, "", "pyproject.toml")
    _file(tmp_path, 'WORDS = ["-v"]\n', "kit.py")
    fills = 'from kit import WORDS\n\nfor p in "A":\n    WORDS.append("{in." + p + "}")\n'
    text = HEAD + fills + ITEM.replace("[ITEM]", "WORDS")
    path = _file(tmp_path, text)
    line = _line(text, "    WORDS.append")
    _refused(path, _rename(path, "A", "Doc"), line, "port 'A' of 'Copy'", "cannot tell")
    assert _left(_delete(path, "A", "Copy")) == [(line, MAY_USE.format(line))]


# What fills another list, or this one with no word of the port.
NOT_FILLED = {
    "another word": 'for p in ("B", "AA"):\n    WORD.append("{in." + p + "}")',
    "another list": 'OTHER = []\nfor p in ("A",):\n    OTHER.append("{in." + p + "}")',
    "a function's own": 'def fill():\n    WORD = ["{in.A}"]\n    return len(WORD)\n\nfill()',
    "a function's parameter": 'def fill(WORD):\n    WORD.append("{in.A}")\n\nfill([])',
    "a class's own": 'class Kept:\n    WORD = ["{in.A}"]',
    "another name given another list": 'SAME = WORD\nSAME = ["{in.A}"]',
    "a function that reads it and a file": (
        "import json\n\ndef show(step, it):\n    kept = json.load(open(step))\n"
        "    for one in it:\n        kept['A'].append('{in.' + one)\n\n"
        "def main(step):\n    show(step, WORD)"
    ),
    "a function that changes another it is given": (
        'def fill(to, it):\n    to.append("{in.A}")\n\nfill([], WORD)'
    ),
    "a function that changes another, by name": (
        'def fill(to, it):\n    to.append("{in.A}")\n\nfill(it=WORD, to=[])'
    ),
    "a function that gives it to itself": "def fill(it):\n    return it and fill(it)\n\nfill(WORD)",
    "a function that gives it back": "def fill(it):\n    return len(it)\n\nfill(WORD)",
}


@pytest.mark.parametrize("beside", NOT_FILLED.values(), ids=NOT_FILLED.keys())
def test_what_does_not_fill_the_list_stops_no_edit(tmp_path: Path, beside: str) -> None:
    text = HEAD + "\nWORD = []\n" + beside + ITEM.replace("[ITEM]", '["{in.A}", *WORD]')
    path = _file(tmp_path, text)
    assert "{in.A}" not in _load_module(str(path)).Copy._wfpy_meta.tool_spec.args[1:]
    answer = _rename(path, "A", "Doc")
    assert (answer.status, answer.diagnostic) == ("ok", None)
    assert '["{in.Doc}", *WORD]' in path.read_text()


# --- what a viewer or a design shows ----------------------------------------


SHOWN = """
from wfpy import File, Port, streamblocks, viewer

SIDE = "in"
KEPT = "B"
WORD = "Gone"
SHOWS = ["B", "Gone"]
SETTINGS = {"inputs": ["Text"]}


def made():
    return {}


@WRITTEN
class See:
    class Ports:
        B = Port[File](direction="in")
        Gone = Port[File](direction="in", name="Text")
"""
# What is written, after a rename to `Doc`, and after the deletion.
SEEN = {
    "a list": ('viewer(inputs=["Gone", "B"])', '["Doc", "B"]', '["B"]'),
    "a tuple": ("viewer(inputs=('B', 'Gone'))", "('B', 'Doc')", "('B',)"),
    "in parts": ('viewer(inputs=["B", "" "Gone"])', '["B", "" "Doc"]', '["B"]'),
    "the only one": ('viewer(inputs=["Gone"], viewType="x")', '["Doc"]', "[]"),
    "a design": ('streamblocks(inputs=["B", "Gone"])', '["B", "Doc"]', '["B"]'),
    "the name": ('viewer(inputs=["Text", "B"])', '["Text", "B"]', '["B"]'),
    "over lines": (
        'viewer(\n    inputs=[\n        "Gone",  # g\n        "B",  # b\n    ]\n)',
        '[\n        "Doc",  # g\n        "B",  # b\n    ]',
        '[\n        "B",  # b\n    ]',
    ),
    "beside another name": ('viewer(inputs=["Gone", KEPT])', '["Doc", KEPT]', "[KEPT]"),
}


def _shown(path: Path) -> list[str]:
    """The inputs the graph's `viewer` annotation of `See` says."""
    return list(_load_module(str(path)).See._wfpy_meta.annotations["viewer"]["inputs"])


@pytest.mark.parametrize(("written", "renamed", "left"), SEEN.values(), ids=SEEN.keys())
def test_an_input_a_viewer_shows_follows_its_port(
    tmp_path: Path, written: str, renamed: str, left: str
) -> None:
    path = _file(tmp_path, SHOWN.replace("WRITTEN", written))
    before = _shown(path)

    answer = _rename(path, "Gone", "Doc", "See")
    assert answer.status == "ok", answer
    assert f"inputs={renamed}" in path.read_text()
    assert _shown(path) == before  # the port's name, which stays

    assert _left(_delete(path, "Doc", "See")) == []
    assert f"inputs={left}" in path.read_text()
    assert _shown(path) == [name for name in before if name != "Text"]


# What is written, the start of the line it is said at, the word a rename
# meets there and the one a deletion does (None: it cannot be told), and the
# part it is in.
SHOWN_ELSEWHERE = {
    "a list of the file": ("viewer(inputs=SHOWS)", "SHOWS", "Gone", "Gone", "inputs"),
    "an item": ('viewer(inputs=["B", WORD])', "WORD", "Gone", "Gone", "inputs"),
    "a spread": ("viewer(inputs=[*SHOWS])", "SHOWS", "Gone", "Gone", "inputs"),
    "a function": ("viewer(inputs=made())", "@viewer", None, None, "inputs"),
    "a design's": ("streamblocks(inputs=made())", "@streamblocks", None, None, "inputs"),
    "all of a viewer": ("viewer(**made())", "@viewer", None, None, "the @viewer"),
    "all of a design": ("streamblocks(**SETTINGS)", "SETTINGS", "", "Text", "the @streamblocks"),
}


@pytest.mark.parametrize(
    ("written", "at", "renamed", "deleted", "part"),
    SHOWN_ELSEWHERE.values(),
    ids=SHOWN_ELSEWHERE.keys(),
)
def test_a_viewer_s_inputs_the_file_computes(
    tmp_path: Path, written: str, at: str, renamed: str | None, deleted: str | None, part: str
) -> None:
    """A rename is refused at the line, but for the port's name (""), which
    stays; a deletion is written, and says it."""
    text = SHOWN.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    line = _line(text, at)
    if renamed != "":
        says = f"a part of {part} of 'See'" if renamed is None else f"is named in {part} of 'See'"
        _refused(path, _rename(path, "Gone", "Doc", "See"), line, "port 'Gone' of 'See'", says)
        assert path.read_text() == text
    said = (
        f"'See' may still name 'Gone' in {part}, on line {line}. wfpy cannot read that part: "
        "look there, and take the port out if it is named."
        if deleted is None
        else f"'See' still names '{deleted}' in {part}, on line {line}. "
        "Take it out: that port is gone."
    )
    assert _left(_delete(path, "Gone", "See")) == [(line, said)]


def test_only_the_inputs_of_a_viewer_name_ports(tmp_path: Path) -> None:
    text = SHOWN.replace("WRITTEN", 'viewer(inputs=["Gone", "B"], viewType="Gone")')
    path = _file(tmp_path, text)
    assert _left(_delete(path, "Gone", "See")) == []
    assert '@viewer(inputs=["B"], viewType="Gone")' in path.read_text()


@pytest.mark.parametrize(
    ("line", "unread"),
    [
        ("    class Ports:", "    class Ports(nowhere.Ports):"),
        ('Port[File](direction="in", name="Text")', "nowhere.port()"),
    ],
    ids=["its base", "the port"],
)
def test_a_viewer_whose_ports_are_not_read_whole(tmp_path: Path, line: str, unread: str) -> None:
    """The port it declares itself is known by its attribute."""
    text = SHOWN.replace("WRITTEN", 'viewer(inputs=["Gone", "B"])').replace(line, unread)
    path = _file(tmp_path, text.replace("\nSIDE", "\nimport nowhere\n\nSIDE"))
    assert _rename(path, "Gone", "Doc", "See").status == "ok"
    assert '@viewer(inputs=["Doc", "B"])' in path.read_text()
    assert _left(_delete(path, "Doc", "See")) == []
    assert '@viewer(inputs=["B"])' in path.read_text()


def test_a_word_two_ports_have_is_the_input_s(tmp_path: Path) -> None:
    """As wfpy reads `inputs=` (`core._ports_by_name`)."""
    ports = '        Made = Port[File](direction="out", name="B")\n'
    text = SHOWN.replace("WRITTEN", 'streamblocks(inputs=["B", "Made", "Gone"])') + ports
    path = _file(tmp_path, text)
    assert _shown(path) == ["B", "B", "Text"]
    assert _left(_delete(path, "Made", "See")) == []
    assert 'inputs=["B", "Gone"])' in path.read_text()
    assert _left(_delete(path, "B", "See")) == []
    assert 'inputs=["Gone"])' in path.read_text()


@pytest.mark.parametrize("declared", ["", "direction=SIDE"])
def test_a_shown_port_of_no_read_direction(tmp_path: Path, declared: str) -> None:
    """`Report` is an output by its name; the word is this port's all the same."""
    port = f"        Report = Port[File]({declared})\n"
    text = SHOWN.replace("WRITTEN", 'streamblocks(inputs=["Report", "B"])') + port
    path = _file(tmp_path, text)
    assert _rename(path, "Report", "Output", "See").status == "ok"
    assert 'inputs=["Output", "B"])' in path.read_text()
    assert _left(_delete(path, "Output", "See")) == []
    assert 'inputs=["B"])' in path.read_text()


def test_a_subclass_s_own_viewer_follows_the_port_too(tmp_path: Path) -> None:
    sub = '\n\n@viewer(inputs=["Gone", "B"])\nclass Again(See):\n    pass\n'
    path = _file(tmp_path, SHOWN.replace("WRITTEN", "viewer") + sub)
    assert _rename(path, "Gone", "Doc", "See").status == "ok"
    assert '@viewer(inputs=["Doc", "B"])\nclass Again' in path.read_text()
    assert _left(_delete(path, "Doc", "See")) == []
    assert '@viewer(inputs=["B"])\nclass Again' in path.read_text()


def test_a_viewer_of_the_project_s_own_is_not_wfpy_s(tmp_path: Path) -> None:
    """What its `inputs` are is not known: a rename is refused, as at any
    string that is the port's word, and a deletion leaves them."""
    own = "\n\ndef viewer(inputs):\n    return lambda cls: cls\n"
    text = SHOWN.replace(", viewer\n", "\n" + own).replace("WRITTEN", 'viewer(inputs=["Gone"])')
    path = _file(tmp_path, text)
    _refused(path, _rename(path, "Gone", "Doc", "See"), _line(text, "@viewer"), "by a string")
    assert _left(_delete(path, "Gone", "See")) == []
    assert '@viewer(inputs=["Gone"])' in path.read_text()
