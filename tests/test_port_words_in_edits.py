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

    assert _delete(path, "Gone").status == "ok"

    expected = text.replace(written, after)
    line = '        Gone = Port[File](direction="out", name="Text")\n'
    assert path.read_text() == expected.replace(line, "")
    if "lsp" not in written:
        flow = _find_workflows(_load_module(str(path)))["flow"]
        assert len(run(flow, {"Given": str(path)}, out_dir=tmp_path / "out")["Said"]) == 1


# What the decorator writes, the start of the line the refusal names, and its words.
STOPS = {
    "the only port of a check": (
        'output_validators=[{"cmd": "true", "ports": ["Gone"]}],',
        "    output_validators",
        "only port",
    ),
    "both words of a check's only port": (
        'output_validators=[{"cmd": "true", "ports": ["Gone", "Text"]}],',
        "    output_validators",
        "only port",
    ),
    "a dict of the file": ("mock_outputs=NAMING,", "NAMING", "is named in mock_outputs"),
    "a dict of dicts": (
        'mock_outputs={"B": "b", **NAMING},',
        "NAMING",
        "is named in mock_outputs",
    ),
    "a key that is a name": (
        'mock_outputs={WORD: "g"},',
        "WORD",
        "is named in mock_outputs",
    ),
    "a dict put together": (
        'mock_outputs=dict(Gone="g"),',
        "    mock_outputs",
        "cannot tell",
    ),
    "a dict that is not read": ("mock_outputs=made(),", "    mock_outputs", "cannot tell"),
    "a check of the file": (
        "output_validators=[CHECKING],",
        "CHECKING",
        "is named in output_validators",
    ),
    "checks that are not read": (
        "output_validators=made(),",
        "    output_validators",
        "cannot tell",
    ),
    "a check's ports": (
        'output_validators=[{"cmd": "true", "ports": made()}],',
        "    output_validators",
        "cannot tell",
    ),
    "a port of a check": (
        'output_validators=[{"cmd": "true", "ports": ["B", WORD]}],',
        "WORD",
        "is named in output_validators",
    ),
    "a text spread into its letters": (
        'output_validators=[{"cmd": "true", "ports": ["B", *"Gone"]}],',
        "    output_validators",
        "is named in output_validators",
    ),
    "a check made of another": (
        'output_validators=[{**CHECKING, "cmd": "true"}],',
        "CHECKING",
        "is named in output_validators",
    ),
    "a language server": ("lsp_servers=made(),", "    lsp_servers", "cannot tell"),
    "all of the decorator": ("**made(),", "    **made", "cannot tell"),
}
NAMING = """
WORD = "Text"
NAMING = {"Gone": "g"}
CHECKING = {"cmd": "true", "ports": ["B", "Gone"]}


def made():
    return {}
"""


@pytest.mark.parametrize(("written", "at", "says"), STOPS.values(), ids=STOPS.keys())
def test_what_a_deletion_cannot_take_out_refuses_it(
    tmp_path: Path, written: str, at: str, says: str
) -> None:
    text = HEAD + NAMING + ASKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    _refused(path, _delete(path, "Gone"), _line(text, at), "port 'Gone' of 'Asked'", says)
    assert path.read_text() == text


@pytest.mark.parametrize("written", ["mock_outputs=made(),", 'mock_outputs={"A": "a"},'])
def test_an_input_is_no_word_of_an_agent_s_outputs(tmp_path: Path, written: str) -> None:
    text = HEAD + NAMING + ASKED.replace("WRITTEN", written)
    path = _file(tmp_path, text)
    assert _delete(path, "A").status == "ok"
    assert written in path.read_text()


def test_a_subclass_s_own_mock_loses_the_port_too(tmp_path: Path) -> None:
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t", "B": "b"})\n'
    text = HEAD + ASKED.replace("WRITTEN", "") + sub + "class Again(Asked):\n    pass\n"
    path = _file(tmp_path, text)
    assert _delete(path, "Gone").status == "ok"
    assert 'mock_outputs={"B": "b"})\nclass Again' in path.read_text()


@pytest.mark.parametrize(
    ("command", "words"),
    [
        ('args=["{in.A}", "{out.B}"]', "{in.A}"),
        ('args=["{in.Doc}", "{out.B}"]', "{in.Doc}"),
        ('args=["{in}", "{out}"]', "{in}"),
        ('args=[ONE, "{out}"]', None),
        ('args=[f"{WORD}{{in.A}}"]', None),
        ('args=[f"{WORD}{{in}}"]', None),
    ],
)
def test_a_port_of_a_tool_s_command_is_not_deleted(
    tmp_path: Path, command: str, words: str | None
) -> None:
    """A command does not lose a word by a guess."""
    copy = COPY.replace('args=["{in.A}", "{out.B}"]', command).replace(
        'A = Port[File](direction="in")', 'A = Port[File](direction="in", name="Doc")'
    )
    text = HEAD + '\nWORD = "x"\nONE = "{in}"\n' + copy
    path = _file(tmp_path, text)
    line = _line(text, "ONE" if "ONE" in command else "@tool")
    says = "cannot tell" if "WORD" in command else "is named in the command"
    _refused(path, _delete(path, "A", "Copy"), line, "port 'A' of 'Copy'", says)
    assert path.read_text() == text
    assert words is None or words in text


def test_a_port_no_command_names_is_deleted(tmp_path: Path) -> None:
    more = COPY.replace('"{in.A}", ', '"{in.A}", *EXTRA, ') + '        C = Port[File]("in")\n'
    text = HEAD + '\nEXTRA = ["{in.B}", "{param.C}"]\n' + more.replace('("in")', '(direction="in")')
    path = _file(tmp_path, text)
    assert _delete(path, "C", "Copy").status == "ok"
    assert path.read_text() == text.replace('        C = Port[File](direction="in")\n', "")


def test_the_bare_word_of_two_inputs_is_no_port(tmp_path: Path) -> None:
    more = COPY.replace("{in.A}", "{in}") + '        C = Port[File](direction="in")\n'
    path = _file(tmp_path, HEAD + more)
    assert _delete(path, "C", "Copy").status == "ok"
    assert path.read_text() == HEAD + COPY.replace("{in.A}", "{in}")


def test_a_subclass_in_another_file_refuses_a_deletion_by_the_name(tmp_path: Path) -> None:
    """The word it has is the port's name, which no other check reads."""
    _file(tmp_path, "", "pyproject.toml")
    path = _file(tmp_path, HEAD + ASKED.replace("WRITTEN", ""))
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t"})\n'
    text = HEAD + "from edited import Asked" + sub + "class Again(Asked):\n    pass\n"
    other = _file(tmp_path, text + FLOW.replace("CLASS", "Asked"), "other.py")
    used = [{"file": str(other), "workflow": "flow", "instances": ["c"]}]
    before = path.read_text()
    said = _refused(path, _delete(path, "Gone", usedIn=used), _line(text, "@agent"), "'Again'")
    assert (said["class"], said["file"]) == ("Again", str(other))
    assert path.read_text() == before


def test_a_class_that_may_have_the_port_refuses_a_deletion(tmp_path: Path) -> None:
    sub = '\n\n@agent(prompt="y", transport="mock", mock_outputs={"Text": "t"})\n'
    text = (
        HEAD
        + "from nowhere import Unknown"
        + ASKED.replace("WRITTEN", "")
        + sub
        + "class Again(Unknown, Asked):\n    pass\n"
    )
    path = _file(tmp_path, text)
    _refused(path, _delete(path, "Gone"), _line(text, '@agent(prompt="y"'), "'Again'")
