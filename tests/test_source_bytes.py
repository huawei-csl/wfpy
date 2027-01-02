"""A workflow file is read as Python reads it and written back as it was.

The sidecar edits a file in place: its encoding (a byte order mark, a coding
line), and its line ends are the file's, and stay so after an edit. Each
test writes a file in one form, edits it as the IDE does, and reads the
bytes: they are the bytes the same edit writes into an ordinary file (UTF-8,
LF, no byte order mark), put in the form, and Python imports them to the
values the edit asked for. Every reader that draws a file reads it alike.
"""

from __future__ import annotations

import ast
import dis
import gc
import hashlib
import importlib.util
import itertools
import json
import os
import subprocess
import sys
import tempfile
import tokenize
import types
from pathlib import Path

import pytest

from wfpy._source_bytes import SourceError, decode_source, read_source, revision_of
from wfpy.rewrite import RewriteEngine
from wfpy.sidecar import _handle_request

REPO = Path(__file__).resolve().parents[1]
BOM = b"\xef\xbb\xbf"

AGENT = '''from wfpy import Port, agent


@agent(prompt="{in.Subject}")
class Gen:
    """ACC"""

    class Ports:
        Subject = Port[str](direction="in")
        Out = Port[str](direction="out")
'''

FLOW = '''from wfpy import Port, connect, task, workflow


@task
class Text:
    """A string: ACC."""

    text: str

    class Ports:
        Out = Port[str](direction="out")


@workflow(outputs={"Out": str, "Log": str})
def flow():
    front = Text(text="front ACC")
    back = Text(text="back")
    connect(front.Out, "Out")
    connect(back.Out, "Log")
'''


# A form: how a text is put in a file. The coding line, when the form has
# one, is the file's first line.
FORMS = {
    "lf": (None, "utf-8", "\n"),
    "crlf": (None, "utf-8", "\r\n"),
    "cr": (None, "utf-8", "\r"),
    "bom": (None, "utf-8-sig", "\n"),
    "bom-crlf": (None, "utf-8-sig", "\r\n"),
    "utf-8-coding": ("utf-8", "utf-8", "\n"),
    "latin-1": ("latin-1", "latin-1", "\n"),
    "latin-1-crlf": ("latin-1", "latin-1", "\r\n"),
    "cp1252": ("cp1252", "cp1252", "\n"),
    "shift_jis": ("shift_jis", "shift_jis", "\n"),
}
ACCENT = {"shift_jis": "日本語"}
# The forms whose bytes are not UTF-8: an edit of one is written only when
# the caller says it reads and writes the file as bytes (`nonUtf8Writes`).
NOT_UTF8 = {"latin-1", "latin-1-crlf", "cp1252", "shift_jis"}


def _asked(form: str, args: dict) -> dict:
    return {**args, "nonUtf8Writes": True} if form in NOT_UTF8 else dict(args)


def _text(template: str, form: str, accent: str | None = None) -> str:
    coding = FORMS[form][0]
    text = template.replace("ACC", accent or ACCENT.get(form, "café"))
    return (f"# -*- coding: {coding} -*-\n" + text) if coding else text


def _bytes(text: str, form: str) -> bytes:
    """`text`, with `\\n` line ends, put in `form`."""
    _coding, encoding, end = FORMS[form]
    return text.replace("\n", end).encode(encoding)


def _ordinary(text: str) -> str:
    """The twin of `text` in an ordinary file: its coding line says utf-8."""
    first, _, rest = text.partition("\n")
    return ("# -*- coding: utf-8 -*-\n" + rest) if "coding:" in first else text


def _in_form(ordinary: bytes, form: str) -> bytes:
    """What an ordinary file's bytes are in `form`: its coding line, its
    encoding and byte order mark, its line ends."""
    text = ordinary.decode("utf-8")
    coding = FORMS[form][0]
    if coding:
        text = text.replace("# -*- coding: utf-8 -*-", f"# -*- coding: {coding} -*-", 1)
    return _bytes(text, form)


def _send(file: Path, op: str, **args: object) -> dict:
    reply = _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})
    return {
        "status": reply.status,
        "message": reply.message,
        "revision": reply.revision,
        "diagnostic": reply.diagnostic or {},
        "changedFiles": reply.changedFiles,
    }


_imports = itertools.count()


def _imported(path: Path):
    """The module Python makes of `path`."""
    spec = importlib.util.spec_from_file_location(f"source_bytes_case_{next(_imports)}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _edit_both(
    tmp_path: Path, template: str, form: str, op: str, **args: object
) -> tuple[dict, bytes, dict, bytes]:
    """`op` on the file in `form`, and on its ordinary twin: the replies and the bytes."""
    text = _text(template, form)
    twin = tmp_path / "twin" / "flow.py"
    twin.parent.mkdir()
    twin.write_bytes(_ordinary(text).encode("utf-8"))
    file = tmp_path / "form" / "flow.py"
    file.parent.mkdir()
    file.write_bytes(_bytes(text, form))
    accent = ACCENT.get(form, "café")
    args = json.loads(json.dumps(args, ensure_ascii=False).replace("ACC", accent))
    twin_reply = _send(twin, op, **args)
    reply = _send(file, op, **_asked(form, args))
    return reply, file.read_bytes(), twin_reply, twin.read_bytes()


# ── Reading: as Python does ────────────────────────────────────────────


SAMPLES = {
    "lf": b"x = 1\ny = 2\n",
    "crlf": b"x = 1\r\ny = 2\r\n",
    "cr": b"x = 1\ry = 2\r",
    "mixed": b"x = 1\r\ny = 2\nz = 3\r\n",
    "no-final-newline": b"x = 1\r\ny = 2",
    "bom": BOM + b'x = "caf\xc3\xa9"\n',
    "bom-crlf": BOM + b'x = "caf\xc3\xa9"\r\ny = 2\r\n',
    "latin-1": b'# -*- coding: latin-1 -*-\nx = "caf\xe9"\n',
    "cp1252": b'# coding: cp1252\nx = "\x80 caf\xe9"\n',
    "coding-on-line-2": b'#!/usr/bin/env python\n# vim: set fileencoding=latin-1 :\nx = "\xe9"\n',
    "shift_jis": '# coding: shift_jis\nx = "日本語"\r\n'.encode("shift_jis"),
    "empty": b"",
}


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_a_file_is_read_as_python_reads_it(tmp_path: Path, name: str) -> None:
    data = SAMPLES[name]
    file = tmp_path / "f.py"
    file.write_bytes(data)
    # `tokenize.open` is the standard library's reading of a source file.
    with tokenize.open(file) as handle:
        assert decode_source(data).text == handle.read()
    # And Python compiles the text to the program it compiles the bytes to.
    assert ast.dump(ast.parse(decode_source(data).text)) == ast.dump(ast.parse(data))


@pytest.mark.parametrize("name", sorted(SAMPLES))
def test_its_own_text_gives_back_its_bytes(name: str) -> None:
    source = decode_source(SAMPLES[name])
    assert source.encode(source.text, non_utf8=True) == SAMPLES[name]


@pytest.mark.parametrize(
    ("data", "added"),
    [
        (b"x = 1\r\ny = 2\r\n", b"x = 1\r\nw = 0\r\ny = 2\r\n"),
        (b"x = 1\ry = 2\r", b"x = 1\rw = 0\ry = 2\r"),
        (b"x = 1\r\ny = 2", b"x = 1\r\nw = 0\r\ny = 2"),
        (BOM + b"x = 1\n", BOM + b"x = 1\nw = 0\n"),
    ],
)
def test_a_line_the_edit_adds_takes_the_files_line_end(data: bytes, added: bytes) -> None:
    source = decode_source(data)
    assert source.encode(source.text.replace("x = 1\n", "x = 1\nw = 0\n")) == added


MIXED = b"a = 1\r\nb = 2\nc = 3\r\nd = 4\re = 5\n"


def test_in_a_file_of_mixed_line_ends_every_line_kept_keeps_its_own() -> None:
    source = decode_source(MIXED)
    # Two lines end with CRLF, two with LF: the first of them is the file's.
    assert source.newline == "\r\n"
    edited = source.text.replace("b = 2\n", "").replace("d = 4\n", "d = 4\nn = 0\n")
    assert source.encode(edited) == b"a = 1\r\nc = 3\r\nd = 4\rn = 0\r\ne = 5\n"


def test_in_a_file_of_mixed_line_ends_a_line_written_over_keeps_its_end() -> None:
    source = decode_source(MIXED)
    assert source.encode(source.text.replace("b = 2", "b = 3")) == MIXED.replace(b"b = 2", b"b = 3")
    # Two lines for one: the block grew, and its lines take the file's end.
    grown = source.text.replace("b = 2\n", "b = 3\nb2 = 4\n")
    assert source.encode(grown) == MIXED.replace(b"b = 2\n", b"b = 3\r\nb2 = 4\r\n")


def test_a_line_repeated_through_a_long_file_is_matched_as_any_other() -> None:
    # Blank lines between two edits of a file of 250 lines: difflib's
    # autojunk takes a line found more than three times in it for junk and
    # matches it only next to a line that matched, so these three would be
    # put in the block that grew and take the file's end.
    lines = [b"x = 0\r\n", b"\n", b"\n", b"\n", b"y = 0\r\n"]
    lines += [(b"" if i % 50 == 0 else b"v%d = %d" % (i, i)) + b"\r\n" for i in range(5, 250)]
    source = decode_source(b"".join(lines))
    text = source.text.split("\n")
    text[0:1] = ["x = 1", "x2 = 1"]
    text[5] = "y = 1"
    text[-2] = "last = 1"
    written = source.encode("\n".join(text)).splitlines(keepends=True)
    assert written[:6] == [b"x = 1\r\n", b"x2 = 1\r\n", b"\n", b"\n", b"\n", b"y = 1\r\n"]
    assert written[-1] == b"last = 1\r\n"


def test_the_files_line_end_is_the_most_frequent_the_first_on_a_tie() -> None:
    assert decode_source(b"a = 1\nb = 2\r\nc = 3\r\n").newline == "\r\n"
    assert decode_source(b"a = 1\nb = 2\r\n").newline == "\n"
    assert decode_source(b"a = 1\r\nb = 2\n").newline == "\r\n"
    assert decode_source(b"a = 1").newline == "\n"


@pytest.mark.parametrize(
    ("data", "text", "encoding", "char"),
    [
        (b"# coding: latin-1\nx = 1\n", 'x = "\u65e5"', "iso-8859-1", "\u65e5"),
        (b"# coding: ascii\nx = 1\n", 'x = "caf\u00e9"', "ascii", "\u00e9"),
        (b"x = 1\n", 'x = "\ud800"', "utf-8", "\ud800"),
    ],
)
def test_a_character_the_encoding_has_no_bytes_for_is_refused(
    data: bytes, text: str, encoding: str, char: str
) -> None:
    source = decode_source(data, "/w/flow.py")
    with pytest.raises(SourceError) as refused:
        source.encode(source.text + text + "\n", non_utf8=True)
    assert refused.value.code == "unencodable_character"
    assert refused.value.details["character"] == char
    assert refused.value.details["line"] == source.text.count("\n") + 1
    assert f"flow.py is written in {encoding}, which has no {char!r}" in refused.value.message


def test_bytes_the_codec_does_not_give_back_alike_are_not_written() -> None:
    # cp932 reads 87 90 and 81 E0 as the same character, and writes it 81 E0.
    data = b"# coding: cp932\nx = 1\ny = '\x87\x90'\n"
    source = decode_source(data, "flow.py")
    with pytest.raises(SourceError) as refused:
        source.encode(source.text.replace("x = 1", "x = 2"), non_utf8=True)
    assert refused.value.code == "lossy_source_encoding"
    assert refused.value.details["line"] == 3


@pytest.mark.parametrize(
    ("data", "code", "words"),
    [
        (
            b"# coding: no-such-codec\nx = 1\n",
            "unknown_source_encoding",
            "'no-such-codec', an encoding Python does not know (line 1)",
        ),
        (
            b"# coding: utf-16\nx = 1\n",
            "unknown_source_encoding",
            "utf-16, an encoding Python reads no source in",
        ),
        (
            b"x = 1\ny = 2\nz = '\xe9'\n",
            "undecodable_source",
            "byte 17 (line 3) is not valid utf-8",
        ),
        (b"x = '\xe9'\n", "undecodable_source", "byte 5 (line 1) is not valid utf-8"),
        (
            b"\xff\xfex\x00=\x001\x00\n\x00",
            "undecodable_source",
            "byte 0 (line 1) is not valid utf-8",
        ),
        (
            BOM + b"# coding: latin-1\nx = 1\n",
            "undecodable_source",
            "byte order mark and its coding line names latin-1 (line 1)",
        ),
        (
            BOM + b"# coding: klingon\nx = 1\n",
            "undecodable_source",
            "byte order mark and its coding line names klingon (line 1)",
        ),
        (b"# coding: ascii\nx = '\xe9'\n", "undecodable_source", "is not valid ascii"),
        (
            b"# coding: hex\nx = 1\n",
            "unknown_source_encoding",
            "hex, an encoding Python reads no source",
        ),
    ],
)
def test_a_file_python_cannot_read_is_refused_by_its_code(
    data: bytes, code: str, words: str
) -> None:
    # Python refuses each of them too (3.10 a null byte with a ValueError).
    with pytest.raises((SyntaxError, ValueError)):
        compile(data, "flow.py", "exec")
    with pytest.raises(SourceError) as refused:
        decode_source(data, "/w/flow.py")
    assert refused.value.code == code
    assert words in refused.value.message
    assert refused.value.message.startswith("flow.py cannot be read: ")


# ── The three faults, through the sidecar as the IDE runs it ──────────


def _sidecar(file: Path, request: dict) -> dict:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.sidecar"],
        input=json.dumps({"file": str(file), **request}) + "\n",
        capture_output=True,
        text=True,
        env=env,
        cwd=file.parent,
        check=False,
    )
    return json.loads(done.stdout.strip().splitlines()[-1])


@pytest.mark.parametrize(
    "form", ["latin-1", "crlf", "bom", "latin-1-crlf", "bom-crlf", "cp1252", "shift_jis"]
)
def test_a_prompt_edit_keeps_the_files_encoding_and_line_ends(tmp_path: Path, form: str) -> None:
    text = _text(AGENT, form)
    file = tmp_path / "flow.py"
    file.write_bytes(_bytes(text, form))
    accent = ACCENT.get(form, "café")
    prompt = json.dumps(f"{accent} {{in.Subject}}", ensure_ascii=False)
    reply = _sidecar(
        file,
        {
            "op": "wfpy.mergeDefinitionAnnotationArgs",
            "args": _asked(
                form,
                {"entityType": "Gen", "annotationName": "agent", "argUpdates": {"prompt": prompt}},
            ),
        },
    )
    assert reply["status"] == "ok", reply
    expected = text.replace('prompt="{in.Subject}"', f"prompt={prompt}")
    assert file.read_bytes() == _bytes(expected, form)
    module = _imported(file)
    assert module.Gen._wfpy_meta.agent_spec.prompt == f"{accent} {{in.Subject}}"
    assert module.Gen.__doc__ == accent


@pytest.mark.parametrize("form", ["crlf", "cr", "bom-crlf", "latin-1-crlf"])
@pytest.mark.parametrize(
    ("op", "args"),
    [
        (
            "createNode",
            {
                "workflow": "flow",
                "type": "Text",
                "name": "extra",
                "params": {"text": '"extra ACC"'},
            },
        ),
        ("deleteNode", {"workflow": "flow", "name": "back"}),
        ("createTaskType", {"kind": "task", "name": "Splitter"}),
    ],
)
def test_an_edit_that_adds_or_removes_lines_writes_the_files_line_ends(
    tmp_path: Path, form: str, op: str, args: dict
) -> None:
    reply, data, twin_reply, twin_data = _edit_both(tmp_path, FLOW, form, op, **args)
    assert reply["status"] == twin_reply["status"] == "ok", reply
    assert data == _in_form(twin_data, form)
    end = FORMS[form][2].encode()
    assert data.count(end) == twin_data.count(b"\n")


# ── What is refused, and that a refusal writes nothing ─────────────────


def test_an_edit_the_encoding_cannot_carry_is_refused_and_writes_nothing(tmp_path: Path) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "latin-1"), "latin-1")
    file.write_bytes(data)
    reply = _send(
        file,
        "updateNodeParameter",
        workflow="flow",
        entity="back",
        parameterName="text",
        newValue='"\u65e5\u672c"',
        nonUtf8Writes=True,
    )
    assert reply["status"] == "error"
    assert reply["diagnostic"]["code"] == "unencodable_character"
    assert reply["message"] == (
        "The edit was not written: flow.py is written in iso-8859-1, "
        "which has no '\u65e5' (U+65E5, line 18)."
    )
    assert file.read_bytes() == data
    assert sorted(p.name for p in tmp_path.iterdir()) == ["flow.py"]


@pytest.mark.parametrize(
    ("data", "code"),
    [
        (b"# coding: no-such-codec\n" + FLOW.encode(), "unknown_source_encoding"),
        (FLOW.replace("ACC", "caf\u00e9").encode("latin-1"), "undecodable_source"),
    ],
)
@pytest.mark.parametrize(
    ("op", "args"),
    [
        ("listTaskTypes", {}),
        ("deleteNode", {"workflow": "flow", "name": "back"}),
        ("deleteNode", {"workflow": "flow", "name": "back", "nonUtf8Writes": True}),
    ],
)
def test_a_file_python_cannot_read_is_refused_by_every_op_but_the_drawing(
    tmp_path: Path, data: bytes, code: str, op: str, args: dict
) -> None:
    file = tmp_path / "flow.py"
    file.write_bytes(data)
    reply = _send(file, op, **args)
    assert reply["status"] == "error"
    assert reply["diagnostic"]["code"] == code
    assert reply["message"].startswith("flow.py cannot be read: ")
    assert reply["message"].count(". ") == 0
    assert file.read_bytes() == data
    # The drawing is made from its bytes read as UTF-8, with the reason at
    # its line (the coding line, the byte that is not UTF-8).
    drawn = _send(file, "exportGraph", workflow="flow")
    assert drawn["status"] == "ok", drawn
    graph = drawn["diagnostic"]["graph"]
    assert graph["partial"] is True
    assert {n["id"] for n in graph["nodes"]} >= {"front", "back"}
    [error] = graph["errors"]
    assert error["message"] == reply["message"] + " It is drawn from its bytes read as UTF-8."
    assert error["location"]["line"] == reply["diagnostic"]["line"]
    # Both say a revision: of the bytes read as UTF-8, as before for one
    # whose bytes are UTF-8 (the SHA-256 of its bytes here).
    assert reply["revision"] == drawn["revision"] != ""
    if code == "unknown_source_encoding":
        assert reply["revision"] == "sha256:" + hashlib.sha256(data).hexdigest()


# ── The revision ───────────────────────────────────────────────────────


def test_the_revision_of_an_ordinary_file_is_the_sha256_of_its_bytes(tmp_path: Path) -> None:
    file = tmp_path / "flow.py"
    file.write_bytes(_bytes(_text(FLOW, "lf"), "lf"))
    reply = _send(file, "listTaskTypes")
    assert reply["revision"] == "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()
    edited = _send(file, "deleteNode", workflow="flow", name="back")
    assert edited["revision"] == "sha256:" + hashlib.sha256(file.read_bytes()).hexdigest()


@pytest.mark.parametrize("form", ["crlf", "cr", "bom", "bom-crlf"])
def test_a_file_and_its_ordinary_twin_have_one_revision(tmp_path: Path, form: str) -> None:
    """The revision is computed over the text Python reads: a CRLF file had
    the revision of its LF twin before, and keeps it; the byte order mark is
    no part of it, in every reply, the error's too."""
    reply, _data, twin_reply, _twin = _edit_both(
        tmp_path, FLOW, form, "deleteNode", workflow="flow", name="back"
    )
    assert reply["revision"] == twin_reply["revision"]
    refused = _send(
        tmp_path / "form" / "flow.py", "deleteNode", workflow="flow", name="no_such_node"
    )
    assert refused["status"] == "error"
    assert refused["revision"] == twin_reply["revision"]
    asked = _send(
        tmp_path / "form" / "flow.py",
        "deleteNode",
        workflow="flow",
        name="front",
        expectedRevision=twin_reply["revision"],
    )
    assert asked["status"] == "ok", asked


# ── The other files an op writes ───────────────────────────────────────


PACKAGE = {
    "pyproject.toml": "[project]\nname = 'p'\n",
    "pkg/__init__.py": '"""The package: ACC."""\nfrom .text import Text\n\n__all__ = ["Text"]\n',
    "pkg/text.py": '''from wfpy import Port, task


@task
class Text:
    """ACC"""

    text: str

    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        return self.text
''',
    "pkg/flow.py": '''from wfpy import connect, workflow

from pkg import Text


@workflow(outputs={"Out": str})
def flow():
    """ACC"""
    front = Text(text="ACC")
    connect(front.Out, "Out")
''',
    ".wfpy/templates/agent/house.py": '''"""House agent
The house agent: ACC.
"""
from wfpy import Port, agent


@agent(prompt="ACC: {in.In}", transport="acp")
class House:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
''',
}


def _project(root: Path, form: str, twin: bool = False) -> None:
    """The package in `form`, or its ordinary twin."""
    for name, template in PACKAGE.items():
        path = root / name
        path.parent.mkdir(parents=True, exist_ok=True)
        text = template.replace("ACC", "café") if name.endswith(".toml") else _text(template, form)
        path.write_bytes(_ordinary(text).encode("utf-8") if twin else _bytes(text, form))


def _files(root: Path) -> dict[str, bytes]:
    return {str(p.relative_to(root)): p.read_bytes() for p in sorted(root.rglob("*.py"))}


@pytest.mark.parametrize("form", ["crlf", "bom", "latin-1", "latin-1-crlf"])
@pytest.mark.parametrize(
    ("file", "op", "args"),
    [
        # A port renamed in its class and in the workflows the IDE names (`usedIn`).
        (
            "pkg/text.py",
            "renamePort",
            {
                "entity": "Text",
                "portDirection": "output",
                "portName": "Out",
                "newValue": "Value",
                "usedIn": "USES",
            },
        ),
        # A class made in a package, exported from its `__init__.py`.
        (
            "pkg/flow.py",
            "createTaskType",
            {"kind": "task", "name": "Made", "updatePackageExports": True},
        ),
        # A class made from a template of the workspace, written in the same form.
        ("pkg/flow.py", "createTaskType", {"kind": "agent", "name": "House", "template": "house"}),
    ],
)
def test_every_file_an_op_writes_keeps_its_form(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str, file: str, op: str, args: dict
) -> None:
    monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    replies, after = {}, {}
    for which, root in (("form", tmp_path / "form"), ("twin", tmp_path / "twin")):
        _project(root, form, twin=which == "twin")
        monkeypatch.syspath_prepend(str(root))
        asked = _asked(form, args)
        if asked.get("usedIn") == "USES":
            asked["usedIn"] = _send(root / file, "portUses", entity="Text")["diagnostic"]["usedIn"]
        replies[which] = _send(root / file, op, **asked)
        after[which] = _files(root)
    assert replies["form"]["status"] == replies["twin"]["status"] == "ok", replies
    changed = len(replies["form"]["changedFiles"] or [])
    assert changed == len(replies["twin"]["changedFiles"] or []) >= (0 if "template" in args else 1)
    for name, twin_bytes in after["twin"].items():
        assert after["form"][name] == _in_form(twin_bytes, form), name


def test_an_edit_a_second_file_cannot_carry_writes_no_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The class is UTF-8, a workflow using it latin-1: a port name latin-1
    has no bytes for is refused before any file is staged."""
    root = tmp_path / "p"
    _project(root, "latin-1")
    text_py = root / "pkg/text.py"
    text_py.write_bytes(text_py.read_bytes().decode("latin-1").replace("latin-1", "utf-8").encode())
    monkeypatch.syspath_prepend(str(root))
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    before = {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
    reply = _send(
        text_py,
        "renamePort",
        entity="Text",
        portDirection="output",
        portName="Out",
        newValue="Out\u65e5",
        usedIn=uses,
        nonUtf8Writes=True,
    )
    assert reply["diagnostic"]["code"] == "unencodable_character", reply
    assert "flow.py is written in iso-8859-1" in reply["message"]
    assert {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()} == before


def test_a_save_that_fails_midway_puts_back_the_bytes_it_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "p"
    _project(root, "latin-1-crlf")
    monkeypatch.syspath_prepend(str(root))
    uses = _send(root / "pkg/text.py", "portUses", entity="Text")["diagnostic"]["usedIn"]
    before = _files(root)
    original = Path.replace

    def failing(self: Path, target: str | Path) -> Path:
        if str(target).endswith("flow.py"):
            raise OSError("disk full")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", failing)
    reply = _send(
        root / "pkg/text.py",
        "renamePort",
        entity="Text",
        portDirection="output",
        portName="Out",
        newValue="Value",
        usedIn=uses,
        nonUtf8Writes=True,
    )
    assert reply["diagnostic"]["code"] == "write_failed", reply
    assert _files(root) == before
    # And no copy staged beside a file is left.
    assert not [p.name for p in (root / "pkg").iterdir() if p.name.startswith("tmp")]


# ── The drawing reads the file alike ───────────────────────────────────


def _take_its_word(graph: dict, file: Path) -> None:
    """Out of `graph` the word for its file's text, once it is read: two files
    whose coding lines differ are two texts, of two words."""
    words = graph["meta"].pop("sourceRevisions")
    assert words == {str(file): revision_of(read_source(file).text)}


def _graph_without_paths(reply: dict, root: Path) -> str:
    return json.dumps(reply["diagnostic"], sort_keys=True).replace(str(root), "<root>")


@pytest.mark.parametrize("form", ["crlf", "cr", "bom", "bom-crlf"])
def test_a_file_is_drawn_as_its_ordinary_twin(tmp_path: Path, form: str) -> None:
    """Same nodes, same lines and columns: a byte order mark is no column,
    and a CRLF is one line end."""
    for which in ("form", "twin"):
        (tmp_path / which).mkdir()
        (tmp_path / which / "flow.py").write_bytes(
            _bytes(_text(FLOW, form), form) if which == "form" else _text(FLOW, "lf").encode()
        )
    replies = {
        which: _send(tmp_path / which / "flow.py", "exportGraph", workflow="flow")
        for which in ("form", "twin")
    }
    assert replies["form"]["status"] == "ok", replies["form"]
    assert _graph_without_paths(replies["form"], tmp_path / "form") == _graph_without_paths(
        replies["twin"], tmp_path / "twin"
    )
    assert '"line"' in _graph_without_paths(replies["form"], tmp_path / "form")


@pytest.mark.parametrize("form", ["crlf", "bom", "latin-1", "shift_jis"])
def test_a_file_that_does_not_parse_is_drawn_with_its_faults_at_their_places(
    tmp_path: Path, form: str
) -> None:
    broken = FLOW.replace('    back = Text(text="back")\n', '    back = Text(text="back"\n')
    replies = {}
    for which in ("form", "twin"):
        file = tmp_path / which / "flow.py"
        file.parent.mkdir()
        text = _text(broken, form)
        file.write_bytes(_bytes(text, form) if which == "form" else _ordinary(text).encode("utf-8"))
        replies[which] = _send(file, "exportGraph", workflow="flow")
    graph = replies["form"]["diagnostic"]["graph"]
    assert graph["partial"] is True
    assert [e["location"]["line"] for e in graph["errors"]] == [
        e["location"]["line"] for e in replies["twin"]["diagnostic"]["graph"]["errors"]
    ]
    assert {n["id"] for n in graph["nodes"]} >= {"front", "back"}
    for which, reply in replies.items():
        _take_its_word(reply["diagnostic"]["graph"], tmp_path / which / "flow.py")
    assert _graph_without_paths(replies["form"], tmp_path / "form") == _graph_without_paths(
        replies["twin"], tmp_path / "twin"
    )


@pytest.mark.parametrize("form", ["crlf", "cr", "bom", "bom-crlf", "latin-1", "shift_jis"])
def test_a_fault_is_at_pythons_line_and_column(tmp_path: Path, form: str) -> None:
    """On the first line too: a byte order mark is no column."""
    from wfpy.rewrite import unparsed_file_graph

    errors = {}
    for which in ("form", "twin"):
        file = tmp_path / which / "flow.py"
        file.parent.mkdir()
        text = _text('x = ("ACC",\ny = 2\n', form)
        file.write_bytes(_bytes(text, form) if which == "form" else _ordinary(text).encode("utf-8"))
        errors[which] = unparsed_file_graph(str(file))["errors"]
    first = 2 if FORMS[form][0] else 1
    with pytest.raises(SyntaxError) as python:
        compile(_bytes(_text('x = ("ACC",\ny = 2\n', form), form), "flow.py", "exec")
    assert errors["form"][0]["location"]["line"] == python.value.lineno == first
    assert errors["form"][0]["location"]["column"] == python.value.offset
    assert _alike(errors["form"], tmp_path / "form") == _alike(errors["twin"], tmp_path / "twin")


def test_a_file_nothing_can_be_drawn_of_names_pythons_line(tmp_path: Path) -> None:
    from wfpy.rewrite import unparsed_file_graph

    file = tmp_path / "flow.py"
    file.write_bytes(b'# coding: latin-1\n"""caf\xe9"""\nx = (\n')
    error = unparsed_file_graph(str(file))["errors"][0]
    assert error["location"]["line"] == 3
    assert "never closed" in error["message"]


LATIN_1_PROJECT = {
    "pyproject.toml": b"[project]\nname = 'p'\n",
    "pkg/__init__.py": b'# coding: latin-1\n"""caf\xe9"""\nfrom .text import Text\n',
    "pkg/text.py": (
        b"# coding: latin-1\nfrom wfpy import Port, guard, task\n\n\n"
        b'@task\nclass Text:\n    """caf\xe9"""\n\n'
        b'    text: str\n\n    class Ports:\n        Out = Port[str](direction="out")\n\n'
        b"    @guard(lambda self: True)\n"
        b"    def action(self) -> str:\n        return self.text\n"
    ),
    "pkg/flow.py": (
        b"# coding: latin-1\nfrom wfpy import connect, workflow\n\nfrom pkg import Text\n\n\n"
        b'@workflow(outputs={"Out": str})\ndef flow():\n    """caf\xe9"""\n'
        b'    front = Text(text="caf\xe9")\n'
        b'    connect(front.Out, "Out")\n    raise RuntimeError("drawn, not run")\n'
    ),
    "pkg/factory.py": (
        b"# coding: latin-1\nfrom wfpy import connect, workflow\n\nfrom pkg import Text\n\n\n"
        b'def made(label: str = "caf\xe9"):\n'
        b'    @workflow(outputs={"Out": str})\n    def inner():\n'
        b'        t = Text(text=label)\n        connect(t.Out, "Out")\n\n    return inner\n'
    ),
    # Two workflows, one calling the other: `wfpy plan` draws the entry.
    "pkg/two.py": (
        b"# coding: latin-1\nfrom wfpy import connect, workflow\n\nfrom pkg import Text\n\n\n"
        b'@workflow(outputs={"Out": str})\ndef helper():\n    """caf\xe9"""\n'
        b'    h = Text(text="caf\xe9")\n    connect(h.Out, "Out")\n\n\n'
        b'@workflow(outputs={"Out": str})\ndef main():\n'
        b'    m = helper()\n    connect(m.Out, "Out")\n'
    ),
}


def _write_latin_1_project(root: Path, twin: bool) -> None:
    for name, data in LATIN_1_PROJECT.items():
        (root / name).parent.mkdir(parents=True, exist_ok=True)
        if twin and name.endswith(".py"):
            data = (
                data.decode("latin-1").replace("coding: latin-1", "coding: utf-8").encode("utf-8")
            )
        (root / name).write_bytes(data)


@pytest.fixture
def latin_1(tmp_path: Path) -> Path:
    """A project in latin-1, and beside it its twin in UTF-8 (`twin/`)."""
    _write_latin_1_project(tmp_path / "p", twin=False)
    _write_latin_1_project(tmp_path / "twin", twin=True)
    return tmp_path / "p"


def _actors(document: dict) -> list[str]:
    graph = document.get("graph", document)
    return [n["label"] for n in graph["nodes"] if not str(n.get("kind", "")).startswith("wf-")]


def _alike(found: object, root: Path) -> str:
    return json.dumps(found, sort_keys=True, default=str).replace(str(root), "<root>")


def test_the_readers_that_draw_read_a_latin_1_file(latin_1: Path) -> None:
    from wfpy._project_index import ProjectIndex, port_uses
    from wfpy._source_text import parsed
    from wfpy._static_plan import may_hold_workflow, static_graph_document
    from wfpy._workflow_instance import _declared_workflow_ports
    from wfpy.partial import build_partial_graph
    from wfpy.rewrite import _static_exports

    flow = latin_1 / "pkg/flow.py"
    assert ProjectIndex.for_file(flow).text(flow) == LATIN_1_PROJECT["pkg/flow.py"].decode(
        "latin-1"
    )
    uses = port_uses(str(latin_1 / "pkg/text.py"), "Text")["usedIn"]
    assert sorted(use["workflow"] for use in uses) == ["flow", "helper", "inner"]
    found = parsed(str(flow))
    assert found is not None and 'Text(text="café")' in found[0]
    assert may_hold_workflow(str(flow), "flow") and not may_hold_workflow(
        str(flow), "nothing_of_it"
    )
    assert _declared_workflow_ports(flow, "flow") == ([], ["Out"])
    assert _static_exports(latin_1 / "pkg/__init__.py") == frozenset({"Text"})
    twin = latin_1.parent / "twin"
    raised = RuntimeError("drawn, not run")
    for draw in (static_graph_document, build_partial_graph):
        document = draw(str(flow), "flow", raised)
        other = draw(str(twin / "pkg/flow.py"), "flow", raised)
        assert document is not None and _actors(document) == ["front"]
        if draw is build_partial_graph:
            _take_its_word(document["graph"], flow)
            _take_its_word(other["graph"], twin / "pkg/flow.py")
        assert _alike(document, latin_1) == _alike(other, twin)


def test_a_file_python_cannot_read_is_drawn_with_the_reason(tmp_path: Path) -> None:
    from wfpy._static_plan import static_graph_document

    file = tmp_path / "flow.py"
    file.write_bytes(FLOW.replace("ACC", "caf\u00e9").encode("latin-1"))
    drawn = static_graph_document(str(file), "flow", RuntimeError("x"))
    assert drawn is not None and _actors(drawn) == ["front", "back"]
    [error] = drawn["errors"]
    assert error["line"] == 6 and "flow.py cannot be read: byte" in error["message"]


def test_wfpy_plan_draws_the_entry_of_a_latin_1_file_of_two_workflows(latin_1: Path) -> None:
    command = [sys.executable, "-m", "wfpy.cli", "plan", "pkg/two.py", "--format", "graph"]
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(latin_1)])}
    done = subprocess.run(
        command, cwd=latin_1, capture_output=True, text=True, env=env, check=False
    )
    assert done.returncode == 0, done.stderr[-2000:]
    assert json.loads(done.stdout)["graph"]["id"] == "wf:main"


def test_a_template_in_latin_1_is_offered(tmp_path: Path) -> None:
    from wfpy.type_templates import read_template

    path = tmp_path / "house.py"
    path.write_bytes(
        b'# coding: latin-1\n"""House agent\nCaf\xe9.\n"""\nfrom wfpy import Port, agent\n\n\n'
        b'@agent(prompt="caf\xe9", transport="acp")\nclass House:\n    class Ports:\n'
        b'        In = Port[str](direction="in")\n        Out = Port[str](direction="out")\n'
    )
    template = read_template(path, "agent", "workspace")
    assert template.problem is None, template.problem
    assert template.description == "Café."


@pytest.mark.parametrize("workflow", ["flow", "inner"])
def test_wfpy_plan_draws_a_latin_1_file(latin_1: Path, workflow: str) -> None:
    """`flow` raises as it is built, and is drawn from the source; `inner` is
    a factory's, which the plan finds in the source and calls."""
    file = "pkg/factory.py" if workflow == "inner" else "pkg/flow.py"
    documents = []
    for root in (latin_1, latin_1.parent / "twin"):
        command = [
            sys.executable,
            "-m",
            "wfpy.cli",
            "plan",
            file,
            "--format",
            "graph",
            "--best-effort",
            "--workflow",
            workflow,
        ]
        env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO / "src"), str(root)])}
        done = subprocess.run(
            command, cwd=root, capture_output=True, text=True, env=env, check=False
        )
        assert done.returncode == 0, done.stderr[-2000:]
        document = json.loads(done.stdout)
        _take_its_word(document["graph"], root / file)
        documents.append(_alike(document, root))
    assert _actors(json.loads(documents[0].replace("<root>", str(latin_1)))) == (
        ["t"] if workflow == "inner" else ["front"]
    )
    assert documents[0] == documents[1]


def test_read_source_keeps_the_files_bytes(tmp_path: Path) -> None:
    file = tmp_path / "flow.py"
    file.write_bytes(SAMPLES["bom-crlf"])
    source = read_source(file)
    assert (source.data, source.encoding, source.newline, source.text) == (
        SAMPLES["bom-crlf"],
        "utf-8-sig",
        "\r\n",
        'x = "café"\ny = 2\n',
    )


# ── Python's reading of the first two lines ─────────────────────────────


def _python_reads(data: bytes) -> bool:
    try:
        compile(data, "flow.py", "exec")
    except (SyntaxError, ValueError):
        return False
    return True


FIRST_LINES = {
    # A byte order mark and a coding line: Python reads the file when the
    # line names UTF-8, by any of its names, and refuses it else.
    "bom-utf-8": BOM + b"# coding: utf-8\nx = '\xc3\xa9'\n",
    "bom-utf8": BOM + b"# coding: utf8\nx = '\xc3\xa9'\n",
    "bom-UTF_8": BOM + b"# -*- coding: UTF_8 -*-\nx = '\xc3\xa9'\n",
    "bom-utf-8-sig": BOM + b"# coding: utf-8-sig\nx = '\xc3\xa9'\n",
    "bom-utf-8-suffix": BOM + b"# coding: utf-8-unix\nx = '\xc3\xa9'\n",
    "bom-latin-1": BOM + b"# coding: latin-1\nx = 1\n",
    "bom-latin-1-line-2": BOM + b"#!/usr/bin/env python\n# coding: latin-1\nx = 1\n",
    "bom-klingon": BOM + b"# coding: klingon\nx = 1\n",
    "bom-klingon-line-2": BOM + b"# a comment\n# coding: klingon\nx = 1\n",
    "bom-utf-16": BOM + b"# coding: utf-16\nx = 1\n",
    "bom-coding-after-code": BOM + b"x = 1\n# coding: klingon\n",
    # A first line that is no UTF-8: its coding line is read all the same.
    "latin-1-byte-in-the-coding-line": b"# coding: latin-1 \xe9\nx = '\xe9'\n",
    "latin-1-byte-in-the-shebang": b"#!/usr/bin/python \xe9\n# coding: latin-1\nx = '\xe9'\n",
    # A coding line under a first line of code is no coding line.
    "coding-under-code": b"x = '\xe9'\n# coding: latin-1\n",
    "coding-under-code-ascii": b"x = 'e'\n# coding: latin-1\n",
    # A lone CR ends a line: the third line's coding line is no coding line.
    "lone-cr-coding-on-line-3": b"# a\rx = 1\r# coding: latin-1\rS = 'caf\xe9'\r",
    "lone-cr-coding-on-line-1": b"# coding: latin-1\rS = 'caf\xe9'\r",
    "lone-cr-coding-on-line-2": b"\r# coding: latin-1\rS = 'caf\xe9'\r",
    # Names Python makes latin-1 by their prefix, whatever follows it.
    "latin-1-unix": b"# coding: latin-1-unix\nS = 'caf\xe9'\n",
    "iso-8859-1-mac": b"# coding: iso-8859-1-mac\nS = 'caf\xe9'\n",
    "iso-latin-1-x": b"# coding: iso-latin-1-x\nS = 'caf\xe9'\n",
    "latin_1_dos": b"# coding: latin_1_dos\nS = 'caf\xe9'\n",
    # Encodings Python reads source in that do not write ASCII as itself.
    "unicode_escape": b"# coding: unicode_escape\nS = 'abc'\n",
    "mac_arabic": b"# coding: mac_arabic\nS = 'abc'\n",
}


@pytest.mark.parametrize("name", sorted(FIRST_LINES))
def test_a_file_is_read_where_python_reads_it_and_refused_where_it_does_not(name: str) -> None:
    data = FIRST_LINES[name]
    if _python_reads(data):
        assert ast.dump(ast.parse(decode_source(data).text)) == ast.dump(ast.parse(data))
    else:
        with pytest.raises(SourceError) as refused:
            decode_source(data, "/w/flow.py")
        assert refused.value.code in ("undecodable_source", "unknown_source_encoding")
        assert refused.value.message.startswith("flow.py cannot be read: ")


def _codecs() -> list[str]:
    import codecs
    import encodings
    import pkgutil

    names = []
    for module in pkgutil.iter_modules(encodings.__path__):
        try:
            codecs.lookup(module.name)
        except LookupError:
            continue
        names.append(module.name)
    return sorted(names)


def test_every_encoding_python_reads_source_in_is_read_and_no_other() -> None:
    disagree = []
    for name in _codecs():
        data = f"# coding: {name}\nS = 'abc'\n".encode("ascii")
        try:
            decode_source(data)
            ours = True
        except SourceError:
            ours = False
        if ours != _python_reads(data):
            disagree.append(name)
    assert disagree == []


def test_a_byte_that_is_not_utf_8_in_a_comment_is_refused_where_python_reads_it() -> None:
    """A limit: Python 3.10 to 3.13 read such a file (the byte is in a
    comment); there is no text to give it, and it is refused. The run
    leaves it to Python's import (`test_wfpy_run_leaves_a_file_to_pythons_import`)."""
    data = b"# a note \xe9\nx = 1\n"
    assert _python_reads(data) == (sys.version_info < (3, 14))
    with pytest.raises(SourceError) as refused:
        decode_source(data, "flow.py")
    assert refused.value.code == "undecodable_source"


# ── By default, nothing is written that is not UTF-8 ───────────────────


def test_the_sidecar_says_it_takes_non_utf8_writes() -> None:
    from wfpy.sidecar import FEATURES

    assert FEATURES["nonUtf8Writes"] is True


def test_non_utf8_writes_ends_with_its_block() -> None:
    """The sidecar sets the field for each request, so a value left over
    would not show there; it would in any other write of the process."""
    from wfpy._source_bytes import non_utf8_writes

    source = decode_source(b"# coding: latin-1\nx = 'caf\xe9'\n")
    with non_utf8_writes(True):
        assert source.encode(source.text) == source.data
    with pytest.raises(SourceError) as refused:
        source.encode(source.text)
    assert refused.value.code == "non_utf8_bytes"


def _only(root: Path) -> list[str]:
    return sorted(p.name for p in root.iterdir() if p.name != "__pycache__")


def test_an_edit_of_a_file_that_is_not_utf_8_is_refused_by_default(tmp_path: Path) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "latin-1"), "latin-1")
    file.write_bytes(data)
    reply = _send(file, "deleteNode", workflow="flow", name="back")
    assert reply["status"] == "error"
    assert reply["diagnostic"]["code"] == "non_utf8_bytes"
    assert reply["diagnostic"]["field"] == "nonUtf8Writes"
    assert reply["message"] == (
        "The edit was not written: flow.py is written in iso-8859-1 and has bytes that are "
        "not UTF-8 (line 7), which an editor that reads and writes the file as UTF-8 would change."
    )
    assert file.read_bytes() == data and _only(tmp_path) == ["flow.py"]
    # A caller that keeps the file's bytes asks for the write.
    asked = _send(file, "deleteNode", workflow="flow", name="back", nonUtf8Writes=True)
    assert asked["status"] == "ok", asked
    assert b"back" not in file.read_bytes() and b"caf\xe9" in file.read_bytes()


def test_an_edit_that_would_write_bytes_that_are_not_utf_8_is_refused_by_default(
    tmp_path: Path,
) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "latin-1", accent="cafe"), "latin-1")
    file.write_bytes(data)
    args = dict(workflow="flow", entity="back", parameterName="text", newValue='"caf\u00e9"')
    reply = _send(file, "updateNodeParameter", **args)
    assert reply["diagnostic"]["code"] == "non_utf8_bytes", reply
    assert reply["message"] == (
        "The edit was not written: it would put bytes that are not UTF-8 in flow.py, which is "
        "written in iso-8859-1 (line 18), and an editor that reads and writes the file as UTF-8 "
        "would change them."
    )
    assert file.read_bytes() == data and _only(tmp_path) == ["flow.py"]
    asked = _send(file, "updateNodeParameter", **args, nonUtf8Writes=True)
    assert asked["status"] == "ok", asked
    assert b'Text(text="caf\xe9")' in file.read_bytes()


@pytest.mark.parametrize("form", ["crlf", "cr", "bom", "bom-crlf", "utf-8-coding"])
def test_a_utf_8_file_is_edited_by_default(tmp_path: Path, form: str) -> None:
    reply, data, twin_reply, twin_data = _edit_both(
        tmp_path,
        FLOW,
        form,
        "updateNodeParameter",
        workflow="flow",
        entity="back",
        parameterName="text",
        newValue='"caf\u00e9 \u65e5"',
    )
    assert reply["status"] == twin_reply["status"] == "ok", reply
    assert data == _in_form(twin_data, form)


def test_a_utf_8_file_with_a_latin_1_coding_line_is_edited_by_default(tmp_path: Path) -> None:
    """Its bytes are UTF-8 as long as its characters are ASCII; an edit that
    puts `é` in it is refused (the test above), one that does not is written."""
    file = tmp_path / "flow.py"
    file.write_bytes(_bytes(_text(FLOW, "latin-1", accent="cafe"), "latin-1"))
    reply = _send(file, "deleteNode", workflow="flow", name="back")
    assert reply["status"] == "ok", reply


def test_a_workflow_using_the_class_in_a_file_that_is_not_utf_8_refuses_the_rename(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = tmp_path / "p"
    _project(root, "latin-1")
    text_py = root / "pkg/text.py"
    text_py.write_bytes(text_py.read_bytes().decode("latin-1").replace("latin-1", "utf-8").encode())
    monkeypatch.syspath_prepend(str(root))
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    before = {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
    args = dict(
        entity="Text", portDirection="output", portName="Out", newValue="Value", usedIn=uses
    )
    import wfpy.rewrite as rewrite

    staged: list[str] = []
    stage = rewrite._staged_copy

    def spied(file_path: str, data: bytes, prefix: str = "tmp") -> str:
        staged.append(file_path)
        return stage(file_path, data, prefix)

    monkeypatch.setattr(rewrite, "_staged_copy", spied)
    reply = _send(text_py, "renamePort", **args)
    assert reply["diagnostic"]["code"] == "non_utf8_bytes", reply
    assert "flow.py is written in iso-8859-1" in reply["message"]
    assert {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()} == before
    # Every file is encoded before any is staged: nothing was staged.
    assert staged == []
    assert _send(text_py, "renamePort", **args, nonUtf8Writes=True)["status"] == "ok"


@pytest.mark.parametrize("value", ["false", "true", "yes", 1, 0, None])
def test_non_utf8_writes_takes_true_or_false_and_nothing_else(
    tmp_path: Path, value: object
) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "latin-1"), "latin-1")
    file.write_bytes(data)
    reply = _send(file, "deleteNode", workflow="flow", name="back", nonUtf8Writes=value)
    assert reply["status"] == "error"
    assert reply["diagnostic"] == {"code": "invalid_non_utf8_writes", "field": "nonUtf8Writes"}
    assert reply["message"] == f"nonUtf8Writes takes true or false, not {json.dumps(value)}."
    assert file.read_bytes() == data and _only(tmp_path) == ["flow.py"]


def test_non_utf8_writes_false_keeps_the_refusal_and_the_field_goes_in_args(
    tmp_path: Path,
) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "latin-1"), "latin-1")
    file.write_bytes(data)
    refused = _send(file, "deleteNode", workflow="flow", name="back", nonUtf8Writes=False)
    assert refused["diagnostic"]["code"] == "non_utf8_bytes"
    # Beside `args`, the field is not read.
    request = {
        "file": str(file),
        "op": "wfpy.deleteNode",
        "args": {"workflow": "flow", "name": "back"},
        "nonUtf8Writes": True,
    }
    assert (_handle_request(request).diagnostic or {})["code"] == "non_utf8_bytes"
    assert file.read_bytes() == data


def test_non_utf8_writes_holds_for_its_own_request_only(tmp_path: Path) -> None:
    """Three requests to one sidecar process: with the field, without it,
    with it again."""
    data = _bytes(_text(FLOW, "latin-1"), "latin-1")
    requests = []
    for number, field in enumerate((True, None, True)):
        file = tmp_path / f"flow{number}.py"
        file.write_bytes(data)
        args: dict[str, object] = {"workflow": "flow", "name": "back"}
        if field:
            args["nonUtf8Writes"] = True
        requests.append(json.dumps({"file": str(file), "op": "wfpy.deleteNode", "args": args}))
    done = subprocess.run(
        [sys.executable, "-m", "wfpy.sidecar"],
        input="\n".join(requests) + "\n",
        capture_output=True,
        text=True,
        env={**os.environ, "PYTHONPATH": str(REPO / "src")},
        cwd=tmp_path,
        check=True,
    )
    replies = [json.loads(line) for line in done.stdout.strip().splitlines()]
    answers = [r["status"] if r["status"] == "ok" else r["diagnostic"]["code"] for r in replies]
    assert answers == ["ok", "non_utf8_bytes", "ok"]
    assert (tmp_path / "flow1.py").read_bytes() == data


def test_a_package_export_the_default_refuses_is_said_in_the_reply(tmp_path: Path) -> None:
    """The class is made either way; the reply says why its package does not
    export it (on `main` it said nothing)."""
    package = tmp_path / "pkg"
    package.mkdir()
    init = b'# coding: latin-1\n"""Nodes of caf\xe9."""\nfrom pkg.nodes import First\n'
    (package / "__init__.py").write_bytes(init)
    nodes = package / "nodes.py"
    nodes.write_bytes(b"from wfpy import task\n\n\n@task\nclass First:\n    pass\n")
    args = dict(kind="task", name="Made", updatePackageExports=True)
    reply = _send(nodes, "createTaskType", **args)
    assert reply["status"] == "ok", reply
    [warning] = reply["diagnostic"]["warnings"]
    assert warning["code"] == "non_utf8_bytes"
    assert warning["file"] == str(package / "__init__.py")
    assert warning["message"].startswith("Made was not exported from its package: ")
    assert b"class Made" in nodes.read_bytes()
    assert (package / "__init__.py").read_bytes() == init
    asked = _send(nodes, "createTaskType", **{**args, "name": "Made2"}, nonUtf8Writes=True)
    assert asked["status"] == "ok" and not asked["diagnostic"].get("warnings"), asked
    assert b"Made2" in (package / "__init__.py").read_bytes()


def test_a_byte_order_mark_file_is_named_utf_8_in_a_refusal() -> None:
    source = decode_source(BOM + b"x = 1\n", "/w/flow.py")
    with pytest.raises(SourceError) as refused:
        source.encode('x = "\ud800"\n')
    assert "flow.py is written in utf-8, which has no" in refused.value.message


# ── The run leaves a file to Python's import; the drawing draws it ─────


RUNNABLE = """from wfpy import Port, action, connect, task, workflow


@task
class Doubler:
    \"\"\"D: x\"\"\"

    class Ports:
        In = Port[int](direction="in")
        Out = Port[int](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def double(self, x: int) -> int:
        return x * 2


@workflow(inputs={"In": int}, outputs={"Out": int})
def doubling() -> None:
    doubler = Doubler()
    connect("In", doubler.In)
    connect(doubler.Out, "Out")
"""

UNREADABLE = {
    "unicode_escape": b"# coding: unicode_escape\n",
    "comment-not-utf-8": b"# a note \xe9\n",
    "klingon": b"# coding: klingon\n",
    "utf-16": b"# coding: utf-16\n",
    "bom-latin-1": BOM + b"# coding: latin-1\n",
    "bom-klingon-line-2": BOM + b"#!/usr/bin/env python\n# coding: klingon\n",
}


def _wfpy(cwd: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(REPO / "src")}
    command = [sys.executable, "-m", "wfpy.cli", *argv]
    return subprocess.run(command, cwd=cwd, capture_output=True, text=True, env=env, check=False)


@pytest.mark.parametrize("name", sorted(UNREADABLE))
def test_wfpy_run_leaves_a_file_to_pythons_import(tmp_path: Path, name: str) -> None:
    data = UNREADABLE[name] + RUNNABLE.encode()
    (tmp_path / "flow.py").write_bytes(data)
    done = _wfpy(tmp_path, "run", "flow.py", "-i", "In=3", "-o", "out", "--no-queue-trace")
    if _python_reads(data):
        assert done.returncode == 0, done.stderr[-2000:]
        assert "Out: 6" in done.stdout
    else:
        # Python's own error, on one line.
        assert done.returncode == 1
        assert "Traceback" not in done.stderr
        [line] = done.stderr.strip().splitlines()
        with pytest.raises(SyntaxError) as python:
            compile(data, str(tmp_path / "flow.py"), "exec")
        assert line.startswith("Error: cannot import flow.py: ") and python.value.msg in line


#: A task whose ports are declared out of alphabetical order, and whose
#: action takes its inputs in that order; `NOTE` stands for a comment.
DECLARED_ORDER = """from wfpy import Port, connect, task, workflow

NOTE


@task
class Pair:
    class Ports:
        Zed = Port[str](direction="in")
        Alpha = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, first: str, second: str) -> str:
        return f"first={first} second={second}"


@workflow(inputs={"Z": str, "A": str}, outputs={"Pair": str})
def flow() -> None:
    p = Pair()
    connect("Z", p.Zed)
    connect("A", p.Alpha)
    connect(p.Out, "Pair")
"""


@pytest.mark.parametrize("note", [b"# caf\xe9", b"# cafe"], ids=["not-utf-8", "utf-8"])
def test_a_file_with_a_byte_that_is_not_utf8_in_a_comment_keeps_its_port_order(
    tmp_path: Path, note: bytes
) -> None:
    """Python up to 3.13 imports a file with such a byte in a comment, where
    `inspect` cannot read its source: `wfpy run` and `wfpy plan` take the
    ports in the order the class declares them, as for its UTF-8 twin."""
    data = DECLARED_ORDER.encode().replace(b"NOTE", note)
    if not _python_reads(data):
        pytest.skip("this Python does not import the file")
    (tmp_path / "flow.py").write_bytes(data)
    done = _wfpy(
        tmp_path,
        "run",
        "flow.py",
        "-i",
        "Z=a fox",
        "-i",
        "A=a harbour",
        "-o",
        "out",
        "--no-queue-trace",
    )
    assert done.returncode == 0, done.stderr[-2000:]
    # The action's arguments are the input ports in their declared order.
    assert "first=a fox second=a harbour" in done.stdout, done.stdout
    drawn = _wfpy(tmp_path, "plan", "flow.py", "--format", "graph")
    assert drawn.returncode == 0, drawn.stderr[-2000:]
    graph = json.loads(drawn.stdout)
    graph = graph.get("graph", graph)
    ports = {node["label"]: [port["name"] for port in node["ports"]] for node in graph["nodes"]}
    assert ports["p"] == ["Zed", "Alpha", "Out"]


@pytest.mark.parametrize("name", sorted(UNREADABLE))
def test_wfpy_plan_best_effort_draws_a_file_python_cannot_read(tmp_path: Path, name: str) -> None:
    data = UNREADABLE[name] + RUNNABLE.encode()
    (tmp_path / "flow.py").write_bytes(data)
    done = _wfpy(tmp_path, "plan", "flow.py", "--format", "graph", "--best-effort")
    assert done.returncode == 0, done.stderr[-2000:]
    document = json.loads(done.stdout)
    assert _actors(document) == ["doubler"]
    if _python_reads(data):
        assert not document.get("errors")
    else:
        # Once, at the coding line (the second line when the first is a shebang).
        [error] = document["errors"]
        assert error["line"] == (2 if b"#!" in data else 1)
        assert "flow.py cannot be read" in error["message"]


@pytest.mark.parametrize(
    ("first", "error"),
    [
        (b"x = (\n", "SyntaxError: '(' was never closed"),
        (b"raise ValueError('bad value')\n", "ValueError: bad value"),
        (
            b"import no_such_module_here\n",
            "ModuleNotFoundError: No module named 'no_such_module_here'",
        ),
    ],
)
def test_wfpy_run_keeps_the_traceback_of_a_file_it_reads(
    tmp_path: Path, first: bytes, error: str
) -> None:
    """Only a file the reading cannot read either ends as one `Error:` line;
    for every other the traceback is Python's, as on `main`."""
    (tmp_path / "flow.py").write_bytes(first + RUNNABLE.encode())
    done = _wfpy(tmp_path, "run", "flow.py", "-i", "In=3", "-o", "out", "--no-queue-trace")
    assert done.returncode == 1
    assert "Traceback" in done.stderr
    assert done.stderr.strip().splitlines()[-1] == error


def test_wfpy_run_of_a_file_it_cannot_read_names_the_childs_syntax_error(tmp_path: Path) -> None:
    """A limit: on Python 3.10 to 3.13, a file with a byte that is not UTF-8
    in a comment that imports a module with a syntax error ends as one
    `Error:` line that names the module, without the traceback."""
    (tmp_path / "child.py").write_bytes(b"y = (\n")
    data = b"# a note \xe9\nimport child\n" + RUNNABLE.encode()
    (tmp_path / "flow.py").write_bytes(data)
    done = _wfpy(tmp_path, "run", "flow.py", "-i", "In=3", "-o", "out", "--no-queue-trace")
    assert done.returncode == 1 and "Traceback" not in done.stderr
    [line] = done.stderr.strip().splitlines()
    if sys.version_info < (3, 14):
        assert line == "Error: cannot import flow.py: '(' was never closed (child.py, line 1)"
    else:
        assert line.startswith("Error: cannot import flow.py: Non-UTF-8 code starting with")


# ── A write that fails leaves the file and nothing beside it ───────────


_NAMED_TEMPORARY_FILE = tempfile.NamedTemporaryFile


class _FailingCopy:
    """A staged copy whose write fails as a write past `RLIMIT_FSIZE` does."""

    def __init__(self, *args: object, **kwargs: object) -> None:
        self._file = _NAMED_TEMPORARY_FILE(*args, **kwargs)  # type: ignore[call-overload]
        self.name = self._file.name

    def __enter__(self) -> "_FailingCopy":
        return self

    def __exit__(self, *exc: object) -> None:
        self._file.close()

    def write(self, data: bytes) -> int:
        import errno

        self._file.write(data[:10])
        raise OSError(errno.EFBIG, "File too large")


def test_a_write_that_fails_leaves_no_copy_beside_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wfpy.rewrite as rewrite

    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "crlf"), "crlf")
    file.write_bytes(data)
    monkeypatch.setattr(rewrite.tempfile, "NamedTemporaryFile", _FailingCopy)
    reply = _send(file, "deleteNode", workflow="flow", name="back")
    assert reply["diagnostic"]["code"] == "write_failed", reply
    assert file.read_bytes() == data and _only(tmp_path) == ["flow.py"]
    init = tmp_path / "__init__.py"
    init.write_bytes(b"x = 1\n")
    with pytest.raises(OSError):
        rewrite._atomic_write_if_unchanged(
            str(init), expected_revision=rewrite._source_revision("x = 1\n"), text="x = 2\n"
        )
    assert init.read_bytes() == b"x = 1\n" and _only(tmp_path) == ["__init__.py", "flow.py"]


def test_a_rename_that_fails_leaves_no_copy_beside_the_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wfpy.rewrite as rewrite

    init = tmp_path / "__init__.py"
    init.write_bytes(b"x = 1\n")

    def failing(self: Path, target: str | Path) -> Path:
        raise OSError("the folder is gone")

    monkeypatch.setattr(Path, "replace", failing)
    with pytest.raises(OSError):
        rewrite._atomic_write_if_unchanged(
            str(init), expected_revision=rewrite._source_revision("x = 1\n"), text="x = 2\n"
        )
    assert init.read_bytes() == b"x = 1\n" and _only(tmp_path) == ["__init__.py"]


def _interrupted_at(monkeypatch: pytest.MonkeyPatch, number: int, *, after: bool = False) -> None:
    """The `number`th rename of a staged copy raises KeyboardInterrupt,
    before it is made, or `after` it."""
    original = Path.replace
    seen = itertools.count(1)

    def replace(self: Path, target: str | Path) -> Path:
        if not self.name.startswith("tmp") or next(seen) != number:
            return original(self, target)
        if after:
            original(self, target)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "replace", replace)


@pytest.mark.parametrize("after", [False, True])
def test_an_interrupt_at_the_rename_leaves_the_file_and_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: bool
) -> None:
    file = tmp_path / "flow.py"
    data = _bytes(_text(FLOW, "crlf"), "crlf")
    file.write_bytes(data)
    _interrupted_at(monkeypatch, 1, after=after)
    with pytest.raises(KeyboardInterrupt):
        _send(file, "deleteNode", workflow="flow", name="back")
    assert file.read_bytes() == data and _only(tmp_path) == ["flow.py"]


@pytest.mark.parametrize("after", [False, True])
def test_an_interrupt_at_the_second_rename_puts_the_first_file_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, after: bool
) -> None:
    """A port renamed in its class and in a workflow that uses it: two files
    put in place one after the other."""
    root = tmp_path / "p"
    _project(root, "crlf")
    text_py = root / "pkg/text.py"
    monkeypatch.syspath_prepend(str(root))
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    before = {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
    _interrupted_at(monkeypatch, 2, after=after)
    args = dict(
        entity="Text", portDirection="output", portName="Out", newValue="Value", usedIn=uses
    )
    with pytest.raises(KeyboardInterrupt):
        _send(text_py, "renamePort", **args)
    assert {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()} == before


def test_an_interrupt_while_the_copies_are_staged_leaves_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import wfpy.rewrite as rewrite

    root = tmp_path / "p"
    _project(root, "crlf")
    text_py = root / "pkg/text.py"
    monkeypatch.syspath_prepend(str(root))
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    before = {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()}
    made = itertools.count(1)

    def interrupted(*args: object, **kwargs: object) -> object:
        if next(made) == 2:
            raise KeyboardInterrupt
        return _NAMED_TEMPORARY_FILE(*args, **kwargs)  # type: ignore[call-overload]

    monkeypatch.setattr(rewrite.tempfile, "NamedTemporaryFile", interrupted)
    args = dict(
        entity="Text", portDirection="output", portName="Out", newValue="Value", usedIn=uses
    )
    with pytest.raises(KeyboardInterrupt):
        _send(text_py, "renamePort", **args)
    assert {p: p.read_bytes() for p in sorted(root.rglob("*")) if p.is_file()} == before


#: A second workflow that uses the class: a port renamed in it is a save of
#: three files (the class, `pkg/flow.py` and this one).
OTHER_FLOW = '''from wfpy import connect, workflow

from pkg import Text


@workflow(outputs={"Out": str})
def other():
    """ACC"""
    back = Text(text="ACC")
    connect(back.Out, "Out")
'''

_CALLS = {n for n in dis.opname if n.startswith("CALL") and not n.startswith("CALL_INTRINSIC")}
_BACKWARD = {
    n
    for n in dis.opname
    if n in ("JUMP_BACKWARD", "JUMP_ABSOLUTE") or n.startswith("POP_JUMP_BACKWARD")
}


_SAVE = RewriteEngine.save


_CODES: dict[types.CodeType, tuple[bytes, list[tuple[int, int, int]]]] = {}


def _code_of(code: types.CodeType) -> tuple[bytes, list[tuple[int, int, int]]]:
    """The instructions of `code` and its exception table (empty before
    Python 3.11), read once: `co_code` is made anew at each read."""
    if code not in _CODES:
        entries = getattr(dis.Bytecode(code), "exception_entries", [])
        _CODES[code] = (code.co_code, [(e.start, e.end, e.target) for e in entries])
    return _CODES[code]


def _handler_of(code: types.CodeType, offset: int) -> int | None:
    for start, end, target in _code_of(code)[1]:
        if start <= offset < end:
            return target
    return None


class _InterruptInRenames:
    """A KeyboardInterrupt raised at the `n`-th point where CPython handles
    a signal, counted from the first rename of `RewriteEngine.save` to its
    return; the points are those of `tests/test_model_host_client_interrupts.py`
    (a frame's entry, the instruction after a call or a backward jump, the
    return of a function of C), found by tracing, so no count is held."""

    def __init__(self, n: int) -> None:
        self.n, self.points, self.hit, self.armed = n, 0, False, False
        self.renames = 0
        self._before: dict[int, tuple[str, int] | None] = {}
        self._own: types.FrameType | None = None

    def _point(self) -> None:
        if not self.armed or self.hit:
            return
        self.points += 1
        if self.points == self.n:
            self.hit = True
            raise KeyboardInterrupt

    def profiler(self, frame: types.FrameType, event: str, arg: object) -> None:
        if event == "c_return" and frame is not self._own:
            self._point()

    def tracer(self, frame: types.FrameType, event: str, arg: object) -> object:
        frame.f_trace_opcodes = True
        code = frame.f_code
        if event == "call":
            if code is Path.replace.__code__:
                self.renames += 1
                if not self.armed and not self.hit:
                    self.armed = True
                    sys.setprofile(self.profiler)
            elif not self.armed and code is not _SAVE.__code__:
                return None  # before the first rename: not traced, for speed
            self._before[id(frame)] = None
            return self.tracer
        if event == "return":
            self._before.pop(id(frame), None)
            if code is _SAVE.__code__:
                self.armed = False
            return self.tracer
        if event != "opcode":
            return self.tracer
        last = self._before.get(id(frame))
        self._before[id(frame)] = (dis.opname[_code_of(code)[0][frame.f_lasti]], frame.f_lasti)
        after_call = last is not None and last[0] in _CALLS
        if after_call and _handler_of(code, last[1]) != _handler_of(code, frame.f_lasti):
            after_call = False
        jumped_back = last is not None and last[0] in _BACKWARD and frame.f_lasti < last[1]
        if last is None or after_call or jumped_back:
            self._point()
        return self.tracer

    def save(self, engine: object) -> None:
        self._own = sys._getframe()
        # No collection in the save: its finalizers' points are not the save's.
        collecting = gc.isenabled()
        gc.disable()
        sys.settrace(self.tracer)
        try:
            _SAVE(engine)
        finally:
            sys.settrace(None)
            sys.setprofile(None)
            if collecting:
                gc.enable()


def test_an_interrupt_anywhere_in_the_renames_leaves_the_files_whole_or_as_they_were(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The three-file save, interrupted in turn at each point from its first
    rename to its end: each file has its old bytes, or each its new ones
    (the save done), and no copy is left beside any."""
    import wfpy.rewrite as rewrite

    root = tmp_path / "p"
    _project(root, "crlf")
    (root / "pkg/other.py").write_bytes(_bytes(_text(OTHER_FLOW, "crlf"), "crlf"))
    monkeypatch.syspath_prepend(str(root))
    text_py = root / "pkg/text.py"
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    request = {
        "file": str(text_py),
        "op": "wfpy.renamePort",
        "args": dict(
            entity="Text", portDirection="output", portName="Out", newValue="Value", usedIn=uses
        ),
    }
    before = _all_files(root)

    def run(n: int) -> tuple[_InterruptInRenames, BaseException | None, dict[str, bytes]]:
        """The save with the interrupt at its `n`-th point, from the files
        as they were; what it raised, and the files after it."""
        for name in set(_all_files(root)) - set(before):
            (root / name).unlink()
        for name, data in before.items():
            (root / name).write_bytes(data)
        injector = _InterruptInRenames(n)
        monkeypatch.setattr(rewrite.RewriteEngine, "save", lambda engine: injector.save(engine))
        try:
            _handle_request(request)
            raised = None
        except BaseException as exc:  # noqa: BLE001 - what the save raised is the result
            raised = exc
        return injector, raised, _all_files(root)

    # The save undisturbed, traced (Python 3.12 traces the opcodes of a code
    # object from its second run): what it writes, and that it renames three.
    seen, raised, whole = run(0)
    assert raised is None and seen.renames == 3, (raised, seen.renames)
    assert sorted(n for n in whole if whole[n] != before[n]) == [
        "pkg/flow.py",
        "pkg/other.py",
        "pkg/text.py",
    ]
    if not seen.points:
        pytest.skip("no opcode events from sys.settrace")
    n = 0
    while True:
        n += 1
        injector, raised, now = run(n)
        if not injector.hit:
            assert raised is None and now == whole
            break
        assert isinstance(raised, KeyboardInterrupt), (n, raised)
        # A copy left beside a file is a name in `now` that is in neither.
        assert now == before or now == whole, (n, sorted(k for k in now if now[k] != before.get(k)))
    assert n > 3


def _rename_project(root: Path, monkeypatch: pytest.MonkeyPatch) -> dict:
    """The package, and the request that renames a port in `pkg/text.py`
    and in `pkg/flow.py`: a save that puts `text.py` in place, then
    `flow.py`."""
    _project(root, "crlf")
    monkeypatch.syspath_prepend(str(root))
    text_py = root / "pkg/text.py"
    uses = _send(text_py, "portUses", entity="Text")["diagnostic"]["usedIn"]
    return dict(
        entity="Text", portDirection="output", portName="Out", newValue="Value", usedIn=uses
    )


def test_an_interrupt_as_a_copy_is_made_leaves_no_copy(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A save of three files in two folders, interrupted as its last copy is
    made, before it has noted it: the save removes it by its name's prefix,
    and the others too, in each folder."""
    import wfpy.rewrite as rewrite

    root = tmp_path / "p"
    (root / "flows").mkdir(parents=True)
    (root / "flows/other.py").write_bytes(_bytes(_text(OTHER_FLOW, "crlf"), "crlf"))
    args = _rename_project(root, monkeypatch)
    assert sorted(Path(use["file"]).parent.name for use in args["usedIn"]) == ["flows", "pkg"]
    before = _all_files(root)
    stage = rewrite._staged_copy
    made = itertools.count(1)

    def interrupted(file_path: str, data: bytes, prefix: str = "tmp") -> str:
        name = stage(file_path, data, prefix)
        if next(made) == 3:
            raise KeyboardInterrupt
        return name

    monkeypatch.setattr(rewrite, "_staged_copy", interrupted)
    with pytest.raises(KeyboardInterrupt):
        _send(root / "pkg/text.py", "renamePort", **args)
    assert _all_files(root) == before


@pytest.mark.parametrize("which", [1, 2])
def test_a_rename_whose_copy_is_gone_leaves_the_file_to_whoever_changed_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, which: int
) -> None:
    """The `which`-th rename fails because its copy was removed, and the file
    was changed by someone else meanwhile: an OSError of the rename means it
    did not happen, so that file is not put back over the other change; a
    file put in place before it is."""
    import errno

    root = tmp_path / "p"
    args = _rename_project(root, monkeypatch)
    before = _all_files(root)
    original = Path.replace
    seen = itertools.count(1)
    other: list[Path] = []

    def replace(self: Path, target: str | Path) -> Path:
        if not self.name.startswith("tmp") or next(seen) != which:
            return original(self, target)
        self.unlink()
        Path(target).write_bytes(Path(target).read_bytes() + b"# another change\r\n")
        other.append(Path(target))
        raise FileNotFoundError(errno.ENOENT, "No such file or directory", str(self))

    monkeypatch.setattr(Path, "replace", replace)
    reply = _send(root / "pkg/text.py", "renamePort", **args)
    assert reply["diagnostic"]["code"] == "write_failed", reply
    assert reply["diagnostic"]["changedFiles"] == []
    name = str(other[0].relative_to(root))
    assert _all_files(root) == {**before, name: before[name] + b"# another change\r\n"}


@pytest.mark.parametrize("interrupt", [True, False])
def test_a_copy_that_cannot_be_removed_does_not_stop_the_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: bool
) -> None:
    """The second rename fails (an interrupt, or an OSError), and no copy can
    be removed: the first file still gets its bytes back, and the error the
    save gives is the rename's, not the removal's."""
    root = tmp_path / "p"
    args = _rename_project(root, monkeypatch)
    before = _all_files(root)
    replace, unlink = Path.replace, Path.unlink
    seen = itertools.count(1)

    def failing_replace(self: Path, target: str | Path) -> Path:
        if not self.name.startswith("tmp") or next(seen) != 2:
            return replace(self, target)
        if interrupt:
            raise KeyboardInterrupt
        raise OSError(28, "No space left on device")

    def failing_unlink(self: Path, missing_ok: bool = False) -> None:
        if self.name.startswith("tmp"):
            raise PermissionError(13, "Permission denied", str(self))
        unlink(self, missing_ok=missing_ok)

    monkeypatch.setattr(Path, "replace", failing_replace)
    monkeypatch.setattr(Path, "unlink", failing_unlink)
    if interrupt:
        with pytest.raises(KeyboardInterrupt):
            _send(root / "pkg/text.py", "renamePort", **args)
    else:
        reply = _send(root / "pkg/text.py", "renamePort", **args)
        assert reply["diagnostic"]["code"] == "write_failed", reply
        assert reply["message"].startswith("flow.py could not be written: ")
        assert "No space left on device" in reply["message"]
        assert reply["diagnostic"]["file"] == str(root / "pkg/flow.py")
        assert reply["diagnostic"]["changedFiles"] == []
    monkeypatch.undo()
    now = _all_files(root)
    # The files have their old bytes; the copies the test kept from being
    # removed are the only other files.
    assert {k: v for k, v in now.items() if k in before} == before
    assert all(Path(k).name.startswith("tmp") for k in now if k not in before)


def test_an_interrupt_at_a_rename_whose_copy_cannot_be_looked_at_puts_the_file_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Interrupted just after its rename, and the copy cannot be looked for:
    the save cannot tell whether the rename was made, and puts the file's
    old bytes back (which, had it not been made, writes them again)."""
    root = tmp_path / "p"
    args = _rename_project(root, monkeypatch)
    before = _all_files(root)
    _interrupted_at(monkeypatch, 1, after=True)
    exists = Path.exists

    def failing_exists(self: Path, *args: object, **kwargs: object) -> bool:
        if self.name.startswith("tmp"):
            raise PermissionError(13, "Permission denied", str(self))
        return exists(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(Path, "exists", failing_exists)
    with pytest.raises(KeyboardInterrupt):
        _send(root / "pkg/text.py", "renamePort", **args)
    assert _all_files(root) == before


def _all_files(root: Path) -> dict[str, bytes]:
    """Every file under `root` but bytecode, by its path from `root`."""
    return {
        str(p.relative_to(root)): p.read_bytes()
        for p in sorted(root.rglob("*"))
        if p.is_file() and "__pycache__" not in p.parts
    }


def test_a_package_export_whose_write_fails_is_said_in_the_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    package = tmp_path / "pkg"
    package.mkdir()
    init = package / "__init__.py"
    init.write_bytes(b"from pkg.nodes import First\n")
    nodes = package / "nodes.py"
    nodes.write_bytes(b"from wfpy import task\n\n\n@task\nclass First:\n    pass\n")
    original = Path.replace

    def full(self: Path, target: str | Path) -> Path:
        if Path(target).name == "__init__.py":
            raise OSError(28, "No space left on device")
        return original(self, target)

    monkeypatch.setattr(Path, "replace", full)
    reply = _send(nodes, "createTaskType", kind="task", name="Made", updatePackageExports=True)
    assert reply["status"] == "ok", reply
    assert reply["diagnostic"]["warnings"] == [
        {
            "code": "write_failed",
            "file": str(init),
            "message": "Made was not exported from its package: [Errno 28] No space left on device",
        }
    ]
    assert init.read_bytes() == b"from pkg.nodes import First\n"
    assert _only(package) == ["__init__.py", "nodes.py"]


@pytest.mark.parametrize("mode", [0o644, 0o640, 0o755])
def test_a_package_export_keeps_the_init_files_mode(tmp_path: Path, mode: int) -> None:
    from wfpy.rewrite import _atomic_write_if_unchanged, _source_revision

    init = tmp_path / "__init__.py"
    init.write_bytes(b"x = 1\r\n")
    init.chmod(mode)
    _atomic_write_if_unchanged(
        str(init), expected_revision=_source_revision("x = 1\n"), text="x = 1\ny = 2\n"
    )
    assert init.read_bytes() == b"x = 1\r\ny = 2\r\n"
    assert init.stat().st_mode & 0o7777 == mode
    assert _only(tmp_path) == ["__init__.py"]


def test_an_edit_of_a_long_file_of_mixed_line_ends_is_matched_on_the_edit_only() -> None:
    """The lines before and after the edit are kept without the matcher,
    which is quadratic on lines that repeat: an edit in the middle of
    20,000 such lines takes well under a second (12 s when the matcher saw
    them all)."""
    import time

    lines = [
        ("" if i % 4 == 0 else f"x{i % 50} = {i % 7}") + ("\r\n" if i % 3 else "\n")
        for i in range(20000)
    ]
    source = decode_source("".join(lines).encode())
    text = source.text.split("\n")
    text.insert(10000, "inserted = 1")
    started = time.perf_counter()
    data = source.encode("\n".join(text))
    assert time.perf_counter() - started < 5
    assert (
        data == "".join(lines[:10000] + ["inserted = 1" + source.newline] + lines[10000:]).encode()
    )
