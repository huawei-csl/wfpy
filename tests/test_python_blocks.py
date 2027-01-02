"""The `if` and `for` blocks of a workflow's body, read without running it.

Each row of `BODIES` is a body and what `_python_blocks` says of it: a line for
each block (its id, the part it is in, its header) and one for each part (its
id, its label, `surely` where a run of it has made something).
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path

import libcst as cst
import pytest

from wfpy._project_index import ProjectIndex
from wfpy._python_blocks import Blocks, blocks_of
from wfpy._unread_blocks import Reader
from wfpy.cli import _load_module
from wfpy.runner import _build_workflow_graph

HEAD = """\
from outside import Foreign
from wfpy import Port, connect, task, workflow


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, In: str) -> str:
        return In


class B(A):
    pass


def maybe(x):
    if x:
        return A()


"""


def _module(body: str, start: str = "def flow(fast, limit, n, other):") -> str:
    text = "\n".join("    " + line if line else line for line in body.strip("\n").split("\n"))
    return f'{HEAD}@workflow(inputs={{"Text": str}})\n{start}\n{text}\n'


def _read(tmp_path: Path, text: str, function: str | ast.FunctionDef = "flow") -> Blocks:
    file = tmp_path / "flow.py"
    file.write_text(text, encoding="utf-8")
    return blocks_of(text, function, Reader(str(file), ProjectIndex(tmp_path)))


def _said(read: Blocks) -> str:
    rows = []
    for block in read.blocks:
        rows.append(f"{block.id} in {block.parent or 'the body'}: {block.header}")
        for part in block.parts:
            rows.append(f"  {part.id}: {part.label}{', surely' if part.surely_makes else ''}")
    return "\n".join(rows)


BODIES = {
    "a node in each arm": (
        """
if fast and limit > 3:
    shorten = A()
    connect("Text", shorten.In)
else:
    praise = B()
""",
        """
block:1 in the body: if fast and limit > 3
  block:1.then: then, surely
  block:1.else: else, surely
""",
    ),
    "a chain": (
        """
previous = "Text"
for i in range(n):
    stage = A()
    connect(previous, stage.In)
    previous = stage.Out
connect(previous, "Result")
""",
        """
block:1 in the body: for i in range(n)
  block:1: for i in range(n), surely
""",
    ),
    "elif": (
        """
if fast:
    a = A()
elif limit > 10:  # many
    a = B()
elif (limit
      > 5):
    print("none")
else:
    connect("Text", other.In)
""",
        """
block:1 in the body: if fast
  block:1.then: then, surely
  block:1.elif1: elif limit > 10, surely
  block:1.elif2: elif (limit > 5)
  block:1.else: else, surely
""",
    ),
    "an if in an else is no elif": (
        """
if fast:
    a = A()
else:
    if limit:
        a = B()
""",
        """
block:1 in the body: if fast
  block:1.then: then, surely
  block:1.else: else
block:2 in block:1.else: if limit
  block:2.then: then, surely
""",
    ),
    "an if in a for, a for in an arm": (
        """
for i in range(n):
    if i % 2:
        for k in range(i):
            a = A()
if fast:
    b = B()
""",
        """
block:1 in the body: for i in range(n)
  block:1: for i in range(n)
block:2 in block:1: if i % 2
  block:2.then: then
block:3 in block:2.then: for k in range(i)
  block:3: for k in range(i), surely
block:4 in the body: if fast
  block:4.then: then, surely
""",
    ),
    "connections only": (
        """
for x in (A(), B()):
    connect("Text", x.In)
""",
        """
block:1 in the body: for x in (A(), B())
  block:1: for x in (A(), B()), surely
""",
    ),
    "only pass": (
        """
if fast:
    pass
for i in range(n):
    if fast:  # one made in the frame of another
        pass
    else:
        pass
""",
        """
block:1 in the body: if fast
  block:1.then: then
block:2 in the body: for i in range(n)
  block:2: for i in range(n)
block:3 in block:2: if fast
  block:3.then: then
  block:3.else: else
""",
    ),
    "nothing of the graph is not said, and keeps its number": (
        """
if fast:
    print("fast")
    for i in range(n):
        print(i)
if limit:
    print("slow")
    if n:
        pass
if other:
    print("any")
    if n:
        a = A()
""",
        """
block:4 in the body: if n
  block:4.then: then
block:5 in the body: if other
  block:5.then: then
block:6 in block:5.then: if n
  block:6.then: then, surely
""",
    ),
    "the text of a header": (
        """
if (  # the first
    fast
    and limit  >  3   # the second
):  # the third
    a = A()
if "é:" in other[1:] and (lambda: n)() or \\
        {"a": 1}:
    a = A()
if(lambda: n): a = A()
for  i, (j, k) in  other :
    a = A()
if other == "éé": a = A()
""",
        """
block:1 in the body: if (fast and limit  >  3)
  block:1.then: then, surely
block:2 in the body: if "é:" in other[1:] and (lambda: n)() or {"a": 1}
  block:2.then: then, surely
block:3 in the body: if(lambda: n)
  block:3.then: then, surely
block:4 in the body: for  i, (j, k) in  other
  block:4: for  i, (j, k) in  other, surely
block:5 in the body: if other == "éé"
  block:5.then: then, surely
""",
    ),
    "for and else": (
        """
for i in range(n):
    print(i)
else:
    a = A()
""",
        """
block:1 in the body: for i in range(n)
  block:1: for i in range(n)
  block:1.else: else, surely
""",
    ),
    "what is no block": (
        """
a = A() if fast else B()
many = [A() for i in range(n) if i]
while n:
    b = B()
def inner():
    if fast:
        connect("Text", a.In)
class Kept:
    if fast:
        a = A()
with other:
    if fast:
        b = B()
try:
    for i in range(n):
        b = B()
except ValueError:
    if limit:
        b = B()
match n:
    case 1:
        if limit:
            b = B()
if fast:
    while n:
        b = B()
""",
        """
block:1 in the body: if fast
  block:1.then: then, surely
block:2 in the body: for i in range(n)
  block:2: for i in range(n), surely
block:3 in the body: if limit
  block:3.then: then, surely
block:4 in the body: if limit
  block:4.then: then, surely
block:5 in the body: if fast
  block:5.then: then
""",
    ),
    # What a run may not make is not sure: each part may leave no line of its own.
    "not sure": (
        """
if fast:
    a = A() if limit else None
elif n == 1:
    a = [A() for i in range(n)]
elif n == 2:
    a = maybe(limit)
elif n == 3:
    a = Foreign()
elif n == 4:
    if limit:
        return
    a = A()
elif n == 5:
    a = limit and A()
else:
    raise ValueError(n)
    a = A()
for i in range(n):
    if limit:
        continue
    a = A()
""",
        """
block:1 in the body: if fast
  block:1.then: then
  block:1.elif1: elif n == 1
  block:1.elif2: elif n == 2
  block:1.elif3: elif n == 3
  block:1.elif4: elif n == 4
  block:1.elif5: elif n == 5
  block:1.else: else
block:3 in the body: for i in range(n)
  block:3: for i in range(n)
""",
    ),
}


@pytest.mark.parametrize("name", BODIES)
def test_the_blocks_of_a_body(name: str, tmp_path: Path) -> None:
    body, said = BODIES[name]
    assert _said(_read(tmp_path, _module(body))) == said.strip("\n")


def test_the_words_of_a_header_and_what_may_be_changed(tmp_path: Path) -> None:
    body = (
        "async  for i in other:\n    a = A()\nif fast:\n    a = A()\nelif limit > 3:\n    a = B()"
    )
    loop, choice = _read(tmp_path, _module(body, "async def flow(fast, limit, other):")).blocks
    assert (loop.kind, loop.keyword, loop.text) == ("for", "async  for", "i in other")
    assert (choice.kind, choice.keyword, choice.text) == ("if", "if", "fast")
    assert [(part.kind, part.text) for part in loop.parts + choice.parts] == [
        ("body", None),
        ("then", None),
        ("elif", "limit > 3"),
    ]


def test_a_name_that_the_body_binds_is_not_sure(tmp_path: Path) -> None:
    """`A` is what the workflow was given, not the class of the file."""
    body = "if fast:\n    a = A()"
    (block,) = _read(tmp_path, _module(body, "def flow(fast, A):")).blocks
    assert not block.parts[0].surely_makes


def test_a_part_libcst_does_not_read_is_said_and_not_sure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A form of a newer Python: what it writes of the graph is not known."""

    def refuse(text: str) -> None:
        raise cst.ParserSyntaxError("new", lines=text.split("\n"), raw_line=1, raw_column=0)

    monkeypatch.setattr(cst, "parse_statement", refuse)
    (block,) = _read(tmp_path, _module("if fast:\n    a = A()")).blocks
    assert not block.parts[0].surely_makes


AT = """
a = A()  # None
if fast:  # None
    a = A()  # block:1.then

    for i in range(n):  # block:1.then
        while n:  # block:2
            b = B()  # block:2
        c = A(  # block:2
            k=1)  # block:2
    d = [A() for i in range(n)]  # block:1.then
elif limit:  # None
    @other  # block:1.elif1
    def inner():  # block:1.elif1
        if n: a = A()  # block:1.elif1
    a = B()  # block:1.elif1
else:  # None
    with other:  # block:1.else
        if n: a = A(); b = B()  # block:3.then
        else: a = B()  # block:3.else
    if fast:  # block:1.else
        print("a block that is not said")  # block:1.else
for x in (A(), B()):  # None
    connect("Text", x.In)  # block:5
else:  # None
    a = A()  # block:5.else
connect("Text", a.In)  # None
"""


@pytest.mark.parametrize("tabs", (False, True))
def test_the_part_that_holds_a_line(tabs: bool, tmp_path: Path) -> None:
    text = _module(AT)
    text = text.replace("    ", "\t") if tabs else text
    read = _read(tmp_path, text)
    lines = list(enumerate(text.split("\n"), 1))
    told = {number: line.rsplit("  # ", 1)[1] for number, line in lines if "  # " in line}
    assert len(told) == 25
    found = {number: read.at(number) for number in told}
    assert {n: str(part and part.id) for n, part in found.items()} == told


def test_the_lines_of_a_block_and_its_parts(tmp_path: Path) -> None:
    text = _module("if fast:\n    # why\n    a = A(\n    )\nelif n: a = B()\nelse:\n    a = A()\n")
    (block,) = _read(tmp_path, text).blocks
    above = text.split("\n").index("    if fast:")
    assert (block.line - above, block.end_line - above) == (1, 7)
    lines = [(part.line - above, part.end_line - above) for part in block.parts]
    assert lines == [(3, 4), (5, 5), (7, 7)]


def test_lines_added_above_a_block_change_no_id(tmp_path: Path) -> None:
    """A frame's place in the editor is kept under its id."""
    body = BODIES["an if in a for, a for in an arm"][0].strip("\n")
    first = _read(tmp_path, _module(body)).blocks
    later = _read(tmp_path, _module("# why\n\nfirst = A()\n" + body)).blocks

    def without_lines(blocks: object) -> object:
        if dataclasses.is_dataclass(blocks) and not isinstance(blocks, type):
            fields = vars(blocks).items()
            return {k: without_lines(v) for k, v in fields if k not in ("line", "end_line")}
        return [without_lines(b) for b in blocks] if isinstance(blocks, tuple) else blocks

    assert without_lines(later) == without_lines(first)
    assert [block.line for block in later] == [block.line + 3 for block in first]


def test_a_function_is_given_by_its_name_or_its_statement(tmp_path: Path) -> None:
    text = _module("if fast:\n    a = A()")
    function = ast.parse(text).body[-1]
    assert isinstance(function, ast.FunctionDef)
    assert _read(tmp_path, text, function) == _read(tmp_path, text)
    with pytest.raises(ValueError, match="no function 'flew'"):
        _read(tmp_path, text, "flew")


RUN = """
if fast:
    RAN.append("block:1.then")
    a = A(
    )
elif limit:
    RAN.append("block:1.elif1")
    a = A(); b = B()
else:
    RAN.append("block:1.else")
    a = maybe(limit)
for i in range(n):
    RAN.append("block:2")
    if i: RAN.append("block:3.then"); connect("Text", B().In)
    else:
        RAN.append("block:3.else")
        last = [
            A() for k in range(limit)
        ]
if n:
    RAN.append("block:4.then")
    c = maybe(
        n)
"""


@pytest.mark.parametrize(
    "fast, limit, n, built",
    (
        (True, 0, 0, {"block:1.then"}),
        (False, 1, 2, {"block:1.elif1", "block:2", "block:3.then", "block:3.else", "block:4.then"}),
        (False, 0, 1, {"block:4.then"}),
    ),
)
def test_what_a_run_made_tells_which_part_it_came_to(
    fast: bool, limit: int, n: int, built: set[str], tmp_path: Path
) -> None:
    """A part with a line of a node or a connection was run, and one that
    surely makes something and has none was not."""
    start = f"def flow(fast={fast}, limit={limit}, n={n}):"
    text = _module(RUN, start).replace("from outside import Foreign", "RAN = []")
    parts = [part for block in _read(tmp_path, text).blocks for part in block.parts]
    module = _load_module(str(tmp_path / "flow.py"))
    graph = _build_workflow_graph(module.flow._wfpy_workflow)
    made = [actor.made_at[0] for actor in graph.actors.values() if actor.made_at]
    made += [(edge.called_at or edge.source or {})["line"] for edge in graph.connections]
    has_a_line = {part.id for part in parts if any(part.line <= m <= part.end_line for m in made)}
    assert has_a_line == built
    assert has_a_line <= set(module.RAN)
    not_run = {part.id for part in parts if part.surely_makes} - has_a_line
    assert not_run and not not_run & set(module.RAN)
