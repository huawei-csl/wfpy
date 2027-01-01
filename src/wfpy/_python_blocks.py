"""Python's own `if` and `for` in a workflow's body, as the editor frames them.

A workflow's body runs once, when the network is built, so its `if` chooses a
part of the network and its `for` repeats one. This module reads those blocks
from the source, without running it, for whatever draws or edits them:

- Every `if` and `for` of the body is a block, numbered in the order of the
  source, whatever it is in (a `with`, a `while`, a `try`, a `match`, another
  block). An `elif` is one more arm of its `if`; an `if` under `else:` is a
  block of its own in that arm. What a `def` or a `class` of the body holds is
  not the body's, and a comprehension or an `a if c else b` is no block.
- A block is said if a part of it writes anything of the graph, at any depth,
  by the reading of `_unread_blocks.Reader.block`, or if there is nothing in it
  but `pass` (a block just made in the editor, and one that holds only such
  blocks). Any other (`if verbose: print(...)`) is left out, and a block in it
  that is said is a child of the nearest one that is. It keeps its number, so
  that an id is the source's alone: no other file of the project changes it.
- A line is in the innermost part that holds it. The line of a header is in
  what is around the block, unless the body is written on that line too.
- A part surely makes something where a plain statement of its own makes a node
  of a type the project shows, or a connection, and nothing above it may leave
  the part. So a run that came to it left a node or a connection there. What a
  helper makes is not read: it may make nothing.
"""

from __future__ import annotations

import ast
import re
import tokenize
from collections.abc import Iterator
from dataclasses import dataclass
from typing import NamedTuple

import libcst as cst

from wfpy._connect_calls import ConnectNames, calls_in, times_bound
from wfpy._sure_names import givers
from wfpy._unread_blocks import Reader, _cst_dotted

_Function = ast.FunctionDef | ast.AsyncFunctionDef
_Statement = ast.If | ast.For | ast.AsyncFor

_KEYWORD = re.compile(r"(?:async\s+)?for|elif|if")
_LEAVES = (cst.Return, cst.Raise, cst.Break, cst.Continue)
_NO_TEXT = (tokenize.COMMENT, tokenize.NL, tokenize.INDENT)


@dataclass(frozen=True)
class Part:
    """An arm of an `if`, or the body (or the `else`) of a `for`."""

    #: `block:<n>.then`, `.elif1`, `.elif2`, `.else`; of a `for`'s body the
    #: block's own, whose frame holds its nodes itself.
    id: str
    #: `then`, `elif`, `else`, or `body`.
    kind: str
    #: `then`, `else`, an `elif` as written, or the header of a `for`.
    label: str
    #: What an editor lets a person change of the label: an `elif`'s condition.
    text: str | None
    line: int
    end_line: int
    #: Whether a run of this part has made a node or a connection at a line of
    #: it; False where that is not known.
    surely_makes: bool


@dataclass(frozen=True)
class Block:
    """One `if` or `for`, its lines from its header to its last one."""

    id: str
    #: `if` or `for` (an `async for` too).
    kind: str
    #: The id of the part this block is in, None for the body itself.
    parent: str | None
    #: `if fast and limit > 3`: as written, on one line, with no comment.
    header: str
    #: What the header begins with (`if`, `for`, `async for`), and the rest.
    keyword: str
    text: str
    line: int
    end_line: int
    parts: tuple[Part, ...]


@dataclass(frozen=True)
class Blocks:
    """The blocks of one body that are said, in the order of the source."""

    blocks: tuple[Block, ...]

    def at(self, line: int) -> Part | None:
        """The innermost part that holds `line`; None outside every block."""
        holding = [p for b in self.blocks for p in b.parts if p.line <= line <= p.end_line]
        return holding[-1] if holding else None


def blocks_of(text: str, function: str | _Function, reader: Reader) -> Blocks:
    """The blocks of `function` of a file whose text is `text`: its name (the
    last of that name, which a run has) or its statement, read from that text.
    `reader` is of the same file, its index having the same text of it."""
    if isinstance(function, str):
        named = [
            part
            for part in ast.walk(ast.parse(text))
            if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)) and part.name == function
        ]
        if not named:
            raise ValueError(f"the text has no function {function!r}")
        function = max(named, key=lambda part: part.lineno)
    return Blocks(tuple(_Body(text, function, reader).said()))


class _Arm(NamedTuple):
    kind: str
    body: list[ast.stmt]
    #: The statement of an `elif`.
    stmt: ast.If | None = None


class _Body:
    def __init__(self, text: str, function: _Function, reader: Reader) -> None:
        self.lines = text.split("\n")
        self.function = function
        self.reader = reader
        self.connects = ConnectNames(reader.file, reader.index)
        self.number = 0

    def said(self) -> Iterator[Block]:
        yield from self._blocks_in(self.function.body, None)

    def _blocks_in(self, body: list[ast.stmt], parent: str | None) -> Iterator[Block]:
        for stmt in _statements_of(body):
            self.number += 1
            block_id, arms = f"block:{self.number}", self._arms(stmt)
            read = [self._as_read(arm.body) for arm in arms]
            # What is not read may write: it is said, and nothing sure of it.
            said = _is_blank(stmt) or any(
                found is None or self.reader.block(found, arm.body[0].lineno)
                for found, arm in zip(read, arms)
            )
            inside = [parent] * len(arms)
            if said:
                block = self._block(block_id, stmt, parent, arms, read)
                inside = [part.id for part in block.parts]
                yield block
            for arm, holder in zip(arms, inside):
                yield from self._blocks_in(arm.body, holder)

    def _arms(self, stmt: _Statement) -> list[_Arm]:
        """The parts of a block, each `elif` of an `if` among them: Python's
        tree has one as an `if` in the `else`, whose place is the word's."""
        arms = [_Arm("then" if isinstance(stmt, ast.If) else "body", stmt.body)]
        rest = stmt.orelse
        while isinstance(stmt, ast.If) and rest:
            inner = rest[0]
            if not isinstance(inner, ast.If) or not self._line_from(inner).startswith("elif"):
                break
            arms.append(_Arm("elif", inner.body, inner))
            rest = inner.orelse
        return [*arms, _Arm("else", rest)] if rest else arms

    def _block(
        self,
        block_id: str,
        stmt: _Statement,
        parent: str | None,
        arms: list[_Arm],
        read: list[cst.If | None],
    ) -> Block:
        header, keyword, text = self._header(stmt)
        parts: list[Part] = []
        for place, (arm, found) in enumerate(zip(arms, read)):
            part_id, label, written = f"{block_id}.{arm.kind}", arm.kind, None
            if arm.kind == "body":
                part_id, label = block_id, header
            elif arm.stmt is not None:
                part_id = f"{part_id}{place}"
                label, _, written = self._header(arm.stmt)
            line, end = _lines(arm.body)
            sure = found is not None and self._surely_makes(found.body, line)
            parts.append(Part(part_id, arm.kind, label, written, line, end, sure))
        kind = "if" if isinstance(stmt, ast.If) else "for"
        end = stmt.end_lineno or stmt.lineno
        return Block(block_id, kind, parent, header, keyword, text, stmt.lineno, end, tuple(parts))

    # ── The text of a header ──────────────────────────────────────────

    def _column(self, node: ast.stmt | ast.expr, end: bool = False) -> int:
        """Where `node` begins, or ends, in its line: `ast` counts bytes."""
        line, at = (node.end_lineno, node.end_col_offset) if end else (node.lineno, node.col_offset)
        assert line is not None and at is not None  # a parsed text has both
        return len(self.lines[line - 1].encode()[:at].decode())

    def _line_from(self, node: ast.stmt) -> str:
        return self.lines[node.lineno - 1][self._column(node) :]

    def _header(self, stmt: _Statement) -> tuple[str, str, str]:
        """The header of `stmt` with no colon and no comment, on one line; the
        word it begins with; and the rest."""
        asked = stmt.test if isinstance(stmt, ast.If) else stmt.iter
        ends = (asked.end_lineno or asked.lineno, self._column(asked, end=True))
        above = stmt.lineno - 1
        first = " " * self._column(stmt) + self._line_from(stmt)
        rows = (row + "\n" for row in (first, *self.lines[above + 1 :]))
        said, last = "", (0, 0)
        for token in tokenize.generate_tokens(lambda: next(rows, "")):
            if token.type in _NO_TEXT:
                continue
            start = (token.start[0] + above, token.start[1])
            if token.string == ":" and start >= ends:
                break
            if said and start[0] == last[0]:
                start = last  # with the spaces between the two
            elif said and said[-1] not in "([{" and token.string not in (")", "]", "}"):
                said += " "
            last = (token.end[0] + above, token.end[1])
            said += self._between(start, last)
        keyword = _KEYWORD.match(said)
        assert keyword is not None
        return said, keyword.group(), said[keyword.end() :].strip()

    def _between(self, start: tuple[int, int], end: tuple[int, int]) -> str:
        """The text of one line, or of a text in quotes over several."""
        rows = self.lines[start[0] - 1 : end[0]]
        rows[-1] = rows[-1][: end[1]]
        rows[0] = rows[0][start[1] :]
        return "\\n".join(rows)

    # ── What a part writes of the graph ───────────────────────────────

    def _as_read(self, body: list[ast.stmt]) -> cst.If | None:
        """`body` as the readers of the graph take it, under an `if` of its
        own; None for a form of Python that libcst does not read."""
        (first, last), column = _lines(body), self._column(body[0])
        rows = self.lines[first - 1 : last]
        if rows[0][:column].strip():  # on the line of the header
            rows[0] = " " + rows[0][column:]
        try:
            read = cst.parse_statement("if True:\n" + "\n".join(rows) + "\n")
        except cst.ParserSyntaxError:
            return None
        assert isinstance(read, cst.If)
        return read

    def _surely_makes(self, body: cst.BaseSuite, line: int) -> bool:
        for stmt in body.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                if any(isinstance(part, _LEAVES) for part in givers(stmt)):
                    return False
                continue
            for small in stmt.body:
                for called in calls_in(small):
                    if called.held_by is None and self._surely_one(called.call.func, line):
                        return True
                if isinstance(small, _LEAVES):
                    return False
        return False

    def _surely_one(self, callee: cst.BaseExpression, line: int) -> bool:
        """Whether a call of `callee` makes a connection or a node whatever
        else the body does: a name the body binds may hold another thing."""
        dotted = _cst_dotted(callee)
        if dotted is None:
            return False
        return self.connects.is_surely_connect(dotted, line) or (
            self.reader.is_a_type(dotted)
            and not times_bound(self.function, dotted.partition(".")[0])
        )


def _statements_of(body: list[ast.stmt]) -> Iterator[_Statement]:
    """The outermost `if`s and `for`s of `body`, in whatever else they are."""
    todo: list[ast.AST] = list(reversed(body))
    while todo:
        part = todo.pop()
        if isinstance(part, (ast.If, ast.For, ast.AsyncFor)):
            yield part
        elif not isinstance(part, (ast.expr, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            todo.extend(reversed(list(ast.iter_child_nodes(part))))


def _is_blank(stmt: ast.stmt) -> bool:
    """Whether `stmt` is a `pass`, or a block of nothing else."""
    if isinstance(stmt, (ast.If, ast.For, ast.AsyncFor)):
        return all(_is_blank(inner) for inner in (*stmt.body, *stmt.orelse))
    return isinstance(stmt, ast.Pass)


def _lines(body: list[ast.stmt]) -> tuple[int, int]:
    """The first and the last line of `body`, a decorator's among them."""
    decorators: list[ast.expr] = getattr(body[0], "decorator_list", [])
    first = min([body[0].lineno, *(decorator.lineno for decorator in decorators)])
    return first, body[-1].end_lineno or body[-1].lineno
