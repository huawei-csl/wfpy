"""The name a workflow's body gives each node it makes: one rule, for the run
and for the static readings alike.

A node is named by the name the body binds it to in the statement that makes
it (``p = Up()``, ``p: Up = Up()``, ``(p := Up())``, ``e = helper(8)`` where
the helper returns it: the statement of the body that was running when the
node was made). A later second name never renames it (``q = p``, a loop
variable, a tuple). Where that name no longer holds the node when the body
returns (it was bound again), or the making statement binds no single name
(a loop's iterable, a comprehension, a call's argument, a tuple), the node
takes, of the names that still hold it at the return, the one whose first
binding comes first in the body's text; with none, the name it was made with
(`graph.WorkflowGraph.register_actor`). A name the body writes wins over a
name a node was made with: a node left with its made name that a name of the
body has taken is numbered on (`numbered_on`).

A statement in a loop makes a node each time it runs. Its nodes take the name
it binds, numbered in the order they were made: ``stage``, ``stage_1``,
``stage_2`` (`BodyNames.copies`, `number_copies`). A name that another node of
the body has is passed over, and two statements that bind one name share its
numbers. Only the nodes that name held are numbered so: of a helper that makes
two and returns one, the other keeps the name it was made with. A statement
that made one node is named as above, in a loop too.

The run knows which names hold a node at the return (the builder's locals),
and looks at them as the body runs, each time a node or a connection is made
(`graph.ActorRecord.held_as`); a static reading knows them only where it
follows the body's flow, and says so where it does not
(`BodyNames.flow_names`, `flow_deletes`).
"""

from __future__ import annotations

import ast
import inspect
import sys
from collections import Counter
from collections.abc import Collection, Hashable, Iterable
from typing import Any, TypeVar

_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# The statements whose bodies run under a condition, in a loop or under a
# handler: the static readings draw none of them (`docs/sidecar.md`).
_FLOW: tuple[type[ast.stmt], ...] = (
    ast.If,
    ast.For,
    ast.AsyncFor,
    ast.While,
    ast.Try,
    *((ast.TryStar,) if sys.version_info >= (3, 11) else ()),  # type: ignore[attr-defined]
    ast.Match,
)

Position = tuple[int, int]
# Where the body was as it made a node (`graph.ActorRecord.made_at`).
MadeAt = tuple[int, "int | None"]
_Key = TypeVar("_Key", bound=Hashable)


class _Bindings(ast.NodeVisitor):
    """Each binding of a name in a function's own body, with its place and
    whether it is inside a flow the static readings do not follow; and the
    names read inside such a flow."""

    def __init__(self) -> None:
        # (name, place, inside a flow, the line of the `for` it is the target of)
        self.found: list[tuple[str, Position, bool, int | None]] = []
        self.flow_deletes: dict[str, int] = {}
        self._flow = 0
        self._loop: int | None = None

    def _bind(self, name: str, node: Any) -> None:
        self.found.append((name, (node.lineno, node.col_offset), self._flow > 0, self._loop))

    def _in_flow(self, nodes: Iterable[ast.AST]) -> None:
        self._flow += 1
        try:
            for node in nodes:
                self.visit(node)
        finally:
            self._flow -= 1

    def visit_Name(self, node: ast.Name) -> None:
        if isinstance(node.ctx, ast.Store):
            self._bind(node.id, node)
        elif self._flow and isinstance(node.ctx, ast.Del):
            # A `del` inside a flow: whether the name still holds its node
            # at the return is the flow's to say. A read changes nothing.
            self.flow_deletes.setdefault(node.id, node.lineno)

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        for decorator in node.decorator_list:
            self.visit(decorator)
        self._defaults(node.args)
        self._bind(node.name, node)

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_ClassDef(self, node: ast.ClassDef) -> None:
        for expression in (*node.decorator_list, *node.bases, *(k.value for k in node.keywords)):
            self.visit(expression)
        self._bind(node.name, node)

    def visit_Lambda(self, node: ast.Lambda) -> None:
        self._defaults(node.args)

    def _defaults(self, arguments: ast.arguments) -> None:
        for default in (*arguments.defaults, *arguments.kw_defaults):
            if default is not None:
                self.visit(default)

    def visit_comprehension(self, node: ast.comprehension) -> None:
        # Its target is the comprehension's own; a `:=` inside binds here.
        self.visit(node.iter)
        for condition in node.ifs:
            self.visit(condition)

    def visit_Import(self, node: ast.Import | ast.ImportFrom) -> None:
        for alias in node.names:
            if alias.name != "*":
                self._bind(alias.asname or alias.name.split(".")[0], node)

    visit_ImportFrom = visit_Import

    def visit_ExceptHandler(self, node: ast.ExceptHandler) -> None:
        if node.name:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchAs(self, node: Any) -> None:
        if node.name:
            self._bind(node.name, node)
        self.generic_visit(node)

    def visit_MatchStar(self, node: Any) -> None:
        if node.name:
            self._bind(node.name, node)

    def visit_MatchMapping(self, node: Any) -> None:
        if node.rest:
            self._bind(node.rest, node)
        self.generic_visit(node)

    def visit_If(self, node: ast.If) -> None:
        self.visit(node.test)
        self._in_flow([*node.body, *node.orelse])

    def visit_While(self, node: ast.While) -> None:
        self._in_flow([node.test, *node.body, *node.orelse])

    def visit_For(self, node: ast.For | ast.AsyncFor) -> None:
        self.visit(node.iter)
        self._loop = node.lineno
        try:
            self._in_flow([node.target])
        finally:
            self._loop = None
        self._in_flow([*node.body, *node.orelse])

    visit_AsyncFor = visit_For

    def visit_Try(self, node: Any) -> None:
        self._in_flow([*node.body, *node.handlers, *node.orelse, *node.finalbody])

    visit_TryStar = visit_Try

    def visit_Match(self, node: Any) -> None:
        self.visit(node.subject)
        self._in_flow(node.cases)


def _own_expressions(statement: ast.stmt) -> list[ast.AST]:
    """What a statement evaluates itself, without the statements it holds."""
    held: list[ast.AST] = []
    for field, value in ast.iter_fields(statement):
        if field in ("body", "orelse", "finalbody", "handlers", "cases"):
            continue
        for item in value if isinstance(value, list) else [value]:
            if isinstance(item, ast.AST) and not isinstance(item, ast.stmt):
                held.append(item)
    return held


def _walrus_targets(expressions: Iterable[ast.AST]) -> list[str]:
    """The names a `:=` of these expressions binds, in the order written,
    outside a comprehension or a lambda (whose value is not the node made)."""
    names: list[ast.NamedExpr] = []
    stack = list(expressions)
    while stack:
        node = stack.pop()
        if isinstance(node, (*_COMPREHENSIONS, ast.Lambda)):
            continue
        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
            names.append(node)
        stack.extend(ast.iter_child_nodes(node))
    names.sort(key=lambda node: (node.lineno, node.col_offset))
    return [node.target.id for node in names]


class BodyNames:
    """What the rule reads of a workflow function's body."""

    def __init__(self, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.function = function
        reader = _Bindings()
        for statement in function.body:
            reader.visit(statement)
        # The first binding of each name in the body's text.
        self.first: dict[str, Position] = {}
        # The names bound, and deleted, inside an `if`, a loop, a `try` or
        # a `match`: where a static reading does not follow the flow.
        self.flow_names: set[str] = set()
        self.flow_deletes = reader.flow_deletes
        # The names the function declares `global` or `nonlocal`: never its
        # locals, which name a node.
        self.not_local: set[str] = {
            name
            for node in ast.walk(function)
            if isinstance(node, (ast.Global, ast.Nonlocal))
            for name in node.names
        }
        self._in_flow: list[tuple[str, int, int | None]] = []
        for name, place, in_flow, loop in reader.found:
            if name not in self.first or place < self.first[name]:
                self.first[name] = place
            if in_flow:
                self.flow_names.add(name)
                self._in_flow.append((name, place[0], loop))
        self._at: dict[MadeAt, list[ast.stmt]] = {}
        # What the statements evaluate themselves, by each line it is on: a
        # node is asked for by its line, and a body has as many as nodes.
        self._on_line: dict[int, list[tuple[ast.stmt, ast.AST]]] = {}
        stack: list[ast.stmt] = list(function.body)
        while stack:
            statement = stack.pop()
            for expression in _own_expressions(statement):
                first = getattr(expression, "lineno", None)
                if first is not None:
                    for line in range(first, (getattr(expression, "end_lineno", 0) or first) + 1):
                        self._on_line.setdefault(line, []).append((statement, expression))
            if isinstance(statement, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            for field in ("body", "orelse", "finalbody", "handlers", "cases"):
                for held in getattr(statement, field, None) or []:
                    if isinstance(held, ast.stmt):
                        stack.append(held)
                    else:  # a handler or a case holds statements
                        stack.extend(
                            s for s in getattr(held, "body", []) if isinstance(s, ast.stmt)
                        )

    def unfollowed(self, followed_loops: set[int]) -> set[str]:
        """The names bound inside a flow a static reading does not follow:
        all of `flow_names` but the target of a `for` whose items it read
        (``followed_loops``, by the line of the `for`)."""
        return {
            name
            for name, _line, loop in self._in_flow
            if loop is None or loop not in followed_loops
        }

    def flow_line(self, name: str) -> int | None:
        """The first line ``name`` is bound on inside such a flow, or else
        deleted on."""
        lines = [line for bound, line, _loop in self._in_flow if bound == name]
        return min(lines) if lines else self.flow_deletes.get(name)

    def making_statement(self, line: int, column: int | None) -> ast.stmt | None:
        """The innermost statement of the body whose own text holds the place
        a node was made at: a line and a column (from 3.11 a frame's
        position gives one), or a line alone, where the statement whose own
        expressions make a call on that line is taken."""
        return min(
            self._statements_at(line, column),
            key=lambda statement: (
                (statement.end_lineno or statement.lineno) - statement.lineno,
                statement.col_offset,
            ),
            default=None,
        )

    def _statements_at(self, line: int, column: int | None) -> list[ast.stmt]:
        """The statements `making_statement` takes one of, read once for a
        place, however many nodes were made there."""
        known = self._at.get((line, column))
        if known is not None:
            return known
        found: list[ast.stmt] = []
        for statement, expression in self._on_line.get(line, ()):
            if found and found[-1] is statement:
                continue
            start = (getattr(expression, "lineno", 0), getattr(expression, "col_offset", 0))
            end = (
                getattr(expression, "end_lineno", None) or start[0],
                getattr(expression, "end_col_offset", None) or start[1],
            )
            if column is None:
                holds = any(
                    isinstance(node, ast.Call)
                    and node.lineno <= line <= (node.end_lineno or node.lineno)
                    for node in ast.walk(expression)
                )
            else:
                holds = start <= (line, column) < end or start == end == (line, column)
            if holds:
                found.append(statement)
        self._at[(line, column)] = found
        return found

    def made_names(self, line: int, column: int | None = None) -> list[str]:
        """The single names the statement that made a node binds, in the
        order written: an assignment's names (``a = b = X()``), an annotated
        one's, a ``:=``'s; never a tuple's, a loop's or a comprehension's."""
        statement = self.making_statement(line, column)
        return [] if statement is None else self._names_bound(statement)

    @staticmethod
    def _names_bound(statement: ast.stmt) -> list[str]:
        names: list[str] = []
        if isinstance(statement, ast.Assign):
            names += [t.id for t in statement.targets if isinstance(t, ast.Name)]
        elif isinstance(statement, ast.AnnAssign) and statement.value is not None:
            if isinstance(statement.target, ast.Name):
                names.append(statement.target.id)
        names += _walrus_targets(_own_expressions(statement))
        return names

    def chosen(self, made_at: tuple[int, int | None] | None, holders: list[str]) -> str | None:
        """The name of a node made at ``made_at`` that ``holders`` hold when
        the body returns (`None`: the name it was made with)."""
        if made_at is not None:
            for name in self.made_names(*made_at):
                if name in holders:
                    return name
        return self.earliest(holders)

    def copies(
        self, nodes: Iterable[tuple[_Key, MadeAt | None, Collection[str]]]
    ) -> dict[_Key, str]:
        """The nodes that a statement of the body made as it ran again, each
        with the name that statement binds, for `number_copies`.

        ``nodes`` has every node of the body in the order they were made: a
        key, where the body was as it was made, and each name that held it
        while the body ran or at its return. A node that its statement's name
        never held is no copy, nor is the only one that name held."""
        bound: dict[_Key, tuple[int, str]] = {}
        for key, made_at, held_as in nodes:
            for statement, name in self._bound_at(made_at) if made_at is not None else ():
                if name in held_as:
                    bound[key] = (statement, name)
                    break
        times = Counter(bound.values())
        return {key: at[1] for key, at in bound.items() if times[at] > 1}

    def _bound_at(self, made_at: MadeAt) -> list[tuple[int, str]]:
        """The names that `copies` reads for a node made there, each with its
        statement: `made_names`, but for one that names no node. With a line
        alone (Python 3.10) they are those of every statement of the line
        (``for i in range(3): s = Stage(); connect(p, s.In)``), but for a name
        that two of them bind, which does not tell the two apart."""
        line, column = made_at
        statement = self.making_statement(line, column)
        statements = [] if statement is None else [statement]
        if column is None:
            statements = sorted(self._statements_at(line, None), key=lambda s: s.col_offset)
        found = dict.fromkeys(
            (place, name)
            for place, one in enumerate(statements)
            for name in self._names_bound(one)
            if not name.startswith("_") and name not in self.not_local
        )
        times = Counter(name for _place, name in found)
        return [(id(statements[place]), name) for place, name in found if times[name] == 1]

    def earliest(self, holders: list[str]) -> str | None:
        if not holders:
            return None
        far = (sys.maxsize, sys.maxsize)
        return min(holders, key=lambda name: (self.first.get(name, far), holders.index(name)))

    def by_the_making_name(
        self, made_at: tuple[int, int | None] | None, holders: list[str]
    ) -> bool:
        """Whether the name `chosen` gives is the making statement's own."""
        if made_at is None:
            return False
        return any(name in holders for name in self.made_names(*made_at))


def number_copies(copies: dict[_Key, str], taken: set[str]) -> dict[_Key, str]:
    """The name of each node of ``copies`` (`BodyNames.copies`), in the order
    they were made: the name its statement binds, then that name with 1, 2 and
    so on. One in ``taken``, the names other nodes of the body have, is passed
    over; each name given is added to it."""
    named: dict[_Key, str] = {}
    counts: Counter[str] = Counter()
    for key, base in copies.items():
        while True:
            name = f"{base}_{counts[base]}" if counts[base] else base
            counts[base] += 1
            if name not in taken:
                break
        taken.add(name)
        named[key] = name
    return named


def numbered_on(made: str, type_name: str, counters: dict[str, int], taken: set[str]) -> str:
    """The name a node left with the name it was made with (``made``) has,
    when a name the body writes for another node has taken it: the next of
    its type's numbers that is free, the count going on from the nodes the
    body made (`graph.WorkflowGraph.register_actor`)."""
    if made not in taken:
        return made
    while True:
        count = counters.get(type_name, 0)
        counters[type_name] = count + 1
        name = f"{type_name.lower()}_{count}" if count else type_name.lower()
        if name not in taken:
            return name


def function_of(code: Any) -> BodyNames | None:
    """The rule's reading of the function whose code ``code`` is, from its
    own lines of its file (`inspect.getsourcelines`, which reads no more of
    the file than the function: a workflow's graph is built without a parse
    of its whole file, `tests/test_definition_location.py`); ``None`` where
    the source is not there (a function made by `exec`)."""
    if code is None:
        return None
    hit = _READ.get(id(code))
    if hit is not None and hit[0] is code:
        return hit[1]
    try:
        lines, start = inspect.getsourcelines(code)
    except (OSError, TypeError):
        return None
    block = "".join(lines)
    # An indented block (a method, a function inside another) is parsed
    # under an `if` of its own, so that its columns stay the file's, which
    # a frame's position gives.
    indented = bool(lines) and lines[0][:1] in (" ", "\t")
    try:
        tree = ast.parse("if 1:\n" + block if indented else block)
    except (SyntaxError, ValueError):
        return None
    ast.increment_lineno(tree, start - (2 if indented else 1))
    function = next(
        (
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            and node.name == getattr(code, "co_name", None)
        ),
        None,
    )
    if function is None:
        return None
    body = BodyNames(function)
    if len(_READ) > 256:
        _READ.clear()
    _READ[id(code)] = (code, body)
    return body


# The reading of each builder's code, by its id (the code kept with it, so
# that an id reused by another code is not taken for it).
_READ: dict[int, tuple[Any, BodyNames]] = {}
# The reading of each function of a tree the sidecar parsed, by its id.
_BY_FUNCTION: dict[int, tuple[ast.AST, BodyNames]] = {}


def _cached(function: ast.FunctionDef | ast.AsyncFunctionDef) -> BodyNames:
    hit = _BY_FUNCTION.get(id(function))
    if hit is None or hit[0] is not function:
        hit = (function, BodyNames(function))
        if len(_BY_FUNCTION) > 256:
            _BY_FUNCTION.clear()
        _BY_FUNCTION[id(function)] = hit
    return hit[1]


def frame_position(frame: Any) -> tuple[int, int | None]:
    """Where a frame is: its line, and from 3.11 the column of the
    expression it runs (the call that is making the node)."""
    line = frame.f_lineno
    column: int | None = None
    positions = getattr(frame.f_code, "co_positions", None)
    if positions is not None:
        try:
            for index, (start, _end, col, _end_col) in enumerate(positions()):
                if index == frame.f_lasti // 2:
                    if start is not None and col is not None:
                        line, column = start, col
                    break
        except Exception:
            column = None
    return line, column
