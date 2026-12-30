"""The words a decorator's text has for a port of its class, read for an edit
that renames or deletes the port.

``@tool(args=["{in.A}"])`` and ``@agent(mock_outputs={"A": ...})`` name port
``A`` in text. The rewrite follows a text the decorator writes. What the file
computes instead (a name, a call, an f-string) is read here, through the files
of the project and without running anything, for the one question an edit has:
can it name the port, and where? (`places_named`)."""

from __future__ import annotations

import ast
import builtins
import dataclasses
import re
import sys
from pathlib import Path
from typing import Iterator, Literal

from wfpy._action_keys import PortRow, port_of_key, rows_declared
from wfpy._project_index import Definition, External, ProjectIndex, _module_statements
from wfpy._step_external_runtime import _PLACEHOLDER_RE
from wfpy.types import port_side

#: Calls whose value is text from outside the project's source.
_READS_A_TEXT = frozenset({"open", "read", "read_text", "readlines", "load", "loads"})


@dataclasses.dataclass(frozen=True)
class PortWords:
    """The words of one port, each with the side it is read on
    (``("in", "A")`` for ``{in.A}``), and None for the word where the bare
    ``{in}`` is the port. ``form`` is how a text names the port by one:

    - ``command``: a placeholder in a tool's command (``{in.A}``);
    - ``check``: a placeholder in the arguments of what checks an agent's
      outputs (``{input_A}``), for an input;
    - ``word``: the text is the word, as a key of ``mock_outputs`` and an
      item of a viewer's ``inputs`` are."""

    words: frozenset[tuple[str, str | None]]
    form: Literal["command", "check", "word"]

    def named_in(self, text: str) -> str | None:
        """What of `text` names the port, None where nothing does."""
        if self.form == "command":
            for found in _PLACEHOLDER_RE.finditer(text):
                if (found.group(1), found.group(2)) in self.words:
                    return found.group(0)
            return None
        if self.form == "check":
            said = [f"{{input_{word}}}" for _side, word in self.words]
            return min((word for word in said if word in text), key=text.find, default=None)
        return text if any(word == text for _side, word in self.words) else None

    def made_of(self, pieces: list[str]) -> bool:
        """Whether a text put together of `pieces` may name the port: one of
        them has its word, and one the brace of a placeholder."""
        if self.form != "word" and not any("{" in piece for piece in pieces):
            return False
        words = [side if word is None else word for side, word in self.words]
        if self.form == "check":
            words += [f"input_{word}" for word in words]
        return any(
            re.search(rf"(?<!\w){re.escape(word)}(?!\w)", piece)
            for word in words
            for piece in pieces
        )


def words_of(
    index: ProjectIndex, file: str, entity: str, port: str
) -> tuple[frozenset[tuple[str, str | None]], frozenset[tuple[str, str | None]]]:
    """Each word, with its side, that names the port of attribute ``port`` of
    class ``entity`` as a run reads it (`_action_keys.port_of_key`): its
    name, its attributes, and None where the bare ``{in}`` or ``{out}`` is
    this port, the only one of its side. A class whose ports are not read has
    the word ``port`` on both sides. Then those of them that name it where no
    side is said, in the ``inputs=`` of a viewer: a word is an input's first
    (`core._ports_by_name`)."""
    from wfpy._project_index import declared_ports

    declared = declared_ports(index, file, entity) or []
    rows = rows_declared(declared)
    own = next((d for d in declared if port in (d["attr"], *_aliases(d))), None)
    if own is None:
        either = frozenset((side, port) for side in ("in", "out"))
        return either, either
    attrs = [str(own["attr"]), *_aliases(own)]
    # A direction written by a name is not read: the port may be on either.
    sides = [str(own["direction"])] if own["declared"] else ["in", "out"]
    found: set[tuple[str, str | None]] = set()
    for on in sides:
        for word in (*attrs, str(own["name"])):
            if port_of_key(word, on, rows) in attrs:
                found.add((on, word))
        if len({_name_on(row, on) for row in rows} - {None}) == 1:
            found.add((on, None))
    shown = {
        (on, word)
        for on, word in found
        if word is not None and (on == "in" or port_of_key(word, "in", rows) in (None, *attrs))
    }
    return frozenset(found), frozenset(shown)


def _aliases(port: dict[str, object]) -> list[str]:
    aliases = port.get("aliases")
    return [str(alias) for alias in aliases] if isinstance(aliases, list) else []


def _name_on(row: PortRow, side: str) -> str | None:
    """The name of a port that is on ``side``, None for one of the other."""
    return row[1] if port_side(row[1], row[2]) == side else None


@dataclasses.dataclass(frozen=True)
class Place:
    """Where a port is named, or where it cannot be told: ``text`` is what
    names it there, None where the value is not known."""

    file: Path
    line: int
    text: str | None


def places_named(index: ProjectIndex, file: Path, expr: ast.expr, port: PortWords) -> list[Place]:
    """Each place where the value of ``expr``, written in ``file``, names the
    port or may: none where it names it nowhere.

    A name is followed to each value the project's files give it. A text that
    is written whole is read whole; one put together of parts may name the
    port where its parts have what a name of it is made of
    (`PortWords.made_of`), and one made of what is not read here (a function
    of the project, an installed package, a file) may."""
    return list(_Reader(index, port).whole(expr, file.resolve(), frozenset()))


_Seen = frozenset[tuple[Path, str]]


class _Reader:
    def __init__(self, index: ProjectIndex, port: PortWords) -> None:
        self.index = index
        self.port = port

    def whole(self, expr: ast.expr, file: Path, seen: _Seen) -> Iterator[Place]:
        """``expr`` as texts of its own: a string, or a display of them."""
        if isinstance(expr, ast.Constant):
            named = self.port.named_in(expr.value) if isinstance(expr.value, str) else None
            if named:
                yield Place(file, expr.lineno, named)
            return
        parts: list[ast.expr] | None = None
        if isinstance(expr, (ast.List, ast.Tuple, ast.Set)):
            parts = list(expr.elts)
        elif isinstance(expr, ast.Dict):
            parts = [part for pair in zip(expr.keys, expr.values) for part in pair if part]
        elif isinstance(expr, ast.Starred):
            parts = [expr.value]
        if parts is not None:
            for part in parts:
                yield from self.whole(part, file, seen)
            return
        if isinstance(expr, ast.Name):
            made = self._made(expr.id, file)
            if made == []:
                return
            if made is not None and len(made) == 1:
                ((where, stmt, _line),) = made
                value = getattr(stmt, "value", None)
                written = isinstance(stmt, ast.AnnAssign) or (
                    isinstance(stmt, ast.Assign)
                    and all(isinstance(target, ast.Name) for target in stmt.targets)
                )
                if written and value is not None and (where, expr.id) not in seen:
                    yield from self.whole(value, where, seen | {(where, expr.id)})
                    return
            # The statement that names it, or that is not read, by its line.
            unread = [
                Place(where, line, None)
                for where, stmt, line in made or ()
                if self._may_name(stmt, where, seen | {(where, expr.id)})
            ]
            if unread:
                yield from unread
                return
        if self._may_name(expr, file, seen):
            yield Place(file, expr.lineno, None)

    def _may_name(self, node: ast.expr | ast.stmt, file: Path, seen: _Seen) -> bool:
        pieces: list[str] = []
        return not self._pieces(node, file, pieces, seen) or self.port.made_of(pieces)

    def _pieces(self, node: ast.AST, file: Path, pieces: list[str], seen: _Seen) -> bool:
        """Add to ``pieces`` each text ``node`` is made of; False where it is
        made of something that is not read."""
        bound = {
            name.id
            for name in ast.walk(node)
            if isinstance(name, ast.Name) and not isinstance(name.ctx, ast.Load)
        } | {arg.arg for arg in ast.walk(node) if isinstance(arg, ast.arg)}
        for part in ast.walk(node):
            if isinstance(part, ast.Constant) and isinstance(part.value, str):
                pieces.append(part.value)
            elif isinstance(part, (ast.For, ast.comprehension)):
                if isinstance(part.iter, ast.Constant) and isinstance(part.iter.value, str):
                    pieces.extend(part.iter.value)  # `for p in "AB"`
            elif isinstance(part, ast.keyword) and part.arg:
                pieces.append(part.arg)
            elif isinstance(part, ast.Attribute) and part.attr in _READS_A_TEXT:
                return False
            elif isinstance(part, ast.Name) and part.id not in bound:
                made = self._made(part.id, file)
                if made is None:
                    return False
                for where, stmt, _line in made:
                    key = (where, part.id)
                    if key not in seen and not self._pieces(stmt, where, pieces, seen | {key}):
                        return False
        return True

    def _made(self, name: str, file: Path) -> list[tuple[Path, ast.stmt, int]] | None:
        """The statements that give ``name`` its value at the top level of
        module ``file``, or of the module it is imported from, each with its
        file and the line that names it. None of them
        for a name of Python's own (``__file__``, ``str``, ``sys``), which
        names no port; None for one that is not read."""
        bound = self.index.binding(file, name)
        if isinstance(bound, External):
            root = bound.module.split(".")[0]
            return [] if root in sys.stdlib_module_names or root == "wfpy" else None
        if bound is None:
            python_s = name == "__file__" or hasattr(builtins, name)
            return [] if python_s and name not in _READS_A_TEXT else None
        if self.index.definition_node(bound) is not None:
            return None
        found = self._statements_on(bound.file, bound.name)
        if bound.file != file:
            found += self._statements_on(file, name)  # an imported list, filled here
        return found

    def _statements_on(self, file: Path, name: str) -> list[tuple[Path, ast.stmt, int]]:
        """The statements of module ``file`` that bind ``name`` or change what
        it holds (``ARGS += [...]``, ``ARGS.append(...)``, ``ARGS[0] = ...``),
        by itself or by another name (``Q = ARGS``), and the functions of the
        project it is given to. A loop, a ``with``, a ``match`` or a function
        that does is one statement, all of it, with the line that does."""
        tree = self.index.tree(file)
        body = list(_module_statements(tree.body)) if tree is not None else []
        found: list[tuple[Path, ast.stmt, int]] = []
        for one in (names := [name]):
            for stmt in body:
                changes = next(
                    (
                        at
                        for at in _inner(stmt, one)
                        if one in _changed(at) and (one == name or not _binds(at, one))
                    ),
                    None,
                )
                if changes is not None and all(stmt is not held for _file, held, _line in found):
                    found.append((file, stmt, changes.lineno))
                if isinstance(stmt, ast.Assign) and one in _held_in(stmt.value):
                    names += [other for other in _changed(stmt) if other not in names]
                for at in _inner(stmt, one):
                    found += self._given_to(at, one, file)
        return found

    def _given_to(
        self, stmt: ast.stmt, name: str, file: Path
    ) -> Iterator[tuple[Path, ast.stmt, int]]:
        """The functions of the project that ``stmt`` itself gives ``name`` to,
        and that change what it holds."""
        for call, at, node, param in self._gives(stmt, name, file):
            if self._changes(node, param, at, frozenset()):
                yield at, node, call.lineno if at == file else node.lineno

    def _gives(
        self, stmt: ast.stmt, name: str, file: Path
    ) -> Iterator[tuple[ast.Call, Path, ast.FunctionDef, str]]:
        """Each call of ``stmt`` itself that gives ``name`` to a function of the
        project, with the function, its file and the parameter that takes it."""
        for call in _own_calls(stmt):
            places = [place for given, place in _given_as(call) if name in _held_in(given)]
            if not places or not isinstance(call.func, ast.Name):
                continue
            bound = self.index.binding(file, call.func.id)
            node = self.index.definition_node(bound) if isinstance(bound, Definition) else None
            if isinstance(bound, Definition) and isinstance(node, ast.FunctionDef):
                for param in {param for place in places for param in _params_at(node, place)}:
                    yield call, bound.file, node, param

    def _changes(
        self, function: ast.FunctionDef, param: str, file: Path, seen: frozenset[ast.AST]
    ) -> bool:
        """Whether ``function`` may change what its parameter ``param`` holds,
        by itself, by another name, or in a function it gives it to."""
        if function in seen:
            return False
        lines = [at for at in ast.walk(function) if isinstance(at, ast.stmt) and at is not function]
        for one in (names := [param]):
            for at in lines:
                if one in _changed(at) and not _binds(at, one):
                    return True
                taken = _taken_from(at)
                if taken is not None and one in _held_in(taken) | _roots(taken):
                    into = at.target if isinstance(at, ast.For) else at
                    others = _roots(into) if isinstance(into, ast.expr) else _changed(into)
                    names += [other for other in others if other not in names]
                for _call, where, node, given in self._gives(at, one, file):
                    if self._changes(node, given, where, seen | {function}):
                        return True
        return False


def _changed(stmt: ast.stmt) -> set[str]:
    """The names ``stmt``, less what is in it, binds or changes the value of."""
    changed: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        changed = list(stmt.targets)
    elif isinstance(stmt, (ast.AnnAssign, ast.AugAssign)):
        changed = [stmt.target]
    elif isinstance(stmt, ast.Expr):
        changed = [stmt.value]
    return {name for target in changed for name in _roots(target)}


def _binds(stmt: ast.stmt, name: str) -> bool:
    """Whether ``stmt`` gives ``name`` a value, and changes none it holds."""
    targets = stmt.targets if isinstance(stmt, ast.Assign) else []
    return any(isinstance(target, ast.Name) and target.id == name for target in targets)


def _inner(stmt: ast.stmt, name: str) -> Iterator[ast.stmt]:
    """``stmt`` and each statement in it where ``name`` is the module's: not in
    a class, nor in a function that has the name for itself."""
    yield stmt
    if isinstance(stmt, ast.ClassDef):
        return
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
        parts = list(ast.walk(stmt))
        shared = any(isinstance(at, ast.Global) and name in at.names for at in parts)
        own = {at.arg for at in parts if isinstance(at, ast.arg)} | {
            at.id for at in parts if isinstance(at, ast.Name) and isinstance(at.ctx, ast.Store)
        }
        if name in own and not shared:
            return
    for part in ast.iter_child_nodes(stmt):
        blocks = [part] if isinstance(part, ast.stmt) else getattr(part, "body", [])
        for inside in blocks if isinstance(blocks, list) else ():
            if isinstance(inside, ast.stmt):
                yield from _inner(inside, name)


def _own_calls(stmt: ast.stmt) -> Iterator[ast.Call]:
    """The calls ``stmt`` makes itself, not those of a statement in it."""
    todo: list[ast.AST] = [
        part for part in ast.iter_child_nodes(stmt) if isinstance(part, ast.expr)
    ]
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        todo = []
    for part in todo:
        yield from (at for at in ast.walk(part) if isinstance(at, ast.Call))


def _taken_from(stmt: ast.stmt) -> ast.expr | None:
    """What the names ``stmt`` binds hold, or are items of."""
    if isinstance(stmt, ast.For):
        return stmt.iter
    return stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None


def _given_as(call: ast.Call) -> Iterator[tuple[ast.expr, int | str | None]]:
    """What ``call`` gives, each with its place or its keyword; None for one
    after a ``*``, whose place is not read."""
    starred = False
    for place, arg in enumerate(call.args):
        starred = starred or isinstance(arg, ast.Starred)
        yield arg, None if starred else place
    yield from ((keyword.value, keyword.arg) for keyword in call.keywords)


def _params_at(function: ast.FunctionDef, place: int | str | None) -> list[str]:
    """The parameter that takes what a call gives at ``place``, each of them
    where that is not read."""
    args = function.args
    places = [arg.arg for arg in (*args.posonlyargs, *args.args)]
    if isinstance(place, int) and place < len(places):
        return [places[place]]
    every = [*places, *(arg.arg for arg in args.kwonlyargs)]
    if isinstance(place, str) and place in every:
        return [place]
    return every + [arg.arg for arg in (args.vararg, args.kwarg) if arg]


def _held_in(value: ast.expr) -> set[str]:
    """The names whose own value ``value`` holds: ``ARGS``, ``[ARGS]``, ``ARGS or []``."""
    parts = value.elts if isinstance(value, (ast.List, ast.Tuple)) else []
    if isinstance(value, ast.BoolOp):
        parts = value.values  # `args or []`
    elif isinstance(value, ast.IfExp):
        parts = [value.body, value.orelse]
    if parts:
        return {name for part in parts for name in _held_in(part)}
    return {value.id} if isinstance(value, ast.Name) else set()


def _roots(target: ast.expr) -> set[str]:
    """The names a target binds or changes, and the one a call is made on."""
    if isinstance(target, (ast.Tuple, ast.List)):
        return {name for part in target.elts for name in _roots(part)}
    while isinstance(target, (ast.Attribute, ast.Subscript, ast.Starred, ast.Call)):
        target = target.func if isinstance(target, ast.Call) else target.value
    return {target.id} if isinstance(target, ast.Name) else set()
