"""What a workflow's body makes when it is given the defaults of its
parameters, read without running it.

An edit that is given one of several nodes made by one name has to know which
of them the drawing calls so, and whether it is the one that the name holds at
the end: a line below a loop, or below another line that gives the name a node,
says no other. So the edit asks in which order such a run comes to the lines
that make them (`Turns.order`). It is said where the source shows it
(`range(3)`, `range(n)` with the default of `n`, a list that is written out,
`if fast:` with the default of `fast`), and where it does not it is not
guessed.
"""

from __future__ import annotations

import ast
import builtins
import operator
from collections.abc import Callable, Collection
from typing import Any

_PASS_ON = ("list", "tuple", "sorted", "reversed", "enumerate")
_VIEWS = ("items", "keys", "values")
_ONLY_READ = (*_PASS_ON, "len", "zip", "range", "print")
#: The longest default that a sentence has in it.
_SHORT = 20
#: The most turns that are followed.
_MOST = 10_000
_LEAVES = (ast.Break, ast.Continue, ast.Return, ast.Raise)
_NUMBERS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_COMPARED: dict[type[ast.cmpop], Callable[[Any, Any], Any]] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda one, other: one in other,
    ast.NotIn: lambda one, other: one not in other,
}


class _NotKnown(Exception):
    """The source does not show the value."""


class Turns:
    """A run of `function`, a function of the file `tree`, in which each
    parameter has its default, as in a drawing of the workflow. `defaults` has
    the text of each one that an answer took (`n = 3`), by its name: a workflow
    that is given another value has another answer."""

    def __init__(self, tree: ast.Module, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._tree, self._function = tree, function
        self.defaults: dict[str, str] = {}
        # What the targets of the loops hold on the turn that is read.
        self._held: dict[str, ast.expr | None] = {}
        self._steps = 0
        self._bindings: dict[int, dict[str, list[Any]]] = {}

    def order(self, lines: Collection[int], *, drawn: bool = False) -> list[int] | None:
        """The lines of `lines`, each the first of a statement, in the order
        such a run comes to them, None where the source does not show it: a
        `while`, a loop over what only a run knows, a test of it. `drawn` says
        that the run comes to one of them, so that a test nobody knows is taken
        to hold where that is the one way to it."""
        kept = dict(self.defaults)
        came: list[int] = []
        self._held, self._steps = {}, 0
        try:
            self._run(self._function.body, frozenset(lines), came, drawn)
        except (_NotKnown, ArithmeticError, LookupError, TypeError, ValueError, RecursionError):
            self.defaults = kept
            return None
        return came

    def _run(
        self, body: list[ast.stmt], lines: frozenset[int], came: list[int], drawn: bool
    ) -> type[ast.stmt] | None:
        """Follow the lines of `body`, with each of `lines` put into `came` as
        the run comes to it; the kind of the line that leaves the block early,
        None for none."""
        self._steps += 1
        if self._steps > _MOST:
            raise _NotKnown
        for i, stmt in enumerate(body):
            if isinstance(stmt, _LEAVES):
                if isinstance(stmt, ast.Raise):
                    raise _NotKnown  # such a run has no drawing
                return type(stmt)
            if not _matters(stmt, lines):
                continue
            left: type[ast.stmt] | None = None
            if isinstance(stmt, ast.If):
                left = self._run(self._arm(stmt, lines, drawn), lines, came, drawn)
            elif isinstance(stmt, ast.For):
                left = self._loop(stmt, lines, came, drawn)
            elif isinstance(stmt, ast.While):
                if not (drawn or self._value(stmt.test)):
                    continue
                # A `break` or a `return` on its first turn: it has no second.
                left = self._run(stmt.body, lines, came, drawn)
                if left not in (ast.Break, ast.Return):
                    raise _NotKnown
                left = None if left is ast.Break else left
            elif isinstance(stmt, ast.With):
                left = self._run(stmt.body, lines, came, drawn)
            elif isinstance(stmt, ast.Try) and not stmt.handlers:
                left = self._run([*stmt.body, *stmt.orelse], lines, came, drawn)
                left = self._run(stmt.finalbody, lines, came, drawn) or left
            elif isinstance(stmt, (ast.Try, ast.Match)):
                handlers = stmt.cases if isinstance(stmt, ast.Match) else stmt.handlers
                blocks = [getattr(stmt, part, []) for part in ("body", "orelse", "finalbody")]
                blocks = [*blocks, *(handler.body for handler in handlers)]
                left = self._run(self._only_way(blocks, lines, drawn), lines, came, drawn)
            elif hasattr(stmt, "body"):
                raise _NotKnown
            elif stmt.lineno in lines and (not i or body[i - 1].lineno != stmt.lineno):
                came.append(stmt.lineno)
            if left is not None:
                return left
        return None

    def _arm(self, stmt: ast.If, lines: frozenset[int], drawn: bool) -> list[ast.stmt]:
        """The lines of the `if` that the run takes."""
        kept = dict(self.defaults)
        try:
            return stmt.body if self._value(stmt.test) else stmt.orelse
        except (_NotKnown, ArithmeticError, TypeError, ValueError):
            self.defaults = kept
            return self._only_way([stmt.body, stmt.orelse], lines, drawn)

    def _only_way(
        self, blocks: list[list[ast.stmt]], lines: frozenset[int], drawn: bool
    ) -> list[ast.stmt]:
        """The one of `blocks` that the run takes, where the source does not show
        which: with `drawn`, the one that has a line of `lines`. Where none has,
        the run went past them all, since it came to that line."""
        ways = [block for block in blocks if any(_has(stmt, lines) for stmt in block)]
        if not drawn or len(ways) > 1:
            raise _NotKnown
        return ways[0] if ways else []

    def _loop(
        self, stmt: ast.For, lines: frozenset[int], came: list[int], drawn: bool
    ) -> type[ast.stmt] | None:
        """`_run`, of a `for`."""
        items = self._items(stmt.iter)
        name = stmt.target.id if isinstance(stmt.target, ast.Name) else ""
        known = len(self._binding(self._function, name)) == 1
        for item in items:
            if name:
                self._held[name] = item if known else None
            # A way nobody knows may be another one on each turn.
            left = self._run(stmt.body, lines, came, drawn and len(items) == 1)
            if left is ast.Break:
                return None
            if left is ast.Return:
                return left
        return self._run(stmt.orelse, lines, came, drawn)

    def _items(self, node: ast.expr) -> list[ast.expr | None]:
        """What a loop over `node` gives on each turn, None for an item that
        the source does not show."""
        if isinstance(node, (ast.List, ast.Tuple)):
            if not any(isinstance(item, ast.Starred) for item in node.elts):
                return list(node.elts)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "range" and self._is_builtin("range"):
                numbers = range(*map(self._number, node.args))
                if len(numbers) > _MOST:
                    raise _NotKnown
                return [ast.Constant(number) for number in numbers]
        length = self._length(node)
        if length > _MOST:
            raise _NotKnown
        return [None] * length

    def _value(self, node: ast.expr) -> Any:
        """The value of `node`: a number, a text, `True`, `False` or `None`, or
        several of them written out."""
        if isinstance(node, ast.Constant):
            return node.value
        if isinstance(node, ast.Name):
            if node.id in self._held:
                held = self._held[node.id]
                if held is None:
                    raise _NotKnown
                return self._value(held)
            return self._value(self._given(node.id))
        if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
            return [self._value(item) for item in node.elts]
        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.Not):
                return not self._value(node.operand)
            if isinstance(node.op, ast.USub):
                return -self._number(node.operand)
        if isinstance(node, ast.BoolOp):
            value: Any = None
            for part in node.values:
                value = self._value(part)
                if bool(value) is isinstance(node.op, ast.Or):
                    break
            return value
        if isinstance(node, ast.BinOp) and type(node.op) in _NUMBERS:
            return _NUMBERS[type(node.op)](self._number(node.left), self._number(node.right))
        if isinstance(node, ast.Compare):
            values = [self._value(part) for part in (node.left, *node.comparators)]
            if all(type(op) in _COMPARED for op in node.ops):
                return all(
                    _COMPARED[type(op)](one, other)
                    for op, one, other in zip(node.ops, values, values[1:])
                )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "len" and len(node.args) == 1 and self._is_builtin("len"):
                return self._length(node.args[0])
        raise _NotKnown

    def _number(self, node: ast.expr) -> int:
        """The whole number that `node` is."""
        value = self._value(node)
        if not isinstance(value, int):
            raise _NotKnown
        return int(value)

    def _length(self, node: ast.expr) -> int:
        """How many items `node` has."""
        if isinstance(node, (ast.List, ast.Tuple)):
            if not any(isinstance(item, ast.Starred) for item in node.elts):
                return len(node.elts)
        elif isinstance(node, ast.Dict):
            keys = [key.value for key in node.keys if isinstance(key, ast.Constant)]
            if len(keys) == len(node.keys) == len(set(keys)):
                return len(keys)
        elif isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes)):
            return len(node.value)
        elif isinstance(node, ast.Name):
            return self._length(self._given(node.id, kept=True))
        elif isinstance(node, ast.Call) and not node.keywords:
            func, args = node.func, node.args
            if isinstance(func, ast.Attribute) and func.attr in _VIEWS and not args:
                given = func.value
                if isinstance(given, ast.Name):
                    given = self._given(given.id, kept=True)
                if isinstance(given, ast.Dict):
                    return self._length(given)
            elif isinstance(func, ast.Name) and args and self._is_builtin(func.id):
                if func.id == "range":
                    return len(range(*map(self._number, args)))
                if func.id == "zip":
                    return min(map(self._length, args))
                if func.id in _PASS_ON:
                    return self._length(args[0])
        raise _NotKnown

    def _given(self, name: str, *, kept: bool = False) -> ast.expr:
        """The one value that `name` has in the function: a parameter's default,
        or what the one line that binds it gives. With `kept`, a list or a dict,
        which no line may have put anything into either."""
        parameters = self._function.args
        by_place = [*parameters.posonlyargs, *parameters.args]
        defaults: dict[str, ast.expr | None] = dict.fromkeys(arg.arg for arg in by_place)
        if parameters.defaults:
            late = by_place[-len(parameters.defaults) :]
            defaults.update(zip((arg.arg for arg in late), parameters.defaults))
        defaults.update(zip((arg.arg for arg in parameters.kwonlyargs), parameters.kw_defaults))
        bound = self._binding(self._function, name)
        scope: ast.AST = self._function
        given: ast.expr | None = None
        if name in defaults:
            given = defaults[name] if len(bound) == 1 else None
        else:
            if not bound:
                scope, bound = self._tree, self._binding(self._tree, name)
            lines = scope.body if isinstance(scope, (ast.Module, ast.FunctionDef)) else []
            if len(bound) == 1:
                given = next(
                    (
                        line.value
                        for line in lines
                        if (isinstance(line, ast.Assign) and line.targets == bound)
                        or (isinstance(line, ast.AnnAssign) and line.target is bound[0])
                    ),
                    None,
                )
        if given is None or (kept and self._may_change(scope, name)):
            raise _NotKnown
        if name in defaults:
            text = ast.unparse(given)
            self.defaults[name] = (
                f"{name} = {text}" if len(text) <= _SHORT else f"the default of {name}"
            )
        return given

    def _may_change(self, scope: ast.AST, name: str) -> bool:
        """Whether a line of `scope` may put something into the list `name`: it
        uses it in any way but to read it whole."""
        read: set[int] = set()
        for node in ast.walk(scope):
            if isinstance(node, (ast.For, ast.comprehension)):
                read.add(id(node.iter))
            elif isinstance(node, ast.Subscript) and isinstance(node.ctx, ast.Load):
                read.add(id(node.value))
            elif isinstance(node, ast.Attribute) and node.attr in _VIEWS:
                read.add(id(node.value))
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in _ONLY_READ:
                    read.update(map(id, node.args))
        return any(
            isinstance(node, ast.Name)
            and node.id == name
            and isinstance(node.ctx, ast.Load)
            and id(node) not in read
            for node in ast.walk(scope)
        )

    def _is_builtin(self, name: str) -> bool:
        """Whether `name` is Python's own, which nothing of the file replaces."""
        return hasattr(builtins, name) and not self._binding(self._tree, name)

    def _binding(self, scope: ast.AST, name: str) -> list[Any]:
        """Every part of `scope` that may bind `name`, in any function of it."""
        if id(scope) not in self._bindings:
            named = self._bindings[id(scope)] = {}
            for node in ast.walk(scope):
                for one in _names_bound(node):
                    named.setdefault(one, []).append(node)
        named = self._bindings[id(scope)]
        return [*named.get(name, ()), *named.get("*", ())]


def _matters(stmt: ast.stmt, lines: frozenset[int]) -> bool:
    """Whether a run has to follow `stmt`: it has one of `lines`, or may leave
    the block it is in."""
    return _has(stmt, lines) or _leaves(stmt)


def _has(stmt: ast.stmt, lines: frozenset[int]) -> bool:
    last = stmt.end_lineno or stmt.lineno
    return any(stmt.lineno <= line <= last for line in lines)


def _leaves(stmt: ast.AST, *, in_loop: bool = False) -> bool:
    """Whether `stmt` holds a line that ends the block around it. A `raise` is
    none: a run that comes to it has no drawing."""
    if isinstance(stmt, ast.Return):
        return True
    if isinstance(stmt, (ast.Break, ast.Continue)):
        return not in_loop
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.expr)):
        return False
    in_loop = in_loop or isinstance(stmt, (ast.For, ast.While))
    return any(_leaves(part, in_loop=in_loop) for part in ast.iter_child_nodes(stmt))


def _names_bound(node: ast.AST) -> set[str]:
    """The names that `node` binds itself, `*` for any."""
    if isinstance(node, ast.Name):
        return set() if isinstance(node.ctx, ast.Load) else {node.id}
    if isinstance(node, ast.alias):
        return {node.asname or node.name.partition(".")[0]}
    if isinstance(node, (ast.Global, ast.Nonlocal)):
        return set(node.names)
    if isinstance(node, ast.arg):
        return {node.arg}
    named = getattr(node, "name", None), getattr(node, "rest", None)
    return {name for name in named if isinstance(name, str)}
