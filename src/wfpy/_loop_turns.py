"""How many turns a `for` of a workflow's body has, read without running it.

An edit that is given a node a loop made has to know whether that node is the
last one: a line below the loop names no other. The count is said where the
source shows it (`range(3)`, `range(n)` with the default of `n`, a list that is
written out), and where it does not it is not guessed.
"""

from __future__ import annotations

import ast
import builtins
from collections.abc import Iterator
from typing import Any

_PASS_ON = ("list", "tuple", "sorted", "reversed", "enumerate")
_VIEWS = ("items", "keys", "values")
_ONLY_READ = (*_PASS_ON, "len", "zip", "range", "print")
#: The longest default that a sentence has in it.
_SHORT = 20
_ENDS_EARLY = (ast.Break, ast.Continue, ast.Return, ast.Raise)


class _NotKnown(Exception):
    """The source does not show the value."""


class Turns:
    """The turns of the loops of `function`, a function of the file `tree`. A
    parameter has its default, as a drawing of the workflow gives it, and
    `defaults` has the text of each one a count took (`n = 3`), by its name: a
    workflow that is given another value has another count."""

    def __init__(self, tree: ast.Module, function: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self._tree, self._function = tree, function
        self.defaults: dict[str, str] = {}

    def of(self, line: int | None, made: int | None) -> int | None:
        """The turns of the loop at `line` that come to the statement at `made`
        in it, None where they are not known: a `while`, a loop that may end
        early, one over what only a run knows. One where a `break` follows that
        statement is known to have no second turn."""
        for node in ast.walk(self._function):
            if not isinstance(node, (ast.For, ast.While)) or node.lineno != line:
                continue
            inside = [part for stmt in node.body for part in ast.walk(stmt)]
            if _leaves(node.body, made) and not any(isinstance(p, ast.Continue) for p in inside):
                return 1
            if isinstance(node, ast.While):
                return None
            try:
                turns = self._length(node.iter)
            except (_NotKnown, ArithmeticError, ValueError, RecursionError):
                return None
            early = any(isinstance(part, _ENDS_EARLY) for part in inside)
            return None if early and turns > 1 else turns
        return None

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

    def _number(self, node: ast.expr) -> int:
        """The whole number that `node` is."""
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name):
            return self._number(self._given(node.id))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._number(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = self._number(node.left), self._number(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.FloorDiv):
                return left // right
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and not node.keywords:
            if node.func.id == "len" and len(node.args) == 1 and self._is_builtin("len"):
                return self._length(node.args[0])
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
        bound = list(_binding(self._function, name))
        scope: ast.AST = self._function
        given: ast.expr | None = None
        if name in defaults:
            given = defaults[name] if len(bound) == 1 else None
        else:
            if not bound:
                scope, bound = self._tree, list(_binding(self._tree, name))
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
        return hasattr(builtins, name) and not any(_binding(self._tree, name))


def _leaves(body: list[ast.stmt], made: int | None) -> bool:
    """Whether the loop that `body` is the lines of has ended once they came to
    the statement at the line `made`: one of them, or of a block around it,
    ends the loop each time it runs."""
    for stmt in body:
        if isinstance(stmt, (ast.Break, ast.Return)):
            return True
        if isinstance(stmt, ast.With) and _leaves(stmt.body, None):
            return True
        if isinstance(stmt, ast.Try) and not stmt.handlers and _leaves(stmt.body, None):
            return True
        if made is not None and stmt.lineno <= made <= (stmt.end_lineno or stmt.lineno):
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(stmt, field, None)
                if inner and inner[0].lineno <= made <= (inner[-1].end_lineno or 0):
                    if not isinstance(stmt, (ast.For, ast.While)) and _leaves(inner, made):
                        return True
    return False


def _binding(scope: ast.AST, name: str) -> Iterator[Any]:
    """Every part of `scope` that may bind `name`, in any function of it."""
    for node in ast.walk(scope):
        if isinstance(node, ast.Name):
            if node.id == name and not isinstance(node.ctx, ast.Load):
                yield node
        elif isinstance(node, ast.alias):
            if (node.asname or node.name.partition(".")[0]) in (name, "*"):
                yield node
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            if name in node.names:
                yield node
        elif isinstance(node, ast.arg):
            if node.arg == name:
                yield node
        elif name in (getattr(node, "name", None), getattr(node, "rest", None)):
            yield node
