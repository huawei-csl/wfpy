"""The helper a call of a workflow's body runs, and what it gives it.

A helper is a function of the project, no node's type, that a workflow's body
calls: it makes nodes and writes connections between those of the body. The
static export (`RewriteEngine._collect_static_graph_items`) reads its body for
each call, with each parameter standing for what this call gives it, as a run
does. `Helpers.of` finds the function: a `def` of this file or of another of
the project, or a method of one of its classes, by the name that is bound when
the workflow runs. `given` binds the call's arguments to its parameters as
Python does. What neither knows is not read, and the drawing says so.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import libcst as cst

from wfpy._connect_calls import own_parts, times_bound
from wfpy._project_index import (
    Definition,
    External,
    ProjectIndex,
    _module_statements,
    _ref_binding,
)
from wfpy._signature_edit import call_arguments, signature_of
from wfpy._unread_blocks import _decorator_word


@dataclass(frozen=True)
class Helper:
    """The function a call runs: the file and the line of its ``def``,
    whether its first parameter is the object or the class it is called on,
    and whether it returns anything."""

    file: Path
    line: int
    on_first: bool
    gives: bool = True


def _binds(stmt: ast.stmt, name: str) -> bool:
    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return stmt.name == name
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return any((a.asname or a.name.partition(".")[0]) == name for a in stmt.names)
    return any(
        isinstance(part, ast.Name) and part.id == name and not isinstance(part.ctx, ast.Load)
        for part in ast.walk(stmt)
    )


def _bindings(body: list[ast.stmt], name: str) -> list[ast.stmt] | None:
    """The statements of a module's or a class's ``body`` that bind ``name``,
    in their order; None where which of them is in force once the body has run
    is not known: one of several is in a block (an `if`, a `try`)."""
    binding = [stmt for stmt in _module_statements(body, True) if _binds(stmt, name)]
    if len(binding) > 1 and any(stmt not in body for stmt in binding):
        return None
    return binding


def _in_force(body: list[ast.stmt], name: str) -> ast.stmt | None:
    """The statement of ``body`` whose binding of ``name`` stands once it has
    run, where that is known."""
    binding = _bindings(body, name)
    return binding[-1] if binding else None


def _word(expr: ast.expr) -> str:
    """The last name of `a.b.c`, of a call of it, or of a subscript of it."""
    while isinstance(expr, (ast.Call, ast.Subscript)):
        expr = expr.func if isinstance(expr, ast.Call) else expr.value
    return expr.attr if isinstance(expr, ast.Attribute) else getattr(expr, "id", "")


def _written_over(tree: ast.Module, name: str, *, method: bool) -> bool:
    """Whether a file may give ``name``, a function of a module or a
    ``method``, another value than its ``def`` where no name says so:
    ``kit.wire = other``, ``setattr(kit, "wire", other)``,
    ``patch.object(kit, "wire")``, ``globals()["wire"] = other``."""
    modules = {
        alias.asname or alias.name.partition(".")[0]
        for part in ast.walk(tree)
        if isinstance(part, (ast.Import, ast.ImportFrom))
        for alias in part.names
    }

    def said(value: ast.AST) -> bool:
        """``value`` is the name as a string (`"wire"`, `"kit.wire"`,
        `__name__ + ".wire"`), or, for a method, what only a run says."""
        texts = [part.value for part in ast.walk(value) if isinstance(part, ast.Constant)]
        if any(isinstance(text, str) and text.rpartition(".")[2] == name for text in texts):
            return True
        return method and not isinstance(value, ast.Constant)

    def names(value: ast.expr) -> bool:
        """``value`` holds the names of a module (`globals()`, `vars(kit)`,
        `kit.__dict__`), or, for a method, of any object: `self.__dict__`
        holds no function of a module."""
        word = _word(value)
        if word not in ("globals", "vars", "__dict__"):
            return False
        of: ast.AST = value
        if word == "vars" and isinstance(value, ast.Call) and value.args:
            of = value.args[0]
        elif word != "__dict__":
            return True
        while isinstance(of, (ast.Attribute, ast.Subscript, ast.Call)):
            of = of.func if isinstance(of, ast.Call) else of.value
        return method or not isinstance(of, ast.Name) or of.id in modules

    for part in ast.walk(tree):
        if isinstance(part, ast.Attribute) and not isinstance(part.ctx, ast.Load):
            of = part.value.id if isinstance(part.value, ast.Name) else ""
            if part.attr == name and (method or of in modules):
                return True
        elif isinstance(part, ast.Subscript) and not isinstance(part.ctx, ast.Load):
            if names(part.value) and said(part.slice):
                return True
        elif isinstance(part, ast.Call):
            word = _word(part.func)
            if word in ("setattr", "delattr", "object") and len(part.args) > 1:
                if said(part.args[1]):
                    return True
            elif word in ("setattr", "patch") and part.args:
                if said(part.args[0]):
                    return True
            elif word == "update" and isinstance(part.func, ast.Attribute):
                if names(part.func.value):
                    given = {keyword.arg for keyword in part.keywords}
                    if name in given or part.args or None in given:
                        return True
    return False


def _runs_when_called(function: ast.stmt) -> bool:
    """Whether a call of ``function`` runs its body: no generator's does."""
    if not isinstance(function, ast.FunctionDef):
        return False
    todo: list[ast.AST] = list(function.body)
    while todo:
        part = todo.pop()
        if isinstance(part, (ast.Yield, ast.YieldFrom)):
            return False
        if not isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            todo.extend(ast.iter_child_nodes(part))
    return True


class Helpers:
    """The helpers that calls written in one file run."""

    def __init__(self, file: str | Path, index: ProjectIndex) -> None:
        self.file = Path(file).resolve()
        self.index = index
        # Each name is looked up once: a drawing asks of a call many times.
        self._found: dict[tuple[str, str | None], Helper | None] = {}
        # The calls whose function the files may put another in the place of.
        self.replaced: set[tuple[str, str | None]] = set()

    def of(self, callee: str, made_by: str | None = None) -> Helper | None:
        """The function that a call of ``callee`` runs, or None where it is
        not known, or is not one that runs as it is written (a generator, one
        that a decorator may turn into another). ``made_by`` is the call that
        makes the object that ``callee`` begins with, a method of which it is,
        or its ``__call__``."""
        key = (callee, made_by)
        if key not in self._found:
            self._put_over = False
            self._found[key] = self._look_up(callee, made_by)
            if self._put_over:
                self.replaced.add(key)
        return self._found[key]

    def _look_up(self, callee: str, made_by: str | None) -> Helper | None:
        head, _, rest = callee.partition(".")
        if made_by is not None:
            return self._method(made_by, rest or "__call__") if "." not in rest else None
        here = self.index.tree(self.file)
        if here is None or _bindings(here.body, head) is None:
            return None
        found, called = _ref_binding(self.index, self.file, callee)
        if isinstance(found, Definition) and not called:
            tree = self.index.tree(found.file)
            function = _in_force(tree.body, found.name) if tree is not None else None
            if not isinstance(function, ast.FunctionDef) or not _runs_when_called(function):
                return None
            if not all(self._gives_it_back(found.file, d) for d in function.decorator_list):
                return None
            if self._over(found.file, found.name, method=False):
                return None
            return Helper(found.file, function.lineno, False)
        owner, dot, method = callee.rpartition(".")
        return self._method(owner, method, on_class=True) if dot else None

    def written(self, callee: str) -> Helper | None:
        """The function of the project that ``callee`` names, also one that a
        decorator may turn into another."""
        here = self.index.tree(self.file)
        if here is None or _bindings(here.body, callee.partition(".")[0]) is None:
            return None
        found, called = _ref_binding(self.index, self.file, callee)
        tree = self.index.tree(found.file) if isinstance(found, Definition) else None
        if tree is None or called or not isinstance(found, Definition):
            return None
        function = _in_force(tree.body, found.name)
        if not isinstance(function, ast.FunctionDef) or not _runs_when_called(function):
            return None
        gives = any(
            isinstance(part, ast.Return) and not isinstance(part.value, (ast.Constant, type(None)))
            for part in ast.walk(function)
        )
        return Helper(found.file, function.lineno, False, gives)

    def _over(self, file: Path, name: str, *, method: bool) -> bool:
        trees = [self.index.tree(place) for place in dict.fromkeys((self.file, file))]
        self._put_over = any(
            tree is not None and _written_over(tree, name, method=method) for tree in trees
        )
        return self._put_over

    def _gives_it_back(self, file: Path, decorator: ast.expr) -> bool:
        """Whether ``decorator``, written in ``file``, gives the function it is
        given, so that a call runs that one: `functools.wraps(...)`, or a
        function of the project whose every `return` gives its parameter
        (`def listed(f): ALL.append(f); return f`)."""
        text = ast.unparse(decorator.func if isinstance(decorator, ast.Call) else decorator)
        found, called = _ref_binding(self.index, file, text)
        if called:
            return False
        if isinstance(found, External):
            whole = ".".join(part for part in (found.module, found.name) if part)
            return isinstance(decorator, ast.Call) and whole == "functools.wraps"
        if not isinstance(found, Definition) or isinstance(decorator, ast.Call):
            return False
        tree = self.index.tree(found.file)
        function = _in_force(tree.body, found.name) if tree is not None else None
        if not isinstance(function, ast.FunctionDef) or function.decorator_list:
            return False
        if not _runs_when_called(function) or not isinstance(function.body[-1], ast.Return):
            return False
        params = [*function.args.posonlyargs, *function.args.args]
        returned = [part.value for part in own_parts(function) if isinstance(part, ast.Return)]
        return (
            bool(params)
            and times_bound(function, params[0].arg) == 1
            and all(isinstance(v, ast.Name) and v.id == params[0].arg for v in returned)
            and not self._over(found.file, found.name, method=False)
        )

    def _method(self, owner: str, name: str, *, on_class: bool = False) -> Helper | None:
        """The method ``name`` of the class ``owner`` names, or of an object
        that a call of it makes."""
        found, called = _ref_binding(self.index, self.file, owner)
        for _ in range(8):
            if not isinstance(found, Definition) or called:
                return None
            tree = self.index.tree(found.file)
            klass = _in_force(tree.body, found.name) if tree is not None else None
            if not isinstance(klass, ast.ClassDef) or klass.keywords:
                return None
            if any(_decorator_word(decorator) != "dataclass" for decorator in klass.decorator_list):
                return None
            # What an attribute of the object is may be its class's to say.
            if any(
                _binds(stmt, own)
                for own in ("__new__", "__getattribute__")
                for stmt in _module_statements(klass.body, True)
            ):
                return None
            if any(_binds(stmt, name) for stmt in _module_statements(klass.body, True)):
                break
            # One base at a time: of several, which one has it is not read.
            if len(klass.bases) != 1:
                return None
            found, called = _ref_binding(self.index, found.file, ast.unparse(klass.bases[0]))
        else:
            return None
        method = _in_force(klass.body, name)
        if not isinstance(method, ast.FunctionDef) or not _runs_when_called(method):
            return None
        kinds = [ast.unparse(decorator) for decorator in method.decorator_list]
        if kinds not in ([], ["staticmethod"], ["classmethod"]):
            return None
        if self._over(found.file, name, method=True):
            return None
        # `Wiring.wire(w, a, b)`: a plain method called on its class takes
        # the object as any other argument.
        on_first = kinds == ["classmethod"] or (not kinds and not on_class)
        return Helper(found.file, method.lineno, on_first)


@dataclass(frozen=True)
class Given:
    """What a call gives a function: each argument that is one expression, in
    the order of the call, and by its number in that order what each parameter
    takes; of the others the default, where it stands. A parameter in neither
    takes what is not one expression of the call: what a spread may give it
    (``*pair``), the many of ``*rest``, or, for every parameter, those of a
    call that Python refuses."""

    every: list[cst.BaseExpression]
    values: dict[str, int]
    defaults: dict[str, cst.BaseExpression]


def given(
    function: cst.FunctionDef, call: cst.Call, module: cst.Module, *, on_first: bool
) -> Given:
    """The arguments of ``call`` bound to the parameters of ``function`` as
    Python binds them; ``on_first``, its first one is the object's."""
    arguments = call_arguments(call, module)
    every = [argument.value for argument in arguments if argument.value is not None]
    # Before a spread an argument has its place whatever the spread gives.
    spread = any(argument.kind in ("star", "dstar") for argument in arguments)
    positional: list[int] = []
    keywords: dict[str, int] = {}
    number, placed = 0, True
    for argument in arguments:
        placed = placed and argument.kind != "star"
        if argument.kind == "pos" and placed:
            positional.append(number)
        elif argument.kind == "kw" and argument.name is not None:
            keywords[argument.name] = number
        number += argument.value is not None
    try:
        signature = signature_of(function.params, skip_first=on_first)
        bind = signature.bind_partial if spread else signature.bind
        bound = bind(*positional, **keywords).arguments
    except (TypeError, ValueError):
        return Given(every, {}, {})
    params = function.params
    defaults = {
        param.name.value: param.default
        for param in (*params.posonly_params, *params.params, *params.kwonly_params)
        if param.default is not None
        and not spread
        and param.name.value in signature.parameters
        and param.name.value not in bound
    }
    values = {name: value for name, value in bound.items() if isinstance(value, int)}
    return Given(every, values, defaults)
