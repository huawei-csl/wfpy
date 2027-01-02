"""The calls of wfpy's `connect` in a file's text, whatever name it has there.

A file may call it `connect`, `wfpy.connect`, `w.connect` (`import wfpy as w`)
or `link` (`from wfpy import connect as link`, `link = connect`), import it in
the workflow's body, from `wfpy.graph` or from a file of the project that
imports it. `ConnectNames` says of a name called at a line whether it is
wfpy's `connect` there, and every static reading and every edit asks it, so
that a connection is drawn, held to the rules of a run and edited the same
under each. Where the file does not show it, it is no `connect()` of theirs:
nothing is drawn for the call, and the graph says so (`_unread_blocks`).

It says the same of `if_` and `loop` (`gone`), which wfpy has no more: a run
refuses a call of either, and a drawing says so at its line.

`calls_in` gives the calls of one statement in the order a run makes them, so
that a `connect()` is read wherever a line has it (`c = connect(...)`, `return
connect(...)`, two in a tuple). A comprehension over items the text shows
(`for x in (b, c)`) gives its calls once for each; for any other, and in a
part of the statement a run may leave out, a call has the word of what holds
it (`for`, `if`, `and`, `or`, `lambda`): how often it is made is a run's to
say.
"""

from __future__ import annotations

import ast
from collections import Counter
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path

import libcst as cst

from wfpy._agent_source import _star_imports, _wfpy_names, module_bindings
from wfpy._project_index import ProjectIndex

#: Its name, and where wfpy keeps it.
_CONNECT = "wfpy.connect"
_KEPT_AT = frozenset({_CONNECT, "wfpy.graph.connect"})
#: What wfpy has no more, by each place a file may have it from: its word.
_GONE = {f"{kept}.{name}": name for kept in ("wfpy", "wfpy.graph") for name in ("if_", "loop")}
#: The most items of a comprehension read one by one.
_MOST_ITEMS = 100
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
#: What has names of its own inside a function.
_SCOPES = (
    *_FUNCTIONS,
    ast.ClassDef,
    ast.Lambda,
    ast.ListComp,
    ast.SetComp,
    ast.DictComp,
    ast.GeneratorExp,
)


class ConnectNames:
    """Which names of one file are wfpy's `connect`, and which its `if_` and
    its `loop`, in the text its index has of it now: a reader of another text
    makes another (`Reader`)."""

    def __init__(self, file: Path, index: ProjectIndex) -> None:
        self.file = file
        self.index = index
        self._functions: list[ast.FunctionDef | ast.AsyncFunctionDef] | None = None
        self._said: dict[tuple[str, int], str | None] = {}
        self._top: dict[tuple[str, int, int | None], str | None] = {}
        self._inside: dict[tuple[str, int, int], str | None] = {}

    def is_connect(self, callee: str, line: int) -> bool:
        """Whether `callee` (`connect`, `w.connect`), called at `line`, is
        wfpy's `connect` by what the file binds its name to: every binding of
        it, in the function at that line or else at the file's top level, is
        wfpy's. A name nothing binds is taken for wfpy's, if it is `connect`:
        a file being written lacks its import."""
        return self._stands_for(callee, line) == _CONNECT

    def gone(self, callee: str, line: int) -> str | None:
        """`if_` or `loop` where `callee`, called at `line`, is wfpy's of that
        word, as `is_connect` says it of `connect`; None for any other."""
        return _GONE.get(self._stands_for(callee, line) or "")

    def _stands_for(self, callee: str, line: int) -> str | None:
        scopes = self._scopes(line)
        key = (callee, id(scopes[0]) if scopes else 0)
        if key not in self._said:
            called = _expression(callee)
            self._said[key] = self._origin(called, scopes, None, 0) if called is not None else None
        return self._said[key]

    def is_surely_connect(self, callee: str, line: int) -> bool:
        """Whether it is so whatever else the file does as it runs, for what
        is said to be a run's refusal: nothing puts another in the place of
        wfpy's, no star import may bind the name, and one that the function
        binds is bound above the line."""
        return self.is_connect(callee, line) and self._surely(callee, line, "connect")

    def is_surely_gone(self, callee: str, line: int) -> bool:
        """The same of wfpy's `if_` and `loop`, where the file binds the name:
        a run that finds none has another word for it."""
        word, tree = self.gone(callee, line), self.index.tree(self.file)
        if word is None or tree is None:
            return False
        head = callee.partition(".")[0]
        bound = (
            any(_facts_of(function).own[head] for function in self._scopes(line))
            or module_bindings(tree, head)
            or any(star.module == "wfpy" for star in _star_imports(tree))
        )
        return bool(bound) and self._surely(callee, line, word)

    def _surely(self, callee: str, line: int, word: str) -> bool:
        tree = self.index.tree(self.file)
        if tree is None or self.may_be_another(tree, word):
            return False
        head = callee.partition(".")[0]
        for function in self._scopes(line):
            if _facts_of(function).own[head]:
                above = [s for s in _on_the_way(function.body, line) if head in _bound_by(s)]
                return bool(above) and not any(_is_none(stmt, head) for stmt in above)
        if head in _declared_global(tree):
            return False  # whether that function has run is a run's to say
        return not any(_is_none(b.stmt, head) for b in module_bindings(tree, head))

    # ── What a name stands for ────────────────────────────────────────

    def _origin(
        self,
        expr: ast.expr,
        scopes: list[ast.FunctionDef | ast.AsyncFunctionDef],
        at: int | None,
        depth: int,
    ) -> str | None:
        """The dotted name of what `expr` stands for (`wfpy.connect`), read in
        `scopes`, the innermost first, or at the top level, at line `at` of
        it (None for a line that runs once the file has); None where the text
        does not show it."""
        if depth > 16:
            return None
        if isinstance(expr, ast.Attribute):
            of = self._origin(expr.value, scopes, at, depth + 1)
            return None if of is None else self._attribute(of, expr.attr, at, depth)
        if not isinstance(expr, ast.Name):
            return None
        for place, function in enumerate(scopes):
            if not _facts_of(function).own[expr.id]:
                continue
            # Read once: names that are given one another (`p = q`, `q = p`)
            # lead back to each other by every line that does.
            key = (expr.id, id(function), depth)
            if key not in self._inside:
                self._inside[key] = self._read_inside(expr.id, scopes[place:], depth)
            return self._inside[key]
        return self._at_top(expr.id, depth, at)

    def _read_inside(
        self, name: str, scopes: list[ast.FunctionDef | ast.AsyncFunctionDef], depth: int
    ) -> str | None:
        """What `name` stands for in the first of `scopes`, which binds it."""
        facts = _facts_of(scopes[0])
        given = facts.given.get(name, [])
        if len(given) != facts.own[name]:
            return None  # a parameter, a loop's target, a `del`, ...
        values = [stmt for stmt in given if not _is_none(stmt, name)]
        origins = {self._given(stmt, name, scopes, None, depth) for stmt in values}
        return origins.pop() if len(origins) == 1 else None

    def _attribute(self, of: str, name: str, at: int | None, depth: int) -> str | None:
        whole = f"{of}.{name}"
        if whole in _KEPT_AT:
            return None if self._replaced_above(at, "connect") else _CONNECT
        if whole in _GONE and self._replaced_above(at, _GONE[whole]):
            return None
        if of.partition(".")[0] == "wfpy":
            return whole
        source = self.index.module_file(of, near=self.file)
        return self._elsewhere(source, name, depth) if source is not None else whole

    def _elsewhere(self, file: Path, name: str, depth: int) -> str | None:
        """What `name` stands for at the top level of `file` of the project."""
        tree = self.index.tree(file)
        if tree is None or not (module_bindings(tree, name) or _star_imports(tree)):
            return None
        return ConnectNames(file, self.index)._at_top(name, depth + 1)

    def _at_top(self, name: str, depth: int, at: int | None = None) -> str | None:
        """What `name` stands for at the file's top level, at line `at` of it
        or once it has run; read once, for a file of many functions asks it in
        each."""
        key = (name, depth, at)
        if key not in self._top:
            self._top[key] = self._read_at_top(name, depth, at)
        return self._top[key]

    def _read_at_top(self, name: str, depth: int, at: int | None) -> str | None:
        tree = self.index.tree(self.file)
        if tree is None or depth > 16:
            return None
        bound = [b.stmt for b in module_bindings(tree, name) if not _is_none(b.stmt, name)]
        if at is not None:
            bound = [stmt for stmt in bound if stmt.lineno < at] or bound
        origins = {self._given(stmt, name, [], stmt.lineno, depth) for stmt in bound}
        if name in _declared_global(tree):
            origins |= self._given_by_functions(tree, name, depth)
        for star in _star_imports(tree):
            source, _dotted = self.index._import_source(self.file, star)
            if (
                source is not None
                and star.module != "wfpy"
                and self.index.binding(source, name, runtime=True) is not None
            ):
                origins.add(self._elsewhere(source, name, depth))
        if not origins and name in _wfpy_names() and not module_bindings(tree, name):
            return f"wfpy.{name}"
        return origins.pop() if len(origins) == 1 else None

    def _given_by_functions(self, tree: ast.Module, name: str, depth: int) -> set[str | None]:
        """What the functions that bind `name` of the top level (`global
        name`) give it."""
        origins: set[str | None] = set()
        declared = [
            part for part in ast.walk(tree) if isinstance(part, ast.Global) and name in part.names
        ]
        for function in self.functions():
            own = [part for part in own_parts(function) if part in declared]
            if not own:
                continue
            declared = [part for part in declared if part not in own]
            facts = _facts_of(function)
            given = facts.given.get(name, [])
            if len(given) + len(own) != facts.own[name]:
                return {None}  # a loop's target, a `del`, ...
            values = [stmt for stmt in given if not _is_none(stmt, name)]
            origins |= {self._given(stmt, name, [function], None, depth) for stmt in values}
        return {None} if declared else origins  # one in a class

    def _given(
        self,
        stmt: ast.stmt,
        name: str,
        scopes: list[ast.FunctionDef | ast.AsyncFunctionDef],
        at: int | None,
        depth: int,
    ) -> str | None:
        """What `stmt` binds `name` to: an import's, or a name's or a module's
        attribute (`link = connect`); None for any other value."""
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                if alias.asname == name:
                    return alias.name
                if alias.asname is None and alias.name.partition(".")[0] == name:
                    return name
        elif isinstance(stmt, ast.ImportFrom):
            for alias in stmt.names:
                if (alias.asname or alias.name) == name:
                    return self._imported(stmt, alias.name, at, depth)
        elif isinstance(stmt, ast.Assign):
            if any(isinstance(target, ast.Name) and target.id == name for target in stmt.targets):
                return self._origin(stmt.value, scopes, at, depth + 1)
        elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
            return self._origin(stmt.value, scopes, at, depth + 1)
        return None

    def _imported(self, stmt: ast.ImportFrom, name: str, at: int | None, depth: int) -> str | None:
        module = stmt.module or ""
        if not stmt.level and module.partition(".")[0] == "wfpy":
            return self._attribute(module, name, at, depth)
        source, dotted = self.index._import_source(self.file, stmt)
        if source is None:
            return f"{dotted}.{name}" if not stmt.level else None
        if source.name == "__init__.py" and self.index.binding(source, name) is None:
            return f"{dotted}.{name}"  # `from package import module`
        return self._elsewhere(source, name, depth)

    # ── The file's own functions ──────────────────────────────────────

    def _scopes(self, line: int) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
        """The functions `line` is in, the innermost first."""
        found = [f for f in self.functions() if f.lineno <= line <= (f.end_lineno or f.lineno)]
        return found[::-1]  # `ast.walk` comes to an outer one first

    def functions(self) -> list[ast.FunctionDef | ast.AsyncFunctionDef]:
        if self._functions is None:
            tree = self.index.tree(self.file)
            parts = ast.walk(tree) if tree is not None else ()
            self._functions = [part for part in parts if isinstance(part, _FUNCTIONS)]
        return self._functions

    # ── Another in the place of wfpy's ────────────────────────────────

    def _replaced_above(self, at: int | None, word: str) -> bool:
        """Whether the file's top level puts another `word` in the place of
        wfpy's above line `at` of it."""
        tree = self.index.tree(self.file)
        if tree is None:
            return False
        modules = _names_of_wfpy(tree)
        return any(
            _replaces(part, modules, word)
            for part in own_parts(tree)
            if at is None or getattr(part, "lineno", at) < at
        )

    @staticmethod
    def may_be_another(tree: ast.Module, word: str = "connect") -> bool:
        """Whether any part of the file does, a function that may never be
        called too, or a star import may give its names others."""
        if any(star.module != "wfpy" or star.level for star in _star_imports(tree)):
            return True
        modules = _names_of_wfpy(tree)
        return any(_replaces(part, modules, word) for part in ast.walk(tree))


def _expression(text: str) -> ast.expr | None:
    try:
        return ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None


def _bound_by(stmt: ast.AST) -> list[str]:
    """The names a statement binds by an import or by an assignment to each,
    one entry for each time `_names_given_by` counts."""
    if isinstance(stmt, (ast.Import, ast.ImportFrom)):
        return [alias.asname or alias.name.partition(".")[0] for alias in stmt.names]
    if isinstance(stmt, ast.Assign):
        return [target.id for target in stmt.targets if isinstance(target, ast.Name)]
    if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
        return [stmt.target.id]
    return []


def _is_none(stmt: ast.stmt, name: str) -> bool:
    """Whether `stmt` is `name = None` (`except ImportError: connect = None`):
    a run that calls `name` has another value of it."""
    if not isinstance(stmt, (ast.Assign, ast.AnnAssign)) or name not in _bound_by(stmt):
        return False
    return isinstance(stmt.value, ast.Constant) and stmt.value.value is None


def _on_the_way(body: list[ast.stmt], line: int) -> Iterator[ast.stmt]:
    """The statements of `body` a run that comes to `line` has made."""
    for stmt in body:
        if stmt.lineno > line:
            return
        yield stmt
        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            yield from _on_the_way(stmt.body, line)


def _declared_global(tree: ast.Module) -> frozenset[str]:
    """The names a function of the file may bind at its top level."""
    kept = tree.__dict__.get("_wfpy_globals")
    if not isinstance(kept, frozenset):
        parts = [part for part in ast.walk(tree) if isinstance(part, ast.Global)]
        kept = tree.__dict__["_wfpy_globals"] = frozenset(n for part in parts for n in part.names)
    return kept


def _names_of_wfpy(tree: ast.Module) -> set[str]:
    return {
        alias.asname or "wfpy"
        for part in ast.walk(tree)
        if isinstance(part, ast.Import)
        for alias in part.names
        if alias.name == "wfpy" or (alias.name.startswith("wfpy.") and alias.asname is None)
    }


def _replaces(part: ast.AST, modules: set[str], word: str) -> bool:
    """Whether `part` puts another `word` in the place of wfpy's, as
    `wfpy.connect = ...`, `setattr(wfpy, "connect", ...)` and
    `patch("wfpy.connect")` do with `connect`."""

    def is_wfpy(value: ast.AST) -> bool:
        return isinstance(value, ast.Name) and value.id in modules

    if isinstance(part, ast.Attribute):
        written = not isinstance(part.ctx, ast.Load)
        return written and part.attr == word and is_wfpy(part.value)
    if not isinstance(part, ast.Call):
        return False
    texts = {given.value for given in part.args if isinstance(given, ast.Constant)}
    return f"wfpy.{word}" in texts or (word in texts and any(map(is_wfpy, part.args)))


class _Bound:
    """The names a function binds, read of it once (`_facts_of`)."""

    def __init__(self, function: ast.AST) -> None:
        #: How often it does, in any block of it and in any function in it.
        self.times: Counter[str] = Counter()
        for part in ast.walk(function):
            self.times.update(_names_given_by(part, function))
        #: How often it does in its own scope, which its calls read.
        self.own: Counter[str] = Counter()
        #: The imports and the assignments that bind each there.
        self.given: dict[str, list[ast.stmt]] = {}
        for part in _scope_parts(function):
            self.own.update(_names_given_by(part, function))
            if isinstance(part, ast.stmt):
                for name in _bound_by(part):
                    self.given.setdefault(name, []).append(part)


def _names_given_by(part: ast.AST, function: ast.AST) -> list[str]:
    """The names `part`, one of `function`'s, gives a value or takes it from,
    by itself."""
    if isinstance(part, ast.Name):
        return [] if isinstance(part.ctx, ast.Load) else [part.id]
    if isinstance(part, ast.arg):
        return [part.arg]
    if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return [] if part is function else [part.name]
    if isinstance(part, ast.alias):
        return [part.asname or part.name.partition(".")[0]]
    if isinstance(part, (ast.Global, ast.Nonlocal)):
        return part.names
    # `except E as name`, `case Up() as name`, `case {**name}`.
    names = (getattr(part, "name", None), getattr(part, "rest", None))
    return [name for name in names if isinstance(name, str)]


def _scope_parts(function: ast.AST) -> Iterator[ast.AST]:
    """The parts of ``function`` that bind names in its own scope: not a
    parameter of a function in it, a method, or a comprehension's name; but
    what a function in it declares `nonlocal`, and a `:=` anywhere."""
    todo = list(ast.iter_child_nodes(function))
    while todo:
        part = todo.pop()
        if isinstance(part, _SCOPES):
            for inner in ast.walk(part):
                if isinstance(inner, ast.Nonlocal):
                    yield inner
                elif isinstance(inner, ast.NamedExpr):
                    yield inner.target
            if isinstance(part, ast.stmt):
                yield part  # the name of a function or a class
        else:
            yield part
            todo.extend(ast.iter_child_nodes(part))


def _facts_of(function: ast.AST) -> _Bound:
    """Kept on the function, which nothing changes once it is parsed."""
    kept = function.__dict__.get("_wfpy_bound")
    if not isinstance(kept, _Bound):
        kept = function.__dict__["_wfpy_bound"] = _Bound(function)
    return kept


def times_bound(function: ast.AST, name: str) -> int:
    """How often ``function`` binds ``name``, in any block of it and in any
    function in it: a value it is given, a parameter, an import, a `del`."""
    return _facts_of(function).times[name]


def own_parts(function: ast.AST) -> Iterator[ast.AST]:
    """The parts of ``function``, without those of a function in it."""
    todo = list(ast.iter_child_nodes(function))
    while todo:
        part = todo.pop()
        yield part
        if not isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            todo.extend(ast.iter_child_nodes(part))


def calls_made(function: ast.AST) -> Iterator[ast.Call]:
    """The calls that every run of ``function`` makes which comes to their
    lines: not one in a block, which may not run, or after an `and`, in a
    comprehension, in a function in it, nor one in a `with` or a `try`, which
    may take its error."""
    todo = [stmt for stmt in getattr(function, "body", []) if isinstance(stmt, ast.stmt)][::-1]
    parts: list[ast.AST] = [*todo]
    while parts:
        part = parts.pop()
        if isinstance(part, ast.Call):
            yield part
        parts.extend(_always_run(part)[::-1])


def _always_run(part: ast.AST) -> list[ast.AST]:
    """The parts of `part` that every run of it runs."""
    if isinstance(part, (ast.If, ast.While, ast.IfExp, ast.Assert)):
        return [part.test]
    if isinstance(part, (ast.For, ast.AsyncFor, ast.comprehension)):
        return [part.iter]
    if isinstance(part, (ast.With, ast.AsyncWith)):
        return [part.items[0].context_expr]
    if isinstance(part, ast.Match):
        return [part.subject]
    if isinstance(part, ast.BoolOp):
        return [part.values[0]]
    if isinstance(part, ast.Compare):
        return [part.left, part.comparators[0]]
    if isinstance(part, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        return [part.generators[0]]
    if isinstance(part, (*_FUNCTIONS, ast.ClassDef)):
        return [*part.decorator_list]
    if isinstance(part, (ast.Lambda, ast.Try)) or type(part).__name__ == "TryStar":
        return []
    return list(ast.iter_child_nodes(part))


# ── The calls of one statement ────────────────────────────────────────


@dataclass(frozen=True)
class Called:
    """One call of a statement, as a run of it makes it: in a comprehension,
    with the item it is made for in the place of the comprehension's name."""

    call: cst.Call
    #: The call as the statement has it.
    written: cst.Call
    #: What may keep a run from making it, or have it made more than once.
    held_by: str | None = None


def calls_in(node: cst.CSTNode) -> Iterator[Called]:
    """The calls of a statement, or of an expression, in the order a run
    makes them: those a call is given before it."""
    yield from _calls(node, {}, None)


def _calls(
    node: cst.CSTNode, items: dict[str, cst.BaseExpression], held_by: str | None
) -> Iterator[Called]:
    parts: list[tuple[cst.CSTNode, str | None]]
    if isinstance(node, (cst.ListComp, cst.SetComp, cst.DictComp, cst.GeneratorExp)):
        yield from _calls_of_comprehension(node, items, held_by)
        return
    if isinstance(node, cst.Lambda):
        parts = [(node.body, "lambda")]
    elif isinstance(node, cst.IfExp):
        parts = [(node.test, None), (node.body, "if"), (node.orelse, "if")]
    elif isinstance(node, cst.BooleanOperation):
        held = "and" if isinstance(node.operator, cst.And) else "or"
        parts = [(node.left, None), (node.right, held)]
    else:
        parts = [(child, None) for child in _children(node)]
    for part, word in parts:
        yield from _calls(part, items, held_by or word)
    if isinstance(node, cst.Call):
        args = [
            arg.with_changes(value=_put(arg.value, items)) if items else arg for arg in node.args
        ]
        call = node.with_changes(func=_put(node.func, items), args=args) if items else node
        yield Called(call, node, held_by)


def _children(node: cst.CSTNode) -> Sequence[cst.CSTNode]:
    """`node.children`, which goes through a visitor of libcst's: the parts of
    the kinds a body is made of are given without it, and no whitespace."""
    if isinstance(
        node, (cst.Name, cst.SimpleString, cst.Integer, cst.BaseParenthesizableWhitespace)
    ):
        return ()
    if isinstance(node, cst.SimpleStatementLine):
        return node.body
    if isinstance(node, cst.Assign):
        return [*(assigned.target for assigned in node.targets), node.value]
    if isinstance(node, (cst.Expr, cst.Attribute, cst.Arg)):
        return (node.value,)
    if isinstance(node, cst.Call):
        return [node.func, *(arg.value for arg in node.args)]
    return node.children


def _calls_of_comprehension(
    node: cst.ListComp | cst.SetComp | cst.DictComp | cst.GeneratorExp,
    items: dict[str, cst.BaseExpression],
    held_by: str | None,
) -> Iterator[Called]:
    yield from _calls(node.for_in.iter, items, held_by)
    made = [node.key, node.value] if isinstance(node, cst.DictComp) else [node.elt]
    # A generator makes nothing until something goes through it.
    rounds = None if isinstance(node, cst.GeneratorExp) else _rounds(node.for_in, items)
    if rounds is None:
        inner: list[cst.CSTNode] = [*node.for_in.ifs, *made]
        if node.for_in.inner_for_in is not None:
            inner.insert(0, node.for_in.inner_for_in)
        for part in inner:
            yield from _calls(part, items, held_by or "for")
        return
    for one in rounds:
        for part in made:
            yield from _calls(part, {**items, **one}, held_by)


def _rounds(
    comp: cst.CompFor, items: dict[str, cst.BaseExpression]
) -> list[dict[str, cst.BaseExpression]] | None:
    """What a comprehension's names hold each time round, where its text says
    it: `for x in (b, c)`, `for x, y in ((a, b), (b, c))`, `for _ in range(2)`."""
    if comp.ifs or comp.inner_for_in is not None or comp.asynchronous is not None:
        return None
    given = _items(comp.iter)
    if given is None:
        return None
    rounds: list[dict[str, cst.BaseExpression]] = []
    for value in given:
        names: list[cst.BaseExpression] = [comp.target]
        values: list[cst.BaseExpression] | None = [value]
        if isinstance(comp.target, (cst.Tuple, cst.List)):
            names = [element.value for element in comp.target.elements]
            values = _items(value)
        if values is None or len(values) != len(names):
            return None
        one: dict[str, cst.BaseExpression] = {}
        for name, item in zip(names, values):
            if not isinstance(name, cst.Name) or not _is_plain(item):
                return None
            one[name.value] = _put(item, items)
        rounds.append(one)
    return rounds


def _items(expr: cst.BaseExpression) -> list[cst.BaseExpression] | None:
    """The items of a tuple or a list written out, or of a `range(3)`."""
    if isinstance(expr, (cst.Tuple, cst.List)):
        if all(isinstance(element, cst.Element) for element in expr.elements):
            return [element.value for element in expr.elements]
        return None
    if (
        isinstance(expr, cst.Call)
        and isinstance(expr.func, cst.Name)
        and expr.func.value == "range"
        and len(expr.args) == 1
        and isinstance(expr.args[0].value, cst.Integer)
        and expr.args[0].value.evaluated_value <= _MOST_ITEMS
    ):
        return [cst.Integer(str(n)) for n in range(expr.args[0].value.evaluated_value)]
    return None


def _is_plain(expr: cst.BaseExpression) -> bool:
    """Whether `expr` may be read as many times as its name is: a name, a
    name's attribute, a string, a number; not a call, which makes a node."""
    while isinstance(expr, cst.Attribute):
        expr = expr.value
    return isinstance(expr, (cst.Name, cst.SimpleString, cst.ConcatenatedString, cst.Integer))


def _put(expr: cst.BaseExpression, items: dict[str, cst.BaseExpression]) -> cst.BaseExpression:
    """`expr` with each item in the place of the name that holds it: `expr`
    itself, whose place in the file is known, where it reads none."""
    if not any(
        isinstance(name, cst.Name) and name.value in items for name, _call in _uses(expr, None)
    ):
        return expr
    put = expr.visit(_Put(items))
    assert isinstance(put, cst.BaseExpression)
    return put


class _Put(cst.CSTTransformer):
    def __init__(self, items: dict[str, cst.BaseExpression]) -> None:
        super().__init__()
        self._items = items

    def leave_Attribute(
        self, original_node: cst.Attribute, updated_node: cst.Attribute
    ) -> cst.BaseExpression:
        # `x.In`: the name `x`, not the port's.
        return updated_node.with_changes(attr=original_node.attr)

    def leave_Arg(self, original_node: cst.Arg, updated_node: cst.Arg) -> cst.Arg:
        return updated_node.with_changes(keyword=original_node.keyword)

    def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.BaseExpression:
        return self._items.get(original_node.value, updated_node)


def uses_in(node: cst.CSTNode) -> Iterator[tuple[cst.BaseExpression, cst.Call | None]]:
    """The names a statement reads as values, `wfpy.connect` too, each with
    the call that is given it: not one it calls, nor one it only gives
    another name (`link = connect`)."""
    if isinstance(node, (cst.Import, cst.ImportFrom, cst.Global, cst.Nonlocal, cst.Del)):
        return
    if isinstance(node, (cst.Assign, cst.AnnAssign)):
        targets = (
            [node.target] if isinstance(node, cst.AnnAssign) else [t.target for t in node.targets]
        )
        renames = isinstance(node.value, (cst.Name, cst.Attribute))
        if node.value is None or (renames and all(isinstance(t, cst.Name) for t in targets)):
            return
        yield from _uses(node.value, None)
        return
    yield from _uses(node, None)


def _uses(
    node: cst.CSTNode, within: cst.Call | None
) -> Iterator[tuple[cst.BaseExpression, cst.Call | None]]:
    if isinstance(node, (cst.Name, cst.Attribute)):
        yield node, within
        if isinstance(node, cst.Attribute):
            yield from _uses(node.value, within)
    elif isinstance(node, cst.Call):
        if not isinstance(node.func, (cst.Name, cst.Attribute)):
            yield from _uses(node.func, within)
        for arg in node.args:
            yield from _uses(arg.value, node)
    elif isinstance(node, cst.NamedExpr):
        yield from _uses(node.value, within)
    else:
        own = _names_of_its_own(node)
        for child in _children(node):
            for name, call in _uses(child, within):
                if not own or _head(name) not in own:
                    yield name, call


def _names_of_its_own(node: cst.CSTNode) -> set[str]:
    """The parameters of a lambda, the names of a comprehension."""
    given: list[cst.BaseExpression] = []
    if isinstance(node, cst.Lambda):
        params = node.params
        every = [*params.posonly_params, *params.params, *params.kwonly_params]
        every += [
            star for star in (params.star_arg, params.star_kwarg) if isinstance(star, cst.Param)
        ]
        given = [param.name for param in every]
    elif isinstance(node, (cst.ListComp, cst.SetComp, cst.DictComp, cst.GeneratorExp)):
        comp: cst.CompFor | None = node.for_in
        while comp is not None:
            given.append(comp.target)
            comp = comp.inner_for_in
    names: set[str] = set()
    while given:
        part = given.pop()
        if isinstance(part, cst.Name):
            names.add(part.value)
        elif isinstance(part, (cst.Tuple, cst.List)):
            given.extend(element.value for element in part.elements)
    return names


def _head(name: cst.BaseExpression) -> str | None:
    while isinstance(name, cst.Attribute):
        name = name.value
    return name.value if isinstance(name, cst.Name) else None
