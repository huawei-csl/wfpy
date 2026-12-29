"""Which names of a workflow's body are sure to be bound where a line reads them.

An edit that writes a line naming a node (`connect(x.Out, y.In)`) has to write
it where `x` and `y` are bound, or the file it leaves fails with an
UnboundLocalError as the workflow is built. A name is sure where every way the
body can come to the line binds it: a statement that has run binds its names,
an `if` binds what each of its branches binds, and a block that may not run
(the body of a `for`, of a `while`, of an `if` with no `else`, one `except` of
a `try`) binds nothing for the lines after it. The target of a `for` is bound
by the loop's own line, and holds its last item below it. A name a line has read is bound
below that line, or the body had ended there.

The rule is Python's own order of a body, read without running it. It takes
the safe side: a name it does not call sure may still be bound in a run.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence

import libcst as cst

#: The names sure to be bound at a place, or None where no run comes (after a
#: `return` or a `raise`).
State = frozenset[str] | None


def _targets(target: cst.CSTNode) -> Iterator[str]:
    if isinstance(target, cst.Name):
        yield target.value
    elif isinstance(target, (cst.Tuple, cst.List)):
        for element in target.elements:
            yield from _targets(element.value)
    elif isinstance(target, cst.StarredElement):
        yield from _targets(target.value)


def _imported(small: cst.Import | cst.ImportFrom) -> Iterator[str]:
    if isinstance(small.names, cst.ImportStar):
        return
    for alias in small.names:
        name: cst.CSTNode = alias.asname.name if alias.asname is not None else alias.name
        while isinstance(name, cst.Attribute):
            name = name.value
        yield from _targets(name)


class _Touched(cst.CSTVisitor):
    """The names a statement binds, and those it deletes, at any depth of its
    blocks."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        self.deleted: set[str] = set()

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self.names.add(node.name.value)
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self.names.add(node.name.value)
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_CompFor(self, node: cst.CompFor) -> bool:
        return False

    def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
        self.names.update(_targets(node.target))

    def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
        self.names.update(_targets(node.target))

    def visit_AugAssign(self, node: cst.AugAssign) -> None:
        self.names.update(_targets(node.target))

    def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
        self.names.update(_targets(node.target))

    def visit_For(self, node: cst.For) -> None:
        self.names.update(_targets(node.target))

    def visit_AsName(self, node: cst.AsName) -> None:
        self.names.update(_targets(node.name))

    def visit_Import(self, node: cst.Import) -> None:
        self.names.update(_imported(node))

    def visit_ImportFrom(self, node: cst.ImportFrom) -> None:
        self.names.update(_imported(node))

    def visit_Del(self, node: cst.Del) -> None:
        self.deleted.update(_targets(node.target))


def _touched(node: cst.CSTNode) -> _Touched:
    visitor = _Touched()
    node.visit(visitor)
    return visitor


def bound_in(node: cst.CSTNode) -> set[str]:
    """The names `node`, a statement, binds anywhere in it, not those of a
    function or a class it defines."""
    return _touched(node).names


def _deleted(node: cst.CSTNode) -> set[str]:
    return _touched(node).deleted


def _binds_or_deletes(node: cst.CSTNode, name: str) -> bool:
    found = _touched(node)
    return name in found.names or name in found.deleted


class _Reads(cst.CSTVisitor):
    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: cst.Name) -> None:
        self.names.add(node.value)

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        node.value.visit(self)
        return False

    def visit_Arg(self, node: cst.Arg) -> bool:
        node.value.visit(self)
        return False

    def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:
        if isinstance(node.target, (cst.Attribute, cst.Subscript)):
            node.target.visit(self)
        return False

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if node.value is not None:
            node.value.visit(self)
        return False

    def visit_AsName(self, node: cst.AsName) -> bool:
        return False

    def visit_NamedExpr(self, node: cst.NamedExpr) -> bool:
        node.value.visit(self)
        return False

    def visit_Import(self, node: cst.Import) -> bool:
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        return False


def reads_of(stmt: cst.CSTNode) -> set[str]:
    """The names `stmt` reads itself: of a compound statement its header's,
    not its blocks'; of a function or a class it defines none, which are read
    when it is called."""
    visitor = _Reads()
    if isinstance(stmt, (cst.If, cst.While)):
        stmt.test.visit(visitor)
    elif isinstance(stmt, cst.For):
        stmt.iter.visit(visitor)
    elif isinstance(stmt, cst.With):
        for item in stmt.items:
            item.item.visit(visitor)
    elif isinstance(stmt, cst.Match):
        stmt.subject.visit(visitor)
    elif isinstance(stmt, cst.SimpleStatementLine):
        stmt.visit(visitor)
    return visitor.names


class _Passed(cst.CSTVisitor):
    """The names sure to be bound once an expression, or a small statement, has
    run: those its `:=` bind and those it reads, which would have ended the
    body where they were not. Only what runs whenever the whole does."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: cst.Name) -> None:
        self.names.add(node.value)

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        node.value.visit(self)
        return False

    def visit_Arg(self, node: cst.Arg) -> bool:
        node.value.visit(self)
        return False

    def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
        if node.value is not None:
            node.value.visit(self)
        return False

    def visit_Assert(self, node: cst.Assert) -> bool:
        node.test.visit(self)
        return False

    def visit_ImportAlias(self, node: cst.ImportAlias) -> bool:
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        return False

    def visit_NameItem(self, node: cst.NameItem) -> bool:
        return False

    def visit_BooleanOperation(self, node: cst.BooleanOperation) -> bool:
        node.left.visit(self)
        return False

    def visit_IfExp(self, node: cst.IfExp) -> bool:
        node.test.visit(self)
        return False

    def visit_Comparison(self, node: cst.Comparison) -> bool:
        node.left.visit(self)
        node.comparisons[0].comparator.visit(self)
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_CompFor(self, node: cst.CompFor) -> bool:
        return False

    def visit_ListComp(self, node: cst.ListComp) -> bool:
        return False

    def visit_SetComp(self, node: cst.SetComp) -> bool:
        return False

    def visit_DictComp(self, node: cst.DictComp) -> bool:
        return False

    def visit_GeneratorExp(self, node: cst.GeneratorExp) -> bool:
        return False


def _run(node: cst.CSTNode) -> set[str]:
    visitor = _Passed()
    node.visit(visitor)
    return visitor.names


def _join(one: State, other: State) -> State:
    if one is None or other is None:
        return other if one is None else one
    return one & other


def _ends_what_it_begins(stmt: cst.With) -> bool:
    """Whether the lines after a `with` find what its body binds: not after
    `with suppress(...)`, which goes on from a body that raised."""
    for item in stmt.items:
        call = item.item
        if isinstance(call, cst.Call):
            name = call.func.attr if isinstance(call.func, cst.Attribute) else call.func
            if isinstance(name, cst.Name) and name.value == "suppress":
                return False
    return True


class Reading:
    """One reading of a body, from its first line on. `at`, when given, is
    called with each statement and the names sure before it, at any depth."""

    def __init__(self, at: Callable[[cst.BaseStatement, State], None] | None = None) -> None:
        self._at = at

    def suite(self, suite: cst.BaseSuite, state: State) -> State:
        """The names sure after `suite`, entered with `state`."""
        if isinstance(suite, cst.SimpleStatementSuite):
            return self._small(suite.body, state)
        return self.statements(suite.body, state) if isinstance(suite, cst.IndentedBlock) else state

    def statements(self, body: Sequence[cst.BaseStatement], state: State) -> State:
        for stmt in body:
            state = self._statement(stmt, state)
        return state

    def _statement(self, stmt: cst.BaseStatement, state: State) -> State:
        if self._at is not None:
            self._at(stmt, state)
        if state is None:
            return None
        if isinstance(stmt, cst.SimpleStatementLine):
            return self._small(stmt.body, state)
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            return state | {stmt.name.value}
        if isinstance(stmt, cst.If):
            before = state | _run(stmt.test)
            after = self.suite(stmt.body, before)
            if isinstance(stmt.orelse, cst.If):
                return _join(after, self._statement(stmt.orelse, before))
            return _join(after, self.suite(stmt.orelse.body, before) if stmt.orelse else before)
        if isinstance(stmt, cst.With):
            for item in stmt.items:
                state = state | _run(item.item)
                if item.asname is not None:
                    state = state | set(_targets(item.asname.name))
            after = self.suite(stmt.body, state)
            return after if _ends_what_it_begins(stmt) else state - _deleted(stmt.body)
        if isinstance(stmt, (cst.For, cst.While)):
            state = state | _run(stmt.iter if isinstance(stmt, cst.For) else stmt.test)
            inside = state | set(_targets(stmt.target)) if isinstance(stmt, cst.For) else state
            self.suite(stmt.body, inside - _deleted(stmt.body))
            # The target holds the last item below the loop, as the drawing of
            # the body takes it: over nothing, it draws no node either.
            state = inside - _deleted(stmt.body)
            if stmt.orelse is not None:
                self.suite(stmt.orelse.body, state)
            return state
        if isinstance(stmt, (cst.Try, cst.TryStar)):
            after = self.suite(stmt.body, state)
            raised = state - _deleted(stmt.body)
            if stmt.orelse is not None:
                after = self.suite(stmt.orelse.body, after)
            for handler in stmt.handlers:
                name = set(_targets(handler.name.name)) if handler.name is not None else set()
                caught = self.suite(handler.body, raised | name)
                after = _join(after, None if caught is None else caught - name)
            if stmt.finalbody is not None:
                last = self.suite(stmt.finalbody.body, raised if after is None else after)
                return None if after is None else last
            return after
        if isinstance(stmt, cst.Match):
            before = state | _run(stmt.subject)
            every = False
            joined: State = None
            for case in stmt.cases:
                joined = _join(joined, self.suite(case.body, before))
                pattern = case.pattern
                every = every or (
                    isinstance(pattern, cst.MatchAs) and pattern.pattern is None and not case.guard
                )
            return joined if every else _join(joined, before)
        return state

    def _small(self, body: Sequence[cst.BaseSmallStatement], state: State) -> State:
        for small in body:
            if state is None:
                return None
            if isinstance(small, (cst.Return, cst.Raise, cst.Break, cst.Continue)):
                return None
            state = state | _run(small)
            if isinstance(small, cst.Assign):
                for target in small.targets:
                    state = state | set(_targets(target.target))
            elif isinstance(small, cst.AnnAssign):
                if small.value is not None:
                    state = state | set(_targets(small.target))
            elif isinstance(small, (cst.Import, cst.ImportFrom)):
                state = state | set(_imported(small))
            elif isinstance(small, cst.Del):
                state = state - set(_targets(small.target))
        return state


def sure_at(
    body: cst.IndentedBlock, block: cst.IndentedBlock, index: int, given: Sequence[str]
) -> State:
    """The names sure to be bound before statement `index` of `block`, a block
    of `body` at any depth (or `body` itself), entered with the names `given`."""
    found: list[State] = []
    if index < len(block.body):
        wanted = block.body[index]

        def at(stmt: cst.BaseStatement, state: State) -> None:
            if stmt is wanted:
                found.append(state)

        Reading(at).statements(body.body, frozenset(given))
        return found[0] if found else frozenset()

    class _Ends(Reading):
        def suite(self, suite: cst.BaseSuite, state: State) -> State:
            after = super().suite(suite, state)
            if suite is block:
                found.append(after)
            return after

    after = _Ends().suite(body, frozenset(given))
    return found[0] if found else after


def doubt_above(
    body: cst.IndentedBlock, block: cst.IndentedBlock, index: int, name: str
) -> cst.CSTNode | None:
    """What leaves `name` in doubt before statement `index` of `block`, a block
    of `body`: the last statement above it that binds or deletes the name, in
    `block` or in a block around it, or the block inside that statement which
    may not run to its end. None when nothing above binds it."""
    seen: list[cst.CSTNode] = []
    wanted = block.body[index] if index < len(block.body) else None

    class _Above(Reading):
        done = False

        def _statement(self, stmt: cst.BaseStatement, state: State) -> State:
            self.done = self.done or stmt is wanted
            around = any(node is block for node in _blocks(stmt))
            if not self.done and not around and _binds_or_deletes(stmt, name):
                seen.append(stmt)
                return state  # not the statements inside it
            return super()._statement(stmt, state)

        def suite(self, suite: cst.BaseSuite, state: State) -> State:
            after = super().suite(suite, state)
            self.done = self.done or suite is block
            return after

    _Above().suite(body, frozenset())
    return _doubtful(seen[-1], name) if seen else None


def _blocks(node: cst.CSTNode) -> Iterator[cst.CSTNode]:
    for child in node.children:
        if isinstance(child, cst.IndentedBlock):
            yield child
        yield from _blocks(child)


def _doubtful(stmt: cst.CSTNode, name: str) -> cst.CSTNode:
    """`stmt`, or the statement in its body where it is a `with` whose body
    runs to its end: the outermost one that leaves `name` in doubt."""
    if (
        isinstance(stmt, cst.With)
        and _ends_what_it_begins(stmt)
        and isinstance(stmt.body, cst.IndentedBlock)
    ):
        for inner in reversed(stmt.body.body):
            if _binds_or_deletes(inner, name):
                return _doubtful(inner, name)
    return stmt
