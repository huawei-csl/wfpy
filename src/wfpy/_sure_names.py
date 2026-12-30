"""Which names of a workflow's body are bound where a line would read them.

An edit that writes a line naming a node (`connect(x.Out, y.In)`) has to write
it where `x` and `y` are bound, or the file it leaves fails with an
UnboundLocalError as the workflow is built. `Reading` follows the ways a run
can take through the body, in Python's own order and without running it, and
keeps for each line the names bound on each way that comes there. A name is
sure at a line when every way has it, possible when one has, and there is no
place for the line when none has.

What is not known is taken as possible, so that no name is called impossible
that a run can bind. Two things are taken as they are written, and a file that
does otherwise is read wrongly: a `with` lets an exception out (only
`contextlib.suppress`, by the name the file imports it by, is known to stop
one), and a function called runs to its end (only `sys.exit` and its like are
known not to).
"""

from __future__ import annotations

import ast
import dataclasses
import sys
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence

import libcst as cst

#: The names bound on one way through the body; `=x` for an `x` that holds a
#: value that is no node (`x = None`, `import os as x`), `~x:n` where line `n`
#: of the reading's own gave it something not known, and `?x:n` where it was
#: bound before that, so that it may hold a node no longer.
Way = frozenset[str]
#: The ways that come to a place; none where no run comes.
Ways = frozenset[Way]

#: The calls that do not come back, by where the name is from.
_ENDS = frozenset(
    {"sys.exit", "os._exit", "os.abort", "builtins.exit", "builtins.quit", "_thread.exit"}
)
#: The builtins whose call gives a value that is no node.
_VALUES = frozenset(
    f"builtins.{name}"
    for name in (
        "abs bool bytes chr dict float format frozenset hash hex id input int isinstance "
        "len list oct ord print range repr round set str sum tuple"
    ).split()
)
#: The builtins that go through what they are given, item for item.
_SAME_ITEMS = frozenset(
    f"builtins.{name}" for name in "enumerate iter list reversed set sorted tuple".split()
)


@dataclasses.dataclass(frozen=True)
class _What:
    """What an expression gives, as far as it is written: `held` is whether it
    is a node (None where that is not known), `items` what each item of it is
    where their number is written, `each` what any item of it is, itself
    where neither is given."""

    held: bool | None
    items: tuple[_What, ...] | None = None
    each: _What | None = None

    def any(self) -> _What:
        """What an item of it is, whichever."""
        if self.items is not None:
            return _together(self.items)
        return self.each or self

    def part(self, index: int, number: int) -> _What:
        """What item `index` is where it is unpacked in `number` names."""
        if self.items is not None and len(self.items) == number:
            return self.items[index]
        return self.any()

    def bare(self) -> bool:
        """Whether no node is in it, however deep."""
        if self.held is not False:
            return False
        if self.items is not None:
            return all(item.bare() for item in self.items)
        return self.each is None or self.each.bare()


_NODE, _VALUE, _UNKNOWN = _What(True), _What(False), _What(None)


def _together(all_of: Sequence[_What]) -> _What:
    """What one of `all_of` is, whichever; a value where there is none."""
    if not all_of:
        return _VALUE
    if all(one == all_of[0] for one in all_of):
        return all_of[0]
    held = {one.held for one in all_of}
    if held == {False}:
        return _VALUE if all(one.bare() for one in all_of) else _What(False, each=_UNKNOWN)
    return _NODE if held == {True} else _UNKNOWN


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


def _dotted(node: cst.CSTNode | None) -> str | None:
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        head = _dotted(node.value)
        return f"{head}.{node.attr.value}" if head is not None else None
    return None


class _Bound(cst.CSTVisitor):
    """The names a statement binds, and those it deletes, at any depth of its
    blocks, not those of a function, a class or a lambda in it."""

    def __init__(self) -> None:
        self.names: set[str] = set()
        #: Bound by more than one line, or more than one form.
        self.again: set[str] = set()
        self.deleted: set[str] = set()
        #: Given a type and no value: Python's local, bound to nothing.
        self.annotated: set[str] = set()

    def _add(self, names: Iterable[str]) -> None:
        names = set(names)
        self.again |= self.names & names
        self.names |= names

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        self._add({node.name.value})
        return False

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._add({node.name.value})
        return False

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

    def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
        self._add(_targets(node.target))

    def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
        if node.value is not None:
            self._add(_targets(node.target))
        else:
            self.annotated.update(_targets(node.target))

    def visit_AugAssign(self, node: cst.AugAssign) -> None:
        self._add(_targets(node.target))

    def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
        self._add(_targets(node.target))

    def visit_For(self, node: cst.For) -> None:
        self._add(_targets(node.target))

    def visit_WithItem(self, node: cst.WithItem) -> None:
        if node.asname is not None:
            self._add(_targets(node.asname.name))

    def visit_ExceptHandler(self, node: cst.ExceptHandler) -> None:
        self._handler(node)

    def visit_ExceptStarHandler(self, node: cst.ExceptStarHandler) -> None:
        self._handler(node)

    def _handler(self, node: cst.ExceptHandler | cst.ExceptStarHandler) -> None:
        if node.name is not None:
            # Python deletes the name at the end of the handler.
            self.deleted.update(_targets(node.name.name))

    def visit_MatchAs(self, node: cst.MatchAs) -> None:
        if node.name is not None:
            self._add({node.name.value})

    def visit_MatchStar(self, node: cst.MatchStar) -> None:
        if node.name is not None:
            self._add({node.name.value})

    def visit_MatchMapping(self, node: cst.MatchMapping) -> None:
        if node.rest is not None:
            self._add({node.rest.value})

    def visit_Import(self, node: cst.Import) -> bool:
        self._add(_imported(node))
        return False

    def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
        self._add(_imported(node))
        return False

    def visit_TypeAlias(self, node: cst.TypeAlias) -> bool:
        self._add({node.name.value})
        return False

    def visit_Del(self, node: cst.Del) -> None:
        self.deleted.update(_targets(node.target))


def _bound(node: cst.CSTNode) -> _Bound:
    visitor = _Bound()
    node.visit(visitor)
    return visitor


def bound_in(node: cst.CSTNode) -> set[str]:
    """The names `node`, a statement or an expression, binds anywhere in it,
    not those of a function or a class it defines."""
    return _bound(node).names


def bound_again_in(node: cst.CSTNode) -> set[str]:
    """Those of `bound_in` that more than one line of `node` binds."""
    return _bound(node).again


def deleted_in(node: cst.CSTNode) -> set[str]:
    """The names `node` deletes, not those of a function or a class in it."""
    return _bound(node).deleted


def locals_of(fn: cst.FunctionDef) -> set[str]:
    """The names Python takes as local to function `fn`, its parameters
    included, whether a line binds them or not."""
    found = _bound(fn.body)
    params = (
        *fn.params.posonly_params,
        *fn.params.params,
        *fn.params.kwonly_params,
        fn.params.star_arg,
        fn.params.star_kwarg,
    )
    given = {param.name.value for param in params if isinstance(param, cst.Param)}
    return found.names | found.deleted | found.annotated | given


class Origins:
    """Where the names of a file are from, where it is beyond doubt: a name
    every binding of which, anywhere in the file, is one import, and a builtin
    the file binds nowhere."""

    def __init__(self, module: cst.Module) -> None:
        self._from: dict[str, set[str | None]] = {}
        self._star = False
        origins = self

        class _Names(cst.CSTVisitor):
            """What a class's body binds, a method's name included, is read
            through the class only, so it is left out."""

            def __init__(self) -> None:
                self.in_class = [False]

            def _bind(self, name: str, origin: str | None) -> None:
                if not self.in_class[-1]:
                    origins._add(name, origin)

            def visit_Import(self, node: cst.Import) -> bool:
                for alias in node.names:
                    whole = _dotted(alias.name) or ""
                    if alias.asname is not None:
                        for name in _targets(alias.asname.name):
                            self._bind(name, whole)
                    else:
                        head = whole.partition(".")[0]
                        self._bind(head, head)
                return False

            def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
                if isinstance(node.names, cst.ImportStar):
                    origins._star = True
                    return False
                source = _dotted(node.module) if not node.relative else None
                for alias in node.names:
                    name = _dotted(alias.name) or ""
                    held = alias.asname.name if alias.asname is not None else alias.name
                    for given in _targets(held):
                        self._bind(given, f"{source}.{name}" if source is not None else None)
                return False

            def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
                self._bind(node.name.value, None)
                self.in_class.append(False)

            def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
                self.in_class.pop()

            def visit_ClassDef(self, node: cst.ClassDef) -> None:
                self._bind(node.name.value, None)
                self.in_class.append(True)

            def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
                self.in_class.pop()

            def visit_Param(self, node: cst.Param) -> None:
                self._bind(node.name.value, None)

            def on_visit(self, node: cst.CSTNode) -> bool:
                if isinstance(node, _BINDERS):
                    for name in _own_names(node):
                        self._bind(name, None)
                return super().on_visit(node)

        module.visit(_Names())

    def _add(self, name: str, origin: str | None) -> None:
        self._from.setdefault(name, set()).add(origin)

    def of(self, node: cst.CSTNode) -> str | None:
        """`contextlib.suppress` for `suppress`, `sys.exit` for `sys.exit`,
        `builtins.len` for `len`; None where it is not beyond doubt."""
        dotted = _dotted(node)
        if dotted is None:
            return None
        head, dot, rest = dotted.partition(".")
        found = self._from.get(head)
        if found is None:
            return None if dot or self._star else f"builtins.{head}"
        if len(found) != 1:
            return None
        origin = next(iter(found))
        return f"{origin}{dot}{rest}" if origin is not None else None


_BINDERS = (
    cst.AssignTarget,
    cst.AnnAssign,
    cst.AugAssign,
    cst.NamedExpr,
    cst.For,
    cst.CompFor,
    cst.WithItem,
    cst.ExceptHandler,
    cst.ExceptStarHandler,
    cst.MatchAs,
    cst.MatchStar,
    cst.MatchMapping,
    cst.TypeAlias,
)


def _own_names(node: cst.CSTNode) -> Iterator[str]:
    """The names a node of `_BINDERS` binds itself."""
    if isinstance(node, (cst.AssignTarget, cst.AnnAssign, cst.AugAssign, cst.NamedExpr)):
        yield from _targets(node.target)
    elif isinstance(node, (cst.For, cst.CompFor)):
        yield from _targets(node.target)
    elif isinstance(node, cst.WithItem) and node.asname is not None:
        yield from _targets(node.asname.name)
    elif isinstance(node, (cst.ExceptHandler, cst.ExceptStarHandler)) and node.name is not None:
        yield from _targets(node.name.name)
    elif isinstance(node, (cst.MatchAs, cst.MatchStar)) and node.name is not None:
        yield node.name.value
    elif isinstance(node, cst.MatchMapping) and node.rest is not None:
        yield node.rest.value
    elif isinstance(node, cst.TypeAlias):
        yield node.name.value


def _truth(test: cst.CSTNode) -> bool | None:
    """Whether a test written as a value holds; None for any other."""
    if isinstance(test, cst.Name):
        return {"True": True, "False": False, "None": False}.get(test.value)
    if isinstance(test, cst.Integer):
        return test.evaluated_value != 0
    if isinstance(test, cst.UnaryOperation) and isinstance(test.operator, cst.Not):
        held = _truth(test.expression)
        return None if held is None else not held
    return None


def _literal(node: cst.CSTNode) -> tuple[object, ...]:
    """The value `node` is written as, alone in a tuple; none for any other."""
    if isinstance(node, (cst.MatchValue, cst.MatchSingleton)):
        node = node.value
    if not isinstance(node, (cst.BaseNumber, cst.SimpleString, cst.UnaryOperation, cst.Name)):
        return ()
    try:
        return (ast.literal_eval(cst.Module([]).code_for_node(node).strip()),)
    except (ValueError, SyntaxError, TypeError):
        return ()


def _matches(subject: tuple[object, ...], pattern: cst.MatchPattern) -> bool | None:
    """Whether a `case` pattern takes the value `subject` (`_literal`): None
    where one of the two is not written as a value."""
    if _takes_all(pattern):
        return True
    if not subject:
        return None
    if isinstance(pattern, cst.MatchAs) and pattern.pattern is not None:
        return _matches(subject, pattern.pattern)
    if isinstance(pattern, cst.MatchOr):
        each = [_matches(subject, element.pattern) for element in pattern.patterns]
        return True if True in each else None if None in each else False
    given = _literal(pattern)
    if not given:
        return None
    if isinstance(pattern, cst.MatchSingleton):
        return subject[0] is given[0]
    return bool(subject[0] == given[0])


def _singletons(pattern: cst.MatchPattern) -> set[str]:
    """`True` and `False`, as far as the pattern takes them by their names."""
    if isinstance(pattern, cst.MatchSingleton):
        return {pattern.value.value}
    if isinstance(pattern, cst.MatchAs) and pattern.pattern is not None:
        return _singletons(pattern.pattern)
    if isinstance(pattern, cst.MatchOr):
        return set().union(*(_singletons(element.pattern) for element in pattern.patterns))
    return set()


def _takes_all(pattern: cst.MatchPattern) -> bool:
    """Whether a `case` pattern matches whatever it is given."""
    if isinstance(pattern, cst.MatchAs):
        return pattern.pattern is None or _takes_all(pattern.pattern)
    return isinstance(pattern, cst.MatchOr) and any(
        _takes_all(element.pattern) for element in pattern.patterns
    )


@dataclasses.dataclass
class _Loop:
    breaks: set[Way] = dataclasses.field(default_factory=set)
    continues: set[Way] = dataclasses.field(default_factory=set)


@dataclasses.dataclass(frozen=True)
class Missed:
    """The line `stmt` reads `name` where no way has it; `by` is the function
    of the body it calls that reads it, where it is not the line itself."""

    stmt: cst.BaseStatement
    name: str
    by: str | None


class Reading:
    """One reading of a workflow's body, for the names `names`: the ways that
    come before and behind each statement of it, and to the end of each block.

    With `proves`, a name a line reads is bound below that line, or the run
    had ended there. Without, a line that reads a name no way has is kept in
    `missed`, and the reading goes on as it was: what a line moved further
    down leaves above it.

    `nodes` are those of `names` that are to hold a node: one that holds a
    value is as good as not bound. `makes` says of what a call calls whether
    the call makes a node, None where it is not known."""

    def __init__(
        self,
        body: cst.IndentedBlock,
        names: Sequence[str],
        given: Sequence[str],
        origins: Origins,
        *,
        nodes: Iterable[str] = (),
        makes: Callable[[cst.BaseExpression], bool | None] = lambda callee: None,
        proves: bool = True,
    ) -> None:
        self.body = body
        self.names = frozenset(names)
        self.origins = origins
        self.missed: list[Missed] = []
        self.to_hold = frozenset(nodes)
        self._makes = makes
        self._proves = proves
        self._made: set[str] = set(given)
        #: The marks a way may have for each name, and those of them that say
        #: that it may hold a node no longer, each with the line that did it.
        self._marks: dict[str, set[str]] = {name: {f"={name}"} for name in names}
        self._doubted: dict[str, cst.BaseStatement | None] = {}
        self._before: dict[int, Ways] = {}
        self._behind: dict[int, Ways] = {}
        self._ends: dict[int, Ways] = {}
        self._loops: list[_Loop] = []
        #: For each `try` and `with suppress(...)` the reading is in, the ways
        #: on which a line of it may raise.
        self._raised: list[set[Way]] = []
        #: For each `with` the reading is in, the ways that end in it by an
        #: exception, which an `__exit__` of the file's own may stop.
        self._thrown: list[set[Way]] = [set()]
        #: The names each function of the body reads, by the function's name.
        self._reads_of: dict[str, set[str]] = {}
        self._hidden: list[set[str]] = []
        self._now: cst.BaseStatement | None = None
        self._suite(body, frozenset({self.names & set(given)}))

    # What it found.

    def before(self, stmt: cst.CSTNode) -> Ways:
        return self._before.get(id(stmt), frozenset())

    def behind(self, stmt: cst.CSTNode) -> Ways:
        return self._behind.get(id(stmt), frozenset())

    def at(self, block: cst.IndentedBlock, index: int) -> Ways:
        """The ways that come to statement `index` of `block`, or to its end."""
        if index < len(block.body):
            return self.before(block.body[index])
        return self._ends.get(id(block), frozenset())

    def sure(self, ways: Ways) -> bool:
        return self.bound(ways) and not any(
            mark in self._doubted for way in ways for mark in way - self.names
        )

    def bound(self, ways: Ways) -> bool:
        """Whether every way has every name, whatever a line may have put in
        one after its node."""
        return bool(ways) and all(self.names <= way for way in ways)

    def possible(self, ways: Ways) -> bool:
        return any(self.names <= way for way in ways)

    def ever(self, name: str) -> bool:
        """Whether a way through the body binds `name`, wherever it goes."""
        return name in self._made

    def used_again(self, ways: Ways) -> cst.CSTNode | None:
        """The last line that may have put no node in a name after its node."""
        lines = [line for mark, line in self._doubted.items() if any(mark in way for way in ways)]
        return lines[-1] if lines else None

    # The ways through a name.

    def _bind(self, ways: Ways, given: Mapping[str, bool | None]) -> Ways:
        """The ways below a line that binds each name of `given` to a node
        (True), to a value (False) or to what is not known (None)."""
        for name, held in given.items():
            if name not in self.names or any(name in own for own in self._hidden):
                continue
            if ways:
                self._made.add(name)
            marks = self._marks[name]
            if name not in self.to_hold or held is True:
                ways = frozenset((way - marks) | {name} for way in ways)
            elif held is False:
                ways = frozenset((way - marks - {name}) | {f"={name}"} for way in ways)
                continue
            else:
                ways = self._bind_unknown(ways, name)
        return ways

    def _bind_unknown(self, ways: Ways, name: str) -> Ways:
        """A line that may give `name` a node, or something else: where it had
        one from another line, that is said (`?x`), and the line of a loop's
        turn before is the same line."""
        given, doubted = (f"{sign}{name}:{id(self._now)}" for sign in "~?")
        marks = self._marks[name]
        after: set[Way] = set()
        for way in ways:
            again = name in way and (given not in way or doubted in way)
            after.add((way - marks) | {name, given} | ({doubted} if again else set()))
        marks.update((given, doubted))
        self._doubted[doubted] = self._now
        return frozenset(after)

    def _unbind(self, ways: Ways, names: Iterable[str]) -> Ways:
        for name in self.names.intersection(names):
            gone = self._marks[name] | {name}
            ways = frozenset(way - gone for way in ways)
        return ways

    def _read(self, ways: Ways, name: str, *, by: str | None = None) -> Ways:
        if name not in self.names or any(name in own for own in self._hidden):
            return ways
        with_it = frozenset(way for way in ways if name in way or f"={name}" in way)
        if not self._proves:
            if ways and not with_it and self._now is not None:
                if all(found.stmt is not self._now for found in self.missed):
                    self.missed.append(Missed(self._now, name, by))
            return ways
        # A line the file has is taken to run: a name it reads is there, also
        # where this reading found no way that binds it.
        return with_it or self._bind(ways, {name: True})

    # An expression, in the order Python evaluates it.

    def _eval(self, node: cst.CSTNode | None, ways: Ways) -> Ways:
        if node is None or not ways:
            return ways
        if isinstance(node, cst.Name):
            return self._read(ways, node.value)
        if isinstance(node, cst.Attribute):
            return self._eval(node.value, ways)
        if isinstance(node, cst.Arg):
            return self._eval(node.value, ways)
        if isinstance(node, cst.NamedExpr):
            return self._bind(self._eval(node.value, ways), self.given_by(node))
        if isinstance(node, cst.BooleanOperation):
            ways = self._eval(node.left, ways)
            goes_on = _truth(node.left)
            if goes_on is not None and isinstance(node.operator, cst.Or):
                goes_on = not goes_on
            right = self._eval(node.right, ways) if goes_on is not False else ways
            return right if goes_on else ways | right
        if isinstance(node, cst.IfExp):
            ways = self._eval(node.test, ways)
            return self._either(
                _truth(node.test), self._eval(node.body, ways), self._eval(node.orelse, ways)
            )
        if isinstance(node, cst.Comparison):
            ways = self._eval(node.left, ways)
            reached = ways
            for number, part in enumerate(node.comparisons):
                reached = self._eval(part.comparator, reached)
                ways = reached if number == 0 else ways | reached
            return ways
        if isinstance(node, cst.Lambda):
            return self._defaults(node.params, ways)
        if isinstance(node, cst.BaseComp):
            return self._comprehension(node, ways)
        for child in node.children:
            ways = self._eval(child, ways)
        if isinstance(node, cst.Call):
            if self.origins.of(node.func) in _ENDS:
                return self._throw(ways)
            if not self._proves and isinstance(node.func, cst.Name):
                for name in sorted(self._reads_of.get(node.func.value, ())):
                    self._read(ways, name, by=node.func.value)
        return ways

    def _throw(self, ways: Ways) -> Ways:
        self._thrown[-1].update(ways)
        return frozenset()

    @staticmethod
    def _either(held: bool | None, one: Ways, other: Ways) -> Ways:
        if held is None:
            return one | other
        return one if held else other

    def _defaults(self, params: cst.Parameters, ways: Ways) -> Ways:
        for param in (*params.posonly_params, *params.params, *params.kwonly_params):
            ways = self._eval(param.default, ways)
        return ways

    def _comprehension(self, node: cst.BaseComp, ways: Ways) -> Ways:
        # The first iterable is the body's own; the rest has names of its own.
        ways = self._eval(node.for_in.iter, ways)
        own: set[str] = set()
        self._hidden.append(own)
        inside, always = ways, not isinstance(node, cst.GeneratorExp)
        part: cst.CompFor | None = node.for_in
        while part is not None:
            if part is not node.for_in:
                inside = self._eval(part.iter, inside)
            own.update(_targets(part.target))
            always = always and self._goes(part.iter) is True
            for test in part.ifs:
                inside = self._eval(test.test, inside)
                always = always and _truth(test.test) is True
            part = part.inner_for_in
        if isinstance(node, cst.DictComp):
            inside = self._eval(node.value, self._eval(node.key, inside))
        elif isinstance(node, cst.BaseSimpleComp):
            inside = self._eval(node.elt, inside)
        self._hidden.pop()
        return inside if always else ways | inside

    def _goes(self, iterable: cst.BaseExpression) -> bool | None:
        """Whether a loop over `iterable` has a first item: True or False
        where it is written, else None."""
        if isinstance(iterable, (cst.List, cst.Tuple, cst.Set)):
            if any(isinstance(element, cst.Element) for element in iterable.elements):
                return True
            return None if iterable.elements else False
        if isinstance(iterable, cst.Call) and iterable.args:
            origin = self.origins.of(iterable.func)
            first = iterable.args[0]
            if origin in _SAME_ITEMS and not first.star:
                return self._goes(first.value)
            if origin == "builtins.range" and len(iterable.args) == 1:
                return _truth(first.value) if isinstance(first.value, cst.Integer) else None
        return None

    # What a line gives the names it binds.

    def _what(self, node: cst.CSTNode) -> _What:
        """What the expression `node` gives."""
        if isinstance(node, (cst.BaseNumber, cst.BaseString, cst.Comparison, cst.Lambda)):
            return _VALUE
        if isinstance(node, cst.Name):
            return _VALUE if node.value in ("None", "True", "False") else _UNKNOWN
        if isinstance(node, cst.UnaryOperation):
            return _VALUE
        if isinstance(node, cst.BinaryOperation):
            sides = [self._what(node.left), self._what(node.right)]
            return _VALUE if all(side.bare() for side in sides) else _What(False, each=_UNKNOWN)
        if isinstance(node, (cst.Tuple, cst.List, cst.Set)):
            items = [self._what(element.value) for element in node.elements]
            if any(isinstance(element, cst.StarredElement) for element in node.elements):
                return _What(
                    False,
                    each=_together(
                        [
                            item.any() if isinstance(element, cst.StarredElement) else item
                            for element, item in zip(node.elements, items)
                        ]
                    ),
                )
            return _What(False, items=tuple(items))
        if isinstance(node, cst.Dict):
            return _What(False, each=_UNKNOWN if node.elements else _VALUE)
        if isinstance(node, cst.BaseSimpleComp):
            return _What(False, each=self._what(node.elt))
        if isinstance(node, cst.DictComp):
            return _What(False, each=self._what(node.key))
        if isinstance(node, cst.IfExp):
            return _together([self._what(node.body), self._what(node.orelse)])
        if isinstance(node, cst.BooleanOperation):
            return _together([self._what(node.left), self._what(node.right)])
        if isinstance(node, cst.NamedExpr):
            return self._what(node.value)
        if isinstance(node, cst.Subscript):
            return self._what(node.value).any()
        return self._called(node) if isinstance(node, cst.Call) else _UNKNOWN

    def _called(self, node: cst.Call) -> _What:
        origin = self.origins.of(node.func) or ""
        args = [self._what(arg.value) for arg in node.args]
        plain = not any(arg.star or arg.keyword for arg in node.args)
        if origin == "builtins.range":
            return _What(False, each=_VALUE)
        if origin == "builtins.enumerate" and args and not node.args[0].star:
            return _What(False, each=_What(False, items=(_VALUE, args[0].any())))
        if origin == "builtins.zip" and plain:
            return _What(False, each=_What(False, items=tuple(arg.any() for arg in args)))
        if origin in _SAME_ITEMS and plain:
            return _What(False, each=args[0].any() if args else _VALUE)
        if origin in _VALUES:
            return _VALUE if all(arg.bare() for arg in args) else _What(False, each=_UNKNOWN)
        if self._makes(node.func) is True:
            return _NODE
        # What the library, or a method of a written value, gives back is no
        # node where it is given none.
        head = origin.partition(".")[0]
        library = head == "builtins" or head in sys.stdlib_module_names
        of_value = isinstance(node.func, cst.Attribute) and self._what(node.func.value).bare()
        if (library or of_value) and all(arg.bare() for arg in args):
            return _VALUE
        return _UNKNOWN

    def _entered(self, node: cst.CSTNode) -> _What:
        """What `with <node> as` gives."""
        if isinstance(node, cst.Call) and self.origins.of(node.func) == "contextlib.nullcontext":
            return self._what(node.args[0].value) if node.args else _VALUE
        return self._what(node)

    def _shared(self, target: cst.CSTNode, what: _What) -> dict[str, bool | None]:
        """What each name of `target` holds where `what` is given to it."""
        if isinstance(target, cst.Name):
            return {target.value: what.held}
        given: dict[str, bool | None] = {}
        if isinstance(target, (cst.Tuple, cst.List)):
            for index, element in enumerate(target.elements):
                if isinstance(element, cst.StarredElement):
                    given.update(dict.fromkeys(_targets(element.value), False))
                    continue
                starred = any(isinstance(one, cst.StarredElement) for one in target.elements)
                part = what.any() if starred else what.part(index, len(target.elements))
                given.update(self._shared(element.value, part))
        return given

    def given_by(self, node: cst.CSTNode) -> dict[str, bool | None]:
        """The names `node` binds itself, not a line in it, each with whether
        it holds a node then: None where that is not known."""
        if isinstance(node, cst.Assign):
            what, given = self._what(node.value), {}
            for target in node.targets:
                given.update(self._shared(target.target, what))
            return given
        if isinstance(node, cst.AnnAssign):
            return self._shared(node.target, self._what(node.value)) if node.value else {}
        if isinstance(node, cst.NamedExpr):
            return self._shared(node.target, self._what(node.value))
        if isinstance(node, cst.For):
            return self._shared(node.target, self._what(node.iter).any())
        if isinstance(node, cst.WithItem):
            entered = self._entered(node.item)
            return self._shared(node.asname.name, entered) if node.asname is not None else {}
        if isinstance(node, (cst.Import, cst.ImportFrom)):
            return dict.fromkeys(_imported(node), False)
        if isinstance(node, (cst.FunctionDef, cst.ClassDef, cst.TypeAlias)):
            return {node.name.value: False}
        if isinstance(node, (cst.ExceptHandler, cst.ExceptStarHandler)) and node.name is not None:
            return dict.fromkeys(_targets(node.name.name), False)
        return {}

    def gives(self, value: cst.BaseExpression) -> bool | None:
        """Whether the expression `value` gives a node, None where that is not
        known."""
        return self._what(value).held

    def matched_by(self, stmt: cst.Match, case: cst.MatchCase) -> dict[str, bool | None]:
        """The names the pattern of `case` binds, as `given_by` says them."""
        what = self._what(stmt.subject)
        inner = False if what.bare() else None
        given: dict[str, bool | None] = {name: inner for name in bound_in(case.pattern)}
        if isinstance(case.pattern, cst.MatchAs) and case.pattern.name is not None:
            given[case.pattern.name.value] = what.held
        return given

    # A statement, in the order Python runs it.

    def _may_raise(self, ways: Ways) -> None:
        for raised in self._raised:
            raised.update(ways)

    def _suite(self, suite: cst.BaseSuite, ways: Ways) -> Ways:
        if isinstance(suite, cst.SimpleStatementSuite):
            ways = self._small(suite.body, ways)
        elif isinstance(suite, cst.IndentedBlock):
            for stmt in suite.body:
                ways = self._statement(stmt, ways)
        self._ends[id(suite)] = self._ends.get(id(suite), frozenset()) | ways
        return ways

    def _statement(self, stmt: cst.BaseStatement, ways: Ways) -> Ways:
        self._before[id(stmt)] = self._before.get(id(stmt), frozenset()) | ways
        outer, self._now = self._now, stmt
        if ways:
            self._may_raise(ways)
            ways = _bounded(self._run(stmt, ways))
        self._now = outer
        self._behind[id(stmt)] = self._behind.get(id(stmt), frozenset()) | ways
        return ways

    def _run(self, stmt: cst.BaseStatement, ways: Ways) -> Ways:
        if isinstance(stmt, cst.SimpleStatementLine):
            return self._small(stmt.body, ways)
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            for decorator in stmt.decorators:
                ways = self._eval(decorator.decorator, ways)
            if isinstance(stmt, cst.FunctionDef):
                ways = self._defaults(stmt.params, ways)
                self._reads_of[stmt.name.value] = _read_in(stmt) & self.names
            else:
                for base in (*stmt.bases, *stmt.keywords):
                    ways = self._eval(base, ways)
            return self._bind(ways, self.given_by(stmt))
        if isinstance(stmt, cst.If):
            return self._if(stmt, ways)
        if isinstance(stmt, cst.With):
            return self._with(stmt, ways)
        if isinstance(stmt, (cst.For, cst.While)):
            return self._loop(stmt, ways)
        if isinstance(stmt, (cst.Try, cst.TryStar)):
            return self._try(stmt, ways)
        if isinstance(stmt, cst.Match):
            return self._match(stmt, ways)
        return ways

    def _if(self, stmt: cst.If, ways: Ways) -> Ways:
        ways = self._eval(stmt.test, ways)
        held = _truth(stmt.test)
        taken = self._suite(stmt.body, ways if held is not False else frozenset())
        other = ways if held is not True else frozenset()
        if isinstance(stmt.orelse, cst.If):
            other = self._statement(stmt.orelse, other)
        elif stmt.orelse is not None:
            other = self._suite(stmt.orelse.body, other)
        return taken | other

    def _with(self, stmt: cst.With, ways: Ways) -> Ways:
        for item in stmt.items:
            ways = self._bind(self._eval(item.item, ways), self.given_by(item))
        if not stops_errors(stmt, self.origins):
            self._thrown.append(set())
            ways = self._suite(stmt.body, ways)
            # A body that ends in a `raise`: the line below it is there for a
            # run only where the `with` stops the exception.
            return ways or frozenset(self._thrown.pop())
        self._raised.append(set(ways))
        ways = self._suite(stmt.body, ways)
        return ways | self._raised.pop()

    def _loop(self, stmt: cst.For | cst.While, ways: Ways) -> Ways:
        if isinstance(stmt, cst.For):
            ways = self._eval(stmt.iter, ways)
            goes = self._goes(stmt.iter)
        else:
            goes = _truth(stmt.test)

        def enter(ways: Ways) -> Ways:
            if isinstance(stmt, cst.For):
                return self._bind(ways, self.given_by(stmt))
            return self._eval(stmt.test, ways)

        loop = _Loop()
        self._loops.append(loop)
        # A `while` reads its test once at least.
        first = enter(ways) if goes is not False or isinstance(stmt, cst.While) else ways
        inside: Ways = first if goes is not False else frozenset()
        while True:
            ended = self._suite(stmt.body, inside) | loop.continues
            again = inside | (enter(ended) if ended else frozenset())
            if again == inside:
                break
            inside = again
        self._loops.pop()
        # The loop's end: after its last item, or at a test that fails.
        if isinstance(stmt, cst.For):
            done = ended if goes else ended | ways
        elif goes:
            done = frozenset()
        else:
            done = first | (enter(ended) if ended else frozenset())
        if stmt.orelse is not None:
            done = self._suite(stmt.orelse.body, done)
        return done | frozenset(loop.breaks)

    def _try(self, stmt: cst.Try | cst.TryStar, ways: Ways) -> Ways:
        last = stmt.finalbody
        outer = self._loops[-1] if self._loops else None
        if last is not None:
            self._raised.append(set(ways))
            if outer is not None:
                self._loops[-1] = _Loop()
        self._raised.append(set(ways))
        after = self._suite(stmt.body, ways)
        raised = frozenset(self._raised.pop())
        if stmt.orelse is not None:
            after = self._suite(stmt.orelse.body, after)
        for handler in stmt.handlers:
            name = self.given_by(handler)
            # Python deletes the handler's name, however the handler ends: it
            # is gone from its first line on, and what is in it gives none.
            gone = self._unbind(self._bind(raised, name), name)
            self._hidden.append(set(name))
            after |= self._suite(handler.body, gone)
            self._hidden.pop()
        if last is not None:
            # Also on the way out of what raised, or returned, above.
            self._may_raise(self._suite(last.body, frozenset(self._raised.pop()) | after))
            after = self._suite(last.body, after)
            if outer is not None:
                left, self._loops[-1] = self._loops[-1], outer
                outer.breaks |= self._suite(last.body, frozenset(left.breaks))
                outer.continues |= self._suite(last.body, frozenset(left.continues))
        return after

    def _match(self, stmt: cst.Match, ways: Ways) -> Ways:
        ways = self._eval(stmt.subject, ways)
        after: Ways = frozenset()
        for case, takes in self.cases(stmt):
            held = True if case.guard is None else _truth(case.guard)
            reached = ways if takes is not False else frozenset()
            matched = self._eval(case.guard, self._bind(reached, self.matched_by(stmt, case)))
            after |= self._suite(case.body, matched if held is not False else frozenset())
            falls = frozenset() if takes else ways
            ways = falls | (frozenset() if held is True else matched)
        return after | ways

    def cases(self, stmt: cst.Match) -> Iterator[tuple[cst.MatchCase, bool | None]]:
        """Each `case` of `stmt`, with whether its pattern takes whatever comes
        to it (True), or nothing (False)."""
        subject = _literal(stmt.subject)
        seen: set[str] = set()
        for case in stmt.cases:
            takes = _matches(subject, case.pattern)
            if case.guard is None:
                seen |= _singletons(case.pattern)
            if takes is None and case is stmt.cases[-1] and seen >= {"True", "False"}:
                # What is asked for `True` and for `False`, and for nothing
                # below them, is one of the two.
                takes = True
            yield case, takes

    def _small(self, body: Sequence[cst.BaseSmallStatement], ways: Ways) -> Ways:
        for small in body:
            if not ways:
                break
            self._may_raise(ways)
            ways = self._one(small, ways)
        return ways

    def _one(self, small: cst.BaseSmallStatement, ways: Ways) -> Ways:
        if isinstance(small, cst.Assign):
            ways = self._eval(small.value, ways)
            for target in small.targets:
                ways = self._reads_of_target(target.target, ways)
            ways = self._bind(ways, self.given_by(small))
        elif isinstance(small, cst.AnnAssign):
            if small.value is not None:
                ways = self._reads_of_target(small.target, self._eval(small.value, ways))
                ways = self._bind(ways, self.given_by(small))
        elif isinstance(small, cst.AugAssign):
            ways = self._eval(small.value, self._eval(small.target, ways))
            # It leaves in the name the kind of thing it held.
            for name in _targets(small.target):
                has = frozenset(way for way in ways if name in way or f"={name}" in way)
                ways = has | self._bind(ways - has, {name: True})
        elif isinstance(small, (cst.Import, cst.ImportFrom, cst.TypeAlias)):
            ways = self._bind(ways, self.given_by(small))
        elif isinstance(small, cst.Del):
            ways = self._unbind(self._eval(small.target, ways), _targets(small.target))
        elif isinstance(small, cst.Assert):
            ways = self._eval(small.test, ways)
            if _truth(small.test) is False:
                return self._throw(ways)
        elif isinstance(small, cst.Return):
            self._eval(small.value, ways)
            return frozenset()
        elif isinstance(small, cst.Raise):
            return self._throw(ways)
        elif isinstance(small, cst.Break):
            if self._loops:
                self._loops[-1].breaks.update(ways)
            return frozenset()
        elif isinstance(small, cst.Continue):
            if self._loops:
                self._loops[-1].continues.update(ways)
            return frozenset()
        elif isinstance(small, cst.Expr):
            ways = self._eval(small.value, ways)
        return ways

    def _reads_of_target(self, target: cst.CSTNode, ways: Ways) -> Ways:
        """`x.a = ` and `x[0] = ` read `x`."""
        if isinstance(target, (cst.Attribute, cst.Subscript)):
            return self._eval(target, ways)
        return ways


def _bounded(ways: Ways) -> Ways:
    """`ways`, or, past a number no body written by hand has, two that say as
    much of what every way has and of what one has."""
    if len(ways) <= 2048:
        return ways
    return frozenset({frozenset.intersection(*ways), frozenset.union(*ways)})


def _read_in(fn: cst.FunctionDef) -> set[str]:
    """The names function `fn` reads that it does not bind itself."""
    read: set[str] = set()

    class _Names(cst.CSTVisitor):
        def visit_Attribute(self, node: cst.Attribute) -> bool:
            node.value.visit(self)
            return False

        def visit_Arg(self, node: cst.Arg) -> bool:
            node.value.visit(self)
            return False

        def visit_Name(self, node: cst.Name) -> None:
            read.add(node.value)

    fn.body.visit(_Names())
    return read - locals_of(fn)


def stops_errors(stmt: cst.With, origins: Origins) -> bool:
    """Whether a `with` goes on from a body that raised: `contextlib.suppress`,
    by the name the file imports it by."""
    return any(
        isinstance(item.item, cst.Call) and origins.of(item.item.func) == "contextlib.suppress"
        for item in stmt.items
    )


@dataclasses.dataclass(frozen=True)
class Doubt:
    """Why a name may not be bound at a place. `kind` is one of:

    - `block`: it is made in the `word` block at `node`, which may not run;
    - `stops`: in the `word` block at `node`, which may end before it;
    - `target`: it is the target of the `for` at `node`;
    - `line`: in a part of the line `node` that may not run;
    - `ways`: at more than one place in the `word` block at `node`;
    - `blocks`: in more than one such block, the last at `node`;
    - `later`: further down in the loop the place is in;
    - `lost`: it is there, and the `word` block at `node` may delete it or
      give it a value;
    - `again`: it held a node, and the line or the `word` block at `node` puts
      something in it that may be none."""

    kind: str
    word: str
    node: cst.CSTNode

    def said(self, did: str, name: str, line: int | None) -> str:
        """What a person reads: `did` ("Connected"), then what is in doubt, in
        the first 65 characters an editor's one line shows, then what comes of
        it. `line` is where `node` is."""
        a = "an" if self.word[:1] in "aeiou" else "a"
        in_brackets = f" (line {line})" if line is not None else ""
        at = f" at line {line}" if line is not None else ""
        of_line = f"line {line}" if line is not None else "a line"
        user = of_line if self.word == "line" else f"the '{self.word}' block{in_brackets}"
        but, then = {
            "block": (
                f"'{name}' is made inside {a} '{self.word}' block{in_brackets}",
                "If that block does not run, this line fails",
            ),
            "stops": (
                f"'{name}' is made inside {a} '{self.word}' block{in_brackets}",
                "If that block stops before it, this line fails",
            ),
            "target": (
                f"'{name}' is made by a 'for' loop{in_brackets}",
                "If that loop goes over nothing, this line fails",
            ),
            "line": (
                f"'{name}' is made in a part of {of_line} that may not run",
                "If it does not run, this line fails",
            ),
            "ways": (
                f"'{name}' may be missing below the '{self.word}' block{in_brackets}",
                "Where that block does not make it, this line fails",
            ),
            "blocks": (
                f"'{name}' is made only in blocks that may not run",
                f"The last is{at or ' above'}. If none of them runs, this line fails",
            ),
            "later": (
                f"'{name}' is made further down in the same loop",
                "On the first turn of that loop, this line fails",
            ),
            "lost": (
                f"'{name}' may be gone below the '{self.word}' block{in_brackets}",
                "If that block deletes it or gives it another value, this line fails",
            ),
            "again": (
                f"{user} uses '{name}' again",
                f"If it puts no node in '{name}', this line fails",
            ),
        }[self.kind]
        return f"{did}, but {but}. {then}."


@dataclasses.dataclass(frozen=True)
class _Step:
    """A block on the way down to what binds a name: `entry` is `sure`, `may`
    (it may not run) or `stops` (it may end before its last line)."""

    entry: str
    word: str
    node: cst.CSTNode


#: What binds a name: the blocks it is in, and what it is itself.
_Site = tuple[tuple[_Step, ...], str, cst.CSTNode]


def word_of(stmt: cst.CSTNode) -> str:
    """The word a person reads for a block."""
    for kind, word in (
        (cst.If, "if"),
        (cst.For, "for"),
        (cst.While, "while"),
        (cst.With, "with"),
        ((cst.Try, cst.TryStar), "try"),
        (cst.Match, "match"),
    ):
        if isinstance(stmt, kind):
            return word
    return "line"


class _Sites:
    """What binds `name` in a statement, not counting a written value where
    the name is to be a node."""

    def __init__(self, reading: Reading, name: str) -> None:
        self._reading = reading
        self._name = name

    def of(self, stmt: cst.CSTNode, path: tuple[_Step, ...] = ()) -> Iterator[_Site]:
        if isinstance(stmt, cst.If):
            yield from self._if(stmt, path, "if", True)
        elif isinstance(stmt, (cst.For, cst.While)):
            if isinstance(stmt, cst.For):
                goes = self._reading._goes(stmt.iter)
                if self._may_hold(self._reading.given_by(stmt)):
                    yield path, "target", stmt
            else:
                goes = _truth(stmt.test)
                yield from self._line(stmt.test, stmt, path)
            entry = "may" if not goes else "stops" if _leaves_early(stmt.body) else "sure"
            yield from self._suite(stmt.body, path, _Step(entry, word_of(stmt), stmt))
            if stmt.orelse is not None:
                yield from self._suite(stmt.orelse.body, path, _Step("may", "else", stmt.orelse))
        elif isinstance(stmt, cst.With):
            for item in stmt.items:
                if self._may_hold(self._reading.given_by(item)):
                    yield path, "line", stmt
            entry = "stops" if stops_errors(stmt, self._reading.origins) else "sure"
            yield from self._suite(stmt.body, path, _Step(entry, "with", stmt))
        elif isinstance(stmt, (cst.Try, cst.TryStar)):
            entry = "stops" if stmt.handlers else "sure"
            yield from self._suite(stmt.body, path, _Step(entry, "try", stmt))
            for handler in stmt.handlers:
                yield from self._suite(handler.body, path, _Step("may", "except", handler))
            if stmt.orelse is not None:
                yield from self._suite(stmt.orelse.body, path, _Step("may", "else", stmt.orelse))
            if stmt.finalbody is not None:
                step = _Step("sure", "finally", stmt.finalbody)
                yield from self._suite(stmt.finalbody.body, path, step)
        elif isinstance(stmt, cst.Match):
            first = True
            for case, takes in self._reading.cases(stmt):
                if takes is False:
                    continue
                entry = "sure" if first and takes and case.guard is None else "may"
                step, first = _Step(entry, "case", case), False
                if self._may_hold(self._reading.matched_by(stmt, case)):
                    yield (*path, step), "line", case
                yield from self._suite(case.body, path, step)
        else:
            yield from self._line(stmt, stmt, path)

    def _if(
        self, stmt: cst.If, path: tuple[_Step, ...], word: str, reached: bool
    ) -> Iterator[_Site]:
        """`reached` is whether every way through the whole `if` comes to
        this test of it."""
        held = _truth(stmt.test)
        tested = path if reached else (*path, _Step("may", word, stmt))
        yield from self._line(stmt.test, stmt, tested)
        entry = "sure" if reached and held is True else "may"
        yield from self._suite(stmt.body, path, _Step(entry, word, stmt))
        reached = reached and held is False
        if isinstance(stmt.orelse, cst.If):
            yield from self._if(stmt.orelse, path, "elif", reached)
        elif stmt.orelse is not None:
            step = _Step("sure" if reached else "may", "else", stmt.orelse)
            yield from self._suite(stmt.orelse.body, path, step)

    def _suite(self, suite: cst.BaseSuite, path: tuple[_Step, ...], step: _Step) -> Iterator[_Site]:
        if isinstance(suite, cst.IndentedBlock):
            for stmt in suite.body:
                yield from self.of(stmt, (*path, step))
        else:
            yield from self._line(suite, step.node, (*path, step))

    def _line(self, node: cst.CSTNode, at: cst.CSTNode, path: tuple[_Step, ...]) -> Iterator[_Site]:
        if self._name in bound_in(node) and any(
            self._may_hold(self._reading.given_by(giver)) for giver in givers(node)
        ):
            yield path, "line", at

    def _may_hold(self, given: Mapping[str, bool | None]) -> bool:
        """Whether the name is of `given`, and not only a value there where it
        is to hold a node."""
        if self._name not in given:
            return False
        return self._name not in self._reading.to_hold or given[self._name] is not False


def _leaves_early(node: cst.CSTNode) -> bool:
    """Whether a turn of a loop may end above the last line of its body `node`."""
    return isinstance(node, (cst.Break, cst.Continue)) or (
        not isinstance(node, (cst.FunctionDef, cst.ClassDef))
        and any(_leaves_early(child) for child in node.children)
    )


def givers(node: cst.CSTNode) -> Iterator[cst.CSTNode]:
    """`node` and what is in it, not in a function, a class or a lambda."""
    yield node
    if not isinstance(node, (cst.FunctionDef, cst.ClassDef, cst.Lambda)):
        for child in node.children:
            yield from givers(child)


def doubt_at(reading: Reading, block: cst.IndentedBlock, index: int) -> Doubt:
    """Why the one name of `reading` may not be bound before statement `index`
    of `block`, where it is possible and not sure."""
    (name,) = reading.names
    ways = reading.at(block, index)
    if reading.bound(ways):
        line = reading.used_again(ways) or reading.body
        return Doubt("again", word_of(line), line)
    sites_of = _Sites(reading, name)
    sites: list[tuple[cst.CSTNode, _Site]] = []
    lost: cst.CSTNode | None = None
    for stmt in _above(reading.body, block, index):
        behind = reading.behind(stmt)
        if reading.sure(behind):
            sites, lost = [], None
            continue
        if reading.sure(reading.before(stmt)):
            lost = stmt
        if not reading.possible(behind):
            sites, lost = [], None
        sites.extend((stmt, site) for site in sites_of.of(stmt))
    if lost is None and not sites:
        return Doubt("later", "", reading.body)
    if lost is not None or all(stmt is sites[-1][0] for stmt, _site in sites):
        # A block that runs to its end says nothing: what is in it does.
        inner = _whole_block(lost or sites[-1][0], reading.origins)
        if inner is not None and not reading.sure(reading.at(inner, len(inner.body))):
            return doubt_at(reading, inner, len(inner.body))
    if lost is not None:
        return Doubt("lost", word_of(lost), lost)
    top, (path, leaf, node) = sites[-1]
    if len(sites) > 1:
        if all(stmt is top for stmt, _site in sites):
            return Doubt("ways", word_of(top), top)
        return Doubt("blocks", word_of(top), top)
    for step in path:
        if step.entry == "may":
            return Doubt("block", step.word, step.node)
    for step in path:
        if step.entry == "stops":
            return Doubt("stops", step.word, step.node)
    return Doubt("target" if leaf == "target" else "line", word_of(node), node)


def _whole_block(stmt: cst.CSTNode, origins: Origins) -> cst.IndentedBlock | None:
    """The block of `stmt` a run comes through to the end wherever it goes on
    below `stmt`: a `with`'s, a `try`'s that has no handler, an `if True`'s."""
    whole = (
        (isinstance(stmt, cst.With) and not stops_errors(stmt, origins))
        or (isinstance(stmt, (cst.Try, cst.TryStar)) and not stmt.handlers)
        or (isinstance(stmt, cst.If) and _truth(stmt.test) is True)
    )
    suite = getattr(stmt, "body", None) if whole else None
    return suite if isinstance(suite, cst.IndentedBlock) else None


def _above(
    body: cst.IndentedBlock, block: cst.IndentedBlock, index: int
) -> Iterator[cst.BaseStatement]:
    """The statements that run whole before statement `index` of `block`: those
    above it there, and above the statement `block` is in, block by block."""
    if body is block:
        yield from body.body[:index]
        return
    for stmt in body.body:
        for inner in _blocks(stmt):
            if inner is block or any(deeper is block for deeper in _blocks(inner)):
                yield from _above(inner, block, index)
                return
        yield stmt


def _blocks(node: cst.CSTNode) -> Iterator[cst.IndentedBlock]:
    for child in node.children:
        if isinstance(child, cst.IndentedBlock):
            yield child
        yield from _blocks(child)


def place_of(body: cst.IndentedBlock, stmt: cst.CSTNode) -> tuple[cst.IndentedBlock, int] | None:
    """The block of `body`, itself included, that holds `stmt`, and where."""
    for block in (body, *_blocks(body)):
        for index, own in enumerate(block.body):
            if own is stmt:
                return block, index
    return None


def surely_runs(reading: Reading, stmt: cst.CSTNode) -> bool:
    """Whether every run through the body comes to `stmt`, as far as it is
    written: it is in no block that may not run, or may stop before it, and
    below nothing that may end the body."""

    class _Exits(cst.CSTVisitor):
        found = False

        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            return False

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            return False

        def visit_Return(self, node: cst.Return) -> None:
            self.found = True

        def visit_Raise(self, node: cst.Raise) -> None:
            self.found = True

    def comes_to(block: cst.IndentedBlock) -> bool:
        for own in block.body:
            if own is stmt:
                return True
            if isinstance(own, cst.With) and any(inner is stmt for inner in _statements(own)):
                return (
                    isinstance(own.body, cst.IndentedBlock)
                    and not stops_errors(own, reading.origins)
                    and comes_to(own.body)
                )
            exits = _Exits()
            own.visit(exits)
            if exits.found:
                return False
        return False

    return comes_to(reading.body)


def _statements(node: cst.CSTNode) -> Iterator[cst.CSTNode]:
    for block in _blocks(node):
        yield from block.body
