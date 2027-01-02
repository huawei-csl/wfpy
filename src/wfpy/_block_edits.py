"""What an edit of a node in a Python `if` or `for` asks of a workflow's body.

The body runs once, when the network is built, so a node may be made in a part
that does not run, by a line that runs several times, or under a name that
another part gives to another node. An edit of such a node has to know which
line made it, and which lines use that very node:

- `Reach` reads a body as Python runs it (`_sure_names.Reading`) and keeps, for
  each line that reads a name, the statements that may have given it the value
  it reads there.
- `Body` takes lines out of a body and puts lines in it, and says what each
  block and statement of it has become, so that two readings can be compared:
  one before the edit and one after it.
- `statements_in` says where each statement is, and `suite_of_part` which block
  a part is that `_python_blocks` names.
- `Copy` is one of several nodes that got one name, as a drawing names it.
"""

from __future__ import annotations

import dataclasses
from collections import Counter
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any, NamedTuple

import libcst as cst

from wfpy._node_names import number_copies
from wfpy._sure_names import Origins, Reading, bound_in, deleted_in

if TYPE_CHECKING:
    from wfpy._python_blocks import Block, Part

_Ways = frozenset[frozenset[str]]

#: What holds the blocks of a body, and what is between it and them.
_AROUND = (
    cst.If,
    cst.Else,
    cst.For,
    cst.While,
    cst.With,
    cst.Try,
    cst.TryStar,
    cst.ExceptHandler,
    cst.ExceptStarHandler,
    cst.Finally,
    cst.Match,
    cst.MatchCase,
    cst.IndentedBlock,
)


class _Given(dict[str, bool | None]):
    """The names a statement gives, with the statement."""

    by: cst.CSTNode


@dataclasses.dataclass(frozen=True)
class Use:
    """The line `stmt` reads `name`; `by` is the function of the body it calls
    that reads it, where it is not the line itself. `givers` are the statements
    whose value it may read there, each by its `id()`: 0 for a parameter of the
    workflow, None where a way comes to the line on which nothing gave one."""

    stmt: cst.BaseStatement
    name: str
    by: str | None
    givers: frozenset[int | None]


class Reach(Reading):
    """A reading of a body that keeps which statement gave each of `names` the
    value a line reads (`uses`)."""

    def __init__(
        self,
        body: cst.IndentedBlock,
        names: Sequence[str],
        params: Sequence[str],
        origins: Origins,
    ) -> None:
        self._found: dict[tuple[int, str, str | None], tuple[cst.BaseStatement, set[Any]]] = {}
        super().__init__(body, names, params, origins, proves=False)

    @property
    def uses(self) -> list[Use]:
        return [
            Use(stmt, name, by, frozenset(givers))
            for (_ident, name, by), (stmt, givers) in self._found.items()
        ]

    def without(self, use: Use, among: Sequence[str]) -> set[frozenset[str]]:
        """The ways that come to the line of `use` with nothing in the name it
        reads, each by those of the names `among` that it has."""
        return {
            frozenset(name for name in among if self._of(way, name))
            for way in self.before(use.stmt)
            if not self._of(way, use.name)
        }

    def given(self, stmt: cst.BaseStatement, name: str, been: str) -> set[bool]:
        """Whether `name` has something at `stmt`, on each way there on which
        `been` has something."""
        return {bool(self._of(way, name)) for way in self.before(stmt) if self._of(way, been)}

    def _of(self, way: frozenset[str], name: str) -> list[str]:
        return [mark for mark in way if mark == name or mark.startswith(f"{name}@")]

    def given_by(self, node: cst.CSTNode) -> dict[str, bool | None]:
        given = _Given(super().given_by(node))
        given.by = node
        return given

    def matched_by(self, stmt: cst.Match, case: cst.MatchCase) -> dict[str, bool | None]:
        given = _Given(super().matched_by(stmt, case))
        given.by = case
        return given

    def _bind(self, ways: _Ways, given: Mapping[str, bool | None]) -> _Ways:
        by = given.by if isinstance(given, _Given) else self._now
        for name in given:
            if name in self.names and not any(name in own for own in self._hidden):
                mark = f"{name}@{id(by)}"
                ways = frozenset(way.difference(self._of(way, name)) | {mark} for way in ways)
        return ways

    def _unbind(self, ways: _Ways, names: Any) -> _Ways:
        for name in self.names.intersection(names):
            ways = frozenset(way.difference(self._of(way, name)) for way in ways)
        return ways

    def _read(self, ways: _Ways, name: str, *, by: str | None = None) -> _Ways:
        if name not in self.names or any(name in own for own in self._hidden) or not ways:
            return ways
        assert self._now is not None  # every line is read as a statement
        _stmt, givers = self._found.setdefault((id(self._now), name, by), (self._now, set()))
        for way in ways:
            marks = self._of(way, name)
            givers.update(int(mark.partition("@")[2] or 0) for mark in marks)
            if not marks:
                givers.add(None)
        return ways


class _Changes(cst.CSTTransformer):
    """A body with other lines in place of some of its own. Every node stays
    the node it was, but those around a change, which `became` has."""

    def __init__(self, fn: cst.FunctionDef, changes: Mapping[int, Any]) -> None:
        super().__init__()
        self._fn = fn
        self._changes = changes
        self._changed = [False]
        self.became: dict[int, tuple[cst.CSTNode, cst.CSTNode]] = {}

    def on_visit(self, node: cst.CSTNode) -> bool:
        self._changed.append(False)
        return node is self._fn or (isinstance(node, _AROUND) and id(node) not in self._changes)

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        changed = self._changed.pop()
        new: Any = original_node
        if id(original_node) in self._changes:
            new, changed = self._changes[id(original_node)], True
        elif changed:
            new = updated_node
            if isinstance(new, cst.IndentedBlock) and not new.body:
                new = new.with_changes(body=[cst.SimpleStatementLine([cst.Pass()])])
        if changed:
            self._changed[-1] = True
            if isinstance(new, cst.CSTNode):
                self.became[id(original_node)] = (original_node, new)
        return new


class Body:
    """A workflow's `def` under an edit: `fn` is it as it stands, and the
    blocks and statements of the one it began with are found in it by `now`."""

    def __init__(self, fn: cst.FunctionDef) -> None:
        self.fn = fn
        self._became: dict[int, tuple[cst.CSTNode, cst.CSTNode]] = {}

    def copy(self) -> Body:
        other = Body(self.fn)
        other._became = dict(self._became)
        return other

    def now(self, node: Any) -> Any:
        """What `node`, a block or a statement, is in `fn`."""
        while id(node) in self._became:
            node = self._became[id(node)][1]
        return node

    def now_id(self, ident: int | None) -> int | None:
        """`now`, of a giver of a `Use`."""
        while ident in self._became:
            ident = id(self._became[ident][1])
        return ident

    def change(self, changes: Mapping[int, Any]) -> None:
        """Put for each node, by its `id()`, what `changes` has for it: another
        node, several (`FlattenSentinel`) or none (`RemovalSentinel`). A block
        left with nothing in it has a `pass`."""
        transformer = _Changes(self.fn, changes)
        fn = self.fn.visit(transformer)
        assert isinstance(fn, cst.FunctionDef)
        self._became.update(transformer.became)
        self.fn = fn

    def put(self, block: cst.IndentedBlock, index: int, stmt: cst.BaseStatement) -> None:
        """`stmt` at `index` of `block`, a block of `fn`, in place of its `pass`
        where it has nothing else: the comments of that one are the caller's to
        give it (`comments_of_pass`)."""
        lines = [] if is_placeholder(block) else list(block.body)
        index = min(index, len(lines))
        self.change({id(block): block.with_changes(body=[*lines[:index], stmt, *lines[index:]])})


def is_placeholder(block: cst.IndentedBlock) -> bool:
    """Whether `block` holds a `pass` and nothing else."""
    if len(block.body) != 1 or not isinstance(block.body[0], cst.SimpleStatementLine):
        return False
    return all(isinstance(small, cst.Pass) for small in block.body[0].body)


def comments_of_pass(block: cst.IndentedBlock) -> list[cst.EmptyLine]:
    """The comments of the `pass` that `block` holds alone, for the first line
    that takes its place: none for any other block."""
    return comments_of(block.body[0]) if is_placeholder(block) else []


def comments_of(stmt: cst.BaseStatement) -> list[cst.EmptyLine]:
    """The comments above the line `stmt` and at its end, each on a line of its
    own."""
    line = cst.ensure_type(stmt, cst.SimpleStatementLine)
    above, own = list(line.leading_lines), line.trailing_whitespace.comment
    if own is None and not any(one.comment for one in above):
        return []
    return [*above, *([cst.EmptyLine(comment=own)] if own is not None else [])]


@dataclasses.dataclass(frozen=True)
class At:
    """Where a statement is: `path` has each block that holds it, the body
    itself first, with the statement of that block that it is or is in.
    `holders` has what each block but the first is the body of (an `elif`, an
    `else`), and `loops` the loops that make it again on each turn."""

    path: tuple[tuple[cst.IndentedBlock, cst.BaseStatement], ...]
    holders: tuple[cst.CSTNode, ...]

    @property
    def stmt(self) -> cst.BaseStatement:
        return self.path[-1][1]

    @property
    def block(self) -> cst.IndentedBlock:
        return self.path[-1][0]

    @property
    def loops(self) -> list[cst.CSTNode]:
        return [holder for holder in self.holders if isinstance(holder, (cst.For, cst.While))]

    def within(self, block: cst.IndentedBlock) -> cst.BaseStatement | None:
        """The statement of `block` that this one is or is in, None where it is
        in no statement of it."""
        return next((stmt for own, stmt in self.path if own is block), None)


def statements_in(
    block: cst.IndentedBlock,
    path: tuple[tuple[cst.IndentedBlock, cst.BaseStatement], ...] = (),
    holders: tuple[cst.CSTNode, ...] = (),
) -> Iterator[At]:
    """Every statement of `block` and of the blocks in it, in the order of the
    source; not those of a function or a class it defines, nor what is written
    on the line of a header."""
    for stmt in block.body:
        here = (*path, (block, stmt))
        yield At(here, holders)
        for holder, inner in _suites(stmt):
            if isinstance(inner, cst.IndentedBlock):
                yield from statements_in(inner, here, (*holders, holder))


def _suites(stmt: cst.CSTNode) -> Iterator[tuple[cst.CSTNode, cst.BaseSuite]]:
    """The blocks right in a statement, each with the statement, the `elif` or
    the `else` that holds it."""
    if not isinstance(stmt, _AROUND) or isinstance(stmt, cst.IndentedBlock):
        return
    if isinstance(stmt, cst.Match):
        for case in stmt.cases:
            yield case, case.body
        return
    yield stmt, stmt.body
    for handler in getattr(stmt, "handlers", ()):
        yield handler, handler.body
    for last in (getattr(stmt, "orelse", None), getattr(stmt, "finalbody", None)):
        if last is not None:
            yield from _suites(last)


def beside(body: cst.IndentedBlock, suite: cst.IndentedBlock) -> list[cst.IndentedBlock]:
    """The blocks of `body` that do not run where `suite`, a block of it, does:
    the other arms of each `if` it is in."""
    path = next((at.path for at in statements_in(body) if at.block is suite), ())
    others: list[cst.IndentedBlock] = []
    for (_block, stmt), (inner, _stmt) in zip(path, path[1:]):
        if isinstance(stmt, cst.If):
            arms = [arm for _holder, arm in _suites(stmt)]
            others += [
                arm for arm in arms if isinstance(arm, cst.IndentedBlock) and arm is not inner
            ]
    return others


def jumps(stmt: cst.BaseStatement) -> bool:
    """Whether a line ends the block it is in, or the whole body."""
    return isinstance(stmt, cst.SimpleStatementLine) and any(
        isinstance(small, (cst.Return, cst.Raise, cst.Break, cst.Continue)) for small in stmt.body
    )


@dataclasses.dataclass(frozen=True)
class Join:
    """A connection that the line at `at`, the one of place `order` in its body,
    makes each time it runs."""

    at: At
    order: int
    source: cst.BaseExpression
    target: cst.BaseExpression

    @property
    def small(self) -> cst.BaseSmallStatement:
        """The statement of its line that makes it."""
        statements = cst.ensure_type(self.at.stmt, cst.SimpleStatementLine).body
        return next(small for small in statements if _holds(small, self.target))

    def runs_whenever(self, other: Join, ended: Sequence[int]) -> bool:
        """Whether every run that makes `other` makes this one: its line is in
        that one's block or in one around it, and above it, or below it with
        none of the lines `ended`, which end a block, between the two."""
        return any(self.at.block is block for block, _stmt in other.at.path) and not any(
            other.order < at < self.order for at in ended
        )


class Twice(NamedTuple):
    """Two connections into one port, in the order a run makes them, and how a
    message calls the port and the two sources. One line that a loop runs twice
    may be both."""

    first: Join
    other: Join
    port: str
    sources: tuple[str, str]

    @property
    def key(self) -> tuple[int, int]:
        return id(self.first.target), id(self.other.target)


class Meeting(NamedTuple):
    """How two connections into ports that are written alike go together."""

    #: The one that is there, and the two in the order of their lines.
    there: Join
    first: Join
    other: Join
    #: Whether every run that makes the new one makes both, into one port.
    always: bool
    #: Whether a run that makes the first comes to the line of the other with
    #: the port it joined, if it builds the block that line is in.
    kept: bool


_MARK = "joined_above"


def ways_without(
    edit: Body,
    uses: Sequence[Use],
    blocks: Sequence[cst.IndentedBlock],
    reading: Callable[[cst.FunctionDef, list[str]], Reach],
) -> list[set[frozenset[str]]]:
    """For each of `uses`, which ways come to its line in the body of `edit` with
    nothing in the name it reads, a way being which of `blocks` it was in. A name
    given at the top of each says it."""
    marked, marks = edit.copy(), []
    for i, block in enumerate(blocks):
        marks.append(f"been_in_{i}")
        name = cst.AssignTarget(cst.Name(marks[-1]))
        line = cst.SimpleStatementLine([cst.Assign([name], cst.Integer("1"))])
        marked.put(marked.now(block), 0, line)
    names = {use.name for use in uses}
    read = reading(marked.fn, [*names, *marks])
    return [
        read.without(dataclasses.replace(use, stmt=marked.now(use.stmt)), marks) for use in uses
    ]


def given_through(
    edit: Body,
    name: str,
    arms: Sequence[cst.CSTNode],
    reading: Callable[[cst.FunctionDef, list[str]], Reach],
) -> Callable[[cst.BaseStatement], set[bool]]:
    """Of a statement of the body of `edit`, whether `name` has something there,
    on each way through one of `arms` of an `if`: each the statement that holds
    the arm, an `elif` or an `else`. Another name, given at the top of each, says
    that a way was in it."""
    marked, been = edit.copy(), "been_there"
    mark = cst.SimpleStatementLine(
        [cst.Assign([cst.AssignTarget(cst.Name(been))], cst.Integer("1"))]
    )
    for arm in arms:
        holder = marked.now(arm)
        lines = list(holder.body.body)
        if isinstance(holder.body, cst.SimpleStatementSuite):
            lines = [cst.SimpleStatementLine(lines)]
        marked.change({id(holder): holder.with_changes(body=cst.IndentedBlock([mark, *lines]))})
    read = reading(marked.fn, [name, been])
    return lambda stmt: read.given(marked.now(stmt), name, been)


def leaves(suite: cst.BaseSuite) -> bool:
    """Whether a run may go out of the block `suite` otherwise than by its last
    line: it ends the body, or the turn of a loop that the block is in."""

    def found(node: cst.CSTNode, looping: bool) -> bool:
        if isinstance(node, (cst.FunctionDef, cst.ClassDef, cst.Lambda)):
            return False
        if isinstance(node, (cst.Return, cst.Raise)):
            return True
        if isinstance(node, (cst.Break, cst.Continue)):
            return not looping
        inner = looping or isinstance(node, (cst.For, cst.While))
        return any(found(child, inner) for child in node.children)

    return found(suite, False)


def changed_in(suite: cst.BaseSuite, lists: Collection[str]) -> set[str]:
    """The names whose value a line of `suite` may change, and that no line of it
    gives another value: `made.append(a)`, `made[0] = a`, and, of `lists` alone,
    `made += [a]` and `fill(made)`."""
    names, given, grown = set[str](), set[str](), set[str]()

    def add(node: cst.BaseExpression) -> None:
        while isinstance(node, (cst.Attribute, cst.Subscript)):
            node = node.value
        if isinstance(node, cst.Name):
            names.add(node.value)

    class _Changed(cst.CSTVisitor):
        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            return False

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            return False

        def visit_Expr(self, node: cst.Expr) -> None:
            if isinstance(node.value, cst.Call):
                if isinstance(node.value.func, cst.Attribute):
                    add(node.value.func.value)
                for arg in node.value.args:
                    if isinstance(arg.value, cst.Name) and arg.value.value in lists:
                        add(arg.value)

        def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
            if isinstance(node.target, cst.Name):
                given.add(node.target.value)
            else:
                add(node.target)

        def visit_AugAssign(self, node: cst.AugAssign) -> None:
            if isinstance(node.target, cst.Name):
                grown.update({node.target.value}.intersection(lists))
            else:
                add(node.target)

    suite.visit(_Changed())
    return (names - bound_in(suite)) | (grown - given)


def meeting(
    fn: cst.FunctionDef,
    there: Join,
    new: Join,
    names: Collection[str],
    reach: Callable[[cst.FunctionDef, list[str]], list[Use]],
) -> Meeting | None:
    """How the connection `there` and the line `new` go together in the runs of
    workflow `fn`, None where no run makes both into one port. `names` are those
    the port is written by: a line that gives one of them another node makes it
    another port.

    It is read from the ways through a body in which a name is set below the
    first of the two, and set back where the port is another one: what may have
    given the name at the other line says it. What stands on one line, with a
    `;` between, is read as on lines of its own."""
    body = cst.ensure_type(fn.body.visit(_OneEach()), cst.IndentedBlock)
    every = [at.stmt for at in statements_in(body)]
    places = {
        id(small): i
        for i, stmt in enumerate(every)
        if isinstance(stmt, cst.SimpleStatementLine)
        for small in stmt.body
    }
    at = {id(join): places[id(join.small)] for join in (there, new)}
    first, other = sorted((there, new), key=lambda join: at[id(join)])
    start, end = at[id(first)], at[id(other)]
    above: dict[int, list[cst.SimpleStatementLine]] = {}
    below: dict[int, list[cst.SimpleStatementLine]] = {}
    lost: list[cst.SimpleStatementLine] = []

    def line(value: str) -> cst.SimpleStatementLine:
        small: cst.BaseSmallStatement = cst.Expr(cst.Name(_MARK))
        if value:
            small = cst.Assign([cst.AssignTarget(cst.Name(_MARK))], cst.Integer(value))
        return cst.SimpleStatementLine([small])

    joined, here = line("1"), line("")
    above[id(body.body[0])] = [line("0")]
    below[id(every[start])] = [joined]
    for i, stmt in enumerate(every):
        between = [line("")] if start < i < end else []
        if i == end:
            above.setdefault(id(stmt), []).append(here)
        elif jumps(stmt):
            above.setdefault(id(stmt), []).extend(between)
            lost += between
        elif not given_by_line(stmt).isdisjoint(names):
            where, place = below, stmt
            if isinstance(stmt, (cst.For, cst.With)) and isinstance(stmt.body, cst.IndentedBlock):
                where, place = above, stmt.body.body[0]
            elif not isinstance(stmt, cst.SimpleStatementLine):
                where = above
            where.setdefault(id(place), []).extend([*between, line("0")])
            lost += between
    marked = fn.with_changes(body=body.visit(_Beside(above, below)))
    givers = {id(use.stmt): use.givers for use in reach(marked, [_MARK])}
    by = id(joined.body[0])
    if by not in (found := givers.get(id(here), frozenset())):
        return None
    kept = not any(by in givers.get(id(probe), ()) for probe in lost)
    if first is there:
        always = found == {by}
    else:
        always = kept and any(there.at.block is block for block, _stmt in new.at.path)
    return Meeting(there, first, other, always, kept)


def given_by_line(stmt: cst.BaseStatement) -> set[str]:
    """The names a statement gives something or deletes: for one with blocks,
    its first line alone."""
    if isinstance(stmt, cst.SimpleStatementLine):
        return bound_in(stmt) | deleted_in(stmt)
    if isinstance(stmt, cst.For):
        return bound_in(stmt.with_changes(body=cst.SimpleStatementSuite([cst.Pass()]), orelse=None))
    if isinstance(stmt, cst.With):
        return bound_in(stmt.with_changes(body=cst.SimpleStatementSuite([cst.Pass()])))
    if isinstance(stmt, (cst.If, cst.While)):
        return bound_in(stmt.test)
    return set()


def _holds(node: cst.CSTNode, part: cst.CSTNode) -> bool:
    return node is part or any(_holds(child, part) for child in node.children)


class _OneEach(cst.CSTTransformer):
    """A body where each simple statement has a line of its own."""

    def on_visit(self, node: cst.CSTNode) -> bool:
        return isinstance(node, _AROUND)

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        if not isinstance(updated_node, cst.SimpleStatementLine) or len(updated_node.body) < 2:
            return updated_node
        return cst.FlattenSentinel([cst.SimpleStatementLine([one]) for one in updated_node.body])


class _Beside(cst.CSTTransformer):
    """A body with more lines `above` and `below` some of its statements, each
    by its `id()`."""

    def __init__(
        self,
        above: Mapping[int, list[cst.SimpleStatementLine]],
        below: Mapping[int, list[cst.SimpleStatementLine]],
    ) -> None:
        super().__init__()
        self._above, self._below = above, below

    def on_visit(self, node: cst.CSTNode) -> bool:
        return isinstance(node, _AROUND)

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        above, below = (by.get(id(original_node), ()) for by in (self._above, self._below))
        if not above and not below:
            return updated_node
        return cst.FlattenSentinel([*above, updated_node, *below])


def suite_of_part(stmt: cst.If | cst.For, block: Block, part: Part) -> cst.BaseSuite:
    """The block that `part` of `block` is, where `stmt` is the statement of
    `block` in libcst's tree."""
    place = block.parts.index(part)
    if part.kind != "else":
        return arm_of(stmt, place).body
    last = arm_of(stmt, place - 1).orelse
    assert isinstance(last, cst.Else)
    return last.body


def arm_of(stmt: cst.If | cst.For, place: int) -> cst.If | cst.For:
    """`stmt`, or the `elif` of it at `place` (1 for the first)."""
    for _ in range(place):
        inner = stmt.orelse
        assert isinstance(inner, cst.If)
        stmt = inner
    return stmt


def reads_still(node: cst.CSTNode, name: str) -> bool:
    """Whether a line reads `name` somewhere: it is not only written there."""

    class _Reads(cst.CSTVisitor):
        found = False

        def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:
            return not isinstance(node.target, cst.Name)

        def visit_Attribute(self, node: cst.Attribute) -> bool:
            node.value.visit(self)
            return False

        def visit_Arg(self, node: cst.Arg) -> bool:
            node.value.visit(self)
            return False

        def visit_Name(self, node: cst.Name) -> None:
            self.found = self.found or node.value == name

    reads = _Reads()
    node.visit(reads)
    return reads.found


@dataclasses.dataclass(frozen=True)
class Made:
    """The statement `small`, at the place `at` and the line `line`, that gives
    a node the name `name`. `copies`: the request said the line, and a loop
    makes one more node by it on each turn."""

    at: At
    small: cst.Assign | cst.AnnAssign
    name: str
    line: int | None
    copies: bool = False


def first_unlike(edit: Body, before: Sequence[Use], after: Sequence[Use]) -> tuple[Use, Use] | None:
    """The first line of `before`, a reading of the body `edit` began with, that
    reads another thing by a name in `after`, one of the body as it is now, or
    may find nothing there where it had something; with what it reads then."""
    reads = {(id(use.stmt), use.name, use.by): use for use in after}
    for use in before:
        now = reads.get((id(edit.now(use.stmt)), use.name, use.by))
        if now is None:
            continue
        had = {edit.now_id(giver) for giver in use.givers}
        if now.givers - {None} != had - {None} or (None in now.givers and None not in had):
            return use, now
    return None


@dataclasses.dataclass(frozen=True)
class Copy:
    """A node that the body gives a name it gives others too, by a line of a
    loop or by another line: the one drawn as `name`, of those that got the name
    `of`. `made` has the statement that made it, and its place among the nodes
    of that statement is `turn` (0 the first). Where the source does not show
    which one it is, `made` has each that may have made it.

    `last` is the name that the node is drawn by which got `of` last: a line
    below them all reads that one. None where the source does not show it.
    `below` is the line that made that one, where it is not in the loop of this
    one, but below it. `direct` says that the loop makes one on every turn.
    `defaults` has the parameters of the workflow whose default the reading
    took, with its text (`_loop_turns.Turns`): empty where the source alone
    says it."""

    name: str
    of: str
    turn: int
    made: tuple[Made, ...]
    last: str | None
    direct: bool
    defaults: dict[str, str]
    below: int | None = None

    @property
    def alone(self) -> bool:
        """Whether its line makes this node alone, with those defaults."""
        return self.name == self.last == self.of

    @property
    def single(self) -> bool:
        """Whether its line makes this node alone, whatever the workflow is
        given."""
        return self.alone and not self.defaults

    @property
    def counted(self) -> str:
        """The values the reading took, for a sentence: `n = 3`."""
        return " and ".join(self.defaults.values())

    def shares_a_loop(self, other: Copy) -> bool:
        return any(
            loop is own
            for one in self.made
            for loop in one.at.loops
            for two in other.made
            for own in two.at.loops
        )

    def of_one_turn(self, other: Copy) -> bool:
        """Whether both are made on one turn of one loop, whose own lines can
        join them."""
        if not len(self.made) == len(other.made) == 1:
            return False
        one, two = self.made[0].at, other.made[0].at
        if not (self.direct and other.direct) and one.block is not two.block:
            return False
        loops, own = one.loops, two.loops
        alike = len(loops) == len(own) and all(a is b for a, b in zip(loops, own))
        return alike and self.turn == other.turn and self.of != other.of


class Drawn(NamedTuple):
    """The statements that may make a node and give it one name (`makings`),
    `order` the place in them of each that a run comes to, and `names` the name a
    drawing of that run gives the node made there (`named_by`). `taken` has the
    numbers of that name that other nodes have."""

    makings: list[Made]
    order: list[int]
    names: list[str | None]
    taken: list[int]


def named_by(order: Sequence[int], name: str, taken: Collection[int]) -> list[str | None]:
    """The names a drawing gives the nodes that statements made, which all bind
    `name`: `order` has the statement of each (any number of its own), in the
    order they were made. None for one that lost the name to the next. `taken`
    has the numbers that other nodes of the body have (`name_1`)."""
    times = Counter(order)
    names: list[str | None] = [None] * len(order)
    used = {f"{name}_{number}" for number in taken}
    if order and times[order[-1]] == 1:
        names[-1] = name  # which the name holds when the body ends
        used.add(name)
    copies = {at: name for at, made in enumerate(order) if times[made] > 1}
    for at, given in number_copies(copies, used).items():
        names[at] = given
    return names
