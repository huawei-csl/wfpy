"""Where a file writes the word of a port on a node, and whether the node is one
of the class that has the port.

`x.Plain` is a use of `Take`'s port `Plain` where `x` holds a `Take`. An edit
that renames or deletes that port follows those uses, leaves the ones of
another class, and has to say those it cannot tell. `port_words` reads each by
the lines that may have given `x` what it holds there, in the workflows of the
file and in the functions they call, without running any of them.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Collection, Iterator, Mapping
from typing import TYPE_CHECKING

import libcst as cst

from wfpy._sure_names import Reading, _targets, bound_in, locals_of

if TYPE_CHECKING:
    from wfpy.rewrite import RewriteEngine

#: Whether what an expression gives is a node of the class: one entry for each
#: line that may have given it, None where it may be and is not read.
Held = frozenset[bool | None]

_OURS: Held = frozenset({True})
_OTHER: Held = frozenset({False})
_UNREAD: Held = frozenset({None})

_BLOCKS = (cst.Module, cst.IndentedBlock, cst.SimpleStatementSuite, cst.SimpleStatementLine)
_COMPREHENSIONS = (cst.ListComp, cst.SetComp, cst.DictComp, cst.GeneratorExp)


@dataclasses.dataclass(frozen=True)
class PortWord:
    """One place that writes the port's word on a node, or that may."""

    #: What an edit replaces; None where it is written in a way none follows.
    word: cst.Name | cst.SimpleString | None
    #: The node as it is written.
    node: str
    #: What computes the word (`getattr(x, port)`); None where it is written.
    computed: str | None
    line: int
    #: The workflow, the function or the class it is in, empty for none.
    within: str
    #: Whether it is an end of a `connect()`.
    connected: bool
    held: Held

    @property
    def ours(self) -> bool:
        """Whether a line of the file makes the node one of the class."""
        return True in self.held

    @property
    def sure(self) -> bool:
        """Whether every line that may make the node makes it one."""
        return self.held == _OURS


def port_words(
    engine: RewriteEngine,
    port: str,
    of_class: Callable[[str], bool | None],
    named: Mapping[str, Collection[str]],
) -> list[PortWord]:
    """Each place of `engine`'s file that writes `port` on a node of the
    class, or may, in the order written. `of_class` says of the text of a
    type whether its nodes have the port as the class's own, None where the
    type is not read; `named` are the nodes of the class an editor draws, by
    their workflow."""
    text = engine.module.code if engine._updated else engine.source_text
    if port not in text and "getattr" not in text:
        return []
    return _Reader(engine, port, of_class, named).words()


class _Tree(cst.CSTVisitor):
    """The parent and the children of each node of a module, by its `id`, and
    what the reading asks for: read in one visit, for libcst makes the module
    again at each `children`."""

    def __init__(self) -> None:
        self.parents: dict[int, cst.CSTNode] = {}
        self.children: dict[int, list[cst.CSTNode]] = {}
        self.attributes: list[cst.Attribute | cst.Call] = []
        self.names: dict[str, list[cst.Name]] = {}
        self.functions: list[cst.FunctionDef] = []
        self.classes: list[cst.ClassDef] = []
        self._path: list[cst.CSTNode] = []

    def on_visit(self, node: cst.CSTNode) -> bool:
        if self._path:
            self.parents[id(node)] = self._path[-1]
            self.children.setdefault(id(self._path[-1]), []).append(node)
        self._path.append(node)
        if isinstance(node, (cst.Attribute, cst.Call)):
            self.attributes.append(node)
        elif isinstance(node, cst.Name):
            self.names.setdefault(node.value, []).append(node)
        elif isinstance(node, cst.FunctionDef):
            self.functions.append(node)
        elif isinstance(node, cst.ClassDef):
            self.classes.append(node)
        return True

    def on_leave(self, original_node: cst.CSTNode) -> None:
        self._path.pop()


class _Reader:
    def __init__(
        self,
        engine: RewriteEngine,
        port: str,
        of_class: Callable[[str], bool | None],
        named: Mapping[str, Collection[str]],
    ) -> None:
        self._engine = engine
        self._port = port
        self._of_class = of_class
        self._named = named
        self._tree = _Tree()
        engine.module.visit(self._tree)
        self._readings: dict[str, Reading] = {}
        #: The names being read, so that one given by itself ends.
        self._within: set[int] = set()
        #: Says the names a line binds, and asks of no call what it makes.
        self._any = Reading(cst.IndentedBlock([]), (), (), engine._origins())
        #: What is read of a node of the module once: `givers`, `_names_of`,
        #: the lines in it that bind names, and what is put into a name.
        self._lines: dict[int, list[cst.CSTNode]] = {}
        self._names: dict[int, set[str]] = {}
        self._binding: dict[int, list[tuple[cst.CSTNode, set[str]]]] = {}
        self._put: dict[tuple[int, str], list[cst.CSTNode]] = {}

    def words(self) -> list[PortWord]:
        builds = self._functions_that_build()
        found: list[PortWord] = []
        for at in self._tree.attributes:
            read = self._word_at(at)
            if read is None:
                continue
            word, node, computed, held = read
            scopes = [s for s in self._scopes(at) if isinstance(s, (cst.FunctionDef, cst.ClassDef))]
            # A place that is not read is said where a graph is built only: `x.text`
            # of any other function names no port.
            building = any(id(scope) in builds for scope in scopes)
            if True not in held and not (building and None in held):
                continue
            found.append(
                PortWord(
                    word,
                    self._code(node),
                    self._code(at) if computed else None,
                    self._engine._line_of(at) or 0,
                    scopes[0].name.value if scopes else "",
                    self._is_an_end(at),
                    held,
                )
            )
        return found

    # The places.

    def _word_at(
        self, at: cst.Attribute | cst.Call
    ) -> tuple[cst.Name | cst.SimpleString | None, cst.BaseExpression, bool, Held] | None:
        """What `at` writes the port's word with, the node it writes it on,
        whether the word is computed, and whether the node is one of the
        class; None where `at` is no port's word."""
        from wfpy.rewrite import _string_constant, _string_value

        word: cst.Name | cst.SimpleString | None = None
        if isinstance(at, cst.Attribute):
            if at.attr.value != self._port:
                return None
            word, node = at.attr, at.value
        else:
            args = at.args
            if not (isinstance(at.func, cst.Name) and at.func.value == "getattr"):
                return None
            if len(args) < 2 or any(arg.star or arg.keyword for arg in args[:2]):
                return None
            node, port = args[0].value, args[1].value
            text = _string_constant(port)
            if text is None:
                # Its word is computed: said where the node is one of the class.
                values = self._strings(port)
                if values is not None and self._port not in values:
                    return None
                held = self._held(node)
                return (None, node, True, held) if True in held or values is not None else None
            if text != self._port:
                return None
            if isinstance(port, cst.SimpleString) and _string_value(port) == text:
                word = port
        if isinstance(node, cst.Attribute) and node.attr.value == "Ports":
            node = node.value
            ref = self._type_text(node)
            if ref is not None:
                return word, node, False, frozenset({self._of_class(ref)})
        return word, node, False, self._held(node)

    def _strings(self, port: cst.BaseExpression) -> set[str] | None:
        """The strings the name `port` may hold, None where that is not read."""
        fn = next((s for s in self._scopes(port) if isinstance(s, cst.FunctionDef)), None)
        if fn is None or not isinstance(port, cst.Name):
            return None
        return self._engine._string_values(fn, port.value)

    def _is_an_end(self, at: cst.CSTNode) -> bool:
        from wfpy.rewrite import _is_connect_call

        node = self._parent(at)
        while node is not None and not isinstance(node, (cst.BaseStatement, cst.BaseSuite)):
            if _is_connect_call(node):
                return True
            node = self._parent(node)
        return False

    def _functions_that_build(self) -> set[int]:
        """The `id` of each function of the file that may make a part of a
        graph: a workflow, a function that writes a `connect()`, and one that
        such a function calls by its name."""
        from wfpy.rewrite import _is_connect_call

        building = [fn for fn in self._tree.functions if _is_workflow(fn)]
        for at in self._tree.attributes:
            if _is_connect_call(at):
                building += [s for s in self._scopes(at) if isinstance(s, cst.FunctionDef)]
        by_name = {fn.name.value: fn for fn in self._tree.functions if self._of_module(fn)}
        found: set[int] = set()
        while building:
            made = building.pop()
            if id(made) in found:
                continue
            found.add(id(made))
            for name, fn in by_name.items():
                if id(fn) not in found and any(
                    made in self._around(read) for read in self._tree.names.get(name, ())
                ):
                    building.append(fn)
        return found

    # Where a line is.

    def _parent(self, node: cst.CSTNode) -> cst.CSTNode | None:
        return self._tree.parents.get(id(node))

    def _around(self, node: cst.CSTNode) -> list[cst.CSTNode]:
        """What `node` is in, the innermost first."""
        found: list[cst.CSTNode] = []
        at = self._parent(node)
        while at is not None:
            found.append(at)
            at = self._parent(at)
        return found

    def _of_module(self, fn: cst.FunctionDef) -> bool:
        """Whether `fn` is a function of the module itself, in a block or not."""
        inside = (cst.FunctionDef, cst.ClassDef, cst.Lambda)
        return not any(isinstance(around, inside) for around in self._around(fn))

    def _scopes(self, node: cst.CSTNode) -> Iterator[cst.CSTNode]:
        """What gives a name read at `node` its meaning, the innermost first:
        comprehensions, functions, and the class whose body `node` is in."""
        within, inner, through = False, node, node
        for around in self._around(node):
            if isinstance(around, (cst.FunctionDef, cst.Lambda)):
                if inner is around.body:
                    yield around
                    within = True
            elif isinstance(around, cst.ClassDef):
                if inner is around.body and not within:
                    yield around
            elif isinstance(around, _COMPREHENSIONS):
                # What the first `for` goes through is read outside it.
                if not (inner is around.for_in and through is around.for_in.iter):
                    yield around
            inner, through = around, inner

    def _code(self, node: cst.CSTNode) -> str:
        text = " ".join(self._engine.module.code_for_node(node).split())
        return text if len(text) <= 60 else text[:57] + "..."

    # What a node is.

    def _type_text(self, node: cst.BaseExpression) -> str | None:
        """The text of `node`, a name of the module or of one it imports
        (`Take`, `tasks.Take`); None for anything else."""
        head = node
        while isinstance(head, cst.Attribute):
            head = head.value
        if not isinstance(head, cst.Name) or self._scope_of(head) is not None:
            return None
        return self._engine._resolve_expr_code(node)

    def _callee_text(self, call: cst.Call) -> str | None:
        """`_type_text` of what `call` makes a node of, a workflow that a
        function builds among them: `flow_of(3)` of `flow_of(3)()`."""
        made = call.func.func if isinstance(call.func, cst.Call) else call.func
        if self._type_text(made) is None:
            return None
        return self._engine._resolve_expr_code(call.func)

    def _scope_of(self, name: cst.Name) -> cst.CSTNode | None:
        """What binds `name` where it is read, None for the module."""
        for scope in self._scopes(name):
            if id(scope) not in self._names:
                self._names[id(scope)] = _names_of(scope)
            if name.value in self._names[id(scope)]:
                return scope
        return None

    def _givers(self, node: cst.CSTNode) -> list[cst.CSTNode]:
        """`_sure_names.givers`, of a node of the module."""
        if id(node) not in self._lines:
            found = self._lines[id(node)] = [node]
            if not isinstance(node, (cst.FunctionDef, cst.ClassDef, cst.Lambda)):
                for child in self._tree.children.get(id(node), ()):
                    found += self._givers(child)
        return self._lines[id(node)]

    def _giving(self, node: cst.CSTNode, name: str) -> list[cst.CSTNode]:
        """The lines of `node` that may give `name` a value."""
        if id(node) not in self._binding:
            bound = ((line, self._bound_by(line)) for line in self._givers(node))
            self._binding[id(node)] = [(line, names) for line, names in bound if names]
        return [line for line, names in self._binding[id(node)] if name in names]

    def _bound_by(self, line: cst.CSTNode) -> set[str]:
        """The names `line` binds itself, whatever it gives them."""
        names = set(self._any.given_by(line))
        if isinstance(line, cst.Match):
            for case in line.cases:
                names.update(self._any.matched_by(line, case))
        return names

    def _put_into(self, scope: cst.FunctionDef, name: str) -> list[cst.CSTNode]:
        """What the lines of `scope` put in what `name` holds: `xs.append(x)`,
        `xs[0] = x`, `xs += [x]`."""
        if (id(scope), name) not in self._put:
            self._put[id(scope), name] = list(_put_into(self._givers(scope.body), name))
        return self._put[id(scope), name]

    def _held(self, value: cst.BaseExpression) -> Held:
        """What the expression `value` gives."""
        if isinstance(value, cst.Name):
            return self._held_by(value)
        if isinstance(value, cst.NamedExpr):
            return self._held(value.value)
        ref = self._type_text(value.func) if isinstance(value, cst.Call) else None
        if ref is None or not isinstance(value, cst.Call):
            return self._not_read(value)
        fn = next((s for s in self._scopes(value) if isinstance(s, cst.FunctionDef)), None)
        held: Held = frozenset()
        for made in self._engine._types_made(fn, value, ()):
            ours = None if made is None else self._of_class(made)
            held |= self._not_read(value) if ours is None else {ours}
        return held

    def _held_by(self, name: cst.Name) -> Held:
        """What `name` holds where it is read."""
        scope = self._scope_of(name)
        if isinstance(scope, cst.ClassDef) or id(name) in self._within:
            return _OTHER
        if isinstance(scope, cst.Lambda):
            return _UNREAD
        if scope is not None and not isinstance(scope, cst.FunctionDef):
            return self._not_read(*(one.iter for one in _fors(scope)))
        self._within.add(id(name))
        held: Held = frozenset()
        lines, surely = self._lines_giving(scope, name) if scope is not None else ([], False)
        lines = [*lines, *self._lines_reaching(scope, name.value)]
        for line in lines:
            held |= self._by_line(line, name.value)
        if scope is None:
            # A node made as the file is imported belongs to no graph.
            self._within.discard(id(name))
            return held or self._not_read(name)
        param = _param(scope, name.value)
        if param is not None and not surely:
            given = self._given_by_callers(scope, param)
            for value in given or ():
                held |= self._held(value)
            held |= _UNREAD if given is None else frozenset()
        self._within.discard(id(name))
        if None in held and name.value in self._named.get(scope.name.value, ()):
            # An editor draws the node of the name, which a run made.
            return held | _OURS if len(lines) > 1 else _OURS
        return held or _OTHER

    def _by_line(self, line: cst.CSTNode, name: str) -> Held:
        """What the one line `line` gives `name`, nothing where that is a
        value and no node."""
        from wfpy.rewrite import _value_given

        if self._reading(name).given_by(line).get(name) is False:
            return frozenset()
        value = _value_given(line, name)
        return self._held(value) if value is not None else self._not_read(*_sources(line, name))

    def _given_by_callers(
        self, fn: cst.FunctionDef, param: cst.Param
    ) -> list[cst.BaseExpression] | None:
        """What the calls of `fn` in the file give its parameter `param`, None
        where they are not all read, or there is none."""
        if _is_workflow(fn):
            return []  # a value: a node of another graph is no end here
        given: list[cst.BaseExpression] = []
        for read in self._tree.names.get(fn.name.value, ()):
            call = self._parent(read)
            if read is fn.name or _is_a_label(read, call):
                continue
            if not (isinstance(call, cst.Call) and call.func is read and self._of_module(fn)):
                return None
            value = _argument(fn, param, call)
            if value is None:
                return None
            given.append(value)
        return given or None

    def _reading(self, name: str) -> Reading:
        if name not in self._readings:
            self._readings[name] = self._engine._reading_of(name)
        return self._readings[name]

    def _lines_reaching(self, scope: cst.FunctionDef | None, name: str) -> list[cst.CSTNode]:
        """The lines of other functions that give `name` of `scope`, of the
        module for None: under `global name`, or `nonlocal name`."""
        reaching = cst.Global if scope is None else cst.Nonlocal
        return [
            line
            for fn in self._tree.functions
            if scope is None or scope in self._around(fn)
            if any(
                isinstance(at, reaching) and name in {one.name.value for one in at.names}
                for at in self._givers(fn.body)
            )
            for line in self._giving(fn.body, name)
        ]

    def _lines_giving(
        self, scope: cst.FunctionDef, name: cst.Name
    ) -> tuple[list[cst.CSTNode], bool]:
        """The lines of `scope` that may have given `name` what it holds where
        it is read, and whether one of them did, whichever way a run came."""
        reading = self._reading(name.value)

        def all_in(*nodes: cst.CSTNode) -> list[cst.CSTNode]:
            return [line for node in nodes for line in self._giving(node, name.value)]

        around = self._around(name)
        if scope not in around:
            return all_in(scope.body), False
        around = around[: around.index(scope)]
        if any(isinstance(node, (cst.FunctionDef, cst.Lambda)) for node in around):
            return all_in(scope.body), False  # read in a function, whenever that runs
        found: list[cst.CSTNode] = []
        inner: cst.CSTNode = name
        for node in around:
            given: list[cst.CSTNode] = []
            if isinstance(node, _BLOCKS):
                above = node.body[: [id(line) for line in node.body].index(id(inner))]
                for line in reversed(above):
                    given = all_in(line)
                    if any(one is line or self._parent(one) is line for one in given) and (
                        isinstance(line, (cst.SimpleStatementLine, cst.BaseSmallStatement))
                    ):
                        return [*found, *given], True
                    found += given
                given = []
            elif isinstance(node, cst.If):
                given = all_in(node.test)  # the other branch does not run before
            elif isinstance(node, cst.With):
                given = all_in(*node.items)
            elif isinstance(node, cst.Match):
                given = all_in(node.subject)
                if isinstance(inner, cst.MatchCase) and name.value in reading.matched_by(
                    node, inner
                ):
                    given.append(node)
            elif isinstance(node, (cst.For, cst.While, cst.Try, cst.TryStar)):
                given = all_in(node)  # an earlier turn, or the lines above a fault
            elif isinstance(node, cst.BaseSmallStatement):
                given = [line for line in all_in(node) if isinstance(line, cst.NamedExpr)]
            found += [line for line in given if line not in found]
            inner = node
        return found, False

    # What is not read: whether a node of the class may be in it.

    def _not_read(self, *values: cst.CSTNode) -> Held:
        seen: set[int] = set()
        return _UNREAD if any(self._may_hold(value, seen) for value in values) else _OTHER

    def _may_hold(self, value: cst.CSTNode, seen: set[int]) -> bool:
        """Whether a node of the class may be in what `value` gives, however
        deep: a call in it makes one, or a name in it was given one."""
        if isinstance(value, cst.Name):
            return self._name_may_hold(value, seen)
        if isinstance(value, (cst.Attribute, cst.Arg)):
            return self._may_hold(value.value, seen)
        if isinstance(value, cst.Call):
            made = self._call_may_make(value, seen)
            if made is not None:
                return made
        parts = self._tree.children.get(id(value), ())
        if isinstance(value, cst.IfExp):
            parts = [value.body, value.orelse]  # its test is no part of what it gives
        return any(self._may_hold(part, seen) for part in parts)

    def _call_may_make(self, call: cst.Call, seen: set[int]) -> bool | None:
        """Whether `call` may give a node of the class back; None where it can
        only give back what it is given."""
        ref = self._callee_text(call)
        if isinstance(call.func, cst.Name):
            if self._keeps_one(call.func, seen):
                return True
            for fn in self._tree.functions:
                if fn.name.value != call.func.value or (ref is None) is self._of_module(fn):
                    continue
                if id(fn) in seen:
                    return False
                seen.add(id(fn))
                gives = [
                    at for at in self._givers(fn.body) if isinstance(at, (cst.Return, cst.Yield))
                ]
                return any(self._may_hold(at, seen) for at in gives)
            if ref is None:
                return True  # a class, or a function, that a name of the body holds
        if ref is None:
            return None
        ours = self._of_class(ref)
        if ours is None and self._engine._call_makes_node(ref)[0] is not False:
            return True
        return ours

    def _keeps_one(self, name: cst.Name, seen: set[int]) -> bool:
        """Whether `name` is a class of the file that makes a node of the class
        in one of its own lines: `self.x = Take()`."""
        kept = [at for at in self._tree.classes if at.name.value == name.value]
        kept = [at for at in kept if id(at) not in seen]
        seen.update(id(at) for at in kept)
        return any(
            isinstance(call, cst.Call)
            and self._type_text(call.func) is not None
            and self._call_may_make(call, seen) is True
            for call in (self._tree.attributes if kept else ())
            if any(at in self._around(call) for at in kept)
        )

    def _name_may_hold(self, name: cst.Name, seen: set[int]) -> bool:
        scope = self._scope_of(name)
        if isinstance(scope, cst.ClassDef) or id(name) in seen:
            return False
        seen.add(id(name))
        if self._keeps_one(name, seen):
            return True
        if scope is None:
            # The class itself, given to what makes one of it, or an object of
            # the module that holds it, or that a function puts one in.
            given = [
                source
                for line in self._giving(self._engine.module, name.value)
                for source in _sources(line, name.value)
            ]
            for fn in self._tree.functions:
                given += self._put_into(fn, name.value)
            return self._of_class(name.value) is True or any(
                self._may_hold(node, seen) for node in given
            )
        if isinstance(scope, cst.Lambda):
            return True
        if not isinstance(scope, cst.FunctionDef):
            return any(self._may_hold(one.iter, seen) for one in _fors(scope))
        lines, surely = self._lines_giving(scope, name)
        given = [source for line in lines for source in _sources(line, name.value)]
        given += self._put_into(scope, name.value)
        param = _param(scope, name.value)
        if param is not None and not surely:
            values = self._given_by_callers(scope, param)
            if values is None:
                return True
            given += values
        return any(self._may_hold(source, seen) for source in given)


def _is_workflow(fn: cst.FunctionDef) -> bool:
    from wfpy.rewrite import _decorator_name

    return any(_decorator_name(dec) == "workflow" for dec in fn.decorators)


def _is_a_label(name: cst.Name, around: cst.CSTNode | None) -> bool:
    """Whether `name` is no name that is read there: `x.name`, `f(name=1)`."""
    if isinstance(around, cst.Attribute):
        return around.attr is name
    return isinstance(around, cst.Arg) and around.keyword is name


def _names_of(scope: cst.CSTNode) -> set[str]:
    """The names `scope`, one of `_scopes`, binds."""
    if isinstance(scope, cst.FunctionDef):
        return locals_of(scope)
    if isinstance(scope, cst.Lambda):
        return {param.name.value for param in _params(scope)}
    if isinstance(scope, cst.ClassDef):
        return bound_in(scope.body)
    return {name for one in _fors(scope) for name in _targets(one.target)}


def _params(fn: cst.FunctionDef | cst.Lambda) -> list[cst.Param]:
    params = fn.params
    every = (
        *params.posonly_params,
        *params.params,
        *params.kwonly_params,
        params.star_arg,
        params.star_kwarg,
    )
    return [param for param in every if isinstance(param, cst.Param)]


def _param(fn: cst.FunctionDef, name: str) -> cst.Param | None:
    return next((param for param in _params(fn) if param.name.value == name), None)


def _argument(fn: cst.FunctionDef, param: cst.Param, call: cst.Call) -> cst.BaseExpression | None:
    """What `call` gives the parameter `param` of `fn`, its default where the
    call gives none; None where that is not read."""
    if any(arg.star for arg in call.args) or param in (fn.params.star_arg, fn.params.star_kwarg):
        return None
    for arg in call.args:
        if arg.keyword is not None and arg.keyword.value == param.name.value:
            return arg.value
    given = [arg.value for arg in call.args if arg.keyword is None]
    places = [*fn.params.posonly_params, *fn.params.params]
    place = places.index(param) if param in places else len(given)
    return given[place] if place < len(given) else param.default


def _fors(comprehension: cst.CSTNode) -> list[cst.CompFor]:
    """The `for`s of a comprehension, in order."""
    found: list[cst.CompFor] = []
    one = comprehension.for_in if isinstance(comprehension, _COMPREHENSIONS) else None
    while one is not None:
        found.append(one)
        one = one.inner_for_in
    return found


def _sources(line: cst.CSTNode, name: str) -> list[cst.CSTNode]:
    """What the line `line` gives `name`, or takes it from."""
    from wfpy.rewrite import _value_given

    if isinstance(line, (cst.Assign, cst.NamedExpr, cst.AnnAssign)):
        value = _value_given(line, name) or line.value
        return [value] if value is not None else []
    if isinstance(line, cst.For):
        return [line.iter]
    if isinstance(line, cst.WithItem):
        return [line.item]
    return [line.subject] if isinstance(line, cst.Match) else []


def _put_into(lines: list[cst.CSTNode], name: str) -> Iterator[cst.CSTNode]:
    """What `lines` put in what `name` holds."""

    def of_name(node: cst.CSTNode) -> bool:
        while isinstance(node, (cst.Attribute, cst.Subscript)):
            node = node.value
        return isinstance(node, cst.Name) and node.value == name

    for line in lines:
        if isinstance(line, cst.Call):
            if isinstance(line.func, cst.Attribute) and of_name(line.func):
                yield from (arg.value for arg in line.args)
        elif isinstance(line, cst.AugAssign) and of_name(line.target):
            yield line.value
        elif isinstance(line, cst.Assign) and any(
            isinstance(one.target, (cst.Attribute, cst.Subscript)) and of_name(one.target)
            for one in line.targets
        ):
            yield line.value
