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
from typing import TYPE_CHECKING, TypeGuard

import libcst as cst

from wfpy._sure_names import Reading, _targets, bound_in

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
_FUNCTIONS = (cst.FunctionDef, cst.Lambda)

#: The methods of an object that give an attribute by its text.
_GETS = ("__getattr__", "__getattribute__")

#: What may give anything the file, or its modules, have a name for.
_ANYTHING = ("globals", "eval", "import_module", "__import__")

#: Those that give a module: no node, but what it has may be one.
_MODULES = ("import_module", "__import__")


@dataclasses.dataclass(frozen=True)
class PortWord:
    """One place that writes the port's word on a node, or that may."""

    #: The `x.Plain` or the `getattr(x, ...)`.
    at: cst.CSTNode
    #: What an edit replaces; None where it is written in a way none follows.
    word: cst.Name | cst.SimpleString | None
    #: The node as it is written.
    node: str
    #: What computes the word (`getattr(x, port)`); None where it is written.
    computed: str | None
    #: The strings of the file that are the word a computed one may be given.
    given_at: tuple[cst.CSTNode, ...]
    #: The workflow, the function or the class it is in, empty for none.
    within: str
    #: Whether it is an end of a connection.
    connected: bool
    held: Held
    #: Whether the workflow has a node of the class by this name.
    instance: bool

    @property
    def ours(self) -> bool:
        """Whether a line of the file makes the node one of the class."""
        return True in self.held

    @property
    def sure(self) -> bool:
        """Whether every line that may make the node makes it one."""
        return self.held == _OURS


@dataclasses.dataclass(frozen=True)
class Known:
    """What is known of the names of one file, for `port_words`."""

    #: Whether the nodes of a type, by its text, have the port as the class's
    #: own; None where the type is not read.
    of_class: Callable[[str], bool | None]
    #: By workflow, the nodes of the class that the editor names, some of them by
    #: the run that drew them, and those that a reading of the workflow has.
    drawn: Mapping[str, Collection[str]]
    instances: Mapping[str, Collection[str]]
    #: The names of a workflow that a line of it makes a node of the class, as
    #: `portUses` reads it (`ProjectIndex.instances_of`).
    made: Callable[[str], Collection[str]]
    #: Whether a name of another file leads to a node of the class
    #: (`ProjectIndex.leading`).
    leads: Callable[[str], bool]
    #: The modules of the project that the file imports whole, by their text.
    modules: Collection[str]
    #: Whether an import takes a name from another file of the project, and not
    #: from a library (`ProjectIndex.imports_own`).
    of_project: Callable[[str], bool]
    #: The functions, classes and lambdas of the module that a function which
    #: may have a node calls or hands on: whether one of another file does.
    given: Mapping[str, bool]


def port_words(engine: RewriteEngine, port: str, known: Known) -> tuple[list[PortWord], set[int]]:
    """Each place of `engine`'s file that writes `port` on a node of the
    class, or may, in the order written, and the `id` of each place that is
    read for sure: one that an edit follows, or one of another class."""
    text = engine.module.code if engine._updated else engine.source_text
    if port not in text and "getattr" not in text:
        return [], set()
    return _Reader(engine, port, known).words()


class _Tree(cst.CSTVisitor):
    """The parent and the children of each node of a module, by its `id`, and
    what the reading asks for: read in one visit, for libcst makes the module
    again at each `children`."""

    def __init__(self) -> None:
        self.parents: dict[int, cst.CSTNode] = {}
        self.children: dict[int, list[cst.CSTNode]] = {}
        self.attributes: list[cst.Attribute | cst.Call] = []
        self.names: dict[str, list[cst.Name]] = {}
        self.functions: dict[str, list[cst.FunctionDef]] = {}
        self.classes: dict[str, list[cst.ClassDef]] = {}
        self.assigns: list[cst.Assign | cst.AugAssign] = []
        self.declared: list[cst.Global | cst.Nonlocal] = []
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
            self.functions.setdefault(node.name.value, []).append(node)
        elif isinstance(node, cst.ClassDef):
            self.classes.setdefault(node.name.value, []).append(node)
        elif isinstance(node, (cst.Assign, cst.AugAssign)):
            self.assigns.append(node)
        elif isinstance(node, (cst.Global, cst.Nonlocal)):
            self.declared.append(node)
        return True

    def on_leave(self, original_node: cst.CSTNode) -> None:
        self._path.pop()


class _Reader:
    """What is asked of one node of the module more than once is read once: a
    body of many nodes is asked of each of them."""

    def __init__(self, engine: RewriteEngine, port: str, known: Known) -> None:
        self._engine = engine
        self._port = port
        self._known = known
        self._tree = _Tree()
        engine.module.visit(self._tree)
        self._readings: dict[str, Reading] = {}
        #: Says the names a line binds, and asks of no call what it makes.
        self._any = Reading(cst.IndentedBlock([]), (), (), engine._origins())
        self._lines: dict[int, list[cst.CSTNode]] = {}
        self._names: dict[int, set[str]] = {}
        self._bound: dict[int, set[str]] = {}
        self._binding: dict[int, dict[str, list[cst.CSTNode]]] = {}
        self._blocks: dict[int, dict[str, list[tuple[int, list[cst.CSTNode]]]]] = {}
        self._places: dict[int, int] = {}
        self._callers: dict[int, tuple[list[cst.BaseExpression], bool]] = {}
        self._put: dict[tuple[int, str], list[cst.CSTNode]] | None = None
        self._getattrs: set[str] | None = None
        #: The names a function takes from around it, and by such a name the
        #: functions that do.
        self._outer: dict[int, set[str]] = {}
        self._outer_in: dict[tuple[type[cst.CSTNode], str], list[cst.FunctionDef]] = {}
        for line in self._tree.declared:
            fn = next((at for at in self._around(line) if isinstance(at, cst.FunctionDef)), None)
            for one in line.names if fn is not None else ():
                assert fn is not None
                self._outer.setdefault(id(fn), set()).add(one.name.value)
                self._outer_in.setdefault((type(line), one.name.value), []).append(fn)
        #: What a name holds, once read; the names being read, so that one given
        #: by itself ends; and those of them that what is read now depends on.
        self._read: dict[int, Held] = {}
        self._within: set[int] = set()
        self._open: set[int] = set()
        #: What may hold a node of the class, and what may not, once asked.
        self._may: set[int] = set()
        self._may_not: set[int] = set()

    def words(self) -> tuple[list[PortWord], set[int]]:
        builds = self._functions_that_build()
        found: list[PortWord] = []
        sure: set[int] = set()
        for at in self._tree.attributes:
            asked = self._asked(at)
            if asked is None:
                continue
            node, word, port = asked
            try:
                held = self._held_there(node)
                given_at = tuple(self._strings_at(port, set())) if port is not None else ()
            except RecursionError:  # a name given by hundreds of others in turn
                self._within.clear()
                self._open.clear()
                held, given_at = _UNREAD, ()
            if held == _OTHER or (True in held and word is not None):
                sure.add(id(at))
            scopes = [s for s in self._scopes(at) if isinstance(s, (cst.FunctionDef, cst.ClassDef))]
            # A place that is not read is said where a graph is built only: `x.text`
            # of any other function names no port.
            if True not in held and not (None in held and self._builds(at, builds)):
                continue
            within = scopes[0].name.value if scopes else ""
            scope = self._scope_of(node) if isinstance(node, cst.Name) else None
            found.append(
                PortWord(
                    at,
                    word,
                    self._code(node),
                    self._code(at) if port is not None else None,
                    given_at,
                    within,
                    self._is_an_end(at),
                    held,
                    isinstance(node, cst.Name)
                    and isinstance(scope, cst.FunctionDef)
                    and node.value in self._known.instances.get(scope.name.value, ()),
                )
            )
        return found, sure

    # The places.

    def _asked(
        self, at: cst.Attribute | cst.Call
    ) -> (
        tuple[cst.BaseExpression, cst.Name | cst.SimpleString | None, cst.BaseExpression | None]
        | None
    ):
        """The node that `at` writes the port's word on, the word where an edit
        can replace it, and what computes it where it is not written; None
        where `at` is no port's word."""
        from wfpy.rewrite import _string_constant, _string_value

        if isinstance(at, cst.Attribute):
            return (at.value, at.attr, None) if at.attr.value == self._port else None
        ends = self._got(at)
        if ends is None:
            return None
        node, port = ends
        text = _string_constant(port)
        if text is None:
            values = self._strings(port)
            return None if values is not None and self._port not in values else (node, None, port)
        if text != self._port:
            return None
        written = isinstance(port, cst.SimpleString) and _string_value(port) == text
        return node, port if written and isinstance(port, cst.SimpleString) else None, None

    def _got(self, call: cst.Call) -> tuple[cst.BaseExpression, cst.BaseExpression] | None:
        """The object and the name of a `getattr(x, "Plain")`, by whatever name
        the file calls it, of an `x.__getattr__("Plain")`, or of an
        `attrgetter("Plain")(x)`."""
        func, args = call.func, call.args
        if isinstance(func, cst.Attribute) and func.attr.value in _GETS:
            return (func.value, args[0].value) if len(args) == 1 and not args[0].star else None
        if isinstance(func, cst.Call):
            if len(args) != 1 or len(func.args) != 1 or args[0].star or func.args[0].star:
                return None
            if self._engine._origins().of(func.func) != "operator.attrgetter":
                return None
            return args[0].value, func.args[0].value
        if len(args) < 2 or any(arg.star or arg.keyword for arg in args[:2]):
            return None
        if isinstance(func, cst.Name):
            got = func.value == "getattr" or func.value in self._getters()
        else:
            got = (
                isinstance(func, cst.Attribute)
                and func.attr.value == "getattr"
                and self._engine._origins().of(func) == "builtins.getattr"
            )
        return (args[0].value, args[1].value) if got else None

    def _getters(self) -> set[str]:
        """The names that one line alone gives, `get = getattr`."""
        if self._getattrs is None:
            given = {
                target.target.value
                for line in self._tree.assigns
                if isinstance(line, cst.Assign)
                and isinstance(line.value, cst.Name)
                and line.value.value == "getattr"
                for target in line.targets
                if isinstance(target.target, cst.Name)
            }
            lines = list(self._every_line(self._engine.module)) if given else []
            self._getattrs = {
                name for name in given if sum(name in self._bound_by(line) for line in lines) == 1
            }
        return self._getattrs

    def _every_line(self, node: cst.CSTNode) -> Iterator[cst.CSTNode]:
        """`node` and what is in it, a function's lines included."""
        waiting = [node]
        while waiting:
            at = waiting.pop()
            yield at
            waiting += self._tree.children.get(id(at), ())

    def _held_there(self, node: cst.BaseExpression) -> Held:
        """What `node`, on which a port's word is written, holds."""
        if isinstance(node, cst.Attribute) and node.attr.value == "Ports":
            ref = self._type_text(node.value)
            if ref is not None:
                return frozenset({self._known.of_class(ref)})
            node = node.value
        return _OTHER if self._is_a_module(node) else self._held(node)

    def _strings(self, port: cst.BaseExpression) -> set[str] | None:
        """The strings the name `port` may hold, None where that is not read."""
        from wfpy.rewrite import _string_constant

        fn = next((s for s in self._scopes(port) if isinstance(s, cst.FunctionDef)), None)
        if fn is None or not isinstance(port, cst.Name):
            return None
        name, engine = port.value, self._engine
        values: set[str] | None = engine._once(
            "strings", fn, name, lambda: engine._string_values(fn, name)
        )
        param = _param(fn, name)
        if values is not None or param is None or self._giving(fn.body, name):
            return values
        given, every = self._given_by_callers(fn, param)
        texts = {_string_constant(value) for value in given}
        return {text for text in texts if text is not None} if every and None not in texts else None

    def _strings_at(self, value: cst.CSTNode, seen: set[int]) -> Iterator[cst.CSTNode]:
        """The strings of the file that are the port's word, in `value` or in
        what a name in it is given."""
        from wfpy.rewrite import _string_constant

        if id(value) in seen:
            return
        seen.add(id(value))
        if isinstance(value, cst.BaseExpression) and _string_constant(value) == self._port:
            yield value
            return
        parts = self._tree.children.get(id(value), ())
        if isinstance(value, cst.Name):
            parts = self._sources_of(value)[0]
        for part in parts:
            yield from self._strings_at(part, seen)

    def _is_connect(self, call: cst.CSTNode) -> bool:
        """Whether `call` is one of wfpy's `connect`, by whatever name the file
        has for it (`_connect_calls`)."""
        if not isinstance(call, cst.Call):
            return False
        line = self._engine._line_of(call) or 0
        return bool(self._engine._unread_reader().is_connect(call.func, line))

    def _given_to_a_construct(self, call: cst.CSTNode) -> cst.BaseExpression | None:
        """What `call` gives an `if_()` or a `loop()`. A port is connected by it:
        `x.Plain` of `if_(x.Plain)`."""
        from wfpy.rewrite import _expr_to_code, _given_to_control

        given = _given_to_control(call) if isinstance(call, cst.Call) else None
        if given is None or not isinstance(call, cst.Call):
            return None
        kind = self._engine._control_kind(_expr_to_code(call.func))
        return given if kind is not None else None

    def _is_an_end(self, at: cst.CSTNode) -> bool:
        node = self._parent(at)
        while node is not None and not isinstance(node, (cst.BaseStatement, cst.BaseSuite)):
            if self._is_connect(node) or self._given_to_a_construct(node) is at:
                return True
            node = self._parent(node)
        return False

    def _builds(self, at: cst.CSTNode, builds: set[int]) -> bool:
        """Whether `at` is where a part of a graph may be made: in a function of
        `builds`, in an end of a connection, or in what a function that may
        have a node calls."""
        around = self._around(at)
        if any(id(scope) in builds for scope in around) or self._is_an_end(at):
            return True
        for one in around:
            if isinstance(one, (cst.FunctionDef, cst.ClassDef)):
                if one.name.value in self._known.given and self._of_module(one):
                    return True
            elif isinstance(one, cst.Assign) and self._bound_by(one) & set(self._known.given):
                return True
        return False

    def _functions_that_build(self) -> set[int]:
        """The `id` of each function of the file that may make a part of a
        graph: a workflow, one written as a class too, a function that writes a
        `connect()`, an `if_()` or a `loop()`, and one that such a function calls
        by its name. A call of another `connect` counts: its file may not show
        whose it is."""
        every = [fn for fns in self._tree.functions.values() for fn in fns]
        building: list[cst.CSTNode] = [fn for fn in every if _is_workflow(fn)]
        for classes in self._tree.classes.values():
            building += [cls for cls in classes if _is_workflow(cls)]
        for at in self._tree.attributes:
            if (
                _calls_a_connect(at)
                or self._is_connect(at)
                or self._given_to_a_construct(at) is not None
            ):
                building += [s for s in self._scopes(at) if isinstance(s, cst.FunctionDef)]
        reads: dict[int, list[cst.FunctionDef]] = {}
        for name, fns in self._tree.functions.items():
            called = [fn for fn in fns if self._of_module(fn)]
            for read in self._tree.names.get(name, ()) if called else ():
                for scope in self._around(read):
                    if isinstance(scope, cst.FunctionDef):
                        reads.setdefault(id(scope), []).extend(called)
        found: set[int] = set()
        while building:
            made = building.pop()
            if id(made) not in found:
                found.add(id(made))
                building += reads.get(id(made), ())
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

    def _of_module(self, node: cst.CSTNode) -> bool:
        """Whether `node` is the module's own, in a block or not."""
        inside = (cst.FunctionDef, cst.ClassDef, cst.Lambda)
        return not any(isinstance(around, inside) for around in self._around(node))

    def _scopes(self, node: cst.CSTNode) -> Iterator[cst.CSTNode]:
        """What gives a name read at `node` its meaning, the innermost first:
        comprehensions, functions, and the class whose body `node` is in."""
        within, inner, through = False, node, node
        for around in self._around(node):
            if isinstance(around, _FUNCTIONS):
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
        head = _head(node, cst.Attribute)
        if head is None or self._scope_of(head) is not None:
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
                if isinstance(scope, cst.FunctionDef):
                    names = self._engine._locals_of(scope)
                else:
                    names = _names_of(scope)
                self._names[id(scope)] = names - self._outer.get(id(scope), set())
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
            lines: dict[str, list[cst.CSTNode]] = {}
            for line in self._givers(node):
                for one in self._bound_by(line):
                    lines.setdefault(one, []).append(line)
            self._binding[id(node)] = lines
        return self._binding[id(node)].get(name, [])

    def _above(
        self, block: cst.CSTNode, inner: cst.CSTNode, name: str
    ) -> Iterator[tuple[cst.CSTNode, list[cst.CSTNode]]]:
        """Each statement of `block` above `inner` that may give `name` a value,
        the last first, with its lines that do."""
        assert isinstance(block, _BLOCKS)
        if id(block) not in self._blocks:
            by_name = self._blocks[id(block)] = {}
            for place, line in enumerate(block.body):
                self._places[id(line)] = place
                for one in self._givers(line):
                    for bound in self._bound_by(one):
                        at = by_name.setdefault(bound, [])
                        if not at or at[-1][0] != place:
                            at.append((place, []))
                        at[-1][1].append(one)
        for place, lines in reversed(self._blocks[id(block)].get(name, [])):
            if place < self._places[id(inner)]:
                yield block.body[place], lines

    def _bound_by(self, line: cst.CSTNode) -> set[str]:
        """The names `line` binds itself, whatever it gives them."""
        if id(line) not in self._bound:
            names = set(self._any.given_by(line))
            if isinstance(line, cst.Match):
                for case in line.cases:
                    names.update(self._any.matched_by(line, case))
            self._bound[id(line)] = names
        return self._bound[id(line)]

    def _held(self, value: cst.BaseExpression) -> Held:
        """What the expression `value` gives."""
        from wfpy.rewrite import _dotted_name

        if isinstance(value, cst.Name):
            return self._held_by(value)
        if isinstance(value, cst.NamedExpr):
            return self._held(value.value)
        ref = self._type_text(value.func) if isinstance(value, cst.Call) else None
        if isinstance(value, cst.Call) and (
            _dotted_name(value.func).rpartition(".")[2] in _MODULES
        ):
            return _OTHER
        if ref is None or not isinstance(value, cst.Call):
            return self._not_read(value)
        fn = next((s for s in self._scopes(value) if isinstance(s, cst.FunctionDef)), None)
        held: Held = frozenset()
        for made in self._engine._types_made(fn, value, ()):
            ours = None if made is None else self._known.of_class(made)
            held |= self._not_read(value) if ours is None else {ours}
        return held

    def _held_by(self, name: cst.Name) -> Held:
        """What `name` holds where it is read."""
        if id(name) in self._read:
            return self._read[id(name)]
        if id(name) in self._within:
            self._open.add(id(name))
            return _OTHER
        self._within.add(id(name))
        held = self._read_name(name)
        self._within.discard(id(name))
        self._open.discard(id(name))
        if not self._open:
            self._read[id(name)] = held
        return held

    def _read_name(self, name: cst.Name) -> Held:
        scope = self._scope_of(name)
        if isinstance(scope, cst.Lambda):
            return _UNREAD
        if scope is not None and not isinstance(scope, (cst.FunctionDef, cst.ClassDef)):
            return self._not_read(*(one.iter for one in _fors(scope)))
        lines, surely = self._lines_giving(scope, name)
        held: Held = frozenset()
        for line in lines:
            held |= self._by_line(line, name.value)
        if scope is None:
            # A node made as the file is imported belongs to no graph.
            return held or self._not_read(name)
        param = _param(scope, name.value) if isinstance(scope, cst.FunctionDef) else None
        if param is not None and not surely and isinstance(scope, cst.FunctionDef):
            given, every = self._given_by_callers(scope, param)
            for value in given:
                held |= self._held(value)
            held |= frozenset() if every else _UNREAD
        if None in held and name.value in self._known.drawn.get(scope.name.value, ()):
            return _OURS if self._drawn_by(lines, name.value, scope) else held | _OURS
        return held or _OTHER

    def _drawn_by(
        self, lines: list[cst.CSTNode], name: str, scope: cst.FunctionDef | cst.ClassDef
    ) -> bool:
        """Whether what `lines` give `name` of the workflow `scope` is always the
        node that the editor names: one line does, and no other of the workflow.
        A run that drew the node says neither the turn of a loop that made it,
        nor what it gave a parameter, nor which workflow of that name it ran."""
        if len(lines) != 1 or self._giving(scope.body, name) != lines:
            return False
        workflow = scope.name.value
        if name in self._known.made(workflow):
            return True
        given = _params(scope) if isinstance(scope, cst.FunctionDef) else []
        loops = [
            at for at in (*lines, *self._around(lines[0])) if isinstance(at, (cst.For, cst.While))
        ]
        return len(self._tree.functions.get(workflow, ())) == 1 and not given and not loops

    def _by_line(self, line: cst.CSTNode, name: str) -> Held:
        """What the one line `line` gives `name`, nothing where that is a
        value and no node."""
        from wfpy.rewrite import _value_given

        value = _value_given(line, name)
        if self._reading(name).given_by(line).get(name) is False:
            # A value and no node, but for what no name of the file says.
            return self._held(value) - _OTHER if self._gives_anything(value) else frozenset()
        return self._held(value) if value is not None else self._not_read(*_sources(line, name))

    def _gives_anything(self, value: cst.BaseExpression | None) -> TypeGuard[cst.BaseExpression]:
        """Whether a call in `value` may give anything: `eval(text)`."""
        from wfpy.rewrite import _dotted_name

        return value is not None and any(
            isinstance(node, (cst.Attribute, cst.Name))
            and _dotted_name(node).rpartition(".")[2] in _ANYTHING
            for node in self._givers(value)
        )

    def _given_by_callers(
        self, fn: cst.FunctionDef, param: cst.Param
    ) -> tuple[list[cst.BaseExpression], bool]:
        """What the calls of `fn` in the file give its parameter `param`, and
        whether that is all it is given: not where a call is not read, or
        there is none, or it is called another way."""
        if _is_workflow(fn):
            return [], True  # a value: a node of another graph is no end here
        if id(param) not in self._callers:
            of_module = self._of_module(fn)
            given: list[cst.BaseExpression] = []
            every = of_module and not fn.decorators
            every = every and not self._known.given.get(fn.name.value, False)
            for read in self._tree.names.get(fn.name.value, ()):
                call = self._parent(read)
                if read is fn.name or _is_a_label(read, call):
                    continue
                value = None
                if of_module and isinstance(call, cst.Call) and call.func is read:
                    value = _argument(fn, param, call)
                if value is None:
                    every = False
                else:
                    given.append(value)
            every = every and bool(given)
            if not every and param.default is not None:
                given.append(param.default)
            self._callers[id(param)] = given, every
        return self._callers[id(param)]

    def _reading(self, name: str) -> Reading:
        if name not in self._readings:
            self._readings[name] = self._engine._reading_of(name)
        return self._readings[name]

    def _lines_giving(
        self, scope: cst.FunctionDef | cst.ClassDef | None, name: cst.Name
    ) -> tuple[list[cst.CSTNode], bool]:
        """The lines that may have given `name` of `scope`, None for the module,
        what it holds where it is read, those of other functions included
        (`global name`, `nonlocal name`), and whether one of `scope` did,
        whichever way a run came."""
        reaching = cst.Global if scope is None else cst.Nonlocal
        others = [
            line
            for fn in self._outer_in.get((reaching, name.value), ())
            if scope is None or scope in self._around(fn)
            for line in self._giving(fn.body, name.value)
        ]
        if scope is None:
            return others, False
        lines, surely = self._lines_of(scope, name)
        return [*lines, *others], surely and not others

    def _lines_of(
        self, scope: cst.FunctionDef | cst.ClassDef, name: cst.Name
    ) -> tuple[list[cst.CSTNode], bool]:
        """The lines of `scope` itself, for `_lines_giving`."""
        around = self._around(name)
        if scope not in around:
            return self._giving(scope.body, name.value), False
        around = around[: around.index(scope)]
        if any(isinstance(node, _FUNCTIONS) for node in around):
            # Read in a function, whenever that runs.
            return self._giving(scope.body, name.value), False
        found: list[cst.CSTNode] = []
        inner: cst.CSTNode = name
        for node in around:
            given: list[cst.CSTNode] = []
            names = self._bound_by(node) if isinstance(node, cst.For) else ()
            if isinstance(node, _BLOCKS):
                for line, lines in self._above(node, inner, name.value):
                    if any(one is line or self._parent(one) is line for one in lines) and (
                        isinstance(line, (cst.SimpleStatementLine, cst.BaseSmallStatement))
                    ):
                        return [*found, *lines], True
                    found += lines
            elif isinstance(node, cst.If):
                given = self._giving(node.test, name.value)  # the other branch is not run before
            elif isinstance(node, cst.With):
                given = [line for item in node.items for line in self._giving(item, name.value)]
                if inner is node.body and given and isinstance(given[-1], cst.WithItem):
                    return [*found, given[-1]], True
            elif isinstance(node, cst.Match):
                given = list(self._giving(node.subject, name.value))
                if isinstance(inner, cst.MatchCase) and name.value in self._reading(
                    name.value
                ).matched_by(node, inner):
                    return [*found, node], True
            elif isinstance(node, cst.For) and inner is node.body and name.value in names:
                return [*found, node], True  # each turn gives it anew
            elif isinstance(node, (cst.For, cst.While, cst.Try, cst.TryStar)):
                given = self._giving(node, name.value)  # an earlier turn, or above a fault
            elif isinstance(node, cst.BaseSmallStatement):
                given = [
                    line
                    for line in self._giving(node, name.value)
                    if isinstance(line, cst.NamedExpr)
                ]
            found += [line for line in given if line not in found]
            inner = node
        return found, False

    # What is not read: whether a node of the class may be in it.

    def _not_read(self, *values: cst.CSTNode) -> Held:
        seen: set[int] = set()
        if any(self._may_hold(value, seen) for value in values):
            return _UNREAD
        self._may_not |= seen
        return _OTHER

    def _may_hold(self, value: cst.CSTNode, seen: set[int]) -> bool:
        """Whether a node of the class may be in what `value` gives, however
        deep: a call in it makes one, or a name in it was given one."""
        if id(value) in self._may:
            return True
        if id(value) in seen or id(value) in self._may_not:
            return False
        seen.add(id(value))
        if isinstance(value, cst.Name):
            may = self._name_may_hold(value, seen)
        elif isinstance(value, cst.Param):
            may = any(self._may_hold(one, seen) for one in self._put_into(value))
        elif isinstance(value, cst.Attribute) and self._leads(value):
            may = True
        else:
            made = self._call_may_make(value, seen) if isinstance(value, cst.Call) else None
            parts = self._tree.children.get(id(value), ())
            if isinstance(value, cst.Attribute) and self._is_a_module(value.value):
                # A name of another file, and none that `_leads` says.
                parts = [value.value] if value.attr.value == "__dict__" else []
            elif isinstance(value, (cst.Attribute, cst.Arg, cst.Subscript)):
                parts = [value.value]
            elif isinstance(value, cst.IfExp):
                parts = [value.body, value.orelse]  # its test is no part of what it gives
            elif isinstance(value, cst.Lambda):
                parts = [value.body]
            may = any(self._may_hold(part, seen) for part in parts) if made is None else made
        if may:
            self._may.add(id(value))
        return may

    def _call_may_make(self, call: cst.Call, seen: set[int]) -> bool | None:
        """Whether `call` may give a node of the class back; None where it can
        only give back what it is given."""
        from wfpy.rewrite import _dotted_name

        called = _dotted_name(call.func).rpartition(".")[2]
        if called in _ANYTHING:
            return True
        if called in ("locals", "vars") and not call.args:
            return self._names_may_hold(call, seen)
        ref = self._callee_text(call)
        makes = self._engine._call_makes_node(ref)[0] if ref is not None else None
        ours = self._known.of_class(ref) if ref is not None else None
        if ours is True or (ours is False and makes is True):
            return ours
        if isinstance(call.func, cst.Name):
            if self._may_hold(call.func, seen):
                return True
            if self._functions_named(call.func):
                return False
        if ref is None:
            return None
        # A value, or an object of a class: it may hold what it is given.
        return True if self._leads(call.func) or makes is not False else None

    def _leads(self, node: cst.BaseExpression) -> bool:
        """Whether `node`, a name or a dotted one, is what another file has that
        leads to a node of the class, or a whole module that has such a name."""
        ref = self._imported(node)
        return ref is not None and self._known.leads(ref)

    def _is_a_module(self, node: cst.BaseExpression) -> bool:
        """Whether `node` is a file of the project that this one imports."""
        return bool(self._known.modules) and self._imported(node) in self._known.modules

    def _imported(self, node: cst.BaseExpression) -> str | None:
        """The text of `node`, a name or a dotted one that the module binds, or
        an import that a function writes; None for anything else."""
        head = _head(node, cst.Attribute)
        scope = self._scope_of(head) if head is not None else None
        if head is None or (scope is not None and not isinstance(scope, cst.FunctionDef)):
            return None
        if scope is not None and not any(
            isinstance(line, (cst.Import, cst.ImportFrom))
            for line in self._giving(scope.body, head.value)
        ):
            return None
        return self._engine._resolve_expr_code(node)

    def _names_may_hold(self, call: cst.Call, seen: set[int]) -> bool:
        """Whether a name of the function that `call`, a `locals()`, is in may
        hold a node of the class."""
        scope = next((s for s in self._scopes(call) if isinstance(s, cst.FunctionDef)), None)
        if scope is None or (_params(scope) and not _is_workflow(scope)):
            return True
        self._giving(scope.body, "")
        given = self._binding[id(scope.body)].items()
        put = self._puts().items()
        return any(
            self._may_hold(source, seen)
            for source in (
                *(one for name, lines in given for line in lines for one in _sources(line, name)),
                *(one for (within, _name), ones in put if within == id(scope) for one in ones),
            )
        )

    def _functions_named(self, name: cst.Name) -> list[cst.FunctionDef]:
        """The functions of the file that `name` may be: the module's, or those
        of a function where it is a name of one."""
        of_module = self._scope_of(name) is None
        functions = self._tree.functions.get(name.value, ())
        return [fn for fn in functions if self._of_module(fn) is of_module]

    def _name_may_hold(self, name: cst.Name, seen: set[int]) -> bool:
        ref = self._type_text(name)
        if self._leads(name):
            return True
        if ref is not None:
            # The class itself, given to what makes one of it.
            ours = self._known.of_class(ref)
            if ours is True:
                return True
            if ours is False and self._engine._call_makes_node(ref)[0] is True:
                return False
        if any(self._keeps_one(cls, seen) for cls in self._tree.classes.get(name.value, ())):
            return True
        for fn in self._functions_named(name):
            # What it gives, or what stands in its place.
            gives = [at for at in self._givers(fn.body) if isinstance(at, (cst.Return, cst.Yield))]
            if any(
                self._may_hold(at, seen) for at in (*gives, *(d.decorator for d in fn.decorators))
            ):
                return True
        sources, every = self._sources_of(name)
        return not every or any(self._may_hold(source, seen) for source in sources)

    def _keeps_one(self, cls: cst.ClassDef, seen: set[int]) -> bool:
        """Whether a line of `cls`, a class of the file, or of one it extends,
        may make a node of the class: `self.x = Take()`, `kind = Take`."""
        if id(cls) in seen:
            return False
        seen.add(id(cls))
        for part in (*cls.bases, cls.body):
            for node in self._every_line(part):
                if isinstance(node, cst.Attribute):
                    ref = self._type_text(node)
                    if ref is not None and self._known.of_class(ref) is True:
                        return True
                elif isinstance(node, cst.Name) and not _is_a_label(node, self._parent(node)):
                    if self._scope_of(node) is None and self._may_hold(node, seen):
                        return True
        return False

    def _sources_of(self, name: cst.Name) -> tuple[list[cst.CSTNode], bool]:
        """What `name` may have been given where it is read, and what may have
        been put in what it holds; whether that is all of it."""
        scope = self._scope_of(name)
        put = self._puts().get((id(scope) if scope is not None else 0, name.value), [])
        if isinstance(scope, cst.Lambda):
            return put, False
        if scope is not None and not isinstance(scope, (cst.FunctionDef, cst.ClassDef)):
            return [*(one.iter for one in _fors(scope)), *put], True
        lines, surely = self._lines_giving(scope, name)
        if scope is None:
            lines = [*self._giving(self._engine.module, name.value), *lines]
        given = [source for line in lines for source in _sources(line, name.value)]
        param = _param(scope, name.value) if isinstance(scope, cst.FunctionDef) else None
        if param is None or surely or not isinstance(scope, cst.FunctionDef):
            return [*given, *put], True
        if _is_workflow(scope):
            # A class, which the workflow makes a node of, may be given to it.
            return [*given, *put], _is_of_a_value(param)
        values, every = self._given_by_callers(scope, param)
        return [*given, *put, *values], every

    def _put_into(self, param: cst.Param) -> list[cst.CSTNode]:
        """What the function of `param` puts in what it is given for it."""
        fn = next(at for at in self._around(param) if isinstance(at, _FUNCTIONS))
        return self._puts().get((id(fn), param.name.value), [])

    def _puts(self) -> dict[tuple[int, str], list[cst.CSTNode]]:
        """What the lines of the file put in what each name holds, by the `id`
        of the name's scope: `xs.append(x)`, `xs[0] = x`, `xs += [x]`,
        `setattr(xs, "a", x)`, what a call that is given `xs` may, and what is
        put in it by a second name, `ys = xs`."""
        if self._put is not None:
            return self._put
        found: dict[tuple[int, str], list[cst.CSTNode]] = {}
        self._put = found

        def put(holder: cst.BaseExpression, *sources: cst.CSTNode) -> None:
            name = _head(holder, cst.Attribute, cst.Subscript)
            if name is None:
                return
            scope = self._scope_of(name)
            if scope is None and any(
                isinstance(line, cst.Import)
                for line in self._giving(self._engine.module, name.value)
            ):
                return  # `np.array(x)`: a module holds nothing
            found.setdefault((id(scope) if scope is not None else 0, name.value), []).extend(
                sources
            )

        for line in self._tree.assigns:
            if isinstance(line, cst.AugAssign):
                put(line.target, line.value)
                continue
            for target in line.targets:
                if isinstance(target.target, (cst.Attribute, cst.Subscript)):
                    put(target.target, line.value)
                elif isinstance(target.target, cst.Name) and isinstance(line.value, cst.Name):
                    put(line.value, target.target)
        for call in self._tree.attributes:
            if not isinstance(call, cst.Call):
                continue
            values = [arg.value for arg in call.args]
            if isinstance(call.func, cst.Attribute) and not self._of_a_library(call.func):
                put(call.func, *values)
            for arg in call.args:
                if isinstance(arg.value, cst.Name):
                    put(arg.value, *self._put_by(call, arg))
        return found

    def _put_by(self, call: cst.Call, arg: cst.Arg) -> list[cst.CSTNode]:
        """What `call` may put in what its argument `arg` holds."""
        func = call.func
        others = [one.value for one in call.args if one is not arg]
        if isinstance(func, cst.Name):
            functions = self._functions_named(func)
            params = [_param_given(fn, call, arg) for fn in functions]
            if functions and None not in params:
                return [param for param in params if param is not None]
            if not functions and func.value != "setattr" and self._is_a_builtin(func):
                return []
        return [] if self._is_connect(call) else [*others, func]

    def _of_a_library(self, func: cst.Attribute) -> bool:
        """Whether `func` is of a name that the file imports from a library,
        which keeps no node it is given: `Image.new`."""
        name = _head(func, cst.Attribute)
        if name is None or self._known.of_project(name.value):
            return False
        scope = self._scope_of(name)
        within = scope.body if isinstance(scope, cst.FunctionDef) else self._engine.module
        return any(isinstance(line, cst.ImportFrom) for line in self._giving(within, name.value))

    def _is_a_builtin(self, name: cst.Name) -> bool:
        import builtins

        given = self._giving(self._engine.module, name.value)
        return hasattr(builtins, name.value) and self._scope_of(name) is None and not given


def _is_workflow(fn: cst.FunctionDef | cst.ClassDef) -> bool:
    from wfpy.rewrite import _decorator_name

    return any(_decorator_name(dec) == "workflow" for dec in fn.decorators)


def _calls_a_connect(node: cst.CSTNode) -> bool:
    """Whether `node` calls something of the name `connect`, wfpy's or not."""
    func = node.func if isinstance(node, cst.Call) else None
    word = func.attr if isinstance(func, cst.Attribute) else func
    return isinstance(word, cst.Name) and word.value == "connect"


def _is_a_label(name: cst.Name, around: cst.CSTNode | None) -> bool:
    """Whether `name` is no name that is read there: `x.name`, `f(name=1)`."""
    if isinstance(around, cst.Attribute):
        return around.attr is name
    return isinstance(around, cst.Arg) and around.keyword is name


def _head(node: cst.CSTNode, *through: type[cst.CSTNode]) -> cst.Name | None:
    """The name `x` of `x.a` and, `through` a subscript too, of `x["a"].b`."""
    while isinstance(node, through) and isinstance(node, (cst.Attribute, cst.Subscript)):
        node = node.value
    return node if isinstance(node, cst.Name) else None


def _names_of(scope: cst.CSTNode) -> set[str]:
    """The names `scope`, one of `_scopes` and no function, binds."""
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


def _is_of_a_value(param: cst.Param) -> bool:
    """Whether `param` says that it is given a value, and no class: `n: int`,
    `n=3`."""
    of = param.annotation.annotation if param.annotation is not None else None
    if isinstance(of, cst.Name) and of.value in ("int", "float", "str", "bool", "Path"):
        return True
    return isinstance(param.default, (cst.BaseNumber, cst.BaseString))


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


def _param_given(fn: cst.FunctionDef, call: cst.Call, arg: cst.Arg) -> cst.Param | None:
    """The parameter of `fn` that `call` gives `arg`; None where that is not
    read."""
    if any(one.star for one in call.args):
        return None
    if arg.keyword is not None:
        return _param(fn, arg.keyword.value)
    places = [*fn.params.posonly_params, *fn.params.params]
    place = [one for one in call.args if one.keyword is None].index(arg)
    return places[place] if place < len(places) else None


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
