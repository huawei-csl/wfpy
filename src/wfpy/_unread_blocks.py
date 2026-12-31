"""The blocks of a workflow's body a static reading does not read, and what
each writes of the graph.

The static readings (the sidecar's export, `RewriteEngine.export_workflow_graph`,
and `_static_plan`, which draws a file that does not import from it) read a
body's own statements in order, a `with` of an `if_` or a `loop` inside, and a
helper of the project a statement calls (`_helper_calls`). They do not run the body, so they
do not read what only running it says: the body of a `for` (its header is
read: the nodes its list makes and its target), a `while`, an `if`, a `try`,
a `match`, a `with` written on one line, and a `def` or a `class` written in
the body. Where such a block writes anything of the graph (a `connect()`, an
`if_()`, a `loop()`, a node made), the drawing may lack it, and it says so:
one warning on the graph at the block's line, and one on each node the block
names (code `block_not_read`). A block that writes nothing of the graph says
nothing. Nothing is guessed: no node and no edge is drawn for such a block.
A call that is not read, and that may write there, is said the same way
(`Reader.called`).

Which name of the file is wfpy's `connect` is asked of `_connect_calls`.

Whether a call makes a node is read from what its name is bound to, without
importing anything (`_project_index`), by `Reader.makes_node`, which the
static readings also ask before they draw a call as a node, so that what a
block's warning counts as a node is what is drawn outside a block. It makes
one: a class or a function with a decorator of wfpy's that makes a node
type, a class derived from one, a function of the project that writes the
graph itself (a helper, a factory), the call of what such a factory returns
(`factory(...)()`). It makes none: a builtin, a name of the
standard library (a function, a class, a module's attribute), wfpy's own
names that are not node types, a method of a value, a class or a function of
the project that is no node type and writes nothing of the graph. It is not
known: a name a module outside the project and the standard library binds, a
name of the body called by itself (it may hold a node's type), a module's
name bound to something else than a definition; such a call is drawn as a
node (withheld, its connections would be dropped) and says that its type is
not read (code `type_not_read`).
"""

from __future__ import annotations

import ast
import builtins
import inspect
import sys
from collections.abc import Callable, Collection, Iterator
from pathlib import Path
from typing import Any

import libcst as cst

from wfpy._connect_calls import ConnectNames, own_parts, times_bound
from wfpy._project_index import Definition, External, ProjectIndex, _past_aliases

CODE = "block_not_read"
TYPE_NOT_READ = "type_not_read"
END_NOT_READ = "end_not_read"
# An end that a run refuses whatever it holds then: a node, or no port at all
# (the first is the code of `partial`, which replays the body).
NODE_NOT_PORT = "node_not_port"
NOT_A_PORT = "not_a_port"
# A `connect()` that is not given a source and a target, which a run refuses.
WRONG_ARGUMENTS = "wrong_arguments"
# A `loop()` given a value it cannot go through (`loop(5)`).
NOT_ITERABLE = "not_iterable"
# An `if_` or a `loop` with a value written in its call and a connection.
TWO_SOURCES = "two_sources"
# What a call may write when what it is bound to is not known.
_UNKNOWN = "unknown"

_EMPTY = cst.Module(body=[])
# With "nodes": the call is of a node's type itself, not of what makes one.
_TYPE = "type"
# Nodes that making an object makes (`Pair(b)`), which is no node itself.
_INSIDE = "nodes of an object"

# The decorators of wfpy whose class or function is a node's type.
_NODE_DECORATORS = frozenset(
    {"task", "agent", "tool", "viewer", "streamblocks", "workflow", "source", "context"}
)
# What may be a node's type, under one of them.
_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
# wfpy's own modules whose classes are node types (an agent's templates).
_WFPY_NODE_MODULES = ("wfpy.templates",)
_WFPY_DIR = Path(__file__).resolve().parent
# The calls that write the graph by their name, and what they write.
_GRAPH_CALLS = {
    "if_": "if_ or loop constructs",
    "loop": "if_ or loop constructs",
}
_ORDER = ("connections", "nodes", "if_ or loop constructs")
# What making an object of a class runs.
_CONSTRUCTORS = ("__init__", "__post_init__", "__new__")
_STDLIB = frozenset(getattr(sys, "stdlib_module_names", ()))


def block_kind(stmt: cst.CSTNode) -> str | None:
    """The word for `stmt` where it is a block the static reading does not
    read, else None."""
    if isinstance(stmt, cst.For):
        return "async for" if stmt.asynchronous is not None else "for"
    if isinstance(stmt, cst.While):
        return "while"
    if isinstance(stmt, cst.If):
        return "if"
    if isinstance(stmt, (cst.Try, cst.TryStar)):
        return "try"
    if isinstance(stmt, cst.Match):
        return "match"
    if isinstance(stmt, cst.With) and not isinstance(stmt.body, cst.IndentedBlock):
        return "with"
    if isinstance(stmt, cst.FunctionDef):
        return "def"
    if isinstance(stmt, cst.ClassDef):
        return "class"
    return None


def _cst_dotted(expr: cst.BaseExpression) -> str | None:
    """`a.b.C` of a callee; `Port[str]` is `Port`'s (a type applied)."""
    if isinstance(expr, cst.Name):
        return expr.value
    if isinstance(expr, cst.Attribute):
        head = _cst_dotted(expr.value)
        return None if head is None else f"{head}.{expr.attr.value}"
    if isinstance(expr, cst.Subscript):
        return _cst_dotted(expr.value)
    return None


def _ast_dotted(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        head = _ast_dotted(expr.value)
        return None if head is None else f"{head}.{expr.attr}"
    if isinstance(expr, ast.Subscript):
        return _ast_dotted(expr.value)
    return None


def _decorator_word(expr: ast.expr) -> str | None:
    target = expr.func if isinstance(expr, ast.Call) else expr
    dotted = _ast_dotted(target)
    return dotted.rsplit(".", 1)[-1] if dotted else None


class _Calls(cst.CSTVisitor):
    """The calls of a block and the names it reads, not those of a `def`,
    a `class` or a `lambda` inside it (unless the block is that `def` or
    `class`, whose methods are read)."""

    def __init__(self, root: cst.CSTNode, lambdas: bool = False) -> None:
        self.root = root
        self.lambdas = lambdas
        self.calls: list[cst.Call] = []
        self.names: list[str] = []

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        root = self.root
        return node is root or (isinstance(root, cst.ClassDef) and node in root.body.body)

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return node is self.root

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return self.lambdas

    def visit_Call(self, node: cst.Call) -> None:
        self.calls.append(node)

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        # `p.In`: the name `p`, not the port's.
        node.value.visit(self)
        return False

    def visit_Arg(self, node: cst.Arg) -> bool:
        # `child(k=p)`: the value `p`, not the keyword.
        node.value.visit(self)
        return False

    def visit_Name(self, node: cst.Name) -> None:
        if node.value not in self.names:
            self.names.append(node.value)


def names_read(part: cst.CSTNode) -> list[str]:
    """The names a block, a statement or a call of the body reads."""
    found = _Calls(part, lambdas=True)
    part.visit(found)
    return found.names


class Reader:
    """What the blocks of one file write of the graph, read once a name."""

    def __init__(self, file_path: str, index: ProjectIndex) -> None:
        self.file = Path(file_path).resolve()
        self.index = index
        self._read: dict[tuple[str, str], frozenset[str]] = {}
        # Whether a type that a function makes counts as a node of its call.
        self.whole = True
        self._own: Reader | None = None
        # The calls the module keeps the result of by a name, as asked.
        self._made: dict[str, ast.Call | None] = {}
        # Which names of each file are wfpy's `connect`.
        self._names: dict[Path, ConnectNames] = {}
        # What `connects` says of each function, by the line of its `def`.
        self._reached: dict[int, range] = {}

    def is_connect(self, callee: cst.BaseExpression | str, line: int) -> bool:
        """Whether `callee`, called at `line` of the file, is wfpy's
        `connect` by whatever name (`_connect_calls`)."""
        text = callee if isinstance(callee, str) else _cst_dotted(callee)
        return text is not None and self._names_of(self.file).is_connect(text, line)

    def line_of(self, function: str) -> int | None:
        """The line of the one function of the file called `function`."""
        found = [f for f in self._names_of(self.file).functions() if f.name == function]
        return found[0].lineno if len(found) == 1 else None

    def _names_of(self, file: Path) -> ConnectNames:
        if file not in self._names:
            self._names[file] = ConnectNames(file, self.index)
        return self._names[file]

    def block(self, stmt: cst.CSTNode, line: int) -> list[str]:
        """What `stmt`, at `line`, writes of the graph (`connections`,
        `nodes`, `if_ or loop constructs`, in that order; none for a block
        that writes nothing of it). A node's type (`@workflow def stage()`)
        writes nothing: its connections are of a graph of its own."""
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            written = [_EMPTY.code_for_node(d.decorator) for d in stmt.decorators]
            if any(self._node_decorator(self.file, _expression(text)) for text in written):
                return []
        found = _Calls(stmt)
        stmt.visit(found)
        calls = found.calls
        if isinstance(stmt, cst.For):
            # Its list is read (the nodes it makes are drawn): only its body
            # and its `else` are not.
            inside = _Calls(stmt)
            stmt.body.visit(inside)
            if stmt.orelse is not None:
                stmt.orelse.visit(inside)
            calls = inside.calls
        writes: set[str] = set()
        for call in calls:
            dotted = _cst_dotted(call.func)
            if dotted is not None:
                writes |= self._writes(self.file, dotted, frozenset(), here=line)
        if _UNKNOWN in writes:
            # A call whose type is not known is drawn as a node outside a
            # block (`makes_node`): inside one, it is one the drawing may lack.
            writes.add("nodes")
        return in_order(writes)

    def called(self, dotted: str, made_by: str | None = None) -> list[str]:
        """What the function, or the class's constructor, that a call of
        `dotted` in the workflow's body runs is known to write of the graph
        (the words of `block`), none for a node's type; `made_by` is the call
        that makes the object, where it is a method of one the body holds."""
        writes = self._writes_of_a_call(dotted, made_by)
        return [] if _TYPE in writes else in_order(writes)

    def is_known(self, dotted: str, made_by: str | None = None) -> bool:
        """Whether what `called` says is all that such a call may write: not
        of a library's function, nor of a name the file binds twice."""
        return _UNKNOWN not in self._writes_of_a_call(dotted, made_by)

    def _writes_of_a_call(self, dotted: str, made_by: str | None) -> set[str]:
        head, _, method = dotted.partition(".")
        if made_by is not None:
            dotted = f"{made_by}.{method or '__call__'}"
        reader = self._as_it_runs()
        writes = set(reader._writes(self.file, dotted, frozenset(), here=0))
        for name in self._given(head) if made_by is not None and not method else ():
            # `join = partial(wire)`: a call of it calls `wire`.
            writes |= reader._writes(self.file, name, frozenset())
        return writes

    def called_as_imported(
        self, written: ast.Import | ast.ImportFrom, name: str, rest: str = ""
    ) -> list[str]:
        """The same of a call of `name`, or of `rest` behind its dot, that a
        body imports itself by the statement `written`."""
        for alias in written.names:
            if (alias.asname or alias.name.partition(".")[0]) != name:
                continue
            bound: Definition | External | None
            if isinstance(written, ast.Import):
                bound = External(alias.name if alias.asname else name, "")
            else:
                source, module = self.index._import_source(self.file, written)
                bound = External(module, alias.name)
                if source is not None:
                    found = self.index.binding(source, alias.name, runtime=True)
                    bound = found or External(f"{module}.{alias.name}", "")
            writes = self._as_it_runs()._bound_writes(bound, rest, frozenset())
            return [] if _TYPE in writes else in_order(writes)
        return []

    def methods_named(self, name: str) -> list[str]:
        """The same of a call of a method `name` of a class of the file that
        is not known (`super().wire(a, b)`)."""
        writes: set[str] = set()
        tree = self.index.tree(self.file)
        for klass in ast.walk(tree) if tree is not None else ():
            for method in klass.body if isinstance(klass, ast.ClassDef) else ():
                if isinstance(method, ast.FunctionDef) and method.name == name:
                    writes |= self._as_it_runs()._definition_writes(self.file, method, frozenset())
        return in_order(writes)

    def is_a_type(self, dotted: str) -> bool:
        """Whether `dotted` is a node's type, not a function that makes one."""
        return _TYPE in self._writes(self.file, dotted, frozenset(), here=0)

    def made_by(self, name: str) -> str | None:
        """What the module calls to make the object it keeps as `name`
        (`Kit` of `kit = Kit()`); None where it does no such thing, or binds
        the name more than once."""
        call = self._made_in_the_module(name)
        return None if call is None else _ast_dotted(call.func)

    def _given(self, name: str) -> list[str]:
        call = self._made_in_the_module(name)
        return [arg.id for arg in call.args if isinstance(arg, ast.Name)] if call else []

    def _made_in_the_module(self, name: str) -> ast.Call | None:
        if name not in self._made:
            self._made[name] = self._kept_call(name)
        return self._made[name]

    def _kept_call(self, name: str) -> ast.Call | None:
        tree = self.index.tree(self.file)
        if tree is None or times_bound(tree, name) != 1:
            return None
        for stmt in tree.body:
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
                if any(isinstance(t, ast.Name) and t.id == name for t in stmt.targets):
                    return stmt.value
        return None

    def called_here(self, lines: list[int]) -> list[str]:
        """The same of a call of one of the functions of the file whose `def`
        is on one of `lines`."""
        tree = self.index.tree(self.file)
        writes: set[str] = set()
        for part in ast.walk(tree) if tree is not None and lines else ():
            if isinstance(part, ast.FunctionDef) and part.lineno in lines:
                writes |= self._as_it_runs()._definition_writes(self.file, part, frozenset())
        return in_order(writes)

    def _as_it_runs(self) -> Reader:
        """The reader of what a call itself writes: a type the function makes
        is no node of that call, but of its caller's (`factory(3)()`)."""
        if self._own is None:
            self._own = Reader(str(self.file), self.index)
            self._own.whole, self._own._names = False, self._names
        return self._own

    def makes_node(self, callee: cst.BaseExpression) -> tuple[bool | None, str | None]:
        """Whether a call of `callee`, written in the workflow's body, makes
        a node: True, False, or None where it is not known, with the reason
        a person reads on the node (`type_not_read`)."""
        if isinstance(callee, cst.Call):
            # `factory(...)()`: a node where the factory makes one's type (a
            # workflow it defines, as a block's reading counts the factory).
            inner = _cst_dotted(callee.func)
            if inner is not None and "nodes" in self._writes(
                self.file, inner, frozenset(), here=0
            ):
                return True, None
        dotted = _cst_dotted(callee)
        if dotted is None and isinstance(callee, cst.Attribute):
            # `Path("x").read_text()`: a method of a value.
            return False, None
        if dotted is None:
            return None, (
                "The call's callee is not a name this reading follows: whether this is a node, "
                "and its kind and ports, are not known without running the file."
            )
        writes = self._writes(self.file, dotted, frozenset(), here=0)
        if "nodes" in writes or "if_ or loop constructs" in writes:
            # An `if_` or a `loop` is a construct of the graph, drawn as one.
            return True, None
        if _UNKNOWN in writes:
            return None, self._why_unknown(dotted)
        return False, None

    def _frames_of_a_connect(
        self, lines: list[int], callee: str, bound_at: int
    ) -> list[ast.AST] | None:
        """The functions at `lines`, the one with the call of `callee` first,
        where every run comes to it and it is wfpy's `connect`, by what its
        name is bound to at `bound_at`: the file may have one of its own,
        that takes nodes. None where that is not so."""
        tree = self.index.tree(self.file)
        if tree is None or not self._names_of(self.file).is_surely_connect(callee, bound_at):
            return None
        frames = [function for line in lines if (function := _function_at(tree, line)) is not None]
        if not frames or len(frames) != len(lines):
            return None
        if not all(_every_run_comes_to(frame, line) for frame, line in zip(frames, lines)):
            return None
        return frames

    def refused_arguments(
        self, callee: str, by_place: int, names: list[str], lines: list[int], bound_at: int
    ) -> str | None:
        """What a run says of a call of `callee`, wfpy's `connect` under the
        name the file gives it, given `by_place` values and those of `names`,
        where they are no source and target (`connect(a.Out, to=b.In)`). None
        where they are, where the file does not show that it is wfpy's, and
        where not every run comes to it. `lines` and `bound_at` are
        `refused_end`'s."""
        from wfpy.graph import connect

        given: tuple[list[Any], dict[str, Any]] = ([None] * by_place, dict.fromkeys(names))
        try:
            inspect.signature(connect).bind(*given[0], **given[1])
            return None
        except TypeError:
            pass
        if self._frames_of_a_connect(lines, callee, bound_at) is None:
            return None
        try:
            connect(*given[0], **given[1])  # Python's own words: its body is not reached
        except TypeError as refused:
            return str(refused)
        return None

    def refused_end(
        self,
        role: str,
        text: str,
        ref: str | None,
        held_by: set[str],
        current: set[str],
        lines: list[int],
        callee: str,
        bound_at: int,
    ) -> tuple[str, str] | None:
        """The code and the words of a run's refusal of an end of a
        `connect()`, its `source` or its `target`, that is no port whatever
        the run does; None where only a run can say.

        `text` is the end as written; `ref` what makes the node it holds,
        `held_by` every name that has held that node and `current` those that
        do; `lines` a line of each function whose names they are, the one
        with the `connect()` first; `callee` the name it is called by, and
        `bound_at` a line of the function whose name that is."""
        frames = self._frames_of_a_connect(lines, callee, bound_at)
        if frames is None:
            return None
        tree = self.index.tree(self.file)
        assert tree is not None  # the frames are of it
        written_out = _no_port_written_out(role, text)
        if written_out is not None:
            return NOT_A_PORT, written_out
        return self._node_for_a_port(tree, frames, role, text, ref, held_by, current)

    def refused_given(
        self,
        control: str,
        text: str,
        ref: str | None,
        held_by: set[str],
        current: set[str],
        lines: list[int],
    ) -> tuple[str, str] | None:
        """The code and the words of a run's refusal of what an `if_` or a
        `loop` (``control``: `if`, `loop`) is given, ``text``, whatever the
        run does: a node, given for one of its ports, or for a `loop` a value
        written out that it cannot go through; None where only a run can say,
        and for what a run takes. The rest as in `refused_end`."""
        from wfpy.graph import given_node_message, not_a_list_message

        # The value first: most calls are given one a run takes, and whether
        # every run comes to the call is a walk of the whole body.
        value = None
        if ref is None:
            if control == "if":
                return None
            try:
                value = ast.literal_eval(text)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return None
            if value is None or hasattr(type(value), "__iter__"):
                return None
        tree = self.index.tree(self.file)
        functions = [_function_at(tree, line) for line in lines] if tree is not None else []
        frames = [function for function in functions if function is not None]
        if tree is None or not frames or len(frames) < len(functions):
            return None
        if not all(_every_run_comes_to(frame, line) for frame, line in zip(frames, lines)):
            return None
        call = "if_()" if control == "if" else "loop()"
        at = {"file": self.file, "line": lines[0]}
        if ref is None:
            return NOT_ITERABLE, not_a_list_message(value, at)
        return self._node_for_a_port(
            tree, frames, "source", text, ref, held_by, current,
            lambda node, ports: given_node_message(call, node, ports, at),
        )  # fmt: skip

    def every_run_comes_to(self, workflow: int | None, lines: list[int]) -> bool:
        """Whether every run of the function whose `def` is at line
        ``workflow`` comes to each of ``lines``, which are lines of its own and
        no other function's, in a file that puts no other `connect` in the
        place of wfpy's."""
        tree = self.index.tree(self.file)
        function = _function_at(tree, workflow) if tree is not None and workflow else None
        return (
            tree is not None
            and function is not None
            and not ConnectNames.may_be_another(tree)
            and all(
                _function_at(tree, line) is function and _every_run_comes_to(function, line)
                for line in lines
            )
        )

    def _node_for_a_port(
        self,
        tree: ast.Module,
        frames: list[ast.AST],
        role: str,
        text: str,
        ref: str | None,
        held_by: set[str],
        current: set[str],
        words: Callable[[str, list[str]], str] | None = None,
    ) -> tuple[str, str] | None:
        """`refused_end` of an end that is a node, in ``words`` (of the
        node's name and its ports of that side) where it is no `connect()`."""
        from wfpy._action_keys import _static_actions, _told_whole
        from wfpy._agent_source import wfpy_name
        from wfpy._project_index import (
            control_kind,
            declared_as,
            declared_ports,
            reads_every_port,
        )
        from wfpy.graph import no_port_message, node_not_port_message

        # A name bound once holds what the reading says wherever it is read.
        # A node's type given for a node (`connect(Up, b.In)`) is no local's.
        a_type = ref is None and text.isidentifier()
        ref = text if a_type else ref
        if ref is None or any(
            times_bound(frame, name) > (0 if a_type else 1)
            for frame in frames
            for name in held_by | current
        ):
            return None
        made_of = ref.split("(")[0].split(".")[0].strip()
        if any(times_bound(frame, made_of) for frame in frames):
            return None
        control = control_kind(self.index, self.file, ref)
        if control is not None or ref in ("loop", "if_"):
            if a_type or (
                control is None and wfpy_name(tree, ast.Name(ref, ast.Load())) != ref
            ):
                return None
            made_of = {"if": "if_", "loop": "loop"}.get(control or "", ref)
        else:
            found = declared_as(self.index, self.file, ref)
            if found is None:
                return None
            node = self.index.definition_node(found[1])
            made_of = found[1].name
            if isinstance(node, ast.ClassDef):
                read = _static_actions(self.index, found[1])
                if read is None or not reads_every_port(self.index, self.file, ref):
                    return None
                if not all(
                    (of_file := self.index.tree(file)) is not None and _told_whole(of_file, klass)
                    for file, klass in read[0]
                ):
                    return None
            else:
                of_file = self.index.tree(found[1].file)
                decorators = getattr(node, "decorator_list", None)
                if of_file is None or not decorators:
                    return None
                if any(wfpy_name(of_file, decorator) is None for decorator in decorators):
                    return None
            if a_type:
                kind = "type" if isinstance(node, ast.ClassDef) else "function"
                return NOT_A_PORT, no_port_message(role, kind, text)
        side = "out" if role == "source" else "in"
        ports = [
            str(port["attr"])
            for port in declared_ports(self.index, self.file, ref) or []
            if port["direction"] == side
        ]
        # The run names the node by the first local that holds it, one of an
        # underscore apart, else by what makes it.
        named = sorted(
            (name for name in current if not name.startswith("_")),
            key=lambda name: _first_place(frames[0], name),
        )
        name = named[0] if named else made_of
        if words is not None:
            return NODE_NOT_PORT, words(name, ports)
        return NODE_NOT_PORT, node_not_port_message(role, name, ports)

    def connects(self, line: int | None) -> range:
        """The lines of the function defined at `line` (its `def`) that a run
        of it comes to and whose drawn connections are wfpy's `connect()`s:
        none of them where the file may put another in the place of it, and
        those down to the first `return`, or the first `raise` that no `if`
        holds."""
        if line is None:
            return range(0)
        if line not in self._reached:
            self._reached[line] = self._lines_reached(line)
        return self._reached[line]

    def _lines_reached(self, line: int) -> range:
        tree = self.index.tree(self.file)
        function = _function_at(tree, line) if tree is not None else None
        if tree is None or function is None or ConnectNames.may_be_another(tree):
            return range(0)
        assert isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef))
        last = function.end_lineno or function.lineno
        returned = [part.lineno for part in own_parts(function) if isinstance(part, ast.Return)]
        return range(function.lineno, min([last, *returned, *_raises(function.body)]) + 1)

    def _why_unknown(self, dotted: str) -> str:
        head = dotted.partition(".")[0]
        bound = _past_aliases(self.index, self.index.binding(self.file, head, runtime=True))
        if isinstance(bound, External):
            module = bound.module or head
            return (
                f"`{dotted}` is bound by `{module}`, a module outside the project, which is not "
                f"read without running the file: whether this is a node, and its kind and "
                f"ports, are not known here."
            )
        if bound is None:
            return (
                f"`{head}` is a name of the workflow's body: what it holds is not known without "
                f"running the file, so this may be no node."
            )
        return (
            f"What `{dotted}` is bound to is not read without running the file: whether this "
            f"is a node is not known here."
        )

    def _writes(
        self,
        file: Path,
        dotted: str,
        seen: frozenset[tuple[str, str]],
        *,
        here: int | None = None,
        line: int = 0,
    ) -> frozenset[str]:
        """What a call of `dotted`, written in `file`, may write of the graph:
        `connect` by any name, `if_` and `loop` by their own; a node's type a
        node; a helper of the project what it writes itself. `line` is the
        call's, 0 for one of the file's top level; `here` that of a call of
        the workflow's body."""
        last = dotted.rsplit(".", 1)[-1]
        if self._names_of(file).is_connect(dotted, here or line):
            return frozenset({"connections"})
        head, _, rest = dotted.partition(".")
        bound = self.index.binding(file, head, runtime=True)
        if last in _GRAPH_CALLS and not self._of_the_project(bound):
            return frozenset({_GRAPH_CALLS[last]})
        if bound is None:
            if hasattr(builtins, head):
                return frozenset()
            # A name of the body (a parameter, a local): called by itself it
            # may be a node's type it holds; a method of a value makes none.
            writes = frozenset({_UNKNOWN}) if here is not None and not rest else frozenset()
        else:
            writes = self._bound_writes(bound, rest, seen)
        if last == "connect" and _UNKNOWN in writes:
            return frozenset({"connections"})  # by its word: it may be one
        return writes

    def _of_the_project(self, bound: Definition | External | None) -> bool:
        """Whether a name is bound to a function or a module of the project,
        whose `loop` or `if_` is its own."""
        bound = _past_aliases(self.index, bound)
        if isinstance(bound, External):
            top = bound.module.split(".")[0]
            return top != "wfpy" and self.index.module_file(bound.module, near=self.file) is not None
        return isinstance(bound, Definition)

    def _bound_writes(
        self, bound: Definition | External | None, rest: str, seen: frozenset[tuple[str, str]]
    ) -> frozenset[str]:
        bound = _past_aliases(self.index, bound)
        if isinstance(bound, External):
            module = f"{bound.module}.{bound.name}" if bound.name else bound.module
            dotted = f"{module}.{rest}" if rest else module
            top = dotted.split(".")[0]
            if any(dotted.startswith(f"{m}.") for m in _WFPY_NODE_MODULES):
                return self._wfpy_writes(dotted, seen)
            if top == "wfpy" and (last := dotted.rsplit(".", 1)[-1]) in _GRAPH_CALLS:
                # `branch(...)` of `from wfpy import if_ as branch`.
                return frozenset({_GRAPH_CALLS[last]})
            if top == "wfpy" and dotted.endswith(".connect"):
                return frozenset({"connections"})  # but `ConnectNames` does not say so
            if top == "wfpy" or top in _STDLIB:
                return frozenset()
            # A module of the project imported whole (`import pkg.mod`).
            parts = dotted.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                source = self.index.module_file(".".join(parts[:cut]), near=self.file)
                if source is not None:
                    return self._writes(source, ".".join(parts[cut:]), seen)
            # A library outside the project: it may make a node.
            return frozenset({_UNKNOWN})
        if isinstance(bound, Definition) and rest:
            # `Class.method(...)`: a method of a node's type may return a
            # node (a factory); one of any other class writes what it itself
            # writes, and one of a value the module holds makes none.
            klass = self.index.definition_node(bound)
            if not isinstance(klass, ast.ClassDef):
                return frozenset()
            whole = self._bound_writes(bound, "", seen)
            if whole & {"nodes", _UNKNOWN}:
                return frozenset({_UNKNOWN})
            return self._method_writes(bound, klass, rest, seen)
        if not isinstance(bound, Definition):
            return frozenset()
        key = bound.key()
        if key in seen or len(seen) > 16:
            return frozenset()
        if key in self._read:
            return self._read[key]
        node = self.index.definition_node(bound)
        if node is None:
            # An assignment of the module that is no alias: not known, but
            # for the connections a `lambda` writes.
            writes = frozenset({_UNKNOWN}) | self._lambda_writes(bound, seen | {key})
        else:
            writes = self._definition_writes(bound.file, node, seen | {key})
        self._read[key] = writes
        return writes

    def _lambda_writes(self, bound: Definition, seen: frozenset[tuple[str, str]]) -> frozenset[str]:
        tree = self.index.tree(bound.file)
        writes: set[str] = set()
        for stmt in tree.body if tree is not None else ():
            if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Lambda):
                if any(isinstance(t, ast.Name) and t.id == bound.name for t in stmt.targets):
                    for part in ast.walk(stmt.value.body):
                        dotted = _ast_dotted(part.func) if isinstance(part, ast.Call) else None
                        if dotted is not None:
                            writes |= self._writes(bound.file, dotted, seen)
        return frozenset(writes & {"connections"})

    def _method_writes(
        self, of: Definition, klass: ast.ClassDef, name: str, seen: frozenset[tuple[str, str]]
    ) -> frozenset[str]:
        """What the method `name` of a class, or of a base of it, writes."""
        key = (str(of.file), f"{of.name}.{name}")
        if key in seen or len(seen) > 16:
            return frozenset()
        writes: set[str] = set()
        for stmt in klass.body:
            if isinstance(stmt, ast.FunctionDef) and stmt.name == name:
                return self._definition_writes(of.file, stmt, seen | {key})
            if isinstance(stmt, ast.Assign) and name in map(_ast_dotted, stmt.targets):
                # `join = staticmethod(wire)`
                for part in ast.walk(stmt.value):
                    if isinstance(part, ast.Name):
                        writes |= self._writes(of.file, part.id, seen | {key})
                return frozenset(writes)
        for base in klass.bases:
            dotted = _ast_dotted(base)
            if dotted is not None:
                writes |= self._writes(of.file, f"{dotted}.{name}", seen | {key})
        return frozenset(writes)

    def _node_decorator(self, file: Path, expr: ast.expr) -> bool:
        """Whether a decorator is one of wfpy's that makes a node type: by
        its word, or by the name of wfpy's it is bound to (`agent as ag`)."""
        if _decorator_word(expr) in _NODE_DECORATORS:
            return True
        dotted = _ast_dotted(expr.func if isinstance(expr, ast.Call) else expr)
        if dotted is None:
            return False
        head, _, rest = dotted.partition(".")
        bound = _past_aliases(self.index, self.index.binding(file, head, runtime=True))
        if not isinstance(bound, External):
            return False
        whole = ".".join(part for part in (bound.module, bound.name, rest) if part)
        return whole.split(".")[0] == "wfpy" and whole.rsplit(".", 1)[-1] in _NODE_DECORATORS

    def _wfpy_writes(self, dotted: str, seen: frozenset[tuple[str, str]]) -> frozenset[str]:
        """A name of one of wfpy's modules of node types, read from its file."""
        parts = dotted.split(".")[1:]
        for cut in range(len(parts) - 1, 0, -1):
            source = _WFPY_DIR.joinpath(*parts[:cut]).with_suffix(".py")
            if source.is_file():
                return self._writes(source, ".".join(parts[cut:]), seen)
        return frozenset({_UNKNOWN})

    def _definition_writes(
        self, file: Path, node: ast.stmt, seen: frozenset[tuple[str, str]]
    ) -> frozenset[str]:
        decorators = getattr(node, "decorator_list", [])
        if any(self._node_decorator(file, d) for d in decorators):
            return frozenset({"nodes", _TYPE})
        if isinstance(node, ast.ClassDef):
            found: set[str] = set()
            for base in node.bases:
                dotted = _ast_dotted(base)
                if dotted is None:
                    continue
                based = self._writes(file, dotted, seen)
                if "nodes" in based:
                    return frozenset({"nodes", _TYPE})
                found |= based & {_UNKNOWN, "connections", _INSIDE}
            for method in node.body:
                if isinstance(method, ast.FunctionDef) and method.name in _CONSTRUCTORS:
                    made = self._definition_writes(file, method, seen)
                    found |= made & {"connections", _INSIDE}
                    found |= {_INSIDE} if "nodes" in made else set()
            return frozenset(found)
        writes: set[str] = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A helper or a factory: what it writes itself.
            for part in self._run_by_a_call(file, node):
                if part is not node and isinstance(part, _DEFINITIONS):
                    if self.whole:
                        writes.add("nodes")  # a type it makes, for its caller to call
                elif isinstance(part, ast.Call):
                    dotted = _ast_dotted(part.func)
                    if dotted is not None:
                        by_it = self._writes(file, dotted, seen, line=part.lineno)
                        writes |= by_it - {_TYPE}
        return frozenset(writes)

    def _run_by_a_call(self, file: Path, function: ast.stmt) -> Iterator[ast.AST]:
        """The parts of ``function`` that a call of it may run: its own, and
        those of a function or a class in it that they name. A node's type in
        it (`@workflow def stage(): ...`, `workflow()(stage)`) is given
        without its parts: its connections are of a graph of its own."""
        inside: dict[str, list[ast.stmt]] = {}
        read: set[str] = set()
        todo: list[ast.AST] = [function]
        while todo:
            part = todo.pop()
            if part is not function and isinstance(part, _DEFINITIONS):
                todo.extend(part.decorator_list)
                if any(self._node_decorator(file, d) for d in part.decorator_list):
                    yield part
                    continue
                inside.setdefault(part.name, []).append(part)
                if part.decorator_list:  # which may call it
                    read.add(part.name)
            else:
                yield part
                given = list(ast.iter_child_nodes(part))
                if isinstance(part, ast.Call) and self._node_decorator(file, part.func):
                    types = {arg.id for arg in part.args if isinstance(arg, ast.Name)}
                    made = [d for name in types for d in inside.pop(name, [])]
                    yield from made
                    given = [part.func, *part.keywords] if made else given
                elif isinstance(part, ast.Name):
                    read.add(part.id)
                todo.extend(reversed(given))
            if not todo:
                named = [d for name in read & inside.keys() for d in inside.pop(name)]
                todo.extend(child for d in named for child in ast.iter_child_nodes(d))
                # The methods of a class: its value may call any.
                bodies = [d.body for d in named if isinstance(d, ast.ClassDef)]
                read |= {d.name for body in bodies for d in body if isinstance(d, _DEFINITIONS)}


def _expression(text: str) -> ast.expr:
    return ast.parse(text, mode="eval").body


def _first_place(function: ast.AST, name: str) -> tuple[int, int]:
    """Where ``function`` first says ``name``."""
    places = [
        (part.lineno, part.col_offset)
        for part in ast.walk(function)
        if (isinstance(part, ast.Name) and part.id == name)
        or (isinstance(part, ast.arg) and part.arg == name)
    ]
    return min(places, default=(0, 0))


def _raises(body: list[ast.stmt]) -> Iterator[int]:
    """The lines of the `raise` statements of ``body`` and of its `with`s."""
    for statement in body:
        if isinstance(statement, ast.Raise):
            yield statement.lineno
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            yield from _raises(statement.body)


def _every_run_comes_to(function: ast.AST, line: int) -> bool:
    """Whether a run of ``function`` comes to its statement at ``line``, one
    of its own block or of an `if_`'s or a `loop`'s, and is refused if that
    raises: no `return` before it, and no other `with`, which may take the
    error (`with suppress(TypeError):`)."""

    def made_once(name: str) -> bool:
        makes = any(
            isinstance(part, ast.Assign)
            and _makes_construct(part.value)
            and any(isinstance(target, ast.Name) and target.id == name for target in part.targets)
            for part in own_parts(function)
        )
        return makes and times_bound(function, name) == 1

    for part in own_parts(function):
        if isinstance(part, ast.Return) and part.lineno < line:
            return False
        if isinstance(part, (ast.With, ast.AsyncWith)) and (
            part.lineno <= line <= (part.end_lineno or part.lineno)
        ):
            for item in part.items:
                entered: ast.expr = item.context_expr
                if isinstance(entered, ast.Attribute):  # `with i.then:`
                    entered = entered.value
                if not (
                    _makes_construct(entered)
                    or (isinstance(entered, ast.Name) and made_once(entered.id))
                ):
                    return False
    return True


def _makes_construct(value: ast.expr) -> bool:
    return (
        isinstance(value, ast.Call)
        and isinstance(value.func, ast.Name)
        and value.func.id in ("if_", "loop")
    )


#: The type a run says of a value written out, where the text is not a value's.
_WRITTEN_OUT = {
    ast.List: "list",
    ast.ListComp: "list",
    ast.Tuple: "tuple",
    ast.Dict: "dict",
    ast.DictComp: "dict",
    ast.Set: "set",
    ast.SetComp: "set",
    ast.GeneratorExp: "generator",
    ast.Lambda: "function",
}


def _no_port_written_out(role: str, text: str) -> str | None:
    """What a run says of an end written out as a value that is no string."""
    from wfpy.graph import no_port_message

    try:
        end = ast.parse(text.strip(), mode="eval").body
    except (SyntaxError, ValueError):
        return None
    try:
        value = ast.literal_eval(end)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        kind = _WRITTEN_OUT.get(type(end))
        return no_port_message(role, kind, text) if kind is not None else None
    if isinstance(value, str):
        return None
    return no_port_message(role, type(value).__name__, repr(value))


def _function_at(tree: ast.Module, line: int) -> ast.AST | None:
    """The innermost function of ``tree`` that ``line`` is in."""
    found: ast.AST | None = None
    for part in ast.walk(tree):
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if part.lineno <= line <= (part.end_lineno or part.lineno):
                found = part
    return found


def in_order(writes: Collection[str]) -> list[str]:
    """The words of a warning for what a call writes."""
    written = {"nodes" if word == _INSIDE else word for word in writes}
    return [word for word in _ORDER if word in written]


def _joined(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def said_line(line: int, file: str, drawn: str) -> str:
    """A line as a warning says it, with the name of its file where that is
    not the file that is drawn."""
    return str(line) if Path(file) == Path(drawn) else f"{line} of {Path(file).name}"


def graph_message(kind: str, line: int | str, writes: list[str]) -> str:
    return (
        f"The {_joined(writes)} written in the `{kind}` at line {line} are not read without "
        f"running the file: this drawing may lack them."
    )


def node_message(kind: str, line: int | str, writes: list[str]) -> str:
    return (
        f"This node is used in the `{kind}` at line {line}, whose {_joined(writes)} are not "
        f"read without running the file: this drawing may lack some of its connections."
    )


def _call_said(called: str) -> str:
    return f"{called if len(called) <= 40 else called[:37] + '...'}(...)"


def call_message(called: str, line: int, writes: list[str]) -> str:
    """The warning of the graph for a helper's call that is not read."""
    return (
        f"This drawing may lack the {_joined(writes)} of `{_call_said(called)}` at line {line}: "
        f"they are not read without running the file."
    )


def node_call_message(called: str, line: int) -> str:
    return (
        f"This node may lack connections: those of `{_call_said(called)}` at line {line} are not "
        f"read without running the file."
    )


def _which_port(texts: list[str]) -> str:
    shown = [text if len(text) <= 60 else text[:57] + "..." for text in dict.fromkeys(texts)]
    says = "says" if len(shown) == 1 else "say"
    return f"{_joined([f'`{text}`' for text in shown])} {says} which port only when the file runs."


def end_message(texts: list[str], line: int | str | None) -> str:
    """The warning of a node a connection not drawn is one of, `texts` the
    ends of it that only a run can say."""
    at = f" at line {line}" if line else ""
    return f"The connection of this node{at} is not drawn: {_which_port(texts)}"


def end_entry(
    file_path: str, texts: list[str], line: int | None, said: str | None = None
) -> dict[str, Any]:
    """The same warning of the graph (in its `errors`, as a warning), its
    line in words where they are `said_line`'s."""
    at = f" at line {said or line}" if line else ""
    message = f"The connection{at} is not drawn: {_which_port(texts)}"
    return warning_entry(file_path, END_NOT_READ, message, line)


def refused_entry(file_path: str, code: str, message: str, line: int | None) -> dict[str, Any]:
    """A run's refusal of an end, of the graph (in its `errors`)."""
    return {
        "severity": "error",
        "code": code,
        "message": message,
        "location": {"file": file_path, "line": line},
    }


def call_entry(file_path: str, called: str, line: int, writes: list[str]) -> dict[str, Any]:
    message = call_message(called, line, writes) if writes else ""
    return warning_entry(file_path, CODE, message, line)


def graph_entry(
    file_path: str, kind: str, line: int, writes: list[str], said: str | None = None
) -> dict[str, Any]:
    """The warning of the graph (in its `errors`, as a warning)."""
    return warning_entry(file_path, CODE, graph_message(kind, said or line, writes), line)


def warning_entry(file_path: str, code: str, message: str, line: int | None) -> dict[str, Any]:
    """A warning of the graph (in its `errors`)."""
    return {
        "severity": "warning",
        "code": code,
        "message": message,
        "location": {"file": file_path, "line": line},
    }
