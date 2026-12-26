"""The blocks of a workflow's body a static reading does not read, and what
each writes of the graph.

The static readings (the sidecar's export, `RewriteEngine.export_workflow_graph`,
and `_static_plan`, which draws a file that does not import from it) read a
body's own statements in order, a `with` of an `if_` or a `loop` inside, and a
helper of the same file a statement calls. They do not run the body, so they
do not read what only running it says: the body of a `for` (its header is
read: the nodes its list makes and its target), a `while`, an `if`, a `try`,
a `match`, a `with` written on one line, and a `def` or a `class` written in
the body. Where such a block writes anything of the graph (a `connect()`, an
`if_()`, a `loop()`, a node made), the drawing may lack it, and it says so:
one warning on the graph at the block's line, and one on each node the block
names (code `block_not_read`). A block that writes nothing of the graph says
nothing. Nothing is guessed: no node and no edge is drawn for such a block.

Whether a call makes a node is read from what its name is bound to, without
importing anything (`_project_index`): a class or a function with a
decorator of wfpy's that makes a node type, a class derived from one, or a
function of the project that writes the graph itself (a helper, a factory);
a name of a module outside the project and outside the standard library may
make one. A builtin, a name of the standard library or of wfpy, and a method
of a value the body holds make none.
"""

from __future__ import annotations

import ast
import builtins
import sys
from pathlib import Path
from typing import Any

import libcst as cst

from wfpy._project_index import Definition, External, ProjectIndex, _past_aliases

CODE = "block_not_read"

# The decorators of wfpy whose class or function is a node's type.
_NODE_DECORATORS = frozenset({"task", "agent", "tool", "viewer", "streamblocks", "workflow"})
# The calls that write the graph by their name, and what they write.
_GRAPH_CALLS = {
    "connect": "connections",
    "if_": "if_ or loop constructs",
    "loop": "if_ or loop constructs",
}
_ORDER = ("connections", "nodes", "if_ or loop constructs")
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
    if isinstance(expr, cst.Name):
        return expr.value
    if isinstance(expr, cst.Attribute):
        head = _cst_dotted(expr.value)
        return None if head is None else f"{head}.{expr.attr.value}"
    return None


def _ast_dotted(expr: ast.expr) -> str | None:
    if isinstance(expr, ast.Name):
        return expr.id
    if isinstance(expr, ast.Attribute):
        head = _ast_dotted(expr.value)
        return None if head is None else f"{head}.{expr.attr}"
    return None


def _decorator_word(expr: ast.expr) -> str | None:
    target = expr.func if isinstance(expr, ast.Call) else expr
    dotted = _ast_dotted(target)
    return dotted.rsplit(".", 1)[-1] if dotted else None


class _Calls(cst.CSTVisitor):
    """The calls of a block and the names it reads, not those of a `def`,
    a `class` or a `lambda` inside it (unless the block is that `def` or
    `class`)."""

    def __init__(self, root: cst.CSTNode) -> None:
        self.root = root
        self.calls: list[cst.Call] = []
        self.names: list[str] = []

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return node is self.root

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return node is self.root

    def visit_Lambda(self, node: cst.Lambda) -> bool:
        return False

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


class Reader:
    """What the blocks of one file write of the graph, read once a name."""

    def __init__(self, file_path: str, index: ProjectIndex) -> None:
        self.file = Path(file_path).resolve()
        self.index = index
        self._read: dict[tuple[str, str], frozenset[str]] = {}

    def block(self, stmt: cst.CSTNode) -> tuple[list[str], list[str]]:
        """What `stmt` writes of the graph (`connections`, `nodes`, `if_ or
        loop constructs`, in that order; none for a block that writes
        nothing of it), and the names it reads."""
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
                writes |= self._writes(self.file, dotted, frozenset(), here=True)
        return [word for word in _ORDER if word in writes], found.names

    def _writes(
        self, file: Path, dotted: str, seen: frozenset[tuple[str, str]], *, here: bool = False
    ) -> frozenset[str]:
        """What a call of `dotted`, written in `file`, may write of the graph:
        `connect`, `if_` and `loop` by their names; a node's type a node; a
        helper of the project what it writes itself."""
        last = dotted.rsplit(".", 1)[-1]
        if last in _GRAPH_CALLS:
            return frozenset({_GRAPH_CALLS[last]})
        head, _, rest = dotted.partition(".")
        bound = self.index.binding(file, head, runtime=True)
        if bound is None:
            if hasattr(builtins, head):
                return frozenset()
            # A name of the body (a parameter, a local): called by itself it
            # may be a node's type it holds; a method of a value makes none.
            return frozenset({"nodes"}) if here and not rest else frozenset()
        return self._bound_writes(bound, rest, seen)

    def _bound_writes(
        self, bound: Definition | External | None, rest: str, seen: frozenset[tuple[str, str]]
    ) -> frozenset[str]:
        bound = _past_aliases(self.index, bound)
        if isinstance(bound, External):
            module = f"{bound.module}.{bound.name}" if bound.name else bound.module
            dotted = f"{module}.{rest}" if rest else module
            top = dotted.split(".")[0]
            if top == "wfpy" or top in _STDLIB:
                return frozenset()
            # A module of the project imported whole (`import pkg.mod`).
            parts = dotted.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                source = self.index.module_file(".".join(parts[:cut]), near=self.file)
                if source is not None:
                    return self._writes(source, ".".join(parts[cut:]), seen)
            # A library outside the project: it may make a node.
            return frozenset({"nodes"})
        if not isinstance(bound, Definition) or rest:
            # `Class.method(...)`, `value.attr(...)`: not read.
            return frozenset()
        key = bound.key()
        if key in seen or len(seen) > 16:
            return frozenset()
        if key in self._read:
            return self._read[key]
        node = self.index.definition_node(bound)
        if node is None:
            # An assignment of the module that is no alias: not known.
            writes = frozenset({"nodes"})
        else:
            writes = self._definition_writes(bound.file, node, seen | {key})
        self._read[key] = writes
        return writes

    def _definition_writes(
        self, file: Path, node: ast.stmt, seen: frozenset[tuple[str, str]]
    ) -> frozenset[str]:
        decorators = getattr(node, "decorator_list", [])
        if any(_decorator_word(d) in _NODE_DECORATORS for d in decorators):
            return frozenset({"nodes"})
        if isinstance(node, ast.ClassDef):
            for base in node.bases:
                dotted = _ast_dotted(base)
                if dotted is not None and "nodes" in self._writes(file, dotted, seen):
                    return frozenset({"nodes"})
            return frozenset()
        writes: set[str] = set()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            # A helper or a factory: what it writes itself.
            for inner in ast.walk(node):
                if isinstance(inner, ast.Call):
                    dotted = _ast_dotted(inner.func)
                    if dotted is not None:
                        writes |= self._writes(file, dotted, seen)
        return frozenset(writes)


def _joined(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


def graph_message(kind: str, line: int, writes: list[str]) -> str:
    return (
        f"The {_joined(writes)} written in the `{kind}` at line {line} are not read without "
        f"running the file: this drawing may lack them."
    )


def node_message(kind: str, line: int, writes: list[str]) -> str:
    return (
        f"This node is used in the `{kind}` at line {line}, whose {_joined(writes)} are not "
        f"read without running the file: this drawing may lack some of its connections."
    )


def graph_entry(file_path: str, kind: str, line: int, writes: list[str]) -> dict[str, Any]:
    """The warning of the graph (in its `errors`, as a warning)."""
    return {
        "severity": "warning",
        "code": CODE,
        "message": graph_message(kind, line, writes),
        "location": {"file": file_path, "line": line},
    }
