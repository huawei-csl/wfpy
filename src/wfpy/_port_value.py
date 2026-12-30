"""A port used as the value it sends, in a workflow's body.

``if_(p.Out == "PASS")`` compares the port, not what the port sends: the body
runs once, before any node has fired, so the comparison would be one constant
for the whole run. The model has no such thing, so a comparison of a port, a
test of it as true or false and a computation with it are refused in a body,
at the person's line (`PortIsNoValue`). Outside a body (a test, a tool that
reads a graph) a port compares with another by the port it is, and is true,
as any object. ``is`` and ``is not`` ask nothing of the value and are left;
``>>`` is wfpy's.

The static readings ask the same of the source (`values_asked`).
"""

from __future__ import annotations

import ast
import sys
import sysconfig
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any, cast

#: The code of the refusal in a drawing and in an edit's reply.
CODE = "port_not_a_value"

_CURES = {
    "compared": (
        "It cannot be compared here. Let a node compare the value and send the result, "
        "and give if_() that node's port."
    ),
    "tested": (
        "It is neither true nor false here. Give if_() the port itself, or let a node test "
        "the value and send the result. To ask whether there is a port at all, write "
        "`is not None`."
    ),
    "computed with": (
        "Nothing can be computed with it here. Let a node compute with the value and send "
        "the result."
    ),
}


def port_value_message(port: str, use: str, at: dict[str, Any] | None = None) -> str:
    """The port ``port`` (``p.Out``) is ``use`` (a key of ``_CURES``) at the
    line ``at``. A run, a drawing and the sidecar's edits say this one text."""
    from wfpy.graph import seen_at

    return f"{port} is a port, not the value it sends.{seen_at(at)} {_CURES[use]}"


class PortIsNoValue(TypeError):
    """wfpy's message to the person about their workflow
    (``_validation_runtime.told_to_the_person``). ``owner`` is what the port is
    of: the node, or a control construct's id."""

    def __init__(self, message: str, owner: Any, place: dict[str, Any] | None) -> None:
        super().__init__(message)
        self.owner = owner
        self.file: str | None = (place or {}).get("file")
        self.line: int | None = (place or {}).get("line")


def persons_frame(frame: Any) -> Any:
    """The nearest frame from ``frame`` out that is the person's code: not
    wfpy's, not the standard library's; None where there is none."""
    stdlib = sysconfig.get_paths().get("stdlib") or "\0"
    while frame is not None and (
        frame.f_globals.get("__name__", "").startswith("wfpy.")
        or frame.f_code.co_filename.startswith(stdlib)
    ):
        frame = frame.f_back
    return frame


def _port_name(port: Any, frame: Any, body: Any) -> str:
    """``port`` as the code at ``frame`` calls it, or the code that called that,
    up to the workflow's body (``body``, its code)."""
    from wfpy.graph import _endpoint_text, _IfContext, _LoopContext

    owner = getattr(port, "actor_instance", None)
    if owner is not None:
        attribute = str(port.port_descriptor.attr_name or port.port_name)
    else:
        attribute = port.port_name

    def is_owner(value: object) -> bool:
        if owner is not None:
            return value is owner
        return (
            isinstance(value, (_IfContext, _LoopContext))
            and value._record.node_id == port.control_node_id
        )

    while frame is not None:
        names = [name for name, value in frame.f_locals.items() if is_owner(value)]
        if names:
            # As a node is named: by a name of no underscore first.
            return f"{min(names, key=lambda name: name.startswith('_'))}.{attribute}"
        if frame.f_code is body:
            break
        frame = frame.f_back
    return _endpoint_text(port)


def _refuse(port: Any, use: str) -> None:
    """Refuse ``port`` being ``use`` where a workflow's body is running. A graph
    that is only drawn (``WorkflowGraph.values_asked`` is a list) keeps the
    refusal and goes on, so that the drawing has the nodes that follow; not
    after a computation, whose result nothing can stand for."""
    from wfpy import _graph_context

    graph = _graph_context._current_graph
    if graph is None:
        return
    called_from = sys._getframe(2)
    frame = persons_frame(called_from) or called_from
    place = {"file": frame.f_code.co_filename, "line": frame.f_lineno}
    owner = getattr(port, "actor_instance", None)
    refused = PortIsNoValue(
        port_value_message(_port_name(port, frame, graph.builder_code), use, place),
        owner if owner is not None else port.control_node_id,
        place,
    )
    # A `while p.Out:` would ask for ever.
    if graph.values_asked is None or use == "computed with" or len(graph.values_asked) > 200:
        raise refused
    graph.values_asked.append(refused)


class NoValue:
    """What a port is asked as if it were a value. Python's own answer is
    given outside a workflow's body. A port stays without a hash."""

    def _identity(self) -> tuple[Any, ...]:
        """What makes two of its kind the same port."""
        raise NotImplementedError

    def __eq__(self, other: object) -> bool:
        _refuse(self, "compared")
        if other.__class__ is not self.__class__ or not isinstance(other, NoValue):
            return NotImplemented
        return self._identity() == other._identity()

    __hash__ = None  # type: ignore[assignment]

    def __bool__(self) -> bool:
        _refuse(self, "tested")
        return True

    def __contains__(self, item: object) -> bool:
        _refuse(self, "compared")
        if _drawn():
            return False
        raise TypeError(f"argument of type {type(self).__name__!r} is not iterable")


def _drawn() -> bool:
    from wfpy import _graph_context

    graph = _graph_context._current_graph
    return graph is not None and graph.values_asked is not None


def _ordering(self: Any, other: object) -> Any:
    _refuse(self, "compared")
    return False if _drawn() else NotImplemented


def _computation(self: Any, *other: object) -> Any:
    _refuse(self, "computed with")
    return NotImplemented


def _sign(name: str, sign: str) -> Callable[[Any], Any]:
    def asked(self: Any) -> Any:
        _refuse(self, "computed with")
        raise TypeError(f"bad operand type for {sign}: {type(self).__name__!r}")

    asked.__name__ = name
    return asked


for _name in ("lt", "le", "gt", "ge"):
    setattr(NoValue, f"__{_name}__", _ordering)
for _name in "add sub mul matmul truediv floordiv mod divmod pow lshift and or xor".split():
    setattr(NoValue, f"__{_name}__", _computation)
    setattr(NoValue, f"__r{_name}__", _computation)
for _name, _said in (
    ("neg", "unary -"), ("pos", "unary +"), ("invert", "unary ~"), ("abs", "abs()"),
):  # fmt: skip
    setattr(NoValue, f"__{_name}__", _sign(f"__{_name}__", _said))


# ── The same, read from the source ───────────────────────────────────────


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
    )


def asked(node: ast.AST, own_bool: bool = False) -> Iterator[tuple[ast.expr, str, int]]:
    """Each part of the expression ``node`` that is asked a value whenever the
    expression is evaluated, with its use (a key of ``_CURES``) and the line,
    in the order Python asks. What only some evaluations reach (the second
    part of an ``and``, a branch of an ``if else``) is left out, and what
    another object may answer for the port (``x == p.Out``). ``own_bool``: a
    ``bool`` that is not Python's."""
    if isinstance(node, (ast.Lambda, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        return
    if isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
        yield from asked(node.generators[0].iter, own_bool)
    elif isinstance(node, ast.Compare):
        left, op, right = node.left, node.ops[0], node.comparators[0]
        yield from asked(left, own_bool)
        yield from asked(right, own_bool)
        if isinstance(op, (ast.Is, ast.IsNot)):
            return
        if isinstance(op, (ast.In, ast.NotIn)):
            if not isinstance(right, (ast.List, ast.Tuple)):
                yield right, "compared", node.lineno
                return
            if not right.elts or isinstance(right.elts[0], ast.Starred):
                return
            # Each item is the left side of the comparison.
            left, right = right.elts[0], left
        yield left, "compared", node.lineno
        if isinstance(left, (ast.Constant, ast.JoinedStr)):
            yield right, "compared", node.lineno
    elif isinstance(node, ast.BoolOp):
        yield from asked(node.values[0], own_bool)
        yield node.values[0], "tested", node.lineno
    elif isinstance(node, ast.IfExp):
        yield from asked(node.test, own_bool)
        yield node.test, "tested", node.lineno
    elif isinstance(node, ast.UnaryOp):
        yield from asked(node.operand, own_bool)
        use = "tested" if isinstance(node.op, ast.Not) else "computed with"
        yield node.operand, use, node.lineno
    elif isinstance(node, ast.BinOp):
        yield from asked(node.left, own_bool)
        yield from asked(node.right, own_bool)
        if isinstance(node.op, ast.RShift):
            return
        yield node.left, "computed with", node.lineno
        # `"%s" % p.Out` writes the port's text.
        if isinstance(node.left, (ast.Constant, ast.JoinedStr)) and not (
            isinstance(node.op, ast.Mod) and _is_text(node.left)
        ):
            yield node.right, "computed with", node.lineno
    else:
        for part in ast.iter_child_nodes(node):
            yield from asked(part, own_bool)
        if isinstance(node, ast.Call) and _calls_bool(node) and not own_bool:
            yield node.args[0], "tested", node.lineno


def _calls_bool(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == "bool"
        and len(call.args) == 1
        and not isinstance(call.args[0], ast.Starred)
    )


def values_asked(
    statement: ast.stmt, own_bool: bool = False
) -> Iterator[tuple[ast.expr, str, int]]:
    """`asked` of what ``statement`` evaluates whenever a run comes to it: of
    a block, its header alone."""
    if isinstance(statement, (ast.If, ast.While, ast.Assert)):
        yield from asked(statement.test, own_bool)
        yield statement.test, "tested", statement.test.lineno
    elif isinstance(statement, (ast.For, ast.AsyncFor)):
        yield from asked(statement.iter, own_bool)
    elif isinstance(statement, (ast.With, ast.AsyncWith)):
        for item in statement.items:
            yield from asked(item.context_expr, own_bool)
    elif isinstance(statement, ast.Match):
        yield from asked(statement.subject, own_bool)
        first = statement.cases[0].pattern
        if isinstance(first, ast.MatchOr):
            first = first.patterns[0]
        if isinstance(first, ast.MatchValue):
            yield statement.subject, "compared", first.lineno
    elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)):
        if statement.value is not None:
            yield from asked(statement.value, own_bool)


def _bound_once(function: ast.AST, name: str) -> ast.expr | None:
    """What ``name`` is bound to where ``function`` binds it once, by a plain
    assignment (``p = P()``, ``p, q = P(), Q()``)."""
    from wfpy._unread_blocks import _own_parts, _times_bound

    if _times_bound(function, name) != 1:
        return None
    for part in _own_parts(function):
        if isinstance(part, ast.Assign):
            pairs = [(target, part.value) for target in part.targets]
        elif isinstance(part, ast.AnnAssign) and part.value is not None:
            pairs = [(part.target, part.value)]
        else:
            continue
        for target, value in pairs:
            if isinstance(target, ast.Name) and target.id == name:
                return value
            both = (target, value)
            if all(isinstance(side, (ast.Tuple, ast.List)) for side in both):
                names, values = (cast(ast.Tuple, side).elts for side in both)
                if len(names) == len(values) and not any(
                    isinstance(item, ast.Starred) for item in (*names, *values)
                ):
                    for item, given in zip(names, values):
                        if isinstance(item, ast.Name) and item.id == name:
                            return given
    return None


PortOf = Callable[[str, str], "tuple[str, str] | None"]


def port_read(
    expr: ast.expr | None,
    function: ast.AST,
    port_of: PortOf,
) -> tuple[str, str] | None:
    """The node and the attribute of the port the expression ``expr`` of
    ``function``'s body is, whatever the run does; None where that is not
    known. ``port_of`` answers for a node's name and an attribute."""
    for _hop in range(8):
        if isinstance(expr, ast.Name):  # `o = p.Out`
            expr = _bound_once(function, expr.id)
            continue
        if not (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)):
            return None
        name = expr.value.id
        held = _bound_once(function, name)
        if held is None:
            return None
        if isinstance(held, ast.Name):  # `q = p`
            expr = ast.Attribute(held, expr.attr, ast.Load())
            continue
        return port_of(name, expr.attr)
    return None


def refused_values(
    function: ast.FunctionDef | ast.AsyncFunctionDef,
    file: Path | str,
    port_of: PortOf,
    comes_to: Callable[[int], bool],
    own_bool: bool,
) -> list[tuple[str, int, str, ast.stmt]]:
    """Each statement of ``function``'s body that a run refuses for a port used
    as a value: the words, the line, the port's node and the statement. Of a
    statement the first use, the one a run stops at; none that only some runs
    come to (``comes_to``). ``own_bool`` as in `asked`."""
    found = []
    for statement in _own_statements(function.body):
        for expr, use, line in values_asked(statement, own_bool):
            port = port_read(expr, function, port_of)
            if port is not None and comes_to(statement.lineno):
                said = port_value_message(".".join(port), use, {"file": str(file), "line": line})
                found.append((said, line, port[0], statement))
                break
    return found


def _own_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    for statement in body:
        yield statement
        if isinstance(statement, ast.With):
            yield from _own_statements(statement.body)


def refused_value(expr: ast.expr, function: ast.AST, port_of: PortOf) -> str | None:
    """What a run would say of the expression ``expr``, written into the body
    ``function``, that uses a port as a value; None where it would not."""
    for part, use, _line in asked(expr):
        port = port_read(part, function, port_of)
        if port is not None:
            return port_value_message(".".join(port), use)
    return None
