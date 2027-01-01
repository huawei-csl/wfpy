"""A port used as the value it sends, in a workflow's body.

``if_(p.Out == "PASS")`` compares the port, not what the port sends: the body
runs once, before any node has fired, so the comparison would be one constant
for the whole run. The model has no such thing, so a comparison of a port, a
test of it as true or false and a computation with it are refused in a body,
at the person's line (`PortIsNoValue`). Outside a body (a test, a tool that
reads a graph) a port compares with another by the port it is, and is true,
as any object.

``a.Out >> b.In`` connects nothing, nor does ``b.In << a.Out``: a connection
is written with ``connect``, which is what the refusal says to write. Outside a
body it is Python's own ``TypeError``, as ``a.Out + b.In`` is.

``is`` and ``is not`` ask nothing of an object, so no run can refuse them.
Of a port only ``is None`` and ``is not None`` mean anything: ``p.Out is True``
is false for every value, which a drawing warns of (`never_the_same`).

The static readings ask the same of the source (`values_asked`), and say an
error only where a run raises it.
"""

from __future__ import annotations

import ast
import sys
import sysconfig
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple, cast

if TYPE_CHECKING:
    from wfpy import _connection_rules

#: The code of the refusal in a drawing and in an edit's reply.
CODE = "port_not_a_value"
#: And of the warning of `p.Out is True`, which runs.
SAME_CODE = "port_never_the_same"

_COMPARE = "Let a node compare the value and send the result, and give if_() that node's port."
_NONE = 'To ask whether there is a port at all, write "is not None".'
_ONE_PORT = "To ask whether both are the same port, compare their texts: str(a) == str(b)."

_CURES = {
    "compared": f"It cannot be compared here. {_COMPARE}",
    "compared with None": _NONE,
    "compared with a port": (
        "It cannot be compared here. Let a node compare the two values and send the result. "
        + _ONE_PORT
    ),
    "tested": (
        "It is neither true nor false here. Give if_() the port itself, or let a node test "
        f"the value and send the result. {_NONE}"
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


def _shift_message(
    port: str,
    sign: str,
    other: str | None,
    port_first: bool,
    sides: tuple[str | None, str | None],
    at: dict[str, Any] | None = None,
) -> str:
    """``p.Out >> q.In`` or ``q.In << p.Out`` (``sign``) at the line ``at``:
    ``port`` and ``other``, as the source writes them, ``port`` on the left
    where ``port_first``. ``other`` is None where it is no port and no name of
    the workflow's own, or where the source does not say what it is. ``sides``
    are theirs (`_side`): ends known to be the wrong way round are said the way
    that runs."""
    from wfpy.graph import seen_at

    from_port = port_first == (sign == ">>")
    gives, takes = sides if from_port else sides[::-1]
    if (gives == "in" or takes == "out") and gives != "out" and takes != "in":
        from_port = not from_port
    source, target = (port, other or "b.In") if from_port else (other or "a.Out", port)
    write = f"Write connect({source}, {target})."
    if other is None:
        does = "b.In is the port it goes into" if from_port else "a.Out is the port it comes from"
        write = f"To connect {port}, write connect({source}, {target}), where {does}."
    return f'"{sign}" connects no ports.{seen_at(at)} {write}'


def side_told(ports: Iterable[_connection_rules.PortOf], attr: str) -> str | None:
    """``in`` or ``out``: the side of a connection the port ``attr`` of
    ``ports`` stands on; None for either, or for one not among them."""
    stands = [port.stands_on() for port in ports if port.attr == attr]
    gives, takes = any(one[0] for one in stands), any(one[1] for one in stands)
    return None if gives == takes else "out" if gives else "in"


#: What `control_side` is, with the kind after it, for the ``out`` that an `if_`
#: and a `loop` had before 1.5.0: no side of a connection.
_GONE = "gone:"


def control_side(attr: str, kind: str) -> str:
    """`side_told` of a port of an `if_` or a `loop` (``kind``: ``if``, ``loop``)."""
    from wfpy._connection_rules import CONTROL_PORTS

    sides = {name: side for ports in CONTROL_PORTS.values() for name, side, _type in ports}
    return sides.get(attr, _GONE + kind)


def _gone_message(ports: Iterable[tuple[str, str | None]], at: dict[str, Any] | None) -> str | None:
    """What is said of the first of ``ports``, each a name and a side, that is
    there no more, as of a connection with it (`_connection_rules`): a cure
    that names it is refused again. None where none is."""
    from wfpy._connection_rules import no_out_refusal

    for name, side in ports:
        if side is not None and side.startswith(_GONE):
            line, file = (at or {}).get("line"), (at or {}).get("file")
            kind, construct = side.removeprefix(_GONE), name.rpartition(".")[0]
            return no_out_refusal(kind, construct, line=line, file=file)
    return None


def _side(port: object) -> str | None:
    """The side of ``port`` in the workflow's body that is running."""
    from wfpy import _graph_context
    from wfpy.graph import _ports_of, node_definition

    if not isinstance(port, NoValue):
        return None
    owner = getattr(port, "actor_instance", None)
    if owner is None:
        made = _graph_context._current_graph.control_nodes  # type: ignore[union-attr]
        record = made.get(cast(Any, port).control_node_id)
        return control_side(cast(Any, port).port_name, record.kind if record else "if")
    descriptor = cast(Any, port).port_descriptor
    attr = descriptor.attr_name or descriptor.name
    return side_told(_ports_of(node_definition(owner)), attr)


def _text_beside(frame: Any, body: Any, sign: str, port_first: bool, held: str) -> str:
    """The workflow's own port beside a port in the ``>>`` at ``frame``'s line:
    the name of the workflow's body (``body``, its code) that the line writes
    for it (``dest``), a text it makes up, else the port's own name. A name of
    a helper, or one that may be of another ``>>`` of the line, is not said."""
    from wfpy._source_text import parsed

    found, line = parsed(frame.f_code.co_filename), frame.f_lineno
    values = {**frame.f_globals, **frame.f_locals} if frame.f_code is body else {}
    written = set()
    for node in ast.walk(found[1]) if found is not None else ():
        if isinstance(node, ast.BinOp):
            sides = (node.left, node.right) if port_first else (node.right, node.left)
        elif isinstance(node, ast.AugAssign):
            sides = (node.target, node.value) if port_first else (node.value, node.target)
        else:
            continue
        # Of a chain the first alone has a port there.
        if (
            _shift_sign(node.op) == sign
            and node.lineno <= line <= (node.end_lineno or 0)
            and not isinstance(sides[0], ast.BinOp)
            and (isinstance(sides[1], ast.JoinedStr) or _is_held(sides[1], values, held))
        ):
            written.add(_own_port(sides[1]))
    said = written.pop() if len(written) == 1 else ""
    return said if 0 < len(said) <= 60 else f'"{held}"'


def _is_held(expr: ast.expr, values: dict[str, Any], held: str) -> bool:
    return isinstance(expr, ast.Name) and values.get(expr.id) is held


def _own_port(expr: ast.expr) -> str:
    """A text of the source, as ``connect`` is to be given it."""
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return f'"{expr.value}"'
    return ast.unparse(expr)


def _shift_sign(op: ast.operator) -> str | None:
    return ">>" if isinstance(op, ast.RShift) else "<<" if isinstance(op, ast.LShift) else None


def never_the_same_message(port: str, said: str, other: str | None, at: dict[str, Any]) -> str:
    """What a drawing warns of ``port`` in ``p.Out is True`` (``said`` is
    ``is`` or ``is not``), or beside the port ``other``."""
    from wfpy.graph import seen_at

    answer = "false" if said == "is" else "true"
    if other is not None:
        return (
            f"'{port} {said} {other}' is always {answer}, for one port too.{seen_at(at)} "
            f"{_ONE_PORT}"
        )
    return (
        f'{port} is a port, not the value it sends.{seen_at(at)} "{said}" is {answer} here '
        f"for every value it sends. {_COMPARE}"
    )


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


def _place_of(frame: Any, body: Any) -> Any:
    """The person's frame nearest to ``frame``, whose line is what to change;
    the workflow's body (``body``, its code) at the furthest. The code of an
    installed package is not the person's, nor what Python made with no file
    to open (the ``__eq__`` of a dataclass, a frozen module), but for a body
    that is there itself."""
    first = at = persons_frame(frame)
    while at is not None:
        file = at.f_code.co_filename
        if at.f_code is body or file == getattr(body, "co_filename", None):
            return at
        if not file.startswith("<") and not _PACKAGES.intersection(Path(file).parts):
            return at
        at = persons_frame(at.f_back)
    return first or frame


#: The folders Python's installers put packages in.
_PACKAGES = frozenset({"site-packages", "dist-packages"})


def _port_name(port: Any, frame: Any, body: Any) -> str:
    """``port`` as the code at ``frame`` calls it, or the code that called that,
    up to the workflow's body (``body``, its code). The name a comprehension
    gives its node is said only where the body has none, as every error names a
    node (`graph._name_said`)."""
    from wfpy.graph import _FRAMES_OF_THEIR_OWN, _endpoint_text, _IfContext, _LoopContext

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

    of_a_comprehension = ""
    while frame is not None:
        held = frame.f_locals
        if frame.f_code.co_name == "<module>":
            # A drawing's, where a comprehension hides the names of the body.
            held = {**frame.f_globals, **held}
        names = [name for name, value in held.items() if is_owner(value)]
        if names:
            # As a node is named: by a name of no underscore first.
            said = f"{min(names, key=lambda name: name.startswith('_'))}.{attribute}"
            if frame.f_code.co_name not in _FRAMES_OF_THEIR_OWN:
                return said
            of_a_comprehension = of_a_comprehension or said
        if frame.f_code is body:
            break
        frame = frame.f_back
    return of_a_comprehension or _endpoint_text(port)


def _refuse(port: Any, use: str, other: object = None, port_first: bool = True) -> None:
    """Refuse ``port`` being ``use`` where a workflow's body is running: a key
    of ``_CURES``, or ``>>`` or ``<<`` with ``other``. A graph that is only
    drawn (``WorkflowGraph.values_asked`` is a list) keeps the refusal and goes
    on, so that the drawing has the nodes that follow; not after a computation,
    whose result nothing can stand for."""
    from wfpy import _graph_context

    graph = _graph_context._current_graph
    if graph is None:
        return
    frame = _place_of(sys._getframe(2), graph.builder_code)
    place = {"file": frame.f_code.co_filename, "line": frame.f_lineno}
    owner = getattr(port, "actor_instance", None)
    name = _port_name(port, frame, graph.builder_code)
    beside = None
    if isinstance(other, str):
        beside = _text_beside(frame, graph.builder_code, use, port_first, other)
    if isinstance(other, NoValue):
        beside = _port_name(other, frame, graph.builder_code)
    sides = _side(port), _side(other)
    said = _gone_message(((name, sides[0]), (beside or "", sides[1])), place) or (
        port_value_message(name, use, place)
        if use in _CURES
        else _shift_message(name, use, beside, port_first, sides, place)
    )
    refused = PortIsNoValue(
        said,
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
        by = " with None" if other is None else " with a port" if isinstance(other, NoValue) else ""
        _refuse(self, f"compared{by}", other if isinstance(other, NoValue) else None)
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


class _Nothing:
    """What ``p.Out >> q.In`` gives in a graph that is only drawn: the rest of
    a chain (``p.Out >> q.In >> r.In``) is not said again, as a run stops at
    its first. What else its statement cannot do with it is left out
    (`partial._drop_what_follows`)."""

    def _itself(self, other: object) -> _Nothing:
        return self

    __rshift__ = __rrshift__ = __lshift__ = __rlshift__ = _itself

    def __repr__(self) -> str:
        return "..."  # what the drawing says of a parameter given one


def _shift(sign: str, port_first: bool) -> Callable[[Any, object], Any]:
    def asked(self: Any, other: object) -> Any:
        if isinstance(other, int):  # `p.Out >> 2` shifts a number
            _refuse(self, "computed with")
            return NotImplemented
        if isinstance(other, _Nothing):
            return other
        _refuse(self, sign, other, port_first)
        return _Nothing() if _drawn() else NotImplemented

    asked.__name__ = f"__{'' if port_first else 'r'}{'r' if sign == '>>' else 'l'}shift__"
    return asked


def _sign(name: str, sign: str) -> Callable[[Any], Any]:
    def asked(self: Any) -> Any:
        _refuse(self, "computed with")
        raise TypeError(f"bad operand type for {sign}: {type(self).__name__!r}")

    asked.__name__ = name
    return asked


for _name in ("lt", "le", "gt", "ge"):
    setattr(NoValue, f"__{_name}__", _ordering)
for _name in "add sub mul matmul truediv floordiv mod divmod pow and or xor".split():
    setattr(NoValue, f"__{_name}__", _computation)
    setattr(NoValue, f"__r{_name}__", _computation)
for _asked in (_shift(sign, first) for sign in (">>", "<<") for first in (True, False)):
    setattr(NoValue, _asked.__name__, _asked)
for _name, _said in (
    ("neg", "unary -"), ("pos", "unary +"), ("invert", "unary ~"), ("abs", "abs()"),
):  # fmt: skip
    setattr(NoValue, f"__{_name}__", _sign(f"__{_name}__", _said))


# ── The same, read from the source ───────────────────────────────────────


def _is_text(node: ast.expr) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and isinstance(node.value, (str, bytes))
    )


class Asked(NamedTuple):
    """A part of an expression that is asked a value: its use (a key of
    ``_CURES``, ``>>`` or ``<<``), the line, and what it is compared with by
    ``==``, ``!=`` or as an item of a list, or beside in a ``>>``. Of an item
    ``by_identity``: Python asks first whether the two are one object, and then
    nothing of the value. ``part_first``: the left side of a ``>>``."""

    part: ast.expr
    use: str
    line: int
    other: ast.expr | None = None
    by_identity: bool = False
    part_first: bool = True


def asked(node: ast.AST, own_bool: bool = False) -> Iterator[Asked]:
    """Each part of the expression ``node`` that is asked a value whenever the
    expression is evaluated, in the order Python asks. What only some
    evaluations reach (the second part of an ``and``, a branch of an ``if
    else``) is left out, and what another object may answer for the port
    (``x == p.Out``). ``own_bool``: a ``bool`` that is not Python's."""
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
        item = isinstance(op, (ast.In, ast.NotIn))
        if item:
            if not isinstance(right, (ast.List, ast.Tuple)):
                yield Asked(right, "compared", node.lineno)
                return
            if not right.elts:
                return
            # Each item is the left side of the comparison.
            left, right = right.elts[0], left
        equal = item or isinstance(op, (ast.Eq, ast.NotEq))
        yield Asked(left, "compared", node.lineno, right if equal else None, item)
        if isinstance(left, (ast.Constant, ast.JoinedStr)):
            yield Asked(right, "compared", node.lineno, left if equal else None, item)
    elif isinstance(node, ast.BoolOp):
        yield from asked(node.values[0], own_bool)
        yield Asked(node.values[0], "tested", node.lineno)
    elif isinstance(node, ast.IfExp):
        yield from asked(node.test, own_bool)
        yield Asked(node.test, "tested", node.lineno)
    elif isinstance(node, ast.UnaryOp):
        yield from asked(node.operand, own_bool)
        use = "tested" if isinstance(node.op, ast.Not) else "computed with"
        yield Asked(node.operand, use, node.lineno)
    elif isinstance(node, ast.BinOp):
        yield from asked(node.left, own_bool)
        yield from asked(node.right, own_bool)
        if (sign := _shift_sign(node.op)) is not None:
            yield Asked(node.left, sign, node.lineno, node.right)
            if isinstance(node.left, (ast.Constant, ast.JoinedStr)):
                yield Asked(node.right, sign, node.lineno, node.left, part_first=False)
            return
        yield Asked(node.left, "computed with", node.lineno)
        # `"%s" % p.Out` writes the port's text.
        if isinstance(node.left, (ast.Constant, ast.JoinedStr)) and not (
            isinstance(node.op, ast.Mod) and _is_text(node.left)
        ):
            yield Asked(node.right, "computed with", node.lineno)
    else:
        for part in ast.iter_child_nodes(node):
            yield from asked(part, own_bool)
        if isinstance(node, ast.Call) and _calls_bool(node) and not own_bool:
            yield Asked(node.args[0], "tested", node.lineno)


def _calls_bool(call: ast.Call) -> bool:
    return (
        isinstance(call.func, ast.Name)
        and call.func.id == "bool"
        and len(call.args) == 1
        and not isinstance(call.args[0], ast.Starred)
    )


def values_asked(statement: ast.stmt, own_bool: bool = False) -> Iterator[Asked]:
    """`asked` of what ``statement`` evaluates whenever a run comes to it: of
    a block, its header alone."""
    if isinstance(statement, (ast.If, ast.While, ast.Assert)):
        yield from asked(statement.test, own_bool)
        yield Asked(statement.test, "tested", statement.test.lineno)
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
            yield Asked(statement.subject, "compared", first.lineno, first.value)
    elif isinstance(statement, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)):
        if statement.value is not None:
            yield from asked(statement.value, own_bool)


class _Names:
    """What the names of a function are bound to and used for, read in one walk
    of it, which its tree keeps: a drawing asks of each name of each expression."""

    def __init__(self, function: ast.AST) -> None:
        from wfpy._connect_calls import own_parts, times_bound

        #: What each name bound once, by a plain assignment, is bound to
        #: (`p = P()`, `p, q = P(), Q()`).
        self.once: dict[str, ast.expr] = {}
        for part in own_parts(function):
            if isinstance(part, ast.Assign):
                pairs = [(target, part.value) for target in part.targets]
            elif isinstance(part, ast.AnnAssign) and part.value is not None:
                pairs = [(part.target, part.value)]
            else:
                continue
            for target, value in pairs:
                for name, given in _each_given(target, value):
                    if times_bound(function, name) == 1:
                        self.once.setdefault(name, given)
        #: The names of what is handed on whole (`fill(p)`, `[p, q]`), so that
        #: code which is not read may write its attributes.
        self.handed_on = _handed_on(function)

    def held(self, expr: ast.expr | None) -> ast.expr | None:
        """What ``expr`` is, through the names that hold it: the expression
        that made it, None where that is not known."""
        for _hop in range(8):
            if not isinstance(expr, ast.Name):
                return expr
            expr = self.once.get(expr.id)
        return None


def _each_given(target: ast.expr, value: ast.expr) -> Iterator[tuple[str, ast.expr]]:
    if isinstance(target, ast.Name):
        yield target.id, value
    elif isinstance(target, (ast.Tuple, ast.List)) and isinstance(value, (ast.Tuple, ast.List)):
        if len(target.elts) == len(value.elts) and not any(
            isinstance(item, ast.Starred) for item in (*target.elts, *value.elts)
        ):
            for item, given in zip(target.elts, value.elts):
                if isinstance(item, ast.Name):
                    yield item.id, given


def _handed_on(function: ast.AST) -> set[str]:
    same: list[tuple[str, str]] = []  # `q = p`: what is done to one is done to both
    read: list[ast.Name] = []
    left: set[int] = set()
    for part in ast.walk(function):
        if isinstance(part, ast.Name) and isinstance(part.ctx, ast.Load):
            read.append(part)
        elif isinstance(part, ast.Attribute):
            left.add(id(part.value))
        elif isinstance(part, ast.withitem):
            left.add(id(part.context_expr))  # `with items:`
        elif isinstance(part, ast.Assign):
            for target in part.targets:
                for name, given in _each_given(target, part.value):
                    if isinstance(given, ast.Name):
                        same.append((name, given.id))
                        left.add(id(given))
    handed = {part.id for part in read if id(part) not in left}
    while more := {
        name for pair in same if handed.intersection(pair) for name in pair if name not in handed
    }:
        handed |= more
    return handed


def _names_of(function: ast.AST) -> _Names:
    kept = function.__dict__
    if "_wfpy_port_names" not in kept:
        kept["_wfpy_port_names"] = _Names(function)
    return cast(_Names, kept["_wfpy_port_names"])


#: Of a node's name and an attribute: the node, the port's attribute and its
#: side (`side_told`); None for what is no port.
PortOf = Callable[[str, str], "tuple[str, str, str | None] | None"]


def port_read(
    expr: ast.expr | None,
    function: ast.AST,
    port_of: PortOf,
) -> tuple[str, str, str | None] | None:
    """The node, the attribute and the side of the port the expression ``expr`` of
    ``function``'s body is, whatever the run does; None where that is not
    known. ``port_of`` answers for a node's name and an attribute."""
    names = _names_of(function)
    expr = names.held(expr)  # `o = p.Out`
    if not (isinstance(expr, ast.Attribute) and isinstance(expr.value, ast.Name)):
        return None
    name, made = expr.value.id, names.once.get(expr.value.id)
    for _hop in range(8):
        if not isinstance(made, ast.Name):
            break
        name, made = made.id, names.once.get(made.id)  # `q = p`
    if made is None or isinstance(made, ast.Name) or name in names.handed_on:
        return None
    return port_of(name, expr.attr)


def _words_of(
    ask: Asked,
    port: tuple[str, str, str | None],
    function: ast.AST,
    port_of: PortOf,
    at: dict[str, Any] | None = None,
) -> str:
    """What a run says of ``ask``, the port ``port``: what it is compared with,
    or beside in a ``>>``, says what to write."""
    name, use = ".".join(port[:2]), ask.use
    held = _names_of(function).held(ask.other)
    other = port_read(held, function, port_of)
    ends = [port] if other is None else [port, other]
    if (said := _gone_message(((".".join(end[:2]), end[2]) for end in ends), at)) is not None:
        return said
    if ask.other is None:
        return port_value_message(name, use, at)
    value = held.value if isinstance(held, ast.Constant) else ...
    if use in _CURES:
        by = " with None" if value is None else " with a port" if other is not None else ""
        return port_value_message(name, f"{use}{by}", at)
    if _is_a_whole_number(held):
        return port_value_message(name, "computed with", at)
    beside = ".".join(other[:2]) if other is not None else None
    if held is not None and _is_text(held) and not isinstance(value, bytes):
        beside = _own_port(ask.other)
    sides = port[2], other[2] if other is not None else None
    return _shift_message(name, use, beside, ask.part_first, sides, at)


def _is_a_whole_number(expr: ast.expr | None) -> bool:
    if isinstance(expr, ast.UnaryOp) and not isinstance(expr.op, ast.Not):
        return _is_a_whole_number(expr.operand)  # `-1`
    return isinstance(expr, ast.Constant) and isinstance(expr.value, int)


def _one_object(ask: Asked, function: ast.AST) -> bool:
    """Whether Python finds the two sides to be one object, and asks no more
    (`o in [o]`)."""
    if not (ask.by_identity and isinstance(ask.part, ast.Name) and isinstance(ask.other, ast.Name)):
        return False
    names = _names_of(function)
    return ask.part.id == ask.other.id or names.held(ask.part) is names.held(ask.other)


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
        for ask in values_asked(statement, own_bool):
            port = port_read(ask.part, function, port_of)
            if port is not None and _one_object(ask, function):
                continue
            if port is not None and comes_to(statement.lineno):
                at = {"file": str(file), "line": ask.line}
                said = _words_of(ask, port, function, port_of, at)
                found.append((said, ask.line, port[0], statement))
                break
    return found


def never_the_same(
    function: ast.AST, file: Path | str, port_of: PortOf
) -> list[tuple[str, int, str, ast.stmt]]:
    """Each ``p.Out is True`` of ``function``'s body, whichever way a run goes,
    as `refused_values` gives a refusal: the comparison has one answer for
    every value, and no run can say so. ``o is o`` is left, and what may be
    None."""
    found = []
    todo = [(statement, statement) for statement in getattr(function, "body", [])]
    while todo:
        node, statement = todo.pop()
        for part in ast.iter_child_nodes(node):
            todo.append((part, part if isinstance(part, ast.stmt) else statement))
        for first, other, said, line in _asked_by_identity(node):
            port, second = (port_read(side, function, port_of) for side in (first, other))
            if port is None or (second is None and not _is_a_value(other)):
                continue
            # Each `p.Out` is an object of its own.
            if second is not None and not (
                isinstance(first, ast.Attribute) or isinstance(other, ast.Attribute)
            ):
                continue
            beside = ".".join(second[:2]) if second is not None else None
            at = {"file": str(file), "line": line}
            said = never_the_same_message(".".join(port[:2]), said, beside, at)
            found.append((said, line, port[0], statement))
    return sorted(found, key=lambda one: one[1])


def _asked_by_identity(node: ast.AST) -> Iterator[tuple[ast.expr, ast.expr, str, int]]:
    if isinstance(node, ast.Compare):
        sides = [node.left, *node.comparators]
        for op, left, right in zip(node.ops, sides, sides[1:]):
            if isinstance(op, (ast.Is, ast.IsNot)):
                said = "is" if isinstance(op, ast.Is) else "is not"
                yield left, right, said, node.lineno
                if _is_a_value(left):
                    yield right, left, said, node.lineno
    elif isinstance(node, ast.Match):
        for pattern in (case.pattern for case in node.cases):
            if isinstance(pattern, ast.MatchSingleton):  # `case True:`
                yield node.subject, ast.Constant(pattern.value), "is", pattern.lineno


def _is_a_value(node: ast.expr) -> bool:
    return isinstance(node, ast.JoinedStr) or (
        isinstance(node, ast.Constant) and node.value is not None
    )


def _own_statements(body: list[ast.stmt]) -> Iterator[ast.stmt]:
    for statement in body:
        yield statement
        if isinstance(statement, ast.With):
            yield from _own_statements(statement.body)


def refused_value(
    expr: ast.expr, function: ast.AST, port_of: Callable[[], PortOf], own_bool: bool
) -> str | None:
    """What a run would say of the expression ``expr``, written into the body
    ``function``, that uses a port as a value; None where it would not.
    ``port_of`` draws the workflow, so it is called only for a part that is an
    attribute of what the body makes."""
    for ask in asked(expr, own_bool):
        if port_read(ask.part, function, lambda *port: (*port, None)) is None or _one_object(
            ask, function
        ):
            continue
        read = port_of()
        port = port_read(ask.part, function, read)
        if port is not None:
            return _words_of(ask, port, function, read)
    return None
