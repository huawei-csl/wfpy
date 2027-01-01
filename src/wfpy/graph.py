"""wfpy.graph — WorkflowGraph builder and connect() wiring API."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import inspect
import weakref

from wfpy import _connection_rules, _graph_context
from wfpy._connection_rules import CONTROL_PORTS, FROM_ELSE, FROM_THEN, RESULT
from wfpy._node_names import BodyNames, frame_position, numbered_on
from wfpy._node_rules import NodeRuleBroken, check_node
from wfpy._port_types import Names, names_where, read
from wfpy._port_value import NoValue, PortIsNoValue, persons_frame
from wfpy.core import TaskMeta, WorkflowDef, declared_port_exts
from wfpy.types import PortInstance

__all__ = [
    "connect",
    "if_",
    "loop",
    "WorkflowGraph",
    "Connection",
    "ControlPortInstance",
    "export_graph_json",
]


def _instance_type_name(instance: Any) -> str:
    return str(getattr(instance, "_wfpy_class_name", type(instance).__name__))


def _caller_outside_wfpy() -> dict[str, Any] | None:
    """File and line of the nearest caller that is not wfpy itself: the
    workflow line that created an instance, wherever wfpy registers it."""
    frame = inspect.currentframe()
    try:
        while frame is not None:
            module = frame.f_globals.get("__name__", "")
            if module != "wfpy" and not module.startswith("wfpy."):
                return {"file": frame.f_code.co_filename, "line": frame.f_lineno}
            frame = frame.f_back
        return None
    finally:
        del frame


def _definition_location(definition: Any) -> dict[str, Any]:
    """File and line of a class's or function's own ``class`` / ``def``
    statement.

    Not the line ``inspect.getsourcelines`` starts at, which for a decorated
    definition is its first decorator: the IDE resolves "go to source" from
    the line it is given, and on ``@viewer(...)`` that resolves to wfpy's
    ``viewer`` rather than the class it decorates.

    Before Python 3.13 ``inspect`` finds a class by parsing its whole file,
    at each call: called for every node a workflow makes, that took a
    builder in a long file seconds before its first firing. There a class
    is read from the parse of its file that ``types.extract_ports`` keeps
    (`types._class_in_file`, the statement ``inspect`` finds), made once
    for each version of the file. From 3.13 a class records its line.
    """
    import ast
    import sys
    import textwrap

    file = inspect.getsourcefile(definition) or ""
    if sys.version_info < (3, 13) and isinstance(definition, type) and file:
        from wfpy.types import _class_in_file

        found = _class_in_file(definition, file)
        if found is not None:
            return {"file": file, "line": found.lineno}
    lines, start = inspect.getsourcelines(definition)
    try:
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except SyntaxError:
        return {"file": file, "line": start}
    statement = tree.body[0] if tree.body else None
    if isinstance(statement, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        return {"file": file, "line": start + statement.lineno - 1}
    return {"file": file, "line": start}


def in_two_branches(one: Sequence[str], other: Sequence[str]) -> tuple[str, bool] | None:
    """The ``if_`` in the two branches of which two nodes are, of which a run
    takes one, and whether the first node is in its ``then``: ``one`` and
    ``other`` are the blocks each is in, the outermost first, each the
    construct's name and its branch (``i:then``)."""
    for first, second in zip(one, other):
        if first != second:
            construct, _, branch = first.rpartition(":")
            if construct and construct == second.rpartition(":")[0]:
                return construct, branch.rpartition("-")[2] == "then"
            return None
    return None


def second_producer_refusal(
    port: str,
    first: str,
    second: str,
    into: str,
    *,
    branches: tuple[str, bool] | None = None,
    lines: Iterable[int | None] = (),
    file: str | None = None,
) -> str:
    """Why a port with a connection into it takes no other: ``port`` the one
    they go into (``t.In``, or the workflow's own output as ``"Out"``),
    ``first`` the producer connected first and ``second`` the other
    (``a.Out``, or a boundary input as ``"A"``), ``into`` what the port is of:
    ``node``, ``output`` (the workflow's own) or ``control`` (an ``if_``'s
    ``cond``, a ``loop``'s ``iter``). ``branches`` is `in_two_branches` of the
    two producers, with the ``if_``'s name: it has a port for each of its
    branches, and gives on one what the branch that ran gives. ``lines`` are
    those of the two ``connect()`` calls and ``file`` the file they are in, as
    far as known. A run, a drawing and the sidecar's ``connect`` say this one
    text."""
    known = list(dict.fromkeys(line for line in lines if isinstance(line, int)))
    where = ""
    if known:
        where = "line " + str(known[0]) if len(known) == 1 else f"lines {known[0]} and {known[1]}"
        where = f" See {where}{f' of {Path(file).name}' if file else ''}."
    merge = "a node that merges them in front of"
    owner = port.split(".", 1)[0]
    if branches is not None:
        name, first_in_then = branches
        one, other = (FROM_THEN, FROM_ELSE) if first_in_then else (FROM_ELSE, FROM_THEN)
        write = (
            f"They are in the two branches of {name}: connect {first} to {name}.{one}, {second} "
            f"to {name}.{other}, and {name}.{RESULT} to {port}."
        )
    elif into == "output":
        write = f"Give the workflow an output for each, or put {merge} {port}."
    elif into == "control":
        write = f"Put {merge} {owner}."
    else:
        write = f"Give {owner} an input port for each, or put {merge} it."
    return (
        f"{second} cannot go into {port}: {first} is already connected to it.{where} "
        f"Only one connection can go into a port. {write}"
    )


class ConnectionRefused(ValueError):
    """A workflow refused as it is built, for a connection its body makes.
    ``code`` is the rule it breaks (`_connection_rules`, or `SECOND_PRODUCER`),
    ``file`` and ``line`` are the ``connect()``'s, the later one's of two, and
    ``graph`` is the graph as the body made it, which a drawing shows with the
    error on it (``partial.build_partial_graph``)."""

    def __init__(
        self, message: str, graph: WorkflowGraph, connection: Connection, code: str
    ) -> None:
        super().__init__(message)
        self.graph = graph
        self.code = code
        place = _said_at(connection)
        self.file: str | None = place.get("file")
        self.line: int | None = place.get("line")


#: The code of a second producer into one port (`second_producer_refusal`).
SECOND_PRODUCER = "second_producer"


def _endpoint_key(endpoint: Any) -> tuple[Any, ...]:
    """What makes two ends of a connection the same port."""
    if isinstance(endpoint, str):
        return ("workflow", endpoint)
    if isinstance(endpoint, ControlPortInstance):
        return ("control", endpoint.control_node_id, endpoint.port_name)
    owner = getattr(endpoint, "actor_instance", None)
    if owner is not None:
        return ("port", id(owner), endpoint.port_name)
    return ("other", id(endpoint))


def _endpoint_text(endpoint: Any, control_names: dict[str, str] | None = None) -> str:
    """A connection's end as the ``connect()`` call writes it: a control
    construct by the name the body binds it to (``control_names``, by node
    id), else by its label (``loop``, ``loop_1``)."""
    if isinstance(endpoint, str):
        return f'"{endpoint}"'
    if isinstance(endpoint, ControlPortInstance):
        name = (control_names or {}).get(endpoint.control_node_id) or endpoint.control_name
        return f"{name}.{endpoint.port_name}"
    if isinstance(endpoint, PortInstance):
        name = getattr(endpoint.actor_instance, "_wfpy_instance_name", "") or "?"
        descriptor = endpoint.port_descriptor
        return f"{name}.{descriptor.attr_name or descriptor.name}"
    return repr(endpoint)


def warn_unfed_constructs(graph: WorkflowGraph, module: str | None = None) -> None:
    """Warn of each ``if_()`` and ``loop()`` with nothing to read, which does
    nothing, and of each ``result`` that no branch gives anything to, and keep
    it for the drawing (``ControlNodeRecord.notices``). Called once the builder
    has returned, when the constructs have the names the workflow's locals give
    them.

    ``module`` is the name of the module of the workflow's function, whose
    registry counts the warning as one raised there would be."""
    import sys
    import warnings

    def warn(
        made: ControlNodeRecord, code: str, message: str, where: dict[str, Any] | None
    ) -> None:
        notice: dict[str, Any] = {"severity": "warning", "code": code, "message": message}
        if where:
            notice["location"] = dict(where)
        made.notices.append(notice)
        file, line = (where or {}).get("file"), (where or {}).get("line")
        if not isinstance(file, str) or not isinstance(line, int):
            warnings.warn(message, UserWarning, stacklevel=3)
            return
        module_globals = getattr(sys.modules.get(module or ""), "__dict__", None)
        warnings.warn_explicit(
            message,
            UserWarning,
            file,
            line,
            module=module,
            registry=(
                module_globals.setdefault("__warningregistry__", {})
                if isinstance(module_globals, dict)
                else None
            ),
        )

    fed = {_construct_fed(conn) for conn in graph.connections}
    for node_id, made in graph.control_nodes.items():
        if made.empty and node_id not in fed:
            name = graph.control_local_names.get(node_id, made.name)
            warn(made, "no_source", no_source_notice(made.kind, name), made.source)
    given = {
        conn.to_port.control_node_id
        for conn in graph.connections
        if isinstance(conn.to_port, ControlPortInstance)
        and conn.to_port.port_name in (FROM_THEN, FROM_ELSE)
    }
    for conn in graph.connections:
        port = conn.from_port
        if not isinstance(port, ControlPortInstance) or port.port_name != RESULT:
            continue
        if port.control_node_id not in given:
            given.add(port.control_node_id)
            made = graph.control_nodes[port.control_node_id]
            name = graph.control_local_names.get(made.node_id, made.name)
            warn(made, "no_branch", no_branch_notice(name), _said_at(conn))


def _said_at(conn: Connection) -> dict[str, Any]:
    """Where a connection is said to be written: the line of its
    ``connect()``, a helper's at the line of the body's call."""
    return conn.called_at or conn.source or {}


@dataclasses.dataclass(frozen=True)
class RefusedConnection:
    """A connection of a graph that a rule forbids: the rule's code and what
    wfpy says of it. ``connection`` is an edge of the graph, or the later one
    of two that join the same ports, which is none (``edge`` is the first)."""

    connection: Connection
    code: str
    message: str
    edge: Connection


def refused_connections(graph: WorkflowGraph) -> list[RefusedConnection]:
    """Each connection of *graph* that a rule forbids, in the order the body
    makes them: one that `_connection_rules.refusal` refuses for its two ends,
    one into a port that has a producer already, whatever has the port (a node
    of any kind, an ``if_``'s ``cond``, a ``loop``'s ``iter``, an output of the
    workflow itself), and, after those, one of two ports already joined. Every
    connection of a graph is here, however it was made: they all go through
    `WorkflowGraph.add_connection`."""

    def names(endpoint: Any) -> str:
        return _endpoint_text(endpoint, graph.control_local_names)

    first: dict[tuple[Any, ...], Connection] = {}
    found: list[RefusedConnection] = []
    ends = _Ends(graph)
    for conn in graph.connections:
        at = _said_at(conn)
        source = ends.of(conn.from_port, True)
        said = _connection_rules.refusal(
            source,
            ends.of(conn.to_port, False),
            line=at.get("line"),
            file=at.get("file"),
        )
        # By what the ends are, never by their text: two nodes may be
        # written alike (one name bound twice).
        earlier = first.setdefault(_endpoint_key(conn.to_port), conn)
        if said is not None:
            found.append(RefusedConnection(conn, *said, conn))
            continue
        if earlier is conn:
            continue
        if isinstance(conn.to_port, str):
            into = "output"
        else:
            into = "control" if isinstance(conn.to_port, ControlPortInstance) else "node"
        before = _said_at(earlier)
        same_file = before.get("file") == at.get("file")
        apart = in_two_branches(ends.of(earlier.from_port, True).scopes, source.scopes)
        if apart is not None:
            made = graph.control_nodes[apart[0]]
            apart = graph.control_local_names.get(made.node_id, made.name), apart[1]
        message = second_producer_refusal(
            names(conn.to_port),
            names(earlier.from_port),
            names(conn.from_port),
            into,
            branches=apart,
            lines=(before.get("line") if same_file else None, at.get("line")),
            file=at.get("file"),
        )
        found.append(RefusedConnection(conn, SECOND_PRODUCER, message, conn))
    for kept, again in graph.duplicate_connections:
        at, before = _said_at(again), _said_at(kept)
        same_file = before.get("file") == at.get("file")
        message = _connection_rules.duplicate_refusal(
            names(again.from_port),
            names(again.to_port),
            lines=(before.get("line") if same_file else None, at.get("line")),
            file=at.get("file"),
        )
        found.append(RefusedConnection(again, _connection_rules.DUPLICATE, message, kept))
    return found


class _Ends:
    """The ends of the connections of a graph as `_connection_rules` reads them,
    each node's ports read once."""

    def __init__(self, graph: WorkflowGraph) -> None:
        self.graph = graph
        self.scopes = {id(record.instance): record.scope_id for record in graph.actors.values()}
        self._ports: dict[int, list[_connection_rules.PortOf]] = {}
        self._own = [
            {
                name: (read(declared, names=names), graph.port_exts.get((side, name), ""))
                for name, declared, names in _boundary(graph.definition, ports)
            }
            for side, ports in (("in", graph.input_names), ("out", graph.output_names))
        ]

    def of(self, endpoint: Any, giving: bool) -> _connection_rules.End:
        """One end: the source where ``giving``, else the target."""
        graph = self.graph
        if isinstance(endpoint, str):
            return _connection_rules.end_of_workflow(endpoint, giving, *self._own)
        if isinstance(endpoint, ControlPortInstance):
            record = graph.control_nodes[endpoint.control_node_id]
            name = endpoint.port_name
            text = _endpoint_text(endpoint, graph.control_local_names)
            return _connection_rules.end_of_control(
                text,
                text.removesuffix(f".{name}"),
                name,
                record.kind,
                _blocks(graph, record.parent_scope_id),
                {name: _block(graph.scopes[scope]) for name, scope in record.scopes.items()},
            )
        instance, port = endpoint.actor_instance, endpoint.port_descriptor
        meta = node_definition(instance)
        if id(meta) not in self._ports:
            self._ports[id(meta)] = _ports_of(meta)
        return _connection_rules.end_of_node(
            getattr(instance, "_wfpy_instance_name", "") or "?",
            port.attr_name or port.name or "",
            giving,
            self._ports[id(meta)],
            _blocks(graph, self.scopes.get(id(instance))),
        )


def _ports_of(meta: Any) -> list[_connection_rules.PortOf]:
    """The ports of a node made of ``meta``, a nested workflow's or a class's;
    none of anything else."""
    if isinstance(meta, WorkflowDef):
        # Its port is the one of its name, on either side.
        exts = declared_port_exts(meta)
        return [
            _connection_rules.PortOf(
                name, side, read(declared, names=names), ext=exts.get((side, name), "")
            )
            for side, ports in (("in", meta.input_names), ("out", meta.output_names))
            for name, declared, names in _boundary(meta, ports)
        ]
    if not isinstance(meta, TaskMeta):
        return []
    return [
        _connection_rules.PortOf(
            attr,
            pd.direction,
            read(pd.port_type, names=names_where(_writer_of(meta.cls, attr))),
            pd.name or attr,
            pd.either_side,
            pd.ext,
        )
        for attr, pd in meta.ports.items()
        if attr == (pd.attr_name or attr)  # not again by another attribute
    ]


def _boundary(
    definition: WorkflowDef | None, ports: dict[str, Any]
) -> Iterable[tuple[str, Any, Names]]:
    """Each of ``ports``, the inputs or the outputs of the workflow
    ``definition``, with its type and with what the names of a type written as
    text stand for, where it is declared."""
    made = definition.builder_fn or definition.cls if definition is not None else None
    declared = definition.ports if definition is not None else {}
    attrs = {pd.name or attr: attr for attr, pd in declared.items()}
    for name, port_type in (ports or {}).items():
        by = _writer_of(made, attrs[name]) if name in attrs else made
        yield name, port_type, names_where(by)


def _writer_of(cls: Any, attr: str) -> Any:
    """The class whose body declares port ``attr`` of ``cls``: its ``Ports``, or
    the one that inherits it from."""
    classes = getattr(getattr(cls, "Ports", None), "__mro__", ())
    return next((klass for klass in classes if attr in vars(klass)), cls)


def _blocks(graph: WorkflowGraph, scope: str | None) -> tuple[str, ...]:
    """``scope`` and those it is in, the workflow's own first: each construct's
    by the construct's id and its branch, as `in_two_branches` reads them."""
    chain: list[str] = []
    while scope is not None and (held := graph.scopes.get(scope)) is not None:
        chain.insert(0, _block(held))
        scope = held.parent_id
    return tuple(chain)


def _block(scope: ScopeRecord) -> str:
    return f"{scope.control_node_id}:{scope.kind}" if scope.control_node_id else scope.id


def refuse_connections(graph: WorkflowGraph) -> None:
    """Refuse a workflow whose body makes a connection a rule forbids, in the
    words of the first (`refused_connections`). Called once the builder has
    returned, when the nodes have the names the workflow's locals give them."""
    for refused in refused_connections(graph):
        raise ConnectionRefused(refused.message, graph, refused.connection, refused.code)


@dataclasses.dataclass
class Connection:
    """A single connection (edge) between two ports."""

    from_port: PortInstance | ControlPortInstance | str  # str = workflow-level input port name
    to_port: PortInstance | ControlPortInstance | str  # str = workflow-level output port name
    scope_id: str = "scope:root"
    source: dict[str, Any] | None = None
    # For a `connect()` written in a helper the workflow's body calls, the
    # line of that call in the body, which a refusal names
    # (`refused_connections`): the helper's own line is the same for each call.
    called_at: dict[str, Any] | None = None


@dataclasses.dataclass(eq=False)
class ControlPortInstance(NoValue):
    """A reference to a control node port (if/loop), no value in a body as a
    ``PortInstance`` is none."""

    control_node_id: str
    control_name: str
    port_name: str

    def __repr__(self) -> str:
        return f"ControlPortInstance({self.control_name}.{self.port_name})"

    def _identity(self) -> tuple[Any, ...]:
        return self.control_node_id, self.control_name, self.port_name


@dataclasses.dataclass
class ActorRecord:
    """An actor instance registered in a workflow graph."""

    instance_name: str
    instance: Any  # the @task/@tool/@agent decorated object
    meta: Any  # TaskMeta from the instance
    scope_id: str = "scope:root"
    # Where the workflow's body was when the node was made: the line, and
    # from 3.11 the column (`_node_names.frame_position`); the rule of its
    # name reads the statement there (`WorkflowGraph.name_from_the_body`).
    made_at: tuple[int, int | None] | None = None


@dataclasses.dataclass
class ScopeRecord:
    """A scope in the workflow graph (root, if-then, if-else, loop-body)."""

    id: str
    kind: str
    parent_id: str | None = None
    control_node_id: str | None = None


@dataclasses.dataclass
class ControlNodeRecord:
    """A control-flow node (if/loop) registered in the graph."""

    node_id: str
    kind: str  # "if" | "loop"
    name: str
    parent_scope_id: str
    condition: Any | None = None
    iterable: Any | None = None
    scopes: dict[str, str] = dataclasses.field(default_factory=dict)
    made_at: tuple[int, int | None] | None = None
    #: The line of its `if_()` or `loop()` call, and that of the connection
    #: into it with its producer as the source writes it (``p.Out``), for the
    #: words of a refusal.
    source: dict[str, Any] | None = None
    fed_at: dict[str, Any] | None = None
    fed_by: str = ""
    #: Whether its call gives it nothing at all (``if_()``; ``if_(None)`` does).
    empty: bool = False
    #: What a run warns of it (`warn_unfed_constructs`), as a drawing says it on
    #: its node: none before the body has returned, when it may still be fed.
    notices: list[dict[str, Any]] = dataclasses.field(default_factory=list)


class WorkflowGraph:
    """Collects actor instances and connections during workflow construction.

    The graph is populated by ``connect()`` calls (and actor instantiation)
    inside a ``@workflow``-decorated function body, while the graph is the
    active ``_graph_context._current_graph``.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.factory_name: str | None = None
        # The workflow this is the graph of, where a run builds it: the types
        # of its ports are read where it is written (`_boundary`).
        self.definition: WorkflowDef | None = None
        # The workflow function a factory built, for the factory's signature.
        self.factory_builder: Any = None
        self.factory_parameters: list[dict[str, Any]] = []
        # The declared `@workflow(inputs=, outputs=)` ports and where each is
        # written, by its side (`in`, `out`) and its name, which an input and
        # an output may share; the runner fills them from the WorkflowDef.
        self.input_names: dict[str, Any] = {}
        self.output_names: dict[str, Any] = {}
        self.port_sources: dict[tuple[str, str], dict[str, Any]] = {}
        # The code of the workflow's builder, whose frame names the line of a
        # helper's call (`Connection.called_at`); None for a class workflow.
        self.builder_code: Any = None
        # The name the workflow's body binds each control construct to
        # (`l = loop(...)`), by its node id: what a warning calls it.
        self.control_local_names: dict[str, str] = {}
        # The extension of each boundary port that declares one
        # (`core.declared_port_exts`), said as the port's `ext` in the export.
        self.port_exts: dict[tuple[str, str], str] = {}
        self.actors: dict[str, ActorRecord] = {}
        self.connections: list[Connection] = []
        # Each `connect()` of two ports already joined, with the connection
        # that joined them first (`add_connection`): never a second edge, and
        # refused once the builder has returned (`refused_connections`).
        self.duplicate_connections: list[tuple[Connection, Connection]] = []
        # A drawing's: each node whose class a run refuses, kept with what is
        # wrong with it. None for a graph that is to run, which raises it.
        self.refused: list[tuple[Any, NodeRuleBroken]] | None = None
        # For a drawing, which replays the body (`partial`), each port the body
        # used as a value; None where that is refused (`_port_value`).
        self.values_asked: list[PortIsNoValue] | None = None
        self.scopes: dict[str, ScopeRecord] = {}
        self.control_nodes: dict[str, ControlNodeRecord] = {}
        self._creation_order: list[tuple[str, str]] = []
        # Track auto-naming counters
        self._name_counters: dict[str, int] = {}
        self._control_counters: dict[str, int] = {}
        self._id_counter = 0

        root_id = "scope:root"
        self.scopes[root_id] = ScopeRecord(id=root_id, kind="root", parent_id=None)
        self._scope_stack: list[str] = [root_id]

    # ── Scope management ──────────────────────────────────────────────────

    def _new_id(self, prefix: str) -> str:
        self._id_counter += 1
        return f"{prefix}:{self._id_counter}"

    @property
    def current_scope_id(self) -> str:
        return self._scope_stack[-1]

    def push_scope(self, scope_id: str) -> None:
        if scope_id not in self.scopes:
            raise KeyError(f"Unknown scope_id: {scope_id}")
        self._scope_stack.append(scope_id)

    def pop_scope(self) -> None:
        if len(self._scope_stack) <= 1:
            raise RuntimeError("Cannot pop root scope")
        self._scope_stack.pop()

    def register_scope(
        self,
        kind: str,
        parent_id: str | None = None,
        control_node_id: str | None = None,
    ) -> str:
        scope_id = self._new_id("scope")
        self.scopes[scope_id] = ScopeRecord(
            id=scope_id,
            kind=kind,
            parent_id=parent_id,
            control_node_id=control_node_id,
        )
        return scope_id

    def rename_control_node(self, node_id: str, new_name: str) -> None:
        """Name control construct ``node_id`` as the body binds it
        (``l2 = loop(...)``), as a node is named by its local: in the
        warnings, the leftovers, the queue ids and the run's records alike.
        Kept as made where another node or construct has the name."""
        record = self.control_nodes.get(node_id)
        if record is None or not new_name or record.name == new_name:
            return
        if new_name in self.actors or any(r.name == new_name for r in self.control_nodes.values()):
            return
        record.name = new_name

    def register_control_node(
        self,
        kind: str,
        name: str = "",
        *,
        condition: Any | None = None,
        iterable: Any | None = None,
    ) -> ControlNodeRecord:
        parent_scope_id = self.current_scope_id
        counter = self._control_counters.get(kind, 0)
        self._control_counters[kind] = counter + 1
        node_name = name or (f"{kind}_{counter}" if counter > 0 else kind)
        node_id = self._new_id("control")
        record = ControlNodeRecord(
            node_id=node_id,
            kind=kind,
            name=node_name,
            parent_scope_id=parent_scope_id,
            condition=condition,
            iterable=iterable,
        )
        record.made_at = self._body_position()
        self.control_nodes[node_id] = record
        self._creation_order.append(("control", node_id))
        return record

    def _body_position(self) -> tuple[int, int | None] | None:
        """Where the workflow's body is now (`ActorRecord.made_at`): the
        frame of its builder, of a helper's call where a helper made the
        node; ``None`` outside a builder."""
        if self.builder_code is None:
            return None
        frame = inspect.currentframe()
        try:
            while frame is not None:
                if frame.f_code is self.builder_code:
                    return frame_position(frame)
                frame = frame.f_back
            return None
        finally:
            del frame

    def name_from_the_body(self, held: dict[str, Any], body: BodyNames | None) -> None:
        """Name each node and control construct as the body does
        (`_node_names`), from ``held``, the builder's locals at its return,
        and ``body``, the rule's reading of its text (``None`` where the text
        is not there: the first of the locals that holds it is taken). Every
        node keeps its place."""
        holders: dict[int, list[str]] = {}
        for name, value in held.items():
            if not name or name.startswith("_"):
                continue
            try:
                if node_definition(value) is not None:
                    holders.setdefault(id(value), []).append(name)
                    continue
                record = getattr(value, "_record", None)
            except Exception:
                continue
            if isinstance(record, ControlNodeRecord):
                holders.setdefault(id(record), []).append(name)
        chosen: dict[tuple[str, str], str] = {}
        for kind, ident in self._creation_order:
            made: ActorRecord | ControlNodeRecord | None = (
                self.actors.get(ident) if kind == "actor" else self.control_nodes.get(ident)
            )
            if made is None:
                continue
            names = holders.get(
                id(made.instance) if isinstance(made, ActorRecord) else id(made), []
            )
            picked = (
                (names[0] if names else None) if body is None else body.chosen(made.made_at, names)
            )
            if picked:
                chosen[(kind, ident)] = picked
        # A name the body writes wins: a node left with the name it was
        # made with, which another node now takes, is numbered on.
        taken = set(chosen.values())
        final: dict[tuple[str, str], str] = {}
        for kind, ident in self._creation_order:
            if (kind, ident) in chosen:
                final[(kind, ident)] = chosen[(kind, ident)]
                continue
            if kind == "actor" and ident in self.actors:
                rec = self.actors[ident]
                type_name, counters = _type_name(rec.instance), self._name_counters
            elif kind == "control" and ident in self.control_nodes:
                record = self.control_nodes[ident]
                ident_name, type_name, counters = record.name, record.kind, self._control_counters
                final[(kind, ident)] = numbered_on(ident_name, type_name, counters, taken)
                taken.add(final[(kind, ident)])
                continue
            else:
                continue
            final[(kind, ident)] = numbered_on(ident, type_name, counters, taken)
            taken.add(final[(kind, ident)])
        table: list[tuple[str, ActorRecord]] = []
        order: list[tuple[str, str]] = []
        for kind, ident in self._creation_order:
            name = final.get((kind, ident), ident)
            if kind == "actor" and ident in self.actors:
                rec = self.actors[ident]
                rec.instance_name = name
                try:
                    rec.instance._wfpy_instance_name = name
                except Exception:
                    pass
                table.append((name, rec))
                order.append((kind, name))
            else:
                if ident in self.control_nodes:
                    self.control_nodes[ident].name = name
                    if (kind, ident) in chosen:
                        self.control_local_names[ident] = name
                order.append((kind, ident))
        # Any node made outside the order (none is) keeps its name and place.
        listed = {id(rec) for _name, rec in table}
        table += [(name, rec) for name, rec in self.actors.items() if id(rec) not in listed]
        self.actors.clear()
        self.actors.update(table)
        self._creation_order = order

    # ── Actor registration ───────────────────────────────────────────────

    def register_actor(self, instance: Any, explicit_name: str = "") -> str:
        """Register an actor instance and return its assigned name. A node
        belongs to one graph, the one it is registered in first: the graph
        being built when it was made (`_GraphOwner`). One whose class no run
        could follow is refused (`_node_rules.check_node`), or, in a drawing,
        kept with what is wrong with it (``refused``)."""
        owner = _owner_of(instance)
        if owner is not None and owner.graph() is not self:
            raise TypeError(_foreign_node_message(instance, owner, self, None, None))
        definition_of = node_definition(instance)
        meta = definition_of if isinstance(definition_of, TaskMeta) else None
        wf_def = definition_of if isinstance(definition_of, WorkflowDef) else None
        if owner is None:
            try:
                instance._wfpy_graph = _GraphOwner(self)
            except Exception:
                pass

        type_name = _type_name(instance)
        if explicit_name:
            name = explicit_name
        else:
            # Auto-name: lowercase type + counter
            counter = self._name_counters.get(type_name, 0)
            self._name_counters[type_name] = counter + 1
            name = f"{type_name.lower()}_{counter}" if counter > 0 else type_name.lower()

        instance._wfpy_instance_name = name

        definition: Any = None
        if meta is not None:
            self.actors[name] = ActorRecord(
                instance_name=name,
                instance=instance,
                meta=meta,
                scope_id=self.current_scope_id,
            )
            definition = type(instance)
        elif wf_def is not None:
            self.actors[name] = ActorRecord(
                instance_name=name,
                instance=instance,
                meta=wf_def,
                scope_id=self.current_scope_id,
            )
            # A nested workflow's instance is a proxy whose class lives in
            # wfpy.core; its definition is the workflow's own (a factory's
            # inner one too).
            definition = wf_def.builder_fn or wf_def.cls
        if meta is not None or wf_def is not None:
            # Where a diagram node navigates. `_wfpy_source` is the line that
            # created the instance: the IDE resolves "go to definition" from
            # it in the file the diagram shows, so it must be a line of that
            # file. `_wfpy_definition` is what the node names.
            if getattr(instance, "_wfpy_source", None) is None:
                instance._wfpy_source = _caller_outside_wfpy()
            if getattr(instance, "_wfpy_definition", None) is None:
                try:
                    instance._wfpy_definition = _definition_location(definition)
                except Exception:
                    instance._wfpy_definition = None
        if name in self.actors:
            self.actors[name].made_at = self._body_position()
        self._creation_order.append(("actor", name))
        if meta is not None:
            try:
                check_node(meta)
            except NodeRuleBroken as exc:
                if self.refused is None:
                    raise
                self.refused.append((instance, exc))
        return name

    def rename_actor_instance(self, instance: Any, new_name: str) -> None:
        if not new_name:
            return
        if new_name in self.actors:
            return
        old_name = None
        for name, rec in self.actors.items():
            if rec.instance is instance:
                old_name = name
                break
        if old_name is None or old_name == new_name:
            return
        rec = self.actors[old_name]
        rec.instance_name = new_name
        try:
            rec.instance._wfpy_instance_name = new_name
        except Exception:
            pass
        # The node keeps its place: the table is in the order the body made
        # the nodes, which every reading of the graph lists them in.
        table = [
            (new_name if name == old_name else name, held) for name, held in self.actors.items()
        ]
        self.actors.clear()
        self.actors.update(table)
        updated_order: list[tuple[str, str]] = []
        for kind, name in self._creation_order:
            if kind == "actor" and name == old_name:
                updated_order.append((kind, new_name))
            else:
                updated_order.append((kind, name))
        self._creation_order = updated_order

    # ── Connection recording ─────────────────────────────────────────────

    def refuse_foreign_port(
        self, endpoint: Any, caller_frame: Any | None, call: str = "connect()"
    ) -> None:
        """Refuse a port that is not of this graph, given to ``call``. A
        connection joins ports of the graph being built: the graph of the
        workflow whose body runs, an `if_`'s or a `loop`'s body included (a
        scope of that graph, not a graph of its own)."""
        if isinstance(endpoint, PortInstance):
            inst = endpoint.actor_instance
            owner = _owner_of(inst)
            if owner is None or owner.graph() is not self:
                raise TypeError(
                    _foreign_node_message(
                        inst, owner, self, endpoint.port_name, caller_frame, call
                    )
                )
        elif isinstance(endpoint, ControlPortInstance):
            if endpoint.control_node_id not in self.control_nodes:
                raise TypeError(
                    f"{_written_at(caller_frame, call)}{endpoint.control_name}."
                    f"{endpoint.port_name} is a port of a control construct of "
                    f"another workflow's graph, not of {self.name or 'this workflow'}'s, "
                    f"which this {call} builds. An if_ or a loop belongs to the body "
                    "that makes it: make it in this workflow's body."
                )

    def connect(
        self,
        source: PortInstance | ControlPortInstance | str,
        target: PortInstance | ControlPortInstance | str,
        *,
        caller_frame: Any | None = None,
    ) -> None:
        """Record a connection from *source* to *target*.

        Either endpoint can be:
        - A ``PortInstance`` (``actor.PortName``) — port on an actor instance
        - A ``str`` — workflow-level input/output port name
        """

        source, target = _branch_as_port(source), _branch_as_port(target)
        for role, endpoint in (("source", source), ("target", target)):
            if not isinstance(endpoint, (PortInstance, ControlPortInstance, str)):
                raise TypeError(_endpoint_error(role, endpoint, caller_frame))
        for endpoint in (source, target):
            self.refuse_foreign_port(endpoint, caller_frame)

        # Auto-register actors that haven't been registered yet
        frame = inspect.currentframe()
        caller = caller_frame
        if isinstance(source, PortInstance):
            inst = source.actor_instance
            inst_name = getattr(inst, "_wfpy_instance_name", "")
            if not inst_name or inst_name not in self.actors:
                explicit = inst_name or _local_name(inst, caller)
                self.register_actor(inst, explicit_name=explicit)
        if isinstance(target, PortInstance):
            inst = target.actor_instance
            inst_name = getattr(inst, "_wfpy_instance_name", "")
            if not inst_name or inst_name not in self.actors:
                explicit = inst_name or _local_name(inst, caller)
                self.register_actor(inst, explicit_name=explicit)
        if frame is not None:
            del frame

        source_meta: dict[str, Any] | None = None
        called_at: dict[str, Any] | None = None
        frame = None
        try:
            frame = inspect.currentframe()
            # The public connect() hands in its caller's frame:
            # the workflow line that wired this edge. The frame above this
            # method is wfpy's own connect().
            where = caller_frame if caller_frame is not None else (
                frame.f_back if frame is not None else None
            )
            if where is not None:
                info = inspect.getframeinfo(where)
                if info.filename and info.lineno:
                    source_meta = {"file": info.filename, "line": info.lineno}
            body = where
            while body is not None and self.builder_code is not None:
                if body.f_code is self.builder_code:
                    if body is not where:
                        called_at = {"file": body.f_code.co_filename, "line": body.f_lineno}
                    break
                body = body.f_back
        except Exception:
            source_meta = None
        finally:
            try:
                if frame is not None:
                    del frame
            except Exception:
                pass

        self.add_connection(
            Connection(
                from_port=source,
                to_port=target,
                scope_id=self.current_scope_id,
                source=source_meta,
                called_at=called_at,
            )
        )

    def add_connection(self, connection: Connection) -> None:
        """Add ``connection`` to the graph, unless its two ports are joined
        already. An edge is its pair of ports (its queue's id, its edge id,
        the journal's and the checkpoint's keys are made of them): a second
        `connect()` of the same pair is the same edge said twice, kept as
        one, and recorded, since it refuses the workflow
        (`refused_connections`)."""
        key = (_endpoint_key(connection.from_port), _endpoint_key(connection.to_port))
        for existing in self.connections:
            if (_endpoint_key(existing.from_port), _endpoint_key(existing.to_port)) == key:
                self.duplicate_connections.append((existing, connection))
                return
        self.connections.append(connection)

    # ── Context manager ──────────────────────────────────────────────────

    def __enter__(self) -> WorkflowGraph:
        import wfpy._graph_context as _ctx

        self._prev_graph = _ctx._current_graph
        _ctx._current_graph = self
        return self

    def __exit__(self, *exc: Any) -> None:
        import wfpy._graph_context as _ctx

        _ctx._current_graph = self._prev_graph

    # ── Introspection ────────────────────────────────────────────────────

    def summary(self) -> str:
        """Human-readable summary of the graph."""
        lines = [f"WorkflowGraph({self.name!r}):"]
        lines.append(f"  Actors ({len(self.actors)}):")
        for name, rec in self.actors.items():
            lines.append(f"    {name}: {_instance_type_name(rec.instance)}")
        lines.append(f"  Connections ({len(self.connections)}):")
        for conn in self.connections:
            lines.append(f"    {conn.from_port} → {conn.to_port}")
        return "\n".join(lines)


def _local_name(inst: Any, frame: Any | None) -> str:
    """The name of the caller's variable holding *inst*: what a node is called."""
    if frame is None:
        return ""
    try:
        for key, val in frame.f_locals.items():
            if val is inst and key and not key.startswith("_"):
                return str(key)
    except Exception:
        return ""
    return ""


def _name_said(inst: Any, frame: Any | None) -> str:
    """The name an error gives the node *inst*: the body's, and only where it
    has none, the one of a comprehension the call is in. That is a frame of
    its own before Python 3.12, and a generator's is one on every Python."""
    own = _local_name(inst, frame)
    while frame is not None and frame.f_code.co_name in _FRAMES_OF_THEIR_OWN:
        frame = frame.f_back
    return _local_name(inst, frame) or own


#: The code names of what runs in a frame inside the body's.
_FRAMES_OF_THEIR_OWN = frozenset({"<listcomp>", "<setcomp>", "<dictcomp>", "<genexpr>"})


class _GraphOwner:
    """The graph a node belongs to (`WorkflowGraph.register_actor`): held
    weakly, with its workflow's name for a message once it is gone. Copied
    as itself: a copy of a node is still a node of that graph."""

    __slots__ = ("graph", "name")

    def __init__(self, graph: WorkflowGraph) -> None:
        self.graph = weakref.ref(graph)
        self.name = graph.name

    def __copy__(self) -> _GraphOwner:
        return self

    def __deepcopy__(self, memo: dict[int, Any]) -> _GraphOwner:
        return self


def _type_name(instance: Any) -> str:
    """What a node the body binds to no name is named from: a task's class,
    a sub-workflow's workflow (its instance's class is wfpy's proxy)."""
    definition = node_definition(instance)
    if isinstance(definition, WorkflowDef) and getattr(definition, "name", None):
        return str(definition.name)
    return type(instance).__name__


def node_definition(value: Any) -> TaskMeta | WorkflowDef | None:
    """What ``value`` is a node of: its task's ``TaskMeta``, or the
    ``WorkflowDef`` of the sub-workflow it is an instance of; ``None`` when
    it is no node. Read from its type, never from the instance, whose
    ``__getattr__`` may answer any name (a ``MagicMock``)."""
    if isinstance(value, type):
        return None
    kind = type(value)
    meta = getattr(kind, "_wfpy_meta", None)
    if isinstance(meta, TaskMeta):
        return meta
    workflow_def = getattr(kind, "_wfpy_workflow", None)
    if isinstance(workflow_def, WorkflowDef) and getattr(kind, "_wfpy_proxy", False):
        return workflow_def
    return None


def _owner_of(instance: Any) -> _GraphOwner | None:
    """The graph ``instance`` belongs to, read from the instance's own
    attributes only (not its ``__getattr__``)."""
    try:
        owner = vars(instance).get("_wfpy_graph")
    except TypeError:
        return None
    return owner if isinstance(owner, _GraphOwner) else None


def note_made_without_a_graph(instance: Any) -> None:
    """A node made with no graph to belong to (`core`'s ``__init__``): where
    it was made (the line of the person's code: not wfpy's, not the standard
    library's, as a pool's worker that calls the class) and on which thread,
    kept on the node itself (``_wfpy_made_at``), for the word of
    `warn_held_without_a_graph` if a workflow body holds it. Nothing is kept
    anywhere else: the note lives and dies with the node."""
    import sys
    import threading

    frame: Any = persons_frame(sys._getframe(1))
    where = (frame.f_code.co_filename, frame.f_lineno) if frame is not None else None
    try:
        instance.__dict__["_wfpy_made_at"] = (where, threading.current_thread().name)
    except (AttributeError, TypeError):
        pass


#: What a body holds that is looked into for a node: the containers whose
#: items it holds directly (a dict's keys and values).
_HOLDERS = (list, tuple, set, frozenset, dict)


def held_without_a_graph(held: dict[str, Any]) -> list[tuple[str, Any]]:
    """The nodes a workflow body holds as it returns (``held``, its locals:
    a local, or an item of a list, tuple, set or dict a local holds) that
    belong to no graph: each with the name it is held by, once."""
    found: list[tuple[str, Any]] = []
    seen: set[int] = set()
    for name, value in held.items():
        items: list[Any] = [value]
        if isinstance(value, dict):
            items += [*value.keys(), *value.values()]
        elif isinstance(value, _HOLDERS):
            items += list(value)
        for item in items:
            if id(item) in seen or node_definition(item) is None:
                continue
            seen.add(id(item))
            if _owner_of(item) is None:
                found.append((name, item))
    return found


def warn_held_without_a_graph(graph: WorkflowGraph, held: dict[str, Any], body: Any) -> None:
    """A `UserWarning` for each node ``graph``'s body holds as it returns
    that belongs to no graph (`held_without_a_graph`): it is not in the
    graph and does not run, whatever thread made it and whenever that
    thread started (wfpy 1.4 had a node made on a helper thread in its one
    graph of the process, where it ran). Said at the line that made it
    (`note_made_without_a_graph`), or at the body's ``def``."""
    import warnings

    code = getattr(inspect.unwrap(body), "__code__", None) if body is not None else None
    here = graph.name or "this workflow"
    for name, node in held_without_a_graph(held):
        kind = type(node).__name__
        where, thread = getattr(node, "_wfpy_made_at", (None, None))
        made = f" on the thread {thread!r}" if thread else ""
        text = (
            f"the {kind} node {name!r} that {here}'s body holds belongs to no graph: it was "
            f"made{made} outside the body's context (at import, in a function called outside a "
            f"body, or on a thread the body started), so it is not in {here}'s graph and does "
            "not run. A node belongs to the graph of the workflow body that makes it: make it "
            "in the body, on the body's own thread, or give each call on a helper thread a "
            f"copy of the body's context: executor.submit(contextvars.copy_context().run, "
            f"{kind}, ...), the copy made for each call (one context cannot be entered by two "
            "threads at once); asyncio.to_thread copies it."
        )
        if where is None and code is not None:
            where = (code.co_filename, code.co_firstlineno)
        if where is None:
            warnings.warn(text, UserWarning, stacklevel=3)
        else:
            warnings.warn_explicit(text, UserWarning, where[0], where[1])


def _written_at(frame: Any | None, call: str = "connect()") -> str:
    try:
        info = inspect.getframeinfo(frame) if frame is not None else None
    except Exception:
        info = None
    return f"{call} at {info.filename}:{info.lineno}: " if info else ""


def _foreign_node_message(
    inst: Any,
    owner: _GraphOwner | None,
    graph: WorkflowGraph,
    port: str | None,
    frame: Any,
    call: str = "connect()",
) -> str:
    """Why a node of another graph (or of none) is refused in ``graph``."""
    definition = node_definition(inst)
    kind = (
        definition.name
        if isinstance(definition, WorkflowDef)
        else type(inst).__name__
    )
    name = getattr(inst, "_wfpy_instance_name", "") if definition is not None else ""
    node = f"{name or kind}.{port}" if port else (name or kind)
    here = graph.name or "this workflow"
    if owner is None:
        return (
            f"{_written_at(frame, call)}{node} is a port of a {kind} node made outside any "
            f"workflow's body (at import, in a function called outside one, or on a thread "
            f"the body started, which has not its context), so it belongs to no graph. A "
            f"node belongs to the graph of the workflow body that makes it: make it in the "
            f"body of {here}. A node made on a helper thread needs a copy of the body's context "
            f"for each call: executor.submit(contextvars.copy_context().run, {kind}, ...) "
            f"(one context cannot be entered by two threads at once); asyncio.to_thread "
            f"copies it."
        )
    built = "" if owner.graph() is not None else ", built before"
    return (
        f"{_written_at(frame, call)}{node} is a port of a node of {owner.name}'s graph{built}, "
        f"not of {here}'s, which this {call} builds. A node belongs to the graph of "
        f"the workflow body that made it, and a sub-workflow's graph is its own. To take "
        f"a value across, give {here} an input port (@workflow(inputs={{...}})) and, in "
        f"{owner.name}, connect the node's port to it: c = {here}(); "
        f"connect({name or kind}.Out, c.In)."
    )


def _endpoint_error(role: str, endpoint: Any, caller: Any | None) -> str:
    """What to write instead of an endpoint that is not a port: a node's own
    ports on that side when it is a node, the usual slip (``connect(a, b)``)."""
    definition = node_definition(endpoint)
    meta = definition if isinstance(definition, TaskMeta) else None
    wf_def = definition if isinstance(definition, WorkflowDef) else None
    if meta is not None:
        side_ports = meta.output_ports if role == "source" else meta.input_ports
        ports: Any = [pd.attr_name for pd in side_ports.values()]
    elif wf_def is not None:
        ports = getattr(wf_def, "output_names" if role == "source" else "input_names", None)
    elif isinstance(endpoint, (_LoopContext, _IfContext)):
        ports = _control_ports(endpoint, "out" if role == "source" else "in")
    else:
        return no_port_message(role, type(endpoint).__name__, repr(endpoint))
    # The node is named by the variable that holds it: it is registered, and
    # given that name, only by a connect() that succeeds.
    made_of = wf_def.name if wf_def is not None else type(endpoint).__name__
    if isinstance(endpoint, (_LoopContext, _IfContext)):
        made_of = "loop" if isinstance(endpoint, _LoopContext) else "if_"
    return node_not_port_message(role, _name_said(endpoint, caller) or made_of, list(ports or ()))


def _control_ports(construct: _LoopContext | _IfContext, side: str) -> list[str]:
    """The ports of an `if_` or of a `loop` on one side (``in``, ``out``)."""
    kind = "loop" if isinstance(construct, _LoopContext) else "if"
    return [name for name, direction, _type in CONTROL_PORTS[kind] if direction == side]


def no_port_message(role: str, kind: str, text: str) -> str:
    """A `connect()` given a value, of the type `kind`, that is no port."""
    return (
        f"connect() {role} must be a port (node.Port) or a workflow port name, not {kind}: {text}"
    )


def node_not_port_message(role: str, node: str, ports: list[str]) -> str:
    """A `connect()` given the node `node` for one of its `ports`, those of
    the side it is given on. A static reading says the same words."""
    side = "output" if role == "source" else "input"
    if not ports:
        return f"connect() {role} is the node {node!r}, which has no {side} port to connect from there"
    names = ", ".join(f"{node}.{name}" for name in ports)
    return (
        f"connect() {role} is the node {node!r}, not one of its ports: "
        f"name an {side} port ({names}) or a workflow port by its name in quotes"
    )


def connect(
    source: PortInstance | ControlPortInstance | str,
    target: PortInstance | ControlPortInstance | str,
) -> None:
    """Connect a source port to a target port in the current workflow graph.

    Usage inside a ``@workflow`` function::

        connect("Input", d1.In)
        connect(d1.Out, d2.In)
        connect(d2.Out, "Output")

    The first/last forms use string names for workflow-level I/O ports.
    """
    if _graph_context._current_graph is None:
        raise RuntimeError(
            "connect() can only be called inside a @workflow function body "
            "(no active WorkflowGraph context)"
        )
    _graph_context._current_graph.connect(source, target, caller_frame=_caller_frame())


def _caller_frame() -> Any | None:
    """The frame of the line that called the wfpy function that asks."""
    try:
        frame = inspect.currentframe()
        asks = frame.f_back if frame is not None else None
        return asks.f_back if asks is not None else None
    except Exception:
        return None


def _in_its_graph(graph: WorkflowGraph) -> None:
    """Refuse a `with` of an if_'s branch or a loop's body made by another
    workflow's body: its nodes would go into that graph."""
    if _graph_context._current_graph is not graph:
        raise TypeError(
            f"this if_ or loop was made in {graph.name or 'another workflow'}'s body, not in "
            "the body being built. An if_ or a loop belongs to the body that makes it: "
            "make it in this workflow's body."
        )


class _IfScope:
    def __init__(self, graph: WorkflowGraph, scope_id: str, port: ControlPortInstance) -> None:
        self._graph = graph
        self._scope_id = scope_id
        #: The branch as the end of a connection, which is refused as what it is
        #: (`_connection_rules.no_port_refusal`).
        self._port = port

    def __repr__(self) -> str:
        return f"<the {self._port.port_name.rstrip('_')} branch of an if_>"

    def __enter__(self) -> _IfScope:
        _in_its_graph(self._graph)
        self._graph.push_scope(self._scope_id)
        return self

    def __exit__(self, *exc: Any) -> None:
        self._graph.pop_scope()


class NoSuchPort(AttributeError):
    """A name that an `if_` or a `loop` does not have (`c.from_the`), in words
    that `wfpy run` prints with no traceback."""


def _no_such_port(
    construct: _IfContext | _LoopContext, kind: str, name: str, caller: Any | None
) -> AttributeError:
    """What reading `name` of `construct` raises, at the line of ``caller``."""
    if name.startswith("_"):  # asked by Python, or by a library: `copy`, `hasattr`
        return AttributeError(f"{type(construct).__name__!r} object has no attribute {name!r}")
    at = _place_of(caller) or {}
    called = _name_said(construct, caller) or construct._record.name
    return NoSuchPort(
        _connection_rules.no_port_refusal(
            kind, called, name, line=at.get("line"), file=at.get("file")
        )
    )


def _branch_as_port(end: Any) -> Any:
    """`c.then` given for an end of a connection, as the port it is not."""
    return end._port if isinstance(end, _IfScope) else end


class _IfContext:
    def __init__(
        self,
        graph: WorkflowGraph,
        record: ControlNodeRecord,
        then_scope: str,
        else_scope: str,
    ) -> None:
        self._graph = graph
        self._record = record
        self.then = _IfScope(graph, then_scope, self._port("then"))
        self.else_ = _IfScope(graph, else_scope, self._port("else_"))

    def __repr__(self) -> str:
        return "<an if_>"

    def __getattr__(self, name: str) -> Any:
        raise _no_such_port(self, "if", name, _caller_frame())

    @property
    def cond(self) -> ControlPortInstance:
        """Each value sent here is a condition, and chooses one branch."""
        return self._port("cond")

    @property
    def from_then(self) -> ControlPortInstance:
        """What the ``then`` branch gives, for ``result``."""
        return self._port(FROM_THEN)

    @property
    def from_else(self) -> ControlPortInstance:
        """What the ``else_`` branch gives, for ``result``."""
        return self._port(FROM_ELSE)

    @property
    def result(self) -> ControlPortInstance:
        """For each condition, in their order, what the branch it chose gives."""
        return self._port(RESULT)

    @property
    def out(self) -> ControlPortInstance:
        """Gone since 1.5.0: a connection that names it is refused
        (`_connection_rules.no_out_refusal`)."""
        return self._port("out")

    def _port(self, name: str) -> ControlPortInstance:
        return ControlPortInstance(
            control_node_id=self._record.node_id,
            control_name=self._record.name,
            port_name=name,
        )


class _LoopContext:
    def __init__(self, graph: WorkflowGraph, record: ControlNodeRecord, body_scope: str) -> None:
        self._graph = graph
        self._record = record
        self._body_scope = body_scope

    def __repr__(self) -> str:
        return "<a loop>"

    def __getattr__(self, name: str) -> Any:
        raise _no_such_port(self, "loop", name, _caller_frame())

    @property
    def iter(self) -> ControlPortInstance:
        """Each value sent here is a list, whose items the loop gives."""
        return self._port("iter")

    @property
    def item(self) -> ControlPortInstance:
        """Each item of each list, in their order."""
        return self._port("item")

    @property
    def out(self) -> ControlPortInstance:
        """Gone since 1.5.0: a connection that names it is refused
        (`_connection_rules.no_out_refusal`)."""
        return self._port("out")

    def _port(self, name: str) -> ControlPortInstance:
        return ControlPortInstance(
            control_node_id=self._record.node_id,
            control_name=self._record.name,
            port_name=name,
        )

    def __enter__(self) -> _LoopContext:
        _in_its_graph(self._graph)
        self._graph.push_scope(self._body_scope)
        return self

    def __exit__(self, *exc: Any) -> None:
        self._graph.pop_scope()


#: The type a value given to `loop()` must be of: what `iter()` takes.
_ITERATED_BY = ("__iter__", "__getitem__")


class ControlRefused(TypeError):
    """What an `if_()` or a `loop()` is given, or a `loop` is sent, that it
    cannot use: wfpy's message to the person about their workflow
    (``_validation_runtime.told_to_the_person``). ``stays`` is why a run it
    stopped is not continued: the value waits on the loop's queue, and no
    change of the workflow's code makes it a list; ``waits_on`` is that queue:
    the instance path of its plan, its id, and how many tokens are on it."""

    def __init__(
        self,
        message: str,
        stays: str | None = None,
        waits_on: tuple[tuple[str, ...], str, int] | None = None,
    ) -> None:
        super().__init__(message)
        self.stays = stays
        self.waits_on = waits_on


def seen_at(*places: dict[str, Any] | None) -> str:
    """`` See line 12 of flow.py.`` of the lines a refusal is about, those of
    another file than the last one's left out; nothing where none is known."""
    known = [place for place in places if place and isinstance(place.get("line"), int)]
    if not known:
        return ""
    file = known[-1].get("file")
    lines = list(dict.fromkeys(p["line"] for p in known if p.get("file") == file))
    where = f"line {lines[0]}" if len(lines) == 1 else f"lines {lines[0]} and {lines[-1]}"
    return f" See {where}{f' of {Path(file).name}' if file else ''}."


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else f"{text[:57]}..."


def not_a_list_message(value: Any, at: dict[str, Any] | None = None) -> str:
    """`loop()` given a value it cannot go through, at the line ``at``."""
    return f"loop() needs a list, and it was given {_shown(value)}.{seen_at(at)}"


def sent_no_list_message(
    value: Any, sender: str, loop: str, at: dict[str, Any] | None = None
) -> str:
    """The loop ``loop`` sent a value it cannot go through by ``sender``
    (``s.Out``, or a boundary input as ``"Items"``), connected at ``at``."""
    return f"{sender} sent {_shown(value)} to the loop {loop}, which needs a list.{seen_at(at)}"


def no_truth_message(value: Any, at: dict[str, Any] | None = None) -> str:
    """`if_()` given a value that is neither true nor false (an array), at the
    line ``at``."""
    return (
        f"if_() needs a value that is true or false, and it was given {_shown(value)}."
        f"{seen_at(at)} Write the question, as in if_(len(rows) > 0)."
    )


def endless_list_message(loop: str, most: int, at: dict[str, Any] | None = None) -> str:
    """The loop ``loop`` given an iterator with more than ``most`` items."""
    return (
        f"The loop {loop} was given an iterator that gave more than {most} items."
        f"{seen_at(at)} A loop takes its items at once, so wfpy cannot tell whether an iterator "
        "ends. Give it a list."
    )


def given_node_message(
    call: str, node: str, ports: list[str], at: dict[str, Any] | None = None
) -> str:
    """`if_()` or `loop()` (``call``) given the node ``node`` for one of its
    output ports ``ports``. A static reading says the same words."""
    if not ports:
        return f"{call} is given the node {node!r}, which has no output port to read.{seen_at(at)}"
    names = ", ".join(f"{node}.{name}" for name in ports)
    return (
        f"{call} is given the node {node!r}, not one of its ports: give an output port "
        f"({names}).{seen_at(at)}"
    )


def two_sources_message(
    kind: str,
    name: str,
    producer: str,
    given_at: dict[str, Any] | None = None,
    connected_at: dict[str, Any] | None = None,
) -> str:
    """An `if_` or a `loop` (``kind``: `if`, `loop`) named ``name`` with a value
    written in its call and a connection from ``producer`` (``p.Out``, or a
    boundary input as ``"Go"``) beside it. A run, a drawing and the sidecar's
    ``connect`` say this one text."""
    call, port, value = ("if_", "cond", "condition") if kind == "if" else ("loop", "iter", "list")
    return (
        f"{producer} cannot go into {name}.{port}: {name} already has the {value} written in "
        f"{call}(...).{seen_at(given_at, connected_at)} It can have one or the other. Write "
        f"{call}() to use what {producer} sends, or take the connection out."
    )


def value_beside_message(
    name: str, producer: str, connected_at: dict[str, Any] | None = None
) -> str:
    """Why an edit writes no value in the call of the construct ``name``, which
    a ``connect()`` feeds from ``producer``: the file would have two sources."""
    return (
        f"{name} already reads {producer}.{seen_at(connected_at)} It can have one or the other: "
        "take that connection out to write a value."
    )


class TwoSources(ValueError):
    """A workflow refused as it is built: an `if_` or a `loop` has a value
    written in its call and a connection beside it. ``file`` and ``line`` are
    the ``connect()``'s, and ``graph`` is the graph as the body made it, which a
    drawing shows with the error on it (``partial.build_partial_graph``)."""

    def __init__(self, message: str, graph: WorkflowGraph, connection: Connection) -> None:
        super().__init__(message)
        self.graph = graph
        place = connection.called_at or connection.source or {}
        self.file: str | None = place.get("file")
        self.line: int | None = place.get("line")


def _construct_fed(conn: Connection) -> str | None:
    """The `if_` or the `loop` that reads what ``conn`` sends, by its ``cond``
    or its ``iter``; none for its other ports, which choose nothing."""
    into = conn.to_port
    if isinstance(into, ControlPortInstance) and into.port_name in ("cond", "iter"):
        return into.control_node_id
    return None


def two_sources(graph: WorkflowGraph) -> list[tuple[ControlNodeRecord, Connection, str]]:
    """Each `if_` and `loop` of *graph* with a value written in its call and a
    connection into it, with that connection and what wfpy says of it. The two
    would both be used, the value at a moment no order of the graph gives:
    the construct takes it at whichever of its firings finds the queue empty.
    ``if_(None)`` writes nothing."""
    found: list[tuple[ControlNodeRecord, Connection, str]] = []
    seen: set[str] = set()
    for conn in graph.connections:
        fed = _construct_fed(conn)
        if fed is None or fed in seen:
            continue
        record = graph.control_nodes.get(fed)
        if record is None or (record.condition is None and record.iterable is None):
            continue
        seen.add(fed)
        name = graph.control_local_names.get(fed, record.name)
        said = two_sources_message(
            record.kind,
            name,
            _endpoint_text(conn.from_port, graph.control_local_names),
            record.source,
            conn.called_at or conn.source,
        )
        found.append((record, conn, said))
    return found


def refuse_two_sources(graph: WorkflowGraph) -> None:
    """Refuse a workflow with an `if_` or a `loop` that has two sources
    (`two_sources`). Called once the builder has returned, as
    `warn_unfed_constructs` is, for the names it says."""
    for conn in graph.connections:
        record = graph.control_nodes.get(_construct_fed(conn) or "")
        if record is not None and record.fed_at is None:
            record.fed_at = conn.called_at or conn.source
            record.fed_by = _endpoint_text(conn.from_port, graph.control_local_names)
    for _record, conn, said in two_sources(graph):
        raise TwoSources(said, graph, conn)


def no_branch_notice(name: str) -> str:
    """What is said of the ``result`` of the `if_` called ``name`` that is
    connected, and that neither branch gives anything to."""
    return (
        f"{name}.{RESULT} gives nothing, since no branch is connected to it. Connect a port to "
        f"{name}.{FROM_THEN} or {name}.{FROM_ELSE}."
    )


def no_source_notice(kind: str, name: str) -> str:
    """An `if_()` or a `loop()` given nothing, with nothing connected into it."""
    call, port = ("if_", "cond") if kind == "if" else ("loop", "iter")
    return (
        f"{call}() has nothing to read, so it does nothing: connect a port to {name}.{port}, "
        f"or give it one ({call}(p.Out))."
    )


def _given_a_port(graph: WorkflowGraph, call: str, given: Any, caller: Any | None) -> bool:
    """Whether what `if_()` or `loop()` (``call``) is given is a port, whose
    tokens it then reads: ``c = if_(p.Out)`` is ``c = if_()`` and
    ``connect(p.Out, c.cond)``. Refused before the construct is made: a port
    of another graph, as `connect()` refuses it, and a node given for one of
    its ports, which is no value either."""
    given = _branch_as_port(given)
    if isinstance(given, (PortInstance, ControlPortInstance)):
        graph.refuse_foreign_port(given, caller, call)
        return True
    if isinstance(given, (_IfContext, _LoopContext)):
        ports = _control_ports(given, "out")
        name = "loop" if isinstance(given, _LoopContext) else "if_"
    else:
        definition = node_definition(given)
        if definition is None:
            return False
        if isinstance(definition, WorkflowDef):
            ports, name = list(definition.output_names), str(definition.name)
        else:
            ports = [pd.attr_name for pd in definition.output_ports.values()]
            name = type(given).__name__
    raise ControlRefused(
        given_node_message(call, _name_said(given, caller) or name, ports, _place_of(caller))
    )


def _place_of(frame: Any | None) -> dict[str, Any] | None:
    """The file and the line ``frame`` is at."""
    if frame is None:
        return None
    return {"file": frame.f_code.co_filename, "line": frame.f_lineno}


class _Nothing:
    """What `if_()` and `loop()` are given where the call gives nothing."""

    def __repr__(self) -> str:
        return "None"


_NOTHING: Any = _Nothing()


def if_(condition: Any = _NOTHING) -> _IfContext:
    """Choose one of two branches, for each condition.

    ``c = if_(p.Out)`` reads a port: each value ``p`` sends is a condition, as
    with ``connect(p.Out, c.cond)``. One condition lets one value of each
    connection into the branch it chooses (``with c.then:``, ``with c.else_:``),
    and drops the one meant for the other branch. ``if_(FAST)`` has any other
    value, which chooses one branch for the whole run. With nothing, the
    conditions are what a ``connect()`` sends to ``cond``. A string is a value: a
    workflow's own input is connected, ``connect("Go", c.cond)``.

    The branches rejoin through the `if_`: what each gives is connected to
    ``c.from_then`` and ``c.from_else``, and ``c.result`` gives, for each
    condition, what the branch that ran gave.
    """
    graph = _graph_context._current_graph
    if graph is None:
        raise RuntimeError(
            "if_() can only be called inside a @workflow function body "
            "(no active WorkflowGraph context)"
        )
    caller = _caller_frame()
    empty = condition is _NOTHING
    condition = None if empty else condition
    port = _given_a_port(graph, "if_()", condition, caller)

    record = graph.register_control_node("if", condition=None if port else condition)
    record.source, record.empty = _place_of(caller), empty
    then_scope = graph.register_scope(
        "if-then", parent_id=record.parent_scope_id, control_node_id=record.node_id
    )
    else_scope = graph.register_scope(
        "if-else", parent_id=record.parent_scope_id, control_node_id=record.node_id
    )
    record.scopes = {"then": then_scope, "else": else_scope}
    made = _IfContext(graph, record, then_scope, else_scope)
    if port:
        graph.connect(condition, made.cond, caller_frame=caller)
    return made


def loop(iterable: Any = _NOTHING) -> _LoopContext:
    """Give the items of a list, one by one, to what is in the loop's body.

    ``l = loop(s.Out)`` reads a port: each value ``s`` sends is a list, as with
    ``connect(s.Out, l.iter)``. ``loop([1, 2])`` has the list itself. With
    nothing, the lists are what a ``connect()`` sends to ``iter``. A string is a
    value: a workflow's own input is connected, ``connect("Items", l.iter)``.

    ``l.item`` gives all the items of a list at once. The nodes made in ``with
    l:`` are ordinary nodes, which start with the first item and do not wait
    for one item to be done before the next. To wait for the work, connect what
    the body gives to a node that counts it.
    """
    graph = _graph_context._current_graph
    if graph is None:
        raise RuntimeError(
            "loop() can only be called inside a @workflow function body "
            "(no active WorkflowGraph context)"
        )
    caller = _caller_frame()
    empty = iterable is _NOTHING
    iterable = None if empty else iterable
    port = _given_a_port(graph, "loop()", iterable, caller)
    if not port and iterable is not None:
        if not any(hasattr(type(iterable), name) for name in _ITERATED_BY):
            raise ControlRefused(not_a_list_message(iterable, _place_of(caller)))

    record = graph.register_control_node("loop", iterable=None if port else iterable)
    record.source, record.empty = _place_of(caller), empty
    body_scope = graph.register_scope(
        "loop-body", parent_id=record.parent_scope_id, control_node_id=record.node_id
    )
    record.scopes = {"body": body_scope}
    made = _LoopContext(graph, record, body_scope)
    if port:
        graph.connect(iterable, made.iter, caller_frame=caller)
    return made


from wfpy._graph_export import export_graph_json

