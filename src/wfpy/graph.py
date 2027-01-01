"""wfpy.graph — WorkflowGraph builder and connect() wiring API."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import inspect
import sys
import weakref

from wfpy import _connection_rules, _graph_context
from wfpy._node_names import BodyNames, frame_position, number_copies, numbered_on
from wfpy._node_rules import NodeRuleBroken, check_node
from wfpy._port_types import Names, names_where, read
from wfpy._port_value import PortIsNoValue, persons_frame
from wfpy.core import TaskMeta, WorkflowDef, declared_port_exts
from wfpy.types import PortInstance

# For the editor's files alone, until they ask for them no more (`_constructs`).
from wfpy._constructs import (
    ControlPortInstance as ControlPortInstance,
    DrawnConstructs,
    NoSuchPort as NoSuchPort,
    TwoSources as TwoSources,
    _IfContext as _IfContext,
    _LoopContext as _LoopContext,
    given_node_message as given_node_message,
    in_two_branches as in_two_branches,
    no_branch_notice as no_branch_notice,
    no_source_notice as no_source_notice,
    not_a_list_message as not_a_list_message,
    two_sources as two_sources,
    two_sources_message as two_sources_message,
    value_beside_message as value_beside_message,
)

__all__ = [
    "connect",
    "if_",
    "loop",
    "WorkflowGraph",
    "Connection",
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


def second_producer_refusal(
    port: str,
    first: str,
    second: str,
    into: str,
    *,
    branches: object = None,  # `rewrite.py`'s, and read by nothing (`_constructs`)
    lines: Iterable[int | None] = (),
    file: str | None = None,
) -> str:
    """Why a port with a connection into it takes no other: ``port`` the one
    they go into (``t.In``, or the workflow's own output as ``"Out"``),
    ``first`` the producer connected first and ``second`` the other
    (``a.Out``, or a boundary input as ``"A"``), ``into`` what the port is of:
    ``node`` or ``output`` (the workflow's own). ``lines`` are those of the two
    ``connect()`` calls and ``file`` the file they are in, as far as known. A
    run, a drawing and the sidecar's ``connect`` say this one text."""
    known = list(dict.fromkeys(line for line in lines if isinstance(line, int)))
    where = ""
    if known:
        where = "line " + str(known[0]) if len(known) == 1 else f"lines {known[0]} and {known[1]}"
        where = f" See {where}{f' of {Path(file).name}' if file else ''}."
    merge = "a node that merges them in front of"
    owner = port.split(".", 1)[0]
    if into == "output":
        write = f"Give the workflow an output for each, or put {merge} {port}."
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
    owner = getattr(endpoint, "actor_instance", None)
    if owner is not None:
        return ("port", id(owner), endpoint.port_name)
    return ("other", id(endpoint))


def _endpoint_text(endpoint: Any) -> str:
    """A connection's end as the ``connect()`` call writes it."""
    if isinstance(endpoint, str):
        return f'"{endpoint}"'
    if isinstance(endpoint, PortInstance):
        name = getattr(endpoint.actor_instance, "_wfpy_instance_name", "") or "?"
        descriptor = endpoint.port_descriptor
        return f"{name}.{descriptor.attr_name or descriptor.name}"
    return repr(endpoint)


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
    of any kind, an output of the workflow itself), and, after those, one of two
    ports already joined. Every connection of a graph is here, however it was
    made: they all go through `WorkflowGraph.add_connection`."""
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
        into = "output" if isinstance(conn.to_port, str) else "node"
        before = _said_at(earlier)
        same_file = before.get("file") == at.get("file")
        message = second_producer_refusal(
            _endpoint_text(conn.to_port),
            _endpoint_text(earlier.from_port),
            _endpoint_text(conn.from_port),
            into,
            lines=(before.get("line") if same_file else None, at.get("line")),
            file=at.get("file"),
        )
        found.append(RefusedConnection(conn, SECOND_PRODUCER, message, conn))
    for kept, again in graph.duplicate_connections:
        at, before = _said_at(again), _said_at(kept)
        same_file = before.get("file") == at.get("file")
        message = _connection_rules.duplicate_refusal(
            _endpoint_text(again.from_port),
            _endpoint_text(again.to_port),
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
        if isinstance(endpoint, str):
            return _connection_rules.end_of_workflow(endpoint, giving, *self._own)
        instance, port = endpoint.actor_instance, endpoint.port_descriptor
        meta = node_definition(instance)
        if id(meta) not in self._ports:
            self._ports[id(meta)] = _ports_of(meta)
        return _connection_rules.end_of_node(
            getattr(instance, "_wfpy_instance_name", "") or "?",
            port.attr_name or port.name or "",
            giving,
            self._ports[id(meta)],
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


def refuse_connections(graph: WorkflowGraph) -> None:
    """Refuse a workflow whose body makes a connection a rule forbids, in the
    words of the first (`refused_connections`). Called once the builder has
    returned, when the nodes have the names the workflow's locals give them."""
    for refused in refused_connections(graph):
        raise ConnectionRefused(refused.message, graph, refused.connection, refused.code)


@dataclasses.dataclass
class Connection:
    """A single connection (edge) between two ports."""

    from_port: PortInstance | str  # str = workflow-level input port name
    to_port: PortInstance | str  # str = workflow-level output port name
    scope_id: str = "scope:root"  # the editor's files' alone (`_constructs`)
    source: dict[str, Any] | None = None
    # For a `connect()` written in a helper the workflow's body calls, the
    # line of that call in the body, which a refusal names
    # (`refused_connections`): the helper's own line is the same for each call.
    called_at: dict[str, Any] | None = None


@dataclasses.dataclass
class ActorRecord:
    """An actor instance registered in a workflow graph."""

    instance_name: str
    instance: Any  # the @task/@tool/@agent decorated object
    meta: Any  # TaskMeta from the instance
    scope_id: str = "scope:root"  # the editor's files' alone (`_constructs`)
    # Where the workflow's body was when the node was made: the line, and
    # from 3.11 the column (`_node_names.frame_position`); the rule of its
    # name reads the statement there (`WorkflowGraph.name_from_the_body`).
    made_at: tuple[int, int | None] | None = None
    # The names of the workflow's body that held the node, as they were each
    # time a node or a connection was made (`WorkflowGraph._note_names`): a
    # loop binds its name again to the next node, which the names at the
    # body's return do not say.
    held_as: list[str] = dataclasses.field(default_factory=list)


# What a body names to read its own locals (`WorkflowGraph._note_names`).
_ASKS_FOR_LOCALS = frozenset({"locals", "vars", "f_locals"})


class WorkflowGraph(DrawnConstructs):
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
        # The extension of each boundary port that declares one
        # (`core.declared_port_exts`), said as the port's `ext` in the export.
        self.port_exts: dict[tuple[str, str], str] = {}
        self.actors: dict[str, ActorRecord] = {}
        # Each node's record by the node's `id`, for `_note_names`.
        self._by_instance: dict[int, ActorRecord] = {}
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
        self._creation_order: list[tuple[str, str]] = []
        # Track auto-naming counters
        self._name_counters: dict[str, int] = {}

    def _body_position(self) -> tuple[int, int | None] | None:
        """Where the workflow's body is now (`ActorRecord.made_at`): the
        frame of its builder, of a helper's call where a helper made the
        node; ``None`` outside a builder. The names of the body are noted
        there (`_note_names`)."""
        if self.builder_code is None:
            return None
        frame = inspect.currentframe()
        try:
            while frame is not None:
                if frame.f_code is self.builder_code:
                    self._note_names(frame)
                    return frame_position(frame)
                frame = frame.f_back
            return None
        finally:
            del frame

    def _note_names(self, body: Any) -> None:
        """Note of each node which names of the workflow's body, whose frame
        is ``body``, hold it now (`ActorRecord.held_as`).

        Before Python 3.13 a look at a frame's names writes them into the one
        dict that `locals()` gives the body too, and a ``for`` of the body
        over that dict would then stop with an error. So the names of a body
        that asks for it are not looked at there: those at its return name
        its nodes."""
        if sys.version_info < (3, 13) and not _ASKS_FOR_LOCALS.isdisjoint(body.f_code.co_names):
            return
        for name, value in body.f_locals.items():
            made = self._by_instance.get(id(value))
            if made is not None and name not in made.held_as:
                made.held_as.append(name)

    def name_from_the_body(self, held: dict[str, Any], body: BodyNames | None) -> None:
        """Name each node as the body does (`_node_names`), from ``held``, the
        builder's locals at its return, and ``body``, the rule's reading of its
        text (``None`` where the text is not there: the first of the locals
        that holds it is taken). Every node keeps its place."""
        holders: dict[int, list[str]] = {}
        for name, value in held.items():
            if not name or name.startswith("_"):
                continue
            try:
                if node_definition(value) is not None:
                    holders.setdefault(id(value), []).append(name)
            except Exception:
                continue
        made_in_order = [
            (ident, self.actors[ident])
            for _kind, ident in self._creation_order
            if ident in self.actors
        ]
        copies = {} if body is None else body.copies(
            (ident, made.made_at, [*made.held_as, *holders.get(id(made.instance), [])])
            for ident, made in made_in_order
        )
        chosen: dict[str, str] = {}
        for ident, made in made_in_order:
            if ident in copies:
                continue
            names = holders.get(id(made.instance), [])
            picked = (
                (names[0] if names else None) if body is None else body.chosen(made.made_at, names)
            )
            if picked:
                chosen[ident] = picked
        # A name the body writes wins: a node left with the name it was
        # made with, which another node now takes, is numbered on.
        taken = set(chosen.values())
        chosen.update(number_copies(copies, taken))
        final: dict[str, str] = {}
        for _kind, ident in self._creation_order:
            if ident in chosen:
                final[ident] = chosen[ident]
            elif ident in self.actors:
                type_name = _type_name(self.actors[ident].instance)
                final[ident] = numbered_on(ident, type_name, self._name_counters, taken)
                taken.add(final[ident])
        table: list[tuple[str, ActorRecord]] = []
        order: list[tuple[str, str]] = []
        for kind, ident in self._creation_order:
            name = final.get(ident, ident)
            order.append((kind, name))
            if ident in self.actors:
                rec = self.actors[ident]
                rec.instance_name = name
                try:
                    rec.instance._wfpy_instance_name = name
                except Exception:
                    pass
                table.append((name, rec))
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
            )
            definition = type(instance)
        elif wf_def is not None:
            self.actors[name] = ActorRecord(
                instance_name=name,
                instance=instance,
                meta=wf_def,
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
            self._by_instance[id(instance)] = self.actors[name]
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
            if name == old_name:
                updated_order.append((kind, new_name))
            else:
                updated_order.append((kind, name))
        self._creation_order = updated_order

    # ── Connection recording ─────────────────────────────────────────────

    def refuse_foreign_port(self, endpoint: Any, caller_frame: Any | None) -> None:
        """Refuse a port that is not of this graph. A connection joins ports of
        the graph being built: the graph of the workflow whose body runs."""
        if isinstance(endpoint, PortInstance):
            inst = endpoint.actor_instance
            owner = _owner_of(inst)
            if owner is None or owner.graph() is not self:
                raise TypeError(
                    _foreign_node_message(inst, owner, self, endpoint.port_name, caller_frame)
                )

    def connect(
        self,
        source: PortInstance | str,
        target: PortInstance | str,
        *,
        caller_frame: Any | None = None,
    ) -> None:
        """Record a connection from *source* to *target*.

        Either endpoint can be:
        - A ``PortInstance`` (``actor.PortName``) — port on an actor instance
        - A ``str`` — workflow-level input/output port name
        """

        for role, endpoint in (("source", source), ("target", target)):
            if not isinstance(endpoint, (PortInstance, str)):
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
                    self._note_names(body)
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


def _written_at(frame: Any | None) -> str:
    try:
        info = inspect.getframeinfo(frame) if frame is not None else None
    except Exception:
        info = None
    return f"connect() at {info.filename}:{info.lineno}: " if info else ""


def _foreign_node_message(
    inst: Any,
    owner: _GraphOwner | None,
    graph: WorkflowGraph,
    port: str | None,
    frame: Any,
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
            f"{_written_at(frame)}{node} is a port of a {kind} node made outside any "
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
        f"{_written_at(frame)}{node} is a port of a node of {owner.name}'s graph{built}, "
        f"not of {here}'s, which this connect() builds. A node belongs to the graph of "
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
    else:
        return no_port_message(role, type(endpoint).__name__, repr(endpoint))
    # The node is named by the variable that holds it: it is registered, and
    # given that name, only by a connect() that succeeds.
    made_of = wf_def.name if wf_def is not None else type(endpoint).__name__
    return node_not_port_message(role, _name_said(endpoint, caller) or made_of, list(ports or ()))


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
    source: PortInstance | str,
    target: PortInstance | str,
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


class ControlRefused(TypeError):
    """What a call of `if_()` or of `loop()` raises: wfpy's message to the
    person about their workflow (``_validation_runtime.told_to_the_person``)."""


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


def _place_of(frame: Any | None) -> dict[str, Any] | None:
    """The file and the line ``frame`` is at."""
    if frame is None:
        return None
    return {"file": frame.f_code.co_filename, "line": frame.f_lineno}


def if_gone_message(at: dict[str, Any] | None = None) -> str:
    """What a call of `if_()` is answered with, at the line ``at``."""
    return (
        f"if_() is gone from wfpy: write Python's own \"if\".{seen_at(at)} "
        "A workflow's body runs when the network is built, so the nodes and the "
        "connections under \"if fast:\" are made only where it is true."
    )


def loop_gone_message(at: dict[str, Any] | None = None) -> str:
    """What a call of `loop()` is answered with, at the line ``at``."""
    return (
        f"loop() is gone from wfpy: write Python's own \"for\".{seen_at(at)} "
        "A workflow's body runs when the network is built, so \"for i in range(n):\" "
        "makes its nodes once for each item. To send values one after another, "
        "use a node that sends them."
    )


def if_(*given: Any, **named: Any) -> Any:
    """Gone: a workflow's branch is Python's own ``if``.

    A workflow is a network, and its body runs when the network is built. What
    the network has is said there, by Python: the nodes and the connections
    under ``if fast and limit > 3:`` are made where the condition, an
    expression of the workflow's arguments, is true. A choice by a value that
    arrives as a token is a node's own: an action with a guard.

    A call is refused in words that say so (`ControlRefused`)."""
    raise ControlRefused(if_gone_message(_place_of(_caller_frame())))


def loop(*given: Any, **named: Any) -> Any:
    """Gone: a workflow's loop is Python's own ``for``.

    ``for i in range(n):`` in a workflow's body makes the nodes and the
    connections under it once for each item, when the network is built; the
    item is a value there. Values sent one after another are a node's own:
    a task whose action sends the next one.

    A call is refused in words that say so (`ControlRefused`)."""
    raise ControlRefused(loop_gone_message(_place_of(_caller_frame())))


from wfpy._graph_export import export_graph_json

