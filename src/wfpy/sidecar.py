"""wfpy.sidecar — libcst-based rewrite service for diagram edits.

Implements a JSONL protocol over stdin/stdout so editors can issue semantic
graph edits (create node, connect, rename, etc.) and receive file rewrite
results.
"""

from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import os
import sys
from collections.abc import Callable
from typing import Any

import libcst as cst

from wfpy._drawable_source import fault_errors, mark_faults
from wfpy._generation_runtime import agent_transports
from wfpy._project_index import port_uses, type_parameters
from wfpy._python_environment import python_environment
from wfpy._source_bytes import SourceError, lenient_text, non_utf8_writes, one_text_of_each
from wfpy._source_bytes import source_text as read_source_text
from wfpy._source_repair import SourceFault
from wfpy._unread_blocks import CONSTRUCT_GONE
from wfpy._workflow_instance import discover_workflow_instances
from wfpy.package_exports import apply_package_export, find_package_export
from wfpy._connection_rules import side_refusal
from wfpy.rewrite import (
    CHANGED_SINCE_DRAWN,
    RewriteEngine,
    RewriteError,
    UnreadableSource,
    _atomic_write_if_unchanged,
    _source_revision,
    engine_to_draw,
    load_drawable_module,
    load_module,
    unparsed_file_graph,
)

__all__ = ["run_sidecar"]

MAX_PARAMETER_TEXT_LENGTH = 4096

# Canonical sidecar-contract version (see workflow-ide/docs/sidecar-contract-v2.md).
PROTOCOL_VERSION = 2

# Canonical op aliases → the bare op name this sidecar dispatches on. The IDE speaks
# canonical names; we keep the legacy wfpy name as the dispatch key so nothing breaks.
_OP_ALIASES = {
    "getCapabilities": "protocolContracts",
    "exportGraph": "exportWorkflowGraph",
}

# Query ops (read-only): bare op name → callable(engine, args) -> diagnostic dict.
_QUERY_OPS: dict[str, Callable[[RewriteEngine, dict[str, Any]], dict[str, Any]]] = {
    "listTaskTypes": lambda engine, args: _list_task_types(engine, args),
    "listInstanceNames": lambda engine, args: {"names": engine.list_instance_names(**args)},
    "listWorkflowTypes": lambda engine, args: {"types": engine.list_workflow_types()},
    "listWorkflowInstances": lambda engine, args: {
        "candidates": discover_workflow_instances(engine.file_path)
    },
    "exportWorkflowGraph": lambda engine, args: {"graph": _export_graph(engine, args)},
    # Where this interpreter finds what the file imports: the IDE configures
    # its Python language server from it (see `_python_environment`). Listed
    # here to be advertised; `_handle_request` answers it before the file is
    # parsed.
    "pythonEnvironment": lambda engine, args: python_environment(engine.file_path),
    # Which workflows of the project instantiate a class of this file: the
    # `usedIn` of a rename or a delete of one of its ports.
    "portUses": lambda engine, args: _port_uses(engine, args),
    # The parameters a type takes, for the IDE to ask for before it creates
    # an instance of it.
    "typeParameters": lambda engine, args: _type_parameters(engine, args),
    # The templates a class of a kind can be made from (`wfpy.type_templates`),
    # for the "new" rows of the IDE's type pick. Listed here to be
    # advertised; `_handle_request` answers it before the file is parsed.
    "listTypeTemplates": lambda engine, args: list_type_templates(engine.file_path, args),
}


def list_type_templates(file_path: str, args: dict[str, Any]) -> dict[str, Any]:
    """The templates of `args.kind` (default `agent`) a class in `file_path`
    can be made from: `wfpy templates --json`, and `choices`, the usable ones
    as an IDE offers them (`Template.choice`), the blank first."""
    from wfpy.rewrite import TASK_TYPE_KINDS
    from wfpy.type_templates import list_templates, lookup

    kind = str(args.get("kind") or "agent").strip()
    if kind not in TASK_TYPE_KINDS:
        raise RewriteError(
            message=f"Invalid task kind: {kind}", diagnostic={"code": "invalid_template_kind"}
        )
    answer = lookup(kind, file_path)
    answer["choices"] = [t.choice() for t in list_templates(kind, file_path) if not t.problem]
    return answer


def _list_task_types(engine: RewriteEngine, args: dict[str, Any]) -> dict[str, Any]:
    """The classes of the file of one kind, or of every kind, grouped by it.

    A type belongs to the file, not to one workflow: a ``workflow`` scope the
    caller adds to every query, as a chat tool does, is ignored here.
    """
    kind = str(args.get("kind") or "").strip()
    if kind:
        return {"types": engine.list_task_types(kind=kind)}
    by_kind = engine.task_types_by_kind()
    return {"types": sorted({name for types in by_kind.values() for name in types}), "byKind": by_kind}


def _port_uses(engine: RewriteEngine, args: dict[str, Any]) -> dict[str, Any]:
    entity = str(args.get("entity") or args.get("entityType") or "").strip()
    if not entity:
        raise RewriteError(message="missing entity for portUses", diagnostic={"code": "invalid_port_uses_args"})
    return port_uses(engine.file_path, entity)


def _type_parameters(engine: RewriteEngine, args: dict[str, Any]) -> dict[str, Any]:
    type_name = str(args.get("type") or args.get("entityType") or "").strip()
    if not type_name:
        raise RewriteError(message="missing type for typeParameters", diagnostic={"code": "invalid_type_parameters_args"})
    return type_parameters(engine.file_path, type_name)


def _export_graph(engine: RewriteEngine, args: dict[str, Any]) -> dict[str, Any]:
    """Export the workflow graph and additively flag bad edges (partial-graph contract
    v2). A clean graph is returned byte-identical to the bare export — no `partial`,
    `errors`, or `meta.diagnostics` keys are added when nothing is wrong."""
    workflow = args.get("workflow")
    graph = engine.export_workflow_graph(workflow=workflow)
    _annotate_graph_diagnostics(graph)
    return graph

# Mutating ops: bare op name → RewriteEngine method name. Each calls the method then save().
_MUTATION_OPS = {
    "createNode": "create_node",
    "createPort": "create_port",
    "createTaskType": "create_task_type",
    "createWorkflowType": "create_workflow_type",
    "connect": "connect",
    "deleteNode": "delete_node",
    "deleteEdge": "delete_edge",
    "deletePort": "delete_port",
    "updateNodeParameter": "update_node_parameter",
    "updateDefinitionAnnotation": "update_definition_annotation",
    "mergeDefinitionAnnotationArgs": "merge_definition_annotation_args",
    "removeDefinitionAnnotation": "remove_definition_annotation",
    "updateDefinitionParameter": "update_definition_parameter",
    "createEntityPort": "create_entity_port",
    "deleteEntityPort": "delete_entity_port",
    "reorderEntityPorts": "reorder_entity_ports",
    "renameNode": "rename_node",
    "renamePort": "rename_port",
    "updatePortType": "update_port_type",
    "moveNode": "move_node",
    "createScope": "create_scope",
    "updateScope": "update_scope",
    "editScope": "edit_scope",
}

#: The ops that wrote an `if_()` or a `loop()`, or took one away. They stay in
#: `SUPPORTED_OPS`, so that an editor that still sends one is told what to
#: write, and not that its op is unknown.
_CONSTRUCT_OPS = frozenset({"createIf", "createLoop", "wrapInIf", "wrapInLoop", "unwrapControl"})

#: The arguments that named a block of an `if_` or a `loop`, the construct
#: first: an editor may still send them empty, for the workflow's own body.
_BLOCK_ARGS = {
    "createNode": ("scope_control", "scope_branch"),
    "connect": ("scope_control", "scope_branch"),
    "checkConnection": ("scope_control", "scope_branch"),
    "moveNode": ("target_control", "target_scope"),
}


def _refuse_construct(op: str, args: dict[str, Any]) -> None:
    """A branch of a workflow is Python's own `if` and a loop its own `for`,
    which a person writes: refused are the ops of `_CONSTRUCT_OPS`, and an
    edit in a block of an `if_` or a `loop` that an old file has. One in the
    workflow's own body, with no construct named, is an edit as any, and its
    `_BLOCK_ARGS` are taken out of ``args``."""
    named = [args.pop(key, None) for key in _BLOCK_ARGS.get(op, ())]
    if op in _CONSTRUCT_OPS or any(named[:1]):
        raise RewriteError(
            message=(
                "wfpy has no if_() or loop() any more. Write Python's own "
                '"if" or "for" in the workflow\'s file.'
            ),
            diagnostic={"code": CONSTRUCT_GONE},
        )


# Legacy bare op name → canonical name advertised in getCapabilities.supportedOps.
_BARE_TO_CANONICAL = {"exportWorkflowGraph": "exportGraph"}

# supportedOps is GENERATED from the dispatch tables so it can never drift from what is
# actually handled. Always includes the discovery + checkConnection ops.
SUPPORTED_OPS = sorted(
    {"getCapabilities", "checkConnection"}
    | {_BARE_TO_CANONICAL.get(name, name) for name in _QUERY_OPS}
    | {_BARE_TO_CANONICAL.get(name, name) for name in _MUTATION_OPS}
    | _CONSTRUCT_OPS
)

#: What a request says of the node it names, beside its name: its id in the
#: drawing, the part of an `if` or a `for` it is in, and the line that made it.
_NODE_FIELDS = frozenset({"nodeId", "nodeScope", "nodeSource"})

# Declared feature flags (see contract v2). wfpy is the source-truth reference for edits. It
# has no control-flow nodes: a branch is Python's own `if`, a loop its own `for`, which
# `blockFrames` says an editor may write and change. Stable graph
# ids + a checkConnection preflight are available; per element source locations remain a
# follow-up.
FEATURES: dict[str, Any] = {
    "sourceTruthEdits": True,
    "stableIds": True,
    "sourceLocations": True,
    "checkConnection": True,
    "controlFlow": False,
    "layout": False,
    "expectedRevision": True,
    # A write that leaves bytes that are not UTF-8 in a file (a latin-1
    # file, an edit putting a character in one) is refused unless the
    # request says `nonUtf8Writes: true`: the caller reads and writes the
    # file as bytes, not as UTF-8 text, and the write is safe for it.
    "nonUtf8Writes": True,
    "partialGraph": True,
    # A rename or a delete of a class's port follows, or is refused by, the
    # workflows the IDE names as using the class (`usedIn`), in other files
    # too; `portUses {entity}` answers which those are.
    "portUsesAcrossFiles": True,
    "portUsesQuery": True,
    # `typeParameters {type}`: what to ask for before creating an instance.
    "typeParameters": True,
    # createNode writes `expressions: {name: source}` as given.
    "createNodeExpressions": True,
    # createNode takes `definedIn: <file>`, the file of the definition meant
    # where two modules of the project define the name.
    "createNodeDefinedIn": True,
    # mergeDefinitionAnnotationArgs takes `argRemovals: [name]`, the args to take out.
    "mergeArgRemovals": True,
    # `listTypeTemplates {kind}` lists the templates a class can be made from,
    # and createTaskType takes `template: <id>` (`wfpy.type_templates`).
    "typeTemplates": True,
    # `wfpy plan --format graph --unbuilt` gives the nodes and the connections
    # of each part of an `if` or a `for` that the run did not build.
    "unbuiltSide": True,
    # The `if` and `for` of a workflow's body: `createScope` and `updateScope`
    # write one and change its header, `editScope` does one of the `edits` a
    # frame says, `createNode` and `moveNode` take the part a node goes to
    # (`scope`), and the edits of a node take which node is meant (`nodeId`,
    # `nodeScope`, `nodeSource`).
    "blockFrames": True,
}


def features() -> dict[str, Any]:
    """`FEATURES`, and what is no flag: read as it is asked for, since it says
    what each installed engine takes, and a package with a mistake must not
    end the sidecar as it starts."""
    # The transports an @agent takes and what each takes (its
    # fields used, ignored and refused, a generation agent's options and
    # kinds), so that an editor draws the form of the node's transport and
    # never offers what the decorator refuses. A reader that only asks for
    # flags (`features[name] === true`) reads it as no flag.
    # `_generation_runtime.agent_transports` says what each part is.
    return {**FEATURES, "agentTransports": agent_transports()}


SIDECAR_CONTRACTS = {
    "sidecarOperation": "wf.sidecar-op/v1",
    "runEvents": "wf.run-events/v1",
}


def _capabilities_response() -> "SidecarResponse":
    return SidecarResponse(
        status="ok",
        file="",
        revision="",
        message="ok",
        diagnostic={
            "protocolVersion": PROTOCOL_VERSION,
            "supportedOps": SUPPORTED_OPS,
            "features": features(),
            "contracts": SIDECAR_CONTRACTS,
        },
    )


def _current_revision(file_path: str) -> str:
    """Best-effort content-hash of the on-disk source (for error envelopes):
    of its text as Python reads it, or of its bytes read as UTF-8 when
    Python cannot read it (`_source_bytes.lenient_text`)."""
    try:
        return _normalize_revision(_source_revision(lenient_text(file_path)[0]))
    except Exception:
        return ""


def _normalize_connect_args(args: dict[str, Any]) -> dict[str, Any]:
    """Accept canonical (`sourceId`/`targetId`) and shorthand (`source`/`target`)
    connection args in addition to the native `from_expr`/`to_expr`/`from_port`/
    `to_port`, normalizing to what `RewriteEngine.connect` expects: an id of the
    graph stays one here (`_read_ends`). An end given as an object is the
    structured form, under either name."""
    out = dict(args)
    for end, by_id, by_name in (("from", "sourceId", "source"), ("to", "targetId", "target")):
        if out.get(f"{end}_expr") is not None or out.get(f"{end}_port") is not None:
            continue
        raw = out.get(by_id, out.get(by_name))
        if isinstance(raw, dict):
            out[f"{end}_port"] = raw
        elif raw is not None and str(raw).strip():
            out[f"{end}_expr"] = str(raw).strip()
    for key in ("sourceId", "targetId", "source", "target"):
        out.pop(key, None)
    return out


def _read_ends(engine: RewriteEngine, args: dict[str, Any]) -> dict[str, Any]:
    """The arguments of a connection as `RewriteEngine.connect` takes them, an
    end given by an id or an expression as the source writes it. An id says the
    side of its port, which its text does not: one that stands on the other side
    of a connection is refused here (`end_given`). An end given as a port
    (`from_port`, `to_port`) stays the engine's to write."""
    args = _normalize_connect_args(args)
    workflow = str(args["workflow"]) if args.get("workflow") else None
    for key, side in (("from_expr", "out"), ("to_expr", "in")):
        if not args.get(key):
            continue
        args[key], on_its_side = engine.end_given(str(args[key]), side)
        if not on_its_side:
            code, message = side_refusal(args[key], side == "out")
            raise RewriteError(
                message=message, diagnostic={"code": code, "details": {"endpoint": args[key]}}
            )
    for key, side in (("from_expr", "out"), ("to_expr", "in")):
        if args.get(key):
            # A port is written by its attribute, whatever it is named.
            args[key] = engine.port_as_written(args[key], side, workflow)
    return args


#: What `RewriteEngine.connect` takes, of what a `checkConnection` may carry.
_CONNECT_ARGS = (
    "workflow",
    "from_expr",
    "to_expr",
    "from_port",
    "to_port",
)


def _annotate_graph_diagnostics(graph: dict[str, Any]) -> None:
    """Flag the edges a run refuses (partial-graph contract v2): each has its
    refusals in ``meta.diagnostics``, with ``isErrored`` and ``errorMessage``.
    The export says them in the edge's ``metadata`` (`rewrite._say_refused_edges`)
    and is ``partial`` for them. A clean graph is untouched."""
    for edge in graph.get("edges", []):
        refused = (edge.get("metadata") or {}).get("diagnostics")
        if not refused:
            continue
        meta = edge.get("meta")
        if not isinstance(meta, dict):
            meta = edge["meta"] = {}
        meta.setdefault("diagnostics", []).extend(
            {key: said[key] for key in ("severity", "code", "message")} for said in refused
        )
        meta["isErrored"] = True
        meta.setdefault("errorMessage", refused[0]["message"])


def _unparsed_graph(
    file_path: str, args: dict[str, Any], exc: cst.ParserSyntaxError | None
) -> dict[str, Any]:
    """The graph of a file that does not parse (partial-graph contract v2).

    It is drawn from a repaired copy of the text: the statements Python
    refuses are replaced, the rest is the file's, and every line keeps its
    number. The graph is `partial`, each fault is a file-level `syntax_error`
    at the line Python names, and a node or an edge written on a faulty line
    is flagged. The copy is for drawing: nothing is run and the file is not
    written.

    When no such copy can be made, or it has no workflow left to draw, the
    graph is empty and carries the errors, so the IDE shows an overlay and
    not a bare `status: error`.

    A file Python cannot read is drawn so too, from its bytes read as UTF-8,
    with the reason at its line (`load_drawable_module`)."""
    faults: tuple[SourceFault, ...] = ()
    source_text = ""
    workflow = args.get("workflow")
    try:
        engine = engine_to_draw(file_path)
        source_text, faults = engine.source_text, engine.faults
        graph = _export_graph(engine, args)
    except (cst.ParserSyntaxError, RewriteError, OSError):
        return unparsed_file_graph(
            file_path, str(workflow) if workflow else "", faults=faults, refused=exc
        )
    mark_faults(graph, faults, file_path, source_text)
    return graph


def _does_not_parse(file_path: str, op: str, exc: cst.ParserSyntaxError) -> SidecarResponse:
    """An op met a file that does not parse: refused, nothing written, with
    each fault at its line as the drawing says it (`syntax_error` entries
    of `fault_errors`, in ``errors``), never ``internal_error``."""
    try:
        _module, _text, faults = load_drawable_module(file_path)
    except (cst.ParserSyntaxError, RewriteError, OSError):
        faults = ()
    errors = fault_errors(faults, file_path) if faults else []
    if not errors:
        # The fault is the parser's alone (no repaired copy), or in another
        # file the op reads: said as libcst says it.
        errors = [
            {
                "severity": "error",
                "code": "syntax_error",
                "message": str(exc).splitlines()[0] if str(exc) else "syntax error",
                "location": {"file": file_path, "line": exc.raw_line},
            }
        ]
    first = errors[0]
    where = os.path.basename(str(first["location"].get("file") or file_path))
    return SidecarResponse(
        status="error",
        file=file_path,
        revision=_current_revision(file_path),
        message=(
            f"{where} does not parse (line {first['location'].get('line')}: "
            f"{first['message']}): {op} edits nothing until the file parses"
        ),
        diagnostic={"code": "source_does_not_parse", "errors": errors},
    )


def _check_connection(engine: RewriteEngine, args: dict[str, Any]) -> SidecarResponse:
    """Dry-run connection preflight (contract v2): what `connect` answers to the
    same request, with nothing written, and a preflight token where it would
    write. `semanticValidation` is `type` where both ports are read from the
    source, so that their sides and types were compared, else `existence`. It
    is `connect` itself, on an engine that is not saved, so that the two cannot
    answer apart: a refusal it raises is answered as `connect`'s is. An end
    that is missing is refused, never answered as a connection that is fine."""
    args = _read_ends(
        engine, {**args, "workflow": args.get("workflow") or args.get("network")}
    )
    workflow = str(args["workflow"]) if args.get("workflow") else None

    def _end(end: str, side: str) -> str | None:
        expr, port = args.get(f"{end}_expr"), args.get(f"{end}_port")
        if expr is None and port is not None:
            written = engine._port_expr_from_spec(port)
            expr = engine.port_as_written(written, side, workflow, shown=True)
        return engine.own_port_as_written(str(expr), workflow) if expr else None

    src_expr, dst_expr = _end("from", "out"), _end("to", "in")
    file_path = engine.file_path
    rev = _normalize_revision(engine.revision)

    if not src_expr or not dst_expr:
        return SidecarResponse(
            status="error", file=file_path, revision=rev,
            message="missing source or target endpoint", diagnostic={"code": "parse_error"},
        )

    engine.dry_run = True
    engine.connect(**{key: args[key] for key in _CONNECT_ARGS if args.get(key) is not None})
    engine.check_writable()

    token = hashlib.sha1(f"preflight:{src_expr}->{dst_expr}".encode("utf-8")).hexdigest()[:16]
    return SidecarResponse(
        status="ok",
        file=file_path,
        revision=rev,
        message="ok",
        diagnostic={
            "code": "connection_ok",
            "sourceExpr": src_expr,
            "targetExpr": dst_expr,
            "preflightToken": token,
            "semanticValidation": "type" if engine.ends_known else "existence",
            **({"warnings": engine.warnings} if engine.warnings else {}),
        },
    )


def _export_created_class(
    file_path: str, class_name: str, warnings: list[dict[str, str]] | None = None
) -> list[dict[str, str]] | None:
    """Re-export a freshly created class from its package, if it has one.

    Returns what the host needs to snapshot for undo — `[{file, revision}]` —
    or None when there was nothing to do: no package beside the file, no class
    name, or an `__init__.py` that already exports it. An `__init__.py`
    that cannot be read or written (its encoding, the default refusal of
    bytes that are not UTF-8, a write that fails) adds why to `warnings`,
    which the reply carries as `diagnostic.warnings`.

    Deliberately forgiving. This runs AFTER the edit the caller asked for has
    been written, so a failure here must not turn a successful node creation
    into an error; the node is real either way, and the missing export is a line
    the author can add. The reason is reported through the response instead.
    """
    if not class_name:
        return None
    export = None
    try:
        export = find_package_export(file_path, class_name)
        if export is None:
            return None
        before = read_source_text(export.init_path)
        after = apply_package_export(before, export)
        if after == before:
            return None
        _atomic_write_if_unchanged(
            export.init_path,
            expected_revision=_source_revision(before),
            text=after,
        )
        return [{
            "file": export.init_path,
            "revision": _normalize_revision(_source_revision(after)),
        }]
    except (SourceError, RewriteError, OSError) as exc:
        if warnings is not None and export is not None:
            if isinstance(exc, SourceError):
                code = exc.code
            elif isinstance(exc, RewriteError):
                code = str((exc.diagnostic or {}).get("code"))
            else:
                code = "write_failed"
            warnings.append({
                "code": code,
                "file": export.init_path,
                "message": f"{class_name} was not exported from its package: {exc}",
            })
        return None
    except Exception:
        return None


def _normalize_revision(revision: str) -> str:
    if not revision:
        return ""
    return revision if revision.startswith("sha256:") else f"sha256:{revision}"


@dataclasses.dataclass
class SidecarResponse:
    status: str
    file: str
    revision: str
    message: str | None = None
    diagnostic: dict[str, Any] | None = None
    changedFiles: list[dict[str, str]] | None = None
    """Other files this op wrote, as `{file, revision}`.

    An op edits `file`, and the host snapshots exactly that file to make the
    edit undoable. When an op has to touch a second one — a package's
    `__init__.py`, so a created class is exported the way its neighbours are —
    the host has to be told, or undo restores half the change and the reader is
    left with an export pointing at a class that no longer exists.

    Additive and optional: a host that does not read it is no worse off than
    before, and no op sets it unless it was ASKED to touch a second file.
    """


def _emit_response(resp: SidecarResponse) -> None:
    sys.stdout.write(json.dumps(dataclasses.asdict(resp)) + "\n")
    sys.stdout.flush()


def _bare_op(op: str) -> str:
    """Strip the runtime prefix and resolve canonical aliases to the dispatch key."""
    bare = op.split(".", 1)[1] if "." in op else op
    return _OP_ALIASES.get(bare, bare)


def _handle_request(payload: dict[str, Any]) -> SidecarResponse:
    if _bare_op(str(payload.get("op", ""))) != "exportWorkflowGraph":
        return _answer(payload)
    with one_text_of_each():  # a drawing, as `wfpy plan`'s
        return _answer(payload)


def _answer(payload: dict[str, Any]) -> SidecarResponse:
    op = _bare_op(str(payload.get("op", "")))
    if op == "protocolContracts":
        return _capabilities_response()

    file_path = str(payload.get("file", ""))
    if not file_path:
        return SidecarResponse(
            status="error",
            file="",
            revision="",
            message="Missing 'file' in request",
            diagnostic={"code": "parse_error"},
        )

    if op == "listTypeTemplates":
        # Asked of the folders around the file, not of its source: a file
        # that does not parse has the same templates.
        try:
            templates = list_type_templates(file_path, payload.get("args", {}) or {})
        except RewriteError as exc:
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_current_revision(file_path),
                message=str(exc),
                diagnostic=dict(exc.diagnostic or {}) or {"code": "rewrite_error"},
            )
        except Exception as exc:
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_current_revision(file_path),
                message=f"Unhandled error: {exc}",
                diagnostic={"code": "internal_error"},
            )
        return SidecarResponse(
            status="ok",
            file=file_path,
            revision=_current_revision(file_path),
            message="ok",
            diagnostic=templates,
        )

    if op == "pythonEnvironment":
        # Asked of the interpreter, not of the source: a file that does not
        # parse yet is imported from the same places.
        try:
            environment = python_environment(file_path)
        except Exception as exc:
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_current_revision(file_path),
                message=f"Unhandled error: {exc}",
                diagnostic={"code": "internal_error"},
            )
        return SidecarResponse(
            status="ok",
            file=file_path,
            revision=_current_revision(file_path),
            message="ok",
            diagnostic=environment,
        )

    try:
        module, source_text, revision = load_module(file_path)
        engine = RewriteEngine(file_path, module, source_text)
        args = payload.get("args", {}) or {}
        # The caller reads and writes the file as bytes (FEATURES). Only a
        # JSON true turns the refusal off: a string, a number or null is
        # refused, so that no value turns it off, or keeps it, by mistake.
        non_utf8 = args.pop("nonUtf8Writes", False)
        if non_utf8 is not True and non_utf8 is not False:
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_normalize_revision(revision),
                message=f"nonUtf8Writes takes true or false, not {json.dumps(non_utf8)}.",
                diagnostic={"code": "invalid_non_utf8_writes", "field": "nonUtf8Writes"},
            )

        if op == "updateNodeParameter":
            new_value = str(args.get("newValue", "")).strip()
            if len(new_value) > MAX_PARAMETER_TEXT_LENGTH:
                return SidecarResponse(
                    status="error",
                    file=file_path,
                    revision=_normalize_revision(revision),
                    message="parameter expression is too large",
                    diagnostic={"code": "payload_too_large"},
                )

        if op == "updateDefinitionParameter":
            parameter_text = str(args.get("parameterText", "")).strip()
            if len(parameter_text) > MAX_PARAMETER_TEXT_LENGTH:
                return SidecarResponse(
                    status="error",
                    file=file_path,
                    revision=_normalize_revision(revision),
                    message="parameter text is too large",
                    diagnostic={"code": "payload_too_large"},
                )

        # Optimistic concurrency (opt-in): if the client supplies expectedRevision,
        # the word of the drawing the edit was made on (`meta.sourceRevisions`),
        # reject the mutation when the on-disk source changed since then: the id of
        # a block is its number in the text, and is another block's in another text.
        # Stripped from args so it never reaches the engine method. The dry run of a
        # connection answers what the connection would.
        expected = (
            args.pop("expectedRevision", None)
            if op in _MUTATION_OPS or op in _CONSTRUCT_OPS or op == "checkConnection"
            else None
        )
        if expected is not None and _normalize_revision(revision) != _normalize_revision(str(expected)):
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_normalize_revision(revision),
                message=CHANGED_SINCE_DRAWN,
                diagnostic={
                    "code": "concurrent_source_modification",
                    "expectedRevision": _normalize_revision(str(expected)),
                    "actualRevision": _normalize_revision(revision),
                },
            )

        _refuse_construct(op, args)
        if op == "checkConnection":
            with non_utf8_writes(non_utf8):
                return _check_connection(engine, args)

        query = _QUERY_OPS.get(op)
        if query is not None:
            return SidecarResponse(
                status="ok",
                file=file_path,
                revision=_normalize_revision(revision),
                message="ok",
                diagnostic=query(engine, args),
            )

        method_name = _MUTATION_OPS.get(op)
        if method_name is None:
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_normalize_revision(revision),
                message=f"Unknown op: {op}",
                diagnostic={"code": "unknown_operation"},
            )

        # Accept canonical / shorthand connection args (sourceId/targetId/source/target).
        if op == "deleteEdge":
            args = _normalize_connect_args(args)
        if op == "connect":
            # What the run would refuse of it, `connect` itself refuses.
            args = _read_ends(engine, args)

        # OPT-IN. The host asks for this only when it can snapshot a second
        # file for undo; a host that cannot never sets it and never gets a
        # write it does not know about. That keeps the two repos free to ship
        # in either order.
        update_exports = bool(args.pop("updatePackageExports", False))
        created_name = str(args.get("name") or "") if update_exports else ""

        # An editor says of each node it names which one it is, whatever the op
        # needs: an edit of a class has no use for it.
        edit = getattr(engine, method_name)
        for key in _NODE_FIELDS.difference(inspect.signature(edit).parameters):
            args.pop(key, None)

        with non_utf8_writes(non_utf8):
            edit(**args)
            engine.save()

        # The other files the op wrote (the connections of a renamed port in
        # the workflows that use its class), for the host's undo.
        changed = [
            {"file": other.file_path, "revision": _normalize_revision(other.revision)}
            for other in engine.changed_companions()
        ] or None
        export_warnings: list[dict[str, str]] = []
        if update_exports:
            with non_utf8_writes(non_utf8):
                exported = _export_created_class(file_path, created_name, export_warnings)
            if exported:
                changed = [*(changed or []), *exported]
        return SidecarResponse(
            status="ok",
            file=file_path,
            revision=_normalize_revision(engine.revision),
            message="ok",
            # What the op says beside its edit: an @agent class it did not
            # check, one the decorator refuses as the edit leaves it, which
            # only an edit of the decorator's own arguments is refused for
            # (`RewriteEngine._check_agent_edits`), and what the export of a
            # created class says; and what the op answers (the id of the block
            # `createScope` wrote, of the part `editScope` did).
            diagnostic={
                **engine.answer,
                **(
                    {"warnings": [*engine.warnings, *export_warnings]}
                    if engine.warnings or export_warnings
                    else {}
                ),
            }
            or None,
            changedFiles=changed,
        )
    except cst.ParserSyntaxError as exc:
        # Partial-graph contract v2: an un-parseable file must NOT collapse the diagram for
        # the export op — return `status: ok` with a partial graph drawn from a repaired
        # copy of the text, carrying a file-level `syntax_error` for each fault. All OTHER
        # ops are refused: none of them edits a file that does not parse
        # (`_does_not_parse`, code `source_does_not_parse`).
        if op == "exportWorkflowGraph":
            return SidecarResponse(
                status="ok",
                file=file_path,
                revision=_current_revision(file_path),
                message="ok",
                diagnostic={
                    "graph": _unparsed_graph(file_path, payload.get("args", {}) or {}, exc)
                },
            )
        return _does_not_parse(file_path, str(op), exc)
    except RewriteError as exc:
        if op == "exportWorkflowGraph" and isinstance(exc, UnreadableSource):
            # A file Python cannot read is drawn as one that does not parse.
            graph = _unparsed_graph(file_path, payload.get("args", {}) or {}, None)
            return SidecarResponse(
                status="ok",
                file=file_path,
                revision=_current_revision(file_path),
                message="ok",
                diagnostic={"graph": graph},
            )
        # Structured errors (contract v2): every error carries a machine `code`, and the
        # envelope reports the current on-disk revision so clients can detect drift.
        diag = dict(exc.diagnostic) if isinstance(exc.diagnostic, dict) else {}
        diag.setdefault("code", "rewrite_error")
        return SidecarResponse(
            status="error",
            file=file_path,
            revision=_current_revision(file_path),
            message=str(exc),
            diagnostic=diag,
        )
    except Exception as exc:
        return SidecarResponse(
            status="error",
            file=file_path,
            revision=_current_revision(file_path),
            message=f"Unhandled error: {exc}",
            diagnostic={"code": "internal_error"},
        )


def run_sidecar() -> None:
    """Run a JSONL request loop on stdin/stdout."""
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            _emit_response(
                SidecarResponse(
                    status="error",
                    file="",
                    revision="",
                    message=f"Invalid JSON: {exc}",
                )
            )
            continue

        resp = _handle_request(payload)
        _emit_response(resp)


if __name__ == "__main__":
    run_sidecar()
