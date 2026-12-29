"""wfpy.sidecar — libcst-based rewrite service for diagram edits.

Implements a JSONL protocol over stdin/stdout so editors can issue semantic
graph edits (create node, connect, wrap in if/loop, etc.) and receive file
rewrite results.
"""

from __future__ import annotations

import dataclasses
import hashlib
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
from wfpy._source_bytes import SourceError, lenient_text, non_utf8_writes
from wfpy._source_bytes import source_text as read_source_text
from wfpy._source_repair import SourceFault
from wfpy._workflow_instance import discover_workflow_instances
from wfpy.package_exports import apply_package_export, find_package_export
from wfpy.rewrite import (
    RewriteEngine,
    RewriteError,
    UnreadableSource,
    _atomic_write_if_unchanged,
    _source_revision,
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
    _annotate_graph_diagnostics(engine, graph, str(workflow) if workflow else None)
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
    "createIf": "create_if",
    "createLoop": "create_loop",
    "wrapInIf": "wrap_in_if",
    "wrapInLoop": "wrap_in_loop",
    "unwrapControl": "unwrap_control",
    "moveNode": "move_node",
}

# Legacy bare op name → canonical name advertised in getCapabilities.supportedOps.
_BARE_TO_CANONICAL = {"exportWorkflowGraph": "exportGraph"}

# supportedOps is GENERATED from the dispatch tables so it can never drift from what is
# actually handled. Always includes the discovery + checkConnection ops.
SUPPORTED_OPS = sorted(
    {"getCapabilities", "checkConnection"}
    | {_BARE_TO_CANONICAL.get(name, name) for name in _QUERY_OPS}
    | {_BARE_TO_CANONICAL.get(name, name) for name in _MUTATION_OPS}
)

# Declared feature flags (see contract v2). wfpy is the source-truth reference for edits and
# owns control-flow ops. Stable graph ids + a checkConnection preflight are available; per
# element source locations remain a follow-up.
FEATURES: dict[str, Any] = {
    "sourceTruthEdits": True,
    "stableIds": True,
    "sourceLocations": True,
    "checkConnection": True,
    "controlFlow": True,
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
    # Not a flag: the transports an @agent takes and what each takes (its
    # fields used, ignored and refused, a generation agent's options and
    # kinds), so that an editor draws the form of the node's transport and
    # never offers what the decorator refuses. A reader that only asks for
    # flags (`features[name] === true`) reads it as no flag.
    # `_generation_runtime.agent_transports` says what each part is.
    "agentTransports": agent_transports(),
}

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
            "features": FEATURES,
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


def _endpoint_to_expr(value: Any) -> str | None:
    """Map a connection endpoint (canonical id, or a raw source expression) to the
    Python expression written into `connect(...)`.

    - `n:<node>:p:<port>`, `n:<node>:in:p:<port>`  → `<node>.<port>`
    - `wf:<port>` / `wf:in:<port>` → `"<port>"` (string-boundary form)
    - anything else is assumed to already be an expression (e.g. `task1.Out`).
    """
    s = str(value).strip()
    if not s:
        return None
    if s.startswith("n:") and ":p:" in s:
        # The delimiter is the LAST ":p:" (node/port are colon-free identifiers).
        node_id, _, port = s.rpartition(":p:")
        node = node_id[2:].partition(":")[0]
        return f"{node}.{port}"
    if s.startswith("wf:"):
        return json.dumps(s.rpartition(":p:")[2] if ":p:" in s else s.split(":")[-1])
    return s


def _wrong_side(source: Any, target: Any) -> tuple[str, str, dict[str, Any]] | None:
    """The refusal of a connection whose ends are given by ids that say
    their side (`n:<node>:in:p:<port>`, `wf:out:<port>`: the ids of a name on
    both sides), where a side is not the end's: written as text it would join
    the other port of the name. None for any other end."""

    def side(value: Any) -> str | None:
        parts = str(value).strip().split(":")
        if len(parts) == 5 and parts[0] == "n" and parts[3] == "p" and parts[2] in ("in", "out"):
            return parts[2]
        if len(parts) == 3 and parts[0] == "wf" and parts[1] in ("in", "out"):
            # The workflow's own input is a source inside it.
            return "out" if parts[1] == "in" else "in"
        return None

    if side(source) == "in":
        return "invalid_source_direction", "source port is not an output", {"endpoint": source}
    if side(target) == "out":
        return "invalid_target_direction", "target port is not an input", {"endpoint": target}
    return None


def _normalize_connect_args(args: dict[str, Any]) -> dict[str, Any]:
    """Accept canonical (`sourceId`/`targetId`) and shorthand (`source`/`target`)
    connection args in addition to the native `from_expr`/`to_expr`/`from_port`/
    `to_port`, normalizing to what `RewriteEngine.connect` expects."""
    out = dict(args)
    if out.get("from_expr") is None and out.get("from_port") is None:
        raw = out.get("sourceId", out.get("source"))
        expr = _endpoint_to_expr(raw) if raw is not None else None
        if expr is not None:
            out["from_expr"] = expr
    if out.get("to_expr") is None and out.get("to_port") is None:
        raw = out.get("targetId", out.get("target"))
        expr = _endpoint_to_expr(raw) if raw is not None else None
        if expr is not None:
            out["to_expr"] = expr
    for key in ("sourceId", "targetId", "source", "target"):
        out.pop(key, None)
    return out


def _scope_is_ancestor(a: str, b: str) -> bool:
    """True if scope `a` contains scope `b` (root contains all; same is contained)."""
    return a == "scope:root" or b == a or b.startswith(a + "/")


def _scopes_compatible(a: str, b: str) -> bool:
    """A connection is allowed when its endpoints share a scope or one nests the other;
    siblings (e.g. an if's `then` vs `else`) are incompatible."""
    return a == b or _scope_is_ancestor(a, b) or _scope_is_ancestor(b, a)


def _validate_connection(
    engine: RewriteEngine, workflow: str | None, src_expr: str, dst_expr: str
) -> tuple[tuple[str, str, dict[str, Any]] | None, str]:
    """Validate a connection over the resolved graph: existence → scope → direction →
    type. Returns `((code, message, details) | None, semanticValidation)` — the first
    element is the rejection (or None if valid); checks degrade to existence-only when a
    port's `class Ports` metadata can't be resolved. Shared by the `checkConnection`
    dry-run and the actual `connect` mutation so both enforce the same rules."""

    def _node_of(expr: str) -> str | None:
        return expr.split(".", 1)[0] if "." in expr else None

    instances = set(engine.list_instance_names(workflow=workflow) if workflow else engine.list_instance_names())
    for expr in (src_expr, dst_expr):
        node = _node_of(expr)
        if node is not None and node not in instances:
            return ("parse_error", f"unknown node: {node}", {"endpoint": expr}), "existence"

    # Scope: reject incompatible control-flow scopes (e.g. an if's `then` vs `else`);
    # same-or-nested is allowed.
    scopes = engine.instance_scopes(workflow=workflow) if workflow else engine.instance_scopes()
    src_scope = scopes.get(_node_of(src_expr) or "")
    dst_scope = scopes.get(_node_of(dst_expr) or "")
    if src_scope and dst_scope and not _scopes_compatible(src_scope, dst_scope):
        return (
            "cross_scope_disallowed",
            "cross-scope connection is not allowed",
            {"sourceScope": src_scope, "targetScope": dst_scope},
        ), "scope"

    types = engine.instance_types(workflow=workflow)

    def _meta(expr: str) -> dict[str, str] | None:
        if "." not in expr:
            return None
        node, port = expr.split(".", 1)
        type_name = types.get(node)
        return engine.port_metadata(type_name, port) if type_name else None

    src_meta, dst_meta = _meta(src_expr), _meta(dst_expr)
    validation = "type" if (src_meta and dst_meta) else "existence"

    if src_meta and src_meta.get("direction") not in ("out", "inout"):
        return ("invalid_source_direction", "source port is not an output", {"endpoint": src_expr}), validation
    if dst_meta and dst_meta.get("direction") not in ("in", "inout"):
        return ("invalid_target_direction", "target port is not an input", {"endpoint": dst_expr}), validation
    if src_meta and dst_meta:
        st, dt = src_meta.get("type", ""), dst_meta.get("type", "")
        if st and dt and st != dt and st != "Any" and dt != "Any":
            return ("type_mismatch", "port type mismatch", {"sourceType": st, "targetType": dt}), validation

    return None, validation


def _connection_written(
    engine: RewriteEngine, workflow: str | None, args: dict[str, Any], src_expr: str, dst_expr: str
) -> tuple[str, str, dict[str, Any]] | None:
    """The refusal of a connection the workflow already writes, as `connect`
    gives it (`RewriteEngine.connection_written`), for the dry run; None when
    there is none or the workflow cannot be read."""
    from wfpy.graph import duplicate_connection_refusal

    try:
        fn, body = engine._get_workflow_body(workflow)
        block = engine._find_scope_block(
            body, args.get("scope_control"), args.get("scope_branch")
        )
    except RewriteError:
        return None
    line = engine.connection_written(fn, block, src_expr, dst_expr)
    if line is None:
        return None
    return (
        "duplicate_connection",
        duplicate_connection_refusal(src_expr, dst_expr, line),
        {"source": src_expr, "target": dst_expr, "line": line},
    )


def _edge_endpoint_expr(endpoint: Any) -> str | None:
    """Map a graph edge endpoint dict (`{kind, nodeId, port, ...}`) to the
    `node.port` expression `_validate_connection` consumes. Returns None for
    workflow-boundary endpoints (no node.port to validate against `class Ports`)."""
    if not isinstance(endpoint, dict):
        return None
    if endpoint.get("kind") != "node":
        return None
    node_id = str(endpoint.get("nodeId", "")).strip()
    port = str(endpoint.get("port", "")).strip()
    if not node_id or not port:
        return None
    return f"{node_id}.{port}"


def _annotate_graph_diagnostics(
    engine: RewriteEngine, graph: dict[str, Any], workflow: str | None
) -> None:
    """Additively flag bad edges in an exported graph (partial-graph contract v2).

    For each edge whose endpoints are `node.port` expressions, re-run the shared
    `_validate_connection`; if it rejects the edge, attach `meta.diagnostics` /
    `isErrored` / `errorMessage` to THAT edge (without dropping it or touching any
    existing edge field). Sets `graph["partial"] = True` only when at least one
    element or file diagnostic exists. Purely additive: a clean graph is untouched."""
    wf = workflow or graph.get("workflow")
    wf = str(wf) if wf else None
    has_diagnostic = False

    for edge in graph.get("edges", []):
        if not isinstance(edge, dict):
            continue
        src_expr = _edge_endpoint_expr(edge.get("from"))
        dst_expr = _edge_endpoint_expr(edge.get("to"))
        if not src_expr or not dst_expr:
            continue
        try:
            err, _ = _validate_connection(engine, wf, src_expr, dst_expr)
        except Exception:
            continue
        if err is None:
            continue
        # The "unknown node" existence rejection is a parse_error code that doesn't map
        # to an element-level code; only the connection codes (type/direction/scope/port)
        # are element diagnostics, so skip a bare existence failure here.
        code, message, _details = err
        if code == "parse_error":
            continue
        meta = edge.get("meta")
        if not isinstance(meta, dict):
            meta = {}
            edge["meta"] = meta
        meta.setdefault("diagnostics", []).append(
            {"severity": "error", "code": code, "message": message}
        )
        meta["isErrored"] = True
        meta.setdefault("errorMessage", message)
        has_diagnostic = True

    if has_diagnostic:
        graph["partial"] = True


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
        module, source_text, faults = load_drawable_module(file_path)
        graph = _export_graph(RewriteEngine(file_path, module, source_text, faults), args)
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
    """Dry-run connection preflight (contract v2): validates existence → scope →
    direction → type and returns a preflight token. `semanticValidation` reports the
    depth reached."""
    workflow = args.get("workflow") or args.get("network")
    wf = str(workflow) if workflow else None
    src_expr = _endpoint_to_expr(args.get("sourceId", args.get("source")))
    dst_expr = _endpoint_to_expr(args.get("targetId", args.get("target")))
    file_path = engine.file_path
    rev = _normalize_revision(engine.revision)

    if not src_expr or not dst_expr:
        return SidecarResponse(
            status="error", file=file_path, revision=rev,
            message="missing source or target endpoint", diagnostic={"code": "parse_error"},
        )

    # The ports as `connect` would write them, or its refusal.
    src_expr = engine.port_as_written(src_expr, "out", wf)
    dst_expr = engine.port_as_written(dst_expr, "in", wf)
    err, validation = _validate_connection(engine, wf, src_expr, dst_expr)
    if err is None:
        err = _wrong_side(
            args.get("sourceId", args.get("source")), args.get("targetId", args.get("target"))
        )
    if err is None:
        err = _connection_written(engine, wf, args, src_expr, dst_expr)
    if err:
        code, message, details = err
        return SidecarResponse(
            status="error", file=file_path, revision=rev, message=message,
            diagnostic={"code": code, "details": details},
        )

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
            "semanticValidation": validation,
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

        if op == "checkConnection":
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

        # Optimistic concurrency (opt-in): if the client supplies expectedRevision,
        # reject the mutation when the on-disk source changed since they last read it.
        # Stripped from args so it never reaches the engine method.
        expected = args.pop("expectedRevision", None)
        if expected is not None and _normalize_revision(revision) != _normalize_revision(str(expected)):
            return SidecarResponse(
                status="error",
                file=file_path,
                revision=_normalize_revision(revision),
                message="source changed since expectedRevision",
                diagnostic={
                    "code": "concurrent_source_modification",
                    "expectedRevision": _normalize_revision(str(expected)),
                    "actualRevision": _normalize_revision(revision),
                },
            )

        # Accept canonical / shorthand connection args (sourceId/targetId/source/target).
        if op == "connect":
            wrong_side = _wrong_side(
                args.get("sourceId", args.get("source")), args.get("targetId", args.get("target"))
            )
            args = _normalize_connect_args(args)
            workflow = str(args["workflow"]) if args.get("workflow") else None
            for key, side in (("from_expr", "out"), ("to_expr", "in")):
                if args.get(key):
                    # A port is written by its attribute, whatever it is named.
                    args[key] = engine.port_as_written(str(args[key]), side, workflow)
            # Enforce the connection preflight on the actual mutation:
            # reject a cross-scope / wrong-direction / type-mismatched edge at write time,
            # not just on the checkConnection dry-run. Only when both endpoints are exprs.
            src_expr, dst_expr = args.get("from_expr"), args.get("to_expr")
            err = None
            if src_expr and dst_expr:
                err, _ = _validate_connection(engine, workflow, str(src_expr), str(dst_expr))
            err = err or wrong_side
            if err:
                code, message, details = err
                return SidecarResponse(
                    status="error",
                    file=file_path,
                    revision=_normalize_revision(revision),
                    message=message,
                    diagnostic={"code": code, "details": details},
                )

        # OPT-IN. The host asks for this only when it can snapshot a second
        # file for undo; a host that cannot never sets it and never gets a
        # write it does not know about. That keeps the two repos free to ship
        # in either order.
        update_exports = bool(args.pop("updatePackageExports", False))
        created_name = str(args.get("name") or "") if update_exports else ""

        with non_utf8_writes(non_utf8):
            getattr(engine, method_name)(**args)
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
            # created class says.
            diagnostic=(
                {"warnings": [*engine.warnings, *export_warnings]}
                if engine.warnings or export_warnings
                else None
            ),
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
