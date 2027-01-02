from __future__ import annotations

import ast
import inspect
import traceback
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

from wfpy._connect_calls import ConnectNames
from wfpy._graph_export import add_blocks, port_id
from wfpy._project_index import ProjectIndex
from wfpy._static_plan import static_graph_document
from wfpy._source_bytes import lenient_text, revision_of
from wfpy.graph import ActorRecord
from wfpy.graph import export_graph_json
from wfpy._node_names import BodyNames
from wfpy._node_rules import NodeRuleBroken
from wfpy._port_value import CODE as PORT_NOT_A_VALUE
from wfpy._port_value import PortIsNoValue
from wfpy.graph import (
    ConnectionRefused, ControlRefused, WorkflowGraph, connect, node_definition,
    refused_connections
)


@dataclass
class PartialError:
    message: str
    file: str
    line: int | None = None
    column: int | None = None


def _format_exc(exc: BaseException) -> str:
    if isinstance(exc, (ControlRefused, NodeRuleBroken, PortIsNoValue)):
        return str(exc)  # wfpy's words, as `wfpy run` prints them
    return f"{type(exc).__name__}: {exc}"


def build_partial_graph(
    file_path: str,
    workflow_name: str | None,
    exc: BaseException,
    *,
    imports: bool = True,
    revision: str | None = None,
) -> dict[str, Any]:
    """Build a best-effort graph from a Python workflow file.

    This is the ``wfpy plan --best-effort`` fallback used when a workflow fails
    to elaborate (e.g. a ``connect()`` to a non-existent port raised), or when
    the file itself does not import (``imports=False``: ``exc`` is what the
    import raised, and it is not tried a second time).

    The strategy is to reproduce the *normal* graph build as faithfully as
    possible: import the (importable) module, instantiate the real ``@task``
    classes so nodes carry their REAL ports/kind/meta, and replay the
    ``connect()`` calls one-by-one. A connect (or statement) that raises is
    recorded as a located :class:`PartialError` and skipped, so the rest of the
    graph still renders — instead of collapsing into synthetic boundary-port
    nodes.

    If the module itself cannot be imported, or does not parse, the graph is
    the static reading of the file (``_static_plan``): its nodes, their ports
    and its edges as the source declares them, with the error at its line and
    on the nodes it belongs to. Where that reading cannot be made either, a
    conservative AST-only stub keeps at least the node names.

    `revision` is the word for the text the file had before its import was
    tried (`_source_bytes.revision_of`), which the graph says in its
    ``meta.sourceRevisions``; with none, that of its text now, before this
    reads or imports it.
    """
    file_path = str(Path(file_path).resolve())
    if revision is None:
        try:
            revision = revision_of(lenient_text(file_path)[0])
        except OSError:
            pass
    document = _partial_graph(file_path, workflow_name, exc, imports)
    if revision is not None and not isinstance(exc, ConnectionRefused):
        # A graph the runtime made and refused says its own, of its workflow's file.
        document["graph"].setdefault("meta", {})["sourceRevisions"] = {file_path: revision}
    return document


def _partial_graph(
    file_path: str, workflow_name: str | None, exc: BaseException, imports: bool
) -> dict[str, Any]:
    if isinstance(exc, ConnectionRefused):
        # The body ran to its end: the graph it made, the error on it.
        return _finalize_graph(exc.graph, [], partial=True)
    top_error = PartialError(message=_format_exc(exc), file=file_path)
    if isinstance(exc, NodeRuleBroken) and exc.at is not None:
        top_error.file, top_error.line = exc.at
    errors: list[PartialError] = [top_error]

    try:
        source, _unreadable = lenient_text(file_path)
    except Exception as read_exc:  # pragma: no cover - I/O failure
        errors.append(PartialError(message=_format_exc(read_exc), file=file_path))
        graph = WorkflowGraph(name=workflow_name or "workflow")
        return _finalize_graph(graph, errors, partial=True)

    try:
        module_ast = ast.parse(source, filename=file_path)
    except SyntaxError as syn:
        drawn = static_graph_document(file_path, workflow_name, syn)
        if drawn is not None:
            return drawn
        errors.append(PartialError(
            message=f"SyntaxError: {syn.msg}",
            file=file_path,
            line=syn.lineno,
            column=syn.offset,
        ))
        graph = WorkflowGraph(name=workflow_name or "workflow")
        return _finalize_graph(graph, errors, partial=True)

    target_fn = _find_workflow_fn(module_ast, workflow_name)
    if target_fn is None and not imports:
        # A file of workflows written as classes only has no function to
        # replay, but the static reading draws it.
        drawn = static_graph_document(file_path, workflow_name, exc)
        if drawn is not None:
            return drawn
    if target_fn is None:
        errors.append(PartialError(message="Workflow function not found", file=file_path))
        graph = WorkflowGraph(name=workflow_name or "workflow")
        return _finalize_graph(graph, errors, partial=True)

    # Preferred path: import the module so we can build nodes from the REAL
    # task classes (real ports / kind / meta), exactly like the success path.
    module = _try_import_module(file_path) if imports else None
    if module is not None:
        graph, failed_connects = _build_from_real_module(module, target_fn, workflow_name, file_path, errors)
    else:
        drawn = static_graph_document(file_path, workflow_name, exc)
        if drawn is not None:
            return drawn
        graph = _build_from_ast_stub(target_fn, workflow_name, file_path, errors)
        failed_connects = []

    _dedup_errors(errors, top_error)
    _add_refused(errors, graph)
    return _finalize_graph(
        graph,
        errors,
        partial=True,
        failed_connects=failed_connects,
        file_path=file_path,
        replayed=target_fn if module is not None else None,
        values=_defaults_of(module, target_fn.name),
    )


# ───────────────────────────────────────────────────────────────────────────
# Real-module path: reuse the normal build so nodes carry real ports.
# ───────────────────────────────────────────────────────────────────────────


def _try_import_module(file_path: str) -> Any | None:
    """Import the workflow module using the normal CLI loader.

    Returns the imported module, or ``None`` if importing fails (in which case
    the AST stub fallback is used). Only the workflow *elaboration* is expected
    to have raised, so this import normally succeeds.
    """
    try:
        from wfpy.cli import _load_module
    except Exception:
        return None
    try:
        return _load_module(file_path)
    except SystemExit:
        return None
    except Exception:
        return None


def _build_from_real_module(
    module: Any,
    target_fn: ast.FunctionDef,
    workflow_name: str | None,
    file_path: str,
    errors: list[PartialError],
) -> tuple[WorkflowGraph, list[dict[str, Any]]]:
    """Replay the workflow body using the real imported classes.

    Each top-level statement of the workflow function is executed individually
    inside the active graph context, using the module's globals. Actor
    assignments register real nodes (with real ports) via the task ``__init__``;
    ``connect()`` calls attach to the real ports. A statement that raises is
    recorded as a located error and skipped — a failed connect therefore does
    NOT fall back to synthesizing boundary-port nodes.

    Returns the graph plus a list of the ``connect()`` calls that failed (with
    their endpoint expressions, line, and message) so the offending node can be
    flagged after export.
    """
    graph = WorkflowGraph(name=workflow_name or target_fn.name or "workflow")
    # A node whose class a run refuses is drawn all the same, with the error.
    graph.refused = []
    graph.values_asked = []
    definition = _definition_of(module, target_fn.name)
    if definition is not None:
        from wfpy.runner import _declared_port_sources

        # Where the workflow's own ports are declared, as a run's graph says it.
        graph.port_sources = _declared_port_sources(definition)
    failed_connects: list[dict[str, Any]] = []
    unsound: set[str] = set()

    # Shared namespace seeded from the module globals, used as both globals and
    # locals so statements can reference names bound by earlier statements.
    ns: dict[str, Any] = dict(getattr(module, "__dict__", {}))
    ns.update(_defaults_of(module, target_fn.name))

    # Mark that we're inside a workflow builder body so that sub-workflow calls
    # (e.g. ``turnus_trace_project()``) compose as actor proxies (with real
    # ports) instead of returning ``None`` — same as the normal build path.
    depth_token = None
    try:
        from wfpy.core import _active_wf_builder_depth

        depth_token = _active_wf_builder_depth.set(_active_wf_builder_depth.get() + 1)
    except Exception:
        depth_token = None

    try:
        with graph:
            for stmt in target_fn.body:
                if _is_docstring(stmt) or isinstance(stmt, ast.Pass):
                    continue
                returns = isinstance(stmt, ast.Return)
                if isinstance(stmt, ast.Return):
                    if stmt.value is None:
                        break
                    # `return connect(...)`: what it returns is made as a line.
                    stmt = ast.copy_location(ast.Expr(value=stmt.value), stmt)
                endpoints = _connect_endpoints(stmt, ns)
                before = len(errors)
                asked = len(graph.values_asked)
                had = dict(ns)
                gone = _exec_stmt(stmt, ns, file_path, errors, graph)
                stopped = len(graph.values_asked) > asked
                _drop_what_follows(stmt, had, ns, errors, before, unsound, stopped)
                if gone:
                    # `c = if_(p.Out)`: a run stops here, and `with c.then:`
                    # below fails for that alone.
                    unsound |= _stored(stmt)
                if endpoints is not None and len(errors) > before:
                    failed_connects.append({
                        "from": endpoints[0],
                        "to": endpoints[1],
                        "line": getattr(stmt, "lineno", None),
                        "message": errors[-1].message,
                    })
                if returns:
                    break  # a run makes nothing below it
    finally:
        if depth_token is not None:
            try:
                from wfpy.core import _active_wf_builder_depth

                _active_wf_builder_depth.reset(depth_token)
            except Exception:
                pass

    # Each node named as a run names it (`_node_names`): the name its making
    # statement binds it to, else the first bound of the body's names that
    # hold it at the end. The body's names only: the module's globals in `ns`
    # are none of its locals.
    body = BodyNames(target_fn)
    graph.name_from_the_body(
        {name: ns[name] for name in body.first if name in ns and name not in body.not_local},
        body,
    )

    return graph, failed_connects


def _definition_of(module: Any, name: str) -> Any | None:
    """The `WorkflowDef` of the workflow ``name`` of ``module``, if it is one."""
    return getattr(getattr(module, name, None), "_wfpy_workflow", None)


def _defaults_of(module: Any, name: str) -> dict[str, Any]:
    """What a run gives the parameters of the workflow function ``name``."""
    builder = getattr(_definition_of(module, name), "builder_fn", None)
    if builder is None:
        return {}
    given = inspect.signature(builder).parameters.values()
    return {one.name: one.default for one in given if one.default is not one.empty}


_End = tuple["str | None", "str | None"]


def _connect_endpoints(stmt: ast.stmt, ns: dict[str, Any]) -> tuple[_End, _End] | None:
    """The two ends, each ``(node, port)``, if ``stmt`` is a ``connect(a, b)``,
    by whatever name ``ns`` has it, its value kept or not (``c = connect(a, b)``)."""
    call = stmt.value if isinstance(stmt, (ast.Expr, ast.Assign, ast.AnnAssign)) else None
    if isinstance(call, ast.Call) and _held(call.func, ns) is connect:
        if (ends := _connect_ends(call)) is not None:
            return _parse_endpoint(ends[0]), _parse_endpoint(ends[1])
    return None


def _held(name: ast.expr, ns: dict[str, Any]) -> Any:
    """What a name of the body, or a module's by it (``wfpy.connect``), holds."""
    if isinstance(name, ast.Name):
        return ns.get(name.id)
    if isinstance(name, ast.Attribute):
        module = _held(name.value, ns)
        return getattr(module, name.attr, None) if isinstance(module, ModuleType) else None
    return None


def _connect_ends(call: ast.Call) -> tuple[ast.expr, ast.expr] | None:
    """The source and the target a ``connect()`` call is given, by their places
    or by their names."""
    given = dict(zip(("source", "target"), call.args))
    given.update((keyword.arg, keyword.value) for keyword in call.keywords if keyword.arg)
    if "source" not in given or "target" not in given:
        return None
    return given["source"], given["target"]


def _exec_stmt(
    stmt: ast.stmt,
    ns: dict[str, Any],
    file_path: str,
    errors: list[PartialError],
    graph: WorkflowGraph | None = None,
) -> bool:
    """Execute a single workflow statement, recording any failure as located:
    whether that was a call of `if_` or `loop`, which wfpy has no more.
    With `graph`, the statement's code is the graph's builder code while it
    runs, so that a node it makes records where (`ActorRecord.made_at`)."""
    try:
        code = compile(
            ast.Module(body=[stmt], type_ignores=[]),
            filename=file_path,
            mode="exec",
        )
    except Exception as ex:  # pragma: no cover - compile failure on a stmt
        errors.append(PartialError(
            message=_format_exc(ex), file=file_path, line=getattr(stmt, "lineno", None)
        ))
        return False

    if graph is not None:
        graph.builder_code = code
    try:
        exec(code, ns, ns)
    except PortIsNoValue as refused:
        # Said with those the drawing went on after (`_mark_values_asked`).
        if graph is None or graph.values_asked is None:
            raise
        graph.values_asked.append(refused)
    except ControlRefused as gone:
        # At the call itself, which a helper's line may make.
        frames = traceback.extract_tb(gone.__traceback__)
        at = next(one for one in reversed(frames) if one.filename != connect.__code__.co_filename)
        errors.append(PartialError(message=_format_exc(gone), file=at.filename, line=at.lineno))
        return True
    except Exception as ex:
        errors.append(PartialError(
            message=_format_exc(ex), file=file_path, line=getattr(stmt, "lineno", None)
        ))
    return False


def _stored(stmt: ast.stmt) -> set[str]:
    """The names ``stmt`` binds, its blocks' too."""
    return {
        name.id
        for name in ast.walk(stmt)
        if isinstance(name, ast.Name) and isinstance(name.ctx, ast.Store)
    }


def _drop_what_follows(
    stmt: ast.stmt,
    had: dict[str, Any],
    ns: dict[str, Any],
    errors: list[PartialError],
    before: int,
    unsound: set[str],
    stopped: bool,
) -> None:
    """Leave out of ``errors`` (``before`` the statement ``stmt``) what it
    failed on for the answer that the drawing gave in the place of a run, which
    stops at a port used as a value: in ``stmt`` itself (``stopped``), or by a
    name of ``unsound``, which holds such an answer or was not bound for one.
    ``had`` is what the names held before ``stmt``, and ``ns`` after it."""
    names = [node for node in ast.walk(stmt) if isinstance(node, ast.Name)]
    reads = {name.id for name in names if isinstance(name.ctx, ast.Load)}
    if isinstance(stmt, ast.AugAssign) and isinstance(stmt.target, ast.Name):
        reads.add(stmt.target.id)
    follows = stopped or not reads.isdisjoint(unsound)
    failed = len(errors) > before
    if follows:
        del errors[before:]
    # The names of a comprehension are its own.
    own = {
        id(name)
        for part in ast.walk(stmt) if isinstance(part, ast.comprehension)
        for name in ast.walk(part.target)
    }
    for part in ast.walk(stmt) if follows else ():
        # `d["a"] = p.Out >> q.In`: what `d` holds now.
        if isinstance(part, ast.Subscript) and isinstance(part.ctx, ast.Store):
            if isinstance(part.value, ast.Name):
                unsound.add(part.value.id)
    for name in names:
        if isinstance(name.ctx, ast.Store) and id(name) not in own:
            # A node is one whatever its condition is, but one that the name
            # held before a statement that failed.
            held = ns.get(name.id)
            if follows and (not node_definition(held) or failed and held is had.get(name.id)):
                unsound.add(name.id)
            else:
                unsound.discard(name.id)


def _is_docstring(stmt: ast.stmt) -> bool:
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and isinstance(stmt.value.value, str)
    )


# ───────────────────────────────────────────────────────────────────────────
# AST stub fallback: used only when the module cannot be imported.
# ───────────────────────────────────────────────────────────────────────────


def _build_from_ast_stub(
    target_fn: ast.FunctionDef,
    workflow_name: str | None,
    file_path: str,
    errors: list[PartialError],
) -> WorkflowGraph:
    graph = WorkflowGraph(name=workflow_name or "workflow")
    names = ConnectNames(Path(file_path).resolve(), ProjectIndex.for_file(file_path))
    with graph:
        for stmt in target_fn.body:
            _collect_partial(stmt, graph, errors, file_path, names)
    return graph


def _find_workflow_fn(module: ast.Module, workflow_name: str | None) -> ast.FunctionDef | None:
    funcs = [n for n in module.body if isinstance(n, ast.FunctionDef)]
    # Also consider functions nested under decorators are top-level FunctionDef.
    if workflow_name:
        for fn in funcs:
            if fn.name == workflow_name:
                return fn
    if funcs:
        return funcs[0]
    return None


def _collect_partial(
    stmt: ast.stmt,
    graph: WorkflowGraph,
    errors: list[PartialError],
    file_path: str,
    names: ConnectNames,
) -> None:
    call = getattr(stmt, "value", None)
    if isinstance(call, ast.Call) and names.is_connect(ast.unparse(call.func), stmt.lineno):
        if (ends := _connect_ends(call)) is not None:
            from_expr, to_expr = map(_expr_text, ends)
            try:
                connect(from_expr, to_expr)
            except Exception as ex:
                errors.append(PartialError(message=_format_exc(ex), file=file_path, line=stmt.lineno))
        return

    if isinstance(stmt, ast.Assign) and stmt.targets:
        target = stmt.targets[0]
        if isinstance(target, ast.Name) and isinstance(stmt.value, ast.Call):
            if names.gone(ast.unparse(stmt.value.func), stmt.lineno) is not None:
                return  # `c = if_(p.Out)`: no node
            class_name = _call_name(stmt.value.func) or "Unknown"
            try:
                meta = _stub_task_meta(class_name)
                instance = _StubInstance(class_name, meta)
                instance._wfpy_instance_name = target.id
                graph.actors[target.id] = ActorRecord(
                    instance_name=target.id,
                    instance=instance,
                    meta=meta,
                )
                graph._creation_order.append(("actor", target.id))
            except Exception as ex:
                errors.append(PartialError(message=_format_exc(ex), file=file_path, line=stmt.lineno))
        return

    for child in ast.iter_child_nodes(stmt):
        if isinstance(child, ast.stmt):
            _collect_partial(child, graph, errors, file_path, names)


def _call_name(func: ast.AST) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


def _expr_text(expr: ast.AST) -> str:
    # A workflow port is the string's value, as the runtime names it: not
    # its source text in quotes.
    if isinstance(expr, ast.Constant) and isinstance(expr.value, str):
        return expr.value
    try:
        return ast.unparse(expr)
    except Exception:
        return ""


class _StubInstance:
    def __init__(self, class_name: str, meta: Any) -> None:
        self._wfpy_class_name = class_name
        self._wfpy_meta = meta
        self._wfpy_workflow = None
        self._wfpy_instance_name = ""


def _stub_task_meta(class_name: str) -> Any:
    return type(
        "_StubTaskMeta",
        (),
        {
            "cls": object,
            "name": class_name,
            "kind": "internal",
            "ports": {},
            "input_ports": {},
            "output_ports": {},
            "actions": [],
            "parameters": {},
            "state_fields": {},
            "schedule": None,
            "priority": None,
            "tool_spec": None,
            "agent_spec": None,
            "annotations": {},
        },
    )()


# ───────────────────────────────────────────────────────────────────────────


def _dedup_errors(errors: list[PartialError], top_error: PartialError) -> None:
    """Drop the generic top-level error if a located error reports the same thing.

    The top-level ``exc`` has no line; the per-connect replay re-raises the same
    exception at the known line. Prefer the located one.
    """
    if top_error.line is not None:
        return
    for e in errors:
        if e is top_error:
            continue
        if e.line is not None and e.message == top_error.message:
            try:
                errors.remove(top_error)
            except ValueError:
                pass
            return


def _parse_endpoint(expr: ast.AST) -> _End:
    """``(node, port)`` of an end of a ``connect()``.

    ``cp_report.X`` is ``("cp_report", "X")``: the node is what stands before
    the first dot, the port all that follows it. A string is the workflow's
    own port, drawn on a node of that whole name, a dot in it or not.
    """
    if (
        isinstance(expr, ast.Call)
        and _call_name(expr.func) == "getattr"
        and len(expr.args) in (2, 3)
        and isinstance(expr.args[1], ast.Constant)
        and isinstance(expr.args[1].value, str)
    ):
        # `getattr(cp_report, "X")` is the same end.
        return (_expr_text(expr.args[0]) or None, expr.args[1].value or None)
    text = _expr_text(expr).strip()
    if isinstance(expr, ast.Constant) or "." not in text:
        return (text or None, None)
    node, _, port = text.partition(".")
    return (node or None, port or None)


def _port_names(node: dict[str, Any]) -> set[str]:
    return {
        str(p.get("name"))
        for p in node.get("ports", [])
        if isinstance(p, dict) and p.get("name")
    }


def _port_id(node: dict[str, Any], port_name: str, direction: str) -> str:
    """The id of the port ``port_name`` a connection's end is at: a real
    port's own (on ``direction``, where the node has the name on both
    sides), else the one ``export_graph_json`` would give it."""
    port = _find_port(node, port_name, direction)
    if port is not None and port.get("id"):
        return str(port["id"])
    return port_id(str(node.get("id")), port_name, direction, ())


def _find_port(node: dict[str, Any], port_name: str, direction: str) -> dict[str, Any] | None:
    named = [
        p for p in node.get("ports", []) if isinstance(p, dict) and str(p.get("name")) == port_name
    ]
    return next((p for p in named if p.get("direction") == direction), named[0] if named else None)


def _add_phantom_port(
    node: dict[str, Any], port_name: str, direction: str, message: str
) -> dict[str, Any]:
    """Add (or return existing) a phantom port to ``node`` matching the export
    port shape. Carries its own errored metadata when other ports carry metadata.
    """
    existing = _find_port(node, port_name, direction)
    if existing is not None:
        return existing
    ports = node.setdefault("ports", [])
    if not isinstance(ports, list):
        ports = []
        node["ports"] = ports
    phantom: dict[str, Any] = {
        "id": _port_id(node, port_name, direction),
        "name": port_name,
        "direction": direction,
        "type": "any",
        "role": "data",
        "isErrored": True,
        "errorMessage": message,
        "diagnostics": [
            {"severity": "error", "code": "unknown_port", "message": message}
        ],
    }
    ports.append(phantom)
    return phantom


def _draw_broken_edge(
    container: dict[str, Any],
    from_node: dict[str, Any],
    from_port_name: str,
    to_node: dict[str, Any],
    to_port_name: str,
    scope_id: str | None,
    message: str,
) -> None:
    """Add a broken edge between two (real or phantom) ports, matching the export
    edge shape exactly, with errored ``meta``. Updates the owning scope's edge
    list if subgraphs are exported. No-op if such an edge already exists.
    """
    from_port = _port_id(from_node, from_port_name, "out")
    to_port = _port_id(to_node, to_port_name, "in")
    edge_id = f"edge:{from_port}->{to_port}"

    edges = container.get("edges")
    if not isinstance(edges, list):
        return
    for e in edges:
        if isinstance(e, dict) and e.get("id") == edge_id:
            return  # don't duplicate an edge that already exists

    edges.append(
        {
            "id": edge_id,
            "from": from_port,
            "to": to_port,
            "scope": scope_id,
            "fromNode": from_node.get("id"),
            "toNode": to_node.get("id"),
            "source": None,
            "meta": {
                "isErrored": True,
                "errorMessage": message,
                "diagnostics": [
                    {"severity": "error", "code": "unknown_port", "message": message}
                ],
            },
        }
    )

    # Keep subgraph edge lists in sync (the node is already listed there).
    subgraphs = container.get("subgraphs")
    if isinstance(subgraphs, list) and scope_id is not None:
        for sg in subgraphs:
            if isinstance(sg, dict) and sg.get("id") == scope_id:
                sg_edges = sg.setdefault("edges", [])
                if isinstance(sg_edges, list) and edge_id not in sg_edges:
                    sg_edges.append(edge_id)
                break


def _add_refused(errors: list[PartialError], graph: WorkflowGraph) -> None:
    """The errors of the classes of ``graph`` a run refuses, each once and at
    its place: the run's own error, the first of them, is one of these."""
    for _instance, refusal in graph.refused or []:
        for error in [error for error in errors if error.message == refusal.said]:
            errors.remove(error)
        for fault in refusal.faults:
            file, line = fault.at or (None, None)
            if not any(e.message == fault.said and e.line == line for e in errors):
                errors.append(PartialError(message=fault.said, file=file or "", line=line))


def _flag_refused(data: dict[str, Any], graph: WorkflowGraph) -> None:
    """Say on each node of a refused class what is wrong with it."""
    drawn = data.get("graph")
    nodes = drawn.get("nodes") if isinstance(drawn, dict) else None
    by_label = {node.get("label"): node for node in nodes or [] if isinstance(node, dict)}
    for instance, refusal in graph.refused or []:
        node = by_label.get(getattr(instance, "_wfpy_instance_name", None))
        if node is None:
            continue
        meta = node.setdefault("meta", {})
        for fault in refusal.faults:
            said: dict[str, Any] = {
                "severity": "error",
                "code": fault.code,
                "message": fault.said,
            }
            if fault.at is not None:
                said["location"] = {"file": fault.at[0], "line": fault.at[1]}
            meta.setdefault("diagnostics", []).append(said)
        meta["isErrored"] = True
        meta.setdefault("errorMessage", refusal.faults[0].said)


def _apply_node_flags(
    data: dict[str, Any],
    failed_connects: list[dict[str, Any]],
    errors: list[PartialError],
    file_path: str | None,
) -> None:
    """Paint the node behind each failed connect red, render the dropped edge as
    a broken edge, and demote the file-level error to an element diagnostic.

    For a failed ``connect(a.x, b.y)`` we identify the endpoint whose port is not
    a real port of its node (using the already-exported real ports) and attach a
    ``meta.diagnostics`` entry to that node (so the diagram marks it errored and
    shows the message on hover). We then re-create the dropped connection as a
    *broken* edge (``meta.isErrored``) anchored on the real source/target ports,
    synthesizing a phantom port for whichever endpoint's port name is invalid so
    the edge has something to land on. The matching file-level error is removed
    so the same failure is not reported twice — the element now carries it,
    located at the connect line for the Problems panel.
    """
    # export_graph_json nests the graph under a "graph" key ({version, graph:{nodes,…}}).
    _graph_val = data.get("graph")
    container = _graph_val if isinstance(_graph_val, dict) else data
    nodes = container.get("nodes")
    if not isinstance(nodes, list) or not failed_connects:
        return
    node_by_label: dict[str, dict[str, Any]] = {}
    for n in nodes:
        if not isinstance(n, dict):
            continue
        label = n.get("label")
        if isinstance(label, str) and label:
            node_by_label[label] = n

    for fc in failed_connects:
        message = str(fc.get("message") or "Invalid connection")
        line = fc.get("line")

        from_name, from_port = fc["from"]
        to_name, to_port = fc["to"]
        from_node = node_by_label.get(from_name) if from_name else None
        to_node = node_by_label.get(to_name) if to_name else None

        from_bad = (
            from_node is not None
            and bool(from_port)
            and from_port not in _port_names(from_node)
        )
        to_bad = (
            to_node is not None
            and bool(to_port)
            and to_port not in _port_names(to_node)
        )

        # A node given whole, without a port (`connect(a.Out, b)`), is as bad
        # an endpoint as a port it does not have.
        to_whole = to_node is not None and not to_port
        from_whole = from_node is not None and not from_port

        # The "culprit" node (carries the node-level error flag) is whichever
        # endpoint's port name is not among its real ports — preferring the
        # target endpoint when both look bad.
        culprit_node: dict[str, Any] | None = None
        culprit_whole = False
        if to_bad or to_whole:
            culprit_node, culprit_whole = to_node, to_whole
        elif from_bad or from_whole:
            culprit_node, culprit_whole = from_node, from_whole

        if culprit_node is not None:
            meta = culprit_node.setdefault("meta", {})
            if not isinstance(meta, dict):
                meta = {}
                culprit_node["meta"] = meta
            meta.setdefault("diagnostics", []).append(
                {
                    "severity": "error",
                    "code": "node_not_port" if culprit_whole else "unknown_port",
                    "message": message,
                }
            )
            meta["isErrored"] = True
            meta["errorMessage"] = message
            if file_path is not None and isinstance(line, int):
                # Top-level location for the Problems panel (jump to the connect line).
                culprit_node["location"] = {"file": file_path, "line": line, "column": 1}

        # Render the dropped connection as a broken edge, if both endpoints'
        # NODES exist (we can't anchor an edge on a missing node).
        drew_edge = False
        if from_node is not None and to_node is not None and from_port and to_port:
            drew_edge = True
            scope_id = from_node.get("scope") or to_node.get("scope")
            if to_bad:
                _add_phantom_port(to_node, to_port, "in", message)
            if from_bad:
                _add_phantom_port(from_node, from_port, "out", message)
            _draw_broken_edge(
                container,
                from_node,
                from_port,
                to_node,
                to_port,
                scope_id,
                message,
            )

        # Demote the matching file-level error — the element/edge carries it now.
        # Only then: an error neither carries stays the file's, or it is lost.
        if culprit_node is not None or drew_edge:
            for e in list(errors):
                if e.line == line and e.message == message:
                    errors.remove(e)
                    break


def _mark_values_asked(
    data: dict[str, Any], graph: WorkflowGraph, errors: list[PartialError]
) -> None:
    """Say each port the body of ``graph`` used as a value (`_port_value`) among
    the graph's ``errors``, and on the port's node, as the drawings of the
    source do."""
    names = {id(record.instance): record.instance_name for record in graph.actors.values()}
    by_label = {node.get("label"): node for node in data["graph"]["nodes"]}
    said = {str(refused): refused for refused in reversed(graph.values_asked or [])}
    # First: what follows may come of it (a name its statement did not bind).
    errors[:] = [
        *(PartialError(m, r.file or "", r.line, 1) for m, r in reversed(said.items())),
        *(error for error in errors if error.message not in said),
    ]
    for message, refused in said.items():
        node = by_label.get(names.get(id(refused.owner)))
        if node is not None:
            meta = node.setdefault("meta", {})
            meta.setdefault("diagnostics", []).append(
                {"severity": "error", "code": PORT_NOT_A_VALUE, "message": message}
            )
            meta["isErrored"] = True
            meta.setdefault("errorMessage", message)


def _mark_refused_connections(
    data: dict[str, Any], graph: WorkflowGraph, errors: list[PartialError]
) -> None:
    """Say each connection that a run refuses (`graph.refused_connections`) on
    the node it goes into, at its ``connect()``, mark its edge, and add it to
    the graph's ``errors``, as the drawings of the source do: the export of
    ``graph``, whose edges are its connections one for one. The later of two of
    one pair of ports is none of them: the edge of the first is marked."""
    exported = data["graph"]
    nodes = {node["id"]: node for node in exported["nodes"]}
    edges = {id(conn): edge for conn, edge in zip(graph.connections, exported["edges"])}
    for refused in refused_connections(graph):
        edge = edges[id(refused.edge)]
        node = nodes[edge["toNode"]]
        meta = node.setdefault("meta", {})
        meta.setdefault("diagnostics", []).append(
            {"severity": "error", "code": refused.code, "message": refused.message}
        )
        for flags in (meta, edge.setdefault("meta", {})):
            flags["isErrored"] = True
            flags.setdefault("errorMessage", refused.message)
        place = refused.connection.called_at or refused.connection.source or {}
        if isinstance(place.get("line"), int):
            # For the Problems panel, as a failed connect's, whose place stays
            # where the node has one: it has a column, a node's own has none.
            if "column" not in (node.get("location") or {}):
                node["location"] = {"file": place["file"], "line": place["line"], "column": 1}
        file, line = str(place.get("file", "")), place.get("line")
        errors.append(PartialError(refused.message, file, line, 1))


def _finalize_graph(
    graph: WorkflowGraph,
    errors: list[PartialError],
    partial: bool,
    failed_connects: list[dict[str, Any]] | None = None,
    file_path: str | None = None,
    replayed: ast.FunctionDef | None = None,
    values: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """`replayed` is the function whose body made `graph`, a statement at a
    time and with `values`: one that does not run to its end, so that no part
    of it is said to be not built."""
    data = export_graph_json(graph)
    if replayed is not None and file_path is not None:
        add_blocks(data["graph"], graph, file_path, replayed.lineno, values or {}, ran=False)
    _flag_refused(data, graph)
    if failed_connects:
        _apply_node_flags(data, failed_connects, errors, file_path)
    _mark_refused_connections(data, graph, errors)
    _mark_values_asked(data, graph, errors)
    data["partial"] = partial
    data["errors"] = [
        {"message": e.message, "file": e.file, "line": e.line, "column": e.column}
        for e in errors
    ]
    return data
