"""The graph document of a workflow file that cannot be imported.

`wfpy plan --format graph` imports the file and asks the runtime for its
graph. A file that does not import (a misspelt name, a failing import, a
syntax fault) leaves nothing to ask, so `--best-effort` had no graph to
give: the command ended on the traceback. The sidecar's static export reads
the same file without running it, and gives its nodes, their ports and the
edges between them.

`static_graph_document` puts that reading through the runtime's own exporter
(`export_graph_json`), so the document has the ids and the shape of the one
the runtime gives for the file, and then says where the error is: at its
line, and on the nodes it belongs to. An error in the body of a task class
is on every node of that class; one on a statement of the workflow is on the
node or the edge that statement makes.

Nothing of the file is run here either.
"""

from __future__ import annotations

import ast
import traceback
from pathlib import Path
from typing import Any, Callable, cast

from wfpy._action_keys import class_told
from wfpy._connection_rules import (
    CONNECTION_CODES,
    THE_WORKFLOW,
    End,
    end_of_workflow,
    type_written,
)
from wfpy._drawable_source import drawable_source, fault_owner, owner_of
from wfpy._graph_export import (
    _place_node,
    export_graph_json,
    name_ports,
    names_on_both_sides,
    port_id,
)
from wfpy._node_rules import NodeRuleBroken
from wfpy._port_types import Form
from wfpy._project_index import (
    Definition,
    ProjectIndex,
    _decorator_name,
    declared_as,
    declared_ports,
    names_its_ports,
    reads_every_port,
    workflow_ports,
)
from wfpy._source_bytes import SourceError
from wfpy._source_bytes import source_text as read_source_text
from wfpy._source_repair import SourceFault
from wfpy.graph import ActorRecord, Connection, ControlPortInstance, WorkflowGraph

__all__ = ["may_hold_workflow", "static_graph_document"]

# The decorator a class is written under → the kind the runtime gives it.
_RUNTIME_KIND = {
    "task": "internal",
    "tool": "external",
    "agent": "agent",
    "viewer": "viewer",
    "source": "source",
    "streamblocks": "streamblocks",
}
# What the runtime says of a node of that kind beside the kind.
_KIND_FLAGS = {"viewer": "viewer", "source": "external", "streamblocks": "external"}
_SCOPE_KINDS = {"then": "if-then", "else": "if-else", "body": "loop-body"}
# The codes of a node's diagnostics the static reading gives, copied into its meta.
_NODE_CODES = (
    "name_withheld",
    "name_not_sure",
    "block_not_read",
    "type_not_read",
    "end_not_read",
    "node_not_port",
    "wrong_arguments",
    "port_name_shared",
    "action_key",
    "node_rule",
    "not_iterable",
    "two_sources",
    "no_source",
    "no_branch",
    "waits_for_itself",
    *CONNECTION_CODES,
    "port_not_a_value",
    "port_never_the_same",
)
#: Those of them that are a run's refusal, in its own words: no fault of the
#: file's text.
_REFUSALS = frozenset(
    {
        "port_name_shared",
        "action_key",
        "node_rule",
        "node_not_port",
        "not_a_port",
        "wrong_arguments",
        "not_iterable",
        "two_sources",
        *CONNECTION_CODES,
        "port_not_a_value",
    }
)


class _Shown:
    """A type as the source writes it, for the exporter to show as it is."""

    def __init__(self, text: str) -> None:
        self._text = text

    def __str__(self) -> str:
        return self._text


class _Instance:
    """What the exporter asks of a node's instance, for one that was never made."""

    def __init__(self, class_name: str, instance_name: str) -> None:
        self._wfpy_class_name = class_name
        self._wfpy_instance_name = instance_name
        self._wfpy_workflow = None


class _Port:
    """The end of a connection on such an instance."""

    def __init__(self, instance: _Instance, port_name: str) -> None:
        self.actor_instance = instance
        self.port_name = port_name


class _Meta:
    """A node that is no `TaskMeta`: the exporter writes it without ports,
    and they are added from the source after. ``both_sides`` are the names
    it has on both sides, which the ids of its edges' ends need."""

    def __init__(self, kind: str, both_sides: frozenset[str]) -> None:
        self.kind = kind
        self.both_sides = both_sides


def static_graph_document(
    file_path: str, workflow_name: str | None, exc: BaseException
) -> dict[str, Any] | None:
    """The document of `workflow_name` in `file_path`, read and not run.

    `exc` is what importing the file raised. The document is `partial`, and
    its `errors` are the syntax faults of the file when it has some, else
    `exc` at the line of the file it was raised from. None when the static
    export cannot draw the file: the caller then has only names to show.
    """
    import libcst as cst

    from wfpy.rewrite import RewriteEngine, RewriteError, load_drawable_module

    try:
        module, source_text, faults = load_drawable_module(file_path)
    except (cst.ParserSyntaxError, OSError):
        return None
    try:
        tree: ast.Module | None = ast.parse(source_text)
    except (SyntaxError, ValueError):
        tree = None
    index = ProjectIndex.for_file(file_path)
    index.repair_unparsed = True
    index.use_text(file_path, source_text)
    if workflow_name is None and tree is not None:
        workflow_name = _default_workflow(tree, index, file_path)
    written_as_class = (
        _class_workflow(tree, workflow_name) if tree is not None and workflow_name else None
    )
    if written_as_class is not None:
        # A workflow written as a class: the sidecar's export reads functions.
        payload = _class_workflow_payload(written_as_class, source_text, index, file_path)
    else:
        try:
            engine = RewriteEngine(file_path, module, source_text, faults)
            payload = engine.export_workflow_graph(workflow=workflow_name, include_nested=False)
        except RewriteError:
            return None

    document, doc_ids = _document(payload, index, file_path)

    errors = _errors(file_path, exc, faults)
    document["partial"] = True
    document["errors"] = errors
    _add_errors_elsewhere(errors, payload)
    if tree is not None and faults:
        for fault in faults:
            message = f"SyntaxError: {fault.message}"
            _flag(document, payload, doc_ids, fault_owner(tree, fault), message)
    elif tree is not None:
        raised = errors[0]
        here = str(Path(file_path).resolve())
        if raised["line"] is not None and str(Path(str(raised["file"])).resolve()) == here:
            owner = owner_of(tree, int(raised["line"]))
            _flag(document, payload, doc_ids, owner, str(raised["message"]))
    return document


# ── A workflow written as a class ───────────────────────────────────────


def _class_workflow(tree: ast.Module, name: str) -> ast.ClassDef | None:
    """The top-level `@workflow` class `name` of the file, if it is one."""
    for statement in tree.body:
        if (
            isinstance(statement, ast.ClassDef)
            and statement.name == name
            and any(_decorator_name(d) == "workflow" for d in statement.decorator_list)
        ):
            return statement
    return None


def _class_workflow_payload(
    node: ast.ClassDef, text: str, index: ProjectIndex, file_path: str
) -> dict[str, Any]:
    """The static reading of a workflow written as a class, in the sidecar's
    shape: its boundary ports (`inputs=`/`outputs=` of its decorator, else
    its `Ports`, each on the side the runtime takes it for) and the
    `connections` its body writes as a literal list of name pairs, which the
    runtime connects as the workflow's own ports (`runner._build_workflow_graph`)."""
    from wfpy.rewrite import _refused_edges, _say_refused_edges

    declared = workflow_ports(text, Path(file_path), cast(Any, node))
    if not declared:
        declared = declared_ports(index, file_path, node.name) or []
    nodes: list[dict[str, Any]] = []
    for direction, kind in (("in", "wf-input"), ("out", "wf-output")):
        for port in sorted(
            (p for p in declared if p.get("direction") == direction),
            key=lambda p: str(p.get("name")),
        ):
            name = str(port.get("name"))
            entry: dict[str, Any] = {
                "id": f"wf:{name}",
                "name": name,
                "direction": "out" if kind == "wf-input" else "in",
                "type": port.get("type", "any"),
                "role": "data",
            }
            if isinstance(port.get("ext"), str) and port["ext"]:
                entry["ext"] = port["ext"]
            if port.get("line"):
                entry["location"] = {"file": file_path, "line": port["line"]}
            node_id = f"{'wf:input' if kind == 'wf-input' else 'wf:output'}:{name}"
            if any(drawn["id"] == node_id for drawn in nodes):
                continue  # two ports of one name: a class the runtime refuses
            nodes.append(
                {
                    "id": node_id,
                    "kind": kind,
                    "label": name,
                    "scope": "scope:root",
                    "ports": [entry],
                    **({"location": dict(entry["location"])} if "location" in entry else {}),
                }
            )
    edges: list[dict[str, Any]] = []
    for statement in node.body:
        if not (
            isinstance(statement, ast.Assign)
            and any(isinstance(t, ast.Name) and t.id == "connections" for t in statement.targets)
            and isinstance(statement.value, (ast.List, ast.Tuple))
        ):
            continue
        for pair in statement.value.elts:
            ends = pair.elts if isinstance(pair, (ast.Tuple, ast.List)) else []
            names = [
                e.value for e in ends if isinstance(e, ast.Constant) and isinstance(e.value, str)
            ]
            if len(ends) != 2 or len(names) != 2:
                continue
            edges.append(
                {
                    "id": f"e{len(edges) + 1}",
                    "from": {"kind": "workflow", "port": names[0], "portId": f"wf:{names[0]}"},
                    "to": {"kind": "workflow", "port": names[1], "portId": f"wf:{names[1]}"},
                    "scope": "scope:root",
                    "location": {"file": file_path, "line": statement.lineno},
                }
            )
    payload: dict[str, Any] = {"workflow": node.name, "nodes": nodes, "edges": edges}
    refused = _say_refused_edges(
        nodes,
        _refused_edges(
            nodes, edges, lambda line: True, _own_ends(node, declared, index, Path(file_path))
        ),
    )
    if refused:
        payload.update(partial=True, errors=refused)
    return payload


def _own_ends(
    node: ast.ClassDef, declared: list[dict[str, Any]], index: ProjectIndex, file: Path
) -> Callable[[dict[str, Any], bool], End]:
    """What the source declares of an end of a connection of a workflow written
    as a class (`RewriteEngine._static_ends`): nothing where it does not tell
    every port."""
    told = names_its_ports(node) and (
        bool(workflow_ports(index.text(file) or "", file, cast(Any, node)))
        or (
            reads_every_port(index, file, node.name)
            and class_told(index, Definition(file.resolve(), node.name))
        )
    )
    sides: dict[str, dict[str, tuple[Form, str]]] = {"in": {}, "out": {}}
    for port in declared:
        kind = type_written(index, str(port.get("file", file)), str(port.get("type", "any")))
        ends = sides[str(port["direction"])]
        ends.setdefault(str(port["name"]), (kind, str(port.get("ext") or "")))

    def end(written: dict[str, Any], giving: bool) -> End:
        name = str(written.get("port", ""))
        if not told:
            return End(f'"{name}"', THE_WORKFLOW)
        return end_of_workflow(name, giving, sides["in"], sides["out"])

    return end


# ── From the static reading to the runtime's document ──────────────────


_DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)
_COMPREHENSIONS = (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)
# `try ... except*` (3.11 on) is a `try` of its own kind.
_TRIES: tuple[type[ast.stmt], ...] = (ast.Try, *((getattr(ast, "TryStar"),) if hasattr(ast, "TryStar") else ()))


def _stored_names(target: ast.AST) -> set[str]:
    """The names an assignment, loop or `with` target binds (not an item or
    an attribute: `a[i] = ...` binds nothing)."""
    return {
        node.id
        for node in ast.walk(target)
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del))
    }


def _parameters(arguments: ast.arguments) -> set[str]:
    every = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
    every += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
    return {a.arg for a in every}


def _scope_bindings(statements: list[ast.stmt]) -> tuple[set[str], set[str]]:
    """The names `statements`, the body of one scope, bind in that scope, and
    the ones they declare `global`. A nested function, lambda, class or
    comprehension is its own scope: its name is bound here, what it binds
    inside is not, but for `:=` in a comprehension, which binds here."""
    bound: set[str] = set()
    declared_global: set[str] = set()
    pending: list[ast.AST] = list(statements)
    while pending:
        node = pending.pop()
        if isinstance(node, _DEFINITIONS):
            bound.add(node.name)
            # Decorators, defaults, bases are evaluated here; the body is not.
            pending.extend(node.decorator_list)
            if isinstance(node, ast.ClassDef):
                pending.extend([*node.bases, *node.keywords])
            else:
                pending.extend([*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)])
            continue
        if isinstance(node, ast.Lambda):
            pending.extend([*node.args.defaults, *(d for d in node.args.kw_defaults if d is not None)])
            continue
        if isinstance(node, _COMPREHENSIONS):
            # Only a `:=` inside binds here; the first iterable is read here.
            pending.append(node.generators[0].iter)
            bound.update(
                inner.target.id
                for inner in ast.walk(node)
                if isinstance(inner, ast.NamedExpr) and isinstance(inner.target, ast.Name)
            )
            continue
        if isinstance(node, ast.Name) and isinstance(node.ctx, (ast.Store, ast.Del)):
            bound.add(node.id)
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            bound.add(node.name)
        elif isinstance(node, (ast.MatchAs, ast.MatchStar)) and node.name:
            bound.add(node.name)
        elif isinstance(node, ast.MatchMapping) and node.rest:
            bound.add(node.rest)
        elif isinstance(node, ast.Global):
            declared_global.update(node.names)
        elif isinstance(node, ast.Nonlocal):
            bound.update(node.names)
        pending.extend(ast.iter_child_nodes(node))
    return bound - declared_global, declared_global


def _called_names(definition: ast.AST) -> set[str]:
    """The module names `definition` calls when it runs: `name(...)`, not
    `obj.name(...)`, and not a name bound in the scope the call is made in
    or in a function around it (a parameter, a local, a comprehension's or a
    lambda's own name). Its own decorators, defaults and annotations run
    once, as the module is read, and are no call of its. A class's own
    names do not reach into its methods, as in Python."""
    called: set[str] = set()

    def visit(node: ast.AST, shadow: frozenset[str], inherited: frozenset[str]) -> None:
        """`shadow`: the names that hide a module name here; `inherited`: the
        ones a function nested here sees (a class's own names are not)."""
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id not in shadow:
            called.add(node.func.id)
        if isinstance(node, _FUNCTIONS):
            for outer in [*node.decorator_list, *node.args.defaults, *node.args.kw_defaults]:
                if outer is not None:
                    visit(outer, shadow, inherited)
            function_scope(node.args, node.body, inherited)
            return
        if isinstance(node, ast.Lambda):
            for default in [*node.args.defaults, *node.args.kw_defaults]:
                if default is not None:
                    visit(default, shadow, inherited)
            function_scope(node.args, [ast.Expr(node.body)], inherited)
            return
        if isinstance(node, ast.ClassDef):
            for part in [*node.decorator_list, *node.bases, *node.keywords]:
                visit(part, shadow, inherited)
            class_scope(node, inherited)
            return
        if isinstance(node, _COMPREHENSIONS):
            first, *rest = node.generators
            visit(first.iter, shadow, inherited)
            own = frozenset().union(*(_stored_names(g.target) for g in node.generators))
            # Its own scope: a class's names do not reach it, as they do not
            # reach a method (`inherited`); only its first iterable sees them.
            inner = inner_inherited = inherited | own
            visit(first.target, inner, inner_inherited)
            for condition in first.ifs:
                visit(condition, inner, inner_inherited)
            for generator in rest:
                for part in [generator.target, generator.iter, *generator.ifs]:
                    visit(part, inner, inner_inherited)
            results = [node.key, node.value] if isinstance(node, ast.DictComp) else [node.elt]
            for result in results:
                if result is not None:
                    visit(result, inner, inner_inherited)
            return
        for child in ast.iter_child_nodes(node):
            visit(child, shadow, inherited)

    def function_scope(arguments: ast.arguments, body: list[ast.stmt], outer: frozenset[str]) -> None:
        bound, declared_global = _scope_bindings(body)
        names = frozenset((outer | bound | _parameters(arguments)) - declared_global)
        for statement in body:
            visit(statement, names, names)

    def class_scope(node: ast.ClassDef, outer: frozenset[str]) -> None:
        bound, declared_global = _scope_bindings(node.body)
        here = frozenset((outer | bound) - declared_global)
        for statement in node.body:
            visit(statement, here, outer)

    if isinstance(definition, _FUNCTIONS):
        function_scope(definition.args, definition.body, frozenset())
    elif isinstance(definition, ast.ClassDef):
        class_scope(definition, frozenset())
    else:
        visit(definition, frozenset(), frozenset())
    return called


def _module_statements(tree: ast.Module) -> list[ast.stmt]:
    """The statements run at the module's top: its body, and the blocks of an
    `if`, `try`, `with` or loop there (a definition guarded by a version or
    an import check is still the module's)."""
    found: list[ast.stmt] = []
    pending: list[ast.stmt] = list(reversed(tree.body))
    while pending:
        statement = pending.pop()
        found.append(statement)
        blocks: list[list[ast.stmt]] = []
        if isinstance(statement, ast.If):
            blocks = [statement.body, statement.orelse]
        elif isinstance(statement, _TRIES):
            tried: Any = statement
            blocks = [tried.body, *(h.body for h in tried.handlers), tried.orelse, tried.finalbody]
        elif isinstance(statement, (ast.With, ast.AsyncWith)):
            blocks = [statement.body]
        elif isinstance(statement, (ast.For, ast.AsyncFor, ast.While)):
            blocks = [statement.body, statement.orelse]
        for block in reversed(blocks):
            pending.extend(reversed(block))
    return found


def entry_workflows(tree: ast.Module, names: list[str]) -> list[str]:
    """Of the workflows `names` of the file `tree`, the ones no other of them
    calls. A workflow called in another is one of its nodes (a helper): the
    file's entry is the workflow that uses it, not the helper, whichever comes
    first in the file or by name. A call counts written in the workflow's
    definition, or in a plain function of the file it calls (followed as far
    as it goes); a call at the top of the module (`if __name__ == ...`) makes
    no helper. A workflow a factory builds (`built = make(3)`) is among
    `names` and is a helper when another calls it; one called by another
    name the module gives it (`short = helper`) is called. Definitions under
    an `if`, `try` or `with` at the module's top are followed too."""
    wanted = set(names)
    statements = _module_statements(tree)
    top = {statement.name: statement for statement in statements if isinstance(statement, _DEFINITIONS)}
    # `short = helper` at the module's top: a call to `short` calls `helper`,
    # until `short` is bound to something else.
    aliases: dict[str, str] = {}
    for statement in statements:
        for name in _scope_bindings([statement])[0]:
            aliases.pop(name, None)
        if (
            isinstance(statement, ast.Assign)
            and len(statement.targets) == 1
            and isinstance(statement.targets[0], ast.Name)
            and isinstance(statement.value, ast.Name)
        ):
            aliases[statement.targets[0].id] = statement.value.id
    calls: dict[str, set[str]] = {}

    def resolved(name: str) -> str:
        seen = {name}
        while name not in wanted and name not in top and name in aliases and aliases[name] not in seen:
            name = aliases[name]
            seen.add(name)
        return name

    def calls_of(name: str) -> set[str]:
        if name not in calls:
            calls[name] = {resolved(callee) for callee in _called_names(top[name])} if name in top else set()
        return calls[name]

    def reached(start: str) -> set[str]:
        found: set[str] = set()
        seen: set[str] = set()
        pending = list(calls_of(start))
        while pending:
            callee = pending.pop()
            if callee in seen:
                continue
            seen.add(callee)
            if callee in wanted:
                found.add(callee)
            else:
                pending.extend(calls_of(callee))
        return found - {start}

    called: set[str] = set()
    for name in names:
        called |= reached(name)
    return [name for name in names if name not in called]


def _default_workflow(tree: ast.Module, index: ProjectIndex, file_path: str) -> str | None:
    """The workflow `wfpy plan` draws when none is named (`cli._default_workflow`):
    the only one the module holds, else the only one the file writes itself,
    else the only one of its own that no other calls (`entry_workflows`), else
    the first by name. One the file imports is drawn from its own file, so of
    several the first by name that this file writes is taken. Where a run
    refuses a file with several entries (it asks for `--workflow`), the
    drawing still shows one, the first entry by name."""
    own: list[str] = []
    imported: list[str] = []
    for statement in tree.body:
        if isinstance(statement, _DEFINITIONS):
            if any(_decorator_name(d) == "workflow" for d in statement.decorator_list):
                own.append(statement.name)
        elif isinstance(statement, ast.ImportFrom):
            for alias in statement.names:
                name = alias.asname or alias.name
                found = declared_as(index, file_path, name) if name != "*" else None
                if found is not None and found[0] == "workflow":
                    imported.append(name)
    if len(own) > 1:
        entries = entry_workflows(tree, own)
        if entries:
            # Of several, the first by name: never a helper they call.
            return sorted(entries)[0]
    if len(own) == 1 or (own and not imported):
        return sorted(own)[0]
    if len(set(own) | set(imported)) == 1:
        return (own or imported)[0]
    return sorted(own)[0] if own else None


def may_hold_workflow(file_path: str, name: str) -> bool:
    """Whether `file_path` can have a workflow called `name`: a function or a
    class of that name anywhere in it, or the name bound at its top (an
    assignment, an import). True when the text cannot be read to tell."""
    try:
        text = read_source_text(file_path)
    except (OSError, SourceError):
        return True
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        drawable = drawable_source(text)
        if drawable is None:
            return True
        try:
            tree = ast.parse(drawable.text)
        except (SyntaxError, ValueError):
            return True
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            if node.name == name:
                return True
    for statement in tree.body:
        if isinstance(statement, (ast.Import, ast.ImportFrom)):
            for alias in statement.names:
                bound = alias.asname or alias.name.split(".")[0]
                if bound in (name, "*"):
                    return True
        elif isinstance(statement, (ast.Assign, ast.AnnAssign)):
            targets = statement.targets if isinstance(statement, ast.Assign) else [statement.target]
            for target in targets:
                if any(isinstance(n, ast.Name) and n.id == name for n in ast.walk(target)):
                    return True
    return False


def _document(
    payload: dict[str, Any], index: ProjectIndex, file_path: str
) -> tuple[dict[str, Any], list[str | None]]:
    """`payload` as `export_graph_json` writes a graph, and the id in it of
    each node of the payload, in the payload's order."""
    graph = WorkflowGraph(name=str(payload.get("workflow") or "workflow"))
    scopes = {"scope:root": "scope:root"}
    payload_nodes = list(payload.get("nodes", []))
    doc_ids: list[str | None] = [None] * len(payload_nodes)
    controls: dict[str, Any] = {}
    # The instances a name is bound to, in the order of the source.
    bound: dict[str, list[_Bound]] = {}
    actors: list[tuple[int, _Bound, ActorRecord]] = []
    declared: dict[int, tuple[str, dict[str, Any] | None, dict[str, str]]] = {}
    # Where each node and control construct is made in the body.
    made_at: dict[tuple[str, str], int] = {}

    for position, node in enumerate(payload_nodes):
        name = str(node.get("id", ""))
        kind = node.get("kind")
        ports = node.get("ports") or []
        if kind in ("wf-input", "wf-output"):
            label = str(node.get("label", ""))
            port = ports[0] if ports else {}
            names = graph.input_names if kind == "wf-input" else graph.output_names
            names[label] = _Shown(str(port.get("type", "any")))
            side = "in" if kind == "wf-input" else "out"
            if isinstance(port.get("ext"), str) and port["ext"]:
                graph.port_exts[side, label] = port["ext"]
            place = _place(port.get("location"), file_path)
            if place:
                graph.port_sources.setdefault((side, label), place)
            doc_ids[position] = name
            continue
        written_in = str(node.get("scope", "scope:root"))
        scope = scopes.get(written_in, "scope:root")
        control = _control_kind(ports)
        if control:
            graph.push_scope(scope)
            try:
                given = _value_written(node)
                record = graph.register_control_node(
                    control,
                    condition=given if control == "if" else None,
                    iterable=given if control == "loop" else None,
                )
            finally:
                graph.pop_scope()
            record.source = _place(node.get("location"), file_path)
            for branch in ("then", "else") if control == "if" else ("body",):
                record.scopes[branch] = graph.register_scope(
                    _SCOPE_KINDS[branch],
                    parent_id=record.parent_scope_id,
                    control_node_id=record.node_id,
                )
                # The static export's name for the scope, as `_with_scope_id` writes it.
                inside = f"{name}:{branch}"
                if written_in == "scope:root":
                    scopes[f"scope:{inside}"] = record.scopes[branch]
                else:
                    scopes[f"{written_in}/{inside}"] = record.scopes[branch]
            controls[name] = record
            doc_ids[position] = record.node_id
            made_at[("control", record.node_id)] = position
            continue
        ref = str(node.get("ref", ""))
        found = declared_as(index, file_path, ref)
        runtime_kind = "internal"
        defined_at: dict[str, Any] | None = None
        if found is not None:
            decorator, definition = found
            runtime_kind = "workflow" if decorator == "workflow" else _RUNTIME_KIND.get(
                decorator, "internal"
            )
            statement = index.definition_node(definition)
            if statement is not None:
                defined_at = {"file": str(definition.file), "line": statement.lineno}
        class_name = ref.split("(")[0].split(".")[-1] or ref
        # The sidecar named the node as a run names it (`_node_names`), or
        # withheld its name and said why (`nameWithheld`).
        key = name
        instance = _Instance(class_name, key)
        line = (node.get("location") or {}).get("line")
        binding = _Bound(
            line if isinstance(line, int) else 0,
            instance,
            _names_in_ids(name, ports),
        )
        bound.setdefault(name, []).append(binding)
        actor = ActorRecord(
            instance_name=key,
            instance=instance,
            meta=_Meta(runtime_kind, names_on_both_sides(ports)),
            scope_id=scope,
        )
        # `graph.actors` in the runtime's order: the order the body makes
        # the nodes, whatever they are named (`rename_actor_instance` keeps
        # a renamed node's place).
        actors.append((position, binding, actor))
        declared_directions = {
            str(entry["attr"]): str(entry["declared"])
            for entry in (declared_ports(index, file_path, ref) if ref else None) or []
            if entry.get("declared")
        }
        declared[position] = (runtime_kind, defined_at, declared_directions)
        doc_ids[position] = f"node:{scope}:{key}"

    taken: set[str] = set()
    for position, binding, actor in actors:
        key = actor.instance_name
        while key in taken:  # two nodes cannot share a name in one graph
            key += "_"
        if key != actor.instance_name:
            binding.instance._wfpy_instance_name = key
            actor.instance_name = key
            doc_ids[position] = f"node:{actor.scope_id}:{key}"
        taken.add(key)
        graph.actors[key] = actor
        made_at[("actor", key)] = position
    # Nodes and control constructs in the body's order, as the runtime's
    # `_creation_order` has them (the export lists them so).
    graph._creation_order = sorted(made_at, key=lambda entry: made_at[entry])
    # A control construct is named as the body binds it, as the runtime
    # names it once the body has returned (`WorkflowGraph.rename_control_node`):
    # the last one bound to a name.
    for name, record in controls.items():
        if name.isidentifier():
            graph.rename_control_node(record.node_id, name)

    refused_edges: dict[int, str] = {}
    for edge in payload.get("edges", []):
        ends: list[Any] = []
        written_at = (edge.get("location") or {}).get("line")
        for side in ("from", "to"):
            end = edge.get(side) or {}
            port = str(end.get("port", ""))
            owner = str(end.get("nodeId", ""))
            if end.get("kind") != "node":
                ends.append(port)
            elif owner in controls:
                control_node = controls[owner]
                ends.append(ControlPortInstance(control_node.node_id, control_node.name, port))
            elif owner in bound:
                binding = _bound_at(bound[owner], written_at)
                ends.append(_Port(binding.instance, binding.port_names.get(port, port)))
        if len(ends) != 2:
            continue  # an end on a name the workflow does not bind
        # A pair of ports joined twice is one edge, as in the runtime's graph.
        connection = Connection(
            from_port=cast(Any, ends[0]),
            to_port=cast(Any, ends[1]),
            scope_id=scopes.get(str(edge.get("scope", "scope:root")), "scope:root"),
            source=_place(edge.get("location"), file_path),
        )
        graph.add_connection(connection)
        if (edge.get("metadata") or {}).get("isErrored"):
            refused_edges[id(connection)] = edge["metadata"]["errorMessage"]

    document = export_graph_json(graph)
    for connection, exported in zip(graph.connections, document["graph"]["edges"]):
        if id(connection) in refused_edges:
            exported["meta"] = {
                "isErrored": True,
                "errorMessage": refused_edges[id(connection)],
            }
    written = {str(node.get("id")): node for node in document["graph"]["nodes"]}
    for position, node in enumerate(payload_nodes):
        drawn = written.get(str(doc_ids[position]))
        if drawn is None:
            continue
        if position not in declared:  # an `if_` or a `loop`
            _add_said(drawn.setdefault("meta", {}), node)
            continue
        runtime_kind, defined_at, directions = declared[position]
        owner = str(node.get("id"))
        drawn["ports"] = [
            _port(owner, port, file_path, directions) for port in node.get("ports") or []
        ]
        both = name_ports(drawn["id"], drawn["ports"])
        names = _names_in_ids(owner, node.get("ports") or [])
        for port, entry in zip(node.get("ports") or [], drawn["ports"]):
            shown = names[_attr(owner, port)]
            if shown != entry["name"]:
                entry["id"] = port_id(drawn["id"], shown, "", both)
        meta: dict[str, Any] = {"taskKind": runtime_kind}
        if runtime_kind in _KIND_FLAGS:
            meta[_KIND_FLAGS[runtime_kind]] = True
        read = node.get("metadata")
        if isinstance(read, dict) and isinstance(read.get("agent"), dict):
            # An agent's prompt and model, and a generation agent's transport,
            # kind, options and limit, as the runtime's `meta.agent` says them
            # (`_agent_source.static_agent_meta`), and the `agent` annotation
            # an editor draws the agent's card from, with what the runtime's
            # would say of each argument (`_agent_source.static_annotation`).
            meta["agent"] = read["agent"]
            if isinstance(read.get("definitionAnnotations"), list):
                meta["definitionAnnotations"] = read["definitionAnnotations"]
        if isinstance(read, dict) and isinstance(read.get("variadicParameters"), list):
            # A workflow's `*rest` and `**extra`, with the call's text of
            # what each takes; the value is a run's.
            meta["variadicParameters"] = read["variadicParameters"]
        place = _place(node.get("location"), file_path)
        if place:
            meta["source"] = place
            _place_node(drawn, place)
        if defined_at:
            meta["referencedSource"] = defined_at
        _add_said(meta, node)
        drawn["meta"] = meta
    return document, doc_ids


def _add_said(meta: dict[str, Any], node: dict[str, Any]) -> None:
    """Put in ``meta`` what the static reading flagged on ``node``: a class of a
    file that does not parse, a name it does not know (`nameWithheld`), what a
    run refuses."""
    flags = node.get("metadata")
    if not isinstance(flags, dict):
        return
    if flags.get("nameWithheld"):
        meta["nameWithheld"] = flags["nameWithheld"]
    said = [
        d
        for d in flags.get("diagnostics") or []
        if isinstance(d, dict) and d.get("code") in _NODE_CODES
    ]
    if said:
        meta["diagnostics"] = [*(meta.get("diagnostics") or []), *said]
    if flags.get("isErrored"):
        meta["isErrored"] = True
        fault = str(flags.get("errorMessage", ""))
        refused = any(d["code"] in _REFUSALS and d.get("message") == fault for d in said)
        meta["errorMessage"] = fault if refused else f"SyntaxError: {fault}"


def _names_in_ids(owner: str, ports: list[dict[str, Any]]) -> dict[str, str]:
    """What the id of each port of node `owner` of the payload names it by,
    by its attribute: its name, as in the runtime's graph, and where two
    ports of one side have one name, a class the runtime refuses, the name
    and the attribute, so that each is drawn with its own edges."""
    words = [_attr(owner, port) for port in ports]
    named = [(str(p.get("direction")), str(p.get("name", word))) for p, word in zip(ports, words)]
    taken = {name for _side, name in named}
    ids: dict[str, str] = {}
    for word, (side, name) in zip(words, named):
        shown = name
        if named.count((side, name)) > 1:
            while shown in taken:  # `X.A`, unless a port has that name
                shown += f".{word}"
        ids[word] = shown
    return ids


class _Bound:
    """One binding of a name of the workflow to a node."""

    def __init__(self, line: int, instance: _Instance, port_names: dict[str, str]) -> None:
        self.line = line
        self.instance = instance
        # What a connection writes after the dot → the name the port has.
        self.port_names = port_names


def _bound_at(bindings: list[_Bound], line: Any) -> _Bound:
    """The node a name stands for on `line`: the last one bound above it, as
    the builder runs both branches of an `if` in the order they are written."""
    if isinstance(line, int):
        above = [binding for binding in bindings if binding.line <= line]
        if above:
            return above[-1]
    return bindings[-1]


def _attr(owner: str, port: dict[str, Any]) -> str:
    """What a connection writes after the dot for a port of node `owner` of
    the payload (`rewrite.port_word`)."""
    from wfpy.rewrite import port_word

    return port_word(owner, port)


def _add_errors_elsewhere(errors: list[dict[str, Any]], payload: dict[str, Any]) -> None:
    """The faults of the other files the static reading went through, each
    once: the error importing raised is often one of them."""
    seen = {(_resolved(str(error.get("file", ""))), error.get("line")) for error in errors}
    for error in payload.get("errors") or []:
        location = error.get("location") if isinstance(error, dict) else None
        if not isinstance(location, dict):
            continue
        if error.get("code") in ("block_not_read", "end_not_read"):
            # A warning of the reading, not a fault: said as the sidecar says it.
            errors.append(
                {
                    "message": str(error.get("message", "")),
                    "file": str(location.get("file", "")),
                    "line": location.get("line"),
                    "column": location.get("column"),
                    "severity": "warning",
                    "code": error["code"],
                }
            )
            continue
        place = (_resolved(str(location.get("file", ""))), location.get("line"))
        message = str(error.get("message", ""))
        refused = error.get("code") in _REFUSALS
        # What importing the file raised may be this refusal, at the class;
        # another refusal of the same class is another error.
        if any(message in str(e["message"]) for e in errors) if refused else place in seen:
            continue
        seen.add(place)
        errors.append(
            {
                "message": message if refused else f"SyntaxError: {message}",
                "file": str(location.get("file", "")),
                "line": location.get("line"),
                "column": location.get("column"),
            }
        )


def _resolved(file: str) -> str:
    try:
        return str(Path(file).resolve())
    except OSError:
        return file


def _control_kind(ports: list[dict[str, Any]]) -> str:
    """`if` or `loop` for the ports of a control construct, else nothing."""
    if not ports or any(port.get("role") != "control" for port in ports):
        return ""
    names = {port.get("name") for port in ports}
    return "loop" if "iter" in names else "if" if "cond" in names else ""


def _value_written(node: dict[str, Any]) -> Any:
    """The value the call of the `if_` or the `loop` ``node`` writes out
    (`if_(True)`, `loop([1, 2])`); None for a name or a port, which only a run
    can say."""
    given = [*(node.get("args") or []), *(node.get("kwargs") or {}).values()]
    try:
        return ast.literal_eval(str(given[0])) if len(given) == 1 else None
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        return None


def _port(
    owner: str, port: dict[str, Any], file_path: str, directions: dict[str, str]
) -> dict[str, Any]:
    # The runtime names a port by the name it is declared with
    # (`Port[T](name="...")`), else by its attribute, and gives the direction
    # as it is written: `inout` for one that is not.
    attr = _attr(owner, port)
    name = str(port.get("name", attr))
    entry: dict[str, Any] = {
        "id": "",  # `name_ports` gives it
        "name": name,
        "direction": directions.get(attr) or port.get("direction", "in"),
        "type": port.get("type", "any"),
        **({"ext": port["ext"]} if isinstance(port.get("ext"), str) and port["ext"] else {}),
        "role": port.get("role", "data"),
    }
    place = _place(port.get("location"), file_path)
    if place:
        entry["source"] = place
    return entry


def _place(location: Any, file_path: str) -> dict[str, Any] | None:
    """A place of the static reading as the runtime writes one: the resolved
    file and the line."""
    if not isinstance(location, dict) or not isinstance(location.get("line"), int):
        return None
    file = str(location.get("file") or file_path)
    return {"file": str(Path(file).resolve()), "line": location["line"]}


# ── The error, and what it belongs to ──────────────────────────────────


def _errors(
    file_path: str, exc: BaseException, faults: tuple[SourceFault, ...]
) -> list[dict[str, Any]]:
    """The errors of the document: each is a message and where it is."""
    if faults:
        return [
            {
                "message": f"SyntaxError: {fault.message}",
                "file": file_path,
                "line": fault.line,
                "column": fault.column,
            }
            for fault in faults
        ]
    file, line, column = _raised_at(exc, file_path)
    return [
        {
            "message": exc.said
            if isinstance(exc, NodeRuleBroken)
            else f"{type(exc).__name__}: {exc}",
            "file": file,
            "line": line,
            "column": column,
        }
    ]


def _raised_at(exc: BaseException, file_path: str) -> tuple[str, int | None, int | None]:
    """Where `exc` belongs: a syntax error names its own file and line, any
    other is at the last line of `file_path` it went through."""
    if isinstance(exc, SyntaxError) and exc.lineno:
        return exc.filename or file_path, exc.lineno, exc.offset or None
    if isinstance(exc, NodeRuleBroken) and exc.at is not None:
        return exc.at[0], exc.at[1], None
    here = str(Path(file_path).resolve())
    line: int | None = None
    for frame in traceback.extract_tb(exc.__traceback__):
        try:
            same = str(Path(frame.filename).resolve()) == here
        except OSError:
            same = False
        if same and frame.lineno:
            line = frame.lineno
    return file_path, line, None


def _flag(
    document: dict[str, Any],
    payload: dict[str, Any],
    doc_ids: list[str | None],
    owner: tuple[str, str, int] | None,
    message: str,
) -> None:
    """Flag what an error belongs to (`owner_of`): the nodes of the class it
    is in, or the node or the edge of the workflow's statement it is on. The
    error stays the file's: it is reported once, where it is."""
    if owner is None:
        return
    kind, name, statement_line = owner
    nodes = {str(node.get("id")): node for node in document["graph"]["nodes"]}
    if kind == "class":
        for position, node in enumerate(payload.get("nodes", [])):
            if str(node.get("ref", "")) == name and doc_ids[position] is not None:
                _mark(nodes.get(str(doc_ids[position])), message)
        return
    if name != payload.get("workflow"):
        return
    for position, node in enumerate(payload.get("nodes", [])):
        if (node.get("location") or {}).get("line") == statement_line and node.get("ref"):
            _mark(nodes.get(str(doc_ids[position])), message)
    drawn = [edge for edge in document["graph"]["edges"] if edge.get("source")]
    for edge in drawn:
        if edge["source"].get("line") == statement_line:
            _mark(edge, message)


def _mark(element: dict[str, Any] | None, message: str) -> None:
    if element is None:
        return
    meta = element.get("meta")
    if not isinstance(meta, dict):
        meta = {}
        element["meta"] = meta
    meta["isErrored"] = True
    meta.setdefault("errorMessage", message)
