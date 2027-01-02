"""A workflow and every workflow nested under it, exported in one go.

``wfpy plan <file> --format graph --hierarchy`` exports the root workflow's
graph as ``--format graph`` does, plus a ``hierarchy``: one entry per nested
workflow *instance*, at its path from the root, carrying its own graph.

Each nested graph is elaborated from the instance the parent built -- the
workflow definition that instance holds, factory parameters and all, its body
called with the arguments the parent's call gave it -- which is
what a run does (``runner.build_plan``) and what a standalone
``plan --workflow <name>`` does not. An IDE navigating the hierarchy reads every
view from one export instead of starting a ``wfpy plan`` per drill-down, and
builds its outline from the same tree.
"""

from __future__ import annotations

import inspect
from typing import TYPE_CHECKING, Any

from wfpy.core import WorkflowDef

if TYPE_CHECKING:
    from wfpy._block_frames import Sources

# Deeper than any real hierarchy; a guard against a workflow that nests itself.
MAX_DEPTH = 32


def _definition_file(wf_def: WorkflowDef) -> str | None:
    target = wf_def.builder_fn if wf_def.builder_fn is not None else wf_def.cls
    try:
        return inspect.getsourcefile(target) if target is not None else None
    except TypeError:
        return None


def _count_nodes(exported: dict[str, Any]) -> int:
    """The workflow's own nodes, not its ports nor those of a part of its body
    that was not built."""
    nodes = (exported.get("graph") or {}).get("nodes") or []
    return sum(
        1
        for node in nodes
        if node.get("kind") not in ("wf-input", "wf-output") and not node.get("inactive")
    )


def _nested_instances(graph: Any) -> list[tuple[str, Any]]:
    """The nested workflow instances in *graph*: (instance name, its record).

    A workflow instance (`child(instance=...)`) answered by a past run is not
    elaborated: it runs nothing, and its graph is not part of this run.
    """
    found = []
    for name, rec in graph.actors.items():
        if not isinstance(rec.meta, WorkflowDef):
            continue
        if getattr(rec.instance, "_wfpy_workflow_instance", None) is not None:
            continue
        found.append((name, rec))
    return found


def _export_instance(
    wf_def: WorkflowDef,
    path: list[str],
    node_id: str | None,
    source_path: str | None,
    lineage: tuple[str, ...],
    sources: Sources,
    revisions: dict[str, str],
    instance: Any = None,
) -> dict[str, Any]:
    """The entry of one instance. `revisions` is its parent's
    ``meta.sourceRevisions``, which has the files of every workflow below it."""
    from wfpy._graph_export import ROOT_SCOPE, revisions_drawn
    from wfpy.graph import ConnectionRefused, export_graph_json
    from wfpy.runner import _build_workflow_graph, nested_workflow_arguments

    entry: dict[str, Any] = {
        "path": path,
        "workflowName": wf_def.name,
        **({"sourcePath": source_path} if source_path else {}),
        **({"nodeId": node_id} if node_id else {}),
        "children": [],
    }
    of_files = revisions_drawn(wf_def)
    _add_files(revisions, of_files)
    try:
        # A nested instance with the arguments its parent's call gave it.
        args, kwargs = nested_workflow_arguments(instance)
        graph = _build_workflow_graph(wf_def, args, kwargs)
        exported = export_graph_json(graph, (args, kwargs), sources)
    except ConnectionRefused as exc:
        if not path:
            raise  # the root's own: `wfpy plan` says it, or draws it (`partial`)
        entry["error"] = str(exc)
        return entry
    except Exception as exc:  # an instance that does not elaborate is reported, not fatal
        entry["error"] = f"{type(exc).__name__}: {exc}"
        return entry

    entry["graph"] = exported
    entry["nodeCount"] = _count_nodes(exported)
    for name, rec in _nested_instances(graph):
        child_def: WorkflowDef = rec.meta
        child_path = [*path, name]
        definition = getattr(rec.instance, "_wfpy_definition", None) or {}
        child_source = definition.get("file") or _definition_file(child_def)
        child_node_id = f"node:{ROOT_SCOPE}:{name}"
        if len(child_path) > MAX_DEPTH or child_def.name in lineage:
            _add_files(of_files, revisions_drawn(child_def))
            entry["children"].append(
                {
                    "path": child_path,
                    "workflowName": child_def.name,
                    **({"sourcePath": child_source} if child_source else {}),
                    "nodeId": child_node_id,
                    "children": [],
                    "truncated": True,
                }
            )
            continue
        entry["children"].append(
            _export_instance(
                child_def,
                child_path,
                child_node_id,
                child_source,
                (*lineage, child_def.name),
                sources,
                of_files,
                rec.instance,
            )
        )
    if of_files:
        exported["graph"].setdefault("meta", {})["sourceRevisions"] = of_files
    _add_files(revisions, of_files)
    return entry


def _add_files(revisions: dict[str, str], more: dict[str, str]) -> None:
    for file, revision in more.items():
        revisions.setdefault(file, revision)


def export_hierarchy(
    wf_def: WorkflowDef, source_path: str | None = None, unbuilt: bool = False
) -> dict[str, Any]:
    """The root's graph export, plus ``hierarchy``: the root and every nested instance.
    ``unbuilt`` is `_block_frames.Sources`'.

    ``hierarchy`` is a tree. Each entry has its ``path`` of instance names from
    the root (``[]`` for the root), ``workflowName``, ``sourcePath`` (the file
    defining it), ``nodeId`` (its node in the parent's graph), ``nodeCount``,
    ``graph`` (its own ``--format graph`` export; absent on the root, whose
    graph is the export's), and ``children``. An instance that fails to
    elaborate has ``error`` instead of a graph; one past the depth guard, or a
    workflow nesting itself, has ``truncated``.
    """
    from wfpy._block_frames import Sources

    source_path = source_path or _definition_file(wf_def)
    sources = Sources(unbuilt)
    root = _export_instance(wf_def, [], None, source_path, (wf_def.name,), sources, {})
    exported = root.pop("graph", None)
    if exported is None:
        raise RuntimeError(root.get("error") or f"workflow {wf_def.name!r} did not elaborate")
    return {**exported, "hierarchy": root}
