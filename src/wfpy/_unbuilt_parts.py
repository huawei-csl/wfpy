"""The parts of a workflow's body that a run did not build, in its drawing.

A run builds one arm of an `if`, and its document has the nodes of that arm
alone: the frame of another says `inactive`, and is empty (`_block_frames`).
`wfpy plan --format graph --unbuilt` asks for what the source writes there too.
`add_unbuilt` takes it from the reading of the source that draws a file without
running it (`RewriteEngine.export_workflow_graph`, in the form `_static_plan`
gives it):

- The nodes of each part that was not built, and of the body of a `for` that
  made no turn, are in the frame of their part. They say `inactive`, and their
  ids are of the part and the name there, `unbuilt:block:1.else:praise`, which
  no node of a run has.
- So are the connections written in such a part, each to the real node, or the
  workflow's own port, where it goes out of the part. One whose two ends are
  connected in the run is in the drawing already, and is not said again.
- A name that holds one node or another, by the parts that were built, is the
  one it is in this run.
- A node has the parameters of a node that was made, each with the text that the
  call gives it: its value is a run's.
- What only a run can say is left out, as in that reading. The file ran, so this
  is no fault of it: the `note` of the node says it, and no diagnostic.

A node of the source and the one a run made of it are told by the line that
makes them, and by their order on it; of those a `for` made, the last turn's is
the one that the code after it means.
"""

from __future__ import annotations

import ast
from collections.abc import Callable, Collection, Mapping
from typing import TYPE_CHECKING, Any

from wfpy import _source_text
from wfpy._graph_export import ROOT_SCOPE
from wfpy._project_index import _class_parameters, declared_as, is_workflow_function
from wfpy._unread_blocks import CODE, END_NOT_READ, TYPE_NOT_READ, in_a_part_not_built

if TYPE_CHECKING:
    from wfpy._block_frames import Body, Sources
    from wfpy._project_index import ProjectIndex
    from wfpy._python_blocks import Block

#: The warnings of the reading that say what it does not know of a node.
_NOT_KNOWN = (CODE, END_NOT_READ, TYPE_NOT_READ, "name_withheld", "name_not_sure")

#: A node of the document and the ids of its ports, by what they are in the
#: reading of the source: the id of the port there.
_Ends = dict[str, tuple[str, str]]


def add_unbuilt(
    drawn: dict[str, Any],
    body: Body,
    made_at: Mapping[str, int],
    connected_at: Collection[int],
    sources: Sources,
) -> None:
    """Put in `drawn`, the `graph` of a run's document with its frames, what the
    parts of `body` that were not built would have made. `made_at` and
    `connected_at` are `_block_frames.frames_of`'s."""
    frames = {scope["id"]: scope for scope in drawn["subgraphs"]}
    lines = {*made_at.values(), *connected_at}
    unbuilt = {part for part, frame in frames.items() if frame.get("inactive")}
    for block in body.blocks.blocks:
        turn = block.parts[0]
        if block.kind == "for" and turn.surely_makes:
            if not any(turn.line <= line <= turn.end_line for line in lines):
                unbuilt.add(turn.id)
    read = _read(body, sources) if unbuilt else None
    if read is None:
        return
    payload, nodes, ids = read

    def not_built(scope: str | None) -> bool:
        while scope is not None and scope not in unbuilt:
            scope = frames[scope]["parent"]
        return scope is not None

    ends: _Ends = {}
    built: dict[int, list[tuple[dict[str, Any], dict[str, Any]]]] = {}
    for node, its_id in zip(payload["nodes"], ids):
        found = nodes.get(str(its_id))
        if found is None or node.get("kind") in ("wf-input", "wf-output"):
            continue
        if not not_built(found["scope"]):
            built.setdefault(node["_at"], []).append((node, found))
            continue
        found = {**found, **_said(found["meta"])}
        found["meta"].update(_parameters(sources.index(body.file), body.file, node, found["meta"]))
        node_id = f"unbuilt:{found['scope']}:{found['label']}"
        ports = [
            {**port, "id": port["id"].replace(found["id"], node_id, 1)} for port in found["ports"]
        ]
        drawn["nodes"].append({**found, "id": node_id, "ports": ports, "inactive": True})
        frames[found["scope"]]["nodes"].append(node_id)
        for port, entry in zip(node["ports"], ports):
            ends[port["id"]] = (node_id, entry["id"])
    _add_built(ends, drawn, built, made_at)
    choices, chosen = payload["_choices"], _chosen(body, unbuilt, lines)

    def is_so(when: Mapping[int, Collection[int]], line: int) -> bool:
        # By the blocks that the line is not in: of its own, it says the parts
        # that were not built.
        for choice, arms in when.items():
            block, built_arms = chosen.get(choices[choice], (None, ()))
            if block is not None and not block.line <= line <= block.end_line:
                if built_arms and not set(arms) & set(built_arms):
                    return False
        return True

    def not_built_edge(edge: dict[str, Any]) -> bool:
        line = (edge.get("_called") or edge.get("location") or {}).get("line")
        part = body.blocks.at(line) if line is not None else None
        if line is None or part is None or not not_built(part.id):
            return False
        return not edge.get("_maybe") or any(is_so(when, line) for when in edge["_maybe"])

    _add_edges(drawn, payload, ends, not_built_edge)


def _said(meta: dict[str, Any]) -> dict[str, Any]:
    """The `meta` of a node that was not built with its faults alone among its
    diagnostics, and a `note` of what the reading does not know of it."""
    said = {name: value for name, value in meta.items() if name != "diagnostics"}
    diagnostics = meta.get("diagnostics", [])
    faults = [d for d in diagnostics if d["code"] not in _NOT_KNOWN]
    notes = [in_a_part_not_built(d["message"]) for d in diagnostics if d not in faults]
    if faults:
        said["diagnostics"] = faults
    return {"meta": said, **({"note": " ".join(notes)} if notes else {})}


def _parameters(
    index: ProjectIndex, file: str, node: dict[str, Any], meta: dict[str, Any]
) -> dict[str, list[dict[str, str]]]:
    """The `parameters` and the `definitionParams` of `node`, as the document
    has them for a node that was made (`_graph_export`), less each `value`."""
    found = declared_as(index, file, str(node.get("ref", "")))
    if found is None:
        return {}
    _kind, definition = found
    made_of = index.definition_node(definition)
    positional: list[str] | None = None
    factory = False
    if isinstance(made_of, ast.ClassDef):
        declared = _class_parameters(index, definition, made_of)
    elif isinstance(made_of, (ast.FunctionDef, ast.AsyncFunctionDef)):
        factory = not is_workflow_function(made_of)
        takes = made_of.args
        if not factory and not ast.unparse(takes):
            return {}  # as of a workflow that was made
        declared = _source_text.signature_parameters(index.text(definition.file) or "", made_of)
        positional = [arg.arg for arg in (*takes.posonlyargs, *takes.args)]
    else:
        return {}
    call = _source_text.instantiation_call(meta.get("source"), definition.name, factory)
    given = _source_text.call_expressions(call, positional)
    of_the_type = [{"kind": "value", "type": "Any", **parameter} for parameter in declared]
    parameters = [
        {
            **{name: text for name, text in parameter.items() if name != "defaultValue"},
            **({"expression": given[parameter["name"]]} if parameter["name"] in given else {}),
        }
        for parameter in of_the_type
    ]
    return {"parameters": parameters, "definitionParams": of_the_type}


def _chosen(
    body: Body, unbuilt: Collection[str], lines: Collection[int]
) -> dict[int, tuple[Block, set[int]]]:
    """The arms that the run may have taken of each block, by the line of the
    block and as `_body_ways` numbers them; none where that is not known."""
    chosen: dict[int, tuple[Block, set[int]]] = {}
    turns = [block for block in body.blocks.blocks if block.kind == "for"]
    for block in body.blocks.blocks:
        made = {
            number
            for number, part in enumerate(block.parts)
            if any(part.line <= line <= part.end_line for line in lines)
        }
        if block.kind == "for":
            made = {1} if 0 in made else {0} if block.id in unbuilt else set()
        elif not made or any(loop.line < block.line <= loop.end_line for loop in turns):
            # Another part, or the way that builds none; so too in a `for`,
            # whose last turn may have taken another than the one before.
            arms = range(len(block.parts) + 1)
            made = {n for n in arms if not (block.parts[n:] and block.parts[n].id in unbuilt)}
        chosen[block.line] = (block, made)
    return chosen


def _add_built(
    ends: _Ends,
    drawn: dict[str, Any],
    built: Mapping[int, list[tuple[dict[str, Any], dict[str, Any]]]],
    made_at: Mapping[str, int],
) -> None:
    """The node that the run made of each in `built`, by its line, for the
    connections that leave a part."""
    made: dict[int, list[dict[str, Any]]] = {}
    for node in drawn["nodes"]:
        if node["id"] in made_at:
            made.setdefault(made_at[node["id"]], []).append(node)
    for line, read in built.items():
        here = made.get(line, [])
        if not here or len(here) % len(read):
            continue  # not one for each of the source's: which is not known
        for (node, found), real in zip(read, here[-len(read) :]):
            ids = {(port["name"], port["direction"]): port["id"] for port in real["ports"]}
            for port, entry in zip(node["ports"], found["ports"]):
                if (entry["name"], entry["direction"]) in ids:
                    ends[port["id"]] = (real["id"], ids[entry["name"], entry["direction"]])


def _add_edges(
    drawn: dict[str, Any],
    payload: dict[str, Any],
    ends: _Ends,
    not_built: Callable[[dict[str, Any]], bool],
) -> None:
    """The edges of the source that are `not_built`, between those `ends`."""
    from wfpy._static_plan import _place

    own = {node["id"] for node in drawn["nodes"] if node["kind"] in ("wf-input", "wf-output")}
    there = {edge["id"] for edge in drawn["edges"]}
    root = next(scope for scope in drawn["subgraphs"] if scope["id"] == ROOT_SCOPE)
    for edge in payload["edges"]:
        if not not_built(edge):
            continue
        joined: list[tuple[str, str] | None] = []
        for end, kind, side in ((edge["from"], "input", "out"), (edge["to"], "output", "in")):
            if end.get("kind") == "node":
                joined.append(ends.get(str(end.get("portId"))))
            else:
                port = f"wf:{kind}:{end.get('port')}"
                joined.append((port, f"port:{port}:{side}") if port in own else None)
        left, right = joined
        if left is None or right is None:
            continue
        edge_id = f"edge:{left[1]}->{right[1]}"
        if edge_id in there:
            continue
        there.add(edge_id)
        root["edges"].append(edge_id)
        drawn["edges"].append(
            {
                "id": edge_id,
                "from": left[1],
                "to": right[1],
                "scope": ROOT_SCOPE,
                "fromNode": left[0],
                "toNode": right[0],
                "source": _place(edge.get("location"), payload["file"]),
                "inactive": True,
            }
        )


def _read(
    body: Body, sources: Sources
) -> tuple[dict[str, Any], dict[str, dict[str, Any]], list[str | None]] | None:
    """What the source of `body` says: as the sidecar exports it; its nodes as
    a document has them, by their ids; and those ids in the export's order.
    None where the source cannot be read so."""
    import libcst as cst

    from wfpy._static_plan import _document
    from wfpy.rewrite import RewriteEngine, RewriteError, load_drawable_module

    try:
        if body.file not in sources.engines:
            sources.engines[body.file] = RewriteEngine(body.file, *load_drawable_module(body.file))
        engine: RewriteEngine = sources.engines[body.file]
        fn, _body, _parents = engine._find_workflow_def(body.function.name)
        if engine._line_of(fn.name) != body.function.lineno:
            return None  # another of that name
        payload = engine.export_workflow_graph(
            workflow=body.function.name, include_nested=False, _with_calls=True
        )
    except (RewriteError, cst.ParserSyntaxError):
        return None
    # The document is for its nodes alone: the edges are those of the payload.
    nodes = {**payload, "edges": []}
    document, ids = _document(nodes, sources.index(body.file), body.file)
    return payload, {node["id"]: node for node in document["graph"]["nodes"]}, ids
