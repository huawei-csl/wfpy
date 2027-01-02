"""Python's own `if` and `for` of a workflow's body as frames of its drawing.

The document an editor draws (`_graph_export.export_graph_json`) has a frame for
each block that `_python_blocks` says of the body: an entry of its `subgraphs`
of kind `group`, whose title is the block's header as written. An `if` has a
frame in it for each of its arms, and a `for` holds its nodes itself.
`frames_of` makes them of the blocks and of lines alone: the line of the body
where each node and each connection was made. So whatever draws a workflow asks
it, with a run's lines or with those of a reading of the source.

Whether an arm was built is read from those lines too: it was, if something was
made at a line of it; it was not, if it surely makes something and nothing was,
or if another arm was built of an `if` in no loop, which runs once at most. Of
any other arm nothing is known, and nothing is said. No condition is evaluated a
second time: it may give another answer. A reading of the source says every arm,
built or not, and the body of a `for` once.
"""

from __future__ import annotations

import ast
from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Any

import libcst as cst

from wfpy import _source_text
from wfpy._connect_calls import own_parts, times_bound
from wfpy._graph_export import ROOT_SCOPE
from wfpy._project_index import ProjectIndex
from wfpy._python_blocks import Block, Blocks, Part, blocks_of
from wfpy._unread_blocks import Reader

#: The longest value a frame says beside its title.
_LONGEST = 40

#: What a person may do to the frame of a block or of a part, by the word that
#: an `editScope` request says: what an editor's menu calls it, and what it asks
#: for first, where it needs a text.
ADD_ELIF, ADD_ELSE, DELETE_PART = "add-elif", "add-else", "delete-part"
_EDITS = {
    ADD_ELIF: {"label": "Add elif…", "ask": "Condition, for example: n > 1"},
    ADD_ELSE: {"label": "Add else"},
    DELETE_PART: {"label": "Delete this part"},
}

#: What the frame of a `for` says in a drawing that no run made.
DRAWN_ONCE = "drawn once: the file does not run"


@dataclass(frozen=True)
class Body:
    """The body of a workflow as its file writes it, with its blocks. `editable`
    is whether an edit reads that text: not where a fault of it was repaired."""

    file: str
    function: ast.FunctionDef | ast.AsyncFunctionDef
    blocks: Blocks
    editable: bool = True


class Sources:
    """The files one export reads for its frames, each read and parsed once.
    `unbuilt` is whether it says what the parts that were not built would have
    made too (`_unbuilt_parts`, whose readings of the files are `engines`)."""

    def __init__(self, unbuilt: bool = False) -> None:
        self.unbuilt = unbuilt
        self.engines: dict[str, Any] = {}
        self._readers: dict[str, Reader] = {}
        self._editable: dict[str, bool] = {}

    def index(self, file: str) -> ProjectIndex:
        """What was read of the project of `file`, of which a body was asked."""
        return self._readers[file].index

    def body(self, file: str, line: int) -> Body | None:
        """The body of the function that begins at `line` of `file`; None where
        it has no `if` and no `for`, or the file cannot be read."""
        parsed = _source_text.parsed(file)
        found = _source_text.function_at({"file": file, "line": line})
        if parsed is None or found is None:
            return None
        text, function = found
        if not any(isinstance(p, (ast.If, ast.For, ast.AsyncFor)) for p in ast.walk(function)):
            return None
        if file not in self._readers:
            index = ProjectIndex.for_file(file)
            index.quiet = True
            index.use_text(file, *parsed)
            self._readers[file] = Reader(file, index)
            self._editable[file] = _read_by_an_edit(text)
        blocks = blocks_of(text, function, self._readers[file])
        return Body(file, function, blocks, self._editable[file])

    def connects_input(self, body: Body, name: str) -> Block | None:
        """The innermost block that holds the first `connect()` of `body` from the
        workflow's own input `name`; None where no block shows one."""
        reader = self._readers[body.file]
        calls = (part for part in own_parts(body.function) if isinstance(part, ast.Call))
        for call in sorted(calls, key=lambda call: (call.lineno, call.col_offset)):
            by_name = [word.value for word in call.keywords if word.arg == "source"]
            source = next(iter([*call.args, *by_name]), None)
            if not isinstance(source, ast.Constant) or source.value != name:
                continue
            part = body.blocks.at(call.lineno)
            if part is not None and reader.is_connect(ast.unparse(call.func), call.lineno):
                return next(block for block in body.blocks.blocks if part in block.parts)
        return None


def add_frames(
    drawn: dict[str, Any],
    body: Body,
    made_at: Mapping[str, int],
    connected_at: Collection[int],
    values: Mapping[str, Any] | None = None,
    ran: bool = True,
    once: bool = False,
) -> None:
    """Put the frames of `body` in `drawn`, the `graph` of a document, and each
    node in the frame that holds it: its `scope`, never its `id`."""
    frames = frames_of(body, made_at, connected_at, values, ran, once)
    if not frames:
        return
    scope_of = {node: frame["id"] for frame in frames for node in frame["nodes"]}
    for node in drawn["nodes"]:
        node["scope"] = scope_of.get(node["id"], node["scope"])
    root = next(scope for scope in drawn["subgraphs"] if scope["id"] == ROOT_SCOPE)
    root["children"] = [frame["id"] for frame in frames if frame["parent"] == ROOT_SCOPE]
    root["nodes"] = [node for node in root["nodes"] if node not in scope_of]
    drawn["subgraphs"] += frames


def frames_of(
    body: Body,
    made_at: Mapping[str, int],
    connected_at: Collection[int],
    values: Mapping[str, Any] | None = None,
    ran: bool = True,
    once: bool = False,
) -> list[dict[str, Any]]:
    """The frames of `body`, each before those in it.

    `made_at` is the line of the body where each node was made, by the node's
    id, and `connected_at` that of each connection: for what a helper makes, the
    line of the body's call. `values` is what the workflow's parameters were
    given. `ran` is whether the body ran to its end: of one that did not,
    nothing is said of what was not built. `once` is whether the body was read
    and not run, so that the nodes of a `for` are those of one turn."""
    nodes: dict[str, list[str]] = {}
    for node, line in made_at.items():
        part = body.blocks.at(line)
        if part is not None:
            nodes.setdefault(part.id, []).append(node)
    lines = {*made_at.values(), *connected_at}
    # Of a `while` too, which has no frame; its `else` is in no turn.
    turns = [
        range(loop.body[0].lineno, (loop.body[-1].end_lineno or loop.lineno) + 1)
        for loop in ast.walk(body.function)
        if isinstance(loop, (ast.For, ast.AsyncFor, ast.While))
    ]
    frames: list[dict[str, Any]] = []
    for block in body.blocks.blocks:
        said = _title(block.keyword, block.text)
        if block.kind == "for":
            # Its nodes are in the frame itself, which the part of its body is.
            said["accepts"] = True
            said["titleKeywords"] = ["in"]
            note = DRAWN_ONCE if once else _values_said(block, body, values or {})
            if note:
                said["note"] = note
        else:
            said["column"] = True  # its parts one under another, in their order
        said.update(_edits(body, block))
        frames.append(_frame(block, block.parent or ROOT_SCOPE, block.header, body.file, said))
        again = any(block.line in turn for turn in turns)
        unbuilt = _unbuilt(block, lines, again) if ran and block.kind == "if" else {}
        for part in block.parts:
            if part.id == block.id:
                continue
            said = {} if part.text is None else _title(part.kind, part.text)
            if part.id in unbuilt:
                said.update(inactive=True, note=unbuilt[part.id])
            said["accepts"] = True
            said.update(_edits(body, block, part))
            frames.append(_frame(part, block.id, part.label, body.file, said))
    for frame in frames:
        frame["children"] = [inner["id"] for inner in frames if inner["parent"] == frame["id"]]
        frame["nodes"] = nodes.get(frame["id"], [])
    return frames


def edits_of(block: Block, part: Part | None = None) -> list[str]:
    """What an `editScope` request can do now to the frame of `block`, or of
    `part` of it, in the order of a menu. An `if` has one `else` at most, and is
    none without its first part."""
    if part is not None:
        return [DELETE_PART] if part.kind in ("elif", "else") else []
    if block.kind != "if":
        return []
    return [ADD_ELIF] if block.parts[-1].kind == "else" else [ADD_ELIF, ADD_ELSE]


def _edits(body: Body, block: Block, part: Part | None = None) -> dict[str, Any]:
    edits = [{"id": name, **_EDITS[name]} for name in edits_of(block, part)]
    return {"edits": edits} if edits and body.editable else {}


def _read_by_an_edit(text: str) -> bool:
    """Whether libcst, by which an edit reads a file, reads all that Python
    does of this one."""
    try:
        cst.parse_module(text)
    except cst.ParserSyntaxError:
        return False
    return True


def _frame(
    of: Block | Part, parent: str, label: str, file: str, said: Mapping[str, Any]
) -> dict[str, Any]:
    return {
        "id": of.id,
        "kind": "group",
        "parent": parent,
        "label": label,
        "titled": True,  # drawn as written: an editor gives other titles capitals
        "edgesThrough": True,  # a connection crosses its border unmarked: it has no port
        "source": {"file": file, "line": of.line, "endLine": of.end_line},
        **said,
    }


def _title(keyword: str, text: str) -> dict[str, Any]:
    """What a title that is Python says more: the word it begins with, and the
    rest, which an editor lets a person change."""
    return {
        "titleStyle": "code",
        "titleLead": keyword,
        "editTitle": text,
        "editTitlePrompt": _ASKED[keyword],
    }


#: What an editor asks a person who changes the title, by the word it begins with.
_ASKED = {
    "if": "Condition",
    "elif": "Condition",
    "for": "Loop, for example: i in range(n)",
}


def _unbuilt(block: Block, lines: Collection[int], again: bool) -> dict[str, str]:
    """What is said of each arm of an `if` that was not built, by its id. What
    the condition was is said where the other arm was built: with neither, the
    body may never have come to the `if`. `again` is whether the body may come
    to it more than once, each time to another arm."""
    built = {
        part.id: any(part.line <= line <= part.end_line for line in lines) for part in block.parts
    }
    another = any(built.values()) and not again
    said = {"then": "not built", "elif": "not built", "else": "not built"}
    if [part.kind for part in block.parts] == ["then", "else"] and any(built.values()):
        said["then"] += ": the condition is false"
        said["else"] += ": the condition is true"
    return {
        part.id: said[part.kind]
        for part in block.parts
        if not built[part.id] and (another or part.surely_makes)
    }


def _values_said(block: Block, body: Body, values: Mapping[str, Any]) -> str:
    """`n = 3, k = 2`: the parameters the header of a `for` names, with what
    they were given, where the body gives the name no other value."""
    header = ast.parse(f"async def _():\n {block.header}:\n  pass")
    names = [part for part in ast.walk(header) if isinstance(part, ast.Name)]
    names.sort(key=lambda name: (name.lineno, name.col_offset))
    said: list[str] = []
    for name in dict.fromkeys(part.id for part in names):
        if name in values and times_bound(body.function, name) == 1:
            value = _written(values[name])
            if value is not None:
                said.append(f"{name} = {value}")
    return ", ".join(said)


def _written(value: Any) -> str | None:
    """`value` as Python writes it, if it is a plain one (a number, a text, a
    list of them) and short."""
    if isinstance(value, (str, list, tuple, dict)) and len(value) > _LONGEST:
        return None
    try:
        text = _source_text.python_literal(value)
        ast.literal_eval(text)
    except Exception:  # its `repr` may be a person's code
        return None
    return text if len(text) <= _LONGEST else None
