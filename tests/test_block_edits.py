"""The edits of an editor that draws Python's own `if` and `for` as frames.

`createScope` writes one, `updateScope` changes its header, `editScope` adds a
part and takes one out, and `createNode` and `moveNode` take the part a node goes
to. An edit of a node says which node it
means by what the drawing has of it (`nodeId`, `nodeScope`, `nodeSource`): two
arms may make a node of one name, and a loop makes several by one line.

Each row builds the file the edit leaves, as a run does: one that parses is not
one that runs.
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path
from textwrap import indent
from typing import Any

import pytest

from wfpy._source_bytes import revision_of
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import export_graph_json
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _MUTATION_OPS, _handle_request, features

HEAD = """from wfpy import Port, connect, task, workflow


@task
class A:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, x: str) -> str:
        return x


@task
class B:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, x: str) -> str:
        return x


@task
class Sized:
    size: int

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, x: str) -> str:
        return x


@workflow(inputs={"Text": str}, outputs={"Result": str})
def flow(n: int = 3, fast: bool = True):
"""
FIRST = HEAD.count("\n")  # the line above the body


@pytest.fixture
def file(tmp_path: Path) -> Path:
    return tmp_path / "flow.py"


def _ask(file: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _graph(file: Path) -> dict[str, Any]:
    """The graph of the workflow, built as a run builds it."""
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph: dict[str, Any] = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))
    return dict(graph["graph"])


def _edges(file: Path) -> list[str]:
    def said(port: str) -> str:
        owner, _, name = port.rpartition(":")
        return name if owner.startswith("port:wf") else f"{owner.rpartition(':')[2]}.{name}"

    def end(port: str, side: str) -> str:
        if port.startswith("port:wf"):
            return port.split(":")[3]
        return said(port)

    return sorted(f"{end(e['from'], 'out')}->{end(e['to'], 'in')}" for e in _graph(file)["edges"])


def _frames(file: Path) -> dict[str, list[str]]:
    """What each frame holds, by its id: the root's own nodes left out."""
    _root, *frames = _graph(file)["subgraphs"]
    return {f["id"]: [node.rpartition(":")[2] for node in f["nodes"]] for f in frames}


def _drawn(file: Path, label: str) -> dict[str, Any]:
    """What an editor says of the node the run's drawing calls `label`."""
    node = next(node for node in _graph(file)["nodes"] if node["label"] == label)
    fields = {"nodeId": node["id"], "nodeSource": node["location"]}
    return fields if node["scope"] == "scope:root" else {**fields, "nodeScope": node["scope"]}


def _port(actor: str, port: str) -> dict[str, str]:
    return {"type": "actor", "actor": actor, "port": port}


def _body(file: Path) -> str:
    text = file.read_text(encoding="utf-8")
    ast.parse(text)
    assert text.startswith(HEAD)
    return text[len(HEAD) :]


def _said(reply: Any) -> list[str]:
    """What the reply warns of, a line by its number in the body."""
    warnings = (reply.diagnostic or {}).get("warnings", [])
    return [_in_body(warning["message"]) for warning in warnings]


def _in_body(message: str) -> str:
    """`message`, where `line 42` is `line 1` for the first line of the body."""
    words = message.split(" ")
    for at, word in enumerate(words[1:], 1):
        digits = word.strip(",).:(")
        if digits.isdigit() and words[at - 1].lower().strip("(") == "line":
            words[at] = word.replace(digits, str(int(digits) - FIRST))
    return " ".join(words)


CHAIN = """    a = A()
    b = B()
    connect('Text', a.In)
    connect(a.Out, b.In)
    connect(b.Out, 'Result')
"""
ARMS = """    if fast:
        model = Sized(size=1)
        connect('Text', model.In)
    else:
        model = Sized(size=2)
        connect('Text', model.In)
    connect(model.Out, 'Result')
"""
LOOP = """    previous = 'Text'
    for i in range(n):
        stage = Sized(size=i)
        connect(previous, stage.In)
        previous = stage.Out
    connect(previous, 'Result')
"""


# ── createScope ───────────────────────────────────────────────────────

NEW_BLOCKS = {
    "an-if": (
        CHAIN,
        {"kind": "if", "title": "fast and n > 3"},
        CHAIN + "    if fast and n > 3:\n        pass\n",
        "block:1",
    ),
    "a-for": (
        CHAIN,
        {"kind": "for", "title": "i, c in enumerate('ab')"},
        CHAIN + "    for i, c in enumerate('ab'):\n        pass\n",
        "block:1",
    ),
    # An editor keeps a frame's place by its id, which counts the blocks.
    "below-the-blocks-there-are-and-above-the-return": (
        ARMS + "    return\n",
        {"kind": "if", "title": "n > 3"},
        ARMS + "    if n > 3:\n        pass\n    return\n",
        "block:2",
    ),
    "above-the-line-that-deletes-its-name": (
        "    k = n\n    a = A()\n    del k\n",
        {"kind": "if", "title": "k > 3"},
        "    k = n\n    a = A()\n    if k > 3:\n        pass\n    del k\n",
        "block:1",
    ),
    "in-an-empty-body": (
        "    pass\n",
        {"kind": "if", "title": "fast"},
        "    if fast:\n        pass\n",
        "block:1",
    ),
    "in-an-arm-that-holds-nothing": (
        "    if fast:\n        pass\n    else:\n        b = B()\n",
        {"kind": "for", "title": "i in range(n)", "scope": "block:1.then"},
        "    if fast:\n        for i in range(n):\n            pass\n    else:\n        b = B()\n",
        "block:2",
    ),
    "below-the-comments-of-the-arm": (
        "    if fast:\n        # todo: the fast way\n        pass  # nothing yet\n",
        {"kind": "if", "title": "n > 2", "scope": "block:1.then"},
        "    if fast:\n        # todo: the fast way\n        # nothing yet\n        if n > 2:\n"
        "            pass\n",
        "block:2",
    ),
    "below-a-node-of-the-arm": (
        "    if fast:\n        a = A()\n    else:\n        b = B()\n",
        {"kind": "if", "title": "n > 2", "scope": "block:1.else"},
        "    if fast:\n        a = A()\n    else:\n        b = B()\n        if n > 2:\n"
        "            pass\n",
        "block:2",
    ),
    "of-the-loop-s-own-name": (
        "    for i in range(n):\n        a = A()\n",
        {"kind": "if", "title": "i % 2", "scope": "block:1"},
        "    for i in range(n):\n        a = A()\n        if i % 2:\n            pass\n",
        "block:2",
    ),
}


@pytest.mark.parametrize("row", NEW_BLOCKS)
def test_a_new_block_is_written_empty_and_the_answer_has_its_id(file: Path, row: str) -> None:
    body, args, after, scope = NEW_BLOCKS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    edges = _edges(file)
    reply = _ask(file, "createScope", **args)
    assert (reply.status, _said(reply), _body(file)) == ("ok", [], after), reply.message
    assert reply.diagnostic == {"scope": scope}
    drawn = next(frame for frame in _graph(file)["subgraphs"] if frame["id"] == scope)
    assert (drawn["label"], drawn["editTitle"]) == (
        f"{args['kind']} {args['title']}",
        args["title"],
    )
    assert _edges(file) == edges


def test_a_new_block_says_the_new_ids_of_those_below_it(file: Path) -> None:
    """An editor keeps the place of a frame by its id."""
    body = (
        "    if fast:\n        a = A()\n        for i in range(n):\n            b = B()\n"
        "    for j in range(n):\n        if j:\n            c = A()\n"
        "        elif fast:\n            d = A()\n    else:\n        e = A()\n"
    )
    file.write_text(HEAD + body, encoding="utf-8")

    def ids() -> dict[tuple[str, ...], str]:
        """The id of each frame, by its label and those around it."""
        _root, *drawn = _graph(file)["subgraphs"]
        frames = {frame["id"]: frame for frame in drawn}

        def path(frame: dict[str, Any] | None) -> tuple[str, ...]:
            return () if frame is None else (*path(frames.get(frame["parent"])), frame["label"])

        return {path(frame): one for one, frame in frames.items()}

    before = ids()
    reply = _ask(file, "createScope", kind="if", title="n > 7", scope="block:1.then")
    after = ids()
    assert reply.diagnostic == {
        "scope": "block:3",
        "renamedScopes": {one: after[at] for at, one in before.items() if after[at] != one},
    }
    assert reply.diagnostic["renamedScopes"]["block:4.elif1"] == "block:5.elif1"


NO_IF = "as a condition. Write one like 'fast and limit > 3'."
NO_FOR = "as a loop. Write one like 'i in range(3)'."
NO_INPUT = (
    "its values come in the run, and the network is built before. Use an argument of the workflow."
)
NO_BLOCK = {
    "no-expression": ("if", "n >", f"Python cannot read 'n >' {NO_IF}"),
    "an-assignment": ("if", "n = 3", f"Python cannot read 'n = 3' {NO_IF}"),
    "nothing": (
        "if",
        "",
        "The condition is empty. Write one like 'fast and limit > 3'.",
    ),
    "nothing-to-go-over": ("for", " ", "The loop is empty. Write one like 'i in range(3)'."),
    "a-yield": (
        "if",
        "(yield)",
        "A condition cannot use 'yield' or 'await'. Write one without them.",
    ),
    "more-than-a-header": (
        "if",
        "fast:\n        a = 1\n    if n",
        f"Python cannot read 'fast:\\n        a = 1\\n    if n' {NO_IF}",
    ),
    "no-in": ("for", "i range(3)", f"Python cannot read 'i range(3)' {NO_FOR}"),
    "no-name": (
        "for",
        "3 in range(3)",
        f"Python cannot read '3 in range(3)' {NO_FOR}",
    ),
    "a-name-of-nothing": (
        "if",
        "many > 2",
        "Nothing in this file is called 'many': the condition uses it. Define or import it, then "
        "try again.",
    ),
    "a-port": (
        "if",
        "a.Out == 'x'",
        "a.Out is a port, not the value it sends. It cannot be compared here. Let a node compare "
        "the value and send the result.",
    ),
    "a-port-alone": (
        "if",
        "a.Out",
        "a.Out is a port, not the value it sends. It is neither true nor false here. To choose by "
        "a value it sends, write a node whose action has a guard. To ask whether there is a port "
        'at all, write "is not None".',
    ),
    "a-port-to-go-over": (
        "for",
        "i in a.Out",
        "a.Out is a port, not the value it sends. It has nothing to go over here, since no node "
        "has sent a value yet. Let a node read the values: it fires as they come.",
    ),
    "an-input": (
        "if",
        "Text == 'a'",
        f"'Text' is an input of this workflow, and the condition cannot use it: {NO_INPUT}",
    ),
    "a-node-s-name": (
        "for",
        "a in range(3)",
        "Not added: 'a' is a node of this workflow. Use another name.",
    ),
    "a-name-of-the-file": (
        "for",
        "A in range(3)",
        "Not added: 'A' is read at line 1 already. Use another name.",
    ),
    "a-node-s-name-in-a-condition": (
        "if",
        "(a := n) > 2",
        "Not added: 'a' is a node of this workflow. Use another name.",
    ),
    "another-kind": ("while", "n", "A new block is an 'if' or a 'for', not 'while'"),
}


@pytest.mark.parametrize("row", NO_BLOCK)
def test_a_header_no_run_could_read_is_refused_in_words(file: Path, row: str) -> None:
    kind, title, words = NO_BLOCK[row]
    file.write_text(HEAD + CHAIN, encoding="utf-8")
    reply = _ask(file, "createScope", kind=kind, title=title)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == CHAIN


# ── updateScope ───────────────────────────────────────────────────────

THREE = """    if fast:  # the short way
        a = A()
    elif n > 2:  # why
        b = B()
    else:
        pass
"""
OVER = "    for i in range(n):\n        a = Sized(size=i)\n"
HEADERS = {
    "if": (THREE, "block:1", "n > 5 or fast", THREE.replace("if fast:", "if n > 5 or fast:")),
    "elif": (THREE, "block:1.elif1", "n > 3", THREE.replace("n > 2", "n > 3")),
    "for": (OVER, "block:1", "i in (1, 2)", OVER.replace("range(n)", "(1, 2)")),
    "one-name-more": (
        OVER,
        "block:1",
        "i, c in enumerate('ab')",
        OVER.replace("i in range(n)", "i, c in enumerate('ab')"),
    ),
    "the-same": (THREE, "block:1", "fast", THREE),
    "a-name-the-condition-gives": (
        THREE,
        "block:1",
        "(k := n) > 5",
        THREE.replace("fast:", "(k := n) > 5:", 1),
    ),
}


@pytest.mark.parametrize("row", HEADERS)
def test_a_header_is_changed_and_nothing_else(file: Path, row: str) -> None:
    body, scope, title, after = HEADERS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "updateScope", scope=scope, title=title)
    assert (reply.status, _said(reply), _body(file)) == ("ok", [], after), reply.message
    _graph(file)


NO_HEADER = {
    "then": (
        THREE,
        "block:1.then",
        "n",
        "'then' has no text of its own. Change the text of its 'if'.",
    ),
    "else": (
        THREE,
        "block:1.else",
        "n",
        "'else' has no text to change: it runs when nothing above it does.",
    ),
    "no-such-block": (
        THREE,
        "block:4",
        "n",
        "This workflow has no block 'block:4' now. Draw the workflow again, then try again.",
    ),
    "a-name-the-loop-gives": (
        OVER,
        "block:1",
        "k in range(n)",
        "Not changed: line 2 uses 'i', and this would no longer give it. Change that line in the "
        "file, or use another name.",
    ),
    "a-name-of-a-line-below": (
        "    if n > 2:\n        a = A()\n    k = 1\n",
        "block:1",
        "k > 2",
        "'k' is made only at line 3, below where the condition uses it. Move it up, or use another "
        "name.",
    ),
    "a-name-of-another-arm": (
        "    if fast:\n        k = 1\n        a = Sized(size=k)\n"
        "    elif n > 2:\n        b = B()\n",
        "block:1.elif1",
        "k > 2",
        "Nothing gives 'k' a value above line 4, where it is used now. Move it up, or use another "
        "name.",
    ),
    "a-port": (
        "    a = A()\n    if fast:\n        b = B()\n",
        "block:1",
        "not a.Out",
        "a.Out is a port, not the value it sends. It is neither true nor false here. To choose by "
        "a value it sends, write a node whose action has a guard. To ask whether there is a port "
        'at all, write "is not None".',
    ),
}


@pytest.mark.parametrize("row", NO_HEADER)
def test_a_header_that_cannot_be_written_is_refused_in_words(file: Path, row: str) -> None:
    body, scope, title, words = NO_HEADER[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "updateScope", scope=scope, title=title)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == body


# ── createNode in a part, and the connection drawn to it next ─────────


@pytest.mark.parametrize(
    ("scope", "before", "after", "edges"),
    [
        (
            "block:1.then",
            "    a = A()\n    if fast:\n        pass\n    else:\n        b = B()\n",
            "    a = A()\n    if fast:\n        new = Sized(size=3)\n"
            '        connect(a.Out, new.In)\n        connect(new.Out, "Result")\n'
            "    else:\n        b = B()\n",
            ["a.Out->new.In", "new.Out->Result"],
        ),
        (
            "block:1.else",
            "    a = A()\n    if not fast:\n        b = B()\n    else:\n        b = B()\n",
            "    a = A()\n    if not fast:\n        b = B()\n    else:\n        b = B()\n"
            "        new = Sized(size=3)\n        connect(a.Out, new.In)\n"
            '        connect(new.Out, "Result")\n',
            ["a.Out->new.In", "new.Out->Result"],
        ),
        (
            # A person's own comments, which went with the `pass`.
            "block:1.then",
            "    a = A()\n    if fast:\n        # todo: fast\n        pass  # nothing yet\n",
            "    a = A()\n    if fast:\n        # todo: fast\n        # nothing yet\n"
            "        new = Sized(size=3)\n        connect(a.Out, new.In)\n"
            '        connect(new.Out, "Result")\n',
            ["a.Out->new.In", "new.Out->Result"],
        ),
        (
            # A loop's one turn: the line goes below the loop, where the last
            # node of a loop is connected.
            "block:1",
            "    a = A()\n    for _ in range(1):\n        pass\n",
            "    a = A()\n    for _ in range(1):\n        new = Sized(size=3)\n"
            '    connect(a.Out, new.In)\n    connect(new.Out, "Result")\n',
            ["a.Out->new.In", "new.Out->Result"],
        ),
    ],
)
def test_a_node_made_in_a_part_is_connected_where_it_is(
    file: Path, scope: str, before: str, after: str, edges: list[str]
) -> None:
    file.write_text(HEAD + before, encoding="utf-8")
    made = _ask(file, "createNode", type="Sized", name="new", params={"size": 3}, scope=scope)
    assert (made.status, _said(made)) == ("ok", []), made.message
    assert _frames(file)[scope][-1] == "new"
    result = {"type": "workflow", "name": "Result"}
    for source, target in ((_port("a", "Out"), _port("new", "In")), (_port("new", "Out"), result)):
        reply = _ask(file, "connect", from_port=source, to_port=target)
        assert (reply.status, _said(reply)) == ("ok", []), reply.message
    assert _body(file) == after
    assert _edges(file) == edges


@pytest.mark.parametrize("within, scope", [("", "block:1"), ("    if fast:\n", "block:2.then")])
def test_two_nodes_made_in_a_loop_are_joined_in_it(file: Path, within: str, scope: str) -> None:
    indent = "        " + "    " * bool(within)
    header = "    for _ in range(n):\n" + ("    " + within if within else "")
    file.write_text(HEAD + header + indent + "pass\n", encoding="utf-8")
    for name in ("left", "right"):
        assert _ask(file, "createNode", type="A", name=name, scope=scope).status == "ok"
    reply = _ask(file, "connect", from_port=_port("left_1", "Out"), to_port=_port("right_1", "In"))
    assert _said(reply) == [
        "The line goes into the loop, so it joins these two nodes on every turn."
    ]
    assert _body(file) == (
        f"{header}{indent}left = A()\n{indent}right = A()\n{indent}connect(left.Out, right.In)\n"
    )
    assert _edges(file) == [
        "left.Out->right.In",
        "left_1.Out->right_1.In",
        "left_2.Out->right_2.In",
    ]


NO_PART = {
    "the-if-itself": (
        THREE,
        "block:1",
        "An 'if' holds its nodes in its parts. Choose one: 'then' or 'elif' or 'else'.",
    ),
    "no-such-part": (
        THREE,
        "block:2",
        "This workflow has no block 'block:2' now. Draw the workflow again, then try again.",
    ),
    "on-one-line": (
        "    if fast: a = A()\n",
        "block:1.then",
        "Line 1 has the block and what is in it on one line. Put what is in it on a line of its "
        "own in the file, then try again.",
    ),
}


@pytest.mark.parametrize("op", ["createNode", "moveNode"])
@pytest.mark.parametrize("row", NO_PART)
def test_a_part_that_takes_no_node_is_refused_in_words(file: Path, row: str, op: str) -> None:
    body, scope, words = NO_PART[row]
    body += "    c = B()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    args = {"name": "c"} if op == "moveNode" else {"name": "new", "type": "B"}
    reply = _ask(file, op, scope=scope, **args)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == body


# ── moveNode ──────────────────────────────────────────────────────────

MOVED = {
    "into-an-arm": (
        CHAIN + "    if fast:\n        pass\n",
        "b",
        "block:1.then",
        "    a = A()\n    connect('Text', a.In)\n    if fast:\n        b = B()\n"
        "        connect(a.Out, b.In)\n        connect(b.Out, 'Result')\n",
        [],
    ),
    "into-an-arm-with-comments": (
        "    # the first\n    a = A()\n    connect('Text', a.In)\n    if fast:\n"
        "        # todo: the fast way\n        pass  # nothing yet\n",
        "a",
        "block:1.then",
        "    if fast:\n        # todo: the fast way\n        # nothing yet\n        # the first\n"
        "        a = A()\n        connect('Text', a.In)\n",
        [],
    ),
    "above-what-uses-it-in-the-arm": (
        "    a = A()\n    if fast:\n        b = B()\n        connect(a.Out, b.In)\n",
        "a",
        "block:1.then",
        "    if fast:\n        b = B()\n        a = A()\n        connect(a.Out, b.In)\n",
        [],
    ),
    "out-of-an-arm": (
        "    b = B()\n    if fast:\n        a = A()\n        connect(a.Out, b.In)\n    else:\n"
        "        pass\n",
        "a",
        None,
        "    b = B()\n    a = A()\n    connect(a.Out, b.In)\n    if fast:\n        pass\n"
        "    else:\n        pass\n",
        [],
    ),
    "from-arm-to-arm": (
        "    if fast:\n        pass\n    else:\n        a = A()\n        connect('Text', a.In)\n",
        "a",
        "block:1.then",
        "    if fast:\n        a = A()\n        connect('Text', a.In)\n    else:\n        pass\n",
        [],
    ),
    "out-of-a-loop": (
        "    a = A()\n    for i in range(2):\n        b = B()\n    connect(a.Out, b.In)\n",
        "b",
        None,
        "    a = A()\n    b = B()\n    for i in range(2):\n        pass\n"
        "    connect(a.Out, b.In)\n",
        ["The loop made this node on every turn. There is one of it now."],
    ),
    "where-it-is": (ARMS, "model", "block:1.then", ARMS, []),
}


@pytest.mark.parametrize("row", MOVED)
def test_a_node_moves_with_its_connections(file: Path, row: str) -> None:
    body, name, scope, after, said = MOVED[row]
    file.write_text(HEAD + body, encoding="utf-8")
    edges = _edges(file) if row not in ("from-arm-to-arm", "out-of-a-loop") else None
    source = (
        {"nodeSource": {"file": str(file), "line": FIRST + 4}, "nodeScope": "block:1.else"}
        if row == "from-arm-to-arm"  # the arm that did not run: drawn by the source alone
        else _drawn(file, name)
    )
    reply = _ask(file, "moveNode", name=name, **source, **({"scope": scope} if scope else {}))
    assert (reply.status, _said(reply), _body(file)) == ("ok", said, after), reply.message
    if edges is not None:
        assert _edges(file) == edges
    assert name in (_frames(file)[scope] if scope else [n["label"] for n in _graph(file)["nodes"]])


BELOW = "    connect(z.Out, 'Result')\n"
#: A move from a part to another, after which the line below finds no node in a
#: run of one turn. A run of none found none before, or finds none now.
MISSING = {
    "from-beside-a-loop": (
        "    if n > 1:\n        for i in range(n):\n            z = Sized(size=i)\n"
        "    else:\n        z = A()\n",
        ("block:1.else", "block:1.then"),
    ),
    "from-the-first-turn": (
        "    for i in range(n):\n        if i:\n            y = B()\n        else:\n"
        "            z = A()\n",
        ("block:2.else", "block:2.then"),
    ),
    "from-every-turn": (
        "    for i in range(n):\n        z = A()\n        if i:\n            pass\n",
        ("block:1", "block:2.then"),
    ),
}


@pytest.mark.parametrize("row", MISSING)
def test_a_move_says_the_line_that_more_runs_find_no_node_at(file: Path, row: str) -> None:
    """It was a bare ok where some run had no node there before the move."""
    body, (held, scope) = MISSING[row]

    def with_one_turn() -> None:
        given = file.read_text(encoding="utf-8")
        file.write_text(given.replace("n: int = 3", "n: int = 1"), encoding="utf-8")

    file.write_text(HEAD + body + BELOW, encoding="utf-8")
    with_one_turn()
    _graph(file)
    file.write_text(HEAD + body + BELOW, encoding="utf-8")
    reply = _ask(file, "moveNode", name="z", nodeScope=held, scope=scope)
    line = _body(file).splitlines().index(BELOW.strip("\n")) + 1
    assert (reply.status, _said(reply)) == (
        "ok",
        [
            f"Line {line} still uses 'z', and some runs do not make it now. In those, that line "
            "fails."
        ],
    )
    _graph(file)
    with_one_turn()
    with pytest.raises(UnboundLocalError):
        _graph(file)


def test_a_move_says_nothing_of_a_run_that_had_no_node_before(file: Path) -> None:
    body = "    for i in range(n):\n        if i:\n            z = A()\n" + BELOW
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "moveNode", name="z", nodeScope="block:2.then", scope="block:1")
    assert (reply.status, _said(reply)) == ("ok", [])


NOT_MOVED = {
    "a-line-that-stays": (
        "    a = A()\n    last = a.Out\n    if fast:\n        pass\n",
        "a",
        "block:1.then",
        "Not moved: 'a' may then be missing at line 2 ('last = a.Out'). Change that line in the "
        "file, then try again.",
    ),
    "what-it-is-made-of": (
        LOOP,
        "stage",
        None,
        "Not moved: it uses 'i', and nothing gives it a value there.",
    ),
    "a-loop-that-goes-on-using-it": (
        LOOP.replace("size=i", "size=1"),
        "stage",
        None,
        "Not moved: 'stage' is used on every turn of the loop, by line 5 ('previous = "
        "stage.Out'). Change that line in the file, then try again.",
    ),
    "another-node-of-the-name": (
        ARMS,
        "model",
        "block:1.else",
        "Not moved: 'model' would then be another one at line 6 ('connect('Text', model.In)'). "
        "Change that line in the file, then try again.",
    ),
    "another-value-there": (
        "    k = 1\n    a = Sized(size=k)\n    k = 2\n    if fast:\n        pass\n",
        "a",
        "block:1.then",
        "Not moved: it uses 'k', and it has another value there.",
    ),
}


@pytest.mark.parametrize("row", NOT_MOVED)
def test_a_move_that_would_leave_the_file_wrong_is_refused_at_the_line(
    file: Path, row: str
) -> None:
    body, name, scope, words = NOT_MOVED[row]
    file.write_text(HEAD + body, encoding="utf-8")
    where = {"scope": scope} if scope else {}
    reply = _ask(file, "moveNode", name=name, **_drawn(file, name), **where)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == body


# ── Which node an edit means ──────────────────────────────────────────

SLOW = ARMS.replace("if fast", "if not fast")  # the `else` arm is the one drawn


def test_a_parameter_is_changed_on_the_node_that_is_drawn(file: Path) -> None:
    """It went to the first arm, which the person does not see."""
    file.write_text(HEAD + SLOW, encoding="utf-8")
    reply = _ask(
        file,
        "updateNodeParameter",
        entity="model",
        parameterName="size",
        newValue="7",
        **_drawn(file, "model"),
    )
    assert (reply.status, _said(reply)) == ("ok", [])
    assert _body(file) == SLOW.replace("size=2", "size=7")


def test_a_deletion_takes_the_node_that_is_drawn_alone(file: Path) -> None:
    """Both arms' nodes went, with all their connections."""
    file.write_text(HEAD + SLOW, encoding="utf-8")
    reply = _ask(file, "deleteNode", name="model", **_drawn(file, "model"))
    assert _body(file) == (
        "    if not fast:\n        model = Sized(size=1)\n        connect('Text', model.In)\n"
        "    else:\n        pass\n    connect(model.Out, 'Result')\n"
    )
    assert (reply.status, _said(reply)) == (
        "ok",
        ["Line 6 still uses 'model', and some runs do not make it now. In those, that line fails."],
    )


#: A node made on the line of a header, each body with the line of it. Every
#: edit but one by the name alone answered "Draw the workflow again".
ON_ONE_LINE = {
    "if": ("    if fast: b = Sized(size=1)\n", 1),
    "else": ("    if not fast:\n        a = A()\n    else: b = Sized(size=1)\n", 3),
    "elif": ("    if n > 5: a = A()\n    elif fast: b = Sized(size=1)\n", 2),
    "for": ("    for i in range(1): b = Sized(size=1)\n", 1),
    "if-in-a-for": ("    for i in range(1):\n        if fast: b = Sized(size=1)\n", 2),
    "with": ("    with __import__('io').StringIO(): b = Sized(size=1)\n", 1),
    "others-on-it": ("    if fast: a = A(); b = Sized(size=1); connect(a.Out, b.In)\n", 1),
}


@pytest.mark.parametrize("row", ON_ONE_LINE)
def test_a_node_made_on_the_line_of_a_header_is_found(file: Path, row: str) -> None:
    body, line = ON_ONE_LINE[row]
    file.write_text(HEAD + body, encoding="utf-8")
    drawn = _drawn(file, "b")
    assert drawn["nodeSource"]["line"] == line + FIRST
    no_line = {key: value for key, value in drawn.items() if key != "nodeSource"}

    for said in (drawn, no_line, {}):
        file.write_text(HEAD + body, encoding="utf-8")
        reply = _ask(file, "renameNode", old="b", new="chosen", **said)
        assert (reply.status, reply.message, _body(file)) == (
            "ok",
            "ok",
            body.replace("b =", "chosen =").replace("b.In", "chosen.In"),
        )
        file.write_text(HEAD + body, encoding="utf-8")
        edit = {"entity": "b", "parameterName": "size", "newValue": "7"}
        reply = _ask(file, "updateNodeParameter", **edit, **said)
        assert (reply.status, _body(file)) == ("ok", body.replace("size=1", "size=7"))

        # Nothing is left for the header where its one line goes.
        file.write_text(HEAD + body, encoding="utf-8")
        for op in ("deleteNode", "moveNode"):
            reply = _ask(file, op, name="b", **said)
            assert (reply.status, _in_body(reply.message)) == (
                "error",
                f"Line {line} has the block and what is in it on one line. "
                "Put what is in it on a line of its own in the file, then try again.",
            )
            assert reply.diagnostic["code"] == "scope_on_one_line"
            assert _body(file) == body


def test_a_line_of_a_header_that_makes_another_node_now_is_refused(file: Path) -> None:
    file.write_text(HEAD + "    if fast: q = A()\n    b = A()\n", encoding="utf-8")
    where = {"file": str(file), "line": 1 + FIRST}
    reply = _ask(file, "deleteNode", name="b", nodeId="node:scope:root:b", nodeSource=where)
    assert _in_body(reply.message) == (
        "Line 1 makes 'q' now, not 'b'. Draw the workflow again, then try again."
    )


WRAPPER = """
import functools


def note(fn):
    @functools.wraps(fn)
    def inner(*args, **kwargs):
        return fn(*args, **kwargs)

    return inner
"""
UNDER = (
    "    x = A()\n    if fast:\n        y = Sized(size=1)\n"
    "    for i in range(2):\n        z = B()\n        connect(x.Out, z.In)\n"
)


def _under(wrapper: str) -> str:
    """`HEAD` with the workflow under `wrapper`'s decorator."""
    head = HEAD.replace("\n\n@task", f"\n{wrapper}\n\n@task", 1)
    return head.replace("def flow", "@note\ndef flow")


def test_a_workflow_under_a_decorator_is_drawn_and_edited_as_without_it(file: Path) -> None:
    """Each node was at the line where the decorator calls the function, by the
    name of its class, and the frames of the body were not drawn."""
    head = _under(WRAPPER)

    def drawn(head: str) -> tuple[Any, ...]:
        file.write_text(head + UNDER, encoding="utf-8")
        above = head.count("\n")
        nodes = [node for node in _graph(file)["nodes"] if not node["kind"].startswith("wf-")]
        made = [(node["label"], node["location"]["line"] - above) for node in nodes]
        return made, _frames(file), _edges(file)

    assert drawn(head) == drawn(HEAD)
    assert drawn(head)[0] == [("x", 1), ("y", 3), ("z", 5), ("z_1", 5)]

    edit = {"entity": "y", "parameterName": "size", "newValue": "7"}
    reply = _ask(file, "updateNodeParameter", **edit, **_drawn(file, "y"))
    assert (reply.status, reply.message) == ("ok", "ok")
    reply = _ask(file, "renameNode", old="z_1", new="w", **_drawn(file, "z_1"))
    assert reply.status == "ok", reply.message
    written = UNDER.replace("size=1", "size=7").replace("z =", "w =").replace("z.In", "w.In")
    assert file.read_text(encoding="utf-8") == head + written


@pytest.mark.parametrize("elsewhere", [False, True])
def test_a_decorator_that_hides_the_body_is_named(
    file: Path, monkeypatch: pytest.MonkeyPatch, elsewhere: bool
) -> None:
    """A wrapper that does not say what it wraps: a run has its lines alone,
    so drawing again gives the same one."""
    wrapper = WRAPPER.replace("    @functools.wraps(fn)\n", "")
    if elsewhere:
        (file.parent / "hiding.py").write_text(wrapper, encoding="utf-8")
        monkeypatch.syspath_prepend(str(file.parent))
        monkeypatch.delitem(sys.modules, "hiding", raising=False)
        wrapper = "from hiding import note\n"
    file.write_text(_under(wrapper) + UNDER, encoding="utf-8")
    drawn = next(n for n in _graph(file)["nodes"] if n["label"] == "sized")
    said = {"nodeId": drawn["id"], "nodeSource": drawn["location"]}
    for op, args in (
        ("deleteNode", {"name": "sized"}),
        ("renameNode", {"old": "sized", "new": "s"}),
    ):
        reply = _ask(file, op, **args, **said)
        assert (reply.status, reply.message) == (
            "error",
            "A decorator of 'flow' hides which line makes 'sized'. Put @functools.wraps on the "
            "function it returns, or change the node in the file.",
        )
    assert file.read_text(encoding="utf-8") == _under(wrapper) + UNDER


def test_a_part_and_a_name_say_the_node_where_no_line_is_given(file: Path) -> None:
    file.write_text(HEAD + ARMS, encoding="utf-8")
    said = {"nodeId": "node:scope:root:model", "nodeScope": "block:1.else"}
    reply = _ask(
        file, "updateNodeParameter", entity="model", parameterName="size", newValue="7", **said
    )
    assert (reply.status, _body(file)) == ("ok", ARMS.replace("size=2", "size=7"))


def test_a_name_is_changed_wherever_the_body_has_it(file: Path) -> None:
    """One name of the body: a line below the block reads either node by it."""
    file.write_text(HEAD + ARMS, encoding="utf-8")
    reply = _ask(file, "renameNode", old="model", new="best", **_drawn(file, "model"))
    assert (reply.status, _body(file)) == ("ok", ARMS.replace("model", "best"))
    assert _said(reply) == ["Line 5 makes another node named 'model': it has the new name too."]


#: A line that uses the node and is no connection, in a loop and outside one.
LEFT = {
    "in-a-loop": (
        LOOP,
        "stage",
        "Not deleted: line 5 still uses 'stage' ('previous = stage.Out'). Change that line in the "
        "file, then try again.",
    ),
    "in-no-block": (
        "    a = A()\n    b = B()\n    last = a.Out\n    connect(last, b.In)\n",
        "a",
        "Not deleted: line 3 still uses 'a' ('last = a.Out'). Change that line in the file, then "
        "try again.",
    ),
    "in-a-list": (
        "    a = A()\n    b = B()\n    for node in [a, b]:\n        pass\n",
        "b",
        "Not deleted: line 3 still uses 'b' ('for node in [a, b]:'). Change that line in the file, "
        "then try again.",
    ),
    "in-a-function-of-the-body": (
        "    a = A()\n    b = B()\n\n    def wire():\n        connect(a.Out, b.In)\n\n    wire()\n",
        "a",
        "Not deleted: line 7 calls wire(), which uses 'a'. Change that function in the file, then "
        "try again.",
    ),
}


@pytest.mark.parametrize("picked", [True, False])
@pytest.mark.parametrize("row", LEFT)
def test_a_deletion_that_would_break_a_line_is_refused_at_it(
    file: Path, row: str, picked: bool
) -> None:
    """It answered `ok`, and the file no longer ran."""
    body, name, words = LEFT[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "deleteNode", name=name, **(_drawn(file, name) if picked else {}))
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == body


#: An edit of one node a loop made, which is one of its line.
COPIES: dict[str, tuple[str, dict[str, Any], str, str]] = {
    "updateNodeParameter": (
        LOOP,
        {"entity": "stage_1", "parameterName": "size", "newValue": "i + 1"},
        LOOP.replace("size=i", "size=i + 1"),
        "Line 3 makes every copy of this node, so all of them changed.",
    ),
    "renameNode": (
        LOOP,
        {"old": "stage_1", "new": "step"},
        LOOP.replace("stage", "step"),
        "Line 3 makes every copy of this node, so all of them are renamed.",
    ),
    "deleteNode": (
        "    for i in range(n):\n        stage = Sized(size=i)\n"
        "        connect('Text', stage.In)\n",
        {"name": "stage_1"},
        "    for i in range(n):\n        pass\n",
        "Line 2 made every copy of this node, so all of them are gone.",
    ),
    "moveNode": (
        "    for i in range(n):\n        stage = Sized(size=i)\n        if fast:\n"
        "            pass\n",
        {"name": "stage_1", "scope": "block:2.then"},
        "    for i in range(n):\n        if fast:\n            stage = Sized(size=i)\n",
        "Line 3 makes every copy of this node, so all of them moved.",
    ),
}


@pytest.mark.parametrize("op", COPIES)
def test_an_edit_of_one_copy_of_a_loop_says_it_is_one_of_all(file: Path, op: str) -> None:
    body, args, after, words = COPIES[op]
    file.write_text(HEAD + body, encoding="utf-8")
    drawn = _drawn(file, "stage_1")
    assert _ask(file, op, **args).status == "error"  # by its name alone it is not known
    reply = _ask(file, op, **args, **drawn)
    assert (reply.status, _said(reply), _body(file)) == ("ok", [words], after), reply.message
    assert len(words.partition(",")[0]) <= 65
    _graph(file)


TURNS = "    for i in range(n):\n        x = A()\n        y = B()\n    d = B()\n"
ONE_TURN = TURNS.replace("range(n)", "range(n - 2)")
LAST = "This joins the last node the loop makes, whatever"
ONLY = "can be connected here. A line below the loop names the node its last turn made."
#: The body, the two ends, and what is said: how many nodes the loop makes is the
#: workflow's to be given (`n`), and the file shows the default alone.
COUNTED: dict[str, tuple[str, str, str, str, list[str]]] = {
    "the-last": (
        TURNS,
        "x_2",
        "d",
        "ok",
        [f"{LAST} 'n' is. With n = 3 that is 'x_2'; another value gives another node."],
    ),
    "to-the-last": (
        TURNS,
        "d",
        "x_2",
        "ok",
        [f"{LAST} 'n' is. With n = 3 that is 'x_2'; another value gives another node."],
    ),
    "the-only-one": (
        ONE_TURN,
        "x",
        "d",
        "ok",
        [f"{LAST} 'n' is. With n = 3 that is 'x'; another value gives another node."],
    ),
    "two-arguments": (
        TURNS.replace("range(n)", "range(n * fast)"),
        "x_2",
        "d",
        "ok",
        [
            f"{LAST} 'n' and 'fast' are. With n = 3 and fast = True that is 'x_2'; another value "
            "gives another node."
        ],
    ),
    "one-the-default-does-not-make": (
        TURNS,
        "x_4",
        "d",
        "ok",
        ["A line below the loop names the node its last turn made. That may not be 'x_4'."],
    ),
    "not-the-last": (
        TURNS,
        "x",
        "d",
        "error",
        [
            f"Only the last node of the loop, 'x_2' with n = 3, {ONLY} The turns are counted with "
            "the defaults in the file."
        ],
    ),
    "two-of-the-only-turn": (
        ONE_TURN,
        "x",
        "y",
        "ok",
        ["The line goes into the loop, so it joins these two nodes on every turn."],
    ),
    "one-of-two-arms": (
        "    for i in range(1):\n        if fast:\n            x = A()\n        else:\n"
        "            x = B()\n    d = B()\n",
        "x",
        "d",
        "ok",
        [f"{LAST} 'fast' is. With fast = True that is 'x'; another value gives another node."],
    ),
    "fixed-by-the-file": (TURNS.replace("range(n)", "range(3)"), "x_2", "d", "ok", []),
    "fixed-and-not-the-last": (
        TURNS.replace("range(n)", "range(3)"),
        "x",
        "d",
        "error",
        [f"Only the last node of the loop, 'x_2', {ONLY}"],
    ),
}


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", COUNTED)
def test_a_count_that_rests_on_an_argument_is_said(file: Path, row: str, op: str) -> None:
    body, source, target, status, words = COUNTED[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, from_port=_port(source, "Out"), to_port=_port(target, "In"))
    said = [reply.message] if status == "error" else _said(reply)
    # The other warning of such a line: a loop may make no node at all.
    said = [one for one in said if "is made inside a 'for' block" not in one]
    assert (reply.status, said) == (status, words)
    if status == "ok" and op == "connect":
        _graph(file)
    else:
        assert _body(file) == body


def test_a_deletion_says_the_count_it_rests_on(file: Path) -> None:
    body = TURNS + "    connect(x.Out, d.In)\n"
    file.write_text(HEAD + body, encoding="utf-8")
    ends = {"to_port": _port("d", "In")}
    first = _ask(file, "deleteEdge", from_port=_port("x", "Out"), **ends)
    assert (first.status, _in_body(first.message)) == (
        "error",
        "Only the last node of the loop, 'x_2' with n = 3, is connected here (line 5). Draw the "
        "workflow again, then try again. The turns are counted with the defaults in the file.",
    )
    assert _body(file) == body
    last = _ask(file, "deleteEdge", from_port=_port("x_2", "Out"), **ends)
    assert (last.status, _said(last), _body(file)) == ("ok", [], TURNS)


Z_IN = "connect('Text', z.In)\n"
ABOVE = f"    z = A()\n    {Z_IN}"
IN_LOOP = f"    for i in range(n):\n        z = Sized(size=i)\n        {Z_IN}"
IN_ARM = f"    if fast:\n{indent(IN_LOOP, '    ')}    else:\n{indent(ABOVE, '    ')}"
#: Two lines that give one name, one of them a line of a loop: the one node of
#: that name a new line can join, and the line that made each (3 and 5 join it).
SHARED: dict[str, tuple[str, str, dict[str, int]]] = {
    "a-line-above-the-loop": (ABOVE + IN_LOOP, "z_2", {"z": 5, "z_1": 5, "z_2": 5}),
    "a-line-below-the-loop": (IN_LOOP + ABOVE, "z", {"z_1": 3, "z_2": 3, "z_3": 3, "z": 5}),
    "with-a-type": (
        (ABOVE + IN_LOOP).replace("z = ", "z: object = "),
        "z_2",
        {"z": 5, "z_1": 5, "z_2": 5},
    ),
    "the-other-arm": (IN_ARM, "z_2", {"z": 4, "z_1": 4, "z_2": 4}),
    "the-arm-of-the-loop-not-built": (IN_ARM.replace("if fast", "if not fast"), "z", {"z": 7}),
    "two-loops": (
        IN_LOOP + IN_LOOP.replace("range(n)", "range(2)"),
        "z_4",
        {"z_2": 3, "z_3": 6, "z_4": 6},
    ),
}


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", SHARED)
def test_a_connection_joins_the_node_named_of_those_with_one_name(
    file: Path, row: str, op: str
) -> None:
    """It went to another of them with a bare ok, or did not know the last."""
    body, last, made = SHARED[row]
    for name in made:
        file.write_text(HEAD + body, encoding="utf-8")
        before = _edges(file)
        reply = _ask(
            file, op, from_port=_port(name, "Out"), to_port={"type": "workflow", "name": "Result"}
        )
        if name != last:
            assert (reply.status, reply.diagnostic["code"]) == ("error", "not_the_last_of_a_loop")
            assert f"'{last}'" in reply.message.partition(".")[0][:65]
        else:
            assert reply.status == "ok", reply.message
            if op == "connect":
                assert _edges(file) == sorted([*before, f"{name}.Out->Result"])
                continue
        assert _body(file) == body


def test_a_node_whose_name_went_to_another_line_is_said_so(file: Path) -> None:
    file.write_text(HEAD + IN_LOOP + ABOVE, encoding="utf-8")
    reply = _ask(
        file,
        "connect",
        from_port=_port("z_1", "Out"),
        to_port={"type": "workflow", "name": "Result"},
    )
    assert _in_body(reply.message) == (
        "Only 'z' with n = 3 can be connected here. Line 4 gives the name 'z' to another node. "
        "Give each a name of its own in the file, then connect it again. The turns are counted "
        "with the defaults in the file."
    )


@pytest.mark.parametrize("row", SHARED)
def test_a_deletion_takes_the_line_of_the_node_named(file: Path, row: str) -> None:
    body, _last, made = SHARED[row]
    lines = body.splitlines(keepends=True)
    for name, line in made.items():
        file.write_text(HEAD + body, encoding="utf-8")
        ends = {"from_port": {"type": "workflow", "name": "Text"}, "to_port": _port(name, "In")}
        reply = _ask(file, "deleteEdge", **ends)
        assert reply.status == "ok", reply.message
        assert _body(file) == "".join(lines[: line - 1] + lines[line:])
        assert f"Text->{name}.In" not in _edges(file)


@pytest.mark.parametrize("part", ["then", "else"])
def test_a_deletion_takes_the_line_of_the_part_an_id_names(file: Path, part: str) -> None:
    arms = f"    if fast:\n        z = B()\n        {Z_IN}    else:\n{indent(ABOVE, '    ')}"
    file.write_text(HEAD + arms, encoding="utf-8")
    reply = _ask(file, "deleteEdge", source="wf:Text", target=f"n:block:1.{part}:z:p:In")
    one, two = arms.split("    else:\n")
    gone = f"        {Z_IN}"
    left = (one.replace(gone, ""), two) if part == "then" else (one, two.replace(gone, ""))
    assert (reply.status, _body(file)) == ("ok", "    else:\n".join(left)), reply.message


@pytest.mark.parametrize("given", ["z", "a"])
def test_a_name_that_another_gives_its_node_has_that_node(file: Path, given: str) -> None:
    """`first = z`, then `z = first`: the line below still has the loop's node,
    and after `first = a` it has another one."""
    made = "    a = A()\n    for i in range(n):\n        z = Sized(size=i)\n"
    body = f"{made}        first = {given}\n        z = first\n"
    loop, result = _port("z_2", "Out"), {"type": "workflow", "name": "Result"}
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_port=loop, to_port=result)
    if given == "a":
        assert reply.status == "error"
        assert reply.message.startswith("'z_2' has no name of its own: the code uses 'z' again.")
        assert _body(file) == body
        return
    assert (reply.status, _edges(file)) == ("ok", ["z_2.Out->Result"]), reply.message
    assert _ask(file, "deleteEdge", from_port=loop, to_port=result).status == "ok"
    assert _body(file) == body


#: An edit that gives a name alone, which a drawing gives the last node of it.
TWICE = "    z = Sized(size=1)\n    z = Sized(size=2)\n"
TURNED = "    z = Sized(size=1)\n    for i in range(n):\n        z = Sized(size=i)\n"
EITHER = (
    "    if max(n, 2):\n        z = Sized(size=1)\n    else:\n        for i in range(n):\n"
    "            z = Sized(size=i)\n"
)
SIZE = {"entity": "z", "parameterName": "size", "newValue": "7"}
BY_NAME: dict[str, tuple[str, str, dict[str, Any], str | None]] = {
    "change": (TWICE, "updateNodeParameter", SIZE, TWICE.replace("=2", "=7")),
    "delete": (TWICE, "deleteNode", {"name": "z"}, TWICE.partition("\n")[0] + "\n"),
    "change-a-loop": (TURNED, "updateNodeParameter", SIZE, TURNED.replace("=i", "=7")),
    "delete-of-a-loop": (
        TURNED,
        "deleteNode",
        {"name": "z"},
        TURNED.replace("z = Sized(size=i)", "pass"),
    ),
    "change-not-known": (EITHER, "updateNodeParameter", SIZE, None),
    "delete-not-known": (EITHER, "deleteNode", {"name": "z"}, None),
    "move-not-known": (EITHER, "moveNode", {"name": "z"}, None),
}


@pytest.mark.parametrize("row", BY_NAME)
def test_an_edit_by_a_name_alone_is_of_the_node_drawn_so(file: Path, row: str) -> None:
    """Each edited the first line that gives the name, which a drawing calls
    `sized`."""
    body, op, args, after = BY_NAME[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, **args)
    if after is None:
        assert reply.message == (
            f"Lines {FIRST + 2} and {FIRST + 5} each make a node named 'z'. Change the one you "
            "mean in the file."
        )
    assert (reply.status == "ok", _body(file)) == (after is not None, after or body), reply.message


def test_one_of_two_equal_connections_is_deleted_and_the_other_said(file: Path) -> None:
    """Each arm may have the same one, and a name does not say which is drawn."""
    arms = (
        "    if fast:\n        a = A()\n        connect('Text', a.In)\n"
        "    else:\n        a = B()\n        connect('Text', a.In)\n"
    )
    file.write_text(HEAD + arms, encoding="utf-8")
    ends = {"from_port": {"type": "workflow", "name": "Text"}, "to_port": _port("a", "In")}
    first = _ask(file, "deleteEdge", **ends)
    words = "The connection of line 3 is gone. Line 6 makes the same one, and it stays."
    assert (first.status, _said(first)) == ("ok", [words])
    assert _body(file) == arms.replace("        connect('Text', a.In)\n", "", 1)
    second = _ask(file, "deleteEdge", **ends)
    assert (second.status, _said(second)) == ("ok", [])


NOT_THERE = {
    "another-node-s-line": (
        {"line": 2},
        "Line 2 makes 'b' now, not 'a'. Draw the workflow again, then try again.",
    ),
    "a-line-of-no-node": (
        {"line": 3},
        "Line 3 does not make 'a' now. Draw the workflow again, then try again.",
    ),
}


@pytest.mark.parametrize("op", ["deleteNode", "moveNode"])
@pytest.mark.parametrize("row", NOT_THERE)
def test_a_line_that_makes_another_node_now_is_refused(file: Path, row: str, op: str) -> None:
    source, words = NOT_THERE[row]
    file.write_text(HEAD + CHAIN, encoding="utf-8")
    where = {"file": str(file), "line": source["line"] + FIRST}
    reply = _ask(file, op, name="a", nodeId="node:scope:root:a", nodeSource=where)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == CHAIN


#: The drawing was made without the `else` of the first block, which an edit has
#: added since: the line that made the `s` of block:2.else makes the other one now.
MOVED_DOWN = """\
    if n > 1:
        q = A()
    else:
        pass
    if fast:
        s = Sized(size=1)
    else:
        s = Sized(size=2)
"""
OLD, NOW = 6, 8
GONE, LEFT_IN = "        s = Sized(size=2)\n", "        pass\n"
#: Each edit of a node: its arguments, and the body it leaves when it is of the
#: `s` of block:2.else.
OF_A_NODE: dict[str, tuple[dict[str, Any], str]] = {
    "deleteNode": ({"name": "s"}, MOVED_DOWN.replace(GONE, LEFT_IN)),
    "renameNode": ({"old": "s", "new": "t"}, MOVED_DOWN.replace("s = S", "t = S")),
    "updateNodeParameter": (
        {"entity": "s", "parameterName": "size", "newValue": "7"},
        MOVED_DOWN.replace("size=2", "size=7"),
    ),
    "moveNode": (
        {"name": "s", "scope": "block:1.else"},
        MOVED_DOWN.replace(GONE, LEFT_IN).replace(LEFT_IN, GONE, 1),
    ),
}
IN_ELSE = {"nodeId": "node:scope:root:s", "nodeScope": "block:2.else"}
AGAIN = "Draw the workflow again, then try again."


def _on(file: Path, line: int) -> dict[str, Any]:
    return {"nodeSource": {"file": str(file), "line": line + FIRST}}


@pytest.mark.parametrize("op", OF_A_NODE)
def test_a_line_in_another_part_than_the_request_says_is_refused(file: Path, op: str) -> None:
    """The line alone decided, so the edit was made to the `s` of the other arm."""
    args, after = OF_A_NODE[op]
    file.write_text(HEAD + MOVED_DOWN, encoding="utf-8")
    in_no_block = {"nodeId": IN_ELSE["nodeId"]}
    for where in (IN_ELSE, in_no_block, {**IN_ELSE, "nodeScope": "scope:root"}):
        reply = _ask(file, op, **args, **where, **_on(file, OLD))
        words = f"Line 6 makes 's' in another part of the workflow now. {AGAIN}"
        assert (reply.status, _in_body(reply.message)) == ("error", words)
        assert reply.diagnostic["code"] == "node_not_found"
        assert _body(file) == MOVED_DOWN
    for where in (_on(file, NOW), {**IN_ELSE, **_on(file, NOW)}, IN_ELSE):
        file.write_text(HEAD + MOVED_DOWN, encoding="utf-8")
        reply = _ask(file, op, **args, **where)
        assert (reply.status, _body(file)) == ("ok", after), reply.message


@pytest.mark.parametrize("op", OF_A_NODE)
def test_an_id_with_no_part_and_no_line_is_of_a_node_in_no_block(file: Path, op: str) -> None:
    """The name alone is enough for an editor that sends nothing else."""
    args, _after = OF_A_NODE[op]
    in_no_block = {"nodeId": IN_ELSE["nodeId"]}
    file.write_text(HEAD + MOVED_DOWN, encoding="utf-8")
    reply = _ask(file, op, **args, **in_no_block)
    words = f"'s' is made only inside an 'if' or a 'for' now. {AGAIN}"
    assert (reply.status, reply.message) == ("error", words)
    assert reply.diagnostic["code"] == "node_not_found"
    assert _body(file) == MOVED_DOWN
    assert _ask(file, op, **args).status == "ok"

    own = "    s = Sized(size=3)\n"
    file.write_text(HEAD + own + MOVED_DOWN, encoding="utf-8")
    reply = _ask(file, op, **args, **in_no_block)
    assert reply.status == "ok", reply.message
    assert not _body(file).startswith(own)
    if op != "renameNode":  # a name is changed wherever the body has it
        assert "size=1" in _body(file) and "size=2" in _body(file)


@pytest.mark.parametrize("op", OF_A_NODE)
def test_a_copy_of_a_loop_is_found_by_its_part(file: Path, op: str) -> None:
    """A drawing numbers the nodes of a loop, and the code has no such name."""
    loop = "    for i in range(n):\n        s = Sized(size=2)\n"
    args, _after = OF_A_NODE[op]
    args = {key: "s_1" if value == "s" else value for key, value in args.items()}
    if op == "moveNode":
        args["scope"] = "scope:root"
    bodies = []
    for where in (_on(file, 2), {}):
        file.write_text(HEAD + loop, encoding="utf-8")
        reply = _ask(file, op, **args, nodeId="node:scope:root:s_1", nodeScope="block:1", **where)
        assert reply.status == "ok", reply.message
        bodies.append((_body(file), _said(reply)))
    assert bodies[0] == bodies[1]
    assert bodies[0][0] != loop
    file.write_text(HEAD + loop, encoding="utf-8")
    assert _ask(file, op, **args, nodeId="node:scope:root:s_1").status == "error"
    assert _body(file) == loop


#: Each way a body makes a node named `s`, once, with what the file has above it.
MADE = "Sized(size=2)"
HELPERS = """def helped(size):
    made = Sized(size=size)
    return made


def two():
    return Sized(size=1), Sized(size=2)


def factory(size):
    return lambda: Sized(size=size)


"""
CHILD = """@workflow(inputs={"A": str}, outputs={"B": str})
def child(size: int = 1):
    c = A()
    connect("A", c.In)
    connect(c.Out, "B")


"""
FORMS: dict[str, str] = {
    "a-call": f"    s = {MADE}\n",
    "on-many-lines": "    s = Sized(\n        size=2,\n    )\n",
    "with-a-type": f"    s: Sized = {MADE}\n",
    "two-names": f"    s = u = {MADE}\n",
    "the-second-name": f"    u = s = {MADE}\n    u = A()\n",
    "one-of-two": f"    s, u = {MADE}, A()\n",
    "two-on-a-line": f"    u = A(); s = {MADE}\n",
    "one-or-another": f"    s = {MADE} if fast else A()\n",
    "a-name-in-an-expression": f"    if (s := {MADE}) is not None:\n        u = A()\n",
    "a-name-of-a-loop": f"    for s in [{MADE}]:\n        pass\n",
    "out-of-a-list": f"    row = [{MADE}]\n    s = row[0]\n",
    "the-name-it-has-now": f"    u = {MADE}\n    s = u\n    u = A()\n",
    "in-an-if": f"    if fast:\n        s = {MADE}\n",
    "in-an-else": f"    if not fast:\n        u = A()\n    else:\n        s = {MADE}\n",
    "in-a-for": f"    for i in range(1):\n        s = {MADE}\n",
    "in-a-for-of-turns": f"    for i in range(n):\n        s = {MADE}\n",
    "in-a-with": f"    with __import__('io').StringIO():\n        s = {MADE}\n",
    "in-a-try": f"    try:\n        s = {MADE}\n    finally:\n        u = A()\n",
    "in-a-while": f"    while True:\n        s = {MADE}\n        break\n",
    **{f"on-the-line-of-{row}": body.replace("b", "s") for row, (body, _) in ON_ONE_LINE.items()},
}
OF_A_HELPER: dict[str, str] = {
    "a-helper": "    s = helped(2)\n",
    "a-helper-in-an-if": "    if fast:\n        s = helped(2)\n",
    "a-helper-in-a-for": "    for i in range(n):\n        s = helped(2)\n",
    "a-helper-of-two": "    u, s = two()\n",
    "a-helper-of-two-in-an-if": "    if fast:\n        u, s = two()\n",
    "a-factory": "    s = factory(2)()\n",
    "a-helper-in-the-body": (
        "    def inner(size):\n        return Sized(size=size)\n\n"
        "    if fast:\n        s = inner(2)\n"
    ),
    "a-workflow": "    s = child(size=2)\n",
    "a-workflow-in-an-if": "    if fast:\n        s = child(size=2)\n",
}
#: Of these the name is another line's than the one that made the node: the name
#: alone takes that line out, and leaves the node.
HANDED_ON = ("out-of-a-list", "the-name-it-has-now")


@pytest.mark.parametrize(
    ("form", "where"),
    [(form, "here") for form in FORMS]
    + [(form, at) for form in OF_A_HELPER for at in ("here", "elsewhere")],
)
def test_what_a_name_alone_can_do_the_line_and_the_part_do_too(
    file: Path, form: str, where: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An edit that the name alone made was refused for good where the request
    said the line too: of a helper's node, whose own line is in the helper
    (``meta.source``), and of one of two that a line makes. Where the helper is
    in another file, the workflow is under a decorator too, which hides nothing."""
    classes, _, flow = HEAD.partition("@workflow")
    flow, above = f"@workflow{flow}", HELPERS + CHILD
    if where == "elsewhere":
        (file.parent / "helpers_of_it.py").write_text(classes + above, encoding="utf-8")
        monkeypatch.syspath_prepend(str(file.parent))
        monkeypatch.delitem(sys.modules, "helpers_of_it", raising=False)
        above = "from helpers_of_it import child, factory, helped, two\n\n\n"
        classes = classes.replace("class Sized", "class Own") + "from helpers_of_it import Sized\n"
        above, flow = f"{above}{WRAPPER.strip()}\n\n\n", f"@note\n{flow}"
    text = classes + above + flow + {**FORMS, **OF_A_HELPER}[form]
    file.write_text(text, encoding="utf-8")
    node = next(node for node in _graph(file)["nodes"] if node["label"] == "s")
    drawn = {"nodeId": node["id"]}
    if node["scope"] != "scope:root":
        drawn["nodeScope"] = node["scope"]
    at = [node["location"]]
    if node["meta"]["source"] != at[0]:
        at.append(node["meta"]["source"])

    for op, (args, _after) in OF_A_NODE.items():
        args = {**args, "scope": "scope:root"} if op == "moveNode" else args
        answers = []
        for said in ({}, drawn, *({**drawn, "nodeSource": source} for source in at)):
            file.write_text(text, encoding="utf-8")
            reply = _ask(file, op, **args, **said)
            left = file.read_text(encoding="utf-8")
            answers.append((reply.status, left, reply.message, _said(reply)))
        if reply.status == "ok":
            assert answers[-1] == answers[2]  # and the same is said, by either line
        by_name, *others = answers
        for status, left, words, _warnings in others:
            assert left == text or status == "ok"
            if form in HANDED_ON and op in ("deleteNode", "moveNode"):
                continue
            if by_name[0] == "ok":
                assert (status, left) == by_name[:2], (op, words)
            else:
                assert status == "error" or form == "with-a-type", (op, words)


#: Two nodes of one drawing, deleted one after the other: their names and parts,
#: and what the second is made in when the first is gone.
TWO_GONE = {
    "in-one-part": (
        "    if fast:\n        a = A()\n        b = B()\n        connect(a.Out, b.In)\n",
        ("a", "block:1.then"),
        ("b", "block:1.then"),
        "    if fast:\n        pass\n",
    ),
    "one-name-in-two-arms": (
        "    if fast:\n        a = A()\n    else:\n        a = B()\n    connect('Text', a.In)\n",
        ("a", "block:1.then"),
        ("a", "block:1.else"),
        "    if fast:\n        pass\n    else:\n        pass\n",
    ),
    "in-a-block-and-in-none": (
        "    a = A()\n    if fast:\n        a = B()\n",
        ("a", "block:1.then"),
        ("a", None),
        "    if fast:\n        pass\n",
    ),
}


@pytest.mark.parametrize("turned", [False, True], ids=["in-order", "the-last-first"])
@pytest.mark.parametrize("row", TWO_GONE)
def test_two_nodes_deleted_one_after_the_other_both_go(file: Path, row: str, turned: bool) -> None:
    """The second has no line: the one of its drawing is of the older text."""
    body, one, other, after = TWO_GONE[row]
    file.write_text(HEAD + body, encoding="utf-8")
    for name, part in (other, one) if turned else (one, other):
        said = {"nodeId": f"node:scope:root:{name}", **({"nodeScope": part} if part else {})}
        reply = _ask(file, "deleteNode", name=name, **said)
        assert reply.status == "ok", reply.message
    assert _body(file) == after
    _graph(file)


SPARE = """

@config(env={})
@task
class Spare:
    class Ports:
        In = Port[str](direction="in")
        More = Port[str](direction="in")

    def action(self, x: str, y: str) -> None:
        return None
"""

#: A request of each op that writes, which the body below takes.
REQUESTS: dict[str, dict[str, Any]] = {
    "createNode": {"type": "B", "name": "new"},
    "createPort": {"direction": "input", "portName": "More", "portType": "str"},
    "createTaskType": {"kind": "task", "name": "New"},
    "createWorkflowType": {"name": "other"},
    "connect": {"from_port": {"type": "workflow", "name": "Spare"}, "to_port": _port("c", "In")},
    "deleteNode": {"name": "a"},
    "deleteEdge": {"from_port": _port("a", "Out"), "to_port": _port("b", "In")},
    "deletePort": {"direction": "input", "portName": "Spare"},
    "updateNodeParameter": {"entity": "c", "parameterName": "size", "newValue": "4"},
    "updateDefinitionAnnotation": {
        "entityType": "A",
        "annotationName": "task",
        "annotationText": "@task",
    },
    "mergeDefinitionAnnotationArgs": {
        "entityType": "A",
        "annotationName": "task",
        "argUpdates": {},
    },
    "removeDefinitionAnnotation": {"entityType": "Spare", "annotationName": "config"},
    "updateDefinitionParameter": {
        "entityType": "Sized",
        "parameterName": "size",
        "parameterText": "size: float",
    },
    "createEntityPort": {
        "entityType": "A",
        "portDirection": "input",
        "portName": "More",
        "portType": "str",
    },
    "deleteEntityPort": {"entityType": "Spare", "portDirection": "input", "portName": "In"},
    "reorderEntityPorts": {"entityType": "A", "order": ["Out", "In"]},
    "renameNode": {"old": "a", "new": "first"},
    "renamePort": {"entity": "B", "portDirection": "input", "portName": "In", "newValue": "Into"},
    "updatePortType": {
        "entity": "B",
        "portDirection": "input",
        "portName": "In",
        "newValue": "object",
    },
    "moveNode": {"name": "a"},
    "createScope": {"kind": "if", "title": "fast"},
    "updateScope": {"scope": "block:1", "title": "not fast"},
    "editScope": {"scope": "block:1", "edit": "add-else"},
}


OF_A_CLASS = {op for op, args in REQUESTS.items() if {"entityType", "kind", "entity"} & {*args}}
OF_A_CLASS = (OF_A_CLASS | {"createWorkflowType"}) - {"createScope", "updateNodeParameter"}


@pytest.mark.parametrize("op", _MUTATION_OPS)
def test_every_op_takes_what_an_editor_says_of_a_node(tmp_path: Path, op: str) -> None:
    """An editor sends the three fields with every edit of a node, and an op
    that has no use for them answers as it does without them."""
    body = CHAIN + "    c = Sized(size=1)\n    if fast:\n        pass\n"
    head = HEAD.replace('{"Text": str}', '{"Text": str, "Spare": str}')
    body += SPARE
    answers = []
    for folder in ("with", "without"):
        file = tmp_path / folder / "flow.py"
        file.parent.mkdir()
        file.write_text(head + body, encoding="utf-8")
        line = FIRST + (6 if op == "updateNodeParameter" else 1)
        fields = {
            "nodeId": f"node:scope:root:{'c' if op == 'updateNodeParameter' else 'a'}",
            "nodeScope": None,
            "nodeSource": {"file": str(file), "line": line},
        }
        args = {**REQUESTS[op], **(fields if folder == "with" else {})}
        if op not in OF_A_CLASS:
            args["workflow"] = "flow"
        reply = _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": args})
        answers.append((reply.status, reply.message, file.read_text(encoding="utf-8")))
    assert answers[0][:2] == answers[1][:2] == ("ok", "ok")
    # Without them `moveNode` writes its node anew, wherever that stands.
    assert answers[0][2] == answers[1][2] or op == "moveNode"


@pytest.mark.parametrize("op", [*_MUTATION_OPS, "checkConnection"])
def test_every_op_is_held_to_the_text_it_was_asked_on(tmp_path: Path, op: str) -> None:
    """With the word of an older text it is refused and nothing is written; with
    that of the file it is made, and its answer has the word of the file after
    it, from which the next edit goes on."""
    head = HEAD.replace('{"Text": str}', '{"Text": str, "Spare": str}')
    text = head + CHAIN + "    c = Sized(size=1)\n    if fast:\n        pass\n" + SPARE
    file = tmp_path / "flow.py"
    file.write_text(text, encoding="utf-8")
    args = dict(REQUESTS["connect" if op == "checkConnection" else op])
    if op not in OF_A_CLASS:
        args["workflow"] = "flow"

    def ask(of: str) -> Any:
        said = {**args, "expectedRevision": revision_of(of)}
        return _handle_request({"file": str(file), "op": f"wfpy.{op}", "args": said})

    stale = ask(text + "\n")
    assert (stale.status, stale.diagnostic["code"]) == ("error", "concurrent_source_modification")
    assert stale.message == (
        "The file has changed since this diagram was drawn. "
        "Wait for the new drawing, then try again."
    )
    assert stale.revision == revision_of(text)
    assert file.read_text(encoding="utf-8") == text

    reply = ask(text)
    after = file.read_text(encoding="utf-8")
    assert (reply.status, reply.revision) == ("ok", revision_of(after)), reply.message
    assert op != "checkConnection" or after == text


# ── editScope: the parts of an `if` ───────────────────────────────────


def _edges_of_a_run(file: Path, given: str) -> list[str]:
    """`_edges` of the file with other default arguments (`n: int = 1`)."""
    name = given.partition(":")[0]
    text = file.read_text(encoding="utf-8")
    old = next(one for one in ("n: int = 3", "fast: bool = True") if one.startswith(name + ":"))
    other = file.with_name("other_arguments.py")
    other.write_text(text.replace(old, given), encoding="utf-8")
    return _edges(other)


SLOW_RUN = "fast: bool = False"
OF_A = "    if fast:\n        a = A()\n        connect('Text', a.In)\n"
#: The body, the edit, the body it leaves, the answer, and the connections of a
#: run without `fast` before and after it.
PARTS: dict[str, tuple[str, dict[str, str], str, dict[str, Any], tuple[list[str], list[str]]]] = {
    "an-else": (
        OF_A + "        # the end of it\n\n    # below\n    b = B()\n",
        {"scope": "block:1", "edit": "add-else"},
        OF_A + "        # the end of it\n    else:\n        pass\n\n    # below\n    b = B()\n",
        {"scope": "block:1.else"},
        ([], []),
    ),
    "an-elif-above-the-else": (
        OF_A
        + "    # two\n    elif n > 9:  # many\n        pass\n\n"
        + "    # the rest\n    else:\n        connect('Text', 'Result')\n",
        {"scope": "block:1", "edit": "add-elif", "title": "n > 1"},
        OF_A
        + "    # two\n    elif n > 9:  # many\n        pass\n    elif n > 1:\n        pass\n\n"
        + "    # the rest\n    else:\n        connect('Text', 'Result')\n",
        {"scope": "block:1.elif2"},
        (["Text->Result"], []),
    ),
    "an-elif-where-there-is-no-else": (
        OF_A,
        {"scope": "block:1", "edit": "add-elif", "title": "n > 1"},
        OF_A + "    elif n > 1:\n        pass\n",
        {"scope": "block:1.elif1"},
        ([], []),
    ),
    "an-else-in-a-body-of-another-indent": (
        "    for i in range(1):\n      if fast:\n         a = A()\n      # end\n",
        {"scope": "block:2", "edit": "add-else"},
        "    for i in range(1):\n      if fast:\n         a = A()\n"
        "      else:\n         pass\n      # end\n",
        {"scope": "block:2.else"},
        ([], []),
    ),
    "an-else-of-an-if-on-one-line": (
        "    if fast: a = A()\n    b = B()\n",
        {"scope": "block:1", "edit": "add-else"},
        "    if fast: a = A()\n    else:\n        pass\n    b = B()\n",
        {"scope": "block:1.else"},
        ([], []),
    ),
    "an-elif-of-an-if-on-one-line": (
        "    if fast: a = A()\n    else: connect('Text', 'Result')\n",
        {"scope": "block:1", "edit": "add-elif", "title": "n > 1"},
        "    if fast: a = A()\n    elif n > 1:\n        pass\n"
        "    else: connect('Text', 'Result')\n",
        {"scope": "block:1.elif1"},
        (["Text->Result"], []),
    ),
    "an-elif-gone": (
        OF_A
        + "    # two or more\n    elif n > 1:  # many\n        b = B()\n        # its end\n\n"
        + "    # the rest\n    else:\n        connect('Text', 'Result')\n    # below\n",
        {"scope": "block:1.elif1", "edit": "delete-part"},
        OF_A + "\n    # the rest\n    else:\n        connect('Text', 'Result')\n    # below\n",
        {},
        ([], ["Text->Result"]),
    ),
    "an-else-gone-with-the-blocks-in-it": (
        OF_A
        + "    else:\n        for i in range(1):\n            connect('Text', 'Result')\n"
        + "    # below\n    for k in range(n):\n        b = B()\n",
        {"scope": "block:1.else", "edit": "delete-part"},
        OF_A + "    # below\n    for k in range(n):\n        b = B()\n",
        {"renamedScopes": {"block:3": "block:2"}},
        (["Text->Result"], []),
    ),
    "the-else-of-a-for-gone": (
        "    for i in range(n):\n        a = A()\n        if fast:\n            break\n"
        "    else:\n        connect('Text', 'Result')\n",
        {"scope": "block:1.else", "edit": "delete-part"},
        "    for i in range(n):\n        a = A()\n        if fast:\n            break\n",
        {},
        (["Text->Result"], []),
    ),
    "a-connection-below-to-a-node-of-the-part": (
        "    c = B()\n" + OF_A + "    else:\n        b = B()\n    if not fast:\n"
        "        connect(b.Out, c.In)\n    connect('Text', 'Result')\n",
        {"scope": "block:1.else", "edit": "delete-part"},
        "    c = B()\n" + OF_A + "    if not fast:\n        pass\n    connect('Text', 'Result')\n",
        {},
        (["Text->Result", "b.Out->c.In"], ["Text->Result"]),
    ),
    "an-elif-whose-runs-go-to-an-else-that-makes-the-node": (
        "    if fast:\n        z = A()\n    elif n > 1:\n        z = B()\n    else:\n"
        "        z = Sized(size=n)\n        connect('Text', z.In)\n    connect(z.Out, 'Result')\n",
        {"scope": "block:1.elif1", "edit": "delete-part"},
        "    if fast:\n        z = A()\n    else:\n"
        "        z = Sized(size=n)\n        connect('Text', z.In)\n    connect(z.Out, 'Result')\n",
        {},
        (["z.Out->Result"], ["Text->z.In", "z.Out->Result"]),
    ),
}


@pytest.mark.parametrize("row", PARTS)
def test_a_part_of_an_if_is_written_or_taken_out(file: Path, row: str) -> None:
    """The answer says the id of a part only where the edit made one: an editor
    gives that id a new place in the diagram."""
    body, args, after, answer, (before, now) = PARTS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    assert _edges_of_a_run(file, SLOW_RUN) == before
    fast = _edges(file)
    reply = _ask(file, "editScope", **args)
    assert (reply.status, _said(reply), _body(file)) == ("ok", [], after), reply.message
    assert (reply.diagnostic or {}) == answer
    assert _edges_of_a_run(file, SLOW_RUN) == now
    assert _edges(file) == fast
    if "scope" in answer:
        assert _frames(file)[answer["scope"]] == []


OF_THREE = """\
    for i in range(1):
        if n > 8:
            a = A()
        elif n > 5:
            if fast:
                b = A()
        elif n > 2:
            for k in range(n):
                c = A()
            else:
                d = B()
        else:
            if fast:
                e = B()
    if fast:
        f = A()
    else:
        g = A()
"""


SIXTH = {f"block:6{part}": f"block:5{part}" for part in ("", ".then", ".else")}
#: The part, the edit, the part it made, the frames that go, the new ids.
NEW_IDS: dict[str, tuple[str, str, str | None, set[str], dict[str, str]]] = {
    "the-first-elif-gone": (
        "block:2.elif1",
        "delete-part",
        None,
        {"block:2.elif1", "block:3", "block:3.then"},
        {
            "block:2.elif2": "block:2.elif1",
            "block:4": "block:3",
            "block:4.else": "block:3.else",
            "block:5": "block:4",
            "block:5.then": "block:4.then",
            **SIXTH,
        },
    ),
    "the-else-gone": (
        "block:2.else",
        "delete-part",
        None,
        {"block:2.else", "block:5", "block:5.then"},
        SIXTH,
    ),
    "the-else-of-a-for-gone": ("block:4.else", "delete-part", None, {"block:4.else"}, {}),
    "one-more-elif": ("block:2", "add-elif", "block:2.elif3", set(), {}),
    "an-else": ("block:5", "add-else", "block:5.else", set(), {}),
}


@pytest.mark.parametrize("row", NEW_IDS)
def test_an_edit_of_the_parts_says_every_id_that_changed(file: Path, row: str) -> None:
    """`scope` is the part the edit made: one that has the number of a deleted
    part now is a renamed one alone."""
    scope, edit, made, gone, renamed = NEW_IDS[row]
    file.write_text(HEAD + OF_THREE, encoding="utf-8")

    def lines() -> dict[str, str]:
        """The first line of each frame, by its id."""
        text = file.read_text(encoding="utf-8").splitlines()
        _root, *frames = _graph(file)["subgraphs"]
        return {frame["id"]: text[frame["source"]["line"] - 1] for frame in frames}

    before = lines()
    title = {"title": "n > 1"} if edit == "add-elif" else {}
    reply = _ask(file, "editScope", scope=scope, edit=edit, **title)
    assert (reply.status, _said(reply)) == ("ok", []), reply.message
    assert (reply.diagnostic or {}) == {
        **({"scope": made} if made else {}),
        **({"renamedScopes": renamed} if renamed else {}),
    }
    kept = {renamed.get(one, one): line for one, line in before.items() if one not in gone}
    assert {one: line for one, line in lines().items() if one != made} == kept


Z_OR = "    if fast:\n        z = A()\n"
STILL = "still uses 'z', and some runs do not make it now. In those, that line fails."
DELETE_ELSE = {"scope": "block:1.else", "edit": "delete-part"}
ADD_ELIF = {"scope": "block:1", "edit": "add-elif", "title": "n > 1"}
#: An edit after which a run without `fast` does not build, and did before.
NOW_MISSING: dict[str, tuple[str, dict[str, str], str]] = {
    "an-elif-above-an-else-that-makes-it": (
        Z_OR + "    else:\n        z = B()\n" + BELOW,
        ADD_ELIF,
        f"Line 7 {STILL}",
    ),
    "an-elif-above-an-else-that-ends-the-body": (
        Z_OR + "    else:\n        return\n" + BELOW,
        ADD_ELIF,
        f"Line 7 {STILL}",
    ),
    "the-else-gone": (
        Z_OR + "    else:\n        z = B()\n" + BELOW,
        DELETE_ELSE,
        f"Line 3 {STILL}",
    ),
    "the-else-that-ended-the-body-gone": (
        Z_OR + "    else:\n        return\n" + BELOW,
        DELETE_ELSE,
        f"Line 3 {STILL}",
    ),
    "an-elif-gone-above-an-else-without-it": (
        Z_OR + "    elif n > 1:\n        z = B()\n    else:\n        b = B()\n" + BELOW,
        {"scope": "block:1.elif1", "edit": "delete-part"},
        f"Line 5 {STILL}",
    ),
    "a-list-the-else-filled": (
        "    made = []\n    if fast:\n        made.append(A())\n    else:\n"
        "        made.append(B())\n    connect(made[0].Out, 'Result')\n",
        DELETE_ELSE,
        "Line 4 uses 'made', and the deleted part changed it. Check that line.",
    ),
    "a-list-the-else-makes-longer": (
        "    made = []\n    if fast:\n        made += [A()]\n    else:\n"
        "        made += [B()]\n    connect(made[0].Out, 'Result')\n",
        DELETE_ELSE,
        "Line 4 uses 'made', and the deleted part changed it. Check that line.",
    ),
    "a-list-the-else-fills": (
        "    made = []\n    if fast:\n        made.append(A())\n    else:\n"
        "        made.append(B())\n    connect(made[0].Out, 'Result')\n",
        ADD_ELIF,
        "Line 8 uses 'made', which the 'else' changes and the new 'elif' does not. Check that "
        "line.",
    ),
}


@pytest.mark.parametrize("row", NOW_MISSING)
def test_a_part_that_runs_no_longer_take_says_the_line_they_fail_at(file: Path, row: str) -> None:
    body, args, words = NOW_MISSING[row]
    file.write_text(HEAD + body, encoding="utf-8")
    _edges_of_a_run(file, SLOW_RUN)
    reply = _ask(file, "editScope", **args)
    assert (reply.status, _said(reply)) == ("ok", [words]), reply.message
    assert [one["code"] for one in reply.diagnostic["warnings"]] == ["node_not_sure"]
    _graph(file)
    with pytest.raises((UnboundLocalError, IndexError)):
        _edges_of_a_run(file, SLOW_RUN)


@pytest.mark.parametrize(
    ("body", "args"),
    [
        (Z_OR + "    else:\n        b = B()\n" + BELOW, ADD_ELIF),
        (Z_OR + "    else:\n        b = B()\n" + BELOW, DELETE_ELSE),
        (Z_OR + BELOW, {**ADD_ELIF, "edit": "add-else"}),
        ("    z = B()\n" + Z_OR + "    else:\n        z = A()\n" + BELOW, DELETE_ELSE),
    ],
    ids=["an-elif", "no-else", "an-else", "one-made-above"],
)
def test_nothing_is_said_of_runs_that_find_what_they_found(
    file: Path, body: str, args: dict[str, str]
) -> None:
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "editScope", **args)
    assert (reply.status, _said(reply)) == ("ok", []), reply.message


AGAIN = "Draw the workflow again, then try again."
FOR_ALONE = "    for i in range(n):\n        a = A()\n"
WITH_ELSE = OF_A + "    else:\n        b = B()\n"
#: The body, the edit, and the code and the words of its refusal.
NO_PART_EDIT: dict[str, tuple[str, dict[str, str], str, str]] = {
    "a-line-still-uses-a-value-of-it": (
        OF_A + "    else:\n        size = 2\n    b = Sized(size=size)\n",
        DELETE_ELSE,
        "node_in_use",
        "Not deleted: line 6 still uses 'size' ('b = Sized(size=size)'). Change that line in the "
        "file, then try again.",
    ),
    "a-function-uses-a-node-of-it": (
        WITH_ELSE + "\n    def wire():\n        connect(b.Out, 'Result')\n\n    wire()\n",
        DELETE_ELSE,
        "node_in_use",
        "Not deleted: line 10 calls wire(), which uses 'b'. Change that function in the file, then "
        "try again.",
    ),
    "a-condition-gives-a-name-used-below": (
        OF_A + "    elif (m := n) > 1:\n        pass\n    elif n:\n        b = Sized(size=m)\n",
        {"scope": "block:1.elif1", "edit": "delete-part"},
        "node_in_use",
        "Not deleted: line 7 still uses 'm' ('b = Sized(size=m)'). Change that line in the file, "
        "then try again.",
    ),
    "then": (
        WITH_ELSE,
        {"scope": "block:1.then", "edit": "delete-part"},
        "scope_edit_not_offered",
        "'then' cannot be deleted: an 'if' needs it. Take the 'if' out in the file.",
    ),
    "a-second-else": (
        WITH_ELSE,
        {"scope": "block:1", "edit": "add-else"},
        "scope_edit_not_offered",
        f"This 'if' has an 'else' already. {AGAIN}",
    ),
    "an-else-for-a-for": (
        FOR_ALONE,
        {"scope": "block:1", "edit": "add-else"},
        "scope_edit_not_offered",
        f"That cannot be done to this block now. {AGAIN}",
    ),
    "a-whole-block": (
        WITH_ELSE,
        {"scope": "block:1", "edit": "delete-part"},
        "scope_edit_not_offered",
        f"That cannot be done to this block now. {AGAIN}",
    ),
    "a-name-made-below": (
        OF_A + "    later = 2\n",
        {"scope": "block:1", "edit": "add-elif", "title": "later > 1"},
        "name_not_bound",
        "'later' is made only at line 4, below where the condition uses it. Move it up, or use "
        "another name.",
    ),
    "a-name-made-in-the-if": (
        OF_A + "        inside = 2\n",
        {"scope": "block:1", "edit": "add-elif", "title": "inside > 1"},
        "name_not_bound",
        "'inside' is made only at line 4, below where the condition uses it. Move it up, or use "
        "another name.",
    ),
}


@pytest.mark.parametrize("row", NO_PART_EDIT)
def test_an_edit_of_a_part_is_refused_in_words(file: Path, row: str) -> None:
    body, args, code, words = NO_PART_EDIT[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "editScope", **args)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert reply.diagnostic["code"] == code
    assert _body(file) == body


@pytest.mark.parametrize("row", [row for row, (kind, *_) in NO_BLOCK.items() if kind == "if"])
def test_the_condition_of_an_elif_is_held_to_the_rules_of_a_new_if(file: Path, row: str) -> None:
    _kind, title, words = NO_BLOCK[row]
    body = CHAIN + "    if fast:\n        pass\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "editScope", scope="block:1", edit="add-elif", title=title)
    assert (reply.status, _in_body(reply.message)) == ("error", words)
    assert _body(file) == body


# ── names of two arms, and what an edit leaves in one ─────────────────

TWO = """    if fast:
        shorten = A()
        connect('Text', shorten.In)
        connect(shorten.Out, 'Result')
    else:
        praise = B()
        connect('Text', praise.In)
        connect(praise.Out, 'Result')
"""
TEXT = {"type": "workflow", "name": "Text"}
RESULT = {"type": "workflow", "name": "Result"}


@pytest.mark.parametrize(
    "body, names",
    [
        (TWO, ["praise", "shorten"]),
        (ARMS, ["model"]),
        (LOOP, ["stage"]),  # not `previous`, a port, nor `i`, a number
        (
            "    a = A()\n    b = a\n    while n:\n        x, y = A(), B()\n        break\n"
            "    try:\n        z = B()\n    finally:\n        k = n + 1\n",
            ["a", "b", "x", "y", "z"],
        ),
    ],
    ids=["two-arms", "one-name", "a-loop", "other-blocks"],
)
def test_the_names_of_the_nodes_of_every_block_are_listed(
    file: Path, body: str, names: list[str]
) -> None:
    """An editor offers a name that is none of them for a new node."""
    file.write_text(HEAD + body, encoding="utf-8")
    assert _ask(file, "listInstanceNames").diagnostic == {"names": names}


def test_a_name_of_another_arm_is_free_in_this_one(file: Path) -> None:
    """A line below the `if` reads the node of the arm that runs."""
    body = (
        "    if fast:\n        model = A()\n        connect('Text', model.In)\n"
        "    elif n > 5:\n        pass\n    else:\n        other = B()\n"
        "        connect('Text', other.In)\n    connect(model.Out, 'Result')\n"
    )
    file.write_text(HEAD + body.replace("if fast", "if not fast"), encoding="utf-8")
    made = _ask(file, "createNode", type="B", name="model", scope="block:1.elif1")
    assert (made.status, _said(made)) == ("ok", []), made.message
    renamed = _ask(file, "renameNode", old="other", new="model")
    assert (renamed.status, _said(renamed)) == ("ok", []), renamed.message
    after = body.replace("if fast", "if not fast").replace("other", "model")
    assert _body(file) == after.replace("        pass\n", "        model = B()\n")
    assert _edges(file) == ["Text->model.In", "model.Out->Result"]


TAKEN = {
    "in-the-same-arm": (TWO, "shorten", "block:1.then", 2),
    "in-the-body": (TWO, "shorten", None, 2),
    "above-the-if": ("    a = A()\n" + TWO, "a", "block:1.else", 1),
    "in-the-arm-that-holds-this-one": (
        "    if fast:\n        a = A()\n        if n:\n            pass\n",
        "a",
        "block:2.then",
        2,
    ),
    "in-the-loop-s-body": (
        "    for i in range(n):\n        a = A()\n        if i:\n            pass\n",
        "a",
        "block:2.then",
        2,
    ),
}


@pytest.mark.parametrize("row", TAKEN)
def test_any_other_name_that_is_taken_is_refused(file: Path, row: str) -> None:
    body, name, scope, line = TAKEN[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "createNode", type="B", name=name, **({"scope": scope} if scope else {}))
    words = f"'{name}' is already a name in this workflow (line {line}): choose another name"
    assert (_in_body(reply.message), _body(file)) == (words, body)


def test_a_node_is_not_given_a_name_that_one_of_its_arms_has(file: Path) -> None:
    body = "    if fast:\n        a = A()\n        b = B()\n    else:\n        b = A()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "renameNode", old="b", new="a")
    assert reply.diagnostic["code"] == "name_exists"
    assert _body(file) == body


def test_a_connection_goes_to_the_arm_that_has_none(file: Path) -> None:
    """One below the `if` would be the second in the arm that has it."""
    arm = "        connect(model.Out, 'Result')\n"
    body = f"    if fast:\n        model = A()\n{arm}    else:\n        model = B()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    ends = {"from_port": _port("model", "Out"), "to_port": RESULT}
    reply = _ask(file, "connect", **ends)
    assert (reply.status, _said(reply)) == ("ok", []), reply.message
    assert _body(file) == body + arm.replace("'", '"')
    again = _ask(file, "connect", **ends)
    assert again.diagnostic["code"] == "duplicate_connection"


BY_A_NAME = {
    "into-the-loop": (TEXT, _port("stage", "In"), 4),
    "between-two-turns": (_port("stage", "Out"), _port("stage_1", "In"), 4),
    "out-of-the-loop": (_port("stage_2", "Out"), RESULT, 6),
    "where-the-loop-makes-none": (TEXT, RESULT, 6),
}


@pytest.mark.parametrize("row", BY_A_NAME)
def test_a_connection_written_with_a_name_is_not_deleted(file: Path, row: str) -> None:
    source, target, line = BY_A_NAME[row]
    file.write_text(HEAD + LOOP, encoding="utf-8")
    reply = _ask(file, "deleteEdge", from_port=source, to_port=target)
    assert _in_body(reply.message) == (
        f"This connection is written with the name 'previous' (line {line}), so it cannot be "
        "deleted here. Change that line in the file."
    )
    assert reply.diagnostic == {
        "code": "connection_elsewhere",
        "name": "previous",
        "line": FIRST + line,
    }
    assert _body(file) == LOOP


def _second(first: str, other: str, lines: tuple[int, int], file: Path) -> str:
    """What a run says of two connections into `"Result"`."""
    at, and_at = (line + FIRST for line in lines)
    return (
        f'{other} cannot go into "Result": {first} is already connected to it. See lines {at} and '
        f"{and_at} of {file.name}. Only one connection can go into a port. Give the workflow an "
        'output for each, or put a node that merges them in front of "Result".'
    )


LAST = "    connect(model.Out, 'Result')\n"
ONE_MORE = {
    "a-node-moved-beside-another": (
        TWO,
        "moveNode",
        {"name": "shorten", "scope": "block:1.else", "nodeScope": "block:1.then"},
        ("praise.Out", "shorten.Out", (7, 9)),
    ),
    "a-node-moved-above-the-if": (
        TWO,
        "moveNode",
        {"name": "shorten", "nodeScope": "block:1.then"},
        ("shorten.Out", "praise.Out", (3, 9)),
    ),
    "a-node-that-a-line-below-reads": (
        "    if not fast:\n        model = A()\n    else:\n        b = B()\n"
        f"        connect(b.Out, 'Result')\n{LAST}",
        "createNode",
        {"type": "A", "name": "model", "scope": "block:1.else"},
        ("b.Out", "model.Out", (6, 7)),
    ),
}


@pytest.mark.parametrize("row", ONE_MORE)
def test_two_connections_into_one_port_of_an_arm_are_said(file: Path, row: str) -> None:
    """Every run of the arm is refused for them: the edit says what it says."""
    body, op, args, (first, other, lines) = ONE_MORE[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, **args)
    assert reply.status == "ok", reply.message
    (warning,) = reply.diagnostic["warnings"]
    words = _second(first, other, lines, file)
    assert warning == {"code": "second_producer", "message": words, "line": lines[1] + FIRST}
    arm_that_runs = file.read_text(encoding="utf-8").replace("fast: bool = True", "fast: bool = 0")
    file.write_text(arm_that_runs.replace("if not fast", "if fast"), encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        _graph(file)
    assert str(refused.value) == words


BY_TURNS = """\
    for k in range(n):
        if k > 0:
            y = B()
        else:
            z = A()
"""
TO_THEN = {"name": "z", "scope": "block:2.then", "nodeScope": "block:2.else"}
ONCE = "    for k in range(1):\n        z = A()\n        connect(z.Out, 'Result')\n"
#: An edit with which a run comes to one connection on two turns of a loop, or to
#: two of them: the port has two producers in the run with the default arguments.
ON_TWO_TURNS: dict[str, tuple[str, str, dict[str, Any]]] = {
    "a-node-moved-to-an-arm-of-more-turns": (
        BY_TURNS + "            connect(z.Out, 'Result')\n",
        "moveNode",
        TO_THEN,
    ),
    "a-loop-of-more-turns": (ONCE, "updateScope", {"scope": "block:1", "title": "k in range(n)"}),
    "the-same-pair": (
        "    b = B()\n    for k in range(1):\n        connect(b.Out, 'Result')\n",
        "updateScope",
        {"scope": "block:1", "title": "k in range(n)"},
    ),
    "two-arms-on-two-turns": (
        "    for k in range(2):\n        if k > 1:\n            a = A()\n"
        "            connect(a.Out, 'Result')\n        elif k < 1:\n            b = B()\n"
        "            connect(b.Out, 'Result')\n",
        "updateScope",
        {"scope": "block:2", "title": "k"},
    ),
    "a-node-deleted-of-a-loop": (
        "    c = A()\n    for k in range(n):\n        if k:\n            c = B()\n"
        "        connect('Text', c.In)\n",
        "deleteNode",
        {"name": "c", "nodeScope": "block:2.then"},
    ),
}


@pytest.mark.parametrize("row", ON_TWO_TURNS)
def test_an_edit_says_the_second_producer_of_another_turn(file: Path, row: str) -> None:
    body, op, args = ON_TWO_TURNS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    _graph(file)
    reply = _ask(file, op, **args)
    assert reply.status == "ok", reply.message
    (warning,) = reply.diagnostic["warnings"]
    with pytest.raises(ValueError) as refused:
        _graph(file)
    assert warning["message"] == str(refused.value)
    assert warning["code"] in ("second_producer", "duplicate_connection")


def test_a_move_in_a_loop_leaves_a_connection_below_it(file: Path) -> None:
    """It was carried into the loop, which gave the port a producer a turn."""
    below = "    connect(z.Out, 'Result')\n"
    file.write_text(HEAD + BY_TURNS + below, encoding="utf-8")
    reply = _ask(file, "moveNode", **TO_THEN)
    assert reply.status == "ok", reply.message
    assert _body(file).endswith(below)
    assert _edges(file) == ["z_1.Out->Result"]


THERE = {
    "in-the-same-arm": (
        "    if fast:\n        a = A()\n        b = B()\n        connect(a.Out, 'Result')\n",
        "a.Out",
        4,
    ),
    "in-the-body-above": ("    a = A()\n    connect(a.Out, 'Result')\n{arm}", "a.Out", 2),
    "in-the-body-below": ("    a = A()\n{arm}    connect(a.Out, 'Result')\n", "a.Out", 4),
    "in-a-part-around-it": (
        "    if fast:\n        a = A()\n        connect(a.Out, 'Result')\n"
        "        if n:\n            b = B()\n",
        "a.Out",
        3,
    ),
    "the-same-pair-in-the-arm": (
        "    if fast:\n        b = B()\n        connect(b.Out, 'Result')\n",
        "b.Out",
        3,
    ),
    "on-the-line-of-its-node": ("    b = B(); connect(b.Out, 'Result')\n", "b.Out", 1),
    "on-a-line-above-another-statement": (
        "    a = A()\n    connect(a.Out, 'Result'); b = B()\n",
        "a.Out",
        2,
    ),
}
#: The same, into a port of a node that the line of the connection makes.
ONE_LINE = {
    "the-same-pair": ("    b = B()\n    c = A(); connect(b.Out, c.In)\n", "duplicate_connection"),
    "another-producer": ("    b = B()\n    c = A(); connect('Text', c.In)\n", "second_producer"),
    "in-an-arm": (
        "    b = B()\n    if fast:\n        c = A(); connect(b.Out, c.In); n = 2\n",
        "duplicate_connection",
    ),
}


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", ONE_LINE)
def test_a_connection_beside_another_statement_is_there_too(file: Path, row: str, op: str) -> None:
    """The node made on its line was taken for another one than it joins."""
    body, code = ONE_LINE[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, from_port=_port("b", "Out"), to_port=_port("c", "In"))
    assert (reply.status, reply.diagnostic["code"]) == ("error", code), reply.message
    assert _body(file) == body


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("row", THERE)
def test_a_second_connection_that_every_run_has_is_refused(file: Path, row: str, op: str) -> None:
    """The one that is there runs whenever the new line does."""
    body, producer, line = THERE[row]
    body = body.format(arm="    if fast:\n        b = B()\n")
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, from_port=_port("b", "Out"), to_port=RESULT)
    at = FIRST + line
    details = {"source": "b.Out", "target": '"Result"', "line": at}
    if producer == "b.Out":
        code = "duplicate_connection"
        words = (
            f'b.Out is already connected to "Result". See line {at} of flow.py. Only one '
            "connection can join two ports."
        )
    else:
        code, details["producer"] = "second_producer", producer
        words = (
            f'b.Out cannot go into "Result": {producer} is already connected to it. See line {at} '
            "of flow.py. Only one connection can go into a port. Give the workflow an output for "
            'each, or put a node that merges them in front of "Result".'
        )
    assert (reply.status, reply.message) == ("error", words)
    assert reply.diagnostic == {"code": code, "details": details}
    assert _body(file) == body


ALONE = {
    "in-the-other-arm": (
        "    if fast:\n        a = A()\n        connect(a.Out, 'Result')\n"
        "    else:\n        b = B()\n",
        '        connect(b.Out, "Result")\n',
    ),
    "in-an-arm-that-ends-the-body": (
        "    if fast:\n        a = A()\n        connect(a.Out, 'Result')\n        return\n"
        "    b = B()\n",
        '    connect(b.Out, "Result")\n',
    ),
    "on-the-node-that-had-the-name-before": (
        "    b = A()\n    c = A()\n    connect(b.Out, c.In)\n    connect(c.Out, 'Result')\n"
        "    c = B()\n",
        "    connect(b.Out, c.In)\n",
    ),
    "on-the-node-that-had-the-name-before-on-one-line": (
        "    b = A()\n    c = A(); connect(b.Out, c.In); connect(c.Out, 'Result'); c = B()\n",
        "    connect(b.Out, c.In)\n",
    ),
}


@pytest.mark.parametrize("row", ALONE)
def test_two_connections_that_no_run_has_both_of_are_written(file: Path, row: str) -> None:
    body, line = ALONE[row]
    file.write_text(HEAD + body, encoding="utf-8")
    to = RESULT if "Result" in line else _port("c", "In")
    reply = _ask(file, "connect", from_port=_port("b", "Out"), to_port=to)
    assert (reply.status, _said(reply), _body(file)) == ("ok", [], body + line), reply.message


NODES = "    a = A()\n    b = B()\n    c = A()\n"
SOME_RUNS = {
    "the-same-pair-in-an-arm": (
        "{new}    if fast:\n        connect(b.Out, c.In)\n",
        (4, 6),
        ": those that build the 'if' at line 5",
    ),
    "a-second-producer-in-an-arm": (
        "{new}    if fast:\n        connect(a.Out, c.In)\n",
        (4, 6),
        ": those that build the 'if' at line 5",
    ),
    "in-an-elif": (
        "{new}    if not n:\n        pass\n    elif fast:\n        connect('Text', c.In)\n",
        (4, 8),
        ": those that build the 'elif' at line 7",
    ),
    "in-an-else": (
        "{new}    if not fast:\n        pass\n    else:\n        connect('Text', c.In)\n",
        (4, 8),
        ": those that build the 'else' at line 7",
    ),
    "in-a-for": (
        "{new}    for _ in range(fast):\n        connect(a.Out, c.In)\n",
        (4, 6),
        ": those that build the 'for' at line 5",
    ),
    # Which runs is more than the block: a `break` may part the two.
    "below-a-break-of-some-runs": (
        "{new}    for _ in range(1):\n        if not fast:\n            break\n"
        "        connect(a.Out, c.In)\n",
        (4, 8),
        "",
    ),
}


@pytest.mark.parametrize("row", SOME_RUNS)
def test_a_connection_that_some_runs_refuse_is_written_with_a_warning(file: Path, row: str) -> None:
    """Some run has both and some run has one alone: the edit says which."""
    body, (first, other), which = SOME_RUNS[row]
    file.write_text(HEAD + NODES + body.format(new=""), encoding="utf-8")
    ends = {"from_port": _port("b", "Out"), "to_port": _port("c", "In")}
    (checked,) = _ask(file, "checkConnection", **ends).diagnostic["warnings"]
    reply = _ask(file, "connect", **ends)
    assert reply.status == "ok", reply.message
    assert reply.diagnostic["warnings"] == [checked]
    assert _body(file) == NODES + body.format(new="    connect(b.Out, c.In)\n")
    with pytest.raises(ValueError) as refused:
        _graph(file)  # of a run with `fast`
    assert _in_body(checked.pop("message")) == f"Some runs are refused{which}. " + _in_body(
        str(refused.value)
    )
    code = "duplicate_connection" if row == "the-same-pair-in-an-arm" else "second_producer"
    assert checked == {"code": code, "line": FIRST + other}
    assert f"See lines {FIRST + first} and {FIRST + other} of" in str(refused.value)
    text = file.read_text(encoding="utf-8")
    file.write_text(text.replace("fast: bool = True", "fast: bool = False"), encoding="utf-8")
    assert _edges(file) == ["b.Out->c.In"]


def test_two_blocks_of_which_a_run_may_build_both_are_both_named(file: Path) -> None:
    body = "    s = A()\n    if fast:\n        connect('Text', s.In)\n    if n:\n        x = A()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_port=_port("x", "Out"), to_port=_port("s", "In"))
    (said,) = _said(reply)
    assert said.startswith(
        "Some runs are refused: those that build the 'if' at line 2 and the 'if' at line 4. x.Out "
    )


def test_a_name_that_some_runs_give_another_node_is_no_second_in_every_run(file: Path) -> None:
    """The line joins another node there, so it is written."""
    body = "    c = A()\n    connect('Text', c.In)\n    if fast:\n        c = B()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_port=TEXT, to_port=_port("c", "In"))
    assert (reply.status, _body(file)) == ("ok", body + '    connect("Text", c.In)\n')
    (said,) = _said(reply)
    assert said.startswith('Some runs are refused. "Text" is already connected to c.In. ')


@pytest.mark.parametrize("have", [(), (0,), (1,), (0, 2), (0, 1, 2)])
def test_a_connection_is_written_in_each_arm_that_lacks_it(file: Path, have: tuple[int]) -> None:
    """And once below the `if` where none has it."""
    heads = ("    if n > 5:\n", "    elif fast:\n", "    else:\n")
    line = '        connect(model.Out, "Result")\n'

    def body(those: tuple[int, ...]) -> str:
        return "".join(
            f"{head}        model = A()\n{line if arm in those else ''}"
            for arm, head in enumerate(heads)
        )

    file.write_text(HEAD + body(have), encoding="utf-8")
    reply = _ask(file, "connect", from_port=_port("model", "Out"), to_port=RESULT)
    if len(have) == len(heads):
        assert reply.diagnostic["code"] == "duplicate_connection"
        return
    after = body((0, 1, 2)) if have else body(()) + line[4:]
    assert (reply.status, _said(reply), _body(file)) == ("ok", [], after), reply.message
    assert _edges(file) == ["model.Out->Result"]


def test_an_edit_says_nothing_of_two_that_were_there(file: Path) -> None:
    both = TWO + "    else_ = B()\n    connect(else_.Out, 'Result')\n"
    file.write_text(HEAD + both, encoding="utf-8")
    reply = _ask(file, "createNode", type="A", name="new", scope="block:1.then")
    assert (reply.status, _said(reply)) == ("ok", []), reply.message


def test_an_editor_reads_that_the_blocks_can_be_edited() -> None:
    assert (features()["blockFrames"], features()["controlFlow"]) == (True, False)
