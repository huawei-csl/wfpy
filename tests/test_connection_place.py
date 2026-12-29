"""A new line that names a node is written where the node is sure to be made.

`connect` wrote its line after the last plain assignment of the body, or after
its last `connect()`. A node made below that place, or made another way
(`x: Make = Make()`, `with open_one() as x`), was named above the line that
makes it: the answer was `ok`, and the workflow failed with an
UnboundLocalError when it was next built. The ops that move a node, wrap one or
read one in a condition had the same gap.

Each row here builds the edited file: one that parses is not one that runs.
"""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import export_graph_json
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """from contextlib import nullcontext, suppress

import wfpy
from wfpy import Port, connect, if_, loop, task, workflow


@task
class Make:
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        return "a"


@task
class Take:
    class Ports:
        In = Port[str](direction="in")

    def action(self, x: str) -> None:
        return None


@task
class Sized:
    size: int

    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        return "a"


def pair():
    return Make(), Make()


YES = True


@workflow(inputs={"Go": bool, "Items": list}, outputs={})
def flow() -> None:
    b = Take()
"""


def _actor(name: str, port: str) -> dict[str, str]:
    return {"type": "actor", "actor": name, "port": port}


#: The two forms of `connect`: by expressions, and by ports as Dialogram asks.
FORMS: dict[str, dict[str, Any]] = {
    "by-expression": {"from_expr": "x.Out", "to_expr": "b.In"},
    "by-port": {"from_port": _actor("x", "Out"), "to_port": _actor("b", "In")},
}

LINE = "    connect(x.Out, b.In)\n"


@pytest.fixture
def file(tmp_path: Path) -> Path:
    return tmp_path / "flow.py"


def _ask(file: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _edges(file: Path) -> list[tuple[str, str]]:
    """The connections of the workflow, built as a run builds it, each end as
    `node.port`."""
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]

    def said(port: str) -> str:
        return ".".join(port.split(":")[-2:])

    return sorted((said(edge["from"]), said(edge["to"])) for edge in graph["edges"])


#: What binds `x`, below `b = Take()`; the line goes right below it.
MADE = {
    "plain": "    x = Make()\n",
    "annotated": "    x: Make = Make()\n",
    "in-a-list": "    [x := Make()]\n",
    "in-a-call": "    print(x := Make())\n",
    "tuple": "    x, z = Make(), Make()\n",
    "tuple-of-a-helper": "    x, z = pair()\n",
    "starred": "    x, *rest = pair()\n",
    "chained": "    z = x = Make()\n",
    "with-as": "    with nullcontext(Make()) as x:\n        pass\n",
    "inside-a-with": "    with nullcontext():\n        x = Make()\n",
    "a-loop-s-target": "    for x in [Make()]:\n        pass\n",
    "the-target-of-any-loop": "    for _, x in enumerate(pair()):\n        pass\n",
    "both-branches": "    if YES:\n        x = Make()\n    else:\n        x = Make()\n",
    "every-case": (
        "    match YES:\n        case True:\n            x = Make()\n"
        "        case _:\n            x = Make()\n"
    ),
    "a-try-that-raises-on": (
        "    try:\n        x = Make()\n    except ValueError:\n        raise\n"
    ),
    "a-try-with-finally": "    try:\n        x = Make()\n    finally:\n        pass\n",
    "an-if-that-leaves": "    if not YES:\n        return\n    x: Make = Make()\n",
    "an-if-s-then": '    cond = if_("Go")\n    with cond.then:\n        x = Make()\n',
    "a-loop-s-body": '    each = loop("Items")\n    with each:\n        x = Make()\n',
    "below-a-connection": "    a = Make()\n    connect(a.Out, b.In)\n    x = Make()\n",
    "made-again": "    x = Make()\n    x: Make = Make()\n",
    "read-below-its-block": "    for _ in range(1):\n        x = Make()\n    print(x)\n",
    "counted": "    x = Make()\n    n: int = 1\n    n += 1\n",
}

#: The rows whose line does not go below all of the body: what stands below it.
BELOW = {"counted": "    n: int = 1\n    n += 1\n"}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", MADE)
def test_a_connection_is_written_below_what_makes_its_node(
    file: Path, made: str, form: str
) -> None:
    file.write_text(HEAD + MADE[made], encoding="utf-8")
    before = _edges(file)

    assert _ask(file, "checkConnection", **FORMS[form]).status == "ok"
    reply = _ask(file, "connect", **FORMS[form])

    assert (reply.status, reply.message) == ("ok", reply.message)
    below = BELOW.get(made, "")
    top = MADE[made][: len(MADE[made]) - len(below)]
    assert file.read_text(encoding="utf-8") == HEAD + top + LINE + below
    assert len(_edges(file)) == len(before) + 1
    assert ("x.Out", "b.In") in _edges(file) or made == "chained"


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("below", ["    y = 1\n", "    n: int = 1\n", ""])
def test_a_name_the_file_deletes_is_connected_above_that_line(
    file: Path, below: str, form: str
) -> None:
    file.write_text(HEAD + "    x = Make()\n    del x\n" + below, encoding="utf-8")
    assert _ask(file, "connect", **FORMS[form]).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + "    x = Make()\n" + LINE + (
        "    del x\n" + below
    )
    assert len(_edges(file)) == 1


@pytest.mark.parametrize("form", FORMS)
def test_a_name_the_file_reads_below_its_block_is_sure_there(file: Path, form: str) -> None:
    """The file already fails where the loop makes no `x`: one more line that
    reads it changes nothing of that."""
    body = "    c = Take()\n    for _ in range(1):\n        x = Make()\n    connect(x.Out, c.In)\n"
    file.write_text(HEAD + body, encoding="utf-8")
    assert _ask(file, "connect", **FORMS[form]).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + body + LINE
    assert _edges(file) == [("x.Out", "b.In"), ("x.Out", "c.In")]


#: What may make `x` and may not: the block the refusal names, its line in the
#: body (1 is `b = Take()`), and why.
IN_DOUBT = {
    "if": ("    if YES:\n        x = Make()\n", "if", 2, "may not run"),
    "if-and-a-line-below": ("    if YES:\n        x = Make()\n    y = 1\n", "if", 2, "may not run"),
    "for": ("    for _ in range(1):\n        x = Make()\n", "for", 2, "may not run"),
    "while": (
        "    n: int = 0\n    while n < 1:\n        x = Make()\n        n += 1\n",
        "while",
        3,
        "may not run",
    ),
    "try": (
        "    try:\n        x = Make()\n    except ValueError:\n        pass\n",
        "try",
        2,
        "may not run to its end",
    ),
    "match": (
        "    match YES:\n        case True:\n            x = Make()\n",
        "match",
        2,
        "may not run",
    ),
    "suppress": (
        "    with suppress(ValueError):\n        x = Make()\n",
        "with",
        2,
        "may not run to its end",
    ),
    "if-inside-a-with": (
        "    with nullcontext():\n        if YES:\n            x = Make()\n",
        "if",
        3,
        "may not run",
    ),
}


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", IN_DOUBT)
def test_a_node_a_block_may_not_make_is_refused_in_words(
    file: Path, made: str, form: str, op: str
) -> None:
    body, kind, down, runs = IN_DOUBT[made]
    file.write_text(HEAD + body, encoding="utf-8")
    line = HEAD.count("\n") + down - 1

    reply = _ask(file, op, **FORMS[form])

    assert reply.status == "error"
    assert reply.message == (
        f"'x' cannot be connected here. The code makes 'x' inside the '{kind}' block at line "
        f"{line}, which {runs}. Write `connect(x.Out, b.In)` in the file, inside that block and "
        "below 'x'."
    )
    assert reply.diagnostic["code"] == "node_not_sure"
    assert file.read_text(encoding="utf-8") == HEAD + body


def test_what_the_refusal_says_to_do_works(file: Path) -> None:
    body = "    if YES:\n        x = Make()\n        connect(x.Out, b.In)\n"
    file.write_text(HEAD + body, encoding="utf-8")
    assert _edges(file) == [("x.Out", "b.In")]


@pytest.mark.parametrize("form", FORMS)
def test_a_line_below_a_return_is_refused(file: Path, form: str) -> None:
    file.write_text(HEAD + "    return None\n    x = Make()\n", encoding="utf-8")
    reply = _ask(file, "connect", **FORMS[form])
    assert reply.message == (
        "'x' cannot be connected here. It would go below a 'return' or a 'raise', and nothing "
        "there runs. Write `connect(x.Out, b.In)` in the file, above that line."
    )


@pytest.mark.parametrize("value", ["5", '"a"', "[Make()]", "(1, 2)", "1 + 2"])
@pytest.mark.parametrize("form", FORMS)
def test_a_name_of_a_value_is_no_node_in_either_form(file: Path, value: str, form: str) -> None:
    file.write_text(HEAD + f"    x = {value}\n", encoding="utf-8")
    assert _ask(file, "connect", **FORMS[form]).message == "unknown node: x"


THEN = {"scope_control": "cond", "scope_branch": "then"}


@pytest.mark.parametrize("made", ["c = Take()", "c: Take = Take()"])
def test_a_connection_in_a_scope_goes_below_its_node_there(file: Path, made: str) -> None:
    body = f'    x = Make()\n    cond = if_("Go")\n    with cond.then:\n        {made}\n'
    file.write_text(HEAD + body, encoding="utf-8")
    assert _ask(file, "connect", from_expr="x.Out", to_expr="c.In", **THEN).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + body + "        connect(x.Out, c.In)\n"
    assert _edges(file) == [("x.Out", "c.In")]


def test_a_node_made_below_the_scope_is_connected_below_it(file: Path) -> None:
    body = '    cond = if_("Go")\n    with cond.then:\n        c = Take()\n    x = Make()\n'
    file.write_text(HEAD + body, encoding="utf-8")
    assert _ask(file, "connect", from_expr="x.Out", to_expr="c.In", **THEN).status == "ok"
    assert file.read_text(encoding="utf-8") == HEAD + body + "    connect(x.Out, c.In)\n"
    assert _edges(file) == [("x.Out", "c.In")]


JOINED = "    x = Make()\n    connect(x.Out, b.In)\n"
IF = '    cond = if_("Go")\n    with cond.then:\n        pass\n'

#: The other ops that put a line which names a node, each on a body they broke.
OTHERS: dict[str, tuple[str, str, dict[str, Any], list[tuple[str, str]]]] = {
    "wrapInIf": (
        JOINED,
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    "wrapInIf-both-ends": (
        JOINED,
        "wrapInIf",
        {"node_names": ["x", "b"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    "wrapInIf-before-a-return": (
        JOINED + "    return None\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    "wrapInLoop": (
        JOINED,
        "wrapInLoop",
        {"node_names": ["x"], "iterable_expr": '"Items"'},
        [("x.Out", "b.In")],
    ),
    "moveNode-the-source": (
        JOINED + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        [("x.Out", "b.In")],
    ),
    "moveNode-the-target": (
        JOINED + IF,
        "moveNode",
        {"name": "b", "target_control": "cond", "target_scope": "then"},
        [("x.Out", "b.In")],
    ),
    "wrapInIf-a-name-given-in-a-tuple-too": (
        "    x = Make()\n    x, z = pair()\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [],
    ),
    "createIf": (
        "    x: Make = Make()\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        [],
    ),
    "createLoop": (
        "    x: Make = Make()\n",
        "createLoop",
        {"name": "c", "iterable_expr": "x.Out"},
        [],
    ),
}


@pytest.mark.parametrize("row", OTHERS)
def test_the_other_ops_leave_a_file_that_builds(file: Path, row: str) -> None:
    body, op, args, edges = OTHERS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, **args)
    assert (reply.status, reply.message) == ("ok", reply.message)
    assert _edges(file) == edges
    ast.parse(file.read_text(encoding="utf-8"))


#: The same ops where no line would be sure: the refusal's words.
REFUSED: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "wrapInIf": (
        "    x = Make()\n    y = x\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        "'x' was not put in an if. `y = x` at line {2} uses 'x', and 'x' would then be made "
        "below it. Make this change in the file, and put that line below it.",
    ),
    "wrapInLoop-over-itself": (
        "    x = Make()\n",
        "wrapInLoop",
        {"node_names": ["x"], "iterable_expr": "x.Out"},
        "'x' was not put in a loop. What the loop iterates over uses 'x', which would be inside "
        "it.",
    ),
    "wrapInIf-on-a-doubt": (
        "    x = Make()\n    if YES:\n        y = Make()\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": "y.Out"},
        "'x' was not put in an if. The code makes 'y' inside the 'if' block at line {2}, which "
        "may not run. Write the block in the file, inside that block and below 'y'.",
    ),
    "moveNode": (
        "    x = Make()\n    y = x\n" + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        "'x' was not moved. `y = x` uses 'x', and 'x' would then be made below it. "
        "Make this change in the file, and put that line below it.",
    ),
    "moveNode-above-what-it-reads": (
        IF + "    n = 1\n    x = Sized(size=n)\n",
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        "'x' was not moved. The code makes 'n', below where this goes. "
        "Move 'n' up in the file, then try again.",
    ),
    "createIf": (
        "    if YES:\n        x = Make()\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        "'c' was not added. The code makes 'x' inside the 'if' block at line {1}, which may not "
        "run. Write `c = wfpy.if_(x.Out)` in the file, inside that block and below 'x'.",
    ),
    "createIf-of-no-name": (
        "",
        "createIf",
        {"name": "c", "condition_expr": "nobody.Out"},
        "the condition reads 'nobody', which nothing in workflow 'flow' binds: "
        "define or import it first",
    ),
    "createLoop": (
        "    if YES:\n        x = Make()\n",
        "createLoop",
        {"name": "c", "iterable_expr": "x.Out"},
        "'c' was not added. The code makes 'x' inside the 'if' block at line {1}, which may not "
        "run. Write `c = wfpy.loop(x.Out)` in the file, inside that block and below 'x'.",
    ),
    "createNode": (
        "    if YES:\n        n = 1\n    y = 1\n",
        "createNode",
        {"type": "Sized", "name": "c", "expressions": {"size": "n"}},
        "'c' was not added. The code makes 'n' inside the 'if' block at line {1}, which may not "
        "run. Write `c = Sized(...)` in the file, inside that block and below 'n'.",
    ),
}


@pytest.mark.parametrize("row", REFUSED)
def test_the_other_ops_write_nothing_where_no_line_is_sure(file: Path, row: str) -> None:
    body, op, args, words = REFUSED[row]
    file.write_text(HEAD + body, encoding="utf-8")
    first = HEAD.count("\n")
    reply = _ask(file, op, **args)
    assert reply.status == "error"
    assert reply.message == words.replace("{1}", str(first + 1)).replace("{2}", str(first + 2))
    assert file.read_text(encoding="utf-8") == HEAD + body


#: A body whose nodes are named every way there is, and some not at all.
MIXED = """    a = Make()
    left, right = pair()
    made = [Make(), Take()]
    item = made[1]
    again = item
    for each in [Take()]:
        pass
    takers = [Take() for _ in range(2)]
    if YES:
        inner = Take()
    cond = if_("Go")
    with cond.then:
        then_take: Take = Take()
    with cond.else_:
        else_make = Make()
    connect(a.Out, b.In)
"""


def _ports(file: Path) -> list[tuple[str, str]]:
    """Each port of the drawing (the runtime's graph), and one for the names
    only the code has and for one that is nowhere."""
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]
    drawn = [
        (node["id"].split(":")[-1], port["name"])
        for node in graph["nodes"]
        for port in node["ports"]
        if port["name"] in ("In", "Out")
    ]
    # The two of the comprehension, numbered below the body's other three.
    names = {name for name, _port in drawn}
    assert {"take_3", "take_4", "left", "right", "each", "inner"} <= names
    return [*drawn, ("item", "In"), ("again", "In"), ("nobody", "In"), ("nobody", "Out")]


@pytest.mark.parametrize("form", ["by-expression", "by-port"])
def test_the_dry_run_answers_as_connect_does_for_every_pair(file: Path, form: str) -> None:
    text = HEAD + MIXED
    file.write_text(text, encoding="utf-8")
    ports = _ports(file)
    told: dict[str, set[str]] = {"ok": set(), "error": set()}
    outs = [port for port in ports if port[1] == "Out"]
    ins = [port for port in ports if port[1] == "In"]
    # Every output to every input, and some the wrong way round.
    pairs = [(a, b) for a in outs for b in ins]
    for source, target in [*pairs, *((b, a) for a, b in pairs[::3])]:
        ends: dict[str, Any] = (
            {"from_expr": ".".join(source), "to_expr": ".".join(target)}
            if form == "by-expression"
            else {"from_port": _actor(*source), "to_port": _actor(*target)}
        )
        check = _ask(file, "checkConnection", **ends)
        assert file.read_text(encoding="utf-8") == text
        done = _ask(file, "connect", **ends)
        assert check.status == done.status, (source, target, check.message, done.message)
        if done.status == "error":
            assert (check.message, check.diagnostic) == (done.message, done.diagnostic)
        else:
            assert check.diagnostic["code"] == "connection_ok"
            ast.parse(file.read_text(encoding="utf-8"))
            file.write_text(text, encoding="utf-8")
        told[done.status] |= {source[0], target[0]}
    assert {"left", "right", "item", "again", "each"} <= told["ok"]
    assert {"take_3", "take_4", "inner", "nobody"} & told["ok"] == set()
    assert {"take_3", "take_4", "inner", "nobody"} <= told["error"]


@pytest.mark.parametrize("name", ["left", "right", "item", "again", "each", "then_take"])
def test_a_node_the_code_names_any_way_is_connected_and_builds(file: Path, name: str) -> None:
    file.write_text(HEAD + MIXED, encoding="utf-8")
    before = len(_edges(file))
    ends = (
        {"from_port": _actor("a", "Out"), "to_port": _actor(name, "In")}
        if name not in ("left", "right")
        else {"from_port": _actor(name, "Out"), "to_port": _actor("item", "In")}
    )
    assert _ask(file, "connect", **ends).status == "ok"
    assert len(_edges(file)) == before + 1


#: A node the drawing has and no line names: the call the refusal's example
#: gives a name, and the name it gives.
UNNAMED = {
    "a-comprehension": ("    takers = [Make() for _ in range(2)]\n", "make_1", "make_1 = Make()"),
    "its-first": ("    takers = [Make() for _ in range(2)]\n", "make", "make = Make()"),
    "with-arguments": (
        "    many = [Sized(size=n) for n in range(2)]\n",
        "sized_1",
        "sized_1 = Sized(...)",
    ),
    "in-a-connect": ("    connect(Make().Out, b.In)\n", "make", "make = Make()"),
    "in-a-helper": ("    nodes = [*pair()]\n", "make_1", "make_1 = Make()"),
    "a-name-given-twice": ("    x = Make()\n    x = Make()\n", "make", "make = Make()"),
    "a-workflow": ("    kids = [child() for _ in range(2)]\n", "child", "child_node = child()"),
}

CHILD = """

@workflow(inputs={}, outputs={})
def child() -> None:
    t = Make()
"""


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("form", ["by-expression", "by-port"])
@pytest.mark.parametrize("row", UNNAMED)
def test_a_node_the_code_never_names_is_refused_in_words(
    file: Path, row: str, form: str, op: str
) -> None:
    body, name, example = UNNAMED[row]
    text = HEAD + body + "    d = Take()\n" + CHILD
    file.write_text(text, encoding="utf-8")
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]
    assert name in [node["id"].split(":")[-1] for node in graph["nodes"]]

    ends: dict[str, Any] = (
        {"from_expr": f"{name}.Out", "to_expr": "d.In"}
        if form == "by-expression"
        else {"from_port": _actor(name, "Out"), "to_port": _actor("d", "In")}
    )
    reply = _ask(file, op, **ends)

    assert reply.status == "error"
    assert reply.message == (
        f"'{name}' cannot be connected here. The code gives this node no name of its own. "
        f"Give it one, for example `{example}`, then draw the connection again."
    )
    assert reply.diagnostic == {"code": "parse_error", "details": {"endpoint": f"{name}.Out"}}
    assert file.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("name", ["maek", "make", "make_1", "take_1", "len"])
def test_a_name_that_is_nowhere_keeps_the_short_words(file: Path, name: str) -> None:
    """`make` too: every `Make()` of this body is given a name."""
    file.write_text(HEAD + '    a = Make()\n    size = len("a")\n', encoding="utf-8")
    ends = {"from_port": _actor(name, "Out"), "to_port": _actor("b", "In")}
    assert _ask(file, "connect", **ends).message == f"unknown node: {name}"
