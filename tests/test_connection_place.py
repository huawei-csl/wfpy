"""A new line that names a node is written where the node is there to name.

`connect` wrote its line after the last plain assignment of the body, or after
its last `connect()`. A node made below that place, or made another way
(`x: Make = Make()`, `with open_one() as x`), was named above the line that
makes it: the answer was `ok`, and the workflow failed with an
UnboundLocalError when it was next built. The ops that move a node, wrap one or
read one in a condition had the same gap.

An editor draws the runtime's graph, so a node made inside an `if` that ran is
in the drawing: an edge to it is written below that block, and the reply warns
that the line fails where the block does not run. Refused are a name that is
nowhere, and a line no run could reach with both nodes made.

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

HEAD = """import sys
from contextlib import nullcontext, suppress

import wfpy
from wfpy import Port, connect, if_, loop, task, workflow


@task
class Make:
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError  # planned, never run


@task
class Take:
    class Ports:
        In = Port[str](direction="in")

    def action(self, x: str) -> None:
        return None


@task
class Mid:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def action(self, x: str) -> str:
        return x


@task
class Sized:
    size: int

    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError  # planned, never run


def pair():
    return Make(), Make()


class quiet:
    suppress = nullcontext  # stops no exception


YES = True
NO = False
Items = ["a"]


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


def _graph(file: Path) -> dict[str, Any]:
    """The graph of the workflow, built as a run builds it."""
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph: dict[str, Any] = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))
    return dict(graph["graph"])


def _warned(reply: Any) -> list[str]:
    """What the reply says beside the edit of its line's place, each of one
    code. What it says of a port is `test_ports_of_nodes_in_blocks.py`'s."""
    said = (reply.diagnostic or {}).get("warnings", [])
    said = [warning for warning in said if warning["code"] != "port_not_read"]
    assert {warning["code"] for warning in said} <= {"node_not_sure"}
    return [warning["message"] for warning in said]


def _line(text: str, of: str) -> int:
    """The number of the first line of `text` that is `of`."""
    return text.splitlines().index(of) + 1


def _edges(file: Path) -> list[tuple[str, str]]:
    """The connections of the workflow, each end as `node.port`."""
    graph = _graph(file)

    def said(port: str) -> str:
        return ".".join(port.split(":")[-2:])

    return sorted((said(edge["from"]), said(edge["to"])) for edge in graph["edges"])


#: A line that uses the name of a node again, and puts no node in it.
USED_AGAIN = {
    "for-range": "    for x in range(2):\n        pass\n",
    "for-a-list": "    for x in ['a']:\n        pass\n",
    "for-enumerate": "    for i, x in enumerate('ab'):\n        pass\n",
    "for-its-number": "    for x, i in enumerate([Make()]):\n        pass\n",
    "for-zip": "    for i, x in zip([Make()], ['a']):\n        pass\n",
    "for-a-sorted-list": "    for x in sorted(['a', 'b']):\n        pass\n",
    "for-a-comprehension": "    for x in [n + 1 for n in [1]]:\n        pass\n",
    "with": "    with nullcontext(3) as x:\n        pass\n",
    "with-nothing": "    with nullcontext() as x:\n        pass\n",
    "import": "    import os as x\n",
    "from-import": "    from os import path as x\n",
    "def": "    def x():\n        pass\n",
    "class": "    class x:\n        pass\n",
    "case": "    match 3:\n        case x:\n            pass\n",
    "case-inside": "    match [3]:\n        case [x]:\n            pass\n",
    "handler": ("    try:\n        int('a')\n    except ValueError as x:\n        pass\n"),
    "handler-that-leaves-a-loop": (
        "    while True:\n        try:\n            int('a')\n        except ValueError as x:\n"
        "            break\n"
    ),
    "walrus": "    print(x := 3)\n",
    "value": "    x = 3\n",
    "values": "    x, y = 1, 2\n",
    "sum": "    x = y + 1\n",
    "library": "    x = sys.getrecursionlimit()\n",
    "in-an-if": "    if YES:\n        x = 3\n",
    "in-a-loop": "    for _ in range(2):\n        x = 3\n",
    "after-a-node-of-the-block-s": "    if YES:\n        x = Make()\n        x = 3\n",
    "after-one-it-deletes": "    if YES:\n        x = Make()\n        del x\n",
    "in-a-try": "    try:\n        x = 3\n    except ValueError:\n        pass\n",
}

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
    "below-a-connection": (
        "    a = Make()\n    c = Take()\n    connect(a.Out, c.In)\n    x = Make()\n"
    ),
    "made-again": "    x = Make()\n    x: Make = Make()\n",
    "read-below-its-block": "    if YES:\n        x = Make()\n    print(x)\n",
    "while-true-that-breaks": "    while True:\n        x = Make()\n        break\n",
    "while-1-that-breaks": "    while 1:\n        x = Make()\n        break\n",
    "a-while-true-that-breaks-once-it-is-made": (
        "    while True:\n        if YES:\n            x = Make()\n            break\n"
    ),
    "a-with-that-stops-a-raise": (
        "    calm = suppress\n    with calm(ValueError):\n        x = Make()\n"
        "        raise ValueError\n"
    ),
    "bound-by-a-helper": (
        "    if NO:\n        x = None\n\n    def make():\n        nonlocal x\n"
        "        x = Make()\n\n    make()\n    y = 1\n"
    ),
    "a-finally-behind-a-break": (
        "    while True:\n        try:\n            break\n"
        "        finally:\n            x = Make()\n"
    ),
    "a-for-s-else": "    for _ in Items:\n        pass\n    else:\n        x = Make()\n",
    "a-while-s-else": "    while NO:\n        pass\n    else:\n        x = Make()\n",
    "a-for-that-goes": "    for _ in range(1):\n        x = Make()\n",
    "if-true": "    if True:\n        x = Make()\n",
    "else-of-if-false": "    if False:\n        pass\n    else:\n        x = Make()\n",
    "a-case-that-takes-all": ("    match YES:\n        case True | _:\n            x = Make()\n"),
    "made-again-below-another-use": ("    x = Make()\n    x = [Make()].pop()\n    x = Make()\n"),
    "a-with-that-gives-another-node": (
        "    x = Make()\n    with nullcontext(Make()) as x:\n        pass\n"
    ),
    "a-case-of-what-is-written": "    match 1:\n        case 1:\n            x = Make()\n",
    "the-second-case-of-what-is-written": (
        "    match 'b':\n        case 'a':\n            pass\n        case 'b' | 'c':\n"
        "            x = Make()\n"
    ),
    "a-case-for-true-and-one-for-false": (
        "    match YES:\n        case True:\n            x = Make()\n"
        "        case False:\n            x = Make()\n"
    ),
    "a-case-in-brackets": "    match YES:\n        case (_):\n            x = Make()\n",
    "the-other-branch-exits": "    if YES:\n        x = Make()\n    else:\n        sys.exit()\n",
    "the-other-branch-raises": (
        "    if YES:\n        x = Make()\n    else:\n        assert False\n"
    ),
    "a-handler-that-exits": (
        "    try:\n        x = Make()\n    except ValueError:\n        raise SystemExit from None\n"
    ),
    "a-try-s-finally": "    try:\n        pass\n    finally:\n        x = Make()\n",
    "a-function-named-suppress": "    with quiet.suppress():\n        x = Make()\n",
    "a-capture": "    match Make():\n        case x:\n            pass\n",
    "a-capture-of-a-class": (
        "    match Make():\n        case object() as x:\n            pass\n        case _:\n"
        "            raise ValueError\n"
    ),
    "a-walrus-in-a-comprehension": "    [(x := Make()) for _ in [1]]\n",
    "an-item": "    made = [Make()]\n    x = made[0]\n",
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

    check = _ask(file, "checkConnection", **FORMS[form])
    reply = _ask(file, "connect", **FORMS[form])

    assert (check.status, reply.status, reply.message) == ("ok", "ok", reply.message)
    assert (_warned(check), _warned(reply)) == ([], [])
    below = BELOW.get(made, "")
    top = MADE[made][: len(MADE[made]) - len(below)]
    assert file.read_text(encoding="utf-8") == HEAD + top + LINE + below
    assert len(_edges(file)) == len(before) + 1
    assert ("x.Out", "b.In") in _edges(file) or made == "chained"


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("below", ["    y = 1\n", "    n: int = 1\n", ""])
@pytest.mark.parametrize(
    "deleted",
    [
        "    del x\n",
        "    while True:\n        if YES:\n            break\n        del x\n",
    ],
    ids=["del", "on-a-second-turn"],
)
def test_a_name_the_file_deletes_is_connected_above_that_line(
    file: Path, deleted: str, below: str, form: str
) -> None:
    file.write_text(HEAD + "    x = Make()\n" + deleted + below, encoding="utf-8")
    reply = _ask(file, "connect", **FORMS[form])
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8") == HEAD + "    x = Make()\n" + LINE + deleted + below
    assert len(_edges(file)) == 1


FAILS = "If that block does not run, this line fails."
STOPS = "If that block stops before it, this line fails."

#: What may make `x` and may not: what it is made in, the line named (of the
#: body), what the warning says of it, and whether the block ran here.
IN_DOUBT: dict[str, tuple[str, str, str, bool]] = {
    "if": (
        "    if YES:\n        x = Make()\n",
        "    if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "if-that-does-not-run": (
        "    if NO:\n        x = Make()\n",
        "    if NO:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        False,
    ),
    "if-and-a-line-below": (
        "    if YES:\n        x = Make()\n    y = 1\n",
        "    if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "none-then-if": (
        "    x = None\n    if YES:\n        x = Make()\n",
        "    if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "a-loop-that-goes-on-once-it-is-made": (
        "    for _ in range(1):\n        if YES:\n            x = Make()\n            continue\n",
        "        if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "a-try-that-ends-in-a-raise": (
        "    try:\n        x = Make()\n        raise ValueError\n    except ValueError:\n"
        "        pass\n",
        "    try:",
        f"'x' is made inside a 'try' block (line %d). {STOPS}",
        True,
    ),
    "a-finally-on-the-way-out": (
        "    try:\n        try:\n            return int('a')\n        finally:\n"
        "            x = Make()\n    except ValueError:\n        pass\n",
        "    try:",
        f"'x' is made inside a 'try' block (line %d). {STOPS}",
        True,
    ),
    "deleted-in-a-try-that-raises": (
        "    x = Make()\n    try:\n        del x\n        int('1')\n        x = Make()\n"
        "    except ValueError:\n        pass\n",
        "    try:",
        "'x' may be gone below the 'try' block (line %d). "
        "If that block deletes it or gives it another value, this line fails.",
        True,
    ),
    # Not above the block, where `x` is the first node, which the drawing does
    # not call `x`.
    "made-then-made-again-in-an-if": (
        "    x = Make()\n    x = None\n    if YES:\n        x = Make()\n",
        "    if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "elif": (
        "    if NO:\n        pass\n    elif YES:\n        x = Make()\n",
        "    elif YES:",
        f"'x' is made inside an 'elif' block (line %d). {FAILS}",
        True,
    ),
    "else": (
        "    if NO:\n        pass\n    else:\n        x = Make()\n",
        "    else:",
        f"'x' is made inside an 'else' block (line %d). {FAILS}",
        True,
    ),
    "if-in-an-elif": (
        "    if NO:\n        pass\n    elif YES:\n        if YES:\n            x = Make()\n",
        "    elif YES:",
        f"'x' is made inside an 'elif' block (line %d). {FAILS}",
        True,
    ),
    "for": (
        "    for _ in Items:\n        x = Make()\n",
        "    for _ in Items:",
        f"'x' is made inside a 'for' block (line %d). {FAILS}",
        True,
    ),
    "a-loop-s-target": (
        "    for x in list(pair()):\n        pass\n",
        "    for x in list(pair()):",
        "'x' is made by a 'for' loop (line %d). If that loop goes over nothing, this line fails.",
        True,
    ),
    "a-loop-that-breaks-first": (
        "    for _ in range(2):\n        if YES:\n            break\n        x = Make()\n",
        "    for _ in range(2):",
        f"'x' is made inside a 'for' block (line %d). {STOPS}",
        False,
    ),
    "while": (
        "    n: int = 0\n    while n < 1:\n        x = Make()\n        n += 1\n",
        "    while n < 1:",
        f"'x' is made inside a 'while' block (line %d). {FAILS}",
        True,
    ),
    "try": (
        "    try:\n        x = Make()\n    except ValueError:\n        pass\n",
        "    try:",
        f"'x' is made inside a 'try' block (line %d). {STOPS}",
        True,
    ),
    "except": (
        "    try:\n        raise ValueError\n    except ValueError:\n        x = Make()\n"
        "    except TypeError:\n        pass\n",
        "    except ValueError:",
        f"'x' is made inside an 'except' block (line %d). {FAILS}",
        True,
    ),
    "case": (
        "    match YES:\n        case True:\n            x = Make()\n",
        "        case True:",
        f"'x' is made inside a 'case' block (line %d). {FAILS}",
        True,
    ),
    "a-guarded-case-that-takes-all": (
        "    match YES:\n        case _ if YES:\n            x = Make()\n",
        "        case _ if YES:",
        f"'x' is made inside a 'case' block (line %d). {FAILS}",
        True,
    ),
    "suppress": (
        "    with suppress(ValueError):\n        x = Make()\n",
        "    with suppress(ValueError):",
        f"'x' is made inside a 'with' block (line %d). {STOPS}",
        True,
    ),
    "if-inside-a-with": (
        "    with nullcontext():\n        if YES:\n            x = Make()\n",
        "        if YES:",
        f"'x' is made inside an 'if' block (line %d). {FAILS}",
        True,
    ),
    "two-of-three-branches": (
        "    if YES:\n        x = Make()\n    elif NO:\n        x = Make()\n",
        "    if YES:",
        "'x' may be missing below the 'if' block (line %d). "
        "Where that block does not make it, this line fails.",
        True,
    ),
    "two-blocks": (
        "    if YES:\n        x = Make()\n    for _ in Items:\n        x = Make()\n",
        "    for _ in Items:",
        "'x' is made only in blocks that may not run. The last is at line %d. "
        "If none of them runs, this line fails.",
        True,
    ),
    "behind-an-and": (
        "    print(YES and (x := Make()))\n",
        "    print(YES and (x := Make()))",
        "'x' is made in a part of line %d that may not run. If it does not run, this line fails.",
        True,
    ),
    "taken-away": (
        "    with nullcontext():\n        x = Make()\n        if NO:\n            del x\n",
        "        if NO:",
        "'x' may be gone below the 'if' block (line %d). "
        "If that block deletes it or gives it another value, this line fails.",
        True,
    ),
    "deleted-in-a-try": (
        "    try:\n        x = Make()\n        del x\n        x = Make()\n    except ValueError:\n"
        "        pass\n",
        "    try:",
        "'x' may be missing below the 'try' block (line %d). "
        "Where that block does not make it, this line fails.",
        True,
    ),
    "a-try-that-deletes-it": (
        "    x = None\n    try:\n        x = Make()\n        if NO:\n            del x\n"
        "    except ValueError:\n        pass\n",
        "    try:",
        f"'x' is made inside a 'try' block (line %d). {STOPS}",
        True,
    ),
    "the-name-of-a-handler": (
        "    try:\n        x = Make()\n    except ValueError as x:\n        pass\n",
        "    try:",
        f"'x' is made inside a 'try' block (line %d). {STOPS}",
        True,
    ),
}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", IN_DOUBT)
def test_a_node_a_block_may_not_make_is_connected_below_it_with_a_warning(
    file: Path, made: str, form: str
) -> None:
    body, block, words, ran = IN_DOUBT[made]
    text = HEAD + body
    file.write_text(text, encoding="utf-8")
    line = len(HEAD.splitlines()) + _line(body, block)

    check = _ask(file, "checkConnection", **FORMS[form])
    assert file.read_text(encoding="utf-8") == text
    reply = _ask(file, "connect", **FORMS[form])

    assert (check.status, reply.status) == ("ok", "ok"), reply.message
    assert _warned(reply) == [f"Connected, but {words % line}"]
    assert _warned(check) == [f"Can be connected, but {words % line}"]
    assert reply.diagnostic["warnings"][0]["line"] == line
    assert file.read_text(encoding="utf-8") == text + LINE
    if ran:
        assert ("x.Out", "b.In") in _edges(file)
    else:
        with pytest.raises(UnboundLocalError):
            _edges(file)


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("used", USED_AGAIN)
def test_a_node_whose_name_a_value_takes_is_connected_above_it(
    file: Path, used: str, form: str
) -> None:
    body = "    x = Make()\n    y = 0\n"
    file.write_text(HEAD + body + USED_AGAIN[used], encoding="utf-8")
    reply = _ask(file, "connect", **FORMS[form])
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8").startswith(HEAD + body + LINE)
    assert _edges(file) == [("make.Out", "b.In")]


@pytest.mark.parametrize("used", ["for-range", "with", "import", "def", "case", "in-an-if"])
def test_the_other_end_and_a_condition_follow_the_same_rule(file: Path, used: str) -> None:
    text = HEAD + "    x = Make()\n    y = 0\n" + USED_AGAIN[used]
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, "createIf", name="c", condition_expr="x.Out")
    assert (reply.status, _warned(reply)) == ("ok", [])
    _graph(file)

    other = HEAD + "    a = Make()\n    x = Take()\n    y = 0\n" + USED_AGAIN[used]
    file.write_text(other, encoding="utf-8")
    ends = {"from_port": _actor("a", "Out"), "to_port": _actor("x", "In")}
    reply = _ask(file, "connect", **ends)
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert _edges(file) == [("a.Out", "take_1.In")]


@pytest.mark.parametrize(
    ("used", "words", "ends"),
    [
        ("    for x in made:\n        pass\n", "the 'for' block (line {1})", True),
        ("    for x in names:\n        pass\n", "the 'for' block (line {1})", False),
        ("    with given() as x:\n        pass\n", "the 'with' block (line {1})", True),
        (
            "    match made[0]:\n        case x:\n            pass\n",
            "the 'match' block (line {1})",
            True,
        ),
        ("    x = made[0]\n", "line {1}", True),
        ("    x = max(made, key=id)\n", "line {1}", True),
        ("    if YES:\n        x = names[0]\n", "line {2}", False),
    ],
    ids=["for-nodes", "for-names", "with", "case", "an-item", "a-library-s", "an-item-in-an-if"],
)
def test_a_line_that_may_take_the_name_from_its_node_is_said(
    file: Path, used: str, words: str, ends: bool
) -> None:
    """What `made` holds is not read: the last node of the name is meant, and
    the reply says that there may be none."""
    above = (
        "    made, names = [Make()], ['a']\n"
        "    given = lambda: nullcontext(made[0])\n    x = Make()\n"
    )
    text = HEAD + above + used
    file.write_text(text, encoding="utf-8")
    first = len((HEAD + above).splitlines())
    reply = _ask(file, "connect", **FORMS["by-port"])
    said = words.replace("{1}", str(first + 1)).replace("{2}", str(first + 2))
    assert (reply.status, _warned(reply)) == (
        "ok",
        [f"Connected, but {said} uses 'x' again. If it puts no node in 'x', this line fails."],
    )
    assert file.read_text(encoding="utf-8") == text + LINE
    if ends:
        assert _edges(file) == [("x.Out", "b.In")]
    else:
        with pytest.raises(AttributeError):
            _edges(file)


def test_the_next_turn_of_a_line_is_the_same_line(file: Path) -> None:
    body = "    made = [Make()]\n    for _ in range(2):\n        x = made[0]\n"
    file.write_text(HEAD + body, encoding="utf-8")
    assert _warned(_ask(file, "connect", **FORMS["by-port"])) == []
    assert _edges(file) == [("x.Out", "b.In")]


def test_a_loop_that_makes_its_node_each_turn_uses_no_name_again(file: Path) -> None:
    body = "    made = [Make()]\n    for _ in range(2):\n        for x in made:\n            pass\n"
    file.write_text(HEAD + body, encoding="utf-8")
    line = len(HEAD.splitlines()) + 3
    assert _warned(_ask(file, "connect", **FORMS["by-port"])) == [
        f"Connected, but 'x' is made by a 'for' loop (line {line}). "
        "If that loop goes over nothing, this line fails."
    ]


def test_an_item_is_read_below_the_lines_that_fill_its_list(file: Path) -> None:
    body = "    made = []\n    for _ in range(2):\n        made.append(Make())\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_expr="made[1].Out", to_expr="b.In")
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8") == (HEAD + body + "    connect(made[1].Out, b.In)\n")
    assert _edges(file) == [("make_1.Out", "b.In")]


@pytest.mark.parametrize("used", [name for name in USED_AGAIN if name != "walrus"])
def test_a_node_a_block_may_not_make_is_connected_above_the_next_use(file: Path, used: str) -> None:
    body = "    if YES:\n        x = Make()\n    y = 0\n"
    file.write_text(HEAD + body + USED_AGAIN[used], encoding="utf-8")
    line = len(HEAD.splitlines()) + 1
    reply = _ask(file, "connect", **FORMS["by-port"])
    assert (reply.status, _warned(reply)) == (
        "ok",
        [
            f"Connected, but 'x' is made inside an 'if' block (line {line}). "
            "If that block does not run, this line fails."
        ],
    )
    assert file.read_text(encoding="utf-8").startswith(HEAD + body + LINE)
    assert _edges(file) == [("make.Out", "b.In")]


@pytest.mark.parametrize("used", ["value", "for-range", "import", "def"])
@pytest.mark.parametrize("op", ["wrapInIf", "wrapInLoop"])
def test_a_wrap_keeps_a_connection_above_the_next_use_of_its_other_node(
    file: Path, op: str, used: str
) -> None:
    condition = "condition_expr" if op == "wrapInIf" else "iterable_expr"
    value = '"Go"' if op == "wrapInIf" else '"Items"'
    file.write_text(
        HEAD + "    x = Make()\n    c = Take()\n    connect(x.Out, c.In)\n" + USED_AGAIN[used],
        encoding="utf-8",
    )
    reply = _ask(file, op, node_names=["c"], **{condition: value})
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert [end.split(":")[-1] for end, _to in _edges(file)] == ["make.Out"]


def test_a_wrap_below_the_next_use_of_the_other_node_says_so(file: Path) -> None:
    """`c` is read by the condition's line, which is below the second `x`."""
    file.write_text(
        HEAD + "    x = Make()\n    c = Take()\n    connect(x.Out, c.In)\n    x = 3\n"
        "    n = Make()\n",
        encoding="utf-8",
    )
    line = len(HEAD.splitlines()) + 2  # `x = 3`, once `c` and its connection went down
    reply = _ask(file, "wrapInIf", node_names=["c"], condition_expr="n.Out")
    assert (reply.status, _warned(reply)) == (
        "ok",
        [f"Wrapped, but line {line} uses 'x' again. If it puts no node in 'x', this line fails."],
    )


#: Each way out of a handler that names its exception `NAME`, `made` being the
#: lines of its `try`. Python deletes the name by every one of them.
HANDLER_ENDS = {
    "falls-off": "    try:\n        {made}\n    except ValueError as NAME:\n        print(NAME)\n",
    "break": (
        "    while True:\n        try:\n            {made}\n        except ValueError as NAME:\n"
        "            print(NAME)\n            break\n"
    ),
    "continue": (
        "    for _ in range(1):\n        try:\n            {made}\n"
        "        except ValueError as NAME:\n            print(NAME)\n            continue\n"
    ),
    "return": (
        "    try:\n        {made}\n    except ValueError as NAME:\n        print(NAME)\n"
        "        if NO:\n            return\n"
    ),
    "raise": (
        "    with suppress(KeyError):\n        try:\n            {made}\n"
        "        except ValueError as NAME:\n            raise KeyError(NAME)\n"
    ),
    "a-finally-on-the-way": (
        "    while True:\n        try:\n            {made}\n        except ValueError as NAME:\n"
        "            NAME = 3\n            break\n        finally:\n            print(b)\n"
    ),
}

#: Each edit that reads a name: the name, what makes it, the request.
READ_BY = {
    "connect": ("x", "Make()", "connect", FORMS["by-port"]),
    "createIf-of-a-node": ("x", "Make()", "createIf", {"name": "c", "condition_expr": "x.Out"}),
    "createIf": ("n", '"Go"', "createIf", {"name": "c", "condition_expr": "n"}),
    "createLoop": ("n", '"Items"', "createLoop", {"name": "c", "iterable_expr": "n"}),
}


@pytest.mark.parametrize("edit", READ_BY)
@pytest.mark.parametrize("end", HANDLER_ENDS)
def test_a_handler_s_name_is_gone_below_it_by_every_way_out(
    file: Path, end: str, edit: str
) -> None:
    name, value, op, args = READ_BY[edit]
    block = HANDLER_ENDS[end].replace("NAME", name)
    # Made above: the line goes there, and the file builds, as main's did.
    file.write_text(
        HEAD + f"    {name} = {value}\n" + block.replace("{made}", "int('a')"), encoding="utf-8"
    )
    reply = _ask(file, op, **args)
    assert (reply.status, _warned(reply)) == ("ok", [])
    _graph(file)

    # Made in the `try`: gone where it ends in the handler, so no `ok` is
    # without a warning, and where it always ends there the line is refused.
    made = f"{name} = {value}; int('a')"
    file.write_text(HEAD + block.replace("{made}", made), encoding="utf-8")
    reply = _ask(file, op, **args)
    if end in ("break", "a-finally-on-the-way"):
        assert reply.status == "error"
        assert "the code ends or drops it" in reply.message
    else:
        assert (reply.status, len(_warned(reply))) == ("ok", 1)


def test_a_line_that_fills_a_list_stays_above_whatever_is_in_doubt(file: Path) -> None:
    body = "    made = []\n    if NO:\n        del b\n    made.append(Make())\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_expr="made[0].Out", to_expr="b.In")
    line = len(HEAD.splitlines()) + 2
    assert (reply.status, _warned(reply)) == (
        "ok",
        [
            f"Connected, but 'b' may be gone below the 'if' block (line {line}). "
            "If that block deletes it or gives it another value, this line fails."
        ],
    )
    assert _edges(file) == [("make.Out", "b.In")]


def test_a_star_import_leaves_a_builtin_s_name_in_doubt(file: Path) -> None:
    """`range` may be the star's: whether the loop goes is not known."""
    body = "    for _ in range(1):\n        x = Make()\n"
    file.write_text("from string import *\n" + HEAD + body, encoding="utf-8")
    line = len(HEAD.splitlines()) + 2
    assert _warned(_ask(file, "connect", **FORMS["by-port"])) == [
        f"Connected, but 'x' is made inside a 'for' block (line {line}). {FAILS}"
    ]
    assert _edges(file) == [("x.Out", "b.In")]


def test_a_scope_above_its_node_in_a_loop_is_not_taken(file: Path) -> None:
    """On the loop's first turn the scope is before the node."""
    body = (
        '    for _ in Items:\n        cond = if_("Go")\n        with cond.then:\n'
        "            pass\n        x = Make()\n"
    )
    file.write_text(HEAD + body, encoding="utf-8")
    line = len(HEAD.splitlines()) + 1
    reply = _ask(file, "connect", **FORMS["by-port"], scope_control="cond", scope_branch="then")
    assert (reply.status, _warned(reply)) == (
        "ok",
        [f"Connected, but 'x' is made inside a 'for' block (line {line}). {FAILS}"],
    )
    assert file.read_text(encoding="utf-8") == HEAD + body + LINE
    assert _edges(file) == [("x.Out", "b.In")]


def test_each_name_in_doubt_has_a_warning_of_its_own(file: Path) -> None:
    body = (
        "    if YES:\n        x = Make()\n    if NO:\n        pass\n    else:\n        c = Take()\n"
    )
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", from_port=_actor("x", "Out"), to_port=_actor("c", "In"))
    assert [said.partition(" (")[0] for said in _warned(reply)] == [
        "Connected, but 'x' is made inside an 'if' block",
        "Connected, but 'c' is made inside an 'else' block",
    ]
    assert _edges(file) == [("x.Out", "c.In")]


def test_a_place_that_is_sure_is_taken_before_one_in_doubt(file: Path) -> None:
    """Above the block that may take the name away."""
    body = "    x = Make()\n    if NO:\n        del x\n"
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, "connect", **FORMS["by-port"])
    assert (reply.status, _warned(reply)) == ("ok", [])
    assert _edges(file) == [("x.Out", "b.In")]


NOWHERE = "unknown node: x"
UP = "Move the line that makes 'x' up in the file, then try again."
BELOW_IT = "Write the connection in the file, right below what makes 'x'."

#: No run comes to a line with both nodes made: the refusal's words, with the
#: line of the body it names.
NO_PLACE: dict[str, tuple[str, str]] = {
    "below-a-return": (
        "    return None\n    x = Make()\n",
        f"'x' cannot be connected: what makes it never runs (line {{2}}). {UP}",
    ),
    "below-a-return-and-a-finally": (
        "    try:\n        return None\n    finally:\n        pass\n    x: Make = Make()\n",
        f"'x' cannot be connected: what makes it never runs (line {{5}}). {UP}",
    ),
    "below-a-break": (
        "    while True:\n        break\n        x = Make()\n",
        f"'x' cannot be connected: what makes it never runs (line {{3}}). {UP}",
    ),
    "in-a-loop-over-nothing": (
        "    for _ in ():\n        x = Make()\n",
        f"'x' cannot be connected: what makes it never runs (line {{2}}). {UP}",
    ),
    "in-a-case-that-is-not-it": (
        "    match 1:\n        case 2:\n            x = Make()\n",
        f"'x' cannot be connected: what makes it never runs (line {{3}}). {UP}",
    ),
    "a-return-on-its-line": (
        "    x = Make(); return\n",
        f"'x' cannot be connected: after line {{1}} the code ends or drops it. {BELOW_IT}",
    ),
    "a-return-in-its-block": (
        "    if YES:\n        x = Make()\n        return\n",
        f"'x' cannot be connected: after line {{2}} the code ends or drops it. {BELOW_IT}",
    ),
    "the-target-a-loop-deletes": (
        "    for x in [Make()]:\n        del x\n",
        f"'x' cannot be connected: after line {{1}} the code ends or drops it. {BELOW_IT}",
    ),
    "a-type-and-no-value": (
        "    x: Make\n",
        "'x' cannot be connected: the code only gives its type (line {1}). "
        "Make it in the file, then try again.",
    ),
    "nowhere": ("    y = Make()\n", NOWHERE),
}


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", NO_PLACE)
def test_a_line_no_run_could_reach_is_refused_in_words(
    file: Path, made: str, form: str, op: str
) -> None:
    body, words = NO_PLACE[made]
    text = HEAD + body
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **FORMS[form])
    first = len(HEAD.splitlines())
    for down in range(1, 6):
        words = words.replace(f"{{{down}}}", str(first + down))
    assert (reply.status, reply.message) == ("error", words)
    assert file.read_text(encoding="utf-8") == text


def test_two_nodes_no_run_has_both_of_are_refused_in_words(file: Path) -> None:
    file.write_text(
        HEAD + "    if YES:\n        x = Make()\n    else:\n        c = Take()\n", encoding="utf-8"
    )
    reply = _ask(file, "connect", from_port=_actor("x", "Out"), to_port=_actor("c", "In"))
    assert reply.message == (
        "'x' and 'c' cannot be connected: no place in the code has both. "
        "Make both in one place in the file, then try again."
    )
    assert reply.diagnostic["code"] == "node_not_sure"


@pytest.mark.parametrize("made", ["next(iter([Make()]))", '{"a": Make()}.get("a")', "copy(Make())"])
def test_a_node_a_call_gives_back_is_connected_by_port_as_drawn(file: Path, made: str) -> None:
    """The static reading takes these calls for no node: only the drawing,
    which is the runtime's, has it."""
    file.write_text("from copy import copy\n" + HEAD + f"    x = {made}\n", encoding="utf-8")
    reply = _ask(file, "connect", **FORMS["by-port"])
    assert (reply.status, reply.message, _warned(reply)) == ("ok", "ok", [])
    assert [target for _source, target in _edges(file)] == ["b.In"]


@pytest.mark.parametrize("value", ["5", '"a"', "[Make()]", "(1, 2)", "1 + 2"])
def test_a_name_of_a_value_is_no_node_by_expression_and_as_written_by_port(
    file: Path, value: str
) -> None:
    """The drawing has no node of it, so no editor asks for it by port."""
    file.write_text(HEAD + f"    x = {value}\n", encoding="utf-8")
    assert _ask(file, "connect", **FORMS["by-expression"]).message == NOWHERE
    assert _ask(file, "connect", **FORMS["by-port"]).status == "ok"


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


PIPE = "    a = Make()\n    x = Mid()\n    connect(a.Out, x.In)\n    connect(x.Out, b.In)\n"
TWO = "    x = Make()\n    c = Take()\n    connect(x.Out, b.In)\n    connect(x.Out, c.In)\n"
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
    "createIf-of-a-capture": (
        "    match Make():\n        case x:\n            pass\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        [("x.Out", "1.cond")],
    ),
    "createLoop-of-a-capture": (
        "    match Make():\n        case x:\n            pass\n",
        "createLoop",
        {"name": "c", "iterable_expr": "x.Out"},
        [("x.Out", "1.iter")],
    ),
    "wrapInIf-of-a-capture": (
        "    match Make():\n        case x:\n            pass\n    zz = Take()\n",
        "wrapInIf",
        {"node_names": ["zz"], "condition_expr": "x.Out"},
        [("x.Out", "1.cond")],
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
    "wrapInIf-of-a-middle-node": (
        PIPE,
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("a.Out", "x.In"), ("x.Out", "b.In")],
    ),
    "wrapInLoop-of-a-middle-node": (
        PIPE,
        "wrapInLoop",
        {"node_names": ["x"], "iterable_expr": '"Items"'},
        [("a.Out", "x.In"), ("x.Out", "b.In")],
    ),
    "wrapInIf-of-every-node": (
        PIPE,
        "wrapInIf",
        {"node_names": ["a", "x", "b"], "condition_expr": '"Go"'},
        [("a.Out", "x.In"), ("x.Out", "b.In")],
    ),
    "wrapInIf-of-two-outputs": (
        TWO,
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In"), ("x.Out", "c.In")],
    ),
    "wrapInIf-of-an-output-and-its-reader": (
        TWO,
        "wrapInIf",
        {"node_names": ["x", "c"], "condition_expr": '"Go"'},
        [("x.Out", "b.In"), ("x.Out", "c.In")],
    ),
    "moveNode-of-a-middle-node": (
        PIPE + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        [("a.Out", "x.In"), ("x.Out", "b.In")],
    ),
    "moveNode-of-two-outputs": (
        TWO + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        [("x.Out", "b.In"), ("x.Out", "c.In")],
    ),
    "moveNode-of-three-outputs": (
        TWO + "    d = Take()\n    connect(x.Out, d.In)\n" + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        [("x.Out", "b.In"), ("x.Out", "c.In"), ("x.Out", "d.In")],
    ),
    # A line that is no connection stays where it is: the block goes above it.
    "wrapInIf-beside-a-print": (
        PIPE + "    print(x)\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("a.Out", "x.In"), ("x.Out", "b.In")],
    ),
    "wrapInIf-of-a-node-an-if-reads": (
        "    x = Make()\n    if YES:\n        connect(x.Out, b.In)\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    # Names of their own: a comprehension's variable, and a lambda's body.
    "wrapInIf-beside-a-comprehension-s-x": (
        JOINED + "    n = [x for x in range(2)]\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    "wrapInIf-beside-a-lambda": (
        JOINED + "    f = lambda: x\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
        [("x.Out", "b.In")],
    ),
    "wrapInIf-of-a-node-a-helper-reads": (
        "    x = Make()\n\n    def join():\n        connect(x.Out, b.In)\n\n    join()\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": '"Go"'},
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
        [("x.Out", "1.cond")],
    ),
    "createLoop": (
        "    x: Make = Make()\n",
        "createLoop",
        {"name": "c", "iterable_expr": "x.Out"},
        [("x.Out", "1.iter")],
    ),
}


@pytest.mark.parametrize("row", OTHERS)
def test_the_other_ops_leave_a_file_that_builds(file: Path, row: str) -> None:
    body, op, args, edges = OTHERS[row]
    file.write_text(HEAD + body, encoding="utf-8")
    reply = _ask(file, op, **args)
    assert (reply.status, reply.message) == ("ok", reply.message)
    assert _warned(reply) == []
    assert _edges(file) == edges
    ast.parse(file.read_text(encoding="utf-8"))


def test_a_node_wrapped_away_from_what_reads_it_is_said_by_the_drawing(file: Path) -> None:
    """Wrapping `x` puts it in another branch than `c`, which reads it: the
    line is written as it was, and a run and the drawing refuse it."""
    file.write_text(
        HEAD + '    x = Make()\n    cond = if_("Go")\n    with cond.then:\n        c = Take()\n'
        "        connect(x.Out, c.In)\n",
        encoding="utf-8",
    )
    assert _ask(file, "wrapInIf", node_names=["x"], condition_expr='"Go"').status == "ok"
    with pytest.raises(ValueError, match="x.Out cannot go into c.In") as refused:
        _edges(file)
    graph = _ask(file, "exportWorkflowGraph").diagnostic["graph"]
    assert [(e["code"], e["message"]) for e in graph["errors"]] == [
        ("cross_scope_disallowed", str(refused.value))
    ]


IN_AN_IF = f"is made inside an 'if' block (line {{1}}). {FAILS}"

#: The same ops where a block may not have made what their line reads.
OTHERS_IN_DOUBT: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "wrapInIf": (
        "    if YES:\n        y = Make()\n    x = Make()\n",
        "wrapInIf",
        {"node_names": ["x"], "condition_expr": "y.Out"},
        f"Wrapped, but 'y' {IN_AN_IF}",
    ),
    "createIf": (
        "    if YES:\n        x = Make()\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        f"Added, but 'x' {IN_AN_IF}",
    ),
    "createLoop": (
        "    if YES:\n        x = Make()\n",
        "createLoop",
        {"name": "c", "iterable_expr": "x.Out"},
        f"Added, but 'x' {IN_AN_IF}",
    ),
    "createIf-of-a-handler-s-name": (
        "    try:\n        n = 'Go'\n    except ValueError as n:\n        pass\n",
        "createIf",
        {"name": "c", "condition_expr": "n"},
        "Added, but 'n' is made inside a 'try' block (line {1}). "
        "If that block stops before it, this line fails.",
    ),
    "createIf-of-a-walrus": (
        "    [(x := Make()) for _ in Items]\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        "Added, but 'x' is made in a part of line {1} that may not run. "
        "If it does not run, this line fails.",
    ),
    "createNode": (
        "    if YES:\n        n = 1\n    y = 1\n",
        "createNode",
        {"type": "Sized", "name": "c", "expressions": {"size": "n"}},
        f"Added, but 'n' {IN_AN_IF}",
    ),
    "createNode-of-two-cases": (
        "    match YES:\n        case 1:\n            n = 1\n        case 2:\n"
        "            n = 2\n    y = 1\n",
        "createNode",
        {"type": "Sized", "name": "c", "expressions": {"size": "n"}},
        "Added, but 'n' may be missing below the 'match' block (line {1}). "
        "Where that block does not make it, this line fails.",
    ),
    "moveNode": (
        "    if YES:\n        n = 1\n    x = Sized(size=n)\n" + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        f"Moved, but 'n' {IN_AN_IF}",
    ),
    "moveNode-below-a-line-that-may-run": (
        "    x = Make()\n    if NO:\n        connect(x.Out, b.In)\n" + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        "Moved, but line {2} uses 'x' above where it is made now. If that line runs, it fails.",
    ),
}


@pytest.mark.parametrize("row", OTHERS_IN_DOUBT)
def test_the_other_ops_warn_where_a_block_may_not_run(file: Path, row: str) -> None:
    body, op, args, words = OTHERS_IN_DOUBT[row]
    file.write_text(HEAD + body, encoding="utf-8")
    first = len(HEAD.splitlines())
    reply = _ask(file, op, **args)
    assert (reply.status, reply.message) == ("ok", reply.message)
    assert _warned(reply) == [words.replace("{1}", str(first + 1)).replace("{2}", str(first + 2))]
    _graph(file)


#: The same ops where the file they would leave always fails.
REFUSED: dict[str, tuple[str, str, dict[str, Any], str]] = {
    "wrapInLoop-over-itself": (
        "    x = Make()\n",
        "wrapInLoop",
        {"node_names": ["x"], "iterable_expr": "x.Out"},
        "Not wrapped: what it loops over uses 'x', which would be inside. "
        "Write it without that name, then try again.",
    ),
    "wrapInIf-of-two-around-a-line": (
        "    x = Make()\n    y = x\n    z = Make()\n",
        "wrapInIf",
        {"node_names": ["x", "z"], "condition_expr": '"Go"'},
        "Not wrapped: 'y = x' uses 'x', and would be above it. "
        "Put that line below 'x' in the file, then try again.",
    ),
    "moveNode": (
        "    x = Make()\n    y = x\n" + IF,
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        "Not moved: 'y = x' uses 'x', and would be above it. "
        "Put that line below 'x' in the file, then try again.",
    ),
    "moveNode-above-what-it-reads": (
        IF + "    n = 1\n    x = Sized(size=n)\n",
        "moveNode",
        {"name": "x", "target_control": "cond", "target_scope": "then"},
        "Not moved: it uses 'n', which the code makes elsewhere (line {4}). "
        "Move the line that makes 'n' up in the file, then try again.",
    ),
    "createIf-of-no-name": (
        "",
        "createIf",
        {"name": "c", "condition_expr": "nobody.Out"},
        "Nothing in this file is called 'nobody': the condition uses it. "
        "Define or import it, then try again.",
    ),
    "createIf-below-a-return": (
        "    x = Make(); return\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out"},
        "'c' was not added: 'x' is gone below line {1}, where the code ends or drops it. "
        "Write it in the file, right below what makes 'x'.",
    ),
    "wrapInIf-below-a-return": (
        "    x = Make(); return\n",
        "wrapInIf",
        {"node_names": ["b"], "condition_expr": "x.Out"},
        "Not wrapped: 'x' is gone below line {1}, where the code ends or drops it. "
        "Write it in the file, right below what makes 'x'.",
    ),
    "createIf-in-a-scope-above": (
        IF + "    x = Make()\n",
        "createIf",
        {"name": "c", "condition_expr": "x.Out", **THEN},
        "'c' was not added: it uses 'x', which the code makes elsewhere (line {4}). "
        "Move the line that makes 'x' up in the file, then try again.",
    ),
}


@pytest.mark.parametrize("row", REFUSED)
def test_the_other_ops_write_nothing_where_the_file_would_fail(file: Path, row: str) -> None:
    body, op, args, words = REFUSED[row]
    file.write_text(HEAD + body, encoding="utf-8")
    first = len(HEAD.splitlines())
    reply = _ask(file, op, **args)
    assert reply.status == "error"
    assert reply.message == words.replace("{1}", str(first + 1)).replace("{4}", str(first + 4))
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
    graph = _graph(file)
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
            assert _warned(check) == [
                said.replace("Connected", "Can be connected", 1) for said in _warned(done)
            ]
            ast.parse(file.read_text(encoding="utf-8"))
            file.write_text(text, encoding="utf-8")
        told[done.status] |= {source[0], target[0]}
    assert {"left", "right", "item", "again", "each", "inner"} <= told["ok"]
    assert {"take_3", "take_4", "nobody"} & told["ok"] == set()
    assert {"take_3", "take_4", "nobody"} <= told["error"]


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
    "a-workflow": ("    kids = [child() for _ in range(2)]\n", "child", "child_node = child()"),
}

#: A node a line names, and another line, or the next turn, uses the name again.
LOST = {
    "a-name-given-twice": "    x = Make()\n    x = Make()\n",
    "a-turn-of-a-loop": "    for _ in range(2):\n        x = Make()\n",
    "given-again-in-a-block": (
        "    if YES:\n        x = Make()\n    if YES:\n        x: Make = Make()\n"
    ),
    "given-to-a-value": "    x = Make()\n    x = 3\n",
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
    assert name in [node["id"].split(":")[-1] for node in _graph(file)["nodes"]]

    ends: dict[str, Any] = (
        {"from_expr": f"{name}.Out", "to_expr": "d.In"}
        if form == "by-expression"
        else {"from_port": _actor(name, "Out"), "to_port": _actor("d", "In")}
    )
    reply = _ask(file, op, **ends)

    assert reply.status == "error"
    assert reply.message == (
        f"'{name}' has no name in the code. Name it, then connect it again. "
        f"For example, write '{example}'."
    )
    assert reply.diagnostic == {"code": "parse_error", "details": {"endpoint": f"{name}.Out"}}
    assert file.read_text(encoding="utf-8") == text


@pytest.mark.parametrize("op", ["connect", "checkConnection"])
@pytest.mark.parametrize("form", ["by-expression", "by-port"])
@pytest.mark.parametrize("row", LOST)
def test_a_node_whose_name_is_used_again_is_refused_in_words(
    file: Path, row: str, form: str, op: str
) -> None:
    file.write_text(HEAD + LOST[row] + "    d = Take()\n", encoding="utf-8")
    assert "make" in [node["id"].split(":")[-1] for node in _graph(file)["nodes"]]
    ends: dict[str, Any] = (
        {"from_expr": "make.Out", "to_expr": "d.In"}
        if form == "by-expression"
        else {"from_port": _actor("make", "Out"), "to_port": _actor("d", "In")}
    )
    reply = _ask(file, op, **ends)
    assert (reply.status, reply.message) == (
        "error",
        "'make' has no name of its own: the code uses 'x' again. "
        "Give each its own name in the file, then connect it again.",
    )


@pytest.mark.parametrize("name", ["maek", "make", "make_1", "take_1", "len"])
def test_a_name_that_is_nowhere_keeps_the_short_words(file: Path, name: str) -> None:
    """`make` too: every `Make()` of this body is given a name."""
    file.write_text(HEAD + '    a = Make()\n    size = len("a")\n', encoding="utf-8")
    ends = {"from_port": _actor(name, "Out"), "to_port": _actor("b", "In")}
    assert _ask(file, "connect", **ends).message == f"unknown node: {name}"


#: The parts of a file for the tests of what it imports: `{w}` is what its
#: decorators are said by.
TASKS = """

@{w}task
class Make:
    class Ports:
        Out = {w}Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError  # planned, never run


@{w}task
class Take:
    class Ports:
        In = {w}Port[str](direction="in")

    def action(self, x: str) -> None:
        return None


@{w}workflow(inputs={{"Go": bool, "Items": list}}, outputs={{}})
def flow() -> None:
    x = Make()
"""
BASE = "from wfpy import Port, connect, task, workflow\n"
SHADOWS = "\n\ndef if_():\n    return 1\n\n\ndef loop():\n    return 1\n"

#: What the file imports, what the edit writes for `if_` and for `loop`, and
#: the file's first lines after each.
IMPORTS: dict[str, tuple[str, str, dict[str, str], dict[str, str]]] = {
    "the-names": (
        "from wfpy import Port, connect, if_, loop, task, workflow\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {},
    ),
    "the-names-and-the-module": (
        "import wfpy\nfrom wfpy import Port, connect, if_, loop, task, workflow\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {},
    ),
    "the-names-as-others": (
        "from wfpy import Port, connect, task, workflow, if_ as branch, loop as each_of\n",
        "",
        {"if_": "branch", "loop": "each_of"},
        {},
    ),
    "the-names-from-their-module": (
        BASE + "from wfpy.graph import if_, loop\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {},
    ),
    "the-module": ("import wfpy\n", "wfpy.", {"if_": "wfpy.if_", "loop": "wfpy.loop"}, {}),
    "the-module-and-other-names": (
        "import wfpy\n" + BASE,
        "",
        {"if_": "wfpy.if_", "loop": "wfpy.loop"},
        {},
    ),
    "the-module-as-another": ("import wfpy as w\n", "w.", {"if_": "w.if_", "loop": "w.loop"}, {}),
    "a-module-of-it": (
        BASE + "import wfpy.graph\n",
        "",
        {"if_": "wfpy.if_", "loop": "wfpy.loop"},
        {},
    ),
    "a-star": ("from wfpy import *\n", "", {"if_": "if_", "loop": "loop"}, {}),
    "neither": (
        BASE,
        "",
        {"if_": "if_", "loop": "loop"},
        {
            "if_": "from wfpy import Port, connect, if_, task, workflow\n",
            "loop": "from wfpy import Port, connect, loop, task, workflow\n",
        },
    ),
    "neither-as-another": (
        "from wfpy import Port as P, Port, task, workflow\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {
            "if_": "from wfpy import Port as P, Port, if_, task, workflow\n",
            "loop": "from wfpy import Port as P, Port, loop, task, workflow\n",
        },
    ),
    "from-its-modules-only": (
        "from wfpy.core import task, workflow\nfrom wfpy.types import Port\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {
            "if_": "from wfpy.core import task, workflow\nfrom wfpy.types import Port\n"
            "from wfpy import if_\n",
            "loop": "from wfpy.core import task, workflow\nfrom wfpy.types import Port\n"
            "from wfpy import loop\n",
        },
    ),
    "for-a-type-checker-only": (
        "from typing import TYPE_CHECKING\n\n" + BASE + "\nif TYPE_CHECKING:\n"
        "    import wfpy\n    from wfpy import if_, loop\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {
            "if_": "from typing import TYPE_CHECKING\n\n"
            "from wfpy import Port, connect, if_, task, workflow\n",
            "loop": "from typing import TYPE_CHECKING\n\n"
            "from wfpy import Port, connect, loop, task, workflow\n",
        },
    ),
    "names-of-the-file-s-own": (
        BASE + SHADOWS,
        "",
        {"if_": "wfpy.if_", "loop": "wfpy.loop"},
        {"if_": BASE + "import wfpy\n", "loop": BASE + "import wfpy\n"},
    ),
    "names-of-the-file-s-own-over-wfpy-s": (
        "from wfpy import Port, connect, if_, loop, task, workflow\n" + SHADOWS,
        "",
        {"if_": "wfpy.if_", "loop": "wfpy.loop"},
        {
            name: "from wfpy import Port, connect, if_, loop, task, workflow\nimport wfpy\n"
            for name in ("if_", "loop")
        },
    ),
    "wfpy-is-the-file-s-own": (
        BASE + "\nwfpy = 1\n",
        "",
        {"if_": "if_", "loop": "loop"},
        {
            "if_": "from wfpy import Port, connect, if_, task, workflow\n",
            "loop": "from wfpy import Port, connect, loop, task, workflow\n",
        },
    ),
}

#: Each op that writes an `if_` or a `loop`, with the line it writes.
CONTROLS: dict[str, tuple[str, dict[str, Any], str]] = {
    "createIf": ("if_", {"name": "c", "condition_expr": '"Go"'}, 'c = {}("Go")'),
    "createLoop": ("loop", {"name": "c", "iterable_expr": '"Items"'}, 'c = {}("Items")'),
    "wrapInIf": ("if_", {"node_names": ["x"], "condition_expr": '"Go"'}, 'if_1 = {}("Go")'),
    "wrapInLoop": (
        "loop",
        {"node_names": ["x"], "iterable_expr": '"Items"'},
        'loop_1 = {}("Items")',
    ),
}


def _controls(file: Path) -> int:
    return sum(
        {port["name"] for port in node["ports"]} >= ports
        for node in _graph(file)["nodes"]
        for ports in ({"cond", "result"}, {"iter", "item"})
    )


@pytest.mark.parametrize("op", CONTROLS)
@pytest.mark.parametrize("row", IMPORTS)
def test_an_if_or_a_loop_is_written_by_a_name_the_file_can_say(
    file: Path, row: str, op: str
) -> None:
    imports, said_by, says, after = IMPORTS[row]
    called, args, line = CONTROLS[op]
    file.write_text(imports + TASKS.format(w=said_by), encoding="utf-8")
    before = _controls(file)

    reply = _ask(file, op, **args)

    assert (reply.status, reply.message) == ("ok", "ok")
    text = file.read_text(encoding="utf-8")
    assert f"    {line.format(says[called])}\n" in text
    assert text.startswith(after.get(called, imports))
    assert _controls(file) == before + 1


@pytest.mark.parametrize("op", CONTROLS)
@pytest.mark.parametrize(
    ("deleted", "written_by", "added"),
    [("if_, loop", "wfpy.", "import wfpy\n"), ("if_, loop, wfpy", None, "")],
    ids=["the-names", "the-module-too"],
)
def test_a_name_the_file_deletes_is_not_written(
    file: Path, op: str, deleted: str, written_by: str | None, added: str
) -> None:
    called, args, line = CONTROLS[op]
    imports = BASE.replace("task", "if_, loop, task")
    text = imports + f"\nwfpy = 1\ndel {deleted}\n" + TASKS.format(w="")
    if written_by is not None:
        text = text.replace("\nwfpy = 1", "")
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **args)
    if written_by is None:
        assert reply.message.startswith(f"This file uses the names '{called}' and 'wfpy' for its")
        assert file.read_text(encoding="utf-8") == text
        return
    assert (reply.status, reply.message) == ("ok", "ok")
    assert f"    {line.format(written_by + called)}\n" in file.read_text(encoding="utf-8")
    assert _controls(file) == 1


@pytest.mark.parametrize(
    ("lines", "local", "said"),
    [
        ("\ndel connect\n", "", "This file deletes the name 'connect'. Take it out of that line"),
        (
            "",
            "    connect = Make()\n",
            "A node of this workflow is named 'connect'. Give it another name",
        ),
    ],
    ids=["deleted", "a-node-of-the-name"],
)
def test_a_connection_the_name_connect_cannot_write_is_refused_in_words(
    file: Path, lines: str, local: str, said: str
) -> None:
    text = BASE + lines + TASKS.format(w="") + local + "    b = Take()\n"
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, "connect", from_port=_actor("x", "Out"), to_port=_actor("b", "In"))
    assert (reply.status, reply.message) == ("error", f"{said}, then try again.")
    assert file.read_text(encoding="utf-8") == text


@pytest.mark.parametrize(
    ("lines", "local"),
    [
        ("\ndel connect\nfrom wfpy import connect\n", ""),
        ("\nif not connect:\n    del connect\n", ""),
        ("\nimport wfpy\ndel connect\n", "    connect = wfpy.connect\n"),
        ("\nimport wfpy\n", "    connect = lambda a, b: wfpy.connect(a, b)\n"),
        ("\nimport wfpy\n", "    def connect(a, b):\n        wfpy.connect(a, b)\n"),
    ],
    ids=["imported-again", "deleted-in-a-block", "wfpy-s-own", "a-lambda", "a-function"],
)
def test_a_name_connect_that_does_connect_is_used(file: Path, lines: str, local: str) -> None:
    text = BASE + lines + TASKS.format(w="").replace("    x = ", local + "    x = ")
    file.write_text(text + "    b = Take()\n", encoding="utf-8")
    reply = _ask(file, "connect", from_port=_actor("x", "Out"), to_port=_actor("b", "In"))
    assert (reply.status, reply.message) == ("ok", "ok")
    assert _edges(file) == [("x.Out", "b.In")]


@pytest.mark.parametrize("op", CONTROLS)
def test_a_local_of_the_workflow_hides_wfpy_s_name_from_its_lines(file: Path, op: str) -> None:
    called, args, line = CONTROLS[op]
    file.write_text(
        BASE.replace("task", "if_, loop, task") + TASKS.format(w="") + f"    {called} = Make()\n",
        encoding="utf-8",
    )
    assert _ask(file, op, **args).status == "ok"
    assert f"    {line.format('wfpy.' + called)}\n" in file.read_text(encoding="utf-8")
    assert _controls(file) == 1


def test_a_loop_named_loop_does_not_hide_what_makes_it(file: Path) -> None:
    file.write_text(BASE.replace("task", "loop, task") + TASKS.format(w=""), encoding="utf-8")
    reply = _ask(file, "createLoop", name="loop", iterable_expr='"Items"')
    assert (reply.status, reply.message) == ("ok", "ok")
    assert '    loop = wfpy.loop("Items")\n' in file.read_text(encoding="utf-8")
    assert _controls(file) == 1


@pytest.mark.parametrize("op", CONTROLS)
def test_a_file_with_other_uses_for_every_name_is_refused_in_words(file: Path, op: str) -> None:
    called, args, _line_written = CONTROLS[op]
    text = BASE + SHADOWS + "\n\nwfpy = 1\n" + TASKS.format(w="")
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **args)
    other = f"from wfpy import {called} as wfpy_{called.rstrip('_')}"
    assert reply.message == (
        f"This file uses the names '{called}' and 'wfpy' for its own. Import wfpy's under another "
        f"name, for example '{other}', then try again."
    )
    assert file.read_text(encoding="utf-8") == text
    # What it says to do works.
    file.write_text(other + "\n" + text, encoding="utf-8")
    assert _ask(file, op, **args).status == "ok"
    assert _controls(file) == 1


def test_a_file_that_connects_nothing_yet_imports_connect(file: Path) -> None:
    file.write_text(
        BASE.replace("connect, ", "") + TASKS.format(w="") + "    b = Take()\n", encoding="utf-8"
    )
    reply = _ask(file, "connect", from_port=_actor("x", "Out"), to_port=_actor("b", "In"))
    assert (reply.status, reply.message) == ("ok", "ok")
    assert file.read_text(encoding="utf-8").startswith(BASE)
    assert _edges(file) == [("x.Out", "b.In")]


LATIN = "# -*- coding: latin-1 -*-\n" + HEAD + "    x = Make()  # caf\u00e9\n"


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("allowed", [True, False])
def test_the_dry_run_answers_as_connect_does_of_a_file_it_may_not_write(
    file: Path, form: str, allowed: bool
) -> None:
    data = LATIN.encode("latin-1")
    file.write_bytes(data)
    more: dict[str, Any] = {"nonUtf8Writes": True} if allowed else {}
    check = _ask(file, "checkConnection", **FORMS[form], **more)
    assert file.read_bytes() == data
    done = _ask(file, "connect", **FORMS[form], **more)
    assert (check.status, done.status) == (("ok", "ok") if allowed else ("error", "error"))
    if not allowed:
        assert (check.message, check.diagnostic) == (done.message, done.diagnostic)
        assert check.diagnostic["code"] == "non_utf8_bytes"


@pytest.mark.parametrize("form", FORMS)
def test_the_dry_run_answers_as_connect_does_of_a_revision(file: Path, form: str) -> None:
    file.write_text(HEAD + "    x = Make()\n", encoding="utf-8")
    revision = _ask(file, "exportWorkflowGraph").revision
    good = _ask(file, "checkConnection", **FORMS[form], expectedRevision=revision)
    assert (good.status, good.diagnostic["code"]) == ("ok", "connection_ok")
    file.write_text(HEAD + "    x = Make()\n    n = 1\n", encoding="utf-8")
    check = _ask(file, "checkConnection", **FORMS[form], expectedRevision=revision)
    done = _ask(file, "connect", **FORMS[form], expectedRevision=revision)
    assert (check.status, check.message, check.diagnostic) == (
        "error",
        done.message,
        done.diagnostic,
    )
    assert check.diagnostic["code"] == "concurrent_source_modification"


def test_what_a_person_reads_says_its_point_in_the_first_65_characters() -> None:
    """An editor shows one line of it, about 65 characters, and the rest behind
    an arrow."""
    said = [f"Connected, but {row[2]}".replace("%d", "128") for row in IN_DOUBT.values()]
    said += [words for _body, words in NO_PLACE.values()]
    said += [row[3] for row in (*OTHERS_IN_DOUBT.values(), *REFUSED.values())]
    for words in said:
        for down in range(1, 6):
            words = words.replace(f"{{{down}}}", "128")
        assert "`" not in words
        name = next(name for name in ("x", "y", "n", "nobody") if f"'{name}'" in words + "'nobody'")
        assert f"'{name}'" in words[:45] or words == NOWHERE, words
        assert len(words.partition(". ")[0]) <= 80, words
