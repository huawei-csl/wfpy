"""A port with a `name=`, on a node the static drawing does not read.

The editor draws the runtime's graph, so it shows a node made in an `if`, a
loop, a `try` or a `match`, and its ports by their names. An edit writes such a
port by its attribute, as for any node, where the source says of which class
the node is. Where it does not, the port is written as it is given, and the
reply says so.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy.cli import _find_workflows, _load_module, main
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """import copy
from contextlib import nullcontext

from others import Far, both
from wfpy import Port, action, connect, task, workflow


@task
class Make:
    class Ports:
        A = Port[str](name="X", direction="out")

    @action(produces={"X": 1})
    def go(self) -> str:
        raise NotImplementedError  # planned, never run


@task
class Take:
    class Ports:
        B = Port[str](name="Y", direction="in")

    @action(consumes={"Y": 1})
    def go(self, value: str) -> None:
        return None


@task
class Alike:
    class Ports:
        A = Port[str](name="X", direction="out")
        More = Port[str](direction="out")

    @action(produces={"X": 1})
    def go(self) -> str:
        raise NotImplementedError  # planned, never run


@task
class Computed:
    class Ports:
        A = Port[str](name="".join(["X"]), direction="out")

    @action(produces={"X": 1})
    def go(self) -> str:
        raise NotImplementedError  # planned, never run


@workflow(inputs={}, outputs={"X": str})
def child() -> None:
    inner = Make()
    connect(inner.A, "X")


@task
class Unlike:
    class Ports:
        Z = Port[str](name="X", direction="out")

    @action(produces={"X": 1})
    def go(self) -> str:
        raise NotImplementedError  # planned, never run


def one():
    return Make()


def named():
    made = Make()
    return made


def early():
    if NO:
        return Unlike()
    return Make()


def hidden(Make):
    return Make()


def hidden_and_named(Make):
    made = Make()
    return made


def turned():
    made = made_too = Make()
    made = made_too
    return made


def of(kind): return kind()  # fmt: skip  # noqa: E701, E704


def imported():
    from others import Far as Make

    return Make()


def same(node):
    return node


def three():
    return len("abc")


def ping():
    made = pong()
    return made


def pong():
    made = ping()
    return made


YES = True
NO = False
SHARED = None


@workflow(inputs={}, outputs={})
def flow() -> None:
    y = Take()
"""

OTHERS = """from wfpy import Port, action, task


@task
class Far:
    class Ports:
        A = Port[str](name="X", direction="out")

    @action(produces={"X": 1})
    def go(self) -> str:
        raise NotImplementedError  # planned, never run


def both():
    return Far(), Far()
"""

#: A node `x` of a class the source says, made where the drawing does not read.
READ = {
    "if": "    if YES:\n        x = Make()\n",
    "both-branches": "    if YES:\n        x = Make()\n    else:\n        x: Make = Make()\n",
    "for": "    for _ in range(1):\n        x = Make()\n",
    "while": "    while True:\n        x = Make()\n        break\n",
    "try": "    try:\n        x = Make()\n    finally:\n        pass\n",
    "except": "    try:\n        raise ValueError\n    except ValueError:\n        x = Make()\n",
    "match": "    match 1:\n        case _:\n            x = Make()\n",
    "block-in-a-block": "    if YES:\n        for _ in range(1):\n            x = Make()\n",
    "after-a-value": "    x = None\n    if YES:\n        x = Make()\n",
    "after-another-name-of-a-value": (
        "    none = None\n    x = none\n    if YES:\n        x = Make()\n"
    ),
    "again-in-a-block": "    x = Make()\n    if NO:\n        x = Make()\n",
    "a-value-in-a-block": "    if YES:\n        x = Make()\n    elif NO:\n        x = 3\n",
    "alias": "    if YES:\n        first = Make()\n    x = first\n",
    "alias-in-a-block": "    first = Make()\n    if YES:\n        x = first\n",
    "two-names": "    if YES:\n        first = x = Make()\n",
    "tuple": "    if YES:\n        z, x = Take(), Make()\n",
    "walrus": "    if x := Make():\n        pass\n",
    "helper": "    if YES:\n        x = one()\n",
    "helper-with-a-name": "    if YES:\n        x = named()\n",
    "helper-given-the-class": "    if YES:\n        x = hidden(Make)\n",
    "helper-of-two-names": "    if YES:\n        x = turned()\n",
    "two-names-of-each-other": (
        "    if YES:\n        x = Make()\n        first = x\n        x = first\n"
    ),
    "again-in-a-with": (
        "    with nullcontext():\n        x = Make()\n        if NO:\n            x = Make()\n"
    ),
    "for-else": "    for _ in ():\n        pass\n    else:\n        x = Make()\n",
    "class-of-another-file": "    if YES:\n        x = Far()\n",
    "classes-that-write-it-alike": (
        "    if YES:\n        x = Make()\n    else:\n        x = Alike()\n"
    ),
    "one-or-the-other": "    x = Make() if YES else Alike()\n",
    "one-of-three": "    x = Make() if YES else (Alike() if NO else Make())\n",
    "one-or-the-other-in-a-tuple": "    x, z = Make() if YES else Alike(), Take()\n",
    "one-or-another-name": "    first = Make()\n    x = first if YES else Alike()\n",
    "a-node-or-nothing": "    x = None if NO else Make()\n",
}

#: A node `x` whose class the source does not say in a way that is read: the
#: lines the reply names, below the workflow's first, none where no line is
#: found that makes it.
NOT_READ = {
    "helper-of-two": ("    x, z = both()\n", "line {1}"),
    "helper-of-two-in-an-if": ("    if YES:\n        x, z = both()\n", "line {2}"),
    "helper-with-two-returns": ("    if YES:\n        x = early()\n", "line {2}"),
    "a-call-that-is-not-read": ("    if YES:\n        x = copy.copy(Make())\n", "line {2}"),
    "a-class-by-another-name": (
        "    Make = Unlike\n    if YES:\n        x = Make()\n",
        "line {3}",
    ),
    "a-node-made-again": (
        "    x = Make()\n    if NO:\n        x, z = both()\n",
        "line {3}",
    ),
    "a-class-its-helper-names": (
        "    if YES:\n        x = hidden_and_named(Unlike)\n",
        "line {2}",
    ),
    "a-name-of-the-module": (
        "    if YES:\n        x = Make()\n    else:\n        x = SHARED\n",
        "line {4}",
    ),
    "a-helper-of-what-it-is-given": (
        "    if YES:\n        x = Make()\n    else:\n        x = same(Unlike())\n",
        "line {4}",
    ),
    "helpers-of-each-other": (
        "    if YES:\n        x = Make()\n    else:\n        x = ping()\n",
        "line {4}",
    ),
    "a-helper-s-value": ("    x = three()\n    if YES:\n        x = Make()\n", "line {1}"),
    "a-class-its-helper-imports": ("    if YES:\n        x = imported()\n", "line {2}"),
    "a-helper-on-one-line": (
        "    if YES:\n        x = Make()\n    else:\n        x = of(Unlike)\n",
        "line {4}",
    ),
    "a-copy": (
        "    if YES:\n        x = Make()\n    else:\n        x = copy.copy(Unlike())\n",
        "line {4}",
    ),
    "a-star": ("    if YES:\n        x, *rest = [Make()]\n", "line {2}"),
    "an-item-by-another-name": (
        "    made = [Make()]\n    if YES:\n        first = made[0]\n        x = first\n",
        "line {3}",
    ),
    "a-star-of-a-list": (
        "    made = [Unlike()]\n    if YES:\n        x = Make()\n    else:\n"
        "        x, z = [*made, Take()]\n",
        "line {5}",
    ),
    "one-or-one-that-is-not-read": (
        "    z = Take()\n    x = Make() if YES else same(Unlike())\n",
        "line {2}",
    ),
    "one-that-is-not-read-or-one": ("    x = same(Unlike()) if NO else Make()\n", "line {1}"),
    "with-as": ("    with nullcontext(Make()) as x:\n        pass\n", "line {1}"),
    "capture": ("    match Make():\n        case x:\n            pass\n", "line {1}"),
    "an-item": ("    made = [Make()]\n    x = made[0]\n", "line {2}"),
    "loop-over-a-list": ("    made = [Make()]\n    for x in made:\n        pass\n", "line {2}"),
    "two-lines": (
        "    if YES:\n        x, z = both()\n    else:\n        x = SHARED\n",
        "lines {2} and {4}",
    ),
    "one-of-two-lines": (
        "    if NO:\n        x, z = both()\n    if YES:\n        x = Make()\n",
        "line {2}",
    ),
    "text-that-is-run": ('    if YES:\n        x = eval("Make()")\n', ""),
    "an-import-that-is-a-call": ('    if YES:\n        x = __import__("others").Far()\n', ""),
}

PORTS = {
    "port": {
        "from_port": {"type": "actor", "actor": "x", "port": "X"},
        "to_port": {"type": "actor", "actor": "y", "port": "Y"},
    },
    "object": {
        "source": {"type": "actor", "actor": "x", "port": "X"},
        "target": {"type": "actor", "actor": "y", "port": "Y"},
    },
}
FORMS = {
    **PORTS,
    "expression": {"from_expr": "x.X", "to_expr": "y.Y"},
    "id": {"sourceId": "n:x:p:X", "targetId": "n:y:p:Y"},
}


@pytest.fixture
def file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    (tmp_path / "others.py").write_text(OTHERS, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(__import__("sys").modules, "others", raising=False)
    return tmp_path / "flow.py"


def _ask(file: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(file), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _said(reply: Any) -> list[str]:
    """What the reply says of the ports it wrote."""
    warnings = (reply.diagnostic or {}).get("warnings", [])
    return [w["message"] for w in warnings if w["code"] == "port_not_read"]


def _edges(file: Path) -> int:
    """The connections of the workflow, built as a run builds it."""
    workflow = _find_workflows(_load_module(str(file)))["flow"]
    graph = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]
    return len(graph["edges"])


# ── Where the class is read ────────────────────────────────────────────


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", READ)
def test_the_port_of_a_node_made_in_a_block_is_written_by_its_attribute(
    file: Path, made: str, form: str
) -> None:
    text = HEAD + READ[made]
    file.write_text(text, encoding="utf-8")

    check = _ask(file, "checkConnection", **FORMS[form])
    assert (check.status, _said(check)) == ("ok", []), check.message
    assert (check.diagnostic["sourceExpr"], check.diagnostic["targetExpr"]) == ("x.A", "y.B")
    assert file.read_text(encoding="utf-8") == text

    reply = _ask(file, "connect", **FORMS[form])
    assert (reply.status, _said(reply)) == ("ok", []), reply.message
    assert file.read_text(encoding="utf-8") == text + "    connect(x.A, y.B)\n"
    assert _edges(file) == 1
    again = _ask(file, "connect", **FORMS[form])
    assert again.diagnostic["code"] == "duplicate_connection"


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("made", READ)
def test_a_connection_of_a_node_made_in_a_block_is_deleted_and_made_again(
    file: Path, made: str, form: str
) -> None:
    text = HEAD + READ[made]
    file.write_text(text + "    connect(x.A, y.B)\n", encoding="utf-8")
    ends = FORMS[form]
    if form == "object":  # `deleteEdge` takes a port as `from_port` alone.
        ends = PORTS["port"]
    assert _ask(file, "deleteEdge", **ends).status == "ok"
    assert file.read_text(encoding="utf-8") == text
    assert _ask(file, "connect", **ends).status == "ok"
    assert _edges(file) == 1


@pytest.mark.parametrize("made", ["if", "for", "try", "match", "alias"])
def test_an_input_of_a_node_made_in_a_block_is_written_by_its_attribute(
    file: Path, made: str
) -> None:
    text = HEAD.replace("    y = Take()\n", "    y = Make()\n")
    file.write_text(text + READ[made].replace("Make()", "Take()"), encoding="utf-8")
    ends = {"from_port": PORTS["port"]["to_port"] | {"port": "X"}}
    ends["to_port"] = PORTS["port"]["from_port"] | {"port": "Y"}
    assert _ask(file, "connect", **ends).status == "ok"
    assert file.read_text(encoding="utf-8").endswith("    connect(y.A, x.B)\n")
    assert _edges(file) == 1


@pytest.mark.parametrize(
    ("op", "args", "line"),
    [
        ("createIf", {"name": "c", "condition_expr": "x.X"}, "    c = wfpy.if_(x.A)\n"),
        ("createLoop", {"name": "c", "iterable_expr": "x.X"}, "    c = wfpy.loop(x.A)\n"),
        ("wrapInIf", {"node_names": ["y"], "condition_expr": "x.X"}, "    if_1 = wfpy.if_(x.A)\n"),
        (
            "wrapInLoop",
            {"node_names": ["y"], "iterable_expr": "x.X"},
            "    loop_1 = wfpy.loop(x.A)\n",
        ),
    ],
)
def test_a_construct_reads_the_port_of_a_node_made_in_a_block(
    file: Path, op: str, args: dict[str, Any], line: str
) -> None:
    text = HEAD.replace("import copy\n", "import copy\n\nimport wfpy\n") + READ["if"]
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **args)
    assert reply.status == "ok", reply.message
    assert line in file.read_text(encoding="utf-8")


@pytest.mark.parametrize("made", ["if", "not-read"])
def test_a_construct_with_a_value_takes_no_port_of_such_a_node(file: Path, made: str) -> None:
    """The port is written by its attribute, or warned of, and the construct
    reads one source: what is refused is the pair the line would say."""
    text = HEAD.replace("import copy\n", "import copy\n\nimport wfpy\n")
    text += (
        READ["if"] if made == "if" else NOT_READ["helper-of-two"][0]
    ) + "    c = wfpy.if_(True)\n"
    file.write_text(text, encoding="utf-8")
    for op in ("checkConnection", "connect"):
        reply = _ask(file, op, from_expr="x.X", to_expr="c.cond")
        assert (reply.status, (reply.diagnostic or {}).get("code")) == ("error", "two_sources")
        assert ("x.A" if made == "if" else "x.X") in reply.message
        assert "warnings" not in (reply.diagnostic or {})
    assert file.read_text(encoding="utf-8") == text


def test_a_word_that_is_no_port_of_the_class_is_refused_as_for_any_node(file: Path) -> None:
    file.write_text(HEAD + READ["if"], encoding="utf-8")
    ends = {**PORTS["port"], "from_port": {"type": "actor", "actor": "x", "port": "Nope"}}
    for op in ("checkConnection", "connect"):
        reply = _ask(file, op, **ends)
        assert (reply.status, reply.message) == ("error", "'Make' has no port 'Nope'")
    assert file.read_text(encoding="utf-8") == HEAD + READ["if"]


# ── Where it is not ────────────────────────────────────────────────────

USE = (
    "The line says 'x.X'. If the class writes that port with another word, the line fails "
    "or connects another port: use that word."
)


@pytest.mark.parametrize("form", PORTS)
@pytest.mark.parametrize("made", NOT_READ)
def test_a_port_of_a_class_that_is_not_read_is_written_as_given_and_said(
    file: Path, made: str, form: str
) -> None:
    body, where = NOT_READ[made]
    first = len(HEAD.splitlines())
    for down in range(1, 6):
        where = where.replace(f"{{{down}}}", str(first + down))
    said = f"wfpy cannot read how 'x' is made{f' ({where})' if where else ''}. " + USE
    file.write_text(HEAD + body, encoding="utf-8")

    check = _ask(file, "checkConnection", **PORTS[form])
    assert (check.status, _said(check)) == ("ok", [f"Can be connected, but {said}"])
    assert file.read_text(encoding="utf-8") == HEAD + body
    reply = _ask(file, "connect", **PORTS[form])
    assert (reply.status, _said(reply)) == ("ok", [f"Connected, but {said}"])
    assert file.read_text(encoding="utf-8") == HEAD + body + "    connect(x.X, y.B)\n"
    warning = next(w for w in reply.diagnostic["warnings"] if w["code"] == "port_not_read")
    assert warning["name"] == "x"
    if where:
        assert f"line {warning['line']}" in where.replace("lines", "line")
    else:
        assert "line" not in warning


@pytest.mark.parametrize("form", PORTS)
def test_a_class_with_no_such_port_did_not_make_the_node(file: Path, form: str) -> None:
    text = HEAD + "    if YES:\n        x = Make()\n    else:\n        x = Take()\n"
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, "connect", **PORTS[form])
    assert (reply.status, _said(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8") == text + "    connect(x.A, y.B)\n"
    assert _edges(file) == 1


def test_a_value_a_block_gives_the_name_says_nothing_of_its_node(file: Path) -> None:
    below = "    if NO:\n        x = 3\n"
    file.write_text(HEAD + "    x = Make()\n" + below, encoding="utf-8")
    reply = _ask(file, "connect", **PORTS["port"])
    assert (reply.status, _said(reply)) == ("ok", [])
    text = HEAD + "    x = Make()\n    connect(x.A, y.B)\n" + below
    assert file.read_text(encoding="utf-8") == text
    assert _edges(file) == 1


def test_a_helper_is_given_the_class_by_a_name_another_class_has(file: Path) -> None:
    text = HEAD + "    if YES:\n        x = hidden(Unlike)\n"
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, "connect", **PORTS["port"])
    assert (reply.status, _said(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8") == text + "    connect(x.Z, y.B)\n"
    assert _edges(file) == 1


def test_a_nested_workflow_made_in_a_block_has_its_port_by_its_name(file: Path) -> None:
    text = HEAD + "    if YES:\n        x = child()\n"
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, "connect", **PORTS["port"])
    assert (reply.status, _said(reply)) == ("ok", [])
    assert file.read_text(encoding="utf-8") == text + "    connect(x.X, y.B)\n"
    assert _edges(file) == 1


def test_both_ends_are_said(file: Path) -> None:
    text = HEAD.replace("    y = Take()\n", "    made = [Take()]\n    y = made[0]\n")
    file.write_text(text + NOT_READ["helper-of-two"][0], encoding="utf-8")
    said = _said(_ask(file, "connect", **PORTS["port"]))
    assert [words[: words.index(" is made")] for words in said] == [
        "Connected, but wfpy cannot read how 'x'",
        "Connected, but wfpy cannot read how 'y'",
    ]


def test_a_class_of_an_installed_package_is_not_read(file: Path) -> None:
    file.with_name("others.py").unlink()
    text = HEAD + READ["class-of-another-file"]
    file.write_text(text, encoding="utf-8")
    line = len(text.splitlines())
    assert _said(_ask(file, "connect", **PORTS["port"])) == [
        f"Connected, but wfpy cannot read every port of 'x', made by 'Far' (line {line}). " + USE
    ]


def test_a_class_that_computes_a_name_is_said(file: Path) -> None:
    text = HEAD + "    if YES:\n        x = Computed()\n    else:\n        x = Far()\n"
    file.write_text(text, encoding="utf-8")
    line = len(text.splitlines()) - 2
    assert _said(_ask(file, "connect", **PORTS["port"])) == [
        f"Connected, but wfpy cannot read every port of 'x', made by 'Computed' (line {line}). "
        + USE
    ]


@pytest.mark.parametrize("form", PORTS)
def test_two_classes_that_write_a_port_otherwise_are_said_with_their_words(
    file: Path, form: str
) -> None:
    """Both words are known: the reply says them, and following it gives a
    file that builds, whichever branch runs."""
    text = HEAD + "    if YES:\n        x = Make()\n    else:\n        x = Unlike()\n"
    file.write_text(text, encoding="utf-8")
    first = len(HEAD.splitlines())
    said = (
        f"'X' is 'x.A' for Make (line {first + 2}) and 'x.Z' for Unlike (line {first + 4}), and "
        "the line says 'x.X'. Put one connection below each of those lines instead, with its "
        "own word."
    )
    check = _ask(file, "checkConnection", **PORTS[form])
    assert (check.status, _said(check)) == ("ok", [f"Can be connected, but {said}"])
    reply = _ask(file, "connect", **PORTS[form])
    assert (reply.status, _said(reply)) == ("ok", [f"Connected, but {said}"])
    assert file.read_text(encoding="utf-8") == text + "    connect(x.X, y.B)\n"

    for word in ("YES = True", "YES = False"):
        followed = text.replace("x = Make()\n", "x = Make()\n        connect(x.A, y.B)\n")
        followed += "        connect(x.Z, y.B)\n"
        file.write_text(followed.replace("YES = True", word), encoding="utf-8")
        assert _edges(file) == 1


def test_two_classes_a_helper_makes_are_said_to_need_a_line_each(file: Path) -> None:
    opens = "def of(kind)"
    helper = "def either(one):\n    if one:\n        node = Make()\n    else:\n"
    helper += "        node = Unlike()\n    return node\n\n\n"
    text = HEAD.replace(opens, helper + opens) + "    x = either(YES)\n"
    file.write_text(text, encoding="utf-8")
    line = len(text.splitlines())
    assert _said(_ask(file, "connect", **PORTS["port"])) == [
        f"Connected, but 'X' is 'x.A' for Make (line {line}) and 'x.Z' for Unlike (line {line}), "
        "and the line says 'x.X'. Make each node on a line of its own. Put one connection below "
        "each of those lines instead, with its own word."
    ]


def test_one_or_the_other_class_is_said_with_both_words(file: Path) -> None:
    text = HEAD + "    x = Make() if YES else Unlike()\n"
    file.write_text(text, encoding="utf-8")
    line = len(text.splitlines())
    assert _said(_ask(file, "connect", **PORTS["port"])) == [
        f"Connected, but 'X' is 'x.A' for Make (line {line}) and 'x.Z' for Unlike (line {line}), "
        "and the line says 'x.X'. Make each node on a line of its own. Put one connection below "
        "each of those lines instead, with its own word."
    ]


def test_a_node_a_function_of_the_body_makes_is_not_read(file: Path) -> None:
    body = "    x = None\n\n    def make():\n        nonlocal x\n        x = Make()\n\n    make()\n"
    file.write_text(HEAD + body, encoding="utf-8")
    assert _said(_ask(file, "checkConnection", **PORTS["port"])) == [
        "Can be connected, but wfpy cannot read how 'x' is made. " + USE
    ]


#: A class whose source does not tell every port the run has: `T` has `More`.
MORE = {
    "written-twice-in-a-try": """
try:
    import others

    @task
    class T:
        class Ports:
            Out = Port[str](direction="out")
            More = Port[str](direction="out")

        def action(self) -> str:
            raise NotImplementedError
except ImportError:

    @task
    class T:
        class Ports:
            Out = Port[str](direction="out")

        def action(self) -> str:
            raise NotImplementedError
""",
    "written-twice-in-an-if": """
if "":
    pass
elif "a":

    @task
    class T:
        class Ports:
            Out = Port[str](direction="out")
            More = Port[str](direction="out")

        def action(self) -> str:
            raise NotImplementedError
else:

    @task
    class T:
        class Ports:
            Out = Port[str](direction="out")

        def action(self) -> str:
            raise NotImplementedError
""",
    "a-decorator": """
def wide(cls):
    cls.Ports.More = Port[str](direction="out")
    return cls


@task
@wide
class T:
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError
""",
    "a-base-that-changes-its-subclasses": """
class Wide:
    def __init_subclass__(cls):
        cls.Ports.More = Port[str](direction="out")


@task
class T(Wide):
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError
""",
    "a-metaclass": """
class Wide(type):
    def __new__(mcs, name, bases, body):
        body["Ports"].More = Port[str](direction="out")
        return super().__new__(mcs, name, bases, body)


@task
class T(metaclass=Wide):
    class Ports:
        Out = Port[str](direction="out")

    def action(self) -> str:
        raise NotImplementedError
""",
}


@pytest.mark.parametrize("form", FORMS)
@pytest.mark.parametrize("above", ["if YES:", "for _ in range(1):"], ids=["if", "for"])
@pytest.mark.parametrize("told", MORE)
def test_a_port_the_source_may_not_show_is_written_as_given_and_said(
    file: Path, told: str, above: str, form: str
) -> None:
    """The run has the port, and the editor shows it: no edit is refused for
    what the source does not tell."""
    head, workflow = HEAD.split("@workflow", 1)
    text = f"{head}{MORE[told]}\n\n@workflow{workflow}    {above}\n        x = T()\n"
    file.write_text(text, encoding="utf-8")
    ends = json.loads(json.dumps(FORMS[form]).replace('"X"', '"More"').replace("x.X", "x.More"))
    if form == "id":
        ends["sourceId"] = "n:x:p:More"

    check = _ask(file, "checkConnection", **ends)
    reply = _ask(file, "connect", **ends)

    line = len(text.splitlines())
    assert (check.status, reply.status) == ("ok", "ok"), reply.message
    assert _said(reply) == [
        f"Connected, but wfpy cannot read every port of 'x', made by 'T' (line {line}). "
        + USE.replace("x.X", "x.More")
    ]
    assert _said(check) == [_said(reply)[0].replace("Connected", "Can be connected")]
    assert file.read_text(encoding="utf-8") == text + "    connect(x.More, y.B)\n"
    assert _edges(file) == 1


@pytest.mark.parametrize("beside", ["x, z = both()", "x = Computed()"])
def test_a_word_one_class_lacks_and_another_may_have_is_not_refused(
    file: Path, beside: str
) -> None:
    text = HEAD + f"    if YES:\n        x = Make()\n    else:\n        {beside}\n"
    file.write_text(text, encoding="utf-8")
    ends = {**PORTS["port"], "from_port": {"type": "actor", "actor": "x", "port": "More"}}
    reply = _ask(file, "connect", **ends)
    assert reply.status == "ok", reply.message
    (said,) = _said(reply)
    assert said.startswith("Connected, but wfpy cannot read ") and "says 'x.More'" in said


CONTROLS = {
    "createIf": {"name": "c", "condition_expr": "x.X"},
    "createLoop": {"name": "c", "iterable_expr": "x.X"},
    "wrapInIf": {"node_names": ["y"], "condition_expr": "x.X"},
    "wrapInLoop": {"node_names": ["y"], "iterable_expr": "x.X"},
}


@pytest.mark.parametrize("op", CONTROLS)
def test_a_construct_of_a_port_that_is_not_read_is_said(file: Path, op: str) -> None:
    text = HEAD.replace("import copy\n", "import copy\n\nimport wfpy\n")
    text += NOT_READ["helper-of-two"][0]
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **CONTROLS[op])
    did = "Added" if op.startswith("create") else "Wrapped"
    after = file.read_text(encoding="utf-8")
    line = after.splitlines().index("    x, z = both()") + 1
    assert reply.status == "ok", reply.message
    assert _said(reply) == [f"{did}, but wfpy cannot read how 'x' is made (line {line}). " + USE]
    assert "(x.X)\n" in after


def test_a_condition_changed_to_a_port_is_written_as_a_new_one(file: Path) -> None:
    text = HEAD.replace("import copy\n", "import copy\n\nimport wfpy\n")
    for made, port, said in ((READ["if"], "x.A", 0), (NOT_READ["helper-of-two"][0], "x.X", 1)):
        file.write_text(text + made + "    c = wfpy.if_(True)\n", encoding="utf-8")
        args = {"entity": "c", "parameterName": "condition", "newValue": "x.X"}
        reply = _ask(file, "updateNodeParameter", **args)
        assert reply.status == "ok", reply.message
        assert file.read_text(encoding="utf-8").endswith(f"    c = wfpy.if_({port})\n")
        assert len(_said(reply)) == said
        assert all(text.startswith("Changed, but wfpy cannot read ") for text in _said(reply))


#: The head of a file that imports none of the names an edit adds, and the
#: lines that make `x`, by what they are.
HEADS = {
    "its-own-import": ("import copy\n", "import copy\n\nimport wfpy\n"),
    "a-docstring": ("import copy\n", '"""A file.\n\nOf mine."""\n\nimport copy\n\nimport wfpy\n'),
    "many-lines": (
        "from wfpy import Port, action, task, workflow\n",
        "import wfpy\nfrom wfpy import (\n    Port,  # a port\n    action,\n"
        "    task,\n    workflow,\n)\n",
    ),
}
MADE_AT = {
    "two-branches": "    if YES:\n        x = Make()\n    else:\n        x = Unlike()\n",
    "an-item": "    made = [Make()]\n    x = made[0]\n",
    "a-computed-word": "    for _ in range(1):\n        x = Computed()\n",
}


@pytest.mark.parametrize("op", ["connect", *CONTROLS])
@pytest.mark.parametrize("made", MADE_AT)
@pytest.mark.parametrize("head", HEADS)
def test_a_line_that_is_said_is_one_of_the_file_as_the_edit_leaves_it(
    file: Path, head: str, made: str, op: str
) -> None:
    """The edit adds an import above it, or moves a node from above it."""
    text = HEAD.replace("action, connect, task", "action, task").replace(
        "connect(", "wfpy.connect("
    )
    text = text.replace(*HEADS[head]) + MADE_AT[made] + "    last = Take()\n"
    file.write_text(text, encoding="utf-8")
    reply = _ask(file, op, **(PORTS["port"] if op == "connect" else CONTROLS[op]))
    assert reply.status == "ok", reply.message
    lines = file.read_text(encoding="utf-8").splitlines()
    assert lines != text.splitlines()
    warned = [w for w in reply.diagnostic["warnings"] if w["code"] == "port_not_read"]
    assert len(warned) == 1
    said = [int(n) for n in re.findall(r"line (\d+)", warned[0]["message"])]
    makes = [n for n, line in enumerate(lines, 1) if re.match(r" +x = ", line)]
    assert (said, warned[0]["line"]) == (makes, makes[0])


def test_a_node_that_is_drawn_is_not_doubted(file: Path) -> None:
    """Another node of its class has the port written: the file's own word."""
    file.with_name("others.py").unlink()
    text = HEAD + "    x = Far()\n    first = Far()\n    y2 = Take()\n    connect(first.A, y2.B)\n"
    file.write_text(text, encoding="utf-8")
    ends = {**PORTS["port"], "from_port": {"type": "actor", "actor": "x", "port": "A"}}
    reply = _ask(file, "connect", **ends)
    assert (reply.status, reply.diagnostic) == ("ok", None)
    assert file.read_text(encoding="utf-8") == text + "    connect(x.A, y.B)\n"


@pytest.mark.parametrize("form", ["expression", "id"])
def test_an_expression_is_written_as_its_caller_gives_it(file: Path, form: str) -> None:
    body = NOT_READ["helper-of-two"][0]
    file.write_text(HEAD + body, encoding="utf-8")
    ends = {key: value.replace("X", "A").replace("Y", "B") for key, value in FORMS[form].items()}
    reply = _ask(file, "connect", **ends)
    assert (reply.status, reply.diagnostic) == ("ok", None)
    assert file.read_text(encoding="utf-8") == HEAD + body + "    connect(x.A, y.B)\n"
    assert _edges(file) == 1


def test_a_word_the_workflow_writes_already_is_not_doubted(file: Path) -> None:
    body = "    y2 = Take()\n    x, z = both()\n    if YES:\n        connect(x.A, y2.B)\n"
    file.write_text(HEAD + body, encoding="utf-8")
    ends = {**PORTS["port"], "from_port": {"type": "actor", "actor": "x", "port": "A"}}
    reply = _ask(file, "connect", **ends)
    assert (reply.status, reply.diagnostic) == ("ok", None)
    assert _edges(file) == 2


# ── The file runs ──────────────────────────────────────────────────────

AGENTS = """from wfpy import Port, action, agent, connect, task, workflow

ASK = True


@agent(prompt="Answer.", transport="mock", mock_outputs={"The Answer": "forty-two"})
class Asker:
    class Ports:
        Q = Port[str](name="The Question", direction="in")
        A = Port[str](name="The Answer", direction="out")


@task
class Shout:
    class Ports:
        Said = Port[str](name="Text", direction="in")
        Loud = Port[str](name="LOUD", direction="out")

    @action(consumes={"Text": 1}, produces={"LOUD": 1})
    def go(self, text: str) -> str:
        return text.upper()


@workflow(inputs={"Ask": str}, outputs={"Reply": str})
def flow() -> None:
    if ASK:
        asker = Asker()
    for _ in range(1):
        shout = Shout()
"""


def test_the_connections_an_editor_draws_between_such_nodes_run(
    file: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    file.write_text(AGENTS, encoding="utf-8")

    def port(node: str, name: str) -> dict[str, str]:
        return {"type": "actor", "actor": node, "port": name}

    def own(name: str) -> dict[str, str]:
        return {"type": "workflow", "name": name}

    for source, target in (
        (own("Ask"), port("asker", "The Question")),
        (port("asker", "The Answer"), port("shout", "Text")),
        (port("shout", "LOUD"), own("Reply")),
    ):
        reply = _ask(file, "connect", from_port=source, to_port=target)
        assert (reply.status, _said(reply)) == ("ok", [])
    out = file.parent / "runs"
    args = ["run", str(file), "-i", "Ask=six times seven", "--out-dir", str(out)]
    monkeypatch.setattr("sys.argv", ["wfpy", *args])
    main()
    capsys.readouterr()
    (record,) = out.rglob("run.wf-run.json")
    assert json.loads(record.read_text(encoding="utf-8"))["outputs"] == {"Reply": ["FORTY-TWO"]}
