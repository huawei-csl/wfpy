"""A connection goes from a port that gives to one that takes, of one type.

What wfpy refuses of a ``connect()``, beside a second producer into one port
(``tests/test_a_port_has_one_producer.py``): a port on the wrong side, a port
of the workflow that it does not declare, two nodes of two branches of an
``if_`` or of two loops, two types or two extensions that do not go together,
and two ports connected twice. The rules are in ``wfpy._connection_rules``, and
one table holds every reading to them: a run, the sidecar's drawing, the drawing
of ``wfpy plan --best-effort``, the drawing of a file that does not import, and
the sidecar's ``connect`` and ``checkConnection`` in each form of an end.

Before, a run checked none of them: a value that went the wrong way was lost,
or came as another type, and the workflow ended as if it had worked.
"""

from __future__ import annotations

import dataclasses
import warnings
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._connection_rules import CONNECTION_CODES
from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _load_module
from wfpy.graph import ConnectionRefused
from wfpy.partial import build_partial_graph
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """\
from pathlib import Path

from wfpy import File, Port, Resource, action, connect, if_, loop, task, workflow
from wfpy import File as Document

OUT = "out"
SVG = ".svg"


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
        Both = Port[str](direction="inout")
        Data = Port[str]()
        Result = Port[str]()

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value


@task
class Gives:
    class Ports:
        In = Port[str](direction="in")
        Whole = Port[int](direction="out")
        Real = Port[float](direction="out")
        Flag = Port[bool](direction="out")
        Open = Port[object](direction="out")
        Maybe = Port["int | None"](direction="out")
        Texts = Port[list[str]](direction="out")
        Folder = Port[Resource(kind="folder")](direction="out")
        Page = Port[File](direction="out")
        Png = Port[File(ext=".png")](direction="out")
        Loud = Port[Document](direction="out", ext=".PNG")
        Json = Port[File](direction="out", ext=".json")
        Bare = Port[File](direction="out", ext="json")
        Report = Port[File](direction="out", ext=".report.JSON")
        Ajson = Port[File](direction="out", ext=".ajson")
        Untyped = Port[None](direction="out")

    @action(consumes={"In": 1}, produces={"Whole": 1})
    def go(self, value):
        return 1


@task
class Unread:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")
        Named = Port[str](direction=OUT)
        Svg = Port[File](direction="out", ext=SVG)

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value


@task
class Takes:
    class Ports:
        Whole = Port[int](direction="in")
        Real = Port[float](direction="in")
        Texts = Port[list[str]](direction="in")
        Wholes = Port[list[int]](direction="in")
        Page = Port[File](direction="in")
        Json = Port[File](direction="in", ext=".json")
        Report = Port[File](direction="in", ext=".report.json")
        Untyped = Port[None](direction="in")
        Png = Port[Document(ext=".png")](direction="in")
        Where = Port[Path](direction="in")
        Text = Port[str](direction="in")

    def action(self, Text):
        pass


@workflow(inputs={"X": str, "Doc": File(ext=".md")}, outputs={"Y": str, "Pic": File(ext=".png")})
def child():
    inside = Up()
    connect("X", inside.In)
    connect(inside.Out, "Y")


def make():
    made = Up()
    return made


@workflow(
    inputs={"A": str, "N": int, "Doc": File(ext=".md")},
    outputs={"Out": str, "Num": int, "Pic": File(ext=".png")},
)
def flow():
    a, b, g, t, c, u = Up(), Up(), Gives(), Takes(), child(), Unread()
    i, each, other = if_(True), loop([1]), loop([2])
    with i.then:
        yes = Up()
        j = if_(True)
        with j.then:
            deep = Up()
    with i.else_:
        no = Up()
        inner = loop([1])
    with each:
        one = Up()
    with other:
        two = Up()
"""

SOURCE, TARGET = "invalid_source_direction", "invalid_target_direction"
UNDECLARED, SCOPE = "port_not_declared", "cross_scope_disallowed"
TYPE, TWICE = "type_mismatch", "duplicate_connection"
ONE_TYPE = "Give the two ports one type, or put a node between them that converts the value."
ONE_EXTENSION = "Declare the same extension on both ports, or leave one of them without."


@dataclasses.dataclass(frozen=True)
class Row:
    """A connection that is refused: its two ends as ``connect()`` writes them,
    the code, and the words, ``SEE`` for where it is written."""

    source: str
    target: str
    code: str
    words: str

    @property
    def node(self) -> str:
        """The node of the drawing the error is on: the one it goes into."""
        owner, _, _port = self.target.rpartition(".")
        return owner or f"wf:output:{self.target.strip(chr(34))}"


def _types(source: str, target: str, gives: str, takes: str, cure: str = ONE_TYPE) -> Row:
    words = f"{source} cannot go into {target}: it gives {gives}, and {target} takes {takes}."
    return Row(source, target, TYPE, f"{words}SEE {cure}")


def _extensions(source: str, one: str, target: str, other: str) -> Row:
    words = f"{source} ({one}) cannot go into {target} ({other}): "
    words += f"{target} takes files whose name ends in {other}."
    return Row(source, target, TYPE, f"{words}SEE {ONE_EXTENSION}")


def _scopes(source: str, target: str) -> Row:
    one, other = source.split(".")[0], target.split(".")[0]
    return Row(
        source,
        target,
        SCOPE,
        f"{source} cannot go into {target}: {one} and {other} are in different if_ branches or "
        "loops.SEE One may run without the other. Connect each to a node outside both.",
    )


_GIVES_OF_UP = "a.Out, a.Both or a.Result"

REFUSED = {
    "an input into an input": Row(
        "a.In",
        "b.In",
        SOURCE,
        f"a.In cannot give a value: it is an input of a.SEE Use {_GIVES_OF_UP}.",
    ),
    "an output into an output": Row(
        "a.Out",
        "b.Out",
        TARGET,
        "b.Out cannot take a value: it is an output of b.SEE Use b.In, b.Both or b.Data.",
    ),
    "both ends the wrong way round": Row(
        "b.In",
        "a.Out",
        SOURCE,
        "The two ends are the wrong way round: b.In takes a value and a.Out gives one.SEE "
        "Write connect(a.Out, b.In).",
    ),
    "an input of the workflow as a target": Row(
        "a.Out",
        '"A"',
        TARGET,
        '"A" cannot take a value: it is an input of the workflow.SEE Use "Out", "Num" or "Pic".',
    ),
    "an output of the workflow as a source": Row(
        '"Out"',
        "a.In",
        SOURCE,
        '"Out" cannot give a value: it is an output of the workflow.SEE Use "A", "N" or "Doc".',
    ),
    "an output of a nested workflow as a target": Row(
        "a.Out",
        "c.Y",
        TARGET,
        "c.Y cannot take a value: it is an output of c.SEE Use c.X or c.Doc.",
    ),
    "an input of a nested workflow as a source": Row(
        "c.X", "a.In", SOURCE, "c.X cannot give a value: it is an input of c.SEE Use c.Y or c.Pic."
    ),
    "an iter as a source": Row(
        "each.iter",
        "a.In",
        SOURCE,
        "each.iter cannot give a value: it is an input of each.SEE Use each.item.",
    ),
    "a cond as a source": Row(
        "i.cond",
        "a.In",
        SOURCE,
        "i.cond cannot give a value: it is an input of i.SEE Use i.result.",
    ),
    "a loop's item as a target": Row(
        "a.Out",
        "each.item",
        TARGET,
        "each.item cannot take a value: it is an output of each.SEE Use each.iter.",
    ),
    "a port of no direction, against its name": Row(
        "a.Data",
        "b.In",
        SOURCE,
        "a.Data cannot give a value: by its name it is an input of a.SEE It declares no "
        'direction. If it gives one, write direction="out" where the port is declared.',
    ),
    "an output by its name, as a target": Row(
        "a.Out",
        "b.Result",
        TARGET,
        "b.Result cannot take a value: by its name it is an output of b.SEE It declares no "
        'direction. If it takes one, write direction="in" where the port is declared.',
    ),
    "an output the workflow does not have": Row(
        "a.Out",
        '"Nope"',
        UNDECLARED,
        'The workflow has no output "Nope".SEE It has "Out", "Num" and "Pic". '
        'Connect one it has, or add "Nope" to outputs=.',
    ),
    "an input the workflow does not have": Row(
        '"Nope"',
        "a.In",
        UNDECLARED,
        'The workflow has no input "Nope".SEE It has "A", "N" and "Doc". '
        'Connect one it has, or add "Nope" to inputs=.',
    ),
    "one branch into the other": _scopes("yes.Out", "no.In"),
    "a branch in a branch into the other": _scopes("deep.Out", "no.In"),
    "one loop into another": _scopes("one.Out", "two.In"),
    "a branch into a loop": _scopes("yes.Out", "two.In"),
    "a branch into a construct of the other": _scopes("yes.Out", "inner.iter"),
    "a construct of a branch into the other": _scopes("inner.item", "yes.In"),
    "a text into a number": _types("a.Out", "t.Whole", "str", "int"),
    "a number into a text": _types("g.Whole", "a.In", "int", "str"),
    "a real into a whole number": _types("g.Real", "t.Whole", "float", "int"),
    "a bool into a whole number": _types("g.Flag", "t.Whole", "bool", "int"),
    "a bool into a real number": _types("g.Flag", "t.Real", "bool", "float"),
    "a list into one of other items": _types("g.Texts", "t.Wholes", "list[str]", "list[int]"),
    "a list into an item": _types("g.Texts", "a.In", "list[str]", "str"),
    "an optional number into a text": _types("g.Maybe", "a.In", "int | None", "str"),
    "a text into a file": _types(
        *("a.Out", "t.Page", "str", "File"),
        "If it is the path of a file, declare a.Out as a File too.",
    ),
    "a text into a path": _types(
        *("a.Out", "t.Where", "str", "Path"),
        "If it is the path of a file, declare a.Out as a File too.",
    ),
    "a folder into a file": _types("g.Folder", "t.Page", 'Resource(kind="folder")', "File"),
    "an input of the workflow of another type": _types('"N"', "a.In", "int", "str"),
    "an output of the workflow of another type": _types("a.Out", '"Num"', "str", "int"),
    "an input of the workflow into its output": _types('"A"', '"Num"', "str", "int"),
    "an input of a nested workflow of another type": _types("g.Whole", "c.X", "int", "str"),
    "an output of a nested workflow of another type": _types("c.Y", "t.Whole", "str", "int"),
    "two extensions": _extensions("g.Png", ".png", "t.Json", ".json"),
    "two extensions, one by ext=": _extensions("g.Loud", ".PNG", "t.Json", ".json"),
    "an extension of an input of the workflow": _extensions('"Doc"', ".md", "t.Json", ".json"),
    "an extension of an output of the workflow": _extensions('"Doc"', ".md", '"Pic"', ".png"),
    "an extension of an input of a nested workflow": _extensions("g.Png", ".png", "c.Doc", ".md"),
    "an extension of an output of a nested workflow": _extensions(
        "c.Pic", ".png", "t.Json", ".json"
    ),
    "an extension into one that ends in it": _extensions(
        "g.Json", ".json", "t.Report", ".report.json"
    ),
    "an extension without its dot into one that ends in it": _extensions(
        "g.Bare", ".json", "t.Report", ".report.json"
    ),
    "an extension whose last letters are another's": _extensions(
        "g.Ajson", ".ajson", "t.Json", ".json"
    ),
}

#: Two ends that go together, though something of them differs or is not said.
RIGHT = {
    "a port of both sides as a source": ("a.Both", "b.In"),
    "a port of both sides as a target": ("a.Out", "b.Both"),
    "a port of no direction by its name": ("a.Out", "b.Data"),
    "an output by its name": ("a.Result", "b.In"),
    "a direction by a name": ("u.Named", "b.In"),
    "a node into a branch": ("a.Out", "deep.In"),
    "a branch into a branch in it": ("yes.Out", "deep.In"),
    "a branch into what is outside it": ("deep.Out", "b.In"),
    "a loop's item": ("each.item", "one.In"),
    "a loop's item outside it": ("each.item", "b.In"),
    "a node into a construct in its branch": ("yes.Out", "j.cond"),
    "a loop's item outside the branch it is in": ("inner.item", "b.In"),
    "a number into a cond": ("g.Whole", "i.cond"),
    "a text into an iter": ("a.Out", "each.iter"),
    "an int into a float": ("g.Whole", "t.Real"),
    "an optional number into a number": ("g.Maybe", "t.Whole"),
    "any value into a number": ("g.Open", "t.Whole"),
    "no type into a text": ("g.Untyped", "a.In"),
    "a text into no type": ("a.Out", "t.Untyped"),
    "a file into a text": ("g.Png", "a.In"),
    "a file into a path": ("g.Page", "t.Where"),
    "one extension": ("g.Png", "t.Png"),
    "one extension in two cases": ("g.Loud", "t.Png"),
    "an extension that ends in the other": ("g.Report", "t.Json"),
    "one extension, the first written without its dot": ("g.Bare", "t.Json"),
    "an extension into none": ("g.Png", "t.Page"),
    "no extension into one": ("g.Page", "t.Json"),
    "an extension into an output of the workflow": ("g.Loud", '"Pic"'),
    "an extension of a nested workflow": ("c.Pic", "t.Png"),
    "a nested workflow into the workflow": ("c.Y", '"Out"'),
}

#: Refused by a run, and by no reading of the source, which does not tell it.
RUN_ONLY = {
    "a direction by a name": ("a.Out", "u.Named", TARGET),
    "an extension by a name": ("u.Svg", "t.Json", TYPE),
}


#: The constructs of the body that a row feeds, and how each is made.
FED = {
    "i.cond": ("if_(True), loop([1])", "if_(), loop([1])"),
    "each.iter": ("loop([1]), loop([2])", "loop(), loop([2])"),
    "j.cond": ("j = if_(True)", "j = if_()"),
    "inner.iter": ("inner = loop([1])", "inner = loop()"),
}


def _written(folder: Path, *lines: str, imports: bool = True, into: str = "") -> tuple[Path, int]:
    """``flow.py`` with ``lines`` at the end of the body, and the last one's
    line. A construct that a line feeds, or an edit that connects ``into`` it,
    has no value in its call: that would be its source already."""
    path = folder / "flow.py"
    text = HEAD
    for end, (valued, empty) in FED.items():
        if end == into or any(line.endswith(f", {end})") for line in lines):
            assert text.count(valued) == 1
            text = text.replace(valued, empty)
    text += "".join(f"    {line}\n" for line in lines)
    end = "" if imports else "\n\nimport no_module_has_this_name\n"
    path.write_text(text + end, encoding="utf-8")
    return path, len(text.splitlines())


def _built(path: Path) -> Any:
    module = _load_module(str(path))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return _build_workflow_graph(module.flow._wfpy_workflow)


def _refused(path: Path) -> ConnectionRefused:
    with pytest.raises(ConnectionRefused) as refused:
        _built(path)
    return refused.value


def _ask(path: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _drawn(path: Path) -> dict[str, Any]:
    answer = _ask(path, "exportWorkflowGraph")
    assert answer.status == "ok", answer
    graph: dict[str, Any] = answer.diagnostic["graph"]
    return graph


def _said(items: list[dict[str, Any]], key: str) -> dict[str, list[tuple[str, str, str]]]:
    """The connections refused on each item of a drawing, by the item's id:
    severity, code and words."""
    found = {
        str(item.get("id") or item.get("edgeId")): [
            (d["severity"], d["code"], d["message"])
            for d in (item.get(key) or {}).get("diagnostics") or []
            if d["code"] in CONNECTION_CODES
        ]
        for item in items
    }
    return {item: said for item, said in found.items() if said}


def _document(path: Path) -> dict[str, Any]:
    """The drawing of a file that does not import."""
    document = static_graph_document(str(path), "flow", ImportError("not imported"))
    assert document is not None
    return document


# ── Every reading says one thing ───────────────────────────────────────


@pytest.mark.parametrize("name", REFUSED)
def test_a_run_refuses_it_at_its_line(tmp_path: Path, name: str) -> None:
    row = REFUSED[name]
    path, line = _written(tmp_path, f"connect({row.source}, {row.target})")
    refused = _refused(path)
    said = row.words.replace("SEE", f" See line {line} of flow.py.")
    assert str(refused) == said
    assert (refused.code, refused.file, refused.line) == (row.code, str(path), line)
    assert told_to_the_person(refused) == said


@pytest.mark.parametrize("name", REFUSED)
def test_each_drawing_says_what_a_run_says(tmp_path: Path, name: str) -> None:
    row = REFUSED[name]
    path, line = _written(tmp_path, f"connect({row.source}, {row.target})")
    said = str(_refused(path))
    error = [("error", row.code, said)]

    graph = _drawn(path)
    # An output the workflow does not declare is drawn, for its connection.
    assert _said(graph["nodes"], "metadata") == {row.node: error}
    assert list(_said(graph["edges"], "metadata").values()) == [error]
    [edge] = [e for e in graph["edges"] if (e.get("meta") or {}).get("isErrored")]
    assert edge["meta"]["errorMessage"] == said
    assert edge["location"]["line"] == line
    assert graph["partial"] is True
    [of_the_graph] = [e for e in graph["errors"] if e["severity"] == "error"]
    assert (of_the_graph["code"], of_the_graph["message"]) == (row.code, said)
    assert of_the_graph["location"]["line"] == line

    best = build_partial_graph(str(path), "flow", _refused(path))
    path, line = _written(tmp_path, f"connect({row.source}, {row.target})", imports=False)
    for document in (best, _document(path)):
        assert document["partial"] is True
        assert (said, line) in [(e["message"], e["line"]) for e in document["errors"]]
        nodes = {n["id"]: n for n in document["graph"]["nodes"]}
        [(node, errors)] = _said(document["graph"]["nodes"], "meta").items()
        assert errors == error
        assert nodes[node]["label"] == row.node.removeprefix("wf:output:")
        assert nodes[node]["meta"]["errorMessage"] == said
        [edge] = [e for e in document["graph"]["edges"] if (e.get("meta") or {}).get("isErrored")]
        assert (edge["toNode"], edge["meta"]["errorMessage"]) == (node, said)


def _forms(source: str, target: str) -> list[dict[str, Any]]:
    """The two ends in each form a request gives them."""

    def of_a_port(end: str) -> dict[str, str]:
        owner, _, port = end.rpartition(".")
        if not owner:
            return {"type": "workflow", "name": port.strip('"')}
        if owner in ("i", "each"):
            return {"type": "control", "control": owner, "port": port}
        return {"type": "actor", "actor": owner, "port": port}

    def of_an_id(end: str) -> str:
        owner, _, port = end.rpartition(".")
        return f"n:{owner}:p:{port}" if owner else f"wf:{port.strip(chr(34))}"

    return [
        {"from_expr": source, "to_expr": target},
        {"from_port": of_a_port(source), "to_port": of_a_port(target)},
        {"sourceId": of_an_id(source), "targetId": of_an_id(target)},
    ]


@pytest.mark.parametrize("name", REFUSED)
def test_an_edit_refuses_it_in_every_form_of_an_end(tmp_path: Path, name: str) -> None:
    """In the run's words, without a line: the file does not have it yet."""
    row = REFUSED[name]
    path, _line = _written(tmp_path, into=row.target)
    before = path.read_text(encoding="utf-8")
    for ends in _forms(row.source, row.target):
        for op in ("checkConnection", "connect"):
            answer = _ask(path, op, **ends)
            assert (answer.status, answer.message) == ("error", row.words.replace("SEE", "")), ends
            assert answer.diagnostic["code"] == row.code
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("name", RIGHT)
def test_what_goes_together_is_refused_by_nothing(tmp_path: Path, name: str) -> None:
    source, target = RIGHT[name]
    path, _line = _written(tmp_path, into=target)
    before = path.read_text(encoding="utf-8")
    for ends in _forms(source, target):
        path.write_text(before, encoding="utf-8")
        answer = _ask(path, "connect", **ends)
        assert answer.status == "ok", answer.message
        after = path.read_text(encoding="utf-8")
        assert after.replace(f"    connect({source}, {target})\n", "") == before != after
    export_graph_json(_built(path))
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == _said(graph["edges"], "metadata") == {}
    assert not graph.get("partial")
    path, _line = _written(tmp_path, f"connect({source}, {target})", imports=False)
    document = _document(path)
    assert _said(document["graph"]["nodes"], "meta") == {}


@pytest.mark.parametrize("name", RUN_ONLY)
def test_what_the_source_does_not_tell_is_left_to_the_run(tmp_path: Path, name: str) -> None:
    source, target, code = RUN_ONLY[name]
    path, _line = _written(tmp_path, f"connect({source}, {target})")
    assert _refused(path).code == code
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == {}
    path, _line = _written(tmp_path)
    for ends in _forms(source, target):
        assert _ask(path, "checkConnection", **ends).status == "ok"


# ── Two ports connected twice ──────────────────────────────────────────


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("connect(a.Out, b.In)", "connect(a.Out, b.In)"),
        ('connect("A", a.In)', 'connect("A", a.In)'),
        ('connect(a.Out, "Out")', "connect(a.Out, '''Out''')"),
        ("connect(a.Out, i.cond)", "connect(a.Out, i.cond)"),
        ("connect(a.Out, b.In)", 'connect(getattr(a, "Out"), b.In)'),
        ("connect(a.Out, b.In)", "x = a; connect(x.Out, b.In)"),
        ("connect(a.Out, b.In)", "connect(target=b.In, source=a.Out)"),
    ],
)
def test_two_ports_connected_twice_are_an_error(tmp_path: Path, first: str, second: str) -> None:
    path, line = _written(tmp_path, first, second)
    said = str(_refused(path))
    source, target = first.removeprefix("connect(").removesuffix(")").split(", ")
    assert said == (
        f"{source} is already connected to {target}. See lines {line - 1} and {line} of flow.py. "
        "Only one connection can join two ports. Remove the later one."
    )
    assert _refused(path).code == TWICE and _refused(path).line == line
    error = [("error", TWICE, said)]
    graph = _drawn(path)
    node = "wf:output:Out" if target == '"Out"' else target.split(".")[0]
    assert _said(graph["nodes"], "metadata") == {node: error}
    # One edge stands for both, and is marked.
    assert list(_said(graph["edges"], "metadata").values()) == [error]
    assert [e["message"] for e in graph["errors"]] == [said]
    best = build_partial_graph(str(path), "flow", _refused(path))
    path, line = _written(tmp_path, first, second, imports=False)
    for document in (best, _document(path)):
        assert (said, line) in [(e["message"], e["line"]) for e in document["errors"]]
        assert list(_said(document["graph"]["nodes"], "meta").values()) == [error]
        [edge] = [e for e in document["graph"]["edges"] if (e.get("meta") or {}).get("isErrored")]
        assert edge["meta"]["errorMessage"] == said


@pytest.mark.parametrize(
    "written", ["connect(target=b.In, source=a.Out)", "connect(a.Out, target=b.In)"]
)
def test_the_ends_of_a_connection_may_be_given_by_their_names(tmp_path: Path, written: str) -> None:
    path, line = _written(tmp_path, written)
    _built(path)
    graph = _drawn(path)
    assert [(e["from"]["nodeId"], e["to"]["nodeId"]) for e in graph["edges"]] == [("a", "b")]
    assert _said(graph["nodes"], "metadata") == {} and not graph.get("partial")
    ends = {"from_expr": "a.Out", "to_expr": "b.In"}
    again = _ask(path, "connect", **ends)
    assert again.diagnostic["code"] == TWICE and again.diagnostic["details"]["line"] == line
    assert _ask(path, "deleteEdge", **ends).status == "ok"
    assert written not in path.read_text(encoding="utf-8")
    # The wrong way round, in the words of the same connection by its places.
    wrong = "connect(target=a.Out, source=b.In)"
    path, line = _written(tmp_path, wrong)
    said = REFUSED["both ends the wrong way round"].words.replace(
        "SEE", f" See line {line} of flow.py."
    )
    assert str(_refused(path)) == said
    assert _said(_drawn(path)["nodes"], "metadata") == {"a": [("error", SOURCE, said)]}
    best = build_partial_graph(str(path), "flow", ValueError("the body raised"))
    assert said in [e["message"] for e in best["errors"]]


def test_a_port_of_a_node_may_have_a_dot_in_its_name(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")].replace('"X"', '"x.y"')
    path.write_text(
        f"{text}@workflow\ndef flow():\n    a, c = Up(), child()\n"
        "    connect(getattr(c, 'x.y'), a.In)\n",
        encoding="utf-8",
    )
    said = str(_refused(path))
    assert said.startswith("c.x.y cannot give a value: it is an input of c. See line ")
    assert [e["message"] for e in _drawn(path)["errors"]] == [said]


def test_a_helper_s_connect_is_said_at_the_body_s_call(tmp_path: Path) -> None:
    """Both calls are one line of the helper. The drawing reads the helper by
    the names of its parameters, so it leaves this to the run."""
    path, line = _written(
        *(tmp_path, "def wire(x, y):", "    connect(x.Out, y.In)", "wire(a, b)", "wire(a, b)")
    )
    refused = _refused(path)
    assert (refused.code, refused.line) == (TWICE, line)
    assert f"See lines {line - 1} and {line} of flow.py." in str(refused)
    assert not _said(_drawn(path)["nodes"], "metadata")


def test_the_first_of_two_faults_is_the_one_a_run_says(tmp_path: Path) -> None:
    """In the order the body makes them; the drawing says both."""
    path, line = _written(tmp_path, 'connect(a.Out, "Nope")', "connect(a.In, b.In)")
    refused = _refused(path)
    assert (refused.code, refused.line) == (UNDECLARED, line - 1)
    codes = [e["code"] for e in _drawn(path)["errors"]]
    assert codes == [UNDECLARED, SOURCE]


def test_a_connection_that_is_refused_twice_over_is_said_once(tmp_path: Path) -> None:
    """A second producer of another type is one mistake to mend first: its
    own ports."""
    path, _line = _written(tmp_path, "connect(a.Out, b.In)", "connect(g.Whole, b.In)")
    assert _refused(path).code == TYPE
    assert [e["code"] for e in _drawn(path)["errors"]] == [TYPE]


# ── The block a node is in ─────────────────────────────────────────────

#: The end of a body, and whether a run refuses its last line. A block is where
#: its construct was made, not where its `with` is written.
BLOCKS = {
    "a construct made in the branch, entered below it": (
        ("with i.then:", "    k = if_(True)", "with k.then:", "    x = Up()"),
        ("yes.Out", "x.In"),
        False,
    ),
    "a construct made outside, entered in the branch": (
        ("k = if_(True)", "with i.then:", "    with k.then:", "        x = Up()"),
        ("yes.Out", "x.In"),
        True,
    ),
    "a construct by its second name": (
        ("k = i", "with k.then:", "    x = Up()"),
        ("yes.Out", "x.In"),
        False,
    ),
    "a name bound to a second construct": (
        ("k = if_(True)", "with k.then:", "    x = Up()", "k = if_(True)", "with k.then:")
        + ("    y = Up()",),
        ("x.Out", "y.In"),
        True,
    ),
    "a branch entered again": (
        ("with i.then:", "    x = Up()"),
        ("yes.Out", "x.In"),
        False,
    ),
    "a node a helper makes": (
        ("with i.else_:", "    x = make()"),
        ("yes.Out", "x.In"),
        True,
    ),
}


@pytest.mark.parametrize("name", BLOCKS)
def test_a_block_is_where_its_construct_was_made(tmp_path: Path, name: str) -> None:
    lines, (source, target), crossed = BLOCKS[name]
    path, _line = _written(tmp_path, *lines, f"connect({source}, {target})")
    said = {SCOPE: str(_refused(path))} if crossed else {}
    if not crossed:
        _built(path)
    graph = _drawn(path)
    assert {e["code"]: e["message"] for e in graph.get("errors") or []} == said
    path, _line = _written(tmp_path, *lines)
    status = _ask(path, "checkConnection", from_expr=source, to_expr=target).status
    assert status == ("error" if crossed else "ok")


def test_the_block_of_a_node_of_a_class_not_followed_is_known(tmp_path: Path) -> None:
    (tmp_path / "parts.py").write_text(
        HEAD[: HEAD.index("\n\n@task\nclass Gives")] + "\n\ndef named(kind):\n    return kind\n",
        encoding="utf-8",
    )
    lines = ("import parts", "Other = parts.named(parts.Up)", "with i.else_:", "    x = Other()")
    path, line = _written(tmp_path, *lines, "connect(yes.Out, x.In)")
    refused = _refused(path)
    assert (refused.code, refused.line) == (SCOPE, line)
    assert [e["message"] for e in _drawn(path).get("errors") or []][-1:] == [str(refused)]


def test_a_line_no_run_comes_to_is_said_by_no_drawing(tmp_path: Path) -> None:
    path, _line = _written(tmp_path, "return", "connect(a.Out, b.Out)")
    assert _built(path).connections == []
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == _said(graph["edges"], "metadata") == {}
    assert not graph.get("partial")


def test_a_port_with_two_attributes_is_named_once(tmp_path: Path) -> None:
    """``Text = In`` is the port ``In`` again, not another one to use."""
    text = HEAD.replace(
        '        Out = Port[str](direction="out")\n        Both',
        '        Text = In\n        Out = Port[str](direction="out")\n        Both',
    )
    path = tmp_path / "flow.py"
    path.write_text(f"{text}    connect(a.Out, b.Out)\n", encoding="utf-8")
    line = len(text.splitlines()) + 1
    row = REFUSED["an output into an output"]
    words = row.words.replace("SEE", f" See line {line} of flow.py.")
    assert str(_refused(path)) == words
    assert _said(_drawn(path)["nodes"], "metadata") == {"b": [("error", TARGET, words)]}
    path.write_text(f"{text}    connect(a.Out, b.Text)\n", encoding="utf-8")
    _built(path)
    assert _said(_drawn(path)["nodes"], "metadata") == {}


def test_a_block_that_is_not_known_is_left_to_the_run(tmp_path: Path) -> None:
    path, _line = _written(tmp_path, "with loop([1]):", "    x = Up()", "connect(yes.Out, x.In)")
    assert _refused(path).code == SCOPE
    assert not _drawn(path).get("partial")
    # `then` of `i`, by a call: `yes` and `z` are both in it.
    lines = ("with max([i], key=id).then:", "    k = if_(True)", "with k.then:", "    z = Up()")
    path, _line = _written(tmp_path, *lines, "connect(yes.Out, z.In)")
    _built(path)
    assert not _drawn(path).get("partial")


# ── What a workflow declares, and does not ─────────────────────────────


def test_a_side_the_workflow_declares_no_port_of_has_what_is_connected(tmp_path: Path) -> None:
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")]
    body = 'def flow():\n    a = Up()\n    connect("In", a.In)\n    connect(a.Out, "Made")\n'
    path = tmp_path / "flow.py"
    for declared in (
        "@workflow",
        '@workflow(inputs={"In": str})',
        '@workflow(outputs={"Made": str})',
    ):
        path.write_text(f"{text}{declared}\n{body}", encoding="utf-8")
        module = _load_module(str(path))
        assert run(module.flow, {"In": "x"}, out_dir=tmp_path / "out") == {"Made": ["x"]}
        graph = _drawn(path)
        assert not graph.get("partial"), graph["errors"]
    # But for the name of a port of its other side.
    path.write_text(
        f'{text}@workflow(inputs={{"In": str}})\n{body.replace("Made", "In")}', encoding="utf-8"
    )
    assert _refused(path).code == TARGET
    assert [e["code"] for e in _drawn(path)["errors"]] == [TARGET]


@pytest.mark.parametrize(
    "declared",
    ["inputs=INPUTS", 'inputs={**INPUTS, "B": str}', "**DECLARED", "inputs=dict(In=str)"],
)
def test_ports_the_decorator_does_not_write_out_are_left_to_the_run(
    tmp_path: Path, declared: str
) -> None:
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")]
    path = tmp_path / "flow.py"
    path.write_text(
        f'{text}INPUTS = {{"In": str}}\nDECLARED = {{"inputs": INPUTS}}\n\n\n'
        f'@workflow({declared})\ndef flow():\n    a = Up()\n    connect("Nope", a.In)\n',
        encoding="utf-8",
    )
    assert _refused(path).code == UNDECLARED
    assert not _drawn(path).get("partial")
    assert _ask(path, "checkConnection", from_expr='"Other"', to_expr="a.Both").status == "ok"


def test_a_name_an_input_and_an_output_share_may_be_either_of_them(tmp_path: Path) -> None:
    """Of `inputs=INPUTS` it is not known that ``Same`` is one."""
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")]
    path = tmp_path / "flow.py"
    path.write_text(
        f"{text}INPUTS = {{'Same': str}}\n\n\n"
        "@workflow(inputs=INPUTS, outputs={'Same': str})\ndef flow():\n    a = Up()\n"
        "    connect('Same', a.In)\n    connect(a.Out, 'Same')\n",
        encoding="utf-8",
    )
    _built(path)
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == {} and not graph.get("partial")


@pytest.mark.parametrize(
    "changed",
    [
        "def turned(cls):\n    cls.Ports.In = Port[str](direction='out')\n    return cls\n\n\n"
        "@task\n@turned\nclass Odd:\n",
        "@task\nclass Odd(Plain):\n",
    ],
    ids=["a decorator", "a base written to"],
)
def test_a_class_that_other_code_changes_is_left_to_the_run(tmp_path: Path, changed: str) -> None:
    """``In`` is declared an input, and is an output when the workflow is built."""
    ports = (
        "    class Ports:\n        In = Port[str](direction='in')\n"
        "        Value = Port[str](direction='in')\n\n"
        "    def action(self, value) -> str:\n        return value\n\n\n"
    )
    written = f"class Plain:\n{ports}Plain.Ports.In = Port[str](direction='out')\n\n\n"
    body = "    pass\n\n\n" if "Plain" in changed else ports
    path = tmp_path / "flow.py"
    text = HEAD.replace(
        "@workflow(\n    inputs=", f"{written}{changed}{body}@workflow(\n    inputs="
    )
    path.write_text(f"{text}    o = Odd()\n    connect(o.In, a.In)\n", encoding="utf-8")
    _built(path)
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == {} and not graph.get("partial")


def test_the_ports_of_a_child_that_are_not_written_out_are_left_to_the_run(
    tmp_path: Path,
) -> None:
    written = 'inputs={"X": str, "Doc": File(ext=".md")}, outputs={"Y"'
    assert HEAD.count(written) == 1
    text = HEAD.replace(f"@workflow({written}", f"INPUTS = {{'X': str}}\n\n\n@workflow({written}")
    text = text.replace(written, 'inputs=INPUTS, outputs={"Y"')
    path = tmp_path / "flow.py"
    path.write_text(f"{text}    connect(a.Out, c.X)\n", encoding="utf-8")
    _built(path)
    graph = _drawn(path)
    assert _said(graph["nodes"], "metadata") == {} and not graph.get("partial")
    path.write_text(text, encoding="utf-8")
    for op in ("checkConnection", "connect"):
        assert _ask(path, op, from_expr="a.Out", to_expr="c.X").status == "ok"


def test_a_type_that_an_enclosing_function_binds_is_left_to_the_run(tmp_path: Path) -> None:
    """`File` is what `made` is given, not wfpy's."""
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")]
    path = tmp_path / "flow.py"
    path.write_text(
        f"{text}def made(File):\n    @workflow(inputs={{'A': File}})\n    def flow():\n"
        "        t = Takes()\n        connect('A', t.Whole)\n\n    return flow\n\n\n"
        "flow = made(int)\n",
        encoding="utf-8",
    )
    _built(path)
    graph = _drawn(path)
    assert [edge["to"]["port"] for edge in graph["edges"]] == ["Whole"]
    assert not graph.get("partial")


#: What a module has beside a port of type ``Gives`` connected to one of type
#: ``Takes``, whose names are not the ones they look like: the workflow runs.
NAMES = {
    "a class of the module, once as text": ("class Text: ...", '"Text"', "Text"),
    "a class of the name of wfpy's": ("class File: ...", "File", '"File"'),
    "a class of the name of a type of Python's": ("class set: ...", '"set"', "set"),
    "a name the module does not have": ("", '"Counter"', "int"),
    "an alias as text": ("Text = int", '"Text"', "int"),
    "a name of a tuple": ("str, q = int, 1", "str", "int"),
    "a name of a for": ("for str in (int,):\n    pass", "str", "int"),
    "a name of a with": (
        "import contextlib\nwith contextlib.nullcontext(int) as str:\n    pass",
        *("str", "int"),
    ),
    "a name bound in an expression": ("(str := int)", "str", "int"),
    "a name a function makes the module's": (
        "def made():\n    global str\n    str = int\n\n\nmade()",
        *("str", "int"),
    ),
}

_OF_A_NAME = """\
from wfpy import Port, action, connect, guard, task, workflow

{pre}


@task
class S:
    class Ports:
        Out = Port[{gives}](direction="out")

    @action(consumes={{}}, produces={{"Out": 1}})
    @guard(lambda self: True)
    def go(self):
        return vars(self).get("value")


@task
class T:
    class Ports:
        In = Port[{takes}](direction="in")

    def action(self, In):
        pass


@workflow(outputs={{"X": {gives}}})
def child():
    pass


@workflow(inputs={{"A": {gives}}}, outputs={{}})
def flow():
    s, t, c = S(), T(), child()
    connect({source}, t.In)
"""


@pytest.mark.parametrize("source", ["s.Out", '"A"', "c.X"])
@pytest.mark.parametrize("name", NAMES)
def test_a_type_is_what_its_own_module_has_by_that_name(
    tmp_path: Path, name: str, source: str
) -> None:
    pre, gives, takes = NAMES[name]
    path = tmp_path / "flow.py"
    path.write_text(
        _OF_A_NAME.format(pre=pre, gives=gives, takes=takes, source=source), encoding="utf-8"
    )
    _built(path)
    assert _said(_drawn(path)["nodes"], "metadata").get("t") is None
    assert not _drawn(path).get("partial")


@pytest.mark.parametrize("source", ["s.Out", '"A"', "c.X"])
@pytest.mark.parametrize(
    ("pre", "gives", "drawn"),
    [("", '"str"', True), ("", '"list[str] | File"', True), ("Text = str", '"Text"', False)],
)
def test_a_type_written_as_text_is_held_to_its_rule(
    tmp_path: Path, pre: str, gives: str, drawn: bool, source: str
) -> None:
    path = tmp_path / "flow.py"
    path.write_text(
        _OF_A_NAME.format(pre=pre, gives=gives, takes="int", source=source), encoding="utf-8"
    )
    said = str(_refused(path))
    assert f"{source} cannot go into t.In: it gives " in said
    assert [e["message"] for e in _drawn(path).get("errors") or []] == ([said] if drawn else [])


def test_the_type_of_an_inherited_port_is_read_where_it_is_written(tmp_path: Path) -> None:
    """`Text` is a class of `kinds.py`, and a text in `flow.py`."""
    (tmp_path / "kinds.py").write_text(
        "from wfpy import Port\n\n\nclass Text: ...\n\n\nclass Base:\n    class Ports:\n"
        '        Out = Port["Text"](direction="out")\n',
        encoding="utf-8",
    )
    path = tmp_path / "flow.py"
    path.write_text(
        _OF_A_NAME.format(
            pre="import kinds\n\nText = str", gives="str", takes="kinds.Text", source="s.Out"
        ).replace(
            'class S:\n    class Ports:\n        Out = Port[str](direction="out")\n',
            "class S(kinds.Base):\n    class Ports(kinds.Base.Ports):\n        pass\n",
        ),
        encoding="utf-8",
    )
    _built(path)
    path.write_text(
        path.read_text(encoding="utf-8").replace("Port[kinds.Text]", "Port[int]"), encoding="utf-8"
    )
    assert "it gives Text, and t.In takes int" in str(_refused(path))


def test_two_types_of_one_name_are_told_apart(tmp_path: Path) -> None:
    """Of two modules: a class, and a type that is said by its name, which only
    a run reads. The workflow's own file is one of them."""
    (tmp_path / "shelf.py").write_text(
        "from typing import Dict\n\nfrom wfpy import Port\n\n\nclass Row: ...\n\n\n"
        "Json = Dict[str, 'Json']\n\n\nclass Base:\n    class Ports:\n"
        '        Out = Port["Json"](direction="out")\n',
        encoding="utf-8",
    )
    path = tmp_path / "flow.py"

    def said(gives: str, takes: str) -> str:
        pre = "from typing import List\n\nimport shelf\n\nJson = List['Json']\n\n\nclass Row: ..."
        text = _OF_A_NAME.format(pre=pre, gives=gives, takes=takes, source="s.Out")
        if gives == "None":
            text = text.replace(
                'class S:\n    class Ports:\n        Out = Port[None](direction="out")\n',
                "class S(shelf.Base):\n    class Ports(shelf.Base.Ports):\n        pass\n",
            )
        path.write_text(text, encoding="utf-8")
        assert not _drawn(path).get("partial")
        return str(_refused(path))

    assert "it gives shelf.Row, and t.In takes flow.Row. See" in said("shelf.Row", "Row")
    assert "it gives list[flow.Row], and t.In takes list[shelf.Row]. See" in said(
        "list[Row]", "list[shelf.Row]"
    )
    assert "it gives shelf.Json, and t.In takes flow.Json. See" in said("None", "'Json'")


def test_two_long_types_are_told_apart_in_every_reading(tmp_path: Path) -> None:
    """What parts them is after the cut."""
    path, many = tmp_path / "flow.py", ", ".join(["int"] * 40)
    text = _OF_A_NAME.format(
        pre="", gives=f"tuple[{many}, str]", takes=f"tuple[{many}, bytes]", source="s.Out"
    )
    path.write_text(text, encoding="utf-8")
    said = str(_refused(path))
    gives, takes = (f"...{'int, ' * 6}{end}]" for end in ("str", "bytes"))
    assert f"it gives {gives}, and t.In takes {takes}. See line " in said
    assert [e["message"] for e in _drawn(path)["errors"]] == [said]

    path.write_text(text.replace("    connect(s.Out, t.In)\n", ""), encoding="utf-8")
    answer = _ask(path, "connect", from_expr="s.Out", to_expr="t.In")
    details = answer.diagnostic["details"]
    assert (details["sourceType"], details["targetType"]) == (gives, takes)


WRAPS = """\
import functools
from typing import Text


def whole(function):
    @functools.wraps(function)
    def around(*args, **kwargs):
        return function(*args, **kwargs)

    return around


def bare(function):
    def around(*args, **kwargs):
        return function(*args, **kwargs)

    around.__name__ = function.__name__
    return around
"""


@pytest.mark.parametrize("decorator", ["whole", "bare"])
def test_the_text_of_a_decorated_workflow_is_read_where_it_is_written(
    tmp_path: Path, decorator: str
) -> None:
    """`Text` is a class of `flow.py`, and `str` in the module of the decorator."""
    (tmp_path / "wrap.py").write_text(WRAPS, encoding="utf-8")
    path = tmp_path / "flow.py"

    def written(takes: str) -> None:
        text = _OF_A_NAME.format(
            pre="import wrap\n\n\nclass Text: ...", gives="'Text'", takes=takes, source='"A"'
        )
        path.write_text(
            text.replace("def flow():", f"@wrap.{decorator}\ndef flow():"), encoding="utf-8"
        )

    written("Text")
    _built(path)
    assert not _drawn(path).get("partial")
    written("int")
    if decorator == "bare":  # which module wrote it is not known
        _built(path)
    else:
        assert "it gives Text, and t.In takes int" in str(_refused(path))


def test_a_workflow_input_of_no_type_goes_everywhere(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(
        _OF_A_NAME.format(pre="", gives="None", takes="int", source='"A"'), encoding="utf-8"
    )
    _built(path)
    assert not _drawn(path).get("partial")
    assert _ask(path, "checkConnection", from_expr="s.Out", to_expr="t.In").status == "error"


def test_a_type_written_as_text_in_a_factory_is_left_alone(tmp_path: Path) -> None:
    """The function around it may bind `str`, which a run cannot ask."""
    text = HEAD[: HEAD.index("@workflow(\n    inputs=")]
    path = tmp_path / "flow.py"
    path.write_text(
        f"{text}def made():\n    @workflow(inputs={{'A': 'str'}})\n    def flow():\n"
        "        t = Takes()\n        connect('A', t.Whole)\n\n    return flow\n\n\n"
        "flow = made()\n",
        encoding="utf-8",
    )
    _built(path)
    assert not _drawn(path).get("partial")
    path.write_text(path.read_text(encoding="utf-8").replace("'str'", "str"), encoding="utf-8")
    assert [e["message"] for e in _drawn(path)["errors"]] == [str(_refused(path))]


def test_a_workflow_written_as_a_class_is_held_to_its_ports(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"

    def written(*connections: str, end: str = "") -> int:
        lines = [
            "from wfpy import File, Port, workflow",
            "",
            "@workflow",
            "class flow:",
            "    class Ports:",
            '        A = Port[str](direction="in")',
            '        N = Port[int](direction="in", name="Count")',
            '        Pic = Port[File](direction="in", ext=".png")',
            '        Out = Port[str](direction="out")',
            '        Doc = Port[File(ext=".md")](direction="out")',
            "",
            f"    connections = [{', '.join(connections)}]",
        ]
        path.write_text("\n".join(lines) + f"\n{end}", encoding="utf-8")
        return len(lines)

    for connections, code in (
        (['("A", "Out")'], None),
        (['("A", "Out")', '("A", "Out")'], TWICE),
        (['("Out", "A")'], SOURCE),
        (['("Count", "Out")'], TYPE),
        (['("Pic", "Doc")'], TYPE),
        (['("Nope", "Out")'], UNDECLARED),
        (['("A", "Nope")'], UNDECLARED),
    ):
        line = written(*connections)
        if code is None:
            export_graph_json(_built(path))
            assert _said(_document(path)["graph"]["nodes"], "meta") == {}
            continue
        refused = _refused(path)
        assert (refused.code, refused.line) == (code, line)
        written(*connections, end="\n\nimport no_module_has_this_name\n")
        document = _document(path)
        assert [e["message"] for e in document["errors"]][1:] == [str(refused)]


def test_a_nested_workflow_s_own_connection_refuses_its_parent(tmp_path: Path) -> None:
    path, _line = _written(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        'connect(inside.Out, "Y")', 'connect("X", inside.Out)'
    )
    path.write_text(text, encoding="utf-8")
    module = _load_module(str(path))
    with pytest.raises(ConnectionRefused, match="inside.Out cannot take a value") as refused:
        run(module.flow, {"A": "x"}, out_dir=tmp_path / "out")
    assert refused.value.line == text.splitlines().index('    connect("X", inside.Out)') + 1
    assert not (tmp_path / "out").exists()


# ── What an edit answers ───────────────────────────────────────────────


@pytest.mark.parametrize(
    ("name", "details"),
    [
        ("an input into an input", {"endpoint": "a.In"}),
        ("an output into an output", {"endpoint": "b.Out"}),
        ("a text into a number", {"sourceType": "str", "targetType": "int"}),
        (
            "two extensions, one by ext=",
            {"sourceType": "File", "targetType": "File", "sourceExt": ".PNG", "targetExt": ".json"},
        ),
        (
            "one branch into the other",
            {"sourceScope": "scope:i:then", "targetScope": "scope:i:else"},
        ),
    ],
)
def test_an_edit_says_the_two_ends_apart(
    tmp_path: Path, name: str, details: dict[str, str]
) -> None:
    row = REFUSED[name]
    path, _line = _written(tmp_path, into=row.target)
    answer = _ask(path, "connect", from_expr=row.source, to_expr=row.target)
    given = answer.diagnostic["details"]
    assert (given["source"], given["target"]) == (row.source, row.target)
    assert {key: given[key] for key in details} == details


def test_a_check_says_whether_the_types_were_compared(tmp_path: Path) -> None:
    path, _line = _written(tmp_path)
    text = path.read_text(encoding="utf-8").replace(
        "\nOUT = ", "\nfrom elsewhere import Far\n\nOUT = "
    )
    path.write_text(text + "    far = Far()\n", encoding="utf-8")
    for target, depth in (("b.In", "type"), ("far.In", "existence")):
        answer = _ask(path, "checkConnection", from_expr="a.Out", to_expr=target)
        assert (answer.status, answer.diagnostic["semanticValidation"]) == ("ok", depth)
