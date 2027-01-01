"""An input port has one producer.

An output port may be connected to any number of input ports, and each gets
its own copy of every token. An input port has one connection into it: a
second producer refuses the workflow as it is built, whatever the kind of its
node, and so it does for an ``if_``'s ``cond``, a ``loop``'s ``iter`` and an
output of the workflow itself. A run, ``wfpy plan``, each drawing and the
sidecar's ``connect`` say it in one text (``graph.second_producer_refusal``),
at the line of the later ``connect()``.

Before, a task, an agent, a tool, a nested workflow and a construct read the
producer connected first and wfpy only warned of the other; a viewer and an
output of the workflow took the tokens of both, and a ``streamblocks`` node
took one of each and used the last.
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from wfpy import run
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _load_module
from wfpy.graph import ConnectionRefused, second_producer_refusal
from wfpy.sidecar import _handle_request

HEAD = """\
from wfpy import (
    Port, action, agent, connect, if_, loop, streamblocks, task, tool, viewer, workflow
)


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value


@task
class Named:
    class Ports:
        A = Port[str](name="First", direction="in")
        B = Port[str](name="Second", direction="in")
        Also = A
        C = Port[str](name="Made", direction="out")

    @action(consumes={"A": 1}, produces={"C": 1})
    def go(self, value):
        return value


@agent(prompt="say", transport="mock")
class Agent:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@tool(cmd="true")
class Tool:
    class Ports:
        In = Port[str](direction="in")


@viewer
class Show:
    class Ports:
        In = Port[str](direction="in")


@streamblocks(facade="instance", network="net.py", run=False)
class Instance:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")


@streamblocks(facade="design")
class Design:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        return value


@workflow(inputs={"In": str}, outputs={"Out": str})
def child():
    inside = Up()
    connect("In", inside.In)
    connect(inside.Out, "Out")


def wire(x, y):
    connect(x.Out, y.In)


@workflow(inputs={"A": str, "B": str}, outputs={"Out": str, "Other": str})
def flow():
    a, b = Up(), Up()
    connect("A", a.In)
    connect("B", b.In)
"""


class Form:
    """One way to connect two producers into one port: the lines of the body
    after ``HEAD``, the last ``connect()`` marked ``#!`` and the first ``#1``;
    the port and its two producers as wfpy says them: a node by its name, a
    port by its attribute, as the file writes it; and the ``if_`` in the two
    branches of which the two are made, with whether the first is in ``then``."""

    def __init__(
        self,
        body: str,
        port: str,
        first: str,
        second: str,
        into: str = "node",
        branches: tuple[str, bool] | None = None,
    ) -> None:
        self.branches = branches
        self.text = HEAD + "".join(f"    {line}\n" if line else "\n" for line in body.splitlines())
        self.names = (port, first, second, into)

    def line(self, mark: str) -> int | None:
        lines = self.text.splitlines()
        return next((n for n, line in enumerate(lines, 1) if line.endswith(mark)), None)

    def said(self, file: str = "flow.py") -> str:
        lines = (self.line("#1"), self.line("#!"))
        return second_producer_refusal(*self.names, branches=self.branches, lines=lines, file=file)

    def written(self, folder: Path, *, imports: bool = True) -> Path:
        path = folder / "flow.py"
        end = "" if imports else "\n\nimport no_module_has_this_name\n"
        path.write_text(self.text + end, encoding="utf-8")
        return path


def _into(node: str) -> Form:
    return Form(f"n = {node}()\nconnect(a.Out, n.In)  #1\nconnect(b.Out, n.In)  #!", *_AB)


_AB = ("n.In", "a.Out", "b.Out")

#: Each kind of node, each other place a producer goes into, and the forms of
#: a second one that the source shows.
SHOWN = {
    **{
        f"a {kind}": _into(name)
        for kind, name in (
            ("task", "Up"),
            ("agent", "Agent"),
            ("tool", "Tool"),
            ("nested workflow", "child"),
            ("viewer", "Show"),
            ("streamblocks instance", "Instance"),
            ("streamblocks design", "Design"),
        )
    },
    "an if_'s cond": Form(
        "i = if_(None)\nconnect(a.Out, i.cond)  #1\nconnect(b.Out, i.cond)  #!",
        *("i.cond", "a.Out", "b.Out", "control"),
    ),
    "a loop's iter": Form(
        "each = loop()\nconnect(a.Out, each.iter)  #1\nconnect(b.Out, each.iter)  #!",
        *("each.iter", "a.Out", "b.Out", "control"),
    ),
    "the workflow's own output": Form(
        'connect(a.Out, "Out")  #1\nconnect(b.Out, "Out")  #!',
        *('"Out"', "a.Out", "b.Out", "output"),
    ),
    "the branches of an if_ into the workflow's output": Form(
        "i = if_(True)\n"
        "with i.then:\n"
        "    t = Up()\n"
        '    connect("A", t.In)\n'
        '    connect(t.Out, "Out")  #1\n'
        "with i.else_:\n"
        "    e = Up()\n"
        '    connect("B", e.In)\n'
        '    connect(e.Out, "Out")  #!',
        *('"Out"', "t.Out", "e.Out", "output"),
        branches=("i", True),
    ),
    "the branches of an if_ into a node": Form(
        "n = Up()\n"
        "i = if_(True)\n"
        "with i.then:\n"
        "    t = Up()\n"
        "    connect(t.Out, n.In)  #1\n"
        "with i.else_:\n"
        "    e = Up()\n"
        "    connect(e.Out, n.In)  #!",
        *("n.In", "t.Out", "e.Out"),
        branches=("i", True),
    ),
    "the branches of an if_, connected below it": Form(
        "n = Up()\n"
        "i = if_(True)\n"
        "with i.then:\n"
        "    t = Up()\n"
        "with i.else_:\n"
        "    j = if_(True)\n"
        "    with j.then:\n"
        "        e = Up()\n"
        "connect(t.Out, n.In)  #1\n"
        "connect(e.Out, n.In)  #!",
        *("n.In", "t.Out", "e.Out"),
        branches=("i", True),
    ),
    "a loop in each branch, into a construct": Form(
        "last = loop()\n"
        "i = if_(True)\n"
        "with i.then:\n"
        "    t = loop([1])\n"
        "with i.else_:\n"
        "    e = loop([2])\n"
        "connect(t.item, last.iter)  #1\n"
        "connect(e.item, last.iter)  #!",
        *("last.iter", "t.item", "e.item", "control"),
        branches=("i", True),
    ),
    # Both of these may send, so a port for each is right.
    "one branch of an if_ and what is outside it": Form(
        "n = Up()\n"
        "i = if_(True)\n"
        "with i.then:\n"
        "    t = Up()\n"
        "connect(a.Out, n.In)  #1\n"
        "connect(t.Out, n.In)  #!",
        *("n.In", "a.Out", "t.Out"),
    ),
    "the branches of two if_s": Form(
        "n = Up()\n"
        "i, j = if_(True), if_(True)\n"
        "with i.then:\n"
        "    t = Up()\n"
        "with j.else_:\n"
        "    e = Up()\n"
        "connect(t.Out, n.In)  #1\n"
        "connect(e.Out, n.In)  #!",
        *("n.In", "t.Out", "e.Out"),
    ),
    "two outer nodes, connected in the branches": Form(
        "n = Up()\n"
        "i = if_(True)\n"
        "with i.then:\n"
        "    connect(a.Out, n.In)  #1\n"
        "with i.else_:\n"
        "    connect(b.Out, n.In)  #!",
        *_AB,
    ),
    "a loop's entry and its body": Form(
        "n = Up()\n"
        "connect(a.Out, n.In)  #1\n"
        "each = loop([1, 2])\n"
        "with each:\n"
        "    connect(each.item, n.In)  #!",
        *("n.In", "a.Out", "each.item"),
    ),
    "an input of the workflow and a node": Form(
        'n = Up()\nconnect("A", n.In)  #1\nconnect(b.Out, n.In)  #!', *("n.In", '"A"', "b.Out")
    ),
    "two inputs of the workflow": Form(
        'n = Up()\nconnect("A", n.In)  #1\nconnect("B", n.In)  #!', *("n.In", '"A"', '"B"')
    ),
    "a third producer": Form(
        "n = Up()\n"
        "connect(a.Out, n.In)  #1\n"
        "connect(b.Out, n.In)  #!\n"
        'connect("A", n.In)',
        *_AB,
    ),
    "a port by its two names": Form(
        "n = Named()\nconnect(a.Out, n.A)  #1\nconnect(b.Out, n.Also)  #!",
        *("n.A", "a.Out", "b.Out"),
    ),
    "a node by its two names": Form(
        "n = Up()\nm = n\nconnect(a.Out, m.In)  #1\nconnect(b.Out, n.In)  #!", *_AB
    ),
    "a name bound again": Form(
        "n = Up()\n"
        "connect(a.Out, n.In)\n"
        "n = Show()\n"
        "connect(a.Out, n.In)  #1\n"
        "connect(b.Out, n.In)  #!",
        *_AB,
    ),
    "a node made in the connect": Form(
        "n = Up()\nconnect(Named().C, n.In)  #1\nconnect(Named().C, n.In)  #!",
        *("n.In", "named.C", "named_1.C"),
    ),
    "a helper and a connect": Form("n = Up()\nwire(a, n)  #1\nconnect(b.Out, n.In)  #!", *_AB),
    "a connect on many lines": Form(
        "n = Up()\nconnect(  #1\n    a.Out,\n    n.In,\n)\nconnect(  #!\n    b.Out,\n    n.In,\n)",
        *_AB,
    ),
}

#: Those a drawing of the source leaves to the run: the `connect()` of a helper
#: whose call it does not read, one in a block it does not read, and one into a
#: node whose name it does not know.
RUN_ONLY = {
    "a helper given a pair": Form(
        "n = Up()\npair = (b, n)\nwire(a, n)  #1\nwire(*pair)  #!", *_AB
    ),
    "a for": Form("n = Up()\nfor x in (a, b):\n    connect(x.Out, n.In)  #!", *_AB),
    "a node whose name an if may change": Form(
        "n = Up()\nm = n\n"
        "connect(a.Out, m.In)  #1\nconnect(b.Out, m.In)  #!\n"
        'if flow.__name__ == "flow":\n    n = Up()',
        *("m.In", "a.Out", "b.Out"),
    ),
    "a line after an if that returns": Form(
        "n = Up()\n"
        "connect(a.Out, n.In)  #1\n"
        'if flow.__name__ == "":\n'
        "    return\n"
        "connect(b.Out, n.In)  #!",
        *_AB,
    ),
}


def _refusal(path: Path, out: Path) -> ConnectionRefused:
    module = _load_module(str(path))
    with pytest.raises(ConnectionRefused) as refused:
        run(module.flow, {"A": "x", "B": "y"}, out_dir=out)
    assert refused.value.code == "second_producer"
    return refused.value


def _sidecar(path: Path, op: str, **args: Any) -> Any:
    return _handle_request(
        {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **args}}
    )


def _drawn(path: Path) -> dict[str, Any]:
    answer = _sidecar(path, "exportWorkflowGraph")
    assert answer.status == "ok", answer
    graph: dict[str, Any] = answer.diagnostic["graph"]
    return graph


def _errors_of(items: list[dict[str, Any]], key: str) -> dict[str, list[dict[str, Any]]]:
    """The second producers said of each item, by its id."""
    return {
        str(item["id"]): said
        for item in items
        for said in [
            [
                d
                for d in (item.get(key) or {}).get("diagnostics") or []
                if d["code"] == "second_producer"
            ]
        ]
        if said
    }


@pytest.mark.parametrize("form", [*SHOWN, *RUN_ONLY])
def test_a_second_producer_refuses_the_workflow(tmp_path: Path, form: str) -> None:
    """At the line of its `connect()`, before anything of the run is made."""
    case = {**SHOWN, **RUN_ONLY}[form]
    path = case.written(tmp_path)
    refused = _refusal(path, tmp_path / "out")
    if form == "a for":
        # The two are one line of the file.
        line = case.line("#!")
        said = second_producer_refusal(*case.names, lines=(line, line), file="flow.py")
        assert f"See line {line} of flow.py." in said
    else:
        said = case.said()
    assert (str(refused), refused.file, refused.line) == (said, str(path), case.line("#!"))
    assert told_to_the_person(refused) == said
    assert not (tmp_path / "out").exists()


def test_the_words_of_a_refusal() -> None:
    """The point first, where it is, the rule, then what to write."""
    assert SHOWN["a viewer"].said() == (
        "b.Out cannot go into n.In: a.Out is already connected to it. See lines "
        f"{SHOWN['a viewer'].line('#1')} and {SHOWN['a viewer'].line('#!')} of flow.py. "
        "Only one connection can go into a port. Give n an input port for each, or put a "
        "node that merges them in front of it."
    )
    assert (
        SHOWN["the workflow's own output"]
        .said()
        .endswith(
            "Only one connection can go into a port. Give the workflow an output for each, or "
            'put a node that merges them in front of "Out".'
        )
    )
    assert (
        SHOWN["an if_'s cond"]
        .said()
        .endswith(
            "Only one connection can go into a port. Put a node that merges them in front of i."
        )
    )
    # Two branches have a place to meet already.
    for form, first, second, port in (
        ("the branches of an if_ into a node", "t.Out", "e.Out", "n.In"),
        ("the branches of an if_ into the workflow's output", "t.Out", "e.Out", '"Out"'),
        ("a loop in each branch, into a construct", "t.item", "e.item", "last.iter"),
    ):
        assert (
            SHOWN[form]
            .said()
            .endswith(
                "go into a port. They are in the two branches of i: connect "
                f"{first} to i.from_then, {second} to i.from_else, and i.result to {port}."
            )
        )


@pytest.mark.parametrize("form", SHOWN)
def test_the_sidecar_s_drawing_says_what_the_run_says(tmp_path: Path, form: str) -> None:
    case = SHOWN[form]
    path = case.written(tmp_path)
    said = str(_refusal(path, tmp_path / "out"))
    graph = _drawn(path)
    [(node, errors)] = _errors_of(graph["nodes"], "metadata").items()
    port = case.names[0]
    assert node == ("wf:output:Out" if port == '"Out"' else port.split(".")[0])
    assert (errors[0]["severity"], errors[0]["message"]) == ("error", said)
    assert errors[0]["location"]["line"] == case.line("#!")
    # A run says the first; the drawing each.
    assert len(errors) == (2 if form == "a third producer" else 1)
    drawn = next(n for n in graph["nodes"] if n["id"] == node)["metadata"]
    assert (drawn["isErrored"], drawn["errorMessage"]) == (True, said)
    assert graph["partial"] is True
    assert [e["message"] for e in graph["errors"]] == [e["message"] for e in errors]
    marked = [e for e in graph["edges"] if (e.get("metadata") or {}).get("isErrored")]
    assert [e["location"]["line"] for e in marked][0] == case.line("#!")
    assert len(marked) == len(errors)


@pytest.mark.parametrize("form", RUN_ONLY)
def test_what_the_source_does_not_show_is_left_to_the_run(tmp_path: Path, form: str) -> None:
    graph = _drawn(RUN_ONLY[form].written(tmp_path))
    assert _errors_of(graph["nodes"], "metadata") == {}
    assert not graph.get("partial")


def _plan(path: Path, *argv: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-c", "from wfpy.cli import main; main()", *argv],
        capture_output=True,
        text=True,
        cwd=path.parent,
        timeout=120,
    )


def _document(path: Path) -> dict[str, Any]:
    argv = ("plan", str(path), "--workflow", "flow", "--format", "graph", "--best-effort")
    done = _plan(path, *argv)
    assert done.returncode == 0, done.stderr
    document: dict[str, Any] = json.loads(done.stdout)
    return document


@pytest.mark.parametrize("form", [*SHOWN, *RUN_ONLY])
def test_the_drawing_an_editor_asks_for_has_the_error_on_it(tmp_path: Path, form: str) -> None:
    """``wfpy plan --format graph --best-effort``: the graph the body made,
    with the refusal on the node of the port and on the edge."""
    case = {**SHOWN, **RUN_ONLY}[form]
    path = case.written(tmp_path)
    said = str(_refusal(path, tmp_path / "out"))
    document = _document(path)
    assert document["partial"] is True
    nodes = {n["id"]: n for n in document["graph"]["nodes"]}
    [(node, errors)] = _errors_of(document["graph"]["nodes"], "meta").items()
    port = case.names[0]
    assert nodes[node]["label"] == ("Out" if port == '"Out"' else port.split(".")[0])
    assert [e["message"] for e in errors][0] == said
    assert nodes[node]["meta"]["errorMessage"] == said
    assert nodes[node]["location"] == {"file": str(path), "line": case.line("#!"), "column": 1}
    marked = [e for e in document["graph"]["edges"] if (e.get("meta") or {}).get("isErrored")]
    assert len(marked) == len(errors)
    assert all(e["toNode"] == node for e in marked)
    # The graph lists them too, or an editor says it is partial and not why.
    assert [e["message"] for e in document["errors"]] == [e["message"] for e in errors]
    first = {"message": said, "file": str(path), "line": case.line("#!"), "column": 1}
    assert document["errors"][0] == first
    # Both edges are drawn: nothing of the workflow is left out.
    assert len([e for e in document["graph"]["edges"] if e["toNode"] == node]) >= 2


@pytest.mark.parametrize("form", SHOWN)
def test_the_drawing_of_a_file_that_does_not_import_says_the_same(
    tmp_path: Path, form: str
) -> None:
    case = SHOWN[form]
    said = case.said()
    path = case.written(tmp_path, imports=False)
    document = _document(path)
    [(node, errors)] = _errors_of(document["graph"]["nodes"], "meta").items()
    drawn = {n["id"]: n for n in document["graph"]["nodes"]}[node]
    assert drawn["label"] == ("Out" if case.names[0] == '"Out"' else case.names[0].split(".")[0])
    assert (errors[0]["message"], drawn["meta"]["errorMessage"]) == (said, said)
    assert drawn["meta"]["isErrored"] is True
    of_the_graph = [(e["message"], e["line"]) for e in document["errors"]]
    assert "no_module_has_this_name" in of_the_graph[0][0]
    assert of_the_graph[1] == (said, case.line("#!"))
    marked = [e for e in document["graph"]["edges"] if (e.get("meta") or {}).get("isErrored")]
    assert len(marked) == len(errors)
    assert (marked[0]["toNode"], marked[0]["meta"]["errorMessage"]) == (node, said)


def test_a_file_with_another_fault_says_both(tmp_path: Path) -> None:
    """The body is replayed past the line that raised, whose node has it."""
    path = tmp_path / "flow.py"
    path.write_text(SHOWN["a task"].text + "    connect(a.Out, n.Nope)\n", encoding="utf-8")
    document = _document(path)
    assert [e["message"] for e in document["errors"]] == [SHOWN["a task"].said()]
    nodes = {n["label"]: n for n in document["graph"]["nodes"]}
    assert [d["code"] for d in nodes["n"]["meta"]["diagnostics"]] == [
        "unknown_port",
        "second_producer",
    ]
    assert nodes["n"]["meta"]["diagnostics"][1]["message"] == SHOWN["a task"].said()


# --- what is no second producer ------------------------------------------------


ONE_EACH = """\
n, m, other, show, c = Up(), Up(), child(), Show(), child()
i, each = if_(None), loop([1])
connect(a.Out, n.In)
connect(a.Out, m.In)
connect(a.Out, other.In)
connect(a.Out, show.In)
connect(a.Out, "Out")
connect(a.Out, "Other")
connect(b.Out, i.cond)
connect(b.Out, c.In)
if flow.__name__ == "flow":
    late = Up()
    connect(n.Out, late.In)
else:
    late = Up()
    connect(m.Out, late.In)"""


def test_one_output_goes_into_any_number_of_inputs(tmp_path: Path) -> None:
    """Fan-out is not touched, nor the two sides of a Python `if` (one of
    them runs), nor a construct given a value and one producer."""
    path = Form(ONE_EACH, *_AB).written(tmp_path)
    module = _load_module(str(path))
    out = run(module.flow, {"A": "x", "B": "y"}, out_dir=tmp_path / "out")
    assert out == {"Out": ["x"], "Other": ["x"]}
    graph = _drawn(path)
    assert _errors_of(graph["nodes"], "metadata") == {}
    assert not graph.get("partial")


@pytest.mark.parametrize(
    "file_has",
    [
        pytest.param("return\n", id="a return above it"),
        pytest.param('raise ValueError("stop")\n', id="a raise above it"),
        pytest.param("connect = print\n", id="a connect of its own"),
        pytest.param(
            'if flow.__name__ == "flow":\n    n = Up()\n', id="an if that binds the name again"
        ),
    ],
)
def test_a_drawing_says_nothing_of_a_connect_a_run_may_not_make_there(
    tmp_path: Path, file_has: str
) -> None:
    body = f"n = Up()\nconnect(a.Out, n.In)\n{file_has}connect(b.Out, n.In)"
    graph = _drawn(Form(body, *_AB).written(tmp_path))
    assert _errors_of(graph["nodes"], "metadata") == {}


def test_a_drawing_says_nothing_of_a_connect_that_is_not_wfpy_s(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    own = "connect = lambda x, y: None\n\n\ndef wire("
    path.write_text(SHOWN["a task"].text.replace("def wire(", own), encoding="utf-8")
    run(_load_module(str(path)).flow, {}, out_dir=tmp_path / "out")
    assert _errors_of(_drawn(path)["nodes"], "metadata") == {}


# --- a nested workflow, a workflow written as a class ---------------------------


def _nested(form: str, depth: int) -> str:
    """The workflow of *form* as `inner`, inside `depth` workflows, each of
    which gives its child's `Out` to one input port of a node of its own."""
    text = SHOWN[form].text.replace("def flow():", "def inner():")
    names = ["inner", "middle", "flow"] if depth == 2 else ["inner", "flow"]
    for child, parent in zip(names, names[1:]):
        text += (
            '\n\n@workflow(inputs={"A": str, "B": str}, outputs={"Out": str})\n'
            f"def {parent}():\n"
            f"    c = {child}()\n"
            "    after = Up()\n"
            '    connect("A", c.A)\n'
            '    connect("B", c.B)\n'
            "    connect(c.Out, after.In)\n"
            '    connect(after.Out, "Out")\n'
        )
    return text


@pytest.mark.parametrize("depth", [1, 2])
@pytest.mark.parametrize(
    "form",
    [
        "a task",
        "the workflow's own output",
        "the branches of an if_ into the workflow's output",
    ],
)
def test_a_child_s_own_wiring_refuses_its_parent(tmp_path: Path, form: str, depth: int) -> None:
    """Said with the child's file and lines, whoever starts the parent. Two
    producers of a child's output were merged into the one queue of the
    parent's `after.In`, in the order they came, and nothing said so."""
    path = tmp_path / "flow.py"
    path.write_text(_nested(form, depth), encoding="utf-8")
    said = SHOWN[form].said()
    assert str(_refusal(path, tmp_path / "out")) == said
    assert not (tmp_path / "out").exists()

    # The parent is drawn, with the child's error in the hierarchy.
    done = _plan(path, "plan", "flow.py", "--workflow", "flow", "--format", "graph", "--hierarchy")
    assert done.returncode == 0, done.stderr
    entries = json.loads(done.stdout)["hierarchy"]["children"]
    for _ in range(depth - 1):
        [entry] = entries
        assert "error" not in entry
        entries = entry["children"]
    [entry] = entries
    assert (entry["path"], entry["error"]) == (["c"] * depth, said)
    assert "graph" not in entry


def test_an_output_of_a_child_is_one_producer_of_the_parent_s_port(tmp_path: Path) -> None:
    """Two workflows deep, a child's output joined to two input ports: each
    workflow's output has one outlet, and each input port one queue, which
    that outlet puts on."""
    from wfpy.runner import _build_workflow_graph, build_plan

    text = _nested("the workflow's own output", 2).replace('    connect(b.Out, "Out")  #!\n', "")
    text = text.replace("    after = Up()\n", "    after, show = Up(), Show()\n").replace(
        "    connect(c.Out, after.In)\n",
        "    connect(c.Out, after.In)\n    connect(c.Out, show.In)\n",
    )
    path = tmp_path / "flow.py"
    path.write_text(text, encoding="utf-8")
    flow = _load_module(str(path)).flow._wfpy_workflow
    top = build_plan(_build_workflow_graph(flow), flow)
    [middle] = [actor.sub_plan for actor in top.actors if actor.sub_plan is not None]
    [inner] = [actor.sub_plan for actor in middle.actors if actor.sub_plan is not None]
    for plan, parent, producer in ((middle, top, "after"), (inner, middle, "a")):
        [outlet] = plan.outlets
        assert (outlet.id, outlet.port_name) == (f"{producer}.Out-->WF.Out", "Out")
        assert [queue.id for queue in outlet.targets] == ["c.Out-->after.In", "c.Out-->show.In"]
        ports = [queues for actor in parent.actors for queues in actor.in_queues.values()]
        assert [len(queues) for queues in ports] == [1] * len(ports)


def test_every_connection_of_a_graph_is_checked_however_it_was_made(tmp_path: Path) -> None:
    """The check reads the graph's own connections, which all go through
    `WorkflowGraph.add_connection`: one put there with no `connect()` of the
    body is a producer as any other."""
    import wfpy._graph_context as context
    from wfpy.graph import Connection
    from wfpy.runner import _build_workflow_graph

    module = _load_module(str(SHOWN["an if_'s cond"].written(tmp_path)))

    @module.workflow
    def flow() -> None:
        a, b = module.Up(), module.Up()
        i = module.if_(None)
        context._current_graph.add_connection(Connection(a.Out, i.cond))
        module.connect(b.Out, i.cond)

    with pytest.raises(ConnectionRefused, match=r"^b\.Out cannot go into i\.cond: a\.Out is "):
        _build_workflow_graph(flow._wfpy_workflow)


BOXED = """\
from wfpy import Port, workflow


@workflow
class flow:
    class Ports:
        A = Port[str](direction="in")
        B = Port[str](direction="in")
        Out = Port[str](direction="out")

    connections = [("A", "Out"), ("B", "Out")]
"""


def test_a_workflow_written_as_a_class_is_refused_at_its_connections(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(BOXED, encoding="utf-8")
    said = second_producer_refusal('"Out"', '"A"', '"B"', "output", lines=(11, 11), file="flow.py")
    refused = _refusal(path, tmp_path / "out")
    assert (str(refused), refused.file, refused.line) == (said, str(path), 11)
    for graph, key in ((_drawn(path), "metadata"), (_document(path)["graph"], "meta")):
        [(node, [error])] = _errors_of(graph["nodes"], key).items()
        assert (node, error["message"]) == ("wf:output:Out", said)
    path.write_text(BOXED + "\n\nimport no_module_has_this_name\n", encoding="utf-8")
    document = _document(path)
    [(node, [error])] = _errors_of(document["graph"]["nodes"], "meta").items()
    assert (node, error["message"]) == ("wf:output:Out", said)
    assert (said, 11) in [(e["message"], e["line"]) for e in document["errors"]]


# --- the command line -----------------------------------------------------------


COMMANDS = (
    ["plan"],
    ["plan", "--format", "graph"],
    ["plan", "--format", "graph", "--hierarchy"],
    ["models", "needed"],
)


@pytest.mark.parametrize("argv", COMMANDS, ids=" ".join)
def test_the_command_line_says_the_refusal_in_one_line(tmp_path: Path, argv: list[str]) -> None:
    """``wfpy run`` is a row of `tests/test_cli_refusals.py`."""
    case = SHOWN["a task"]
    path = case.written(tmp_path)
    command = 2 if argv[0] == "models" else 1
    done = _plan(path, *argv[:command], "flow.py", "--workflow", "flow", *argv[command:])
    assert (done.returncode, done.stdout) == (2 if argv[0] == "models" else 1, "")
    assert done.stderr == f"Error: {case.said()}\n"


@pytest.mark.parametrize("argv", COMMANDS, ids=" ".join)
def test_the_command_line_says_two_sources_of_a_construct_in_one_line(
    tmp_path: Path, argv: list[str]
) -> None:
    """A value written in `if_(...)` beside a connection into it."""
    path = Form("i = if_(True)\nconnect(a.Out, i.cond)", *_AB).written(tmp_path)
    command = 2 if argv[0] == "models" else 1
    done = _plan(path, *argv[:command], "flow.py", "--workflow", "flow", *argv[command:])
    assert (done.returncode, done.stdout) == (2 if argv[0] == "models" else 1, "")
    assert done.stderr.startswith("Error: a.Out cannot go into i.cond: i already has the condition")
    assert done.stderr.count("\n") == 1


# --- a resume of a run whose file has a second producer now ----------------------

RESUMED = """\
import os

from wfpy import Port, action, connect, task, workflow


@task
class Up:
    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value):
        if "FAILS" in os.environ and value == "b":
            raise RuntimeError("on purpose")
        return value


@workflow(inputs={"A": str, "B": str}, outputs={"Out": str})
def flow():
    a, b, t = Up(), Up(), Up()
    connect("A", a.In)
    connect("B", b.In)
    connect(a.Out, t.In)
    connect(t.Out, "Out")
"""


@pytest.mark.parametrize("by", ["checkpoint", "journal", "step"])
def test_a_resume_is_refused_in_the_same_words(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, by: str
) -> None:
    """Never as a graph that changed since the run was made."""
    path = tmp_path / "flow.py"
    path.write_text(RESUMED, encoding="utf-8")
    monkeypatch.setenv("FAILS", "1")
    out = tmp_path / "out"
    with pytest.raises(RuntimeError, match="on purpose"):
        run(_load_module(str(path)).flow, {"A": "a", "B": "b"}, out_dir=out, run_id="failed")
    if by == "journal":
        (out / "failed" / "run.wf-checkpoint.json").unlink()
    path.write_text(RESUMED + "    connect(b.Out, t.In)\n", encoding="utf-8")
    monkeypatch.delenv("FAILS")
    step = {"at_step": 0} if by == "step" else {}
    with pytest.raises(ConnectionRefused, match=r"^b\.Out cannot go into t\.In: a\.Out is already"):
        run(_load_module(str(path)).flow, out_dir=out, resume_from=str(out / "failed"), **step)
    assert [folder.name for folder in out.iterdir() if folder.is_dir()] == ["failed"]


# --- the editor's connect -------------------------------------------------------

WIRED = """\
n = Up()
i = if_(None)
each = loop()
show = Show()
named = Named()
m = n
c = Up()
connect(a.Out, n.In)
connect(a.Out, i.cond)
connect(a.Out, each.iter)
connect(a.Out, show.In)
connect(a.Out, named.A)
connect(a.Out, "Out")
with i.then:
    t = Up()
    connect(t.Out, "Other")
with i.else_:
    e = Up()
"""


def _as(form: str, end: str) -> dict[str, Any]:
    """The end `end` as one form of a request writes it."""
    node, _, port = end.partition(".")
    if form == "id":
        return {"id": f"n:{node}:p:{port}" if port else f"wf:{end}"}
    if form == "port":
        if port:
            return {"port": {"type": "actor", "actor": node, "port": port}}
        return {"port": {"type": "workflow", "name": end}}
    return {"expr": end if port else f'"{end}"'}


def _ends(form: str, source: str, target: str) -> dict[str, Any]:
    if form == "id":
        return {"sourceId": _as(form, source)["id"], "targetId": _as(form, target)["id"]}
    return {
        f"{side}_{form}": _as(form, end)[form] for side, end in (("from", source), ("to", target))
    }


@pytest.mark.parametrize("form", ["expr", "port", "id"])
@pytest.mark.parametrize(
    "target, named, into, at",
    [
        ("n.In", "n.In", "node", "connect(a.Out, n.In)"),
        ("m.In", "n.In", "node", "connect(a.Out, n.In)"),
        ("show.In", "show.In", "node", "connect(a.Out, show.In)"),
        ("named.A", "named.A", "node", "connect(a.Out, named.A)"),
        ("named.Also", "named.A", "node", "connect(a.Out, named.A)"),
        ("i.cond", "i.cond", "control", "connect(a.Out, i.cond)"),
        ("each.iter", "each.iter", "control", "connect(a.Out, each.iter)"),
        ("Out", '"Out"', "output", 'connect(a.Out, "Out")'),
        ("Other", '"Other"', "output", 'connect(t.Out, "Other")'),
        # The producer it has is an input of the workflow.
        ("a.In", "a.In", "node", 'connect("A", a.In)'),
    ],
)
def test_the_editor_s_connect_and_its_check_refuse_it_alike(
    tmp_path: Path, form: str, target: str, named: str, into: str, at: str
) -> None:
    if form == "port" and target in ("named.A", "named.Also"):
        target = "named.First"  # a port of a request is named as it is shown
    path = Form(WIRED, *_AB).written(tmp_path)
    before = path.read_text(encoding="utf-8")
    line = [text.strip() for text in before.splitlines()].index(at) + 1
    first = {"Other": "t.Out", "a.In": '"A"'}.get(target, "a.Out")
    said = second_producer_refusal(named, first, "b.Out", into, lines=(line,), file="flow.py")
    for op in ("checkConnection", "connect"):
        answer = _sidecar(path, op, **_ends(form, "b.Out", target))
        assert (answer.status, answer.message) == ("error", said), op
        assert answer.diagnostic["code"] == "second_producer"
        details = answer.diagnostic["details"]
        assert (details["producer"], details["line"]) == (first, line)
        assert path.read_text(encoding="utf-8") == before


def test_the_editor_is_told_of_the_two_branches_too(tmp_path: Path) -> None:
    path = Form(WIRED, *_AB).written(tmp_path)
    answer = _sidecar(path, "connect", **_ends("port", "e.Out", "Other"))
    assert answer.diagnostic["code"] == "second_producer"
    assert answer.message.endswith(
        "They are in the two branches of i: connect t.Out to i.from_then, e.Out to i.from_else, "
        'and i.result to "Other".'
    )


def test_the_editor_writes_a_first_producer_and_a_fan_out(tmp_path: Path) -> None:
    path = Form(WIRED, *_AB).written(tmp_path)
    for source, target in (("n.Out", "t.In"), ("n.Out", "named.Second"), ("n.Out", "c.In")):
        for op in ("checkConnection", "connect"):
            answer = _sidecar(path, op, **_ends("port", source, target))
            assert answer.status == "ok", answer
    # The pair again is one connection, said by its own code.
    answer = _sidecar(path, "connect", **_ends("port", "a.Out", "n.In"))
    assert answer.diagnostic["code"] == "duplicate_connection"


def test_the_editor_moves_a_connection_to_another_producer(tmp_path: Path) -> None:
    """Dialogram takes the edge out, then connects."""
    path = Form(WIRED, *_AB).written(tmp_path)
    assert _sidecar(path, "deleteEdge", from_expr="a.Out", to_expr="n.In").status == "ok"
    assert _sidecar(path, "connect", **_ends("port", "b.Out", "n.In")).status == "ok"
    assert _errors_of(_drawn(path)["nodes"], "metadata") == {}


def test_the_engine_is_as_it_was_after_a_refusal(tmp_path: Path) -> None:
    from wfpy.rewrite import RewriteEngine, RewriteError, load_module

    path = Form(WIRED, *_AB).written(tmp_path)
    module, _source, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, path.read_text(encoding="utf-8"))
    with pytest.raises(RewriteError) as refused:
        engine.connect(workflow="flow", from_expr="b.Out", to_expr="n.In")
    assert refused.value.diagnostic["code"] == "second_producer"
    assert engine.module.code == path.read_text(encoding="utf-8")
    engine.connect(workflow="flow", from_expr="b.Out", to_expr="c.In")
    assert "connect(b.Out, c.In)" in engine.module.code
