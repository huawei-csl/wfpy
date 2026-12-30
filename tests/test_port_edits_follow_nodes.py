"""A port renamed or deleted, where a workflow names it on a node made in any way.

`renamePort` and `deleteEntityPort` followed the port on a node made as
`x = Take()` only: with `x, z = Take(), Other()`, `x = w` or `x = one()` they
answered `ok` and left the old word, and the file no longer built. Every word
is followed where the file says that the node is one of the class, and said,
with its line and what to write, where the file does not.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._project_index import Definition, External, ProjectIndex
from wfpy.cli import _find_workflows, _load_module, main
from wfpy.rewrite import RewriteEngine, load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """import copy
from contextlib import nullcontext
from functools import partial

from wfpy import Port, action, connect, if_, task, workflow

YES = True
NO = False


@task
class Make:
    class Ports:
        A = Port[str](direction="out")
        Plain = Port[str](direction="out")

    @action(produces={"A": 1})
    def go(self) -> str:
        return "a"


@task
class Take:
    class Ports:
        Plain = Port[str](direction="in")
        Second = Port[str](direction="in")

    @action(consumes={"Second": 1})
    def go(self, value: str) -> None:
        print(f"taken {value};")


@task
class Other:
    class Ports:
        Plain = Port[str](direction="in")

    @action(consumes={"Plain": 1})
    def go(self, value: str) -> None:
        return None


class Heir(Take):
    pass


Alias = Take
"""

HELPERS = {
    "one": "def one():\n    return Take()\n",
    "named": "def named():\n    made = Take()\n    return made\n",
    "pair": "def pair():\n    return Take(), Make()\n",
    "early": "def early():\n    if NO:\n        return Other()\n    return Take()\n",
    "same": "def same(node):\n    return node\n",
    "made_of": "def made_of(kind):\n    return kind()\n",
    "wired": "def wired():\n    a = Make()\n    b = Take()\n    connect(a.A, b.Plain)\n",
    "wire": "def wire(a, b):\n    connect(a.A, b.Plain)\n",
    "wire_the_other": "def wire_the_other(a, b):\n    connect(a.Plain, b.Second)\n",
    "wire_by_key": "def wire_by_key(a, *, b=None):\n    connect(a.A, b.Plain)\n",
    "by_name": "def by_name(a, b, port):\n    connect(a.A, getattr(b, port))\n",
    "flow_of": (
        "TAKES = {'Plain': str}\n\n\ndef flow_of(it):\n"
        "    @workflow(inputs=TAKES, outputs={})\n    def inner():\n        Take()\n\n"
        "    return inner\n"
    ),
    "wire_on": "def wire_on(a, b):\n    wire(a, b)\n",
    "wire_all": "def wire_all(*nodes):\n    connect(nodes[0].A, nodes[1].Plain)\n",
    "wire_or": "def wire_or(a, b=None):\n    b = b or Take()\n    connect(a.A, b.Plain)\n",
    "wire_may": (
        "def wire_may(a, b=None):\n    if b is not None:\n        connect(a.A, b.Plain)\n"
    ),
    "port_of": "def port_of(node):\n    return node.Plain\n",
    "note": "def note(item):\n    return item.Plain\n",
    "share": "def share():\n    global SHARED\n    SHARED = Take()\n",
    "each": "def each():\n    yield Take()\n",
    "Held": (
        "class Held:\n    def __init__(self):\n        self.x = Take()\n\n"
        "    def make(self):\n        return Take()\n"
    ),
    "Empty": "class Empty:\n    pass\n",
    "LISTED": "LISTED = []\n",
    "SHARED": "SHARED = None\n",
    "KEPT": "KEPT = Empty()\n",
}

C = "connect(m.A, x.Plain)\n"

#: What the file says is a `Take`: the word is renamed, and a deletion refused.
FOLLOWED = {
    "an annotated name": "x: Take = Take()\n" + C,
    "a walrus": "if x := Take():\n    pass\n" + C,
    "an annotated name in an if": "if YES:\n    x: Take = Take()\n" + C,
    "a tuple of calls": "x, z = Take(), Other()\n" + C,
    "another name": "w = Take()\nx = w\n" + C,
    "another name of one made in an if": "if YES:\n    w = Take()\nx = w\n" + C,
    "a name swapped": "z, x = Take(), Other()\nx, z = z, x\n" + C,
    "a name of the class": "x = Alias()\n" + C,
    "a subclass in a tuple": "x, z = Heir(), Make()\n" + C,
    "a function that returns one": "x = one()\n" + C,
    "a function that names it": "x = named()\n" + C,
    "a function that connects its own": "wired()\n",
    "a function that is given it": "x = Take()\nwire(m, x)\n",
    "a function that is given one of a tuple": "x, z = Take(), Make()\nwire(m, x)\n",
    "a function that is given it by its key": "x = Take()\nwire_by_key(m, b=x)\n",
    "a function that is given the class": "x = made_of(Take)\n" + C,
    "no name at all": "connect(m.A, Take().Plain)\n",
    "no name, from a function": "connect(m.A, one().Plain)\n",
    "getattr": "w = Take()\nx = w\nconnect(m.A, getattr(x, 'Plain'))\n",
    "the port in a name": "w = Take()\nx = w\np = x.Plain\nconnect(m.A, p)\n",
    "a function in the body": "x = Take()\n\ndef join():\n    connect(m.A, x.Plain)\n\njoin()\n",
    "a function in the body with its own": (
        "x = Take()\n\ndef other():\n    x = Other()\n    return x\n\n" + C
    ),
    "a lambda": "w = Take()\nx = w\n(lambda: connect(m.A, x.Plain))()\n",
    "a branch": "with if_('Go').then:\n    w = Take()\n    x = w\n    connect(m.A, x.Plain)\n",
    "a name of the module": "global SHARED\nSHARED = Take()\nconnect(m.A, SHARED.Plain)\n",
    "a name a function of the body gives": (
        "x = None\n\ndef make():\n    nonlocal x\n    x = Take()\n\nmake()\n" + C
    ),
    "a function that gives it on": "x = Take()\nwire_on(m, x)\n",
    "a name of the module a function gives": "share()\nconnect(m.A, SHARED.Plain)\n",
    "a walrus in the end": "connect(m.A, (x := Take()).Plain)\n",
    "a function that gives the port": "x = Take()\nconnect(m.A, port_of(x))\n",
    "a list of names": "[x, z] = [Take(), Other()]\n" + C,
    "a while": "x = None\nwhile x is None:\n    x = Take()\n" + C,
    "the port in a list": "x = one()\nends = [x.Plain]\nconnect(m.A, ends[0])\n",
    "the class's own Ports": "x = Take()\nconnect(m.A, x.Second)\nkept = Alias.Ports.Plain\n",
}

#: Those of them that the workflow's own reading has, which names no line.
DRAWN = ("a name of the module", "a while", "a function in the body with its own")

#: What the file does not say: the word is left, and said with its line.
SAID = {
    "an item of what a function returns": "x, z = pair()\n" + C,
    "a function of two returns": "x = early()\n" + C,
    "a function that gives it back": "x = same(Take())\n" + C,
    "a class the body names again": "Other = Take\nx = [Other()][0]\n" + C,
    "one of two nodes": "n = 1\nx = Take() if n else Other()\n" + C,
    "the other of two nodes": "n = 0\nx = Other() if n else Take()\n" + C,
    "a copy": "x = copy.copy(Take())\n" + C,
    "a with": "with nullcontext(Take()) as x:\n    pass\n" + C,
    "a loop over nodes": "for x in [Take(), Take()]:\n    connect(m.A, x.Plain)\n",
    "a comprehension": "xs = [Take() for _ in range(2)]\n[connect(m.A, x.Plain) for x in xs]\n",
    "an item of a list": "xs = [Take()]\nconnect(m.A, xs[0].Plain)\n",
    "an item put in a list": "xs = []\nxs.append(Take())\nconnect(m.A, xs[0].Plain)\n",
    "an item of a dict": "xs = {}\nxs['a'] = Take()\nconnect(m.A, xs['a'].Plain)\n",
    "a match": "match Take():\n    case x:\n        pass\n" + C,
    "in the case of a match": "match Take():\n    case x:\n        connect(m.A, x.Plain)\n",
    "a parameter of a lambda": "(lambda x: connect(m.A, x.Plain))(Take())\n",
    "a function that gives the port of one": "x, z = pair()\nconnect(m.A, port_of(x))\n",
    "an item of a list of such a class": "h = [Held][0]()\nconnect(m.A, h.x.Plain)\n",
    "a call of such a class in a call": "h = partial(Held)()\nconnect(m.A, h.x.Plain)\n",
    "a function given a list for its default": "ends = (m, Take())\nwire_may(*ends)\n",
    "one of two": "x = Take() if YES else Other()\n" + C,
    "a class in a name": "kind = Take\nx = kind()\n" + C,
    "an item of a list of the module": "LISTED.append(Take())\nconnect(m.A, LISTED[-1].Plain)\n",
    "an attribute of an object of the module": "KEPT.x = Take()\nconnect(m.A, KEPT.x.Plain)\n",
    "an attribute of an object": "h = Empty()\nh.x = Take()\nconnect(m.A, h.x.Plain)\n",
    "an attribute a class of the file gives": "h = Held()\nconnect(m.A, h.x.Plain)\n",
    "a method that returns one": "x = Held().make()\n" + C,
    "a call of a call": "x = partial(Take)()\n" + C,
    "a lambda that makes it": "make = lambda: Take()\nx = make()\n" + C,
    "a loop over a function's": "for x in each():\n    connect(m.A, x.Plain)\n",
    "a loop over names": ("x, y = Take(), Take()\nfor n in (x, y):\n    connect(m.A, n.Plain)\n"),
    "a function of any number": "x = Take()\nwire_all(m, x)\n",
    "a function given a list of ends": "ends = (m, Take())\nwire(*ends)\n",
    "a function that makes it for want of one": "wire_or(m)\n",
    "an or": "x = None or Take()\n" + C,
    "the first of a sorted list": "x = sorted([Take()], key=id)[0]\n" + C,
    "getattr of one": "x, z = pair()\nconnect(m.A, getattr(x, 'Plain'))\n",
    "a string in two parts": "w = Take()\nx = w\nconnect(m.A, getattr(x, 'Plain' ''))\n",
}

#: A port `Plain` of another class: nothing is changed, refused or said.
OF_ANOTHER = {
    "a name of a tuple": "z, x = Take(), Other()\n" + C,
    "another name": "y, w = Take(), Other()\nx = w\n" + C,
    "a function that is given both": "x = Take()\nwire_the_other(m, x)\n",
    "a list of the others": "y, xs = Take(), [Other()]\nconnect(m.A, xs[0].Plain)\n",
    "a workflow that a function builds": "x = flow_of(2)()\n" + C,
    "a workflow that says no port by its name": "x = flow_of('Plain')()\n" + C,
    "a workflow in a function": "wire(m, flow_of(Take)())\n",
    "the test of an if": "w = Take()\nx = Other() if w else Other()\n" + C,
    "a function that is given none": "x = Take()\nconnect(m.A, x.Second)\nwire_may(m)\n",
    "a function that builds nothing": "x = Take()\nconnect(m.A, x.Second)  # not note()\n",
    "a word that is computed": (
        "w = Take()\nfor p in ('Second',):\n    connect(m.A, getattr(w, p))\n"
    ),
}


def _names(text: str, helper: str) -> bool:
    return re.search(rf"\b{helper}\b", text) is not None


def _write(folder: Path, body: str, name: str = "flow.py") -> Path:
    path = folder / name
    used = [text for helper, text in HELPERS.items() if _names(body, helper)]
    every = "".join([body, *used])  # one of them may call another
    used = [text for helper, text in HELPERS.items() if _names(every, helper)]
    lines = "".join(
        f"    {line}\n" if line else "\n" for line in ["m = Make()", *body.splitlines()]
    )
    inputs = "{'Go': bool}" if "'Go'" in body else "{}"
    flow = f"@workflow(inputs={inputs}, outputs={{}})\ndef flow() -> None:\n{lines}"
    path.write_text("\n\n".join([HEAD, *used, flow]), encoding="utf-8")
    return path


def _edges(path: Path) -> list[str]:
    """The edges the runtime makes of the file, each by its target's port."""
    workflow = _find_workflows(_load_module(str(path)))["flow"]
    edges = export_graph_json(_build_workflow_graph(workflow._wfpy_workflow))["graph"]["edges"]
    return sorted(edge["to"].rpartition(":")[2] for edge in edges)


def _edit(path: Path, op: str, **args: Any) -> dict[str, Any]:
    own = {
        "renamePort": {"entity": "Take", "newValue": "New"},
        "deleteEntityPort": {"entityType": "Take"},
    }[op]
    request = {"portDirection": "input", "portName": "Plain", **own, **args}
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": request})
    return {
        "status": answer.status,
        "message": answer.message,
        "warnings": [],
        **(answer.diagnostic or {}),
    }


def _line_of(path: Path, word: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return next(len(lines) - i for i, line in enumerate(reversed(lines)) if word in line)


def _connecting(path: Path) -> int:
    """The line that names the port on a node, in the function or the workflow."""
    lines = path.read_text(encoding="utf-8").splitlines()
    after = lines.index("Alias = Take") + 1
    return next(
        i
        for i, line in enumerate(lines, 1)
        if i > after and (".Plain" in line or "'Plain'" in line)
    )


@pytest.mark.parametrize("form", FOLLOWED)
def test_a_rename_follows_a_node_the_file_reads(tmp_path: Path, form: str) -> None:
    path = _write(tmp_path, FOLLOWED[form])
    edges = _edges(path)

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert _edges(path) == ["New" if port == "Plain" else port for port in edges]
    assert "Alias.Ports.Plain" not in path.read_text(encoding="utf-8")


@pytest.mark.parametrize("form", FOLLOWED)
def test_a_deletion_is_refused_for_a_node_the_file_reads(tmp_path: Path, form: str) -> None:
    path = _write(tmp_path, FOLLOWED[form])
    before = path.read_text(encoding="utf-8")

    answer = _edit(path, "deleteEntityPort")

    assert (answer["status"], answer.get("code")) == ("error", "port_in_use"), answer
    if form in DRAWN:
        assert "is connected in workflow 'flow'" in answer["message"]
    else:
        line = _connecting(path)
        assert f"line {line} of flow.py" in answer["message"] and answer["line"] == line
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("form", SAID)
def test_a_rename_says_a_node_the_file_does_not_read(tmp_path: Path, form: str) -> None:
    path = _write(tmp_path, SAID[form])
    edges = _edges(path)

    answer = _edit(path, "renamePort")

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    line = _connecting(path)
    assert (said["code"], said["line"], said["port"]) == ("renamed_port_named", line, "Plain")
    assert said["message"].startswith(f"Line {line} still names 'Plain' of '")
    assert said["message"].endswith("which may be a node of 'Take'. If so, write 'New' there.")
    # What it says to write is what makes the file build again.
    lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
    lines[line - 1] = lines[line - 1].replace("Plain", "New")
    path.write_text("".join(lines), encoding="utf-8")
    assert _edges(path) == ["New"] * len(edges)


@pytest.mark.parametrize("form", [form for form in SAID if form != "a string in two parts"])
def test_a_deletion_says_a_node_the_file_does_not_read(tmp_path: Path, form: str) -> None:
    path = _write(tmp_path, SAID[form])

    answer = _edit(path, "deleteEntityPort")

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    line = _connecting(path)  # of the file as it is written
    assert (said["code"], said["line"], said["port"]) == ("deleted_port_named", line, "Plain")
    assert said["message"].startswith(f"Line {line} still names 'Plain' of '")
    assert said["message"].endswith("which may be a node of 'Take'. If so, take it out there.")


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
@pytest.mark.parametrize("form", OF_ANOTHER)
def test_a_port_of_another_class_is_left(tmp_path: Path, form: str, op: str) -> None:
    path = _write(tmp_path, OF_ANOTHER[form])
    edges = _edges(path)
    flow = path.read_text(encoding="utf-8").partition("Alias = Take")[2]

    answer = _edit(path, op)

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert path.read_text(encoding="utf-8").partition("Alias = Take")[2] == flow
    assert _edges(path) == edges


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
def test_a_class_the_body_names_again_is_said_and_left(tmp_path: Path, op: str) -> None:
    path = _write(tmp_path, "Take = Other\nx, z = Take(), 1\n" + C)
    edges = _edges(path)

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    assert [w["line"] for w in answer["warnings"]] == [_line_of(path, "connect(m.A")]
    assert _edges(path) == edges


# ── One name that holds two classes ───────────────────────────────────


@pytest.mark.parametrize(
    ("body", "after"),
    [
        (
            "x = Take()\nconnect(m.A, x.Plain)\nx = Other()\nconnect(m.A, x.Plain)\n",
            ["x.New", "x.Plain"],
        ),
        (
            "if YES:\n    x = Take()\n    connect(m.A, x.Plain)\n"
            "else:\n    x = Other()\n    connect(m.A, x.Plain)\n",
            ["x.New", "x.Plain"],
        ),
        ("x = None\nif YES:\n    x = Take()\n" + C, ["x.New"]),
        ("x = Other()\nconnect(m.A, x.Plain)\nif NO:\n    x = Take()\n", ["x.Plain"]),
        (
            "x = Other()\nif NO:\n    x = Take()\nelse:\n    connect(m.A, x.Plain)\n",
            ["x.Plain"],
        ),
    ],
    ids=["one after the other", "a branch each", "none first", "made below", "the other branch"],
)
def test_each_word_is_read_where_it_stands(tmp_path: Path, body: str, after: list[str]) -> None:
    path = _write(tmp_path, body)
    count = len(_edges(path))

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    lines = path.read_text(encoding="utf-8").splitlines()
    assert [ln.split("m.A, ")[1].rstrip(")") for ln in lines if "m.A, " in ln] == after
    assert len(_edges(path)) == count


@pytest.mark.parametrize(
    "body",
    [
        "if YES:\n    x = Take()\nelse:\n    x = Other()\n" + C,
        "x = Take()\nfor _ in range(2):\n    connect(m.A, x.Plain)\n    x = Other()\n",
        "try:\n    x = Take()\nexcept ValueError:\n    x = Other()\n" + C,
        "x = Take()\nif NO:\n    x, z = pair()\n" + C,
        "wire(m, Take())\nwire(m, Other())\n",
        "x = Other()\n\ndef join():\n    connect(m.A, x.Plain)\n\nx = Take()\njoin()\n",
    ],
    ids=["an if", "a loop", "a try", "one not read", "a function given each", "a function's"],
)
def test_a_word_renamed_in_doubt_is_said(tmp_path: Path, body: str) -> None:
    """The word of a node that is one of the class on one way and may be
    another's on the other: renamed as before, and no longer without a word."""
    path = _write(tmp_path, body)
    line = _connecting(path)

    answer = _edit(path, "renamePort")

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    assert (said["code"], said["line"]) == ("renamed_port_named", line)
    node = "b" if "wire(" in body else "x"
    assert said["message"] == (
        f"Line {line} now names 'New' of '{node}', which may be a node of another class. "
        "If so, write 'Plain' there."
    )
    assert f"{node}.New" in path.read_text(encoding="utf-8").splitlines()[line - 1]


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
def test_a_node_made_at_import_is_said(tmp_path: Path, op: str) -> None:
    """Such a node belongs to no graph, so the file builds neither before nor
    after; the word on it is said all the same."""
    path = _write(tmp_path, "connect(m.A, MADE.Plain)\n")
    text = path.read_text(encoding="utf-8")
    path.write_text(text.replace("Alias = Take\n", "Alias = Take\nMADE = Take()\n"), "utf-8")

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    assert said["line"] == _connecting(path)
    assert " still names 'Plain' of 'MADE', which may be a node of 'Take'." in said["message"]


# ── A word that is computed ───────────────────────────────────────────


@pytest.mark.parametrize(
    ("body", "node", "by"),
    [
        (
            "w = Take()\nx = w\nfor p in ('Plain', 'Second'):\n    connect(m.A, getattr(x, p))\n",
            "x",
            "getattr(x, p)",
        ),
        ("x = Take()\nby_name(m, x, 'Plain')\n", "b", "getattr(b, port)"),
    ],
    ids=["in a loop", "in a function"],
)
@pytest.mark.parametrize(
    ("op", "cure"),
    [("renamePort", "write 'New' there"), ("deleteEntityPort", "take it out there")],
)
def test_a_computed_word_is_said(
    tmp_path: Path, body: str, node: str, by: str, op: str, cure: str
) -> None:
    path = _write(tmp_path, body)

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    line = _line_of(path, by)
    assert said["line"] == line
    assert said["message"] == f"Line {line} may name 'Plain' of '{node}', by {by}. If so, {cure}."


# ── What an editor draws, and other files ─────────────────────────────


@pytest.mark.parametrize("form", ["an item of what a function returns", "a with"])
def test_a_node_the_editor_draws_is_followed(tmp_path: Path, form: str) -> None:
    """The editor names the nodes of the class it draws, which a run made."""
    path = _write(tmp_path, SAID[form])
    drawn = [{"file": str(path), "workflow": "flow", "instances": ["x"]}]

    answer = _edit(path, "renamePort", usedIn=drawn)

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert _edges(path) == ["New"]


IMPORTS = "from tasks import Make, Take\nfrom helpers import join"


def _two_files(folder: Path, body: str, imports: str = "from tasks import Make, Take") -> Path:
    (folder / "tasks.py").write_text(HEAD, encoding="utf-8")
    path = _write(folder, body)
    flow = path.read_text(encoding="utf-8").partition("Alias = Take\n")[2]
    first = f"import tasks\n{imports}\nfrom wfpy import connect, workflow\n"
    path.write_text(first + flow, encoding="utf-8")
    return path


def _uses(folder: Path) -> list[dict[str, Any]]:
    request = {"file": str(folder / "tasks.py"), "op": "portUses", "args": {"entity": "Take"}}
    answer = _handle_request(request)
    assert answer.status == "ok" and answer.diagnostic is not None, answer
    return [use for use in answer.diagnostic["usedIn"] if use["file"] != str(folder / "tasks.py")]


@pytest.mark.parametrize(
    ("body", "imports", "instances"),
    [
        ("x: Take = Take()\n" + C, "from tasks import Make, Take", ["x"]),
        ("x, z = Take(), Make()\n" + C, "from tasks import Make, Take", ["x"]),
        ("x = tasks.Take()\n" + C, "from tasks import Make", ["x"]),
        ("x = T()\n" + C, "from tasks import Make, Take as T", ["x"]),
        ("x = Alias()\n" + C, "from tasks import Alias, Make", ["x"]),
        ("wired()\n", "from tasks import Make, Take", None),
        ("x = one()\n" + C, "from tasks import Make, Take", None),
    ],
    ids=["annotated", "tuple", "dotted", "import as", "alias", "wired", "returned"],
)
def test_a_node_in_another_file_is_followed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, body: str, imports: str, instances: Any
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    path = _two_files(tmp_path, body, imports)
    uses = _uses(tmp_path)

    if instances is not None:
        assert uses == [{"file": str(path), "workflow": "flow", "instances": instances}]
    else:
        # The file is named, for what a function of it makes.
        assert {use["file"] for use in uses} == {str(path)}
    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    after = path.read_text(encoding="utf-8")
    assert ".Plain" not in after and ".New)" in after


def test_a_word_left_in_another_file_is_said_with_the_file(tmp_path: Path) -> None:
    path = _two_files(tmp_path, SAID["an item of a list"])
    line = _connecting_in(path)

    renamed = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))
    (said,) = renamed["warnings"]
    assert (said["file"], said["line"]) == (str(path), line)
    assert said["message"].startswith(f"Line {line} of flow.py still names 'Plain' of 'xs[0]'")

    deleted = _edit(
        tmp_path / "tasks.py", "deleteEntityPort", portName="Second", usedIn=_uses(tmp_path)
    )
    assert deleted["warnings"] == []


#: The body, another file it goes through, and what a rename and a deletion
#: do: the file of the word that is followed or, with "said", that is said.
THROUGH = {
    "a subclass there": ("x = Heir()\n" + C, "from tasks import Heir, Make", "", "flow.py"),
    "a subclass here": (
        "x = Sub()\n" + C,
        "from tasks import Make, Take\n\n\nclass Sub(Take):\n    pass\n\n",
        "",
        "flow.py",
    ),
    "a function here that makes it by its module": (
        "x = made()\n" + C,
        "from tasks import Make\n\n\ndef made():\n    return tasks.Take()\n",
        "",
        "flow.py",
    ),
    "a class here that takes its ports by a call": (
        "x, z = Odd(), Make()\n" + C,
        "from tasks import Make, Take\n\n\ndef pick(ports):\n    return ports\n\n\n"
        "class Odd(Take):\n    class Ports(pick(Take.Ports)):\n        pass\n\n",
        "",
        "flow.py said",
    ),
    "a task here that takes its ports by a call": (
        "x, z = Odd(), Make()\n" + C,
        "from tasks import Make, Take\nfrom wfpy import task\n\n\n"
        "def pick(ports):\n    return ports\n"
        "\n\n@task\nclass Odd(Take):\n    class Ports(pick(Take.Ports)):\n        pass\n\n",
        "",
        "flow.py said",
    ),
    "a list of classes": (
        "x = KINDS[0]()\n" + C,
        "from tasks import Make, Take\n\nKINDS = [Take]\n",
        "",
        "flow.py said",
    ),
    "a function that returns one": (
        "x = made()\n" + C,
        "from tasks import Make\nfrom helpers import made",
        "def made():\n    return Take()\n",
        "flow.py said",
    ),
    "a function that is given it": (
        "x = Take()\njoin(m, x)\n",
        "from tasks import Make, Take\nfrom helpers import join",
        "def join(a, b):\n    connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a function that makes it": (
        "joined(m)\n",
        "from tasks import Make\nfrom helpers import joined",
        "def joined(a):\n    b = Take()\n    connect(a.A, b.Plain)\n",
        "helpers.py",
    ),
}


@pytest.mark.parametrize("form", THROUGH)
def test_a_node_that_goes_through_another_file_is_followed_or_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, form: str
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    body, imports, helper, where = THROUGH[form]
    path = _two_files(tmp_path, body, imports)
    if helper:
        text = f"from tasks import Take\nfrom wfpy import connect\n\n\n{helper}"
        (tmp_path / "helpers.py").write_text(text, encoding="utf-8")
    name, _, said = where.partition(" ")
    line = _connecting_in(tmp_path / name)
    there = (str(tmp_path / name), line)
    uses = _uses(tmp_path)
    assert name in {Path(use["file"]).name for use in uses}

    deleted = _edit(tmp_path / "tasks.py", "deleteEntityPort", usedIn=uses)
    if said:
        # The class has its port again, for the rename below.
        (tmp_path / "tasks.py").write_text(HEAD, encoding="utf-8")
        assert deleted["status"] == "ok", deleted
        assert [(w["file"], w["line"]) for w in deleted["warnings"]] == [there]
    else:
        assert deleted["status"] == "error", deleted
        assert f"(line {line} of {name}): delete its connections first" in deleted["message"]

    renamed = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)
    assert renamed["status"] == "ok", renamed
    assert [(w["file"], w["line"]) for w in renamed["warnings"]] == ([there] if said else [])
    assert (".New)" in (tmp_path / name).read_text(encoding="utf-8")) is not bool(said)
    assert path.read_text(encoding="utf-8").count(".Plain") == (where == "flow.py said")


@pytest.mark.parametrize(
    "made",
    ["flow_of(2)()", "helpers.flow_of(2)()", "[flow_of(2)()][0]", "[helpers.flow_of(2)()][0]"],
)
def test_a_node_of_a_workflow_that_another_file_builds_is_left(tmp_path: Path, made: str) -> None:
    """The workflow has a port of the same word, which the source does not say."""
    imports = "import helpers\nfrom helpers import flow_of\nfrom tasks import Make, Take"
    path = _two_files(tmp_path, f"x, y = {made}, Take()\n{C}connect(m.A, y.Plain)\n", imports)
    (tmp_path / "helpers.py").write_text(
        "from tasks import Take\nfrom wfpy import workflow\n\nTAKES = {'Plain': str}\n\n\n"
        "def flow_of(n):\n"
        "    @workflow(inputs=TAKES, outputs={})\n    def inner():\n        Take()\n\n"
        "    return inner\n",
        encoding="utf-8",
    )

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    after = path.read_text(encoding="utf-8")
    assert "x.Plain" in after and "y.New" in after


def test_a_node_given_on_through_two_files_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A file that connects the node is named, however many functions gave it
    on; one that only takes a text, and connects nothing, is not."""
    monkeypatch.syspath_prepend(str(tmp_path))
    imports = "from tasks import Make, Take\nfrom helpers import join, shout"
    _two_files(tmp_path, "x = Take()\nshout('go')\njoin(m, x)\n", imports)
    for name, text in {
        "helpers": "from last import wire\nfrom loud import shout\n\n\n"
        "def join(a, b):\n    wire(a, b)\n",
        "loud": "def shout(text):\n    return text.upper()\n",
        "last": "from wfpy import connect\n\n\ndef wire(a, b):\n    connect(a.A, b.Plain)\n",
    }.items():
        (tmp_path / f"{name}.py").write_text(text, encoding="utf-8")
    uses = _uses(tmp_path)
    assert {Path(use["file"]).name for use in uses} == {"flow.py", "last.py"}

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    assert [(w["file"], w["line"]) for w in answer["warnings"]] == [(str(tmp_path / "last.py"), 5)]


@pytest.mark.parametrize("helper", [False, True], ids=["the workflow", "a helper"])
def test_a_word_in_two_parts_is_said_in_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, helper: bool
) -> None:
    """The file has the word nowhere as the edit is given it."""
    monkeypatch.syspath_prepend(str(tmp_path))
    end = "connect(m.A, getattr(x, 'Pla' 'in'))\n"
    body = "join(m)\n" if helper else f"w = Take()\nx = w\n{end}"
    path = _two_files(tmp_path, body, IMPORTS)
    text = "from tasks import Take\nfrom wfpy import connect\n\n\ndef join(m):\n"
    text += f"    x = Take()\n    {end}"
    (tmp_path / "helpers.py").write_text(text if helper else "join = None\n", encoding="utf-8")
    path = tmp_path / "helpers.py" if helper else path

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    line = _line_of(path, "getattr")
    assert [(w["file"], w["line"]) for w in answer["warnings"]] == [(str(path), line)]


@pytest.mark.parametrize(
    "flow",
    [
        "@workflow(inputs={}, outputs={})\ndef made():\n    m, x = Make(), [Take()][0]\n",
        "def made():\n    @workflow(inputs={}, outputs={})\n    def inner():\n"
        "        m = Make()\n        x = Take()\n",
        "def made():\n    @workflow(inputs={}, outputs={})\n    def inner():\n"
        "        m = Make()\n        x = tasks.Take()\n",
    ],
    ids=["a workflow", "a factory", "a factory, by the module"],
)
def test_a_file_that_runs_a_workflow_with_the_node_is_not_named(tmp_path: Path, flow: str) -> None:
    """The node is the inner workflow's: no line of the outer one has it. Nor
    is a file that has the class in an annotation alone."""
    imports = "import tasks\nfrom tasks import Make, Take\nfrom wfpy import workflow\n\n\n"
    (tmp_path / "tasks.py").write_text(HEAD, encoding="utf-8")
    (tmp_path / "inner.py").write_text(f"{imports}{flow}", encoding="utf-8")
    outer = "from inner import made\n\n\ndef start(connect):\n    return made()\n"
    (tmp_path / "outer.py").write_text(outer, encoding="utf-8")
    typed = "from tasks import Take\n\n\ndef note(node: Take) -> Take:\n    return node\n"
    (tmp_path / "typed.py").write_text(typed, encoding="utf-8")

    assert {Path(use["file"]).name for use in _uses(tmp_path)} == {"inner.py"}


def test_one_engine_edits_twice(tmp_path: Path) -> None:
    """The second edit reads the file as the first one left it."""
    path = _write(tmp_path, "x = Take()\n" + C + "y, z = Take(), Other()\nconnect(m.A, y.Plain)\n")
    drawn = [{"file": str(path), "workflow": "flow", "instances": ["x"]}]
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)

    for old, new in (("Plain", "New"), ("New", "Newer")):
        engine.rename_port(entity="Take", portName=old, newValue=new, usedIn=drawn)
    (flow,) = engine._workflow_defs_in_file()
    assert engine.module.code_for_node(flow).count(".Newer") == 2
    engine.save()

    assert engine.warnings == []
    after = path.read_text(encoding="utf-8")
    assert "connect(m.A, x.Newer)" in after and "connect(m.A, y.Newer)" in after
    assert _edges(path) == ["Newer", "Newer"]


def test_an_index_reads_a_name_again_in_a_new_text(tmp_path: Path) -> None:
    path = tmp_path / "kit.py"
    index = ProjectIndex(tmp_path)
    index.use_text(path, "from wfpy import task as made\n")
    assert index.binding(path, "made") == External("wfpy", "task")

    index.use_text(path, "def made():\n    pass\n")

    assert index.binding(path, "made") == Definition(path.resolve(), "made")


def test_an_attribute_that_is_no_port_is_left_in_another_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    own = (
        "from tasks import Make, Take\nfrom wfpy import Port, task\n\n\n@task\nclass Own:\n"
        '    Plain = "a setting"\n\n    class Ports:\n        B = Port[str](direction="in")\n\n'
        "    def action(self, B):\n        return None\n"
    )
    body = "x, z = Take(), Own()\nconnect(m.A, x.Second)\nkept = z.Plain\n"
    path = _two_files(tmp_path, body, own)
    before = path.read_text(encoding="utf-8")

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert path.read_text(encoding="utf-8") == before


def test_a_file_that_cannot_be_read_refuses_the_edit(tmp_path: Path) -> None:
    path = _write(tmp_path, "x = Take()\nconnect(m.A, x.Second)\n")
    before = path.read_text(encoding="utf-8")
    (tmp_path / "broken.py").write_text("x.Plain, def broken(:\n", encoding="utf-8")
    uses = [{"file": str(tmp_path / "broken.py"), "workflow": "", "instances": []}]

    answer = _edit(path, "renamePort", usedIn=uses)

    assert (answer["status"], answer.get("code")) == ("error", "port_uses_unreadable"), answer
    assert answer["message"].startswith("broken.py cannot be read, so it cannot be followed: ")
    assert path.read_text(encoding="utf-8") == before


def _connecting_in(path: Path) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    return next(i for i, line in enumerate(lines, 1) if ".Plain" in line)


def test_a_deletion_is_refused_for_a_node_in_another_file(tmp_path: Path) -> None:
    path = _two_files(tmp_path, "wired()\n")
    uses = _uses(tmp_path)

    answer = _edit(tmp_path / "tasks.py", "deleteEntityPort", usedIn=uses)

    assert (answer["status"], answer["file"]) == ("error", str(path)), answer
    line = _connecting_in(path)
    assert answer["message"] == (
        f"port 'Plain' of 'b' is connected in 'wired' (line {line} of flow.py): "
        "delete its connections first"
    )


# ── The written file, run ─────────────────────────────────────────────


def test_the_file_a_rename_leaves_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capfd: pytest.CaptureFixture[str]
) -> None:
    body = "x, z = Take(), Other()\nw = x\nconnect('Go', w.Second)\nconnect('Go', one().Second)\n"
    path = _write(tmp_path, body)
    text = path.read_text(encoding="utf-8").replace("'Go': bool", "'Go': str")
    path.write_text(text.replace("    m = Make()\n", ""), encoding="utf-8")

    answer = _edit(path, "renamePort", portName="Second")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    out = str(tmp_path / "out")
    monkeypatch.setattr("sys.argv", ["wfpy", "run", str(path), "-i", "Go=a", "--out-dir", out])
    main()
    assert capfd.readouterr().out.count("taken a;") == 2
