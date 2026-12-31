"""A port renamed or deleted, where a workflow names it on a node made in any way.

`renamePort` and `deleteEntityPort` followed the port on a node made as
`x = Take()` only: with `x, z = Take(), Other()`, `x = w` or `x = one()` they
answered `ok` and left the old word, and the file no longer built. Every word
is followed where the file says that the node is one of the class, and said,
with its line and what to write, where the file does not.
"""

from __future__ import annotations

import re
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import libcst as cst
import pytest

from wfpy import _node_ports, rewrite
from wfpy._graph_export import export_graph_json
from wfpy._project_index import Definition, External, ProjectIndex
from wfpy.cli import _find_workflows, _load_module, main
from wfpy.rewrite import RewriteEngine, load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """import builtins
import copy
import dataclasses
import enum
import functools
import operator
from contextlib import nullcontext
from functools import partial
from types import SimpleNamespace
from typing import NamedTuple

from wfpy import Port, action, connect, guard, if_, task, workflow

YES = True
NO = False


@task
class Make:
    class Ports:
        A = Port[str](direction="out")
        Plain = Port[str](direction="out")

    _sent: bool = False

    @guard(lambda self: not self._sent)
    @action(produces={"A": 1})
    def go(self) -> str:
        self._sent = True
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
    "wire_all_of": (
        "def wire_all_of(nodes):\n    n = SimpleNamespace(**nodes)\n    connect(n.m.A, n.x.Plain)\n"
    ),
    "Pair": "@dataclasses.dataclass\nclass Pair:\n    make: object\n    take: object = None\n",
    "Named": "class Named(NamedTuple):\n    make: object\n    take: object\n",
    "Given": "class Given:\n    def __init__(self, take):\n        self.take = take\n",
    "paired": "def paired():\n    return Pair(None, Take())\n",
    "wire_pair": "def wire_pair(a, pair):\n    connect(a.A, pair.take.Plain)\n",
    "Filled": (
        "@dataclasses.dataclass\nclass Filled:\n"
        "    take: object = dataclasses.field(default_factory=Take)\n"
    ),
    "Kind": "class Kind(enum.Enum):\n    T = (Take,)\n",
    "Kit": ("class Kit:\n    kind = Take\n\n    def make(self):\n        return self.kind()\n"),
    "fill": "def fill(xs):\n    xs.append(Take())\n",
    "fill_with": "def fill_with(xs, *, one):\n    xs.append(one)\n",
    "fit": "def fit(holder):\n    holder.x = Take()\n",
    "kept": "@functools.lru_cache(maxsize=None)\ndef kept():\n    return Take()\n",
    "listed": (
        "def as_it_is(fn):\n    return fn\n\n\n@as_it_is\ndef listed():\n    return Take()\n"
    ),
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
    "a class in the body": "class Join:\n    x = Take()\n    connect(m.A, x.Plain)\n",
    "a class in the body with its own": (
        "x = Other()\n\nclass Join:\n    x, y = Take(), 1\n    connect(m.A, x.Plain)\n"
    ),
    "a function whose calls are kept": "x = kept()\n" + C,
    "a function that a decorator gives back": "x = listed()\n" + C,
    "getattr by a second name": "x = Take()\nget = getattr\nconnect(m.A, get(x, 'Plain'))\n",
    "getattr of builtins": "x = Take()\nconnect(m.A, builtins.getattr(x, 'Plain'))\n",
    "the method that getattr calls": "x = Take()\nconnect(m.A, x.__getattr__('Plain'))\n",
    "attrgetter": "x = Take()\nconnect(m.A, operator.attrgetter('Plain')(x))\n",
    "the class's own Ports": "x = Take()\nconnect(m.A, x.Second)\nkept = Alias.Ports.Plain\n",
}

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
    "a comprehension over names": (
        "x, y = Take(), Take()\n[connect(m.A, n.Plain) for n in (x, y)]\n"
    ),
    "a function of any number": "x = Take()\nwire_all(m, x)\n",
    "a function given a list of ends": "ends = (m, Take())\nwire(*ends)\n",
    "a function that makes it for want of one": "wire_or(m)\n",
    "an or": "x = None or Take()\n" + C,
    "the first of a sorted list": "x = sorted([Take()], key=id)[0]\n" + C,
    "getattr of one": "x, z = pair()\nconnect(m.A, getattr(x, 'Plain'))\n",
    "a class the body names again, in a tuple": "Other = Take\nx, z = Other(), 1\n" + C,
    "every name of the body": "x = Take()\nwire_all_of(locals())\n",
    "every name of the body, by vars": "x = Take()\nwire_all_of(vars())\n",
    "a dataclass": "n = Pair(m, Take())\nconnect(m.A, n.take.Plain)\n",
    "a dataclass, by its key": "n = Pair(make=m, take=Take())\nconnect(m.A, n.take.Plain)\n",
    "a NamedTuple": "n = Named(m, Take())\nconnect(m.A, n.take.Plain)\n",
    "an object of a class that is given it": "n = Given(Take())\nconnect(m.A, n.take.Plain)\n",
    "a function that returns a dataclass": "n = paired()\nconnect(m.A, n.take.Plain)\n",
    "a function that is given a dataclass": "wire_pair(m, Pair(m, Take()))\n",
    "a dataclass that makes it": "n = Filled()\nconnect(m.A, n.take.Plain)\n",
    "an Enum": "x = Kind.T.value[0]()\n" + C,
    "a class that a class keeps": "x = Kit().make()\n" + C,
    "an attribute set by its name": (
        "h = SimpleNamespace()\nsetattr(h, 'x', Take())\nconnect(m.A, h.x.Plain)\n"
    ),
    "a list by its second name": (
        "xs = []\nys = xs\nys.append(Take())\nconnect(m.A, xs[0].Plain)\n"
    ),
    "a list that is added to": "xs = []\nxs += [Take()]\nconnect(m.A, xs[0].Plain)\n",
    "a list that a function fills": "xs = []\nfill(xs)\nconnect(m.A, xs[0].Plain)\n",
    "a list that a function fills with it": (
        "xs = []\nfill_with(xs, one=Take())\nconnect(m.A, xs[0].Plain)\n"
    ),
    "an object that a function fills": ("h = SimpleNamespace()\nfit(h)\nconnect(m.A, h.x.Plain)\n"),
    "a class by its name's text": "x = globals()['Take']()\n" + C,
    "a text that is run": "x = eval('Take()')\n" + C,
    "a string in two parts": "w = Take()\nx = w\nconnect(m.A, getattr(x, 'Plain' ''))\n",
}

HAD = "x = Take()\nconnect(m.A, x.Second)\n"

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
    "a dataclass that has none": "y, n = Take(), Pair(m, Other())\nconnect(m.A, n.take.Plain)\n",
    "a class the body names again": "Take = Other\nx, z = Take(), 1\n" + C,
    "a class with another name": "y, kind = Take(), Other\nx = kind()\n" + C,
    "a list that a function reads": "y, xs = Take(), [Other()]\nprint(xs, y)\n"
    "connect(m.A, xs[0].Plain)\n",
    "a name that had one": HAD + "x = Other()\n" + C,
    "a name that had one, in a tuple": HAD + "x, y = Other(), 1\n" + C,
    "a name that had one, deleted": HAD + "del x\nx = Other()\n" + C,
    "a name that had one, in a loop": HAD + "for x in [Other()]:\n    connect(m.A, x.Plain)\n",
    "a name that had one, in a with": (
        HAD + "with nullcontext(Other()) as x:\n    connect(m.A, x.Plain)\n"
    ),
    "a name that had one, in a match": (
        HAD + "match Other():\n    case x:\n        connect(m.A, x.Plain)\n"
    ),
    "a name that had one, in a comprehension": (
        HAD + "[connect(m.A, x.Plain) for x in [Other()]]\n"
    ),
    "a name that had one, in a class": (
        HAD + "class Join:\n    x = Other()\n    connect(m.A, x.Plain)\n"
    ),
    "a name that had one, the word computed": (
        HAD + "x = Other()\nfor p in ('Plain',):\n    connect(m.A, getattr(x, p))\n"
    ),
}


@pytest.fixture(autouse=True)
def _files_of_this_test() -> Iterator[None]:
    """A run imports the files of a test by names that the next one has too."""
    yield
    for name in ("tasks", "helpers", "others", "last", "loud"):
        sys.modules.pop(name, None)


def _names(text: str, helper: str) -> bool:
    return re.search(rf"\b{helper}\b", text) is not None


def _write(folder: Path, body: str, name: str = "flow.py", top: str = "") -> Path:
    path = folder / name
    used = [text for helper, text in HELPERS.items() if _names(body, helper)]
    every = "".join([body, *used])  # one of them may call another
    used = [text for helper, text in HELPERS.items() if _names(every, helper)]
    lines = "".join(
        f"    {line}\n" if line else "\n" for line in ["m = Make()", *body.splitlines()]
    )
    inputs = "{'Go': bool}" if "'Go'" in body else "{}"
    flow = f"@workflow(inputs={inputs}, outputs={{}})\ndef flow() -> None:\n{lines}"
    path.write_text("\n\n".join([HEAD, *used, *([top] if top else []), flow]), encoding="utf-8")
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


def _said_and_left(path: Path, op: str, **args: Any) -> None:
    """The word is not changed, and is said with its line."""
    edges = _edges(path)

    answer = _edit(path, op, **args)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    assert said["line"] == _connecting(path) == _line_of(path, "connect(m.A")
    assert " still names 'Plain' of 'x', which may be a node of 'Take'. If so, " in said["message"]
    assert _edges(path) == edges


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
@pytest.mark.parametrize(
    "top",
    [
        "def made():\n    return Take()\n\n\ndef made():\n    return Other()\n",
        "def made():\n    return Take()\n\n\ndef another():\n    return Other()\n"
        "\n\nmade = another\n",
        "if NO:\n    def made():\n        return Take()\nelse:\n"
        "    def made():\n        return Other()\n",
        "def instead(fn):\n    return lambda: Other()\n\n\n"
        "@instead\ndef made():\n    return Take()\n",
        "def made():\n    return Take()\n\n\ndef change():\n    global made\n    made = Other\n"
        "\n\nchange()\n",
        "def inner():\n    return Take()\n\n\ninner = Other\n\n\ndef made():\n    return inner()\n",
    ],
    ids=["written twice", "bound again", "in an if", "decorated", "by a function", "within"],
)
def test_a_function_that_another_takes_the_place_of_is_not_read(
    tmp_path: Path, top: str, op: str
) -> None:
    """`x = made()` holds an `Other`: the first `def made()` says a `Take`."""
    _said_and_left(_write(tmp_path, "x = made()\n" + C, top=top), op)


def test_a_class_that_another_takes_the_place_of_is_not_read(tmp_path: Path) -> None:
    for number, top in enumerate(["Take = Other\n", "if YES:\n    Take = Other\n"]):
        folder = tmp_path / str(number)
        folder.mkdir()
        path = _write(folder, "x = Take()\n" + C, top=top)
        deleted = _edit(path, "deleteEntityPort")
        assert deleted["message"] == (
            f"port 'Plain' of 'x' is connected in 'flow' (line {_connecting(path)} of flow.py): "
            "delete its connections first"
        )
        # An editor is told no node of the class, and none is renamed by its answer.
        assert _named_by(path) == []
        _said_and_left(path, "renamePort", usedIn=[])


def test_a_class_that_another_takes_the_place_of_is_not_read_elsewhere(tmp_path: Path) -> None:
    path = _two_files(tmp_path, "x = Take()\n" + C)
    tasks = tmp_path / "tasks.py"
    tasks.write_text(HEAD + "\n\nif YES:\n    Take = Other\n", encoding="utf-8")
    before = path.read_text(encoding="utf-8")
    uses = _named_by(tasks)
    assert uses == [{"file": str(path), "workflow": "", "instances": []}]

    answer = _edit(tasks, "renamePort", usedIn=uses)

    (said,) = answer["warnings"]
    assert (said["file"], said["line"]) == (str(path), _connecting_in(path))
    assert path.read_text(encoding="utf-8") == before


@pytest.mark.parametrize(
    ("params", "make", "said"),
    [
        ("kind", "x = kind()", True),
        ("kind=Take", "own = kind\n    x = own()", True),
        ("kinds: dict", "x = kinds['t']()", True),
        ("count: int", "x = [Other() for _ in range(count)][0]", False),
        ("count=1", "x = [Other()][count - 1]", False),
    ],
)
def test_a_workflow_may_be_given_the_class_but_not_as_a_number(
    tmp_path: Path, params: str, make: str, said: bool
) -> None:
    top = f"@workflow(inputs={{}}, outputs={{}})\ndef inner({params}):\n    m = Make()\n"
    path = _write(tmp_path, "c = 0\n", top=f"{top}    {make}\n    connect(m.A, x.Plain)\n")

    answer = _edit(path, "renamePort")

    lines = [_line_of(path, "x.Plain")] if said else []
    assert (answer["status"], [w["line"] for w in answer["warnings"]]) == ("ok", lines), answer


def test_the_last_line_that_names_a_class_says_which(tmp_path: Path) -> None:
    path = _write(tmp_path, "x = Kept()\n" + C, top="Kept = Other\nKept = Take\n")

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert _edges(path) == ["New"]


# ── A connection by another name, and by what a construct is given ────

#: What a file has for wfpy's `connect`: at its top, first in the function that
#: calls it, and the name.
LINKS = {
    "imported as": ("from wfpy import connect as link\n", "", "link"),
    "of the module imported as": ("import wfpy as w\n", "", "w.connect"),
    "given a name": ("link = connect\n", "", "link"),
    "imported in the body": ("", "from wfpy.graph import connect as link\n", "link"),
}


@pytest.mark.parametrize("by", ["flow", "join"])
@pytest.mark.parametrize("link", LINKS)
def test_a_connection_by_another_name_is_one(tmp_path: Path, link: str, by: str) -> None:
    top, first, name = LINKS[link]
    if by == "flow":
        path = _write(tmp_path, f"{first}x, z = Take(), Other()\n{name}(m.A, x.Plain)\n", top=top)
    else:
        lines = f"{first}{name}(a.A, x.Plain)\n".splitlines(keepends=True)
        top += "\n\ndef join(a, x):\n" + "".join(f"    {line}" for line in lines)
        path = _write(tmp_path, "join(m, Take())\n", top=top)

    deleted = _edit(path, "deleteEntityPort")
    renamed = _edit(path, "renamePort")

    line = _line_of(path, "x.New")
    assert deleted["message"] == (
        f"port 'Plain' of 'x' is connected in '{by}' (line {line} of flow.py): "
        "delete its connections first"
    )
    assert (renamed["status"], renamed["warnings"]) == ("ok", []), renamed
    assert _edges(path) == ["New"]


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
@pytest.mark.parametrize("link", ["link(a.A, end)", "branch(a.A)", "held.connect(a.A, end)"])
def test_a_function_of_a_list_that_connects_is_read(tmp_path: Path, link: str, op: str) -> None:
    """No workflow names it, and the word is in no connection."""
    top = (
        "from wfpy import connect as link, if_ as branch\n\n\n"
        f"def join(a, xs, held):\n    end = xs[0].Plain\n    {link}\n    return end\n\n\n"
        "JOINS = [join]\n"
    )
    body = "connect(m.A, JOINS[0](Make(), [Take()], SimpleNamespace(connect=connect)))\n"
    path = _write(tmp_path, body, top=top)

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    assert said["line"] == _connecting(path) == _line_of(path, "end = xs[0]")
    assert " still names 'Plain' of 'xs[0]', which may be a node of 'Take'." in said["message"]


DATABASE = "class Database:\n    def connect(self, *given):\n        given[0].extend(given[1:])\n"


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
def test_the_connect_of_another_may_keep_the_node(tmp_path: Path, op: str) -> None:
    body = "xs = []\nDatabase().connect(xs, Take())\nconnect(m.A, xs[0].Plain)\n"
    path = _write(tmp_path, body, top=DATABASE)

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    assert said["line"] == _connecting(path)
    assert " still names 'Plain' of 'xs[0]', which may be a node of 'Take'." in said["message"]


def test_the_connect_of_another_makes_no_connection(tmp_path: Path) -> None:
    path = _write(tmp_path, "x = Take()\nDatabase().connect([], x.Plain)\n", top=DATABASE)

    answer = _edit(path, "deleteEntityPort")

    assert answer["message"] == (
        f"port 'Plain' of 'x' is used in 'flow' (line {_connecting(path)} of flow.py): "
        "take it out there first"
    )


#: A port given to a construct, which is a connection from it.
GIVEN = {
    "if_": "c = if_(x.Plain)",
    "loop": "c = loop(x.Plain)",
    "by its keyword": "c = if_(condition=x.Plain)",
    "getattr": "c = if_(getattr(x, 'Plain'))",
    "attrgetter": "c = if_(operator.attrgetter('Plain')(x))",
    "by another name": "c = branch(x.Plain)",
    "in the expression of a with": "with if_(x.Plain).then:\n    y = Other()",
}


@pytest.mark.parametrize("by", ["flow", "given"])
@pytest.mark.parametrize("form", GIVEN)
def test_a_port_given_to_a_construct_is_connected(tmp_path: Path, form: str, by: str) -> None:
    top = "from wfpy import if_ as branch, loop\n"
    if by == "flow":
        path = _write(tmp_path, f"x, z = Make(), Other()\n{GIVEN[form]}\n", top=top)
    else:
        lines = "".join(f"    {line}\n" for line in GIVEN[form].splitlines())
        path = _write(tmp_path, "given(Make())\n", top=f"{top}\n\ndef given(x):\n{lines}")
    line = _connecting(path)

    deleted = _edit(path, "deleteEntityPort", entityType="Make", portDirection="output")
    renamed = _edit(path, "renamePort", entity="Make", portDirection="output")

    assert deleted["message"] == (
        f"port 'Plain' of 'x' is connected in '{by}' (line {line} of flow.py): "
        "delete its connections first"
    )
    assert (renamed["status"], renamed["warnings"]) == ("ok", []), renamed
    graph = _build_workflow_graph(_find_workflows(_load_module(str(path)))["flow"]._wfpy_workflow)
    (connection,) = graph.connections
    assert connection.from_port.port_name == "New"


# ── One name that holds two classes ───────────────────────────────────


@pytest.mark.parametrize(
    "again",
    [
        "x, z = pair()\n",
        "x = Take() if YES else Other()\n",
        "if YES:\n    x = Other()\n",
        "Other = Take\nx = Other()\n",
    ],
    ids=["what a function returns", "one of two", "in an if", "a class the body names again"],
)
def test_a_deletion_is_refused_where_the_name_may_have_one_still(
    tmp_path: Path, again: str
) -> None:
    """The workflow has a node of the class by the name; the lines do not say
    what the name holds at the word."""
    path = _write(tmp_path, HAD + again + C)
    before = path.read_text(encoding="utf-8")

    answer = _edit(path, "deleteEntityPort")

    line = _connecting(path)
    assert (answer["status"], answer.get("code")) == ("error", "port_in_use"), answer
    assert answer["message"] == (
        f"port 'Plain' of 'x' is connected in 'flow' (line {line} of flow.py): "
        "delete its connections first"
    )
    assert path.read_text(encoding="utf-8") == before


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


@pytest.mark.parametrize("op", ["renamePort", "deleteEntityPort"])
@pytest.mark.parametrize(
    ("body", "gives", "by"),
    [
        (
            "w = Take()\nx = w\nfor p in ('Plain', 'Second'):\n    connect(m.A, getattr(x, p))\n",
            "for p in",
            "getattr(x, p)",
        ),
        ("x = Take()\nby_name(m, x, 'Plain')\n", "by_name(m, x", "getattr(b, port)"),
        (
            "w = Take()\nx = w\nnames = {'a': 'Plain'}\nconnect(m.A, getattr(x, names['a']))\n",
            "names = {",
            "getattr(x, names['a'])",
        ),
        (
            "x, z = pair()\nfor p in ('Plain',):\n    connect(m.A, getattr(x, p))\n",
            "for p in",
            "getattr(x, p)",
        ),
    ],
    ids=["in a loop", "given to a function", "in a dict", "of a node that is not read"],
)
def test_a_computed_word_is_said_where_it_is_given(
    tmp_path: Path, body: str, gives: str, by: str, op: str
) -> None:
    """The line to change is the one that has the word, not the `getattr`."""
    path = _write(tmp_path, body)
    count = len(_edges(path))

    answer = _edit(path, op)

    assert answer["status"] == "ok", answer
    (said,) = answer["warnings"]
    line = _line_of(path, gives)
    cure = "write 'New' on" if op == "renamePort" else "take it out of"
    assert said["line"] == line
    assert said["message"] == (
        f"Line {line} gives 'Plain' to {by} of line {_line_of(path, by)}. "
        f"If that is a port of 'Take', {cure} line {line}."
    )
    if op == "renamePort":
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        lines[line - 1] = lines[line - 1].replace("'Plain'", "'New'")
        path.write_text("".join(lines), encoding="utf-8")
        assert _edges(path).count("New") >= 1 and len(_edges(path)) == count


def test_a_word_given_to_two_nodes_is_said_once(tmp_path: Path) -> None:
    body = "w = Take()\nx = y = w\nfor p in ('Plain',):\n"
    body += "    connect(m.A, getattr(x, p))\n    connect(m.A, getattr(y, p))\n"
    path = _write(tmp_path, body)

    answer = _edit(path, "renamePort")

    (said,) = answer["warnings"]
    assert said["line"] == _line_of(path, "for p in")


@pytest.mark.parametrize(
    ("op", "cure"),
    [
        ("renamePort", "write 'New' where that is given"),
        ("deleteEntityPort", "take it out where that is given"),
    ],
)
def test_a_computed_word_that_no_line_has_is_said(tmp_path: Path, op: str, cure: str) -> None:
    path = _write(tmp_path, "w = Take()\nx = w\nconnect(m.A, getattr(x, 'Pla' + 'in'))\n")

    answer = _edit(path, op)

    (said,) = answer["warnings"]
    line = _line_of(path, "getattr(x")
    assert (said["line"], said["message"]) == (
        line,
        f"Line {line} may name 'Plain' of 'x', by getattr(x, 'Pla' + 'in'). If so, {cure}.",
    )


# ── What an editor draws, and other files ─────────────────────────────


@pytest.mark.parametrize("form", ["an item of what a function returns", "a with"])
def test_a_node_the_editor_draws_is_followed(tmp_path: Path, form: str) -> None:
    """The editor names the nodes of the class it draws, which a run made."""
    path = _write(tmp_path, SAID[form])
    drawn = [{"file": str(path), "workflow": "flow", "instances": ["x"]}]

    answer = _edit(path, "renamePort", usedIn=drawn)

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert _edges(path) == ["New"]


@pytest.mark.parametrize(("made", "said"), [("Take()", 0), ("mixed()[1]", 1), ("Other()", 0)])
def test_a_workflow_written_as_a_class_is_read(tmp_path: Path, made: str, said: int) -> None:
    top = (
        "def mixed():\n    return [Other(), Take()]\n\n\n@workflow\nclass wired_here:\n"
        f"    m = Make()\n    x = {made}\n    connections = [(m.A, x.Plain)]\n"
    )
    path = _write(tmp_path, "c = 0\n", top=top)

    answer = _edit(path, "renamePort")

    line = _line_of(path, "connections = ")
    assert (answer["status"], [w["line"] for w in answer["warnings"]]) == ("ok", [line] * said)
    assert ("(m.A, x.New)" in path.read_text(encoding="utf-8")) is (made == "Take()")


def test_a_node_the_editor_draws_by_one_of_two_lines_is_followed_and_said(tmp_path: Path) -> None:
    """The run that drew it made it by one of them; another may be otherwise."""
    path = _write(tmp_path, "x = Other()\nif YES:\n    x, z = pair()\n" + C)
    drawn = [{"file": str(path), "workflow": "flow", "instances": ["x"]}]
    line = _connecting(path)

    answer = _edit(path, "renamePort", usedIn=drawn)

    (said,) = answer["warnings"]
    assert said["message"].startswith(f"Line {line} now names 'New' of 'x', which may be a node ")
    assert _edges(path) == ["New"]


MIXED = "def mixed():\n    return [Other(), Take()]\n"


def _named_by(path: Path) -> list[dict[str, Any]]:
    """What `portUses` answers of the class `Take` of `path`: what an editor
    sends back with each edit."""
    answer = _handle_request({"file": str(path), "op": "portUses", "args": {"entity": "Take"}})
    assert answer.status == "ok" and answer.diagnostic is not None, answer
    uses: list[dict[str, Any]] = answer.diagnostic["usedIn"]
    return uses


@pytest.mark.parametrize(
    "again",
    [
        "x = mixed()[0]\n" + C,
        "for x in mixed():\n    " + C,
        "for kind in (Other, Take):\n    x = kind()\n    " + C,
        "x, z = mixed()\n" + C,
    ],
    ids=["an item", "a for", "a class of a list", "a tuple"],
)
def test_a_name_that_portuses_gives_is_the_class_s_by_its_own_line(
    tmp_path: Path, again: str
) -> None:
    """`portUses` names `x` for the line `x = Take()`; what another line gives
    it is said."""
    path = _write(tmp_path, "x = Take()\n" + C + again, top=MIXED)
    uses = _named_by(path)
    assert uses == [{"file": str(path), "workflow": "flow", "instances": ["x"]}]

    answer = _edit(path, "renamePort", usedIn=uses)

    (said,) = answer["warnings"]
    line = _line_of(path, "connect(m.A")
    assert line > _line_of(path, "x = Take()") + 1
    assert said["message"] == (
        f"Line {line} now names 'New' of 'x', which may be a node of another class. "
        "If so, write 'Plain' there."
    )


@pytest.mark.parametrize(
    "flow",
    [
        "def inner():\n    m = Make()\n    for i in range(2):\n        x = mixed()[i]\n        ",
        "def inner():\n    m, i = Make(), 0\n    while i < 2:\n        x = mixed()[i]\n"
        "        i += 1\n        ",
        "def inner():\n    m = Make()\n    for x in mixed():\n        ",
        "def inner(number=1):\n    m = Make()\n    x = mixed()[number]\n    ",
        "def inner():\n    m = Make()\n    if YES:\n        x = mixed()[1]\n"
        "    else:\n        x = mixed()[0]\n    ",
    ],
    ids=["a for", "a while", "the name of a for", "a parameter", "two lines"],
)
def test_a_node_that_a_run_drew_may_be_another_class_s_the_next_time(
    tmp_path: Path, flow: str
) -> None:
    top = f"{MIXED}\n\n@workflow(inputs={{}}, outputs={{}})\n{flow}{C}"
    path = _write(tmp_path, "c = 0\n", top=top)
    drawn = [{"file": str(path), "workflow": "inner", "instances": ["x"]}]

    answer = _edit(path, "renamePort", usedIn=drawn)

    (said,) = answer["warnings"]
    line = _line_of(path, "connect(m.A")
    assert said["message"].startswith(f"Line {line} now names 'New' of 'x', which may be a node ")


@pytest.mark.parametrize(("first", "said"), [("Take()", 1), ("mixed()[1]", 2)])
def test_a_node_that_a_run_drew_in_one_of_two_workflows_of_a_name(
    tmp_path: Path, first: str, said: int
) -> None:
    build = (
        "def build_{0}():\n    @workflow(inputs={{}}, outputs={{}})\n    def inner():\n"
        "        m, x = Make(), {1}\n        connect(m.A, x.Plain)\n\n    return inner\n"
    )
    top = "\n\n".join([MIXED, build.format(0, first), build.format(1, "mixed()[0]")])
    path = _write(tmp_path, "c = 0\n", top=top)
    drawn = [{"file": str(path), "workflow": "inner", "instances": ["x"]}]

    answer = _edit(path, "renamePort", usedIn=drawn)

    assert len(answer["warnings"]) == said, answer
    assert all(" now names 'New' of 'x', which may " in w["message"] for w in answer["warnings"])


def test_a_class_that_the_workflow_imports_is_followed_in_a_loop(tmp_path: Path) -> None:
    """Its line is the one that `portUses` reads, whatever the turn."""
    body = "for _ in range(2):\n    from tasks import Take\n\n    x = Take()\n    " + C
    path = _two_files(tmp_path, body, "from tasks import Make")
    uses = _uses(tmp_path)
    assert uses == [{"file": str(path), "workflow": "flow", "instances": ["x"]}]

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert "x.New" in path.read_text(encoding="utf-8")


def test_a_class_that_may_have_the_port_is_no_other_class(tmp_path: Path) -> None:
    top = (
        "def pick(ports):\n    return ports\n\n\n"
        "class Odd(Take):\n    class Ports(pick(Take.Ports)):\n        pass\n"
    )
    path = _write(tmp_path, "x = [Odd()][0]\n" + C, top=top)

    answer = _edit(path, "renamePort")

    (said,) = answer["warnings"]
    assert said["line"] == _connecting(path) and " still names 'Plain' of 'x'" in said["message"]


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


@pytest.mark.parametrize(
    ("imports", "made"),
    [
        ("from . import tasks", "tasks.Take()"),
        ("from top.pkg import tasks", "tasks.Take()"),
        ("from . import tasks as kinds", "kinds.Take()"),
        ("if True:\n    from top.pkg import tasks", "tasks.Take()"),
        ("from .. import pkg", "pkg.tasks.Take()"),
    ],
    ids=["from .", "from the package", "as", "in an if", "the package"],
)
def test_a_class_of_a_module_that_a_package_gives_is_followed(
    tmp_path: Path, imports: str, made: str
) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'top'\n", encoding="utf-8")
    package = tmp_path / "top" / "pkg"
    package.mkdir(parents=True)
    for folder in (package.parent, package):
        (folder / "__init__.py").write_text("", encoding="utf-8")
    path = _two_files(package, f"x = {made}\n" + C, f"{imports}\nfrom .tasks import Make")
    text = path.read_text(encoding="utf-8").replace("import tasks\n", "", 1)
    path.write_text(text, encoding="utf-8")
    uses = _uses(package)
    assert uses == [{"file": str(path), "workflow": "flow", "instances": ["x"]}]

    deleted = _edit(package / "tasks.py", "deleteEntityPort", usedIn=uses)
    renamed = _edit(package / "tasks.py", "renamePort", usedIn=uses)

    assert (deleted["status"], deleted["code"]) == ("error", "port_in_use"), deleted
    assert (renamed["status"], renamed["warnings"]) == ("ok", []), renamed
    assert "x.New" in path.read_text(encoding="utf-8")


#: A file that is given the node, and how many entries the edit has for it.
OF_LIBRARIES = {
    "an annotation": (
        "from drawing import Plain\n\n\ndef told(x: Plain.Plain, y: Plain.Plain) -> Plain.Plain:\n"
        "    return Plain.new('RGB', x)\n",
        0,
    ),
    "an optional library": (
        "try:\n    from drawing import Plain\nexcept ImportError:\n    Plain = None\n\n\n"
        "def told(x):\n    return Plain.new(x), Plain.Plain\n",
        0,
    ),
    "imported by the function": (
        "def told(x):\n    from drawing import Plain\n\n    Plain.new(x)\n"
        "    return Plain.open('a').Plain\n",
        0,
    ),
    "the node, twice in a line": ("def told(x):\n    return x.Plain, x.Plain\n", 1),
    "what a library keeps of the file": (
        "from drawing import kept\n\n\ndef told(x):\n    kept.x = x\n    return kept.x.Plain\n",
        1,
    ),
    "a name of another file": (
        "from last import KEPT as kept\n\n\ndef told(x):\n    kept.append(x)\n"
        "    return kept[0].Plain\n",
        1,
    ),
    "a name of another file, imported by the function": (
        "def told(x):\n    from last import KEPT\n\n    KEPT.append(x)\n    return KEPT[0].Plain\n",
        1,
    ),
    "a name of the function's own": (
        "from drawing import kept\n\n\ndef told(x):\n    kept = []\n    kept.append(x)\n"
        "    return kept[0].Plain\n",
        1,
    ),
}


@pytest.mark.parametrize("form", OF_LIBRARIES)
def test_a_name_of_a_library_is_no_node(tmp_path: Path, form: str) -> None:
    """`Image.Image` of `from PIL import Image`, for a port named `Image`."""
    text, count = OF_LIBRARIES[form]
    imports = "from tasks import Make, Take\nfrom others import told"
    _two_files(tmp_path, "x = Take()\ntold(x)\n", imports)
    (tmp_path / "others.py").write_text(text, encoding="utf-8")
    (tmp_path / "last.py").write_text("KEPT = []\n", encoding="utf-8")
    uses = _uses(tmp_path)
    assert {Path(use["file"]).name for use in uses} == {"flow.py", "others.py"}

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    assert answer["status"] == "ok" and len(answer["warnings"]) == count, answer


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
    "a function that gives the port": (
        "x = Take()\nconnect(m.A, its_port(x))\n",
        "from tasks import Make, Take\nfrom helpers import its_port",
        "def its_port(node):\n    return node.Plain\n",
        "helpers.py said",
    ),
    "a function that calls connect by another name": (
        "x = Take()\njoin(m, x)\n",
        "from tasks import Make, Take\nfrom helpers import join",
        "wire = connect\n\n\ndef join(a, b):\n    wire(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a lambda with a name": (
        "x = Take()\njoin(m, x)\n",
        "from tasks import Make, Take\nfrom helpers import join",
        "join = lambda a, b: connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a method": (
        "Joined(Take()).join(m)\n",
        "from tasks import Make, Take\nfrom helpers import Joined",
        "class Joined:\n    def __init__(self, x):\n        self.x = x\n\n"
        "    def join(self, a):\n        connect(a.A, self.x.Plain)\n",
        "helpers.py said",
    ),
    "a method of a class": (
        "x = Take()\nJoined.join(m, x)\n",
        "from tasks import Make, Take\nfrom helpers import Joined",
        "class Joined:\n    @staticmethod\n    def join(a, b):\n        connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a function given on": (
        "x = Take()\npartial(join, m)(x)\n",
        "from functools import partial\n\nfrom tasks import Make, Take\nfrom helpers import join",
        "def join(a, b):\n    connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a function in a list": (
        "x = Take()\nfor one in [join]:\n    one(m, x)\n",
        "from tasks import Make, Take\nfrom helpers import join",
        "def join(a, b):\n    connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a function imported in the body": (
        "from helpers import made\nx = made()\n" + C,
        "from tasks import Make",
        "def made():\n    return Take()\n",
        "flow.py said",
    ),
    "a function imported in the body that is given it": (
        "from helpers import join\nx = Take()\njoin(m, x)\n",
        "from tasks import Make, Take",
        "def join(a, b):\n    connect(a.A, b.Plain)\n",
        "helpers.py said",
    ),
    "a class imported in the body": (
        "from tasks import Take as Taken\nx = Taken()\n" + C,
        "from tasks import Make",
        "",
        "flow.py",
    ),
    "a module imported in the body": (
        "import tasks as kit\nx = kit.Take()\n" + C,
        "from tasks import Make",
        "",
        "flow.py",
    ),
    "a class of a dict there": (
        "x = KINDS['t']()\n" + C,
        "from tasks import Make\nfrom helpers import KINDS",
        "KINDS = {'t': Take}\n",
        "flow.py said",
    ),
    "a class of a dict there, by the module": (
        "x = helpers.KINDS['t']()\n" + C,
        "import helpers\nfrom tasks import Make",
        "KINDS = {'t': Take}\n",
        "flow.py said",
    ),
    "a class put in a dict there": (
        "x = KINDS['Take']()\n" + C,
        "from tasks import Make\nfrom helpers import KINDS",
        "KINDS = {}\n\n\ndef add(kind):\n    KINDS[kind.__name__] = kind\n\n\nadd(Take)\n",
        "flow.py said",
    ),
    "a class by its name's text": (
        "x = getattr(tasks, 'Take')()\n" + C,
        "import tasks\nfrom tasks import Make",
        "",
        "flow.py said",
    ),
    "a class by its name's text, in a dict": (
        "x = vars(kit)['Take']()\n" + C,
        "import tasks as kit\nfrom tasks import Make",
        "",
        "flow.py said",
    ),
    "a class by its name's text, imported in the body": (
        "import tasks as kit\nx = kit.__dict__['Take']()\n" + C,
        "from tasks import Make",
        "",
        "flow.py said",
    ),
    "a function that takes it by its name's text": (
        "x = made('Take')\n" + C,
        "from tasks import Make\nfrom helpers import made",
        "import tasks\n\n\ndef made(kind):\n    return getattr(tasks, kind)()\n",
        "flow.py said",
    ),
    "a module by its text": (
        "x = import_module('tasks').Take()\n" + C,
        "from importlib import import_module\n\nfrom tasks import Make",
        "",
        "flow.py said",
    ),
    "a function that imports a module by its text": (
        "x = made('Take')\n" + C,
        "from tasks import Make\nfrom helpers import made",
        "import importlib\n\n\ndef made(kind):\n"
        "    return getattr(importlib.import_module('tasks'), kind)()\n",
        "flow.py said",
    ),
    "a dataclass there": (
        "n = Nodes(Take())\nconnect(m.A, n.take.Plain)\n",
        "from tasks import Make, Take\nfrom helpers import Nodes",
        "@dataclass\nclass Nodes:\n    take: object\n",
        "flow.py said",
    ),
    "a dataclass here": (
        "n = Nodes(Take())\nconnect(m.A, n.take.Plain)\n",
        "from dataclasses import dataclass\n\nfrom tasks import Make, Take\n\n\n"
        "@dataclass\nclass Nodes:\n    take: object\n",
        "",
        "flow.py said",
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
        text = (
            "from dataclasses import dataclass\n\nfrom tasks import Take\nfrom wfpy import connect"
        )
        (tmp_path / "helpers.py").write_text(f"{text}\n\n\n{helper}", encoding="utf-8")
    assert _edges(path) == ["Plain"]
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
    if said:
        (word,) = renamed["warnings"]
        assert f"Line {line} of {name} still names 'Plain' of '" in word["message"]


def test_a_node_given_with_the_word_to_another_file_is_said(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    body = "x = Take()\njoin(m, x, 'Plain')\nsecond(m, Take())\n"
    imports = "from tasks import Make, Take\nfrom helpers import join, second"
    path = _two_files(tmp_path, body, imports)
    text = (
        "from wfpy import connect\n\n\ndef join(a, b, port):\n    connect(a.A, getattr(b, port))\n"
    )
    text += "\n\ndef second(a, b, name='Plain'):\n    connect(a.A, getattr(b, name))\n"
    helpers = tmp_path / "helpers.py"
    helpers.write_text(text, encoding="utf-8")
    assert _edges(path) == ["Plain", "Plain"]

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    assert [(w["file"], w["line"], w["message"]) for w in answer["warnings"]] == [
        (
            str(helpers),
            5,
            "Line 5 of helpers.py may name 'Plain' of 'b', by getattr(b, port). "
            "If so, write 'New' where that is given.",
        ),
        (
            str(helpers),
            8,
            "Line 8 of helpers.py gives 'Plain' to getattr(b, name) of line 9. "
            "If that is a port of 'Take', write 'New' on line 8.",
        ),
    ]


def test_a_function_that_two_files_call_is_read_by_both(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The file of the class gives it an `Other`, and `flow.py` a `Take`."""
    monkeypatch.syspath_prepend(str(tmp_path))
    imports = "from tasks import Make, Take, join"
    path = _two_files(tmp_path, "x = Take()\njoin(m, x)\n", imports)
    tasks = tmp_path / "tasks.py"
    own = "\n\ndef join(a, b):\n    connect(a.A, b.Plain)\n\n\n"
    own += "@workflow(inputs={}, outputs={})\ndef inner():\n    m = Make()\n    y = Other()\n"
    own += "    join(m, y)\n"
    tasks.write_text(HEAD + own, encoding="utf-8")
    assert _edges(path) == ["Plain"]

    answer = _edit(tasks, "renamePort", usedIn=_uses(tmp_path))

    (said,) = answer["warnings"]
    line = _line_of(tasks, "connect(a.A, b.Plain)")
    assert said["message"].startswith(f"Line {line} still names 'Plain' of 'b', which may be a ")


def test_what_a_module_has_beside_the_class_is_another(tmp_path: Path) -> None:
    imports = "import tasks\nfrom tasks import Make, Take"
    body = "x, y, z = Take(), tasks.Other(), tasks.nullcontext(tasks.Other())\n" + C
    body += "connect(m.A, y.Plain)\nconnect(m.A, z.enter_result.Plain)\n"
    path = _two_files(tmp_path, body, imports)

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    after = path.read_text(encoding="utf-8")
    assert "x.New" in after and "y.Plain" in after and "z.enter_result.Plain" in after


def test_a_file_that_never_names_the_class_is_named(tmp_path: Path) -> None:
    imports = "from tasks import Make\nfrom helpers import KIND, made"
    path = _two_files(tmp_path, "x = made(KIND)\n" + C, imports)
    text = "import tasks\n\nKIND = 'Ta' + 'ke'\n\n\n"
    text += "def made(kind):\n    return getattr(tasks, kind)()\n"
    (tmp_path / "helpers.py").write_text(text, encoding="utf-8")
    uses = _uses(tmp_path)
    assert {Path(use["file"]).name for use in uses} >= {"flow.py"}

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    said = [(w["file"], w["line"]) for w in answer["warnings"]]
    assert said == [(str(path), _connecting_in(path))], answer


def test_a_file_that_imports_another_module_by_its_text_is_not_named(tmp_path: Path) -> None:
    imports = "from importlib import import_module\n\nfrom tasks import Make, Other"
    body = "x = Other()\nimport_module('json').dumps({})\n" + C
    _two_files(tmp_path, body, imports)

    assert _uses(tmp_path) == []


def test_a_file_is_named_where_a_function_may_connect_the_node(tmp_path: Path) -> None:
    """Not for a word elsewhere in it, nor for a function that makes a workflow,
    which connects its own nodes, but where it is given the class."""
    imports = "from tasks import Make, Take\nfrom helpers import flow_of, made, shown\n"
    imports += "from others import told\n\nKINDS = {'t': Take}"
    body = "x = Take()\nshown(x)\ntold(x)\nmade(3)()\n" + C
    path = _two_files(tmp_path, body, imports)
    flow = "    @workflow(inputs={}, outputs={})\n    def inner():\n        m = Make()\n"
    flow += "        x = kind()\n        connect(m.A, x.Plain)\n\n    return inner\n"
    head = "from tasks import Make, Other\nfrom wfpy import connect, workflow\n\n\n"
    text = head + "def shown(x):\n    print(x)\n\n\ndef flow_of(kind):\n" + flow
    text += "\n\ndef made(count):\n    kind = Other\n\n" + flow
    (tmp_path / "helpers.py").write_text(text, encoding="utf-8")
    (tmp_path / "others.py").write_text("def told(x):\n    x.Plain\n", encoding="utf-8")
    assert {Path(use["file"]).name for use in _uses(tmp_path)} == {"flow.py", "others.py"}

    path.write_text(path.read_text(encoding="utf-8") + "    flow_of(Take)()\n", encoding="utf-8")

    uses = _uses(tmp_path)
    assert {Path(use["file"]).name for use in uses} == {"flow.py", "helpers.py", "others.py"}
    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)
    said = {(Path(w["file"]).name, w["line"]) for w in answer["warnings"]}
    assert said == {("others.py", 2), ("helpers.py", _connecting_in(tmp_path / "helpers.py"))}


def test_a_class_of_the_name_in_another_file_is_another(tmp_path: Path) -> None:
    imports = "import others\nfrom tasks import Make, Take"
    body = "x, y, z = Take(), others.Take(), others.Heir()\n" + C
    path = _two_files(tmp_path, body + "connect(m.A, y.Plain)\nconnect(m.A, z.Plain)\n", imports)
    (tmp_path / "others.py").write_text(HEAD, encoding="utf-8")

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=_uses(tmp_path))

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    after = path.read_text(encoding="utf-8")
    assert "x.New" in after and "y.Plain" in after and "z.Plain" in after


@pytest.mark.parametrize(("second", "said"), [("tasks", 0), ("others", 1)])
def test_a_class_imported_from_one_of_two_places(tmp_path: Path, second: str, said: int) -> None:
    """The same class from both is read; of two classes, a run says which."""
    imports = (
        f"from tasks import Make\n\ntry:\n    from {second} import Take\n"
        "except ImportError:\n    from tasks import Take\n"
    )
    path = _two_files(tmp_path, "x, z = Take(), 1\n" + C, imports)
    (tmp_path / "others.py").write_text(HEAD, encoding="utf-8")
    uses = _uses(tmp_path)
    named = {"workflow": "", "instances": []} if said else {"workflow": "flow", "instances": ["x"]}
    assert uses == [{"file": str(path), **named}]

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=uses)

    assert (answer["status"], len(answer["warnings"])) == ("ok", said), answer
    assert ("x.New" in path.read_text(encoding="utf-8")) is not bool(said)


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


def test_an_index_that_only_draws_keeps_what_it_reads_to_itself(tmp_path: Path) -> None:
    """An edit asks one of the file as it stands now (`drawn_with`)."""
    path = tmp_path / "kit.py"
    index = ProjectIndex(tmp_path)
    index.use_text(path, "from wfpy import task as made\n")

    drawn = index.drawn_with(path, "def made():\n    pass\n")

    assert drawn.binding(path, "made") == Definition(path.resolve(), "made")
    assert index.binding(path, "made") == External("wfpy", "task")
    assert drawn.binding(path, "made") == Definition(path.resolve(), "made")


def test_a_name_an_edit_binds_to_another_is_no_connect(tmp_path: Path) -> None:
    """What the name stands for is kept for the text it was read in alone."""
    path = _write(tmp_path, "x = Take()\nlink(m.A, x.Plain)\n", top="link = connect\n")
    module, text, _revision = load_module(str(path))
    engine = RewriteEngine(str(path), module, text)
    line = _connecting(path)
    assert engine._unread_reader().is_connect("link", line)

    for value, wfpys in (("print", False), ("connect", True)):
        text = engine.module.code
        engine._set_module(cst.parse_module(re.sub("link = .*", f"link = {value}", text)))
        assert engine._unread_reader().is_connect("link", line) is wfpys


def test_a_name_is_what_it_was_given_at_its_line(tmp_path: Path) -> None:
    """`connect` is wfpy's at the first of these lines, and not at the last."""
    top = "first = connect\nconnect = print\nlast = connect\n"
    path = _write(tmp_path, "x = Take()\nfirst(m.A, x.Plain)\nlast(m.A, x.Second)\n", top=top)
    module, text, _revision = load_module(str(path))
    reader = RewriteEngine(str(path), module, text)._unread_reader()
    line = _connecting(path)

    assert reader.is_connect("first", line) is True
    assert reader.is_connect("last", line + 1) is False


@pytest.mark.xfail(strict=True, reason="deleteNode reads the connect() calls, not a helper's")
def test_a_deleted_node_that_a_function_is_given_is_said(tmp_path: Path) -> None:
    """The file is left with `wire(m, x)` and no `x`: the next run stops there."""
    path = _write(tmp_path, "x = Take()\nwire(m, x)\n")

    request = {"workflow": "flow", "name": "x"}
    answer = _handle_request({"file": str(path), "op": "wfpy.deleteNode", "args": request})

    assert answer.status == "error" or (answer.diagnostic or {}).get("warnings")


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


# ── What an edit costs ────────────────────────────────────────────────


def _calls(run: Callable[[], dict[str, Any]]) -> tuple[int, dict[str, Any]]:
    """How many calls of Python functions `run` makes: work, and no time."""
    count = 0

    def counts(_frame: Any, event: str, _arg: Any) -> None:
        nonlocal count
        count += event == "call"

    before = sys.getprofile()
    sys.setprofile(counts)
    try:
        answer = run()
    finally:
        sys.setprofile(before)
    return count, answer


#: The body of a workflow of so many nodes, or names of one, or calls.
SIZED = {
    "nodes": lambda n: "".join(f"x{i} = Take()\nconnect(m.A, x{i}.Plain)\n" for i in range(n)),
    "nodes in tuples": lambda n: "".join(
        f"x{i}, y{i} = Take(), Other()\nconnect(m.A, x{i}.Plain)\n" for i in range(n)
    ),
    "one name again": lambda n: ("x = Take()\n" + C) * n,
    "a name of a name": lambda n: (
        "z0 = Take()\n"
        + "".join(f"z{i + 1} = z{i}\nconnect(m.A, z{i + 1}.Plain)\n" for i in range(n))
    ),
    "items of a list": lambda n: (
        "xs = []\n" + "".join(f"xs.append(Take())\nconnect(m.A, xs[{i}].Plain)\n" for i in range(n))
    ),
    "items of a list of others": lambda n: (
        "xs = []\n"
        + "".join(f"xs.append(Other())\nconnect(m.A, xs[{i}].Plain)\n" for i in range(n))
    ),
    "calls of a function": lambda n: "".join(f"x{i} = Take()\nwire(m, x{i})\n" for i in range(n)),
    "a function each": lambda n: "".join(
        f"x{i} = Take()\n\ndef go{i}():\n    connect(m.A, x{i}.Plain)\n\ngo{i}()\n"
        for i in range(n)
    ),
    "words computed": lambda n: (
        "w = Take()\nx = w\n" + "for p in ('Plain',):\n" + "    connect(m.A, getattr(x, p))\n" * n
    ),
}


@pytest.mark.parametrize(
    ("form", "op"),
    [
        *((form, "renamePort") for form in SIZED),
        # Not refused at the first word: the file is read again after the edit.
        *((form, "deleteEntityPort") for form in ("items of a list", "words computed")),
    ],
)
def test_the_work_of_an_edit_grows_with_the_body(tmp_path: Path, form: str, op: str) -> None:
    """Twice the nodes are twice the work, and not four times: a reading of the
    whole body for each word made a rename of 300 nodes take 29 seconds."""
    work = []
    for size in (60, 120):
        folder = tmp_path / str(size)
        folder.mkdir()
        path = _write(folder, SIZED[form](size))
        count, answer = _calls(lambda: _edit(path, op))
        assert answer["status"] == "ok" or answer["code"] == "port_in_use", answer
        work.append(count)

    assert work[1] < 2.3 * work[0], work


def _counted(monkeypatch: pytest.MonkeyPatch) -> dict[str, list[Any]]:
    """What the edits read whole: the trees, and the bodies of functions."""
    read: dict[str, list[Any]] = {"trees": [], "bodies": []}

    class Tree(_node_ports._Tree):
        def __init__(self) -> None:
            super().__init__()
            read["trees"].append(self)

    of = rewrite.locals_of
    monkeypatch.setattr(_node_ports, "_Tree", Tree)
    monkeypatch.setattr(rewrite, "locals_of", lambda fn: read["bodies"].append(fn) or of(fn))
    return read


def test_a_rename_reads_a_body_of_300_nodes_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, SIZED["nodes in tuples"](150))
    read = _counted(monkeypatch)

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert path.read_text(encoding="utf-8").count(".New)") == 150
    assert len(read["trees"]) == 1
    assert len(read["bodies"]) == len({id(fn) for fn in read["bodies"]}) <= 2


def test_what_a_name_holds_is_read_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = _write(tmp_path, SIZED["a name of a name"](100))
    names, read = [], _node_ports._Reader._read_name
    monkeypatch.setattr(
        _node_ports._Reader, "_read_name", lambda self, name: names.append(name) or read(self, name)
    )

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert len(names) == len({id(name) for name in names}) == 200


def test_the_calls_of_a_function_are_read_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    top = "def every(a, x):\n" + "    connect(a.A, x.Plain)\n" * 50
    path = _write(tmp_path, "".join(f"x{i} = Take()\nevery(m, x{i})\n" for i in range(50)), top=top)
    given, argument = [], _node_ports._argument
    monkeypatch.setattr(
        _node_ports, "_argument", lambda *call: given.append(call) or argument(*call)
    )

    answer = _edit(path, "renamePort")

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    assert path.read_text(encoding="utf-8").count(".New)") == len(given) == 50


def test_a_rename_reads_each_of_50_files_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (tmp_path / "tasks.py").write_text(HEAD, encoding="utf-8")
    head = "from tasks import Make, Other, Take\nfrom wfpy import connect, workflow\n\n\n"
    flow = "@workflow(inputs={}, outputs={})\ndef flow():\n    m = Make()\n"
    flow += "".join(
        f"    x{i}, y{i} = Take(), Other()\n    connect(m.A, x{i}.Plain)\n" for i in range(4)
    )
    work: dict[int, int] = {}
    for number in range(50):
        (tmp_path / f"flow{number}.py").write_text(head + flow, encoding="utf-8")
        if number == 24:
            work[25] = _calls(lambda: {"uses": _uses(tmp_path)})[0]
    count, found = _calls(lambda: {"uses": _uses(tmp_path)})
    assert len(found["uses"]) == 50 and count < 2.3 * work[25], (count, work)
    read = _counted(monkeypatch)

    answer = _edit(tmp_path / "tasks.py", "renamePort", usedIn=found["uses"])

    assert (answer["status"], answer["warnings"]) == ("ok", []), answer
    after = [path.read_text(encoding="utf-8") for path in tmp_path.glob("flow*.py")]
    assert [text.count(".New)") for text in after] == [4] * 50
    assert len(read["trees"]) == 51
    assert len(read["bodies"]) == len({id(fn) for fn in read["bodies"]}) == 50
