"""A helper's `connect()` is drawn by what each call of the helper gives it.

A workflow's body may call a function of the project that makes nodes and
writes connections. The static readings (the sidecar's export and
`_static_plan`, for a file that does not import) read that function for each
call, its parameters bound as Python binds them: the edges are between the
nodes of the body, as in the run's graph. Where a call is not known, its
connections are left out and the graph says so at the line of the call: no
edge is drawn that a run does not make, and none is said twice that is written
once.
"""

from __future__ import annotations

import json
import re
import sys
import warnings
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from wfpy._graph_export import export_graph_json
from wfpy._static_plan import static_graph_document
from wfpy.cli import _find_workflows, _load_module
from wfpy.graph import ConnectionRefused, ControlRefused
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request

HEAD = """from __future__ import annotations

from dataclasses import dataclass
from types import SimpleNamespace

import wires_of_helpers
from wfpy import Port, action, connect, guard, if_, loop, task, workflow
from wires_of_helpers import Far, far, far as near, far_back, far_node, far_run
from wires_of_helpers import far_to, far_two, far_use


@task
class Src:
    class Ports:
        Out = Port[str](direction="out")
        Err = Port[str](direction="out")

    _sent: bool = False

    @guard(lambda self: not self._sent)
    @action(consumes={}, produces={"Out": 1})
    def go(self) -> str:
        self._sent = True
        return "a"


@task
class Dst:
    class Ports:
        In = Port[str](direction="in")
        More = Port[str](direction="in", name="Other")
        Out = Port[str](direction="out")

    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, value: str) -> str:
        return value


"""
FAR = """from wfpy import Port, action, connect, task


def far(x, y):
    connect(x.Out, y.In)


def far_to(x, y, port="In"):
    connect(x.Out, getattr(y, port))


class Kit:
    def wire(self, x, y):
        connect(y.Out, "Out")


def far_use(kit, x, y):
    kit.wire(x, y)


def far_two(first, second, third):
    far(first, second)
    far(second, third)


class Far:
    @staticmethod
    def wire(x, y):
        connect(x.Out, y.In)


@task
class There:
    class Ports:
        In = Port[str](direction="in")

    @action(consumes={"In": 1})
    def go(self, value: str) -> None:
        return None


def far_run(f, *nodes):
    f(*nodes)


def far_back(x, y):
    connect(x.Out, y.In)
    return x


def far_node(x):
    there = There()
    connect(x.Out, there.In)
    return there
"""
WIRE = "def wire(x, y):\n    connect(x.Out, y.In)\n"
OTHER = "def other(x, y):\n    connect(x.Err, y.In)\n"
KIT = "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
GUARDED = "def make(n):\n    if n < 1:\n        return None\n    return Dst()\n"
FOUR = "    a, b, c, d = Src(), Dst(), Src(), Dst()\n"
TWO = "    a, b = Src(), Dst()\n"
THREE = "    a, b, c = Src(), Dst(), Dst()\n"
A_TO_B, C_TO_D = "a.Out -> b.In", "c.Out -> d.In"

#: The forms that are read: the module's helpers, the body, the run's edges.
FORMS: dict[str, tuple[str, str, list[str]]] = {
    "in a list": (
        WIRE,
        FOUR + "    [wire(x, y) for x, y in ((a, b), (c, d))]\n",
        [A_TO_B, C_TO_D],
    ),
    "two on one line": (WIRE, FOUR + "    wire(a, b), wire(c, d)\n", [A_TO_B, C_TO_D]),
    "`connect` by another name, in a helper": (
        "from wfpy import connect as link\n" + WIRE.replace("connect", "link"),
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "an `if_` given a port that a name of the helper holds": (
        "def choose(x):\n    port = x\n    return if_(port)\n",
        "    a = Src()\n    when = choose(a.Out)\n",
        ["a.Out -> when.cond"],
    ),
    "by position": (WIRE, FOUR + "    wire(a, b)\n    wire(c, d)\n", [A_TO_B, C_TO_D]),
    "with the names of the first call's nodes": (
        "def wire(a, b):\n    connect(a.Out, b.In)\n",
        FOUR + "    wire(a, b)\n    wire(c, d)\n",
        [A_TO_B, C_TO_D],
    ),
    "with the names of the nodes, the other way": (
        "def wire(b, a):\n    connect(b.Out, a.In)\n",
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "a method that calls another of its object": (
        KIT
        + "    def both(self, x, y, z):\n        self.wire(x, y)\n        connect(x.Err, z.In)\n",
        THREE + "    Kit().both(a, b, c)\n",
        [A_TO_B, "a.Err -> c.In"],
    ),
    "a method that calls its object": (
        KIT.replace("wire", "__call__") + "    def wire(self, x, y):\n        self(x, y)\n",
        TWO + "    Kit().wire(a, b)\n",
        [A_TO_B],
    ),
    "a method that calls another, of a base": (
        KIT + "class Mine(Kit):\n    def both(self, x, y):\n        me = self\n"
        "        me.wire(x, y)\n",
        TWO + "    Mine().both(a, b)\n",
        [A_TO_B],
    ),
    "a method that calls another, which a subclass writes again": (
        KIT + "    def both(self, x, y):\n        self.wire(x, y)\n"
        "class Mine(Kit):\n    def wire(self, x, y):\n        connect(x.Err, y.In)\n",
        THREE + "    Mine().both(a, b)\n    Kit().both(a, c)\n",
        ["a.Err -> b.In", "a.Out -> c.In"],
    ),
    "a class method that calls another": (
        "class Kit:\n    @classmethod\n    def wire(cls, x, y):\n        connect(x.Out, y.In)\n"
        "    @classmethod\n    def both(cls, x, y):\n        cls.wire(x, y)\n",
        TWO + "    Kit.both(a, b)\n",
        [A_TO_B],
    ),
    "a class method that calls a plain one on the class": (
        KIT + "    @classmethod\n    def both(cls, kit, x, y):\n        cls.wire(kit, x, y)\n",
        TWO + "    Kit.both(Kit(), a, b)\n",
        [A_TO_B],
    ),
    # A name bound again by the statement gives the helper what it held above.
    "its name bound again to what it returns": (
        WIRE + "    return y\n",
        TWO + "    a = wire(a, b)\n    connect(a.Out, 'Out')\n",
        # `a` and `b` hold the second node at the end, and `a` is bound first.
        ["src.Out -> a.In", 'a.Out -> "Out"'],
    ),
    "both names bound again": (
        WIRE + "    return y\n",
        TWO + "    a, b = b, wire(a, b)\n    connect(b.Out, 'Out')\n",
        # `a` and `b` hold the second node at the end, and `a` is bound first.
        ["src.Out -> a.In", 'a.Out -> "Out"'],
    ),
    "a loop's own list": (
        WIRE,
        TWO + "    for a in [a]:\n        pass\n    wire(a, b)\n",
        [A_TO_B],
    ),
    "by keyword": (WIRE, FOUR + "    wire(y=b, x=a)\n    wire(c, y=d)\n", [A_TO_B, C_TO_D]),
    "keyword only": (
        "def wire(*, x, y):\n    connect(x.Out, y.In)\n",
        TWO + "    wire(y=b, x=a)\n",
        [A_TO_B],
    ),
    "position only": (
        "def wire(x, y, /):\n    connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "a default": (
        "def wire(x, y, port='In'):\n    connect(x.Out, getattr(y, port))\n",
        THREE + "    wire(a, b)\n    wire(a, c, port='More')\n",
        [A_TO_B, "a.Out -> c.Other"],
    ),
    "a default of the workflow's own port": (
        "def give(x, name='Out'):\n    connect(x.Out, name)\n",
        TWO + "    connect(a.Out, b.In)\n    give(b)\n",
        [A_TO_B, 'b.Out -> "Out"'],
    ),
    "three times": (
        WIRE,
        "    a, b, c, d = Src(), Dst(), Dst(), Dst()\n"
        "    wire(a, b)\n    wire(b, c)\n    wire(c, d)\n",
        [A_TO_B, "b.Out -> c.In", C_TO_D],
    ),
    "a spread that is written out": (WIRE, TWO + "    wire(*(a, b))\n", [A_TO_B]),
    "a mapping that is written out": (WIRE, TWO + "    wire(a, **{'y': b})\n", [A_TO_B]),
    "ends given whole": (
        "def join(p, q):\n    connect(p, q)\n",
        TWO + "    join(a.Out, b.In)\n    join(b.Out, 'Out')\n",
        [A_TO_B, 'b.Out -> "Out"'],
    ),
    "a node made in the call": (
        WIRE,
        "    b = Dst()\n    wire(y=b, x=Src())\n    wire(Src(), Dst())\n",
        ["src.Out -> b.In", "src_1.Out -> dst_1.In"],
    ),
    "makes a node and returns it": (
        "def after(x):\n    made = Dst()\n    connect(x.Out, made.In)\n    return made\n",
        "    a = Src()\n    b = after(a)\n    c = after(b)\n    connect(c.Out, 'Out')\n",
        [A_TO_B, "b.Out -> c.In", 'c.Out -> "Out"'],
    ),
    "makes a node and keeps it": (
        "def end(x):\n    last = Dst()\n    connect(x.Out, last.In)\n",
        "    a, c = Src(), Src()\n    end(a)\n    end(c)\n",
        ["a.Out -> dst.In", "c.Out -> dst_1.In"],
    ),
    "makes a node with a name of the body": (
        "def feed(b):\n    a = Src()\n    connect(a.Out, b.In)\n",
        "    a = Dst()\n    feed(a)\n",
        ["src.Out -> a.In"],
    ),
    "returns two nodes": (
        "def pair():\n    s = Src()\n    d = Dst()\n    connect(s.Out, d.In)\n    return s, d\n",
        "    a, b = pair()\n    c, d = pair()\n    connect(b.Out, d.More)\n",
        [A_TO_B, "b.Out -> d.Other", C_TO_D],
    ),
    "returns the node it is given": (
        WIRE + "    return y\n",
        THREE + "    last = wire(a, b)\n    wire(last, c)\n",
        [A_TO_B, "b.Out -> c.In"],
    ),
    "returns what another makes": (
        "def make():\n    return Dst()\ndef other():\n    return make()\n",
        "    a = Src()\n    b = other()\n    connect(a.Out, b.In)\n",
        [A_TO_B],
    ),
    "calls a helper": (
        WIRE + "def chain(p, x, y):\n    wire(p, x)\n    wire(x, y)\n",
        THREE + "    chain(a, b, c)\n",
        [A_TO_B, "b.Out -> c.In"],
    ),
    "calls a helper with a port": (
        "def join(p, q):\n    connect(p, q)\ndef both(q, p):\n    join(q, p)\n",
        TWO + "    both(a.Out, b.In)\n",
        [A_TO_B],
    ),
    "is given the class": (
        "def make(kind, x):\n    made = kind()\n    connect(x.Out, made.In)\n    return made\n",
        "    a = Src()\n    b = make(Dst, a)\n",
        [A_TO_B],
    ),
    "is given the function": (
        WIRE + "def use(how, x, y):\n    how(x, y)\n",
        TWO + "    use(wire, a, b)\n",
        [A_TO_B],
    ),
    "by another name": (WIRE + "join = wire\n", TWO + "    join(a, b)\n", [A_TO_B]),
    "by another name in the body": (WIRE, TWO + "    join = wire\n    join(a, b)\n", [A_TO_B]),
    "gives its parameter another node": (
        "def wire(x, y, z):\n    x = z\n    connect(x.Out, y.In)\n",
        "    a, b, c = Src(), Dst(), Src()\n    wire(a, b, c)\n",
        ["c.Out -> b.In"],
    ),
    "a name of the body bound again": (
        WIRE,
        "    b, d = Dst(), Dst()\n    a = Src()\n    wire(a, b)\n    c = a\n    wire(c, d)\n",
        [A_TO_B, "a.Out -> d.In"],
    ),
    "a node of the module's name": (
        "def wire(y):\n    connect(a.Out, y.In)\n",
        "    global a\n    a = Src()\n    b = Dst()\n    wire(b)\n",
        ["src.Out -> b.In"],
    ),
    "on one line": ("def wire(x, y): connect(x.Out, y.In)\n", TWO + "    wire(a, b)\n", [A_TO_B]),
    "beside an object that fills its own names": (
        "class Kept:\n    def __setstate__(self, state):\n        self.__dict__.update(state)\n"
        "        vars(self)['wire'] = state\n" + WIRE,
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "under a decorator that gives it back": (
        "ALL = []\ndef listed(f):\n    ALL.append(f)\n    return f\n@listed\n" + WIRE,
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "under `functools.wraps`": (
        "import functools\n@functools.wraps(connect)\n" + WIRE,
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "given `connect` as a parameter": (
        "def wire(x, y, by):\n    by(x.Out, y.In)\n",
        TWO + "    wire(a, b, connect)\n",
        [A_TO_B],
    ),
    "with `connect` for a default": (
        "def wire(x, y, *, by=connect):\n    by(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "a port it is given, by a name of its own": (
        "def wire(x, y):\n    o = x\n    connect(o, y.In)\n",
        TWO + "    wire(a.Out, b)\n",
        [A_TO_B],
    ),
    "ends at its return": (
        WIRE + "    return\n    connect(x.Err, y.More)\n",
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "the later of two": (
        "def wire(x, y):\n    connect(x.Out, 'Out')\n" + WIRE,
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "in another file": ("", FOUR + "    far(a, b)\n    far(c, d)\n", [A_TO_B, C_TO_D]),
    "in another file, by its module": (
        "",
        TWO + "    wires_of_helpers.far(a, b)\n",
        [A_TO_B],
    ),
    "in another file, by another name": ("", TWO + "    near(y=b, x=a)\n", [A_TO_B]),
    "in another file, that calls one there": (
        "",
        THREE + "    far_two(a, b, c)\n",
        [A_TO_B, "b.Out -> c.In"],
    ),
    "in another file, given a port's name": (
        "",
        THREE + "    far_to(a, b)\n    far_to(a, c, 'More')\n",
        [A_TO_B, "a.Out -> c.Other"],
    ),
    "in another file, a method": ("", TWO + "    Far.wire(a, b)\n", [A_TO_B]),
    "a static method": (
        "class Kit:\n    @staticmethod\n    def wire(x, y):\n        connect(x.Out, y.In)\n",
        FOUR + "    Kit.wire(a, b)\n    Kit().wire(c, d)\n",
        [A_TO_B, C_TO_D],
    ),
    "a class method": (
        "class Kit:\n    @classmethod\n    def wire(cls, x, y):\n        connect(x.Out, y.In)\n",
        FOUR + "    kit = Kit()\n    Kit.wire(a, b)\n    kit.wire(c, d)\n",
        [A_TO_B, C_TO_D],
    ),
    "a method": (
        "@dataclass\nclass Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n",
        FOUR + "    kit = Kit()\n    kit.wire(a, b)\n    Kit.wire(kit, c, d)\n",
        [A_TO_B, C_TO_D],
    ),
    "a method of its base": (
        "class Base:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "class Kit(Base):\n    pass\n",
        TWO + "    kit = Kit()\n    kit.wire(a, b)\n",
        [A_TO_B],
    ),
    "an object of the module": (
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "    def __call__(self, x):\n        connect(x.Out, 'Out')\nkit = Kit()\n",
        TWO + "    kit.wire(a, b)\n    kit(b)\n",
        [A_TO_B, 'b.Out -> "Out"'],
    ),
    "an object of the body, called": (
        "class Kit:\n    def __call__(self, x, y):\n        connect(x.Out, y.In)\n",
        TWO + "    wire = Kit()\n    wire(a, b)\n",
        [A_TO_B],
    ),
    "the names of the body": (
        WIRE + "def line(nodes):\n    n = SimpleNamespace(**nodes)\n"
        "    wire(n.a, n.b)\n    connect(n.c.Out, n.d.In)\n    connect(nodes['d'].Out, 'Out')\n",
        FOUR + "    line(locals())\n",
        [A_TO_B, C_TO_D, 'd.Out -> "Out"'],
    ),
    "the names of the body, and some by name": (
        "def line(nodes):\n    connect(nodes['a'].Out, nodes['b'].In)\n",
        THREE + "    line(locals())\n    line(dict(a=a, b=c))\n",
        [A_TO_B, "a.Out -> c.In"],
    ),
    "the names of the body, for another file": (
        "def line(nodes):\n    n = SimpleNamespace(**nodes)\n    far(n.a, n.b)\n",
        TWO + "    line(locals())\n",
        [A_TO_B],
    ),
    "returns an object of its nodes": (
        "def build():\n    a, b = Src(), Dst()\n    return SimpleNamespace(a=a, b=b, err=a.Err)\n",
        "    n, m = build(), build()\n    connect(n.a.Out, m.b.In)\n    connect(m.err, n.b.In)\n",
        ["src.Out -> dst_1.In", "src_1.Err -> dst.In"],
    ),
    "a node an object of the body holds": (
        "",
        "    n = SimpleNamespace(to=Dst())\n    a = Src()\n    connect(a.Out, n.to.In)\n",
        ["a.Out -> dst.In"],
    ),
    "refuses what it cannot wire": (
        "def wire(x, y):\n    if x is None:\n        raise ValueError\n    connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [A_TO_B],
    ),
    "in a construct": (
        WIRE,
        "    a = Src()\n    when = if_(a.Out)\n    with when.then:\n        b = Dst()\n"
        "        wire(a, b)\n",
        ["a.Out -> b.In", "a.Out -> when.cond"],
    ),
    "makes a construct": (
        "def of(x):\n    when = if_(x.Out)\n    with when.then:\n        b = Dst()\n"
        "        connect(x.Err, b.In)\n    return when\n",
        "    a = Src()\n    chosen = of(a)\n",
        ["a.Err -> dst.In", "a.Out -> chosen.cond"],
    ),
    "is given a loop": (
        "def fill(each, y):\n    with each:\n        connect(each.item, y.In)\n",
        TWO + "    each = loop(a.Out)\n    fill(each, b)\n",
        ["a.Out -> each.iter", "each.item -> b.In"],
    ),
    "is given a construct": (
        "def fill(when, x, y):\n    with when.then:\n        connect(x.Err, y.In)\n",
        TWO + "    chosen = if_(a.Out)\n    fill(chosen, a, b)\n",
        ["a.Err -> b.In", "a.Out -> chosen.cond"],
    ),
    # A port given to an `if_` or a `loop` that the helper makes.
    "gives a port to its `if_`": (
        "def choose(x):\n    return if_(x)\n",
        "    a, c = Src(), Src()\n    when = choose(a.Out)\n    then = choose(x=c.Err)\n",
        ["a.Out -> when.cond", "c.Err -> then.cond"],
    ),
    "gives its `if_` a port of a node, by the name of another": (
        "def choose(c):\n    when = if_(condition=c.Out)\n    return when\n",
        "    a, c = Src(), Src()\n    first = choose(a)\n",
        ["a.Out -> first.cond"],
    ),
    "keeps its `loop` to itself": (
        "def fill(x, y):\n    each = loop(x.Out)\n    connect(each.item, y.In)\n",
        TWO + "    fill(a, b)\n",
        ["a.Out -> loop.iter", "loop.item -> b.In"],
    ),
    "makes the node its `if_` is given": (
        "def choose():\n    return if_(Src().Out)\n",
        "    when = choose()\n",
        ["src.Out -> when.cond"],
    ),
    "gives its port to another's `if_`": (
        "def inner(x):\n    return if_(x)\ndef choose(y):\n    return inner(y.Out)\n",
        "    a = Src()\n    a = choose(a)\n",
        ["src.Out -> a.cond"],
    ),
    "gives its `if_` a value": (
        "def choose(x, y='Go'):\n    connect(x.Out, 'Out')\n    return if_(y)\n",
        "    a = Src()\n    when = choose(a)\n",
        ['a.Out -> "Out"'],
    ),
}

#: The forms that are not: the edges drawn all the same, what the call is
#: called in the warning (None: another warning says it, in these words), and
#: the nodes that say it too.
NOT_READ: dict[str, tuple[str, str, list[str], str, list[str]]] = {
    "a spread": (WIRE, TWO + "    two = (a, b)\n    wire(*two)\n", [], "wire", []),
    "a spread after one": (WIRE, TWO + "    of = (b,)\n    wire(a, *of)\n", [], "wire", ["a"]),
    "a spread before one": (
        "def wire(x, y):\n    connect(x.Out, y.In)\n    connect(x.Err, 'Out')\n",
        "    a, b, c = Src(), Dst(), Src()\n    of = (a,)\n    wire(*of, b)\n",
        [],
        "wire",
        [],
    ),
    "a mapping": (WIRE, TWO + "    how = {'y': b}\n    wire(a, **how)\n", [], "wire", ["a"]),
    "a default a mapping may change": (
        "def wire(x, y, port='In'):\n    connect(x.Out, getattr(y, port))\n",
        TWO + "    how = {'port': 'More'}\n    wire(a, b, **how)\n",
        [],
        "`getattr(y, port)` says which port",
        ["a", "b"],
    ),
    "many in one parameter": (
        "def line(*nodes):\n    connect(nodes[0].Out, nodes[1].In)\n",
        TWO + "    line(a, b)\n",
        [],
        "line",
        [],
    ),
    "nodes in a dict": (
        "def line(nodes):\n    connect(nodes['a'].Out, nodes['b'].In)\n",
        TWO + "    line({'a': a, 'b': b})\n",
        [],
        "line",
        [],
    ),
    "a parameter a block binds again": (
        "def wire(x, y, z):\n    if z is not None:\n        x = z\n    connect(x.Out, y.In)\n",
        "    a, b, c = Src(), Dst(), Src()\n    wire(a, b, c)\n",
        [],
        "wire",
        ["b"],
    ),
    "a parameter a loop binds again": (
        "def wire(x, y, of):\n    for x in of:\n        pass\n    connect(x.Out, y.In)\n",
        "    a, b, c = Src(), Dst(), Src()\n    wire(a, b, (c,))\n",
        [],
        "wire",
        ["b"],
    ),
    "a port that is computed": (
        "def wire(x, y, port=None):\n    port = port or 'In'\n"
        "    connect(x.Out, getattr(y, port))\n",
        TWO + "    wire(a, b)\n",
        [],
        "`getattr(y, port)` says which port",
        ["a", "b"],
    ),
    "a function of a block": (
        WIRE.replace("y.In", "y.More"),
        TWO
        + "    if a:\n        def wire(x, y):\n            connect(x.Out, y.In)\n    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a function of the body": (
        WIRE.replace("y.In", "y.More"),
        TWO + "    def wire(x, y):\n        connect(x.Out, y.In)\n\n    wire(a, b)\n",
        [],
        "in the `def` at",
        [],
    ),
    "a call in a block": (
        WIRE,
        TWO + "    if a:\n        wire(a, b)\n",
        [],
        "in the `if` at",
        ["a", "b"],
    ),
    "one that calls itself": (
        "def fan(x, n):\n    if n == 0:\n        return\n    made = Dst()\n"
        "    connect(x.Out, made.In)\n    fan(made, n - 1)\n",
        "    a = Src()\n    fan(a, 2)\n",
        [],
        "fan",
        ["a"],
    ),
    "one that calls itself until it has no more": (
        "from contextlib import suppress\n"
        "def fan(x, left):\n    with suppress(IndexError):\n        left.pop()\n"
        "        made = Dst()\n        connect(x.Out, made.In)\n        fan(made, left)\n",
        "    a = Src()\n    fan(a, [1, 2, 3])\n",
        [],
        "in the `with` at",
        ["a"],
    ),
    "one that calls itself, whatever happens": (
        "def fan(x, left):\n    made = Dst()\n    connect(x.Out, made.In)\n"
        "    left and fan(made, left - 1)\n    fan(made, left - 1) if left else None\n",
        "    a = Src()\n    fan(a, 1)\n",
        ["a.Out -> dst.In"],
        "fan",
        ["dst"],
    ),
    "a method of what another gives": (
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "        return self\n",
        THREE + "    Kit().wire(a, b).wire(b, c)\n",
        [A_TO_B],
        "Kit().wire(a, b).wire",
        ["b", "c"],
    ),
    "a class in it that connects": (
        "def wire(x, y):\n    class Join:\n        def __init__(self):\n"
        "            connect(x.Out, y.In)\n    Join()\n",
        TWO + "    wire(a, b)\n",
        [],
        "in the `class` at",
        ["a", "b"],
    ),
    "a connection below a `return`": (
        "def wire(x, y, z=None):\n    connect(x.Out, y.In)\n    if z is None:\n        return\n"
        "    connect(y.Out, z.In)\n",
        THREE + "    wire(a, b, c)\n",
        [A_TO_B],
        "wire",
        ["a", "b", "c"],
    ),
    "a connection below a `return` of a `try`": (
        "def wire(x, y):\n    try:\n        x.nothing\n        return\n"
        "    except AttributeError:\n        pass\n    with if_(x.Out).then:\n"
        "        connect(x.Err, y.In)\n    connect(x.Out, y.More)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "one of two nodes": (
        "def pick(x, y, first):\n    if first:\n        return x\n    return y\n",
        THREE + "    p = pick(b, c, True)\n    connect(a.Out, p.In)\n",
        [],
        "`p.In` says which port",
        ["a"],
    ),
    "one of two nodes, in one line": (
        "def pick(x, y, first):\n    return x if first else y\n",
        THREE + "    p = pick(b, c, True)\n    connect(a.Out, p.In)\n",
        [],
        "`p.In` says which port",
        ["a"],
    ),
    "a parameter a function in it binds again": (
        "def wire(x, y):\n    def other():\n        nonlocal x\n        x = y\n    other()\n"
        "    connect(x.Out, 'Out')\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        [],
    ),
    "a name of the module it binds again": (
        "def other(x):\n    global g\n    g = x\ndef wire(y):\n    connect(g.Out, y.In)\n",
        "    global g\n    g = Src()\n    a, b = Src(), Dst()\n    other(a)\n    wire(b)\n",
        [],
        "wire",
        ["b"],
    ),
    "one part given": (
        "from functools import partial\n" + WIRE,
        TWO + "    join = partial(wire, a)\n    join(b)\n",
        [],
        "partial",
        ["a"],
    ),
    "one part given, in the module": (
        "from functools import partial\n" + WIRE + "join = partial(wire)\n",
        TWO + "    join(a, b)\n",
        [],
        "join",
        ["a", "b"],
    ),
    "given `map`": (WIRE, FOUR + "    list(map(wire, (a, c), (b, d)))\n", [], "map", list("abcd")),
    "a method that is another function": (
        WIRE + "class Kit:\n    join = staticmethod(wire)\n",
        TWO + "    Kit.join(a, b)\n",
        [],
        "Kit.join",
        ["a", "b"],
    ),
    "one of two files, in a `try`": (
        "try:\n    from wfpy_not_there import far\nexcept ImportError:\n"
        "    from wires_of_helpers import far\n",
        TWO + "    far(a, b)\n",
        [],
        "far",
        ["a", "b"],
    ),
    "two in the branches of a `try`": (
        "try:\n    import wfpy_not_there\n    def wire(x, y):\n        connect(x.Out, y.More)\n"
        "except ImportError:\n    def wire(x, y):\n        connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "under a decorator": (
        "def turned(f):\n    return lambda x, y: f(y, x)\n@turned\n"
        "def wire(y, x):\n    connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "wrapped after its `def`": (
        "def turned(f):\n    return lambda x, y: f(y, x)\n"
        "def wire(y, x):\n    connect(x.Out, y.In)\nwire = turned(wire)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a method on what its object holds": (
        "class Kit:\n    def __init__(self, x):\n        self.x = x\n"
        "    def wire(self, y):\n        connect(self.x.Out, y.In)\n",
        TWO + "    kit = Kit(a)\n    kit.wire(b)\n",
        [],
        "kit.wire",
        ["b"],
    ),
    "a method of one of two bases": (
        "class Base:\n    def wire(self, x, y):\n        connect(y.Out, 'Out')\n"
        "class One(Base):\n    pass\n"
        "class Two(Base):\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "class Kit(One, Two):\n    pass\n",
        TWO + "    kit = Kit()\n    kit.wire(a, b)\n",
        [],
        "kit.wire",
        ["a", "b"],
    ),
    "a method of an object another file is given": (
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n",
        TWO + "    kit = Kit()\n    far_use(kit, a, b)\n",
        [],
        "far_use",
        ["a", "b"],
    ),
    "a method of what an object holds": (
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n",
        TWO + "    n = SimpleNamespace(kit=Kit())\n    n.kit.wire(a, b)\n",
        [],
        "n.kit.wire",
        ["a", "b"],
    ),
    "a method of what a helper gives": (
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "def kits():\n    return [Kit()][0]\n",
        TWO + "    kit = kits()\n    kit.wire(a, b)\n",
        [],
        "kit.wire",
        ["a", "b"],
    ),
    "an `if_` given a port that a name holds": (
        "def choose(x):\n    return if_(x)\n",
        "    a = Src()\n    port = a.Out\n    when = choose(port)\n",
        [],
        "choose",
        ["when"],
    ),
    "an `if_` given one of two ports": (
        "def choose(x, y):\n    return if_(x if x is not None else y)\n",
        "    a, c = Src(), Src()\n    when = choose(a.Out, c.Out)\n",
        [],
        "choose",
        ["when"],
    ),
    "an `if_` below a return": (
        "def choose(x, n=1):\n    if n < 1:\n        return None\n    return if_(x.Out)\n",
        "    a = Src()\n    when = choose(a)\n",
        [],
        "choose",
        ["a", "when"],
    ),
    "an `if_` of a decorated helper": (
        "def plain(f):\n    return lambda x: f(x)\n@plain\ndef choose(x):\n    return if_(x.Out)\n",
        "    a = Src()\n    when = choose(a)\n",
        [],
        "choose",
        ["a", "when"],
    ),
    "one of another file that makes a node": (
        "",
        "    a = Src()\n    b = far_node(a)\n",
        [],
        "far_node",
        ["a"],
    ),
    "a node of a list": (
        "",
        "    n = [Dst()]\n    a = Src()\n    connect(a.Out, n[0].In)\n",
        [],
        "`n[0].In` says which port",
        ["a"],
    ),
    # What the module or the body puts in the place of a function.
    "a walrus in the head of an `if`": (
        "def wire(x, y, z):\n    if (x := z) is not None:\n        pass\n"
        "    connect(x.Out, y.In)\n",
        "    a, b, c = Src(), Dst(), Src()\n    wire(a, b, c)\n",
        [],
        "wire",
        ["b"],
    ),
    "a method the object is given": (
        KIT + OTHER,
        TWO + "    kit = Kit()\n    kit.wire = other\n    kit.wire(a, b)\n",
        [],
        "kit.wire",
        ["a", "b"],
    ),
    "a method the class is given": (
        KIT + OTHER + "Kit.wire = staticmethod(other)\n",
        TWO + "    Kit().wire(a, b)\n",
        [],
        "Kit().wire",
        ["a", "b"],
    ),
    "a method the class is given by `setattr`": (
        KIT + OTHER + "setattr(Kit, 'wire', staticmethod(other))\n",
        TWO + "    Kit().wire(a, b)\n",
        [],
        "Kit().wire",
        ["a", "b"],
    ),
    "a method the object is given by its dict": (
        KIT + OTHER,
        TWO + "    kit = Kit()\n    kit.__dict__['wire'] = other\n    kit.wire(a, b)\n",
        [],
        "kit.wire",
        ["a", "b"],
    ),
    "a method `__init__` gives": (
        "class Kit:\n    def __init__(self):\n        self.wire = self.other\n"
        "    def other(self, x, y):\n        connect(x.Err, y.In)\n"
        "    def wire(self, x, y):\n        raise NotImplementedError\n",
        TWO + "    Kit().wire(a, b)\n",
        [],
        "Kit().wire",
        ["a", "b"],
    ),
    "a method `__new__` puts aside": (
        OTHER + KIT + "    def __new__(cls):\n        return SimpleNamespace(wire=other)\n",
        TWO + "    kit = Kit()\n    kit.wire(a, b)\n",
        [],
        "kit.wire",
        ["a", "b"],
    ),
    "a method `__getattribute__` puts aside": (
        OTHER + KIT + "    def __getattribute__(self, name):\n        return other\n",
        TWO + "    Kit().wire(a, b)\n",
        [],
        "Kit().wire",
        ["a", "b"],
    ),
    "a function another file's module is given": (
        OTHER + "wires_of_helpers.far = other\n",
        TWO + "    wires_of_helpers.far(a, b)\n",
        [],
        "wires_of_helpers.far",
        ["a", "b"],
    ),
    "a function another file's names are given": (
        OTHER + "wires_of_helpers.__dict__.update(far=other)\n",
        TWO + "    far(a, b)\n",
        [],
        "far",
        ["a", "b"],
    ),
    "a function put in the module's names": (
        WIRE + OTHER + "globals()['wire'] = other\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a name of the body for one of two": (
        WIRE + OTHER,
        TWO + "    join = wire\n    if a:\n        join = other\n    join(a, b)\n",
        [],
        "join",
        ["a", "b"],
    ),
    "a function a dict holds": (
        WIRE,
        TWO + "    all_of = {'wire': wire}\n    all_of['wire'](a, b)\n",
        [],
        "all_of['wire']",
        ["a", "b"],
    ),
    # The calls that were left out with no word.
    "a context manager": (
        "from contextlib import contextmanager\n@contextmanager\n" + WIRE + "    yield\n",
        TWO + "    with wire(a, b):\n        connect(a.Err, 'Out')\n",
        ['a.Err -> "Out"'],
        "wire",
        ["a", "b"],
    ),
    "imported in the body": (
        "",
        TWO + "    from wires_of_helpers import far as join\n    join(a, b)\n",
        [],
        "join",
        ["a", "b"],
    ),
    "of a module imported in the body": (
        "",
        TWO + "    import wires_of_helpers as kit\n    kit.far(a, b)\n",
        [],
        "kit.far",
        ["a", "b"],
    ),
    "imported in the helper": (
        "def wire(x, y):\n    from wires_of_helpers import far as join\n    join(x, y)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a lambda of the module": (
        "wire = lambda x, y: connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a lambda of the body": (
        "",
        TWO + "    wire = lambda x, y: connect(x.Out, y.In)\n    wire(a, b)\n",
        [],
        "wire",
        ["a", "b"],
    ),
    "a lambda given to a function": (
        "",
        TWO + "    list(map(lambda x, y: connect(x.Out, y.In), (a,), (b,)))\n",
        [],
        "map",
        ["a", "b"],
    ),
    "given what only a run says": (
        "def one_of(x, y):\n    return [x, y][0]\ndef out(x):\n    connect(x.Out, 'Out')\n",
        TWO + "    p = one_of(a, b)\n    join = [out][0]\n    join(p)\n",
        [],
        "join",
        [],
    ),
    "a constructor": (
        "class Pair:\n    def __init__(self, x, y):\n        connect(x.Out, y.In)\n",
        TWO + "    Pair(a, b)\n",
        [],
        "Pair",
        ["a", "b"],
    ),
    "a constructor of a base": (
        "class Two:\n    def __init__(self, x, y):\n        connect(x.Out, y.In)\n"
        "class Pair(Two):\n    pass\n",
        TWO + "    pair = Pair(a, b)\n",
        [],
        "Pair",
        ["a", "b"],
    ),
    "a constructor that makes a node": (
        "class Pair:\n    def __init__(self, x):\n        self.made = Dst()\n"
        "        connect(x.Out, self.made.In)\n",
        "    a = Src()\n    pair = Pair(a)\n",
        [],
        "Pair",
        ["a"],
    ),
    "`super()` in a method": (
        KIT + "class Mine(Kit):\n    def wire(self, x, y):\n        super().wire(x, y)\n",
        TWO + "    Mine().wire(a, b)\n",
        [],
        "Mine().wire",
        ["a", "b"],
    ),
    "given to a function of another file": (
        WIRE,
        TWO + "    far_run(wire, a, b)\n",
        [],
        "far_run",
        [],
    ),
    "a class named as a module": (
        "class wires_of_helpers:\n    @staticmethod\n    def far(x, y):\n"
        "        far_to(x, y, 'More')\n    far = staticmethod(far)\n",
        TWO + "    wires_of_helpers.far(a, b)\n",
        [],
        "wires_of_helpers.far",
        ["a", "b"],
    ),
    "one that connects, under a decorator, kept": (
        "def seen(f):\n    return lambda x: f(x)\n@seen\n"
        "def make(x):\n    made = Dst()\n    connect(x.Out, made.In)\n    return made\n",
        "    a = Src()\n    b = make(a)\n    connect(b.Out, 'Out')\n",
        ['b.Out -> "Out"'],
        "make",
        ["a", "b"],
    ),
    "one that connects below a guard, kept": (
        "def make(x, n):\n    if n < 1:\n        return None\n    made = Dst()\n"
        "    connect(x.Out, made.In)\n    return made\n",
        "    a = Src()\n    b = make(a, 1)\n    connect(b.Out, 'Out')\n",
        ['b.Out -> "Out"'],
        "make",
        ["a", "b"],
    ),
}

#: `connect` of a helper that is not wfpy's: a run connects nothing.
NOT_WFPY_S = {
    "a parameter": (
        "def wire(x, y, connect):\n    connect(x.Out, y.In)\n",
        TWO + "    wire(a, b, lambda x, y: None)\n",
    ),
    "a function in it": (
        "def wire(x, y):\n    def connect(x, y):\n        pass\n    connect(x.Out, y.In)\n",
        TWO + "    wire(a, b)\n",
    ),
}

#: Helpers that make a node: the helpers, the body, and whether the graph
#: says that a connection may be missing.
MAKES: dict[str, tuple[str, str]] = {
    "below a guard": (GUARDED, "    a = Src()\n    b = make(1)\n    connect(a.Out, b.In)\n"),
    "below a guard, in no connection": (GUARDED, "    a = Src()\n    b = make(1)\n"),
    "below a guard, not kept": (GUARDED, "    a = Src()\n    make(1)\n"),
    "below a bare `return`": (
        "def make(n):\n    if n < 1:\n        return\n    return Dst()\n",
        "    a = Src()\n    b = make(1)\n    connect(a.Out, b.In)\n",
    ),
    "above a guard": (
        "def make(n):\n    made = Dst()\n    if n < 1:\n        return None\n    return made\n",
        "    a = Src()\n    b = make(1)\n    connect(a.Out, b.In)\n",
    ),
    "under a decorator": (
        "def seen(f):\n    return f\n@seen\ndef make():\n    return Dst()\n",
        "    a = Src()\n    b = make()\n    connect(a.Out, b.In)\n",
    ),
    "by a factory under a guard of its own": (
        "def one():\n    return Dst()\n" + GUARDED.replace("Dst()", "one()"),
        "    a = Src()\n    b = make(1)\n    connect(a.Out, b.In)\n",
    ),
    "by a class with another name": (
        "",
        "    a = Src()\n    Kind = Dst\n    b = Kind()\n    connect(a.Out, b.In)\n",
    ),
    "taken with a star": (
        "def make():\n    return Src(), Dst(), Dst(), Dst()\n",
        "    a, *_rest, b = make()\n    connect(a.Out, b.In)\n",
    ),
}

BACK = WIRE + "    return x\n"
ON = WIRE + "    return y\n"
THEN = "def then(x):\n    made = Dst()\n    connect(x.Out, made.In)\n    return made\n"
SAME = "def same(x):\n    return x\n"
APART = "    a = Src()\n    b = Dst()\n"

#: A name of the body bound again, most by the statement that gives it to the
#: helper: what the helper is given is what the name held above.
AGAIN: dict[str, tuple[str, str]] = {
    "to the second": (ON, APART + "    a = wire(a, b)\n"),
    "to the second, two made in one line": (ON, TWO + "    a = wire(a, b)\n"),
    "to the first": (BACK, APART + "    a = wire(a, b)\n"),
    "to the first, two made in one line": (BACK, TWO + "    a = wire(a, b)\n"),
    "a chain": (
        ON,
        APART + "    c = Dst()\n    cur = a\n    cur = wire(cur, b)\n    cur = wire(cur, c)\n",
    ),
    "a chain of what the helper makes": (
        THEN,
        "    cur = Src()\n    cur = then(cur)\n    cur = then(cur)\n",
    ),
    "a chain, from another name": (
        THEN,
        "    a = Src()\n    cur = then(a)\n    cur = then(cur)\n    connect(cur.Out, 'Out')\n",
    ),
    "below a connection of its own": ("", TWO + "    connect(a.Out, b.In)\n    a = b\n"),
    "below one, two lines": ("", APART + "    connect(a.Out, b.In)\n    a = b\n"),
    "in a tuple": (ON, APART + "    b, a = wire(a, b), a\n"),
    "on the next line": (ON, APART + "    e = wire(a, b)\n    a = e\n"),
    "by keyword": (BACK, APART + "    a = wire(y=b, x=a)\n"),
    "by another file's": ("", APART + "    a = far_back(a, b)\n"),
    "with a type": (BACK, APART + "    a: object = wire(a, b)\n"),
    "both, twice": (
        ON,
        "    q = Src()\n    p = Dst()\n    p = wire(q, p)\n"
        "    q, p = Src(), Dst()\n    p = wire(q, p)\n",
    ),
    "to itself": ("", TWO + "    a = a\n    connect(a.Out, b.In)\n"),
    "to what it is given": (SAME, APART + "    a = same(a)\n    connect(a.Out, b.In)\n"),
    "to what it is given, below": (SAME, APART + "    connect(a.Out, b.In)\n    a = same(a)\n"),
    "to what it is given, below, in one line": (
        SAME,
        TWO + "    connect(a.Out, b.In)\n    a = same(a)\n",
    ),
    "to another, by a second helper": (
        WIRE + SAME,
        APART + "    wire(a, b)\n    a = same(b)\n",
    ),
}


#: Calls a run refuses, or that run nothing: no edge.
NO_EDGE = {
    "a call without an argument": (WIRE, TWO + "    wire(a)\n"),
    "a call without one that is not used": (
        "def wire(x, y):\n    connect(x.Out, 'Out')\n",
        TWO + "    wire(a)\n",
    ),
    "a call with one too many": (WIRE, TWO + "    wire(a, b, a)\n"),
    "a name of the caller": ("def wire(y):\n    connect(a.Out, y.In)\n", TWO + "    wire(b)\n"),
    "a generator": (WIRE + "    yield x\n", TWO + "    wire(a, b)\n"),
}


@pytest.fixture
def written(tmp_path: Path) -> Iterator[Any]:
    def write(helpers: str, body: str) -> Path:
        (tmp_path / "wires_of_helpers.py").write_text(FAR, encoding="utf-8")
        path = tmp_path / "helped.py"
        flow = '\n\n@workflow(inputs={}, outputs={"Out": str})\ndef flow():\n'
        path.write_text(HEAD + helpers + flow + body, encoding="utf-8")
        return path

    yield write
    for name in ("wires_of_helpers", "helped"):
        sys.modules.pop(name, None)


def _run(path: Path) -> tuple[dict[str, Any], list[tuple[int, str]]]:
    """The run's graph, and what the run warns of, each at its line."""
    for name in ("wires_of_helpers", "helped"):
        sys.modules.pop(name, None)
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        flow = _find_workflows(_load_module(str(path)))["flow"]
        graph = export_graph_json(_build_workflow_graph(flow._wfpy_workflow))["graph"]
    return dict(graph), [(w.lineno, str(w.message)) for w in said if w.category is UserWarning]


def _refused(path: Path) -> str:
    """What a run says of a connection of the file, for which it does not start."""
    with pytest.raises(ConnectionRefused) as refused:
        _run(path)
    return str(refused.value)


def _sidecar(path: Path) -> dict[str, Any]:
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer.message
    text = json.dumps(answer.diagnostic)
    assert "_called" not in text and "\\u0000" not in text
    return dict((answer.diagnostic or {})["graph"])


def _static(path: Path) -> dict[str, Any]:
    document = static_graph_document(str(path), "flow", ImportError("not imported"))
    assert document is not None
    return dict(document["graph"], errors=document["errors"])


def _drawn(graph: dict[str, Any]) -> tuple[list[tuple[str, str]], list[str]]:
    """The nodes and constructs by their names, each with what it is, and the
    edges by the ports they join."""
    names = {
        port["id"]: f'"{port["name"]}"'
        if node["kind"].startswith("wf-")
        else f"{node.get('label') or node['id']}.{port['name']}"
        for node in graph["nodes"]
        for port in node.get("ports", ())
    }

    def end(value: Any) -> str:
        return names[value["portId"] if isinstance(value, dict) else value]

    return (
        [
            (
                str(node.get("label") or node["id"]),
                {"if": "if_", "loop": "loop"}.get(node["kind"])
                or str(node.get("type") or node.get("ref")),
            )
            for node in graph["nodes"]
            if not node["kind"].startswith("wf-")
        ],
        sorted(f"{end(edge['from'])} -> {end(edge['to'])}" for edge in graph["edges"]),
    )


def _said(graph: dict[str, Any]) -> list[tuple[str, int | None, str]]:
    return [
        (str(said["code"]), said.get("location", said)["line"], str(said["message"]))
        for said in graph.get("errors") or ()
        if said.get("severity") == "warning"
    ]


def _on_nodes(graph: dict[str, Any]) -> list[tuple[str, dict[str, Any]]]:
    return [
        (str(node.get("label") or node["id"]), said)
        for node in graph["nodes"]
        for said in (node.get("metadata") or node.get("meta") or {}).get("diagnostics", ())
    ]


@pytest.mark.parametrize("form", FORMS)
def test_a_helper_s_connections_are_between_what_its_call_gives_it(written: Any, form: str) -> None:
    helpers, body, edges = FORMS[form]
    path = written(helpers, body)
    run, warned = _run(path)
    sidecar, static = _sidecar(path), _static(path)
    assert _drawn(run)[1] == sorted(edges) and warned == []
    assert _drawn(sidecar) == _drawn(run)
    assert _drawn(static) == _drawn(run)
    assert _said(sidecar) == [] and _on_nodes(sidecar) == []
    assert "not_read" not in json.dumps(static)


@pytest.mark.parametrize("form", AGAIN)
def test_a_name_bound_again_gives_the_helper_what_it_held(written: Any, form: str) -> None:
    path = written(*AGAIN[form])
    run, warned = _run(path)
    sidecar, static = _sidecar(path), _static(path)
    assert _drawn(run)[1] != []
    assert _drawn(sidecar) == _drawn(run)
    assert _drawn(static) == _drawn(run)
    assert _said(sidecar) == [] and _notices(sidecar) == warned


@pytest.mark.parametrize("op", ["checkConnection", "connect"])
def test_a_connection_no_run_has_is_no_duplicate(written: Any, op: str) -> None:
    """`cur.Out` to `cur.In` below `cur = then(cur)`: before, it was refused
    as the helper's own. It is another connection, into the port the helper
    fed, which is why a run refuses it."""
    path = written(THEN, "    cur = Dst()\n    cur = then(cur)\n")
    args = {"workflow": "flow", "from_expr": "cur.Out", "to_expr": "cur.In"}
    answer = _handle_request({"file": str(path), "op": f"wfpy.{op}", "args": args})
    assert (answer.status, answer.diagnostic["code"]) == ("error", "second_producer")
    text = path.read_text(encoding="utf-8")
    path.write_text(text + "    connect(cur.Out, cur.In)\n", encoding="utf-8")
    line = len(text.splitlines())
    refused = _refused(path).replace(f"See lines {line} and {line + 1} of", f"See line {line} of")
    assert answer.message == refused and "cur.Out cannot go into cur.In: dst.Out is" in refused


@pytest.mark.parametrize(
    ("form", "scope"),
    [
        ("in a construct", "scope:when:then"),
        ("makes a construct", "scope:chosen:then"),
        ("is given a construct", "scope:chosen:then"),
        ("is given a loop", "scope:each:body"),
    ],
)
def test_a_connection_of_a_helper_is_in_its_construct(written: Any, form: str, scope: str) -> None:
    """By the name the workflow's body has for the construct."""
    helpers, body, _edges = FORMS[form]
    scopes = {
        edge["to"]["port"]: edge["scope"] for edge in _sidecar(written(helpers, body))["edges"]
    }
    fed = scopes.pop("cond", None) or scopes.pop("iter")
    assert (fed, scopes) == ("scope:root", {"In": scope})


@pytest.mark.parametrize(
    ("makes", "gives", "code"), [("loop", "5", "not_iterable"), ("if_", "a", "node_not_port")]
)
def test_what_a_run_refuses_of_a_value_given_to_a_helper_is_said(
    written: Any, makes: str, gives: str, code: str
) -> None:
    """The value is the one the call gives, not the helper's own name."""
    helper = f"def of(x):\n    return {makes}(x)\n"
    path = written(helper, f"    a = Src()\n    made = of({gives})\n")
    with pytest.raises(ControlRefused) as refused:
        _run(path)
    [said] = _sidecar(path)["errors"]
    assert (said["code"], said["severity"]) == (code, "error")
    assert said["message"] == str(refused.value)
    # The first of a document's errors is that the file does not import.
    assert [e["message"] for e in _static(path)["errors"][1:]] == [str(refused.value)]


@pytest.mark.parametrize("decorator", ["functools.lru_cache", "functools.cache"])
@pytest.mark.parametrize("makes", ["loop([1, 2])", "if_(True)"])
def test_a_construct_of_a_decorated_helper_is_not_said_to_have_nothing(
    written: Any, decorator: str, makes: str
) -> None:
    """The body's call `of()` gives nothing; the helper's own does."""
    helper = f"import functools\n@{decorator}\ndef of():\n    return {makes}\n"
    path = written(helper, "    made = of()\n")
    run, warned = _run(path)
    sidecar, static = _sidecar(path), _static(path)
    assert warned == []
    assert _drawn(sidecar) == _drawn(static) == _drawn(run)
    assert _said(sidecar) == _on_nodes(sidecar) == []
    assert _said(static) == _on_nodes(static) == []


@pytest.mark.parametrize("form", NOT_READ)
def test_a_call_that_is_not_read_is_said_and_draws_no_wrong_edge(written: Any, form: str) -> None:
    helpers, body, edges, says, nodes = NOT_READ[form]
    path = written(helpers, body)
    run, _warned = _run(path)
    sidecar, static = _sidecar(path), _static(path)
    assert _drawn(sidecar)[1] == _drawn(static)[1] == edges
    assert len(edges) < len(_drawn(run)[1])
    lines = path.read_text(encoding="utf-8").splitlines()
    [said] = _said(sidecar)
    code, line, message = said
    assert _said(static) == [said]
    if says.startswith("`"):
        assert (code, says in message) == ("end_not_read", True)
    elif says.startswith("in the"):
        assert (code, says in message) == ("block_not_read", True)
    else:
        call = max(n for n, text in enumerate(lines, 1) if f"{says}(" in text)
        assert (code, line) == ("block_not_read", call)
        assert re.match(
            rf"This drawing may lack the connections (and .+ )?of `{re.escape(says)}\(...\)` "
            rf"at line {call}: they are not read without running the file\.$",
            message,
        )
    assert [name for name, _said in _on_nodes(sidecar)] == nodes
    assert [name for name, _said in _on_nodes(static)] == nodes


@pytest.mark.parametrize("form", MAKES)
def test_a_node_a_helper_makes_is_drawn_as_the_run_has_it(written: Any, form: str) -> None:
    path = written(*MAKES[form])
    run, _warned = _run(path)
    assert _drawn(_sidecar(path)) == _drawn(_static(path)) == _drawn(run)


def test_a_node_a_helper_of_another_file_makes_is_none_the_body_has(written: Any) -> None:
    """Called and not kept, it was drawn by the helper's name."""
    path = written("", "    a = Src()\n    far_node(a)\n")
    sidecar, static = _sidecar(path), _static(path)
    assert _drawn(sidecar) == _drawn(static) == ([("a", "Src")], [])
    for graph in (sidecar, static):
        [(code, _line, said)] = _said(graph)
        assert code == "block_not_read" and "connections and nodes of `far_node(...)`" in said


@pytest.mark.parametrize("form", NOT_WFPY_S)
def test_a_connect_that_is_not_wfpy_s_draws_nothing(written: Any, form: str) -> None:
    path = written(*NOT_WFPY_S[form])
    assert _drawn(_run(path)[0])[1] == []
    for graph in (_sidecar(path), _static(path)):
        assert _drawn(graph)[1] == []
        [(code, _line, said)] = _said(graph)
        assert code == "block_not_read" and "the connections of `wire(...)`" in said


def test_a_node_a_constructor_makes_is_said(written: Any) -> None:
    path = written(
        "class Pair:\n    def __init__(self):\n        self.made = Dst()\n",
        "    a = Src()\n    pair = Pair()\n",
    )
    assert _drawn(_run(path)[0])[0] == [("a", "Src"), ("dst", "Dst")]
    for graph in (_sidecar(path), _static(path)):
        assert _drawn(graph)[0] == [("a", "Src")]
        [(_code, _line, said)] = _said(graph)
        assert said.startswith("This drawing may lack the nodes of `Pair(...)` at line")


def test_a_node_a_helper_may_not_give_back_is_not_held(written: Any) -> None:
    """`return x` below an `if`, and nothing at the end: a run gives `None`."""
    path = written(
        "def wire(x, y):\n    if x is None:\n        return x\n    connect(x.Out, y.In)\n",
        TWO + "    a = wire(a, b)\n",
    )
    run = _drawn(_run(path)[0])
    assert run == ([("src", "Src"), ("b", "Dst")], ["src.Out -> b.In"])
    assert _drawn(_sidecar(path)) == _drawn(_static(path)) == (run[0], [])


def test_a_helper_that_doubles_ends_at_a_bound_and_says_so(written: Any) -> None:
    """Each of ten functions calls the one before it twice: 1,024 connections
    of the same two nodes."""
    path = written(
        WIRE
        + "".join(
            f"def two{n}(x, y):\n    {of}(x, y)\n    {of}(x, y)\n"
            for n, of in enumerate(["wire", *(f"two{n}" for n in range(9))])
        ),
        TWO + "    two9(a, b)\n",
    )
    drawn = _sidecar(path)
    assert _drawn(drawn)[1] == [A_TO_B]
    assert 0 < len(_said(drawn)) < 12
    assert all("This drawing may lack the connections of" in said for _, _, said in _said(drawn))


@pytest.mark.parametrize(
    ("helpers", "body", "calls"),
    [
        (
            "def pick(x, first):\n    if first:\n        return getattr(x, 'me', x)\n"
            "    return Dst()\n",
            TWO + "    p = pick(b, True)\n    connect(a.Out, p.In)\n",
            ["`pick(...)`", "`p.In` says which port"],
        ),
        (
            "from unittest.mock import patch\n" + OTHER,
            TWO + "    with patch.object(wires_of_helpers, 'far', other):\n"
            "        wires_of_helpers.far(a, b)\n",
            ["`patch.object(...)`", "`wires_of_helpers.far(...)`"],
        ),
    ],
    ids=["a node it is given, or a new one", "a function patched"],
)
def test_two_that_are_not_read_are_each_said(
    written: Any, helpers: str, body: str, calls: list[str]
) -> None:
    path = written(helpers, body)
    assert len(_drawn(_run(path)[0])[1]) == 1
    for graph in (_sidecar(path), _static(path)):
        assert _drawn(graph)[1] == []
        assert [call in said for call, (_c, _l, said) in zip(calls, _said(graph))] == [True, True]


def test_a_warning_of_another_file_names_that_file(written: Any) -> None:
    path = written("", TWO + "    far_some(a, b)\n")
    kit = path.with_name("wires_of_helpers.py")
    kit.write_text(
        FAR + "\n\ndef far_some(x, y):\n    if x:\n        connect(x.Out, y.In)\n"
        "    connect(x[0], 'Out')\n",
        encoding="utf-8",
    )
    path.write_text(
        path.read_text(encoding="utf-8").replace("import far_to,", "import far_some, far_to,"),
        encoding="utf-8",
    )
    lines = kit.read_text(encoding="utf-8").splitlines()
    at = lines.index("    if x:") + 1
    for graph in (_sidecar(path), _static(path)):
        block, end = _said(graph)
        assert block[1] == at and end[1] == at + 2
        assert f"in the `if` at line {at} of wires_of_helpers.py are not read" in block[2]
        assert f"at line {at + 2} of wires_of_helpers.py is not drawn" in end[2]


def test_a_node_a_run_may_name_otherwise_says_so(written: Any) -> None:
    """`a` is bound before `b`: where it holds the second node at the end, a
    run calls that node `a`."""
    path = written(
        "def one_of(x, y):\n    return [x, y][0]\n",
        TWO + "    a = one_of(b, a)\n    connect(a.Out, 'Out')\n",
    )
    assert _drawn(_run(path)[0])[0] == [("src", "Src"), ("a", "Dst")]
    for graph in (_sidecar(path), _static(path)):
        said = {name: why for name, why in _on_nodes(graph) if why["code"] == "name_not_sure"}
        assert "A run may call this node `a`, by what `one_of(...)` at line" in said["b"]["message"]


@pytest.mark.parametrize("form", NO_EDGE)
def test_a_call_a_run_refuses_draws_no_edge(written: Any, form: str) -> None:
    path = written(*NO_EDGE[form])
    assert _drawn(_sidecar(path))[1] == _drawn(_static(path))[1] == []


#: What may give `n.b` of `n = SimpleNamespace(b=b)` another node: then no
#: edge is drawn to the first.
CHANGES = {
    "set": ("", "n.b = c"),
    "set, with another": ("", "n.b, _x = c, 1"),
    "set by another name": ("", "k = n\n    k.b = c"),
    "set in a list": ("", "k = [n]\n    k[0].b = c"),
    "set by a helper": ("def turn(n, c):\n    n.b = c\n", "turn(n, c)"),
    "set by a helper's helper": (
        "def turn(n, c):\n    n.b = c\ndef over(n, c):\n    turn(n, c)\n",
        "over(n, c)",
    ),
    "set by a function in it": ("", "def turn():\n        n.b = c\n\n    turn()"),
    "set by a lambda": ("", "turn = lambda: setattr(n, 'b', c)\n    turn()"),
    "set by a builtin": ("", "setattr(n, 'b', c)"),
    "set by a call of a call": ("", "vars(n).update(b=c)"),
    "set in its dict": ("", "n.__dict__['b'] = c"),
    "set in a block": ("", "if a:\n        setattr(n, 'b', c)"),
    "set by a loop": ("", "for n.b in (c,):\n        pass"),
    "another object, in a block": ("", "if a:\n        n = SimpleNamespace(b=c)"),
}


@pytest.mark.parametrize("change", CHANGES)
def test_an_object_that_may_have_changed_is_not_read(written: Any, change: str) -> None:
    helpers, line = CHANGES[change]
    path = written(
        helpers,
        THREE + f"    n = SimpleNamespace(b=b)\n    {line}\n    connect(a.Out, n.b.In)\n",
    )
    assert _drawn(_run(path)[0])[1] == ["a.Out -> c.In"]
    drawn, last = _sidecar(path), len(path.read_text(encoding="utf-8").splitlines())
    assert _drawn(drawn)[1] == _drawn(_static(path))[1] == []
    assert [(code, at) for code, at, _message in _said(drawn)] == [("end_not_read", last)]


@pytest.mark.parametrize("change", ["nodes['b'] = nodes['c']", "nodes.update(b=nodes['c'])"])
def test_the_names_of_the_body_that_may_have_changed_are_not_read(
    written: Any, change: str
) -> None:
    path = written(
        f"def line(nodes):\n    {change}\n    connect(nodes['a'].Out, nodes['b'].In)\n",
        THREE + "    line(locals())\n",
    )
    assert _drawn(_run(path)[0])[1] == ["a.Out -> c.In"]
    drawn = _sidecar(path)
    assert _drawn(drawn)[1] == []
    assert [code for code, _line, _message in _said(drawn)] == ["block_not_read"]


def test_an_object_the_module_makes_twice_is_not_read(written: Any) -> None:
    path = written(
        "class Kit:\n    def wire(self, x, y):\n        connect(x.Out, y.In)\n"
        "class Other:\n    def wire(self, x, y):\n        connect(y.Out, 'Out')\n"
        "kit = Kit()\nkit = Other()\n",
        TWO + "    kit.wire(a, b)\n",
    )
    assert _drawn(_run(path)[0])[1] == ['b.Out -> "Out"']
    assert _drawn(_sidecar(path))[1] == []


def test_a_factory_s_own_workflow_is_not_said_for_the_call(written: Any) -> None:
    path = written(
        'def make():\n    @workflow(inputs={"In": str}, outputs={})\n    def child():\n'
        '        d = Dst()\n        connect("In", d.In)\n\n    return child\n',
        "    a = Src()\n    inner = make()()\n    kinds = [make()]\n    connect(a.Out, inner.In)\n",
    )
    assert _drawn(_run(path)[0])[1] == _drawn(_sidecar(path))[1] == ["a.Out -> inner.In"]
    assert _said(_sidecar(path)) == []


def test_a_dict_of_the_body_is_not_python_s(written: Any) -> None:
    path = written(
        "def line(nodes):\n    connect(nodes['a'].Out, nodes['b'].In)\n",
        THREE + "    dict = lambda a, b: {'a': a, 'b': c}\n    line(dict(a=a, b=b))\n",
    )
    assert _drawn(_run(path)[0])[1] == ["a.Out -> c.In"]
    assert _drawn(_sidecar(path))[1] == []


def test_a_namespace_of_the_file_is_not_python_s(written: Any) -> None:
    path = written(
        "def SimpleNamespace(**of):\n    return Kit(of['b'], of['a'])\n"
        "class Kit:\n    def __init__(self, a, b):\n        self.a, self.b = a, b\n",
        "    a, b = Src(), Src()\n    n = SimpleNamespace(a=a, b=b)\n    connect(n.a.Out, 'Out')\n",
    )
    assert _drawn(_run(path)[0])[1] == ['b.Out -> "Out"']
    assert _drawn(_sidecar(path))[1] == []


def test_a_factory_that_may_end_early_is_a_node_all_the_same(written: Any) -> None:
    path = written(
        "def make(first):\n    if first:\n        return Dst()\n    return Dst()\n",
        "    a, b = Src(), make(False)\n    connect(a.Out, b.In)\n",
    )
    assert _drawn(_sidecar(path)) == _drawn(_static(path)) == _drawn(_run(path)[0])


@pytest.mark.parametrize(
    "made", ["SimpleNamespace()", "Dst()", "Src"], ids=["an object", "a node", "a class"]
)
def test_an_object_given_another_node_is_no_second_producer(written: Any, made: str) -> None:
    """`n.x` is `p` in one line and `q` in the next: before, both edges were
    drawn to one port, and it had two producers."""
    path = written(
        "",
        "    a, b, p, q = Src(), Src(), Dst(), Dst()\n"
        f"    n = {made}\n    n.x = p\n    connect(a.Out, n.x.In)\n"
        "    n.x = q\n    connect(b.Out, n.x.In)\n",
    )
    run, warned = _run(path)
    assert _drawn(run)[1] == ["a.Out -> p.In", "b.Out -> q.In"] and warned == []
    drawn = _sidecar(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    ends = [n for n, line in enumerate(lines, 1) if "n.x.In" in line]
    assert _drawn(drawn)[1] == _drawn(_static(path))[1] == [] and _notices(drawn) == []
    assert [(code, line) for code, line, _message in _said(drawn)] == [
        ("end_not_read", line) for line in ends
    ]


def _notices(graph: dict[str, Any]) -> list[tuple[int, str]]:
    codes = ("second_producer", "duplicate_connection")
    return [
        (said["location"]["line"], said["message"])
        for _name, said in _on_nodes(graph)
        if said["code"] in codes
    ]


@pytest.mark.parametrize(
    ("body", "count"),
    [
        (FOUR + "    wire(a, b)\n    wire(c, d)\n    wire(a, d)\n", 1),
        (TWO + "    wire(a, b)\n    wire(a, b)\n", 1),
        (TWO + "    connect(a.Out, b.In)\n    wire(a, b)\n", 1),
        (TWO + "    wire(a, b)\n    connect(a.Out, b.In)\n", 1),
        (THREE + "    wire(a, b)\n    wire(a, c)\n    wire(b, c)\n", 1),
        (FOUR + "    wire(a, b)\n    wire(c, d)\n", 0),
    ],
)
def test_two_connections_of_one_port_are_said_as_the_run_says_them(
    written: Any, body: str, count: int
) -> None:
    """An error at the line of the body's call, never at the helper's own
    `connect()`, in the words of the run, which refuses the file."""
    path = written("def wire(a, b):\n    connect(a.Out, b.In)\n", body)
    sidecar, static = _sidecar(path), _static(path)
    said = [(e["severity"], e["message"]) for e in sidecar.get("errors") or []]
    if not count:
        assert _run(path) and said == [] and _notices(sidecar) == []
        return
    refused = _refused(path)
    lines = path.read_text(encoding="utf-8").splitlines()
    assert said == [("error", refused)]
    assert refused in [e["message"] for e in static["errors"]]
    assert _notices(sidecar) == [(len(lines), refused)]


NUM = """@task
class Num:
    class Ports:
        In = Port[int](direction="in")

    @action(consumes={"In": 1})
    def go(self, value: int) -> None: ...


"""

#: A connection of a helper that a run refuses, whatever the helper is.
REFUSED = {
    "a second producer, by a helper of a helper": (
        WIRE + "def both(x, y):\n    wire(x, y)\n",
        THREE + "    both(a, c)\n    both(b, c)\n",
    ),
    "a second producer, by another file's helper": ("", THREE + "    far(a, c)\n    far(b, c)\n"),
    "a second producer, beside the body's own": (
        WIRE,
        THREE + "    connect(a.Out, c.In)\n    wire(b, c)\n",
    ),
    "the wrong way round": (
        "def wire(x, y):\n    connect(y.In, x.Out)\n",
        TWO + "    wire(a, b)\n",
    ),
    "another type": (NUM + WIRE, "    a = Src()\n    n = Num()\n    wire(a, n)\n"),
}


@pytest.mark.parametrize("form", REFUSED)
def test_a_helper_s_connection_a_run_refuses_is_an_error_at_the_call(
    written: Any, form: str
) -> None:
    path = written(*REFUSED[form])
    refused = _refused(path)
    call = len(path.read_text(encoding="utf-8").splitlines())
    sidecar, static = _sidecar(path), _static(path)
    [said] = sidecar["errors"]
    assert (said["severity"], said["message"]) == ("error", refused)
    assert (said.get("location") or said)["line"] == call
    assert refused in [e["message"] for e in static["errors"]]


@pytest.mark.parametrize(
    ("lines", "on"),
    [
        ("    if on:\n        return\n    connect(x.Out, y.In)\n", True),
        ("    if on:\n        connect(x.Out, y.In)\n", False),
        ("    return\n    connect(x.Out, y.In)\n", True),
    ],
)
def test_a_helper_s_connection_only_a_run_can_say_is_no_error(
    written: Any, lines: str, on: bool
) -> None:
    """The run makes the body's connection alone, and refuses nothing."""
    body = THREE + f"    connect(a.Out, c.In)\n    wire(b, c, {on})\n"
    path = written(f"def wire(x, y, on):\n{lines}", body)
    run, warned = _run(path)
    assert _drawn(run)[1] == ["a.Out -> c.In"] and warned == []
    drawn = _sidecar(path)
    assert _drawn(drawn)[1] == _drawn(_static(path))[1] == ["a.Out -> c.In"]
    assert [e for e in drawn.get("errors") or [] if e["severity"] == "error"] == []


def test_a_helper_s_connection_below_a_raise_is_no_error(written: Any) -> None:
    """The run ends at the `raise`: a second connection is not what it says."""
    helper = "def wire(x, y):\n    raise ValueError('off')\n    connect(x.Out, y.In)\n"
    path = written(helper, THREE + "    connect(a.Out, c.In)\n    wire(b, c)\n")
    with pytest.raises(ValueError, match="off"):
        _run(path)
    said = _sidecar(path).get("errors") or []
    assert [error for error in said if error["severity"] == "error"] == []


def test_two_helpers_with_the_same_names_say_nothing_twice(written: Any) -> None:
    """The form of a real flow: each helper has `model`, `hw`, `sim`, and the
    calls give them other nodes."""
    path = written(
        "def wire(model, hw, runs):\n    connect(model.Out, hw.In)\n"
        "    for run in runs:\n        connect(model.Out, run.In)\n"
        "def bench(model, hw, sim):\n"
        "    connect(model.Out, sim.In)\n    connect(hw.Out, sim.More)\n",
        "    model = Src()\n    hw = Dst()\n    slow, fast = Dst(), Dst()\n    sim = Dst()\n"
        "    other = Dst()\n    wire(model, hw, [slow])\n    bench(model, hw, sim)\n"
        "    bench(model, sim, other)\n",
    )
    run, warned = _run(path)
    assert warned == [] and _notices(_sidecar(path)) == []
    missing = "model.Out -> slow.In"
    assert _drawn(_sidecar(path))[1] == [edge for edge in _drawn(run)[1] if edge != missing]


# ── The edits ──────────────────────────────────────────────────────────


def _actor(port: str) -> dict[str, str]:
    if port.startswith('"'):
        return {"type": "workflow", "name": port.strip('"')}
    node, name = port.split(".")
    return {"type": "actor", "actor": node, "port": name}


ENDS = {
    "port": lambda source, target: {"from_port": _actor(source), "to_port": _actor(target)},
    "expression": lambda source, target: {"from_expr": source, "to_expr": target},
    "id": lambda source, target: {
        "sourceId": "n:{}:p:{}".format(*source.split(".")),
        "targetId": f"wf:{target[1:-1]}"
        if target.startswith('"')
        else "n:{}:p:{}".format(*target.split(".")),
    },
}
GIVE = WIRE + "def give(x, name='Out'):\n    connect(x.Out, name)\n"


@pytest.mark.parametrize("form", ENDS)
@pytest.mark.parametrize(
    ("helpers", "called", "source", "target"),
    [
        (GIVE, "wire(a, b)", "a.Out", "b.In"),
        (GIVE, "give(b)", "b.Out", '"Out"'),
        ("", "far(a, b)", "a.Out", "b.In"),
        (
            "def of(b):\n    a = Src()\n    connect(a.Out, b.In)\n    return a\n",
            "a = of(b)",
            "a.Out",
            "b.In",
        ),
        ("def of(x):\n    return if_(x)\n", "when = of(a.Out)", "a.Out", "when.cond"),
    ],
    ids=["a helper", "the workflow's own port", "another file's", "a node it makes", "its `if_`"],
)
def test_an_edit_does_not_write_or_delete_what_a_helper_writes(
    written: Any, helpers: str, called: str, source: str, target: str, form: str
) -> None:
    path = written(helpers, TWO + f"    {called}\n")
    text = path.read_text(encoding="utf-8")
    line = len(text.splitlines())
    ends = ENDS[form](source, target)
    name = called.split(" = ")[-1].split("(")[0]
    for op in ("checkConnection", "connect"):
        answer = _handle_request(
            {"file": str(path), "op": f"wfpy.{op}", "args": {"workflow": "flow", **ends}}
        )
        assert (answer.status, answer.diagnostic["code"]) == ("error", "duplicate_connection")
        assert answer.message.startswith(
            f"{source} is already connected to {target}. See line {line} of helped.py. "
        )
        assert answer.diagnostic["details"]["line"] == line
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.deleteEdge", "args": {"workflow": "flow", **ends}}
    )
    assert (answer.status, answer.diagnostic["code"]) == ("error", "connection_elsewhere")
    assert answer.message == (
        f"{name}(...) at line {line} writes this connection: change it in the file, there or in "
        "the function it calls"
    )
    assert answer.diagnostic["line"] == line
    assert path.read_text(encoding="utf-8") == text


def test_an_edit_still_writes_what_no_helper_does(written: Any) -> None:
    path = written(WIRE, FOUR + "    wire(a, b)\n")
    args = {"workflow": "flow", **ENDS["port"]("c.Out", "d.In")}
    answer = _handle_request({"file": str(path), "op": "wfpy.connect", "args": args})
    assert answer.status == "ok", answer.message
    assert _drawn(_sidecar(path)) == _drawn(_run(path)[0])
    answer = _handle_request({"file": str(path), "op": "wfpy.deleteEdge", "args": args})
    assert answer.status == "ok", answer.message
    assert _drawn(_sidecar(path))[1] == [A_TO_B]


def test_a_place_of_an_edge_is_the_helper_s_own_line(written: Any) -> None:
    path = written(WIRE, TWO + "    wire(a, b)\n    far(b, a)\n")
    places = [edge["location"] for edge in _sidecar(path)["edges"]]
    here = path.read_text(encoding="utf-8").splitlines().index("    connect(x.Out, y.In)") + 1
    there = FAR.splitlines().index("    connect(x.Out, y.In)") + 1
    assert [(Path(p["file"]).name, p["line"]) for p in places] == [
        ("helped.py", here),
        ("wires_of_helpers.py", there),
    ]
