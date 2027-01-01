"""The rules of a node: what its class declares, and what its firings do.

A class, a node or a firing that breaks one stops the workflow with an error
of wfpy's words and the place in the source, at the first of the three that
can know it. Where the source shows the mistake, both drawings of the file say
the same words on the node, at the same place. Each refusal of a table below
has a right class beside it that nothing is said of.
"""

from __future__ import annotations

import ast
import collections
import datetime
import enum
import functools
import json
import os
import subprocess
import sys
import textwrap
import typing
import warnings
from pathlib import Path
from typing import Any

import pytest

import wfpy
from wfpy import Port, _node_rules, _port_types, action, agent, connect, guard, run, task, workflow
from wfpy._action_keys import listed, quoted
from wfpy._agent_io_runtime import _build_agent_runtime_instruction
from wfpy._connection_rules import see
from wfpy._mock_agent_runtime import build_mock_outputs
from wfpy._node_rules import NodeRuleBroken, fires_for_ever, says_nothing, shown
from wfpy._run_event_stream import RunEventStream
from wfpy._static_plan import static_graph_document
from wfpy._validation_runtime import told_to_the_person
from wfpy.cli import _load_module
from wfpy.runner import _build_workflow_graph
from wfpy.sidecar import _handle_request
from wfpy.types import extract_ports

REPO = Path(__file__).resolve().parents[1]

HEAD = """\
import functools
from typing import Any, Literal

from wfpy import (
    File, Port, action, agent, connect, guard, source, streamblocks, task, tool, viewer, workflow,
)


"""

#: One node of the class under test, `N`, fed from the workflow's input.
FLOW = """

@workflow(inputs={"In": object}, outputs={"Out": object})
def flow():
    n = N()
    connect("In", n.In)
    connect(n.Out, "Out")
"""

IN_OUT = """\
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")

"""

REPORT = IN_OUT.replace("In = Port[object](", 'In = Port[object](name="Report", ')

TWO_OUT = """\
    class Ports:
        In = Port[object](direction="in")
        Out = Port[object](direction="out")
        Err = Port[object](direction="out")

"""

#: The same with an output of a type that does not take None.
TEXT = IN_OUT.replace("Out = Port[object]", "Out = Port[str]")
TEXT_TOO = TWO_OUT.replace("Err = Port[object]", "Err = Port[str]")

BOTH = """    @action(consumes={"In": 1}, produces={"Out": 1, "Err": 1})
"""
ONE = """    @action(consumes={"In": 1}, produces={"Out": 1})
"""
FREE_ONE = ONE.replace('{"In": 1}', "{}")
#: What a port that takes None is declared for, and what an action that reads no
#: port does with one.
TO_BE_READ = " only for a None that the next node is to read"
AGAIN = ": it is then sent at every firing"
#: A type longer than a message has room for.
LONG = "Literal[" + ", ".join(f"'value number {n}'" for n in range(9)) + "]"


FREE = """    @action(consumes={})
"""
READY = """        self.ready = True
"""
GO = f"{ONE}    def go(self, x): return x\n"
ENDLESS = (
    " would never stop firing: it reads no port and has no guard.{see} Returning None does not "
    "stop it: give it a guard that turns False when there is no more to do, "
    "@guard(lambda self: not self.done), "
)
GOES_ON = " If it is to go on until Ctrl-C or an error, say so with @guard(lambda self: True)."


def _typed(declared: str, name: str = "Out") -> str:
    return IN_OUT.replace(f"{name} = Port[object](", f"{name} = Port[{declared}](")


def _task(body: str, ports: str = IN_OUT, decorator: str = "@task") -> str:
    return f"{decorator}\nclass N:\n{ports}{body}"


def _file(folder: Path, body: str, flow: str = FLOW, name: str = "flow.py") -> Path:
    path = folder / name
    path.write_text(HEAD + body + flow, encoding="utf-8")
    return path


def _ran(path: Path, value: Any = "x", **options: Any) -> dict[str, Any]:
    module = _load_module(str(path))
    return dict(run(module.flow, {"In": value}, out_dir=path.parent / "out", **options))


def _refused(path: Path, value: Any = "x") -> NodeRuleBroken:
    with pytest.raises(NodeRuleBroken) as caught:
        _ran(path, value)
    return caught.value


def _line_of(path: Path, text: str) -> int:
    lines = path.read_text(encoding="utf-8").splitlines()
    (found,) = [at for at, line in enumerate(lines, 1) if text in line]
    return found


def _drawings(path: Path) -> list[tuple[dict[str, Any], str]]:
    """The two readings of the source, and where each keeps a node's notes."""
    answer = _handle_request(
        {"file": str(path), "op": "wfpy.exportWorkflowGraph", "args": {"workflow": "flow"}}
    )
    assert answer.status == "ok", answer
    document = static_graph_document(str(path), "flow", ImportError("not imported"))
    assert document is not None
    drawn = dict(document["graph"], errors=document["errors"])
    return [((answer.diagnostic or {})["graph"], "metadata"), (drawn, "meta")]


def _said(graph: dict[str, Any], notes: str, node: str = "n") -> list[tuple[str, str, int]]:
    (found,) = [n for n in graph["nodes"] if (n.get("label") or n["id"]) == node]
    return [
        (d["severity"], d["message"], d["location"]["line"])
        for d in (found.get(notes) or {}).get("diagnostics") or []
        if d["code"] in ("node_rule", "action_key", "inferred_action_without_output")
    ]


def _words(words: str, line: int, file: str = "flow.py") -> str:
    """The words of a table: `{see}` is where the line of the source is said."""
    return words.replace("{see}", f" See line {line} of {file}.")


# --- what the source shows ----------------------------------------------------

SHOWN_BY_THE_SOURCE: dict[str, tuple[str, str, str]] = {
    # a value for no port (8, 25)
    "a value and no produces": (
        _task(
            '    @action(consumes={"In": 1})\n    def go(self, x: str) -> str:\n        return x\n'
        ),
        '@action(consumes={"In": 1})',
        "N.go returns a value, and sends on no port.{see} "
        'Write what it sends, @action(consumes={"In": 1}, produces={"Out": 1}), or return nothing.',
    ),
    "a value and produces of none": (
        _task(
            '    @action(consumes={"In": 1}, produces={})\n'
            "    def go(self, x):\n        return [x]\n"
        ),
        "@action(",
        "N.go returns a value, and sends on no port.{see} "
        'Write what it sends, @action(consumes={"In": 1}, produces={"Out": 1}), or return nothing.',
    ),
    "a value of one of two bare actions": (
        _task(
            "    @action  # one\n    def go(self, x) -> str:\n        return x\n\n"
            "    @action(consumes={'In': 1})\n    def rest(self, x): pass\n"
        ),
        "@action  # one",
        "N.go returns a value, and sends on no port.{see} "
        'Write what it sends, @action(produces={"Out": 1}), or return nothing.',
    ),
    "a value of a method that says no type": (
        _task('    def action(self, x):\n        return f"{x}!"\n'),
        "def action(",
        "N.action returns a value, and sends on no port.{see} It says no return type, so wfpy "
        "takes it to send nothing. Write the type (-> int), or "
        '@action(consumes={"In": 1}, produces={"Out": 1}).',
    ),
    "a value of a node with no output": (
        _task(
            "    def action(self, x) -> str:\n        return x\n",
            IN_OUT.replace('        Out = Port[object](direction="out")\n', ""),
        ),
        "def action(",
        "N.action returns a value, and sends on no port.{see} "
        "N has no output port. Declare one in its class Ports, or return nothing.",
    ),
    # a count (12, 21)
    "it reads none of a port": (
        _task(
            '    @action(consumes={"In": 0}, produces={"Out": 1})\n    def go(self): return "x"\n'
        ),
        "@action(",
        'N.go consumes 0 of "In", and a count is a whole number from 1.{see} Write how many '
        "tokens one firing reads. An action that reads no port has consumes={}.",
    ),
    "it reads half of one": (
        _task('    @action(consumes={"In": 1.5})\n    def go(self, x): pass\n'),
        "@action(",
        'N.go consumes 1.5 of "In", and a count is a whole number from 1.{see} Write how many '
        "tokens one firing reads. An action that reads no port has consumes={}.",
    ),
    "it reads True of one": (
        _task('    @action(consumes={"In": True})\n    def go(self, x): pass\n'),
        "@action(",
        'N.go consumes True of "In", and a count is a whole number from 1.{see} Write how many '
        "tokens one firing reads. An action that reads no port has consumes={}.",
    ),
    "it reads a list of ports": (
        _task('    @action(consumes=["In"], produces={"Out": 1})\n    def go(self, x): return x\n'),
        "@action(",
        "N.go: consumes is a list, and takes a dict of ports and counts.{see} "
        'Write consumes={"Port": 1}.',
    ),
    "it sends two on a port": (
        _task(
            '    @action(consumes={"In": 1}, produces={"Out": 2})\n'
            "    def go(self, x): return [x, x]\n"
        ),
        "@action(",
        'N.go produces 2 on "Out", and a firing sends one value on a port.{see} Write 1. To send '
        "several values, send one at each firing, or send them as one list.",
    ),
    "it sends none on a port": (
        _task(
            '    @action(consumes={"In": 1}, produces={"Out": 0})\n    def go(self, x): return x\n'
        ),
        "@action(",
        'N.go produces 0 on "Out", and a firing sends one value on a port.{see} Write 1. To send '
        "several values, send one at each firing, or send them as one list.",
    ),
    # a schedule (11)
    "it starts in no state": (
        _task(
            f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
            '        initial = "redy"\n        transitions = [("ready", "go", "ready")]\n'
        ),
        "class N:",
        'N.Schedule starts in "redy", which no transition starts from.{see} N would never fire. '
        'Its transitions start from "ready": write it as initial.',
    ),
    # a viewer (16)
    "a viewer that sends": (
        _task("", decorator="@viewer"),
        "class N:",
        "N is a @viewer, and declares an output port, Out.{see} A viewer sends nothing. Write "
        'direction="in", or make N a @task.',
    ),
    # no action (18)
    "no action": (
        _task("    def go(self, x):\n        return x\n"),
        "class N:",
        "N has ports and no action, so it would never fire.{see} Write "
        '@action(consumes={"In": 1}, produces={"Out": 1}) on the method that does its work.',
    ),
    "no action, and no input": (
        _task(
            "    def go(self):\n        return 1\n",
            '    class Ports:\n        Out = Port[object](direction="out")\n\n',
        ),
        "class N:",
        "N has ports and no action, so it would never fire.{see} Write "
        '@action(consumes={}, produces={"Out": 1}), and a @guard that stops it, on the method '
        "that does its work.",
    ),
    "no action, beside values": (
        _task(
            "    _seen: set = set()\n    _to: File = File(path='x')\n    _all: list = []\n\n"
            "    @staticmethod\n    def go(x):\n        return x\n"
        ),
        "class N:",
        "N has ports and no action, so it would never fire.{see} Write "
        '@action(consumes={"In": 1}, produces={"Out": 1}) on the method that does its work.',
    ),
    "a design with no action": (
        _task("    pass\n", decorator='@streamblocks(facade="design")'),
        "class N:",
        "N has ports and no action, so it would never fire.{see} Write "
        '@action(consumes={"In": 1}, produces={"Out": 1}) on the method that does its work.',
    ),
    # a key (20)
    "it reads no port of its": (
        _task(
            '    @action(consumes={"Inn": 1}, produces={"Out": 1})\n    def go(self, x): return x\n'
        ),
        "@action(",
        'N.go consumes "Inn", which is no port of N.{see} Its input port is "In".',
    ),
    "it sends on no port of its": (
        _task(
            '    @action(consumes={"In": 1}, produces={"Outt": 1})\n    def go(self, x): return x\n'
        ),
        "@action(",
        'N.go produces "Outt", which is no port of N.{see} Its output port is "Out".',
    ),
    # an agent's port that no reply fills
    "an agent's port of a class": (
        "class Article: ...\n\n\n"
        + _task(
            "    pass\n",
            IN_OUT.replace("Out = Port[object]", "Out = Port[Article]"),
            '@agent(prompt="Write.")',
        ),
        "class N:",
        "N.Out takes Article, which no agent's reply can be.{see} A reply is text or "
        "JSON. Declare dict, and build the Article in a task.",
    ),
    # an action that would fire for ever
    "it reads no port and has no guard": (
        _task(f"    ready: bool = False\n\n{FREE}    def setup(self):\n{READY}\n{GO}"),
        "@action(consumes={})",
        "N.setup" + ENDLESS + "or a port to read." + GOES_ON,
    ),
    "it sends at each firing": (
        _task(
            '    @action(consumes={}, produces={"Out": 1})\n    def tick(self) -> int: return 1\n'
        ),
        "@action(",
        "N.tick" + ENDLESS + "or a port to read." + GOES_ON,
    ),
    "the action wfpy infers reads nothing": (
        _task("    def action(self) -> int:\n        return 1\n"),
        "def action",
        "N.action" + ENDLESS + "or a port to read." + GOES_ON,
    ),
    "no transition leaves it": (
        _task(
            f"{FREE}    def setup(self): pass\n\n    @action(consumes={{}})  # two\n"
            f"    def spin(self): self.k = 1\n\n{GO}\n    class Schedule:\n"
            '        initial = "start"\n        transitions = [\n'
            '            ("start", "setup", "run"), ("run", "go", "a"),\n'
            '            ("a", "spin", "b"), ("b", "spin", "a"),\n        ]\n'
        ),
        "# two",
        "N.spin" + ENDLESS + "a port to read, or a transition to a state without it." + GOES_ON,
    ),
    # an action that returns nothing, which is None, for a port that takes none
    "it returns nothing": (
        _task(f"    k: int = 0\n\n{ONE}    def go(self, x) -> None:\n        self.k += 1\n", TEXT),
        "@action(",
        'N.go returns None for its port "Out", which takes str.{see} Return a value of that type, '
        f"or leave the port out of produces. Declare the port str | None{TO_BE_READ}.",
    ),
    "its body is empty, and the second port takes no None": (
        _task(f"{BOTH}    def go(self, x):\n        pass\n", TEXT_TOO),
        "@action(",
        'N.go returns None for its port "Err", which takes str.{see} Return a value of that type, '
        f"or leave the port out of produces. Declare the port str | None{TO_BE_READ}.",
    ),
    "it says a type, and returns nothing": (
        _task('    def action(self, x) -> str:\n        """Not written yet."""\n', TEXT),
        "def action",
        'N.action returns None for its port "Out", which takes str.{see} Return a value of that '
        f"type, or say that it sends nothing (-> None). Declare the port str | None{TO_BE_READ}.",
    ),
    "it returns nothing, and reads no port": (
        _task(
            f"    k: int = 0\n\n{FREE_ONE}    @guard(lambda self: self.k < 3)\n"
            "    def go(self):\n        self.k += 1\n",
            TEXT,
        ),
        "@action(",
        'N.go returns None for its port "Out", which takes str.{see} Return a value of that type, '
        f"or leave the port out of produces. Declare the port str | None{TO_BE_READ}{AGAIN}.",
    ),
    "it says a type, returns nothing, and reads no port": (
        _task(
            "    k: int = 0\n\n    @guard(lambda self: self.k < 3)\n"
            "    def action(self) -> str:\n        self.k += 1\n",
            TEXT,
        ),
        "@guard(",
        'N.action returns None for its port "Out", which takes str.{see} Return a value of that '
        "type, or say that it sends nothing (-> None). "
        f"Declare the port str | None{TO_BE_READ}{AGAIN}.",
    ),
    "it returns nothing for a type too long to say": (
        _task(f"    k: int = 0\n\n{ONE}    def go(self, x):\n        self.k += 1\n", _typed(LONG)),
        "@action(",
        f'N.go returns None for its port "Out", which takes {LONG[:57]}....{{see}} Return a value '
        "of that type, or leave the port out of produces. "
        f"Add | None to the port's type{TO_BE_READ}.",
    ),
    "it returns None for a file": (
        _task(
            f"{ONE}    def go(self, x):\n        return None\n",
            IN_OUT.replace("Out = Port[object](", 'Out = Port[File(ext=".md")]('),
        ),  # fmt: skip
        "@action(",
        'N.go returns None for its port "Out", which takes File(ext=".md").{see} Return a value '
        "of that type, or leave the port out of produces. "
        f"Declare the port File | None{TO_BE_READ}.",
    ),
    "a port of no direction, named as an input": (
        _task(
            f"{ONE.replace('Out', 'Data')}    def go(self, x):\n        self.x = x\n",
            IN_OUT + "        Data = Port[list[int]]()\n\n",
        ),
        "@action(",
        'N.go returns None for its port "Data", which takes list[int].{see} Return a value of '
        "that type, or leave the port out of produces. "
        f"Declare the port list[int] | None{TO_BE_READ}.",
    ),
}


@pytest.mark.parametrize("row", SHOWN_BY_THE_SOURCE)
def test_what_the_source_shows_is_refused_and_drawn(tmp_path: Path, row: str) -> None:
    """Before anything of the workflow runs, in one line a person reads, and
    in both drawings on the node, an error in the same words."""
    body, line, words = SHOWN_BY_THE_SOURCE[row]
    path = _file(tmp_path, body)
    at = _line_of(path, line)
    refusal = _refused(path)
    assert str(refusal) == told_to_the_person(refusal) == refusal.said == _words(words, at)
    assert refusal.at == (str(path), at)
    assert not (tmp_path / "out").exists(), "refused before the run's folder is made"
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == [("error", refusal.said, at)]
        (node,) = [n for n in graph["nodes"] if (n.get("label") or n["id"]) == "n"]
        assert node[notes]["isErrored"] is True
        assert node[notes]["errorMessage"] == refusal.said
        assert [e["message"] for e in graph["errors"] if "ImportError" not in e["message"]] == [
            refusal.said
        ]


BASE = '''
@task
class Base:
    """A base may leave what its nodes need to the classes made from it."""

{base}

@task
class N(Base):
{kid}'''

RIGHT: dict[str, tuple[str, Any]] = {
    "the action is a subclass's": (
        BASE.format(base=IN_OUT, kid=f"{ONE}    def go(self, x): return x\n"),
        "x",
    ),
    "the ports are a subclass's": (
        BASE.format(base=f"{ONE}    def go(self, x): return x\n", kid=IN_OUT),
        "x",
    ),
    "the ports of an inferred action are a subclass's": (
        BASE.format(base="    def action(self, x) -> str:\n        return x\n", kid=IN_OUT),
        "x",
    ),
    "several ports by a dict": (
        _task(f'{BOTH}    def go(self, x): return {{"Out": x, "Err": 1}}\n', TWO_OUT),
        "x",
    ),  # fmt: skip
    "several ports by a tuple": (_task(f"{BOTH}    def go(self, x): return x, 1\n", TWO_OUT), "x"),
    "one value to several ports": (_task(f"{BOTH}    def go(self, x): return x\n", TWO_OUT), "x"),
    "a dict of the one port": (_task(f'{ONE}    def go(self, x): return {{"Out": x}}\n'), "x"),
    "a tuple is one value of one port": (
        _task(f"{ONE}    def go(self, x): return x, 1\n"),
        ("x", 1),
    ),  # fmt: skip
    "a false value is a value": (_task(f"{ONE}    def go(self, x): return 0\n"), 0),
    "nothing, and it sends nothing": (
        _task('    @action(consumes={"In": 1})\n    def go(self, x): self.seen = x\n'),
        None,
    ),
    "nothing, by a method that says so": (
        _task("    def action(self, x) -> None: return None\n"),
        None,
    ),  # fmt: skip
    "nothing, in a file of late annotations": (
        _task('    def action(self, x) -> "None": pass\n'),
        None,
    ),  # fmt: skip
    "nothing, and a function in it returns": (
        _task(
            '    @action(consumes={"In": 1})\n    def go(self, x):\n'
            "        def twice(): return [x, x]\n        self.seen = twice()\n"
        ),
        None,
    ),
    "nothing, by what a decorator makes of it": (
        "def quiet(fn):\n    @functools.wraps(fn)\n    def called(self, x): fn(self, x)\n"
        "    return called\n\n\n"
        + _task(
            '    @action(consumes={"In": 1})\n    @quiet\n    def go(self, x): return [x, x]\n'
        ),
        None,
    ),
    "a method under another decorator is its action": (
        _task(
            '    @functools.lru_cache\n    @action(consumes={"In": 1}, produces={"Out": 1})\n'
            "    def go(self, x): return x\n"
        ),
        "x",
    ),
    "a value of the class is its action": (
        "def made():\n    @action(consumes={'In': 1}, produces={'Out': 1})\n"
        "    def go(self, x): return x\n    return go\n\n\n" + _task("    go = made()\n"),
        "x",
    ),
    "a method named action under another decorator": (
        "def quiet(fn):\n    @functools.wraps(fn)\n    def called(self, x): fn(self, x)\n"
        "    return called\n\n\n"
        + _task("    @quiet\n    def action(self, x) -> None: return [x, x]\n"),
        None,
    ),
    "one bare action beside a value of a call": (
        "class Kept: ...\n\n\n"
        + _task(
            "    _kept: object = Kept()\n\n    @action\n"
            "    def go(self, x) -> str:\n        return x + 'y'\n"
        ),
        "xy",
    ),
    # The side a port declares is its side, whatever its name.
    "an input named as an output, inferred": (
        _task("    def action(self, x) -> str:\n        return x\n", REPORT),
        "x",
    ),
    "an input named as an output, by a bare @action": (
        _task("    @action\n    def go(self, x) -> str:\n        return x\n", REPORT),
        "x",
    ),
    "an output named as an input": (
        _task(
            "    def action(self, x) -> str:\n        return x\n",
            IN_OUT.replace("Out = Port[object](", 'Out = Port[object](name="Data", '),
        ),
        "x",
    ),
    "a state of its own, and a parameter read": (
        "@task\nclass N:\n    k: int\n    seen: int = 0\n\n"
        + IN_OUT
        + f"{ONE}    def go(self, x):\n        self.seen += self.k\n        return self.seen\n",
        3,
    ),
    # an action that reads no port, and stops
    "a guard stops it": (
        _task(
            f"    ready: bool = False\n\n{FREE}    @guard(lambda self: not self.ready)\n"
            f"    def setup(self):\n{READY}\n{GO}"
        ),
        "x",
    ),
    "its schedule leaves it": (
        _task(
            f"    ready: bool = False\n\n{FREE}    def setup(self):\n{READY}\n{GO}\n"
            '    class Schedule:\n        initial = "start"\n'
            '        transitions = [("start", "setup", "run"), ("run", "go", "run")]\n'
        ),
        "x",
    ),
    "another action, tried first, leaves its state": (
        _task(
            f"{GO}\n{FREE}    def wait(self): self.waited = True\n\n"
            '    class Schedule:\n        initial = "run"\n'
            '        transitions = [("run", "go", "end"), ("run", "wait", "run")]\n'
        ),
        "x",
    ),
    "a class made from its own gives it a guard": (
        BASE.format(
            base=f"    ready: bool = False\n\n{IN_OUT}{FREE}    def setup(self):\n{READY}\n{GO}",
            kid=f"{FREE}    @guard(lambda self: not self.ready)\n    def setup(self):\n{READY}",
        ),
        "x",
    ),
    # an action that returns a value
    "a class made from its own gives it a body": (
        BASE.format(base=f"{IN_OUT}{ONE}    def go(self, x): ...\n", kid=GO),
        "x",
    ),
    "it says None and returns a value": (
        _task(f"{ONE}    def go(self, x) -> None:\n        return x\n"),
        "x",
    ),
    "a function in it returns nothing": (
        _task(
            f"{ONE}    def go(self, x):\n        def f(): return None\n        return x or f()\n"
        ),
        "x",
    ),
}


@pytest.mark.parametrize("row", RIGHT)
def test_a_right_node_runs_and_nothing_is_said_of_it(tmp_path: Path, row: str) -> None:
    body, given = RIGHT[row]
    path = _file(tmp_path, body, FLOW.replace("N()", "N(k=3)") if "k: int" in body else FLOW)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert _ran(path)["Out"] == (None if given is None else [given])
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


NONE = f"{ONE}    def go(self, x): return None\n"
#: Actions that return None, on a port that takes it: a token whose value is
#: None, whatever way the action comes to it.
SENDS_NONE: dict[str, str] = {
    "a port that says X | None": _task(NONE, _typed("str | None")),
    "a file or None": _task(NONE, _typed("File | None")),
    "Optional": _task(NONE, _typed("typing.Optional[list[int]]")),
    "a literal None": _task(NONE, _typed("Literal['a', None]")),
    "None alone": _task(NONE, _typed("None")),
    "Any": _task(NONE, _typed("Any")),
    "object": _task(NONE),
    "a type in a text": _task(NONE, _typed('"str | None"')),
    "a name of the file that stands for such a type": (
        "Maybe = typing.Union[str, None]\n\n\n" + _task(NONE, _typed("Maybe"))
    ),
    "such a name in a text": (
        "Maybe = typing.Union[str, None]\n\n\n" + _task(NONE, _typed('"Maybe"'))
    ),
    "a name of another package's": (
        "from optional_types import Text\n\n\n" + _task(NONE, _typed("Text"))
    ),
    "it comes to its end": _task(
        f"{ONE}    def go(self, x): self.seen = x\n", _typed("str | None")
    ),
    "it comes to its end one way of two": _task(
        f"{ONE}    def go(self, x):\n        if not x: return x\n", _typed("str | None")
    ),
    "its body is empty": _task(f"{ONE}    def go(self, x): pass\n", _typed("str | None")),
    "it says it returns None": _task(
        f"{ONE}    def go(self, x) -> None:\n        return None\n", _typed("str | None")
    ),
    "an inferred action": _task(
        "    def action(self, x) -> str | None:\n        return None\n", _typed("str | None")
    ),
    "a dict with None": _task(
        f'{ONE}    def go(self, x): return {{"Out": None}}\n', _typed("str | None")
    ),
    "one None for two ports": _task(f"{BOTH}    def go(self, x): self.seen = x\n", TWO_OUT),
    "a tuple with None": _task(f"{BOTH}    def go(self, x): return None, x\n", TWO_OUT),
}


@pytest.mark.parametrize("row", SENDS_NONE)
def test_none_is_sent_where_the_port_takes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, row: str
) -> None:
    package = tmp_path / "site-packages"
    package.mkdir()
    (package / "optional_types.py").write_text(
        "from typing import Optional\n\nText = Optional[str]\n"
    )
    monkeypatch.syspath_prepend(package)
    path = _file(tmp_path, SENDS_NONE[row])
    path.write_text("import typing\n" + path.read_text(encoding="utf-8"), encoding="utf-8")
    try:
        assert _ran(path)["Out"] == [None]
    finally:
        sys.modules.pop("optional_types", None)
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


@pytest.mark.parametrize(
    "body",
    [
        f"{FREE}    def go(self):\n        raise ValueError('its own')\n",
        f"{FREE}    def go(self):\n        assert self.k, 'its own'\n        self.k = 0\n",
        f"{ONE}    def go(self, x):\n        raise ValueError('its own')\n",
        f"{ONE}    def go(self, x):\n        if x:\n            raise ValueError('its own')\n"
        "        else:\n            raise KeyError(x)\n",
        f"{ONE}    def go(self, x):\n        self.fail(x)\n\n"
        "    def fail(self, x):\n        raise ValueError('its own')\n",
    ],
    ids=["for ever, by a raise", "by an assert", "a raise", "a raise each way", "a call to fail"],
)
def test_an_action_that_ends_by_its_own_error_is_left_to_it(tmp_path: Path, body: str) -> None:
    path = _file(tmp_path, _task(f"    k: int = 1 - 1\n\n{body}"))
    with pytest.raises((ValueError, AssertionError), match="its own"):
        _ran(path)
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


#: How the code of an action is out of reach: what its class is written under.
NOT_HAD = {
    "a decorator with functools.wraps": "    @functools.wraps(fn)\n",
    "a decorator without it": "",
    "a class made by exec": None,
}


@pytest.mark.parametrize("how", NOT_HAD)
def test_an_action_whose_code_is_not_had_is_not_called_endless(tmp_path: Path, how: str) -> None:
    ends = (
        "    def go(self):\n        self.k += 1\n        if self.k > 2:\n"
        '            raise ValueError("its own")\n'
    )
    wraps = NOT_HAD[how]
    if wraps is None:
        klass = _task(f"    k: int = 0\n\n{FREE}{ends}")
        path = _file(tmp_path, f"exec({klass!r})\n")
    else:
        kept = f"def kept(fn):\n{wraps}    def held(self): fn(self)\n    return held\n\n\n"
        path = _file(tmp_path, kept + _task(f"    k: int = 0\n\n{FREE}    @kept\n{ends}"))
    with pytest.raises(ValueError, match="its own"):
        _ran(path)
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


@pytest.mark.parametrize(
    "body",
    [
        f"{GO}\n{FREE}    def spin(self): pass\n\n    class Priority:\n"
        '        rules = [["spin", "go"]]\n\n    class Schedule:\n        initial = "run"\n'
        '        transitions = [("run", "go", "end"), ("run", "spin", "run")]\n',
        f"{FREE}    def spin(self): pass\n\n    class Schedule:\n"
        '        initial = "run"\n        transitions = [(s, "spin", s) for s in ("run",)]\n',
    ],
    ids=["a Priority", "a Schedule that is worked out"],
)
def test_what_a_run_alone_knows_to_fire_for_ever_is_refused_by_it(
    tmp_path: Path, body: str
) -> None:
    path = _file(tmp_path, _task(body))
    assert _refused(path).said.startswith("N.spin would never stop firing")
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


@pytest.mark.parametrize(
    "moves, found",
    [
        ({"a": [("one", False, "a")]}, None),
        ({"a": [("one", True, "a")]}, "one"),
        ({"a": [("one", True, "end")]}, None),
        ({"a": [("one", False, "b"), ("two", True, "a")], "b": [("two", True, "a")]}, "two"),
        # Tried after one that waits for nothing, `two` never leaves the state.
        ({"a": [("one", True, "a"), ("two", False, "end")]}, "one"),
        ({"a": [("two", False, "end"), ("one", True, "a")]}, None),
        # It is never come to.
        ({"a": [("one", False, "a")], "b": [("two", True, "b")]}, None),
        ({"a": [("one", True, "b")], "b": [("two", True, "c")], "c": [("x", False, "a")]}, None),
        ({}, None),
    ],
)
def test_the_action_a_schedule_never_leaves(moves: Any, found: str | None) -> None:
    assert fires_for_ever("a", moves) == found


def test_a_base_that_nothing_is_made_of_is_refused_only_as_a_node(tmp_path: Path) -> None:
    """Of the base itself, a node with ports and no action, a run says so."""
    base = BASE.format(base=IN_OUT, kid="    pass\n").replace("class N(Base)", "class M(Base)")
    path = _file(tmp_path, base, FLOW.replace("N()", "Base()"))
    assert _refused(path).said.startswith("Base has ports and no action, so it would never fire.")


@pytest.mark.parametrize(
    "decorator", ['@tool(cmd="echo", args=["{in.In}"])', '@agent(prompt="Say.", transport="mock")']
)
def test_a_node_that_runs_no_action_is_not_held_to_one(tmp_path: Path, decorator: str) -> None:
    path = _file(tmp_path, _task("    pass\n", IN_OUT.replace("object", "str"), decorator))
    assert _ran(path)["Out"]
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


@pytest.mark.parametrize(
    "body",
    [
        "@task\nclass N:\n    pass\n",
        _task("    pass\n", decorator='@streamblocks(facade="instance", network="n.py")'),
    ],
    ids=["it has no port", "an instance of a network"],
)
def test_a_node_that_needs_no_action_joins_its_workflow(tmp_path: Path, body: str) -> None:
    flow = "\n\n@workflow\ndef flow():\n    n = N()\n"
    path = _file(tmp_path, body, flow)
    graph = _build_workflow_graph(_load_module(str(path)).flow._wfpy_workflow)
    assert list(graph.actors) == ["n"]
    for drawn, notes in _drawings(path):
        assert _said(drawn, notes) == []


def test_an_agent_s_port_of_a_typed_dict_is_right(tmp_path: Path) -> None:
    """A class that is a dict by its base is what a reply can be."""
    kind = "class Reply(TypedDict):\n    title: str\n\n\n"
    ports = IN_OUT.replace("Out = Port[object]", "Out = Port[Reply]")
    path = _file(tmp_path, kind + _task("    pass\n", ports, '@agent(prompt="Write.")'))
    path.write_text("from typing import TypedDict\n" + path.read_text())
    assert _build_workflow_graph(_load_module(str(path)).flow._wfpy_workflow).actors
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


@pytest.mark.parametrize(
    "before, port",
    [
        ("Art = dict", '"Art"'),
        ("import typing\n\n\nArt = dict", 'typing.Union["Art", bytes]'),
        ("def as_dict(cls):\n    return dict\n\n\n@as_dict\nclass Art: ...", "Art"),
        ("class Art: ...\n\n\nArt = dict", "Art"),
        ("class Art: ...\n\n\nArt, other = dict, 1", "Art"),
        ("bytes, other = dict, 1", "bytes"),
        ("", "None"),
    ],
    ids=[
        "text",
        "a part of it text",
        "decorated",
        "rebound",
        "rebound by a tuple",
        "a known name",
        "no type",
    ],
)
def test_a_drawing_leaves_an_agent_s_type_it_cannot_tell(
    tmp_path: Path, before: str, port: str
) -> None:
    """What a run knows of the class, or of a name in a text, the source does
    not show: nothing is said of the port."""
    ports = IN_OUT.replace("Out = Port[object]", f"Out = Port[{port}]")
    path = _file(tmp_path, f"{before}\n\n\n" + _task("    pass\n", ports, '@agent(prompt="W.")'))
    assert _build_workflow_graph(_load_module(str(path)).flow._wfpy_workflow).actors
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


class Article:
    def __init__(self, title: str) -> None:
        self.title = title


class Mood(enum.Enum):
    CALM = "calm"


class Level(enum.Enum):
    LOW = 1


class Both(enum.Enum):
    LOW = 1
    CALM = "calm"


class Table(collections.UserDict[str, int]):
    pass


@pytest.mark.parametrize(
    "of, instead, name",
    [
        (Article, "dict", "Article"),
        (Mood, "str", "Mood"),
        (Level, "int", "Level"),
        (Both, "str", "Both"),
        (Table, "dict", "Table"),
        (collections.Counter, "dict", "Counter"),
        (collections.deque, "list", "deque"),
        (bytes, "str", "bytes"),
        (datetime.date, "str or dict", "date"),
        (typing.Optional[Mood], "str", "Mood | None"),
        (type("N" * 5000, (), {}), "dict", "N" * 57 + "..."),
    ],
    ids=lambda given: given if isinstance(given, str) and len(given) < 20 else "",
)
def test_the_type_to_declare_for_a_reply_is_one_it_can_be(of: Any, instead: str, name: str) -> None:
    form = _port_types.read(of)
    assert not _node_rules.a_reply_can_be(form)
    assert _node_rules._no_reply_is("N.Out", form) == (
        f"N.Out takes {name}, which no agent's reply can be",
        f"A reply is text or JSON. Declare {instead}, and build the {name} in a task.",
    )


def test_a_dataclass_is_no_reply_in_a_drawing_too(tmp_path: Path) -> None:
    kind = "import dataclasses\n\n\n@dataclasses.dataclass\nclass Art:\n    title: str\n"
    ports = IN_OUT.replace("Out = Port[object]", "Out = Port[Art]")
    path = _file(tmp_path, f"{kind}\n\n" + _task("    pass\n", ports, '@agent(prompt="W.")'))
    refusal = _refused(path)
    assert refusal.said.startswith("N.Out takes Art, which no agent's reply can be.")
    for graph, notes in _drawings(path):
        assert [said for _s, said, _l in _said(graph, notes)] == [refusal.said]


def test_a_drawing_leaves_a_generation_s_port_to_its_own_refusal(tmp_path: Path) -> None:
    """`Port[Article]` is refused where a generation agent's class is made, as
    any port that is no file; it is no reply that would fill it."""
    decorator = '@agent(prompt="Draw.", transport="local", model="m", task="text-to-image")'
    ports = IN_OUT.replace("Out = Port[object]", "Out = Port[Article]")
    path = _file(tmp_path, "class Article: ...\n\n\n" + _task("    pass\n", ports, decorator))
    with pytest.raises(TypeError) as refused:
        _load_module(str(path))
    assert not isinstance(refused.value, NodeRuleBroken)
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


def test_every_fault_of_a_class_is_drawn_and_a_run_says_the_first(tmp_path: Path) -> None:
    body = _task(
        '    @action(consumes={"In": 0}, produces={"Out": 3})\n    def go(self): return 1\n'
    )
    path = _file(tmp_path, body)
    refusal = _refused(path)
    first, second = refusal.faults
    assert first.said.startswith('N.go consumes 0 of "In"')
    assert second.said.startswith('N.go produces 3 on "Out"')
    assert str(refusal) == first.said
    for graph, notes in _drawings(path):
        assert [m for _s, m, _l in _said(graph, notes)] == [first.said, second.said]


def test_a_class_of_two_nodes_is_one_error_of_the_graph(tmp_path: Path) -> None:
    body, line, words = SHOWN_BY_THE_SOURCE["it reads no port of its"]
    path = _file(tmp_path, body, FLOW + '    m = N()\n    connect("In", m.In)\n')
    words = _words(words, _line_of(path, line))
    for graph, notes in _drawings(path):
        assert [m for _s, m, _l in _said(graph, notes, "m")] == [words]
        assert len([e for e in graph["errors"] if e["message"] == words]) == 1


NOT_READ = {
    "produces by a name": _task(
        '    @action(consumes={"In": 1}, produces=SENDS)\n    def go(self, x): return x\n'
    ),
    "an initial by a name": _task(
        f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
        '        initial = START\n        transitions = [("ready", "go", "ready")]\n'
    ),
    "an action given its counts by a name": _task(
        "    @action(**RATES)\n    def go(self, x): return x\n"
    ),
    "a transition appended": _task(
        f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
        '        initial = "ready"\n        transitions = [("done", "go", "done")]\n'
        '        transitions.append(("ready", "go", "ready"))\n'
    ),
    "a transition added": _task(
        f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
        '        initial = "ready"\n        transitions = [("done", "go", "done")]\n'
        '        transitions += [("ready", "go", "ready")]\n'
    ),
    "a transition added in a for": _task(
        f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
        '        initial = "ready"\n        transitions = [("done", "go", "done")]\n'
        '        for state in ("ready",):\n            transitions.append((state, "go", state))\n'
    ),
    "a transition added from outside": (
        "class Base:\n    class Schedule:\n"
        '        initial = "ready"\n        transitions = [("done", "go", "done")]\n\n\n'
        'Base.Schedule.transitions.append(("ready", "go", "ready"))\n\n\n'
        f"@task\nclass N(Base):\n{IN_OUT}{ONE}    def go(self, x): return x\n"
    ),
    "a schedule taken away": _task(
        f"{ONE}    def go(self, x): return x\n\n    class Schedule:\n"
        '        initial = "ready"\n        transitions = [("done", "go", "done")]\n\n'
        "    Schedule = None\n"
    ),
    "an action a decorator adds": "def more(c):\n    c.go = action(consumes={'In': 1}, "
    "produces={'Out': 1})(lambda self, x: x)\n    return c\n\n\n"
    + _task("    pass\n", decorator="@task\n@more"),
}


@pytest.mark.parametrize("row", NOT_READ)
def test_a_drawing_says_nothing_of_what_it_cannot_read(tmp_path: Path, row: str) -> None:
    names = (
        'SENDS = {"Out": 1}\nSTART = "ready"\nRATES = {"consumes": {"In": 1}, "produces": SENDS}'
    )
    path = _file(tmp_path, f"{names}\n\n\n{NOT_READ[row]}")
    assert _ran(path)["Out"] == ["x"]
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


def test_a_run_draws_a_refused_node_with_the_error_on_it(tmp_path: Path) -> None:
    """`wfpy plan --format graph --best-effort` of a file that imports: the
    node stays, wired, and says what a run says."""
    body, line, words = SHOWN_BY_THE_SOURCE["it reads no port of its"]
    path = _file(tmp_path, body)
    done = _wfpy("plan", str(path), "--format", "graph", "--best-effort", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    document = json.loads(done.stdout)
    graph = dict(document["graph"], errors=document["errors"])
    at = _line_of(path, line)
    assert _said(graph, "meta") == [("error", _words(words, at), at)]
    assert [(e["message"], e["file"], e["line"]) for e in graph["errors"]] == [
        (_words(words, at), str(path), at)
    ]
    assert len(graph["edges"]) == 2


def test_a_run_draws_each_fault_of_a_class_as_one_error(tmp_path: Path) -> None:
    body = _task(
        '    @action(consumes={"Inn": 1}, produces={"Outt": 1})\n    def go(self, x): return x\n'
    )
    path = _file(tmp_path, body)
    done = _wfpy("plan", str(path), "--format", "graph", "--best-effort", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    see = f"See line {_line_of(path, '@action(')} of flow.py."
    assert [e["message"] for e in json.loads(done.stdout)["errors"]] == [
        f'N.go consumes "Inn", which is no port of N. {see} Its input port is "In".',
        f'N.go produces "Outt", which is no port of N. {see} Its output port is "Out".',
    ]


#: How a workflow comes to a node of a class that breaks a rule: the functions
#: of the module, the body, and whether a run makes the node.
COMES_TO_IT: dict[str, tuple[str, str, bool]] = {
    "by a helper": ("def make():\n    return N()\n", "n = make()", True),
    "by a helper of a helper": (
        "def one():\n    made = N()\n    return made\n\n\ndef make():\n    return one()\n",
        "n = make()",
        True,
    ),
    "given to a helper": ("def same(node):\n    return node\n", "n = same(N())", True),
    "one of two": ("def pair():\n    return N(), N()\n", "n, m = pair()", True),
    "by a method": (
        "class Kit:\n    def make(self):\n        return N()\n",
        "n = Kit().make()",
        True,
    ),
    "a helper that gives none": (
        "def make(k):\n    if k:\n        return None\n    return N()\n",
        "n = make(1)",
        False,
    ),
    "a helper that gives another": (
        "@task\nclass Right:\n    class Ports:\n        In = Port[str](direction='in')\n\n"
        "    def action(self, x) -> None: ...\n\n\n"
        "def make(k):\n    if k:\n        return Right()\n    return N()\n",
        "n = make(1)",
        False,
    ),
    "a helper that does not come to its helper": (
        "def one():\n    return N()\n\n\ndef make(k):\n    if k:\n        return None\n"
        "    return one()\n",
        "n = make(1)",
        False,
    ),
    "a helper that connects it, and gives none": (
        "def make(k):\n    if k:\n        return None\n    made = N()\n"
        "    connect(made.Out, made.In)\n    return made\n",
        "n = make(1)",
        False,
    ),
    "a helper that its decorator puts aside": (
        "def aside(function):\n    return lambda: None\n\n\n@aside\ndef make():\n    return N()\n",
        "n = make()",
        False,
    ),
    "a method that gives none": (
        "class Kit:\n    def make(self, k=1):\n        if k:\n            return None\n"
        "        return N()\n",
        "n = Kit().make()",
        False,
    ),
    "below the end of the body": ("", "return\n    n = N()", False),
    "by a helper, below the end of the body": (
        "def make():\n    return N()\n",
        "return\n    n = make()",
        False,
    ),
}


@pytest.mark.parametrize("form", COMES_TO_IT)
def test_a_drawing_says_an_error_only_of_a_node_that_every_run_makes(
    tmp_path: Path, form: str
) -> None:
    """A run refuses the class as a node of it joins the workflow: where a run
    may make none, a drawing warns in the same words, and has no error."""
    helpers, body, made = COMES_TO_IT[form]
    flow = f"\n\n@workflow(inputs={{}}, outputs={{}})\ndef flow():\n    {body}\n"
    path = _file(tmp_path, f"{_task('    pass')}\n\n\n{helpers}", flow)
    refused = None
    try:
        _build_workflow_graph(_load_module(str(path)).flow._wfpy_workflow)
    except NodeRuleBroken as error:
        refused = str(error)
    assert (refused is not None) is made
    for graph, notes in _drawings(path):
        ((severity, words, at),) = _said(graph, notes)
        assert words.startswith("N has ports and no action, so it would never fire. ")
        assert (severity, at) == ("error" if made else "warning", _line_of(path, "class N:"))
        errors = [e["message"] for e in graph.get("errors") or () if "Import" not in e["message"]]
        assert [said for said in errors if said.startswith("N has")] == [refused] * made
        assert words == refused or not made


def test_a_broken_node_and_a_construct_of_two_sources_are_each_drawn(tmp_path: Path) -> None:
    """A node its class refuses beside an `if_` that a value and a connection
    both feed (`graph.TwoSources`): a run raises the first of the two, and every
    drawing says both, each once, on its own node."""
    body = _task('    @action(consumes={"Inn": 1}, produces={"Out": 1})\n' + GO.split("\n", 1)[1])
    c = "    c = if_(True)\n    connect(n.Out, c.cond)\n"
    path = _file(tmp_path, "from wfpy import if_\n\n\n" + body, FLOW + c)
    at, given = _line_of(path, "@action("), _line_of(path, "if_(True)")
    broken = f'N.go consumes "Inn", which is no port of N. See line {at} of flow.py. '
    both = (
        "n.Out cannot go into c.cond: c already has the condition written in if_(...). "
        f"See lines {given} and {given + 1} of flow.py."
    )
    assert str(_refused(path)).startswith(broken)

    done = _wfpy("plan", str(path), "--format", "graph", "--best-effort", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    document = json.loads(done.stdout)
    run_graph = dict(document["graph"], errors=document["errors"])
    for graph, notes in [(run_graph, "meta"), *_drawings(path)]:
        said = [e["message"] for e in graph["errors"] if "not imported" not in e["message"]]
        assert [m for m in said if m.startswith(broken)] == [m for m in said if both not in m]
        assert len(said) == 2 and sum(m.startswith(both) for m in said) == 1
        by_name = {n.get("label") or n["id"]: n[notes] for n in graph["nodes"] if n.get(notes)}
        assert by_name["n"]["errorMessage"].startswith(broken)
        assert by_name["c"]["errorMessage"].startswith(both)

    # What a construct is refused for is a message to the person under `plan`
    # too, as a node's is.
    path.write_text(path.read_text(encoding="utf-8").replace('"Inn"', '"In"'), encoding="utf-8")
    done = _wfpy("plan", str(path), cwd=tmp_path)
    assert (done.returncode, done.stdout) == (1, "")
    assert done.stderr.startswith(f"Error: {both}")


def test_a_broken_node_and_a_port_used_as_a_value_are_each_drawn(tmp_path: Path) -> None:
    """A run raises the first of the two. Every drawing says both, each once,
    on the node and on the construct (`_port_value.PortIsNoValue`)."""
    body = _task('    @action(consumes={"Inn": 1}, produces={"Out": 1})\n' + GO.split("\n", 1)[1])
    rest = '    c = if_(n.Out == "PASS")\n'
    path = _file(tmp_path, "from wfpy import if_\n\n\n" + body, FLOW + rest)
    broken = f'N.go consumes "Inn", which is no port of N. See line {_line_of(path, "@action(")} '
    asked = "n.Out is a port, not the value it sends. "
    asked += f"See line {_line_of(path, 'if_(n')} of flow.py."
    assert str(_refused(path)).startswith(broken)

    done = _wfpy("plan", str(path), "--format", "graph", "--best-effort", cwd=tmp_path)
    assert done.returncode == 0, done.stderr
    document = json.loads(done.stdout)
    run_graph = dict(document["graph"], errors=document["errors"])
    for graph, notes in [(run_graph, "meta"), *_drawings(path)]:
        said = [e["message"] for e in graph["errors"] if "not imported" not in e["message"]]
        assert len(said) == 2 and sum(m.startswith(broken) for m in said) == 1, said
        assert sum(message.startswith(asked) for message in said) == 1
        by_name = {n.get("label") or n["id"]: n[notes] for n in graph["nodes"] if n.get(notes)}
        assert by_name["n"]["errorMessage"].startswith(broken)
        assert by_name["c"]["errorMessage"].startswith(asked)


# --- a firing -------------------------------------------------------------------

NO_VALUE = (
    "{see} A firing sends on every port it produces. Where there may be no value, add a @guard, "
    "or write one action for each case."
)
#: What to do of a None that a port does not take, by an action that reads a
#: port, and by one that reads none.
A_CASE = (
    "{see} Where there is nothing to send, write one action for each case, with a @guard. "
    "Declare the port "
)
NO_MORE = (
    "{see} None does not stop it: give it a guard that turns False when there is no more to send, "
    "@guard(lambda self: not self.done)"
)
FREE_BOTH = BOTH.replace('{"In": 1}', "{}")
READY_ONCE = "    @guard(lambda self: True)\n    def go(self):\n        found = None\n"

AT_A_FIRING: dict[str, tuple[str, str]] = {
    # no value for a port (7)
    "a dict with a port left out": (
        _task(f'{BOTH}    def go(self, x):\n        return {{"Out": x}}\n', TWO_OUT),
        'n.go returned no value for its port "Err".' + NO_VALUE,
    ),
    # None for a port whose type does not take it
    "None for the one port": (
        _task(f"{ONE}    def go(self, x):\n        found = None\n        return found\n", TEXT),
        f'n.go returned None for its port "Out", which takes str.{A_CASE}str | None{TO_BE_READ}.',
    ),
    "one None for two ports": (
        _task(f"{BOTH}    def go(self, x):\n        if not x: return x, x\n", TEXT_TOO),
        f'n.go returned None for its port "Err", which takes str.{A_CASE}str | None{TO_BE_READ}.',
    ),
    "a dict with None for a port": (
        _task(f'{BOTH}    def go(self, x):\n        return {{"Out": x, "Err": None}}\n', TEXT_TOO),
        f'n.go returned None for its port "Err", which takes str.{A_CASE}str | None{TO_BE_READ}.',
    ),
    "a tuple with None for a port": (
        _task(f"{BOTH}    def go(self, x):\n        return x, None\n", TEXT_TOO),
        f'n.go returned None for its port "Err", which takes str.{A_CASE}str | None{TO_BE_READ}.',
    ),
    "None for a file, by an action that reads no port": (
        _task(
            f"{FREE_ONE}{READY_ONCE}        return found\n",
            IN_OUT.replace("Out = Port[object]", "Out = Port[File]"),
        ),  # fmt: skip
        'n.go returned None for its port "Out", which takes File.'
        f"{NO_MORE}, or use @source to send one file. "
        f"Declare the port File | None{TO_BE_READ}{AGAIN}.",
    ),
    "None for two ports, by an action that reads none": (
        _task(f"{FREE_BOTH}{READY_ONCE}        return found\n", TEXT_TOO),
        'n.go returned None for its port "Err", which takes str.'
        f"{NO_MORE}. Declare the port str | None{TO_BE_READ}{AGAIN}.",
    ),
    "None for a port of no direction, named as an input": (
        _task(
            f"{ONE.replace('Out', 'Data')}    def go(self, x):\n        return vars(self).get(x)\n",
            IN_OUT + "        Data = Port[int]()\n\n",
        ),
        f'n.go returned None for its port "Data", which takes int.{A_CASE}int | None{TO_BE_READ}.',
    ),
    "a tuple too short": (
        _task(f"{BOTH}    def go(self, x):\n        return (x,)\n", TWO_OUT),
        'n.go returned 1 value for its 2 ports "Out" and "Err".{see} '
        "Return one for each, in that order, or a dict keyed by port.",
    ),
    "a list too long": (
        _task(f"{BOTH}    def go(self, x):\n        return [x, x, x]\n", TWO_OUT),
        'n.go returned 3 values for its 2 ports "Out" and "Err".{see} '
        "Return one for each, in that order, or a dict keyed by port.",
    ),
    # a value for no port (8, 20)
    "a value, by a name, and no produces": (
        _task('    @action(consumes={"In": 1})\n    def go(self, x):\n        return x\n'),
        "n.go returns a value, and sends on no port.{see} "
        'Write what it sends, @action(consumes={"In": 1}, produces={"Out": 1}), or return nothing.',
    ),
    "a key that is no port it sends on": (
        _task(f'{ONE}    def go(self, x):\n        return {{"Out": x, "Note": x}}\n'),
        'n.go returned a value for "Note", which is no port it sends on.{see} wfpy reads a '
        'returned dict as {port: value}, and this action sends on "Out". To send a dict, return '
        '{"Out": value}.',
    ),
    "many keys that are no port": (
        _task(
            f"{ONE}    def go(self, x):\n        return {{'Out': x}} | dict.fromkeys(range(3000))\n"
        ),
        "n.go returned a value for 0, 1, 2, 3, 4 and 2995 more, which are no ports it sends on."
        '{see} wfpy reads a returned dict as {port: value}, and this action sends on "Out". '
        'To send a dict, return {"Out": value}.',
    ),
    "a dict of long keys for its port": (
        _task(f"{ONE}    def go(self, x):\n        return {{'k' * 5000: x}}\n"),
        'n.go returned a dict with no value for its port "Out".{see} wfpy reads a returned dict as '
        '{port: value}, and its keys are "' + "k" * 57 + '...". To send the dict itself, return '
        '{"Out": value}.',
    ),
    "a dict for a port of dicts": (
        _task(f'{ONE}    def go(self, x):\n        return {{"title": x}}\n'),
        'n.go returned a dict with no value for its port "Out".{see} wfpy reads a returned dict as '
        '{port: value}, and its keys are "title". To send the dict itself, return {"Out": value}.',
    ),
    # a value of another type (19)
    "a text for a number": (
        _task(
            f"{ONE}    def go(self, x):\n        return x\n",
            IN_OUT.replace("Out = Port[object]", "Out = Port[int]"),
        ),  # fmt: skip
        'n.Out takes int, and was given the text "x".{see} Return a value of that type, or declare '
        "the port of the type n.go sends.",
    ),
    "a number for a file": (
        _task(
            f"{ONE}    def go(self, x):\n        return 42\n",
            IN_OUT.replace("Out = Port[object]", "Out = Port[File]"),
        ),  # fmt: skip
        "n.Out takes File, and was given 42.{see} Return a value of that type, or declare the "
        "port of the type n.go sends.",
    ),
    "a bool for a number": (
        _task(
            f"{ONE}    def go(self, x):\n        return True\n",
            IN_OUT.replace("Out = Port[object]", "Out = Port[float]"),
        ),  # fmt: skip
        "n.Out takes float, and was given True.{see} Return a value of that type, or declare the "
        "port of the type n.go sends.",
    ),
    # one that has no copy, which a port of its own type would refuse too
    "a generator for a list": (
        _task(f"{ONE}    def go(self, x):\n        return (c for c in x)\n", _typed("list")),
        "n.Out takes list, and was given a generator.{see} Send a list of its items.",
    ),
    "a generator for a number": (
        _task(f"{ONE}    def go(self, x):\n        return iter([x])\n", _typed("int")),
        "n.Out takes int, and was given a list_iterator.{see} Return a value of that type, or "
        "declare the port of the type n.go sends.",
    ),
    "a number's generator": (
        _task(f"{ONE}    def go(self, x):\n        return (c for c in x)\n", _typed("int")),
        "n.Out takes int, and was given a generator.{see} Return a value of that type.",
    ),
    "an open file for a text": (
        _task(f"{ONE}    def go(self, x):\n        return open(__file__)\n", _typed("str")),
        "n.Out takes str, and was given a TextIOWrapper.{see} "
        "Send its path (a File), or what it holds.",
    ),
    "a list that holds a generator, for a text": (
        _task(f"{ONE}    def go(self, x):\n        return [(c for c in x)]\n", _typed("str")),
        "n.Out takes str, and was given a list.{see} Return a value of that type.",
    ),
    # a parameter (15)
    "a parameter written": (
        "@task\nclass N:\n    k: int\n\n"
        + IN_OUT
        + f"{ONE}    def go(self, x):\n        self.k += 1\n        return x\n",
        "n.go changed self.k, a parameter of the node.{see} A parameter keeps the value the node "
        "is made with. Keep what changes in a field with a default: count: int = 0.",
    ),
}


@pytest.mark.parametrize("row", AT_A_FIRING)
def test_a_firing_that_breaks_a_rule_fails_and_did_not_happen(tmp_path: Path, row: str) -> None:
    body, words = AT_A_FIRING[row]
    path = _file(tmp_path, body, FLOW.replace("N()", "N(k=3)") if "k: int" in body else FLOW)
    refusal = _refused(path)
    at = _line_of(path, "@action(")
    assert str(refusal) == refusal.said == _words(words, at)
    assert refusal.at == (str(path), at)
    # Its token is given back, and the journal has no firing.
    (checkpoint,) = (tmp_path / "out").rglob("run.wf-checkpoint.json")
    queues = json.loads(checkpoint.read_text())["plan"]["queues"]
    assert [queue["id"] for queue in queues if queue["tokens"]] == ["WF.In-->n.In"], queues
    (journal,) = (tmp_path / "out").rglob("run.wf-journal.jsonl")
    assert len(journal.read_text().splitlines()) == 1, "its header alone"


OF_ITS_OWN = """

class Text:
    pass


class Page:
    pass


"""


@pytest.mark.parametrize("name", ["Text", "Page"])
@pytest.mark.parametrize(
    "port", ['Port["{}"](direction="out")', 'Port["{} | None"](direction="out")', 'Port["{}"]']
)
@pytest.mark.filterwarnings("ignore:.*direction:FutureWarning")
def test_a_name_in_a_type_written_as_text_is_the_modules(
    tmp_path: Path, name: str, port: str
) -> None:
    """A class that the module makes after the node, called as one of `typing`'s
    or not, is what a connection of the port takes it for, and a firing too."""
    ports = IN_OUT.replace('Port[object](direction="out")', port.format(name))
    body = f"{ONE}    def go(self, x):\n        return {name}() if x == 'x' else 7\n"
    path = _file(tmp_path, _task(body, ports) + OF_ITS_OWN)
    (made,) = _ran(path)["Out"]
    assert type(made).__name__ == name
    assert str(_refused(path, "y")).startswith(f"n.Out takes {name}")


AS_A_CONNECTION_READS_IT = """
import types
import typing
import typing as t
from pathlib import Path as Place
from typing import Any as Twice

from wfpy import File as Doc

Word = str
Twice = int


class Same:
    pass


class Same:
    pass


def make():
    Word = bytes

    @task
    class Inside:
        class Ports:
            A = Port["Word"](direction="out")
            B = Port[Word](direction="out")
            C = Port["str"](direction="out")

    return Inside


class Far:
    class Ports:
        Theirs = Port["Text"](direction="out")


@task
class N(Far):
    class Ports(Far.Ports):
        A = Port["Text"](direction="out")
        B = Port["list[Text]"](direction="out")
        C = Port[list["Text"]](direction="out")
        D = Port["Word"](direction="out")
        E = Port[Word](direction="out")
        F = Port["Twice"](direction="out")
        G = Port[Twice](direction="out")
        H = Port["Same"](direction="out")
        I = Port[Same](direction="out")
        J = Port["Doc"](direction="out")
        K = Port[Place](direction="out")
        L = Port[t.Optional[int]](direction="out")
        M = Port["Nowhere | None"](direction="out")
        O = Port[None](direction="out")


INSIDE = make()


class Late:
    pass


Late.X = Port["Text"](direction="out")


@task
class Built:
    Ports = Late


@task
class Spaced:
    Ports = types.SimpleNamespace(Y=Port["Text"](direction="out"), Z=Port["Text"])
"""


def test_a_firing_reads_a_type_as_a_connection_does(tmp_path: Path) -> None:
    """A text, an alias, a name bound twice, a class made in a function, a port
    put on its class once that was made, ports in what is no class."""
    from wfpy.graph import _ports_of

    path = _file(tmp_path, AS_A_CONNECTION_READS_IT + OF_ITS_OWN, "")
    module, read = _load_module(str(path)), {}
    for cls in (module.N, module.INSIDE, module.Built, module.Spaced):
        for port in _ports_of(cls._wfpy_meta):
            form = _node_rules.form_of(cls._wfpy_meta.ports[port.attr])
            assert (form.written, form.cls) == (port.type.written, port.type.cls), port.attr
            read[f"{cls.__name__}.{port.attr}"] = f"{form.kind} {form.text}"
    assert len(read) == 21
    assert read["N.Theirs"] == read["N.A"] == read["Built.X"] == "class Text"
    assert read["Spaced.Y"] == read["Spaced.Z"] == "class Text"
    assert (read["N.F"], read["N.G"]) == ("class int", "class int")
    assert read["N.M"] == "union Nowhere | None"
    assert (read["Inside.A"], read["Inside.B"]) == ("unread Word", "class bytes")


def test_a_class_named_in_a_text_is_no_none_and_no_reply(tmp_path: Path) -> None:
    """Known where the class is made, if the module has the name by then, and
    else as the node joins the workflow."""
    ports, words = _typed('"Text"'), 'N.go returns None for its port "Out", which takes Text.'
    path = _file(tmp_path, OF_ITS_OWN + _task(NONE, ports), name="none.py")
    with pytest.raises(NodeRuleBroken, match=f"^{words}"):
        _load_module(str(path))
    path = _file(tmp_path, _task(NONE, ports) + OF_ITS_OWN, name="later.py")
    assert str(_refused(path)).startswith(words)
    assert not (tmp_path / "out").exists(), "before anything runs"
    path = _file(tmp_path, _task("    pass\n", ports, '@agent(prompt="W.")') + OF_ITS_OWN)
    assert str(_refused(path)).startswith("N.Out takes Text, which no agent's reply can be")


def test_a_name_in_an_inherited_ports_type_is_of_the_module_that_writes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.syspath_prepend(str(tmp_path))
    base = "from wfpy import Port\n\n\nclass Base:\n" + IN_OUT + OF_ITS_OWN
    base = base.replace("Out = Port[object](", 'Out = Port["Text"](')
    (tmp_path / "kinds_of_text.py").write_text(base, encoding="utf-8")
    text = "kinds_of_text.Text() if x == 'x' else Text()"
    body = f"{ONE}    def go(self, x):\n        return {text}\n"
    ports = "    class Ports(kinds_of_text.Base.Ports):\n        pass\n\n"
    path = _file(tmp_path, "import kinds_of_text\n\n\n" + _task(body, ports) + OF_ITS_OWN)
    (made,) = _ran(path)["Out"]
    assert type(made).__module__ == "kinds_of_text"
    # Two classes of one name are said apart, as a refused connection says them.
    said = "n.Out takes kinds_of_text.Text, and was given a flow.Text."
    assert str(_refused(path, "y")).startswith(said)


def test_the_record_and_the_event_keep_the_whole_place(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The line a person reads has the file's name alone."""
    seen: list[dict[str, Any]] = []
    publish = RunEventStream.publish

    def kept(self: RunEventStream, event: dict[str, Any]) -> None:
        seen.append(event)
        publish(self, event)

    monkeypatch.setattr(RunEventStream, "publish", kept)
    body, _words_of_it = AT_A_FIRING["None for the one port"]
    path = _file(tmp_path, body)
    refusal = _refused(path)
    where = {"file": str(path), "line": _line_of(path, "@action(")}
    (record,) = (tmp_path / "out").rglob("run.wf-run.json")
    error = json.loads(record.read_text())["error"]
    assert (error["message"], error["location"]) == (str(refusal), where)
    (failed,) = error["firingsFailedOrStopped"]
    assert (failed["error"], failed["location"]) == (str(refusal), where)

    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("mock", int, {"Out": "x"}), {"In": "x"}, out_dir=tmp_path / "agent")
    (end,) = [event for event in seen if event.get("type") == "agent.message.end"]
    assert end["error"] == str(caught.value)
    assert end["location"] == {"file": __file__, "line": RATER}


GUARDED = """    seen: int = 0

    class Ports:
        In = Port[str](direction="in")
        Out = Port[str](direction="out")

    def look(self, x):
        self.seen += 1
        return True

    @functools.cached_property
    def slow(self):
        return True

    @action(consumes={"In": 1}, produces={"Out": 1})
    @guard(lambda self, x: ANSWER)
    def go(self, x): return x
"""

GUARDS = {
    # what it returns (14)
    "a text": (
        "'no'",
        'The guard of n.go returned the text "no", not True or False.{see} '
        'Write the test out: len(items) > 0, name != "", found is not None.',
    ),
    "None": (
        "None",
        "The guard of n.go returned None, not True or False.{see} "
        'Write the test out: len(items) > 0, name != "", found is not None.',
    ),
    "a number": (
        "1",
        "The guard of n.go returned 1, not True or False.{see} "
        'Write the test out: len(items) > 0, name != "", found is not None.',
    ),
    "a list": (
        "[x]",
        "The guard of n.go returned a list, not True or False.{see} "
        'Write the test out: len(items) > 0, name != "", found is not None.',
    ),
    "a method not called": (
        "x.isupper",
        "The guard of n.go returned the function isupper, not called, not True or False.{see} "
        'Write the test out: len(items) > 0, name != "", found is not None.',
    ),
    # what it changes (13)
    "a field": (
        "self.look(x)",
        "The guard of n.go changed self.seen, and a guard changes nothing.{see} "
        "It may be asked many times for one firing. Make the change in the action.",
    ),
    "a field that was not there": (
        "setattr(self, 'note', x) is None",
        "The guard of n.go changed self.note, and a guard changes nothing.{see} "
        "It may be asked many times for one firing. Make the change in the action.",
    ),
}


@pytest.mark.parametrize("row", GUARDS)
def test_a_guard_answers_true_or_false_and_changes_nothing(tmp_path: Path, row: str) -> None:
    answer, words = GUARDS[row]
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", answer))
    refusal = _refused(path)
    at = _line_of(path, "@guard(")
    assert str(refusal) == _words(words, at)
    assert refusal.at == (str(path), at)


@pytest.mark.parametrize(
    ("answer", "gives"),
    [("x == 'x'", ["x"]), ("x != 'x'", None), ("self.slow", ["x"]), ("not self.seen", ["x"])],
)
def test_a_guard_that_answers_is_read(tmp_path: Path, answer: str, gives: Any) -> None:
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", answer))
    assert _ran(path)["Out"] == gives


def test_a_numpy_bool_is_a_guard_s_answer(tmp_path: Path) -> None:
    """NumPy's, by the names of its classes: 1.x says `bool_`, 2.x `bool`."""

    def numpy_bool(name: str, truth: bool) -> Any:
        made = type(name, (), {"__bool__": lambda self: truth, "__module__": "numpy"})
        return made()

    for name in ("bool_", "bool"):
        for truth in (True, False):

            @task
            class N:
                class Ports:
                    In = Port[str](direction="in")
                    Out = Port[str](direction="out")

                @action(consumes={"In": 1}, produces={"Out": 1})
                @guard(lambda self, x, name=name, truth=truth: numpy_bool(name, truth))
                def go(self, x: str) -> str:
                    return x

            @workflow(inputs={"In": str}, outputs={"Out": str})
            def flow() -> None:
                n = N()
                connect("In", n.In)
                connect(n.Out, "Out")

            given = run(flow, {"In": "x"}, out_dir=tmp_path / f"{name}{truth}")
            assert given == {"Out": ["x"] if truth else None}


def test_a_guard_that_raises_fails_the_run_with_its_own_error(tmp_path: Path) -> None:
    """The program's error, not wfpy's words: the traceback is shown."""
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", "x.nope"))
    with pytest.raises(AttributeError, match="'str' object has no attribute 'nope'") as caught:
        _ran(path)
    assert told_to_the_person(caught.value) is None
    done = _wfpy("run", str(path), "-i", "In=x", "--out-dir", str(tmp_path / "o"), cwd=tmp_path)
    assert done.returncode == 1
    assert "Traceback" in done.stderr
    assert done.stderr.rstrip().endswith("AttributeError: 'str' object has no attribute 'nope'")


def test_a_guard_that_raises_leaves_its_token_and_is_asked_again(tmp_path: Path) -> None:
    """Nothing fired: the token waits, and a field the guard gave another value
    before its error has the one it had."""
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", "self.look(x) and x.no"))
    with pytest.raises(AttributeError):
        _ran(path)
    (checkpoint,) = (tmp_path / "out").rglob("run.wf-checkpoint.json")
    queues = json.loads(checkpoint.read_text())["plan"]["queues"]
    assert [queue["id"] for queue in queues if queue["tokens"]] == ["WF.In-->n.In"]
    (journal,) = (tmp_path / "out").rglob("run.wf-journal.jsonl")
    assert len(journal.read_text().splitlines()) == 1, "its header alone"

    module = _load_module(str(path))  # as it is, it is asked again, and raises again
    with pytest.raises(AttributeError):
        run(module.flow, {}, out_dir=tmp_path / "raises", resume_from=checkpoint)
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", "self.seen == 0"))
    module = _load_module(str(path))
    again = run(module.flow, {}, out_dir=tmp_path / "again", resume_from=checkpoint)
    assert again == {"Out": ["x"]}


@pytest.mark.parametrize("answer", ["self.look(x)", "self.look(x) and exit(3)"])
def test_what_a_guard_changed_is_put_back(tmp_path: Path, answer: str) -> None:
    """The node a resume restores is as it was before the guard was asked, a
    guard that ends the program too."""
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", answer))
    with pytest.raises((NodeRuleBroken, SystemExit)):
        _ran(path)
    (checkpoint,) = (tmp_path / "out").rglob("run.wf-checkpoint.json")
    path = _file(tmp_path, "@task\nclass N:\n" + GUARDED.replace("ANSWER", "self.seen == 0"))
    module = _load_module(str(path))
    again = run(module.flow, {}, out_dir=tmp_path / "again", resume_from=checkpoint)
    assert again == {"Out": ["x"]}


def test_a_field_a_guard_made_is_taken_away(tmp_path: Path) -> None:
    body = "@task\nclass N:\n" + GUARDED.replace("ANSWER", "setattr(self, 'found', x) or True")
    path = _file(tmp_path, body, FLOW + "    NODES.append(n)\n")
    path.write_text(path.read_text().replace("@task\n", "NODES = []\n\n\n@task\n", 1))
    module = _load_module(str(path))
    with pytest.raises(NodeRuleBroken, match=r"changed self\.found, and a guard changes nothing"):
        run(module.flow, {"In": "x"}, out_dir=tmp_path / "out")
    assert "found" not in vars(module.NODES[-1])


def test_a_node_of_a_nested_workflow_is_named_by_its_path(tmp_path: Path) -> None:
    body, words = AT_A_FIRING["None for the one port"]
    child = FLOW.replace("def flow", "def child")
    outer = FLOW.replace("n = N()", "c = child()").replace("n.", "c.")
    path = _file(tmp_path, body, child + outer)
    words = _words(words, _line_of(path, "@action("))
    assert str(_refused(path)) == words.replace("n.go", "c/n.go")


# --- wfpy run and the edits -------------------------------------------------------


def _wfpy(*args: str, cwd: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "PYTHONPATH": str(Path(wfpy.__file__).resolve().parents[1])}
    return subprocess.run(
        [sys.executable, "-m", "wfpy.cli", *args],
        capture_output=True,
        text=True,
        env=env,
        cwd=cwd,
        timeout=120,
    )


@pytest.mark.parametrize("table", ["a class", "a node", "a firing"])
def test_wfpy_run_ends_with_one_line_and_no_traceback(tmp_path: Path, table: str) -> None:
    body, words = {
        "a class": SHOWN_BY_THE_SOURCE["it sends two on a port"][::2],
        "a node": SHOWN_BY_THE_SOURCE["it reads no port of its"][::2],
        "a firing": AT_A_FIRING["None for the one port"],
    }[table]
    path = _file(tmp_path, body)
    words = _words(words, _line_of(path, "@action("))
    done = _wfpy("run", str(path), "-i", "In=x", "--out-dir", str(tmp_path / "o"), cwd=tmp_path)
    assert done.returncode == 1
    assert f"Error: {words}" in done.stderr.splitlines()
    assert "Traceback" not in done.stderr
    out = str(tmp_path / "v")
    loud = _wfpy("run", str(path), "-i", "In=x", "-v", "--out-dir", out, cwd=tmp_path)
    assert "Traceback" in loud.stderr and f"Error: {words}" in loud.stderr.splitlines()
    if table != "a firing":
        planned = _wfpy("plan", str(path), cwd=tmp_path)
        assert (planned.returncode, planned.stdout) == (1, "")
        assert planned.stderr.splitlines()[-1] == f"Error: {words}"


@pytest.mark.parametrize("facade", [None, "design"])
def test_a_new_task_type_runs_as_it_is_written(tmp_path: Path, facade: str | None) -> None:
    path = tmp_path / "flow.py"
    path.write_text(
        "from wfpy import connect, workflow\n\n\n"
        '@workflow(inputs={"In": object}, outputs={"Out": object})\n'
        "def flow():\n    pass\n",
        encoding="utf-8",
    )
    of_a_design = {"facade": facade} if facade else {}
    answer = _handle_request(
        {
            "file": str(path),
            "op": "wfpy.createTaskType",
            "args": {"kind": "streamblocks" if facade else "task", "name": "N", **of_a_design},
        }
    )
    assert answer.status == "ok", answer
    text = path.read_text(encoding="utf-8")
    path.write_text(text[: text.index("@workflow(")].rstrip() + "\n" + FLOW, encoding="utf-8")
    assert _ran(path)["Out"] == ["x"]


# --- an agent's reply, and a mock's values ------------------------------------------


def _of_an_agent(transport: str, port_type: Any, mock_outputs: Any = None, **ports: Any) -> Any:
    given = {"mock_outputs": mock_outputs} if mock_outputs is not None else {}

    @agent(prompt="Rate it.", transport=transport, **given)
    class Rater:
        Ports = type(
            "Ports",
            (),
            {
                "In": Port[str](direction="in"),
                "Out": Port[port_type](direction="out"),
                **{name: Port[of](direction="out") for name, of in ports.items()},
            },
        )

    @workflow(inputs={"In": str}, outputs={"Out": object})
    def flow() -> None:
        r = Rater()
        connect("In", r.In)
        connect(r.Out, "Out")

    return flow


#: The line of `Rater`, which a message about its reply says.
RATER = _of_an_agent.__code__.co_firstlineno + 4


@pytest.fixture
def replies(monkeypatch: pytest.MonkeyPatch) -> Any:
    """A model that answers with each text of a list in turn, and keeps what it
    was asked."""

    class Model:
        def __init__(self) -> None:
            self.texts: list[str] = []
            self.asked: list[str] = []

        def __call__(self, _spec: Any, payload: str, _verbose: bool, **_options: Any) -> Any:
            self.asked.append(payload)
            text = self.texts[min(len(self.asked), len(self.texts)) - 1]
            return text, [{"role": "user", "content": payload}], None, {}

    model = Model()
    monkeypatch.setattr("wfpy.runner._invoke_agent", model)
    return model


@pytest.mark.parametrize(
    ("port_type", "text", "gives"),
    [
        (int, "42", 42),
        (int, " 42\n", 42),
        (int, '{"outputs": {"Out": 42}}', 42),
        (int, '{"rating": 7}', 7),
        (float, "3", 3.0),
        (float, '{"outputs": {"Out": 3}}', 3),
        (bool, "yes", True),
        (list, '[{"a": 1}]', [{"a": 1}]),
        (list[int], '{"outputs": {"Out": [1, 2]}}', [1, 2]),
        (tuple, "[1, 2]", (1, 2)),
        (tuple[int, int], '{"outputs": {"Out": [1, 2]}}', (1, 2)),
        (dict, '{"a": 1}', {"a": 1}),
        (dict, '{"report": {"a": 1}}', {"a": 1}),
        (typing.Literal["yes", "no"], "yes\n", "yes"),
        (typing.Optional[int], "42", 42),
        (typing.Union[int, str], "42", "42"),
        (str, "42", "42"),
        (str, '{"answer": "42"}', "42"),
        (str, '{"verdict": "ok", "why": []}', '{"verdict": "ok", "why": []}'),
        (object, '{"a": 1, "b": 2}', {"a": 1, "b": 2}),
        # a type in quotes is the type it names
        ("int", "42", 42),
        ("float", "3", 3.0),
        ("bool", "yes", True),
        ("list[int]", "[1, 2]", [1, 2]),
        ("tuple[int, int]", "[1, 2]", (1, 2)),
        ("dict[str, int]", '{"Out": "{\\"a\\": 1}"}', {"a": 1}),
        ("float | None", "0.5", 0.5),
        ("typing.Optional[int]", "42", 42),
        ("typing.Literal[1, 2]", "2", 2),
        (typing.Optional["int"], "42", 42),
        (list["int"], "[1, 2]", [1, 2]),
        ("str", "42", "42"),
        # what a plain text gives, given inside JSON, and in a block of Markdown
        (int, '{"outputs": {"Out": "42"}}', 42),
        (int, '{"outputs": {"Out": 42.0}}', 42),
        (int, "```\n42\n```", 42),
        (float, '{"Out": "0.5"}', 0.5),
        (bool, '{"Out": 1}', True),
        (list, "```json\n[1, 2]\n```", [1, 2]),
        (list, "The list:\n\n```json\n[1, 2]\n```\nThat is all.", [1, 2]),
        (list, '{"Out": "[1, 2]"}', [1, 2]),
        (dict, '```json\n{"a": 1}\n```', {"a": 1}),
        (dict, '{"outputs": {"a": 1}}', {"a": 1}),
        (typing.Literal["yes", "no"], '"yes"', "yes"),
        (typing.Literal["1", "2"], '{"Out": 1}', "1"),
        # what a text's port is given of another kind is its JSON
        (str, '{"outputs": {"Out": 42}}', "42"),
        (str, '{"outputs": {"Out": {"à": [1]}}}', '{"à": [1]}'),
    ],
)
def test_a_reply_is_read_as_what_its_port_takes(
    tmp_path: Path, replies: Any, port_type: Any, text: str, gives: Any
) -> None:
    replies.texts = [text]
    result = run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path)
    assert result == {"Out": [gives]}
    assert type(result["Out"][0]) is type(gives)
    assert len(replies.asked) == 1


@pytest.mark.parametrize(
    ("quoted_type", "port_type", "text", "gives"),
    [
        ("int", int, "42", 42),
        ("bool", bool, "true", True),
        ("float | None", typing.Optional[float], "3", 3.0),
        ("list[int]", list[int], "[1, 2]", [1, 2]),
        ("tuple[int, ...]", tuple[int, ...], "[1, 2]", (1, 2)),
    ],
)
def test_a_mock_s_text_is_read_by_a_type_in_quotes(
    tmp_path: Path, quoted_type: str, port_type: Any, text: str, gives: Any
) -> None:
    """As by the same type without them; and one that is not of it is refused."""
    for at, one in enumerate((quoted_type, port_type)):
        flow = _of_an_agent("mock", one, {"Out": text})
        (sent,) = run(flow, {"In": "x"}, out_dir=tmp_path / str(at))["Out"]
        assert sent == gives and type(sent) is type(gives)
        flow = _of_an_agent("mock", one, {"Out": "many"})
        with pytest.raises(NodeRuleBroken, match="^r.Out takes .*, and mock_outputs gives it the "):
            run(flow, {"In": "x"}, out_dir=tmp_path / f"wrong{at}")


@pytest.mark.parametrize(
    ("ext", "text", "holds"),
    [
        (".json", '{"a": 1}', {"a": 1}),
        (".json", '{"a": "x"}', {"a": "x"}),
        (".json", '{"a": [1]}', [1]),
        (".json", '{"answer": "{\\"a\\": 1}"}', {"a": 1}),
        (".json", '{"Out": 5}', 5),
        (".json", '{"Out": true}', True),
        (".md", '{"Out": 5}', 5),
    ],
)
def test_a_file_holds_the_json_a_reply_gives_it(
    tmp_path: Path, replies: Any, ext: str, text: str, holds: Any
) -> None:
    @agent(prompt="Write it.", transport="http")
    class Writer:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[wfpy.File](direction="out", ext=ext)

    @workflow(inputs={"In": str}, outputs={"Out": wfpy.File})
    def flow() -> None:
        w = Writer()
        connect("In", w.In)
        connect(w.Out, "Out")

    replies.texts = [text]
    (made,) = run(flow, {"In": "x"}, out_dir=tmp_path)["Out"]
    assert json.loads(Path(str(made)).read_text()) == holds
    assert len(replies.asked) == 1


@pytest.mark.parametrize(
    ("port", "told"),
    [
        (Port[int](direction="out"), "Out (type: int). "),
        (Port[list[str]](direction="out"), "Out (type: list[str]). "),
        (Port[str](direction="out"), "Out. "),
        (Port[object](direction="out"), "Out. "),
        (Port[wfpy.File](direction="out", ext=".md"), "Out (format: md). "),
    ],
)
def test_a_model_is_told_the_type_of_a_port_that_takes_no_text(port: Any, told: str) -> None:
    class Rater:
        class Ports:
            Out = port

    ports = extract_ports(Rater)
    assert f"Declared output ports are: {told}" in _build_agent_runtime_instruction(ports)


def test_a_model_is_told_what_its_reply_was_and_asked_again(tmp_path: Path, replies: Any) -> None:
    replies.texts = ["about 42", '{"outputs": {"Out": [42]}}', '{"outputs": {"Out": 42}}']
    assert run(_of_an_agent("http", int), {"In": "x"}, out_dir=tmp_path) == {"Out": [42]}
    first, second = replies.asked[1:]
    assert 'Output port "Out" takes int, and your reply gave it the text "about 42".' in first
    assert 'Output port "Out" takes int, and your reply gave it a list.' in second
    assert '{"outputs": {"Out": 0}}' in first, "an example of the port's type"


@pytest.mark.parametrize(
    ("port_type", "text", "shown_as"),
    [
        (int, "about 42", 'int, and the agent gave it the text "about 42"'),
        (int, '{"outputs": {"Out": true}}', "int, and the agent gave it True"),
        (int, '{"outputs": {"Out": 4.2}}', "int, and the agent gave it 4.2"),
        (
            list,
            '{"outputs": {"Out": "one, two"}}',
            'list, and the agent gave it the text "one, two"',
        ),
        (list[str], '{"outputs": {"Out": {"a": 1}}}', "list[str], and the agent gave it a dict"),
    ],
)
def test_a_firing_fails_once_the_model_has_been_asked_twice_more(
    tmp_path: Path, replies: Any, port_type: Any, text: str, shown_as: str
) -> None:
    replies.texts = [text]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path)
    of = f"{shown_as.split(',')[0]}"
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        f"r.Out takes {shown_as}. See line {RATER} of test_node_rules.py. wfpy told the model so "
        f"and asked again twice. Say in the prompt to answer with {of}, or declare the port of the "
        "type the agent gives."
    )
    assert len(replies.asked) == 3


@pytest.mark.parametrize("of", ["its environment", "its connector"])
def test_a_secret_in_a_reply_is_not_shown(
    tmp_path: Path, replies: Any, monkeypatch: pytest.MonkeyPatch, of: str
) -> None:
    """In the error, nor in the turns that the run's record keeps of it."""
    transport, options = "http", {}
    if of == "its environment":
        monkeypatch.setenv("SOME_API_KEY", "sk-made-up-0123456789")
    else:
        transport, options = "acp", {"acp_connector": "house"}
        (tmp_path / "config" / "wfpy").mkdir(parents=True)
        (tmp_path / "config" / "wfpy" / "connectors.toml").write_text(
            '[connectors.house]\ncommand = "house-acp"\n'
            'env = { PLACE = "sk-made-up-0123456789" }\n'
        )
        monkeypatch.setenv("XDG_CONFIG_HOME", str(tmp_path / "config"))
    replies.texts = ["key sk-made-up-0123456789"]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent(transport, int), {"In": "x"}, out_dir=tmp_path / "out", **options)
    assert "sk-made" not in str(caught.value)
    (record,) = (tmp_path / "out").rglob("run.wf-run.json")
    (entry,) = json.loads(record.read_text())["error"]["firingsFailedOrStopped"]
    assert len(entry["turns"]) == 3 and "sk-made" not in record.read_text()


#: The ports whose type takes None: a null is a value of theirs.
TAKE_NONE = {
    "int | None": typing.Optional[int],
    "Any": typing.Any,
    "object": object,
    "no type": None,
    "File | None": typing.Optional[wfpy.File],
}


@pytest.mark.parametrize("port_type", TAKE_NONE.values(), ids=list(TAKE_NONE))
def test_a_null_is_a_token_of_a_port_whose_type_takes_none(
    tmp_path: Path, replies: Any, port_type: Any
) -> None:
    """None is a token like any value, sent as the reply gives it; a port
    that gets nothing is a port with no token on its queue."""
    replies.texts = ['{"outputs": {"Out": null, "Note": 2}}']
    flow = _of_an_agent("http", port_type, Note=int)
    assert run(flow, {"In": "x"}, out_dir=tmp_path) == {"Out": [None]}
    assert len(replies.asked) == 1


def test_a_null_for_a_port_that_takes_no_none_is_asked_again_and_fails(
    tmp_path: Path, replies: Any
) -> None:
    replies.texts = ['{"outputs": {"Out": 1, "Note": null}}']
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", int, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        f"r.Note takes int, and the agent gave it null. See line {RATER} of test_node_rules.py. "
        "wfpy told the model so and asked again twice. Say in the prompt what the port gets, "
        "or declare it int | None to send the null as a token."
    )
    assert len(replies.asked) == 3
    assert 'Output port "Note" takes int, and your reply gave it null.' in replies.asked[1]
    replies.asked.clear()
    replies.texts = ['{"outputs": {"Out": 1, "Note": null}}', '{"outputs": {"Out": 1, "Note": 2}}']
    result = run(_of_an_agent("http", int, Note=int), {"In": "x"}, out_dir=tmp_path / "again")
    assert result == {"Out": [1]} and len(replies.asked) == 2


@pytest.mark.parametrize(
    ("ports", "lacks"),
    [
        ({"Note": int}, "r.Note has no value in the agent's reply"),
        # A port nothing reads, and a File port, are filled too.
        (
            {"Note": int, "Report": wfpy.File},
            "r.Note and r.Report have no value in the agent's reply",
        ),
    ],
)
def test_a_reply_that_leaves_a_port_out_is_asked_again_and_fails(
    tmp_path: Path, replies: Any, ports: dict[str, Any], lacks: str
) -> None:
    """A firing of an agent fills every output port, whatever reads it."""
    replies.texts = ['{"outputs": {"Out": 1}}']
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", int, **ports), {"In": "x"}, out_dir=tmp_path)
    what = "the port gets" if len(ports) == 1 else "each port gets"
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        f"{lacks}. See line {RATER} of test_node_rules.py. wfpy asked the model again twice. "
        f"An agent fills every output port at each firing: say in the prompt what {what}."
    )
    assert len(replies.asked) == 3
    missing = ", ".join(ports)
    assert f"Agent response is missing declared output(s): {missing}." in replies.asked[1]
    replies.asked.clear()
    given = ", ".join(
        f'"{name}": "x"' if of is wfpy.File else f'"{name}": 2' for name, of in ports.items()
    )
    replies.texts = ['{"outputs": {"Out": 1}}', '{"outputs": {"Out": 1, ' + given + "}}"]
    result = run(_of_an_agent("http", int, **ports), {"In": "x"}, out_dir=tmp_path / "again")
    assert result == {"Out": [1]} and len(replies.asked) == 2


def test_an_empty_text_for_a_file_port_is_an_empty_file(tmp_path: Path, replies: Any) -> None:
    """Sent as any file: wfpy no longer reads an empty text as a port left out."""
    replies.texts = ['{"outputs": {"Out": "", "Note": 2}}']
    (made,) = run(_of_an_agent("http", wfpy.File, Note=int), {"In": "x"}, out_dir=tmp_path)["Out"]
    assert Path(str(made)).is_file() and Path(str(made)).read_bytes() == b""
    assert len(replies.asked) == 1


#: A check that refuses a file with "bad" in it.
BAD_IN_FILE = "import sys; sys.exit('bad' in open(sys.argv[1]).read())"


def test_the_validator_of_a_file_port_reads_the_null_the_repair_gave(
    tmp_path: Path, replies: Any
) -> None:
    """A check sends the first reply's file back, and the repair answers null
    for the "File | None" port: the null is sent as a token, and the port's
    own validator reads what is sent, never the file of the first reply."""
    check = {"cmd": sys.executable, "args": ["-c", BAD_IN_FILE, "{file}"]}

    @agent(prompt="Write it.", transport="http", output_validators=[check])
    class Writer:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[int](direction="out")
            Doc = Port[typing.Optional[wfpy.File]](
                direction="out", ext=".json", validate=["json.parse"]
            )

    @workflow(inputs={"In": str}, outputs={"Out": object, "Doc": object})
    def flow() -> None:
        w = Writer()
        connect("In", w.In)
        connect(w.Out, "Out")
        connect(w.Doc, "Doc")

    replies.texts = [
        '{"outputs": {"Out": 1, "Doc": "{bad"}}',
        '{"outputs": {"Out": 2, "Doc": null}}',
    ]
    assert run(flow, {"In": "x"}, out_dir=tmp_path) == {"Out": [2], "Doc": [None]}
    assert len(replies.asked) == 2


#: Replies whose ports' examples are numbers or truth values: no placeholder,
#: so each is a reply of its own, a model's zeros too.
NO_PLACEHOLDER = {
    "two int ports, zeros": (int, int, '{"outputs": {"Out": 0, "Note": 0}}', 0),
    "a float and an int": (float, int, '{"outputs": {"Out": 0.0, "Note": 0}}', 0.0),
    "two truths": (bool, bool, '{"outputs": {"Out": true, "Note": true}}', True),
}


@pytest.mark.parametrize("row", NO_PLACEHOLDER.values(), ids=list(NO_PLACEHOLDER))
def test_a_reply_of_numbers_is_never_the_example(
    tmp_path: Path, replies: Any, row: tuple[Any, Any, str, Any]
) -> None:
    out, note, text, gives = row
    replies.texts = [text]
    result = run(_of_an_agent("http", out, Note=note), {"In": "x"}, out_dir=tmp_path)
    assert result == {"Out": [gives]}
    assert len(replies.asked) == 1


@pytest.mark.parametrize(("out", "gives"), [(int, 0), (float, 0.0)], ids=["int", "float"])
def test_a_mock_of_number_ports_is_never_the_example(tmp_path: Path, out: Any, gives: Any) -> None:
    """A mock gives 0 to a port of numbers, as the example does."""
    result = run(_of_an_agent("mock", out, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert result == {"Out": [gives]}


def test_a_reply_that_gives_back_the_example_is_asked_again_and_fails(
    tmp_path: Path, replies: Any
) -> None:
    echo = '{"outputs": {"Out": "<replace with real value>", "Note": 0}}'
    replies.texts = [echo]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", str, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        "r's reply gives back the example wfpy showed, not values of its own. "
        f"See line {RATER} of test_node_rules.py. wfpy asked the model again twice. "
        "Say in the prompt what each output port gets."
    )
    assert len(replies.asked) == 3
    assert "Your reply gave back the example of the request" in replies.asked[1]
    replies.asked.clear()
    replies.texts = [echo, '{"outputs": {"Out": "done", "Note": 0}}']
    result = run(_of_an_agent("http", str, Note=int), {"In": "x"}, out_dir=tmp_path / "again")
    assert result == {"Out": ["done"]} and len(replies.asked) == 2


def test_the_example_of_a_tuple_port_is_known_in_json_s_words(tmp_path: Path, replies: Any) -> None:
    """The prompt shows a tuple port's example as a JSON list, as a reply
    gives it back."""
    replies.texts = [
        '{"outputs": {"Out": ["replace_with_real_output"], "Note": 0}}',
        '{"outputs": {"Out": ["done"], "Note": 0}}',
    ]
    result = run(_of_an_agent("http", tuple, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert result == {"Out": [("done",)]} and len(replies.asked) == 2


#: The types of one port whose reply, when it does not parse, is taken whole.
TAKES_TEXT = {
    "str": str,
    "str | None": typing.Optional[str],
    "Any": typing.Any,
    "File": wfpy.File,
}


@pytest.mark.parametrize("port_type", TAKES_TEXT.values(), ids=list(TAKES_TEXT))
@pytest.mark.parametrize("text", ['{"outputs": {}}', '{"contextPatch": {"seen": 1}}'])
def test_a_reply_that_leaves_the_one_port_out_is_not_its_value(
    tmp_path: Path, replies: Any, port_type: Any, text: str
) -> None:
    """An agent of one port that takes a text is held to it too: the wrapper
    with the port left out is asked again, never sent as its own text."""
    replies.texts = [text]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path)
    assert str(caught.value).startswith(
        f"r.Out has no value in the agent's reply. See line {RATER} of test_node_rules.py. "
    )
    assert len(replies.asked) == 3
    replies.asked.clear()
    replies.texts = ["plain words"]
    (given,) = run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path / "plain")["Out"]
    assert (Path(str(given)).read_text() if port_type is wfpy.File else given) == "plain words"


@pytest.mark.parametrize(
    ("port_type", "gives"),
    [(typing.Optional[str], None), (typing.Any, None), (typing.Optional[wfpy.File], None)],
    ids=["str | None", "Any", "File | None"],
)
def test_a_bare_null_is_none_on_the_one_port(
    tmp_path: Path, replies: Any, port_type: Any, gives: Any
) -> None:
    """A null is None, a token where the port takes it: never the text "null"."""
    replies.texts = ["null"]
    assert run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path) == {"Out": [gives]}
    assert len(replies.asked) == 1


def test_a_bare_null_on_a_port_of_texts_is_asked_again_and_fails(
    tmp_path: Path, replies: Any
) -> None:
    replies.texts = ["null"]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", str), {"In": "x"}, out_dir=tmp_path)
    assert str(caught.value).startswith(
        f"r.Out takes str, and the agent gave it null. See line {RATER} of test_node_rules.py. "
    )
    assert len(replies.asked) == 3


@pytest.mark.parametrize(
    "text",
    ["{}", '{"outputs": null}', "plain words", "", '{"contextPatch": {"seen": 1}}'],
    ids=["an empty object", "no outputs", "plain words", "nothing", "a context patch"],
)
def test_a_reply_that_names_no_port_is_asked_again_and_fails(
    tmp_path: Path, replies: Any, text: str
) -> None:
    """A reply that names no port leaves every port out: the firing fails,
    naming the agent and its ports."""
    replies.texts = [text]
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", int, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        f"r.Out and r.Note have no value in the agent's reply. See line {RATER} of "
        "test_node_rules.py. wfpy asked the model again twice. An agent fills every output "
        "port at each firing: say in the prompt what each port gets."
    )
    assert len(replies.asked) == 3


def test_a_reply_that_names_a_port_the_agent_has_not_is_asked_again_and_fails(
    tmp_path: Path, replies: Any
) -> None:
    replies.texts = ['{"outputs": {"Out": 1, "Note": 2, "Other": 3}}']
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", int, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert caught.value.at == (__file__, RATER)
    assert str(caught.value) == (
        f'r\'s reply gives "Other", which is not one of its output ports. See line {RATER} of '
        'test_node_rules.py. wfpy asked the model again twice. Its output ports are "Out" and '
        '"Note": name them in the prompt.'
    )
    assert len(replies.asked) == 3
    assert "Agent returned undeclared output 'Other'." in replies.asked[1]


@pytest.mark.parametrize("name", ["kernel.cpp", "Optimized.cpp"])
def test_an_empty_text_for_a_source_port_is_no_other_file_of_the_run(
    tmp_path: Path, replies: Any, name: str
) -> None:
    """An empty text is an empty file where the run's folder holds a source
    of the port's kind too: a kernel of an earlier firing is not the value."""

    @task
    class Earlier:
        class Ports:
            In = Port[str](direction="in")
            Out = Port[str](direction="out")

        @action(consumes={"In": 1}, produces={"Out": 1})
        def go(self, x: str) -> str:
            work = Path(wfpy.run_out_dir()) / "work"
            work.mkdir(exist_ok=True)
            (work / name).write_text("int main() { return 0; }\n" + "// " + "x" * 100 + "\n")
            return x

    @agent(prompt="Optimize it.", transport="http")
    class Optimizer:
        class Ports:
            In = Port[str](direction="in")
            Proposal = Port[str](direction="out")
            Optimized = Port[wfpy.File](direction="out", ext=".cpp")

    @workflow(inputs={"In": str}, outputs={"Optimized": wfpy.File})
    def flow() -> None:
        e = Earlier()
        o = Optimizer()
        connect("In", e.In)
        connect(e.Out, o.In)
        connect(o.Optimized, "Optimized")

    replies.texts = ['{"outputs": {"Proposal": "no safe candidate", "Optimized": ""}}']
    (made,) = run(flow, {"In": "x"}, out_dir=tmp_path)["Optimized"]
    assert Path(str(made)).read_bytes() == b""


@pytest.mark.parametrize(
    ("report", "asks"),
    [("", 1), ("x" * 120, 1), ("ok", 1 + 6)],
    ids=["empty", "long", "short"],
)
def test_the_opencode_loop_asks_for_no_file_the_reply_left_empty(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, report: str, asks: int
) -> None:
    """An empty text is an empty file the model meant: the loop of
    `opencode-cli` asks again, in its session, for a short file alone."""
    asked: list[str] = []

    def model(_spec: Any, payload: str, _verbose: bool, **_options: Any) -> Any:
        asked.append(payload)
        text = json.dumps({"outputs": {"Out": "a", "Report": report}})
        return text, [{"role": "user", "content": payload}], None, {"opencodeSessionID": "s1"}

    monkeypatch.setattr("wfpy.runner._invoke_agent", model)
    flow = _of_an_agent("opencode-cli", str, Report=wfpy.File)
    assert run(flow, {"In": "x"}, out_dir=tmp_path) == {"Out": ["a"]}
    assert len(asked) == asks


@pytest.mark.parametrize("port_type", TAKES_TEXT.values(), ids=list(TAKES_TEXT))
def test_a_wrapper_that_names_a_port_the_agent_has_not_is_no_text_of_its_one_port(
    tmp_path: Path, replies: Any, port_type: Any
) -> None:
    """The wrapper's own text is no value of the port: a reply that names
    a port the agent has not is asked again, as for several ports."""
    replies.texts = ['{"outputs": {"Out": "a", "Z": "b"}}']
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path)
    assert str(caught.value).startswith(
        f"r's reply gives \"Z\", which is not one of its output ports. See line {RATER} of "
    )
    assert len(replies.asked) == 3
    # A document of the port's own that names none of its ports is its text, as on main.
    replies.asked.clear()
    replies.texts = ['{"outputs": {"a": 1, "b": 2}}']
    (given,) = run(_of_an_agent("http", port_type), {"In": "x"}, out_dir=tmp_path / "text")["Out"]
    text = Path(str(given)).read_text() if port_type is wfpy.File else given
    assert text == replies.texts[0] and len(replies.asked) == 1


def test_a_firing_that_fills_a_port_with_nothing_fails_after_the_reply(
    tmp_path: Path, replies: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The last look before the tokens go: whatever the transport, a port
    with no value fails the firing (only a fault of wfpy's can reach it)."""
    import wfpy.runner as runner_module

    made = runner_module._materialize_agent_file_outputs

    def losing(*args: Any, **kwargs: Any) -> dict[str, Any]:
        return {k: v for k, v in made(*args, **kwargs).items() if k != "Note"}

    monkeypatch.setattr(runner_module, "_materialize_agent_file_outputs", losing)
    replies.texts = ['{"outputs": {"Out": 1, "Note": 2}}']
    with pytest.raises(NodeRuleBroken, match="^r.Note has no value in the agent's reply. See "):
        run(_of_an_agent("http", int, Note=int), {"In": "x"}, out_dir=tmp_path)
    assert len(replies.asked) == 1


def test_a_mock_s_none_is_a_token_of_a_port_that_takes_it(tmp_path: Path) -> None:
    flow = _of_an_agent("mock", typing.Optional[int], {"Out": None})
    assert run(flow, {"In": "x"}, out_dir=tmp_path) == {"Out": [None]}
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("mock", int, {"Out": None}), {"In": "x"}, out_dir=tmp_path / "int")
    assert str(caught.value) == (
        f"r.Out takes int, and mock_outputs gives it None. See line {RATER} of "
        'test_node_rules.py. Write a value the port takes, mock_outputs={"Out": ...}, or '
        "declare it int | None to send None as a token."
    )


def test_a_model_is_told_to_give_every_port() -> None:
    class Rater:
        class Ports:
            Out = Port[int](direction="out")
            Note = Port[typing.Optional[str]](direction="out")
            Count = Port[typing.Optional[int]](direction="out")
            Report = Port[wfpy.File](direction="out", ext=".md")

    told = _build_agent_runtime_instruction(extract_ports(Rater))
    assert "Give every declared output port a value in every reply" in told
    assert "empty string" not in told and "does not emit" not in told
    assert (
        "Declared output ports are: Out (type: int), Note (null allowed), "
        "Count (type: int | None; null allowed), Report (format: md). "
    ) in told


def test_a_mock_s_value_is_held_to_its_port_at_once(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    wrong = _of_an_agent("mock", int, {"Out": "many"})
    with pytest.raises(NodeRuleBroken) as caught:
        run(wrong, {"In": "x"}, out_dir=tmp_path)
    assert str(caught.value) == (
        'r.Out takes int, and mock_outputs gives it the text "many". '
        f"See line {RATER} of test_node_rules.py. "
        'Write a value the port takes: mock_outputs={"Out": ...}.'
    )
    assert "re-prompting" not in capsys.readouterr().out, "a mock would say the same again"


def test_a_mock_may_give_a_value_of_a_class_of_the_workflow(tmp_path: Path) -> None:
    given = Article("Tokens")
    result = run(_of_an_agent("mock", Article, {"Out": given}), {"In": "x"}, out_dir=tmp_path)
    (article,) = result["Out"]
    assert isinstance(article, Article) and article.title == "Tokens"
    assert article is not given, "of its own to each firing"
    with pytest.raises(NodeRuleBroken) as caught:
        run(_of_an_agent("mock", Article), {"In": "x"}, out_dir=tmp_path)
    assert str(caught.value) == (
        f"r.Out takes Article, and the mock has none to give. See line {RATER} of "
        "test_node_rules.py. wfpy makes up a number, a text, a list or a dict, and no Article. "
        'Write one in mock_outputs={"Out": ...}.'
    )


@pytest.mark.parametrize(
    ("port_type", "value"),
    [
        (list[int], []),
        (tuple[int, int], ()),
        (typing.Optional[int], 0),
        (typing.Optional[bool], False),
        (typing.Literal["yes", "no"], "yes"),
        (typing.Union[int, str], "mock:Out"),
        (dict[str, int], {}),
        (set, set()),
        (object, "mock:Out"),
    ],
)
def test_a_mock_makes_up_a_value_its_port_takes(tmp_path: Path, port_type: Any, value: Any) -> None:
    @agent(prompt="p", transport="mock")
    class A:
        Ports = type("Ports", (), {"Out": Port[port_type](direction="out")})

    meta = A._wfpy_meta
    made = build_mock_outputs(meta.agent_spec, meta.output_ports)["Out"]
    assert (type(made), made) == (type(value), value)
    assert run(_of_an_agent("mock", port_type), {"In": "x"}, out_dir=tmp_path) == {"Out": [value]}


# --- what an agent never runs -----------------------------------------------------

AGENT = '@agent(prompt="Say it.", transport="mock")'
REPLY = "An agent's firing is its model's reply, which fills every output port."
TO_A_TASK = "do that work in a @task before or after the agent."
ONE_ACTION = """    @action(consumes={"In": 1}, produces={"Out": 1})
    def go(self, x):
        return x
"""

#: An ``@agent`` class that writes what no firing of an agent runs: the body,
#: the text of the line said, and the words.
AN_AGENT_RUNS_NO: dict[str, tuple[str, str, str]] = {
    "an action": (
        _task(ONE_ACTION, decorator=AGENT),
        '@action(consumes={"In": 1}',
        f"N.go is an @action, and an agent runs no action.{{see}} {REPLY} Take out @action, "
        f"and {TO_A_TASK}",
    ),
    "an action under its guard": (
        _task("    @guard(lambda self: True)\n" + ONE_ACTION, decorator=AGENT),
        "@guard(lambda self: True)",
        f"N.go is an @action, and an agent runs no action.{{see}} {REPLY} Take out @action, "
        f"and {TO_A_TASK}",
    ),
    "a guard": (
        _task("    @guard(lambda self: True)\n    def ready(self):\n        pass\n", IN_OUT, AGENT),
        "@guard(lambda self: True)",
        "N.ready has a @guard, and an agent asks no guard.{see} An agent fires on every token "
        "it is sent. Take out the @guard, or put it on a @task before the agent.",
    ),
    # A task takes a static or a class method under wfpy's mark, in either
    # order, as its action or guard: the run refuses it, and so do the
    # drawings.
    "an action over a static method": (
        _task(
            ONE_ACTION.replace("    def go(self, x):", "    @staticmethod\n    def go(x):"),
            decorator=AGENT,
        ),
        '@action(consumes={"In": 1}',
        f"N.go is an @action, and an agent runs no action.{{see}} {REPLY} Take out @action, "
        f"and {TO_A_TASK}",
    ),
    "a guard under a class method": (
        _task(
            "    @classmethod\n    @guard(lambda cls: True)\n    def ready(cls):\n        pass\n",
            IN_OUT,
            AGENT,
        ),
        "@classmethod",
        "N.ready has a @guard, and an agent asks no guard.{see} An agent fires on every token "
        "it is sent. Take out the @guard, or put it on a @task before the agent.",
    ),
    "a method named action": (
        _task("    def action(self, x):\n        return x\n", decorator=AGENT),
        "def action(self, x):",
        f"N.action is an action by its name, and an agent runs no action.{{see}} {REPLY} "
        f"Rename the method, or {TO_A_TASK}",
    ),
    "a schedule": (
        _task(
            '    class Schedule:\n        initial = "a"\n        transitions = []\n', IN_OUT, AGENT
        ),
        "class Schedule:",
        f"N.Schedule orders actions, and an agent has none.{{see}} {REPLY} Take out the "
        "Schedule; a @task beside the agent can hold states.",
    ),
    "a priority": (
        _task("    class Priority:\n        order = []\n", decorator=AGENT),
        "class Priority:",
        f"N.Priority orders actions, and an agent has none.{{see}} {REPLY} Take out the "
        "Priority, and put the actions it orders in a @task before or after the agent.",
    ),
    "a base's action": (
        f"class Base:\n{ONE_ACTION}\n\n{AGENT}\nclass N(Base):\n{IN_OUT}",
        '@action(consumes={"In": 1}',
        f"N.go is an @action of its base Base, and an agent runs no action.{{see}} {REPLY} "
        "Make N from a class that holds only the Ports, not from Base.",
    ),
    "a base's schedule": (
        'class Base:\n    class Schedule:\n        initial = "a"\n        transitions = []\n\n\n'
        f"{AGENT}\nclass N(Base):\n{IN_OUT}",
        "class Schedule:",
        f"N.Schedule of its base Base orders actions, and an agent has none.{{see}} "
        f"{REPLY} Make N from a class that holds only the Ports, not from Base.",
    ),
}


@pytest.mark.parametrize("row", AN_AGENT_RUNS_NO)
def test_what_an_agent_never_runs_is_refused_drawn_and_checked(tmp_path: Path, row: str) -> None:
    """Where the class is made, in one line; on the node, in both drawings;
    and by the check of an edit, as the decorator says it."""
    from wfpy._agent_source import check_agent_class as checked_as_edited

    body, line, words = AN_AGENT_RUNS_NO[row]
    path = _file(tmp_path, body)
    at = _line_of(path, line)
    refusal = _refused(path)
    assert str(refusal) == told_to_the_person(refusal) == refusal.said == _words(words, at)
    assert refusal.at == (str(path), at)
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == [("error", refusal.said, at)]
    text = path.read_text(encoding="utf-8")
    tree = ast.parse(text)
    (node,) = [n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "N"]
    verdict = checked_as_edited(text, tree, node, str(path))
    assert verdict is not None
    if row.startswith("a base's"):
        # A base with a method or a class is not made by the check: no claim.
        assert verdict.refusal is None and verdict.unchecked
    else:
        assert (verdict.refusal, verdict.exception) == (refusal.said, "NodeRuleBroken")


def test_an_agent_may_have_methods_that_are_no_action(tmp_path: Path) -> None:
    """A helper of its own, a static method, a nested class: nothing is said."""
    body = _task(
        "    def helper(self):\n        return 1\n\n"
        "    @staticmethod\n    def tidy(x):\n        return x\n\n"
        "    class Notes:\n        kept = 1\n",
        decorator=AGENT,
    )
    path = _file(tmp_path, body)
    assert _ran(path)["Out"] == ["mock:Out"]
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


def test_a_property_named_action_is_no_action(tmp_path: Path) -> None:
    """A task runs no property as its action: a run takes the class, and a
    drawing says nothing a run does not say."""
    body = _task("    @property\n    def action(self):\n        return 1\n", decorator=AGENT)
    path = _file(tmp_path, body)
    assert _ran(path)["Out"] == ["mock:Out"]
    for graph, notes in _drawings(path):
        assert _said(graph, notes) == []


def test_an_action_put_on_the_class_after_it_is_made_is_refused_as_it_joins_a_graph(
    tmp_path: Path,
) -> None:
    after = (
        "\n\ndef go(self, x):\n    return x\n\n\n"
        'N.go = action(consumes={"In": 1}, produces={"Out": 1})(go)\n'
    )
    path = _file(tmp_path, _task("", decorator=AGENT) + after)
    refusal = _refused(path)
    words = f"N.go is an @action, and an agent runs no action.{{see}} {REPLY} Take out @action, "
    assert refusal.said == _words(words + f"and {TO_A_TASK}", _line_of(path, "def go(self, x):"))


def test_what_an_agent_never_runs_is_said_whole(tmp_path: Path) -> None:
    """Each fault of the class, in the order of its members, in both drawings."""
    body = _task(ONE_ACTION + '\n    class Schedule:\n        initial = "a"\n', decorator=AGENT)
    path = _file(tmp_path, body)
    refusal = _refused(path)
    assert [f.said.split(".")[1] for f in refusal.faults] == [
        "go is an @action, and an agent runs no action",
        "Schedule orders actions, and an agent has none",
    ]
    for graph, notes in _drawings(path):
        assert [said for _severity, said, _line in _said(graph, notes)] == [
            f.said for f in refusal.faults
        ]


# --- the words ------------------------------------------------------------------


def test_a_value_is_shown_short() -> None:
    assert shown("a" * 60) == f'the text "{"a" * 37}..."'
    assert shown(None) == "None"
    assert shown([1] * 1000) == "a list"
    assert shown({}) == "a dict"
    assert shown(int) == "the class int"
    assert shown(Article("x")) == "an Article"
    assert shown(wfpy.File("a.md")) == 'the File "a.md"'
    assert shown(Path("/" + "a" * 5000 + "/b.md")) == "a PosixPath"
    assert shown(wfpy.File("/" + "a" * 5000 + "/b.md")) == f'the File "...{"a" * 52}/b.md"'
    assert shown(len) == "the function len, not called"
    assert shown(Article("x").__init__) == "the function __init__, not called"

    class Named:
        """What can be called, and is no function."""

        __name__ = None

        def __call__(self) -> None: ...

    assert shown(Named()) == "a Named"
    assert shown(functools.partial(len)) == "a partial"
    assert len(shown(10**5000)) <= 40
    assert len(shown(type("N" * 5000, (), {})())) <= 70


def test_a_long_list_says_how_many_more() -> None:
    assert [listed(range(n)) for n in (0, 1, 2)] == ["", "0", "0 and 1"]
    assert listed(range(6)) == "0, 1, 2, 3, 4 and 5"
    assert listed(range(3000)) == "0, 1, 2, 3, 4 and 2995 more"
    assert listed("abc", "or", quoted) == '"a", "b" or "c"'
    assert _node_rules._rates("abcdef") == '{"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, "f": 1}'
    assert _node_rules._rates("abcdefg") == '{"a": 1, "b": 1, "c": 1, "d": 1, "e": 1, ...}'


def test_a_place_is_said_as_far_as_it_is_known() -> None:
    assert see((3,), "/a/flow.py") == " See line 3 of flow.py."
    assert see((3, 9), "/a/flow.py") == " See lines 3 and 9 of flow.py."
    assert see((3, 3, None), "/a/flow.py") == " See line 3 of flow.py."
    assert see((3,), None) == " See line 3."
    assert see((None,), "/a/flow.py") == ""


def test_a_name_is_quoted_as_a_workflow_is_mostly_written() -> None:
    assert quoted("Out") == '"Out"'
    for text in ("it's", 'a "b"', "both ' and \"", "two\nlines\x1b", "back\\slash"):
        assert quoted(text)[0] == quoted(text)[-1] == '"'
        assert ast.literal_eval(quoted(text)) == text and quoted(text).isprintable()
    assert quoted(3) == "3"


@pytest.mark.parametrize(
    "body, nothing",
    [
        ("self.x = 1", True),
        ("if x:\n    return None", True),
        ("return", True),
        ("if x:\n    raise ValueError(x)\nself.x = 1", True),
        ("def inner():\n    return 1\nself.x = inner", True),
        ("return x", False),
        ("if x:\n    return None\nreturn x", False),
        ("yield x", False),  # it returns the generator
        ("raise NotImplementedError", False),
        ("with x:\n    raise ValueError(x)", False),
        ("sys.exit(1)", False),
        ("if x:\n    raise ValueError(x)\nelse:\n    os.abort()", False),
        ("while True:\n    x()", False),  # not read
        ("try:\n    x()\nfinally:\n    y()", False),
    ],
)
def test_a_body_that_returns_nothing_is_read_from_its_source(body: str, nothing: bool) -> None:
    (action,) = ast.parse("def go(self, x):\n" + textwrap.indent(body, "    ")).body
    assert _node_rules.returns_no_value(action) is nothing


def test_an_action_that_returns_nothing_is_refused_where_its_class_is_made() -> None:
    """Before a workflow has a node of it: what the action does is written."""
    with pytest.raises(NodeRuleBroken) as caught:

        @task
        class N:
            class Ports:
                Out = Port[int](direction="out")

            @action(consumes={}, produces={"Out": 1})
            @guard(lambda self: True)
            def go(self):
                self.done = True

    assert str(caught.value).startswith(
        'N.go returns None for its port "Out", which takes int. See line '
    )


def test_no_return_type_is_none_or_says_none() -> None:
    import inspect

    for annotation in (inspect.Parameter.empty, None, type(None), "None", "'None'", " None "):
        assert says_nothing(annotation)
    for annotation in (int, "int", "int | None", typing.Optional[int], typing.Any):
        assert not says_nothing(annotation)


@pytest.mark.parametrize(
    "words",
    [words for *_rest, words in SHOWN_BY_THE_SOURCE.values()]
    + [words for _body, words in AT_A_FIRING.values()]
    + [words for _answer, words in GUARDS.values()]
    + [words for *_rest, words in AN_AGENT_RUNS_NO.values()],
)
def test_the_point_of_an_error_is_in_an_editor_s_one_line(words: str) -> None:
    """The node, and what is wrong with it, before the first 65 characters end;
    the place after what is wrong; and what to do, in two sentences at most."""
    wrong, do = words.split(".{see} ")
    assert ". " not in wrong
    assert do.endswith(".") and do.count(". ") <= 1
    head = words[:65]
    assert head.startswith(("N", "n.", "The guard of n.go "))
    assert any(
        point in head
        for point in (
            "sends on no port", "a count is", "a firing sends", "starts in", "a @viewer, and",
            "no action", "which is no port of", "no agent's reply", "returned", "was given",
            "changed", "takes", "would never stop firing", "returns None for its port",
            "an agent asks no guard", "an agent has none",
        )
    )  # fmt: skip


# --- what stays a warning ----------------------------------------------------------

NOT_ANNOTATED = {
    "a method named action": "    def action(self, x):\n        self.seen = x\n",
    "a bare @action": "    @action\n    def go(self, x):\n        self.seen = x\n",
}


@pytest.mark.parametrize("row", NOT_ANNOTATED)
def test_an_action_that_says_no_return_type_is_warned_of(tmp_path: Path, row: str) -> None:
    """Whether it returns a value only a firing tells: until one does, no rule
    is broken, and its output port is never written."""
    path = _file(tmp_path, _task(NOT_ANNOTATED[row]))
    with pytest.warns(UserWarning) as caught:
        module = _load_module(str(path))
    (warned,) = [w for w in caught if "says no return type" in str(w.message)]
    line = _line_of(path, NOT_ANNOTATED[row].splitlines()[0])
    assert (warned.filename, warned.lineno) == (str(path), line)
    assert run(module.flow, {"In": "x"}, out_dir=tmp_path / "out") == {"Out": None}
    graph, notes = _drawings(path)[0]
    assert _said(graph, notes) == [("warning", str(warned.message), line)]


def test_a_method_a_source_or_a_viewer_never_calls_is_warned_of(tmp_path: Path) -> None:
    path = tmp_path / "flow.py"
    path.write_text(
        HEAD
        + "@source\nclass Frames:\n    path: File\n\n    class Ports:\n"
        + '        Out = Port[File](direction="out")\n\n'
        + "    def action(self):\n        return File('other.yuv')\n\n\n"
        + "@viewer\nclass Show:\n    class Ports:\n"
        + '        In = Port[File](direction="in", ext=".md")\n\n'
        + "    def action(self, In):\n        print(In)\n",
        encoding="utf-8",
    )
    with pytest.warns(UserWarning) as caught:
        _load_module(str(path))
    assert [str(w.message) for w in caught] == [
        "Frames.action is never called: a @source emits its path by an action wfpy "
        "writes, and runs one of its own only when @action is written on it.",
        "Show.action is never called: a @viewer runs no action. wfpy takes the tokens "
        "it is sent, and the IDE opens what they name; code to run on each token goes "
        "in a @task.",
    ]


def test_the_examples_break_no_rule(tmp_path: Path) -> None:
    examples = sorted((REPO / "examples").glob("*.py")) + sorted(
        (REPO / "examples" / "advanced").glob("*.py")
    )
    assert len(examples) > 15
    for example in examples:
        with warnings.catch_warnings():
            warnings.simplefilter("error", UserWarning)
            _load_module(str(example))
