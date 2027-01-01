"""What the editor's files still ask for of the `if_()` and the `loop()` that wfpy
no longer has.

Nothing of a run is here, and nothing of a run reads it: `rewrite.py`,
`partial.py`, `_static_plan.py`, `_unread_blocks.py` and `_project_index.py` do,
most of it by the modules it was in (`graph`, `_connection_rules`,
`_port_value`), which import it from here for them. It goes whole with the last
of those imports.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from wfpy._connection_rules import End, see

if TYPE_CHECKING:
    from wfpy.graph import WorkflowGraph


CROSS_SCOPE = "cross_scope_disallowed"

#: The ports of an `if_` by which its two branches give one result: what the
#: branch that ran gives goes into its own, and comes out of the last.
FROM_THEN, FROM_ELSE, RESULT = "from_then", "from_else", "result"

#: The branch each of them is in, as a node of the branch is (`End.scopes`).
RESULT_OF = {"then": FROM_THEN, "else": FROM_ELSE}

#: Each branch as a ``with`` names it, which is no port, with the port that takes
#: what it gives.
BRANCHES = {"then": FROM_THEN, "else_": FROM_ELSE}

#: The ports of an `if_` and of a `loop`, each its name, which is what a
#: ``connect()`` writes, its direction and its type: the one place they are said.
CONTROL_PORTS: dict[str, tuple[tuple[str, str, str], ...]] = {
    "if": (
        ("cond", "in", "bool"),
        (FROM_THEN, "in", "any"),
        (FROM_ELSE, "in", "any"),
        (RESULT, "out", "any"),
    ),
    "loop": (("iter", "in", "iterable"), ("item", "out", "any")),
}


def in_two_branches(one: Sequence[str], other: Sequence[str]) -> tuple[str, bool] | None:
    """The ``if_`` in the two branches of which two nodes are, of which a run
    takes one, and whether the first node is in its ``then``: ``one`` and
    ``other`` are the blocks each is in, the outermost first, each the
    construct's name and its branch (``i:then``)."""
    for first, second in zip(one, other):
        if first != second:
            construct, _, branch = first.rpartition(":")
            if construct and construct == second.rpartition(":")[0]:
                return construct, branch.rpartition("-")[2] == "then"
            return None
    return None


class ControlEnd(End):
    """An end on a port of an `if_` or of a `loop`; ``no_port`` where it has none
    of that name."""

    no_port: tuple[str, str] | None = None


def end_of_control(
    text: str,
    of: str,
    port: str,
    kind: str,
    scopes: tuple[str, ...] = (),
    branches: Mapping[str, str] | None = None,
) -> ControlEnd:
    """An end on ``port`` of an `if_` or of a `loop`, which no rule refuses."""
    return ControlEnd(text, of, scopes=scopes)


def _seen_at(*places: dict[str, Any] | None) -> str:
    from wfpy.graph import seen_at

    return seen_at(*places)


def _shown(value: Any) -> str:
    text = repr(value)
    return text if len(text) <= 60 else f"{text[:57]}..."


def not_a_list_message(value: Any, at: dict[str, Any] | None = None) -> str:
    """`loop()` given a value it cannot go through, at the line ``at``."""
    return f"loop() needs a list, and it was given {_shown(value)}.{_seen_at(at)}"


def given_node_message(
    call: str, node: str, ports: list[str], at: dict[str, Any] | None = None
) -> str:
    """`if_()` or `loop()` (``call``) given the node ``node`` for one of its
    output ports ``ports``. A static reading says the same words."""
    if not ports:
        return f"{call} is given the node {node!r}, which has no output port to read.{_seen_at(at)}"
    names = ", ".join(f"{node}.{name}" for name in ports)
    return (
        f"{call} is given the node {node!r}, not one of its ports: give an output port "
        f"({names}).{_seen_at(at)}"
    )


def two_sources_message(
    kind: str,
    name: str,
    producer: str,
    given_at: dict[str, Any] | None = None,
    connected_at: dict[str, Any] | None = None,
) -> str:
    """An `if_` or a `loop` (``kind``: `if`, `loop`) named ``name`` with a value
    written in its call and a connection from ``producer`` (``p.Out``, or a
    boundary input as ``"Go"``) beside it. A run, a drawing and the sidecar's
    ``connect`` say this one text."""
    call, port, value = ("if_", "cond", "condition") if kind == "if" else ("loop", "iter", "list")
    return (
        f"{producer} cannot go into {name}.{port}: {name} already has the {value} written in "
        f"{call}(...).{_seen_at(given_at, connected_at)} It can have one or the other. Write "
        f"{call}() to use what {producer} sends, or take the connection out."
    )


def value_beside_message(
    name: str, producer: str, connected_at: dict[str, Any] | None = None
) -> str:
    """Why an edit writes no value in the call of the construct ``name``, which
    a ``connect()`` feeds from ``producer``: the file would have two sources."""
    return (
        f"{name} already reads {producer}.{_seen_at(connected_at)} It can have one or the other: "
        "take that connection out to write a value."
    )


def no_branch_notice(name: str) -> str:
    """What is said of the ``result`` of the `if_` called ``name`` that is
    connected, and that neither branch gives anything to."""
    return (
        f"{name}.{RESULT} gives nothing, since no branch is connected to it. Connect a port to "
        f"{name}.{FROM_THEN} or {name}.{FROM_ELSE}."
    )


def no_source_notice(kind: str, name: str) -> str:
    """An `if_()` or a `loop()` given nothing, with nothing connected into it."""
    call, port = ("if_", "cond") if kind == "if" else ("loop", "iter")
    return (
        f"{call}() has nothing to read, so it does nothing: connect a port to {name}.{port}, "
        f"or give it one ({call}(p.Out))."
    )


#: The code of an `if_` that waits for itself (`waiting_for_itself`).
WAITS_FOR_ITSELF = "waits_for_itself"


def waiting_for_itself(
    joins: Sequence[tuple[str, str, str]],
    inside: Mapping[str, Collection[str]],
    only_reads: Callable[[str], bool],
) -> Iterator[tuple[int, str, bool]]:
    """Each connection under which an `if_` never chooses, by its number in
    ``joins``, with the `if_` and whether it goes into its ``cond``: one into a
    branch of it, or into its ``cond``, whose first value can only come of that
    `if_`. That is its own result, or what a node outside it gives that reads
    nothing but what comes of its branches; for its ``cond``, what any node in a
    branch gives too, since none fires before the branch was taken once. It takes
    a condition and a value of every connection into its branches before it
    chooses one, so it never does.

    ``joins`` are a graph's connections, each the node that gives, the node that
    takes, ``""`` for the workflow itself, and the port it goes into. ``inside``
    has the nodes in the branches of each `if_` that reads its conditions, and
    ``only_reads`` says whether a node is known to give nothing before it is
    given something."""
    gives: dict[str, set[str]] = {}
    readers: dict[str, list[str]] = {}
    for giver, taker, _port in joins:
        if taker:
            gives.setdefault(taker, set()).add(giver)
            readers.setdefault(giver, []).append(taker)
    for name, branches in inside.items():
        own = set(branches)
        after, left = {name}, [name, *own]
        while left:
            for of in readers.get(left.pop(), ()):
                if of not in after | own and gives[of] <= after | own and only_reads(of):
                    after.add(of)
                    left.append(of)
        for number, (giver, taker, port) in enumerate(joins):
            if (taker, port) == (name, "cond"):
                if giver in after | own:
                    yield number, name, True
            elif giver in after and (
                taker in own or (taker == name and port in RESULT_OF.values())
            ):
                yield number, name, False


def waits_for_itself_notice(
    name: str, gives: str, takes: str, into_cond: bool, at: Mapping[str, Any]
) -> str:
    """What is said of the `if_` ``name`` and the connection of ``gives`` to
    ``takes``, made ``at`` a line, for which it waits for itself."""
    does = "gives its conditions" if into_cond else f"goes into a branch of {name}"
    return (
        f"{name} waits for itself: {gives} {does}, and has no value until one branch has "
        f"run.{see((at.get('line'),), at.get('file'))} So neither branch ever runs. Connect to "
        f"{takes} a port that does not wait for {name}."
    )


# ── For `partial.py`, whose graph is one that a run's body made ───────────────


class NoSuchPort(AttributeError):
    """Raised by nothing."""


class TwoSources(ValueError):
    """Raised by nothing."""

    graph: WorkflowGraph


class _IfContext:
    """Made by nothing."""


class _LoopContext:
    """Made by nothing."""


def two_sources(graph: WorkflowGraph) -> list[tuple[Any, Any, str]]:
    """None: no graph has a construct."""
    return []


# ── For `_static_plan.py`, which makes a graph of what the source reads as ────


class _ConstructMade:
    """An `if_` or a `loop` of a file that does not import, drawn as a node that
    has no frame: what is in it is drawn beside it."""

    def __init__(self, node_id: str, kind: str, name: str) -> None:
        self.node_id, self.kind, self.name = node_id, kind, name
        self.parent_scope_id = "scope:root"
        self.scopes: dict[str, str] = {}
        self.both_sides: frozenset[str] = frozenset()
        self._wfpy_class_name, self._wfpy_instance_name = kind, name


class ControlPortInstance:
    """The end of a connection on one."""

    def __init__(self, node_id: str, name: str, port_name: str) -> None:
        self.actor_instance = _ConstructMade(node_id, "", name)
        self.port_name = port_name


class DrawnConstructs:
    """What of `WorkflowGraph` only the editor's files call."""

    #: `partial.py` looks through these, and a run's graph has none.
    control_nodes: dict[str, Any] = {}
    current_scope_id = "scope:root"
    actors: dict[str, Any]

    def push_scope(self, scope_id: str) -> None:
        pass

    def pop_scope(self) -> None:
        pass

    def register_scope(self, kind: str, parent_id: str, control_node_id: str) -> str:
        return "scope:root"

    def register_control_node(
        self, kind: str, *, condition: Any = None, iterable: Any = None
    ) -> _ConstructMade:
        from wfpy.graph import ActorRecord

        name = kind
        while name in self.actors:
            name += "_"
        made = _ConstructMade(f"node:scope:root:{name}", kind, name)
        self.actors[name] = ActorRecord(instance_name=name, instance=made, meta=made)
        return made

    def rename_control_node(self, node_id: str, new_name: str) -> None:
        pass
