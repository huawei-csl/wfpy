"""The ways a run may go through the `if`s and the `for`s of a workflow's body.

The static reading of a body (`rewrite.RewriteEngine._read_body`) reads every
part of these blocks, one after the other, and a run builds some of them. So a
name holds after a block what one part gave it, or another, or what it held
above. What is here says which of these go together:

- Each reading of a block is a choice, with a number, and each part of it an
  arm: those of an `if` from 0, the way that builds none the last, and for a
  `for` 1 where it makes a turn and 0 where it makes none. A `When` has, for
  each choice that matters, the arms it may be: `{}` is every way.
- A `State` is what the names hold at a place of the body, and when a run comes
  there. Where ways meet again, a name that holds the same on each holds that,
  and any other has a `Case` for each thing it may hold.

A body with no block has one way, `{}`, and no name of it has a case.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, NamedTuple

When = dict[int, frozenset[int]]


def both(one: When, other: When) -> When | None:
    """When `one` and `other` are both so; None where no way is both."""
    arms = dict(one)
    for choice, may_be in other.items():
        arms[choice] = may_be & arms.get(choice, may_be)
        if not arms[choice]:
            return None
    return arms


def either(whens: Sequence[When]) -> When:
    """When one of `whens` is so, as near as a `When` can say: it may hold on a
    way that is none of them, never the other way round."""
    shared = set(whens[0]).intersection(*whens[1:])
    return {choice: frozenset().union(*(when[choice] for when in whens)) for choice in shared}


#: The most ways of one thing that are kept apart.
MOST_APART = 16


def fewer(whens: Sequence[When]) -> list[When]:
    """`whens` as few as they can be said: two that differ in one block are one.
    Of more than `MOST_APART`, `either` says them all."""
    kept: list[When] = []
    for when in whens:
        beside: When | None = when
        while beside is not None:
            when, beside = beside, None
            for other in kept:
                differ = [c for c in {**when, **other} if when.get(c) != other.get(c)]
                if len(differ) <= 1:
                    kept.remove(other)
                    arms = {c: when[c] | other[c] for c in differ if c in when and c in other}
                    beside = {c: when[c] for c in when if c not in differ} | arms
                    break
        kept.append(when)
    return kept if len(kept) <= MOST_APART else [either(kept)]


@dataclass(frozen=True)
class Case:
    """What a name holds (`held`, of `rewrite._Held`) on the ways of `when`."""

    when: When
    held: Any


class State(NamedTuple):
    """What a body's names hold at a place of it, by the tables that say so,
    the nodes made on the way there, and when a run comes there."""

    when: When
    made: frozenset[int]
    names: dict[str, Any]


@dataclass
class Loop:
    """A `for` being read, at `line`: the states its `break` and `continue`
    leave, the nodes made in it, and whether an item was read before this one."""

    line: int
    breaks: list[State] = field(default_factory=list)
    continues: list[State] = field(default_factory=list)
    made: set[int] = field(default_factory=set)
    again: bool = False


class Ways:
    """Where in its blocks the reading of one workflow's body is, a helper's
    body read for it too, and what it has read of them."""

    def __init__(self) -> None:
        #: Whether the blocks are read: not in a text that Python cannot parse.
        self.read = False
        #: The lines of the blocks that are.
        self.blocks: set[int] = set()
        #: The names these bind: one given a port is followed.
        self.names: set[str] = set()
        #: The names that the blocks which are not read bind or delete.
        self.unread: set[str] = set()
        #: The names that a `for`, read once, gives a node from above it: the
        #: next turn may give them another (`p, q = q, p`).
        self.turned: set[str] = set()
        #: How many parts the place is in, and the way there.
        self.depth = 0
        self.when: When = {}
        self.made: set[int] = set()
        self.loops: list[Loop] = []
        #: Where a `return` of the body ends it, and whether one, a `break` or a
        #: `continue` stands in a part.
        self.returned: list[State] = []
        self.left = False
        #: The types of which a run makes as many nodes as its ways say: the
        #: number in a name made from one below is not known.
        self.uncounted: set[str] = set()
        #: The line of the block that each choice is a reading of.
        self.choices: dict[int, int] = {}
        # A call in a `for` makes one node, whatever turn reads it: the node by
        # the call and its turn among the readings of that call in one turn.
        self._times: dict[int, int] = {}
        self._by_call: dict[tuple[int, int], tuple[Any, int]] = {}
        self._joined: set[tuple[int, Any, Any]] = set()

    def choose(self, line: int) -> int:
        """The number of one more reading of a block, at `line`."""
        choice = len(self.choices) + 1
        self.choices[choice] = line
        return choice

    def forget(self, choice: int, arms: int) -> None:
        """Below a block whose every arm goes on, which one it was is no more."""
        if len(self.when.get(choice, ())) == arms:
            self.when = {other: may_be for other, may_be in self.when.items() if other != choice}

    def times(self) -> dict[int, int]:
        """How often each call was read, for `next_turn`."""
        return dict(self._times)

    def next_turn(self, times: dict[int, int]) -> None:
        """One more turn of the loop that began at `times`."""
        self._times = dict(times)

    def made_before(self, call: Any) -> int | None:
        """The node that `call`, now read once more, made in a turn before."""
        number = self._times[id(call)] = self._times.get(id(call), 0) + 1
        found = self._by_call.get((id(call), number))
        return found[1] if found is not None else None

    def note_made(self, call: Any, key: int) -> None:
        """`call`, just read (`made_before`), made the node `key`."""
        self._by_call[id(call), self._times[id(call)]] = (call, key)
        self.made.add(key)
        for loop in self.loops:
            loop.made.add(key)

    def drawn_before(self, call: Any, ends: tuple[Any, Any], nodes: Iterable[int | None]) -> bool:
        """Whether a loop's drawing has no line for `call`, a `connect()` of the
        two `ends`: a turn before drew it, or it joins nodes of two turns, which
        are one node there. `nodes` are those the ends are on."""
        if not self.loops:
            return False
        line = (id(call), *ends)
        before = line in self._joined
        self._joined.add(line)
        own = set(nodes)
        return before or any(loop.again and own <= loop.made for loop in self.loops)
