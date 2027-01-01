"""What two ends of a connection have to be, asked in one place.

A run asks it of the graph a workflow's body made (`graph.refused_connections`),
the sidecar of the graph it reads from the source (`rewrite._refused_edges`), so
that a drawing, `connect` and `checkConnection` say what a run says, in one
text. Each side describes an end as an `End`, which says what is not known of it,
and nothing is refused for what is not known.

- An end that gives is an output of a node, an input of the workflow itself, a
  `loop`'s `item` or an `if_`'s `result`; one that takes is an input of a node, an
  output of the workflow itself, or another port of an `if_` or a `loop`
  (`CONTROL_PORTS`).
- A workflow that declares its inputs has no other input, and one that declares
  its outputs no other output.
- Two nodes in two branches of an `if_`, or in two loops, are not connected:
  one of them is in a block that the other's is not inside of, either way.
- A port of the one type may feed one of the other (`_port_types.feeds`).
- Of two ports that each declare an extension, the source's is the target's or
  ends in it after a dot (`extension_goes`): a `.tar.gz` file is a `.gz` file, and
  a `.gz` file no `.tar.gz` file.
"""

from __future__ import annotations

import ast
import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Mapping

from wfpy._port_types import (
    RESOURCE,
    UNREAD,
    Form,
    feeds,
    known_type,
    known_unbound,
    read,
    said_apart,
)
from wfpy.types import port_side

if TYPE_CHECKING:
    from wfpy._project_index import ProjectIndex

#: The codes of a refused connection, beside `second_producer`.
WRONG_SOURCE = "invalid_source_direction"
WRONG_TARGET = "invalid_target_direction"
NOT_DECLARED = "port_not_declared"
CROSS_SCOPE = "cross_scope_disallowed"
TYPE_MISMATCH = "type_mismatch"
DUPLICATE = "duplicate_connection"
#: The ``out`` that an `if_` and a `loop` had before 1.5.0 (`no_out_refusal`).
NO_OUT = "control_out_removed"
#: A branch given for a port, or a name that an `if_` or a `loop` does not have
#: (`no_port_refusal`).
NO_PORT = "port_not_found"

#: Every code of a connection that a run refuses.
CONNECTION_CODES = (
    "second_producer",
    WRONG_SOURCE,
    WRONG_TARGET,
    NOT_DECLARED,
    CROSS_SCOPE,
    TYPE_MISMATCH,
    DUPLICATE,
    NO_OUT,
    NO_PORT,
)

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

#: What the body calls the ports it names by a string.
THE_WORKFLOW = "the workflow"

#: The type of a port that is not read.
NOT_READ = Form(UNREAD, "")


@dataclasses.dataclass(frozen=True)
class End:
    """One end of a connection. ``text`` is what a ``connect()`` writes of it
    (``a.Out``, ``"Out"`` for a port of the workflow itself), and ``of`` what
    has the port (``a``, ``the workflow``)."""

    text: str
    of: str
    #: Whether it may stand as a source, and as a target: both of a port of
    #: ``direction="inout"``, and of one that is not known.
    gives: bool = True
    takes: bool = True
    #: The attribute declares no direction, and its name says the side.
    by_its_name: bool = False
    #: The ports of ``of`` that give, and those that take, as a ``connect()``
    #: writes them.
    givers: tuple[str, ...] = ()
    takers: tuple[str, ...] = ()
    #: False for a port of the workflow itself that it does not declare,
    #: though it declares those of that side.
    declared: bool = True
    type: Form = NOT_READ
    #: The extension it declares, by ``ext=`` or by its type (``.png``).
    ext: str = ""
    #: Whether the port is read: its sides and its type are its declaration's.
    known: bool = False
    #: The scopes the node is in, the workflow's own first; none where not known.
    scopes: tuple[str, ...] = ()
    #: Of an `if_`'s `from_then`: the other branch, as a scope, its name, and the
    #: port that takes what it gives. Of its `from_else` likewise.
    other: tuple[str, str, str] | None = None
    #: The kind of the construct it was the ``out`` of (`NO_OUT`).
    was_out: str = ""
    #: Of a construct that has no such port: its kind, and the name (`NO_PORT`).
    no_port: tuple[str, str] | None = None


def see(lines: Iterable[int | None], file: str | None) -> str:
    """`` See line 3 of flow.py.``, as far as the lines are known."""
    known = list(dict.fromkeys(line for line in lines if isinstance(line, int)))
    if not known:
        return ""
    where = f"line {known[0]}" if len(known) == 1 else f"lines {known[0]} and {known[1]}"
    return f" See {where}{f' of {Path(file).name}' if file else ''}."


def extension(declared: str) -> str:
    """An extension with its dot, which ``ext="json"`` leaves out."""
    return f".{declared[1:] if declared.startswith('.') else declared}"


def extension_goes(source: str, target: str) -> bool:
    """Whether a file of the extension ``source`` is one of ``target`` too: its
    name ends in it. Capitals do not count, and no two extensions are taken as
    the same (`.yml`, `.yaml`)."""
    return extension(source).casefold().endswith(extension(target).casefold())


def _listed(written: tuple[str, ...], word: str) -> str:
    """``a.Out``, ``a.Out or a.Log``, ``a.A, a.B or a.C``."""
    if len(written) < 2:
        return "".join(written)
    return f"{', '.join(written[:-1])} {word} {written[-1]}"


def refusal(
    source: End, target: End, *, line: int | None = None, file: str | None = None
) -> tuple[str, str] | None:
    """Why ``source`` is not connected to ``target``, as a code and the words
    a person reads; None where nothing known of the two forbids it."""
    at = see((line,), file)
    for end, giving in ((source, True), (target, False)):
        if end.was_out:
            return NO_OUT, no_out_refusal(end.was_out, end.of, line=line, file=file)
        if end.no_port is not None:
            kind, name = end.no_port
            return NO_PORT, no_port_refusal(kind, end.of, name, giving, line=line, file=file)
    for end, giving in ((source, True), (target, False)):
        if end.declared:
            continue
        kind, keyword = ("input", "inputs") if giving else ("output", "outputs")
        has = end.givers if giving else end.takers
        return NOT_DECLARED, (
            f"The workflow has no {kind} {end.text}.{at} "
            f"It has {_listed(has, 'and')}. "
            f"Connect one it has, or add {end.text} to {keyword}=."
        )
    if not source.gives and not target.takes and source.takes and target.gives:
        return WRONG_SOURCE, (
            f"The two ends are the wrong way round: {source.text} takes a value and "
            f"{target.text} gives one.{at} Write connect({target.text}, {source.text})."
        )
    if not source.gives:
        return WRONG_SOURCE, _wrong_side(source, True, at)
    if not target.takes:
        return WRONG_TARGET, _wrong_side(target, False, at)
    if target.other is not None and target.other[0] in source.scopes:
        _scope, branch, port = target.other
        return CROSS_SCOPE, (
            f"{source.text} cannot go into {target.text}: {source.of} is in the {branch} branch "
            f"of {target.of}.{at} Connect it to {port}."
        )
    shared = min(len(source.scopes), len(target.scopes))
    if source.scopes[:shared] != target.scopes[:shared]:
        if target.other is not None:
            return CROSS_SCOPE, (
                f"{source.text} cannot go into {target.text}: {source.of} is in another if_ "
                f"branch or loop.{at} It may not run each time {target.of} chooses. Connect it "
                f"to a node outside that one, and the node to {target.text}."
            )
        return CROSS_SCOPE, (
            f"{source.text} cannot go into {target.text}: {source.of} and {target.of} are in "
            f"different if_ branches or loops.{at} One may run without the other. "
            "Connect each to a node outside both."
        )
    if not feeds(source.type, target.type):
        change = "Give the two ports one type, or put a node between them that converts the value."
        if source.type.cls is str and target.type.kind == RESOURCE:
            change = f"If it is the path of a file, declare {source.text} as a File too."
        gives, takes = said_apart(source.type, target.type)
        return TYPE_MISMATCH, (
            f"{source.text} cannot go into {target.text}: it gives {gives}, "
            f"and {target.text} takes {takes}.{at} {change}"
        )
    if source.ext and target.ext and not extension_goes(source.ext, target.ext):
        gives, takes = extension(source.ext), extension(target.ext)
        return TYPE_MISMATCH, (
            f"{source.text} ({gives}) cannot go into {target.text} ({takes}): "
            f"{target.text} takes files whose name ends in {takes}.{at} "
            "Declare the same extension on both ports, or leave one of them without."
        )
    return None


def side_refusal(text: str, giving: bool) -> tuple[str, str]:
    """`refusal` of a port, written ``text``, known only to stand on the other
    side of a connection than the one asked: a source where ``giving``."""
    of = text.rpartition(".")[0] if text[:1] not in "\"'" else THE_WORKFLOW
    end = End(text, of, gives=not giving, takes=giving)
    return (WRONG_SOURCE if giving else WRONG_TARGET), _wrong_side(end, giving, "")


def _wrong_side(end: End, giving: bool, at: str) -> str:
    """What is said of a port that stands on the wrong side of a connection."""
    does, article = ("give", "an input") if giving else ("take", "an output")
    if end.of == THE_WORKFLOW:
        # Its own input gives a value inside the body, and its output takes one.
        article = "an output" if giving else "an input"
    others = end.givers if giving else end.takers
    if end.by_its_name:
        side = "out" if giving else "in"
        return (
            f"{end.text} cannot {does} a value: by its name it is {article} of {end.of}.{at} "
            f"It declares no direction. If it {does}s one, write "
            f'direction="{side}" where the port is declared.'
        )
    instead = f" Use {_listed(others, 'or')}." if others else ""
    return f"{end.text} cannot {does} a value: it is {article} of {end.of}.{at}{instead}"


def duplicate_refusal(
    source: str,
    target: str,
    *,
    lines: Iterable[int | None] = (),
    file: str | None = None,
    written: bool = True,
) -> str:
    """Why two ports are not joined twice: ``written`` where the file has both
    ``connect()`` calls, not where an edit would write the second."""
    return (
        f"{source} is already connected to {target}.{see(lines, file)} "
        f"Only one connection can join two ports.{' Remove the later one.' if written else ''}"
    )


# ── A type read from the source ─────────────────────────────────────────


def type_written(
    index: ProjectIndex, file: str | Path, text: str, hidden: Iterable[str] | None = None
) -> Form:
    """The type that ``text`` is in module ``file``, as a run has it of the
    port. A class of the project or of a package, a value given to a name, a
    name the module may bind in another way (a tuple, a ``for``, ``global``) and
    a name of ``hidden`` (bound by a function the text is in) are not read: a
    run knows those, and asks them itself. In such a function a type that is
    itself text (``"str"``) is read by neither (`_port_types.names_where`)."""
    if text.strip() == "None":
        return read(None)  # `Port[None]` declares no type
    bound_inside = frozenset(hidden or ())
    if hidden is not None and _is_text(text):
        return Form(UNREAD, text)

    def known(written: str) -> Any:
        if written.partition(".")[0] in bound_inside:
            raise LookupError(written)
        return name_written(index, file, written)

    return read(text, names=known)


def name_written(index: ProjectIndex, file: str | Path, written: str) -> Any:
    """What the name ``written`` in a type stands for in module ``file``, read
    from the source: a type of Python's or of wfpy's (`_port_types.known_type`),
    under the name the module gives it; a ``LookupError`` for any other."""
    from wfpy._project_index import External

    head, _, rest = written.partition(".")
    bound = index.binding(Path(file), head)
    if bound is None:
        if head in index.names_bound(Path(file)):
            raise LookupError(written)
        return known_unbound(written)
    if not isinstance(bound, External):
        raise LookupError(written)
    return known_type(".".join(part for part in (bound.module, bound.name, rest) if part))


def _is_text(written: str) -> bool:
    """Whether a type written in a file has a part that is text itself."""

    def has(node: ast.AST) -> bool:
        if isinstance(node, ast.Constant):
            return isinstance(node.value, str)
        # `File(ext=".md")` and `Literal["a"]` have texts that are no types.
        if isinstance(node, ast.Call) or (
            isinstance(node, ast.Subscript) and ast.unparse(node.value).endswith("Literal")
        ):
            return False
        return any(map(has, ast.iter_child_nodes(node)))

    try:
        return has(ast.parse(written.strip(), mode="eval"))
    except SyntaxError:
        return False


# ── The ends of a connection ────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class PortOf:
    """A port as its class declares it, or as a nested workflow does: ``attr``
    is what follows the dot in a ``connect()``, ``name`` what wfpy calls it,
    ``either_side`` whether it writes ``direction="inout"``, or one that is not
    read: its ``direction`` is then empty."""

    attr: str
    direction: str
    type: Form
    name: str = ""
    either_side: bool = False
    ext: str = ""

    def stands_on(self) -> tuple[bool, bool, bool]:
        """Whether it gives, whether it takes, and whether its name says so."""
        if self.direction in ("in", "out"):
            return self.direction == "out", self.direction == "in", False
        if self.either_side:
            return True, True, False
        side = port_side(self.name or self.attr, self.direction)
        return side == "out", side == "in", True


def end_of_node(
    of: str, attr: str, giving: bool, ports: Iterable[PortOf], scopes: tuple[str, ...] = ()
) -> End:
    """The end ``connect(of.attr, ...)`` writes, of a node that has ``ports``.
    A port that is not one of them is not known, and may be either side's. Of
    an input and an output of one name, the one on the asked side is meant."""
    every = [(port, *port.stands_on()) for port in ports]
    # Never one whose side is not read: nobody is told to use it.
    givers = tuple(f"{of}.{p.attr}" for p, gives, _takes, _by in every if gives and p.direction)
    takers = tuple(f"{of}.{p.attr}" for p, _gives, takes, _by in every if takes and p.direction)
    meant = [entry for entry in every if entry[0].attr == attr]
    text = f"{of}.{attr}"
    if not meant:
        return End(text, of, givers=givers, takers=takers, scopes=scopes)
    port, gives, takes, by_its_name = next(
        (entry for entry in meant if entry[1 if giving else 2]), meant[0]
    )
    return End(
        text,
        of,
        gives=gives,
        takes=takes,
        by_its_name=by_its_name,
        givers=givers,
        takers=takers,
        type=port.type,
        ext=port.ext,
        known=True,
        scopes=scopes,
    )


def end_of_control(
    text: str,
    of: str,
    port: str,
    kind: str,
    scopes: tuple[str, ...] = (),
    branches: Mapping[str, str] | None = None,
) -> End:
    """An end on a port of a control construct (`CONTROL_PORTS`), which is in
    ``scopes``. None has a type. What a branch gives is in the branch:
    ``branches`` are the two of an `if_`, each as a scope, by their names."""
    sides = {name: side for name, side, _type in CONTROL_PORTS[kind]}
    if port == "out":
        return End(text, of, was_out=kind)
    if port not in sides:
        return End(text, of, no_port=(kind, port))
    other = None
    branch = next((name for name, takes in RESULT_OF.items() if takes == port), None)
    if branch is not None and branches and scopes:
        across = "else" if branch == "then" else "then"
        scopes = (*scopes, branches[branch])
        other = (branches[across], across, f"{of}.{RESULT_OF[across]}")
    return End(
        text,
        of,
        known=True,
        gives=sides[port] == "out",
        takes=sides[port] == "in",
        givers=tuple(f"{of}.{name}" for name, side in sides.items() if side == "out"),
        takers=tuple(f"{of}.{name}" for name, side in sides.items() if side == "in"),
        scopes=scopes,
        other=other,
    )


def no_out_refusal(
    kind: str, name: str, *, line: int | None = None, file: str | None = None
) -> str:
    """Why a workflow that names the ``out`` of the `if_` or the `loop` (``kind``:
    ``if``, ``loop``) called ``name`` is refused. It said that the work inside had
    ended, which an actor that only chooses, or only gives its items, never
    knows."""
    at = see((line,), file)
    if kind == "if":
        return (
            f"{name}.out does not exist: an if_ does not say when its work has ended.{at} To use "
            f"what the branches give, connect them to {name}.{FROM_THEN} and {name}.{FROM_ELSE}, "
            f"and read {name}.{RESULT}."
        )
    return (
        f"{name}.out does not exist: a loop does not say when its work has ended.{at} To wait for "
        "the work, connect what the body gives to a node that counts the results."
    )


def no_port_refusal(
    kind: str,
    name: str,
    port: str,
    giving: bool = True,
    *,
    line: int | None = None,
    file: str | None = None,
) -> str:
    """What is said of ``port``, which the `if_` or the `loop` (``kind``) called
    ``name`` does not have: a branch given for a port, as the source of a
    connection where ``giving``, or a name mistyped."""
    at = see((line,), file)
    if kind == "if" and port in BRANCHES:
        takes = f"{name}.{BRANCHES[port]}"
        use = (
            f"Connect what the branch gives to {takes}, and use {name}.{RESULT}."
            if giving
            else f"Use {takes} for what the branch gives, or connect to a node in the branch."
        )
        return f"{name}.{port} is a branch, not a port.{at} {use}"
    ports = [f"{name}.{one}" for one, _side, _type in CONTROL_PORTS[kind]]
    if kind == "if":
        branches = _listed(tuple(f"{name}.{branch}" for branch in BRANCHES), "or")
        use = f"Use {', '.join(ports)}, or a branch: {branches}."
    else:
        use = f"Use {_listed(tuple(ports), 'or')}."
        if port == "body":  # written as `c.then` is
            body = f'a loop\'s body is written "with {name}:"'
            return f"{name}.{port} does not exist: {body}.{at} {use}"
    return f"{name}.{port} does not exist.{at} {use}"


def end_of_workflow(
    name: str,
    giving: bool,
    inputs: Mapping[str, tuple[Form, str]],
    outputs: Mapping[str, tuple[Form, str]],
) -> End:
    """The end ``connect("X", ...)`` writes: a port of the workflow itself,
    which has ``inputs`` and ``outputs`` by name, each its type and the
    extension it declares, ``""`` for none. Its inputs give and its outputs
    take. A side the workflow declares no port of has those its connections
    name, but for the ports of its other side."""

    def written(names: Iterable[str]) -> tuple[str, ...]:
        return tuple(f'"{port}"' for port in names)

    own, across = (inputs, outputs) if giving else (outputs, inputs)
    kind, ext = own.get(name, (NOT_READ, ""))
    return End(
        text=f'"{name}"',
        of=THE_WORKFLOW,
        gives=name in inputs or name not in outputs,
        takes=name in outputs or name not in inputs,
        givers=written(inputs),
        takers=written(outputs),
        declared=not own or name in own or name in across,
        type=kind,
        ext=ext,
        known=True,
    )
