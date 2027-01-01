"""The rules of a node: what its class declares, and what its firings do.

What the model of wfpy forbids is an error, never a warning under which the
node runs. Each rule is held at the first place that can know it is broken:

- the class, where `@task` and its kin make it (`check_class`): a count no
  firing has, a schedule that starts nowhere, a viewer that sends, an action
  that returns a value and sends on no port, or that returns nothing, which is
  ``None``, for a port that does not take it;
- the node, as it joins a graph (`check_node`): a node of ports and no action,
  a key that names no port, an action whose return type is sent on every output
  port of a class that has none, an action that nothing could ever stop, an
  agent's port that no reply can fill. Not the class, since a base may leave its
  actions, or the ports they name, to the classes made from it;
- the firing (`check_guard`, `tokens_of`, `check_fields`): a value for each
  port the action sends on and no other, each of its port's type, a guard that
  answers True or False and changes nothing, a parameter left as it was given.

``None`` is a value as any other: a token whose value is ``None`` on a port
whose type takes it (``str | None``, ``Any``, no type), and refused by the type
on any other. It never says that nothing is sent: an action with nothing to send
does not fire.

The words of each rule are made here, once: what is wrong, the line of the
source (`see`), and what to do. A run raises them as `NodeRuleBroken`, and the
drawing of a file, which runs nothing, says them on the node where the source
shows the mistake (`static_faults`)."""

from __future__ import annotations

import ast
import collections.abc
import enum
import functools
import inspect
import sys
import textwrap
import warnings
from pathlib import Path
from typing import Any, Callable, Iterable, NamedTuple

from wfpy import _port_types
from wfpy._action_keys import CODE as KEY
from wfpy._action_keys import (
    ActionsRead,
    PortRow,
    Words,
    Written,
    _facade,
    _is_none,
    _names_bound,
    _runs_its_actions,
    _static_actions,
    _told_whole,
    key_faults,
    keys_by_name,
    listed,
    port_of_key,
    quoted,
    rows_declared,
    rows_of,
    shortened,
)
from wfpy._connection_rules import _is_text, name_written, see
from wfpy.types import Resource, port_side

#: The code of a rule in a drawing's diagnostics; a key that names no port has
#: a code of its own (`_action_keys.CODE`).
CODE = "node_rule"

#: A place in the source: the file and the line.
Place = tuple[str, int]


class Fault(NamedTuple):
    """One rule broken: its words, the place, and its code in a drawing."""

    said: str
    at: Place | None
    code: str = CODE


class NodeRuleBroken(TypeError):
    """A node, or its class, does what the model forbids. The message,
    ``said``, is wfpy's to the person (`_validation_runtime.told_to_the_person`):
    the words of the first of ``faults``, all that is wrong with the class, each
    of which a drawing says. ``at`` is the place in the source, whole: the
    message says the line and the file's name."""

    def __init__(self, said: str, at: Place | None = None, faults: tuple[Fault, ...] = ()) -> None:
        self.said = said
        self.at = at
        self.faults = faults or (Fault(said, at),)
        super().__init__(said)


def _fault(words: Words, at: Place | None, code: str = CODE) -> Fault:
    """A rule broken at ``at``, said as wfpy says each refusal of a workflow:
    what is wrong, where, and what to do."""
    file, line = at or (None, None)
    return Fault(f"{words[0]}.{see((line,), file)} {words[1]}", at, code)


def _broken(words: Words, at: Place | None) -> NodeRuleBroken:
    return NodeRuleBroken(_fault(words, at).said, at)


def _refuse(faults: list[Fault]) -> None:
    """Raise what the first of ``faults`` says; the error holds every one."""
    if faults:
        raise NodeRuleBroken(faults[0].said, faults[0].at, tuple(faults))


def _place_of(fn: Any) -> Place | None:
    code = getattr(inspect.unwrap(fn), "__code__", None) if callable(fn) else None
    return (code.co_filename, code.co_firstlineno) if code is not None else None


def _place_of_class(cls: type) -> Place | None:
    from wfpy.graph import _definition_location

    try:
        found = _definition_location(cls)
        return str(found["file"]), int(found["line"])
    except Exception:  # a class with no source
        return None


# --- the words ----------------------------------------------------------------


def _rates(ports: Iterable[str]) -> str:
    given = list(ports)
    more = ["..."] if len(given) > 6 else []
    some = given[:5] if more else given
    return "{" + ", ".join([f"{quoted(port)}: 1" for port in some] + more) + "}"


def _type(form: _port_types.Form) -> str:
    """A port's type as a message to a person has it."""
    return shortened(form.text)


def _viewer_output(owner: str, ports: list[str]) -> Words:
    many = len(ports) > 1
    what = f"output ports, {listed(ports)}" if many else f"an output port, {ports[0]}"
    return (
        f"{owner} is a @viewer, and declares {what}",
        f'A viewer sends nothing. Write direction="in", or make {owner} a @task.',
    )


def _schedule_start(owner: str, initial: str, states: list[str]) -> Words:
    if not states:
        return (
            f"{owner}.Schedule has no transition, so {owner} would never fire",
            "Write the first one: (state, action, next state).",
        )
    one = "it" if len(states) == 1 else "one of them"
    return (
        f"{owner}.Schedule starts in {quoted(initial)}, which no transition starts from",
        f"{owner} would never fire. Its transitions start from "
        f"{listed(states, show=quoted)}: write {one} as initial.",
    )


def _rates_of_no_dict(action: str, keyword: str, given: str) -> Words:
    return (
        f"{action}: {keyword} is {given}, and takes a dict of ports and counts",
        f'Write {keyword}={{"Port": 1}}.',
    )


def _consumes_count(action: str, port: Any, count: Any) -> Words:
    return (
        f"{action} consumes {quoted(count)} of {quoted(port)}, "
        "and a count is a whole number from 1",
        "Write how many tokens one firing reads. An action that reads no port has consumes={}.",
    )


def _produces_count(action: str, port: Any, count: Any) -> Words:
    return (
        f"{action} produces {quoted(count)} on {quoted(port)}, "
        "and a firing sends one value on a port",
        "Write 1. To send several values, send one at each firing, or send them as one list.",
    )


def _no_action(owner: str, inputs: list[str], outputs: list[str]) -> Words:
    stops = "" if inputs else ", and a @guard that stops it,"
    return (
        f"{owner} has ports and no action, so it would never fire",
        f"Write @action(consumes={_rates(inputs)}, produces={_rates(outputs)}){stops} on the "
        "method that does its work.",
    )


def _never_stops(action: str, schedule: bool) -> Words:
    return (
        f"{action} would never stop firing: it reads no port and has no guard",
        "Returning None does not stop it: give it a guard that turns False when there is no more "
        "to do, @guard(lambda self: not self.done), "
        + (
            "a port to read, or a transition to a state without it."
            if schedule
            else "or a port to read."
        )
        + " If it is to go on until Ctrl-C or an error, say so with @guard(lambda self: True).",
    )


def _none_for(action: str, verb: str, port: str, form: _port_types.Form) -> str:
    """What is wrong with ``None`` for a port of a type that does not take it."""
    return f"{action} {verb} None for its port {quoted(port)}, which takes {_type(form)}"


def _to_send_none(form: _port_types.Form, reads: bool) -> str:
    """What to declare where ``None`` is meant as the value, a type too long for
    a line left to the person who wrote it. An action that ``reads`` no port
    sends it again and again, and so it is no way to end a source."""
    of = form.cls.__name__ if form.kind == _port_types.RESOURCE else form.text
    whole = shortened(of) == of
    declare = f"Declare the port {of} | None" if whole else "Add | None to the port's type"
    again = "" if reads else ": it is then sent at every firing"
    return f"{declare} only for a None that the next node is to read{again}."


def _returns_none(
    action: str, port: str, form: _port_types.Form, inferred: bool, reads: bool
) -> Words:
    """An action whose code returns no value, which is ``None`` in Python.
    ``reads`` is whether it reads a port."""
    instead = (
        "say that it sends nothing (-> None)" if inferred else "leave the port out of produces"
    )
    return (
        _none_for(action, "returns", port, form),
        f"Return a value of that type, or {instead}. {_to_send_none(form, reads)}",
    )


def _returned_none(
    where: str, port: str, form: _port_types.Form, reads: bool, alone: bool
) -> Words:
    """A firing that gave ``None`` for ``port``. ``reads`` is whether the action
    reads a port, ``alone`` whether it sends on this one only."""
    if reads:
        nothing = "Where there is nothing to send, write one action for each case, with a @guard."
    else:
        source = ", or use @source to send one file" if alone else ""
        nothing = (
            "None does not stop it: give it a guard that turns False when there is no more to "
            f"send, @guard(lambda self: not self.done){source}."
        )
    return _none_for(where, "returned", port, form), f"{nothing} {_to_send_none(form, reads)}"


def _no_port_for(
    where: str, owner: str, inferred: bool, consumes: list[str] | None, outputs: list[str]
) -> Words:
    """An action that returns a value and sends on no port. ``where`` is the
    action (``Up.go``, or ``up.go`` at a firing), ``inferred`` whether wfpy
    reads what it sends from its return type."""
    wrong = f"{where} returns a value, and sends on no port"
    if not outputs:
        return (
            wrong,
            f"{owner} has no output port. Declare one in its class Ports, or return nothing.",
        )
    given = "" if consumes is None else f"consumes={_rates(consumes)}, "
    declare = f"@action({given}produces={_rates(outputs)})"
    if inferred:
        return wrong, (
            "It says no return type, so wfpy takes it to send nothing. Write the type (-> int), "
            f"or {declare}."
        )
    return wrong, f"Write what it sends, {declare}, or return nothing."


def _not_annotated(
    action: str, owner: str, consumes: list[str] | None, outputs: list[tuple[str, str]]
) -> str:
    """The warning of a class whose one action says no return type, while the
    class has output ports: whether it returns a value, only a firing can say."""
    ports = [f"{owner}.Ports.{attr}" for attr, _name in outputs]
    given = "" if consumes is None else f"consumes={_rates(consumes)}, "
    return (
        f"{action} says no return type, so wfpy takes it to send nothing, and "
        f"{listed(ports)} {'is' if len(ports) == 1 else 'are'} never written. A firing that "
        "returns a value fails. Write the type it returns (-> int), or what it sends: "
        f"@action({given}produces={_rates(name for _attr, name in outputs)})."
    )


def unread_inputs_notice(
    owner: str, params: list[str], inputs: list[str], outputs: list[str]
) -> str:
    """The warning of class ``owner`` whose only action is the one wfpy infers
    from a method named ``action`` with fewer parameters, ``params``, than the
    class has input ports (``inputs``, in the order they are declared): the
    action takes one input for each parameter, by position, so the others are
    never read, and a parameter may have another input than the one of its
    name. ``outputs`` are the ports the action sends on."""
    left = [repr(name) for name in inputs[len(params) :]]
    one = len(left) == 1
    waits = [
        f"its parameter {param!r} waits for {name!r}"
        for param, name in zip(params, inputs)
        if param != name
    ]
    why = listed(waits) or f"it has no parameter for {'it' if one else 'them'}"
    consumes = params if set(params) <= set(inputs) else inputs[: len(params)]
    return (
        f"{owner}.action never reads the input{'' if one else 's'} {listed(left)}: {why}. "
        "wfpy gives the parameters the inputs in the order the class declares them. "
        "Write a parameter for each input, or say which it reads: "
        f"@action(consumes={_rates(consumes)}, produces={_rates(outputs)})."
    )


def _no_reply_is(where: str, form: _port_types.Form) -> Words:
    return (
        f"{where} takes {_type(form)}, which no agent's reply can be",
        f"A reply is text or JSON. Declare {_in_json(form)}, and build the {_type(form)} in a "
        "task.",
    )


def _in_json(form: _port_types.Form) -> str:
    """The type to declare for a port of a type no reply can be: the one of
    JSON's that a value of it is made from."""
    of = next((one for one in form.members() if one.kind != _port_types.NONE), form)
    if not isinstance(of.cls, type):
        return "str or dict"
    if issubclass(of.cls, enum.Enum):
        numbers = [isinstance(member.value, int) for member in of.cls]
        return "int" if numbers and all(numbers) else "str"
    if issubclass(of.cls, collections.abc.Mapping):
        return "dict"
    if of.kind == _port_types.CONTAINER:
        return "list"
    if issubclass(of.cls, (bytes, bytearray)):
        return "str"
    standard = str(of.cls.__module__).partition(".")[0] in sys.stdlib_module_names
    return "str or dict" if standard else "dict"


def _never_called(owner: str, method: str, kind: str) -> str:
    if kind == "viewer":
        return (
            f"{owner}.{method} is never called: a @viewer runs no action. wfpy takes the "
            "tokens it is sent, and the IDE opens what they name; code to run on each "
            "token goes in a @task."
        )
    return (
        f"{owner}.{method} is never called: a @source emits its path by an action wfpy "
        "writes, and runs one of its own only when @action is written on it."
    )


# --- what an action says it sends ------------------------------------------------


def says_nothing(annotation: Any) -> bool:
    """Whether a return annotation, as a class holds it, says that no value is
    returned: there is none, or it is ``None``, which a file that begins with
    ``from __future__ import annotations`` holds as the text ``"None"``."""
    if annotation is inspect.Parameter.empty or annotation is None or annotation is type(None):
        return True
    return isinstance(annotation, str) and annotation.strip().strip("'\"") == "None"


def returns_a_value(fn: ast.stmt | None) -> bool:
    """Whether the source of an action tells that it returns a value: by a
    return type that cannot be ``None``, or by a ``return`` of what cannot be.
    One that may return nothing (``-> int | None``, ``return found``) is told
    apart by a firing alone."""
    if not isinstance(fn, ast.FunctionDef):
        return False
    if fn.returns is not None:
        form = _port_types.read(ast.unparse(fn.returns))
        kinds = {member.kind for member in form.members()}
        if not form.is_open and _port_types.NONE not in kinds and None not in form.values:
            return True
    parts = _own_parts(fn)
    if any(isinstance(part, (ast.Yield, ast.YieldFrom)) for part in parts):
        return False  # what it returns is the generator
    return any(
        _is_never_none(part.value)
        for part in parts
        if isinstance(part, ast.Return) and part.value is not None
    )


def _own_parts(fn: ast.FunctionDef) -> list[ast.AST]:
    """Each part of a function's body, but for what is of one written in it."""
    found: list[ast.AST] = []
    pending: list[ast.AST] = list(fn.body)
    while pending:
        part = pending.pop()
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        found.append(part)
        pending.extend(ast.iter_child_nodes(part))
    return found


def returns_no_value(fn: ast.stmt | None) -> bool:
    """Whether the source of an action tells that a firing which comes to its
    end returned nothing, which is ``None``, and that one may come to it."""
    if not isinstance(fn, ast.FunctionDef):
        return False
    bare = False
    for part in _own_parts(fn):
        if isinstance(part, (ast.Yield, ast.YieldFrom)):
            return False
        if isinstance(part, ast.Return):
            value = part.value
            if value is not None and not (isinstance(value, ast.Constant) and value.value is None):
                return False
            bare = True
    return bare or _comes_to_its_end(fn.body)


def _comes_to_its_end(body: list[ast.stmt]) -> bool:
    """Whether ``body`` may be run to its end, as far as its last statement
    says: not where that raises, ends the program, or is one not read here."""
    last = body[-1]
    if isinstance(last, ast.If):
        return not last.orelse or any(map(_comes_to_its_end, (last.body, last.orelse)))
    if isinstance(last, ast.With):
        return _comes_to_its_end(last.body)
    if isinstance(last, (ast.While, ast.Try, ast.Return)) or hasattr(last, "cases"):
        return False
    return not _ends_the_run(last.value if isinstance(last, ast.Expr) else last)


def _ends_the_run(part: ast.AST) -> bool:
    """Whether this ends the firing by an error, or the program."""
    return isinstance(part, ast.Raise) or (
        isinstance(part, ast.Call)
        and ast.unparse(part.func).rpartition(".")[2] in ("exit", "_exit", "quit", "abort", "fail")
    )


def _is_a_stub(fn: ast.stmt | None) -> bool:
    """Whether a method's body does nothing (``pass``, ``...``, a docstring):
    a base may leave it to the classes made from it."""
    return isinstance(fn, ast.FunctionDef) and all(
        isinstance(stmt, ast.Pass)
        or (isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant))
        for stmt in fn.body
    )


def _may_end_the_run(fn: ast.stmt | None) -> bool:
    """Whether an action has a ``raise`` or an ``assert`` of its own, or ends
    the program: it may stop by that. So may one whose source is not had. What
    a call in it does (``next(...)``, a helper that raises) is not looked into."""
    return not isinstance(fn, ast.FunctionDef) or any(
        isinstance(part, ast.Assert) or _ends_the_run(part) for part in _own_parts(fn)
    )


def _is_a_wrapper(fn: Callable[..., Any]) -> bool:
    """Whether an action's function was made in another function, as a
    decorator's is: its source is not that of the method it stands for."""
    within = getattr(fn, "__qualname__", "").rpartition(".")[0]
    return hasattr(fn, "__wrapped__") or within.endswith("<locals>")


_NEVER_NONE = (
    ast.JoinedStr,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.Lambda,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
)


def _is_never_none(value: ast.expr) -> bool:
    if isinstance(value, ast.Constant):
        return value.value is not None
    if isinstance(value, ast.IfExp):
        return _is_never_none(value.body) and _is_never_none(value.orelse)
    return isinstance(value, _NEVER_NONE)


def _source_of(fn: Callable[..., Any]) -> ast.stmt | None:
    """The definition of an action's function, from its file; None for one
    that is wrapped in another, which may return something else, and where
    the file does not hold it."""
    if hasattr(fn, "__wrapped__"):
        return None
    try:
        tree = ast.parse(textwrap.dedent(inspect.getsource(fn)))
    except (OSError, TypeError, ValueError, SyntaxError):
        return None
    found = tree.body[0] if tree.body else None
    return found if getattr(found, "name", None) == getattr(fn, "__name__", "") else None


def is_inferred(adef: Any, actions: list[Any]) -> bool:
    """Whether wfpy reads what an action takes and sends from its signature: a
    method named ``action``, or one under a bare ``@action``, the only one of
    its class (`core.action`)."""
    written = getattr(adef.fn, "_wfpy_action", None)
    if len(actions) != 1:
        return False
    return written is None or (written.consumes is None and written.produces is None)


def inferred_action(meta: Any) -> Any:
    """The action wfpy infers for the class of ``meta`` from a method named
    ``action``; None where the class has one of its own, or none."""
    if meta.kind in ("source", "viewer", "agent", "tool") or len(meta.actions) != 1:
        return None
    (adef,) = meta.actions
    return None if adef.name != "action" or hasattr(adef.fn, "_wfpy_action") else adef


#: What an action may do in a state of its node: its name, whether it may fire
#: whatever the node is sent, and the state it leads to.
Move = tuple[str, bool, str]


def fires_for_ever(initial: str, moves: dict[str, list[Move]]) -> str | None:
    """The action that a node, once it comes to it, fires for ever: one that
    waits for nothing, in a state that every action it may fire there leaves
    for such a state again, if it leaves it at all. ``moves`` are the actions
    of each state in the order they are tried: none after one that waits for
    nothing is ever reached."""
    tried: dict[str, list[Move]] = {}
    for state, every in moves.items():
        free = next(
            (at for at, (_name, waits_for_nothing, _to) in enumerate(every) if waits_for_nothing),
            None,
        )
        tried[state] = every if free is None else every[: free + 1]
    stays = {state for state, some in tried.items() if some and some[-1][1]}
    while leaves := {s for s in stays if any(to not in stays for _name, _free, to in tried[s])}:
        stays -= leaves
    reached = [initial]
    for state in reached:
        if state in stays:
            return tried[state][-1][0]
        reached += [to for _n, _f, to in tried.get(state, ()) if to not in reached]
    return None


def _endless_action(meta: Any) -> Any:
    """The action of a node of class ``meta`` that would fire for ever."""

    def free(adef: Any) -> bool:
        reads = adef.consumes if adef.consumes is not None else meta.input_ports
        if reads or adef.guard_fn is not None or _is_a_wrapper(adef.fn):
            return False
        return not _may_end_the_run(_source_of(adef.fn))

    def moves(to: dict[str, str] | None) -> list[Move]:
        some = [adef for adef in in_order if to is None or adef.name in to]
        return [(adef.name, free(adef), "" if to is None else to[adef.name]) for adef in some]

    from wfpy._action_runtime import by_priority

    in_order = by_priority(meta.actions, meta.priority)
    if meta.schedule is None:
        found = fires_for_ever("", {"": moves(None)})
    else:
        by_state = {state: moves(to) for state, to in meta.schedule.by_state.items()}
        found = fires_for_ever(meta.schedule.initial, by_state)
    return next((adef for adef in meta.actions if adef.name == found), None)


def _sends_on_any_output(adef: Any, actions: list[Any]) -> bool:
    """Whether what an action sends is each output port of its class, by its
    return type: a base with none may leave them to the classes made from it."""
    return is_inferred(adef, actions) and not says_nothing(
        inspect.signature(adef.fn).return_annotation
    )


# --- the class ----------------------------------------------------------------


#: What orders a node's actions, and what its firing is in an agent.
_ORDERS = ("Schedule", "Priority")


def _agent_runs_no(owner: str, member: str, what: str, base: str = "") -> Words:
    """The words of what an ``@agent`` class ``owner`` writes that a firing
    of an agent never runs: an ``@action``, a method named ``action`` (an
    action by its name), a ``@guard``, a ``Schedule`` or a ``Priority``,
    ``member`` the name it has; ``base`` the class it is of, where that is
    not ``owner``, whose own nodes may need it."""
    reply = "An agent's firing is its model's reply, which fills every output port."
    if base:
        of = f"{owner}.{member}"
        wrong = {
            "action": f"{of} is an @action of its base {base}, and an agent runs no action",
            "named": f"{of} of its base {base} is an action by its name, and an agent runs none",
            "guard": f"{of} has a @guard of its base {base}, and an agent asks no guard",
        }.get(what, f"{of} of its base {base} orders actions, and an agent has none")
        return (
            wrong,
            f"{reply} Make {owner} from a class that holds only the Ports, not from {base}.",
        )
    if what == "action":
        return (
            f"{owner}.{member} is an @action, and an agent runs no action",
            f"{reply} Take out @action, and do that work in a @task before or after the agent.",
        )
    if what == "named":
        return (
            f"{owner}.{member} is an action by its name, and an agent runs no action",
            f"{reply} Rename the method, or do that work in a @task before or after the agent.",
        )
    if what == "guard":
        return (
            f"{owner}.{member} has a @guard, and an agent asks no guard",
            "An agent fires on every token it is sent. Take out the @guard, or put it on a "
            "@task before the agent.",
        )
    if member == "Priority":
        return (
            f"{owner}.Priority orders actions, and an agent has none",
            f"{reply} Take out the Priority, and put the actions it orders in a @task before "
            "or after the agent.",
        )
    return (
        f"{owner}.{member} orders actions, and an agent has none",
        f"{reply} Take out the {member}; a @task beside the agent can hold states.",
    )


def refuse_agent_members(cls: type) -> None:
    """Refuse ``@agent`` class ``cls`` where it writes what no firing of an
    agent runs: a method with ``@action`` or ``@guard``, one named
    ``action`` (which a task runs as its action), a ``Schedule``, a
    ``Priority``, its own or a base's. Asked before the class is made into a
    task, whose reading of a schedule would refuse it in other words."""
    owner = cls.__name__
    faults: list[Fault] = []
    names = dict.fromkeys(
        name for klass in reversed(cls.__mro__) if klass is not object for name in vars(klass)
    )

    def base_of(name: str) -> str:
        """The class the member of that name is written in, where that is not
        the agent's own."""
        held = next((klass for klass in cls.__mro__ if name in vars(klass)), cls)
        return "" if held is cls else held.__name__

    for name in names:
        if name in _ORDERS:
            continue
        member = inspect.getattr_static(cls, name, None)
        # What the decorators wrote on the function, or on the staticmethod
        # or classmethod an `@action` was put over, never an answer of an
        # object that answers every name.
        holders = [member]
        if isinstance(member, (staticmethod, classmethod)):
            member = member.__func__
            holders.append(member)
        if not callable(member):
            continue
        kept = [getattr(holder, "__dict__", None) for holder in holders]
        marks = {key for held in kept if isinstance(held, dict) for key in held}
        if not any(isinstance(held, dict) for held in kept):
            continue
        at = _place_of(member) or _place_of_class(cls)
        if "_wfpy_action" in marks:
            faults.append(_fault(_agent_runs_no(owner, name, "action", base_of(name)), at))
        elif "_wfpy_guard" in marks:
            faults.append(_fault(_agent_runs_no(owner, name, "guard", base_of(name)), at))
        elif name == "action":
            faults.append(_fault(_agent_runs_no(owner, name, "named", base_of(name)), at))
    for name in _ORDERS:
        given = inspect.getattr_static(cls, name, None)
        if given is not None:
            at = _place_of_class(given) if isinstance(given, type) else _place_of_class(cls)
            faults.append(_fault(_agent_runs_no(owner, name, "order", base_of(name)), at))
    _refuse(faults)


def check_class(cls: type, kind: str) -> None:
    """Refuse class ``cls``, made into a node of ``kind`` (``task``,
    ``streamblocks``, ``source``, ``viewer``), for a rule it alone breaks, and
    warn of what of it a run may never use. An agent and a tool, whose firings
    run no action, are never given here."""
    meta = getattr(cls, "_wfpy_meta", None)
    if meta is None:
        return
    owner = cls.__name__
    if kind == "viewer":
        ports = [attr for attr, pd in meta.ports.items() if pd.direction == "out"]
        if ports:
            _refuse([_fault(_viewer_output(owner, ports), _place_of_class(cls))])
        for adef in meta.actions:
            _warn_at(adef.fn, cls, _never_called(owner, adef.name, "viewer"))
        return
    faults: list[Fault] = []
    for adef in meta.actions:
        at = _place_of(adef.fn)
        for words in _rate_faults(f"{owner}.{adef.name}", adef.consumes, adef.produces):
            faults.append(_fault(words, at))
        none = _sends_none(adef, meta)
        if none is not None and not _is_a_stub(_source_of(adef.fn)):
            faults.append(none)
        if (
            not adef.produces
            and not _sends_on_any_output(adef, meta.actions)
            and returns_a_value(_source_of(adef.fn))
        ):
            faults.append(_fault(_returned_for_nothing(f"{owner}.{adef.name}", adef, meta), at))
    if meta.schedule is not None and meta.schedule.initial not in meta.schedule.by_state:
        states = list(meta.schedule.by_state)
        words = _schedule_start(owner, meta.schedule.initial, states)
        faults.append(_fault(words, _place_of_class(cls)))
    _refuse(faults)
    if kind == "source":
        own = getattr(cls, "action", None)
        if (
            callable(own)
            and not hasattr(own, "_wfpy_action")
            and all(adef.name != "action" for adef in meta.actions)
        ):
            _warn_at(own, cls, _never_called(owner, "action", "source"))
        return
    by_its_name = inferred_action(meta)
    if by_its_name is not None:
        inputs = list(meta.input_ports)
        params = [name for name in inspect.signature(by_its_name.fn).parameters if name != "self"]
        if len(params) < len(inputs):
            sends = list(by_its_name.produces or {})
            _warn_at(by_its_name.fn, cls, unread_inputs_notice(owner, params, inputs, sends))
    for adef in meta.actions:
        if (
            is_inferred(adef, meta.actions)
            and inspect.signature(adef.fn).return_annotation is inspect.Parameter.empty
            and (outputs := _output_ports(meta))
        ):
            consumes = None if adef.consumes is None else list(adef.consumes)
            _warn_at(adef.fn, cls, _not_annotated(f"{owner}.{adef.name}", owner, consumes, outputs))


def _sends_none(adef: Any, meta: Any) -> Fault | None:
    """The fault of an action whose code returns nothing, and that sends on a
    port which does not take ``None``."""
    if not isinstance(adef.produces, dict) or not adef.produces:
        return None
    if not returns_no_value(_source_of(adef.fn)):
        return None
    inferred = is_inferred(adef, meta.actions)
    for name in adef.produces:
        declared = _port(meta, name)
        form = _form_now(declared) if declared is not None else None
        if form is not None and not _port_types.takes(form, None):
            action = f"{meta.name}.{adef.name}"
            reads = bool(meta.input_ports if adef.consumes is None else adef.consumes)
            words = _returns_none(action, name, form, inferred, reads)
            return _fault(words, _place_of(adef.fn))
    return None


def _rate_faults(action: str, consumes: Any, produces: Any) -> list[Words]:
    """What is wrong with the counts of an action, as its keywords give them;
    one that is not given is None."""
    found: list[Words] = []
    for keyword, rates in (("consumes", consumes), ("produces", produces)):
        if rates is not None and not isinstance(rates, dict):
            found.append(_rates_of_no_dict(action, keyword, _a(type(rates).__name__)))
            continue
        for port, count in (rates or {}).items():
            whole = isinstance(count, int) and not isinstance(count, bool)
            if keyword == "consumes" and not (whole and count >= 1):
                found.append(_consumes_count(action, port, count))
            elif keyword == "produces" and not (whole and count == 1):
                found.append(_produces_count(action, port, count))
    return found


def _output_ports(meta: Any) -> list[tuple[str, str]]:
    """The attribute and the name of each port an inferred action sends on,
    in their order (`core._collect_actions`)."""
    return [
        (attr, name) for attr, name, side in rows_of(meta.ports) if port_side(name, side) == "out"
    ]


def _returned_for_nothing(where: str, adef: Any, meta: Any) -> Words:
    inferred = (
        is_inferred(adef, meta.actions)
        and inspect.signature(adef.fn).return_annotation is inspect.Parameter.empty
    )
    consumes = list(adef.consumes) if isinstance(adef.consumes, dict) else None
    outputs = [name for _attr, name in _output_ports(meta)]
    return _no_port_for(where, meta.name, inferred, consumes, outputs)


def _warn_at(fn: Any, owner: type, message: str) -> None:
    """``message`` as a ``UserWarning`` at the first line of ``fn``, counted in
    the registry of the module that line is in (as a port's warning is,
    `types._warn_port_without_direction`)."""
    at = _place_of(fn)
    if at is None:
        warnings.warn(message, UserWarning, stacklevel=4)
        return
    module_name = str(getattr(fn, "__module__", None) or owner.__module__)
    module_globals = getattr(sys.modules.get(module_name), "__dict__", None)
    warnings.warn_explicit(
        message,
        UserWarning,
        at[0],
        at[1],
        module=module_name,
        registry=(
            module_globals.setdefault("__warningregistry__", {})
            if isinstance(module_globals, dict)
            else None
        ),
    )


# --- the node, as it joins a graph -----------------------------------------------


def check_node(meta: Any) -> None:
    """Refuse a node whose class, that of ``meta``, has ports and no action, a
    key of an action that names no port of it, or, for an agent that converses,
    an output port of a type no reply can be. An action that would fire for
    ever, or whose body is left empty, is refused here too: a class made from
    its own may give it a guard, or a body."""
    if "_wfpy_held" in meta.__dict__:
        return  # another node of this class was
    if meta.kind == "agent":
        # Asked again here: an action may be put on the class after it is made.
        refuse_agent_members(meta.cls)
        _refuse(_ports_no_reply_fills(meta))
        return
    facade = (meta.annotations.get("streamblocks") or {}).get("facade")
    if not _runs_its_actions(meta.kind, facade):
        return
    if meta.ports and not meta.actions:
        words = _no_action(meta.name, list(meta.input_ports), list(meta.output_ports))
        _refuse([_fault(words, _place_of_class(meta.cls))])
    ports = rows_of(meta.ports)
    faults: list[Fault] = []
    for adef in meta.actions:
        written_in = next(
            (
                klass.__name__
                for klass in reversed(meta.cls.__mro__)
                for held in vars(klass).values()
                if getattr(getattr(held, "_wfpy_action", None), "fn", None) is adef.fn
            ),
            meta.name,
        )
        for keyword, keys in (("consumes", adef.consumes), ("produces", adef.produces)):
            for words in key_faults(f"{meta.name}.{adef.name}", keyword, keys, ports, written_in):
                faults.append(_fault(words, _place_of(adef.fn), KEY))
        if (
            not adef.produces
            and _sends_on_any_output(adef, meta.actions)
            and returns_a_value(_source_of(adef.fn))
        ):
            words = _returned_for_nothing(f"{meta.name}.{adef.name}", adef, meta)
            faults.append(_fault(words, _place_of(adef.fn)))
        none = _sends_none(adef, meta)
        if none is not None:
            faults.append(none)
    endless = _endless_action(meta)
    if endless is not None:
        words = _never_stops(f"{meta.name}.{endless.name}", meta.schedule is not None)
        faults.append(_fault(words, _place_of(endless.fn)))
    _refuse(faults)
    meta.__dict__["_wfpy_held"] = True


def _converses(transport: Any) -> bool:
    """Whether an agent of this ``transport=`` answers with a reply: not a
    mock, whose values are Python's, nor a generation, which writes files."""
    from wfpy._agent_cli_runtime import TRANSPORT_ALIASES
    from wfpy._generation_runtime import GENERATION_TRANSPORTS

    known = TRANSPORT_ALIASES.get(str(transport or "http").strip().lower(), "mock")
    return known != "mock" and known not in GENERATION_TRANSPORTS


def _ports_no_reply_fills(meta: Any) -> list[Fault]:
    if meta.agent_spec is None:
        return []
    forms = {name: form_of(pd) for name, pd in meta.output_ports.items()}
    held = [(name, form) for name, form in forms.items() if not a_reply_can_be(form)]
    if not held or not _converses(meta.agent_spec.transport):
        return []
    at = _place_of_class(meta.cls)
    return [_fault(_no_reply_is(f"{meta.name}.{name}", form), at) for name, form in held]


#: One value of each kind a JSON reply can hold.
_IN_JSON: tuple[Any, ...] = ("", 0, 0.5, True, [], {})


def a_reply_can_be(form: _port_types.Form) -> bool:
    """Whether an agent's reply, text or JSON, can be a value of ``form``: not
    of a person's own class. A list is given to a tuple's port as a tuple, and
    what is written to a file's port becomes the file."""
    if form.is_open or form.kind == _port_types.RESOURCE:
        return True
    if form.kind == _port_types.UNION:
        return any(a_reply_can_be(member) for member in form.items)
    if form.kind == _port_types.LITERAL:
        return any(isinstance(value, (str, int, float)) for value in form.values)
    return form.cls is tuple or any(_port_types.takes(form, value) for value in _IN_JSON)


# --- the firing ---------------------------------------------------------------


def node_name(actor: Any, plan: Any) -> str:
    """A node as a run's lines name it, under the nested workflows it is in."""
    return "/".join([*getattr(plan, "overlay_path_prefix", []), actor.name])


def _a(noun: str) -> str:
    return f"{'an' if noun[:1].lower() in 'aeiou' else 'a'} {noun}"


def shown(value: Any) -> str:
    """A value, short, as a message says what was given."""
    if isinstance(value, str):
        return f"the text {quoted(shortened(value, 40))}"
    if value is None or isinstance(value, (bool, int, float)):
        return shortened(quoted(value), 40)
    if isinstance(value, Resource):
        path = str(value.path)  # its end says which it is
        return (
            f"the {type(value).__name__} {quoted(path if len(path) <= 60 else '...' + path[-57:])}"
        )
    if isinstance(value, type):
        return f"the class {shortened(value.__name__)}"
    if inspect.isroutine(value) and isinstance(getattr(value, "__name__", None), str):
        return f"the function {shortened(value.__name__)}, not called"
    return _a(shortened(type(value).__name__))


#: A field that is not there.
_GONE: Any = object()


def fields_of(instance: Any, names: Iterable[str] | None = None) -> dict[str, Any]:
    """The fields of a node as they are, those of ``names`` alone if given: to
    be held against what a guard, or an action, leaves (`check_fields`)."""
    held = vars(instance)
    return dict(held) if names is None else {name: held.get(name, _GONE) for name in names}


def _changed(instance: Any, before: dict[str, Any], every: bool) -> list[str]:
    """The fields of ``before``, or with ``every`` any, that hold another
    object now, each put back. wfpy's own are not looked at, nor a value that
    a ``cached_property`` keeps. A value changed in place (a list appended to)
    is the same object, and not seen."""
    now = vars(instance)
    names = [name for name, value in before.items() if now.get(name, _GONE) is not value]
    if every:
        names += [name for name in now if name not in before]
    found: list[str] = []
    for name in names:
        if name.startswith("_wfpy_") or isinstance(
            getattr(type(instance), name, None), functools.cached_property
        ):
            continue
        found.append(name)
        if before.get(name, _GONE) is _GONE:
            now.pop(name, None)
        else:
            now[name] = before[name]
    return found


def put_back(instance: Any, before: dict[str, Any]) -> None:
    """Give a node its fields as they were ``before`` a guard that raised."""
    _changed(instance, before, every=True)


def check_guard(actor: Any, adef: Any, verdict: Any, before: dict[str, Any], plan: Any) -> bool:
    """What the guard of ``adef`` answered: whether the action may fire. It is
    ``True`` or ``False``, Python's or NumPy's, and the guard changed no field
    of its node (``before``: `fields_of` it was called)."""
    where = f"The guard of {node_name(actor, plan)}.{adef.name}"
    changed = _changed(actor.instance, before, every=True)
    if changed:
        fields = listed(f"self.{name}" for name in changed)
        words = (
            f"{where} changed {fields}, and a guard changes nothing",
            "It may be asked many times for one firing. Make the change in the action.",
        )
        raise _broken(words, _place_of(adef.guard_fn) or _place_of(adef.fn))
    if not _port_types.is_bool(verdict):
        words = (
            f"{where} returned {shown(verdict)}, not True or False",
            'Write the test out: len(items) > 0, name != "", found is not None.',
        )
        raise _broken(words, _place_of(adef.guard_fn) or _place_of(adef.fn))
    return bool(verdict)


def check_fields(actor: Any, adef: Any, given: dict[str, Any], plan: Any) -> None:
    """Refuse a firing that gave a parameter of its node another value:
    ``given`` are the parameters (`fields_of`) as the action was called."""
    changed = _changed(actor.instance, given, every=False)
    if changed:
        many = len(changed) > 1
        fields = listed(f"self.{name}" for name in changed)
        words = (
            f"{node_name(actor, plan)}.{adef.name} changed {fields}, "
            f"{'parameters' if many else 'a parameter'} of the node",
            "A parameter keeps the value the node is made with. Keep what changes in a field "
            "with a default: count: int = 0.",
        )
        raise _broken(words, _place_of(adef.fn))


def tokens_of(actor: Any, adef: Any, result: Any, plan: Any) -> dict[str, Any]:
    """The value a firing of ``adef`` that returned ``result`` sends on each
    port it produces: one for each, of the port's type, and none for any
    other. A dict is a map from port to value, a tuple or a list is handed out
    by position to several ports, and any other value goes to each, ``None``
    too, which is what an action that comes to its end returns."""
    where = f"{node_name(actor, plan)}.{adef.name}"
    at = _place_of(adef.fn)
    ports = list(adef.produces or {})
    if not ports:
        if result is not None:
            raise _broken(_returned_for_nothing(where, adef, actor.meta), at)
        return {}
    if isinstance(result, dict):
        given = _by_port_names(actor.meta, adef.produces, result)
        found = _keyed(where, ports, given, _carries_dicts(actor, ports), at)
    elif isinstance(result, (tuple, list)) and len(ports) > 1:
        if len(result) != len(ports):
            values = f"{len(result)} value{'' if len(result) == 1 else 's'}"
            words = (
                f"{where} returned {values} for its {len(ports)} ports "
                f"{listed(ports, show=quoted)}",
                "Return one for each, in that order, or a dict keyed by port.",
            )
            raise _broken(words, at)
        found = dict(zip(ports, result))
    else:
        found = {port: result for port in ports}
    for port, value in found.items():
        declared = _port(actor.meta, port)
        if declared is None or _port_types.takes(form_of(declared), value):
            continue
        form = form_of(declared)
        if value is None:
            reads = bool(actor.in_queues if adef.consumes is None else adef.consumes)
            raise _broken(_returned_none(where, port, form, reads, len(ports) == 1), at)
        words = (
            not_taken(node_name(actor, plan), port, form, value),
            _in_its_place(form, value, where),
        )
        raise _broken(words, at)
    return found


def _in_its_place(form: _port_types.Form, value: Any, where: str) -> str:
    """What to do about ``value``, which a port of type ``form`` does not take.
    A port of the value's own type is no cure for one that has no copy: it
    would be refused there too (`_tokens.TokenNotCopied`)."""
    from wfpy._tokens import A_LIST_OF_IT, TokenNotCopied, sealed  # it imports this module

    try:
        sealed(value, "")
    except TokenNotCopied as exc:
        if exc.instead and (exc.instead != A_LIST_OF_IT or _port_types.takes(form, [])):
            return exc.instead
        return "Return a value of that type."
    return f"Return a value of that type, or declare the port of the type {where} sends."


_NO_VALUE = (
    "A firing sends on every port it produces. Where there may be no value, add a @guard, or "
    "write one action for each case."
)


def _keyed(
    where: str, ports: list[str], given: dict[Any, Any], dicts: bool, at: Place | None
) -> dict[str, Any]:
    """The values of ``given``, a dict an action returned, by port."""
    missing = [port for port in ports if port not in given]
    stray = [key for key in given if key not in ports]
    if missing and len(ports) == 1:
        (port,) = ports
        keys = listed(given, show=quoted)
        instead = "To send the dict itself, return" if dicts else "Return the value itself, or"
        words = (
            f"{where} returned a dict with no value for its port {quoted(port)}",
            f"wfpy reads a returned dict as {{port: value}}, and "
            f"{f'its keys are {keys}' if keys else 'it is empty'}. "
            f"{instead} {{{quoted(port)}: value}}.",
        )
        raise _broken(words, at)
    if stray:
        many = len(stray) > 1
        instead = f" To send a dict, return {{{quoted(ports[0])}: value}}." if dicts else ""
        words = (
            f"{where} returned a value for {listed(stray, show=quoted)}, "
            f"{'which are no ports' if many else 'which is no port'} it sends on",
            "wfpy reads a returned dict as {port: value}, and this action sends on "
            f"{listed(ports, show=quoted)}.{instead}",
        )
        raise _broken(words, at)
    if missing:
        wrong = (
            f"{where} returned no value for its port{'s' if len(missing) > 1 else ''} "
            f"{listed(missing, show=quoted)}"
        )
        raise _broken((wrong, _NO_VALUE), at)
    return {port: given[port] for port in ports}


def _by_port_names(meta: Any, produces: dict[str, int], result: dict[Any, Any]) -> dict[Any, Any]:
    """``result``, a dict an action returned for its ports, keyed by their
    names: a value may be given by the port's attribute too, as a key of
    ``produces`` may (`_action_keys.port_of_key`)."""
    names = {
        attr: pd.name or pd.attr_name
        for attr, pd in getattr(meta, "ports", {}).items()
        if pd.direction != "in"
    }
    return {
        names[key]
        if key not in produces and names.get(key) in produces and names[key] not in result
        else key: value
        for key, value in result.items()
    }


def _port(meta: Any, name: Any) -> Any:
    """The port of class ``meta`` that a key of ``produces`` names; None where
    it names none. One that declares no direction may have the name of an
    input (`_action_keys.port_of_key`)."""
    found = meta.output_ports.get(name)
    if found is None:
        found = meta.ports.get(port_of_key(name, "out", rows_of(meta.ports)))
    return found


def _carries_dicts(actor: Any, ports: list[str]) -> bool:
    """Whether the one port of ``ports`` carries dicts, so that a dict without
    its key may have been meant as the value."""
    declared = _port(actor.meta, ports[0]) if len(ports) == 1 else None
    return declared is not None and _port_types.takes(form_of(declared), {})


def form_of(port: Any) -> _port_types.Form:
    """What the type of ``port``, a `PortDescriptor`, stands for, read once."""
    kept = port.__dict__.get("_wfpy_form")
    if kept is None:
        kept = port.__dict__["_wfpy_form"] = _form_now(port)
    return kept  # type: ignore[no-any-return]


def _form_now(port: Any) -> _port_types.Form:
    """What the type of ``port`` stands for now: while its class is being made,
    a name in a type written as text may be one its module binds further down.
    Such a name is read as a connection reads it (`_port_types.names_where`)."""
    names = _port_types.names_where(port.declared_in)
    return _port_types.read(port.port_type, ext=port.ext, names=names)


def not_taken(node: str, port: str, form: _port_types.Form, value: Any) -> str:
    """A value that is not of its port's type: the port, what it takes, and
    what it was given."""
    takes, given = _type(form), shown(value)
    if given == _a(takes):  # another class of that name
        takes, other = map(shortened, _port_types.said_apart(form, _port_types.read(type(value))))
        given = other if other.startswith("another ") else _a(other)
    return f"{node}.{port} takes {takes}, and was given {given}"


def reply_refused(
    where: str, form: _port_types.Form, value: Any, note: str, asked: int, agent: type
) -> NodeRuleBroken:
    """The error of a firing of ``agent``, its class, whose reply gave the port
    ``where`` a value it does not take, after the model was asked ``asked``
    more times; ``note`` is what is known of how the reply ended."""
    told = f"wfpy told the model so and asked {_again(asked)}. " if asked else ""
    if value is None:
        # A null, which is a token only of a port whose type takes None.
        words = (
            f"{where} takes {_type(form)}, and the agent gave it null{note}",
            f"{told}Say in the prompt what the port gets, or declare it "
            f"{_type(form)} | None to send the null as a token.",
        )
    else:
        words = (
            f"{where} takes {_type(form)}, and the agent gave it {shown(value)}{note}",
            f"{told}Say in the prompt to answer with {_type(form)}, or declare the port of the "
            "type the agent gives.",
        )
    return _broken(words, _place_of_class(agent))


def _again(asked: int) -> str:
    return {1: "again", 2: "again twice"}.get(asked, f"again {asked} times")


def reply_lacks(node: str, ports: list[str], note: str, asked: int, agent: type) -> NodeRuleBroken:
    """The error of a firing of ``agent``, its class, the node ``node``, whose
    reply gave no value for ``ports`` after the model was asked ``asked`` more
    times: a firing of an agent fills every output port. ``note`` is what is
    known of how the reply ended."""
    where = [f"{node}.{port}" for port in ports]
    one = len(where) == 1
    words = (
        f"{listed(where)} {'has' if one else 'have'} no value in the agent's reply{note}",
        (f"wfpy asked the model {_again(asked)}. " if asked else "")
        + "An agent fills every output port at each firing: say in the prompt what "
        + ("the port gets." if one else "each port gets."),
    )
    return _broken(words, _place_of_class(agent))


def reply_names_other(
    node: str, key: str, ports: list[str], note: str, asked: int, agent: type
) -> NodeRuleBroken:
    """The error of a firing of ``agent``, its class, the node ``node``, whose
    reply gave a value for ``key``, none of its output ports ``ports``, after
    the model was asked ``asked`` more times."""
    words = (
        f"{node}'s reply gives {quoted(shortened(key))}, which is not one of its output ports"
        f"{note}",
        (f"wfpy asked the model {_again(asked)}. " if asked else "")
        + f"Its output ports are {listed([quoted(port) for port in ports])}: "
        + "name them in the prompt.",
    )
    return _broken(words, _place_of_class(agent))


def reply_echoes(node: str, note: str, asked: int, agent: type) -> NodeRuleBroken:
    """The error of a firing of ``agent``, its class, the node ``node``, whose
    reply gave back the example of wfpy's request after the model was asked
    ``asked`` more times (`_agent_io_runtime.ReplyEchoesExample`)."""
    words = (
        f"{node}'s reply gives back the example wfpy showed, not values of its own{note}",
        (f"wfpy asked the model {_again(asked)}. " if asked else "")
        + "Say in the prompt what each output port gets.",
    )
    return _broken(words, _place_of_class(agent))


def mock_refused(
    where: str, port: str, form: _port_types.Form, value: Any, given: bool, agent: type
) -> NodeRuleBroken:
    """The error of a firing of a mock, ``agent`` its class, whose value for the
    port ``where`` is not of its type: one ``mock_outputs`` gives, or, for a
    type wfpy cannot make a value of, none."""
    outputs = f"mock_outputs={{{quoted(port)}: ...}}"
    if given and value is None:
        # None is a token only of a port whose type takes it.
        words = (
            f"{where} takes {_type(form)}, and mock_outputs gives it None",
            f"Write a value the port takes, {outputs}, or declare it {_type(form)} | None "
            "to send None as a token.",
        )
    elif given:
        words = (
            f"{where} takes {_type(form)}, and mock_outputs gives it {shown(value)}",
            f"Write a value the port takes: {outputs}.",
        )
    else:
        words = (
            f"{where} takes {_type(form)}, and the mock has none to give",
            f"wfpy makes up a number, a text, a list or a dict, and no {_type(form)}. "
            f"Write one in {outputs}.",
        )
    return _broken(words, _place_of_class(agent))


# --- the source ---------------------------------------------------------------


def static_faults(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]]
) -> list[Fault]:
    """What `check_class` and `check_node` refuse of a node of class
    ``definition`` of the project, a node of ``kind``, each with its file and
    line, read from the source alone, ``ports`` as
    `_project_index.declared_ports` reads them all. Nothing is said of a class
    the source does not wholly tell (`_action_keys._told_whole`), and nothing
    of a value written as an expression."""
    read = _static_actions(index, definition)
    if read is None:
        return []
    chain, actions, unsure = read
    file, node = chain[0]
    of_class = (str(file), node.lineno)
    rows = rows_declared(ports)
    takes_no_none = _static_takes_no_none(index, ports)
    faults: list[Fault] = []
    if kind == "agent":
        faults += static_agent_members(chain, index.tree)[0]
        for words in _static_ports_no_reply_fills(index, node, ports):
            faults.append(_fault(words, of_class))
    elif kind == "viewer":
        outputs = [attr for attr, _name, side in _each_once(rows) if side == "out"]
        if outputs:
            faults.append(_fault(_viewer_output(node.name, outputs), of_class))
    elif _runs_its_actions(kind, _facade(node)):
        alone = None if unsure else len(actions) == 1
        for name, written in actions.items():
            faults += _static_action_faults(node.name, name, written, rows, alone, takes_no_none)
        schedule = _static_schedule(index, chain)
        if isinstance(schedule, _Schedule):
            states = list(dict.fromkeys(state for state, _action, _to in schedule.transitions))
            if schedule.initial not in states:
                words = _schedule_start(node.name, schedule.initial, states)
                faults.append(_fault(words, of_class))
        none = kind != "source" and not actions and not unsure
        if none and rows and _method_named_action(chain) is None:
            sides: dict[str, list[str]] = {"in": [], "out": []}
            for _attr, name, side in _each_once(rows):
                sides[port_side(name, side)].append(name)
            faults.append(_fault(_no_action(node.name, sides["in"], sides["out"]), of_class))
        inferred = _static_inferred(chain, rows) if none else None
        refused = None if inferred is None else _inferred_fault(inferred, takes_no_none)
        if refused is not None:
            faults.append(refused)
        # The order the actions are tried in is not read from a `Priority`.
        ordered = any(
            "Priority" in _names_bound(stmt) for _f, klass in chain for stmt in klass.body
        )
        if schedule is not False and not unsure and not ordered:
            told = schedule if isinstance(schedule, _Schedule) else None
            endless = _static_endless(node.name, actions, inferred, rows, told)
            if endless is not None:
                faults.append(endless)
    # Looked at last: only of a class there is something to say of.
    if faults and all(_told_whole(index.tree(held_in), klass) for held_in, klass in chain):
        return faults
    return []


def static_agent_members(
    chain: list[tuple[Any, ast.ClassDef]], tree_of: Callable[[Any], Any]
) -> tuple[list[Fault], bool]:
    """What `refuse_agent_members` refuses of an ``@agent`` class, read from the
    source: ``chain`` is the class and its bases, each with its file, the
    class first, and ``tree_of`` gives a file's module. The faults, in the
    order a run finds them, and whether the source tells every member a run
    reads: a method under a decorator that is not wfpy's (but a static or a class
    method under wfpy's mark, which a run reads), a name given a value
    that may be a function, or a ``Schedule`` that is no class statement is
    not told."""
    from wfpy._action_keys import _is_a_builtin_kind, _may_be_an_action
    from wfpy._agent_source import wfpy_name

    in_force: dict[str, tuple[Any, ast.stmt, str]] = {}
    owner = chain[0][1].name
    for file, klass in reversed(chain):
        for stmt in klass.body:
            names = (
                [stmt.name]
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef))
                else _names_bound(stmt)
            )
            for name in names:
                # A name keeps its first place, and the class a run finds it in.
                in_force[name] = (file, stmt, "" if klass is chain[0][1] else klass.name)
    faults: list[Fault] = []
    sure = True
    for name, (file, stmt, base) in in_force.items():
        if name in _ORDERS:
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            named = [(wfpy_name(tree_of(file), d), d) for d in stmt.decorator_list]
            words = {word for word, _d in named}
            marks = words & {"action", "guard"}
            # Beside wfpy's marks, a static or class method is read by a run
            # as the marks say (`refuse_agent_members` reads the function in
            # it); a property is no function of the class, and is not read.
            beside = [d for word, d in named if word not in ("action", "guard")]
            at = (str(file), (stmt.decorator_list[0] if stmt.decorator_list else stmt).lineno)
            if marks and all(_a_kind_of_method(d) for d in beside):
                what = "action" if "action" in marks else "guard"
                faults.append(_fault(_agent_runs_no(owner, name, what, base), at))
            elif not all(_is_a_builtin_kind(d) for d in stmt.decorator_list):
                sure = False  # what the decorator makes of it is not known
            elif name == "action" and not _a_property(stmt):
                faults.append(_fault(_agent_runs_no(owner, name, "named", base), at))
        elif isinstance(stmt, ast.ClassDef):
            continue
        else:
            value = getattr(stmt, "value", None)
            if value is not None and _may_be_an_action(tree_of(file), value):
                sure = False
    for name in _ORDERS:
        if name not in in_force:
            continue
        file, stmt, base = in_force[name]
        if isinstance(stmt, ast.ClassDef) and not stmt.decorator_list:
            said = _agent_runs_no(owner, name, "order", base)
            faults.append(_fault(said, (str(file), stmt.lineno)))
        else:
            sure = False
    return faults, sure


def _a_kind_of_method(decorator: ast.expr) -> bool:
    """Whether a decorator is Python's ``staticmethod`` or ``classmethod``,
    whose function a run reads as a method's."""
    return isinstance(decorator, ast.Name) and decorator.id in ("staticmethod", "classmethod")


def _a_property(stmt: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    """Whether a method is made a ``property``, which no task runs as its
    action: it is no function of the class."""
    return any(isinstance(d, ast.Name) and d.id == "property" for d in stmt.decorator_list)


def _static_ports_no_reply_fills(
    index: Any, node: ast.ClassDef, ports: list[dict[str, Any]]
) -> list[Words]:
    """What `_ports_no_reply_fills` says of the ``@agent`` class ``node``,
    whose transport and ports the source writes out."""
    given = next(
        (
            {keyword.arg: keyword.value for keyword in decorator.keywords}
            for decorator in node.decorator_list
            if isinstance(decorator, ast.Call)
        ),
        {},
    )
    transport = given.get("transport", ast.Constant("http"))
    if None in given or not isinstance(transport, ast.Constant):
        return []
    if not _converses(transport.value):
        return []
    said: list[Words] = []
    for port in ports:
        name = str(port["name"])
        if port_side(name, str(port.get("declared") or "")) != "out":
            continue
        written = str(port["type"])
        if _is_text(written) or written.strip() == "None":
            continue  # a run says what a text is, and `Port[None]` has no type
        form = _port_types.read(written, names=type_names(index, str(port["file"])))
        if not a_reply_can_be(form):
            said.append(_no_reply_is(f"{node.name}.{name}", form))
    return said


def type_names(index: Any, file: str | Path) -> Callable[[str], Any]:
    """What a name of a type written in module ``file`` of the project stands
    for (`_port_types.read`'s ``names``), as the types of a connection are read
    (`_connection_rules.name_written`), and for a class of the project that has
    no base, which is nothing but itself, a stand-in of its name. A name that
    a module binds twice, and a class that a decorator may make something else
    of, are not known."""
    from wfpy._agent_source import module_bindings
    from wfpy._project_index import Definition, External

    def times_bound(where: Path, name: str) -> int:
        tree = index.tree(where)
        return 0 if tree is None else len(module_bindings(tree, name))

    def still_a_class(where: Path, decorator: ast.expr) -> bool:
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        first, _, rest = ast.unparse(target).partition(".")
        made_by = index.binding(where, first)
        return isinstance(made_by, External) and (
            made_by.module == "dataclasses" and (made_by.name or rest) == "dataclass"
        )

    def named(name: str) -> Any:
        if times_bound(Path(file), name.partition(".")[0]) > 1:
            raise LookupError(name)
        bound = index.binding(Path(file), name) if name.isidentifier() else None
        if not isinstance(bound, Definition):
            return name_written(index, file, name)
        klass = index.definition_node(bound)
        if (
            not isinstance(klass, ast.ClassDef)
            or klass.keywords
            or klass.bases
            or times_bound(bound.file, bound.name) != 1
            or not all(still_a_class(bound.file, made_by) for made_by in klass.decorator_list)
        ):
            raise LookupError(name)
        made = index.__dict__.setdefault("_wfpy_stand_ins", {})
        return made.setdefault(bound.key(), type(bound.name, (), {}))

    return named


def _each_once(rows: list[PortRow]) -> list[PortRow]:
    """``rows`` with one for each port: a port that two attributes of a class
    hold (``Input = In``) by the first."""
    return list({(name, side): row for row in reversed(rows) for _a, name, side in [row]}.values())[
        ::-1
    ]


#: The first of the ports named that the source shows to take no ``None``, and
#: its type; None where it shows none.
TakesNoNone = Callable[[Iterable[str]], "tuple[str, _port_types.Form] | None"]


def _static_takes_no_none(index: Any, ports: list[dict[str, Any]]) -> TakesNoNone:
    """What a run finds of the output ports of a class, declared as ``ports``
    (`_sends_none`), read from their types as they are written."""
    rows = rows_declared(ports)
    by_attribute = {
        str(attr): port for port in ports for attr in (port["attr"], *(port.get("aliases") or ()))
    }

    def first(names: Iterable[str]) -> tuple[str, _port_types.Form] | None:
        for name in names:
            port = by_attribute.get(str(port_of_key(name, "out", rows)))
            if port is None or _is_text(written := str(port["type"])):
                continue  # what a name in a text stands for is a run's to say
            form = _port_types.read(written, names=type_names(index, str(port["file"])))
            if not _port_types.takes(form, None):
                return name, form
        return None

    return first


def _static_action_faults(
    owner: str,
    name: str,
    written: Written,
    rows: list[PortRow],
    alone: bool | None,
    takes_no_none: TakesNoNone,
) -> list[Fault]:
    """``alone`` is whether the action is the only one of its class, None
    where the class may have another."""
    where, at = f"{owner}.{name}", (written.file, written.line)
    rates: dict[str, Any] = {}
    for keyword, given in written.keywords.items():
        if keyword in ("consumes", "produces"):
            try:
                rates[keyword] = ast.literal_eval(given)
            except (ValueError, TypeError, SyntaxError):
                return []  # written by a name, or worked out
    for keyword, side in (("consumes", "in"), ("produces", "out")):
        if isinstance(rates.get(keyword), dict):
            rates[keyword] = keys_by_name(rates[keyword], side, rows)
    faults = [
        _fault(words, at)
        for words in _rate_faults(where, rates.get("consumes"), rates.get("produces"))
    ]
    for keyword in ("consumes", "produces"):
        for words in key_faults(where, keyword, rates.get(keyword), rows, written.owner):
            faults.append(_fault(words, at, KEY))
    bare = rates.get("consumes") is None and rates.get("produces") is None
    if bare and alone is None:
        return faults  # what it sends is by its return type, if it is alone
    bare = bare and bool(alone)
    outputs = [port for _attr, port, side in _each_once(rows) if port_side(port, side) == "out"]
    returns = getattr(written.fn, "returns", None)
    sends = rates.get("produces") or (bare and not _ast_says_nothing(returns) and outputs)
    if not sends and returns_a_value(written.fn):
        consumes = list(rates["consumes"]) if isinstance(rates.get("consumes"), dict) else None
        words = _no_port_for(where, owner, bare and returns is None, consumes, outputs)
        faults.append(_fault(words, at))
    if isinstance(sends, (dict, list)) and sends and returns_no_value(written.fn):
        if (held := takes_no_none(sends)) is not None:
            inputs = [port for _attr, port, side in rows if port_side(port, side) == "in"]
            reads = bool(inputs if rates.get("consumes") is None else rates["consumes"])
            faults.append(_fault(_returns_none(where, *held, bare, reads), at))
    return faults


def _static_endless(
    owner: str,
    actions: dict[str, Written],
    inferred: _Inferred | None,
    rows: list[PortRow],
    schedule: _Schedule | None,
) -> Fault | None:
    """The fault of an action of a class that would fire for ever, of
    ``actions``, all it has, or of the one wfpy infers."""
    reads_ports = any(port_side(name, side) == "in" for _attr, name, side in rows)
    free: dict[str, bool] = {}
    places: dict[str, Place] = {}
    if inferred is not None:
        method = inferred.method
        guarded = bool(method.decorator_list)
        free["action"] = not inferred.consumes and not guarded and not _may_end_the_run(method)
        places["action"] = inferred.at
    for name, written in actions.items():
        given = written.keywords.get("consumes")
        if _is_none(given):
            reads = reads_ports
        elif isinstance(given, ast.Dict):
            reads = bool(given.keys)
        else:
            return None  # written by a name, or worked out
        guarded = len(getattr(written.fn, "decorator_list", ())) > 1
        free[name] = not reads and not guarded and not _may_end_the_run(written.fn)
        places[name] = (written.file, written.line)
    if schedule is None:
        found = fires_for_ever("", {"": [(name, held, "") for name, held in free.items()]})
    else:
        moves: dict[str, list[Move]] = {}
        for state, action, to in schedule.transitions:
            if action not in free:
                return None
            moves.setdefault(state, []).append((action, free[action], to))
        order = list(free)
        for some in moves.values():
            some.sort(key=lambda move: order.index(move[0]))
        found = fires_for_ever(schedule.initial, moves)
    if found is None:
        return None
    return _fault(_never_stops(f"{owner}.{found}", schedule is not None), places[found])


def _ast_says_nothing(returns: ast.expr | None) -> bool:
    return returns is None or (
        isinstance(returns, ast.Constant) and returns.value in (None, "None")
    )


class _Schedule(NamedTuple):
    """The ``Schedule`` of a class, its own or a base's, as the source writes
    it: its start, and each transition's state, action and next state."""

    initial: str
    transitions: list[tuple[str, str, str]]


def _static_schedule(index: Any, chain: list[tuple[Any, ast.ClassDef]]) -> _Schedule | None | bool:
    """The schedule of a class; None where it has none, and False where the
    source does not tell it: its body does more than give names values that are
    written out, or the class or its module does something else with it."""
    from wfpy._agent_source import _facts

    for file in dict.fromkeys(file for file, _klass in chain):
        tree = index.tree(file)
        read = _facts(tree).read  # once for a module, however many nodes it has
        if "a schedule used" not in read:
            read["a schedule used"] = any(
                isinstance(part, ast.Attribute) and part.attr == "Schedule"
                for part in ast.walk(tree)
            )
        if read["a schedule used"]:
            return False
    for _file, klass in chain:
        held = [stmt for stmt in klass.body if "Schedule" in _names_bound(stmt)]
        if not held:
            continue
        (one, *more) = held
        if more or not isinstance(one, ast.ClassDef):
            return False
        if one.bases or one.keywords or one.decorator_list:
            return False
        given: dict[str, Any] = {}
        for stmt in one.body:
            if isinstance(stmt, ast.Pass) or (
                isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
            ):
                continue
            names, value = _names_bound(stmt), getattr(stmt, "value", None)
            if len(names) != 1 or value is None:
                return False
            try:
                given[names[0]] = ast.literal_eval(value)
            except (ValueError, TypeError, SyntaxError):
                return False
        initial, transitions = given.get("initial"), given.get("transitions")
        if not isinstance(initial, str) or not isinstance(transitions, (list, tuple)):
            return False  # refused in other words, where the class is made
        told: list[tuple[str, str, str]] = []
        for one_of in transitions:
            if not isinstance(one_of, (list, tuple)) or len(one_of) != 3:
                return False
            if not all(isinstance(word, str) and word.strip() for word in one_of):
                return False
            state, action, to = (word.strip() for word in one_of)
            told.append((state, action, to))
        return _Schedule(initial.strip(), told) if initial.strip() else False
    return None


def _method_named_action(chain: list[tuple[Any, ast.ClassDef]]) -> tuple[str, ast.stmt] | None:
    """The last statement of a class, or else of its nearest base, that binds
    the name ``action``, and its file."""
    for file, klass in chain:
        bound = [
            stmt
            for stmt in klass.body
            if (isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name == "action")
            or (
                isinstance(stmt, (ast.Assign, ast.AnnAssign))
                and "action" in {t.id for t in ast.walk(stmt) if isinstance(t, ast.Name)}
            )
        ]
        if bound:
            return str(file), bound[-1]
    return None


class _Inferred(NamedTuple):
    """The method named ``action`` of a class with no ``@action``, from which
    wfpy infers the class's one action."""

    owner: str
    at: Place
    method: ast.FunctionDef
    params: list[str]
    inputs: list[str]
    #: The attribute and the name of each.
    outputs: list[tuple[str, str]]

    @property
    def consumes(self) -> list[str]:
        """The inputs it takes, one for each parameter, by position."""
        return self.inputs[: len(self.params)]


def _static_inferred(
    chain: list[tuple[Any, ast.ClassDef]], rows: list[PortRow]
) -> _Inferred | None:
    found = _method_named_action(chain)
    if found is None:
        return None
    file, method = found
    if not isinstance(method, ast.FunctionDef):
        return None
    rows = _each_once(rows)
    arguments = method.args
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args]]
    if arguments.vararg is not None:
        names.append(arguments.vararg.arg)
    names.extend(a.arg for a in arguments.kwonlyargs)
    if arguments.kwarg is not None:
        names.append(arguments.kwarg.arg)
    return _Inferred(
        chain[0][1].name,
        (file, method.decorator_list[0].lineno if method.decorator_list else method.lineno),
        method,
        [name for name in names if name != "self"],
        [name for _attr, name, side in rows if port_side(name, side) == "in"],
        [(attr, name) for attr, name, side in rows if port_side(name, side) == "out"],
    )


def _inferred_fault(read: _Inferred, takes_no_none: TakesNoNone) -> Fault | None:
    """What a run refuses of the action wfpy infers: it returns a value, and
    sends nothing, for want of a return type or of an output port; or it says
    a return type, and returns nothing for a port that takes no ``None``."""
    if read.outputs and not _ast_says_nothing(read.method.returns):  # it sends on each
        held = takes_no_none(name for _attr, name in read.outputs)
        if held is None or not returns_no_value(read.method):
            return None
        words = _returns_none(f"{read.owner}.action", *held, True, bool(read.consumes))
        return _fault(words, read.at)
    if not returns_a_value(read.method):
        return None
    words = _no_port_for(
        f"{read.owner}.action",
        read.owner,
        read.method.returns is None,
        read.consumes,
        [name for _attr, name in read.outputs],
    )
    return _fault(words, read.at)


def _tells_its_actions(read: ActionsRead, kind: str, ports: list[dict[str, Any]]) -> bool:
    """Whether the source says which actions a node of ``kind`` fires by, and
    holds to an order and a direction of its ``ports``."""
    if read.unsure or kind not in ("task", "streamblocks"):
        return False
    owners = {str(port.get("owner") or "") for port in ports}
    return (
        _runs_its_actions(kind, _facade(read.chain[0][1]))
        and len(owners) <= 1
        and all(port.get("declared") for port in ports)
    )


def _inferred_of(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]]
) -> _Inferred | None:
    """The method that wfpy infers the one action of a node of class
    ``definition`` of the project from; None where it infers none, and where
    the source does not say what a run would read."""
    read = _static_actions(index, definition)
    if read is None or read.actions or not _tells_its_actions(read, kind, ports):
        return None
    return _static_inferred(read.chain, rows_declared(ports))


#: The codes of the two warnings of an action wfpy infers.
READS_LESS, NO_OUTPUT = "inferred_action_reads_less", "inferred_action_without_output"


def static_warnings(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]]
) -> list[Fault]:
    """The warnings `check_class` gives class ``definition`` of the project of
    an action wfpy infers, each with its code and its place, read from the
    source; none where the source does not say what the runtime would read (a
    base or a port that is not followed)."""
    inferred = _inferred_of(index, definition, kind, ports)
    if inferred is not None:
        return _inferred_warnings(inferred, _static_takes_no_none(index, ports))
    read = _static_actions(index, definition)
    if read is None or len(read.actions) != 1 or not _tells_its_actions(read, kind, ports):
        return []
    ((name, written),) = read.actions.items()
    rows = _each_once(rows_declared(ports))
    outputs = [(attr, port) for attr, port, side in rows if port_side(port, side) == "out"]
    if (
        {"consumes", "produces"} & set(written.keywords)
        or not isinstance(written.fn, ast.FunctionDef)
        or written.fn.returns is not None
        or returns_a_value(written.fn)
        or not outputs
    ):
        return []
    owner = read.chain[0][1].name
    said = _not_annotated(f"{owner}.{name}", owner, None, outputs)
    return [Fault(said, (written.file, written.line), NO_OUTPUT)]


def _inferred_warnings(read: _Inferred, takes_no_none: TakesNoNone) -> list[Fault]:
    if _inferred_fault(read, takes_no_none) is not None:
        return []  # refused before it is warned of
    found: list[Fault] = []
    if len(read.params) < len(read.inputs):
        silent = _ast_says_nothing(read.method.returns)
        sends = [] if silent else [name for _attr, name in read.outputs]
        said = unread_inputs_notice(read.owner, read.params, read.inputs, sends)
        found.append(Fault(said, read.at, READS_LESS))
    if read.method.returns is None and read.outputs:
        said = _not_annotated(f"{read.owner}.action", read.owner, read.consumes, read.outputs)
        found.append(Fault(said, read.at, NO_OUTPUT))
    return found
