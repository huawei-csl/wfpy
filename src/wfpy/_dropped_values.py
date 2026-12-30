"""What wfpy says of a value an actor's code returns that would go nowhere,
and of code of an actor that is never called.

A task's action sends what it returns on the ports its ``produces`` names,
by rules a person may not know: an action wfpy infers from a method named
``action`` produces nothing without the method's return annotation, a dict
returned is a map from port to value, a tuple for several ports is handed
out by position, a guard is read as Python reads a condition, a firing
sends one token a port whatever the count. None of these is refused: each
is said, where the class is made when the class alone shows it (a Python
warning at the line of the method, as a port without a direction is) and
at the firing otherwise (one ``[wfpy][task]`` line the first time an action
of a node gives cause in a run).

The texts are made here, once: the runtime's warning, the sidecar's notice
on a node (`inferred_action_notice`, `unread_inputs_notice` and
`nothing_carried_notice`, read from the source by `static_inferred_action`) and
the run's lines."""

from __future__ import annotations

import ast
import inspect
import sys
import warnings
from typing import Any

from wfpy._stdio_runtime import say


def _listed(items: list[str]) -> str:
    if len(items) <= 1:
        return "".join(items)
    return ", ".join(items[:-1]) + " and " + items[-1]


def _rates(rates: dict[str, int]) -> str:
    return "{" + ", ".join(f'"{name}": {count}' for name, count in rates.items()) + "}"


# --- the class ------------------------------------------------------------


def inferred_action_notice(
    owner: str, consumes: dict[str, int], outputs: list[tuple[str, str]]
) -> str:
    """What wfpy says of class ``owner`` whose only action is the one it
    infers from a method named ``action`` with no return annotation, while
    the class has the output ports ``outputs`` (attribute, port name):
    the action produces nothing, so what the method returns is dropped.
    ``consumes`` is the action's, as wfpy infers it."""
    ports = [f"{owner}.Ports.{attr}" for attr, _name in outputs]
    return (
        f"{owner}.action has no return annotation, so the action wfpy infers from it "
        f"produces nothing, and a value it returns is dropped: {_listed(ports)} "
        f"{'is' if len(ports) == 1 else 'are'} never written. "
        + _inferred_remedy(consumes, outputs)
    )


def _inferred_remedy(consumes: dict[str, int], outputs: list[tuple[str, str]]) -> str:
    produces = {name: 1 for _attr, name in outputs}
    return (
        "Write the type it returns on the method (def action(...) -> T:), or declare "
        f"the action: @action(consumes={_rates(consumes)}, produces={_rates(produces)})."
    )


def unread_inputs_notice(
    owner: str, params: list[str], inputs: list[str], outputs: list[str]
) -> str:
    """What wfpy says of class ``owner`` whose only action is the one it
    infers from a method named ``action`` with fewer parameters, ``params``,
    than the class has input ports (``inputs``, in the order they are
    declared): the action takes one input for each parameter, by position, so
    the others are never read, and a parameter may have another input than
    the one of its name."""
    left = [repr(name) for name in inputs[len(params) :]]
    one = len(left) == 1
    waits = [
        f"its parameter {param!r} waits for {name!r}"
        for param, name in zip(params, inputs)
        if param != name
    ]
    why = _listed(waits) or f"it has no parameter for {'it' if one else 'them'}"
    consumes = dict.fromkeys(params if set(params) <= set(inputs) else inputs[: len(params)], 1)
    asked = f"@action(consumes={_rates(consumes)}, produces={_rates(dict.fromkeys(outputs, 1))})"
    return (
        f"{owner}.action never reads the input{'' if one else 's'} {_listed(left)}: {why}. "
        "wfpy gives the parameters the inputs in the order the class declares them. "
        f"Write a parameter for each input, or say which it reads: {asked}."
    )


def nothing_carried_notice(
    producer: str, port: str, to: str, owner: str, outputs: list[str]
) -> str:
    """What wfpy says of a ``connect()`` out of the input port ``port`` of
    class ``owner``, whose action it infers: the action gives its value to
    the ports ``outputs`` (attributes) alone. ``producer`` and ``to`` are the
    ends as they are written (``t.Report``, ``"S"``). The runtime's warning
    and the sidecar's are this one text."""
    node = producer.rpartition(".")[0]
    others = [f"{node}.{attr}" for attr in outputs]
    return (
        f"{producer} gives {to} nothing: {port!r} is an input of {owner}. "
        f"What {owner}.action returns goes to its output ports. "
        + (
            f"Connect {' or '.join(others)} instead."
            if others
            else f"{owner} has none: declare one."
        )
    )


def _produces_count_notice(owner: str, action: str, port: str, count: int) -> str:
    return (
        f'{owner}.{action}: produces={{"{port}": {count}}} asks for {count} '
        f"token{'' if count == 1 else 's'} on {port} at each firing, and wfpy sends one: "
        "a firing sends one token on each port it produces, whatever the count "
        "(a returned list is one token). Write 1."
    )


def _never_called_notice(owner: str, method: str, kind: str) -> str:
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


def warn_at_the_action(fn: Any, owner: type, message: str) -> None:
    """``message`` as a ``UserWarning`` at the first line of ``fn``, counted in
    the registry of the module that line is in (as a port's warning is,
    `types._warn_port_without_direction`)."""
    code = getattr(inspect.unwrap(fn), "__code__", None) if callable(fn) else None
    if code is None:
        warnings.warn(message, UserWarning, stacklevel=4)
        return
    module_name = str(getattr(fn, "__module__", None) or owner.__module__)
    module_globals = getattr(sys.modules.get(module_name), "__dict__", None)
    warnings.warn_explicit(
        message,
        UserWarning,
        code.co_filename,
        code.co_firstlineno,
        module=module_name,
        registry=(
            module_globals.setdefault("__warningregistry__", {})
            if isinstance(module_globals, dict)
            else None
        ),
    )


def inferred_action(meta: Any) -> Any:
    """The action wfpy infers for the class of ``meta`` from a method named
    ``action``; None where the class has one of its own, or none."""
    if meta.kind in ("source", "viewer", "agent", "tool") or len(meta.actions) != 1:
        return None
    (adef,) = meta.actions
    return None if adef.name != "action" or hasattr(adef.fn, "_wfpy_action") else adef


def say_of_the_class(cls: type, kind: str) -> None:
    """Warn of what class ``cls``, made into a node of ``kind`` (``task``,
    ``streamblocks``, ``source``, ``viewer``), drops or never calls. Nothing
    for a class that drops nothing: an agent and a tool, whose firings run
    no action, are never given here."""
    meta = getattr(cls, "_wfpy_meta", None)
    if meta is None:
        return
    owner = cls.__name__
    if kind == "viewer":
        for adef in meta.actions:
            warn_at_the_action(adef.fn, cls, _never_called_notice(owner, adef.name, "viewer"))
        return
    if kind == "source":
        own = getattr(cls, "action", None)
        if (
            callable(own)
            and not hasattr(own, "_wfpy_action")
            and all(adef.name != "action" for adef in meta.actions)
        ):
            warn_at_the_action(own, cls, _never_called_notice(owner, "action", "source"))
    for adef in meta.actions:
        for port, count in (adef.produces or {}).items():
            if count != 1:
                warn_at_the_action(
                    adef.fn, cls, _produces_count_notice(owner, adef.name, port, count)
                )
    adef = inferred_action(meta) if kind != "source" else None
    if adef is None:
        return
    signature, inputs = inspect.signature(adef.fn), list(meta.input_ports)
    params = [name for name in signature.parameters if name != "self"]
    if len(params) < len(inputs):
        notice = unread_inputs_notice(owner, params, inputs, list(adef.produces))
        warn_at_the_action(adef.fn, cls, notice)
    if signature.return_annotation is not inspect.Parameter.empty:
        return  # `-> None`: the method says it returns nothing.
    outputs = list(meta.output_ports.values())
    if not outputs:
        return
    notice = inferred_action_notice(
        owner,
        dict(adef.consumes or {}),
        [(pd.attr_name, pd.name or pd.attr_name) for pd in outputs],
    )
    warn_at_the_action(adef.fn, cls, notice)


# --- the source -----------------------------------------------------------


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Name):
        return target.id
    if isinstance(target, ast.Attribute):
        return target.attr
    return ""


def _chain(index: Any, definition: Any, node: ast.ClassDef) -> list[ast.ClassDef] | None:
    """``node`` and its bases, depth first, each followed to a class of the
    project; ``None`` when a base is not (the runtime reads them all)."""
    from wfpy._project_index import Definition

    chain = [node]
    for base in node.bases:
        if isinstance(base, ast.Name) and base.id == "object":
            continue
        if not isinstance(base, ast.Name) or len(chain) > 8:
            return None
        bound = index.binding(definition.file, base.id)
        base_node = index.definition_node(bound) if isinstance(bound, Definition) else None
        if not isinstance(base_node, ast.ClassDef):
            return None
        inherited = _chain(index, bound, base_node)
        if inherited is None:
            return None
        chain.extend(inherited)
    return chain


def static_inferred_action(
    index: Any,
    definition: Any,
    kind: str,
    ports: list[dict[str, object]],
) -> list[tuple[str, str, int]]:
    """The notices `say_of_the_class` gives class ``definition`` of the
    project of the action wfpy infers, each with its code and the line it
    gives it at, read from the source alone, with ``ports`` as
    `_project_index.declared_ports` reads them; none where the source does
    not say what the runtime would read (a base or a port that is not
    followed)."""
    method = _static_method(index, definition, kind)
    if method is None or not _told_ports(ports):
        return []
    inputs = [port for port in ports if port["direction"] == "in"]
    outputs = [port for port in ports if port["direction"] == "out"]
    arguments = method.args
    names = [a.arg for a in [*arguments.posonlyargs, *arguments.args]]
    if arguments.vararg is not None:
        names.append(arguments.vararg.arg)
    names.extend(a.arg for a in arguments.kwonlyargs)
    if arguments.kwarg is not None:
        names.append(arguments.kwarg.arg)
    params = [name for name in names if name != "self"]
    owner = definition.name
    line = method.decorator_list[0].lineno if method.decorator_list else method.lineno
    found: list[tuple[str, str, int]] = []
    if len(params) < len(inputs):
        gives = method.returns is not None and not _is_none(method.returns)
        notice = unread_inputs_notice(
            owner,
            params,
            [str(port["name"]) for port in inputs],
            [str(port["name"]) for port in outputs] if gives else [],
        )
        found.append(("inferred_action_reads_less", notice, line))
    if outputs and method.returns is None:
        notice = inferred_action_notice(
            owner,
            {str(port["name"]): 1 for port, _param in zip(inputs, params)},
            [(str(port["attr"]), str(port["name"])) for port in outputs],
        )
        found.append(("inferred_action_without_output", notice, line))
    return found


def _told_ports(ports: list[dict[str, object]]) -> bool:
    """Whether the source holds to an order and a direction for ``ports``."""
    owners = {str(port.get("owner") or "") for port in ports}
    return len(owners) <= 1 and all(port.get("declared") for port in ports)


def _is_none(annotation: ast.expr) -> bool:
    return isinstance(annotation, ast.Constant) and annotation.value is None


def static_inputs_given_out(
    index: Any, definition: Any, kind: str, ports: list[dict[str, object]]
) -> dict[str, tuple[str, list[str]]]:
    """The input ports, by their attributes, that a `connect()` out of
    carries nothing from, since wfpy infers the action of class
    ``definition``: each with its name and the attributes of the class's
    outputs, for `nothing_carried_notice`."""
    if not _told_ports(ports) or _static_method(index, definition, kind) is None:
        return {}
    outputs = {str(port["name"]): str(port["attr"]) for port in ports if port["direction"] == "out"}
    return {
        str(port["attr"]): (str(port["name"]), list(outputs.values()))
        for port in ports
        if port.get("declared") == "in" and port["name"] not in outputs
    }


def _static_method(index: Any, definition: Any, kind: str) -> ast.FunctionDef | None:
    """The method ``action`` that wfpy infers the action of class
    ``definition`` from; ``None`` where it infers none, and where the source
    does not tell."""
    node = index.definition_node(definition)
    if not isinstance(node, ast.ClassDef):
        return None
    if kind == "streamblocks":
        for decorator in node.decorator_list:
            if _decorator_name(decorator) == "streamblocks" and isinstance(decorator, ast.Call):
                for keyword in decorator.keywords:
                    if keyword.arg == "facade" and not (
                        isinstance(keyword.value, ast.Constant) and keyword.value.value == "design"
                    ):
                        return None
    elif kind != "task":
        return None
    chain = _chain(index, definition, node)
    if chain is None:
        return None
    for klass in chain:
        for stmt in klass.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(
                _decorator_name(d) == "action" for d in stmt.decorator_list
            ):
                return None  # an action of its own: nothing is inferred.
    for klass in chain:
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
            last = bound[-1]
            return last if isinstance(last, ast.FunctionDef) else None
    return None


# --- the firing -----------------------------------------------------------


def _say_once(actor: Any, plan: Any, action: str, kind: str, text: str) -> None:
    """``[wfpy][task] <node>.<action> <text>``, the first time in a run an
    action of ``actor`` gives cause of ``kind``: an action that drops a value
    at every firing says it once. The form and the rule of the run's other
    lines of an action's result."""
    said: set[tuple[str, str]] = actor.__dict__.setdefault("said_dropped_values", set())
    if (kind, action) in said:
        return
    said.add((kind, action))
    name = "/".join([*getattr(plan, "overlay_path_prefix", []), actor.name])
    say(f"[wfpy][task] {name}.{action} {text}", flush=True)


def _inferred(adef: Any) -> bool:
    return adef.name == "action" and not hasattr(adef.fn, "_wfpy_action")


def _named(ports: list[str]) -> str:
    return ", ".join(repr(port) for port in ports)


def say_of_a_result(actor: Any, adef: Any, result: Any, plan: Any) -> None:
    """Say what of ``result``, returned by a firing of ``adef``, goes to no
    port: all of it when the action produces nothing, the keys of a dict
    (read as a port map) that name no port it produces, the values of a
    tuple past its ports, or the ports a short one leaves without a token."""
    if result is None or adef.produces is None:
        return
    produces = list(adef.produces)
    if not produces:
        if not getattr(actor.meta, "output_ports", None):
            return  # a sink: nothing could receive it.
        if _inferred(adef):
            why = (
                f"{actor.meta.name}.action has no return annotation, so the action wfpy "
                "infers from it produces no token. "
                + _inferred_remedy(
                    dict(adef.consumes or {}),
                    [
                        (pd.attr_name, pd.name or pd.attr_name)
                        for pd in actor.meta.output_ports.values()
                    ],
                )
            )
        else:
            why = (
                "the action produces no token (produces={}). Name its port in produces, "
                "or return None."
            )
        _say_once(
            actor, plan, adef.name, "nowhere", f"returned a value, and emitted nothing: {why}"
        )
        return
    if isinstance(result, dict):
        stray = [key for key in result if key not in adef.produces]
        if not stray or (len(produces) == 1 and produces[0] not in result):
            # A dict with no key of an action's only port emitted nothing at
            # all, which the line of a dict without its port says.
            return
        one = len(stray) == 1
        advice = "Key each value by the name of its port."
        if len(produces) == 1 and _carries_dicts(actor, produces[0]):
            # The dict may have been meant as the token itself, as the line
            # of a dict without its port's key says it.
            advice = f"To send a dict through {produces[0]!r}, return {{{produces[0]!r}: value}}."
        _say_once(
            actor,
            plan,
            adef.name,
            "keys",
            f"returned a dict, which wfpy reads as a port map, and its key"
            f"{'' if one else 's'} {_named(stray)} name{'s' if one else ''} no port it "
            f"produces ({_named(produces)}), so {'its value' if one else 'their values'} "
            f"went nowhere. {advice}",
        )
        return
    if isinstance(result, (tuple, list)) and len(produces) > 1 and len(result) != len(produces):
        given = f"{len(result)} value{'' if len(result) == 1 else 's'}"
        if len(result) > len(produces):
            extra = len(result) - len(produces)
            lost = f"the {'value' if extra == 1 else f'{extra} values'} past them went nowhere"
        else:
            left = produces[len(result) :]
            lost = f"{_named(left)} received no token"
        _say_once(
            actor,
            plan,
            adef.name,
            "positions",
            f"returned a {type(result).__name__} of {given} for its {len(produces)} output "
            f"ports ({_named(produces)}), handed out by position, so {lost}. Return a dict "
            "keyed by port.",
        )


def _carries_dicts(actor: Any, port: str) -> bool:
    """Whether ``actor``'s output port ``port`` carries dicts."""
    from wfpy._action_runtime import _holds_dicts

    declared = (getattr(getattr(actor, "meta", None), "output_ports", None) or {}).get(port)
    return declared is not None and _holds_dicts(declared.port_type)


def _true_by_its_type(value: Any) -> bool:
    """Whether ``value`` is true whatever it holds: its type says no truth
    of its own (no ``__bool__``, no ``__len__``), as a coroutine, a
    generator, a function or a method not called, a plain object."""
    kind = type(value)
    return not hasattr(kind, "__bool__") and not hasattr(kind, "__len__")


def say_of_a_guard(actor: Any, adef: Any, verdict: Any, plan: Any) -> None:
    """A guard is read by its truth, as Python's ``if`` reads it: a value
    whose type says its own truth (a bool, None, a number, a text, a
    container, anything with ``__bool__`` or ``__len__``: ``return
    self._queue``) is not said. Said is only a value that is true whatever
    it holds, which lets the action fire every time: a guard made a
    coroutine (never awaited), a generator (never run), a function returned
    instead of called, a plain object."""
    if not _true_by_its_type(verdict):
        return
    _say_once(
        actor,
        plan,
        adef.name,
        "guard",
        f"has a guard that returned a {type(verdict).__name__}, which is true whatever it "
        "holds, so the action fires every time: a guard is read by its truth, and is not "
        "awaited, iterated or called. Return a value whose truth says whether it fires.",
    )
