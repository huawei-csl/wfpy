"""The keys of an action's ``consumes`` and ``produces``, and which port each
names.

A key is the port's name or the attribute that declares it (``X`` or ``A`` of
``A = Port[str](name="X")``). A class may have an action whose keys name ports
only a subclass declares, or only its base, so nothing is said of a key where
the class is made: a node, whose class is the one that runs, is warned of when
it is put into a graph (`check_node`, from `graph.WorkflowGraph.register_actor`),
and in the same words by the sidecar's drawing (`static_key_faults`). A key
stops no build: the node's other actions fire."""

from __future__ import annotations

import ast
from typing import Any, Iterable

from wfpy.types import port_side_by_name

CODE = "action_key"

#: A port as a key is held to: its attribute, its name, and its direction as
#: the class states it (`in`, `out`, or anything else for none).
PortRow = tuple[str, str, str]


def port_of_key(key: Any, side: str, ports: Iterable[PortRow]) -> str | None:
    """The attribute of the port a key of an action's ``consumes`` (``side``
    ``in``) or ``produces`` (``out``) names, of ``ports``: by the port's name
    first, as wfpy reads it in every version, then by its attribute. A port
    of no stated direction may be on either side, and is asked last where its
    name puts it on the other. None where no port of that side has either
    word."""
    given = list(ports)
    there = [port for port in given if port[2] == side]
    either = [port for port in given if port[2] not in ("in", "out")]
    by_name = [port for port in either if port_side_by_name(port[1]) == side]
    for among in ([*there, *by_name], either):
        for word in (1, 0):
            for port in among:
                if port[word] == key:
                    return port[0]
    return None


def name_in(word: str, ports: dict[str, Any]) -> str:
    """The name of the port ``word`` stands for among ``ports``, those of one
    side (``TaskMeta.input_ports``, ``output_ports``): its name, else an
    attribute that holds it. A word of neither is given back."""
    if word in ports:
        return word
    held = (name for name, pd in ports.items() if word in (pd.attr_name, *pd.aliases))
    return next(held, word)


def keys_by_name(keys: dict[str, int], side: str, ports: list[PortRow]) -> dict[str, int]:
    """``keys`` of an action, each the name of its port, which its queues
    have. One that names no port is kept as it is written, and so is the
    second of two that name one port (the one that is its name has it):
    `key_faults` says both."""
    names = {attr: name for attr, name, _direction in ports}
    named: dict[str, int] = {}
    for key, count in keys.items():
        attr = port_of_key(key, side, ports)
        name = key if attr is None else names[attr]
        taken = name in named or (name != key and name in keys)
        named[key if taken else name] = count
    return named


def key_faults(
    action: str, keyword: str, keys: Any, ports: list[PortRow], written_in: str
) -> list[str]:
    """What is wrong with ``keys``, the ``keyword`` (``consumes``,
    ``produces``) of ``action`` (``Up.go``) as `keys_by_name` gives them, for
    a node whose class has ``ports``, a sentence for each. ``written_in`` is
    the class whose body has the action, a base of the node's or itself."""
    if not isinstance(keys, dict):
        return []
    side = "in" if keyword == "consumes" else "out"
    names = {attr: name for attr, name, _direction in ports}
    owner = action.split(".", 1)[0]
    # An action that waits for such a key never fires; one that gives such a
    # key fires, and its other ports are served.
    so = f"{action} can never fire" if keyword == "consumes" else action
    of = f" The action is written in {written_in}." if written_in != owner else ""
    found: list[str] = []
    for key, count in keys.items():
        attr = port_of_key(key, side, ports)
        if attr is None:
            text = _names_none(action, keyword, key, count, ports)
        elif names[attr] != key:
            text = (
                f"{so}: {keyword} names the port {names[attr]!r} twice, as "
                f"{names[attr]!r} and as {key!r}. Write it once."
            )
        else:
            continue
        found.append(text + of)
    return found


def _names_none(action: str, keyword: str, key: Any, count: Any, ports: list[PortRow]) -> str:
    side, kind, other = (
        ("in", "input", "output") if keyword == "consumes" else ("out", "output", "input")
    )
    owner = action.split(".", 1)[0]
    words: dict[str, list[str]] = {}
    for attr, name, direction in ports:
        if (direction if direction in ("in", "out") else port_side_by_name(name)) == side:
            others = words.setdefault(name, [])
            if attr != name:
                others.append(attr)
    could = [
        repr(name) + (f" (or {' or '.join(map(repr, others))})" if others else "")
        for name, others in words.items()
    ]
    if not could:
        hint = f"{owner} has no {kind} port: declare one in its class Ports"
    elif len(could) == 1:
        hint = f"Its {kind} port is {could[0]}"
    else:
        hint = f"Its {kind} ports are {', '.join(could[:-1])} and {could[-1]}"
    named = any(key in port[:2] for port in ports)
    if keyword == "consumes":
        if named:
            # A connection into an output is one a run takes, and then it fires.
            return f"{action} may never fire: {key!r} is an output port of {owner}. {hint}."
        return f"{action} can never fire: {owner} has no port {key!r}. {hint}."
    what = f"an {other} port of {owner}" if named else f"no port of {owner}"
    return f"{action}: {keyword}={{{key!r}: {count!r}}} names {what}. {hint}."


def rows_of(ports: dict[str, Any]) -> list[PortRow]:
    """The ports of a task's ``TaskMeta`` as keys are held to them."""
    return [(attr, pd.name or pd.attr_name, pd.direction) for attr, pd in ports.items()]


def rows_declared(ports: list[dict[str, Any]]) -> list[PortRow]:
    """The same of the ports the source declares
    (`_project_index.declared_ports`), one for each attribute of a port."""
    return [
        (str(attr), str(port["name"]), str(port.get("declared") or ""))
        for port in ports
        for attr in (port["attr"], *(port.get("aliases") or ()))
    ]


def _runs_its_actions(kind: str, facade: Any) -> bool:
    """Whether a node of ``kind`` fires by its class's actions
    (`runner._dispatch_step`)."""
    return kind in ("internal", "task", "source") or (
        kind == "streamblocks" and facade != "instance"
    )


def check_node(meta: Any) -> None:
    """Warn of each key of an action that names no port of the class of
    ``meta``, that of a node, at the line of the action: once a class, as
    Python counts a warning of one text and line. The run goes on."""
    facade = (meta.annotations.get("streamblocks") or {}).get("facade")
    if not _runs_its_actions(meta.kind, facade):
        return
    from wfpy._dropped_values import warn_at_the_action

    ports = rows_of(meta.ports)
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
            for fault in key_faults(f"{meta.name}.{adef.name}", keyword, keys, ports, written_in):
                warn_at_the_action(adef.fn, meta.cls, fault)


def static_key_faults(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]]
) -> list[tuple[str, str, int]]:
    """What `check_node` says of a node of class ``definition`` of the
    project, with the file and the line of the action, read from the source
    alone, ``ports`` as `_project_index.declared_ports` reads them all. Of an
    action the source does not tell (one of a base that is not followed, or
    of two bases, one under another decorator, keys that are no literals)
    nothing is said."""
    from wfpy._project_index import Definition

    rows = rows_declared(ports)
    chain: list[tuple[str, ast.ClassDef]] = []
    at = definition
    while True:
        node = index.definition_node(at)
        if not isinstance(node, ast.ClassDef) or len(chain) > 8:
            break
        chain.append((str(at.file), node))
        # A class's own actions stand whatever its bases have.
        if len(node.bases) != 1 or not isinstance(node.bases[0], ast.Name):
            break
        at = index.binding(at.file, node.bases[0].id)
        if not isinstance(at, Definition):
            break
    if not chain:
        return []
    owner = chain[0][1]
    if not _runs_its_actions(kind, _facade(owner)):
        return []
    actions: dict[str, tuple[str, str, int, dict[str, Any]]] = {}
    for file, klass in reversed(chain):
        own: dict[str, tuple[str, str, int, dict[str, Any]]] = {}
        for stmt in klass.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                own.pop(stmt.name, None)
                by_word = {_word(decorator): decorator for decorator in stmt.decorator_list}
                if "action" in by_word:
                    # Under a decorator that is not wfpy's, what it is is not known.
                    told = (
                        _keywords(by_word["action"]) if set(by_word) <= {"action", "guard"} else {}
                    )
                    own[stmt.name] = (klass.name, file, by_word["action"].lineno, told)
            elif isinstance(stmt, ast.Assign):
                for target in stmt.targets:
                    if isinstance(target, ast.Name):
                        own.pop(target.id, None)
        actions.update(own)
    found: list[tuple[str, str, int]] = []
    for name, (written_in, file, line, given) in actions.items():
        for keyword, side in (("consumes", "in"), ("produces", "out")):
            keys = _literal_keys(given.get(keyword))
            if keys is not None:
                named = keys_by_name(keys, side, rows)
                where = f"{owner.name}.{name}"
                found.extend(
                    (f, file, line) for f in key_faults(where, keyword, named, rows, written_in)
                )
    return found


def _word(decorator: ast.expr) -> str:
    target = decorator.func if isinstance(decorator, ast.Call) else decorator
    if isinstance(target, ast.Attribute):
        return target.attr
    return target.id if isinstance(target, ast.Name) else ""


def _keywords(call: ast.expr) -> dict[str, ast.expr]:
    given = call.keywords if isinstance(call, ast.Call) else []
    return {keyword.arg: keyword.value for keyword in given if keyword.arg}


def _facade(node: ast.ClassDef) -> Any:
    """The ``facade`` a class's ``@streamblocks`` writes: one it writes by a
    name is taken for the kind that runs no action, of which nothing is said."""
    for decorator in node.decorator_list:
        if _word(decorator) == "streamblocks":
            facade = _keywords(decorator).get("facade")
            if facade is None:
                return None
            return facade.value if isinstance(facade, ast.Constant) else "instance"
    return None


def _literal_keys(value: ast.expr | None) -> dict[str, int] | None:
    """The keys a dict display writes, all of them strings; else None."""
    if not isinstance(value, ast.Dict):
        return None
    keys: dict[str, int] = {}
    for key, count in zip(value.keys, value.values):
        if not (isinstance(key, ast.Constant) and isinstance(key.value, str)):
            return None
        if not isinstance(count, ast.Constant):
            return None
        keys[key.value] = count.value  # type: ignore[assignment]
    return keys
