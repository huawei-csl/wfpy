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

from wfpy.types import port_side, port_side_by_name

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
        if port_side(name, direction) == side:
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
            # A run takes a connection into an output, whose queue has the
            # port's name: an action that waits for that name fires then.
            sure = "may" if any(key == port[1] for port in ports) else "can"
            return f"{action} {sure} never fire: {key!r} is an output port of {owner}. {hint}."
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


#: An action as the source writes it: the class it is written in, its file and
#: line, and the keywords of its `@action`.
_Written = tuple[str, str, int, dict[str, ast.expr]]
#: A class and the bases it is read by, each with its file.
_Chain = list[tuple[Any, ast.ClassDef]]


def _static_actions(index: Any, definition: Any) -> tuple[_Chain, dict[str, _Written]] | None:
    """The actions a run finds of class ``definition`` of the project, by
    their names, and the classes they are read from, itself first; None where
    a base is not followed. A class's own action takes the place of its
    base's; one that may be something else is left out."""
    from wfpy._agent_source import wfpy_name
    from wfpy._project_index import Definition

    chain: _Chain = []
    at = definition
    while True:
        node = index.definition_node(at)
        if not isinstance(node, ast.ClassDef) or len(chain) > 8:
            return None
        chain.append((at.file, node))
        bases = [b for b in node.bases if not (isinstance(b, ast.Name) and b.id == "object")]
        if not bases:
            break
        base = bases[0]
        if len(bases) != 1 or not isinstance(base, ast.Name):
            return None
        at = index.binding(at.file, base.id)
        if not isinstance(at, Definition):
            return None
    actions: dict[str, _Written] = {}
    for file, klass in reversed(chain):
        own: dict[str, _Written] = {}
        for stmt in klass.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                own.pop(stmt.name, None)
                by_word = {wfpy_name(index.tree(file), d): d for d in stmt.decorator_list}
                if not set(by_word) <= {"action", "guard"}:
                    actions.pop(stmt.name, None)  # what it is is not known
                elif "action" in by_word:
                    line = stmt.decorator_list[0].lineno  # as a function's first line is
                    given = _keywords(by_word["action"])
                    own[stmt.name] = (klass.name, str(file), line, given)
            else:
                for name in _names_bound(stmt):
                    own.pop(name, None)
                    if not isinstance(getattr(stmt, "value", None), ast.Constant):
                        actions.pop(name, None)  # it may be an action
        actions.update(own)
    return chain, actions


def static_key_faults(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]]
) -> list[tuple[str, str, int]]:
    """What `check_node` says of a node of class ``definition`` of the
    project, with the file and the line of the action, read from the source
    alone, ``ports`` as `_project_index.declared_ports` reads them all.
    Nothing is said of a class the source does not wholly tell: one that is
    not certain (`_told_whole`), an action under a decorator that is not
    wfpy's, keys that are no literals."""
    read = _static_actions(index, definition)
    if read is None:
        return []
    chain, actions = read
    owner = chain[0][1]
    if not _runs_its_actions(kind, _facade(owner)):
        return []
    rows = rows_declared(ports)
    found: list[tuple[str, str, int]] = []
    for name, (written_in, path, line, given) in actions.items():
        for keyword, side in (("consumes", "in"), ("produces", "out")):
            keys = _literal_keys(given.get(keyword))
            if keys is not None:
                named = keys_by_name(keys, side, rows)
                where = f"{owner.name}.{name}"
                found.extend(
                    (fault, path, line)
                    for fault in key_faults(where, keyword, named, rows, written_in)
                )
    # Looked at last: only of a class there is something to say of.
    if found and all(_told_whole(index.tree(file), klass) for file, klass in chain):
        return found
    return []


def static_may_use(
    index: Any, definition: Any, kind: str, ports: list[dict[str, Any]], attr: str, side: str
) -> bool:
    """Whether an action of a node of class ``definition`` may take a token
    from (``side`` ``in``), or put one on (``out``), its port ``attr``, which
    is declared on the other side: a run does, once something is connected
    there. So it may of a class the source does not wholly tell."""
    read = _static_actions(index, definition)
    if read is None:
        return True
    chain, actions = read
    if not _runs_its_actions(kind, _facade(chain[0][1])):
        return False
    if not all(_told_whole(index.tree(file), klass) for file, klass in chain):
        return True
    name = next(str(port["name"]) for port in ports if port["attr"] == attr)
    if not actions:
        return False  # an inferred action goes by the directions declared
    for *_place, given in actions.values():
        value = given.get("consumes" if side == "in" else "produces")
        if value is None:
            return True  # it takes from, or gives to, whatever is connected
        keys = _literal_keys(value)
        # Its attribute names a port of the side it is declared on alone.
        if keys is None or name in keys:
            return True
    return False


def _names_bound(stmt: ast.stmt) -> list[str]:
    """The names a statement of a class body binds by itself."""
    if isinstance(stmt, ast.ClassDef):
        return [stmt.name]
    targets: list[ast.expr] = []
    if isinstance(stmt, ast.Assign):
        targets = stmt.targets
    elif isinstance(stmt, ast.AnnAssign) and stmt.value is not None:
        targets = [stmt.target]
    return [target.id for target in targets if isinstance(target, ast.Name)]


#: The calls that may put a name in a class body, or in a class.
_WRITERS = frozenset({"locals", "vars", "exec", "eval", "setattr", "delattr", "globals"})


def told_whole(index: Any, definition: Any) -> bool:
    """Whether the source tells every port of class ``definition`` of the
    project, which a run may give more: one with a second definition, under a
    decorator that is not wfpy's, of a metaclass, or of a base that changes
    its subclasses, or that is not followed, may have others."""
    read = _static_actions(index, definition)
    return read is not None and all(
        _told_whole(index.tree(file), klass) for file, klass in read[0]
    )


def _told_whole(tree: ast.Module, klass: ast.ClassDef) -> bool:
    """Whether the source tells every port and action of class ``klass`` of
    module ``tree``: the one its name is bound to, under decorators of wfpy's
    alone, of no metaclass, its body made of definitions and of values given
    to names, and not written to from outside."""
    from wfpy._agent_source import module_bindings, wfpy_name

    if klass.keywords or len(module_bindings(tree, klass.name)) != 1:
        return False
    if any(wfpy_name(tree, decorator) is None for decorator in klass.decorator_list):
        return False
    blocks = [klass, *(s for s in klass.body if isinstance(s, ast.ClassDef) and s.name == "Ports")]
    if len(blocks) > 2 or any(block.decorator_list or block.keywords for block in blocks[1:]):
        return False
    for block in blocks:
        for stmt in block.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if stmt.name == "__init_subclass__":
                    return False
                continue
            if isinstance(stmt, (ast.ClassDef, ast.Pass)):
                continue
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant):
                continue
            plain = isinstance(stmt, (ast.Assign, ast.AnnAssign)) and all(
                isinstance(target, ast.Name)
                for target in (stmt.targets if isinstance(stmt, ast.Assign) else [stmt.target])
            )
            if not plain or any(
                isinstance(part, ast.NamedExpr)
                or (isinstance(part, ast.Name) and part.id in _WRITERS)
                for part in ast.walk(stmt)
            ):
                return False
    return not any(_writes_to(part, klass.name) for part in ast.walk(tree))


def _writes_to(part: ast.AST, name: str) -> bool:
    """Whether ``part`` changes class ``name`` from outside: `T.go = None`,
    `T.Ports.X = ...`, `del T.go`, `setattr(T, ...)`."""
    at: ast.AST | None = None
    if isinstance(part, ast.Attribute) and isinstance(part.ctx, (ast.Store, ast.Del)):
        at = part.value
    elif isinstance(part, ast.Call) and _word(part) in ("setattr", "delattr") and part.args:
        at = part.args[0]
    while isinstance(at, ast.Attribute):
        at = at.value
    return isinstance(at, ast.Name) and at.id == name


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
