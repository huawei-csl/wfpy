"""The keys of an action's ``consumes`` and ``produces``, and which port each
names.

A key is the port's name or the attribute that declares it (``X`` or ``A`` of
``A = Port[str](name="X")``). A class may have an action whose keys name ports
only a subclass declares, or only its base, so nothing is said of a key where
the class is made: a node, whose class is the one that runs, is refused when it
is put into a graph (`_node_rules.check_node`), and the drawing of a file says
it on the node in the same words (`_node_rules.static_faults`)."""

from __future__ import annotations

import ast
import builtins
from typing import Any, Callable, Iterable, NamedTuple

from wfpy.types import port_side, port_side_by_name

CODE = "action_key"

#: A port as a key is held to: its attribute, its name, and its direction as
#: the class states it (`in`, `out`, or anything else for none).
PortRow = tuple[str, str, str]

#: What is wrong, with no full stop, and what to do: `_node_rules` puts the
#: line of the source between the two.
Words = tuple[str, str]


def quoted(value: Any) -> str:
    """A name or a text as a message has it, in double quotes, as a workflow
    is mostly written; anything else as Python writes it; a long one its
    start."""
    if not isinstance(value, str):
        try:
            return shortened(repr(value))
        except Exception:  # a class's own, or an int of too many digits
            return shortened(f"<{type(value).__name__}>")
    inside = "".join('\\"' if char == '"' else repr(char)[1:-1] for char in shortened(value))
    return f'"{inside}"'


def shortened(text: str, most: int = 60) -> str:
    """``text``, or its start where it is longer than a line of a message has
    room for."""
    return text if len(text) <= most else f"{text[: most - 3]}..."


#: The most names a message lists.
_LISTED = 5


def listed(items: Iterable[Any], last: str = "and", show: Callable[[Any], str] = str) -> str:
    """``items``, each as ``show`` writes it, as a sentence lists them: the
    first few, and how many more there are."""
    given = list(items)
    if len(given) > _LISTED + 1:
        return f"{', '.join(map(show, given[:_LISTED]))} {last} {len(given) - _LISTED} more"
    if len(given) <= 1:
        return "".join(map(show, given))
    return f"{', '.join(map(show, given[:-1]))} {last} {show(given[-1])}"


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
) -> list[Words]:
    """What is wrong with ``keys``, the ``keyword`` (``consumes``,
    ``produces``) of ``action`` (``Up.go``) as `keys_by_name` gives them, for
    a node whose class has ``ports``, the words for each. ``written_in`` is
    the class whose body has the action, a base of the node's or itself."""
    if not isinstance(keys, dict):
        return []
    side = "in" if keyword == "consumes" else "out"
    names = {attr: name for attr, name, _direction in ports}
    owner = action.split(".", 1)[0]
    of = f" The action is written in {written_in}." if written_in != owner else ""
    found: list[Words] = []
    for key in keys:
        attr = port_of_key(key, side, ports)
        if attr is None:
            wrong, do = _names_none(action, keyword, key, ports)
        elif names[attr] != key:
            name = quoted(names[attr])
            twice = f"twice, as {name} and as {quoted(key)}"
            wrong = f"{action}: {keyword} names the port {name} {twice}"
            do = "Write it once."
        else:
            continue
        found.append((wrong, do + of))
    return found


def _names_none(action: str, keyword: str, key: Any, ports: list[PortRow]) -> Words:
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
        quoted(name) + (f" (or {listed(others, 'or', quoted)})" if others else "")
        for name, others in words.items()
    ]
    if not could:
        hint = f"{owner} has no {kind} port: declare one in its class Ports"
    else:
        hint = f"Its {kind} port{' is' if len(could) == 1 else 's are'} {listed(could)}"
    named = any(key in port[:2] for port in ports)
    what = f"an {other} port of {owner}" if named else f"no port of {owner}"
    return f"{action} {keyword} {quoted(key)}, which is {what}", f"{hint}."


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


class Written(NamedTuple):
    """An action as the source writes it."""

    #: The class whose body has it.
    owner: str
    file: str
    line: int
    #: The keywords of its `@action`.
    keywords: dict[str, ast.expr]
    fn: ast.stmt


class ActionsRead(NamedTuple):
    """The actions of a class, as its source tells them."""

    #: The classes they are read from, itself first, each with its file.
    chain: list[tuple[Any, ast.ClassDef]]
    #: Those a run finds, by their names.
    actions: dict[str, Written]
    #: The names that may be an action too, or are one of which the source does
    #: not tell what it reads and sends: a method under a decorator that is not
    #: wfpy's or under ``@action(**rates)``, a value that is not written out
    #: (``go = made()``).
    unsure: set[str]


def _static_actions(index: Any, definition: Any) -> ActionsRead | None:
    """The actions a run finds of class ``definition`` of the project; None
    where a base is not followed. A class's own action takes the place of its
    base's."""
    from wfpy._agent_source import wfpy_name
    from wfpy._project_index import Definition

    chain: list[tuple[Any, ast.ClassDef]] = []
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
    actions: dict[str, Written] = {}
    unsure: set[str] = set()
    for file, klass in reversed(chain):
        own: dict[str, Written] = {}
        for stmt in klass.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                own.pop(stmt.name, None)
                by_word = {wfpy_name(index.tree(file), d): d for d in stmt.decorator_list}
                if not set(by_word) <= {"action", "guard"}:
                    actions.pop(stmt.name, None)
                    if not all(_is_a_builtin_kind(d) for d in stmt.decorator_list):
                        unsure.add(stmt.name)  # what it is is not known
                elif "action" in by_word:
                    line = stmt.decorator_list[0].lineno  # as a function's first line is
                    mark = by_word["action"]
                    if isinstance(mark, ast.Call) and any(k.arg is None for k in mark.keywords):
                        actions.pop(stmt.name, None)
                        unsure.add(stmt.name)  # `@action(**RATES)`: what it reads is not told
                        continue
                    own[stmt.name] = Written(klass.name, str(file), line, _keywords(mark), stmt)
                    unsure.discard(stmt.name)
            else:
                for name in _names_bound(stmt):
                    own.pop(name, None)
                    value = getattr(stmt, "value", None)
                    if not isinstance(value, ast.Constant):
                        actions.pop(name, None)  # it may be an action
                    if value is not None and _may_be_an_action(index.tree(file), value):
                        unsure.add(name)
        actions.update(own)
    return ActionsRead(chain, actions, unsure)


def _is_a_builtin_kind(decorator: ast.expr) -> bool:
    """Whether a decorator makes of a method something Python has a word for,
    which is no action."""
    return isinstance(decorator, ast.Name) and decorator.id in (
        "property",
        "staticmethod",
        "classmethod",
    )


#: What a class body may write for a value that is a new one of Python's own.
_NEW_VALUES = (
    ast.Constant,
    ast.List,
    ast.Tuple,
    ast.Dict,
    ast.Set,
    ast.ListComp,
    ast.DictComp,
    ast.SetComp,
    ast.GeneratorExp,
    ast.JoinedStr,
    ast.Lambda,
    ast.BinOp,
    ast.UnaryOp,
    ast.Compare,
)


def _may_be_an_action(tree: ast.Module, value: ast.expr) -> bool:
    """Whether a value a class body of module ``tree`` gives a name may be an
    action: not one that is written out, nor one that a class of Python's or
    of wfpy's makes (``set()``, ``File(path="x")``)."""
    from wfpy._agent_source import module_bindings, wfpy_name

    if isinstance(value, _NEW_VALUES):
        return False
    if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
        made_by = value.func.id
        if isinstance(getattr(builtins, made_by, None), type):
            return bool(module_bindings(tree, made_by))
        return wfpy_name(tree, value) in (None, "action", "guard")
    return True


def static_may_use(index: Any, definition: Any, kind: str, side: str) -> bool:
    """Whether an action of a node of class ``definition`` may take a token
    from (``side`` ``in``), or put one on (``out``), a port that is declared
    on the other side. No key says so, since a node with a key that names no
    port of its side is refused (`_node_rules.check_node`); an action with no
    ``consumes`` takes from whatever is connected. So it may, on either side,
    of a class the source does not wholly tell."""
    read = _static_actions(index, definition)
    if read is None:
        return True
    chain, actions, unsure = read
    if not _runs_its_actions(kind, _facade(chain[0][1])):
        return False
    if not all(_told_whole(index.tree(file), klass) for file, klass in chain):
        return True
    return side == "in" and (
        bool(unsure)
        or any(_is_none(written.keywords.get("consumes")) for written in actions.values())
    )


def _is_none(value: ast.expr | None) -> bool:
    """Whether a keyword is not given, or is written ``None``, which is the same."""
    return value is None or (isinstance(value, ast.Constant) and value.value is None)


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
    return read is not None and all(_told_whole(index.tree(file), klass) for file, klass in read[0])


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
