"""What the source of an ``@agent`` class says of the agent, read and not run.

Three documents describe a workflow's graph: the runtime's export, which
has the ``AgentSpec`` the decorator made; the sidecar's static export,
which reads the file; and the document of a file that does not import
(``_static_plan``), which is that reading put through the runtime's
exporter. Of an agent they say its prompt and model, and of a generation
agent (``transport="local"``) its transport, the kind of what it makes, its
options and its limit. This module is the reading the static documents
share, so that where they can know what the runtime knows they say the
same, and where they cannot they say nothing:

- only a decorator the file binds to wfpy's ``agent`` is read (``@agent``
  imported from wfpy, ``@ag`` for ``from wfpy import agent as ag``,
  ``@wfpy.agent``, ``@w.agent`` for ``import wfpy as w``): one of the file's
  own, or ``functools.partial(agent, ...)``, takes what it likes and gives
  wfpy's what it likes, and is said ``unread``;
- only the class in force is read: a name bound more than once where which
  binding a run ends with is not known (an ``if``, a ``try``, a loop), a
  class another decorator may replace, or one the file uses other than to
  make an instance, is said ``unread`` with the reason;
- a field the decorator writes as a JSON value (a string, a number, a
  dict or a list of them, ``True``, ``False``, ``None``) is that value;
- a field it writes in any other way (a name bound elsewhere, ``dict(...)``,
  a value computed at import, a ``**`` spread) is not read: its source text
  is given under ``expressions``, and the static documents give no value for
  it. Following ``OPTS`` to an ``OPTS = {...}`` above would be a guess, for
  the module may change the dict before the class is made;
- a decorator a syntax fault of the file cuts is not read at all
  (``unread``): the repaired text keeps ``@agent`` and loses its arguments,
  and reading that would say "no transport, no options".

The runtime's export knows every value, and whether the limit was given
(``timeoutFrom``, which the decorator records). It reads the source only
for which fields are written as something an edit would replace
(``expressions``), and only from the ``class`` statement the decorator was
applied at, under a decorator bound to wfpy's.

The rewrite checks an edited ``@agent`` class by running wfpy's decorator
on a class made of what the source writes (`check_agent_class`), so that a
refusal is the decorator's own; where the source does not say what the
decorator would be given, it says the class is not checked, and why.
"""

from __future__ import annotations

import ast
import builtins
import dataclasses
import math
import typing
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy._generation_runtime import (
    DEFAULT_TIMEOUT_MS,
    generation_transport,
    kind_of,
)

if TYPE_CHECKING:
    from wfpy._project_index import Definition, ProjectIndex

__all__ = [
    "FIELDS",
    "AgentReading",
    "NotJson",
    "Verdict",
    "static_annotation",
    "check_agent_class",
    "find_agent",
    "json_value",
    "module_bindings",
    "not_in_force",
    "output_kind",
    "port_is_file",
    "read_agent",
    "read_decorator",
    "static_agent",
    "static_agent_meta",
    "wfpy_name",
]

#: The decorator's fields the graph says of an agent, by the name the export
#: gives each, with the keywords that give it. The first spelling wins when
#: both are written, as in the decorator (``core.agent``: camelCase wins).
FIELDS: dict[str, tuple[str, ...]] = {
    "prompt": ("prompt",),
    "model": ("model",),
    "transport": ("transport",),
    "options": ("options",),
    "timeoutMs": ("timeoutMs", "timeout_ms"),
}

#: What a field is when the decorator does not write it (``timeoutMs`` is
#: worked out from the kind, see ``static_agent_meta``).
_DEFAULTS: dict[str, Any] = {"prompt": "", "model": None, "transport": "http", "options": None}


class NotJson(ValueError):
    """A value written in a way that is not a JSON value: the message says
    what, and where in the value. ``uncarried`` is a number JSON cannot
    carry (``NaN``, ``Infinity``, ``1e999``), as against a value written as
    an expression (a name, a call), which is not read."""

    def __init__(self, message: str, uncarried: bool = False) -> None:
        super().__init__(message)
        self.uncarried = uncarried


#: The names Python's `json` writes for the numbers JSON cannot carry.
_UNCARRIED = ("NaN", "Infinity")


def json_value(node: ast.expr, where: str = "the value") -> Any:
    """The value of ``node`` when it is written as a JSON value, at any depth:
    a dict display whose keys are strings, a list display, a string, a
    finite number (an integer stays an integer, a float a float), ``True``,
    ``False`` or ``None``. Anything else raises `NotJson`, naming the place
    in the value (``options['roles']['Ref']``): a name, a call, a tuple, a
    set, a ``**`` spread, an f-string, bytes, a complex number, and a number
    JSON cannot carry (``1e999``, ``NaN``, ``Infinity``)."""
    if isinstance(node, ast.Constant):
        value = node.value
        if value is None or isinstance(value, (bool, str, int)):
            return value
        if isinstance(value, float):
            if not math.isfinite(value):
                raise NotJson(f"{where} is {value!r}, which JSON cannot carry", uncarried=True)
            return value
        raise NotJson(f"{where} is {type(value).__name__}, which is not a JSON value")
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, (ast.USub, ast.UAdd))
        and isinstance(node.operand, (ast.Constant, ast.Name))
        and not isinstance(getattr(node.operand, "value", None), (bool, str))
    ):
        number = json_value(node.operand, where)
        if not isinstance(number, (int, float)) or isinstance(number, bool):
            raise NotJson(f"{where} is a sign before {number!r}, which is not a JSON value")
        return -number if isinstance(node.op, ast.USub) else number
    if isinstance(node, ast.Name) and node.id in _UNCARRIED:
        raise NotJson(f"{where} is {node.id}, which JSON cannot carry", uncarried=True)
    if isinstance(node, ast.Dict):
        found: dict[str, Any] = {}
        for key, item in zip(node.keys, node.values):
            if key is None:
                raise NotJson(
                    f"{where} has a ** spread, which is not read without running the file"
                )
            if not isinstance(key, ast.Constant) or not isinstance(key.value, str):
                raise NotJson(f"{where} has a key that is not a string")
            found[key.value] = json_value(item, f"{where}[{key.value!r}]")
        return found
    if isinstance(node, ast.List):
        return [json_value(item, f"{where}[{i}]") for i, item in enumerate(node.elts)]
    what = {
        ast.Name: "a name",
        ast.Call: "a call",
        ast.Tuple: "a tuple",
        ast.Set: "a set",
        ast.JoinedStr: "an f-string",
        ast.Attribute: "an attribute",
        ast.Subscript: "a subscript",
    }.get(type(node), "an expression")
    raise NotJson(f"{where} is {what}, which is not read without running the file")


# ── What the module binds ─────────────────────────────────────────────────


def _target_names(target: ast.expr) -> Iterator[str]:
    if isinstance(target, ast.Name):
        yield target.id
    elif isinstance(target, (ast.Tuple, ast.List)):
        for element in target.elts:
            yield from _target_names(element)
    elif isinstance(target, ast.Starred):
        yield from _target_names(target.value)


def _bound_names(stmt: ast.stmt) -> Iterator[str]:
    """The names ``stmt`` binds itself, not those a block under it binds."""
    if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        yield stmt.name
    elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
        for alias in stmt.names:
            if alias.name != "*":
                yield alias.asname or alias.name.split(".")[0]
    elif isinstance(stmt, ast.Assign):
        for target in stmt.targets:
            yield from _target_names(target)
    elif isinstance(stmt, ast.AnnAssign):
        if stmt.value is not None:
            yield from _target_names(stmt.target)
    elif isinstance(stmt, (ast.AugAssign, ast.For, ast.AsyncFor)):
        yield from _target_names(stmt.target)
    elif isinstance(stmt, (ast.With, ast.AsyncWith)):
        for item in stmt.items:
            if item.optional_vars is not None:
                yield from _target_names(item.optional_vars)
    elif isinstance(stmt, ast.Delete):
        for target in stmt.targets:
            yield from _target_names(target)
    elif type(stmt).__name__ == "TypeAlias":
        # `type Name = ...` (Python 3.12).
        yield from _target_names(getattr(stmt, "name"))
    if not isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
        # `(Gen := make())` binds at the level of the statement it is in.
        for field in ("value", "test", "iter", "targets", "items", "exc", "msg"):
            held = getattr(stmt, field, None)
            for part in held if isinstance(held, list) else [held]:
                if isinstance(part, ast.AST):
                    for node in ast.walk(part):
                        if isinstance(node, ast.NamedExpr) and isinstance(node.target, ast.Name):
                            yield node.target.id


@dataclasses.dataclass(frozen=True)
class Binding:
    """A statement of a module's top level that binds a name. ``conditional``:
    it is under an ``if``, a ``try``, a loop, a ``with`` or a ``match`` of the
    top level, so whether a run executes it is not known from the text."""

    stmt: ast.stmt
    conditional: bool


class _Facts:
    """What the readings of this module take of a whole parsed module, read
    once for each tree: a drawing reads one class for each of its nodes, and
    a reading of the whole module for each would make its time grow as the
    square of the number of classes. Kept on the tree itself (`_facts`), so
    that they last as long as it and no longer: a file read again, or
    changed, is parsed into a new tree, which has none. Nothing changes a
    tree once it is parsed (`tests/test_agent_options_export.py` holds a
    drawing of a file edited between two drawings)."""

    def __init__(self) -> None:
        self.bindings: dict[str, list[Binding]] | None = None
        self.stars: list[ast.ImportFrom] | None = None
        #: The uses of each name `_other_use` counts, in `ast.walk`'s order.
        self.other_uses: dict[str, list[ast.Name]] | None = None
        #: What `_other_binder` looks for, in `ast.walk`'s order.
        self.binders: list[tuple[ast.AST, str]] | None = None
        #: What is read of the tree's text once (``resource_names``).
        self.read: dict[str, Any] = {}
        #: `_decorated` of a class, by the class, its decorator and its file.
        self.decorated: dict[tuple[ast.ClassDef, ast.expr, str], tuple[Verdict, type | None]] = {}
        #: A class of the module made as a base (`_made_base`), or why not.
        self.bases: dict[ast.ClassDef, type | _Unread] = {}


def _facts(tree: ast.Module) -> _Facts:
    facts = tree.__dict__.get("_wfpy_facts")
    if not isinstance(facts, _Facts):
        facts = _Facts()
        tree.__dict__["_wfpy_facts"] = facts
    return facts


def module_bindings(tree: ast.Module, name: str) -> list[Binding]:
    """Every statement of ``tree``'s top level that binds ``name``, in the
    order they are written, those under a block of the top level included."""
    facts = _facts(tree)
    if facts.bindings is None:
        facts.bindings = _all_bindings(tree)
    return list(facts.bindings.get(name, ()))


def _all_bindings(tree: ast.Module) -> dict[str, list[Binding]]:
    found: dict[str, list[Binding]] = {}

    def add(name: str, binding: Binding) -> None:
        found.setdefault(name, []).append(binding)

    def walk(body: Sequence[ast.stmt], conditional: bool) -> None:
        for stmt in body:
            for name in dict.fromkeys(_bound_names(stmt)):
                add(name, Binding(stmt, conditional))
            if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            for field in ("body", "orelse", "finalbody"):
                inner = getattr(stmt, field, None)
                if isinstance(inner, list):
                    walk([s for s in inner if isinstance(s, ast.stmt)], True)
            for handler in getattr(stmt, "handlers", None) or []:
                if handler.name:
                    # `except E as name` binds it, then deletes it.
                    add(handler.name, Binding(stmt, True))
                walk(handler.body, True)
            for case in getattr(stmt, "cases", None) or []:
                names = {
                    bound
                    for node in ast.walk(case.pattern)
                    for bound in (getattr(node, "name", None), getattr(node, "rest", None))
                    if isinstance(bound, str)
                }
                for name in sorted(names):
                    add(name, Binding(stmt, True))
                walk(case.body, True)

    walk(tree.body, False)
    return found


def _star_imports(tree: ast.Module) -> list[ast.ImportFrom]:
    facts = _facts(tree)
    if facts.stars is None:
        found: list[ast.ImportFrom] = []

        def walk(body: Sequence[ast.stmt]) -> None:
            for stmt in body:
                if isinstance(stmt, ast.ImportFrom) and any(a.name == "*" for a in stmt.names):
                    found.append(stmt)
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for field in ("body", "orelse", "finalbody"):
                    inner = getattr(stmt, field, None)
                    if isinstance(inner, list):
                        walk([s for s in inner if isinstance(s, ast.stmt)])
                for handler in getattr(stmt, "handlers", None) or []:
                    walk(handler.body)

        walk(tree.body)
        facts.stars = found
    return list(facts.stars)


def _wfpy_names() -> frozenset[str]:
    import wfpy

    return frozenset(getattr(wfpy, "__all__", ()))


def _imported_from_wfpy(stmt: ast.stmt, bound: str) -> str | None:
    """What of wfpy ``stmt`` binds to ``bound``: ``agent`` for ``from wfpy
    import agent`` and for ``from wfpy import agent as bound``."""
    if not (isinstance(stmt, ast.ImportFrom) and stmt.module == "wfpy" and not stmt.level):
        return None
    for alias in stmt.names:
        if (alias.asname or alias.name) == bound and alias.name in _wfpy_names():
            return alias.name
    return None


def _imports_wfpy_as(stmt: ast.stmt, bound: str) -> bool:
    """Whether ``stmt`` is ``import wfpy`` (``import wfpy as bound``)."""
    return isinstance(stmt, ast.Import) and any(
        alias.name == "wfpy" and (alias.asname or "wfpy") == bound for alias in stmt.names
    )


def wfpy_name(tree: ast.Module, expr: ast.expr) -> str | None:
    """The name in wfpy of what ``expr`` (a decorator, called or not, or a
    name a class body uses) stands for, as the top level of ``tree`` binds
    it, as `rewrite.RewriteEngine._wfpy_decorator_keywords` reads a
    decorator: a name every binding of which imports it from wfpy (under
    its own name or another), or that nothing binds and only ``from wfpy
    import *`` may give, in a file with no star import of another module;
    ``<module>.<name>`` where every binding of the module's name is
    ``import wfpy`` (``import wfpy as w``). None for any
    other, the file's own ``agent`` and ``functools.partial(agent, ...)``
    included. A binding is read wherever it is at the top level: an import
    under ``if TYPE_CHECKING:``, which a run does not execute, is read as
    binding the name (the import then fails with a NameError, which the
    static documents do not say)."""
    target = expr.func if isinstance(expr, ast.Call) else expr
    if isinstance(target, ast.Name):
        if any(star.module != "wfpy" or star.level for star in _star_imports(tree)):
            # A star import of another module may bind the name too.
            return None
        bindings = module_bindings(tree, target.id)
        if bindings:
            names = {_imported_from_wfpy(b.stmt, target.id) for b in bindings}
            return names.pop() if len(names) == 1 and None not in names else None
        return target.id if target.id in _wfpy_names() else None
    if isinstance(target, ast.Attribute) and isinstance(target.value, ast.Name):
        bindings = module_bindings(tree, target.value.id)
        if (
            bindings
            and all(_imports_wfpy_as(b.stmt, target.value.id) for b in bindings)
            and target.attr in _wfpy_names()
        ):
            return target.attr
    return None


def _decorator_name(node: ast.expr) -> str:
    target = node.func if isinstance(node, ast.Call) else node
    if isinstance(target, ast.Attribute):
        return target.attr
    if isinstance(target, ast.Name):
        return target.id
    return ""


def _shown(text: str | None, node: ast.AST, limit: int = 60) -> str:
    """``node`` as written, on one line and cut to ``limit`` characters."""
    written = (ast.get_source_segment(text, node) if text is not None else None) or ast.unparse(
        node
    )
    flat = " ".join(written.split())
    return flat if len(flat) <= limit else flat[: limit - 3] + "..."


def find_agent(
    text: str | None, tree: ast.Module, node: ast.ClassDef
) -> tuple[ast.expr | None, str | None]:
    """The decorator of class ``node`` bound to wfpy's ``agent``
    (`wfpy_name`), the first such; else None and, when a decorator is
    named ``agent`` and is not wfpy's, why it is not read."""
    for decorator in node.decorator_list:
        if wfpy_name(tree, decorator) == "agent":
            return decorator, None
    for decorator in node.decorator_list:
        if _decorator_name(decorator) != "agent":
            continue
        target = decorator.func if isinstance(decorator, ast.Call) else decorator
        head = target
        while isinstance(head, ast.Attribute):
            head = head.value
        stars = [s for s in _star_imports(tree) if s.module != "wfpy" or s.level]
        if stars and isinstance(head, ast.Name):
            star = stars[0]
            return None, (
                f"@{_shown(text, target)} is not read as wfpy's agent: {head.id} may be bound by "
                f"from {'.' * star.level}{star.module or ''} import * (line {star.lineno})"
            )
        bindings = module_bindings(tree, head.id) if isinstance(head, ast.Name) else []
        where = (
            f"{_shown(text, target)} is bound at line {bindings[-1].stmt.lineno} by "
            f"{_shown(text, bindings[-1].stmt)}"
            if bindings
            else f"{_shown(text, target)} is not bound by an import from wfpy"
        )
        return None, f"@{_shown(text, target)} is not read as wfpy's agent: {where}"
    return None, None


# ── The reading of a decorator ────────────────────────────────────────────


@dataclasses.dataclass
class AgentReading:
    """What an ``@agent`` writes of each of `FIELDS`."""

    #: A field the decorator writes as a JSON value, or leaves at its default
    #: (no ``**`` spread could give it), with that value.
    values: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: A field it writes in another way, or that a ``**`` spread may give:
    #: the source text (``OPTS``, ``**COMMON``).
    expressions: dict[str, str] = dataclasses.field(default_factory=dict)
    #: The fields a keyword of the decorator gives.
    written: set[str] = dataclasses.field(default_factory=set)
    #: Why each field of `expressions` the decorator writes is not read.
    why: dict[str, NotJson] = dataclasses.field(default_factory=dict)
    #: Why the decorator is not read at all: the fault that cuts it, or why
    #: it is not wfpy's, or why the class read may not be the one in force.
    unread: str | None = None
    #: The decorator read (None when ``unread``).
    decorator: ast.expr | None = None


def read_agent(
    text: str, tree: ast.Module, node: ast.ClassDef, faults: Iterable[Any] = ()
) -> AgentReading | None:
    """What the wfpy ``@agent`` of class ``node`` (in ``text``, parsed as
    ``tree``) writes. ``faults`` are the file's syntax faults
    (`_source_repair.SourceFault`), when ``text`` is a repaired one: a fault
    on a line of the decorators or of the class statement leaves it unread.
    None when the class has no decorator named ``agent``."""
    decorator, why = find_agent(text, tree, node)
    if decorator is None and why is None:
        return None
    first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
    for fault in faults:
        if fault.first_line <= node.lineno and fault.last_line >= first:
            return AgentReading(unread=f"line {fault.first_line}: SyntaxError: {fault.message}")
    if decorator is None:
        return AgentReading(unread=why)
    reading = read_decorator(text, decorator)
    reading.decorator = decorator
    return reading


def read_decorator(text: str, decorator: ast.expr) -> AgentReading:
    """What an ``@agent`` decorator (``decorator``, an expression of
    ``text``) writes of each of `FIELDS`."""
    reading = AgentReading()
    keywords: dict[str, ast.expr] = {}
    spread: str | None = None
    if isinstance(decorator, ast.Call):
        for keyword in decorator.keywords:
            if keyword.arg is None:
                spread = spread or f"**{ast.get_source_segment(text, keyword.value) or '...'}"
            else:
                keywords.setdefault(keyword.arg, keyword.value)
        for arg in decorator.args:
            if isinstance(arg, ast.Starred):
                spread = spread or f"*{ast.get_source_segment(text, arg.value) or '...'}"
    for field, spellings in FIELDS.items():
        given = [keywords[name] for name in spellings if name in keywords]
        if field == "timeoutMs":
            # `None` is no limit given: the kind's (`core.agent`), and
            # `timeoutMs=None` beside `timeout_ms=5000` is the second's.
            given = [g for g in given if not (isinstance(g, ast.Constant) and g.value is None)]
        if not given:
            if spread is not None:
                reading.expressions[field] = spread
            elif field in _DEFAULTS:
                reading.values[field] = _DEFAULTS[field]
            continue
        reading.written.add(field)
        try:
            value = json_value(given[0], field)
        except NotJson as exc:
            reading.expressions[field] = ast.get_source_segment(text, given[0]) or "..."
            reading.why[field] = exc
            continue
        if field == "timeoutMs" and given[0] is keywords.get("timeoutMs"):
            # The decorator reads `timeoutMs` as `int(timeoutMs)`.
            try:
                value = int(value)
            except (TypeError, ValueError):
                reading.expressions[field] = ast.get_source_segment(text, given[0]) or "..."
                continue
        reading.values[field] = value
    return reading


def _export_name(keyword: str) -> str:
    """The name the graph export gives the decorator's keyword ``keyword``
    (`_graph_export._build_agent_meta`): camelCase, ``reasoningEffort`` for
    ``variant``."""
    from wfpy.core import _camel_name

    if keyword == "variant":
        return "reasoningEffort"
    return _camel_name(keyword) if "_" in keyword else keyword


#: The arguments of the runtime's ``agent`` annotation that are one keyword
#: of the decorator given as it is written (`_graph_export._build_agent_meta`),
#: by the name the export gives each, with the keywords that give it (the
#: first spelling written wins, as in the decorator), and whether the export
#: writes it as a string (or as JSON, ``options``). Every other argument is
#: derived from several keywords or from a default, or the decorator changes
#: its value (``lspServers`` is the commands of the servers, ``usePrompt``
#: whether a prompt is used): it is said only as the runtime's export says
#: it of the class the decorator makes (`static_annotation`).
_COPIED: dict[str, tuple[tuple[str, ...], bool]] = {
    "prompt": (("prompt",), True),
    "claudeAgent": (("claudeAgent", "claude_agent"), True),
    "skill": (("skill",), True),
    "model": (("model",), True),
    "provider": (("provider",), True),
    "endpoint": (("endpoint",), True),
    "truncationStrategy": (("truncationStrategy", "truncation_strategy"), True),
    "transport": (("transport",), True),
    "options": (("options",), False),
    "connector": (("connector",), True),
    "mode": (("mode",), True),
}


def static_annotation(
    text: str, tree: ast.Module, node: ast.ClassDef, decorator: ast.expr
) -> list[dict[str, str]]:
    """The arguments of the ``agent`` annotation an editor draws the card of
    class ``node`` from, argument by argument what the runtime's export
    gives, or not given at all. Where the check makes the class
    (`check_agent_class`: every argument read, the class taken), they are
    the runtime's export of the class wfpy's decorator made, by the same
    code (`_graph_export._build_agent_meta`). Otherwise only the arguments
    the export copies from one keyword (`_COPIED`), each where the source
    writes that keyword as a value; the export writes a value of its own
    for the others, which only the decorator gives."""
    from types import SimpleNamespace

    from wfpy._graph_export import _build_agent_meta

    # A class is made only when the check reads every argument and the
    # decorator takes the class.
    _verdict, made = _decorated(text, tree, node, decorator)
    meta = getattr(made, "_wfpy_meta", None)
    if meta is not None:
        exported: dict[str, Any] = {}
        # The class's own meta, with no place to read its source from: what
        # the annotation says is the decorator's (`AgentSpec`), not the file's.
        _build_agent_meta(
            exported,
            SimpleNamespace(meta=SimpleNamespace(**{**vars(meta), "agent_site": None})),
        )
        annotations = exported.get("definitionAnnotations") or [{}]
        return list(annotations[0].get("arguments") or [])
    return copied_arguments(decorator)


def copied_arguments(decorator: ast.expr) -> list[dict[str, str]]:
    """The arguments of the runtime's ``agent`` annotation that it copies
    from one keyword of ``decorator`` (`_COPIED`), each where the source
    writes that keyword as a value, in the runtime's form; none where a
    ``**`` spread may give them."""
    from wfpy._graph_export import _json_text, _wf_string_literal

    keywords: dict[str, ast.expr] = {}
    if isinstance(decorator, ast.Call):
        if any(k.arg is None for k in decorator.keywords):
            return []  # a ** spread may give any of them
        keywords = {str(k.arg): k.value for k in decorator.keywords}
    said: list[dict[str, str]] = []
    for name, (spellings, string) in _COPIED.items():
        written = [keywords[s] for s in spellings if s in keywords]
        if not written:
            continue
        try:
            value = json_value(written[0], spellings[0])
        except NotJson:
            continue
        if value is None and len(written) > 1:
            # `claudeAgent=None` beside `claude_agent=...`: the second's.
            try:
                value = json_value(written[1], spellings[1])
            except NotJson:
                continue
        if (
            string
            and isinstance(value, str)
            and value
            and not (name == "transport" and value == "http")
        ):
            said.append({"name": name, "value": _wf_string_literal(value)})
        elif not string and isinstance(value, dict):
            said.append({"name": name, "value": _json_text(value)})
    return said


# ── Whether the class read is the one in force ───────────────────────────


def _other_use(tree: ast.Module, name: str) -> ast.Name | None:
    """A use of ``name`` that is not a call of it (making an instance), a
    base of a class or part of an annotation: what may change the class
    after the decorator made it (``Gen.x = ...``, ``setattr(Gen, ...)``,
    ``tweak(Gen)``). The first in `ast.walk`'s order; every name's is found
    in one pass over the module (`_Facts`)."""
    uses = _other_uses_of(tree, name)
    return uses[0] if uses else None


def _other_uses_of(tree: ast.Module, name: str) -> list[ast.Name]:
    """Every use of ``name`` `_other_use` counts, in `ast.walk`'s order."""
    facts = _facts(tree)
    if facts.other_uses is None:
        facts.other_uses = _other_uses(tree)
    return facts.other_uses.get(name, [])


def _other_uses(tree: ast.Module) -> dict[str, list[ast.Name]]:
    parents = {child: parent for parent in ast.walk(tree) for child in ast.iter_child_nodes(parent)}
    found: dict[str, list[ast.Name]] = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load)):
            continue
        parent = parents.get(node)
        if isinstance(parent, ast.Call) and parent.func is node:
            continue
        if isinstance(parent, ast.ClassDef) and node in parent.bases:
            continue
        child: ast.AST = node
        annotated = False
        while parent is not None and not isinstance(parent, ast.stmt):
            if isinstance(parent, ast.arg) and parent.annotation is child:
                annotated = True
                break
            child, parent = parent, parents.get(parent)
        if isinstance(parent, ast.AnnAssign) and parent.annotation is child:
            annotated = True
        if isinstance(parent, (ast.FunctionDef, ast.AsyncFunctionDef)) and parent.returns is child:
            annotated = True
        if not annotated:
            found.setdefault(node.id, []).append(node)
    return found


def not_in_force(text: str | None, tree: ast.Module, node: ast.ClassDef) -> str | None:
    """Why the ``@agent`` of class ``node``, a statement of ``tree``'s top
    level, may not be what a run of the file has under its name: None when
    it is. The class is in force when it is the last binding of its name,
    on no ``if``, ``try``, loop, ``with`` or ``match`` of the top level;
    when every decorator on it is wfpy's, which do not replace a class; when
    it is made with no keyword (a ``metaclass=``); when nothing binds the
    name by other means (`_other_binder`); and when the file uses the name
    only to make instances, as a base and in annotations."""
    name = node.name
    bindings = module_bindings(tree, name)
    last = bindings[-1] if bindings else None
    if last is None:
        return f"{name} is not defined at the top level of its file"
    if last.stmt is not node:
        return (
            f"{name} is bound again at line {last.stmt.lineno} "
            f"({_shown(text, last.stmt)}), after the class at line {node.lineno}"
        )
    if last.conditional:
        return (
            f"{name} is defined under an if, a try, a loop or a with (line {node.lineno}): "
            "which definition a run has is known only when the file runs"
        )
    binder = _other_binder(tree, name)
    if binder is not None:
        return (
            f"{name} may be bound by {binder} as well as by the class: which class a run has "
            "is known only when the file runs"
        )
    for decorator in node.decorator_list:
        if wfpy_name(tree, decorator) is None:
            return (
                f"{name} has the decorator @{_shown(text, decorator)} (line {decorator.lineno}), "
                "which is not wfpy's and may replace what @agent made"
            )
    if node.keywords:
        return f"{name} is made with {_shown(text, node.keywords[0])}, which may change the class"
    use = _other_use(tree, name)
    if use is not None:
        return (
            f"{name} is used at line {use.lineno} other than to make an instance: what the "
            "decorator made may be changed there"
        )
    return None


# ── What the static documents say ────────────────────────────────────────


def output_kind(ports: Sequence[dict[str, Any]]) -> tuple[str | None, str | None]:
    """The kind of what a class makes, read from its output ports
    (`_project_index.declared_ports`): ``image`` when every one is a File
    port with an image extension, ``video`` when every one is a File port
    with a video extension, else None. The second item is what leaves the
    kind unread: an ``ext=`` written as a name, or a type that is not read
    without running the file. A ``Port[str]`` with an image extension is
    refused when the class is made: it has no kind."""
    outputs = [port for port in ports if port.get("direction") == "out"]
    exts: list[str] = []
    for port in outputs:
        if port.get("extText"):
            return None, f"{port.get('attr')}: ext={port['extText']}"
        if port.get("isFile") is None:
            return None, f"{port.get('attr')}: the type {port.get('type')} is not read"
        if not port["isFile"]:
            return None, None
        exts.append(str(port.get("ext") or "").strip().lower())
    return kind_of(exts), None


def static_agent_meta(
    reading: AgentReading, ports: Sequence[dict[str, Any]] | None
) -> dict[str, Any]:
    """``meta.agent`` of a node as the source says it, in the runtime's
    words (`_graph_export._build_agent_meta`): ``prompt`` and ``model`` for
    every agent, and for a generation agent its ``transport``, ``kind``,
    ``options``, ``timeoutMs`` and where the limit comes from
    (``timeoutFrom``: ``decorator`` or ``kind``). A field not read is left
    out and its text is under ``expressions``; so is a kind not read, under
    ``expressions["kind"]``. An agent whose transport is not read is not
    known to be a generation agent: only its prompt and model are said."""
    if reading.unread is not None:
        return {"unread": reading.unread}
    meta: dict[str, Any] = {
        field: reading.values[field] for field in ("prompt", "model") if field in reading.values
    }
    transport = reading.values.get("transport")
    generation = generation_transport(transport) if isinstance(transport, str) else None
    shown: tuple[str, ...] = ("prompt", "model", "transport")
    unread_kind: str | None = None
    if generation is not None:
        shown = tuple(FIELDS)
        meta["transport"] = generation
        kind, unread_kind = output_kind(ports or [])
        if kind is not None:
            meta["kind"] = kind
        if "options" in reading.values:
            meta["options"] = reading.values["options"]
        if "timeoutMs" in reading.written:
            if "timeoutMs" in reading.values:
                meta["timeoutMs"] = reading.values["timeoutMs"]
            meta["timeoutFrom"] = "decorator"
        elif "timeoutMs" not in reading.expressions:
            if kind is not None:
                meta["timeoutMs"] = DEFAULT_TIMEOUT_MS[kind]
            meta["timeoutFrom"] = "kind"
    expressions = {
        field: reading.expressions[field] for field in shown if field in reading.expressions
    }
    if unread_kind is not None:
        expressions["kind"] = unread_kind
    if expressions:
        meta["expressions"] = expressions
    return meta


def static_agent(
    index: "ProjectIndex",
    definition: "Definition",
    ports: Sequence[dict[str, Any]] | None,
    faults: Iterable[Any] = (),
    unread: str | None = None,
) -> tuple[dict[str, Any], list[dict[str, str]] | None] | None:
    """``meta.agent`` of an instance of the ``@agent`` class ``definition``,
    read from the project's source (`static_agent_meta`), with ``ports`` the
    class's (`_project_index.declared_ports`), and the arguments of the
    ``agent`` annotation an editor draws its card from
    (`static_annotation`; None for a decorator said ``unread``). A class
    of a file that does not parse is read from its repaired text, and a
    fault on its decorator leaves the decorator unread: the index's faults
    of that file, and ``faults``, those of a file the index was given
    repaired. ``unread`` is a reason the caller knows the class is not the
    one in force (one the workflow function defines). None for a class with
    no decorator named ``agent``."""
    node = index.definition_node(definition)
    tree = index.tree(definition.file)
    if not isinstance(node, ast.ClassDef) or tree is None:
        return None
    text = index.text(definition.file) or ""
    reading = read_agent(
        text,
        tree,
        node,
        (*index.faults.get(Path(definition.file).resolve(), ()), *faults),
    )
    if reading is None:
        return None
    if reading.unread is None:
        reading.unread = unread or not_in_force(text, tree, node)
    if reading.unread is not None or reading.decorator is None:
        return static_agent_meta(AgentReading(unread=reading.unread), ports), None
    return static_agent_meta(reading, ports), static_annotation(text, tree, node, reading.decorator)


# ── The check of an edit ──────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Verdict:
    """What wfpy's decorator does with a class, as its source says it:
    ``refusal`` is the text of the exception it raises (``exception`` its
    type, ``place`` the ``argument`` of the decorator and the ``option`` it
    is of, where it is of one), ``unchecked`` why the source does not say
    what it would be given. Neither: it takes the class."""

    refusal: str | None = None
    exception: str | None = None
    place: dict[str, str] = dataclasses.field(default_factory=dict)
    unchecked: str | None = None
    #: With ``unchecked``: the class is not made, for the decorator refuses a
    #: base of it, which that base's own verdict says.
    unmade: bool = False


def _refused(exc: Exception) -> Verdict:
    """The decorator's refusal, and the field it is of (what
    `_generation_runtime.refusal_of` says on the exception)."""
    said = (("argument", "refused_argument"), ("option", "refused_option"))
    place = {name: str(of) for name, mark in said if (of := getattr(exc, mark, None))}
    return Verdict(refusal=str(exc), exception=type(exc).__name__, place=place)


class _Unread(Exception):
    """What the source does not say without running the file."""


class _BaseRefused(_Unread):
    """A base of the class is refused by wfpy's decorator: the import stops
    there, and the class is not made."""


#: The names of `typing` a port's type may use: each is made with the
#: stand-ins of its arguments, as the file would make it.
_TYPING = (
    "Annotated",
    "Any",
    "Dict",
    "FrozenSet",
    "List",
    "Literal",
    "Mapping",
    "Optional",
    "Sequence",
    "Set",
    "Tuple",
    "Union",
)
#: The builtins a port's type may name, when the file does not bind them.
_BUILTINS = (
    "bool",
    "bytes",
    "complex",
    "dict",
    "float",
    "frozenset",
    "int",
    "list",
    "object",
    "set",
    "str",
    "tuple",
)


class _Types:
    """A port's type as the file makes it, from its text, for wfpy's
    decorator to read: wfpy's resource types and those the file makes from
    one (`types.resource_names`), a name bound once to one of them, the
    builtins and the forms of `typing` (`_TYPING`), a string (which the
    decorator reads by its text), ``File(...)`` of literal arguments. Any
    other raises `_Unread`, saying what."""

    def __init__(self, text: str, tree: ast.Module) -> None:
        from wfpy.types import resource_names

        self.text = text
        self.tree = tree
        facts = _facts(tree)
        if "resource_names" not in facts.read:
            facts.read["resource_names"] = resource_names(text)
        self.names = facts.read["resource_names"]

    def _bound_once(self, name: str) -> ast.stmt | None:
        bindings = module_bindings(self.tree, name)
        if not bindings:
            return None
        if len(bindings) > 1:
            raise _Unread(f"{name} is bound {len(bindings)} times in the file")
        if bindings[0].conditional:
            raise _Unread(f"{name} is bound under a condition, at line {bindings[0].stmt.lineno}")
        return bindings[0].stmt

    def _name(self, name: str, depth: int) -> Any:
        import wfpy

        stars = _star_imports(self.tree)
        if any(s.module != "wfpy" or s.level for s in stars):
            raise _Unread(f"{name} may come from an import *")
        stmt = self._bound_once(name)
        if stmt is None:
            if stars and name in _wfpy_names():
                return getattr(wfpy, name)
            if name in _BUILTINS:
                return getattr(builtins, name)
            raise _Unread(f"{name} is not bound in the file")
        if self.names is not None and name in self.names.types:
            return self.names.types[name]
        if isinstance(stmt, ast.ImportFrom) and not stmt.level:
            alias = next(a for a in stmt.names if (a.asname or a.name) == name)
            if stmt.module in ("typing", "typing_extensions") and alias.name in _TYPING:
                return getattr(typing, alias.name)
            if stmt.module == "wfpy" and alias.name in _wfpy_names():
                return getattr(wfpy, alias.name)
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            return self.value(stmt.value, depth + 1)
        if isinstance(stmt, ast.ClassDef):
            from wfpy.types import Resource

            bases = [self.value(base, depth + 1) for base in stmt.bases]
            if len(bases) == 1 and isinstance(bases[0], type) and issubclass(bases[0], Resource):
                # The decorator reads a class made from a resource type as one.
                return bases[0]
        raise _Unread(f"{name} is bound at line {stmt.lineno} by {_shown(self.text, stmt)}")

    def _module(self, name: str) -> Any:
        import wfpy

        stmt = self._bound_once(name)
        if isinstance(stmt, ast.Import):
            alias = next(a for a in stmt.names if (a.asname or a.name.split(".")[0]) == name)
            if alias.name == "wfpy":
                return wfpy
            if alias.name == "typing":
                return typing
        raise _Unread(f"{name} is not read as a module of wfpy or typing")

    def value(self, node: ast.expr, depth: int = 0) -> Any:
        if depth > 16:
            raise _Unread("the type is written through too many names")
        if isinstance(node, ast.Constant) and (node.value is None or isinstance(node.value, str)):
            return node.value
        if isinstance(node, ast.Name):
            return self._name(node.id, depth)
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            module = self._module(node.value.id)
            allowed = _wfpy_names() if module is not typing else frozenset(_TYPING)
            if node.attr not in allowed:
                raise _Unread(f"{_shown(self.text, node)} is not read")
            return getattr(module, node.attr)
        if isinstance(node, ast.Subscript):
            head = self.value(node.value, depth + 1)
            inner = node.slice
            items = inner.elts if isinstance(inner, ast.Tuple) else [inner]
            args = []
            for position, item in enumerate(items):
                if head is getattr(typing, "Annotated") and position > 0:
                    args.append(_literal(item, self.text))
                elif head is getattr(typing, "Literal"):
                    args.append(_literal(item, self.text))
                else:
                    args.append(self.value(item, depth + 1))
            try:
                return head[tuple(args) if isinstance(inner, ast.Tuple) else args[0]]
            except Exception as exc:
                raise _Unread(f"{_shown(self.text, node)}: {exc}") from None
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            left, right = self.value(node.left, depth + 1), self.value(node.right, depth + 1)
            try:
                return (type(None) if left is None else left) | (
                    type(None) if right is None else right
                )
            except Exception as exc:
                raise _Unread(f"{_shown(self.text, node)}: {exc}") from None
        if isinstance(node, ast.Call):
            from wfpy.types import Resource

            made = self.value(node.func, depth + 1)
            if not (isinstance(made, type) and issubclass(made, Resource)):
                raise _Unread(f"{_shown(self.text, node)} is not read")
            if any(k.arg is None for k in node.keywords) or any(
                isinstance(a, ast.Starred) for a in node.args
            ):
                raise _Unread(f"{_shown(self.text, node)} has a * or ** argument")
            try:
                return made(
                    *[_literal(a, self.text) for a in node.args],
                    **{str(k.arg): _literal(k.value, self.text) for k in node.keywords},
                )
            except _Unread:
                raise
            except Exception as exc:
                raise _Unread(f"{_shown(self.text, node)}: {exc}") from None
        raise _Unread(f"{_shown(self.text, node)} is not read")


def port_is_file(text: str, tree: ast.Module | None, stmt: ast.stmt) -> bool | None:
    """Whether the port a statement of a ``Ports`` block declares
    (``Name = Port[T](...)``) is a File port as wfpy's decorator reads its
    type (`_agent_validation_runtime._is_resource_type`), its type made as
    `_Types` makes it. None when the type is not read without running the
    file, or the statement declares no port."""
    from wfpy._agent_validation_runtime import _is_resource_type

    value = stmt.value if isinstance(stmt, (ast.Assign, ast.AnnAssign)) else None
    factory = value.func if isinstance(value, ast.Call) else value
    if tree is None or not isinstance(factory, ast.Subscript):
        return None
    try:
        return bool(_is_resource_type(_Types(text, tree).value(factory.slice)))
    except _Unread:
        return None


def _literal(node: ast.expr, text: str | None) -> Any:
    try:
        return ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        raise _Unread(
            f"{_shown(text, node)} is not a literal, and is not read without running the file"
        ) from None


#: The values a name may be followed to: those nothing changes once made.
_IMMUTABLE = (str, bytes, int, float, complex, bool, type(None))


def _immutable(value: Any) -> bool:
    if isinstance(value, (tuple, frozenset)):
        return all(_immutable(item) for item in value)
    return isinstance(value, _IMMUTABLE)


#: Names and attributes through which a module's names can be bound other
#: than by a statement that names them.
_REBINDERS = frozenset({"globals", "vars", "locals", "exec", "eval", "setattr", "__import__"})


def _other_binder(tree: ast.Module, name: str) -> str | None:
    """What in the module may bind ``name`` other than a statement that names
    it: a ``global name`` in a function, a star import other than wfpy's
    (whose names are known), a use of ``globals``, ``vars``, ``locals``,
    ``exec``, ``eval``, ``setattr`` or ``__import__``, a ``__dict__`` or a
    ``sys.modules``; None when nothing does. The first in `ast.walk`'s
    order; what it looks for is found in one pass over the module
    (`_Facts`)."""
    for star in _star_imports(tree):
        if star.module != "wfpy" or star.level:
            return f"from {'.' * star.level}{star.module or ''} import * (line {star.lineno})"
    facts = _facts(tree)
    if facts.binders is None:
        found: list[tuple[ast.AST, str]] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Global):
                found.append((node, ""))
            elif isinstance(node, ast.Name) and node.id in _REBINDERS:
                found.append((node, f"{node.id} (line {node.lineno})"))
            elif isinstance(node, ast.Attribute) and node.attr in ("__dict__", "modules"):
                found.append((node, f".{node.attr} (line {node.lineno})"))
        facts.binders = found
    for node, said in facts.binders:
        if isinstance(node, ast.Global):
            if name in node.names:
                return f"global {name} (line {node.lineno})"
            continue
        return said
    return None


def _value(text: str, tree: ast.Module, node: ast.ClassDef, written: ast.expr, label: str) -> Any:
    """The value an expression of class ``node``'s decorator or ``Ports``
    block (``label`` names it) has when the class statement runs: a literal,
    or a name bound once, at the top level, above the class, to a literal
    nothing can change (a string, a number, a tuple of them), as ``MODEL =
    "fake"`` and ``model=MODEL``, in a file that binds it by no other means
    (`_other_binder`). A dict or a list a name is bound to may be changed
    before the class is made, and is not followed."""
    try:
        return ast.literal_eval(written)
    except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
        pass
    if isinstance(written, ast.Name):
        bindings = module_bindings(tree, written.id)
        stmt = bindings[0].stmt if len(bindings) == 1 and not bindings[0].conditional else None
        first = min([node.lineno, *(d.lineno for d in node.decorator_list)])
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and (stmt.end_lineno or stmt.lineno) < first
            and _other_binder(tree, written.id) is None
        ):
            try:
                value = ast.literal_eval(stmt.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                value = dict  # no literal: not followed
            if _immutable(value):
                return value
    raise _Unread(
        f"{label} is written as {_shown(text, written)}, which is not read without running the file"
    )


#: What a class body may hold besides its ports and fields for the class the
#: check makes to be the one the file makes: a method that is no action.
_ACTION_NAMES = ("action", "Schedule", "Priority", "Ports")


def _stand_in(text: str, tree: ast.Module, node: ast.ClassDef, checked: bool = False) -> type:
    """A class with the bases, ports, fields and attributes class ``node``
    writes, made without running the file: what wfpy's decorator reads of
    the class (`core.task`) is what it would read of the file's. A base is
    a class of the module made the same way (`_made_base`). Raises
    `_Unread` for a body or a base it is not sure of. ``checked``: the class
    the check decorates, whose methods under wfpy's ``@action`` or
    ``@guard``, a method ``action``, and its ``Schedule`` and ``Priority``,
    are read by the rule of an agent's members
    (`_node_rules.static_agent_members`), and stand here as nothing."""
    import wfpy

    types = _Types(text, tree)
    bases = tuple(_made_base(text, tree, node, base) for base in node.bases)
    namespace: dict[str, Any] = {"__module__": "wfpy-check", "__qualname__": node.name}
    annotations: dict[str, Any] = {}
    for stmt in node.body:
        if isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        ):
            continue
        if isinstance(stmt, ast.ClassDef) and stmt.name == "Ports":
            if stmt.keywords or stmt.decorator_list:
                raise _Unread(f"{node.name}.Ports has a decorator or a keyword")
            ports_bases: list[type] = []
            for base in stmt.bases:
                # `class Ports(Gen.Ports)`: the Ports of a class of the module.
                if not (isinstance(base, ast.Attribute) and base.attr == "Ports"):
                    raise _Unread(f"{node.name}.Ports has the base {_shown(text, base)}")
                inherited = getattr(_made_base(text, tree, node, base.value), "Ports", None)
                if not isinstance(inherited, type):
                    raise _Unread(
                        f"{node.name}.Ports has the base {_shown(text, base)}, which is not a class"
                    )
                ports_bases.append(inherited)
            namespace["Ports"] = _ports(text, tree, types, node, stmt, wfpy, tuple(ports_bases))
            continue
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            from wfpy._node_rules import _a_kind_of_method

            named = [(wfpy_name(tree, d), d) for d in stmt.decorator_list]
            marked = {word for word, _d in named} & {"action", "guard"}
            beside = [d for word, d in named if word not in ("action", "guard")]
            if checked and (
                (marked and all(_a_kind_of_method(d) for d in beside))
                or (stmt.name == "action" and not stmt.decorator_list)
            ):
                namespace[stmt.name] = None
                continue
            if stmt.decorator_list or stmt.name in _ACTION_NAMES:
                raise _Unread(f"{node.name} has the method {stmt.name}, which may be an action")
            namespace[stmt.name] = None
            continue
        if (
            checked
            and isinstance(stmt, ast.ClassDef)
            and stmt.name in ("Schedule", "Priority")
            and not stmt.decorator_list
        ):
            namespace[stmt.name] = None
            continue
        if isinstance(stmt, ast.AnnAssign) and isinstance(stmt.target, ast.Name):
            if stmt.target.id in _ACTION_NAMES:
                raise _Unread(f"{node.name}.{stmt.target.id} is written as a field")
            # A field: with a value, state; without, a parameter. The
            # decorator reads its name only.
            annotations[stmt.target.id] = object
            if stmt.value is not None:
                namespace[stmt.target.id] = None
            continue
        if isinstance(stmt, ast.Assign) and all(isinstance(t, ast.Name) for t in stmt.targets):
            names = [t.id for t in stmt.targets if isinstance(t, ast.Name)]
            if any(name in _ACTION_NAMES for name in names):
                raise _Unread(f"{node.name} assigns {', '.join(names)}")
            for name in names:
                namespace[name] = None
            continue
        raise _Unread(f"{node.name} has a statement at line {stmt.lineno} that is not read")
    namespace["__annotations__"] = annotations
    return type(node.name, bases, namespace)


def _made_base(text: str, tree: ast.Module, node: ast.ClassDef, base: ast.expr) -> type:
    """The class ``base`` (a base of class ``node``, or what ``node``'s
    ``Ports`` derives from) stands for, as the file makes it: a class of
    the module's top level, bound once, under no condition, by nothing else
    (`_other_binder`), above ``node``, or a name so bound to such a class
    (`resolved_class`), with no method and no decorator but wfpy's
    ``@agent``, made of its source (`_stand_in`) and decorated by wfpy's
    decorator when it has one. Raises `_Unread` for any other base, and
    `_BaseRefused` for one the decorator refuses. Each class is made once
    for its tree (`_Facts`), as the import makes it once."""
    shown = _shown(text, base)
    found = resolved_class(tree, base.id, node.lineno) if isinstance(base, ast.Name) else None
    if not isinstance(base, ast.Name) or found is None:
        raise _Unread(f"{node.name} has the base {shown}, whose ports and fields are not read")
    stmt, aliases = found
    # What may change the base between its statement and the class's: a
    # use of the class's name, or of an alias's, other than the aliases
    # that lead from the one to the other.
    chain = [
        (stmt.name, stmt),
        *((a.targets[0].id, a) for a in aliases if isinstance(a.targets[0], ast.Name)),
    ]
    alias_lines = {
        line for a in aliases for line in range(a.lineno, (a.end_lineno or a.lineno) + 1)
    }
    between = [
        use.lineno
        for bound, binding in chain
        for use in _other_uses_of(tree, bound)
        if (binding.end_lineno or binding.lineno) < use.lineno < node.lineno
        and use.lineno not in alias_lines
    ]
    if between:
        raise _Unread(f"{node.name} has the base {shown}, which line {min(between)} uses before it")
    facts = _facts(tree)
    if stmt not in facts.bases:
        facts.bases[stmt] = _make_base(text, tree, stmt)
    made = facts.bases[stmt]
    if isinstance(made, _BaseRefused):
        raise _BaseRefused(str(made))
    if isinstance(made, _Unread):
        raise _Unread(f"{node.name} has the base {shown}: {made}")
    return made


def _make_base(text: str, tree: ast.Module, stmt: ast.ClassDef) -> type | _Unread:
    decorator, why = find_agent(text, tree, stmt)
    if decorator is not None:
        verdict, made = _decorated(text, tree, stmt, decorator)
        if made is not None:
            return made
        if verdict.refusal is not None or verdict.unmade:
            return _BaseRefused(f"the decorator refuses its base {stmt.name}")
        return _Unread(f"@agent on {verdict.unchecked}")
    if stmt.decorator_list or why is not None:
        return _Unread(f"{stmt.name} has a decorator that is not read")
    method = next(
        (s for s in stmt.body if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef))), None
    )
    if method is not None:
        return _Unread(f"{stmt.name} has the method {method.name}, which the check does not run")
    if stmt.keywords:
        return _Unread(f"{stmt.name} is made with {_shown(text, stmt.keywords[0])}")
    try:
        return _stand_in(text, tree, stmt)
    except _Unread as exc:
        return exc
    except Exception as exc:
        return _Unread(f"{stmt.name}'s body is not read ({exc})")


def _ports(
    text: str,
    tree: ast.Module,
    types: _Types,
    cls: ast.ClassDef,
    node: ast.ClassDef,
    wfpy: Any,
    bases: tuple[type, ...] = (),
) -> type:
    from wfpy.types import PortDescriptor, PortFactory

    owner = cls.name
    namespace: dict[str, Any] = {"__module__": "wfpy-check", "__qualname__": f"{owner}.Ports"}
    for stmt in node.body:
        if isinstance(stmt, ast.Pass) or (
            isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant)
        ):
            continue
        if (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
        ):
            attr, written = stmt.targets[0].id, stmt.value
        elif (
            isinstance(stmt, ast.AnnAssign)
            and isinstance(stmt.target, ast.Name)
            and stmt.value is not None
        ):
            attr, written = stmt.target.id, stmt.value
        else:
            raise _Unread(f"{owner}.Ports has a statement at line {stmt.lineno} that is not read")
        read = [n.id for n in ast.walk(written) if isinstance(n, ast.Name)]
        if isinstance(stmt, ast.AnnAssign):
            read += [n.id for n in ast.walk(stmt.annotation) if isinstance(n, ast.Name)]
        hidden = next((name for name in read if name in namespace), None)
        if hidden is not None:
            # The body's own `hidden`, bound above, and not the module's.
            raise _Unread(f"{owner}.Ports.{attr} reads {hidden}, a port of {owner}.Ports above it")
        call = written if isinstance(written, ast.Call) else None
        factory = call.func if call is not None else written
        if not (isinstance(factory, ast.Subscript) and wfpy_name(tree, factory.value) == "Port"):
            raise _Unread(f"{owner}.Ports.{attr} is not written as Port[...]")
        try:
            port: Any = wfpy.Port[types.value(factory.slice)]
        except _Unread as exc:
            shown = _shown(text, factory.slice)
            said = f"the type of {owner}.Ports.{attr}, {shown}, is not read: {exc}"
            raise _Unread(said) from None
        if call is not None:
            if any(k.arg is None for k in call.keywords) or any(
                isinstance(a, ast.Starred) for a in call.args
            ):
                raise _Unread(f"{owner}.Ports.{attr} has a * or ** argument")
            where = f"{owner}.Ports.{attr}"
            port = port(
                *[_value(text, tree, cls, a, f"an argument of {where}") for a in call.args],
                **{
                    str(k.arg): _value(text, tree, cls, k.value, f"{where}'s {k.arg}")
                    for k in call.keywords
                },
            )
        elif isinstance(port, PortFactory):
            # What `types.extract_ports` makes of a bare `Port[T]`.
            port = port._as_descriptor(attr)
        else:
            raise _Unread(f"{owner}.Ports.{attr} is not read")
        if isinstance(port, PortDescriptor):
            # A port of no stated direction is warned of once, at the
            # import: not by the check, which would print the file's
            # warning each time it runs, or change the process's warning
            # filters to silence it (`warnings.catch_warnings`, which resets
            # every module's record of the warnings it has shown).
            port._direction_warned = True
        namespace[attr] = port
    return type("Ports", bases, namespace)


# ── Whose port a subclass has ─────────────────────────────────────────────


def resolved_class(
    tree: ast.Module, name: str, line: int
) -> tuple[ast.ClassDef, list[ast.Assign]] | None:
    """The ``class`` statement that ``name``, read at line ``line``, stands
    for as the file shows it, with the aliases that lead to it (``Base =
    Gen``, ``Base2 = Base``): a name of the module's top level bound once,
    under no condition, by nothing else (`_other_binder`), above that line,
    by a ``class`` statement or by an assignment of another name so bound.
    None for any other name: one bound twice, under an ``if``, by a call or
    an attribute, or by another module."""
    aliases: list[ast.Assign] = []
    while True:
        bindings = module_bindings(tree, name)
        if len(bindings) != 1 or bindings[0].conditional:
            return None
        stmt = bindings[0].stmt
        if (stmt.end_lineno or stmt.lineno) >= line or _other_binder(tree, name) is not None:
            return None
        if isinstance(stmt, ast.ClassDef):
            return stmt, aliases
        if not (
            isinstance(stmt, ast.Assign)
            and len(stmt.targets) == 1
            and isinstance(stmt.targets[0], ast.Name)
            and isinstance(stmt.value, ast.Name)
        ):
            return None
        # Each step is to a statement above the last: no cycle.
        aliases.append(stmt)
        name, line = stmt.value.id, stmt.lineno


def mentions(node: ast.AST | None) -> set[str]:
    """The names an expression or a statement reads, and the attributes it
    reads (``mod.Gen`` mentions ``mod`` and ``Gen``)."""
    found: set[str] = set()
    for inner in ast.walk(node) if node is not None else ():
        if isinstance(inner, ast.Name):
            found.add(inner.id)
        elif isinstance(inner, ast.Attribute):
            found.add(inner.attr)
    return found


def _statement_blocks(stmt: ast.stmt) -> Iterator[list[ast.stmt]]:
    """The blocks of statements a compound statement holds, in the order
    they are written (as `rewrite._statement_blocks` gives libcst's)."""
    for field in ("body", "handlers", "orelse", "finalbody", "cases"):
        held = getattr(stmt, field, None)
        if not isinstance(held, list):
            continue
        if field in ("handlers", "cases"):
            for part in held:
                yield part.body
        else:
            yield [s for s in held if isinstance(s, ast.stmt)]


def class_statements(tree: ast.Module) -> list[tuple[ast.ClassDef, tuple[ast.stmt, ...]]]:
    """Every ``class`` statement of ``tree``, at any depth, in the order
    they are written, each with the functions and classes it is in."""
    found: list[tuple[ast.ClassDef, tuple[ast.stmt, ...]]] = []

    def walk(body: Sequence[ast.stmt], scopes: tuple[ast.stmt, ...]) -> None:
        for stmt in body:
            if isinstance(stmt, ast.ClassDef):
                found.append((stmt, scopes))
            inner = (
                (*scopes, stmt)
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
                else scopes
            )
            for block in _statement_blocks(stmt):
                walk(block, inner)

    walk(tree.body, ())
    return found


def _names_bound_in(body: Sequence[ast.stmt]) -> list[tuple[str, ast.stmt, bool]]:
    """The names a block binds itself, each with its statement and whether
    it is under a block of its own (an ``if``, a loop): not those of the
    functions and classes it defines, whose names it binds."""
    found: list[tuple[str, ast.stmt, bool]] = []

    def walk(block: Sequence[ast.stmt], conditional: bool) -> None:
        for stmt in block:
            for name in _bound_names(stmt):
                found.append((name, stmt, conditional))
            if not isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                for inner in _statement_blocks(stmt):
                    walk(inner, True)

    walk(body, False)
    return found


def class_mentions(node: ast.ClassDef) -> set[str]:
    """What a class statement reads of other classes: its bases, and what
    its ``Ports`` is bound to (``class Ports(Gen.Ports)``, ``Ports =
    Gen.Ports``)."""
    found = set().union(*(mentions(base) for base in node.bases))
    for name, stmt, _conditional in _names_bound_in(node.body):
        if name == "Ports":
            if isinstance(stmt, ast.ClassDef):
                found |= set().union(*(mentions(base) for base in stmt.bases))
            else:
                found |= mentions(stmt)
    return found


def related_names(tree: ast.Module, names: set[str]) -> set[str]:
    """``names`` and every name of the module that may stand for one of
    them, or for a class made from one: a class whose bases or ``Ports``
    read one (`class_mentions`), a name an assignment binds to an
    expression that reads one (``Base = Gen``, under an ``if`` too, ``Base
    = make(Gen)``). More than the names a run binds to such a class: a
    class that reads one is looked at, and followed only where the file
    shows whose port it has (`port_holders`)."""
    related = set(names)
    classes = [
        (node.name, class_mentions(node))
        for node, _scopes in class_statements(tree)
        if node.name != "Ports"
    ]
    assigned: list[tuple[list[str], set[str]]] = []

    def walk(body: Sequence[ast.stmt]) -> None:
        for stmt in body:
            if isinstance(stmt, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                assigned.append((list(_bound_names(stmt)), mentions(getattr(stmt, "value", None))))
            for block in _statement_blocks(stmt):
                walk(block)

    walk(tree.body)
    grew = True
    while grew:
        grew = False
        for name, read in classes:
            if name not in related and read & related:
                related.add(name)
                grew = True
        for bound, read in assigned:
            if read & related and not set(bound) <= related:
                related.update(bound)
                grew = True
    return related


@dataclasses.dataclass(frozen=True)
class _Opaque:
    """A base the file does not show as one of its classes: any class may
    be behind it, with a ``Ports`` of its own."""

    key: str


def port_holders(
    tree: ast.Module, cls: ast.ClassDef, port: str
) -> tuple[list[ast.ClassDef], list[ast.ClassDef]]:
    """The classes of the module that have port ``port`` of class ``cls``
    as theirs, and those that may have it: (followed, unsure), each in the
    order they are written. A class of ``cls``'s family has the ``Ports``
    of the first class of its method resolution order that binds
    ``Ports``, as far as the file shows it (`resolved_class`; a base it
    does not show may bind one). Its port is ``cls``'s when that is ``cls``,
    or a ``class Ports(X.Ports)`` that does not declare the port again and
    whose ``X`` has ``cls``'s by the same rule. It is not when the holder
    declares the port, or binds ``Ports`` to a class that reads nothing of
    the family (another class's, a fresh one, an import). Anything else is
    unsure: a ``Ports`` bound otherwise or twice, a base the file does not
    show before the holder, an alias it does not read, ``cls`` defined
    twice, an order Python would refuse."""
    classes = class_statements(tree)
    family = related_names(tree, {cls.name})
    memo: dict[int, list[Any] | None] = {}

    def locally_bound(name: str, scopes: Sequence[ast.stmt]) -> bool:
        for scope in scopes:
            if isinstance(scope, (ast.FunctionDef, ast.AsyncFunctionDef)):
                arguments = scope.args
                params = [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]
                params += [a for a in (arguments.vararg, arguments.kwarg) if a is not None]
                if name in {a.arg for a in params}:
                    return True
            if any(bound == name for bound, _s, _c in _names_bound_in(getattr(scope, "body", []))):
                return True
        return False

    def resolved(name: str, line: int, scopes: Sequence[ast.stmt]) -> ast.ClassDef | None:
        if locally_bound(name, scopes):
            return None
        found = resolved_class(tree, name, line)
        return found[0] if found is not None else None

    def linearization(node: ast.ClassDef, scopes: Sequence[ast.stmt]) -> list[Any] | None:
        if id(node) in memo:
            return memo[id(node)]
        memo[id(node)] = None  # a class that reaches itself: not known
        sequences: list[list[Any]] = []
        for base in node.bases:
            found = resolved(base.id, node.lineno, scopes) if isinstance(base, ast.Name) else None
            if found is None:
                key = base.id if isinstance(base, ast.Name) else ast.dump(base)
                sequences.append([_Opaque(key)])
                continue
            inner = linearization(found, ())
            if inner is None:
                return None
            sequences.append(inner)
        merged = _c3([*sequences, [s[0] for s in sequences]])
        result = None if merged is None else [node, *merged]
        memo[id(node)] = result
        return result

    def holder(order: list[Any]) -> Any:
        for entry in order:
            if isinstance(entry, _Opaque):
                return entry
            if any(name == "Ports" for name, _s, _c in _names_bound_in(entry.body)):
                return entry
        return None

    def status_of_ports(owner: ast.ClassDef, seen: frozenset[int]) -> str:
        if owner is cls:
            return "heir"
        if id(owner) in seen:
            return "unsure"
        bound = [(s, c) for name, s, c in _names_bound_in(owner.body) if name == "Ports"]
        stmt, conditional = bound[0]
        if len(bound) != 1 or conditional or not isinstance(stmt, ast.ClassDef):
            read = set().union(*(mentions(binding) for binding, _c in bound))
            return "unsure" if read & family else "own"
        if stmt.keywords or stmt.decorator_list:
            return "unsure" if class_mentions(owner) & family else "own"
        if any(name == port for name, _s, _c in _names_bound_in(stmt.body)):
            return "own"
        if not stmt.bases:
            return "own"
        base = stmt.bases[0]
        if (
            len(stmt.bases) == 1
            and isinstance(base, ast.Attribute)
            and base.attr == "Ports"
            and isinstance(base.value, ast.Name)
        ):
            found = resolved(base.value.id, stmt.lineno, ())
            order = linearization(found, ()) if found is not None else None
            held = holder(order) if order is not None else None
            if isinstance(held, ast.ClassDef):
                return status_of_ports(held, seen | {id(owner)})
            return "unsure" if base.value.id in family else "own"
        return "unsure" if set().union(*(mentions(b) for b in stmt.bases)) & family else "own"

    followed: list[ast.ClassDef] = []
    unsure: list[ast.ClassDef] = []
    for node, scopes in classes:
        if node is cls or node.name == "Ports" or not class_mentions(node) & family:
            continue
        order = linearization(node, scopes)
        held = holder(order) if order is not None else None
        if order is None or isinstance(held, _Opaque):
            unsure.append(node)
            continue
        if held is None:
            continue
        said = status_of_ports(held, frozenset())
        if said == "heir":
            followed.append(node)
        elif said == "unsure":
            unsure.append(node)
    return followed, unsure


def _c3(sequences: list[list[Any]]) -> list[Any] | None:
    """Python's merge of the method resolution orders of a class's bases;
    None where Python refuses the order."""
    pending = [list(s) for s in sequences if s]
    merged: list[Any] = []
    while pending:
        for sequence in pending:
            head = sequence[0]
            if not any(head in other[1:] for other in pending):
                break
        else:
            return None
        merged.append(head)
        pending = [[e for e in s if e != head] if s[0] == head else s for s in pending]
        pending = [s for s in pending if s]
    return merged


def check_agent_class(
    text: str, tree: ast.Module, node: ast.ClassDef, file: str = ""
) -> Verdict | None:
    """What wfpy's decorator does with class ``node`` of ``tree`` (the text
    ``text``), found by running it on a class made of what the source
    writes, in the order Python runs them: the decorator's arguments, the
    class body, the decorator applied. A refusal is the decorator's own
    exception. ``unchecked`` where the source does not say what the
    decorator would be given: an argument, a port's type or a statement of
    the body that is not a literal or a form this reads, a base class, a
    decorator applied before it, a class that is not at the top level of
    its module. One argument not read leaves the whole class unchecked:
    the decorator takes every argument at once (``model=os.environ.get(...)``
    beside ``options={"steps": 0}`` is unchecked, and the import refuses
    it). No warning is given: the decorator's (a port of no stated
    direction) is marked given on the stand-in's ports, and no warning
    filter is changed. None when the class has no decorator bound to wfpy's
    ``agent``. ``file`` is the path of the file the text is of: a refusal
    that says a line says it of that file, as the import does."""
    decorator, _why = find_agent(text, tree, node)
    if decorator is None:
        return None
    return _decorated(text, tree, node, decorator, file)[0]


def _decorated(
    text: str, tree: ast.Module, node: ast.ClassDef, decorator: ast.expr, file: str = ""
) -> tuple[Verdict, type | None]:
    """`check_agent_class`'s verdict, and the class wfpy's decorator made
    when it took it (None otherwise): once for each class of a tree
    (`_Facts`), as the import makes it once."""
    facts = _facts(tree)
    key = (node, decorator, file)
    if key not in facts.decorated:
        facts.decorated[key] = _decorate(text, tree, node, decorator, file)
    return facts.decorated[key]


def _decorate(
    text: str, tree: ast.Module, node: ast.ClassDef, decorator: ast.expr, file: str
) -> tuple[Verdict, type | None]:
    import wfpy
    from wfpy._node_rules import NodeRuleBroken, static_agent_members

    try:
        nested = node not in [b.stmt for b in module_bindings(tree, node.name)]
        if nested:
            raise _Unread(f"{node.name} is defined inside a function or a class")
        position = node.decorator_list.index(decorator)
        if position < len(node.decorator_list) - 1:
            later = node.decorator_list[position + 1]
            raise _Unread(f"@{_shown(text, later)} is applied to {node.name} before @agent")
        if node.keywords:
            raise _Unread(f"{node.name} is made with {_shown(text, node.keywords[0])}")
        call = decorator if isinstance(decorator, ast.Call) else None
        args: list[Any] = []
        kwargs: dict[str, Any] = {}
        if call is not None:
            if any(isinstance(a, ast.Starred) for a in call.args) or any(
                k.arg is None for k in call.keywords
            ):
                raise _Unread("the decorator is given a * or ** argument")
            for position, arg in enumerate(call.args):
                args.append(_value(text, tree, node, arg, f"argument {position + 1}"))
            for keyword in call.keywords:
                kwargs[str(keyword.arg)] = _value(text, tree, node, keyword.value, str(keyword.arg))
    except _Unread as exc:
        return Verdict(unchecked=f"{node.name}: {exc}"), None
    # No warning is given on the way: the one the decorator gives (a port of
    # no stated direction) is marked given on the stand-in's ports.
    try:
        applied = wfpy.agent(*args, **kwargs) if call is not None else wfpy.agent
    except Exception as exc:
        return _refused(exc), None
    try:
        made = _stand_in(text, tree, node, checked=True)
    except _BaseRefused as exc:
        return Verdict(unchecked=f"{node.name}: {exc}", unmade=True), None
    except _Unread as exc:
        return Verdict(unchecked=f"{node.name}: {exc}"), None
    except Exception as exc:
        # The stand-in is not made (a Port[...] given what it does not take):
        # not the decorator's verdict, which the import gives.
        return Verdict(unchecked=f"{node.name}: its body is not read ({exc})"), None
    # The decorator's first refusal: what no firing of an agent runs (its
    # bases, which the stand-in made, have none of it).
    faults, sure = static_agent_members([(file, node)], lambda _file: tree)
    if faults:
        return _refused(NodeRuleBroken(faults[0].said, faults[0].at, tuple(faults))), None
    if not sure:
        return Verdict(unchecked=f"{node.name}: a member may be an action"), None
    try:
        decorated = applied(made)
    except Exception as exc:
        return _refused(exc), None
    return Verdict(), decorated
