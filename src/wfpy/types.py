"""wfpy.types — Port descriptor and value types for workflow dataflow."""

from __future__ import annotations

import ast
import dataclasses
import functools
import json
import os
import re
import sys
import warnings
import types as _pytypes
from urllib.parse import urlparse
from typing import Any, Iterable, Mapping, TypeVar

__all__ = [
    "Port",
    "Resource",
    "File",
    "Map",
    "PortInstance",
    "infer_resource_kind",
    "is_url_resource",
    "is_http_resource",
    "is_folder_resource",
    "is_file_resource",
]

T = TypeVar("T")


# ---------------------------------------------------------------------------
# Resource, File & Map value types
# ---------------------------------------------------------------------------

@dataclasses.dataclass(frozen=True)
class Resource:
    """Represents a locatable data token with optional metadata.

    ``path`` may point to a file, folder, URL, or opaque locator.

    Used as a port type: ``Port[Resource]`` or ``Port[Resource(ext=".md")]``.
    At runtime a Resource value is the locator string in ``path``.
    """

    path: str = ""
    ext: str = ""
    validate: list[str] = dataclasses.field(default_factory=list)
    kind: str = ""  # e.g. "file", "folder", "url", "http", "s3", ...

    # Allow Resource(".md") shorthand → Resource(ext=".md")
    def __post_init__(self) -> None:
        if self.ext == "" and self.path.startswith(".") and "/" not in self.path:
            object.__setattr__(self, "ext", self.path)
            object.__setattr__(self, "path", "")

    def __class_getitem__(cls, params: Any) -> type[Resource]:
        """Placeholder for generic subscript — returns the base class."""
        return cls

    def __str__(self) -> str:
        """The path, or with none the type (`as_type`)."""
        return self.path or self.as_type()

    def as_type(self) -> str:
        """The value as a port type, as a file writes it: the fields that
        differ from the class's own, strings in double quotes
        (``File(ext=".html")``), as the source of a diagram reads it
        (`type_text`)."""
        written: list[str] = []
        for field in dataclasses.fields(self):
            if not field.init:
                # Not an argument of the type: it cannot be written in one.
                continue
            value = getattr(self, field.name)
            if field.default is not dataclasses.MISSING:
                default: Any = field.default
            elif field.default_factory is not dataclasses.MISSING:
                default = field.default_factory()
            else:
                default = dataclasses.MISSING
            if value != default:
                written.append(f"{field.name}={_as_written(value)}")
        return f"{type(self).__name__}({', '.join(written)})"


@dataclasses.dataclass(frozen=True)
class File(Resource):
    """Backwards-compatible file-focused specialization of ``Resource``.

    Used as a port type: ``Port[File]`` or ``Port[File(ext=".md")]``.
    At runtime a File value is simply the resolved path string.
    """

    kind: str = "file"


def _as_written(value: Any) -> str:
    """A field's value as a file writes it: a string in double quotes, a list
    of them in brackets."""
    if isinstance(value, str):
        return json.dumps(value, ensure_ascii=False)
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(_as_written(item) for item in value) + "]"
    return repr(value)


def _resource_types() -> dict[str, type[Resource]]:
    """wfpy's resource types by name: `Resource` and every class made from it."""
    found: dict[str, type[Resource]] = {}
    pending: list[type[Resource]] = [Resource]
    while pending:
        cls = pending.pop()
        if cls.__module__ == __name__ and cls.__name__ not in found:
            found[cls.__name__] = cls
            pending.extend(cls.__subclasses__())
    return found


@dataclasses.dataclass(frozen=True)
class ResourceNames:
    """The names a file gives wfpy's resource types (`resource_names`).

    ``types``: a name the file calls a type by (`File`, `F` for
    `import File as F`, a class of its own made from one) and the class;
    ``modules``: the names wfpy's modules are bound to (`wfpy`,
    `wfpy.types`, `w` for `import wfpy as w`), whose types are written
    `wfpy.File(...)`."""

    types: Mapping[str, type[Resource]]
    modules: frozenset[str]


_DATACLASS_DECORATORS = ("dataclass", "dataclasses.dataclass")


def _own_resource_type(node: ast.ClassDef, base: type[Resource]) -> type[Resource] | None:
    """A class the file makes from a resource type, as its body writes it: a
    dataclass's fields of literal defaults over the base's (`kind: str =
    "html"`); without the decorator, the base's fields under its own name.
    None for one whose fields cannot be read from the text (a default that
    is no literal, a field without one), which the source then shows as
    written."""
    decorated = any(
        ast.unparse(d.func if isinstance(d, ast.Call) else d) in _DATACLASS_DECORATORS for d in node.decorator_list
    )
    fields: list[tuple[str, Any, Any]] = []
    if decorated:
        for statement in node.body:
            if not (isinstance(statement, ast.AnnAssign) and isinstance(statement.target, ast.Name)):
                continue
            if statement.value is None:
                return None
            try:
                default = ast.literal_eval(statement.value)
            except (ValueError, TypeError, SyntaxError, MemoryError, RecursionError):
                return None
            if isinstance(default, (list, dict, set)):
                field = dataclasses.field(default_factory=functools.partial(type(default), default))
            else:
                field = dataclasses.field(default=default)
            fields.append((statement.target.id, Any, field))
    try:
        return dataclasses.make_dataclass(node.name, fields, bases=(base,), frozen=True)
    except (TypeError, ValueError):
        return None


@functools.lru_cache(maxsize=32)
def resource_names(text: str) -> ResourceNames | None:
    """The names the file `text` gives wfpy's resource types: `File` for
    `from wfpy import File`, `F` for `... import File as F`, every one for
    `import *`, `wfpy` (or `w`) for the module imported whole, wherever the
    import is (under `if TYPE_CHECKING:` or `try:` too), and a class the file
    makes from one of them (`class Html(File)`). None when the text does not
    parse: its types then go by their own names (`type_text`). A class made
    in another module of the project goes by its source text."""
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return None
    wfpy_types = _resource_types()
    names: dict[str, type[Resource]] = {}
    modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module in ("wfpy", "wfpy.types") and node.level == 0:
            for alias in node.names:
                if alias.name == "*":
                    names.update(wfpy_types)
                elif alias.name in wfpy_types:
                    names[alias.asname or alias.name] = wfpy_types[alias.name]
                elif node.module == "wfpy" and alias.name == "types":
                    modules.add(alias.asname or alias.name)
        elif isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name not in ("wfpy", "wfpy.types"):
                    continue
                if alias.asname:
                    modules.add(alias.asname)
                    if alias.name == "wfpy":
                        modules.add(f"{alias.asname}.types")
                else:
                    # `import wfpy.types` binds `wfpy`, whose types are wfpy's too.
                    modules.update(("wfpy", "wfpy.types"))
    classes = sorted((n for n in ast.walk(tree) if isinstance(n, ast.ClassDef)), key=lambda n: n.lineno)
    for node in classes:
        for written in node.bases:
            if isinstance(written, ast.Name):
                base = names.get(written.id)
            elif isinstance(written, ast.Attribute) and ast.unparse(written.value) in modules:
                base = wfpy_types.get(written.attr)
            else:
                base = None
            if base is not None:
                own = _own_resource_type(node, base)
                if own is not None:
                    names[node.name] = own
                break
    return ResourceNames(types=_pytypes.MappingProxyType(names), modules=frozenset(modules))


def type_text(source: str, names: ResourceNames | None = None) -> str:
    """The text of a port type written as `source`, as the runtime gives it.
    A resource type of literal arguments (`File(...)`, `Resource(...)`, a
    class the file makes from one) is the type of the value it makes
    (`Resource.as_type`), whatever quotes or shorthand the source writes
    (`Resource('.md')` is `Resource(ext=".md")`): the drawing read from the
    source and the one the runtime gives must agree, and so must two ports
    compared by their types. `names` are the file's names for the types
    (`resource_names`); without them a type goes by wfpy's own name. Any
    other type is its source text, and so is one that cannot be made."""
    made = _made_resource(source, names)
    return source if made is None else made.as_type()


def type_ext(source: str, names: ResourceNames | None = None) -> str | None:
    """The extension of a port type written as `source`, read as `type_text`
    reads it (`File(ext=".png")`, `Resource('.md')`); None for a type that
    is not a resource of literal arguments, or one of no extension."""
    made = _made_resource(source, names)
    return made.ext if made is not None and made.ext else None


def _made_resource(source: str, names: ResourceNames | None) -> Resource | None:
    """The value a resource type written as `source` makes, when its
    arguments are literals; None otherwise."""
    try:
        expression = ast.parse(source.strip(), mode="eval").body
        if not isinstance(expression, ast.Call):
            return None
        func = expression.func
        made: type[Resource] | None = None
        if isinstance(func, ast.Name):
            made = (_resource_types() if names is None else names.types).get(func.id)
        elif isinstance(func, ast.Attribute) and isinstance(func.value, (ast.Name, ast.Attribute)):
            base = ast.unparse(func.value)
            known = base in ("wfpy", "wfpy.types") if names is None else base in names.modules
            made = _resource_types().get(func.attr) if known else None
        if made is None or any(keyword.arg is None for keyword in expression.keywords):
            return None
        args = [ast.literal_eval(arg) for arg in expression.args]
        kwargs = {
            str(keyword.arg): ast.literal_eval(keyword.value) for keyword in expression.keywords
        }
        return made(*args, **kwargs)
    except Exception:
        return None


@dataclasses.dataclass(frozen=True)
class Map:
    """A JSON-style dictionary value type for ports.

    At runtime a Map value is a plain ``dict``.
    """

    data: dict[str, Any] = dataclasses.field(default_factory=dict)

    def __class_getitem__(cls, params: Any) -> type[Map]:
        return cls


def infer_resource_kind(value: Resource | str) -> str:
    """Infer a normalized resource kind from a Resource or locator string.

    Returns one of the common kinds (``file``, ``folder``, ``url``, ``http``)
    when possible, or an empty string when unknown.
    """

    if isinstance(value, Resource):
        kind = value.kind.strip().lower()
        if kind:
            if kind in {"dir", "directory"}:
                return "folder"
            if kind in {"https", "http"}:
                return "http"
            return kind
        locator = value.path
    else:
        locator = str(value)

    locator = locator.strip()
    if not locator:
        return ""

    parsed = urlparse(locator)
    if parsed.scheme in {"http", "https"}:
        return "http"
    if parsed.scheme and parsed.netloc:
        return "url"
    if locator.endswith("/"):
        return "folder"

    if os.path.isdir(locator):
        return "folder"
    if os.path.isfile(locator):
        return "file"

    return ""


def is_url_resource(value: Resource | str) -> bool:
    """Return True when the value represents any URL-like locator."""

    kind = infer_resource_kind(value)
    return kind in {"url", "http"}


def is_http_resource(value: Resource | str) -> bool:
    """Return True when the value represents an HTTP(S) URL."""

    return infer_resource_kind(value) == "http"


def is_folder_resource(value: Resource | str) -> bool:
    """Return True when the value represents a folder/directory locator."""

    return infer_resource_kind(value) == "folder"


def is_file_resource(value: Resource | str) -> bool:
    """Return True when the value is explicitly a file resource."""

    kind = infer_resource_kind(value)
    if kind == "file":
        return True
    if isinstance(value, Resource):
        return value.kind.strip().lower() in {"file", "path"}
    return False


# ---------------------------------------------------------------------------
# Port descriptor
# ---------------------------------------------------------------------------

class _PortMeta(type):
    """Metaclass that makes ``Port[int]`` work as a generic subscript."""

    def __getitem__(cls, item: Any) -> PortFactory:
        return PortFactory(item)


class PortFactory:
    """Intermediate created by ``Port[T]`` — call it to produce a PortDescriptor."""

    def __init__(self, type_arg: Any) -> None:
        self._type = type_arg

    def __call__(
        self,
        name: str | None = None,
        *,
        direction: str = "inout",
        ext: str = "",
        validate: list[str] | None = None,
    ) -> PortDescriptor:
        descriptor = PortDescriptor(
            name=name,
            port_type=self._type,
            direction=direction,
            ext=ext or _type_ext(self._type),
            validate=validate or [],
        )
        if ext and _type_ext(self._type) and ext != _type_ext(self._type):
            # Two extensions for one port: refused when the class is made
            # (`extract_ports`), where the port has its name.
            descriptor._ext_conflict = (ext, _type_ext(self._type))
        return descriptor

    # Allow ``Port[int]()`` with no args — __set_name__ fills in the name.
    # Also allow bare ``Port[int]`` without calling (no parens).
    def _as_descriptor(self, attr_name: str) -> PortDescriptor:
        return PortDescriptor(
            name=attr_name,
            port_type=self._type,
            direction="inout",
            ext=_type_ext(self._type),
            validate=[],
        )


def _type_ext(port_type: Any) -> str:
    """The extension a port's type gives it (``File(ext=".md")``), or ``""``.
    A port's extension is its declaration's, by ``ext=`` or by its type."""
    ext = port_type.ext if isinstance(port_type, Resource) else ""
    return ext if isinstance(ext, str) else ""


class Port(metaclass=_PortMeta):
    """Declarative port specification.

    Usage inside a task/workflow ``Ports`` inner class::

        class Ports:
            In  = Port[int]()           # name defaults to "In"
            Out = Port[int]("Output")   # explicit name "Output"
            report = Port[File](direction="out", ext=".md")
    """

    pass


# ---------------------------------------------------------------------------
# PortDescriptor — the actual descriptor stored on a Ports class
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PortDescriptor:
    """Fully-resolved port metadata.  Created by ``Port[T](...)``."""

    name: str | None
    port_type: Any
    direction: str  # "in" | "out" | "inout"
    ext: str
    validate: list[str]

    # Set automatically by __set_name__ on the Ports inner class
    attr_name: str = ""
    source_file: str | None = None
    source_line: int | None = None
    # A port with no stated direction is warned of once, however many classes
    # share its declaration and however often their ports are read.
    _direction_warned: bool = dataclasses.field(
        default=False, init=False, repr=False, compare=False
    )
    # `ext=` and the type's extension, when the two differ (`PortFactory`).
    _ext_conflict: tuple[str, str] | None = dataclasses.field(
        default=None, init=False, repr=False, compare=False
    )

    def __set_name__(self, owner: type, name: str) -> None:
        self.attr_name = name
        if self.name is None:
            self.name = name

    def __repr__(self) -> str:
        return f"PortDescriptor({self.name!r}, type={self.port_type}, dir={self.direction})"


# ---------------------------------------------------------------------------
# PortInstance — runtime reference to an actor's port (for connect())
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class PortInstance:
    """A reference to a specific port on a specific actor instance.

    Created at runtime when you access ``actor_instance.PortName`` inside a
    ``@workflow`` function.
    """

    actor_instance: Any  # ActorInstance (forward ref to avoid circular)
    port_descriptor: PortDescriptor

    @property
    def port_name(self) -> str:
        return self.port_descriptor.name or self.port_descriptor.attr_name

    def __repr__(self) -> str:
        actor_name = getattr(self.actor_instance, "_wfpy_instance_name", "?")
        return f"PortInstance({actor_name}.{self.port_name})"

    # Support >> operator for pipeline syntax
    def __rshift__(self, other: PortInstance | str) -> PortInstance:
        from wfpy import _graph_context

        # Read through the module: `_current_graph` is rebound on scope entry/exit,
        # so a `from ... import` would capture a stale snapshot.
        current_graph = _graph_context._current_graph
        if current_graph is None:
            raise RuntimeError(">> operator can only be used inside a @workflow function")
        frame = None
        try:
            import inspect

            frame = inspect.currentframe()
        except Exception:
            frame = None
        caller = frame.f_back if frame is not None else None
        current_graph.connect(self, other, caller_frame=caller)
        if frame is not None:
            del frame
        return other if isinstance(other, PortInstance) else self


def extract_ports(
    cls: type, taken_for: Mapping[str, str] | None = None
) -> dict[str, PortDescriptor]:
    """Extract port descriptors from a class's inner ``Ports`` class.

    Also handles bare ``PortFactory`` instances (``Port[int]`` without call parens)
    by converting them to ``PortDescriptor`` via ``_as_descriptor()``.

    A port declared without ``direction="in"`` or ``direction="out"`` is
    warned of. ``taken_for`` is given by a caller that does not read the side
    of such a port from its name (a workflow class with ``inputs=`` or
    ``outputs=``): the side, ``in`` or ``out``, of each port it has one for.
    """
    ports_cls = getattr(cls, "Ports", None)
    if ports_cls is None:
        return {}

    result: dict[str, PortDescriptor] = {}
    # The `Ports` class that writes each name, read before a bare `Port[T]` is
    # replaced below: a `class Ports(Base.Ports)` holds the ports of its base.
    # `Ports` need not be a class (a namespace of ports is read too).
    written_in: dict[str, type] = {
        name: klass
        for klass in reversed(getattr(ports_cls, "__mro__", ()))
        for name in vars(klass)
    }
    # The order is the class's own: its body's namespace keeps the order in
    # which the names were first bound, whether or not its source can be read.
    # The names it inherits follow, in `dir()`'s alphabetical order.
    own = _own_names(ports_cls)
    ordered = own + [name for name in dir(ports_cls) if name not in own]
    # Only the line of each port is read from the source, and only by a parse,
    # once for each class that writes a port.
    lines_of: dict[int, dict[str, tuple[str, int]]] = {}

    def lines(holder: object) -> dict[str, tuple[str, int]]:
        if id(holder) not in lines_of:
            lines_of[id(holder)] = _assigned_lines(holder)
        return lines_of[id(holder)]

    for attr_name in ordered:
        if attr_name.startswith("_"):
            continue
        val = getattr(ports_cls, attr_name)
        at = lines(ports_cls).get(attr_name) if attr_name in own else None
        if isinstance(val, PortDescriptor):
            if val.name is None:
                val.name = attr_name
            if not any(val is held for held in result.values()):
                # A second attribute of one port (`Input = In`) leaves it the
                # line that declares it.
                val.attr_name = attr_name
                if at is not None:
                    val.source_file, val.source_line = at
            result[attr_name] = val
        elif isinstance(val, PortFactory):
            desc = val._as_descriptor(attr_name)
            if at is not None:
                desc.source_file, desc.source_line = at
            result[attr_name] = desc
            # The descriptor replaces the factory where the factory is: in the
            # class that writes it, so that a `Ports` that inherits it does
            # not come to hold it itself (its place in the order would move).
            setattr(written_in.get(attr_name, ports_cls), attr_name, desc)
    for attr_name, desc in result.items():
        if desc._ext_conflict is not None:
            given, typed = desc._ext_conflict
            raise TypeError(
                f"{cls.__name__}.Ports.{attr_name}: two extensions, ext={given!r} and the "
                f"type's {typed!r}. A port has one: give it by ext= or by the type, not both."
            )
    # Queues, actions and `connect()` find a port by its name, so two ports
    # of one side with one name are one queue that neither has to itself. An
    # input and an output may share one: an end of a connection says its side.
    # Two attributes that hold one port (`Input = In`) are that port.
    named: dict[tuple[str, str], str] = {}
    for attr_name in sorted(result, key=lambda name: name in own):
        desc = result[attr_name]
        name = desc.name or attr_name
        side = desc.direction
        if side not in ("in", "out"):
            if taken_for is not None:
                continue  # the workflow's inputs= and outputs= say the sides
            side = port_side_by_name(name)
        first = named.setdefault((side, name), attr_name)
        if result[first] is desc:
            continue
        holders = [written_in.get(attr, ports_cls) for attr in (first, attr_name)]
        place = lines(holders[1]).get(attr_name)
        raise TypeError(
            shared_name_refusal(
                _port_place(cls, holders[0], first),
                _port_place(cls, holders[1], attr_name),
                side,
                name,
                place[1] if place is not None else desc.source_line,
            )
        )
    for attr_name, desc in result.items():
        if desc.direction in ("in", "out") or desc._direction_warned:
            continue
        name = desc.name or attr_name
        holder = written_in.get(attr_name, ports_cls)
        _warn_port_without_direction(
            cls,
            holder,
            attr_name,
            desc,
            lines(holder).get(attr_name),
            port_side_by_name(name) if taken_for is None else taken_for.get(name),
            "by its name" if taken_for is None else "by the workflow's inputs= and outputs=",
        )
        desc._direction_warned = True
    return result


# A port of no stated direction is an output by these names and an input by
# any other (`core._infer_direction`).
_OUTPUT_PORT_NAMES = ("out", "output", "result", "report", "summary")


def port_side_by_name(name: str) -> str:
    """``out`` or ``in``: the side wfpy takes a port named ``name`` for when
    its declaration states neither."""
    return "out" if name.lower() in _OUTPUT_PORT_NAMES else "in"


def port_of_key(key: Any, side: str, ports: Iterable[tuple[str, str, str]]) -> str | None:
    """The attribute of the port a key of an action's ``consumes`` (``side``
    ``in``) or ``produces`` (``out``) names, of ``ports``, each its attribute,
    its name and its direction. A key is the port's name, or the attribute
    that declares it (``A`` and ``X`` of ``A = Port[str](name="X")``): its
    name first, as wfpy reads it in every version. A port of no stated
    direction may be on either side, and is asked last where its name puts it
    on the other. None where no port of that side has either word."""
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


def key_fault(
    action: str, keyword: str, key: Any, count: Any, ports: Iterable[tuple[str, str, str]]
) -> str:
    """What wfpy says of a key of ``keyword`` (``consumes``, ``produces``) of
    ``action`` (``Up.go``) that names no port of its side."""
    side, kind = ("in", "input") if keyword == "consumes" else ("out", "output")
    other = "output" if side == "in" else "input"
    owner = action.split(".", 1)[0]
    given = list(ports)
    words = list(
        dict.fromkeys(
            repr(name) if name == attr else f"{name!r} (or {attr!r})"
            for attr, name, direction in given
            if (direction if direction in ("in", "out") else port_side_by_name(name)) == side
        )
    )
    wrong = any(key in port[:2] for port in given)
    what = f"an {other} port of {owner}" if wrong else f"no port of {owner}"
    if not words:
        hint = f"{owner} has no {kind} port: declare one in its class Ports"
    elif len(words) == 1:
        hint = f"Its {kind} port is {words[0]}"
    else:
        hint = f"Its {kind} ports are {', '.join(words[:-1])} and {words[-1]}"
    return f"{action}: {keyword}={{{key!r}: {count!r}}} names {what}. {hint}."


def key_given_twice(action: str, keyword: str, first: str, second: str, name: str) -> str:
    """What wfpy says of two keys of ``keyword`` that name one port."""
    return (
        f"{action}: {keyword} names the port {name!r} twice, as {first!r} and as {second!r}. "
        "Write it once."
    )


def shared_name_refusal(first: str, second: str, side: str, name: str, line: int | None) -> str:
    """What wfpy says of a class with two ports of one side and one name.
    ``first`` and ``second`` name the declarations (``Two.Ports.A``) and
    ``line`` is the second's. The runtime's refusal and the sidecar's are
    this one text."""
    kind = "outputs" if side == "out" else "inputs"
    at = f" (line {line})" if line else ""
    return (
        f"{first} and {second} are two {kind} named {name!r}{at}. "
        "Give each a name of its own: wfpy tells the ports of one side apart by their names."
    )


def port_without_direction_notice(
    where: str, side: str | None, by: str = "by its name"
) -> str:
    """What wfpy says of a port declared without ``direction="in"`` or
    ``direction="out"``. ``where`` names the declaration (``Up.Ports.Out``),
    ``side`` is what wfpy takes the port for, ``in`` or ``out``, and ``by``
    how it comes to that; with no side, no direction is advised. The
    runtime's warning and the sidecar's are this one text."""
    text = (
        f'{where}: a port declared without direction="in" or direction="out" '
        "is deprecated, and wfpy 2.0 will refuse it."
    )
    if side in ("in", "out"):
        taken = "an output" if side == "out" else "an input"
        text += f' wfpy takes this one for {taken}, {by}: write direction="{side}" to keep that.'
    return text


def _own_names(holder: object) -> list[str]:
    """The names ``holder`` holds itself, in the order they were first bound:
    a class body's namespace keeps it. Empty for an object without one."""
    try:
        return list(vars(holder))
    except TypeError:
        return []


def _bound_names(target: ast.expr) -> list[str]:
    """The names an assignment to ``target`` binds: ``A``, ``A, B``, ``[A, B]``."""
    if isinstance(target, ast.Name):
        return [target.id]
    if isinstance(target, (ast.Tuple, ast.List)):
        return [name for element in target.elts for name in _bound_names(element)]
    return []


def _statement_bindings(body: list[ast.stmt], found: dict[str, int]) -> None:
    """Into ``found``, the line of the last statement of ``body`` that may
    bind each name in the scope ``body`` belongs to: by an assignment, an
    import, a ``for``, a ``with ... as`` or a ``(name := ...)`` standing as a
    statement. The blocks of an ``if``, ``for``, ``while``, ``try``, ``with``
    or ``match`` are that scope; the body of a ``def`` or ``class`` is not."""
    for stmt in body:
        names: list[str] = []
        if isinstance(stmt, ast.Assign):
            names = [name for target in stmt.targets for name in _bound_names(target)]
        elif isinstance(stmt, ast.AnnAssign):
            # `A: T` alone binds nothing.
            if stmt.value is not None:
                names = _bound_names(stmt.target)
        elif isinstance(stmt, (ast.Import, ast.ImportFrom)):
            names = [alias.asname or alias.name.split(".")[0] for alias in stmt.names]
        elif isinstance(stmt, (ast.For, ast.AsyncFor)):
            names = _bound_names(stmt.target)
        elif isinstance(stmt, (ast.With, ast.AsyncWith)):
            names = [
                name
                for item in stmt.items
                if item.optional_vars is not None
                for name in _bound_names(item.optional_vars)
            ]
        elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.NamedExpr):
            names = _bound_names(stmt.value.target)
        elif isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for name in names:
            found[name] = stmt.lineno
        for field in ("body", "orelse", "finalbody"):
            block = getattr(stmt, field, None)
            if isinstance(block, list):
                _statement_bindings(block, found)
        for part in (*getattr(stmt, "handlers", ()), *getattr(stmt, "cases", ())):
            _statement_bindings(part.body, found)


# The name wfpy's own parse of a class is compiled under. A warning the
# compiler gives for that text (an invalid escape in a string: a
# `SyntaxWarning`, a `DeprecationWarning` before Python 3.12) is about the
# user's file, which Python has compiled and warned of already; one turned
# into an error would fail the parse. It is ignored for that name alone.
_PARSE_FILENAME = "<wfpy: the ports of a class>"
_PARSE_MODULE = re.escape(_PARSE_FILENAME) + r"\Z"


def _parse_source(text: str) -> ast.Module:
    """``text`` parsed under wfpy's own name, with a filter that ignores the
    warnings of that name first among the filters in force. Not by
    ``catch_warnings()``, which changes the filters of every thread while it
    lasts unless warnings follow the context (from Python 3.14, by default
    in the free-threaded build only): one filter, put first only when it is
    not (``filterwarnings`` takes an equal one out before it puts it
    first). It is not there at the first parse, nor after a
    ``catch_warnings()`` that ended (pytest's around each test) or a
    ``resetwarnings()``, and not first after a filter added since (pytest's
    ``filterwarnings = error``, a ``-W error`` that a program sets again).
    It matches no warning but this parse's."""
    get_filters = getattr(warnings, "_get_filters", None)  # 3.14: the context's
    filters = get_filters() if get_filters is not None else warnings.filters
    first = filters[0] if filters else None
    if not (
        first is not None
        and first[0] == "ignore"
        and first[2] is Warning
        and getattr(first[3], "pattern", None) == _PARSE_MODULE
    ):
        warnings.filterwarnings("ignore", module=_PARSE_MODULE)
    return ast.parse(text, _PARSE_FILENAME)


def _class_in_block(holder: type) -> tuple[ast.ClassDef | None, int]:
    """From Python 3.13: the ``class`` statement of ``holder`` in the block of
    lines ``inspect`` gives for it (from the line the class records, its
    first decorator's), and the number to add to a line of that block for a
    line of the file. ``inspect`` parses nothing there; the block is parsed
    here, under wfpy's own name."""
    import inspect

    try:
        lines, start = inspect.getsourcelines(holder)
    except Exception:
        return None, 0
    text = "".join(lines)
    # A nested class (a `Ports` inside a task) is parsed as the block of an
    # `if`, not dedented: a string or a bracket in it may go on at column 0.
    # Its indentation is the white space after the last form feed, which
    # sets the column back to 0.
    lead = text[: len(text) - len(text.lstrip(" \t\f"))]
    indented = bool(lead.rsplit("\f", 1)[-1])
    try:
        tree = _parse_source("if 1:\n" + text if indented else text)
    except Exception:
        return None, 0
    body = tree.body[0].body if indented else tree.body  # type: ignore[attr-defined]
    statement = body[0] if body else None
    if not isinstance(statement, ast.ClassDef) or statement.name != holder.__name__:
        return None, 0
    return statement, start - 2 if indented else start - 1


# Before Python 3.13: the last file parsed for the lines of its classes, its
# lines as `linecache` holds them (a new list when the file changes), and
# the first `class` statement of each qualified name in it. A file's classes
# are read one after the other as it is imported.
_parsed: tuple[list[str], dict[str, ast.ClassDef]] | None = None


def _classes_by_name(tree: ast.Module) -> dict[str, ast.ClassDef]:
    """The first ``class`` statement of each qualified name in ``tree``, in
    the order ``inspect`` visits the nodes before Python 3.13. A statement
    is only ever in the block of another, of an ``except`` or of a
    ``case``: no expression is visited."""
    found: dict[str, ast.ClassDef] = {}
    holders = (ast.stmt, ast.excepthandler, ast.match_case)

    def visit(parent: ast.AST, scope: str) -> None:
        for node in ast.iter_child_nodes(parent):
            if not isinstance(node, holders):
                continue
            inner = scope
            if isinstance(node, ast.ClassDef):
                found.setdefault(scope + node.name, node)
                inner = scope + node.name + "."
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                inner = scope + node.name + ".<locals>."
            visit(node, inner)

    visit(tree, "")
    return found


def _class_in_file(holder: type, file: str) -> ast.ClassDef | None:
    """Before Python 3.13: the ``class`` statement of ``holder`` in ``file``,
    the one ``inspect`` finds, the first of its qualified name in the order
    of the source. ``inspect`` parses the file for it under the name
    ``<unknown>``, which a warning of the user's own parse has too; the file
    is parsed here, under wfpy's own name, and ``inspect`` is not asked."""
    import linecache

    global _parsed
    linecache.checkcache(file)
    module = sys.modules.get(holder.__module__)
    lines = linecache.getlines(file, module.__dict__ if module is not None else None)
    last = _parsed
    if last is not None and last[0] is lines:
        classes = last[1]
    else:
        try:
            classes = _classes_by_name(_parse_source("".join(lines)))
        except Exception:
            return None
        _parsed = (lines, classes)
    return classes.get(holder.__qualname__)


def _assigned_lines(holder: object) -> dict[str, tuple[str, int]]:
    """The file and line of the statement that binds each name in the body of
    the class ``holder``, read by a parse of its source; of a name bound more
    than once, the last such statement. A name no statement of the body
    binds (one set on the class after it was made) has no line. Empty when
    there is no file to read, or no ``class`` statement of this class's name
    where ``inspect`` would find it: before Python 3.13 the first of its
    qualified name in the file (for the second of two classes of one name,
    the first one), from 3.13 the one at the line the class records (for a
    file changed since the import, whatever the new text has there)."""
    import inspect

    if not isinstance(holder, type):
        return {}
    try:
        file = inspect.getsourcefile(holder)
    except Exception:
        return {}
    if file is None:
        return {}
    if sys.version_info >= (3, 13):
        statement, shift = _class_in_block(holder)
    else:
        statement, shift = _class_in_file(holder, file), 0
    if statement is None:
        return {}
    found: dict[str, int] = {}
    _statement_bindings(statement.body, found)
    return {name: (file, shift + line) for name, line in found.items()}


_WFPY_DIR = os.path.dirname(os.path.abspath(__file__)) + os.sep


def _port_place(cls: type, holder: object, attr_name: str) -> str:
    """The declaration of a port as the messages name it, ``Up.Ports.A``:
    ``holder`` is the ``Ports`` that writes it, of ``cls`` or of a base."""
    qualname = str(getattr(holder, "__qualname__", ""))
    if qualname.endswith(".Ports"):
        # `Up.Ports` is `Up`, and `f.<locals>.Up.Ports` too.
        return f"{qualname.split('.')[-2]}.Ports.{attr_name}"
    if isinstance(holder, type):
        # A class given as `Ports = Shared`: the port is `Shared.A`.
        return f"{holder.__name__}.{attr_name}"
    return f"{cls.__name__}.Ports.{attr_name}"


def _warn_port_without_direction(
    cls: type,
    holder: object,
    attr_name: str,
    desc: PortDescriptor,
    at: tuple[str, int] | None,
    side: str | None,
    by: str,
) -> None:
    """Warn of a port whose direction is not stated, at the line that
    declares it. ``holder`` is what writes the port: the ``Ports`` of ``cls``,
    the one that extends, or whatever else ``cls.Ports`` is. ``at`` is the
    line ``holder``'s source gives the port, read with the others.

    A ``FutureWarning`` and not a ``DeprecationWarning``: Python shows the
    second only for code run as ``__main__``, and a workflow file is loaded by
    ``wfpy run``, so its author would not see it."""
    message = port_without_direction_notice(_port_place(cls, holder, attr_name), side, by)

    if at is None and desc.source_file and desc.source_line:
        at = (desc.source_file, desc.source_line)
    module_name = str(getattr(holder, "__module__", None) or cls.__module__)
    if at is None:
        # No source to read (a class written in a string that is executed):
        # the place the class is being defined at, outside wfpy.
        frame = sys._getframe(1)
        while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(
            _WFPY_DIR
        ):
            frame = frame.f_back  # type: ignore[assignment]
        at = (frame.f_code.co_filename, frame.f_lineno) if frame is not None else ("<unknown>", 1)
        module_name = cls.__module__
    # The registry of the module the line is in, where a warning raised on
    # that line would be counted. A file that is run and not imported has none.
    module_globals = getattr(sys.modules.get(module_name), "__dict__", None)
    warnings.warn_explicit(
        message,
        FutureWarning,
        at[0],
        at[1],
        module=module_name,
        registry=(
            module_globals.setdefault("__warningregistry__", {})
            if isinstance(module_globals, dict)
            else None
        ),
    )
