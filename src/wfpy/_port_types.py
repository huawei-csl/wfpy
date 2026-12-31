"""What the type a port declares stands for, read once for every rule that asks.

``read(declared)`` gives a `Form`, ``takes(form, value)`` whether a port of
that type takes a value, the rule of a firing, and ``feeds(source, target)``
whether a port of the one type may be connected to one of the other, the rule
of a connection.

A type is read, never guessed. What this module does not know (a protocol, a
name written as text that nothing here gives, a special form of ``typing`` with
no row below) is `UNREAD`: a port of it takes every value, and no rule may
refuse for it. To hold ports to a new form of type, add it here."""

from __future__ import annotations

import ast
import builtins
import collections
import collections.abc
import dataclasses
import enum
import inspect
import numbers
import os
import pathlib
import re
import sys
import types
import typing
from typing import Any, Callable

from wfpy.types import File, Map, Resource

#: The port says no type, or one that is any value: none, ``Any``, ``object``,
#: the builtin ``any``, a type variable with no bound.
OPEN = "open"
#: A type this module does not know. Nothing is refused for it.
UNREAD = "unread"
#: ``None``, as a member of a union.
NONE = "none"
#: ``Literal[...]``: ``values`` are its values.
LITERAL = "literal"
#: ``X | Y``, ``Optional[X]``: ``items`` are its members, a union in a union
#: laid flat.
UNION = "union"
#: What names a place: ``File``, ``Resource``, one made with arguments
#: (``File(ext=".md")``), a class made from either, ``pathlib.Path``. ``place``
#: is ``file``, ``folder``, ``url`` or ``""`` for one that does not say, ``ext``
#: the extension it declares.
RESOURCE = "resource"
#: ``list``, ``tuple``, ``set``, ``dict``, ``Map`` and their kin: ``cls`` is the
#: class, ``items`` the types of what it holds (of a mapping, its keys' and its
#: values'), empty where it does not say.
CONTAINER = "container"
#: Any other class, ``int`` and ``str`` among them: ``cls`` is the class, and
#: ``items`` the arguments of a generic one.
CLASS = "class"


@dataclasses.dataclass(frozen=True)
class Form:
    """What a declared type stands for. ``kind`` is one of the constants
    above, and ``text`` the type as a person reads it."""

    kind: str
    #: The type as its file writes it (``list[int]``, ``int | None``,
    #: ``File(ext=".md")``), one that names itself by its name
    #: (``list[Tree]``). Before the name of each class that is no builtin is
    #: the module it is of, set apart (`_of_module`): `said_apart` says it.
    written: str
    cls: Any = None
    items: tuple[Form, ...] = ()
    #: ``tuple[X, ...]``: any number of them.
    any_length: bool = False
    values: tuple[Any, ...] = ()
    place: str = ""
    ext: str = ""
    #: The name of the ``NewType`` the port declares, which its values do not
    #: show: ``UserId`` for ``NewType("UserId", int)``, read as ``int``.
    new_type: str = ""

    @property
    def text(self) -> str:
        """The type as a person reads it, a long one cut (`_LONGEST`). Two
        types that an error says side by side are `said_apart`."""
        return _cut(_plain(self.written))

    @property
    def is_open(self) -> bool:
        """Whether the type rules out no value, or may not: `OPEN`, `UNREAD`,
        or a union with such a member."""
        if self.kind == UNION:
            return any(member.is_open for member in self.items)
        return self.kind in (OPEN, UNREAD)

    def members(self) -> tuple[Form, ...]:
        """The types one of which a value is of: a union's, else itself."""
        return self.items if self.kind == UNION else (self,)


# --- reading a declared type -------------------------------------------------

#: What a name in a type written as text stands for. It gives the object, or
#: raises `LookupError` for a name it does not know (a dict's ``__getitem__``).
Names = Callable[[str], Any]

#: The classes that hold others, by which an argument is an item's type.
_CONTAINERS: tuple[type, ...] = (
    list,
    tuple,
    set,
    frozenset,
    collections.deque,
    dict,
    collections.abc.Mapping,
    collections.abc.Set,
)
#: ``Sequence[X]`` and the like: abstract, so known by themselves alone (a
#: ``str`` is a ``Sequence`` and holds no declared item).
_ABSTRACT_CONTAINERS = (
    collections.abc.Sequence,
    collections.abc.MutableSequence,
    collections.abc.Collection,
    collections.abc.Iterable,
)
#: What says that any value goes.
_ANY_VALUE = (Any, object, builtins.any, inspect.Parameter.empty)
#: A type may name itself (``type Tree = list[Tree]``): read this far down.
_DEEPEST = 12
#: The most characters of a type that an error quotes.
_LONGEST = 120
#: How far before the place where two types part a quote of them begins.
_BEFORE = 30
#: The types that hold the one being read, the outermost first.
_Inside = tuple[Any, ...]


def read(declared: Any, *, ext: str = "", names: Names | None = None) -> Form:
    """What ``declared``, the type of a port, stands for.

    ``ext`` is the extension the port declares beside its type
    (``Port[File](ext=".md")``). ``names`` gives what a name stands for in a
    type written as text; without it, the names of Python's own types,
    ``typing``'s and wfpy's are known, and no other. Never raises: what cannot
    be read is `UNREAD`."""
    if declared is None:
        return Form(OPEN, "Any")  # a port that declares no type
    form = _read(declared, names or known_type, ())
    if ext and form.kind == RESOURCE and form.ext != ext:
        form = dataclasses.replace(form, ext=ext)
    return form


def _read(declared: Any, names: Names, inside: _Inside) -> Form:
    try:
        if len(inside) > _DEEPEST:
            return Form(UNREAD, "...")
        return _read_one(declared, names, (*inside, declared))
    except Exception:  # a class or an annotation of somebody else's
        return Form(UNREAD, _named(declared))


def _said_by_name(form: Form, name: str, module: str, named: Any, inside: _Inside) -> Form:
    """``form``, what ``name`` stands for in ``module``. Its text is the name
    where the type ``named`` is one of those it is inside of, or says that name
    in its own text: written out, a type that names itself has no end."""
    word, text = name.rpartition(".")[2], _plain(form.written)
    says_it = text != word and re.search(rf"\b{re.escape(word)}\b", text)
    if says_it or any(named is one for one in inside):
        return dataclasses.replace(form, written=_of_module(name, module))
    return form


def _read_one(declared: Any, names: Names, inside: _Inside) -> Form:
    if isinstance(declared, typing.ForwardRef):
        declared = declared.__forward_arg__
    if isinstance(declared, str):
        return _read_text(declared, names, inside)
    if declared is None or declared is type(None):
        return Form(NONE, "None")
    if any(declared is one for one in _ANY_VALUE):
        return Form(OPEN, "Any")
    if isinstance(declared, Resource):
        text = _with_its_module(type(declared), declared.as_type())
        return _resource(type(declared), declared.kind, declared.ext, text)
    if isinstance(declared, Map):
        return Form(CONTAINER, "Map", cls=Map)
    if isinstance(declared, typing.TypeVar):
        return _type_variable(declared, inside)
    # `type Doc = File`, whose value is read when it is asked for.
    if type(declared).__name__ == "TypeAliasType":
        form = _read(declared.__value__, names, inside)
        name = declared.__name__
        return _said_by_name(form, name, _module_of(declared), declared, inside[:-1])
    if (of := getattr(declared, "__supertype__", None)) is not None:
        form = _read(of, names, inside)
        name = str(declared.__name__)
        return dataclasses.replace(form, new_type=name, written=_with_its_module(declared, name))

    origin, arguments = typing.get_origin(declared), typing.get_args(declared)
    if type(origin).__name__ == "TypeAliasType":
        return Form(UNREAD, _named(declared))  # `type Pair[T] = ...`, given its T
    if origin is typing.Annotated:
        return _read(arguments[0], names, inside)
    if origin is typing.Union or origin is types.UnionType:
        return _union([_read(argument, names, inside) for argument in arguments])
    if origin is typing.Literal:
        return _literal(arguments)
    if origin is None and declared is getattr(typing, "LiteralString", None):
        return Form(CLASS, "str", cls=str)
    cls = declared if origin is None else origin
    if not isinstance(cls, type) or cls in (typing.Union, types.UnionType):
        return Form(UNREAD, _named(declared))
    # `tuple[()]` has one argument on Python 3.10, and none from 3.11.
    given = [argument for argument in arguments if argument != ()]
    return _class(cls, [_argument(argument, names, inside) for argument in given])


def _argument(argument: Any, names: Names, inside: _Inside) -> Form | None:
    """The type an argument of a generic is; None for ``...``."""
    if argument is Ellipsis:
        return None
    if isinstance(argument, (list, tuple)):
        return _parameters([_read(one, names, inside) for one in argument])
    return _read(argument, names, inside)


def _parameters(forms: list[Form]) -> Form:
    """The parameters of a ``Callable``, which no rule asks."""
    return Form(UNREAD, f"[{', '.join(form.written for form in forms)}]")


def _class(cls: type, arguments: list[Form | None]) -> Form:
    if issubclass(cls, Resource):
        text = _with_its_module(cls, cls.__name__)
        return _resource(cls, getattr(cls, "kind", ""), getattr(cls, "ext", ""), text)
    if issubclass(cls, pathlib.PurePath):
        return Form(RESOURCE, _with_its_module(cls, cls.__name__), cls=cls)
    if cls.__module__ == "typing":
        # `TextIO`, `IO`, `SupportsInt`: they describe a value. No open file is
        # an instance of the first two.
        return Form(UNREAD, cls.__name__)
    if getattr(cls, "_is_protocol", False) and cls.__module__ not in (
        "collections.abc",
        "_collections_abc",
    ):
        return Form(UNREAD, cls.__name__)
    any_length = bool(arguments) and arguments[-1] is None
    items = tuple(argument for argument in arguments if argument is not None)
    text = "Map" if cls is Map else _with_its_module(cls, cls.__name__)
    if items:
        inside = [item.written for item in items] + (["..."] if any_length else [])
        text += f"[{', '.join(inside)}]"
    if typing.is_typeddict(cls):  # a dict, whose class no value is of
        return Form(CONTAINER, text, cls=dict)
    if cls is Map or issubclass(cls, _CONTAINERS) or cls in _ABSTRACT_CONTAINERS:
        if issubclass(cls, (dict, collections.abc.Mapping)) and len(items) != 2:
            items = ()  # a Counter[str] says its keys alone
        return Form(CONTAINER, text, cls=cls, items=items, any_length=any_length)
    return Form(CLASS, text, cls=cls, items=items)


def _resource(cls: type, kind: Any, ext: Any, text: str) -> Form:
    word = kind.strip().lower() if isinstance(kind, str) else ""
    place = {
        "file": "file",
        "path": "file",
        "folder": "folder",
        "dir": "folder",
        "directory": "folder",
        "url": "url",
        "http": "url",
        "https": "url",
    }.get(word, "")
    return Form(RESOURCE, text, cls=cls, place=place, ext=ext if isinstance(ext, str) else "")


def _type_variable(variable: Any, inside: _Inside) -> Form:
    """A type variable: what its bound or its constraints say it is, a name in
    them being one of the module that makes the variable."""
    names = names_where(variable)
    if variable.__constraints__:
        return _union([_read(one, names, inside) for one in variable.__constraints__])
    if variable.__bound__ is not None:
        return _read(variable.__bound__, names, inside)
    return Form(OPEN, variable.__name__)


def _union(members: list[Form]) -> Form:
    flat: list[Form] = []
    said: dict[str, str] = {}
    for member in members:
        flat.extend(one for one in member.members() if one not in flat)
        texts = [one.written for one in member.members()]
        if member.written != " | ".join(texts):
            texts = [member.written]  # a union said by its name (`Json`)
        for text in texts:
            said.setdefault(_plain(text), text)
    if len(flat) == 1:
        return flat[0]
    return Form(UNION, " | ".join(said.values()), items=tuple(flat))


def _literal(values: tuple[Any, ...]) -> Form:
    said = [
        _with_its_module(type(value), f"{type(value).__name__}.{value.name}")
        if isinstance(value, enum.Enum)
        else repr(value)
        for value in values
    ]
    return Form(LITERAL, f"Literal[{', '.join(said)}]", values=tuple(values))


def _named(declared: Any) -> str:
    try:
        text = declared.__name__ if isinstance(declared, type) else str(declared)
    except Exception:
        return type(declared).__name__
    return str(text).replace("typing.", "").replace("wfpy.types.", "")


# --- the text of a type -------------------------------------------------------

#: What is round the module of a name in `Form.written`.
_ROUND = "\0"


def _of_module(name: str, module: str) -> str:
    """``name`` with the module it is of before it, where one is known."""
    return f"{_ROUND}{module}.{_ROUND}{name}" if module else name


def _with_its_module(made: Any, name: str) -> str:
    """``name``, which begins with that of the class or the ``NewType``
    ``made``, with what it is made in before it: its module, and the class or
    the function there."""
    module = _module_of(made)
    try:
        held_by = made.__qualname__.replace("<locals>.", "").rpartition(".")[0]
    except Exception:  # one with no such name
        held_by = ""
    return _of_module(name, f"{module}.{held_by}" if module and held_by else module)


def _module_of(made: Any) -> str:
    """The module that makes ``made``, as another imports it: a workflow's file,
    which wfpy loads under a name of its own, by the file's. ``""`` for a
    builtin, and for what does not say."""
    try:
        module = getattr(made, "__module__", None)
        if not isinstance(module, str) or module == "builtins":
            return ""
        if module == "wfpy.types":
            return "wfpy"
        file = _file_of(made) if module.startswith("__") else None
        return pathlib.Path(file).stem if file else module
    except Exception:  # a class that answers for its attributes, and could not
        return ""


def _plain(written: str) -> str:
    """A `Form.written` without the modules."""
    return "".join(written.split(_ROUND)[::2])


def _modules_in(written: str) -> dict[int, str]:
    """The modules of a `Form.written`, each by the place of its name in the
    text without them."""
    pieces = written.split(_ROUND)
    return {len("".join(pieces[:at:2])): pieces[at] for at in range(1, len(pieces), 2)}


def _cut(text: str) -> str:
    return f"{text[: _LONGEST - 3]}..." if len(text) > _LONGEST else text


def said_apart(one: Form, other: Form) -> tuple[str, str]:
    """The texts of two types that an error says side by side: never one text
    for both. Two types of one name have their modules (``list[a.Item]``,
    ``list[b.Item]``), and two that part after what a cut leaves are quoted
    from a little before that place."""
    if one.text != other.text:
        return one.text, other.text
    whole = _plain(one.written), _plain(other.written)
    if whole[0] == whole[1]:
        modules = _modules_in(one.written), _modules_in(other.written)
        whole = _with_modules(whole[0], *modules), _with_modules(whole[0], *reversed(modules))
    if whole[0] == whole[1]:
        # A function that makes the class was called twice.
        return one.text, f"another {other.text}"
    if _cut(whole[0]) != _cut(whole[1]):
        return _cut(whole[0]), _cut(whole[1])
    shared = os.path.commonprefix(whole)
    start = len(shared) - _BEFORE
    if word := re.compile(r"\b\w").search(shared, start):
        start = word.start()
    return _cut(f"...{whole[0][start:]}"), _cut(f"...{whole[1][start:]}")


def _with_modules(text: str, modules: dict[int, str], others: dict[int, str]) -> str:
    """``text`` with each of ``modules`` that ``others`` have not at its place."""
    for at in sorted(modules, reverse=True):
        if modules[at] != others.get(at):
            text = f"{text[:at]}{modules[at]}{text[at:]}"
    return text


# --- a type written as text ---------------------------------------------------


def _known_names() -> dict[str, Any]:
    known: dict[str, Any] = {"None": None, "any": Any, "Any": Any}
    known.update((name, cls) for name, cls in vars(builtins).items() if isinstance(cls, type))
    own = {"File": File, "Resource": Resource, "Map": Map}
    for name in typing.__all__:
        known.setdefault(name, getattr(typing, name))
        known[f"typing.{name}"] = getattr(typing, name)
    for module in ("", "wfpy.", "wfpy.types."):
        for name, cls in own.items():
            known[module + name] = cls
            if cls is not Map:  # wfpy reads "file" as it reads "File"
                known[module + name.lower()] = cls
    known["Path"] = known["pathlib.Path"] = pathlib.Path
    return known


_KNOWN_NAMES = _known_names()


def known_type(name: str) -> Any:
    """What a name of Python's own types, of ``typing``'s or of wfpy's stands
    for, written alone or after its module (``File``, ``typing.Any``). Raises
    `LookupError` for any other."""
    return _KNOWN_NAMES[name]


def known_unbound(name: str) -> Any:
    """What a name that a module does not bind stands for in a type written as
    text there: a type of Python's own (``str``), or one of wfpy's words
    (``File``). Raises `LookupError` for any other: a module that writes
    ``"Text"`` and imports no ``Text`` may mean a class of its own."""
    if hasattr(builtins, name) or name in _WORDS:
        return known_type(name)
    raise LookupError(name)


#: The words wfpy reads as its types in a module that does not import them.
_WORDS = frozenset({"File", "Resource", "Map", "file", "resource"})


@dataclasses.dataclass(frozen=True)
class _NamesOf:
    """The names of ``module`` (`names_where`): what it binds each to, None
    where that is not known."""

    module: str
    bound: collections.abc.Mapping[str, Any] | None

    def __call__(self, written: str) -> Any:
        if self.bound is None:
            raise LookupError(written)
        head, *rest = written.split(".")
        if head not in self.bound:
            return known_unbound(written)
        found = self.bound[head]
        for part in rest:
            try:
                found = getattr(found, part)
            except AttributeError as missing:
                raise LookupError(written) from missing
        return found


def names_where(made: Any) -> Names:
    """What a name stands for in a type written as text in the module of
    ``made``, a class or a function: what the module binds it to, else
    `known_unbound`. Of one made inside a function no name is known, since
    that function may bind it. A function that a decorator of another module
    wrapped (`functools.wraps`) is of the module that wrote it."""
    module = getattr(made, "__module__", None) or ""
    bound = getattr(made, "__globals__", None)
    if bound is None or (bound.get("__name__") or "") != module:
        bound = getattr(sys.modules.get(module), "__dict__", None)
    if "<locals>" in getattr(made, "__qualname__", ""):
        bound = None
    return _NamesOf(_module_of(made), bound)


def _read_text(text: str, names: Names, inside: _Inside) -> Form:
    """A type written as text (``"list[int] | None"``): its names are what
    ``names`` says, and one it does not know is `UNREAD`, by itself: the list
    of an unknown is a list."""
    text = text.strip()
    if not text:
        return Form(OPEN, "Any")
    return _of_node(ast.parse(text, mode="eval").body, names, inside)


def _of_node(node: ast.expr, names: Names, inside: _Inside) -> Form:
    written = ast.unparse(node)
    unread = Form(UNREAD, written)
    if len(inside) > _DEEPEST:
        return unread
    inside = (*inside, node)
    if isinstance(node, ast.Constant):
        if node.value is None:
            return Form(NONE, "None")
        return _read(node.value, names, inside) if isinstance(node.value, str) else unread
    if isinstance(node, (ast.Name, ast.Attribute)):
        try:
            named = names(written)
        except LookupError:
            return unread
        form, module = _read(named, names, inside), getattr(names, "module", "")
        return _said_by_name(form, written, module, named, inside)
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
        return _union([_of_node(side, names, inside) for side in (node.left, node.right)])
    if isinstance(node, ast.Call):
        return _called(node, names) or unread
    if isinstance(node, ast.List):
        return _parameters([_of_node(one, names, inside) for one in node.elts])
    if not isinstance(node, ast.Subscript):
        return unread
    try:
        head = names(ast.unparse(node.value))
    except LookupError:
        return unread
    given = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
    if head is typing.Literal:
        try:
            return _literal(tuple(ast.literal_eval(one) for one in given))
        except ValueError:  # a member of an Enum
            return unread
    if head is typing.Annotated:
        return _of_node(given[0], names, inside)
    if head is typing.Optional:
        return _union([_of_node(given[0], names, inside), Form(NONE, "None")])
    if head is typing.Union:
        return _union([_of_node(one, names, inside) for one in given])
    cls = typing.get_origin(head) or head
    if not isinstance(cls, type):
        return unread
    arguments = [
        None
        if isinstance(one, ast.Constant) and one.value is Ellipsis
        else _of_node(one, names, inside)
        for one in given
    ]
    return _class(cls, arguments)


def _called(node: ast.Call, names: Names) -> Form | None:
    """``File(ext=".md")``: one of wfpy's types with arguments written out."""
    try:
        cls = names(ast.unparse(node.func))
    except LookupError:
        return None
    if not (isinstance(cls, type) and issubclass(cls, Resource)):
        return None
    if any(keyword.arg is None for keyword in node.keywords):
        return None
    try:
        arguments = [ast.literal_eval(one) for one in node.args]
        keywords = {str(one.arg): ast.literal_eval(one.value) for one in node.keywords}
    except ValueError:
        return None
    made = cls(*arguments, **keywords)
    return _resource(cls, made.kind, made.ext, _with_its_module(cls, made.as_type()))


def type_of(form: Form) -> Any:
    """The type ``form`` stands for, in Python, with no part of it a text:
    ``list[int]`` of ``Port["list[int]"]``. ``Any`` for one that is not read."""
    if form.kind in (OPEN, UNREAD):
        return Any
    if form.kind == NONE:
        return type(None)
    if form.kind == LITERAL:
        return typing.Literal[form.values]
    items = tuple(type_of(item) for item in form.items)
    if form.kind == UNION:
        return typing.Union[items]
    if not items:
        return form.cls
    return types.GenericAlias(form.cls, (*items, ...) if form.any_length else items)


# --- the rule of a firing -----------------------------------------------------


def takes(form: Form, value: Any) -> bool:
    """Whether a port of type ``form`` takes ``value``.

    Held to is the outer type: a ``list[int]`` takes any list, whatever it
    holds and however long it is. A ``bool`` is no number, an ``int`` is a
    ``float`` too, and NumPy's numbers count as Python's. A ``File``, a
    ``Resource`` and a ``Path`` take a text, a path or one of wfpy's resources,
    and whether anything is there, and its extension, is not asked. A type
    that is not known takes everything. Never raises."""
    if form.kind in (OPEN, UNREAD):
        return True
    if form.kind == UNION:
        return any(takes(member, value) for member in form.items)
    if form.kind == NONE:
        return value is None
    if form.kind == LITERAL:
        return any(_same_value(one, value) for one in form.values)
    if form.kind == RESOURCE:
        return isinstance(value, (str, os.PathLike, Resource))
    if form.cls is Map:
        return isinstance(value, (Map, collections.abc.Mapping))
    return _is_a(value, form.cls)


def _same_value(one: Any, value: Any) -> bool:
    """Whether ``value`` is the literal ``one``: ``True`` is not ``1``."""
    try:
        return isinstance(one, bool) == is_bool(value) and bool(one == value)
    except Exception:
        return True


def is_bool(value: Any) -> bool:
    """Whether ``value`` is ``True`` or ``False``, Python's or NumPy's."""
    kind = type(value)
    return kind is bool or _is_numpy_bool(kind)


def _is_numpy_bool(cls: Any) -> bool:
    return getattr(cls, "__module__", "") == "numpy" and cls.__name__ in ("bool", "bool_")


def _is_a(value: Any, cls: Any) -> bool:
    if cls is bool:
        return is_bool(value)
    if cls in (int, float, complex):
        number = {int: numbers.Integral, float: numbers.Real, complex: numbers.Complex}[cls]
        return isinstance(value, number) and not is_bool(value)
    if cls is bytes:
        return isinstance(value, (bytes, bytearray, memoryview))
    try:
        return isinstance(value, cls) or any(same_class(cls, one) for one in type(value).__mro__)
    except Exception:  # a class that answers for its instances, and could not
        return True


def same_class(one: type, other: type) -> bool:
    """Whether two classes are one, or one class loaded twice: a workflow's
    file is loaded under a name of wfpy's, and again by a module that imports
    from it, and a resumed run loads a token's class by its name."""
    if one is other:
        return True
    if one.__qualname__ != other.__qualname__ or "<locals>" in one.__qualname__:
        return False
    return one.__module__ == other.__module__ or (
        (file := _file_of(one)) is not None and file == _file_of(other)
    )


def _file_of(cls: Any) -> str | None:
    file = getattr(sys.modules.get(cls.__module__), "__file__", None)
    return os.path.realpath(file) if isinstance(file, str) else None


# --- the rule of a connection --------------------------------------------------


def feeds(source: Form, target: Form) -> bool:
    """Whether a port of type ``source`` may be connected to one of type
    ``target``.

    A type that says nothing goes with every other. A class goes with its
    bases and with what is made from it, and an ``int`` with a ``float``, but a
    ``float`` not with an ``int``, nor a ``bool`` with a number (`takes`). A
    union goes by one of its members, ``None`` aside, and a literal by the
    class of its values. ``list`` goes with ``list[int]``, and ``list[int]``
    not with ``list[str]``. A file does not go with a folder. A ``File`` or a
    ``Path`` goes with a text, which is what it is when it arrives; a text goes
    with no ``File``, since it may be any text. An extension is the port's own,
    and not asked here (`_connection_rules.refusal`). Never raises."""
    if source.is_open or target.is_open:
        return True
    if NONE in (source.kind, target.kind):
        return all(any(one.kind == NONE for one in form.members()) for form in (source, target))
    return any(_feeds(one, other) for one in _values_of(source) for other in _values_of(target))


def _values_of(form: Form) -> tuple[Form, ...]:
    """A union's members but ``None``, and of a literal the classes of its
    values."""
    found: list[Form] = []
    for one in form.members():
        if one.kind == LITERAL:
            found.extend(_class(type(value), []) for value in one.values)
        elif one.kind != NONE:
            found.append(one)
    return tuple(found)


def _feeds(source: Form, target: Form) -> bool:
    """`feeds` of one member of each."""
    if source.kind == target.kind == RESOURCE:
        return "" in (source.place, target.place) or source.place == target.place
    if target.kind == RESOURCE:
        return _is_kind_of(pathlib.Path, source.cls)
    if source.kind == RESOURCE:
        return _is_kind_of(str, target.cls) or _is_kind_of(pathlib.Path, target.cls)
    one, other = (_python_class(form.cls) for form in (source, target))
    if one in _NUMBERS and other in _NUMBERS:
        return _NUMBERS.index(one) <= _NUMBERS.index(other)
    if bool in (one, other) and (one in _NUMBERS or other in _NUMBERS):
        return False
    if not (_is_kind_of(one, other) or _is_kind_of(other, one) or _numpy_both(one, other)):
        return False
    return _items_feed(source, target)


def _python_class(cls: Any) -> Any:
    """``cls``, or the class of Python's that a port takes it as: ``dict`` for a
    ``Map``, ``bool`` for NumPy's (`is_bool`)."""
    return dict if cls is Map else bool if _is_numpy_bool(cls) else cls


def _numpy_both(one: Any, other: Any) -> bool:
    """Whether one of two classes is a base of NumPy's scalars (``np.number``,
    ``np.generic``) from which a scalar of the other's kind is made: an
    ``np.int64`` is an ``np.number`` and an ``int``."""

    def scalars(cls: Any) -> list[Any]:
        found = list(cls.__subclasses__()) if getattr(cls, "__module__", "") == "numpy" else []
        return [*found, *(made for below in found for made in scalars(below))]

    return any(
        _is_kind_of(_python_class(made), wanted)
        for base, wanted in ((one, other), (other, one))
        for made in scalars(base)
    )


#: Python's numbers, each of which goes with those after it.
_NUMBERS = (int, float, complex)


def _is_kind_of(cls: Any, base: Any) -> bool:
    """Whether a value of ``cls`` is one of ``base``; True where a class cannot
    say."""
    try:
        if base in _NUMBERS and cls is not bool:
            number = {int: numbers.Integral, float: numbers.Real, complex: numbers.Complex}[base]
            return issubclass(cls, number)
        if base is bytes and cls in (bytearray, memoryview):
            return True  # as `takes` has it
        return issubclass(cls, base) or any(same_class(one, base) for one in cls.__mro__)
    except Exception:  # a class that answers for its subclasses, and could not
        return True


def _items_feed(source: Form, target: Form) -> bool:
    """`feeds` of what two containers, or two generics, hold, where both say it."""
    if not source.items or not target.items:
        return True
    if source.cls is not target.cls and not (_is_pythons(source.cls) and _is_pythons(target.cls)):
        return True  # what a person's generic is given need not be what its base holds
    if source.any_length or target.any_length:
        return all(feeds(one, other) for one in source.items for other in target.items)
    if len(source.items) != len(target.items):
        # Two tuples of two lengths; else a dict beside its keys, and the like.
        return not (source.cls is tuple and target.cls is tuple)
    return all(map(feeds, source.items, target.items))


def _is_pythons(cls: type) -> bool:
    return cls.__module__ in ("builtins", "collections", "collections.abc")
