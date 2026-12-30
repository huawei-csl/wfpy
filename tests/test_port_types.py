"""The one reading of a port's declared type (`wfpy._port_types`): the form
each way of writing a type gives, and which values a port of it takes."""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import decimal
import enum
import fractions
import inspect
import pathlib
import sys
import types
import typing
from typing import Annotated, Any, Literal, NewType, Optional, Protocol, TypedDict, TypeVar, Union

import pytest

from wfpy._port_types import (
    CLASS,
    CONTAINER,
    LITERAL,
    NONE,
    OPEN,
    RESOURCE,
    UNION,
    UNREAD,
    Form,
    read,
    same_class,
    takes,
)
from wfpy.types import File, Map, Resource


class Batch:
    pass


class LastBatch(Batch):
    pass


class Rows(list):  # type: ignore[type-arg]
    pass


@dataclasses.dataclass(frozen=True)
class Html(File):
    ext: str = ".html"


class Point(typing.NamedTuple):
    x: int


class Settings(TypedDict):
    seed: int


class Speaks(Protocol):
    def say(self) -> str: ...


class Colour(enum.Enum):
    RED = 1


class Level(enum.IntEnum):
    LOW = 1


T = TypeVar("T")
Bounded = TypeVar("Bounded", bound=Batch)
Either = TypeVar("Either", int, str)
UserId = NewType("UserId", int)
Doc = NewType("Doc", File)


class Box(typing.Generic[T]):
    pass


def _short(form: Form) -> Any:
    """A form as a row of the table writes it: its kind, then what it has."""
    if form.kind in (OPEN, UNREAD, NONE):
        return form.kind
    if form.kind == LITERAL:
        return (LITERAL, *form.values)
    if form.kind == UNION:
        return (UNION, *map(_short, form.items))
    if form.kind == RESOURCE:
        return (RESOURCE, form.cls, form.place, form.ext)
    held = tuple(map(_short, form.items))
    if form.kind == CLASS and not held:
        return form.cls
    return (form.kind, form.cls, *held, *(["..."] if form.any_length else []))


FILE = (RESOURCE, File, "file", "")

#: A type as a port declares it, the form it is read as, and its text.
READ: dict[str, tuple[Any, Any, str]] = {
    "no type": (None, OPEN, "Any"),
    "no annotation": (inspect.Parameter.empty, OPEN, "Any"),
    "Any": (Any, OPEN, "Any"),
    "object": (object, OPEN, "Any"),
    "the builtin any": (any, OPEN, "Any"),
    "a type variable": (T, OPEN, "T"),
    "a bound type variable": (Bounded, Batch, "Batch"),
    "a constrained type variable": (Either, (UNION, int, str), "int | str"),
    "int": (int, int, "int"),
    "str": (str, str, "str"),
    "None's type": (type(None), NONE, "None"),
    "a class": (Batch, Batch, "Batch"),
    "an enum": (Colour, Colour, "Colour"),
    "a generic class": (Box[int], (CLASS, Box, int), "Box[int]"),
    "a class itself": (type[int], (CLASS, type, int), "type[int]"),
    "a callable": (
        collections.abc.Callable[[int], str],
        (CLASS, collections.abc.Callable, UNREAD, str),
        "Callable[[...], str]",
    ),
    "Annotated": (Annotated[int, "pixels"], int, "int"),
    "Annotated in Annotated": (Annotated[Annotated[File, 1], 2], FILE, "File"),
    "NewType": (UserId, int, "UserId"),
    "NewType of a file": (Doc, FILE, "Doc"),
    "Literal": (Literal["a", 1, None], (LITERAL, "a", 1, None), "Literal['a', 1, None]"),
    "Optional": (Optional[int], (UNION, int, NONE), "int | None"),
    "a union": (Union[int, str], (UNION, int, str), "int | str"),
    "a union by a bar": (int | str, (UNION, int, str), "int | str"),
    "a union in a union": (
        Optional[Union[int, Annotated[Union[str, int], 1]]],
        (UNION, int, str, NONE),
        "int | str | None",
    ),
    "a union of one": (Union[int, Annotated[int, 1]], int, "int"),
    "a union with Any": (Union[int, Any], (UNION, int, OPEN), "int | Any"),
    "list": (list, (CONTAINER, list), "list"),
    "list[int]": (list[int], (CONTAINER, list, int), "list[int]"),
    "List[int]": (typing.List[int], (CONTAINER, list, int), "list[int]"),
    "a bare List": (typing.List, (CONTAINER, list), "list"),
    "list[File]": (list[File], (CONTAINER, list, FILE), "list[File]"),
    "a list of a list": (
        list[list[int]],
        (CONTAINER, list, (CONTAINER, list, int)),
        "list[list[int]]",
    ),
    "tuple[int, str]": (tuple[int, str], (CONTAINER, tuple, int, str), "tuple[int, str]"),
    "tuple[int, ...]": (tuple[int, ...], (CONTAINER, tuple, int, "..."), "tuple[int, ...]"),
    "tuple[()]": (tuple[()], (CONTAINER, tuple), "tuple"),
    "dict[str, int]": (dict[str, int], (CONTAINER, dict, str, int), "dict[str, int]"),
    "set[int]": (set[int], (CONTAINER, set, int), "set[int]"),
    "a counter": (collections.Counter[str], (CONTAINER, collections.Counter), "Counter[str]"),
    "a sequence": (
        typing.Sequence[int],
        (CONTAINER, collections.abc.Sequence, int),
        "Sequence[int]",
    ),
    "a mapping": (
        typing.Mapping[str, Any],
        (CONTAINER, collections.abc.Mapping, str, OPEN),
        "Mapping[str, Any]",
    ),
    "a list of a class's own": (Rows, (CONTAINER, Rows), "Rows"),
    "a named tuple": (Point, (CONTAINER, Point), "Point"),
    "a typed dict": (Settings, (CONTAINER, dict), "Settings"),
    "Map": (Map, (CONTAINER, Map), "Map"),
    "Map[str, int]": (Map[str, int], (CONTAINER, Map), "Map"),
    "Map()": (Map(), (CONTAINER, Map), "Map"),
    "File": (File, FILE, "File"),
    "File[...]": (File["x"], FILE, "File"),
    "File(ext=)": (File(ext=".md"), (RESOURCE, File, "file", ".md"), 'File(ext=".md")'),
    "Resource": (Resource, (RESOURCE, Resource, "", ""), "Resource"),
    "Resource by its extension": (
        Resource(".md"),
        (RESOURCE, Resource, "", ".md"),
        'Resource(ext=".md")',
    ),
    "a folder": (
        Resource(kind="folder"),
        (RESOURCE, Resource, "folder", ""),
        'Resource(kind="folder")',
    ),
    "a folder by another word": (
        File(kind=" Dir "),
        (RESOURCE, File, "folder", ""),
        'File(kind=" Dir ")',
    ),
    "an address": (
        Resource(kind="https"),
        (RESOURCE, Resource, "url", ""),
        'Resource(kind="https")',
    ),
    "a resource of another kind": (
        Resource(kind="s3"),
        (RESOURCE, Resource, "", ""),
        'Resource(kind="s3")',
    ),
    "a file class of a person's": (Html, (RESOURCE, Html, "file", ".html"), "Html"),
    "Path": (pathlib.Path, (RESOURCE, pathlib.Path, "", ""), "Path"),
    # What is not known is said so, by itself.
    "a protocol": (Speaks, UNREAD, "Speaks"),
    "a list of a protocol": (list[Speaks], (CONTAINER, list, UNREAD), "list[Speaks]"),
    "two types given for one": ((str, int), UNREAD, "(<class 'str'>, <class 'int'>)"),
    "a number": (3, UNREAD, "3"),
    "a bare Union": (Union, UNREAD, "Union"),
    # A type written as text.
    "'File'": ("File", FILE, "File"),
    "' file '": (" file ", FILE, "File"),
    "'wfpy.types.File'": ("wfpy.types.File", FILE, "File"),
    "'File(ext=)'": ("File(ext='.md')", (RESOURCE, File, "file", ".md"), 'File(ext=".md")'),
    "'Any'": ("Any", OPEN, "Any"),
    "an empty text": ("  ", OPEN, "Any"),
    "'int'": ("int", int, "int"),
    "'File | None'": ("File | None", (UNION, FILE, NONE), "File | None"),
    "'Optional[int]'": ("Optional[int]", (UNION, int, NONE), "int | None"),
    "'Union[int, str]'": ("typing.Union[int, str]", (UNION, int, str), "int | str"),
    "'list[int]'": ("list[int]", (CONTAINER, list, int), "list[int]"),
    "'List[int]'": ("List[int]", (CONTAINER, list, int), "list[int]"),
    "'tuple[int, ...]'": ("tuple[int, ...]", (CONTAINER, tuple, int, "..."), "tuple[int, ...]"),
    "'dict[str, list[int]]'": (
        "dict[str, list[int]]",
        (CONTAINER, dict, str, (CONTAINER, list, int)),
        "dict[str, list[int]]",
    ),
    "'Annotated[int, 1]'": ("Annotated[int, 1]", int, "int"),
    "'Literal[...]'": ("Literal['a', 1]", (LITERAL, "a", 1), "Literal['a', 1]"),
    "a text in a type": (Optional["File"], (UNION, FILE, NONE), "File | None"),
    "a text in a text": ("list['int']", (CONTAINER, list, int), "list[int]"),
    "a name nothing gives": ("Unknown", UNREAD, "Unknown"),
    "a list of a name nothing gives": (
        "list[Unknown]",
        (CONTAINER, list, UNREAD),
        "list[Unknown]",
    ),
    "a generic nothing gives": ("Unknown[int]", UNREAD, "Unknown[int]"),
    "a member of an enum": ("Literal[Colour.RED]", UNREAD, "Literal[Colour.RED]"),
    "a call of no type of wfpy's": ("int(3)", UNREAD, "int(3)"),
    "no type at all": ("not a type", UNREAD, "not a type"),
}


@pytest.mark.parametrize("name", READ)
def test_a_declared_type_is_read_as_one_form(name: str) -> None:
    declared, expected, text = READ[name]
    form = read(declared)
    assert (_short(form), form.text) == (expected, text)
    hash(form)  # one form of a type may be kept by it


def test_a_new_type_says_its_name() -> None:
    assert (read(UserId).new_type, read(int).new_type) == ("UserId", "")


def test_the_extension_beside_a_type_is_the_types() -> None:
    # `Port[File](ext=".md")` and `Port[File(ext=".md")]` declare one thing.
    assert read(File, ext=".md").ext == read(File(ext=".md")).ext == ".md"
    assert read(int, ext=".md") == read(int)


@pytest.mark.skipif(sys.version_info < (3, 12), reason="`type X = ...` is Python 3.12's")
def test_an_alias_is_what_it_names() -> None:
    held: dict[str, Any] = {"File": File}
    exec("type Doc = File | None\ntype Tree = list[Tree]\ntype Pair[A] = tuple[A, A]", held)
    assert _short(read(held["Doc"])) == (UNION, FILE, NONE)
    tree = read(held["Tree"])  # it names itself, and the reading ends
    assert (tree.kind, tree.cls, takes(tree, [1]), takes(tree, 1)) == (CONTAINER, list, True, False)
    depth = 0
    while tree.items:
        tree, depth = tree.items[0], depth + 1
    assert tree.kind == UNREAD and depth < 20
    assert read(held["Pair"][int]).kind == UNREAD


def test_the_names_of_a_text_are_the_callers_to_give() -> None:
    names = {"Batch": Batch, "File": str, "list": list}
    assert read("Batch", names=names.__getitem__).cls is Batch
    assert read("File", names=names.__getitem__).cls is str  # a file's own `File`
    assert read("list[Batch]", names=names.__getitem__).items[0].cls is Batch
    assert read("int", names=names.__getitem__).kind == UNREAD


def test_a_type_that_cannot_be_read_takes_everything() -> None:
    class Raises(type):
        def __getattribute__(cls, name: str) -> Any:
            raise RuntimeError(name)

        def __instancecheck__(cls, value: Any) -> bool:
            raise RuntimeError("asked")

    class Hostile(metaclass=Raises):
        pass

    form = read(Hostile)
    assert all(takes(form, value) for value in (None, 1, "a", []))

    class RaisesWhenAsked(type):
        def __instancecheck__(cls, value: Any) -> bool:
            raise RuntimeError("asked")

    class Unasked(metaclass=RaisesWhenAsked):
        pass

    form = read(Unasked)
    assert form.kind == CLASS
    assert all(takes(form, value) for value in (None, 1, "a", []))


def _numpy(name: str, base: type | None = None) -> Any:
    """A value of a class of NumPy's by its names, for a machine without it."""
    cls = type(name, (base,) if base else (), {"__module__": "numpy"})
    return cls(1) if base else cls()


A_FILE = File("a.md")

#: A type, the values a port of it takes, and those it does not.
TAKES: dict[str, tuple[Any, list[Any], list[Any]]] = {
    "no type": (None, [None, 1, "a", []], []),
    "object": (object, [None, 1, "a", []], []),
    "a protocol": (Speaks, [None, 1, "a"], []),
    "int": (int, [0, -3, Level.LOW], [True, False, 1.0, "1", None, [1], decimal.Decimal(1)]),
    "float": (
        float,
        [0.5, 3, float("nan"), float("inf"), fractions.Fraction(1, 2)],
        [True, "0.5", None, 1j, decimal.Decimal(1)],
    ),
    "complex": (complex, [1j, 0.5, 3], [True, "1j", None]),
    "bool": (bool, [True, False, _numpy("bool_"), _numpy("bool")], [0, 1, "true", None]),
    "str": (str, ["", "a"], [1, None, b"a", pathlib.Path("a"), A_FILE, ["a"]]),
    "bytes": (bytes, [b"a", bytearray(b"a"), memoryview(b"a")], ["a", None, 1]),
    "a class": (Batch, [Batch(), LastBatch()], [None, "Batch", Batch, {}]),
    "an enum": (Colour, [Colour.RED], [1, "RED", None]),
    "a generic class": (Box[int], [Box()], [1, None]),
    "a new type": (UserId, [3], [True, "3", None]),
    "a literal": (Literal["a", 1], ["a", 1], ["b", 2, True, None]),
    "a literal of a bool": (Literal[True], [True], [1, "True", False]),
    "an optional": (Optional[int], [1, None], ["1", True]),
    "a union": (Union[int, str], [1, "1"], [1.5, None, True]),
    "a union with a name not known": ("int | Unknown", [1, "a", None], []),
    "list": (list, [[], [1], Rows()], [(1,), {1}, "a", None, {}]),
    # The outer type alone: neither what it holds nor how many.
    "list[int]": (list[int], [[], ["a"], [None]], [(1,), 1]),
    "tuple[int, str]": (tuple[int, str], [(1, "a"), (), (1,), Point(1)], [[1, "a"], None]),
    "dict": (dict, [{}, {"a": 1}, collections.OrderedDict()], [[], None, "a", Map()]),
    "a typed dict": (Settings, [{}, {"seed": 1}], [[], None]),
    "Map": (Map, [{}, Map(), types.MappingProxyType({})], [[], None, "a"]),
    "a sequence": (typing.Sequence[int], [[1], (1,), "a"], [{1}, 1, None]),
    "File": (File, ["a.md", "", A_FILE, Resource("a"), pathlib.Path("a")], [42, None, b"a", []]),
    # Its extension and whether it is there are not asked.
    "a file of an extension": (File(ext=".md"), ["a.txt", A_FILE], [42, None]),
    "Path": (pathlib.Path, ["a.md", pathlib.Path("a"), A_FILE], [42, None]),
}


@pytest.mark.parametrize("name", TAKES)
def test_a_port_takes_the_values_of_its_type(name: str) -> None:
    declared, taken, refused = TAKES[name]
    form = read(declared)
    assert [value for value in taken if not takes(form, value)] == []
    assert [value for value in refused if takes(form, value)] == []


def test_numpys_numbers_are_numbers() -> None:
    np = pytest.importorskip("numpy")
    whole, half, true = np.int64(3), np.float32(0.5), np.bool_(True)
    integer, number, boolean = read(int), read(float), read(bool)
    assert [takes(integer, one) for one in (whole, half, true)] == [True, False, False]
    assert [takes(number, one) for one in (whole, half, true)] == [True, True, False]
    assert [takes(boolean, one) for one in (whole, half, true)] == [False, False, True]
    assert takes(read(np.ndarray), np.zeros(2)) and not takes(read(np.ndarray), [0, 0])
    assert not takes(read(list), np.zeros(2))


def test_a_class_loaded_twice_is_one_class(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A workflow's file is loaded by wfpy under one name, and by a module that
    # imports from it under another.
    file = tmp_path / "flow.py"
    file.write_text("class Batch:\n    pass\n\n\nclass Other:\n    pass\n")
    loaded = []
    for name in ("flow", "wfpy_loaded_flow"):
        module = types.ModuleType(name)
        module.__file__ = str(file)
        monkeypatch.setitem(sys.modules, name, module)
        exec(compile(file.read_text(), str(file), "exec"), module.__dict__)
        loaded.append(module)
    first, second = loaded
    assert takes(read(first.Batch), second.Batch())
    assert not takes(read(first.Batch), second.Other())
    assert not takes(read(first.Batch), Batch())  # of its name, in another file

    def made() -> type:
        class Local:
            pass

        return Local

    assert not same_class(made(), made())  # two classes, one written place
