"""The one reading of a port's declared type (`wfpy._port_types`): the form
each way of writing a type gives, which values a port of it takes, and which
ports may be connected."""

from __future__ import annotations

import collections
import collections.abc
import dataclasses
import decimal
import enum
import fractions
import inspect
import io
import numbers
import pathlib
import sys
import types
import typing
from typing import Annotated, Any, Literal, NewType, Optional, Protocol, TypedDict, TypeVar, Union

import pytest

from wfpy._connection_rules import End, refusal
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
    feeds,
    known_type,
    names_where,
    read,
    said_apart,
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


class TextBox(Box[str], typing.Generic[T]):
    pass


class Named(list[str], typing.Generic[T]):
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
        "Callable[[int], str]",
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
    "an open file of typing's": (typing.TextIO, UNREAD, "TextIO"),
    "typing's IO of a text": (typing.IO[str], UNREAD, "IO"),
    "an open file of typing's, as text": ("BinaryIO", UNREAD, "BinaryIO"),
    "typing's protocol of a number": (typing.SupportsInt, UNREAD, "SupportsInt"),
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
    assert (read(held["Tree"]).text, read(held["Doc"]).text) == ("Tree", "File | None")
    tree = read(held["Tree"])  # it names itself, and the reading ends
    assert (tree.kind, tree.cls, takes(tree, [1]), takes(tree, 1)) == (CONTAINER, list, True, False)
    depth = 0
    while tree.items:
        tree, depth = tree.items[0], depth + 1
    assert tree.kind == UNREAD and depth < 20
    assert read(held["Pair"][int]).kind == UNREAD


_JSON = Union[dict[str, "Json"], list["Json"], str, int, float, bool, None]  # noqa: F821
_TREE = dict[str, Optional["Tree"]]  # noqa: F821
_ODD = list["Even"]  # noqa: F821
_EVEN = dict[str, "Odd"]  # noqa: F821
_WORD = "list[Word] | int"
_NAMED = {"Json": _JSON, "Tree": _TREE, "Odd": _ODD, "Even": _EVEN, "Word": _WORD}
_NAMED |= {"own.Word": _WORD, "own.Batch": Batch}
_SAID = "dict[str, Json] | list[Json] | str | int | float | bool | None"


@pytest.mark.parametrize(
    ("declared", "text"),
    [
        (_JSON, _SAID),
        ("Json", "Json"),
        (list["Json"], "list[Json]"),  # noqa: F821
        ("bytes | Json | None", "bytes | Json | None"),
        (_TREE, "dict[str, Tree | None]"),
        (_ODD, "list[dict[str, Odd]]"),
        (_EVEN, "dict[str, list[Even]]"),
        (_WORD, "list[Word] | int"),
        ("own.Word", "own.Word"),
        ("own.Batch", "Batch"),
    ],
    ids=str,
)
def test_a_type_that_names_itself_is_said_by_its_name(declared: Any, text: str) -> None:
    form = read(declared, names=lambda name: _NAMED[name] if name in _NAMED else known_type(name))
    assert form.text == text


def test_a_type_that_names_itself_is_read_through_its_name() -> None:
    """It is short where it is said, and as deep as before for the rule."""
    names = {"Json": _JSON, "str": str}.__getitem__
    json = read(_JSON, names=names)
    assert feeds(read(dict[str, list[int]]), json) and feeds(json, read(list[dict[str, str]]))
    assert not feeds(json, read(list[bytes])) and not feeds(read(list[list[bytes]]), json)


def test_a_long_type_is_cut_where_it_is_said() -> None:
    form = read(Literal[tuple(range(200))])
    assert len(form.text) == 120
    assert form.text.startswith("Literal[0, 1, 2") and form.text.endswith("...")
    assert takes(form, 199) and not takes(form, 200)
    held = read(list[Literal[tuple(range(200))]])
    assert len(held.text) == 120 and not takes(held.items[0], 200)


def _module(monkeypatch: pytest.MonkeyPatch, name: str, json: str, holds: type) -> Any:
    """A module that has a type of each kind under the names another has."""
    module = types.ModuleType(name)
    monkeypatch.setitem(sys.modules, name, module)
    exec(_NAMES_OF_A_MODULE.format(json=json, holds=holds.__name__), vars(module))
    return module


_NAMES_OF_A_MODULE = """
import enum
import pathlib
from typing import Dict, List, NewType
from wfpy import Resource

Json = {json}
Id = NewType("Id", {holds})

class One: pass
class Place(Resource): pass
class File: pass
class Where(pathlib.PurePath): pass
class Colour(enum.Enum): RED = 1

class Box:
    class Item: pass

class Bag:
    class Item: pass

def made():
    class Item: pass
    return Item
"""

#: Two types that a text alone calls by one name, each by what gives it of the
#: modules `one` and `two`, and what a refusal says of the two.
ONE_NAME = {
    "a name of the module, as text": ("Json", "Json", "one.Json", "two.Json"),
    "in a list": ('list["Json"]', 'list["Json"]', "list[one.Json]", "list[two.Json]"),
    "a class": ("One", "One", "one.One", "two.One"),
    "a class, beside one they share": (
        "dict[int, One | None]",
        "dict[int, One | None]",
        "dict[int, one.One | None]",
        "dict[int, two.One | None]",
    ),
    "a NewType": ("Id", "Id", "one.Id", "two.Id"),
    "a member of an enum": (
        "typing.Literal[Colour.RED]",
        "typing.Literal[Colour.RED]",
        "Literal[one.Colour.RED]",
        "Literal[two.Colour.RED]",
    ),
    "a class of a function": ("made()", "made()", "one.made.Item", "two.made.Item"),
    "a class of a class": ("Box.Item", "Bag.Item", "one.Box.Item", "two.Bag.Item"),
}


@pytest.mark.parametrize("name", ONE_NAME)
def test_two_types_of_one_name_are_said_with_their_modules(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    one = _module(monkeypatch, "one", "Dict[str, 'Json']", int)
    two = _module(monkeypatch, "two", "List['Json']", str)

    def of(module: Any, written: str) -> Form:
        kinds = {**vars(module), "typing": typing}
        declared = "Json" if written == "Json" else eval(written, kinds)
        return read(declared, names=names_where(module.One))

    gives, takes, one_text, two_text = ONE_NAME[name]
    source, target = of(one, gives), of(two, takes)
    assert source.text == target.text and not feeds(source, target)
    assert said_apart(source, target) == (one_text, two_text)
    assert said_apart(target, source) == (two_text, one_text)
    said = refusal(End("a.Out", "a", type=source), End("b.In", "b", type=target))
    assert said is not None
    assert f"it gives {one_text}, and b.In takes {two_text}." in said[1]


def test_only_what_tells_two_types_apart_has_its_module(monkeypatch: pytest.MonkeyPatch) -> None:
    one = _module(monkeypatch, "one", "Dict[str, 'Json']", int)
    two = _module(monkeypatch, "two", "List['Json']", str)
    shared = Batch
    said = said_apart(read(tuple[shared, one.One, one.One]), read(tuple[shared, two.One, one.One]))
    assert said == ("tuple[Batch, one.One, One]", "tuple[Batch, two.One, One]")
    assert said_apart(read(one.Place), read(two.Place)) == ("one.Place", "two.Place")
    assert said_apart(read(one.Place(ext=".md")), read(two.Place(ext=".md"))) == (
        'one.Place(ext=".md")',
        'two.Place(ext=".md")',
    )
    assert said_apart(read(one.Where), read(two.Where)) == ("one.Where", "two.Where")
    assert said_apart(read(one.File), read(File)) == ("one.File", "wfpy.File")
    list_of_one = type("list", (), {"__module__": "one"})
    assert said_apart(read(list_of_one), read(list)) == ("one.list", "list")
    # Where the texts differ, no module is said, and none in a text by itself.
    assert read(Union[one.One, two.One, None]).text == "One | None"
    assert said_apart(read(one.One), read(two.Where)) == ("One", "Where")


def test_two_types_that_no_name_tells_apart_are_said_as_two(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    one = _module(monkeypatch, "one", "int", int)
    source, target = read(one.made()), read(one.made())
    assert not feeds(source, target)
    assert said_apart(source, target) == ("Item", "another Item")


def test_the_module_of_a_workflow_s_file_is_said_as_its_file_is_called(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """wfpy loads it under a name of its own."""
    flow = _module(monkeypatch, "__wfpy_user_module__", "int", int)
    flow.__file__ = "/somewhere/flow.py"
    two = _module(monkeypatch, "two", "int", int)
    assert said_apart(read(flow.One), read(two.One)) == ("flow.One", "two.One")


@pytest.mark.parametrize("parts_at", range(60, 200))
def test_two_long_types_are_quoted_from_where_they_part(parts_at: int) -> None:
    """The cut hides no place where they do, after so many characters."""
    literal = Literal["x" * (parts_at - len("dict[Literal[''], "))]
    source, target = read(dict[literal, int]), read(dict[literal, str])
    whole = [f"dict[{read(literal).written}, {end}]" for end in ("int", "str")]
    assert whole[0].index("int") == whole[1].index("str") == parts_at
    said = said_apart(source, target)
    assert said[0] != said[1] and not feeds(source, target)
    for text, of in zip(said, whole):
        assert len(text) <= 120
        if len(of) <= 120:
            assert text == of  # nothing is cut
        elif parts_at < 117:
            assert text == f"{of[:117]}..."
        else:  # from a little before that place
            assert text.startswith("...") and text.endswith(of[parts_at:])
            assert of.endswith(text[3:]) and 5 < len(text) < 40


def test_a_quote_from_where_two_types_part_begins_at_a_word() -> None:
    many = (int, str, list[bytes]) * 10
    assert said_apart(read(tuple[(*many, int)]), read(tuple[(*many, str)])) == (
        "...int, str, list[bytes], int]",
        "...int, str, list[bytes], str]",
    )
    # One text may go on where the other ends.
    three = Union[tuple[(int,) * 40], None], Union[tuple[(int,) * 40], None, bytes]
    said = said_apart(read(three[0]), read(three[1]))
    assert said[0].endswith("int] | None") and said[1] == f"{said[0]} | bytes"
    # What follows is cut in its turn.
    for before in range(0, 40):
        two = [read(Literal["y" * (100 + before) + one + "z" * 200]) for one in "ab"]
        texts = said_apart(two[0], two[1])
        assert texts[0] != texts[1] and max(map(len, texts)) == 120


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
    # No open file is an instance of these classes of typing's.
    "TextIO": (typing.TextIO, [io.StringIO(), io.TextIOWrapper(io.BytesIO())], []),
    "IO[str]": (typing.IO[str], [io.StringIO()], []),
    "BinaryIO": (typing.BinaryIO, [io.BytesIO()], []),
    "SupportsInt": (typing.SupportsInt, [1, 0.5], []),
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
    assert feeds(read(np.bool_), boolean) and feeds(boolean, read(np.bool_))
    assert feeds(read(np.number), number) and feeds(integer, read(np.generic))
    assert not feeds(read(np.bool_), integer) and not feeds(read(np.number), boolean)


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


A_FOLDER = Resource(kind="folder")

#: Two types that go together, the source first.
FEEDS: dict[str, tuple[Any, Any]] = {
    "one type": (int, int),
    "no type on the one side": (None, int),
    "no type on the other": (int, any),
    "a type that is not known": ("Unknown", int),
    "an int into a float": (int, float),
    "an int into a complex": (int, complex),
    "a fraction into a float": (fractions.Fraction, float),
    "an enum of ints into an int": (Level, int),
    "a class into its base": (LastBatch, Batch),
    "a class into one made from it": (Batch, LastBatch),
    "a new type into its base": (UserId, int),
    "a union by one member": (Union[int, str], str),
    "into a union, by one member": (int, Union[str, float]),
    "two unions that share a member": (Union[int, str], Union[str, bytes]),
    "an optional": (Optional[int], int),
    "a literal into its class": (Literal["a", 3], str),
    "a class into a literal": (str, Literal["a"]),
    "None into None": (type(None), type(None)),
    "None into any value": (type(None), Any),
    "None into an optional": (type(None), Optional[int]),
    "a bytearray into bytes": (bytearray, bytes),
    "a list that does not say its items": (list, list[int]),
    "a list into one that does not say its items": (list[int], list),
    "lists of an int and of a float": (list[int], list[float]),
    "a list of anything": (list[Any], list[int]),
    "a list into a sequence": (list[int], typing.Sequence[int]),
    "a list class of a person's": (Rows, list),
    "a generic made from another": (TextBox[int], Box[str]),
    "a generic list of a person's": (Named[int], list[str]),
    "a tuple of any length": (tuple[int, ...], tuple[int, int, int]),
    "a dict into a mapping": (dict[str, int], typing.Mapping[str, int]),
    "a dict into the keys it gives": (dict[str, int], typing.Iterable[str]),
    "a Map and a dict": (Map, dict[str, int]),
    "a dict and a Map": (dict, Map),
    "a typed dict into a dict": (Settings, dict),
    "a named tuple into a tuple": (Point, tuple),
    "a file into a file": (File, File),
    "a file into one of an extension": (File, File(ext=".md")),
    "a file into a resource that does not say": (File, Resource),
    "a file into a text": (File, str),
    "a file into a path": (File, pathlib.Path),
    "a path into a file": (pathlib.Path, File),
    "a path into a text": (pathlib.Path, str),
    "a folder into a folder": (A_FOLDER, File(kind="dir")),
    "a list of files into one of texts": (list[File], list[str]),
    # An extension is its port's: `_connection_rules.refusal` holds it.
    "two extensions": (File(ext=".md"), File(ext=".txt")),
}

#: Two types that do not.
FEEDS_NOT: dict[str, tuple[Any, Any]] = {
    "an int into a text": (int, str),
    "a text into an int": (str, int),
    "a float into an int": (float, int),
    "a bool into an int": (bool, int),
    "a bool into a float": (bool, float),
    "an int into a bool": (int, bool),
    "a decimal into a float": (decimal.Decimal, float),
    "two classes": (Batch, Box),
    "two unions that share None alone": (Optional[int], Optional[str]),
    "None into an int": (type(None), int),
    "a literal into another class": (Literal["a"], int),
    "a literal of a bool into an int": (Literal[True], int),
    "bytes into a text": (bytes, str),
    "a list into a tuple": (list, tuple),
    "a list into an item": (list[int], int),
    "lists of an int and of a text": (list[int], list[str]),
    "dicts of an int and of a text": (dict[str, int], dict[str, str]),
    "tuples of two lengths": (tuple[int, int], tuple[int, int, int]),
    "tuples of two orders": (tuple[int, str], tuple[str, int]),
    "tuples of any length": (tuple[int, ...], tuple[str, ...]),
    "a generic class of two types": (Box[int], Box[str]),
    "a text into a file": (str, File),
    "a text into a path": (str, pathlib.Path),
    "an int into a file": (int, File),
    "a file into an int": (File, int),
    "a file into a list of files": (File, list[File]),
    "a folder into a file": (A_FOLDER, File),
    "a file into a folder": (File, A_FOLDER),
    "an address into a file": (Resource(kind="url"), File(ext=".md")),
    "a list of texts into one of files": (list[str], list[File]),
}


@pytest.mark.parametrize("name", FEEDS)
def test_two_ports_whose_types_go_together(name: str) -> None:
    source, target = FEEDS[name]
    assert feeds(read(source), read(target))


@pytest.mark.parametrize("name", FEEDS_NOT)
def test_two_ports_whose_types_do_not(name: str) -> None:
    source, target = FEEDS_NOT[name]
    assert not feeds(read(source), read(target))


def test_a_connection_is_not_refused_for_a_value_both_ports_take() -> None:
    """The rule of a connection forbids nothing the rule of a firing would
    let through, but ``None``, a text or a path that a port of files takes, and
    a whole number on a port of floats, which goes into no port of ints."""
    aside = (str, pathlib.Path, type(None))
    values = [value for _, taken, _ in TAKES.values() for value in taken]
    forms = {name: read(declared) for name, (declared, _, _) in TAKES.items()}
    for source, one in forms.items():
        for target, other in forms.items():
            both = [v for v in values if takes(one, v) and takes(other, v)]
            both = [v for v in both if type(v) not in aside]
            if source in ("float", "complex"):
                both = [v for v in both if not isinstance(v, (float, numbers.Rational))]
            assert feeds(one, other) or not both, (source, target, both)


def test_a_class_loaded_twice_feeds_itself() -> None:
    loaded = [type("Batch", (), {"__module__": "flow"}) for _ in range(2)]
    assert feeds(read(loaded[0]), read(loaded[1]))
    made = type("LastBatch", (loaded[1],), {"__module__": "flow"})
    assert feeds(read(made), read(loaded[0])) and feeds(read(loaded[0]), read(made))


def test_a_type_of_numpys_goes_with_what_its_values_go_with() -> None:
    """By stand-ins of NumPy's classes, for a machine without it."""

    def made(name: str, *bases: type) -> type:
        return type(name, bases, {"__module__": "numpy"})

    generic = made("generic")
    number = made("number", generic)
    whole, half = made("int64", number), made("float64", number, float)
    numbers.Integral.register(whole)
    text, true = made("str_", str, generic), made("bool_", generic)

    def goes(one: type, other: type) -> bool:
        both = feeds(read(one), read(other)), feeds(read(other), read(one))
        assert both[0] is both[1]
        return both[0]

    assert goes(true, bool) and goes(generic, bool) and not goes(number, bool)
    assert not goes(true, int) and not goes(true, whole)
    assert goes(number, int) and goes(number, float) and not goes(number, str)
    assert goes(generic, int) and goes(generic, str) and goes(generic, text)
    assert feeds(read(whole), read(float)) and not feeds(read(half), read(int))


def test_a_class_that_cannot_say_what_it_is_feeds_every_port() -> None:
    class RaisesWhenAsked(type):
        def __subclasscheck__(cls, other: type) -> bool:
            raise RuntimeError("asked")

    class Unasked(metaclass=RaisesWhenAsked):
        pass

    assert feeds(read(Unasked), read(int)) and feeds(read(int), read(Unasked))


def test_the_name_of_a_type_wfpy_knows() -> None:
    assert known_type("typing.Any") is Any and known_type("File") is File
    with pytest.raises(LookupError):
        known_type("Batch")
