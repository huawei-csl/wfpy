"""A token is a value of its own.

Nodes share nothing but queues, so nothing a node does after its firing has
sent a value, and nothing another consumer does, changes what a consumer
reads. Both ends of a queue hold that, by copies and not by a convention:

- **At the send** (`send`, `sealed`) the value is copied once. The copy is the
  token: it is shared by the queues of every consumer, and no task's code ever
  holds it, so nothing can change it while it waits.
- **At each read by a task's own code** (`own`) the token is copied again: the
  action works on a copy of its own, and a guard looks at one of its own. A
  guard whose code never reads a token is given the token itself, with the two
  limits `unread_by` says.

The token itself is what a failed firing gives back, what the checkpoint and
the journal write and what the journal's digest is made of, so each of them
says what was sent, whatever the action did to its copy. wfpy's own hand-overs
(a nested workflow's feed, its output, an ``if_``'s token) pass the token on
with no copy (`hand_on`).

A value that nothing can change is handed on as it is, at both ends
(`_AS_IT_IS`). Everything else is copied as Python copies it (`copy.deepcopy`:
a class's ``__deepcopy__``, else its ``__reduce_ex__``), by a walk of this
module's own for four reasons: a list of numbers is copied at the speed of C,
an exception is copied by its state (`_exception`), so is a picture of Pillow
(`_picture`), and a value that cannot be copied is known, so that the error can
name it (`TokenNotCopied`). A copy is whole, or it is refused.

What stays shared, since a copy does not reach it: what a function holds (its
closure, its defaults), what a ``weakref`` leads to, and the ``bytearray`` a
``re.Match`` was made over.
"""

from __future__ import annotations

import builtins
import collections
import contextlib
import copyreg
import datetime
import decimal
import dis
import enum
import fractions
import inspect
import io
import ipaddress
import itertools
import operator
import pathlib
import re
import sys
import threading
import types
import uuid
import weakref
from collections.abc import Callable, Iterable
from typing import Any

from wfpy._run_artifacts import _record_edge_token

#: The types of Python whose values nothing can change, but for a time zone's
#: (`_is_a_zone`).
_NEVER_CHANGE: frozenset[type] = frozenset(
    {
        *(type(None), bool, int, float, complex, str, bytes, range, object),
        *(type(...), type(NotImplemented), re.Pattern, re.Match),
        *(pathlib.PosixPath, pathlib.WindowsPath, pathlib.PurePosixPath, pathlib.PureWindowsPath),
        # A `datetime` and a `time` hold a time zone, which may be of a
        # person's own class: `_dated`.
        *(datetime.date, datetime.timedelta, datetime.timezone),
        *(decimal.Decimal, fractions.Fraction, uuid.UUID),
        *(ipaddress.IPv4Address, ipaddress.IPv6Address),
    }
)

#: The types whose values go on a queue as they are: those, and code, which
#: `copy.deepcopy` does not copy either and every node reaches by an import.
#: By the exact type, since a subclass may hold more. So a frozen dataclass is
#: not here: its fields may hold a list, and are copied. Nor is the token an
#: action returns as it was given it: that it is the same object does not say
#: that the action left it alone, or that it keeps none on ``self``.
_AS_IT_IS: frozenset[type] = _NEVER_CHANGE | {
    *(type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType, types.CodeType),
    *(property, weakref.ref),
}


def own(value: Any, memo: dict[int, Any] | None = None) -> Any:
    """A copy of *value* that shares nothing with it that can change; *value*
    itself where nothing can change it. Raises `_NotCopied`."""
    if type(value) in _AS_IT_IS:
        return value
    return _copy(value, {} if memo is None else memo)


class _NotCopied(Exception):
    """What of a value cannot be copied, and why."""

    def __init__(self, value: Any, reason: BaseException) -> None:
        super().__init__(value, reason)
        self.value = value
        self.reason = reason


def _copy(value: Any, memo: dict[int, Any]) -> Any:
    cls = type(value)
    if cls in _AS_IT_IS:
        return value
    known = memo.get(id(value), memo)
    if known is not memo:
        return known
    if issubclass(cls, (type, enum.Enum)) or _is_a_zone(cls):
        return value  # one of a kind
    copier = _COPIERS.get(cls)
    try:
        if copier is not None:
            return copier(value, memo)
        # Asked of the class, as Python asks for its special methods: a value
        # may answer for any name (a dict whose keys are its attributes, an
        # object that hands its attributes on).
        by_the_class = getattr(cls, "__deepcopy__", None)
        if by_the_class is not None:
            # One that returns the value itself says that nothing can change
            # it, and is taken at its word.
            new = by_the_class(value, memo)
        elif issubclass(cls, BaseException):
            new = _exception(value, memo)
        elif _is_a_picture(cls):
            new = _picture(value, memo)
        elif issubclass(cls, io.IOBase) and value.closed:
            new = value  # nobody reads it, or writes to it, any more
        else:
            new = _made_again(value, memo)
    except (_NotCopied, RecursionError, MemoryError):
        raise
    except Exception as exc:
        raise _NotCopied(value, exc) from exc
    if new is not value:
        memo[id(value)] = new
        _keep(value, memo)
    return new


def _keep(value: Any, memo: dict[int, Any]) -> None:
    """Keep *value* until the copy is whole: the memo knows a value by its
    id, which Python gives to another one once the value is gone. In the
    place `copy.deepcopy` keeps its own, whose memo this is too."""
    memo.setdefault(id(memo), []).append(value)


# ── The containers of Python ─────────────────────────────────────────────


#: The items looked at in one call into C, which holds the interpreter's lock:
#: a list of any length leaves the other threads their turns (a stop's).
_AT_ONCE = 1 << 16


def _list(value: list[Any], memo: dict[int, Any]) -> list[Any]:
    new: list[Any] = []
    memo[id(value)] = new
    for start in range(0, len(value), _AT_ONCE):
        part = value[start : start + _AT_ONCE]
        if _AS_IT_IS.issuperset(map(type, part)):
            new.extend(part)
        else:
            for item in part:
                new.append(item if type(item) in _AS_IT_IS else _copy(item, memo))
    return new


def _nothing_can_change(items: Iterable[Any]) -> bool:
    kinds = map(type, items)
    while part := set(itertools.islice(kinds, _AT_ONCE)):
        if not part <= _AS_IT_IS:
            return False
    return True


def _dict(value: dict[Any, Any], memo: dict[int, Any]) -> dict[Any, Any]:
    new: dict[Any, Any] = {}
    memo[id(value)] = new
    for key, item in value.items():
        if type(key) not in _AS_IT_IS:
            key = _copy(key, memo)
        new[key] = item if type(item) in _AS_IT_IS else _copy(item, memo)
    return new


def _tuple(value: tuple[Any, ...], memo: dict[int, Any]) -> tuple[Any, ...]:
    if _nothing_can_change(value):
        return value
    items = tuple(_copy(item, memo) for item in value)
    # A value that holds itself through this tuple was copied on the way.
    known: tuple[Any, ...] | None = memo.get(id(value))
    if known is not None:
        return known
    if all(map(operator.is_, items, value)):
        return value
    memo[id(value)] = items
    return items


def _set(value: set[Any], memo: dict[int, Any]) -> set[Any]:
    new = memo[id(value)] = {_copy(item, memo) for item in value}
    return new


def _frozenset(value: frozenset[Any], memo: dict[int, Any]) -> frozenset[Any]:
    if _nothing_can_change(value):
        return value
    new = memo[id(value)] = frozenset(_copy(item, memo) for item in value)
    return new


def _method(value: types.MethodType, memo: dict[int, Any]) -> types.MethodType:
    return type(value)(value.__func__, _copy(value.__self__, memo))


def _view(name: str) -> Callable[[Any, dict[int, Any]], Any]:
    """The copy of a dict's ``keys()``, ``values()`` or ``items()``: the same
    look at a copy of the dict."""

    def copier(value: Any, memo: dict[int, Any]) -> Any:
        held = value.mapping.copy()
        _keep(held, memo)
        return getattr(_copy(held, memo), name)()

    return copier


def _proxy(value: types.MappingProxyType[Any, Any], memo: dict[int, Any]) -> Any:
    held = value.copy()
    _keep(held, memo)
    return types.MappingProxyType(_copy(held, memo))


def _dated(value: Any, memo: dict[int, Any]) -> Any:
    """A ``datetime`` or a ``time``: as it is, but for a time zone of a class
    that may hold more."""
    zone = type(value.tzinfo)
    return value if zone in _NEVER_CHANGE or _is_a_zone(zone) else _made_again(value, memo)


def _is_a_zone(cls: type) -> bool:
    """Whether *cls* is ``zoneinfo.ZoneInfo``, whose values nothing can change.
    Whoever has one has imported its module. wfpy does not as it is imported:
    that reads how Python was built (``sysconfig``), which not every Python
    can say (the tests' stand-in for macOS)."""
    return cls is getattr(sys.modules.get("zoneinfo"), "ZoneInfo", None)


def _refused(value: Any, memo: dict[int, Any]) -> Any:
    """A ``TemporaryDirectory``'s clean-up is tied to the first one: Python
    would copy the object, and remove its folder as the sender's went."""
    raise _NotCopied(value, TypeError("it cleans up after the first one"))


_ORDERED: collections.OrderedDict[Any, Any] = collections.OrderedDict()
_COPIERS: dict[type, Callable[[Any, dict[int, Any]], Any]] = {
    list: _list,
    dict: _dict,
    tuple: _tuple,
    set: _set,
    frozenset: _frozenset,
    types.MethodType: _method,
    types.MappingProxyType: _proxy,
    datetime.datetime: _dated,
    datetime.time: _dated,
    weakref.finalize: _refused,
    **{type(getattr({}, name)()): _view(name) for name in ("keys", "values", "items")},
    **{type(getattr(_ORDERED, name)()): _view(name) for name in ("keys", "values", "items")},
}


# ── A class's values ─────────────────────────────────────────────────────


def _made_again(value: Any, memo: dict[int, Any]) -> Any:
    """A copy of *value* made of what it reduces to, as `copy.deepcopy` makes
    one of a class with no ``__deepcopy__``."""
    reductor = copyreg.dispatch_table.get(type(value))
    reduced = reductor(value) if reductor is not None else _reduced(value)
    if isinstance(reduced, str):
        return value  # known by a name of its module: one of a kind
    _keep(reduced, memo)
    make, args = reduced[:2]
    state, items, pairs, setter = (*reduced[2:], None, None, None, None)[:4]
    new = make(*[_copy(arg, memo) for arg in args])
    memo[id(value)] = new
    if state is not None:
        state = _dict(state, memo) if type(state) is dict else _copy(state, memo)
        if setter is not None:
            setter(new, state)
        elif hasattr(type(new), "__setstate__"):
            new.__setstate__(state)
        else:
            slots = None
            if isinstance(state, tuple) and len(state) == 2:
                state, slots = state
            if state:
                new.__dict__.update(state)
            for name, held in (slots or {}).items():
                setattr(new, name, held)
    for item in items or ():
        _keep(item, memo)
        new.append(_copy(item, memo))
    for key, item in pairs or ():
        _keep((key, item), memo)
        new[_copy(key, memo)] = _copy(item, memo)
    return new


def _reduced(value: Any) -> Any:
    """What *value* reduces to, by Python's own rule."""
    cls = type(value)
    if (
        sys.version_info >= (3, 11)
        or not hasattr(cls, "__getattr__")
        or hasattr(cls, "__getstate__")
        or any({"__reduce__", "__reduce_ex__"} & vars(owner).keys() for owner in cls.__mro__[:-1])
    ):
        return value.__reduce_ex__(4)
    # Python 3.10 asks the value for its ``__getstate__``, and not the class:
    # the ``__getattr__`` of one that hands its attributes on answers, with
    # the state of another object. So the rule is written out here (`copyreg`
    # and `object.__reduce_ex__`, protocol 4), asked of the class.
    named: dict[str, Any] = {}
    if hasattr(cls, "__getnewargs_ex__"):
        args, named = value.__getnewargs_ex__()
    else:
        args = value.__getnewargs__() if hasattr(cls, "__getnewargs__") else ()
    slots = copyreg._slotnames(cls)  # type: ignore[attr-defined]
    if not (args or named or isinstance(value, (list, dict))):
        room = object.__basicsize__ + 8 * len(slots)
        room += 8 * (bool(cls.__dictoffset__) + bool(cls.__weakrefoffset__))
        if cls.__itemsize__ or cls.__basicsize__ > room:
            raise TypeError(f"cannot pickle {cls.__name__!r} object")
    state = value.__dict__ if cls.__dictoffset__ else None
    held = {name: getattr(value, name) for name in slots if hasattr(value, name)}
    return (
        copyreg.__newobj_ex__ if named else copyreg.__newobj__,  # type: ignore[attr-defined]
        (cls, args, named) if named else (cls, *args),
        (state, held) if held else state,
        iter(value) if isinstance(value, list) else None,
        iter(value.items()) if isinstance(value, dict) else None,
    )


# ── A picture of Pillow ──────────────────────────────────────────────────


#: The memo's key that says a picture was copied (every other is an `id`).
_A_PICTURE = -1

#: What a picture opened from a file keeps to read on in it: the open file,
#: and what decodes it. A picture that is read whole has no more use for them.
_OF_THE_FILE = frozenset({"fp", "_fp", "map", "png", "_decoder"})


def _is_a_picture(cls: type) -> bool:
    pillow = sys.modules.get("PIL.Image")  # never imported for the question
    return pillow is not None and issubclass(cls, pillow.Image)


def _picture(value: Any, memo: dict[int, Any]) -> Any:
    """A copy of a picture of Pillow, whole.

    Pillow's own state is the pixels, the palette and ``info``. It leaves out
    without a word what a picture opened from a file holds beside them: the
    ``text`` of a PNG, the tags of a TIFF, how many frames there are. So each
    attribute is copied, and the pixels as Pillow copies them. A picture opened
    from a file is read whole first. One of several frames reads each from its
    file when it is asked for: it has no copy that is whole."""
    frames = getattr(value, "n_frames", 1)
    if frames > 1:
        raise _NotCopied(value, _Said(f"a picture file of {frames} frames", _A_FRAME))
    value.load()
    pixels = type(value.im)
    new: Any = object.__new__(type(value))
    memo[id(value)] = new
    memo[_A_PICTURE] = True
    of_the_file = _OF_THE_FILE if "fp" in vars(value) else frozenset()
    for name, held in list(vars(value).items()):
        if name in of_the_file:
            held = None
        elif type(held) is pixels:
            held = held.copy()
        else:
            held = _copy(held, memo)
        new.__dict__[name] = held
    return new


class _Said(Exception):
    """Why a value has no copy, in words of its own: what it is, and what to
    send instead."""


_A_FRAME = "Send its path (a File), or the frame you need, picture.copy()."


# ── An exception ─────────────────────────────────────────────────────────


#: The attributes of an exception `_exception` copies by name, or that are no
#: state of it.
_BY_NAME = frozenset(
    {"args", "__dict__", "__weakref__", "__traceback__"}
    | {"__cause__", "__context__", "__suppress_context__"}
)


def _exception(value: BaseException, memo: dict[int, Any]) -> BaseException:
    """A copy of an exception, by its state.

    Python copies one by calling its class again with ``args``, the arguments
    of `BaseException`. A class whose constructor takes others defeats that:
    ``def __init__(self, port, reason)`` raises, and ``def __init__(self,
    name): super().__init__(f"no {name}")`` gives "no no x" without a word. So
    the class is asked for a new one without its ``__init__``, and what the
    first holds is put on it: ``args``, the attributes, what a class of
    Python's keeps in fields (an ``OSError``'s ``errno``), its cause and
    context, each a copy. A class that says how it is reduced is believed
    first.

    The traceback is handed on as it is. It is the record of a call that
    ended, a node that prints the error reads it, and raising the copy makes a
    new one in front of it: nothing a node does with its copy changes it."""
    new = None
    if _says_how_it_is_reduced(type(value)):
        try:
            new = _made_again(value, memo)
        except (RecursionError, MemoryError):
            raise
        except Exception:  # its constructor takes other arguments
            memo.pop(id(value), None)
    if new is None:
        new = _by_its_state(value, memo)
    if new is not value and isinstance(new, BaseException):
        memo[id(value)] = new
        new.__cause__ = _copy(value.__cause__, memo)
        new.__context__ = _copy(value.__context__, memo)
        new.__suppress_context__ = value.__suppress_context__
        new.__traceback__ = value.__traceback__
    return new


def _says_how_it_is_reduced(cls: type) -> bool:
    for owner in cls.__mro__:
        if "__reduce__" in vars(owner) or "__reduce_ex__" in vars(owner):
            return owner.__module__ != "builtins"
    return False


def _by_its_state(value: BaseException, memo: dict[int, Any]) -> BaseException:
    cls = type(value)
    args = _copy(value.args, memo)
    pythons_own = next(owner for owner in cls.__mro__ if owner.__module__ == "builtins")
    new: BaseException = pythons_own.__new__(cls, *args)
    memo[id(value)] = new
    new.args = args
    for owner in cls.__mro__:
        for name, field in vars(owner).items():
            if name in _BY_NAME or not isinstance(
                field, (types.MemberDescriptorType, types.GetSetDescriptorType)
            ):
                continue
            if owner is AttributeError and name == "obj":
                continue  # what lacked the attribute: Python leaves it out too
            try:
                held = field.__get__(value, cls)
            except (AttributeError, TypeError):
                continue  # a slot nothing was put in
            with contextlib.suppress(AttributeError, TypeError):
                # An unset field reads as None, and is not one set to None:
                # an `OSError` would say "-> None" of its second file.
                if field.__get__(new, cls) is held:
                    continue
            held = _copy(held, memo)
            with contextlib.suppress(AttributeError, TypeError):
                # Not one that is only read, which the class made of `args`.
                field.__set__(new, held)
    new.__dict__.update(_copy(value.__dict__, memo))
    return new


# ── What cannot be copied ────────────────────────────────────────────────


class TokenNotCopied(TypeError):
    """A value on a port that has no copy (a generator, an open file, a
    lock): no node could have its own, so the firing that sent it does not
    happen. Said to the person as ``Error:`` with no traceback, which would
    show wfpy's own lines alone: the task that made the value has returned."""

    #: What to send in the place of the value, where no part of it has a copy.
    instead = ""


def sealed(value: Any, where: str, memo: dict[int, Any] | None = None) -> Any:
    """The token of *value*: a copy no task's code holds. *where* says the
    port in the error of a value that cannot be copied (`port_said`)."""
    try:
        return own(value, memo)
    except RecursionError:
        raise TokenNotCopied(
            f"{_kind_of(value)} cannot {where}: it is nested too deeply to copy, and {_EACH}. "
            "Send it flatter, or write it to a file and send the file."
        ) from None
    except _NotCopied as exc:
        if isinstance(exc.reason, RuntimeError) and "during iteration" in str(exc.reason):
            raise TokenNotCopied(
                f"{_kind_of(value)} cannot {where}: it was changed while wfpy copied it. "
                "Send it once nothing changes it any more (a thread the task started)."
            ) from exc.reason
        kind, advice = _said_of(exc, value)
        if exc.value is value:
            said = f"{kind[:1].upper()}{kind[1:]} cannot {where}: {_EACH}, and this has none"
        else:
            said = f"{_kind_of(value)} cannot {where}: it holds {kind}, and {_EACH}"
        refused = TokenNotCopied(f"{said}. {advice}")
        refused.instead = advice if exc.value is value else ""
        raise refused from exc.reason


_EACH = "wfpy gives each node its own copy of a token"


def port_said(plan: Any, node: str, port: str) -> str:
    """Where a token goes, in the words of `sealed`: a nested node by the
    path of its instances."""
    path = "/".join([*(getattr(plan, "overlay_path_prefix", None) or []), node])
    return f"go on a port ({path}.{port})"


def _kind_of(value: Any) -> str:
    name = type(value).__name__
    return f"{'An' if name[:1].upper() in 'AEIOU' else 'A'} {name}"


#: What to send in the place of a generator.
A_LIST_OF_IT = "Send a list of its items."

#: What cannot be copied, in plain words, and what to send in its place.
_KINDS: tuple[tuple[Any, str, str], ...] = (
    (types.GeneratorType, "a generator", A_LIST_OF_IT),
    (
        (types.CoroutineType, types.AsyncGeneratorType),
        "a coroutine",
        "Run it in the task, and send what it returns.",
    ),
    (io.IOBase, "an open file", "Send its path (a File), or what it holds."),
    (memoryview, "a memoryview", "Send bytes(it)."),
    (weakref.finalize, "a clean-up of its own", ""),
    ((type(threading.Lock()), type(threading.RLock())), "a lock", ""),
)


def _said_of(exc: _NotCopied, whole: Any) -> tuple[str, str]:
    """The kind of the value that cannot be copied, and what to send in the
    place of *whole*, which is it or holds it."""
    value = exc.value
    if isinstance(exc.reason, _Said):
        kind, advice = exc.reason.args
        return kind, advice
    said = next((row[1:] for row in _KINDS if isinstance(value, row[0])), None)
    kind, advice = said or (_kind_of(value), "")
    if said is None:
        kind = kind[:1].lower() + kind[1:]
        if hasattr(type(value), "__next__"):
            advice = A_LIST_OF_IT
    if isinstance(whole, BaseException):
        advice = "Send its text, str(error), or an exception that holds only data."
    if not advice:
        # What the next node is to make for itself: the lock of a list of
        # locks, the queue that holds a lock.
        held = type(whole) in _COPIERS or whole is value
        made = kind.split(" ", 1)[1] if held else type(whole).__name__
        advice = (
            "Send data (text, numbers, a list, a dict, a dataclass, a File), and make the "
            f"{made} in the node that uses it."
        )
        if said is None:
            advice += f" Python says: {type(exc.reason).__name__}: {exc.reason}"
    return kind, advice


# ── What a guard looks at ────────────────────────────────────────────────

#: By these, code comes at a variable without naming it: a call's variables
#: all at once, code made of a text, or the frame of a call.
_ALL_VARIABLES: tuple[Any, ...] = (
    *(builtins.locals, builtins.vars, builtins.eval, builtins.exec, builtins.breakpoint),
    *(sys._getframe, sys._current_frames),
    *(inspect.currentframe, inspect.stack, inspect.trace, inspect.getargvalues),
)
_ALL_VARIABLES_NAMES = {found.__name__ for found in _ALL_VARIABLES} | {
    *("set_trace", "f_locals", "f_back", "tb_frame")
}

#: A function whose call takes its arguments in one, or runs nothing yet.
_NOT_ONE_BY_ONE = (
    *(inspect.CO_VARARGS, inspect.CO_VARKEYWORDS, inspect.CO_GENERATOR),
    *(inspect.CO_COROUTINE, inspect.CO_ASYNC_GENERATOR),
)


def unread_by(guard: Any) -> frozenset[int]:
    """Which of its tokens *guard* never reads, by their places after ``self``:
    ``image`` of ``lambda self, image: len(self._pictures) < self._count``.

    Read from the code Python runs, and never guessed: whatever is in doubt is
    read. That is a parameter the code names in any way (a function inside it
    too, or a text: a query finds its caller's variables by those), each one
    where the code can come at its variables without their names, and each one
    of a guard that is not a plain function.

    Two things no reading of this code shows. One is a function it calls that
    looks at its caller's frame. The other is one of `_ALL_VARIABLES` that the
    guard calls by another name, unless that is a global of its module, a
    default or a variable of its closure as the guard is first asked: an
    attribute of an object or a module, an item of a dict or a list, a
    ``partial``, a global set during the run. So the token itself is handed
    over, and no stand-in: each finds what was sent. What it changes there stays
    changed, for the action and for every other node."""
    if type(guard) is not types.FunctionType or hasattr(guard, "__wrapped__"):
        return frozenset()
    code = guard.__code__
    if any(code.co_flags & flag for flag in _NOT_ONE_BY_ONE):
        return frozenset()
    names, words = _names_in(code)
    held = [guard.__globals__.get(name) for name in names]
    held += [*(guard.__defaults__ or ()), *(guard.__kwdefaults__ or {}).values()]
    for cell in guard.__closure__ or ():
        with contextlib.suppress(ValueError):  # nothing is in it yet
            held.append(cell.cell_contents)
    if any(one is way for one in held for way in _ALL_VARIABLES):
        return frozenset()
    if (names | words) & _ALL_VARIABLES_NAMES:
        return frozenset()
    said = words.union(code.co_cellvars)
    for step in dis.get_instructions(code):
        # Any but one that names an attribute or a global, whatever it does, and
        # whichever a Python to come has. One may be of two variables.
        if step.opcode not in dis.hasname:
            both = step.argval if isinstance(step.argval, tuple) else (step.argval,)
            said.update(one for one in both if isinstance(one, str))
    parameters = code.co_varnames[1 : code.co_argcount]
    return frozenset(place for place, name in enumerate(parameters) if name not in said)


def _names_in(code: types.CodeType) -> tuple[set[str], set[str]]:
    """The globals and attributes the code names, and the words of the texts it
    uses, with those of the functions inside it."""
    names, words = set(code.co_names), set[str]()
    used = [step.argval for step in dis.get_instructions(code) if step.opcode in dis.hasconst]
    while used:
        one = used.pop()
        if type(one) is str:  # on 3.10 the name of a function inside is one
            words.update(re.findall(r"\w+", one.replace("<locals>", "")))
        elif type(one) is tuple or type(one) is frozenset:
            used.extend(one)
        elif type(one) is types.CodeType:
            inside = _names_in(one)
            names |= inside[0]
            words |= inside[1]
    return names, words


class Asked:
    """The tokens a guard is asked about, and the copy of them it looks at.

    A guard that refuses is asked again at each step of the run while its
    tokens wait, whatever node made the step, and a copy of a long list at each
    is most of a run. So the copy it refused on is kept for it, which no other
    code has, and is what it looks at the next time, as long as it equals the
    tokens. It is asked once each time, as often as if nothing were copied:
    any answer is of the tokens as they were sent, and none is asked for twice,
    which a guard that counts, or keeps to a rate, would answer otherwise.

    A guard that changed its copy is given a new one each time, and so it is
    where equality does not say (an array has no one truth). So it is with a
    picture of Pillow: its pixels are copied in less time than two pictures are
    compared.

    A token the guard's code never reads (*unread*, by `unread_by`) is given to
    it as it is.
    """

    def __init__(self, tokens: list[Any], where: str, unread: frozenset[int]) -> None:
        self._tokens = tokens
        self._where = where
        self._unread = unread
        self._kept: list[Any] | None = None
        self._compares = True

    def about(self, tokens: list[Any], unread: frozenset[int]) -> bool:
        """Whether these are the same tokens, and not equal ones, for a guard
        that leaves the same ones unread."""
        if unread != self._unread or len(tokens) != len(self._tokens):
            return False
        return all(map(operator.is_, tokens, self._tokens))

    def copies(self) -> list[Any]:
        """What the guard is to look at now."""
        kept, self._kept = self._kept, None
        if kept is not None:
            return kept
        copies: list[Any] = []
        for place, token in enumerate(self._tokens):
            if place in self._unread:
                copies.append(token)
                continue
            memo: dict[int, Any] = {}
            copies.append(sealed(token, self._where, memo))
            if _A_PICTURE in memo:
                self._compares = False
        return copies

    def refused_on(self, copies: list[Any]) -> Asked:
        """This, with *copies* kept where the guard left them as they were."""
        if self._compares:
            try:
                self._compares = _equal(copies, self._tokens)
            except Exception:  # a class's ``==``, which does not say
                self._compares = False
            if self._compares:
                self._kept = copies
        return self


class _Plain:
    """An object of a class that keeps all it holds in its ``__dict__``."""


#: The ``==`` of a class that has none: an object equals itself alone.
_ITSELF_ALONE: Any = object.__eq__


def _equal(mine: list[Any], sent: list[Any]) -> bool:
    """``mine == sent``, and an object of a class with no ``__eq__``, which
    equals itself alone, is taken by what it holds. An answer in doubt is no."""
    met: dict[int, int] = {}
    while not mine == sent:
        if len(mine) != len(sent):
            return False
        inside: tuple[list[Any], list[Any]] = ([], [])
        for one, other in zip(mine, sent):
            if one is other or one == other:
                continue
            cls = type(one)
            if cls is not type(other) or met.get(id(one), id(other)) != id(other):
                return False
            if id(one) in met:
                continue  # an object that holds itself
            met[id(one)] = id(other)
            if cls is list or cls is tuple:
                if len(one) != len(other):
                    return False
                inside[0].extend(one)
                inside[1].extend(other)
            elif cls is dict:
                if one.keys() != other.keys():
                    return False
                inside[0].extend(one.values())
                inside[1].extend(map(other.__getitem__, one))
            elif (
                cls.__eq__ is _ITSELF_ALONE
                and cls.__basicsize__ == _Plain.__basicsize__
                and cls.__dictoffset__ == _Plain.__dictoffset__
            ):
                inside[0].append(one.__dict__)
                inside[1].append(other.__dict__)
            else:
                return False
        mine, sent = inside
    return True


# ── On and off the queues ────────────────────────────────────────────────


def hand_on(plan: Any, queues: Iterable[Any], token: Any) -> None:
    """Put a token on each of *queues*, and record it on the edge."""
    for queue in queues:
        queue.enqueue(token)
        _record_edge_token(plan, queue, token)


def send(plan: Any, actor: Any, port: str, value: Any) -> None:
    """Send *value* from *actor*'s output *port*: one copy, on the queue of
    each consumer. With no consumer, nothing is copied and nothing refused."""
    queues = actor.out_queues.get(port, [])
    if queues:
        hand_on(plan, queues, sealed(value, port_said(plan, actor.name, port)))


class SealedInputs(dict[str, Any]):
    """The values ``run(inputs=...)`` was given, each a copy already: the
    caller's own are never on a queue, nor in the run's record."""


def sealed_inputs(workflow: str, inputs: dict[str, Any]) -> SealedInputs:
    return SealedInputs(
        (name, sealed(value, f"be the input {name!r} of workflow {workflow!r}"))
        for name, value in inputs.items()
    )
