"""A token is a value of its own.

Nodes share nothing but queues, so nothing a node does after its firing has
sent a value, and nothing another consumer does, changes what a consumer
reads. Both ends of a queue hold that, by copies and not by a convention:

- **At the send** (`send`, `sealed`) the value is copied once. The copy is the
  token: it is shared by the queues of every consumer, and no task's code ever
  holds it, so nothing can change it while it waits.
- **At each read by a task's own code** (`own`) the token is copied again: the
  action works on a copy of its own, and a guard looks at one of its own.

The token itself is what a failed firing gives back, what the checkpoint and
the journal write and what the journal's digest is made of, so each of them
says what was sent, whatever the action did to its copy. wfpy's own hand-overs
(a nested workflow's feed, its output, an ``if_``'s token) pass the token on
with no copy (`hand_on`).

A value that nothing can change is handed on as it is, at both ends
(`_AS_IT_IS`). Everything else is copied as Python copies it (`copy.deepcopy`:
a class's ``__deepcopy__``, else its ``__reduce_ex__``), by a walk of this
module's own for three reasons: a list of numbers is copied at the speed of C,
an exception is copied by its state (`_exception`), and a value that cannot be
copied is known, so that the error can name it (`TokenNotCopied`).
"""

from __future__ import annotations

import collections
import contextlib
import copyreg
import io
import itertools
import operator
import pathlib
import re
import threading
import types
import weakref
from collections.abc import Callable, Iterable
from typing import Any

from wfpy._run_artifacts import _record_edge_token

#: The types whose values go on a queue as they are. Nothing can change a
#: value of the first two rows; the third names code, which `copy.deepcopy`
#: does not copy either and every node reaches by an import. By the exact
#: type: a subclass may hold more.
_AS_IT_IS: frozenset[type] = frozenset(
    {
        *(type(None), bool, int, float, complex, str, bytes, range, object),
        *(type(...), type(NotImplemented), re.Pattern, re.Match),
        *(pathlib.PosixPath, pathlib.WindowsPath, pathlib.PurePosixPath, pathlib.PureWindowsPath),
        *(type, types.FunctionType, types.BuiltinFunctionType, types.ModuleType, types.CodeType),
        *(property, weakref.ref),
    }
)


def own(value: Any) -> Any:
    """A copy of *value* that shares nothing with it that can change; *value*
    itself where nothing can change it. Raises `_NotCopied`."""
    if type(value) in _AS_IT_IS:
        return value
    return _copy(value, {})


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
    if issubclass(cls, type):
        return value
    copier = _COPIERS.get(cls)
    try:
        if copier is not None:
            return copier(value, memo)
        by_the_class = getattr(value, "__deepcopy__", None)
        if by_the_class is not None:
            # One that returns the value itself says that nothing can change
            # it, and is taken at its word.
            new = by_the_class(memo)
        elif isinstance(value, BaseException):
            new = _exception(value, memo)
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
    weakref.finalize: _refused,
    **{type(getattr({}, name)()): _view(name) for name in ("keys", "values", "items")},
    **{type(getattr(_ORDERED, name)()): _view(name) for name in ("keys", "values", "items")},
}


# ── A class's values ─────────────────────────────────────────────────────


def _made_again(value: Any, memo: dict[int, Any]) -> Any:
    """A copy of *value* made of what it reduces to, as `copy.deepcopy` makes
    one of a class with no ``__deepcopy__``."""
    reductor = copyreg.dispatch_table.get(type(value))
    reduced = reductor(value) if reductor is not None else value.__reduce_ex__(4)
    if isinstance(reduced, str):
        return value  # known by a name of its module: one of a kind
    _keep(reduced, memo)
    make, args, state, items, pairs, setter = (*reduced, None, None, None, None)[:6]
    new = make(*[_copy(arg, memo) for arg in args])
    memo[id(value)] = new
    if state is not None:
        state = _dict(state, memo) if type(state) is dict else _copy(state, memo)
        if setter is not None:
            setter(new, state)
        elif hasattr(new, "__setstate__"):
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


def sealed(value: Any, where: str) -> Any:
    """The token of *value*: a copy no task's code holds. *where* says the
    port in the error of a value that cannot be copied (`port_said`)."""
    try:
        return own(value)
    except RecursionError:
        raise TokenNotCopied(
            f"{_kind_of(value)} cannot {where}: it is nested too deeply to copy, and {_EACH}. "
            "Send it flatter, or write it to a file and send the file."
        ) from None
    except _NotCopied as exc:
        kind, advice = _said_of(exc, value)
        if exc.value is value:
            said = f"{kind[:1].upper()}{kind[1:]} cannot {where}: {_EACH}, and this has none"
        else:
            said = f"{_kind_of(value)} cannot {where}: it holds {kind}, and {_EACH}"
        raise TokenNotCopied(f"{said}. {advice}") from exc.reason


_EACH = "wfpy gives each node its own copy of a token"


def port_said(plan: Any, node: str, port: str) -> str:
    """Where a token goes, in the words of `sealed`: a nested node by the
    path of its instances."""
    path = "/".join([*(getattr(plan, "overlay_path_prefix", None) or []), node])
    return f"go on a port ({path}.{port})"


def _kind_of(value: Any) -> str:
    name = type(value).__name__
    return f"{'An' if name[:1].upper() in 'AEIOU' else 'A'} {name}"


#: What cannot be copied, in plain words, and what to send in its place.
_KINDS: tuple[tuple[Any, str, str], ...] = (
    (types.GeneratorType, "a generator", "Send a list of its items."),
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
    said = next((row[1:] for row in _KINDS if isinstance(value, row[0])), None)
    kind, advice = said or (_kind_of(value), "")
    if said is None:
        kind = kind[:1].lower() + kind[1:]
        if hasattr(type(value), "__next__"):
            advice = "Send a list of its items."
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
