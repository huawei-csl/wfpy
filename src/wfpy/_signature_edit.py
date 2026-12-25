"""A definition's parameters edited as Python reads a signature.

`RewriteEngine.update_definition_parameter` changes or adds one parameter of
a function (a workflow's, a factory's, a helper's) or of a plain class's
``__init__``. A signature has five kinds of parameter, in this order:
positional-only (before ``/``), positional-or-keyword, ``*args`` (or a bare
``*``), keyword-only, ``**kwargs``. An edit keeps each where it is:

- A parameter that exists is changed in place, whatever its kind; its
  name, its annotation and its default are the edit's (a ``*args`` or a
  ``**kwargs`` takes no default).
- A new parameter goes where no call changes what it binds. Where the
  signature has ``*args`` or a bare ``*``, it is keyword-only, the last of
  them (a positional one there would take what ``*args`` takes). Otherwise
  one with a default is the last positional-or-keyword parameter; one
  without is too where no positional parameter has a default, and is
  keyword-only after a bare ``*`` written for it where one does (before a
  parameter with a default it would move every later one's position).

An edit whose signature Python would refuse (two parameters of a name, a
positional parameter without a default after one with), or that changes
what a call of the file binds (`binding_change`), is refused with a code
and words an editor shows: never written.
"""

from __future__ import annotations

import inspect
import itertools
from dataclasses import dataclass
from typing import Any

import libcst as cst
from libcst.metadata import MetadataWrapper, PositionProvider, ScopeProvider

_P = inspect.Parameter
# A default stands for itself: what it is does not change a binding.
_DEFAULT = object()
# Expansions of the spreads of one call tried, at most: past that the call
# cannot be read and the edit is refused (`call_unread`).
_EXPANSIONS_AT_MOST = 20000


class SignatureRefusal(Exception):
    """An edit of a signature that is not written: the engine's reply."""

    def __init__(self, message: str, diagnostic: dict[str, Any]) -> None:
        super().__init__(message)
        self.message = message
        self.diagnostic = diagnostic


@dataclass(frozen=True)
class Argument:
    """One argument of a call: ``pos``, ``star`` (``*xs``), ``kw`` (``k=v``)
    or ``dstar`` (``**kw``), with its name for ``kw`` and its text."""

    kind: str
    name: str | None
    text: str


def signature_of(params: cst.Parameters, *, skip_first: bool = False) -> inspect.Signature:
    """The signature `params` writes, each default `_DEFAULT`; without its
    first parameter where `skip_first` (a method's ``self``). Raises
    `ValueError` where Python would refuse it."""
    found: list[inspect.Parameter] = []

    def add(param: cst.Param, kind: Any) -> None:
        default = _DEFAULT if param.default is not None else _P.empty
        found.append(_P(param.name.value, kind, default=default))

    for param in params.posonly_params:
        add(param, _P.POSITIONAL_ONLY)
    for param in params.params:
        add(param, _P.POSITIONAL_OR_KEYWORD)
    if isinstance(params.star_arg, cst.Param):
        add(params.star_arg, _P.VAR_POSITIONAL)
    for param in params.kwonly_params:
        add(param, _P.KEYWORD_ONLY)
    if params.star_kwarg is not None:
        add(params.star_kwarg, _P.VAR_KEYWORD)
    if skip_first and found and found[0].kind in (_P.POSITIONAL_ONLY, _P.POSITIONAL_OR_KEYWORD):
        found = found[1:]
    return inspect.Signature(found)


def _kind_words(kind: Any) -> str:
    return {
        _P.POSITIONAL_ONLY: "positional-only",
        _P.POSITIONAL_OR_KEYWORD: "positional-or-keyword",
        _P.VAR_POSITIONAL: "*args",
        _P.KEYWORD_ONLY: "keyword-only",
        _P.VAR_KEYWORD: "**kwargs",
    }[kind]


def edited_parameters(
    params: cst.Parameters,
    target: str,
    new: cst.Param,
    owner: str,
    *,
    skip_first: bool = False,
) -> tuple[cst.Parameters, dict[str, str]]:
    """`params` with `target` changed to `new` where it is, or `new` added
    where the module's rule puts it; and the rename it makes (old name to
    new), empty when the name stays. Refuses what Python would refuse."""
    new = new.with_changes(comma=cst.MaybeSentinel.DEFAULT)
    name = new.name.value
    renamed = {target: name} if name != target else {}
    first = None
    if skip_first:
        ahead = [*params.posonly_params, *params.params]
        first = ahead[0] if ahead else None

    def changed(existing: cst.Param) -> cst.Param:
        if new.default is None:
            return existing.with_changes(
                name=new.name,
                annotation=new.annotation,
                default=None,
                equal=cst.MaybeSentinel.DEFAULT,
            )
        return existing.with_changes(
            name=new.name,
            annotation=new.annotation,
            default=new.default,
            equal=new.equal,
        )

    def variadic(existing: cst.Param, star: str) -> cst.Param:
        if new.default is not None:
            raise SignatureRefusal(
                f"'{target}' of {owner} is {star}{target}, which takes no default: "
                f"write `{name}` or `{name}: <type>`.",
                {"code": "variadic_default", "entityType": owner, "parameter": target},
            )
        return existing.with_changes(name=new.name, annotation=new.annotation)

    posonly = list(params.posonly_params)
    named = list(params.params)
    star_arg = params.star_arg
    kwonly = list(params.kwonly_params)
    star_kwarg = params.star_kwarg
    found = False
    for listed in (posonly, named, kwonly):
        for index, existing in enumerate(listed):
            if existing is not first and existing.name.value == target:
                listed[index] = changed(existing)
                found = True
                break
        if found:
            break
    if not found and isinstance(star_arg, cst.Param) and star_arg.name.value == target:
        star_arg = variadic(star_arg, "*")
        found = True
    if not found and star_kwarg is not None and star_kwarg.name.value == target:
        star_kwarg = variadic(star_kwarg, "**")
        found = True
    if not found:
        renamed = {}
        positional = [p for p in (*posonly, *named) if p is not first]
        if isinstance(star_arg, (cst.Param, cst.ParamStar)):
            kwonly.append(new)
        elif new.default is not None or not any(p.default is not None for p in positional):
            named.append(new)
        else:
            star_arg = cst.ParamStar()
            kwonly = [new]
    _check_signature(
        [*posonly, *named],
        [
            *posonly,
            *named,
            *([star_arg] if isinstance(star_arg, cst.Param) else []),
            *kwonly,
            *([star_kwarg] if star_kwarg is not None else []),
        ],
        owner,
        name,
    )
    try:
        result = params.with_changes(
            posonly_params=posonly,
            params=named,
            star_arg=star_arg,
            kwonly_params=kwonly,
            star_kwarg=star_kwarg,
        )
        signature_of(result, skip_first=skip_first)
    except (cst.CSTValidationError, ValueError) as error:  # pragma: no cover - checked above
        raise SignatureRefusal(
            f"{owner}'s signature would not be Python's: {error}",
            {"code": "invalid_signature", "entityType": owner, "parameter": name},
        ) from error
    return result, renamed


def _check_signature(
    positional: list[cst.Param], every: list[cst.Param], owner: str, name: str
) -> None:
    """Refuse a signature Python refuses, in words that name the parameter."""
    names = [p.name.value for p in every]
    if names.count(name) > 1:
        raise SignatureRefusal(
            f"'{name}' is a parameter of {owner} already: a signature has each name once.",
            {"code": "duplicate_parameter", "entityType": owner, "parameter": name},
        )
    seen_default: str | None = None
    for param in positional:
        if param.default is not None:
            seen_default = param.name.value
        elif seen_default is not None:
            raise SignatureRefusal(
                f"'{param.name.value}' of {owner} would have no default after "
                f"'{seen_default}', which has one: a positional parameter without a default "
                f"cannot follow one with a default. Give '{param.name.value}' a default, or "
                f"take the one of '{seen_default}' away.",
                {"code": "parameter_order", "entityType": owner, "parameter": name},
            )


def call_arguments(call: cst.Call, module: cst.Module) -> list[Argument]:
    """The arguments of `call` as `binding_change` reads them, each with its
    source text."""
    found: list[Argument] = []
    for arg in call.args:
        text = module.code_for_node(
            arg.with_changes(
                comma=cst.MaybeSentinel.DEFAULT, whitespace_after_arg=cst.SimpleWhitespace("")
            )
        ).strip()
        value = arg.value
        if (
            arg.star == "*"
            and isinstance(value, (cst.List, cst.Tuple))
            and all(isinstance(e, cst.Element) for e in value.elements)
        ):
            # A display spread (`*[1, 2]`): its elements, each in its place.
            found.extend(
                Argument("pos", None, module.code_for_node(e.value)) for e in value.elements
            )
        elif (
            arg.star == "**"
            and isinstance(value, cst.Dict)
            and all(
                isinstance(e, cst.DictElement)
                and isinstance(e.key, cst.SimpleString)
                and isinstance(e.key.evaluated_value, str)
                for e in value.elements
            )
        ):
            # A display of string keys (`**{"z": 1}`): one keyword a key.
            for e in value.elements:
                assert isinstance(e, cst.DictElement) and isinstance(e.key, cst.SimpleString)
                key = e.key.evaluated_value
                assert isinstance(key, str)
                found.append(
                    Argument(
                        "kw", key, f"{module.code_for_node(e.key)}: {module.code_for_node(e.value)}"
                    )
                )
        elif arg.star == "*":
            found.append(Argument("star", None, text))
        elif arg.star == "**":
            found.append(Argument("dstar", None, text))
        elif arg.keyword is not None:
            found.append(Argument("kw", arg.keyword.value, text))
        else:
            found.append(Argument("pos", None, text))
    return found


def _bound(signature: inspect.Signature, args: list[Any], kwargs: dict[str, Any]) -> dict[Any, Any]:
    """Each argument token to the parameter it binds: `(name, None)`, or
    `(name, index)` for an element of ``*args``, `(name, key)` of ``**kwargs``."""
    arguments = signature.bind(*args, **kwargs).arguments
    found: dict[Any, Any] = {}
    for param_name, value in arguments.items():
        kind = signature.parameters[param_name].kind
        if kind is _P.VAR_POSITIONAL:
            for index, token in enumerate(value):
                found[token] = (param_name, index)
        elif kind is _P.VAR_KEYWORD:
            for key, token in value.items():
                found[token] = (param_name, key)
        else:
            found[value] = (param_name, None)
    return found


def _where(signature: inspect.Signature, bound: tuple[str, Any]) -> str:
    name, _sub = bound
    kind = signature.parameters[name].kind
    if kind is _P.VAR_POSITIONAL:
        return f"*{name}"
    if kind is _P.VAR_KEYWORD:
        return f"**{name}"
    return name


def binding_change(
    before: inspect.Signature,
    after: inspect.Signature,
    renamed: dict[str, str],
    arguments: list[Argument],
) -> str | None:
    """How a call of `arguments` binds otherwise under `after` than under
    `before` (each parameter renamed as `renamed` says), or None where it
    binds alike: every argument to the same parameter, and a call that bound
    binds still. A spread (``*xs``, ``**kw``) is read for each length and
    each key it could have; a length or a key the call did not bind with
    before is not asked of after."""
    stars = [i for i, a in enumerate(arguments) if a.kind == "star"]
    dstars = [i for i, a in enumerate(arguments) if a.kind == "dstar"]
    positional = sum(
        1
        for s in (before, after)
        for p in s.parameters.values()
        if p.kind in (_P.POSITIONAL_ONLY, _P.POSITIONAL_OR_KEYWORD)
    )
    lengths = range(positional + 2)
    keys: list[str | None] = [
        None,
        *sorted({*before.parameters, *after.parameters, *renamed.values()}),
        "\x00another",
    ]
    if len(lengths) ** len(stars) * len(keys) ** len(dstars) > _EXPANSIONS_AT_MOST:
        return "it spreads too many arguments (*, **) to be read"
    for counts in itertools.product(lengths, repeat=len(stars)):
        length_of = dict(zip(stars, counts))
        for chosen in itertools.product(keys, repeat=len(dstars)):
            key_of = dict(zip(dstars, chosen))
            args: list[Any] = []
            kwargs: dict[str, Any] = {}
            duplicate = False
            for index, argument in enumerate(arguments):
                if argument.kind == "pos":
                    args.append((index, None))
                elif argument.kind == "star":
                    args.extend((index, n) for n in range(length_of[index]))
                elif argument.kind == "kw":
                    assert argument.name is not None
                    duplicate |= argument.name in kwargs
                    kwargs[argument.name] = (index, None)
                elif key_of[index] is not None:
                    key = str(key_of[index])
                    duplicate |= key in kwargs
                    kwargs[key] = (index, key)
            if duplicate:
                continue
            try:
                old = _bound(before, args, kwargs)
            except TypeError:
                continue
            spread = _spread_words(arguments, length_of, key_of)
            try:
                new = _bound(after, args, kwargs)
            except TypeError as error:
                return f"it would no longer bind{spread}: {error}"
            for token, (param, sub) in old.items():
                was = (renamed.get(param, param), sub)
                if new.get(token) != was:
                    return (
                        f"{_token_words(arguments, token)} goes to {_where(before, (param, sub))}"
                        f", and would go to {_where(after, new[token])}{spread}"
                    )
    return None


def _token_words(arguments: list[Argument], token: tuple[int, Any]) -> str:
    index, sub = token
    argument = arguments[index]
    if argument.kind == "star":
        return f"element {sub + 1} of {argument.text}"
    if argument.kind == "dstar":
        return f"the key {sub!r} of {argument.text}"
    return f"its argument {argument.text}"


def _spread_words(
    arguments: list[Argument], length_of: dict[int, int], key_of: dict[int, str | None]
) -> str:
    said = [f"{arguments[i].text} of {n} elements" for i, n in length_of.items()]
    said += [
        f"{arguments[i].text} with the key {k!r}"
        if k is not None and k != "\x00another"
        else f"{arguments[i].text} with another key"
        if k is not None
        else f"{arguments[i].text} empty"
        for i, k in key_of.items()
    ]
    return f" (with {', '.join(said)})" if said else ""


def renamed_in_body(
    module: cst.Module, fn: cst.FunctionDef, old: str, new: str, owner: str
) -> cst.FunctionDef:
    """`fn` with every read and write of its parameter `old` in its body
    (nested functions and comprehensions that see it included) named `new`.
    Refused where the body uses `new` already, or declares `old` global or
    nonlocal: the rename would join two names."""
    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    scopes = wrapper.resolve(ScopeProvider)
    positions = wrapper.resolve(PositionProvider)
    taken = _names_in(fn, new)
    if taken:
        line = positions[taken[0]].start.line if taken[0] in positions else 0
        raise SignatureRefusal(
            f"'{new}' is a name {owner} uses already (line {line}): a parameter of that "
            f"name would be another value there. Choose another name.",
            {"code": "parameter_name_taken", "entityType": owner, "parameter": new, "line": line},
        )
    param = next(
        p
        for p in (
            *fn.params.posonly_params,
            *fn.params.params,
            *([fn.params.star_arg] if isinstance(fn.params.star_arg, cst.Param) else []),
            *fn.params.kwonly_params,
            *([fn.params.star_kwarg] if fn.params.star_kwarg is not None else []),
        )
        if p.name.value == old
    )
    scope = scopes.get(param.name)
    if scope is None:
        return fn
    names: set[int] = set()
    for assignment in scope.assignments[old]:
        node = getattr(assignment, "node", None)
        if isinstance(node, (cst.Global, cst.Nonlocal)):
            raise SignatureRefusal(
                f"'{old}' of {owner} is declared global or nonlocal in its body: rename it "
                f"there first.",
                {"code": "parameter_name_taken", "entityType": owner, "parameter": old},
            )
        if isinstance(node, cst.Name):
            names.add(id(node))
        elif isinstance(node, cst.Param):
            names.add(id(node.name))
        for access in assignment.references:
            if isinstance(access.node, cst.Name):
                names.add(id(access.node))

    class _Rename(cst.CSTTransformer):
        def leave_Name(self, original: cst.Name, updated: cst.Name) -> cst.Name:
            return updated.with_changes(value=new) if id(original) in names else updated

    renamed = fn.visit(_Rename())
    assert isinstance(renamed, cst.FunctionDef)
    return renamed


def _names_in(fn: cst.FunctionDef, name: str) -> list[cst.Name]:
    """The names `name` in `fn` (its body and its defaults), as a variable
    rather than an attribute or a call's keyword."""
    found: list[cst.Name] = []

    class _Find(cst.CSTVisitor):
        def visit_Attribute(self, node: cst.Attribute) -> bool:
            node.value.visit(self)
            return False

        def visit_Arg(self, node: cst.Arg) -> bool:
            node.value.visit(self)
            return False

        def visit_Name(self, node: cst.Name) -> None:
            if node.value == name:
                found.append(node)

    fn.body.visit(_Find())
    for param in (*fn.params.posonly_params, *fn.params.params, *fn.params.kwonly_params):
        if param.default is not None:
            param.default.visit(_Find())
    return found
