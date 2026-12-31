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
and words an editor shows: never written. Every use of the callable's name
in the file is read (`uses_of`): a call it binds, or a use it cannot read,
with which an edit that could change a caller (`changes_a_caller`) is
refused. A rename renames each binding of the old name in the body
(`renamed_in_body`), or is refused where one cannot be kept.
"""

from __future__ import annotations

import inspect
import itertools
from collections.abc import Sequence
from dataclasses import dataclass, field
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
    or ``dstar`` (``**kw``), with its name for ``kw``, its text and, of one
    ``pos`` or ``kw``, the expression."""

    kind: str
    name: str | None
    text: str
    value: cst.BaseExpression | None = field(default=None, compare=False, repr=False)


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
                Argument("pos", None, module.code_for_node(e.value), e.value)
                for e in value.elements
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
                        "kw",
                        key,
                        f"{module.code_for_node(e.key)}: {module.code_for_node(e.value)}",
                        e.value,
                    )
                )
        elif arg.star == "*":
            found.append(Argument("star", None, text))
        elif arg.star == "**":
            found.append(Argument("dstar", None, text))
        elif arg.keyword is not None:
            found.append(Argument("kw", arg.keyword.value, text, value))
        else:
            found.append(Argument("pos", None, text, value))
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
    if _reads_names_by_text(fn):
        line = positions[fn].start.line if fn in positions else 0
        raise SignatureRefusal(
            f"{owner} reads its names by their text (locals(), vars(), eval() or exec(), "
            f"line {line}): a rename of '{old}' would change what it reads without a word. "
            f"Rename it by hand.",
            {"code": "parameter_name_taken", "entityType": owner, "parameter": old, "line": line},
        )
    names: set[int] = set()
    import_renames: set[int] = set()
    # Each binding of `old` in the body is renamed with its reads (an
    # assignment, a loop's, a `with`'s, an `except`'s, a `:=`, an import's
    # name, a `def` or a `class`), or the edit is refused where it says.
    for assignment in scope.assignments[old]:
        node = getattr(assignment, "node", None)
        line = positions[node].start.line if node is not None and node in positions else 0
        if isinstance(node, (cst.Global, cst.Nonlocal)):
            raise SignatureRefusal(
                f"'{old}' of {owner} is declared global or nonlocal in its body (line {line}): "
                f"rename it there first.",
                {"code": "parameter_name_taken", "entityType": owner, "parameter": old,
                 "line": line},
            )
        if isinstance(node, cst.Name):
            names.add(id(node))
        elif isinstance(node, cst.Param):
            names.add(id(node.name))
        elif isinstance(node, (cst.FunctionDef, cst.ClassDef)):
            kind = "def" if isinstance(node, cst.FunctionDef) else "class"
            raise SignatureRefusal(
                f"A `{kind} {old}` at line {line} of {owner}'s body binds '{old}', and its name "
                f"is its own (its __name__): a rename would change it. Rename it there first.",
                {"code": "parameter_name_taken", "entityType": owner, "parameter": old,
                 "line": line},
            )
        elif isinstance(node, (cst.Import, cst.ImportFrom)):
            as_names, written_as = _import_binding(node, old, owner, line)
            names |= as_names
            import_renames |= written_as
        else:
            raise SignatureRefusal(
                f"'{old}' is bound at line {line} of {owner}'s body in a way this edit does not "
                f"rename: rename it there first.",
                {"code": "parameter_name_taken", "entityType": owner, "parameter": old,
                 "line": line},
            )
        for access in assignment.references:
            if isinstance(access.node, cst.Name):
                names.add(id(access.node))
    # A `match` capture of `old` (which the scopes do not list) is a binding.
    names |= _match_captures(fn, old)
    # A function inside that declares it `nonlocal` reads and writes it: its
    # declaration and its uses are renamed too.
    names |= _nonlocal_uses(fn, old, scopes)

    class _Rename(cst.CSTTransformer):
        def leave_Name(self, original: cst.Name, updated: cst.Name) -> cst.Name:
            return updated.with_changes(value=new) if id(original) in names else updated

        def leave_ImportAlias(
            self, original: cst.ImportAlias, updated: cst.ImportAlias
        ) -> cst.ImportAlias:
            # `import json` binding `old` is written `import json as <new>`.
            if id(original) in import_renames:
                return updated.with_changes(asname=cst.AsName(name=cst.Name(new)))
            return updated

    renamed = fn.visit(_Rename())
    assert isinstance(renamed, cst.FunctionDef)
    return renamed


def _import_binding(
    node: cst.Import | cst.ImportFrom, old: str, owner: str, line: int
) -> tuple[set[int], set[int]]:
    """Where an import binds `old`: the `as` names to rename, and the
    aliases to write `as <new>` (`import old`, `from m import old`);
    refused for `import old.sub`, which binds the package and whose `as`
    would bind the submodule."""
    found: set[int] = set()
    written_as: set[int] = set()
    if isinstance(node.names, cst.ImportStar):
        return found, written_as
    for alias in node.names:
        if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
            if alias.asname.name.value == old:
                found.add(id(alias.asname.name))
            continue
        written = cst.Module([]).code_for_node(alias.name)
        if isinstance(node, cst.Import) and written.split(".")[0] == old and "." in written:
            raise SignatureRefusal(
                f"`import {written}` at line {line} of {owner}'s body binds '{old}' to the "
                f"package, which no `as` can keep: rename it there first.",
                {"code": "parameter_name_taken", "entityType": owner, "parameter": old,
                 "line": line},
            )
        if written == old:
            written_as.add(id(alias))
    return found, written_as


def _reads_names_by_text(fn: cst.FunctionDef) -> bool:
    """Whether `fn`'s body calls `locals()`, `vars()`, `eval` or `exec`."""
    found: list[bool] = []

    class _Find(cst.CSTVisitor):
        def visit_Call(self, call: cst.Call) -> None:
            if isinstance(call.func, cst.Name) and call.func.value in (
                "locals", "vars", "eval", "exec"
            ):
                found.append(True)

    fn.body.visit(_Find())
    return bool(found)


def _match_captures(fn: cst.FunctionDef, old: str) -> set[int]:
    found: set[int] = set()

    class _Find(cst.CSTVisitor):
        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            return node is fn

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            return False

        def visit_MatchAs(self, node: cst.MatchAs) -> None:
            if node.name is not None and node.name.value == old:
                found.add(id(node.name))

        def visit_MatchStar(self, node: cst.MatchStar) -> None:
            if node.name is not None and node.name.value == old:
                found.add(id(node.name))

        def visit_MatchMapping(self, node: cst.MatchMapping) -> None:
            if node.rest is not None and node.rest.value == old:
                found.add(id(node.rest))

    fn.visit(_Find())
    return found


def _nonlocal_uses(fn: cst.FunctionDef, old: str, scopes: Any) -> set[int]:
    """The names `old` of each function inside `fn` that declares it
    `nonlocal` (its declaration, its reads and its writes), where no
    function between binds `old` of its own."""
    found: set[int] = set()

    class _Find(cst.CSTVisitor):
        def visit_Nonlocal(self, node: cst.Nonlocal) -> None:
            for item in node.names:
                if item.name.value == old:
                    found.add(id(item.name))
                    scope = scopes.get(node)
                    if scope is None:
                        continue
                    for assignment in scope.assignments[old]:
                        target = getattr(assignment, "node", None)
                        if isinstance(target, cst.Name):
                            found.add(id(target))
                        for access in assignment.references:
                            if isinstance(access.node, cst.Name):
                                found.add(id(access.node))
                    for access in scope.accesses[old]:
                        if isinstance(access.node, cst.Name):
                            found.add(id(access.node))

    fn.body.visit(_Find())
    return found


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


def changes_a_caller(before: inspect.Signature, after: inspect.Signature) -> bool:
    """Whether an edit from `before` to `after` could change what some call
    binds: a parameter renamed, moved, of another kind or without the default
    it had, or a new one that is not keyword-only with a default. A change of
    a default or of a type changes no call."""
    old = list(before.parameters.values())
    new = list(after.parameters.values())
    kept = [p for p in new if p.name in before.parameters]
    if [p.name for p in kept] != [p.name for p in old]:
        return True
    for was, now in zip(old, kept):
        if was.kind != now.kind or (was.default is not _P.empty and now.default is _P.empty):
            return True
    return any(
        p.kind is not _P.KEYWORD_ONLY or p.default is _P.empty
        for p in new
        if p.name not in before.parameters
    )


@dataclass
class Uses:
    """Every use in a module of a callable's name: the calls an edit can
    bind (each with whether its first positional argument is ``self``,
    `Base.__init__(self, ...)`), and the uses it cannot read, each with the
    node it is in."""

    calls: list[tuple[cst.Call, bool]]
    unread: list[tuple[cst.CSTNode, str]]


_NEVER_CALLS = {"isinstance", "issubclass", "type", "id", "repr", "str", "print", "callable"}


def uses_of(
    module: cst.Module,
    roots: set[str],
    *,
    super_calls_in: Sequence[cst.ClassDef] = (),
    cls_calls_in: Sequence[cst.ClassDef] = (),
) -> Uses:
    """Each use of the module-level definitions named `roots` (a function, a
    class and the classes that take its ``__init__`` from it), followed
    through the names bound to them (``g = f``, ``h = g = f``, in any
    scope): a call it can bind; a read of an attribute, an annotation, an
    `isinstance` (no call of it); or a use it cannot read (passed as a
    value, ``functools.partial(f, ...)``, kept in a list or an object, a
    decorator). A name a scope binds otherwise (a parameter `f`) is not a
    use. ``super().__init__(...)`` in the ``__init__`` of each class of
    `super_calls_in` is a call; ``cls(...)`` in a classmethod of each class
    of `cls_calls_in` is a use it cannot read."""
    from libcst.metadata import ParentNodeProvider

    wrapper = MetadataWrapper(module, unsafe_skip_copy=True)
    scopes = wrapper.resolve(ScopeProvider)
    parents = wrapper.resolve(ParentNodeProvider)
    uses = Uses([], [])
    top = next((scopes.get(stmt) for stmt in module.body if scopes.get(stmt) is not None), None)
    if top is None:
        return uses
    pending: list[Any] = []
    for name in roots:
        for assignment in top.assignments[name]:
            if isinstance(getattr(assignment, "node", None), (cst.FunctionDef, cst.ClassDef)):
                pending.append(assignment)
    seen: set[int] = set()

    def statement_of(node: cst.CSTNode) -> cst.CSTNode:
        while node in parents and not isinstance(
            node, (cst.BaseSmallStatement, cst.Decorator, cst.ClassDef, cst.FunctionDef)
        ):
            node = parents[node]
        return node

    def in_annotation(node: cst.CSTNode) -> bool:
        while node in parents:
            if isinstance(node, cst.Annotation):
                return True
            if isinstance(node, (cst.BaseStatement, cst.BaseSmallStatement)):
                return False
            node = parents[node]
        return False

    def follow(target: cst.CSTNode) -> None:
        scope = scopes.get(target)
        if scope is None or not isinstance(target, cst.Name):
            return
        for assignment in scope.assignments[target.value]:
            if getattr(assignment, "node", None) is target:
                pending.append(assignment)

    while pending:
        assignment = pending.pop()
        if id(assignment) in seen:
            continue
        seen.add(id(assignment))
        for access in assignment.references:
            node = access.node
            parent = parents.get(node)
            if isinstance(parent, cst.Call) and parent.func is node:
                uses.calls.append((parent, False))
            elif isinstance(parent, cst.Assign) and parent.value is node:
                for assigned in parent.targets:
                    if isinstance(assigned.target, cst.Name):
                        follow(assigned.target)
                    else:
                        uses.unread.append(
                            (statement_of(node), "bound to a target it does not follow")
                        )
            elif isinstance(parent, cst.AnnAssign) and parent.value is node:
                follow(parent.target)
            elif isinstance(parent, cst.Attribute) and parent.value is node:
                called = parents.get(parent)
                if (
                    parent.attr.value == "__init__"
                    and isinstance(called, cst.Call)
                    and called.func is parent
                ):
                    uses.calls.append((called, True))
                # Any other attribute read calls nothing of it.
            elif in_annotation(node):
                continue
            elif (
                isinstance(parent, cst.Arg)
                and isinstance(holder := parents.get(parent), cst.Call)
                and isinstance(holder.func, cst.Name)
                and holder.func.value in _NEVER_CALLS
            ):
                continue
            elif isinstance(parent, cst.Arg) and isinstance(parents.get(parent), cst.ClassDef):
                continue  # a base: its subclasses are the edit's to read
            elif isinstance(parent, cst.Del) or isinstance(parent, (cst.Global, cst.Nonlocal)):
                continue
            elif isinstance(parent, cst.Decorator):
                uses.unread.append((parent, "a decorator"))
            elif isinstance(parent, cst.Arg):
                uses.unread.append((statement_of(node), "passed as a value"))
            else:
                uses.unread.append((statement_of(node), "used as a value"))

    for cls in super_calls_in:
        for stmt in cls.body.body:
            if isinstance(stmt, cst.FunctionDef) and stmt.name.value == "__init__":
                found: list[cst.Call] = []

                class _Super(cst.CSTVisitor):
                    def visit_Call(self, call: cst.Call) -> None:
                        func = call.func
                        if (
                            isinstance(func, cst.Attribute)
                            and func.attr.value == "__init__"
                            and isinstance(func.value, cst.Call)
                            and isinstance(func.value.func, cst.Name)
                            and func.value.func.value == "super"
                        ):
                            found.append(call)

                stmt.visit(_Super())
                uses.calls += [(call, False) for call in found]
    for cls in cls_calls_in:
        for stmt in cls.body.body:
            if not isinstance(stmt, cst.FunctionDef) or not any(
                isinstance(d.decorator, cst.Name) and d.decorator.value == "classmethod"
                for d in stmt.decorators
            ):
                continue
            first = [*stmt.params.posonly_params, *stmt.params.params]
            if not first:
                continue
            me = first[0].name.value
            made: list[cst.Call] = []

            class _Cls(cst.CSTVisitor):
                def visit_Call(self, call: cst.Call) -> None:
                    if isinstance(call.func, cst.Name) and call.func.value == me:
                        made.append(call)

            stmt.visit(_Cls())
            uses.unread += [(call, f"{me}(...) in a classmethod") for call in made]
    return uses
