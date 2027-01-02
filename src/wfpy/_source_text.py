"""What the source says, where the graph export needs the written text.

The export describes a workflow from the objects its builder made: a node's
parameter is the value it received, an annotation's argument is what the
decorator stored. The diagram edits the source, though, and writing a value
back where the source wrote an expression (`File(path=TESTBENCH)`, a
factory's `commands=COMMANDS`) replaces the expression with whatever it
evaluated to on this machine. So beside each value the export carries the
text the source wrote for it, read here from the file -- statically: nothing
is imported or run that the build has not already run.

Every lookup answers ``None`` when the source cannot be found or read, and
the export then says nothing more than it did.
"""

from __future__ import annotations

import ast
import inspect
import math
import os
import re
import weakref
from typing import Any

from wfpy._source_bytes import SourceError, held_bytes
from wfpy._source_bytes import source_text as read_source_text

_PARSED: dict[str, tuple[bytes | tuple[int, int], str, ast.Module | None]] = {}


def parsed(file: str | None) -> tuple[str, ast.Module] | None:
    """The text and tree of ``file``, read once per change of the file, and
    once for a drawing (`_source_bytes.one_text_of_each`)."""
    if not file:
        return None
    try:
        key: bytes | tuple[int, int] | None = held_bytes(file)
        if key is None:
            stat = os.stat(file)
            key = (stat.st_mtime_ns, stat.st_size)
    except OSError:
        return None
    hit = _PARSED.get(file)
    if hit is None or hit[0] != key:
        try:
            text = read_source_text(file)
        except (OSError, SourceError):
            return None
        try:
            tree: ast.Module | None = ast.parse(text)
        except (SyntaxError, ValueError):
            tree = None
        hit = (key, text, tree)
        _PARSED[file] = hit
    if hit[2] is None:
        return None
    return hit[1], hit[2]


def segment(text: str, node: ast.AST | None) -> str | None:
    if node is None:
        return None
    return ast.get_source_segment(text, node)


_NAMED_ESCAPES = {'"': '\\"', "\\": "\\\\", "\n": "\\n", "\r": "\\r", "\t": "\\t"}


def _escape(ch: str) -> str | None:
    """How a double-quoted string literal writes `ch`, None when as itself.
    A control character (C0, DEL, C1) is an escape, never raw; so is one a
    file cannot hold (a lone surrogate has no UTF-8) and a line separator
    some tools break lines at. Any other character, astral ones included,
    is written as itself."""
    named = _NAMED_ESCAPES.get(ch)
    if named is not None:
        return named
    code = ord(ch)
    if code < 0x20 or 0x7F <= code <= 0x9F:
        return f"\\x{code:02x}"
    if 0xD800 <= code <= 0xDFFF or code in (0x2028, 0x2029):
        return f"\\u{code:04x}"
    return None


def writable_between(value: str, quote: str) -> bool:
    """Whether `value` can be written between `quote`s as it is, unescaped."""
    return quote not in value and all(ch == '"' or _escape(ch) is None for ch in value)


def python_literal(value: Any) -> str:
    """``value`` written as Python, strings in double quotes as the rest of the
    export writes them, and as the sidecar writes them into a file.

    A string escapes only what a literal needs to (`_escape`): Python reads
    it back as the same string, whatever it holds. A float that is not
    finite is written as the call that makes it (the builtin ``float``), for
    ``nan`` and ``inf`` are names nothing binds."""
    if isinstance(value, str):
        return '"' + "".join(_escape(ch) or ch for ch in value) + '"'

    if isinstance(value, float) and not math.isfinite(value):
        if math.isnan(value):
            return 'float("nan")'
        return 'float("inf")' if value > 0 else '-float("inf")'
    if value is None or isinstance(value, (bool, int, float)):
        return repr(value)
    if isinstance(value, list):
        return "[" + ", ".join(python_literal(item) for item in value) + "]"
    if isinstance(value, tuple):
        inner = ", ".join(python_literal(item) for item in value)
        return f"({inner},)" if len(value) == 1 else f"({inner})"
    if isinstance(value, dict):
        return (
            "{"
            + ", ".join(f"{python_literal(k)}: {python_literal(v)}" for k, v in value.items())
            + "}"
        )
    return repr(value)


def _callee_name(func: ast.expr) -> str | None:
    if isinstance(func, ast.Name):
        return func.id
    if isinstance(func, ast.Attribute):
        return func.attr
    return None


# ── a class's decorators ─────────────────────────────────────────────────


_DECORATORS: weakref.WeakKeyDictionary[type, dict[str, dict[str, Any]] | None] = (
    weakref.WeakKeyDictionary()
)


def class_decorators(cls: type) -> dict[str, dict[str, Any]] | None:
    """The decorators written on ``cls``'s ``class`` statement, by name: for
    each, the source text of every keyword it was given (``keywords``) and
    whether it was also given ``**`` arguments the keywords do not show
    (``starred``). ``None`` when the class's source cannot be found."""
    try:
        return _DECORATORS[cls]
    except (KeyError, TypeError):
        pass
    found = _class_decorators(cls)
    try:
        _DECORATORS[cls] = found
    except TypeError:
        pass
    return found


def class_definition(cls: type) -> tuple[str, ast.ClassDef] | None:
    """The text of ``cls``'s file and its ``class`` statement in it; None
    when the source cannot be found or read."""
    try:
        file = inspect.getsourcefile(cls)
        line = inspect.getsourcelines(cls)[1]
    except (OSError, TypeError):
        return None
    found = parsed(file)
    if found is None:
        return None
    text, tree = found
    name = cls.__name__
    node = next(
        (
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.ClassDef)
            and n.name == name
            and min([n.lineno, *(d.lineno for d in n.decorator_list)]) <= line <= n.lineno
        ),
        None,
    )
    if node is None:
        return None
    return text, node


def class_at(site: tuple[str, int], name: str) -> tuple[str, ast.Module, ast.ClassDef] | None:
    """The text and tree of the file ``site`` names, and the ``class name``
    statement whose decorators and body hold the line ``site`` names: the
    one a decorator was applied at (``core.agent`` records the place). None
    when the file cannot be read, or no such statement holds the line."""
    file, line = site
    found = parsed(file)
    if found is None:
        return None
    text, tree = found
    holding = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.ClassDef)
        and node.name == name
        and min([node.lineno, *(d.lineno for d in node.decorator_list)])
        <= line
        <= (node.end_lineno or node.lineno)
    ]
    if not holding:
        return None
    # A class of the name inside another holds the line too: the innermost.
    return text, tree, max(holding, key=lambda node: node.lineno)


def _class_decorators(cls: type) -> dict[str, dict[str, Any]] | None:
    found = class_definition(cls)
    if found is None:
        return None
    text, node = found
    decorators: dict[str, dict[str, Any]] = {}
    for decorator in node.decorator_list:
        call = decorator if isinstance(decorator, ast.Call) else None
        decorator_name = _callee_name(call.func if call is not None else decorator)
        if decorator_name is None:
            continue
        keywords: dict[str, str] = {}
        starred = False
        if call is not None:
            for keyword in call.keywords:
                if keyword.arg is None:
                    starred = True
                    continue
                written = segment(text, keyword.value)
                if written is not None:
                    keywords[keyword.arg] = written
            starred = starred or any(isinstance(arg, ast.Starred) for arg in call.args)
        decorators.setdefault(decorator_name, {"keywords": keywords, "starred": starred})
    return decorators


# ── the call that made an instance ───────────────────────────────────────


def _innermost_statement(tree: ast.Module, line: int) -> ast.stmt | None:
    best: ast.stmt | None = None
    for node in ast.walk(tree):
        if not isinstance(node, (ast.Assign, ast.AnnAssign, ast.Expr, ast.Return)):
            continue
        end = getattr(node, "end_lineno", None) or node.lineno
        if node.lineno <= line <= end:
            if best is None or (end - node.lineno) < (
                (best.end_lineno or best.lineno) - best.lineno
            ):
                best = node
    return best


def _in_a_workflow(tree: ast.Module, line: int) -> bool:
    """Whether ``line`` is a workflow's own: not in a function that one
    calls (``def _file(path): return FileSource(...)``), whose call is not
    what the workflow writes and whose text is not the node's."""
    enclosing: ast.FunctionDef | ast.AsyncFunctionDef | None = None
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.lineno <= line <= (node.end_lineno or node.lineno):
            if enclosing is None or node.lineno > enclosing.lineno:
                enclosing = node
    if enclosing is None:
        return True
    return any(
        _callee_name(dec.func if isinstance(dec, ast.Call) else dec) == "workflow" for dec in enclosing.decorator_list
    )


def instantiation_call(
    source: dict[str, Any] | None, callee: str | None = None, factory: bool = False
) -> tuple[str, ast.Call] | None:
    """The call at ``source`` ({file, line}, where the builder made the
    instance) that made it: ``callee(...)``, or for a workflow a factory
    built, the factory's call in ``factory(...)()``."""
    if not source:
        return None
    found = parsed(source.get("file"))
    line = source.get("line")
    if found is None or not isinstance(line, int):
        return None
    text, tree = found
    statement = _innermost_statement(tree, line)
    if statement is None or not _in_a_workflow(tree, line):
        return None
    calls = [n for n in ast.walk(statement) if isinstance(n, ast.Call)]
    if factory:
        made = [c for c in calls if isinstance(c.func, ast.Call) and not c.args and not c.keywords]
        inner = [c.func for c in made if isinstance(c.func, ast.Call)]
        named = [c for c in inner if callee is None or _callee_name(c.func) == callee]
        chosen = named or inner
        return (text, chosen[0]) if len(chosen) == 1 else None
    named = [c for c in calls if callee is not None and _callee_name(c.func) == callee]
    if len(named) == 1:
        return text, named[0]
    value = getattr(statement, "value", None)
    if not named and isinstance(value, ast.Call):
        return text, value
    return None


def call_expressions(
    found: tuple[str, ast.Call] | None, positional_names: list[str] | None = None
) -> dict[str, str]:
    """The source text of each argument of the call, by parameter name:
    keywords by their own, positional ones by ``positional_names``."""
    if found is None:
        return {}
    text, call = found
    expressions: dict[str, str] = {}
    for index, arg in enumerate(call.args):
        if isinstance(arg, ast.Starred):
            break
        if positional_names is not None and index < len(positional_names):
            written = _argument_text(text, arg)
            if written is not None:
                expressions[positional_names[index]] = written
    for keyword in call.keywords:
        if keyword.arg is None:
            continue
        written = _argument_text(text, keyword.value)
        if written is not None:
            expressions[keyword.arg] = written
    return expressions


def signature_from_ast(arguments: ast.arguments) -> inspect.Signature:
    """The signature a ``def`` writes, read and not run: each parameter's
    kind and whether it has a default (the default itself is not read)."""
    P = inspect.Parameter
    marker = object()
    found: list[inspect.Parameter] = []
    positional = [*arguments.posonlyargs, *arguments.args]
    defaults = [None] * (len(positional) - len(arguments.defaults)) + list(arguments.defaults)
    for arg, default in zip(positional, defaults):
        kind = P.POSITIONAL_ONLY if arg in arguments.posonlyargs else P.POSITIONAL_OR_KEYWORD
        found.append(P(arg.arg, kind, default=P.empty if default is None else marker))
    if arguments.vararg is not None:
        found.append(P(arguments.vararg.arg, P.VAR_POSITIONAL))
    for arg, kw_default in zip(arguments.kwonlyargs, arguments.kw_defaults):
        found.append(P(arg.arg, P.KEYWORD_ONLY, default=P.empty if kw_default is None else marker))
    if arguments.kwarg is not None:
        found.append(P(arguments.kwarg.arg, P.VAR_KEYWORD))
    return inspect.Signature(found, __validate_parameters__=False)


def variadic_expressions(
    signature: inspect.Signature, found: tuple[str, ast.Call] | None
) -> dict[str, str]:
    """The source text of the arguments the call gives a ``*args`` and a
    ``**kwargs`` of `signature`, by the parameter's name: each argument as
    the call writes it, in its order, joined by ``", "`` (``"2, 3"``,
    ``"z=9"``; ``""`` where it gives none). A spread is written as itself
    where every element of it goes to ``*args`` (``"2, *xs"``); where one
    may fill a named parameter instead (``child(*xs)``), and for
    ``**kwargs`` wherever the call spreads a mapping (``**kw``), what it
    gives is not known from the source and the name is left out."""
    if found is None:
        return {}
    text, call = found
    P = inspect.Parameter
    params = list(signature.parameters.values())
    named = [p for p in params if p.kind in (P.POSITIONAL_ONLY, P.POSITIONAL_OR_KEYWORD)]
    by_keyword = {p.name for p in params if p.kind in (P.POSITIONAL_OR_KEYWORD, P.KEYWORD_ONLY)}
    expressions: dict[str, str] = {}
    for param in params:
        texts: list[str | None] = []
        if param.kind is P.VAR_POSITIONAL:
            if any(isinstance(arg, ast.Starred) for arg in call.args[: len(named)]):
                continue
            texts = [
                segment(text, arg) if isinstance(arg, ast.Starred) else _argument_text(text, arg)
                for arg in call.args[len(named):]
            ]
        elif param.kind is P.VAR_KEYWORD:
            if any(keyword.arg is None for keyword in call.keywords):
                continue
            texts = [
                segment(text, keyword)
                for keyword in call.keywords
                if keyword.arg not in by_keyword
            ]
        else:
            continue
        if all(written is not None for written in texts):
            expressions[param.name] = ", ".join(str(written) for written in texts)
    return expressions


def _argument_text(text: str, node: ast.expr) -> str | None:
    """An argument's text as the file has it, its later lines at the
    file's columns (the edit that writes it back reads them so). With its
    own parentheses where it is not an expression without them: ast leaves
    them out, and `"a"` over a line break to `"b"` needs them."""
    written = segment(text, node)
    if written is None or "\n" not in written or _is_expression(written):
        return written
    lines = re.split(r"\r\n|\r|\n", text)
    starts = [0]
    for line, ending in zip(lines, re.findall(r"\r\n|\r|\n", text)):
        starts.append(starts[-1] + len(line) + len(ending))

    def offset(lineno: int, col: int) -> int:
        return starts[lineno - 1] + len(lines[lineno - 1].encode("utf-8")[:col].decode("utf-8", errors="ignore"))

    if node.end_lineno is None or node.end_col_offset is None:
        return written
    start, end = offset(node.lineno, node.col_offset), offset(node.end_lineno, node.end_col_offset)
    for _ in range(8):
        # Its own parentheses: with only blanks and comments between them and it.
        opening, closing = text.rfind("(", 0, start), text.find(")", end)
        if opening < 0 or closing < 0 or not (_GAP.fullmatch(text, opening + 1, start) and _GAP.fullmatch(text, end, closing)):
            break
        start, end = opening, closing + 1
        if _is_expression(text[start:end]):
            return text[start:end]
    # None of its own (`path="a "` over a line break to `"b"`, in the call's):
    # in parentheses, which an edit writes and an unchanged one does not.
    return f"({written})" if _is_expression(f"({written})") else written


# Blank lines and comments, then the blanks before a token.
_GAP = re.compile(r"(?:[ \t\f]*(?:#[^\r\n]*)?(?:\r\n|\r|\n))*[ \t\f]*")


def _is_expression(written: str) -> bool:
    try:
        ast.parse(written, mode="eval")
    except SyntaxError:
        return False
    return True


# ── the factory that builds a workflow ───────────────────────────────────


def _own_statements(body: list[ast.stmt]) -> list[ast.stmt]:
    """``body`` and the statements nested in its blocks, not in nested defs."""
    out: list[ast.stmt] = []
    for stmt in body:
        out.append(stmt)
        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        for field in ("body", "orelse", "finalbody"):
            out.extend(_own_statements(getattr(stmt, field, None) or []))
        for handler in getattr(stmt, "handlers", None) or []:
            out.extend(_own_statements(handler.body))
    return out


def _factory_function(
    definition: dict[str, Any] | None,
) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef, bool] | None:
    """The function whose body defines the workflow ``definition`` ({file,
    line} of its ``def``) names, its file's text, and whether it is a method
    (called on an instance or a class, which passes the first parameter)."""
    if not definition:
        return None
    found = parsed(definition.get("file"))
    line = definition.get("line")
    if found is None or not isinstance(line, int):
        return None
    text, tree = found
    methods: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for stmt in node.body:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and not any(
                    isinstance(d, ast.Name) and d.id == "staticmethod" for d in stmt.decorator_list
                ):
                    methods.add(id(stmt))
    for node in ast.walk(tree):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        for stmt in _own_statements(node.body):
            if not isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            lines = [stmt.lineno, *(d.lineno for d in stmt.decorator_list)]
            if line in lines:
                return text, node, id(node) in methods
    return None


def factory_signature(definition: dict[str, Any] | None) -> list[dict[str, str]] | None:
    """The parameters, as written, of the function whose body defines the
    workflow ``definition`` ({file, line} of its ``def``) names: each with its
    ``name``, its annotation's text as ``type`` and its default's text as
    ``defaultValue``, the last two only when written."""
    found = _factory_function(definition)
    if found is None:
        return None
    text, fn, method = found
    return signature_parameters(text, fn, method=method)


def factory_positional_names(definition: dict[str, Any] | None) -> list[str] | None:
    """The names a call's positional arguments bind, in order, for the
    factory of ``definition``: its positional parameters, up to a
    ``*args`` (which takes the rest unnamed); never a keyword-only one."""
    found = _factory_function(definition)
    if found is None:
        return None
    _text, fn, method = found
    names = [arg.arg for arg in [*fn.args.posonlyargs, *fn.args.args]]
    return names[1:] if method else names


def function_at(
    definition: dict[str, Any] | None,
) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef] | None:
    """The function whose ``def`` (or one of its decorators) is at
    ``definition`` ({file, line}), with its file's text: a function
    workflow's own, whose parameters a nested call gives."""
    if not definition:
        return None
    found = parsed(definition.get("file"))
    line = definition.get("line")
    if found is None or not isinstance(line, int):
        return None
    text, tree = found
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and line in (
            node.lineno,
            *(d.lineno for d in node.decorator_list),
        ):
            return text, node
    return None


def signature_parameters(
    text: str, fn: ast.FunctionDef | ast.AsyncFunctionDef, method: bool = False
) -> list[dict[str, str]]:
    """A function's parameters as written: name, annotation, default. A
    method's first parameter (its `self` / `cls`) is not one a caller
    passes."""
    args = fn.args
    positional = [*args.posonlyargs, *args.args]
    defaults: list[ast.expr | None] = [None] * (len(positional) - len(args.defaults))
    defaults.extend(args.defaults)
    entries: list[tuple[ast.arg, ast.expr | None]] = [
        *zip(positional, defaults),
        *zip(args.kwonlyargs, args.kw_defaults),
    ]
    if method and positional:
        entries = entries[1:]
    found: list[dict[str, str]] = []
    for arg, default in entries:
        entry = {"name": arg.arg}
        annotation = segment(text, arg.annotation)
        if annotation:
            entry["type"] = annotation
        default_text = segment(text, default)
        if default_text is not None:
            entry["defaultValue"] = default_text
        found.append(entry)
    return found
