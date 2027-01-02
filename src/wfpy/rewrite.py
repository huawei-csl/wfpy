"""wfpy.rewrite — libcst rewrite primitives for diagram edits."""

from __future__ import annotations

import ast
import copy
import dataclasses
import functools
import hashlib
import keyword
import math
import re
import secrets
import sys
import tempfile
import textwrap
import warnings
from pathlib import Path
from collections import Counter
from collections.abc import Collection
from typing import (
    IO,
    TYPE_CHECKING,
    Any,
    Callable,
    Iterable,
    Iterator,
    Mapping,
    NamedTuple,
    NoReturn,
    Sequence,
    TypeVar,
    cast,
)

import libcst as cst
import libcst.matchers as m

from wfpy._drawable_source import (
    drawable_source,
    fault_errors,
    fault_owner,
    mark_faults,
    syntax_fault,
)
from wfpy._source_bytes import SourceError, SourceFile, lenient_text, read_source
from wfpy._source_repair import SourceFault
from wfpy.graph import SECOND_PRODUCER, second_producer_refusal
from wfpy._action_keys import port_of_key, rows_declared
from wfpy._body_ways import Case, Loop, State, Ways, When, both, either, fewer
from wfpy._node_names import number_copies, numbered_on
from wfpy._block_edits import (
    At,
    Body,
    Copy,
    Drawn,
    Join,
    Made,
    Meeting,
    Reach,
    Twice,
    Use,
    _suites,
    arm_of,
    beside,
    changed_in,
    comments_of,
    comments_of_pass,
    first_unlike,
    given_by_line,
    given_through,
    jumps,
    leaves,
    meeting,
    named_by,
    reads_still,
    statements_in,
    suite_of_part,
    ways_without,
)
from wfpy._connection_rules import (
    DUPLICATE,
    THE_WORKFLOW,
    TYPE_MISMATCH,
    WRONG_SOURCE,
    WRONG_TARGET,
    End,
    PortOf,
    duplicate_refusal,
    end_of_node,
    end_of_workflow,
    refusal,
    type_written,
)
from wfpy._node_rules import static_faults, static_warnings
from wfpy._port_types import Form, feeds, said_apart
from wfpy._source_text import python_literal, writable_between
from wfpy._sure_names import (
    Doubt,
    Missed,
    Origins,
    Reading,
    _read_in,
    bound_again_in,
    bound_in,
    deleted_in,
    doubt_at,
    givers,
    locals_of,
    place_of,
    surely_runs,
    word_of,
)
from wfpy.types import (
    ResourceNames,
    port_side,
    port_side_by_name,
    port_without_direction_notice,
    resource_names,
    type_ext,
    type_text,
)
from wfpy.workflow_identity import (
    detect_dynamic_workflow_identity_issues,
    format_dynamic_workflow_identity_error,
)

if TYPE_CHECKING:
    from wfpy._connect_calls import Called
    from wfpy._helper_calls import Helper
    from wfpy._loop_turns import Turns
    from wfpy._node_ports import PortWord
    from wfpy._port_words import Place, PortWords
    from wfpy._project_index import ProjectIndex
    from wfpy._python_blocks import Block, Blocks, Part

__all__ = [
    "RewriteError",
    "RewriteEngine",
    "load_drawable_module",
    "load_module",
    "unparsed_file_graph",
]


def _expr_to_code(node: cst.CSTNode | None) -> str:
    if node is None:
        return ""
    return cst.Module([]).code_for_node(node).strip()


def _dotted_name(node: cst.BaseExpression) -> str:
    """`a.b.c` for the module of a `from a.b.c import ...`."""
    if isinstance(node, cst.Name):
        return node.value
    if isinstance(node, cst.Attribute):
        return f"{_dotted_name(node.value)}.{node.attr.value}"
    return ""


class _NamesUsed(cst.CSTVisitor):
    """The names a node reads: not the attribute of `a.b`, nor the keyword
    of `f(k=v)`."""

    def __init__(self) -> None:
        self.names: set[str] = set()

    def visit_Name(self, node: cst.Name) -> None:
        self.names.add(node.value)

    def visit_Attribute(self, node: cst.Attribute) -> bool:
        node.value.visit(self)
        return False

    def visit_Arg(self, node: cst.Arg) -> bool:
        node.value.visit(self)
        return False


def _names_used(node: cst.CSTNode) -> set[str]:
    visitor = _NamesUsed()
    node.visit(visitor)
    return visitor.names


_DECORATOR_ARG_ALIASES = {
    # `@agent(variant=...)` and `reasoningEffort=...` are one setting.
    ("agent", "reasoning_effort"): "variant",
}


def _decorator_arg_key(annotation_name: str, name: str) -> str:
    """The arg a decorator keyword names, whatever its spelling: wfpy's
    decorators take each parameter in snake_case and in camelCase
    (``use_skill``, ``useSkill``), so both are one key. The decorator is
    named with its module or without it (``wfpy.agent``, ``agent``)."""
    snake = re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", name).lower()
    return _DECORATOR_ARG_ALIASES.get((_annotation_leaf(annotation_name), snake), snake)


def _literal_text(node: cst.BaseExpression | None) -> str | None:
    """The text of a string literal (implicitly concatenated too); None for
    anything else, an f-string or a name included."""
    if isinstance(node, (cst.SimpleString, cst.ConcatenatedString)):
        value = node.evaluated_value
        return value if isinstance(value, str) else None
    return None


def _dict_entry(node: cst.Dict, key: str) -> cst.DictElement | None:
    """The entry of a dict display whose key is the string *key*."""
    for element in node.elements:
        if isinstance(element, cst.DictElement) and _literal_text(element.key) == key:
            return element
    return None


_JSON_NAMES = {"true": "True", "false": "False", "null": "None"}


def _json_names_to_python(value: cst.BaseExpression) -> cst.BaseExpression:
    """*value* with ``true``, ``false`` and ``null`` written as Python
    (``True``, ``False``, ``None``) wherever a JSON value can hold them: the
    value itself, and at any depth the keys and values of a dict display and
    the items of a list, tuple or set display. An editor writes the JSON
    spelling (the export gives booleans as ``true``, and JSON-valued args
    such as ``outputValidators`` as JSON), which Python does not read.

    A name anywhere else (an argument of a call, an attribute, a subscript)
    is the file's own and is left as written; so is every string, a key
    included, whatever its spelling: ``maxRepairAttempts`` inside a value
    stays camelCase, for only a keyword of the decorator has a snake_case
    spelling (``_decorator_arg_key``)."""
    if isinstance(value, cst.Name):
        python = _JSON_NAMES.get(value.value)
        return value.with_changes(value=python) if python is not None else value
    if isinstance(value, cst.Dict):
        return value.with_changes(
            elements=[
                element.with_changes(
                    key=_json_names_to_python(element.key),
                    value=_json_names_to_python(element.value),
                )
                if isinstance(element, cst.DictElement)
                else element
                for element in value.elements
            ]
        )
    if isinstance(value, (cst.List, cst.Tuple, cst.Set)):
        return value.with_changes(
            elements=[
                element.with_changes(value=_json_names_to_python(element.value))
                if isinstance(element, cst.Element)
                else element
                for element in value.elements
            ]
        )
    return value


def _ast_parse(text: str, mode: str = "exec") -> Any:
    """``ast.parse`` without the warnings Python gives as it reads a text
    (an escape it does not know, ``"x\\d"``): the rewrite reads a file, it
    does not run it, and the file's own warnings are its import's to give.
    ``warnings.catch_warnings`` changes the process's filters while it
    reads: it is not safe for two threads at once on a build with the GIL
    (the sidecar handles one request at a time), and it resets the record
    of the warnings already given, so that a warning of the ``default``
    action is given once more after it. Silencing the parser another way
    depends on how CPython calls the warnings module, which is not public."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return ast.parse(text, mode=mode)


def _ast_of(
    node: cst.BaseExpression, in_the_file: dict[str, str] | None = None
) -> tuple[str, ast.expr]:
    """The text of an expression and its `ast`, for the readings that take
    one (`_agent_source`). An expression this Python does not read (a
    syntax of a later Python, an integer of more digits than it converts)
    is refused: libcst reads more than ``ast`` does. ``unreadable_value``
    when the expression is the edit's; ``unreadable_file_value`` when it is
    a value the file writes, which the edit is not the cause of:
    *in_the_file* gives its ``entity``, ``argument`` and ``file``."""
    text = cst.Module(body=[]).code_for_node(node).strip()
    try:
        return text, _ast_parse(text, mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        # Python 3.10 raises ValueError for a NUL in the text.
        pass
    # A value over lines that libcst holds without its brackets.
    try:
        return f"({text})", _ast_parse(f"({text})", mode="eval").body
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        shown = " ".join(text.split())
        shown = shown[:60] + "..." if len(shown) > 60 else shown
        python = f"this Python ({sys.version_info.major}.{sys.version_info.minor})"
        why = f"{type(exc).__name__}: {exc}"
        said = f"{shown} is not read by {python}: {why}"
        if in_the_file is not None:
            raise RewriteError(
                message=(
                    f"@agent on {in_the_file['entity']}: the file writes "
                    f"{in_the_file['argument']} as {shown}, which {python} does not read "
                    f"({why}); edit it in the file"
                ),
                diagnostic={
                    "code": "unreadable_file_value",
                    "argument": in_the_file["argument"],
                    "file": in_the_file["file"],
                },
            ) from None
        raise RewriteError(message=said, diagnostic={"code": "unreadable_value"}) from None


def _options_from_edit(text: Any, entity: str, file_path: str) -> Any:
    """The value an edit gives ``@agent``'s ``options``: JSON, which is what
    the export gives (`_graph_export._json_text`) and an editor sends back,
    or a Python literal of JSON values (``True``, single quotes). A number
    JSON cannot carry (``NaN``, ``Infinity``, ``1e400``, which Python's json
    reads as an infinity), and a value that is not a JSON value (a name, a
    call, a tuple), are refused, naming the place in the value."""
    import json

    from wfpy._agent_source import NotJson, json_value

    def refused(exc: NotJson) -> RewriteError:
        return RewriteError(
            message=f"@agent on {entity}: {exc}; options is a JSON object",
            diagnostic={"code": "invalid_options", "argument": "options", "file": file_path},
        )

    class _Uncarried:
        """A number JSON cannot carry, where the edit writes it."""

        def __init__(self, name: str) -> None:
            self.name = name

    def place(item: Any, where: str) -> None:
        # The first number JSON cannot carry, named by its place.
        if isinstance(item, _Uncarried):
            said = f"{where} is {item.name}, which JSON cannot carry"
            raise refused(NotJson(said, uncarried=True))
        if isinstance(item, dict):
            for key, inner in item.items():
                place(inner, f"{where}[{key!r}]")
        if isinstance(item, list):
            for index, inner in enumerate(item):
                place(inner, f"{where}[{index}]")

    source = str(text if text is not None else "").strip()
    try:
        value = json.loads(source, parse_constant=_Uncarried)
    except ValueError:
        expression = _json_names_to_python(
            _parse_user_expression(
                source, f"the value of options on @agent {entity}", argument="options"
            )
        )
        try:
            value = json_value(_ast_of(expression)[1], "options")
        except NotJson as exc:
            raise refused(exc) from None
        return value

    def finite(item: Any, where: str) -> None:
        if isinstance(item, float) and not math.isfinite(item):
            raise refused(NotJson(f"{where} is {item!r}, which JSON cannot carry", uncarried=True))
        if isinstance(item, dict):
            for key, inner in item.items():
                finite(inner, f"{where}[{key!r}]")
        if isinstance(item, list):
            for index, inner in enumerate(item):
                finite(inner, f"{where}[{index}]")

    place(value, "options")
    finite(value, "options")
    return value


def _same_json(a: Any, b: Any) -> bool:
    """Whether two JSON values are the same: ``True`` is not ``1``, and a
    string is not a number. ``7`` is ``7.0``: an editor written in
    JavaScript reads both as one number and sends it back as ``7``, so the
    file's ``7.0`` is kept, not rewritten (an option that takes a float
    takes an integer too, `_generation_runtime.OPTIONS`)."""
    numbers = (int, float)
    if isinstance(a, numbers) and isinstance(b, numbers):
        if isinstance(a, bool) or isinstance(b, bool):
            return type(a) is type(b) and a == b
        return bool(a == b)
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(_same_json(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(_same_json(x, y) for x, y in zip(a, b))
    return bool(a == b)


def _merged_dict_display(source: cst.Dict, old: dict[str, Any], new: dict[str, Any]) -> cst.Dict:
    """The file's dict display *source* (whose value is *old*) made to hold
    *new*, laid out as it is: an entry whose value did not change is left as
    written, comments and all; a changed one takes its new value in its
    place (a dict merged the same way); one *new* lacks goes, and one it
    adds goes at the end."""
    merged = source
    for key in old:
        if key not in new:
            merged = _without_entry(merged, key)
    given: list[cst.DictElement] = []
    for key, value in new.items():
        if key in old and _same_json(old[key], value):
            continue
        written: cst.BaseExpression = cst.parse_expression(python_literal(value))
        entry = _dict_entry(source, key)
        if (
            entry is not None
            and isinstance(entry.value, cst.Dict)
            and isinstance(old.get(key), dict)
            and isinstance(value, dict)
        ):
            written = _merged_dict_display(entry.value, old[key], value)
        given.append(cst.DictElement(key=cst.parse_expression(python_literal(key)), value=written))
    return _with_entries(merged, cst.Dict(elements=given)) if given else merged


def _configured_mcp_servers(value: cst.BaseExpression) -> list[tuple[str, cst.Dict]] | None:
    """The servers a list of ``@agent``'s MCP servers configures, each with its
    name, as written; None when the file computes the list or an item of it
    (only a string, a registry server's name, and a dict with a literal
    ``"name"`` are read). ``None`` is no server."""
    if isinstance(value, cst.Name) and value.value == "None":
        return []
    if not isinstance(value, (cst.List, cst.Tuple)):
        return None
    configured: list[tuple[str, cst.Dict]] = []
    for element in value.elements:
        if not isinstance(element, cst.Element):
            return None
        if _literal_text(element.value) is not None:
            continue
        if not isinstance(element.value, cst.Dict):
            return None
        entry = _dict_entry(element.value, "name")
        name = _literal_text(entry.value) if entry is not None else None
        if name is None:
            return None
        configured.append((name, element.value))
    return configured


def _without_entry(node: cst.Dict, key: str) -> cst.Dict:
    """The dict display *node* without its entry *key* (`_without_elements`)."""
    named = [
        element
        for element in node.elements
        if isinstance(element, cst.DictElement) and _literal_text(element.key) == key
    ]
    return cast(cst.Dict, _without_elements(node, named))


#: A display a decorator writes, and an element of one.
_Entries = cst.Dict | cst.List | cst.Tuple
_Entry = cst.DictElement | cst.Element


def _without_elements(display: _Entries, gone: Sequence[_Entry]) -> _Entries:
    """The display *display* without the elements *gone*; the comma before the
    closing brace stays as it was. The comments of an element go with it,
    those of the others stay: the one on an element's own line, and the lines
    above the element after it (which libcst holds after the comma of the
    element removed, or after the opening brace). A tuple is one written with
    its parentheses, as each in a display is."""

    def first_line(whitespace: Any) -> Any:
        if isinstance(whitespace, cst.ParenthesizedWhitespace):
            return whitespace.first_line
        return None

    def with_first_line(whitespace: Any, line: Any) -> Any:
        if line is None or not isinstance(whitespace, cst.ParenthesizedWhitespace):
            return whitespace
        return whitespace.with_changes(first_line=line)

    opening: Any
    closing: Any
    if isinstance(display, cst.Dict):
        opening, closing = display.lbrace, display.rbrace
    elif isinstance(display, cst.List):
        opening, closing = display.lbracket, display.rbracket
    else:
        opening, closing = display.lpar[-1], display.rpar[0]
    entries: list[Any] = list(display.elements)
    kept: list[Any] = []
    if all(element in gone for element in entries):
        # No entry is left, and every comment between the braces was one of
        # an entry's: the lines above it, or the one on its line.
        opening, closing, entries = type(opening)(), type(closing)(), []
    for element in entries:
        if element not in gone:
            kept.append(element)
            continue
        removed = element.comma
        if not kept:
            # The lines above the next entry go after the opening brace,
            # with the comment on the brace's own line.
            if isinstance(removed, cst.Comma):
                after = opening.whitespace_after
                if isinstance(removed.whitespace_after, cst.ParenthesizedWhitespace):
                    after = with_first_line(removed.whitespace_after, first_line(after))
                opening = opening.with_changes(whitespace_after=after)
            continue
        before = kept[-1].comma
        own = first_line(before.whitespace_after) if isinstance(before, cst.Comma) else None
        if element is not entries[-1] and isinstance(removed, cst.Comma):
            between = with_first_line(removed.whitespace_after, own)
            kept[-1] = kept[-1].with_changes(comma=removed.with_changes(whitespace_after=between))
        else:
            # The last entry: the one before is now last, and its comment
            # goes where libcst holds the last one's, before the brace.
            kept[-1] = kept[-1].with_changes(comma=removed)
            closing = closing.with_changes(
                whitespace_before=with_first_line(closing.whitespace_before, own)
            )
    if isinstance(display, cst.Dict):
        return display.with_changes(elements=kept, lbrace=opening, rbrace=closing)
    if isinstance(display, cst.List):
        return display.with_changes(elements=kept, lbracket=opening, rbracket=closing)
    lpar, rpar = [*display.lpar[:-1], opening], [closing, *display.rpar[1:]]
    return display.with_changes(elements=kept, lpar=lpar, rpar=rpar)


def _with_entries(source: cst.Dict, given: cst.Dict) -> cst.Dict:
    """The file's dict *source*, laid out as it is, with the entries *given*:
    one *source* has takes the given value in its place, one it lacks goes at
    its end, laid out as the entries before it."""
    keys = {_literal_text(e.key) for e in source.elements if isinstance(e, cst.DictElement)}
    values: dict[str, cst.BaseExpression] = {}
    added: list[cst.DictElement] = []
    for entry in given.elements:
        key = _literal_text(entry.key) if isinstance(entry, cst.DictElement) else None
        if not isinstance(entry, cst.DictElement) or key is None:
            continue
        if key in keys:
            values[key] = entry.value
        else:
            added.append(entry)
    entries: list[cst.BaseDictElement] = []
    for element in source.elements:
        key = _literal_text(element.key) if isinstance(element, cst.DictElement) else None
        if isinstance(element, cst.DictElement) and key is not None and key in values:
            entries.append(element.with_changes(value=values[key]))
        else:
            entries.append(element)
    for entry in added:
        if not entries:
            entries.append(entry.with_changes(comma=cst.MaybeSentinel.DEFAULT))
            continue
        # The new last entry takes the old last's comma (a trailing one, and the
        # break before the brace); the old last, the comma between entries.
        # A comment stays where it is: the one on the old last's line with
        # it (libcst holds it after its comma, or before the brace), and the
        # lines above an entry are not copied above a new one.
        trailing = entries[-1].comma
        between: cst.Comma = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
        if len(entries) > 1 and isinstance(entries[-2].comma, cst.Comma):
            between = _bare_comma(entries[-2].comma)
        elif isinstance(source.lbrace.whitespace_after, cst.ParenthesizedWhitespace):
            between = cst.Comma(whitespace_after=_bare_break(source.lbrace.whitespace_after))
        if isinstance(between.whitespace_after, cst.ParenthesizedWhitespace):
            own_line: cst.TrailingWhitespace | None = None
            if isinstance(trailing, cst.Comma) and isinstance(
                trailing.whitespace_after, cst.ParenthesizedWhitespace
            ):
                own_line = trailing.whitespace_after.first_line
                trailing = _bare_comma(trailing)
            elif isinstance(source.rbrace.whitespace_before, cst.ParenthesizedWhitespace):
                before = source.rbrace.whitespace_before
                own_line = before.first_line
                source = source.with_changes(
                    rbrace=source.rbrace.with_changes(
                        whitespace_before=before.with_changes(
                            first_line=cst.TrailingWhitespace(newline=before.first_line.newline)
                        )
                    )
                )
            if own_line is not None:
                between = between.with_changes(
                    whitespace_after=between.whitespace_after.with_changes(first_line=own_line)
                )
        entries[-1] = entries[-1].with_changes(comma=between)
        entries.append(entry.with_changes(comma=trailing))
    return source.with_changes(elements=entries)


def _bare_break(after: cst.ParenthesizedWhitespace) -> cst.ParenthesizedWhitespace:
    """A line break and the indent after it, without the comment on its
    line or the lines below it."""
    return after.with_changes(
        first_line=cst.TrailingWhitespace(newline=after.first_line.newline), empty_lines=[]
    )


def _bare_comma(comma: cst.Comma) -> cst.Comma:
    """*comma* with the break after it and no comment: neither the one on
    its line nor the lines above the next entry."""
    after = comma.whitespace_after
    if not isinstance(after, cst.ParenthesizedWhitespace):
        return comma
    return comma.with_changes(whitespace_after=_bare_break(after))


def _keep_configured_mcp_servers(
    update: cst.BaseExpression, existing_args: Sequence[cst.Arg]
) -> tuple[cst.BaseExpression, bool]:
    """``@agent``'s ``mcpServers`` as an IDE writes it, with what the file
    has kept; and whether the file's ``mcpServerConfigs`` goes.

    The update is the agent's whole list of servers, each one once. The IDE
    sees the servers configured in the file (dicts, in ``mcpServers`` or
    ``mcpServerConfigs``) as the graph export gives them: their values, not
    the expressions that compute them, and the names of their env, not its
    values. So it writes a server it did not edit as its name, and an edited
    one with the fields it changed. A server is known by its name:

    - a name the file configures is that server's dict as the file writes it;
    - a dict for a server the file configures is the file's dict, laid out
      as it is, with the values the update gives; every other entry (its
      ``env``, a ``url`` the file computes) is kept;
    - a dict for a name the file does not configure is a new server, written
      as given (a server renamed in the IDE is one: the file's goes);
    - an ``envKeys`` the export gave is not written, and a dict with no
      literal name is refused.

    A literal ``mcpServerConfigs`` goes: the servers the update names are in
    ``mcpServers`` now, and one it leaves out is left out. One the file
    computes stays as written, and a name in ``mcpServers`` is its server
    when the workflow runs; a dict the file does not configure may be one of
    its servers, edited, with the rest left out: refused while it computes
    them. A ``mcpServers`` the file computes, or an item of it (``SERVERS``,
    ``[*BASE]``, ``[DOCS]``, ``{"name": DOCS_NAME}``), has no dict to keep:
    refused, not overwritten. So is a file that gives an argument under both
    its spellings, or configures one server twice: the workflow reads one of
    them.
    """
    configured: dict[str, cst.Dict] = {}
    drop_configs = False
    computed_configs: str | None = None
    spellings: dict[str, str] = {}
    for arg in existing_args:
        keyword = arg.keyword.value if arg.keyword is not None else None
        key = _decorator_arg_key("agent", keyword) if keyword is not None else None
        if keyword is None or key is None or key not in ("mcp_servers", "mcp_server_configs"):
            continue
        if key in spellings:
            raise RewriteError(
                message=f"@agent: the file gives both {spellings[key]} and {keyword}; keep one")
        spellings[key] = keyword
        found = _configured_mcp_servers(arg.value)
        if found is None and key == "mcp_servers":
            raise RewriteError(
                message=(f"@agent: the file computes {keyword}, or a server in it; "
                         "edit its MCP servers there"))
        if found is None:
            computed_configs = keyword
            continue
        for name, server in found:
            if name in configured:
                # The run takes one of them, a merge would keep the other.
                raise RewriteError(
                    message=f"@agent: the file configures the MCP server {name!r} twice; keep one")
            configured[name] = server
        if key == "mcp_server_configs":
            drop_configs = True
    if not isinstance(update, (cst.List, cst.Tuple)):
        return update, drop_configs

    kept: list[cst.BaseElement] = []
    named: set[str] = set()
    for element in update.elements:
        if not isinstance(element, cst.Element):
            kept.append(element)
            continue
        value: cst.BaseExpression = element.value
        given: cst.Dict | None = None
        server_name: str | None
        if isinstance(value, cst.Dict):
            given = _without_entry(value, "envKeys")
            entry = _dict_entry(given, "name")
            server_name = _literal_text(entry.value) if entry is not None else None
            if server_name is None:
                raise RewriteError(
                    message="@agent: an MCP server in mcpServers needs a name, as a string")
        else:
            server_name = _literal_text(value)
        if server_name is not None:
            if server_name in named:
                raise RewriteError(message=f"@agent: mcpServers gives {server_name!r} twice")
            named.add(server_name)
        source = configured.get(server_name) if server_name is not None else None
        if given is not None and source is None and computed_configs is not None:
            raise RewriteError(
                message=f"@agent: the file computes {computed_configs}; edit its MCP servers there")
        if source is not None:
            value = _with_entries(source, given) if given is not None else source
        elif given is not None:
            value = given
        kept.append(element.with_changes(value=value))
    return update.with_changes(elements=kept), drop_configs


def _lay_out_call_args(
    call: cst.Call, original: list[cst.Arg], merged: list[tuple[cst.Arg, int | None]]
) -> tuple[list[cst.Arg], cst.BaseParenthesizableWhitespace]:
    """The call's args after a merge, each with the index it had in *original*
    (None for one appended), laid out as *original* was, and the whitespace
    after the opening parenthesis.

    Two args that stay next to each other keep what is between them. Else the
    break before an arg is the call's own separator (or, for the last, its
    original ending: a trailing comma, the newline before the closing
    parenthesis), carrying the comment that ended the previous arg's line and
    the comment lines written above the next arg, or above the closing
    parenthesis. A removed arg's comments go with it.

    The break of a line is read where the call writes it: after the comma
    (``a,⏎b``), or before it in a call whose commas open the lines
    (``a⏎, b``). An arg that follows a removed one that opened a line takes
    its place on that line, and a break that has to be made (for a comment to
    stay on its arg) indents the next arg as the call indents its args.

    A call with no arg takes its first ones on its line (``@agent()``). One
    written over lines stays so: an arg per line, indented as the call's
    comment lines are (four spaces with none), a comma after the last, and the
    closing parenthesis on its line, where it was. A comment on the opening
    line stays there, and the comment lines stay above the first arg."""
    if not original:
        inside = call.whitespace_before_args
        if not merged or not isinstance(inside, cst.ParenthesizedWhitespace):
            return [a.with_changes(comma=cst.MaybeSentinel.DEFAULT) for a, _ in merged], inside
        indent = next(
            (line.whitespace for line in reversed(inside.empty_lines)
             if line.comment is not None and line.indent and line.whitespace.value),
            cst.SimpleWhitespace("    "),
        )
        own_line = cst.ParenthesizedWhitespace(indent=True, last_line=indent)
        closing = cst.ParenthesizedWhitespace(indent=inside.indent, last_line=inside.last_line)
        return [
            arg.with_changes(
                comma=cst.Comma(whitespace_after=closing if j == len(merged) - 1 else own_line),
                whitespace_after_arg=cst.SimpleWhitespace(""))
            for j, (arg, _) in enumerate(merged)
        ], inside.with_changes(indent=True, last_line=indent)
    last_index = len(original) - 1
    last = original[last_index]

    sample = next((a.comma for a in original[:-1] if isinstance(a.comma, cst.Comma)), None)
    # Commas that open the lines: the break, and a comment that ends the
    # line, are before the comma and not after it.
    leading = sample is not None and any(
        isinstance(a.comma, cst.Comma) and isinstance(a.comma.whitespace_before, cst.ParenthesizedWhitespace)
        for a in original
    )

    def broken(comma: cst.Comma) -> cst.BaseParenthesizableWhitespace:
        return comma.whitespace_before if leading else comma.whitespace_after

    def with_break(comma: cst.Comma, ws: cst.BaseParenthesizableWhitespace) -> cst.Comma:
        return comma.with_changes(whitespace_before=ws) if leading else comma.with_changes(whitespace_after=ws)

    def ending(i: int) -> cst.BaseParenthesizableWhitespace:
        arg = original[i]
        return broken(arg.comma) if isinstance(arg.comma, cst.Comma) else arg.whitespace_after_arg

    def comment(i: int | None) -> cst.TrailingWhitespace | None:
        ws = ending(i) if i is not None else None
        return ws.first_line if isinstance(ws, cst.ParenthesizedWhitespace) else None

    def above(i: int | None) -> list[cst.EmptyLine]:
        """The comment lines written above original arg *i* (None: a new arg)."""
        if i is None:
            return []
        ws = call.whitespace_before_args if i == 0 else ending(i - 1)
        return list(ws.empty_lines) if isinstance(ws, cst.ParenthesizedWhitespace) else []

    closing_lines = above(last_index + 1) if isinstance(ending(last_index), cst.ParenthesizedWhitespace) else []

    # A break after which the call opens a line with an arg, for one that has to be made.
    arg_break = next(
        (ws for ws in (call.whitespace_before_args, *(ending(i) for i in range(last_index)))
         if isinstance(ws, cst.ParenthesizedWhitespace)),
        cst.ParenthesizedWhitespace(indent=True, last_line=cst.SimpleWhitespace("    ")),
    )

    separator: cst.Comma
    if sample is not None:
        separator = sample
    elif isinstance(call.whitespace_before_args, cst.ParenthesizedWhitespace):
        # One arg on a line of its own: the next ones go on lines of their own, as indented.
        separator = cst.Comma(whitespace_after=cst.ParenthesizedWhitespace(
            indent=call.whitespace_before_args.indent, last_line=call.whitespace_before_args.last_line))
    elif isinstance(last.comma, cst.Comma) and isinstance(last.comma.whitespace_after, cst.ParenthesizedWhitespace):
        separator = cst.Comma(whitespace_after=cst.ParenthesizedWhitespace(
            indent=True, last_line=cst.SimpleWhitespace("    ")))
    else:
        separator = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))

    laid: list[cst.Arg] = []
    for j, (arg, index) in enumerate(merged):
        if j == len(merged) - 1:
            if index == last_index:
                laid.append(arg)
                continue
            if isinstance(last.comma, cst.Comma):
                laid.append(arg.with_changes(
                    comma=with_break(last.comma, _line_break(broken(last.comma), comment(index), closing_lines)),
                    whitespace_after_arg=last.whitespace_after_arg))
            else:
                laid.append(arg.with_changes(
                    comma=cst.MaybeSentinel.DEFAULT,
                    whitespace_after_arg=_line_break(last.whitespace_after_arg, comment(index), closing_lines)))
            continue
        following = merged[j + 1][1]
        if index is not None and following == index + 1 and isinstance(arg.comma, cst.Comma):
            laid.append(arg)
            continue
        # Args removed between two kept ones: the next keeps the break it was
        # written after; an appended arg takes the call's separator.
        written = original[following - 1].comma if following is not None and index is not None else None
        template = written if isinstance(written, cst.Comma) else separator
        after = broken(template)
        if (
            not isinstance(after, cst.ParenthesizedWhitespace)
            and index is not None
            and index != last_index
            and isinstance(ending(index), cst.ParenthesizedWhitespace)
        ):
            # The arg removed after this one opened a line: the next takes its place there.
            after = ending(index)
        laid.append(arg.with_changes(
            comma=with_break(template, _line_break(after, comment(index), above(following), arg_break)),
            whitespace_after_arg=cst.SimpleWhitespace("")))

    before = call.whitespace_before_args
    if not merged:
        # `@agent()`, or, with comments to keep (on the opening line, above
        # the closing parenthesis), those on lines of their own.
        opening = before.first_line if isinstance(before, cst.ParenthesizedWhitespace) else None
        if (opening is None or opening.comment is None) and not closing_lines:
            before = cst.SimpleWhitespace("")
        else:
            close = ending(last_index)
            before = cst.ParenthesizedWhitespace(
                first_line=opening if opening is not None else cst.TrailingWhitespace(),
                empty_lines=closing_lines,
                indent=close.indent if isinstance(close, cst.ParenthesizedWhitespace) else True,
                last_line=close.last_line if isinstance(close, cst.ParenthesizedWhitespace) else cst.SimpleWhitespace(""))
    elif merged[0][1] != 0:
        lines = above(merged[0][1])
        if isinstance(before, cst.ParenthesizedWhitespace):
            before = before.with_changes(empty_lines=lines)
        elif lines:
            before = cst.ParenthesizedWhitespace(
                empty_lines=lines, indent=True,
                last_line=separator.whitespace_after.last_line
                if isinstance(separator.whitespace_after, cst.ParenthesizedWhitespace) else cst.SimpleWhitespace("    "))
    return laid, before


def _line_break(
    template: cst.BaseParenthesizableWhitespace,
    comment: cst.TrailingWhitespace | None,
    lines: list[cst.EmptyLine],
    start: cst.ParenthesizedWhitespace | None = None,
) -> cst.BaseParenthesizableWhitespace:
    """*template*'s break and indent, ending its line with *comment* (none
    when None) and followed by the comment *lines*. A template with no line
    break gets one when there is a comment to keep: *start*'s, which indents
    the arg that follows, or, with none, one that leaves the next text (the
    closing parenthesis) at the decorator's indentation."""
    first_line = comment if comment is not None else cst.TrailingWhitespace()
    if isinstance(template, cst.ParenthesizedWhitespace):
        return template.with_changes(first_line=first_line, empty_lines=lines)
    if (comment is None or comment.comment is None) and not lines:
        return template
    if start is not None:
        return start.with_changes(first_line=first_line, empty_lines=lines)
    return cst.ParenthesizedWhitespace(first_line=first_line, empty_lines=lines, indent=True,
                                       last_line=cst.SimpleWhitespace(""))


def _parse_user_expression(
    text: Any, what: str, *, subscript: bool = False, argument: str | None = None
) -> cst.BaseExpression:
    """`text` parsed as a Python expression, or a refusal naming it (with
    `argument`, the argument of a decorator it is the value of).

    Everything the IDE hands over as source — a parameter's value, a port's
    type, an annotation's argument — goes through here, so a value that is
    not Python is told as that (`invalid_expression`) rather than surfacing
    as the parser's crash.

    The result is one value where it is written (an argument, the value of
    a dict's key, a decorator), whatever the text. A tuple written without
    its parentheses (`"a", "b"`, `"a",`) gets them, for `k="a", "b"` is two
    arguments; a text that is not one value with them either (`*rest`) is
    refused as one that is not Python. With `subscript`, the text is what
    `Port[...]` holds, where a tuple needs no parentheses: it is returned
    as parsed.
    """
    source = str(text if text is not None else "").strip()
    try:
        if not source:
            raise ValueError("empty")
        value = cst.parse_expression(source)
        if not subscript:
            if isinstance(value, cst.Tuple) and not value.lpar:
                value = value.with_changes(lpar=[cst.LeftParen()], rpar=[cst.RightParen()])
            if not _is_one_argument(value):
                raise ValueError("not one value")
        return value
    except (cst.ParserSyntaxError, ValueError) as exc:
        detail = str(exc).strip().splitlines()
        raise RewriteError(
            message=f"{what} is not a Python expression: {source!r}",
            diagnostic={
                "code": "invalid_expression",
                "expression": source,
                **({"argument": argument} if argument else {}),
                **({"details": detail[0]} if detail and detail[0] != "empty" else {}),
            },
        ) from None


def _is_one_argument(value: cst.BaseExpression) -> bool:
    """Whether `value`, written as a keyword argument's, reads back as that
    one argument: not as two (`k="a", "b"`), not with a star, and not as no
    Python at all (`k=*y`). What a keyword argument's value may be, a
    positional argument, a dict's value and a decorator may be too."""
    written = cst.Module([]).code_for_node(cst.Call(func=cst.Name("f"), args=[_keyword_arg("k", value)]))
    try:
        call = cst.parse_expression(written)
    except cst.ParserSyntaxError:
        return False
    if not (isinstance(call, cst.Call) and isinstance(call.func, cst.Name) and len(call.args) == 1):
        return False
    arg = call.args[0]
    return arg.keyword is not None and arg.keyword.value == "k" and not arg.star


def _free_names(expr: cst.BaseExpression) -> list[str]:
    """The names `expr` reads from its scope, in order, once each: not an
    attribute (`File.path`'s `path`), a keyword (`File(path=...)`), or a
    name the expression binds itself (a lambda's parameter, a
    comprehension's variable, a `:=` target)."""
    read: list[str] = []
    own: set[str] = set()

    class _Names(cst.CSTVisitor):
        def visit_Attribute(self, node: cst.Attribute) -> bool:
            node.value.visit(self)
            return False

        def visit_Arg(self, node: cst.Arg) -> bool:
            node.value.visit(self)
            return False

        def visit_Param(self, node: cst.Param) -> bool:
            own.add(node.name.value)
            if node.default is not None:
                node.default.visit(self)
            return False

        def visit_CompFor(self, node: cst.CompFor) -> None:
            for target in _target_names(node.target):
                own.add(target)

        def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
            for target in _target_names(node.target):
                own.add(target)

        def visit_Name(self, node: cst.Name) -> None:
            if node.value not in read:
                read.append(node.value)

    expr.visit(_Names())
    return [name for name in read if name not in own and name not in ("True", "False", "None")]


def _keyword_arg(name: str, value: cst.BaseExpression) -> cst.Arg:
    """`name=value`, as a keyword argument is written by hand."""
    return cst.Arg(
        keyword=cst.Name(name),
        value=value,
        equal=cst.AssignEqual(
            whitespace_before=cst.SimpleWhitespace(""),
            whitespace_after=cst.SimpleWhitespace(""),
        ),
    )


def _with_inserted(items: list[Any], at: int, new: Any, opening: Any) -> list[Any]:
    """`items` (call arguments or dict elements, each carrying its comma) with
    `new` at index `at`, the commas laid out as the neighbours' are: one per
    line in a list written one per line, `, ` in one written on a line.
    `opening` is the whitespace after the opening bracket, which tells a
    one-item list's layout."""
    items = list(items)
    if not items:
        return [new.with_changes(comma=cst.MaybeSentinel.DEFAULT)]
    if len(items) >= 2:
        separator = items[min(max(at - 1, 0), len(items) - 2)].comma
        if not isinstance(separator, cst.Comma):
            separator = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
    elif isinstance(opening, cst.ParenthesizedWhitespace):
        separator = cst.Comma(whitespace_after=opening.deep_clone())
    else:
        separator = cst.Comma(whitespace_after=cst.SimpleWhitespace(" "))
    if at >= len(items):
        trailing = items[-1].comma
        items[-1] = items[-1].with_changes(comma=separator.deep_clone())
        items.append(new.with_changes(comma=trailing))
    else:
        items.insert(at, new.with_changes(comma=separator.deep_clone()))
    return items


def _with_removed(items: list[Any], at: int) -> list[Any]:
    """`items` without the one at `at`; the last keeps what the list ended with."""
    items = list(items)
    removed = items.pop(at)
    if items and at == len(items):
        items[-1] = items[-1].with_changes(comma=removed.comma)
    return items


def _string_value(node: cst.CSTNode | None) -> str | None:
    """The value of a plain string literal (`"x"`, `'x'`), else None."""
    if isinstance(node, cst.SimpleString):
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = node.evaluated_value
        except (SyntaxError, ValueError):
            return None
        return value if isinstance(value, str) else None
    return None


def _string_constant(node: cst.CSTNode) -> str | None:
    """The value of a string literal, plain (`"Out"`, `'Out'`) or written in
    parts (`"O" "ut"`), else None; None too for one Python refuses to read
    and libcst parses: one with a NUL character, one with a `\\N{...}` name
    newer than this Python's Unicode data, and before libcst 1.10 one with
    any escape Python refuses (`"\\N{BOGUS}"`, `"\\x4"`)."""
    if isinstance(node, (cst.SimpleString, cst.ConcatenatedString)):
        try:
            # An escape Python does not know (`"C:\\dir"`) warns as it is
            # read; the value is still the one the file gives.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                value = node.evaluated_value
        except (SyntaxError, ValueError):
            return None
        return value if isinstance(value, str) else None
    return None


def _node_and_port(expr: str) -> tuple[str, str]:
    """`node` and `port` of an end written `node.port`, where `port` may be a
    name that is no attribute (`name="my port"`); two empty strings for a
    boundary port's name and for any other expression."""
    node, dot, port = (part.strip() for part in expr.partition("."))
    return (node, port) if dot and node.isidentifier() and port else ("", "")


def _port_of(end: cst.BaseExpression) -> tuple[cst.BaseExpression, str] | None:
    """What the end `end` of a connection is a port of, and the port, as
    written: of `x.P`, and of `getattr(x, "P")`, which is the same port and
    the only way Python has to write one whose name is no plain word
    (`getattr(child, "a-b")`). None for any other expression."""
    if isinstance(end, cst.Attribute):
        return end.value, end.attr.value
    if (
        isinstance(end, cst.Call)
        and isinstance(end.func, cst.Name)
        and end.func.value == "getattr"
        and len(end.args) in (2, 3)
        and not any(arg.keyword is not None or arg.star for arg in end.args)
    ):
        of, port = end.args[0].value, _string_constant(end.args[1].value)
        made = isinstance(of, cst.NamedExpr) and isinstance(of.value, cst.Call)
        if port and (made or isinstance(of, (cst.Name, cst.Attribute, cst.Call))):
            return of, port
    return None


def _value_given(at: cst.CSTNode, name: str) -> cst.BaseExpression | None:
    """The expression the assignment `at` gives `name`, where it is written as
    one: `Make()` for `x = Make()` and for the `x` of `x, y = Make(), Take()`."""
    if isinstance(at, cst.Assign):
        targets: list[cst.BaseExpression] = [target.target for target in at.targets]
    elif isinstance(at, (cst.AnnAssign, cst.NamedExpr)):
        targets = [at.target]
    else:
        return None
    value = at.value
    for target in targets:
        if isinstance(target, cst.Name) and target.value == name:
            return value
        if (
            isinstance(target, (cst.Tuple, cst.List))
            and isinstance(value, (cst.Tuple, cst.List))
            and all(isinstance(e, cst.Element) for e in (*target.elements, *value.elements))
        ):
            for one, part in zip(target.elements, value.elements):
                if isinstance(one.value, cst.Name) and one.value.value == name:
                    return part.value
    return None


def _one_of(value: cst.BaseExpression | None) -> list[cst.BaseExpression | None]:
    """The expressions `value` gives one of: `a` and `b` of `a if c else b`."""
    if isinstance(value, cst.IfExp):
        return [*_one_of(value.body), *_one_of(value.orelse)]
    return [value]


def _end_text(end: cst.BaseExpression) -> str:
    """The text of the end `end`, `x.P` for either way to write one."""
    port = None if isinstance(end, cst.Attribute) else _port_of(end)
    return _expr_to_code(end) if port is None else f"{_expr_to_code(port[0])}.{port[1]}"


def _of_a_name(end: str) -> bool:
    """Whether `end` is a port of the workflow, or of a node that a name holds:
    not of one the connection makes (`Src().Out`), nor of an item of a list."""
    text = plain_end_text(end)
    return own_port_name(text) is not None or not any(mark in text for mark in "([")


def _said_end(end: cst.BaseExpression) -> str:
    """The end `end` as a message says it, `"X"` for the workflow's own port."""
    own = _string_constant(end)
    return f'"{own}"' if own is not None else _end_text(end)


def _as_written(first: Join, other: Join) -> Twice:
    """Two connections into one port, the later one `other`, said as the code
    names the nodes."""
    sources = _said_end(first.source), _said_end(other.source)
    return Twice(first, other, _said_end(other.target), sources)


def plain_end_text(given: str) -> str:
    """The text of an end an edit gives as an expression: `a.Out` where it is
    `getattr(a, "Out")`, and otherwise as it is given."""
    if not given.lstrip().startswith("getattr"):
        return given
    try:
        return _end_text(cst.parse_expression(given.strip()))
    except cst.ParserSyntaxError:
        return given


#: The id of a port of a graph the sidecar draws: of a node's, and of the
#: workflow's own. The id of a node has the part of an `if` or of a `for` that
#: makes it where another part makes one of its name (`block:1.then:model`).
_NODE_PORT_ID = re.compile(
    r"n:(?:block:\d+(?:\.\w+)?:)?([^:]+):(?:(in|out):)?p:(.+)", re.S
)
_OWN_PORT_ID = re.compile(r"wf:(?:(in|out|input|output):)?(.+)", re.S)


def _read_port_id(text: str) -> tuple[str, str | None, str] | None:
    """The node, empty for the workflow's own, the side of a connection
    (`out` for the source) and the port that the id `text` says; the side is
    None where it says none. None for what is no id."""
    if (of_node := _NODE_PORT_ID.fullmatch(text)) is not None:
        return of_node[1], of_node[2], of_node[3]
    if (own := _OWN_PORT_ID.fullmatch(text)) is not None:
        # An input of the workflow is a source inside it. `wf:input:Text`
        # is the id of the node that port is drawn on.
        side = {"in": "out", "input": "out", "out": "in", "output": "in"}.get(own[1])
        return "", side, own[2]
    return None


def own_port_name(expr: str) -> str | None:
    """The name of the workflow's own port an end written `expr` is: a string
    names one, whatever it holds (`"a.b"` is the port `a.b`, never the port
    `b` of a node `a`), as in a run. None for any other expression."""
    try:
        return _string_constant(cst.parse_expression(expr.strip()))
    except cst.ParserSyntaxError:
        return None


@dataclasses.dataclass(frozen=True)
class _OwnPort:
    """An end of a `connect()` that is the workflow's own port `name`."""

    name: str


def _same_endpoint(written: cst.BaseExpression, given: str) -> bool:
    """Whether the argument `written` of a `connect(...)` is the endpoint
    the IDE names as source text: a workflow's port by its name, whatever
    the quotes of either (`"Out"`, `'Out'`), a node's port as the same
    expression but for whitespace, `getattr(a, "Out")` for `a.Out` in both."""
    written_name = _string_constant(written)
    if written_name is not None:
        try:
            return written_name == _string_constant(cst.parse_expression(given.strip()))
        except cst.ParserSyntaxError:
            return False
    return _same_tokens(_end_text(written), plain_end_text(given))


def _quoted_like(original: cst.SimpleString, value: str) -> cst.SimpleString:
    """A string literal of `value` in the quotes `original` is written in."""
    quote = original.quote
    prefix = original.prefix
    # Anything the literal would have to escape (its quote, a backslash, a
    # control character, a lone surrogate) is written by `python_literal`,
    # which escapes it: put between the quotes as it is, it would break the
    # file or change the value.
    if not writable_between(value, quote):
        return cst.SimpleString(python_literal(value))
    return cst.SimpleString(f"{prefix}{quote}{value}{quote}")


def _decorator_name(dec: cst.Decorator) -> str | None:
    """`task` for `@task`, `@task(...)`, `@wfpy.task` and `@wfpy.task(...)`."""
    target = dec.decorator
    if isinstance(target, cst.Call):
        target = target.func
    if isinstance(target, cst.Name):
        return target.value
    if isinstance(target, cst.Attribute):
        return target.attr.value
    return None


def _annotation_leaf(name: str) -> str:
    """`task` for an annotation named `task` or `wfpy.task`: the name
    `_decorator_name` reads from a decorator, however the file writes it."""
    return name.rpartition(".")[2]


_Definition = cst.ClassDef | cst.FunctionDef


class _DefinitionTransformer(cst.CSTTransformer):
    """A transformer of what a decorator is written on: the classes and the
    functions of a module alike, each given to `leave_definition`.

    A function inside a class is not given. An edit names a definition and
    no class, and two classes may each have a method of that name: the first
    one met would be edited for the other."""

    # How many classes the node being visited is inside of.
    _class_depth = 0

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        self._class_depth += 1
        return True

    def leave_ClassDef(
        self, original_node: cst.ClassDef, updated_node: cst.ClassDef
    ) -> cst.BaseStatement:
        self._class_depth -= 1
        return self.leave_definition(original_node, updated_node)

    def leave_FunctionDef(
        self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
    ) -> cst.BaseStatement:
        if self._class_depth:
            return updated_node
        return self.leave_definition(original_node, updated_node)

    def leave_definition(
        self, original_node: _Definition, updated_node: _Definition
    ) -> _Definition:
        return updated_node


class _FindDecorator(_DefinitionTransformer):
    """The decorator of one name on the definition of one name, found as
    the merge and the removal find it. Nothing is changed."""

    def __init__(self, entity: str, leaf: str) -> None:
        super().__init__()
        self.entity = entity
        self.leaf = leaf
        self.found: cst.Decorator | None = None

    def leave_definition(
        self, original_node: _Definition, updated_node: _Definition
    ) -> _Definition:
        if self.found is None and original_node.name.value == self.entity:
            self.found = next(
                (dec for dec in original_node.decorators if _decorator_name(dec) == self.leaf), None
            )
        return updated_node


#: Whether a part of a workflow's body is a call of wfpy's `connect`
#: (`RewriteEngine._connects`).
_IsConnect = Callable[[cst.CSTNode], bool]
#: Whether names of a workflow's body are names nothing in it reads
#: (`RewriteEngine._unread_names`).
_Unread = Callable[[list[str]], bool]


def _block_statements(body: Sequence[cst.BaseStatement]) -> Iterable[cst.BaseStatement]:
    """The statements of `body` and of the blocks of its compound
    statements (`if`, `try`, `with`, loops), not of the functions and
    classes it defines -- those that run: not a `__main__` guard's, nor an
    `if TYPE_CHECKING:` block's (its `else` runs)."""
    for stmt in body:
        if _is_main_guard(stmt):
            continue  # run as a script only, never when the module is imported
        yield stmt
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            continue
        blocks: list[cst.BaseSuite] = []
        for field in ("body", "orelse", "finalbody"):
            if field == "body" and _is_type_checking_guard(stmt):
                continue  # read by a type checker only, never run
            value = getattr(stmt, field, None)
            if isinstance(value, (cst.Else, cst.Finally)):
                value = value.body
            elif isinstance(value, cst.If):
                yield from _block_statements([value])
                continue
            if isinstance(value, cst.BaseSuite):
                blocks.append(value)
        for handler in getattr(stmt, "handlers", ()) or ():
            blocks.append(handler.body)
        for block in blocks:
            if isinstance(block, cst.IndentedBlock):
                yield from _block_statements(block.body)
            elif isinstance(block, cst.SimpleStatementSuite):
                yield from _block_statements([cst.SimpleStatementLine(body=block.body)])


def _top_level_origins(module: cst.Module) -> dict[str, set[str | None]]:
    """Each name the top level of `module` binds as it runs, with where each
    binding takes it from: `wfpy.connect` for `from wfpy import connect as
    link`, `wfpy` for `import wfpy as w`, None for what is no import."""
    found: dict[str, set[str | None]] = {}
    for stmt in _block_statements(module.body):
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            found.setdefault(stmt.name.value, set()).add(None)
        elif isinstance(stmt, cst.For):
            for name in _target_names(stmt.target):
                found.setdefault(name, set()).add(None)
        elif isinstance(stmt, cst.With):
            for item in stmt.items:
                for name in _target_names(item.asname.name) if item.asname is not None else ():
                    found.setdefault(name, set()).add(None)
        if not isinstance(stmt, cst.SimpleStatementLine):
            continue
        for small in stmt.body:
            if not isinstance(small, (cst.Import, cst.ImportFrom)):
                for name in bound_in(small):
                    found.setdefault(name, set()).add(None)
                continue
            if isinstance(small.names, cst.ImportStar):
                continue
            source = ""
            if isinstance(small, cst.ImportFrom):
                source = _dotted_name(small.module) if small.module is not None else ""
                source = f"{'.' * len(small.relative)}{source}."
            for alias in small.names:
                whole = source + _dotted_name(alias.name)
                if alias.asname is None and not source:
                    whole = whole.partition(".")[0]
                held = alias.asname.name if alias.asname is not None else None
                name = _dotted_name(held) if held is not None else whole.rpartition(".")[2]
                found.setdefault(name, set()).add(whole)
    for name in _declared_outer(module):
        found.setdefault(name, set()).add(None)
    return found


def _is_type_checking_guard(stmt: cst.CSTNode) -> bool:
    """`if TYPE_CHECKING:` / `if typing.TYPE_CHECKING:`, False at run time."""
    if not isinstance(stmt, cst.If):
        return False
    test = stmt.test
    return (isinstance(test, cst.Name) and test.value == "TYPE_CHECKING") or (
        isinstance(test, cst.Attribute) and test.attr.value == "TYPE_CHECKING"
    )


# What a module has bound before any line of it runs.
_MODULE_DUNDERS = frozenset(
    {"__file__", "__name__", "__doc__", "__package__", "__spec__", "__loader__", "__builtins__"}
)


def _param_names(fn: cst.FunctionDef) -> list[str]:
    """The names of `fn`'s parameters, `*args` and `**kwargs` included."""
    params = fn.params
    every = [*params.posonly_params, *params.params, *params.kwonly_params]
    for star in (params.star_arg, params.star_kwarg):
        if isinstance(star, cst.Param):
            every.append(star)
    return [param.name.value for param in every]


def _on_many_lines(stmt: cst.ImportFrom) -> bool:
    """Whether the names of `stmt` stand in brackets over more than one line,
    where each may have a comment."""
    return any(isinstance(gap, cst.ParenthesizedWhitespace) for gap in _import_gaps(stmt))


def _import_gaps(stmt: cst.ImportFrom) -> list[cst.BaseParenthesizableWhitespace]:
    """What stands between the brackets of `stmt` around its names: before the
    first, after each one's comma, and after the last; empty without brackets."""
    if stmt.lpar is None or stmt.rpar is None or isinstance(stmt.names, cst.ImportStar):
        return []
    gaps = [stmt.lpar.whitespace_after]
    for alias in stmt.names:
        gaps.append(
            alias.comma.whitespace_after
            if isinstance(alias.comma, cst.Comma)
            else stmt.rpar.whitespace_before
        )
    return gaps


def _with_imported_name(stmt: cst.ImportFrom, name: str) -> cst.ImportFrom:
    """`stmt`, whose names stand in brackets, with `name` among them: where the
    order of the others puts it, else last, laid out as they are. A comment at
    the end of a line stays with the name of that line, and one above a name
    above it."""
    assert not isinstance(stmt.names, cst.ImportStar)
    assert stmt.lpar is not None and stmt.rpar is not None
    aliases = list(stmt.names)
    gaps = _import_gaps(stmt)
    held = [str(cst.ensure_type(alias.name, cst.Name).value) for alias in aliases]
    at = len(held)
    for key in (str, str.casefold):
        if held == sorted(held, key=key):
            at = sum(key(other) <= key(name) for other in held)
            break
    gap, last = gaps[at], at == len(held)
    space = cst.SimpleWhitespace(" ")
    before: cst.BaseParenthesizableWhitespace
    after: cst.BaseParenthesizableWhitespace
    if not isinstance(gap, cst.ParenthesizedWhitespace):
        before, after = (space, gap) if last else (gap, space)
    elif not last and gap.first_line.comment is None and not gap.empty_lines and not all(
        isinstance(one, cst.ParenthesizedWhitespace) for one in gaps[:-1]
    ):
        before, after = gap, space  # Several names a line.
    else:
        inner = next(
            (one for one in gaps[:-1] if isinstance(one, cst.ParenthesizedWhitespace)), gap
        )
        before = gap.with_changes(empty_lines=[], indent=inner.indent, last_line=inner.last_line)
        after = gap.with_changes(first_line=cst.TrailingWhitespace())
    ended = isinstance(aliases[-1].comma, cst.Comma)
    aliases.insert(at, cst.ImportAlias(name=cst.Name(name)))
    gaps[at : at + 1] = [before, after]
    written = [
        alias.with_changes(
            comma=(
                alias.comma if isinstance(alias.comma, cst.Comma) else cst.Comma()
            ).with_changes(whitespace_after=gaps[index + 1])
            if ended or index < len(aliases) - 1
            else cst.MaybeSentinel.DEFAULT
        )
        for index, alias in enumerate(aliases)
    ]
    return stmt.with_changes(
        names=written,
        lpar=stmt.lpar.with_changes(whitespace_after=gaps[0]),
        rpar=stmt.rpar if ended else stmt.rpar.with_changes(whitespace_before=gaps[-1]),
    )


def _binding(
    stmts: Sequence[cst.BaseStatement], names: Iterable[str]
) -> list[tuple[cst.BaseStatement, str]]:
    """Each of `stmts` that binds one of `names`, with the name."""
    return [(stmt, name) for stmt in stmts for name in names if name in bound_in(stmt)]


def _last_filling(
    block: cst.IndentedBlock, reads: Sequence[cst.BaseExpression], connects: _IsConnect
) -> int:
    """The index below the last statement of `block` that may change what a
    name of which `reads` reads an item (`made[1].Out`) holds: 0 where none
    does. It calls a method of the name, gives the name to a function, or
    writes an item of it."""
    names: set[str] = set()
    changes = False

    class _Items(cst.CSTVisitor):
        def visit_Subscript(self, node: cst.Subscript) -> None:
            if isinstance(node.value, cst.Name):
                names.add(node.value.value)

    class _Changes(cst.CSTVisitor):
        def visit_Call(self, node: cst.Call) -> None:
            nonlocal changes
            if connects(node):
                return
            given = [arg.value for arg in node.args]
            if isinstance(node.func, cst.Attribute):
                given.append(node.func.value)
            changes = changes or any(isinstance(e, cst.Name) and e.value in names for e in given)

        def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
            nonlocal changes
            to = node.target
            if isinstance(to, cst.Subscript) and isinstance(to.value, cst.Name):
                changes = changes or to.value.value in names

    for expr in reads:
        expr.visit(_Items())
    for index in range(len(block.body) - 1, -1, -1) if names else ():
        block.body[index].visit(_Changes())
        if changes:
            return index + 1
    return 0


def _declared_outer(node: cst.CSTNode) -> set[str]:
    """The names `node` declares `global` or `nonlocal`, a function in it
    included."""
    names: set[str] = set()

    class _Declared(cst.CSTVisitor):
        def visit_NameItem(self, item: cst.NameItem) -> None:
            names.add(item.name.value)

    node.visit(_Declared())
    return names


def _is_main_guard(stmt: cst.CSTNode) -> bool:
    """`if __name__ == "__main__":`"""
    if not isinstance(stmt, cst.If) or not isinstance(stmt.test, cst.Comparison):
        return False
    test = stmt.test
    if len(test.comparisons) != 1 or not isinstance(test.comparisons[0].operator, cst.Equal):
        return False
    sides = [test.left, test.comparisons[0].comparator]
    return any(isinstance(x, cst.Name) and x.value == "__name__" for x in sides) and any(
        _string_value(x) == "__main__" for x in sides
    )


def _target_names(target: cst.BaseExpression) -> list[str]:
    if isinstance(target, cst.Name):
        return [target.value]
    if isinstance(target, (cst.Tuple, cst.List)):
        return [n for element in target.elements for n in _target_names(element.value)]
    if isinstance(target, cst.StarredElement):
        return _target_names(target.value)
    return []


#: What an expression is written as where its value is no node.
_WRITTEN_VALUES = (
    cst.BaseNumber,
    cst.BaseString,
    cst.BaseList,
    cst.BaseSet,
    cst.BaseDict,
    cst.Tuple,
    cst.GeneratorExp,
    cst.Lambda,
    cst.Comparison,
    cst.UnaryOperation,
    cst.BinaryOperation,
)


def _connect_ends(call: cst.Call) -> tuple[cst.Arg, cst.Arg] | None:
    """The source and the target a `connect(...)` call is given, by their
    places or by their names (`connect(target=b.In, source=a.Out)`); None where
    it is not given the two."""
    if len(call.args) != 2 or any(arg.star for arg in call.args):
        return None
    first, second = call.args
    names = [arg.keyword.value if arg.keyword is not None else None for arg in call.args]
    if names in ([None, None], [None, "target"], ["source", "target"]):
        return first, second
    return (second, first) if names == ["target", "source"] else None


def _say_refusal(
    node: dict[str, Any], code: str, message: str, severity: str = "error"
) -> None:
    """Say a run's refusal of a `connect()` on a node of the static export."""
    noted = node.setdefault("metadata", {})
    said = noted.setdefault("diagnostics", [])
    if not any(d.get("message") == message for d in said):
        said.append({"severity": severity, "code": code, "message": message})
    if severity != "error":
        return
    noted["isErrored"] = True
    noted.setdefault("errorMessage", message)


def _only_connects(
    stmt: cst.CSTNode, connects: _IsConnect, unread: _Unread
) -> list[cst.BaseExpression] | None:
    """What each statement of a line gives, where the line makes connections
    and nothing else (`connect(...)`, two of them in a tuple, `c =
    connect(...)` where the body reads no `c`: it is one of `unread`), else
    None."""
    if not isinstance(stmt, cst.SimpleStatementLine):
        return None

    def connecting(value: cst.CSTNode | None) -> bool:
        if isinstance(value, (cst.Tuple, cst.List)):
            return all(connecting(element.value) for element in value.elements)
        if isinstance(value, (cst.ListComp, cst.SetComp)):
            return connecting(value.elt)
        return value is not None and connects(value)

    values: list[cst.BaseExpression] = []
    for small in stmt.body:
        targets = _alone_bound(small)
        value = small.value if isinstance(small, (cst.Expr, cst.Assign, cst.AnnAssign)) else None
        if value is None or not connecting(value) or not unread(targets):
            return None
        values.append(value)
    return values


def _alone_bound(small: cst.BaseSmallStatement) -> list[str]:
    """The names an assignment binds, one with a target of any other kind (an
    item, an attribute, a tuple) as the empty name, which is nobody's."""
    if isinstance(small, cst.Assign):
        targets = [assigned.target for assigned in small.targets]
    else:
        targets = [small.target] if isinstance(small, cst.AnnAssign) else []
    return [target.value if isinstance(target, cst.Name) else "" for target in targets]


def _written_on_one_line(
    stmt: cst.BaseStatement,
) -> Iterator[tuple[cst.CSTNode, cst.SimpleStatementSuite]]:
    """What a statement holds on the line of a header (`if fast: a = A()`),
    each with the `if`, the `else` or the loop it is the body of."""
    for holder, suite in _suites(stmt):
        if isinstance(suite, cst.SimpleStatementSuite):
            yield holder, suite


#: A name that a drawing may have numbered: `x_1`, the second node of `x`.
_NUMBERED = re.compile(r"(\w+?)_([1-9][0-9]{0,8})")


def _no_title(source: str, word: str, example: str) -> RewriteError:
    """The refusal of the text of a block's first line that Python cannot read."""
    shown = source if len(source) <= 40 else f"{source[:40]}..."
    what = f"Python cannot read {shown!r} as a {word}" if source else f"The {word} is empty"
    return RewriteError(
        message=f"{what}. Write one like '{example}'.",
        diagnostic={"code": "invalid_expression", "expression": source},
    )


def _nodes_of(node: cst.CSTNode) -> Iterator[cst.CSTNode]:
    """`node` and every node in it."""
    yield node
    for child in node.children:
        yield from _nodes_of(child)


def _node_of_end(end: cst.BaseExpression) -> str:
    """The name whose port an end of a connection is, as the file writes it."""
    if isinstance(end, cst.Call) and _expr_to_code(end.func) == "getattr":
        # `getattr(a, NAME)`: a port of `a`, whichever it is.
        end = end.args[0].value if end.args else end
    return _expr_to_code(end).partition(".")[0]


def _given_in_arm(arm: cst.If | cst.Else) -> list[str]:
    """The names that an `elif`, its condition too, or an `else` gives a value."""
    given = bound_in(arm.test) if isinstance(arm, cst.If) else set()
    return sorted(given | bound_in(arm.body))


#: What makes a value that the lines below it fill.
_CONTAINERS = (cst.List, cst.Dict, cst.Set, cst.ListComp, cst.DictComp, cst.SetComp)


def _no_such_edit(block: "Block", part: "Part | None", scope: str, edit: str) -> RewriteError:
    """The refusal of an edit that the frame `scope` does not offer: most often
    one of a drawing that is older than the file."""
    message = "That cannot be done to this block now. Draw the workflow again, then try again."
    if part is None and block.kind == "if" and edit == "add-else":
        message = "This 'if' has an 'else' already. Draw the workflow again, then try again."
    elif part is not None and part.kind == "then" and edit == "delete-part":
        message = "'then' cannot be deleted: an 'if' needs it. Take the 'if' out in the file."
    return RewriteError(
        message=message,
        diagnostic={"code": "scope_edit_not_offered", "scope": scope, "edit": edit},
    )


def _names_given(stmt: cst.If | cst.For) -> list[str]:
    """The names the text of a block's first line gives a value."""
    if isinstance(stmt, cst.For):
        return _target_names(stmt.target)
    return [
        node.target.value
        for node in _nodes_of(stmt.test)
        if isinstance(node, cst.NamedExpr) and isinstance(node.target, cst.Name)
    ]


def _of_one_loop(source: Copy | None, target: Copy | None) -> RewriteError | None:
    """The refusal of a connection between two nodes that one loop made on
    two of its turns, None for any other two: no line outside the loop has
    both, and one in it is written for each turn."""
    if source is None or target is None or not source.shares_a_loop(target):
        return None
    if source.alone or target.alone or source.of_one_turn(target):
        return None
    line = source.made[-1].line
    return RewriteError(
        message=(
            f"One loop makes '{source.name}' and '{target.name}': only its own lines join them. "
            f"Change those lines in the file (line {line})."
        ),
        diagnostic={"code": "made_by_one_loop", "name": target.name, "line": line},
    )


def _last_of_its_loop(one: Copy, rest: str) -> str:
    """The sentence that says which node of a name the last is, and that it
    alone `rest`: with the values it was counted with, where the workflow may be
    given others."""
    counted = f" with {one.counted}" if one.defaults else ""
    of_loop = "the last node of the loop, " if one.below is None else ""
    said = f"Only {of_loop}'{one.last}'{counted}{',' * bool(of_loop)} {rest}"
    return said + " The turns are counted with the defaults in the file." * bool(counted)


def _on_its_own(
    edit: Body, made: Made
) -> tuple[cst.SimpleStatementLine, cst.Assign | cst.AnnAssign]:
    """The line of `made` with its statement alone, which `edit` then has: the
    others of its line (`a = A(); b = B()`) on lines of their own."""
    line = cst.ensure_type(made.at.stmt, cst.SimpleStatementLine)
    if len(line.body) == 1:
        return line, made.small
    place = next(i for i, small in enumerate(line.body) if small is made.small)
    small = made.small.with_changes(semicolon=cst.MaybeSentinel.DEFAULT)
    alone = cst.SimpleStatementLine([small], leading_lines=[] if place else line.leading_lines)
    above = _line_without(line, range(place, len(line.body)))
    below = _line_without(line.with_changes(leading_lines=[]), range(place + 1))
    rest = [one for one in (above, alone, below) if isinstance(one, cst.SimpleStatementLine)]
    edit.change({id(line): cst.FlattenSentinel(rest)})
    return alone, small


def _without_calls(
    line: cst.SimpleStatementLine, gone: Collection[cst.Call], unread: _Unread, last: bool
) -> cst.SimpleStatementLine | cst.RemovalSentinel:
    """`line` without the `connect()` calls `gone` of it: without a statement
    that was one, or that only gave its value to names nobody reads
    (`unread`); else with what the call gives, None, in its place. `last`
    says that the workflow's body ends with the line, and so needs no
    `return`."""
    taken = {id(call) for call in gone}

    def emptied(value: cst.CSTNode | None) -> bool:
        if isinstance(value, (cst.ListComp, cst.SetComp)):
            return emptied(value.elt)
        return id(value) in taken

    places: list[int] = []
    body = list(line.body)
    for place, small in enumerate(line.body):
        value = getattr(small, "value", None)
        if isinstance(value, (cst.Tuple, cst.List)) and isinstance(small, cst.Expr):
            left = [at for at, element in enumerate(value.elements) if not emptied(element.value)]
            if len(left) == 1:
                body[place] = small.with_changes(value=value.elements[left[0]].value)
                small, value = body[place], None
            elif 1 < len(left) < len(value.elements):
                kept = list(value.elements)
                for at in reversed(range(len(kept))):
                    if at not in left:
                        kept = _with_removed(kept, at)
                body[place] = small.with_changes(value=value.with_changes(elements=kept))
                small, value = body[place], None
            elif not left:
                places.append(place)
                continue
        if emptied(value) and (
            isinstance(small, cst.Expr)
            or (isinstance(small, (cst.Assign, cst.AnnAssign)) and unread(_alone_bound(small)))
            or (isinstance(small, cst.Return) and last)
        ):
            places.append(place)
        elif emptied(value) and isinstance(small, cst.Return):
            body[place] = small.with_changes(value=None, whitespace_after_return=cst.SimpleWhitespace(""))
        else:
            put = small.visit(_ReplaceNodes(dict.fromkeys(taken, cst.Name("None"))))
            assert isinstance(put, cst.BaseSmallStatement)
            body[place] = put
    return _line_without(line.with_changes(body=body), places) if places else line.with_changes(body=body)


def unknown_node_refusal(
    name: str, endpoint: str, made_by: str | None = None, lost: str | None = None
) -> tuple[str, str, dict[str, Any]]:
    """The code, message and details of a connection's refusal for its end
    `endpoint`, whose node `name` no line of the workflow can name. `made_by`
    is the call that makes the node, where the drawing shows it under a name
    wfpy gave it (`[Take() for ...]`: `take`, `take_1`); without it the name
    is nowhere, in the code or in the drawing. `lost` is the name a line gave
    the node, and another line, or the next turn of a loop, uses again."""
    message = f"unknown node: {name}"
    if lost is not None:
        message = (
            f"'{name}' has no name of its own: the code uses '{lost}' again. "
            "Give each its own name in the file, then connect it again."
        )
    elif made_by is not None:
        # `child = child()` would hide the workflow it calls.
        given = f"{name}_node" if made_by.partition("(")[0] == name else name
        message = (
            f"'{name}' has no name in the code. Name it, then connect it again. "
            f"For example, write '{given} = {made_by}'."
        )
    return "parse_error", message, {"endpoint": endpoint}


def _block_bindings(body: Sequence[cst.BaseStatement]) -> dict[str, tuple[str, cst.CSTNode]]:
    """Each name `body` binds (its compound statements' blocks included):
    what binds it -- "function", "class", "import", "assignment" -- and the
    statement."""
    names: dict[str, tuple[str, cst.CSTNode]] = {}
    for stmt in _block_statements(body):
        if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            names.setdefault(stmt.name.value, ("function" if isinstance(stmt, cst.FunctionDef) else "class", stmt))
        elif isinstance(stmt, cst.For):
            for bound in _target_names(stmt.target):
                names.setdefault(bound, ("assignment", stmt))
        elif isinstance(stmt, cst.With):
            for item in stmt.items:
                if item.asname is not None:
                    for bound in _target_names(item.asname.name):
                        names.setdefault(bound, ("assignment", stmt))
        elif isinstance(stmt, cst.SimpleStatementLine):
            for small in stmt.body:
                if isinstance(small, (cst.Import, cst.ImportFrom)) and not isinstance(small.names, cst.ImportStar):
                    for alias in small.names:
                        bound_name = alias.asname.name if alias.asname else alias.name
                        head: cst.BaseExpression = bound_name
                        if isinstance(small, cst.Import):
                            while isinstance(head, cst.Attribute):
                                head = head.value
                        if isinstance(head, cst.Name):
                            names.setdefault(head.value, ("import", stmt))
                elif isinstance(small, cst.Assign):
                    for target in small.targets:
                        for bound in _target_names(target.target):
                            names.setdefault(bound, ("assignment", stmt))
                elif isinstance(small, (cst.AnnAssign, cst.AugAssign)):
                    for bound in _target_names(small.target):
                        names.setdefault(bound, ("assignment", stmt))
    return names


def _imports_from_wfpy(stmt: cst.CSTNode, name: str) -> bool:
    """Whether `stmt` is a `from wfpy import name`, under that name."""
    if not isinstance(stmt, cst.SimpleStatementLine):
        return False
    for small in stmt.body:
        if (
            isinstance(small, cst.ImportFrom)
            and not small.relative
            and small.module is not None
            and _dotted_name(small.module) == "wfpy"
            and not isinstance(small.names, cst.ImportStar)
        ):
            for alias in small.names:
                bound = alias.asname.name if alias.asname else alias.name
                if (
                    isinstance(alias.name, cst.Name)
                    and alias.name.value == name
                    and isinstance(bound, cst.Name)
                    and bound.value == name
                ):
                    return True
    return False


def _imports_wfpy_as(stmt: cst.CSTNode, name: str) -> bool:
    """Whether `stmt` is an `import wfpy` that binds the module to `name`:
    `import wfpy` (and `import wfpy.core`, which binds `wfpy` too) for
    `wfpy`, `import wfpy as wf` for `wf`."""
    if not isinstance(stmt, cst.SimpleStatementLine):
        return False
    for small in stmt.body:
        if not isinstance(small, cst.Import):
            continue
        for alias in small.names:
            if alias.asname is None:
                if _dotted_name(alias.name).split(".")[0] == "wfpy" == name:
                    return True
            elif (
                _dotted_name(alias.name) == "wfpy"
                and isinstance(alias.asname.name, cst.Name)
                and alias.asname.name.value == name
            ):
                return True
    return False


_EXTERNAL_EXPORTS: dict[str, frozenset[str] | None] = {}


def _external_exports(module: str) -> frozenset[str] | None:
    """The names `from module import *` binds, for a module outside the
    project: from the module itself when it is already imported (wfpy), else
    read from its source without running it -- its `__all__`, or its public
    top-level names. None when it cannot be read."""
    if module in _EXTERNAL_EXPORTS:
        return _EXTERNAL_EXPORTS[module]
    found: frozenset[str] | None = None
    loaded = sys.modules.get(module)
    if loaded is not None:
        names = getattr(loaded, "__all__", None)
        found = frozenset(str(n) for n in names) if names is not None else frozenset(
            n for n in vars(loaded) if not n.startswith("_")
        )
    else:
        source = _external_module_source(module)
        if source is not None:
            found = _static_exports(source)
    _EXTERNAL_EXPORTS[module] = found
    return found


def _external_module_source(module: str) -> Path | None:
    """The `.py` file of an installed module, found the way the import
    system finds it, without importing it or its packages."""
    import importlib.machinery

    parts = [part for part in module.split(".") if part]
    if not parts:
        return None
    search: list[str] | None = None
    for position, part in enumerate(parts):
        spec = importlib.machinery.PathFinder.find_spec(part, search)
        if spec is None:
            return None
        if position == len(parts) - 1:
            origin = spec.origin
            return Path(origin) if origin and origin.endswith(".py") else None
        locations = spec.submodule_search_locations
        if not locations:
            return None
        search = list(locations)
    return None


def _static_exports(source: Path) -> frozenset[str] | None:
    try:
        tree = cst.parse_module(_read_source(source).text)
    except (OSError, UnreadableSource, cst.ParserSyntaxError):
        return None
    for stmt in _block_statements(tree.body):
        if isinstance(stmt, cst.SimpleStatementLine):
            for small in stmt.body:
                if (
                    isinstance(small, cst.Assign)
                    and any(isinstance(t.target, cst.Name) and t.target.value == "__all__" for t in small.targets)
                    and isinstance(small.value, (cst.List, cst.Tuple))
                ):
                    values = [_string_value(element.value) for element in small.value.elements]
                    if all(value is not None for value in values):
                        return frozenset(str(value) for value in values)
                    return None
    if any(
        isinstance(small, cst.ImportFrom) and isinstance(small.names, cst.ImportStar)
        for stmt in _block_statements(tree.body)
        if isinstance(stmt, cst.SimpleStatementLine)
        for small in stmt.body
    ):
        return None  # its own star import is not followed
    return frozenset(name for name in _block_bindings(tree.body) if not name.startswith("_"))


def _named_strings(
    root: cst.CSTNode, name: str, connects: _IsConnect | None = None
) -> list[cst.SimpleString]:
    """Each string `"name"` under `root` that may be a port's name: every
    one but a string standing as a statement of its own (a docstring) and
    a keyword argument's value (`File(path="path")`, `direction="out"`) --
    with `connects`, a `connect(...)`'s keyword values still count. Whatever else a string is used for (a loop's items, a variable,
    a key) it may reach a port's name some way an edit cannot follow."""
    found: list[cst.SimpleString] = []
    skipped: set[int] = set()

    class _Find(cst.CSTVisitor):
        def visit_Expr(self, node: cst.Expr) -> None:
            if isinstance(node.value, cst.SimpleString):
                skipped.add(id(node.value))

        def visit_Call(self, node: cst.Call) -> None:
            if connects is not None and connects(node):
                return
            for arg in node.args:
                if arg.keyword is not None and isinstance(arg.value, cst.SimpleString):
                    skipped.add(id(arg.value))

        def visit_SimpleString(self, node: cst.SimpleString) -> None:
            if id(node) not in skipped and _string_value(node) == name:
                found.append(node)

    root.visit(_Find())
    return found


class _ReplaceNode(cst.CSTTransformer):
    """Puts `replacement` where `target` (that very node) is. Every other node
    but those around it stays the node it was, so that its line can be asked
    of the edited module (`_line_of`)."""

    def __init__(self, target: cst.CSTNode, replacement: cst.CSTNode) -> None:
        super().__init__()
        self._target = target
        self._replacement = replacement
        self.done = False

    def on_visit(self, node: cst.CSTNode) -> bool:
        return not self.done

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        if original_node is self._target:
            self.done = True
            return self._replacement
        # Nothing was changed yet, so nothing in this node was.
        return updated_node if self.done else original_node


class _ReplaceNodes(cst.CSTTransformer):
    """Puts each replacement where its node (that very node, by `id`) is,
    in one pass: nodes of the module the transformer is run on."""

    def __init__(self, replacements: dict[int, cst.CSTNode]) -> None:
        super().__init__()
        self._replacements = replacements
        self.done = 0

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        replacement = self._replacements.get(id(original_node))
        if replacement is not None:
            self.done += 1
            return replacement
        return updated_node


def _string_leaves(node: cst.BaseExpression | None) -> list[cst.SimpleString]:
    """The strings a string literal is written as: the one, or each of those
    written side by side (``"a" "b"``). None of them for an f-string, a
    name, a call: what it gives is not read here."""
    if isinstance(node, cst.SimpleString):
        return [node] if _string_value(node) is not None else []
    if isinstance(node, cst.ConcatenatedString):
        left, right = _string_leaves(node.left), _string_leaves(node.right)
        return [*left, *right] if left and right else []
    return []


def _placeholders_renamed(
    string: cst.SimpleString, kinds: tuple[str, ...], old: str, new: str
) -> cst.SimpleString | None:
    """`string` with each placeholder of a port `old` (``{in.old}`` for an
    input, ``{out.old}`` for an output: `kinds`), as the runtime reads them
    (`_step_external_runtime._PLACEHOLDER_RE`), naming `new`. None when it
    names no such placeholder, or when its text does not write one as the
    placeholder itself (an escape), which is left as it is."""
    return _with_words(string, {f"{{{k}.{old}}}": f"{{{k}.{new}}}" for k in kinds})


def _with_words(string: cst.SimpleString, words: dict[str, str]) -> cst.SimpleString | None:
    """`string` with each text of `words` in it replaced by the one it is
    given. None when it has none of them, or when the file does not write one
    as it reads (an escape), which is left as it is."""
    value = _string_value(string)
    if value is None:
        return None
    wanted, raw = value, string.value
    for word, new in words.items():
        wanted, raw = wanted.replace(word, new), raw.replace(word, new)
    if wanted == value:
        return None
    renamed = string.with_changes(value=raw)
    return renamed if _string_value(renamed) == wanted else None


@dataclasses.dataclass
class _PortTexts:
    """What the decorator of a class says of a port (`_texts_naming`), each
    with the part of the decorator it is in, as a person is told it."""

    #: The strings of a tool's command, and of the ``args`` of what checks an
    #: agent's outputs, that name the port, each with what names it there.
    written: list[tuple[str, cst.BaseExpression, str]] = dataclasses.field(default_factory=list)
    #: The entries that name it, each with the display it is in: of an agent's
    #: ``mock_outputs``, of the ``ports`` of what checks its outputs, and of
    #: the ``inputs`` of a viewer or a design.
    entries: list[tuple[str, _Entries, _Entry, str]] = dataclasses.field(default_factory=list)
    #: Where a part the file computes names it, or may.
    places: list[tuple[str, Place]] = dataclasses.field(default_factory=list)


class _DecoratorWords(NamedTuple):
    """The words that name a port in the text of its class's decorators, by
    where a run reads them (`RewriteEngine._decorator_words`)."""

    #: In the ``cmd`` and ``args`` of a tool.
    command: PortWords
    #: In the ``args`` of a check of an agent's ``output_validators``.
    check: PortWords
    #: In an agent's ``mock_outputs`` and the ``ports`` of what checks its
    #: outputs. None for a rename, which is refused at each string that is
    #: the port's word (`RewriteEngine._refuse_strings_naming`).
    said: PortWords | None
    #: In the ``inputs`` of a viewer or of a ``@streamblocks`` design.
    shown: PortWords


def _entry_word(entry: _Entry) -> cst.BaseExpression:
    """What an entry of a display says: the key of a dict's, an item."""
    return entry.key if isinstance(entry, cst.DictElement) else entry.value


def _word_left(
    what: str, holder: str, port: str, word: str | None, where: str, whose: str
) -> str:
    """What a deletion says of a place in the decorator of class `holder`,
    said as `where`, that still names port `port` by `word`, or that may (no
    `word`). `whose`: the class the port was deleted from, where `holder` is
    not known to have had it as its own."""
    uses = {"the command": "The command", "a check": "A check"}.get(what)
    if word is None:
        cure = "wfpy cannot read that part: look there, and take the port out if it is named."
        if uses is not None:
            return f"{uses} of '{holder}' may still use the port '{port}', {where}. {cure}"
        return f"'{holder}' may still name '{port}' in {what}, {where}. {cure}"
    if uses is not None:
        given = "the tool" if what == "the command" else "the check"
        cure = f"Change it: a run gives {given} that text in place of a file."
        told = f"{uses} of '{holder}' still uses {word}, {where}."
    else:
        cure = "Take it out: that port is gone."
        if what in ("mock_outputs", "output_validators", "lsp_servers"):
            cure = f"Take it out: the agent has no output '{word}'."
        told = f"'{holder}' still names '{word}' in {what}, {where}."
    return f"{told} {f'Change it if that is the port of {whose!r}.' if whose else cure}"


def _line_without(
    line: cst.SimpleStatementLine, gone: Collection[int]
) -> cst.SimpleStatementLine | cst.RemovalSentinel:
    """`line` without its statements at the places `gone`: the others stay,
    and the comments of the line with them; no line where none is left."""
    kept = [small for place, small in enumerate(line.body) if place not in gone]
    if not kept:
        return cst.RemovalSentinel.REMOVE
    # The `;` that stood before the end of the line has nothing to part.
    kept[-1] = kept[-1].with_changes(semicolon=line.body[-1].semicolon)
    return line.with_changes(body=kept)


class _WorkflowBodyTransformer(cst.CSTTransformer):
    """A transformer run on one workflow def: it edits that def's own body
    and never a function or class defined inside it (a helper's locals are
    not the workflow's nodes)."""

    def __init__(self, root: cst.FunctionDef) -> None:
        super().__init__()
        self._root = root

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        return node is self._root

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        return False


def _source_revision(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


#: What a person is told of an edit made on a drawing of an older text: the
#: ids of its blocks may be other blocks' by now.
CHANGED_SINCE_DRAWN = (
    "The file has changed since this diagram was drawn. Wait for the new drawing, then try again."
)


def _changed_meanwhile(file: str, then: str = "") -> str:
    """The same of another file an edit writes, which it read a moment ago."""
    return f"'{Path(file).name}' was changed by something else during this edit.{then}"


def _parse_port_value(
    value: cst.BaseExpression, attr: str, *, names: ResourceNames | None
) -> dict[str, str] | None:
    """Extract `{direction, type}` from a `Port[<type>](direction="…")` expression
    assigned to `attr`, its type read by the names the file gives the
    resource types (`resource_names`): every caller passes them, so a
    file's `File` is read alike whoever asks.

    A port that states no direction, or a string that is none, has the side
    its name gives, as the runtime takes it (`core._infer_direction`) and as
    it is drawn: `Out = Port[T]()` is an output. One declared `inout` is on
    both, and so, since it is not read here, is one whose direction is
    written but is no string (`direction=OUT`): no connection is refused for
    it."""
    call = value if isinstance(value, cst.Call) else None
    subscript = call.func if call and isinstance(call.func, cst.Subscript) else (
        value if isinstance(value, cst.Subscript) else None
    )
    if subscript is None:
        return None
    port_type = ""
    if subscript.slice:
        sl = subscript.slice[0].slice
        if isinstance(sl, cst.Index):
            # The type as the runtime gives it (`type_text`): the connection
            # check compares two ports' types as text, quotes and all.
            port_type = type_text(cst.Module([]).code_for_node(sl.value).strip(), names)
    name, direction = attr, ""
    if call is not None:
        for position, arg in enumerate(call.args):
            written = _string_value(arg.value)
            if arg.keyword is None:
                if position == 0 and written:
                    name = written
            elif arg.keyword.value == "name" and written:
                name = written
            elif arg.keyword.value == "direction":
                if written is None:
                    return {"direction": "inout", "type": port_type}
                direction = written
    if direction != "inout":
        direction = port_side(name, direction)
    return {"direction": direction, "type": port_type}


def _names_bound(node: cst.CSTNode) -> list[str]:
    """The names a small statement binds, or unbinds (`del`, `global`):
    its targets at any depth of a tuple, each `:=`, an import's names."""
    names: list[str] = []

    def targets(target: cst.BaseExpression) -> None:
        if isinstance(target, cst.Name):
            names.append(target.value)
        elif isinstance(target, (cst.Tuple, cst.List)):
            for element in target.elements:
                targets(element.value)
        elif isinstance(target, cst.StarredElement):
            targets(target.value)

    if isinstance(node, cst.Assign):
        for assigned in node.targets:
            targets(assigned.target)
    elif isinstance(node, (cst.AnnAssign, cst.AugAssign)):
        targets(node.target)
    elif isinstance(node, cst.Del):
        targets(node.target)
    elif isinstance(node, (cst.Global, cst.Nonlocal)):
        names += [item.name.value for item in node.names]
    elif isinstance(node, (cst.Import, cst.ImportFrom)) and not isinstance(
        node.names, cst.ImportStar
    ):
        for alias in node.names:
            if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
                names.append(alias.asname.name.value)
            else:
                names.append(_expr_to_code(alias.name).split(".")[0])

    return [*names, *_names_bound_inside(node)]


def _names_bound_inside(node: cst.CSTNode) -> list[str]:
    """The names each `:=` of a statement binds."""
    names: list[str] = []

    class _Walrus(cst.CSTVisitor):
        def visit_NamedExpr(self, expr: cst.NamedExpr) -> None:
            if isinstance(expr.target, cst.Name):
                names.append(expr.target.value)

    node.visit(_Walrus())
    return names


#: An end of a `connect()` as the static reading holds it: a port of a node
#: (its key, the port, the name the workflow's body has for the node), one of
#: the workflow's own, or its text, where its node is none known here; "" for
#: an end that is on no node.
_StaticEnd = str | tuple[int, str, str] | _OwnPort

_Fact = TypeVar("_Fact")

#: The helpers' calls a drawing reads for one workflow's body, those in the
#: helpers counted: a helper that calls the next twice, ten deep, makes 1,024
#: calls of the last. A call past them is said, not read.
MOST_HELPER_CALLS = 1000


@dataclasses.dataclass(frozen=True)
class _Held:
    """What an expression of a body holds as the static reading knows it: a
    node (`key`, and the name `said` the workflow's body has for it), a port
    (`end`), several of these (`items`), what a call known to make no node
    returns (`no_node`, that call), a name the body binds to what is not known
    here (`unknown`), what a helper gives that only a run says (`lost`), an
    object with these by name (`parts`), one thing or another by the parts of
    the body's `if`s and `for`s that a run builds (`either`), or nothing
    known."""

    key: int | None = None
    said: str = ""
    end: _StaticEnd | None = None
    items: tuple[_Held, ...] = ()
    no_node: str = ""
    unknown: str = ""
    lost: bool = False
    parts: _Parts | None = None
    either: tuple[Case, ...] = ()


#: What a name holds that was given nothing, or that a `del` took away: a way
#: of its own among those of a name.
_NOTHING = _Held(no_node="del")


def _ends_of(held: _Held, port: str | None) -> _Held:
    """The ends that `x.port` may be, or `x` itself with no `port`, where the
    name `x` holds one thing or another: a case of each port (`end`) and of
    what only a run says (`lost`). What is known to have no port makes no
    connection."""
    cases: list[Case] = []
    for case in held.either:
        of: _Held = case.held
        if of.no_node:
            continue
        end = _Held(lost=True)
        if port is None and of.end is not None:
            end = _Held(end=of.end)
        elif port is not None and of.key is not None:
            end = _Held(end=(of.key, port, of.said))
        cases.append(Case(case.when, end))
    return _Held(either=tuple(cases))


class _Parts:
    """What an object of a body holds by name: the body's own names
    (`locals()`, `dict(a=a)`), or the attributes of a `SimpleNamespace`.
    `changed` once anything but a reading of a part may have been done to it:
    what it holds then is not known, by whichever name."""

    def __init__(self, held: dict[str, _Held], *, mapping: bool) -> None:
        self.held = held
        self.mapping = mapping
        self.changed = False

    def _reads(self, part: cst.CSTNode) -> bool:
        """Whether an expression on a name of the object reads a part of it."""
        if isinstance(part, cst.Attribute):
            return not self.mapping and part.attr.value in self.held
        if isinstance(part, cst.Subscript) and len(part.slice) == 1 and self.mapping:
            index = part.slice[0].slice
            return isinstance(index, cst.Index) and _string_constant(index.value) in self.held
        return False

    def kept_by(self, name: str, fn: cst.FunctionDef | None) -> None:
        """`name`, of the function `fn`, holds the object: where that function
        does more with the name than read a part, give it whole to a call or
        return it, or uses it in a function in it, the object is changed."""
        reads = self._reads
        # The names of the object's readings, and of what is written to it.
        read: set[int] = set()
        written: set[int] = set()

        class _Uses(cst.CSTVisitor):
            def visit_Attribute(self, part: cst.Attribute) -> None:
                if reads(part):
                    read.add(id(part.value))

            def visit_Subscript(self, part: cst.Subscript) -> None:
                if reads(part):
                    read.add(id(part.value))

            def visit_Arg(self, arg: cst.Arg) -> None:
                read.add(id(arg.value))

            def visit_Param(self, param: cst.Param) -> None:
                read.add(id(param.name))

            def visit_Return(self, ended: cst.Return) -> None:
                read.add(id(ended.value))

            def visit_AssignTarget(self, assigned: cst.AssignTarget) -> None:
                self.write(assigned.target)

            def visit_AnnAssign(self, assigned: cst.AnnAssign) -> None:
                self.write(assigned.target)

            def visit_AugAssign(self, assigned: cst.AugAssign) -> None:
                self.write(assigned.target)

            def visit_Del(self, deleted: cst.Del) -> None:
                self.write(deleted.target)

            def visit_For(self, stmt: cst.For) -> None:
                self.write(stmt.target)

            def visit_AsName(self, bound: cst.AsName) -> None:
                self.write(bound.name)

            def write(self, target: cst.CSTNode) -> None:
                # The name itself is bound to something else, not changed.
                read.add(id(target))
                if isinstance(target, (cst.Attribute, cst.Subscript)):
                    written.add(id(target.value))
                elif isinstance(target, (cst.Tuple, cst.List)):
                    for element in target.elements:
                        self.write(element.value)

        if fn is None:
            self.changed = True
            return
        fn.visit(_Uses())
        inner = {
            id(found)
            for part in m.findall(fn.body, m.FunctionDef() | m.Lambda())
            for found in m.findall(part, m.Name(name))
        }
        if any(
            id(found) not in read or id(found) in written or id(found) in inner
            for found in m.findall(fn, m.Name(name))
        ):
            self.changed = True


class _Callee(NamedTuple):
    """The name a `connect()` at `line` is called by, and a line of the
    function that binds it: another than the call's own where a helper calls
    a parameter that is given it."""

    text: str
    line: int
    bound_at: int


def _of_a_helper(held: _Held, *, here: bool) -> _Held:
    """What a helper gives its call, or takes from it: a value this reading
    does not know may be a node, and what makes one is a name of its own file
    (`here`, the file is the same)."""
    if held.items:
        return _Held(items=tuple(_of_a_helper(item, here=here) for item in held.items))
    if held.either:
        return _Held(
            either=tuple(Case(c.when, _of_a_helper(c.held, here=here)) for c in held.either)
        )
    if held == _Held() or (held.no_node and not here and held != _NOTHING):
        return _Held(lost=True)
    return held


#: The statements that end the lines they are among.
_LEAVES = (cst.Return, cst.Raise, cst.Break, cst.Continue)

#: The tables of a `_Flow` that say what the names of a workflow's body hold.
_TABLES = ("env", "ends", "no_node", "maybe", "parts", "either", "functions", "connects", "callers",
           "lost", "other")  # fmt: skip


def _value_in(names: Mapping[str, Any], name: str) -> _Held | None:
    """What `name` of a workflow's body holds by the tables `names` of a
    state; None for nothing that a connection may be made from."""
    if name in names["either"]:
        return _Held(either=names["either"][name])
    if name in names["env"]:
        return _Held(key=names["env"][name], said=name)
    if name in names["ends"]:
        return _Held(end=names["ends"][name])
    if name in names["no_node"]:
        return _Held(no_node=names["no_node"][name])
    if name in names["parts"] and not names["parts"][name].changed:
        return _Held(parts=names["parts"][name])
    if name in names["lost"] or name in names["parts"]:
        return _Held(lost=True)
    return _Held(unknown=name) if name in names["other"] else None


def _nodes_in(names: Mapping[str, Any], name: str) -> set[int]:
    """The nodes that `name` may hold by the tables `names` of a state."""
    value = _value_in(names, name) or _NOTHING
    held: list[_Held] = [value, *(case.held for case in value.either)]
    return {one.key for one in held if one.key is not None}


class _Flow:
    """The names of a workflow's body as the static reading goes through it,
    statement after statement: the node each name holds there (by the node's
    key, until the nodes are named), every name that has held each node, and
    the loops whose target the reading followed. A helper's body has a flow
    of its own, for each call of it: its parameters hold what this call gives
    them, and no name of its caller is one of its own."""

    def __init__(self, parent: _Flow | None = None) -> None:
        self.env: dict[str, int] = {}
        self.ever: dict[int, set[str]] = {}
        self.parent = parent
        self._count: list[int] = parent._count if parent is not None else [0]
        self.followed_loops: set[int] = parent.followed_loops if parent is not None else set()
        # Every node of the reading by its key, and the warnings of the blocks
        # it does not read (`_unread_blocks`): one of each for the workflow.
        self.made: dict[int, dict[str, Any]] = parent.made if parent is not None else {}
        self.unread: list[dict[str, Any]] = parent.unread if parent is not None else []
        # The names bound to a call known to make no node (`n = len(x)`): an
        # end of a connection through one is no node's. With the call.
        self.no_node: dict[str, str] = {}
        # The names that hold what a helper gave and only a run says, and of
        # the workflow's own, the nodes each may hold and the call.
        self.lost: set[str] = set()
        self.maybe: dict[str, tuple[set[int], str]] = {}
        # Of a body with an `if` or a `for` (`_body_ways`): the names that hold
        # one thing or another by the parts a run builds, and those given a
        # value this reading does not know, which may be a node or a port.
        self.ways: Ways = parent.ways if parent is not None else Ways()
        self.either: dict[str, tuple[Case, ...]] = {}
        self.other: set[str] = set()
        # The names that hold an object known by its parts, and the function
        # whose names these are.
        self.parts: dict[str, _Parts] = {}
        self.fn: cst.FunctionDef | None = None
        # Of a helper's names, what its caller gives them: a port given whole
        # (`wire(a.Out, "In")`), and the name the workflow's body has for the
        # node, or for what is no node known here.
        self.ends: dict[str, _StaticEnd] = {}
        self.said: dict[str, str] = {}
        self.unknown: dict[str, str] = {}
        # The names that hold a function of the module (`join = wire`, a
        # parameter given one), with its name there.
        self.functions: dict[str, str] = {}
        # Of a helper's names, those that hold wfpy's `connect` by what its
        # caller gives them, with the name it has there.
        self.connects: dict[str, _Callee] = {}
        # The text of what a call gives each parameter (`_resolve_expr_code`).
        self.bindings: dict[str, str] = {}
        # Where the workflow's body was when a helper's node was made: the
        # helper's call (the run reads the body's frame, `_node_names`), and
        # what it calls.
        self.call_site: tuple[int, int | None] | None = parent.call_site if parent else None
        self.called: str = parent.called if parent is not None else ""
        # The lines of the helper that every call of it comes to, and whether
        # every run that comes to the body's call makes this one too.
        self.reach: range = range(0)
        self.sure = True
        # The names the body says are the module's (`global a`).
        self.shared: set[str] = parent.shared if parent is not None else set()
        # The names a body binds itself to what it may call (a `lambda`, a
        # helper it imports), with what a call of each, or of what is behind
        # its dot, writes of the graph.
        self.callers: dict[str, Callable[[str], list[str]]] = {}
        # A method's first parameter: the class of what it is called on, by
        # its name in this file, and whether it holds that class itself.
        self.owners: dict[str, tuple[str, bool]] = {}
        # What is read of each part of a helper, for its next call (`fact`),
        # the helpers' calls read so far, and what is said of those not read.
        self.facts: dict[tuple[str, int], tuple[cst.CSTNode, Any]] = (
            parent.facts if parent is not None else {}
        )
        self.helped: list[int] = parent.helped if parent is not None else [0]
        self.not_read: dict[tuple[int, str], _CallNotRead] = (
            parent.not_read if parent is not None else {}
        )
        self.root: _Flow = parent.root if parent is not None else self
        # The file that is drawn; a helper's may be another.
        self.file: str = parent.file if parent is not None else ""

    def fact(self, read: Callable[[Any], _Fact], node: cst.CSTNode) -> _Fact:
        """What `read` says of `node`, a part of a body: asked once, however
        often the body is read."""
        key = (read.__name__, id(node))
        if key not in self.facts:
            # With the node: its number is another's once it is gone.
            self.facts[key] = (node, read(node))
        return cast(_Fact, self.facts[key][1])

    def new_key(self) -> int:
        self._count[0] += 1
        return self._count[0]

    def helper(self, call_site: tuple[int, int | None] | None, called: str) -> _Flow:
        flow = _Flow(self)
        if self.parent is None:
            flow.call_site, flow.called = call_site, called
        return flow

    def lines_to(self, line: int) -> list[int]:
        """`line` and, in a helper's body, that of the workflow's call of it."""
        return [line, *([self.call_site[0]] if self.call_site is not None else [])]

    def bind(self, name: str, key: int) -> None:
        self.unbind(name)
        self.env[name] = key
        self.ever.setdefault(key, set()).add(name)

    def unbind(self, name: str) -> None:
        for held in (self.env, self.ends, self.said, self.unknown, self.bindings, self.no_node):
            held.pop(name, None)
        self.parts.pop(name, None)
        self.maybe.pop(name, None)
        self.either.pop(name, None)
        self.lost.discard(name)
        self.other.discard(name)
        self.uncall(name)

    def uncall(self, name: str) -> None:
        """What a call of `name` runs is not known from here on."""
        self.functions.pop(name, None)
        for called in (name, f"{name}.connect"):
            self.connects.pop(called, None)
        self.callers.pop(name, None)
        self.owners.pop(name, None)

    def lookup(self, name: str) -> int | None:
        if name in self.env or self.parent is None:
            return self.env.get(name)
        # A name of the module that the workflow's body gives a node.
        return self.parent.lookup(name) if name in self.shared else None

    def nodes_of(self, name: str) -> list[int]:
        """The node that `name` holds here, or each that it may."""
        key = self.lookup(name)
        if key is not None:
            return [key]
        cases: list[_Held] = [case.held for case in self.held(name).either]
        return [held.key for held in cases if held.key is not None]

    def said_by_the_body(self, name: str) -> str:
        """The name the workflow's body has for the node that `name` holds."""
        return name if self.parent is None else self.said.get(name, "")

    def held(self, name: str) -> _Held:
        """What `name` holds here, to give it to a helper or to another name."""
        key = self.lookup(name)
        if key is not None:
            return _Held(key=key, said=self.said_by_the_body(name))
        if name in self.either:
            here = self.ways.when
            cases = tuple(c for c in self.either[name] if both(c.when, here) is not None)
            any_held = any(case.held != _NOTHING for case in cases)
            return _Held(either=cases) if any_held else _Held(no_node=name)
        if name in self.no_node:
            return _Held(no_node=self.no_node[name])
        if name in self.ends:
            return _Held(end=self.ends[name])
        if name in self.parts:
            parts = self.parts[name]
            return _Held(lost=True) if parts.changed else _Held(parts=parts)
        if name in self.lost:
            return _Held(lost=True)
        return _Held(unknown=name if self.parent is None else self.unknown.get(name, ""))

    def give(self, name: str, value: _Held) -> None:
        """A helper's parameter `name` holds `value`."""
        if value.key is not None:
            self.bind(name, value.key)
            self.said[name] = value.said
        elif value.no_node:
            self.no_node[name] = value.no_node
        elif value.end is not None:
            self.ends[name] = value.end
        elif value.unknown:
            self.unknown[name] = value.unknown
        elif value.lost:
            self.lost.add(name)
        elif value.parts is not None:
            self.keep(name, value.parts)
        elif value.either:
            self.either[name] = value.either

    def keep(self, name: str, parts: _Parts) -> None:
        parts.kept_by(name, self.fn)
        self.parts[name] = parts

    def state(self) -> State:
        """What the names of the workflow's body hold here."""
        names = {table: copy.copy(getattr(self, table)) for table in _TABLES}
        return State(self.ways.when, frozenset(self.ways.made), names)

    def leave(self, by: cst.CSTNode) -> None:
        """The workflow's body goes on elsewhere from the statement `by`; after
        a `raise`, nowhere."""
        loop = self.ways.loops[-1] if self.ways.loops else Loop(0)
        self.ways.left = self.ways.left or self.ways.depth > 0
        if isinstance(by, cst.Return):
            self.ways.returned.append(self.state())
        elif isinstance(by, cst.Break):
            loop.breaks.append(self.state())
        elif isinstance(by, cst.Continue):
            loop.continues.append(self.state())

    def go_on(self, *states: State) -> None:
        """Go on from where the ways that end in `states` meet: a name that they
        do not all give the same holds one thing or another."""
        first = states[0]
        self.ways.when = either([state.when for state in states])
        self.ways.made = set().union(*(state.made for state in states))
        for table, names in first.names.items():
            setattr(self, table, copy.copy(names))
        differ: dict[str, None] = {}
        for table, names in first.names.items():
            for other in (state.names[table] for state in states[1:]):
                if other == names:
                    continue
                differ |= dict.fromkeys(
                    name
                    for name in (*names, *other)
                    if (name in names) != (name in other)
                    or (isinstance(names, dict) and names[name] != other[name])
                )
        for name in sorted(differ):
            self.unbind(name)
            cases: list[Case] = []
            for state in states:
                value = _value_in(state.names, name) or _NOTHING
                for case in value.either or (Case({}, value),):
                    if (at := both(state.when, case.when)) is not None:
                        cases.append(Case(at, case.held))
            # The ways it holds nothing on are kept apart: `either` may say
            # more of them than there are.
            nothing = fewer([case.when for case in cases if case.held == _NOTHING])
            cases = [case for case in cases if case.held != _NOTHING]
            said: list[Case] = []
            for case in cases:
                alike = [other for other in cases if other.held == case.held]
                if alike[0] is case:
                    said.append(Case(either([other.when for other in alike]), case.held))
            if all(case.held.unknown for case in said):
                self.other.update([name] if said else [])
            elif len(said) == 1 and not nothing:
                self.give(name, said[0].held)
            else:
                self.either[name] = (*said, *(Case(when, _NOTHING) for when in nothing))
            maybe = [state.names["maybe"][name] for state in states if name in state.names["maybe"]]
            self.maybe.update({name: found for found in maybe[:1]})

    def given_away(self, node: cst.CSTNode) -> None:
        """What is given an object whole, in a call that is not read, may
        change it."""
        for arg in m.findall(node, m.Arg(value=m.Name(), star="")):
            parts = self.parts.get(cst.ensure_type(cst.ensure_type(arg, cst.Arg).value, cst.Name).value)
            if parts is not None:
                parts.changed = True

    def _forget(self, shared: set[str]) -> None:
        flow: _Flow | None = self
        while flow is not None:
            for name in shared if flow.parent is None else ():
                flow.unbind(name)
                flow.lost.add(name)
            flow = flow.parent
        self.shared.difference_update(shared)

    def rebinds(self, simple: cst.CSTNode) -> None:
        """A statement's names bound again: to the node another name holds
        (`q = p`, `a, b = p, q`, `q: Up = p`), or to none known here. Asked
        once the calls of the statement are read, whose arguments are what
        the names held above it (`a = wire(a, b)`); a `:=` binds its name as
        it is read."""
        held: list[tuple[str, int, str]] = []
        ends: dict[str, _StaticEnd] = {}
        cases: dict[str, tuple[Case, ...]] = {}
        if isinstance(simple, cst.Global):
            names = {item.name.value for item in simple.names}
            if self.parent is None:
                self.shared.update(names)
            else:
                # A helper that binds a name of the module: what it holds
                # from here on is not followed.
                self._forget(names & self.shared)

        def pairs(target: cst.BaseExpression, value: cst.BaseExpression) -> None:
            if isinstance(target, cst.Name) and isinstance(value, cst.Name):
                key = self.lookup(value.value)
                if key is not None:
                    held.append((target.value, key, self.said.get(value.value, "")))
                elif value.value in self.ends:
                    ends[target.value] = self.ends[value.value]
                elif value.value in self.either:
                    cases[target.value] = self.either[value.value]
            elif isinstance(target, (cst.Tuple, cst.List)) and isinstance(
                value, (cst.Tuple, cst.List)
            ):
                if len(target.elements) == len(value.elements) and all(
                    isinstance(e, cst.Element) for e in (*target.elements, *value.elements)
                ):
                    for name, item in zip(target.elements, value.elements):
                        pairs(name.value, item.value)

        if isinstance(simple, cst.Assign):
            for assigned in simple.targets:
                pairs(assigned.target, simple.value)
        elif isinstance(simple, cst.AnnAssign) and simple.value is not None:
            pairs(simple.target, simple.value)
        inside = self.fact(_names_bound_inside, simple)
        for name in self.fact(_names_bound, simple)[: -len(inside) or None]:
            self.unbind(name)
            if self.parent is None and not self.fact(_gives_no_port, simple):
                self.other.add(name)
        for name, key, said in held:
            self.bind(name, key)
            if self.parent is not None:
                self.said[name] = said
        self.ends.update(ends)
        self.either.update(cases)


def _gives_no_port(simple: cst.CSTNode) -> bool:
    """Whether what a statement gives its names is no node and no port by its
    form (`x = None`, `n = 3`, `found = []`), or it takes them away (`del`)."""
    if not isinstance(simple, (cst.Assign, cst.AnnAssign)):
        return isinstance(simple, (cst.Del, cst.Global, cst.Nonlocal))
    value = simple.value
    return isinstance(
        value, (cst.BaseNumber, cst.BaseString, cst.Comparison, cst.BaseDict, cst.BaseList)
    ) or (isinstance(value, cst.Name) and value.value in ("None", "True", "False"))


class _CallNotRead:
    """A call of the workflow's body that is not read, or not whole: said once
    on the graph and once on each node it is given, with all it may write."""

    def __init__(self, file: str, called: str, line: int) -> None:
        from wfpy._unread_blocks import call_entry

        self.called = called
        self.line = line
        self.writes: set[str] = set()
        self.entry = call_entry(file, called, line, [])
        self._on: set[int] = set()

    def say(self, writes: Collection[str], nodes: Iterable[dict[str, Any]]) -> None:
        from wfpy._unread_blocks import CODE, call_message, in_order, node_call_message

        self.writes.update(writes)
        self.entry["message"] = call_message(self.called, self.line, in_order(self.writes))
        for node in nodes if "connections" in writes else ():
            if id(node) not in self._on:
                self._on.add(id(node))
                message = node_call_message(self.called, self.line)
                node.setdefault("metadata", {}).setdefault("diagnostics", []).append(
                    {"severity": "warning", "code": CODE, "message": message}
                )


class _Body:
    """What the static reading has made of a body, a workflow's or a helper's
    it calls, and where in it it is."""

    def __init__(
        self,
        flow: _Flow,
        positions: Mapping[cst.CSTNode, Any],
        fn: cst.FunctionDef | None,
        file: str,
    ) -> None:
        self.nodes: list[dict[str, Any]] = []
        self.edges: list[dict[str, Any]] = []
        self.types: dict[str, str] = {}
        self.flow = flow
        # The file of the workflow, whatever file the body is of.
        self.file = file
        # The helpers whose bodies are being read, the outermost first.
        self.helpers: frozenset[Helper] = frozenset()
        # The statement being read, or the call of it: the place of what a
        # comprehension makes (`_connect_calls.calls_in`), which has none of
        # its own; and the calls of the statement that are read.
        self.at: cst.CSTNode | None = None
        self.read: set[int] = set()
        # What a helper returns, and whether its caller keeps it by a name.
        self.returned = _Held()
        self.kept = False
        # Whether a statement of a helper this reading does not run may have
        # ended it (`if x is None: return`), and the statements below that
        # write anything of the graph, with what.
        self.may_have_ended = False
        self.missed: list[tuple[cst.CSTNode, list[str]]] = []
        self._positions = positions
        self.fn = flow.fn = fn
        self._names: set[str] | None = None

    def _found(self, node: cst.CSTNode) -> Any:
        found = self._positions.get(node)
        return self._positions.get(self.at) if found is None and self.at is not None else found

    def place(self, node: cst.CSTNode) -> tuple[int, int | None] | None:
        found = self._found(node)
        return None if found is None else (found.start.line, found.start.column)

    def loc(self, node: cst.CSTNode, file: str) -> dict[str, Any] | None:
        # Best-effort source location from libcst PositionProvider metadata.
        found = self._found(node)
        if found is None:
            return None
        return {"file": file, "line": found.start.line, "column": found.start.column + 1}

    def defined_here(self, name: str, engine: RewriteEngine) -> list[int]:
        """The lines of the functions `name` that the body, or a function it
        is written in, defines: not one that is a statement of the body
        itself, whose own line says what it writes (`_note_unread_block`)."""
        if self.fn is None:
            return []
        at = self.place(self.fn.name)
        spans = [self._positions.get(stmt) for stmt in engine.module.body]
        within = next(
            (s for s in spans if s and at and s.start.line <= at[0] <= s.end.line), None
        )
        return [
            line
            for line, function in engine._functions_on_lines().items()
            if function.name.value == name
            and within is not None
            and within.start.line <= line <= within.end.line
            and not any(stmt is function for stmt in self.fn.body.body)
        ]

    def defines(self, name: str) -> bool:
        """Whether a statement of the body itself is the `def` or the `class`
        of `name`, whose own line says what it writes."""
        return self.fn is not None and any(
            isinstance(stmt, (cst.FunctionDef, cst.ClassDef)) and stmt.name.value == name
            for stmt in self.fn.body.body
        )

    def names(self, engine: RewriteEngine) -> set[str]:
        """The names the body binds itself, which are not the module's."""
        if self._names is None:
            if self.fn is None:
                self._names = set()
            elif self.flow.parent is not None:
                self._names = self.flow.fact(engine._names_of_a_helper, self.fn)
            else:
                self._names = engine._names_the_workflow_binds(self.fn)
        return self._names


class _Items(NamedTuple):
    """What the target of a `for` holds in each turn: `whole` where the header
    says every one of them, otherwise one for all; `surely` where a run makes
    a turn whatever it is given."""

    each: list[_Held]
    whole: bool
    surely: bool


def _parameters_of(fn: cst.FunctionDef) -> set[str]:
    given = fn.params
    stars = [star for star in (given.star_arg, given.star_kwarg) if isinstance(star, cst.Param)]
    params = (*given.posonly_params, *given.params, *given.kwonly_params, *stars)
    return {param.name.value for param in params}


@dataclasses.dataclass(frozen=True)
class _NotRead:
    """An end of a `connect()` that only a run can say, with its text; no text
    for one on a name of a helper that holds what is not known here."""

    text: str


def _give_to(target: cst.BaseExpression | None, held: _Held, flow: _Flow) -> None:
    """The names of `target` hold what a call gives them."""
    if isinstance(target, cst.Name):
        if held.key is not None:
            flow.bind(target.value, held.key)
            if flow.parent is not None:
                flow.said[target.value] = held.said
        elif held.no_node:
            flow.no_node[target.value] = held.no_node
        elif held.lost or (held.items and target.value in flow.ways.names):
            flow.lost.add(target.value)
        elif held.parts is not None:
            flow.keep(target.value, held.parts)
        elif held.either:
            flow.either[target.value] = held.either
        elif held.end is not None and target.value in flow.ways.names:
            flow.ends[target.value] = held.end
    elif isinstance(target, (cst.Tuple, cst.List)) and held.items:
        names, items = target.elements, held.items
        stars = [at for at, name in enumerate(names) if isinstance(name, cst.StarredElement)]
        if not stars and len(names) == len(items):
            taken = list(zip(names, items))
        elif len(stars) == 1 and len(names) <= len(items) + 1:
            # `a, *rest = make()`: the names before the star, and those after.
            [at] = stars
            after = len(names) - at - 1
            taken = [*zip(names[:at], items), *zip(names[at + 1 :], items[len(items) - after :])]
        else:
            taken = []
        for element, item in taken:
            _give_to(element.value, item, flow)
    elif target is not None and (held.lost or held.either):
        flow.lost.update(_names_bound(_bound_to(target)))


def _port_by_its_text(end: cst.BaseExpression, bindings: dict[str, str]) -> cst.BaseExpression:
    """`getattr(x, port)`, an end in a helper, with the text its call gives
    `port`; any other end as it is."""
    if not bindings or not isinstance(end, cst.Call) or len(end.args) < 2:
        return end
    name = end.args[1].value
    text = bindings.get(name.value) if isinstance(name, cst.Name) else None
    if text is None or own_port_name(text) is None:
        return end
    written = end.args[1].with_changes(value=cst.parse_expression(text))
    return end.with_changes(args=[end.args[0], written, *end.args[2:]])


def _bound_to(target: cst.BaseExpression) -> cst.Assign:
    """An assignment to `target`, to ask what it binds."""
    named = cast(cst.BaseAssignTargetExpression, target)
    return cst.Assign(targets=[cst.AssignTarget(named)], value=cst.Name("_"))


def _calls_in(node: cst.CSTNode) -> list[cst.Call]:
    """The calls of a statement, not those of a `lambda` in it."""
    from wfpy._unread_blocks import _Calls

    found = _Calls(node)
    node.visit(found)
    return found.calls


def _calls_made(node: cst.CSTNode) -> tuple[Called, ...]:
    """The calls of a statement as a run of it makes them (`calls_in`)."""
    from wfpy._connect_calls import calls_in

    return tuple(calls_in(node))


def _names_read(expr: cst.BaseExpression) -> list[str]:
    """The names an expression reads, not those of its attributes."""
    from wfpy._unread_blocks import _Calls

    found = _Calls(expr)
    expr.visit(found)
    return found.names


def _returns_in(node: cst.CSTNode) -> list[cst.Return]:
    """The `return` statements of a function or of a block of one, not those
    of a function in it."""
    found: list[cst.Return] = []

    class _Returns(cst.CSTVisitor):
        def visit_FunctionDef(self, inner: cst.FunctionDef) -> bool:
            return inner is node

        def visit_Return(self, ended: cst.Return) -> None:
            found.append(ended)

    node.visit(_Returns())
    return found


def _takes_errors(stmt: cst.With) -> bool:
    """Whether a `with` goes on below its block after an error in it
    (`with suppress(KeyError):`): which of its lines ran is not known."""
    from wfpy._unread_blocks import _cst_dotted

    callees = [
        _cst_dotted(item.item.func) for item in stmt.items if isinstance(item.item, cst.Call)
    ]
    return any((callee or "").rpartition(".")[2] == "suppress" for callee in callees)


def _names_a_block_binds(stmt: cst.CSTNode) -> set[str]:
    """The names a block of a body binds, at any depth, its own `def`s and
    `class`es taken as one name each, with those a `def` in it says are the
    body's (`nonlocal x`)."""
    names: set[str] = set()

    def bound(target: cst.BaseAssignTargetExpression) -> None:
        names.update(
            _names_bound(cst.Assign(targets=[cst.AssignTarget(target)], value=cst.Name("_")))
        )

    class _Bound(cst.CSTVisitor):
        def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
            names.add(node.name.value)
            for said in m.findall(node.body, m.Nonlocal()):
                names.update(item.name.value for item in cast(cst.Nonlocal, said).names)
            return False

        def visit_ClassDef(self, node: cst.ClassDef) -> bool:
            names.add(node.name.value)
            return False

        def visit_Lambda(self, node: cst.Lambda) -> bool:
            return False

        def visit_SimpleStatementLine(self, node: cst.SimpleStatementLine) -> None:
            for small in node.body:
                names.update(_names_bound(small))

        def visit_SimpleStatementSuite(self, node: cst.SimpleStatementSuite) -> None:
            for small in node.body:
                names.update(_names_bound(small))

        def visit_For(self, node: cst.For) -> None:
            bound(node.target)

        def visit_AsName(self, node: cst.AsName) -> None:
            bound(cast(cst.BaseAssignTargetExpression, node.name))

        def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
            # `if (x := y):`, the head of the block
            bound(cast(cst.BaseAssignTargetExpression, node.target))

        def visit_MatchAs(self, node: cst.MatchAs) -> None:
            if node.name is not None:
                names.add(node.name.value)

        def visit_MatchStar(self, node: cst.MatchStar) -> None:
            if node.name is not None:
                names.add(node.name.value)

        def visit_MatchMapping(self, node: cst.MatchMapping) -> None:
            if node.rest is not None:
                names.add(node.rest.value)

    stmt.visit(_Bound())
    return names


def _names_at_the_return(
    nodes: list[dict[str, Any]], states: Sequence[State], not_local: set[str]
) -> tuple[dict[int, list[str]], dict[int, list[str]]]:
    """The names of a workflow's body that hold each node when it returns, by
    the node's key: on every way that makes the node and comes to one of
    `states`, and on some of these ways alone. No node of a way that comes to
    none is in the first."""
    whens: dict[int, When] = {node["_key"]: node["_when"] for node in nodes if "_key" in node}
    always: dict[int, list[str]] = {}
    at_times: dict[int, list[str]] = {}
    for state in states:
        held: dict[int, list[str]] = {}
        for name, key in state.names["env"].items():
            # A name of the body's own: a global or a nonlocal is no local
            # of the builder's, which the run reads.
            if not name.startswith("_") and name not in not_local:
                held.setdefault(key, []).append(name)
        for name, cases in state.names["either"].items():
            if name.startswith("_") or name in not_local:
                continue
            for key in {case.held.key for case in cases if case.held.key in whens}:
                made = both(whens[key], state.when)
                there = [c for c in cases if made is not None and both(c.when, made) is not None]
                if there and all(case.held.key == key for case in there):
                    held.setdefault(key, []).append(name)
                elif any(case.held.key == key for case in there):
                    at_times.setdefault(key, []).append(name)
        for key in state.made:
            here = held.get(key, [])
            before = always.setdefault(key, here)
            always[key] = [name for name in before if name in here]
            if lost := [name for name in (*before, *here) if (name in before) != (name in here)]:
                at_times.setdefault(key, []).extend(lost)
    return always, at_times


_NUMBER_NOT_KNOWN = (
    "The number in this node's name is not known here: it depends on the `if`s and the "
    "`for`s that a run goes through."
)


class _Numbers:
    """The names of a body's nodes (`named`, by their keys), and those that have
    a number, which is by the nodes that a run has beside them. `whens` is when
    a run makes each, none for a body with no `if` and no `for`; `perhaps` the
    names a run may give each whose name it says, and not the reading;
    `counters` the nodes made of each type; `left` whether a run may leave the
    body, or a `for`, in a part of it. `copied` holds the nodes that a `for`
    makes, and `unsure` says why a number is not known."""

    def __init__(
        self,
        named: dict[int, str],
        whens: Mapping[int, When],
        perhaps: Mapping[int, Collection[str]],
        counters: dict[str, int],
        left: bool,
    ) -> None:
        self.named = named
        self.copied: dict[int, str] = {}
        self.unsure: dict[int, str] = {}
        self._left = left
        self._whens = whens
        self._perhaps = perhaps
        self._counters = counters
        self._taken = set(named.values())

    def give(self, key: int, number: Callable[[set[str], dict[str, int]], str]) -> str:
        """The name that `number` gives the node `key`, of the names that are
        taken and the counters."""
        if not self._whens:
            taken, tries = self._taken, []
        else:
            names = {other: (name,) for other, name in self.named.items()}
            taken = self._beside(key, names)
            # Below a way that ends, `whens` say less than there is to know.
            tries = [set() if self._left else self._beside(key, names, surely=True)]
            tries.append(taken | self._beside(key, self._perhaps))
        before = dict(self._counters)
        name = self.named[key] = number(taken, self._counters)
        self._taken.add(name)
        if any(number(other, dict(before)) != name for other in tries):
            self.unsure[key] = _NUMBER_NOT_KNOWN
        return name

    def copies(self, key: int, name: str) -> list[int]:
        """The nodes `name` that a `for` makes, which one run may have beside
        the node `key`."""
        return [
            other
            for other, base in self.copied.items()
            if base == name and both(self._whens[other], self._whens[key]) is not None
        ]

    def _beside(
        self, key: int, names: Mapping[int, Collection[str]], surely: bool = False
    ) -> set[str]:
        """Those of `names` that are of a node which one run may have beside
        the node `key`, or `surely` of one that each run has which makes it."""
        found: set[str] = set()
        for other, of in names.items():
            so = both(self._whens[other], self._whens[key]) if other != key else None
            if so is None or surely and (other in self._perhaps or so != self._whens[key]):
                continue
            found.update(of)
        return found


def _numbered_copy(name: str, taken: set[str], _counters: dict[str, int]) -> str:
    """The name of the first node a `for` makes, of those its statement calls
    `name` (`_node_names.number_copies`)."""
    return number_copies({0: name}, taken)[0]


def _numbered_on(made: str, kind: str, taken: set[str], counters: dict[str, int]) -> str:
    return numbered_on(made, kind, counters, taken)


def _names_blocks_bind(body: cst.IndentedBlock) -> set[str]:
    """The names that the `if`s and `for`s of a workflow's body bind."""
    names: set[str] = set()
    for stmt in body.body:
        if isinstance(stmt, (cst.If, cst.For)):
            names |= _names_a_block_binds(stmt)
        elif isinstance(stmt, cst.With) and isinstance(stmt.body, cst.IndentedBlock):
            names |= _names_blocks_bind(stmt.body)
    return names


def _assigned_calls(
    simple: cst.BaseSmallStatement,
) -> Iterator[tuple[cst.BaseExpression | None, cst.Call, cst.CSTNode]]:
    """The calls a statement assigns, each with the target it is bound to and
    the node its place in the source is read from: `a = A()` is one, and
    `a, b = A(), B()` is one for each name. A target of several names bound to
    one call (`a = b = A()`) comes with no target: it is no node."""
    if isinstance(simple, cst.AnnAssign):
        if isinstance(simple.value, cst.Call):
            yield simple.target, simple.value, simple
        return
    if not isinstance(simple, cst.Assign):
        return
    if isinstance(simple.value, cst.Call):
        # `a = b = A()`: one node, which the first name stands for here
        # (`_Flow.rebinds` gives it to the others).
        yield simple.targets[0].target, simple.value, simple
        return
    if len(simple.targets) != 1:
        return
    names, values = simple.targets[0].target, simple.value
    if not isinstance(names, (cst.Tuple, cst.List)):
        return
    if not isinstance(values, (cst.Tuple, cst.List)):
        return
    if len(names.elements) != len(values.elements):
        return
    pairs = list(zip(names.elements, values.elements))
    if not all(isinstance(n, cst.Element) and isinstance(v, cst.Element) for n, v in pairs):
        return  # a starred name or value: which call a name takes is not read here
    for name, value in pairs:
        if isinstance(value.value, cst.Call):
            yield name.value, value.value, value.value


def _graph_port_id(endpoint: dict[str, Any]) -> str:
    """Canonical port id for a graph edge endpoint (contract v2)."""
    if endpoint.get("kind") == "node":
        return f"n:{endpoint.get('nodeId', '')}:p:{endpoint.get('port', '')}"
    return f"wf:{endpoint.get('port', '')}"


def _augment_graph_ids(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    """Attach canonical stable ids (`n:<name>`, `n:<name>:p:<port>`, `e:…`) to the
    graph in place. Purely additive — existing keys (`id`, `from`, `to`, …) are kept
    so current consumers and tests are unaffected."""
    for node in nodes:
        node_name = str(node.get("id", ""))
        if node_name and "nodeId" not in node:
            node["nodeId"] = f"n:{node_name}"
    for edge in edges:
        src = edge.get("from") if isinstance(edge.get("from"), dict) else None
        dst = edge.get("to") if isinstance(edge.get("to"), dict) else None
        if src is None or dst is None:
            continue
        src_pid = _graph_port_id(src)
        dst_pid = _graph_port_id(dst)
        src["portId"] = src_pid
        dst["portId"] = dst_pid
        edge["edgeId"] = f"e:{src_pid}->{dst_pid}"


def _end_on_the_port(
    node: str, edges: list[dict[str, Any]], declared: list[dict[str, Any]]
) -> None:
    """End the edges of `node` on the port and not on the attribute it is
    reached by, in place: `Input = In` in a class's `Ports` is a second
    attribute of the port `In`, which is drawn once."""
    held = {alias: str(port["attr"]) for port in declared for alias in port.get("aliases") or []}
    if not held:
        return
    for edge in edges:
        ends = [end for end in (edge.get("from"), edge.get("to")) if isinstance(end, dict)]
        moved = [
            end
            for end in ends
            if end.get("kind") == "node" and end.get("nodeId") == node and end.get("port") in held
        ]
        for end in moved:
            end["port"] = held[end["port"]]
            end["portId"] = _graph_port_id(end)
        if moved and len(ends) == 2:
            edge["edgeId"] = f"e:{ends[0]['portId']}->{ends[1]['portId']}"


def _sided_port_id(owner: str, side: str, word: str) -> str:
    """The id of a port that says its side: of node `owner`, or of the
    workflow itself where that is empty."""
    return f"n:{owner}:{side}:p:{word}" if owner else f"wf:{side}:{word}"


def port_word(owner: str, port: dict[str, Any]) -> str:
    """The word a connection writes for `port` of node `owner` of an exported
    graph (an empty `owner`: a port of the workflow itself): the attribute of
    a class's port, the name of a workflow's. It is what the id holds after
    the part every port of that node begins with, and may be any text of a
    workflow's port (`a:p:b`), so an id is never split at a `:`."""
    port_id = str(port.get("id", ""))
    if not owner:
        return str(port.get("name", ""))
    for start in (f"n:{owner}:p:", _sided_port_id(owner, str(port.get("direction")), "")):
        if port_id.startswith(start):
            return port_id[len(start) :]
    return str(port.get("name", ""))


def _say_sides(nodes: list[dict[str, Any]], edges: list[dict[str, Any]]) -> None:
    """Make the id of each port its own, in place, once the nodes have their
    ports: where an input and an output share a name, of one node (a nested
    workflow's) or of the workflow itself, the id of each says its side,
    `n:<node>:in:p:<port>` and `wf:in:<port>`, and so does the `portId` of
    an edge's end there, which its side of the edge tells. A workflow's own
    port with a `:` in its name says its side too, or `in:Text` would have
    the id of the input `Text`. Every other id stays as it was
    (`_graph_export.port_id`, the runtime's graph, the same)."""
    # Each port of a node, or of the workflow itself (""), with its side of it.
    held_by: list[tuple[str, list[tuple[dict[str, Any], str]]]] = [("", [])]
    for node in nodes:
        ports = node.get("ports") or []
        if node.get("kind") in ("wf-input", "wf-output"):
            # Its input is where tokens come out of, inside it.
            side = "in" if node["kind"] == "wf-input" else "out"
            held_by[0][1].extend((p, side) for p in ports)
        else:
            held_by.append((str(node.get("id", "")), [(p, str(p.get("direction"))) for p in ports]))

    sided: set[tuple[str, str]] = set()
    for owner, held in held_by:
        sides: dict[str, set[str]] = {}
        for entry, side in held:
            sides.setdefault(port_word(owner, entry), set()).add(side)
        for word, held_on in sides.items():
            if len(held_on) > 1 or (not owner and ":" in word):
                sided.add((owner, word))
        for entry, side in held:
            word = port_word(owner, entry)
            if (owner, word) in sided:
                entry["id"] = _sided_port_id(owner, side, word)
    for edge in edges:
        source, target = edge.get("from"), edge.get("to")
        if not isinstance(source, dict) or not isinstance(target, dict):
            continue
        for end, node_side, own_side in ((source, "out", "in"), (target, "in", "out")):
            of_node = end.get("kind") == "node"
            owner, word = str(end.get("nodeId", "")) if of_node else "", str(end.get("port", ""))
            if (owner, word) in sided:
                end["portId"] = _sided_port_id(owner, node_side if of_node else own_side, word)
        if "edgeId" in edge:
            edge["edgeId"] = f"e:{source['portId']}->{target['portId']}"


def _atomic_write_if_unchanged(file_path: str, *, expected_revision: str, text: str) -> None:
    current = _read_source(file_path)
    current_revision = _source_revision(current.text)
    if current_revision != expected_revision:
        raise RewriteError(
            message=_changed_meanwhile(file_path),
            diagnostic={
                "code": "concurrent_source_modification",
                "file": file_path,
                "expectedRevision": expected_revision,
                "actualRevision": current_revision,
            },
        )

    _put_in_place(file_path, _encoded(current, text))


def _staged_copy(file_path: str, data: bytes, prefix: str = "tmp") -> str:
    """`data` written to a new file beside `file_path`, its name begun by
    `prefix`, to be put in its place, with the file's mode. Nothing is left
    when it cannot be."""
    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # The `try` is open before the copy is made, and the name is returned
    # from inside it: an interrupt in between removes the copy.
    handle: IO[bytes] | None = None
    try:
        handle = tempfile.NamedTemporaryFile(
            "wb", prefix=prefix, dir=str(path.parent), delete=False
        )
        with handle:
            handle.write(data)
        try:
            Path(handle.name).chmod(path.stat().st_mode & 0o7777)  # keep the file's own mode
        except OSError:
            pass  # left 0600, as on main
        return handle.name
    except BaseException:
        if handle is not None:
            try:
                Path(handle.name).unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _put_in_place(file_path: str, data: bytes) -> None:
    """`data` in place of `file_path` (`_staged_copy`, then a rename): the
    file has its old bytes or the new ones, and no copy is left beside it."""
    staged: str | None = None
    try:
        staged = _staged_copy(file_path, data)
        Path(staged).replace(file_path)
    except BaseException:
        if staged is not None:
            try:
                Path(staged).unlink(missing_ok=True)
            except OSError:
                pass
        raise


def _bound_more_than_once(nodes: list[dict[str, Any]]) -> set[str]:
    """The names the body binds to more than one node (in two scopes, or
    bound again in one): an edge that names one of them is not known to end
    on either node, so nothing is said of it."""
    seen: dict[str, int] = {}
    for node in nodes:
        name = str(node.get("id", ""))
        seen[name] = seen.get(name, 0) + 1
    return {name for name, count in seen.items() if count > 1}


def _named_unknown(nodes: list[dict[str, Any]]) -> set[str]:
    """The nodes whose name the static reading withholds (`nameWithheld`):
    which edges end on them is not known either."""
    return {
        str(node.get("id", ""))
        for node in nodes
        if isinstance(node.get("metadata"), dict) and node["metadata"].get("nameWithheld")
    }


def _touches(edge: dict[str, Any], names: set[str]) -> bool:
    return any(
        isinstance(edge.get(side), dict)
        and edge[side].get("kind") == "node"
        and edge[side].get("nodeId") in names
        for side in ("from", "to")
    )


def _place_in(shown: str, here: str, at: tuple[str, int]) -> dict[str, Any]:
    """The place ``at`` as a graph says one: the file ``here`` by the path
    ``shown`` that its other places give, another by its resolved one."""
    file = str(Path(at[0]).resolve())
    return {"file": shown if file == here else file, "line": at[1]}


def _may_hide_its_ports(klass: ast.ClassDef, name: str) -> bool:
    """Whether ``x.name`` of an instance of ``klass`` may be another thing than
    its port: the body gives it an attribute ``name``, or answers for its
    attributes, or hands the instance on as it is made."""
    for part in klass.body:
        if isinstance(part, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if part.name in ("__getattribute__", "__getattr__", "__new__"):
                return True
            if part.name in ("__init__", "__post_init__") and any(
                isinstance(given, ast.Name) and given.id == itself.arg
                for itself in [*part.args.posonlyargs, *part.args.args][:1]
                for call in ast.walk(part)
                if isinstance(call, ast.Call)
                for given in (*call.args, *(keyword.value for keyword in call.keywords))
            ):
                return True
        targets = getattr(part, "targets", None) or [getattr(part, "target", None)]
        if name == getattr(part, "name", None) or any(
            isinstance(target, ast.Name) and target.id == name for target in targets
        ):
            return True
    return False


def _may_write_attribute(tree: ast.AST | None, name: str) -> bool:
    """Whether the file of ``tree`` may write an attribute ``name`` of an
    object: `x.name = 5`, `setattr(x, "name", 5)`, or by a word that says none
    (`x.__dict__`, `vars(x)`). Read once, and kept on its tree."""
    if tree is None:
        return True
    kept = tree.__dict__
    if "_wfpy_written_attributes" not in kept:
        written: set[str | None] = set()
        for part in ast.walk(tree):
            if isinstance(part, ast.Attribute):
                if not isinstance(part.ctx, ast.Load):
                    written.add(part.attr)
                elif part.attr in ("__dict__", "__setattr__", "__delattr__"):
                    written.add(None)
            elif isinstance(part, ast.Name) and part.id == "vars":
                written.add(None)
            elif isinstance(part, ast.Call) and isinstance(part.func, ast.Name):
                if part.func.id in ("setattr", "delattr"):
                    word = getattr(part.args[1], "value", None) if len(part.args) > 1 else None
                    written.add(word if isinstance(word, str) else None)
        kept["_wfpy_written_attributes"] = written
    return not kept["_wfpy_written_attributes"].isdisjoint((name, None))


def _written_end(end: dict[str, Any]) -> str:
    """An end of a static graph's edge as a `connect()` writes it."""
    if end.get("kind") == "workflow":
        return f'"{end.get("port", "")}"'
    return f"{end.get('label') or end.get('nodeId', '')}.{end.get('port', '')}"


def _is_port_of(end: dict[str, Any]) -> str:
    """What the port an edge goes into is of (`graph.second_producer_refusal`):
    the workflow, or a node."""
    return "output" if end.get("kind") == "workflow" else "node"


def _known_edges(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    comes_to: Callable[[int], bool],
) -> list[dict[str, Any]]:
    """The edges of a static graph that every run makes between the two ports
    drawn: none on a name this reading does not know the node of
    (`_bound_more_than_once`, `_named_unknown`), and none at a line a run may
    not come to (``comes_to``), a helper's own line too."""
    unknown = _bound_more_than_once(nodes) | _named_unknown(nodes)
    drawn = {str(node.get("id", "")) for node in nodes}
    return [
        edge
        for edge in edges
        if (line := _written_line(edge)) is not None
        and not _touches(edge, unknown)
        and all(
            end.get("kind") == "workflow" or end.get("nodeId") in drawn
            for end in (edge.get("from") or {}, edge.get("to") or {})
        )
        and _is_made(edge, line, comes_to)
    ]


def _is_made(edge: dict[str, Any], line: int, comes_to: Callable[[int], bool]) -> bool:
    """Whether every run makes the edge written at `line` of the body: not one
    in an `if` or a `for`, nor one of a name that holds a node by these."""
    return (
        comes_to(line)
        and "_maybe" not in edge
        and bool((edge.get("_called") or {}).get("sure", True))
    )


@dataclasses.dataclass(frozen=True)
class _RefusedEdge:
    """An edge of a static graph that a run refuses: the code and the words of
    `graph.refused_connections`. ``edge`` is the later one of two; ``other`` is
    the earlier, for a port that has a producer and for a pair joined twice."""

    edge: dict[str, Any]
    code: str
    message: str
    other: dict[str, Any] | None = None


def _written_at(edge: dict[str, Any]) -> dict[str, Any]:
    """The place in the workflow's body where a run says an edge is made: its
    `connect()`, or the call of the helper that has it."""
    called = edge.get("_called")
    if called is not None:
        return {key: called[key] for key in ("file", "line", "column") if key in called}
    return dict(edge.get("location") or {})


def _written_line(edge: dict[str, Any]) -> int | None:
    """The line of `_written_at`."""
    line = _written_at(edge).get("line")
    return line if isinstance(line, int) else None


def _refused_edges(
    nodes: list[dict[str, Any]],
    edges: list[dict[str, Any]],
    comes_to: Callable[[int], bool],
    end_of: Callable[[dict[str, Any], bool], End],
    said_line: Callable[[dict[str, Any]], int | None] = _written_line,
) -> list[_RefusedEdge]:
    """The edges of a static graph that a run refuses
    (`graph.refused_connections`), each at its `connect()`, in the run's words,
    with the lines ``said_line`` gives. ``end_of`` describes an end as the
    source declares its port, a source where it is asked with True.

    Only what the source shows is said: nothing at a line a run may not come to
    (``comes_to``), of a helper it calls too, and nothing of two connections that
    meet at a port of a name this reading does not know the node of
    (`_known_edges`)."""
    certain = {id(edge) for edge in _known_edges(nodes, edges, comes_to)}
    first: dict[str, dict[str, Any]] = {}
    joined: dict[tuple[str, str], dict[str, Any]] = {}
    found: list[_RefusedEdge] = []
    for edge in edges:
        line = _written_line(edge)
        if line is None or not _is_made(edge, line, comes_to):
            continue
        source, target = edge["from"], edge["to"]
        file = _written_at(edge).get("file")
        port, producer = _written_end(target), _written_end(source)
        before: dict[str, Any] | None = None
        if id(edge) in certain:
            twin = joined.setdefault((producer, port), edge)
            if twin is not edge:
                message = duplicate_refusal(
                    producer, port, lines=(said_line(twin), said_line(edge)), file=file
                )
                found.append(_RefusedEdge(edge, DUPLICATE, message, twin))
                continue
            before = first.setdefault(port, edge)
        said = refusal(
            end_of(source, True), end_of(target, False), line=said_line(edge), file=file
        )
        if said is not None:
            found.append(_RefusedEdge(edge, *said))
        elif before is not None and before is not edge:
            message = second_producer_refusal(
                port,
                _written_end(before["from"]),
                producer,
                _is_port_of(target),
                lines=(said_line(before), said_line(edge)),
                file=file,
            )
            found.append(_RefusedEdge(edge, SECOND_PRODUCER, message, before))
    return found


def _say_refused_edges(
    nodes: list[dict[str, Any]], refused: list[_RefusedEdge]
) -> list[dict[str, Any]]:
    """Say each refused edge on the node it goes into (an output of the workflow
    is a node of the drawing too), and mark the edge: of two that join one
    pair of ports the first, which stands for both. The errors are given back
    for the graph."""
    drawn = {str(node.get("id", "")): node for node in nodes}
    errors: list[dict[str, Any]] = []
    for one in refused:
        error = {
            "severity": "error",
            "code": one.code,
            "message": one.message,
            "location": _written_at(one.edge),
        }
        target = one.edge["to"]
        node = drawn.get(
            f"wf:output:{target['port']}" if target["kind"] == "workflow" else target["nodeId"]
        )
        edge = one.other if one.code == DUPLICATE and one.other is not None else one.edge
        for marked in (node, edge):
            if marked is None:
                continue  # an output that a workflow written as a class does not declare
            noted = marked.get("metadata")
            if not isinstance(noted, dict):
                noted = marked["metadata"] = {}
            noted.setdefault("diagnostics", []).append(copy.deepcopy(error))
            noted["isErrored"] = True
            noted.setdefault("errorMessage", one.message)
        errors.append(error)
    return errors


def load_module(file_path: str) -> tuple[cst.Module, str, str]:
    raw_source = _read_source(file_path).text
    return parse_source(file_path, raw_source)


def load_drawable_module(file_path: str) -> tuple[cst.Module, str, tuple[SourceFault, ...]]:
    """`load_module` for a reader that only draws the file.

    A file that does not parse is read from a repaired copy of its text
    (`_drawable_source`), and comes with the faults that were repaired: none
    for a file that parses. The copy is never written, so an op that edits the
    file goes on asking `load_module`, which refuses it. Raises the parser's
    error when the copy cannot be made.

    A file Python cannot read (`_source_bytes.lenient_text`) is drawn from
    its bytes read as UTF-8, and its first fault says why, at its line.
    """
    raw_source, unreadable = lenient_text(file_path)
    read: tuple[SourceFault, ...] = ()
    if unreadable is not None:
        read = (_unreadable_fault(unreadable, raw_source),)
    try:
        module, source_text, _revision = parse_source(file_path, raw_source)
    except cst.ParserSyntaxError:
        drawable = drawable_source(raw_source)
        if drawable is None:
            raise
        module, source_text, _revision = parse_source(file_path, drawable.text)
        return module, source_text, (*read, *drawable.faults)
    return module, source_text, read


def engine_to_draw(file_path: str) -> RewriteEngine:
    """The engine that draws the file, of a repaired text where it has to be
    (`load_drawable_module`). Its `revision` is that of the file's own text,
    read before the one it draws: never a newer one than the drawing's."""
    revision = _source_revision(lenient_text(file_path)[0])
    return RewriteEngine(file_path, *load_drawable_module(file_path), revision=revision)


def _unreadable_fault(error: SourceError, text: str) -> SourceFault:
    """Why the file is drawn from its bytes read as UTF-8, as a fault at the
    line the reason names (the coding line, the first byte that is not
    valid), or the first."""
    line = error.details.get("line")
    number = line if isinstance(line, int) and line >= 1 else 1
    lines = text.split("\n")
    return SourceFault(
        line=number,
        column=None,
        message=f"{error.message} It is drawn from its bytes read as UTF-8.",
        first_line=number,
        last_line=number,
        source=lines[number - 1] if number <= len(lines) else "",
        repair="decoded",
    )


def unparsed_file_graph(
    file_path: str,
    workflow: str = "",
    faults: tuple[SourceFault, ...] = (),
    refused: cst.ParserSyntaxError | None = None,
) -> dict[str, Any]:
    """The graph of a file nothing can be drawn of: no node, no edge, and why.

    The errors are the `faults` when a repair found them, else the place
    Python stops at in the file, else the one `refused` names (a text Python
    takes and libcst does not).
    """
    errors = fault_errors(faults, file_path)
    if not errors:
        location: dict[str, Any] = {"file": file_path}
        message = "the file does not parse"
        try:
            stopped = syntax_fault(lenient_text(file_path)[0])
        except OSError:
            stopped = None
        if stopped is not None:
            location["line"] = stopped[0]
            if stopped[1] is not None:
                location["column"] = stopped[1]
            message = stopped[2]
        elif refused is not None:
            message = str(refused)
            line = getattr(refused, "editor_line", None) or getattr(refused, "raw_line", None)
            column = getattr(refused, "editor_column", None)
            if isinstance(line, int):
                location["line"] = line
            if isinstance(column, int):
                location["column"] = column
        errors = [
            {"severity": "error", "code": "syntax_error", "message": message, "location": location}
        ]
    return {
        "workflow": workflow,
        "nodes": [],
        "edges": [],
        "file": file_path,
        "partial": True,
        "errors": errors,
    }


def parse_source(file_path: str, raw_source: str) -> tuple[cst.Module, str, str]:
    """The module, its text and its revision for `raw_source`, the text of `file_path`."""
    issues = detect_dynamic_workflow_identity_issues(raw_source)
    if issues:
        raise RewriteError(
            message=format_dynamic_workflow_identity_error(file_path, issues),
            diagnostic={
                "file": file_path,
                "issues": [dataclasses.asdict(issue) for issue in issues],
            },
        )

    source_text = cst.parse_module(raw_source).code
    revision = hashlib.sha256(source_text.encode("utf-8")).hexdigest()
    module = cst.parse_module(source_text)
    return module, source_text, revision


# The task kinds the sidecar can create and list. One list, because these are
# two hand-maintained sets that had already drifted: `streamblocks` was
# creatable but not listable, so the picker could not offer a type it had
# written itself. Each name is also the decorator's name, which is what lets
# one matcher serve every kind.
TASK_TYPE_KINDS = ("task", "tool", "agent", "viewer", "streamblocks", "source")

# The kinds made from their blank template when no template is named
# (`wfpy.type_templates`): wfpy ships one for these.
BLANK_TEMPLATE_KINDS = ("agent",)

# The decorator of a new agent, when wfpy has no blank agent template (one
# installed without its templates): a prompt that works before it is edited, and
# the ACP transport with no connector and no model, so it runs on the agent
# and the model the IDE has chosen (`wfpy.acp.connector`). The prompt says
# what to do, not where the request is in the payload (a text that names a
# file is handed in as that file) nor how to answer: wfpy's own instruction
# says that.
AGENT_SCAFFOLD_DECORATOR = """agent(
    prompt="Do what the request you are given asks.",
    transport="acp",
)"""

# The IDE's names of a port's direction → what `Port(direction=...)` takes.
_PORT_DIRECTIONS = {
    "input": "in",
    "output": "out",
    "inout": "inout",
    "in": "in",
    "out": "out",
}


def _relative_to(path: Path, root: Path) -> str:
    """`path` as it reads from the project's `root`, or whole outside it."""
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)


def _rebased(value: cst.BaseExpression, indent: str) -> cst.BaseExpression:
    """`value`, parsed from a text whose later lines stand at the columns
    they have in the file (as the graph export gives an argument, and the
    panel shows it), made to land at those columns in a block indented by
    `indent`. libcst indents a line inside brackets, and a comment or blank
    line among them, by the block again: such a line loses `indent` first,
    and one that does not start with it (at the margin, blank) is not
    indented again. A string's lines and a backslash's are written as they
    are, and are left so."""
    if not indent:
        return value

    def at_its_column(whitespace: str) -> tuple[bool, str]:
        if whitespace.startswith(indent):
            return True, whitespace[len(indent):]
        return False, whitespace

    class _Rebase(cst.CSTTransformer):
        def leave_ParenthesizedWhitespace(
            self, original_node: cst.ParenthesizedWhitespace, updated_node: cst.ParenthesizedWhitespace
        ) -> cst.ParenthesizedWhitespace:
            if not updated_node.indent:
                return updated_node
            again, rest = at_its_column(updated_node.last_line.value)
            return updated_node.with_changes(indent=again, last_line=cst.SimpleWhitespace(rest))

        def leave_EmptyLine(self, original_node: cst.EmptyLine, updated_node: cst.EmptyLine) -> cst.EmptyLine:
            if not updated_node.indent:
                return updated_node
            if updated_node.comment is None and not updated_node.whitespace.value:
                return updated_node.with_changes(indent=False)
            again, rest = at_its_column(updated_node.whitespace.value)
            return updated_node.with_changes(indent=again, whitespace=cst.SimpleWhitespace(rest))

    rebased = value.visit(_Rebase())
    assert isinstance(rebased, cst.BaseExpression)
    return rebased


def _same_tokens(written: str, given: str) -> bool:
    """Whether `given` is `written` but for whitespace and line breaks
    outside strings, and for parentheses around the whole of either."""
    import io
    import tokenize

    def tokens(text: str) -> list[tuple[int, str]] | None:
        skip = {tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
        try:
            found = [
                (t.type, t.string)
                for t in tokenize.generate_tokens(io.StringIO("(" + text.strip() + ")").readline)
                if t.type not in skip
            ]
        except (tokenize.TokenError, SyntaxError):
            return None
        while len(found) >= 2 and found[0][1] == "(" and found[-1][1] == ")" and _wraps(found):
            found = found[1:-1]
        return found

    a, b = tokens(written), tokens(given)
    if a is None or a != b:
        return False
    # In an f-string's or a t-string's field, `{x = }` is not `{x=}`: the
    # blanks are its value. Such a value is the same only as written.
    templated = {getattr(tokenize, kind) for kind in ("FSTRING_START", "TSTRING_START") if hasattr(tokenize, kind)}
    if any(kind in templated for kind, _text in a):
        return written.strip() == given.strip()
    return True


def _wraps(found: list[tuple[int, str]]) -> bool:
    """Whether the first and last token, `(` and `)`, are a pair."""
    depth = 0
    for index, (_kind, text) in enumerate(found):
        if text in "([{":
            depth += 1
        elif text in ")]}":
            depth -= 1
            if depth == 0 and index < len(found) - 1:
                return False
    return depth == 0


@dataclasses.dataclass
class RewriteError(RuntimeError):
    message: str
    diagnostic: dict[str, Any] | None = None

    def __str__(self) -> str:
        return self.message


class UnreadableSource(RewriteError):
    """A file Python could not read (`_source_bytes.SourceError`)."""


def _read_source(file_path: str | Path) -> SourceFile:
    """The file as Python reads it (`_source_bytes`): every read of a
    workflow's source that an edit or a drawing starts from."""
    try:
        return read_source(file_path)
    except SourceError as exc:
        diagnostic = {"code": exc.code, **exc.details}
        raise UnreadableSource(message=exc.message, diagnostic=diagnostic) from None


def _encoded(source: SourceFile, text: str) -> bytes:
    """`text`, a new text of `source`, as the bytes to write: its encoding,
    its byte order mark, its line ends (`SourceFile.encode`)."""
    try:
        return source.encode(text)
    except SourceError as exc:
        diagnostic = {"code": exc.code, **exc.details}
        raise RewriteError(message=exc.message, diagnostic=diagnostic) from None


@dataclasses.dataclass
class _Use:
    """A workflow using a class or a workflow whose port an edit follows:
    the engine of its file, its name, its instances of the edited type, and
    which `@workflow def` of the name it is (None: every one of the name)."""

    engine: "RewriteEngine"
    workflow: str
    instances: list[str]
    ordinal: int | None = None


#: The decorators whose function gives what the one it stands for gives.
_KEEPS = ("functools.cache", "functools.lru_cache")


def _callee(expr: cst.BaseExpression) -> cst.BaseExpression:
    """What `expr`, a decorator, names: `lru_cache` of `lru_cache(maxsize=1)`."""
    return expr.func if isinstance(expr, cst.Call) else expr


@dataclasses.dataclass(frozen=True)
class _OnNodes:
    """Where files write a port's word on a node that is one of its class or
    may be, each with the engine of its file, and the `id` of each place that
    is read for sure: what an edit follows, and what is of another class
    (`_node_ports.port_words`)."""

    words: "list[tuple[RewriteEngine, PortWord]]"
    read: set[int]


@dataclasses.dataclass(frozen=True)
class _Makings:
    """How a workflow writes a port of a node made in a block, by the lines
    that make the node (`RewriteEngine._words_by_makings`)."""

    #: The attributes of the port where every line tells them.
    words: list[str] = dataclasses.field(default_factory=list)
    #: The lines whose type is not read.
    unmade: list[cst.CSTNode] = dataclasses.field(default_factory=list)
    #: The types whose ports are not all read, each with a line that makes one.
    unread: dict[str, cst.CSTNode] = dataclasses.field(default_factory=dict)
    #: The types that write the port otherwise than one another: the
    #: attribute, and a line that makes one.
    told: dict[str, tuple[str, cst.CSTNode]] = dataclasses.field(default_factory=dict)
    #: No line is found that makes the node.
    nowhere: bool = False


class _PortNotRead(NamedTuple):
    """What an edit warns of for the port of a new line, as it is read before
    the edit (`RewriteEngine._port_not_read`)."""

    read: _Makings
    node: str
    port: str
    #: The end as the line says it.
    written: str
    #: The port was given by the word a diagram shows.
    shown: bool
    did: str


def _comment_run(lines: Sequence[cst.EmptyLine]) -> list[cst.EmptyLine]:
    """The comment lines at the end of `lines`, with no blank line among
    them: the comment directly above what follows. A comment further up,
    past a blank line (a section's header), is not part of it."""
    k = len(lines)
    while k > 0 and lines[k - 1].comment is not None:
        k -= 1
    return list(lines[k:])


def _moved_line(moved: cst.SimpleStatementLine, slot: cst.SimpleStatementLine) -> cst.SimpleStatementLine:
    """`moved` in the place of `slot`: below what `slot` had above it, but
    for the comment directly above `slot`, which goes with `slot`, and with
    the comment directly above `moved`."""
    above = list(slot.leading_lines)
    kept = above[: len(above) - len(_comment_run(above))]
    return moved.with_changes(leading_lines=[*kept, *_comment_run(moved.leading_lines)])


def _port_value_name(value: cst.BaseExpression | None, attr: str) -> str | None:
    """The name of the port `value` declares, when it declares one: the name
    it is given (`Port[int]("Output")`, `Port[int](name="Output")`), else
    `attr`, the name it is assigned to. None for any other value."""

    def is_factory(node: cst.BaseExpression) -> bool:
        target = node.value if isinstance(node, cst.Subscript) else None
        tail = target.value if isinstance(target, cst.Name) else target.attr.value if isinstance(target, cst.Attribute) else None
        return tail == "Port"

    if value is None:
        return None
    if is_factory(value):
        return attr
    if isinstance(value, cst.Call) and is_factory(value.func):
        for at, arg in enumerate(value.args):
            if (arg.keyword is None and at == 0) or (arg.keyword is not None and arg.keyword.value == "name"):
                return _string_value(arg.value) or attr
        return attr
    return None


def _port_attribute(line: cst.SimpleStatementLine) -> str | None:
    """The attribute a line of `class Ports` that declares one port binds."""
    return _first_target(line.body[0])


def _first_target(stmt: cst.BaseSmallStatement) -> str | None:
    """The name a statement binds first (`A` of `A = B = ...`), when it is one."""
    target: Any = getattr(stmt, "target", None)
    if isinstance(stmt, cst.Assign):
        target = stmt.targets[0].target
    return target.value if isinstance(target, cst.Name) else None


def _port_statement_names(stmt: cst.BaseSmallStatement) -> list[str]:
    """The ports one statement of `class Ports` declares, by name."""
    pairs: list[tuple[cst.BaseAssignTargetExpression | cst.BaseExpression, cst.BaseExpression | None]]
    if isinstance(stmt, cst.Assign):
        pairs = [(t.target, stmt.value) for t in stmt.targets]
    elif isinstance(stmt, cst.AnnAssign):
        pairs = [(stmt.target, stmt.value)]
    else:
        return []
    names = []
    for target, value in pairs:
        if isinstance(target, cst.Name) and not target.value.startswith("_"):
            name = _port_value_name(value, target.value)
            if name is not None:
                names.append(name)
    return names


@dataclasses.dataclass
class _DictGaps:
    """The whitespace around the entries of a dict, entry by entry: `gaps[k]`
    is what comes before entry `k` (after `{`, or after the comma of entry
    `k - 1`), `gaps[n]` what comes after the last entry. Where a gap holds a
    line break, its first line ends the line of the entry before it (with
    that entry's comment) and its empty lines are the lines above the entry
    after it."""

    mapping: cst.Dict
    gaps: list[cst.BaseParenthesizableWhitespace]
    owners: list[tuple[str, int]]

    @classmethod
    def of(cls, mapping: cst.Dict) -> "_DictGaps":
        elements = mapping.elements
        gaps: list[cst.BaseParenthesizableWhitespace] = [mapping.lbrace.whitespace_after]
        owners = [("lbrace", -1)]
        for k, element in enumerate(elements):
            comma = element.comma
            last = k == len(elements) - 1
            if isinstance(comma, cst.Comma) and (not last or isinstance(comma.whitespace_after, cst.ParenthesizedWhitespace)):
                gaps.append(comma.whitespace_after)
                owners.append(("comma", k))
            elif last:
                gaps.append(mapping.rbrace.whitespace_before)
                owners.append(("rbrace", -1))
        return cls(mapping, gaps, owners)

    def above(self, k: int) -> list[cst.EmptyLine]:
        gap = self.gaps[k]
        return _comment_run(gap.empty_lines) if isinstance(gap, cst.ParenthesizedWhitespace) else []

    def trail(self, k: int) -> cst.TrailingWhitespace | None:
        gap = self.gaps[k + 1]
        return gap.first_line if isinstance(gap, cst.ParenthesizedWhitespace) else None


def _reordered_dict(mapping: cst.Dict, names: list[str], entity: str) -> cst.Dict:
    """`mapping` with its string-keyed entries in the order of `names`. The
    commas and line breaks stay where they are; each entry takes along the
    comment directly above it and the comment after it on its line. A comment
    that would have no line to go to is refused, not dropped."""
    elements = list(mapping.elements)
    slot_of = {
        _string_value(e.key): k
        for k, e in enumerate(elements)
        if isinstance(e, cst.DictElement) and _string_value(e.key) is not None
    }
    at = _DictGaps.of(mapping)
    gaps = list(at.gaps)

    def refuse(name: str) -> NoReturn:
        raise RewriteError(
            message=(
                f"the comment of {name!r} in the ports of '{entity}' would have no line to go to "
                "in the new order: write each entry of the dict on a line of its own"
            ),
            diagnostic={"code": "entries_share_a_line", "entityType": entity, "port": name},
        )

    for slot, name in zip(sorted(slot_of.values()), names):
        moved = slot_of[name]
        before, after = gaps[slot], gaps[slot + 1]
        above, trail = at.above(moved), at.trail(moved)
        if isinstance(before, cst.ParenthesizedWhitespace):
            was = at.gaps[slot]
            own = list(was.empty_lines) if isinstance(was, cst.ParenthesizedWhitespace) else []
            kept = own[: len(own) - len(at.above(slot))]
            gaps[slot] = before.with_changes(empty_lines=[*kept, *above])
        elif above:
            refuse(name)
        if isinstance(after, cst.ParenthesizedWhitespace):
            gaps[slot + 1] = after.with_changes(first_line=trail if trail is not None else cst.TrailingWhitespace())
        elif trail is not None and trail.comment is not None:
            refuse(name)
    reordered = list(elements)
    for slot, name in zip(sorted(slot_of.values()), names):
        reordered[slot] = elements[slot_of[name]].with_changes(comma=elements[slot].comma)
    lbrace, rbrace = mapping.lbrace, mapping.rbrace
    for gap, (owner, k) in zip(gaps, at.owners):
        if owner == "lbrace":
            lbrace = lbrace.with_changes(whitespace_after=gap)
        elif owner == "rbrace":
            rbrace = rbrace.with_changes(whitespace_before=gap)
        else:
            comma = reordered[k].comma
            assert isinstance(comma, cst.Comma)
            reordered[k] = reordered[k].with_changes(comma=comma.with_changes(whitespace_after=gap))
    return mapping.with_changes(lbrace=lbrace, elements=reordered, rbrace=rbrace)


def _statement_blocks(node: cst.CSTNode) -> Iterator[Sequence[cst.BaseStatement]]:
    """The statements of each block of compound statement ``node``: its
    body, an ``elif``'s, an ``else``'s, a handler's, a ``finally``'s, a
    ``case``'s. A walk of these is a walk of a module's statements, which a
    walk of every node of a large module is many times slower than."""
    for child in node.children:
        if isinstance(child, cst.IndentedBlock):
            yield child.body
        elif isinstance(child, _BLOCK_PARTS):
            yield from _statement_blocks(child)


def _class_statements(module: cst.Module) -> list[cst.ClassDef]:
    """Every ``class`` statement of ``module``, at any depth, in the order
    they are written (`_agent_source.class_statements` walks the same)."""
    found: list[cst.ClassDef] = []

    def walk(body: Sequence[cst.BaseStatement]) -> None:
        for stmt in body:
            if isinstance(stmt, cst.ClassDef):
                found.append(stmt)
            if isinstance(stmt, cst.BaseCompoundStatement):
                for block in _statement_blocks(stmt):
                    walk(block)

    walk(module.body)
    return found


def _cst_mentions(node: cst.CSTNode) -> set[str]:
    """The names an expression reads and the attributes it reads
    (``mod.Gen``: ``mod`` and ``Gen``)."""
    found: set[str] = set()

    class _Mentions(cst.CSTVisitor):
        def visit_Name(self, node: cst.Name) -> None:
            found.add(node.value)

    node.visit(_Mentions())
    return found


def _alias_bound_name(alias: cst.ImportAlias) -> str:
    """The name an ``import`` binds for one of its names."""
    if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
        return alias.asname.name.value
    name: cst.BaseExpression = alias.name
    while isinstance(name, cst.Attribute):
        name = name.value
    return name.value if isinstance(name, cst.Name) else ""


#: The parts of a compound statement that hold a block of their own.
_BLOCK_PARTS = (
    cst.Else,
    cst.ExceptHandler,
    cst.ExceptStarHandler,
    cst.Finally,
    cst.If,
    cst.MatchCase,
)


def _classes_by_name(tree: ast.Module) -> dict[str, list[ast.ClassDef]]:
    """Every ``class`` statement of ``tree``, at any depth, by name, in the
    order they are written."""
    found: dict[str, list[ast.ClassDef]] = {}

    def walk(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.ClassDef):
                found.setdefault(child.name, []).append(child)
            walk(child)

    walk(tree)
    return found


_Op = TypeVar("_Op", bound=Callable[..., Any])


def _checked(op: _Op, arguments: bool) -> _Op:
    @functools.wraps(op)
    def checked(self: RewriteEngine, *args: Any, **kwargs: Any) -> Any:
        if self._in_op:
            return op(self, *args, **kwargs)
        before, updated = self.module, self._updated
        companions = {
            path: (engine.module, engine._updated)
            for path, engine in self.__dict__.get("_companions", {}).items()
        }
        self._in_op = True
        try:
            result = op(self, *args, **kwargs)
            self._check_agent_edits(before, arguments=arguments)
        except BaseException:
            self.module, self._updated = before, updated
            # The other files as they were; one the op opened is read again
            # by the next op that needs it.
            opened = self.__dict__.get("_companions", {})
            for path in list(opened):
                if path in companions:
                    opened[path].module, opened[path]._updated = companions[path]
                else:
                    del opened[path]
            raise
        finally:
            self._in_op = False
        return result

    setattr(checked, "_checks_agents", "arguments" if arguments else "class")
    return cast(_Op, checked)


def _checks_agent_arguments(op: _Op) -> _Op:
    """An op of the engine that writes an ``@agent``'s arguments: the value
    it is given is the user's own, and an edit that turns a class the
    decorator took into one it refuses is refused with the decorator's
    message (`RewriteEngine._check_agent_edits`). An op refused leaves the
    engine, and the other files it was editing, as they were."""
    return _checked(op, arguments=True)


def _checks_agents(op: _Op) -> _Op:
    """An op of the engine that edits a class in another way (its ports, its
    parameters, its other decorators, a new class): it is never refused on
    account of what the decorator says of the class, which may take a second
    op to repair (a port deleted, then the template that names it); its
    reply says what the decorator says (`RewriteEngine._check_agent_edits`).
    An op that edits only a workflow's body, its signature or the imports is
    not wrapped: it changes no class the decorator reads."""
    return _checked(op, arguments=False)


class RewriteEngine:
    #: The nodes read so far with no name of their own, by their type.
    _made_counts: dict[str, int]

    def __init__(
        self,
        file_path: str,
        module: cst.Module,
        source_text: str,
        faults: tuple[SourceFault, ...] = (),
        revision: str | None = None,
    ) -> None:
        self.file_path = file_path
        self.module = module
        self.source_text = source_text
        # The syntax faults of the file when *module* is drawn from a repaired
        # text (`load_drawable_module`): what the repair cut is not read.
        self.faults = faults
        self._updated = False
        self.revision = revision or _source_revision(source_text)
        # What an op says beside its edit, which the sidecar's reply carries
        # (`diagnostic.warnings`): an @agent class it could not check, or
        # one the decorator refuses as the edit leaves it.
        self.warnings: list[dict[str, Any]] = []
        # What an op answers beside its edit, in the reply's `diagnostic`:
        # `scope`, the id of the block `create_scope` wrote.
        self.answer: dict[str, Any] = {}
        # The nodes an end was given of by an id of this engine's own drawing,
        # which has one node for a line in a loop, each with that id of its node
        # (`end_given`).
        self._named_by_id: dict[str, str] = {}
        # Whether both ports of the connection this engine wrote last are read
        # from the source: its sides and its types were compared.
        self.ends_known = False
        # The nodes of a reading that a run may not make, by their `id()`
        # (`_surely_makes`): a rule their class breaks is a warning there.
        self._doubted: dict[int, dict[str, Any]] = {}
        self._read_origins: tuple[str, Origins] | None = None
        self._read_workflows: tuple[cst.Module, list[cst.FunctionDef]] | None = None
        self._read_once: tuple[cst.Module, dict[tuple[str, int, str], Any]] | None = None
        self._call_makes: dict[str, bool | None] = {}
        # Each other file a drawing looks for a nested workflow in, read once:
        # every node asks whether its type is one.
        self._files_drawn: dict[str, RewriteEngine] = {}
        # The sidecar's `checkConnection`: a `connect` nothing is written of.
        self.dry_run = False
        # Inside an op: an op another op calls is checked with it, once.
        self._in_op = False

    def _ready_to_write(
        self,
    ) -> tuple[list[tuple["RewriteEngine", str]], dict[str, SourceFile], list[bytes]]:
        """The files the op edited, each with its new text, what is on disk of
        each, and the bytes to write: refused where one was changed since it
        was read, or where its bytes may not be written (`_encoded`)."""
        engines = ([self] if self._updated else []) + [e for e in self.changed_companions() if e is not self]
        before: dict[str, SourceFile] = {}
        for engine in engines:
            before[engine.file_path] = _read_source(engine.file_path)
            on_disk = _source_revision(before[engine.file_path].text)
            if on_disk != engine.revision:
                raise RewriteError(
                    message=(
                        CHANGED_SINCE_DRAWN
                        if engine is self
                        else _changed_meanwhile(
                            engine.file_path, " Nothing was written. Try again."
                        )
                    ),
                    diagnostic={
                        "code": "concurrent_source_modification",
                        "file": engine.file_path,
                        "expectedRevision": engine.revision,
                        "actualRevision": on_disk,
                    },
                )
        written = [(engine, engine.module.code) for engine in engines]
        data = [_encoded(before[engine.file_path], text) for engine, text in written]
        return written, before, data

    def check_writable(self) -> None:
        """What `save` refuses before it writes, with nothing written."""
        self._ready_to_write()

    def save(self) -> None:
        """Write this file and every other the op edited, all or none.

        Each is checked unchanged on disk before any is written, and each
        is written to a file beside it first; only then are they put in
        place. Should staging or putting one in place fail, or be
        interrupted, the copies are removed (every file of this save's own
        prefix, so a copy not yet recorded goes too) and those already in
        place get their old bytes back; the refusal names any it could not
        restore (`changedFiles`), for the host to undo, and an exception
        that is not an `OSError` (an interrupt) goes on as it came. What is
        left, as limits: files a second interrupt stops the restore of, an
        engine whose revision an interrupt after the last rename leaves
        stale (its next `save` refuses; a new op reads the files again),
        and the copies of a process killed outright."""
        written, before, data = self._ready_to_write()
        engines = [engine for engine, _text in written]
        # Every copy of this save begins with its own prefix: the handler
        # removes them by it, a copy made and not yet recorded too.
        copies = f"tmp{secrets.token_hex(6)}-"
        staged: list[tuple[RewriteEngine, str, str]] = []
        placed: list[RewriteEngine] = []
        # The copy being put in place, from just before its rename until it
        # is recorded in `placed`.
        renaming: tuple[RewriteEngine, str] | None = None
        try:
            for (engine, text), new in zip(written, data):
                staged.append((engine, _staged_copy(engine.file_path, new, copies), text))
            for engine, temp, _text in staged:
                renaming = (engine, temp)
                Path(temp).replace(engine.file_path)
                placed.append(engine)
                renaming = None
        except BaseException as exc:
            # One handler for an exception anywhere from the first copy to
            # the last rename: nothing in it may end it before the restore.
            if renaming is not None and renaming[0] not in placed and not isinstance(exc, OSError):
                # Interrupted at the rename: put in place if its copy is
                # gone. An OSError of the rename means it did not happen.
                try:
                    renamed = not Path(renaming[1]).exists()
                except OSError:
                    renamed = True  # cannot tell: the old bytes again harm nothing
                if renamed:
                    placed.append(renaming[0])
            for folder in dict.fromkeys(Path(engine.file_path).parent for engine in engines):
                try:
                    leftovers = list(folder.glob(f"{copies}*"))
                except OSError:
                    leftovers = []
                for leftover in leftovers:
                    try:
                        leftover.unlink(missing_ok=True)
                    except OSError:
                        pass
            unrestored = []
            for done in placed:
                try:
                    _put_in_place(done.file_path, before[done.file_path].data)
                except OSError:
                    unrestored.append(
                        {"file": done.file_path, "revision": _source_revision(done.module.code)}
                    )
            if not isinstance(exc, OSError):
                raise
            if renaming is None and not placed:
                raise RewriteError(
                    message=f"the edit could not be written: {exc}",
                    diagnostic={"code": "write_failed", "file": self.file_path},
                ) from None
            failed = renaming[0].file_path if renaming is not None else self.file_path
            raise RewriteError(
                message=f"{Path(failed).name} could not be written: {exc}",
                diagnostic={"code": "write_failed", "file": failed, "changedFiles": unrestored},
            ) from None
        for engine, _temp, text in staged:
            engine.source_text = text
            engine.revision = _source_revision(text)

    def _set_module(self, module: cst.Module) -> None:
        self.module = module
        self._updated = True

    def _resource_names(self) -> ResourceNames | None:
        """The names the file gives wfpy's resource types (`resource_names`),
        as it reads now: an edit not yet saved may have imported one. Read once
        for the module as it stands: every port of a drawing asks."""
        cached = getattr(self, "_resource_names_cache", None)
        if cached is None or cached[0] is not self.module:
            names = resource_names(self.module.code if self._updated else self.source_text)
            cached = self._resource_names_cache = (self.module, names)
        return cached[1]

    def _resolve_module_file_path(self, module_name: str) -> str:
        """Resolve a Python module to a local file path.

        Relative resolution is based on ``self.file_path`` parent package.
        Supports both module files and package ``__init__.py``.
        """

        if not module_name.strip():
            raise RewriteError(message="Module name is empty")

        module_parts = [part for part in module_name.split(".") if part]
        if not module_parts:
            raise RewriteError(message=f"Invalid module name: {module_name}")

        search_root = Path(self.file_path).resolve().parent
        while True:
            candidate = search_root.joinpath(*module_parts)
            py_file = candidate.with_suffix(".py")
            init_file = candidate / "__init__.py"
            if py_file.is_file():
                return str(py_file)
            if init_file.is_file():
                return str(init_file)
            if search_root.parent == search_root:
                break
            search_root = search_root.parent

        raise RewriteError(
            message=f"Cannot resolve module path for '{module_name}'",
            diagnostic={
                "file": self.file_path,
                "module": module_name,
            },
        )

    def _resolve_nested_workflow_candidates(self, workflow_type: str) -> list[str]:
        """Return candidate module files that may define imported workflow_type."""

        candidates: list[str] = []
        seen: set[str] = set()

        for stmt in self.module.body:
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for simple in stmt.body:
                if not isinstance(simple, cst.ImportFrom):
                    continue
                if simple.relative:
                    continue
                module_expr = simple.module
                if module_expr is None:
                    continue
                module_name = _expr_to_code(module_expr)
                if not module_name:
                    continue

                if isinstance(simple.names, cst.ImportStar):
                    try:
                        module_file = self._resolve_module_file_path(module_name)
                    except RewriteError:
                        continue
                    if module_file not in seen:
                        seen.add(module_file)
                        candidates.append(module_file)
                    continue

                imported_items: list[tuple[str, str]] = []
                for alias in simple.names:
                    if not isinstance(alias, cst.ImportAlias):
                        continue
                    imported_name = _expr_to_code(alias.name)
                    as_name = alias.asname.name.value if alias.asname and isinstance(alias.asname.name, cst.Name) else imported_name
                    if imported_name and as_name:
                        imported_items.append((imported_name, as_name))

                matching = [item for item in imported_items if item[1] == workflow_type]
                if not matching:
                    continue

                imported_name = matching[0][0]
                try:
                    module_file = self._resolve_module_file_path(module_name)
                except RewriteError:
                    continue
                if module_file not in seen:
                    seen.add(module_file)
                    candidates.append(module_file)

                if "." not in module_name:
                    parent_name = Path(self.file_path).resolve().parent.name
                    if parent_name:
                        qualified_module = f"{parent_name}.{module_name}"
                        try:
                            qualified_file = self._resolve_module_file_path(qualified_module)
                        except RewriteError:
                            qualified_file = ""
                        if qualified_file and qualified_file not in seen:
                            seen.add(qualified_file)
                            candidates.append(qualified_file)

                del imported_name

        return candidates

    def _resolve_nested_workflow_graph(
        self,
        workflow_type: str,
        visited_workflows: set[str] | None = None,
    ) -> dict[str, Any]:
        """Resolve a workflow declared in another module and export its graph recursively."""

        visited = visited_workflows if visited_workflows is not None else set()

        module_files = self._resolve_nested_workflow_candidates(workflow_type)
        for module_file in module_files:
            # Drawn, not edited: a nested file with a syntax fault is read
            # from its repaired text, and its graph says what was repaired.
            try:
                if module_file not in self._files_drawn:
                    self._files_drawn[module_file] = engine_to_draw(module_file)
            except cst.ParserSyntaxError as refused:
                return unparsed_file_graph(module_file, workflow_type, refused=refused)
            nested_engine = self._files_drawn[module_file]
            if workflow_type in visited:
                return {
                    "workflow": workflow_type,
                    "nodes": [],
                    "edges": [],
                    "children": [],
                    "file": module_file,
                    "recursiveRef": True,
                }
            next_visited = set(visited)
            next_visited.add(workflow_type)
            try:
                nested_graph = nested_engine.export_workflow_graph(
                    workflow=workflow_type,
                    include_nested=True,
                    _visited_workflows=next_visited,
                )
            except RewriteError:
                continue
            mark_faults(
                nested_graph, nested_engine.faults, module_file, nested_engine.source_text
            )
            return nested_graph

        raise RewriteError(
            message=f"Nested workflow '{workflow_type}' is not imported in this module",
            diagnostic={
                "file": self.file_path,
                "workflow": workflow_type,
            },
        )

    # ── Helpers ──────────────────────────────────────────────────────────

    def _first_non_docstring_index(self, body: list[cst.BaseStatement]) -> int:
        if not body:
            return 0
        first = body[0]
        if isinstance(first, cst.SimpleStatementLine) and len(first.body) == 1:
            expr = first.body[0]
            if m.matches(expr, m.Expr(value=m.SimpleString())):
                return 1
        return 0

    def _connects(self, fn: cst.FunctionDef) -> _IsConnect:
        """Whether a part of workflow `fn` is a call of wfpy's `connect`, by
        whatever name the file has for it: asked by every edit that reads a
        connection, as the drawing asks it (`_callee`)."""
        reader = self._unread_reader()
        line = reader.line_of(fn.name.value) or self._line_of(fn.name) or 0
        return lambda part: isinstance(part, cst.Call) and reader.is_connect(part.func, line)

    def _unread_names(self, fn: cst.FunctionDef) -> _Unread:
        """Whether names are some that workflow `fn` binds and no part of it
        reads: the body is read for it where a line keeps a connection."""
        found: list[frozenset[str]] = []

        def unread(names: list[str]) -> bool:
            if names and not found:
                found.append(self._names_nobody_reads(fn))
            return not names or found[0].issuperset(names)

        return unread

    @staticmethod
    def _names_nobody_reads(fn: cst.FunctionDef) -> frozenset[str]:
        read: set[str] = set()

        class _Reads(cst.CSTVisitor):
            def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:
                return not isinstance(node.target, cst.Name)

            def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
                if node.value is not None:
                    node.value.visit(self)
                return False

            def visit_Name(self, node: cst.Name) -> None:
                read.add(node.value)

        fn.body.visit(_Reads())
        return frozenset(locals_of(fn) - read)

    def _find_insert_index(
        self, body: list[cst.BaseStatement], kind: str, connects: _IsConnect | None = None
    ) -> int:
        from wfpy._connect_calls import calls_in

        first_idx = self._first_non_docstring_index(body)
        last_assign = -1
        last_connect = -1
        for idx, stmt in enumerate(body):
            if isinstance(stmt, cst.SimpleStatementLine):
                for s in stmt.body:
                    if m.matches(s, m.Assign()):
                        last_assign = idx
                    if connects is not None and not isinstance(s, cst.Return):
                        if any(connects(called.written) for called in calls_in(s)):
                            last_connect = idx
        if kind == "connect":
            if last_connect >= 0:
                return last_connect + 1
            if last_assign >= 0:
                return last_assign + 1
            return first_idx
        if last_assign >= 0:
            return last_assign + 1
        return first_idx

    def _with_line(
        self, body: Sequence[cst.BaseStatement], at: int, line: cst.SimpleStatementLine
    ) -> tuple[list[cst.BaseStatement], cst.SimpleStatementLine]:
        """The lines of `body` with `line` at `at`, in place of a `pass`, and that
        line as it is there: it may have the comments of the `pass`."""
        lines = self._strip_placeholder_pass([*body[:at], line, *body[at:]])
        return lines, next(
            one
            for one in lines
            if isinstance(one, cst.SimpleStatementLine) and one.body[0] is line.body[0]
        )

    def _strip_placeholder_pass(self, body: list[cst.BaseStatement]) -> list[cst.BaseStatement]:
        """The lines of `body` without its first `pass`, whose comments go above
        the next line, or else above the one before it."""
        if len(body) <= 1:
            return body
        for place, stmt in enumerate(body):
            if (
                isinstance(stmt, cst.SimpleStatementLine)
                and len(stmt.body) == 1
                and isinstance(stmt.body[0], cst.Pass)
            ):
                left = [*body[:place], *body[place + 1 :]]
                if said := comments_of(stmt):
                    at = min(place, len(left) - 1)
                    near: Any = left[at]
                    left[at] = near.with_changes(leading_lines=[*said, *near.leading_lines])
                return left
        return body

    def _insert_statement(
        self,
        body: list[cst.BaseStatement],
        stmt: cst.BaseStatement,
        kind: str,
    ) -> list[cst.BaseStatement]:
        idx = self._find_insert_index(body, kind)
        updated = body[:idx] + [stmt] + body[idx:]
        return self._strip_placeholder_pass(updated)

    def _reading(
        self,
        fn: cst.FunctionDef,
        names: Iterable[str],
        *,
        nodes: Iterable[str] = (),
        proves: bool = True,
    ) -> Reading:
        """The ways through the body of workflow `fn` for `names`
        (`_sure_names`). A parameter is bound from the start."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        return Reading(
            body,
            sorted(names),
            _param_names(fn),
            self._origins(),
            nodes=nodes,
            makes=self._makes_node,
            proves=proves,
        )

    def _makes_node(self, callee: cst.BaseExpression) -> bool | None:
        """`_unread_blocks`' word on a call, each callee asked once."""
        said = _expr_to_code(callee)
        if said not in self._call_makes:
            self._call_makes[said] = self._unread_reader().makes_node(callee)[0]
        return self._call_makes[said]

    @staticmethod
    def _as_nodes(reads: Sequence[cst.BaseExpression], names: Iterable[str]) -> frozenset[str]:
        """Those of `names` that `reads` reads a port of (`x.Out`, not
        `x.get()`), and so are to hold a node."""
        found: set[str] = set()

        class _Ports(cst.CSTVisitor):
            def visit_Call(self, node: cst.Call) -> bool:
                if isinstance(node.func, cst.Attribute):
                    node.func.value.visit(self)
                for arg in node.args:
                    arg.visit(self)
                return False

            def visit_Attribute(self, node: cst.Attribute) -> None:
                if isinstance(node.value, cst.Name):
                    found.add(node.value.value)

        for expr in reads:
            expr.visit(_Ports())
        return frozenset(found.intersection(names))

    def _once(self, what: str, fn: cst.FunctionDef, name: str, read: Callable[[], Any]) -> Any:
        """What `read` says of `name` in `fn`, a function of the module as it is,
        read once: it goes through the whole body, and an edit asks it at each
        call in the body."""
        if self._read_once is None or self._read_once[0] is not self.module:
            self._read_once = (self.module, {})
        kept, key = self._read_once[1], (what, id(fn), name)
        if key not in kept:
            kept[key] = (fn, read())  # `fn` too: its `id` is no other's while it is kept
        return kept[key][1]

    def _locals_of(self, fn: cst.FunctionDef) -> set[str]:
        """`locals_of` of `fn`, a function of the module as it is."""
        names: set[str] = self._once("locals", fn, "", lambda: locals_of(fn))
        return names

    def _given_two(self, name: str) -> bool:
        """`ProjectIndex.given_two`, of a name of this file's module."""
        return bool(self._project().given_two(Path(self.file_path), name))

    def _origins(self) -> Origins:
        """Where the names of the file come from, as it was read: a line an
        edit writes changes nothing of it."""
        if self._read_origins is None or self._read_origins[0] is not self.source_text:
            self._read_origins = (self.source_text, Origins(self.module))
            self._call_makes = {}
        return self._read_origins[1]

    def _local_reads(
        self, fn: cst.FunctionDef, reads: Sequence[cst.BaseExpression]
    ) -> list[str]:
        """The names `reads` reads that workflow `fn` binds itself, but one it
        or a function in it declares `global` or `nonlocal`: a call may bind
        it, which is not read."""
        local = locals_of(fn) - _declared_outer(fn)
        names = dict.fromkeys(name for expr in reads for name in _free_names(expr))
        return [name for name in names if name in local]

    def _place(
        self,
        fn: cst.FunctionDef,
        blocks: Sequence[cst.IndentedBlock],
        kind: str,
        reads: Sequence[cst.BaseExpression],
    ) -> tuple[cst.IndentedBlock, int] | None:
        """Where a new statement that reads `reads` goes, as one of `blocks`,
        blocks of workflow `fn`, and an index in it: where one of its `kind`
        goes by the look of the block (`_find_insert_index`), and below every
        statement of the block that binds a name it reads. Where a name is not
        sure to be bound there (`_sure_names`), the nearest place where every
        name is, in the first of `blocks` that has one, but never above a
        statement that may give a name another node: the drawing's is the last.
        Where none has, the first place where every name can be, which
        `_warn_in_doubt` says once the line is written. None where no run has
        them all in one place."""
        names = self._local_reads(fn, reads)
        connects = self._connects(fn)
        looks = [
            (block, self._find_insert_index(list(block.body), kind, connects)) for block in blocks
        ]
        if not names:
            return looks[0]
        # `made[1]` is there once the lines that fill `made` have run.
        filled = {id(block): _last_filling(block, reads, connects) for block in blocks}
        places: list[tuple[cst.IndentedBlock, int]] = []
        for block, look in looks:
            first = self._first_non_docstring_index(list(block.body))
            below = filled[id(block)]
            for index, stmt in enumerate(block.body):
                if index >= below and not bound_in(stmt).isdisjoint(names):
                    below = index + 1
            at = max(look, below)
            tried = (at, below, *range(at + 1, len(block.body) + 1), *range(at - 1, first - 1, -1))
            places.extend((block, index) for index in dict.fromkeys(tried) if index >= first)
        # A name that never holds a node (`x = 3`) is connected as written.
        for nodes in self._as_nodes(reads, names), frozenset[str]():
            reading = self._reading(fn, names, nodes=nodes)
            possible = [at for at in places if reading.possible(reading.at(*at))]
            # Above the last statement that gives a name its node, the name is
            # another node's.
            lasts = {
                id(block): max(filled[id(block)], self._last_making(block, names, nodes))
                for block in blocks
            }
            possible.sort(key=lambda at: at[1] < lasts[id(at[0])])
            for block, index in possible:
                if index >= lasts[id(block)] and reading.sure(reading.at(block, index)):
                    return block, index
            # None is sure: above a line that uses a name again, if one can be.
            possible.sort(
                key=lambda at: (
                    at[1] < lasts[id(at[0])],
                    len(_binding(at[0].body[lasts[id(at[0])] : at[1]], names)),
                )
            )
            for block, index in possible:
                if not any(
                    doubt.kind == "later"
                    for name in names
                    for doubt in self._doubts(fn, name, block, index, nodes)
                ):
                    return block, index
            if possible:
                return possible[0]
        return None

    def _last_making(
        self, block: cst.IndentedBlock, names: Sequence[str], nodes: frozenset[str]
    ) -> int:
        """The index below the last statement of `block` that may leave a node
        of its own in one of `names` (a value, for one not in `nodes`): 0
        where none does."""
        origins = self._origins()
        for index in range(len(block.body) - 1, -1, -1):
            stmt = block.body[index]
            own = bound_in(stmt).intersection(names)
            if not own:
                continue
            alone = Reading(
                cst.IndentedBlock([stmt]),
                sorted(own),
                (),
                origins,
                nodes=nodes,
                makes=self._makes_node,
            )
            if any(name in way for way in alone.behind(stmt) for name in own):
                return index + 1
        return 0

    def _doubts(
        self,
        fn: cst.FunctionDef,
        name: str,
        block: cst.IndentedBlock,
        index: int,
        nodes: frozenset[str],
    ) -> list[Doubt]:
        """Why `name` may not be bound at `index` of `block`, a block of
        workflow `fn`: one reason, or none where it is sure to be."""
        for holds_node in nodes.intersection([name]), frozenset[str]():
            reading = self._reading(fn, [name], nodes=holds_node)
            ways = reading.at(block, index)
            if reading.sure(ways):
                return []
            if reading.possible(ways):
                return [doubt_at(reading, block, index)]
        return []

    def _warn_in_doubt(
        self,
        workflow: str | None,
        stmt: cst.CSTNode,
        reads: Sequence[cst.BaseExpression],
        did: str,
        *,
        only: Iterable[str] | None = None,
    ) -> None:
        """Say of each name `reads` reads that it may not be bound at `stmt`, a
        line this op wrote, where a block above may not run: the line is
        written, as the drawing shows the node of a run in which it did.
        `did` is what the op did ("Connected"); `only`, the names asked."""
        fn, body = self._get_workflow_body(workflow)
        place = place_of(body, stmt)
        if place is None:
            return
        names = self._local_reads(fn, reads)
        for name in names:
            if only is not None and name not in only:
                continue
            for doubt in self._doubts(fn, name, *place, self._as_nodes(reads, names)):
                line = self._line_of(doubt.node) if doubt.kind != "later" else None
                self._warn(doubt.said(self._said(did), name, line), name, line)

    def _warn(self, message: str, name: str, line: int | None) -> None:
        self.warnings.append({
            "code": "node_not_sure",
            "message": message,
            "name": name,
            **({"line": line} if line is not None else {}),
        })

    def _said(self, did: str) -> str:
        return "Can be connected" if self.dry_run and did == "Connected" else did

    def _refuse_no_place(
        self,
        fn: cst.FunctionDef,
        block: cst.IndentedBlock,
        reads: Sequence[cst.BaseExpression],
        refused: str | None = None,
    ) -> NoReturn:
        """Refuse a line that reads `reads` where no place of `block`, a block
        of workflow `fn`, has every name (`_place`): what makes one never
        runs, or no run has them all in one place. `refused` is what was not
        done where the line is no connection ("Not moved")."""
        names = self._local_reads(fn, reads)
        lines = self._names_bound_in(fn)
        never = [name for name in names if not self._reading(fn, [name]).ever(name)]
        alone = [n for n in names if self._place(fn, [block], "node", [cst.Name(n)]) is None]
        name = (never or alone or names)[0]
        at = f" (line {lines[name]})" if lines.get(name) is not None else ""
        after = f"after line {lines[name]}" if at else "right after it"
        below = f"below line {lines[name]}" if at else "at the end"
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        up = f"Move the line that makes '{name}' up in the file, then try again."
        if never:
            why = (
                f"what makes it never runs{at}"
                if name in bound_in(fn.body)
                else f"the code only gives its type{at}"
            )
            if refused is None:
                message = f"'{name}' cannot be connected: {why}. "
            else:
                message = f"{refused}: it uses '{name}', and {why}. "
            message += up if name in bound_in(fn.body) else "Make it in the file, then try again."
        elif refused is not None and self._place(fn, [body], "node", [cst.Name(name)]) is not None:
            message = f"{refused}: it uses '{name}', which the code makes elsewhere{at}. {up}"
        elif refused is not None:
            message = (
                f"{refused}: '{name}' is gone {below}, where the code ends or drops it. "
                f"Write it in the file, right below what makes '{name}'."
            )
        elif alone:
            message = (
                f"'{name}' cannot be connected: {after} the code ends or drops it. "
                f"Write the connection in the file, right below what makes '{name}'."
            )
        else:
            both = " and ".join(f"'{n}'" for n in names)
            message = (
                f"{both} cannot be connected: no place in the code has both. "
                "Make both in one place in the file, then try again."
            )
        line = lines.get(name)
        raise RewriteError(
            message=message,
            diagnostic={
                "code": "node_not_sure",
                "name": name,
                **({"line": line} if line is not None else {}),
            },
        )

    def _below_their_nodes(
        self, workflow: str | None, moved: set[str], refused: str, did: str
    ) -> None:
        """Put each `connect()` of the workflow that stands above a node of
        `moved`, which this op put further down, below it, where a new one
        goes (`_place`). Another line that reads such a node above it is not
        moved, since what it does is not known: the edit is refused where that
        line always runs, for the file would fail, and says so
        (`warnings`) where it may not. So is a connection that would come below
        a line that uses the name of its other node again."""
        fn, body = self._get_workflow_body(workflow)
        lifted: list[cst.BaseStatement] = []
        left: list[tuple[Missed, bool]] = []
        connects, unread = self._connects(fn), self._unread_names(fn)
        # One reading a name: a line may read two, and all of its own are asked.
        for name in sorted(moved):
            reading = self._reading(fn, [name], proves=False)
            for found in reading.missed:
                own = any(found.stmt is stmt for stmt in body.body)
                if own and found.by is None and _only_connects(found.stmt, connects, unread):
                    if not any(found.stmt is stmt for stmt in lifted):
                        lifted.append(found.stmt)
                else:
                    sure = found.by is None and surely_runs(reading, found.stmt)
                    left.append((found, sure))
        lifted.sort(key=lambda up: next(i for i, stmt in enumerate(body.body) if stmt is up))
        written: list[tuple[cst.BaseStatement, list[cst.BaseExpression]]] = []
        passed: list[tuple[cst.BaseStatement, str]] = []
        for stmt in lifted:
            stood = next(i for i, own in enumerate(body.body) if own is stmt)
            kept = body.with_changes(body=[own for own in body.body if own is not stmt])
            without = fn.with_changes(body=kept)
            ends = _only_connects(stmt, connects, unread) or []
            place = self._place(without, [kept], "connect", ends)
            if place is None:
                self._refuse_no_place(without, kept, ends, refused)
            at = place[1]
            others = [name for name in self._local_reads(fn, ends) if name not in moved]
            passed += _binding(kept.body[stood:at], others)
            lines = [*kept.body[:at], stmt, *kept.body[at:]]
            fn, body = without, kept.with_changes(body=lines)
            fn = fn.with_changes(body=body)
            written.append((stmt, ends))
        for found, sure in left:
            if not sure:
                continue
            text = self.module.code_for_node(found.stmt.with_changes(leading_lines=[])).strip()
            text = text.splitlines()[0]
            text = text if len(text) <= 40 else f"{text[:37]}..."
            raise RewriteError(
                message=(
                    f"{refused}: '{text}' uses '{found.name}', and would be above it. "
                    f"Put that line below '{found.name}' in the file, then try again."
                ),
                diagnostic={"code": "node_not_sure", "name": found.name},
            )
        self._replace_node(self._get_workflow_body(workflow)[0], fn)
        for stmt, ends in written:
            self._warn_in_doubt(workflow, stmt, ends, did, only=moved)
        for user, name in passed:
            line = self._line_of(user)
            self._warn(Doubt("again", word_of(user), user).said(did, name, line), name, line)
        for found, _sure in left:
            line = self._line_of(found.stmt)
            where = f"line {line}" if line is not None else "a line above"
            self._warn(
                f"{did}, but {where} uses '{found.name}' above where it is made now. "
                "If that line runs, it fails.",
                found.name,
                line,
            )

    def _is_workflow_def(self, fn: cst.FunctionDef) -> bool:
        for dec in fn.decorators:
            target = dec.decorator
            if m.matches(target, m.Name("workflow")):
                return True
            if m.matches(target, m.Attribute(value=m.Name("wfpy"), attr=m.Name("workflow"))):
                return True
            if m.matches(target, m.Call(func=m.Name("workflow"))):
                return True
            if m.matches(target, m.Call(func=m.Attribute(value=m.Name("wfpy"), attr=m.Name("workflow")))):
                return True
        return False

    def _find_workflow_def(
        self,
        workflow_name: str | None,
    ) -> tuple[cst.FunctionDef, cst.IndentedBlock, list[cst.FunctionDef]]:
        if workflow_name is None:
            fn, body = self._get_workflow_body(None)
            return fn, body, []

        def visit_block(
            block: Sequence[cst.BaseStatement],
            parents: list[cst.FunctionDef],
        ) -> tuple[cst.FunctionDef, cst.IndentedBlock, list[cst.FunctionDef]] | None:
            for stmt in block:
                if not isinstance(stmt, cst.FunctionDef):
                    continue
                next_parents = parents + [stmt]
                if stmt.name.value == workflow_name and self._is_workflow_def(stmt):
                    body = stmt.body
                    if isinstance(body, cst.IndentedBlock):
                        return stmt, body, parents
                body = stmt.body
                if isinstance(body, cst.IndentedBlock):
                    nested = visit_block(body.body, next_parents)
                    if nested is not None:
                        return nested
            return None

        resolved = visit_block(self.module.body, [])
        if resolved is not None:
            return resolved

        raise RewriteError(
            message="Workflow function not found",
            diagnostic={"file": self.file_path, "workflow": workflow_name},
        )

    def _helper_default_parameters(self, fn: cst.FunctionDef) -> list[dict[str, Any]]:
        parameters: list[dict[str, Any]] = []
        positional_params = [*fn.params.posonly_params, *fn.params.params]
        for param in [*positional_params, *fn.params.kwonly_params]:
            if param.default is None:
                continue
            parameters.append(
                {
                    "name": param.name.value,
                    "value": self._resolve_expr_code(param.default),
                }
            )
        return parameters

    def _nested_workflow_defs(self, workflow_name: str) -> list[cst.FunctionDef]:
        """Every `@workflow def <workflow_name>` inside a function: what a
        factory (`def make(...): @workflow def name(): ...; return name`)
        builds, in source order."""
        found: list[cst.FunctionDef] = []

        def visit(block: Sequence[cst.BaseStatement], depth: int) -> None:
            for stmt in block:
                if isinstance(stmt, cst.FunctionDef):
                    if depth > 0 and stmt.name.value == workflow_name and self._is_workflow_def(stmt):
                        found.append(stmt)
                    if isinstance(stmt.body, cst.IndentedBlock):
                        visit(stmt.body.body, depth + 1)
                    continue
                for child in self._child_blocks(stmt):
                    visit(child.body, depth)

        visit(self.module.body, 0)
        return found

    def _resolve_workflow_def(self, workflow_name: str | None) -> cst.FunctionDef:
        """The def an op addressed to workflow `workflow_name` edits.

        A module-level `@workflow def` of that name first; else the
        `@workflow def` of that name a factory defines (the module-level
        function of the same name is then the factory, whose own body holds
        no nodes); else, as before, a module-level function of that name.
        With no name, the first module-level `@workflow def`.
        """
        top_level = [stmt for stmt in self.module.body if isinstance(stmt, cst.FunctionDef)]
        if workflow_name is None:
            for fn in top_level:
                if self._is_workflow_def(fn):
                    return fn
            if top_level:
                return top_level[0]
        else:
            for fn in top_level:
                if fn.name.value == workflow_name and self._is_workflow_def(fn):
                    return fn
            nested = self._nested_workflow_defs(workflow_name)
            if nested:
                return nested[0]
            for fn in top_level:
                if fn.name.value == workflow_name:
                    return fn
        raise RewriteError(
            message="Workflow function not found",
            diagnostic={"file": self.file_path, **({"workflow": workflow_name} if workflow_name else {})},
        )

    def _get_workflow_body(self, workflow_name: str | None) -> tuple[cst.FunctionDef, cst.IndentedBlock]:
        fn = self._resolve_workflow_def(workflow_name)
        body = fn.body
        if isinstance(body, cst.IndentedBlock):
            return fn, body
        raise RewriteError(
            message="Workflow function body not found",
            diagnostic={"file": self.file_path},
        )

    def _replace_node(self, target: cst.CSTNode, replacement: cst.CSTNode) -> None:
        """Put `replacement` where `target`, a node of this module, is."""
        if target is replacement:
            return
        replacer = _ReplaceNode(target, replacement)
        updated = self.module.visit(replacer)
        if not replacer.done:
            raise RewriteError(
                message="internal: the edited definition is no longer in the module",
                diagnostic={"file": self.file_path, "code": "internal_error"},
            )
        self._set_module(updated)

    def _edit_workflow(self, fn: cst.FunctionDef, transformer: cst.CSTTransformer) -> None:
        """Run `transformer` on workflow def `fn` (that node) and put the result back."""
        updated = fn.visit(transformer)
        if not isinstance(updated, cst.FunctionDef):
            raise RewriteError(message="internal: a workflow edit removed the workflow")
        self._replace_node(fn, updated)

    def _positions_of(self, node: cst.CSTNode) -> Any:
        """Code range of `node` (a node of this module), or None."""
        positions = self._source_positions()
        return positions.get(node) if positions else None

    def _line_of(self, node: cst.CSTNode) -> int | None:
        found = self._positions_of(node)
        return int(found.start.line) if found is not None else None

    def _line_after(self, node: cst.CSTNode) -> int | None:
        """The first line past `node` (a node of this module)."""
        found = self._positions_of(node)
        return int(found.end.line) + 1 if found is not None else None

    def _resolve_expr_code(
        self,
        expr: cst.BaseExpression,
        bindings: dict[str, str] | None = None,
    ) -> str:
        if bindings and isinstance(expr, cst.Name) and expr.value in bindings:
            return bindings[expr.value]
        return _expr_to_code(expr)

    def _made_by(self, node: dict[str, Any], call: cst.Call, *, read: bool = True) -> None:
        """Keep the call that made `node` (a node of the static export) for
        what the export reads of it later (`_variadic_entries`); `read`
        False where its text is not the workflow's (a helper's call)."""
        calls: dict[int, tuple[dict[str, Any], cst.Call, bool]] = self.__dict__.setdefault(
            "_node_calls", {}
        )
        calls[id(node)] = (node, call, read)

    def _call_of(self, node: dict[str, Any]) -> tuple[cst.Call, bool] | None:
        kept = self.__dict__.get("_node_calls", {}).get(id(node))
        return (kept[1], kept[2]) if kept is not None and kept[0] is node else None

    def _variadic_entries(
        self, index: Any, defined: Any, ref: str, node: dict[str, Any]
    ) -> list[dict[str, Any]]:
        """A workflow node's `*rest` and `**extra`, as the runtime's export
        says them (`_graph_export._workflow_parameter_entries`) less the
        value, which only a run knows: the call's text of the arguments
        each takes (`_source_text.variadic_expressions`)."""
        import ast

        from wfpy._source_text import signature_from_ast, variadic_expressions

        kept = self._call_of(node)
        if kept is None or defined is None or defined[0] != "workflow" or "(" in ref:
            return []
        call, read = kept
        made = index.definition_node(defined[1])
        if not isinstance(made, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        signature = signature_from_ast(made.args)
        # The call's text as the file has it, its later lines at the file's
        # columns (`code_for_node` would write them at the block's own
        # indentation): the runtime's reading of the file gives the same.
        place = self._positions_of(call)
        if place is None:
            return []
        lines = self.module.code.splitlines(keepends=True)
        if place.end.line > len(lines):
            return []
        first, last = place.start.line - 1, place.end.line - 1
        if first == last:
            written = lines[first][place.start.column : place.end.column]
        else:
            written = (
                lines[first][place.start.column :]
                + "".join(lines[first + 1 : last])
                + lines[last][: place.end.column]
            )
        try:
            parsed = ast.parse(written, mode="eval").body
        except SyntaxError:
            return []
        if not isinstance(parsed, ast.Call):
            return []
        spread = variadic_expressions(signature, (written, parsed)) if read else {}
        entries: list[dict[str, Any]] = []
        for p in signature.parameters.values():
            if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD):
                continue
            positional = p.kind is p.VAR_POSITIONAL
            entry: dict[str, Any] = {
                "name": p.name,
                "variadic": "positional" if positional else "keyword",
                "type": "tuple" if positional else "dict",
            }
            if p.name in spread:
                entry["expression"] = spread[p.name]
            entries.append(entry)
        return entries

    def _made_name(self, callee: str) -> str:
        """The name the runtime gives the next node made by ``callee`` when
        the body binds it to no name (`graph.register_actor`): its class's
        name in lower case, numbered by the nodes of that class made before
        it in the workflow's build. Counted for every node the export reads,
        in the order of the source (`_made_counts`, set by the export)."""
        kind = callee.rsplit(".", 1)[-1].split("(")[0].strip()
        counts: dict[str, int] = self.__dict__.setdefault("_made_counts", {})
        seen = counts.get(kind, 0)
        counts[kind] = seen + 1
        return f"{kind.lower()}_{seen}" if seen else kind.lower()

    def _read_loop_header(self, stmt: cst.For, into: _Body) -> None:
        """A `for` of the body: the nodes a list or tuple it goes through
        makes (`for x in [Up()]:`), and its target, which holds the last
        item after it (the body is not read: its names are the flow's that
        `_node_names` says the reading does not follow). A target over
        anything else stands for no node known here."""
        into.read, into.at = set(), stmt
        self._read_connects(stmt.iter, stmt, into)
        last = self._last_of_a_list(stmt.iter, into)
        self._read_the_rest(stmt.iter, into)
        flow = into.flow
        assigned = cst.Assign(targets=[cst.AssignTarget(stmt.target)], value=cst.Name("_"))
        for name in _names_bound(assigned):
            flow.unbind(name)
        place = into.place(stmt)
        if last is not None and isinstance(stmt.target, cst.Name) and place is not None:
            flow.bind(stmt.target.value, last)
            flow.followed_loops.add(place[0])

    # ── Python's own `if` and `for` in a workflow's body ──────────────

    def _read_if(self, stmt: cst.If, into: _Body) -> bool:
        """An `if` of the workflow's body: each of its parts, read as the body's
        own lines are, from where the body is above it. Whether no part goes
        on below it."""
        flow, ways, line = into.flow, into.flow.ways, (into.place(stmt) or (0,))[0]
        ways.blocks.add(line)
        # Each part, with its condition; with no `else:`, the way that builds none.
        parts: list[tuple[cst.BaseExpression | None, cst.BaseSuite | None]] = []
        part: cst.If | cst.Else | None = stmt
        while isinstance(part, cst.If):
            parts.append((part.test, part.body))
            part = part.orelse
        parts.append((None, part.body if part is not None else None))
        choice, counts, asked = ways.choose(line), dict(self._made_counts), flow.state()
        ends: list[State] = []
        counted: list[dict[str, int]] = []
        for number, (test, body) in enumerate(parts):
            flow.go_on(asked)
            if test is not None:
                self._read_header(test, into)
                self._read_the_rest(test, into)
                asked = flow.state()
            ways.when = {**asked.when, choice: frozenset({number})}
            self._made_counts = dict(counts)
            if body is None or not self._read_part(body, into):
                ends.append(flow.state())
            counted.append(self._made_counts)
        self._count_on(counted, ways)
        flow.go_on(*(ends or [asked]))
        ways.forget(choice, len(parts))
        return not ends

    def _read_for(self, stmt: cst.For, into: _Body) -> bool:
        """A `for` of the workflow's body, drawn once: its body makes each of
        its nodes once, and is read for each item where the header says them
        (`for x in (a, b):`), for the connections of each. Whether nothing
        goes on below it."""
        flow, ways, line = into.flow, into.flow.ways, (into.place(stmt) or (0,))[0]
        ways.blocks.add(line)
        self._read_header(stmt.iter, into)
        items = self._items_of(stmt.iter, into)
        self._read_the_rest(stmt.iter, into)
        above, choice, counts = flow.state(), ways.choose(line), dict(self._made_counts)
        loop, times = Loop(line), ways.times()
        ways.loops.append(loop)
        ways.when = {**above.when, choice: frozenset({1})}
        ends: list[State] = []
        for item in items.each:
            if loop.again:
                flow.helped[0] += 1
                if flow.helped[0] > MOST_HELPER_CALLS:
                    if writes := self._unread_reader().block(stmt, line):
                        self._say_not_read("for", line, writes, stmt, flow)
                    break
            ways.next_turn(times)
            for name in _names_bound(_bound_to(stmt.target)):
                flow.unbind(name)
            _give_to(stmt.target, item, flow)
            goes_on = not self._read_part(stmt.body, into)
            ends, loop.continues = [*loop.continues, *([flow.state()] if goes_on else [])], []
            loop.again = True
            if not ends:
                break
            flow.go_on(*ends)
        ways.loops.pop()
        once = isinstance(stmt.iter, (cst.List, cst.Tuple)) and len(stmt.iter.elements) == 1
        if not items.whole and not once:
            turned = flow.state().names
            ways.turned |= {
                name
                for name in (*flow.env, *flow.either)
                if _nodes_in(turned, name) - _nodes_in(above.names, name) - loop.made
            }
        self._count_on([counts, self._made_counts], ways)
        if not items.surely:
            ends.append(above._replace(when={**above.when, choice: frozenset({0})}))
        below = [*ends, *loop.breaks]
        if stmt.orelse is not None:
            flow.go_on(*(ends or [above]))
            goes_on = not self._read_part(stmt.orelse.body, into)
            below = [*([flow.state()] if goes_on and ends else []), *loop.breaks]
        flow.go_on(*(below or [above]))
        ways.forget(choice, 2)
        return not below

    def _count_on(self, counted: list[dict[str, int]], ways: Ways) -> None:
        """Go on with the numbers of the nodes made with no name, `counted` on
        each way: the most. For a type they differ in, no way says the next."""
        kinds = {kind for counts in counted for kind in counts}
        most = {kind: max(counts.get(kind, 0) for counts in counted) for kind in kinds}
        ways.uncounted |= {
            kind for kind in kinds if any(counts.get(kind, 0) != most[kind] for counts in counted)
        }
        self._made_counts = most

    def _read_part(self, body: cst.BaseSuite, into: _Body) -> bool:
        """A part of a block, on the line of its header too; whether no line
        below the block is come to from it."""
        if isinstance(body, cst.SimpleStatementSuite):
            body = cst.IndentedBlock(body=[cst.SimpleStatementLine(body=body.body)])
        into.flow.ways.depth += 1
        try:
            return self._read_body(cast(cst.IndentedBlock, body), into)
        finally:
            into.flow.ways.depth -= 1

    def _read_header(self, asked: cst.BaseExpression, into: _Body) -> None:
        """What the header of a block binds (`:=`) and connects."""
        into.read, into.at = set(), asked
        for name in into.flow.fact(_names_bound_inside, asked):
            into.flow.unbind(name)
            into.flow.other.add(name)
        self._read_connects(asked, asked, into)

    def _items_of(self, value: cst.BaseExpression, into: _Body) -> _Items:
        """What the target of a `for` over `value` holds: each item of a list
        or a tuple written there, a node it makes put in the drawing, by
        `enumerate` and `zip` too; no node over `range` and over what the
        workflow is given; over anything else, what only a run says."""
        unknown = _Items([_Held(lost=True)], False, False)
        if isinstance(value, (cst.List, cst.Tuple)):
            if not all(isinstance(element, cst.Element) for element in value.elements):
                return unknown
            held = [self._held_by(e.value, into, kept=True) for e in value.elements]
            held = [_Held(lost=True) if item.unknown else item for item in held]
            if all(item == held[0] for item in held):
                return _Items(held[:1] or [_Held()], False, bool(held))
            return _Items(held, True, True)
        if isinstance(value, cst.Name) and self._is_given(value.value, into):
            return _Items([_Held()], False, False)
        if not isinstance(value, cst.Call) or not isinstance(value.func, cst.Name):
            return unknown
        name, given = value.func.value, [arg.value for arg in value.args if not arg.star]
        reader = self._unread_reader()
        own = name in into.names(self) or reader.index.binding(reader.file, name) is not None
        if own or not given or len(given) != len(value.args):
            return unknown
        if name == "range":
            try:
                surely = bool(range(*(ast.literal_eval(_expr_to_code(one)) for one in given)))
            except (ValueError, TypeError, SyntaxError):
                surely = False
            return _Items([_Held()], False, surely)
        if name == "enumerate":
            of = self._items_of(given[0], into)
            return of._replace(each=[_Held(items=(_Held(), item)) for item in of.each])
        if name == "zip":
            zipped = [self._items_of(one, into) for one in given]
            turns = min((len(of.each) for of in zipped if of.whole), default=1)
            rows = zip(*(of.each if of.whole else of.each * turns for of in zipped))
            whole, surely = any(of.whole for of in zipped), all(of.surely for of in zipped)
            return _Items([_Held(items=row) for row in rows], whole, surely)
        return unknown

    def _is_given(self, name: str, into: _Body) -> bool:
        """Whether `name` is a parameter of the workflow that its body binds to
        nothing else: what a workflow is given is no node."""
        from wfpy._connect_calls import times_bound

        facts = self._body_names(into.fn)
        return (
            into.fn is not None
            and name in _parameters_of(into.fn)
            and times_bound(facts.function, name) <= 1
        )

    def _last_of_a_list(self, items: cst.BaseExpression, into: _Body) -> int | None:
        """The node that is the last item of what a `for` goes through, where
        that is a list or a tuple written there, with the nodes it makes put
        in the drawing."""
        if not isinstance(items, (cst.List, cst.Tuple)) or not items.elements:
            return None
        if not all(isinstance(element, cst.Element) for element in items.elements):
            return None
        last: int | None = None
        for element in items.elements:
            value = element.value
            if isinstance(value, cst.Call):
                last = self._read_call(value, into, kept=True).key
            elif isinstance(value, cst.Name):
                last = into.flow.lookup(value.value)
            else:
                last = None
        return last

    def _note_unread_block(
        self,
        stmt: cst.CSTNode,
        flow: _Flow,
        place: tuple[int, int | None] | None,
        kind: str | None = None,
    ) -> None:
        """Say a block of the body this reading does not read, where it
        writes anything of the graph (`_unread_blocks`): on the graph, at the
        block's line, and on each node the block uses by a name that holds
        it there. Nothing is drawn for it."""
        from wfpy._unread_blocks import block_kind

        kind = kind or block_kind(stmt)
        if kind is None or place is None:
            return
        writes = self._unread_reader().block(stmt, place[0])
        if writes:
            self._say_not_read(kind, place[0], writes, stmt, flow)

    def _note_gone_calls(self, line: int | None, flow: _Flow) -> None:
        """Say each call of `if_()` and `loop()` of the function whose `def`
        is at `line`, a workflow's or a helper's, in the words a run refuses
        it with: an error where every run comes to it, a warning where one may
        not. Nothing is drawn for it, nor for what it gives."""
        from wfpy._unread_blocks import CONSTRUCT_GONE
        from wfpy.graph import if_gone_message, loop_gone_message

        said = flow.root.unread
        for at, word, sure in self._unread_reader().gone_calls(line):
            place = {"file": self.file_path, "line": at}
            entry = {
                "severity": "error" if sure and flow.sure else "warning",
                "code": CONSTRUCT_GONE,
                "message": (if_gone_message if word == "if_" else loop_gone_message)(place),
                "location": place,
            }
            # A helper's is one, however often the body calls it.
            before = next((e for e in said if e.get("location") == place
                           and e.get("code") == CONSTRUCT_GONE), None)  # fmt: skip
            if before is None:
                said.append(entry)
            elif entry["severity"] == "error":
                before.update(entry)

    def _say_not_read(
        self, kind: str, line: int, writes: list[str], part: cst.CSTNode, flow: _Flow
    ) -> None:
        """Say that what `part`, a `kind` at `line`, writes of the graph is
        not read."""
        from wfpy._unread_blocks import CODE, graph_entry, names_read, node_message, said_line

        said_at = said_line(line, self.file_path, flow.file)
        entry = graph_entry(self.file_path, kind, line, writes, said_at)
        if not any(e.get("message") == entry["message"] for e in flow.unread):
            flow.unread.append(entry)
        message = node_message(kind, said_at, writes)
        for key in (key for name in names_read(part) for key in flow.nodes_of(name)):
            node = flow.made.get(key)
            if node is None:
                continue
            said = node.setdefault("metadata", {}).setdefault("diagnostics", [])
            if not any(d.get("message") == message for d in said):
                said.append({"severity": "warning", "code": CODE, "message": message})

    def _say_call_not_read(
        self,
        call: cst.Call,
        into: _Body,
        writes: Collection[str] | None = None,
        *,
        gives: int | None = None,
    ) -> None:
        """Say a call this reading does not follow, where it writes anything
        of the graph, or may: a run may write there what is not drawn.
        `writes` is what a call read in part leaves out, and `gives` the node
        it gives."""
        flow = into.flow
        flow.given_away(call)
        keys = self._nodes_given(call, into)
        if writes is None:
            # `f(*nodes)`, or a name for what only a run says: a node may be
            # among them.
            unsure = flow.lost.union(flow.parts)
            given = bool(keys) or any(
                arg.star or name in unsure
                for arg in call.args
                for name in flow.fact(_names_read, arg.value)
            )
            writes = self._what_a_call_writes(call, into, given_a_node=given)
        if gives is not None:
            keys.append(gives)
        if writes:
            place = flow.call_site or into.place(call)
            called = flow.called or _expr_to_code(call.func)
            self._say_helper_not_read(flow, place, called, writes, keys, into.file)

    def _nodes_given(self, call: cst.Call, into: _Body) -> list[int]:
        """The nodes the arguments of a call name."""
        return [
            key
            for arg in call.args
            for name in into.flow.fact(_names_read, arg.value)
            for key in into.flow.nodes_of(name)
        ]

    def _what_a_call_writes(
        self, call: cst.Call, into: _Body, *, given_a_node: bool
    ) -> Collection[str]:
        """What a call of a body that is not read writes of the graph: by the
        function it runs, or by one it is given (`partial(wire, a)`), where
        either is known, and else that it may connect the nodes it is given."""
        flow, func, reader = into.flow, call.func, self._unread_reader()
        writes: set[str] = set()
        head = func
        while isinstance(head, cst.Attribute):
            head = head.value
        name = head.value if isinstance(head, cst.Name) else ""
        named = self._called_as(call, into)
        line = (into.place(call) or (0,))[0]
        if isinstance(func, cst.Lambda):
            writes.update(reader.block(func.body, line))
        elif name in flow.callers:
            writes.update(flow.callers[name](_expr_to_code(func)[len(name) + 1 :]))
        elif isinstance(func, cst.Attribute) and _expr_to_code(func.value) == "super()":
            writes.update(reader.methods_named(func.attr.value))
        elif named is not None:
            writes.update(reader.called(*named))
            if given_a_node and self._helper_named(*named) is None:
                ends = [end for arg in call.args if (end := _port_of(arg.value)) is not None]
                if named in self._helpers[1].replaced or (
                    any(flow.lookup(_expr_to_code(end[0])) is not None for end in ends)
                    and not reader.is_known(*named)
                ):
                    # `self.wire = other`, and a call of what is not known that
                    # is given a port: what it runs only a run says.
                    writes.add("connections")
        elif isinstance(func, cst.Name):
            lines = into.defined_here(name, self)
            writes.update(reader.called_here(lines))
            known = lines or into.defines(name)
            if name == "connect" or (given_a_node and not known):
                # A name of the body for what only a run says.
                writes.add("connections")
        elif given_a_node and (
            not isinstance(func, cst.Attribute)
            or set(_names_read(func)) & (flow.lost | set(flow.parts))
        ):
            # `helpers["wire"](a, b)`, or a method of an object that only a
            # run says.
            writes.add("connections")
        of = func.value if isinstance(func, cst.Attribute) else None
        if given_a_node and isinstance(of, cst.Call) and self._helper_called(of, into) is not None:
            writes.add("connections")  # `wire(a, b).wire(c, d)`, of what the first gives
        for arg in call.args:
            # What a call is given it may call.
            given = arg.value
            if isinstance(given, cst.Lambda):
                writes.update(set(reader.block(given.body, line)) & {"connections"})
            elif isinstance(given, cst.Name) and given.value in flow.callers:
                writes.update(set(flow.callers[given.value]("")) & {"connections"})
            elif (function := self._function_name(given, into)) is not None:
                if "connections" in (of_it := reader.called(function)):
                    writes.update(of_it)
        return writes

    def _say_helper_not_read(
        self,
        flow: _Flow,
        place: tuple[int, int | None] | None,
        called: str,
        writes: Collection[str],
        keys: list[int],
        file: str,
    ) -> None:
        """Say what a call of the body, at `place`, writes that is not drawn:
        on the graph, at its line, and on each node of `keys`."""
        if place is None:
            return
        said = flow.not_read.get((place[0], called))
        if said is None:
            said = flow.not_read[place[0], called] = _CallNotRead(file, called, place[0])
            flow.root.unread.append(said.entry)
        said.say(writes, [flow.made[key] for key in dict.fromkeys(keys)])

    def _engine_of(self, file: Path) -> RewriteEngine | None:
        """An engine for another file of the project, to read a helper of it;
        None where that file does not parse."""
        engines: dict[Path, RewriteEngine | None] = self.__dict__.setdefault("_other_engines", {})
        if file not in engines:
            try:
                module, text, _faults = load_drawable_module(str(file))
                engines[file] = RewriteEngine(str(file), module, text)
            except (OSError, ValueError, cst.ParserSyntaxError, RewriteError):
                engines[file] = None
        return engines[file]

    def _function_on_line(self, line: int) -> cst.FunctionDef | None:
        return self._functions_on_lines().get(line)

    def _functions_on_lines(self) -> dict[int, cst.FunctionDef]:
        """The functions of the file, by the line of the `def`."""
        cached = self.__dict__.get("_functions_by_line")
        if cached is None or cached[0] is not self.module:
            positions = self._source_positions() or {}
            found = {
                place.start.line: cast(cst.FunctionDef, function)
                for function in m.findall(self.module, m.FunctionDef())
                if (place := positions.get(cast(cst.FunctionDef, function).name)) is not None
            }
            cached = self.__dict__["_functions_by_line"] = (self.module, found)
        return cast("dict[int, cst.FunctionDef]", cached[1])

    @staticmethod
    def _node_port_text(end: str) -> str | None:
        """`end`, an end of a `connect()` that is no string, as `node.port`
        text (`getattr(a, "Out")` is `a.Out`); None where only a run can say
        its port: a value the body computes, or keeps by a name."""
        try:
            expr = cst.parse_expression(end)
        except cst.ParserSyntaxError:
            return None
        return _end_text(expr) if _port_of(expr) is not None else None

    def _note_unread_ends(
        self,
        unread: list[tuple[cst.BaseExpression, str]],
        ends: list[str | tuple[int, str, str] | _OwnPort],
        flow: _Flow,
        line: int | None,
        called: tuple[cst.Call, _Callee],
    ) -> None:
        """Say a connection that is not drawn because only a run can say one
        of its ends: on the graph, at its line, and on each node it is known
        to be a connection of. No port is drawn for the text of such an end.
        One that a run refuses whatever it holds then, a node given for one of
        its ports, is an error in the run's words. `called` is the `connect()`
        and its name."""
        if line is not None and self._note_refused_end(unread, flow, *called):
            return
        keys = [end[0] for end in ends if isinstance(end, tuple)]
        for end, _text in unread:
            # The node of `getattr(a, NAME)` is known, its port is not.
            if isinstance(end, cst.Call) and _expr_to_code(end.func) == "getattr" and end.args:
                held = flow.lookup(_expr_to_code(end.args[0].value))
                if held is not None:
                    keys.append(held)
        self._say_unread_ends([text for _end, text in unread], keys, flow, line)

    def _say_unread_ends(
        self,
        texts: list[str],
        keys: list[int],
        flow: _Flow,
        line: int | None,
        others: bool = False,
    ) -> None:
        """`others` where a connection is drawn to the ports that are known."""
        from wfpy._unread_blocks import END_NOT_READ, end_entry, end_message, said_line

        texts = [" ".join(text.split()) for text in texts]
        said_at = said_line(line, self.file_path, flow.file) if line is not None else None
        entry = end_entry(self.file_path, texts, line, said_at, others)
        if not any(e.get("message") == entry["message"] for e in flow.unread):
            flow.unread.append(entry)
        message = end_message(texts, said_at, others)
        for key in dict.fromkeys(keys):
            node = flow.made.get(key)
            if node is None:
                continue
            said = node.setdefault("metadata", {}).setdefault("diagnostics", [])
            if not any(d.get("message") == message for d in said):
                said.append({"severity": "warning", "code": END_NOT_READ, "message": message})

    def _note_refused_end(
        self,
        unread: list[tuple[cst.BaseExpression, str]],
        flow: _Flow,
        call: cst.Call,
        name: _Callee,
    ) -> bool:
        """Say the first end of `unread` that a run refuses, if one is."""
        from wfpy._unread_blocks import refused_entry

        # Only the body's own names and those of a helper it calls, of the same
        # file, are read.
        if (flow.parent and flow.parent.parent) or flow.root.file != self.file_path:
            return False
        lines = flow.lines_to(name.line)
        for role, arg in zip(("source", "target"), call.args):
            if arg.keyword is not None:
                role = arg.keyword.value
            text = next((text for end, text in unread if end is arg.value), None)
            if text is None or arg.star:
                continue
            value, ref, key = arg.value, None, None
            current: set[str] = set()
            if isinstance(value, cst.NamedExpr) and isinstance(value.target, cst.Name):
                current.add(value.target.value)
                value = value.value
            if isinstance(value, cst.Name):
                current.add(value.value)
                key = flow.lookup(value.value)
                ref = str(flow.made[key].get("ref", "")) if key in flow.made else None
                current |= {name for name, held in flow.env.items() if held == key}
            elif isinstance(value, cst.Call):
                ref = self._resolve_expr_code(value.func, {})
                if self._call_makes_node(ref)[0] is not True:
                    ref = None
            held_by = flow.ever.get(key, set()) if key is not None else set()
            for outer in (flow.parent,) if flow.parent is not None else ():
                held_by = held_by | (outer.ever.get(key, set()) if key is not None else set())
            refused = self._unread_reader().refused_end(
                role, text, ref, held_by, current, lines, name.text, name.bound_at
            )
            if refused is None:
                continue
            code, message = refused
            entry = refused_entry(self.file_path, code, message, name.line)
            if flow.ways.depth:
                entry["severity"] = "warning"  # a run may not come to its line
            if entry not in flow.unread:
                flow.unread.append(entry)
            node = flow.made.get(key) if key is not None else None
            if node is not None:
                _say_refusal(node, code, message, entry["severity"])
            return True
        return False

    def _note_wrong_arguments(self, call: cst.Call, flow: _Flow, name: _Callee) -> None:
        """Say, on the graph at its line and on each node it names, a call of
        wfpy's `connect`, by whatever name, that a run refuses for the
        arguments it is given: nothing is drawn for it."""
        from wfpy._unread_blocks import WRONG_ARGUMENTS, refused_entry

        spread = [f"{arg.star}{_expr_to_code(arg.value)}" for arg in call.args if arg.star]
        if spread:  # `connect(*ends)`: a run may make one of it
            ends = [arg.value for arg in call.args if not arg.star]
            keys = [flow.lookup(_expr_to_code(of[0])) for end in ends if (of := _port_of(end))]
            self._say_unread_ends(spread, [key for key in keys if key], flow, name.line or None)
            return
        if (flow.parent and flow.parent.parent) or flow.root.file != self.file_path:
            # Its names are of another helper, or of another file.
            self._say_helper_not_read(
                flow, flow.call_site, flow.called, ["connections"], [], flow.file
            )
            return
        if not name.line:
            return
        names = [arg.keyword.value for arg in call.args if arg.keyword is not None]
        message = self._unread_reader().refused_arguments(
            name.text,
            len(call.args) - len(names),
            names,
            flow.lines_to(name.line),
            name.bound_at,
        )
        if message is None:
            return
        entry = refused_entry(self.file_path, WRONG_ARGUMENTS, message, name.line)
        if flow.ways.depth:
            entry["severity"] = "warning"  # a run may not come to its line
        if entry not in flow.unread:
            flow.unread.append(entry)
        for arg in call.args:
            named, _port = _port_of(arg.value) or (arg.value, "")
            key = flow.lookup(_expr_to_code(named).partition(".")[0])
            if key is not None:
                _say_refusal(flow.made[key], WRONG_ARGUMENTS, message, entry["severity"])

    def _unread_reader(self) -> Any:
        """The reader of what a call writes of the graph, for the module as
        the engine holds it (a caller may have given it, not loaded it from
        disk), a file of the project with a syntax fault read repaired, as
        the ports of its classes are (`_static_export_ports`)."""
        from wfpy._unread_blocks import Reader

        cached = self.__dict__.get("_reader_of_calls")
        if cached is not None and cached[0] is self.module:
            return cached[1]
        index = self._index().drawn_with(self.file_path, self.module.code)
        reader = Reader(self.file_path, index)
        self.__dict__["_reader_of_calls"] = (self.module, reader)
        return reader

    def _call_makes_node(self, callee: str) -> tuple[bool | None, str | None]:
        """Whether a call of ``callee`` (its text as the body resolves it)
        makes a node, by the reader of the unread blocks (`_unread_blocks`),
        so that a block's warning and the drawing count the same calls:
        True, False, or None where it is not known, with the reason."""
        try:
            expr = cst.parse_expression(callee)
        except cst.ParserSyntaxError:
            return None, (
                f"`{callee}` is not a name this reading follows: whether this is a node is not "
                "known here."
            )
        made, why = self._unread_reader().makes_node(expr)
        return made, why

    def _port_of_node(self, nodes: list[dict[str, Any]], function: ast.AST) -> Any:
        """Which port `x.P` is, of a node `x` drawn among `nodes` in the body
        `function`: the node's name, the port's attribute and its side, where
        the source tells that; None where it is no port, or not known to be
        one (`_port_value.port_read`)."""
        from wfpy._action_keys import _static_actions
        from wfpy._port_value import side_told
        from wfpy._project_index import declared_as, declared_ports, ports_told
        from wfpy._connect_calls import times_bound

        reader = self._unread_reader()
        index = reader.index
        # Not those of an `if` or a `for`, which a run may not make.
        made = {
            str(node.get("id", "")): str(node.get("ref", ""))
            for node in nodes
            if node.get("scope") == "scope:root"
        }

        def port_of(name: str, attr: str) -> tuple[str, str, str | None] | None:
            ref = made.get(name)
            if not ref or times_bound(function, ref.split("(")[0].split(".")[0].strip()):
                return None
            if _may_write_attribute(index.tree(reader.file), attr):
                return None  # `x.P = 5`, of this node or of another
            found = declared_as(index, self.file_path, ref)
            if found is not None and found[0] != "workflow":
                read = _static_actions(index, found[1])
                if read is None or any(
                    _may_hide_its_ports(klass, attr)
                    or _may_write_attribute(index.tree(file), attr)
                    for file, klass in read[0]
                ):
                    return None
            for port in declared_ports(index, self.file_path, ref) or []:
                if attr == port["attr"] or attr in cast(list[str], port.get("aliases") or []):
                    own, told = str(port["attr"]), ports_told(index, self.file_path, ref)
                    return name, own, side_told(told[1] if told is not None else (), own)
            return None

        return port_of

    def _ports_used_as_values(
        self, fn: cst.FunctionDef, nodes: list[dict[str, Any]]
    ) -> list[tuple[dict[str, Any], dict[str, Any]]]:
        """Each port the body `fn` uses as a value, which a run refuses there
        (`_port_value`), and each it asks `is True`, which is a warning, since
        it runs: what is said, and the port's node, which it is shown on."""
        from wfpy._port_value import CODE, SAME_CODE, never_the_same, refused_values
        from wfpy._unread_blocks import _function_at

        reader = self._unread_reader()
        line = self._line_of(fn)
        tree = reader.index.tree(reader.file)
        function = _function_at(tree, line) if tree is not None and line else None
        if not isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return []
        drawn = {str(node.get("id", "")): node for node in nodes}
        port_of = self._port_of_node(nodes, function)
        refused = refused_values(
            function,
            self.file_path,
            port_of,
            lambda at: reader.every_run_comes_to(line, [at]),
            self._bool_of_its_own(function),
        )
        found = []
        for code, (message, at, owner, _statement) in (
            *((CODE, one) for one in refused),
            *((SAME_CODE, one) for one in never_the_same(function, self.file_path, port_of)),
        ):
            entry = {
                "severity": "error" if code == CODE else "warning",
                "code": code,
                "message": message,
                "location": {"file": self.file_path, "line": at},
            }
            found.append((entry, drawn[owner]))
        return found

    def _bool_of_its_own(self, function: ast.AST) -> bool:
        """Whether `bool` in the body `function` is not Python's."""
        from wfpy._connect_calls import times_bound

        reader = self._unread_reader()
        bound = reader.index.binding(reader.file, "bool")
        return bound is not None or times_bound(function, "bool") > 0

    def _refuse_port_value(self, expr: cst.BaseExpression, fn: cst.FunctionDef) -> None:
        """Refuse an expression to be written into the body `fn` that uses a
        port as a value, in the run's words."""
        from wfpy._port_value import CODE, asked, refused_value
        from wfpy._unread_blocks import _function_at

        try:
            value = _ast_parse(_expr_to_code(expr).strip(), mode="eval").body
        except (SyntaxError, ValueError):
            return
        if next(asked(value), None) is None:
            return
        reader, line = self._unread_reader(), self._line_of(fn)
        tree = reader.index.tree(reader.file)
        function = _function_at(tree, line) if tree is not None and line else None
        if function is None:
            return

        def port_of() -> Any:
            try:
                return self._port_of_node(self._drawn_nodes(fn.name.value), function)
            except RewriteError:
                return lambda _name, _attr: None

        said = refused_value(value, function, port_of, self._bool_of_its_own(function))
        if said is not None:
            raise RewriteError(message=said, diagnostic={"code": CODE})

    @staticmethod
    def _say_type_not_read(node: dict[str, Any], why: str | None) -> None:
        """A node drawn for a call whose type is not read (`type_not_read`)."""
        from wfpy._unread_blocks import TYPE_NOT_READ

        if why is None:
            return
        said = node.setdefault("metadata", {}).setdefault("diagnostics", [])
        if not any(d.get("code") == TYPE_NOT_READ for d in said):
            said.append({"severity": "warning", "code": TYPE_NOT_READ, "message": why})

    def _body_names(self, fn: cst.FunctionDef | None) -> Any:
        """`_node_names`' reading of workflow function ``fn``, from the
        engine's text; ``None`` where that text is not Python's to parse."""
        from wfpy._node_names import _cached

        positions = self._source_positions()
        if fn is None or not positions or positions.get(fn.name) is None:
            return None
        cached = getattr(self, "_ast_cache", None)
        if cached is None or cached[0] is not self.module:
            try:
                tree: ast.Module | None = _ast_parse(self.module.code)
            except (SyntaxError, ValueError):
                tree = None
            cached = (self.module, tree)
            self._ast_cache = cached
        if cached[1] is None:
            return None
        line = positions[fn.name].start.line
        for node in ast.walk(cached[1]):
            if (
                isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                and node.name == fn.name.value
                and node.lineno == line
            ):
                return _cached(node)
        return None

    def _name_nodes(
        self,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        instance_to_type: dict[str, str],
        flow: _Flow,
        fn: cst.FunctionDef | None,
    ) -> None:
        """Name each node of a body read whole as the run names it
        (`_node_names`), from the names that hold it at the body's end;
        where the reading does not follow the flow that names it (a name
        bound in a `while`, a `try`, a `match`), or a run may take a way
        through the body's `if`s and `for`s on which it has another name, its
        name is withheld: the node is called by the name it was made with, and
        says why (`nameWithheld`).

        Two nodes may have one name where no run makes both (`model` of either
        part of an `if`): the id of each in a part has that part in it."""
        facts, ways = self._body_names(fn), flow.ways
        not_local = facts.not_local if facts is not None else set()
        states = ways.returned if ways.blocks else [flow.state()]
        holders, others = _names_at_the_return(nodes, states, not_local)
        unfollowed: set[str] = facts.unfollowed(flow.followed_loops) if facts is not None else set()
        deleted_in_flow: set[str] = set(facts.flow_deletes) if facts is not None else set()
        if ways.blocks:
            # The `if`s and `for`s of the body itself are followed.
            unfollowed &= ways.unread
            deleted_in_flow &= ways.unread
        # A name that holds what only a run says may be the name of a node.
        maybe: dict[int, list[str]] = {}
        for bound, (keys, _by) in flow.maybe.items():
            for held_key in keys if not bound.startswith("_") and bound not in not_local else ():
                maybe.setdefault(held_key, []).append(bound)
        chosen: dict[int, str] = {}
        withheld: dict[int, str] = {}
        by_the_way: dict[int, str] = {}
        copied: dict[int, str] = {}
        made_once: list[int] = []
        for node in nodes:
            key = node.get("_key")
            if key is None:
                continue
            names = holders.get(key, [])
            at = node.get("_at")
            if facts is not None and (node["_copied"] or key not in holders) and at is not None:
                # The first of the nodes a `for` makes there, which has the
                # name its statement binds (`_node_names.BodyNames.copies`).
                own = [name for name in facts.made_names(*at) if name in flow.ever.get(key, set())]
                own = [name for name in own if not name.startswith("_") and name not in not_local]
                if own and not set(own) & (unfollowed | deleted_in_flow):
                    copied[key] = own[0]
                    if node["_copied"] and facts.chosen(at, names) != own[0]:
                        made_once.append(key)
                    continue
            if facts is not None and key in others:
                name = facts.chosen(at, names)
                other = facts.chosen(at, [*names, *others[key]])
                if other is not None and other != name:
                    by_the_way[key] = other
                    continue
            if facts is not None:
                name = facts.chosen(at, names)
                by_making = facts.by_the_making_name(at, names)
            else:
                name = names[0] if names else None
                by_making = name is not None
            uncertain = sorted(flow.ever.get(key, set()) & (unfollowed | deleted_in_flow))
            if name is not None and name in unfollowed | deleted_in_flow:
                withheld[key] = name
            elif not by_making and uncertain:
                withheld[key] = uncertain[0]
            else:
                if name is not None:
                    chosen[key] = name
                if facts is not None and key in maybe:
                    other = facts.chosen(at, [*names, *maybe[key]])
                    if other is not None and other != name:
                        reason = (
                            f"A run may call this node `{other}`, by what {flow.maybe[other][1]}"
                            " gives, which is not read without running the file."
                        )
                        node.setdefault("metadata", {}).setdefault("diagnostics", []).append(
                            {"severity": "warning", "code": "name_not_sure", "message": reason}
                        )
        # The names so far, and each given a number, beside those a run may have.
        numbers = _Numbers(
            chosen,
            {node["_key"]: node["_when"] for node in nodes if "_key" in node and ways.blocks},
            {
                key: [*holders.get(key, []), *others.get(key, [])]
                for key in (*by_the_way, *made_once)
            },
            dict(self.__dict__.get("_made_counts") or {}),
            ways.left,
        )
        final, unsure = numbers.named, numbers.unsure
        loops = {node["_key"]: node["_copied"] for node in nodes if node.get("_copied")}
        for key, name in copied.items():
            numbers.give(key, functools.partial(_numbered_copy, name))
            mine = loops.get(key, ())
            if any(mine[: len(loops[k])] != loops[k] for k in numbers.copies(key, name)):
                unsure[key] = _NUMBER_NOT_KNOWN  # after as many as that `for` made
            if mine:
                numbers.copied[key] = name
        for key in made_once:
            unsure[key] = (
                "This node is called as in a run whose `for` makes several of it: one that "
                "makes it once may give it another name."
            )
        for node in nodes:
            key = node.get("_key")
            if key is None:
                continue
            if key not in final:
                made, kind = str(node["_made"]), str(node["_type"])
                name = numbers.give(key, functools.partial(_numbered_on, made, kind))
                base, _, number = name.rpartition("_")
                if (
                    node.get("_uncounted")
                    or (name != made and kind in ways.uncounted)
                    or (number.isdigit() and numbers.copies(key, base))
                ):
                    unsure[key] = _NUMBER_NOT_KNOWN
            elif final[key] in ways.turned:
                unsure.setdefault(
                    key,
                    f"A `for` may give the name `{final[key]}` another node in each turn: the "
                    "name of this one is not known here.",
                )
        ids = self._place_nodes(nodes, final, flow, fn)
        lines_made: dict[str, int | None] = {}
        self.__dict__["_lines_made"] = lines_made
        for node in nodes:
            key = node.get("_key")
            if key is None:
                continue
            node["id"] = ids[key]
            lines_made[ids[key]] = node["_at"][0] if node["_at"] is not None else None
            if ids[key] != final[key]:
                node["label"] = final[key]
            instance_to_type[final[key]] = str(node.get("ref", ""))
            if key in by_the_way or key in unsure:
                reason = (
                    f"A run may call this node `{by_the_way[key]}`, by the `if`s and the `for`s of "
                    "the body it goes through: its name is not known here."
                    if key in by_the_way
                    else unsure[key]
                )
                noted = node.setdefault("metadata", {})
                noted["nameWithheld"] = reason
                noted.setdefault("diagnostics", []).append(
                    {"severity": "warning", "code": "name_withheld", "message": reason}
                )
            if key in withheld:
                line = facts.flow_line(withheld[key]) if facts is not None else None
                done = "deleted" if withheld[key] not in unfollowed else "bound"
                reason = (
                    f"`{withheld[key]}` is {done}"
                    + (f" at line {line}" if line else "")
                    + " inside an `if`, a loop's body, a `try` or a `match`, which this reading"
                    " does not follow: the name a run gives this node is not known here."
                )
                noted = node.setdefault("metadata", {})
                noted["nameWithheld"] = reason
                noted.setdefault("diagnostics", []).append(
                    {"severity": "warning", "code": "name_withheld", "message": reason}
                )
            for private in ("_key", "_made", "_type", "_at", "_when", "_copied", "_uncounted"):
                node.pop(private, None)
        for edge in edges:
            for side in ("from", "to"):
                end = edge.get(side)
                if isinstance(end, dict) and "_key" in end:
                    key, via = end.pop("_key"), str(end.pop("_via", ""))
                    if via and via in unfollowed:
                        # The node the name stands for there is the flow's
                        # to say: the end is on the name, on no node.
                        end["ref"] = ""
                        continue
                    end["nodeId"] = ids.get(key, "")
                    end["ref"] = str(flow.made[key].get("ref", "")) if key in ids else ""
                    if key in ids and ids[key] != final[key]:
                        end["label"] = final[key]

    def _place_nodes(
        self,
        nodes: list[dict[str, Any]],
        names: dict[int, str],
        flow: _Flow,
        fn: cst.FunctionDef | None,
    ) -> dict[int, str]:
        """The id of each node of a body, by its key: its name, with the part
        of the block that makes it before that where another has the name
        too. Each node made in a part is put in it (`scope`)."""
        blocks = self._blocks_read(fn, flow.ways)
        ids = dict(names)
        if blocks is None:
            return ids
        often = Counter(names.values())
        for node in nodes:
            key, at = node.get("_key"), node.get("_at")
            part = blocks.at(at[0]) if at is not None else None
            if key is None or part is None:
                continue
            node["scope"] = part.id
            if often[names[key]] > 1:
                ids[key] = f"{part.id}:{names[key]}"
        return ids

    def _blocks_read(self, fn: cst.FunctionDef | None, ways: Ways) -> Blocks | None:
        """The `if`s and `for`s of the body `fn` that this reading has read,
        for the frames of the drawing (`_python_blocks`); None for none."""
        from wfpy._python_blocks import Blocks, blocks_of

        facts = self._body_names(fn) if ways.blocks else None
        if facts is None:
            return None
        cached = self.__dict__.get("_blocks_of_body")
        if cached is None or cached[0] is not facts.function:
            found = blocks_of(self.module.code, facts.function, self._unread_reader())
            cached = self.__dict__["_blocks_of_body"] = (facts.function, found)
        said: tuple[Block, ...] = cached[1].blocks
        return Blocks(tuple(block for block in said if block.line in ways.blocks))

    def _collect_static_graph_items(
        self,
        body: cst.IndentedBlock,
        *,
        positions: Mapping[cst.CSTNode, Any] | None = None,
        workflow_fn: cst.FunctionDef | None = None,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        """The nodes, the edges and each node's type of a workflow's body,
        read in the order it runs: each name stands, at each statement, for
        the node it holds there (`_Flow`), and each node is named, once the
        body is read, as the run names it (`_node_names`, `_name_nodes`)."""
        if positions is None:
            positions = self._source_positions()
        flow = _Flow()
        flow.file = self.file_path
        if workflow_fn is not None and self._body_names(workflow_fn) is not None:
            flow.ways.read = True
            flow.ways.names = _names_blocks_bind(body)
            flow.other |= _parameters_of(workflow_fn)
        # The runtime's numbering of the nodes a body makes with no name
        # starts again for each workflow's graph (`_made_name`).
        saved_counts = self.__dict__.get("_made_counts")
        self._made_counts = {}
        # What the blocks the reading does not read write of the graph,
        # for the export to say (`export_workflow_graph`).
        self.__dict__["_unread_blocks"] = flow.unread
        self.__dict__["_ways_read"] = flow.ways
        into = _Body(flow, positions or {}, workflow_fn, self.file_path)
        if workflow_fn is not None:
            flow.reach = self._unread_reader().connects(self._line_of(workflow_fn))
            self._note_gone_calls(self._line_of(workflow_fn), flow)
        try:
            if not self._read_body(body, into) or not flow.ways.returned:
                flow.ways.returned.append(flow.state())
            self._name_nodes(into.nodes, into.edges, into.types, flow, workflow_fn)
        finally:
            self._made_counts = saved_counts if saved_counts is not None else {}
        return into.nodes, into.edges, into.types

    def _read_body(self, body: cst.IndentedBlock, into: _Body) -> bool:
        """Put in `into` what a block of a body, of a workflow or of a helper
        it calls, writes of the graph; whether a helper ends in it, and of a
        workflow whether a run goes on below it nowhere (its lines are read
        all the same)."""
        flow, left = into.flow, False
        for stmt in body.body:
            if into.may_have_ended:
                self._read_past_a_return(stmt, into)
                continue
            # The block of a `with` is read as lines of the body itself: a
            # run makes what it writes as it makes that of the line above.
            uncertain = (
                isinstance(stmt, cst.With) and flow.parent is not None and _takes_errors(stmt)
            )
            if (
                isinstance(stmt, cst.With)
                and isinstance(stmt.body, cst.IndentedBlock)
                and not uncertain
            ):
                for item in stmt.items:
                    for call in flow.fact(_calls_in, item.item):
                        # `with wiring(a, b):`: its function is not read.
                        self._say_call_not_read(call, into)
                    if item.asname is not None:
                        for name in _names_bound(cst.Assign(
                            targets=[cst.AssignTarget(item.asname.name)], value=cst.Name("_")
                        )):
                            flow.unbind(name)
                            flow.other.add(name)
                            if (gone := self._of_a_gone_call(item.item, into)):
                                flow.no_node[name] = gone  # `with loop(s.Out) as each:`
                if self._read_body(stmt.body, into):
                    if flow.parent is not None:
                        return True
                    left = True
                continue
            if flow.parent is None and flow.ways.read and isinstance(stmt, (cst.If, cst.For)):
                read = self._read_if if isinstance(stmt, cst.If) else self._read_for
                left = cast(Any, read)(stmt, into) or left
                continue
            if isinstance(stmt, cst.For):
                # `for x in [Up(), p]:`: the nodes its list makes, and the
                # last one, which `x` holds after it. Its body is not read.
                self._read_loop_header(stmt, into)
            if not isinstance(stmt, cst.SimpleStatementLine):
                self._note_unread_block(
                    stmt, flow, into.place(stmt), "with" if uncertain else None
                )
                flow.given_away(stmt)
                bound = flow.fact(_names_a_block_binds, stmt)
                for name in bound & set(flow.parts):
                    flow.unbind(name)
                    flow.lost.add(name)
                for name in bound:
                    # A call of it may run another function from here on.
                    flow.uncall(name)
                if not isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
                    flow.ways.unread |= bound
                if flow.parent is not None:
                    # A name of a helper that such a block binds may hold
                    # another node after it, or another port.
                    for name in bound:
                        flow.unbind(name)
                    if flow.fact(_returns_in, stmt):
                        into.may_have_ended = True
                        into.returned = _Held(lost=True)
                continue
            for simple in stmt.body:
                if isinstance(simple, cst.Return) and flow.parent is not None:
                    # A helper ends here, and gives its call this.
                    if simple.value is not None:
                        into.read, into.at = set(), simple
                        self._read_connects(simple, simple, into)
                        held = self._held_by(simple.value, into, kept=into.kept, own=False)
                        into.returned = _of_a_helper(held, here=True)
                        self._read_the_rest(simple, into)
                    return True
                self._read_simple(simple, into)
                if flow.parent is None and isinstance(simple, _LEAVES):
                    if not left:
                        flow.leave(simple)
                    left = True
        return left

    def _read_past_a_return(self, stmt: cst.CSTNode, into: _Body) -> None:
        """A statement of a helper below one that may have ended it: a run may
        not come to it, so what it writes is said and not drawn."""
        if not isinstance(stmt, (cst.FunctionDef, cst.ClassDef)):
            line = (into.place(stmt) or (0,))[0]
            into.missed.append((stmt, self._unread_reader().block(stmt, line)))

    def _given_after_all(
        self, function: cst.FunctionDef, call: cst.Call, reading: _Body, into: _Body
    ) -> None:
        """What the helper `function`, which may have ended early, gives its
        `call`, and what it writes that is not drawn. It gives a node where
        every `return` gives that one, or gives one made there or `None` (`if
        n < 1: return None`, `return Dst()`), since a run that gives none
        connects nothing to it. A node of the caller's that it may give, or
        not, is not said to be given."""
        ends = reading.flow.fact(_returns_in, function)
        values = [ended.value for ended in ends]
        given = [v for v in values if v is not None and _expr_to_code(v) != "None"]
        last = function.body.body[-1] if function.body.body else None
        always = len(given) == len(ends) and (
            isinstance(last, cst.SimpleStatementLine) and isinstance(last.body[-1], cst.Return)
        )
        held = {
            reading.flow.lookup(value.value) for value in given if isinstance(value, cst.Name)
        }
        made: cst.Call | None = None
        if held == {None} or not held:
            made = self._made_by_a_factory(function)
        elif len(held) == 1 and all(isinstance(value, cst.Name) for value in given):
            [key] = held
            if always or any(node.get("_key") == key for node in reading.nodes):
                reading.returned = _Held(key=key)
        if made is not None:
            reading.returned = self._read_call(made, reading, kept=reading.kept, own=False)
        missed: set[str] = set()
        for stmt, writes in reading.missed:
            small = stmt.body[0] if isinstance(stmt, cst.SimpleStatementLine) else None
            if made is None or getattr(small, "value", None) is not made:
                missed.update(writes)
        if missed:
            self._say_call_not_read(call, into, missed, gives=reading.returned.key)

    def _made_by_a_factory(
        self, function: cst.FunctionDef, seen: frozenset[str] = frozenset()
    ) -> cst.Call | None:
        """The call that makes the node `function`, of this file, gives, the
        last of them where several `return`s make one; None unless each gives
        a node made there or `None`."""
        from wfpy._unread_blocks import _cst_dotted

        own, name = self._names_of_a_helper(function), function.name.value
        found: cst.Call | None = None
        for ended in _returns_in(function):
            value = ended.value
            if isinstance(value, cst.Name) and value.value != "None":
                value = self._only_call_bound_to(value.value, function)
            elif value is None or _expr_to_code(value) == "None":
                continue
            callee = _cst_dotted(value.func) if isinstance(value, cst.Call) else None
            if callee is None or callee.partition(".")[0] in own or callee in seen:
                return None
            if callee == name:
                continue  # it calls itself: the others say what is made
            assert isinstance(value, cst.Call)
            if self._call_makes_node(callee)[0] is not True:
                return None
            inner = self._factory_named(callee)
            made = value if inner is None else self._made_by_a_factory(inner, seen | {name})
            if made is None:
                return None
            found = made
        return found

    def _only_call_bound_to(self, name: str, function: cst.FunctionDef) -> cst.Call | None:
        """The call whose result `name` holds in `function`, which binds the
        name nowhere else."""
        from wfpy._connect_calls import times_bound
        from wfpy._unread_blocks import _function_at

        tree = self._unread_reader().index.tree(Path(self.file_path))
        line = self._line_of(function.name)
        written = _function_at(tree, line) if tree is not None and line is not None else None
        if written is None or times_bound(written, name) != 1:
            return None
        for stmt in m.findall(function.body, m.Assign() | m.AnnAssign()):
            assert isinstance(stmt, (cst.Assign, cst.AnnAssign))
            if name in _names_bound(stmt) and isinstance(stmt.value, cst.Call):
                targets = (
                    [assigned.target for assigned in stmt.targets]
                    if isinstance(stmt, cst.Assign)
                    else [stmt.target]
                )
                if all(isinstance(target, cst.Name) for target in targets):
                    return stmt.value
        return None

    def _factory_named(self, callee: str) -> cst.FunctionDef | None:
        """The function of this file that `callee` names, whatever decorates
        it but wfpy: what it gives is what its own code makes."""
        found = self._written_function(callee)
        if found is None or found.file != Path(self.file_path).resolve():
            return None
        if self._unread_reader().is_a_type(callee):
            return None
        return self._function_on_line(found.line)

    def _written_function(self, callee: str) -> Helper | None:
        from wfpy._helper_calls import Helpers

        return Helpers(self.file_path, self._unread_reader().index).written(callee)

    def _read_simple(self, simple: cst.BaseSmallStatement, into: _Body) -> None:
        """One statement of a body: the connections it makes, what it assigns,
        and the helper's call it is."""
        flow = into.flow
        into.read, into.at = set(), simple
        for name in flow.fact(_names_bound_inside, simple):
            flow.unbind(name)
        # What the names of a `connect()` hold before the statement binds its
        # own (`b = connect(a.Out, b.In)`).
        self._read_connects(simple, simple, into)
        self._read_calls_of(simple, into)
        self._read_the_rest(simple, into)

    def _calls_of(self, part: cst.CSTNode, flow: _Flow) -> tuple[Called, ...]:
        """The calls of `part` as a run makes them. In a file with a `range`
        of its own, how often a comprehension makes one is a run's to say."""
        from dataclasses import replace

        from wfpy._agent_source import module_bindings

        calls = flow.fact(_calls_made, part)
        if all(called.call is called.written for called in calls):
            return calls
        tree = self._unread_reader().index.tree(Path(flow.file))
        if tree is not None and not module_bindings(tree, "range"):
            return calls
        return tuple(
            called if called.call is called.written else replace(called, held_by="for")
            for called in calls
        )

    def _read_connects(self, part: cst.CSTNode, simple: cst.CSTNode, into: _Body) -> None:
        """The connections that `part` of the statement `simple` makes itself,
        by whatever name `connect` has there (`_connect_calls`), in the order
        a run makes them; where only a run says whether, or how often, it
        comes to one, that is said."""
        flow = into.flow
        line = (into.place(simple) or (0,))[0]
        for called in self._calls_of(part, flow):
            name = self._callee(called.call.func, flow, line)
            if name is None or called.held_by == "lambda":
                continue  # a `lambda` connects where it is called
            into.read.add(id(called.written))
            if called.held_by is not None:
                writes = self._unread_reader().block(part, line) or ["connections"]
                self._say_not_read(called.held_by, line, writes, part, flow)
                continue
            into.at = called.written
            self._read_connect(called.call, simple, name, into)
            if called.call is not called.written:
                # Of a comprehension: the calls in its ends as they are written.
                made = zip(_calls_in(called.call), _calls_in(called.written))
                into.read.update(id(own) for put, own in made if id(put) in into.read)
        into.at = simple

    def _read_the_rest(self, part: cst.CSTNode, into: _Body) -> None:
        """The calls of `part` of a statement in a place where nothing takes
        what they give (`print(wire(a, b))`, `[wire(a, x) for x in (b, c)]`):
        a helper that only connects is read, and any other call is said where
        it writes anything of the graph. So is `connect` kept for a later line
        (`by = [connect]`)."""
        from wfpy._connect_calls import uses_in

        flow = into.flow
        simple, reader = into.at, self._unread_reader()
        rest = [
            called
            for called in self._calls_of(part, flow)
            if id(called.written) not in into.read and called.held_by != "lambda"
        ]
        connecting = [
            called.held_by is None
            and self._helper_called(called.call, into) is not None
            and reader.called(*cast(Any, self._called_as(called.call, into))) == ["connections"]
            for called in rest
        ]
        # One given to another of them is read with it (`print(on(wire(a), b))`).
        given = {
            id(inner)
            for called, reads in zip(rest, connecting)
            for arg in (called.written.args if reads else ())
            for inner in flow.fact(_calls_in, arg)
        }
        for called, reads in zip(rest, connecting):
            into.at = called.written
            if id(called.written) in given:
                continue
            if reads:
                self._read_call(called.call, into, kept=False)
            else:
                self._say_call_not_read(called.call, into)
        into.at = simple
        place = into.place(part)
        for used, within in uses_in(part):
            if within is None and self._callee(used, flow, (place or (0,))[0]) is not None:
                self._say_helper_not_read(
                    flow,
                    flow.call_site or place,
                    flow.called or _expr_to_code(used),
                    ["connections"],
                    [],
                    into.file,
                )

    def _callee(self, func: cst.BaseExpression, flow: _Flow, line: int) -> _Callee | None:
        """The name wfpy's `connect` is called by, or given to a call by, as
        `func` at `line` of a body; None for any other expression."""
        from wfpy._unread_blocks import _cst_dotted

        text = _cst_dotted(func) if isinstance(func, (cst.Name, cst.Attribute)) else None
        if text is None:
            return None
        if (given := flow.connects.get(text)) is not None:
            return given._replace(line=line)
        return _Callee(text, line, line) if self._unread_reader().is_connect(text, line) else None

    def _of_a_gone_call(self, value: cst.BaseExpression | None, into: _Body) -> str:
        """The call of wfpy's `if_` or `loop` that `value` is, or that gave
        what it reads a part of (`c.then` of `c = if_(p.Out)`: `if_`), which a
        run never comes to; no text for any other."""
        while isinstance(value, (cst.Attribute, cst.Subscript)):
            value = value.value
        called = into.flow.no_node.get(value.value, "") if isinstance(value, cst.Name) else ""
        if isinstance(value, cst.Call):
            called = _expr_to_code(value.func)
        line = (into.place(value) or (0,))[0] if value is not None else 0
        return called if called and self._unread_reader().is_gone(called, line) else ""

    def _read_calls_of(self, simple: cst.BaseSmallStatement, into: _Body) -> None:
        flow = into.flow
        function = (
            self._function_name(simple.value, into)
            if isinstance(simple, cst.Assign) and isinstance(simple.value, cst.Name)
            else None
        )
        # `me = self`, of a method, and `join = by`, of a parameter `by` that
        # is given `connect`.
        owner, joins = None, None
        if isinstance(simple, cst.Assign) and isinstance(simple.value, cst.Name):
            owner = flow.owners.get(simple.value.value)
            joins = flow.connects.get(simple.value.value)
        given = [
            (
                target,
                call,
                self._read_call(
                    call, into, kept=isinstance(target, cst.Name), written_at=written_at
                ),
            )
            for target, call, written_at in _assigned_calls(simple)
            if isinstance(target, cst.Name) or self._helper_called(call, into) is not None
        ]
        gone = self._of_a_gone_call(simple.value, into) if isinstance(simple, cst.Assign) else ""
        ports = self._ports_given(simple, into)
        # A name bound again stands for what it is bound to now: a
        # node another name holds (`q = p`, `a, b = p, q`), or none.
        flow.rebinds(simple)
        for name, port in ports.items():
            _give_to(cst.Name(name), port, flow)
        for assigned in simple.targets if isinstance(simple, cst.Assign) else ():
            if isinstance(assigned.target, cst.Name) and gone:
                flow.no_node[assigned.target.value] = gone  # `out = c.result`
            if isinstance(assigned.target, cst.Name) and function is not None:
                flow.functions[assigned.target.value] = function
            if isinstance(assigned.target, cst.Name) and owner is not None:
                flow.owners[assigned.target.value] = owner
            if isinstance(assigned.target, cst.Name) and joins is not None:
                flow.connects[assigned.target.value] = joins
        self._bind_what_it_may_call(simple, flow, (into.place(simple) or (0,))[0])
        for target, call, held in given:
            _give_to(target, held, flow)
            if flow.parent is None and target is not None:
                keys = set(self._nodes_given(call, into))
                place = into.place(call)
                by = f"`{_expr_to_code(call.func)}(...)` at line {place[0] if place else '?'}"
                for name in _names_bound(_bound_to(target)):
                    if keys and name in flow.lost:
                        flow.maybe[name] = (keys, by)
            if isinstance(simple, cst.Assign) and simple.value is call:
                for assigned in simple.targets[1:]:
                    _give_to(assigned.target, held, flow)
        if isinstance(simple, (cst.Expr, cst.Return)) and isinstance(simple.value, cst.Call):
            if self._helper_called(simple.value, into) is not None:
                self._read_call(simple.value, into, kept=False)

    def _ports_given(self, simple: cst.BaseSmallStatement, into: _Body) -> dict[str, _Held]:
        """The ports a statement of the workflow's body gives to names that an
        `if` or a `for` of it binds (`previous = "Text"` above a `for` whose
        body has `previous = stage.Out`): what they hold is followed."""
        names = into.flow.ways.names
        if not names or into.flow.parent is not None or not isinstance(simple, cst.Assign):
            return {}
        given: dict[str, _Held] = {}

        def pairs(target: cst.BaseExpression, value: cst.BaseExpression) -> None:
            if isinstance(target, cst.Name):
                if target.value in names and (
                    _string_constant(value) is not None or _port_of(value) is not None
                ):
                    given[target.value] = self._held_by(value, into)
            elif isinstance(target, (cst.Tuple, cst.List)) and isinstance(
                value, (cst.Tuple, cst.List)
            ):
                both_written = [*target.elements, *value.elements]
                if len(target.elements) == len(value.elements) and all(
                    isinstance(element, cst.Element) for element in both_written
                ):
                    for name, item in zip(target.elements, value.elements):
                        pairs(name.value, item.value)

        for assigned in simple.targets:
            pairs(assigned.target, simple.value)
        return given

    def _bind_what_it_may_call(
        self, simple: cst.BaseSmallStatement, flow: _Flow, line: int
    ) -> None:
        """The names a statement of a body, at `line`, binds to a `lambda` or
        to what it imports: called, each writes what that writes."""
        reader = self._unread_reader()
        if isinstance(simple, cst.Assign) and isinstance(simple.value, cst.Lambda):
            writes = reader.block(simple.value.body, line)
            for assigned in simple.targets:
                if isinstance(assigned.target, cst.Name):
                    flow.callers[assigned.target.value] = lambda _rest: writes
        elif isinstance(simple, (cst.Import, cst.ImportFrom)):
            [written] = ast.parse(_expr_to_code(simple).strip()).body
            assert isinstance(written, (ast.Import, ast.ImportFrom))
            for name in flow.fact(_names_bound, simple):
                flow.callers[name] = functools.partial(reader.called_as_imported, written, name)

    def _function_name(self, expr: cst.BaseExpression, into: _Body) -> str | None:
        """The name the module has for the function `expr`, a name of a body,
        may hold: its own, unless the body binds it."""
        if not isinstance(expr, cst.Name):
            return None
        if expr.value in into.names(self):
            return into.flow.functions.get(expr.value)
        return expr.value

    def _read_connect(
        self, call: cst.Call, simple: cst.CSTNode, name: _Callee, into: _Body
    ) -> None:
        """The edge a `connect()` of the statement `simple` writes, called by
        `name`, or what is said for one that is not drawn."""
        ends = _connect_ends(call)
        if ends is None:
            self._note_wrong_arguments(call, into.flow, name)
            return
        read = {id(arg): (arg.value, self._read_end(arg.value, into)) for arg in call.args}
        # One of a statement on many lines has its own.
        line, own = into.place(simple), into.place(call)
        at = into.at if line and own and own[0] != line[0] and into.at is not None else simple
        self._join([read[id(end)] for end in ends], at, into, (call, name))

    def _join(
        self,
        ends: Sequence[tuple[cst.BaseExpression, _StaticEnd | _NotRead | _Held]],
        simple: cst.CSTNode,
        into: _Body,
        called: tuple[cst.Call, _Callee],
        whens: Sequence[When] = (),
    ) -> None:
        """The edge between two ends, each with what it is written as, at the
        place of `simple`; or what is said for one that only a run can say.
        `called` is the `connect()` and its name, and `whens` the ways through
        the body on which these are the two ends, where it may have others."""
        flow = into.flow
        if any(isinstance(end, _Held) for _written, end in ends):
            self._join_each(ends, simple, into, called)
            return
        written_ends: list[_StaticEnd] = []
        # The ends that only a run can say, with their text.
        unread_ends: list[tuple[cst.BaseExpression, str]] = []
        lost = False
        for written, end in ends:
            if isinstance(end, _NotRead):
                lost = lost or not end.text
                unread_ends.append((written, end.text))
                end = ""
            written_ends.append(cast("_StaticEnd", end))
        if lost:
            keys = [end[0] for end in written_ends if isinstance(end, tuple)]
            self._say_helper_not_read(
                flow, flow.call_site, flow.called, ["connections"], keys, into.file
            )
        elif unread_ends:
            line = (into.place(simple) or (None,))[0]
            self._note_unread_ends(unread_ends, written_ends, flow, line, called)
        left, right = written_ends
        if not left or not right:
            return
        on = [end[0] if isinstance(end, tuple) else None for end in written_ends]
        if flow.ways.drawn_before(called[0], (left, right), on):
            return

        def parse_endpoint(expr: _StaticEnd) -> dict[str, Any]:
            if isinstance(expr, _OwnPort):
                return {"kind": "workflow", "port": expr.name}
            if isinstance(expr, tuple):
                # A node of the body, named once the body is read
                # (by the name written, `_via`, unless the flow
                # that binds that name is one not followed).
                return {
                    "kind": "node",
                    "nodeId": expr[2],
                    "port": expr[1],
                    "_key": expr[0],
                    "_via": expr[2],
                }
            if "." in expr:
                node_id, port = expr.split(".", 1)
                return {
                    "kind": "node",
                    "nodeId": node_id,
                    "port": port,
                    "ref": into.types.get(node_id, ""),
                }
            raise AssertionError(expr)  # `_node_port_text` has a dot

        edge_loc = into.loc(simple, self.file_path)
        # A helper's `connect()`: where the body calls it, which is where a run
        # says the connection is, and whether every such call makes it (not in
        # the export).
        made_at: dict[str, Any] = {}
        if flow.call_site is not None:
            line, column = flow.call_site
            made_at = {"file": into.file, "line": line, "name": flow.called}
            if column is not None:
                made_at["column"] = column + 1
            made_at["sure"] = flow.sure and (into.place(simple) or (0,))[0] in flow.reach
        into.edges.append({
            "id": f"e{len(into.edges) + 1}",
            "from": parse_endpoint(left),
            "to": parse_endpoint(right),
            "scope": "scope:root",
            **({"location": edge_loc} if edge_loc else {}),
            **({"_called": made_at} if made_at else {}),
            **({"_maybe": list(whens)} if whens or flow.ways.depth else {}),
        })

    def _join_each(
        self,
        ends: Sequence[tuple[cst.BaseExpression, _StaticEnd | _NotRead | _Held]],
        simple: cst.CSTNode,
        into: _Body,
        called: tuple[cst.Call, _Callee],
    ) -> None:
        """`_join` where an end is one port or another by the parts of the
        body's blocks that a run builds: an edge for each pair of ports that a
        run may join there, and what may be another port is said."""
        flow = into.flow
        ways: list[list[tuple[When, Any]]] = [
            [(case.when, case.held.end) for case in end.either if case.held.end is not None]
            if isinstance(end, _Held)
            else [({}, end)]
            for _written, end in ends
        ]
        pairs: dict[tuple[Any, Any], list[When]] = {}
        for when, source in ways[0]:
            for also, target in ways[1]:
                if (so := both(when, also)) is not None:
                    pairs.setdefault((source, target), []).append(so)
        for pair, whens in pairs.items():
            joined = [(written, end) for (written, _end), end in zip(ends, pair)]
            self._join(joined, simple, into, called, whens)
        texts = [
            _expr_to_code(written)
            for written, end in ends
            if isinstance(end, _Held) and any(case.held.lost for case in end.either)
        ]
        keys = [end[0] for way in ways for _when, end in way if isinstance(end, tuple)]
        if texts and flow.parent is not None:
            self._say_helper_not_read(
                flow, flow.call_site, flow.called, ["connections"], keys, into.file
            )
        elif texts:
            line = (into.place(simple) or (None,))[0]
            self._say_unread_ends(texts, keys, flow, line, others=bool(pairs))

    def _read_end(
        self, written: cst.BaseExpression, into: _Body
    ) -> _StaticEnd | _NotRead | _Held:
        """An end of a `connect()`: what it is on, with the node it makes put
        in the drawing, or that only a run can say, with its text: none for
        an end on a name of a helper that holds what is not known here. One
        that is one port or another has a case of each (`_ends_of`)."""
        flow = into.flow
        if self._of_a_gone_call(written, into):
            return ""  # its call is what is said
        end = _port_by_its_text(written, flow.bindings)
        if (own := _string_constant(end)) is not None:
            return _OwnPort(own)
        port = _port_of(end)
        if port is None:
            if isinstance(end, cst.Name) and end.value in flow.ends:
                return flow.ends[end.value]
            if isinstance(end, cst.Name) and end.value in flow.either:
                return _ends_of(flow.held(end.value), None)
            known = (
                flow.parent is None
                or not isinstance(end, cst.Name)
                or end.value in flow.bindings
                or flow.lookup(end.value) is not None
            )
            return _NotRead(self._resolve_expr_code(end, flow.bindings) if known else "")
        of = port[0]
        made = of.value if isinstance(of, cst.NamedExpr) and isinstance(of.target, cst.Name) else of
        if isinstance(made, cst.Call):
            # A node made in the `connect()` itself (`Src(value=2).Out`) has
            # the name the runtime gives it (`graph.register_actor`), or the
            # one it is bound to there (`(q := Up()).In`).
            held = self._read_call(made, into, kept=True, unnamed=made is of)
            if isinstance(of, cst.NamedExpr):
                _give_to(of.target, held, flow)
            if held.key is not None:
                return (held.key, port[1], "")
            if held.either:
                return _ends_of(held, port[1])
            if held.lost and flow.parent is not None:
                return _NotRead("")
            # `len(x).Out`: no node, so no connection either.
            return "" if held.no_node else _NotRead(_expr_to_code(end))
        if isinstance(of, cst.Name):
            held = flow.held(of.value)
            if held.key is not None:
                return (held.key, port[1], held.said)
            if held.either:
                return _ends_of(held, port[1])
            if held.no_node:
                # `where.Out` of `where = Path(...)`: no node's.
                return ""
            if held.parts is not None and (part := held.parts.held.get(port[1])) is not None:
                if part.end is not None and not held.parts.mapping:
                    return part.end
            if held.lost or held.parts is not None:
                return _NotRead(_expr_to_code(end) if flow.parent is None else "")
            return f"{held.unknown}.{port[1]}" if held.unknown else _NotRead("")
        held = self._part_held(of, into)
        if held.key is not None:
            return (held.key, port[1], held.said)
        # `nodes[0].Out`, `n.first.Out`: whichever node it holds then.
        return _NotRead("" if flow.parent is not None else _expr_to_code(end))

    def _held_by(
        self, value: cst.BaseExpression, into: _Body, *, kept: bool = False, own: bool = True
    ) -> _Held:
        """What an expression of a body holds, a node it makes put in the
        drawing: an argument of a helper's call, or what a helper returns.
        `kept` where a name takes it, `own` where its text is the workflow's."""
        flow = into.flow
        if isinstance(value, cst.Name):
            return flow.held(value.value)
        if (part := self._part_held(value, into)) != _Held():
            return part
        if isinstance(value, cst.NamedExpr):
            held = self._held_by(value.value, into, kept=True, own=own)
            _give_to(value.target, held, flow)
            return held
        if isinstance(value, (cst.Tuple, cst.List)):
            if not all(isinstance(element, cst.Element) for element in value.elements):
                return _Held()
            return _Held(
                items=tuple(
                    self._held_by(element.value, into, kept=kept, own=own)
                    for element in value.elements
                )
            )
        if isinstance(value, cst.Call) and _port_of(value) is None:
            return self._read_call(value, into, kept=kept, own=own)
        if _string_constant(value) is None and _port_of(value) is None:
            return _Held()
        end = self._read_end(value, into)
        if isinstance(end, _Held):
            return end
        return _Held() if isinstance(end, _NotRead) or not end else _Held(end=end)

    def _part_held(self, value: cst.BaseExpression, into: _Body) -> _Held:
        """What `n.first` or `nodes["first"]` holds, of an object a name of
        the body holds; nothing known for any other expression."""
        if not isinstance(value, (cst.Attribute, cst.Subscript)):
            return _Held()
        parts = into.flow.held(value.value.value).parts if isinstance(value.value, cst.Name) else None
        if parts is None or parts.mapping is isinstance(value, cst.Attribute):
            return _Held()
        name: str | None = None
        if isinstance(value, cst.Attribute):
            name = value.attr.value
        elif len(value.slice) == 1 and isinstance(value.slice[0].slice, cst.Index):
            name = _string_constant(value.slice[0].slice.value)
        held = parts.held.get(name or "", _Held(lost=True))
        return _Held(lost=True) if held.no_node or held == _Held() else held

    def _parts_made(self, call: cst.Call, into: _Body) -> _Parts | None:
        """The object a call of a body makes of what it is given by name:
        `locals()`, `dict(a=a)`, `SimpleNamespace(a=a, **nodes)`; None for any
        other call, or where a part is not known by its name."""
        from wfpy._project_index import External
        from wfpy._unread_blocks import _cst_dotted

        callee = _cst_dotted(call.func) or ""
        head, _dot, rest = callee.partition(".")
        if isinstance(call.func, cst.Subscript) or head in into.names(self):
            return None
        reader = self._unread_reader()
        bound = reader.index.binding(reader.file, head, runtime=True)
        if bound is None and callee == "locals" and not call.args:
            flow = into.flow
            names = {*flow.env, *flow.ends, *flow.no_node, *flow.lost, *flow.unknown, *flow.parts}
            return _Parts({name: flow.held(name) for name in names}, mapping=True)
        if isinstance(bound, External):
            whole = ".".join(part for part in (bound.module, bound.name, rest) if part)
            if whole != "types.SimpleNamespace":
                return None
        elif bound is not None or callee != "dict":
            return None
        # By name each, or all those of an object with names (`**nodes`).
        spread = {
            id(arg): into.flow.held(arg.value.value).parts
            for arg in call.args
            if arg.star == "**" and isinstance(arg.value, cst.Name)
        }
        if any(
            arg.keyword is None and ((parts := spread.get(id(arg))) is None or not parts.mapping)
            for arg in call.args
        ):
            return None
        given: dict[str, _Held] = {}
        for arg in call.args:
            if arg.keyword is not None:
                given[arg.keyword.value] = self._held_by(arg.value, into)
            elif (parts := spread[id(arg)]) is not None:
                given.update(parts.held)
        return _Parts(given, mapping=callee == "dict")

    def _read_call(
        self,
        call: cst.Call,
        into: _Body,
        *,
        kept: bool,
        written_at: cst.CSTNode | None = None,
        unnamed: bool = False,
        own: bool = True,
    ) -> _Held:
        """What a call of a body gives: what the helper it runs returns, with
        what that helper writes put in the drawing, or the node it makes. One
        that may be no node is drawn as one where a name takes it (`kept`)."""
        flow = into.flow
        held: _Held | None = _Held()
        into.read.add(id(call))
        if self._callee(call.func, flow, (into.place(call) or (0,))[0]) is not None:
            return _Held(no_node=_expr_to_code(call.func))  # it gives None (`_read_connects`)
        if isinstance(call.func, cst.Call):
            self._read_factory(call.func, into)  # `factory(...)()`: one node
        if (parts := self._parts_made(call, into)) is not None:
            return _Held(parts=parts)
        helper = self._helper_called(call, into)
        if helper is not None:
            held = self._read_helper(helper, call, into, kept)
            if held is not None and held != _Held():
                return held
            if held is not None and "nodes" in self._unread_reader().called(
                _expr_to_code(call.func)
            ):
                return held
            if held is None and not kept:
                return _Held()  # said by `_read_helper`: its node has no name here
        callee, known = self._callee_of(call, into)
        makes, why = self._call_makes_node(callee)
        if makes and not known:
            # `lib.Src()` of a helper's own `lib`, not the module's.
            self._say_call_not_read(call, into, ["nodes"])
            return _Held(lost=True)
        left_out: Collection[str] = ()
        # Whether the call names the node's class, no function that makes one.
        direct = helper is None
        if makes and helper is None and (factory := self._factory_named(callee)) is not None:
            # A decorated one: its node is drawn, its connections are said.
            left_out, direct = self._unread_reader().called(callee), False
            if (made := self._made_by_a_factory(factory)) is not None:
                callee = _expr_to_code(made.func)
        if makes is False:
            # A builtin, the standard library, a value's method, a class or
            # function of the project that is no node's type: no node, as in
            # a run.
            if helper is None:
                self._say_call_not_read(call, into)
            # What a function of another file makes of what it is given is
            # none of its own, and one that is not read may give a node, one
            # it is given or one of a type it is given: only a run says which.
            unread = self._written_function(callee) if helper is None else None
            if held is None or (unread is not None and unread.gives):
                return _Held(lost=True)
            return _Held(no_node=callee)
        if makes is None and not kept:
            return _Held()
        if (key := flow.ways.made_before(call)) is not None:
            return _Held(key=key)  # in the turn of a `for` read before this one
        name = self._made_name(callee)
        loc = into.loc(written_at or call, self.file_path)
        made_in: dict[str, Any] | None = None
        if flow.call_site is not None:
            # A helper's: a line of the workflow's own body, its call there, as
            # the run's document says it, and beside it where the helper does.
            line, column = flow.call_site
            made_in = loc
            loc = {"file": self.file_path, "line": line}
            if column is not None:
                loc["column"] = column + 1
        node: dict[str, Any] = {
            "id": name,
            "ref": callee,
            "kind": "task",
            "args": [
                self._resolve_expr_code(arg.value, flow.bindings)
                for arg in call.args
                if arg.keyword is None
            ],
            "kwargs": {
                _expr_to_code(arg.keyword): self._resolve_expr_code(arg.value, flow.bindings)
                for arg in call.args
                if arg.keyword is not None
            },
            "scope": "scope:root",
            **({"unnamed": True} if unnamed else {}),
            **({"location": loc} if loc else {}),
            **({"madeAt": made_in} if made_in else {}),
        }
        # A node of the body: its key until it is named, the name it was made
        # with, the type that name is counted by, where it was made.
        key = node["_key"] = flow.new_key()
        node["_made"] = name
        node["_type"] = callee.rsplit(".", 1)[-1].split("(")[0].strip()
        node["_at"] = flow.call_site or into.place(call)
        node["_when"] = flow.ways.when
        node["_copied"] = tuple(loop.line for loop in flow.ways.loops)
        if node["_type"] in flow.ways.uncounted:
            node["_uncounted"] = True
        flow.ways.note_made(call, key)
        flow.made[key] = node
        if not (direct and self._surely_makes(call, into)):
            self._doubted[id(node)] = node
        self._say_type_not_read(node, why)
        # A call a helper returns is written in the helper, not in the
        # workflow: its text is the helper's (the runtime's says none either).
        self._made_by(node, call, read=own)
        into.nodes.append(node)
        if "connections" in left_out:
            self._say_call_not_read(call, into, left_out, gives=key)
        return _Held(key=key)

    def _surely_makes(self, call: cst.Call, into: _Body) -> bool:
        """Whether every run makes the node of ``call``, which names its class:
        one that comes to the line, and in a helper to the helper's call."""
        flow = into.flow
        if flow.ways.depth:
            return False  # in an `if` or a `for` of the body
        line = (into.place(call) or (0,))[0]
        called = (flow.call_site or (line,))[0]
        return flow.sure and line in flow.reach and called in flow.root.reach

    def _read_factory(self, call: cst.Call, into: _Body) -> None:
        """The call of what makes a node's type (`factory(...)` of
        `factory(...)()`), which may connect what it is given beside it."""
        into.read.add(id(call))
        helper = self._helper_called(call, into)
        if helper is not None and "connections" in self._unread_reader().called(
            *cast(Any, self._called_as(call, into))
        ):
            self._read_helper(helper, call, into, kept=False)
        else:
            self._say_call_not_read(call, into)

    def _callee_of(self, call: cst.Call, into: _Body) -> tuple[str, bool]:
        """What a call of a body calls, by the module's names, and whether
        that is known: a name a helper binds itself (`lib.Src()` of its
        parameter `lib`) is not the module's of that name."""
        from wfpy._unread_blocks import _cst_dotted

        flow = into.flow
        callee = self._resolve_expr_code(call.func, flow.bindings)
        written = None if isinstance(call.func, cst.Subscript) else _cst_dotted(call.func)
        if written is None:
            return callee, True
        head, dot, rest = written.partition(".")
        if head not in into.names(self):
            return callee, True
        if (function := flow.functions.get(head)) is not None:
            return function + dot + rest, True
        if flow.owners.get(head, ("", False))[1]:
            return flow.owners[head][0] + dot + rest, True  # `cls()`
        return callee, flow.parent is None or callee != written

    def _helper_called(self, call: cst.Call, into: _Body) -> Helper | None:
        """The function of the project a call of a body runs, where it is
        known (`_helper_calls`)."""
        named = self._called_as(call, into)
        if named is None or isinstance(call.func, cst.Subscript):
            return None
        return self._helper_named(*named)

    def _helper_named(self, callee: str, made_by: str | None = None) -> Helper | None:
        from wfpy._helper_calls import Helpers

        reader = self._unread_reader()
        cached = self.__dict__.get("_helpers")
        if cached is None or cached[0] is not reader:
            cached = self._helpers = (reader, Helpers(self.file_path, reader.index))
        return cast("Helper | None", cached[1].of(callee, made_by))

    def _called_as(self, call: cst.Call, into: _Body) -> tuple[str, str | None] | None:
        """What a call of a body calls, by the module's names, and, where it
        is an object (`kit(a, b)`) or a method of one, the call that makes
        the object, in the body or in the module; None for a name of the body
        that holds neither a function of the module nor such an object."""
        from wfpy._unread_blocks import _cst_dotted

        if isinstance(call.func, cst.Attribute) and isinstance(call.func.value, cst.Call):
            # `Wiring().wire(a, b)`
            made_by = _cst_dotted(call.func.value.func)
            known = made_by and made_by.partition(".")[0] not in into.names(self)
            return (f"_.{call.func.attr.value}", made_by) if known else None
        callee = _cst_dotted(call.func)
        if callee is None:
            return None
        head, dot, rest = callee.partition(".")
        if head not in into.names(self):
            return callee, self._unread_reader().made_by(head)
        if head in into.flow.owners:
            # `self.join(x, y)`, `cls.join(x, y)` in a method.
            owner, is_class = into.flow.owners[head]
            return (owner + dot + rest, None) if is_class else (callee, owner)
        if head in into.flow.no_node:
            return callee, into.flow.no_node[head]
        function = into.flow.functions.get(head)
        return None if function is None else (function + dot + rest, None)

    def _read_helper(
        self, helper: Helper, call: cst.Call, into: _Body, kept: bool
    ) -> _Held | None:
        """What a helper's call gives, with the nodes and the edges its body
        makes for this call put in `into`; None where it is not read, which
        is said where it writes anything of the graph."""
        from wfpy._helper_calls import given

        flow = into.flow
        flow.helped[0] += 1
        if flow.helped[0] > MOST_HELPER_CALLS:
            self._say_call_not_read(call, into)
            return _Held(lost=True)
        here = helper.file == Path(self.file_path).resolve()
        engine = self if here else self._engine_of(helper.file)
        function = engine._function_on_line(helper.line) if engine is not None else None
        if engine is None or function is None or helper in into.helpers:
            self._say_call_not_read(call, into)
            return _Held() if helper in into.helpers else None
        arguments = given(function, call, self.module, on_first=helper.on_first)
        # Each argument once, in the order of the call: one may make a node.
        held = [self._held_by(value, into) for value in arguments.every]
        inner = flow.helper(into.place(call), _expr_to_code(call.func))
        inner.fn = function
        line = (into.place(call) or (0,))[0]
        inner.sure = flow.sure and (flow.parent is None or line in flow.reach)
        inner.reach = engine._unread_reader().connects(helper.line)
        engine._note_gone_calls(helper.line, inner)
        for name, number in arguments.values.items():
            inner.give(name, _of_a_helper(held[number], here=here))
            function_name = self._function_name(arguments.every[number], into)
            if here and function_name is not None:
                inner.functions[name] = function_name
            passed = arguments.every[number]
            if (joins := self._callee(passed, flow, line)) is not None:
                inner.connects[name] = joins
            text = self._resolve_expr_code(arguments.every[number], flow.bindings)
            # Of another file, only a string says there what it says here.
            if here or own_port_name(text) is not None:
                inner.bindings[name] = text
        for name, default in arguments.defaults.items():
            inner.bindings[name] = _expr_to_code(default)
            if (joins := engine._callee(default, _Flow(), 0)) is not None:
                inner.connects[name] = joins  # `by=connect`, of its file's top level
            if (own := _string_constant(default)) is not None:
                inner.ends[name] = _OwnPort(own)
        if helper.on_first:
            self._give_its_object(function, call, into, inner, here=here)
        said, inner.unread = inner.unread, inner.unread if here else []
        if not here:
            engine._made_counts = {}
        body = function.body
        if isinstance(body, cst.SimpleStatementSuite):
            # `def wire(a, b): connect(a.Out, b.In)`
            body = cst.IndentedBlock(body=[cst.SimpleStatementLine(body=body.body)])
        assert isinstance(body, cst.IndentedBlock)
        reading = _Body(inner, engine._source_positions() or {}, function, into.file)
        reading.helpers, reading.kept = into.helpers | {helper}, kept
        engine._read_body(body, reading)
        if reading.may_have_ended and here:
            self._given_after_all(function, call, reading, into)
        elif missed := {word for _stmt, writes in reading.missed for word in writes}:
            self._say_call_not_read(call, into, missed, gives=reading.returned.key)
        if not here:
            if reading.nodes:
                # The type of a node is read in the file that makes it: a
                # helper of another file that makes one is not followed.
                self._say_call_not_read(
                    call, into, {"nodes", *self._what_a_call_writes(call, into, given_a_node=False)}
                )
                return None
            said.extend(entry for entry in inner.unread if entry not in said)
        into.nodes.extend(reading.nodes)
        into.edges.extend(reading.edges)
        into.types.update(reading.types)
        if not flow.fact(_returns_in, function):
            return _Held()
        return _of_a_helper(reading.returned, here=here)

    def _give_its_object(
        self, function: cst.FunctionDef, call: cst.Call, into: _Body, inner: _Flow, *, here: bool
    ) -> None:
        """The first parameter of a method: the object, or the class, it is
        called on, whose other methods the method may call (`self.join(x)`)."""
        params = [*function.params.posonly_params, *function.params.params]
        if not params:
            return
        name, named = params[0].name.value, self._called_as(call, into)
        if not here or named is None:
            inner.lost.add(name)  # its class is a name of another file
            return
        callee, made_by = named
        of_class = any(_expr_to_code(d.decorator) == "classmethod" for d in function.decorators)
        inner.owners[name] = (made_by or callee.rpartition(".")[0], of_class)

    def _child_blocks(self, stmt: cst.BaseStatement) -> Iterable[cst.IndentedBlock]:
        if isinstance(stmt, cst.With):
            if isinstance(stmt.body, cst.IndentedBlock):
                yield stmt.body
            return
        if isinstance(stmt, (cst.If, cst.For, cst.While, cst.Try)):
            if isinstance(stmt.body, cst.IndentedBlock):
                yield stmt.body
            if isinstance(stmt, cst.If) and isinstance(stmt.orelse, cst.Else):
                if isinstance(stmt.orelse.body, cst.IndentedBlock):
                    yield stmt.orelse.body
            if isinstance(stmt, (cst.For, cst.While)) and isinstance(stmt.orelse, cst.Else):
                if isinstance(stmt.orelse.body, cst.IndentedBlock):
                    yield stmt.orelse.body
            if isinstance(stmt, cst.Try):
                for handler in stmt.handlers:
                    if isinstance(handler.body, cst.IndentedBlock):
                        yield handler.body
                if isinstance(stmt.orelse, cst.Else) and isinstance(stmt.orelse.body, cst.IndentedBlock):
                    yield stmt.orelse.body

    def _update_function_body(self, fn: cst.FunctionDef, new_body: cst.IndentedBlock) -> None:
        """Give workflow def `fn` (that node, not every def of its name: a
        factory and the workflow it builds are often named alike) `new_body`."""
        self._replace_node(fn, fn.with_changes(body=new_body))

    def _port_expr_from_spec(self, spec: Any) -> str:
        if isinstance(spec, str):
            return spec
        if isinstance(spec, dict):
            kind = spec.get("type")
            if kind == "workflow":
                name = str(spec.get("name", ""))
                if not name:
                    raise RewriteError(message="workflow port requires name")
                return python_literal(name)
            if kind == "actor":
                actor = str(spec.get("actor", ""))
                port = str(spec.get("port", ""))
                if not actor or not port:
                    raise RewriteError(message="actor port requires actor and port")
                return f"{actor}.{port}"
        raise RewriteError(message="Invalid port spec")

    def end_given(self, given: str, side: str) -> tuple[str, bool]:
        """One end of a connection as a request gives it, by an id of the
        graph this engine draws (`n:b:p:Out`, `wf:in:Text`) or by an
        expression (`b.Out`): the end as an expression, and whether an id may
        stand on `side` of a connection, `out` for the source. As text, the id
        of an input would be the output of its name.

        An id is read from its start, where its parts are known: what is left
        is the port, whatever its name holds (a workflow's may be `a:p:b`)."""
        text = given.strip()
        of_id = _read_port_id(text)
        if of_id is not None:
            owner, said, word = of_id
            if owner and (of_node := _NODE_PORT_ID.fullmatch(text)) is not None:
                self._named_by_id[owner] = text[2 : of_node.end(1)]
            text = f"{owner}.{word}" if owner else python_literal(word)
            return text, said in (None, side)
        if own_port_name(text) is None:
            plain = plain_end_text(text)
            if _node_and_port(plain)[1].isidentifier():
                text = plain  # `a.In` of `getattr(a, "In")`
        return text, True

    def _drawn_graph(self, workflow: str | None) -> dict[str, Any]:
        """The graph this engine draws of `workflow`, without its children's,
        with the body's call of each edge a helper makes (`_written_at`)."""
        cached = getattr(self, "_drawn_cache", None)
        if cached is None or cached[0] is not self.module or cached[1] != workflow:
            graph = self.export_workflow_graph(
                workflow=workflow, include_nested=False, _with_calls=True
            )
            cached = self._drawn_cache = (self.module, workflow, graph)
        return cast("dict[str, Any]", cached[2])

    def _drawn_nodes(self, workflow: str | None) -> list[dict[str, Any]]:
        """The nodes of the graph this engine draws of `workflow`."""
        return cast("list[dict[str, Any]]", self._drawn_graph(workflow)["nodes"])

    def port_as_written(
        self, expr: str, side: str, workflow: str | None = None, *, shown: bool = False
    ) -> str:
        """`expr`, one end of a connection as a request gives it, as the
        source writes it: `<node>.<attribute>`. A port is drawn by its name
        (`A = Port[str](name="X")` is `X`), and only its attribute reaches it
        in Python (`b.A`), so `b.X` is written `b.A`.

        `side` is the side of the node the end is on (`out` for a source), by
        which an input and an output of one name are told apart. `shown` is
        for a name read off a diagram, where another port's attribute may be
        that word; an expression is Python, and an attribute goes first.
        Refused where no port is meant, and where the attribute is not known:
        a name `shown` of a class whose ports are not all read, unless a
        connection of the workflow writes it. An end that is no
        `<node>.<port>`, or names no node, is given back."""
        fn, _body = self._get_workflow_body(workflow)
        node, given = _node_and_port(expr)
        texts = self._texts_of_port(fn, node, given, side, shown)
        # An attribute of the port is kept as it is given (`Input = In`).
        return expr if not texts or f"{node}.{given}" in texts else texts[0]

    def _texts_of_port(
        self, fn: cst.FunctionDef, node: str, given: str, side: str, shown: bool
    ) -> list[str]:
        """Every way a connection of workflow `fn` may write the port `given`
        of `node` (`port_as_written`), the attribute that declares it first;
        none when `node` is no node of `fn` the drawing reads, nor one whose
        class the lines that make it say (`_words_by_makings`)."""
        if words := self._words_by_makings(fn, node, given, side, shown).words:
            return [f"{node}.{word}" for word in words]
        if not self._is_of_no_block(fn, node):
            return []
        nodes, edges, _types = self._static_reading(fn)
        found: list[list[str]] = []
        for ref in dict.fromkeys(str(n.get("ref", "")) for n in nodes if n.get("id") == node):
            of_class = {str(n.get("id", "")) for n in nodes if str(n.get("ref", "")) == ref}
            written = {
                str(end.get("port", ""))
                for edge in edges
                for end in (edge.get("from"), edge.get("to"))
                if isinstance(end, dict)
                and end.get("kind") == "node"
                and end.get("nodeId") in of_class
            }
            found.append(self._attributes_of_port(ref, node, given, side, shown, written))
        if any(attributes != found[0] for attributes in found):
            raise RewriteError(
                message=(
                    f"{node} is a node of more than one class here, and {given!r} is not one port "
                    "of them all: write this connection in the file"
                ),
                diagnostic={"code": "ambiguous_port", "node": node, "port": given},
            )
        return [f"{node}.{attribute}" for attribute in found[0]] if found else []

    def _static_reading(
        self, fn: cst.FunctionDef
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]:
        """The nodes, the edges and the types of workflow `fn`, read once for
        the module as it stands: to be asked of, never changed."""
        cached = self.__dict__.get("_ends_cache")
        if cached is None or cached[0] is not self.module or cached[1] is not fn:
            body = cast(cst.IndentedBlock, fn.body)
            # What Python warns of as it reads the file (an unknown escape) is
            # not this edit's to say.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                reading = self._collect_static_graph_items(body, workflow_fn=fn)
            cached = self._ends_cache = (self.module, fn, reading)
        return cast(
            "tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, str]]", cached[2]
        )

    def _reading_of(self, name: str) -> Reading:
        """What single lines give `name`, wherever they are."""
        empty = cst.IndentedBlock([])
        return Reading(empty, (name,), (), self._origins(), makes=self._makes_node)

    def _makings_of(
        self, fn: cst.FunctionDef, name: str, within: tuple[cst.FunctionDef, ...] = ()
    ) -> list[tuple[str | None, cst.CSTNode]]:
        """Each line of function `fn`, in a block or not, that may give `name`
        a node, with the type it makes one of as the file writes it: None
        where that is not read (an item of what a helper returns, a `with ...
        as`). A line known to give a value is left out. `within` are the
        functions whose calls led to `fn`."""
        makings: list[tuple[str | None, cst.CSTNode]] = []
        # The other names of the node, each with the line that takes it.
        others: dict[str, cst.CSTNode] = {}
        for one in (order := [name]):
            reading, bound = self._reading_of(one), False
            for at in givers(fn.body):
                given = [reading.given_by(at)]
                if isinstance(at, cst.Match):
                    given = [reading.matched_by(at, case) for case in at.cases]
                bound = bound or any(one in names for names in given)
                if all(names.get(one, False) is False for names in given):
                    continue
                for value in _one_of(_value_given(at, one)):
                    if value is not None and reading.gives(value) is False:
                        continue
                    if isinstance(value, cst.Name):
                        if value.value not in order:
                            others[value.value] = at
                            order.append(value.value)
                    elif isinstance(value, cst.Call):
                        makings += [(ref, at) for ref in self._types_made(fn, value, within)]
                    else:
                        makings.append((None, at))
            if not bound and one in others:
                makings.append((None, others[one]))  # a parameter, or a name of the module
        return makings

    def _types_made(
        self, fn: cst.FunctionDef | None, call: cst.Call, within: tuple[cst.FunctionDef, ...]
    ) -> list[str | None]:
        """The type `call`, a call in `fn` (None: in no function), makes a node
        of, by itself or through a helper of the file that ends by returning
        the one node it made: None where that is not read. `within` is
        `_makings_of`'s."""

        def own(ref: str, of: cst.FunctionDef | None) -> bool:
            return of is not None and ref.split(".")[0] in self._locals_of(of)

        ref = self._resolve_expr_code(call.func)
        if own(ref, fn):
            return [None]  # a parameter's class, or one the body binds itself
        made_in = self._factory_named(ref) if isinstance(call.func, cst.Name) else None
        if made_in is not None and isinstance(made_in.body, cst.IndentedBlock):
            from wfpy._helper_calls import given

            decorators = [_callee(dec.decorator) for dec in made_in.decorators]
            kept = decorators and all(self._origins().of(one) in _KEEPS for one in decorators)
            if self._given_two(ref) or not (kept or self._helper_named(ref) is not None):
                return [None]  # another function may stand in its place
            returns = [node for node in givers(made_in.body) if isinstance(node, cst.Return)]
            last = made_in.body.body[-1] if made_in.body.body else None
            ends = isinstance(last, cst.SimpleStatementLine) and last.body[0] in returns
            if len(returns) != 1 or not ends or made_in in within:
                return [None]
            returned = returns[0].value
            if isinstance(returned, cst.Name):
                around = (*within, *([fn] if fn else []))
                makings = self._makings_of(made_in, returned.value, around)
                return [made for made, _at in makings] or [None]
            if not isinstance(returned, cst.Call):
                return [None]
            ref = self._resolve_expr_code(returned.func)
            arguments = given(made_in, call, self.module, on_first=False)
            taken = arguments.defaults.get(ref)
            if ref in arguments.values:
                taken = arguments.every[arguments.values[ref]]
            if taken is not None:
                ref = self._resolve_expr_code(taken)
            if own(ref, made_in if taken is None else fn):
                return [None]
        # A call that is known to make no node, as `copy(node)`, may give one back.
        return [None if self._call_makes_node(ref)[0] is False else ref]

    def _words_by_makings(
        self, fn: cst.FunctionDef, node: str, given: str, side: str, shown: bool
    ) -> _Makings:
        """For a `node` whose name a block of the body binds, the drawing
        reading that block or not, the attributes that hold the port `given` in
        every type the lines that make it say (`_makings_of`). Where one of
        them does not say its type, or a type its every port, or two write
        the port otherwise, none and those lines: the port is then written as
        it is given, which is right where it has no `name=`. What a connection
        of the workflow writes is no guess. Refused where every type that
        makes the node is read whole and has no such port."""
        if self._is_of_no_block(fn, node):
            return _Makings()
        makings, connects = self._makings_of(fn, node), self._connects(fn)
        written = {
            end[1]
            for call in givers(fn.body)
            if isinstance(call, cst.Call) and connects(call)
            for end in (_port_of(arg.value) for arg in call.args)
            if end is not None and isinstance(end[0], cst.Name) and end[0].value == node
        }
        held: dict[str, list[str]] = {}
        lines = {ref: next(at for made, at in makings if made == ref) for ref, _at in makings}
        unread: dict[str, cst.CSTNode] = {}
        without: list[RewriteError] = []
        for ref in dict.fromkeys(ref for ref, _at in makings if ref is not None):
            try:
                held[ref] = self._attributes_of_port(ref, node, given, side, shown, written)
            except RewriteError as refused:
                code = (refused.diagnostic or {}).get("code")
                if code == "port_not_read":
                    unread[ref] = lines[ref]
                elif code == "port_not_found":
                    without.append(refused)  # not the class of the node that has it
                else:
                    raise
        unmade = [at for ref, at in makings if ref is None]
        if without and not (held or unread or unmade):
            raise without[0]
        first, *others = held.values() if held else [[]]
        common = [word for word in first if all(word in one for one in others)]
        if common and not (unread or unmade):
            return _Makings(common)
        if given in written:
            return _Makings()
        otherwise = {ref: (words[0], lines[ref]) for ref, words in held.items()}
        return _Makings([], unmade, unread, {} if unread or unmade else otherwise, not makings)

    def _is_of_no_block(self, fn: cst.FunctionDef, node: str) -> bool:
        """Whether `node` is a node the drawing of `fn` has, whose name holds
        it alone: no part of an `if` or of a `for` binds that name."""
        body = cast(cst.IndentedBlock, fn.body)
        bound = self._once("names of blocks", fn, "", lambda: _names_blocks_bind(body))
        nodes = self._static_reading(fn)[0]
        return node not in bound and any(drawn.get("id") == node for drawn in nodes)

    def _port_not_read(
        self, workflow: str | None, given: str, side: str, written: str, shown: bool, did: str
    ) -> list[_PortNotRead]:
        """What to warn of for the port `given` of a new line, that is written
        as `written` though the class of its node is not read, or two makings
        of the node write it otherwise (`_words_by_makings`); nothing where
        the line is right. A port not `shown` is the caller's own Python: it
        is said for a class that is found and has no such port as far as the
        source tells. Read before the edit, and said after it
        (`_warn_not_read`)."""
        node, port = _node_and_port(given)
        if not node:
            return []  # a port of the workflow itself, or an expression
        fn, _body = self._get_workflow_body(workflow)
        read = self._words_by_makings(fn, node, port, side, shown)
        if not (read.told or read.unread or (shown and (read.unmade or read.nowhere))):
            return []
        return [_PortNotRead(read, node, port, written, shown, did)]

    def _warn_not_read(self, not_read: Iterable[_PortNotRead]) -> None:
        """Say what `_port_not_read` found, once the edit is made: a line of
        the message is one of the file as the edit leaves it."""
        self.warnings += [self._said_not_read(*one) for one in not_read]

    def _said_not_read(
        self, read: _Makings, node: str, port: str, written: str, shown: bool, did: str
    ) -> dict[str, Any]:
        line_says = (
            f"The line says '{written}'. If the class writes that port with another word, "
            "the line fails or connects another port: use that word."
        )
        if read.told:
            words = [
                f"'{node}.{word}' for {ref} ({self._at_lines([at])})"
                for ref, (word, at) in read.told.items()
            ]
            places = [at for _word, at in read.told.values()]
            apart = len({self._line_of(at) for at in places}) == len(places)
            message = (
                f"but '{port}' is {', '.join(words[:-1])} and {words[-1]}, and the line says "
                f"'{written}'. "
                + ("" if apart else "Make each node on a line of its own. ")
                + "Put one connection below each of those lines instead, with its own word."
            )
        elif shown and (read.unmade or read.nowhere):
            places = [*read.unmade, *read.unread.values()]
            at = f" ({self._at_lines(places)})" if places else ""
            message = f"but wfpy cannot read how '{node}' is made{at}. {line_says}"
        else:
            places = list(read.unread.values())
            classes = " and ".join(f"'{ref}'" for ref in read.unread)
            message = (
                f"but wfpy cannot read every port of '{node}', made by {classes} "
                f"({self._at_lines(places)}). {line_says}"
            )
        line = min((found for at in places if (found := self._line_of(at))), default=None)
        return {
            "code": "port_not_read",
            "message": f"{self._said(did)}, {message}",
            "name": node,
            **({"line": line} if line else {}),
        }

    def _at_lines(self, places: list[cst.CSTNode]) -> str:
        """`line 3`, or `lines 3, 5 and 8`."""
        lines = [str(line) for line in sorted({self._line_of(at) or 0 for at in places})]
        return f"lines {', '.join(lines[:-1])} and {lines[-1]}" if lines[1:] else f"line {lines[0]}"

    def _attributes_of_port(
        self, ref: str, node: str, given: str, side: str, shown: bool, written: set[str]
    ) -> list[str]:
        """The attributes that hold the port `given` of `node`, a node of
        `ref`; `written` are those the workflow's connections write."""
        from wfpy._action_keys import told_whole
        from wfpy._project_index import (
            declared_as,
            declared_ports,
            ports_told,
            reads_every_port,
        )

        index = self._project()
        ports = (declared_ports(index, self.file_path, ref) if ref else None) or []
        found_as = declared_as(index, self.file_path, ref) if ref else None
        workflow = found_as is not None and found_as[0] == "workflow"

        def by_its_name() -> list[str]:
            if given.isidentifier() and not keyword.iskeyword(given):
                return [given]
            raise RewriteError(
                message=(
                    f"Python cannot write {node}.{given}: {given!r} is not a plain name. "
                    f"Give this port of {ref} another name, or write the connection in the "
                    f"file, with getattr({node}, {given!r})"
                ),
                diagnostic={"code": "invalid_expression", "node": node, "port": given},
            )

        if workflow:
            # A workflow's port is written by its name.
            if any(p["name"] == given for p in ports):
                return by_its_name()
            if ports_told(index, self.file_path, ref) is not None:
                raise RewriteError(
                    message=f"'{ref}' has no port '{given}'",
                    diagnostic={"code": "port_not_found", "entityType": ref, "port": given},
                )
            return [given]

        def attributes(port: dict[str, Any]) -> list[str]:
            return [port["attr"], *port["aliases"]]

        read = cast("list[dict[str, Any]]", ports)
        looks = [
            [port for port in read if given in attributes(port)],
            [port for port in read if port["name"] == given and not port["nameUnread"]],
        ]
        if shown:
            looks.reverse()
        # The first word that is a port's says which is meant, whatever side it
        # is on: a connection the wrong way round is refused for that, by the
        # port it names. `side` tells an input and an output of one name apart.
        named = next((look for look in looks if look), [])
        sided = [p for p in named if p["direction"] == side or not p["declared"]]
        meant = sided or named
        if len(meant) == 1:
            return attributes(meant[0])
        if meant:
            shared = next((str(p["sharesName"]) for p in read if p.get("sharesName")), None)
            both = " and ".join(str(port["attr"]) for port in meant)
            raise RewriteError(
                message=shared
                or f"{given!r} is two ports of {ref}, {both}: write this connection in the file",
                diagnostic={"code": "ambiguous_port", "node": node, "port": given},
            )
        if given in written:
            return by_its_name()  # the file's own word, by `getattr` where it is no plain one
        if not (shown or given.isidentifier()):
            return [given]  # an expression that is no port
        if ref and reads_every_port(index, self.file_path, ref):
            if found_as is not None and told_whole(index, found_as[1]):
                raise RewriteError(
                    message=f"'{ref}' has no port '{given}'",
                    diagnostic={"code": "port_not_found", "entityType": ref, "port": given},
                )
        elif not shown:
            return [given]  # Python as the caller writes it, an id's attribute included
        raise RewriteError(
            message=(
                f"wfpy cannot read the ports of {ref or node}, so it does not know how the file "
                f"writes {node}.{given}: write this connection in the file"
            ),
            diagnostic={"code": "port_not_read", "node": node, "port": given},
        )

    def _project(self) -> Any:
        """The project's files, this one as the engine holds it, for an edit:
        a file that does not parse is not read (`ProjectIndex`)."""
        from wfpy._project_index import ProjectIndex

        cached = getattr(self, "_edit_index_cache", None)
        if cached is None or cached[0] is not self.module:
            index = ProjectIndex.for_file(self.file_path)
            index.quiet = True
            index.use_text(self.file_path, self.module.code)
            cached = self._edit_index_cache = (self.module, index)
        return cached[1]

    def _ensure_identifier(self, name: str) -> None:
        """A name the edit writes as Python: an identifier, not a keyword
        (`class = Text()`, `None = Text()` do not parse)."""
        if not name.isidentifier() or keyword.iskeyword(name):
            raise RewriteError(
                message=f"Invalid identifier: {name}"
                + (" (a Python keyword)" if keyword.iskeyword(name) else ""),
                diagnostic={"code": "invalid_identifier", "name": name},
            )

    # ── Operations ───────────────────────────────────────────────────────

    def create_node(
        self,
        *,
        workflow: str | None = None,
        type: str,
        name: str,
        params: dict[str, Any] | None = None,
        expressions: dict[str, Any] | None = None,
        importFrom: str | None = None,
        definedIn: str | None = None,
        scope: str | None = None,
    ) -> None:
        """`name = type(...)` in the workflow, in the part `scope` of an `if` or
        a `for` where one is given (`_python_blocks`): `params` as literals of
        their values, then `expressions` as written (`text=FRONT_OPTIONS`), in
        the order given. A type this file does not bind is imported: from
        `importFrom` when given, else from where the project defines it --
        in file `definedIn` when given (a name two modules define), with
        `importFrom`, if given too, one of the modules it is imported from."""
        self._ensure_identifier(name)
        type_name = str(type).strip()
        if not type_name.isidentifier() or keyword.iskeyword(type_name):
            raise RewriteError(message=f"Invalid type name: {type_name}", diagnostic={"code": "invalid_type"})
        fn, body = self._get_workflow_body(workflow)
        if scope is not None:
            body = self._suite_named(fn, scope)
        self._refuse_taken(fn, name, [body])
        self._refuse_shadowing(fn, name, type_name)
        twice = self._joined_twice(fn) if scope is not None else []
        target_body = list(body.body)
        # The line the node lands on: an expression reads the workflow's
        # names bound above it, not one a later statement binds.
        at = self._find_insert_index(target_body, "node")
        landing = self._line_of(target_body[at]) if at < len(target_body) else self._line_after(target_body[-1])
        block_indent = self._indent_of(target_body[min(at, len(target_body) - 1)]) if target_body else ""
        args: list[cst.Arg] = []
        written: set[str] = set()
        reads: list[cst.BaseExpression] = []
        for key in (*(params or {}), *(expressions or {})):
            self._refuse_variadic(type_name, str(key), name)
        for key, value in (params or {}).items():
            if not str(key).isidentifier() or keyword.iskeyword(str(key)):
                raise RewriteError(message=f"Invalid parameter name: {key}", diagnostic={"code": "invalid_parameter_name"})
            args.append(_keyword_arg(str(key), cst.parse_expression(python_literal(value))))
            written.add(str(key))
        for key, text in (expressions or {}).items():
            if not str(key).isidentifier() or keyword.iskeyword(str(key)):
                raise RewriteError(message=f"Invalid parameter name: {key}", diagnostic={"code": "invalid_parameter_name"})
            if str(key) in written:
                raise RewriteError(
                    message=f"parameter '{key}' is given twice, as a value and as an expression",
                    diagnostic={"code": "invalid_parameter_name"},
                )
            value = _rebased(_parse_user_expression(text, f"the value of {name}.{key}"), block_indent)
            self._refuse_unbound(value, fn, f"the value of {name}.{key}", landing)
            reads.append(value)
            args.append(_keyword_arg(str(key), value))
            written.add(str(key))
        place = self._place(fn, [body], "node", reads)
        if place is None:
            self._refuse_no_place(fn, body, reads, f"'{name}' was not added")
        # Where the type comes from is settled before anything is written.
        # A task or workflow of the project wins over a builtin of the name
        # (`@workflow def filter`) unless this file binds the name itself.
        import_from = str(importFrom).strip() if importFrom else ""
        bound = self._binds(type_name, fn, builtins=False)
        defined_in = str(definedIn).strip() if definedIn else ""
        if defined_in:
            target = self._defined_in(type_name, defined_in)
            if bound:
                self._refuse_bound_elsewhere(type_name, target)
            else:
                import_from = self._project_module_of(type_name, target, import_from)
        elif not bound and not import_from:
            try:
                import_from = self._project_module_of(type_name)
            except RewriteError as refused:
                if (refused.diagnostic or {}).get("code") != "type_not_found" or not self._binds(type_name, fn):
                    raise
                bound = True  # a builtin, which nothing of the project hides
        assign = cst.Assign(
            targets=[cst.AssignTarget(target=cst.Name(name))],
            value=cst.Call(func=cst.Name(type_name), args=args),
        )
        new_stmt_body, stmt = self._with_line(
            target_body, place[1], cst.SimpleStatementLine([assign])
        )
        self._replace_node(body, body.with_changes(body=new_stmt_body))
        # A type defined in another module, the way a workflow instance's is,
        # needs its import; one this file already binds does not.
        if import_from and not bound:
            self._set_module(self._ensure_import(self.module, import_from, [type_name]))
        self._warn_in_doubt(workflow, stmt, reads, "Added")
        if scope is not None:
            self._warn_of_two_producers(workflow, twice, name)

    def _module_bindings(self) -> dict[str, tuple[str, cst.CSTNode]]:
        """Each name the top level of this file binds as it runs: what binds
        it (a definition, an import, an assignment) and the statement -- one
        under a top-level `try` / `if` (an optional import) included, not
        one under `if TYPE_CHECKING:`, which never runs."""
        return _block_bindings(self.module.body)

    def _module_level_names(self) -> set[str]:
        """Names a top-level definition, import or assignment binds in this file."""
        return set(self._module_bindings())

    def _star_imports(self) -> list[cst.ImportFrom]:
        return [
            small
            for stmt in _block_statements(self.module.body)
            if isinstance(stmt, cst.SimpleStatementLine)
            for small in stmt.body
            if isinstance(small, cst.ImportFrom) and isinstance(small.names, cst.ImportStar)
        ]

    def _has_star_import(self) -> bool:
        return bool(self._star_imports())

    def _index(self) -> "ProjectIndex":
        """The project this file is in, read once per op (a create_node asks
        it whether a star import binds the type, then where it is defined)."""
        index = self.__dict__.get("_project_index")
        if index is None:
            from wfpy._project_index import ProjectIndex

            index = ProjectIndex.for_file(self.file_path)
            self.__dict__["_project_index"] = index
        return index

    def _scope_bindings(self, fn: cst.FunctionDef) -> set[str]:
        """The names workflow `fn`'s body can read besides the module's: its
        own parameters and locals, and the parameters and locals of the
        functions it is nested in (a factory's `def make(Stage): @workflow
        def built(): ...`)."""
        names: set[str] = set()
        for scope in (fn, *self._enclosing_functions(fn)):
            names.update(_param_names(scope))
            if isinstance(scope.body, cst.IndentedBlock):
                names.update(_block_bindings(scope.body.body))
        return names

    def _binds(self, name: str, fn: cst.FunctionDef | None = None, builtins: bool = True) -> bool:
        """Whether `name` is in scope in this file: at its top level (a star
        import's names, a module's `__file__` included), a builtin (unless
        `builtins` is False), or -- with `fn`, a workflow -- in the
        functions `fn` is nested in or in `fn` itself."""
        import builtins as builtin_names

        if name in self._module_level_names() or name in _MODULE_DUNDERS:
            return True
        if builtins and hasattr(builtin_names, name):
            return True
        if fn is not None and name in self._scope_bindings(fn):
            return True
        for star in self._star_imports():
            if self._star_binds(star, name):
                return True
        return False

    def _refuse_unbound(
        self, expr: cst.BaseExpression, fn: cst.FunctionDef | None, what: str, at_line: int | None = None
    ) -> None:
        """Refuse an expression that reads a name nothing binds where it is
        written (`fn`'s body at line `at_line`, or the module's top level):
        the file would be written, and the workflow then fail as it is built
        (NameError). A name `fn` binds is its local all through its body,
        so it has to be bound above `at_line` (UnboundLocalError), whatever
        the module binds of the name. Without `at_line` a name `fn` binds in
        any form will do (`case x:`): `_place` puts the line below it. And one
        that uses a port as a value (`p.Out == "PASS"`), which a run refuses."""
        local = self._names_bound_in(fn) if fn is not None else {}
        own = locals_of(fn) if fn is not None and at_line is None else set()
        if fn is not None:
            self._refuse_port_value(expr, fn)
        for name in _free_names(expr):
            if fn is not None and name in local:
                line = local[name]
                if line is None or at_line is None or line < at_line:
                    continue
                raise RewriteError(
                    message=(
                        f"'{name}' is made only at line {line}, below where {what} uses it. "
                        "Move it up, or use another name."
                    ),
                    diagnostic={"code": "name_not_bound", "name": name, "line": line},
                )
            if name not in own and not self._binds(name, fn):
                raise RewriteError(
                    message=(
                        f"Nothing in this file is called '{name}': {what} uses it. "
                        "Define or import it, then try again."
                    ),
                    diagnostic={"code": "name_not_bound", "name": name},
                )

    def _star_binds(self, star: cst.ImportFrom, name: str) -> bool:
        """Whether `from module import *` binds `name`: for a module of the
        project, by reading it; for one outside it, by its `__all__` or its
        public names, read without running it (wfpy's from wfpy itself). A
        module that cannot be read is taken to bind it, as before any of
        this was checked."""
        relative = len(star.relative)
        module = _dotted_name(star.module) if star.module is not None else ""
        index = self._index()
        source: Path | None
        if relative:
            base = Path(self.file_path).resolve().parent
            for _ in range(relative - 1):
                base = base.parent
            parts = [part for part in module.split(".") if part]
            candidate = base.joinpath(*parts) if parts else base
            source = candidate.with_suffix(".py") if parts and candidate.with_suffix(".py").is_file() else candidate / "__init__.py"
            if not source.is_file():
                return True
        else:
            source = index.module_file(module, near=Path(self.file_path))
        if source is not None:
            return index.binding(source, name, runtime=True) is not None
        exported = _external_exports(module)
        return exported is None or name in exported

    def _refuse_shadowing(self, fn: cst.FunctionDef, name: str, type_name: str, renamed: str | None = None) -> None:
        """Refuse an instance name the workflow's body would make local over
        something it reads: the type it instantiates (`av1_refdec =
        av1_refdec()` reads the local before it is bound), a name the module
        binds, a parameter or a local of the factory around the workflow, or
        any other name the body reads and something binds (a builtin, one a
        star import binds) but `renamed`, the instance being renamed."""
        what: str | None = None
        line: int | None = None
        if name == type_name:
            what = f"the type '{type_name}' it instantiates: `{name} = {type_name}()` would read the local '{name}' before it is bound"
        elif name not in self._names_bound_in(fn):  # else another arm has made it local
            bound = self._module_bindings().get(name)
            if bound is not None:
                kind, stmt = bound
                line = self._line_of(stmt)
                what = {
                    "function": f"the function '{name}' of this file",
                    "class": f"the class '{name}' of this file",
                    "import": f"the imported '{name}'",
                    "assignment": f"the module-level '{name}'",
                }[kind]
                if line is not None:
                    what += f" (line {line})"
            else:
                for outer in self._enclosing_functions(fn):
                    if name in _param_names(outer):
                        what = f"the parameter '{name}' of '{outer.name.value}', which the workflow reads"
                        break
                    local = _block_bindings(outer.body.body).get(name) if isinstance(outer.body, cst.IndentedBlock) else None
                    if local is not None:
                        line = self._line_of(local[1])
                        what = f"the '{name}' '{outer.name.value}' binds" + (f" (line {line})" if line is not None else "")
                        break
                else:
                    # A name the body reads that nothing binds hides
                    # nothing: the node is what it was missing.
                    reads = self._names_read_in(fn)
                    reads.pop(renamed or "", None)
                    if name in reads and self._binds(name, fn):
                        line = reads[name]
                        what = f"the '{name}' the workflow reads" + (f" (line {line})" if line is not None else "")
        if what is not None:
            raise RewriteError(
                message=f"a node named '{name}' would hide {what}: choose another name",
                diagnostic={"code": "name_shadows", "name": name, **({"line": line} if line is not None else {})},
            )

    def _names_read_in(self, fn: cst.FunctionDef) -> dict[str, int | None]:
        """Each name workflow `fn`'s body reads, with the first line it is
        read at: the nested scopes' reads included (a helper's, a lambda's,
        a comprehension's), not a name only written (`x = ...`), an
        attribute (`x.Out`'s `Out`) or a keyword (`Text(text=...)`)."""
        engine = self
        read: dict[str, int | None] = {}

        class _Reads(cst.CSTVisitor):
            def _stored(self, target: cst.BaseExpression) -> None:
                # A target binds its names; what it is indexed by is read.
                if isinstance(target, (cst.Tuple, cst.List)):
                    for element in target.elements:
                        self._stored(element.value)
                elif isinstance(target, cst.StarredElement):
                    self._stored(target.value)
                elif isinstance(target, (cst.Attribute, cst.Subscript)):
                    target.visit(self)

            def visit_Name(self, node: cst.Name) -> None:
                read.setdefault(node.value, engine._line_of(node))

            def visit_Attribute(self, node: cst.Attribute) -> bool:
                node.value.visit(self)
                return False

            def visit_Arg(self, node: cst.Arg) -> bool:
                node.value.visit(self)
                return False

            def visit_Param(self, node: cst.Param) -> bool:
                for part in (node.annotation, node.default):
                    if part is not None:
                        part.visit(self)
                return False

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                for decorator in node.decorators:
                    decorator.visit(self)
                node.params.visit(self)
                if node.returns is not None:
                    node.returns.visit(self)
                node.body.visit(self)
                return False

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                for part in (*node.decorators, *node.bases, *node.keywords):
                    part.visit(self)
                node.body.visit(self)
                return False

            def visit_Import(self, node: cst.Import) -> bool:
                return False

            def visit_ImportFrom(self, node: cst.ImportFrom) -> bool:
                return False

            def visit_Global(self, node: cst.Global) -> bool:
                return False

            def visit_Nonlocal(self, node: cst.Nonlocal) -> bool:
                return False

            def visit_AssignTarget(self, node: cst.AssignTarget) -> bool:
                self._stored(node.target)
                return False

            def visit_AnnAssign(self, node: cst.AnnAssign) -> bool:
                self._stored(node.target)
                node.annotation.visit(self)
                if node.value is not None:
                    node.value.visit(self)
                return False

            def visit_For(self, node: cst.For) -> bool:
                self._stored(node.target)
                for part in (node.iter, node.body, node.orelse):
                    if part is not None:
                        part.visit(self)
                return False

            def visit_CompFor(self, node: cst.CompFor) -> bool:
                self._stored(node.target)
                node.iter.visit(self)
                for condition in node.ifs:
                    condition.visit(self)
                if node.inner_for_in is not None:
                    node.inner_for_in.visit(self)
                return False

            def visit_WithItem(self, node: cst.WithItem) -> bool:
                node.item.visit(self)
                if node.asname is not None:
                    self._stored(node.asname.name)
                return False

            def visit_NamedExpr(self, node: cst.NamedExpr) -> bool:
                self._stored(node.target)
                node.value.visit(self)
                return False

            def visit_ExceptHandler(self, node: cst.ExceptHandler) -> bool:
                if node.type is not None:
                    node.type.visit(self)
                node.body.visit(self)
                return False

        fn.body.visit(_Reads())
        return read

    def _blocks_that_bind(self, fn: cst.FunctionDef, name: str) -> list[cst.IndentedBlock]:
        """The blocks of workflow `fn` whose own lines give `name` something;
        the body, where the first line of a block does."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        lines = [
            at
            for at in statements_in(body)
            if isinstance(at.stmt, cst.SimpleStatementLine) and name in bound_in(at.stmt)
        ]
        edit = Body(fn)
        edit.change({id(at.stmt): cst.RemovalSentinel.REMOVE for at in lines})
        return [body] if name in self._names_bound_in(edit.fn) else [at.block for at in lines]

    def _refuse_taken(
        self, fn: cst.FunctionDef, name: str, into: Sequence[cst.IndentedBlock] = ()
    ) -> None:
        """Refuse a node name workflow `fn` already binds: another instance,
        a loop variable, a parameter. A second `x = ...` in one body leaves
        one node where the diagram drew two, or rebinds what a `connect`
        reads. A name that only other arms of an `if` bind is free in each of
        the blocks `into`: one arm runs, and a line below reads its node."""
        bound = self._names_bound_in(fn)
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        for block in into if name in bound else ():
            edit = Body(fn)
            empty = [cst.SimpleStatementLine([cst.Pass()])]
            edit.change({id(arm): arm.with_changes(body=empty) for arm in beside(body, block)})
            bound = self._names_bound_in(edit.fn)
            if name in bound:
                break
        if name in bound:
            line = bound[name]
            raise RewriteError(
                message=f"'{name}' is already a name in this workflow"
                + (f" (line {line})" if line is not None else "")
                + ": choose another name",
                diagnostic={"code": "name_exists", "name": name, **({"line": line} if line is not None else {})},
            )
        # A node and a port of one workflow are drawn apart, but renamed by
        # their name alone: the node would be renamed for the port.
        declared = self._workflow_port_names(fn)
        if name in declared["inputs"] or name in declared["outputs"]:
            raise RewriteError(
                message=f"'{name}' is a port of this workflow: choose another name",
                diagnostic={"code": "name_exists", "name": name, "port": name},
            )

    def _refuse_node_named(self, fn: cst.FunctionDef, name: str) -> None:
        """Refuse a port name of workflow `fn` that one of its nodes has:
        renamed by that name, the node would be renamed for the port."""
        if self._body_assigns(fn, name):
            raise RewriteError(
                message=f"'{name}' is the name of a node of this workflow: choose another name",
                diagnostic={"code": "name_exists", "name": name},
            )

    def _names_of_a_helper(self, fn: cst.FunctionDef) -> set[str]:
        return set(self._names_bound_in(fn))

    def _names_bound_in(self, fn: cst.FunctionDef) -> dict[str, int | None]:
        """The names workflow `fn` binds itself, each with the line it is
        bound at: its parameters, and what its body assigns -- an instance,
        a loop or `with` variable, an import, a nested def or class. A
        nested scope's own names (a helper's locals, a comprehension's
        variable) are not the workflow's."""
        engine = self
        bound: dict[str, int | None] = {}
        params = fn.params
        every = [*params.posonly_params, *params.params, *params.kwonly_params]
        for star in (params.star_arg, params.star_kwarg):
            if isinstance(star, cst.Param):
                every.append(star)
        for param in every:
            bound.setdefault(param.name.value, engine._line_of(param))

        def bind(target: cst.BaseExpression, at: cst.CSTNode) -> None:
            if isinstance(target, cst.Name):
                bound.setdefault(target.value, engine._line_of(at))
            elif isinstance(target, (cst.Tuple, cst.List)):
                for element in target.elements:
                    bind(element.value, at)
            elif isinstance(target, cst.StarredElement):
                bind(target.value, at)

        class _Binds(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                if node is fn:
                    return True
                bound.setdefault(node.name.value, engine._line_of(node))
                return False

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                bound.setdefault(node.name.value, engine._line_of(node))
                return False

            def visit_Lambda(self, node: cst.Lambda) -> bool:
                return False

            def visit_ListComp(self, node: cst.ListComp) -> bool:
                return False

            def visit_SetComp(self, node: cst.SetComp) -> bool:
                return False

            def visit_DictComp(self, node: cst.DictComp) -> bool:
                return False

            def visit_GeneratorExp(self, node: cst.GeneratorExp) -> bool:
                return False

            def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
                bind(node.target, node)

            def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
                bind(node.target, node)

            def visit_AugAssign(self, node: cst.AugAssign) -> None:
                bind(node.target, node)

            def visit_For(self, node: cst.For) -> None:
                bind(node.target, node)

            def visit_WithItem(self, node: cst.WithItem) -> None:
                if node.asname is not None:
                    bind(node.asname.name, node)

            def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
                bind(node.target, node)

            def visit_ExceptHandler(self, node: cst.ExceptHandler) -> None:
                if node.name is not None:
                    bind(node.name.name, node)

            def visit_ImportAlias(self, node: cst.ImportAlias) -> None:
                if node.asname is not None:
                    bind(node.asname.name, node)
                    return
                head: cst.BaseExpression = node.name
                while isinstance(head, cst.Attribute):
                    head = head.value
                bind(head, node)

        fn.visit(_Binds())
        return bound

    def _refuse_unwritable_argument(self, made: cst.Assign | None, entity: str, parameter: str) -> int | None:
        """Where argument `parameter` of instance `entity` is written: the
        index of the positional argument that gives it, or nothing (a
        keyword, given or to add). Refused where the call that makes the
        instance is not the one its parameters belong to (`x = helper(...)`,
        a function making it inside), or a `*args` / `**kwargs` of the call
        may give it already."""
        if made is None or not isinstance(made.value, cst.Call):
            return None
        call = made.value
        if isinstance(call.func, cst.Call) and not call.args:
            call = call.func  # `factory(...)()`: the factory's parameters.
        line = self._line_of(made)
        at = f" at line {line}" if line else ""
        if any(arg.keyword is not None and arg.keyword.value == parameter for arg in call.args):
            return None
        callee = call.func.value if isinstance(call.func, cst.Name) else None
        kind, positional_names = self._callee_parameters(callee) if callee else (None, None)
        if kind == "function":
            raise RewriteError(
                message=(
                    f"'{entity}' is made by {callee}(...){at}, a function whose own parameters are not "
                    f"the node's: give '{parameter}' where it makes the node"
                ),
                diagnostic={"code": "arguments_elsewhere", "entity": entity, "parameter": parameter,
                            **({"line": line} if line else {})},
            )
        for index, arg in enumerate(call.args):
            if arg.star:
                raise RewriteError(
                    message=(
                        f"the call that makes '{entity}'{at} passes {arg.star}{self.module.code_for_node(arg.value)}, "
                        f"which may give '{parameter}' already: edit it there"
                    ),
                    diagnostic={"code": "arguments_elsewhere", "entity": entity, "parameter": parameter,
                                **({"line": line} if line else {})},
                )
            if arg.keyword is None and positional_names is not None and index < len(positional_names) \
                    and positional_names[index] == parameter:
                return index
        return None

    def _variadic_parameters(self, name: str) -> dict[str, str]:
        """The `*args` and `**kwargs` of what `name` is, by their names:
        ``positional`` or ``keyword``. None for a class or a name the
        project does not define."""
        import ast

        from wfpy._project_index import resolve_type

        try:
            _index, _definition, node = resolve_type(self.file_path, name)
        except RewriteError:
            return {}
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            return {}
        found: dict[str, str] = {}
        if node.args.vararg is not None:
            found[node.args.vararg.arg] = "positional"
        if node.args.kwarg is not None:
            found[node.args.kwarg.arg] = "keyword"
        return found

    def _refuse_variadic(self, callee: str | None, parameter: str, entity: str) -> None:
        """Refuse to write `parameter` by its name where it is `*parameter`
        or `**parameter` of `callee`: `rest=(4, 5)` in a call is no value of
        `*rest` but one more keyword, which `**extra` takes without a word,
        or the call refuses."""
        if not callee:
            return
        kind = self._variadic_parameters(callee).get(parameter)
        if kind is None:
            return
        star = "*" if kind == "positional" else "**"
        takes = (
            "the positional arguments the named parameters leave"
            if kind == "positional"
            else "the keyword arguments no named parameter takes"
        )
        raise RewriteError(
            message=(
                f"'{parameter}' of {entity} is {star}{parameter} of {callee}(...): it takes "
                f"{takes}, and is given no value by its name. Write those arguments in the "
                f"call itself, in the source."
            ),
            diagnostic={
                "code": "variadic_parameter",
                "entity": entity,
                "parameter": parameter,
                "variadic": kind,
            },
        )

    def _callee_parameters(self, name: str) -> tuple[str | None, list[str] | None]:
        """What `name` is (`task`, `workflow`, `factory`, or a plain
        `function`) and the names its positional parameters have, in order;
        nothing known where the project does not define it."""
        import ast

        from wfpy._project_index import factory_workflow, is_workflow_function, resolve_type

        try:
            _index, _definition, node = resolve_type(self.file_path, name)
        except RewriteError:
            return None, None
        if isinstance(node, ast.ClassDef):
            return "task", []
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            kind = "workflow" if is_workflow_function(node) else "factory" if factory_workflow(node) else "function"
            return kind, [a.arg for a in (*node.args.posonlyargs, *node.args.args)]
        return None, None

    def _indent_of(self, node: cst.CSTNode) -> str:
        """The whitespace the line `node` starts on starts with: the
        indentation of the block it is a statement of."""
        line = self._line_of(node)
        lines = self.module.code.split("\n")
        if not line or line > len(lines):
            return ""
        text = lines[line - 1]
        return text[: len(text) - len(text.lstrip(" \t"))]

    def _instance_assign(self, fn: cst.FunctionDef, name: str) -> cst.Assign | None:
        """The first `name = <call>` of workflow `fn`'s own body: the one
        `update_node_parameter` edits."""
        found: cst.Assign | None = None

        class _Made(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                return False

            def visit_Assign(self, node: cst.Assign) -> None:
                nonlocal found
                if (
                    found is None
                    and len(node.targets) == 1
                    and isinstance(node.targets[0].target, cst.Name)
                    and node.targets[0].target.value == name
                    and isinstance(node.value, cst.Call)
                ):
                    found = node

        fn.visit(_Made())
        return found

    def _instance_type_name(self, fn: cst.FunctionDef, name: str) -> str:
        """The name instance `name` of workflow `fn` is made from: `Text`
        for `name = Text(...)`, `pair` for `name = pair(...)()`; empty when
        it is not a call of a name."""
        found = ""

        class _Made(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_Assign(self, node: cst.Assign) -> None:
                nonlocal found
                if not any(isinstance(t.target, cst.Name) and t.target.value == name for t in node.targets):
                    return
                head: cst.BaseExpression = node.value
                while isinstance(head, cst.Call):
                    head = head.func
                while isinstance(head, cst.Attribute):
                    head = head.value
                if isinstance(head, cst.Name) and not found:
                    found = head.value

        fn.visit(_Made())
        return found

    def _enclosing_functions(self, fn: cst.FunctionDef) -> list[cst.FunctionDef]:
        """The defs `fn` is nested in, innermost first (a factory's)."""
        chain: list[cst.FunctionDef] = []

        def visit(block: Sequence[cst.BaseStatement], parents: list[cst.FunctionDef]) -> bool:
            for stmt in block:
                if stmt is fn:
                    chain.extend(reversed(parents))
                    return True
                if isinstance(stmt, cst.FunctionDef) and isinstance(stmt.body, cst.IndentedBlock):
                    if visit(stmt.body.body, [*parents, stmt]):
                        return True
                    continue
                for child in self._child_blocks(stmt):
                    if visit(child.body, parents):
                        return True
            return False

        visit(self.module.body, [])
        return chain

    def _defined_in(self, type_name: str, defined_in: str) -> Path:
        """The file `definedIn` names (absolute, as `typeParameters` and a
        port's `location` give it; a relative one from the working folder,
        as the request's `file`), refused where the project defines no task
        or workflow `type_name` there."""
        index = self._index()
        target = Path(defined_in).resolve()
        try:
            target.relative_to(index.root)
        except ValueError:
            raise RewriteError(
                message=(
                    f"'{type_name}' is to be imported from {target}, which is outside the project "
                    f"({index.root}): {Path(self.file_path).name} cannot import it"
                ),
                diagnostic={"code": "type_not_importable", "type": type_name, "file": str(target)},
            ) from None
        if not any(d.file == target for d in index.definitions_named(type_name)):
            self._refuse_unparsed(target, type_name)
            raise RewriteError(
                message=(
                    f"{target.relative_to(index.root)} defines no task or workflow "
                    f"named '{type_name}'"
                ),
                diagnostic={"code": "type_not_in_file", "type": type_name, "file": str(target)},
            )
        return target

    def _refuse_unparsed(self, target: Path, type_name: str) -> None:
        """Refuse `definedIn` naming a file that does not parse, which the
        project's index cannot read (so it seems to define nothing): the
        sidecar's `source_does_not_parse`, with that file's faults as its
        drawing says them."""
        if not target.is_file():
            return
        try:
            load_module(str(target))
        except cst.ParserSyntaxError as exc:
            try:
                _module, _text, faults = load_drawable_module(str(target))
            except (cst.ParserSyntaxError, RewriteError, OSError):
                faults = ()
            errors = fault_errors(faults, str(target)) if faults else []
            if not errors:
                errors = [
                    {
                        "severity": "error",
                        "code": "syntax_error",
                        "message": str(exc).splitlines()[0] if str(exc) else "syntax error",
                        "location": {"file": str(target), "line": exc.raw_line},
                    }
                ]
            first = errors[0]
            raise RewriteError(
                message=(
                    f"{target.name} does not parse (line {first['location'].get('line')}: "
                    f"{first['message']}): '{type_name}' cannot be read from it until it parses"
                ),
                diagnostic={
                    "code": "source_does_not_parse",
                    "type": type_name,
                    "file": str(target),
                    "errors": errors,
                },
            ) from None
        except (RewriteError, OSError):
            return

    def _refuse_bound_elsewhere(self, type_name: str, defined_in: Path) -> None:
        """Refuse `definedIn` where this file's top level binds `type_name`
        to the definition of another file: the node would be that one."""
        from wfpy._project_index import Definition

        index = self._index()
        here = Path(self.file_path).resolve()
        bound = index.binding(here, type_name, runtime=True)
        if isinstance(bound, Definition) and bound.file != defined_in:
            raise RewriteError(
                message=(
                    f"{here.name} already binds '{type_name}' to the one in "
                    f"{_relative_to(bound.file, index.root)}, not the one in "
                    f"{_relative_to(defined_in, index.root)}"
                ),
                diagnostic={
                    "code": "type_bound_elsewhere",
                    "type": type_name,
                    "file": str(bound.file),
                },
            )

    def _project_module_of(
        self, type_name: str, defined_in: Path | None = None, import_from: str = ""
    ) -> str:
        """The module this file imports `type_name` from: where the project
        defines that task or workflow (in file `defined_in` when given), by
        the shortest package re-exporting it, or one this file already
        imports from; `import_from` when given, if it is one of those."""
        index = self._index()
        here = Path(self.file_path).resolve()
        found = [d for d in index.definitions_named(type_name) if d.file != here]
        if defined_in is not None:
            found = [d for d in found if d.file == defined_in]
        if not found:
            raise RewriteError(
                message=(
                    f"'{type_name}' is not bound in {here.name}, and no task or workflow of that "
                    f"name is defined in the project ({index.root}): import it first"
                ),
                diagnostic={"code": "type_not_found", "type": type_name, "root": str(index.root)},
            )
        if len(found) > 1:
            where = ", ".join(str(d.file.relative_to(index.root)) for d in found)
            raise RewriteError(
                message=f"'{type_name}' is defined more than once in the project ({where}): import the one meant first",
                diagnostic={"code": "type_ambiguous", "type": type_name, "files": [str(d.file) for d in found]},
            )
        modules = index.import_modules(found[0])
        if not modules:
            raise RewriteError(
                message=f"'{type_name}' is defined in {found[0].file}, which is not importable from {index.root}",
                diagnostic={"code": "type_not_importable", "type": type_name, "file": str(found[0].file)},
            )
        if import_from:
            if import_from not in modules:
                raise RewriteError(
                    message=(
                        f"importFrom '{import_from}' is not where the '{type_name}' of "
                        f"{_relative_to(found[0].file, index.root)} is imported from "
                        f"({', '.join(modules)}): give one, or leave importFrom out"
                    ),
                    diagnostic={
                        "code": "import_from_disagrees",
                        "type": type_name,
                        "importFrom": import_from,
                        "modules": modules,
                    },
                )
            return import_from
        already = self._imported_from_modules()
        for module in modules:
            if module in already:
                return module
        return modules[0]

    def _imported_from_modules(self) -> set[str]:
        modules: set[str] = set()
        for stmt in self.module.body:
            if isinstance(stmt, cst.SimpleStatementLine):
                for small in stmt.body:
                    if isinstance(small, cst.ImportFrom) and small.module is not None and not small.relative:
                        modules.add(_dotted_name(small.module))
        return modules

    # ── A workflow's own ports: `@workflow(inputs={...}, outputs={...})` ──

    def _workflow_decorator(self, fn: cst.FunctionDef) -> tuple[int, cst.Decorator] | None:
        for index, dec in enumerate(fn.decorators):
            if _decorator_name(dec) == "workflow":
                return index, dec
        return None

    def _workflow_port_dict(self, fn: cst.FunctionDef, ports_kw: str) -> cst.Dict | None:
        """The `inputs=` / `outputs=` dict literal of `fn`'s `@workflow(...)`."""
        found = self._workflow_decorator(fn)
        if found is None or not isinstance(found[1].decorator, cst.Call):
            return None
        for arg in found[1].decorator.args:
            if arg.keyword is not None and arg.keyword.value == ports_kw and isinstance(arg.value, cst.Dict):
                return arg.value
        return None

    def _workflow_port_names(self, fn: cst.FunctionDef) -> dict[str, list[str]]:
        """The names `fn`'s decorator declares, by keyword (`inputs`, `outputs`)."""
        names: dict[str, list[str]] = {"inputs": [], "outputs": []}
        for ports_kw in names:
            mapping = self._workflow_port_dict(fn, ports_kw)
            for element in mapping.elements if mapping is not None else []:
                if isinstance(element, cst.DictElement):
                    key = _string_value(element.key)
                    if key is not None:
                        names[ports_kw].append(key)
        return names

    def _with_workflow_decorator(self, fn: cst.FunctionDef, decorator: cst.BaseExpression) -> cst.FunctionDef:
        found = self._workflow_decorator(fn)
        assert found is not None
        decorators = list(fn.decorators)
        decorators[found[0]] = found[1].with_changes(decorator=decorator)
        return fn.with_changes(decorators=decorators)

    def _workflow_name_mentions(
        self, fn: cst.FunctionDef, name: str
    ) -> tuple[list[tuple[cst.Call, int]], list[cst.SimpleString]]:
        """Where workflow `fn`'s own body names its port `name` by a string:
        the `connect(...)` ends that do (the call and which end), which an
        edit of the port follows, and every other string `"name"` of the
        body, which it cannot (a loop's item, a variable, a part of a
        connect's argument: each may reach a connect end). Not one: a
        docstring, a keyword's value outside a connect (`File(path="path")`),
        and `getattr(x, "name")` of an instance `x` -- that names a port of
        the instance."""
        ends: list[tuple[cst.Call, int]] = []
        followed: set[int] = set()
        instances = self._instance_names(fn)
        connects = self._connects(fn)

        class _Read(cst.CSTVisitor):
            # The ends a rename follows are those of the workflow's own
            # body (`_WorkflowBodyTransformer`): not a nested def's or
            # class's, whose strings are left to count.
            def __init__(self) -> None:
                self._nested = 0

            def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
                if node is not fn:
                    self._nested += 1

            def leave_FunctionDef(self, original_node: cst.FunctionDef) -> None:
                if original_node is not fn:
                    self._nested -= 1

            def visit_ClassDef(self, node: cst.ClassDef) -> None:
                self._nested += 1

            def leave_ClassDef(self, original_node: cst.ClassDef) -> None:
                self._nested -= 1

            def visit_Call(self, node: cst.Call) -> None:
                if self._nested:
                    return
                args = node.args
                if connects(node):
                    for index, arg in enumerate(args[:2]):
                        if arg.keyword is None and _string_value(arg.value) == name:
                            ends.append((node, index))
                            followed.add(id(arg.value))
                elif (
                    isinstance(node.func, cst.Name)
                    and node.func.value == "getattr"
                    and len(args) >= 2
                    and isinstance(args[0].value, cst.Name)
                    and args[0].value.value in instances
                ):
                    followed.add(id(args[1].value))

        fn.body.visit(_Read())
        others = [s for s in _named_strings(fn.body, name, connects) if id(s) not in followed]
        return ends, others

    def _instance_names(self, fn: cst.FunctionDef) -> set[str]:
        """The names workflow `fn`'s own body binds to a call (`x =
        Text(...)`, `y = pair(...)()`): its instances."""
        names: set[str] = set()

        class _Instances(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                return False

            def visit_Assign(self, node: cst.Assign) -> None:
                if isinstance(node.value, cst.Call):
                    names.update(t.target.value for t in node.targets if isinstance(t.target, cst.Name))

        fn.visit(_Instances())
        return names

    def _refuse_by_name(self, fn: cst.FunctionDef, name: str, others: list[cst.SimpleString], doing: str, fix: str) -> None:
        if not others:
            return
        line = self._line_of(others[0])
        where = f" at line {line}" if line is not None else ""
        raise RewriteError(
            message=(
                f"port '{name}' of workflow '{fn.name.value}' is used by name{where}, "
                f"which this {doing} cannot follow: {fix}"
            ),
            diagnostic={
                "code": "port_used_by_name",
                "workflow": fn.name.value,
                "port": name,
                **({"line": line} if line is not None else {}),
            },
        )

    def create_port(
        self,
        *,
        workflow: str | None = None,
        direction: str,
        portName: str,
        portType: str,
    ) -> None:
        """Declare a port on the workflow: `"Name": type` in its decorator's
        `inputs=` / `outputs=` dict, the keyword written when it is not
        there yet. Nothing else of the module changes."""
        if direction not in ("input", "output"):
            raise RewriteError(message=f"Invalid port direction: {direction}")
        self._ensure_identifier(portName)
        port_type = _parse_user_expression(portType, f"the type of port '{portName}'")
        fn, _body = self._get_workflow_body(workflow)
        found = self._workflow_decorator(fn)
        if found is None:
            raise RewriteError(
                message=f"'{fn.name.value}' has no @workflow decorator to declare port '{portName}' on",
                diagnostic={"code": "workflow_not_found", "workflow": fn.name.value},
            )
        declared = self._workflow_port_names(fn)
        if portName in declared["inputs"] or portName in declared["outputs"]:
            raise RewriteError(
                message=f"workflow '{fn.name.value}' has a port '{portName}' already",
                diagnostic={"code": "port_exists", "workflow": fn.name.value, "port": portName},
            )
        self._refuse_node_named(fn, portName)
        ports_kw = "inputs" if direction == "input" else "outputs"
        element = cst.DictElement(key=cst.SimpleString(f'"{portName}"'), value=port_type)
        decorator = found[1].decorator
        call = decorator if isinstance(decorator, cst.Call) else cst.Call(func=decorator, args=[])
        args = list(call.args)
        at = next(
            (i for i, arg in enumerate(args) if arg.keyword is not None and arg.keyword.value == ports_kw),
            None,
        )
        if at is not None and not isinstance(args[at].value, cst.Dict):
            raise RewriteError(
                message=(
                    f"the {ports_kw}= of workflow '{fn.name.value}' is not written as a dict, "
                    f"so port '{portName}' cannot be added to it here"
                ),
                diagnostic={"code": "unsupported_ports_form", "workflow": fn.name.value},
            )
        if at is not None:
            mapping = args[at].value
            assert isinstance(mapping, cst.Dict)
            elements = _with_inserted(list(mapping.elements), len(mapping.elements), element, mapping.lbrace.whitespace_after)
            args[at] = args[at].with_changes(value=mapping.with_changes(elements=elements))
        else:
            # Inputs before outputs, as they are read.
            outputs_at = next(
                (i for i, arg in enumerate(args) if arg.keyword is not None and arg.keyword.value == "outputs"),
                None,
            )
            position = outputs_at if ports_kw == "inputs" and outputs_at is not None else len(args)
            new_arg = _keyword_arg(ports_kw, cst.Dict(elements=[element]))
            args = _with_inserted(args, position, new_arg, call.whitespace_before_args)
        self._replace_node(fn, self._with_workflow_decorator(fn, call.with_changes(args=args)))
        if "Any" in portType:
            self._set_module(self._ensure_any_import(self.module))

    def delete_workflow_port_by_decorator(self, fn: cst.FunctionDef, direction: str, portName: str) -> bool:
        """Take port `portName` out of `fn`'s decorator dict and the
        `connect(...)` ends naming it (as a deleted node's connections go).
        False when the decorator does not declare it."""
        ports_kw = "inputs" if direction == "input" else "outputs"
        mapping = self._workflow_port_dict(fn, ports_kw)
        if mapping is None or portName not in self._workflow_port_names(fn)[ports_kw]:
            return False
        _ends, others = self._workflow_name_mentions(fn, portName)
        self._refuse_by_name(fn, portName, others, "delete", "take it out there first")
        found = self._workflow_decorator(fn)
        assert found is not None and isinstance(found[1].decorator, cst.Call)
        call = found[1].decorator
        args = list(call.args)
        at = next(i for i, arg in enumerate(args) if arg.keyword is not None and arg.keyword.value == ports_kw)
        index = next(
            i for i, el in enumerate(mapping.elements)
            if isinstance(el, cst.DictElement) and _string_value(el.key) == portName
        )
        elements = _with_removed(list(mapping.elements), index)
        if elements:
            args[at] = args[at].with_changes(value=mapping.with_changes(elements=elements))
        else:
            args = _with_removed(args, at)
        decorator: cst.BaseExpression = call.with_changes(args=args) if args else call.func
        end_index = 0 if direction == "input" else 1
        without = self._line_without_connections(
            fn, lambda ends: _string_value(ends[end_index]) == portName
        )

        class _DropConnects(_WorkflowBodyTransformer):
            def leave_SimpleStatementLine(
                self, original_node: cst.SimpleStatementLine, updated_node: cst.SimpleStatementLine
            ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
                return without(original_node, updated_node)

            def leave_IndentedBlock(
                self, original_node: cst.IndentedBlock, updated_node: cst.IndentedBlock
            ) -> cst.IndentedBlock:
                # A loop or a branch whose only statement was a connect taken out.
                if original_node.body and not updated_node.body:
                    return updated_node.with_changes(body=[cst.SimpleStatementLine([cst.Pass()])])
                return updated_node

        edited = self._with_workflow_decorator(fn, decorator)
        edited_fn = edited.visit(_DropConnects(edited))
        assert isinstance(edited_fn, cst.FunctionDef)
        self._replace_node(fn, edited_fn)
        return True

    def rename_workflow_port(self, fn: cst.FunctionDef, old: str, new: str) -> None:
        """Rename workflow `fn`'s own port `old`: its decorator key and every
        `connect(...)` end naming it, or nothing at all when it is named
        some other way the rename cannot follow."""
        declared = self._workflow_port_names(fn)
        if new in declared["inputs"] or new in declared["outputs"]:
            raise RewriteError(
                message=f"workflow '{fn.name.value}' has a port '{new}' already",
                diagnostic={"code": "port_exists", "workflow": fn.name.value, "port": new},
            )
        self._refuse_node_named(fn, new)
        _ends, others = self._workflow_name_mentions(fn, old)
        self._refuse_by_name(fn, old, others, "rename", "rename it there")

        class _RenameKeys(cst.CSTTransformer):
            def leave_DictElement(self, original_node: cst.DictElement, updated_node: cst.DictElement) -> cst.DictElement:
                if isinstance(updated_node.key, cst.SimpleString) and _string_value(updated_node.key) == old:
                    return updated_node.with_changes(key=_quoted_like(updated_node.key, new))
                return updated_node

        connects = self._connects(fn)

        class _RenameEnds(_WorkflowBodyTransformer):
            def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
                if not connects(original_node):
                    return updated_node
                args = list(updated_node.args)
                for index, arg in enumerate(args[:2]):
                    if arg.keyword is None and isinstance(arg.value, cst.SimpleString) and _string_value(arg.value) == old:
                        args[index] = arg.with_changes(value=_quoted_like(arg.value, new))
                return updated_node.with_changes(args=args)

        edited = fn
        found = self._workflow_decorator(fn)
        if found is not None and isinstance(found[1].decorator, cst.Call):
            call = found[1].decorator
            args = [
                arg.with_changes(value=arg.value.visit(_RenameKeys()))
                if arg.keyword is not None and arg.keyword.value in ("inputs", "outputs") and isinstance(arg.value, cst.Dict)
                else arg
                for arg in call.args
            ]
            edited = self._with_workflow_decorator(fn, call.with_changes(args=args))
        renamed = edited.visit(_RenameEnds(edited))
        assert isinstance(renamed, cst.FunctionDef)
        self._replace_node(fn, renamed)

    def _workflow_port_sides(self, fn: cst.FunctionDef, name: str) -> set[str]:
        """The sides workflow `fn` has a port `name` of its own on (`in`,
        `out`), as it is drawn: declared, or named by a `connect(...)`."""
        declared = self._workflow_port_names(fn)
        ends, _others = self._workflow_name_mentions(fn, name)
        return {
            *(["in"] if name in declared["inputs"] else []),
            *(["out"] if name in declared["outputs"] else []),
            *(("in", "out")[index] for _call, index in ends),
        }

    def list_task_types(self, *, kind: str) -> list[str]:
        """Every class in this file declared with the given kind's decorator."""
        if kind not in TASK_TYPE_KINDS:
            return []
        return self.task_types_by_kind().get(kind, [])

    def task_types_by_kind(self) -> dict[str, list[str]]:
        """The file's classes of each kind, in one walk of the module.

        The kind IS the decorator name, so one matcher pair serves all of them.
        This was a ladder of one pair per kind, which is how `streamblocks`
        came to be creatable but not listable: the picker could not offer a
        type the picker itself had written. A kind with no class is absent.
        """
        found: dict[str, list[str]] = {}

        class _Visitor(cst.CSTVisitor):
            def visit_ClassDef(self, node: cst.ClassDef) -> None:
                for dec in node.decorators:
                    target = dec.decorator
                    # `@kind` and `@kind(...)` are the same declaration.
                    name = target.func if isinstance(target, cst.Call) else target
                    if isinstance(name, cst.Name) and name.value in TASK_TYPE_KINDS:
                        found.setdefault(name.value, []).append(node.name.value)
                        return

        self.module.visit(_Visitor())
        return {kind: sorted(found[kind]) for kind in TASK_TYPE_KINDS if kind in found}

    def list_workflow_types(self) -> list[str]:
        results: list[str] = []

        class _Visitor(cst.CSTVisitor):
            def __init__(self, matcher: RewriteEngine) -> None:
                self._matcher = matcher

            def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
                if self._matcher._is_workflow_def(node):
                    results.append(node.name.value)

        self.module.visit(_Visitor(self))
        results.sort()
        return results

    def list_instance_names(self, *, workflow: str | None = None) -> list[str]:
        """The names of the nodes of a workflow: those its drawing has, and each
        name that a line of its body may give a node, in any block, whichever
        parts a run builds."""
        fn, _body = self._get_workflow_body(workflow)
        reading = self._reading(fn, ())
        names = self._names_drawn(fn)
        for at in givers(fn.body):
            value = at.value if isinstance(at, (cst.Assign, cst.AnnAssign, cst.NamedExpr)) else None
            if isinstance(value, (cst.Attribute, cst.Subscript)):
                continue  # a port, or an item that has a name of its own
            names.update(one for one, held in reading.given_by(at).items() if held is not False)
        return sorted(names)

    def _names_drawn(self, fn: cst.FunctionDef) -> set[str]:
        """The names of the nodes that the static reading of workflow `fn` has."""
        nodes, _edges, _types = self._static_reading(fn)
        names = {str(node.get("label") or node.get("id", "")) for node in nodes}
        return names - {""}

    def instance_types(self, *, workflow: str | None = None) -> dict[str, str]:
        """Map each instance (node) name → its component type name in the workflow."""
        _nodes, _edges, types = self._static_reading(self._get_workflow_body(workflow)[0])
        return dict(types)

    def _source_positions(self) -> Any | None:
        """Resolve libcst PositionProvider metadata for self.module (node → CodeRange),
        so graph elements can carry source `location`. Best-effort; None on failure."""
        cached = getattr(self, "_positions_cache", None)
        if cached is not None and cached[0] is self.module:
            return cached[1]
        try:
            from libcst.metadata import MetadataWrapper, PositionProvider

            positions = MetadataWrapper(self.module, unsafe_skip_copy=True).resolve(PositionProvider)
        except Exception:
            return None
        self._positions_cache = (self.module, positions)
        return positions

    def export_workflow_graph(
        self,
        *,
        workflow: str | None = None,
        include_nested: bool = True,
        _visited_workflows: set[str] | None = None,
        _with_calls: bool = False,
    ) -> dict[str, Any]:
        written_as_class = self._class_workflow_graph(workflow)
        if written_as_class is not None:
            return self._with_revisions(written_as_class)
        fn, body, parents = self._find_workflow_def(workflow)
        workflow_name = fn.name.value
        # The runtime's numbering of the nodes a body leaves unnamed starts
        # again for each workflow's graph (`_made_name`).
        saved_counts = self.__dict__.get("_made_counts")
        self._made_counts = {}
        try:
            nodes, edges, instance_to_type = self._collect_static_graph_items(
                body, positions=self._source_positions(), workflow_fn=fn
            )
            unread: list[dict[str, Any]] = list(self.__dict__.get("_unread_blocks") or [])
            ways: Ways = self.__dict__["_ways_read"]
            # What a run refuses is a fault of the graph, no warning.
            refused = [said for said in unread if said["severity"] == "error"]
            unread = [said for said in unread if said["severity"] != "error"]
        finally:
            self._made_counts = saved_counts if saved_counts is not None else {}
        # Additively attach canonical, stable element ids (contract v2) without
        # touching the existing fields the diagram server / tests rely on.
        _augment_graph_ids(nodes, edges)
        # What a drawing needs and the nodes and edges alone do not say: the
        # ports an edge ends on, and the workflow's own inputs and outputs.
        elsewhere = [*self._add_static_ports(fn, nodes, edges), *refused]
        _say_sides(nodes, edges)
        ends = self._static_ends(fn, nodes)
        elsewhere.extend(
            _say_refused_edges(nodes, _refused_edges(nodes, edges, self._comes_to(fn), ends))
        )
        # A pair of ports connected twice is one edge, as at run time
        # (`graph.WorkflowGraph.add_connection`): no two edges of one
        # `edgeId`. The later `connect()` is said on the node above.
        kept: list[dict[str, Any]] = []
        pairs: set[str] = set()
        unknown = _bound_more_than_once(nodes) | _named_unknown(nodes)
        for edge in edges:
            if "edgeId" in edge and not _touches(edge, unknown):
                if edge["edgeId"] in pairs:
                    continue
                pairs.add(edge["edgeId"])
            kept.append(edge)
        edges[:] = kept
        # Each helper's edges are numbered from `e1`: one of a graph is its own.
        for number, edge in enumerate(edges, start=1):
            edge["id"] = f"e{number}"
            if not _with_calls:
                edge.pop("_called", None)
                edge.pop("_maybe", None)
        if _with_calls:
            for node in nodes:
                node["_at"] = self.__dict__["_lines_made"].get(node["id"])
        frames = self._frames_read(fn, nodes, edges, ways)
        visited = set(_visited_workflows or set())
        visited.add(workflow_name)

        graph: dict[str, Any] = {
            "workflow": workflow_name,
            "nodes": nodes,
            "edges": edges,
            "file": self.file_path,
        }
        if frames:
            graph["scopes"] = frames
        if _with_calls:
            graph["_choices"] = ways.choices
        if elsewhere:
            graph["partial"] = True
            graph["errors"] = elsewhere
        if unread:
            # A warning, no fault: the graph is not `partial` for it. It is
            # in `errors`, the one list of the graph an editor shows.
            graph.setdefault("errors", []).extend(unread)
        if parents:
            factory_fn = parents[-1]
            helper_parameters = self._helper_default_parameters(factory_fn)
            if helper_parameters:
                graph["parameters"] = helper_parameters
            graph["factoryName"] = factory_fn.name.value

        if include_nested:
            children: list[dict[str, Any]] = []
            for node in nodes:
                ref = str(node.get("ref", "")).strip()
                if not ref:
                    continue
                if ref in visited:
                    continue
                try:
                    child_graph = self.export_workflow_graph(
                        workflow=ref,
                        include_nested=True,
                        _visited_workflows=set(visited),
                    )
                    children.append(
                        {
                            "instance": str(node.get("id", "")),
                            "workflow": ref,
                            "graph": child_graph,
                            "source": "same-file",
                        }
                    )
                    continue
                except RewriteError:
                    pass

                try:
                    child_graph = self._resolve_nested_workflow_graph(
                        ref,
                        visited_workflows=set(visited),
                    )
                    children.append(
                        {
                            "instance": str(node.get("id", "")),
                            "workflow": ref,
                            "graph": child_graph,
                            "source": "import",
                        }
                    )
                except RewriteError:
                    continue

            if children:
                graph["children"] = children

        return self._with_revisions(graph)

    def _with_revisions(self, graph: dict[str, Any]) -> dict[str, Any]:
        """`graph` with the word for the text it is drawn from, of this file and
        of each file that a workflow below it is written in, as the document of
        a plan says it (``meta.sourceRevisions``, `_graph_export.revisions_drawn`)."""
        revisions = {self.file_path: f"sha256:{self.revision}"}
        for child in graph.get("children") or []:
            below = child["graph"].get("meta", {}).get("sourceRevisions", {})
            for file, revision in below.items():
                revisions.setdefault(file, revision)
        graph["meta"] = {"sourceRevisions": revisions}
        return graph

    def _frames_read(
        self,
        fn: cst.FunctionDef,
        nodes: list[dict[str, Any]],
        edges: list[dict[str, Any]],
        ways: Ways,
    ) -> list[dict[str, Any]]:
        """The frames of the `if`s and `for`s this reading has read, as the
        `subgraphs` of the run's document say them (`_block_frames`), with the
        body's own first; none for a body that has none."""
        from wfpy._block_frames import Body, add_frames

        blocks = self._blocks_read(fn, ways)
        if blocks is None or not blocks.blocks:
            return []
        drawn = {
            "nodes": nodes,
            "subgraphs": [
                {
                    "id": "scope:root",
                    "kind": "root",
                    "parent": None,
                    "controlNodeId": None,
                    "children": [],
                    "nodes": [node["id"] for node in nodes],
                    "edges": [edge["id"] for edge in edges],
                }
            ],
        }
        made_at = {
            node["id"]: node["location"]["line"]
            for node in nodes
            if node["scope"] != "scope:root" and node.get("location")
        }
        body = Body(self.file_path, self._body_names(fn).function, blocks, not self.faults)
        add_frames(drawn, body, made_at, (), ran=False, once=True)
        return drawn["subgraphs"]

    def _class_workflow_graph(self, workflow: str | None) -> dict[str, Any] | None:
        """The graph of a workflow written as a class (`@workflow class W`):
        its `Ports` and the `connections` it writes as a list of name pairs,
        read as `_static_plan` reads it for a file that does not import, with
        the ids every graph has. None when `workflow` names no such class."""
        import ast

        from wfpy._project_index import ProjectIndex
        from wfpy._static_plan import _class_workflow, _class_workflow_payload

        # Asked of each node's type: the text is written out, and read, only
        # for one that is a class's name and its decorator.
        if not workflow or not any(
            isinstance(stmt, cst.ClassDef)
            and stmt.name.value == workflow
            and any(_decorator_name(dec) == "workflow" for dec in stmt.decorators)
            for stmt in self.module.body
        ):
            return None
        try:
            tree = ast.parse(self.module.code)
        except (SyntaxError, ValueError):
            return None
        node = _class_workflow(tree, workflow)
        if node is None:
            return None
        index = ProjectIndex.for_file(self.file_path)
        index.use_text(self.file_path, self.module.code)
        payload = _class_workflow_payload(node, self.module.code, index, self.file_path)
        _augment_graph_ids(payload["nodes"], payload["edges"])
        _say_sides(payload["nodes"], payload["edges"])
        payload["file"] = self.file_path
        return payload

    def _comes_to(self, fn: cst.FunctionDef) -> Callable[[int], bool]:
        """Whether a run of the workflow ``fn`` comes to a line of its body
        that has a `connect()` of wfpy's (`_unread_blocks.Reader.connects`)."""
        lines = self._unread_reader().connects(self._line_of(fn))
        return lambda line: line in lines

    def _names_the_workflow_binds(
        self, fn: cst.FunctionDef, tree: ast.Module | None = None
    ) -> set[str]:
        """The names ``fn`` and the functions it is written in bind as they
        run, which hide the module's: a class one of them defines, a name it
        assigns or imports, its parameters. Read from ``tree``, the module's
        text as the engine holds it parsed (the drawing's project index has
        it), where it has these functions; else each is parsed from its text,
        which resets the record of the warnings shown (`_ast_parse`)."""
        from wfpy._agent_source import _bound_names

        # Every def of the module by the names of the defs it is in, in the
        # order written, read statement by statement (a walk of every node
        # of a large module takes a large part of a drawing's time).
        chains: list[list[cst.FunctionDef]] = []

        def walk(body: Sequence[cst.BaseStatement], stack: list[cst.FunctionDef]) -> None:
            for stmt in body:
                inner = stack
                if isinstance(stmt, cst.FunctionDef):
                    inner = [*stack, stmt]
                    chains.append(inner)
                if isinstance(stmt, cst.BaseCompoundStatement):
                    for block in _statement_blocks(stmt):
                        walk(block, inner)

        walk(self.module.body, [])
        found = next((chain for chain in chains if chain[-1] is fn), [])
        parsed_functions: list[ast.FunctionDef | ast.AsyncFunctionDef] | None = None
        if tree is not None and found:
            # The same functions in the tree: those of the same names, in
            # the same place among those of these names.
            names_of = tuple(f.name.value for f in found)
            alike = [chain for chain in chains if tuple(f.name.value for f in chain) == names_of]
            seen: list[list[ast.FunctionDef | ast.AsyncFunctionDef]] = []

            def walk_tree(
                body: Sequence[ast.stmt], stack: list[ast.FunctionDef | ast.AsyncFunctionDef]
            ) -> None:
                for stmt in body:
                    inner = stack
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
                        inner = [*stack, stmt]
                        if tuple(f.name for f in inner) == names_of:
                            seen.append(inner)
                    for field in ("body", "orelse", "finalbody"):
                        block = getattr(stmt, field, None)
                        if isinstance(block, list):
                            walk_tree([s for s in block if isinstance(s, ast.stmt)], inner)
                    for handler in getattr(stmt, "handlers", None) or []:
                        walk_tree(handler.body, inner)
                    for case in getattr(stmt, "cases", None) or []:
                        walk_tree(case.body, inner)

            walk_tree(tree.body, [])
            if len(seen) == len(alike):
                parsed_functions = seen[next(i for i, chain in enumerate(alike) if chain is found)]
        names: set[str] = set()
        for function in parsed_functions or found or [fn]:
            if isinstance(function, (ast.FunctionDef, ast.AsyncFunctionDef)):
                parsed: Any = function
            else:
                code = cst.Module(body=[]).code_for_node(function)
                try:
                    parsed = _ast_parse(textwrap.dedent(code)).body[0]
                except (SyntaxError, ValueError, IndexError):
                    continue
            if not isinstance(parsed, (ast.FunctionDef, ast.AsyncFunctionDef)):
                continue
            arguments = parsed.args
            for arg in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs]:
                names.add(arg.arg)
            for extra in (arguments.vararg, arguments.kwarg):
                if extra is not None:
                    names.add(extra.arg)
            pending: list[ast.stmt] = list(parsed.body)
            while pending:
                stmt = pending.pop()
                names.update(_bound_names(stmt))
                if isinstance(stmt, (ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                for field in ("body", "orelse", "finalbody"):
                    inner = getattr(stmt, field, None)
                    if isinstance(inner, list):
                        pending.extend(s for s in inner if isinstance(s, ast.stmt))
                for handler in getattr(stmt, "handlers", None) or []:
                    pending.extend(handler.body)
        return names

    def _add_static_ports(
        self, fn: cst.FunctionDef, nodes: list[dict[str, Any]], edges: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Give the exported graph its ports, in place, from the source alone.

        Each node gets `ports`: those its class declares in `class Ports:` (a
        nested workflow's `inputs` and `outputs`), read through the project so
        a class imported from another file is
        followed, then any port a connection names that the declaration does
        not have. The id of a port is the `portId` the edges already end on.

        The workflow's own inputs and outputs come first, as `wf-input` and
        `wf-output` nodes of one port each, the ones the runtime graph draws
        and in its order (inputs by name, then outputs by name): every
        declared one, connected or not, and any a connection only names.
        Without them an edge of the file has no element to end on, and a
        reader of this graph can draw its nodes and nothing else.

        A class of another file that does not parse is read from the repaired
        text of that file, so a port declared on a faulty line is not among
        its ports. The faults of such a file are what this gives back, as
        `syntax_error`s at their places in it, and the nodes of a class a
        fault is in are flagged. No error is lost in a drawing that looks
        whole."""
        from wfpy._agent_source import static_agent
        from wfpy._project_index import (
            declared_as,
            declared_ports,
            reads_every_port,
        )

        # One reading of the project for the module as it stands: a graph
        # with nested workflows of this file comes back here once for each.
        index = self._drawn_index()
        here = str(Path(self.file_path).resolve())

        def port(
            port_id: str,
            name: str,
            direction: str,
            kind: str,
            role: str = "data",
            ext: object = None,
        ) -> dict[str, Any]:
            # `ext` as the runtime's export says it (`_graph_export._ext_field`):
            # the extension the port declares, as written; none for one
            # written by a name (`ext=PNG`), which is not followed.
            return {
                "id": port_id,
                "name": name,
                "direction": direction,
                "type": kind,
                **({"ext": ext} if isinstance(ext, str) and ext else {}),
                "role": role,
            }

        declared_by_ref: dict[str, list[dict[str, object]]] = {}
        said_by_ref: dict[str, Any] = {}
        by_name: dict[str, dict[str, Any]] = {}
        defined: dict[str, Any] = {}
        refusals: dict[str, dict[str, Any]] = {}
        # The tree of the text the engine holds, which the index was given
        # (`use_text` above), repaired line for line where this Python does
        # not parse it (a PEP 701 f-string before 3.12): the function is the
        # one of its names and place, and its other lines are read.
        held_tree = index.tree(Path(self.file_path).resolve())
        the_workflows = self._names_the_workflow_binds(fn, held_tree)
        unknown = _bound_more_than_once(nodes) | _named_unknown(nodes)
        values: dict[int, list[dict[str, Any]]] = {}
        for entry_of_value, shown_on in self._ports_used_as_values(fn, nodes):
            values.setdefault(id(shown_on), []).append(entry_of_value)
            if entry_of_value["severity"] == "error":
                refusals.setdefault(entry_of_value["message"], copy.deepcopy(entry_of_value))
        for node in nodes:
            name, ref = str(node.get("id", "")), str(node.get("ref", ""))
            if ref not in declared_by_ref:
                found = declared_ports(index, self.file_path, ref) if ref else None
                declared_by_ref[ref] = found or []
                defined[ref] = declared_as(index, self.file_path, ref) if ref else None
            # A task's class, of whatever kind: the side of a port it leaves
            # open is read from the port's name, which is what the notice says.
            by_its_name = defined[ref] is not None and defined[ref][0] != "workflow"
            ports: list[dict[str, Any]] = []
            notices: list[dict[str, Any]] = []
            if name not in unknown:
                _end_on_the_port(name, edges, declared_by_ref[ref])
            for declared in declared_by_ref[ref]:
                entry = port(
                    f"n:{name}:p:{declared['attr']}",
                    str(declared["name"]),
                    str(declared["direction"]),
                    str(declared["type"]),
                    str(declared["role"]),
                    declared.get("ext"),
                )
                if declared.get("file") and declared.get("line"):
                    # This file goes by the path the graph's other places
                    # give it, another file by its resolved one.
                    declared_in = str(declared["file"])
                    if declared_in == here:
                        declared_in = self.file_path
                    entry["location"] = {"file": declared_in, "line": declared["line"]}
                ports.append(entry)
                if by_its_name and declared.get("sharesName"):
                    # The class is refused when it is made (`extract_ports`):
                    # the node says so, in the runtime's words.
                    refused: dict[str, Any] = {
                        "severity": "error",
                        "code": "port_name_shared",
                        "message": str(declared["sharesName"]),
                    }
                    if "location" in entry:
                        refused["location"] = dict(entry["location"])
                    notices.append(refused)
                    refusals.setdefault(refused["message"], copy.deepcopy(refused))
                # Only a port of a `class Ports` has a direction as written,
                # and one written by a name (`direction=OUT`) is not read.
                if not by_its_name or str(declared.get("declared") or "in") in ("in", "out"):
                    continue
                # The runtime warns of such a port when the class is defined
                # (`types.extract_ports`). Nothing is run here, so the graph
                # says it, in the runtime's words and at the declaration.
                notice: dict[str, Any] = {
                    "severity": "warning",
                    "code": "port_without_direction",
                    "message": port_without_direction_notice(
                        f"{declared.get('owner') or ref}.Ports.{declared['attr']}",
                        port_side_by_name(str(declared["name"])),
                    ),
                }
                if "location" in entry:
                    notice["location"] = dict(entry["location"])
                notices.append(notice)
            # A repaired text may lack the line a port is declared on.
            whole = by_its_name and not self.faults and not index.faults
            # A name the workflow binds itself is not the module's class.
            whole = whole and ref.split("(")[0].split(".")[0].strip() not in the_workflows
            if whole and reads_every_port(index, self.file_path, ref):
                # A rule the class breaks: a run refuses it in these words, as
                # the class is made or as a node of it joins the graph. Of a
                # node that a run may not make, it is a warning.
                doubted = id(node) in self._doubted
                for rule in static_faults(
                    index, defined[ref][1], defined[ref][0], declared_by_ref[ref]
                ):
                    broken: dict[str, Any] = {
                        "severity": "warning" if doubted else "error",
                        "code": rule.code,
                        "message": rule.said,
                    }
                    if rule.at is not None:
                        broken["location"] = _place_in(self.file_path, here, rule.at)
                    notices.append(broken)
                    if not doubted:
                        refusals.setdefault(rule.said, copy.deepcopy(broken))
            if defined[ref] is not None:
                # The runtime warns of a class whose inferred action says no
                # return type, or reads not every input, when it is made
                # (`_node_rules.check_class`): the same words here.
                about = (index, defined[ref][1], defined[ref][0], declared_by_ref[ref])
                for doubt in static_warnings(*about):
                    notice = {"severity": "warning", "code": doubt.code, "message": doubt.said}
                    if doubt.at is not None:
                        notice["location"] = _place_in(self.file_path, here, doubt.at)
                    notices.append(notice)
            notices.extend(values.get(id(node), []))
            node["ports"] = ports
            if notices:
                # A warning is no fault of the graph: the node is not
                # `isErrored` and the graph is not `partial`.
                noted = node.get("metadata")
                if not isinstance(noted, dict):
                    noted = {}
                    node["metadata"] = noted
                noted.setdefault("diagnostics", []).extend(notices)
                for notice in notices:
                    if notice["severity"] == "error":
                        noted["isErrored"] = True
                        noted.setdefault("errorMessage", notice["message"])
            variadics = self._variadic_entries(index, defined[ref], ref, node)
            if variadics:
                # Read only: `*rest` and `**extra` are given no value by name.
                noted = node.get("metadata")
                if not isinstance(noted, dict):
                    noted = {}
                    node["metadata"] = noted
                noted["variadicParameters"] = variadics
            if defined[ref] is not None and defined[ref][0] == "agent":
                definition = defined[ref][1]
                # This file is read from the text the engine holds, which is
                # the repaired one when the file does not parse: its faults
                # are the engine's, another file's the index's.
                own = self.faults if str(Path(definition.file).resolve()) == here else ()
                # A class the workflow function binds itself is the one its
                # instance is made of, not the module's that the index reads.
                head = ref.split("(")[0].split(".")[0].strip()
                local = (
                    f"{head} is bound inside the workflow function {fn.name.value}, "
                    "where the instance is made of that class"
                    if head in the_workflows
                    else None
                )
                # One reading of a class for each of its nodes' references.
                if ref not in said_by_ref:
                    said_by_ref[ref] = static_agent(
                        index, definition, declared_by_ref[ref], own, local
                    )
                said = copy.deepcopy(said_by_ref[ref])
                if said is not None:
                    # What the runtime's graph says in `meta.agent`
                    # (`_graph_export._build_agent_meta`), from the source,
                    # and the annotation an editor draws the agent's card
                    # from, each argument as the runtime's would say it or
                    # not at all (`_agent_source.static_annotation`; none for
                    # a decorator said unread): without it an editor draws
                    # an `@agent` of no arguments.
                    noted = node.get("metadata")
                    if not isinstance(noted, dict):
                        noted = {}
                        node["metadata"] = noted
                    agent_meta, arguments = said
                    noted["agent"] = agent_meta
                    annotation: dict[str, Any] = {"name": "agent"}
                    if arguments is not None:
                        annotation["arguments"] = arguments
                    noted["definitionAnnotations"] = [annotation]
            by_name.setdefault(name, node)

        # A class wfpy refuses is an error of the graph too, once a class.
        elsewhere: list[dict[str, Any]] = list(refusals.values())
        faulty: dict[Path, dict[str, list[Any]]] = {}
        reported: set[tuple[Path, str]] = set()
        for node in nodes:
            ref = str(node.get("ref", ""))
            found_as = defined.get(ref)
            # A nested workflow of a faulty file has its own graph to say so.
            if found_as is None or found_as[0] == "workflow":
                continue
            definition = found_as[1]
            source_file = Path(definition.file).resolve()
            faults = index.faults.get(source_file)
            if not faults:
                continue
            if source_file not in faulty:
                repaired_tree = index.tree(source_file)
                in_classes: dict[str, list[Any]] = {}
                for fault in faults:
                    if repaired_tree is None:
                        break
                    held_by = fault_owner(repaired_tree, fault)
                    if held_by is not None and held_by[0] == "class":
                        in_classes.setdefault(held_by[1], []).append(fault)
                faulty[source_file] = in_classes
            # Only a fault in the class of a node changes what is drawn here:
            # one elsewhere in that file is that file's.
            in_class = faulty[source_file].get(definition.name)
            if not in_class:
                continue
            if (source_file, definition.name) not in reported:
                reported.add((source_file, definition.name))
                elsewhere.extend(fault_errors(tuple(in_class), str(source_file)))
            flags = node.get("metadata")
            if not isinstance(flags, dict):
                flags = {}
                node["metadata"] = flags
            flags["isErrored"] = True
            flags.setdefault("errorMessage", in_class[0].message)

        boundary: dict[str, dict[str, Any]] = {}
        positions = self._source_positions()
        def boundary_node(
            kind: str,
            name: str,
            type_name: str = "any",
            written_at: cst.CSTNode | None = None,
            ext: str | None = None,
        ) -> None:
            node_id = f"{'wf:input' if kind == 'wf-input' else 'wf:output'}:{name}"
            if node_id in boundary:
                return
            # A workflow's own port is the other way round inside it: an input
            # is where tokens come out of.
            entry = port(
                f"wf:{name}", name, "out" if kind == "wf-input" else "in", type_name, ext=ext
            )
            node: dict[str, Any] = {
                "id": node_id,
                "kind": kind,
                "label": name,
                "scope": "scope:root",
                "nodeId": node_id,
                "ports": [entry],
            }
            at = positions.get(written_at) if positions and written_at is not None else None
            if at is not None:
                location = {
                    "file": self.file_path,
                    "line": at.start.line,
                    "column": at.start.column + 1,
                }
                node["location"] = location
                entry["location"] = dict(location)
            boundary[node_id] = node

        for ports_kw, kind in (("inputs", "wf-input"), ("outputs", "wf-output")):
            mapping = self._workflow_port_dict(fn, ports_kw)
            for element in mapping.elements if mapping is not None else []:
                if isinstance(element, cst.DictElement):
                    key = _string_value(element.key)
                    if key is not None:
                        type_source = _expr_to_code(element.value).strip()
                        declared_type = type_text(type_source, self._resource_names()) or "any"
                        boundary_node(
                            kind,
                            key,
                            declared_type,
                            element,
                            type_ext(type_source, self._resource_names()),
                        )

        for edge in edges:
            for side, direction, kind in (("from", "out", "wf-input"), ("to", "in", "wf-output")):
                end = edge.get(side)
                if not isinstance(end, dict):
                    continue
                named = str(end.get("port", ""))
                if end.get("kind") == "workflow":
                    boundary_node(kind, named)
                    continue
                owner = by_name.get(str(end.get("nodeId", "")))
                port_id = str(end.get("portId", ""))
                if owner is None or not named or not port_id:
                    continue
                known_ports = [known for known in owner["ports"] if known["id"] == port_id]
                # Of a definition the project does not hold only the
                # connections tell: a name at both ends is two ports.
                unread = declared_by_ref.get(str(owner.get("ref", ""))) == []
                if not known_ports or (
                    unread and all(known["direction"] != direction for known in known_ports)
                ):
                    owner["ports"].append(port(port_id, named, direction, "any"))

        nodes[:0] = [boundary[node_id] for node_id in sorted(boundary)]
        return elsewhere

    @_checks_agents
    def create_task_type(
        self,
        *,
        kind: str,
        name: str,
        facade: str | None = None,
        network: str | None = None,
        viewType: str | None = None,
        template: str | None = None,
    ) -> None:
        """A new class of `kind`, named `name`, before the first workflow.

        `template` names the template it is copied from (`wfpy.type_templates`):
        the class of that file, renamed `name`, with the names it imports
        folded into the imports of this file. With none, a kind that has a
        blank template (`agent`) is copied from it, the nearest one, so a
        workspace's `.wfpy/templates/agent/blank.py` decides what a new agent
        is; the others are written as before.
        """
        self._ensure_identifier(name)
        if kind not in TASK_TYPE_KINDS:
            raise RewriteError(message=f"Invalid task kind: {kind}")
        if template is not None or kind in BLANK_TEMPLATE_KINDS:
            if template is not None and (facade or network or viewType):
                raise RewriteError(
                    message=(
                        "A template is copied as it is written: facade, network "
                        "and viewType go with no template"
                    ),
                    diagnostic={"code": "invalid_template_args"},
                )
            if self._create_from_template(kind=kind, name=name, template=template):
                return
        if kind == "streamblocks":
            if facade not in ("design", "instance"):
                raise RewriteError(
                    message=(
                        "A streamblocks type needs facade='design' or "
                        f"facade='instance', not {facade!r}"
                    )
                )
            if facade == "instance" and not (network or "").strip():
                raise RewriteError(
                    message=(
                        "A streamblocks instance needs network='path/to/network.py' "
                        "— without one there is nothing to compile, run or open"
                    )
                )
        if kind == "tool":
            decorator: cst.BaseExpression = cst.Call(
                func=cst.Name("tool"),
                args=[_keyword_arg("cmd", cst.SimpleString('"echo"'))]
            )
        elif kind == "agent":
            # An agent that runs as written: on the agent and the model the
            # IDE has chosen (ACP with no connector and no model; with no
            # transport it would need an HTTP API key), with a prompt that
            # does something sensible before it is edited ("TODO" was the
            # prompt the model got).
            decorator = cst.parse_expression(AGENT_SCAFFOLD_DECORATOR)
        elif kind == "viewer":
            decorator = cst.Name("viewer")
        elif kind == "task":
            decorator = cst.Name("task")
        elif kind == "streamblocks":
            # The decorator refuses a bad combination too, but writing one into
            # the file and letting import time report it would be a poor way to
            # find out.
            sb_args = [
                _keyword_arg("facade", cst.SimpleString(f'"{facade}"'))
            ]
            if (network or "").strip():
                sb_args.append(
                    _keyword_arg("network", cst.SimpleString(f'"{network}"'))
                )
            decorator = cst.Call(func=cst.Name("streamblocks"), args=sb_args)
        elif kind == "source" and isinstance(viewType, str) and viewType.strip():
            decorator = cst.Call(
                func=cst.Name("source"),
                args=[_keyword_arg("viewType", cst.SimpleString(f'"{viewType.strip()}"'))],
            )
        else:
            # An empty viewType is not the same as none: it would ask the IDE
            # to open with an editor named "". No editor means the default one.
            decorator = cst.Name(kind)
        def port(name: str, type_name: str, direction: str) -> cst.SimpleStatementLine:
            # The direction is said, not left to `Port`'s default ("inout").
            return cst.SimpleStatementLine([
                cst.Assign(
                    targets=[cst.AssignTarget(target=cst.Name(name))],
                    value=cst.Call(
                        func=cst.Subscript(
                            value=cst.Name("Port"),
                            slice=[cst.SubscriptElement(slice=cst.Index(value=cst.Name(type_name)))],
                        ),
                        args=[_keyword_arg("direction", cst.SimpleString(f'"{direction}"'))],
                    ),
                )
            ])

        # A source is the mirror of a viewer: one output, no input. Writing the
        # default In + Out would produce a class the decorator refuses to load.
        if kind == "source":
            ports_body = [port("Out", "File", "out")]
        elif kind == "viewer":
            ports_body = [port("In", "Any", "in")]
        elif kind == "agent":
            # Text in and text out: the payload gives each output port with
            # its type, and `typing.Any` tells the model nothing.
            ports_body = [port("In", "str", "in"), port("Out", "str", "out")]
        else:
            ports_body = [port("In", "Any", "in"), port("Out", "Any", "out")]
        ensure_import = True
        ports_class = cst.ClassDef(
            name=cst.Name("Ports"),
            body=cst.IndentedBlock(body=ports_body)
        )
        class_body: list[cst.BaseStatement] = [ports_class]
        if kind == "source":
            # Annotated with NO default. A class-level default would make this
            # state shared by every node rather than a per-node parameter, and
            # the decorator refuses that outright.
            class_body.insert(0, cst.SimpleStatementLine([
                cst.AnnAssign(
                    target=cst.Name("path"),
                    annotation=cst.Annotation(cst.Name("File")),
                    value=None,
                )
            ]))
            ports_class = ports_class.with_changes(leading_lines=[cst.EmptyLine(indent=False)])
            class_body[1] = ports_class
        elif kind == "task" or (kind == "streamblocks" and facade == "design"):
            # A node of ports and no action is refused as it joins a graph:
            # this one runs as written, and passes on what it is given.
            class_body.append(
                cst.ensure_type(
                    cst.parse_statement("def action(self, value: Any) -> Any:\n    return value\n"),
                    cst.FunctionDef,
                ).with_changes(leading_lines=[cst.EmptyLine(indent=False)])
            )
        class_def = cst.ClassDef(
            name=cst.Name(name),
            decorators=[cst.Decorator(decorator=decorator)],
            body=cst.IndentedBlock(body=class_body),
            # Two blank lines around a top-level definition.
            leading_lines=[cst.EmptyLine(), cst.EmptyLine()],
        )
        updated = self._with_type_definition(class_def)
        if ensure_import:
            # Everything the emitted class needs to RUN, not just `Any`: the
            # decorator that makes it a node and the `Port` its members are
            # built from. Adding one of the three was enough while every file
            # already imported the other two by hand; it stops being enough the
            # moment a node is created in a file that does not.
            if kind == "source":
                # Its ports and its parameter are typed `File`, not `Any`.
                updated = self._ensure_import(updated, "wfpy", ["File"])
            elif kind == "agent":
                pass  # `str`, a builtin
            else:
                updated = self._ensure_any_import(updated)
            # `kind` IS the decorator's name for every kind — `tool` and
            # `agent` are called (`@tool(...)`), which changes the decorator
            # expression but not the symbol that has to be in scope.
            updated = self._ensure_import(updated, "wfpy", ["Port", kind])
        self._set_module(updated)

    def _with_type_definition(self, class_def: cst.ClassDef) -> cst.Module:
        """The module with `class_def` before its first workflow (at the end
        when it has none), two blank lines around it."""
        body = list(self.module.body)
        insert_at = len(body)
        for idx, stmt in enumerate(body):
            if isinstance(stmt, cst.FunctionDef) and self._is_workflow_def(stmt):
                insert_at = idx
                break
        if insert_at < len(body):
            following = body[insert_at]
            blank = 0
            for line in following.leading_lines:
                if line.comment is not None:
                    break
                blank += 1
            if blank < 2:
                body[insert_at] = following.with_changes(
                    leading_lines=[*[cst.EmptyLine()] * (2 - blank), *following.leading_lines]
                )
        new_body = body[:insert_at] + [class_def] + body[insert_at:]
        return self.module.with_changes(body=new_body)

    def _create_from_template(self, *, kind: str, name: str, template: str | None) -> bool:
        """Copy the class of a template of `kind` in as `name`: the one named
        `template`, else the blank. False when no template is named and there
        is no blank to copy (a wfpy installed without its templates), for the
        class to be written as before. A blank that breaks a rule is passed
        over for the next folder's, so one broken file does not stop every
        new class of a kind."""
        from wfpy.type_templates import (
            TemplateError,
            find_template,
            find_usable_blank,
            parse_template,
        )

        try:
            if template is None:
                blank = find_usable_blank(kind, self.file_path)
                if blank is None:
                    return False
                found = blank
            else:
                found = find_template(kind, template, self.file_path)
            cls, imports, _lines = parse_template(_read_source(found.path).text, kind)
        except (TemplateError, OSError) as exc:
            if template is None:
                return False
            if isinstance(exc, OSError):
                raise
            raise RewriteError(message=str(exc), diagnostic={"code": exc.code, **exc.details}) from None
        if name in self._top_level_bindings(self.module):
            raise RewriteError(
                message=f"'{name}' is already defined in this file",
                diagnostic={"code": "name_taken", "name": name},
            )
        comments = [line for line in cls.leading_lines if line.comment is not None]
        class_def = cls.with_changes(
            name=cst.Name(name),
            # Two blank lines around a top-level definition.
            leading_lines=[cst.EmptyLine(), cst.EmptyLine(), *comments],
        )
        used = _names_used(class_def)
        # A name the copied class needs from a module cannot be the name of
        # the class: the class would shadow the import it is written with.
        for imported in imports:
            bound_as = imported.name or imported.module.split(".", 1)[0]
            if bound_as == name and bound_as in used:
                raise RewriteError(
                    message=(
                        f"'{name}' is the name this template needs from "
                        f"{imported.module}, so the class cannot be called that"
                    ),
                    diagnostic={"code": "name_taken", "name": name, "module": imported.module},
                )
        updated = self._with_type_definition(class_def)
        for imported in imports:
            if imported.name is None:
                if imported.module.split(".", 1)[0] in used:
                    updated = self._ensure_module_import(updated, imported.module)
            elif imported.name in used:
                updated = self._ensure_template_import(updated, imported.module, imported.name)
        self._set_module(updated)
        return True

    @staticmethod
    def _top_level_bindings(module: cst.Module) -> dict[str, str | None]:
        """The names the module binds at its top level: each import with the
        module it comes from (`from m import n` gives `n: "m.n"`, `import m`
        gives `m: "m"`), each class, function or assigned name with None."""
        bound: dict[str, str | None] = {}
        for statement in module.body:
            if isinstance(statement, (cst.ClassDef, cst.FunctionDef)):
                bound[statement.name.value] = None
                continue
            if not isinstance(statement, cst.SimpleStatementLine):
                continue
            for small in statement.body:
                if isinstance(small, cst.ImportFrom) and not isinstance(small.names, cst.ImportStar):
                    source = _dotted_name(small.module) if small.module is not None else ""
                    source = "." * len(small.relative) + source
                    for alias in small.names:
                        original = _dotted_name(alias.name)
                        local = alias.asname.name if alias.asname is not None else alias.name
                        if isinstance(local, cst.Name):
                            bound[local.value] = f"{source}.{original}"
                elif isinstance(small, cst.Import):
                    for alias in small.names:
                        if alias.asname is not None and isinstance(alias.asname.name, cst.Name):
                            bound[alias.asname.name.value] = f"{_dotted_name(alias.name)} as"
                        else:
                            top = _dotted_name(alias.name).split(".", 1)[0]
                            bound[top] = top
                elif isinstance(small, (cst.Assign, cst.AnnAssign)):
                    targets = (
                        [t.target for t in small.targets]
                        if isinstance(small, cst.Assign)
                        else [small.target]
                    )
                    for target in targets:
                        if isinstance(target, cst.Name):
                            bound[target.value] = None
        return bound

    def _ensure_template_import(self, module: cst.Module, package: str, name: str) -> cst.Module:
        """`from <package> import <name>` in `module`, for a copied template,
        refused when the file binds `name` to something else.

        The copied class says `name`, so an import of it under another
        spelling (`from wfpy import Port as P`) does not do: the plain name
        is added beside it (`plain`)."""
        bound = self._top_level_bindings(module)
        if name in bound and bound[name] != f"{package}.{name}":
            raise RewriteError(
                message=(
                    f"The template needs '{name}' from {package}, and this file binds "
                    f"'{name}' to something else"
                ),
                diagnostic={"code": "template_import_conflict", "name": name, "module": package},
            )
        return self._ensure_import(module, package, [name], plain=True)

    def _ensure_module_import(self, module: cst.Module, dotted: str) -> cst.Module:
        """`import <dotted>` in `module`, unless it is there already."""
        top = dotted.split(".", 1)[0]
        bound = self._top_level_bindings(module)
        if top in bound and bound[top] != top:
            raise RewriteError(
                message=(
                    f"The template needs the module '{top}', and this file binds "
                    f"'{top}' to something else"
                ),
                diagnostic={"code": "template_import_conflict", "name": top, "module": dotted},
            )
        for statement in module.body:
            if not isinstance(statement, cst.SimpleStatementLine):
                continue
            for small in statement.body:
                if isinstance(small, cst.Import) and any(
                    alias.asname is None and _dotted_name(alias.name) == dotted
                    for alias in small.names
                ):
                    return module
        package_expr = cst.parse_expression(dotted)
        assert isinstance(package_expr, (cst.Name, cst.Attribute))
        new_import = cst.SimpleStatementLine([cst.Import(names=[cst.ImportAlias(name=package_expr)])])
        return module.with_changes(body=self._placed_import(list(module.body), new_import, dotted))

    def create_workflow_type(self, *, name: str) -> None:
        self._ensure_identifier(name)
        body = list(self.module.body)
        insert_at = len(body)
        for idx, stmt in enumerate(body):
            if isinstance(stmt, cst.FunctionDef) and self._is_workflow_def(stmt):
                insert_at = idx
                break
        fn = cst.FunctionDef(
            name=cst.Name(name),
            decorators=[cst.Decorator(decorator=cst.Name("workflow"))],
            params=cst.Parameters([]),
            body=cst.IndentedBlock(body=[cst.SimpleStatementLine([cst.Pass()])])
        )
        new_body = body[:insert_at] + [fn] + body[insert_at:]
        self._set_module(self.module.with_changes(body=new_body))

    def _ensure_any_import(self, module: cst.Module) -> cst.Module:
        return self._ensure_import(module, "typing", ["Any"])

    def _ensure_import(
        self, module: cst.Module, package: str, names: list[str], *, plain: bool = False
    ) -> cst.Module:
        """Make sure `from <package> import <names>` covers every name.

        Generated code has to be code that RUNS. A created task carries a
        `@task` decorator and `Port[Any]()` members, and dropping that into a
        file that imports neither leaves the author with a NameError to fix by
        hand — the sidecar wrote it, so the sidecar owes the import.

        Names are folded into an existing `from <package> import ...` rather
        than added as a second line, because that is what the examples and the
        hand-written workflows look like, and a rewriter should leave a file
        looking the way its author would have written it. Import order within
        the statement is kept alphabetical for the same reason; one written on
        many lines keeps its lines and every comment (`_with_imported_name`).

        A star import already covers everything, and an aliased import
        (`from wfpy import task as t`) is left alone: the name is in scope under
        another spelling, and adding the plain one would be redundant at best
        and shadowing at worst. With `plain`, the caller writes the bare name
        into the file, so an alias does not cover it and the bare name is
        added beside it (`from wfpy import Port, Port as P`).
        """
        wanted = [name for name in names if name]
        if not wanted:
            return module

        body = list(module.body)
        for index, line in enumerate(body):
            # Only a simple statement line can hold an import at module level;
            # a compound statement (a `try:` guarding an optional dependency,
            # say) is left alone rather than rewritten from underneath.
            if not isinstance(line, cst.SimpleStatementLine):
                continue
            statements = list(line.body)
            for position, stmt in enumerate(statements):
                if not isinstance(stmt, cst.ImportFrom):
                    continue
                if stmt.module is None or stmt.relative or _dotted_name(stmt.module) != package:
                    continue
                if isinstance(stmt.names, cst.ImportStar):
                    return module
                present = {
                    alias.name.value
                    for alias in stmt.names
                    if isinstance(alias, cst.ImportAlias)
                    and isinstance(alias.name, cst.Name)
                    and not (plain and alias.asname is not None)
                }
                # An alias covers the name under a different spelling.
                aliased = (
                    set()
                    if plain
                    else {
                        alias.name.value
                        for alias in stmt.names
                        if isinstance(alias, cst.ImportAlias) and alias.asname is not None
                    }
                )
                missing = [name for name in wanted if name not in present and name not in aliased]
                if not missing:
                    return module
                if _on_many_lines(stmt):
                    folded = stmt
                    for name in missing:
                        folded = _with_imported_name(folded, name)
                    statements[position] = folded
                    body[index] = line.with_changes(body=statements)
                    return module.with_changes(body=body)
                merged = sorted(
                    [*stmt.names, *[cst.ImportAlias(name=cst.Name(name)) for name in missing]],
                    key=lambda alias: alias.name.value if isinstance(alias.name, cst.Name) else "",
                )
                # The last alias must not carry a trailing comma.
                merged = [alias.with_changes(comma=cst.MaybeSentinel.DEFAULT) for alias in merged]
                new_statements = list(statements)
                new_statements[position] = stmt.with_changes(names=merged)
                body[index] = line.with_changes(body=new_statements)
                return module.with_changes(body=body)

        package_expr = cst.parse_expression(package)
        assert isinstance(package_expr, (cst.Name, cst.Attribute))
        new_import = cst.SimpleStatementLine([
            cst.ImportFrom(
                module=package_expr,
                names=[cst.ImportAlias(name=cst.Name(name)) for name in sorted(wanted)],
            )
        ])
        return module.with_changes(body=self._placed_import(list(body), new_import, package))

    def _import_group(self, package: str, relative: bool = False) -> int:
        """0 the standard library, 1 an installed package, 2 the project's own."""
        if relative:
            return 2
        top = package.split(".", 1)[0]
        if top in getattr(sys, "stdlib_module_names", ()) or top == "__future__":
            return 0
        from wfpy._project_index import project_root

        root = project_root(self.file_path)
        if (root / top).is_dir() or (root / f"{top}.py").is_file():
            return 2
        return 1

    def _placed_import(
        self, body: list[cst.BaseStatement], new_import: cst.SimpleStatementLine, package: str
    ) -> list[cst.BaseStatement]:
        """`body` with `new_import` among the file's imports, as they are
        grouped: after the last import of its group (the standard library,
        installed packages, the project's own), else between the groups
        around it; after the docstring, one blank line on each side, when the
        file imports nothing yet."""
        start = 0
        if body:
            first = body[0]
            if isinstance(first, cst.SimpleStatementLine) and len(first.body) == 1:
                expr = first.body[0]
                if isinstance(expr, cst.Expr) and isinstance(expr.value, cst.SimpleString):
                    # Keep a module docstring first.
                    start = 1
        # The leading import block (`from __future__` included).
        imports: list[tuple[int, int]] = []  # (index, group)
        index = start
        while index < len(body):
            line = body[index]
            if not (
                isinstance(line, cst.SimpleStatementLine)
                and line.body
                and all(isinstance(stmt, (cst.Import, cst.ImportFrom)) for stmt in line.body)
            ):
                break
            stmt = line.body[0]
            if isinstance(stmt, cst.ImportFrom):
                name = _dotted_name(stmt.module) if stmt.module is not None else ""
                group = -1 if name == "__future__" else self._import_group(name, bool(stmt.relative))
            elif isinstance(stmt, cst.Import):
                group = self._import_group(_dotted_name(stmt.names[0].name))
            else:
                group = 1
            imports.append((index, group))
            index += 1
        group = self._import_group(package)
        if not imports:
            placed = new_import.with_changes(leading_lines=[cst.EmptyLine()] if start else [])
            rest = body[start:]
            if rest and not getattr(rest[0], "leading_lines", True):
                rest = [rest[0].with_changes(leading_lines=[cst.EmptyLine()]), *rest[1:]]
            return [*body[:start], placed, *rest]
        same = [i for i, g in imports if g == group]
        if same:
            at = same[-1] + 1
            return [*body[:at], new_import.with_changes(leading_lines=[]), *body[at:]]
        earlier = [i for i, g in imports if g < group]
        if earlier:
            at = earlier[-1] + 1
            return [*body[:at], new_import.with_changes(leading_lines=[cst.EmptyLine()]), *body[at:]]
        # Before the first import of a later group, which keeps its own lines
        # above the new one and gets a blank line between the two groups.
        at = imports[0][0]
        following = body[at]
        placed = new_import.with_changes(leading_lines=getattr(following, "leading_lines", []))
        return [*body[:at], placed, following.with_changes(leading_lines=[cst.EmptyLine()]), *body[at + 1:]]

    def connect(
        self,
        *,
        workflow: str | None = None,
        from_expr: str | None = None,
        to_expr: str | None = None,
        from_port: Any | None = None,
        to_port: Any | None = None,
    ) -> None:
        fn, body = self._get_workflow_body(workflow)
        # A port of a spec is named as a diagram shows it, one of an expression
        # as Python does: either is written by its attribute. From here on both
        # ends are expressions, whichever form the caller gave: the sidecar's
        # preflight reads two expressions only.
        from_by_port, to_by_port = from_expr is None, to_expr is None
        if from_expr is None:
            from_expr = self._port_expr_from_spec(from_port)
        if to_expr is None:
            to_expr = self._port_expr_from_spec(to_port)
        from_expr = self.own_port_as_written(from_expr, workflow)
        to_expr = self.own_port_as_written(to_expr, workflow)
        from_expr, to_expr, *copies = self._copies_given(fn, from_expr, to_expr)
        self._refuse_copies(*copies)
        self._refuse_unknown_end(from_expr, workflow, by_port=from_by_port)
        self._refuse_unknown_end(to_expr, workflow, by_port=to_by_port)
        source, target = from_expr, to_expr
        from_expr = self.port_as_written(source, "out", workflow, shown=from_by_port)
        to_expr = self.port_as_written(target, "in", workflow, shown=to_by_port)
        not_read = [
            *self._port_not_read(workflow, source, "out", from_expr, from_by_port, "Connected"),
            *self._port_not_read(workflow, target, "in", to_expr, to_by_port, "Connected"),
        ]
        ends = [
            _parse_user_expression(from_expr, "the connection's source"),
            _parse_user_expression(to_expr, "the connection's target"),
        ]
        sources = self._texts_of_end(fn, plain_end_text(from_expr), "out")
        targets = self._texts_of_end(fn, plain_end_text(to_expr), "in")

        def refuse_joined(line: int | None) -> NoReturn:
            raise RewriteError(
                message=duplicate_refusal(
                    from_expr, to_expr, lines=(line,), file=self.file_path, written=False
                ),
                diagnostic={
                    "code": DUPLICATE,
                    "details": {"source": from_expr, "target": to_expr, "line": line},
                },
            )

        if (helper := self._written_by_a_helper(fn, sources, targets)) is not None:
            refuse_joined(helper[0])
        named = self._connect_named(fn)
        call = cst.Call(func=named, args=[cst.Arg(value=end) for end in ends])
        places = []
        joined: cst.BaseStatement | None = None
        lack: list[cst.IndentedBlock] = []
        if copies == [None, None]:
            joined, lack = self._arms_without_it(fn, ends, sources, targets)
        if joined is not None:
            refuse_joined(self._line_of(joined))
        # Where other lines give the name a node too, the line goes to the one meant.
        made = {
            one.of: {id(by.small) for by in one.made}
            for one in copies
            if one is not None and len(one.made) < len(self._makings(fn, one.of))
        }
        where = [[arm] for arm in lack] or [self._blocks_for_connection(fn, *ends, made=made)]
        for blocks in where:
            place = self._place(fn, blocks, "connect", [call])
            if place is None:
                self._refuse_no_place(fn, body, ends)
            places.append(place)
        before = self.module, self._drawn_graph(workflow)
        edit, lines = Body(fn), []
        for block, at in places:
            own = edit.now(block)
            line = cst.SimpleStatementLine([cst.Expr(call.deep_clone())])
            inside, line = self._with_line(own.body, at, line)
            lines.append(line)
            edit.change({id(own): own.with_changes(body=inside)})
        self._replace_node(fn, edit.fn)
        if not isinstance(named, cst.Name) or not self._binds(named.value, fn):
            # A file that says `wfpy.connect`, or connects nothing yet.
            self._import_connect(named)
        some_runs: list[Meeting] = []
        self._refuse_another(workflow, lines[0], copies, before[0])
        for stmt in lines:
            met = self._made_with(workflow, stmt, targets)
            there = met[0].there if met and met[0].always else None
            some_runs += met
            if (
                there is not None
                and _of_a_name(from_expr)
                and any(_same_endpoint(there.source, text) for text in sources)
            ):
                self._set_module(before[0])
                refuse_joined(self._line_of(there.at.stmt))
            self._refuse_connection(workflow, stmt, from_expr, to_expr, *before)
            if there is not None:
                self._set_module(before[0])
                self._refuse_second(there, from_expr, to_expr)
        for meets in some_runs:
            self._warn_of_some_runs(meets)
        for stmt in lines:
            self._warn_in_doubt(workflow, stmt, ends, "Connected")
        self._warn_not_read(not_read)
        self._warn_of_copies(workflow, copies, lines[0])

    def own_port_as_written(self, expr: str, workflow: str | None) -> str:
        """The end `expr` of a new connection as the file says it: a name alone
        that `workflow`'s body does not bind is the workflow's own port of that
        name, which is written as a text. Refused where it declares none and
        nothing binds the name."""
        fn, _body = self._get_workflow_body(workflow)
        name = expr.strip()
        if (port := self._own_port_named(fn, name)) is not None:
            return port
        if name.isidentifier() and not keyword.iskeyword(name):
            self._refuse_unbound(cst.Name(name), fn, "the connection")
        return expr

    def _own_port_named(self, fn: cst.FunctionDef, name: str) -> str | None:
        """The text of the port of workflow `fn` that the name alone `name` is in
        a request, None where it is none: the body gives the name something, or
        the workflow declares no such port."""
        if not name.isidentifier() or keyword.iskeyword(name) or name in locals_of(fn):
            return None
        own = self._own_ports(fn, self._drawn_index(), None)
        declared = not self._binds(name, fn) if own is None else name in own[0] or name in own[1]
        return python_literal(name) if declared else None

    def _arms_without_it(
        self,
        fn: cst.FunctionDef,
        ends: Sequence[cst.BaseExpression],
        sources: Sequence[str],
        targets: Sequence[str],
    ) -> tuple[cst.BaseStatement | None, list[cst.IndentedBlock]]:
        """Where several parts of workflow `fn` give a name of `ends` a node,
        and some of them join it as asked: the others, which the connection is
        for. Where each of them does, the first line that does too."""
        have: dict[int, cst.BaseStatement] = {}
        for join in self._joins(fn) if all(map(_of_a_name, (sources[0], targets[0]))) else ():
            if any(_same_endpoint(join.source, text) for text in sources) and any(
                _same_endpoint(join.target, text) for text in targets
            ):
                have.setdefault(id(join.at.block), join.at.stmt)
        names = self._local_reads(fn, ends) if have else []
        reading = self._reading(fn, names)
        lack: dict[int, cst.IndentedBlock] = {}
        for name in names:
            makers = {id(block): block for block in self._blocks_that_bind(fn, name)}
            if len(makers) < 2:
                continue  # `_made_with` says whether the two lines meet
            if makers.keys() <= have.keys():
                return next(stmt for own, stmt in have.items() if own in makers), []
            if makers.keys().isdisjoint(have):
                continue
            for own, block in makers.items():
                if own in have or not reading.possible(reading.at(block, len(block.body))):
                    continue
                others = [one for one in makers.values() if one is not block]
                found = self._blocks_for_connection(fn, ends[0], ends[1], but=others)[-1]
                if found is not fn.body:
                    lack[id(found)] = found
        # A line in one of them serves the parts inside it too.
        inner = {
            id(at.block)
            for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            if any(id(block) in lack for block, _stmt in at.path[:-1])
        }
        return None, [block for own, block in lack.items() if own not in inner]

    def _made_with(
        self, workflow: str | None, stmt: cst.BaseStatement, targets: Sequence[str]
    ) -> list[Meeting]:
        """The connections into one of `targets`, the port that the new line
        `stmt` joins, that a run may make with it: first those that every run
        has which comes to that line (`Meeting.always`)."""
        fn, _body = self._get_workflow_body(workflow)
        joins = self._joins(fn)
        new = next((join for join in joins if join.at.stmt is stmt), None)
        if new is None or not _of_a_name(_end_text(new.target)):
            return []
        names = _free_names(new.target)
        found = [
            met
            for one in joins
            if one is not new and any(_same_endpoint(one.target, text) for text in targets)
            if (met := meeting(fn, one, new, names, self._reach)) is not None
        ]
        return sorted(found, key=lambda met: not met.always)

    def _warn_of_some_runs(self, met: Meeting) -> None:
        """Say that the runs which make both connections of `met` are refused:
        which runs, where the blocks of the two say it, and a run's words."""
        parts = []
        for one, two in ((met.first, met.other), (met.other, met.first)):
            around = {id(block) for block, _stmt in two.at.path}
            inside = [
                holder
                for holder, (block, _stmt) in zip(one.at.holders, one.at.path[1:])
                if id(block) not in around and not isinstance(holder, cst.With)
            ]
            if inside:
                parts.append(inside[-1])
        which = ""
        if met.kept and all(isinstance(part, (cst.If, cst.Else, cst.For)) for part in parts):
            first_lines = {id(stmt) for join in met[1:3] for _block, stmt in join.at.path}
            words = [
                ("else" if isinstance(part, cst.Else) else "for")
                if not isinstance(part, cst.If)
                else ("if" if id(part) in first_lines else "elif")
                for part in parts
            ]
            lines = [f"the '{word}' at line {self._line_of(p)}" for word, p in zip(words, parts)]
            which = f": those that build {' and '.join(lines)}"
        self._warn_of_two(_as_written(met.first, met.other), f"Some runs are refused{which}. ")

    def _refuse_second(self, there: Join, from_expr: str, to_expr: str) -> NoReturn:
        """Refuse a connection into the port that `there` goes into."""
        line, producer = self._line_of(there.at.stmt), _said_end(there.source)
        into = "output" if own_port_name(to_expr) is not None else "node"
        source, target = (_said_end(cst.parse_expression(one)) for one in (from_expr, to_expr))
        raise RewriteError(
            message=second_producer_refusal(
                target, producer, source, into, lines=(line,), file=self.file_path
            ),
            diagnostic={
                "code": SECOND_PRODUCER,
                "details": {
                    "source": from_expr,
                    "target": to_expr,
                    "producer": producer,
                    "line": line,
                },
            },
        )

    def _refuse_connection(
        self,
        workflow: str | None,
        stmt: cst.CSTNode,
        from_expr: str,
        to_expr: str,
        module: cst.Module,
        drawn: dict[str, Any],
    ) -> None:
        """Refuse the `connect()` this op wrote at `stmt`, and put `module`
        back, where the workflow would not start for it
        (`graph.refused_connections`). Read from the graph the edit leaves, so
        that whatever name an end is written by it is the port of the node it
        names there; `drawn` is the graph before it, which has the line of
        another `connect()` as the file has it."""
        fn, _body = self._get_workflow_body(workflow)
        left = self._drawn_graph(workflow)
        nodes, edges = left["nodes"], left["edges"]
        ends, comes_to, at = self._static_ends(fn, nodes), self._comes_to(fn), self._line_of(stmt)
        lines = {edge.get("edgeId"): _written_line(edge) for edge in drawn["edges"]}
        at_line = [edge for edge in edges if _written_line(edge) == at]
        written = next((edge for edge in at_line if _written_end(edge["to"]) == to_expr), None)
        written = written or next(iter(at_line), None)
        if written is None:
            return
        source, target = ends(written["from"], True), ends(written["to"], False)
        self.ends_known = source.known and target.known
        refused = next(
            (
                one
                for one in _refused_edges(
                    nodes,
                    # Last, wherever its line went: it is what is refused.
                    [*(edge for edge in edges if edge is not written), written],
                    lambda line: line == at or comes_to(line),
                    ends,
                    lambda edge: None if edge is written else lines.get(edge.get("edgeId")),
                )
                if one.edge is written
            ),
            None,
        )
        if refused is None:
            # A drawing says no error of a line in a part, nor of a name that
            # holds one node or another: this line is refused for its ends
            # where each of those nodes is, since every run that has it stops.
            said = [
                refusal(ends(edge["from"], True), ends(edge["to"], False), file=self.file_path)
                for edge in at_line
            ]
            if said[0] is None or None in said:
                return
            refused = _RefusedEdge(at_line[0], *said[0])
            source, target = ends(at_line[0]["from"], True), ends(at_line[0]["to"], False)
        details: dict[str, Any] = {"source": from_expr, "target": to_expr}
        if refused.other is not None:
            details["producer"] = _written_end(refused.other["from"])
            details["line"] = lines.get(refused.other.get("edgeId"))
        elif refused.code in (WRONG_SOURCE, WRONG_TARGET):
            details["endpoint"] = from_expr if refused.code == WRONG_SOURCE else to_expr
        elif refused.code == TYPE_MISMATCH:
            gives, takes = source.type, target.type
            of_one = feeds(gives, takes)  # refused for their extensions
            texts = (gives.text, takes.text) if of_one else said_apart(gives, takes)
            details["sourceType"], details["targetType"] = texts
            if source.ext and target.ext:
                details["sourceExt"], details["targetExt"] = source.ext, target.ext
        self._set_module(module)
        raise RewriteError(
            message=refused.message, diagnostic={"code": refused.code, "details": details}
        )

    def _drawn_index(self) -> Any:
        """The project's files as a drawing reads them, this one as the engine
        holds it: one reading for the module as it stands."""
        from wfpy._project_index import ProjectIndex

        cached = getattr(self, "_ports_index_cache", None)
        if cached is None or cached[0] is not self.module:
            index = ProjectIndex.for_file(self.file_path)
            # A class in a file with a syntax fault still has its ports.
            index.repair_unparsed = True
            # This file is read as the engine holds it, which a caller may
            # have given and not loaded from disk.
            index.use_text(self.file_path, self.module.code)
            cached = self._ports_index_cache = (self.module, index)
        return cached[1]

    def _static_ends(
        self, fn: cst.FunctionDef, nodes: list[dict[str, Any]]
    ) -> Callable[[dict[str, Any], bool], End]:
        """What the source declares of an end of an edge among `nodes`, asked
        with the end and whether it is the source, as a run has it of the port
        (`graph._Ends`). An end it does not wholly tell says nothing: a class or
        a workflow not followed or not read to its end, a name bound to nodes
        of two classes, a direction written by a name."""
        from wfpy._project_index import ports_told

        index = self._drawn_index()
        by_id: dict[str, list[dict[str, Any]]] = {}
        for node in nodes:
            by_id.setdefault(str(node.get("id", "")), []).append(node)
        bound = self._names_the_workflow_binds(fn, index.tree(Path(self.file_path).resolve()))
        withheld = _named_unknown(nodes)
        told: dict[str, tuple[str, list[PortOf]] | None] = {}
        own = self._own_ports(fn, index, bound if self._made_in_a_function(fn) else None)

        def ports_of(ref: str) -> tuple[str, list[PortOf]] | None:
            if ref not in told:
                here = not ref or ref.split("(")[0].split(".")[0].strip() in bound
                told[ref] = None if here else ports_told(index, self.file_path, ref)
            return told[ref]

        def end(written: dict[str, Any], giving: bool) -> End:
            port = str(written.get("port", ""))
            if written.get("kind") == "workflow":
                if own is None:
                    return End(_written_end(written), THE_WORKFLOW)
                return end_of_workflow(port, giving, *own)
            of = str(written.get("nodeId", ""))
            held = by_id.get(of, [])
            of_class = {str(node.get("ref", "")) for node in held}
            found = ports_of(of_class.pop()) if len(of_class) == 1 else None
            if of in withheld or found is None:
                return End(_written_end(written), of)
            return end_of_node(str(written.get("label") or of), port, giving, found[1])

        return end

    def _made_in_a_function(self, fn: cst.FunctionDef) -> bool:
        """Whether `fn` is written inside another function (a factory's)."""

        def has(body: Sequence[cst.BaseStatement]) -> bool:
            return any(
                stmt is fn
                or isinstance(stmt, cst.BaseCompoundStatement)
                and not isinstance(stmt, (cst.FunctionDef, cst.ClassDef))
                and any(has(block) for block in _statement_blocks(stmt))
                for stmt in body
            )

        return not has(self.module.body)

    def _own_ports(
        self, fn: cst.FunctionDef, index: Any, bound: set[str] | None
    ) -> tuple[dict[str, tuple[Form, str]], dict[str, tuple[Form, str]]] | None:
        """The inputs and the outputs `fn`'s decorator declares, each its type
        and its extension; None where it writes them in a way this does not follow
        (`inputs=INPUTS`, `**shared`). `bound` are the names bound by the function
        `fn` is made in, None for one of the module's own."""
        found = self._workflow_decorator(fn)
        sides: list[dict[str, tuple[Form, str]]] = [{}, {}]
        if found is None or not isinstance(found[1].decorator, cst.Call):
            return sides[0], sides[1]
        for arg in found[1].decorator.args:
            if arg.keyword is None and arg.star:
                return None
            if arg.keyword is None or arg.keyword.value not in ("inputs", "outputs"):
                continue
            side = sides[arg.keyword.value == "outputs"]
            if not isinstance(arg.value, cst.Dict):
                return None
            for element in arg.value.elements:
                name = _string_value(element.key) if isinstance(element, cst.DictElement) else None
                if name is None:
                    return None
                written = _expr_to_code(element.value)
                side[name] = (
                    type_written(index, self.file_path, written, bound),
                    type_ext(written.strip(), self._resource_names()) or "",
                )
        return sides[0], sides[1]

    def _joined_by_a_name(
        self, fn: cst.FunctionDef, sources: list[str], targets: list[str]
    ) -> RewriteError | None:
        """The refusal of a deletion where a `connect()` of workflow `fn` joins
        one of `sources` to one of `targets` by a name that holds the port
        (`last = a.Out`, `connect(last, b.In)`): other ports may go through that
        line, so it is not taken out. None where no line is known to."""
        reads: dict[str, list[Use]] = {}
        giving = {
            id(small): (small, at.stmt)
            for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            if isinstance(at.stmt, cst.SimpleStatementLine)
            for small in at.stmt.body
        }

        def name_of(
            end: cst.BaseExpression, line: cst.BaseStatement, texts: list[str], seen: set[int]
        ) -> str | None:
            """The name `end` is where it may hold one of `texts` at `line`, ""
            where it is one of them as it is written, None for another port."""
            if any(_same_endpoint(end, text) for text in texts):
                return ""
            if not isinstance(end, cst.Name):
                return None
            if end.value not in reads:
                reads[end.value] = self._reach(fn, [end.value])
            for use in reads[end.value]:
                for giver in sorted(one for one in use.givers if one in giving and one not in seen):
                    if use.stmt is not line:
                        continue
                    seen.add(giver)
                    small, above = giving[giver]
                    value = _value_given(small, end.value)
                    if value is not None and name_of(value, above, texts, seen) is not None:
                        return end.value
            return None

        for join in self._joins(fn):
            source = name_of(join.source, join.at.stmt, sources, set())
            target = name_of(join.target, join.at.stmt, targets, set())
            name = source or target
            if source is not None and target is not None and name:
                at = self._line_of(join.at.stmt)
                return RewriteError(
                    message=(
                        f"This connection is written with the name '{name}' (line {at}), so it "
                        "cannot be deleted here. Change that line in the file."
                    ),
                    diagnostic={"code": "connection_elsewhere", "name": name, "line": at},
                )
        return None

    def _joins(self, fn: cst.FunctionDef) -> list[Join]:
        """The connections of workflow `fn`'s body, in its blocks too, that a
        line makes whenever it runs."""
        from wfpy._connect_calls import calls_in

        connects = self._connects(fn)
        found = []
        for i, at in enumerate(statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))):
            for called in calls_in(at.stmt) if isinstance(at.stmt, cst.SimpleStatementLine) else ():
                ends = _connect_ends(called.call) if connects(called.written) else None
                if ends is not None and called.held_by is None:
                    found.append(Join(at, i, ends[0].value, ends[1].value))
        return found

    def _joined_twice(self, fn: cst.FunctionDef) -> list[Twice]:
        """The connections of workflow `fn` that go into a port another one goes
        into, with that one first: where both are made whenever the block of the
        inner one runs (two arms of an `if` may each have one), and else those
        that a run with the default arguments makes (`_met_by_default`)."""
        into: dict[str, list[Join]] = {}
        for join in self._joins(fn):
            into.setdefault(_said_end(join.target), []).append(join)
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        ended = [i for i, at in enumerate(statements_in(body)) if jumps(at.stmt)]
        found = [
            _as_written(first, join)
            for joins in into.values()
            for i, join in enumerate(joins)
            if (
                first := next(
                    (
                        one
                        for one in joins[:i]
                        if (one.runs_whenever(join, ended) or join.runs_whenever(one, ended))
                        and self._is_one_node(fn, one, join)
                    ),
                    None,
                )
            )
            is not None
        ]
        seen = {one.port for one in found}
        return found + self._met_by_default(
            fn,
            [
                joins
                for port, joins in into.items()
                if port not in seen and (len(joins) > 1 or joins[0].at.loops)
            ],
        )

    def _met_by_default(self, fn: cst.FunctionDef, groups: Sequence[list[Join]]) -> list[Twice]:
        """The first two connections into one port that a run of workflow `fn`
        with the default arguments makes, of each of `groups`, which has those
        written into one. A line of a loop may be both, and two arms of an `if`
        in a loop. Nothing is said of a port where the source does not show in
        which order such a run comes to the lines."""
        turns = self._default_run(fn) if groups else None
        if turns is None:
            return []
        smalls: dict[int, list[cst.BaseSmallStatement]] = {}
        gives: dict[int, set[str]] = {}
        # The lines that bind or delete each name.
        named: dict[str, set[int]] = {}
        headers: set[str] = set()
        for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock)):
            if not isinstance(at.stmt, cst.SimpleStatementLine):
                headers |= given_by_line(at.stmt)
            elif (line := self._line_of(at.stmt)) is not None:
                smalls[line] = list(at.stmt.body)
                for small in at.stmt.body:
                    gives[id(small)] = bound_in(small) | deleted_in(small)
                    for name in gives[id(small)]:
                        named.setdefault(name, set()).add(line)

        def lines_of(joins: Sequence[Join]) -> set[int]:
            ends = [end for join in joins for end in (join.source, join.target)]
            own = [line for join in joins if (line := self._line_of(join.at.stmt)) is not None]
            return set(own).union(*(named.get(n, ()) for end in ends for n in _free_names(end)))

        def met(joins: list[Join], came: Sequence[int]) -> Twice | None:
            by_small: dict[int, list[Join]] = {}
            for join in joins:
                by_small.setdefault(id(join.small), []).append(join)
            into = set(_free_names(joins[0].target))
            steps = [small for line in came for small in smalls.get(line, ())]

            def said(end: cst.BaseExpression, at: int) -> str:
                """The end as a drawing names the node it has at that step."""
                name, dot, port = _said_end(end).partition(".")
                drawn = self._drawn_as(fn, name, came)
                made = {id(one.small) for one in drawn.makings}
                nodes = sum(id(small) in made for small in steps[:at])
                if not dot or not nodes:
                    return _said_end(end)
                return f"{drawn.names[nodes - 1] or name}.{port}"

            first: tuple[Join, int] | None = None
            for i, small in enumerate(steps):
                for join in by_small.get(id(small), ()):
                    if first is not None:
                        sources = said(first[0].source, first[1]), said(join.source, i)
                        return Twice(first[0], join, said(join.target, i), sources)
                    first = join, i
                if not into.isdisjoint(gives[id(small)]):
                    first = None
            return None

        followed = [
            joins
            for joins in groups
            if _of_a_name(_end_text(joins[0].target))
            and headers.isdisjoint(_free_names(joins[0].target))
        ]
        came = turns.order({line for joins in followed for line in lines_of(joins)})
        found = []
        for joins in followed:
            own = lines_of(joins)
            order = turns.order(own) if came is None else [line for line in came if line in own]
            if order is not None and (twice := met(joins, order)) is not None:
                found.append(twice)
        return found

    def _is_one_node(self, fn: cst.FunctionDef, first: Join, other: Join) -> bool:
        """Whether the targets of two connections, written alike, `first` above
        the `other`, are the port of one node: no line between the two gives the
        name another, as one of a loop may on its next turn."""
        names = _free_names(other.target)
        if not names:
            return True  # an output of the workflow
        if not _of_a_name(_end_text(other.target)):
            return False
        uses = {(id(use.stmt), use.name): use.givers for use in self._reach(fn, names)}
        inner, outer = sorted((first, other), key=lambda one: -len(one.at.path))
        lines = list(statements_in(cst.ensure_type(fn.body, cst.IndentedBlock)))
        between = {
            id(giver) for at in lines[first.order + 1 : other.order] for giver in givers(at.stmt)
        }
        for name in names:
            of_inner = uses.get((id(inner.at.stmt), name), frozenset())
            of_outer = uses.get((id(outer.at.stmt), name), frozenset())
            if not of_inner or None in of_inner or not of_inner <= of_outer:
                return False
            if not between.isdisjoint(cast("frozenset[int]", of_inner)):
                return False
        return True

    def _warn_of_two_producers(
        self, workflow: str | None, before: Sequence[Twice], name: str = ""
    ) -> None:
        """Say, in a run's words, each port that an edit leaves with two
        connections into it, where they were not there `before` it: every run
        that comes to the two lines is refused for them, or the one with the
        default arguments (`_joined_twice`). Lines that read `name`, which the
        edit gave a node on one more way, are said again."""
        fn, _body = self._get_workflow_body(workflow)
        had = {
            twice.key
            for twice in before
            if name not in (*_free_names(twice.first.source), *_free_names(twice.other.source))
        }
        for twice in self._joined_twice(fn):
            if twice.key not in had:
                self._warn_of_two(twice)

    def _warn_of_two(self, twice: Twice, when: str = "") -> None:
        """Say `when`, and in a run's words, that the later connection of `twice`
        goes into the port that the first goes into."""
        first, other, port, (one, two) = twice
        lines = self._line_of(first.at.stmt), self._line_of(other.at.stmt)
        file = self.file_path
        if one == two and _of_a_name(one):
            code, message = DUPLICATE, duplicate_refusal(one, port, lines=lines, file=file)
        else:
            into = "node" if _string_constant(other.target) is None else "output"
            code = SECOND_PRODUCER
            message = second_producer_refusal(port, one, two, into, lines=lines, file=file)
        self.warnings.append({"code": code, "message": when + message, "line": lines[1]})

    def _written_by_a_helper(
        self, fn: cst.FunctionDef, sources: list[str], targets: list[str]
    ) -> tuple[int, str] | None:
        """The line of the body's call, and what it calls, of the helper that
        joins one of `sources` to one of `targets`, each a way to write an
        end; None where no helper this reading follows does."""

        def is_one(end: dict[str, Any], texts: list[str]) -> bool:
            if end["kind"] == "workflow":
                return any(own_port_name(text) == end["port"] for text in texts)
            return _written_end(end) in texts

        nodes, edges, _types = self._static_reading(fn)
        unknown = _bound_more_than_once(nodes) | _named_unknown(nodes)
        for edge in edges:
            called: dict[str, Any] | None = edge.get("_called")
            if called is None or _touches(edge, unknown):
                continue
            if is_one(edge["from"], sources) and is_one(edge["to"], targets):
                return called["line"], called["name"]
        return None

    def _line_without_connections(
        self, fn: cst.FunctionDef, gone: Callable[[tuple[cst.BaseExpression, ...]], bool]
    ) -> Callable[
        [cst.SimpleStatementLine, cst.SimpleStatementLine],
        cst.SimpleStatementLine | cst.RemovalSentinel,
    ]:
        """What a line of workflow `fn` (as it was, as a transformer has it)
        is without the connections whose source and target `gone` takes."""
        from wfpy._connect_calls import calls_in

        connects, unread = self._connects(fn), self._unread_names(fn)
        last = fn.body.body[-1] if fn.body.body else None

        def without(
            line: cst.SimpleStatementLine, updated: cst.SimpleStatementLine
        ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
            taken: dict[int, cst.Call] = {}
            kept: dict[int, cst.Call] = {}
            for called in calls_in(line):
                ends = _connect_ends(called.call) if connects(called.written) else None
                if ends is not None:
                    into = taken if gone((ends[0].value, ends[1].value)) else kept
                    into[id(called.written)] = called.written
            if not taken:
                return updated
            if shared := taken.keys() & kept.keys():
                at = self._line_of(taken[shared.pop()])
                raise RewriteError(
                    message=(
                        f"Line {at} makes this connection and others. Change that line in the "
                        "file, then try again."
                    ),
                    diagnostic={"code": "edge_not_alone", "line": at},
                )
            return _without_calls(line, list(taken.values()), unread, line is last)

        return without

    def _texts_of_end(
        self, fn: cst.FunctionDef, expr: str, side: str, *, shown: bool = False
    ) -> list[str]:
        """The ways a connection of `fn` may write the end `expr`: `expr`
        alone where it names no port this reading knows."""
        if (port := self._own_port_named(fn, expr.strip())) is not None:
            return [port, expr]  # as the file has it, in a line that fails too
        try:
            return self._texts_of_port(fn, *_node_and_port(expr), side, shown) or [expr]
        except RewriteError:
            return [expr]

    def delete_node(
        self,
        *,
        workflow: str | None = None,
        name: str,
        nodeId: str | None = None,
        nodeScope: str | None = None,
        nodeSource: Mapping[str, Any] | None = None,
    ) -> None:
        """Take out the lines that make node `name` and the connections that
        name it. Where the request says which node it means (`_node_meant`),
        that node's line alone goes, with the connections that read no other
        node by the name; one that may read another stays. A line that uses the
        node in another way, and would have nothing left to use, is not taken
        out, since what it does is not known: the edit is refused at it."""
        fn, body = self._get_workflow_body(workflow)
        meant = self._node_meant(fn, name, nodeId, nodeScope, nodeSource)
        if meant is not None:
            self._refuse_on_one_line(meant)
        self._refuse_no_node(fn, meant.name if meant is not None else name, workflow)
        lines = [
            at.stmt for at in statements_in(body) if isinstance(at.stmt, cst.SimpleStatementLine)
        ]
        gone: list[cst.BaseSmallStatement] = [
            small
            for line in lines
            for small in line.body
            if isinstance(small, cst.Assign) and name in _alone_bound(small)
        ]
        if meant is not None:
            gone = [meant.small]
        if not gone:
            for made in self._makings_on_one_line(fn, name):
                self._refuse_on_one_line(made)
            raise RewriteError(
                message=f"Node not found: {name}", diagnostic={"code": "node_not_found"}
            )
        taken = {id(small) for small in gone}
        names = sorted({named for small in gone for named in bound_in(small)})
        uses = self._reach(fn, names)
        lost = [use for use in uses if use.givers - {None} and use.givers - {None} <= taken]
        own = {id(use.stmt) for use in lost if use.by is None}

        without = self._line_without_connections(
            fn, lambda ends: any(_node_of_end(end) in names for end in ends)
        )
        changes: dict[int, Any] = {}
        for line in lines:
            places = [place for place, small in enumerate(line.body) if id(small) in taken]
            left: Any = _line_without(line, places) if places else line
            if isinstance(left, cst.SimpleStatementLine) and (
                meant is None or places or id(line) in own
            ):
                left = without(left, left)
            if left is not line:
                changes[id(line)] = left
        for use in lost:
            left = changes.get(id(use.stmt), use.stmt)
            if use.by is not None or (
                isinstance(left, cst.CSTNode) and reads_still(left, use.name)
            ):
                raise self._left_behind(use)
        edit, twice = Body(fn), self._joined_twice(fn)
        edit.change(changes)
        self._refuse_read_by_a_function(edit.fn, [n for n in names if n not in locals_of(edit.fn)])
        self._replace_node(fn, edit.fn)
        if meant is not None and meant.copies:
            line_of = meant.line
            self._warn_of_more(
                f"Line {line_of} made every copy of this node, so all of them are gone.", line_of
            )
        # What read this node on some ways, and another on the others.
        shared = {(id(edit.now(u.stmt)), u.name) for u in uses if u.givers & taken}
        for use in self._reach(edit.fn, names):
            if None in use.givers and (id(use.stmt), use.name) in shared:
                self._warn_of_missing(use.stmt, use.name)
        self._warn_of_two_producers(workflow, twice)

    def _warn_of_missing(self, stmt: cst.BaseStatement, name: str) -> None:
        at = self._line_of(stmt)
        self._warn(
            f"Line {at} still uses '{name}', and some runs do not make it now. "
            "In those, that line fails.",
            name,
            at,
        )

    def _left_behind(self, use: Use) -> RewriteError:
        """The refusal of a deletion for a line that uses the node and is no
        connection."""
        line = self._line_of(use.stmt)
        if use.by is not None:
            message = (
                f"Not deleted: line {line} calls {use.by}(), which uses '{use.name}'. "
                "Change that function in the file, then try again."
            )
        else:
            message = (
                f"Not deleted: line {line} still uses '{use.name}' "
                f"('{self._first_words(use.stmt)}'). Change that line in the file, then try again."
            )
        return RewriteError(
            message=message, diagnostic={"code": "node_in_use", "name": use.name, "line": line}
        )

    def _refuse_read_by_a_function(self, fn: cst.FunctionDef, names: list[str]) -> None:
        """Refuse a deletion that leaves a function of the body `fn` reading one
        of `names`, which no line of it gives any more."""
        for inner in m.findall(fn.body, m.FunctionDef() | m.Lambda()) if names else ():
            read = (
                _read_in(inner)
                if isinstance(inner, cst.FunctionDef)
                else _free_names(cst.ensure_type(inner, cst.Lambda))
            )
            for name in names:
                if name in read:
                    line = self._line_of(inner)
                    raise RewriteError(
                        message=(
                            f"Not deleted: the function at line {line} still uses '{name}'. "
                            "Change that function in the file, then try again."
                        ),
                        diagnostic={"code": "node_in_use", "name": name, "line": line},
                    )

    def _first_words(self, stmt: cst.BaseStatement) -> str:
        """The first line of a statement, cut where it is long."""
        text = self.module.code_for_node(stmt.with_changes(leading_lines=[])).strip()
        text = text.splitlines()[0]
        return text if len(text) <= 40 else f"{text[:37]}..."

    def _end_to_delete(
        self, workflow: str | None, expr: str | None, port: Any, side: str
    ) -> tuple[str, tuple[bool, ...]]:
        """One end of a connection to delete, given as `connect` takes one, as
        an expression, and the readings to try of it (`shown` of
        `port_as_written`). An editor names a port as it is drawn, another
        caller as the file writes it: an expression is read both ways, and
        what is written decides. An id of the graph says the attribute, and a
        port (`from_port`) the name. No connection has an end by an id that
        says the other side: the drawing gives it to an end of its side."""
        if expr:
            text = str(expr).strip()
            if (of_id := _read_port_id(text)) is not None:
                if of_id[1] not in (None, side):
                    raise RewriteError(
                        message="Edge not found", diagnostic={"code": "edge_not_found"}
                    )
                return self.end_given(text, side)[0], (False,)
            return text, (False, True)
        if port is not None:
            return self._port_expr_from_spec(port), (True,)
        raise RewriteError(
            message="missing source or target endpoint", diagnostic={"code": "parse_error"}
        )

    def delete_edge(
        self,
        *,
        workflow: str | None = None,
        from_expr: str | None = None,
        to_expr: str | None = None,
        from_port: Any = None,
        to_port: Any = None,
    ) -> None:
        fn, _ = self._get_workflow_body(workflow)
        from wfpy._connect_calls import calls_in

        from_text, from_readings = self._end_to_delete(workflow, from_expr, from_port, "out")
        to_text, to_readings = self._end_to_delete(workflow, to_expr, to_port, "in")
        of_it, like_it = self._lines_of_ends(workflow, fn, from_text, to_text)
        from_text, to_text, *copies = self._copies_given(fn, from_text, to_text)
        if (pair := _of_one_loop(*copies)) is not None:
            raise self._joined_by_a_name(fn, [from_text], [to_text]) or pair
        # An end the wrong way round is on the port of the other side.
        meant = [
            [
                (
                    self._texts_of_end(fn, from_text, source, shown=by_name),
                    self._texts_of_end(fn, to_text, target, shown=name_too),
                )
                for source, target in sides
                for by_name in from_readings
                for name_too in to_readings
            ]
            for sides in ([("out", "in")], [("in", "in"), ("out", "out"), ("in", "out")])
        ]
        # Each connection a reading finds, by the line it is on.
        found: dict[int, cst.Call] = {}
        connects = self._connects(fn)
        last = fn.body.body[-1] if fn.body.body else None
        unread = self._unread_names(fn)

        def is_meant(called: Called, sources: list[str], targets: list[str]) -> bool:
            ends = _connect_ends(called.call) if connects(called.written) else None
            if ends is None:
                return False
            left, right = ends[0].value, ends[1].value
            return any(_same_endpoint(left, text) for text in sources) and any(
                _same_endpoint(right, text) for text in targets
            )

        class _RemoveEdge(_WorkflowBodyTransformer):
            def __init__(
                self,
                fn_node: cst.FunctionDef,
                texts: tuple[list[str], list[str]],
                lines: set[int],
            ) -> None:
                super().__init__(fn_node)
                self._lines = lines
                self._in_target_fn = True
                self.removed = False
                self._sources, self._targets = texts

            def leave_SimpleStatementLine(
                self,
                original_node: cst.SimpleStatementLine,
                updated_node: cst.SimpleStatementLine,
            ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
                if not self._in_target_fn or self.removed or id(original_node) not in self._lines:
                    return updated_node
                calls = list(calls_in(original_node))
                for called in calls:
                    if is_meant(called, self._sources, self._targets):
                        self.removed = True
                        found[id(called.written)] = called.written
                        if [other.written for other in calls].count(called.written) > 1:
                            refuse_one_of_several(called.written)
                        return _without_calls(
                            original_node, [called.written], unread, original_node is last
                        )
                return updated_node

        def refuse_one_of_several(call: cst.Call) -> NoReturn:
            line = self._line_of(call)
            raise RewriteError(
                message=(
                    f"Line {line} makes this connection and others. "
                    "Take it out of that line in the file."
                ),
                diagnostic={"code": "edge_not_alone", "line": line},
            )

        without: cst.FunctionDef | None = None
        used: tuple[list[str], list[str]] = ([], [])
        for own, readings in [(own, one) for own in (of_it, like_it) for one in meant]:
            # The readings of a port with one word say the same: read it once.
            for place, texts in enumerate(readings):
                if texts in readings[:place]:
                    continue
                transformer = _RemoveEdge(fn, texts, own)
                updated = fn.visit(transformer)
                if transformer.removed and isinstance(updated, cst.FunctionDef):
                    without, used = updated, texts
            if without is not None:
                break
        if without is None:
            for sources, targets in (texts for readings in meant for texts in readings):
                by = self._written_by_a_helper(fn, sources, targets)
                if by is not None:
                    line, called = by
                    raise RewriteError(
                        message=(
                            f"{called}(...) at line {line} writes this connection: change it in "
                            "the file, there or in the function it calls"
                        ),
                        diagnostic={"code": "connection_elsewhere", "line": line},
                    )
            for sources, targets in meant[0]:
                by_name = self._joined_by_a_name(fn, sources, targets)
                if by_name is not None:
                    raise by_name
            for end in (from_text, to_text):
                name = plain_end_text(end).partition(".")[0].strip()
                lost = self._call_making(fn, name, drawn=False)[1]
                if lost is not None and name not in locals_of(fn):
                    raise RewriteError(
                        message=(
                            f"'{name}' has no name of its own: the code uses '{lost}' again. "
                            "Take its connection out in the file."
                        ),
                        diagnostic={"code": "edge_not_found", "name": name},
                    )
            raise RewriteError(message="Edge not found", diagnostic={"code": "edge_not_found"})
        if len(found) > 1:
            at = list(dict.fromkeys(str(self._line_of(line)) for line in found.values()))
            lines = f"line{'s' if len(at) > 1 else ''} {' and '.join(at)}"
            raise RewriteError(
                message=(
                    f"{from_text} to {to_text} may be either of two connections ({lines}): "
                    "delete the one you mean in the file"
                ),
                diagnostic={"code": "ambiguous_port", "source": from_text, "target": to_text},
            )
        gone = next(iter(found.values()))
        gone_at = self._line_of(gone)
        loops = next(
            place.loops
            for place in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            if isinstance(place.stmt, cst.SimpleStatementLine)
            and any(called.written is gone for called in calls_in(place.stmt))
        )
        for one in copies:
            if one is None or one.single:
                continue
            if any(loop is own for loop in loops for made in one.made for own in made.at.loops):
                self._warn_of_more(
                    f"Line {gone_at} made this connection on every turn of the loop, so all of "
                    "them are gone.",
                    gone_at,
                )
                break
            if one.last is not None and one.name != one.last:
                raise RewriteError(
                    message=_last_of_its_loop(
                        one,
                        f"is connected here (line {gone_at}). Draw the workflow again, then try "
                        "again.",
                    ),
                    diagnostic={"code": "edge_not_found", "name": one.name, "line": gone_at},
                )
        other = next(
            (
                called.written
                for place in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
                if place.holders and id(place.stmt) in of_it | like_it
                for called in calls_in(place.stmt)
                if called.written is not gone and is_meant(called, *used)
            ),
            None,
        )
        if other is not None:
            at_line = self._line_of(other)
            self.warnings.append(
                {
                    "code": "connection_still_there",
                    "message": (
                        f"The connection of line {gone_at} is gone. Line {at_line} makes the same "
                        "one, and it stays."
                    ),
                    "line": at_line,
                }
            )
        self._replace_node(fn, without)

    def delete_port(
        self, *, workflow: str | None = None, direction: str, portName: str, usedIn: Any = None
    ) -> None:
        if direction not in ("input", "output"):
            raise RewriteError(message=f"Invalid port direction: {direction}")
        fn, body = self._get_workflow_body(workflow)
        # Refused while a workflow using this one -- of this file, or one the
        # IDE names (`usedIn`) -- still names it. A workflow may have an input
        # and an output of the name: a user's connection into its instance is
        # the input's, one out of it the output's.
        uses = self._workflow_port_uses(fn, usedIn)
        end = None
        if self._workflow_port_sides(fn, portName) == {"in", "out"}:
            end = 1 if direction == "input" else 0
        self._refuse_port_in_use(uses, portName, end, entityType=fn.name.value)
        if self.delete_workflow_port_by_decorator(fn, direction, portName):
            return
        # The older form: `<workflow>.outputs = {...}` assigned beside it.
        ports_attr = "inputs" if direction == "input" else "outputs"

        class _RemovePort(cst.CSTTransformer):
            def __init__(self) -> None:
                self.removed = False

            def leave_SimpleStatementLine(
                self,
                original_node: cst.SimpleStatementLine,
                updated_node: cst.SimpleStatementLine,
            ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
                for stmt in updated_node.body:
                    if not isinstance(stmt, cst.Assign):
                        continue
                    if len(stmt.targets) != 1:
                        continue
                    target = stmt.targets[0].target
                    if not isinstance(target, cst.Attribute):
                        continue
                    if not isinstance(target.value, cst.Name):
                        continue
                    if target.value.value != fn.name.value or target.attr.value != ports_attr:
                        continue
                    if isinstance(stmt.value, cst.Dict):
                        elements = []
                        removed = False
                        for el in stmt.value.elements:
                            if not isinstance(el, cst.DictElement):
                                elements.append(el)
                                continue
                            if isinstance(el.key, cst.SimpleString) and el.key.value.strip('"') == portName:
                                removed = True
                                continue
                            elements.append(el)
                        if removed:
                            self.removed = True
                            if not elements:
                                return cst.RemovalSentinel.REMOVE
                            return updated_node.with_changes(body=[stmt.with_changes(value=stmt.value.with_changes(elements=elements))])
                return updated_node

        transformer = _RemovePort()
        updated = self.module.visit(transformer)
        if not transformer.removed:
            raise RewriteError(
                message=f"Port not found: {portName}",
                diagnostic={"code": "port_not_found", "workflow": fn.name.value, "port": portName},
            )
        self._set_module(updated)

    def update_node_parameter(
        self,
        *,
        workflow: str | None = None,
        entity: str,
        parameterName: str,
        newValue: str,
        nodeId: str | None = None,
        nodeScope: str | None = None,
        nodeSource: Mapping[str, Any] | None = None,
    ) -> None:
        """Set keyword `parameterName` of the call that makes instance
        `entity` of the workflow: `Cls(...)`, or the factory call of a
        workflow a factory makes (`flow = factory(...)()`). The first such
        call of the name, or the one `_node_meant` finds."""
        if not str(parameterName).isidentifier() or keyword.iskeyword(str(parameterName)):
            raise RewriteError(
                message=f"invalid parameter name: {parameterName}",
                diagnostic={"code": "invalid_parameter_name"},
            )
        value = _parse_user_expression(newValue, f"the value of {entity}.{parameterName}")
        fn, body = self._get_workflow_body(workflow)
        meant = self._node_meant(fn, entity, nodeId, nodeScope, nodeSource)
        self._refuse_no_node(fn, meant.name if meant is not None else entity, workflow)
        made = self._instance_assign(fn, entity)
        if meant is not None:
            made = meant.small if isinstance(meant.small, cst.Assign) else None
        if made is not None:
            value = _rebased(value, self._indent_of(made))
        self._refuse_unbound(
            value, fn, f"the value of {entity}.{parameterName}", self._line_of(made) if made is not None else None
        )
        if made is not None and isinstance(made.value, cst.Call):
            maker = made.value
            if isinstance(maker.func, cst.Call) and not maker.args:
                maker = maker.func  # `factory(...)()`: the factory's parameters.
            if isinstance(maker.func, cst.Name):
                self._refuse_variadic(maker.func.value, str(parameterName), entity)
        positional = self._refuse_unwritable_argument(made, entity, parameterName)

        class _UpdateParam(_WorkflowBodyTransformer):
            def __init__(self) -> None:
                super().__init__(fn)
                self.updated: tuple[cst.Assign, cst.Assign] | None = None

            def _set(self, call: cst.Call) -> cst.Call:
                args = list(call.args)
                at = next(
                    (idx for idx, arg in enumerate(args) if arg.keyword and arg.keyword.value == parameterName),
                    positional,  # given by position (`make("x")` for `make(mode)`): set there
                )
                if at is not None:
                    if _same_tokens(cst.Module(body=[]).code_for_node(args[at].value), str(newValue)):
                        # What it is already, but for whitespace or its own
                        # parentheses: left as it is, every byte.
                        return call
                    args[at] = args[at].with_changes(value=value)
                    return call.with_changes(args=args)
                args = _with_inserted(args, len(args), _keyword_arg(parameterName, value), call.whitespace_before_args)
                return call.with_changes(args=args)

            def leave_Assign(self, original_node: cst.Assign, updated_node: cst.Assign) -> cst.Assign:
                if self.updated or len(updated_node.targets) != 1:
                    return updated_node
                target = updated_node.targets[0].target
                call = updated_node.value
                named = meant.name if meant is not None else entity
                if not isinstance(target, cst.Name) or target.value != named:
                    return updated_node
                if not isinstance(call, cst.Call):
                    return updated_node
                if meant is not None and original_node is not meant.small:
                    return updated_node
                if isinstance(call.func, cst.Call) and not call.args:
                    # `factory(...)()`: the parameters are the factory's.
                    call = call.with_changes(func=self._set(call.func))
                else:
                    call = self._set(call)
                changed = updated_node.with_changes(value=call)
                self.updated = (original_node, changed)
                return changed

        transformer = _UpdateParam()
        fn.visit(transformer)
        if transformer.updated is None:
            if meant is not None or self._body_assigns(fn, entity):
                # `x = A() if dry else B()`: no one call is the node's.
                raise RewriteError(
                    message=(
                        f"'{entity}' is not made by one call this edit can change: "
                        f"give '{parameterName}' where its source makes it"
                    ),
                    diagnostic={"code": "arguments_elsewhere", "entity": entity, "parameter": parameterName},
                )
            raise RewriteError(
                message=(
                    f"'{entity}' is not a name workflow '{fn.name.value}' assigns: a node made in a loop, "
                    "or under another name, is edited in its source"
                ),
                diagnostic={"code": "node_not_found", "name": entity},
            )
        self._replace_node(*transformer.updated)
        was, now = transformer.updated
        if meant is not None and meant.copies and was.value is not now.value:
            self._warn_of_more(
                f"Line {meant.line} makes every copy of this node, so all of them changed.",
                meant.line,
            )

    @_checks_agent_arguments
    def update_definition_annotation(
        self,
        *,
        entityType: str,
        annotationName: str,
        annotationText: str,
    ) -> None:
        parsed_decorator = _parse_user_expression(str(annotationText).strip().lstrip('@'), f"the annotation @{annotationName}")
        if isinstance(parsed_decorator, cst.Call):
            normalized_args: list[cst.Arg] = []
            for arg in parsed_decorator.args:
                normalized_args.append(arg.with_changes(value=_json_names_to_python(arg.value)))
            parsed_decorator = parsed_decorator.with_changes(args=normalized_args)

        class _UpdateAnnot(cst.CSTTransformer):
            def __init__(self) -> None:
                self.updated = False

            def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
                if self.updated or original_node.name.value != entityType:
                    return updated_node
                decorators = list(updated_node.decorators)
                new_decorator = cst.Decorator(decorator=parsed_decorator)
                replaced = False
                for idx, dec in enumerate(decorators):
                    name = None
                    if isinstance(dec.decorator, cst.Name):
                        name = dec.decorator.value
                    elif isinstance(dec.decorator, cst.Call) and isinstance(dec.decorator.func, cst.Name):
                        name = dec.decorator.func.value
                    if name == annotationName:
                        decorators[idx] = new_decorator
                        replaced = True
                        break
                if not replaced:
                    decorators.insert(0, new_decorator)
                self.updated = True
                return updated_node.with_changes(decorators=decorators)

        transformer = _UpdateAnnot()
        updated = self.module.visit(transformer)
        if not transformer.updated:
            raise RewriteError(message=f"Definition not found for annotation update: {entityType}")
        wfpy_agent = (
            _annotation_leaf(annotationName) == "agent"
            and self._wfpy_decorator_keywords(parsed_decorator) is not None
        )
        if wfpy_agent:
            # The class is checked as the decorator checks it after the op
            # (`_checks_agent_arguments`); a number JSON cannot carry is
            # refused here.
            self._refuse_uncarried_options(updated, entityType)
        self._set_module(updated)
        self._ensure_wfpy_decorator_import(parsed_decorator)

    @_checks_agent_arguments
    def merge_definition_annotation_args(
        self,
        *,
        entityType: str,
        annotationName: str,
        argUpdates: dict[str, str],
        argRemovals: list[str] | None = None,
    ) -> None:
        """Merge *argUpdates* into an existing decorator, preserving unlisted args.

        ``argUpdates`` maps keyword-argument names to Python expression strings.
        Args already present in the decorator are replaced; new args are appended.
        Args **not** in *argUpdates* are left untouched, so complex parameters the
        UI does not manage (e.g. ``outputValidators``) survive editing.
        ``argRemovals`` names args to take out of the decorator: a list of
        names. A name that is also in *argUpdates* is updated, not removed.

        The decorator is the one of that name on the class or the function
        named *entityType*, written ``@agent`` or ``@wfpy.agent``;
        *annotationName* is given either way, and what is written keeps the
        form the file uses. A method is not found: *entityType* names no
        class, and two classes may each have a method of that name.

        A name in *argUpdates* is one a keyword argument can have
        (``invalid_argument_name`` otherwise). Where the decorator is one of
        wfpy's as the file writes it, the name is also one the decorator
        takes, in any spelling (``unknown_argument`` otherwise): the export's
        ``inheritStdio`` is ``@tool``'s ``inherit_stdio``. A new arg given in
        a spelling the decorator does not take is written in the one it
        takes, and so is an arg that the file spells that way, when it is
        given a value. A name in *argRemovals* is not checked: taking out an
        arg the decorator refuses repairs the file.

        A name is matched to the decorator's args whatever its spelling:
        ``useSkill`` is ``use_skill``, and on ``@agent`` ``reasoningEffort`` is
        ``variant``, as the decorator reads them. A replaced arg keeps the
        file's first spelling and place, and another spelling of it later in
        the call is removed; an arg neither updated nor removed is left as
        written, every spelling of it. Appended args take the call's own
        layout: one per line, indented as the others, when the call is written
        that way; a comment stays with the arg it is written on or above.
        """

        # The decorator as the file writes it says whether it is wfpy's, and
        # so which names it takes. One that is not found is answered below.
        leaf = _annotation_leaf(annotationName)
        finder = _FindDecorator(entityType, leaf)
        self.module.visit(finder)
        taken = self._wfpy_decorator_keywords(finder.found.decorator) if finder.found is not None else None
        # wfpy's own @agent, whose options and transport are checked here.
        wfpy_agent = leaf == "agent" and taken is not None
        # A name given in a spelling the decorator does not take, to the one it takes.
        spelled: dict[str, str] = {}

        # Parse each update value as a CST expression
        parsed_updates: dict[str, cst.BaseExpression] = {}
        options_value: Any = None
        for name, expr_str in argUpdates.items():
            if not str(name).isidentifier() or keyword.iskeyword(str(name)):
                # `class=1` does not parse, whatever the decorator takes.
                raise RewriteError(
                    message=f"@{annotationName}: an argument cannot be named {str(name)!r}"
                    + (" (a Python keyword)" if keyword.iskeyword(str(name)) else ""),
                    diagnostic={"code": "invalid_argument_name", "annotation": annotationName, "argument": str(name)},
                )
            if taken is not None and str(name) not in taken:
                # The same argument in the spelling the decorator takes: the
                # export names `@tool`'s `inherit_stdio` `inheritStdio`.
                key = _decorator_arg_key(annotationName, str(name))
                other = next((p for p in taken if _decorator_arg_key(annotationName, p) == key), None)
                if other is None:
                    # The file would fail as it is imported (TypeError). A name
                    # to remove is not checked: taking it out is the repair.
                    raise RewriteError(
                        message=f"@{annotationName}: wfpy's {leaf}() takes no argument {str(name)!r}",
                        diagnostic={"code": "unknown_argument", "annotation": annotationName, "argument": str(name)},
                    )
                spelled[str(name)] = other
            what = f"the value of {name} on @{annotationName}"
            if wfpy_agent and _decorator_arg_key(annotationName, str(name)) == "options":
                # JSON, read as JSON and written as Python (`_options_from_edit`).
                options_value = _options_from_edit(expr_str, entityType, self.file_path)
                parsed = cst.parse_expression(python_literal(options_value))
            else:
                parsed = _json_names_to_python(
                    _parse_user_expression(expr_str, what, argument=str(name))
                )
            parsed_updates[name] = parsed

        # The same arg under any of its spellings: an update or removal names it once.
        updates_by_key: dict[str, tuple[str, cst.BaseExpression]] = {}
        for k, v in parsed_updates.items():
            key = _decorator_arg_key(annotationName, k)
            if key in updates_by_key:
                raise RewriteError(
                    message=f"@{annotationName}: '{updates_by_key[key][0]}' and '{k}' are the same argument; give one value"
                )
            updates_by_key[key] = (k, v)
        if isinstance(argRemovals, str) or not all(isinstance(k, str) for k in argRemovals or []):
            # A bare string would be read letter by letter, and take out `m` and `o` for "mode".
            raise RewriteError(
                message=f"@{annotationName}: argRemovals is a list of argument names, not {argRemovals!r}"
            )
        removal_keys = {_decorator_arg_key(annotationName, k) for k in (argRemovals or [])} - set(updates_by_key)
        if wfpy_agent and "options" in updates_by_key and finder.found is not None:
            written_as, _value = updates_by_key["options"]
            updates_by_key["options"] = (
                written_as,
                self._options_in_place(entityType, finder.found.decorator, options_value),
            )
        if leaf == "agent" and "mcp_server_configs" in updates_by_key:
            # The export's mcpServerConfigs is a copy for display (env named, not
            # given): the servers are written in mcpServers, where the file's are kept.
            raise RewriteError(
                message=("@agent: mcpServerConfigs is not written back; "
                         "write the servers in mcpServers")
            )

        class _MergeArgs(_DefinitionTransformer):
            def __init__(self) -> None:
                self.updated = False
                # The decorator found, as the file has it.
                self.written: cst.BaseExpression | None = None

            def leave_definition(
                self, original_node: _Definition, updated_node: _Definition
            ) -> _Definition:
                if self.updated or original_node.name.value != entityType:
                    return updated_node
                decorators = list(updated_node.decorators)
                for idx, dec in enumerate(decorators):
                    if _decorator_name(dec) != _annotation_leaf(annotationName):
                        continue
                    self.written = dec.decorator

                    call = dec.decorator
                    if not isinstance(call, cst.Call) and not parsed_updates:
                        # A bare decorator has nothing to remove: no edit.
                        self.updated = True
                        break
                    if not isinstance(call, cst.Call):
                        # A bare `@agent` is given its first args as `@agent()` is.
                        # The decorator itself stays, with the comment on its line
                        # and the comment lines above it.
                        call = cst.Call(func=call)

                    # Merge into existing Call args
                    existing_args = list(call.args)
                    updates = updates_by_key
                    removals = removal_keys
                    if leaf == "agent" and "mcp_servers" in updates_by_key:
                        written, value = updates_by_key["mcp_servers"]
                        kept_value, drop_configs = _keep_configured_mcp_servers(
                            value, existing_args)
                        updates = {**updates_by_key, "mcp_servers": (written, kept_value)}
                        if drop_configs:
                            removals = removal_keys | {"mcp_server_configs"}
                    seen_keys: set[str] = set()
                    merged: list[tuple[cst.Arg, int | None]] = []
                    for index, arg in enumerate(existing_args):
                        key = _decorator_arg_key(annotationName, arg.keyword.value) if arg.keyword else None
                        if key is not None and key in removals:
                            continue
                        if key is not None and key in updates:
                            if key in seen_keys:
                                continue  # a second spelling of the arg just replaced
                            seen_keys.add(key)
                            given, value = updates[key]
                            if taken is not None and arg.keyword is not None and arg.keyword.value not in taken:
                                # The file spells it as the decorator does not: it is
                                # written in the decorator's spelling, with its value.
                                arg = arg.with_changes(keyword=cst.Name(spelled.get(given, given)))
                            merged.append((arg.with_changes(value=value), index))
                        else:
                            merged.append((arg, index))

                    # Append new args not in original
                    for key, (k, v) in updates.items():
                        if key not in seen_keys:
                            merged.append((cst.Arg(
                                keyword=cst.Name(spelled.get(k, k)),
                                value=v,
                                equal=cst.AssignEqual(
                                    whitespace_before=cst.SimpleWhitespace(""),
                                    whitespace_after=cst.SimpleWhitespace(""),
                                ),
                            ), None))

                    # Every arg removed leaves `@name()`: a bare `@agent` would be
                    # given the class as its first argument.
                    final_args, before_args = _lay_out_call_args(call, existing_args, merged)
                    new_call = call.with_changes(args=final_args, whitespace_before_args=before_args)
                    decorators[idx] = dec.with_changes(decorator=new_call)
                    self.updated = True
                    break

                return updated_node.with_changes(decorators=decorators)

        transformer = _MergeArgs()
        updated = self.module.visit(transformer)
        if not transformer.updated:
            raise RewriteError(message=f"Definition not found for annotation merge: {entityType}")
        self._set_module(updated)
        if transformer.written is not None:
            # As the file writes it: `@agent` needs the name bound, `@wfpy.agent` does not.
            self._ensure_wfpy_decorator_import(transformer.written)

    def _options_in_place(
        self, entity: str, decorator: cst.BaseExpression, value: Any
    ) -> cst.BaseExpression:
        """``@agent``'s ``options`` as an edit gives them (*value*), written
        where the file has them. A dict display of JSON values is merged
        (`_merged_dict_display`): what the edit did not change stays as
        written, comments and all. Options the file computes (``OPTS``,
        ``dict(...)``, ``{**BASE, ...}``, a value computed at import) are
        refused, not overwritten with what they came to on this machine, and
        so are new options beside a ``**`` spread, which may give them."""
        from wfpy._agent_source import NotJson, json_value

        written = python_literal(value)
        call = decorator if isinstance(decorator, cst.Call) else None
        args = list(call.args) if call is not None else []
        existing: cst.Arg | None = None
        for arg in args:
            keyword_name = arg.keyword.value if arg.keyword is not None else None
            if keyword_name is not None and _decorator_arg_key("agent", keyword_name) == "options":
                existing = arg
                break
        diagnostic = {"code": "computed_options", "argument": "options", "file": self.file_path}
        if existing is None:
            spread = next((a for a in args if a.star), None)
            if spread is not None:
                shown = cst.Module(body=[]).code_for_node(spread.value)
                raise RewriteError(
                    message=(
                        f"@agent on {entity}: the decorator takes {spread.star}{shown}, "
                        "which may give options; edit them in the file"
                    ),
                    diagnostic=diagnostic,
                )
            return cst.parse_expression(written)
        text, tree = _ast_of(
            existing.value, {"entity": entity, "argument": "options", "file": self.file_path}
        )
        try:
            old = json_value(tree, "options")
        except NotJson as exc:
            # The text as written when it is short (`OPTS`, `dict(steps=4)`);
            # a display of many lines is named by the place in it instead.
            said = (
                f"the file writes options as {text}: {exc}"
                if "\n" not in text and len(text) <= 80
                else f"in the file, {exc}"
            )
            raise RewriteError(
                message=f"@agent on {entity}: {said}; edit them in the file",
                diagnostic=diagnostic,
            ) from None
        if isinstance(existing.value, cst.Dict) and isinstance(old, dict):
            if isinstance(value, dict):
                return _merged_dict_display(existing.value, old, value)
        return cst.parse_expression(written)

    def _refuse_uncarried_options(self, module: cst.Module, entity: str) -> None:
        """A whole ``@agent`` given (*update_definition_annotation*) whose
        options hold a number JSON cannot carry (``NaN``, ``1e400``) is
        refused: the name ``NaN`` is no value of Python's, and an editor
        that reads the options back as JSON cannot read the number."""
        from wfpy._agent_source import read_decorator

        finder = _FindDecorator(entity, "agent")
        module.visit(finder)
        if finder.found is None:
            return
        text, tree = _ast_of(finder.found.decorator)
        why = read_decorator(text, tree).why.get("options")
        if why is not None and why.uncarried:
            raise RewriteError(
                message=f"@agent on {entity}: {why}; options is a JSON object",
                diagnostic={
                    "code": "invalid_options",
                    "argument": "options",
                    "file": self.file_path,
                },
            )

    def _check_agent_edits(self, before: cst.Module, arguments: bool) -> None:
        """Check each wfpy ``@agent`` class an edit changed (*before* is the
        file as the edit found it) as wfpy's decorator checks it when the
        class is made (`_agent_source.check_agent_class`), whatever the edit
        changed of it: a field, the options, a port, a parameter.
        *arguments*: the op writes the decorator's arguments
        (`_checks_agent_arguments`).

        - The decorator refuses the class as the edit leaves it, and took it
          before the edit: an op that writes the decorator's arguments is
          refused with the decorator's own message (``invalid_agent``); the
          value at fault is the one it was given. Another op is written, and
          its reply says that the edit leaves a class the decorator refuses
          (``agent_broken_by_edit``): a port deleted that the prompt names
          is repaired by the next op.
        - It refuses the class, and refused it before, or did not take it
          as far as the check can say (a class the check did not read, one
          with no ``@agent`` of wfpy's, a new one): the edit is written, and
          the reply carries the decorator's message as a warning, in words
          that say what the class was (``agent_refused``): an editor repairs
          a class one field at a time.
        - The source does not say what the decorator would be given (an
          argument written as a name, a base it cannot make, a type that
          is not read): the edit is written, with a warning that says why it is not
          checked (``unchecked_agent``). The decorator decides when the file
          is imported, as it did before any check. One field the check does
          not read leaves the whole class unchecked: the check runs the
          decorator, which takes every field at once.

        A class is changed when its statement reads otherwise; comments and
        layout are not a change. The definitions of one name are matched in
        the order they are written, so each is checked against its own. A
        class of the same file that derives from a changed one, at any
        depth, by its name, a top-level alias of it or its `Ports`
        (`_agent_source.related_names`), is checked with it: a port renamed
        in a base breaks a subclass's decorator that names it. The check
        makes such a class with its bases where they are classes of the file
        it can make (`_agent_source._made_base`), says not checked one whose
        base it cannot make, and says nothing more of one whose base the
        decorator refuses: the import stops at the base, whose own verdict
        says so. A subclass in another file is not seen.

        The check reads the whole file twice and makes each changed class
        with wfpy's decorator: an op takes a fifth to two fifths longer than
        without it (a merge on a file of 300 ``@agent`` classes, 1.8 s
        without, 2.2 s with it)."""
        from wfpy._agent_source import check_agent_class, class_mentions, related_names

        if before is self.module:
            return
        after_text = self.module.code
        before_text = before.code
        not_read: str | None = None
        try:
            before_tree: ast.Module | None = _ast_parse(before_text)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            before_tree = None
            not_read = f"{type(exc).__name__}: {exc}"
        try:
            after_tree = _ast_parse(after_text)
        except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
            said = f"{type(exc).__name__}: {exc}"
            if before_tree is not None:
                # libcst writes what this Python does not read: a syntax of a
                # later Python, an integer of more digits than it converts.
                # Not the decorator's verdict: the file would not be read.
                raise RewriteError(
                    message=(
                        f"the edit writes what this Python ({sys.version_info.major}."
                        f"{sys.version_info.minor}) does not read: {said}"
                    ),
                    diagnostic={"code": "unreadable_edit", "file": self.file_path},
                ) from None
            self.warnings.append(
                {
                    "code": "unchecked_agent",
                    "message": (
                        "the @agent classes of the edited file are not checked: this Python does "
                        f"not read it ({said})"
                    ),
                }
            )
            return
        earlier = _classes_by_name(before_tree) if before_tree is not None else {}
        later = _classes_by_name(after_tree)
        changed = {
            (name, position)
            for name, nodes in later.items()
            for position, node in enumerate(nodes)
            if position >= len(earlier.get(name, []))
            or ast.dump(earlier[name][position]) != ast.dump(node)
        }
        # A class whose statement reads the same is checked too when it may
        # derive from a class the edit changed: by a base of its own, an
        # alias of one (`Base = Gen`), or its `Ports` (`class Ports(Gen.Ports)`).
        # What it inherits changed (a port renamed that its own decorator
        # names). One the check cannot make is said not checked.
        family = related_names(after_tree, {name for name, _position in changed} - {"Ports"})
        changed |= {
            (name, position)
            for name, nodes in later.items()
            for position, node in enumerate(nodes)
            if name != "Ports" and class_mentions(node) & family
        }
        # In the order the classes are written, which an import meets them in.
        in_order = sorted(
            (
                (node.lineno, node.col_offset, name, position, node)
                for name, nodes in later.items()
                for position, node in enumerate(nodes)
            ),
            key=lambda found: (found[0], found[1]),
        )
        for _line, _column, name, position, node in in_order:
            previous_nodes = earlier.get(name, [])
            previous = previous_nodes[position] if position < len(previous_nodes) else None
            if (name, position) not in changed:
                continue
            verdict = check_agent_class(after_text, after_tree, node, self.file_path)
            if verdict is None:
                continue
            if verdict.unchecked is not None:
                if verdict.unmade:
                    # A base the decorator refuses: the import stops
                    # there, which that base's own verdict says.
                    continue
                self.warnings.append(
                    {
                        "code": "unchecked_agent",
                        "entity": name,
                        "message": (
                            f"@agent on {verdict.unchecked}; the decorator checks the class "
                            "when the file is imported"
                        ),
                    }
                )
                continue
            if verdict.refusal is None:
                continue
            # What a person reads is the decorator's words, never the name of
            # a Python class, which is the warning's `exception`. A rule of a
            # node names its class and its line itself: its sentence is the
            # whole message.
            said = verdict.refusal
            whole = verdict.exception == "NodeRuleBroken"
            was = (
                check_agent_class(before_text, before_tree, previous, self.file_path)
                if previous is not None and before_tree is not None
                else None
            )
            if was is not None and was.refusal is None and was.unchecked is None:
                if arguments:
                    raise RewriteError(
                        message=verdict.refusal,
                        diagnostic={
                            "code": "invalid_agent",
                            "entity": name,
                            "exception": verdict.exception,
                            "file": self.file_path,
                            **verdict.place,
                        },
                    )
                self.warnings.append(
                    {
                        "code": "agent_broken_by_edit",
                        "entity": name,
                        "exception": verdict.exception,
                        "message": said
                        if whole
                        else (
                            f"the decorator took {name} before this edit and refuses it as "
                            f"the edit leaves it: {said}"
                        ),
                    }
                )
                continue
            if was is not None and was.refusal is not None:
                words = f"the decorator refuses {name} as it was and as it is"
            elif was is not None:
                words = (
                    f"the decorator refuses {name} as the edit leaves it; as it was, the check "
                    f"did not read it (@agent on {was.unchecked})"
                )
            elif before_tree is None:
                words = (
                    f"the decorator refuses {name} as the edit leaves it; as it was, this "
                    f"Python did not read the file ({not_read})"
                )
            elif previous is None:
                words = f"the decorator refuses {name}, a class the edit writes"
            else:
                words = (
                    f"the decorator refuses {name} as the edit leaves it; as it was, it had "
                    "no @agent of wfpy's"
                )
            self.warnings.append(
                {
                    "code": "agent_refused",
                    "entity": name,
                    "exception": verdict.exception,
                    "message": said if whole else f"{words}: {said}",
                }
            )

    def _ensure_wfpy_decorator_import(self, decorator: cst.BaseExpression) -> None:
        """A decorator the edit wrote that is one of wfpy's (`@tool`,
        `@viewer`, ...) and that this file does not bind yet is imported from
        wfpy, as a created class's decorator is."""
        target = decorator.func if isinstance(decorator, cst.Call) else decorator
        if not isinstance(target, cst.Name):
            return  # `@wfpy.tool(...)` needs no name of its own
        import wfpy

        name = target.value
        if name in getattr(wfpy, "__all__", ()) and not self._binds(name):
            self._set_module(self._ensure_import(self.module, "wfpy", [name]))

    def _wfpy_decorator_keywords(self, decorator: cst.BaseExpression) -> tuple[str, ...] | None:
        """The names `decorator` takes by keyword, in the order of its
        signature, when it is one of wfpy's as this file writes it:

        - `@agent`, where the top level imports `agent` from wfpy, or binds
          it not at all (an edit then imports it from wfpy, see
          `_ensure_wfpy_decorator_import`);
        - `@wfpy.agent` or `@wf.agent`, where the top level binds that first
          name by `import wfpy` (`import wfpy as wf`) and by nothing else.

        None where any name may be given: a decorator this file defines or
        takes from elsewhere, which may take what wfpy's does not, and one
        that takes `**kwargs`."""
        import inspect

        import wfpy

        target = decorator.func if isinstance(decorator, cst.Call) else decorator
        if isinstance(target, cst.Name):
            name, module_name = target.value, None
        elif isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name):
            name, module_name = target.attr.value, target.value.value
        else:
            return None
        if name not in getattr(wfpy, "__all__", ()):
            return None
        bound_name = name if module_name is None else module_name
        bindings = [
            bound for stmt in self.module.body if (bound := _block_bindings([stmt]).get(bound_name)) is not None
        ]
        if module_name is None:
            if not all(kind == "import" and _imports_from_wfpy(stmt, name) for kind, stmt in bindings):
                return None
        elif not bindings or not all(kind == "import" and _imports_wfpy_as(stmt, module_name) for kind, stmt in bindings):
            return None
        for star in self._star_imports():
            from_wfpy = not star.relative and star.module is not None and _dotted_name(star.module) == "wfpy"
            if not from_wfpy and self._star_binds(star, bound_name):
                return None
        try:
            parameters = list(inspect.signature(getattr(wfpy, name)).parameters.values())
        except (TypeError, ValueError):
            return None
        if any(parameter.kind is parameter.VAR_KEYWORD for parameter in parameters):
            return None
        return tuple(
            parameter.name
            for parameter in parameters
            if parameter.kind in (parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY)
        )

    @_checks_agents
    def remove_definition_annotation(
        self,
        *,
        entityType: str,
        annotationName: str,
    ) -> None:
        class _RemoveAnnot(_DefinitionTransformer):
            def __init__(self) -> None:
                self.updated = False

            def leave_definition(
                self, original_node: _Definition, updated_node: _Definition
            ) -> _Definition:
                if self.updated or original_node.name.value != entityType:
                    return updated_node
                decorators = list(updated_node.decorators)
                new_decorators: list[cst.Decorator] = []
                removed = False
                for dec in decorators:
                    # By its name, as the merge finds it: `@agent` or `@wfpy.agent`.
                    name = _decorator_name(dec)
                    if name == _annotation_leaf(annotationName) and not removed:
                        removed = True
                        continue
                    new_decorators.append(dec)
                if removed:
                    self.updated = True
                    return updated_node.with_changes(decorators=new_decorators)
                return updated_node

        transformer = _RemoveAnnot()
        updated = self.module.visit(transformer)
        if not transformer.updated:
            raise RewriteError(message=f"Annotation not found for removal: {entityType}.{annotationName}")
        self._set_module(updated)

    @staticmethod
    def _parse_parameter_text(text: str) -> cst.Param:
        """`name: type = default` (each part but the name optional) as a parameter."""
        source = str(text).strip()
        try:
            fn = cst.parse_statement(f"def _f({source}):\n    pass\n")
        except cst.ParserSyntaxError:
            fn = None
        params = fn.params if isinstance(fn, cst.FunctionDef) else None
        if (
            params is None
            or len(params.params) != 1
            or params.posonly_params
            or params.kwonly_params
            or isinstance(params.star_arg, cst.Param)
            or params.star_kwarg is not None
        ):
            raise RewriteError(
                message=f"the parameter is not written as `name: type = default`: {source!r}",
                diagnostic={"code": "invalid_expression", "expression": source},
            )
        param = params.params[0]
        if keyword.iskeyword(param.name.value):
            raise RewriteError(message=f"invalid parameter name: {param.name.value}", diagnostic={"code": "invalid_parameter_name"})
        return param

    @_checks_agents
    def update_definition_parameter(
        self,
        *,
        entityType: str,
        parameterName: str,
        parameterText: str,
    ) -> None:
        """Add or change parameter `parameterName` of `entityType`, as
        `parameterText` (`name: type = default`) says.

        A class task's parameter is an annotated field with no default (one
        with a default is state, `core._classify_fields`): it is written as
        `name: type` in the class body, beside the class's other
        parameters, never as an `__init__`. A function's (a factory's, a
        workflow's) is a parameter of its signature."""
        param = self._parse_parameter_text(parameterText)
        top = {
            stmt.name.value: stmt
            for stmt in self.module.body
            if isinstance(stmt, (cst.FunctionDef, cst.ClassDef))
        }
        target = top.get(entityType)
        if isinstance(target, cst.ClassDef):
            if self._is_task_class(target):
                self._update_class_parameter(target, parameterName, param)
                return
            self._update_init_parameter(target, parameterName, param)
            return
        if isinstance(target, cst.FunctionDef):
            # A parameter of any kind, `*rest` and `**extra` too, is
            # changed where it is; a new one goes where no call of the file
            # binds otherwise (`_signature_edit`).
            edited = self._edited_signature(
                target, entityType, parameterName, param, callees={entityType}, skip_first=False
            )
            self._replace_checked(target, edited)
            return
        raise RewriteError(
            message=f"Definition parameter update failed: {entityType}.{parameterName}",
            diagnostic={"code": "definition_not_found", "entityType": entityType},
        )

    def _call_words(self, call: cst.CSTNode) -> tuple[str, int | None]:
        text = " ".join(self.module.code_for_node(call).split())
        return (text if len(text) <= 120 else text[:117] + "..."), self._line_of(call)

    def _edited_signature(
        self,
        fn: cst.FunctionDef,
        owner: str,
        parameter_name: str,
        param: cst.Param,
        *,
        callees: set[str],
        skip_first: bool,
        super_calls_in: list[cst.ClassDef] | None = None,
        cls_calls_in: list[cst.ClassDef] | None = None,
    ) -> cst.FunctionDef:
        """`fn` with its parameter `parameter_name` changed, or a new one
        added, as `_signature_edit` places it; its body's uses renamed with
        it. Refused where Python would refuse the signature, where a call of
        the file would bind otherwise, and, for an edit that could change a
        caller, where the file uses the callable in a way the edit does not
        read (`_signature_edit.uses_of`: passed as a value, a `partial`, a
        `cls(...)`; code `call_unread`)."""
        from wfpy._signature_edit import (
            SignatureRefusal,
            binding_change,
            call_arguments,
            changes_a_caller,
            edited_parameters,
            renamed_in_body,
            signature_of,
            uses_of,
        )

        try:
            params, renamed = edited_parameters(
                fn.params, parameter_name, param, owner, skip_first=skip_first
            )
            try:
                before = signature_of(fn.params, skip_first=skip_first)
            except ValueError:
                before = None
            after = signature_of(params, skip_first=skip_first)
            uses = uses_of(
                self.module,
                callees,
                super_calls_in=super_calls_in or [],
                cls_calls_in=cls_calls_in or [],
            )
            read: dict[tuple[Any, ...], str | None] = {}
            # Read, and refused at, in the file's order.
            uses.calls.sort(key=lambda use: self._line_of(use[0]) or 0)
            uses.unread.sort(key=lambda use: self._line_of(use[0]) or 0)
            for call, self_first in uses.calls:
                if before is None:
                    break
                arguments = call_arguments(call, self.module)
                if self_first:
                    # `Base.__init__(self, ...)`: its first argument is `self`.
                    if not arguments or arguments[0].kind != "pos":
                        uses.unread.append((call, "a call whose `self` is not read"))
                        continue
                    arguments = arguments[1:]
                # One reading for calls of the same arguments: a spread is read
                # for every length and key it could have, which costs.
                key = tuple(arguments)
                if key not in read:
                    read[key] = binding_change(before, after, renamed, arguments)
                change = read[key]
                if change is None:
                    continue
                text, line = self._call_words(call)
                if change.startswith("it spreads too many"):
                    raise SignatureRefusal(
                        f"{text} at line {line} spreads too many arguments (*, **) for this "
                        f"edit to read which parameter each goes to. Edit {owner}'s parameters "
                        f"by hand there, or write the call's arguments out.",
                        {
                            "code": "call_unread",
                            "entityType": owner,
                            "parameter": param.name.value,
                            "call": text,
                            **({"line": line} if line else {}),
                        },
                    )
                advice = (
                    f" Give '{param.name.value}' a default."
                    if "no longer bind" in change and param.default is None
                    else ""
                )
                raise SignatureRefusal(
                    f"{text} at line {line} would bind otherwise with this edit: {change}. "
                    f"An edit of {owner}'s parameters keeps what each call of the file "
                    f"binds.{advice}",
                    {
                        "code": "call_binding_changed",
                        "entityType": owner,
                        "parameter": param.name.value,
                        "call": text,
                        **({"line": line} if line else {}),
                    },
                )
            if uses.unread and before is not None and changes_a_caller(before, after):
                node, how = uses.unread[0]
                text, line = self._call_words(node)
                raise SignatureRefusal(
                    f"{text} at line {line} uses {owner} in a way this edit cannot read "
                    f"({how}): an edit that could change what a caller binds (a rename, a "
                    f"parameter without a default, one a positional argument could reach) "
                    f"would change what it does without a word. Change that use first, or "
                    f"make an edit that changes no caller: a keyword-only parameter with a "
                    f"default, a default, a type.",
                    {
                        "code": "call_unread",
                        "entityType": owner,
                        "parameter": param.name.value,
                        "call": text,
                        **({"line": line} if line else {}),
                    },
                )
            edited = fn
            if renamed:
                edited = renamed_in_body(
                    self.module, fn, parameter_name, renamed[parameter_name], owner
                )
        except SignatureRefusal as refusal:
            raise RewriteError(
                message=refusal.message, diagnostic={**refusal.diagnostic, "file": self.file_path}
            ) from None
        return edited.with_changes(params=params)

    def _replace_checked(self, target: cst.CSTNode, replacement: cst.CSTNode) -> None:
        """`_replace_node`, refused where the module compiled before and
        would not after: an edit never leaves a file Python cannot read."""
        before = self.module
        self._replace_node(target, replacement)
        try:
            compile(self.module.code, self.file_path, "exec", dont_inherit=True)
        except SyntaxError as error:
            try:
                compile(before.code, self.file_path, "exec", dont_inherit=True)
            except SyntaxError:
                return
            self.module = before
            raise RewriteError(
                message=f"the edit would leave {Path(self.file_path).name} without Python's "
                f"reading: {error.msg} (line {error.lineno})",
                diagnostic={"code": "invalid_signature", "file": self.file_path,
                            **({"line": error.lineno} if error.lineno else {})},
            ) from None

    @staticmethod
    def _is_task_class(cls: cst.ClassDef) -> bool:
        return any(_decorator_name(dec) in TASK_TYPE_KINDS or _decorator_name(dec) == "context" for dec in cls.decorators)

    def _update_class_parameter(self, cls: cst.ClassDef, parameter_name: str, param: cst.Param) -> None:
        name = param.name.value
        if param.default is not None:
            raise RewriteError(
                message=(
                    f"'{name}' of '{cls.name.value}' would have a default, which makes a field of a task "
                    f"state, not a parameter: write `{name}: <type>` and give each node its value"
                ),
                diagnostic={"code": "parameter_has_default", "entityType": cls.name.value, "parameter": name},
            )
        annotation = param.annotation.annotation if param.annotation is not None else cst.Name("Any")
        body: list[cst.BaseStatement] = [stmt for stmt in cls.body.body if isinstance(stmt, cst.BaseStatement)]

        def field_of(stmt: cst.CSTNode) -> cst.AnnAssign | None:
            if isinstance(stmt, cst.SimpleStatementLine) and len(stmt.body) == 1 and isinstance(stmt.body[0], cst.AnnAssign):
                ann = stmt.body[0]
                return ann if isinstance(ann.target, cst.Name) else None
            return None

        parameters = [
            i for i, stmt in enumerate(body)
            if (f := field_of(stmt)) is not None and f.value is None and isinstance(f.target, cst.Name)
            and not f.target.value.startswith("_")
        ]
        # The end comment the class's parameters carry (`# parameter`), if they do.
        comment: cst.TrailingWhitespace | None = None
        for i in parameters:
            stmt = body[i]
            assert isinstance(stmt, cst.SimpleStatementLine)
            if stmt.trailing_whitespace.comment is not None:
                comment = cst.TrailingWhitespace(
                    whitespace=cst.SimpleWhitespace("  "),
                    comment=stmt.trailing_whitespace.comment,
                    newline=cst.Newline(),
                )
                break
        existing = next(
            (i for i, stmt in enumerate(body)
             if (f := field_of(stmt)) is not None and isinstance(f.target, cst.Name) and f.target.value == parameter_name),
            None,
        )
        taken = next(
            (i for i, stmt in enumerate(body)
             if i != existing and (f := field_of(stmt)) is not None
             and isinstance(f.target, cst.Name) and f.target.value == name),
            None,
        )
        if taken is not None:
            raise RewriteError(
                message=(
                    f"'{name}' is a field of {cls.name.value} already: a class has each field once."
                ),
                diagnostic={"code": "duplicate_parameter", "entityType": cls.name.value,
                            "parameter": name, "file": self.file_path},
            )
        # A node of the class is made by its fields' names (`T(k=1)`): a
        # rename is refused where one of the file gives the old name, and a
        # new parameter, which has no default, is said for each that does
        # not give it.
        from wfpy._signature_edit import uses_of

        uses = uses_of(self.module, {cls.name.value, *self._all_subclasses_of(cls.name.value)})
        nodes = [call for call, self_first in uses.calls if not self_first]
        if existing is not None and name != parameter_name and uses.unread:
            use, how = uses.unread[0]
            text, at_line = self._call_words(use)
            raise RewriteError(
                message=(
                    f"{text} at line {at_line} uses {cls.name.value} in a way this edit cannot "
                    f"read ({how}): renaming '{parameter_name}' would change what it does "
                    f"without a word. Change that use first."
                ),
                diagnostic={"code": "call_unread", "entityType": cls.name.value,
                            "parameter": name, "call": text, "file": self.file_path,
                            **({"line": at_line} if at_line else {})},
            )
        if existing is not None and name != parameter_name:
            for call in nodes:
                if any(
                    arg.keyword is not None and arg.keyword.value == parameter_name
                    for arg in call.args
                ):
                    text, at_line = self._call_words(call)
                    raise RewriteError(
                        message=(
                            f"{text} at line {at_line} gives '{parameter_name}', which the "
                            f"edit names '{name}': the node would not be made. Rename it in the "
                            f"calls too, or "
                            f"add '{name}' and take '{parameter_name}' away after."
                        ),
                        diagnostic={"code": "call_binding_changed", "entityType": cls.name.value,
                                    "parameter": name, "call": text, "file": self.file_path,
                                    **({"line": at_line} if at_line else {})},
                    )
        elif existing is None:
            for call in nodes:
                if any(arg.star == "**" or (arg.keyword is not None and arg.keyword.value == name)
                       for arg in call.args):
                    continue
                text, at_line = self._call_words(call)
                self.warnings.append({
                    "code": "parameter_not_given",
                    "message": (
                        f"{text} at line {at_line} does not give '{name}', a parameter of "
                        f"{cls.name.value} now: the node is not made until it does."
                    ),
                    "entityType": cls.name.value,
                    "parameter": name,
                    "call": text,
                    **({"line": at_line} if at_line else {}),
                })
        if existing is not None and name != parameter_name:
            body = self._renamed_self_attributes(cls, body, parameter_name, name)
        if existing is not None:
            stmt = body[existing]
            assert isinstance(stmt, cst.SimpleStatementLine)
            old = stmt.body[0]
            assert isinstance(old, cst.AnnAssign)
            new_field = old.with_changes(
                target=cst.Name(name), annotation=cst.Annotation(annotation), value=None, equal=cst.MaybeSentinel.DEFAULT,
            )
            body[existing] = stmt.with_changes(body=[new_field])
        else:
            line = cst.SimpleStatementLine(
                [cst.AnnAssign(target=cst.Name(name), annotation=cst.Annotation(annotation), value=None)],
            )
            if comment is not None:
                line = line.with_changes(trailing_whitespace=comment)
            if parameters:
                at = parameters[-1] + 1
            else:
                at = self._first_non_docstring_index(body)
            body.insert(at, line)
            body = self._strip_placeholder_pass(body)
        self._replace_node(cls, cls.with_changes(body=cls.body.with_changes(body=body)))
        if param.annotation is None and "Any" not in self._module_level_names():
            self._set_module(self._ensure_any_import(self.module))

    def _renamed_self_attributes(
        self, cls: cst.ClassDef, body: list[cst.BaseStatement], old: str, new: str
    ) -> list[cst.BaseStatement]:
        """`body` (of `cls`) with each `self.<old>` of its methods named
        `self.<new>`, `self` being each method's first parameter. Refused
        where a method reads `self.<new>` already."""
        renamed: list[cst.BaseStatement] = []
        for stmt in body:
            if not isinstance(stmt, cst.FunctionDef):
                renamed.append(stmt)
                continue
            first = [*stmt.params.posonly_params, *stmt.params.params]
            if not first or any(_decorator_name(dec) == "staticmethod" for dec in stmt.decorators):
                renamed.append(stmt)
                continue
            me = first[0].name.value
            clash: list[cst.Attribute] = []

            class _Rename(cst.CSTTransformer):
                def leave_Attribute(
                    self, original: cst.Attribute, updated: cst.Attribute
                ) -> cst.Attribute:
                    if isinstance(original.value, cst.Name) and original.value.value == me:
                        if original.attr.value == new:
                            clash.append(original)
                        elif original.attr.value == old:
                            return updated.with_changes(attr=cst.Name(new))
                    return updated

            done = stmt.visit(_Rename())
            if clash:
                line = self._line_of(clash[0])
                raise RewriteError(
                    message=(
                        f"{cls.name.value}.{stmt.name.value} reads {me}.{new} already "
                        f"(line {line}): a field of that name would be another value there. "
                        f"Choose another name."
                    ),
                    diagnostic={"code": "parameter_name_taken", "entityType": cls.name.value,
                                "parameter": new, "file": self.file_path,
                                **({"line": line} if line else {})},
                )
            assert isinstance(done, cst.FunctionDef)
            renamed.append(done)
        return renamed

    def _update_init_parameter(self, cls: cst.ClassDef, parameter_name: str, param: cst.Param) -> None:
        """A plain class (no wfpy decorator) takes its parameters in `__init__`,
        edited as a function's signature is (`_edited_signature`), its `self`
        left first: its calls, the calls of each class of the file that takes
        its `__init__` from it, and the `super().__init__(...)` of each that
        writes its own, are read. A class with no `__init__` of its own is
        given one only where nothing else makes its instances
        (`_init_made_elsewhere`)."""
        owner = cls.name.value
        body: list[cst.BaseStatement] = [stmt for stmt in cls.body.body if isinstance(stmt, cst.BaseStatement)]
        init_idx = next(
            (i for i, stmt in enumerate(body) if isinstance(stmt, cst.FunctionDef) and stmt.name.value == "__init__"),
            None,
        )
        if init_idx is None:
            made_elsewhere = self._init_made_elsewhere(cls)
            if made_elsewhere is not None:
                raise RewriteError(
                    message=made_elsewhere,
                    diagnostic={"code": "init_made_elsewhere", "entityType": owner,
                                "parameter": param.name.value, "file": self.file_path},
                )
            # Edited before it is put in the class: the calls are read, and
            # their lines said, in the file as it is.
            init_fn = cst.FunctionDef(
                name=cst.Name("__init__"),
                params=cst.Parameters(params=[cst.Param(name=cst.Name("self"))]),
                body=cst.IndentedBlock(body=[cst.SimpleStatementLine([cst.Pass()])]),
            )
        else:
            found = body[init_idx]
            assert isinstance(found, cst.FunctionDef)
            init_fn = found
        inheriting, own_init = self._subclasses_of(owner)
        edited = self._edited_signature(
            init_fn,
            owner,
            parameter_name,
            param,
            callees={owner, *(sub.name.value for sub in inheriting)},
            skip_first=True,
            super_calls_in=own_init,
            cls_calls_in=[cls, *inheriting],
        )
        if init_idx is None:
            # The calls bound to `object()`'s signature before: none.
            body.append(edited)
            body = self._strip_placeholder_pass(body)
            self._replace_checked(cls, cls.with_changes(body=cls.body.with_changes(body=body)))
        else:
            self._replace_checked(init_fn, edited)

    def _init_made_elsewhere(self, cls: cst.ClassDef) -> str | None:
        """Why an `__init__` written into `cls`, which has none, would not be
        what makes its instances (in words that name what to edit), or None:
        a decorator (a dataclass's, attrs', wfpy's), a base (a class's, a
        `NamedTuple`'s), a metaclass whose `__call__` makes them, a
        `__new__` that takes the arguments."""
        owner = cls.name.value
        for dec in cls.decorators:
            text = self.module.code_for_node(dec.decorator)
            if _decorator_name(dec) == "workflow":
                return (
                    f"{owner} is a workflow written as a class: it takes no parameters (wfpy "
                    f"reads its Ports and connections, not its fields or an __init__). Write it "
                    f"as a function workflow, `def {owner}(...)`, to give it parameters."
                )
            return (
                f"{owner} is made by its decorator @{text}, which writes its __init__: one "
                f"written here would hide it. Change the class's fields, which @{text} reads, "
                f"or write its __init__ in the source by hand."
            )
        bases = [self.module.code_for_node(arg.value) for arg in cls.bases]
        bases = [text for text in bases if text != "object"]
        if bases:
            base = bases[0]
            if base.rsplit(".", 1)[-1] in ("NamedTuple", "TypedDict"):
                return (
                    f"{owner} is a {base.rsplit('.', 1)[-1]}: its fields make its __init__, "
                    f"which one written here would hide. Add or change a field of {owner} "
                    f"(`name: type = default`) instead."
                )
            if self._class_def(base) is not None:
                return (
                    f"{owner} has no __init__ of its own: it takes {base}'s, which an __init__ "
                    f"written here would hide. Edit {base}'s parameters, or write {owner}'s "
                    f"__init__ in the source by hand."
                )
            return (
                f"{owner} has no __init__ of its own: it takes {base}'s, which an __init__ "
                f"written here would hide. Write {owner}'s __init__ in the source by hand."
            )
        for keyword_arg in cls.keywords:
            if keyword_arg.keyword is not None and keyword_arg.keyword.value == "metaclass":
                meta = self.module.code_for_node(keyword_arg.value)
                return (
                    f"{owner}'s instances are made by its metaclass {meta} (its __call__), "
                    f"which an __init__ written here may not be called as. Write {owner}'s "
                    f"__init__ in the source by hand."
                )
        if any(
            isinstance(stmt, cst.FunctionDef) and stmt.name.value == "__new__"
            for stmt in cls.body.body
        ):
            return (
                f"{owner} takes its arguments in __new__: an __init__ written here would be "
                f"given the same arguments and bind them otherwise. Edit {owner}.__new__'s "
                f"parameters by hand, or write an __init__ that takes what __new__ does."
            )
        return None

    def _subclasses_of(self, owner: str) -> tuple[list[cst.ClassDef], list[cst.ClassDef]]:
        """The classes of the file that derive from class `owner` (by its
        name, at any depth): those that take its `__init__` (none of their
        own on the way), and those that write their own over one of them
        or over `owner` itself, whose `super().__init__(...)` calls it."""
        classes: list[cst.ClassDef] = []

        class _Classes(cst.CSTVisitor):
            def visit_ClassDef(self, node: cst.ClassDef) -> None:
                classes.append(node)

        self.module.visit(_Classes())

        def has_init(c: cst.ClassDef) -> bool:
            return any(
                isinstance(stmt, cst.FunctionDef) and stmt.name.value == "__init__"
                for stmt in c.body.body
            )

        inheriting: list[cst.ClassDef] = []
        own: list[cst.ClassDef] = []
        reaching = {owner}
        grew = True
        while grew:
            grew = False
            for c in classes:
                if c in inheriting or c in own or c.name.value == owner:
                    continue
                named = {arg.value.value for arg in c.bases if isinstance(arg.value, cst.Name)}
                if named & reaching:
                    if has_init(c):
                        own.append(c)
                    else:
                        inheriting.append(c)
                        reaching.add(c.name.value)
                        grew = True
        return inheriting, own

    def _all_subclasses_of(self, owner: str) -> list[str]:
        """The names of the classes of the file that derive from `owner`,
        at any remove (a task's fields are each subclass's too)."""
        inheriting, own = self._subclasses_of(owner)
        names = {c.name.value for c in (*inheriting, *own)}
        found = set(names)
        while names:
            more: set[str] = set()
            for name in names:
                sub_inheriting, sub_own = self._subclasses_of(name)
                more |= {c.name.value for c in (*sub_inheriting, *sub_own)} - found
            found |= more
            names = more
        return sorted(found)

    # ── A class's own ports: `class Ports:` of a task ────────────────────

    def _class_def(self, entity: str) -> cst.ClassDef | None:
        """The class `entity` of this file: at the top level, else the first
        of the name at any depth (a factory's)."""
        for stmt in self.module.body:
            if isinstance(stmt, cst.ClassDef) and stmt.name.value == entity:
                return stmt
        found: list[cst.ClassDef] = []

        class _Find(cst.CSTVisitor):
            def visit_ClassDef(self, node: cst.ClassDef) -> None:
                if node.name.value == entity and not found:
                    found.append(node)

        self.module.visit(_Find())
        return found[0] if found else None

    def _require_class(self, entity: str) -> cst.ClassDef:
        cls = self._class_def(entity)
        if cls is None:
            raise RewriteError(
                message=f"no class '{entity}' in {Path(self.file_path).name}",
                diagnostic={"code": "definition_not_found", "entityType": entity, "file": self.file_path},
            )
        return cls

    @staticmethod
    def _ports_class(cls: cst.ClassDef) -> cst.ClassDef | None:
        for stmt in cls.body.body:
            if isinstance(stmt, cst.ClassDef) and stmt.name.value == "Ports":
                return stmt
        return None

    def _class_port_names(self, cls: cst.ClassDef) -> list[str]:
        ports = self._ports_class(cls)
        names: list[str] = []
        for line in ports.body.body if ports is not None else []:
            if isinstance(line, cst.SimpleStatementLine):
                for small in line.body:
                    if isinstance(small, (cst.Assign, cst.AnnAssign)):
                        targets = [t.target for t in small.targets] if isinstance(small, cst.Assign) else [small.target]
                        names.extend(t.value for t in targets if isinstance(t, cst.Name))
        return names

    def _attribute_shown(self, cls: cst.ClassDef, shown: str, direction: str) -> str:
        """The attribute of the port of class `cls` a diagram shows as
        `shown` (`A = Port[str](name="X")` is `X`), on the side `direction`
        gives (either when it gives none). `shown` itself where
        no port of another attribute has that name."""
        side = _PORT_DIRECTIONS.get(direction)
        ports = self._ports_class(cls)
        named: list[str] = []
        for line in ports.body.body if ports is not None else []:
            for small in line.body if isinstance(line, cst.SimpleStatementLine) else ():
                attribute, value = _first_target(small), getattr(small, "value", None)
                if attribute is None or value is None:
                    continue
                if _port_value_name(value, attribute) != shown:
                    continue
                read = _parse_port_value(value, attribute, names=self._resource_names()) or {}
                if side not in ("in", "out") or read.get("direction") in (side, "inout"):
                    named.append(attribute)
        return shown if shown in named or len(named) != 1 else named[0]

    def _refuse_named_port(self, cls: cst.ClassDef, port: str, direction: str, verb: str) -> None:
        """Refuse a rename or a deletion of the port of `cls` a diagram shows
        as `port`, a name another attribute gives by `name=`: the actions
        name the port by the one, the workflows reach it by the other, and
        such an edit follows one word."""
        attribute = self._attribute_shown(cls, port, direction)
        if attribute == port:
            return
        entity = cls.name.value
        raise RewriteError(
            message=(
                f"port {port!r} of {entity} is written as {entity}.Ports.{attribute}, "
                f"with name={port!r}: {verb} it in the file"
            ),
            diagnostic={
                "code": "named_port",
                "entityType": entity,
                "port": port,
                "attribute": attribute,
            },
        )

    def _refuse_port_read_in_ports(self, cls: cst.ClassDef, port: str, verb: str) -> None:
        """Refuse a rename or a deletion of a port that a line of `cls`'s own
        `Ports` reads by its attribute (`Input = In`)."""
        ports = self._ports_class(cls)
        for line in ports.body.body if ports is not None else []:
            for small in line.body if isinstance(line, cst.SimpleStatementLine) else ():
                value = getattr(small, "value", None)
                if isinstance(value, cst.Name) and value.value == port:
                    raise RewriteError(
                        message=(
                            f"port {port!r} of {cls.name.value} has a second name in its Ports "
                            f"(line {self._line_of(small)}): {verb} it in the file"
                        ),
                        diagnostic={
                            "code": "port_in_use",
                            "entityType": cls.name.value,
                            "portName": port,
                        },
                    )

    def _refuse_shown_name(self, cls: cst.ClassDef, name: str, side: str, but: str = "") -> None:
        """Refuse `name` for a port of `cls` on `side` when another port of
        that side has it by `name=`: wfpy refuses the class then
        (`types.extract_ports`). `but` is the attribute being renamed."""
        from wfpy._project_index import declared_ports

        entity = cls.name.value
        for port in declared_ports(self._project(), self.file_path, entity) or []:
            named = port["name"] == name and port["direction"] == side
            if named and port["attr"] not in (name, but):
                raise RewriteError(
                    message=(
                        f"'{entity}' has a port '{name}' already: "
                        f"{port['owner']}.Ports.{port['attr']} is named so (line {port['line']})"
                    ),
                    diagnostic={"code": "port_exists", "entityType": entity, "port": name},
                )

    def _port_holders(
        self, cls: cst.ClassDef, port: str
    ) -> tuple[list[cst.ClassDef], list[cst.ClassDef]]:
        """The classes of this file that have port `port` of class `cls` as
        their own, which a rename or a deletion follows, and those that may
        have it, whose strings naming the port refuse it: (followed,
        unsure), each in the order they are written, as
        `_agent_source.port_holders` reads them, by the method resolution
        order the file shows (a top-level alias ``Base = Gen`` read as the
        class). A subclass in another file is not seen. Where this Python
        does not read the file, nothing is followed, and every class whose
        bases name `cls` is unsure."""
        from wfpy._agent_source import class_statements, port_holders

        written = _class_statements(self.module)
        try:
            tree = _ast_parse(self.module.code)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            tree = None
        read = [node for node, _scopes in class_statements(tree)] if tree is not None else []
        # The same walk of the same text: the class statements in one order.
        if (
            tree is None
            or len(read) != len(written)
            or any(a.name != b.name.value for a, b in zip(read, written))
        ):
            named = [
                other
                for other in written
                if other is not cls
                and any(cls.name.value in _cst_mentions(base.value) for base in other.bases)
            ]
            return [], named
        found = read[written.index(cls)]
        followed, unsure = port_holders(tree, found, port)
        return (
            [written[read.index(node)] for node in followed],
            [written[read.index(node)] for node in unsure],
        )

    def _ports_statements(self, cls: cst.ClassDef) -> list[tuple[cst.CSTNode, set[str], set[str]]]:
        """Each statement of `cls`'s `class Ports`, in order, with the names it
        binds and the names it reads as it runs (not an attribute's, not a
        keyword's): a port's name binds it in the class body for the
        statements below it (`Port = Port[str](...)`)."""
        ports = self._ports_class(cls)
        found: list[tuple[cst.CSTNode, set[str], set[str]]] = []
        for line in ports.body.body if ports is not None else []:
            bound: set[str] = set()
            reads: set[str] = set()
            parts: list[cst.CSTNode] = []
            if isinstance(line, cst.SimpleStatementLine):
                for small in line.body:
                    if isinstance(small, cst.Assign):
                        for target in small.targets:
                            bound.update(_target_names(target.target))
                        parts.append(small.value)
                    elif isinstance(small, (cst.AnnAssign, cst.AugAssign)):
                        bound.update(_target_names(small.target))
                        parts.extend(
                            part
                            for part in (getattr(small, "annotation", None), small.value)
                            if part is not None
                        )
                    elif isinstance(small, (cst.Import, cst.ImportFrom)) and not isinstance(
                        small.names, cst.ImportStar
                    ):
                        bound |= {_alias_bound_name(alias) for alias in small.names}
                    else:
                        parts.append(small)
            else:
                if isinstance(line, (cst.FunctionDef, cst.ClassDef)):
                    bound.add(line.name.value)
                parts.append(line)
            for part in parts:
                reads |= _names_used(part)
            found.append((line, bound, reads))
        return found

    def _refuse_port_shadowing(self, cls: cst.ClassDef, name: str, port: str) -> None:
        """Refuse renaming port `port` of `cls` to `name` where a statement of
        its `class Ports` below the port reads `name`: the name is the
        port's there, not what the module binds (`File = Port[str](...)`
        above `Port[File]`). A new port is appended last, below every
        statement, and hides nothing."""
        statements = self._ports_statements(cls)
        at = next((i for i, (_s, bound, _r) in enumerate(statements) if port in bound), None)
        below = statements[at + 1 :] if at is not None else []
        reader = next((stmt for stmt, _b, reads in below if name in reads), None)
        if reader is not None:
            entity = cls.name.value
            line = self._line_of(reader)
            raise RewriteError(
                message=(
                    f"a port named '{name}' would hide the '{name}' that {entity}.Ports reads "
                    f"below it{f' (line {line})' if line else ''}: choose another name"
                ),
                diagnostic={"code": "name_shadows", "name": name, "entityType": entity},
            )

    def _refuse_type_shadowed(
        self, cls: cst.ClassDef, port_type: cst.BaseExpression, port: str | None = None
    ) -> None:
        """Refuse a port statement whose type reads a name a statement of
        `cls`'s `class Ports` above it binds: at the place of port `port`,
        or below the last statement for a new port. The name read there is
        that port, not what the module binds (`X = Port[File]` below a port
        named `File`)."""
        statements = self._ports_statements(cls)
        at = next(
            (i for i, (_s, bound, _r) in enumerate(statements) if port in bound),
            len(statements) if port is None else None,
        )
        if at is None:
            return  # not a port of this body: the op says so itself
        above: set[str] = set().union(*(bound for _s, bound, _r in statements[:at]))
        read = _names_used(port_type) | ({"Port"} if port is None else set())
        hidden = sorted(read & above)
        if hidden:
            entity = cls.name.value
            raise RewriteError(
                message=(
                    f"the port would read the '{hidden[0]}' that {entity}.Ports binds above it, "
                    f"not the module's '{hidden[0]}': rename that one first"
                ),
                diagnostic={"code": "name_shadows", "name": hidden[0], "entityType": entity},
            )

    def _keys_of_port(self, cls: cst.ClassDef, port: str) -> Callable[[str | None, str], bool]:
        """Whether a key of an action of `cls` on a side (`in` of
        `consumes`, `out` of `produces` and of a returned dict) names the
        port of the attribute `port`, by that word or by the port's name, as
        a run reads it (`_action_keys.port_of_key`)."""
        from wfpy._project_index import declared_ports

        declared = declared_ports(self._project(), self.file_path, cls.name.value) or []
        rows = rows_declared(declared)
        if not any(row[0] == port for row in rows):
            return lambda key, _side: key == port  # a class the reading does not follow

        def names_it(key: str | None, side: str) -> bool:
            # A key of the other side's port names none: its word is the port's.
            attribute = port_of_key(key, side, rows)
            return key == port if attribute is None else attribute == port

        return names_it

    def _action_port_mentions(self, cls: cst.ClassDef, port: str) -> list[tuple[str, str, cst.CSTNode]]:
        """The `@action(consumes=..., produces=...)` of `cls` naming `port`:
        (action, keyword, the key)."""
        found: list[tuple[str, str, cst.CSTNode]] = []
        names_it = self._keys_of_port(cls, port)
        for stmt in cls.body.body:
            if not isinstance(stmt, cst.FunctionDef):
                continue
            for dec in stmt.decorators:
                if _decorator_name(dec) != "action" or not isinstance(dec.decorator, cst.Call):
                    continue
                for arg in dec.decorator.args:
                    if arg.keyword is None or arg.keyword.value not in ("consumes", "produces"):
                        continue
                    side = "in" if arg.keyword.value == "consumes" else "out"
                    if isinstance(arg.value, cst.Dict):
                        for element in arg.value.elements:
                            if isinstance(element, cst.DictElement) and names_it(
                                _string_value(element.key), side
                            ):
                                found.append((stmt.name.value, arg.keyword.value, element.key))
        return found

    def _workflow_defs_in_file(self) -> list[cst.FunctionDef]:
        """Every `@workflow def` of this file, a factory's included."""
        if self._read_workflows is not None and self._read_workflows[0] is self.module:
            return self._read_workflows[1]
        found: list[cst.FunctionDef] = []
        matcher = self

        class _Find(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> None:
                if matcher._is_workflow_def(node):
                    found.append(node)

        self.module.visit(_Find())
        self._read_workflows = (self.module, found)
        return found

    def _workflow_defs_named(self, name: str) -> list[cst.FunctionDef]:
        """The `@workflow def name` of this file, in the order written (two
        factories may each build a workflow of the same name)."""
        return [fn for fn in self._workflow_defs_in_file() if fn.name.value == name]

    def _local_instances(self, fn: cst.FunctionDef, type_name: str, factory: bool = False) -> list[str]:
        """The names workflow `fn` binds instances of `type_name` to: `x =
        type_name(...)`, or with `factory`, `x = type_name(...)()` (a node of
        the workflow factory `type_name` builds)."""
        names: list[str] = []

        def callee(call: cst.BaseExpression) -> str | None:
            if not isinstance(call, cst.Call):
                return None
            func = call.func
            if factory:
                if call.args or not isinstance(func, cst.Call):
                    return None
                func = func.func
            return func.value if isinstance(func, cst.Name) else None

        class _Find(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                return False

            def visit_Assign(self, node: cst.Assign) -> None:
                if callee(node.value) == type_name:
                    for target in node.targets:
                        if isinstance(target.target, cst.Name) and target.target.value not in names:
                            names.append(target.target.value)

        fn.visit(_Find())
        return names

    def instance_port_mentions(
        self,
        workflow: str,
        instances: Iterable[str],
        port: str,
        new: str | None = None,
        ordinal: int | None = None,
        unfollowed: list[tuple[str, int | None]] | None = None,
        end: int | None = None,
        read: Collection[int] = (),
    ) -> tuple[list[str], list[tuple[str, int | None]]]:
        """In workflow `workflow` -- the `ordinal`-th `@workflow def` of the
        name in this file, or every one of the name -- the mentions of port
        `port` of `instances` (`x.Port`, `x.Ports.Port`, `getattr(x,
        "Port")`): the instances a `connect` names it of, and those
        mentioning it otherwise (with the line). With `new`, every mention
        is renamed to it. `unfollowed` is given the code and line of each
        place that may name it but is none of those: `getattr(x, p)` of an
        instance by a name `p`, the port of what is not an instance's name
        (`(a, b)[i].Port`, `getattr(nodes[0], "Port")`), but for the places
        in `read`, by their `id` (`_OnNodes.read`). With `end`, of an
        instance with an input and an output of the name, only the one that
        stands at this end of a `connect` (0 the source, 1 the target) is
        meant: what stands at the other end is the other port."""
        targets = self._workflow_defs_named(workflow)
        if ordinal is not None:
            targets = targets[ordinal : ordinal + 1]
        if not targets:
            raise RewriteError(
                message=f"no workflow '{workflow}' in {Path(self.file_path).name}",
                diagnostic={"code": "workflow_not_found", "workflow": workflow, "file": self.file_path},
            )
        names = set(instances)
        connected: list[str] = []
        used: list[tuple[str, int | None]] = []
        engine = self

        class _Mentions(_WorkflowBodyTransformer):
            def __init__(self, root: cst.FunctionDef, rename: bool) -> None:
                super().__init__(root)
                self._is_connect = engine._connects(root)
                self._connects = 0
                self._rename = rename
                self._other_end: set[int] = set()

            def _seen(self, name: str, node: cst.CSTNode) -> None:
                if self._rename or id(node) in self._other_end:
                    return
                if self._connects > 0:
                    if name not in connected:
                        connected.append(name)
                elif name not in [n for n, _ in used]:
                    used.append((name, engine._line_of(node)))

            def visit_Call(self, node: cst.Call) -> None:
                if self._is_connect(node):
                    self._connects += 1
                    for index, arg in enumerate(node.args[:2]):
                        at = {"source": 0, "target": 1}.get(
                            arg.keyword.value if arg.keyword is not None else "", index
                        )
                        if end is not None and at != end:
                            self._other_end.add(id(arg.value))

            def _unfollowed(self, node: cst.CSTNode) -> None:
                if self._rename or unfollowed is None or id(node) in read:
                    return
                text = " ".join(engine.module.code_for_node(node).split())
                unfollowed.append((text if len(text) <= 60 else text[:57] + "...", engine._line_of(node)))

            def leave_Call(self, original_node: cst.Call, updated_node: cst.Call) -> cst.Call:
                if self._is_connect(original_node):
                    self._connects -= 1
                args = original_node.args
                if (
                    not self._rename
                    and unfollowed is not None
                    and isinstance(original_node.func, cst.Name)
                    and original_node.func.value == "getattr"
                    and len(args) >= 2
                ):
                    first, second = args[0].value, args[1].value
                    if not isinstance(second, cst.SimpleString) or not isinstance(first, cst.Name):
                        # What it may name: a literal's value, the strings a
                        # name only ever holds (`for p in ("A", "B")`), or
                        # anything.
                        values: set[str] | None = None
                        if isinstance(second, cst.SimpleString):
                            value = _string_value(second)
                            values = {value} if value is not None else None
                        elif isinstance(second, cst.Name):
                            root, held = self._root, second.value
                            values = engine._once(
                                "strings", root, held, lambda: engine._string_values(root, held)
                            )
                        of_instance = isinstance(first, cst.Name) and first.value in names
                        if (of_instance or not isinstance(first, cst.Name)) and (values is None or port in values):
                            self._unfollowed(original_node)
                if (
                    isinstance(original_node.func, cst.Name)
                    and original_node.func.value == "getattr"
                    and len(args) >= 2
                    and isinstance(args[0].value, cst.Name)
                    and args[0].value.value in names
                    and _string_value(args[1].value) == port
                ):
                    self._seen(args[0].value.value, original_node)
                    if self._rename and new is not None and isinstance(updated_node.args[1].value, cst.SimpleString):
                        renamed = list(updated_node.args)
                        renamed[1] = renamed[1].with_changes(value=_quoted_like(updated_node.args[1].value, new))
                        return updated_node.with_changes(args=renamed)
                return updated_node

            def leave_Attribute(self, original_node: cst.Attribute, updated_node: cst.Attribute) -> cst.Attribute:
                if original_node.attr.value != port:
                    return updated_node
                value = original_node.value
                instance: str | None = None
                if isinstance(value, cst.Name) and value.value in names:
                    instance = value.value
                elif (
                    isinstance(value, cst.Attribute)
                    and value.attr.value == "Ports"
                    and isinstance(value.value, cst.Name)
                    and value.value.value in names
                ):
                    instance = value.value.value
                elif not (
                    isinstance(value, cst.Name)
                    or (isinstance(value, cst.Attribute) and value.attr.value == "Ports" and isinstance(value.value, cst.Name))
                ):
                    # Not an instance's name, nor another variable's.
                    self._unfollowed(original_node)
                if instance is None:
                    return updated_node
                self._seen(instance, original_node)
                if self._rename and new is not None:
                    return updated_node.with_changes(attr=cst.Name(new))
                return updated_node

        # Read on the module as it is, so each mention has its line.
        for target in targets:
            target.visit(_Mentions(target, rename=False))
        if new is not None and (connected or used):

            class _Apply(cst.CSTTransformer):
                def leave_FunctionDef(
                    self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef
                ) -> cst.FunctionDef:
                    if not any(original_node is target for target in targets):
                        return updated_node
                    renamed = updated_node.visit(_Mentions(updated_node, rename=True))
                    assert isinstance(renamed, cst.FunctionDef)
                    return renamed

            self._set_module(self.module.visit(_Apply()))
        return connected, used

    def _string_values(self, fn: cst.FunctionDef, name: str) -> set[str] | None:
        """The strings `name` may hold in workflow `fn`'s own body, when it
        is bound there only to string literals (`for p in ("A", "B"):`, `p =
        "A"`); None when it may hold anything else (a parameter, a name
        bound some other way or not in the body)."""
        values: set[str] = set()
        known = True
        bound = False

        def literals(expr: cst.BaseExpression) -> list[str] | None:
            if isinstance(expr, cst.SimpleString):
                value = _string_value(expr)
                return [value] if value is not None else None
            if isinstance(expr, (cst.Tuple, cst.List, cst.Set)):
                found: list[str] = []
                for element in expr.elements:
                    if not isinstance(element, cst.Element):
                        return None
                    value = _string_value(element.value)
                    if value is None:
                        return None
                    found.append(value)
                return found
            return None

        def binds(target: cst.BaseExpression) -> bool:
            return name in _target_names(target)

        class _Values(cst.CSTVisitor):
            def _bound(self, held: list[str] | None) -> None:
                nonlocal known, bound
                bound = True
                if held is None:
                    known = False
                else:
                    values.update(held)

            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                if node is fn:
                    return True
                if node.name.value == name:
                    self._bound(None)
                return False

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                if node.name.value == name:
                    self._bound(None)
                return False

            def visit_Lambda(self, node: cst.Lambda) -> bool:
                return False

            def visit_For(self, node: cst.For) -> None:
                if binds(node.target):
                    # Over a tuple of strings, not a string's characters.
                    plain = isinstance(node.target, cst.Name) and isinstance(node.iter, (cst.Tuple, cst.List, cst.Set))
                    self._bound(literals(node.iter) if plain else None)

            def visit_Assign(self, node: cst.Assign) -> None:
                for target in node.targets:
                    if binds(target.target):
                        plain = isinstance(target.target, cst.Name) and isinstance(node.value, cst.SimpleString)
                        self._bound(literals(node.value) if plain else None)

            def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
                if binds(node.target):
                    plain = isinstance(node.target, cst.Name) and isinstance(node.value, cst.SimpleString)
                    self._bound(literals(node.value) if plain and node.value is not None else None)

            def visit_AugAssign(self, node: cst.AugAssign) -> None:
                if binds(node.target):
                    self._bound(None)

            def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
                if binds(node.target):
                    self._bound(None)

            def visit_WithItem(self, node: cst.WithItem) -> None:
                if node.asname is not None and binds(node.asname.name):
                    self._bound(None)

            def visit_ExceptHandler(self, node: cst.ExceptHandler) -> None:
                if node.name is not None and binds(node.name.name):
                    self._bound(None)

            def visit_ImportAlias(self, node: cst.ImportAlias) -> None:
                head: cst.BaseExpression = node.asname.name if node.asname else node.name
                while isinstance(head, cst.Attribute):
                    head = head.value
                if isinstance(head, cst.Name) and head.value == name:
                    self._bound(None)

        if name in _param_names(fn):
            return None
        fn.visit(_Values())
        return values if bound and known else None

    def _companion(self, file_path: str) -> "RewriteEngine":
        """The engine of another file this op edits, saved with this one."""
        resolved = str(Path(file_path).resolve())
        if resolved == str(Path(self.file_path).resolve()):
            return self
        companions = self.__dict__.setdefault("_companions", {})
        if resolved not in companions:
            module, source_text, _revision = load_module(resolved)
            companions[resolved] = RewriteEngine(resolved, module, source_text)
        engine: RewriteEngine = companions[resolved]
        return engine

    def changed_companions(self) -> list["RewriteEngine"]:
        return [engine for engine in self.__dict__.get("_companions", {}).values() if engine._updated]

    def _port_uses(self, usedIn: Any) -> list[tuple[str, str, list[str]]]:
        """`usedIn` as the IDE sends it (`[{file, workflow, instances}]`),
        with neither for a file where a function makes a node of the class
        some other way (`_project_index.ProjectIndex.uses_of`)."""
        uses: list[tuple[str, str, list[str]]] = []
        for entry in usedIn or []:
            if not isinstance(entry, dict):
                continue
            file = str(entry.get("file", "")).strip()
            workflow = str(entry.get("workflow", "")).strip()
            instances = [str(n).strip() for n in entry.get("instances") or [] if str(n).strip().isidentifier()]
            if file and (workflow and instances or not (workflow or instances)):
                uses.append((file, workflow, instances))
        return uses

    def _this_files_uses(
        self, type_name: str, factory: bool = False, skip: cst.FunctionDef | None = None
    ) -> list[_Use]:
        """This file's workflows with instances of `type_name` (a class, a
        workflow, or with `factory` the workflow factory `type_name`
        builds), each by its name and its place among those of the name."""
        uses: list[_Use] = []
        seen_names: dict[str, int] = {}
        for fn in self._workflow_defs_in_file():
            ordinal = seen_names.get(fn.name.value, 0)
            seen_names[fn.name.value] = ordinal + 1
            if fn is skip:
                continue
            names = self._local_instances(fn, type_name, factory)
            if names:
                uses.append(_Use(self, fn.name.value, names, ordinal))
        return uses

    def _merged_uses(
        self, own: list[_Use], usedIn: Any, skip: tuple[str, str] | None = None
    ) -> list[_Use]:
        """This file's uses (`own`) and those the IDE names (`usedIn`), each
        workflow once. `skip` is a (file, workflow) not to follow: the one
        being edited."""
        uses = list(own)
        here = str(Path(self.file_path).resolve())
        for file, workflow, names in self._port_uses(usedIn):
            if not names:
                continue
            resolved = str(Path(file).resolve())
            if skip is not None and (resolved, workflow) == (str(Path(skip[0]).resolve()), skip[1]):
                continue
            same = [
                use for use in uses
                if str(Path(use.engine.file_path).resolve()) == resolved and use.workflow == workflow
            ]
            if same:
                for use in same:
                    use.instances.extend(n for n in names if n not in use.instances)
                continue
            if resolved == here:
                uses.append(_Use(self, workflow, list(names), None))
                continue
            uses.append(_Use(self._engine_of_use(file, workflow), workflow, list(names), None))
        return uses

    def _engine_of_use(self, file: str, workflow: str) -> RewriteEngine:
        """The engine of `file`, which the IDE names for its `workflow`."""
        try:
            return self._companion(file)
        except (OSError, cst.ParserSyntaxError, RewriteError) as exc:
            raise RewriteError(
                message=(
                    f"{Path(file).name} cannot be read, so "
                    f"{f'workflow {workflow!r}' if workflow else 'it'} cannot be followed: {exc}"
                ),
                diagnostic={"code": "port_uses_unreadable", "file": file, "workflow": workflow},
            ) from None

    def _all_port_uses(self, entity: str, usedIn: Any) -> list[_Use]:
        """Every workflow an edit of a port of class `entity` has to look
        into: this file's, and those the IDE names (`usedIn`), each once."""
        return self._merged_uses(self._this_files_uses(entity), usedIn)

    def _strings_of(
        self, heirs: list[cst.ClassDef], unsure: list[cst.ClassDef], port: str
    ) -> list[tuple[cst.ClassDef, cst.SimpleString]]:
        """The strings `"port"` of the classes `heirs` and `unsure`, by
        class, in the order the classes are written."""
        order = _class_statements(self.module)
        owners = sorted([*heirs, *unsure], key=order.index)
        return [(owner, found) for owner in owners for found in _named_strings(owner, port)]

    def _node_words(
        self,
        cls: cst.ClassDef,
        heirs: list[cst.ClassDef],
        unsure: list[cst.ClassDef],
        port: str,
        usedIn: Any,
        uses: list[_Use],
    ) -> Callable[[], _OnNodes]:
        """What reads each place that writes port `port` of class `cls` on a
        node of it, or of one that has the port as its own (`heirs`), or may
        (`unsure`; `_node_ports.port_words`): in this file and in those the IDE names
        (`usedIn`), as they are when it is called. What a type is, is what it
        was before the edit. `uses` are the nodes of the class by name."""
        from wfpy._node_ports import Known, port_words
        from wfpy._project_index import (
            Definition,
            class_named,
            declared_as,
            declared_ports,
            reads_every_port,
        )

        here, entity = Path(self.file_path).resolve(), cls.name.value
        own: dict[str, bool | None] = {other.name.value: None for other in unsure}
        own.update({entity: True, **{heir.name.value: True for heir in heirs}})
        named: dict[int, tuple[RewriteEngine, dict[str, set[str]]]] = {id(self): (self, {})}
        for file, workflow, names in self._port_uses(usedIn):
            text = None if workflow else self._project().text(Path(file))
            if text is not None and port not in text and "getattr" not in text:
                continue  # it names no port of this word
            engine = self._engine_of_use(file, workflow)
            _engine, drawn = named.setdefault(id(engine), (engine, {}))
            drawn.setdefault(workflow, set()).update(names)
        instances: dict[int, dict[str, set[str]]] = {}
        for use in uses:
            of_engine = instances.setdefault(id(use.engine), {})
            of_engine.setdefault(use.workflow, set()).update(use.instances)
        lead: set[Any] = set()
        given: dict[Any, bool] = {}
        if any(Path(file).resolve() != here for file, _workflow, _names in self._port_uses(usedIn)):
            lead, given = self._project().leading(Definition(here, entity))
        homes = {of.file for of in lead}

        def known(engine: RewriteEngine, drawn: dict[str, set[str]]) -> Known:
            index, file = engine._project(), Path(engine.file_path).resolve()
            modules = index.modules(file) if lead else {}

            @functools.cache
            def has(ref: str) -> bool | None:
                made = class_named(index, file, ref)
                if index.given_two(file, ref.partition(".")[0]):
                    return None
                if made is not None and index.given_two(made.file, made.name):
                    return None
                if made is not None and made.file == here:
                    return own.get(made.name, False)
                ports = declared_ports(index, file, ref)
                if ports is None:
                    return None
                for declared in ports:
                    if declared["attr"] == port:
                        of = (declared.get("owner"), declared.get("file"))
                        return of == (entity, str(here))
                defined = declared_as(index, file, ref)
                a_workflow = defined is not None and defined[0] == "workflow"
                return False if a_workflow or reads_every_port(index, file, ref) else None

            @functools.cache
            def leads(ref: str) -> bool:
                of = index.defined(file, ref) if lead else None
                if isinstance(of, Definition):
                    return of.file != file and of in lead
                return modules.get(ref) in homes

            @functools.cache
            def made(workflow: str) -> list[str]:
                named = [fn for fn in index.workflows(file) if fn.name == workflow]
                of = Definition(here, entity)
                return index.instances_of(file, named[0], of) if len(named) == 1 else []

            return Known(
                of_class=has,
                drawn=drawn,
                instances=instances.get(id(engine), {}),
                made=made,
                leads=leads,
                modules=modules,
                of_project=functools.cache(functools.partial(index.imports_own, file)),
                given={of.name: other for of, other in given.items() if of.file == file},
            )

        readers = [(engine, known(engine, drawn)) for engine, drawn in named.values()]

        def read() -> _OnNodes:
            found = _OnNodes([], set())
            for engine, what in readers:
                words, sure = port_words(engine, port, what)
                found.words.extend((engine, word) for word in words)
                found.read.update(sure)
            return found

        return read

    def _refuse_port_on_nodes(
        self, words: list[tuple[RewriteEngine, PortWord]], port: str, **diagnostic: Any
    ) -> None:
        """Refuse to delete port `port` while a line names it on a node that
        the file makes one of the class, or on one by the name of such a node
        where the file does not say what the name holds."""
        for engine, word in words:
            if not (word.ours or word.instance) or word.computed is not None:
                continue
            line = engine._line_of(word.at) or 0
            place = f"line {line} of {Path(engine.file_path).name}"
            where = f"in '{word.within}' ({place})" if word.within else f"on {place}"
            message = (
                f"port '{port}' of '{word.node}' is connected {where}: delete its connections first"
                if word.connected
                else f"port '{port}' of '{word.node}' is used {where}: take it out there first"
            )
            raise RewriteError(
                message=message,
                diagnostic={
                    "code": "port_in_use",
                    **diagnostic,
                    "portName": port,
                    "workflow": word.within,
                    "file": engine.file_path,
                    "instances": [word.node],
                    "line": line,
                },
            )

    def _said_of_nodes(
        self,
        words: list[tuple[RewriteEngine, PortWord]],
        entity: str,
        port: str,
        new: str | None = None,
    ) -> list[dict[str, Any]]:
        """The warnings of a reply for each of `words` that still names port
        `port` of class `entity`, which is renamed to `new` or deleted (None),
        on a node that may be one of the class, and for each that names `new`
        now on a node that may be another's. A word that is computed is said
        where the file writes it, if it does: there is what to change."""
        said: list[dict[str, Any]] = []
        written: set[int] = set()
        texts: set[tuple[int, str]] = set()
        for engine, word in sorted(words, key=lambda one: one[0] is not self):
            changed = new is not None and word.ours and word.word is not None
            if changed and word.sure:
                continue
            line = engine._line_of(word.at) or 0
            of = f" of {Path(engine.file_path).name}" if engine is not self else ""
            cure = f"write '{new}' there" if new is not None else "take it out there"
            messages: list[tuple[int, str]] = []
            if changed:
                message = (
                    f"Line {line}{of} now names '{new}' of '{word.node}', which may be a "
                    f"node of another class. If so, write '{port}' there."
                )
            elif word.computed is None:
                message = (
                    f"Line {line}{of} still names '{port}' of '{word.node}', which may be a "
                    f"node of '{entity}'. If so, {cure}."
                )
            else:
                cure = cure.replace(" there", " where that is given")
                message = (
                    f"Line {line}{of} may name '{port}' of '{word.node}', "
                    f"by {word.computed}. If so, {cure}."
                )
                for at in word.given_at:
                    if id(at) in written:
                        continue
                    written.add(id(at))
                    here = engine._line_of(at) or 0
                    cure = f"write '{new}' on" if new is not None else "take it out of"
                    messages.append(
                        (
                            here,
                            f"Line {here}{of} gives '{port}' to {word.computed} of line {line}. "
                            f"If that is a port of '{entity}', {cure} line {here}.",
                        )
                    )
                if word.given_at and not messages:
                    continue  # said for another place that it is given to
            said += [
                {
                    "code": "deleted_port_named" if new is None else "renamed_port_named",
                    "entity": entity,
                    "port": port,
                    "line": place,
                    **({"file": engine.file_path} if engine is not self else {}),
                    "message": text,
                }
                for place, text in messages or [(line, message)]
                if (id(engine), text) not in texts
            ]
            texts.update((id(engine), text) for _place, text in messages or [(line, message)])
        return said

    def _refuse_strings_naming(
        self,
        cls: cst.ClassDef,
        strings: list[tuple[cst.ClassDef, cst.SimpleString]],
        port: str,
        followed: dict[int, cst.CSTNode],
        doing: str,
        fix: str,
    ) -> None:
        """Refuse while a string of `strings` that the edit does not follow
        (`followed`) is the port's name, naming the class it is in and its
        line."""
        entity = cls.name.value
        left = [(owner, found) for owner, found in strings if id(found) not in followed]
        if not left:
            return
        owner, found = left[0]
        line = self._line_of(found)
        of = "" if owner is cls else f" of '{owner.name.value}'"
        raise RewriteError(
            message=(
                f"port '{port}' of '{entity}' is named by a string{of}"
                f"{f' at line {line}' if line else ''}, which this {doing} cannot follow: {fix}"
            ),
            diagnostic={
                "code": "port_used_by_name",
                "entityType": entity,
                "port": port,
                **({"class": owner.name.value} if owner is not cls else {}),
                **({"line": line} if line is not None else {}),
            },
        )

    def _refuse_name_taken_by_heirs(
        self, cls: cst.ClassDef, heirs: list[cst.ClassDef], old: str, new: str
    ) -> None:
        """Refuse renaming port `old` of `cls` to `new` where a class that has
        it as its own (`heirs`) has a port `new` of its own, or where the
        ``@agent`` of one, or of `cls`, gives `new` a role: the rename would
        give it two ports of a name, or two roles."""
        entity = cls.name.value
        for owner in (cls, *heirs):
            name = owner.name.value
            if owner is not cls and new in self._class_port_names(owner):
                raise RewriteError(
                    message=(
                        f"'{name}' has a port '{new}' already, and has port '{old}' of "
                        f"'{entity}' as its own"
                    ),
                    diagnostic={"code": "port_exists", "entityType": name, "port": new},
                )
            if self._generation_strings(owner, new)[0]:
                raise RewriteError(
                    message=f"the @agent of '{name}' gives '{new}' a role already",
                    diagnostic={"code": "port_exists", "entityType": name, "port": new},
                )

    def _refuse_unsure_instances(
        self, entity: str, unsure: list[cst.ClassDef], port: str, doing: str, fix: str
    ) -> None:
        """Refuse while a workflow of this file names port `port` on an
        instance of a class that may have it as `entity`'s (`unsure`): it
        is not followed, and may name a port that is gone."""
        for other in unsure:
            for use in self._this_files_uses(other.name.value):
                connected, used = use.engine.instance_port_mentions(
                    use.workflow, use.instances, port, ordinal=use.ordinal
                )
                names = [*connected, *(n for n, _ in used if n not in connected)]
                if not names:
                    continue
                raise RewriteError(
                    message=(
                        f"port '{port}' of '{names[0]}' in workflow '{use.workflow}' may be port "
                        f"'{port}' of '{entity}': '{names[0]}' is a '{other.name.value}', which "
                        f"this {doing} cannot tell has it as its own; {fix}"
                    ),
                    diagnostic={
                        "code": "port_used_by_name",
                        "entityType": entity,
                        "port": port,
                        "workflow": use.workflow,
                        "class": other.name.value,
                        "instances": names,
                    },
                )

    def _refuse_subclasses_elsewhere(
        self,
        uses: list[_Use],
        entity: str,
        port: str,
        doing: str,
        fix: str,
        words: _DecoratorWords | None = None,
    ) -> None:
        """Refuse while a file the IDE names (one of `uses`' engines) has a
        subclass of `entity` by the name it imports it as, whose strings
        name the port, or whose decorator does, by one of `words`
        (`_texts_naming`): an edit does not follow a subclass in another
        file."""
        seen: set[int] = set()
        for use in uses:
            engine = use.engine
            if engine is self or id(engine) in seen:
                continue
            seen.add(id(engine))
            derived = engine._subclasses_of_import(entity)
            strings = [(other, s) for other in derived for s in _named_strings(other, port)]
            if not strings:
                for other in derived if words is not None else ():
                    assert words is not None
                    texts = engine._texts_naming(other, words)
                    engine._refuse_named(self._require_class(entity), other, port, texts)
                continue
            sub, string = strings[0][0].name.value, strings[0][1]
            line = engine._line_of(string)
            file = Path(engine.file_path).name
            raise RewriteError(
                message=(
                    f"port '{port}' of '{entity}' is named by a string of '{sub}'"
                    f"{f' at line {line}' if line else ''} of {file}, a subclass of "
                    f"'{entity}' this {doing} does not follow: {fix}"
                ),
                diagnostic={
                    "code": "port_used_by_name",
                    "entityType": entity,
                    "port": port,
                    "class": sub,
                    "file": engine.file_path,
                    **({"line": line} if line is not None else {}),
                },
            )

    def _subclasses_of_import(self, entity: str) -> list[cst.ClassDef]:
        """In this file, which imports class `entity` from another: the
        classes derived from it by the name it imports it as (``from gen
        import Gen``: ``class Gen3(Gen)``; ``import gen``: ``class
        Gen3(gen.Gen)``), at any depth of derivation in this file, in the
        order they are written."""
        names: set[str] = set()
        for stmt in _block_statements(self.module.body):
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            for small in stmt.body:
                if isinstance(small, cst.ImportFrom) and not isinstance(
                    small.names, cst.ImportStar
                ):
                    names.update(
                        _alias_bound_name(alias)
                        for alias in small.names
                        if isinstance(alias.name, cst.Name) and alias.name.value == entity
                    )
        classes = _class_statements(self.module)
        derived: list[cst.ClassDef] = []
        grew = True
        while grew:
            grew = False
            for other in classes:
                if other in derived:
                    continue
                read: set[str] = set()
                attributes: set[str] = set()
                for base in other.bases:
                    read |= _names_used(base.value)
                    if isinstance(base.value, cst.Attribute):
                        attributes.add(base.value.attr.value)
                if read & names or entity in attributes:
                    derived.append(other)
                    names.add(other.name.value)
                    grew = True
        return [other for other in classes if other in derived]

    def _port_uses_with_heirs(
        self, entity: str, heirs: list[cst.ClassDef], usedIn: Any
    ) -> list[_Use]:
        """`_all_port_uses` of class `entity`, with the instances this file's
        workflows make of the classes that have the port as theirs (`heirs`):
        the IDE names the uses of `entity` only."""
        own = self._this_files_uses(entity)
        for heir in heirs:
            for use in self._this_files_uses(heir.name.value):
                same = next(
                    (
                        u
                        for u in own
                        if u.workflow == use.workflow and u.ordinal == use.ordinal
                    ),
                    None,
                )
                if same is None:
                    own.append(use)
                else:
                    same.instances.extend(n for n in use.instances if n not in same.instances)
        return self._merged_uses(own, usedIn)

    def _workflow_port_uses(self, fn: cst.FunctionDef, usedIn: Any) -> list[_Use]:
        """Every workflow using workflow `fn`: this file's (`x = fn()`, or
        `x = factory(...)()` for the workflow a factory builds), and those
        the IDE names (`usedIn`)."""
        enclosing = self._enclosing_functions(fn)
        if enclosing:
            own = self._this_files_uses(enclosing[0].name.value, factory=True, skip=fn)
        else:
            own = self._this_files_uses(fn.name.value, skip=fn)
        return self._merged_uses(own, usedIn, skip=(self.file_path, fn.name.value))

    def _refuse_port_in_use(
        self, uses: list[_Use], port: str, end: int | None = None, **diagnostic: Any
    ) -> None:
        """Refuse while a workflow of `uses` names port `port` of its
        instances: of an input and an output of the name, the one that stands
        at `end` of a `connect` (`instance_port_mentions`)."""
        which = "port" if end is None else ("output port", "input port")[end]
        for use in uses:
            connected, used = use.engine.instance_port_mentions(
                use.workflow, use.instances, port, ordinal=use.ordinal, end=end
            )
            if not (connected or used):
                continue
            names = [*connected, *(n for n, _ in used if n not in connected)]
            listed = ", ".join(repr(n) for n in names)
            if used:
                line = used[0][1]
                where = f" (line {line} of {Path(use.engine.file_path).name})" if line else ""
                message = (
                    f"port '{port}' of {listed} is used in workflow '{use.workflow}'{where}: "
                    "take it out of the workflow first"
                )
            else:
                message = (
                    f"{which} '{port}' of {listed} is connected in workflow "
                    f"'{use.workflow}': delete its connections first"
                )
            raise RewriteError(
                message=message,
                diagnostic={
                    "code": "port_in_use",
                    **diagnostic,
                    "portName": port,
                    "workflow": use.workflow,
                    "file": use.engine.file_path,
                    "instances": names,
                },
            )
        self._refuse_unfollowed_uses(
            uses, port, "delete", "take it out there first", end, **diagnostic
        )

    def _refuse_unfollowed_uses(
        self,
        uses: list[_Use],
        port: str,
        doing: str,
        fix: str,
        end: int | None = None,
        read: Collection[int] = (),
        **diagnostic: Any,
    ) -> None:
        """Refuse while a workflow of `uses` may name port `port` of its
        instances some way an edit cannot follow nor rule out: `getattr(x,
        p)` of an instance and a name `p` (`for p in ("Out",): ...`), or the
        port of an instance not named (`(a, b)[i].Out`). The places `read` are
        followed, or known to be of another class (`_OnNodes.read`)."""
        for use in uses:
            unfollowed: list[tuple[str, int | None]] = []
            use.engine.instance_port_mentions(
                use.workflow,
                use.instances,
                port,
                ordinal=use.ordinal,
                unfollowed=unfollowed,
                end=end,
                read=read,
            )
            if not unfollowed:
                continue
            text, line = unfollowed[0]
            file = Path(use.engine.file_path).name
            where = f"line {line} of {file}" if line is not None else file
            raise RewriteError(
                message=(
                    f"port '{port}' may be named by `{text}` in workflow '{use.workflow}' ({where}), "
                    f"which this {doing} cannot follow: {fix}"
                ),
                diagnostic={
                    "code": "port_used_by_name",
                    **diagnostic,
                    "port": port,
                    "workflow": use.workflow,
                    "file": use.engine.file_path,
                    **({"line": line} if line is not None else {}),
                },
            )

    @_checks_agents
    def create_entity_port(
        self,
        *,
        entityType: str,
        portDirection: str,
        portName: str,
        portType: str,
    ) -> None:
        self._ensure_identifier(portName)
        port_type = _parse_user_expression(portType, f"the type of port '{portName}'", subscript=True)
        direction = _PORT_DIRECTIONS.get(str(portDirection), None)
        if direction is None:
            raise RewriteError(message=f"Invalid port direction: {portDirection}", diagnostic={"code": "invalid_direction"})
        if direction == "inout":
            # A port that states no side is deprecated. What is written is
            # the side the runtime would take this one for, by its name.
            direction = port_side_by_name(portName)
        cls = self._require_class(entityType)
        if portName in self._class_port_names(cls):
            raise RewriteError(
                message=f"'{entityType}' has a port '{portName}' already",
                diagnostic={"code": "port_exists", "entityType": entityType, "port": portName},
            )
        self._refuse_shown_name(cls, portName, direction)
        self._refuse_type_shadowed(cls, port_type)
        port_call = cst.Call(
            func=cst.Subscript(
                value=cst.Name("Port"),
                slice=[cst.SubscriptElement(slice=cst.Index(value=port_type))],
            ),
            # Said, not left to `Port`'s default, which is "inout".
            args=[_keyword_arg("direction", cst.SimpleString(f'"{direction}"'))],
        )
        port_stmt = cst.SimpleStatementLine([
            cst.Assign(targets=[cst.AssignTarget(target=cst.Name(portName))], value=port_call)
        ])
        body = list(cls.body.body)
        ports_cls = self._ports_class(cls)
        if ports_cls is None:
            body.append(cst.ClassDef(
                name=cst.Name("Ports"),
                body=cst.IndentedBlock(body=[port_stmt]),
                leading_lines=[cst.EmptyLine()] if body else [],
            ))
        else:
            index = body.index(ports_cls)
            ports_body = self._strip_placeholder_pass([*ports_cls.body.body, port_stmt])
            body[index] = ports_cls.with_changes(body=ports_cls.body.with_changes(body=ports_body))
        self._replace_node(cls, cls.with_changes(body=cls.body.with_changes(body=body)))
        needed = ["Port"] if "Port" not in self._module_level_names() else []
        if needed:
            self._set_module(self._ensure_import(self.module, "wfpy", needed))
        if "Any" in portType:
            self._set_module(self._ensure_any_import(self.module))

    @_checks_agents
    def delete_entity_port(
        self,
        *,
        entityType: str,
        portDirection: str = "",
        portName: str,
        usedIn: Any = None,
    ) -> None:
        """Delete port `portName` of class `entityType`: refused while an
        action of the class, or of a class of this file that has the port
        as its own (`_port_holders`), reads or writes it, or a workflow of
        this file or one the IDE names (`usedIn`) connects or otherwise
        names it on an instance of one of them; and while a string or an
        instance of a class that may have the port names it, or a string of
        a subclass in a file the IDE names. Its entry in
        ``options["roles"]`` of the ``@agent`` of each class that has it is
        deleted with it, where the rewrite reads it (`_generation_strings`),
        and so are its key in ``mock_outputs`` and its word in the ``ports``
        of what checks the outputs and in the ``inputs`` of a viewer or a
        design (`_decorator_without`). A word of the
        port that is left in the text of a decorator, in a tool's command or
        where the file computes it, refuses nothing: the reply names each
        place (`_warn_of_words_left`)."""
        cls = self._require_class(entityType)
        self._refuse_named_port(cls, portName, portDirection, "delete")
        if portName not in self._class_port_names(cls):
            raise RewriteError(
                message=f"'{entityType}' has no port '{portName}'",
                diagnostic={"code": "port_not_found", "entityType": entityType, "port": portName},
            )
        self._refuse_port_read_in_ports(cls, portName, "delete")
        heirs, unsure = self._port_holders(cls, portName)
        # A string of a class that may have the port: it may be a role of
        # the port, or a template, which a deletion would leave naming none.
        self._refuse_strings_naming(
            cls,
            self._strings_of([], unsure, portName),
            portName,
            {},
            "deletion",
            "take it out there first",
        )
        # Read now: the class after the edit has no such port to read.
        order = _class_statements(self.module)
        words = [
            (order.index(owner), self._decorator_words(cls if owner in unsure else owner, portName))
            for owner in (cls, *heirs, *unsure)
        ]
        dropped: dict[int, cst.CSTNode] = {}
        emptied: list[tuple[str, cst.CSTNode]] = []
        for owner in (cls, *heirs):
            actions = self._action_port_mentions(owner, portName)
            if actions:
                action_name, keyword_name, key = actions[0]
                line = self._line_of(key)
                verb = "read" if keyword_name == "consumes" else "written"
                of = "" if owner is cls else f" (the port of {owner.name.value})"
                raise RewriteError(
                    message=(
                        f"port '{portName}' of '{entityType}'{of} is {verb} "
                        f"by action '{action_name}'"
                        f"{f' (line {line})' if line else ''}: take it out of the action first"
                    ),
                    diagnostic={"code": "port_in_use", "entityType": entityType, "portName": portName, "action": action_name},
                )
            dropped.update(self._decorator_without(owner, portName, emptied))
        uses = self._port_uses_with_heirs(entityType, heirs, usedIn)
        on_nodes = self._node_words(cls, heirs, unsure, portName, usedIn, uses)
        found = on_nodes()
        self._refuse_port_on_nodes(found.words, portName, entityType=entityType)
        self._refuse_unfollowed_uses(
            uses,
            portName,
            "delete",
            "take it out there first",
            read=found.read,
            entityType=entityType,
        )
        self._refuse_unsure_instances(
            entityType, unsure, portName, "deletion", "take it out there first"
        )
        self._refuse_subclasses_elsewhere(
            uses, entityType, portName, "deletion", "take it out there first"
        )
        ports_cls = self._ports_class(cls)
        assert ports_cls is not None
        kept: list[cst.BaseStatement] = []
        for line_stmt in ports_cls.body.body:
            if isinstance(line_stmt, cst.SimpleStatementLine):
                smalls = [
                    small for small in line_stmt.body
                    if not (
                        isinstance(small, (cst.Assign, cst.AnnAssign))
                        and any(
                            isinstance(t, cst.Name) and t.value == portName
                            for t in ([x.target for x in small.targets] if isinstance(small, cst.Assign) else [small.target])
                        )
                    )
                ]
                if not smalls:
                    continue
                if len(smalls) != len(line_stmt.body):
                    line_stmt = line_stmt.with_changes(body=smalls)
            if isinstance(line_stmt, cst.BaseStatement):
                kept.append(line_stmt)
        new_ports = ports_cls.with_changes(
            body=ports_cls.body.with_changes(body=kept or [cst.SimpleStatementLine([cst.Pass()])])
        )
        # Its role goes with it: a role names an image input, and one that
        # names no port is refused by the decorator. A template that names
        # the port is the user's text, and is left to them (the reply says
        # what the decorator says of the class, `_check_agent_edits`).
        replacements: dict[int, cst.CSTNode] = {id(ports_cls): new_ports, **dropped}
        for owner in (cls, *heirs):
            replacements.update(self._roles_without(owner, portName))
        edit = _ReplaceNodes(replacements)
        updated = self.module.visit(edit)
        if edit.done != len(replacements):
            raise RewriteError(
                message="internal: the edited definition is no longer in the module",
                diagnostic={"file": self.file_path, "code": "internal_error"},
            )
        self._set_module(updated)
        sure = {order.index(owner) for owner in (cls, *heirs)}
        self._warn_of_words_left(entityType, portName, words, sure, emptied, uses)
        if found.words:  # said by the lines of the file as it is now
            self.warnings += self._said_of_nodes(on_nodes().words, entityType, portName)

    @_checks_agents
    def reorder_entity_ports(
        self,
        *,
        entity: str | None = None,
        entityType: str | None = None,
        order: Any = None,
    ) -> None:
        """Put the ports of `entity` in `order` (its port names, each once),
        the order a diagram draws them in: the lines of its `class Ports`
        for a class (a task, an agent, a workflow written as a class), the
        entries of its decorator's `inputs=` and `outputs=` dicts for a
        `@workflow def`, each dict in the order its names have in `order`.

        A port's line keeps its comments, the ones above it and the one
        after it; every other line of `class Ports` (a docstring, a blank
        line) stays where it is. In a dict the commas and the line breaks
        stay where they are and each entry keeps the comment after it.
        Nothing else of the file changes; an order the ports already have
        changes nothing at all."""
        name = str(entity if entity is not None else entityType or "")
        names = self._port_order_names(order, name)
        cls = self._class_def(name)
        if cls is not None:
            self._reorder_class_ports(cls, name, names)
            return
        fns = self._workflow_defs_named(name)
        if not fns:
            raise RewriteError(
                message=f"no class or @workflow '{name}' in {Path(self.file_path).name}",
                diagnostic={"code": "definition_not_found", "entityType": name, "file": self.file_path},
            )
        if len(fns) > 1:
            raise RewriteError(
                message=f"{len(fns)} @workflow defs are named '{name}' in {Path(self.file_path).name}: which one is meant is not known",
                diagnostic={"code": "ambiguous_definition", "entityType": name, "file": self.file_path},
            )
        self._reorder_workflow_ports(fns[0], name, names)

    @staticmethod
    def _port_order_names(order: Any, entity: str) -> list[str]:
        if not isinstance(order, list) or not all(isinstance(n, str) for n in order):
            raise RewriteError(
                message=f"the port order of '{entity}' must be a list of port names",
                diagnostic={"code": "invalid_port_order", "entityType": entity},
            )
        twice = sorted({n for n in order if order.count(n) > 1})
        if twice:
            raise RewriteError(
                message=f"the port order of '{entity}' names {', '.join(map(repr, twice))} more than once",
                diagnostic={"code": "invalid_port_order", "entityType": entity, "repeated": twice},
            )
        return list(order)

    @staticmethod
    def _refuse_other_ports(entity: str, declared: list[str], names: list[str]) -> None:
        missing = [n for n in declared if n not in names]
        unknown = [n for n in names if n not in declared]
        if missing or unknown:
            said = []
            if missing:
                said.append(f"leaves out {', '.join(map(repr, missing))}")
            if unknown:
                said.append(f"names {', '.join(map(repr, unknown))}, which it does not have")
            raise RewriteError(
                message=f"the port order of '{entity}' {' and '.join(said)}",
                diagnostic={"code": "port_order_mismatch", "entityType": entity, "missing": missing, "unknown": unknown},
            )

    def _reorder_class_ports(self, cls: cst.ClassDef, entity: str, names: list[str]) -> None:
        ports_cls = self._ports_class(cls)
        body = list(ports_cls.body.body) if ports_cls is not None else []
        line_of: dict[str, int] = {}
        declared: list[str] = []
        for index, stmt in enumerate(body):
            if not isinstance(stmt, cst.SimpleStatementLine):
                continue
            ports = [name for small in stmt.body for name in _port_statement_names(small)]
            if not ports:
                continue
            line = self._line_of(stmt)
            where = f" (line {line})" if line else ""
            if len(ports) > 1 or len(stmt.body) > 1:
                shared = ", ".join(map(repr, ports))
                raise RewriteError(
                    message=(
                        f"port{'s' if len(ports) > 1 else ''} {shared} of '{entity}' share{'' if len(ports) > 1 else 's'} "
                        f"a line{where}, so {'they' if len(ports) > 1 else 'it'} cannot be put in another order: "
                        "write each port on a line of its own"
                    ),
                    diagnostic={"code": "ports_share_a_line", "entityType": entity, "ports": ports},
                )
            if ports[0] in line_of:
                raise RewriteError(
                    message=f"port {ports[0]!r} of '{entity}' is declared twice{where}: which line is meant is not known",
                    diagnostic={"code": "port_declared_twice", "entityType": entity, "port": ports[0]},
                )
            line_of[ports[0]] = index
            declared.append(ports[0])
        self._refuse_other_ports(entity, declared, names)
        if ports_cls is None or names == declared:
            return
        reordered = list(body)
        for slot, port in zip(sorted(line_of.values()), names):
            moved, here = body[line_of[port]], body[slot]
            assert isinstance(moved, cst.SimpleStatementLine) and isinstance(here, cst.SimpleStatementLine)
            reordered[slot] = _moved_line(moved, here)
            for below in reordered[:slot]:
                # `Input = In`, which reads the port above it.
                for small in below.body if isinstance(below, cst.SimpleStatementLine) else ():
                    read = getattr(small, "value", None)
                    if isinstance(read, cst.Name) and read.value == _port_attribute(moved):
                        raise RewriteError(
                            message=(
                                f"port {port!r} of '{entity}' has a second name in its Ports, "
                                "on a line that must stay below it: move both in the file"
                            ),
                            diagnostic={
                                "code": "ports_share_a_line",
                                "entityType": entity,
                                "ports": [port],
                            },
                        )
        self._replace_node(ports_cls, ports_cls.with_changes(body=ports_cls.body.with_changes(body=reordered)))

    def _reorder_workflow_ports(self, fn: cst.FunctionDef, entity: str, names: list[str]) -> None:
        declared = self._workflow_port_names(fn)
        self._refuse_other_ports(entity, [*declared["inputs"], *[n for n in declared["outputs"] if n not in declared["inputs"]]], names)
        decorator = self._workflow_decorator(fn)
        if decorator is None or not isinstance(decorator[1].decorator, cst.Call):
            return
        call = decorator[1].decorator
        args = list(call.args)
        changed = False
        for at, arg in enumerate(args):
            if arg.keyword is None or arg.keyword.value not in declared or not isinstance(arg.value, cst.Dict):
                continue
            mapping = arg.value
            own = declared[arg.keyword.value]
            wanted = [n for n in names if n in own]
            if wanted == own:
                continue
            args[at] = arg.with_changes(value=_reordered_dict(mapping, wanted, entity))
            changed = True
        if changed:
            self._replace_node(fn, self._with_workflow_decorator(fn, call.with_changes(args=args)))

    def _refuse_unknown_end(self, expr: str, workflow: str | None, *, by_port: bool) -> None:
        """Refuse the end `expr` of a new connection of `workflow` whose node
        no line can name (`end_refusal`)."""
        refusal = self.end_refusal(expr, workflow, by_port=by_port)
        if refusal is not None:
            code, message, details = refusal
            raise RewriteError(message=message, diagnostic={"code": code, "details": details})

    def end_refusal(
        self, expr: str, workflow: str | None, *, by_port: bool = False
    ) -> tuple[str, str, dict[str, Any]] | None:
        """The refusal of the end `expr` (`node.port`) of a new connection of
        `workflow` when its body binds the name nowhere. A name it binds in
        any form (`x, y = pair()`, `case x:`, an alias) is not refused: the
        drawing is the runtime's, which has the node whether this reading
        sees it or not. An end written as an expression is refused too where
        the name is known to hold no node; one given `by_port` comes from the
        drawing, which has none for it."""
        name, dot, _port = plain_end_text(expr).partition(".")
        name = name.strip()
        if not dot or not name.isidentifier():
            return None  # a workflow's own port, or a node made in the call
        fn, _ = self._get_workflow_body(workflow)
        bound = name in locals_of(fn) or name in _declared_outer(self.module)
        if bound and (by_port or not self._makes_no_node(fn, name, workflow, values=True)):
            return None
        drawn = name in self.instance_types(workflow=workflow)
        if bound:
            return None if drawn else unknown_node_refusal(name, expr)
        return unknown_node_refusal(name, expr, *self._call_making(fn, name, drawn=drawn))

    def _call_making(
        self, fn: cst.FunctionDef, name: str, *, drawn: bool
    ) -> tuple[str | None, str | None]:
        """The call of workflow `fn`, or of a function of this file it calls,
        that makes the node the runtime names `name` (`graph.register_actor`:
        the class's name in lower case, numbered) because no line names it, as
        a line that names it would write the call, and the name it lost. A
        call that is given a name (`a = Take()`) is none, unless another line,
        or another turn of its loop, binds the name again, or the static
        reading draws `name` (`drawn`)."""
        engine = self
        found: list[cst.Call] = []
        called: set[str] = set()
        lost: list[tuple[cst.BaseExpression, str]] = []
        again = bound_again_in(fn.body)
        outer = _declared_outer(fn)

        class _Calls(cst.CSTVisitor):
            def __init__(self) -> None:
                self.named: list[cst.BaseExpression] = []
                self.loops = 0

            def _name(self, target: cst.BaseExpression, value: cst.BaseExpression) -> None:
                if not isinstance(target, cst.Name) or target.value in outer:
                    return
                if target.value in again or self.loops:
                    lost.append((value, target.value))
                else:
                    self.named.append(value)

            def on_visit(self, node: cst.CSTNode) -> bool:
                self.loops += isinstance(node, (cst.For, cst.While))
                return super().on_visit(node)

            def on_leave(self, original_node: cst.CSTNode) -> None:
                self.loops -= isinstance(original_node, (cst.For, cst.While))
                super().on_leave(original_node)

            def visit_Assign(self, node: cst.Assign) -> None:
                for target in node.targets:
                    self._name(target.target, node.value)

            def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
                if node.value is not None:
                    self._name(node.target, node.value)

            def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
                self._name(node.target, node.value)

            def visit_Call(self, node: cst.Call) -> None:
                callee = _dotted_name(node.func)
                last = callee.rpartition(".")[2]
                if callee:
                    called.add(callee)
                base, _, number = name.rpartition("_")
                if not last or last.lower() not in (name, base if number.isdigit() else name):
                    return
                if not drawn and any(node is value for value in self.named):
                    return
                if engine._call_makes_node(callee)[0] is not False:
                    found.append(node)

        fn.visit(_Calls())
        for stmt in self.module.body:
            if found:
                break
            if isinstance(stmt, cst.FunctionDef) and stmt.name.value in called:
                stmt.visit(_Calls())
        if not found:
            return None, None
        names = {id(value): given for value, given in lost}
        # One the code names nowhere is the one meant, where there is one.
        call = next((call for call in found if id(call) not in names), found[0])
        made_by = f"{_dotted_name(call.func)}({'...' if call.args else ''})"
        return made_by, names.get(id(call))

    def _refuse_no_node(self, fn: cst.FunctionDef, name: str, workflow: str | None) -> None:
        """Refuse an edit that names what makes no node (`_makes_no_node`): no
        reading draws it, so it is an unknown node, in the words `connect`
        says."""
        if self._makes_no_node(fn, name, workflow):
            raise RewriteError(
                message=f"unknown node: {name}",
                diagnostic={"code": "node_not_found", "name": name},
            )

    def _makes_no_node(
        self, fn: cst.FunctionDef, name: str, workflow: str | None, *, values: bool = False
    ) -> bool:
        """Whether the body binds `name` only to calls known to make no node
        (`len(...)`, `Path(...)`, a plain class), or, with `values`, to those
        and to what is written as a value (`5`, `"a"`, `[a, b]`)."""
        calls: list[cst.Call] = []
        written = False
        other = False

        class _Bound(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_ClassDef(self, node: cst.ClassDef) -> bool:
                return False

            def _value(self, target: cst.BaseExpression, value: cst.BaseExpression | None) -> None:
                nonlocal other, written
                if not (isinstance(target, cst.Name) and target.value == name):
                    if name in _target_names(target):
                        other = True
                    return
                if isinstance(value, cst.Call):
                    calls.append(value)
                elif values and isinstance(value, _WRITTEN_VALUES):
                    written = True
                else:
                    other = True

            def visit_Assign(self, node: cst.Assign) -> None:
                for target in node.targets:
                    self._value(target.target, node.value)

            def visit_AnnAssign(self, node: cst.AnnAssign) -> None:
                self._value(node.target, node.value)

            def visit_NamedExpr(self, node: cst.NamedExpr) -> None:
                self._value(node.target, node.value)

            def visit_AugAssign(self, node: cst.AugAssign) -> None:
                self._value(node.target, None)

            def visit_For(self, node: cst.For) -> None:
                self._value(node.target, None)

        fn.visit(_Bound())
        if other or not (calls or written):
            return False
        if any(
            self._call_makes_node(self._resolve_expr_code(call.func, {}))[0] is not False
            for call in calls
        ):
            return False
        return name not in self._names_drawn(self._get_workflow_body(workflow)[0])

    def _body_assigns(self, fn: cst.FunctionDef, name: str) -> bool:
        """Whether workflow `fn`'s body binds `name` (`name = ...`): an instance."""
        found = False

        class _Assigns(cst.CSTVisitor):
            def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                return node is fn

            def visit_AssignTarget(self, node: cst.AssignTarget) -> None:
                nonlocal found
                if isinstance(node.target, cst.Name) and node.target.value == name:
                    found = True

        fn.visit(_Assigns())
        return found

    def rename_node(
        self,
        *,
        workflow: str | None = None,
        old: str,
        new: str,
        usedIn: Any = None,
        nodeId: str | None = None,
        nodeScope: str | None = None,
        nodeSource: Mapping[str, Any] | None = None,
    ) -> None:
        """Give the name `old` of the workflow's body the text `new`, or a port
        of the workflow. A name is the body's own, whatever lines give it a
        node: each of them has the new one, and those that read it. Where the
        request says which node it means (`_node_meant`), the name is the one
        its line gives, and the reply says which other nodes had it too."""
        self._ensure_identifier(new)
        fn, _ = self._get_workflow_body(workflow)
        meant = self._node_meant(fn, old, nodeId, nodeScope, nodeSource, all_of_a_name=True)
        if meant is not None:
            if new == old:
                return
            old = meant.name
        self._refuse_no_node(fn, old, workflow)
        sides = (
            set()
            if meant is not None or self._body_assigns(fn, old)
            else self._workflow_port_sides(fn, old)
        )
        if sides:
            # The diagram draws a workflow's own port as a node of its own,
            # and renames it as one. The workflows that use this one
            # (`usedIn`: their instances of it) have their ends follow.
            # The uses are found before the edit, on the module as it is;
            # the rename refuses (port_exists, port_used_by_name) before it
            # writes anything, and the uses follow only once it has.
            if new == old:
                return
            if len(sides) > 1:
                # Two nodes of the diagram, and the request names either.
                raise RewriteError(
                    message=(
                        f"'{old}' is both an input and an output of '{fn.name.value}'. "
                        "Rename the one you mean in the file, and where it is connected."
                    ),
                    diagnostic={
                        "code": "ambiguous_port",
                        "workflow": fn.name.value,
                        "port": old,
                    },
                )
            uses = self._workflow_port_uses(fn, usedIn)
            self._refuse_unfollowed_uses(uses, old, "rename", "rename it there", entityType=fn.name.value)
            self.rename_workflow_port(fn, old, new)
            for use in uses:
                use.engine.instance_port_mentions(use.workflow, use.instances, old, new, ordinal=use.ordinal)
            return
        if new == old:
            return
        # The new name is the workflow's alone: not another of its names
        # (`front = ...` twice), not one it reads (`Text = Text(...)`).
        self._refuse_taken(fn, new, self._blocks_that_bind(fn, old))
        self._refuse_shadowing(fn, new, self._instance_type_name(fn, old), renamed=old)

        others = [
            made.line
            for made in (*self._makings(fn, old), *self._makings_on_one_line(fn, old))
            if meant and made.small is not meant.small
        ]
        self._replace_node(fn, self._renamed_local(fn, old, new))
        if meant is not None and meant.copies:
            self._warn_of_more(
                f"Line {meant.line} makes every copy of this node, so all of them are renamed.",
                meant.line,
            )
        for line in others:
            self._warn_of_more(
                f"Line {line} makes another node named '{old}': it has the new name too.", line
            )

    def _renamed_local(self, fn: cst.FunctionDef, old: str, new: str) -> cst.FunctionDef:
        """Workflow `fn` with its local `old` named `new` wherever Python
        reads it as that local: every binding of it in `fn`'s own scope and
        every read of one, the function's closures included. Not a word
        that only spells it (`x.old`, `f(old=...)`, a string), nor a nested
        scope's own `old` (a comprehension's variable). Refused where a use
        cannot be followed: `old` bound by a definition or an import, read
        as a string annotation, or declared `nonlocal`/`global`."""
        from libcst.metadata import MetadataWrapper, ScopeProvider

        statements = fn.body.body if isinstance(fn.body, cst.IndentedBlock) else ()
        scopes = MetadataWrapper(self.module, unsafe_skip_copy=True).resolve(ScopeProvider)
        scope = scopes.get(statements[0]) if statements else None
        bindings = [a for a in scope.assignments[old] if a.scope is scope] if scope is not None else []
        if not bindings:
            raise RewriteError(
                message=(
                    f"'{old}' is not a name workflow '{fn.name.value}' assigns: a node made in a loop, "
                    "or under another name, is renamed in its source"
                ),
                diagnostic={"code": "node_not_found", "name": old},
            )

        def refuse(node: cst.CSTNode, how: str) -> NoReturn:
            line = self._line_of(node)
            raise RewriteError(
                message=(
                    f"'{old}' is {how}{f' at line {line}' if line else ''}, "
                    "which this rename cannot follow: rename it there"
                ),
                diagnostic={"code": "name_used_otherwise", "name": old, **({"line": line} if line else {})},
            )

        names: set[int] = set()
        for binding in bindings:
            node = getattr(binding, "node", None)
            if not isinstance(node, cst.Name):
                refuse(node if isinstance(node, cst.CSTNode) else fn, "also bound by a definition or an import")
            names.add(id(node))
            for access in binding.references:
                if not isinstance(access.node, cst.Name):
                    refuse(access.node, "read in a string")
                names.add(id(access.node))

        class _Declared(cst.CSTVisitor):
            def visit_Nonlocal(self, node: cst.Nonlocal) -> None:
                if any(item.name.value == old for item in node.names):
                    refuse(node, "declared nonlocal")

            def visit_Global(self, node: cst.Global) -> None:
                if any(item.name.value == old for item in node.names):
                    refuse(node, "declared global")

        fn.visit(_Declared())

        class _Rename(cst.CSTTransformer):
            def leave_Name(self, original_node: cst.Name, updated_node: cst.Name) -> cst.Name:
                return updated_node.with_changes(value=new) if id(original_node) in names else updated_node

        updated = fn.visit(_Rename())
        assert isinstance(updated, cst.FunctionDef)
        return updated

    @_checks_agents
    def rename_port(
        self,
        *,
        entity: str,
        portDirection: str | None = None,
        portName: str | None = None,
        newValue: str | None = None,
        usedIn: Any = None,
        port_direction: str | None = None,
        port_name: str | None = None,
        new_value: str | None = None,
    ) -> None:
        """Rename port `portName` of class `entity` to `newValue`: its
        `class Ports` entry, the actions' `consumes` / `produces` keys and
        the keys of the dicts they return, what the class's own ``@agent``
        says of it where the rewrite reads it (`_generation_strings`: its
        key in ``options["roles"]``, its placeholders ``{in.<port>}`` or
        ``{out.<port>}`` in the templates), the same placeholders in the
        command of its own ``@tool`` and ``{input_<port>}`` in what checks its
        agent's outputs, its word in the ``inputs`` of its own ``@viewer`` or
        ``@streamblocks`` (`_texts_renamed`), the same in the decorator of each
        class of this file that has the port as its own (`_port_holders`),
        and every mention of it on an instance of the class or of such a
        subclass in this file's workflows, and on an instance of the class in
        those the IDE names (`usedIn`, in other files too). Refused, leaving
        every file as it is, where a mention cannot be followed: a string of
        the class or of such a subclass that is the port's name anywhere else,
        a string or an instance of a class that may have the port, a string of
        a subclass of the class in a file the IDE names, a part of a tool's
        command, of a check or of a viewer's inputs that the file computes and
        that may name the port; for a name such a subclass has as a port or as a role
        (`port_exists`); and for a name the class's `Ports` reads below the
        port (`name_shadows`)."""
        old = str(portName if portName is not None else port_name or "")
        new = str(newValue if newValue is not None else new_value or "").strip()
        direction = str(portDirection if portDirection is not None else port_direction or "")
        self._ensure_identifier(new)
        cls = self._require_class(entity)
        ports = self._class_port_names(cls)
        self._refuse_named_port(cls, old, direction, "rename")
        if old not in ports:
            raise RewriteError(
                message=f"'{entity}' has no port '{old}'",
                diagnostic={"code": "port_not_found", "entityType": entity, "port": old},
            )
        if new == old:
            return
        if new in ports:
            raise RewriteError(
                message=f"'{entity}' has a port '{new}' already",
                diagnostic={"code": "port_exists", "entityType": entity, "port": new},
            )
        self._refuse_port_shadowing(cls, new, old)
        self._refuse_port_read_in_ports(cls, old, "rename")
        heirs, unsure = self._port_holders(cls, old)
        self._refuse_name_taken_by_heirs(cls, heirs, old, new)
        uses = self._port_uses_with_heirs(entity, heirs, usedIn)
        found = self._node_words(cls, heirs, unsure, old, usedIn, uses)()
        self._refuse_unfollowed_uses(
            uses, old, "rename", "rename it there", read=found.read, entityType=entity
        )
        self._refuse_unsure_instances(entity, unsure, old, "rename", "rename it there")
        # A tool's command says the attribute the rename changes, or the
        # port's name, which stays.
        words = self._decorator_words(cls, old, renamed=True)
        self._refuse_subclasses_elsewhere(uses, entity, old, "rename", "rename it there", words)
        for other in unsure:
            self._refuse_named(cls, other, old, self._texts_naming(other, words))
        # What the class's @agent says of the port, and the @agent of each
        # class of this file that has the port as its own (`_port_holders`),
        # renamed with it: a role names an input; a placeholder names a port
        # of its side.
        probe = _PortBaseTransformer(cls, direction, old)
        ports_class = self._ports_class(cls)
        sides = {
            probe._direction_of(small)
            for line in (ports_class.body.body if ports_class is not None else [])
            if isinstance(line, cst.SimpleStatementLine)
            for small in line.body
            if id(small) in probe._chosen
        }
        for side in ("in", "out"):
            if side in sides or not sides <= {"in", "out"} and side == port_side_by_name(new):
                self._refuse_shown_name(cls, new, side, old)
        # A port of no stated side is read as either.
        kinds = tuple(kind for kind in ("in", "out") if kind in sides or not sides <= {"in", "out"})
        followed: dict[int, cst.CSTNode] = {}
        for owner in (cls, *heirs):
            roles, templates = self._generation_strings(owner, old)
            if "in" in kinds:
                for _roles, role in roles:
                    key = role.key
                    assert isinstance(key, cst.SimpleString)
                    renamed_key = f"{key.prefix}{key.quote}{new}{key.quote}"
                    followed[id(key)] = key.with_changes(value=renamed_key)
            for string in templates:
                renamed_string = _placeholders_renamed(string, kinds, old, new)
                if renamed_string is not None:
                    followed[id(string)] = renamed_string
            followed.update(self._texts_renamed(cls, owner, old, new))
        said = self._said_of_nodes(found.words, entity, old, new)
        elsewhere: dict[int, tuple[RewriteEngine, dict[int, cst.CSTNode]]] = {}
        for engine, on_node in found.words:
            if not on_node.ours or on_node.word is None:
                continue
            renamed_word: cst.CSTNode = (
                on_node.word.with_changes(value=new)
                if isinstance(on_node.word, cst.Name)
                else _quoted_like(on_node.word, new)
            )
            words_of = elsewhere.setdefault(id(engine), (engine, {}))[1]
            words_of[id(on_node.word)] = renamed_word
        followed.update(elsewhere.pop(id(self), (self, {}))[1])
        # Any other string of the class, of a class that has the port as its
        # own (an action's key there is not renamed), or of one that may
        # have it, may name it.
        self._refuse_strings_naming(
            cls,
            [
                *((cls, found) for found in self._class_string_mentions(cls, old)),
                *self._strings_of(heirs, unsure, old),
            ],
            old,
            followed,
            "rename",
            "rename it there",
        )
        # The declaration first, found by its name (`direction` only tells
        # two of the name apart): a use renamed without it would name a port
        # the class no longer has. The strings followed are renamed in the
        # same pass.
        names_it = self._keys_of_port(cls, old)
        transformer = _PortRenameTransformer(cls, direction, old, new, followed, names_it)
        renamed = self.module.visit(transformer)
        if not transformer.found:
            raise RewriteError(
                message=f"port '{old}' of '{entity}' is not declared in its `class Ports`, so it cannot be renamed here",
                diagnostic={"code": "port_not_found", "entityType": entity, "port": old},
            )
        if transformer.replaced != len(followed):
            raise RewriteError(
                message="internal: a string the rename follows is no longer in the module",
                diagnostic={"file": self.file_path, "code": "internal_error"},
            )
        self._set_module(renamed)
        for engine, words_of in elsewhere.values():
            engine._set_module(engine.module.visit(_ReplaceNodes(words_of)))
        self.warnings += said

    def _decorated_by(self, cls: cst.ClassDef, name: str) -> list[cst.Call]:
        """The calls of wfpy's decorator `name` on class `cls`, whatever the
        file, or a module of the project it takes it from, calls it."""
        from wfpy._project_index import External

        index, file = self._project(), Path(self.file_path).resolve()
        found: list[cst.Call] = []
        for dec in cls.decorators:
            call = dec.decorator
            target = call.func if isinstance(call, cst.Call) else None
            given: str | None = None
            if isinstance(target, cst.Name):
                bound = index.binding(file, target.value)
                if bound is None:  # a star import, or none yet
                    given = target.value
                elif isinstance(bound, External) and bound.module.split(".")[0] == "wfpy":
                    given = bound.name
            elif isinstance(target, cst.Attribute) and isinstance(target.value, cst.Name):
                if index.binding(file, target.value.value) == External("wfpy", ""):
                    given = target.attr.value
            if given == name and isinstance(call, cst.Call):
                found.append(call)
        return found

    def _decorator_words(
        self, cls: cst.ClassDef, port: str, renamed: bool = False
    ) -> _DecoratorWords:
        """The words of port `port` (an attribute) of `cls` in the text of a
        decorator; for a port `renamed`, those that change: the ones that say
        `port` itself, not its name."""
        from wfpy._port_words import PortWords, words_of

        words, shown = words_of(self._project(), self.file_path, cls.name.value, port)
        if renamed:
            words, shown = (
                frozenset(word for word in one if word[1] == port) for one in (words, shown)
            )
        inputs, outputs = (
            frozenset(word for word in words if word[0] == side and word[1] is not None)
            for side in ("in", "out")
        )
        return _DecoratorWords(
            command=PortWords(words, "command"),
            check=PortWords(inputs, "check"),
            said=None if renamed else PortWords(outputs, "word"),
            shown=PortWords(shown, "word"),
        )

    def _texts_naming(self, cls: cst.ClassDef, words: _DecoratorWords) -> _PortTexts:
        """What the ``@tool``, the ``@agent``, the ``@viewer`` and the
        ``@streamblocks`` of class `cls` itself say of a port, by its
        `words`: read where the decorator writes it, and followed where the
        file computes it (`_port_words.places_named`)."""
        from wfpy._port_words import Place, places_named

        found = _PortTexts()
        file = Path(self.file_path).resolve()

        def computed(what: str, part: cst.BaseExpression, words: PortWords | None) -> None:
            if words is None or not words.words:
                return
            try:
                places = places_named(self._project(), file, self._as_ast(part), words)
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                places = [Place(file, self._line_of(part) or 0, None)]
            found.places.extend((what, place) for place in places)

        def read(what: str, part: cst.BaseExpression, words: PortWords) -> None:
            """A string of a command, or of the arguments of a check."""
            text = _string_constant(part)
            word = words.named_in(text) if text is not None else None
            if text is None:
                computed(what, part, words)
            elif word is not None:
                found.written.append((what, part, word))

        command, check_words, said, shown = words
        for part in self._command_parts(cls):
            read("the command", part, command)

        def named(what: str, display: _Entries, element: Any, words: PortWords | None) -> None:
            word = _entry_word(element)
            text = _string_constant(word)
            if text is None or not isinstance(element, (cst.DictElement, cst.Element)):
                computed(what, word, words)
            elif words is not None and words.named_in(text) is not None:
                found.entries.append((what, display, element, text))

        def setting(what: str, part: cst.BaseExpression) -> None:
            """What the file computes of a setting that checks the outputs."""
            computed(what, part, said)
            if what == "output_validators":
                computed("a check", part, check_words)

        def entry_of_a_check(what: str, entry: Any) -> None:
            key = _string_constant(entry.key) if isinstance(entry, cst.DictElement) else None
            value = entry.value
            listed = value.elements if isinstance(value, (cst.List, cst.Tuple)) else None
            if key is None:
                setting(what, value)
            elif key == "ports":
                if listed is None:
                    computed(what, value, said)
                for port in listed or ():
                    named(what, value, port, said)
            elif key == "args" and what == "output_validators":
                if listed is None:
                    computed("a check", value, check_words)
                for part in listed or ():
                    read("a check", part.value, check_words)

        for call in self._decorated_by(cls, "agent"):
            for arg in call.args:
                if arg.star == "**":
                    computed("the @agent", arg.value, said)
                    computed("the @agent", arg.value, check_words)
                if arg.keyword is None:
                    continue
                what = _decorator_arg_key("agent", arg.keyword.value)
                if what == "mock_outputs" and isinstance(arg.value, cst.Dict):
                    for entry in arg.value.elements:
                        named(what, arg.value, entry, said)
                elif what == "mock_outputs":
                    computed(what, arg.value, said)
                elif what in ("output_validators", "lsp_servers"):
                    if not isinstance(arg.value, (cst.List, cst.Tuple)):
                        setting(what, arg.value)
                        continue
                    for check in arg.value.elements:
                        if not isinstance(check.value, cst.Dict):
                            setting(what, check.value)
                            continue
                        for entry in check.value.elements:
                            entry_of_a_check(what, entry)
        for name in ("viewer", "streamblocks"):
            for call in self._decorated_by(cls, name):
                for arg in call.args:
                    if arg.star == "**":
                        computed(f"the @{name}", arg.value, shown)
                    elif arg.keyword is None or arg.keyword.value != "inputs":
                        continue
                    elif isinstance(arg.value, (cst.List, cst.Tuple)):
                        for item in arg.value.elements:
                            named("inputs", arg.value, item, shown)
                    else:
                        computed("inputs", arg.value, shown)
        return found

    def _command_parts(self, cls: cst.ClassDef) -> list[cst.BaseExpression]:
        """The expressions the command of `cls`'s own ``@tool`` is written
        as: its ``cmd``, each item of its ``args``, and any ``**`` that may
        give either."""
        parts: list[cst.BaseExpression] = []
        for call in self._decorated_by(cls, "tool"):
            for arg in call.args:
                keyword_name = arg.keyword.value if arg.keyword is not None else None
                if keyword_name == "args" and isinstance(arg.value, (cst.List, cst.Tuple)):
                    parts.extend(element.value for element in arg.value.elements)
                elif arg.star == "**" or keyword_name in ("cmd", "args"):
                    parts.append(arg.value)
        return parts

    def _as_ast(self, node: cst.BaseExpression) -> ast.expr:
        """`node`, an expression of this module, as Python's own tree, on the
        lines it is written on."""
        tree = _ast_parse(f"(\n{self.module.code_for_node(node)}\n)")
        ast.increment_lineno(tree, (self._line_of(node) or 1) - 2)
        statement = tree.body[0]
        assert isinstance(statement, ast.Expr)
        return statement.value

    def _refuse_named(
        self, cls: cst.ClassDef, owner: cst.ClassDef, port: str, texts: _PortTexts
    ) -> None:
        """Refuse a rename of port `port` of `cls` while a text of `texts`, of
        the decorator of class `owner` of this file, names it where the
        rename does not change it, or may name it."""
        entity, holder = cls.name.value, owner.name.value
        elsewhere = cls not in _class_statements(self.module)
        for what, place in self._places_of(texts):
            where = f"line {place.line}{self._file_said(place, elsewhere)}"
            if place.text is None:
                message = (
                    f"port '{port}' of '{entity}' cannot be renamed here: {where} computes a part "
                    f"of {what} of '{holder}', and wfpy cannot tell whether it names the port. "
                    "Write that part out first"
                )
            else:
                message = (
                    f"port '{port}' of '{entity}' is named in {what} of '{holder}' at {where}: "
                    "change it there first"
                )
            raise RewriteError(
                message=message,
                diagnostic={
                    "code": "port_used_by_name",
                    "entityType": entity,
                    "port": port,
                    "line": place.line,
                    **({"class": holder} if owner is not cls else {}),
                    **({"file": str(place.file)} if self._file_said(place, elsewhere) else {}),
                },
            )

    def _places_of(self, texts: _PortTexts) -> list[tuple[str, Place]]:
        """Where each of `texts` is, those the decorator writes first."""
        from wfpy._port_words import Place

        here = Path(self.file_path).resolve()
        written = [
            *texts.written,
            *((what, _entry_word(entry), word) for what, _display, entry, word in texts.entries),
        ]
        return [
            *((what, Place(here, self._line_of(node) or 0, word)) for what, node, word in written),
            *texts.places,
        ]

    def _file_said(self, place: Place, elsewhere: bool) -> str:
        """The file of `place` as a message says it after its line, nothing
        for the file the edit is made in (this one, unless `elsewhere`)."""
        if elsewhere or place.file != Path(self.file_path).resolve():
            return f" of {place.file.name}"
        return ""

    def _decorator_without(
        self, owner: cst.ClassDef, port: str, emptied: list[tuple[str, cst.CSTNode]]
    ) -> dict[int, cst.CSTNode]:
        """The displays of `owner`'s own decorator without the entries that
        name its port `port`: its key in ``mock_outputs``, its word in the
        ``ports`` of what checks an agent's outputs and in the ``inputs`` of
        a viewer or a design. By the `id` of the display each replaces. Each
        list of ``ports`` left with none is added to `emptied`, with the
        class: a check without one reads every File output."""
        entries = self._texts_naming(owner, self._decorator_words(owner, port)).entries
        without: dict[int, cst.CSTNode] = {}
        for what, display in {id(one[1]): one[:2] for one in entries}.values():
            gone = [entry for _what, held, entry, _word in entries if held is display]
            left = without[id(display)] = _without_elements(display, gone)
            if what in ("output_validators", "lsp_servers") and not left.elements:
                emptied.append((owner.name.value, left))
        return without

    def _warn_of_words_left(
        self,
        entity: str,
        port: str,
        words: list[tuple[int, _DecoratorWords]],
        sure: set[int],
        emptied: list[tuple[str, cst.CSTNode]],
        uses: list[_Use],
    ) -> None:
        """Say in the reply each place where the text of a decorator still
        names port `port`, which is deleted from class `entity`, or may: of
        the classes of this file by their order in it, each with the `words`
        it had for the port, and of the subclasses of `entity` in the files
        the IDE names (`uses`). `sure` are those known to have had it. And
        each check left with no port (`emptied`). The lines are the edited
        file's."""
        classes = _class_statements(self.module)
        holders = [(self, classes[at], had, at in sure) for at, had in words]
        for engine in {id(use.engine): use.engine for use in uses}.values():
            if engine is not self:
                engine._project().use_text(self.file_path, self.module.code)
                holders += [
                    (engine, other, words[0][1], True)
                    for other in engine._subclasses_of_import(entity)
                ]
        said: list[tuple[str, int, str, str]] = []
        for engine, owner, had, known in holders:
            holder = owner.name.value
            for what, place in engine._places_of(engine._texts_naming(owner, had)):
                where = f"on line {place.line}{engine._file_said(place, engine is not self)}"
                said.append(
                    (
                        str(place.file),
                        place.line,
                        holder,
                        _word_left(what, holder, port, place.text, where, "" if known else entity),
                    )
                )
        for holder, node in emptied:
            line = self._line_of(node) or 0
            message = (
                f"A check of '{holder}' now reads every File output, on line {line}: its only "
                f"port was '{port}'. Name another port there, or take the check out."
            )
            said.append((str(Path(self.file_path).resolve()), line, holder, message))
        here = str(Path(self.file_path).resolve())
        for file, line, holder, message in sorted(
            dict.fromkeys(said), key=lambda one: (one[0] != here, one[0], one[1])
        ):
            self.warnings.append(
                {
                    "code": "deleted_port_named",
                    "entity": holder,
                    "port": port,
                    "line": line,
                    **({"file": file} if file != here else {}),
                    "message": message,
                }
            )

    def _texts_renamed(
        self, cls: cst.ClassDef, owner: cst.ClassDef, old: str, new: str
    ) -> dict[int, cst.CSTNode]:
        """The strings of the command of `owner`'s own ``@tool``, of the
        ``args`` of what checks the outputs of its ``@agent``, and of the
        ``inputs`` of its ``@viewer`` or ``@streamblocks``, that name port
        `old`, which `owner` has as `cls` has it, naming `new`: by the `id`
        of the string each replaces. Refused where one names it, or may, in a
        way this does not rename."""
        words = self._decorator_words(owner, old, renamed=True)
        texts = self._texts_naming(owner, words)
        in_command = {f"{{{s}.{old}}}": f"{{{s}.{new}}}" for s, _word in words.command.words}
        in_check = {f"{{input_{old}}}": f"{{input_{new}}}"}
        renamed: dict[int, cst.CSTNode] = {}
        found: list[tuple[list[Any], Any, cst.BaseExpression, PortWords, dict[str, str]]] = [
            *(
                (texts.written, one, one[1], words.command, in_command)
                if one[0] == "the command"
                else (texts.written, one, one[1], words.check, in_check)
                for one in texts.written
            ),
            *(
                (texts.entries, one, _entry_word(one[2]), words.shown, {old: new})
                for one in texts.entries
            ),
        ]
        for held, one, part, read, swapped in found:
            leaves = _string_leaves(part)
            for leaf in leaves:
                string = _with_words(leaf, swapped)
                if string is not None:
                    renamed[id(leaf)] = string
            text = "".join(_string_value(renamed.get(id(leaf), leaf)) or "" for leaf in leaves)
            if leaves and read.named_in(text) is None:
                held.remove(one)
        self._refuse_named(cls, owner, old, texts)
        return renamed

    def _generation_strings(
        self, cls: cst.ClassDef, port: str
    ) -> tuple[list[tuple[cst.Dict, cst.DictElement]], list[cst.SimpleString]]:
        """What class `cls`'s own ``@agent`` writes of its port `port`, when
        the decorator is wfpy's as the file writes it and names a generation
        transport by a string, the one decorator that reads them: the
        entries of ``options["roles"]`` whose key is the string `port`, each
        with the dict it is in, and the strings its templates are written as
        (``prompt``, ``options["negative_prompt"]``). Read where they are
        literals the rewrite reads; an f-string, a name, a call, options the
        file computes are not, and a rename or a deletion does not follow
        them."""
        from wfpy._generation_runtime import generation_transport

        call = next(
            (
                dec.decorator
                for dec in cls.decorators
                if _decorator_name(dec) == "agent"
                and self._wfpy_decorator_keywords(dec.decorator) is not None
            ),
            None,
        )
        if not isinstance(call, cst.Call):
            return [], []
        given = {arg.keyword.value: arg.value for arg in call.args if arg.keyword is not None}
        transport = _string_value(given.get("transport"))
        if transport is None or generation_transport(transport) is None:
            return [], []
        roles: list[tuple[cst.Dict, cst.DictElement]] = []
        templates = _string_leaves(given.get("prompt"))
        options = given.get("options")
        for entry in options.elements if isinstance(options, cst.Dict) else []:
            if not isinstance(entry, cst.DictElement):
                continue
            key = _string_value(entry.key)
            if key == "negative_prompt":
                templates.extend(_string_leaves(entry.value))
            elif key == "roles" and isinstance(entry.value, cst.Dict):
                roles.extend(
                    (entry.value, role)
                    for role in entry.value.elements
                    if isinstance(role, cst.DictElement) and _string_value(role.key) == port
                )
        return roles, templates

    def _roles_without(self, cls: cst.ClassDef, port: str) -> dict[int, cst.CSTNode]:
        """The dicts of ``options["roles"]`` of class `cls`'s own ``@agent``
        (`_generation_strings`) without the entry of port `port`, laid out
        and commented as they were (`_without_entry`), by the `id` of each
        dict they replace."""
        return {
            id(roles): _without_entry(roles, port)
            for roles, _entry in self._generation_strings(cls, port)[0]
        }

    def _class_string_mentions(self, cls: cst.ClassDef, port: str) -> list[cst.SimpleString]:
        """Strings `"port"` of class `cls` a rename does not follow: every
        one but its actions' `consumes` / `produces` keys and the keys of
        the dicts they return, which it does, and those that cannot be a
        port's name (a docstring, a keyword's value: `direction="out"`). A
        `getattr(self, "port")`, a key of a subscript, a variable (`key =
        "port"; return {key: ...}`) each may reach one."""
        followed: set[int] = set()
        for stmt in cls.body.body:
            if not isinstance(stmt, cst.FunctionDef):
                continue
            is_action = any(_decorator_name(d) == "action" for d in stmt.decorators)
            for dec in stmt.decorators:
                if _decorator_name(dec) == "action" and isinstance(dec.decorator, cst.Call):
                    for arg in dec.decorator.args:
                        if arg.keyword is not None and arg.keyword.value in ("consumes", "produces") and isinstance(arg.value, cst.Dict):
                            followed.update(
                                id(el.key) for el in arg.value.elements if isinstance(el, cst.DictElement)
                            )
            if is_action:

                class _Returns(cst.CSTVisitor):
                    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
                        return node is stmt

                    def visit_Return(self, node: cst.Return) -> None:
                        if isinstance(node.value, cst.Dict):
                            followed.update(
                                id(el.key) for el in node.value.elements if isinstance(el, cst.DictElement)
                            )

                stmt.visit(_Returns())
        return [string for string in _named_strings(cls, port) if id(string) not in followed]

    @_checks_agents
    def update_port_type(
        self,
        *,
        entity: str,
        portDirection: str | None = None,
        portName: str | None = None,
        newValue: str | None = None,
        usedIn: Any = None,
        port_direction: str | None = None,
        port_name: str | None = None,
        new_value: str | None = None,
    ) -> None:
        name = str(portName if portName is not None else port_name or "")
        value = str(newValue if newValue is not None else new_value or "")
        direction = str(portDirection if portDirection is not None else port_direction or "")
        _parse_user_expression(value, f"the type of port '{name}'", subscript=True)
        cls = self._require_class(entity)
        name = self._attribute_shown(cls, name, direction)
        if name not in self._class_port_names(cls):
            raise RewriteError(
                message=f"'{entity}' has no port '{name}'",
                diagnostic={"code": "port_not_found", "entityType": entity, "port": name},
            )
        self._refuse_type_shadowed(
            cls, _parse_user_expression(value, f"the type of port '{name}'", subscript=True), name
        )
        transformer = _PortTypeTransformer(cls, direction, name, value)
        updated = self.module.visit(transformer)
        if not transformer.found:
            raise RewriteError(
                message=f"port '{name}' of '{entity}' is not written as `Port[...](...)`, so its type cannot be changed here",
                diagnostic={"code": "unsupported_port_form", "entityType": entity, "port": name},
            )
        self._set_module(updated)
        if "Any" in value:
            self._set_module(self._ensure_any_import(self.module))

    def move_node(
        self,
        *,
        workflow: str | None = None,
        name: str,
        scope: str | None = None,
        nodeId: str | None = None,
        nodeScope: str | None = None,
        nodeSource: Mapping[str, Any] | None = None,
    ) -> None:
        """Move the line that makes node `name` to where a new node goes in the
        body of the workflow, out of whatever block it is in. Where the request
        says which node it means, or the part it goes to (`scope`), its
        connections go with it: `_move_into`."""
        source_fn, _ = self._get_workflow_body(workflow)
        meant = self._node_meant(source_fn, name, nodeId, nodeScope, nodeSource)
        if meant or any(given is not None for given in (scope, nodeId, nodeScope, nodeSource)):
            meant = meant or next(iter(self._makings(source_fn, name)), None)
            if meant is not None:
                self._refuse_on_one_line(meant)
                self._refuse_no_node(source_fn, meant.name, workflow)
                twice = self._joined_twice(source_fn)
                self._move_into(source_fn, meant, scope)
                self._warn_of_two_producers(workflow, twice)
                return
        self._refuse_no_node(source_fn, name, workflow)

        class _ExtractAssign(_WorkflowBodyTransformer):
            def __init__(self) -> None:
                super().__init__(source_fn)
                self.extracted: cst.SimpleStatementLine | None = None

            def leave_SimpleStatementLine(
                self,
                original_node: cst.SimpleStatementLine,
                updated_node: cst.SimpleStatementLine,
            ) -> cst.SimpleStatementLine | cst.RemovalSentinel:
                if self.extracted is not None:
                    return updated_node
                if any(
                    m.matches(s, m.Assign(targets=[m.AssignTarget(target=m.Name(name))]))
                    for s in updated_node.body
                ):
                    self.extracted = updated_node
                    return cst.RemovalSentinel.REMOVE
                return updated_node

        extractor = _ExtractAssign()
        updated = source_fn.visit(extractor)
        if extractor.extracted is None or not isinstance(updated, cst.FunctionDef):
            for made in self._makings_on_one_line(source_fn, name):
                self._refuse_on_one_line(made)
            raise RewriteError(message=f"Node not found: {name}")
        self._replace_node(source_fn, updated)

        fn, body = self._get_workflow_body(workflow)
        moved = extractor.extracted
        values = [s.value for s in moved.body if isinstance(s, cst.Assign)]
        place = self._place(fn, [body], "node", values)
        if place is None:
            self._refuse_no_place(fn, body, values, "Not moved")
        new_stmt_body, moved = self._with_line(body.body, place[1], moved)
        self._update_function_body(fn, body.with_changes(body=new_stmt_body))
        # The connections of the node may stand above where it is now.
        self._below_their_nodes(workflow, bound_in(moved), "Not moved", "Moved")
        self._warn_in_doubt(workflow, moved, values, "Moved")

    # ── Python's own `if` and `for` ──────────────────────────────────────

    def _python_blocks(self, fn: cst.FunctionDef) -> "Blocks":
        """The `if` and `for` blocks of workflow `fn`, by the ids the drawing
        gives them (`wfpy._python_blocks`)."""
        from wfpy._python_blocks import Blocks, blocks_of
        from wfpy._unread_blocks import _function_at

        reader, line = self._unread_reader(), self._line_of(fn)
        tree = reader.index.tree(reader.file)
        function = _function_at(tree, line) if tree is not None and line else None
        if function is None:
            return Blocks(())
        return blocks_of(self.module.code, cast(Any, function), reader)

    def _block_named(
        self, fn: cst.FunctionDef, scope: str
    ) -> tuple["Block", "Part | None", cst.If | cst.For]:
        """The block of workflow `fn` that the id `scope` names, the part of it
        where the id is a part's, and the block's statement."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        for block in self._python_blocks(fn).blocks:
            part = next((part for part in block.parts if part.id == scope), None)
            if part is None and block.id != scope:
                continue
            for at in statements_in(body):
                if isinstance(at.stmt, (cst.If, cst.For)) and self._line_of(at.stmt) == block.line:
                    return block, part, at.stmt
        raise RewriteError(
            message=(
                f"This workflow has no block '{scope}' now. "
                "Draw the workflow again, then try again."
            ),
            diagnostic={"code": "scope_not_found", "scope": scope},
        )

    @staticmethod
    def _part_given(scope: str | None) -> str | None:
        """The id of a part as a request gives it; None for the workflow's own
        body, which the drawing of a run calls `scope:root`."""
        return None if scope in (None, "", "scope:root") else str(scope)

    def _suite_named(self, fn: cst.FunctionDef, scope: str | None) -> cst.IndentedBlock:
        """The lines of workflow `fn` that the part `scope` holds; those of its
        own body where no part is named."""
        scope = self._part_given(scope)
        if scope is None:
            return cst.ensure_type(fn.body, cst.IndentedBlock)
        block, part, stmt = self._block_named(fn, scope)
        if part is None:
            arms = " or ".join(f"'{arm.kind}'" for arm in block.parts)
            raise RewriteError(
                message=f"An 'if' holds its nodes in its parts. Choose one: {arms}.",
                diagnostic={"code": "scope_holds_no_nodes", "scope": scope},
            )
        suite = suite_of_part(stmt, block, part)
        if isinstance(suite, cst.IndentedBlock):
            return suite
        raise self._on_one_line(part.line, scope=scope)

    def _makings(self, fn: cst.FunctionDef, name: str) -> list[Made]:
        """Each statement of workflow `fn`'s body that gives `name` what its
        right side makes, in the order of the source."""
        return [
            Made(at, small, name, self._line_of(at.stmt))
            for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            if isinstance(at.stmt, cst.SimpleStatementLine)
            for small in at.stmt.body
            if isinstance(small, (cst.Assign, cst.AnnAssign))
            and small.value is not None
            and name in _alone_bound(small)
        ]

    def _makings_on_one_line(self, fn: cst.FunctionDef, name: str) -> list[Made]:
        """`_makings`, of the blocks that are written on the line of a header."""
        return [
            Made(at, small, name, self._line_of(small), isinstance(holder, (cst.For, cst.While)))
            for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            for holder, suite in _written_on_one_line(at.stmt)
            for small in suite.body
            if isinstance(small, (cst.Assign, cst.AnnAssign))
            and small.value is not None
            and name in _alone_bound(small)
        ]

    def _node_meant(
        self,
        fn: cst.FunctionDef,
        name: str,
        node_id: str | None,
        scope: str | None,
        source: Mapping[str, Any] | None,
        *,
        all_of_a_name: bool = False,
    ) -> Made | None:
        """The statement that made the node an edit means, where the request
        says more of it than the name it is drawn by: by the line that made it
        (`source`, the drawing's own), else by the part it is in and its name.
        A request with a `node_id` and no `scope` says that the node is in no
        block, as a drawing has it. Where the line is in another part than the
        request says, one of the two is of an older text, and the edit is
        refused: another node may have the name there. A line that is none of
        the body's own (a helper's, of this file or of another) says nothing of
        which statement is meant, and the edit goes as with no line. So it does
        for `all_of_a_name` where the line makes the node among other things
        (`a, b = A(), B()`): the name is one of the body, whatever gives it.

        Where the request says no more than the name, the node that a drawing
        calls so (`_meant_by_name`). None where one line alone gives a node that
        name, or nothing of the body has it: the edit then goes by the name.
        `all_of_a_name` is for an edit that changes each node of the name."""
        says_where = scope is not None or node_id is not None
        if source is None and not says_where:
            return self._meant_by_name(fn, name, all_of_it=all_of_a_name)
        scope = self._part_given(scope)
        if scope is not None:
            self._block_named(fn, scope)
        made: Made | None = None
        line: int | None = None
        if source is not None and self._is_in_the_body(fn, name, source):
            line = source["line"]
            try:
                made = self._made_at(fn, name, line)
                line = made.line
            except RewriteError as refused:
                among = (refused.diagnostic or {}).get("code") == "node_not_alone"
                if not (among and all_of_a_name and name in self._names_bound_in(fn)):
                    raise
        if line is not None and says_where and self._part_at(fn, line) != scope:
            raise self._drawn_otherwise(
                f"Line {line} makes '{name}' in another part of the workflow now.", name, line
            )
        if made is not None:
            return made
        if not says_where:
            return self._meant_by_name(fn, name, all_of_it=all_of_a_name)
        made = self._made_in_part(fn, name, scope, all_of_a_name)
        if made is not None and source is not None and made.at.loops:
            return dataclasses.replace(made, copies=True)  # one that a drawing has
        return made

    def _part_at(self, fn: cst.FunctionDef, line: int | None) -> str | None:
        """The id of the innermost part of workflow `fn` that holds `line`, as a
        drawing says it of a node made there; None for the body itself."""
        part = self._python_blocks(fn).at(line) if line is not None else None
        return part.id if part is not None else None

    def _made_in_part(
        self, fn: cst.FunctionDef, name: str, scope: str | None, all_of_a_name: bool
    ) -> Made | None:
        """The statement of the part `scope` of workflow `fn`, or of its own
        body, that made the node drawn as `name`. Refused where that part gives
        the name nothing, and another does. None where none of the body does (a
        port of the workflow), and where a line there gives it among others and
        no other line gives it alone: the edit then says what it can do."""

        def makings(of: str) -> list[Made]:
            return [*self._makings(fn, of), *self._makings_on_one_line(fn, of)]

        every, bound = makings(name), self._lines_that_bind(fn, name)
        numbered = _NUMBERED.fullmatch(name) if not bound else None
        if numbered is not None:  # a drawing numbers the nodes of a loop
            copies = [made for made in makings(numbered[1]) if made.copies or made.at.loops]
            every = [dataclasses.replace(made, copies=True) for made in copies]
        there = [made for made in every if self._part_at(fn, made.line) == scope]
        there = [made for made in there if isinstance(made.small.value, cst.Call)] or there
        if numbered is not None and len(there) > 1:
            raise self._made_by_several(there, name)
        if there:
            return there[-1]
        among = [line for line in bound if self._part_at(fn, line) == scope]
        if among and every and not all_of_a_name:
            raise self._made_among_others(name, among[-1])
        if not among and (every or bound):
            what = "is not made in that part of the workflow now."
            if scope is None:
                what = "is made only inside an 'if' or a 'for' now."
            raise self._drawn_otherwise(f"'{name}' {what}", name)
        return None

    def _lines_that_bind(self, fn: cst.FunctionDef, name: str) -> list[int]:
        """The lines of workflow `fn`'s body whose statement gives `name`
        something, alone or among others."""
        smalls: list[cst.CSTNode] = []
        for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock)):
            if isinstance(at.stmt, cst.SimpleStatementLine):
                smalls.append(at.stmt)
            for _holder, suite in _written_on_one_line(at.stmt):
                smalls.extend(suite.body)
        lines = [self._line_of(small) for small in smalls if name in bound_in(small)]
        return [line for line in lines if line is not None]

    @staticmethod
    def _drawn_otherwise(what: str, name: str, line: int | None = None) -> RewriteError:
        return RewriteError(
            message=f"{what} Draw the workflow again, then try again.",
            diagnostic={
                "code": "node_not_found",
                "name": name,
                **({"line": line} if line is not None else {}),
            },
        )

    def _is_in_the_body(self, fn: cst.FunctionDef, name: str, source: Mapping[str, Any]) -> bool:
        """Whether the line that `source` gives for the node drawn as `name` is
        one of workflow `fn`'s own body, and not of a function that the body
        calls or defines. Refused where a decorator hides the body from a run."""
        line, file = source.get("line"), source.get("file")
        if not isinstance(line, int) or isinstance(line, bool):
            raise RewriteError(
                message="nodeSource has no line: it is {file, line}, as the drawing gives it",
                diagnostic={"code": "parse_error"},
            )
        elsewhere = isinstance(file, str) and Path(file).is_absolute()
        elsewhere = elsewhere and Path(str(file)).resolve() != Path(self.file_path).resolve()
        body = cst.ensure_type(fn.body, cst.IndentedBlock).body
        first, last = self._positions_of(body[0]), self._positions_of(body[-1])
        if not elsewhere and first and last and first.start.line <= line <= last.end.line:
            inner = [at.stmt for at in self._statements_at(fn, line)][-1:]
            return not isinstance(next(iter(inner), None), (cst.FunctionDef, cst.ClassDef))
        numbered = _NUMBERED.fullmatch(name)
        if not {name, numbered[1] if numbered else name} & self._names_bound_in(fn).keys():
            self._refuse_hidden_by_a_decorator(fn, name, line, elsewhere)
        return False

    def _statements_at(self, fn: cst.FunctionDef, line: int) -> list[At]:
        """The statements of workflow `fn`'s body that `line` is on, each in the
        one before it."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        return [at for at in statements_in(body) if self._is_on(at.stmt, line)]

    def _made_at(self, fn: cst.FunctionDef, name: str, line: int) -> Made:
        """The statement at `line`, of workflow `fn`'s body, which made the node
        drawn as `name`. A copy that a loop made, and a node whose name was given
        to another one since, are drawn by another name than the line gives."""
        here = next(reversed(self._statements_at(fn, line)), None)
        if here is None:
            raise self._drawn_otherwise(f"Line {line} does not make '{name}' now.", name, line)
        stmt, smalls, copies = here.stmt, list[cst.BaseSmallStatement](), bool(here.loops)
        if isinstance(stmt, cst.SimpleStatementLine):
            smalls = list(stmt.body)
        for holder, suite in _written_on_one_line(stmt):
            if any(self._is_on(small, line) for small in suite.body):
                smalls = list(suite.body)
                copies = copies or isinstance(holder, (cst.For, cst.While))
        asked = cst.SimpleStatementLine(smalls) if smalls else stmt
        giving = [
            (small, [named for named in _alone_bound(small) if named])
            for small in smalls
            if isinstance(small, (cst.Assign, cst.AnnAssign)) and small.value is not None
        ]
        for small, names in reversed(giving):
            if name in names:
                return Made(here, small, name, self._line_of(smalls[0]), copies)
        calls = [(small, names) for small, names in giving if isinstance(small.value, cst.Call)]
        if len(calls) != 1 or not calls[0][1]:
            if self._may_make(asked):
                raise self._made_among_others(name, line)
            raise self._drawn_otherwise(f"Line {line} does not make '{name}' now.", name, line)
        small, names = calls[0]
        if not copies and name in self._names_bound_in(fn):
            given = [made.small.value for made in self._makings(fn, name)]
            if given and not any(isinstance(value, cst.Call) for value in given):
                raise self._made_among_others(name, line)  # `b = a`, and `a` another's since
            raise self._drawn_otherwise(
                f"Line {line} makes '{names[0]}' now, not '{name}'.", name, line
            )
        callee = cst.ensure_type(small.value, cst.Call).func
        if isinstance(callee, cst.Name) and self._callee_parameters(callee.value)[0] == "function":
            raise self._made_among_others(name, line)
        return Made(here, small, names[0], self._line_of(smalls[0]), copies)

    def _is_on(self, node: cst.CSTNode, line: int) -> bool:
        found = self._positions_of(node)
        return found is not None and found.start.line <= line <= found.end.line

    def _refuse_hidden_by_a_decorator(
        self, fn: cst.FunctionDef, name: str, line: int, elsewhere: bool = False
    ) -> None:
        """Refuse an edit of a node whose drawing says a line of what a
        decorator of workflow `fn` made of it: a wrapper that does not name the
        function it was given is all that a run sees. `elsewhere`: the line is
        another file's."""
        others = [dec for dec in fn.decorators if _decorator_name(dec) != "workflow"]
        names = {_decorator_name(dec) for dec in others}
        hidden = bool(others) and elsewhere
        for stmt in self.module.body:
            if isinstance(stmt, (cst.FunctionDef, cst.ClassDef)) and stmt.name.value in names:
                hidden = hidden or self._is_on(stmt, line)
        if hidden:
            raise RewriteError(
                message=(
                    f"A decorator of '{fn.name.value}' hides which line makes '{name}'. Put "
                    "@functools.wraps on the function it returns, or change the node in the file."
                ),
                diagnostic={"code": "node_not_found", "name": name, "line": line},
            )

    def _refuse_on_one_line(self, made: Made) -> None:
        """Refuse to take the line `made` out of a block written on one line."""
        if not isinstance(made.at.stmt, cst.SimpleStatementLine):
            raise self._on_one_line(made.line)

    @staticmethod
    def _on_one_line(line: int | None, **more: str) -> RewriteError:
        return RewriteError(
            message=(
                f"Line {line} has the block and what is in it on one line. "
                "Put what is in it on a line of its own in the file, then try again."
            ),
            diagnostic={"code": "scope_on_one_line", **more, "line": line},
        )

    def _may_make(self, stmt: cst.BaseStatement) -> bool:
        """Whether a statement, a block by its header, may make a node."""
        asked: Sequence[cst.CSTNode] = ()
        if isinstance(stmt, cst.SimpleStatementLine):
            asked = [stmt]
        elif isinstance(stmt, (cst.If, cst.While)):
            asked = [stmt.test]
        elif isinstance(stmt, cst.For):
            asked = [stmt.iter]
        elif isinstance(stmt, cst.With):
            asked = stmt.items
        return any(
            isinstance(part, cst.Call) and self._makes_node(part.func) is not False
            for node in asked
            for part in givers(node)
        )

    @staticmethod
    def _made_among_others(name: str, line: int) -> RewriteError:
        return RewriteError(
            message=(
                f"Line {line} makes '{name}' among other things. "
                "Change that line in the file, then draw the workflow again."
            ),
            diagnostic={"code": "node_not_alone", "name": name, "line": line},
        )

    def _warn_of_more(self, message: str, line: int | None) -> None:
        """Say that the edit changed more nodes than the one it was asked for."""
        self.warnings.append(
            {
                "code": "more_nodes_changed",
                "message": message,
                **({"line": line} if line is not None else {}),
            }
        )

    def _reach(self, fn: cst.FunctionDef, names: Iterable[str]) -> list[Use]:
        """Each line of workflow `fn`'s body that reads one of `names`, with the
        statements that may have given it what it reads there."""
        return self._reach_in(fn, names).uses

    def _reach_in(self, fn: cst.FunctionDef, names: Iterable[str]) -> Reach:
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        return Reach(body, sorted(names), _param_names(fn), self._origins())

    def _copies_given(
        self, fn: cst.FunctionDef, source: str, target: str
    ) -> tuple[str, str, Copy | None, Copy | None]:
        """The two ends of a connection as the code names their nodes, and each
        as the one it is of those that got its name (`_node_named`), where a loop
        makes one of them: the drawing of a run calls them `x`, `x_1` and `x_2`,
        and the code `x`."""
        ends, copies = [], []
        for end in (source, target):
            name, dot, port = plain_end_text(end).partition(".")
            one = self._node_named(fn, name.strip()) if dot else None
            if one is not None and not any(
                made.at.loops for made in (*one.made, *self._makings(fn, one.of))
            ):
                one = None  # the line below them joins whichever the run made
            if one is not None and one.name != one.of:
                end = f"{one.of}.{port}"
            ends.append(end)
            copies.append(one)
        return ends[0], ends[1], copies[0], copies[1]

    def _lines_of_ends(
        self, workflow: str | None, fn: cst.FunctionDef, source: str, target: str
    ) -> tuple[set[int], set[int]]:
        """The lines of `workflow`, whose function is `fn`, that may hold a
        connection of the two ends, each by its `id()`: those where a name has
        the node that the end names (`_node_named`, or the id it was given by),
        and those where it has the one that another part of the same `if` gives
        the name, which a run drawn with other arguments has, or one that the
        source does not tell."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        every = {id(at.stmt) for at in statements_in(body)}
        found = every, every
        for end in (source, target):
            name = plain_end_text(end).partition(".")[0].strip()
            one, of, makings = self._node_named(fn, name), name, self._makings(fn, name)
            if one is not None:
                of, made = one.of, {id(own.small) for own in one.made}
                arms = [arm for own in one.made for arm in beside(body, own.at.block)]
                alike = made | {
                    id(own.small)
                    for own in self._makings(fn, of)
                    if any(block is arm for block, _stmt in own.at.path for arm in arms)
                    and (one.name == of or own.at.loops)
                }
            elif len(makings) > 1 and (drawn := self._named_by_id.get(name)) is not None:
                drawn_at = [
                    (node.get("location") or {}).get("line")
                    for node in self._drawn_nodes(workflow)
                    if node["id"] == drawn
                ]
                made = alike = {id(own.small) for own in makings if own.line in drawn_at}
                if not made:
                    continue  # the drawing has no such node: by its name alone
            else:
                continue
            read = self._nodes_read(fn, of)
            found = (
                found[0] & {line for line, nodes in read.items() if nodes & made},
                found[1] & {line for line, nodes in read.items() if nodes & {*alike, None}},
            )
        return found

    def _nodes_read(self, fn: cst.FunctionDef, name: str) -> dict[int, set[int | None]]:
        """For each line of workflow `fn` that reads `name`, by its `id()`, the
        statements that made the node it may have there, by theirs: None for a
        node that the source does not tell. `z = first` gives `z` the node that
        `first` has at that line."""
        smalls = {
            id(small): (small.value, id(at.stmt))
            for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock))
            if isinstance(at.stmt, cst.SimpleStatementLine)
            for small in at.stmt.body
            if isinstance(small, (cst.Assign, cst.AnnAssign)) and _alone_bound(small)
        }
        # The names whose node it may have: `z = first`, where `first = y`.
        names = [name]
        for one in names:
            for made in self._makings(fn, one):
                value = made.small.value
                if isinstance(value, cst.Name) and value.value not in names:
                    names.append(value.value)
        givers: dict[tuple[int, str], set[int | None]] = {}
        for use in self._reach(fn, names):
            if use.by is None:
                givers.setdefault((id(use.stmt), use.name), set()).update(use.givers)

        def nodes(line: int, name: str, seen: frozenset[int]) -> set[int | None]:
            made: set[int | None] = set()
            for giver in givers.get((line, name), set()) - {None}:
                value, at = smalls.get(cast(int, giver), (None, 0))
                if isinstance(value, cst.Name) and giver not in seen:
                    made |= nodes(at, value.value, seen | {cast(int, giver)})
                elif isinstance(value, cst.Call) and self._makes_node(value.func):
                    made.add(giver)
                elif not isinstance(value, cst.Name):
                    made.add(None)
            return made

        return {line: nodes(line, name, frozenset()) for line, of in givers if of == name}

    def _node_named(self, fn: cst.FunctionDef, name: str) -> Copy | None:
        """The node drawn as `name`, where workflow `fn` gives several nodes the
        name it has in the code: a line of a loop makes one on each turn, and
        several lines may give one name. None for any other node. A drawing
        numbers those of a loop in the order they are made
        (`_node_names.number_copies`), and of a run that is given the defaults of
        the workflow's parameters, the source shows that order
        (`_loop_turns.Turns`).

        An id of this engine's own drawing names the line's one node there, as
        the code does."""
        if not name.isidentifier() or name in self._named_by_id:
            return None
        of, bound = name, locals_of(fn)
        numbered = _NUMBERED.fullmatch(name) if name not in bound else None
        if numbered is not None:
            of = numbered[1]

        several = self._makings(fn, of)
        if len(several) < 2 and not any(one.at.loops for one in several):
            return None
        makings = self._drawn_as(fn, of, ()).makings
        in_loops = [one for one in makings if one.at.loops]
        if not in_loops and (numbered is not None or len(makings) < 2):
            return None
        turns = self._default_run(fn)
        lines = {one.line for one in makings if one.line is not None}
        came = turns.order(lines, drawn=len(makings) == 1) if turns is not None else None
        _makings, order, names, taken = self._drawn_as(fn, of, came or ())
        defaults = turns.defaults if turns is not None else {}

        def every_turn(made: Sequence[Made]) -> bool:
            return all(
                isinstance(holder, (cst.For, cst.With)) for one in made for holder in one.at.holders
            )

        if name not in names:
            # Drawn with other arguments, or the source does not show how many.
            made = tuple(makings if numbered is None else in_loops)
            turn = int(numbered[2]) if numbered is not None else 0
            turn -= sum(number < turn for number in taken)
            return Copy(name, of, turn, made, None, every_turn(made), defaults)
        place = names.index(name)
        one, last = makings[order[place]], makings[order[-1]]
        around = one.at.loops[:1]
        below = None if around and around[0] in last.at.loops else last.line
        return Copy(
            name,
            of,
            order[:place].count(order[place]),
            (one,),
            names[-1],
            every_turn([one]),
            defaults,
            below if last is not one else None,
        )

    def _drawn_as(self, fn: cst.FunctionDef, name: str, came: Sequence[int]) -> Drawn:
        """The nodes that workflow `fn` gives `name`, in a run that comes to the
        lines `came`, in that order."""

        def made_as(given: str) -> list[Made]:
            return [
                one
                for one in self._makings(fn, given)
                if isinstance(one.small.value, cst.Call) and self._may_make(one.at.stmt)
            ]

        makings = made_as(name)
        # The numbers that other nodes of the body have, which are passed over.
        others = [(other, _NUMBERED.fullmatch(other)) for other in locals_of(fn) if other != name]
        taken = [
            int(number[2])
            for other, number in others
            if number and number[1] == name and made_as(other)
        ]
        order = [i for line in came for i, one in enumerate(makings) if one.line == line]
        return Drawn(makings, order, named_by(order, name, taken), taken)

    def _default_run(self, fn: cst.FunctionDef) -> Turns | None:
        """The run of workflow `fn` with the defaults of its parameters, None
        where its text is not there to read."""
        from wfpy._loop_turns import Turns as DefaultRun
        from wfpy._unread_blocks import _function_at

        reader, start = self._unread_reader(), self._line_of(fn)
        tree = reader.index.tree(reader.file)
        function = _function_at(tree, start) if tree is not None and start else None
        return DefaultRun(tree, cast(Any, function)) if tree is not None and function else None

    def _meant_by_name(
        self, fn: cst.FunctionDef, name: str, *, all_of_it: bool = False
    ) -> Made | None:
        """The statement that made the node drawn as `name`, for an edit that is
        given the name alone, where several lines of workflow `fn` give a node
        that name: None where one does. Refused where the source does not show
        which of them a drawing calls so, but for `all_of_it`."""
        if len(self._makings(fn, name)) < 2 or (one := self._node_named(fn, name)) is None:
            return None
        if len(one.made) > 1 and not all_of_it:
            raise self._made_by_several(one.made, name)
        return dataclasses.replace(one.made[0], copies=bool(one.made[0].at.loops))

    @staticmethod
    def _made_by_several(makings: Sequence[Made], name: str) -> RewriteError:
        lines = [str(made.line) for made in makings]
        return RewriteError(
            message=(
                f"Lines {', '.join(lines[:-1])} and {lines[-1]} each make a node named "
                f"'{name}'. Change the one you mean in the file."
            ),
            diagnostic={"code": "ambiguous_node", "name": name, "line": makings[0].line},
        )

    def _refuse_copies(self, source: Copy | None, target: Copy | None) -> None:
        """Refuse a new connection that no line of the body can write: one that
        joins two turns of a loop, and one of a node of a loop, but its last, to
        what is outside the loop."""
        refusal = _of_one_loop(source, target)
        if refusal is not None:
            raise refusal
        if source is not None and target is not None and source.shares_a_loop(target):
            if not (source.alone or target.alone):
                return
        for one in (source, target):
            if one is not None and one.last is not None and one.name != one.last:
                again = "A line below the loop names the node its last turn made."
                if one.below is not None:
                    again = (
                        f"Line {one.below} gives the name '{one.of}' to another node. Give each a "
                        "name of its own in the file, then connect it again."
                    )
                raise RewriteError(
                    message=_last_of_its_loop(one, f"can be connected here. {again}"),
                    diagnostic={
                        "code": "not_the_last_of_a_loop",
                        "name": one.name,
                        "last": one.last,
                        "line": one.made[-1].line,
                    },
                )

    def _refuse_another(
        self,
        workflow: str | None,
        stmt: cst.BaseStatement,
        copies: Sequence[Copy | None],
        before: cst.Module,
    ) -> None:
        """Refuse the new connection `stmt`, and put the module `before` back,
        where a name holds no node there that the end given may be."""
        fn, _body = self._get_workflow_body(workflow)
        for one in filter(None, copies):
            reads = self._nodes_read(fn, one.of).get(id(stmt), set())
            if reads.isdisjoint({None, *(id(made.small) for made in one.made)}):
                self._set_module(before)
                code, message, details = unknown_node_refusal(one.name, one.name, None, one.of)
                raise RewriteError(message=message, diagnostic={"code": code, "details": details})

    def _warn_of_copies(
        self,
        workflow: str | None,
        copies: Sequence[Copy | None],
        stmt: cst.BaseStatement,
    ) -> None:
        """Say which nodes of a name the new connection `stmt` joins where it
        is not the two that were named alone, or may be others."""
        source, target = copies
        fn, _body = self._get_workflow_body(workflow)
        line = self._line_of(stmt)
        if source is not None and target is not None and source.shares_a_loop(target):
            if not (source.single and target.single):
                self._warn_of_more(
                    "The line goes into the loop, so it joins these two nodes on every turn.", line
                )
            return
        for one in (source, target):
            if one is None:
                continue
            makers = {id(made.small) for made in one.made}
            if not any(made.at.loops for made in one.made):
                # A line that reads that one alone joins it in every run.
                if self._nodes_read(fn, one.of).get(id(stmt), set()) <= makers:
                    continue
            if one.last is None:
                self._warn(
                    "A line below the loop names the node its last turn made. "
                    f"That may not be '{one.name}'.",
                    one.name,
                    line,
                )
            elif one.defaults:
                names = " and ".join(f"'{name}'" for name in one.defaults)
                last = "the last node the loop makes"
                if not any(made.at.loops for made in one.made):
                    last = f"the last node named '{one.of}'"
                self._warn(
                    f"This joins {last}, whatever {names} "
                    f"{'is' if len(one.defaults) == 1 else 'are'}. With {one.counted} that is "
                    f"'{one.last}'; another value gives another node.",
                    one.name,
                    line,
                )

    def _blocks_for_connection(
        self,
        fn: cst.FunctionDef,
        source: cst.BaseExpression,
        target: cst.BaseExpression,
        *,
        but: Sequence[cst.IndentedBlock] = (),
        made: Mapping[str, Collection[int]] | None = None,
    ) -> list[cst.IndentedBlock]:
        """The blocks of workflow `fn` a connection of the two ends may be
        written in, the best first. That is the body itself, where every run
        has both nodes there, and else the part of an `if` that has both. Two
        nodes of a `for` are joined in it, since each turn makes its own. What
        a node of a `for` gives to a port outside it is joined below the loop,
        once: a line in the loop would give that port one more producer on
        every turn. What a port outside gives to a node of a `for` is joined
        there too. A part in a `while`, a `try` or a `match` is no such
        place. A node made in one of the blocks `but` is not the one meant, nor
        is one that a name of `made` has from another statement than those: the
        part that makes the one meant is then the best, since a line around it
        would join the others too."""
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        names = self._local_reads(fn, [source, target])
        if not any(
            isinstance(stmt, cst.BaseCompoundStatement) and not bound_in(stmt).isdisjoint(names)
            for stmt in body.body
        ):
            return [body]
        makings: dict[str, list[list[cst.IndentedBlock]]] = {}
        turns: list[cst.BaseSuite] = []
        reading = self._reading(fn, names)
        for at in statements_in(body) if names else ():
            parts = [body]
            for holder, (block, _stmt) in zip(at.holders, at.path[1:]):
                if isinstance(holder, (cst.If, cst.Else, cst.For)):
                    parts.append(block)
                elif not isinstance(holder, cst.With):
                    break
                if isinstance(holder, cst.For):
                    turns.append(block)
            if isinstance(at.stmt, cst.SimpleStatementLine):
                giving = list(givers(at.stmt))
            elif isinstance(at.stmt, cst.With):
                giving = list(at.stmt.items)
            else:
                giving = [at.stmt]
            if any(block is one for block in parts for one in but):
                continue
            for giver in giving:
                for name, held in reading.given_by(giver).items():
                    if held is not False and id(giver) in (made or {}).get(name, [id(giver)]):
                        makings.setdefault(name, []).append(parts)

        def shared(chains: list[list[cst.IndentedBlock]]) -> list[cst.IndentedBlock]:
            found = [body]
            for blocks in list(zip(*chains))[1:]:
                if any(block is not blocks[0] for block in blocks):
                    break
                found.append(blocks[0])
            return found

        def deepest(chains: list[list[cst.IndentedBlock]]) -> list[cst.IndentedBlock]:
            """The longest of `chains` where the others lead to it, else what
            they have in common."""
            longest = max(chains, key=len, default=[body])
            leads = all(one is other for chain in chains for one, other in zip(chain, longest))
            return longest if leads else shared(chains)

        def of_end(end: cst.BaseExpression) -> list[cst.IndentedBlock]:
            return deepest([shared(makings.get(n, [])) for n in self._local_reads(fn, [end])])

        gives, takes = of_end(source), of_end(target)

        def outside(
            own: list[cst.IndentedBlock], other: list[cst.IndentedBlock]
        ) -> list[cst.IndentedBlock]:
            for depth, block in enumerate(own):
                if any(block is turn for turn in turns) and not any(block is one for one in other):
                    return own[:depth]
            return own

        found = deepest([outside(gives, takes), outside(takes, gives)])
        if made:
            return found[::-1]
        loop = max(i for i, b in enumerate(found) if not i or any(b is turn for turn in turns))
        return [*found[loop:], *reversed(found[:loop])]

    def _move_into(self, fn: cst.FunctionDef, meant: Made, scope: str | None) -> None:
        """Move the statement `meant` into the part `scope` of workflow `fn`
        (its own body where none is given), with each connection that reads
        that very node, runs whenever it is made, and can be written there.
        Nothing is moved where it stands in that part already.

        What each line reads is compared before and after: refused where one
        would read another node by a name, or might find none, and where a line
        of a loop the node leaves still uses it on each turn."""
        target = self._suite_named(fn, scope)
        part = self._python_blocks(fn).at(meant.line) if meant.line is not None else None
        if (part.id if part is not None else None) == self._part_given(scope):
            return
        body = cst.ensure_type(fn.body, cst.IndentedBlock)
        into = next(at for at in statements_in(body) if at.block is target)
        leaves = [loop for loop in meant.at.loops if not any(loop is own for own in into.loops)]
        enters = [loop for loop in into.loops if not any(loop is own for own in meant.at.loops)]
        edit = Body(fn)
        line, small = _on_its_own(edit, meant)
        if said := comments_of_pass(target):
            own = line.with_changes(leading_lines=[*said, *line.leading_lines])
            edit.change({id(line): own})
            line = own
        given = bound_in(small)
        values = [small.value] if small.value is not None else []
        connects, unread = self._connects(fn), self._unread_names(fn)
        uses = [
            use
            for use in self._reach(edit.fn, given)
            if id(small) in use.givers and use.stmt is not line
        ]
        only = {id(use.stmt) for use in uses if use.by is None and use.givers <= {id(small), None}}
        around = [edit.now(block) for block, _stmt in meant.at.path]
        joins: list[tuple[cst.BaseStatement, list[cst.BaseExpression]]] = []
        # A line outside a loop that the node stays in runs once: not carried in.
        stays_in = [
            edit.now(loop) for loop in into.loops if any(loop is own for own in meant.at.loops)
        ]
        on_each_turn: list[Use] = []
        for at in statements_in(cst.ensure_type(edit.fn.body, cst.IndentedBlock)):
            ends = _only_connects(at.stmt, connects, unread) if id(at.stmt) in only else None
            if (
                ends is not None
                and any(at.block is block for block in (*around, edit.now(target)))
                and all(any(loop is own for own in at.loops) for loop in stays_in)
            ):
                joins.append((at.stmt, ends))
            if any(edit.now(loop) is own for loop in leaves for own in at.loops):
                on_each_turn += [use for use in uses if use.stmt is at.stmt]
        names = given.union(
            self._local_reads(fn, [*values, *(e for _, ends in joins for e in ends)])
        )
        before = self._reach(edit.fn, names)
        takes_out = edit.copy()
        takes_out.change({id(line): cst.RemovalSentinel.REMOVE})

        def unlike(trial: Body, stmt: cst.CSTNode | None = None) -> tuple[Use, Use] | None:
            asked = [use for use in before if stmt is None or use.stmt is stmt]
            return first_unlike(trial, asked, self._reach(trial.fn, names))

        def takes_it(stmt: cst.BaseStatement) -> bool:
            """Whether what the connections of a line give goes into the node."""
            from wfpy._connect_calls import calls_in

            ends = [_connect_ends(called.call) for called in calls_in(stmt)]
            return all(
                end is not None and given.intersection(_free_names(end[1].value)) for end in ends
            )

        def tried(index: int) -> tuple[Body, list[cst.BaseStatement]]:
            trial, moved = takes_out.copy(), []
            trial.put(trial.now(target), index, line)
            for stmt, ends in joins:
                if stmt in trial.now(target).body and unlike(trial, stmt) is None:
                    continue
                if enters and not takes_it(stmt):
                    continue
                lifted = trial.copy()
                lifted.change({id(stmt): cst.RemovalSentinel.REMOVE})
                block = lifted.now(target)
                place = self._place(lifted.fn, [block], "connect", ends)
                below = next(i for i, own in enumerate(block.body) if own is line) + 1
                for at in ([place[1]] if place is not None else []) + [below]:
                    one = lifted.copy()
                    one.put(block, at, stmt)
                    if unlike(one, stmt) is None:
                        trial = one
                        moved.append(stmt)
                        break
            return trial, moved

        block = takes_out.now(target)
        place = self._place(takes_out.fn, [block], "node", values)
        places = [place[1]] if place is not None else []
        out_of = meant.at.within(target)
        if out_of is not None:
            # Right above what it comes out of, where the lines in that still
            # have it above them.
            places.insert(0, next(i for i, own in enumerate(target.body) if own is out_of))
        for at in statements_in(cst.ensure_type(takes_out.fn.body, cst.IndentedBlock)):
            user = at.within(block)
            if user is not None and any(use.stmt is at.stmt for use in uses):
                places.append(next(i for i, own in enumerate(block.body) if own is user))
                break
        if not places:
            self._refuse_no_place(takes_out.fn, block, values, "Not moved")
        refused: RewriteError | None = None
        for index in dict.fromkeys(places):
            trial, moved = tried(index)
            stays = next((use for use in on_each_turn if use.stmt not in moved), None)
            differs = unlike(trial)
            if differs is None and stays is None:
                break
            refused = refused or self._not_moved(line, *(differs or (stays, None)))
        else:
            assert refused is not None
            raise refused
        # A name that some runs did not give a node before the move (a loop of no
        # turn) may be missing in others now: those that were in other blocks.
        asked = [use for use in before if use.name in given and None in use.givers]
        makers = {giver for use in asked for giver in use.givers}
        blocks = {
            id(block): block
            for at in statements_in(cst.ensure_type(edit.fn.body, cst.IndentedBlock))
            if at.block is edit.now(target) or any(id(giver) in makers for giver in givers(at.stmt))
            for block, _stmt in at.path[1:]
        }
        had, has = (
            ways_without(one, asked, list(blocks.values()), self._reach_in)
            for one in (edit, trial)
        )
        self._replace_node(fn, trial.fn)
        for use, old, now in zip(asked, had, has):
            if now - old:
                self._warn_of_missing(trial.now(use.stmt), use.name)
        if leaves and meant.copies:
            self._warn_of_more(
                "The loop made this node on every turn. There is one of it now.",
                self._line_of(line),
            )
        elif meant.copies:
            at_line = self._line_of(line)
            self._warn_of_more(
                f"Line {at_line} makes every copy of this node, so all of them moved.", at_line
            )

    def _not_moved(self, line: cst.BaseStatement, use: Use, now: Use | None) -> RewriteError:
        """The refusal of a move for the line of `use`, which would read what
        `now` says; for no `now`, a line of the loop the node leaves."""
        at = self._line_of(use.stmt)
        missing = now is not None and None in now.givers and None not in use.givers
        if use.stmt is line:
            has = "nothing gives it a value" if missing else "it has another value"
            message = f"Not moved: it uses '{use.name}', and {has} there."
        else:
            text = f"line {at} ('{self._first_words(use.stmt)}')"
            if use.by is not None:
                text = f"line {at}, which calls {use.by}()"
            if now is None:
                message = (
                    f"Not moved: '{use.name}' is used on every turn of the loop, by {text}. "
                    "Change that line in the file, then try again."
                )
            elif missing:
                message = (
                    f"Not moved: '{use.name}' may then be missing at {text}. "
                    "Change that line in the file, then try again."
                )
            else:
                message = (
                    f"Not moved: '{use.name}' would then be another one at {text}. "
                    "Change that line in the file, then try again."
                )
        return RewriteError(
            message=message,
            diagnostic={
                "code": "node_in_use",
                "name": use.name,
                **({"line": at} if at is not None else {}),
            },
        )

    def create_scope(
        self, *, workflow: str | None = None, kind: str, title: str, scope: str | None = None
    ) -> None:
        """Write a Python `if <title>:` or `for <title>:` with nothing in it yet
        (`pass`), at the end of the part `scope` or of the workflow's own body.
        The answer has the new block's id (`scope`), and the new id of each
        block and part below it (`renamedScopes`)."""
        if kind not in ("if", "for"):
            raise RewriteError(
                message=f"A new block is an 'if' or a 'for', not {kind!r}",
                diagnostic={"code": "invalid_scope_kind", "kind": str(kind)},
            )
        fn, _body = self._get_workflow_body(workflow)
        block = self._suite_named(fn, scope)
        stmt = self._header_given(fn, kind, title, self._indent_of(block.body[0]))
        stmt = stmt.with_changes(leading_lines=comments_of_pass(block))
        reads = [stmt.iter if isinstance(stmt, cst.For) else stmt.test]
        place = self._place(fn, [block], "node", reads)
        if place is None:
            self._refuse_no_place(fn, block, reads, "Not added")
        before = self._python_blocks(fn).blocks
        # Below the blocks that are there, whose ids count them in their order.
        end = len(block.body) - jumps(block.body[-1])
        reading = self._reading(fn, self._local_reads(fn, reads))
        edit = Body(fn)
        edit.put(block, end if reading.possible(reading.at(block, end)) else place[1], stmt)
        self._refuse_names_given(workflow, fn, edit, _names_given(stmt), "Not added")
        self._replace_node(fn, edit.fn)
        self._warn_in_doubt(workflow, stmt, reads, "Added")
        line = self._line_of(stmt)
        blocks = self._python_blocks(self._get_workflow_body(workflow)[0]).blocks
        self.answer["scope"] = next(one.id for one in blocks if one.line == line)
        self._say_new_ids(fn, edit, before, blocks)

    def update_scope(self, *, workflow: str | None = None, scope: str, title: str) -> None:
        """Change what stands after the keyword of the block `scope` names, or
        of the `elif` it names."""
        fn, _body = self._get_workflow_body(workflow)
        block, part, stmt = self._block_named(fn, scope)
        if part is not None and part.kind in ("then", "else"):
            raise RewriteError(
                message=(
                    "'then' has no text of its own. Change the text of its 'if'."
                    if part.kind == "then"
                    else "'else' has no text to change: it runs when nothing above it does."
                ),
                diagnostic={"code": "scope_has_no_title", "scope": scope},
            )
        is_arm = part is not None and part.kind == "elif"
        old = arm_of(stmt, block.parts.index(part)) if part is not None and is_arm else stmt
        new = self._header_given(
            fn, "for" if isinstance(old, cst.For) else "if", title, self._indent_of(old), old
        )
        changed: cst.If | cst.For
        if isinstance(old, cst.For) and isinstance(new, cst.For):
            written = f"{_expr_to_code(old.target)} in {_expr_to_code(old.iter)}"
            reads = [new.iter]
            changed = old.with_changes(
                target=new.target,
                iter=new.iter,
                whitespace_after_for=new.whitespace_after_for,
                whitespace_before_in=new.whitespace_before_in,
                whitespace_after_in=new.whitespace_after_in,
            )
        else:
            assert isinstance(old, cst.If) and isinstance(new, cst.If)
            written, reads = _expr_to_code(old.test), [new.test]
            changed = old.with_changes(
                test=new.test, whitespace_before_test=cst.SimpleWhitespace(" ")
            )
        if _same_tokens(written, str(title)):
            return
        edit = Body(fn)
        edit.change({id(old): changed})
        self._refuse_not_bound(fn, edit.fn, edit.now(old), reads, self._line_of(old))
        names = sorted({*_names_given(old), *_names_given(changed)})
        self._refuse_names_given(workflow, fn, edit, names, "Not changed", old)
        twice = self._joined_twice(fn)
        self._replace_node(fn, edit.fn)
        self._warn_in_doubt(workflow, edit.now(stmt), reads, "Changed")
        self._warn_of_two_producers(workflow, twice)

    def _say_new_ids(
        self,
        fn: cst.FunctionDef,
        edit: Body,
        before: Sequence["Block"],
        drawn: Sequence["Block"],
    ) -> None:
        """Put in the answer the new id of each of the blocks `before` of
        workflow `fn`, and of each part of one, that `edit` gave another
        (`renamedScopes`) and that is one of those `drawn` after it: an id counts
        the blocks in the order of the file, and the `elif`s of an `if`."""

        def blocks_in(body: cst.BaseSuite) -> list[cst.BaseStatement]:
            found = statements_in(cst.ensure_type(body, cst.IndentedBlock))
            return [at.stmt for at in found if isinstance(at.stmt, (cst.If, cst.For))]

        def arms(stmt: cst.CSTNode) -> list[int]:
            return [id(holder) for holder, _suite in _suites(stmt)]

        numbers = {id(stmt): i for i, stmt in enumerate(blocks_in(edit.fn.body), 1)}
        there = blocks_in(fn.body)
        renamed: dict[str, str] = {}
        for block in before:
            old = there[int(block.id.partition(":")[2]) - 1]
            now = edit.now(old)
            if id(now) not in numbers:
                continue
            of_block = f"block:{numbers[id(now)]}"
            renamed[block.id] = of_block
            places = {
                id(edit.now(holder)): part
                for (holder, _suite), part in zip(_suites(old), block.parts)
            }
            for place, arm in enumerate(arms(now)):
                part = places.get(arm)
                if part is not None and part.id != block.id:
                    number = str(place) if part.kind == "elif" else ""
                    renamed[part.id] = f"{of_block}.{part.kind}{number}"
        there_now = {block.id for block in drawn}
        there_now |= {part.id for block in drawn for part in block.parts}
        renamed = {old: now for old, now in renamed.items() if old != now and now in there_now}
        if renamed:
            self.answer["renamedScopes"] = renamed

    def edit_scope(
        self, *, workflow: str | None = None, scope: str, edit: str, title: str | None = None
    ) -> None:
        """Do to the block or the part `scope` what its frame offers
        (`_block_frames.edits_of`): write an `elif <title>:` or an `else:` with
        nothing in it yet, or take a part out with all that is in it. The answer
        has the id of the new part (`scope`), and the new id of each block and
        part that has another now (`renamedScopes`)."""
        from wfpy._block_frames import ADD_ELIF, DELETE_PART, edits_of

        fn, _body = self._get_workflow_body(workflow)
        block, part, stmt = self._block_named(fn, scope)
        if edit not in edits_of(block, part):
            raise _no_such_edit(block, part, scope, str(edit))
        before, twice = self._python_blocks(fn).blocks, self._joined_twice(fn)
        elifs = sum(one.kind == "elif" for one in block.parts)
        holder = arm_of(stmt, elifs if part is None else block.parts.index(part) - 1)
        # The arm that some of its runs leave, and where they go.
        left = holder.orelse
        past: cst.CSTNode | None = None
        reads: list[cst.BaseExpression] = []
        if edit == DELETE_PART:
            assert left is not None
            after = self._without_arm(fn, holder, left)
            into = [arm for arm, _suite in _suites(after.now(holder))][1:]
            if not any(isinstance(arm, cst.Else) for arm in into):
                past = into[-1] if into else after.now(holder)
        else:
            suites = [suite for _arm, suite in _suites(stmt)]
            indent = next((s.indent for s in suites if isinstance(s, cst.IndentedBlock)), None)
            body = cst.IndentedBlock([cst.SimpleStatementLine([cst.Pass()])], indent=indent)
            new: cst.If | cst.Else = cst.Else(body=body)
            name = "else"
            if edit == ADD_ELIF:
                text = title if title is not None else ""
                given = self._header_given(fn, "if", text, self._indent_of(stmt), stmt)
                reads, name = [cst.ensure_type(given, cst.If).test], f"elif{elifs + 1}"
                new = cst.If(test=reads[0], body=body, orelse=left)
            after, into = Body(fn), [new]
            after.change({id(holder): holder.with_changes(orelse=new)})
            self._refuse_not_bound(fn, after.fn, new, reads, self._line_of(stmt))
            if isinstance(new, cst.If):
                self._refuse_names_given(workflow, fn, after, _names_given(new), "Not added")
            self.answer["scope"] = f"{block.id}.{name}"
        missing = [] if left is None else self._missing_since(fn, after, left, into, past)
        self._replace_node(fn, after.fn)
        blocks = self._python_blocks(self._get_workflow_body(workflow)[0]).blocks
        self._say_new_ids(fn, after, before, blocks)
        self._warn_in_doubt(workflow, after.now(stmt), reads, "Added")
        for use in missing:
            self._warn_of_missing(use.stmt, use.name)
        if left is not None:
            self._warn_of_changed_in(fn, after, stmt, left, edit == DELETE_PART)
        self._warn_of_two_producers(workflow, twice)

    def _without_arm(
        self, fn: cst.FunctionDef, holder: cst.If | cst.For, gone: cst.If | cst.Else
    ) -> Body:
        """Workflow `fn` without the arm `gone`, which `holder` has below its own
        (`orelse`). What reads a name that this arm alone gives goes as in
        `delete_node`: a connection is taken out, and any other line refuses the
        edit."""
        roots = [gone.test, gone.body] if isinstance(gone, cst.If) else [gone.body]
        inside = {id(gone), *(id(node) for root in roots for node in _nodes_of(root))}
        names = _given_in_arm(gone)
        uses = [use for use in self._reach(fn, names) if id(use.stmt) not in inside]
        lost = [use for use in uses if use.givers - {None} and use.givers - {None} <= inside]
        on_line: set[str] = set()
        without = self._line_without_connections(
            fn, lambda ends: any(_node_of_end(end) in on_line for end in ends)
        )
        changes: dict[int, Any] = {}
        for at in statements_in(cst.ensure_type(fn.body, cst.IndentedBlock)):
            on_line.clear()
            on_line.update(use.name for use in lost if use.stmt is at.stmt and use.by is None)
            if on_line and isinstance(at.stmt, cst.SimpleStatementLine):
                changes[id(at.stmt)] = without(at.stmt, at.stmt)
        for use in lost:
            line = changes.get(id(use.stmt), use.stmt)
            if use.by is not None or (
                isinstance(line, cst.CSTNode) and reads_still(line, use.name)
            ):
                raise self._left_behind(use)
        edit = Body(fn)
        edit.change(changes)
        held = edit.now(holder)
        below = held.orelse.orelse if isinstance(held.orelse, cst.If) else None
        edit.change({id(held): held.with_changes(orelse=below)})
        still = locals_of(edit.fn)
        self._refuse_read_by_a_function(edit.fn, [name for name in names if name not in still])
        return edit

    def _missing_since(
        self,
        fn: cst.FunctionDef,
        edit: Body,
        left: cst.If | cst.Else,
        into: Sequence[cst.CSTNode],
        past: cst.CSTNode | None,
    ) -> list[Use]:
        """The lines of the body of `edit` at which a run may find nothing by a
        name now, and did not before: one that went through the arm `left` in
        workflow `fn`, and goes through one of `into` instead, or past the arm
        `past`, the last one. A run that `left` ended did not come to a line below
        it at all."""
        ended = leaves(left.body)
        names = sorted(locals_of(fn)) if ended else _given_in_arm(left)
        asked = [use for use in self._reach(edit.fn, names) if None in use.givers]
        if not asked:
            return []
        before = {
            (id(edit.now(use.stmt)), use.name, use.by): use for use in self._reach(fn, names)
        }
        after, arms = edit.copy(), list(into)
        if past is not None:
            nothing = cst.Else(cst.IndentedBlock([cst.SimpleStatementLine([cst.Pass()])]))
            after.change({id(past): cast(Any, past).with_changes(orelse=nothing)})
            arms.append(nothing)
        now, was = {}, {}
        for name in {use.name for use in asked}:
            now[name] = given_through(after, name, arms, self._reach_in)
            was[name] = given_through(Body(fn), name, [left], self._reach_in)
        missing = []
        for use in asked:
            had = before.get((id(use.stmt), use.name, use.by))
            if had is None or False not in now[use.name](use.stmt):
                continue
            if ended or True in was[use.name](had.stmt):
                missing.append(use)
        return missing

    def _warn_of_changed_in(
        self,
        fn: cst.FunctionDef,
        edit: Body,
        stmt: cst.If | cst.For,
        left: cst.If | cst.Else,
        gone: bool,
    ) -> None:
        """Say of each value that the arm `left` of `stmt`, in workflow `fn`,
        changes and does not make (`made.append(a)`) the first line that reads
        it after the block: in `edit` some runs do not come to that arm. In a
        loop, the lines above the block are after it too."""
        local = locals_of(fn)
        lists = {
            name
            for name in local
            if any(isinstance(one.small.value, _CONTAINERS) for one in self._makings(fn, name))
        }
        names = changed_in(left.body, lists).intersection(local)
        if not names:
            return
        every = list(statements_in(cst.ensure_type(fn.body, cst.IndentedBlock)))
        inside = [i for i, at in enumerate(every) if any(one is stmt for _b, one in at.path)]
        again = every[inside[0]].loops[:1]
        after = {
            id(at.stmt): i
            for i, at in enumerate(every)
            if i > inside[-1] or (again and at.loops[:1] == again and i not in inside)
        }
        uses = [use for use in self._reach(fn, names) if id(use.stmt) in after]
        for name in sorted(names):
            places = [after[id(use.stmt)] for use in uses if use.name == name]
            if not places:
                continue
            first = min(places, key=lambda place: (place < inside[0], place))
            line = self._line_of(edit.now(every[first].stmt))
            why = "and the deleted part changed it"
            if not gone:
                why = "which the 'else' changes and the new 'elif' does not"
            self._warn(f"Line {line} uses '{name}', {why}. Check that line.", name, line)

    def _header_given(
        self,
        fn: cst.FunctionDef,
        keyword: str,
        title: str,
        indent: str,
        at: cst.CSTNode | None = None,
    ) -> cst.If | cst.For:
        """`<keyword> <title>:` with a `pass`, to be written in workflow `fn`, at
        the statement `at` where it is there already. Refused where Python
        cannot read it, and where what it asks is no value of the moment the
        network is built: a name nothing has, or a port."""
        source = str(title if title is not None else "").strip()
        body = cst.IndentedBlock([cst.SimpleStatementLine([cst.Pass()])])
        stmt: cst.If | cst.For
        if keyword == "for":
            text = f"for {source}:\n    pass\n"
            try:
                parsed = cst.parse_statement(text)
                _ast_parse(text)
            except (cst.ParserSyntaxError, SyntaxError, ValueError):
                parsed = None
            if (
                not isinstance(parsed, cst.For)
                or parsed.orelse is not None
                or cst.Module([]).code_for_node(parsed) != text
            ):
                raise _no_title(source, "loop", "i in range(3)")
            asked, what = _rebased(parsed.iter, indent), "the 'for'"
            stmt = parsed.with_changes(iter=asked, body=body)
        else:
            try:
                given = _parse_user_expression(source, "the condition")
            except RewriteError:
                raise _no_title(source, "condition", "fast and limit > 3") from None
            asked, what = _rebased(given, indent), "the condition"
            stmt = cst.If(test=asked, body=body)
        if any(isinstance(node, (cst.Yield, cst.Await)) for node in _nodes_of(asked)):
            word = "loop" if keyword == "for" else "condition"
            raise RewriteError(
                message=f"A {word} cannot use 'yield' or 'await'. Write one without them.",
                diagnostic={"code": "invalid_expression", "expression": source},
            )
        self._refuse_port_asked(fn, asked, what)
        self._refuse_unbound(asked, fn, what, self._line_of(at) if at is not None else None)
        return stmt

    def _refuse_not_bound(
        self,
        fn: cst.FunctionDef,
        edited: cst.FunctionDef,
        at: cst.CSTNode,
        reads: Sequence[cst.BaseExpression],
        line: int | None,
    ) -> None:
        """Refuse the text `reads` of a block's first line that has a name of
        workflow `fn` which no way to the statement `at` of `edited`, the
        workflow under the edit, gives a value. `line` is its line in the file."""
        for name in self._local_reads(fn, reads):
            reading = self._reading(edited, [name])
            if not reading.possible(reading.before(at)):
                raise RewriteError(
                    message=(
                        f"Nothing gives '{name}' a value above line {line}, where it is used now. "
                        "Move it up, or use another name."
                    ),
                    diagnostic={"code": "name_not_bound", "name": name, "line": line},
                )

    def _refuse_port_asked(self, fn: cst.FunctionDef, asked: cst.BaseExpression, what: str) -> None:
        """Refuse a condition, or what a `for` goes over, that is a port or a
        value of one: the block is read once, as the network is built, and a
        port has its values in the run."""
        bound = self._names_bound_in(fn)
        inputs = self._workflow_port_names(fn)["inputs"]
        for name in _free_names(asked):
            if name in inputs and name not in bound and not self._binds(name, fn):
                raise RewriteError(
                    message=(
                        f"'{name}' is an input of this workflow, and {what} cannot use it: its "
                        "values come in the run, and the network is built before. Use an "
                        "argument of the workflow."
                    ),
                    diagnostic={"code": "port_not_a_value", "name": name},
                )
        use = "not ({})" if what == "the condition" else "[0 for _ in ({})]"
        text = use.format(_expr_to_code(asked).strip())
        self._refuse_port_value(cst.parse_expression(text), fn)

    def _refuse_names_given(
        self,
        workflow: str | None,
        fn: cst.FunctionDef,
        edit: Body,
        names: Sequence[str],
        refused: str,
        was: cst.For | cst.If | None = None,
    ) -> None:
        """Refuse an `if` or a `for` whose own text gives a value to a name that
        is a node's, or that changes what a line of workflow `fn` reads by one of
        `names`: those of the block as it is in `edit`, and those it had where it
        `was` there."""
        own = locals_of(fn)
        read = self._names_read_in(fn)
        had = _names_given(was) if was is not None else []
        for name in names:
            if name in had:
                continue
            node = self._makings(fn, name) and not self._makes_no_node(
                fn, name, workflow, values=True
            )
            if node or (name in read and name not in own):
                what = "a node of this workflow" if node else f"read at line {read[name]} already"
                raise RewriteError(
                    message=f"{refused}: '{name}' is {what}. Use another name.",
                    diagnostic={"code": "name_exists", "name": name},
                )
        differs = first_unlike(edit, self._reach(fn, names), self._reach(edit.fn, names))
        if differs is None:
            return
        use, now = differs
        line = self._line_of(use.stmt)
        gives = "no longer give it" if None in now.givers else "give it another value"
        raise RewriteError(
            message=(
                f"{refused}: line {line} uses '{use.name}', and this would {gives}. "
                "Change that line in the file, or use another name."
            ),
            diagnostic={"code": "name_in_use", "name": use.name, "line": line},
        )

    def _other_name_of_connect(self, fn: cst.FunctionDef) -> cst.Name | cst.Attribute:
        """wfpy's `connect` as a line of workflow `fn` can say it where the
        file has another use for that name: by the name the file imports it
        by, else through the module, by the name the file imports wfpy by,
        else by `wfpy`, which `_import_connect` imports. Refused where the
        file has another use for every such name."""
        hidden = {"connect"} | locals_of(fn) | self._scope_bindings(fn) | self._deleted_names()
        origins = _top_level_origins(self.module)
        stars = [
            star
            for star in self._star_imports()
            if star.relative or star.module is None or _dotted_name(star.module) != "wfpy"
        ]

        def names(of: Callable[[str], bool]) -> list[str]:
            """The names every binding of which at the file's top level is an
            import that `of` takes, and nothing hides from the workflow."""
            return [
                name
                for name, found in origins.items()
                if name not in hidden
                and all(origin is not None and of(origin) for origin in found)
                and not any(self._star_binds(star, name) for star in stars)
            ]

        imported = names(lambda origin: origin[:5] == "wfpy." and origin.endswith(".connect"))
        if imported:
            return cst.Name(imported[0])
        modules = names(lambda origin: origin == "wfpy")
        if not modules and "wfpy" not in hidden and not self._binds("wfpy", builtins=False):
            modules = ["wfpy"]
        if modules:
            module = "wfpy" if "wfpy" in modules else modules[0]
            return cst.Attribute(value=cst.Name(module), attr=cst.Name("connect"))
        raise RewriteError(
            message=(
                "This file uses the names 'connect' and 'wfpy' for its own. "
                "Import wfpy's under another name, for example "
                "'from wfpy import connect as wfpy_connect', then try again."
            ),
            diagnostic={"code": "name_exists", "name": "connect"},
        )

    def _deleted_names(self, *, surely: bool = False) -> set[str]:
        """The names a line of the file's top level deletes, and no line below
        it gives again: gone when the workflow is built. `surely` leaves out
        those a block deletes, which may not run."""
        gone: set[str] = set()
        for stmt in self.module.body:
            gone -= bound_in(stmt)
            if not surely or isinstance(stmt, cst.SimpleStatementLine):
                gone |= deleted_in(stmt)
        return gone

    def _connect_named(self, fn: cst.FunctionDef) -> cst.Name | cst.Attribute:
        """wfpy's `connect` as a new line of workflow `fn` says it: by that
        name, which the edit imports where nothing binds it, and by another
        where the file has another use for it (`_other_name_of_connect`)."""
        self._refuse_hidden_connect(fn)
        name = cst.Name("connect")
        if not self._binds("connect", fn) or self._connects(fn)(cst.Call(name)):
            return name
        return self._other_name_of_connect(fn)

    def _refuse_hidden_connect(self, fn: cst.FunctionDef) -> None:
        """Refuse to write a connection into workflow `fn` where `connect` is
        a node there, or gone: a person who reads the file would take the one
        for the other."""
        reading = self._reading(fn, ["connect"])
        if any(reading.given_by(giver).get("connect") for giver in givers(fn.body)):
            message = "A node of this workflow is named 'connect'. Give it another name"
        elif "connect" in self._deleted_names(surely=True) and "connect" not in locals_of(fn):
            message = "This file deletes the name 'connect'. Take it out of that line"
        else:
            return
        raise RewriteError(
            message=f"{message}, then try again.",
            diagnostic={"code": "name_exists", "name": "connect"},
        )

    def _import_connect(self, callee: cst.Name | cst.Attribute) -> None:
        """Import what `_connect_named` gave where the file does not bind it."""
        name = callee.value if isinstance(callee, cst.Name) else _dotted_name(callee.value)
        if self._binds(name, builtins=False):
            return
        if isinstance(callee, cst.Name):
            self._set_module(self._ensure_import(self.module, "wfpy", [name], plain=True))
            return
        line = cst.SimpleStatementLine([
            cst.Import(names=[cst.ImportAlias(name=cst.Name(name))])
        ])
        body = self._placed_import(list(self.module.body), line, name)
        self._set_module(self.module.with_changes(body=body))


class _PortBaseTransformer(cst.CSTTransformer):
    """Edits the declaration of port `port_name` in the `class Ports` of the
    class `target` (the node itself: a file may have two classes of the
    name, each a factory's). The declaration is found by its name, as
    `Name = Port[...](...)` or `Name: ... = ...`; `direction` only tells two
    declarations of the name apart, and never skips the one there is."""

    def __init__(self, target: cst.ClassDef, direction: str, port_name: str) -> None:
        self.target = target
        self.entity = target.name.value
        self.direction = _PORT_DIRECTIONS.get(direction, direction) if direction else ""
        self.port_name = port_name
        self._in_entity = False
        self._in_ports_class = False
        self._action_depth = 0
        self.found = False
        self._chosen = self._declarations()

    def _declarations(self) -> set[int]:
        """The declarations of the port: by name; by direction too where the
        name is declared more than once."""
        ports = next(
            (stmt for stmt in self.target.body.body if isinstance(stmt, cst.ClassDef) and stmt.name.value == "Ports"),
            None,
        )
        declared: list[cst.BaseSmallStatement] = []
        for line in ports.body.body if ports is not None else []:
            if isinstance(line, cst.SimpleStatementLine):
                for small in line.body:
                    if self._declares(small):
                        declared.append(small)
        if len(declared) > 1 and self.direction:
            by_direction = [small for small in declared if self._direction_of(small) == self.direction]
            if by_direction:
                declared = by_direction
        return {id(small) for small in declared}

    def _declares(self, node: cst.CSTNode) -> bool:
        if isinstance(node, cst.Assign):
            targets = [t.target for t in node.targets]
        elif isinstance(node, cst.AnnAssign):
            targets = [node.target]
        else:
            return False
        return any(isinstance(t, cst.Name) and t.value == self.port_name for t in targets)

    @staticmethod
    def _direction_of(node: cst.BaseSmallStatement) -> str:
        value = getattr(node, "value", None)
        if isinstance(value, cst.Call):
            for arg in value.args:
                if arg.keyword is not None and arg.keyword.value == "direction":
                    return _string_value(arg.value) or ""
        return "inout"

    def visit_ClassDef(self, node: cst.ClassDef) -> bool:
        if not self._in_entity:
            if node is self.target:
                self._in_entity = True
                return True
            return True  # the target may be nested (a factory's class)
        if node.name.value == "Ports":
            self._in_ports_class = True
            return True
        return False

    def leave_ClassDef(self, original_node: cst.ClassDef, updated_node: cst.ClassDef) -> cst.ClassDef:
        if original_node.name.value == "Ports" and self._in_ports_class:
            self._in_ports_class = False
        if original_node is self.target:
            self._in_entity = False
        return updated_node

    def _matches_port_assign(self, node: cst.CSTNode) -> bool:
        return self._in_ports_class and id(node) in self._chosen


class _PortRenameTransformer(_PortBaseTransformer):
    def __init__(
        self,
        target: cst.ClassDef,
        direction: str,
        port_name: str,
        new_name: str,
        replacements: dict[int, cst.CSTNode] | None = None,
        names_it: Callable[[str | None, str], bool] | None = None,
    ) -> None:
        super().__init__(target, direction, port_name)
        self.new_name = new_name
        # Whether a key of an action names the port (`_keys_of_port`): the
        # word may be another port's name.
        self._names_it = names_it or (lambda key, _side: key == port_name)
        # Strings of the class's @agent the rename follows, by the `id` of
        # the string each replaces (`rename_port`).
        self._replacements = replacements or {}
        self.replaced = 0

    def on_leave(self, original_node: cst.CSTNode, updated_node: cst.CSTNode) -> Any:
        replacement = self._replacements.get(id(original_node))
        if replacement is not None:
            self.replaced += 1
            return replacement
        return super().on_leave(original_node, updated_node)

    def leave_Assign(self, original_node: cst.Assign, updated_node: cst.Assign) -> cst.Assign:
        if not self._matches_port_assign(original_node):
            return updated_node
        self.found = True
        targets = [
            t.with_changes(target=cst.Name(self.new_name))
            if isinstance(t.target, cst.Name) and t.target.value == self.port_name
            else t
            for t in updated_node.targets
        ]
        return updated_node.with_changes(targets=targets)

    def leave_AnnAssign(self, original_node: cst.AnnAssign, updated_node: cst.AnnAssign) -> cst.AnnAssign:
        if not self._matches_port_assign(original_node):
            return updated_node
        self.found = True
        return updated_node.with_changes(target=cst.Name(self.new_name))

    def visit_FunctionDef(self, node: cst.FunctionDef) -> bool:
        if self._in_entity and not self._in_ports_class and (
            any(_decorator_name(d) == "action" for d in node.decorators) or node.name.value == "action"
        ):
            self._action_depth += 1
        return True

    def leave_FunctionDef(self, original_node: cst.FunctionDef, updated_node: cst.FunctionDef) -> cst.FunctionDef:
        if self._in_entity and not self._in_ports_class and (
            any(_decorator_name(d) == "action" for d in original_node.decorators) or original_node.name.value == "action"
        ):
            self._action_depth -= 1
        return updated_node

    def leave_Decorator(self, original_node: cst.Decorator, updated_node: cst.Decorator) -> cst.Decorator:
        """`@action(consumes={"Old": 1}, produces=...)` of the class."""
        if not self._in_entity or _decorator_name(original_node) != "action":
            return updated_node
        call = updated_node.decorator
        if not isinstance(call, cst.Call):
            return updated_node
        args = [
            arg.with_changes(
                value=self._renamed_keys(
                    arg.value, "in" if arg.keyword.value == "consumes" else "out"
                )
            )
            if arg.keyword is not None and arg.keyword.value in ("consumes", "produces") and isinstance(arg.value, cst.Dict)
            else arg
            for arg in call.args
        ]
        return updated_node.with_changes(decorator=call.with_changes(args=args))

    def leave_Return(self, original_node: cst.Return, updated_node: cst.Return) -> cst.Return:
        """`return {"Old": ...}` of an action of the class."""
        if self._in_entity and self._action_depth > 0 and isinstance(updated_node.value, cst.Dict):
            return updated_node.with_changes(value=self._renamed_keys(updated_node.value, "out"))
        return updated_node

    def _renamed_keys(self, mapping: cst.Dict, side: str) -> cst.Dict:
        elements = [
            element.with_changes(key=_quoted_like(element.key, self.new_name))
            if isinstance(element, cst.DictElement)
            and isinstance(element.key, cst.SimpleString)
            and _string_value(element.key) == self.port_name
            and self._names_it(self.port_name, side)
            else element
            for element in mapping.elements
        ]
        return mapping.with_changes(elements=elements)

    def leave_Attribute(self, original_node: cst.Attribute, updated_node: cst.Attribute) -> cst.Attribute:
        """`Entity.Old`, read off the class."""
        if isinstance(original_node.value, cst.Name):
            if original_node.value.value == self.entity and original_node.attr.value == self.port_name:
                return updated_node.with_changes(attr=cst.Name(self.new_name))
        return updated_node


class _PortTypeTransformer(_PortBaseTransformer):
    def __init__(self, target: cst.ClassDef, direction: str, port_name: str, new_type: str) -> None:
        super().__init__(target, direction, port_name)
        self.new_type = new_type

    def _retyped(self, node: cst.BaseExpression | None) -> cst.BaseExpression | None:
        """`Port[T](...)` (or the annotation `Port[T]`) with the new type."""
        func = node.func if isinstance(node, cst.Call) else node
        if not isinstance(func, cst.Subscript) or _dotted_name(func.value).rsplit(".", 1)[-1] != "Port":
            return None
        new_func = func.with_changes(
            slice=[cst.SubscriptElement(slice=cst.Index(value=_parse_user_expression(self.new_type, f"the type of port '{self.port_name}'", subscript=True)))]
        )
        self.found = True
        return node.with_changes(func=new_func) if isinstance(node, cst.Call) else new_func

    def leave_Assign(self, original_node: cst.Assign, updated_node: cst.Assign) -> cst.Assign:
        if not self._matches_port_assign(original_node):
            return updated_node
        value = self._retyped(updated_node.value)
        return updated_node.with_changes(value=value) if value is not None else updated_node

    def leave_AnnAssign(self, original_node: cst.AnnAssign, updated_node: cst.AnnAssign) -> cst.AnnAssign:
        if not self._matches_port_assign(original_node):
            return updated_node
        annotation = self._retyped(updated_node.annotation.annotation)
        value = self._retyped(updated_node.value)
        changes: dict[str, Any] = {}
        if annotation is not None:
            changes["annotation"] = updated_node.annotation.with_changes(annotation=annotation)
        if value is not None:
            changes["value"] = value
        return updated_node.with_changes(**changes) if changes else updated_node
