"""Internal validator registry and execution helpers for the runtime."""

from __future__ import annotations

import dataclasses
import importlib.util
import json
import logging
import math
import os
import re
import subprocess
import sys
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy._project_imports import from_source
from wfpy._stdio_runtime import say
from wfpy.types import PortDescriptor

if TYPE_CHECKING:
    from wfpy.core import WorkflowDef

logger = logging.getLogger("wfpy")

ValidationMode = str  # "off" | "warn" | "enforce"

VALIDATOR_DEFAULT_TIMEOUT_MS = 10_000
"""Default timeout (ms) for module/MCP validators."""


@dataclasses.dataclass
class ValidatorSpec:
    """Specification for a single validator."""

    kind: str  # "builtin" | "module" | "mcp"
    module: str | None = None  # For kind=module
    export: str | None = None  # For kind=module (default: "default")
    server: str | None = None  # For kind=mcp
    tool: str | None = None  # For kind=mcp
    timeout_ms: int = VALIDATOR_DEFAULT_TIMEOUT_MS


@dataclasses.dataclass
class ValidatorDiagnostic:
    """A single diagnostic from a validator execution."""

    code: str
    message: str
    severity: str = "error"  # "error" | "warning" | "info"
    location: dict[str, str] | None = None


@dataclasses.dataclass
class ValidationResult:
    """Result of running one validator."""

    ok: bool
    diagnostics: list[ValidatorDiagnostic] = dataclasses.field(default_factory=list)


@dataclasses.dataclass
class LoadedValidatorRegistry:
    """In-memory representation of loaded validator configurations."""

    mode: ValidationMode
    source: str | None = None  # path to wf-validators.json
    specs: dict[str, ValidatorSpec] = dataclasses.field(default_factory=dict)
    module_cache: dict[str, Any] = dataclasses.field(default_factory=dict)
    mcp_bridge_cmd: str | None = None
    mcp_bridge_args: list[str] = dataclasses.field(default_factory=list)
    mcp_allowlist: list[str] = dataclasses.field(default_factory=list)


def normalize_validation_mode(options: dict[str, Any] | None = None) -> ValidationMode:
    """Determine the validation mode from options / env.

    Priority: options['validate'] -> WF_PORT_VALIDATION_MODE env -> 'enforce'.
    """

    raw = ""
    if options:
        raw = str(options.get("validate", "")).strip().lower()
    if not raw:
        raw = os.environ.get("WF_PORT_VALIDATION_MODE", "enforce").strip().lower()
    if raw in ("off", "warn", "enforce"):
        return raw
    raise ValueError(f"Invalid validation mode '{raw}'. Expected: off, warn, enforce.")


# ── A workflow input given as text ────────────────────────────────────────

#: The words a ``bool`` input is given as, in any case.
_BOOL_WORDS = {
    "true": True, "yes": True, "on": True, "1": True,
    "false": False, "no": False, "off": False, "0": False,
}
#: An integer, and a number, as an input's text gives them: ASCII digits
#: (Python's own ``int()`` takes every script's digits, ``١٢``, and ``1_000``).
_INT = re.compile(r"[+-]?[0-9]+")
_FLOAT = re.compile(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?")
#: What the text of an input of each plain type has to be.
_EXPECTED = {
    str: "a text",
    int: "an integer (ASCII digits, a sign before them)",
    float: "a finite number (ASCII digits, a decimal point, an exponent)",
    bool: "true or false (yes or no, on or off, 1 or 0)",
}


class _NotOf(ValueError):
    """A text that is not of the type it is read as: what it should be."""

    def __init__(self, expected: str) -> None:
        super().__init__(expected)
        self.expected = expected


def _type_name(declared: Any) -> str:
    """*declared* as Python 3.10 and newer write it alike (``int | None``,
    ``list[str]``, ``Literal['a']``)."""
    from typing import Literal, get_args, get_origin

    declared = _unwrapped(declared)
    members = _union_members(declared)
    if members is not None:
        return " | ".join(_type_name(member) for member in members)
    if declared is type(None):
        return "None"
    if declared is Ellipsis:
        return "..."
    origin, args = get_origin(declared), get_args(declared)
    if origin is Literal:
        return "Literal[" + ", ".join(repr(arg) for arg in args) + "]"
    if origin is not None and args:
        return f"{_type_name(origin)}[{', '.join(_type_name(arg) for arg in args)}]"
    if isinstance(declared, type):
        return declared.__name__
    return str(declared).replace("typing.", "").replace("wfpy.types.", "")


def _unwrapped(declared: Any) -> Any:
    from typing import Annotated, get_args, get_origin

    while get_origin(declared) is Annotated:
        declared = get_args(declared)[0]
    return declared


def _union_members(declared: Any) -> tuple[Any, ...] | None:
    from types import UnionType
    from typing import Union, get_args, get_origin

    origin = get_origin(declared)
    return get_args(declared) if origin is Union or origin is UnionType else None


def _resource_kind(declared: Any) -> str | None:
    """``file``, ``folder``, ``url`` or ``""`` (a resource of no kind) for a
    resource type (``File``, ``Resource``, an instance of one); None for
    any other type."""
    from wfpy.types import File, Resource

    if isinstance(declared, Resource):
        kind = declared.kind.strip().lower()
    elif isinstance(declared, type) and issubclass(declared, Resource):
        kind = "file" if issubclass(declared, File) else ""
    else:
        return None
    if kind in {"dir", "directory"}:
        return "folder"
    if kind in {"http", "https", "url"}:
        return "url"
    return kind if kind in {"file", "folder"} else ""


def read_undeclared(text: str) -> Any:
    """A text given on the command line to an input of no declared type, or
    of ``Any`` or ``object``: an integer, a number, JSON, the absolute path
    of a file or folder that exists (``~`` at its start read as the home
    folder when what it then names exists), or the text (as wfpy 1.4 read
    every input)."""
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    if text.startswith(("{", "[", '"')):
        try:
            return json.loads(text)
        except ValueError:
            pass
    if text and Path(text).exists():
        return str(Path(text).resolve())
    home = _home_expanded(text)
    if home != text and Path(home).exists():
        return str(Path(home).resolve())
    return text


def _home_expanded(text: str) -> str:
    """*text* with a leading ``~`` or ``~user`` read as a shell reads it (the
    home folder; a user the system does not know left as typed)."""
    return os.path.expanduser(text) if text.startswith("~") else text


def _json_string(text: str) -> str | None:
    """The string *text* is when it is one whole JSON string literal (the
    IDE's ``"hello world"``), else None."""
    if not text.startswith('"'):
        return None
    try:
        value = json.loads(text)
    except ValueError:
        return None
    return value if isinstance(value, str) else None


def _guess(text: str) -> Any:
    """A text given to an input of a type wfpy does not read (``Any``, a
    class of the workflow's own): an integer, a number, JSON, or the text;
    never a path, which is a ``File`` or ``Path`` input's reading only."""
    stripped = text.strip()
    if _INT.fullmatch(stripped):
        return int(stripped)
    if _FLOAT.fullmatch(stripped) and math.isfinite(float(stripped)):
        return float(stripped)
    if stripped.startswith(("{", "[", '"')):
        try:
            return json.loads(stripped)
        except ValueError:
            pass
    return text


def _fits(value: Any, declared: Any) -> bool:
    """Whether a value JSON gave (an item of a list, a value of a dict) is
    of *declared*, where wfpy reads that type; any other type takes it."""
    from typing import Literal, get_args, get_origin

    declared = _unwrapped(declared)
    if declared is Any or declared is object:
        return True
    members = _union_members(declared)
    if members is not None:
        return any(_fits(value, m) for m in members)
    if declared is type(None):
        return value is None
    origin, args = get_origin(declared), get_args(declared)
    if origin is Literal:
        return value in args
    base = origin if origin is not None else declared
    if base is str:
        return isinstance(value, str)
    if base is bool:
        return isinstance(value, bool)
    if base is int:
        return isinstance(value, int) and not isinstance(value, bool)
    if base is float:
        return (
            isinstance(value, (int, float))
            and not isinstance(value, bool)
            and math.isfinite(value)
        )
    if base in (list, tuple):
        if not isinstance(value, list):
            return False
        if base is tuple and args and args[-1] is not Ellipsis:
            return len(value) == len(args) and all(map(_fits, value, args))
        return not args or all(_fits(item, args[0]) for item in value)
    if base is dict:
        if not isinstance(value, dict):
            return False
        return not args or all(
            _fits(k, args[0]) and _fits(v, args[1]) for k, v in value.items()
        )
    return True


def _read(text: str, declared: Any, command_line: bool) -> Any:
    """*text* read as *declared* (see `read_input_text`); `_NotOf` when it
    is not one."""
    from pathlib import PurePath
    from typing import Literal, get_args, get_origin

    declared = _unwrapped(declared)
    if declared is Any or declared is object:
        return read_undeclared(text) if command_line else text
    members = _union_members(declared)
    if members is not None:
        others = [m for m in members if m is not type(None)]
        if len(others) < len(members) and (
            text == "null" or (text == "" and str not in map(_unwrapped, others))
        ):
            return None
        expected = []
        for member in others:
            try:
                return _read(text, member, command_line)
            except _NotOf as exc:
                expected.append(exc.expected)
        if len(others) < len(members):
            expected.append("null")
        raise _NotOf(" or ".join(expected))
    kind = _resource_kind(declared)
    if kind is not None or (isinstance(declared, type) and issubclass(declared, PurePath)):
        if not command_line or kind == "url":
            return text
        if kind != "":
            # A path as a shell reads it: `~` or `~user` at its start is
            # that home folder (zsh leaves `-i X=~/a.png` as typed).
            text = _home_expanded(text)
        path = Path(text)
        if text and path.exists():
            return str(path.resolve())
        if kind in ("file", "folder"):
            # One that is not there is given as its path, made absolute (a
            # file the run is to make, a folder a tool fills): the line
            # before the run says it (`read_input_text`).
            if not text:
                raise _NotOf(f"the path of a {kind}")
            return os.path.abspath(text)
        return text  # a `Path`, or a `Resource`'s opaque locator
    origin, args = get_origin(declared), get_args(declared)
    if origin is Literal:
        for value in args:
            if text == (value if isinstance(value, str) else json.dumps(value)):
                return value
        # One whole JSON string is that string, as for a `str`.
        decoded = _json_string(text) if command_line else None
        if decoded is not None and decoded in [v for v in args if isinstance(v, str)]:
            return decoded
        raise _NotOf("one of " + ", ".join(json.dumps(v) for v in args))
    base = origin if origin is not None else declared
    stripped = text.strip()
    if base is str:
        # The IDE gives a str input as one JSON string (its quotes and
        # escapes): decoded, as before. Any other text is as typed.
        decoded = _json_string(text) if command_line else None
        return text if decoded is None else decoded
    if base is bool:
        if stripped.lower() in _BOOL_WORDS:
            return _BOOL_WORDS[stripped.lower()]
        raise _NotOf(_EXPECTED[bool])
    if base is int:
        if _INT.fullmatch(stripped):
            return int(stripped)
        raise _NotOf(_EXPECTED[int])
    if base is float:
        if _FLOAT.fullmatch(stripped) and math.isfinite(float(stripped)):
            return float(stripped)
        raise _NotOf(_EXPECTED[float])
    if base in (list, tuple, dict):
        what = "a JSON object" if base is dict else "a JSON list"
        if args and args[-1] is not Ellipsis and base is tuple:
            what += " of " + ", ".join(_type_name(a) for a in args)
        elif args:
            what += " of " + _type_name(args[-1] if base is dict else args[0])
        try:
            value = json.loads(text)
        except ValueError:
            raise _NotOf(what) from None
        if not _fits(value, declared):
            raise _NotOf(what)
        return tuple(value) if base is tuple else value
    return _guess(text) if command_line else text


def read_input_text(
    name: str, text: str, declared: Any, workflow: str = "", *, command_line: bool = False
) -> Any:
    """The value of workflow input ``name`` given as ``text``, read by the
    type declared for it (``inputs=`` or its ``Ports``):

    - ``str``: the text; on the command line, a text that is one whole JSON
      string (the IDE's ``"hello world"``) is decoded, for a ``str``, the
      ``str`` of a union, and a ``Literal`` of strings, and no other type;
    - ``int``: ASCII digits, a sign before them; ``float``: a finite number
      in ASCII digits, with a decimal point or an exponent; ``bool``:
      ``true``/``false``, ``yes``/``no``, ``on``/``off``, ``1``/``0``;
    - ``list``, ``tuple``, ``dict``: JSON, each item checked where the type
      names it (``list[int]``); ``Literal[...]``: one of its values;
    - ``X | None``: ``null`` is None, and so is the empty text unless ``X``
      takes a ``str``; a union of several: the first member that reads it;
    - on the command line, ``File`` (and a ``Resource`` of kind ``file`` or
      ``folder``): its path, made absolute; one where nothing is is given
      too, said in a line before the run (an empty text is refused);
      ``Path`` and a ``Resource`` of no kind: made absolute when it exists,
      the text otherwise (a file to make, an opaque locator); a URL
      resource: the text;
    - on the command line, ``Any`` and ``object``: as an input of no
      declared type (`read_undeclared`: a number, JSON, the absolute path of
      a file or folder that exists, or the text); a type of the workflow's
      own: an integer, a number, JSON, or the text; never a path.

    A text that is not one of its type is refused, with a message naming
    the input and the type."""
    try:
        value = _read(text, declared, command_line)
    except _NotOf as exc:
        of = f" of workflow {workflow!r}" if workflow else ""
        raise ValueError(
            f"input {name!r}{of} is declared {_type_name(declared)}: {text!r} is not "
            f"{exc.expected}"
        ) from None
    if command_line:
        _say_a_path_with_nothing_there(name, value, declared)
    return value


def _say_a_path_with_nothing_there(name: str, value: Any, declared: Any) -> None:
    """One line before the run for a ``File`` input (a folder ``File``, a
    ``Resource`` of kind ``file`` or ``folder``) whose path names nothing:
    the run is given the path, not refused."""
    kinds = {
        kind
        for member in (_union_members(_unwrapped(declared)) or (_unwrapped(declared),))
        if (kind := _resource_kind(_unwrapped(member))) in ("file", "folder")
    }
    if not kinds or not isinstance(value, str) or not os.path.isabs(value):
        return
    if os.path.exists(value):
        return
    what = " or ".join(sorted(kinds))
    say(
        f"wfpy: input {name!r} names {value}, where there is no {what}; the run is given "
        "that path",
        file=sys.stderr,
        flush=True,
    )


def read_workflow_inputs(
    workflow: str, declared: dict[str, Any], inputs: dict[str, Any] | None
) -> dict[str, Any] | None:
    """The inputs ``run()`` is given, as ``wfpy run -i`` reads its text: a
    ``str`` value of a declared input is read by its type
    (`read_input_text`), or refused; a ``str``, ``File`` or ``Path`` input
    keeps it as given; every other value is the caller's, as given."""
    if not inputs:
        return inputs
    read = dict(inputs)
    for name, value in inputs.items():
        if isinstance(value, str) and declared.get(name) is not None:
            read[name] = read_input_text(name, value, declared[name], workflow)
    return read


_REFUSAL = "_wfpy_refusal"


def refused(exc: BaseException, said: str | None = None) -> BaseException:
    """*exc*, marked as ``run()``'s refusal of what it was given, before the
    run started: ``wfpy run`` prints *said* (or the error's own words) as
    ``Error: ...``, with no traceback but under ``--verbose``. The error
    keeps its type and its words for a library caller."""
    setattr(exc, _REFUSAL, str(exc) if said is None else said)
    return exc


def refusal(exc: BaseException) -> str | None:
    """The words of a refusal marked by `refused`; None for any other error."""
    said = getattr(exc, _REFUSAL, None)
    return said if isinstance(said, str) else None


#: The host's error codes that are a fault of wfpy's own client, not a
#: message to the person: their traceback is kept.
_WFPYS_OWN_HOST_CODES = frozenset({"bad-request"})


class FileGone(FileNotFoundError):
    """A file a token names is not there when wfpy copies it (a run
    continued from its journal whose stopped run's file was removed or
    moved): wfpy's message to the person about their files."""


def told_to_the_person(exc: BaseException) -> str | None:
    """What ``wfpy run`` prints of an error that is wfpy's message to the
    person, about their files, settings, inputs or models, as ``Error:
    <it>`` with no traceback (but with ``--verbose``); None for any other
    error, a fault of wfpy's or of the person's code, which keeps its
    traceback. The one place the line is drawn
    (``tests/test_cli_refusals.py`` holds its table):

    - what ``run()`` refused before the run started (`refused`);
    - a connectors file's setting refused (``connectors.SettingRefused``),
      and its kinds: a model no table defines, refused before anything is
      made (``connectors.Refusal``, ``_generation_runtime.UnknownModel``),
      and the server an ``http-media`` agent names, refused at its firing
      (``_http_media_runtime.resolve_server``);
    - a model host's answer (``ModelHostError``) but ``bad-request``, which
      is wfpy's own client's fault; a host that died, could not start,
      passed a bound or was interrupted; an ``http-media`` request's
      ``Failure``: the firing's line said it whole, and the traceback shows
      only wfpy's wait for the answer;
    - an input that a generation cannot be given, a file that is not there or
      is no text (``_generation_runtime.InputRefused``);
    - a file a token names, gone when wfpy copies it (`FileGone`);
    - a value sent on a port that cannot be copied (`_tokens.TokenNotCopied`):
      the task that made it has returned, and the traceback shows only wfpy.
    - a call of ``if_()`` or of ``loop()``, which wfpy no longer has
      (``graph.ControlRefused``);
    - a node, or its class, that does what the model forbids
      (``_node_rules.NodeRuleBroken``), which says its place in the source;
    - a port a workflow's body used as a value (``_port_value.PortIsNoValue``);
    - a connection that a rule of the model forbids, refused as the workflow
      is built, before anything is made (``graph.ConnectionRefused``).
    """
    from wfpy._generation_runtime import InputRefused
    from wfpy._http_media_runtime import Failure
    from wfpy._model_host_client import (
        ModelHostDied,
        ModelHostError,
        ModelHostInterrupted,
        ModelHostStartError,
        ModelHostTimeout,
    )
    from wfpy._node_rules import NodeRuleBroken
    from wfpy._port_value import PortIsNoValue
    from wfpy._tokens import TokenNotCopied
    from wfpy.connectors import SettingRefused
    from wfpy.graph import ConnectionRefused, ControlRefused

    said = refusal(exc)
    if said is not None:
        return said
    if isinstance(exc, ModelHostError):
        return None if exc.code in _WFPYS_OWN_HOST_CODES else str(exc)
    told = (
        SettingRefused,
        ModelHostDied,
        ModelHostTimeout,
        ModelHostStartError,
        ModelHostInterrupted,
        Failure,
        InputRefused,
        FileGone,
        NodeRuleBroken,
        TokenNotCopied,
        ControlRefused,
        PortIsNoValue,
        ConnectionRefused,
    )
    return str(exc) if isinstance(exc, told) else None


def check_input_names(wf_def: WorkflowDef, read: Iterable[str], inputs: dict[str, Any]) -> None:
    """Refuse a value that no node would be given, naming the inputs that this
    build reads (*read*: the names its plan takes a token on). The workflow does
    not declare the input, or it does and nothing is connected to it: the
    `connect()` may be in the arm of an `if` that the arguments leave out."""
    names, workflow = sorted(read), wf_def.name or ""
    code = getattr(wf_def.builder_fn, "__code__", None)
    takes = code is not None and code.co_argcount + code.co_kwonlyargcount > 0
    given = " with these arguments" if takes else ""
    listed = ", ".join(names)
    for name in inputs:
        if name in names:
            continue
        if name in wf_def.input_names:
            has = f"the inputs it reads are {listed}" if names else "it reads no input"
            raise refused(ValueError(
                f"nothing reads the input {name!r}{given}, though workflow {workflow!r} "
                f"declares it; {has}. {_how_it_is_read(wf_def, name, takes)}"
            ))  # fmt: skip
        if set(wf_def.input_names) <= set(names):
            has = f"its inputs are {listed}" if names else "it has no inputs"
        elif names:
            has = f"the inputs it reads{given} are {listed}"
        else:
            has = f"it reads no input{given}"
        raise refused(ValueError(f"workflow {workflow!r} has no input {name!r}; {has}"))


def _how_it_is_read(wf_def: WorkflowDef, name: str, takes: bool) -> str:
    """What to do about the input *name*, which nothing of this build reads:
    the block of the body whose `connect()` takes it is said, where the source
    shows one. *takes*: whether the workflow has arguments, which are their
    defaults in a workflow that is run on its own."""
    from wfpy._block_frames import Sources

    code = getattr(wf_def.builder_fn, "__code__", None)
    sources = Sources()
    body = sources.body(code.co_filename, code.co_firstlineno) if code is not None else None
    block = sources.connects_input(body, name) if body is not None else None
    if body is not None and block is not None:
        where = (
            f"The connect() of {name!r} is under the \"{block.kind}\" at line {block.line} "
            f"of {Path(body.file).name}. "
        )
        if takes:
            return f"{where}Leave the input out, or change the defaults of the arguments."
        return f"{where}Leave the input out, or connect it to a node outside that block."
    if takes:
        return (
            "Leave the input out, connect it to a node, or change the defaults of the arguments."
        )
    return "Leave the input out, or connect it to a node."


def _find_nearest_file(start_dir: str, filename: str) -> str | None:
    """Walk up from *start_dir* looking for *filename*."""

    cur = Path(start_dir).resolve()
    while True:
        candidate = cur / filename
        if candidate.is_file():
            return str(candidate)
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return None


def _parse_validator_registry(raw: dict[str, Any]) -> dict[str, ValidatorSpec]:
    """Parse the ``validators`` section of a wf-validators.json file."""

    specs: dict[str, ValidatorSpec] = {}
    validators = raw.get("validators", {})
    if not isinstance(validators, dict):
        return specs
    for vid, vdef in validators.items():
        if not isinstance(vdef, dict):
            continue
        kind = vdef.get("kind", "")
        if kind not in ("builtin", "module", "mcp"):
            continue
        specs[vid] = ValidatorSpec(
            kind=kind,
            module=vdef.get("module"),
            export=vdef.get("export"),
            server=vdef.get("server"),
            tool=vdef.get("tool"),
            timeout_ms=vdef.get("timeoutMs", VALIDATOR_DEFAULT_TIMEOUT_MS),
        )
    return specs


def load_validator_registry(
    source_path: str,
    options: dict[str, Any] | None = None,
) -> LoadedValidatorRegistry:
    """Load the validator registry.

    Seeds builtin validators (``json.parse``, ``xml.wellFormed``), then
    merges any ``wf-validators.json`` found by walking up from *source_path*.
    """

    mode = normalize_validation_mode(options)
    specs: dict[str, ValidatorSpec] = {
        "json.parse": ValidatorSpec(kind="builtin"),
        "xml.wellFormed": ValidatorSpec(kind="builtin"),
    }

    registry_path = None
    if options:
        registry_path = options.get("validator_registry_path")
    if not registry_path:
        registry_path = os.environ.get("WF_VALIDATOR_REGISTRY_PATH")

    if not registry_path and source_path:
        source_dir = os.path.dirname(os.path.abspath(source_path))
        registry_path = _find_nearest_file(source_dir, "wf-validators.json")

    source_field = None
    if registry_path and os.path.isfile(registry_path):
        try:
            raw = json.loads(Path(registry_path).read_text())
            user_specs = _parse_validator_registry(raw)
            specs.update(user_specs)
            source_field = registry_path
        except (json.JSONDecodeError, OSError):
            pass

    bridge_cmd = None
    if options:
        bridge_cmd = options.get("validator_mcp_bridge_cmd")
    if not bridge_cmd:
        bridge_cmd = os.environ.get("WF_VALIDATOR_MCP_BRIDGE_CMD")

    bridge_args_str = ""
    if options:
        bridge_args_str = str(options.get("validator_mcp_bridge_args", ""))
    if not bridge_args_str:
        bridge_args_str = os.environ.get("WF_VALIDATOR_MCP_BRIDGE_ARGS", "")
    bridge_args = bridge_args_str.split() if bridge_args_str else []

    allowlist_str = ""
    if options:
        allowlist_str = str(options.get("validator_mcp_allowlist", ""))
    if not allowlist_str:
        allowlist_str = os.environ.get("WF_VALIDATOR_MCP_ALLOWLIST", "")
    allowlist = [s.strip() for s in allowlist_str.split(",") if s.strip()] if allowlist_str else []

    return LoadedValidatorRegistry(
        mode=mode,
        source=source_field,
        specs=specs,
        mcp_bridge_cmd=bridge_cmd or None,
        mcp_bridge_args=bridge_args,
        mcp_allowlist=allowlist,
    )


def _check_xml_well_formed(text: str) -> ValidationResult:
    """Check XML well-formedness using a simple tag-stack parser."""

    tag_re = re.compile(r"<(/?)(\w[\w:\-.]*)([^>]*?)(/?)>")
    stack: list[str] = []
    for match in tag_re.finditer(text):
        is_close = bool(match.group(1))
        tag_name = match.group(2)
        is_self_close = bool(match.group(4))
        if is_self_close:
            continue
        if is_close:
            if not stack:
                return ValidationResult(
                    ok=False,
                    diagnostics=[
                        ValidatorDiagnostic(
                            code="XML_WELL_FORMED",
                            message=(
                                f"Unexpected closing tag </{tag_name}> with no matching open tag."
                            ),
                        )
                    ],
                )
            if stack[-1] != tag_name:
                return ValidationResult(
                    ok=False,
                    diagnostics=[
                        ValidatorDiagnostic(
                            code="XML_WELL_FORMED",
                            message=f"Mismatched tags: expected </{stack[-1]}>, found </{tag_name}>.",
                        )
                    ],
                )
            stack.pop()
        else:
            stack.append(tag_name)
    if stack:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="XML_WELL_FORMED",
                    message=f"Unclosed tags: {', '.join(stack)}.",
                )
            ],
        )
    return ValidationResult(ok=True)


def _execute_builtin_validator(validator_id: str, file_path: str) -> ValidationResult:
    """Execute a builtin validator against a file."""

    try:
        text = Path(file_path).read_text(errors="replace")
    except OSError as exc:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_READ_ERROR",
                    message=f"Cannot read file: {exc}",
                    location={"path": file_path},
                )
            ],
        )

    if validator_id == "json.parse":
        try:
            json.loads(text)
            return ValidationResult(ok=True)
        except (json.JSONDecodeError, ValueError) as exc:
            return ValidationResult(
                ok=False,
                diagnostics=[
                    ValidatorDiagnostic(
                        code="JSON_PARSE",
                        message=str(exc),
                        location={"path": file_path},
                    )
                ],
            )
    if validator_id == "xml.wellFormed":
        result = _check_xml_well_formed(text)
        if not result.ok:
            for diagnostic in result.diagnostics:
                if diagnostic.location is None:
                    diagnostic.location = {"path": file_path}
        return result

    return ValidationResult(
        ok=False,
        diagnostics=[
            ValidatorDiagnostic(
                code="VAL_UNKNOWN_BUILTIN",
                message=f"Unknown builtin validator: '{validator_id}'.",
            )
        ],
    )


def _normalize_validation_result(raw: Any) -> ValidationResult:
    """Normalize a raw validator return value into a ValidationResult."""

    if isinstance(raw, ValidationResult):
        return raw
    if isinstance(raw, dict):
        ok = bool(raw.get("ok", False))
        diagnostics: list[ValidatorDiagnostic] = []
        for item in raw.get("diagnostics", []):
            if isinstance(item, dict):
                diagnostics.append(
                    ValidatorDiagnostic(
                        code=item.get("code", "UNKNOWN"),
                        message=item.get("message", ""),
                        severity=item.get("severity", "error"),
                        location=item.get("location"),
                    )
                )
            elif isinstance(item, ValidatorDiagnostic):
                diagnostics.append(item)
        return ValidationResult(ok=ok, diagnostics=diagnostics)
    if isinstance(raw, bool):
        return ValidationResult(ok=raw)
    return ValidationResult(
        ok=False,
        diagnostics=[
            ValidatorDiagnostic(
                code="VAL_NORMALIZE",
                message=f"Cannot normalize validator result of type {type(raw).__name__}.",
            )
        ],
    )


def _execute_module_validator(
    validator_id: str,
    spec: ValidatorSpec,
    file_path: str,
    registry: LoadedValidatorRegistry,
    *,
    port_name: str = "",
    entity_name: str = "",
    workflow_name: str = "",
    parameters: dict[str, Any] | None = None,
) -> ValidationResult:
    """Execute a module validator by dynamically importing a Python module."""

    if not spec.module:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MODULE_MISSING",
                    message=f"Validator '{validator_id}' has kind=module but no 'module' path.",
                )
            ],
        )

    export_name = spec.export or "validate"
    module_obj = registry.module_cache.get(spec.module)

    if module_obj is None:
        try:
            module_spec = from_source(
                importlib.util.spec_from_file_location(
                    f"__wfpy_validator_{validator_id}__",
                    spec.module,
                )
            )
            if module_spec is None or module_spec.loader is None:
                return ValidationResult(
                    ok=False,
                    diagnostics=[
                        ValidatorDiagnostic(
                            code="VAL_MODULE_LOAD",
                            message=(
                                f"Cannot load module '{spec.module}' for validator '{validator_id}'."
                            ),
                        )
                    ],
                )
            module_obj = importlib.util.module_from_spec(module_spec)
            module_spec.loader.exec_module(module_obj)
            registry.module_cache[spec.module] = module_obj
        except Exception as exc:  # noqa: BLE001
            return ValidationResult(
                ok=False,
                diagnostics=[
                    ValidatorDiagnostic(
                        code="VAL_MODULE_LOAD",
                        message=f"Failed to import '{spec.module}': {exc}",
                    )
                ],
            )

    fn = getattr(module_obj, export_name, None)
    if fn is None or not callable(fn):
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MODULE_EXPORT",
                    message=f"Module '{spec.module}' has no callable '{export_name}'.",
                )
            ],
        )

    ctx = {
        "filePath": file_path,
        "portName": port_name,
        "entityName": entity_name,
        "workflowName": workflow_name,
        "parameters": parameters or {},
    }

    try:
        raw_result = fn(ctx)
        return _normalize_validation_result(raw_result)
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MODULE_ERROR",
                    message=f"Validator '{validator_id}' raised: {exc}",
                )
            ],
        )


def _is_mcp_target_allowed(allowlist: list[str], server: str, tool: str) -> bool:
    """Check if an MCP target (server:tool) is allowed by the allowlist."""

    target = f"{server}:{tool}"
    for entry in allowlist:
        if entry in ("*", "*:*"):
            return True
        if entry == target:
            return True
        if entry == f"{server}:*":
            return True
    return False


def _execute_mcp_validator(
    validator_id: str,
    spec: ValidatorSpec,
    file_path: str,
    registry: LoadedValidatorRegistry,
    *,
    port_name: str = "",
    entity_name: str = "",
    workflow_name: str = "",
    parameters: dict[str, Any] | None = None,
) -> ValidationResult:
    """Execute an MCP validator via the bridge subprocess."""

    if not spec.server or not spec.tool:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MCP_SPEC",
                    message=(
                        f"Validator '{validator_id}' is kind=mcp but missing 'server' or 'tool'."
                    ),
                )
            ],
        )

    if not _is_mcp_target_allowed(registry.mcp_allowlist, spec.server, spec.tool):
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MCP_DENIED",
                    message=(
                        f"MCP target '{spec.server}:{spec.tool}' is not in the allowlist. "
                        "Set WF_VALIDATOR_MCP_ALLOWLIST or --validator-mcp-allowlist."
                    ),
                )
            ],
        )

    if not registry.mcp_bridge_cmd:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MCP_BRIDGE_MISSING",
                    message=(
                        "MCP validation requires a bridge command. "
                        "Set WF_VALIDATOR_MCP_BRIDGE_CMD or --validator-mcp-bridge-cmd."
                    ),
                )
            ],
        )

    payload = {
        "validatorId": validator_id,
        "server": spec.server,
        "tool": spec.tool,
        "timeoutMs": spec.timeout_ms,
        "context": {
            "filePath": file_path,
            "portName": port_name,
            "entityName": entity_name,
            "workflowName": workflow_name,
            "parameters": parameters or {},
        },
    }

    try:
        from wfpy import _child_group

        proc = _child_group.run(
            [registry.mcp_bridge_cmd] + registry.mcp_bridge_args,
            input=json.dumps(payload),
            capture_output=True,
            text=True,
            timeout=spec.timeout_ms / 1000,
        )
        if proc.returncode != 0:
            return ValidationResult(
                ok=False,
                diagnostics=[
                    ValidatorDiagnostic(
                        code="VAL_MCP_BRIDGE_ERROR",
                        message=f"MCP bridge exited with code {proc.returncode}: {proc.stderr}",
                    )
                ],
            )
        parsed = json.loads(proc.stdout)
        if "result" in parsed and isinstance(parsed["result"], dict):
            parsed = parsed["result"]
        return _normalize_validation_result(parsed)
    except subprocess.TimeoutExpired:
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MCP_TIMEOUT",
                    message=f"MCP bridge timed out after {spec.timeout_ms}ms.",
                )
            ],
        )
    except Exception as exc:  # noqa: BLE001
        return ValidationResult(
            ok=False,
            diagnostics=[
                ValidatorDiagnostic(
                    code="VAL_MCP_ERROR",
                    message=f"MCP bridge error: {exc}",
                )
            ],
        )


def _execute_validator_spec(
    validator_id: str,
    spec: ValidatorSpec,
    file_path: str,
    registry: LoadedValidatorRegistry,
    *,
    port_name: str = "",
    entity_name: str = "",
    workflow_name: str = "",
    parameters: dict[str, Any] | None = None,
) -> ValidationResult:
    """Dispatch to the appropriate validator implementation."""

    if spec.kind == "builtin":
        return _execute_builtin_validator(validator_id, file_path)
    if spec.kind == "module":
        return _execute_module_validator(
            validator_id,
            spec,
            file_path,
            registry,
            port_name=port_name,
            entity_name=entity_name,
            workflow_name=workflow_name,
            parameters=parameters,
        )
    if spec.kind == "mcp":
        return _execute_mcp_validator(
            validator_id,
            spec,
            file_path,
            registry,
            port_name=port_name,
            entity_name=entity_name,
            workflow_name=workflow_name,
            parameters=parameters,
        )
    return ValidationResult(
        ok=False,
        diagnostics=[
            ValidatorDiagnostic(
                code="VAL_UNKNOWN_KIND",
                message=f"Unknown validator kind '{spec.kind}' for '{validator_id}'.",
            )
        ],
    )


def _get_validator_ids_from_port(pd: PortDescriptor) -> list[str]:
    """Extract validator IDs from a port descriptor's validate list."""

    return list(pd.validate) if pd.validate else []


def _append_validation_event(
    out_dir: Path,
    actor_name: str,
    port_name: str,
    phase: str,
    validator_id: str,
    result: ValidationResult,
) -> None:
    """Append a validation event to validation-events.jsonl."""
    event = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "actor": actor_name,
        "port": port_name,
        "phase": phase,
        "validator": validator_id,
        "ok": result.ok,
        "diagnostics": [
            {"code": d.code, "message": d.message, "severity": d.severity}
            for d in result.diagnostics
        ],
    }
    try:
        events_path = out_dir / "validation-events.jsonl"
        with open(events_path, "a") as f:
            f.write(json.dumps(event) + "\n")
    except OSError:
        pass


def run_port_validators(
    registry: LoadedValidatorRegistry,
    actor: Any,
    port_name: str,
    pd: PortDescriptor,
    file_path: str,
    phase: str,  # "input" | "output"
    *,
    out_dir: Path | None = None,
    verbose: bool = False,
) -> None:
    """Run all validators declared on a port, respecting the enforcement mode.

    Args:
        registry: The loaded validator configuration.
        actor: The actor instance being validated.
        port_name: The port name.
        pd: The port descriptor (has validate list).
        file_path: The file to validate.
        phase: "input" or "output".
        out_dir: Output directory (for writing validation-events.jsonl).
        verbose: Enable verbose logging.
    """
    if registry.mode == "off":
        return

    validator_ids = _get_validator_ids_from_port(pd)
    if not validator_ids:
        return

    # Only validate File-typed ports with actual file paths
    if not isinstance(file_path, str) or not os.path.isfile(file_path):
        return

    meta = actor.meta

    for vid in validator_ids:
        spec = registry.specs.get(vid)
        if spec is None:
            msg = (
                f"[validation] Unknown validator '{vid}' on "
                f"{actor.name}.{port_name} ({phase}). "
                f"Check your wf-validators.json or port validate= list."
            )
            if registry.mode == "enforce":
                raise RuntimeError(msg)
            logger.warning(msg)
            continue

        result = _execute_validator_spec(
            vid,
            spec,
            file_path,
            registry,
            port_name=port_name,
            entity_name=actor.name,
            workflow_name="",
            parameters=meta.parameters,
        )

        # Log validation event
        if out_dir:
            _append_validation_event(out_dir, actor.name, port_name, phase, vid, result)

        if not result.ok:
            diag_msgs = "; ".join(d.message for d in result.diagnostics)
            msg = (
                f"[validation] {phase.capitalize()} validation failed on "
                f"{actor.name}.{port_name} (validator={vid}): {diag_msgs}"
            )
            if registry.mode == "enforce":
                raise RuntimeError(msg)
            else:
                logger.warning(msg)

        elif verbose:
            logger.info(
                "[validation] %s ok: %s.%s (validator=%s)",
                phase,
                actor.name,
                port_name,
                vid,
            )
