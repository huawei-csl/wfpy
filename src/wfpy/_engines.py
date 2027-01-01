"""Engines: what runs a ``local`` generation agent's model.

An engine is a folder of two files (docs/proposals/engines.md). ``engine.toml``
says what it makes, what it takes and what it needs; ``engine.py`` loads a
model and generates with it. wfpy reads the first and never runs the second:
only the model's own process does (``_model_host``), on the host's Python.

Here are the reader of ``engine.toml`` (`read`), which refuses every key the
contract does not have, so that a word written wrong is never ignored, and
where an engine is found (`find`: the connectors files, an installed package,
wfpy's own).

One engine is inside wfpy, and comes by this door as any other does: ``fake``,
which needs nothing. That of a table that names none, ``diffusers``, is a
package of its own (`driver`).
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import os
import re
import shutil
import sys
from importlib.machinery import BuiltinImporter, FrozenImporter, PathFinder
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Iterator, Mapping

from wfpy import connectors
from wfpy._agent_text import visible
from wfpy._project_imports import _GivenByPath, installed_paths
from wfpy.connectors import ModelTable, Told

if TYPE_CHECKING:
    from importlib.metadata import Distribution, EntryPoint

    from wfpy._model_host_client import HostSpec

#: The numbers of the contract this wfpy knows (``contract`` of a data file).
CONTRACTS = (1,)
DATA_FILE = "engine.toml"
CODE_FILE = "engine.py"
#: The most wfpy reads of a data file (a list of some thousand files), how deep
#: its tables and lists may nest, and the most a line says of what is in it.
MOST_BYTES = 1_000_000
_DEEPEST = 20
_LONGEST_SAID = 1000
#: The entry points of a package that ships an engine: the engine's name, and
#: the package whose folder holds the two files.
ENTRY_POINTS = "wfpy.engines"
#: The finders of Python, and wfpy's own, which ask `sys.path`: every other is
#: of an installed package, one installed editable among them.
_PYTHONS_FINDERS = (BuiltinImporter, FrozenImporter, PathFinder, _GivenByPath)
#: The engine of a table that names none.
DEFAULT = "diffusers"
#: Its package, whose name is written here alone, and the two extras of wfpy
#: that bring it, at wfpy's own version: with its libraries, and alone.
DEFAULT_PACKAGE = "wfpy-diffusers"
DEFAULT_EXTRA = "wfpy[local]"
ALONE_EXTRA = "wfpy[diffusers]"
#: The oldest Python its libraries run on: on an older one the extra brings the
#: engine alone.
LIBRARIES_FROM = (3, 11)
#: The folder of the engines inside wfpy: ``fake`` alone.
OWN_FOLDER = Path(__file__).resolve().parent / "engines"
#: Names no engine may take: wfpy's own engine, and a server's model, which is
#: no engine (``transport="http-media"``).
RESERVED = ("fake", "http")

#: What an agent can give a model: its text, and files by their role.
INPUTS = ("text", "reference", "mask", "video", "sound")
#: The functions of ``engine.py`` a data file may say it has.
ANSWERS = ("look", "fetch", "discard", "search", "inspect")

_TOP = (
    "contract", "version", "about", "python", "answers", "look_reads", "cache_env", "tasks",
    "token_origin", "makes", "options", "extra", "table", "packages", "models", "files",
)  # fmt: skip
#: The types of an engine's own option or table key, as Python's.
_TYPES: dict[str, Any] = {
    "int": int,
    "number": (int, float),
    "str": str,
    "bool": bool,
    "table": dict,
}
_TYPE_SAID = {
    "int": "a whole number",
    "number": "a number",
    "str": "a string",
    "bool": "true or false",
    "table": "a table",
}
#: The keys of an entry of ``[options]``, ``[extra]`` and ``[table]``.
_RULE_KEYS = ("type", "kinds", "min", "minExclusive", "max", "values", "default", "note")
#: The keys of ``[models.*]`` that are wfpy's, whatever the engine.
WFPY_KEYS = ("engine", "model", "host", "residency", "download")
_SERVER_KEYS = ("endpoint", "api", "api_key_env")
#: The keys of ``[models.*]`` that mean the same for every engine that reads
#: them, with their types.
SHARED_KEYS = {
    "revision": "str",
    "variant": "str",
    "dtype": "str",
    "offload": "str",
    "vae_tiling": "bool",
    "token_env": "str",
}
#: The words of the two that take one of a few, in the order a refusal says
#: them. They mean the same for every engine, so no data file can add one: an
#: engine lists those it takes.
SHARED_WORDS = {
    "dtype": ("auto", "float16", "bfloat16", "float32"),
    "offload": ("none", "model", "sequential", "group"),
}
_MAKES_SAID = {"image": "pictures", "video": "video", "audio": "sound"}
_INPUT_SAID = {
    "text": "text",
    "reference": "a picture",
    "mask": "a mask",
    "video": "a video",
    "sound": "a sound",
}
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
_MODEL = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")
_ORIGIN = re.compile(
    r"https://[A-Za-z0-9.-]+(:\d+)?|http://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?"
)
_MODULE = re.compile(r"[A-Za-z_]\w*(\.[A-Za-z_]\w*)*")
_PYTHON = re.compile(r">=\s*3\.(\d+)")


class EngineRefused(Told):
    """An engine that cannot be used."""


class NotInstalled(EngineRefused):
    """The engine of a table that names none is not here: `not_installed`
    makes it, for the ``models`` that need it and the ``hosts`` of theirs that
    run on wfpy's own Python. The libraries are for these alone: a host on
    another Python has its own.

    There is no ``command`` where a single one does not do it: the libraries
    would bring PyPI's PyTorch, so PyTorch comes first where wfpy's Python has
    none (as of a host's `libraries`), and a Python too old for them needs
    another beside it."""

    def __init__(self, models: tuple[str, ...], hosts: tuple[str, ...] = ()) -> None:
        self.models, self.hosts = models, hosts
        said = [f"'{printed(model)}'" for model in models]
        need = f"The engine '{DEFAULT}' is not installed."
        if said:
            who = f"The model {said[0]} needs"
            if len(said) > 1:
                who = f"The models {_listed(said)} need"
            need = f"{who} the engine '{DEFAULT}', which is not installed."
        first, package = "", ALONE_EXTRA
        if hosts and sys.version_info[:2] < LIBRARIES_FROM:
            own, oldest = (".".join(map(str, v)) for v in (sys.version_info[:2], LIBRARIES_FROM))
            tables = _listed([f"[hosts.{printed(host)}]" for host in hosts])
            first = (
                f"First, a newer Python for its models: {oldest} or more, and wfpy's own is {own}. "
                f"Name it in {tables} python ="
            )
        elif hosts:
            package = DEFAULT_EXTRA
            if not _has_pytorch():
                first = "First, PyTorch, the build for your card: https://pytorch.org"
        command = _pip(package)
        if first:
            super().__init__(need, f"{first}\nThen, to install the engine:\n{command}")
        else:
            super().__init__(need, "To install it:", command=command)

    def also(self, other: NotInstalled | None) -> NotInstalled:
        """The one refusal of both: the line that brings the libraries too
        brings the engine for a model on another Python as well."""
        if other is None:
            return self
        models, hosts = (
            tuple(dict.fromkeys(both))
            for both in ((*other.models, *self.models), (*other.hosts, *self.hosts))
        )
        return NotInstalled(models, hosts)


def not_installed(*models: str, host: str = "default", python: str = "") -> NotInstalled:
    """The one sentence of an engine `DEFAULT` that is not here, with the line
    that installs it for the Python wfpy runs on, which is where wfpy looks for
    an engine. ``python`` is that of the ``host`` of the ``models``: where it
    is wfpy's own, the line brings the libraries too."""
    return NotInstalled(models, (host,) if _is_this_python(python or sys.executable) else ())


def _pip(*asked: str) -> str:
    """The line that installs for the Python wfpy runs on."""
    from wfpy import _model_host

    return _model_host._pip(list(asked))


def _install_again(shipped: list[_Shipped]) -> str:
    """The line for a `DEFAULT_PACKAGE` that lost files: pip leaves alone a
    package that is installed, as its metadata say. It is the same version
    again, since ``--no-deps`` asks nothing of which wfpy a newer one needs."""
    version = shipped[0].version
    same = f"{DEFAULT_PACKAGE}=={version}" if version else DEFAULT_PACKAGE
    return _pip("--force-reinstall", "--no-deps", same)


def lost_by_its_package(name: str) -> str:
    """What to do where the installed package of the engine ``name`` lacks one
    of its files."""
    shipped = _shipped().get(name) or []
    if shipped and _same_package(shipped[0].named, DEFAULT_PACKAGE):
        return f"To install {DEFAULT_PACKAGE} again:\n  {_install_again(shipped)}"
    return "Install its package again, or tell its author."


def _has_pytorch() -> bool:
    """Whether wfpy's own Python has it. It is looked for, never imported."""
    from wfpy._model_host import _found

    return _found("torch")


def _is_this_python(python: str) -> bool:
    """Whether ``python`` runs in wfpy's own environment: one file by another
    of its names (``python3``) in the same folder, by any path to that folder.
    Two environments may share the file their links lead to."""

    def where(path: str) -> tuple[str, str]:
        path = os.path.abspath(shutil.which(path) or path)
        return os.path.realpath(os.path.dirname(path)), os.path.realpath(path)

    return where(python) == where(sys.executable)


@dataclasses.dataclass(frozen=True)
class Fault:
    """One mistake of an ``engine.toml``: the line it is on (None: of the
    whole file, as a key that is not there), and what to write in its place."""

    line: int | None
    text: str

    def __str__(self) -> str:
        at = f", line {self.line}" if self.line else ""
        return f"{DATA_FILE}{at}: {self.text}"


def printed(text: str) -> str:
    """``text``, with what a data file or an error put in it, for one line of
    a terminal: its control characters shown, and cut where it is long."""
    said = visible(text).replace("\n", "\\n").replace("\t", " ")
    keep = _LONGEST_SAID // 2
    return said if len(said) <= _LONGEST_SAID else f"{said[:keep]} [cut] {said[-keep:]}"


class _Fault(Exception):
    """What is wrong in a data file, and what to write in its place. ``at`` is
    the key it is of, inside the one being read (`_Notes.of`); ``line``, the
    line of a file that is not TOML."""

    def __init__(self, text: str, *at: str | int, line: int | None = None) -> None:
        super().__init__(printed(text))
        self.at, self.line = at, line


class _Notes:
    """The mistakes of a data file, in the order the reader meets them, each
    with the path of its key. The reading goes on past each one: what it was
    of is left out, or taken as it should be, so that one mistake is said once
    and hides no other."""

    def __init__(self) -> None:
        self.found: list[tuple[tuple[str | int, ...], str]] = []

    def add(self, text: str, *path: str | int) -> None:
        self.found.append((path, printed(text)))

    @contextlib.contextmanager
    def of(self, *path: str | int) -> Iterator[None]:
        """Reads what is at ``path``: a `_Fault` of it is kept, and ends the
        reading of that key alone."""
        try:
            yield
        except _Fault as fault:
            self.add(str(fault), *path, *fault.at)


@dataclasses.dataclass(frozen=True)
class Engine:
    """An engine found, its data file read."""

    name: str
    #: The folder's real path, part of a model's key: two projects may give
    #: one name to two folders.
    folder: str
    #: What the data file holds, as `read` gives it.
    data: dict[str, Any] = dataclasses.field(compare=False)
    #: ``project``, ``user``, ``installed`` or ``wfpy``.
    source: str = dataclasses.field(default="wfpy", compare=False)
    #: Where it comes from, for a person.
    where: str = dataclasses.field(default="", compare=False)
    #: Whose engine of the same name it runs in place of: a package's
    #: (`Finder.find`).
    replaces: str = dataclasses.field(default="", compare=False)
    #: The distribution that installed it, by its own metadata; none of a
    #: folder's.
    package: str = dataclasses.field(default="", compare=False)

    def listed_models(self) -> tuple[str, ...]:
        return tuple(self.data["models"])

    def fetches(self) -> bool:
        """Whether a model of it can be downloaded."""
        return bool(self.data["models"]) or "fetch" in self.data["answers"]

    def look_reads(self, kind: str) -> list[str]:
        """The options its look reads of an agent whose model is to make
        ``kind``; of every kind, where none is said."""
        reads: dict[str, list[str]] = self.data["look_reads"]
        its = [reads.get("", []), *([reads.get(kind, [])] if kind else reads.values())]
        return list(dict.fromkeys(option for options in its for option in options))

    def host_said(self, model: str) -> dict[str, Any]:
        """What a request tells the host of it: the host reads no TOML, and
        has no table of engines of its own."""
        entry = self.data["models"].get(model) or {}
        rules = {**self.data["extra"], **self.data["options"]}
        return {
            "name": self.name,
            "folder": _beside_wfpy(self.folder),
            "contract": self.data["contract"],
            "version": self.data["version"],
            "python": self.data["python"],
            "packages": self.data["packages"],
            "answers": self.data["answers"],
            "defaults": {key: rule["default"] for key, rule in rules.items() if "default" in rule},
            "extensions": [
                ext for made in self.data["makes"].values() for ext in made["extensions"]
            ],
            "writesSound": bool(self.data["makes"].get("audio", {}).get("writes")),
            "takes": [*self.data["options"], *self.data["table"]],
            "dtypes": self.data["table"].get("dtype", {}).get("values", []),
            "files": {name: self.data["files"][name] for name in entry.get("files", [])},
            "hub": self.of_the_hub,
        }

    @property
    def of_the_hub(self) -> bool:
        """Whether its models and its LoRAs are the hub's, in the hub's own
        cache: of `DEFAULT_PACKAGE`'s engine alone, by the distribution that
        installed it, since the token of the hub goes to it
        (`_secret_pairs`). A project, and another package, may give an engine
        its name."""
        return self.name == DEFAULT and _same_package(self.package, DEFAULT_PACKAGE)

    def table_with_defaults(self, values: Mapping[str, Any]) -> dict[str, Any]:
        """What a table gives the keys of ``[table]``, and the ``default`` of
        each that it does not set. A ``dtype`` by part has one too, and one of
        that alone is a text, so that what is one load is written in one way:
        two tables of it share a model."""
        rules = self.data["table"]
        whole = {key: rule["default"] for key, rule in rules.items() if "default" in rule}
        dtype = values.get("dtype")
        if isinstance(dtype, dict):
            parts = {**({"default": whole["dtype"]} if "dtype" in whole else {}), **dtype}
            values = {**values, "dtype": parts["default"] if [*parts] == ["default"] else parts}
        return {**whole, **values}

    def refused_extra(self) -> dict[str, str]:
        """The names of ``options["extra"]`` that the engine sets itself, each
        with what to use in its place (empty: nothing)."""
        return {k: r["refused"] for k, r in self.data["extra"].items() if "refused" in r}

    def described(self) -> dict[str, Any]:
        """The engine as an editor reads it (the feature ``agentTransports``,
        ``engines``): its kinds with what each can be given and needs, and its
        options, its own options and its table's keys, each entry in the form
        ``transports.local.options`` has; and whether ``wfpy models pull``
        downloads a model of it."""
        own = self.data["extra"]
        return {
            "kinds": {kind: dict(makes) for kind, makes in self.data["makes"].items()},
            "options": {k: dict(rule) for k, rule in self.data["options"].items()},
            "extra": {k: dict(r) for k, r in own.items() if k != "*" and "refused" not in r},
            "refusedExtra": self.refused_extra(),
            "otherExtra": "*" in own,
            "table": {k: dict(rule) for k, rule in self.data["table"].items()},
            "downloads": self.fetches(),
        }

    def replacing(self) -> str:
        """The line of a run whose engine is in the place of another, or
        nothing: the name alone would not say which of the two ran."""
        if not self.replaces:
            return ""
        whose = "this project's" if self.source == "project" else "your own"
        return (
            f"the engine '{self.name}' is {whose}, {_shown(self.folder)}, in place of "
            f"{self.replaces}"
        )


def described_fault(exc: EngineRefused) -> dict[str, Any]:
    """An installed engine that cannot be used, in the form of
    `Engine.described`: it makes nothing, and ``fault`` says why."""
    nothing: dict[str, Any] = {key: {} for key in ("kinds", "options", "extra", "refusedExtra")}
    return {**nothing, "otherExtra": False, "table": {}, "downloads": False, "fault": str(exc)}


# ── The data file ─────────────────────────────────────────────────────────


def words() -> dict[str, dict[str, Any]]:
    """wfpy's options of a ``local`` agent that an engine may list in
    ``[options]``, with their types, kinds and widest bounds: every one of
    ``_generation_runtime.OPTIONS`` but ``seed`` and ``roles``, which are
    wfpy's and every engine's, and ``extra``, which holds the engine's own."""
    from wfpy import _generation_runtime as gen

    found: dict[str, dict[str, Any]] = {}
    for name, rule in gen.OPTIONS.items():
        if gen.LOCAL_TRANSPORT not in rule.transports or name in ("seed", "roles", "extra"):
            continue
        entry: dict[str, Any] = {
            "type": {"sampler": "str", "loras": "table"}.get(rule.kind, rule.kind),
            "kinds": list(rule.media),
        }
        if rule.low is not None:
            entry["min"] = rule.low
            if rule.low_exclusive:
                entry["minExclusive"] = True
        if rule.high is not None:
            entry["max"] = rule.high
        found[name] = entry
    return found


def _known(
    found: Mapping[str, Any], keys: tuple[str, ...], where: str, notes: _Notes, *path: str | int
) -> dict[str, Any]:
    """``found`` without the keys the contract does not have."""
    for key in found:
        if key not in keys:
            notes.add(f"{where} has no key '{key}'. Its keys are {', '.join(keys)}.", *path, key)
    return {key: value for key, value in found.items() if key in keys}


def _is_table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _Fault(f"{where} must be a table, not {value!r}.")
    return value


def _is_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _Fault(f"{where} must be a text, not {value!r}.")
    return value


def _is_a_line(value: Any, where: str) -> str:
    """A text that goes in a line of wfpy's: what follows a line break in it
    would read as wfpy's own."""
    if "".join(_is_text(value, where).splitlines()) != value:
        raise _Fault(f"{where} must be on one line, not {value!r}.")
    return str(value)


def _texts(
    value: Any, where: str, notes: _Notes, *path: str | int, among: tuple[str, ...] | None = None
) -> list[str]:
    """The texts of a list, but those not ``among`` what it takes."""
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        notes.add(f"{where} must be a list of texts, not {value!r}.", *path)
        return []
    for item in value:
        if among is not None and item not in among:
            notes.add(f"{where} has '{item}'. It takes {', '.join(among)}.", *path)
    if len(set(value)) != len(value):
        notes.add(f"{where} names one thing twice.", *path)
    return [item for item in value if among is None or item in among]


def _type_fault(kind: str, value: Any) -> str | None:
    """What ``value`` must be, where it is not of the type ``kind``."""
    if kind == "size":
        from wfpy._generation_runtime import _parse_size

        ok = isinstance(value, str) and _parse_size(value) is not None
        return None if ok else "'WIDTHxHEIGHT'"
    if isinstance(value, bool) is not (kind == "bool") or not isinstance(value, _TYPES[kind]):
        return _TYPE_SAID[kind]
    if isinstance(value, float) and not math.isfinite(value):
        return "a finite number"
    return None


def value_fault(rule: Mapping[str, Any], value: Any) -> str | None:
    """What ``rule`` takes, in words, where it does not take ``value``: for
    ``must be ...``."""
    fault = _type_fault(str(rule.get("type") or "str"), value)
    if fault is not None:
        return fault
    if "values" in rule and value not in rule["values"]:
        return f"one of {', '.join(map(str, rule['values']))}"
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if "min" in rule:
        if rule.get("minExclusive") and value <= rule["min"]:
            return f"more than {rule['min']:g}"
        if value < rule["min"]:
            return f"{rule['min']:g} or more"
    if "max" in rule and value > rule["max"]:
        return f"{rule['max']:g} or less"
    return None


def _rule(
    entry: Any,
    where: str,
    base: dict[str, Any] | None,
    kinds: list[str],
    notes: _Notes,
    *path: str | int,
) -> dict[str, Any]:
    """One entry of ``[options]`` (``base``: what wfpy says of the word),
    ``[extra]`` or ``[table]``: its type, its bounds, its values, each inside
    wfpy's own."""
    given = _is_table(entry, where)
    said = _known(given, _RULE_KEYS, where, notes, *path)
    if base is not None:
        if "type" in said and said["type"] != base["type"]:
            its = f"its type is {base['type']}, in every engine. Leave type out."
            notes.add(f"{where}: {its}", *path, "type")
        said = {**base, **said, "type": base["type"]}
        if "min" in given and "minExclusive" not in given and given["min"] != base.get("min"):
            # wfpy's own bound may leave its end out (more than 0 seconds);
            # an engine's is the least it takes, unless it says otherwise.
            said.pop("minExclusive", None)
    kind = said.get("type")
    # Without its type, nothing else of an option can be judged.
    if kind is None:
        raise _Fault(f"{where} must say its type: {', '.join(_TYPES)}.")
    if base is None and not (isinstance(kind, str) and kind in _TYPES):
        raise _Fault(f"{where}: type must be one of {', '.join(_TYPES)}, not {kind!r}.", "type")
    if "kinds" in said:
        allowed = tuple(k for k in (base or {}).get("kinds", kinds) if k in kinds)
        if "kinds" not in given:
            said["kinds"] = list(allowed)
        else:
            its = f"{where}: kinds"
            said["kinds"] = _texts(said["kinds"], its, notes, *path, "kinds", among=allowed)
    if not isinstance(said.get("minExclusive", False), bool):
        notes.add(f"{where}: minExclusive must be true or false.", *path, "minExclusive")
        del said["minExclusive"]
    if "note" in said:
        with notes.of(*path, "note"):
            _is_text(said["note"], f"{where}: note")
    for bound in ("min", "max"):
        if bound not in said:
            continue
        value, widest, fault = said[bound], (base or {}).get(bound), ""
        if kind not in ("int", "number"):
            fault = f"is for a number, and this is {_TYPE_SAID.get(kind, 'a size')}."
        elif _type_fault("number", value) is not None:
            fault = f"must be a number, not {value!r}."
        elif widest is not None and (value < widest if bound == "min" else value > widest):
            least = "at least" if bound == "min" else "at most"
            fault = f"must be {least} {widest:g}, wfpy's bound, not {value}."
        if fault:
            notes.add(f"{where}: {bound} {fault}", *path, bound)
            del said[bound]
    if "min" in said and "max" in said and said["min"] > said["max"]:
        its = f"min is {said['min']} and max is {said['max']}."
        notes.add(f"{where}: {its}", *path, "min" if "min" in given else "max")
        del said["min"], said["max"]
    if "values" in said:
        values = said.pop("values")
        if kind not in ("str", "int", "number") or not isinstance(values, list) or not values:
            its = "values must be a list of the texts or numbers it takes."
            notes.add(f"{where}: {its}", *path, "values")
        else:
            faults = [(value, value_fault(said, value)) for value in values]
            for value, fault_of in faults:
                if fault_of is not None:
                    its = f"values has {value!r}, and each must be {fault_of}."
                    notes.add(f"{where}: {its}", *path, "values")
            if not any(fault_of for _, fault_of in faults):
                said["values"] = list(values)
    if "default" in said:
        fault_of = value_fault(said, said["default"])
        if fault_of is not None:
            its = f"default must be {fault_of}, not {said['default']!r}."
            notes.add(f"{where}: {its}", *path, "default")
        elif (bad := _not_json(said["default"])) is not None:
            # A table is held to no more: a date in it reaches no request.
            its = f"default holds {bad}, which JSON does not have."
            notes.add(f"{where}: {its}", *path, "default")
    return said


def _makes(found: dict[str, Any], notes: _Notes) -> dict[str, dict[str, Any]]:
    from wfpy._generation_runtime import KINDS

    makes = _is_table(found.get("makes", {}), "[makes]")
    if not makes:
        tables = ", ".join(f"[makes.{kind}]" for kind in KINDS)
        raise _Fault(f"It does not say what the engine makes. Add one or more of {tables}.")
    read: dict[str, dict[str, Any]] = {}
    for kind, entry in makes.items():
        where, at = f"[makes.{kind}]", ("makes", kind)
        with notes.of(*at):
            if kind not in KINDS:
                raise _Fault(f"{where}: an engine makes {', '.join(KINDS)}.")
            made: dict[str, Any] = {}
            read[kind] = made
            keys = ("extensions", "inputs", "needs") + (("writes",) if kind == "audio" else ())
            entry = _known(_is_table(entry, where), keys, where, notes, *at)
            for key in ("extensions", "inputs"):
                if not entry.get(key):
                    notes.add(f"{where} must have {key}, a list.", *at, key)
            for key, among in (
                ("extensions", KINDS[kind].exts), ("inputs", INPUTS), ("needs", INPUTS),
            ):  # fmt: skip
                its, value = f"{where}: {key}", entry.get(key, [])
                missing = key != "needs" and not value  # said above
                made[key] = _texts([] if missing else value, its, notes, *at, key, among=among)
            inputs = entry.get("inputs")
            for role in made["needs"]:
                if isinstance(inputs, list) and inputs and role not in inputs:
                    its = f"needs has '{role}', which its inputs do not have."
                    notes.add(f"{where}: {its}", *at, "needs")
            if not isinstance(entry.get("writes", False), bool):
                notes.add(f"{where}: writes must be true or false.", *at, "writes")
            elif entry.get("writes"):
                made["writes"] = True
    return read


def _options(found: dict[str, Any], kinds: list[str], notes: _Notes) -> dict[str, dict[str, Any]]:
    read: dict[str, dict[str, Any]] = {}
    base = words()
    for key, entry in _is_table(found.get("options", {}), "[options]").items():
        where = f"[options] {key}"
        with notes.of("options", key):
            if key in ("seed", "roles", "extra"):
                raise _Fault(f"{where}: every engine has it. Leave it out.")
            if key not in base:
                raise _Fault(
                    f"{where}: wfpy has no option of that name. Put an option of the engine's own "
                    "under [extra]."
                )
            read[key] = _rule(entry, where, base[key], kinds, notes, "options", key)
    return read


def _own_options(
    found: dict[str, Any], kinds: list[str], notes: _Notes
) -> dict[str, dict[str, Any]]:
    read: dict[str, dict[str, Any]] = {}
    for name, entry in _is_table(found.get("extra", {}), "[extra]").items():
        where, at = f"[extra] {name}", ("extra", name)
        with notes.of(*at):
            if name == "*":
                if _is_table(entry, where):
                    raise _Fault('[extra] "*" takes no key: write "*" = {}.')
                read[name] = {}
                continue
            if not name.isidentifier():
                notes.add(f"{where}: an option's name is letters, digits and _.", *at)
            if "refused" not in _is_table(entry, where):
                read[name] = _rule(entry, where, None, kinds, notes, *at)
                continue
            read[name] = entry = _known(entry, ("refused", "kinds", "note"), where, notes, *at)
            if not isinstance(entry["refused"], str):
                its = "refused must be a text: what to use instead, or empty."
                notes.add(f"{where}: {its}", *at, "refused")
            if not isinstance(entry.get("note", ""), str):
                notes.add(f"{where}: note must be a text.", *at, "note")
            if "kinds" in entry:
                its = f"{where}: kinds"
                _texts(entry["kinds"], its, notes, *at, "kinds", among=tuple(kinds))
    return read


def _table_keys(found: dict[str, Any], notes: _Notes) -> dict[str, dict[str, Any]]:
    read: dict[str, dict[str, Any]] = {}
    for name, entry in _is_table(found.get("table", {}), "[table]").items():
        where, at = f"[table] {name}", ("table", name)
        with notes.of(*at):
            if name in WFPY_KEYS + _SERVER_KEYS:
                raise _Fault(f"{where}: wfpy reads that key itself. Give yours another name.")
            if not _NAME.fullmatch(name):
                notes.add(f"{where}: a key's name is letters, digits, _ and -.", *at)
            entry = dict(_is_table(entry, where))
            if "kinds" in entry:
                its = "kinds is for an option: a table's key is of the model."
                notes.add(f"{where}: {its}", *at, "kinds")
                del entry["kinds"]
            parts = entry.pop("parts", None)
            if parts is not None and (name != "dtype" or not isinstance(parts, bool)):
                notes.add(f"{where}: parts is for dtype, and is true or false.", *at, "parts")
            shared = SHARED_KEYS.get(name)
            base = None if shared is None else {"type": shared}
            rule = _rule(entry, where, base, [], notes, *at)
            among = SHARED_WORDS.get(name)
            if among is not None:
                values = rule.setdefault("values", list(among))
                _texts(values, f"{where}: values", notes, *at, "values", among=among)
            if parts:
                rule["parts"] = True
            read[name] = rule
    return read


def _is_python(value: Any, must: str) -> None:
    if value is None or (isinstance(value, str) and _PYTHON.fullmatch(value.strip())):
        return
    raise _Fault(f'{must}, as ">=3.11", not {value!r}.')


def _packages(found: dict[str, Any], notes: _Notes) -> list[dict[str, str]]:
    packages = found.get("packages", [])
    if not isinstance(packages, list):
        raise _Fault("The packages are written [[packages]], with two brackets, once for each.")
    from wfpy._model_host import _is_a_package

    read: list[dict[str, str]] = []
    where = "[[packages]]"
    for number, entry in enumerate(packages):
        at = ("packages", number)
        with notes.of(*at):
            keys = ("module", "pip", "say", "python", "for")
            entry = _known(_is_table(entry, where), keys, where, notes, *at)
            module = entry.get("module", "")
            with notes.of(*at, "module"):
                if not _MODULE.fullmatch(_is_text(module, f"{where}: module")):
                    raise _Fault(f"{where}: module is the name a program imports, not {module!r}.")
            its = f"{where} {module}".rstrip()
            if ("pip" in entry) == ("say" in entry):
                raise _Fault(
                    f"{its}: say how to install it: pip (what to give pip) or say (a sentence), "
                    "one of the two."
                )
            how = "pip" if "pip" in entry else "say"
            with notes.of(*at, "python"):
                _is_python(entry.get("python"), f"{its}: python must be the oldest one it needs")
            with notes.of(*at, "for"):
                if "for" in entry:
                    _is_a_line(entry["for"], f"{its}: for")
            with notes.of(*at, how):
                one = {"module": module, how: _is_a_line(entry[how], f"{its}: {how}")}
                if how == "pip" and not _is_a_package(entry[how]):
                    raise _Fault(
                        f"{its}: pip is one package, by its name or at an address, and no option "
                        f"of pip's, not {entry[how]!r}. For any other, write say in its place, "
                        "with the command to run."
                    )
                read.append({**one, **{k: entry[k] for k in ("python", "for") if k in entry}})
    return read


def _held_together(files: Mapping[str, Any]) -> None:
    """The files of one model, or one file, held to the rules of the store
    that keeps them (`_listed_files`): names become paths there."""
    from wfpy import _listed_files

    try:
        _listed_files.check_files(files)
    except _listed_files.Refused as exc:
        raise _Fault(exc.message) from None


#: A file of a list with nothing wrong, which each key of one is tried in: the
#: store's own check stops at the first.
_A_FILE = {"url": "https://example.org/f", "bytes": 1, "sha256": "0" * 64}


def _files(found: dict[str, Any], notes: _Notes) -> tuple[dict[str, Any], dict[str, Any]]:
    files: dict[str, Any] = {}
    listed: set[str] = set()
    models: dict[str, Any] = {}
    #: Every model's list was read, so that a file none lists is one.
    read = True
    described: dict[str, Any] = {}
    with notes.of("files"):
        described = _is_table(found.get("files", {}), "[files]")
    for name, entry in described.items():
        where, at = f'[files."{name}"]', ("files", name)
        with notes.of(*at):
            entry = _known(_is_table(entry, where), tuple(_A_FILE), where, notes, *at)
            _held_together({name: _A_FILE})
            before = len(notes.found)
            for key in ("bytes", "sha256", "url"):
                with notes.of(*at, key):
                    _held_together({name: {**_A_FILE, key: entry.get(key)}})
            if len(notes.found) == before:
                files[name] = {**entry, "sha256": entry["sha256"].lower()}
    tables: dict[str, Any] = {}
    with notes.of("models"):
        read = False
        tables = _is_table(found.get("models", {}), "[models]")
        read = True
    for model, entry in tables.items():
        where, at = f"[models.{model}]", ("models", model)
        if not _MODEL.fullmatch(model):
            notes.add(f"{where}: a model's name is letters, digits, dots, _ and -.", *at)
        names: list[str] = []
        with notes.of(*at):
            entry = _known(_is_table(entry, where), ("files",), where, notes, *at)
            names = _texts(entry.get("files"), f"{where}: files", notes, *at, "files")
            if entry.get("files") == []:
                notes.add(f"{where}: files must name the model's files.", *at, "files")
            for name in names:
                if name not in described:
                    its = f"lists '{name}', which no [files.\"{name}\"] describes."
                    notes.add(f"{where} {its}", *at, "files")
            if names and all(name in files for name in names):
                _held_together({name: files[name] for name in names})
        read = read and bool(names)
        listed.update(names)
        models[model] = {"files": names}
    for name in described:
        if read and name not in listed:
            its = "no model lists it. Add it to the files of one."
            notes.add(f'[files."{name}"]: {its}', "files", name)
    return models, files


def _token_origin(found: dict[str, Any], lists: bool, takes_token: bool) -> str | None:
    """The one server a person's token may be sent to for the listed files.
    Every other address is asked without it."""
    origin = found.get("token_origin")
    if origin is None:
        if lists and takes_token:
            raise _Fault(
                "[table] token_env: say which server a token is for, as "
                'token_origin = "https://huggingface.co".',
                "table", "token_env",
            )  # fmt: skip
        return None
    if not isinstance(origin, str) or not _ORIGIN.fullmatch(origin):
        raise _Fault(
            f'token_origin must be a server with no path, as "https://huggingface.co", not '
            f"{origin!r}.",
            "token_origin",
        )
    if not lists or not takes_token:
        raise _Fault(
            "token_origin is for the files of [models], with token_env = {} in [table].",
            "token_origin",
        )
    return origin


def _not_json(value: Any) -> str | None:
    from wfpy._generation_runtime import _not_json

    return _not_json(value)


def _parsed(text: bytes) -> dict[str, Any]:
    if len(text) > MOST_BYTES:
        raise _Fault(f"It is larger than {MOST_BYTES // 1_000_000} MB, the most wfpy reads of it.")
    try:
        found = connectors.toml_read(text.decode("utf-8"))
    except UnicodeDecodeError as exc:
        line = text.count(b"\n", 0, exc.start) + 1
        raise _Fault("It is not a text file in UTF-8.", line=line) from None
    except ValueError as exc:
        at = re.search(r"at line (\d+)", str(exc))
        line = int(at.group(1)) if at else len(text.splitlines())  # at the end of it
        raise _Fault(f"It is not written as TOML is: {exc}.", line=line) from None
    except RecursionError:
        raise _Fault(f"Its tables or lists nest more than {_DEEPEST} deep.") from None
    left: list[tuple[tuple[str | int, ...], Any]] = [((), found)]
    while left:
        path, value = left.pop()
        if len(path) > _DEEPEST:
            raise _Fault(f"Its tables or lists nest more than {_DEEPEST} deep.", *path)
        if isinstance(value, int) and abs(value) >= 2**64:
            raise _Fault(f"{path[-1]} has a number of more than 64 bits.", *path)
        for text_of in (value, *path[-1:]):
            # What a terminal or an editor would run, not show.
            if isinstance(text_of, str) and visible(text_of) != text_of:
                raise _Fault(f"It has a control character: {text_of!r}.", *path)
        inside = dict(enumerate(value)) if isinstance(value, list) else value
        if isinstance(inside, dict):
            left += [((*path, key), item) for key, item in inside.items()]
    return found


def _look_reads(
    found: dict[str, Any], own: dict[str, Any], makes: dict[str, Any], notes: _Notes
) -> dict[str, list[str]]:
    """The options a look reads of an agent, by what the model is to make: a
    list is for every kind, kept under ``""``."""
    given = found.get("look_reads", [])
    by_kind = given if isinstance(given, dict) else {"": given}
    reads: dict[str, list[str]] = {}
    for kind, options in by_kind.items():
        if kind and makes and kind not in makes:
            its = f"look_reads has '{kind}', which is no kind that [makes] has."
            notes.add(its, "look_reads")
        said = f"look_reads.{kind}" if kind else "look_reads"
        reads[kind] = _texts(options, said, notes, "look_reads")
        for key in reads[kind]:
            # An option with a mistake of its own is one all the same.
            theirs, ours = found.get("options"), found.get("extra")
            named = isinstance(ours, dict) and key in ours and "refused" not in own.get(key, {})
            if not (named or isinstance(theirs, dict) and key in theirs):
                its = f"{said} has '{key}', which is no option of [options] or [extra]."
                notes.add(its, "look_reads")
    return reads


def _content(found: dict[str, Any], name: str, notes: _Notes) -> dict[str, Any]:
    """The content of an ``engine.toml``, each key held to the contract."""
    from wfpy._generation_runtime import KINDS

    contract = found.get("contract")
    if isinstance(contract, bool) or not isinstance(contract, int):
        notes.add("It must say which contract it is written for: contract = 1.", "contract")
    elif contract > max(CONTRACTS):
        # Said before any other key: a newer contract may have others.
        raise EngineRefused(
            f"The engine '{name}' was written for a newer wfpy (contract {contract}, and this "
            f"wfpy knows {max(CONTRACTS)}).",
            "Update wfpy:",
            command=f"{sys.executable} -m pip install -U wfpy",
        )
    elif contract not in CONTRACTS:
        its = f"There is no contract {contract}. Write contract = {max(CONTRACTS)}."
        notes.add(its, "contract")
    found = _known(found, _TOP, "It", notes)
    for key in ("version", "about"):
        if key == "version" or key in found:
            with notes.of(key):
                _is_text(found.get(key, ""), key)
    python = found.get("python")
    with notes.of("python"):
        _is_python(python, "python must be the oldest one it runs on")
    makes: dict[str, dict[str, Any]] = {}
    with notes.of("makes"):
        makes = _makes(found, notes)
    # Where a kind was not read, an option of it is not a second mistake.
    kinds = list(makes) if makes and len(makes) == len(found["makes"]) else list(KINDS)
    options: dict[str, dict[str, Any]] = {}
    with notes.of("options"):
        options = _options(found, kinds, notes)
    models, files = _files(found, notes)
    own: dict[str, dict[str, Any]] = {}
    with notes.of("extra"):
        own = _own_options(found, kinds, notes)
    answers = _texts(found.get("answers", []), "answers", notes, "answers", among=ANSWERS)
    if "fetch" in answers and "look" not in answers:
        its = "answers has 'fetch' and no 'look': only a look says a model is not here."
        notes.add(its, "answers")
    if "discard" in answers and "fetch" not in answers:
        its = "answers has 'discard' and no 'fetch': only a download leaves something to remove."
        notes.add(its, "answers")
    if "fetch" in answers and models:
        its = "answers has 'fetch', and wfpy fetches the files of [models]. Keep one."
        notes.add(its, "answers")
    look_reads = _look_reads(found, own, makes, notes)
    table: dict[str, dict[str, Any]] = {}
    with notes.of("table"):
        table = _table_keys(found, notes)
    lists = {key: _texts(found.get(key, []), key, notes, key) for key in ("cache_env", "tasks")}
    token_origin, packages = None, list[dict[str, str]]()
    with notes.of():
        token_origin = _token_origin(found, bool(found.get("models")), "token_env" in table)
    with notes.of("packages"):
        packages = _packages(found, notes)
    return {
        "contract": contract,
        "version": found.get("version"),
        "about": found.get("about", ""),
        "python": python,
        "answers": answers,
        "look_reads": look_reads,
        **lists,
        "token_origin": token_origin,
        "makes": makes,
        "options": options,
        "extra": own,
        "table": table,
        "packages": packages,
        "models": models,
        "files": files,
    }


def _data(text: bytes, name: str) -> dict[str, Any]:
    """The content of an ``engine.toml`` with no mistake, or the first."""
    notes = _Notes()
    data = _content(_parsed(text), name, notes)
    if notes.found:
        raise _Fault(notes.found[0][1])
    return data


def faults(text: bytes, name: str) -> list[Fault]:
    """Every mistake of the ``engine.toml`` ``text`` of the engine ``name``,
    by its lines; none where `read` takes it. Two have the whole of what
    follows unread: a file that is not TOML, and one of a newer contract."""
    notes = _Notes()
    try:
        found = _parsed(text)
        _content(found, name, notes)
    except _Fault as fault:
        if not fault.at:
            return [Fault(fault.line, str(fault))]
        notes.found = [(fault.at, str(fault))]
    except EngineRefused as newer:
        said = " ".join(filter(None, (newer.reason, newer.fix, newer.command)))
        notes.found = [(("contract",), said)]
    if not notes.found:
        return []
    lines, said_at = _lines(text.decode("utf-8")), dict[Fault, None]()
    for path, fault_said in notes.found:
        # A key that is not there is said at the table it is missing from.
        while path and path not in lines:
            path = path[:-1]
        said_at[Fault(lines.get(path), fault_said)] = None
    return sorted(said_at, key=lambda fault: fault.line or 0)


def _lines(text: str) -> dict[tuple[str | int, ...], int]:
    """The line of each key of a TOML text that reads, by its path; a table
    of ``[[packages]]`` by its number. Each statement is read alone, by the
    reader of the whole."""
    at: dict[tuple[str | int, ...], int] = {}
    rows = text.replace("\r\n", "\n").split("\n")
    table: tuple[str | int, ...] = ()
    counts: dict[tuple[str | int, ...], int] = {}
    start = 0
    while start < len(rows):
        row, end = rows[start].strip(), start + 1
        if row.startswith("["):
            # [a.b] makes a too, where no line before it did.
            for path in _paths(connectors.toml_read(row)):
                at.setdefault(path, end)
                table = path
            if row.startswith("[["):
                counts[table] = counts.get(table, -1) + 1
                table = (*table, counts[table])
            at.setdefault(table, end)
        elif row and not row.startswith("#"):
            keys = _statement(rows, start, end)
            while keys is None:
                end += 1
                keys = _statement(rows, start, end)
            for path in _paths(keys):
                at.setdefault((*table, *path), start + 1)
        start = end
    return at


_MAY_END = re.compile("[]}\"'][ \t\r]*$|#")


def _statement(rows: list[str], start: int, end: int) -> dict[str, Any] | None:
    """The keys of the rows from ``start`` to ``end``, or None where the value
    goes on past them. One that spans rows ends with a bracket or a quote, and
    a comment may follow; the row of a list's next item ends with a comma."""
    if end - start > 1 and end < len(rows) and not _MAY_END.search(rows[end - 1]):
        return None
    try:
        return connectors.toml_read("\n".join(rows[start:end]))
    except ValueError:
        # Never past the last row: a mistake with no line, and not an error.
        return None if end < len(rows) else {}


def _paths(found: dict[str, Any]) -> Iterator[tuple[str, ...]]:
    for key, value in found.items():
        yield (key,)
        if isinstance(value, dict):
            for path in _paths(value):
                yield (key, *path)


def _shown(path: Any) -> str:
    from wfpy._generation_runtime import _home_path, _shown_path

    shown = _shown_path(str(path))
    return shown if shown != str(path) else _home_path(Path(path))


def read(name: str, folder: str | Path, source: str = "project", where: str = "") -> Engine:
    """The engine of ``folder``, or `EngineRefused` where the folder or its
    data file is not right."""
    folder = Path(folder)
    if not folder.is_dir():
        raise EngineRefused(
            f"The engine '{name}' is not there: there is no folder {_shown(folder)}.",
            f"Set the path of [engines.{name}] to the folder that holds its {DATA_FILE}."
            if source in ("project", "user")
            else "",
        )
    path = folder / DATA_FILE
    for file in (path, folder / CODE_FILE):
        if not file.is_file():
            raise EngineRefused(
                f"The engine '{name}' has no file {file.name}.",
                f"An engine is a folder with two files, {DATA_FILE} and {CODE_FILE}.",
                detail=_shown(folder),
            )
    return Engine(name, os.path.realpath(folder), _data_of(name, path), source, where)


def _data_of(name: str, path: Path) -> dict[str, Any]:
    """The content of the ``engine.toml`` at ``path``, or `EngineRefused`."""
    try:
        with path.open("rb") as file_read:
            return _data(file_read.read(MOST_BYTES + 1), name)
    except OSError as exc:
        raise EngineRefused(
            f"wfpy cannot read the file {DATA_FILE} of the engine '{name}'.",
            f"Check the file: {exc.strerror or exc}.",
            detail=_shown(path),
        ) from None
    except _Fault as fault:
        raise EngineRefused(
            f"The engine '{name}' has a mistake in its {DATA_FILE}.",
            str(fault),
            detail=_shown(path),
        ) from None
    except EngineRefused as exc:
        raise EngineRefused(exc.reason, exc.fix, command=exc.command, detail=_shown(path)) from None
    except Exception as exc:
        # A fault of the reader's own: said of the engine it is met in, and
        # never the end of what reads every engine. `--verbose` has the rest.
        raise EngineRefused(
            f"wfpy cannot read the file {DATA_FILE} of the engine '{name}'.",
            f"This is a mistake of wfpy's too: {printed(f'{type(exc).__name__}: {exc}')}",
            detail=_shown(path),
        ) from exc


# ── Finding an engine ─────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _Shipped:
    """An entry point of ``ENTRY_POINTS``: the package that has it, and the
    folder it names (None: the package has no such folder)."""

    package: str
    version: str
    folder: str | None
    #: The name its metadata gives the distribution; none where it has none.
    named: str = ""


def _same_package(one: str, other: str) -> bool:
    """Whether two names are of one distribution, as pip compares them."""
    return bool(one) and _pips_name(one) == _pips_name(other)


def _pips_name(package: str) -> str:
    return re.sub(r"[-_.]+", "-", package).lower()


def _beside_wfpy(folder: str) -> str:
    """The ``folder`` of an engine as a request says it. One in the folder that
    holds wfpy's own (``site-packages``) is said from there: a host that is
    shown that folder at another path (a container) finds it beside its own
    wfpy. Any other is said whole."""
    around = os.path.dirname(os.path.realpath(OWN_FOLDER.parent))
    try:
        inside = os.path.relpath(folder, around)
    except ValueError:  # on another drive than wfpy, which only Windows has
        return folder
    return folder if inside.split(os.sep, 1)[0] in (os.pardir, os.curdir) else inside


def _folder_of(value: str, package: Distribution) -> str | None:
    """The folder the entry point ``value`` of an installed ``package`` names,
    found without running any of its code: only its top level is looked up
    (looking up a package inside it would import it).

    It is the package's own, beside its metadata. One installed editable
    (``pip install -e``) has it elsewhere, where Python would find it, but
    never in a folder that is on the path for a workflow
    (`_project_imports`): a project's folder of that name is not it."""
    top, *rest = value.partition(":")[0].strip().split(".")

    def folders() -> Iterator[str]:
        with contextlib.suppress(Exception):  # metadata that are in no folder
            yield str(package.locate_file(top))
        for entry in installed_paths():
            yield os.path.join(entry, top)
        for finder in sys.meta_path:
            if finder in _PYTHONS_FINDERS or not hasattr(finder, "find_spec"):
                continue
            with contextlib.suppress(Exception):  # whatever one of another package raises
                spec = finder.find_spec(top, None)
                yield from (spec and spec.submodule_search_locations) or ()

    first = None
    for top_folder in folders():
        folder = os.path.join(top_folder, *rest)
        # The one that holds the data file, or the first there is.
        if os.path.isfile(os.path.join(folder, DATA_FILE)):
            return folder
        if first is None and os.path.isdir(folder):
            first = folder
    return first


def _shipped() -> dict[str, list[_Shipped]]:
    """The engines the packages of this Python ship, by name. The name
    `DEFAULT` is `DEFAULT_PACKAGE`'s alone, whose models are given the hub's
    token: another package that takes it has no engine of that name."""
    import importlib.metadata

    found: dict[str, list[_Shipped]] = {}
    seen: set[str] = set()
    for package in importlib.metadata.distributions(path=installed_paths()):
        named = version = ""
        points: list[EntryPoint] = []
        with contextlib.suppress(Exception):  # metadata that do not read
            points = [point for point in package.entry_points if point.group == ENTRY_POINTS]
        if not points:
            continue
        with contextlib.suppress(Exception):  # a package without its metadata
            named, version = str(package.metadata["Name"] or ""), str(package.version)
        # Of two of one name Python takes the first on its path.
        if named and _pips_name(named) in seen:
            continue
        seen.add(_pips_name(named))
        for point in points:
            if point.name == DEFAULT and not _same_package(named, DEFAULT_PACKAGE):
                continue
            folder = _folder_of(point.value, package)
            found.setdefault(point.name, []).append(
                _Shipped(named or point.value, version, folder, named)
            )
    return found


def _packages_said(shipped: list[_Shipped]) -> str:
    return _listed([f"{s.package} {s.version}".strip() for s in shipped])


def _its_package(name: str, shipped: list[_Shipped]) -> tuple[_Shipped, str]:
    """The one of ``shipped`` that has the engine ``name``, and its folder;
    nothing in it is read."""
    if len(shipped) > 1:
        raise EngineRefused(
            f"Two packages have an engine '{name}': {' and '.join(s.package for s in shipped)}.",
            f"Remove one: {sys.executable} -m pip uninstall {shipped[-1].package}",
        )
    package = shipped[0]
    if package.folder is None:
        reason = (
            f"The package {_packages_said(shipped)} names an engine '{name}' and has no folder "
            "for it."
        )
        if _same_package(package.named, DEFAULT_PACKAGE):
            raise EngineRefused(reason, "To install it again:", command=_install_again(shipped))
        raise EngineRefused(reason, "Install the package again, or tell its author.")
    return package, package.folder


def _installed(name: str, shipped: list[_Shipped]) -> Engine:
    package, folder = _its_package(name, shipped)
    engine = read(name, folder, "installed", _packages_said(shipped))
    return dataclasses.replace(engine, package=package.named)


def fake() -> Engine:
    """wfpy's own engine, which needs nothing."""
    return read("fake", OWN_FOLDER / "fake", "wfpy", "wfpy's own")


def find(
    name: str,
    start: str | Path | None = None,
    *,
    model: str = "",
    user: Path | None = None,
    workspace: Path | None = None,
    host: str | None = None,
) -> Engine:
    """`Finder.find`, of one engine."""
    return Finder(start, user=user, workspace=workspace).find(name, model, host)


class Finder:
    """Finds the engines the models of a run starting at ``start`` name. The
    ``[engines.*]`` tables are read as it is made, so that a mistake in one is
    said whatever the models name, and once for all of them, as the installed
    packages and each engine's data file are."""

    def __init__(
        self,
        start: str | Path | None = None,
        *,
        user: Path | None = None,
        workspace: Path | None = None,
    ) -> None:
        self.start, self.user, self.workspace = start, user, workspace
        self.tables = connectors.load_engines(start, user=user, workspace=workspace)
        self._found: dict[str, Engine | EngineRefused] = {}

    @functools.cached_property
    def shipped(self) -> dict[str, list[_Shipped]]:
        return _shipped()

    def find(self, name: str, model: str = "", host: str | None = None) -> Engine:
        """The engine of that name: a folder the workspace's connectors file
        names, or the user's; an installed package's; wfpy's own. ``model`` is
        the table that asks, and ``host`` the host it names, for a message.

        A folder of the connectors files wins over an installed package of the
        same name, the default engine's included, and says so
        (``replaces``)."""
        if name != "fake" and name not in self.tables and name not in self.shipped:
            if name != DEFAULT:
                raise self._none(name, model)
            models = (model,) if model else ()
            raise not_installed(*models, host=host or "default", python=self._python_of(host))
        if name not in self._found:
            try:
                self._found[name] = self._read(name)
            except EngineRefused as exc:
                self._found[name] = exc
        found = self._found[name]
        if isinstance(found, EngineRefused):
            raise found.with_traceback(None)
        return found

    def _read(self, name: str) -> Engine:
        if name == "fake":
            return fake()
        table = self.tables.get(name)
        if name == DEFAULT and table is None:
            return driver()
        if table is not None:
            source = "project" if table.source == "workspace" else "user"
            replaces = ""
            if name in self.shipped:
                replaces = f"the installed {_packages_said(self.shipped[name])}"
            engine = read(name, table.path, source, table.origin)
            return dataclasses.replace(engine, replaces=replaces)
        return _installed(name, self.shipped[name])

    def _python_of(self, host: str | None) -> str:
        """The Python of the host a table names; wfpy's own where the hosts'
        tables cannot be read, which is said to who asks for a host."""
        from wfpy._model_host_client import host_python

        named = None
        with contextlib.suppress(connectors.SettingRefused):
            hosts = connectors.load_hosts(self.start, user=self.user, workspace=self.workspace)
            named = hosts.get(host or "default")
        return host_python(named.python if named is not None else None)

    def _none(self, name: str, model: str) -> EngineRefused:
        shown = printed(name)
        here = {"fake", *self.tables, *self.shipped}
        file = connectors.file_to_write(self.start, user=self.user, workspace=self.workspace)
        add = (
            "To add one, install the package that has it, or say where its folder is, in "
            f'{_shown(file)}:\n  [engines.{name}]\n  path = "engines/{name}"'
            if _NAME.fullmatch(name)
            else "An engine's name is letters, digits, _ and -."
        )
        return EngineRefused(
            f"The model '{model}' needs the engine '{shown}', which this project does not have."
            if model
            else f"This project has no engine '{shown}'.",
            f"{engines_here(here)}\n{add}",
        )


def engines_here(names: Iterable[str]) -> str:
    """The sentence that says which engines there are."""
    said = [printed(name) for name in sorted(names)]
    if len(said) == 1:
        return f"The only engine here is {said[0]}."
    return f"The engines here are {_listed(said)}."


def default_engine(host: HostSpec) -> Engine:
    """`driver`, for a question that is asked on ``host``."""
    try:
        return driver()
    except NotInstalled:
        raise not_installed(host=host.name, python=host.python) from None


@functools.lru_cache(maxsize=1)
def driver() -> Engine:
    """The engine of the diffusers models, that of a table that names none:
    `DEFAULT_PACKAGE`'s. Read once; looked for again as long as it is not
    here, so that an editor's process sees it once it is installed.

    `EngineRefused` where it is not here (`NotInstalled`), or its data file is
    not right, as of any engine: its own models are refused by it
    (``ModelTable.engine_fault``), and a reader of another engine's goes
    without."""
    package = _shipped().get(DEFAULT)
    if package is None:
        raise not_installed()
    try:
        return _installed(DEFAULT, package)
    except EngineRefused as exc:
        if exc.command:
            raise
        # What is wrong is in a file of the package.
        fix = f"{exc.fix}\nTo install {DEFAULT_PACKAGE} again:".lstrip()
        again = _install_again(package)
        raise EngineRefused(exc.reason, fix, command=again, detail=exc.detail) from None


def _is_a_sampler(name: Any) -> bool:
    """Whether the default engine has the sampler ``name``, so that it is no
    mistake of who wrote it; True too where that engine's data file cannot be
    read, or lists none, and nobody knows."""
    try:
        rule = driver().data["options"].get("sampler", {})
    except EngineRefused:
        return True
    return name in rule.get("values", [name])


def shipped() -> dict[str, Engine | EngineRefused]:
    """The engines inside wfpy and those of the installed packages, by name;
    of one that cannot be used, why. The mistake of a package is its engine's
    alone."""
    found: dict[str, Engine | EngineRefused] = {}
    for name, own in ((DEFAULT, driver), ("fake", fake)):
        try:
            found[name] = own()
        except EngineRefused as exc:
            found[name] = exc
    for name, package in sorted(_shipped().items()):
        if name not in found and name not in RESERVED:
            try:
                found[name] = _installed(name, package)
            except EngineRefused as exc:
                found[name] = exc
    return found


# ── An agent and its engine ───────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Ask:
    """What one agent asks of its model: what it makes, what it gives and its
    options."""

    agent: str
    kind: str
    #: The role of each input it gives, with its port (``text`` with none).
    inputs: dict[str, str]
    #: Each output port and its extension.
    outputs: dict[str, str]
    options: dict[str, Any]

    @property
    def task(self) -> str:
        """What it asks of its model in one word, what it makes and from what
        (`driver.HUB_TASKS`), by which the driver holds the model's class
        to its load's rule (`driver._check_class`)."""
        if self.kind == "audio":
            return "text-to-audio"
        if self.kind == "video":
            return "image-to-video" if "reference" in self.inputs else "text-to-video"
        if "mask" in self.inputs:
            return "inpainting"
        return "image-to-image" if "reference" in self.inputs else "text-to-image"

    def said(self) -> dict[str, Any]:
        """As an engine reads it (``asks`` of a request). The seed and the
        roles are wfpy's: each output has its seed, each input its role."""
        options = {k: v for k, v in self.options.items() if k not in ("seed", "roles")}
        return {"agent": self.agent, "inputs": list(self.inputs), "options": options}


def _listed(items: list[str], last: str = "and") -> str:
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {last} {items[-1]}"


def engine_of(table: ModelTable) -> Engine:
    """The engine a model's table runs on, or why it cannot be used; the
    default one's for a table that names none (a server's), whose figures
    nobody asks."""
    if table.engine_fault is not None:
        raise table.engine_fault
    return table.runs_on or driver()


def misfits_of(table: ModelTable, ask: Ask) -> list[dict[str, Any]]:
    """`misfits` of the engine a model's table runs on."""
    return misfits(engine_of(table), ask, table.name)


def misfits(engine: Engine, ask: Ask, model: str) -> list[dict[str, Any]]:
    """What ``ask`` asks that ``engine`` does not do, in plain words, as
    ``wfpy models needed --json`` says a refusal: ``kind`` (``engine``,
    ``inputs`` or ``options``), ``agent``, ``model``, ``reason``, ``fix``,
    ``command``, ``check`` and ``detail``. Read from the data file: nothing is
    started."""
    data = engine.data
    who, its_model = f"Agent '{ask.agent}'", f"its model '{model}'"
    makes_it = _MAKES_SAID[ask.kind]
    found: list[dict[str, Any]] = []

    def no(kind: str, reason: str, fix: str) -> None:
        found.append({
            "kind": kind, "agent": ask.agent, "model": model, "reason": reason, "fix": fix,
            "command": None, "check": None, "detail": None,
        })  # fmt: skip

    makes = data["makes"].get(ask.kind)
    if makes is None:
        made = _listed([_MAKES_SAID[kind] for kind in data["makes"]])
        no("engine", f"{who} makes {makes_it}, and {its_model} makes {made} only.",
           f"Choose a model that makes {makes_it} for '{ask.agent}'.")  # fmt: skip
        return found
    for port, ext in ask.outputs.items():
        if ext not in makes["extensions"]:
            writes = _listed(makes["extensions"], "or")
            no("engine", f"{who} writes a {ext} file, and {its_model} writes {writes} only.",
               f"Give its output {port} the extension {writes}, or choose another model for "
               f"'{ask.agent}'.")  # fmt: skip
    for role, port in ask.inputs.items():
        if role in makes["inputs"]:
            continue
        takes = _listed([_INPUT_SAID[r] for r in makes["inputs"]], "or")
        only = " only" if len(makes["inputs"]) == 1 else ""
        given = _INPUT_SAID[role]
        remove = f"remove its input {port}" if port else "remove its prompt and its text inputs"
        no("inputs", f"{who} gives its model {given}, and '{model}' makes {makes_it} from "
           f"{takes}{only}.",
           f"Choose a model that makes {makes_it} from {given} for '{ask.agent}', or {remove}.",
           )  # fmt: skip
    for role in makes["needs"]:
        if role in ask.inputs:
            continue
        missing = "no text" if role == "text" else f"no {_INPUT_SAID[role].split(' ', 1)[1]}"
        fix = {
            "text": f"Write a prompt for '{ask.agent}', or give it a text input.",
            "reference": f"Give '{ask.agent}' a picture: a File input with an image extension.",
            "mask": f"Give '{ask.agent}' a mask: a File input with the role 'mask' in "
            "options['roles'].",
            "video": f"Give '{ask.agent}' a video: a File input with the extension .mp4.",
            "sound": f"Give '{ask.agent}' a sound: a File input with the extension .wav.",
        }[role]
        no("inputs", f"{who} gives its model {missing}, and '{model}' needs one to make "
           f"{makes_it}.", fix)  # fmt: skip
    for name, value in ask.options.items():
        if name in ("seed", "roles", "extra"):
            continue
        rule = data["options"].get(name)
        if rule is None or ask.kind not in rule["kinds"]:
            made = "" if rule is None else f" for {makes_it}"
            no("options", f"{who} sets options['{name}'], which {its_model} does not take{made}.",
               f"Remove it, or choose another model for '{ask.agent}'.")  # fmt: skip
        elif name == "sampler" and value not in rule.get("values", [value]):
            known = f"{its_model} does not take" if _is_a_sampler(value) else "does not exist"
            no("options", f"{who} uses the sampler '{value}', which {known}.",
               f"Use one of {', '.join(rule['values'])}.")  # fmt: skip
        else:
            _held(no, who, its_model, f"options['{name}']", rule, value)
    own = data["extra"]
    for name, value in (ask.options.get("extra") or {}).items():
        said = f"options['extra']['{name}']"
        rule = own.get(name, own.get("*"))
        if rule is None:
            has = _listed([k for k in own if "refused" not in own[k]])
            no("options", f"{who} sets {said}, which {its_model} does not have.",
               f"Remove it. {f'It has {has}.' if has else 'It has none of its own.'}")  # fmt: skip
        elif "kinds" in rule and ask.kind not in rule["kinds"]:
            made = _listed([_MAKES_SAID[k] for k in rule["kinds"]])
            no("options", f"{who} sets {said}, which is for {made}, and it makes {makes_it}.",
               "Remove it.")  # fmt: skip
        elif "refused" in rule:
            use = f"Remove it, and use {rule['refused']} instead." if rule["refused"] else ""
            by = "wfpy" if engine.source == "wfpy" else its_model
            no("options", f"{who} sets {said}, which {by} sets itself.", use or "Remove it.")
        elif rule:
            _held(no, who, its_model, said, rule, value)
    return found


def _held(no: Any, who: str, its_model: str, said: str, rule: dict[str, Any], value: Any) -> None:
    fault = value_fault(rule, value)
    if fault is not None:
        no("options", f"{who} sets {said} to {value!r}, which {its_model} does not take.",
           f"It must be {fault}.")  # fmt: skip


def lines(refusals: list[dict[str, Any]]) -> list[str]:
    """`misfits` as text, each a sentence and, below it, what to do."""
    said: list[str] = []
    for refusal in refusals:
        said.append(str(refusal["reason"]))
        said += [f"  {line}" for line in str(refusal["fix"]).splitlines()]
        if refusal.get("command"):
            said.append(f"  {refusal['command']}")
        if refusal.get("detail"):
            said.append(f"  Detail: {refusal['detail']}")
    return said


def refusal_of(exc: Told, agent: str | None, model: str) -> dict[str, Any]:
    """A model or an engine that cannot be used, as `misfits` says a refusal."""
    return {
        "kind": "engine" if isinstance(exc, EngineRefused) else "model",
        "agent": agent, "model": model, "reason": exc.reason, "fix": exc.fix,
        "command": exc.command, "check": None, "detail": exc.detail,
    }  # fmt: skip


def table_as_text(values: Mapping[str, Any]) -> str:
    """A table's values as one text, the same for the same values: a part of
    a frozen ``ModelTable`` and of a model's key."""
    return json.dumps(dict(values), sort_keys=True, default=str)


__all__ = [
    "CONTRACTS",
    "DEFAULT",
    "Engine",
    "EngineRefused",
    "fake",
    "find",
    "read",
    "table_as_text",
    "value_fault",
    "words",
]
