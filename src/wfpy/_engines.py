"""Engines: what runs a ``local`` generation agent's model.

An engine is a folder of two files (docs/proposals/engines.md). ``engine.toml``
says what it makes, what it takes and what it needs; ``engine.py`` loads a
model and generates with it. wfpy reads the first and never runs the second:
only the model's own process does (``_model_host``), on the host's Python.

Here are the reader of ``engine.toml`` (`read`), which refuses every key the
contract does not have, so that a word written wrong is never ignored, and
where an engine is found (`find`: the connectors files, an installed package,
wfpy's own).

The only engine inside wfpy is ``fake``, which needs nothing. The driver of
``diffusers``, the engine of a table that names none, is still in the host
file, beside this door: a table of it has no `Engine` until it leaves.
"""

from __future__ import annotations

import contextlib
import dataclasses
import functools
import json
import math
import os
import re
import sys
from pathlib import Path
from typing import Any, Mapping

from wfpy import connectors
from wfpy.connectors import ModelTable, SettingRefused

#: The numbers of the contract this wfpy knows (``contract`` of a data file).
CONTRACTS = (1,)
DATA_FILE = "engine.toml"
CODE_FILE = "engine.py"
#: The entry points of a package that ships an engine: the engine's name, and
#: the package whose folder holds the two files.
ENTRY_POINTS = "wfpy.engines"
#: The engine of a table that names none.
DEFAULT = "diffusers"
#: The engines inside wfpy, a folder each.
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


class EngineRefused(SettingRefused):
    """An engine that cannot be used, in plain words: ``reason`` says what is
    wrong, ``fix`` what to do, ``command`` is a command to copy, ``detail`` the
    file. Its text is made of them, one to a line."""

    def __init__(
        self, reason: str, fix: str = "", *, command: str | None = None, detail: str | None = None
    ) -> None:
        self.reason, self.fix, self.command, self.detail = reason, fix, command, detail
        lines = [reason[:1].lower() + reason[1:] if reason.startswith("The ") else reason]
        if fix:
            lines += [f"  {line}" for line in fix.splitlines()]
        if command and command not in fix:
            lines.append(f"  {command}")
        if detail:
            lines.append(f"  Detail: {detail}")
        super().__init__("\n".join(lines))


class _Fault(Exception):
    """What is wrong in a data file, and what to write in its place."""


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

    def listed_models(self) -> tuple[str, ...]:
        return tuple(self.data["models"])

    def fetches(self) -> bool:
        """Whether a model of it can be downloaded."""
        return bool(self.data["models"]) or "fetch" in self.data["answers"]

    def host_said(self, model: str) -> dict[str, Any]:
        """What a request tells the host of it: the host reads no TOML, and
        has no table of engines of its own."""
        entry = self.data["models"].get(model) or {}
        rules = {**self.data["extra"], **self.data["options"]}
        return {
            "name": self.name,
            "folder": self.folder,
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
            "files": {name: self.data["files"][name] for name in entry.get("files", [])},
        }

    def described(self) -> dict[str, Any]:
        """The engine as an editor reads it (the feature ``agentTransports``,
        ``engines``): its kinds with what each can be given and needs, and its
        options, its own options and its table's keys, each entry in the form
        ``transports.local.options`` has."""
        own = self.data["extra"]
        return {
            "kinds": {kind: dict(makes) for kind, makes in self.data["makes"].items()},
            "options": {k: dict(rule) for k, rule in self.data["options"].items()},
            "extra": {k: dict(r) for k, r in own.items() if k != "*" and "refused" not in r},
            "refusedExtra": {k: r["refused"] for k, r in own.items() if "refused" in r},
            "otherExtra": "*" in own,
            "table": {k: dict(rule) for k, rule in self.data["table"].items()},
        }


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


def _known(found: Mapping[str, Any], keys: tuple[str, ...], where: str) -> None:
    for key in found:
        if key not in keys:
            raise _Fault(f"{where} has no key '{key}'. Its keys are {', '.join(keys)}.")


def _is_table(value: Any, where: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise _Fault(f"{where} must be a table, not {value!r}.")
    return value


def _is_text(value: Any, where: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise _Fault(f"{where} must be a text, not {value!r}.")
    return value


def _texts(value: Any, where: str, among: tuple[str, ...] | None = None) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
        raise _Fault(f"{where} must be a list of texts, not {value!r}.")
    for item in value:
        if among is not None and item not in among:
            raise _Fault(f"{where} has '{item}'. It takes {', '.join(among)}.")
    if len(set(value)) != len(value):
        raise _Fault(f"{where} names one thing twice.")
    return list(value)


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


def _rule(entry: Any, where: str, base: dict[str, Any] | None, kinds: list[str]) -> dict[str, Any]:
    """One entry of ``[options]`` (``base``: what wfpy says of the word),
    ``[extra]`` or ``[table]``: its type, its bounds, its values, each inside
    wfpy's own."""
    said = dict(_is_table(entry, where))
    _known(said, _RULE_KEYS, where)
    if base is not None:
        if "type" in said and said["type"] != base["type"]:
            raise _Fault(f"{where}: its type is {base['type']}, in every engine. Leave type out.")
        said = {**base, **said}
        if "min" in entry and "minExclusive" not in entry and entry["min"] != base.get("min"):
            # wfpy's own bound may leave its end out (more than 0 seconds);
            # an engine's is the least it takes, unless it says otherwise.
            said.pop("minExclusive", None)
    kind = said.get("type")
    if kind is None:
        raise _Fault(f"{where} must say its type: {', '.join(_TYPES)}.")
    if kind not in _TYPES and (base is None or kind != base["type"]):
        raise _Fault(f"{where}: type must be one of {', '.join(_TYPES)}, not {kind!r}.")
    if "kinds" in said:
        allowed = tuple(k for k in (base or {}).get("kinds", kinds) if k in kinds)
        if base is not None and entry.get("kinds") is None:
            said["kinds"] = list(allowed)
        else:
            _texts(said["kinds"], f"{where}: kinds", allowed)
    if not isinstance(said.get("minExclusive", False), bool):
        raise _Fault(f"{where}: minExclusive must be true or false.")
    if "note" in said:
        _is_text(said["note"], f"{where}: note")
    for bound in ("min", "max"):
        if bound not in said:
            continue
        value = said[bound]
        if kind not in ("int", "number"):
            raise _Fault(f"{where}: {bound} is for a number, and this is {_TYPE_SAID[str(kind)]}.")
        if _type_fault("number", value) is not None:
            raise _Fault(f"{where}: {bound} must be a number, not {value!r}.")
        widest = (base or {}).get(bound)
        if widest is not None and (value < widest if bound == "min" else value > widest):
            least = "at least" if bound == "min" else "at most"
            raise _Fault(f"{where}: {bound} must be {least} {widest:g}, wfpy's bound, not {value}.")
    if "min" in said and "max" in said and said["min"] > said["max"]:
        raise _Fault(f"{where}: min is {said['min']} and max is {said['max']}.")
    if "values" in said:
        values = said.pop("values")
        if kind not in ("str", "int", "number") or not isinstance(values, list) or not values:
            raise _Fault(f"{where}: values must be a list of the texts or numbers it takes.")
        for value in values:
            fault = value_fault(said, value)
            if fault is not None:
                raise _Fault(f"{where}: values has {value!r}, and each must be {fault}.")
        said["values"] = list(values)
    if "default" in said:
        fault = value_fault(said, said["default"])
        if fault is not None:
            raise _Fault(f"{where}: default must be {fault}, not {said['default']!r}.")
    return said


def _makes(found: dict[str, Any]) -> dict[str, dict[str, Any]]:
    from wfpy._generation_runtime import KINDS

    makes = _is_table(found.get("makes", {}), "[makes]")
    if not makes:
        tables = ", ".join(f"[makes.{kind}]" for kind in KINDS)
        raise _Fault(f"It does not say what the engine makes. Add one or more of {tables}.")
    read: dict[str, dict[str, Any]] = {}
    for kind, entry in makes.items():
        where = f"[makes.{kind}]"
        if kind not in KINDS:
            raise _Fault(f"{where}: an engine makes {', '.join(KINDS)}.")
        keys = ("extensions", "inputs", "needs") + (("writes",) if kind == "audio" else ())
        _known(_is_table(entry, where), keys, where)
        for key in ("extensions", "inputs"):
            if not entry.get(key):
                raise _Fault(f"{where} must have {key}, a list.")
        read[kind] = {
            "extensions": _texts(entry["extensions"], f"{where}: extensions", KINDS[kind].exts),
            "inputs": _texts(entry["inputs"], f"{where}: inputs", INPUTS),
            "needs": _texts(entry.get("needs", []), f"{where}: needs", INPUTS),
        }
        for role in read[kind]["needs"]:
            if role not in read[kind]["inputs"]:
                raise _Fault(f"{where}: needs has '{role}', which its inputs do not have.")
        if not isinstance(entry.get("writes", False), bool):
            raise _Fault(f"{where}: writes must be true or false.")
        if entry.get("writes"):
            read[kind]["writes"] = True
    return read


def _own_options(found: dict[str, Any], kinds: list[str]) -> dict[str, dict[str, Any]]:
    read: dict[str, dict[str, Any]] = {}
    for name, entry in _is_table(found.get("extra", {}), "[extra]").items():
        where = f"[extra] {name}"
        if name == "*":
            if _is_table(entry, where):
                raise _Fault('[extra] "*" takes no key: write "*" = {}.')
            read[name] = {}
        elif not name.isidentifier():
            raise _Fault(f"{where}: an option's name is letters, digits and _.")
        elif "refused" in _is_table(entry, where):
            _known(entry, ("refused", "kinds", "note"), where)
            if not isinstance(entry["refused"], str):
                raise _Fault(f"{where}: refused must be a text: what to use instead, or empty.")
            if "kinds" in entry:
                _texts(entry["kinds"], f"{where}: kinds", tuple(kinds))
            read[name] = dict(entry)
        else:
            read[name] = _rule(entry, where, None, kinds)
    return read


def _table_keys(found: dict[str, Any]) -> dict[str, dict[str, Any]]:
    read: dict[str, dict[str, Any]] = {}
    for name, entry in _is_table(found.get("table", {}), "[table]").items():
        where = f"[table] {name}"
        if name in WFPY_KEYS + _SERVER_KEYS:
            raise _Fault(f"{where}: wfpy reads that key itself. Give yours another name.")
        if not _NAME.fullmatch(name):
            raise _Fault(f"{where}: a key's name is letters, digits, _ and -.")
        entry = dict(_is_table(entry, where))
        parts = entry.pop("parts", None)
        if parts is not None and (name != "dtype" or not isinstance(parts, bool)):
            raise _Fault(f"{where}: parts is for dtype, and is true or false.")
        shared = SHARED_KEYS.get(name)
        base = None if shared is None else {"type": shared}
        rule = _rule(entry, where, base, [])
        among = {"dtype": connectors._DTYPES, "offload": connectors._OFFLOADS}.get(name)
        if among is not None:
            _texts(rule.setdefault("values", list(among)), f"{where}: values", among)
        if parts:
            rule["parts"] = True
        read[name] = rule
    return read


def _packages(found: dict[str, Any]) -> list[dict[str, str]]:
    packages = found.get("packages", [])
    if not isinstance(packages, list):
        raise _Fault("The packages are written [[packages]], with two brackets, once for each.")
    read: list[dict[str, str]] = []
    for entry in packages:
        where = "[[packages]]"
        _known(_is_table(entry, where), ("module", "pip", "say"), where)
        module = _is_text(entry.get("module", ""), f"{where}: module")
        if not _MODULE.fullmatch(module):
            raise _Fault(f"{where}: module is the name a program imports, not {module!r}.")
        if ("pip" in entry) == ("say" in entry):
            raise _Fault(
                f"{where} {module}: say how to install it: pip (what to give pip) or say (a "
                "sentence), one of the two."
            )
        how = "pip" if "pip" in entry else "say"
        read.append({"module": module, how: _is_text(entry[how], f"{where} {module}: {how}")})
    return read


def _held_together(files: Mapping[str, Any]) -> None:
    """The files of one model, or one file, held to the rules of the store
    that keeps them (`_listed_files`): names become paths there."""
    from wfpy import _listed_files

    try:
        _listed_files.check_files(files)
    except _listed_files.Refused as exc:
        raise _Fault(exc.message) from None


def _files(found: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    files: dict[str, Any] = {}
    for name, entry in _is_table(found.get("files", {}), "[files]").items():
        where = f'[files."{name}"]'
        _known(_is_table(entry, where), ("url", "bytes", "sha256"), where)
        _held_together({name: entry})
        files[name] = {**entry, "sha256": entry["sha256"].lower()}
    models: dict[str, Any] = {}
    listed: set[str] = set()
    for model, entry in _is_table(found.get("models", {}), "[models]").items():
        where = f"[models.{model}]"
        if not _MODEL.fullmatch(model):
            raise _Fault(f"{where}: a model's name is letters, digits, dots, _ and -.")
        _known(_is_table(entry, where), ("files",), where)
        names = _texts(entry.get("files"), f"{where}: files")
        if not names:
            raise _Fault(f"{where}: files must name the model's files.")
        for name in names:
            if name not in files:
                raise _Fault(f"{where} lists '{name}', which no [files.\"{name}\"] describes.")
        _held_together({name: files[name] for name in names})
        listed.update(names)
        models[model] = {"files": names}
    for name in files:
        if name not in listed:
            raise _Fault(f'[files."{name}"]: no model lists it. Add it to the files of one.')
    return models, files


def _token_origin(found: dict[str, Any], lists: bool, takes_token: bool) -> str | None:
    """The one server a person's token may be sent to for the listed files.
    Every other address is asked without it."""
    origin = found.get("token_origin")
    if origin is None:
        if lists and takes_token:
            raise _Fault(
                "[table] token_env: say which server a token is for, as "
                'token_origin = "https://huggingface.co".'
            )
        return None
    if not isinstance(origin, str) or not _ORIGIN.fullmatch(origin):
        raise _Fault(
            f'token_origin must be a server with no path, as "https://huggingface.co", not '
            f"{origin!r}."
        )
    if not lists or not takes_token:
        raise _Fault("token_origin is for the files of [models], with token_env = {} in [table].")
    return origin


def _parsed(text: bytes) -> dict[str, Any]:
    try:
        return connectors.toml_read(text.decode("utf-8"))
    except UnicodeDecodeError:
        raise _Fault("It is not a text file in UTF-8.") from None
    except ValueError as exc:
        raise _Fault(f"It is not written as TOML is: {exc}.") from None


def _data(text: bytes, name: str) -> dict[str, Any]:
    """The content of an ``engine.toml``, each key held to the contract."""
    found = _parsed(text)
    contract = found.get("contract")
    if isinstance(contract, bool) or not isinstance(contract, int):
        raise _Fault("It must say which contract it is written for: contract = 1.")
    if contract > max(CONTRACTS):
        # Said before any other key: a newer contract may have others.
        raise EngineRefused(
            f"The engine '{name}' was written for a newer wfpy (contract {contract}, and this "
            f"wfpy knows {max(CONTRACTS)}).",
            "Update wfpy:",
            command=f"{sys.executable} -m pip install -U wfpy",
        )
    if contract not in CONTRACTS:
        raise _Fault(f"There is no contract {contract}. Write contract = {max(CONTRACTS)}.")
    _known(found, _TOP, "It")
    version = _is_text(found.get("version", ""), "version")
    about = _is_text(found["about"], "about") if "about" in found else ""
    python = found.get("python")
    if python is not None and not (isinstance(python, str) and _PYTHON.fullmatch(python.strip())):
        raise _Fault(f'python must be the oldest one it runs on, as ">=3.11", not {python!r}.')
    makes = _makes(found)
    kinds = list(makes)
    base = words()
    options: dict[str, dict[str, Any]] = {}
    for key, entry in _is_table(found.get("options", {}), "[options]").items():
        if key in ("seed", "roles", "extra"):
            raise _Fault(f"[options] {key}: every engine has it. Leave it out.")
        if key not in base:
            raise _Fault(
                f"[options] {key}: wfpy has no option of that name. Put an option of the "
                "engine's own under [extra]."
            )
        options[key] = _rule(entry, f"[options] {key}", base[key], kinds)
    models, files = _files(found)
    own = _own_options(found, kinds)
    answers = _texts(found.get("answers", []), "answers", ANSWERS)
    if "fetch" in answers and "look" not in answers:
        raise _Fault("answers has 'fetch' and no 'look': only a look says a model is not here.")
    if "fetch" in answers and models:
        raise _Fault("answers has 'fetch', and wfpy fetches the files of [models]. Keep one.")
    look_reads = _texts(found.get("look_reads", []), "look_reads")
    for key in look_reads:
        if key not in options and "refused" in own.get(key, {"refused": ""}):
            raise _Fault(f"look_reads has '{key}', which is no option of [options] or [extra].")
    table = _table_keys(found)
    return {
        "contract": contract,
        "version": version,
        "about": about,
        "python": python,
        "answers": answers,
        "look_reads": look_reads,
        "cache_env": _texts(found.get("cache_env", []), "cache_env"),
        "tasks": _texts(found.get("tasks", []), "tasks"),
        "token_origin": _token_origin(found, bool(models), "token_env" in table),
        "makes": makes,
        "options": options,
        "extra": own,
        "table": table,
        "packages": _packages(found),
        "models": models,
        "files": files,
    }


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
    try:
        data = _data(path.read_bytes(), name)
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
    return Engine(name, os.path.realpath(folder), data, source, where)


# ── Finding an engine ─────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class _Shipped:
    """An entry point of ``ENTRY_POINTS``: the package that has it, and the
    folder it names (None: the package has no such folder)."""

    package: str
    version: str
    folder: str | None


def _folder_of(value: str) -> str | None:
    """The folder of the package an entry point names, found without running
    any of the package's code: only its top level is looked up (looking up a
    package inside it would import it)."""
    import importlib.util

    top, *rest = value.partition(":")[0].strip().split(".")
    try:
        spec = importlib.util.find_spec(top)
    except (ImportError, ValueError):
        return None
    bases = (spec and spec.submodule_search_locations) or ()
    folders = [os.path.join(base, *rest) for base in bases]
    # The one that holds the data file, or the first there is.
    folders.sort(key=lambda folder: not os.path.isfile(os.path.join(folder, DATA_FILE)))
    return folders[0] if folders else None


def _shipped() -> dict[str, list[_Shipped]]:
    """The engines the packages of this Python ship, by name."""
    import importlib.metadata

    found: dict[str, list[_Shipped]] = {}
    for point in importlib.metadata.entry_points(group=ENTRY_POINTS):
        dist = point.dist
        found.setdefault(point.name, []).append(
            _Shipped(
                str(dist.metadata["Name"]) if dist is not None else point.value,
                str(dist.version) if dist is not None else "",
                _folder_of(point.value),
            )
        )
    return found


def _installed(name: str, shipped: list[_Shipped]) -> Engine:
    if len(shipped) > 1:
        raise EngineRefused(
            f"Two packages have an engine '{name}': {' and '.join(s.package for s in shipped)}.",
            f"Remove one: {sys.executable} -m pip uninstall {shipped[-1].package}",
        )
    package = shipped[0]
    where = f"{package.package} {package.version}".strip()
    if package.folder is None:
        raise EngineRefused(
            f"The package {where} names an engine '{name}' and has no folder for it.",
            "Install the package again, or tell its author.",
        )
    return read(name, package.folder, "installed", where)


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
) -> Engine | None:
    """The engine of that name for a run starting at ``start``: a folder the
    workspace's connectors file names, or the user's; an installed package's;
    wfpy's own. ``model`` is the table that asks, for a message.

    A project's folder wins over an installed package of the same name, the
    default engine's included. None: the driver inside wfpy; a package that
    ships ``diffusers`` is not looked for until it leaves."""
    if name == "fake":
        return fake()
    tables = connectors.load_engines(start, user=user, workspace=workspace)
    table = tables.get(name)
    if table is not None:
        source = "project" if table.source == "workspace" else "user"
        return read(name, table.path, source, table.origin)
    if name == DEFAULT:
        return None
    shipped = _shipped().get(name)
    if shipped:
        return _installed(name, shipped)
    root = connectors.workspace_root(start)
    file = connectors.workspace_file(root) if workspace is None else workspace
    file = file or (user if user is not None else connectors.user_file())
    who = f"The model '{model}' names the engine '{name}'" if model else f"A model names '{name}'"
    raise EngineRefused(
        f"{who}, and there is none of that name.",
        f"An engine is a folder. Say where it is, in {_shown(file)}:\n"
        f"  [engines.{name}]\n"
        f'  path = "engines/{name}"',
    )


@functools.lru_cache(maxsize=1)
def driver() -> Engine:
    """What the ``diffusers`` driver takes. Its code is still in the host
    file, so its folder here has the data file alone, and a table of it has
    no `Engine` (`find`): this is for the check of an agent, and for the
    feature ``agentTransports``."""
    data = _data((OWN_FOLDER / DEFAULT / DATA_FILE).read_bytes(), DEFAULT)
    return Engine(DEFAULT, "", data, "wfpy", "wfpy's own")


def shipped() -> list[Engine]:
    """The engines inside wfpy and those of the installed packages. One that
    cannot be read is left out: it is said where a model names it."""
    found = [driver(), fake()]
    for name, package in sorted(_shipped().items()):
        if name not in (*RESERVED, DEFAULT):
            with contextlib.suppress(EngineRefused):
                found.append(_installed(name, package))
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
        (`_model_host.HUB_TASKS`), by which the driver holds the model's class
        to its load's rule (`_model_host._check_class`)."""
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


def misfits_of(table: ModelTable, ask: Ask) -> list[dict[str, Any]]:
    """`misfits` of the engine a model's table runs on."""
    return misfits(table.runs_on or driver(), ask, table.name)


def misfits(engine: Engine, ask: Ask, model: str) -> list[dict[str, Any]]:
    """What ``ask`` asks that ``engine`` does not do, in plain words, as
    ``wfpy models needed --json`` says a refusal: ``kind`` (``engine``,
    ``inputs`` or ``options``), ``agent``, ``model``, ``reason``, ``fix``,
    ``command``, ``check`` and ``detail``. Read from the data file: nothing is
    started."""
    data = engine.data
    who, whose = f"Agent '{ask.agent}'", f"the engine '{engine.name}'"
    found: list[dict[str, Any]] = []

    def no(kind: str, reason: str, fix: str) -> None:
        found.append({
            "kind": kind, "agent": ask.agent, "model": model, "reason": reason, "fix": fix,
            "command": None, "check": None, "detail": None,
        })  # fmt: skip

    another = f"Give '{ask.agent}' a model of another engine"
    makes = data["makes"].get(ask.kind)
    if makes is None:
        made = _listed([_MAKES_SAID[kind] for kind in data["makes"]])
        no("engine", f"{who} makes {_MAKES_SAID[ask.kind]}, and {whose} makes {made} only.",
           f"{another}.")  # fmt: skip
        return found
    for port, ext in ask.outputs.items():
        if ext not in makes["extensions"]:
            writes = _listed(makes["extensions"], "or")
            no("engine", f"{who} writes a {ext} file, and {whose} writes {writes} only.",
               f"Give its output {port} the extension {writes}, or {another[0].lower()}"
               f"{another[1:]}.")  # fmt: skip
    for role, port in ask.inputs.items():
        if role in makes["inputs"]:
            continue
        takes = _listed([_INPUT_SAID[r] for r in makes["inputs"]], "or")
        only = " only" if len(makes["inputs"]) == 1 else ""
        gives = f"gives its model {_INPUT_SAID[role]}"
        remove = f"remove its input {port}" if port else "remove its prompt and its text inputs"
        makes_it = f"{whose} makes {_MAKES_SAID[ask.kind]} from {takes}{only}"
        no("inputs", f"{who} {gives}, and {makes_it}.", f"{another}, or {remove}.")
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
        no("inputs", f"{who} gives its model {missing}, and {whose} needs one to make "
           f"{_MAKES_SAID[ask.kind]}.", fix)  # fmt: skip
    for name, value in ask.options.items():
        if name in ("seed", "roles", "extra"):
            continue
        rule = data["options"].get(name)
        if rule is None or ask.kind not in rule["kinds"]:
            made = "" if rule is None else f" for {_MAKES_SAID[ask.kind]}"
            no("options", f"{who} sets options['{name}'], which {whose} does not take{made}.",
               f"Remove it, or {another[0].lower()}{another[1:]}.")  # fmt: skip
            continue
        _held(no, who, whose, f"options['{name}']", rule, value)
    own = data["extra"]
    for name, value in (ask.options.get("extra") or {}).items():
        said = f"options['extra']['{name}']"
        rule = own.get(name, own.get("*"))
        if rule is None:
            has = _listed([k for k in own if "refused" not in own[k]])
            no("options", f"{who} sets {said}, and {whose} has no such option.",
               f"Remove it. {f'It has {has}.' if has else 'It has none of its own.'}")  # fmt: skip
        elif "kinds" in rule and ask.kind not in rule["kinds"]:
            made = _listed([_MAKES_SAID[k] for k in rule["kinds"]])
            no("options", f"{who} sets {said}, which is for {made}, and it makes "
               f"{_MAKES_SAID[ask.kind]}.", "Remove it.")  # fmt: skip
        elif "refused" in rule:
            use = f"Use {rule['refused']} in its place." if rule["refused"] else "Remove it."
            no("options", f"{who} sets {said}, which {whose} sets itself.", use)
        elif rule:
            _held(no, who, whose, said, rule, value)
    return found


def _held(no: Any, who: str, whose: str, said: str, rule: dict[str, Any], value: Any) -> None:
    fault = value_fault(rule, value)
    if fault is not None:
        no("options", f"{who} sets {said} to {value!r}, and {whose} does not take that.",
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


def refusal_of(exc: EngineRefused, agent: str | None, model: str) -> dict[str, Any]:
    """An engine that cannot be used, as `misfits` says a refusal."""
    return {
        "kind": "engine", "agent": agent, "model": model, "reason": exc.reason, "fix": exc.fix,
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
