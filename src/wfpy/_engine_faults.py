"""Every mistake of an ``engine.toml``, each with its line.

wfpy's reader (`_engines.read`) stops at the first mistake, which is all a run
needs. Whoever writes an engine wants them all at once: here each part of the
file is put alone into a file that is right, and the reader is asked about
that. So the rules and the words are the reader's own, and nothing of them is
written twice."""

from __future__ import annotations

import dataclasses
import json
import re
from types import MappingProxyType
from typing import Any, Callable, Iterator, Mapping

from wfpy import _engines, connectors

_Path = tuple[Any, ...]

#: A file with no mistake, which each part is tried in.
_RIGHT: dict[str, Any] = {
    "contract": max(_engines.CONTRACTS),
    "version": "1",
    "makes": {"audio": {"extensions": [".wav"], "inputs": ["text"]}},
}
_A_FILE = {"url": "https://example.org/f", "bytes": 1, "sha256": "0" * 64}
_TABLES = ("makes", "options", "extra", "table", "models", "files")


@dataclasses.dataclass(frozen=True)
class Fault:
    """One mistake: the line it is on (None: of the whole file) and what to
    write in its place."""

    line: int | None
    text: str

    def __str__(self) -> str:
        at = f", line {self.line}" if self.line else ""
        return f"{_engines.DATA_FILE}{at}: {self.text}"


def faults(text: bytes, name: str) -> list[Fault]:
    """Every mistake of the data file ``text``, in the order of its lines."""
    first = _asked(text, name)
    if first is None:
        return []
    try:
        whole = text.decode("utf-8").replace("\r\n", "\n")
        found = connectors.toml_read(whole)
    except ValueError:
        # Not TOML: nothing of it can be read, and its error says the line.
        at = re.search(r"at line (\d+)", first)
        return [Fault(int(at.group(1)) if at else None, first)]
    lines = _lines(whole)
    contract = found.get("contract")
    if isinstance(contract, int) and contract > max(_engines.CONTRACTS):
        return [Fault(lines.get(("contract",)), first)]
    said: dict[str, int | None] = {}
    for path, fault in _parts(found, lambda part: _asked(_as_toml(part).encode(), name)):
        while path and path not in lines:
            path = path[:-1]
        said.setdefault(fault, lines.get(path))
    if first not in said:
        # The reader's own answer is never lost, whatever the parts said.
        said[first] = None
    made = [Fault(line, fault) for fault, line in said.items()]
    return sorted(made, key=lambda fault: fault.line or 0)


def _asked(text: bytes, name: str) -> str | None:
    """What the reader says is wrong with ``text``, or None."""
    try:
        _engines._data(text, name)
    except _engines._Fault as fault:
        return str(fault)
    except _engines.EngineRefused as refused:
        return " ".join(filter(None, [refused.reason, refused.fix, refused.command]))
    return None


def _parts(
    found: dict[str, Any], ask: Callable[[dict[str, Any]], str | None]
) -> Iterator[tuple[_Path, str]]:
    """Each mistake of ``found`` with the path of the key it is in."""
    from wfpy._generation_runtime import KINDS

    base = dict(_RIGHT)

    def alone(path: _Path, **part: Any) -> Iterator[tuple[_Path, str]]:
        fault = ask({**base, **part})
        if fault is not None:
            yield path, fault

    def one(table: str, key: str, **part: Any) -> Callable[[Any], str | None]:
        return lambda entry: ask({**base, **part, table: {key: entry}})

    def tables(key: str) -> dict[str, Any]:
        value = found.get(key, {})
        return value if isinstance(value, dict) else {}

    for key, value in found.items():
        if key not in _engines._TOP or (key in _TABLES and not isinstance(value, dict)):
            yield from alone((key,), **{key: value})
    for key in ("contract", "version"):
        without = {k: v for k, v in base.items() if k != key}
        fault = ask({**without, **({key: found[key]} if key in found else {})})
        if fault is not None:
            yield (key,), fault
    for key in ("about", "python", "cache_env", "tasks"):
        if key in found:
            yield from alone((key,), **{key: found[key]})

    if not found.get("makes"):
        fault = ask({k: v for k, v in base.items() if k != "makes"})
        if fault is not None:
            yield ("makes",), fault
    made: dict[str, Any] = {}
    for kind, entry in tables("makes").items():
        right: dict[str, Any] = {"inputs": list(_engines.INPUTS)}
        if kind in KINDS:
            right["extensions"] = list(KINDS[kind].exts)
            made[kind] = right
        yield from _each(("makes", kind), entry, one("makes", kind), right)
    base["makes"] = made or base["makes"]

    for table in ("options", "extra", "table"):
        for key, entry in tables(table).items():
            yield from _each((table, key), entry, one(table, key))

    lists: dict[str, Any] = {}
    if tables("models"):
        lists = {"models": {"m": {"files": ["f"]}}, "files": {"f": _A_FILE}}
    if "answers" in found:
        yield from alone(("answers",), answers=found["answers"], **lists)
    if "look_reads" in found:
        options: dict[str, Any] = {key: {} for key in tables("options") if key in _engines.words()}
        own = {
            key: {"refused": ""} if "refused" in entry else {"type": "str"}
            for key, entry in tables("extra").items()
            if key.isidentifier() and isinstance(entry, dict)
        }
        reads = found["look_reads"]
        yield from alone(("look_reads",), look_reads=reads, options=options, extra=own)
    token: dict[str, Any] = {"token_env": {}} if "token_env" in tables("table") else {}
    if "token_origin" in found:
        origin = found["token_origin"]
        yield from alone(("token_origin",), token_origin=origin, table=token, **lists)
    elif token:
        yield from alone(("table", "token_env"), table=token, **lists)

    packages = found.get("packages", [])
    if not isinstance(packages, list):
        yield from alone(("packages",), packages=packages)
    else:
        for number, entry in enumerate(packages):
            module = str(entry.get("module")) if isinstance(entry, dict) else ""
            right = {"module": "_" + re.sub(r"\W", "_", module)}
            yield from _each(
                ("packages", number), entry, lambda e: ask({**base, "packages": [e]}), right
            )

    named: set[str] = set()
    for model, entry in tables("models").items():
        names = entry.get("files") if isinstance(entry, dict) else None
        wanted = [n for n in names if isinstance(n, str)] if isinstance(names, list) else []
        named.update(wanted)
        # The files it lists that are there, each made right.
        files = {
            file: {**_A_FILE, "sha256": f"{number:064x}"}
            for number, file in enumerate(tables("files"))
            if file in wanted
        } or {"f": _A_FILE}
        ask_model = one("models", model, files=files)
        yield from _each(("models", model), entry, ask_model, {"files": list(files)})
    for file, entry in tables("files").items():
        models = {"m": {"files": [file]}} if file in named else {}
        yield from _each(("files", file), entry, one("files", file, models=models), _A_FILE)


def _each(
    path: _Path,
    entry: Any,
    ask: Callable[[Any], str | None],
    right: Mapping[str, Any] = MappingProxyType({}),
) -> Iterator[tuple[_Path, str]]:
    """The mistakes of one entry: the key a mistake is in is made right, or
    left out where ``right`` has no value for it, and the rest asked about
    again."""
    while (fault := ask(entry)) is not None:
        if not isinstance(entry, dict):
            yield path, fault
            return
        # The key the fault names first, whose change changes the answer.
        mended: dict[str, dict[str, Any]] = {}
        for key in sorted({*map(str, entry), *right}, key=lambda key: _place(key, fault)):
            others = {k: v for k, v in entry.items() if k != key}
            mended[key] = {**others, key: right[key]} if key in right else others
        wrong = next(
            (k for k, rest in mended.items() if _place(k, fault) >= 0 and ask(rest) != fault), None
        )
        yield (path if wrong is None else (*path, wrong)), fault
        if wrong is None or wrong == "type":
            # With no type, nothing else of an option can be judged.
            return
        entry = mended[wrong]


def _place(key: str, fault: str) -> int:
    """Where a fault names ``key``, after the table it is about; -1: nowhere."""
    at = re.search(rf"(?<!\w){re.escape(key)}(?!\w)", fault.split("]", 1)[-1])
    return at.start() if at else -1


def _as_toml(found: dict[str, Any]) -> str:
    """A document as TOML, each top key on a line of its own."""
    return "".join(f"{json.dumps(key)} = {_value(value)}\n" for key, value in found.items())


def _value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, str):
        # JSON's escapes are TOML's, but for the one letter JSON leaves.
        return json.dumps(value).replace("\x7f", "\\u007f")
    if isinstance(value, dict):
        return "{" + ", ".join(f"{_value(str(k))} = {_value(v)}" for k, v in value.items()) + "}"
    if isinstance(value, list):
        return "[" + ", ".join(map(_value, value)) + "]"
    if isinstance(value, (int, float)):
        return repr(value)
    return str(value.isoformat())  # a date or a time


def _lines(text: str) -> dict[_Path, int]:
    """The line of each key of a TOML text that reads, by its path; an entry
    of ``[[packages]]`` by its number."""
    at: dict[_Path, int] = {}
    rows = text.split("\n")
    table: _Path = ()
    seen: dict[_Path, int] = {}
    number = 0
    while number < len(rows):
        row, end = rows[number].strip(), number + 1
        if not row or row.startswith("#"):
            number = end
            continue
        if row.startswith("["):
            table = _header(connectors.toml_read(row))
            if row.startswith("[["):
                seen[table] = seen.get(table, -1) + 1
                table = (*table, seen[table])
            at.setdefault(table, end)
            number = end
            continue
        # A value may go on for lines: as many as make it whole.
        while True:
            try:
                keys = connectors.toml_read("\n".join(rows[number:end]))
                break
            except ValueError:
                end += 1
                if end > len(rows):
                    return at
        for path in _keys(keys):
            at.setdefault((*table, *path), number + 1)
        number = end
    return at


def _header(found: Any) -> _Path:
    path: list[Any] = []
    while isinstance(found, dict) and found:
        key, found = next(iter(found.items()))
        path.append(key)
    return tuple(path)


def _keys(found: dict[str, Any]) -> Iterator[_Path]:
    for key, value in found.items():
        yield (key,)
        if isinstance(value, dict):
            for path in _keys(value):
                yield (key, *path)
