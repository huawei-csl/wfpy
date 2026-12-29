"""``wfpy engines list`` and ``wfpy engines new``: the engines a project can
use, and a first engine to change (docs/engines.md).

Both read; the one thing written is the new engine's own folder. The tables a
person needs are printed for them to paste, and never written into a settings
file. ``wfpy engines check`` is ``_engine_check``."""

from __future__ import annotations

import dataclasses
import json
import os
import shlex
from pathlib import Path
from typing import Any

from wfpy import _engines, connectors
from wfpy._engines import CODE_FILE, DATA_FILE, Engine, EngineRefused

#: What `new` starts a person with: ``<kind>.toml`` and ``<kind>.py``.
TEMPLATES = Path(__file__).resolve().parent / "engine_templates"
#: The file of a new engine's folder that runs an agent on it.
TRIAL = "try_it.py"
MAKES = {"image": "pictures", "video": "video", "audio": "sound"}
INPUTS = {
    "text": "a text",
    "reference": "a picture",
    "mask": "a mask",
    "video": "a video",
    "sound": "a sound",
}


def listed(items: list[str], last: str = "and") -> str:
    """``a, b and c``."""
    if len(items) < 2:
        return "".join(items)
    return f"{', '.join(items[:-1])} {last} {items[-1]}"


# ── wfpy engines list ─────────────────────────────────────────────────────


@dataclasses.dataclass(frozen=True)
class Found:
    """An engine a project can name: read, or with what is wrong with it."""

    name: str
    folder: str
    #: ``project``, ``user``, ``installed`` or ``wfpy``.
    source: str
    #: The file of its table, or its package and version.
    where: str
    engine: Engine | None = None
    fault: EngineRefused | None = None
    #: The package whose engine of this name the project's own replaces.
    replaces: str = ""


def _read(
    name: str, folder: str, source: str, where: str, replaces: str = "", engine: Any = None
) -> Found:
    try:
        read = engine() if engine is not None else _engines.read(name, folder, source, where)
    except EngineRefused as exc:
        return Found(name, folder, source, where, None, exc, replaces)
    return Found(name, folder or read.folder, source, where, read, None, replaces)


def engines(workspace: str) -> list[Found]:
    """Every engine a run from ``workspace`` can name: the tables' first,
    then the installed packages', then wfpy's own; none of their code is
    run."""
    shipped = _engines._shipped()
    tables = connectors.load_engines(workspace)
    found: list[Found] = []
    for name, table in sorted(tables.items()):
        source = "project" if table.source == "workspace" else "user"
        packages = [f"{s.package} {s.version}".strip() for s in shipped.get(name, [])]
        replaces = listed(packages) or ("wfpy" if name == _engines.DEFAULT else "")
        found.append(_read(name, table.path, source, table.origin, replaces))
    for name, package in sorted(shipped.items()):
        if name not in tables and name not in (*_engines.RESERVED, _engines.DEFAULT):
            where = f"{package[0].package} {package[0].version}".strip()
            found.append(
                _read(
                    name,
                    package[0].folder or "",
                    "installed",
                    where,
                    engine=lambda name=name, package=package: _engines._installed(name, package),
                )
            )
    if _engines.DEFAULT not in tables:
        # The driver inside wfpy, which has no folder yet: its kinds alone.
        found.append(Found(_engines.DEFAULT, "", "wfpy", "wfpy's own"))
    return [*found, _read("fake", "", "wfpy", "wfpy's own", engine=_engines.fake)]


def described(engine: Engine) -> dict[str, Any]:
    """The engine as an editor reads it, each option in the form of the
    feature ``agentTransports``."""
    data = engine.data
    own = data["extra"]
    return {
        "kinds": {kind: dict(makes) for kind, makes in data["makes"].items()},
        "options": {name: dict(rule) for name, rule in data["options"].items()},
        "extra": {k: dict(rule) for k, rule in own.items() if k != "*" and "refused" not in rule},
        "refusedExtra": {k: rule["refused"] for k, rule in own.items() if "refused" in rule},
        "otherExtra": "*" in own,
        "table": {name: dict(rule) for name, rule in data["table"].items()},
    }


def as_json(found: list[Found]) -> dict[str, Any]:
    """``wfpy engines list --json``: ``engines``, an object by name."""
    said: dict[str, Any] = {}
    for one in found:
        entry: dict[str, Any] = {"source": one.source, "where": one.where, "folder": one.folder}
        if one.engine is not None:
            data = one.engine.data
            entry.update(version=data["version"], about=data["about"], **described(one.engine))
        if one.replaces:
            entry["replaces"] = one.replaces
        if one.fault is not None:
            fault = one.fault
            entry["refused"] = {
                "reason": fault.reason,
                "fix": fault.fix,
                "command": fault.command,
                "detail": fault.detail,
            }
        said[one.name] = entry
    return {"engines": said}


def _place(one: Found, workspace: str) -> str:
    if one.source == "installed":
        return f"installed: {one.where}"
    if one.source == "wfpy":
        return "wfpy's own"
    root = connectors.workspace_root(workspace)
    folder = Path(one.folder)
    if one.source == "project":
        if root is not None and folder.is_relative_to(root):
            return f"this project: {folder.relative_to(root)}"
        return f"this project: {_engines._shown(folder)}"
    return f"your own settings: {_engines._shown(folder)}"


def list_said(found: list[Found], workspace: str) -> list[str]:
    """The table of ``wfpy engines list``, as lines."""
    lines: list[str] = []
    for one in found:
        version = f" {one.engine.data['version']}" if one.engine is not None else ""
        lines.append(f"{one.name}{version}  ({_place(one, workspace)})")
        if one.engine is not None:
            if one.engine.data["about"]:
                lines.append(f"  {one.engine.data['about']}")
            for kind, makes in one.engine.data["makes"].items():
                files = listed(makes["extensions"], "or")
                gives = listed([INPUTS[role] for role in makes["inputs"]], "or")
                needs = listed([INPUTS[role] for role in makes["needs"]])
                must = f"; it needs {needs}" if needs and needs != gives else ""
                lines.append(f"  Makes {MAKES[kind]} ({files}) from {gives}{must}.")
        elif one.fault is None:
            made = listed([MAKES[kind] for kind in MAKES])
            lines.append(f"  Makes {made}. It runs the models of Hugging Face's diffusers.")
        else:
            lines += [f"  It cannot be used. {line}" if n == 0 else f"  {line}"
                      for n, line in enumerate(said_whole(one.fault))]  # fmt: skip
        if one.replaces:
            lines.append(f"  It is used in place of the '{one.name}' engine of {one.replaces}.")
    return lines


def said_whole(refused: EngineRefused) -> list[str]:
    """An engine refused, a line a fact, its first with a capital."""
    lines = str(refused).splitlines()
    return [lines[0][:1].upper() + lines[0][1:], *lines[1:]]


# ── wfpy engines new ──────────────────────────────────────────────────────


class NotMade(ValueError):
    """Why no engine was written, in plain words."""


#: What the trial's agent and workflow are called, by kind.
_TRIAL = {
    "image": ("PictureMaker", "Picture", ".png", "a red kite over the sea"),
    "video": ("VideoMaker", "Video", ".gif", "a red kite over the sea"),
    "audio": ("SoundMaker", "Sound", ".wav", "a small bell rings twice"),
}


def _trial(name: str, kind: str) -> str:
    maker, port, ext, _ = _TRIAL[kind]
    what = {"image": "picture", "video": "video", "audio": "sound"}[kind]
    return f'''"""One {what} of one text, made by the engine beside this file."""

from wfpy import File, Port, agent, connect, workflow


@agent(transport="local", model="{name}")
class {maker}:
    """Its model is the table [models.{name}] of .wfpy/connectors.toml."""

    class Ports:
        Text = Port[str](direction="in")
        {port} = Port[File](direction="out", ext="{ext}")


@workflow(inputs={{"Text": str}}, outputs={{"{port}": File(ext="{ext}")}})
def try_it():
    maker = {maker}()
    connect("Text", maker.Text)
    connect(maker.{port}, "{port}")
'''


def new(name: str, kind: str = "audio", parent: str = "engines") -> list[str]:
    """Write a new engine's folder, ``<parent>/<name>``, and return what to
    say: the tables to paste, and the commands that use and check it."""
    if not _engines._NAME.fullmatch(name):
        raise NotMade(
            f"An engine's name is letters, digits, _ and -, and {name!r} is not. For another "
            f"folder than engines, add --dir FOLDER."
        )
    if name in (*_engines.RESERVED, _engines.DEFAULT):
        raise NotMade(f"'{name}' is the name of an engine wfpy has. Give yours another name.")
    here = Path.cwd()
    root = connectors.workspace_root(here)
    if root is None and connectors._the_users_own(here):
        raise NotMade("Your home folder is no project. Make a folder for one, and go there.")
    root = root or here
    file = root / ".wfpy" / "connectors.toml"
    folder = (here / parent / name).resolve()
    if folder.exists():
        raise NotMade(f"There is already a folder {_near(folder, here)}. Give another name.")
    tables = connectors.load_engines(root)
    if name in tables:
        raise NotMade(
            f"There is already an engine '{name}', of the folder "
            f"{_near(Path(tables[name].path), here)}. Give another name."
        )
    models = connectors.load_models(root)
    folder.mkdir(parents=True)
    for suffix, to in ((".toml", DATA_FILE), (".py", CODE_FILE)):
        (folder / to).write_bytes((TEMPLATES / f"{kind}{suffix}").read_bytes())
    (folder / TRIAL).write_text(_trial(name, kind), encoding="utf-8")
    path = str(folder.relative_to(root)) if folder.is_relative_to(root) else str(folder)
    at = _near(folder, here)
    text = _TRIAL[kind][3]
    model = [f"[models.{name}]", f'engine = "{name}"']
    if name in models:
        model = [f"# [models.{name}] is there already: set its engine = {json.dumps(name)}"]
    is_file = file.is_file()
    return [
        f"Wrote {at}, an engine that makes {MAKES[kind]}. It works as it is.",
        f"  {DATA_FILE:<12} what it makes, and what it takes",
        f"  {CODE_FILE:<12} the code: load the model, and generate with it",
        f"  {TRIAL:<12} a workflow with one agent, to try it",
        "",
        f"1. {'Add this to' if is_file else 'Write this in a new file,'} {_near(file, here)}:",
        "",
        f"[engines.{name}]",
        f"path = {json.dumps(path)}",
        "",
        *model,
        "",
        f"2. Make {_ONE[kind]} with it:",
        "",
        f"  wfpy run {shlex.quote(os.path.join(at, TRIAL))} -i Text={shlex.quote(text)}",
        "",
        "3. Check it, now and after each change you make:",
        "",
        f"  wfpy engines check {name} --real",
        "",
        f"Then open {os.path.join(at, CODE_FILE)}: the places to change are marked CHANGE.",
        "How to write an engine, whole: wfpy skills path wfpy-engine-authoring",
    ]


_ONE = {"image": "a picture", "video": "a video", "audio": "a sound"}


def _near(path: Path, here: Path) -> str:
    """``path`` as a person at ``here`` types it."""
    if path.is_relative_to(here):
        return str(path.relative_to(here))
    return _engines._shown(path)
