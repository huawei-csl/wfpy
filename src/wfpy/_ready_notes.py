"""wfpy's note that a model is on this machine, by its engine's own look.

An engine that looks for its models itself (``look`` in the ``answers`` of its
``engine.toml``) is asked in its host's process, whose library may take seconds
to import. When a look says that a model is here, wfpy notes what it said in a
folder of its own (`notes_folder`), and the next run holds the note to the disk
with the standard library, no host started (docs/proposals/engines.md, "The
note"). Two questions are kept apart:

- **Is the model here?** `read` gives the note where all of this holds: the
  question is the one that was asked (`question`: the engine's folder and the
  times of its files, the model and what it is to make, its table, the host's
  Python, the variables of the engine's ``cache_env``), and each file the look
  named is as it was: its size, times and inode. A look that named no file is not
  noted.
- **Does it suit these agents?** `Noted.new` gives the agents' asks that the
  look has not answered yet. Of an ask the note keeps its inputs and the options
  of the engine's ``look_reads``: a new seed is no new ask.

A refusal is never noted. The note goes where a look, a load or a generation
says that the model is not here. One that cannot be read or written costs one
more look, never an error. The question is kept as a hash: a table and an
environment may hold what is nobody's to read. The standard library only, and
the host file, which is of it alone too.
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import os
import stat
import tempfile
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from wfpy._model_host import MOST_LOOKED_FILES

#: The shape of a note: one of another shape is none.
VERSION = 1
#: The most files wfpy holds a note to, of the engine's folder and of the
#: model. An engine or a model of more has no note, and is looked for each time.
MOST_FILES = MOST_LOOKED_FILES
#: How many seconds pass before a file system that keeps whole seconds alone
#: (FAT: two) gives a file that is changed again another time.
COARSE_S = 2
#: The most asks a note keeps, the last ones.
MOST_ASKS = 200


def notes_folder(environ: Mapping[str, str]) -> str | None:
    """Where wfpy keeps its notes: ``wfpy/ready`` in the person's cache folder.
    None where nobody says which one that is (no ``HOME``, or one that is no
    whole path): then there is no note, rather than one inside a project."""
    cache = environ.get("XDG_CACHE_HOME") or ""
    if not os.path.isabs(cache):
        home = environ.get("HOME") or (os.path.expanduser("~") if os.name == "nt" else "")
        if not os.path.isabs(home):
            return None
        cache = os.path.join(home, ".cache")
    return os.path.join(cache, "wfpy", "ready")


@dataclasses.dataclass(frozen=True)
class Question:
    """What a look is asked, but for the agents, as two hashes. One of an
    engine whose files change is asked again and its note replaced; another
    model, another thing to make of it, another table, Python or cache has a
    note of its own."""

    #: The engine's folder, the model, its table, the host's Python and cache.
    subject: str
    #: The engine's files, each with its size and time; "" where they cannot be
    #: read whole, and then nothing is noted.
    engine: str


def question(
    *,
    engine_folder: str,
    what: str,
    model: Mapping[str, Any],
    table: Mapping[str, Any],
    python: str,
    cache_env: Iterable[str],
    environ: Mapping[str, str],
) -> Question:
    """The question of a look: ``what`` (``model`` or ``lora``), ``model`` (its
    name, what it is to make, its revision or file), its ``table``, asked of the ``python`` of
    a host whose environment is ``environ``. Made before the look, so that an
    engine edited while it looks is asked again."""
    subject = [
        os.path.realpath(engine_folder),
        what,
        dict(model),
        {k: v for k, v in table.items() if k != "token_env"},
        [python, os.path.realpath(python)],
        # A path that is not whole is another place in another folder.
        {
            name: environ[name] and os.path.abspath(environ[name])
            for name in sorted(cache_env)
            if name in environ
        },
    ]
    files = _engine_files(engine_folder)
    return Question(_hash(subject), "" if files is None else _hash(files))


@dataclasses.dataclass(frozen=True)
class Noted:
    """A note that holds: what the look said, and the asks it answered."""

    #: The model's folder, or None where its look named none.
    folder: str | None
    #: A LoRA's file.
    file: str | None
    #: The files the look rested on, and their bytes.
    files: int
    bytes: int
    asks: tuple[str, ...]

    def inputs(self) -> list[list[str]]:
        """What was given in the asks it answered, each once."""
        given = []
        for ask in self.asks:
            try:
                inputs = json.loads(ask)[0]
            except (TypeError, ValueError, LookupError, RecursionError):
                continue  # no ask of wfpy's
            if isinstance(inputs, list) and inputs not in given:
                given.append(inputs)
        return given

    def new(self, asks: Sequence[Mapping[str, Any]], look_reads: Iterable[str]) -> list[Any]:
        """Those of ``asks`` the look has not answered: its engine is to be
        asked them, of the noted folder."""
        reads = list(look_reads)
        return [ask for ask in asks if _ask(ask, reads) not in self.asks]


def read(asked: Question, environ: Mapping[str, str]) -> Noted | None:
    """The note of ``asked``, held to the disk; None where there is none, or
    where something it rests on changed."""
    note = _note(asked, environ)
    if note is None:
        return None
    size = 0
    for path, *facts in note["files"]:
        if _facts(path) != facts:
            return None
        size += facts[0]
    folder = note["folder"]
    if folder is not None and not os.path.isdir(folder):
        return None
    return Noted(folder, note["file"], len(note["files"]), size, tuple(note["asks"]))


def write(
    asked: Question,
    answer: Mapping[str, Any],
    asks: Sequence[Mapping[str, Any]],
    look_reads: Iterable[str],
    environ: Mapping[str, str],
    since: float,
) -> bool:
    """Note a look that said a model is here: ``answer`` (its ``folder``, its
    ``file``, and ``files``, every path it rests on) and those of the ``asks``
    it refused nothing of. ``since`` is the time the look began: where a file
    changed after it, what the look read is not what is there now. An answer
    that names no file rests on nothing wfpy can hold it to, and is not noted.
    A note that holds is added to: it then rests on the files of both looks, and
    has the asks of both. Whether there is such a note now."""
    paths = [os.fspath(path) for path in answer.get("files") or []]
    folder, file = answer.get("folder"), answer.get("file")
    where = _path(asked, environ)
    if where is None or not asked.engine or not paths or len(paths) > MOST_FILES:
        return False
    there = _note(asked, environ)
    before = there if there is not None and read(asked, environ) is not None else None
    if before is not None and (before["folder"], before["file"]) == (folder, file):
        its = [entry[0] for entry in before["files"]]
        if len({*its, *paths}) <= MOST_FILES:
            paths = its + paths
        else:
            before = None
    else:
        before = None
    files = []
    for path in dict.fromkeys(paths):
        facts = _facts(path, since)
        if facts is None:
            return False
        files.append([path, *facts])
    reads = list(look_reads)
    answered = [said for ask in asks if (said := _ask(ask, reads)) is not None]
    note = {
        "v": VERSION,
        "engine": asked.engine,
        "folder": None if folder is None else os.fspath(folder),
        "file": None if file is None else os.fspath(file),
        "files": files,
    }
    if before is not None:
        answered = [*before["asks"], *answered]
    note["asks"] = list(dict.fromkeys(answered))[-MOST_ASKS:]
    # An ask that was refused is not noted, and is asked again at each check: a
    # busy disk held the command for seconds in the rename of the same note.
    return True if note == there else _written(where, note)


def drop(asked: Question, environ: Mapping[str, str]) -> None:
    """Remove the note of ``asked``: the model was found not to be here."""
    where = _path(asked, environ)
    if where is not None:
        try:
            os.remove(where)
        except OSError:
            pass


# ── The file ──────────────────────────────────────────────────────────────


def _path(asked: Question, environ: Mapping[str, str]) -> str | None:
    folder = notes_folder(environ)
    return None if folder is None else os.path.join(folder, f"{asked.subject[:32]}.json")


def _note(asked: Question, environ: Mapping[str, str]) -> dict[str, Any] | None:
    """The note as it was written, of this engine as it is now; None for one
    that does not read as one."""
    where = _path(asked, environ)
    # A regular file alone: opening a named pipe waits for whoever writes in it.
    if where is None or not asked.engine or not os.path.isfile(where):
        return None
    try:
        with open(where, encoding="utf-8") as fp:
            note = json.load(fp)
    except (OSError, ValueError, RecursionError):
        return None
    if not isinstance(note, dict) or note.get("v") != VERSION:
        return None
    if note.get("engine") != asked.engine:
        return None
    files, asks = note.get("files"), note.get("asks")
    if not isinstance(files, list) or not files or not isinstance(asks, list):
        return None
    if not all(isinstance(note.get(key), (str, type(None))) for key in ("folder", "file")):
        return None
    for entry in files:
        if not isinstance(entry, list) or len(entry) != 5 or not isinstance(entry[0], str):
            return None
        if type(entry[1]) is not int:
            return None
    note.setdefault("folder", None)
    note.setdefault("file", None)
    return note


def _written(path: str, note: dict[str, Any]) -> bool:
    """Written beside and renamed, so that a reader has a whole note or none."""
    part = ""
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fd, part = tempfile.mkstemp(dir=os.path.dirname(path), prefix=".", suffix=".part")
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            json.dump(note, fp)
        os.replace(part, path)
        part = ""
    except (OSError, ValueError):
        return False
    finally:
        if part:
            try:
                os.remove(part)
            except OSError:
                pass
    return True


# ── What it holds ─────────────────────────────────────────────────────────


def _facts(path: str, since: float | None = None) -> list[Any] | None:
    """What a file is known by: its size, times and inode, as those of the
    files an engine lists (`_listed_files`), behind any link. The number of its
    disk is left out, since it changes at each mount. None where it is no file,
    or changed at ``since`` or later, or so little before it that a change after
    it could have the same time: that file could not be told from this one."""
    try:
        if not os.path.isabs(path):
            return None
        at = os.stat(path)
        if not stat.S_ISREG(at.st_mode):
            return None
        if since is not None:
            changed = max(at.st_ctime_ns, os.lstat(path).st_ctime_ns)
            whole = changed % 1_000_000_000 == 0
            if changed / 1e9 + (COARSE_S if whole else 0) >= since:
                return None
    except (OSError, ValueError):
        return None
    return [at.st_size, at.st_mtime_ns, at.st_ctime_ns, at.st_ino]


def _engine_files(folder: str) -> list[Any] | None:
    """Each file of an engine's folder with its size and time, but for what
    Python compiled of it; None where it cannot be read whole."""
    found: list[Any] = []
    seen: set[tuple[int, int]] = set()

    def failed(exc: OSError) -> None:
        raise exc

    try:
        for root, folders, names in os.walk(folder, onerror=failed, followlinks=True):
            at = os.stat(root)
            if (at.st_dev, at.st_ino) in seen:  # a link back into the folder
                folders[:] = []
                continue
            seen.add((at.st_dev, at.st_ino))
            folders[:] = sorted(name for name in folders if name != "__pycache__")
            for name in sorted(names):
                path = os.path.join(root, name)
                is_link = os.path.islink(path)
                if is_link and not os.path.exists(path):
                    found.append([os.path.relpath(path, folder), os.readlink(path)])
                    continue
                its = os.stat(path)
                found.append([os.path.relpath(path, folder), its.st_size, its.st_mtime_ns])
            if len(found) > MOST_FILES:
                return None
    except OSError:
        return None
    return found or None


def _ask(ask: Mapping[str, Any], look_reads: list[str]) -> str | None:
    """An agent's ask as the note keeps it; None for one that is no JSON,
    which is asked each time."""
    options = ask.get("options") or {}
    return _text(
        [
            sorted(ask.get("inputs") or []),
            {key: options[key] for key in look_reads if key in options},
        ]
    )


def _text(value: Any) -> str | None:
    try:
        return json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError, RecursionError):
        return None


def _hash(value: Any) -> str:
    said = _text(value)
    return hashlib.sha256((repr(value) if said is None else said).encode()).hexdigest()
