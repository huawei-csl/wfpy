"""The files an engine lists in its ``engine.toml``: kept, looked for and
fetched by wfpy (docs/proposals/engines.md, "Listed files").

    <cache>/files/<sha256>                               the bytes, once for every model
    <cache>/files/<sha256>.<8 hex>.checked               what reading them for their hash found
    <cache>/files/<sha256>.wfpy-partial                  a download that did not finish
    <cache>/files/<sha256>.lock                          while a process fetches it
    <cache>/files/<sha256>.<hex>.incomplete              the same, on a disk without locks
    <cache>/<engine>/<model>-<8 hex of the list>/<name>  a link to them, by the list's names

and for a cache that cannot be written, in the person's own cache folder::

    ~/.cache/wfpy/stores/<its name>-<8 hex of its path>/files/<sha256>.<8 hex>.checked
    ~/.cache/wfpy/stores/<its name>-<8 hex of its path>/files/<sha256>.<8 hex>.lock
    ~/.cache/wfpy/stores/<its name>-<8 hex of its path>/<engine>/<model>-<8 hex>/<name>

and where that folder takes no links either, in one of the model's host::

    <temporary folder>/wfpy-links-<16 hex>/<engine>/<model>-<8 hex>/<name>

Of these a kill of a download keeps ``*.wfpy-partial``, which the next one goes
on from, and may remove ``*.incomplete``, which none does.

Standard library only, Python 3.10 syntax, nothing of wfpy: it runs in two
places, and each loads it its own way.

- wfpy's interpreter imports it (``from wfpy import _listed_files``) to say
  from the disk alone what is here and what is left (`Listed.look`), and to
  remove what stopped downloads kept (`Listed.discard`). No host is started.
  It hashes nothing: that is a long read, for the download process.
- A process of the model host runs on the host's Python under ``-I``, where
  ``wfpy`` cannot be imported. It loads this file by its path, beside its own::

      where = os.path.join(os.path.dirname(os.path.abspath(__file__)), "_listed_files.py")
      spec = importlib.util.spec_from_file_location("wfpy_listed_files", where)
      listed_files = importlib.util.module_from_spec(spec)
      spec.loader.exec_module(listed_files)

  The download process calls `Listed.check` and `Listed.fetch`; a model's
  process calls `Listed.make_folder` before a load.

Both read the cache's place (`cache_root`) of the host's environment, which
wfpy makes, and the host gives it to its download process with the list: all
mean one folder. So they do of the person's own (`own_root`).

**A file is held to its hash before it is used**, whoever put it there. What
a read of it found is kept beside it (``.checked``: the hash, with the file's
size, times and inode), so it is read once. A fetch keeps the same of a file it
has checked as it arrived. A file with no such note was placed by hand, or
changed since: `look` says so (``unchecked``) and never that it is here, and
`make_folder` takes none. Of the times, that of the last change (``changedNs``)
is the system's on a disk that keeps one: a file written over in place, at its
size and with its old time, is read again there. So is one whose rights changed.
An image of a disk may keep none (squashfs gives the last write's again): of two
images built with fixed times, one in the place of the other, the notes of the
first are taken for the files of the second where their size and inode are the
same. The files are read again once those notes are removed, and `look` names the
note that says a file is ``wrong``.
A note's name says which file it is of (`_identity`), so that the notes of two
files at one path, those of two machines with one home, are side by side. The
disk's own number is not part of it: a disk mounted again, and one disk on two
machines, may have another, and the note of a pull would then be good for the
machine that made it alone.

**A cache that cannot be written** (a team's, on a disk mounted read-only) is
read as it is. What a read found is then kept in the person's own cache folder,
in one folder for each cache, and held to the file as a note beside it is. So
is a model's folder of links that the cache has not. No file is copied there.
A fetch is refused before it asks for a byte. The lock of a check is there too:
of the runs that start together one reads a file, and the others find its note.
Where that folder cannot be written either, what was found goes in the dict that
the process gave (``unwritten`` of `Listed`: this module keeps nothing), which it
hands to the others of its run; the next run reads the file again. The links are
in the first of these places that takes them, whatever the error of the one
before: the cache, the person's own folder, a temporary folder of the model's
host (`LINKS_ENV`). Where none does no run can load the model, which `no_place`
says before one starts.

**The token** is for one origin (scheme, host, port), named with it. It goes to
a listed address of that origin and to no other: a list may name several
servers, and each other one is asked without it. A redirect to another origin
drops it for the rest of that request, a redirect back included. Python's own
redirect handler would carry it along, so the redirects are followed here
(`_Net.ask`).

**Proxies.** ``https`` goes through the proxy the environment names
(``https_proxy``, ``all_proxy``, ``no_proxy``; on macOS and Windows the
system's settings where the environment has none), as the Hugging Face hub's
library does: behind a proxy, a download that ignored it would reach nothing.
It is a tunnel (``CONNECT``): the proxy learns the host's name, never the
token or a byte of the file. ``http`` is taken for this machine alone, and
never goes through a proxy.

**What the system may hold.** The lookup of a server's name and an ``fsync``
last as long as the system likes, and nobody can end one. Each is made on a
thread of its own (`_Aside`), and the wait for it looks at the cancel. The
lookup has a bound (``connect_s``). An ``fsync`` has none, only a small share of
the file each (`_SYNC`), and the progress says so meanwhile (``saving``).
"""

from __future__ import annotations

import base64
import contextlib
import copy
import errno
import hashlib
import http.client
import io
import ipaddress
import itertools
import json
import os
import re
import shutil
import socket
import ssl
import stat
import string
import sys
import threading
import time
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator, Mapping
from typing import Any, NamedTuple

#: The variable that names the cache, in the host's environment.
CACHE_ENV = "WFPY_MODEL_CACHE"
#: The suffix of a download that did not finish, beside the name it will have.
PARTIAL_SUFFIX = ".wfpy-partial"
#: The variable of a host's environment with the folders its processes may
#: make for links that no other place takes, the first that can be made
#: (`temporary_folders`). wfpy names them, so that it can remove that of a host
#: it killed; a host removes its own as it ends.
LINKS_ENV = "WFPY_MODEL_HOST_LINKS"
#: The suffix of what a read of a file for its hash found (`_Seen`).
CHECKED_SUFFIX = ".checked"
#: The most read of such a note: one that is longer is none of ours.
_NOTE = 1024
#: The most notes kept of one file: of so many machines with one home, or of
#: the file as it was before each of its last changes.
_NOTES = 8
#: In a model's folder, the names of the files that are copies (`_link`).
_COPIES = ".wfpy-copies"
#: The suffix of one that no other fetch goes on from: a disk without locks
#: cannot say whether another process writes it.
OWN_SUFFIX = ".incomplete"
#: How long the lookup of a server's name may take, and then one address of it
#: to answer the connection (and then its TLS handshake).
CONNECT_S = 10.0
#: How long a server may take for the whole head of its answer, and then
#: between two pieces of the file.
READ_S = 30.0
#: How long a fetch waits for another process that fetches the same file,
#: counted from the last sign of it: its partial file grew, or it said it is
#: reading the file for its hash (`_Lock.beat`). Never the whole of its
#: download, which has no length to bound.
WAIT_S = 60.0

#: How often a wait looks at the cancel.
_POLL_S = 0.2
#: How often a fetch says how far it is, at most.
_SAY_S = 0.5
#: The most read at once, of the network and of the disk.
_BLOCK = 1024 * 1024
#: The most written before the disk is waited for. Without it a slow disk would
#: have all of a large file left to write at its end, with no figure moving:
#: this much takes 13 s at 5 MB/s, and wfpy ends a download that says nothing
#: new for ``download_stall_s`` (300 s). It bounds the end of a stopped
#: download too: a process that waits for its disk stays, killed, until the
#: disk has answered (512 MB took 44 s on a busy one, 64 MB 10 to 19 s).
_SYNC = 64 * 1024 * 1024
#: The pauses before a file is asked again after a connection that failed. A
#: byte more than ever before begins them anew: a download is bounded by its
#: progress, not by its length.
_PAUSES = (0.5, 1.0, 2.0, 4.0)
#: The most redirects followed for one request.
_REDIRECTS = 10
#: A partial file of a disk without locks that nobody has written for this
#: long belongs to a process that is gone (`Listed.discard`).
_STALE_S = 600.0
#: The folder of the bytes, in the cache.
_FILES = "files"
#: In wfpy's folder of the person (`own_root`): a folder for each cache that
#: cannot be written.
_STORES = "stores"

#: Why a model whose files are all here cannot be loaded, and what to do.
NO_PLACE = (
    "wfpy loads a model from a folder of links to its files, and it has no place to make that "
    "folder."
)
NO_PLACE_FIX = "Set TMPDIR to a folder you can write in, then try again."

Progress = Callable[[dict[str, Any]], None]


class Refused(Exception):
    """What could not be done, in words for a person. ``code`` is one of the
    host's ``ERROR_CODES``, so that the host says it as it is. ``facts`` are
    what an editor reads beside the words: of a file a server did not give,
    its name (``file``) and the address the engine lists (``address``); of what
    a person can mend, the words themselves in their parts (`_refused`)."""

    def __init__(self, code: str, message: str, **facts: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.facts = facts


def _refused(code: str, reason: str, fix: str, detail: str = "") -> Refused:
    """One whose words are what is wrong, what to do and the technical facts:
    said one after the other, and each in its field."""
    parts = {"reason": reason, "fix": fix, **({"detail": detail} if detail else {})}
    return Refused(
        code, f"{reason} {fix}" + (f" Detail: {detail}." if detail else ""), **parts
    )


class Cancelled(Exception):
    """The caller's ``cancelled`` said so. What arrived is kept."""


class _Dropped(Exception):
    """The server or the way to it failed: the file may be asked again."""


class _Another(Exception):
    """The server sent another thing than the listed file, which cost nothing
    of what is kept. ``refused`` says it, should it send that again."""

    def __init__(self, refused: Refused) -> None:
        super().__init__(refused.message)
        self.refused = refused


class _NoRange(Exception):
    """The server does not give a part of the file: from its start, then."""


class _File(NamedTuple):
    name: str
    url: str
    size: int
    sha: str


class _Seen(NamedTuple):
    """A file as the disk has it: another one, or the same changed since,
    differs in one of these."""

    size: int
    mtime: int
    changed: int
    inode: int


# ── The list ──────────────────────────────────────────────────────────────


def cache_root(environ: Mapping[str, str]) -> str:
    """The cache a host of ``environ`` keeps listed files in: its
    ``WFPY_MODEL_CACHE``, or ``~/.cache/wfpy/models``."""
    path = environ.get(CACHE_ENV) or os.path.join("~", ".cache", "wfpy", "models")
    if path == "~" or path[:2] in ("~/", "~" + os.sep):
        path = (environ.get("HOME") or os.path.expanduser("~")) + path[1:]
    return os.path.abspath(path)


def own_root(environ: Mapping[str, str]) -> str:
    """wfpy's folder in the cache folder of the person who runs a host of
    ``environ``: under ``XDG_CACHE_HOME`` where that is an absolute path, as the
    XDG specification says, else under ``~/.cache``."""
    base = environ.get("XDG_CACHE_HOME") or ""
    if not os.path.isabs(base):
        base = os.path.join(environ.get("HOME") or os.path.expanduser("~"), ".cache")
    # Never below the folder wfpy runs in, where nobody says which home it is.
    return os.path.join(os.path.abspath(os.sep), base, "wfpy")


def temporary_folders(environ: Mapping[str, str], name: str) -> list[str]:
    """Where a host of ``environ`` may make a temporary folder ``name``, in
    the order of Python's ``tempfile``: in ``TMPDIR``, ``TEMP`` or ``TMP``, then
    in the system's own. Not in the folder wfpy runs in, its last."""
    roots = [environ.get(variable) or "" for variable in ("TMPDIR", "TEMP", "TMP")]
    if os.name == "posix":
        roots += ["/tmp", "/var/tmp", "/usr/tmp"]
    # One with the separator in its name cannot be said in `LINKS_ENV`.
    return [
        os.path.join(root, name)
        for root in dict.fromkeys(roots)
        if os.path.isabs(root) and os.pathsep not in root and os.path.isdir(root)
    ]


def check_files(files: Mapping[str, Any]) -> list[_File]:
    """The list as read: each file's name, address, size and SHA-256. A list
    that cannot be used is `Refused`, naming the file and the key."""
    if not isinstance(files, Mapping) or not files:
        raise Refused("failed", "The model lists no files.")
    read: list[_File] = []
    for name, entry in files.items():
        said = f"The file {_shown(repr(name))} of the engine's list"
        why = _name_fault(name)
        if why:
            raise Refused("failed", f"{said} cannot be used: {why}.")
        if not isinstance(entry, Mapping):
            raise Refused("failed", f"{said} has no url, bytes and sha256.")
        size, sha, url = entry.get("bytes"), entry.get("sha256"), entry.get("url")
        if not isinstance(size, int) or isinstance(size, bool) or size <= 0:
            raise Refused("failed", f"{said}: bytes must be a whole number above 0.")
        if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
            raise Refused("failed", f"{said}: sha256 must be 64 hexadecimal digits.")
        if not isinstance(url, str):
            raise Refused("failed", f"{said}: url must be a text.")
        _address(url, f"{said}: its url")
        read.append(_File(name, url, size, sha.lower()))
    _check_together(read)
    return read


def _name_fault(name: Any) -> str:
    """Why ``name`` is no name of a file inside the model's folder, or "".
    One rule for every system, so that a list good on one is good on all:
    Windows takes ``\\`` for a separator and ``:`` for a drive or a stream,
    and drops the dots and spaces a part ends in (``.. `` is ``..`` there)."""
    if not isinstance(name, str) or not name:
        return "a name must be a text"
    if not name.isprintable():
        return "its name has a character that does not print"
    if name.startswith("/"):
        return "its name must not begin with /"
    if "\\" in name or ":" in name:
        return "its name must not have \\ or :"
    for part in name.split("/"):
        if not part:
            return "its name has an empty part between two /"
        if part in (".", ".."):
            return f"its name must not have {part} as a part"
        if part[-1] in ". ":
            return "no part of its name may end in a dot or a space"
    return ""


def _check_together(files: list[_File]) -> None:
    """Names that cannot be in one folder, and one hash given two sizes."""
    names: dict[str, str] = {}
    sizes: dict[str, _File] = {}
    for file in files:
        # macOS and Windows take two names that differ in capitals for one.
        other = names.setdefault(file.name.casefold(), file.name)
        if other != file.name:
            raise Refused(
                "failed", f"The files {other!r} and {file.name!r} differ only in capital letters."
            )
        same = sizes.setdefault(file.sha, file)
        if same.size != file.size:
            raise Refused(
                "failed",
                f"The files {same.name!r} and {file.name!r} have one sha256 and two sizes.",
            )
    for file in files:
        parts = file.name.casefold().split("/")
        for end in range(1, len(parts)):
            other = names.get("/".join(parts[:end]), "")
            if other:
                raise Refused("failed", f"{other!r} is a file, and {file.name!r} is inside it.")


def _folder_name(text: str, other: str) -> str:
    """``text`` as one plain folder name. Two texts may give one name: the
    hash of the list after it says which files are inside."""
    return re.sub(r"[^A-Za-z0-9._-]+", "-", text)[:80].strip(".-") or other


# ── A model's files on the disk ───────────────────────────────────────────


class Listed:
    """The files one model lists, in one cache.

    ``files`` is the list as ``engine.toml`` has it: a dict of name to
    ``url``, ``bytes`` and ``sha256``. A list that cannot be used is
    `Refused` here, before anything is read or written. ``environ`` is the
    host's environment, of which `own_root` is read: this process's, in a
    process of the host.
    """

    def __init__(
        self,
        engine: str,
        model: str,
        files: Mapping[str, Any],
        cache: str,
        environ: Mapping[str, str] = os.environ,
        unwritten: dict[str, Any] | None = None,
    ) -> None:
        self._listed = check_files(files)
        #: The notes that no folder took, by the path of their file: the
        #: caller's dict, with what other processes of its run found too. Each
        #: is held to the file as the disk has it, as a note there is.
        self._unwritten = {} if unwritten is None else unwritten
        #: Each content once, whatever the names it has.
        once: dict[str, _File] = {}
        for file in self._listed:
            once.setdefault(file.sha, file)
        self._once = list(once.values())
        # Of the names and the hashes, which say what the folder holds. An
        # address that moved gives the same folder.
        key = json.dumps(sorted([file.name, file.sha] for file in self._listed))
        of_list = hashlib.sha256(key.encode("utf-8")).hexdigest()[:8]
        home = _folder_name(engine, "engine")
        if home.casefold() == _FILES:
            home = f"engine-{home}"  # the cache has a folder of that name
        self.cache = os.path.abspath(cache)
        self.folder = os.path.join(self.cache, home, f"{_folder_name(model, 'model')}-{of_list}")
        self._files = os.path.join(self.cache, _FILES)
        #: The person's own folder for this cache, laid out as the cache is,
        #: with the notes and the links alone. One for each cache: the links
        #: are to the files there, and the notes of them.
        of_cache = hashlib.sha256(os.fsencode(self.cache)).hexdigest()[:8]
        name = f"{_folder_name(os.path.basename(self.cache), 'cache')}-{of_cache}"
        self._own = os.path.join(own_root(environ), _STORES, name)
        self._environ = environ
        #: Whether its folder is not in the cache (`_apart`), and the temporary
        #: folder it is in then, if it is.
        self._is_apart, self._temporary = False, ""

    def _apart(self, root: str, *, temporary: bool = False) -> Listed:
        """The same files with their folder in ``root``, for a cache that takes
        none."""
        apart = copy.copy(self)
        apart.folder = os.path.join(root, os.path.relpath(self.folder, self.cache))
        apart._is_apart, apart._temporary = True, root if temporary else ""
        return apart

    def _places(self, temporary: list[str]) -> list[Listed]:
        """Where its folder may be, in the order they are taken: in the cache,
        in the person's own folder for it, and in one of ``temporary``."""
        return [
            self,
            self._apart(self._own),
            *(self._apart(root, temporary=True) for root in temporary),
        ]

    def _whole(self, file: _File) -> str:
        return os.path.join(self._files, file.sha)

    def _partial(self, file: _File) -> str:
        return self._whole(file) + PARTIAL_SUFFIX

    def _lock(self, file: _File) -> _Lock:
        return _Lock(self._whole(file) + ".lock")

    def _own_lock(self, file: _File) -> _Lock:
        """The lock of a check whose note goes to the person's own folder: of
        this file alone, so that two machines with one home, each with its own
        file at this path, do not wait for one another."""
        folder = os.path.join(self._own, _FILES)
        with contextlib.suppress(OSError):
            os.makedirs(folder, exist_ok=True)
        seen = _seen(self._whole(file))
        return _Lock(os.path.join(folder, f"{file.sha}.{_identity(seen)}.lock"))

    # What is known of a file: ``here`` (held to its hash), ``unchecked`` (of
    # the right size, never read or changed since), ``wrong`` (other bytes)
    # or ``""`` (none, or none that this person may read).

    def _state(self, file: _File) -> str:
        return self._judged(file)[0]

    def _judged(self, file: _File) -> tuple[str, str]:
        """Its state, and the path of the note that says it, or ""."""
        whole = self._whole(file)
        seen = _seen(whole)
        if seen is None or not os.access(whole, os.R_OK):
            return "", ""
        if seen.size != file.size:
            return "wrong", ""
        notes = [(_written(path), path) for path in self._notes(file, seen)]
        for note, path in (*notes, (self._unwritten.get(whole), "")):
            noted = _read_note(note)
            if noted is not None and noted[0] == seen:
                return "here" if noted[1] == file.sha else "wrong", path
        return "unchecked", ""

    def _is_here(self, file: _File) -> bool:
        return self._state(file) == "here"

    def _notes(self, file: _File, seen: _Seen) -> list[str]:
        """Where a note of the file ``seen`` may be: beside it, or in the
        person's own folder for this cache."""
        name = f"{file.sha}.{_identity(seen)}{CHECKED_SUFFIX}"
        return [os.path.join(folder, name) for folder in self._note_folders()]

    def _note_folders(self) -> tuple[str, str]:
        return self._files, os.path.join(self._own, _FILES)

    def _note(self, file: _File, seen: _Seen, sha: str) -> None:
        """Keep what a read of the file found: in the first place that takes it
        (`_notes`), or else in ``unwritten``. No file is refused for its note.
        One more than `_NOTES` there takes the place of the oldest."""
        said = {
            "sha256": sha, "bytes": seen.size, "mtimeNs": seen.mtime, "changedNs": seen.changed,
            "inode": seen.inode,
        }  # fmt: skip
        for path in self._notes(file, seen):
            beside = f"{path}.{os.urandom(4).hex()}.tmp"
            try:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(beside, "x", encoding="utf-8") as fp:
                    json.dump(said, fp)
                os.replace(beside, path)
                _drop_the_oldest(path, file.sha)
                return
            except OSError:
                pass
            finally:
                with contextlib.suppress(OSError):
                    os.unlink(beside)
        self._unwritten[self._whole(file)] = said

    def _sweep(self, file: _File) -> None:
        """Remove what killed processes left of the file: a note cut before it
        had its name, and an answer or a part nobody goes on from. The lock of
        the file is ours, so no other process writes a note of it; in the
        person's own folder another machine may, of the file it has there."""
        ours = f"{file.sha}.{_identity(_seen(self._whole(file)))}{CHECKED_SUFFIX}."
        for folder in self._note_folders():
            starts = f"{file.sha}." if folder == self._files else ours
            with contextlib.suppress(OSError):
                for name in os.listdir(folder):
                    if not name.startswith(f"{file.sha}."):
                        continue
                    path = os.path.join(folder, name)
                    # Without the lock (`_Lock.take`) a process may write one:
                    # its age alone says whether that process is gone.
                    old = time.time() - _mtime(path) >= _STALE_S
                    note = f"{CHECKED_SUFFIX}." in name and name.endswith(".tmp")
                    if (note and (old or name.startswith(starts))) or (
                        old and name.endswith(OWN_SUFFIX)
                    ):
                        with contextlib.suppress(OSError):
                            os.unlink(path)

    def look(self) -> dict[str, Any]:
        """What is here and what is left, from the disk, nothing written.

        ``here``: nothing is left to fetch or to check. ``folder``: the
        model's folder, which `make_folder` makes where it is not there yet.
        ``missing``: the names left. ``wrong``: those of them that have
        another file in their place, and its path. ``unchecked`` and
        ``bytesUnchecked``: the files `check` has to read first, in neither
        ``missing`` nor ``filesHave``. ``bytesLeft``: what a fetch would ask
        for, of those that are missing. The others are
        those of ``unfinished`` in docs/model-downloads.md; a content listed
        under two names counts once. ``wrong``: with the ``note`` that says so
        of a file, to be removed for the file to be read again. ``closed``: the
        folder or the file of these that this person may not open, or "".
        ``absent``: the cache that is not there, where the environment names it
        or it cannot be made.
        """
        judged = [(file, *self._judged(file)) for file in self._once]
        states = [(file, state) for file, state, _ in judged]
        missing = [file for file, state in states if state in ("", "wrong")]
        unchecked = [file for file, state in states if state == "unchecked"]
        kept = [n for n in (self._kept(file) for file in missing) if n]
        total = sum(file.size for file in self._once)
        left = sum(file.size for file in missing)
        to_check = sum(file.size for file in unchecked)
        return {
            "here": not missing and not unchecked,
            "folder": self.folder,
            "missing": [file.name for file in missing],
            "wrong": [
                {"name": file.name, "path": self._whole(file), "note": note}
                for file, state, note in judged
                if state == "wrong"
            ],
            "unchecked": [file.name for file in unchecked],
            "bytesUnchecked": to_check,
            "filesTotal": len(self._once),
            "filesHave": len(self._once) - len(missing) - len(unchecked),
            "bytesTotal": total,
            "bytesHave": total - left - to_check,
            "sizesUnknown": 0,
            "partialsKept": len(kept),
            "bytesKept": sum(kept),
            "bytesLeft": left - sum(kept),
            "closed": self._closed(),
            "absent": self._cache_said() if self._is_absent() else "",
        }

    def _kept(self, file: _File) -> int:
        """The bytes a fetch would go on from: a part longer than the file is
        no part of it."""
        have = _size(self._partial(file))
        return have if have <= file.size else 0

    def where(self) -> str:
        """The model's folder, or the folder of the files where it is not made
        yet: by the first load, or for want of a cache that can be written."""
        return self.folder if os.path.isdir(self.folder) else self._files

    # A cache that cannot be written

    def notes_said(self) -> dict[str, Any]:
        """Where a check keeps what it finds, tried there, as the fields of its
        events: none beside the files, ``notesIn`` the person's own folder for
        a cache that cannot be written, ``notKept`` where neither takes it."""
        beside, own = self._note_folders()
        if not self.cannot_write(beside):
            return {}
        return {"notKept": True} if self.cannot_write(own) else {"notesIn": own}

    def cannot_write(self, folder: str = "") -> str:
        """Why nothing can be written in ``folder`` (that of the files), tried
        there; "" where it can."""
        exc = self._write_error(folder or self._files)
        return "" if exc is None else _why(exc)

    def _write_error(self, folder: str) -> OSError | None:
        # Named as a note cut before it had its name: `_sweep` removes one that
        # a kill left.
        name = f"{self._once[0].sha}{CHECKED_SUFFIX}.{os.urandom(4).hex()}.tmp"
        path = os.path.join(folder, name)
        try:
            os.makedirs(folder, exist_ok=True)
            os.close(_no_link(path, os.O_RDWR | os.O_CREAT | os.O_EXCL))
            with contextlib.suppress(FileNotFoundError):  # `_sweep` of another process
                os.unlink(path)
        except OSError as exc:
            return exc
        return None

    def looks_shut(self) -> bool:
        """Whether nothing can be written there, tried where that folder is:
        some disks say that it can be written, and then take nothing. A full
        disk is not shut: a fetch says that it is full. Where the folder is
        not, what the system says of the place it would be made in, and no
        folder is made."""
        at = self._files
        if os.path.isdir(at):
            exc = self._write_error(at)
            return exc is not None and exc.errno not in (errno.ENOSPC, errno.EDQUOT)
        while not os.path.isdir(at) and os.path.dirname(at) != at:
            if os.path.lexists(at):
                return True  # a file, or a link to what is not there
            at = os.path.dirname(at)
        return not os.access(at, os.W_OK | os.X_OK)

    def _closed(self) -> str:
        """The folder or the file of these that this person may not open, or
        "" where there is none."""
        for file in self._once:
            at = self._whole(file)
            try:
                os.stat(at)
            except PermissionError:
                # What is inside a closed folder cannot be seen to be there.
                while not os.path.lexists(at) and os.path.dirname(at) != at:
                    at = os.path.dirname(at)
                return at
            except OSError:
                continue
            if not os.access(at, os.R_OK):
                return at
        return ""

    def _is_absent(self) -> bool:
        """Whether the cache is not there, and that is worth saying: the
        environment names it, or wfpy cannot make it. A link to a folder that
        is not there is none, nor is a file."""
        if os.path.isdir(self.cache):
            return False
        return bool(self._environ.get(CACHE_ENV)) or self.looks_shut()

    def _cache_said(self) -> str:
        """The cache as a person finds it: a link with where it leads, a file
        as one."""
        if os.path.exists(self.cache) and not os.path.isdir(self.cache):
            return f"{self.cache} (a file has that name)"
        if os.path.islink(self.cache):
            return f"{self.cache} (a link to {os.path.realpath(self.cache)})"
        return self.cache

    def shut_said(self) -> tuple[str, str]:
        """What wfpy says of files to fetch into such a cache: why it does not,
        and what to do."""
        closed = self._closed()
        if closed:
            return (
                f"You may not open {closed}, so wfpy cannot download the files there.",
                "Ask whoever owns it to let you read it, or set "
                f"{CACHE_ENV} to another folder.",
            )
        if self._is_absent():
            return (
                f"The folder {self._cache_said()} is not there and wfpy cannot make it, so it "
                "cannot download the files.",
                "If the folder is on another disk, connect that disk. Or set "
                f"{CACHE_ENV} to a folder you can write in.",
            )
        return (
            f"wfpy cannot write in {self._files}, where it keeps such files, so it cannot "
            "download them.",
            "Ask whoever owns that folder to put the files there, or set "
            f"{CACHE_ENV} to another folder.",
        )

    # The model's folder

    def _folder_is_whole(self) -> bool:
        """Whether each file of the folder is the one held to its hash: that
        file itself, by a link that reaches what the cache's name for it
        reaches now, or the copy `_link` made of it, which has its time. A file
        somebody put there in its place has another."""
        copies: Any = None
        for file in self._listed:
            if not self._is_here(file):
                return False
            try:
                inside = os.stat(os.path.join(self.folder, *file.name.split("/")))
                whole = os.stat(self._whole(file))
            except OSError:
                return False
            if os.path.samestat(inside, whole):
                continue
            # A link to another file, of the same size and time or not, or a
            # copy: the folder says which are copies.
            if copies is None:
                copies = _written(os.path.join(self.folder, _COPIES), 1024 * 1024)
            if not isinstance(copies, list) or file.name not in copies:
                return False
            if (inside.st_size, inside.st_mtime_ns) != (whole.st_size, whole.st_mtime_ns):
                return False
        return True

    def make_folder(
        self, *, progress: Progress | None = None, cancelled: Callable[[], bool] | None = None
    ) -> str:
        """The model's folder, made where it is not whole: its path. Every
        file must be here (`look`), held to its hash. It is made beside and
        renamed, so that a load sees all of it or none; in the person's own
        folder for this cache where it takes none, and in a temporary folder of
        the model's host where that takes none (`LINKS_ENV`). Whatever the error
        of one place, the next is tried, as `no_place` does: a full disk, or one
        that has no word for "read-only"."""
        run = _Run(_Tally(self._once, self._once, progress), cancelled)
        return self._make_folder(run)

    def _make_folder(self, run: _Run) -> str:
        temporary = self._environ.get(LINKS_ENV) or ""
        tried: list[str] = []
        for place in self._places([root for root in temporary.split(os.pathsep) if root]):
            try:
                return place._made(run)
            except (OSError, NotImplementedError) as exc:
                tried.append(f"{place._said()}: {_why(exc)}")
        raise _refused("failed", NO_PLACE, NO_PLACE_FIX, "; ".join(tried))

    def no_place(self) -> str:
        """Why no run could load the model once its files are here: the places
        tried for its folder of links, and why each takes none; "" where the
        folder is whole, or one takes it. Each is tried with a folder, which is
        removed, a temporary one of a name of its own."""
        name = f"wfpy-links-{os.urandom(8).hex()}"
        places = self._places(temporary_folders(self._environ, name))
        if any(place._folder_is_whole() for place in places[:2]):
            return ""
        tried: list[str] = []
        for place in places:
            why = place._takes_none()
            if not why:
                return ""
            tried.append(f"{place._said()}: {why}")
        return "; ".join(tried)

    def _said(self) -> str:
        """Its folder as a person is told of it: a temporary folder's own name
        says nothing to them."""
        return os.path.dirname(self._temporary) if self._temporary else self.folder

    def _takes_none(self) -> str:
        """Why the model's folder cannot be made here; "" where it can."""
        parent, name = os.path.split(self.folder)
        beside = os.path.join(parent, f".{name}.{os.urandom(4).hex()}.tmp")
        try:
            if self._temporary:
                _made_ours(self._temporary)
            os.makedirs(beside)
            if self._is_apart:  # where a link is the only way (`_link`)
                os.symlink(self._files, os.path.join(beside, "link"))
        except (OSError, NotImplementedError) as exc:
            return _why(exc)
        finally:
            shutil.rmtree(self._temporary or beside, ignore_errors=True)
        return ""

    def _made(self, run: _Run) -> str:
        if self._folder_is_whole():
            return self.folder
        for file in self._once:
            state = self._state(file)
            if state == "unchecked":  # touched since the look that said it is here
                reason = f"The file {file.name!r} is not checked yet."
                raise _refused("failed", reason, "Try again.")
            if state != "here":
                raise Refused("not-cached", f"The file {file.name!r} is not on this machine yet.")
        parent, name = os.path.split(self.folder)
        if self._temporary:
            _made_ours(self._temporary)
        os.makedirs(parent, exist_ok=True)
        with self._held(_Lock(os.path.join(parent, f".{name}.lock")), run, name) as lock:
            if self._folder_is_whole():
                return self.folder  # another process made it
            if lock is not None:
                # Only a process that was killed leaves one: the lock is ours.
                for old in os.listdir(parent):
                    if old.startswith(f".{name}.") and old.endswith(".tmp"):
                        shutil.rmtree(os.path.join(parent, old), ignore_errors=True)
            beside = os.path.join(parent, f".{name}.{os.urandom(4).hex()}.tmp")
            try:
                copies = [
                    file.name
                    for file in self._listed
                    if self._link(file, os.path.join(beside, *file.name.split("/")), run, lock)
                ]
                if copies:
                    with open(os.path.join(beside, _COPIES), "x", encoding="utf-8") as fp:
                        json.dump(copies, fp)
                self._put(beside)
            finally:
                shutil.rmtree(beside, ignore_errors=True)
        return self.folder

    def _put(self, beside: str) -> None:
        """Rename the folder made ``beside`` to its name."""
        aside = beside[: -len(".tmp")] + "-old.tmp"
        with contextlib.suppress(FileNotFoundError):
            # One that is not whole: a link whose file is gone.
            os.rename(self.folder, aside)
        try:
            os.rename(beside, self.folder)
        except OSError:
            # Without a lock another process may have put its own there.
            if not self._folder_is_whole():
                raise
        finally:
            shutil.rmtree(aside, ignore_errors=True)

    def _link(self, file: _File, path: str, run: _Run, lock: _Lock | None) -> bool:
        """``path`` made the file's, by the first way this disk and this
        person's rights allow; whether it is a copy.

        A symbolic link first: it works across disks, ``ls -l`` shows what is
        shared, and removing the bytes frees them. Windows asks a right for
        one (developer mode), so a hard link is next, which needs one disk
        that has them, as the cache is. A copy last (exFAT, some network
        disks), held to its hash as it is made. Apart from the cache only the
        first: a hard link would change a file that is not this person's, and
        a copy would fill their home.

        A symbolic link leads to the cache's own name for the file, never to
        what that name leads to: where the cache's path is a link that leads
        elsewhere on each machine, the one link in a home they share is right on
        each, and none takes away the folder that another loads from.
        """
        whole = self._whole(file)
        folder = os.path.dirname(path)
        os.makedirs(folder, exist_ok=True)
        if self._is_apart:
            os.symlink(whole, path)
            return False
        try:
            # Relative, so that a cache moved whole still holds; between the
            # real folders, since one of them may itself be a link.
            files = os.path.relpath(os.path.realpath(self._files), os.path.realpath(folder))
            os.symlink(os.path.join(files, file.sha), path)
            return False
        except (OSError, NotImplementedError, ValueError):
            pass
        before = _seen(whole)
        try:
            os.link(whole, path)
        except (OSError, NotImplementedError):
            pass
        else:
            # A name more is a change of the file, and not of its bytes.
            seen = _seen(whole)
            if before is not None and seen == before._replace(changed=seen.changed if seen else 0):
                self._note(file, seen, file.sha)
            return False
        digest = hashlib.sha256()
        with open(path, "xb") as out:
            for block in run.read(whole, file, lock):
                out.write(block)
                digest.update(block)
        if digest.hexdigest() != file.sha:
            with contextlib.suppress(OSError):
                os.unlink(whole)
            raise Refused(
                "failed",
                f"The disk gave back other bytes of {file.name!r} than were written. That file "
                "was removed from the cache: download the model again.",
            )
        at = os.stat(whole)
        os.utime(path, ns=(at.st_atime_ns, at.st_mtime_ns))  # `_folder_is_whole`
        return True

    # The check

    def check(
        self,
        *,
        progress: Progress | None = None,
        cancelled: Callable[[], bool] | None = None,
        wait_s: float = WAIT_S,
    ) -> dict[str, Any]:
        """Read each file that is ``unchecked`` whole, once, and keep what its
        hash is: one that is the listed file is here from then on, and one that
        is not is ``wrong``. Nothing is fetched and none of the files is
        touched; the model's folder is made where all of them are here, and the
        cache takes it. The last state of `progress`, whose ``bytesDone`` grows
        with what was read, and whose ``toCheck`` is all there is to read.

        This lasts as long as the disk takes, `cancelled` is asked between two
        pieces, and a file read to its end is not read again by the next."""
        run = _Run(self._tally(progress), cancelled, wait_s)
        run.tally.say()
        self._check_placed(run)
        if len(run.tally.done) == len(self._once):
            with contextlib.suppress(OSError):
                self._made(run)
        run.tally.say()
        return run.tally.state()

    def _tally(self, progress: Progress | None) -> _Tally:
        states = [(file, self._state(file)) for file in self._once]
        here = [file for file, state in states if state == "here"]
        placed = [file for file, state in states if state == "unchecked"]
        return _Tally(self._once, here, progress, placed)

    def _check_placed(self, run: _Run) -> None:
        # The lock is where the notes go: whoever waited for it finds the note.
        elsewhere = bool(run.tally.placed and self.cannot_write())
        for file in run.tally.placed:
            its = self._own_lock(file) if elsewhere else self._lock(file)
            with self._held(its, run, file.name, file, alone=elsewhere) as lock:
                # Another process may have read it, or fetched another, since.
                state = self._state(file)
                if state == "unchecked":
                    state = self._read_for_hash(file, run, lock)
            run.tally.checked_one(file, state)

    def _read_for_hash(self, file: _File, run: _Run, lock: _Lock | None) -> str:
        path, digest = self._whole(file), hashlib.sha256()
        before = _seen(path)
        for block in run.read(path, file, lock, placed=True):
            digest.update(block)
        seen = _seen(path)
        if seen is None or seen != before:
            raise Refused(
                "failed",
                f"{path} changed while wfpy read it. Let whatever writes it finish, then try "
                "again.",
            )
        self._note(file, seen, digest.hexdigest())
        return self._state(file)

    # The fetch

    def fetch(
        self,
        *,
        token: str | None = None,
        token_origin: str | None = None,
        progress: Progress | None = None,
        cancelled: Callable[[], bool] | None = None,
        wait_s: float = WAIT_S,
        connect_s: float = CONNECT_S,
        read_s: float = READ_S,
    ) -> dict[str, Any]:
        """Fetch what is missing, one file after another, and make the
        model's folder; the last state of `progress`, with ``folder``. A file
        that is ``unchecked`` is read first (`check`), and one that is
        ``wrong`` gives its place to the right one.

        A file goes on from what a stopped fetch kept, is held to its size
        and SHA-256, is started again once where it does not match, and only
        then gets its name. Whatever ends a fetch, what arrived is kept for the
        next.

        `token` goes to the listed addresses of `token_origin` alone, a text
        such as ``https://huggingface.co``. A token with no origin is `Refused`.

        `progress` is called on this thread, twice a second and at each file's
        end, with the fields the host's download process sends
        (``_model_host._progress_fields`` reads them), and four more:
        ``bytesDone``, of all files; ``file``, the one in flight (``name``,
        ``bytes``, ``bytesDone``); ``waiting``, the name of a file that another
        process fetches; and ``saving``, the name of one whose bytes the disk is
        still writing: no figure moves meanwhile.

        `cancelled` is asked between two pieces, and five times a second while
        a name is looked up, nothing arrives or the disk writes; `Cancelled` is
        then raised. A server that does not take the connection holds that up
        for `connect_s` an address at most.
        """
        tally = self._tally(progress)
        run = _Run(tally, cancelled, wait_s)
        if tally.placed:
            tally.say()
            self._check_placed(run)
        missing = [file for file in self._once if file.sha not in tally.done]
        for file in missing:
            tally.kept[file.sha] = self._kept(file)
        if missing:
            net = _Net(run, _token_for(token, token_origin), connect_s, read_s)
            self._check_room(missing)
            tally.say()
            for file in missing:
                self._fetch(file, run, net)
        folder = self._make_folder(run)
        tally.say()
        return {"folder": folder, **tally.state()}

    def _check_room(self, missing: list[_File]) -> None:
        """Refused before the first byte where the disk cannot take them."""
        why = self.cannot_write()
        if why:
            raise _refused("download-failed", *self.shut_said(), why)
        with _disk(self._files):
            free = shutil.disk_usage(self._files).free
        left = sum(file.size - self._kept(file) for file in missing)
        if left > free:
            raise Refused(
                "download-failed",
                f"The disk is too full: the model needs {left:,} bytes more, and the disk of "
                f"{self.cache} has {free:,}. Nothing was downloaded. Make room there, or name a "
                f"folder on another disk in {CACHE_ENV}.",
            )

    def _fetch(self, file: _File, run: _Run, net: _Net) -> None:
        tally = run.tally
        with self._held(self._lock(file), run, file.name, file) as lock:
            state = self._state(file)
            if state == "unchecked":
                state = self._read_for_hash(file, run, lock)
            if state == "here":
                # The process this one waited for fetched it.
                tally.begin(file, file.size)
                tally.end(file)
                return
            # On a disk without locks nobody can say whether another process
            # writes the partial file: this one then has a file of its own,
            # which costs two processes at once a download each, mixes
            # nothing, and is not gone on from.
            own = lock is None
            path = self._partial(file)
            if own:
                path = f"{self._whole(file)}.{os.urandom(8).hex()}{OWN_SUFFIX}"
            part = _Partial(path, file, run, lock)
            try:
                if part.removed:
                    tally.restart(file, part.removed)
                elif part.have > file.size:
                    part.start_over()
                    tally.restart(file, "the part kept is longer than the file")
                tally.begin(file, part.have)
                self._fill(file, part, run, net, lock)
                part.put(self._whole(file))
                seen = _seen(self._whole(file))
                if seen is not None:
                    self._note(file, seen, file.sha)
            finally:
                part.leave(remove=own)
            tally.end(file)

    def _fill(self, file: _File, part: _Partial, run: _Run, net: _Net, lock: _Lock | None) -> None:
        """Fill the partial file until it is the listed one, started again
        once."""
        asked_again = again = False
        while True:
            try:
                self._go_on(file, part, run, net)
            except _Another as exc:
                if asked_again:
                    raise exc.refused from None
                asked_again = True
                continue
            digest = part.digest
            if digest is None:
                # Kept from another process, so read whole.
                digest = hashlib.sha256()
                for block in run.read(part.path, file, lock):
                    digest.update(block)
            got = digest.hexdigest()
            if got == file.sha:
                return
            part.start_over()
            if again:
                raise _not_the_listed(
                    file,
                    "It was fetched again from its start, with no better result, and was not kept",
                    f" Detail: its SHA-256 is {got}, the listed one {file.sha}.",
                )
            again = True
            run.tally.restart(file, "what arrived is not the file the engine lists")

    def _go_on(self, file: _File, part: _Partial, run: _Run, net: _Net) -> None:
        """Ask for the rest of the file until all of it is here."""
        most, failed, ranges = part.have, 0, True
        while part.have < file.size:
            run.check()
            if part.have and not ranges:
                part.start_over()
                run.tally.restart(file, "the server does not give a part of a file")
            try:
                net.ask(file, part)
            except _NoRange:
                ranges = False
            except _Dropped as exc:
                if part.have > most:
                    most, failed = part.have, 0
                if failed == len(_PAUSES):
                    kept = (
                        f"{part.have:,} of its {file.size:,} bytes are kept, and the next download "
                        "goes on from them. "
                        if part.have
                        else ""
                    )
                    raise Refused(
                        "download-failed",
                        f"{file.name!r} did not arrive whole. {exc}. {kept}Check the network, "
                        "then download the model again.",
                    ) from exc
                run.pause(_PAUSES[failed])
                failed += 1

    @contextlib.contextmanager
    def _held(
        self, lock: _Lock, run: _Run, name: str, file: _File | None = None, *, alone: bool = False
    ) -> Iterator[_Lock | None]:
        """The lock held, or None on a disk that has none. Another process's
        is waited for while that process moves: it fetches the file, or reads
        it for its hash and says how much it has read (`_Lock.beat`). One that
        stands still for ``run.wait_s`` ends the wait: this process goes on
        with no lock (``alone``, for a read that another may make as well), or
        is `Refused`."""
        seen, since = None, time.monotonic()
        try:
            while (got := lock.take()) is False:
                checked = lock.checked() if file else None
                sign = (_size(self._partial(file)) if file else 0, lock.beaten(), checked)
                if sign != seen:
                    seen, since = sign, time.monotonic()
                if time.monotonic() - since >= run.wait_s:
                    if alone:
                        got = None
                        break
                    does = "fetching" if checked is None else "checking"
                    raise Refused(
                        "in-flight",
                        f"Another wfpy is {does} {name!r} now, and this one did not wait longer. "
                        "Let it finish, or stop it, then try again.",
                    )
                if file is not None:
                    run.tally.wait(file, self._kept(file), checked)
                run.pause(_POLL_S)
        finally:
            run.tally.waited()
        try:
            if got and file is not None:
                self._sweep(file)
            yield lock if got else None
        finally:
            lock.release()

    def discard(self) -> dict[str, int]:
        """Remove what stopped downloads of these files kept: how many files
        (``partialsKept``) and bytes (``bytesKept``). A whole file is never
        touched, nor is a model's folder. While another process fetches one of
        them nothing is removed (`Refused`, ``in-flight``)."""
        locks: list[_Lock] = []
        parts: list[str] = []
        try:
            names = os.listdir(self._files)
        except OSError:
            names = []
        try:
            for file in self._once:
                of_file = [n for n in names if n.startswith(file.sha) and n != file.sha]
                if not of_file:
                    continue
                lock = self._lock(file)
                busy = lock.take() is False
                if not busy:
                    locks.append(lock)
                for name in of_file:
                    if not name.endswith((PARTIAL_SUFFIX, OWN_SUFFIX)):
                        continue
                    path = os.path.join(self._files, name)
                    parts.append(path)
                    if name.endswith(OWN_SUFFIX):
                        # Its age alone says whether its process is gone.
                        busy = busy or time.time() - _mtime(path) < _STALE_S
                if busy:
                    raise Refused(
                        "in-flight",
                        f"Another wfpy is fetching {file.name!r} now, so nothing was removed. Let "
                        "it finish, or stop it, then try again.",
                    )
            sizes = [_size(path) for path in parts]
            for path in parts:
                try:
                    os.unlink(path)
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    raise Refused("failed", f"{path} could not be removed: {_why(exc)}.") from exc
        finally:
            for lock in locks:
                lock.release()
        return {"partialsKept": sum(1 for n in sizes if n), "bytesKept": sum(sizes)}


# ── What a fetch is run with, and how far it is ───────────────────────────


class _Tally:
    """How far a fetch is. ``kept`` and ``written`` are the bytes of each file
    that this fetch found and that it wrote: together, what is on the disk.
    ``placed`` are the files to be read for their hash first, whose bytes are
    counted as they are read: what is not checked is not done."""

    def __init__(
        self,
        files: list[_File],
        here: list[_File],
        progress: Progress | None,
        placed: list[_File] | None = None,
    ) -> None:
        self.files = files
        self.placed = placed or []
        self.to_check = sum(file.size for file in self.placed)
        self.read: dict[str, int] = {}
        self.cached = {file.sha for file in here}
        self.done = set(self.cached)
        self.kept: dict[str, int] = {}
        self.written: dict[str, int] = {}
        self.received = 0
        self.restarted: list[dict[str, str]] = []
        self.checked = 0
        self.checking: dict[str, Any] | None = None
        #: What the process this one waits for has read of the file.
        self._theirs = 0
        self.now: _File | None = None
        self.waiting: str | None = None
        self.saving: str | None = None
        self._progress = progress
        self._said = 0.0

    def begin(self, file: _File, have: int) -> None:
        self.now, self.kept[file.sha], self.written[file.sha] = file, have, 0

    def wrote(self, file: _File, count: int) -> None:
        self.written[file.sha] += count
        self.received += count
        self.maybe_say()

    def restart(self, file: _File, why: str) -> None:
        self.kept[file.sha] = self.written[file.sha] = 0
        self.restarted.append({"name": file.name, "why": f"{why}: fetched from its start"})

    def checked_one(self, file: _File, state: str) -> None:
        """A file that was in its place already, read to its end, by this
        process or by the one it waited for, which says its last figure a
        moment before."""
        self.checked += file.size - self.read.get(file.sha, 0)
        self.read[file.sha] = file.size if state == "here" else 0
        if state == "here":
            self.done.add(file.sha)
        elif state == "wrong":
            why = "the file placed by hand is not the one the engine lists"
            self.restarted.append({"name": file.name, "why": why})
        self.say()

    def end(self, file: _File) -> None:
        self.now = None
        self.done.add(file.sha)
        self.say()

    def got(self, count: int) -> None:
        """Bytes that arrived and may not be the file's (`_Net._beside`)."""
        self.received += count
        self.maybe_say()

    def wait(self, file: _File, have: int, checked: int | None) -> None:
        """Another process has the file: ``have`` of it is on the disk, and
        ``checked`` of it read there for its hash, None where it fetches it.
        What it reads is read for this one too."""
        self.waiting, self.kept[file.sha] = file.name, have
        read = min(checked or 0, file.size)
        self.checked += max(0, read - self._theirs)
        self._theirs = read
        self.checking = (
            None
            if checked is None
            else {"name": file.name, "bytes": file.size, "bytesChecked": read}
        )
        if file in self.placed:
            self.read[file.sha] = read
        self.maybe_say()

    def waited(self) -> None:
        self.waiting, self.checking, self._theirs = None, None, 0

    def state(self) -> dict[str, Any]:
        left = [file for file in self.files if file.sha not in self.done]
        largest = max(left, key=lambda file: file.size, default=None)
        now = self.now
        held = self.kept[now.sha] + self.written[now.sha] if now else 0
        cached = sum(file.size for file in self.files if file.sha in self.cached)
        kept, written = sum(self.kept.values()), sum(self.written.values())
        return {
            "filesTotal": len(self.files),
            "filesCached": len(self.cached),
            "filesDone": len(self.done),
            "bytesTotal": sum(file.size for file in self.files),
            "sizesUnknown": 0,
            "bytesCached": cached,
            "bytesDone": cached + kept + written + sum(self.read.values()),
            "placed": sum(self.read.values()),
            "written": written,
            "received": self.received,
            "bytesKept": kept,
            "partialsKept": sum(1 for n in self.kept.values() if n),
            # What a stop now would keep, of every file that is not whole.
            "inFlight": sum(self.kept.get(f.sha, 0) + self.written.get(f.sha, 0) for f in left),
            "restarted": list(self.restarted),
            "largestLeft": {"name": largest.name, "bytes": largest.size} if largest else None,
            "checked": self.checked,
            "toCheck": self.to_check,
            "checking": dict(self.checking) if self.checking else None,
            "file": {"name": now.name, "bytes": now.size, "bytesDone": held} if now else None,
            "waiting": self.waiting,
            "saving": self.saving,
        }

    def maybe_say(self) -> None:
        if self._progress is not None and time.monotonic() - self._said >= _SAY_S:
            self.say()

    def say(self) -> None:
        self._said = time.monotonic()
        if self._progress is not None:
            self._progress(self.state())


class _Run:
    """One call's tally, cancel and patience."""

    def __init__(
        self, tally: _Tally, cancelled: Callable[[], bool] | None, wait_s: float = WAIT_S
    ) -> None:
        self.tally = tally
        self.wait_s = wait_s
        self._cancelled = cancelled

    def check(self) -> None:
        if self._cancelled is not None and self._cancelled():
            raise Cancelled("the download was cancelled")

    def pause(self, seconds: float) -> None:
        until = time.monotonic() + seconds
        self.check()
        while (left := until - time.monotonic()) > 0:
            time.sleep(min(_POLL_S, left))
            self.check()

    def read(
        self, path: str, file: _File, lock: _Lock | None, *, placed: bool = False
    ) -> Iterator[bytes]:
        """The file read whole from the disk, said as it goes (``checked``,
        ``checking``): no byte arrives meanwhile, and a figure must move."""
        tally, done = self.tally, 0
        if placed:
            # Named before the first piece, for whoever waits for a disk that
            # gives none.
            tally.checking = {"name": file.name, "bytes": file.size, "bytesChecked": 0}
            tally.checked -= tally.read.pop(file.sha, 0)  # of one that was killed
            tally.say()
        with _disk(path):
            fp = open(path, "rb")
        try:
            with fp:
                while True:
                    self.check()
                    with _disk(path):
                        block = fp.read(_BLOCK)
                    if not block:
                        return
                    yield block
                    done += len(block)
                    tally.checked += len(block)
                    if placed:
                        tally.read[file.sha] = done
                    tally.checking = {"name": file.name, "bytes": file.size, "bytesChecked": done}
                    tally.maybe_say()
                    if lock is not None:
                        lock.beat(done)
        finally:
            tally.checking = None
            if lock is not None:
                lock.beat()


class _Aside:
    """A call the system may keep for as long as it likes, made on a thread of
    its own, so that the wait for it is ours. One that is left behind holds
    its thread, and the end of its process: a killed process whose thread
    waits for an ``fsync`` is there until the disk has answered. It does
    nothing more meanwhile, but its files and its lock are held."""

    def __init__(self, call: Callable[[], Any]) -> None:
        self._call = call
        self._value: Any = None
        self._error: BaseException | None = None
        self._thread = threading.Thread(target=self._make, daemon=True)
        self._thread.start()

    def _make(self) -> None:
        try:
            self._value = self._call()
        except BaseException as exc:
            self._error = exc

    def over(self, seconds: float) -> bool:
        """Whether it has ended, waited for that long at most."""
        self._thread.join(seconds)
        return not self._thread.is_alive()

    def value(self) -> Any:
        """What the call gave, or its error raised here."""
        if self._error is not None:
            raise self._error
        return self._value


class _Partial:
    """A partial file: how much it has, and its hash where every byte of it
    came through this process (None otherwise). Written with no buffer of
    ours: what it says it has is the system's, whatever ends the process.
    One that is a link would have us write to another file: it is removed,
    and ``removed`` says so."""

    def __init__(self, path: str, file: _File, run: _Run, lock: _Lock | None) -> None:
        self.path = path
        self._file = file
        self._run = run
        self._lock = lock
        self._unsaved = 0
        self.removed = ""
        if _is_a_link(path):
            with _disk(path):
                os.unlink(path)
            self.removed = "the part kept is a link to another file, and was removed"
        self.have = _size(path)
        self.digest = None if self.have else hashlib.sha256()
        self._out: io.FileIO | None = None

    def add(self, block: bytes) -> None:
        with _disk(self.path):
            if self._out is None:
                self._out = open(self.path, "ab", buffering=0, opener=_no_link)
            left = memoryview(block)
            while left:
                # A disk that fills takes a part of it, then refuses.
                left = left[self._out.write(left) :]
        self.have += len(block)
        if self.digest is not None:
            self.digest.update(block)
        self._unsaved += len(block)
        if self._unsaved >= _SYNC:
            self._save()

    def _save(self) -> None:
        """Have the disk write what it was given, said while it does."""
        tally, out, self._out = self._run.tally, self._out, None

        def write() -> None:
            with out or open(self.path, "ab", buffering=0, opener=_no_link) as fp:
                os.fsync(fp.fileno())

        tally.saving = self._file.name
        try:
            aside = _Aside(write)
            while not aside.over(_POLL_S):
                self._run.check()
                tally.maybe_say()
                if self._lock is not None:
                    self._lock.beat()
            with _disk(self.path):
                aside.value()
        finally:
            tally.saving = None
        self._unsaved = 0

    def start_over(self) -> None:
        with _disk(self.path):
            self._close()
            with open(self.path, "wb", opener=_no_link):
                pass
        self.have, self.digest = 0, hashlib.sha256()

    def beside(self) -> _Partial:
        """Another one of the same file, that no fetch goes on from."""
        whole = os.path.join(os.path.dirname(self.path), self._file.sha)
        path = f"{whole}.{os.urandom(8).hex()}{OWN_SUFFIX}"
        return _Partial(path, self._file, self._run, self._lock)

    def give_place(self, whole: _Partial) -> None:
        """``whole``, which holds the file, in the place of this one."""
        with _disk(self.path):
            self._close()
        whole.put(self.path)
        self.have, self.digest = whole.have, whole.digest

    def put(self, name: str) -> None:
        """Give the file its name, once the disk has its bytes: a machine that
        loses its power later has no name of a file it lacks. `_save` closes
        it: Windows renames no open file."""
        self._save()
        with _disk(self.path):
            os.replace(self.path, name)

    def leave(self, remove: bool) -> None:
        """The end of a fetch, whatever ended it. An empty file is no part."""
        with contextlib.suppress(OSError):
            self._close()
        if remove or not _size(self.path):
            with contextlib.suppress(OSError):
                os.unlink(self.path)

    def _close(self) -> None:
        out, self._out = self._out, None
        if out is not None:
            out.close()


# ── Two processes at once ─────────────────────────────────────────────────


class _Lock:
    """A lock file one process holds: ``flock``, or ``msvcrt.locking`` on
    Windows. The system lets go of either when its process ends, however it
    ends, so a lock left on the disk is nobody's. The file is removed at the
    release; one taken as it was removed is seen by its number and taken
    anew. Its first byte is the lock's (Windows lets nobody else read what is
    locked), and what follows it says what the holder does (`beat`)."""

    def __init__(self, path: str) -> None:
        self.path = path
        self._fd: int | None = None
        self._beat = 0.0
        self._checked: int | None = None

    def take(self) -> bool | None:
        """True: it is ours. False: another process has it. None: this disk
        has no locks (some network disks), or the file is not ours to open."""
        while True:
            try:
                fd = _no_link(self.path, os.O_RDWR | os.O_CREAT)
            except OSError:
                return None
            try:
                got: bool | None = _locked(fd)
            except OSError:
                got = None
            if got and _is_named(fd, self.path):
                self._fd = fd
                return True
            os.close(fd)
            if got is None:
                with contextlib.suppress(OSError):
                    os.unlink(self.path)
            if not got:
                return got

    def beat(self, checked: int | None = None) -> None:
        """Say, once a second, that the holder is at work, and how much of the
        file it has read for its hash; None where it reads none."""
        new = (checked is None) != (self._checked is None)
        if self._fd is None or not (new or time.monotonic() - self._beat >= 1.0):
            return
        self._beat, self._checked = time.monotonic(), checked
        with contextlib.suppress(OSError):
            os.lseek(self._fd, 1, os.SEEK_SET)
            os.write(self._fd, f"{'' if checked is None else checked:>20}".encode())
            os.utime(self.path)

    def beaten(self) -> float:
        return _mtime(self.path)

    def checked(self) -> int | None:
        """What its holder says it has read of the file for its hash."""
        try:
            with open(self.path, "rb", buffering=0, opener=_no_link) as fp:
                fp.seek(1)
                said = fp.read(20).strip()
        except OSError:
            return None
        return int(said) if said.isdigit() else None

    def release(self) -> None:
        fd, self._fd = self._fd, None
        if fd is None:
            return
        if sys.platform == "win32":
            # No open file is removed there: closed first. If another process
            # has it open by then, it stays, and that process removes it.
            os.close(fd)
            with contextlib.suppress(OSError):
                os.unlink(self.path)
        else:
            with contextlib.suppress(OSError):
                os.unlink(self.path)
            os.close(fd)


def _locked(fd: int) -> bool:
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError as exc:
        if exc.errno in (errno.EWOULDBLOCK, errno.EAGAIN, errno.EACCES, errno.EDEADLK):
            return False
        raise
    return True


def _is_named(fd: int, path: str) -> bool:
    try:
        return os.path.samestat(os.fstat(fd), os.stat(path))
    except OSError:
        return False


# ── The network ───────────────────────────────────────────────────────────


class _Net:
    """The requests of one fetch, one connection each."""

    def __init__(self, run: _Run, sends: _Token | None, connect_s: float, read_s: float) -> None:
        self.run = run
        self.sends = sends
        self.connect_s = connect_s
        self.read_s = read_s
        self._tls: ssl.SSLContext | None = None
        self._lookups: dict[tuple[str, int], _Aside] = {}

    def ask(self, file: _File, part: _Partial) -> None:
        """Ask for the bytes after those the partial file has, and add what
        comes. Returns once the file has its listed size."""
        at = _address(file.url, f"The address of {file.name!r}")
        listed, sends = at, self.sends
        token = sends.value if sends and sends.origin == _origin(listed) else None
        for _ in range(_REDIRECTS + 1):
            with self._answer(at, part.have, token) as answer:
                where = answer.getheader("Location")
                if answer.status not in (301, 302, 303, 307, 308) or not where:
                    if answer.status not in (200, 206) and not (answer.status == 416 and part.have):
                        raise _refusal(file, at, listed, answer.status, token, sends)
                    self._take(file, part, at, answer)
                    return
            at = _redirected(at, where, file)
            if _origin(at) != _origin(listed):
                token = None
        raise Refused("download-failed", f"The address of {file.name!r} leads only to others.")

    @contextlib.contextmanager
    def _answer(
        self, at: urllib.parse.SplitResult, have: int, token: str | None
    ) -> Iterator[http.client.HTTPResponse]:
        """One request, its answer read as far as its headers."""
        headers = {"User-Agent": "wfpy", "Accept": "*/*", "Connection": "close"}
        if have:
            headers["Range"] = f"bytes={have}-"
        if token:
            headers["Authorization"] = f"Bearer {token}"
        target = (at.path or "/") + (f"?{at.query}" if at.query else "")
        connection = self._connection(at)
        answer = None
        try:
            with _network(at):
                connection.connect()
                connection.request("GET", target, headers=headers)
                wire = _Wire(connection.sock, self.run, self.read_s)
                answer = http.client.HTTPResponse(wire)  # type: ignore[arg-type]
                with wire.within(self.read_s):
                    answer.begin()
            yield answer
        finally:
            if answer is not None:
                answer.close()
            connection.close()

    def _connection(self, at: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        connection = self._to(at)
        # What http.client calls in place of socket.create_connection, whose
        # lookup of the name has no bound.
        connection._create_connection = self._connect  # type: ignore[attr-defined]
        return connection

    def _connect(
        self, where: tuple[str, int], timeout: float, _source: Any = None
    ) -> socket.socket:
        """A socket to the first address of the name that answers."""
        failed: OSError | None = None
        for family, kind, proto, _, address in self._looked_up(*where):
            sock = None
            try:
                sock = socket.socket(family, kind, proto)
                sock.settimeout(timeout)
                sock.connect(address)
                return sock
            except OSError as exc:
                failed = exc
                if sock is not None:
                    sock.close()
        raise failed or OSError("its name has no address")

    def _looked_up(self, host: str, port: int) -> list[Any]:
        """The addresses of a name. One lookup of it at a time: where the last
        try left it behind, this one waits for the same."""
        lookup = self._lookups.get((host, port))
        if lookup is None:
            lookup = _Aside(lambda: socket.getaddrinfo(host, port, type=socket.SOCK_STREAM))
            self._lookups[host, port] = lookup
        until = time.monotonic() + self.connect_s
        while not lookup.over(_POLL_S):
            self.run.check()
            if time.monotonic() >= until:
                raise TimeoutError(
                    f"the network did not say within {self.connect_s:g} s where {host} is (DNS)"
                )
        del self._lookups[host, port]
        found: list[Any] = lookup.value()
        return found

    def _to(self, at: urllib.parse.SplitResult) -> http.client.HTTPConnection:
        host, port = _origin(at)[1:]
        if at.scheme == "http":
            return http.client.HTTPConnection(host, port, timeout=self.connect_s)
        if self._tls is None:
            self._tls = ssl.create_default_context()
        proxy = _proxy(host, port)
        if proxy is None:
            return http.client.HTTPSConnection(
                host, port, timeout=self.connect_s, context=self._tls
            )
        connection = http.client.HTTPSConnection(
            proxy[0], proxy[1], timeout=self.connect_s, context=self._tls
        )
        connection.set_tunnel(host, port, proxy[2])
        return connection

    def _take(
        self,
        file: _File,
        part: _Partial,
        at: urllib.parse.SplitResult,
        answer: http.client.HTTPResponse,
    ) -> None:
        """The answer's bytes, added to the partial file."""
        status, asked = answer.status, part.have
        starts, total = _what_it_sends(answer)
        if total is not None and total != file.size:
            # Before a byte is written: a page that asks for a login, sent in
            # the file's place, must not cost what is kept.
            what = (
                f"{at.hostname} has a file of {total:,} bytes there, and the listed one has "
                f"{file.size:,}"
            )
            first = b""
            with contextlib.suppress(_Dropped), _network(at):
                first = answer.read1(_NOTE)
            raise _Another(_sent_instead(file, at, _is_a_page(answer, first), what, part.have))
        if status == 416 or (status == 206 and starts != asked):
            if asked:
                raise _NoRange()
            raise _Dropped(f"{at.hostname}: it sent a part that was not asked for")
        unsaid = status == 200 and total is None
        if status == 200 and asked and not unsaid:
            part.start_over()
            self.run.tally.restart(file, "the server sent the whole file, not the rest of it")
        blocks = self._blocks(at, answer, file.size - (0 if unsaid else part.have))
        if unsaid:
            first = next(blocks, b"")
            blocks = itertools.chain([first], blocks)
            if asked or _is_a_page(answer, first):
                self._beside(file, part, at, answer, blocks, _is_a_page(answer, first))
                return
        for block in blocks:
            part.add(block)
            self.run.tally.wrote(file, len(block))
        if part.have < file.size:
            raise _Dropped(f"{at.hostname}: the connection ended early")

    def _blocks(
        self, at: urllib.parse.SplitResult, answer: http.client.HTTPResponse, size: int
    ) -> Iterator[bytes]:
        """The next ``size`` bytes of an answer, or all it has."""
        while size:
            self.run.check()
            with _network(at):
                block = answer.read1(min(_BLOCK, size))
            if not block:
                return
            size -= len(block)
            yield block

    def _beside(
        self,
        file: _File,
        part: _Partial,
        at: urllib.parse.SplitResult,
        answer: http.client.HTTPResponse,
        blocks: Iterator[bytes],
        page: bool,
    ) -> None:
        """An answer of the whole file that does not say its length: it may be
        a page that asks for a login. It is written beside the part, and takes
        its place only when it is the listed file; else it is removed."""
        tally = self.run.tally
        kept, written = tally.kept[file.sha], tally.written[file.sha]
        whole = part.beside()
        if not page:
            tally.restart(file, "the server sent the whole file, not the rest of it")
        try:
            with contextlib.suppress(*[_Dropped] if page else []):  # a page cut is one
                for block in blocks:
                    whole.add(block)
                    if page:
                        tally.got(len(block))
                    else:
                        tally.wrote(file, len(block))
            if whole.digest is not None and whole.digest.hexdigest() == file.sha:
                part.give_place(whole)
                kept, written = 0, part.have
                return
            if whole.have < file.size and not page and not answer.chunked:
                # Its end is that of the connection, cut or not.
                raise _Dropped(f"{at.hostname}: the connection ended early")
            what = f"{at.hostname} sent {whole.have:,} bytes that are not it"
            raise _Another(_sent_instead(file, at, page, what, part.have))
        finally:
            whole.leave(remove=True)
            tally.kept[file.sha], tally.written[file.sha] = kept, written


@contextlib.contextmanager
def _network(at: urllib.parse.SplitResult) -> Iterator[None]:
    """The network's errors, and only they: the file may be asked again."""
    try:
        yield
    except ssl.SSLCertVerificationError as exc:
        raise Refused(
            "download-failed",
            f"The certificate of {at.hostname} could not be checked, so nothing was asked of it. "
            "Set SSL_CERT_FILE to a file of the certificates you trust. With the Python of "
            "python.org on a Mac, run its 'Install Certificates.command'. "
            f"Detail: {_shown(exc.verify_message)}.",
        ) from exc
    except (OSError, http.client.HTTPException) as exc:
        raise _Dropped(f"{at.hostname}: {_why(exc)}") from exc


class _Wire(io.RawIOBase):
    """A connection's socket as ``http.client`` reads it: each read has a
    bound, and looks at the cancel while it waits. (A socket's own file does
    not: once a read of it timed out it cannot be read again.)"""

    def __init__(self, sock: socket.socket, run: _Run, read_s: float) -> None:
        super().__init__()
        self._sock = sock
        self._run = run
        self._read_s = read_s
        self._until: float | None = None

    def makefile(self, *_: Any) -> io.BufferedReader:
        return io.BufferedReader(self, 64 * 1024)

    def readable(self) -> bool:
        return True

    @contextlib.contextmanager
    def within(self, seconds: float) -> Iterator[None]:
        """Every read of the block together: a head sent a byte at a time
        moves no figure, so it is bounded whole."""
        self._until = time.monotonic() + seconds
        try:
            yield
        finally:
            self._until = None

    def readinto(self, buffer: Any) -> int:
        until = self._until or time.monotonic() + self._read_s
        while True:
            self._run.check()
            left = until - time.monotonic()
            if left <= 0:
                raise TimeoutError(f"nothing arrived for {self._read_s:g} s")
            self._sock.settimeout(min(_POLL_S, left))
            try:
                return self._sock.recv_into(buffer)
            except TimeoutError:
                # What arrived last is said too, though nothing follows it.
                self._run.tally.maybe_say()


def _what_it_sends(answer: http.client.HTTPResponse) -> tuple[int | None, int | None]:
    """Where the bytes of an answer start in the file, and the file's whole
    size; None where the answer does not say."""
    if answer.status == 200:
        return 0, answer.length
    said = (answer.getheader("Content-Range") or "").strip()
    found = re.fullmatch(r"bytes (?:([0-9]{1,18})-[0-9]{1,18}|\*)/([0-9]{1,18}|\*)", said)
    if found is None:
        return None, None
    starts, total = found.groups()
    return int(starts) if starts else None, int(total) if total != "*" else None


def _is_a_page(answer: http.client.HTTPResponse, first: bytes) -> bool:
    """Whether an answer is a web page, by what it says it is or by its
    ``first`` bytes."""
    said = (answer.getheader("Content-Type") or "").split(";")[0].strip().lower()
    begins = first[:_NOTE].lstrip(b"\xef\xbb\xbf \t\r\n").lower()
    return said in ("text/html", "application/xhtml+xml") or begins.startswith(
        (b"<!doctype html", b"<html")
    )


def _sent_instead(
    file: _File,
    at: urllib.parse.SplitResult,
    page: bool,
    what: str,
    kept: int,
) -> Refused:
    """What came in the place of the file, for a person. The address given is
    the listed one: one the server sent wfpy on to may be this moment's."""
    keeps = f" What had arrived of it before is kept ({kept:,} bytes)." if kept else ""
    if page:
        return Refused(
            "download-failed",
            f"{at.hostname} sent a web page in place of {file.name!r}. It may want you to sign in "
            f"or to accept a licence first.{keeps} Open this address in a browser to see what it "
            f"asks, then download the model again: {file.url}",
            address=file.url,
            file=file.name,
        )
    return _not_the_listed(file, what, keeps)


def _refusal(
    file: _File,
    at: urllib.parse.SplitResult,
    listed: urllib.parse.SplitResult,
    status: int,
    token: str | None,
    sends: _Token | None,
) -> Exception:
    """What a status without a file is, for a person; one that may pass is
    `_Dropped`."""
    host = at.hostname
    if status in (408, 429) or status >= 500:
        return _Dropped(f"{host}: it is busy or out of order (status {status})")
    if status in (401, 403):
        if _origin(at) != _origin(listed):
            why = (
                f"{listed.hostname} sent wfpy on to {host} for {file.name!r}, and {host} refused "
                f"it (status {status}). Try again later. A token goes to the listed address only."
            )
        elif token:
            why = (
                f"{host} did not accept the token for {file.name!r} (status {status}). Check that "
                "the token still works, and that its account may read the model: some models ask "
                "you to accept their terms on their page first."
            )
        elif sends:
            why = (
                f"{host} does not give {file.name!r} to everybody (status {status}). The token is "
                f"for {sends.origin[1]}, so it was not sent to {host}. Look for a newer version "
                "of the engine."
            )
        else:
            why = (
                f"{host} does not give {file.name!r} to everybody (status {status}), and no token "
                "was sent to it. If the model's page asks you to accept its terms, do that while "
                "signed in. Then put a token of that account in an environment variable, and name "
                'the variable in the model\'s table: token_env = "...".'
            )
        return Refused("no-access", why, address=file.url, file=file.name)
    if status in (404, 410):
        return Refused(
            "download-failed",
            f"{host} has no {file.name!r} at the address the engine lists (status {status}). Look "
            "for a newer version of the engine.",
        )
    return Refused(
        "download-failed", f"{host} did not send {file.name!r}: it answered with status {status}."
    )


def _not_the_listed(file: _File, why: str, detail: str = "") -> Refused:
    return Refused(
        "download-failed",
        f"What arrives for {file.name!r} is not the file the engine lists. {why}. The file at "
        f"that address may have changed: look for a newer version of the engine.{detail}",
    )


# Addresses


def _address(url: str, said: str) -> urllib.parse.SplitResult:
    """``url`` as an address wfpy asks: ``https``, or ``http`` to this
    machine."""
    if not url.isascii() or not url.isprintable() or " " in url:
        raise Refused("failed", f"{said} has a space or a character no address has.")
    try:
        at = urllib.parse.urlsplit(url)
        host, _ = at.hostname, at.port
        (host or "").encode("idna")  # as a lookup does: a part empty or too long
    except ValueError:
        raise Refused("failed", f"{said} is not an address.") from None
    if at.scheme != "https" and not (at.scheme == "http" and _is_loopback(host or "")):
        raise Refused("failed", f"{said} must begin with https://.")
    if not host:
        raise Refused("failed", f"{said} names no server.")
    if "@" in at.netloc:
        raise Refused("failed", f"{said} must not hold a user name or a password.")
    return at


def _redirected(at: urllib.parse.SplitResult, where: str, file: _File) -> urllib.parse.SplitResult:
    """The address a redirect names. From ``https`` it stays on ``https``: a
    server elsewhere does not send wfpy to a program of this machine."""
    said = f"{at.hostname} sent wfpy on for {file.name!r}, and the new address"
    # As Python's own handler does: the header's bytes, those of no address
    # written as their numbers.
    where = urllib.parse.quote(where, safe=string.punctuation, encoding="iso-8859-1")
    try:
        to = _address(urllib.parse.urljoin(at.geturl(), where), said)
    except ValueError:
        raise Refused("download-failed", f"{said} is not an address.") from None
    except Refused as exc:
        raise Refused("download-failed", exc.message) from None
    if at.scheme == "https" and to.scheme != "https":
        raise Refused("download-failed", f"{said} must begin with https://.")
    return to


def _origin(at: urllib.parse.SplitResult) -> tuple[str, str, int]:
    return at.scheme, at.hostname or "", at.port or (443 if at.scheme == "https" else 80)


def _is_loopback(host: str) -> bool:
    try:
        return host == "localhost" or ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def _proxy(host: str, port: int) -> tuple[str, int, dict[str, str]] | None:
    """The proxy for ``https`` to ``host``: its host, its port, and the
    headers for it alone. None: straight there."""
    proxies = urllib.request.getproxies()
    value = proxies.get("https") or proxies.get("all")
    if not value or _is_loopback(host):
        return None
    if urllib.request.proxy_bypass(f"[{host}]:{port}" if ":" in host else f"{host}:{port}"):
        return None
    try:
        at = urllib.parse.urlsplit(value if "://" in value else f"http://{value}")
        name, number = at.hostname, at.port or 80
    except ValueError:
        name, number, at = None, 0, urllib.parse.urlsplit("")
    if at.scheme != "http" or not name:
        # Not said as it is written: it may hold a password.
        raise Refused(
            "download-failed",
            "The proxy of this machine (https_proxy) is of a kind wfpy cannot use. Give it as "
            "http://name:port, or name the server in no_proxy to go straight to it.",
        )
    headers = {}
    if at.username is not None:
        who = ":".join(urllib.parse.unquote(text or "") for text in (at.username, at.password))
        headers["Proxy-Authorization"] = "Basic " + base64.b64encode(who.encode()).decode()
    return name, number, headers


class _Token(NamedTuple):
    value: str
    origin: tuple[str, str, int]


def _token_for(token: str | None, origin: str | None) -> _Token | None:
    """The token as it can be sent, and the one origin it is for. Checked
    here: ``http.client`` puts the value of a header it refuses in its
    error."""
    token = (token or "").strip()
    if not token:
        return None
    if not token.isascii() or not token.isprintable() or " " in token:
        raise Refused(
            "no-access",
            "The token holds a space or a character no token has. Copy it again, whole.",
        )
    if not origin:
        raise Refused(
            "no-access",
            "wfpy was given a token and not the server it is for, so it asked for nothing.",
        )
    at = _address(origin, "The address of the server the token is for")
    if at.path not in ("", "/") or at.query or at.fragment:
        raise Refused(
            "no-access", "A token is for a whole server, as https://huggingface.co, not for a page."
        )
    return _Token(token, _origin(at))


# Small things


def _size(path: str) -> int:
    """The size of a part, and 0 for none and for a link to another file."""
    if _is_a_link(path):
        return 0
    try:
        return os.lstat(path).st_size
    except OSError:
        return 0


def _is_a_link(path: str) -> bool:
    """Whether what is written at ``path`` would go to another file, or to no
    file: a link of either kind, a pipe, a device."""
    try:
        at = os.lstat(path)
    except OSError:
        return False
    return not stat.S_ISREG(at.st_mode) or at.st_nlink > 1


def _no_link(path: str, flags: int) -> int:
    """``open``'s opener for a file of ours: a link there is not followed
    (Windows has no such flag, and asks a right for a link)."""
    return os.open(path, flags | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0), 0o666)


def _mtime(path: str) -> float:
    try:
        return os.stat(path).st_mtime
    except OSError:
        return 0.0


def _written(note: str, most: int = _NOTE) -> Any:
    """What the note at that path holds, whatever that is."""
    try:
        with open(note, "rb") as fp:
            return json.loads(fp.read(most))
    except (OSError, ValueError, RecursionError):
        return None


def _read_note(noted: Any) -> tuple[_Seen, str] | None:
    """What a read of a file for its hash found: the file it read, and its
    hash. None where ``noted`` is not as `Listed._note` writes one, whatever
    it holds."""
    try:
        numbers = [noted[key] for key in ("bytes", "mtimeNs", "changedNs", "inode")]
        sha = noted["sha256"]
    except (TypeError, KeyError):
        return None
    if type(sha) is not str or any(type(number) is not int for number in numbers):
        return None
    return _Seen(*numbers), sha


def _identity(seen: _Seen | None) -> str:
    """8 hex of what a note is held to, for its name: another file at the
    same path, or the same one changed, has another."""
    return hashlib.sha256(repr(tuple(seen or ())).encode()).hexdigest()[:8]


def _drop_the_oldest(note: str, sha: str) -> None:
    """Keep `_NOTES` notes of the file ``sha`` in the folder of ``note``, the
    last of them."""
    folder, last = os.path.split(note)
    with contextlib.suppress(OSError):
        others = [
            os.path.join(folder, name)
            for name in os.listdir(folder)
            if name.startswith(f"{sha}.") and name.endswith(CHECKED_SUFFIX) and name != last
        ]
        others.sort(key=_mtime, reverse=True)
        for old in others[_NOTES - 1 :]:
            os.unlink(old)


def _made_ours(folder: str) -> None:
    """Make ``folder``, which is in a temporary folder where others write too,
    for this person alone, or find it made so by another process of the host."""
    try:
        os.mkdir(folder, 0o700)
    except FileExistsError:
        at = os.lstat(folder)
        if not stat.S_ISDIR(at.st_mode) or (os.name == "posix" and at.st_uid != os.geteuid()):
            raise


def _seen(path: str) -> _Seen | None:
    """The file at ``path``, a link followed; None where there is none."""
    try:
        at = os.stat(path)
    except OSError:
        return None
    return _Seen(at.st_size, at.st_mtime_ns, at.st_ctime_ns, at.st_ino)


def _shown(text: str) -> str:
    """A text from elsewhere as a line of ours can hold it."""
    return "".join(c if c.isprintable() else "?" for c in text)[:200]


def _why(exc: BaseException) -> str:
    if isinstance(exc, http.client.HTTPException) and not isinstance(exc, OSError):
        return "its answer could not be read"
    if isinstance(exc, socket.gaierror):
        return "no such server was found, or there is no network"
    if isinstance(exc, OSError) and exc.strerror:
        return _shown(exc.strerror)
    return _shown(str(exc) or type(exc).__name__)


@contextlib.contextmanager
def _disk(path: str) -> Iterator[None]:
    """The disk's errors, and only they, in words for a person."""
    try:
        yield
    except OSError as exc:
        raise Refused(
            "download-failed",
            f"{path} could not be written or read: {_why(exc)}. What had arrived is kept.",
        ) from exc
