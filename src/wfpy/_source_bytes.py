"""How a workflow file's bytes become text, and the text bytes again.

Every reader and every writer of a workflow's source goes through here, so
that the sidecar reads a file as Python does and writes it back as it was:

* A file is read as Python reads it (PEP 263): a UTF-8 byte order mark, else
  the coding line of its first two lines, else UTF-8. The first two lines
  are the compiler's: a lone ``\\r`` ends a line, a coding line on the second
  counts only under a blank or comment first, and a byte order mark with a
  coding line that names another encoding is no file Python reads. Its text
  has no byte order mark, and every line end (``\\r\\n``, ``\\r``, ``\\n``) is
  ``\\n``, as Python's reading has it: the line numbers and columns of the
  text are Python's.
* The text is written back in the file's encoding, with its byte order mark,
  and with its line ends. A line the text keeps keeps its own end, and so
  does a line an edit writes over in place (one line for one); a line it
  adds takes the file's, the end most of its lines have (the first of them
  on a tie, ``\\n`` in a file with no line end).
* Nothing is written that would change bytes the edit did not ask for: a
  character the encoding has no bytes for, or a file whose bytes its codec
  does not give back alike (two byte sequences of cp932 read as one
  character), is refused with a `SourceError`.
* By default nothing is written either that an editor reading and writing
  the file as UTF-8 would not give back alike: a file whose bytes, or whose
  new bytes, are not UTF-8 (``non_utf8_bytes``). A caller that keeps a
  file's bytes asks for the write (`non_utf8_writes`).

The revision of a source is computed over the text (``rewrite._source_revision``),
so that the revision of a UTF-8 file with ``\\n`` line ends and no byte order
mark is the SHA-256 of its bytes, as it always was. `revision_of` is that word
as an editor is given it, by the sidecar's answers and by each drawing.

A drawing is made of many reads: the file is imported, then the lines of its
classes, its frames and the parts a run did not build are read. Within
`one_text_of_each` they all give the text of one moment.
"""

from __future__ import annotations

import codecs
import contextlib
import dataclasses
import difflib
import hashlib
import linecache
import os
import re
from collections import Counter
from collections.abc import Callable, Iterator
from contextvars import ContextVar
from pathlib import Path
from typing import Union

__all__ = [
    "SourceError",
    "SourceFile",
    "decode_source",
    "lenient_text",
    "non_utf8_writes",
    "one_text_of_each",
    "read_source",
    "source_text",
]

_LINE_END = re.compile(r"\r\n|\r|\n")
# PEP 263's coding line, as `tokenize` reads it.
_CODING = re.compile(rb"^[ \t\f]*#.*?coding[:=][ \t]*([-\w.]+)", re.ASCII)
_BLANK = re.compile(rb"^[ \t\f]*(?:[#\r\n]|$)", re.ASCII)
# The first two lines of a file, without their ends.
_FIRST_TWO = re.compile(rb"([^\r\n]*)(?:\r\n|\r|\n)?([^\r\n]*)")
# What an encoding Python reads source in reads as itself (the compiler
# finds the rest of the file's lines in the text the bytes decode to).
_PROBE = b"# coding: x\nS = 'abc'\n"

PathLike = Union[str, Path]

# Whether a write may leave bytes that are not UTF-8 (`non_utf8_writes`).
_NON_UTF8_WRITES: ContextVar[bool] = ContextVar("wfpy_non_utf8_writes", default=False)


@contextlib.contextmanager
def non_utf8_writes(allowed: bool) -> Iterator[None]:
    """Within it, `SourceFile.encode` writes bytes that are not UTF-8 when
    ``allowed``: the caller reads and writes the file as bytes."""
    token = _NON_UTF8_WRITES.set(allowed)
    try:
        yield
    finally:
        _NON_UTF8_WRITES.reset(token)


class _Held:
    """What a drawing has read: the bytes of each file, by its real path.
    `drawn` is the file that the drawing was asked of, and `lines` those put in
    `linecache`, by the name that the code of each file has for it."""

    def __init__(self, drawn: str | None) -> None:
        self.drawn = drawn
        self.bytes: dict[str, bytes] = {}
        self.lines: dict[str, list[str]] = {}


_HELD: ContextVar[_Held | None] = ContextVar("wfpy_texts_of_a_drawing", default=None)


@contextlib.contextmanager
def one_text_of_each(drawn: PathLike | None = None) -> Iterator[None]:
    """Within it, a file is read from the disk once, and whatever reads it again
    has that text, whoever has saved the file since: what goes through this
    module, and `inspect` and `linecache` for a file that wfpy imported. So a
    drawing shows one text of each file, the one its word names
    (`revision_of`). A file that is imported has the text of its import; the one
    that is `drawn`, which is read before, is imported from what was read."""
    held = _Held(os.path.realpath(drawn) if drawn is not None else None)
    token = _HELD.set(held)
    try:
        yield
    finally:
        _HELD.reset(token)
        for name, lines in held.lines.items():
            entry = linecache.cache.get(name)
            if entry is not None and len(entry) > 2 and entry[2] is lines:
                linecache.cache.pop(name, None)


def held_bytes(path: PathLike) -> bytes | None:
    """The bytes of the file ``path`` as the drawing that is being made has them,
    read now where it has not read it; None where none is being made."""
    held = _HELD.get()
    if held is None:
        return None
    file = os.path.realpath(path)
    if file not in held.bytes:
        with open(path, "rb") as handle:
            held.bytes[file] = handle.read()
    return held.bytes[file]


def _bytes_of(path: PathLike) -> bytes:
    data = held_bytes(path)
    if data is None:
        with open(path, "rb") as handle:
            data = handle.read()
    return data


def bytes_to_import(path: str, read: Callable[[], bytes]) -> bytes:
    """The bytes that the file ``path`` is imported from: what ``read`` gives. A
    drawing that is being made has that text of it from then on, and `inspect`
    the lines of it; the file it draws is imported from the text it has read."""
    held = _HELD.get()
    if held is None:
        return read()
    file = os.path.realpath(path)
    if file != held.drawn or file not in held.bytes:
        held.bytes[file] = read()
    data = held.bytes[file]
    try:
        *whole, last = decode_source(data, path).text.split("\n")
    except SourceError:
        return data
    lines = [f"{line}\n" for line in (*whole, *([last] if last else []))]
    # An entry with no time is never held to the disk (`linecache.checkcache`).
    linecache.cache[path] = (len(data), None, lines, path)
    held.lines[path] = lines
    return data


class SourceError(ValueError):
    """A file that cannot be read, or a text that cannot be written, as
    Python reads it. ``code`` is the sidecar's diagnostic code."""

    def __init__(self, code: str, message: str, **details: object) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.details = details


@dataclasses.dataclass(frozen=True)
class SourceFile:
    """A file's bytes, and its text as Python reads it."""

    path: str
    data: bytes
    text: str
    encoding: str
    """The codec Python reads the file in: ``utf-8-sig`` for a file with a
    byte order mark."""
    ends: tuple[str, ...]
    """The end of each line of a file of mixed line ends, in order; empty
    when every line ends with ``newline``."""
    newline: str
    """The end a line the text adds takes."""

    def encode(self, text: str, *, non_utf8: bool | None = None) -> bytes:
        """``text``, a new text of this file, as the bytes to write.

        Raises a `SourceError` when the bytes would not be what the edit
        asked for: a character of ``text`` the encoding has no bytes for
        (``unencodable_character``), or a file whose own bytes do not come
        back from its text (``lossy_source_encoding``). Unless ``non_utf8``
        (by default, what `non_utf8_writes` says), also when the file's
        bytes, or the bytes to write, are not UTF-8 (``non_utf8_bytes``): an
        editor that reads and writes the file as UTF-8 would change them."""
        if non_utf8 is None:
            non_utf8 = _NON_UTF8_WRITES.get()
        if not non_utf8:
            self._utf8_or_refuse(self.data, written=False)
        if self._bytes(self.text) != self.data:
            line = _first_difference_line(self.data, self._bytes(self.text))
            raise SourceError(
                "lossy_source_encoding",
                f"The edit was not written: {_name(self.path)} has bytes at line {line} "
                f"that {_shown(self.encoding)} does not write back the same.",
                file=self.path,
                encoding=_shown(self.encoding),
                line=line,
            )
        try:
            data = self._bytes(text)
        except UnicodeEncodeError as exc:
            char = exc.object[exc.start]
            line = len(_LINE_END.findall(exc.object, 0, exc.start)) + 1
            raise SourceError(
                "unencodable_character",
                f"The edit was not written: {_name(self.path)} is written in "
                f"{_shown(self.encoding)}, which has no {char!r} (U+{ord(char):04X}, line {line}).",
                file=self.path,
                encoding=_shown(self.encoding),
                character=char,
                line=line,
            ) from None
        if not non_utf8:
            self._utf8_or_refuse(data, written=True)
        return data

    def _utf8_or_refuse(self, data: bytes, *, written: bool) -> None:
        """Refuse ``data`` unless an editor that reads and writes it as UTF-8
        gives back the same bytes: unless it is UTF-8 (a byte order mark
        aside, which is UTF-8 too)."""
        try:
            data.decode("utf-8")
        except UnicodeDecodeError as exc:
            line = len(_LINE_END.findall(data[: exc.start].decode("latin-1"))) + 1
            name, encoding = _name(self.path), _shown(self.encoding)
            message = (
                f"The edit was not written: it would put bytes that are not UTF-8 in {name}, "
                f"which is written in {encoding} (line {line}), and an editor that reads "
                "and writes the file as UTF-8 would change them."
                if written
                else f"The edit was not written: {name} is written in {encoding} and has bytes "
                f"that are not UTF-8 (line {line}), which an editor that reads and writes "
                "the file as UTF-8 would change."
            )
            raise SourceError(
                "non_utf8_bytes",
                message,
                file=self.path,
                encoding=encoding,
                line=line,
                field="nonUtf8Writes",
            ) from None

    def _bytes(self, text: str) -> bytes:
        return self._with_ends(text).encode(self.encoding)

    def _with_ends(self, text: str) -> str:
        """``text`` with the file's line ends in place of its ``\\n``."""
        if not self.ends:
            return text if self.newline == "\n" else text.replace("\n", self.newline)
        old, new = self.text.split("\n"), text.split("\n")
        ends = [self.newline] * (len(new) - 1)

        def keep(i: int, j: int) -> None:
            if i < len(self.ends) and j < len(ends):
                ends[j] = self.ends[i]

        # The lines before and after the edit are kept, and matched first:
        # the matcher, quadratic on lines that repeat, sees the edit only.
        shortest = min(len(old), len(new))
        head = 0
        while head < shortest and old[head] == new[head]:
            keep(head, head)
            head += 1
        tail = 0
        while tail < shortest - head and old[-1 - tail] == new[-1 - tail]:
            keep(len(old) - 1 - tail, len(new) - 1 - tail)
            tail += 1
        matcher = difflib.SequenceMatcher(
            None, old[head : len(old) - tail], new[head : len(new) - tail], autojunk=False
        )
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            # A line kept, or lines written over one for one, keep their
            # ends; the lines of a block that grew or shrank take the file's.
            if tag == "equal" or (tag == "replace" and i2 - i1 == j2 - j1):
                for i, j in zip(range(i1, i2), range(j1, j2)):
                    keep(head + i, head + j)
        return "".join(line + end for line, end in zip(new, ends)) + new[-1]


def _first_difference_line(a: bytes, b: bytes) -> int:
    at = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    return len(_LINE_END.findall(a[:at].decode("latin-1"))) + 1


def _name(path: str) -> str:
    return Path(path).name or path


def _shown(encoding: str) -> str:
    return "utf-8" if encoding == "utf-8-sig" else encoding


def _normal_name(name: str) -> str:
    """The name Python gives the encoding ``name`` of a coding line
    (``tokenize._get_normal_name``, the compiler's ``get_normal_name``)."""
    enc = name[:12].lower().replace("_", "-")
    if enc == "utf-8" or enc.startswith("utf-8-"):
        return "utf-8"
    if enc in ("latin-1", "iso-8859-1", "iso-latin-1") or enc.startswith(
        ("latin-1-", "iso-8859-1-", "iso-latin-1-")
    ):
        return "iso-8859-1"
    return name


def _declared(data: bytes) -> tuple[str, int] | None:
    """The encoding the coding line of ``data`` names, and its line, as the
    compiler finds it: on the first line, or on the second when the first is
    a comment or blank. A line ends at ``\\r\\n``, ``\\r`` or ``\\n``."""
    first_two = _FIRST_TWO.match(data)  # it matches any bytes
    for number, line in enumerate(first_two.groups() if first_two else (), start=1):
        found = _CODING.match(line)
        if found:
            return found.group(1).decode("ascii"), number
        if number == 1 and not _BLANK.match(line):
            break
    return None


def _encoding(data: bytes, path: PathLike) -> str:
    """The codec Python reads ``data`` in; a `SourceError` when it reads no
    source in the one the file declares."""
    name = _name(str(path))
    bom = data.startswith(codecs.BOM_UTF8)
    found = _declared(data[len(codecs.BOM_UTF8) :] if bom else data)
    if found is None:
        return "utf-8-sig" if bom else "utf-8"
    declared, line = found
    encoding = _normal_name(declared)
    if bom:
        if encoding != "utf-8":
            raise SourceError(
                "undecodable_source",
                f"{name} cannot be read: it starts with a UTF-8 byte order mark "
                f"and its coding line names {declared} (line {line}).",
                file=str(path),
                encoding=declared,
                line=line,
            )
        return "utf-8-sig"
    try:
        codecs.lookup(encoding)
    except LookupError:
        reason = f"names {declared!r}, an encoding Python does not know"
    else:
        try:
            readable = _PROBE.decode(encoding) == _PROBE.decode("ascii")
        except (LookupError, UnicodeError):
            readable = False
        if readable:
            return encoding
        # UTF-16 and UTF-32 read ASCII as other characters, and `hex` or
        # `rot13` are no text encodings: Python reads no source in them.
        reason = f"names {declared}, an encoding Python reads no source in"
    raise SourceError(
        "unknown_source_encoding",
        f"{name} cannot be read: its coding line {reason} (line {line}).",
        file=str(path),
        encoding=declared,
        line=line,
    )


def decode_source(data: bytes, path: PathLike = "") -> SourceFile:
    """``data``, the bytes of the file ``path``, read as Python reads them."""
    encoding = _encoding(data, path)
    try:
        decoded = data.decode(encoding)
    except UnicodeDecodeError as exc:
        line = len(_LINE_END.findall(data[: exc.start].decode("latin-1"))) + 1
        raise SourceError(
            "undecodable_source",
            f"{_name(str(path))} cannot be read: byte {exc.start} (line {line}) is not valid "
            f"{_shown(encoding)}, the encoding Python reads it in.",
            file=str(path),
            encoding=_shown(encoding),
            line=line,
            byte=exc.start,
        ) from None
    if "\r" not in decoded:
        # Every line end is `\n` (the scan below is most of a read's time).
        return SourceFile(str(path), data, decoded, encoding, (), "\n")
    ends = _LINE_END.findall(decoded)
    counts = Counter(ends)
    newline = max(counts, key=lambda end: (counts[end], -ends.index(end)))
    text = _LINE_END.sub("\n", decoded)
    return SourceFile(
        str(path), data, text, encoding, tuple(ends) if len(counts) > 1 else (), newline
    )


def read_source(path: PathLike) -> SourceFile:
    """The file ``path``, read as Python reads it. Raises `OSError` when it
    cannot be opened, a `SourceError` when Python could not read it."""
    return decode_source(_bytes_of(path), path)


def source_text(path: PathLike) -> str:
    """The text of the file ``path`` as Python reads it (`read_source`)."""
    return read_source(path).text


def revision_of(text: str) -> str:
    """The word for the text of a source: ``sha256:`` and the SHA-256 of the
    text as UTF-8. Two texts have one word only where they are the same."""
    return "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest()


def lenient_text(path: PathLike) -> tuple[str, SourceError | None]:
    """The text of the file ``path`` to draw it, or to look at it before
    Python imports it: as Python reads it, with no error; else, when Python's
    rule cannot read it, its bytes read as UTF-8 (a byte order mark dropped,
    a byte that is not UTF-8 read as U+FFFD, every line end ``\\n``), with
    the reason. Nothing is ever written from this text. Raises `OSError`
    when the file cannot be opened."""
    data = _bytes_of(path)
    try:
        return decode_source(data, path).text, None
    except SourceError as exc:
        return _LINE_END.sub("\n", data.decode("utf-8-sig", errors="replace")), exc
