"""Text an agent wrote, as wfpy says it on a console, in an error or a record.

An agent's text (an ACP agent's stderr, its errors, what it says of its
quota, a server's reply) is the agent's to choose: it may hold a secret wfpy
gave it, and it may hold a terminal's escapes (`ESC ] 52` writes the
clipboard of the terminal that shows it). `AgentText` is the one door it goes
through: the secrets it knows masked in every form `any_form` reads, before
any cut; the control characters but newline and tab made visible
(`\\x1b`); and a bound in bytes.

Which values are secrets is one rule (`secret_values`): every value a
workflow's or a connector's own `env` table gives (as the graph export
withholds an MCP server's `env`: "its values are often secrets"), and the
value of each variable of the agent's environment whose name says it holds
one (`secret_name`), from `SECRET_FLOOR` characters on, unless it is a
word.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterator, Mapping
from typing import Any

#: The parts of an environment variable's name that say its value is a
#: secret: `GITHUB_PAT`, `OPENAI_API_KEY`, `DB_PASSWORD`, `NPM_TOKEN`,
#: `AWS_SECRET_ACCESS_KEY`, `SSH_AUTH_SOCK`, `SESSION_COOKIE` (not
#: `XDG_SESSION_TYPE`). A name is read in parts split at
#: anything but a letter or a digit, so `PATH` is no `PAT` and `PASSAGE` no
#: `PASS`; a part that ends with `KEY` or `TOKEN` counts too (`APIKEY`,
#: `ACCESSTOKEN`).
SECRET_PARTS = frozenset({
    "KEY", "KEYS", "TOKEN", "TOKENS", "SECRET", "SECRETS", "PASSWORD", "PASSWD", "PASS",
    "PWD", "PAT", "CREDENTIAL", "CREDENTIALS", "AUTH", "COOKIE", "COOKIES",
})

#: A value shorter than this is not masked, nor one that is a word (letters
#: of one case alone): a short value (`1`, `true`, a port) or a word would
#: mask the ordinary text it also appears in.
SECRET_FLOOR = 8


def secret_name(name: str) -> bool:
    """Whether an environment variable's name says its value is a secret."""
    parts = [p for p in re.split(r"[^A-Za-z0-9]+", name.upper()) if p]
    return any(p in SECRET_PARTS or p.endswith(("KEY", "TOKEN")) for p in parts)


def _maskable(value: str) -> bool:
    return (len(value) >= SECRET_FLOOR and not value.isspace()
            and not re.fullmatch(r"[a-z]+|[A-Z]+", value))


def secret_values(environment: Mapping[str, str], *given: Any) -> dict[str, str]:
    """The secrets of an agent's environment, by name: each value of the
    `given` tables (a workflow's `@config` env, a connector's `env`), and
    each value of `environment` whose name `secret_name` takes."""
    found: dict[str, str] = {}
    for table in given:
        if isinstance(table, Mapping):
            found.update({str(k): str(v) for k, v in table.items() if _maskable(str(v))})
    for name, value in environment.items():
        if name not in found and secret_name(str(name)) and _maskable(str(value)):
            found[str(name)] = str(value)
    return found


#: What may stand between two characters of a value a program printed: a
#: line break as written (`\n`, `\r\n`) or escaped as JSON writes it (`\\n`).
_BREAK = r"(?:\r?\n|(?:\\r)?\\n)?"


@functools.lru_cache(maxsize=4096)
def _forms(char: str, breaks: bool) -> str:
    """A pattern of one character in each form `any_form` reads."""
    forms = {re.escape(char), re.escape(json.dumps(char)[1:-1])}
    forms.add("(?i:" + "".join(f"%{byte:02x}" for byte in char.encode("utf-8")) + ")")
    forms.add(f"(?i:\\\\u{ord(char):04x})" if ord(char) < 0x10000 else re.escape(char))
    if char == "/":
        forms.add(re.escape("\\/"))
    if char == " ":
        forms.add(re.escape("+"))
    if breaks:
        forms.add(re.escape("\\" + char))
    return "(?:" + "|".join(sorted(forms, key=len, reverse=True)) + ")"


def any_form(secret: str, *, breaks: bool = False) -> re.Pattern[str]:
    """A pattern of `secret` in the forms a program prints a value in: each
    character as written, percent-encoded (either case of hex, `+` for a
    space), JSON-escaped (`\\/`, `\\uXXXX`, `\\"`), mixed as an encoder
    mixes them; with `breaks`, also preceded by a shell's backslash and with
    a line break between any two characters (a long value wrapped). Not
    read: base64, hex, or any other encoding of the whole value."""
    return re.compile((_BREAK if breaks else "").join(_forms(char, breaks) for char in secret))


#: The most characters one character of a secret is written as in
#: `any_form(..., breaks=True)`: percent-encoded, four bytes of UTF-8
#: (`%F0%9F%98%80`, 12), after a line break escaped (`\\r\\n`, 4).
WIDEST = 16

#: Control characters a console acts on: C0 but tab and newline, DEL, C1.
_CONTROLS = re.compile(r"[\x00-\x08\x0b-\x1f\x7f-\x9f]")


def visible(text: str) -> str:
    """`text` with each control character but newline and tab written as
    `\\xNN`: an escape sequence is shown, never run."""
    return _CONTROLS.sub(lambda m: f"\\x{ord(m.group()):02x}", text)


def in_one_line(text: str) -> str:
    """`text`, a file's name for one, said inside a line of wfpy's: as
    `visible`, a newline and a tab too, and the two separators that some
    readers break a line at, so that no name makes a line of its own."""
    text = visible(text).replace("\n", "\\x0a").replace("\t", "\\x09")
    return text.replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")


def _cut_bytes(text: str, limit: int, *, keep_end: bool) -> str:
    data = text.encode("utf-8")
    if len(data) <= limit:
        return text
    if keep_end:
        return data[len(data) - limit:].decode("utf-8", errors="ignore")
    return data[:limit].decode("utf-8", errors="ignore")


class AgentText:
    """The one door of an agent's text: see the module's docstring."""

    def __init__(self, secrets: Mapping[str, str] | None = None):
        self._hidden: list[tuple[re.Pattern[str], str]] = []
        self.longest = 0
        for name, value in (secrets or {}).items():
            if value:
                self._hidden.append((any_form(value, breaks=True), f"<{name}>"))
                self.longest = max(self.longest, WIDEST * len(value))
        # The longest first: a secret inside another goes after it.
        self._hidden.sort(key=lambda item: -len(item[0].pattern))

    def masked(self, text: str) -> str:
        """`text` whole, its secrets masked and nothing else changed."""
        for pattern, shown in self._hidden:
            text = pattern.sub(shown, text)
        return text

    def said(self, text: Any, limit: int = 4096) -> str:
        """`text` masked, made visible, and its first `limit` bytes."""
        return _cut_bytes(visible(self.masked(str(text))), limit, keep_end=False)

    def tail(self, raw: str, limit: int, *, cut_before: int = 0) -> tuple[str, int]:
        """The end of `raw` as it is said, at most `limit` bytes, and how
        many characters of `raw` came before it.

        `raw` may begin inside a secret (`cut_before` characters of the
        stream were dropped before it): its first `longest` characters are
        never said, so the end of a secret that began before them is not
        said either. The cut moves forward past each secret that spans it,
        and to the start of a line where one begins after it; every secret
        after the cut is whole and masked."""
        cut = max(len(raw) - limit, self.longest if cut_before else 0, 0)
        start = max(0, cut - self.longest)
        while start < cut:
            for pattern, _shown in self._hidden:
                found = pattern.match(raw, start)
                if found:
                    cut = max(cut, found.end())
            start += 1
        if cut:
            line_start = raw.find("\n", cut)
            if 0 <= line_start < len(raw) - 1:
                cut = line_start + 1
        said = visible(self.masked(raw[cut:])).rstrip()
        return _cut_bytes(said, limit, keep_end=True), cut + cut_before


#: A cut of wfpy's own in a request that quotes a reply, or what a check said of
#: one: `the text "about twen..."`, `... (truncated)`. What is left of a character
#: that JSON escaped may stand before it.
_QUOTE_CUT = re.compile(r"""(?:\\(?:u[0-9A-Fa-f]{0,3})?)?\s*\.\.\.(?:\\?"| \(truncated\))""")


class TurnText(AgentText):
    """`AgentText` for the turns of a firing, as the run's record keeps those of
    one that did not happen. wfpy's own requests are among them, and quote the
    start of the reply they refuse: the cut of a quote can leave the beginning
    of a secret, which is masked too, from `LEAST` characters on. A text is
    kept to its first `MOST` characters, cut as a quote is, before it is
    masked: an input may be of any length, and a run that fails waits for
    this."""

    LEAST = 4
    MOST = 1 << 18

    def __init__(self, secrets: Mapping[str, str] | None = None):
        super().__init__(secrets)
        self._begins: list[tuple[re.Pattern[str], list[re.Pattern[str]], str]] = []
        for name, value in (secrets or {}).items():
            forms = [_forms(char, True) for char in value]
            # Looked ahead for, so that a start inside another is found.
            first = re.compile(f"(?=({''.join(forms[: self.LEAST])}))")
            rest = [re.compile(form) for form in forms[self.LEAST :]]
            self._begins.append((first, rest, f"<{name}>"))

    def masked(self, text: str) -> str:
        text = super().masked(text)
        for first, rest, shown in self._begins if "..." in text else ():
            said, done = [], 0
            for found in first.finditer(text):
                at = found.end(1)
                for form in rest:
                    step = form.match(text, at)
                    if step is None:
                        break
                    at = step.end()
                if found.start() >= done and _QUOTE_CUT.match(text, at):
                    said += [text[done : found.start()], shown]
                    done = at
            text = "".join(said) + text[done:]
        return text

    def within(self, value: Any) -> Any:
        """A copy of `value`, a message or a list of them, with every text in
        it cut at `MOST` and `masked`, the names of its fields too."""
        if isinstance(value, dict):
            return {self.within(name): self.within(each) for name, each in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.within(each) for each in value]
        if not isinstance(value, str):
            return value
        return self.masked(
            value if len(value) <= self.MOST else f"{value[: self.MOST]}... (truncated)"
        )


#: A line break as JSON writes it, which stands in a text where white space is
#: left out of it.
_ESCAPED_BREAK = r"(?:(?:\\r)?\\n)?"
#: White space of a secret itself, in the forms that are not white space.
_ESCAPED_SPACE = r"(?:\+|\\[nrt]|(?i:%20|%0[9ad]|\\u00(?:20|0[9ad])))"
#: What a cut inside one character's form leaves of it: its start before the
#: cut, its end after it.
_FORM_BEGUN = re.compile(r"(?:%[0-9A-Fa-f]{0,2}){1,4}|\\(?:u[0-9A-Fa-f]{0,3})?")
_FORM_ENDED = re.compile(r"[0-9A-Fa-fu%]{1,11}")
_CUT = re.compile(r"\[cut\]")


class HostText(AgentText):
    """`AgentText` for what a model host says. An engine or a library laid
    that text out, and the host cut it, before wfpy masks it:

    - a secret is looked for with the white space of the text and its own left
      out, so it is found when a program broke it over two lines, indented
      its next line, or spaced it;
    - the host does not know the secrets, so its own bound (``[cut]``) can
      take a part of one: what stands before a cut and is the beginning of a
      secret, or after it and is its end, is masked too, from `LEAST`
      characters on."""

    LEAST = 4
    #: The most of a text beside a cut that is read for a part of a secret.
    WINDOW = 1 << 14

    def __init__(self, secrets: Mapping[str, str] | None = None):
        super().__init__(secrets)
        self._spaced: list[tuple[re.Pattern[str], list[re.Pattern[str]], str]] = []
        for name, value in (secrets or {}).items():
            pieces = [
                f"{_ESCAPED_SPACE}{{0,{len(run)}}}" if run.isspace() else _forms(run, True)
                for run in re.findall(r"\s+|\S", value.strip())
            ]
            if pieces:
                whole = re.compile(_ESCAPED_BREAK.join(pieces))
                one_by_one = [re.compile(f"{_ESCAPED_BREAK}{piece}") for piece in pieces]
                self._spaced.append((whole, one_by_one, f"<{name}>"))
        self._spaced.sort(key=lambda item: -len(item[1]))

    def masked(self, text: str) -> str:
        """`text` whole, its secrets masked and nothing else changed."""
        if not self._spaced:
            return text
        at = [i for i, char in enumerate(text) if not char.isspace()]
        for whole, pieces, shown in self._spaced:
            close = "".join(text[i] for i in at)
            found = [match.span() for match in whole.finditer(close)]
            found += self._cut_short(close, pieces)
            if not found:
                continue
            said, end = [], 0
            for first, last in sorted(found):
                if at[first] >= end:
                    said += [text[end : at[first]], shown]
                    end = at[last - 1] + 1
            text = "".join(said) + text[end:]
            at = [i for i, char in enumerate(text) if not char.isspace()]
        return text

    def _cut_short(self, close: str, pieces: list[re.Pattern[str]]) -> Iterator[tuple[int, int]]:
        """Where a part of the secret stands beside a cut of ``close``."""
        for cut in _CUT.finditer(close):
            for start in range(max(0, cut.start() - self.WINDOW), cut.start()):
                if self._begins(close, start, cut.start(), pieces):
                    yield start, cut.start()
                    break
            for piece in range(1, len(pieces) - self.LEAST + 1):
                end = self._ends(close, cut.end(), pieces[piece:])
                if end is not None:
                    yield cut.end(), end
                    break

    def _begins(self, close: str, at: int, end: int, pieces: list[re.Pattern[str]]) -> bool:
        """Whether ``close``, from ``at`` to ``end``, is the start of a secret."""
        for read, piece in enumerate(pieces):
            if at == end:
                return read >= self.LEAST
            match = piece.match(close, at, end)
            if match is None:
                return read >= self.LEAST and _FORM_BEGUN.fullmatch(close, at, end) is not None
            at = match.end()
        return False

    def _ends(self, close: str, start: int, pieces: list[re.Pattern[str]]) -> int | None:
        """Where the end of a secret that begins at ``start`` of ``close``
        ends, None where it is none."""
        begun = _FORM_ENDED.match(close, start)
        for at in range(start, (begun.end() if begun else start) + 1):
            for piece in pieces:
                match = piece.match(close, at)
                if match is None:
                    break
                at = match.end()
            else:
                return at
        return None
