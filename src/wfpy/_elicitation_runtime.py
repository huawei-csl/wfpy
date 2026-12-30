"""Human-in-the-loop elicitation: let an ``@agent`` pause and ask the user.

This module is the seam behind the builtin ``ask_user`` tool. When an HTTP-transport
agent (with ``@agent(ask_user=True)``) calls ``ask_user`` mid-firing, the runtime
invokes an :data:`ElicitationHandler` that surfaces the question, blocks for a
reply, and returns it as the tool result.

Handler resolution (in :func:`resolve_base_handler`):

1. an explicit ``elicitation_handler`` supplied to ``run(...)`` — for embedding,
   the IDE, or an ACP/SSE frontend;
2. the socket handler when ``--elicit-socket`` names one (below);
3. a console handler (default when stdin/stderr is a TTY, or ``--interactive``);
4. otherwise no handler — the closure applies the non-interactive fallback
   (graceful "no user available" by default; strict failure under
   ``--elicit-require``; a fixed reply under ``--elicit-default``).

The console handler serializes on a process-wide lock because the scheduler runs
agents on a thread pool (see ``runner.execute_plan``), so two agents may try to
prompt at once.
"""

from __future__ import annotations

import dataclasses
import os
import re
import sys
import threading
import unicodedata
from typing import Any, Callable, cast

from wfpy._stdio_runtime import line_ended, say_at_a_stop, terminal_given

# Serializes console prompts so concurrent agents never interleave on the tty.
_console_lock = threading.Lock()


class ElicitationUnavailableError(RuntimeError):
    """Raised when an agent asks the user but strict mode has no way to answer."""


def _say(text: str) -> None:
    """A firing's own write, on its thread, as any it makes: a reader that
    does not read holds it. The cancel's is `say_at_a_stop`."""
    try:
        # What the run printed before it (a block of stdout, which is not a
        # terminal's) comes before it in a log of both (`2>&1`).
        sys.stdout.flush()
        sys.stderr.write(text)
        sys.stderr.flush()
    except (OSError, ValueError):
        pass


class ElicitationCancelled(ElicitationUnavailableError):
    """The run's stop (its first Ctrl-C) ended a question before it was
    answered: the firing that asked it ends, and a resume asks it again."""


class QuestionStop:
    """What ends a question's wait from another thread: the run's stop
    (`Generations.add_cancel`, which the stop's watcher calls). The console
    waits on the read end of a pipe of its own beside stdin; the socket
    handler's connection is shut down, which wakes a blocked read.

    The question's wait can be on the main thread (``execute_plan`` called
    there without ``run()``), which a Ctrl-C interrupts between any two
    instructions, and the cancel is the stop's watcher's: the guard is the
    model host client's (`_model_host_client._Guard`), taken by ``with``
    alone, and held only around calls that do not block (a byte written to
    a non-blocking pipe, a socket's shutdown, a close), never across a wait.
    The byte is written, and the socket shut down, under the guard that the
    close takes too: a descriptor closed, and its number given to another
    file, between the copy and the write would otherwise get the byte."""

    def __init__(self) -> None:
        from wfpy._model_host_client import _Guard

        self.cancelled = False
        self._guard = _Guard()
        self._pipe: tuple[int, int] | None = None
        self._sock: Any = None
        self._said: str | None = None

    def wake_fd(self) -> int | None:
        """The descriptor a wait selects on beside its own; readable once
        the question is cancelled. None where no pipe can be made."""
        with self._guard:
            if self._pipe is None:
                try:
                    pipe = os.pipe()
                except OSError:
                    return None
                os.set_blocking(pipe[1], False)
                self._pipe = pipe
                if self.cancelled:
                    self._wake(pipe)
            return self._pipe[0]

    @staticmethod
    def _wake(pipe: tuple[int, int]) -> None:
        try:
            os.write(pipe[1], b"x")
        except OSError:  # full (written before), or closed
            pass

    def watch(self, sock: Any) -> None:
        """Shut *sock* down when the question is cancelled (at once if it is)."""
        with self._guard:
            self._sock = sock
            if self.cancelled:
                self._shut(sock)

    def say_when_cancelled(self, text: str | None) -> None:
        """What the cancel writes to stderr before it wakes the wait (the
        console's prompt ended, ahead of the stop's own line), waited for
        `LINE_WAIT_S` at most: the stop's watcher calls it, and another
        firing's print may be blocked with stdout's lock; written at once if
        the question is cancelled already. None: nothing."""
        with self._guard:
            cancelled = self.cancelled
            self._said = None if cancelled else text
        if cancelled and text:
            _say(text)

    def cancel(self) -> None:
        with self._guard:
            self.cancelled = True
            said, self._said = self._said, None
        if said:
            say_at_a_stop(said, end="")
        with self._guard:
            if self._pipe is not None:
                self._wake(self._pipe)
            if self._sock is not None:
                self._shut(self._sock)

    @staticmethod
    def _shut(sock: Any) -> None:
        import socket

        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def close(self) -> None:
        with self._guard:
            pipe, self._pipe, self._sock = self._pipe, None, None
            for fd in pipe or ():
                try:
                    os.close(fd)
                except OSError:
                    pass


@dataclasses.dataclass
class ElicitationRequest:
    """A question an agent wants to put to the user."""

    question: str
    context: str | None = None
    choices: list[str] | None = None
    agent_name: str = ""
    model: str = ""
    run_id: str = ""
    timeout_ms: int = 600_000
    #: Ends the wait when the run is stopped (wfpy's own handlers read it;
    #: a handler of the caller's may).
    stop: QuestionStop | None = dataclasses.field(default=None, repr=False, compare=False)


@dataclasses.dataclass
class ElicitationResponse:
    """The outcome of an elicitation."""

    answer: str | None
    declined: bool = False
    reason: str = ""


ElicitationHandler = Callable[[ElicitationRequest], ElicitationResponse]
"""A callable that surfaces a question to the user and returns their reply."""


def console_elicitation_handler(req: ElicitationRequest) -> ElicitationResponse:
    """Default TTY handler: print an attributed prompt and read one reply.

    The prompt is written to stderr and clearly attributed to the *agent* — the
    question text is authored by the (untrusted) model, never by wfpy itself,
    so every text of the request reaches the terminal through `_shown`: a
    control character in it is shown, never acted on.
    Serialized under :data:`_console_lock`. Honors ``req.timeout_ms`` on POSIX.
    """

    # The terminal is the person's from the prompt to the answer.
    with _console_lock, terminal_given():
        if req.stop is not None and req.stop.cancelled:
            raise ElicitationCancelled("the run is stopping (Ctrl-C): the question was not put")
        who = f"Agent '{_shown(req.agent_name)}'" if req.agent_name else "Agent"
        if req.model:
            who = f"{who} ({_shown(req.model)})"
        lines = [
            "",
            f"┌─ {who} asks ─────────────────────────────",
            *[f"│ {_shown(line)}" for line in req.question.splitlines() or [""]],
        ]
        if req.context:
            lines += [f"│ context: {_shown(line)}" for line in req.context.splitlines()]
        if req.choices:
            lines.append(f"│ choices: {', '.join(_shown(str(c)) for c in req.choices)}")
        lines.append("└─ your answer (empty to decline):")
        _say("\n".join(lines) + " ")

        if req.stop is not None:
            # The prompt's line ended, and why no answer is read, by the
            # cancel itself: before the stop says what it waits for.
            req.stop.say_when_cancelled("\n│ not answered: the run is stopping (Ctrl-C)\n")
        try:
            raw = _read_line_with_timeout(req.timeout_ms, req.stop)
        finally:
            if req.stop is not None:
                req.stop.say_when_cancelled(None)
        if raw is None:
            _say("\n")  # nobody ended the prompt's line
            return ElicitationResponse(answer=None, declined=True, reason="timed out")
        line_ended()
        answer = raw.strip()
        if not answer:
            return ElicitationResponse(answer=None, declined=True, reason="empty reply")
        return ElicitationResponse(answer=answer)


#: The characters a terminal acts on rather than shows, other than a tab:
#: the C0 and C1 controls and DEL (ESC begins the sequences that move the
#: cursor, erase a line, set the window's title or write the clipboard), and
#: the bidirectional controls, which reorder what is shown.
_ACTED_ON = re.compile(r"[\x00-\x08\x0a-\x1f\x7f-\x9f\u061c\u200e\u200f\u202a-\u202e\u2066-\u2069]")
#: What may stand between the emoji a zero-width joiner joins: the emoji
#: presentation selector and the five skin tones.
_EMOJI_TAIL = "\ufe0f\U0001f3fb\U0001f3fc\U0001f3fd\U0001f3fe\U0001f3ff"

#: Unicode's Default_Ignorable_Code_Point property, which ``unicodedata``
#: does not give: the code points a renderer shows nothing of when it has
#: no glyph for them (DerivedCoreProperties.txt of Unicode 16.0.0, the same
#: list since 9.0.0 but for U+180F, added in 14.0.0, kept here on every
#: Python). Beside the format characters (``Cf``) it holds the variation
#: selectors (``Mn``), the Hangul fillers (``Lo``), the combining grapheme
#: joiner and the Khmer inherent vowels (``Mn``), and code points not yet
#: assigned, which a later Unicode may make invisible.
_DEFAULT_IGNORABLE = (
    (0x00AD, 0x00AD), (0x034F, 0x034F), (0x061C, 0x061C), (0x115F, 0x1160),
    (0x17B4, 0x17B5), (0x180B, 0x180F), (0x200B, 0x200F), (0x202A, 0x202E),
    (0x2060, 0x206F), (0x3164, 0x3164), (0xFE00, 0xFE0F), (0xFEFF, 0xFEFF),
    (0xFFA0, 0xFFA0), (0xFFF0, 0xFFF8), (0x1BCA0, 0x1BCA3), (0x1D173, 0x1D17A),
    (0xE0000, 0xE0FFF),
)  # fmt: skip

#: The characters that have a standardized emoji variation sequence (a text
#: and an emoji style, U+FE0E and U+FE0F after them), from Unicode's
#: ``emoji-variation-sequences.txt`` of Emoji 16.0 (2024-05-01): 371 bases,
#: among them some that are no symbol (``So``) by their category, as
#: ``↔`` (``Sm``), ``‼`` (``Po``), ``ℹ`` (``Ll``) and the keycaps' digits.
_EMOJI_VARIATION_BASES = (
    (0x0023, 0x0023), (0x002A, 0x002A), (0x0030, 0x0039), (0x00A9, 0x00A9), (0x00AE, 0x00AE),
    (0x203C, 0x203C), (0x2049, 0x2049), (0x2122, 0x2122), (0x2139, 0x2139), (0x2194, 0x2199),
    (0x21A9, 0x21AA), (0x231A, 0x231B), (0x2328, 0x2328), (0x23CF, 0x23CF), (0x23E9, 0x23F3),
    (0x23F8, 0x23FA), (0x24C2, 0x24C2), (0x25AA, 0x25AB), (0x25B6, 0x25B6), (0x25C0, 0x25C0),
    (0x25FB, 0x25FE), (0x2600, 0x2604), (0x260E, 0x260E), (0x2611, 0x2611), (0x2614, 0x2615),
    (0x2618, 0x2618), (0x261D, 0x261D), (0x2620, 0x2620), (0x2622, 0x2623), (0x2626, 0x2626),
    (0x262A, 0x262A), (0x262E, 0x262F), (0x2638, 0x263A), (0x2640, 0x2640), (0x2642, 0x2642),
    (0x2648, 0x2653), (0x265F, 0x2660), (0x2663, 0x2663), (0x2665, 0x2666), (0x2668, 0x2668),
    (0x267B, 0x267B), (0x267E, 0x267F), (0x2692, 0x2697), (0x2699, 0x2699), (0x269B, 0x269C),
    (0x26A0, 0x26A1), (0x26A7, 0x26A7), (0x26AA, 0x26AB), (0x26B0, 0x26B1), (0x26BD, 0x26BE),
    (0x26C4, 0x26C5), (0x26C8, 0x26C8), (0x26CE, 0x26CF), (0x26D1, 0x26D1), (0x26D3, 0x26D4),
    (0x26E9, 0x26EA), (0x26F0, 0x26F5), (0x26F7, 0x26FA), (0x26FD, 0x26FD), (0x2702, 0x2702),
    (0x2705, 0x2705), (0x2708, 0x270D), (0x270F, 0x270F), (0x2712, 0x2712), (0x2714, 0x2714),
    (0x2716, 0x2716), (0x271D, 0x271D), (0x2721, 0x2721), (0x2728, 0x2728), (0x2733, 0x2734),
    (0x2744, 0x2744), (0x2747, 0x2747), (0x274C, 0x274C), (0x274E, 0x274E), (0x2753, 0x2755),
    (0x2757, 0x2757), (0x2763, 0x2764), (0x2795, 0x2797), (0x27A1, 0x27A1), (0x27B0, 0x27B0),
    (0x27BF, 0x27BF), (0x2934, 0x2935), (0x2B05, 0x2B07), (0x2B1B, 0x2B1C), (0x2B50, 0x2B50),
    (0x2B55, 0x2B55), (0x3030, 0x3030), (0x303D, 0x303D), (0x3297, 0x3297), (0x3299, 0x3299),
    (0x1F004, 0x1F004), (0x1F170, 0x1F171), (0x1F17E, 0x1F17F), (0x1F202, 0x1F202),
    (0x1F21A, 0x1F21A), (0x1F22F, 0x1F22F), (0x1F237, 0x1F237), (0x1F30D, 0x1F30F),
    (0x1F315, 0x1F315), (0x1F31C, 0x1F31C), (0x1F321, 0x1F321), (0x1F324, 0x1F32C),
    (0x1F336, 0x1F336), (0x1F378, 0x1F378), (0x1F37D, 0x1F37D), (0x1F393, 0x1F393),
    (0x1F396, 0x1F397), (0x1F399, 0x1F39B), (0x1F39E, 0x1F39F), (0x1F3A7, 0x1F3A7),
    (0x1F3AC, 0x1F3AE), (0x1F3C2, 0x1F3C2), (0x1F3C4, 0x1F3C4), (0x1F3C6, 0x1F3C6),
    (0x1F3CA, 0x1F3CE), (0x1F3D4, 0x1F3E0), (0x1F3ED, 0x1F3ED), (0x1F3F3, 0x1F3F3),
    (0x1F3F5, 0x1F3F5), (0x1F3F7, 0x1F3F7), (0x1F408, 0x1F408), (0x1F415, 0x1F415),
    (0x1F41F, 0x1F41F), (0x1F426, 0x1F426), (0x1F43F, 0x1F43F), (0x1F441, 0x1F442),
    (0x1F446, 0x1F449), (0x1F44D, 0x1F44E), (0x1F453, 0x1F453), (0x1F46A, 0x1F46A),
    (0x1F47D, 0x1F47D), (0x1F4A3, 0x1F4A3), (0x1F4B0, 0x1F4B0), (0x1F4B3, 0x1F4B3),
    (0x1F4BB, 0x1F4BB), (0x1F4BF, 0x1F4BF), (0x1F4CB, 0x1F4CB), (0x1F4DA, 0x1F4DA),
    (0x1F4DF, 0x1F4DF), (0x1F4E4, 0x1F4E6), (0x1F4EA, 0x1F4ED), (0x1F4F7, 0x1F4F7),
    (0x1F4F9, 0x1F4FB), (0x1F4FD, 0x1F4FD), (0x1F508, 0x1F508), (0x1F50D, 0x1F50D),
    (0x1F512, 0x1F513), (0x1F549, 0x1F54A), (0x1F550, 0x1F567), (0x1F56F, 0x1F570),
    (0x1F573, 0x1F579), (0x1F587, 0x1F587), (0x1F58A, 0x1F58D), (0x1F590, 0x1F590),
    (0x1F5A5, 0x1F5A5), (0x1F5A8, 0x1F5A8), (0x1F5B1, 0x1F5B2), (0x1F5BC, 0x1F5BC),
    (0x1F5C2, 0x1F5C4), (0x1F5D1, 0x1F5D3), (0x1F5DC, 0x1F5DE), (0x1F5E1, 0x1F5E1),
    (0x1F5E3, 0x1F5E3), (0x1F5E8, 0x1F5E8), (0x1F5EF, 0x1F5EF), (0x1F5F3, 0x1F5F3),
    (0x1F5FA, 0x1F5FA), (0x1F610, 0x1F610), (0x1F687, 0x1F687), (0x1F68D, 0x1F68D),
    (0x1F691, 0x1F691), (0x1F694, 0x1F694), (0x1F698, 0x1F698), (0x1F6AD, 0x1F6AD),
    (0x1F6B2, 0x1F6B2), (0x1F6B9, 0x1F6BA), (0x1F6BC, 0x1F6BC), (0x1F6CB, 0x1F6CB),
    (0x1F6CD, 0x1F6CF), (0x1F6E0, 0x1F6E5), (0x1F6E9, 0x1F6E9), (0x1F6F0, 0x1F6F0),
    (0x1F6F3, 0x1F6F3),
)  # fmt: skip

#: The scripts that use a zero-width (non-)joiner inside a word, by their
#: blocks: Arabic (and its supplements and presentation forms), Syriac,
#: N'Ko, the Brahmic scripts of India and Sri Lanka (Devanagari to Sinhala,
#: and their extensions), Myanmar, Khmer and Mongolian.
_JOINING_SCRIPTS = (
    (0x0600, 0x06FF), (0x0700, 0x074F), (0x0750, 0x077F), (0x07C0, 0x07FF),
    (0x0860, 0x086F), (0x0870, 0x08FF), (0x0900, 0x0DFF), (0x1000, 0x109F),
    (0x1780, 0x17FF), (0x1800, 0x18AF), (0x19E0, 0x19FF), (0x1CD0, 0x1CFF),
    (0xA8E0, 0xA8FF), (0xA9E0, 0xA9FF), (0xAA60, 0xAA7F), (0xFB50, 0xFDFF),
    (0xFE70, 0xFEFE), (0x10EC0, 0x10EFF), (0x111E0, 0x111FF), (0x1E900, 0x1E95F),
)  # fmt: skip

#: The variation selectors, and the selectors of an emoji's presentation.
_SELECTORS = ((0xFE00, 0xFE0F), (0xE0100, 0xE01EF))
_EMOJI_SELECTORS = "\ufe0e\ufe0f"
#: The Mongolian free variation selectors, used after a Mongolian letter.
_MONGOLIAN_SELECTORS = "\u180b\u180c\u180d\u180f"


def _within(code: int, ranges: tuple[tuple[int, int], ...]) -> bool:
    return any(low <= code <= high for low, high in ranges)


def _hidden(char: str) -> bool:
    """Whether *char* shows nothing: a format character of the Python's
    Unicode (``Cf``) or a default ignorable code point (`_DEFAULT_IGNORABLE`)."""
    return unicodedata.category(char) == "Cf" or _within(ord(char), _DEFAULT_IGNORABLE)


def _joining(char: str) -> bool:
    """Whether *char* is a letter or mark of a script that joins with a
    zero-width (non-)joiner."""
    return unicodedata.category(char)[0] in "LM" and _within(ord(char), _JOINING_SCRIPTS)


def _ideograph(char: str) -> bool:
    name = unicodedata.name(char, "")
    return name.startswith(("CJK UNIFIED IDEOGRAPH", "CJK COMPATIBILITY IDEOGRAPH"))


def _emoji_char(char: str) -> bool:
    """A symbol (``So``), or a character with an emoji style."""
    return unicodedata.category(char) == "So" or _within(ord(char), _EMOJI_VARIATION_BASES)


def _emoji_base(text: str, at: int) -> bool:
    """Whether the character at *at* begins an emoji's presentation: one
    with a standardized emoji variation sequence (`_EMOJI_VARIATION_BASES`),
    a symbol (``So``), or a keycap's digit, ``#`` or ``*`` before U+20E3."""
    char = text[at]
    if _emoji_char(char):
        return True
    return char in "#*0123456789" and text[at + 2 : at + 3] == "\u20e3"


def _needed(text: str, at: int) -> bool:
    """Whether the invisible character at *at* is one that ordinary text
    needs, and is kept as it is: a zero-width (non-)joiner between two
    letters of a script that uses it inside a word (a mark before it, as
    after an Indic virama), or, the joiner, between two emoji of one
    sequence (``👩‍💻``); a variation selector right after the character it
    selects a form of (an emoji's presentation, ``❤️``; an ideograph's
    variant; a Mongolian letter's), one only: a run of selectors after one
    character is the form text is hidden in; a Hangul filler inside a
    conjoining syllable. Anything else is shown as its escape."""
    char = text[at]
    before = text[at - 1] if at > 0 else ""
    after = text[at + 1] if at + 1 < len(text) else ""
    if char in "\u200c\u200d":
        if before and after and _joining(before) and _joining(after):
            return True
        if char == "\u200d" and before and after:
            back = at - 1
            while back > 0 and text[back] in _EMOJI_TAIL:
                back -= 1
            return _emoji_char(text[back]) and _emoji_char(after)
        return False
    if char == "\u115f":
        return 0x1160 <= ord(after or "\0") <= 0x11A7
    if char == "\u1160":
        return bool(before) and 0x1100 <= ord(before) <= 0x115F
    if not before or _hidden(before) and before not in _EMOJI_TAIL:
        return False
    if char in _EMOJI_SELECTORS and (
        _emoji_base(text, at - 1) or (before == "\u20e3")
    ):
        return True
    if _within(ord(char), _SELECTORS) and _ideograph(before):
        return True
    if char in _MONGOLIAN_SELECTORS and 0x1820 <= ord(before) <= 0x18AF:
        return True
    return False


def _shown(text: str) -> str:
    """Text of the model's, as the console shows it: each character a
    terminal would act on written as its escape (``\\x1b``), so that a
    question cannot move the cursor over the frame that says whose it is,
    nor write a prompt of wfpy's of its own, nor reach the terminal's other
    controls; and each character that shows nothing (`_hidden`: Unicode's
    format characters, ``Cf``, such as the zero-width space, the word
    joiner, the byte order mark, the soft hyphen, the interlinear
    annotations and the tag characters; and its other default ignorable
    code points, such as the variation selectors and the Hangul fillers),
    which can hide text inside a question, as its escape (``\\u200b``), but
    one that ordinary text needs where it stands (`_needed`). A tag
    character is shown as its escape inside a subdivision's flag too: it is
    the form text is hidden in."""
    shown: list[str] = []
    for at, char in enumerate(text):
        if _ACTED_ON.match(char) or (_hidden(char) and not _needed(text, at)):
            shown.append(char.encode("unicode_escape").decode("ascii"))
        else:
            shown.append(char)
    return "".join(shown)


def _read_line_with_timeout(timeout_ms: int, stop: QuestionStop | None = None) -> str | None:
    """Read one line from stdin, returning ``None`` on EOF or timeout.

    Uses ``select`` on POSIX so a slow human doesn't hang forever, beside the
    descriptor *stop* wakes (``ElicitationCancelled`` once it does); falls back
    to a blocking read where ``select`` on stdin is unavailable (e.g. Windows),
    which the run's stop cannot end.
    """

    wake = stop.wake_fd() if stop is not None else None
    if (timeout_ms and timeout_ms > 0) or wake is not None:
        try:
            import select

            watched: list[Any] = [sys.stdin] if wake is None else [sys.stdin, wake]
            bound = timeout_ms / 1000 if timeout_ms and timeout_ms > 0 else None
            ready, _, _ = select.select(watched, [], [], bound)
            if wake is not None and wake in ready:
                raise ElicitationCancelled(
                    "the run is stopping (Ctrl-C): the question was not answered"
                )
            if not ready:
                return None
        except (ImportError, OSError, ValueError):
            pass  # fall through to a plain blocking read
    line = sys.stdin.readline()
    if line == "":  # EOF
        return None
    return line


class SocketElicitationHandler:
    """A question put to whoever listens on a Unix socket: an IDE, a harness.

    THE WIRE FORMAT, one JSON object a line, the contract with the client:

    wfpy -> client   {"type": "question", "id": 1, "agent": "planner",
                      "model": "opus", "run_id": "...", "question": "...",
                      "context": "..." | null, "choices": ["Allow", "Reject"] | null,
                      "timeout_ms": 600000}
    client -> wfpy   {"id": 1, "answer": "Allow"}
                     {"id": 1, "declined": true, "reason": "..."}   (or no answer at all)

    An agent's permission request over ACP arrives the same way, with the tool
    call's title as the question and the agent's options as the choices. One
    connection serves the run; questions are serialized on it; a connection
    that cannot be made, closes, or answers with another id is a declined
    question, never a failed run.
    """

    def __init__(self, path: str) -> None:
        self.path = path
        self._sock: Any = None
        self._reader: Any = None
        self._next_id = 0

    def _connect(self) -> bool:
        if self._sock is not None:
            return True
        import socket

        try:
            sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            sock.connect(self.path)
        except OSError:
            return False
        self._sock = sock
        self._reader = sock.makefile("r", encoding="utf-8")
        return True

    def _close(self) -> None:
        try:
            if self._reader is not None:
                self._reader.close()
            if self._sock is not None:
                self._sock.close()
        except OSError:
            pass
        self._sock = None
        self._reader = None

    def __call__(self, req: ElicitationRequest) -> ElicitationResponse:
        import json

        with _console_lock:
            if req.stop is not None and req.stop.cancelled:
                raise ElicitationCancelled("the run is stopping (Ctrl-C): the question was not put")
            if not self._connect():
                return ElicitationResponse(answer=None, declined=True,
                                           reason=f"no listener on {self.path}")
            self._next_id += 1
            qid = self._next_id
            message = {
                "type": "question", "id": qid, "agent": req.agent_name, "model": req.model,
                "run_id": req.run_id, "question": req.question, "context": req.context,
                "choices": req.choices, "timeout_ms": req.timeout_ms,
            }
            if req.stop is not None:
                req.stop.watch(self._sock)
            try:
                self._sock.sendall((json.dumps(message) + "\n").encode("utf-8"))
                if req.timeout_ms and req.timeout_ms > 0:
                    self._sock.settimeout(req.timeout_ms / 1000)
                line = self._reader.readline()
            except OSError as exc:
                self._close()
                if req.stop is not None and req.stop.cancelled:
                    raise ElicitationCancelled(
                        "the run is stopping (Ctrl-C): the question was not answered"
                    ) from None
                return ElicitationResponse(answer=None, declined=True, reason=f"listener lost: {exc}")
            if req.stop is not None and req.stop.cancelled:
                # The run's stop shut the connection down: the listener did
                # not close it, and the question was not answered.
                self._close()
                raise ElicitationCancelled(
                    "the run is stopping (Ctrl-C): the question was not answered"
                )
            if not line:
                self._close()
                return ElicitationResponse(answer=None, declined=True, reason="listener closed")
            try:
                reply = json.loads(line)
            except ValueError:
                return ElicitationResponse(answer=None, declined=True, reason="reply was not JSON")
            if not isinstance(reply, dict) or reply.get("id") != qid:
                return ElicitationResponse(answer=None, declined=True, reason="reply to another question")
            if reply.get("declined") or reply.get("answer") is None:
                return ElicitationResponse(answer=None, declined=True,
                                           reason=str(reply.get("reason") or "declined"))
            return ElicitationResponse(answer=str(reply["answer"]))


def _is_interactive() -> bool:
    """Best-effort detection of a human at a terminal."""

    try:
        return bool(sys.stdin.isatty() and sys.stderr.isatty())
    except (AttributeError, ValueError):
        return False


def resolve_base_handler(plan_options: dict[str, Any]) -> ElicitationHandler | None:
    """Resolve the effective handler, or ``None`` for the non-interactive fallback."""

    explicit = plan_options.get("_elicitation_handler")
    if callable(explicit):
        return cast(ElicitationHandler, explicit)

    socket_path = str(plan_options.get("elicit_socket") or "").strip()
    if socket_path:
        handler = plan_options.get("_elicit_socket_handler")
        if handler is None:
            handler = SocketElicitationHandler(socket_path)
            plan_options["_elicit_socket_handler"] = handler
        return cast(ElicitationHandler, handler)

    interactive = plan_options.get("elicit_interactive")
    if interactive is None:
        interactive = _is_interactive()
    if interactive:
        return console_elicitation_handler
    return None


def build_elicit_closure(
    plan_options: dict[str, Any],
    *,
    agent_name: str,
    model: str = "",
    run_id: str = "",
    event_publish: Callable[[dict[str, Any]], None] | None = None,
) -> Callable[..., ElicitationResponse]:
    """Build the actor-scoped ``ask`` closure injected onto ``agent_options``.

    Mirrors the ``_wf_event_publish`` bridge in ``runner._step_agent``: the
    returned closure closes over this agent's identity and the run's event sink,
    emits ``agent.question.requested`` / ``agent.question.answered`` for
    observers, invokes the resolved handler (or the non-interactive fallback),
    and returns an :class:`ElicitationResponse`.
    """

    timeout_ms = int(plan_options.get("elicit_timeout_ms", 600_000) or 0)
    default_answer = plan_options.get("elicit_default")
    require = bool(plan_options.get("elicit_require", False))

    def ask(
        question: str,
        *,
        context: str | None = None,
        choices: list[str] | None = None,
    ) -> ElicitationResponse:
        req = ElicitationRequest(
            question=question,
            context=context,
            choices=choices,
            agent_name=agent_name,
            model=model,
            run_id=run_id,
            timeout_ms=timeout_ms,
        )
        if event_publish is not None:
            _safe_publish(
                event_publish,
                {
                    "type": "agent.question.requested",
                    "question": question,
                    "context": context,
                    "choices": choices,
                },
            )

        handler = resolve_base_handler(plan_options)
        if handler is not None:
            # The run's stop ends the wait (`QuestionStop`): its first Ctrl-C
            # cancels the run's requests, this question among them.
            stop = req.stop = QuestionStop()
            generations = plan_options.get("_wf_generations")
            if generations is not None:
                generations.add_cancel(id(stop), stop.cancel)
            try:
                resp = handler(req)
            except ElicitationCancelled as exc:
                _publish_answer(event_publish, declined=True, reason=str(exc))
                raise
            except ElicitationUnavailableError:
                raise
            except Exception as exc:  # noqa: BLE001 — a failing handler must not crash the run
                resp = ElicitationResponse(
                    answer=None, declined=True, reason=f"handler error: {exc}"
                )
            finally:
                if generations is not None:
                    generations.remove_cancel(id(stop))
                stop.close()
        elif default_answer is not None:
            resp = ElicitationResponse(answer=str(default_answer), reason="elicit_default")
        elif require:
            _publish_answer(event_publish, declined=True, reason="strict: no user available")
            raise ElicitationUnavailableError(
                f"Agent '{agent_name}' asked the user a question but the run is "
                "non-interactive and no elicitation handler is available "
                "(--elicit-require is set)."
            )
        else:
            resp = ElicitationResponse(
                answer=None,
                declined=True,
                reason="no user available (non-interactive run)",
            )

        _publish_answer(event_publish, declined=resp.declined, reason=resp.reason)
        return resp

    return ask


def _publish_answer(
    event_publish: Callable[[dict[str, Any]], None] | None,
    *,
    declined: bool,
    reason: str = "",
) -> None:
    # Note: the user's answer text is intentionally NOT broadcast — the run event
    # stream fans out to observers and replies may be sensitive. Only the
    # decline/answered status and reason are published.
    if event_publish is None:
        return
    _safe_publish(
        event_publish,
        {
            "type": "agent.question.answered",
            "declined": declined,
            "reason": reason,
            "answered": (not declined),
        },
    )


def _safe_publish(
    event_publish: Callable[[dict[str, Any]], None], event: dict[str, Any]
) -> None:
    try:
        event_publish(event)
    except Exception:  # noqa: BLE001 — observability must never break a run
        pass
