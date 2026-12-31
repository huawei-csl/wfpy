"""What a failed generation says in fields, beside its line.

An editor offers what mends a failure (a button that fetches the model, the
line that installs a package, the page of a gated model). It read that out of
wfpy's sentence, by its words, and went blind when the sentence changed. So
one object, `FailedGeneration`, holds the parts of a failure, and both are
made of it: the line a person reads (`FailedGeneration.line`) and the fields
(`FailedGeneration.fields`). Nothing else words a failure of a generation.

The same fields go wherever the line does while a run is watched and after
it: the run's record (its ``error``, ``error.cause`` and each of
``error.firingsFailedOrStopped``) and the firing's ``agent.message.end``, all
by `fields_of`. ``docs/model-downloads.md`` has their table.

A field says what its part of the line says, word for word. Neither holds a
token: its value is masked before both are made (`HostText`). The variable
that holds one is named, since the person has to set it.
"""

from __future__ import annotations

import copy
import dataclasses
import urllib.parse
from collections.abc import Callable, Iterable, Mapping
from typing import TYPE_CHECKING, Any

from wfpy._agent_text import in_one_line, visible

if TYPE_CHECKING:
    from wfpy._model_host import InParts

#: The most of a field's text, which keeps its start and its end; the host
#: cuts a message there too (``_model_host.MAX_ERROR_CHARS``).
MOST_CHARS = 4000
MOST_PACKAGES = 50
#: The most of one, which may be an address: what the host takes as one is no
#: longer (``_model_host._is_a_package``).
MOST_PACKAGE_CHARS = 1000
#: The most of a code, and of a LoRA's name.
MOST_NAME_CHARS = 200

#: The fields that are sentences: cut where they are too long.
_SENTENCES = ("reason", "fix", "detail")
#: Those a program uses as they are: left out where they are too long, or
#: hold a control character, which no command, address or name of wfpy's does.
_WHOLE = ("command", "case", "page", "address", "file")
#: Those of them that a browser opens.
_ADDRESSES = ("page", "address")


def _sentence(text: str) -> str:
    text = visible(text.strip())
    if len(text) > MOST_CHARS:
        half = MOST_CHARS // 2
        text = f"{text[:half]} [cut] {text[-half:]}"
    return text


def _whole(name: str, text: str, most: int = MOST_CHARS) -> str | None:
    """``text`` where a program can use it as it is, else None."""
    if not text.strip() or len(text) > most or in_one_line(text) != text:
        return None
    return text if name not in _ADDRESSES or _of_the_web(text) else None


def _of_the_web(address: str) -> bool:
    try:
        return urllib.parse.urlsplit(address).scheme in ("http", "https")
    except ValueError:
        return False


def _name(text: str) -> str:
    """A code or a name that a host gave, in one line and bounded."""
    return in_one_line(text)[:MOST_NAME_CHARS]


def _bounded(said: Mapping[str, Any]) -> dict[str, Any]:
    """The parts of a failure, each held to its bound; one with nothing in it
    is left out."""
    held: dict[str, Any] = dict(said)
    for name in _SENTENCES:
        if name in held:
            held[name] = _sentence(str(held[name])) or None
    for name in _WHOLE:
        if held.get(name) is not None:
            held[name] = _whole(name, str(held[name]))
    if "packages" in held:
        named = [_whole("packages", str(p), MOST_PACKAGE_CHARS) for p in held["packages"] or []]
        held["packages"] = [name for name in named if name][:MOST_PACKAGES] or None
    if held.get("python"):
        python = {key: _whole(key, str(value)) for key, value in held["python"].items()}
        held["python"] = {key: value or "" for key, value in python.items()}
    return {name: value for name, value in held.items() if value is not None}


def parts_read(given: Any, masked: Callable[[str], str]) -> dict[str, Any]:
    """The ``parts`` of a host's error, each held to its type and ``masked``
    as the message is: what a process of another interpreter said. An empty
    one is none."""
    if not isinstance(given, dict):
        return {}
    read: dict[str, Any] = {
        name: masked(given[name])
        for name in (*_SENTENCES, *_WHOLE)
        if isinstance(given.get(name), str) and given[name].strip()
    }
    packages, python = given.get("packages"), given.get("python")
    if isinstance(packages, list):
        read["packages"] = [masked(p) for p in packages if isinstance(p, str)]
    if isinstance(python, dict):
        own = {key: python.get(key) for key in ("path", "version")}
        read["python"] = {
            key: masked(value) if isinstance(value, str) else "" for key, value in own.items()
        }
    return read


@dataclasses.dataclass(frozen=True)
class FailedGeneration:
    """Why an agent's generation failed, and on what."""

    instance: str
    #: What went wrong, as the line says it: a host's message without what it
    #: has before its reason, or wfpy's own sentence in its pieces.
    said: str | InParts
    #: Each None where the firing failed before it was known.
    engine: str | None = None
    #: ``name``, ``id`` and ``revision``.
    model: Mapping[str, Any] | None = None
    host: str | None = None
    code: str | None = None
    #: ``name`` and ``id``, of the LoRA the failure is of.
    lora: Mapping[str, Any] | None = None
    #: The fields the host made of its message (`parts_read`), or wfpy here.
    parts: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    engine_code: str | None = None
    #: Whether the line says behind the reason which engine, model and host it
    #: was: not where the reason is wfpy's own sentence, about them, an input
    #: or a setting.
    says_which: bool = True
    #: Where the model ran, for one that is on no host: an image server's.
    ran_on: str = ""
    #: What the host's message had before its reason: how it names the model
    #: and the LoRA, and its interpreter.
    model_label: str = ""
    lora_label: str = ""
    interpreter: str = ""
    released: bool = False

    def line(self) -> str:
        """What a person reads: the agent, the reason, which engine, model
        and host it was, and what wfpy did about it. The reason is first
        because a row and a notification of an IDE show the first 65
        characters or so."""
        said = str(self.said)
        if not self.says_which or self.model is None:
            named = said.startswith(f"Agent '{self.instance}' ")
            return said if named else f"{self.instance}: {said}"
        model = f"the model '{self.model['name']}'"
        if self.model_label:
            model += f" ({self.model_label})"
        if self.lora is not None and self.lora_label:
            model += f" and the LoRA '{self.lora['name']}' ({self.lora_label})"
        on = self.ran_on or f"the host '{self.host}'{self.interpreter}"
        which = f"This was the engine '{self.engine}' with {model}, on {on}."
        if self.released:
            which += " The model was unloaded, and loads again at its next use."
        if "\n" in said:  # its last line may be a command, or the end of a log
            return f"{self.instance}: {said}\n  {which}"
        return f"{self.instance}: {said}{'' if said.endswith(('.', '!', '?')) else '.'} {which}"

    def masked(self, mask: Callable[[Any], Any]) -> FailedGeneration:
        """The same, each text of a server's or of a setting given to ``mask``."""
        said, model = self.said, mask(dict(self.model)) if self.model is not None else None
        if isinstance(said, str):
            said = mask(said)
        else:
            pieces = ((of, mask(text)) for of, text in said.pieces)
            said = type(said)(*pieces, **mask(said.facts))
        return dataclasses.replace(self, said=said, model=model, ran_on=mask(self.ran_on))

    def fields(self) -> dict[str, Any]:
        """The same in fields, each left out where nothing is known of it."""
        own = {"reason": self.said} if isinstance(self.said, str) else self.said.fields()
        said = _bounded({**own, **self.parts})
        fields = {
            "code": _name(self.code) if self.code else None,
            "engineCode": _name(self.engine_code) if self.engine_code else None,
            "engine": self.engine,
            "model": dict(self.model) if self.model is not None else None,
            "lora": {k: _name(str(v)) for k, v in self.lora.items()} if self.lora else None,
            "host": self.host,
            **said,
        }
        return {name: value for name, value in fields.items() if value is not None}


def in_parts(refusals: Iterable[Mapping[str, Any]]) -> InParts:
    """wfpy's own refusals as one failure says them: each a ``reason`` and,
    below it, a line each, what to do, a ``command`` that is not in it, and
    the ``detail``."""
    from wfpy._model_host import InParts

    pieces: list[tuple[str, str]] = []
    command = None
    for refusal in refusals:
        pieces.append(("reason", ("\n" if pieces else "") + str(refusal["reason"])))
        fix, its_command = str(refusal.get("fix") or ""), refusal.get("command")
        pieces += [("fix", f"\n  {line}") for line in fix.splitlines()]
        if its_command and its_command not in fix:
            pieces.append(("", f"\n  {its_command}"))
        if refusal.get("detail"):
            pieces += [("", "\n  Detail: "), ("detail", str(refusal["detail"]))]
        command = command or its_command
    return InParts(*pieces, command=command)


def saying(error: Exception, failure: FailedGeneration) -> Exception:
    """``error`` again with the line of ``failure``, which it keeps: of the
    same type, which says who it is told to
    (``_validation_runtime.told_to_the_person``), but where the type words
    its text itself (``KeyError``, ``OSError``)."""
    line = failure.line()
    try:
        said = copy.copy(error)
        said.args = (line,)
        same = str(said) == line
    except Exception:  # noqa: BLE001 - a class made of more than its text
        same = False
    if not same:
        said = RuntimeError(line)
    said.failure = failure  # type: ignore[attr-defined]
    said.__cause__ = error
    return said


def fields_of(error: BaseException) -> dict[str, Any]:
    """The fields of ``error``, for a record or an event that has its line:
    those of a failed generation, or of a refusal in plain words
    (``connectors.Told``); the place in the source of a firing that broke a
    rule of its node, of which the line has the file's name alone; none for
    any other error."""
    from wfpy._node_rules import NodeRuleBroken
    from wfpy.connectors import Told

    if isinstance(error, NodeRuleBroken):
        return {"location": dict(zip(("file", "line"), error.at))} if error.at else {}

    failure = getattr(error, "failure", None)
    if isinstance(failure, FailedGeneration):
        return failure.fields()
    if not isinstance(error, Told):
        return {}
    said = {"reason": error.reason, "fix": error.fix, "detail": error.detail}
    said = {name: text for name, text in said.items() if text}
    return _bounded({**said, "command": error.command})
