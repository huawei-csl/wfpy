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

No field names the variable that holds a token, nor holds a token; the line
names the variable, since the person has to set it.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

from wfpy._agent_text import secret_name

if TYPE_CHECKING:
    from wfpy._model_host import InParts

#: The most of a field's text, which keeps its start and its end; the host
#: cuts a message there too (``_model_host.MAX_ERROR_CHARS``).
MOST_CHARS = 4000
MOST_PACKAGES = 50

#: The fields that are sentences: cut where they are too long.
_SENTENCES = ("reason", "fix", "detail")
#: Those a program uses as they are: left out where they are too long.
_WHOLE = ("command", "case", "page", "address", "file")

#: A word of a sentence that may name a variable, as written or as the mask
#: of a secret (`AgentText`: ``<HF_TOKEN>``).
_WORD = re.compile(r"<\w+>|\w+")
_VARIABLE = re.compile(r"[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+")


def _without_variables(text: str, variables: frozenset[str]) -> str:
    """``text`` with ``...`` for each variable that holds a token: those of
    ``variables``, and any whose name says it does."""

    def shown(word: re.Match[str]) -> str:
        said = word.group()
        name = said.strip("<>")
        looks = said != name or _VARIABLE.fullmatch(name) is not None
        return "..." if name in variables or (looks and secret_name(name)) else said

    return _WORD.sub(shown, text)


def _sentence(text: str, variables: frozenset[str] = frozenset()) -> str:
    text = _without_variables(text.strip(), variables)
    if len(text) > MOST_CHARS:
        half = MOST_CHARS // 2
        text = f"{text[:half]} [cut] {text[-half:]}"
    return text


def parts_read(given: Any, masked: Callable[[str], str]) -> dict[str, Any]:
    """The ``parts`` of a host's error, each held to its type and ``masked``
    as the message is: what a process of another interpreter said."""
    if not isinstance(given, dict):
        return {}
    read: dict[str, Any] = {
        name: masked(given[name])
        for name in (*_SENTENCES, *_WHOLE)
        if isinstance(given.get(name), str)
    }
    packages, python = given.get("packages"), given.get("python")
    if isinstance(packages, list):
        read["packages"] = [masked(p) for p in packages if isinstance(p, str)]
    if isinstance(python, dict):
        read["python"] = {key: masked(str(python.get(key) or "")) for key in ("path", "version")}
    return read


@dataclasses.dataclass(frozen=True)
class FailedGeneration:
    """Why an agent's generation failed, and on what."""

    instance: str
    #: What went wrong, as the line says it: a host's message without what it
    #: has before its reason, or wfpy's own sentence in its pieces.
    said: str | InParts
    engine: str
    #: ``name``, ``id`` and ``revision``.
    model: Mapping[str, Any]
    host: str
    code: str | None = None
    #: ``name`` and ``id``, of the LoRA the failure is of.
    lora: Mapping[str, Any] | None = None
    #: The fields the host made of its message (`parts_read`), or wfpy here.
    parts: Mapping[str, Any] = dataclasses.field(default_factory=dict)
    engine_code: str | None = None
    #: Whether the line says behind the reason which engine, model and host it
    #: was: not where the reason is wfpy's own sentence about them.
    says_which: bool = True
    #: What the host's message had before its reason: how it names the model
    #: and the LoRA, and its interpreter.
    model_label: str = ""
    lora_label: str = ""
    interpreter: str = ""
    released: bool = False
    #: The variables that hold a token, which no field names.
    variables: frozenset[str] = frozenset()

    def line(self) -> str:
        """What a person reads: the agent, the reason, which engine, model
        and host it was, and what wfpy did about it. The reason is first
        because a row and a notification of an IDE show the first 65
        characters or so."""
        said = str(self.said)
        if not self.says_which:
            return f"{self.instance}: {said}"
        model = f"the model '{self.model['name']}'"
        if self.model_label:
            model += f" ({self.model_label})"
        if self.lora is not None and self.lora_label:
            model += f" and the LoRA '{self.lora['name']}' ({self.lora_label})"
        on = f"the host '{self.host}'{self.interpreter}"
        which = f"This was the engine '{self.engine}' with {model}, on {on}."
        if self.released:
            which += " The model was unloaded, and loads again at its next use."
        if "\n" in said:  # its last line may be a command, or the end of a log
            return f"{self.instance}: {said}\n  {which}"
        return f"{self.instance}: {said}{'' if said.endswith(('.', '!', '?')) else '.'} {which}"

    def fields(self) -> dict[str, Any]:
        """The same in fields, each left out where nothing is known of it."""
        own = {"reason": self.said} if isinstance(self.said, str) else self.said.fields()
        said: dict[str, Any] = {**own, **self.parts}
        for name in _SENTENCES:
            if said.get(name):
                said[name] = _sentence(str(said[name]), self.variables)
        for name in _WHOLE:
            if len(str(said.get(name) or "")) > MOST_CHARS:
                del said[name]
        if "packages" in said:
            said["packages"] = list(said["packages"])[:MOST_PACKAGES]
        fields = {
            "code": self.code,
            "engineCode": self.engine_code,
            "engine": self.engine,
            "model": dict(self.model),
            "lora": dict(self.lora) if self.lora is not None else None,
            "host": self.host,
            **said,
        }
        return {name: value for name, value in fields.items() if value is not None}


def fields_of(error: BaseException) -> dict[str, Any]:
    """The fields of ``error``, for a record or an event that has its line:
    those of a failed generation, or of a refusal in plain words
    (``connectors.Told``); none for any other error."""
    from wfpy.connectors import Told

    failure = getattr(error, "failure", None)
    if isinstance(failure, FailedGeneration):
        return failure.fields()
    if not isinstance(error, Told):
        return {}
    said = {"reason": error.reason, "fix": error.fix, "detail": error.detail}
    fields: dict[str, Any] = {name: _sentence(text) for name, text in said.items() if text}
    if error.command and len(error.command) <= MOST_CHARS:
        fields["command"] = error.command
    return fields
