"""An engine's own look, asked by a check: ``wfpy models needed``, ``wfpy
models list --check`` and the check before a run (docs/proposals/engines.md,
"The note" and "The commands").

An engine that lists no files of its model may find it itself (`looks`). Its
look is somebody else's code, and runs in the model's own process of its host,
never in wfpy nor in the host. wfpy asks it only what its own note does not
answer (`_ready_notes`): a run whose models are all noted starts no host for
its check. A look that raises, that answers in another shape than the
contract's, or that is not over within `LOOK_S`, leaves its one model
unchecked, with the reason, and refuses nothing. A note goes where a look says
that the model is not here, at a check or at a load (`found_missing`)."""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy import _ready_notes
from wfpy._model_host import CLOCK_S

if TYPE_CHECKING:
    from wfpy._engines import Ask, Engine
    from wfpy._generation_runtime import Resolved
    from wfpy._model_host_client import HostSpec, ModelHostError
    from wfpy._secret_pairs import HeldBack
    from wfpy.connectors import LoraTable, ModelTable

#: The most a check waits for a look, in seconds; the host's
#: ``load_timeout_s`` where that is less. A look at a load has the load's.
LOOK_S = 180.0
#: The most an engine's ``discard`` may take, in seconds.
DISCARD_S = 180.0


def looks(table: ModelTable) -> bool:
    """Whether the engine of a table finds its model itself: it has a ``look``,
    and lists no files of this model, which are wfpy's to look for."""
    from wfpy._generation_runtime import listed_files

    if table.runs_on is None:
        return False  # a server's, or one whose engine cannot be used
    return "look" in table.runs_on.data["answers"] and not listed_files(table)


@dataclasses.dataclass
class Look:
    """What a check asks of an engine's look, of one model or one LoRA."""

    engine: Engine
    host: HostSpec
    #: The ``pull`` that asks it, but for the agents. With a ``key``, in the
    #: model's own process, warm for its first load.
    request: dict[str, Any]
    #: What the agents ask of the model (`_engines.Ask.said`). Added to as the
    #: agents are read.
    asks: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The table of the model or of the LoRA.
    table: ModelTable | LoraTable | None = None
    #: What the model is to make, whether it or a LoRA of it is looked for.
    makes: str = ""
    #: By whom the table's token goes (`_secret_pairs.token`): ``within``, the
    #: model a LoRA is for, or ``chosen``, a host the command line named.
    of: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: What is not here may be asked of the engine's hub too, with no weight
    #: fetched: what a run that may download it would refuse is known first.
    remote: bool = False
    #: The last time it was asked, no answer came: its host cannot start, its
    #: engine cannot be used, its look raised or was too long.
    failed: bool = False

    def ask(self, ask: Ask) -> None:
        self.asks.append(ask.said())

    @property
    def _what(self) -> str:
        return "lora" if self.request["kind"] == "lora" else "model"

    @property
    def _is_folder(self) -> bool:
        return Path(self.request["model"]).is_absolute()

    @property
    def fetches(self) -> bool:
        """Whether its engine can download it (``fetch``)."""
        return "fetch" in self.engine.data["answers"] and not self._is_folder

    @property
    def fix(self) -> list[str]:
        """What to do where nothing lets wfpy download it, a line each: its
        engine does not, or its token may not be sent (`held`)."""
        from wfpy._generation_runtime import not_downloaded

        assert self.table is not None
        if not self.fetches:
            return self.how_to_get_it()
        return self.held.lines(not_downloaded(self.table)) if self.held else []

    @property
    def held(self) -> HeldBack | None:
        """Why the token its table names may not be given to the engine
        (`_secret_pairs`); None where it may, where there is none, and for an
        engine that downloads nothing."""
        from wfpy._generation_runtime import token_held_back

        assert self.table is not None
        return token_held_back(self.table, self.host, **self.of) if self.fetches else None

    @property
    def of_the_hub(self) -> bool:
        """Whether what it looks for is the hub's (`Engine.of_the_hub`)."""
        return self.engine.of_the_hub

    def pull(self, download: bool, discard: bool = False) -> dict[str, Any]:
        """The ``pull`` of ``wfpy models pull``, in a process of its own: its
        engine's ``fetch`` where it is not here, or its ``discard``."""
        from wfpy._generation_runtime import _download_said

        assert self.table is not None
        return {
            **{key: value for key, value in self.request.items() if key != "key"},
            **_download_said(self.table, self.host, download and not discard, **self.of),
            **({"discard": True} if discard else {}),
        }

    def without_a_host(self) -> dict[str, Any] | None:
        """The state of the model as its note says it, where the note holds and
        answers every agent, or as its folder does that is not there, or the
        hub's cache (`never_fetched`); None where the look is to be asked."""
        from wfpy._models_needed import NOT_HERE

        if self._is_folder and not Path(self.request["model"]).is_dir():
            said = _state(NOT_HERE, "a folder that does not exist")
            return {**said, "fix": self.how_to_get_it()}
        noted = _ready_notes.read(self.question(), os.environ)
        if noted is None and (never := self.never_fetched()):
            return {**_state(NOT_HERE, never), "fix": self.fix}
        if noted is None or self._new(noted):
            return None
        return self._here(noted.file or noted.folder)

    def never_fetched(self) -> str:
        """Why it is not here, of what is the hub's and whose token is held
        back, where the hub's cache has nothing of it: no host is started for
        a refusal. "" for any other: its engine's look says it."""
        from wfpy._generation_runtime import _never_fetched

        if not self.of_the_hub or not self.held:
            return ""
        return _never_fetched(self.request["model"], self.host)

    def asked(self, generations: Any, sizes: bool = False) -> dict[str, Any]:
        """The state of the model as its engine's look says it, asked of its
        host: the fields of ``wfpy models list --check``, and ``misfits``, what
        a load would refuse of the agents. What it says is noted. With
        ``sizes`` (``wfpy models needed --sizes``) what its download would
        fetch is asked too. The caller holds a count of runs."""
        from wfpy import _models_needed
        from wfpy._model_host_client import REGISTRY, ModelHostError, ModelHostTimeout, pull

        question = self.question()
        noted = _ready_notes.read(question, os.environ)
        asks = self.asks if noted is None else self._new(noted)
        request = {**self.request, "asks": asks}
        if noted is not None and noted.folder:
            # It is here: what a load would refuse of the agents is asked alone.
            request["folder"] = noted.folder
            request["answered"] = [{"inputs": inputs} for inputs in noted.inputs()]
        if (self.remote or sizes) and self.fetches and not self.fix:
            request.update({"hubLook": True, "sizes": sizes})
        reply: dict[str, Any] = {}
        not_here: list[str] = []
        began = 0.0

        def on_event(event: dict[str, Any]) -> None:
            if event.get("event") == "looked" and event.get("why"):
                not_here.append(event["why"])

        def pulled() -> dict[str, Any]:
            nonlocal began
            host, _ = REGISTRY.host_for(self.host, generations)
            began = time.time() - CLOCK_S
            try:
                said, late = generations, self.late()
                reply.update(pull(host, request, on_event=on_event, generations=said, late=late))
            except ModelHostTimeout:
                if not not_here:
                    raise
                # Its look on this machine had answered. Its hub did not.
                reply.update(cached=False, reason=not_here[0], refusedUnread=(
                    f"the engine '{self.engine.name}' had no answer from its hub about the "
                    f"{self._named}, and wfpy stopped it after {self._most()[1]}"
                ))  # fmt: skip
            except ModelHostError as exc:
                if exc.code != "not-cached":
                    raise
                # Raised in place of returned: the same answer.
                reply.update(cached=False, reason=str(exc))
            return reply

        said = _models_needed.asked(pulled)
        self.failed = not reply
        refusals = reply.get("refusals") or []
        if said["state"] == "ready":
            said = self._here(reply.get("path"), reply.get("files") or 0)
            self._note(question, reply, asks, refusals, began)
        elif said["state"] == _models_needed.NOT_HERE:
            self.not_here()
            said.update({"fix": self.fix} if self.fix else {})
            said.update({k: reply[k] for k in ("filesTotal", "bytesTotal") if k in reply})
        elif (
            self.failed
            and said["state"] != "no-engine"  # it says what of the engine is missing
        ):
            # Whose code it was, where its process ended.
            said["reason"] = self._whose(said["reason"]).removesuffix(".")
        return {**said, "misfits": [self._refused(no) for no in refusals]}

    def _whose(self, said: str) -> str:
        """An error of a request, with whose word it is where it does not say."""
        if self.of_the_hub or f"'{self.engine.name}'" in said:
            return said
        its = f"This was the engine '{self.engine.name}'."
        if "\n" in said:  # its last line may be a command
            return f"{said}\n  {its}"
        return f"{said}{'' if said.endswith(('.', '!', '?')) else '.'} {its}"

    def say_whose(self, failed: Exception) -> None:
        """That of a ``pull`` that failed: the line names no engine else, as
        that of a run does."""
        failed.args = (self._whose(str(failed)),)

    def pulled(self, before: _ready_notes.Question, reply: dict[str, Any]) -> None:
        """What the look of a ``pull`` said, asked as ``before``: that the model
        is here is noted, with no agent's ask; that it is not takes the note
        away, which is of before."""
        if not reply.get("cached"):
            self.not_here()
        elif "lookedAt" in reply:
            self._note(before, reply, [], [], float(reply["lookedAt"]) - CLOCK_S)

    def not_here(self) -> None:
        """The model was found not to be here, whatever it was to make: no note
        of it says that it is."""
        for kind in {"", *self.engine.data["makes"]}:
            _ready_notes.drop(self.question(kind), os.environ)

    # What is asked ------------------------------------------------------

    def question(self, kind: str | None = None) -> _ready_notes.Question:
        """What is asked of this model, or of what it is to make as ``kind``: a
        video may need more files than a picture. A LoRA is asked for alone."""
        names = ("name", "model", "kind", "revision", "weightName")
        model = {name: self.request.get(name) for name in names}
        if kind is not None and self._what == "model":
            model["kind"] = kind
        return _ready_notes.question(
            engine_folder=str(self.engine.folder),
            what=self._what,
            model=model,
            table=self.request["table"],
            python=self.host.python,
            cache_env=self.engine.data["cache_env"],
            environ={**os.environ, **dict(self.host.env)},
        )

    def _new(self, noted: _ready_notes.Noted) -> list[dict[str, Any]]:
        """The asks the note does not answer. One of no agent asks what the
        model's load refuses whoever uses it, which any answered ask says."""
        if noted.asks and all(ask["agent"] is None for ask in self.asks):
            return []
        return noted.new(self.asks, self.engine.look_reads(self.makes))

    def late(self) -> tuple[float, str]:
        """The most a look may take, and what is said past it."""
        most, limit = self._most()
        return most, (
            f"the engine '{self.engine.name}' did not say whether the {self._named} is here, and "
            f"wfpy stopped it after {limit}"
        )

    def _most(self) -> tuple[float, str]:
        if self.host.load_timeout_s < LOOK_S:
            return self.host.load_timeout_s, self.host.limit("load_timeout_s")
        return LOOK_S, f"{LOOK_S:g} s"

    @property
    def _named(self) -> str:
        return f"{'LoRA' if self._what == 'lora' else 'model'} '{self.request['name']}'"

    # What it said -------------------------------------------------------

    def _here(self, path: Any, files: int = 0) -> dict[str, Any]:
        said = _state("ready", "a folder, loaded where it is" if self._is_folder else "")
        if files > _ready_notes.MOST_FILES:
            said["reason"] = (
                f"its engine named {files:,} files, and wfpy keeps {_ready_notes.MOST_FILES:,} at "
                "most, so it asks the engine again before each run"
            )
        return {**said, "path": path} if path else said

    def _note(
        self,
        question: _ready_notes.Question,
        reply: dict[str, Any],
        asks: list[dict[str, Any]],
        refusals: list[dict[str, Any]],
        began: float,
    ) -> None:
        """Note that the model is here by the files the look named, with the asks
        nothing was refused of. One that named none is asked again each time."""
        path = reply.get("path")
        files = list(reply.get("restsOn") or [])
        lora = self._what == "lora"
        if lora and path and files:
            files.append(path)
        refused = {no.get("agent") for no in refusals}
        _ready_notes.write(
            question,
            {"folder": None if lora else path, "file": path if lora else None, "files": files},
            [ask for ask in asks if None not in refused and ask["agent"] not in refused],
            self.engine.look_reads(self.makes),
            os.environ,
            began,
        )

    def _refused(self, no: dict[str, Any]) -> dict[str, Any]:
        """A refusal of the look as `_engines.misfits` says one, with whom it
        is about first, and ``message``, the sentence its load raises."""
        agent = no.get("agent")
        who = [ask["agent"] for ask in self.asks if ask["agent"] is not None]
        who = who if agent is None else [agent]
        reason = no.get("reason") or no.get("message") or ""
        fix = no.get("fix") or (
            f"Choose another {'LoRA' if self._what == 'lora' else 'model'}."
            if agent is None
            else f"Change what '{agent}' asks for, or choose another model for it."
        )
        head = whom(who, self._named, " as it is set up", no.get("head"))
        return {
            "kind": no.get("kind") or "engine", "agent": agent, "model": self.request["name"],
            "reason": f"{head} {reason}".rstrip(), "fix": fix, "command": no.get("command"),
            "check": no.get("check"), "detail": no.get("detail"),
            "message": no.get("message") or " ".join(t for t in (reason, no.get("fix")) if t),
        }  # fmt: skip

    def how_to_get_it(self) -> list[str]:
        """What to do for a model that is not here, and that its engine finds
        and does not download."""
        from wfpy._engines import _shown

        if self._is_folder:
            table = f"[{self._what}s.{self.request['name']}]"
            return [
                f"Put what is missing in {_shown(self.request['model'])}, or give {table} another "
                "folder."
            ]
        said = f"wfpy cannot download it: the engine '{self.engine.name}' keeps its own files."
        readme = Path(self.engine.folder) / "README.md"
        if readme.is_file():
            return [f"{said} How to get them is in {_shown(readme)}."]
        return [f"{said} Its author can say how to get them."]


def whom(agents: list[str], what: str, how: str, head: str | None = None) -> str:
    """Who is refused, the first words of a refusal: the agents, or where none
    is named ``what`` they would use (or ``head``)."""
    if not agents:
        return head or f"The {what} cannot load{how}."
    named = ", ".join(f"'{agent}'" for agent in agents)
    return f"Agent{'s' if len(agents) > 1 else ''} {named} cannot use the {what}."


def _state(state: str, reason: str) -> dict[str, Any]:
    ready = state == "ready"
    return {"state": state, "ready": ready, "cached": ready, "reason": reason}


# ── What to look for ──────────────────────────────────────────────────────


def of_model(resolved: Resolved, load: dict[str, Any]) -> Look:
    """The look for a model, of the ``load`` request that would load it."""
    from wfpy._engines import engine_of
    from wfpy._generation_runtime import _download_said

    table, engine = resolved.model, engine_of(resolved.model)
    request = {
        "op": "pull",
        **{key: load[key] for key in ("key", "name", "model", "kind")},
        "engine": engine.host_said(str(load["model"])),
        "table": load["table"],
        **_download_said(table, resolved.host, False),
    }
    return Look(engine, resolved.host, request, table=table, makes=load["kind"])


def of_lora(resolved: Resolved, load: dict[str, Any], lora: LoraTable) -> Look:
    """The look for a LoRA of that model's, in the model's own process."""
    from wfpy._generation_runtime import _download_said, _lora_id

    look = of_model(resolved, load)
    look.table, look.of = lora, {"within": resolved.model}
    look.request.update(
        kind="lora",
        name=lora.name,
        model=_lora_id(lora),
        revision=lora.revision,
        weightName=lora.weight_name,
        **_download_said(lora, resolved.host, False, within=resolved.model),
    )
    return look


def of_a_hub_lora(host: HostSpec, lora: LoraTable, **of: Any) -> Look:
    """The look for a LoRA in the hub's cache of a host, whichever model it is
    for: it is the driver's. ``of`` is what ``_secret_pairs.token`` takes of
    it: the command line named the host (``chosen``), or the model (``within``)."""
    from wfpy._engines import default_engine
    from wfpy._generation_runtime import _download_said, _lora_id

    engine, model = default_engine(host), _lora_id(lora)
    request = {
        "op": "pull",
        "engine": engine.host_said(model),
        "kind": "lora",
        "name": lora.name,
        "model": model,
        "table": {},
        "revision": lora.revision,
        "weightName": lora.weight_name,
        **_download_said(lora, host, False, **of),
    }
    return Look(engine, host, request, table=lora, of=of)


def of_table(
    name: str, workspace: str, revision: str | None = None, variant: str | None = None
) -> Look:
    """The look for the model of a table that no agent is named with (``wfpy
    models list --check``, ``wfpy models pull``, whose ``revision`` and
    ``variant`` come before the table's): one ask, of no agent. Its process
    ends with it."""
    import types

    from wfpy._engines import engine_of
    from wfpy._generation_runtime import load_request, resolve

    resolved = resolve(types.SimpleNamespace(model=name), {"source_path": workspace})
    table = resolved.model
    makes = list(engine_of(table).data["makes"])
    # What it is to make is the agent's to say: known where there is one thing.
    kind = makes[0] if len(makes) == 1 else ""
    revision = revision or table.revision
    variant = variant or table.variant
    look = of_model(resolved, load_request(resolved, kind, revision, variant, False))
    del look.request["key"]
    look.asks = [{"agent": None, "inputs": [], "options": {}}]
    return look


def found_missing(
    exc: ModelHostError,
    resolved: Resolved,
    load: dict[str, Any],
    loras: list[LoraTable],
) -> list[str]:
    """What to do about ``exc``, which its host answered to a load or to a
    generation, where it says that a model or a LoRA that wfpy cannot download
    is not here; nothing otherwise. The note of what was not here goes, and of a model that its look
    refused, so that the next check asks the engine again."""
    if not looks(resolved.model) or not (exc.looked or exc.code == "not-cached"):
        return []
    of = [of_lora(resolved, load, lora) for lora in loras if exc.lora in (None, lora.name)]
    if exc.lora is None or not of:
        of.insert(0, of_model(resolved, load))
    for look in of:
        look.not_here()
    ours = exc.code != "not-cached" or of[0].fetches
    return [] if ours else of[0].how_to_get_it()


__all__ = ["LOOK_S", "Look", "found_missing", "looks", "of_a_hub_lora", "of_lora", "of_model",
           "of_table", "whom"]  # fmt: skip
