"""An engine's own look, asked by a check: ``wfpy models needed``, ``wfpy
models list --check`` and the check before a run (docs/proposals/engines.md,
"The note" and "The commands").

An engine that lists no files of its model may find it itself (`looks`). Its
look is somebody else's code, and runs in the model's own process of its host,
never in wfpy nor in the host. wfpy asks it only what its own note does not
answer (`_ready_notes`): a run whose models are all noted starts no host for
its check. A look that raises, that answers in another shape than the
contract's, or that is not over within `LOOK_S`, leaves its one model
unchecked, with the reason, and refuses nothing."""

from __future__ import annotations

import dataclasses
import os
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

from wfpy import _ready_notes

if TYPE_CHECKING:
    from wfpy._engines import Ask, Engine
    from wfpy._generation_runtime import Resolved
    from wfpy._model_host_client import HostSpec
    from wfpy.connectors import LoraTable, ModelTable

#: The most a check waits for a look, in seconds; the host's
#: ``load_timeout_s`` where that is less. A look at a load has the load's.
LOOK_S = 180.0
#: The most an engine's ``discard`` may take, in seconds.
DISCARD_S = 180.0
#: A file's time is written by a clock that may be this late, in seconds.
CLOCK_S = 0.01


def looks(table: ModelTable) -> bool:
    """Whether the engine of a table finds its model itself: it has a ``look``,
    and lists no files of this model, which are wfpy's to look for."""
    from wfpy._generation_runtime import listed_files

    engine = table.runs_on
    return engine is not None and "look" in engine.data["answers"] and not listed_files(table)


@dataclasses.dataclass
class Look:
    """What a check asks of an engine's look, of one model or one LoRA."""

    engine: Engine
    host: HostSpec
    #: The ``pull`` that asks it, but for the agents. With a ``key``, in the
    #: model's own process, warm for its first load.
    request: dict[str, Any]
    #: What the agents ask of the model (`_engines.Ask.said`), each with its
    #: ``kind``, which the note keeps. Added to as the agents are read.
    asks: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The table of the model or of the LoRA.
    table: ModelTable | LoraTable | None = None
    #: What is not here may be asked of the engine's hub too, with no weight
    #: fetched: what a run that may download it would refuse is known first.
    remote: bool = False

    def ask(self, ask: Ask) -> None:
        self.asks.append({**ask.said(), "kind": ask.kind})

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
        engine does not, or its token may go to no one
        (`_generation_runtime.token_fault`)."""
        from wfpy._generation_runtime import token_fault

        assert self.table is not None
        if not self.fetches:
            return self._how_to_get_it()
        return token_fault(self.table, self.host, self.engine)

    def pull(self, download: bool, discard: bool = False) -> dict[str, Any]:
        """The ``pull`` of ``wfpy models pull``, in a process of its own: its
        engine's ``fetch`` where it is not here, or its ``discard``."""
        from wfpy._generation_runtime import _download_said

        assert self.table is not None
        return {
            **{key: value for key, value in self.request.items() if key != "key"},
            **_download_said(self.table, self.host, download and not discard, self.engine),
            **({"discard": True} if discard else {}),
        }

    def without_a_host(self) -> dict[str, Any] | None:
        """The state of the model as its note says it, where the note holds and
        answers every agent, or as its folder does that is not there; None
        where the look is to be asked."""
        from wfpy._models_needed import NOT_HERE

        if self._is_folder and not Path(self.request["model"]).is_dir():
            said = _state(NOT_HERE, "a folder that does not exist")
            return {**said, "fix": self._how_to_get_it()}
        noted = _ready_notes.read(self._question(), os.environ)
        if noted is None or self._new(noted):
            return None
        return self._here(noted.file or noted.folder)

    def asked(self, generations: Any, sizes: bool = False) -> dict[str, Any]:
        """The state of the model as its engine's look says it, asked of its
        host: the fields of ``wfpy models list --check``, and ``misfits``, what
        a load would refuse of the agents. What it says is noted. With
        ``sizes`` (``wfpy models needed --sizes``) what its download would
        fetch is asked too. The caller holds a count of runs."""
        from wfpy import _models_needed
        from wfpy._model_host_client import REGISTRY, ModelHostError, pull

        question = self._question()
        noted = _ready_notes.read(question, os.environ)
        asks = self.asks if noted is None else self._new(noted)
        request = {
            **self.request,
            "asks": [{k: v for k, v in ask.items() if k != "kind"} for ask in asks],
        }
        if noted is not None and noted.folder and noted.made(self.request["kind"]):
            # It is here, for what it is to make: what a load would refuse of
            # the agents is asked alone.
            request["folder"] = noted.folder
        if (self.remote or sizes) and self.fetches and not self.fix:
            request["hubLook"] = True
        reply: dict[str, Any] = {}
        began = 0.0

        def pulled() -> dict[str, Any]:
            nonlocal began
            host, _ = REGISTRY.host_for(self.host, generations)
            began = time.time() - CLOCK_S
            try:
                reply.update(pull(host, request, generations=generations, late=self._late()))
            except ModelHostError as exc:
                if exc.code != "not-cached":
                    raise
                # Raised in place of returned: the same answer.
                reply.update(cached=False, reason=str(exc))
            return reply

        said = _models_needed.asked(pulled)
        refusals = reply.get("refusals") or []
        if said["state"] == "ready":
            said = self._here(reply.get("path"))
            self._note(question, noted, reply, asks, refusals, began)
        elif said["state"] == _models_needed.NOT_HERE:
            _ready_notes.drop(question, os.environ)
            said.update({"fix": self.fix} if self.fix else {})
            said.update({k: reply[k] for k in ("filesTotal", "bytesTotal") if k in reply})
        return {**said, "misfits": [self._refused(no) for no in refusals]}

    # What is asked ------------------------------------------------------

    def _question(self) -> _ready_notes.Question:
        names = ("name", "model", "revision", "weightName")
        return _ready_notes.question(
            engine_folder=str(self.engine.folder),
            what=self._what,
            model={name: self.request.get(name) for name in names},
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
        return noted.new(self.asks, self.engine.data["look_reads"])

    def _late(self) -> tuple[float, str]:
        """The most the look may take, and what is said past it."""
        most, limit = LOOK_S, f"{LOOK_S:g} s"
        if self.host.load_timeout_s < most:
            most, limit = self.host.load_timeout_s, self.host.limit("load_timeout_s")
        return most, (
            f"the engine '{self.engine.name}' did not say whether the {self._named} is here "
            f"within {limit}"
        )

    @property
    def _named(self) -> str:
        return f"{'LoRA' if self._what == 'lora' else 'model'} '{self.request['name']}'"

    # What it said -------------------------------------------------------

    def _here(self, path: Any) -> dict[str, Any]:
        said = _state("ready", "a folder, loaded where it is" if self._is_folder else "")
        return {**said, "path": path} if path else said

    def _note(
        self,
        question: _ready_notes.Question,
        noted: _ready_notes.Noted | None,
        reply: dict[str, Any],
        asks: list[dict[str, Any]],
        refusals: list[dict[str, Any]],
        began: float,
    ) -> None:
        """Note that the model is here, with the asks nothing was refused of."""
        path = reply.get("path")
        files = list(reply.get("restsOn") or [])
        if not files and noted is not None:
            files = list(noted.paths)
        lora = self._what == "lora"
        if lora and path and files:
            files.append(path)
        refused = {no.get("agent") for no in refusals}
        _ready_notes.write(
            question,
            {"folder": None if lora else path, "file": path if lora else None, "files": files},
            [ask for ask in asks if None not in refused and ask["agent"] not in refused],
            self.engine.data["look_reads"],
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
        if who:
            named = ", ".join(f"'{each}'" for each in who)
            head = f"Agent{'s' if len(who) > 1 else ''} {named} cannot use the {self._named}."
        else:
            head = f"The {self._named} cannot load as it is set up."
        return {
            "kind": no.get("kind") or "engine", "agent": agent, "model": self.request["name"],
            "reason": f"{head} {reason}".rstrip(), "fix": fix, "command": no.get("command"),
            "check": no.get("check"), "detail": no.get("detail"),
            "message": no.get("message") or " ".join(t for t in (reason, no.get("fix")) if t),
        }  # fmt: skip

    def _how_to_get_it(self) -> list[str]:
        """What to do for a model that is not here, and that its engine finds
        and does not download."""
        from wfpy._engines import _shown

        if self._is_folder:
            return [
                f"Put what is missing in {_shown(self.request['model'])}, or give "
                f"[models.{self.request['name']}] another folder."
            ]
        said = f"wfpy cannot download it: the engine '{self.engine.name}' keeps its own files."
        readme = Path(self.engine.folder) / "README.md"
        if readme.is_file():
            return [f"{said} How to get them is in {_shown(readme)}."]
        return [f"{said} Its author can say how to get them."]


def _state(state: str, reason: str) -> dict[str, Any]:
    ready = state == "ready"
    return {"state": state, "ready": ready, "cached": ready, "reason": reason}


# ── What to look for ──────────────────────────────────────────────────────


def of_model(resolved: Resolved, load: dict[str, Any]) -> Look:
    """The look for a model, of the ``load`` request that would load it."""
    from wfpy._generation_runtime import _download_said

    engine = resolved.model.runs_on
    assert engine is not None
    keys = ("key", "engine", "name", "model", "kind", "table")
    request = {
        "op": "pull",
        **{key: load[key] for key in keys},
        **_download_said(resolved.model, resolved.host, False),
    }
    return Look(engine, resolved.host, request, table=resolved.model)


def of_lora(resolved: Resolved, load: dict[str, Any], lora: LoraTable) -> Look:
    """The look for a LoRA of that model's, in the model's own process."""
    from wfpy._generation_runtime import _download_said, _lora_id

    look = of_model(resolved, load)
    look.table = lora
    look.request.update(
        kind="lora",
        name=lora.name,
        model=_lora_id(lora),
        revision=lora.revision,
        weightName=lora.weight_name,
        **_download_said(lora, resolved.host, False, look.engine),
    )
    return look


def of_table(name: str, workspace: str, revision: str | None = None) -> Look:
    """The look for the model of a table that no agent is named with (``wfpy
    models list --check``, ``wfpy models pull``): one ask, of no agent. Its
    process ends with it."""
    import types

    from wfpy._generation_runtime import load_request, resolve

    resolved = resolve(types.SimpleNamespace(model=name), {"source_path": workspace})
    assert resolved.model.runs_on is not None
    makes = list(resolved.model.runs_on.data["makes"])
    # What it is to make is the agent's to say: known where there is one thing.
    kind = makes[0] if len(makes) == 1 else ""
    look = of_model(resolved, load_request(resolved, kind, revision, None, False))
    del look.request["key"]
    look.asks = [{"agent": None, "inputs": [], "options": {}, "kind": kind}]
    return look


__all__ = ["LOOK_S", "Look", "looks", "of_lora", "of_model", "of_table"]
