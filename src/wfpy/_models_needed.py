"""What a workflow needs that is not on this machine: the models and LoRAs
its ``local`` generation agents name, at every depth, each checked as
``wfpy models list --check`` checks one.

Read by ``wfpy models needed`` (its JSON is the contract of
``docs/model-downloads.md``) and by ``run()`` before the run starts: a run
that needs a model or a LoRA that is not in its host's cache, and that it
may not download, is refused there (`ModelsMissing`), before its folder is
made, with the command that fetches each; ``allow_missing_models`` runs it
anyway, and the refusal at the firing (`_generation_runtime._not_cached`)
stays for what no check before the run can know.

A check that could not be made (no host starts, its host has not the
engine's libraries, a host that does not answer within its bound) refuses
nothing: the entry says its state, and the firing says it as before. An
agent whose model the reading cannot resolve (its host table missing, a
LoRA's name of no table, folder or hub id) is an ``unread`` entry, and
refuses nothing either: its firing fails with the same words. Only a model
no table defines refuses the run (``LocalModels.refuse_unknown``);
``unread`` says it with ``refusesRun``.
"""

from __future__ import annotations

import contextvars
import dataclasses
import functools
import json
import shlex
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, ParamSpec, TypeVar

from wfpy._engine_look import Look, looks, of_lora, of_model, whom
from wfpy._generation_progress import Looking
from wfpy._model_host_client import REGISTRY
from wfpy._stdio_runtime import say
from wfpy.connectors import SettingRefused

if TYPE_CHECKING:
    from wfpy._engines import NotInstalled

#: The states of ``wfpy models list --check`` that say a model is not here:
#: a download that did not finish is ``not-cached`` with ``unfinished``.
NOT_HERE = "not-cached"


class ModelsMissing(SettingRefused):
    """A run that needs models or LoRAs that are not on this machine, and
    that it may not download: refused before it starts (wfpy's message to
    the person)."""


@dataclasses.dataclass
class Entry:
    """A model or a LoRA a workflow needs, as ``models needed`` says it
    (``row``), with what the check sends its host."""

    row: dict[str, Any]
    #: The host spec it is checked on; None for a LoRA's folder or file, read
    #: where it is.
    host: Any = None
    #: For a model or a LoRA whose state is read from the disk, no host and
    #: none of an engine's code asked.
    on_disk: Callable[[], dict[str, Any]] | None = None
    #: For a model its engine finds itself, or a LoRA of one: the engine's
    #: own look, asked where wfpy's note of it does not answer.
    look: Look | None = None
    #: The table of a model whose files its engine lists: those placed by hand
    #: are read for their hash by its host (`placed_checked`).
    table: Any = None

    @property
    def held_back(self) -> bool:
        """Whether this run may not download it."""
        return not self.row["mayDownload"]["allowed"]

    @property
    def missing(self) -> bool:
        """Not here, and this run may not download it: what refuses a run."""
        return self.row.get("state") == NOT_HERE and self.held_back

    @property
    def refused_at_load(self) -> bool:
        """Its load would refuse what its agents ask, or its engine does not
        do it (``misfits``): what refuses a run as a missing model does."""
        return bool(self.row.get("misfits"))

    def take(self, found: dict[str, Any]) -> None:
        """What a check found, beside the refusals its row has already."""
        unfit = [*(self.row.get("misfits") or []), *(found.pop("misfits", None) or [])]
        self.row.update(found, **({"misfits": unfit} if unfit else {}))


@dataclasses.dataclass
class Needed:
    file: str
    workflow: str
    entries: list[Entry] = dataclasses.field(default_factory=list)
    unread: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The agents of the run, of every transport, at every depth.
    agents: int = 0
    #: Of an engine that is not installed, one for every model of ``unread``.
    not_installed: NotInstalled | None = None

    def missing(self) -> list[Entry]:
        return [e for e in self.entries if e.missing]

    def refused(self) -> list[Entry]:
        return [e for e in self.entries if e.refused_at_load]

    def starts_run(self) -> bool:
        return (
            not self.missing()
            and not self.refused()
            and not any(u.get("refusesRun") for u in self.unread)
        )

    def as_json(self) -> dict[str, Any]:
        return {
            "workflow": self.workflow,
            "file": self.file,
            "startsRun": self.starts_run(),
            "needed": [shown_row(e.row) for e in self.entries],
            "missing": [e.row["name"] for e in self.missing()],
            "refused": [e.row["name"] for e in self.refused()],
            "unread": self.unread,
        }


def shown_row(row: dict[str, Any]) -> dict[str, Any]:
    """A row as ``--json`` says it: what its engine does not do for its agents
    and what its load would refuse, as objects (``refusals``) and, by kind, in
    the load's words (``refusedAtLoad``): a reader of the JSON takes
    ``refusals`` where ``refusedAtLoad`` says there are any."""
    shown = {k: v for k, v in row.items() if k != "misfits"}
    if row.get("misfits"):
        shown["refusals"] = refusals_of(row)
        misfits = reversed(row["misfits"])
        by_kind = {no["kind"]: no.get("message") or no["reason"] for no in misfits}
        shown["refusedAtLoad"] = by_kind
    return shown


def _may_download(granted: bool, allow_model_download: bool) -> dict[str, Any]:
    from wfpy import connectors

    if allow_model_download:
        return {"allowed": True, "by": "allow-model-download", "file": None}
    if granted:
        return {"allowed": True, "by": "grant", "file": str(connectors.user_file())}
    return {"allowed": False, "by": None, "file": None}


def _workspace_flag(source: str) -> list[str]:
    """``--workspace <the project's root>``: the pull reads the tables the
    run reads, from whatever folder it is run. The root as wfpy resolves it
    (`connectors.workspace_root`, the folder whose ``.wfpy`` holds the
    project's table), so that the line names the folder a person finds the
    table in; the workflow's own folder where no folder above marks a root."""
    from wfpy import connectors

    if not source:
        return []
    where = Path(source).resolve()
    folder = where if where.is_dir() else where.parent
    return ["--workspace", str(connectors.workspace_root(folder) or folder)]


def _hosts_of_the_hub(source: str) -> set[str]:
    """The hosts the diffusers models of the settings of ``source`` run on:
    with one, a LoRA's pull goes there and names none (`lora_host`)."""
    from wfpy import connectors

    models = connectors.load_models(source or ".").values()
    return {table.host for table in models if table.of_the_hub}


def pull_argv(
    source: str,
    *,
    model: Any = None,
    revision: Any = None,
    variant: Any = None,
    lora: str = "",
    host: str = "default",
) -> list[str]:
    """The ``wfpy models pull`` of a model's table (``model``), or of a LoRA
    (its name) for that model, on ``host``: what ``models needed --json`` and a
    failed firing give as ``pull``. It names the LoRA's model where the command
    would not go to the hub by itself (`loras_are_the_hubs`). A ``revision`` or
    a ``variant`` that its table does not say, an agent's own, is in it: without
    it the command fetches another model, and the run is refused again."""
    from wfpy._generation_runtime import loras_are_the_hubs

    if lora:
        pull = ["wfpy", "models", "pull", "--lora", lora]
        if model is not None and not (model.of_the_hub and loras_are_the_hubs(source or ".")):
            pull += ["--model", model.name]
        elif host != "default" or _hosts_of_the_hub(source) - {host}:
            pull += ["--host", host]
    else:
        pull = ["wfpy", "models", "pull", model.name]
        if revision and revision != model.revision:
            pull += ["--revision", str(revision)]
        if variant and variant != model.variant:
            pull += ["--variant", str(variant)]
    return pull + _workspace_flag(source)


def of_plan(plan: Any, source: str, *, allow_model_download: bool = False) -> Needed:
    """Every model and LoRA the ``local`` generation agents of ``plan`` name,
    at every depth, whether or not a firing reaches them, resolved as a run
    resolves them; nothing is asked of a host here."""
    from wfpy import _generation_runtime as gen
    from wfpy._engines import EngineRefused, NotInstalled, engine_of, misfits_of, refusal_of
    from wfpy.connectors import ModelTable

    needed = Needed(file=str(Path(source).resolve()) if source else "", workflow="")
    needed.workflow = str(getattr(getattr(plan, "wf_def", None), "name", "") or "")
    options = {"source_path": source}
    models: dict[tuple[Any, str], Entry] = {}
    loras: dict[tuple[Any, ...], Entry] = {}

    def walk(at: Any, seen: set[int], within: str) -> None:
        if id(at) in seen:
            return
        seen.add(id(at))
        for actor in getattr(at, "actors", []):
            sub = getattr(actor, "sub_plan", None)
            if sub is not None:
                walk(sub, seen, f"{within}{actor.name}/")
            spec = getattr(actor.meta, "agent_spec", None)
            if actor.kind != "agent" or spec is None:
                continue
            needed.agents += 1
            if gen.generation_transport(spec.transport) != gen.LOCAL_TRANSPORT:
                continue
            instance = f"{within}{actor.name}"
            try:
                agent_options = dict(spec.options or {})
                resolved = gen.resolve(spec, options)
                table: ModelTable = resolved.model
                medium = gen.output_medium(actor.meta.output_ports) or "image"
                revision = table.revision or agent_options.get("revision")
                variant = table.variant or agent_options.get("variant")
                load = gen.load_request(resolved, medium, revision, variant, False)
                found_loras = gen.resolve_loras(agent_options, source)
                ins, outs = actor.meta.input_ports, actor.meta.output_ports
                ask = gen.ask_of(instance, spec, ins, outs, engine_of(table))
                unfit = misfits_of(table, ask)
            except (gen.UnknownModel, EngineRefused) as exc:
                unread = {"agent": instance, "model": str(spec.model), "reason": str(exc),
                          "refusesRun": True,
                          "refusal": refusal_of(exc, instance, str(spec.model))}  # fmt: skip
                needed.unread.append(unread)
                if isinstance(exc, NotInstalled):
                    needed.not_installed = exc.also(needed.not_installed)
                continue
            except Exception as exc:  # noqa: BLE001 - its firing fails with it
                needed.unread.append(
                    {"agent": instance, "model": str(spec.model), "reason": str(exc),
                     "refusesRun": False}
                )  # fmt: skip
                continue
            _of_an_agent(
                models, loras, resolved, ask, load, found_loras, source, unfit, revision, variant,
                allow_model_download,
            )  # fmt: skip

    walk(plan, set(), "")
    needed.entries = [*models.values(), *loras.values()]
    return needed


def _of_an_agent(
    models: dict[tuple[Any, str], Entry],
    loras: dict[tuple[Any, ...], Entry],
    resolved: Any,
    ask: Any,
    load: dict[str, Any],
    found_loras: list[tuple[Any, float]],
    source: str,
    unfit: list[dict[str, Any]],
    revision: Any,
    variant: Any,
    allow_model_download: bool,
) -> None:
    """What an agent needs. The files an engine lists are wfpy's to fetch, by
    the grants of every model; what an engine finds itself (`_engine_look`), a
    LoRA too, is the engine's own to fetch, by the same grants, and where it
    cannot no permission lets a run download it. An engine that lists no files,
    and does not look itself, needs nothing, and is said only where an agent
    asks it for what it does not do (``unfit``)."""
    from wfpy import _generation_runtime as gen

    table, instance, key = resolved.model, ask.agent, str(load["key"])
    its_own = looks(table)
    if not its_own and gen.on_disk(table, resolved.host) is None and not unfit:
        return
    nothing = _said("ready", f"the {table.engine} engine downloads nothing", True)
    # A model that two hosts load is looked for on each, in its own cache.
    on_host = (resolved.host, key)
    if on_host not in models:
        entry = _model_entry(table, resolved, revision, variant, source, allow_model_download)
        if its_own:
            entry.look = of_model(resolved, load)
            fetches = not entry.look.fix
        else:
            entry.table = table
            fetches = bool(gen.listed_files(table))
            fetches = fetches and not gen.fetch_fault(table, resolved.host)
            entry.on_disk = lambda: gen.on_disk(table, resolved.host) or nothing
        if not fetches:
            entry.row.update(_held_back())
        models[on_host] = entry
    entry = models[on_host]
    entry.row["agents"].append(instance)
    if ask.task == "image-to-video":
        entry.row.setdefault("referenceFrom", []).append(instance)
    if unfit:
        entry.row.setdefault("misfits", []).extend(unfit)
    elif entry.look is not None:
        # An engine is asked only what its data file takes.
        entry.look.ask(ask)
    for lora, _weight in found_loras:
        # The hub's cache holds one copy of a LoRA, whichever model it is for;
        # what another engine does with it is that engine's.
        whose = "" if table.of_the_hub else key
        lora_key = (resolved.host, whose, lora.name, gen._lora_id(lora), lora.revision,
                    lora.weight_name)  # fmt: skip
        if lora_key not in loras:
            loras[lora_key] = _lora_entry(lora, resolved, load, source, allow_model_download)
        loras[lora_key].row["agents"].append(instance)


def _held_back() -> dict[str, Any]:
    """The fields of a row that no permission lets a run download."""
    return {"pull": None, "mayDownload": {"allowed": False, "by": None, "file": None}}


def _model_entry(
    table: Any,
    resolved: Any,
    revision: Any,
    variant: Any,
    source: str,
    allow_model_download: bool,
) -> Entry:
    from wfpy import _generation_runtime as gen

    model_id = gen._model_id(table)
    local = Path(model_id).is_absolute()
    pull = None if local else pull_argv(source, model=table, revision=revision, variant=variant)
    row: dict[str, Any] = {
        "kind": "model",
        "name": table.name,
        "engine": table.engine,
        "model": model_id,
        "revision": revision,
        "variant": variant,
        "dtype": table.dtype,
        "dtypeParts": dict(table.dtype_parts),
        "offload": table.offload,
        "host": resolved.host.name,
        "download": table.download,
        "file": table.origin,
        "agents": [],
        # A folder is loaded where it is: nothing downloads it.
        "mayDownload": (
            {"allowed": False, "by": None, "file": None}
            if local
            else _may_download(table.download, allow_model_download)
        ),
        "pull": pull,
        "bytesTotal": None,
        "filesTotal": None,
    }
    return Entry(row=row, host=resolved.host)


def _lora_entry(
    lora: Any, resolved: Any, load: dict[str, Any], source: str, allow_model_download: bool
) -> Entry:
    """A LoRA: a folder or a file is read where it is; every other is its
    model's engine's to find, and nobody's to say of one that does not look."""
    from wfpy import _generation_runtime as gen

    lora_id = gen._lora_id(lora)
    local = Path(lora_id).is_absolute()
    table = resolved.model
    its = {"lora": lora.name, "model": table, "host": resolved.host.name}
    pull = None if local else pull_argv(source, **its)
    row: dict[str, Any] = {
        "kind": "lora",
        "name": lora.name,
        "model": lora_id,
        "revision": lora.revision,
        "weightName": lora.weight_name,
        "download": lora.download,
        "file": lora.origin,
        "host": resolved.host.name,
        "agents": [],
        "mayDownload": (
            {"allowed": False, "by": None, "file": None}
            if local
            else _may_download(lora.download, allow_model_download)
        ),
        "pull": pull,
        "bytesTotal": None,
        "filesTotal": None,
    }
    entry = Entry(row=row, host=resolved.host)
    if local:
        path = Path(lora_id)
        entry.host = None
        entry.on_disk = lambda: lora_said(path, lora.weight_name)
    elif looks(table):
        entry.look = of_lora(resolved, load, lora)
        if entry.look.fix:
            row.update(_held_back())
    else:
        row.update(_held_back())
        unread = "only a run that loads the model looks for its files"
        entry.on_disk = lambda: _said("unchecked", unread)
    return entry


def _said(state: str, reason: str, cached: bool | None = None) -> dict[str, Any]:
    return {"state": state, "ready": state == "ready", "cached": cached, "reason": reason}


def lora_said(path: Path, weight_name: Any) -> dict[str, Any]:
    """`lora_on_disk` in the fields of a row: here (``cached``) or not, which
    wfpy knows of every such LoRA, one it refuses too."""
    state, reason = lora_on_disk(path, weight_name)
    return _said(state, reason, state != NOT_HERE)


def lora_on_disk(path: Path, weight_name: Any) -> tuple[str, str]:
    """The state of a LoRA read where it is, as a host would choose its
    file (``driver._lora_in``): the file is found, not read."""
    unread = "its file is found, and read only by a run"
    if path.is_file():
        if path.suffix != ".safetensors":
            return "refused", "not a .safetensors file, and wfpy reads no other kind"
        return "ready", f"a .safetensors file; {unread}"
    if not path.is_dir():
        return "not-cached", "no such folder or file on this machine"
    if weight_name:
        if (path / str(weight_name)).is_file():
            return "ready", f"a folder holding {weight_name}; {unread}"
        return "not-cached", f"the folder holds no file {weight_name}"
    top = sorted(p.name for p in path.glob("*.safetensors") if p.is_file())
    if len(top) == 1:
        return "ready", f"a folder holding one .safetensors file, {top[0]}; {unread}"
    if top:
        return "refused", (
            f"the folder holds {len(top)} .safetensors files at its top ({', '.join(top)}): "
            "name the LoRA's with weight_name"
        )
    return "refused", "the folder holds no .safetensors file at its top"


def asked(pull: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    """A host's answer to a ``pull`` that downloads nothing, as ``list
    --check`` says it: ``state`` (a key of ``cli._CHECK_SAID``), ``ready``,
    ``cached``, ``reason``, and ``unfinished`` where a download of wfpy's
    did not finish. A check that could not be made is a state, never an
    error."""
    from wfpy._engines import EngineRefused
    from wfpy._model_host_client import ModelHostDied, ModelHostError, ModelHostStartError

    try:
        reply = pull()
    except EngineRefused as exc:
        return _said("no-engine", str(exc))
    except (ModelHostStartError, ModelHostDied) as exc:
        return _said("no-host", str(exc))
    except ModelHostError as exc:
        if exc.code == "unsafe-model":
            return _said("refused", str(exc), True)
        if exc.code == "engine-missing":
            return _said("no-engine", str(exc))
        return _said("unchecked", str(exc))
    except (ValueError, RuntimeError, TimeoutError) as exc:
        return _said("unchecked", str(exc))
    at_load: dict[str, Any] = {}
    if isinstance(reply.get("refusedUnread"), str):
        # The hub's configs could not be read: no refusal on a check not made.
        # The code and the page of it, for an editor (`_failure_fields`).
        for name in ("refusedUnread", "refusedUnreadCode", "page"):
            if isinstance(reply.get(name), str):
                at_load[name] = reply[name]
    if reply.get("hubLooked"):
        at_load["hubLooked"] = True
    if reply.get("cached"):
        return {**_said("ready", "", True), **at_load}
    if isinstance(reply.get("unknown"), str):
        # The look of an engine that could not tell: no refusal on it.
        return {**_said("unchecked", reply["unknown"]), **at_load}
    if reply.get("fix"):
        at_load["fix"] = reply["fix"]
    checked = {**_said(NOT_HERE, str(reply.get("reason") or ""), False), **at_load}
    if isinstance(reply.get("unfinished"), dict):
        # A download of wfpy's began and did not finish: what the cache holds
        # of what it wanted (docs/model-downloads.md).
        checked["unfinished"] = reply["unfinished"]
    return checked


def check(
    needed: Needed,
    *,
    only_held_back: bool,
    sizes: bool = False,
    generations: Any = None,
) -> None:
    """Fill each entry's state, as ``list --check`` would: a folder or a
    file on this machine's disk, the rest by its host (a ``pull`` that
    downloads nothing, in the model's own process). With
    ``only_held_back`` (a run), only what the run may not download is
    asked. With ``sizes``, what a model or a LoRA not in the cache would
    fetch is asked of the hub (its ``dry_run``): the network. The hosts
    are started through the registry and left to its count of runs: the
    caller holds a count around this (``run_started``)."""
    if sizes:
        _look_on_the_hub(needed, every=True)
    ask_hosts(needed, look_here(needed, only_held_back=only_held_back), sizes, generations)


def _look_on_the_hub(needed: Needed, *, every: bool = False) -> None:
    """Each model a run may download asked of its engine's hub where it is not
    here, no weight fetched: what its load would refuse is said before the
    download of gigabytes. With ``every`` (``models needed --sizes``) each LoRA
    too, for what it would fetch; ``models needed`` without ``--sizes`` asks the
    hub nothing, and says such a model ``refusedUnread`` (`hub_not_asked`)."""
    for entry in needed.entries:
        if entry.look is not None and not entry.held_back:
            entry.look.remote = every or entry.row["kind"] == "model"


def hub_not_asked(needed: Needed) -> None:
    """``models needed`` without ``--sizes`` asks the hub nothing: a model
    not here that a run may download is said ``refusedUnread``, since the
    run's own check reads the hub's index and configs of it and may refuse
    it before the download."""
    for entry in needed.entries:
        row = entry.row
        if (
            entry.look is not None
            and row["kind"] == "model"
            and not entry.held_back
            and row.get("state") == NOT_HERE
            and not row.get("misfits")
            and "refusedUnread" not in row
            and not row.get("hubLooked")
        ):
            row["refusedUnread"] = (
                "the hub was not asked (wfpy models needed --sizes asks it, as a run that may "
                "download the model does before the download)"
            )


def look_here(
    needed: Needed, *, only_held_back: bool, on_entry: Callable[[Entry], None] | None = None
) -> list[Entry]:
    """What this process can say without a host: a LoRA's folder or file on this
    machine's disk, the files an engine lists, a model or a LoRA its engine's
    look found, by wfpy's note of it (`_engine_look`).
    The entries left for their hosts: listed files placed by hand are, since
    reading gigabytes for their hash is the download process's. ``on_entry``
    is told each as it is read."""
    left: list[Entry] = []
    for entry in needed.entries:
        remote = entry.look is not None and entry.look.remote
        if only_held_back and not entry.held_back and not remote:
            continue
        if on_entry is not None:
            on_entry(entry)
        if entry.look is not None:
            noted = entry.look.without_a_host()
            if noted is None:
                left.append(entry)
            else:
                entry.row.update(noted)
        elif entry.on_disk is not None:
            entry.take(entry.on_disk())
            if entry.row.pop("placed", 0):
                left.append(entry)
    return left


def placed_checked(
    table: Any, host: Any, generations: Any, *, prefix: str, say_line: Any = None
) -> dict[str, Any]:
    """The state of a model whose listed files were placed by hand, once its
    host has read them (`_generation_runtime.check_placed`); a check that
    could not be made is a state, never an error."""
    from wfpy import _generation_runtime as gen

    said = asked(
        lambda: gen.check_placed(table, host, generations, prefix=prefix, say_line=say_line)
    )
    if said["state"] in ("ready", NOT_HERE):
        said = gen.on_disk(table, host) or said
        said.pop("placed", None)
    return said


def ask_hosts(
    needed: Needed,
    entries: list[Entry],
    sizes: bool = False,
    generations: Any = None,
    say_line: Any = None,
    on_entry: Callable[[Entry | None], None] | None = None,
) -> None:
    """Each of ``entries`` asked of its host: its engine's look, in the model's
    own process, or a check of files placed by hand, which says how far it is,
    on stdout as a run's lines or by ``say_line``. The caller holds a count of
    runs. ``on_entry`` is told each as it is asked, and None as such a check
    begins, whose own lines say it.

    Where no answer came a pull and a run's download ask the same and fail as
    the check did, whatever allows them: neither is offered."""
    from wfpy._model_host_client import Generations

    gens = generations if generations is not None else Generations()
    for entry in entries:
        if on_entry is not None:
            on_entry(entry if entry.table is None else None)
        row = entry.row
        if entry.look is not None:
            entry.take(entry.look.asked(gens, sizes))
            if entry.look.failed:
                row.update(_held_back())
            continue
        name = str(row["name"])
        entry.take(
            placed_checked(entry.table, entry.host, gens, say_line=say_line,
                           prefix=name if say_line else f"[wfpy] {name}")
        )  # fmt: skip
        if row["state"] not in ("ready", NOT_HERE):
            row.update(_held_back())


def refusal(needed: Needed, source: str) -> str:
    """The words of a run refused for what it needs, in plain words: each
    model not here (and the ways to fetch it), then each thing a model's
    load would refuse (`refusals_of`, said by `refusal_lines`)."""
    from wfpy import connectors
    from wfpy._generation_runtime import _BARE_KEY, _home_path, _shown_path

    lines = ["this run cannot start. Nothing was downloaded or loaded."]
    pulls: list[str] = []
    grants: list[str] = []
    here = Path.cwd()
    missing = needed.missing()
    for entry in missing:
        row = entry.row
        what = "model" if row["kind"] == "model" else "LoRA"
        revision = f" at {str(row['revision'])[:7]}" if row.get("revision") else ""
        agents = row["agents"]
        whom = ", ".join(f"'{a}'" for a in agents)
        lines.append(
            f"  The {what} '{row['name']}' ({row['model']}{revision}) is not on this machine. "
            f"{'Agent' if len(agents) == 1 else 'Agents'} {whom} "
            f"need{'s' if len(agents) == 1 else ''} it."
        )
        unfinished = row.get("unfinished")
        if isinstance(unfinished, dict):
            from wfpy._generation_runtime import _size

            lines.append(
                f"    Its download did not finish: {_size(unfinished.get('bytesHave'))} of "
                f"{_size(unfinished.get('bytesTotal'))} are here."
            )
        if entry.look is not None and entry.look.of_the_hub:
            if not isinstance(unfinished, dict):
                lines.append(f"    Detail: not in the Hugging Face cache of host '{row['host']}'.")
        elif entry.look is not None or not isinstance(unfinished, dict):
            # In its engine's words, a download that did not finish too.
            lines.append(f"    Detail: {str(row['reason']).removesuffix('.')}.")
        lines += [f"    {line}" for line in row.get("fix") or []]
        if row["pull"]:
            pulls.append(shlex.join(_short_pull(row["pull"], source, here)))
            name = str(row["name"])
            key = name if _BARE_KEY.fullmatch(name) else json.dumps(name)
            grants.append(f"[{'models' if what == 'model' else 'loras'}.{key}]")
    if missing:
        workflow = _shown_path(str(source)) if source else "<workflow>.py"
        them = "it" if len(missing) == 1 else "them"
        ways: list[tuple[str, str]] = []
        if pulls:
            # The ways the firing's refusal gives (`_generation_runtime._not_cached`),
            # in its order.
            ways.append((f"Download {them} now:", "; ".join(pulls)))
            ways.append(
                (f"Let this run download {them}:", f"wfpy run {workflow} --allow-model-download")
            )
            ways.append((
                f"Allow {them} on this machine:",
                f"set download = true in {', '.join(grants)} of "
                f"{_home_path(connectors.user_file())}",
            ))  # fmt: skip
        if needed.agents > 1:
            # With no other agent there is nothing to go on for.
            ways.append((
                "Run without this check:",
                f"wfpy run {workflow} --allow-missing-models "
                "(an agent whose model is missing fails when it runs)",
            ))  # fmt: skip
        if all(entry.row.get("fix") for entry in missing):
            lines.append(f"  Then start the run again.{' Or do this:' if ways else ''}")
        elif ways:
            lines.append("  This run may not download models. Do one of these:")
        width = max((len(label) for label, _ in ways), default=0) + 1
        lines += [f"    {label:<{width}} {what}" for label, what in ways]
    for entry in needed.refused():
        lines += refusal_lines(refusals_of(entry.row))
    return "\n".join(lines)


def refusals_of(row: dict[str, Any]) -> list[dict[str, Any]]:
    """What refuses a model's agents, as a person reads it, one object each
    (``refusals`` in ``models needed --json`` and ``list --check --json``):
    ``kind`` (a word of the engine's, or ``links``), ``agent`` (the agent
    refused, or None where the refusal is the model's, any agent of it, or no
    agent is named, as in ``list --check``), ``agents`` (the model's agents in
    the workflow), ``model`` (the table's name), ``reason`` (plain sentences:
    who, and what is wrong), ``fix`` (what to do), ``command`` (a command to
    copy that fixes it, or None), ``check`` (a command that checks a model, or
    None) and ``detail`` (the technical facts: the load's own words). They are
    what an engine does not do for an agent, by its data file
    (`_engines.misfits`), what its look says that a load would refuse
    (`Look.asked`), and of listed files that they have no place for their
    folder (`_generation_runtime.on_disk`), in these words already but for whom
    the last is of (``of_whom``); the text of a refusal is made of them
    (`refusal_lines`)."""
    agents = [str(agent) for agent in row.get("agents") or []]
    said = []
    for no in row.get("misfits") or []:
        said.append({**{k: v for k, v in no.items() if k not in ("message", "of_whom")},
                     "agents": agents})  # fmt: skip
        if no.get("of_whom"):
            who = whom(agents, f"model '{row['name']}'", "")
            said[-1]["reason"] = f"{who} {no['reason']}"
    return said


def refusal_lines(refusals: list[dict[str, Any]]) -> list[str]:
    """The text of `refusals_of`'s objects: the reason, then what to do,
    the command to copy, and the detail, each on its own line."""
    lines: list[str] = []
    for said in refusals:
        lines.append(f"  {said['reason']}")
        lines.append(f"    {said['fix']}")
        if said.get("command") and said["command"] not in said["fix"]:
            lines.append(f"    Install it with: {said['command']}")
        if said.get("check"):
            lines.append(f"    To check a model: {said['check']}")
        if said["detail"]:
            lines.append(f"    Detail: {said['detail']}")
    return lines


def _short_pull(argv: list[str], source: str, here: Path) -> list[str]:
    """The pull as a person types it: without ``--workspace`` where the
    current folder reads the same tables as the workflow's."""
    from wfpy import connectors

    if "--workspace" not in argv or not source:
        return argv
    at = argv.index("--workspace")
    if connectors.workspace_root(here) == connectors.workspace_root(argv[at + 1]):
        return argv[:at] + argv[at + 2 :]
    return argv


class Hold:
    """The count of runs a run's check took for the hosts it started
    (`REGISTRY.run_started(token)`), warm for the run's first firings:
    taken over by the run's body (`REGISTRY.take_over`), or given back by
    whatever ends ``run()`` before its body took it (`gives_back_the_check`).
    The count is the token's entry in ``REGISTRY.run_tokens``: stored in one
    step under the registry's guard, taken back by one ``dict.pop``, so that
    exactly one side has it, and an interrupt anywhere leaves no count."""

    def __init__(self) -> None:
        self.token = object()

    def held(self) -> bool:
        return self.token in REGISTRY.run_tokens

    def give_back(self) -> None:
        if REGISTRY.run_tokens.pop(self.token, False):
            REGISTRY.close_if_idle()


#: The run's `Hold`, set by `gives_back_the_check` for one call of ``run()``.
HOLD: contextvars.ContextVar[Hold | None] = contextvars.ContextVar("wfpy_models_hold", default=None)

_P = ParamSpec("_P")
_R = TypeVar("_R")


def gives_back_the_check(fn: Callable[_P, _R]) -> Callable[_P, _R]:
    """``run()`` with its check's count of runs given back however it ends
    before its body took it over: a refusal, an error or an interrupt at
    any point of its setup, a thread that could not start."""

    @functools.wraps(fn)
    def run(*args: _P.args, **kwargs: _P.kwargs) -> _R:
        hold = Hold()
        token = HOLD.set(hold)
        try:
            return fn(*args, **kwargs)
        finally:
            HOLD.reset(token)
            # Written here, one call into C (`Hold.give_back`).
            if REGISTRY.run_tokens.pop(hold.token, False):
                REGISTRY.close_if_idle()

    return run


def check_before_run(
    plan: Any,
    source: str | None,
    *,
    allow_model_download: bool,
    allow_missing_models: bool,
    hold: Hold,
) -> bool:
    """``run()``'s check, before its folder is made: refuse a run that needs
    what is not here and that it may not download (`ModelsMissing`). Only
    what the run may not download is asked, nothing at all with
    ``allow_missing_models``, and no host without such a model. Returns whether a count of runs is
    held for the hosts the check started (``REGISTRY.run_started``), warm
    for the run's first firings: the run takes it over (``runner.run``);
    a refused run, or an interrupt, gives it back here, and its hosts end
    unless another run holds them. A check that takes long says which model it
    is at (`_generation_progress.Looking`)."""
    if allow_missing_models:
        return False
    # With --allow-model-download only a folder or a file read where it is
    # is held back: it is looked at on this machine's disk, no host asked.
    needed = of_plan(plan, source or "", allow_model_download=allow_model_download)
    # A model the run may download is read on the hub first, so that what
    # its load refuses refuses the run before the download.
    _look_on_the_hub(needed)
    looking = Looking()
    try:
        left = look_here(needed, only_held_back=True, on_entry=looking.entry)
        if left:
            # Counted by the hold's token, in one store: given back by the
            # wrapper of run() whatever ends it before its body took it.
            REGISTRY.run_started(hold.token)
            try:
                ask_hosts(needed, left, on_entry=looking.entry)
            except BaseException:
                looking.closed = True  # its line goes before the hosts end
                hold.give_back()
                raise
    finally:
        # Written here too: an interrupt as `close` is entered leaves no
        # thread that goes on saying it.
        looking.closed = True
        looking.close()
    for entry in left:
        if entry.look is not None and entry.row.get("state") == "unchecked":
            name, reason = entry.row["name"], entry.row["reason"]
            say(f"[wfpy] {name}: not checked, and the run starts all the same: {reason}")
    if needed.missing() or needed.refused():
        hold.give_back()
        raise ModelsMissing(refusal(needed, source or ""))
    return hold.held()


def needed_for(target: Any, source: str, *, allow_model_download: bool = False) -> Needed:
    """The plan of ``target`` (a ``@workflow``) as ``run()`` builds it, read."""
    from wfpy.runner import _build_workflow_graph, build_plan

    wf_def = target._wfpy_workflow
    plan = build_plan(_build_workflow_graph(wf_def), wf_def)
    found = of_plan(plan, source, allow_model_download=allow_model_download)
    found.workflow = str(wf_def.name or "")
    return found


__all__ = [
    "Entry",
    "ModelsMissing",
    "Needed",
    "asked",
    "check",
    "check_before_run",
    "lora_said",
    "needed_for",
    "of_plan",
    "refusal",
]
