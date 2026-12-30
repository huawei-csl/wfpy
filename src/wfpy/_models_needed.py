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
import os
import shlex
from pathlib import Path
from typing import Any, Callable, ParamSpec, TypeVar

from wfpy._engine_look import Look, looks, of_lora, of_model
from wfpy._generation_progress import Looking
from wfpy._model_host_client import REGISTRY
from wfpy._stdio_runtime import say
from wfpy.connectors import SettingRefused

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
    #: The host spec it is checked on; None for a folder or a file read
    #: where it is (checked on this machine's disk).
    host: Any = None
    #: The host's ``pull`` request, ``download`` false.
    request: dict[str, Any] | None = None
    #: For a folder whose agents ask what its load refuses (a reference, a
    #: dtype by part) and whose answer needs the library: the ``pull`` that
    #: asks its host, read where it is (``_model_host``'s pull of a folder).
    folder_request: dict[str, Any] | None = None
    #: What a load of it would be asked beyond the model: ``forms`` (an
    #: agent gives it a reference), ``dtypeParts``, ``tasks`` (what each
    #: agent asks of its class); `refused_before_load`.
    asks: dict[str, Any] = dataclasses.field(default_factory=dict)
    #: For a model of an engine of a folder, or a LoRA of one: its state read
    #: from the disk, no host and none of the engine's code asked.
    on_disk: Callable[[], dict[str, Any]] | None = None
    #: For a model its engine finds itself, or a LoRA of one: the engine's
    #: own look, asked where wfpy's note of it does not answer.
    look: Look | None = None
    #: What to do where its token may go to no one
    #: (`_secret_pairs`): it is asked of no server then.
    fix: list[str] = dataclasses.field(default_factory=list)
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
    def asks_the_load(self) -> bool:
        """Its agents ask what its load refuses before any weight is read (a
        reference, a dtype by part): asked whatever the run may download."""
        if not self.asks:
            return False
        driver = driver_here()
        return driver is None or bool(driver.asks_the_load(self.asks))

    @property
    def refused_at_load(self) -> bool:
        """Its load would refuse what its agents ask, or its engine does not
        do it (``misfits``): what refuses a run as a missing model does."""
        return bool(self.row.get("refusedAtLoad") or self.row.get("misfits"))


def driver_here() -> Any | None:
    """The driver of diffusers in wfpy's own process, for what it can say
    without a host; None where it does not load (`_model_host._own_file`): the
    host is asked then, which says why."""
    from wfpy import _model_host

    try:
        return _model_host._driver()
    except _model_host.HostError:
        return None


@dataclasses.dataclass
class Needed:
    file: str
    workflow: str
    entries: list[Entry] = dataclasses.field(default_factory=list)
    unread: list[dict[str, Any]] = dataclasses.field(default_factory=list)
    #: The agents of the run, of every transport, at every depth.
    agents: int = 0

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


def shown_row(row: dict[str, Any], *, by_agent: bool = True) -> dict[str, Any]:
    """A row as ``--json`` says it: its refusals as objects (`refusals_of`)
    beside ``refusedAtLoad``, the host's facts they are made of left out.
    What its engine does not do is in both: a reader of the JSON takes
    ``refusals`` where ``refusedAtLoad`` says there are any."""
    shown = {k: v for k, v in row.items() if k not in ("refusedAtLoadParts", "misfits")}
    if row.get("refusedAtLoad") or row.get("misfits"):
        shown["refusals"] = refusals_of(row, by_agent=by_agent)
        misfits = reversed(row.get("misfits") or [])
        by_kind = {no["kind"]: no.get("message") or no["reason"] for no in misfits}
        shown["refusedAtLoad"] = {**by_kind, **(row.get("refusedAtLoad") or {})}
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
    return {table.host for table in models if table.engine == connectors.DEFAULT_ENGINE}


def pull_argv(
    source: str, *, model: Any = None, revision: Any = None, lora: str = "", host: str = "default"
) -> list[str]:
    """The ``wfpy models pull`` of a model's table (``model``), or of a LoRA
    (its name) into the cache of ``host``, or by the engine of the ``model``
    it is for: what ``models needed --json`` and a failed firing give as
    ``pull``."""
    if lora:
        pull = ["wfpy", "models", "pull", "--lora", lora]
        if model is not None:
            pull += ["--model", model.name]
        elif host != "default" or _hosts_of_the_hub(source) - {host}:
            pull += ["--host", host]
    else:
        pull = ["wfpy", "models", "pull", model.name]
        if revision and revision != model.revision:
            pull += ["--revision", str(revision)]
    return pull + _workspace_flag(source)


def of_plan(plan: Any, source: str, *, allow_model_download: bool = False) -> Needed:
    """Every model and LoRA the ``local`` generation agents of ``plan`` name,
    at every depth, whether or not a firing reaches them, resolved as a run
    resolves them; nothing is asked of a host here."""
    from wfpy import _generation_runtime as gen
    from wfpy._engines import EngineRefused, engine_of, misfits_of, refusal_of
    from wfpy.connectors import ModelTable

    needed = Needed(file=str(Path(source).resolve()) if source else "", workflow="")
    needed.workflow = str(getattr(getattr(plan, "wf_def", None), "name", "") or "")
    options = {"source_path": source}
    models: dict[str, Entry] = {}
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
                forms = gen.load_forms(medium, actor.meta.input_ports, agent_options)
                load = gen.load_request(resolved, medium, revision, variant, False, forms)
                found_loras = gen.resolve_loras(agent_options, source)
                ins, outs = actor.meta.input_ports, actor.meta.output_ports
                ask = gen.ask_of(instance, spec, ins, outs, engine_of(table))
                unfit = misfits_of(table, ask)
            except (gen.UnknownModel, EngineRefused) as exc:
                unread = {"agent": instance, "model": str(spec.model), "reason": str(exc),
                          "refusesRun": True,
                          "refusal": refusal_of(exc, instance, str(spec.model))}  # fmt: skip
                needed.unread.append(unread)
                continue
            except Exception as exc:  # noqa: BLE001 - its firing fails with it
                needed.unread.append(
                    {"agent": instance, "model": str(spec.model), "reason": str(exc),
                     "refusesRun": False}
                )  # fmt: skip
                continue
            key = str(load["key"])
            if table.runs_on is not None:
                _of_an_engine(
                    models, loras, key, resolved, ask, load, found_loras, source, unfit,
                    revision, variant, allow_model_download,
                )  # fmt: skip
                continue
            entry = models.get(key)
            if entry is None:
                entry = models[key] = _model_entry(
                    table, resolved, revision, variant, load, source, allow_model_download
                )
            entry.row["agents"].append(instance)
            if unfit:
                entry.row.setdefault("misfits", []).extend(unfit)
            if forms:
                entry.row.setdefault("referenceFrom", []).append(instance)
                entry.asks["forms"] = sorted({*entry.asks.get("forms", []), *forms})
            if table.dtype_parts:
                entry.asks["dtypeParts"] = dict(table.dtype_parts)
            if medium == "video" and agent_options.get("size"):
                # A size its model's sides may not take: its configs say
                # before any weight (`driver.wan_size_factor`).
                sizes = dict(entry.asks.get("frameSizes") or {})
                # As the class was made: "1280 x 720" is a size too.
                width, height = gen._parse_size(agent_options["size"]) or (0, 0)
                sizes[instance] = f"{width}x{height}"
                entry.asks["frameSizes"] = sizes
            if medium == "audio" and agent_options.get("seconds") is not None:
                # A length the model may not make: its configs say before
                # any weight (`driver.longest_sound`).
                lengths = dict(entry.asks.get("seconds") or {})
                lengths[instance] = float(agent_options["seconds"])
                entry.asks["seconds"] = lengths
            if entry.asks_the_load:
                # Asked with the model: what its load would refuse refuses
                # the run as a missing model does.
                entry.asks["name"] = table.name
                if entry.request is None:
                    entry.host = resolved.host
                    entry.folder_request = {
                        "op": "pull", "engine": table.engine, "model": entry.row["model"],
                        "download": False, "key": key, **entry.asks,
                    }  # fmt: skip
                else:
                    entry.request.update(entry.asks)
            elif entry.request is None and entry.folder_request is None:
                # A folder no agent asks a form or a dtype of: its host is
                # asked only where a class of it calls a package unguarded,
                # which only its host's interpreter can say (`_refused_here`).
                entry.host = resolved.host
                entry.folder_request = {
                    "op": "pull", "engine": table.engine, "model": entry.row["model"],
                    "download": False, "key": key, "name": table.name,
                }  # fmt: skip
            for lora, _weight in found_loras:
                lora_key = (resolved.host, lora.name, gen._lora_id(lora), lora.revision,
                            lora.weight_name)  # fmt: skip
                lora_entry = loras.get(lora_key)
                if lora_entry is None:
                    lora_entry = loras[lora_key] = _lora_entry(
                        lora, resolved, key, source, allow_model_download
                    )
                lora_entry.row["agents"].append(instance)
            # What this agent asks of the model's class: what it makes, from
            # what (`driver._check_class`), whichever host is asked.
            asked_of = entry.request if entry.request is not None else entry.folder_request
            tasks = entry.asks.setdefault("tasks", {})
            tasks[instance] = ask.task
            if asked_of is not None:
                asked_of["tasks"] = tasks

    walk(plan, set(), "")
    needed.entries = [*models.values(), *loras.values()]
    return needed


def _of_an_engine(
    models: dict[str, Entry],
    loras: dict[tuple[Any, ...], Entry],
    key: str,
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
    """What an agent needs whose model runs on an engine of a folder. The
    files an engine lists are wfpy's to fetch, by the grants of every model;
    what an engine finds itself (`_engine_look`), a LoRA too, is the engine's
    own to fetch, by the same grants, and where it cannot no permission lets a
    run download it. An engine that lists no files, and does not look itself,
    needs nothing, and is said only where an agent asks it for what it does
    not do (``unfit``)."""
    from wfpy import _generation_runtime as gen

    table, instance = resolved.model, ask.agent
    its_own = looks(table)
    if not its_own and gen.on_disk(table, resolved.host) is None and not unfit:
        return
    nothing = _said("ready", f"the {table.engine} engine downloads nothing", True)
    if key not in models:
        entry = _model_entry(
            table, resolved, revision, variant, load, source, allow_model_download
        )
        entry.request, entry.host, entry.table = None, resolved.host, table
        if its_own:
            entry.look, entry.table = of_model(resolved, load), None
            fetches = not entry.look.fix
        else:
            fetches = bool(gen.listed_files(table))
            fetches = fetches and not gen.fetch_fault(table, resolved.host)
        if not fetches:
            entry.row.update(_held_back())
        if not its_own:
            entry.on_disk = lambda: gen.on_disk(table, resolved.host) or nothing
        models[key] = entry
    entry = models[key]
    entry.row["agents"].append(instance)
    if unfit:
        entry.row.setdefault("misfits", []).extend(unfit)
    elif entry.look is not None:
        # An engine is asked only what its data file takes.
        entry.look.ask(ask)
    for lora, _weight in found_loras:
        lora_key = (resolved.host, lora.name, key)
        if lora_key not in loras:
            entry = _lora_entry(lora, resolved, key, source, False)
            its_look = of_lora(resolved, load, lora) if entry.request is not None else None
            entry.row.update(_held_back())
            if its_look is not None and its_own:
                entry.request, entry.look, entry.fix = None, its_look, []
                if not its_look.fix:
                    entry.row.update(
                        pull=pull_argv(source, model=table, lora=lora.name),
                        mayDownload=_may_download(lora.download, allow_model_download),
                    )
            elif entry.request is not None:
                entry.request, unread = None, "only a run that loads the model looks for its files"
                entry.on_disk = lambda: _said("unchecked", unread)
            loras[lora_key] = entry
        loras[lora_key].row["agents"].append(instance)


def _held_back() -> dict[str, Any]:
    """The fields of a row that no permission lets a run download."""
    return {"pull": None, "mayDownload": {"allowed": False, "by": None, "file": None}}


def _entry(
    row: dict[str, Any], table: Any, host: Any, request: dict[str, Any] | None, **of: Any
) -> Entry:
    """The entry of a model or a LoRA, asked of its host by ``request`` (None:
    one read where it is), which downloads nothing (``of``, as
    `_secret_pairs.token` takes it)."""
    from wfpy import _generation_runtime as gen

    if request is None:
        return Entry(row=row, host=None, request=None)
    request.update(gen._download_said(table, host, False, **of))
    held = gen.token_held_back(table, host, **of)
    if held:
        row.update(_held_back())
    fix = held.lines(gen.not_downloaded(table)) if held else []
    return Entry(row=row, host=host, request=request, fix=fix)


def _model_entry(
    table: Any,
    resolved: Any,
    revision: Any,
    variant: Any,
    load: dict[str, Any],
    source: str,
    allow_model_download: bool,
) -> Entry:
    from wfpy import _generation_runtime as gen

    model_id = gen._model_id(table)
    local = Path(model_id).is_absolute()
    pull = None if local else pull_argv(source, model=table, revision=revision)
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
    request = None
    if not local:
        request = {
            "op": "pull",
            "engine": table.engine,
            "model": model_id,
            "revision": revision,
            "variant": variant,
            # Checked in the model's own process, which stays warm for the
            # run's first load of it.
            "key": load["key"],
        }
    return _entry(row, table, resolved.host, request)


def _lora_entry(
    lora: Any, resolved: Any, model_key: str, source: str, allow_model_download: bool
) -> Entry:
    from wfpy import _generation_runtime as gen

    lora_id = gen._lora_id(lora)
    local = Path(lora_id).is_absolute()
    pull = None if local else pull_argv(source, lora=lora.name, host=resolved.host.name)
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
    request = None
    if not local:
        request = {
            "op": "pull",
            "engine": "diffusers",
            "kind": "lora",
            "name": lora.name,
            "model": lora_id,
            "revision": lora.revision,
            "weightName": lora.weight_name,
            "key": model_key,
        }
    return _entry(row, lora, resolved.host, request, within=resolved.model)


def _said(state: str, reason: str, cached: bool | None = None) -> dict[str, Any]:
    return {"state": state, "ready": state == "ready", "cached": cached, "reason": reason}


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
    from wfpy._model_host_client import ModelHostDied, ModelHostError, ModelHostStartError

    try:
        reply = pull()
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
    refused = reply.get("refusedAtLoad")
    at_load: dict[str, Any] = {}
    if isinstance(refused, dict) and refused:
        at_load["refusedAtLoad"] = dict(refused)
        at_load["refusedAtLoadParts"] = dict(reply.get("refusedAtLoadParts") or {})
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


def _look_on_the_hub(needed: Needed, *, every: bool = False, asked: bool = True) -> None:
    """Each model a run may download asked of the hub's index and configs
    where it is not in the cache (``hubLook``, as ``inspect`` reads them, no
    weight fetched): what its load would refuse is said before the download
    of gigabytes, for every refusal before the load
    (`driver.refused_before_load`). A model in the cache is read where it is. With
    ``every`` (``models needed --sizes``) every model is read; ``models
    needed`` without ``--sizes`` (``asked`` false) asks the hub nothing, and
    says such a model ``refusedUnread`` (`hub_not_asked`)."""
    for entry in needed.entries:
        if entry.held_back or not (every or asked):
            continue
        if entry.look is not None:
            entry.look.remote = True
        elif entry.request is not None and entry.row["kind"] == "model":
            entry.request["hubLook"] = True


def hub_not_asked(needed: Needed) -> None:
    """``models needed`` without ``--sizes`` asks the hub nothing: a model
    not here that a run may download is said ``refusedUnread``, since the
    run's own check reads the hub's index and configs of it and may refuse
    it before the download."""
    for entry in needed.entries:
        row = entry.row
        if (
            (entry.request is not None or entry.look is not None)
            and row["kind"] == "model"
            and not entry.held_back
            and row.get("state") == NOT_HERE
            and not row.get("refusedAtLoad")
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
    """What this process can say without a host: a folder or a file on
    this machine's disk, the files an engine lists, a model or a LoRA its
    engine's look found, by wfpy's note of it (`_engine_look`), and one its
    host's library found whole, by the note it left that holds to the disk
    (`driver.noted_ready`, in the cache the host's environment names).
    The entries left for their hosts: listed files placed by hand are, since
    reading gigabytes for their hash is the download process's. ``on_entry``
    is told each as it is read."""
    left: list[Entry] = []
    for entry in needed.entries:
        if (
            only_held_back
            and not entry.held_back
            and not entry.asks_the_load
            and not (entry.request or {}).get("hubLook")
            and not (entry.look is not None and entry.look.remote)
        ):
            continue
        if on_entry is not None:
            on_entry(entry)
        row = entry.row
        if entry.look is not None:
            noted_here = entry.look.without_a_host()
            if noted_here is None:
                left.append(entry)
            else:
                row.update(noted_here)
            continue
        if entry.on_disk is not None:
            row.update(entry.on_disk())
            if row.pop("placed", 0):
                left.append(entry)
            continue
        if entry.request is None:
            path = Path(str(row["model"]))
            if row["kind"] == "lora":
                state, reason = lora_on_disk(path, row.get("weightName"))
            elif path.is_dir():
                state, reason = "ready", "a folder, loaded where it is"
            else:
                state, reason = NOT_HERE, "a folder that does not exist"
            row.update(_said(state, reason, state != NOT_HERE))
            if state == "ready" and entry.folder_request is not None:
                # What its load would refuse, read here where the standard
                # library can (`driver.folder_refusals`), else by its host.
                if not _refused_here(row, str(path), entry.folder_request):
                    left.append(entry)
            continue
        environ = {**os.environ, **dict(getattr(entry.host, "env", None) or {})}
        driver = driver_here()
        if driver is None:
            left.append(entry)
            continue
        cache = driver.hub_cache_of(environ)
        noted = driver.noted_ready(cache, entry.request)
        # Read of every noted model, asked or not: a package a class of it
        # calls unguarded is its host's interpreter's to say (`_refused_here`).
        if noted is not None and _refused_here(
            row, str(noted["path"]), entry.request, noted.get("tasks")
        ):
            row.update(_said("ready", "", True))
            continue
        # Nothing of it is here, and its token may not be sent: said with no
        # host, which would be started for nothing.
        never = driver.never_fetched(cache, entry.request) if entry.fix else ""
        if never:
            row.update(_said(NOT_HERE, never, False), fix=entry.fix)
            continue
        left.append(entry)
    return left


def _refused_here(
    row: dict[str, Any], folder: str, request: dict[str, Any], runs: list[str] | None = None
) -> bool:
    """What a load of ``request`` would refuse, read from ``folder`` here
    (`driver.folder_refusals`), put in ``row``; ``runs``, what the
    model's note says its class runs; False where it needs
    the library or the host's interpreter (a class that calls a package
    unguarded, `driver.CLASS_PACKAGES`), and the host is to be asked."""
    from wfpy._model_host import _model_label

    driver = driver_here()
    refused = driver and driver.folder_refusals(folder, request, _model_label(request), runs=runs)
    if refused is None:
        return False
    if refused:
        row["refusedAtLoad"] = dict(refused)
        row["refusedAtLoadParts"] = dict(refused.parts)
    return True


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
    """Each of ``entries`` asked of its host: a ``pull`` that downloads
    nothing, with the model's key, so that a look of the library is made
    in the model's own process. The caller holds a count of runs. A check of
    files placed by hand says how far it is, on stdout as a run's lines or by
    ``say_line``. ``on_entry`` is told each as it is asked, and None as such a
    check begins, whose own lines say it."""
    from wfpy._model_host_client import REGISTRY, Generations, pull

    gens = generations if generations is not None else Generations()
    for entry in entries:
        if on_entry is not None:
            on_entry(entry if entry.table is None else None)
        row = entry.row
        if entry.look is not None:
            found = entry.look.asked(gens, sizes)
            unfit = [*(row.get("misfits") or []), *found.pop("misfits")]
            row.update(found, **({"misfits": unfit} if unfit else {}))
            continue
        if entry.table is not None:
            name = str(row["name"])
            row.update(
                placed_checked(entry.table, entry.host, gens, say_line=say_line,
                               prefix=name if say_line else f"[wfpy] {name}")
            )  # fmt: skip
            continue
        if entry.request is None:
            # A folder whose agents ask a form of it: its host reads it where
            # it is; whether it is there was said already.
            assert entry.folder_request is not None
            reason = row.get("reason")
            folder_request, spec = entry.folder_request, entry.host

            def asked_of_its_host(
                request: dict[str, Any] = folder_request, spec: Any = spec
            ) -> Any:
                return _ask(request, spec, gens)

            said = asked(asked_of_its_host)
            if said.get("refusedAtLoad"):
                row["refusedAtLoad"] = said["refusedAtLoad"]
                row["refusedAtLoadParts"] = said.get("refusedAtLoadParts") or {}
            elif said["state"] != "ready":
                # Not asked: no refusal on a check not made.
                row["refusedUnread"] = said["reason"]
            row["reason"] = reason
            continue
        request = {**entry.request, **({"sizes": True} if sizes and not entry.fix else {})}
        spec = entry.host

        planned: list[dict[str, Any]] = []

        def asked_of_the_host(
            request: dict[str, Any] = request,
            spec: Any = spec,
            planned: list[dict[str, Any]] = planned,
        ) -> Any:
            host, _ = REGISTRY.host_for(spec, gens)

            def on_event(event: dict[str, Any]) -> None:
                if event.get("event") == "planned":
                    planned.append(event)

            return pull(host, request, on_event=on_event, generations=gens)

        row.update(asked(asked_of_the_host))
        if entry.fix and row["state"] == NOT_HERE:
            row["fix"] = entry.fix
        if planned and planned[-1].get("filesTotal") is not None:
            # The hub's dry look: the whole of what it would fetch, unknown
            # where a file's size is.
            look = planned[-1]
            row["filesTotal"] = look.get("filesTotal")
            row["bytesTotal"] = None if look.get("sizesUnknown") else look.get("bytesTotal")


def _ask(request: dict[str, Any], spec: Any, gens: Any) -> Any:
    from wfpy._model_host_client import REGISTRY, pull

    host, _ = REGISTRY.host_for(spec, gens)
    return pull(host, request, generations=gens)


def _size_said(entry: Entry) -> str:
    from wfpy._generation_runtime import _size

    unfinished = entry.row.get("unfinished")
    if isinstance(unfinished, dict):
        return (
            f"a download that did not finish, {_size(unfinished.get('bytesHave'))} of "
            f"{_size(unfinished.get('bytesTotal'))} here"
        )
    reason = str(entry.row.get("reason") or "")
    if entry.request is None:
        return reason or "not found on this machine"
    return f"not in the Hugging Face cache of host '{entry.row['host']}'"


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
        if entry.look is not None:  # in its engine's words, a download or not
            lines.append(f"    Detail: {str(row['reason']).removesuffix('.')}.")
        elif not isinstance(unfinished, dict):
            lines.append(f"    Detail: {_size_said(entry).removesuffix('.')}.")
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


def refusals_of(row: dict[str, Any], *, by_agent: bool = True) -> list[dict[str, Any]]:
    """Each refusal of a model's load (``refusedAtLoad``) as a person reads
    it, one object each (``refusals`` in ``models needed --json`` and
    ``list --check --json``): ``kind`` (``image-to-video``, ``dtype``,
    ``packages``, ``inputs``, ``task``, ``size``, ``length``, ``links``), ``agent``
    (the agent refused, or None where the refusal is the model's, any agent of it, or
    no agent is named, as in ``list --check``), ``agents`` (the model's
    agents in the workflow), ``model`` (the table's name), ``reason`` (plain
    sentences: who, and what is wrong), ``fix`` (what to do), ``command``
    (a command to copy that fixes it, or None), ``check`` (a command that checks a model, or None)
    and ``detail`` (the technical facts: the load's own words). Made from
    the host's facts (``refusedAtLoadParts``); the text of a refusal is
    made from these (`refusal_lines`), so the two never differ."""
    refused = row.get("refusedAtLoad") or {}
    parts = row.get("refusedAtLoadParts") or {}
    name = str(row.get("name"))
    agents = [str(a) for a in row.get("agents") or []]
    # What an engine does not do for an agent, by its data file
    # (`_engines.misfits`) or its own look: in these words already.
    said: list[dict[str, Any]] = [
        {**{k: v for k, v in no.items() if k != "message"}, "agents": agents}
        for no in row.get("misfits") or []
    ]

    def one(kind: str, agent: Any, reason: str, fix: str, **more: Any) -> None:
        said.append({
            "kind": kind, "agent": agent, "agents": agents, "model": name, "reason": reason,
            "fix": fix, "command": more.get("command"), "check": more.get("check"),
            "detail": str((parts.get(kind) or {}).get("detail") or refused[kind]),
        })  # fmt: skip

    def who(agent: Any, how: str = " as it is set up") -> str:
        # The person's agent first; where none is named, the model's.
        if agent is not None:
            return f"Agent '{agent}' cannot use the model '{name}'."
        if by_agent and agents:
            named = ", ".join(f"'{a}'" for a in agents)
            whom = "Agent" if len(agents) == 1 else "Agents"
            return f"{whom} {named} cannot use the model '{name}'."
        return f"The model '{name}' cannot load{how}."

    for kind in refused:
        facts = parts.get(kind) or {}
        case = facts.get("case")
        if case == "package":
            dists = list(facts.get("packages") or [])
            named = " and ".join(f"'{d}'" for d in dists)
            them = "them" if len(dists) > 1 else "it"
            missing = (
                f"The model host '{facts.get('host')}' is missing the Python "
                f"package{'s' if len(dists) > 1 else ''} {named}, which this model needs"
            )
            if kind == "image-to-video":
                for agent in (row.get("referenceFrom") or agents) if by_agent else [None]:
                    lead = (
                        who(agent)
                        if agent
                        else (f"An agent that gives the model '{name}' a picture cannot use it.")
                    )
                    whose = f"of '{agent}'" if agent else "of such an agent"
                    one(kind, agent, f"{lead} {missing} to make video from a picture.",
                        f"Install {them}, or remove the picture input {whose}.",
                        command=facts.get("install"))  # fmt: skip
            else:
                install = facts.get("install")
                fix = f"Install {them} with: {install}" if install else f"Install {them}."
                if facts.get("fetches"):
                    # Said before the command, which ends the line: what is
                    # copied from it is the command alone.
                    fix = (
                        "This package downloads more models by itself the first time, and wfpy "
                        f"cannot show that download. To install it: {install}"
                    )
                one(kind, None, f"{who(None, '')} {missing}.", fix, command=install)
        elif kind == "image-to-video":
            check = "wfpy models inspect <org/name> --task image-to-video"
            for agent in (row.get("referenceFrom") or agents) if by_agent else [None]:
                if agent is None:
                    lead = f"An agent that gives the model '{name}' a picture cannot use it."
                    gives, whose = "", "such an agent"
                else:
                    lead, whose = who(agent), f"'{agent}'"
                    gives = f", and '{agent}' gives it a picture"
                if case == "unread":
                    reason = (
                        f"{lead} wfpy could not read whether this model can make video from a "
                        f"picture{gives}."
                    )
                    fix = f"Check that the model's files are whole, or give {whose} another model."
                else:
                    reason = f"{lead} This model makes video from text only{gives}."
                    fix = (
                        f"Give {whose} a model that makes video from a picture, or remove its "
                        "picture input."
                    )
                one(kind, agent, reason, fix, check=check)
        elif kind == "dtype":
            part = facts.get("part")
            table = f"[models.{name}]"
            if case == "no-such-part":
                reason = (
                    f"{who(None)} Its table sets a dtype for a part '{part}', which it has not."
                )
                fix = f"In dtype of {table}, name only its parts: {', '.join(facts['parts'])}."
            else:
                at = f" in {facts['dtype']}" if facts.get("dtype") else " at a dtype of its own"
                reason = f"{who(None)} It cannot load its part '{part}'{at}."
                takes = list(facts.get("takes") or [])
                fix = (
                    f'Give the model one dtype (dtype = "bfloat16" in {table}), or set a dtype '
                    f"of its own only for {', '.join(takes)}."
                    if takes
                    else f'Give the model one dtype (dtype = "bfloat16" in {table}).'
                )
            one(kind, None, reason, fix)
        elif kind == "inputs":
            one(kind, None, f"{who(None, '')} {facts.get('reason')}", "Choose another model.")
        elif kind == "links":
            from wfpy._listed_files import NO_PLACE, NO_PLACE_FIX

            one(kind, None, f"{who(None, '')} {NO_PLACE}", NO_PLACE_FIX)
        elif kind == "task":
            of_agents = dict(facts.get("agents") or {}) if by_agent else {}
            for agent, asked_of in sorted(of_agents.items()) or [(None, facts)]:
                reason, fix, to_check = _task_said(asked_of, agent)
                one(kind, agent, f"{who(agent, '')} {reason}", fix, check=to_check)
        elif kind == "size":
            multiple = facts.get("multiple")
            nearest = dict(facts.get("takes") or {})
            wanted = sorted(dict(facts.get("asked") or {}).items())
            for agent, size in wanted if by_agent else [(None, None)]:
                if agent is None:
                    reason = (
                        f"{who(None, '')} This model makes videos whose width and height "
                        f"divide by {multiple}."
                    )
                    fix = (
                        f"Use a width and a height that divide by {multiple} in "
                        "options['size']."
                    )
                    one(kind, None, reason, fix)
                    continue
                use = " or ".join(nearest.get(agent) or [])
                one(kind, agent,
                    f"{who(agent)} This model makes videos whose width and height divide by "
                    f"{multiple}, and '{agent}' asks for {size}.",
                    f"Use {use} in options['size'] of '{agent}'.")  # fmt: skip
        elif kind == "length":
            most = facts.get("longest")
            asked = dict(facts.get("asked") or {})
            for agent, seconds in sorted(asked.items()) if by_agent else [(None, None)]:
                if agent is None:
                    reason = f"{who(None, '')} This model makes at most {most} seconds of sound."
                    fix = f"Ask for {most} seconds or less in options['seconds']."
                else:
                    reason = (
                        f"{who(agent)} This model makes at most {most} seconds of sound, and "
                        f"'{agent}' asks for {seconds:g}."
                    )
                    fix = f"Ask for {most} seconds or less in options['seconds'] of '{agent}'."
                one(kind, agent, reason, fix)
        else:
            one(kind, None, f"{who(None)}", "Read the detail.")
    return said


#: What a model makes, and the file types of the ports an agent makes it at.
_MAKES = {
    "image": ("pictures", ".png, .jpg or .webp"),
    "video": ("videos", ".mp4 or .gif"),
    "audio": ("sounds", ".wav, .flac, .mp3 or .ogg"),
}


def _task_said(facts: dict[str, Any], agent: str | None) -> tuple[str, str, str | None]:
    """Why a model's class does not do what an agent asks of it
    (`driver._check_class`), what to do, and the command that checks
    another model: what the model is for first, then the agent."""
    from wfpy._hub_models import TASKS

    case, task = facts.get("case"), str(facts.get("task") or "")
    who = f"'{agent}'" if agent is not None else "the agent"
    check = f"wfpy models inspect <org/name> --task {task}" if task in TASKS else None
    if case == "makes":
        wanted, _ = _MAKES["image" if task == "inpainting" else task.rpartition("-")[2]]
        if facts.get("makes") is None:
            return (
                f"wfpy cannot make {wanted} with this model.",
                f"Give {who} a model that makes {wanted}.",
                check,
            )
        makes, exts = _MAKES[str(facts.get("makes"))]
        return (
            f"This model makes {makes}, and the outputs of {who} are {wanted}.",
            f"Give {who} a model that makes {wanted}, or make its outputs {makes} ({exts}).",
            check,
        )
    if case == "needs-picture":
        return (
            f"This model makes a video from a picture, and {who} gives it none.",
            f"Give {who} a picture input, or a model that makes video from text.",
            check,
        )
    if case == "not-text-to-image" and agent is None:
        return (
            "wfpy cannot make a picture, a video or a sound with this model.",
            "Choose another model.",
            None,
        )
    if case == "not-text-to-image":
        return (
            "This model can only change a picture. wfpy needs one that can also make a picture "
            "from text."
            if facts.get("fromPicture")
            else "This model does not make pictures from text, and wfpy needs one that does.",
            f"Give {who} a model that makes pictures from text.",
            "wfpy models inspect <org/name> --task text-to-image",
        )
    if case == "no-such-form":
        mask = facts.get("form") == "inpainting"
        cannot = "repaint a part of a picture" if mask else "start from a picture"
        given = "a picture and a mask" if mask else "a picture"
        remove = "mask" if mask else "picture"
        return (
            f"This model cannot {cannot}, and {who} gives it {given}.",
            f"Give {who} a model that can, or remove its {remove} input.",
            check,
        )
    if case == "not-cancellable":
        return (
            "wfpy runs only models it can stop part way through, and it cannot stop this one.",
            "Choose another model.",
            check,
        )
    return (
        "The diffusers library of its model host does not have the code this model needs, and "
        "wfpy runs no code that comes with a model.",
        "Choose another model, or install a newer diffusers in the Python of the model host.",
        check,
    )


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
        if entry.look is not None and entry.row["state"] == "unchecked":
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
    "lora_on_disk",
    "needed_for",
    "of_plan",
    "refusal",
]
