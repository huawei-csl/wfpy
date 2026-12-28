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
no table defines refuses the run (``LocalModels.refuse_unknown``), as
before; ``unread`` says it with ``refusesRun``.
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

from wfpy._model_host_client import REGISTRY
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
    #: For a folder whose agents ask a form of it (a reference to a video
    #: model): the ``pull`` that asks its host whether the model takes it,
    #: read where it is (``_model_host``'s pull of a folder with ``forms``).
    folder_request: dict[str, Any] | None = None

    @property
    def held_back(self) -> bool:
        """Whether this run may not download it."""
        return not self.row["mayDownload"]["allowed"]

    @property
    def missing(self) -> bool:
        """Not here, and this run may not download it: what refuses a run."""
        return self.row.get("state") == NOT_HERE and self.held_back

    @property
    def asks_a_form(self) -> bool:
        """An agent of it gives a reference: its host is asked whether the
        model takes one, whatever the run may download."""
        return bool((self.request or self.folder_request or {}).get("forms"))

    @property
    def form_refused(self) -> bool:
        """An agent gives it a reference it cannot take: what refuses a run
        as a missing model does."""
        return bool(self.row.get("formsRefused"))


@dataclasses.dataclass
class Needed:
    file: str
    workflow: str
    entries: list[Entry] = dataclasses.field(default_factory=list)
    unread: list[dict[str, Any]] = dataclasses.field(default_factory=list)

    def missing(self) -> list[Entry]:
        return [e for e in self.entries if e.missing]

    def refused(self) -> list[Entry]:
        return [e for e in self.entries if e.form_refused]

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
            "needed": [e.row for e in self.entries],
            "missing": [e.row["name"] for e in self.missing()],
            "refused": [e.row["name"] for e in self.refused()],
            "unread": self.unread,
        }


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


def of_plan(plan: Any, source: str, *, allow_model_download: bool = False) -> Needed:
    """Every model and LoRA the ``local`` generation agents of ``plan`` name,
    at every depth, whether or not a firing reaches them, resolved as a run
    resolves them; nothing is asked of a host here."""
    from wfpy import _generation_runtime as gen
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
            except gen.UnknownModel as exc:
                needed.unread.append(
                    {"agent": instance, "model": str(spec.model), "reason": str(exc),
                     "refusesRun": True}
                )  # fmt: skip
                continue
            except Exception as exc:  # noqa: BLE001 - its firing fails with it
                needed.unread.append(
                    {"agent": instance, "model": str(spec.model), "reason": str(exc),
                     "refusesRun": False}
                )  # fmt: skip
                continue
            if table.engine == "fake":
                continue  # nothing to fetch
            key = str(load["key"])
            entry = models.get(key)
            if entry is None:
                entry = models[key] = _model_entry(
                    table, resolved, revision, variant, load, source, allow_model_download
                )
            entry.row["agents"].append(instance)
            if forms:
                # Asked of the cache with the model: a reference its model
                # cannot take refuses the run as a missing model does.
                entry.row.setdefault("referenceFrom", []).append(instance)
                if entry.request is None:
                    entry.host = resolved.host
                    entry.folder_request = {
                        "op": "pull", "engine": table.engine, "model": entry.row["model"],
                        "download": False, "key": key, "forms": forms,
                    }  # fmt: skip
                else:
                    entry.request["forms"] = sorted({*entry.request.get("forms", []), *forms})
            for lora, _weight in found_loras:
                lora_key = (resolved.host, lora.name, gen._lora_id(lora), lora.revision,
                            lora.weight_name)  # fmt: skip
                lora_entry = loras.get(lora_key)
                if lora_entry is None:
                    lora_entry = loras[lora_key] = _lora_entry(
                        lora, resolved, key, source, allow_model_download
                    )
                lora_entry.row["agents"].append(instance)

    walk(plan, set(), "")
    needed.entries = [*models.values(), *loras.values()]
    return needed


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
    pull = None
    if not local:
        pull = ["wfpy", "models", "pull", table.name]
        if revision and revision != table.revision:
            pull += ["--revision", str(revision)]
        pull += _workspace_flag(source)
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
            "tokenEnv": table.token_env,
            "download": False,
            # Checked in the model's own process, which stays warm for the
            # run's first load of it.
            "key": load["key"],
        }
    return Entry(row=row, host=None if local else resolved.host, request=request)


def _lora_entry(
    lora: Any, resolved: Any, model_key: str, source: str, allow_model_download: bool
) -> Entry:
    from wfpy import _generation_runtime as gen

    lora_id = gen._lora_id(lora)
    local = Path(lora_id).is_absolute()
    pull = None
    if not local:
        pull = ["wfpy", "models", "pull", "--lora", lora.name]
        if resolved.host.name != "default":
            pull += ["--host", resolved.host.name]
        pull += _workspace_flag(source)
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
            "tokenEnv": lora.token_env,
            "download": False,
            "key": model_key,
        }
    return Entry(row=row, host=None if local else resolved.host, request=request)


def _said(state: str, reason: str, cached: bool | None = None) -> dict[str, Any]:
    return {"state": state, "ready": state == "ready", "cached": cached, "reason": reason}


def lora_on_disk(path: Path, weight_name: Any) -> tuple[str, str]:
    """The state of a LoRA read where it is, as a host would choose its
    file (``_model_host._lora_in``): the file is found, not read."""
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
    if reply.get("cached"):
        said = _said("ready", "", True)
        if isinstance(reply.get("formsRefused"), dict) and reply["formsRefused"]:
            said["formsRefused"] = dict(reply["formsRefused"])
        return said
    checked = _said(NOT_HERE, str(reply.get("reason") or ""), False)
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
    ask_hosts(needed, look_here(needed, only_held_back=only_held_back), sizes, generations)


def look_here(needed: Needed, *, only_held_back: bool) -> list[Entry]:
    """What this process can say without a host: a folder or a file on
    this machine's disk, and a model or a LoRA its host's library found
    whole, by the note it left that holds to the disk
    (`_model_host.noted_ready`, in the cache the host's environment names).
    The entries left for their hosts."""
    from wfpy import _model_host

    left: list[Entry] = []
    for entry in needed.entries:
        if only_held_back and not entry.held_back and not entry.asks_a_form:
            continue
        row = entry.row
        if entry.request is None:
            path = Path(str(row["model"]))
            if row["kind"] == "lora":
                state, reason = lora_on_disk(path, row.get("weightName"))
            elif path.is_dir():
                state, reason = "ready", "a folder, loaded where it is"
            else:
                state, reason = NOT_HERE, "a folder that does not exist"
            row.update(_said(state, reason, state != NOT_HERE))
            if state == "ready" and entry.asks_a_form:
                left.append(entry)
            continue
        environ = {**os.environ, **dict(getattr(entry.host, "env", None) or {})}
        cache = _model_host.hub_cache_of(environ)
        # A form is the library's to say, in the model's own process.
        if not entry.asks_a_form and _model_host.noted_ready(cache, entry.request) is not None:
            row.update(_said("ready", "", True))
            continue
        left.append(entry)
    return left


def ask_hosts(
    needed: Needed,
    entries: list[Entry],
    sizes: bool = False,
    generations: Any = None,
) -> None:
    """Each of ``entries`` asked of its host: a ``pull`` that downloads
    nothing, with the model's key, so that a look of the library is made
    in the model's own process. The caller holds a count of runs."""
    from wfpy._model_host_client import REGISTRY, Generations, pull

    gens = generations if generations is not None else Generations()
    for entry in entries:
        row = entry.row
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
            if said.get("formsRefused"):
                row["formsRefused"] = said["formsRefused"]
            elif said["state"] != "ready":
                # The form could not be asked: no refusal on a check not made.
                row["formsUnchecked"] = said["reason"]
            row["reason"] = reason
            continue
        request = {**entry.request, **({"sizes": True} if sizes else {})}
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
    """The words of a run refused for what it needs: what is missing, with
    an unfinished download's size, and the one command that fetches each."""
    from wfpy import connectors
    from wfpy._generation_runtime import _BARE_KEY, _home_path, _shown_path

    refused = []
    for entry in needed.refused():
        row = entry.row
        for whom in row.get("referenceFrom") or row["agents"]:
            for why in row["formsRefused"].values():
                refused.append(f"  agent {whom} gives model '{row['name']}' a reference: {why}")
    if not needed.missing():
        return "\n".join(
            ["this run gives a model a reference image it cannot take:", *refused,
             "Give that agent a model whose image-to-video form runs (wfpy models inspect "
             "<org/name> --task image-to-video), or no image input"]
        )  # fmt: skip
    lines = ["this run needs models that are not on this machine, and it may not download them:"]
    if refused:
        lines = [*refused, *lines]
    pulls: list[str] = []
    grants: list[str] = []
    here = Path.cwd()
    for entry in needed.missing():
        row = entry.row
        what = "model" if row["kind"] == "model" else "lora"
        revision = f" at {str(row['revision'])[:7]}" if row.get("revision") else ""
        agents = row["agents"]
        for_whom = f"agent{'s' if len(agents) != 1 else ''} {', '.join(agents)}"
        lines.append(
            f"  {what} '{row['name']}' ({row['model']}{revision}), for {for_whom}: "
            f"{_size_said(entry)}"
        )
        if row["pull"]:
            pulls.append(shlex.join(_short_pull(row["pull"], source, here)))
            name = str(row["name"])
            key = name if _BARE_KEY.fullmatch(name) else json.dumps(name)
            grants.append(f"[{'models' if what == 'model' else 'loras'}.{key}]")
    workflow = _shown_path(str(source)) if source else "<workflow>.py"
    if pulls:
        # The ways the firing's refusal gives (`_generation_runtime._not_cached`),
        # in its order.
        lines.append(f"Fetch them first:               {'; '.join(pulls)}")
        lines.append(f"Or let this run download them:  wfpy run {workflow} --allow-model-download")
        lines.append(
            f"Or allow them on this machine:  download = true in {', '.join(grants)} of "
            f"{_home_path(connectors.user_file())}"
        )
    lines.append(
        f"Or run without this check:      wfpy run {workflow} --allow-missing-models "
        "(a firing that needs one fails as before)"
    )
    return "\n".join(lines)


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
    unless another run holds them."""
    if allow_missing_models:
        return False
    # With --allow-model-download only a folder or a file read where it is
    # is held back: it is looked at on this machine's disk, no host asked.
    needed = of_plan(plan, source or "", allow_model_download=allow_model_download)
    left = look_here(needed, only_held_back=True)
    if left:
        # Counted by the hold's token, in one store: given back by the
        # wrapper of run() whatever ends it before its body took it.
        REGISTRY.run_started(hold.token)
        try:
            ask_hosts(needed, left)
        except BaseException:
            hold.give_back()
            raise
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
