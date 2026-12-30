"""Checkpoints: the state of a run between two firings, saved and restored.

Between two firings a run is fully described by its queues, each actor's
state, each control node's progress, the shared context and, recursively, the
same for every nested workflow. A run that fails writes that state to
``run.wf-checkpoint.json``; ``run(..., resume_from=...)`` builds the plan from
the current source, restores it, and carries on. See
``docs/proposals/resume.md``.

Values are written as JSON with type tags for what JSON lacks. An object of a
class of the user's is written by name, as its class and its attributes, and
read back by making the class's object and setting them -- so it survives the
class gaining a method or changing one, which is what a fix does between a
failure and its resume. Pickle is the fallback, for an object that defines its
own way of being saved, or one the attributes do not describe (a subclass of a
builtin container). A value neither can write -- a lock, an open file, an
object of a class defined inside a function -- makes the checkpoint not
resumable, and the file names it.
"""

from __future__ import annotations

import base64
import datetime
import decimal
import enum
import hashlib
import importlib
import json
import logging
import pickle
import uuid
from pathlib import Path
from typing import Any

from wfpy._run_artifacts import _write_text_atomic
from wfpy.types import File, Resource

logger = logging.getLogger("wfpy")

CHECKPOINT = "run.wf-checkpoint.json"
VERSION = 1
_TAG = "$wfType"


class NotResumable(ValueError):
    """A value a checkpoint cannot hold."""


# ── Values ────────────────────────────────────────────────────────────────


def encode(value: Any, where: str) -> Any:
    """*value* as JSON, tagged where JSON alone would lose what it is.

    Builtins are matched by their exact type: a subclass (a ``Counter``, a
    named tuple, an ``IntEnum``) is more than its base, and written as the
    object it is.
    """
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if isinstance(value, File):
        return {
            _TAG: "file",
            "path": value.path,
            "ext": value.ext,
            "validate": list(value.validate),
        }
    if isinstance(value, Resource):
        return {
            _TAG: "resource",
            "path": value.path,
            "ext": value.ext,
            "validate": list(value.validate),
            "kind": value.kind,
        }
    if isinstance(value, Path):
        return {_TAG: "path", "path": str(value)}
    if kind is list:
        return [encode(item, f"{where}[{i}]") for i, item in enumerate(value)]
    if kind is tuple:
        return {
            _TAG: "tuple",
            "items": [encode(item, f"{where}[{i}]") for i, item in enumerate(value)],
        }
    if kind in (set, frozenset):
        return {
            _TAG: kind.__name__,
            "items": [encode(item, f"{where}{{}}") for item in value],
        }
    if kind is bytes:
        return {_TAG: "bytes", "base64": base64.b64encode(value).decode("ascii")}
    if kind is dict:
        if all(type(key) is str for key in value) and _TAG not in value:
            return {key: encode(item, f"{where}.{key}") for key, item in value.items()}
        return {
            _TAG: "dict",
            "items": [
                [encode(k, f"{where}<key>"), encode(v, f"{where}[{k!r}]")] for k, v in value.items()
            ],
        }
    if isinstance(value, enum.Enum):
        return {_TAG: "enum", "type": _type_name(kind), "name": value.name}
    if kind is datetime.datetime:
        return {_TAG: "datetime", "iso": value.isoformat()}
    if kind is datetime.date:
        return {_TAG: "date", "iso": value.isoformat()}
    if kind is datetime.time:
        return {_TAG: "time", "iso": value.isoformat()}
    if kind is datetime.timedelta:
        return {_TAG: "timedelta", "seconds": value.total_seconds()}
    if kind is decimal.Decimal:
        return {_TAG: "decimal", "value": str(value)}
    if kind is uuid.UUID:
        return {_TAG: "uuid", "value": str(value)}
    if kind is complex:
        return {_TAG: "complex", "real": value.real, "imag": value.imag}
    return _encode_object(value, where)


def _type_name(cls: type) -> str:
    return f"{cls.__module__}:{cls.__qualname__}"


def _import_type(name: str) -> Any:
    module_name, _, qualname = name.partition(":")
    target: Any = importlib.import_module(module_name)
    for part in qualname.split("."):
        target = getattr(target, part)
    return target


def _importable(cls: type) -> bool:
    """Whether the class can be found again by its name."""
    if "<locals>" in cls.__qualname__:
        return False
    try:
        return bool(_import_type(_type_name(cls)) is cls)
    except Exception:
        return False


_SAVING_HOOKS = (
    "__reduce__",
    "__reduce_ex__",
    "__getstate__",
    "__setstate__",
    "__getnewargs__",
    "__getnewargs_ex__",
)


def _described_by_attributes(cls: type) -> bool:
    """Whether setting its attributes on a bare instance rebuilds one.

    True for an ordinary class written in Python. False for a class that says
    how it is saved itself (it knows better), for one built on a builtin
    container (its contents are not attributes), and for one implemented in C
    (a lock has no attributes, and a bare one is not the lock).
    """
    # Somewhere to keep attributes: an instance __dict__, or __slots__ declared
    # in Python. A type implemented in C (a lock) has neither, whatever its
    # module says.
    keeps_attributes = cls.__dictoffset__ != 0 or any(
        "__slots__" in base.__dict__ for base in cls.__mro__ if base is not object
    )
    if not keeps_attributes:
        return False
    if any(base.__module__ == "builtins" and base is not object for base in cls.__mro__):
        return False
    return all(getattr(cls, hook, None) is getattr(object, hook, None) for hook in _SAVING_HOOKS)


def _attributes(value: Any) -> dict[str, Any]:
    state = dict(vars(value)) if hasattr(value, "__dict__") else {}
    for cls in type(value).__mro__:
        slots = cls.__dict__.get("__slots__", ())
        for slot in [slots] if isinstance(slots, str) else slots:
            if slot not in ("__dict__", "__weakref__") and hasattr(value, slot):
                state[slot] = getattr(value, slot)
    return state


def _encode_object(value: Any, where: str) -> Any:
    cls = type(value)
    reason = ""
    if _importable(cls) and _described_by_attributes(cls):
        try:
            return {
                _TAG: "object",
                "type": _type_name(cls),
                "state": {
                    name: encode(item, f"{where}.{name}")
                    for name, item in _attributes(value).items()
                },
            }
        except NotResumable as exc:
            reason = str(exc)
    try:
        data = pickle.dumps(value)
    except Exception as exc:
        raise NotResumable(
            reason or f"{where}: a {cls.__qualname__} cannot be saved ({exc})"
        ) from exc
    return {
        _TAG: "pickle",
        "type": _type_name(cls),
        "base64": base64.b64encode(data).decode("ascii"),
    }


def decode(value: Any) -> Any:
    """The value :func:`encode` wrote."""
    if isinstance(value, list):
        return [decode(item) for item in value]
    if not isinstance(value, dict):
        return value
    tag = value.get(_TAG)
    if tag is None:
        return {key: decode(item) for key, item in value.items()}
    if tag == "file":
        return File(
            value["path"], ext=value.get("ext", ""), validate=list(value.get("validate", []))
        )
    if tag == "resource":
        return Resource(
            value["path"],
            ext=value.get("ext", ""),
            validate=list(value.get("validate", [])),
            kind=value.get("kind", ""),
        )
    if tag == "path":
        return Path(value["path"])
    if tag == "tuple":
        return tuple(decode(item) for item in value["items"])
    if tag == "set":
        return {decode(item) for item in value["items"]}
    if tag == "frozenset":
        return frozenset(decode(item) for item in value["items"])
    if tag == "bytes":
        return base64.b64decode(value["base64"])
    if tag == "dict":
        return {decode(k): decode(v) for k, v in value["items"]}
    if tag == "enum":
        return _import_type(value["type"])[value["name"]]
    if tag == "datetime":
        return datetime.datetime.fromisoformat(value["iso"])
    if tag == "date":
        return datetime.date.fromisoformat(value["iso"])
    if tag == "time":
        return datetime.time.fromisoformat(value["iso"])
    if tag == "timedelta":
        return datetime.timedelta(seconds=value["seconds"])
    if tag == "decimal":
        return decimal.Decimal(value["value"])
    if tag == "uuid":
        return uuid.UUID(value["value"])
    if tag == "complex":
        return complex(value["real"], value["imag"])
    if tag == "object":
        cls = _import_type(value["type"])
        obj = cls.__new__(cls)
        for name, item in value["state"].items():
            # Through `object`, so a frozen dataclass or a class guarding its
            # own __setattr__ is rebuilt as it was, not refused.
            object.__setattr__(obj, name, decode(item))
        return obj
    if tag == "pickle":
        return pickle.loads(base64.b64decode(value["base64"]))
    if tag == "dataclass":  # written by the first checkpoints
        return _import_type(value["type"])(
            **{name: decode(item) for name, item in value["fields"].items()}
        )
    raise ValueError(f"unknown checkpoint value tag {tag!r}")


# ── The plan ──────────────────────────────────────────────────────────────


def graph_fingerprint(plan: Any) -> str:
    """What must not change for a checkpoint to fit: actors, kinds, queues."""
    return (
        "sha256:"
        + hashlib.sha256(json.dumps(_graph_shape(plan), sort_keys=True).encode("utf-8")).hexdigest()
    )


def _graph_shape(plan: Any) -> dict[str, Any]:
    """Every edge the source writes: the plan's queues, and a nested
    workflow's output edges (`runner._Outlet`, which are no queue), each
    with the queues it puts on, so that a child whose output port another
    node feeds is another graph. A plan with no such edge says none, as
    before them."""
    shape: dict[str, Any] = {
        "actors": [
            [a.name, a.kind, type(a.instance).__name__]
            + ([_graph_shape(a.sub_plan)] if a.sub_plan is not None else [])
            for a in plan.actors
        ],
        "queues": [q.id for q in plan.all_queues],
    }
    outlets = getattr(plan, "outlets", None)
    if outlets:
        shape["outlets"] = [[o.id, [t.id for t in o.targets]] for o in outlets]
    return shape


def _instance_state(actor: Any) -> dict[str, Any]:
    names = list(getattr(actor.meta, "state_fields", None) or {})
    names += [n for n in ("_wfpy_schedule_state", "_wfpy_source_emitted") if n not in names]
    return {name: getattr(actor.instance, name) for name in names if hasattr(actor.instance, name)}


def _agent_spec(actor: Any) -> Any:
    return getattr(actor.meta, "agent_spec", None) if actor.kind == "agent" else None


def conversation_owner(actor: Any) -> dict[str, Any]:
    """Whose conversation an agent's saved state holds: whether the agent was
    stateful, and its class. Written beside the conversation, so that a
    resume gives it back only to the agent it was."""
    spec = _agent_spec(actor)
    if spec is None:
        return {}
    return {"stateful": bool(spec.stateful), "entityName": type(actor.instance).__name__}


def resumes_conversation(actor: Any, saved: dict[str, Any]) -> bool:
    """Whether *actor* takes back the conversation *saved* holds (its history,
    as the requests of its next firings, and its CLI sessions).

    Only a stateful agent has a conversation to take back, and only its own:
    *saved* must say that it was written by a stateful agent of the same
    class. An agent that was not stateful kept its history to be shown, not
    sent, and its last session was one firing's alone. A saved state from
    before this rule says neither, and counts as not stateful.
    """
    spec = _agent_spec(actor)
    return (
        spec is not None
        and bool(spec.stateful)
        and saved.get("stateful") is True
        and saved.get("entityName") == type(actor.instance).__name__
    )


def actor_state(actor: Any, enc: Any, at: str) -> dict[str, Any]:
    """An actor's own state -- not a control node's -- written with *enc*.

    Its task fields and the runtime attributes wfpy keeps on the instance, and
    an agent's budget, conversation and CLI sessions, with whose conversation
    it is. Shared by the checkpoint and the firing journal, so both carry the
    same state.
    """
    entry: dict[str, Any] = {
        "state": {
            name: enc(value, f"{at}.{name}") for name, value in _instance_state(actor).items()
        }
    }
    if actor.agent_fire_budget is not None:
        entry["agentFireBudget"] = actor.agent_fire_budget
    entry.update(conversation_owner(actor))
    if actor.chat_history:
        entry["chatHistory"] = enc(actor.chat_history, f"{at}.chatHistory")
        # Beside the history, not in its messages: a run of a wfpy that
        # does not know the key resumes a history it would send otherwise.
        from wfpy._agent_io_runtime import reply_ends_record

        reply_ends = reply_ends_record(actor)
        if reply_ends:
            entry["replyEnds"] = reply_ends
    if actor.agent_cli_session_ids:
        entry["agentCliSessionIds"] = dict(actor.agent_cli_session_ids)
    return entry


def restore_actor_state(actor: Any, entry: dict[str, Any]) -> None:
    """Put back what :func:`actor_state` wrote.

    An agent's conversation comes back as :func:`resumes_conversation` says.
    A stateful agent that may not take it back starts a new one. An agent that
    is not stateful gets its history back, to be shown, and no session. An
    entry that carries neither leaves the actor as it is, so a conversation
    `--resume-chat-from` put there before this stays.
    """
    for field, value in (entry.get("state") or {}).items():
        setattr(actor.instance, field, decode(value))
    if "agentFireBudget" in entry:
        actor.agent_fire_budget = entry["agentFireBudget"]
    spec = _agent_spec(actor)
    if spec is None:
        if "chatHistory" in entry:
            actor.chat_history = decode(entry["chatHistory"])
        if "agentCliSessionIds" in entry:
            actor.agent_cli_session_ids = dict(entry["agentCliSessionIds"])
        return
    if "chatHistory" not in entry and "agentCliSessionIds" not in entry:
        return
    from wfpy._agent_io_runtime import bound_chat_history, restore_reply_ends, trim_chat_history

    history = decode(entry["chatHistory"]) if "chatHistory" in entry else []
    recorded = list(history)
    sessions = dict(entry.get("agentCliSessionIds") or {})
    if not spec.stateful:
        from wfpy._generation_runtime import generation_transport

        # A model keeps no history, and a generation agent's context budget
        # is not read (a value no conversing agent takes is accepted there).
        if generation_transport(spec.transport) is None:
            history = bound_chat_history(history, spec.context_budget)
        actor.chat_history = history
        restore_reply_ends(actor, recorded, entry)
        actor.agent_cli_session_ids = {}
        return
    if not resumes_conversation(actor, entry):
        if history:
            # Said, and not only dropped: a state written before the rule names
            # no owner, and a renamed class is another agent.
            logger.warning(
                "%s: the saved conversation is not this agent's (recorded stateful=%s "
                "for %s, now stateful=True for %s): it starts afresh",
                actor.name,
                entry.get("stateful"),
                entry.get("entityName"),
                type(actor.instance).__name__,
            )
        history, sessions = [], {}
    actor.chat_history = trim_chat_history(history, spec.context_budget)
    restore_reply_ends(actor, recorded, entry)
    actor.agent_cli_session_ids = sessions


def capture(plan: Any, problems: list[str], where: str = "") -> dict[str, Any]:
    """The state of *plan* and its sub-plans; what cannot be saved goes to *problems*."""

    def enc(value: Any, at: str) -> Any:
        try:
            return encode(value, at)
        except NotResumable as exc:
            problems.append(str(exc))
            return None

    queues = [
        {
            "id": q.id,
            "tokens": [enc(token, f"{where}{q.id}[{i}]") for i, token in enumerate(list(q.items))],
        }
        for q in plan.all_queues
    ]
    actors: dict[str, Any] = {}
    for actor in plan.actors:
        at = f"{where}{actor.name}"
        entry: dict[str, Any] = {"fireCount": actor.fire_count}
        if actor.pending is not None:
            entry["pending"] = enc(actor.pending, f"{at}.pending")
        if actor.kind.startswith("control-"):
            control = {
                "initialized": actor._control_initialized,
                "conditionUsed": getattr(actor, "_control_condition_used", False),
                "iterUsed": getattr(actor, "_control_iter_used", False),
            }
            if hasattr(actor, "_loop_source"):
                control["loopSource"] = enc(actor._loop_source, f"{at}.iterable")
                control["loopIndex"] = actor._loop_index
            entry["control"] = control
        else:
            entry.update(actor_state(actor, enc, at))
        if actor.sub_plan is not None:
            entry["subPlan"] = capture(actor.sub_plan, problems, f"{at}/")
        actors[actor.name] = entry
    return {"queues": queues, "actors": actors}


def restore(plan: Any, saved: dict[str, Any]) -> None:
    """Put *saved* (from :func:`capture`) back into a freshly built *plan*."""
    by_id: dict[str, list[Any]] = {}
    for q in plan.all_queues:
        by_id.setdefault(q.id, []).append(q)
    seen: dict[str, int] = {}
    for entry in saved["queues"]:
        index = seen.get(entry["id"], 0)
        seen[entry["id"]] = index + 1
        q = by_id[entry["id"]][index]
        q.items.clear()
        q.items.extend(decode(token) for token in entry["tokens"])

    actors = {a.name: a for a in plan.actors}
    for name, entry in saved["actors"].items():
        actor = actors[name]
        actor.fire_count = entry["fireCount"]
        actor.pending = decode(entry["pending"]) if "pending" in entry else None
        control = entry.get("control")
        if control is not None:
            actor._control_initialized = control["initialized"]
            actor._control_condition_used = control["conditionUsed"]
            actor._control_iter_used = control["iterUsed"]
            if "loopSource" in control:
                source = decode(control["loopSource"])
                iterator = iter(source)
                for _ in range(control["loopIndex"]):
                    next(iterator)
                actor._loop_source = source
                actor._loop_index = control["loopIndex"]
                actor._loop_iter = iterator
        restore_actor_state(actor, entry)
        if "subPlan" in entry and actor.sub_plan is not None:
            restore(actor.sub_plan, entry["subPlan"])


# ── The file ──────────────────────────────────────────────────────────────


def write_checkpoint(
    plan: Any,
    run_out_dir: Path,
    *,
    workflow_name: str,
    source_path: str | None,
    run_id: str,
    error: dict[str, Any],
    stays: str | None = None,
) -> Path | None:
    """Write ``run.wf-checkpoint.json`` for a run that stopped: whole or not
    at all (`_run_artifacts._write_text_atomic`). None when a stop at once
    gave up on the writes into the run's folder (`cut_writes`). ``stays`` is
    why a resume from it would stop at once in the same place
    (``graph.ControlRefused``): it is then not resumable, and says so."""
    problems: list[str] = []
    state = capture(plan, problems)
    context = {
        "store": _safe(plan.context_store, problems),
        "journal": _safe(plan.context_journal, problems),
        "version": plan.context_version,
        "commitSeq": plan.context_commit_seq,
    }
    checkpoint: dict[str, Any] = {
        "version": VERSION,
        "wfpyVersion": wfpy_version(),
        "graphScheme": GRAPH_SCHEME,
        "controlScheme": CONTROL_SCHEME,
        "runId": run_id,
        "workflowName": workflow_name,
        "sourcePath": source_path,
        "graph": graph_fingerprint(plan),
        "failed": error,
        "resumable": not problems and stays is None,
        **({"notResumable": problems} if problems else {}),
        **({"stopsAgain": stays} if stays is not None else {}),
        "plan": state,
        "context": context,
    }
    path = run_out_dir / CHECKPOINT
    if not _write_text_atomic(path, json.dumps(checkpoint, indent=2)):
        return None
    return path


def _safe(value: Any, problems: list[str]) -> Any:
    try:
        return encode(value, "context")
    except NotResumable as exc:
        problems.append(str(exc))
        return None


def wfpy_version() -> str:
    """The version of the wfpy that runs, as the checkpoint and the journal
    record it (`wfpyVersion`)."""
    from wfpy import __version__

    return str(__version__)


#: How wfpy reads a source into the graph its fingerprint hashes, recorded
#: beside the version (`graphScheme` of the checkpoint and the journal's
#: header), so that a run of a build of the same version that read it
#: otherwise is told so. 2: a nested workflow's output port has no queue of
#: its own (`runner._Outlet`). 3: a port given to `if_()` or `loop()` is a
#: connection (`graph.if_`), where it was a value. A run that records none was
#: made before both.
GRAPH_SCHEME = 3

#: How wfpy runs an `if_` or a `loop` inside another, recorded in the
#: checkpoint (`controlScheme`). 2: each opens its own scope alone, and reads
#: a value written in it each time the scope around it runs
#: (`runner._start_scope`). A checkpoint that records none was made before it.
CONTROL_SCHEME = 2


def graph_changed(where: Path, recorded: Any, scheme: Any = None) -> str:
    """Why a run cannot be resumed when its graph is not the one the plan
    has: the person's wiring, or, for a run of another wfpy (``recorded``,
    the run's `wfpyVersion`, absent before 1.5.0; ``scheme``, its
    `graphScheme`, absent before `GRAPH_SCHEME` 2), wfpy's own reading of
    the same source."""
    now = wfpy_version()
    if recorded == now and scheme == GRAPH_SCHEME:
        return (
            f"{where}: the workflow's graph changed since the run (its actors, their kinds "
            "or its connections). An action's code can change before a resume; its wiring "
            "cannot."
        )
    said = (
        f"{where}: the workflow's graph is not the run's (its actors, their kinds or its "
        "connections)."
    )
    if not (isinstance(recorded, str) and recorded):
        made_by = "a wfpy before 1.5.0"
    elif recorded == now:
        # The same version, another reading of the source: a build between
        # two releases (an install that follows a checkout).
        made_by = f"another build of wfpy {recorded}"
    else:
        made_by = f"wfpy {recorded}"
    return (
        f"{said} The run was made by {made_by}, and this is wfpy {now}, whose graph of the "
        "same source can differ: wfpy 1.5.0 joins two ports connected twice once, and "
        "names a node made without a name (in a comprehension, in a connect()) from its "
        "definition, and a node, an if_ or a loop by the name the statement that makes it "
        "binds it to, which a later second name does not change, and gives a nested "
        "workflow's output port no queue of its own, and connects a port given to if_() "
        "or loop(). If the source "
        "did not change, run the workflow again from its start: a resume, at a step too, "
        "takes the graph the run had. If it did, an "
        "action's code can change before a resume; its wiring cannot."
    )


def load_checkpoint(path: str | Path) -> tuple[Path, dict[str, Any]]:
    """The checkpoint at *path* (a run directory, or the file itself)."""
    checkpoint_path = Path(path).expanduser().resolve()
    if checkpoint_path.is_dir():
        checkpoint_path = checkpoint_path / CHECKPOINT
    if not checkpoint_path.is_file():
        raise FileNotFoundError(
            f"no {CHECKPOINT} at {checkpoint_path}: only a run that failed or was "
            "stopped leaves one"
        )
    checkpoint = _read_whole(checkpoint_path)
    if checkpoint.get("version") != VERSION:
        raise ValueError(
            f"{checkpoint_path}: checkpoint version {checkpoint.get('version')!r} is not {VERSION}"
        )
    return checkpoint_path, checkpoint


#: What every checkpoint `write_checkpoint` writes holds.
_KEYS = ("version", "workflowName", "graph", "resumable", "plan", "context")


def _read_whole(checkpoint_path: Path) -> dict[str, Any]:
    """The checkpoint at *checkpoint_path*, refused in words naming the file
    where it is not one whole: cut short, not JSON, or JSON of another kind
    (a run writes it whole or not at all, so it was changed after)."""

    def not_whole(why: str) -> ValueError:
        return ValueError(
            f"{checkpoint_path} is not a whole checkpoint: {why}; a run writes its "
            "checkpoint whole or not at all, so this file was cut or changed after"
        )

    try:
        checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    except UnicodeDecodeError as exc:
        raise not_whole(f"it is not UTF-8 text (byte {exc.start})") from exc
    except json.JSONDecodeError as exc:
        raise not_whole(
            f"it does not read as JSON ({exc.msg}: line {exc.lineno} column {exc.colno})"
        ) from exc
    if not isinstance(checkpoint, dict):
        raise not_whole(f"it is JSON, but a {type(checkpoint).__name__}, not an object")
    if "version" in checkpoint and checkpoint["version"] != VERSION:
        return checkpoint  # another version's: `load_checkpoint` says which
    missing = [key for key in _KEYS if key not in checkpoint]
    if missing or not isinstance(checkpoint["plan"], dict):
        said = ", ".join(repr(key) for key in missing) or "'plan' as an object"
        raise not_whole(f"it is JSON, but without {said}")
    return checkpoint


def runs_constructs_otherwise(plan: Any, checkpoint: dict[str, Any]) -> bool:
    """Whether the run of *checkpoint* ran the workflow's `if_` and `loop`
    inside others by another rule than this wfpy's (`CONTROL_SCHEME`). What it
    left out of an inner one its checkpoint does not say; its journal says
    which firings ended, and this wfpy's rule the ones that are left."""
    return checkpoint.get("controlScheme") != CONTROL_SCHEME and _constructs_in_constructs(plan)


def _constructs_in_constructs(plan: Any) -> bool:
    return any(
        (actor.control is not None and plan.scopes[actor.scope_id].parent_id is not None)
        or (actor.sub_plan is not None and _constructs_in_constructs(actor.sub_plan))
        for actor in plan.actors
    )


def _stopped_in_scopes_below(plan: Any, saved: dict[str, Any]) -> bool:
    """Whether *saved* (from :func:`capture`) stopped a construct running a
    scope that is not its own.

    A wfpy before `CONTROL_SCHEME` 2 opened, with a loop's body or a branch,
    every scope below it. A value written in an inner construct reads as used
    there, and the scope it was running in is held by the outer one: nothing
    says whether it is still to run for this item, and a resume that took it
    as it stands left its nodes out."""
    actors = saved.get("actors") or {}
    for actor in plan.actors:
        entry = actors.get(actor.name) or {}
        if actor.control is not None and "pending" in entry:
            if not set(entry["pending"]["scopes"]) <= set(actor.control.scopes.values()):
                return True
        if actor.sub_plan is not None and "subPlan" in entry:
            if _stopped_in_scopes_below(actor.sub_plan, entry["subPlan"]):
                return True
    return False


def _not_from_here(checkpoint_path: Path) -> str:
    """Why a run `_stopped_in_scopes_below` is not continued from its
    checkpoint, and what to do. The run's own journal is taken in its place
    where it has one (`runner.run`): what comes here has none, or is where
    the run being continued started."""
    from wfpy._journal_runtime import continues

    said = (
        f"{checkpoint_path}: this wfpy cannot go on from this checkpoint. An earlier wfpy made "
        "it, inside a loop or a branch that holds another if_ or loop, and it does not say "
        "which of the inner ones were still to run. "
    )
    if continues(checkpoint_path.parent):
        return said + (
            f"Continue the run that made it, {checkpoint_path.parent}, whose journal says what "
            "it had done; or run the workflow again from its start."
        )
    return said + (
        "The run has no journal beside it to go on from. Continue it with the wfpy that made "
        "it, or run the workflow again from its start."
    )


def restore_checkpoint(
    plan: Any, workflow_name: str, checkpoint_path: Path, checkpoint: dict[str, Any]
) -> None:
    """Check *checkpoint* fits *plan*, then put it back."""
    if checkpoint.get("workflowName") != workflow_name:
        raise ValueError(
            f"{checkpoint_path} is a run of {checkpoint.get('workflowName')!r}, "
            f"not {workflow_name!r}"
        )
    stays = checkpoint.get("stopsAgain")
    if checkpoint.get("notResumable") or not (stays or checkpoint.get("resumable", False)):
        reasons = "; ".join(checkpoint.get("notResumable") or ["no reason recorded"])
        raise ValueError(
            f"{checkpoint_path} cannot be resumed: {reasons}. Its run cannot be continued "
            "(its journal could not restore that state either): run it again at a step "
            "(--at-step), every firing after it run again, or from its start"
        )
    if checkpoint.get("graph") != graph_fingerprint(plan):
        raise ValueError(
            graph_changed(
                checkpoint_path, checkpoint.get("wfpyVersion"), checkpoint.get("graphScheme")
            )
        )
    if stays:
        raise ValueError(
            f"{checkpoint_path} cannot be resumed: {stays}. Change what sends it, then run the "
            "workflow again from its start, or at a step before it was sent (--at-step; the "
            "record's resumableAtStep is the last one)"
        )
    if _stopped_in_scopes_below(plan, checkpoint["plan"]):
        raise ValueError(_not_from_here(checkpoint_path))
    context = checkpoint.get("context") or {}
    try:
        restore(plan, checkpoint["plan"])
        plan.context_store = decode(context.get("store")) or {}
        plan.context_journal = decode(context.get("journal")) or []
    except Exception as exc:
        # A class that moved or was renamed, or a pickled value its class no
        # longer reads: the checkpoint is fine, the code no longer fits it.
        raise ValueError(
            f"{checkpoint_path}: a saved value cannot be read back with the current "
            f"code: {type(exc).__name__}: {exc}"
        ) from exc
    plan.context_version = context.get("version", plan.context_version)
    plan.context_commit_seq = context.get("commitSeq", plan.context_commit_seq)


def recorded_inputs(checkpoint_path: Path) -> dict[str, Any] | None:
    """The inputs of the run a checkpoint is of, as its record
    (``run.wf-run.json`` beside it) says them: what the record of a run
    resumed from it says too, since the resumed run carries on with them.
    None when the record cannot be read."""
    try:
        record = json.loads((checkpoint_path.parent / "run.wf-run.json").read_text("utf-8"))
    except (OSError, ValueError):
        return None
    inputs = record.get("inputs") if isinstance(record, dict) else None
    return inputs if isinstance(inputs, dict) else None
