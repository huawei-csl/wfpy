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
import os
import pickle
import uuid
from pathlib import Path
from typing import Any

from wfpy.types import File, Resource

logger = logging.getLogger("wfpy")

CHECKPOINT = "run.wf-checkpoint.json"
# 2: every queued token has its tag (`tags`, beside `tokens`), a queue the tag
# of the last token put (`lastTag`), every actor its clock, and the file the
# start of the run (`epoch`): see _time_runtime. A version 1 checkpoint has
# none of them and still resumes, every tag at the start of the resumed run.
VERSION = 2
READABLE_VERSIONS = (1, 2)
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
    return {
        "actors": [
            [a.name, a.kind, type(a.instance).__name__]
            + ([_graph_shape(a.sub_plan)] if a.sub_plan is not None else [])
            for a in plan.actors
        ],
        "queues": [q.id for q in plan.all_queues],
    }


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
    if actor.agent_cli_session_ids:
        entry["agentCliSessionIds"] = dict(actor.agent_cli_session_ids)
    clock = getattr(actor, "clock", None)
    if clock is not None:
        entry["clock"] = clock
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
    if "clock" in entry:
        actor.clock = entry["clock"]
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
    from wfpy._agent_io_runtime import bound_chat_history, trim_chat_history

    history = decode(entry["chatHistory"]) if "chatHistory" in entry else []
    sessions = dict(entry.get("agentCliSessionIds") or {})
    if not spec.stateful:
        actor.chat_history = bound_chat_history(history, spec.context_budget)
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
    actor.agent_cli_session_ids = sessions


def capture(plan: Any, problems: list[str], where: str = "") -> dict[str, Any]:
    """The state of *plan* and its sub-plans; what cannot be saved goes to *problems*."""

    def enc(value: Any, at: str) -> Any:
        try:
            return encode(value, at)
        except NotResumable as exc:
            problems.append(str(exc))
            return None

    queues = []
    for q in plan.all_queues:
        held = q.tagged()
        saved: dict[str, Any] = {
            "id": q.id,
            "tokens": [enc(token, f"{where}{q.id}[{i}]") for i, (token, _tag) in enumerate(held)],
            "tags": [tag for _token, tag in held],
        }
        if q.last_tag is not None:
            saved["lastTag"] = q.last_tag
        queues.append(saved)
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
            if actor.clock is not None:
                control["clock"] = actor.clock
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
        tokens = [decode(token) for token in entry["tokens"]]
        # A checkpoint written before tags has none: its tokens are at the
        # start of the resumed run.
        tags: list[int | None] = list(entry.get("tags") or [])
        tags += [None] * (len(tokens) - len(tags))
        q.load(list(zip(tokens, tags)), entry.get("lastTag"))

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
            if "clock" in control:
                actor.clock = control["clock"]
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


def _clock_state(plan: Any) -> dict[str, Any] | None:
    """The run's clock: its mode and, on the logical clock, where it stands."""
    clock = getattr(plan, "clock", None)
    if clock is None:
        return None
    state: dict[str, Any] = {"mode": clock.mode}
    if clock.timed:
        state["timed"] = True
    if clock.mode == "logical" and clock.logical is not None:
        state["logical"] = clock.logical
    # Where the run is told to end: the resumed run ends there too.
    if clock.until is not None:
        state["until"] = clock.until
    if clock.activations is not None:
        state["activations"] = clock.activations
    return state


def write_checkpoint(
    plan: Any,
    run_out_dir: Path,
    *,
    workflow_name: str,
    source_path: str | None,
    run_id: str,
    error: dict[str, Any] | None,
    idle: dict[str, Any] | None = None,
) -> Path:
    """Write ``run.wf-checkpoint.json`` for a run that stopped, or that waits.

    *error* says why it stopped. *idle* is given instead for a run that goes
    idle: it carries ``wake``, the tag the run waits for, and the file is
    replaced whole (written beside, then moved), since the run it describes
    may be killed at any moment.
    """
    problems: list[str] = []
    state = capture(plan, problems)
    # Nothing is in flight here; the lock is the rule of every reading of
    # the context's time (`ContextTime`).
    with plan._context_lock:
        context = {
            "store": _safe(plan.context_store, problems),
            "journal": _safe(plan.context_journal, problems),
            "version": plan.context_version,
            "commitSeq": plan.context_commit_seq,
            # The tag each path was written at, and the writes still held.
            "time": _safe(plan.context_time.state(), problems),
        }
    checkpoint: dict[str, Any] = {
        "version": VERSION,
        "epoch": getattr(plan, "epoch", None),
        "clock": _clock_state(plan),
        "runId": run_id,
        "workflowName": workflow_name,
        "sourcePath": source_path,
        "graph": graph_fingerprint(plan),
        **({"idle": idle} if idle is not None else {"failed": error}),
        "resumable": not problems,
        **({"notResumable": problems} if problems else {}),
        "plan": state,
        "context": context,
    }
    path = run_out_dir / CHECKPOINT
    if idle is None:
        path.write_text(json.dumps(checkpoint, indent=2))
        return path
    beside = path.with_name(path.name + ".tmp")
    beside.write_text(json.dumps(checkpoint, indent=2))
    os.replace(beside, path)
    return path


def _safe(value: Any, problems: list[str]) -> Any:
    try:
        return encode(value, "context")
    except NotResumable as exc:
        problems.append(str(exc))
        return None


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
    checkpoint = json.loads(checkpoint_path.read_text(encoding="utf-8"))
    if checkpoint.get("version") not in READABLE_VERSIONS:
        raise ValueError(
            f"{checkpoint_path}: checkpoint version {checkpoint.get('version')!r} is not "
            f"one this wfpy reads ({', '.join(str(v) for v in READABLE_VERSIONS)})"
        )
    return checkpoint_path, checkpoint


def restore_checkpoint(
    plan: Any, workflow_name: str, checkpoint_path: Path, checkpoint: dict[str, Any]
) -> None:
    """Check *checkpoint* fits *plan*, then put it back."""
    if checkpoint.get("workflowName") != workflow_name:
        raise ValueError(
            f"{checkpoint_path} is a run of {checkpoint.get('workflowName')!r}, "
            f"not {workflow_name!r}"
        )
    if not checkpoint.get("resumable", False):
        reasons = "; ".join(checkpoint.get("notResumable") or ["no reason recorded"])
        raise ValueError(f"{checkpoint_path} cannot be resumed: {reasons}")
    if checkpoint.get("graph") != graph_fingerprint(plan):
        raise ValueError(
            f"{checkpoint_path}: the workflow's graph changed since the run (its actors, "
            "their kinds or its connections). An action's code can change before a "
            "resume; its wiring cannot."
        )
    context = checkpoint.get("context") or {}
    try:
        restore(plan, checkpoint["plan"])
        plan.context_store = decode(context.get("store")) or {}
        plan.context_journal = decode(context.get("journal")) or []
        written = decode(context.get("time"))
        with plan._context_lock:
            plan.context_time.restore(written)
    except Exception as exc:
        # A class that moved or was renamed, or a pickled value its class no
        # longer reads: the checkpoint is fine, the code no longer fits it.
        raise ValueError(
            f"{checkpoint_path}: a saved value cannot be read back with the current "
            f"code: {type(exc).__name__}: {exc}"
        ) from exc
    plan.context_version = context.get("version", plan.context_version)
    plan.context_commit_seq = context.get("commitSeq", plan.context_commit_seq)
    # The resumed run carries on in the time of the run it resumes, and on
    # its clock.
    if isinstance(checkpoint.get("epoch"), int):
        plan.epoch = checkpoint["epoch"]
    saved_clock = checkpoint.get("clock") or {}
    if saved_clock.get("mode") in ("wall", "logical"):
        plan.clock.mode = saved_clock["mode"]
    if saved_clock.get("timed"):
        # The run had a token later than its clock that no declaration of
        # the workflow says (an `At`): the queues are compared with it again.
        plan.clock.timed = True
    if isinstance(saved_clock.get("logical"), int):
        plan.clock.logical = saved_clock["logical"]
    if isinstance(saved_clock.get("until"), int):
        plan.clock.until = saved_clock["until"]
    if isinstance(saved_clock.get("activations"), int):
        plan.clock.activations = saved_clock["activations"]
