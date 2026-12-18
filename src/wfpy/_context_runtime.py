"""Internal context helpers shared by the workflow runtime."""

from __future__ import annotations

import copy
import inspect
import json
from datetime import datetime, timedelta, timezone
from typing import Any, Protocol

from wfpy import _time_runtime

__all__ = [
    "_CTX_ALLOWED_OPS",
    "_split_context_path",
    "_context_get",
    "_context_set",
    "_context_delete",
    "_merge_dict_deep",
    "_context_append",
    "_context_merge",
    "_path_matches_scope",
    "_path_allowed",
    "_collect_leaf_paths",
    "_filter_context_store_by_scopes",
    "_default_context_policy",
    "_actor_context_policy",
    "_build_context_view",
    "_validate_context_patch",
    "_apply_context_patch",
    "ContextTime",
    "settle",
    "next_held",
    "view_tag",
    "read_at",
    "_ActionContextFacade",
    "_action_accepts_ctx",
]


_CTX_ALLOWED_OPS = {"set", "append", "delete", "merge"}


class _ContextLiveWriterLike(Protocol):
    def write(self) -> None: ...


class _ActorLike(Protocol):
    kind: str
    name: str
    fire_count: int
    meta: Any


class _PlanLike(Protocol):
    context_config: dict[str, Any]
    context_store: dict[str, Any]
    context_version: int
    context_commit_seq: int
    context_journal: list[dict[str, Any]]
    context_live_writer: Any
    _context_lock: Any


def _split_context_path(path: str) -> list[str]:
    return [part for part in path.strip().split(".") if part]


# ── The time of the shared context ──────────────────────────────────────────
#
# The context is no token, and it carries time all the same: a write has the
# tag of the firing that made it (its end), a write whose time has not come
# is held until then, as a token is, and a firing that reads a path starts no
# earlier than the tag that path was last written at. So a value is never
# read before the time of the firing that gave it, whichever of the two
# firings the workers ran first.


class _Written:
    """One part of a path in the index of the tags (`ContextTime`): the tag
    the path that ends here was written at (``None``: no write of its own is
    kept), the latest tag here and under it, and the parts under it."""

    __slots__ = ("tag", "top", "under")

    def __init__(self) -> None:
        self.tag: int | None = None
        self.top: int | None = None
        self.under: dict[str, _Written] = {}


class ContextTime:
    """The time of one run's shared context (one object for all its plans).

    ``tags``: the tag each path was last written at, by the path of the
    write. A path with no entry was there from the start of the run. They
    are kept as a tree of the parts of the paths, each part with the latest
    tag at it and under it: the tag of a path is read, and a path stamped,
    in the length of the path, not in the number of paths written.
    ``held``: the writes whose time has not come, in the order of their
    tags; each is ``{"tag", "ops"}``. ``seq`` counts what changed here.

    The tags are read and changed with the context's lock held
    (``plan._context_lock``), every time: a stamp changes the tree in
    several places, and a reading on another thread between two of them
    finds less than was written.
    """

    __slots__ = ("_index", "held", "seq")

    def __init__(self) -> None:
        self._index = _Written()
        self.held: list[dict[str, Any]] = []
        self.seq = 0

    @property
    def tags(self) -> dict[str, int]:
        """The tags by path, flat (a copy)."""
        flat: dict[str, int] = {}
        below: list[tuple[str, _Written]] = [("", self._index)]
        while below:
            prefix, node = below.pop()
            for part, child in node.under.items():
                path = f"{prefix}.{part}" if prefix else part
                if child.tag is not None:
                    flat[path] = child.tag
                below.append((path, child))
        return flat

    def state(self) -> dict[str, Any]:
        """What a checkpoint and a journal entry keep of it."""
        return {"tags": self.tags, "held": copy.deepcopy(self.held)}

    def restore(self, state: dict[str, Any] | None) -> None:
        """Take *state* (see :meth:`state`) in place: the plans of a run
        share this object."""
        state = state or {}
        index = _Written()
        for path, tag in (state.get("tags") or {}).items():
            _keep(index, _split_context_path(str(path)), int(tag))
        self._index = index
        self.held[:] = copy.deepcopy(state.get("held") or [])
        self.seq += 1


# The `source` of the writes the runtime makes itself: the log of the calls
# of a tool (`_step_external_runtime`).
_RUNTIME_RECORD = "external-tool"


def _later(tag: int | None, than: int | None) -> int | None:
    return tag if than is None or (tag is not None and tag > than) else than


def _keep(index: _Written, parts: list[str], tag: int) -> _Written:
    """Note *tag* on the path of *parts* in *index*, as its own; the part
    where it ends."""
    node = index
    for part in parts:
        node.top = _later(tag, node.top)
        node = node.under.setdefault(part, _Written())
    node.tag = tag
    node.top = _later(tag, node.top)
    return node


def _tag_of_path(time: ContextTime, path: str) -> int | None:
    """The latest tag *path* was written at: itself, a part of it, or what
    holds it. Call with the context's lock held."""
    node = time._index
    latest: int | None = None
    for part in _split_context_path(path):
        child = node.under.get(part)
        if child is None:
            return latest
        node = child
        latest = _later(node.tag, latest)
    # The path itself and what is under it (all of them, for no path).
    return _later(node.top, latest)


def _stamp(time: ContextTime, path: str, tag: int) -> None:
    """Note that *path* was written at *tag*. The tag of a path never
    decreases, as the tags of a queue never do: a write that carries an
    earlier one is raised to the last. Call with the context's lock held."""
    parts = _split_context_path(path)
    if not parts:
        return
    before = _tag_of_path(time, path)
    stamped = tag if before is None or tag > before else before
    # The path stands for what is under it from here: their tags, none
    # later than this one, are forgotten.
    _keep(time._index, parts, stamped).under = {}


def view_tag(plan: Any, policy: dict[str, list[str]]) -> int | None:
    """The latest tag among the paths a view of the context under *policy*
    shows (see `_build_context_view`); ``None`` when none was written."""
    time: ContextTime | None = getattr(plan, "context_time", None)
    if time is None:
        return None
    mode = str(plan.context_config.get("mode", "scoped")).strip().lower()
    if mode == "off":
        return None
    roots = [
        scope[:-2] if scope.strip().endswith(".*") else scope
        for scope in policy.get("read", [])
    ]
    latest: int | None = None
    with plan._context_lock:
        if mode == "full":
            return time._index.top
        for root in roots:
            if _split_context_path(root):
                latest = _later(_tag_of_path(time, root), latest)
    return latest


def read_at(tag: int | None) -> None:
    """The firing on this thread read what was written at *tag*: it starts
    no earlier."""
    if tag is None:
        return
    firing = _time_runtime.current()
    if firing is not None:
        firing.take(tag)


def _apply_ops(store: dict[str, Any], ops: list[dict[str, Any]]) -> None:
    for op in ops:
        op_name = op["op"]
        path = op["path"]
        if op_name == "set":
            _context_set(store, path, copy.deepcopy(op.get("value")))
        elif op_name == "append":
            _context_append(store, path, copy.deepcopy(op.get("value")))
        elif op_name == "delete":
            _context_delete(store, path)
        elif op_name == "merge":
            _context_merge(store, path, copy.deepcopy(op.get("value")))


def _land(plan: Any, time: ContextTime, present: int | None) -> bool:
    """Apply the held writes whose time has come, in the order of their
    tags. Call with the context's lock held."""
    landed = False
    while time.held and (present is None or int(time.held[0]["tag"]) <= present):
        entry = time.held.pop(0)
        _apply_ops(plan.context_store, entry["ops"])
        for op in entry["ops"]:
            _stamp(time, str(op["path"]), int(entry["tag"]))
        landed = True
    if landed:
        time.seq += 1
        if plan.context_live_writer:
            plan.context_live_writer.write()
    return landed


def _present(plan: Any) -> int | None:
    clock = getattr(plan, "clock", None)
    return clock.horizon() if clock is not None else None


def settle(plan: Any) -> None:
    """Let the writes whose time has come land in the context."""
    time: ContextTime | None = getattr(plan, "context_time", None)
    if time is None or not time.held:
        return
    present = _present(plan)
    with plan._context_lock:
        _land(plan, time, present)


def next_held(plan: Any) -> int | None:
    """The tag of the earliest write that still waits for its time, once
    those that are due have landed: what a run waits for, with its tokens."""
    time: ContextTime | None = getattr(plan, "context_time", None)
    if time is None or not time.held:
        return None
    present = _present(plan)
    with plan._context_lock:
        _land(plan, time, present)
        return int(time.held[0]["tag"]) if time.held else None


def _context_get(store: dict[str, Any], path: str, default: Any = None) -> Any:
    parts = _split_context_path(path)
    if not parts:
        return default
    cur: Any = store
    for part in parts:
        if not isinstance(cur, dict) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _context_set(store: dict[str, Any], path: str, value: Any) -> None:
    parts = _split_context_path(path)
    if not parts:
        return
    cur = store
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            nxt = {}
            cur[part] = nxt
        cur = nxt
    cur[parts[-1]] = value


def _context_delete(store: dict[str, Any], path: str) -> None:
    parts = _split_context_path(path)
    if not parts:
        return
    cur = store
    for part in parts[:-1]:
        nxt = cur.get(part)
        if not isinstance(nxt, dict):
            return
        cur = nxt
    cur.pop(parts[-1], None)


def _merge_dict_deep(dst: dict[str, Any], src: dict[str, Any]) -> dict[str, Any]:
    for key, value in src.items():
        if isinstance(value, dict) and isinstance(dst.get(key), dict):
            _merge_dict_deep(dst[key], value)
        else:
            dst[key] = copy.deepcopy(value)
    return dst


def _context_append(store: dict[str, Any], path: str, value: Any) -> None:
    current = _context_get(store, path)
    if current is None:
        _context_set(store, path, [value])
        return
    if isinstance(current, list):
        current.append(value)
        return
    _context_set(store, path, [current, value])


def _context_merge(store: dict[str, Any], path: str, value: Any) -> None:
    if not isinstance(value, dict):
        _context_set(store, path, value)
        return
    current = _context_get(store, path)
    if isinstance(current, dict):
        _merge_dict_deep(current, value)
    else:
        _context_set(store, path, copy.deepcopy(value))


def _path_matches_scope(path: str, scope: str) -> bool:
    scope_norm = scope.strip()
    if not scope_norm:
        return False
    if scope_norm.endswith(".*"):
        root = scope_norm[:-2]
        return path == root or path.startswith(f"{root}.")
    return path == scope_norm or path.startswith(f"{scope_norm}.")


def _path_allowed(path: str, scopes: list[str]) -> bool:
    return any(_path_matches_scope(path, scope) for scope in scopes)


def _collect_leaf_paths(value: Any, prefix: str = "") -> list[tuple[str, Any]]:
    if isinstance(value, dict):
        rows: list[tuple[str, Any]] = []
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else key
            rows.extend(_collect_leaf_paths(child, next_prefix))
        return rows
    return [(prefix, value)]


def _filter_context_store_by_scopes(store: dict[str, Any], scopes: list[str]) -> dict[str, Any]:
    if not scopes:
        return {}
    out: dict[str, Any] = {}
    for path, value in _collect_leaf_paths(store):
        if not path:
            continue
        if _path_allowed(path, scopes):
            _context_set(out, path, copy.deepcopy(value))
    return out


def _default_context_policy(actor: _ActorLike) -> dict[str, list[str]]:
    if actor.kind == "internal":
        return {
            "read": ["global.*", f"agent.{actor.name}.*"],
            "write": [f"artifacts.byNode.{actor.name}", f"agent.{actor.name}.*", "runtime.events"],
        }
    if actor.kind == "external":
        return {
            "read": ["global.*", f"tools.requests.{actor.name}", f"agent.{actor.name}.*"],
            "write": [f"tools.calls.{actor.name}", f"artifacts.byNode.{actor.name}"],
        }
    if actor.kind == "agent":
        return {
            "read": ["global.*", f"agent.{actor.name}.*", "artifacts.latest", "tools.*"],
            "write": [f"agent.{actor.name}.*", f"artifacts.byNode.{actor.name}", "artifacts.latest"],
        }
    return {
        "read": ["global.*"],
        "write": [f"artifacts.byNode.{actor.name}"],
    }


def _actor_context_policy(actor: _ActorLike) -> dict[str, list[str]]:
    base = _default_context_policy(actor)
    meta = getattr(actor, "meta", None)
    annotations = getattr(meta, "annotations", {}) if meta is not None else {}
    ctx_ann = annotations.get("context") if isinstance(annotations, dict) else None
    if isinstance(ctx_ann, dict):
        read_scopes = ctx_ann.get("read")
        write_scopes = ctx_ann.get("write")
        if isinstance(read_scopes, list) and all(isinstance(item, str) for item in read_scopes):
            base["read"] = [item for item in read_scopes if item.strip()]
        if isinstance(write_scopes, list) and all(isinstance(item, str) for item in write_scopes):
            base["write"] = [item for item in write_scopes if item.strip()]
    return base


def _build_context_view(
    plan: _PlanLike,
    actor: _ActorLike,
    policy: dict[str, list[str]],
) -> dict[str, Any]:
    mode = str(plan.context_config.get("mode", "scoped")).strip().lower()
    if mode == "off":
        return {}

    # What a view shows is what has landed by now.
    settle(plan)
    # Copied with the lock held: a write on another thread changed the store
    # under the copy ("dictionary changed size during iteration").
    with plan._context_lock:
        if mode == "full":
            selected = copy.deepcopy(plan.context_store)
        else:
            selected = _filter_context_store_by_scopes(
                plan.context_store, policy.get("read", [])
            )

    budget = plan.context_config.get("budget")
    summarize = bool(plan.context_config.get("summarize", True))
    if isinstance(budget, int) and budget > 0:
        max_chars = max(256, budget * 32)
        serialized = json.dumps(selected, default=str)
        if len(serialized) > max_chars:
            if summarize:
                selected = {
                    "_contextSummary": {
                        "actor": actor.name,
                        "truncated": True,
                        "approxChars": len(serialized),
                        "preview": serialized[:max_chars],
                    }
                }
            else:
                selected = {
                    "_contextSummary": {
                        "actor": actor.name,
                        "truncated": True,
                        "approxChars": len(serialized),
                    }
                }
    return selected


def _validate_context_patch(patch: dict[str, Any]) -> list[dict[str, Any]]:
    ops_raw = patch.get("ops")
    if not isinstance(ops_raw, list):
        raise ValueError("contextPatch.ops must be a list")
    normalized: list[dict[str, Any]] = []
    for idx, item in enumerate(ops_raw):
        if not isinstance(item, dict):
            raise ValueError(f"contextPatch.ops[{idx}] must be an object")
        op = str(item.get("op", "")).strip().lower()
        if op not in _CTX_ALLOWED_OPS:
            raise ValueError(f"contextPatch.ops[{idx}] has invalid op '{op}'")
        path = str(item.get("path", "")).strip()
        if not path:
            raise ValueError(f"contextPatch.ops[{idx}] missing non-empty path")
        if op in ("set", "append", "merge") and "value" not in item:
            raise ValueError(f"contextPatch.ops[{idx}] op '{op}' requires value")
        normalized.append({
            "op": op,
            "path": path,
            **({"value": item.get("value")} if "value" in item else {}),
        })
    return normalized


def _apply_context_patch(
    plan: _PlanLike,
    actor: _ActorLike,
    policy: dict[str, list[str]],
    patch: dict[str, Any],
    *,
    source: str,
    fires: bool = True,
) -> None:
    """Apply *patch*, a write of *actor*, to the shared context.

    *fires* is ``False`` for an action that declares an output and gives
    nothing (no token taken, no schedule state moved): it did not fire, so
    there is no firing whose end its write could wait for.
    """
    mode = str(plan.context_config.get("mode", "scoped")).strip().lower()
    if mode == "off":
        return

    ops = _validate_context_patch(patch)
    write_scopes = policy.get("write", [])
    for op in ops:
        path = str(op["path"])
        if not _path_allowed(path, write_scopes):
            raise RuntimeError(
                f"contextPatch write denied for actor '{actor.name}' on path '{path}'. "
                f"Allowed scopes: {write_scopes}"
            )

    # The time of the write: the end of the firing that makes it. An action
    # ends at its start plus its delay (0 when it declares none); a measured
    # one (a tool, an agent) writes at the time it has taken so far, and its
    # end is not fixed by it (a tool notes its call before it runs). An
    # asking that is no firing writes at its start: held for a delay it does
    # not take, its write would land as time that moved, have the action
    # asked again, and so write again, for ever.
    time: ContextTime | None = getattr(plan, "context_time", None)
    if source == _RUNTIME_RECORD:
        # The runtime's own record of a tool call is no value passed from one
        # firing to another: it carries no time, and raises nobody who is
        # shown it (an agent's default view shows `tools.*`, and every agent
        # of the run would start no earlier than its last tool call).
        time_of_write: ContextTime | None = None
    else:
        time_of_write = time
    firing = _time_runtime.current()
    tag = (
        firing.floor((firing.delay or 0) if fires else 0)
        if firing is not None and time_of_write is not None
        else None
    )
    clock = getattr(plan, "clock", None)
    present = _present(plan)
    # Held until its time, as a token is: only a firing whose end its delay
    # fixes (an action, whose start a reading may have raised past the
    # clock), never a measured one, and only a timed run compares.
    held = (
        fires
        and time_of_write is not None
        and tag is not None
        and firing is not None
        and firing.delay is not None
        and clock is not None
        and bool(clock.timed)
        and present is not None
        and tag > present
    )

    with plan._context_lock:
        base_version = patch.get("baseVersion")
        if base_version is not None and int(base_version) != int(plan.context_version):
            raise RuntimeError(
                f"contextPatch baseVersion mismatch for actor '{actor.name}': "
                f"expected {plan.context_version}, got {base_version}"
            )

        if not ops:
            return

        if time is not None:
            # Those that are due land first: the context takes its writes in
            # the order of their tags. A measured firing writes at the time
            # it has lived, which on the logical clock is later than the
            # run's clock until `RunClock.lived` has moved it: what is held
            # up to that tag lands before its write, and never what is held
            # past `until`, which the clock does not pass.
            upto = present
            if not held and tag is not None and present is not None and tag > present:
                until = getattr(clock, "until", None)
                upto = tag if until is None else min(tag, until)
            _land(plan, time, upto)
        if held and time is not None and tag is not None:
            place = len(time.held)
            while place > 0 and int(time.held[place - 1]["tag"]) > tag:
                place -= 1
            time.held.insert(place, {"tag": tag, "ops": copy.deepcopy(ops)})
            time.seq += 1
        else:
            _apply_ops(plan.context_store, ops)
            if time is not None and tag is not None:
                for op in ops:
                    _stamp(time, str(op["path"]), tag)
                time.seq += 1

        # The version moves when the write is made, held or not: it is what
        # another firing's patch is checked against, and that check is of
        # the firings, not of the moment a value lands.
        version_before = plan.context_version
        plan.context_version += 1
        plan.context_commit_seq += 1
        entry = {
            "commitSequence": plan.context_commit_seq,
            "contextVersion": plan.context_version,
            "baseVersion": version_before,
            "nodeInstance": actor.name,
            "source": source,
            "step": actor.fire_count + 1,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ops": ops,
        }
        if tag is not None:
            entry["tag"] = tag
        if held:
            entry["held"] = True
        plan.context_journal.append(entry)
        if plan.context_live_writer:
            plan.context_live_writer.write()


class _ActionContextFacade:
    """Scoped context facade injected into internal task actions."""

    def __init__(
        self,
        plan: _PlanLike,
        actor: _ActorLike,
        policy: dict[str, list[str]],
        view: dict[str, Any],
    ) -> None:
        self._plan = plan
        self._actor = actor
        self._policy = policy
        self._view = copy.deepcopy(view)
        # The latest tag among what the view shows, as it was built.
        self._view_tag = view_tag(plan, policy)
        self._base_version = int(plan.context_version)
        self._ops: list[dict[str, Any]] = []
        # The firing this facade is handed to; its tokens are taken by now.
        self._firing = _time_runtime.current()

    @property
    def tag(self) -> int:
        """The tag of the firing: its start, in microseconds since the epoch.

        The start so far: it rises when the action reads a path of the
        context that was written at a later tag (``get``, ``view``).
        """
        return self._firing.start if self._firing is not None else _time_runtime.now()

    @property
    def time(self) -> datetime:
        """The time of the firing (its tag), in UTC.

        Logical time: the latest of the tokens the firing took and of the end
        of the actor's last firing. Not the wall clock, which ``lateness``
        compares it with.
        """
        return _time_runtime.time_of(self.tag)

    @property
    def lateness(self) -> timedelta:
        """How far the run's clock is past the time of the firing.

        The wall clock in a run on it: a tick delivered after a restart is
        late by the time the run was down. On the logical clock a firing
        happens at its own time, and only what a tool or an agent took
        beside it has moved the clock past it: the time of a measured firing
        passes for real on either clock.
        """
        clock = getattr(self._plan, "clock", None)
        present = clock.horizon() if clock is not None else _time_runtime.now()
        return timedelta(microseconds=max(0, present - self.tag))

    def get(self, path: str, default: Any = None) -> Any:
        if not _path_allowed(path, self._policy.get("read", [])):
            return default
        settle(self._plan)
        time: ContextTime | None = getattr(self._plan, "context_time", None)
        with self._plan._context_lock:
            value = copy.deepcopy(_context_get(self._plan.context_store, path, default))
            written = _tag_of_path(time, path) if time is not None else None
        # The firing starts no earlier than what it read was written.
        read_at(written)
        return value

    def set(self, path: str, value: Any) -> None:
        self._ops.append({"op": "set", "path": path, "value": copy.deepcopy(value)})

    def append(self, path: str, value: Any) -> None:
        self._ops.append({"op": "append", "path": path, "value": copy.deepcopy(value)})

    def delete(self, path: str) -> None:
        self._ops.append({"op": "delete", "path": path})

    def merge(self, path: str, value: Any) -> None:
        self._ops.append({"op": "merge", "path": path, "value": copy.deepcopy(value)})

    def view(self) -> dict[str, Any]:
        read_at(self._view_tag)
        return copy.deepcopy(self._view)

    def emit(self, event_name: str, payload: Any) -> None:
        self._ops.append({
            "op": "append",
            "path": "runtime.events",
            "value": {
                "name": event_name,
                "payload": copy.deepcopy(payload),
                "actor": self._actor.name,
                "timestamp": datetime.now(timezone.utc).isoformat(),
            },
        })

    def context_patch(self) -> dict[str, Any] | None:
        if not self._ops:
            return None
        return {
            "baseVersion": self._base_version,
            "ops": copy.deepcopy(self._ops),
        }


def _action_accepts_ctx(fn: Any, consumed_args: int) -> bool:
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return False

    params = list(sig.parameters.values())
    has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in params)
    positional = [
        p
        for p in params
        if p.kind in (
            inspect.Parameter.POSITIONAL_ONLY,
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
        )
    ]
    non_self = max(0, len(positional) - 1)
    if has_varargs:
        return non_self >= consumed_args
    return non_self >= (consumed_args + 1)
