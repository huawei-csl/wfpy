"""Internal runtime helpers for overlays, queue traces, and debug artifacts."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterator

from wfpy._agent_io_runtime import reply_ends_record
from wfpy._file_names import name_part
from wfpy.types import File, Resource


class PartedJsonEncoder(json.JSONEncoder):
    """The standard library's encoder, a long text escaped a part at a time
    (`iterencode`): the run's files and the journal's lines."""

    def iterencode(self, o: Any, _one_shot: bool = False) -> Any:
        """The standard library's encoding, but a long text escaped a part
        at a time (`_in_parts`): one call into C escapes a text whole and
        holds the interpreter's lock for it (about 0.2 s for 30 MB), so a
        run's file of large values kept every other thread of the process
        from running, a stop at once's included, past its bound. The text
        written is the same."""
        try:
            from json import encoder as std
        except ImportError:  # pragma: no cover
            return super().iterencode(o, _one_shot)
        make_c = getattr(std, "c_make_encoder", None)
        make_py = getattr(std, "_make_iterencode", None)
        if make_py is None:  # pragma: no cover - another json
            return super().iterencode(o, _one_shot)
        markers: dict[int, Any] | None = {} if self.check_circular else None
        escape = _in_parts(
            std.encode_basestring_ascii if self.ensure_ascii else std.encode_basestring
        )
        indent = self.indent
        if indent is not None and not isinstance(indent, str):
            indent = " " * indent
        if _one_shot and make_c is not None and (indent is None or sys.version_info >= (3, 13)):
            # The C encoder, as the standard library uses it on this Python
            # (with an indent from 3.13), calling *escape* for each text.
            return make_c(
                markers, self.default, escape, indent, self.key_separator,
                self.item_separator, self.sort_keys, self.skipkeys, self.allow_nan,
            )(o, 0)  # fmt: skip

        def floatstr(value: float, allow_nan: bool = self.allow_nan) -> str:
            if value != value:
                text = "NaN"
            elif value == float("inf"):
                text = "Infinity"
            elif value == float("-inf"):
                text = "-Infinity"
            else:
                return float.__repr__(value)
            if not allow_nan:
                raise ValueError("Out of range float values are not JSON compliant: " + repr(value))
            return text

        return make_py(
            markers, self.default, escape, indent, floatstr, self.key_separator,
            self.item_separator, self.sort_keys, self.skipkeys, _one_shot,
        )(o, 0)  # fmt: skip


class _RuntimeJsonEncoder(PartedJsonEncoder):
    """JSON encoder matching the TS ``runtimeJsonReplacer``."""

    def default(self, o: Any) -> Any:  # noqa: D401
        if isinstance(o, (set, frozenset)):
            return {"$wfType": "set", "values": list(o)}
        if isinstance(o, Resource):
            return o.path or str(o)
        if isinstance(o, Path):
            return str(o)
        if isinstance(o, bytes):
            return o.decode("utf-8", errors="replace")
        # Any other object a task passes on. These files are for reading -- the
        # overlay, the run record -- so it is written as what it looks like,
        # never refused: a run must not fail because a token cannot be shown.
        if dataclasses.is_dataclass(o) and not isinstance(o, type):
            return dataclasses.asdict(o)
        return repr(o)


class WritesGivenUp(OSError):
    """An encoding of a file whose write was given up (`given_up_when`)."""


#: Thread id -> when that thread's encoding is given up (`given_up_when`).
_GIVE_UP: dict[int, Callable[[], bool]] = {}


@contextlib.contextmanager
def given_up_when(abandoned: Callable[[], bool]) -> Iterator[None]:
    """The encodings of this thread inside it end, by `WritesGivenUp`, at
    the next part of a long text once *abandoned* says so: a write a stop
    at once gave up on no longer takes the interpreter's lock from the
    stop's own work."""
    me = threading.get_ident()
    before = _GIVE_UP.get(me)
    if before is None:
        _GIVE_UP[me] = abandoned
    else:  # inside another's: either gives it up
        _GIVE_UP[me] = lambda: abandoned() or before()
    try:
        yield
    finally:
        if before is None:
            _GIVE_UP.pop(me, None)
        else:
            _GIVE_UP[me] = before


def given_up_for(folder: Path) -> bool:
    """Whether this thread's writes into *folder* were given up by a stop at
    once (`cut_writes`, which may spare one thread's)."""
    name = str(folder)
    return name in _CUT and _SPARED.get(name) != threading.get_ident()


#: The length of text escaped in one call (`_in_parts`): about 7 ms of the
#: interpreter's lock.
_TEXT_PART = 1 << 20


def _in_parts(escape: Callable[[str], str]) -> Callable[[str], str]:
    """*escape* (the standard library's JSON escape of a text, quotes
    included) of a long text a part at a time: a text is escaped code point
    by code point, so its parts' escapes joined are its own."""

    def escaped(text: str) -> str:
        if len(text) <= _TEXT_PART:
            return escape(text)
        parts = ['"']
        abandoned = _GIVE_UP.get(threading.get_ident())
        for at in range(0, len(text), _TEXT_PART):
            if abandoned is not None and abandoned():
                raise WritesGivenUp("the write was given up")
            parts.append(escape(text[at : at + _TEXT_PART])[1:-1])
        parts.append('"')
        return "".join(parts)

    return escaped


def _runtime_json_dumps(value: Any, *, indent: int | None = 2) -> str:
    """Pretty-print ``value`` using the wf-lang custom JSON encoder."""

    return json.dumps(value, cls=_RuntimeJsonEncoder, indent=indent)


def _runtime_json_dumps_line(value: Any) -> str:
    """Single-line JSON using the wf-lang custom JSON encoder."""

    return json.dumps(value, cls=_RuntimeJsonEncoder)


def _write_text_atomic(
    path: Path,
    text: str,
    on_replaced: Callable[[os.stat_result], None] | None = None,
    abandoned: Callable[[], bool] | None = None,
) -> bool:
    """Write ``text`` to ``path`` so that a reader sees the old file or the new one, never half.

    The IDE polls the live overlay every 400ms while a run writes it at every
    firing; ``Path.write_text`` truncates the file first, so a read in between
    found it empty or cut short and the run's state blinked off the diagram.
    The text goes to a sibling file, renamed over ``path``, which is atomic on
    every platform the run supports.

    Whether *path* was replaced: not when a stop at once gave up on the
    writes into its folder (`cut_writes`). The stop's own writes into a
    folder whose other writes it gave up on go on, through a sibling file
    of their own name (``.stop.tmp``), which the given-up writes never
    touch. *on_replaced* is given the new file's status (its inode, size
    and time, as the name holds them once replaced) when it was. A write
    whose *abandoned* says so (a live file's writer ended, `_drop_live`)
    is given up the same way.
    """

    folder = str(path.parent)
    me = threading.get_ident()

    def given_up() -> bool:
        if abandoned is not None and abandoned():
            return True
        return given_up_for(path.parent)

    if given_up():
        return False
    spared = _SPARED.get(folder) == me
    tmp = path.with_name(path.name + (".stop.tmp" if spared else ".tmp"))
    token = object()
    _WRITING[id(token)] = (tmp, me)
    try:
        if given_up():
            return False
        tmp.write_text(text)
        if given_up():
            # A stop at once gave up on this write: nothing half written left.
            tmp.unlink(missing_ok=True)
            return False
        try:
            written = os.stat(tmp)
            os.replace(tmp, path)
        except FileNotFoundError:
            if given_up():
                return False  # removed by the stop's `cut_writes`
            raise
        if abandoned is not None and abandoned():
            path.unlink(missing_ok=True)  # placed after its writer's end
            return False
        if on_replaced is not None:
            on_replaced(written)
        return True
    finally:
        _WRITING.pop(id(token), None)


#: The folders whose writes a stop at once gave up on (`cut_writes`), the
#: thread whose writes go on in each (the stop's own, writing the record a
#: run's thread did not), and the files being written now, by a token of
#: each write, with its thread. Lists and dicts whose one operation is one
#: call into C: a stop on the main thread takes no lock.
_CUT: list[str] = []
_SPARED: dict[str, int] = {}
_WRITING: dict[int, tuple[Path, int]] = {}
#: How long `cut_writes` keeps removing the files of the writes it cut.
CUT_WAIT_S = 0.3


def cut_writes(folder: Path, *, spare: int | None = None) -> None:
    """End the writes into *folder* (`_write_text_atomic`) that a stop at once
    did not wait for: no write starts there again, and the file each one
    is writing is removed, again until it has ended or for `CUT_WAIT_S`, so
    that a process that ends next leaves nothing half written. A write that
    ends after has replaced its file whole, or removed its own.

    *spare*, a thread's ident: that thread's writes go on (a stop at once
    that gave up on the run's thread writes the record itself); a later
    call without it gives them up too."""
    name = str(folder)
    if spare is None:
        _SPARED.pop(name, None)
    else:
        _SPARED[name] = spare
    _CUT.append(name)
    deadline = time.monotonic() + CUT_WAIT_S
    while True:
        pending = [
            tmp
            for tmp, writer in list(_WRITING.values())
            if str(tmp.parent) == name and writer != _SPARED.get(name)
        ]
        for tmp in pending:
            try:
                tmp.unlink(missing_ok=True)
            except OSError:
                pass
        if not pending or time.monotonic() >= deadline:
            return
        time.sleep(0.01)


def writes_given_up(folder: Path) -> bool:
    """Whether a stop at once gave up on the writes into *folder*
    (`cut_writes`), whatever thread it spared."""
    return str(folder) in _CUT


def _materialize_edge_token(plan: Any, q: Any, value: Any) -> Any:
    """Convert runtime edge tokens into viewer-openable values when needed."""

    if value is None:
        return None
    if isinstance(value, Resource):
        return value.path or str(value)
    if isinstance(value, File):
        return value.path or str(value)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, str):
        return value

    work_dir = (plan.work_dir or "").strip()
    if not work_dir:
        return value

    token_dir = Path(work_dir) / "edge-tokens"
    token_dir.mkdir(parents=True, exist_ok=True)
    # `a.Out-->b.In` is `a.Out--_b.In`: a `>` is in no file's name on Windows.
    safe_queue_id = name_part(q.edge_id.replace("-->", "--_", 1))
    # One file per token, numbered per queue. One file per queue was rewritten
    # by every token, so the queue trace's last token at an early step -- what
    # the IDE's stepper opens -- read as the run's final one.
    counts = getattr(plan, "edge_token_counts", None)
    if counts is None:
        counts = {}
        plan.edge_token_counts = counts
    index = counts.get(q.edge_id, 0)
    counts[q.edge_id] = index + 1
    token_path = token_dir / f"{safe_queue_id}__{index}.json"
    token_path.write_text(_runtime_json_dumps(value))
    return str(token_path)


def _record_edge_token(plan: Any, q: Any, value: Any) -> None:
    """Update the last-token map for a queue (used by viewer overlay). A
    nested workflow's output edge records itself, on its own edge and its
    parent's, as it is put on (`runner._Outlet`). A connection into a branch is
    one edge, whose token is recorded where it is sent, and not again where the
    `if_` lets it through; a construct's own queue is no edge (`_constructs`)."""

    if getattr(q, "records_itself", False) or q.before or q.edge_id is None:
        return
    _record_edge(plan, q, value)


def _record_edge(plan: Any, q: Any, value: Any) -> None:
    """The last token of the edge *q* is in *plan*, for the viewer."""

    token_value = _materialize_edge_token(plan, q, value)
    plan.edge_last_token_by_queue_id[q.edge_id] = token_value
    if q.overlay_ast_path:
        plan.edge_last_token_by_ast_path[q.overlay_ast_path] = token_value


def _collect_edge_overlay(plan: Any) -> dict[str, dict[str, Any]]:
    """Edge info + last tokens of *plan* and all its sub-plans, one entry per edge.

    An edge is named within its workflow (`p.Out-->WF.Out`), so two nested
    workflows that connect the same actor names -- two instances of one
    workflow, above all -- have edges of the same name. A nested edge's key
    is therefore prefixed with the instance path of the workflow it is in,
    which its entry also carries as ``instancePath``; the top level's keys
    and entries are as they were.
    """

    edges: dict[str, dict[str, Any]] = {}
    _collect_edges_recursive(plan, [], edges)
    return edges


def _scoped(instance_path: list[str], name: str) -> str:
    """*name*, an edge's name in its workflow, under that workflow's instance path."""

    return "/".join([*instance_path, name])


def _edge_entry(details: dict[str, str], instance_path: list[str]) -> dict[str, Any]:
    entry: dict[str, Any] = {
        "queueId": details["queueId"],
        "outPort": details["outPort"],
        "inPort": details["inPort"],
    }
    if details.get("fromEntity"):
        entry["fromEntity"] = details["fromEntity"]
    if details.get("toEntity"):
        entry["toEntity"] = details["toEntity"]
    if instance_path:
        entry["instancePath"] = list(instance_path)
    return entry


def _collect_edges_recursive(
    plan: Any,
    instance_path: list[str],
    edges: dict[str, dict[str, Any]],
) -> None:
    """Add the edges of *plan*, at *instance_path*, and of its sub-plans to *edges*."""

    represented_queue_ids: set[str] = set()
    for ast_path, details in plan.edge_info_by_ast_path.items():
        entry = _edge_entry(details, instance_path)
        represented_queue_ids.add(details["queueId"])
        if ast_path in plan.edge_last_token_by_ast_path:
            entry["lastToken"] = plan.edge_last_token_by_ast_path[ast_path]
        edges[_scoped(instance_path, ast_path)] = entry

    for queue_id, details in plan.edge_info_by_queue_id.items():
        if queue_id in represented_queue_ids:
            continue
        entry = _edge_entry(details, instance_path)
        if queue_id in plan.edge_last_token_by_queue_id:
            entry["lastToken"] = plan.edge_last_token_by_queue_id[queue_id]
        edges["queue:" + _scoped(instance_path, queue_id)] = entry

    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            _collect_edges_recursive(actor.sub_plan, [*instance_path, actor.name], edges)


@dataclasses.dataclass
class _ViewerOverlayBase:
    """Immutable per-run metadata used to build viewer overlays."""

    run_id: str
    workflow_name: str
    source_path: str
    started_at: str
    out_dir: str


@dataclasses.dataclass
class _ViewerOverlayActive:
    """Currently-firing entity for viewer overlay."""

    entity_instance_name: str
    entity_instance_path: list[str]
    entity_kind: str
    fire_count: int


def _build_viewer_overlay_v1(
    plan: Any,
    base: _ViewerOverlayBase,
    active: list[_ViewerOverlayActive] | None,
    running: bool,
    *,
    finished_at: str | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build the ``ViewerOverlayV1`` JSON structure."""

    overlay: dict[str, Any] = {
        "version": 1,
        "runId": base.run_id,
        "workflowName": base.workflow_name,
        "sourcePath": base.source_path,
        "startedAt": base.started_at,
        "outDir": base.out_dir,
        "running": running,
    }
    if finished_at is not None:
        overlay["finishedAt"] = finished_at
    if active:
        overlay["active"] = [
            {
                "entityInstanceName": a.entity_instance_name,
                "entityInstancePath": list(a.entity_instance_path),
                "entityKind": a.entity_kind,
                "fireCount": a.fire_count,
            }
            for a in active
        ]
    if error is not None:
        overlay["error"] = error
    overlay["edges"] = _collect_edge_overlay(plan)
    return overlay


class _ViewerOverlayWriter:
    """Manages the live overlay file during execution."""

    def __init__(
        self,
        plan: Any,
        base: _ViewerOverlayBase,
        live_path: Path,
    ) -> None:
        self._plan = plan
        self._base = base
        self._live_path = live_path
        self._lock = threading.Lock()
        self._active_map: dict[str, _ViewerOverlayActive] = {}
        self._last_active_key: str | None = None
        self._running = True
        #: Set by cleanup(): a firing still running after a stop at once
        #: writes the live file no more.
        self._ended = False

    @property
    def active_entries(self) -> list[_ViewerOverlayActive]:
        """All currently-active entities (may be multiple in parallel)."""
        return list(self._active_map.values())

    def mark_running(self) -> None:
        """Write initial overlay with ``running=True``."""

        with self._lock:
            self._write(active=None, running=True)

    def set_active(self, actor: Any | None) -> None:
        """Update the active entity (``None`` = idle between firings)."""

        self.set_active_with_prefix(actor, [])

    def set_active_with_prefix(self, actor: Any | None, path_prefix: list[str]) -> None:
        """Add *actor* to the active set (or clear all if ``None``)."""

        with self._lock:
            if actor is None:
                self._active_map.clear()
                self._write(active=None, running=True)
                return

            instance_path = [part for part in [*path_prefix, actor.name] if isinstance(part, str) and part.strip()]
            key = ".".join(instance_path) if instance_path else actor.name
            self._active_map[key] = _ViewerOverlayActive(
                entity_instance_name=actor.name,
                entity_instance_path=instance_path,
                entity_kind=actor.kind,
                fire_count=actor.fire_count,
            )
            self._write(active=list(self._active_map.values()), running=True)

    def remove_active_with_prefix(self, actor: Any | None, path_prefix: list[str]) -> None:
        """Remove *actor* from the active set (or clear all if ``None``)."""

        with self._lock:
            if actor is None:
                self._active_map.clear()
                self._write(active=None, running=True)
                return

            instance_path = [part for part in [*path_prefix, actor.name] if isinstance(part, str) and part.strip()]
            key = ".".join(instance_path) if instance_path else actor.name
            self._active_map.pop(key, None)
            self._write(active=list(self._active_map.values()) if self._active_map else None, running=True)

    def mark_stopped(self) -> None:
        """Write a final stopped live overlay with no active nodes."""

        with self._lock:
            self._active_map.clear()
            self._write(active=None, running=False)

    def cleanup(self) -> None:
        """Delete the live overlay file, and write it no more."""

        self._ended = True
        _drop_live(self._live_path)

    def _write(
        self,
        active: list[_ViewerOverlayActive] | None,
        running: bool,
    ) -> None:
        if active:
            key = ",".join(
                f"{a.entity_instance_name}:{a.entity_kind}:{a.fire_count}"
                for a in active
            )
        else:
            key = "none"
        if self._ended or (key == self._last_active_key and running == self._running):
            return

        self._last_active_key = key
        self._running = running
        overlay = _build_viewer_overlay_v1(self._plan, self._base, active, running)
        try:
            with given_up_when(lambda: self._ended):
                text = _runtime_json_dumps(overlay)
            _write_text_atomic(self._live_path, text, abandoned=lambda: self._ended)
        except OSError:
            pass


def _drop_live(path: Path) -> None:
    """Remove a live file whose writer has ended, and the file a write of it
    may be making (`_write_text_atomic`'s ``.tmp``), without waiting for
    that write: it is given up (its ``abandoned``), and one that placed the
    file after this removes it itself. A stop at once removes the live files
    within its bound whatever the size of the write in flight."""
    for name in (path, path.with_name(path.name + ".tmp")):
        try:
            name.unlink(missing_ok=True)
        except OSError:
            pass


def _build_agent_context_entry(actor: Any) -> dict[str, Any]:
    """Build one ``AgentContextEntry`` dict for an agent actor."""

    agent_spec = actor.meta.agent_spec
    entry = {
        "instanceName": actor.name,
        "entityName": type(actor.instance).__name__,
        "fireCount": actor.fire_count,
        "model": agent_spec.model or None,
        "stateful": bool(agent_spec.stateful),
        "askUser": bool(getattr(agent_spec, "ask_user", False)),
        "askPermissions": bool(getattr(agent_spec, "ask_permissions", False)),
        "contextBudget": agent_spec.context_budget,
        "truncationStrategy": agent_spec.truncation_strategy,
        "chatHistory": list(actor.chat_history),
    }
    reply_ends = reply_ends_record(actor)
    if reply_ends:
        entry["replyEnds"] = reply_ends
    session_ids = getattr(actor, "agent_cli_session_ids", None)
    if isinstance(session_ids, dict) and session_ids:
        entry["agentCliSessionIds"] = dict(session_ids)
    return entry


def _collect_agent_entries(plan: Any) -> list[dict[str, Any]]:
    """Recursively collect agent context entries from *plan* and sub-plans."""

    entries: list[dict[str, Any]] = []
    for actor in plan.actors:
        if actor.kind == "agent" and actor.chat_history:
            entries.append(_build_agent_context_entry(actor))
        if actor.kind == "workflow" and actor.sub_plan:
            entries.extend(_collect_agent_entries(actor.sub_plan))
    return entries


def _plan_has_agents(plan: Any) -> bool:
    """Return ``True`` when *plan* contains any agent, including nested sub-plans."""

    for actor in plan.actors:
        if actor.kind == "agent":
            return True
        if actor.kind == "workflow" and actor.sub_plan and _plan_has_agents(actor.sub_plan):
            return True
    return False


def _build_agent_context_overlay(
    plan: Any,
    run_id: str,
    workflow_name: str,
    source_path: str,
) -> dict[str, Any]:
    """Build the ``AgentContextOverlayV1`` JSON structure."""

    return {
        "version": 1,
        "runId": run_id,
        "workflowName": workflow_name,
        "sourcePath": source_path,
        "agents": _collect_agent_entries(plan),
    }


class _AgentContextWriter:
    """Manages the live agent-context overlay file during execution."""

    def __init__(
        self,
        plan: Any,
        run_id: str,
        workflow_name: str,
        source_path: str,
        live_path: Path,
    ) -> None:
        self._plan = plan
        self._run_id = run_id
        self._workflow_name = workflow_name
        self._source_path = source_path
        self._live_path = live_path
        self._last_signature: str = ""
        self._ended = False

    def write(self) -> None:
        """Write the overlay if anything changed since last write."""

        if self._ended:
            return
        sig = self._signature()
        if sig == self._last_signature:
            return
        self._last_signature = sig
        overlay = _build_agent_context_overlay(
            self._plan,
            self._run_id,
            self._workflow_name,
            self._source_path,
        )
        try:
            with given_up_when(lambda: self._ended):
                text = _runtime_json_dumps(overlay)
            _write_text_atomic(self._live_path, text, abandoned=lambda: self._ended)
        except OSError:
            pass

    def cleanup(self) -> None:
        """Delete the live file, and write it no more."""

        self._ended = True
        _drop_live(self._live_path)

    def _signature(self) -> str:
        parts: list[str] = []

        def collect(plan: Any, path_prefix: list[str]) -> None:
            for actor in plan.actors:
                actor_path = [*path_prefix, actor.name]
                if actor.kind == "agent" and actor.chat_history:
                    history = actor.chat_history
                    last_len = len(history[-1].get("content", "")) if history else 0
                    parts.append(
                        f"{'/'.join(actor_path)}:{actor.fire_count}:{len(history)}:{last_len}"
                    )
                if actor.kind == "workflow" and actor.sub_plan:
                    collect(actor.sub_plan, actor_path)

        collect(self._plan, [])
        return "|".join(parts)


def _build_context_overlay(
    plan: Any,
    run_id: str,
    workflow_name: str,
    source_path: str,
) -> dict[str, Any]:
    """Build the ``ContextOverlayV1`` JSON structure."""

    return {
        "version": 1,
        "runId": run_id,
        "workflowName": workflow_name,
        "sourcePath": source_path,
        "contextVersion": plan.context_version,
        "contextStore": copy.deepcopy(plan.context_store),
        "contextJournalSize": len(plan.context_journal),
    }


class _ContextLiveWriter:
    """Writes live shared-context overlay while run is active."""

    def __init__(
        self,
        plan: Any,
        run_id: str,
        workflow_name: str,
        source_path: str,
        live_path: Path,
    ) -> None:
        self._plan = plan
        self._run_id = run_id
        self._workflow_name = workflow_name
        self._source_path = source_path
        self._live_path = live_path
        self._last_sig: str = ""
        self._ended = False

    def write(self) -> None:
        if self._ended:
            return
        sig = f"{self._plan.context_version}:{len(self._plan.context_journal)}"
        if sig == self._last_sig:
            return
        self._last_sig = sig
        overlay = _build_context_overlay(
            self._plan,
            self._run_id,
            self._workflow_name,
            self._source_path,
        )
        try:
            with given_up_when(lambda: self._ended):
                text = _runtime_json_dumps(overlay)
            _write_text_atomic(self._live_path, text, abandoned=lambda: self._ended)
        except OSError:
            pass

    def cleanup(self) -> None:
        self._ended = True
        _drop_live(self._live_path)


def _rewrite_viewer_overlay_tokens(
    plan: Any,
    work_dir: str,
    intermediates_dir: str,
) -> None:
    """Rewrite file-path tokens so they point to the persisted intermediates."""

    prefix = work_dir if work_dir.endswith(os.sep) else work_dir + os.sep
    replacement = intermediates_dir if intermediates_dir.endswith(os.sep) else intermediates_dir + os.sep
    _rewrite_tokens_recursive(plan, prefix, replacement)


def _rewrite_tokens_recursive(
    plan: Any,
    prefix: str,
    replacement: str,
) -> None:
    for ast_path, token in list(plan.edge_last_token_by_ast_path.items()):
        if isinstance(token, str) and token.startswith(prefix):
            plan.edge_last_token_by_ast_path[ast_path] = replacement + token[len(prefix) :]
    for queue_id, token in list(plan.edge_last_token_by_queue_id.items()):
        if isinstance(token, str) and token.startswith(prefix):
            plan.edge_last_token_by_queue_id[queue_id] = replacement + token[len(prefix) :]
    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            _rewrite_tokens_recursive(actor.sub_plan, prefix, replacement)


@dataclasses.dataclass
class QueueTraceStep:
    """One firing step in the queue trace."""

    step: int
    workflow_name: str
    actor_instance_name: str
    actor_kind: str
    actor_fire_count: int
    queue_sizes: list[dict[str, Any]]
    # How many firings the journal held when this step was recorded: the
    # firings a resume at this step replays. None without a journal.
    journal_seq: int | None = None
    replayed: bool = False


@dataclasses.dataclass
class QueueTraceCollector:
    """Accumulates queue snapshots during execution for post-run analysis."""

    enabled: bool
    workflow_name: str
    steps: list[QueueTraceStep] = dataclasses.field(default_factory=list)

    def record_fire(self, plan: Any, actor: Any) -> None:
        """Record a queue snapshot after an actor fires."""

        if not self.enabled:
            return
        sizes = _collect_queue_snapshot(plan)
        self.steps.append(
            QueueTraceStep(
                step=len(self.steps) + 1,
                workflow_name=self.workflow_name,
                actor_instance_name=actor.name,
                actor_kind=actor.kind,
                actor_fire_count=actor.fire_count,
                queue_sizes=sizes,
                journal_seq=plan.journal.seq if plan.journal is not None else None,
                replayed=bool(getattr(actor, "replayed", False)),
            )
        )

    def build(self, finished_at: str, plan: Any) -> dict[str, Any]:
        """Build the final queue trace JSON."""

        leftovers = leftover_queues(plan)

        return {
            "version": 1,
            "workflowName": self.workflow_name,
            "finishedAt": finished_at,
            "stepCount": len(self.steps),
            "steps": [
                {
                    "step": step.step,
                    "workflowName": step.workflow_name,
                    "actorInstanceName": step.actor_instance_name,
                    "actorKind": step.actor_kind,
                    "actorFireCount": step.actor_fire_count,
                    "queueSizes": step.queue_sizes,
                    **({"journalSeq": step.journal_seq} if step.journal_seq is not None else {}),
                    **({"replayed": True} if step.replayed else {}),
                }
                for step in self.steps
            ],
            "leftovers": leftovers,
        }


def leftover_queues(plan: Any, instance_path: list[str] | None = None) -> list[dict[str, Any]]:
    """The queues that hold tokens, at any depth: the ``leftovers`` of the
    queue trace.

    A queue of the workflow run is ``{"queueId", "count"}``, as it always
    was. A queue inside a sub-workflow is named by the path of the instance
    it is in, as the firing journal names that instance's actors
    (``child/inner``), then ``:`` and its id in that workflow
    (``child/inner:copy.Out-->two.A``), and says the path as the steps do
    (``instancePath``): two instances of one workflow have queues of the same
    id, and a reader matching ids against the top-level graph's edges must
    not find a nested one there. The run's output queues are left out:
    their tokens are its outputs. A nested workflow's output port has no
    queue (`runner._Outlet`): its tokens are on its parent's queues.

    A connection into a branch of an ``if_`` is one entry, whose count has the
    tokens that wait for the choice, and ``waitsAt`` is then that ``if_``. The
    conditions whose result did not come are an entry of their own
    (``c.cond-->c.result``, ``waitsAt`` ``c``).

    The entry of a condition that waits, since a connection into a branch of its
    ``if_`` brought no value for it, names each such connection, as ``queueId``
    names one (``waitsFor``, ``["f.Out-->u.In"]``).
    """
    from wfpy import _constructs

    path = instance_path or []
    found: list[dict[str, Any]] = []
    unanswered = [q for q in plan.inner_queues if q.edge_id is None and q.waits_at]
    lacking = {id(q): lacks for _if, q, lacks in _constructs.waits_for(plan)}
    for q in (*plan.all_queues, *unanswered):
        count = q.waiting()
        if count <= 0 or any(q in queues for queues in plan.wf_output_queues.values()):
            continue
        entry: dict[str, Any] = {"queueId": q.id, "count": count}
        if path:
            entry["queueId"] = f"{'/'.join(path)}:{q.id}"
            entry["instancePath"] = list(path)
        waits_at = q.waits_at or next((part.waits_at for part in q.before if part.size()), None)
        if waits_at:
            entry["waitsAt"] = waits_at
        if id(q) in lacking:
            at = f"{'/'.join(path)}:" if path else ""
            entry["waitsFor"] = [f"{at}{part.edge_id}" for part in lacking[id(q)]]
        found.append(entry)
    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            found.extend(leftover_queues(actor.sub_plan, [*path, actor.name]))
    return found


def _collect_queue_snapshot(
    plan: Any, instance_path: list[str] | None = None
) -> list[dict[str, Any]]:
    """Snapshot all queue sizes in a plan (including nested sub-plans).

    ``scope`` names the workflow a queue is in, and a nested queue's
    ``instancePath`` says which instance of it, as the run overlay's edges do:
    two instances of one workflow have queues of the same name and scope.
    """

    path = instance_path or []
    sizes: list[dict[str, Any]] = []
    for q in plan.all_queues:
        entry: dict[str, Any] = {
            "scope": plan.name,
            "queueId": q.id,
            "size": q.waiting(),
        }
        if path:
            entry["instancePath"] = list(path)
        # Which edge the queue is, said as the overlay says it -- its source
        # path, or its endpoints. Without it the IDE's stepper has a size and a
        # token for every queue and no edge to draw them on.
        if q.overlay_ast_path:
            entry["overlayAstPath"] = q.overlay_ast_path
        edge = plan.edge_info_by_queue_id.get(q.id) or {}
        for key in ("fromEntity", "outPort", "toEntity", "inPort"):
            if edge.get(key):
                entry[key] = edge[key]
        if q.id in plan.edge_last_token_by_queue_id:
            entry["lastToken"] = plan.edge_last_token_by_queue_id[q.id]
        sizes.append(entry)
    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            sizes.extend(_collect_queue_snapshot(actor.sub_plan, [*path, actor.name]))
    return sizes


def _agent_debug_enabled(options: dict[str, Any]) -> bool:
    """Check if agent debug output is enabled."""

    if "agent_debug" in options:
        return bool(options.get("agent_debug"))
    raw = os.environ.get("WF_AGENT_DEBUG", "")
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _write_agent_debug_artifact(
    out_dir: Path,
    actor_name: str,
    label: str,
    content: Any,
    *,
    ext: str = ".json",
) -> None:
    """Write an agent debug artifact file."""

    try:
        debug_dir = out_dir / "agent-debug"
        debug_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        return

    filename = f"{actor_name}__{label}{ext}"
    filepath = debug_dir / filename
    if ext == ".json":
        filepath.write_text(json.dumps(content, indent=2, default=str))
    else:
        filepath.write_text(str(content))
