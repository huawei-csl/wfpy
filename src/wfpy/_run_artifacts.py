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
from typing import Any, Callable, Iterable, Iterator, NamedTuple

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
    text: str | Iterable[str],
    on_replaced: Callable[[os.stat_result], None] | None = None,
    abandoned: Callable[[], bool] | None = None,
) -> bool:
    """Write ``text`` to ``path`` so that a reader sees the old file or the new one, never half.

    The IDE polls the live overlay every 400ms while a run writes it;
    ``Path.write_text`` truncates the file first, so a read in between
    found it empty or cut short and the run's state blinked off the diagram.
    The text goes to a sibling file, renamed over ``path``, which is atomic on
    every platform the run supports.

    *text* may be given in parts, made as they are written (`_write_parts`):
    a file larger than anyone wants in memory.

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
        if isinstance(text, str):
            tmp.write_text(text)
        else:
            _write_parts(tmp, text, given_up)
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


def _write_parts(tmp: Path, parts: Iterable[str], given_up: Callable[[], bool]) -> None:
    """Write *parts* to *tmp*, one after the other, and no further once
    *given_up* says so (the caller asks it again, and removes the file). A
    part that cannot be made, or written, leaves no file."""
    try:
        with open(tmp, "w", encoding="utf-8") as out:
            for part in parts:
                if given_up():
                    return
                out.write(part)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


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


#: How long the live overlay stands at least before it is written again: a
#: few times a second, for a reader that looks every 400 to 500 ms.
LIVE_EVERY_S = 0.25
#: And how many times as long as its last write took: a file of large tokens,
#: or on a slow disk, takes a fifth of its thread's time at most.
_LIVE_REST = 4
#: But for the time a write waited for the disk, which keeps no other thread
#: from running, no more than this: a write of a second is not followed by
#: four in which the file names firings that have ended.
_LIVE_DISK_REST_S = 1.0


def _running_now(plan: Any) -> list[_ViewerOverlayActive]:
    """The firings of *plan* that run now, each nested workflow's followed by
    those inside it, read from what each plan's scheduler keeps for itself
    (`FifoPlan.in_flight`): a firing that ended, by raising too, runs no more."""
    found: list[_ViewerOverlayActive] = []
    for future, (actor, fire) in plan.in_flight.copy().items():
        if not future.running():
            continue
        path = [*plan.overlay_path_prefix, actor.name]
        found.append(
            _ViewerOverlayActive(
                entity_instance_name=actor.name,
                entity_instance_path=[p for p in path if isinstance(p, str) and p.strip()],
                entity_kind=actor.kind,
                fire_count=fire,
            )
        )
        if actor.kind == "workflow" and actor.sub_plan:
            found.extend(_running_now(actor.sub_plan))
    return found


class _ViewerOverlayWriter:
    """Writes the live overlay while the run goes.

    No firing writes it, and none waits for it: a thread of its own (`start`)
    looks at what the run keeps (`_running_now`, the last token of each edge)
    every `LIVE_EVERY_S`, and writes the file where that says something else
    than the file does. So it costs a few writes a second, however many
    firings there are, and a firing that began and ended between two looks
    is in no write's ``active``; its tokens are on the edges of the next.
    The last write is the run's state as it ended (`finish`)."""

    def __init__(
        self,
        plan: Any,
        base: _ViewerOverlayBase,
        live_path: Path,
    ) -> None:
        self._plan = plan
        self._base = base
        self._live_path = live_path
        #: What the file says, as `_write` compares it: the thread's own once
        #: it runs.
        self._said: tuple[bool, Any, list[Any]] | None = None
        self._thread: threading.Thread | None = None
        #: The ``running`` of the last write, once the run has ended.
        self._last: bool | None = None
        #: Set by cleanup(): the live file is written no more.
        self._ended = False
        #: A waker of the thread's alone: it acquires it to sleep, and a
        #: release, one call into C that never waits, wakes it.
        self._waker = threading.Lock()
        self._waker.acquire()

    @property
    def active_entries(self) -> list[_ViewerOverlayActive]:
        """The firings running now (may be several in parallel)."""
        return _running_now(self._plan)

    def mark_running(self) -> None:
        """Write the file as the run begins, before any firing."""
        self._write(running=True)

    def start(self) -> None:
        """Write the file from now on, on a thread of its own. Where none
        can be started the run goes on, and its end alone is written."""
        self._thread = threading.Thread(target=self._keep, name="wfpy-live", daemon=True)
        try:
            self._thread.start()
        except RuntimeError:  # "can't start new thread"
            self._thread = None

    def finish(self, *, running: bool, wait: bool = True) -> None:
        """The last write, of the run's state as it has ended: *running* is
        False for a run that failed or was stopped, and nothing runs then.
        *wait*: return once it is written. Not at a stop at once, whose
        waits have one deadline: `cleanup` gives the write up, and where the
        thread has ended none is made, which would hold the stop's record."""
        self._last = running
        self._wake()
        if self._thread is not None and self._thread.is_alive():
            if wait:
                self._thread.join()
        elif wait:
            self._write(running)

    def cleanup(self) -> None:
        """Delete the live overlay file, and write it no more. Waits for
        nothing, and takes no lock."""

        self._ended = True
        self._wake()
        _drop_live(self._live_path)

    def _wake(self) -> None:
        with contextlib.suppress(RuntimeError):  # awake already
            self._waker.release()

    def _keep(self) -> None:
        """The thread's work, until the last write or the file's end."""
        rest = LIVE_EVERY_S
        while True:
            self._waker.acquire(timeout=rest)
            last = self._last  # before the look: what it sees is the end then
            began, worked = time.monotonic(), time.thread_time()
            self._write(running=last is not False)
            if last is not None or self._ended:
                return
            rest = max(
                LIVE_EVERY_S,
                _LIVE_REST * (time.thread_time() - worked),
                min(_LIVE_REST * (time.monotonic() - began), _LIVE_DISK_REST_S),
            )

    def _write(self, running: bool) -> None:
        """Write the run's state now, unless the file says it already."""
        if self._ended:
            return
        active = self.active_entries if running else []
        overlay = _build_viewer_overlay_v1(self._plan, self._base, active, running)
        tokens = [edge.get("lastToken", _NO_TOKEN) for edge in overlay["edges"].values()]
        said = self._said
        if (
            said is not None
            and said[:2] == (running, overlay.get("active"))
            and all(now is before for now, before in zip(tokens, said[2]))
        ):
            return
        try:
            with given_up_when(lambda: self._ended):
                text = _runtime_json_dumps(overlay)
            if _write_text_atomic(self._live_path, text, abandoned=lambda: self._ended):
                self._said = (running, overlay.get("active"), tokens)
        except Exception:
            # The disk, or a token whose own code fails as it is written:
            # that ends neither the run nor the writes that follow.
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


#: In the place of an edge's last token, where no token has passed it yet.
_NO_TOKEN: Any = object()


@dataclasses.dataclass
class QueueTraceStep:
    """One firing step in the queue trace."""

    step: int
    workflow_name: str
    actor_instance_name: str
    actor_kind: str
    actor_fire_count: int
    #: The queues whose size or last token is not what the step before says,
    #: ``(which of the trace's queues, size, last token)``; at the first step
    #: every one. The file says every queue at every step
    #: (`QueueTraceCollector.text`).
    changed: list[tuple[int, int, Any]]
    # How many firings the journal held when this step was recorded: the
    # firings a resume at this step replays. None without a journal.
    journal_seq: int | None = None
    replayed: bool = False


class _TracedQueue(NamedTuple):
    """A queue the trace has in each step, and what its entry says there
    before and after its size: the same at every step."""

    queue: Any
    #: The last tokens of its plan's edges, by the queue's id.
    last_tokens: dict[str, Any]
    before: dict[str, Any]
    after: dict[str, Any]


def _traced_queues(plan: Any, instance_path: list[str] | None = None) -> list[_TracedQueue]:
    """Every queue of a plan (including nested sub-plans), which a run never
    changes, in the order a step lists them.

    ``scope`` names the workflow a queue is in, and a nested queue's
    ``instancePath`` says which instance of it, as the run overlay's edges do:
    two instances of one workflow have queues of the same name and scope.
    """

    path = instance_path or []
    found: list[_TracedQueue] = []
    for q in plan.all_queues:
        after: dict[str, Any] = {}
        if path:
            after["instancePath"] = list(path)
        # Which edge the queue is, said as the overlay says it -- its source
        # path, or its endpoints. Without it the IDE's stepper has a size and a
        # token for every queue and no edge to draw them on.
        if q.overlay_ast_path:
            after["overlayAstPath"] = q.overlay_ast_path
        edge = plan.edge_info_by_queue_id.get(q.id) or {}
        for key in ("fromEntity", "outPort", "toEntity", "inPort"):
            if edge.get(key):
                after[key] = edge[key]
        before = {"scope": plan.name, "queueId": q.id}
        found.append(_TracedQueue(q, plan.edge_last_token_by_queue_id, before, after))
    for actor in plan.actors:
        if actor.kind == "workflow" and actor.sub_plan:
            found.extend(_traced_queues(actor.sub_plan, [*path, actor.name]))
    return found


@dataclasses.dataclass
class QueueTraceCollector:
    """What each step of a run did to its queues, and the file that says it
    (``run.wf-queues.json``).

    The file has every queue's size and last token at every step, which a
    reader takes from one step alone. The run keeps of a step only what
    changed (`QueueTraceStep.changed`), and the file is made from that as it
    is written (`text`), so that neither the run's memory nor the work of
    encoding grows with the number of queues at each step: the file's size
    does."""

    enabled: bool
    workflow_name: str
    steps: list[QueueTraceStep] = dataclasses.field(default_factory=list)
    _queues: list[_TracedQueue] | None = None
    #: The size and the last token of each queue as the last step has them.
    _seen: list[tuple[int, Any]] = dataclasses.field(default_factory=list)

    def record_fire(self, plan: Any, actor: Any) -> None:
        """Record what the queues hold after an actor fires."""

        if not self.enabled:
            return
        if self._queues is None:
            self._queues = _traced_queues(plan)
            self._seen = [(-1, _NO_TOKEN)] * len(self._queues)
        seen = self._seen
        changed: list[tuple[int, int, Any]] = []
        for at, traced in enumerate(self._queues):
            queue = traced.queue
            size = queue.waiting()
            token = traced.last_tokens.get(queue.id, _NO_TOKEN)
            was = seen[at]
            if size != was[0] or token is not was[1]:
                seen[at] = (size, token)
                changed.append((at, size, token))
        self.steps.append(
            QueueTraceStep(
                step=len(self.steps) + 1,
                workflow_name=self.workflow_name,
                actor_instance_name=actor.name,
                actor_kind=actor.kind,
                actor_fire_count=actor.fire_count,
                changed=changed,
                journal_seq=plan.journal.seq if plan.journal is not None else None,
                replayed=bool(getattr(actor, "replayed", False)),
            )
        )

    def text(
        self, steps: list[QueueTraceStep], finished_at: str, leftovers: list[dict[str, Any]]
    ) -> Iterator[str]:
        """The file's JSON, in parts, a step a line: of *steps*, the first
        of the run's (a firing may end, and add one, as they are written).

        Each queue's entry is encoded where a step changes it, and a step is
        the entries as they stand, joined."""

        name, at_end = (_runtime_json_dumps_line(x) for x in (self.workflow_name, finished_at))
        yield (
            f'{{\n  "version": 1,\n  "workflowName": {name},\n  "finishedAt": {at_end},'
            f'\n  "stepCount": {len(steps)},\n  "steps": ['
        )
        sides: list[tuple[str, str]] = []
        for traced in self._queues or ():
            after = f", {_fields(traced.after)}" if traced.after else ""
            sides.append((f'{{{_fields(traced.before)}, "size": ', after))
        entries = [""] * len(sides)
        for step in steps:
            for at, size, token in step.changed:
                before, after = sides[at]
                last = "" if token is _NO_TOKEN else f", {_fields({'lastToken': token})}"
                entries[at] = f"{before}{size}{after}{last}}}"
            head = {
                "step": step.step,
                "workflowName": step.workflow_name,
                "actorInstanceName": step.actor_instance_name,
                "actorKind": step.actor_kind,
                "actorFireCount": step.actor_fire_count,
            }
            tail: dict[str, Any] = {}
            if step.journal_seq is not None:
                tail["journalSeq"] = step.journal_seq
            if step.replayed:
                tail["replayed"] = True
            yield f'{"" if step is steps[0] else ","}\n    {{{_fields(head)}, "queueSizes": ['
            if sum(map(len, entries)) <= _TEXT_PART:
                yield ", ".join(entries)
            else:  # long tokens: no second copy of them all
                for at, entry in enumerate(entries):
                    yield ", " if at else ""
                    yield entry
            yield f"], {_fields(tail)}}}" if tail else "]}"
        said = _runtime_json_dumps(leftovers).replace("\n", "\n  ")
        yield ("\n  ]" if steps else "]") + f',\n  "leftovers": {said}\n}}'


def _fields(values: dict[str, Any]) -> str:
    """The fields of *values* as JSON, without the braces around them: of an
    object, never of a text alone, which the standard library encodes in one
    call whatever its length (`PartedJsonEncoder`)."""
    return _runtime_json_dumps_line(values)[1:-1]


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
