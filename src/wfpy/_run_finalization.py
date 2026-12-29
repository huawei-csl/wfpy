"""Internal helpers for run finalization (overlays, artifacts, run record)."""

from __future__ import annotations

import dataclasses
import logging
import os
import uuid
from collections.abc import Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from wfpy._agent_io_runtime import reply_ends_record
from wfpy._agent_validation_runtime import _is_resource_type
from wfpy._plan_outputs_runtime import _serialize_non_file_outputs, _serialize_value
from wfpy._run_event_stream import RunEventStream
from wfpy._run_artifacts import (
    _AgentContextWriter,
    _build_agent_context_overlay,
    _build_context_overlay,
    _build_viewer_overlay_v1,
    _ContextLiveWriter,
    _plan_has_agents,
    _runtime_json_dumps,
    _runtime_json_dumps_line,
    _rewrite_viewer_overlay_tokens,
    _ViewerOverlayBase,
    _ViewerOverlayWriter,
    _write_text_atomic,
)
from wfpy.types import Resource

logger = logging.getLogger("wfpy")


@dataclasses.dataclass(frozen=True)
class RunWriters:
    """Container for run artifact writers."""

    overlay_writer: _ViewerOverlayWriter
    agent_ctx_writer: _AgentContextWriter | None
    context_live_writer: _ContextLiveWriter | None
    overlay_base: _ViewerOverlayBase
    event_stream: RunEventStream | None = None


def _default_run_id() -> str:
    """Generate a run ID matching the TS runtime format.

    Format: ``YYYY-MM-DDTHH-MM-SS-mmmZ_<8hex>``
    """
    ts = (
        datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%S-")
        + f"{datetime.now(timezone.utc).microsecond // 1000:03d}Z"
    )
    suffix = uuid.uuid4().hex[:8]
    return f"{ts}_{suffix}"


def _sanitize_run_id(run_id: str) -> str:
    """Replace characters unsafe for directory names."""
    import re

    return re.sub(r"[^a-zA-Z0-9_\-]", "-", run_id)


def _format_bytes(n: int) -> str:
    """Human-readable byte size (matches TS ``formatBytes``)."""
    if n < 1024:
        return f"{n} B"
    elif n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    else:
        return f"{n / (1024 * 1024):.1f} MB"


def files_of_viewers(plan: Any, run_out_dir: Path) -> list[str]:
    """The files the viewers of a finished run were given, a line for each,
    ``<viewer's instance path>: <file>``, in the order of the graph.

    From what the run keeps: its journal (each token a firing put on a
    viewer's connection), and where that does not hold them all (a run
    without a queue trace, a file that comes from the run's inputs, from a
    nested workflow's own input or from a ``loop``) the last token of the
    connection, which ``run.wf-viewer.json`` has and an IDE opens; its line
    says it is the last where there were more. A run resumed from a
    checkpoint keeps its own firings alone, so it says those given since.
    Text is no file, and neither is a path at which nothing is."""
    from wfpy._journal_runtime import tokens_of

    given = list(_viewer_inputs(plan))
    kept: dict[tuple[str, str], tuple[int, list[Any]]] = {}
    if given:
        try:
            kept = tokens_of(run_out_dir, {(where, queue_id) for _, where, queue_id, *_ in given})
        except Exception:  # noqa: BLE001 - a finished run fails for nothing said of it
            pass  # no journal, or not one to read: the last tokens say it
    lines: dict[str, None] = {}  # a file given twice is one line
    for viewer, where, queue_id, declared, last in given:
        taken, tokens = kept.get((where, queue_id), (0, []))
        whole = len(tokens) == taken
        note = f" (the last of {taken})" if taken > 1 and not whole else ""
        for token in tokens if whole and tokens else [last]:
            if isinstance(token, Resource):
                token = token.path
            elif not (isinstance(token, Path) or (declared and isinstance(token, str))):
                continue
            if token and os.path.exists(token):
                lines.setdefault(f"{viewer}: {os.path.abspath(token)}{note}")
    return list(lines)


def _viewer_inputs(plan: Any) -> Iterator[tuple[str, str, str, bool, Any]]:
    """Each connection into a viewer, at any depth: the viewer's instance
    path, the instance path of its plan, the queue's id, whether the port is
    declared a file's, and the connection's last token."""
    where = "/".join(plan.overlay_path_prefix)
    for actor in plan.actors:
        if actor.kind == "viewer":
            for port_name, queues in actor.in_queues.items():
                port = actor.meta.input_ports.get(port_name)
                declared = port is not None and _is_resource_type(port.port_type)
                for queue in queues:
                    last = plan.edge_last_token_by_queue_id.get(queue.id)
                    path = "/".join([*plan.overlay_path_prefix, actor.name])
                    yield path, where, queue.id, declared, last
        elif actor.kind == "workflow" and actor.sub_plan:
            yield from _viewer_inputs(actor.sub_plan)


def _setup_run_writers(
    plan: Any,
    rid: str,
    wf_def: Any,
    run_out_dir: Path,
    base_out_dir: Path,
    started_at: datetime,
) -> RunWriters:
    """Create overlay, agent-context, and context-live writers.

    Returns:
        RunWriters container with all writer instances.
    """
    overlay_base = _ViewerOverlayBase(
        run_id=rid,
        workflow_name=wf_def.name or "",
        source_path=plan.source_path,
        started_at=started_at.isoformat(),
        out_dir=str(run_out_dir),
    )
    live_overlay_path = base_out_dir / "run.wf-viewer.live.json"
    overlay_writer = _ViewerOverlayWriter(plan, overlay_base, live_overlay_path)
    plan.overlay_writer = overlay_writer
    overlay_writer.mark_running()

    has_agents = _plan_has_agents(plan)
    agent_ctx_writer: _AgentContextWriter | None = None
    live_agent_ctx_path = base_out_dir / "run.wf-agent-context.live.json"
    event_stream: RunEventStream | None = None
    if has_agents:
        agent_ctx_writer = _AgentContextWriter(
            plan,
            rid,
            wf_def.name or "",
            plan.source_path,
            live_agent_ctx_path,
        )
        plan.agent_context_writer = agent_ctx_writer

        # Live SSE stream of agent message deltas for read-only observers (the IDE).
        # Publish its port in a discovery file next to the other live files; the
        # observer reads the port once and streams. Best-effort: if the server can't
        # start, the run proceeds unaffected (the live files remain the fallback).
        try:
            event_stream = RunEventStream(run_id=rid)
            port = event_stream.start()
            stream_path = base_out_dir / "run.wf-stream.live.json"
            # Beside and renamed: an observer that sees the file reads it whole.
            _write_text_atomic(stream_path, _runtime_json_dumps({
                "version": 1,
                "runId": rid,
                "workflowName": wf_def.name or "",
                "sourcePath": plan.source_path,
                "host": "127.0.0.1",
                "port": port,
                # Per-run bearer token required on every request to the stream. The file
                # lives in the run output dir (same trust boundary as the run itself).
                "token": event_stream.token,
                "eventsUrl": f"http://127.0.0.1:{port}/events",
            }))
            plan.event_stream = event_stream
            event_stream.publish({"type": "run.started", "runId": rid, "workflowName": wf_def.name or ""})
        except Exception as exc:  # never let observation break the run
            logger.warning("Run event stream unavailable: %s", exc)
            event_stream = None
            plan.event_stream = None

    context_live_writer: _ContextLiveWriter | None = None
    live_context_path = base_out_dir / "run.wf-context.live.json"
    if str(plan.context_config.get("mode", "scoped")).lower() != "off":
        context_live_writer = _ContextLiveWriter(
            plan,
            rid,
            wf_def.name or "",
            plan.source_path,
            live_context_path,
        )
        plan.context_live_writer = context_live_writer
        context_live_writer.write()

    return RunWriters(
        overlay_writer=overlay_writer,
        agent_ctx_writer=agent_ctx_writer,
        context_live_writer=context_live_writer,
        overlay_base=overlay_base,
        event_stream=event_stream,
    )


def _persist_run_record(
    plan: Any,
    rid: str,
    wf_def: Any,
    run_out_dir: Path,
    base_out_dir: Path,
    started_at: datetime,
    finished_at: datetime,
    outputs: dict[str, Any],
    *,
    inputs: dict[str, Any] | None = None,
    has_external: bool = False,
    wdir: Path | None = None,
    error: dict[str, Any] | None = None,
    resumed_from: str | None = None,
    extra: dict[str, Any] | None = None,
    ledger: "Ledger | None" = None,
    writer: str = "run",
) -> None:
    """Write run.wf-run.json and append to run-log.jsonl.

    *ledger*, given for a run a stop at once may end: the ledger's line is
    left in it before the record is written (as *writer*'s: ``run``, the
    run's thread, or ``stop``, a stop at once's own), and appended once
    (`Ledger.once`): by this writer when its record is written or could
    not be (``recordWritten: false``); never by a writer whose write a stop
    at once gave up on (`_run_artifacts.cut_writes`), whose line the stop
    appends, as the run's folder then stands."""
    log_entry = ledger_entry(
        plan, rid, wf_def, run_out_dir, started_at, finished_at, outputs,
        inputs=inputs, has_external=has_external, error=error,
        resumed_from=resumed_from, extra=extra,
    )  # fmt: skip
    if ledger is not None:
        ledger.entries[writer] = dict(log_entry)
    run_record = {
        "runId": rid,
        "workflowName": wf_def.name,
        "sourcePath": plan.source_path,
        "cwd": os.getcwd(),
        "startedAt": started_at.isoformat(),
        "finishedAt": finished_at.isoformat(),
        "outDir": str(run_out_dir),
        "baseOutDir": str(base_out_dir),
        "hasExternal": has_external,
        "workDir": str(wdir) if wdir else None,
        "keptWorkDir": True,
        "inputs": {k: _serialize_value(v) for k, v in (inputs or {}).items()},
        "outputs": {k: _serialize_value(v) for k, v in outputs.items()},
        "actors": [
            {
                "instanceName": a.name,
                "entityName": type(a.instance).__name__,
                "entityKind": a.kind,
                "fireCount": a.fire_count,
                # Whether the history is a conversation (`--resume-chat-from`).
                **(
                    {"stateful": bool(a.meta.agent_spec.stateful)}
                    if a.kind == "agent" and getattr(a.meta, "agent_spec", None) is not None
                    else {}
                ),
                **({"chatHistory": a.chat_history} if a.chat_history else {}),
                # Each reply of the history cut, stopped or with no text,
                # paired with its message by index; read by no request.
                **({"replyEnds": ends} if (ends := reply_ends_record(a)) else {}),
                **(
                    {"agentCliSessionIds": a.agent_cli_session_ids}
                    if a.agent_cli_session_ids
                    else {}
                ),
            }
            for a in plan.actors
        ],
        "context": {
            "mode": plan.context_config.get("mode", "scoped"),
            "contextVersion": plan.context_version,
            "journalSize": len(plan.context_journal),
            "contextStore": plan.context_store,
        },
    }
    if error is not None:
        run_record["error"] = error
    if resumed_from is not None:
        run_record["resumedFrom"] = resumed_from
    run_record.update(extra or {})

    run_record_path = run_out_dir / "run.wf-run.json"
    written: bool | None
    try:
        written = _write_text_atomic(run_record_path, _runtime_json_dumps(run_record))
    except OSError:
        written = None  # could not be written (a full disk): said below
    if ledger is not None:
        if written is False:
            return  # given up by a stop at once: the line is the stop's
        if written:
            ledger.written_by = writer
        if not ledger.once(writer):
            return  # the stop at once appended it
    if not written:
        # The ledger says the run happened, and that its folder has no record.
        log_entry["recordWritten"] = False
    append_ledger_line(base_out_dir, log_entry)


class Ledger:
    """A run's line of the ledger, appended once (`once`), true about the
    run's folder as it stands at the end: by the record's writer once its
    record is written, or could not be; by a stop at once that gave up on
    the writes into the folder (`_run_artifacts.cut_writes`), as the folder
    then stands, the record's writer's line where its record is whole."""

    def __init__(self) -> None:
        #: Each writer's line (``run``, ``stop``), left before its record.
        self.entries: dict[str, dict[str, Any]] = {}
        #: The writer whose record is on disk.
        self.written_by: str | None = None
        self._by: dict[str, object] = {}

    def once(self, who: str) -> bool:
        """Whether *who* (``run``, ``stop``, or ``cut``: the stop that gave
        up on the writes) appends the line now: the first to ask (one call
        into C)."""
        token = object()
        return self._by.setdefault("by", token) is token

    @property
    def appended(self) -> bool:
        return "by" in self._by


def ledger_entry(
    plan: Any,
    rid: str,
    wf_def: Any,
    run_out_dir: Path,
    started_at: datetime,
    finished_at: datetime,
    outputs: dict[str, Any],
    *,
    inputs: dict[str, Any] | None = None,
    has_external: bool = False,
    error: dict[str, Any] | None = None,
    resumed_from: str | None = None,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """The run's line of the ledger (``run-log.jsonl``): the run's entry in
    the list of runs, which says which run it was, where its folder is, when
    it ran and how it ended (an IDE's history reads its id, workflow, source,
    times and error). The values it gave are its record's (``outputs`` of
    ``run.wf-run.json``): the line says how many tokens each output port
    gave (``outputTokens``), and the values it was given are its record's
    too (``inputs``): it says how many tokens each input was given
    (``inputTokens``), the same for a run that finished and one that did
    not, so that no size of input or output costs a stop at once, which
    appends it within its bound, its line."""
    log_entry = {
        "runId": rid,
        "workflowName": wf_def.name,
        "sourcePath": plan.source_path,
        "cwd": os.getcwd(),
        "startedAt": started_at.isoformat(),
        "finishedAt": finished_at.isoformat(),
        "outDir": str(run_out_dir),
        "inputTokens": {k: _token_count(v) for k, v in (inputs or {}).items()},
        "outputTokens": {k: _token_count(v) for k, v in outputs.items()},
        "hasExternal": has_external,
    }
    if error is not None:
        log_entry["error"] = error
    if resumed_from is not None:
        log_entry["resumedFrom"] = resumed_from
    log_entry.update(extra or {})
    return log_entry


def _token_count(value: Any) -> int:
    """How many tokens an output port gave: its list's length."""
    return len(value) if isinstance(value, list) else 1


def append_ledger_line(base_out_dir: Path, log_entry: dict[str, Any]) -> None:
    """Append *log_entry* to the ledger, ``run-log.jsonl`` of the output root."""
    run_log_path = base_out_dir / "run-log.jsonl"
    try:
        with open(run_log_path, "a") as f:
            f.write(_runtime_json_dumps_line(log_entry) + "\n")
    except OSError:
        pass


def _write_error_overlay(
    plan: Any,
    overlay_base: _ViewerOverlayBase,
    overlay_writer: _ViewerOverlayWriter,
    run_out_dir: Path,
    error_info: dict[str, Any],
    finished_at: datetime,
) -> None:
    """Write error overlay to run.wf-viewer.json."""
    error_overlay = _build_viewer_overlay_v1(
        plan,
        overlay_base,
        None,
        False,
        finished_at=finished_at.isoformat(),
        error=error_info,
    )
    try:
        viewer_path = run_out_dir / "run.wf-viewer.json"
        _write_text_atomic(viewer_path, _runtime_json_dumps(error_overlay))
    except OSError:
        pass


def _write_queue_trace(
    plan: Any, run_out_dir: Path, finished_at: datetime, *, verbose: bool = False
) -> None:
    """Write run.wf-queues.json -- for a run that failed as for one that did not.

    A failed run is the run most worth stepping through, and the trace is what
    the IDE steps through and what a resume at a step reads.
    """
    if plan.queue_trace and plan.queue_trace.steps:
        trace_json = plan.queue_trace.build(finished_at.isoformat(), plan)
        qt_path = run_out_dir / "run.wf-queues.json"
        steps = list(trace_json.get("steps") or [])
        from wfpy._journal_runtime import note_trace

        # What a resume reads of its steps kept beside the file it placed, so
        # that a stop at once reads them without parsing the trace's values.
        _write_text_atomic(
            qt_path,
            _runtime_json_dumps(trace_json),
            on_replaced=lambda st: note_trace(qt_path, st, steps),
        )
        if verbose:
            logger.info("Queue trace: %d steps → %s", len(plan.queue_trace.steps), qt_path)


def _finalize_run(
    plan: Any,
    rid: str,
    wf_def: Any,
    run_out_dir: Path,
    writers: RunWriters,
    outputs: dict[str, Any],
    *,
    wdir: Path | None = None,
    verbose: bool = False,
) -> None:
    """Write final overlays, queue trace, and run record on success."""
    # Serialize non-File outputs as JSON files in runOutDir (matching TS runtime)
    _serialize_non_file_outputs(plan, outputs, run_out_dir)

    finished_at = datetime.now(timezone.utc)

    # Rewrite edge tokens if intermediates were kept
    if wdir and wdir.is_dir():
        _rewrite_viewer_overlay_tokens(plan, str(wdir), str(wdir))
    final_overlay = _build_viewer_overlay_v1(
        plan,
        writers.overlay_base,
        writers.overlay_writer.active_entries or None,  # static green glow on last actors
        False,
        finished_at=finished_at.isoformat(),
    )
    viewer_final_path = run_out_dir / "run.wf-viewer.json"
    try:
        _write_text_atomic(viewer_final_path, _runtime_json_dumps(final_overlay))
    except OSError:
        pass

    # Final agent context overlay
    if _plan_has_agents(plan):
        agent_ctx = _build_agent_context_overlay(
            plan,
            rid,
            wf_def.name or "",
            plan.source_path,
        )
        agent_ctx_path = run_out_dir / "run.wf-agent-context.json"
        try:
            _write_text_atomic(agent_ctx_path, _runtime_json_dumps(agent_ctx))
        except OSError:
            pass

    if str(plan.context_config.get("mode", "scoped")).lower() != "off":
        context_overlay = _build_context_overlay(
            plan,
            rid,
            wf_def.name or "",
            plan.source_path,
        )
        context_path = run_out_dir / "run.wf-context.json"
        context_journal_path = run_out_dir / "run.wf-context-journal.jsonl"
        try:
            _write_text_atomic(context_path, _runtime_json_dumps(context_overlay))
        except OSError:
            pass
        try:
            with context_journal_path.open("w", encoding="utf-8") as jf:
                for event in plan.context_journal:
                    jf.write(_runtime_json_dumps_line(event) + "\n")
        except OSError:
            pass

    _write_queue_trace(plan, run_out_dir, finished_at, verbose=verbose)

    if verbose:
        logger.info("Run %s finished. Output: %s", rid, run_out_dir)
