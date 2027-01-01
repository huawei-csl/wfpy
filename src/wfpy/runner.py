"""wfpy.runner — FIFO round-robin dataflow scheduler.

Implements the same execution semantics as the wf-lang TypeScript runtime:
- Unbounded FIFO queues on every connection
- Round-robin actor visiting in declaration order
- First-match action selection with guards
- Quiescence-based termination
- Nested workflow recursive execution
- Temporary workDir for intermediate outputs (cleaned up after run)
- Run-ID based output directory structure (``baseOutDir/<runId>/``)
- Run log (``run-log.jsonl``) and run record (``run.wf-run.json``)
"""

from __future__ import annotations

import collections
import concurrent.futures
import contextlib
import copy
import dataclasses
import inspect
import json
import logging
import os
import sys
import re
import shlex
import shutil
import subprocess
import threading
import time
import types
import uuid
from collections.abc import Callable, Iterable, Iterator
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import wfpy._agent_cli_runtime as _agent_cli_runtime
import wfpy._agent_io_runtime as _agent_io_runtime
import wfpy._agent_prompt_runtime as _agent_prompt_runtime
import wfpy._agent_request_runtime as _agent_request_runtime
import wfpy._agent_tools_runtime as _agent_tools_runtime
import wfpy._agent_validation_runtime as _agent_val_runtime
import wfpy._context_runtime as _ctx_runtime
import wfpy._plan_outputs_runtime as _plan_outputs_runtime
import wfpy._run_artifacts as _art_runtime
import wfpy._validation_runtime as _val_runtime
import wfpy._agent_staging_runtime as _staging_runtime
import wfpy._checkpoint_runtime as _checkpoint_runtime
import wfpy._journal_runtime as _journal_runtime
import wfpy._model_host_client as _model_host_client
import wfpy._models_needed as _models_needed
import wfpy._run_folder as _run_folder
import wfpy._stop_runtime as _stop_runtime
import wfpy._tokens as _tokens
import wfpy._viewer_files as _viewer_files
from wfpy._file_names import output_file
from wfpy._stdio_runtime import say
from wfpy._generation_runtime import GENERATION_TRANSPORTS, LocalModels
from wfpy._generation_runtime import failed_firing as failed_generation
from wfpy._generation_runtime import parse_reply as parse_generation_reply
from wfpy._generation_runtime import prompt_template as generation_template
from wfpy._generation_runtime import cancelled_by_an_interrupt as generation_cancelled
from wfpy._elicitation_runtime import ElicitationCancelled
from wfpy._failure_fields import fields_of
from wfpy import _agent_firing_events
from wfpy._action_keys import listed, name_in, quoted
from wfpy._agent_io_runtime import ReplyLacksPorts, ReplyNamesOther, ReplyNotOfPort
from wfpy._agent_text import AgentText, secret_values
from wfpy._mock_agent_runtime import MOCK_TRANSPORT, MOCK_VALUES
from wfpy._node_names import function_of
from wfpy._node_rules import (
    NodeRuleBroken,
    mock_refused,
    node_name,
    reply_lacks,
    reply_names_other,
    reply_refused,
)
import wfpy._step_external_runtime as _ext_runtime
from wfpy._step_streamblocks_runtime import _step_streamblocks_instance
from wfpy._workflow_instance import UnresolvedWorkflowInstance
import wfpy._action_runtime as _action_runtime
import wfpy._invoke_runtime as _invoke_runtime
import wfpy._run_finalization as _run_finalization
from wfpy.core import (
    ActionDef,
    AgentSpec,
    TaskMeta,
    WorkflowDef,
    _active_wf_builder_depth,
    _active_wf_config,
    _WorkflowEnvConfig,
    declared_port_exts,
)
from wfpy.graph import (
    ControlNodeRecord,
    ControlPortInstance,
    ScopeRecord,
    WorkflowGraph,
    ControlRefused,
    refuse_two_sources,
    not_a_list_message,
    sent_no_list_message,
    refuse_connections,
    warn_unfed_constructs,
)
from wfpy.types import (
    File,
    PortDescriptor,
    PortInstance,
    Resource,
    infer_resource_kind,
    port_side,
)

__all__ = ["run", "build_plan", "execute_plan", "FifoPlan"]

logger = logging.getLogger("wfpy")

MAX_STEPS = 100_000

# ── Re-exports from extracted runtime modules ─────────────────────────
# Only symbols actually used within runner.py function bodies are aliased here.
# Tests that need other symbols should import them from the source module.

_ActionContextFacade = _ctx_runtime._ActionContextFacade
_action_accepts_ctx = _ctx_runtime._action_accepts_ctx
_actor_context_policy = _ctx_runtime._actor_context_policy
_apply_context_patch = _ctx_runtime._apply_context_patch
_build_context_view = _ctx_runtime._build_context_view
_merge_dict_deep = _ctx_runtime._merge_dict_deep

ValidationResult = _val_runtime.ValidationResult
LoadedValidatorRegistry = _val_runtime.LoadedValidatorRegistry
load_validator_registry = _val_runtime.load_validator_registry
_get_validator_ids_from_port = _val_runtime._get_validator_ids_from_port
_execute_validator_spec = _val_runtime._execute_validator_spec
run_port_validators = _val_runtime.run_port_validators

_runtime_json_dumps = _art_runtime._runtime_json_dumps
_runtime_json_dumps_line = _art_runtime._runtime_json_dumps_line
_record_edge_token = _art_runtime._record_edge_token
_ViewerOverlayBase = _art_runtime._ViewerOverlayBase
_build_viewer_overlay_v1 = _art_runtime._build_viewer_overlay_v1
_ViewerOverlayWriter = _art_runtime._ViewerOverlayWriter
_plan_has_agents = _art_runtime._plan_has_agents
_build_agent_context_overlay = _art_runtime._build_agent_context_overlay
_AgentContextWriter = _art_runtime._AgentContextWriter
_build_context_overlay = _art_runtime._build_context_overlay
_ContextLiveWriter = _art_runtime._ContextLiveWriter
_rewrite_viewer_overlay_tokens = _art_runtime._rewrite_viewer_overlay_tokens
QueueTraceCollector = _art_runtime.QueueTraceCollector
_agent_debug_enabled = _art_runtime._agent_debug_enabled
_write_agent_debug_artifact = _art_runtime._write_agent_debug_artifact

_is_resource_type = _agent_val_runtime._is_resource_type
_get_effective_lsp_configs = _agent_val_runtime._get_effective_lsp_configs
_max_validator_attempts = _agent_val_runtime._max_validator_attempts
_run_agent_output_validators = _agent_val_runtime._run_agent_output_validators
_run_lsp_validation = _agent_val_runtime._run_lsp_validation
_build_validation_repair_prompt = _agent_val_runtime._build_validation_repair_prompt

AgentToolResult = _agent_tools_runtime.AgentToolResult
AgentToolSpec = _agent_tools_runtime.AgentToolSpec
AgentToolServerSpec = _agent_tools_runtime.AgentToolServerSpec
LoadedAgentToolRegistry = _agent_tools_runtime.LoadedAgentToolRegistry
_default_agent_tool_registry = _agent_tools_runtime._default_agent_tool_registry
_load_agent_tool_registry = _agent_tools_runtime._load_agent_tool_registry
_dispatch_mcp_tool = _agent_tools_runtime._dispatch_mcp_tool
_normalize_tool_auth_mode = _agent_tools_runtime._normalize_tool_auth_mode
_authorize_tool_call = _agent_tools_runtime._authorize_tool_call
_run_python_tool = _agent_tools_runtime._run_python_tool
_sanitize_tool_name = _agent_tools_runtime._sanitize_tool_name
_extract_tool_calls = _agent_tools_runtime._extract_tool_calls
_build_tool_result_messages = _agent_tools_runtime._build_tool_result_messages
_extract_assistant_message = _agent_tools_runtime._extract_assistant_message
_accumulate_stream_response = _agent_tools_runtime._accumulate_stream_response
_PROVIDER_DEFAULTS = _agent_tools_runtime._PROVIDER_DEFAULTS
_resolve_api_key = _agent_tools_runtime._resolve_api_key
_parse_retry_after_ms = _agent_tools_runtime._parse_retry_after_ms

_effective_max_tool_rounds = _agent_prompt_runtime._effective_max_tool_rounds
_run_skill_hook = _agent_prompt_runtime._run_skill_hook
_skill_hook_name = _agent_prompt_runtime._skill_hook_name
_build_effective_agent_prompt = _agent_prompt_runtime._build_effective_agent_prompt

ChatMessage = _agent_io_runtime.ChatMessage
trim_chat_history = _agent_io_runtime.trim_chat_history
summarize_chat_history = _agent_io_runtime.summarize_chat_history
restore_chat_histories = _agent_io_runtime.restore_chat_histories
_read_agent_config = _agent_io_runtime._read_agent_config
_build_agent_runtime_instruction = _agent_io_runtime._build_agent_runtime_instruction
_normalize_agent_response_text = _agent_io_runtime._normalize_agent_response_text
_parse_agent_outputs = _agent_io_runtime._parse_agent_outputs
_single_output_plain_text_fallback_allowed = _agent_io_runtime._single_output_plain_text_fallback_allowed
_extract_agent_context_patch = _agent_io_runtime._extract_agent_context_patch
_build_agent_repair_prompt = _agent_io_runtime._build_agent_repair_prompt
_print_agent_usage_summary = _agent_io_runtime._print_agent_usage_summary
_materialize_agent_file_outputs = _agent_io_runtime._materialize_agent_file_outputs
_stamp_agent_file_output_provenance = _agent_io_runtime._stamp_agent_file_output_provenance
_observed_mcp_tool_names = _agent_io_runtime._observed_mcp_tool_names

_resolve_provider_model = _agent_request_runtime._resolve_provider_model
_is_anthropic_model = _agent_request_runtime._is_anthropic_model
_build_agent_request = _agent_request_runtime._build_agent_request
_compact_prior_history_for_openrouter_retry = (
    _agent_request_runtime._compact_prior_history_for_openrouter_retry
)
_sanitize_prior_history_for_request = _agent_request_runtime._sanitize_prior_history_for_request

_normalize_agent_transport = _agent_cli_runtime._normalize_agent_transport
_normalize_cli_tools_mode = _agent_cli_runtime._normalize_cli_tools_mode
_invoke_agent_opencode_cli = _agent_cli_runtime._invoke_agent_opencode_cli
_invoke_agent_claude_cli = _agent_cli_runtime._invoke_agent_claude_cli
_invoke_agent_codex_cli = _agent_cli_runtime._invoke_agent_codex_cli

_serialize_value = _plan_outputs_runtime._serialize_value
_materialize_outputs = _plan_outputs_runtime._materialize_outputs
_serialize_non_file_outputs = _plan_outputs_runtime._serialize_non_file_outputs
_copy_file_safe = _plan_outputs_runtime._copy_file_safe
export_plan_json = _plan_outputs_runtime.export_plan_json

_directory_listing = _staging_runtime._directory_listing
_resource_meta = _staging_runtime._resource_meta
_build_file_input_meta = _staging_runtime._build_file_input_meta
_build_input_collections = _staging_runtime._build_input_collections
_resolve_cli_staged_dir = _staging_runtime._resolve_cli_staged_dir
_stage_cli_inputs = _staging_runtime._stage_cli_inputs
_dequeue_agent_inputs = _staging_runtime._dequeue_agent_inputs
AGENT_FILE_INPUT_MAX_CHARS = _staging_runtime.AGENT_FILE_INPUT_MAX_CHARS
CLI_AGENT_STAGED_INPUT_DIRNAME = _staging_runtime.CLI_AGENT_STAGED_INPUT_DIRNAME

_step_external = _ext_runtime._step_external
_substitute_tool_placeholders = _ext_runtime._substitute_tool_placeholders

_ordered_internal_actions = _action_runtime._ordered_internal_actions
_try_fire_action = _action_runtime._try_fire_action

# Agent invoke subsystem (moved to _invoke_runtime.py; re-exported for test monkeypatching)
_invoke_agent = _invoke_runtime._invoke_agent
_record_agent_chat_history = _invoke_runtime._record_agent_chat_history
_agent_retry_backoff_seconds = _invoke_runtime._agent_retry_backoff_seconds
_is_transient_agent_error = _invoke_runtime._is_transient_agent_error
AGENT_MAX_TOOL_ROUNDS = _invoke_runtime.AGENT_MAX_TOOL_ROUNDS
AGENT_RETRY_BASE_DELAY_MS = _invoke_runtime.AGENT_RETRY_BASE_DELAY_MS
AGENT_MAX_INTERACTIVE_BACKOFF_MS = _invoke_runtime.AGENT_MAX_INTERACTIVE_BACKOFF_MS
AGENT_MAX_RETRIES = _invoke_runtime.AGENT_MAX_RETRIES
AGENT_FAIL_FAST_RETRY_AFTER_MS = _invoke_runtime.AGENT_FAIL_FAST_RETRY_AFTER_MS
AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS = _invoke_runtime.AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS
AGENT_MAX_REPAIR_TOOL_ROUNDS = _invoke_runtime.AGENT_MAX_REPAIR_TOOL_ROUNDS
CLI_AGENT_PROMPT_MAX_CHARS = _invoke_runtime.CLI_AGENT_PROMPT_MAX_CHARS

# Minimal effective prompt used for CLI session repair — the session already
# has the full skill/instructions loaded from the initial invocation.
AGENT_REPAIR_EFFECTIVE_PROMPT = (
    "You are fixing an error in your previous output. "
    "Use the conversation context and error details below. "
    "Return the corrected content in the same structured format as before."
)

# Empty output detection & reprompting
EMPTY_OUTPUT_REPROMPT_MSG = (
    "Your C++ output file is empty or nearly empty — it does not contain valid source code. "
    "You did not follow the guidance provided. "
    "Please generate the complete, correct source file and write it to the output."
)
MAX_EMPTY_OUTPUT_REPROMPTS = 6

# Run finalization helpers (moved to _run_finalization.py)
_default_run_id = _run_finalization._default_run_id
_sanitize_run_id = _run_finalization._sanitize_run_id
_format_bytes = _run_finalization._format_bytes

# ═══════════════════════════════════════════════════════════════════════════


def _attach_agent_response_meta(
    messages: list[ChatMessage],
    response_debug_meta: dict[str, Any],
    actor: "RuntimeActor | None" = None,
) -> None:
    """Attach non-content agent metadata to the last assistant message.

    A ``replyEnd`` (a reply cut, stopped or with no text) is not put on the
    message, which a later request is made of, but kept on *actor* beside
    it (`RuntimeActor.reply_ends`), for the run's records."""

    if not messages or not response_debug_meta:
        return
    for message in reversed(messages):
        if str(message.get("role", "")).strip().lower() != "assistant":
            continue
        thinking = response_debug_meta.get("thinking")
        if isinstance(thinking, str) and thinking.strip():
            message["thinking"] = thinking
        reply_time_ms = response_debug_meta.get("replyTimeMs")
        if isinstance(reply_time_ms, (int, float)):
            message["replyTimeMs"] = int(reply_time_ms)
        opencode_session_id = response_debug_meta.get("opencodeSessionID")
        if isinstance(opencode_session_id, str) and opencode_session_id.strip():
            message["opencodeSessionID"] = opencode_session_id.strip()
        # The agent's session -- id, connector, directory -- for opening it
        # again in the agent's own CLI (`opencodeSessionID` is the older,
        # OpenCode-named field, kept for readers of it).
        agent_session = response_debug_meta.get("agentSession")
        if isinstance(agent_session, dict) and agent_session.get("id"):
            message["agentSession"] = dict(agent_session)
        reply_end = response_debug_meta.get("replyEnd")
        if isinstance(reply_end, dict) and actor is not None:
            # The firing's count as the journal and the run record give it.
            actor.reply_ends.append((message, {**reply_end, "fireCount": actor.fire_count + 1}))
        return


# ═══════════════════════════════════════════════════════════════════════════
# Queue
# ═══════════════════════════════════════════════════════════════════════════


# The tokens the firing running on this thread has taken, in the order it took
# them. Set only while `_atomic_firing` holds it; a dequeue anywhere else is not
# part of a firing and is not logged.
_firing_log = threading.local()


def _log_taken(queue: "Queue", values: list[Any]) -> None:
    log: list[tuple[Queue, Any]] | None = getattr(_firing_log, "taken", None)
    if log is not None:
        log.extend((queue, value) for value in values)


def _log_put(queue: "Queue", value: Any) -> None:
    log: list[tuple[Queue, Any]] | None = getattr(_firing_log, "put", None)
    if log is not None:
        log.append((queue, value))


def _held(queue: "Queue") -> bool:
    """Whether a token put on *queue* now is held by the firing running on
    this thread, its actor's output, until the firing ends."""
    holds: frozenset[Queue] | None = getattr(_firing_log, "holds", None)
    return holds is not None and queue in holds


def _final_queues(queue: "Queue") -> Iterator["Queue"]:
    """The queues a token put on *queue* lands on: *queue* itself, or, for
    a nested workflow's output edge (`_Outlet`), its parent's queues."""
    if isinstance(queue, _Outlet):
        for target in queue.targets:
            yield from _final_queues(target)
    else:
        yield queue


class _atomic_firing:
    """A firing happens whole or not at all.

    It happened: its inputs consumed, its outputs queued. Or it did not: its
    inputs back at the head of their queues, in order, no output of it left
    in a queue, nothing journalled. There is no third state for a checkpoint
    to save and a resume to repeat. A firing whose body returned has
    happened, whatever its journal entry's write does: the journal is the
    record of a firing, not part of what it did (an agent's reply is paid
    for, and its conversation keeps the turn).

    Every actor kind takes its tokens before it runs -- an action after its
    guard, a tool or an agent on entry -- so a firing that raised had already
    lost them; they are given back before the error propagates. Safe without
    holding the queues for the whole firing: one actor never fires twice at
    once, and every queue has one consumer, so nothing else takes from the
    head meanwhile. A producer appending to the tail is unaffected.

    The tokens it puts on its actor's output queues (*actor*'s, when given)
    are held here, and queued only once the body has returned: what fails
    before that (an output's copy, an overlay's write, the line printed at
    the end) leaves no output where a worker downstream could have taken
    it, and none in a checkpoint beside the inputs given back. The counters
    the firing spent (its fire count, an agent's firings without input) are
    put back with its inputs. What the action did beyond its tokens and
    counters (its task's fields, a conversation, the shared context, files)
    is not undone, as when an action raises.

    Its journal entry is written by `journal`, after the body and before the
    outputs are queued, so that an entry of a consumer always follows its
    producer's. An entry that cannot be written (an interrupt included)
    leaves the firing happened: its outputs are queued, its inputs and
    counters stay spent, and the error is raised by `raise_unjournalled`
    once the firing is closed.

    How it ended is decided here, once, for the run's record and for its
    tokens alike (*said*, the run's `_stop_runtime.Firing`): by `happened`
    when the body returns, by the exit when it raises (*outcome_of* reads
    the error). A firing the stop at once's look found running (`cut`,
    settled by the look before its end) writes nothing at its end, however
    it ends: no journal entry, no output queued, no input given back. Its
    inputs stay taken, as the record says (`Firing.said`'s ``taken``), so
    what the files of the stop say of the queues is what the look found,
    whenever its end comes. The step it is not given is the scheduler's
    reading of the same fact (`_record_actor_fire`).
    """

    def __init__(
        self,
        actor: "RuntimeActor | None" = None,
        said: "_stop_runtime.Firing | None" = None,
        outcome_of: "Callable[[BaseException], str] | None" = None,
        *,
        holds: "Iterable[Queue] | None" = None,
        failing: "list[BaseException] | None" = None,
    ) -> None:
        self._actor = actor
        # The run's failing errors (`run()`'s ``_wf_failing``), shared by its
        # plans: an entry that could not be written fails the run, and is
        # put there before the outputs are queued, so that no scheduler of
        # the run starts a firing on them meanwhile.
        self._failing = failing
        self._said = said
        self._outcome_of = outcome_of
        # The queues it holds its tokens for, when not its actor's outputs
        # (a nested workflow's feed holds its child's input queues).
        self._holds = holds
        # What the firing took and put, in order: the journal records both.
        self.taken: list[tuple[Queue, Any]] = []
        self.put: list[tuple[Queue, Any]] = []
        # The files it copied into a parent's folder (a nested workflow's
        # output, `_Outlet`), removed if it does not happen, or by the look
        # of a stop at once that cuts it; the plans whose queues it put
        # tokens on, woken once they are queued.
        self.copied = _stop_runtime.Copies(said)
        self.wakes: list[FifoPlan] = []
        self.unjournalled: BaseException | None = None
        if said is not None:
            # What the look says it had taken, and removes, if it cuts it.
            said.tokens = self.taken
            said.copies = self.copied

    def happened(self) -> bool:
        """The body returned: the firing ended, unless the stop at once's
        look came first and cut it. Settles its end (`Firing.settle`, one
        call into C) and says whether it happened: whether its journal entry
        is written and its outputs queued."""
        said = self._said
        return said is None or said.settle(_stop_runtime.ENDED) == _stop_runtime.ENDED

    def journal(self, write: Callable[[], Any]) -> None:
        """Write the firing's journal entry with *write*, its body done: a
        failure of the write is kept, to be raised once the firing has
        happened (`raise_unjournalled`), never undoing it."""
        try:
            write()
        except BaseException as exc:  # noqa: BLE001 - raised after the firing
            self.unjournalled = exc

    def raise_unjournalled(self) -> None:
        """Raise the error of an entry that could not be written, if any:
        the firing it comes after ended, and the error is the run's (a
        stop's ``cause``), not the firing's (`_step_actor`)."""
        error, self.unjournalled = self.unjournalled, None
        if error is not None:
            with contextlib.suppress(Exception):
                error._wfpy_unjournalled = True  # type: ignore[attr-defined]
            raise error

    def __enter__(self) -> "_atomic_firing":
        self._outer = (
            getattr(_firing_log, "taken", None),
            getattr(_firing_log, "put", None),
            getattr(_firing_log, "holds", None),
            getattr(_firing_log, "copied", None),
            getattr(_firing_log, "wakes", None),
        )
        actor = self._actor
        holds: frozenset[Queue] | None = None
        if self._holds is not None:
            holds = frozenset(q for queue in self._holds for q in _final_queues(queue))
        elif actor is not None:
            # A nested workflow's output edge is its parent's queues.
            holds = frozenset(
                q for queues in actor.out_queues.values() for queue in queues
                for q in _final_queues(queue)
            )  # fmt: skip
        if actor is not None:
            self._counters = (actor.fire_count, actor.agent_fire_budget)
        _firing_log.taken = self.taken
        _firing_log.put = self.put
        _firing_log.holds = holds
        _firing_log.copied = self.copied
        _firing_log.wakes = self.wakes
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        holds = _firing_log.holds
        (
            _firing_log.taken,
            _firing_log.put,
            _firing_log.holds,
            _firing_log.copied,
            _firing_log.wakes,
        ) = self._outer
        said = self._said
        if exc_type is None:
            if not self.happened():
                # Cut by the stop at once: nothing of its end is written.
                self._remove_copies()
                return
            # It happened: its outputs are queued now, in the order it put
            # them, and it keeps what it took, whatever fails after this.
            if self.unjournalled is not None and self._failing is not None:
                self._failing.append(self.unjournalled)
            if holds:
                for queue, value in self.put:
                    if queue in holds:
                        queue.publish(value)
            # A parent's scheduler, whose queue a nested workflow's output
            # reached, looks again.
            for plan in self.wakes:
                plan.notify_scheduler(progress=True)
            return
        self._remove_copies()
        if said is not None:
            outcome = (
                self._outcome_of(exc) if self._outcome_of is not None else _stop_runtime.FAILED
            )
            said.settle(outcome, exc)
            if said.cut:
                # Cut by the stop at once: its inputs stay taken, none of
                # its outputs is queued, whatever its end raised.
                return
        # It did not: its held outputs are dropped, its inputs given back.
        for queue, value in reversed(self.taken):
            queue.give_back(value)
        if self._actor is not None:
            self._actor.fire_count, self._actor.agent_fire_budget = self._counters

    def _remove_copies(self) -> None:
        """The files copied for outputs that are not queued: gone with them."""
        self.copied.remove()


class Queue:
    """Unbounded FIFO token queue on one connection edge.  Thread-safe.

    It holds tokens, not values: what is put on it is a copy no task's code
    has (`_tokens.send`), shared by the queues of the other consumers, and what
    is taken off is copied before a task's code is given it (`_tokens.sealed`).
    So neither ``enqueue`` nor ``dequeue`` copies."""

    __slots__ = (
        "id",
        "items",
        "from_actor",
        "from_port",
        "to_actor",
        "to_port",
        "overlay_ast_path",
        "_lock",
    )

    def __init__(
        self,
        queue_id: str,
        from_actor: str = "",
        from_port: str = "",
        to_actor: str = "",
        to_port: str = "",
        overlay_ast_path: str | None = None,
    ) -> None:
        self.id = queue_id
        self.items: collections.deque[Any] = collections.deque()
        self.from_actor = from_actor
        self.from_port = from_port
        self.to_actor = to_actor
        self.to_port = to_port
        self.overlay_ast_path = overlay_ast_path
        self._lock = threading.Lock()

    def enqueue(self, value: Any) -> None:
        if _held(self):
            # An output of the firing on this thread: queued when it ends.
            _log_put(self, value)
            return
        with self._lock:
            self.items.append(value)
        _log_put(self, value)

    def publish(self, value: Any) -> None:
        """Queue an output a firing held, once the firing has happened."""
        with self._lock:
            self.items.append(value)

    def dequeue(self) -> Any:
        with self._lock:
            value = self.items.popleft()
        _log_taken(self, [value])
        return value

    def give_back(self, value: Any) -> None:
        """Return a token taken by a firing that failed, to the head."""
        with self._lock:
            self.items.appendleft(value)

    def peek(self, n: int = 1) -> list[Any]:
        """Return up to *n* items without removing them."""
        with self._lock:
            return list(self.items)[:n]

    def size(self) -> int:
        with self._lock:
            return len(self.items)

    def clear(self) -> None:
        with self._lock:
            self.items.clear()

    def try_dequeue(self, n: int = 1) -> list[Any] | None:
        """Atomically check availability and dequeue *n* items.

        Returns the dequeued items, or ``None`` if insufficient tokens.
        """
        with self._lock:
            if len(self.items) < n:
                return None
            values = [self.items.popleft() for _ in range(n)]
        _log_taken(self, values)
        return values

    def __repr__(self) -> str:
        return f"Queue({self.id!r}, len={self.size()})"


class _Outlet(Queue):
    """A nested workflow's output edge (``b.Out-->WF.Out`` in the child):
    not a queue of its own, but where its producer puts a token on the
    parent's queues for that output (``i.Out-->c.In``, one a consumer),
    which the producer's firing holds and queues at its end as any output
    (`_atomic_firing`): where the token is follows from that firing's
    settled end, and nothing moves it between two queues after.

    A put records the token on the child's edge for the viewer, copies a
    file into the folder of the parent's run (`_streamed_output_path`,
    inside the firing, so the copy fails or happens with it), and puts the
    copy on each of the parent's queues, recorded on each there. Built by
    `_join_nested_outputs`; a child in a child puts through two."""

    __slots__ = ("sub_plan", "port_name", "targets", "target_plan")
    #: It records itself on the viewer's edges, child's and parent's:
    #: a producer's own record after its put is none (`_record_edge_token`).
    records_itself = True

    def __init__(
        self, edge: Queue, sub_plan: "FifoPlan", port_name: str, targets: list[Queue],
        target_plan: "FifoPlan",
    ) -> None:  # fmt: skip
        super().__init__(
            edge.id, edge.from_actor, edge.from_port, edge.to_actor, edge.to_port,
            edge.overlay_ast_path,
        )  # fmt: skip
        self.sub_plan = sub_plan
        self.port_name = port_name
        self.targets = targets
        self.target_plan = target_plan

    def enqueue(self, value: Any) -> None:
        _art_runtime._record_edge(self.sub_plan, self, value)
        copied = getattr(_firing_log, "copied", None)
        handed = _streamed_output_path(self.sub_plan, self.port_name, value, copied)
        for target in self.targets:
            target.enqueue(handed)
            if not isinstance(target, _Outlet):
                _art_runtime._record_edge(self.target_plan, target, handed)
        if any(not isinstance(target, _Outlet) for target in self.targets):
            self.landed()

    def landed(self) -> None:
        """A token was put on the parent's queues: its scheduler looks again
        once the firing has queued it, or now, outside a firing."""
        wakes: list[FifoPlan] | None = getattr(_firing_log, "wakes", None)
        if wakes is not None:
            wakes.append(self.target_plan)
        else:
            self.target_plan.notify_scheduler(progress=True)

    def publish(self, value: Any) -> None:  # pragma: no cover - never held
        raise RuntimeError(f"{self.id}: an output edge of a nested workflow holds no token")

    def dequeue(self) -> Any:  # pragma: no cover - nothing reads an output edge
        raise RuntimeError(f"{self.id}: an output edge of a nested workflow holds no token")

    def try_dequeue(self, n: int = 1) -> list[Any] | None:
        return None

    def size(self) -> int:
        return 0

    def __repr__(self) -> str:
        return f"_Outlet({self.id!r} -> {[t.id for t in self.targets]!r})"


# ═══════════════════════════════════════════════════════════════════════════
# Actor wrappers (runtime representation)
# ═══════════════════════════════════════════════════════════════════════════


def _agent_fire_budget(meta: Any) -> int:
    """How many times an agent may fire with nothing on its inputs.

    `@agent(fireable_without_input=N)` says it. An agent that declares no input
    port can fire in no other way, so N is all its firings; when the decorator
    gives no count it fires once, as the `@source` at the head of a graph does.
    No count is 0 in the spec. The decorator refuses a 0 that was written for
    such an agent, so 0 here never stands for "do not fire".
    """
    count = max(0, int(meta.agent_spec.fireable_without_input))
    if not meta.input_ports:
        return max(1, count)
    return count


class RuntimeActor:
    """Runtime wrapper around a task / workflow instance."""

    def __init__(
        self,
        name: str,
        instance: Any,
        meta: Any,
        kind: str,
        scope_id: str = "scope:root",
        control: ControlNodeRecord | None = None,
    ) -> None:
        self.name = name
        self.instance = instance
        self.meta = meta
        self.kind = kind  # "internal" | "external" | "agent" | "viewer" | "workflow"
        self.fire_count = 0
        self.scope_id = scope_id
        self.control = control

        # Control node runtime state
        self._control_initialized: bool = False
        self._control_running: bool = False

        # port_name → list[Queue]  (fan-out: one output port may feed multiple queues)
        self.in_queues: dict[str, list[Queue]] = {}
        self.out_queues: dict[str, list[Queue]] = {}

        # For workflow actors
        self.sub_plan: FifoPlan | None = None

        # A composite firing in progress -- a nested workflow running its
        # sub-plan, an if / loop running its branch. Set before it runs the
        # other firings and cleared once they are done, so a firing a failure
        # interrupted is still marked, and a resumed run finishes it.
        self.pending: dict[str, Any] | None = None

        # Whether its last firing was replayed from another run's journal.
        self.replayed = False

        # The actions of this actor that have returned a dict with no key of
        # their only output port, said once a run each
        # (`_action_runtime._say_dict_without_its_port`). Not checkpointed: a
        # resumed run is another run, and says it again.
        self.said_dicts_without_port: set[str] = set()

        # By action, the tokens its guard refused last and the copy it looks
        # at (`_tokens.Asked`). Not checkpointed: made again.
        self.guard_copies: dict[str, _tokens.Asked] = {}

        # By action, which tokens its guard never reads, with the code that
        # says so (`_action_runtime._unread`). Not checkpointed: found again.
        self.guard_unread: dict[str, tuple[Any, frozenset[int]]] = {}

        # Conversation history used for UI/debug overlays; only stateful agents
        # feed it back into subsequent requests.
        self.chat_history: list[dict[str, str]] = []

        # Transport session IDs for CLI backends with persistent server-side
        # conversations (for example, opencode --session).
        self.agent_cli_session_ids: dict[str, str] = {}

        # Each reply of a message of `chat_history` that was cut, stopped or
        # had no text: the message itself, and what the run's records say
        # of it (`replyEnd`, with the firing's count). Kept beside the
        # history, not in it, since requests are made of the history; an
        # entry goes when its message leaves the history.
        self.reply_ends: list[tuple[dict[str, Any], dict[str, Any]]] = []
        # The kinds of warning a summary of `chat_history` has said in this
        # run (a summary cut, one with no text): each is said once.
        self.summary_warnings: set[str] = set()

        # How many times an agent may still fire with nothing on its inputs.
        self.agent_fire_budget: int | None = None
        if kind == "agent" and getattr(meta, "agent_spec", None) is not None:
            self.agent_fire_budget = _agent_fire_budget(meta)


# ═══════════════════════════════════════════════════════════════════════════
# FifoPlan — the master runtime structure
# ═══════════════════════════════════════════════════════════════════════════


class FifoPlan:
    """The runtime execution plan for one workflow invocation.

    Contains the ordered list of actors, all queues, and workflow-level
    I/O mappings.
    """

    def __init__(self, name: str = "") -> None:
        self.name = name
        self.actors: list[RuntimeActor] = []
        self.all_queues: list[Queue] = []
        # The run's firing journal, shared with every sub-plan (see
        # _journal_runtime). None when the run keeps none.
        self.journal: _journal_runtime.Journal | None = None
        self.scopes: dict[str, ScopeRecord] = {}
        self.control_nodes: dict[str, ControlNodeRecord] = {}

        # Workflow-level I/O
        # wf input port name → list of queues that receive external tokens
        self.wf_input_queues: dict[str, list[Queue]] = {}
        # wf output port name → list of queues that collect output tokens
        self.wf_output_queues: dict[str, list[Queue]] = {}
        # wf output port descriptors (for materialization)
        self.wf_output_ports: dict[str, PortDescriptor] = {}
        # Materialized output stem = prefix + port + suffix; a nested
        # workflow gets "<instance>__" / "__<firing>" (see _output_stem).
        self.output_name_prefix: str = ""
        self.output_name_suffix: str = ""
        # Stable external resource/file paths that should keep provenance when
        # later internal tasks simply re-emit them.
        self.wf_input_resource_paths: set[str] = set()

        # Extra directories to search for external tool executables
        self.search_paths: list[str] = []
        # Extra environment variables for external tool subprocesses
        self.env: dict[str, str] = {}

        # Workflow source file path (for CWD resolution)
        self.source_path: str = ""

        # Temporary working directory for intermediate outputs
        self.work_dir: str = ""

        # Runtime options (tool-auth mode, streaming, etc.)
        self.options: dict[str, Any] = {}

        # Maximum worker threads for parallel execution (None → executor default)
        self.max_workers: int | None = None

        # Validator registry (loaded before plan execution)
        self.validator_registry: LoadedValidatorRegistry | None = None

        # Queue trace collector (optional)
        self.queue_trace: QueueTraceCollector | None = None

        # Edge tracking for viewer overlay
        # overlay_ast_path → {queueId, fromEntity, toEntity, outPort, inPort}
        self.edge_info_by_ast_path: dict[str, dict[str, str]] = {}
        # overlay_ast_path → last value that traversed the edge
        self.edge_last_token_by_ast_path: dict[str, Any] = {}
        # queue_id → {queueId, fromEntity, toEntity, outPort, inPort}
        self.edge_info_by_queue_id: dict[str, dict[str, str]] = {}
        # queue_id → last value that traversed the edge
        self.edge_last_token_by_queue_id: dict[str, Any] = {}
        # How many tokens each queue has written to edge-tokens/, numbering the files.
        self.edge_token_counts: dict[str, int] = {}

        # Viewer overlay writer (set by run(), None in standalone execute_plan)
        self.overlay_writer: _ViewerOverlayWriter | None = None
        # Workflow-instance path prefix used by the shared overlay writer.
        self.overlay_path_prefix: list[str] = []
        # Agent context writer (set by run())
        self.agent_context_writer: _AgentContextWriter | None = None
        # Live SSE event stream for read-only observers (set by run()).
        self.event_stream: Any | None = None

        # Shared lock for concurrent writer access (overlay, agent ctx, queue trace)
        self._parallel_lock = threading.Lock()

        # Scheduler wakeups let nested workflows stream outputs to their parent
        # while the nested workflow actor is still running.
        self._scheduler_condition = threading.Condition()
        self._scheduler_wake_seq = 0
        self._scheduler_progress_seq = 0
        # A nested workflow's plan: the folder its file outputs are copied
        # to for its parent, and how many of each port its firing has
        # copied (`_streamed_output_path`, through its `_Outlet`s).
        self.streamed_out_dir: str = ""
        # Its output ports' edges (`_Outlet`), in the order the child's
        # edges had them: part of its graph (`_checkpoint_runtime._graph_shape`).
        self.outlets: list[_Outlet] = []
        self._streamed_output_counts: dict[str, int] = {}

        # Shared context primitives
        self.context_store: dict[str, Any] = {}
        self.context_journal: list[dict[str, Any]] = []
        self.context_version: int = 0
        self.context_commit_seq: int = 0
        self._context_lock = threading.Lock()
        self.context_config: dict[str, Any] = {
            "mode": "scoped",
            "budget": 1200,
            "summarize": True,
            "resume_from": None,
        }
        # Context live writer (set by run())
        self.context_live_writer: _ContextLiveWriter | None = None

    def notify_scheduler(self, *, progress: bool = False) -> None:
        """Wake the scheduler after completion or externally-visible queue progress."""

        with self._scheduler_condition:
            self._scheduler_wake_seq += 1
            if progress:
                self._scheduler_progress_seq += 1
            self._scheduler_condition.notify_all()


# ═══════════════════════════════════════════════════════════════════════════
# Plan builder
# ═══════════════════════════════════════════════════════════════════════════


def _control_name(graph: WorkflowGraph, port: ControlPortInstance) -> str:
    record = graph.control_nodes.get(port.control_node_id)
    return record.name if record is not None else port.control_name


def build_plan(
    graph: WorkflowGraph,
    wf_def: WorkflowDef | None = None,
) -> FifoPlan:
    """Convert a WorkflowGraph into a FifoPlan ready for execution."""
    plan = FifoPlan(name=graph.name)

    plan.scopes = dict(graph.scopes)
    plan.control_nodes = dict(graph.control_nodes)

    # 1. Create RuntimeActors from graph actors (preserving declaration order)
    actor_map: dict[str, RuntimeActor] = {}
    for entry_kind, entry_id in graph._creation_order:
        if entry_kind == "actor":
            rec = graph.actors[entry_id]
            meta = rec.meta
            if isinstance(meta, TaskMeta):
                kind = meta.kind
            elif isinstance(meta, WorkflowDef):
                kind = "workflow"
            else:
                kind = "internal"

            ra = RuntimeActor(
                name=rec.instance_name,
                instance=rec.instance,
                meta=meta,
                kind=kind,
                scope_id=rec.scope_id,
            )
            actor_map[rec.instance_name] = ra
            plan.actors.append(ra)
        elif entry_kind == "control":
            record = graph.control_nodes[entry_id]
            ra = RuntimeActor(
                name=record.name,
                instance=record,
                meta=record,
                kind=f"control-{record.kind}",
                scope_id=record.parent_scope_id,
                control=record,
            )
            actor_map[record.name] = ra
            plan.actors.append(ra)

    # 2. Wire connections → create queues. A queue's id names it in every
    # file of the run (the trace, the journal, the checkpoint), so no two may
    # share one: a pair of ports joined twice is one edge already
    # (`WorkflowGraph.add_connection`), and two pairs that would read alike
    # (a node named `WF` beside a boundary port) are refused.
    queue_ids: set[str] = set()
    for conn in graph.connections:
        src = conn.from_port
        tgt = conn.to_port

        # Resolve port names and actor names
        if isinstance(src, str):
            src_actor_name = ""
            src_port_name = src
        elif isinstance(src, ControlPortInstance):
            # Its construct's name as the body binds it (`rename_control_node`),
            # given after the port was taken.
            src_actor_name = _control_name(graph, src)
            src_port_name = src.port_name
        elif isinstance(src, PortInstance):
            src_actor_name = src.actor_instance._wfpy_instance_name
            src_port_name = src.port_name
        else:
            raise ValueError(f"Invalid source: {src}")

        if isinstance(tgt, str):
            tgt_actor_name = ""
            tgt_port_name = tgt
        elif isinstance(tgt, ControlPortInstance):
            tgt_actor_name = _control_name(graph, tgt)
            tgt_port_name = tgt.port_name
        elif isinstance(tgt, PortInstance):
            tgt_actor_name = tgt.actor_instance._wfpy_instance_name
            tgt_port_name = tgt.port_name
        else:
            raise ValueError(f"Invalid target: {tgt}")

        queue_id = (
            f"{src_actor_name or 'WF'}.{src_port_name}-->{tgt_actor_name or 'WF'}.{tgt_port_name}"
        )
        if queue_id in queue_ids:
            raise ValueError(
                f"workflow {graph.name!r}: two connections would have one queue id, "
                f"{queue_id!r}: a node named 'WF' reads as the workflow's own ports, and a "
                "node named as a control node (if, loop) as that node. Rename the node."
            )
        queue_ids.add(queue_id)
        q = Queue(
            queue_id=queue_id,
            from_actor=src_actor_name,
            from_port=src_port_name,
            to_actor=tgt_actor_name,
            to_port=tgt_port_name,
        )
        plan.all_queues.append(q)
        qi: dict[str, str] = {
            "queueId": queue_id,
            "outPort": src_port_name,
            "inPort": tgt_port_name,
        }
        if src_actor_name:
            qi["fromEntity"] = src_actor_name
        if tgt_actor_name:
            qi["toEntity"] = tgt_actor_name
        plan.edge_info_by_queue_id[queue_id] = qi

        # Wire to source actor's out_queues (or workflow input)
        if src_actor_name and src_actor_name in actor_map:
            ra = actor_map[src_actor_name]
            ra.out_queues.setdefault(src_port_name, []).append(q)
        else:
            # Workflow-level input
            plan.wf_input_queues.setdefault(src_port_name, []).append(q)

        # Wire to target actor's in_queues (or workflow output)
        if tgt_actor_name and tgt_actor_name in actor_map:
            ra = actor_map[tgt_actor_name]
            ra.in_queues.setdefault(tgt_port_name, []).append(q)
        else:
            # Workflow-level output
            plan.wf_output_queues.setdefault(tgt_port_name, []).append(q)

    # 3. Copy config (search_paths + env) from the workflow definition
    if wf_def is not None:
        if wf_def.search_paths:
            plan.search_paths = list(wf_def.search_paths)
        if wf_def.env:
            plan.env = dict(wf_def.env)
        # Store output port descriptors for materialization
        for attr, pd in (wf_def.ports or {}).items():
            name = pd.name or attr
            if port_side(name, pd.direction) == "out":
                plan.wf_output_ports[name] = pd
        # A function workflow declares its outputs in `outputs={...}`; a
        # Resource there (`File(ext=".mlir")`) carries the extension its
        # materialized copy keeps.
        for name, port_type in (wf_def.output_names or {}).items():
            if name in plan.wf_output_ports or not _is_resource_type(port_type):
                continue
            plan.wf_output_ports[name] = PortDescriptor(
                name=name,
                port_type=port_type,
                direction="out",
                ext=port_type.ext if isinstance(port_type, Resource) else "",
                validate=[],
                attr_name=name,
            )

    # 4. Build sub-plans for nested workflow actors
    for ra in plan.actors:
        if ra.kind == "workflow" and isinstance(ra.meta, WorkflowDef):
            # An instance answers from a past run; its child never runs. One
            # whose run could not be read is drawn, but nothing runs it.
            recorded = getattr(ra.instance, "_wfpy_workflow_instance", None)
            if isinstance(recorded, UnresolvedWorkflowInstance):
                raise recorded.exc
            if recorded is not None:
                continue
            # Built with the arguments the parent's call gave it
            # (`core._nested_workflow_arguments`), for each instance its own.
            args, kwargs = nested_workflow_arguments(ra.instance)
            sub_graph = _build_workflow_graph(ra.meta, args, kwargs)
            sub_plan = build_plan(sub_graph, ra.meta)
            _inherit_plan_config(plan, sub_plan)
            ra.sub_plan = sub_plan
            _join_nested_outputs(plan, ra, sub_plan)

    return plan


def _join_nested_outputs(plan: FifoPlan, actor: RuntimeActor, sub_plan: FifoPlan) -> None:
    """A nested workflow's output port has no queue of its own: each edge
    into it (``b.Out-->WF.Out`` in the child) becomes an `_Outlet` onto the
    parent's queues of that port (``i.Out-->c.In``, one a consumer; none
    for an output nothing reads), in every list a producer of the child,
    or of a child of it, puts on. The child's queue is gone from its plan:
    the trace, the journal and the checkpoint name the parent's queue."""
    for port_name, edges in sub_plan.wf_output_queues.items():
        for edge in edges:
            targets = list(actor.out_queues.get(port_name, []))
            outlet = _Outlet(edge, sub_plan, port_name, targets, plan)
            sub_plan.outlets.append(outlet)
            _retarget(sub_plan, edge, outlet)
            if edge in sub_plan.all_queues:
                sub_plan.all_queues.remove(edge)
        sub_plan.wf_output_queues[port_name] = []


def _retarget(plan: FifoPlan, old: Queue, new: Queue) -> None:
    """Put *new* in place of *old* wherever a producer of *plan*, or of a
    plan nested in it, puts a token (an actor's output, the workflow's
    input passed straight to its output, an outlet's targets)."""

    def swap(queues: list[Queue]) -> None:
        for index, queue in enumerate(queues):
            if queue is old:
                queues[index] = new
            elif isinstance(queue, _Outlet):
                swap(queue.targets)

    for queues in plan.wf_input_queues.values():
        swap(queues)
    for actor in plan.actors:
        for queues in actor.out_queues.values():
            swap(queues)
        if actor.sub_plan is not None:
            _retarget(actor.sub_plan, old, new)


def _inherit_plan_config(parent: FifoPlan, child: FifoPlan) -> None:
    """Inherit a parent's search_paths / env / source_path into a sub-plan.

    The child's own sub-plans were built before it inherited anything, so the
    inheritance is pushed down again from here: without that, a tool two
    workflows below an ``@config`` never sees it.
    """
    if parent.search_paths and not child.search_paths:
        child.search_paths = list(parent.search_paths)
    if parent.env:
        merged_env = dict(parent.env)
        merged_env.update(child.env)  # child overrides parent
        child.env = merged_env
    if parent.source_path and not child.source_path:
        child.source_path = parent.source_path
    for ra in child.actors:
        if ra.sub_plan is not None:
            _inherit_plan_config(child, ra.sub_plan)


def _declared_port_sources(wf_def: WorkflowDef) -> dict[tuple[str, str], dict[str, Any]]:
    """Where each declared workflow port is written, for "go to source", by
    its side (``in``, ``out``) and its name, which an input and an output may
    share.

    A function workflow declares its ports as the keys of
    ``@workflow(inputs={...}, outputs={...})``, located by parsing the
    decorator; a class workflow as its ``Ports`` entries. A port found in
    neither falls back to the declaration's first line.
    """
    import ast
    import inspect
    import textwrap

    sources: dict[tuple[str, str], dict[str, Any]] = {}
    written = [
        (pd, pd.name or attr, {"file": pd.source_file, "line": pd.source_line})
        for attr, pd in (wf_def.ports or {}).items()
        if pd.source_file and pd.source_line
    ]
    for pd, name, place in written:
        sources.setdefault((pd.direction, name), place)
    for _pd, name, place in written:
        for side in ("in", "out"):
            sources.setdefault((side, name), place)

    target = wf_def.builder_fn or wf_def.cls
    if target is None:
        return sources
    try:
        file = inspect.getsourcefile(target) or ""
        lines, start = inspect.getsourcelines(target)
        tree = ast.parse(textwrap.dedent("".join(lines)))
    except (OSError, TypeError, SyntaxError):
        return sources

    definition = tree.body[0] if tree.body else None
    for decorator in getattr(definition, "decorator_list", []):
        if not isinstance(decorator, ast.Call):
            continue
        for keyword in decorator.keywords:
            if keyword.arg not in ("inputs", "outputs") or not isinstance(keyword.value, ast.Dict):
                continue
            side = "in" if keyword.arg == "inputs" else "out"
            for key in keyword.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    place = {"file": file, "line": start + key.lineno - 1}
                    sources.setdefault((side, key.value), place)
    for side, names in (("in", wf_def.input_names), ("out", wf_def.output_names)):
        for name in names:
            sources.setdefault((side, name), {"file": file, "line": start})
    return sources


def nested_workflow_arguments(instance: Any) -> tuple[tuple[Any, ...], dict[str, Any]]:
    """The ``(args, kwargs)`` a parent's call gave the nested workflow
    ``instance``: none for a workflow that is not nested."""
    arguments = getattr(instance, "_wfpy_workflow_arguments", None)
    if arguments is None:
        return (), {}
    args, kwargs = arguments
    return tuple(args), dict(kwargs)


def _build_workflow_graph(
    wf_def: WorkflowDef,
    args: tuple[Any, ...] = (),
    kwargs: dict[str, Any] | None = None,
) -> WorkflowGraph:
    """Execute a @workflow builder function to produce its WorkflowGraph.

    ``args`` and ``kwargs`` are what the builder is called with: a nested
    workflow's are its parent's call's (`nested_workflow_arguments`); a
    workflow run on its own takes its defaults."""
    graph = WorkflowGraph(name=wf_def.name)
    graph.definition = wf_def
    graph.factory_name = wf_def.factory_name
    if wf_def.factory_name:
        graph.factory_builder = wf_def.builder_fn
    if wf_def.factory_parameters:
        graph.factory_parameters = copy.deepcopy(wf_def.factory_parameters)
    graph.input_names = dict(wf_def.input_names)
    graph.output_names = dict(wf_def.output_names)
    graph.port_sources = _declared_port_sources(wf_def)
    graph.port_exts = declared_port_exts(wf_def)
    with graph:
        builder_fn = wf_def.builder_fn
        if builder_fn is not None:
            locals_snapshot: dict[str, Any] | None = None
            prev = None
            sys_mod = None
            depth_token = _active_wf_builder_depth.set(_active_wf_builder_depth.get() + 1)
            try:
                import sys

                sys_mod = sys

                def _trace(frame: types.FrameType, event: str, arg: Any) -> object:
                    nonlocal locals_snapshot
                    if event == "return" and frame.f_code is builder_fn.__code__:
                        locals_snapshot = dict(frame.f_locals)
                    return _trace

                prev = sys_mod.getprofile()
                sys_mod.setprofile(_trace)
                graph.builder_code = getattr(builder_fn, "__code__", None)
                builder_fn(*args, **(kwargs or {}))
            finally:
                try:
                    if sys_mod is not None:
                        sys_mod.setprofile(prev)
                except Exception:
                    pass
                _active_wf_builder_depth.reset(depth_token)
            if locals_snapshot:
                # Each node and control construct named as the body binds it
                # (`_node_names`: the name its making statement binds it
                # to, else the first bound of those that hold it), where it
                # was made in the list.
                graph.name_from_the_body(
                    locals_snapshot, function_of(getattr(builder_fn, "__code__", None))
                )
                # A node the body holds that belongs to no graph is said, from
                # the same snapshot of the body's locals the names above are
                # read from: the names are this graph's nodes, the warning
                # is of nodes of no graph, so the two passes never meet.
                from wfpy.graph import warn_held_without_a_graph

                warn_held_without_a_graph(graph, locals_snapshot, builder_fn)
        elif wf_def.cls is not None:
            # Class-based: look for connections attribute or a build() method
            connections = getattr(wf_def.cls, "connections", None)
            if connections is not None:
                from wfpy.graph import connect
                from wfpy.types import _assigned_lines

                # Each is said at the class's `connections` line, not at
                # this line of wfpy's.
                written = _assigned_lines(wf_def.cls).get("connections")
                where = {"file": written[0], "line": written[1]} if written else None
                for src_str, tgt_str in connections:
                    made, again = len(graph.connections), len(graph.duplicate_connections)
                    connect(src_str, tgt_str)
                    if where is None:
                        continue
                    if len(graph.connections) > made:
                        graph.connections[-1].source = dict(where)
                    elif len(graph.duplicate_connections) > again:
                        graph.duplicate_connections[-1][1].source = dict(where)
    # Once the nodes have their names, which each of these says: a construct
    # that nothing feeds is warned of, one with two sources is refused, and so
    # is a connection that a rule forbids.
    definition = wf_def.builder_fn or wf_def.cls
    warn_unfed_constructs(graph, getattr(definition, "__module__", None))
    refuse_two_sources(graph)
    refuse_connections(graph)
    return graph


# ═══════════════════════════════════════════════════════════════════════════
# ── Parallel-scheduler helpers ──────────────────────────────────────────────


def _is_actor_maybe_ready(actor: RuntimeActor) -> bool:
    """Quick check: does this actor *potentially* have enough tokens to fire?

    This is a loose (may-false-positive) check so the parallel phase doesn't
    waste thread-pool submissions on actors that definitely can't fire yet.
    The precise readiness test happens inside ``_step_actor``.
    """
    if actor.kind.startswith("control-"):
        return False

    # A nested workflow a failure interrupted: its tokens are in its sub-plan.
    if actor.pending is not None:
        return True

    # Agent with remaining fireable-without-input budget
    if actor.kind == "agent" and actor.agent_fire_budget is not None and actor.agent_fire_budget > 0:
        return True

    # No input ports → always fireable. Not an agent: with nothing to read it
    # fires out of its budget, and the check above has just found none left.
    if not actor.in_queues and actor.kind != "agent":
        return True

    if actor.kind == "internal":
        meta = actor.meta
        if isinstance(meta, TaskMeta):
            for adef in _ordered_internal_actions(actor):
                consumes = adef.consumes
                if consumes is None:
                    continue
                if consumes == {}:
                    return True

    # At least one input queue has a token (a port has one producer, so one
    # queue: `graph.refused_connections`).
    for queues in actor.in_queues.values():
        if queues and queues[0].size() > 0:
            return True

    return False


def _collect_ready_actors(
    plan: FifoPlan,
    active_scopes: set[str],
) -> list[RuntimeActor]:
    """Return non-control actors in *active_scopes* that look ready to fire."""
    ready: list[RuntimeActor] = []
    for actor in plan.actors:
        if actor.kind.startswith("control-"):
            continue
        if actor.scope_id not in active_scopes:
            continue
        if _is_actor_maybe_ready(actor):
            ready.append(actor)
    return ready


def _copy_into(src: str, out: Any) -> None:
    """Copy the bytes of the file *src* into *out*, a file opened for
    writing."""
    with open(src, "rb") as source:
        shutil.copyfileobj(source, out)


def _streamed_output_path(
    plan: FifoPlan, port_name: str, value: Any, copied: "_stop_runtime.Copies | None" = None
) -> Any:
    """A nested workflow's output token as its parent gets it: a file copied
    into the folder of the run (the plan's `streamed_out_dir`), named for
    the instance, its firing and the token's index; any other value as it
    is. *copied*, the firing's copies (`_stop_runtime.Copies`)."""

    port_desc = plan.wf_output_ports.get(port_name)
    if value is None or isinstance(value, Resource):
        return value
    locator = str(value)
    resource_kind = infer_resource_kind(locator)
    is_file = resource_kind == "file"
    if port_desc and _is_resource_type(port_desc.port_type) and resource_kind not in {"folder", "url", "http"}:
        is_file = True
    if not is_file and locator and os.path.isfile(locator):
        is_file = True
    if not is_file:
        return value

    ext = port_desc.ext if port_desc and port_desc.ext else ""
    stem = _plan_outputs_runtime._output_stem(plan, port_name)
    # Each token its own index. A port has one producer, which fires once at a
    # time (`graph.refused_connections`): nothing else counts here.
    index = plan._streamed_output_counts.get(port_name, 0)
    plan._streamed_output_counts[port_name] = index + 1
    out_dir = Path(plan.streamed_out_dir or ".")
    if index == 0:
        dst = out_dir / f"{stem}{ext}"
    else:
        dst = out_dir / f"{stem}__{index}{ext}"
    if not os.path.isfile(locator):
        # The token names a file that is not there (a task's path to no file,
        # or a run continued from its journal whose stopped run's file was
        # removed or moved): the firing fails here, naming that file, never
        # later on a copy never made.
        where = "/".join([*plan.overlay_path_prefix]) or "the workflow"
        continued = bool(plan.options.get("_wf_continued_from"))
        raise _val_runtime.FileGone(
            f"output '{port_name}' of {where} names the file {locator}, which does not "
            "exist: nothing to copy into the run's folder"
            + (
                " (this run continues another from its journal, and reads each file its "
                "firings gave where they wrote it: was it moved or removed?)"
                if continued
                else ""
            )
        )
    # Made beside its name and renamed: the name a token carries is a whole
    # file or none, whenever the process ends. Both go with a firing that
    # does not happen (`_atomic_firing`) and with one a stop at once cuts
    # (`_stop_runtime.Copies`, written through the file it opened: a part
    # the look removed is in no folder); a part is left only by a process
    # killed outright in the copy, a hidden `.part` no token names.
    part = str(dst.with_name(f".{dst.name}.{os.getpid()}.{threading.get_ident()}.part"))
    copies = copied if copied is not None else _stop_runtime.Copies()
    os.makedirs(out_dir, exist_ok=True)
    out = copies.open(part)
    if out is None:  # cut: none of its outputs is queued
        return str(dst)
    with out:
        _copy_into(locator, out)
    with contextlib.suppress(OSError):
        shutil.copystat(locator, part)
    copies.place(part, str(dst))
    return str(dst)


# ── Scheduler — FIFO round-robin (sequential) / dataflow-parallel ───────────
# ═══════════════════════════════════════════════════════════════════════════


def execute_plan(
    plan: FifoPlan,
    inputs: dict[str, Any] | None = None,
    *,
    max_workers: int | None = None,
    out_dir: str | Path | None = None,
    work_dir: str | Path | None = None,
    verbose: bool = False,
    report_leftovers: bool = True,
) -> dict[str, Any]:
    """Execute a FifoPlan using dataflow-parallel scheduling.

    When *max_workers* is ``None`` (the default), ready non-control actors
    execute concurrently via ``ThreadPoolExecutor`` (its default thread count,
    typically ``min(32, os.cpu_count()+4)``).  Set *max_workers=1* to restore
    the legacy sequential round-robin behaviour.  Control nodes (``if_`` /
    ``loop``) always run in a sequential phase before each parallel round.

    Returns a dict mapping workflow output port names to their final values.
    """
    if inputs:
        _seed_inputs(plan, inputs)

    if out_dir is None:
        out_dir = Path("./wf-out")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    has_external = any(a.kind == "external" for a in plan.actors)
    if work_dir is not None:
        wdir = Path(work_dir)
        wdir.mkdir(parents=True, exist_ok=True)
    elif has_external:
        wdir = out_dir / "work"
        wdir.mkdir(parents=True, exist_ok=True)
    else:
        wdir = out_dir
    plan.work_dir = str(wdir)
    plan.max_workers = max_workers

    steps = 0
    active_scopes: set[str] = {"scope:root"}
    worker_limit = max_workers if max_workers is not None else min(32, (os.cpu_count() or 1) + 4)

    # ── Build the parallel executor (None → ThreadPoolExecutor default) ──
    executor_ctx = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    # The requests this run has on model hosts, which an interrupt cancels; a
    # nested workflow's plan has its parent's, in the options it copies.
    plan.options.setdefault("_wf_generations", _model_host_client.Generations())
    # The models the run's local generation agents can ask for, by host, which
    # a host is told before its first load (`_generation_runtime.LocalModels`);
    # a nested workflow's plan has its parent's.
    # The plan that made it says, at its end, what models loaded again cost.
    local_models: LocalModels | None = None
    if "_wf_local_models" not in plan.options:
        local_models = plan.options["_wf_local_models"] = LocalModels.of_plan(plan)
    # A Ctrl-C's request (`run()` puts it in the options; a nested plan has
    # its parent's): once asked, nothing more is fired.
    stop: _stop_runtime.StopRequest | None = plan.options.get("_wf_stop")

    try:
        with executor_ctx as executor, _cancel_generations_on_interrupt(plan):
            in_flight: dict[concurrent.futures.Future[Any], RuntimeActor] = {}
            running_actors: set[RuntimeActor] = set()
            blocked_until_progress: dict[RuntimeActor, int] = {}
            # The progress count when each actor in flight was asked to fire.
            asked_at: dict[RuntimeActor, int] = {}

            def _record_actor_fire(actor: RuntimeActor) -> None:
                nonlocal steps
                if actor.__dict__.pop("_wf_cut", False):
                    return  # cut by the stop at once: no step (`_step_actor`)
                steps += 1
                if plan.queue_trace:
                    plan.queue_trace.record_fire(plan, actor)
                if verbose:
                    logger.info(
                        "Step %d: %s fired (total fires: %d)",
                        steps,
                        actor.name,
                        actor.fire_count,
                    )
                if steps > MAX_STEPS:
                    raise RuntimeError(
                        f"Exceeded {MAX_STEPS} steps — possible infinite loop. "
                        f"Last actor: {actor.name}"
                    )

            def _run_control_phase() -> bool:
                control_fired = False
                if _stop_runtime.in_force(stop):
                    return False
                for actor in plan.actors:
                    if not actor.kind.startswith("control-"):
                        continue
                    if plan.overlay_writer:
                        plan.overlay_writer.set_active_with_prefix(
                            actor, plan.overlay_path_prefix
                        )
                    try:
                        fired = _step_actor(actor, plan, wdir, verbose, active_scopes)
                    except BaseException:
                        # Ended, by raising: what is running says it no more.
                        if plan.overlay_writer:
                            plan.overlay_writer.remove_active_with_prefix(
                                actor, plan.overlay_path_prefix
                            )
                        raise
                    if fired:
                        if plan.overlay_writer:
                            plan.overlay_writer.remove_active_with_prefix(
                                actor, plan.overlay_path_prefix
                            )
                        if plan.agent_context_writer and actor.kind in ("agent", "internal"):
                            plan.agent_context_writer.write()
                        control_fired = True
                        _record_actor_fire(actor)
                        plan.notify_scheduler(progress=True)
                    else:
                        # Clear the false-positive "maybe-ready" from the live viewer.
                        if plan.overlay_writer:
                            plan.overlay_writer.remove_active_with_prefix(
                                actor, plan.overlay_path_prefix
                            )
                return control_fired

            def _fire_one(actor: RuntimeActor) -> bool:
                """Fire *actor* (runs in thread-pool thread)."""

                # Mark actor active in viewer overlay (best-effort, cosmetic)
                if plan.overlay_writer:
                    plan.overlay_writer.set_active_with_prefix(
                        actor, plan.overlay_path_prefix
                    )
                try:
                    fired = _step_actor(actor, plan, wdir, verbose, set(active_scopes))
                except BaseException:
                    # Ended, by raising: the live file's `active` is what is
                    # running, and the other firings may go on a while.
                    if plan.overlay_writer:
                        plan.overlay_writer.remove_active_with_prefix(
                            actor, plan.overlay_path_prefix
                        )
                    raise
                if fired:
                    with plan._parallel_lock:
                        if plan.overlay_writer:
                            plan.overlay_writer.remove_active_with_prefix(
                                actor, plan.overlay_path_prefix
                            )
                        if plan.agent_context_writer and actor.kind in ("agent", "internal"):
                            plan.agent_context_writer.write()
                        _record_actor_fire(actor)
                    plan.notify_scheduler(progress=True)
                    return True

                # Clear the false-positive "maybe-ready" from the live viewer.
                if plan.overlay_writer:
                    plan.overlay_writer.remove_active_with_prefix(
                        actor, plan.overlay_path_prefix
                    )
                return False

            def _wake_when_done(_future: concurrent.futures.Future[Any]) -> None:
                plan.notify_scheduler()

            def _submit_ready_actors() -> bool:
                submitted = False
                if _stop_runtime.in_force(stop) or plan.options.get("_wf_failing"):
                    # Stopping, or failing: a firing ended whose entry could
                    # not be written, its error not yet out of its worker.
                    return False
                for actor in _collect_ready_actors(plan, active_scopes):
                    if len(in_flight) >= worker_limit:
                        break
                    if actor in running_actors:
                        continue
                    if blocked_until_progress.get(actor) == plan._scheduler_progress_seq:
                        continue
                    asked_at[actor] = plan._scheduler_progress_seq
                    future = executor.submit(_fire_one, actor)
                    in_flight[future] = actor
                    running_actors.add(actor)
                    future.add_done_callback(_wake_when_done)
                    submitted = True
                return submitted

            while True:
                completed = [future for future in list(in_flight) if future.done()]
                for future in completed:
                    actor = in_flight.pop(future)
                    running_actors.discard(actor)
                    asked = asked_at.pop(actor)
                    fired = future.result()  # propagate any exception
                    if fired:
                        blocked_until_progress.pop(actor, None)
                    else:
                        # Held until there is progress since it was *asked*.
                        # Another actor may have fired after this one looked at
                        # its queues and before its answer is read here; held
                        # from now, it would never see the token that made.
                        blocked_until_progress[actor] = asked

                control_fired = False
                if not in_flight:
                    control_fired = _run_control_phase()

                submitted = _submit_ready_actors()

                if not in_flight:
                    if _stop_runtime.in_force(stop):
                        # Every firing in flight has ended: the plan is
                        # between two firings, and the run stops here.
                        raise KeyboardInterrupt
                    if not control_fired and not submitted:
                        # Firings still waiting to be replayed can never come
                        # due now: the run has gone another way. Carry on live.
                        journal = plan.journal
                        if (
                            journal is not None
                            and journal.replaying
                            and not plan.overlay_path_prefix
                            and journal.pending()
                        ):
                            journal.stop_replay("the run went quiet with firings left to replay")
                            blocked_until_progress.clear()
                            continue
                        break  # quiescence
                    continue

                with plan._scheduler_condition:
                    wake_seq = plan._scheduler_wake_seq
                    if not any(future.done() for future in in_flight):
                        plan._scheduler_condition.wait_for(
                            lambda: plan._scheduler_wake_seq != wake_seq
                            or any(future.done() for future in in_flight),
                            timeout=0.1,
                        )
    except Exception as exc:
        # Once a stop is asked, a firing that failed (a tool the Ctrl-C
        # ended, a generation it cancelled) gave its tokens back, and the
        # executor has waited for the others: the run is stopped, not failed.
        if _stop_runtime.in_force(stop):
            raise KeyboardInterrupt from exc
        raise
    finally:
        if local_models is not None:
            for line in local_models.reload_lines():
                say(f"[wfpy][agent] {line}")

    if verbose:
        logger.info("Quiescence reached after %d total steps.", steps)
        if report_leftovers:
            _report_leftover_tokens(plan)

    materialized = _materialize_outputs(plan, out_dir)

    outputs: dict[str, Any] = {}
    for port_name, queues in plan.wf_output_queues.items():
        if port_name in materialized:
            outputs[port_name] = materialized[port_name]
            continue

        values: list[Any] = []
        for q in queues:
            if q.size() > 0:
                # The caller's own: another output may hold the same token.
                said = f"be the workflow's output {port_name!r}"
                values.extend(_tokens.sealed(token, said) for token in list(q.items))
        outputs[port_name] = values if values else None

    return outputs


@contextlib.contextmanager
def _cancel_generations_on_interrupt(plan: FifoPlan) -> Iterator[None]:
    """On an interrupt (Ctrl-C), cancel the run's generations before the
    executor waits for its firings: a generation may take minutes, and is
    cancelled at the end of its step. A failure is not an interrupt: the
    firings in flight end as they would."""
    try:
        yield
    except BaseException as exc:
        if not isinstance(exc, Exception):
            generations = plan.options.get("_wf_generations")
            if generations is not None:
                generations.interrupt()
        raise


def _seed_inputs(plan: FifoPlan, inputs: dict[str, Any]) -> None:
    """Seed workflow-level input queues with the provided values."""
    for port_name, value in inputs.items():
        queues = plan.wf_input_queues.get(port_name)
        if queues is None:
            available = list(plan.wf_input_queues.keys())
            raise ValueError(f"Unknown workflow input port {port_name!r}. Available: {available}")
        locator = ""
        if isinstance(value, (File, Resource)):
            locator = str(value.path or "").strip()
        elif isinstance(value, str):
            locator = value.strip()
        if locator and os.path.exists(locator):
            try:
                plan.wf_input_resource_paths.add(str(Path(locator).resolve()))
            except OSError:
                plan.wf_input_resource_paths.add(locator)
        if not isinstance(inputs, _tokens.SealedInputs):
            value = _tokens.sealed(value, f"be the workflow's input {port_name!r}")
        _tokens.hand_on(plan, queues, value)


def _report_leftover_tokens(plan: FifoPlan) -> None:
    """Warn about tokens left in non-output queues, a sub-workflow's too."""
    for entry in _art_runtime.leftover_queues(plan):
        logger.warning("Leftover tokens in queue %s: %d item(s)", entry["queueId"], entry["count"])


# ═══════════════════════════════════════════════════════════════════════════
# Actor stepping
# ═══════════════════════════════════════════════════════════════════════════


def _step_actor(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None = None,
) -> bool:
    """Attempt to fire one action on the given actor. Returns True if fired.
    The firing has its run's folder (`_run_folder`) on whatever thread it
    runs: two runs at once in one process each see their own."""
    with _run_folder.firing(plan.options.get(_run_folder.OPTION)):
        return _step_actor_of_the_run(actor, plan, out_dir, verbose, active_scopes)


def _step_actor_of_the_run(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None = None,
) -> bool:
    if active_scopes is not None and actor.scope_id not in active_scopes:
        return False
    if actor.kind.startswith("control-") and actor._control_running:
        return False
    # A nested workflow and an if / loop are composite: one firing of theirs
    # runs other actors' firings to completion, and each of those is atomic on
    # its own. Giving back theirs as well would hand a token to a firing that
    # already consumed it, and its sub-plan or branch would see it twice.
    if actor.kind == "workflow":
        return _step_workflow(actor, plan, out_dir, verbose)
    if actor.kind in ("control-if", "control-loop"):
        if actor.pending is not None:
            return _finish_control(actor, plan, out_dir, verbose, active_scopes)
        return _dispatch_step(actor, plan, out_dir, verbose, active_scopes)

    journal = plan.journal
    actor.replayed = False
    if journal is not None and journal.replaying:
        # A replayed firing is a firing: its outputs are queued after its
        # entry, and it has happened whatever the entry's write does.
        with _atomic_firing(actor, failing=plan.options.get("_wf_failing")) as replay:
            replayed = journal.replay_firing(plan, actor, replay)
        replay.raise_unjournalled()
        if replayed is not None:
            actor.replayed = replayed
            if replayed:
                _note_viewer_files(actor, plan, replay)
            return replayed

    context_version = plan.context_version
    # What a Ctrl-C waits for, and names: the firings running now.
    stop: _stop_runtime.StopRequest | None = plan.options.get("_wf_stop")
    # Every leaf firing of every kind: how it ended goes in the run's record.
    running = (
        stop.firing_started([*plan.overlay_path_prefix, actor.name], actor, actor.fire_count)
        if stop is not None
        else None
    )
    # The firing's record entry, which says how it ended once for every
    # reader (`_settled`): an actor fires once at a time.
    said = stop.firing(running) if stop is not None else None
    actor.__dict__["_wf_firing"] = said
    try:
        with _atomic_firing(
            actor,
            said,
            lambda exc: _how_it_ended(exc, plan, actor),
            failing=plan.options.get("_wf_failing"),
        ) as firing:
            fired = _dispatch_step(actor, plan, out_dir, verbose, active_scopes)
            # Its end, decided once (`_atomic_firing.happened`): a firing the
            # stop at once cut writes no entry. Before its outputs are
            # queued, so that a consumer's entry follows it; a write that
            # fails is raised once the firing has happened.
            happened = firing.happened()
            _end_agent_events(actor, said)
            if happened:
                _record_generated(actor, plan)
            if happened and fired and journal is not None:
                firing.journal(
                    lambda: journal.record(plan, actor, firing.taken, firing.put, context_version)
                )
        firing.raise_unjournalled()
    except BaseException as exc:
        _note_failed_firing(exc, plan, actor)
        if stop is not None:
            # As `_atomic_firing` settled it (`ended` for an entry whose
            # write failed after the firing happened).
            settled = said.outcome if said is not None else None
            stop.firing_ended(running, settled or _how_it_ended(exc, plan, actor), exc)
        if said is not None and not getattr(exc, "_wfpy_unjournalled", False):
            # The record's cause is a firing that failed, never one stopped.
            with contextlib.suppress(Exception):
                exc._wfpy_outcome = said.outcome  # type: ignore[attr-defined]
        raise
    finally:
        actor.__dict__.pop("_wf_firing", None)
        # An agent firing whose events were not ended on its way (a raise
        # after its body returned): as its end was settled.
        leftover = actor.__dict__.pop("_wf_firing_events", None)
        actor.__dict__.pop("_wf_generated", None)
        if leftover is not None:
            leftover.end((said.outcome if said is not None else None) or "failed")
    if stop is not None:
        stop.firing_ended(running)
    # A firing the stop at once cut (`Firing.cut`, settled before its end)
    # takes no step (`_record_actor_fire`), as it wrote no entry and queued
    # nothing: what it gave came of the stop's kill (a child ended early).
    cut = actor.__dict__["_wf_cut"] = said is not None and said.cut
    if fired and not cut:
        _note_viewer_files(actor, plan, firing)
    return fired


def _note_viewer_files(actor: RuntimeActor, plan: FifoPlan, firing: _atomic_firing) -> None:
    """The files a viewer's firing took, for the end of `wfpy run`: noted
    once the firing has ended, its end settled as such (one that failed was
    raised out of `_step_actor`, and one the stop at once cut notes none)."""
    files: _viewer_files.ViewerFiles | None = plan.options.get(_viewer_files.OPTION)
    if files is not None and actor.kind == "viewer":
        files.note(plan, actor, firing.taken)


def _note_failed_firing(exc: BaseException, plan: FifoPlan, actor: RuntimeActor) -> None:
    """Mark *exc* with the instance path of the firing it came out of.

    The innermost firing marks it first; a nested workflow it propagates out
    of leaves the mark alone. So the run's error names the actor that failed,
    under every nested workflow it is in -- not merely the last actor the
    overlay saw become active, which with parallel workers need not be the one
    that failed, and which carries no path.
    """
    if getattr(exc, "_wfpy_failed_path", None) is not None:
        return
    try:
        exc._wfpy_failed_path = [*plan.overlay_path_prefix, actor.name]  # type: ignore[attr-defined]
    except (AttributeError, TypeError):
        pass


def _firings_said(firings: list[_stop_runtime.Firing]) -> list[dict[str, Any]]:
    """Firings as the run's record says them (`_stop_runtime.Firing.said`)."""
    return [firing.said() for firing in firings]


def failed_instance_path(exc: BaseException) -> list[str] | None:
    """The instance path :func:`_note_failed_firing` put on *exc*, if any."""
    path = getattr(exc, "_wfpy_failed_path", None)
    return list(path) if isinstance(path, list) and path else None


def _dispatch_step(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None,
) -> bool:
    if actor.kind == "internal":
        return _step_internal(actor, out_dir, plan, verbose)
    elif actor.kind == "external":
        return _step_external(actor, out_dir, plan, verbose)
    elif actor.kind == "agent":
        return _agent_firing(actor, out_dir, plan, verbose)
    elif actor.kind == "workflow":
        return _step_workflow(actor, plan, out_dir, verbose)
    elif actor.kind == "viewer":
        return _step_viewer(actor, plan, verbose)
    elif actor.kind == "streamblocks":
        # A `design` facade IS an ordinary task — it declares its own ports and
        # actions, so it fires exactly like any other. Only an `instance` does
        # something different, and what it does is run `calpy run`.
        annotation = actor.meta.annotations.get("streamblocks") or {}
        if annotation.get("facade") == "instance":
            return _step_streamblocks_instance(actor, out_dir, plan, verbose)
        return _step_internal(actor, out_dir, plan, verbose)
    elif actor.kind == "source":
        # An ordinary task: the decorator wrote the emit action, so the normal
        # firing rules apply and the guard is what stops it after one token.
        return _step_internal(actor, out_dir, plan, verbose)
    elif actor.kind == "control-if":
        return _step_control_if(actor, plan, out_dir, verbose, active_scopes)
    elif actor.kind == "control-loop":
        return _step_control_loop(actor, plan, out_dir, verbose, active_scopes)
    else:
        raise ValueError(f"Unknown actor kind: {actor.kind}")


def _a_generation(actor: RuntimeActor | None) -> bool:
    """Whether *actor* is a generation agent (`GENERATION_TRANSPORTS`):
    the only kind whose cancelled request is the stop's (a conversing
    agent's error, whatever its type, is its own)."""
    spec = getattr(getattr(actor, "meta", None), "agent_spec", None)
    if spec is None:
        return False
    try:
        return _normalize_agent_transport(spec) in GENERATION_TRANSPORTS
    except Exception:  # noqa: BLE001 - not an agent the run could fire
        return False


def _how_it_ended(
    exc: BaseException, plan: FifoPlan, actor: RuntimeActor | None = None
) -> str:
    """How a firing that raised *exc* ended, ``stopped`` or ``failed``: the
    one rule of the run's events (`_agent_firing`) and of its record
    (`_stop_runtime.StopRequest.firing_ended`, from `_step_actor`). Stopped:
    an interrupt, or, once the run's stop is asked, a generation or a
    question the stop cancelled."""
    if isinstance(exc, KeyboardInterrupt):
        return _stop_runtime.STOPPED
    stop = plan.options.get("_wf_stop")
    if _stop_runtime.in_force(stop) and (
        (generation_cancelled(exc) and (actor is None or _a_generation(actor)))
        or isinstance(exc, ElicitationCancelled)
    ):
        return _stop_runtime.STOPPED
    if getattr(exc, "_wfpy_ended_by_sigint", False) and stop is not None and stop.arrived():
        # A tool given the terminal, which the terminal's Ctrl-C ended with
        # wfpy: the person stopped it (`_step_external_runtime`).
        return _stop_runtime.STOPPED
    return _stop_runtime.FAILED


def _settled(
    actor: RuntimeActor, exc: BaseException, plan: FifoPlan
) -> tuple[str, BaseException | None]:
    """How the firing of *actor* that raised *exc* ended, as the run's record
    says it (`_stop_runtime.Firing.settle`, decided once), and the error to
    say with it: none for a firing the stop at once cut, whose error is the
    stop's own doing. The events' end and the run's line read this."""
    outcome = _how_it_ended(exc, plan, actor)
    said: _stop_runtime.Firing | None = actor.__dict__.get("_wf_firing")
    if said is None:
        return outcome, exc
    return said.settle(outcome, exc), (None if said.cut else exc)


def _agent_firing(actor: RuntimeActor, out_dir: Path, plan: FifoPlan, verbose: bool) -> bool:
    """`_step_agent`, and the end of the firing it starts in the run's event
    stream, with its outcome (`_agent_firing_events`)."""
    try:
        try:
            fired = _step_agent(actor, out_dir, plan, verbose)
        except Exception as exc:
            if hasattr(exc, "failure") or not _a_generation(actor):
                raise
            # Outside the transport's own work: before it, or with its reply.
            raise _generation_failed(actor, exc, plan) from exc
    except BaseException as exc:
        events = actor.__dict__.pop("_wf_firing_events", None)
        if events is not None:
            events.end(*_settled(actor, exc, plan))
        raise
    if actor.__dict__.get("_wf_firing") is None:
        # No record entry to settle (`execute_plan` without a stop): ended.
        events = actor.__dict__.pop("_wf_firing_events", None)
        if events is not None:
            events.end("ended")
    # Otherwise its end is published by `_step_actor` once settled
    # (`_end_agent_events`): a stop at once's look may still cut it.
    return fired


def _generation_failed(actor: RuntimeActor, exc: Exception, plan: FifoPlan) -> Exception:
    """A generation agent's firing that failed in the runner's own part of
    it, as its transport says a failure (`_failure_fields`)."""
    spec = actor.meta.agent_spec
    name = str(getattr(spec, "model", "") or "")
    path = _journal_runtime.actor_path(plan, actor)
    return failed_generation(exc, path, name, source=plan.options.get("source_path"))


def _note_generated(actor: RuntimeActor, outputs: Any) -> None:
    """What a generation firing made, a file each as its transport says it (a
    picture's width and height, a sound's seconds, rate and channels): in its
    ``agent.message.end``, and in the run's record once it has happened."""
    made = [dict(item) for item in outputs or [] if isinstance(item, dict)]
    actor.__dict__["_wf_generated"] = (actor.fire_count, made)
    events = actor.__dict__.get("_wf_firing_events")
    if events is not None:
        events.publish({"type": "agent.message.end", **events.held, "generated": made})


def _record_generated(actor: RuntimeActor, plan: FifoPlan) -> None:
    fire, made = actor.__dict__.pop("_wf_generated", None) or (0, [])
    record = plan.options.get("_wf_generated")
    if made and isinstance(record, list):
        instance = "/".join([*plan.overlay_path_prefix, actor.name])
        record.append({"instance": instance, "fire": fire, "outputs": made})


def _end_agent_events(actor: RuntimeActor, said: _stop_runtime.Firing | None) -> None:
    """The run's events' end of an agent firing whose body returned, as its
    end was settled (`_atomic_firing.happened`): ``ended``, or ``stopped``
    where the stop at once's look came first and cut it."""
    events = actor.__dict__.pop("_wf_firing_events", None)
    if events is not None:
        events.end((said.outcome if said is not None else None) or "ended")


# ── Internal (dataflow) actors ───────────────────────────────────────────


def _step_internal(actor: RuntimeActor, out_dir: Path, plan: FifoPlan, verbose: bool) -> bool:
    """Try to fire one action on an internal (dataflow) actor.

    Iterates fireable actions in definition order by default, with optional
    task-level schedule / priority metadata narrowing or reordering the
    candidate set before guards are evaluated.
    """
    task_started = time.perf_counter()
    meta: TaskMeta = actor.meta
    actions = _ordered_internal_actions(actor)

    if not actions:
        return False

    for adef in actions:
        fired, _result = _try_fire_action(actor, adef, out_dir, plan, verbose)
        if fired:
            actor.fire_count += 1
            duration_ms = int((time.perf_counter() - task_started) * 1000)
            say(
                f"[wfpy][task] {actor.name} finished: duration={duration_ms}ms",
                flush=True,
            )
            return True

    return False


# ── Internal action execution (moved to _action_runtime.py) ────────────


# ── Control nodes ─────────────────────────────────────────────────────────


def _start_scope(plan: FifoPlan, scope_id: str) -> list[str]:
    """A branch or a body about to run: the scopes that run with it.

    Itself alone. An `if_` or a `loop` in it is one of its actors, and opens
    its own branch or body when it fires: a scope opened from above it runs
    with nobody asked, both branches of an `if_` for every item. Each of them
    starts afresh, as the body does: a value written in the source
    (`if_(FLAG)`, `loop([1, 2])`) is read each time the body runs.
    """
    for actor in plan.actors:
        if actor.scope_id == scope_id and actor.kind.startswith("control-"):
            actor._control_condition_used = False  # type: ignore[attr-defined]
            actor._control_iter_used = False  # type: ignore[attr-defined]
    return [scope_id]


def _execute_scope_until_quiescence(
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str],
) -> bool:
    """Run a restricted scheduler loop over active_scopes once to quiescence."""
    fired_any = False
    stop: _stop_runtime.StopRequest | None = plan.options.get("_wf_stop")
    while True:
        fired_this_round = False
        for actor in plan.actors:
            # A body runs on the scheduler's thread: a Ctrl-C stops it
            # between two of its firings.
            if _stop_runtime.in_force(stop):
                raise KeyboardInterrupt
            fired = _step_actor(actor, plan, out_dir, verbose, active_scopes)
            if fired:
                fired_this_round = True
                fired_any = True
        if not fired_this_round:
            break
    return fired_any


def _truth(actor: RuntimeActor, plan: FifoPlan, condition: Any) -> bool:
    """Whether *condition* is true, its own error said of the `if_`."""
    try:
        return bool(condition)
    except Exception as exc:
        _note_failed_firing(exc, plan, actor)
        raise


def _step_control_if(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None,
) -> bool:
    if actor.control is None:
        return False

    # Initialize control node I/O queues on first visit
    if not actor._control_initialized:
        record = actor.control
        # cond input: any incoming queue already wired via connect()
        # out output: existing outgoing queues already wired
        actor._control_initialized = True

    # Determine if we can fire (need a condition token or static condition)
    cond_value: Any | None = None
    cond_queues = actor.in_queues.get("cond", [])
    if cond_queues and cond_queues[0].size() >= 1:
        # Any token is a condition, None too, which is false. It is taken
        # once it is read: a value with no truth of its own (an array) stops
        # the run with the token on its queue.
        cond_value = cond_queues[0].peek()[0]
        cond_truthy = _truth(actor, plan, cond_value)
        cond_queues[0].dequeue()
    else:
        used = getattr(actor, "_control_condition_used", False)
        if actor.control.condition is None or used:
            return False
        cond_value = actor.control.condition
        if actor.out_queues.get("out"):
            said = _tokens.port_said(plan, actor.name, "out")
            cond_value = _tokens.sealed(cond_value, said)
        cond_truthy = _truth(actor, plan, cond_value)
        actor._control_condition_used = True  # type: ignore[attr-defined]

    record = actor.control
    if cond_truthy:
        branch_scope = record.scopes.get("then")
    else:
        branch_scope = record.scopes.get("else")

    if branch_scope is None:
        return False

    # Execute branch subgraph to quiescence (root remains active)
    actor.pending = {
        "scopes": _start_scope(plan, branch_scope),
        "emit": cond_value,
    }
    return _finish_control(actor, plan, out_dir, verbose, active_scopes)


def _finish_control(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None,
) -> bool:
    """Run a control firing's branch or body to quiescence, and complete it.

    Also how a resumed run finishes one a failure interrupted: ``pending``
    holds the scopes it was running and, for an if, the token it passes on.
    """
    pending = actor.pending
    assert pending is not None
    base_scopes = active_scopes or {"scope:root"}
    actor._control_running = True
    try:
        _execute_scope_until_quiescence(
            plan,
            out_dir,
            verbose,
            base_scopes | set(pending["scopes"]),
        )
    finally:
        actor._control_running = False

    if actor.kind == "control-if":
        # Emit a token on out to signal completion (pass through cond)
        _tokens.hand_on(plan, actor.out_queues.get("out", []), pending["emit"])

    actor.pending = None
    actor.fire_count += 1
    return True


def _step_control_loop(
    actor: RuntimeActor,
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str] | None,
) -> bool:
    if actor.control is None:
        return False

    record = actor.control

    # Initialize iterator once we have an iterable token (or static iterable)
    if not actor._control_initialized:
        iter_queues = actor.in_queues.get("iter", [])
        sent = iter_queues[0] if iter_queues and iter_queues[0].size() >= 1 else None
        iterable_value: Any | None = None
        if sent is not None:
            # A copy, since going through a value may change it (an iterator).
            iterable_value = _tokens.sealed(
                sent.peek()[0], _tokens.port_said(plan, actor.name, "iter")
            )
        elif record.iterable is None or getattr(actor, "_control_iter_used", False):
            return False
        else:
            iterable_value = record.iterable
        try:
            actor._loop_iter = iter(iterable_value)  # type: ignore[attr-defined]
        except TypeError as exc:
            # Nothing to go through: the run stops, the token on its queue.
            if sent is None:
                refused = ControlRefused(not_a_list_message(iterable_value, record.source))
            else:
                sender = record.fed_by
                said = sent_no_list_message(iterable_value, sender, actor.name, record.fed_at)
                # A class of the person's may be given an `__iter__`; no
                # change of theirs makes a number a list.
                never = type(iterable_value).__module__ == "builtins"
                refused = ControlRefused(
                    said,
                    f"what {sender} sent to the loop {actor.name} is no list, and it is still "
                    "on the loop's queue, so the run would stop there again"
                    if never
                    else None,
                    (tuple(plan.overlay_path_prefix), sent.id, sent.size()) if never else None,
                )
            _note_failed_firing(refused, plan, actor)
            raise refused from exc
        if sent is not None:
            sent.dequeue()
        else:
            actor._control_iter_used = True  # type: ignore[attr-defined]
        # The iterator itself cannot be saved; what it iterates and how far it
        # got can, and rebuild it.
        actor._loop_source = iterable_value  # type: ignore[attr-defined]
        actor._loop_index = 0  # type: ignore[attr-defined]
        actor._control_initialized = True

    loop_iter = getattr(actor, "_loop_iter", None)
    if loop_iter is None:
        return False

    try:
        item = next(loop_iter)
    except StopIteration:
        # Loop finished; emit completion token
        _tokens.send(plan, actor, "out", None)
        actor._control_initialized = False
        for attr in ("_loop_iter", "_loop_source", "_loop_index"):
            if hasattr(actor, attr):
                delattr(actor, attr)
        actor.fire_count += 1
        return True
    actor._loop_index = getattr(actor, "_loop_index", 0) + 1  # type: ignore[attr-defined]

    # Enqueue item to loop.item port
    _tokens.send(plan, actor, "item", item)

    # Execute loop body subgraph to quiescence (root remains active)
    body_scope = record.scopes.get("body")
    if body_scope:
        actor.pending = {"scopes": _start_scope(plan, body_scope)}
        return _finish_control(actor, plan, out_dir, verbose, active_scopes)

    actor.fire_count += 1
    return True


# ── Validators (moved to _validation_runtime.py) ──────────────────────


# ── External (tool/subprocess) actors (moved to _step_external_runtime.py) ──


# ── Agent (LLM) actors (moved to _invoke_runtime.py) ────────────────────


def _has_empty_file_outputs(
    materialized: dict[str, Any],
    output_ports: dict[str, Any],
    min_size: int = 100,
) -> bool:
    """Check if any File output is empty or too small to be valid code."""
    for port_name, file_path in materialized.items():
        if port_name not in output_ports:
            continue
        pd = output_ports[port_name]
        if not _is_resource_type(pd.port_type):
            continue
        if file_path and isinstance(file_path, str) and os.path.exists(file_path):
            if os.path.getsize(file_path) < min_size:
                return True
    return False


def _step_agent(
    actor: RuntimeActor,
    out_dir: Path,
    plan: FifoPlan,
    verbose: bool,
) -> bool:
    """Fire an agent actor if inputs are available."""
    agent_step_started = time.perf_counter()
    meta: TaskMeta = actor.meta
    agent_spec = meta.agent_spec
    if agent_spec is None:
        return False

    debug_out_dir = Path(str(plan.options.get("agent_debug_dir") or out_dir))

    policy = _actor_context_policy(actor)
    context_view = _build_context_view(plan, actor, policy)

    # Check input availability and dequeue
    has_inputs, input_values = _dequeue_agent_inputs(actor, meta.input_ports)

    if not has_inputs:
        # Check fireable_without_input budget
        remaining_budget = actor.agent_fire_budget
        if remaining_budget is None:
            remaining_budget = _agent_fire_budget(meta)
            actor.agent_fire_budget = remaining_budget
        if remaining_budget <= 0:
            return False
        actor.agent_fire_budget = remaining_budget - 1

    # Build structured JSON payload (matching TS runtime)
    file_inputs, resource_inputs, inputs_payload = _build_input_collections(
        input_values, meta.input_ports
    )

    cli_transport = _normalize_agent_transport(agent_spec)
    cli_staged_dir = _resolve_cli_staged_dir(cli_transport, actor.name, out_dir)

    if cli_staged_dir is not None:
        _stage_cli_inputs(file_inputs, resource_inputs, cli_staged_dir, meta.input_ports)

    payload: dict[str, Any] = {
        "instance": actor.name,
        "parameters": {pname: getattr(actor.instance, pname, None) for pname in meta.parameters},
        "inputs": inputs_payload,
        "contextView": context_view,
        "contextVersion": plan.context_version,
        "contextPolicy": policy,
        "outputPorts": [
            {"name": pd.name or attr, "type": str(pd.port_type)}
            for attr, pd in meta.output_ports.items()
        ],
    }
    if file_inputs:
        payload["fileInputs"] = file_inputs
    if resource_inputs:
        payload["resourceInputs"] = resource_inputs

    payload_text = json.dumps(payload, default=str)

    # ── Print agent start info (always, matching TS runtime) ─────────
    if plan.event_stream is not None:
        # The firing's start in the run's events; `_agent_firing` publishes its end.
        actor.__dict__["_wf_firing_events"] = _agent_firing_events.begin(
            plan.event_stream,
            "/".join([*plan.overlay_path_prefix, actor.name]),
            actor.fire_count,
            actor.__dict__.get("_wf_firing"),
        )
    output_names = ", ".join(meta.output_ports)
    # The provider is the HTTP transport's; the usage summary at the end of
    # the firing reads it for a cost that an OpenRouter reply did not carry.
    provider, _ = _resolve_provider_model(agent_spec)
    runs_through = _agent_cli_runtime._agent_start_summary(agent_spec, plan.options)
    say(
        f"[wfpy][agent] {actor.name} ({meta.name}) start: "
        f"{runs_through}, "
        f"timeout={agent_spec.timeout_ms}ms, outputs=[{output_names}]"
    )
    for port_name_fi, fi_meta in file_inputs.items():
        size_str = _format_bytes(fi_meta["sizeBytes"])
        trunc = " (truncated for payload)" if fi_meta.get("truncated") else ""
        if fi_meta.get("binary"):
            trunc = f" ({fi_meta['mediaType']}, binary: given by path, not read)"
            if cli_transport == "http-media":
                # The transport reads the file and sends it to the server.
                trunc = f" ({fi_meta['mediaType']}, binary: read and sent to the server)"
            elif cli_transport in GENERATION_TRANSPORTS:
                # The model of this machine reads the file it is given.
                trunc = f" ({fi_meta['mediaType']})"
        say(f"[wfpy][agent] {actor.name}.{port_name_fi}: {size_str}{trunc}")

    # Resolve prior history for stateful agents
    prior_history = actor.chat_history if agent_spec.stateful else None
    # The messages before this firing, held so that `--agent-debug` writes
    # only the ones it adds (held, not their ids: a message trimmed away and
    # freed would give its id to a new one).
    history_before_firing = list(actor.chat_history)
    transport_mode = _normalize_agent_transport(agent_spec)
    is_opencode_cli = transport_mode in {"opencode-cli", "opencode-acp"}
    # A generation model converses with nobody: no tools, no repair prompt.
    is_generation = transport_mode in GENERATION_TRANSPORTS
    opencode_session_id = ""
    if is_opencode_cli and agent_spec.stateful:
        opencode_session_id = str(actor.agent_cli_session_ids.get("opencode") or "").strip()
    # An OpenCode CLI session holds the conversation. An ACP session does only
    # when the agent can load it: the history goes along, and `_invoke_agent`
    # sends it only to a new session.
    prior_history_for_request = prior_history
    if transport_mode == "opencode-cli" and opencode_session_id:
        prior_history_for_request = None

    if is_generation:
        # A model takes no instructions: its prompt is the template filled
        # from the text inputs, or the text inputs alone when there is no
        # template (`invoke_generation`). No skill, no profile, no hooks.
        effective_prompt = generation_template(agent_spec)
        skill_debug_meta: dict[str, Any] = {}
    else:
        effective_prompt, skill_debug_meta = _build_effective_agent_prompt(agent_spec, plan)
    claude_profile = (
        skill_debug_meta.get("claudeAgentProfile")
        if isinstance(skill_debug_meta.get("claudeAgentProfile"), dict)
        else None
    )
    max_tool_rounds = _effective_max_tool_rounds(agent_spec, claude_profile)

    skill_name = str(agent_spec.skill or "").strip()
    skill_meta = (
        skill_debug_meta.get("skillMeta")
        if isinstance(skill_debug_meta.get("skillMeta"), dict)
        else {}
    )
    pre_hook_result: dict[str, Any] | None = None
    post_hook_result: dict[str, Any] | None = None
    hook_timeout_ms = int(plan.options.get("skill_hook_timeout_ms", 30_000))
    # Both hooks run from the folder whose `SKILL.md` declared them, which
    # the firing has just read: a folder the agent's turn makes, or a
    # parallel worker's, where the name resolves first is another skill.
    # Reading the skill either names its folder or fails, so None here means
    # there is no skill to take a hook from.
    hook_skill_dir = (
        Path(skill_debug_meta["skillFolder"]) if skill_debug_meta.get("skillFolder") else None
    )
    _mcp_available_servers: list[str] = []
    _mcp_discovered_tool_names: list[str] = []
    effective_prompt_with_runtime = effective_prompt

    if (
        agent_spec.use_skill
        and agent_spec.use_skill_hooks
        and skill_name
        and hook_skill_dir is not None
        and isinstance(skill_meta, dict)
    ):
        pre_hook = _skill_hook_name(skill_meta, "pre")
        if pre_hook:
            pre_hook_result = _run_skill_hook(
                skill_name=skill_name,
                hook_name=pre_hook,
                phase="pre",
                actor_name=actor.name,
                payload=payload,
                response_text=None,
                plan=plan,
                timeout_ms=hook_timeout_ms,
                skill_dir=hook_skill_dir,
            )
            if pre_hook_result.get("ran") and (
                pre_hook_result.get("error") or int(pre_hook_result.get("exitCode", 0)) != 0
            ):
                raise RuntimeError(
                    f"Skill pre-hook failed for '{skill_name}:{pre_hook}': "
                    f"{pre_hook_result.get('error') or pre_hook_result.get('stderr') or 'non-zero exit'}"
                )

    # Invoke LLM
    if _agent_debug_enabled(plan.options):
        _write_agent_debug_artifact(
            debug_out_dir,
            actor.name,
            f"request__{actor.fire_count}",
            {
                "payload": payload_text,
                "agentSpec": {
                    "transport": agent_spec.transport,
                    "cliToolsMode": (
                        None
                        if is_generation
                        else _normalize_cli_tools_mode(agent_spec, plan.options)
                    ),
                    "cliToolsModeConfigured": agent_spec.cli_tools_mode,
                    "model": agent_spec.model,
                    "prompt": agent_spec.prompt,
                    "effectivePrompt": effective_prompt,
                    "effectivePromptWithRuntime": effective_prompt_with_runtime,
                    "endpoint": agent_spec.endpoint,
                    "provider": agent_spec.provider,
                    "claudeAgent": agent_spec.claude_agent,
                    "useClaudeAgent": agent_spec.use_claude_agent,
                    "skill": agent_spec.skill,
                    "usePrompt": agent_spec.use_prompt,
                    "useSkill": agent_spec.use_skill,
                    "useSkillHooks": agent_spec.use_skill_hooks,
                    "maxToolRounds": max_tool_rounds,
                    "skillDebug": {
                        **skill_debug_meta,
                        "preHook": pre_hook_result,
                    },
                },
            },
        )

    # Load agent tool registry (if configured)
    _registry_path = None if is_generation else plan.options.get("agent_tool_registry")
    _agent_registry: LoadedAgentToolRegistry | None = None
    if _registry_path:
        try:
            _agent_registry = _load_agent_tool_registry(_registry_path)
            if verbose:
                logger.info(
                    "Loaded agent tool registry: %s (%d tools, %d servers)",
                    _registry_path,
                    len(_agent_registry.tools),
                    len(_agent_registry.servers),
                )
        except Exception as e:
            logger.warning("Failed to load agent tool registry '%s': %s", _registry_path, e)

    # Merge per-agent inline MCP server configs into the registry
    if agent_spec.mcp_server_configs:
        if _agent_registry is None:
            _agent_registry = _default_agent_tool_registry()
        for _inline_cfg in agent_spec.mcp_server_configs:
            _agent_registry.servers[_inline_cfg.name] = AgentToolServerSpec(
                transport=_inline_cfg.transport,
                command=_inline_cfg.command,
                args=_inline_cfg.args,
                env=_inline_cfg.env,
                url=_inline_cfg.url,
            )
            if verbose:
                logger.info(
                    "Registered inline MCP server '%s' (transport=%s, url=%s)",
                    _inline_cfg.name,
                    _inline_cfg.transport,
                    _inline_cfg.url or "(none)",
                )

    # Auto-discover tools from stdio/http/streamable-http MCP servers
    if _agent_registry:
        try:
            import asyncio as _asyncio

            from wfpy._mcp_client import list_mcp_tools as _list_mcp_tools

            for _srv_name, _srv_spec in _agent_registry.servers.items():
                if _srv_spec.transport not in ("stdio", "http", "streamable-http"):
                    continue
                try:
                    _discovered = _asyncio.run(
                        _list_mcp_tools(
                            server_name=_srv_name,
                            transport=_srv_spec.transport,
                            command=_srv_spec.command,
                            args=_srv_spec.args,
                            env=_srv_spec.env or None,
                            url=_srv_spec.url,
                        )
                    )
                    _new_count = 0
                    for _dt in _discovered:
                        _tool_id = f"{_srv_name}.{_dt.name}"
                        _mcp_discovered_tool_names.append(_tool_id)
                        if _tool_id not in _agent_registry.tools:
                            _agent_registry.tools[_tool_id] = AgentToolSpec(
                                kind="mcp",
                                name=_tool_id,
                                description=_dt.description,
                                parameters=_dt.input_schema,
                                server=_srv_name,
                                tool=_dt.name,
                            )
                            _new_count += 1
                    if _discovered:
                        _mcp_available_servers.append(_srv_name)
                    if verbose and _new_count:
                        logger.info(
                            "Discovered %d tools from MCP server '%s'", _new_count, _srv_name
                        )
                except Exception as _disc_err:
                    if verbose:
                        logger.warning(
                            "Tool discovery failed for server '%s': %s", _srv_name, _disc_err
                        )
        except ImportError:
            pass  # mcp package not installed — skip discovery

    # Store in options for tool dispatch in _invoke_agent
    plan.options["_agent_tool_registry"] = _agent_registry
    _mcp_filter = agent_spec.mcp_servers

    # wfpy injects no built-in runtime instruction rules: what an agent must do
    # beyond the generic output contract is a per-workflow concern, expressed in
    # the agent's own prompt.
    effective_prompt_for_invoke = effective_prompt
    invoke_runtime_instruction_rules: list[str] = []

    total_reply_time_ms = 0

    # ── Per-agent options: let agent_spec.cli_tools_mode override global CLI setting ──
    agent_options = dict(plan.options)
    # A generation agent runs no tools, and reads no tools mode: neither its
    # own (refused when the class is made, unless it is the default) nor the
    # run's `--agent-cli-tools-mode`, which is the conversing agents'.
    if not is_generation:
        if str(agent_spec.cli_tools_mode or "").strip().lower() in ("native", "wfpy-none", "none", "disabled", "off", "on", "enabled"):
            agent_options["agent_cli_tools_mode"] = agent_spec.cli_tools_mode
        agent_cli_tools_mode = _normalize_cli_tools_mode(agent_spec, agent_options)
        if agent_cli_tools_mode == "native" and not agent_options.get(
            "agent_cli_opencode_native_args"
        ):
            agent_options["agent_cli_opencode_native_args"] = "--dangerously-skip-permissions"

    # Inject workflow @config env so agent subprocesses (bash/bisheng/validation scripts)
    # inherit CANN_HOME, LD_LIBRARY_PATH, etc.
    if plan.env:
        agent_options.setdefault("_wf_env", {})
        agent_options["_wf_env"] = {**agent_options["_wf_env"], **plan.env}

    # Live event sink: when a run event stream is active, agents publish their message
    # deltas / tool calls to it (tagged with this instance) for read-only observers (IDE).
    # Its start and its end are the firing's own, published once each
    # (`_agent_firing_events`), whatever the transport publishes.
    firing_events = actor.__dict__.get("_wf_firing_events")
    if firing_events is not None:
        agent_options["_wf_event_publish"] = firing_events.publish

    # Human-in-the-loop: when this agent may pause to ask the user, inject the
    # actor-scoped elicitation closure (mirrors _wf_event_publish above). It is
    # invoked by the builtin ``ask_user`` tool inside _invoke_agent.
    if getattr(agent_spec, "ask_user", False):
        from wfpy._elicitation_runtime import build_elicit_closure

        agent_options["_wf_elicit"] = build_elicit_closure(
            plan.options,
            agent_name=actor.name,
            model=agent_spec.model or "",
            run_id=str(plan.options.get("_wf_run_id") or ""),
            event_publish=agent_options.get("_wf_event_publish"),
        )

    if is_generation:
        # What the seeds are derived from (the instance's path, which two
        # instances of one nested workflow do not share; the firing; the
        # attempt), and where the files go.
        agent_options["_wf_instance_path"] = _journal_runtime.actor_path(plan, actor)
        agent_options["_wf_fire_count"] = actor.fire_count
        agent_options["_wf_attempt"] = 0
        agent_options["_wf_out_dir"] = str(_agent_files_dir(plan, out_dir))
        agent_options["_wf_input_ports"] = meta.input_ports

    def _maybe_record_opencode_session_id(debug_meta: dict[str, Any]) -> None:
        nonlocal opencode_session_id
        if not is_opencode_cli:
            return
        session_value = str(debug_meta.get("opencodeSessionID") or "").strip()
        if not session_value:
            return
        opencode_session_id = session_value
        if agent_spec.stateful:
            actor.agent_cli_session_ids["opencode"] = session_value

    # The last call's reply, when it was cut, stopped or empty: said by the
    # call's own line, and in an error the reply leads to.
    last_reply_end: dict[str, Any] | None = None

    def _invoke_agent_with_timing(*args: Any, **kwargs: Any) -> tuple[str, list[ChatMessage], Exception | None, dict[str, Any]]:
        nonlocal last_reply_end
        started = time.perf_counter()
        response_text_local, firing_messages_local, agent_error_local, debug_meta_local = _invoke_agent(
            *args, **kwargs
        )
        debug_meta_local["replyTimeMs"] = int((time.perf_counter() - started) * 1000)
        last_reply_end = None
        if agent_error_local is None:
            last_reply_end = _invoke_runtime.reply_end_of_firing(
                transport_mode, response_text_local, debug_meta_local
            )
            if last_reply_end is not None:
                debug_meta_local["replyEnd"] = last_reply_end
                hint = _invoke_runtime.reply_end_hint(last_reply_end, transport_mode)
                say(
                    f"[wfpy][agent] {actor.name} ({meta.name}) warning: "
                    f"{_invoke_runtime.describe_reply_end(last_reply_end)}{hint}",
                    flush=True,
                )
        return response_text_local, firing_messages_local, agent_error_local, debug_meta_local

    def _reply_end_note() -> str:
        """What an error says of the reply that led to it, if anything."""
        if last_reply_end is None:
            return ""
        return f" ({_invoke_runtime.describe_reply_end(last_reply_end)})"

    # ── Collect validators for ACP mode ──────────────────────────────────
    _lsp_configs = _get_effective_lsp_configs(agent_spec)
    _has_validators = bool(_lsp_configs) or bool(agent_spec.output_validators)
    _max_val_attempts = _max_validator_attempts(agent_spec) if _has_validators else 0
    
    # The files a validator's {input_<port>} stands for
    _agent_input_paths = _agent_val_runtime.input_paths_by_word(file_inputs, meta.input_ports)
    
    # For ACP mode, pass validators to the agent so it can validate itself
    _acp_validators = None
    if is_opencode_cli and _has_validators and agent_spec.output_validators:
        _acp_validators = agent_spec.output_validators
    
    response_text, firing_messages, agent_error, response_debug_meta = _invoke_agent_with_timing(
        agent_spec,
        payload_text,
        verbose,
        effective_prompt=effective_prompt_for_invoke,
        max_tool_rounds=max_tool_rounds,
        plan_options=agent_options,
        prior_history=prior_history_for_request if prior_history_for_request else None,
        cli_session_id=opencode_session_id if opencode_session_id else None,
        work_dir=plan.work_dir,
        output_ports=meta.output_ports,
        runtime_instruction_extra_rules=invoke_runtime_instruction_rules,
        tool_registry=_agent_registry,
        mcp_server_filter=_mcp_filter,
        validators=_acp_validators,
        max_validation_attempts=_max_val_attempts,
        agent_input_paths=_agent_input_paths,
    )
    _maybe_record_opencode_session_id(response_debug_meta)
    total_reply_time_ms += int(response_debug_meta.get("replyTimeMs", 0) or 0)
    response_debug_meta["replyTimeMs"] = total_reply_time_ms
    _attach_agent_response_meta(firing_messages, response_debug_meta, actor)
    if is_generation and agent_error is None:
        _note_generated(actor, response_debug_meta.get("outputs"))
    if _agent_debug_enabled(plan.options):
        _write_agent_debug_artifact(
            debug_out_dir,
            actor.name,
            f"response_raw__{actor.fire_count}",
            {"response": response_text, **response_debug_meta},
        )

    # Print usage/cost summary
    _print_agent_usage_summary(response_debug_meta, actor.name, provider)

    if agent_error is not None:
        if _agent_debug_enabled(plan.options):
            _write_agent_debug_artifact(
                debug_out_dir,
                actor.name,
                f"error__{actor.fire_count}",
                {"error": str(agent_error), **(response_debug_meta or {})},
            )
        # Always print the error with context so failures are diagnosable
        _err_usage = (
            response_debug_meta.get("usage") if isinstance(response_debug_meta, dict) else None
        )
        _err_nr = _err_usage.get("num_requests", 0) if isinstance(_err_usage, dict) else 0
        if not isinstance(_err_usage, dict) and isinstance(response_debug_meta, dict):
            # A generation agent on an image server counts its own requests.
            _err_nr = response_debug_meta.get("requests", 0)
        ended, said_error = _settled(actor, agent_error, plan)
        if ended == _stop_runtime.STOPPED:
            # The person asked for the stop: the firing it cancelled, or the
            # stop at once cut, did not fail.
            say(
                f"[wfpy][agent] {actor.name} stopped on fire #{actor.fire_count} "
                "by the run's stop (Ctrl-C)"
                + (f": {agent_error}" if said_error is not None else "")
            )
        else:
            say(
                f"[wfpy][agent] {actor.name} FAILED on fire #{actor.fire_count} "
                f"after {_err_nr} API request(s): {agent_error}"
            )
        raise agent_error

    say(
        f"[wfpy][agent] {actor.name} finished: reply_time={response_debug_meta.get('replyTimeMs', 0)}ms"
    )

    normalized_response_text = _normalize_agent_response_text(response_text, meta.output_ports)
    if normalized_response_text is not None and normalized_response_text != response_text:
        response_text = normalized_response_text
        response_debug_meta["responseNormalized"] = True

    # A model's firing has no messages, and a generation agent's context
    # budget is not read: there is no history to keep or to bound.
    if not is_generation:
        _record_agent_chat_history(
            actor,
            agent_spec,
            firing_messages,
            verbose=verbose,
        )

    # Parse structured outputs (with repair re-prompts)
    mock_values = response_debug_meta.pop(MOCK_VALUES, None)
    parse_error: Exception | None = None
    parsed_outputs: dict[str, Any] = {}
    # Every port, whatever reads it: a firing of an agent fills each one.
    required_output_ports = set(meta.output_ports)
    for _repair_attempt in range(AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS + 1):
        try:
            if is_generation:
                parsed_outputs = dict(parse_generation_reply(response_text, meta.output_ports))
            elif mock_values is not None:
                parsed_outputs = _agent_io_runtime._outputs_of_values(
                    mock_values, meta.output_ports, required_ports=required_output_ports
                )
            else:
                parsed_outputs = _parse_agent_outputs(
                    response_text,
                    meta.output_ports,
                    required_ports=required_output_ports,
                )
            parse_error = None
            break
        except (ValueError, json.JSONDecodeError) as exc:
            parse_error = exc
            # A generation transport builds its reply itself: one that does not
            # parse is its fault, and the fallback would write it into a .png.
            if is_generation:
                break
            # A mock says the same again: a value of another type, or for a
            # port it has not, fails at once.
            if transport_mode == MOCK_TRANSPORT and isinstance(
                exc, (ReplyNotOfPort, ReplyNamesOther)
            ):
                break
            # Fallback: only plain-text single-file outputs bypass parse repair.
            if _single_output_plain_text_fallback_allowed(meta.output_ports, exc):
                single_port = next(iter(meta.output_ports))
                parsed_outputs = {single_port: response_text}
                parse_error = None
                break
            # Re-prompt the LLM to fix its output format
            if _repair_attempt < AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS:
                repair_prompt = _build_agent_repair_prompt(response_text, meta.output_ports, exc)
                say(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output parse failed"
                    f"{_reply_end_note()}, "
                    f"re-prompting (attempt {_repair_attempt + 1}/{AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS})"
                )
                if _agent_debug_enabled(plan.options):
                    _write_agent_debug_artifact(
                        debug_out_dir,
                        actor.name,
                        f"validation_error__{actor.fire_count}",
                        {"error": str(exc), "response": response_text},
                    )
                repair_options = dict(agent_options)
                repair_tool_rounds = min(max_tool_rounds, AGENT_MAX_REPAIR_TOOL_ROUNDS)
                repair_prior_history: list[ChatMessage] | None = firing_messages
                repair_effective = effective_prompt_for_invoke
                if is_opencode_cli and opencode_session_id:
                    repair_prior_history = None
                    repair_effective = AGENT_REPAIR_EFFECTIVE_PROMPT
                response_text, repair_msgs, repair_error, repair_debug_meta = _invoke_agent_with_timing(
                    agent_spec,
                    repair_prompt,
                    verbose,
                    effective_prompt=repair_effective,
                    max_tool_rounds=repair_tool_rounds,
                    plan_options=repair_options,
                    prior_history=repair_prior_history if repair_prior_history else None,
                    cli_session_id=opencode_session_id if opencode_session_id else None,
                    work_dir=plan.work_dir,
                    output_ports=meta.output_ports,
                    runtime_instruction_extra_rules=invoke_runtime_instruction_rules,
                    tool_registry=_agent_registry,
                    mcp_server_filter=_mcp_filter,
                )
                _maybe_record_opencode_session_id(repair_debug_meta)
                total_reply_time_ms += int(repair_debug_meta.get("replyTimeMs", 0) or 0)
                response_debug_meta["replyTimeMs"] = total_reply_time_ms
                _attach_agent_response_meta(repair_msgs, repair_debug_meta, actor)
                if isinstance(repair_debug_meta, dict) and repair_debug_meta.get("thinking"):
                    response_debug_meta["thinking"] = repair_debug_meta.get("thinking")
                # Merge repair usage into main usage summary
                _repair_usage = (
                    repair_debug_meta.get("usage") if isinstance(repair_debug_meta, dict) else None
                )
                if isinstance(_repair_usage, dict):
                    _main_usage = response_debug_meta.setdefault(
                        "usage",
                        {
                            "prompt_tokens": 0,
                            "completion_tokens": 0,
                            "total_tokens": 0,
                            "num_requests": 0,
                        },
                    )
                    for _k in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "num_requests",
                    ):
                        _main_usage[_k] = _main_usage.get(_k, 0) + _repair_usage.get(_k, 0)
                    if "total_cost_usd" in _repair_usage:
                        _main_usage["total_cost_usd"] = (
                            _main_usage.get("total_cost_usd", 0.0) + _repair_usage["total_cost_usd"]
                        )
                if repair_error is not None:
                    if _agent_debug_enabled(plan.options):
                        _write_agent_debug_artifact(
                            debug_out_dir,
                            actor.name,
                            f"error__{actor.fire_count}",
                            {"error": str(repair_error)},
                        )
                    raise repair_error
                firing_messages.extend(repair_msgs)
                _record_agent_chat_history(
                    actor,
                    agent_spec,
                    repair_msgs,
                    verbose=verbose,
                )
    if isinstance(parse_error, ReplyNotOfPort):
        raise _reply_refused(
            actor, agent_spec, plan, parse_error, _reply_end_note(), transport_mode
        ) from None
    if isinstance(parse_error, ReplyLacksPorts):
        raise reply_lacks(
            node_name(actor, plan),
            parse_error.ports,
            _reply_end_note(),
            AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS,
            meta.cls,
        ) from None
    if isinstance(parse_error, ReplyNamesOther):
        raise reply_names_other(
            node_name(actor, plan),
            parse_error.key,
            list(meta.output_ports),
            _reply_end_note(),
            0 if transport_mode == MOCK_TRANSPORT else AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS,
            meta.cls,
        ) from None
    if parse_error is not None:
        if last_reply_end is not None and parse_error.args and isinstance(parse_error.args[0], str):
            # The same error, of the same type, saying that the reply was
            # cut, stopped or empty.
            parse_error.args = (f"{parse_error.args[0]}{_reply_end_note()}", *parse_error.args[1:])
        raise parse_error

    context_patch = _extract_agent_context_patch(response_text)
    if context_patch is not None:
        try:
            _apply_context_patch(plan, actor, policy, context_patch, source="agent")
        except Exception as exc:
            raise RuntimeError(f"Invalid contextPatch from agent '{actor.name}': {exc}") from exc

    # Route parsed outputs to queues.
    # Write File-typed outputs to the persistent run output dir so
    # viewer paths survive temp-workdir cleanup.
    _agent_out_dir = _agent_files_dir(plan, out_dir)

    # ── Materialize File-typed outputs to disk ───────────────────────
    _multi_output_agent = len(meta.output_ports) > 1
    materialized = _materialize_agent_file_outputs(
        meta.output_ports,
        parsed_outputs,
        response_text,
        actor.name,
        actor.fire_count,
        _agent_out_dir,
        response_debug_meta,
        agent_spec,
        is_multi_output=_multi_output_agent,
    )

    # ── Empty output detection & reprompting (ACP mode only) ──────────────
    if is_opencode_cli and opencode_session_id:
        for _empty_attempt in range(MAX_EMPTY_OUTPUT_REPROMPTS):
            # A port the reply gave an empty text is the empty file it meant:
            # only a file that came out short is asked for again.
            written = {
                port: path
                for port, path in materialized.items()
                if not (_multi_output_agent and parsed_outputs.get(port) == "")
            }
            if not _has_empty_file_outputs(written, meta.output_ports):
                break
            
            logger.warning(
                "[wfpy][agent] %s: empty output detected (attempt %d/%d), reprompting",
                actor.name, _empty_attempt + 1, MAX_EMPTY_OUTPUT_REPROMPTS,
            )
            
            # Log debug artifact
            if _agent_debug_enabled(plan.options):
                _write_agent_debug_artifact(
                    debug_out_dir,
                    actor.name,
                    f"empty_output_repair__{actor.fire_count}__{_empty_attempt}",
                    {"attempt": _empty_attempt, "materialized": {k: v for k, v in materialized.items()}},
                )
            
            # Reprompt in same session
            repair_options = dict(agent_options)
            repair_tool_rounds = min(max_tool_rounds, AGENT_MAX_REPAIR_TOOL_ROUNDS)
            response_text, repair_msgs, repair_error, repair_debug_meta = _invoke_agent_with_timing(
                agent_spec,
                EMPTY_OUTPUT_REPROMPT_MSG,
                verbose,
                effective_prompt=AGENT_REPAIR_EFFECTIVE_PROMPT,
                max_tool_rounds=repair_tool_rounds,
                plan_options=repair_options,
                prior_history=None,
                cli_session_id=opencode_session_id,
                work_dir=plan.work_dir,
                output_ports=meta.output_ports,
                runtime_instruction_extra_rules=invoke_runtime_instruction_rules,
                tool_registry=_agent_registry,
                mcp_server_filter=_mcp_filter,
            )
            
            # Merge usage/timing
            _maybe_record_opencode_session_id(repair_debug_meta)
            total_reply_time_ms += int(repair_debug_meta.get("replyTimeMs", 0) or 0)
            response_debug_meta["replyTimeMs"] = total_reply_time_ms
            _attach_agent_response_meta(repair_msgs, repair_debug_meta, actor)
            if repair_error is not None:
                raise repair_error
            firing_messages.extend(repair_msgs)
            _record_agent_chat_history(
                actor,
                agent_spec,
                repair_msgs,
                verbose=verbose,
            )
            
            # Re-parse and re-materialize
            try:
                parsed_outputs = _parse_agent_outputs(
                    response_text,
                    meta.output_ports,
                    required_ports=required_output_ports,
                )
            except (ValueError, json.JSONDecodeError) as exc:
                if _single_output_plain_text_fallback_allowed(meta.output_ports, exc):
                    single_port = next(iter(meta.output_ports))
                    parsed_outputs = {single_port: response_text}
                else:
                    continue
            
            materialized = _materialize_agent_file_outputs(
                meta.output_ports,
                parsed_outputs,
                response_text,
                actor.name,
                actor.fire_count,
                _agent_out_dir,
                response_debug_meta,
                agent_spec,
                is_multi_output=_multi_output_agent,
                preserve_existing=True,
                existing_materialized=materialized,
            )

    # ── Output validation re-prompt loop (LSP first-class + legacy validators) ──
    # For ACP mode, the agent has already been instructed to validate itself.
    # We implement a safety net: framework validates after agent returns,
    # and sends messages if validation fails.
    if _has_validators:
        for _val_attempt in range(_max_val_attempts):
            val_errors: list[dict[str, Any]] = []
            # First-class LSP validation
            if _lsp_configs:
                val_errors.extend(
                    _run_lsp_validation(
                        _lsp_configs,
                        materialized,
                        meta.output_ports,
                        actor.name,
                        verbose,
                    )
                )
            # Legacy output_validators (cmd + lsp kind)
            if agent_spec.output_validators:
                val_errors.extend(
                    _run_agent_output_validators(
                        agent_spec.output_validators,
                        materialized,
                        meta.output_ports,
                        actor.name,
                        verbose,
                        plan,
                        agent_input_paths=_agent_input_paths,
                    )
                )
            if not val_errors:
                break  # all clean
            if _val_attempt + 1 >= _max_val_attempts:
                error_summary = "\n".join(
                    f"  [{e['port']}] {str(e.get('stderr') or e.get('cmd') or 'validator reported failure')[:500]}"
                    for e in val_errors
                )
                logger.warning(
                    "[wfpy][agent] %s: output validation exhausted after %d attempt(s), "
                    "delivering best-effort output%s. Errors:\n%s",
                    actor.name,
                    _val_attempt + 1,
                    _reply_end_note(),
                    error_summary,
                )
                break
            
            if is_generation:
                # Nothing to tell a model: the same payload, the next attempt,
                # hence the next seed, and the new file validated in turn.
                say(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output validation failed, "
                    f"generating again with a new seed (attempt {_val_attempt + 2} of "
                    f"{_max_val_attempts})"
                )
                if _agent_debug_enabled(plan.options):
                    _write_agent_debug_artifact(
                        debug_out_dir,
                        actor.name,
                        f"validation_retry__{actor.fire_count}__{_val_attempt}",
                        {"errors": val_errors, "response": response_text},
                    )
                retry_options = {**agent_options, "_wf_attempt": _val_attempt + 1}
                response_text, _, retry_error, retry_debug_meta = _invoke_agent_with_timing(
                    agent_spec,
                    payload_text,
                    verbose,
                    effective_prompt=effective_prompt_for_invoke,
                    plan_options=retry_options,
                    work_dir=plan.work_dir,
                    output_ports=meta.output_ports,
                )
                total_reply_time_ms += int(retry_debug_meta.get("replyTimeMs", 0) or 0)
                response_debug_meta.update(retry_debug_meta)
                response_debug_meta["replyTimeMs"] = total_reply_time_ms
                if retry_error is not None:
                    raise retry_error
                parsed_outputs = dict(parse_generation_reply(response_text, meta.output_ports))
                materialized = _materialize_agent_file_outputs(
                    meta.output_ports,
                    parsed_outputs,
                    response_text,
                    actor.name,
                    actor.fire_count,
                    _agent_out_dir,
                    response_debug_meta,
                    agent_spec,
                    is_multi_output=_multi_output_agent,
                )
            # For ACP mode, send a message to the agent to fix (safety net)
            elif is_opencode_cli and opencode_session_id:
                error_summary = "\n".join(
                    f"  [{e['port']}] {str(e.get('stderr') or e.get('cmd') or 'validator reported failure')[:500]}"
                    for e in val_errors
                )
                repair_prompt = (
                    f"Validation failed with errors:\n{error_summary}\n\n"
                    f"Please fix the output and re-validate. "
                    f"This is attempt {_val_attempt + 1} of {_max_val_attempts}."
                )
                say(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output validation failed "
                    f"(safety net){_reply_end_note()}, sending fix message "
                    f"(attempt {_val_attempt + 1})"
                )
                if _agent_debug_enabled(plan.options):
                    _write_agent_debug_artifact(
                        debug_out_dir,
                        actor.name,
                        f"validation_repair__{actor.fire_count}__{_val_attempt}",
                        {"errors": val_errors, "response": response_text},
                    )
                repair_options = dict(agent_options)
                repair_tool_rounds = min(max_tool_rounds, AGENT_MAX_REPAIR_TOOL_ROUNDS)
                response_text, repair_msgs, repair_error, repair_debug_meta = _invoke_agent_with_timing(
                    agent_spec,
                    repair_prompt,
                    verbose,
                    effective_prompt=AGENT_REPAIR_EFFECTIVE_PROMPT,
                    max_tool_rounds=repair_tool_rounds,
                    plan_options=repair_options,
                    prior_history=None,  # Same session
                    cli_session_id=opencode_session_id,
                    work_dir=plan.work_dir,
                    output_ports=meta.output_ports,
                    runtime_instruction_extra_rules=invoke_runtime_instruction_rules,
                    tool_registry=_agent_registry,
                    mcp_server_filter=_mcp_filter,
                )
                _maybe_record_opencode_session_id(repair_debug_meta)
                total_reply_time_ms += int(repair_debug_meta.get("replyTimeMs", 0) or 0)
                response_debug_meta["replyTimeMs"] = total_reply_time_ms
                _attach_agent_response_meta(repair_msgs, repair_debug_meta, actor)
                if repair_error is not None:
                    raise repair_error
                firing_messages.extend(repair_msgs)
                _record_agent_chat_history(
                    actor,
                    agent_spec,
                    repair_msgs,
                    verbose=verbose,
                )
                # Re-parse and re-materialize
                try:
                    parsed_outputs = _parse_agent_outputs(
                        response_text,
                        meta.output_ports,
                        required_ports=required_output_ports,
                    )
                except (ValueError, json.JSONDecodeError) as exc:
                    if _single_output_plain_text_fallback_allowed(meta.output_ports, exc):
                        single_port = next(iter(meta.output_ports))
                        parsed_outputs = {single_port: response_text}
                    else:
                        continue  # let loop retry
                materialized = _materialize_agent_file_outputs(
                    meta.output_ports,
                    parsed_outputs,
                    response_text,
                    actor.name,
                    actor.fire_count,
                    _agent_out_dir,
                    response_debug_meta,
                    agent_spec,
                    is_multi_output=_multi_output_agent,
                    preserve_existing=True,
                    existing_materialized=materialized,
                )
            else:
                # Non-ACP mode: traditional repair loop
                repair_prompt = _build_validation_repair_prompt(
                    response_text,
                    val_errors,
                    meta.output_ports,
                )
                say(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output validation failed"
                    f"{_reply_end_note()}, re-prompting (attempt {_val_attempt + 1})"
                )
                if _agent_debug_enabled(plan.options):
                    _write_agent_debug_artifact(
                        debug_out_dir,
                        actor.name,
                        f"validation_repair__{actor.fire_count}__{_val_attempt}",
                        {"errors": val_errors, "response": response_text},
                    )
                repair_options = dict(agent_options)
                repair_tool_rounds = min(max_tool_rounds, AGENT_MAX_REPAIR_TOOL_ROUNDS)
                repair_prior_history = firing_messages
                repair_effective = effective_prompt_for_invoke
                response_text, repair_msgs, repair_error, repair_debug_meta = _invoke_agent_with_timing(
                    agent_spec,
                    repair_prompt,
                    verbose,
                    effective_prompt=repair_effective,
                    max_tool_rounds=repair_tool_rounds,
                    plan_options=repair_options,
                    prior_history=repair_prior_history if repair_prior_history else None,
                    cli_session_id=opencode_session_id if opencode_session_id else None,
                    work_dir=plan.work_dir,
                    output_ports=meta.output_ports,
                    runtime_instruction_extra_rules=invoke_runtime_instruction_rules,
                    tool_registry=_agent_registry,
                    mcp_server_filter=_mcp_filter,
                )
                _maybe_record_opencode_session_id(repair_debug_meta)
                total_reply_time_ms += int(repair_debug_meta.get("replyTimeMs", 0) or 0)
                response_debug_meta["replyTimeMs"] = total_reply_time_ms
                _attach_agent_response_meta(repair_msgs, repair_debug_meta, actor)
                if repair_error is not None:
                    raise repair_error
                firing_messages.extend(repair_msgs)
                _record_agent_chat_history(
                    actor,
                    agent_spec,
                    repair_msgs,
                    verbose=verbose,
                )
                # Re-parse and re-materialize
                try:
                    parsed_outputs = _parse_agent_outputs(
                        response_text,
                        meta.output_ports,
                        required_ports=required_output_ports,
                    )
                except (ValueError, json.JSONDecodeError) as exc:
                    if _single_output_plain_text_fallback_allowed(meta.output_ports, exc):
                        single_port = next(iter(meta.output_ports))
                        parsed_outputs = {single_port: response_text}
                    else:
                        continue  # let loop retry
                materialized = _materialize_agent_file_outputs(
                    meta.output_ports,
                    parsed_outputs,
                    response_text,
                    actor.name,
                    actor.fire_count,
                    _agent_out_dir,
                    response_debug_meta,
                    agent_spec,
                    is_multi_output=_multi_output_agent,
                    preserve_existing=True,
                    existing_materialized=materialized,
                )

    # What the reply left out the firing does not send: whatever the
    # transport, a firing fills every port or fails (the reply's parse asks
    # it of a conversing agent and a mock, a generation's of its files).
    unfilled = [port for port in meta.output_ports if port not in materialized]
    if unfilled:
        raise reply_lacks(node_name(actor, plan), unfilled, _reply_end_note(), 0, meta.cls)

    if (
        agent_spec.use_skill
        and agent_spec.use_skill_hooks
        and skill_name
        and hook_skill_dir is not None
        and isinstance(skill_meta, dict)
    ):
        post_hook = _skill_hook_name(skill_meta, "post")
        if post_hook:
            _configured_mcp_servers = sorted(
                {
                    str(getattr(item, "name", "")).strip()
                    for item in (agent_spec.mcp_server_configs or [])
                    if str(getattr(item, "name", "")).strip()
                }
                | {
                    str(name).strip()
                    for name in (agent_spec.mcp_servers or [])
                    if isinstance(name, str) and str(name).strip()
                }
            )
            post_hook_result = _run_skill_hook(
                skill_name=skill_name,
                hook_name=post_hook,
                phase="post",
                actor_name=actor.name,
                payload={
                    **payload,
                    "runtime": {
                        "mcp": {
                            "configuredServers": _configured_mcp_servers,
                            "availableServers": sorted(set(_mcp_available_servers)),
                            "discoveredToolNames": sorted(set(_mcp_discovered_tool_names)),
                            "observedToolNames": _observed_mcp_tool_names(
                                response_debug_meta,
                                agent_spec,
                            ),
                        }
                    },
                },
                response_text=response_text,
                plan=plan,
                timeout_ms=hook_timeout_ms,
                skill_dir=hook_skill_dir,
            )
            if post_hook_result.get("ran") and (
                post_hook_result.get("error") or int(post_hook_result.get("exitCode", 0)) != 0
            ):
                raise RuntimeError(
                    f"Skill post-hook failed for '{skill_name}:{post_hook}': "
                    f"{post_hook_result.get('error') or post_hook_result.get('stderr') or 'non-zero exit'}"
                )

    # ── Post-validation: validate File outputs after agent invocation ─
    # Before they are routed: an output that fails under `enforce` raises
    # here, and one already in a queue would stay there. A worker downstream
    # could take it, and the checkpoint of the failed run would hold it beside
    # the inputs given back, so a resume would deliver it with the new one.
    if plan.validator_registry:
        for port_name, pd in meta.output_ports.items():
            if _is_resource_type(pd.port_type):
                # All File outputs are now materialized into _agent_out_dir
                out_file = output_file(
                    _agent_out_dir, actor.name, port_name, actor.fire_count, pd.ext or ".txt"
                )
                file_path = str(out_file)
                if not out_file.exists():
                    continue
                run_port_validators(
                    plan.validator_registry,
                    actor,
                    port_name,
                    pd,
                    file_path,
                    "output",
                    out_dir=out_dir,
                    verbose=verbose,
                )

    # ── Route materialized outputs to queues ─────────────────────────
    # One token on each port, a None too (a null the port's type takes).
    for port_name in meta.output_ports:
        _tokens.send(plan, actor, port_name, materialized[port_name])

    # ── Agent debug: write request/response artifacts ─────────────────
    if _agent_debug_enabled(plan.options):
        _write_agent_debug_artifact(
            debug_out_dir,
            actor.name,
            f"request__{actor.fire_count}",
            {
                "payload": payload_text,
                "agentSpec": {
                    "transport": agent_spec.transport,
                    "cliToolsMode": (
                        None
                        if is_generation
                        else _normalize_cli_tools_mode(agent_spec, plan.options)
                    ),
                    "cliToolsModeConfigured": agent_spec.cli_tools_mode,
                    "model": agent_spec.model,
                    "prompt": agent_spec.prompt,
                    "effectivePrompt": effective_prompt,
                    "effectivePromptWithRuntime": effective_prompt_with_runtime,
                    "endpoint": agent_spec.endpoint,
                    "provider": agent_spec.provider,
                    "claudeAgent": agent_spec.claude_agent,
                    "useClaudeAgent": agent_spec.use_claude_agent,
                    "skill": agent_spec.skill,
                    "usePrompt": agent_spec.use_prompt,
                    "useSkill": agent_spec.use_skill,
                    "useSkillHooks": agent_spec.use_skill_hooks,
                    "maxToolRounds": max_tool_rounds,
                    "skillDebug": {
                        **skill_debug_meta,
                        "preHook": pre_hook_result,
                        "postHook": post_hook_result,
                    },
                },
            },
        )
        _write_agent_debug_artifact(
            debug_out_dir,
            actor.name,
            f"response__{actor.fire_count}",
            {
                "response": response_text,
                **response_debug_meta,
                "parsedOutputs": {k: str(v)[:500] for k, v in parsed_outputs.items()},
            },
        )
        # What this firing added to the conversation, not all of it: a file
        # of the whole conversation at each firing grew the folder with the
        # square of the firings. Read in order, the files give the conversation.
        earlier = {id(message) for message in history_before_firing}
        added = [message for message in actor.chat_history if id(message) not in earlier]
        if agent_spec.stateful and added:
            _write_agent_debug_artifact(
                debug_out_dir,
                actor.name,
                f"chat_history__{actor.fire_count}",
                added,
            )

    agent_step_duration_ms = int((time.perf_counter() - agent_step_started) * 1000)
    say(
        f"[wfpy][agent] {actor.name} step finished: total_duration={agent_step_duration_ms}ms",
        flush=True,
    )

    actor.fire_count += 1
    return True


def _reply_refused(
    actor: "RuntimeActor",
    agent_spec: AgentSpec,
    plan: FifoPlan,
    exc: ReplyNotOfPort,
    note: str,
    transport: str,
) -> NodeRuleBroken:
    """The run's error for a reply whose value a port does not take."""
    where = f"{node_name(actor, plan)}.{exc.port}"
    if transport == MOCK_TRANSPORT:
        names = [name_in(word, actor.meta.output_ports) for word in agent_spec.mock_outputs or {}]
        given_there = exc.port in names
        return mock_refused(where, exc.port, exc.form, exc.value, given_there, actor.meta.cls)
    value = exc.value
    if isinstance(value, str):
        # The model's text: no secret of the agent's environment is shown.
        wf_env = plan.options.get("_wf_env")
        given = wf_env if isinstance(wf_env, dict) else {}
        secrets = secret_values({**_run_folder.environ(), **given}, given)
        value = AgentText(secrets).masked(value)
    asked = AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS
    return reply_refused(where, exc.form, value, note, asked, actor.meta.cls)


def _agent_files_dir(plan: FifoPlan, out_dir: Path) -> Path:
    """Where an agent's File outputs are written: the run's output folder,
    so that a viewer's paths outlive the work folder."""
    run_out = plan.options.get("agent_debug_dir")
    if not run_out:
        return out_dir
    files = Path(run_out) / "work"
    files.mkdir(parents=True, exist_ok=True)
    return files


# ── Workflow (nested) actors ─────────────────────────────────────────────


def _step_workflow(
    actor: RuntimeActor,
    parent_plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
) -> bool:
    """Fire a nested workflow actor by running its sub-plan."""
    recorded = getattr(actor.instance, "_wfpy_workflow_instance", None)
    if recorded is not None:
        return _step_workflow_instance(actor, parent_plan, recorded)

    sub_plan = actor.sub_plan
    if sub_plan is None:
        return False

    # A workflow with no inputs is a closed program: its one firing runs it to
    # quiescence, and another would find nothing left to do yet count as
    # progress, so the run around it would never end.
    if not actor.in_queues and actor.fire_count > 0 and actor.pending is None:
        return False

    # Its outputs are copied beside its siblings', by the firings that put
    # them on its parent's queues: name them for this instance and firing,
    # as a tool's outputs are, counted from this firing on.
    sub_plan.output_name_prefix = f"{actor.name}__"
    sub_plan.output_name_suffix = f"__{actor.fire_count}"
    sub_plan.streamed_out_dir = str(out_dir)
    sub_plan._streamed_output_counts = {}

    # Resuming a firing a failure interrupted: its tokens are already in the
    # sub-plan, which carries on from where it stopped.
    if actor.pending is None:
        if not _sub_plan_can_be_fed(actor):
            return False
        if actor.in_queues:
            # One token of each input port, moved into the child's queues
            # by a firing of its own: taken and put whole, or not at all
            # (`_composite_part`), as any firing's are.
            with _composite_part(actor, parent_plan, _child_inputs(sub_plan)) as feed:
                _feed_sub_plan(actor, sub_plan)
            if feed.cut:
                actor.__dict__["_wf_cut"] = True
                return True
        actor.pending = {"subPlan": True}

    return _run_sub_plan(actor, sub_plan, parent_plan, out_dir, verbose)


def _child_inputs(sub_plan: FifoPlan) -> list[Queue]:
    return [q for queues in sub_plan.wf_input_queues.values() for q in queues]


class _Part:
    """How a part of a composite firing ended: ``cut`` by the stop at once's look."""

    cut = False


@contextlib.contextmanager
def _composite_part(actor: RuntimeActor, plan: FifoPlan, holds: list[Queue]) -> Iterator[_Part]:
    """The part of a nested workflow's firing that moves tokens across its
    boundary (its feed; a workflow instance's outputs), as a firing of the
    run: registered with the stop (`StopRequest.firing_started`), its
    tokens taken and put whole or not at all (`_atomic_firing`, holding
    *holds*), so that a stop at once's look finds the tokens on the queue
    they came from, on the queues they go to, or said taken by the part it
    cut (its record entry's ``taken``), never on none and unsaid."""
    part = _Part()
    stop: _stop_runtime.StopRequest | None = plan.options.get("_wf_stop")
    running = (
        stop.firing_started([*plan.overlay_path_prefix, actor.name], actor, actor.fire_count)
        if stop is not None
        else None
    )
    said = stop.firing(running) if stop is not None else None
    try:
        with _atomic_firing(
            None, said, lambda exc: _how_it_ended(exc, plan, actor), holds=holds
        ) as firing:
            yield part
            firing.happened()
    except BaseException as exc:
        # The run's error names the nested workflow whose part failed.
        _note_failed_firing(exc, plan, actor)
        if stop is not None:
            settled = said.outcome if said is not None else None
            stop.firing_ended(running, settled or _how_it_ended(exc, plan, actor), exc)
        raise
    part.cut = said is not None and said.cut
    if stop is not None:
        stop.firing_ended(running)


def _sub_plan_can_be_fed(actor: RuntimeActor) -> bool:
    """Whether each input port of the nested workflow has a token."""
    for port_name in actor.in_queues:
        queues = actor.in_queues[port_name]
        if not queues or queues[0].size() < 1:
            return False
    return True


def _feed_sub_plan(actor: RuntimeActor, sub_plan: FifoPlan) -> None:
    """Move one token per input port into the sub-plan (each has one)."""
    for port_name in actor.in_queues:
        q = actor.in_queues[port_name][0]
        token = q.dequeue()
        locator = ""
        if isinstance(token, (File, Resource)):
            locator = str(token.path or "").strip()
        elif isinstance(token, str):
            locator = token.strip()
        if locator and os.path.exists(locator):
            try:
                sub_plan.wf_input_resource_paths.add(str(Path(locator).resolve()))
            except OSError:
                sub_plan.wf_input_resource_paths.add(locator)
        _tokens.hand_on(sub_plan, sub_plan.wf_input_queues.get(port_name, []), token)


def _nested_options(parent_options: dict[str, Any]) -> dict[str, Any]:
    """The run's options as the agents of a nested workflow see them.

    Every option but ``agent_debug_dir``. That one names the run's output
    directory, where a top-level agent writes its files under its own instance
    name; two instances of one workflow hold agents of the same name, so a
    nested agent keeps writing below its own workflow's work directory.

    ``agent_debug`` is handed down when it is on. Off is what ``run()`` passes
    when nobody asked, and it would hide ``WF_AGENT_DEBUG`` from a nested
    agent, which has always honoured it.

    A copy, not the parent's dict: an agent step stores its tool registry in
    the options of the plan it runs in, and agents of different plans fire in
    parallel. What must be one for the whole run (the elicit socket's handler)
    is put in the options before the first copy, by ``run()``.
    """
    options = dict(parent_options)
    options.pop("agent_debug_dir", None)
    if not options.get("agent_debug"):
        options.pop("agent_debug", None)
    return options


def _nested_validator_registry(
    actor: RuntimeActor, parent_plan: FifoPlan
) -> LoadedValidatorRegistry | None:
    """The validators the ports of a nested workflow are checked with.

    The run's registry is found from the top workflow's file. A nested
    workflow defined elsewhere names, on its ports, the validators registered
    beside its own file (its ``wf-validators.json``): the ones it is checked
    with when it runs on its own. It gets both, its own over the run's. The
    mode and the MCP bridge stay the run's.
    """
    registry = parent_plan.validator_registry
    if registry is None or not isinstance(actor.meta, WorkflowDef):
        return registry
    definition = actor.meta.builder_fn if actor.meta.builder_fn is not None else actor.meta.cls
    try:
        own_file = inspect.getsourcefile(definition) if definition is not None else None
    except TypeError:
        own_file = None
    if not own_file:
        return registry
    own = load_validator_registry(own_file, parent_plan.options)
    if own.source is None or own.source == registry.source:
        return registry
    return dataclasses.replace(registry, specs={**registry.specs, **own.specs})


def _run_sub_plan(
    actor: RuntimeActor,
    sub_plan: FifoPlan,
    parent_plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
) -> bool:
    # Sub-workflow workDir: parent_workDir/{instName}__wf/
    sub_work_dir: Path | None = None
    if parent_plan.work_dir:
        sub_work_dir = Path(parent_plan.work_dir) / f"{actor.name}__wf"
        sub_work_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(sub_work_dir, 0o700)
        except OSError:
            pass

    # Propagate source_path
    if parent_plan.source_path and not sub_plan.source_path:
        sub_plan.source_path = parent_plan.source_path

    # `run()` sets the options on the top plan once every sub-plan is built,
    # so a nested workflow receives them here, each time it fires.
    sub_plan.options = _nested_options(parent_plan.options)
    # The validator registry is built from those options (`validate`) and the
    # source path, on the top plan as well. A sub-plan without one skips every
    # validator its ports declare, in silence.
    sub_plan.validator_registry = _nested_validator_registry(actor, parent_plan)

    sub_plan.overlay_writer = parent_plan.overlay_writer
    sub_plan.journal = parent_plan.journal
    sub_plan.overlay_path_prefix = [*parent_plan.overlay_path_prefix, actor.name]
    sub_plan.agent_context_writer = parent_plan.agent_context_writer
    # Its agents' firings are said in the run's events, by their path.
    sub_plan.event_stream = parent_plan.event_stream
    sub_plan.context_store = parent_plan.context_store
    sub_plan.context_journal = parent_plan.context_journal
    sub_plan.context_version = parent_plan.context_version
    sub_plan.context_commit_seq = parent_plan.context_commit_seq
    sub_plan._context_lock = parent_plan._context_lock
    sub_plan.context_config = parent_plan.context_config
    sub_plan.context_live_writer = parent_plan.context_live_writer

    # Its outputs are on its parent's queues already: each producer's firing
    # put them there (`_Outlet`).
    execute_plan(
        sub_plan,
        max_workers=parent_plan.max_workers,
        out_dir=out_dir,
        work_dir=sub_work_dir,
        verbose=verbose,
        report_leftovers=False,
    )

    actor.pending = None
    actor.fire_count += 1
    return True


def _step_workflow_instance(
    actor: RuntimeActor,
    parent_plan: FifoPlan,
    recorded: Any,
) -> bool:
    """Fire a workflow instance: a source of the outputs its run recorded,
    once, put on the parent's queues by a firing of its own, whole or not
    at all (`_composite_part`), as a live nested workflow's producers put
    theirs."""
    if actor.fire_count > 0:
        return False
    holds = [q for queues in actor.out_queues.values() for q in queues]
    queued: list[tuple[Queue, Any]] = []
    with _composite_part(actor, parent_plan, holds) as part:
        for port_name, tokens in recorded.outputs.items():
            for token in tokens:
                for parent_q in actor.out_queues.get(port_name, []):
                    parent_q.enqueue(token)
                    queued.append((parent_q, token))
    if part.cut:
        actor.__dict__["_wf_cut"] = True
        return True
    # Counted before any is recorded for the overlay: a record that fails
    # leaves the firing done whole, not to be done again.
    actor.fire_count += 1
    for parent_q, token in queued:
        _record_edge_token(parent_plan, parent_q, token)
    return True


# ── Viewer (sink) actors ─────────────────────────────────────────────────


def _step_viewer(actor: RuntimeActor, plan: FifoPlan, verbose: bool) -> bool:
    """Consume tokens from viewer inputs (sink — no output).

    A firing takes every token that waits, port by port, in the order the
    ports are connected. The order is read from the graph and the queues
    alone, so a resume from a checkpoint, whose queues hold what the stopped
    run's held, takes them alike. Which tokens had come by a firing is the
    run's own (the producers of its ports fire in parallel): the journal says
    each firing's queues, in the order taken, with how many of each, and a
    replay takes those."""
    fired = False
    for port_name in actor.in_queues:
        q = actor.in_queues[port_name][0]
        while q.size() > 0:
            token = q.dequeue()
            if verbose:
                logger.info("Viewer %s consumed: %s", actor.name, token)
            fired = True
    if fired:
        actor.fire_count += 1
    return fired


# ═══════════════════════════════════════════════════════════════════════════
# High-level run() API
# ═══════════════════════════════════════════════════════════════════════════


def _given_outputs(plan: FifoPlan) -> dict[str, list[Any]]:
    """The outputs a run that did not finish had given: the tokens on its
    output queues, each port that holds one, as the files stand (a stop at
    once's, what its look found: a firing it cut queues nothing). A `File`
    is its path in the run's `work/`, not copied out as a finished run's
    are. The trace's ``leftovers`` leave these queues out: their tokens are
    the run's outputs, said in the record."""
    given: dict[str, list[Any]] = {}
    for port_name, queues in plan.wf_output_queues.items():
        values = [value for queue in queues for value in queue.peek(queue.size())]
        if values:
            given[port_name] = values
    return given


def _drop_unstarted_run(run_out_dir: Path, journal: Any, wdir: Path | None = None) -> None:
    """Remove what ``run()`` made for a run it then refused: its journal,
    still empty, its work folder and its folder, each only if empty (a
    ``--work-dir`` of the caller's is left)."""
    if journal is not None:
        journal.close()
        path = run_out_dir / _journal_runtime.JOURNAL
        with contextlib.suppress(OSError):
            if path.stat().st_size == 0:
                path.unlink()
    for folder in (wdir if wdir == run_out_dir / "work" else None, run_out_dir):
        if folder is not None:
            with contextlib.suppress(OSError):
                folder.rmdir()


def _run_folder_of(source: Path) -> Path:
    run_dir = source.expanduser().resolve()
    return run_dir.parent if run_dir.is_file() else run_dir


def _journal_of(
    plan: FifoPlan, workflow_name: str, run_dir: Path
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """*run_dir*'s journal, checked to be a run of this workflow and graph."""
    header, entries = _journal_runtime.load_journal(run_dir)
    if header.get("workflowName") != workflow_name:
        raise ValueError(
            f"{run_dir} is a run of {header.get('workflowName')!r}, not {workflow_name!r}"
        )
    if header.get("graph") != _checkpoint_runtime.graph_fingerprint(plan):
        raise ValueError(
            _checkpoint_runtime.graph_changed(
                run_dir, header.get("wfpyVersion"), header.get("graphScheme")
            )
        )
    if plan.journal is None:
        raise ValueError("a resume from a run's journal needs the queue trace (queue_trace=True)")
    return header, entries


def _say_what_was_left_out(plan: FifoPlan, run_dir: Path, replays: bool) -> None:
    """One line where the run in *run_dir* that this one carries on from had
    firings that sent less than their action sends (`_journal_runtime
    .left_out`): each is kept as it ended, and what waits for the value gets
    none."""
    replayed = plan.journal.to_replay if replays and plan.journal is not None else None
    found = _journal_runtime.left_out(plan, run_dir, replayed)
    if not found:
        return

    def said(of: tuple[tuple[str, str], int]) -> str:
        (node, port), times = of
        where = f"on its port {quoted(port)}" if port else "on a port it sends on"
        return f"{node} sent nothing {where} at {times} firing{'' if times == 1 else 's'}"

    say(
        f"wfpy: {listed(found.items(), show=said)} of the run this one carries on from, and what "
        "waits for those values gets none. A run refuses that now: mend the node, and run that "
        "run again from its start (--at-step=0) to have them.",
        file=sys.stderr,
        flush=True,
    )


def _replay_from_step(plan: FifoPlan, workflow_name: str, source: Path, step: int) -> Any:
    """Load the firings *source*'s run had completed by *step* for replay: a
    run again at that step (`_journal_runtime.entries_at_step`).

    Returns the inputs that run started from: this one starts from them too.
    """
    run_dir = _run_folder_of(source)
    if step < 0:
        raise ValueError(f"at_step must be 0 or more, not {step}")
    header, entries = _journal_of(plan, workflow_name, run_dir)
    if "inputs" not in header:
        reason = header.get("inputsNotSaved") or (
            f"it was itself resumed from {header.get('resumedFrom')!r}; resume at a step "
            "of that run instead"
            if header.get("resumedFrom")
            else "its inputs were not recorded"
        )
        raise ValueError(f"{run_dir} cannot be resumed at a step: {reason}")
    assert plan.journal is not None
    plan.journal.load_replay(_journal_runtime.entries_at_step(run_dir, step, entries))
    return _checkpoint_runtime.decode(header["inputs"]) or None


def _continued_from_journal(source: Path) -> bool:
    """Whether ``resume_from=`` *source*, with no step, continues its run
    from its journal rather than from its checkpoint: a run folder with no
    checkpoint a resume takes, whose journal can be continued, and whose
    record, if it has one, is not of a run that finished."""
    run_dir = source.expanduser().resolve()
    if not run_dir.is_dir() or _journal_runtime.resume_by(run_dir, None) != "journal":
        return False
    try:
        record = json.loads((run_dir / "run.wf-run.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return True  # no record whole: killed, or a stop at once gave it up
    return not isinstance(record, dict) or "error" in record


def _journal_in_its_place(plan: FifoPlan, path: Path, checkpoint: dict[str, Any]) -> bool:
    """Whether the run of the checkpoint at *path* is continued from the
    journal beside it: an earlier wfpy made it, which ran a construct inside
    another otherwise (`_checkpoint_runtime.runs_constructs_otherwise`)."""
    return (
        checkpoint["resumable"] is True
        and checkpoint["graph"] == _checkpoint_runtime.graph_fingerprint(plan)
        and _checkpoint_runtime.runs_constructs_otherwise(plan, checkpoint)
        and _journal_runtime.continues(path.parent)
    )


def _continue_from_journal(
    plan: FifoPlan, workflow_name: str, run_dir: Path
) -> tuple[Any, tuple[Path, dict[str, Any]] | None]:
    """Load *run_dir*'s journal to continue its run (`_journal_runtime
    .continuation`): every firing whose line is whole replayed as done.
    Returns the inputs this run starts from, the run's own; or, for a run
    that was itself resumed from a checkpoint, none, and that checkpoint,
    restored into *plan* first."""
    header, entries = _journal_of(plan, workflow_name, run_dir)
    started_from = None
    if "inputs" in header:
        inputs = _checkpoint_runtime.decode(header["inputs"]) or None
    else:
        checkpoint_path, checkpoint = _checkpoint_runtime.load_checkpoint(
            header["resumedFromCheckpoint"]
        )
        _checkpoint_runtime.restore_checkpoint(plan, workflow_name, checkpoint_path, checkpoint)
        inputs, started_from = None, (checkpoint_path, checkpoint)
    assert plan.journal is not None
    plan.journal.load_replay(_journal_runtime.continuation(run_dir, entries))
    return inputs, started_from


@_models_needed.gives_back_the_check
def run(
    target: Any,
    inputs: dict[str, Any] | None = None,
    *,
    max_workers: int | None = None,
    out_dir: str | Path | None = None,
    run_id: str | None = None,
    work_dir: str | Path | None = None,
    keep_work_dir: bool = False,
    verbose: bool = False,
    source_path: str | None = None,
    agent_tool_auth: str | None = None,
    agent_tool_policy: str | None = None,
    agent_tool_registry: str | None = None,
    agent_tool_timeout_ms: int = 30_000,
    agent_stream: bool = False,
    resume_chat_from: str | None = None,
    validate: str | None = None,
    queue_trace: bool = True,
    keep_intermediates: bool = False,
    agent_debug: bool = False,
    agent_cli_tools_mode: str | None = None,
    agent_cli_opencode_command: str | None = None,
    agent_cli_acp_command: str | None = None,
    agent_cli_acp_permissions: str | None = None,
    acp_connector: str | None = None,
    acp_stuck_timeout_ms: int | None = None,
    acp_stuck_retries: int | None = None,
    elicit_socket: str | None = None,
    agent_cli_opencode_args: str | None = None,
    agent_cli_opencode_agent: str | None = None,
    agent_cli_opencode_native_args: str | None = None,
    agent_cli_claude_command: str | None = None,
    agent_cli_claude_args: str | None = None,
    agent_cli_claude_agent: str | None = None,
    agent_cli_claude_native_args: str | None = None,
    agent_cli_codex_command: str | None = None,
    agent_cli_codex_args: str | None = None,
    agent_cli_codex_subcommand: str | None = None,
    agent_cli_codex_native_args: str | None = None,
    skill_hook_auth: str | None = None,
    skill_hook_policy: str | None = None,
    context_mode: str | None = None,
    context_budget: int | None = None,
    context_summarize: str | bool | None = None,
    resume_context_from: str | None = None,
    resume_from: str | None = None,
    at_step: int | None = None,
    context_seed: dict[str, Any] | None = None,
    elicitation_handler: Any = None,
    interactive: bool | None = None,
    elicit_timeout_ms: int = 600_000,
    elicit_default: str | None = None,
    elicit_require: bool = False,
    allow_model_download: bool = False,
    allow_missing_models: bool = False,
) -> dict[str, Any]:
    """Run a @workflow-decorated function or class.

    Args:
        target: A @workflow-decorated function or class.
        inputs: Dict of workflow-level input port name → value.
        out_dir: Base output directory (default ``./wf-out``).
        run_id: Override auto-generated run ID.
        work_dir: Explicit temp working directory (not cleaned up).
        keep_work_dir: If True, keep auto-created temp dir after run.
        verbose: If True, log per-step details.
        source_path: Path to the workflow source file (for CWD resolution).
        agent_tool_auth: Agent tool authorization mode (deny-all/allow-all/policy).
        agent_tool_policy: Path to agent tool policy JSON file.
        agent_tool_registry: Path to agent-tools.json file for MCP tool discovery.
        agent_tool_timeout_ms: Timeout for agent tool execution (ms).
        agent_stream: Enable streaming for agent calls.
        resume_chat_from: Path to a prior run record to restore chat histories.
        validate: Validation mode: off, warn, or enforce (default: enforce).
        queue_trace: If True (default), write run.wf-queues.json after execution.
        keep_intermediates: If True, copy workDir to runOutDir/work/ before cleanup.
        agent_debug: If True, write request/response/chat-history to agent-debug/.
        agent_cli_tools_mode: CLI tools mode for non-http transports: wfpy-none or native.
        agent_cli_opencode_command: Override executable/command for OpenCode backend.
        agent_cli_acp_command: The ACP agent's command line (opencode-acp transport).
        agent_cli_acp_permissions: allow (default) or reject an ACP agent's permission
            requests when no user answers them.
        acp_connector: The ACP connector an agent on the acp transport spawns when it
            names none (default opencode).
        acp_stuck_timeout_ms: How long an ACP agent may stream nothing before the
            stuck detector counts the window as silent (default 300000). Overrides
            the connector's own ``stuck_timeout_ms``. With ``acp_stuck_retries`` it
            has to outlast the longest silent tool call the agent makes — a
            compile or a device run that streams nothing looks stuck.
        acp_stuck_retries: How many silent windows in a row before the turn is
            cancelled with a TimeoutError (default 5). Overrides the connector's
            ``stuck_retries``.
        elicit_socket: A Unix socket on which the agents' questions are answered.
        agent_cli_opencode_args: Extra arguments appended to OpenCode backend command.
        agent_cli_opencode_agent: OpenCode agent profile passed via ``--agent``.
        agent_cli_opencode_native_args: Extra native-tool arguments for OpenCode when cli_tools_mode=native.
        agent_cli_claude_command: Override executable/command for Claude backend.
        agent_cli_claude_args: Extra arguments appended to Claude backend command.
        agent_cli_claude_agent: Claude agent profile passed via ``--agent``.
        agent_cli_claude_native_args: Extra native-tool arguments for Claude when cli_tools_mode=native.
        agent_cli_codex_command: Override executable/command for Codex backend.
        agent_cli_codex_args: Extra arguments appended to Codex backend command.
        agent_cli_codex_subcommand: Codex subcommand inserted before prompt (default: exec, the
            non-interactive command, unless the command or its args name it; "" for none).
        agent_cli_codex_native_args: Extra native-tool arguments for Codex when cli_tools_mode=native.
        skill_hook_auth: Skill hook authorization mode (deny-all/allow-all/policy).
        skill_hook_policy: Path to skill hook policy JSON file.
        context_mode: Shared context mode: off, scoped, or full.
        context_budget: Approximate context budget for view packing.
        context_summarize: Shared context summarization mode (on/off or bool).
        resume_context_from: Path to prior run.wf-context.json for shared context restore.
        resume_from: A run that failed or was stopped (its directory, or its
            ``run.wf-checkpoint.json``), continued: the plan is built from the
            current source, and every firing that ended is kept, from the
            run's checkpoint, or, for a run folder with none (a stop at
            once), from its journal (`_continue_from_journal`); takes no
            *inputs*.
        at_step: With *resume_from*: run that run again from this step of its
            queue trace (the step the IDE's stepper shows), rather than
            continue it. The run starts again from that run's inputs; the
            firings the trace's steps up to it hold are replayed from its
            journal, and every other runs. 0 is the start.
        context_seed: Optional initial context seed object.
        allow_model_download: Let this run download a generation agent's model
            that is not in its host's cache (``wfpy run
            --allow-model-download``). Without it, or ``download = true`` in
            the model's table, such a firing fails and says how to allow it.
        allow_missing_models: Start the run even where a generation agent's
            model or LoRA is not in its host's cache and the run may not
            download it (``wfpy run --allow-missing-models``). Without it
            such a run is refused before it starts (``ModelsMissing``, wfpy's
            message to the person), with the command that fetches each; with
            it, a firing that needs one fails as before.

    Returns:
        A dict of output port name → list of output values.

    Example::

        from wfpy import run

        outputs = run(my_pipeline, inputs={"Input": 42})
        print(outputs["Output"])
    """
    held = getattr(target, "_wfpy_workflow", None)
    wf_def: WorkflowDef | None = held if isinstance(held, WorkflowDef) else None
    if wf_def is None:
        raise TypeError(
            f"{target!r} is not a @workflow-decorated function or class. Apply @workflow first."
        )
    # A text value of an input declared a number, a bool, a list or a dict is
    # read as `wfpy run -i` reads it, or refused, before anything is made.
    inputs = _val_runtime.read_workflow_inputs(wf_def.name or "", wf_def.input_names, inputs)
    if at_step is not None and not resume_from:
        raise _val_runtime.refused(
            ValueError("run(at_step=...) needs resume_from=: the run whose step it is")
        )
    if resume_from and inputs:
        raise _val_runtime.refused(
            ValueError(
                "run(resume_from=...) takes no inputs: the run's inputs are already "
                "in its checkpoint, consumed or still queued"
            )
        )

    started_at = datetime.now(timezone.utc)

    # What `wfpy run` says at its end is this run's, never that of a run the
    # workflow's body or a task starts by `wfpy.run()`: claimed before either.
    process = _stop_runtime.process_of_the_run()
    if process is not None and not process.claim():
        process = None

    # Build the graph by executing the workflow builder
    graph = _build_workflow_graph(wf_def)

    # Compile to a plan
    plan = build_plan(graph, wf_def)
    # An input the workflow does not have is refused before anything is made.
    if inputs:
        _val_runtime.check_input_names(wf_def.name or "", plan.wf_input_queues, inputs)
        # Copies from here on: the caller's own are on no queue. One that
        # cannot be copied is refused before anything is made too.
        try:
            inputs = _tokens.sealed_inputs(wf_def.name or "", inputs)
        except _tokens.TokenNotCopied as exc:
            raise _val_runtime.refused(exc)

    # Set source_path on the plan for CWD resolution
    if source_path:
        plan.source_path = str(Path(source_path).resolve())
    elif wf_def.builder_fn is not None:
        # Try to get source from the builder function
        try:
            import inspect as _inspect

            src = _inspect.getfile(wf_def.builder_fn)
            plan.source_path = str(Path(src).resolve())
        except (TypeError, OSError):
            pass

    # A local generation agent that names a model no table defines (or one
    # that only a grant names) refuses the run here, before anything is made
    # (no run folder, no record, no line in run-log.jsonl): not at its firing,
    # after other agents. `connectors.Refusal` is a `SettingRefused`.
    LocalModels.of_plan(plan, {"source_path": plan.source_path}).refuse_unknown()
    # A model or a LoRA the run may not download and that is not in its
    # host's cache refuses it here too (`_models_needed`). A host the check
    # started is the run's, warm for its first firing, and so is the count
    # of runs it took (`check_hold`, which `_execute` takes over); the
    # wrapper of run() (`_models_needed.gives_back_the_check`) gives it back
    # however run() ends before its body took it: a refusal, an error or an
    # interrupt anywhere in the setup, a thread that could not start.
    check_hold = _models_needed.HOLD.get() or _models_needed.Hold()
    _models_needed.check_before_run(
        plan,
        plan.source_path,
        allow_model_download=allow_model_download,
        allow_missing_models=allow_missing_models,
        hold=check_hold,
    )

    # Resolve output directories
    base_out_dir = Path(out_dir) if out_dir else Path("./wf-out")
    base_out_dir = base_out_dir.resolve()
    rid = _sanitize_run_id(run_id or _default_run_id())
    run_out_dir = base_out_dir / rid
    try:
        base_out_dir.mkdir(parents=True, exist_ok=True)
        run_out_dir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        raise _val_runtime.refused(exc, f"the run's folder cannot be made: {exc}")

    # Shared context configuration
    mode = (context_mode or "scoped").strip().lower()
    if mode not in ("off", "scoped", "full"):
        mode = "scoped"
    summarize_value = context_summarize
    if isinstance(summarize_value, str):
        summarize_value = summarize_value.strip().lower() in ("1", "true", "yes", "on")
    elif summarize_value is None:
        summarize_value = True
    budget_value = (
        int(context_budget) if isinstance(context_budget, int) and context_budget > 0 else 1200
    )
    plan.context_config = {
        "mode": mode,
        "budget": budget_value,
        "summarize": bool(summarize_value),
        "resume_from": resume_context_from,
    }
    if isinstance(context_seed, dict):
        plan.context_store = copy.deepcopy(context_seed)

    if resume_context_from:
        resume_path = Path(resume_context_from)
        if resume_path.is_file():
            try:
                resume_payload = json.loads(resume_path.read_text())
                resumed_store = resume_payload.get("contextStore")
                if isinstance(resumed_store, dict):
                    if isinstance(context_seed, dict):
                        _merge_dict_deep(plan.context_store, resumed_store)
                    else:
                        plan.context_store = resumed_store
                resumed_version = resume_payload.get("contextVersion")
                if isinstance(resumed_version, int) and resumed_version >= 0:
                    plan.context_version = resumed_version
            except (json.JSONDecodeError, OSError):
                pass

    # Set agent-related options on the plan
    plan.options = {
        k: v
        for k, v in {
            "agent_tool_auth": agent_tool_auth,
            "agent_tool_policy": agent_tool_policy,
            "agent_tool_registry": agent_tool_registry,
            "agent_tool_timeout_ms": agent_tool_timeout_ms,
            "agent_stream": agent_stream,
            "validate": validate,
            "agent_debug": agent_debug,
            "agent_debug_dir": str(run_out_dir),
            "agent_cli_tools_mode": agent_cli_tools_mode,
            "agent_cli_opencode_command": agent_cli_opencode_command,
            "agent_cli_acp_command": agent_cli_acp_command,
            "agent_cli_acp_permissions": agent_cli_acp_permissions,
            "acp_connector": acp_connector,
            "acp_stuck_timeout_ms": acp_stuck_timeout_ms,
            "acp_stuck_retries": acp_stuck_retries,
            "elicit_socket": elicit_socket,
            "agent_cli_opencode_args": agent_cli_opencode_args,
            "agent_cli_opencode_agent": agent_cli_opencode_agent,
            "agent_cli_opencode_native_args": agent_cli_opencode_native_args,
            "agent_cli_claude_command": agent_cli_claude_command,
            "agent_cli_claude_args": agent_cli_claude_args,
            "agent_cli_claude_agent": agent_cli_claude_agent,
            "agent_cli_claude_native_args": agent_cli_claude_native_args,
            "agent_cli_codex_command": agent_cli_codex_command,
            "agent_cli_codex_args": agent_cli_codex_args,
            "agent_cli_codex_subcommand": agent_cli_codex_subcommand,
            "agent_cli_codex_native_args": agent_cli_codex_native_args,
            "skill_hook_auth": skill_hook_auth,
            "skill_hook_policy": skill_hook_policy,
            "elicit_interactive": interactive,
            "elicit_timeout_ms": elicit_timeout_ms,
            "elicit_default": elicit_default,
            "elicit_require": elicit_require,
            "_elicitation_handler": elicitation_handler,
            "allow_model_download": allow_model_download,
        }.items()
        if v is not None
    }

    # The agent runtime resolves a run's ACP connectors from the workflow file's
    # own location — the workspace's `.wfpy/connectors.toml` is the one at the
    # project root above it. It reads the path out of the options, so it has to
    # be in there; without it the workspace file is silently skipped and only
    # the discovered connectors and the user file apply.
    plan.options["source_path"] = plan.source_path

    # One connection to the elicit socket serves the run. The handler that
    # holds it is cached in the options on first use, and a nested workflow
    # gets a copy of the options each time it fires: made here, before any
    # copy, it is the one every plan asks through.
    if plan.options.get("elicit_socket"):
        from wfpy._elicitation_runtime import resolve_base_handler

        resolve_base_handler(plan.options)

    # The requests this run has on model hosts: one for the run, which its
    # nested workflows share, and which only an interrupt of this run cancels.
    plan.options["_wf_generations"] = _model_host_client.Generations()
    #: What the run's generation agents made, a firing each, for its record.
    plan.options["_wf_generated"] = []
    # The run's folder, which each of its firings has (`_run_folder`): its
    # nested workflows' plans copy it.
    plan.options[_run_folder.OPTION] = str(run_out_dir)
    # The Ctrl-C's this run has had (`_stop_runtime`): one for the run, which
    # its nested workflows share.
    stop = _stop_runtime.StopRequest()
    plan.options["_wf_stop"] = stop
    # The errors that fail the run before their firing's worker returns (an
    # entry that could not be written, `_atomic_firing`): one for the run,
    # which its nested workflows share; no firing starts once one is there.
    plan.options["_wf_failing"] = []
    # The run's id, for what is said outside the run (a question's message).
    plan.options["_wf_run_id"] = rid

    # Load validator registry
    plan.validator_registry = load_validator_registry(
        plan.source_path,
        plan.options,
    )

    # Initialize queue trace collector
    if queue_trace:
        plan.queue_trace = QueueTraceCollector(
            enabled=True,
            workflow_name=wf_def.name or "",
        )

    has_external = any(a.kind == "external" for a in plan.actors)

    # Resolve workDir
    wdir = Path(work_dir).resolve() if work_dir is not None else run_out_dir / "work"
    try:
        wdir.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        _drop_unstarted_run(run_out_dir, None)
        raise _val_runtime.refused(exc, f"the run's work folder cannot be made: {exc}")

    # An input is a stream, which may stay empty: one given no value is said
    # (at INFO, which `wfpy run` shows), not refused; a resume has its own.
    if resume_from is None:
        for name in plan.wf_input_queues:
            if name not in (inputs or {}):
                logger.info(
                    "input %r of workflow %r is given no value: what it feeds gets no "
                    "token from it", name, wf_def.name or ""
                )

    # Restore chat histories from prior run if requested
    if resume_chat_from:
        prior_path = Path(resume_chat_from)
        if prior_path.is_file():
            try:
                prior_record = json.loads(prior_path.read_text())
                restored = restore_chat_histories(plan, prior_record)
                if verbose:
                    logger.info("Restored %d chat histories from %s", restored, resume_chat_from)
            except (json.JSONDecodeError, OSError) as e:
                if verbose:
                    logger.warning("Failed to restore chat histories: %s", e)

    # Every firing is journalled, so this run can be resumed from any step.
    if queue_trace:
        plan.journal = _journal_runtime.Journal(run_out_dir / _journal_runtime.JOURNAL)

    # Carry on from where a run stopped: its queues, its actors' state, its
    # control nodes and its sub-plans, restored into the plan just built. Or,
    # at a step, replay the firings it had completed by then.
    resumed_from: str | None = None
    # The checkpoint file a run resumed from a checkpoint started from,
    # resolved: what a resume of it starts from again (`resume_by`).
    resumed_from_checkpoint: str | None = None
    resume_extra: dict[str, Any] = {}
    record_inputs: dict[str, Any] | None = None
    if resume_from:
        # A run that cannot be resumed (no checkpoint, no such step, a graph
        # changed) is refused, and the folder made for it removed.
        continued = at_step is None and _continued_from_journal(Path(resume_from))
        started_from: tuple[Path, dict[str, Any]] | None = None
        try:
            if at_step is None and not continued:
                checkpoint_path, checkpoint = _checkpoint_runtime.load_checkpoint(resume_from)
                started_from = (checkpoint_path, checkpoint)
                if _journal_in_its_place(plan, checkpoint_path, checkpoint):
                    continued = True
                    logger.info(
                        "An earlier wfpy made this run, and ran an if_ or a loop inside another "
                        "otherwise: its journal, not its checkpoint, says what is left to do"
                    )
            if at_step is not None:
                inputs = _replay_from_step(plan, wf_def.name or "", Path(resume_from), at_step)
            elif continued:
                # Read by a firing whose file is gone (`FileGone`): its nested
                # workflows' plans copy it.
                plan.options["_wf_continued_from"] = True
                inputs, started_from = _continue_from_journal(
                    plan, wf_def.name or "", _run_folder_of(Path(resume_from))
                )
            else:
                assert started_from is not None
                _checkpoint_runtime.restore_checkpoint(plan, wf_def.name or "", *started_from)
        except (ValueError, OSError) as exc:
            _drop_unstarted_run(run_out_dir, plan.journal, wdir)
            raise _val_runtime.refused(exc)
        resumed_run = _run_folder_of(Path(resume_from))
        _say_what_was_left_out(plan, resumed_run, at_step is not None or continued)
        if at_step is not None or continued:
            resumed_from = resumed_run.name
            # The run's folder, resolved: its journal and trace are what a
            # resume at a step or a continuation from its journal reads.
            resume_extra["resumedFromRunFolder"] = str(resumed_run)
        if at_step is not None:
            resume_extra["resumedAtStep"] = at_step
            logger.info("Resuming run %s at its step %d", resumed_from, at_step)
        if continued:
            resume_extra["resumedFromJournal"] = str(resumed_run / _journal_runtime.JOURNAL)
            logger.info("Continuing run %s from its journal", resumed_from)
        if started_from is not None:
            checkpoint_path, checkpoint = started_from
            if not continued:
                resumed_from = str(checkpoint.get("runId") or checkpoint_path.parent.name)
                logger.info("Resuming run %s from %s", resumed_from, checkpoint_path)
            resumed_from_checkpoint = str(checkpoint_path)
            resume_extra["resumedFromCheckpoint"] = resumed_from_checkpoint
            # The record says the inputs the run had: the stopped run's (none
            # is given again, and none is seeded).
            record_inputs = _checkpoint_runtime.recorded_inputs(checkpoint_path)

    if process is not None:
        # The files its viewers are given, which `wfpy run` says at its end.
        process.viewer_files = plan.options[_viewer_files.OPTION] = _viewer_files.ViewerFiles(plan)

    if plan.journal is not None:
        plan.journal.header(
            workflow_name=wf_def.name or "",
            graph=_checkpoint_runtime.graph_fingerprint(plan),
            # A run resumed from a checkpoint starts mid-way: there are no
            # inputs to start it again from, so it cannot be resumed at a
            # step; it names that checkpoint, which its continuation starts
            # from again (`_continue_from_journal`).
            inputs=None if resumed_from_checkpoint is not None else inputs,
            resumed_from=resumed_from if resumed_from_checkpoint is not None else None,
            resumed_from_checkpoint=resumed_from_checkpoint,
        )

    if verbose:
        logger.info("Run %s  out=%s  work=%s", rid, run_out_dir, wdir or "(none)")

    # The process's variable, for the code that reads it: the run in flight
    # started last (`_run_folder`). A firing has its own run's.
    _run_folder.enter(str(run_out_dir))

    # ── Viewer & agent-context overlay writers ────────────────────────
    writers = _run_finalization._setup_run_writers(
        plan, rid, wf_def, run_out_dir, base_out_dir, started_at
    )
    overlay_writer = writers.overlay_writer
    agent_ctx_writer = writers.agent_ctx_writer
    context_live_writer = writers.context_live_writer
    event_stream = writers.event_stream

    # The run's line of the ledger, appended once: by the record's writer,
    # or by a stop at once that gave up on it (`_cut_stopped_writes`).
    ledger = _run_finalization.Ledger()

    def _persist_run_record(
        finished_at_value: datetime,
        outputs_payload: dict[str, Any],
        *,
        error: dict[str, Any] | None = None,
        writer: str = "run",
    ) -> None:
        _run_finalization._persist_run_record(
            plan, rid, wf_def, run_out_dir, base_out_dir,
            started_at, finished_at_value, outputs_payload,
            inputs=inputs if record_inputs is None else record_inputs,
            has_external=has_external, wdir=wdir, error=error,
            resumed_from=resumed_from,
            extra={
                **resume_extra,
                **(
                    {"replayStopped": plan.journal.replay_stopped}
                    if plan.journal is not None and plan.journal.replay_stopped
                    else {}
                ),
            },
            ledger=ledger,
            writer=writer,
        )

    def _cleanup_live_files() -> None:
        """Delete the live files, once the run's record is written."""
        overlay_writer.cleanup()
        if agent_ctx_writer:
            agent_ctx_writer.cleanup()
        if context_live_writer:
            context_live_writer.cleanup()

    # Resolve max_workers: run() arg → @workflow(...) → executor default
    _effective_max_workers = max_workers
    if _effective_max_workers is None and wf_def is not None:
        _effective_max_workers = wf_def.max_workers

    def _record_failure(exc: BaseException, *, checkpoint: bool) -> None:
        """The overlay, the trace and the record of a run that failed or was
        stopped; and, when the plan is between two firings, its checkpoint."""
        # ── Error overlay ─────────────────────────────────────────────
        finished_at_err = datetime.now(timezone.utc)
        last_active_entries = overlay_writer.active_entries
        overlay_writer.mark_stopped()
        error_message = str(exc).strip() or type(exc).__name__
        error_info: dict[str, Any] = {
            "message": error_message,
            **fields_of(exc),
        }
        # Where it failed: the failing firing's own instance path, under every
        # nested workflow it is in (an IDE goes there from the root). Without
        # one -- a failure outside any firing -- the last actor seen active.
        failed_path = failed_instance_path(exc)
        a_stop = isinstance(exc, KeyboardInterrupt) or not checkpoint
        if failed_path:
            error_info["entityInstanceName"] = failed_path[-1]
            error_info["entityInstancePath"] = failed_path
        elif last_active_entries and not a_stop:
            error_info["entityInstanceName"] = last_active_entries[-1].entity_instance_name
        cause = exc.__cause__ if isinstance(exc, KeyboardInterrupt) else None
        # A loop sent what is no list: it stops there again, whatever resumes it.
        refused = next((e for e in (exc, cause) if isinstance(e, ControlRefused)), None)
        if getattr(cause, "_wfpy_outcome", _stop_runtime.FAILED) != _stop_runtime.FAILED:
            # A firing the stop cancelled or cut is no cause: the failure the
            # stop met, if any, is the first firing that failed.
            cause = None
            failed = [f for f in stop.not_well if f.outcome == _stop_runtime.FAILED]
            if failed:
                error_info["cause"] = {
                    "type": failed[0].error_type or "Exception",
                    "message": failed[0].error or "",
                    **failed[0].fields,
                    "entityInstancePath": list(failed[0].path),
                }
                error_info["entityInstanceName"] = failed[0].path[-1]
                error_info["entityInstancePath"] = list(failed[0].path)
        if isinstance(cause, Exception):
            # A firing that failed while the stop waited for it: the run is
            # stopped, and the failure kept beside the stop; its node is the
            # error's node.
            error_info["cause"] = {
                "type": type(cause).__name__,
                "message": str(cause).strip() or type(cause).__name__,
                **fields_of(cause),
            }
            cause_path = failed_instance_path(cause)
            if cause_path:
                error_info["cause"]["entityInstancePath"] = cause_path
                error_info["entityInstanceName"] = cause_path[-1]
                error_info["entityInstancePath"] = cause_path
        if a_stop:
            # A stop is at no node: the firings that were in flight when it
            # was asked, as its line named them, each with how it ended.
            error_info["firingsInFlight"] = _firings_said(stop.in_flight or [])
        left = control.left if not checkpoint else None
        if not checkpoint:
            # Stopped at once: the firings in flight were not waited for.
            error_info["stoppedAtOnce"] = True
            error_info["firingsLeftRunning"] = _firings_said(control.left)
            if stop.still_closing:
                # Ended at the look, still writing their end past
                # CLOSING_WAIT_S: their journal line, their outputs and their
                # step may each be in the files or not (`wait_for_closing`).
                error_info["firingsStillClosing"] = _firings_said(stop.still_closing)
        # Every firing that failed or was stopped, of every node kind and
        # every nested workflow: the ones that ended so, then (a stop at
        # once) the ones left running, the same objects as the two lists
        # above, read with no wait.
        error_info["firingsFailedOrStopped"] = _firings_said(
            stop.not_ended_well(left if left is not None else [])
        )
        _run_finalization._write_error_overlay(
            plan, writers.overlay_base, overlay_writer, run_out_dir, error_info, finished_at_err,
        )
        _run_finalization._write_queue_trace(plan, run_out_dir, finished_at_err)
        if checkpoint:
            # Every firing still in flight has finished (the executor waited
            # for them), and the one that failed gave its tokens back: the
            # plan is a state between two firings, and a resume starts from
            # it. Written before the record, which says how the run is
            # resumed: from it, where it is written and resumable.
            try:
                _checkpoint_runtime.write_checkpoint(
                    plan,
                    run_out_dir,
                    workflow_name=wf_def.name or "",
                    source_path=plan.source_path,
                    run_id=rid,
                    error=error_info,
                    stays=refused.stays if refused is not None else None,
                )
            except Exception as exc:
                # Said, not raised: the record says how the run is resumed
                # without it (`resumeBy`), and the line too.
                logger.warning("Could not write the run's checkpoint: %s", exc)
                logger.debug("The checkpoint's write", exc_info=True)
            if _art_runtime.writes_given_up(run_out_dir):
                # A stop at once came during these writes and gave them up
                # (`_write_stopped_at_once`): the record, its line and how
                # the run is resumed are the stop's.
                return
        # The step a resume starts at, read from the trace and the journal
        # just as they are on disk (a firing that ended after the trace was
        # built has a step in no file): the record's, the line's and the
        # last a resume at a step takes.
        control.resumable_at = _journal_runtime.resumable_step(run_out_dir)
        # How it is resumed, the one fact its line reads too, on every
        # record of a run that did not finish; a step only where a resume
        # at a step is taken.
        control.resume_by = _journal_runtime.resume_by(run_out_dir, resumed_from_checkpoint)
        if _journal_runtime.said_at_a_step(run_out_dir, control.resume_by):
            if checkpoint and refused is not None and refused.waits_on and control.resumable_at:
                # A step after the value was sent stops at it again.
                control.resumable_at = _journal_runtime.step_before_sent(
                    run_out_dir, control.resumable_at, *refused.waits_on
                )
            error_info["resumableAtStep"] = control.resumable_at
            # The firings that ended past that step, whole in the journal (in
            # a composite whose own firing has no step): the continuation
            # keeps them, a run again at that step fires them again.
            past = _journal_runtime.past_the_step_said(run_out_dir, control.resumable_at)
            if past:
                error_info["firingsEndedPastTheStep"] = past
        error_info["resumeBy"] = control.resume_by
        _persist_run_record(
            finished_at_err, _given_outputs(plan), error=error_info,
            writer="run" if checkpoint else "stop",
        )  # fmt: skip

    stream_ended = threading.Lock()

    def _end_event_stream(status: str, drain: bool = True) -> None:
        """``status``: how the run ended, ``done``, ``failed`` or ``stopped``;
        ``drain``: its observers sent every event first, `DRAIN_S` at most
        (not at a stop at once, whose waits have one deadline)."""
        if event_stream is None:
            return
        # Ended once, by the run's thread or by a stop at once; its live file
        # removed by both, since a stop at once ends the process meanwhile.
        if stream_ended.acquire(blocking=False):
            try:
                # A firing a stop at once left running ends with the stream.
                _agent_firing_events.close_open(
                    event_stream, "stopped" if status == "stopped" else "failed"
                )
                event_stream.publish({"type": "run.finished", "status": status})
                event_stream.stop(drain=drain)
            except Exception:
                pass
        try:
            (base_out_dir / "run.wf-stream.live.json").unlink(missing_ok=True)
        except OSError:
            pass

    control = _stop_runtime.RunControl(stop, run_out_dir, plan.options.get("_wf_generations"))

    def _write_stopped_at_once(record: bool, deadline: float) -> int:
        """A stop at once (`_stop_runtime.hard_stop`), on the watcher's
        thread: the record and the trace as they stand, unless the run's
        thread has written its own; the live files gone. The last step a
        resume can start at, as the files on disk say it (the record's
        `resumableAtStep`), never the scheduler's count, which a firing that
        ends meanwhile raises past the trace written.

        Its waits end by *deadline*, the stop's (`RunControl.stop_deadline`).
        When the run's thread holds the record and has not written it (past
        RECORD_WAIT_S: in its trace's, checkpoint's or record's write), its
        writes are given up (`_run_artifacts.cut_writes`, sparing this
        thread's): none of them lands from then on, the file each was
        writing is removed, and the stop writes its own record and trace,
        as when it holds the record, and the ledger's line with them;
        unless the run's record stood whole already, whose line stands."""
        runs_writing = not record and not control.record_written
        took_over = False
        # Its encodings end once its writes are given up (past the deadline):
        # they would only take the interpreter's lock from the stop's end.
        with _art_runtime.given_up_when(lambda: _art_runtime.given_up_for(run_out_dir)):
            try:
                if runs_writing:
                    _art_runtime.cut_writes(run_out_dir, spare=threading.get_ident())
                    record_file = run_out_dir / "run.wf-run.json"
                    took_over = not ledger.appended and not record_file.is_file()
                if record or took_over:
                    # The firings that had ended at the look, whole in the files;
                    # the writes have what is left of the stop's waits.
                    stop.wait_for_closing(
                        min(_stop_runtime.CLOSING_WAIT_S, max(0.0, deadline - time.monotonic()))
                    )
                    _record_failure(KeyboardInterrupt(), checkpoint=False)
            finally:
                control.record_written = True
                _end_event_stream("stopped", drain=False)
                _cleanup_live_files()
        if (record or took_over) and control.resumable_at is not None:
            return control.resumable_at
        if runs_writing:
            # The run's record stood whole: its line, if not yet appended.
            return _cut_stopped_writes()
        step = _journal_runtime.resumable_step(run_out_dir)
        control.resume_by = _journal_runtime.resume_by(run_out_dir, resumed_from_checkpoint)
        return step

    def _restore_run_out_dir() -> None:
        # Once, whichever ends it: the thread of a run stopped at once ends
        # later, maybe under the next run of the process.
        _run_folder.leave(str(run_out_dir))

    def _not_started() -> None:
        """An interrupt, or a thread that could not start, before the run
        began (`_stop_runtime`): its setup undone, nothing ran."""
        try:
            if plan.journal is not None:
                plan.journal.close()
            _restore_run_out_dir()
            # On the main thread: no wait for an observer there (`drain`).
            _end_event_stream(
                "stopped" if _stop_runtime.in_force(stop) else "failed", drain=False
            )
        finally:
            _cleanup_live_files()

    def _cut_stopped_writes() -> int:
        """Past the deadline of a stop at once's writer: the writes into
        the run's folder given up, every writer's, and the step a resume can
        start at. The ledger's line appended here unless a writer did: the
        run happened, its folder holds a record or says it has none
        (``recordWritten``), and how it is resumed, as the line printed."""
        _art_runtime.cut_writes(run_out_dir)
        step = _journal_runtime.resumable_step(run_out_dir)
        control.resume_by = _journal_runtime.resume_by(run_out_dir, resumed_from_checkpoint)
        if ledger.once("cut"):
            _append_stopped_ledger_line(step, control.resume_by)
        return step

    def _append_stopped_ledger_line(step: int, resume_by: str) -> None:
        written_by = ledger.written_by
        if written_by is not None and (run_out_dir / "run.wf-run.json").is_file():
            # Its record stands, written whole before the writes were cut.
            _run_finalization.append_ledger_line(base_out_dir, ledger.entries[written_by])
            return
        made = ledger.entries.get("stop") or ledger.entries.get("run")
        if made is not None:
            # A writer's line, its record given up: what the files hold.
            entry = dict(made)
            error = dict(entry.get("error") or {})
        else:
            error = {"message": "KeyboardInterrupt"}
            entry = _run_finalization.ledger_entry(
                plan, rid, wf_def, run_out_dir, started_at, datetime.now(timezone.utc),
                _given_outputs(plan),
                inputs=inputs if record_inputs is None else record_inputs,
                has_external=has_external, resumed_from=resumed_from, extra=resume_extra,
            )  # fmt: skip
        error["stoppedAtOnce"] = True
        # How it is resumed, as the line printed says it.
        error.pop("resumableAtStep", None)
        error.pop("firingsEndedPastTheStep", None)
        if _journal_runtime.said_at_a_step(run_out_dir, resume_by):
            error["resumableAtStep"] = step
            past = _journal_runtime.past_the_step_said(run_out_dir, step)
            if past:
                error["firingsEndedPastTheStep"] = past
        error["resumeBy"] = resume_by
        entry["error"] = error
        entry["recordWritten"] = False
        _run_finalization.append_ledger_line(base_out_dir, entry)

    control.resumed_from_checkpoint = resumed_from_checkpoint
    control.write_stopped = _write_stopped_at_once
    control.cut_writes = _cut_stopped_writes
    control.clean_live = _cleanup_live_files
    control.not_started = _not_started

    def _execute() -> dict[str, Any]:
        """Execute the plan and finalize the run: on a thread of its own when
        `run()` is called on the main thread (`_stop_runtime`)."""
        # A model host lives while a run in this process does: the last run
        # to finish ends them (`_model_host_client`). The count the check
        # took before the run is this one.
        counted = object()
        if not _model_host_client.REGISTRY.take_over(check_hold.token, counted):
            _model_host_client.REGISTRY.run_started(counted)
        try:
            outputs = execute_plan(
                plan,
                inputs=inputs,
                max_workers=_effective_max_workers,
                out_dir=run_out_dir,
                work_dir=wdir,
                verbose=verbose,
            )
        except BaseException as exc:
            # A stop at once wrote the record already, and the plan is not
            # between two firings: nothing more is written.
            if control.claim_record(by_run=True):
                try:
                    _record_failure(exc, checkpoint=True)
                finally:
                    control.record_written = True
            raise
        finally:
            _model_host_client.REGISTRY.run_finished(counted)
            if plan.journal is not None:
                plan.journal.close()
            _restore_run_out_dir()
            # The live files go after the run's record is in run-log.jsonl,
            # never before: a reader that finds them gone looks for the
            # record, and in between it found the previous run. A run that
            # failed has its record by now (written above); one that
            # succeeded gets it below, and its live files go after it there.
            # A stop at once removed them itself.
            if control.record_by_run or not control.hard_started:
                failure = sys.exc_info()[1]
                if failure is not None:
                    _cleanup_live_files()
                _end_event_stream(
                    "done"
                    if failure is None
                    else "stopped"
                    if isinstance(failure, KeyboardInterrupt) or _stop_runtime.in_force(stop)
                    else "failed"
                )

        # Finalize run: write overlays, queue trace, agent/context artifacts
        if not control.claim_record(by_run=True):
            # A stop at once took the record as the run ended.
            return outputs
        try:
            _run_finalization._finalize_run(
                plan, rid, wf_def, run_out_dir, writers, outputs,
                wdir=wdir, verbose=verbose,
            )

            finished_at = datetime.now(timezone.utc)
            _persist_run_record(finished_at, outputs)
        finally:
            control.record_written = True
            _cleanup_live_files()

        return outputs

    try:
        result: dict[str, Any] = _stop_runtime.run_off_the_main_thread(_execute, control)
    except BaseException:
        # Before the run's body began (an interrupt, or a thread that could
        # not start): its setup undone.
        if not control.launched and not control.began:
            _not_started()
        raise
    return result


# ═══════════════════════════════════════════════════════════════════════════
# Plan IR export (JSON)
# ═══════════════════════════════════════════════════════════════════════════
# Moved to _plan_outputs_runtime.py
