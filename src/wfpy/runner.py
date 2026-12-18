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
import copy
import dataclasses
import inspect
import itertools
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
from collections.abc import Callable, Iterator
from datetime import datetime, timedelta, timezone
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
import wfpy._step_external_runtime as _ext_runtime
from wfpy._step_streamblocks_runtime import _step_streamblocks_instance
from wfpy._workflow_instance import UnresolvedWorkflowInstance
import wfpy._action_runtime as _action_runtime
import wfpy._invoke_runtime as _invoke_runtime
import wfpy._run_finalization as _run_finalization
import wfpy._time_runtime as _time_runtime
from wfpy.core import (
    ActionDef,
    AgentSpec,
    TaskMeta,
    WorkflowDef,
    _active_wf_builder_depth,
    _active_wf_config,
    _WorkflowEnvConfig,
)
from wfpy.graph import (
    ControlNodeRecord,
    ControlPortInstance,
    ScopeRecord,
    WorkflowGraph,
)
from wfpy.types import File, PortDescriptor, PortInstance, Resource, infer_resource_kind

__all__ = ["run", "build_plan", "execute_plan", "FifoPlan"]

logger = logging.getLogger("wfpy")

MAX_STEPS = 100_000

# The longest a scheduler with firings in flight waits before it looks again
# (seconds). What it waits for ends the wait sooner: a firing that ends, a
# word said to it, the next thing to come, and a tick that is due and not its
# timer's to give yet (10 ms). Nothing may depend on it: a test raises it.
_IN_FLIGHT_PATIENCE = 0.1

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
_action_consumes = _action_runtime._action_consumes
_guard_passes = _action_runtime._guard_passes
_take_inputs = _action_runtime._take_inputs
_run_action = _action_runtime._run_action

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
    messages: list[ChatMessage], response_debug_meta: dict[str, Any]
) -> None:
    """Attach non-content agent metadata to the last assistant message."""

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
        return


# ═══════════════════════════════════════════════════════════════════════════
# Queue
# ═══════════════════════════════════════════════════════════════════════════


# The tokens the firing running on this thread has taken, in the order it took
# them. Set only while `_atomic_firing` holds it; a dequeue anywhere else is not
# part of a firing and is not logged. `tags` holds the tag of each token taken,
# beside `taken`; the firing's time is `_time_runtime.current()`.
_firing_log = threading.local()


def _log_taken(queue: "Queue", values: list[Any], tags: list[int | None]) -> None:
    log: list[tuple[Queue, Any]] | None = getattr(_firing_log, "taken", None)
    if log is None:
        return
    log.extend((queue, value) for value in values)
    _firing_log.tags.extend(tags)
    firing = _time_runtime.current()
    if firing is not None:
        for tag in tags:
            # A token that carries no tag was there from the start of the run.
            firing.take(firing.epoch + queue.after if tag is None else tag)
    measured_in: FifoPlan | None = getattr(_firing_log, "measured_in", None)
    if measured_in is not None:
        _ask_choices_again(measured_in)


def _taking(queue: "Queue", count: int = 1) -> None:
    """Say that the firing on this thread is under way: it takes *count*
    tokens from the head of *queue*.

    Called with the queue held, before the tokens leave it, in a run where an
    actor chooses by time: that actor reads the firing as under way, or the
    tokens as still there, and the count of activity voids a reading that
    saw neither. The start of the firing rises by these tokens first, so
    that it is never read as under way with the start it had before them.
    """
    clock = queue.clock
    if clock is not None and clock.choosing:
        firing = _time_runtime.current()
        if firing is not None:
            for tag in itertools.islice(queue.tags, count):
                firing.take(firing.epoch + queue.after if tag is None else tag)
            firing.under_way = True


def _count_step_on_the_wall(plan: "FifoPlan", actor: "RuntimeActor") -> None:
    """The step limit of a timed run on the wall clock, for one firing of
    *actor*.

    Time passes by itself there, and a run that lives for ever (a timer, a
    task that feeds itself with a delay, a pipeline that is never quiet
    between two ticks) is no loop. What is one fires without time moving:
    the limit is on the firings of one actor at one tag, with no wait of the
    run between them. An actor with no input fires at the same tag each time
    it is its turn, for weeks: its count starts again whenever it was asked
    and had nothing to fire (`_step_actor_once`), since what made it fire
    again was then outside it. A nested workflow is not counted: its clock
    is the latest inside it, which one actor with a long delay holds still,
    and a cycle through it goes through an actor that is counted.
    """
    if actor.kind == "workflow":
        return
    at = (actor.clock, plan.clock.waits)
    if actor.limit_at != at:
        actor.limit_at = at
        actor.limit_count = 0
    actor.limit_count += 1
    if actor.limit_count > MAX_STEPS:
        raise RuntimeError(
            f"Exceeded {MAX_STEPS} steps at one instant — possible infinite "
            f"loop. Last actor: {actor.name}"
        )


def _ask_choices_again(plan: "FifoPlan") -> None:
    """Have the actors that choose by time asked again, in every plan of the
    run: what one of them read of another actor has changed, and no token
    says so.

    Every plan, and not only this one and those around it: the actor that
    read it may sit in a workflow nested beside or below, whose own
    scheduler is running and hears nothing of the plans around it. And only
    the actors that choose (and the nested workflows that hold one,
    `RuntimeActor.holds_chooser`): said as progress, it had every waiting
    actor of every running workflow asked again at each token a tool took.
    """
    if not (plan.clock.choosing and plan.clock.timed):
        return
    top = plan
    while top.parent is not None:
        top = top.parent[0]
    plans = [top]
    while plans:
        each = plans.pop()
        each.notify_scheduler(choices=True)
        plans.extend(actor.sub_plan for actor in each.actors if actor.sub_plan is not None)


def _fires_with_no_token(plan: "FifoPlan") -> None:
    """Say that the firing on this thread is under way though it takes no
    token (an agent that fires out of its budget). Call it before what the
    firing spends says that it is spent."""
    if plan.clock.choosing:
        firing = _time_runtime.current()
        if firing is not None:
            firing.under_way = True
            _ask_choices_again(plan)


def _log_put(queue: "Queue", value: Any, later: int | None = None) -> None:
    """Note a token the firing on this thread put; *later* is its tag when it
    is not the end of the firing (an ``At``), before the queue's ``after``."""
    log: list[tuple[Queue, Any]] | None = getattr(_firing_log, "put", None)
    if log is not None:
        if later is not None:
            _firing_log.put_later[len(log)] = later
        log.append((queue, value))


def _plan_epoch(plan: "FifoPlan") -> int:
    """The start of the run *plan* belongs to, as a tag; fixed at first use."""
    return plan.clock.start()


def _measured_delay(actor: "RuntimeActor") -> bool:
    """Whether a firing of *actor* lasts what it takes on the wall clock.

    A tool and an agent do: nobody knows their duration in advance. An action
    of a task is Python run in place, and takes no logical time unless it
    declares a ``delay``.
    """
    if actor.kind in ("external", "agent"):
        return True
    if actor.kind == "streamblocks":
        annotation = actor.meta.annotations.get("streamblocks") or {}
        return bool(annotation.get("facade") == "instance")
    return False


def _fires_by_actions(actor: "RuntimeActor") -> bool:
    """Whether *actor* fires one of its actions, as a task does.

    A tool, an agent, a viewer and a design run as an instance fire as their
    kind does, whatever actions their class carries.
    """
    return actor.kind in ("internal", "source", "streamblocks") and not _measured_delay(actor)


class _atomic_firing:
    """Give a firing's inputs back when it fails, and keep its time.

    Every actor kind takes its tokens before it runs -- an action after its
    guard, a tool or an agent on entry -- so a firing that raised had already
    lost them, and nothing saved after the failure could bring them back. This
    puts each one back at the head of its queue, in order and with its tag,
    before the error propagates: the run stops where the firing had not
    happened.

    Safe without holding the queues for the whole firing: one actor never
    fires twice at once, and every queue has one consumer, so nothing else
    takes from the head meanwhile. A producer appending to the tail is
    unaffected.

    ``time`` is the firing's logical time (`_time_runtime.FiringTime`): its
    start rises with each token taken, and a token put carries its end. With
    no actor given, the firing starts now and takes no time.
    """

    def __init__(
        self, actor: "RuntimeActor | None" = None, plan: "FifoPlan | None" = None
    ) -> None:
        self._actor = actor
        self._plan = plan

    def __enter__(self) -> "_atomic_firing":
        self._outer = (
            getattr(_firing_log, "taken", None),
            getattr(_firing_log, "put", None),
            getattr(_firing_log, "tags", None),
            getattr(_firing_log, "put_later", None),
        )
        self._outer_measured_in = getattr(_firing_log, "measured_in", None)
        _firing_log.taken = []
        _firing_log.put = []
        _firing_log.tags = []
        _firing_log.put_later = {}
        actor = self._actor
        # The plan of a firing whose end is measured: each token it takes
        # raises the start its end is read from (`_log_taken`).
        _firing_log.measured_in = (
            self._plan if actor is not None and _measured_delay(actor) else None
        )
        self.time = _time_runtime.FiringTime(
            _plan_epoch(self._plan) if self._plan is not None else _time_runtime.now(),
            actor.clock if actor is not None else None,
            None if actor is not None and _measured_delay(actor) else 0,
        )
        self._outer_time = _time_runtime.set_current(self.time)
        # Shown from here to an actor that chooses by time and asks what can
        # still arrive, so that a token is never out of a queue with no
        # firing to show for it. It is read as under way only once it takes
        # a token (`_taking`): until then its actor is merely asked (the
        # guards of a task may take long, an agent copies the shared context
        # before it looks at its inputs, and either may say no), and one
        # that has nothing to fire must not be waited for, nor read as a
        # firing that began at its actor's clock. One that fires with no
        # token is read by what it can still fire (`_earliest_by_tokens`),
        # and says that it is under way where it is certain to fire
        # (`_fires_with_no_token`: an agent out of its budget, before it
        # spends it; a tool or a design with no input connected). An actor
        # that chooses itself says so only once it has chosen.
        if actor is not None and not actor.chooses:
            actor.firing = self.time
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        # What the firing took and put, in order: the journal records both.
        self.taken: list[tuple[Queue, Any]] = _firing_log.taken
        self.put: list[tuple[Queue, Any]] = _firing_log.put
        tags: list[int | None] = _firing_log.tags
        # The tokens it put that are released later than its end (`At`), by
        # their place in `put`.
        self.put_later: dict[int, int] = _firing_log.put_later
        (
            _firing_log.taken,
            _firing_log.put,
            _firing_log.tags,
            _firing_log.put_later,
        ) = self._outer
        _firing_log.measured_in = self._outer_measured_in
        _time_runtime.set_current(self._outer_time)
        # A firing that succeeded keeps what it took, whatever fails after it.
        # One that failed gives its tokens back before it is no longer under
        # way: a token is never out of a queue with no firing to show for it.
        if exc_type is not None:
            for (queue, value), tag in zip(reversed(self.taken), reversed(tags)):
                queue.give_back(value, tag)
        if self._actor is not None:
            self._actor.firing = None


class Queue:
    """Unbounded FIFO token queue on one connection edge.  Thread-safe.

    ``items`` holds the values, as it always did, and ``tags`` the tag of
    each, in step: ``dequeue``, ``peek`` and ``try_dequeue`` give bare values.
    A tag is a time in microseconds (see `_time_runtime`); ``None`` stands for
    the start of the run, which is what a token put before the run, or past
    this class's methods, carries. The tags of a queue never decrease.

    ``after`` is the latency of the connection (``connect(..., after=...)``),
    added to the tag of every token put.
    """

    __slots__ = (
        "id",
        "items",
        "tags",
        "after",
        "last_tag",
        "clock",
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
        self.tags: collections.deque[int | None] = collections.deque()
        self.after = 0
        # The tag of the last token put, which the next one is not put before.
        self.last_tag: int | None = None
        # The run's clock. A token whose tag is later is held: `size`, `peek`
        # and the dequeues do not see it. None: every token is seen.
        self.clock: _time_runtime.RunClock | None = None
        self.from_actor = from_actor
        self.from_port = from_port
        self.to_actor = to_actor
        self.to_port = to_port
        self.overlay_ast_path = overlay_ast_path
        self._lock = threading.Lock()

    def _align(self) -> None:
        """Keep one tag per item, for code that reaches ``items`` directly.

        Call with the lock held. An item appended past ``enqueue`` gets the
        tag of the last token put; tags whose items were removed are dropped.
        """
        missing = len(self.items) - len(self.tags)
        if missing > 0:
            self.tags.extend([self.last_tag] * missing)
        elif missing < 0:
            for _ in range(-missing):
                self.tags.popleft()

    def _released(self) -> int:
        """How many tokens, from the head, the consumer may take now.

        Call with the lock held. A token is released when the run's clock has
        reached its tag; the tags never decrease, so the released ones are a
        prefix, and when the last tag is released they all are.
        """
        count = len(self.items)
        clock = self.clock
        # A run in which nothing can be later than the clock holds nothing.
        if clock is None or not clock.timed or not count:
            return count
        # Nothing here was ever tagged, and nothing is added to a tag: every
        # token is from the start of the run.
        if self.last_tag is None and not self.after:
            return count
        horizon = clock.horizon()
        if self.last_tag is not None and self.last_tag <= horizon:
            return count
        self._align()
        untagged = (clock.epoch or 0) + self.after
        released = 0
        for tag in self.tags:
            if (untagged if tag is None else tag) > horizon:
                break
            released += 1
        return released

    def next_held(self) -> int | None:
        """The tag of the first token it holds back, if it holds any."""
        with self._lock:
            released = self._released()
            if released >= len(self.items):
                return None
            tag = self.tags[released]
            if tag is None:
                clock = self.clock
                return ((clock.epoch or 0) if clock is not None else 0) + self.after
            return tag

    def enqueue(
        self, value: Any, tag: int | None = None, *, not_before: int | None = None
    ) -> None:
        """Put *value* at the tail.

        Its tag is *tag* when given (a token carried across a boundary keeps
        the one it had), else the end of the firing running on this thread,
        or *not_before* when that is later (a token an action returned in an
        ``At``). Outside a firing and with no tag, the token carries the tag
        of the last one put. The connection's ``after`` is added, and the tag
        is raised to the last one put if it was earlier.
        """
        later: int | None = None
        if tag is None:
            firing = _time_runtime.current()
            if firing is not None:
                tag = firing.fix_end()
            if not_before is not None and (tag is None or not_before > tag):
                tag = later = not_before
        clock = self.clock
        if later is not None and clock is not None:
            # From here a token of the run can be later than its clock.
            clock.timed = True
        with self._lock:
            self._align()
            if tag is not None:
                tag += self.after
            if self.last_tag is not None and (tag is None or tag < self.last_tag):
                tag = self.last_tag
            self.last_tag = tag
            self.items.append(value)
            self.tags.append(tag)
            # Counted with the queue held: a reader that sees the token sees
            # the count moved (`_choose_by_time` reads both).
            if clock is not None:
                clock.note()
        _log_put(self, value, later)

    def dequeue(self) -> Any:
        return self.dequeue_tagged()[0]

    def dequeue_tagged(self) -> tuple[Any, int | None]:
        """Take the head token: its value and its tag."""
        with self._lock:
            self._align()
            if not self._released():
                raise IndexError(f"{self.id}: no token to take")
            _taking(self)
            value = self.items.popleft()
            tag = self.tags.popleft()
            if self.clock is not None:
                self.clock.note()
        _log_taken(self, [value], [tag])
        return value, tag

    def give_back(self, value: Any, tag: int | None = None) -> None:
        """Return a token taken by a firing that failed, to the head."""
        with self._lock:
            self._align()
            self.items.appendleft(value)
            self.tags.appendleft(tag)
            if self.clock is not None:
                self.clock.note()

    def peek(self, n: int = 1) -> list[Any]:
        """Return up to *n* items without removing them."""
        with self._lock:
            return list(self.items)[: min(n, self._released())]

    def size(self) -> int:
        """How many tokens the consumer may take now (held ones are not seen)."""
        with self._lock:
            return self._released()

    def peek_tags(self, n: int = 1) -> list[int | None]:
        """The tags of up to *n* tokens the consumer may take now, head first."""
        with self._lock:
            self._align()
            return list(itertools.islice(self.tags, min(n, self._released())))

    def tag_at(self, index: int) -> tuple[bool, int | None]:
        """Whether the queue holds a token at *index* from the head (held
        ones count), and its tag."""
        with self._lock:
            self._align()
            if index >= len(self.tags):
                return False, None
            return True, self.tags[index]

    def total(self) -> int:
        """How many tokens the queue holds, held ones included: what is on
        the edge, for the trace and for the report of what a run left."""
        with self._lock:
            return len(self.items)

    def released(self) -> list[Any]:
        """The tokens the consumer may take now, without taking them."""
        with self._lock:
            return list(self.items)[: self._released()]

    def clear(self) -> None:
        with self._lock:
            self.items.clear()
            self.tags.clear()

    def try_dequeue(self, n: int = 1) -> list[Any] | None:
        """Atomically check availability and dequeue *n* items.

        Returns the dequeued items, or ``None`` if insufficient tokens.
        """
        taken = self.try_dequeue_tagged(n)
        if taken is None:
            return None
        return [value for value, _tag in taken]

    def try_dequeue_tagged(self, n: int = 1) -> list[tuple[Any, int | None]] | None:
        """As :meth:`try_dequeue`, each value with its tag."""
        with self._lock:
            if self._released() < n:
                return None
            self._align()
            _taking(self, n)
            values = [self.items.popleft() for _ in range(n)]
            tags = [self.tags.popleft() for _ in range(n)]
            if self.clock is not None:
                self.clock.note()
        _log_taken(self, values, tags)
        return list(zip(values, tags))

    def tagged(self) -> list[tuple[Any, int | None]]:
        """Every token it holds, value and tag, head first."""
        with self._lock:
            self._align()
            return list(zip(self.items, self.tags))

    def load(self, tokens: list[tuple[Any, int | None]], last_tag: int | None = None) -> None:
        """Replace what it holds with *tokens* (a checkpoint being restored)."""
        with self._lock:
            self.items.clear()
            self.tags.clear()
            for value, tag in tokens:
                self.items.append(value)
                self.tags.append(tag)
            known = [tag for _value, tag in tokens if tag is not None]
            if last_tag is not None:
                known.append(last_tag)
            self.last_tag = max(known, default=None)

    def __repr__(self) -> str:
        return f"Queue({self.id!r}, len={self.size()})"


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

        # Its clock: the end of its last firing, as a tag. None until it has
        # fired, which reads as the start of the run.
        self.clock: int | None = None

        # The time of its firing while one is under way (see _atomic_firing).
        self.firing: _time_runtime.FiringTime | None = None
        # Whether its actions read different input ports, and the smallest
        # delay one of them declares; `build_plan` sets both.
        self.chooses = False
        self.min_delay = 0
        # Whether it chooses, or is a nested workflow in which an actor
        # does: asked again when `_ask_choices_again` says so.
        self.holds_chooser = False
        # The start of the action it waits with, when it chose by time and
        # something earlier can still arrive; and, on the wall clock, the tag
        # it asks to be asked again at. None: it does not wait.
        self.choice: int | None = None
        self.choice_wake: int | None = None
        # How many times in a row it asked to be asked again at once.
        self.choice_polls = 0
        # Its count of firings when it last had nothing to fire, for an actor
        # with no input: until it fires again it gives nothing. And how many
        # times an action of it was run, fired or not (`_run_action`).
        self.declined: int | None = None
        self.body_runs = 0
        # The step limit on the wall clock: the clock it last fired at with
        # the count of the run's waits then, and how many times it has fired
        # there (`execute_plan`).
        self.limit_at: tuple[int | None, int] | None = None
        self.limit_count = 0
        # Whether an actor that chooses by time read what this one can still
        # give (`_producer_bound`): the end of its next firing is then said
        # to the actors that choose (`_step_actor`).
        self.watched = False

        # When it ticks, for a timer (`@timer`); the runtime fires it.
        spec = getattr(meta, "timer", None)
        self.timer: _time_runtime.TimerSpec | None = (
            spec if isinstance(spec, _time_runtime.TimerSpec) else None
        )

        # Conversation history used for UI/debug overlays; only stateful agents
        # feed it back into subsequent requests.
        self.chat_history: list[dict[str, str]] = []

        # Transport session IDs for CLI backends with persistent server-side
        # conversations (for example, opencode --session).
        self.agent_cli_session_ids: dict[str, str] = {}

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
        # The run's clock, shared with every sub-plan: the start of the run
        # (`epoch`), and the time a token is released at (see RunClock).
        self.clock = _time_runtime.RunClock()
        # Called with the tag of the next wake when the run goes idle: it
        # will wait a second or more with nothing to fire. `run()` writes the
        # checkpoint there.
        self.on_idle: Callable[[int], None] | None = None
        # What its last `execute_plan` left: whether it fired or delivered
        # anything, and the earliest tag that something in it is still held
        # or busy until (not its timers: a tick to come keeps no firing
        # under way). A nested workflow reads both when its sub-plan returns.
        self.made_progress = False
        self.waiting_for: int | None = None
        # Whether an actor in it waited with a choice by time when its last
        # `execute_plan` returned: the firing of its workflow is not over.
        self.choosing = False
        # The plan it is nested in, and its actor there; None for the top.
        self.parent: tuple[FifoPlan, RuntimeActor] | None = None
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
        # Moved by `_ask_choices_again`: the actors that choose by time are
        # asked again, and no other.
        self._scheduler_choices_seq = 0
        self.workflow_output_handler: Callable[[str, Any, int | None], None] | None = None
        self._streamed_output_counts: dict[str, int] = {}

        # Shared context primitives
        self.context_store: dict[str, Any] = {}
        self.context_journal: list[dict[str, Any]] = []
        self.context_version: int = 0
        self.context_commit_seq: int = 0
        # The tag each path of the context was written at, and the writes
        # held for a later time: one object for the run (`_run_sub_plan`).
        self.context_time = _ctx_runtime.ContextTime()
        self._context_lock = threading.Lock()
        self.context_config: dict[str, Any] = {
            "mode": "scoped",
            "budget": 1200,
            "summarize": True,
            "resume_from": None,
        }
        # Context live writer (set by run())
        self.context_live_writer: _ContextLiveWriter | None = None

    @property
    def epoch(self) -> int | None:
        """The start of the run, as a tag: where every actor's clock starts,
        and the tag of a token that carries none. Fixed when the run begins
        (`_plan_epoch`), or taken from the run it resumes or replays."""
        return self.clock.epoch

    @epoch.setter
    def epoch(self, value: int | None) -> None:
        # The start of another run, taken over: the logical clock starts
        # there as well.
        self.clock.epoch = value
        self.clock.logical = value

    def fires_with_no_token(self) -> None:
        """Say that the firing on this thread is under way though it takes
        no token (see `_fires_with_no_token`)."""
        _fires_with_no_token(self)

    def notify_scheduler(self, *, progress: bool = False, choices: bool = False) -> None:
        """Wake the scheduler after completion or externally-visible queue progress."""

        with self._scheduler_condition:
            self._scheduler_wake_seq += 1
            if progress:
                self._scheduler_progress_seq += 1
            if choices:
                self._scheduler_choices_seq += 1
            self._scheduler_condition.notify_all()


# ═══════════════════════════════════════════════════════════════════════════
# Plan builder
# ═══════════════════════════════════════════════════════════════════════════


def build_plan(
    graph: WorkflowGraph,
    wf_def: WorkflowDef | None = None,
    clock: _time_runtime.RunClock | None = None,
) -> FifoPlan:
    """Convert a WorkflowGraph into a FifoPlan ready for execution.

    *clock* is the run's clock, handed to the plan of a nested workflow so
    that the whole run has one.
    """
    plan = FifoPlan(name=graph.name)
    if clock is not None:
        plan.clock = clock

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

    # 2. Wire connections → create queues
    for conn in graph.connections:
        src = conn.from_port
        tgt = conn.to_port

        # Resolve port names and actor names
        if isinstance(src, str):
            src_actor_name = ""
            src_port_name = src
        elif isinstance(src, ControlPortInstance):
            src_actor_name = src.control_name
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
            tgt_actor_name = tgt.control_name
            tgt_port_name = tgt.port_name
        elif isinstance(tgt, PortInstance):
            tgt_actor_name = tgt.actor_instance._wfpy_instance_name
            tgt_port_name = tgt.port_name
        else:
            raise ValueError(f"Invalid target: {tgt}")

        queue_id = (
            f"{src_actor_name or 'WF'}.{src_port_name}-->{tgt_actor_name or 'WF'}.{tgt_port_name}"
        )
        q = Queue(
            queue_id=queue_id,
            from_actor=src_actor_name,
            from_port=src_port_name,
            to_actor=tgt_actor_name,
            to_port=tgt_port_name,
        )
        q.after = conn.after
        q.clock = plan.clock
        if conn.after:
            plan.clock.timed = True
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
            if pd.direction == "out" or name.lower() in (
                "out",
                "output",
                "result",
                "report",
                "summary",
            ):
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
            sub_graph = _build_workflow_graph(ra.meta)
            sub_plan = build_plan(sub_graph, ra.meta, clock=plan.clock)
            _inherit_plan_config(plan, sub_plan)
            sub_plan.parent = (plan, ra)
            ra.sub_plan = sub_plan

    # A timer, or an action that declares a delay: from here something of the
    # run can be later than its clock (see RunClock.timed).
    for ra in plan.actors:
        if ra.timer is not None or any(
            adef.delay for adef in getattr(ra.meta, "actions", None) or ()
        ):
            plan.clock.timed = True

    # An actor whose actions do not all read the same input ports chooses
    # between them, and in a timed run it chooses by time (`_step_choice`).
    for ra in plan.actors:
        actions = getattr(ra.meta, "actions", None) or ()
        if ra.timer is not None or not actions or not isinstance(ra.meta, TaskMeta):
            continue
        ra.min_delay = min(
            _time_runtime.duration_us(adef.delay, f"{ra.name}.{adef.name}: delay")
            if adef.delay is not None
            else 0
            for adef in actions
        )
        # A task only. A tool, an agent or a viewer may carry actions too
        # (the decorator keeps those of its class), and fires by none of
        # them: it takes its inputs as its kind does, with its firing shown.
        if (
            _fires_by_actions(ra)
            and len({frozenset(_action_consumes(ra, adef)) for adef in actions}) > 1
        ):
            ra.chooses = True
            plan.clock.choosing = True
    for ra in plan.actors:
        ra.holds_chooser = ra.chooses or (
            ra.sub_plan is not None and any(inner.holds_chooser for inner in ra.sub_plan.actors)
        )

    return plan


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


def _declared_port_sources(wf_def: WorkflowDef) -> dict[str, dict[str, Any]]:
    """Where each declared workflow port is written, for "go to source".

    A function workflow declares its ports as the keys of
    ``@workflow(inputs={...}, outputs={...})``, located by parsing the
    decorator; a class workflow as its ``Ports`` entries. A port found in
    neither falls back to the declaration's first line.
    """
    import ast
    import inspect
    import textwrap

    sources: dict[str, dict[str, Any]] = {}
    for attr, pd in (wf_def.ports or {}).items():
        if pd.source_file and pd.source_line:
            sources[pd.name or attr] = {"file": pd.source_file, "line": pd.source_line}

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
            for key in keyword.value.keys:
                if isinstance(key, ast.Constant) and isinstance(key.value, str):
                    sources.setdefault(key.value, {"file": file, "line": start + key.lineno - 1})
    for name in (*wf_def.input_names, *wf_def.output_names):
        sources.setdefault(name, {"file": file, "line": start})
    return sources


def _build_workflow_graph(wf_def: WorkflowDef) -> WorkflowGraph:
    """Execute a @workflow builder function to produce its WorkflowGraph."""
    graph = WorkflowGraph(name=wf_def.name)
    graph.factory_name = wf_def.factory_name
    if wf_def.factory_name:
        graph.factory_builder = wf_def.builder_fn
    if wf_def.factory_parameters:
        graph.factory_parameters = copy.deepcopy(wf_def.factory_parameters)
    graph.input_names = dict(wf_def.input_names)
    graph.output_names = dict(wf_def.output_names)
    graph.port_sources = _declared_port_sources(wf_def)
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
                builder_fn()
            finally:
                try:
                    if sys_mod is not None:
                        sys_mod.setprofile(prev)
                except Exception:
                    pass
                _active_wf_builder_depth.reset(depth_token)
            if locals_snapshot:
                for name, val in locals_snapshot.items():
                    if not name or name.startswith("_"):
                        continue
                    try:
                        if hasattr(val, "_wfpy_meta") or hasattr(val, "_wfpy_workflow"):
                            graph.rename_actor_instance(val, name)
                    except Exception:
                        continue
        elif wf_def.cls is not None:
            # Class-based: look for connections attribute or a build() method
            connections = getattr(wf_def.cls, "connections", None)
            if connections is not None:
                for src_str, tgt_str in connections:
                    from wfpy.graph import connect

                    connect(src_str, tgt_str)
    return graph


# ═══════════════════════════════════════════════════════════════════════════
# ── Parallel-scheduler helpers ──────────────────────────────────────────────


def _timer_next(plan: FifoPlan, actor: RuntimeActor) -> int | None:
    """The tag of *actor*'s next tick; ``None`` when it may deliver no more."""
    spec = actor.timer
    assert spec is not None
    index = int(getattr(actor.instance, "_wfpy_timer_index", 0))
    tag = spec.tag(_plan_epoch(plan), index)
    return tag if plan.clock.may_tick(tag) else None


def _is_busy(plan: FifoPlan, actor: RuntimeActor) -> bool:
    """Whether *actor*'s last firing has not ended yet on the run's clock.

    A firing lasts from its start to its end, and the actor's clock is that
    end: until the run's clock reaches it the actor fires nothing, which is
    what makes a ``delay`` the time between two firings. A nested workflow is
    never busy as a whole (it is transparent to time, and the actors inside
    it are busy each for itself); an if or a loop ends only once its branch
    has, so its clock is never ahead.
    """
    if actor.clock is None or actor.kind in ("workflow", "control-if", "control-loop"):
        return False
    return not plan.clock.due(actor.clock)


def _has_timer(plan: FifoPlan) -> bool:
    return any(
        a.timer is not None or (a.sub_plan is not None and _has_timer(a.sub_plan))
        for a in plan.actors
    )


def _all_timers(plan: FifoPlan) -> Iterator[tuple[FifoPlan, RuntimeActor]]:
    """Every timer of *plan* and of the workflows nested in it, each with its
    plan, in the order of the workflow."""
    for actor in plan.actors:
        if actor.timer is not None:
            yield plan, actor
        elif actor.sub_plan is not None:
            yield from _all_timers(actor.sub_plan)


def _tick_to_give(plan: FifoPlan, actor: RuntimeActor) -> int | None:
    """The tag of the tick *actor* may give now; ``None``: none, or not yet.

    A tick is given once the run's clock has reached its tag. With
    ``activations`` the ticks of the run are also given in the order of their
    tags (and of the workflow, for two at the same time), however late they
    are and whichever worker comes first: the number says *which* ticks the
    run gives, and that cannot be left to a race, nor differ between a run
    that was on time and one that was late.
    """
    tag = _timer_next(plan, actor)
    clock = plan.clock
    if tag is None or not clock.due(tag):
        return None
    if clock.activations is not None:
        before = True
        for other_plan, other in clock.timers:
            if other is actor:
                before = False
                continue
            other_tag = _timer_next(other_plan, other)
            if other_tag is not None and (other_tag < tag or (before and other_tag == tag)):
                return None
    return tag


def _tick_due_inside(plan: FifoPlan) -> bool:
    """Whether a timer of *plan*, or of a workflow nested in it, may tick now."""
    for actor in plan.actors:
        if actor.timer is not None:
            if _tick_to_give(plan, actor) is not None:
                return True
        elif actor.sub_plan is not None and _tick_due_inside(actor.sub_plan):
            return True
    return False


def _check_timers(plan: FifoPlan) -> None:
    """Refuse what a run with a timer cannot do, before it starts.

    A timer inside an if or a loop: it is a source that runs for the whole
    run, and a branch or a body runs only while its if or its loop fires, so
    its ticks would pile up between two firings and an iteration would have
    no end. And, on the logical clock, a timer with no bound: the clock jumps
    from one tick to the next, and the run would never end.
    """

    def refuse_in_controls(inner: FifoPlan, path: str) -> None:
        for actor in inner.actors:
            name = f"{path}{actor.name}"
            holds = actor.timer is not None or (
                actor.sub_plan is not None and _has_timer(actor.sub_plan)
            )
            if holds and actor.scope_id != "scope:root":
                what = "a timer" if actor.timer is not None else "a workflow that has a timer"
                raise ValueError(
                    f"{name} is {what} inside an if or a loop. A timer runs for the whole "
                    "run: declare it outside, and connect its tick in."
                )
            if actor.sub_plan is not None:
                refuse_in_controls(actor.sub_plan, f"{name}/")

    plan.clock.timers = list(_all_timers(plan))
    if not plan.clock.timers:
        return
    refuse_in_controls(plan, "")
    if plan.clock.mode == "logical" and not plan.clock.bounded():
        raise ValueError(
            "a run on the logical clock jumps from one tick of its timers to the next, "
            "and would never end: give until= or activations="
        )


def _is_actor_maybe_ready(actor: RuntimeActor, plan: FifoPlan | None = None) -> bool:
    """Quick check: does this actor *potentially* have enough tokens to fire?

    This is a loose (may-false-positive) check so the parallel phase doesn't
    waste thread-pool submissions on actors that definitely can't fire yet.
    The precise readiness test happens inside ``_step_actor``.
    """
    if actor.kind.startswith("control-"):
        return False

    # A timer is ready when the run's clock has reached its next tick.
    if actor.timer is not None:
        return plan is None or _tick_to_give(plan, actor) is not None

    # Busy until its own clock: the firing before has not ended yet.
    if plan is not None and _is_busy(plan, actor):
        return False

    # A nested workflow whose firing is under way: its tokens are in its
    # sub-plan. Or one a timer inside is due to start.
    if actor.pending is not None:
        return True
    if actor.sub_plan is not None and plan is not None and _tick_due_inside(actor.sub_plan):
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

    # At least one input queue has a token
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
        if _is_actor_maybe_ready(actor, plan):
            ready.append(actor)
    return ready


def _waiting_scopes(plan: FifoPlan, active_scopes: set[str]) -> set[str]:
    """*active_scopes* and the scopes of every if or loop in them whose
    firing is under way (its branch or body waits for a later time)."""
    scopes = set(active_scopes)
    grown = True
    while grown:
        grown = False
        for actor in plan.actors:
            if (
                actor.pending is not None
                and actor.kind in ("control-if", "control-loop")
                and actor.scope_id in scopes
            ):
                inner = set(actor.pending.get("scopes") or ()) - scopes
                if inner:
                    scopes |= inner
                    grown = True
    return scopes


def _earliest(*tags: int | None) -> int | None:
    """The earliest of *tags*; ``None`` when none is given."""
    found = [tag for tag in tags if tag is not None]
    return min(found) if found else None


def _wakes(
    plan: FifoPlan,
    active_scopes: set[str],
    *,
    strict: bool = False,
) -> tuple[int | None, int | None, int | None, int | None]:
    """What runs in *active_scopes* waits for, each kind by its earliest tag.

    - *held*: a token held on a queue that one of its actors reads, or that
      leaves the workflow, and the clock of one of its actors that is busy.
      Later than the run's clock when it is read: once due it is no longer
      here.
    - *tick*: the next tick of one of its timers that is still to come.
    - *due*: a tick that a timer may give now. It stays here until its
      scheduler has given it.
    - *asked*: the time an actor that waits with a choice by time asked to be
      asked again at (`RuntimeActor.choice_wake`), while it is to come.

    And the same inside each workflow nested in it. A queue read in a scope
    that is not running is nobody's to wait for: its tokens are taken when
    its if or its loop runs. *strict*: only *active_scopes* themselves, for
    an if or a loop that asks whether its own branch or body still waits.

    A scheduler reads this **before** it asks its actors to fire, never
    after. The clock moves between two readings: asked after, something that
    came due in between is neither fired (it was not due yet) nor counted
    here (it is no longer to come), and the scheduler ends with it queued.
    """
    clock = plan.clock
    if not clock.timed:
        return None, None, None, None
    scopes = set(active_scopes) if strict else _waiting_scopes(plan, active_scopes)
    scope_of = plan.__dict__.get("_scope_of")
    if scope_of is None:
        scope_of = plan.__dict__["_scope_of"] = {a.name: a.scope_id for a in plan.actors}
    held: int | None = None
    tick: int | None = None
    due: int | None = None
    asked: int | None = None

    for queue in plan.all_queues:
        if queue.to_actor:
            if scope_of.get(queue.to_actor) not in scopes:
                continue
        elif strict:
            continue
        held = _earliest(held, queue.next_held())
    for actor in plan.actors:
        if actor.scope_id not in scopes:
            continue
        if actor.timer is not None:
            tag = _timer_next(plan, actor)
            if tag is None:
                continue
            if clock.due(tag):
                due = _earliest(due, tag)
            else:
                tick = _earliest(tick, tag)
        elif actor.kind == "workflow":
            if actor.sub_plan is not None:
                inner = _wakes(actor.sub_plan, {"scope:root"})
                held = _earliest(held, inner[0])
                tick = _earliest(tick, inner[1])
                due = _earliest(due, inner[2])
                asked = _earliest(asked, inner[3])
        elif _is_busy(plan, actor):
            held = _earliest(held, actor.clock)
        elif actor.choice_wake is not None and not clock.due(actor.choice_wake):
            # Once it is due it is waited for no more (the scheduler would
            # poll): `_due_choices` says so to the scheduler, once.
            asked = _earliest(asked, actor.choice_wake)
    return held, tick, due, asked


def _next_wake(
    plan: FifoPlan,
    active_scopes: set[str],
    *,
    strict: bool = False,
    timers: bool = True,
) -> int | None:
    """The earliest tag that what runs in *active_scopes* waits for, if any
    (see `_wakes`).

    *timers* ``False``: what is held or busy only, for a composite that asks
    whether its firing is under way (a tick to come starts a firing, and
    keeps none going).
    """
    held, tick, due, asked = _wakes(plan, active_scopes, strict=strict)
    return _earliest(held, asked, tick, due) if timers else _earliest(held, asked)


def _due_choices_inside(plan: FifoPlan, active_scopes: set[str]) -> Iterator[tuple[int, int]]:
    """Each actor in *active_scopes*, in an if or a loop that waits there or
    in a workflow nested there whose firing is under way, that waits with a
    choice by time and asked to be asked again by now: the actor (its
    identity) and the time it asked for."""
    clock = plan.clock
    scopes = _waiting_scopes(plan, active_scopes)
    for actor in plan.actors:
        if actor.scope_id not in scopes:
            continue
        if actor.sub_plan is not None:
            if actor.pending is not None:
                yield from _due_choices_inside(actor.sub_plan, {"scope:root"})
        else:
            wake = actor.choice_wake
            if wake is not None and clock.due(wake):
                yield id(actor), wake


def _due_choices(plan: FifoPlan, active_scopes: set[str], told: set[tuple[int, int]]) -> bool:
    """Whether an actor that waits with a choice by time asked to be asked
    again by now (`RuntimeActor.choice_wake`, on the wall clock).

    No event says that such a time has come, and it may come before a
    scheduler has seen it was waited for: each scheduler asks here, in every
    pass. What an actor it fires itself asked for is taken (said once, then
    the actor is asked again and says anew). What an actor inside a nested
    workflow asked for is that workflow's scheduler's to take, when the
    workflow is asked again: it is said here once (*told* holds what was
    said), and not in every pass until then, which would ask everything
    again without end. An actor in the branch of an if or the body of a loop
    that waits is asked when its if or its loop carries on, in a pass with
    nothing else to fire.
    """
    clock = plan.clock
    found = False
    inside: set[tuple[int, int]] = set()
    for actor in plan.actors:
        if actor.scope_id not in active_scopes:
            continue
        if actor.sub_plan is not None:
            if actor.pending is not None:
                inside.update(_due_choices_inside(actor.sub_plan, {"scope:root"}))
        elif actor.choice_wake is not None and clock.due(actor.choice_wake):
            # With the lock: the actor may be saying a new time just now.
            with clock.choice_lock:
                if actor.choice_wake is not None and clock.due(actor.choice_wake):
                    actor.choice_wake = None
                    found = True
    if inside - told:
        found = True
    told.clear()
    told.update(inside)
    return found


def _check_stop(plan: FifoPlan) -> None:
    """Raise :class:`RunStopped` when the run was asked to stop."""
    if plan.clock.stop.is_set():
        raise _time_runtime.RunStopped("the run was asked to stop")


def _streamed_output_path(plan: FifoPlan, port_name: str, value: Any, out_dir: Path) -> Any:
    """Materialize one streamed workflow output token when it is file-like."""

    port_desc = plan.wf_output_ports.get(port_name)
    if isinstance(value, Resource):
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
    index = plan._streamed_output_counts.get(port_name, 0)
    plan._streamed_output_counts[port_name] = index + 1
    if index == 0:
        dst = out_dir / f"{stem}{ext}"
    else:
        dst = out_dir / f"{stem}__{index}{ext}"
    _copy_file_safe(locator, str(dst))
    return str(dst)


def _stream_workflow_outputs(plan: FifoPlan, out_dir: Path) -> bool:
    """Drain workflow-level outputs to a parent handler as soon as tokens appear."""

    handler = plan.workflow_output_handler
    if handler is None:
        return False

    streamed = False
    for port_name, queues in plan.wf_output_queues.items():
        for queue in queues:
            while True:
                # This is the one reader of the queue, so the token it sees
                # at the head is the one it takes: what the token becomes
                # outside (a file is copied) is made before the lock is taken.
                head = queue.peek(1)
                if not head:
                    break
                value = _streamed_output_path(plan, port_name, head[0], out_dir)
                # In one piece for an actor that chooses by time: the token
                # is in the queue inside or in the one outside, never between.
                with plan.clock.choice_lock:
                    tokens = queue.try_dequeue_tagged(1)
                    if tokens is None:
                        break
                    _token, tag = tokens[0]
                    handler(port_name, value, _token_tag(plan, queue, tag))
                streamed = True
    return streamed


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
    moves_time: bool = True,
) -> dict[str, Any]:
    """Execute a FifoPlan using dataflow-parallel scheduling.

    When *max_workers* is ``None`` (the default), ready non-control actors
    execute concurrently via ``ThreadPoolExecutor`` (its default thread count,
    typically ``min(32, os.cpu_count()+4)``).  Set *max_workers=1* to restore
    the legacy sequential round-robin behaviour.  Control nodes (``if_`` /
    ``loop``) always run in a sequential phase before each parallel round.

    With nothing left to fire, the run's clock says whether something is
    still to come (a token held for a later tag, an actor busy, a timer): the
    plan then waits for it, or jumps to it on the logical clock, and goes on.
    *moves_time* is ``False`` for the plan of a nested workflow, which returns
    instead: time passes in one place, the scheduler of the top plan.

    Returns a dict mapping workflow output port names to their final values.
    """
    _plan_epoch(plan)
    plan.made_progress = False
    plan.waiting_for = None
    plan.choosing = False
    if moves_time:
        _check_timers(plan)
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

    try:
        with executor_ctx as executor:
            in_flight: dict[concurrent.futures.Future[Any], RuntimeActor] = {}
            running_actors: set[RuntimeActor] = set()
            blocked_until_progress: dict[RuntimeActor, tuple[int, int, int]] = {}
            # The progress count when each actor in flight was asked to fire.
            asked_at: dict[RuntimeActor, tuple[int, int, int]] = {}

            def _record_actor_fire(actor: RuntimeActor) -> None:
                nonlocal steps
                steps += 1
                plan.made_progress = True
                if plan.queue_trace:
                    plan.queue_trace.record_fire(plan, actor)
                if verbose:
                    logger.info(
                        "Step %d: %s fired (total fires: %d)",
                        steps,
                        actor.name,
                        actor.fire_count,
                    )
                clock = plan.clock
                if clock.timed and clock.mode == "wall":
                    _count_step_on_the_wall(plan, actor)
                elif steps > MAX_STEPS:
                    raise RuntimeError(
                        f"Exceeded {MAX_STEPS} steps — possible infinite loop. "
                        f"Last actor: {actor.name}"
                    )

            def _run_control_phase(waiting: bool) -> bool:
                """Step the ifs and loops: those whose firing is under way and
                waits for a later time (*waiting*), or the others."""
                control_fired = False
                for actor in plan.actors:
                    if not actor.kind.startswith("control-"):
                        continue
                    if bool(actor.pending and actor.pending.get("waiting")) != waiting:
                        continue
                    if plan.overlay_writer:
                        plan.overlay_writer.set_active_with_prefix(
                            actor, plan.overlay_path_prefix
                        )
                    fired = _step_actor(actor, plan, wdir, verbose, active_scopes)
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
                fired = _step_actor(actor, plan, wdir, verbose, set(active_scopes))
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

            timers = [a for a in plan.actors if a.timer is not None]

            def _give_ticks() -> bool:
                """Give the tick that is due of each timer of this plan.

                A tick takes no time to give: here, by the scheduler itself
                and in the order of the plan, and not through the workers,
                where a pool that is full would keep the ticks waiting behind
                a long firing. One a timer and a pass: a run that is late by
                many ticks still looks at its actors between two of them.
                """
                gave = False
                for actor in timers:
                    if _fire_one(actor):
                        gave = True
                return gave

            def _submit_ready_actors() -> bool:
                submitted = False
                for actor in _collect_ready_actors(plan, active_scopes):
                    if actor.timer is not None:
                        continue
                    if len(in_flight) >= worker_limit:
                        break
                    if actor in running_actors:
                        continue
                    # What it is held for: progress, time, and for an
                    # actor that chooses by time what `_ask_choices_again`
                    # said.
                    asked_now = (
                        plan._scheduler_progress_seq,
                        time_seq,
                        plan._scheduler_choices_seq if actor.holds_chooser else 0,
                    )
                    if blocked_until_progress.get(actor) == asked_now:
                        continue
                    asked_at[actor] = asked_now
                    future = executor.submit(_fire_one, actor)
                    in_flight[future] = actor
                    running_actors.add(actor)
                    future.add_done_callback(_wake_when_done)
                    submitted = True
                return submitted

            # The earliest tag still to come that the plan waits for (a
            # held token, a busy actor, a tick). When it changes, time has
            # released something (or something new is held): no event says
            # so, and an actor held until there is progress is asked again.
            # Time is counted beside progress (`time_seq`), and an actor is
            # held for the pair it was *asked* at: an answer that comes back
            # after the wait has ended ("nothing to fire", true when it was
            # given) is then no reason to hold the actor, which is asked
            # again. Only what is still to come is read: a tick that is due
            # and not given yet (one inside a nested workflow, which that
            # workflow gives when it is asked) would stay the earliest and
            # hide everything that comes due behind it; and the time a choice
            # asked to be asked again at changes at every asking.
            held_until: int | None = None
            time_seq = 0
            # What `_due_choices` said of the workflows nested here.
            told: set[tuple[int, int]] = set()
            # The step limit, on the logical clock and in a run that declares
            # no time: it counts the firings between two ticks. A jump of the
            # clock does not start the count again (a cycle with a delay
            # would then never end), and neither does a tick given while the
            # run never went quiet (a cycle with no delay beside a timer).
            # Only a timed run on the wall clock is ever idle, and its limit
            # is another (`_count_step_on_the_wall`, from `_record_actor_fire`).
            period = plan.clock.ticks
            went_quiet = True
            # The actors let go with a choice by time at this count of
            # activity that did not fire: not let go twice.
            let_go: set[int] = set()
            let_go_at = -1
            # The count of activity at which every choice that waits was
            # asked again, before one is let go.
            asked_again_at = -1

            while True:
                clock = plan.clock
                wake_seq = plan._scheduler_wake_seq
                if clock.ticks != period:
                    period = clock.ticks
                    if went_quiet:
                        steps = 0
                        went_quiet = False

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

                # What the plan still waits for, read before anything else of
                # the pass: before its outputs are taken and before its
                # actors are asked (see `_next_wake`). When nothing is in
                # flight the state moves only by what this pass does, and the
                # count of activity says whether it did anything, a composite
                # that gave the hand back included. The plan of a nested
                # workflow does not count its timers: a tick to come keeps no
                # firing going.
                timed = clock.timed
                seen = clock.activity
                held, tick, due_tick, choice_at = (
                    _wakes(plan, active_scopes) if timed else (None, None, None, None)
                )
                # A write to the shared context that waits for its time, as a
                # token does (those that are due land here). The run waits
                # for it, and its landing is time that has moved: an action
                # that looked at the context and gave nothing is asked again.
                # It is the run's, and keeps no nested workflow under way.
                context_at = _ctx_runtime.next_held(plan) if timed else None
                wake = _earliest(held, choice_at)
                if moves_time:
                    wake = _earliest(wake, tick, due_tick, context_at)
                coming = _earliest(held, tick, context_at)
                if coming != held_until:
                    held_until = coming
                    time_seq += 1
                if (
                    timed
                    and clock.choosing
                    and clock.mode == "wall"
                    and _due_choices(plan, active_scopes, told)
                ):
                    time_seq += 1

                streamed = _stream_workflow_outputs(plan, out_dir)
                if streamed:
                    plan.made_progress = True

                # Asked to stop: the firings in flight finish, nothing new
                # starts, and the run ends between two firings.
                stopping = clock.stop.is_set()
                if stopping and not in_flight:
                    _check_stop(plan)

                control_fired = False
                if not in_flight and not stopping:
                    control_fired = _run_control_phase(waiting=False)

                submitted = False
                if not stopping:
                    submitted = _give_ticks()
                    submitted = _submit_ready_actors() or submitted

                # An if or a loop whose firing waits for a later time carries
                # on last, once nothing else can fire: what is outside it
                # goes to the workers (and to the trace) first, and is not
                # fired one by one inside its branch.
                if not in_flight and not stopping and not control_fired and not submitted:
                    control_fired = _run_control_phase(waiting=True)

                # The run can become timed within a pass (an `At` is put):
                # what it waits for was not read, so the pass is not the last.
                moved = (
                    control_fired
                    or clock.timed != timed
                    or (timed and clock.activity != seen)
                )
                if moved:
                    plan.made_progress = True
                    streamed = _stream_workflow_outputs(plan, out_dir) or streamed

                if not in_flight:
                    if not moved and not submitted and not streamed:
                        # An actor waits with a choice by time, and nothing
                        # else can fire at this instant: nothing earlier
                        # comes that is not late already. The earliest goes
                        # (the first in the workflow, of two at one time),
                        # before time moves; what it gives may be earlier
                        # than what the others wait with, so they are asked
                        # again and not let go together.
                        if moves_time and clock.choosing and clock.timed:
                            if let_go_at != clock.activity:
                                let_go.clear()
                                let_go_at = clock.activity
                            waiting = [
                                choice
                                for choice in _waiting_choices(plan, active_scopes)
                                if id(choice[2]) not in let_go
                            ]
                            if waiting and asked_again_at != clock.activity:
                                # What each waits with may have been read
                                # while the run still moved (a firing that
                                # was only asked, a reading the run moved
                                # under), and nothing asked it again since.
                                # Each is asked once more against the run as
                                # it stands, and one is let go only if they
                                # still wait.
                                asked_again_at = clock.activity
                                time_seq += 1
                                continue
                            if waiting:
                                _start, _place, chooser = min(waiting, key=lambda c: c[:2])
                                let_go.add(id(chooser))
                                clock.release = (chooser, clock.activity)
                                time_seq += 1
                                continue
                            clock.release = None
                        # Quiet for the limit of steps only now: a choice let
                        # go is a firing to come, and two actors that let
                        # each other go for ever on a cycle with no delay
                        # must meet the limit, beside a timer too.
                        went_quiet = True
                        # Nothing can fire now. Something may later: a token
                        # held for a later tag, an actor busy, a timer. The
                        # run's clock says whether to go on, by a jump or by
                        # waiting; the plan of a nested workflow gives the
                        # hand back instead, and says what it waits for.
                        if moves_time and clock.proceed(wake, plan.on_idle):
                            time_seq += 1
                            let_go.clear()
                            continue
                        _check_stop(plan)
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
                            time_seq += 1
                            continue
                        plan.waiting_for = wake
                        plan.choosing = (
                            clock.choosing
                            and clock.timed
                            and _has_waiting_choice(plan, _waiting_scopes(plan, active_scopes))
                        )
                        break  # quiescence
                    continue

                # Firings are in flight: wait for one to end, or for the next
                # tag on the wall clock, whichever comes first.
                # What is still to come, the ticks of this plan's timers
                # included (it gives them itself, whoever moves time). A tick
                # that is due is given in this pass, or as soon as the one
                # before it is, which is an event.
                patience = _IN_FLIGHT_PATIENCE
                soon = _earliest(coming, choice_at)
                # Read again: a tick this pass gave was the one due when the
                # pass began, and the next one was not known then. One that
                # is due already (or whose turn came during the pass, another
                # plan having given the tick before it) is given in the next
                # pass, which comes at once (a run late by many ticks gives
                # them one a pass). One
                # that is due and is not this timer's to give yet (with
                # `activations` the ticks of the run go in the order of
                # their tags, and the one before it is another plan's) is
                # looked at again a little later, and not as fast as the
                # scheduler turns. A run that is stopping gives none.
                not_its_turn = False
                for timer_actor in () if stopping else timers:
                    tick_at = _timer_next(plan, timer_actor)
                    if (
                        tick_at is not None
                        and clock.due(tick_at)
                        and _tick_to_give(plan, timer_actor) is None
                    ):
                        not_its_turn = True
                        continue
                    soon = _earliest(soon, tick_at)
                if soon is not None and clock.mode == "wall":
                    patience = min(patience, max(0.001, (soon - clock.horizon()) / 1_000_000))
                if not_its_turn:
                    patience = min(patience, 0.01)
                # Woken by what was said since the pass began, and not
                # only since it ended: an actor may be told to be asked
                # again (`_ask_choices_again`) after the pass looked at it,
                # with no firing that ends to say so.
                with plan._scheduler_condition:
                    if plan._scheduler_wake_seq == wake_seq and not any(
                        future.done() for future in in_flight
                    ):
                        plan._scheduler_condition.wait_for(
                            lambda: plan._scheduler_wake_seq != wake_seq
                            or any(future.done() for future in in_flight),
                            timeout=patience,
                        )
    except BaseException:
        raise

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
            values.extend(q.released())
        outputs[port_name] = values if values else None

    return outputs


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
        for q in queues:
            q.enqueue(value, tag=_plan_epoch(plan))
            _record_edge_token(plan, q, value)


def _report_leftover_tokens(plan: FifoPlan) -> None:
    """Warn about tokens left in non-output queues."""
    for q in plan.all_queues:
        if q.total() > 0 and all(q not in qs for qs in plan.wf_output_queues.values()):
            logger.warning("Leftover tokens in queue %s: %d item(s)", q.id, q.total())
    # A write to the shared context that was still held: the run ended at its
    # `until` before the firing that made it had ended.
    for entry in plan.context_time.held:
        paths = sorted({str(op.get("path")) for op in entry.get("ops", ())})
        logger.warning(
            "Leftover write to the shared context, held for a time the run did not reach: %s",
            ", ".join(paths),
        )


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
    """Attempt to fire one action on the given actor. Returns True if fired."""
    fired = _step_actor_once(actor, plan, out_dir, verbose, active_scopes)
    if fired:
        # A firing changes the run whether it moves a token or not (it can
        # leave its actor busy, and nothing else): the schedulers that count
        # what moves must see it.
        plan.clock.note()
        if actor.watched:
            # An actor that chooses by time read what this one could still
            # give, and what it read is no longer so: the firing has ended,
            # with a token toward that actor or with none (a filter that
            # drops it). In its own plan the firing is progress, and every
            # actor is asked again. In another plan nothing says it, unless
            # a token crosses: said here, to the actors that choose.
            actor.watched = False
            _ask_choices_again(plan)
    return fired


def _step_actor_once(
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

    # The firing before has not ended yet on the run's clock.
    if _is_busy(plan, actor):
        return False

    journal = plan.journal
    actor.replayed = False
    if journal is not None and journal.replaying:
        if plan.clock.choosing:
            # Under way while its tokens move (see _atomic_firing).
            actor.firing = _time_runtime.FiringTime(_plan_epoch(plan), actor.clock, 0)
            actor.firing.under_way = True
        try:
            replayed = journal.replay_firing(plan, actor)
        finally:
            actor.firing = None
        if replayed is not None:
            actor.replayed = replayed
            if replayed and _measured_delay(actor):
                plan.clock.lived(actor.clock)
            if replayed and actor.timer is not None and plan.clock.activations == 0:
                # The last tick of the run, given again: said to the actors
                # that choose, as the live one is (`_step_timer`).
                _ask_choices_again(plan)
            return replayed

    context_version = plan.context_version
    bodies = actor.body_runs
    try:
        with _atomic_firing(actor, plan) as firing:
            fired = _dispatch_step(actor, plan, out_dir, verbose, active_scopes)
    except BaseException as exc:
        _note_failed_firing(exc, plan, actor)
        raise
    # A timer is read by its next tick, never by what it declined.
    if not fired and not actor.in_queues and actor.timer is None:
        # With no input and nothing to fire: what makes it fire again is
        # outside it (the shared context, a file), and is no cycle. The count
        # of the step limit starts again (`_count_step_on_the_wall`).
        actor.limit_at = None
        if actor.body_runs != bodies:
            # An action of it ran and gave nothing. What it read to decide
            # so may be the shared context, which another firing changes:
            # nothing says it will give nothing the next time.
            actor.declined = None
        elif actor.declined != actor.fire_count:
            # With no input, its schedule and its guards left it nothing to
            # fire. They read its own state, which only a firing of it
            # changes: it gives nothing until it has fired again (what a
            # choice by time reads, `_earliest_by_tokens`). An actor that
            # waited for it with a choice is asked again, in whichever plan
            # of the run it is.
            actor.declined = actor.fire_count
            _ask_choices_again(plan)
    if fired:
        # The clock moves before the journal reads the actor's state.
        actor.clock = firing.time.fix_end()
        if firing.time.delay is None:
            plan.clock.lived(actor.clock)
        if journal is not None:
            journal.record(
                plan,
                actor,
                firing.taken,
                firing.put,
                context_version,
                timing={
                    "start": firing.time.start,
                    "end": actor.clock,
                    "wall": firing.time.wall,
                },
                put_later=firing.put_later,
            )
    return fired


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
    if actor.timer is not None:
        return _step_timer(actor, plan)
    if actor.kind == "internal":
        return _step_internal(actor, out_dir, plan, verbose)
    elif actor.kind == "external":
        return _step_external(actor, out_dir, plan, verbose)
    elif actor.kind == "agent":
        return _step_agent(actor, out_dir, plan, verbose)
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


# ── Timers ───────────────────────────────────────────────────────────────


def _step_timer(actor: RuntimeActor, plan: FifoPlan) -> bool:
    """Emit *actor*'s next tick, when the run's clock has reached it.

    The tick is tagged with the time it stands for, not the time it is
    delivered at: a run that woke late, or resumed after hours, delivers the
    ticks it missed one after the other, each with its own tag, and what
    reads them reads how late they are.
    """
    # In one piece for an actor that chooses by time (`_producer_bound` reads
    # `_timer_next`): the tick is counted and on its queue, or neither. Taken
    # apart, the last tick of a run is counted, not yet put, and read as never
    # coming.
    with plan.clock.choice_lock:
        tag = _tick_to_give(plan, actor)
        if tag is None or not plan.clock.take_tick():
            return False
        spec = actor.timer
        assert spec is not None
        index = int(getattr(actor.instance, "_wfpy_timer_index", 0))
        firing = _time_runtime.current()
        if firing is not None:
            firing.take(tag)
            firing.delay = 0
        tick = _time_runtime.Tick(tag=tag, index=index, tz=spec.tz)
        for queues in actor.out_queues.values():
            for q in queues:
                q.enqueue(tick, tag=tag)
                _record_edge_token(plan, q, tick)
        actor.instance._wfpy_timer_index = index + 1
        actor.fire_count += 1
        spent = plan.clock.activations == 0
    if spent:
        # The last tick the run gives (`activations`): from here no timer of
        # any plan gives one, which changes what an actor that chooses by
        # time read of each of them, and no token says so in their plans.
        _ask_choices_again(plan)
    return True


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

    if actor.chooses:
        # Asked again: what it waited with is decided anew.
        actor.choice = None
        actor.choice_wake = None
        if plan.clock.timed and _chooses_between(actor, actions):
            return _step_choice(actor, actions, out_dir, plan, task_started)
        # As any other actor: under way from here (see _atomic_firing).
        actor.firing = _time_runtime.current()

    for adef in actions:
        fired, _result = _try_fire_action(actor, adef, out_dir, plan, verbose)
        if fired:
            actor.fire_count += 1
            duration_ms = int((time.perf_counter() - task_started) * 1000)
            print(
                f"[wfpy][task] {actor.name} finished: duration={duration_ms}ms",
                flush=True,
            )
            return True

    return False


# ── Choice by time ───────────────────────────────────────────────────────
#
# An actor whose actions read different input ports chooses between them. In
# a timed run it chooses by time: among its activated actions (allowed by the
# schedule, tokens there, guard true) the one whose firing would start
# earliest fires, and priority, then the order of declaration, decide between
# two that would start together. "Earliest" is safe only if no earlier token
# can still arrive on a port another action waits on, so the actor reads a
# bound for it (`_token_bound`) and waits while the bound is not later.
# docs/proposals/timed-tokens.md, "Choice by time".

# A tag no token ever has, and one every token is later than.
_NEVER = 1 << 62
_UNKNOWN = -(1 << 62)
# How many connections upstream one choice reads what can still arrive.
_LOOK_DEPTH = 100


def _later(tag: int, delay: int) -> int:
    """*tag* plus *delay*, which never comes if *tag* never does."""
    return _NEVER if tag >= _NEVER else tag + delay


def _chooses_between(actor: RuntimeActor, actions: list[ActionDef]) -> bool:
    """Whether *actions*, those the schedule allows now, read different ports.

    An action that reads a port nothing is connected to never fires, and is
    no alternative.
    """
    seen: frozenset[str] | None = None
    for adef in actions:
        consumes = _action_consumes(actor, adef)
        if any(not actor.in_queues.get(port) for port in consumes):
            continue
        ports = frozenset(consumes)
        if seen is None:
            seen = ports
        elif ports != seen:
            return True
    return False


class _Look:
    """One reading of what can still arrive, for one choice."""

    __slots__ = ("chooser", "stack", "budget", "measured", "past_measured")

    def __init__(self, chooser: RuntimeActor, past_measured: bool = False) -> None:
        self.chooser = chooser
        # Read as if every firing under way whose end is measured ended
        # late enough: what is left then waits for an event, not for time.
        self.past_measured = past_measured
        # The queues being looked behind: a cycle brings nothing by itself.
        self.stack: set[int] = set()
        # How much of the run one choice may read before it gives up and
        # waits for the instant to be quiet.
        self.budget = 5000
        # Whether a bound came from a firing under way whose end is measured:
        # that bound rises with the wall clock, and nothing says when.
        self.measured = False


def _token_bound(plan: FifoPlan, queue: Queue, index: int, look: _Look) -> int:
    """A tag that the token at *index* of *queue* is not before.

    Its own tag when the token is there, held or not. Else the earliest that
    what feeds the queue could put one, plus the latency of the connection.
    The queue is read again **after** what feeds it: a token moves one way,
    so read in that order it is seen where it was or where it went, and never
    passes between two readings.
    """
    there, tag = queue.tag_at(index)
    if there:
        return _token_tag(plan, queue, tag)
    key = id(queue)
    if key in look.stack:
        return _NEVER
    look.budget -= 1
    # Too far upstream (the reading is a recursion, a few frames an actor),
    # or too much of the run: not known, and the actor waits for the instant
    # to be quiet.
    if look.budget < 0 or len(look.stack) >= _LOOK_DEPTH:
        return _UNKNOWN
    look.stack.add(key)
    try:
        upstream = _producer_bound(plan, queue, look)
    finally:
        look.stack.discard(key)
    there, tag = queue.tag_at(index)
    if there:
        return _token_tag(plan, queue, tag)
    bound = _later(upstream, queue.after)
    # The tags of a queue never decrease.
    last = queue.last_tag
    return bound if last is None or bound >= last else last


def _producer_bound(plan: FifoPlan, queue: Queue, look: _Look) -> int:
    """The earliest tag that what feeds *queue* could give its next token,
    before the latency of the connection."""
    names = plan.__dict__.get("_actor_named")
    if names is None:
        names = plan.__dict__["_actor_named"] = {a.name: a for a in plan.actors}
    producer = names.get(queue.from_actor) if queue.from_actor else None

    if producer is None:
        # An input of the workflow. The top one was given before the run; a
        # nested one takes what its workflow is given in the plan around it.
        parent = plan.parent
        if parent is None:
            return _NEVER
        outer_plan, outer_actor = parent
        outer = outer_actor.in_queues.get(queue.from_port) or []
        return _token_bound(outer_plan, outer[0], 0, look) if outer else _NEVER

    if producer is look.chooser:
        # What its own firing causes cannot come before that firing.
        return _NEVER

    # Marked before it is read: it ends a firing, then looks at the mark
    # (`_step_actor`), so the reading is of the new state or the mark is seen.
    producer.watched = True

    if producer.timer is not None:
        tick = _timer_next(plan, producer)
        return _NEVER if tick is None else tick

    if producer.kind == "workflow" and producer.sub_plan is None:
        # An instance: what another run recorded, given once, at its clock.
        return _NEVER if producer.fire_count > 0 else _actor_clock(plan, producer)

    if producer.kind == "workflow" and producer.sub_plan is not None:
        # Transparent to time: what leaves it is what an actor inside put on
        # its output, with the tag it has.
        inner = producer.sub_plan
        bound = _NEVER
        for out_queue in inner.wf_output_queues.get(queue.from_port, []):
            bound = min(bound, _token_bound(inner, out_queue, 0, look))
        return bound

    if producer.kind in ("control-if", "control-loop"):
        return _control_bound(plan, producer, look)

    return _actor_bound(plan, producer, queue.from_port, look)


def _control_bound(plan: FifoPlan, control: RuntimeActor, look: _Look) -> int:
    """The earliest tag an if or a loop could put a token at.

    A firing under way started at ``pending["tag"]``, and puts nothing
    before. Else it starts at its clock, or at the token it waits for (its
    condition, what it iterates) when that is later.
    """
    port = "cond" if control.kind == "control-if" else "iter"
    arriving = _NEVER
    queues = control.in_queues.get(port) or []
    if queues:
        arriving = _token_bound(plan, queues[0], 0, look)
    pending = control.pending
    if pending is not None:
        return int(pending.get("tag") or _actor_clock(plan, control))
    clock = _actor_clock(plan, control)
    if control.kind == "control-loop" and control._control_initialized:
        return clock  # between two iterations
    record = control.control
    static = record is not None and (
        record.condition if control.kind == "control-if" else record.iterable
    ) is not None
    used = getattr(
        control,
        "_control_condition_used" if control.kind == "control-if" else "_control_iter_used",
        False,
    )
    if static and not used:
        return clock
    return max(clock, arriving)


def _actor_bound(plan: FifoPlan, producer: RuntimeActor, port: str, look: _Look) -> int:
    """The earliest end of a firing of *producer* that could put on *port*:
    one under way, or one that has not begun.

    Its inputs are read first, then the firing under way, then its clock
    (see `_token_bound` for the order).
    """
    by_tokens = _earliest_by_tokens(plan, producer, port, look)
    firing = producer.firing
    # One that has taken nothing yet is only being asked: it is read by its
    # tokens, as an actor that does not fire. The token it takes next is
    # still on its queue, or the count of activity moved under the reading.
    if firing is not None and firing.under_way:
        if firing.delay is None and firing.end is None:
            look.measured = True
            if look.past_measured:
                return _NEVER
        # Its next firing starts at the end of this one at the earliest.
        return firing.floor(producer.min_delay)
    clock = _actor_clock(plan, producer)
    if by_tokens >= _NEVER:
        return _NEVER
    return max(clock, by_tokens) + producer.min_delay


def _earliest_by_tokens(
    plan: FifoPlan, producer: RuntimeActor, port: str, look: _Look
) -> int:
    """The earliest start its tokens allow *producer* for a firing that puts
    on *port*: `_UNKNOWN` when it can fire with nothing, `_NEVER` when
    nothing can make it fire."""
    if not producer.in_queues:
        if producer.kind == "agent":
            # It fires out of its budget, and is not asked once that is spent.
            return _UNKNOWN if (producer.agent_fire_budget or 0) > 0 else _NEVER
        # No input: it fires by itself, until it has had nothing to fire.
        return _NEVER if producer.declined == producer.fire_count else _UNKNOWN
    actions = getattr(producer.meta, "actions", None)
    if actions and not _measured_delay(producer) and producer.kind in (
        "internal",
        "source",
        "streamblocks",
    ):
        earliest = _NEVER
        for adef in actions:
            if adef.produces is not None and port not in adef.produces:
                continue
            consumes = _action_consumes(producer, adef)
            if not consumes:
                return _UNKNOWN
            start = _UNKNOWN
            for name, count in consumes.items():
                queues = producer.in_queues.get(name) or []
                start = max(
                    start,
                    _token_bound(plan, queues[0], count - 1, look) if queues else _NEVER,
                )
            earliest = min(earliest, start)
        return earliest
    if producer.kind == "agent" and (producer.agent_fire_budget or 0) > 0:
        return _UNKNOWN
    # A tool, an agent: which of its inputs a firing needs is its own
    # affair, so the earliest of them stands for all.
    earliest = _NEVER
    for queues in producer.in_queues.values():
        if queues:
            earliest = min(earliest, _token_bound(plan, queues[0], 0, look))
    return earliest


# How many times one choice reads the run before it waits, when the run moved
# under each reading.
_CHOICE_READINGS = 3
# The shortest time (microseconds) after which an actor that waits with a
# choice on a firing under way asks to be asked again.
_CHOICE_POLL = 500

_Chosen = tuple[ActionDef, dict[str, int], dict[str, list[Any]], list[Any], int]


def _choose_by_time(
    actor: RuntimeActor,
    actions: list[ActionDef],
    plan: FifoPlan,
    excluded: set[str],
    released: bool,
) -> _Chosen | None:
    """The action *actor* fires now, with the tokens it takes and the start
    of its firing; ``None`` when it has none, or when it waits
    (``actor.choice`` then says with what).

    *released*: the top scheduler let it go, nothing else can fire at this
    instant, and what can still arrive is not read.

    Call with the run's ``choice_lock`` held.
    """
    clock = plan.clock
    own = _actor_clock(plan, actor)
    ready: list[tuple[int, int, ActionDef, dict[str, int], dict[str, list[Any]], list[Any]]] = []
    # An action that lacks tokens: its place, the start its tokens so far
    # give it, and what it lacks (the queue, and how many it needs there).
    lacking: list[tuple[int, int, list[tuple[str, Queue, int]]]] = []
    # Actions that read the same ports fire as they always did, the first
    # activated in their order: once one is found, the others that read the
    # same ports are no alternative to it, whatever their tokens' tags.
    settled: set[frozenset[str]] = set()
    for index, adef in enumerate(actions):
        if adef.name in excluded:
            continue
        consumes = _action_consumes(actor, adef)
        ports = frozenset(consumes)
        if ports in settled:
            continue
        start = own
        missing: list[tuple[str, Queue, int]] = []
        peeked: dict[str, list[Any]] = {}
        connected = True
        for port, count in consumes.items():
            queues = actor.in_queues.get(port) or []
            if not queues:
                connected = False
                break
            queue = queues[0]
            tags = queue.peek_tags(count)
            for tag in tags:
                start = max(start, _token_tag(plan, queue, tag))
            if len(tags) < count:
                missing.append((port, queue, count))
            else:
                peeked[port] = queue.peek(count)
        if not connected:
            continue
        if missing:
            lacking.append((index, start, missing))
            continue
        flat_args: list[Any] = []
        for port in consumes:
            flat_args.extend(peeked[port])
        if _guard_passes(actor, adef, flat_args):
            ready.append((start, index, adef, consumes, peeked, flat_args))
            settled.add(ports)
    if not ready:
        return None
    start, index, adef, consumes, peeked, flat_args = min(ready, key=lambda r: (r[0], r[1]))
    chosen = (adef, consumes, peeked, flat_args, start)
    if released:
        return chosen

    def earlier_than_chosen(look: _Look) -> int | None:
        """What keeps the chosen action waiting, if anything does: the
        earliest that the tokens another action lacks can arrive at (before
        that action's own clock is counted)."""
        arriving: int | None = None
        for other, other_start, missing in lacking:
            # Only a port the chosen action does not read is compared:
            # actions that read the same ports fire as they always did.
            if all(port in consumes for port, _queue, _count in missing):
                continue
            arrive = _UNKNOWN
            for _port, queue, count in missing:
                arrive = max(arrive, _token_bound(plan, queue, count - 1, look))
            bound = max(other_start, arrive)
            if bound < start or (bound == start and other < index):
                arriving = arrive if arriving is None else min(arriving, arrive)
        return arriving

    look = _Look(actor)
    arriving = earlier_than_chosen(look)
    if arriving is None:
        return chosen

    actor.choice = start
    if look.measured and clock.mode == "wall":
        # A firing under way whose end is measured: its bound rises with the
        # clock, and no event says when it has passed. When nothing else
        # keeps the action waiting, the actor asks to be asked again once
        # that bound has passed the start it waits with. The bound is taken
        # before the other action's own clock: that clock stands still, and
        # counted in it would have the actor asked again at once, for as
        # long as the two are level.
        if earlier_than_chosen(_Look(actor, past_measured=True)) is None:
            wait = start - arriving + 1
            if wait > _CHOICE_POLL:
                actor.choice_polls = 0
            else:
                # Level already, and it still waits (a bound that stands
                # still beside the one that rises): asked again a little
                # later each time, and not as fast as the scheduler turns.
                wait = min(_CHOICE_POLL << min(actor.choice_polls, 7), 50_000)
                actor.choice_polls += 1
            actor.choice_wake = clock.horizon() + wait
    return None


def _step_choice(
    actor: RuntimeActor,
    actions: list[ActionDef],
    out_dir: Path,
    plan: FifoPlan,
    task_started: float,
) -> bool:
    """Fire the action of *actor* that starts earliest, if nothing earlier
    can still arrive for another."""
    clock = plan.clock
    excluded: set[str] = set()
    # The top scheduler let it go at the quiet instant. It said so once, and
    # that holds for the whole of this asking while the run stays where it
    # was: an action that passes its guard and gives nothing (a poll) must
    # not use it up and leave the others waiting, with time moving on.
    released_at: int | None = None
    with clock.choice_lock:
        release = clock.release
        if release is not None and release[0] is actor:
            clock.release = None
            released_at = release[1]
    while True:
        with clock.choice_lock:
            chosen: _Chosen | None = None
            for _reading in range(_CHOICE_READINGS):
                actor.choice = None
                actor.choice_wake = None
                # What can still arrive is read from many places, and a
                # firing elsewhere moves tokens meanwhile. The count of
                # activity moves with every token put or taken (under the
                # lock of its queue): the same before and after, the reading
                # is of one moment, and only such a reading lets it fire.
                seen = clock.activity
                chosen = _choose_by_time(actor, actions, plan, excluded, released_at == seen)
                if chosen is None or clock.activity == seen:
                    break
            else:
                # The run moved under every reading: it waits, and is asked
                # again by what moved (or let go once nothing does).
                assert chosen is not None
                actor.choice = chosen[4]
                return False
            if chosen is None:
                return False
            adef, consumes, peeked, flat_args, _start = chosen
            # Under way before its tokens leave the queues, and with the lock
            # held: another choice reads it either as it was or as firing.
            firing = _time_runtime.current()
            if firing is not None:
                firing.under_way = True
            actor.firing = firing
            _take_inputs(actor, adef, consumes)
        fired, _result = _run_action(actor, adef, peeked, flat_args, out_dir, plan)
        if fired:
            actor.fire_count += 1
            actor.choice_polls = 0
            duration_ms = int((time.perf_counter() - task_started) * 1000)
            print(
                f"[wfpy][task] {actor.name} finished: duration={duration_ms}ms",
                flush=True,
            )
            return True
        # It passed its guard and did nothing (it takes no token): the next.
        excluded.add(adef.name)


def _has_waiting_choice(plan: FifoPlan, scopes: set[str]) -> bool:
    """Whether an actor in *scopes*, or in a workflow nested there whose
    firing is under way, waits with a choice by time."""
    for actor in plan.actors:
        if actor.scope_id not in scopes:
            continue
        if actor.choice is not None:
            return True
        if actor.sub_plan is not None and actor.pending is not None and actor.sub_plan.choosing:
            return True
    return False


def _waiting_choices(
    plan: FifoPlan, scopes: set[str], path: tuple[int, ...] = ()
) -> Iterator[tuple[int, tuple[int, ...], RuntimeActor]]:
    """Every actor that waits with a choice by time, in *scopes* and in the
    workflows nested there: the start it waits with, its place in the
    workflow, and the actor."""
    scopes = _waiting_scopes(plan, scopes)
    for place, actor in enumerate(plan.actors):
        if actor.scope_id not in scopes:
            continue
        if actor.choice is not None:
            yield actor.choice, (*path, place), actor
        elif actor.sub_plan is not None and actor.pending is not None:
            yield from _waiting_choices(actor.sub_plan, {"scope:root"}, (*path, place))


# ── Internal action execution (moved to _action_runtime.py) ────────────


# ── Control nodes ─────────────────────────────────────────────────────────


def _control_scopes(plan: FifoPlan, scope_id: str) -> set[str]:
    """Return a set containing scope_id and all descendant scopes."""
    scopes = {scope_id}
    added = True
    while added:
        added = False
        for scope in plan.scopes.values():
            if scope.parent_id in scopes and scope.id not in scopes:
                scopes.add(scope.id)
                added = True
    return scopes


def _token_tag(plan: FifoPlan, queue: Queue, tag: int | None) -> int:
    """The tag of a token taken from *queue*; one that carries none was there
    from the start of the run."""
    return _plan_epoch(plan) + queue.after if tag is None else tag


def _actor_clock(plan: FifoPlan, actor: RuntimeActor) -> int:
    """*actor*'s clock; the start of the run until it has fired."""
    return _plan_epoch(plan) if actor.clock is None else actor.clock


def _execute_scope_until_quiescence(
    plan: FifoPlan,
    out_dir: Path,
    verbose: bool,
    active_scopes: set[str],
    waiting_in: set[str] | None = None,
    control: RuntimeActor | None = None,
) -> tuple[bool, int | None]:
    """Run a restricted scheduler loop over active_scopes until nothing fires.

    Returns whether anything fired, and the earliest tag that something in
    the scopes *waiting_in* is still held or busy until (``None``: nothing
    is). That tag is read before the round in which nothing fired, and the
    round is taken as empty only if nothing moved under it either (inside a
    nested workflow, say): see :func:`_next_wake`.

    The step limit holds here as in `execute_plan`: a cycle with no delay in
    the branch of an if or the body of a loop is a cycle. On the wall clock
    of a timed run it is the same count on each actor. Else it is the count
    of the firings of one firing of *control* (one branch, one iteration),
    kept in its ``pending`` so that the waits of that firing do not start
    it again, as a jump of the clock does not at the top. A tick given since
    that firing was last here does start it again, as it does at the top: a
    firing that comes back had gone quiet, and work that a timer feeds into
    a branch (no timer stands inside one) is not a cycle for staying under
    way from one tick to the next. A cycle with no delay never leaves the
    loop below.
    """
    fired_any = False
    clock = plan.clock
    if control is not None and control.pending is not None:
        period = clock.ticks
        if control.pending.get("period") != period:
            control.pending["period"] = period
            control.pending["steps"] = 0
    while True:
        seen = clock.activity
        wake = (
            _next_wake(plan, waiting_in, strict=True, timers=False)
            if waiting_in and clock.timed
            else None
        )
        fired_this_round = False
        for actor in plan.actors:
            _check_stop(plan)
            # A tick is given by the scheduler of its plan, where the trace
            # has a step for it: never inside the firing of an if or a loop.
            if actor.timer is not None:
                continue
            fired = _step_actor(actor, plan, out_dir, verbose, active_scopes)
            if fired:
                fired_this_round = True
                fired_any = True
                if clock.timed and clock.mode == "wall":
                    _count_step_on_the_wall(plan, actor)
                elif control is not None and control.pending is not None:
                    steps = int(control.pending.get("steps") or 0) + 1
                    control.pending["steps"] = steps
                    if steps > MAX_STEPS:
                        raise RuntimeError(
                            f"Exceeded {MAX_STEPS} steps inside {control.name} — possible "
                            f"infinite loop. Last actor: {actor.name}"
                        )
        if not fired_this_round and (not clock.timed or clock.activity == seen):
            return fired_any, wake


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

    # In one piece for an actor that chooses by time and reads what an if can
    # still give (`_control_bound`): the condition is on its queue, or the
    # firing is marked, never neither.
    with plan.clock.choice_lock:
        # Determine if we can fire (need a condition token or static condition)
        cond_value: Any | None = None
        # An if is an actor like another: it starts at the tag of its
        # condition, or at its own clock when that is later.
        start = _actor_clock(plan, actor)
        cond_queues = actor.in_queues.get("cond", [])
        if cond_queues and cond_queues[0].size() >= 1:
            cond_value, cond_tag = cond_queues[0].dequeue_tagged()
            start = max(start, _token_tag(plan, cond_queues[0], cond_tag))
        else:
            used = getattr(actor, "_control_condition_used", False)
            if actor.control.condition is not None and not used:
                cond_value = actor.control.condition
                actor._control_condition_used = True  # type: ignore[attr-defined]

        if cond_value is None:
            return False
        cond_truthy = bool(cond_value)

        record = actor.control
        if cond_truthy:
            branch_scope = record.scopes.get("then")
        else:
            branch_scope = record.scopes.get("else")

        if branch_scope is None:
            return False

        # Execute branch subgraph to quiescence (root remains active)
        actor.pending = {
            "scopes": sorted(_control_scopes(plan, branch_scope)),
            "emit": cond_value,
            "tag": start,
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
    scopes = set(pending["scopes"])
    actor._control_running = True
    try:
        _fired, wake = _execute_scope_until_quiescence(
            plan,
            out_dir,
            verbose,
            base_scopes | scopes,
            scopes,
            actor,
        )
    finally:
        actor._control_running = False

    # Something in the branch or the body is held or busy until a later
    # time: the firing is not over. It stays under way (`waiting`), and the
    # run comes back here once its clock has moved. Only the top scheduler
    # moves the clock, so this one gives the hand back. What fired meanwhile
    # is seen by the scheduler through the clock's count of activity.
    if wake is not None or (plan.clock.choosing and _has_waiting_choice(plan, scopes)):
        if not pending.get("waiting"):
            pending["waiting"] = True
            plan.clock.note()
        return False

    # The firing ends when its branch or body does: at the latest clock among
    # the actors it ran, and not before its own start. (A checkpoint written
    # before tags has no start: the actor's clock stands for it.)
    end = max(
        [
            int(pending.get("tag") or _actor_clock(plan, actor)),
            *(a.clock for a in plan.actors if a.scope_id in scopes and a.clock is not None),
        ]
    )

    if actor.kind == "control-if":
        # Emit a token on out to signal completion (pass through cond)
        for q in actor.out_queues.get("out", []):
            q.enqueue(pending["emit"], tag=end)
            _record_edge_token(plan, q, pending["emit"])

    actor.clock = end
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
        # In one piece (see `_step_control_if`): what it iterates is on its
        # queue, or the loop is under way.
        with plan.clock.choice_lock:
            iter_queues = actor.in_queues.get("iter", [])
            iterable_value: Any | None = None
            if iter_queues and iter_queues[0].size() >= 1:
                iterable_value, iter_tag = iter_queues[0].dequeue_tagged()
                # The loop starts at the tag of what it iterates, or at its
                # own clock when that is later; each iteration then starts
                # where the one before it ended.
                actor.clock = max(
                    _actor_clock(plan, actor), _token_tag(plan, iter_queues[0], iter_tag)
                )
            else:
                used = getattr(actor, "_control_iter_used", False)
                if record.iterable is not None and not used:
                    iterable_value = record.iterable
                    actor._control_iter_used = True  # type: ignore[attr-defined]

            if iterable_value is None:
                return False
            try:
                actor._loop_iter = iter(iterable_value)  # type: ignore[attr-defined]
            except TypeError:
                return False
            # The iterator itself cannot be saved; what it iterates and how
            # far it got can, and rebuild it.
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
        for q in actor.out_queues.get("out", []):
            q.enqueue(None, tag=_actor_clock(plan, actor))
            _record_edge_token(plan, q, None)
        actor._control_initialized = False
        for attr in ("_loop_iter", "_loop_source", "_loop_index"):
            if hasattr(actor, attr):
                delattr(actor, attr)
        actor.fire_count += 1
        return True
    actor._loop_index = getattr(actor, "_loop_index", 0) + 1  # type: ignore[attr-defined]

    # Enqueue item to loop.item port
    start = _actor_clock(plan, actor)
    for q in actor.out_queues.get("item", []):
        q.enqueue(item, tag=start)
        _record_edge_token(plan, q, item)

    # Execute loop body subgraph to quiescence (root remains active)
    body_scope = record.scopes.get("body")
    if body_scope:
        actor.pending = {
            "scopes": sorted(_control_scopes(plan, body_scope)),
            "tag": start,
        }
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
    # It is given the whole view: its firing starts no earlier than the
    # latest of what the view shows was written.
    _ctx_runtime.read_at(_ctx_runtime.view_tag(plan, policy))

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
        # Under way before the budget says that it is spent: an actor that
        # chooses by time reads one or the other.
        _fires_with_no_token(plan)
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
    output_names = ", ".join(meta.output_ports)
    # The provider is the HTTP transport's; the usage summary at the end of
    # the firing reads it for a cost that an OpenRouter reply did not carry.
    provider, _ = _resolve_provider_model(agent_spec)
    runs_through = _agent_cli_runtime._agent_start_summary(agent_spec, plan.options)
    print(
        f"[wfpy][agent] {actor.name} ({meta.name}) start: "
        f"{runs_through}, "
        f"timeout={agent_spec.timeout_ms}ms, outputs=[{output_names}]"
    )
    for port_name_fi, fi_meta in file_inputs.items():
        size_str = _format_bytes(fi_meta["sizeBytes"])
        trunc = " (truncated for payload)" if fi_meta.get("truncated") else ""
        print(f"[wfpy][agent] {actor.name}.{port_name_fi}: {size_str}{trunc}")

    # Resolve prior history for stateful agents
    prior_history = actor.chat_history if agent_spec.stateful else None
    # The messages before this firing, held so that `--agent-debug` writes
    # only the ones it adds (held, not their ids: a message trimmed away and
    # freed would give its id to a new one).
    history_before_firing = list(actor.chat_history)
    transport_mode = _normalize_agent_transport(agent_spec)
    is_opencode_cli = transport_mode in {"opencode-cli", "opencode-acp"}
    opencode_session_id = ""
    if is_opencode_cli and agent_spec.stateful:
        opencode_session_id = str(actor.agent_cli_session_ids.get("opencode") or "").strip()
    # An OpenCode CLI session holds the conversation. An ACP session does only
    # when the agent can load it: the history goes along, and `_invoke_agent`
    # sends it only to a new session.
    prior_history_for_request = prior_history
    if transport_mode == "opencode-cli" and opencode_session_id:
        prior_history_for_request = None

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
                    "cliToolsMode": _normalize_cli_tools_mode(agent_spec, plan.options),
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
    _registry_path = plan.options.get("agent_tool_registry")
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
    if str(agent_spec.cli_tools_mode or "").strip().lower() in ("native", "wfpy-none", "none", "disabled", "off", "on", "enabled"):
        agent_options["agent_cli_tools_mode"] = agent_spec.cli_tools_mode
    agent_cli_tools_mode = _normalize_cli_tools_mode(agent_spec, agent_options)
    if agent_cli_tools_mode == "native" and not agent_options.get("agent_cli_opencode_native_args"):
        agent_options["agent_cli_opencode_native_args"] = "--dangerously-skip-permissions"

    # Inject workflow @config env so agent subprocesses (bash/bisheng/validation scripts)
    # inherit CANN_HOME, LD_LIBRARY_PATH, etc.
    if plan.env:
        agent_options.setdefault("_wf_env", {})
        agent_options["_wf_env"] = {**agent_options["_wf_env"], **plan.env}

    # Live event sink: when a run event stream is active, agents publish their message
    # deltas / tool calls to it (tagged with this instance) for read-only observers (IDE).
    if plan.event_stream is not None:
        def _publish_agent_event(
            event: dict[str, Any],
            _stream: Any = plan.event_stream,
            _instance: str = actor.name,
        ) -> None:
            _stream.publish({"instance": _instance, **event})
        agent_options["_wf_event_publish"] = _publish_agent_event

    # Human-in-the-loop: when this agent may pause to ask the user, inject the
    # actor-scoped elicitation closure (mirrors _wf_event_publish above). It is
    # invoked by the builtin ``ask_user`` tool inside _invoke_agent.
    if getattr(agent_spec, "ask_user", False):
        from wfpy._elicitation_runtime import build_elicit_closure

        agent_options["_wf_elicit"] = build_elicit_closure(
            plan.options,
            agent_name=actor.name,
            model=agent_spec.model or "",
            event_publish=agent_options.get("_wf_event_publish"),
        )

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

    def _invoke_agent_with_timing(*args: Any, **kwargs: Any) -> tuple[str, list[ChatMessage], Exception | None, dict[str, Any]]:
        started = time.perf_counter()
        response_text_local, firing_messages_local, agent_error_local, debug_meta_local = _invoke_agent(
            *args, **kwargs
        )
        debug_meta_local["replyTimeMs"] = int((time.perf_counter() - started) * 1000)
        return response_text_local, firing_messages_local, agent_error_local, debug_meta_local

    # ── Collect validators for ACP mode ──────────────────────────────────
    _lsp_configs = _get_effective_lsp_configs(agent_spec)
    _has_validators = bool(_lsp_configs) or bool(agent_spec.output_validators)
    _max_val_attempts = _max_validator_attempts(agent_spec) if _has_validators else 0
    
    # Build agent input file path map for {input_<Port>} validator substitution
    _agent_input_paths: dict[str, str] = {}
    for _port_name, _fi_meta in file_inputs.items():
        _path = _fi_meta.get("path") if isinstance(_fi_meta, dict) else None
        if _path and isinstance(_path, str) and os.path.isfile(_path):
            _agent_input_paths[_port_name] = _path
    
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
    _attach_agent_response_meta(firing_messages, response_debug_meta)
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
        print(
            f"[wfpy][agent] {actor.name} FAILED on fire #{actor.fire_count} "
            f"after {_err_nr} API request(s): {agent_error}"
        )
        raise agent_error

    print(
        f"[wfpy][agent] {actor.name} finished: reply_time={response_debug_meta.get('replyTimeMs', 0)}ms"
    )

    normalized_response_text = _normalize_agent_response_text(response_text, meta.output_ports)
    if normalized_response_text is not None and normalized_response_text != response_text:
        response_text = normalized_response_text
        response_debug_meta["responseNormalized"] = True

    _record_agent_chat_history(
        actor,
        agent_spec,
        firing_messages,
        verbose=verbose,
    )

    # Parse structured outputs (with repair re-prompts)
    parse_error: Exception | None = None
    parsed_outputs: dict[str, Any] = {}
    required_output_ports = {
        port_name
        for port_name, pd in meta.output_ports.items()
        if actor.out_queues.get(port_name) or not _is_resource_type(pd.port_type)
    }
    for _repair_attempt in range(AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS + 1):
        try:
            parsed_outputs = _parse_agent_outputs(
                response_text,
                meta.output_ports,
                required_ports=required_output_ports,
            )
            parse_error = None
            break
        except (ValueError, json.JSONDecodeError) as exc:
            parse_error = exc
            # Fallback: only plain-text single-file outputs bypass parse repair.
            if _single_output_plain_text_fallback_allowed(meta.output_ports):
                single_port = next(iter(meta.output_ports))
                parsed_outputs = {single_port: response_text}
                parse_error = None
                break
            # Re-prompt the LLM to fix its output format
            if _repair_attempt < AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS:
                repair_prompt = _build_agent_repair_prompt(response_text, meta.output_ports, exc)
                print(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output parse failed, "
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
                _attach_agent_response_meta(repair_msgs, repair_debug_meta)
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
    if parse_error is not None:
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
    _agent_out_dir = out_dir
    _run_out = plan.options.get("agent_debug_dir")
    if _run_out:
        _agent_out_dir = Path(_run_out) / "work"
        _agent_out_dir.mkdir(parents=True, exist_ok=True)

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
            if not _has_empty_file_outputs(materialized, meta.output_ports):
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
            _attach_agent_response_meta(repair_msgs, repair_debug_meta)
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
            except (ValueError, json.JSONDecodeError):
                if _single_output_plain_text_fallback_allowed(meta.output_ports):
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
                    "delivering best-effort output. Errors:\n%s",
                    actor.name,
                    _val_attempt + 1,
                    error_summary,
                )
                break
            
            # For ACP mode, send a message to the agent to fix (safety net)
            if is_opencode_cli and opencode_session_id:
                error_summary = "\n".join(
                    f"  [{e['port']}] {str(e.get('stderr') or e.get('cmd') or 'validator reported failure')[:500]}"
                    for e in val_errors
                )
                repair_prompt = (
                    f"Validation failed with errors:\n{error_summary}\n\n"
                    f"Please fix the output and re-validate. "
                    f"This is attempt {_val_attempt + 1} of {_max_val_attempts}."
                )
                print(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output validation failed (safety net), "
                    f"sending fix message (attempt {_val_attempt + 1})"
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
                _attach_agent_response_meta(repair_msgs, repair_debug_meta)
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
                except (ValueError, json.JSONDecodeError):
                    if _single_output_plain_text_fallback_allowed(meta.output_ports):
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
                print(
                    f"[wfpy][agent] {actor.name} ({meta.name}) output validation failed, "
                    f"re-prompting (attempt {_val_attempt + 1})"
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
                _attach_agent_response_meta(repair_msgs, repair_debug_meta)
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
                except (ValueError, json.JSONDecodeError):
                    if _single_output_plain_text_fallback_allowed(meta.output_ports):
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
                out_file = (
                    _agent_out_dir
                    / f"{actor.name}__{port_name}__{actor.fire_count}{pd.ext or '.txt'}"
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
    for port_name in meta.output_ports:
        output_val = materialized.get(port_name)
        if output_val is None:
            continue
        for q in actor.out_queues.get(port_name, []):
            q.enqueue(output_val)
            _record_edge_token(plan, q, output_val)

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
                    "cliToolsMode": _normalize_cli_tools_mode(agent_spec, plan.options),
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
    print(
        f"[wfpy][agent] {actor.name} step finished: total_duration={agent_step_duration_ms}ms",
        flush=True,
    )

    actor.fire_count += 1
    return True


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

    # A firing starts with a token on each input, or with a tick of a timer
    # inside (which nothing outside has to ask for).
    ticking = _tick_due_inside(sub_plan)

    # A workflow with no inputs is a closed program: its one firing runs it to
    # quiescence, and another would find nothing left to do yet count as
    # progress, so the run around it would never end.
    if not actor.in_queues and actor.fire_count > 0 and actor.pending is None and not ticking:
        return False

    # A firing under way has its tokens in the sub-plan already, which
    # carries on from where it stopped. One a failure interrupted ends before
    # the next tokens go in, as it always did. One in which something is held
    # or busy until a later time takes them as they come: a nested workflow
    # is transparent to time, and what is inside it runs as it would laid
    # flat in the workflow around (a slow actor inside does not keep the
    # others inside from their inputs).
    fed = False
    started = actor.pending is None
    if actor.in_queues:
        if actor.pending is None or actor.pending.get("waiting"):
            fed = _feed_sub_plan(actor, sub_plan, parent_plan)
    elif started and actor.fire_count == 0:
        # A workflow with no inputs: its first firing asks for no token.
        fed = True
    if started:
        if not fed and not ticking:
            return False
        actor.pending = {"subPlan": True}

    return _run_sub_plan(
        actor, sub_plan, parent_plan, out_dir, verbose, fed=fed, for_a_tick=started and not fed
    )


def _feed_sub_plan(actor: RuntimeActor, sub_plan: FifoPlan, parent_plan: FifoPlan) -> bool:
    """Move one token per input port into the sub-plan, if each has one."""
    for port_name in actor.in_queues:
        queues = actor.in_queues[port_name]
        if not queues or queues[0].size() < 1:
            return False

    # In one piece for an actor that chooses by time (see
    # `_stream_workflow_outputs`).
    with parent_plan.clock.choice_lock:
        return _move_into_sub_plan(actor, sub_plan, parent_plan)


def _move_into_sub_plan(actor: RuntimeActor, sub_plan: FifoPlan, parent_plan: FifoPlan) -> bool:
    for port_name in actor.in_queues:
        q = actor.in_queues[port_name][0]
        # A nested workflow is transparent to time: each token goes in with
        # the tag it has, and the actors inside apply the rule themselves.
        token, raw_tag = q.dequeue_tagged()
        tag = _token_tag(parent_plan, q, raw_tag)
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
        sub_queues = sub_plan.wf_input_queues.get(port_name, [])
        for sq in sub_queues:
            sq.enqueue(token, tag=tag)
            _record_edge_token(sub_plan, sq, token)
    return True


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
    fed: bool = False,
    for_a_tick: bool = False,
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

    # Its outputs are copied beside its siblings': name them for this
    # instance and firing, as a tool's outputs are.
    sub_plan.output_name_prefix = f"{actor.name}__"
    sub_plan.output_name_suffix = f"__{actor.fire_count}"

    sub_plan.overlay_writer = parent_plan.overlay_writer
    sub_plan.journal = parent_plan.journal
    sub_plan.overlay_path_prefix = [*parent_plan.overlay_path_prefix, actor.name]
    sub_plan.agent_context_writer = parent_plan.agent_context_writer
    sub_plan.context_store = parent_plan.context_store
    sub_plan.context_journal = parent_plan.context_journal
    sub_plan.context_version = parent_plan.context_version
    sub_plan.context_commit_seq = parent_plan.context_commit_seq
    sub_plan._context_lock = parent_plan._context_lock
    sub_plan.context_time = parent_plan.context_time
    sub_plan.context_config = parent_plan.context_config
    sub_plan.context_live_writer = parent_plan.context_live_writer

    def _forward_streamed_output(port_name: str, token: Any, tag: int | None) -> None:
        forwarded = False
        for parent_q in actor.out_queues.get(port_name, []):
            with parent_plan._parallel_lock:
                parent_q.enqueue(token, tag=tag)
                _record_edge_token(parent_plan, parent_q, token)
            forwarded = True
        if forwarded:
            parent_plan.notify_scheduler(progress=True)

    previous_output_handler = sub_plan.workflow_output_handler
    previous_streamed_counts = sub_plan._streamed_output_counts
    sub_plan.workflow_output_handler = _forward_streamed_output
    # How many files each output port has given in this firing, which names
    # the next one. Kept with the firing: one that waits comes back here.
    assert actor.pending is not None
    sub_plan._streamed_output_counts = actor.pending.setdefault("streamed", {})

    # Execute the sub-plan recursively. Workflow output tokens are forwarded to
    # the parent as soon as they reach child workflow output queues.
    try:
        sub_outputs = execute_plan(
            sub_plan,
            max_workers=parent_plan.max_workers,
            out_dir=out_dir,
            work_dir=sub_work_dir,
            verbose=verbose,
            report_leftovers=False,
            moves_time=False,
        )
    finally:
        sub_plan.workflow_output_handler = previous_output_handler
        sub_plan._streamed_output_counts = previous_streamed_counts

    # Transparent to time as it is, a nested workflow still has to say when
    # it ended: an if or a loop that holds one ends when its branch does, and
    # reads the clocks of the actors it ran. Its clock is the latest among the
    # actors inside it.
    inner = [a.clock for a in sub_plan.actors if a.clock is not None]
    if inner:
        actor.clock = max([*inner, _actor_clock(parent_plan, actor)])

    # Something inside is held or busy until a later time: the firing is not
    # over. It stays under way, and the run comes back here once its clock
    # has moved; what the sub-plan has delivered so far has gone to the
    # parent already. The sub-plan read that tag before its last look at its
    # actors (see `_next_wake`). Says whether this call moved anything, so
    # that the scheduler around asks the others again and the trace has a
    # step for what fired inside.
    moved = fed or sub_plan.made_progress
    if sub_plan.waiting_for is not None or sub_plan.choosing:
        assert actor.pending is not None
        actor.pending["waiting"] = True
        return moved

    # Started for a tick that another timer of the run was given first (the
    # ticks of a run with `activations` go in the order of their tags):
    # nothing fired, and this was no firing.
    if for_a_tick and not moved:
        actor.pending = None
        return False

    # Forward any fallback returned outputs. In the streaming path these are
    # usually empty because child workflow output queues have already drained.
    for port_name, value in sub_outputs.items():
        if value is None:
            continue
        tokens = value if isinstance(value, list) else [value]
        for token in tokens:
            for parent_q in actor.out_queues.get(port_name, []):
                with parent_plan._parallel_lock:
                    parent_q.enqueue(token)
                    _record_edge_token(parent_plan, parent_q, token)

    actor.pending = None
    actor.fire_count += 1
    return True


def _step_workflow_instance(
    actor: RuntimeActor,
    parent_plan: FifoPlan,
    recorded: Any,
) -> bool:
    """Fire a workflow instance: a source of the outputs its run recorded, once."""
    if actor.fire_count > 0:
        return False
    # What another run recorded is there from the start of this one.
    start = _actor_clock(parent_plan, actor)
    for port_name, tokens in recorded.outputs.items():
        for token in tokens:
            for parent_q in actor.out_queues.get(port_name, []):
                with parent_plan._parallel_lock:
                    parent_q.enqueue(token, tag=start)
                    _record_edge_token(parent_plan, parent_q, token)
    actor.fire_count += 1
    return True


# ── Viewer (sink) actors ─────────────────────────────────────────────────


def _step_viewer(actor: RuntimeActor, plan: FifoPlan, verbose: bool) -> bool:
    """Consume tokens from viewer inputs (sink — no output)."""
    fired = False
    for port_name, queues in actor.in_queues.items():
        for q in queues:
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


def _replay_from_step(plan: FifoPlan, workflow_name: str, source: Path, step: int) -> Any:
    """Load the firings *source*'s run had completed by *step* for replay.

    Returns the inputs that run started from: this one starts from them too.
    """
    run_dir = source.expanduser().resolve()
    if run_dir.is_file():
        run_dir = run_dir.parent
    if step < 0:
        raise ValueError(f"at_step must be 0 or more, not {step}")
    header, entries = _journal_runtime.load_journal(run_dir)
    if header.get("workflowName") != workflow_name:
        raise ValueError(
            f"{run_dir} is a run of {header.get('workflowName')!r}, not {workflow_name!r}"
        )
    if header.get("graph") != _checkpoint_runtime.graph_fingerprint(plan):
        raise ValueError(
            f"{run_dir}: the workflow's graph changed since the run (its actors, their "
            "kinds or its connections). An action's code can change before a resume; "
            "its wiring cannot."
        )
    if "inputs" not in header:
        reason = header.get("inputsNotSaved") or (
            f"it was itself resumed from {header.get('resumedFrom')!r}; resume at a step "
            "of that run instead"
            if header.get("resumedFrom")
            else "its inputs were not recorded"
        )
        raise ValueError(f"{run_dir} cannot be resumed at a step: {reason}")
    if plan.journal is None:
        raise ValueError("run(at_step=...) needs the queue trace (queue_trace=True)")
    plan.journal.load_replay(_journal_runtime.entries_at_step(run_dir, step, entries))
    # The replayed firings carry the tags they had, so the run starts at the
    # time that run did. A journal written before tags names none: this run's
    # own start stands for it.
    if isinstance(header.get("start"), int):
        plan.epoch = header["start"]
    if header.get("clock") in _time_runtime.RunClock.MODES:
        plan.clock.mode = header["clock"]
    if isinstance(header.get("until"), int):
        plan.clock.until = header["until"]
        # As in `run`: a run told where to end is a timed one.
        plan.clock.timed = True
    if isinstance(header.get("activations"), int):
        plan.clock.activations = header["activations"]
    return _checkpoint_runtime.decode(header["inputs"]) or None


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
    clock: str | None = None,
    until: datetime | timedelta | None = None,
    activations: int | None = None,
    stop: threading.Event | None = None,
    context_seed: dict[str, Any] | None = None,
    elicitation_handler: Any = None,
    interactive: bool | None = None,
    elicit_timeout_ms: int = 600_000,
    elicit_default: str | None = None,
    elicit_require: bool = False,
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
            ``run.wf-checkpoint.json``). The plan is built from the current
            source, the run's state is restored into it, and the run carries on
            from where it stopped; takes no *inputs*.
        at_step: With *resume_from*: carry on from this step of that run's queue
            trace (the step the IDE's stepper shows), rather than from where
            it stopped. The run starts again from that run's inputs, and the
            firings the run had completed by the step are replayed from its
            journal instead of run.
        clock: ``"wall"`` (the default) or ``"logical"``. A token is held
            until the run's clock reaches its tag, so a ``delay`` or an
            ``after`` is a wait. On the wall clock the run waits for real; on
            the logical clock the clock jumps to the next tag when nothing
            can fire, and the run takes only the time of its firings. A run
            that resumes another keeps that run's clock unless told.
        until: The clock of the run stops at this time. What is tagged at or
            before it is delivered; what is tagged later is not, and stays
            where it is; the tick due at that very time is not given. A
            ``datetime`` that names its time zone, or a duration from the
            start of the run (``days(30)``).
        activations: How many ticks the run's timers deliver, all together.
            The run ends once what the last one started has finished.
        stop: An event another thread sets to ask the run to stop. The
            firings in flight finish, nothing new starts, the checkpoint is
            written, and the run raises :class:`~wfpy.RunStopped`;
            ``resume_from`` carries on from there.
        context_seed: Optional initial context seed object.

    Returns:
        A dict of output port name → list of output values.

    Example::

        from wfpy import run

        outputs = run(my_pipeline, inputs={"Input": 42})
        print(outputs["Output"])
    """
    wf_def: WorkflowDef | None = getattr(target, "_wfpy_workflow", None)
    if wf_def is None:
        raise TypeError(
            f"{target!r} is not a @workflow-decorated function or class. Apply @workflow first."
        )

    started_at = datetime.now(timezone.utc)

    # Resolve output directories
    base_out_dir = Path(out_dir) if out_dir else Path("./wf-out")
    base_out_dir = base_out_dir.resolve()
    base_out_dir.mkdir(parents=True, exist_ok=True)

    rid = _sanitize_run_id(run_id or _default_run_id())
    run_out_dir = base_out_dir / rid
    run_out_dir.mkdir(parents=True, exist_ok=True)

    # Build the graph by executing the workflow builder
    graph = _build_workflow_graph(wf_def)

    # Compile to a plan
    plan = build_plan(graph, wf_def)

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
        }.items()
        if v is not None
    }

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
    if work_dir is not None:
        wdir = Path(work_dir).resolve()
        wdir.mkdir(parents=True, exist_ok=True)
    else:
        wdir = run_out_dir / "work"
        wdir.mkdir(parents=True, exist_ok=True)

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
    resume_extra: dict[str, Any] = {}
    if at_step is not None and not resume_from:
        raise ValueError("run(at_step=...) needs resume_from=: the run whose step it is")
    if resume_from:
        if inputs:
            raise ValueError(
                "run(resume_from=...) takes no inputs: the run's inputs are already "
                "in its checkpoint, consumed or still queued"
            )
        if at_step is not None:
            inputs = _replay_from_step(plan, wf_def.name or "", Path(resume_from), at_step)
            resumed_from = Path(resume_from).expanduser().resolve().name
            if Path(resume_from).is_file():
                resumed_from = Path(resume_from).expanduser().resolve().parent.name
            resume_extra["resumedAtStep"] = at_step
            logger.info("Resuming run %s at its step %d", resumed_from, at_step)
        else:
            checkpoint_path, checkpoint = _checkpoint_runtime.load_checkpoint(resume_from)
            _checkpoint_runtime.restore_checkpoint(
                plan, wf_def.name or "", checkpoint_path, checkpoint
            )
            resumed_from = str(checkpoint.get("runId") or checkpoint_path.parent.name)
            logger.info("Resuming run %s from %s", resumed_from, checkpoint_path)

    # The run's clock. A run that resumes another keeps its clock, which the
    # resume has put on the plan by now.
    if clock is not None:
        plan.clock.mode = _time_runtime.RunClock._checked(clock)
    if until is not None:
        if isinstance(until, timedelta):
            plan.clock.until = _plan_epoch(plan) + _time_runtime.duration_us(
                until, "run(until=...)"
            )
        elif isinstance(until, datetime):
            plan.clock.until = _time_runtime.tag_of(until)
        else:
            raise TypeError(
                "run(until=...) takes a datetime that names its time zone, or a duration "
                f"from the start of the run (days(30)), not {until!r}"
            )
        # A run told where to end is a timed one, whatever its workflow
        # declares: its clock is compared with that end, and what a tool or
        # an agent gives after it is not delivered.
        plan.clock.timed = True
    if activations is not None:
        if isinstance(activations, bool) or not isinstance(activations, int):
            raise TypeError(f"run(activations=...) takes a whole number, not {activations!r}")
        if activations < 0:
            raise ValueError(f"activations must be 0 or more, not {activations}")
        plan.clock.activations = activations
    if stop is not None:
        if not isinstance(stop, threading.Event):
            raise TypeError(f"run(stop=...) takes a threading.Event, not {stop!r}")
        plan.clock.stop = stop
    # Refused here, before the run has a record: a timer inside an if or a
    # loop, and a timer with no end on the logical clock.
    _check_timers(plan)

    if plan.journal is not None:
        plan.journal.header(
            workflow_name=wf_def.name or "",
            graph=_checkpoint_runtime.graph_fingerprint(plan),
            # A run resumed from a checkpoint starts mid-way: there are no
            # inputs to start it again from, so it cannot be resumed at a step.
            inputs=None if (resume_from and at_step is None) else inputs,
            resumed_from=resumed_from if at_step is None else None,
            start=_plan_epoch(plan),
            clock=plan.clock.mode,
            until=plan.clock.until,
            activations=plan.clock.activations,
        )

    if verbose:
        logger.info("Run %s  out=%s  work=%s", rid, run_out_dir, wdir or "(none)")

    run_out_token = os.environ.get("WF_RUN_OUT_DIR")
    os.environ["WF_RUN_OUT_DIR"] = str(run_out_dir)

    # ── Viewer & agent-context overlay writers ────────────────────────
    writers = _run_finalization._setup_run_writers(
        plan, rid, wf_def, run_out_dir, base_out_dir, started_at
    )
    overlay_writer = writers.overlay_writer
    agent_ctx_writer = writers.agent_ctx_writer
    context_live_writer = writers.context_live_writer
    event_stream = writers.event_stream

    def _persist_run_record(
        finished_at_value: datetime,
        outputs_payload: dict[str, Any],
        *,
        error: dict[str, Any] | None = None,
    ) -> None:
        _run_finalization._persist_run_record(
            plan, rid, wf_def, run_out_dir, base_out_dir,
            started_at, finished_at_value, outputs_payload,
            inputs=inputs, has_external=has_external, wdir=wdir, error=error,
            resumed_from=resumed_from,
            extra={
                **resume_extra,
                **(
                    {"replayStopped": plan.journal.replay_stopped}
                    if plan.journal is not None and plan.journal.replay_stopped
                    else {}
                ),
            },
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

    # A run that goes idle (it will wait a second or more with nothing to
    # fire) writes its checkpoint first, with the tag it waits for: killed
    # while it waits, it resumes from there and loses nothing. The state is
    # one between two firings, as it is when a run fails: nothing is in
    # flight when the top scheduler waits.
    idle_checkpoint = run_out_dir / _checkpoint_runtime.CHECKPOINT
    idle_written = False

    def _checkpoint_idle(wake: int) -> None:
        nonlocal idle_written
        idle_written = True
        try:
            _checkpoint_runtime.write_checkpoint(
                plan,
                run_out_dir,
                workflow_name=wf_def.name or "",
                source_path=plan.source_path,
                run_id=rid,
                error=None,
                idle={"wake": wake, "since": _time_runtime.now()},
            )
        except Exception:
            logger.warning("Could not write the idle run's checkpoint", exc_info=True)

    plan.on_idle = _checkpoint_idle

    # Execute
    error_info: dict[str, Any] | None = None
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
        # ── Error overlay ─────────────────────────────────────────────
        finished_at_err = datetime.now(timezone.utc)
        last_active_entries = overlay_writer.active_entries
        overlay_writer.mark_stopped()
        error_message = str(exc).strip() or type(exc).__name__
        error_info = {
            "message": error_message,
        }
        # Where it failed: the failing firing's own instance path, under every
        # nested workflow it is in (an IDE goes there from the root). Without
        # one -- a failure outside any firing -- the last actor seen active.
        failed_path = failed_instance_path(exc)
        if isinstance(exc, _time_runtime.RunStopped):
            # Asked to stop, between two firings: no actor is at fault.
            error_info["stopped"] = True
        elif failed_path:
            error_info["entityInstanceName"] = failed_path[-1]
            error_info["entityInstancePath"] = failed_path
        elif last_active_entries:
            error_info["entityInstanceName"] = last_active_entries[-1].entity_instance_name
        _run_finalization._write_error_overlay(
            plan, writers.overlay_base, overlay_writer, run_out_dir, error_info, finished_at_err,
        )
        _run_finalization._write_queue_trace(plan, run_out_dir, finished_at_err)
        _persist_run_record(finished_at_err, {}, error=error_info)
        # Every firing still in flight has finished (the executor waited for
        # them), and the one that failed gave its tokens back: the plan is a
        # state between two firings, and a resume starts from it.
        try:
            _checkpoint_runtime.write_checkpoint(
                plan,
                run_out_dir,
                workflow_name=wf_def.name or "",
                source_path=plan.source_path,
                run_id=rid,
                error=error_info,
            )
        except Exception:
            logger.warning("Could not write the run's checkpoint", exc_info=True)
        raise
    finally:
        if plan.journal is not None:
            plan.journal.close()
        if run_out_token is None:
            os.environ.pop("WF_RUN_OUT_DIR", None)
        else:
            os.environ["WF_RUN_OUT_DIR"] = run_out_token
        # The live files go after the run's record is in run-log.jsonl, never
        # before: a reader that finds them gone looks for the record, and in
        # between it found the previous run. A run that failed has its record
        # by now (written above); one that succeeded gets it below, and its
        # live files go after it there.
        if sys.exc_info()[0] is not None:
            _cleanup_live_files()
        if event_stream is not None:
            try:
                event_stream.publish({"type": "run.finished"})
                event_stream.stop()
            except Exception:
                pass
            try:
                (base_out_dir / "run.wf-stream.live.json").unlink(missing_ok=True)
            except OSError:
                pass

    # Finalize run: write overlays, queue trace, agent/context artifacts
    try:
        _run_finalization._finalize_run(
            plan, rid, wf_def, run_out_dir, writers, outputs,
            wdir=wdir, verbose=verbose,
        )

        finished_at = datetime.now(timezone.utc)
        _persist_run_record(finished_at, outputs)
    finally:
        _cleanup_live_files()
        # The run is over: the checkpoint it wrote while idle describes a
        # state it has left, and only a run that stopped keeps one.
        if idle_written:
            try:
                idle_checkpoint.unlink(missing_ok=True)
            except OSError:
                pass

    return outputs


# ═══════════════════════════════════════════════════════════════════════════
# Plan IR export (JSON)
# ═══════════════════════════════════════════════════════════════════════════
# Moved to _plan_outputs_runtime.py
