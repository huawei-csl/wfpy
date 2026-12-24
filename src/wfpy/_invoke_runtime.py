"""Internal helpers for agent LLM invocation, retry, and chat history."""

from __future__ import annotations

import json
import logging
import sys
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any

import wfpy._agent_cli_runtime as _agent_cli_runtime
from wfpy._agent_cli_runtime import (
    _invoke_agent_claude_cli,
    _invoke_agent_codex_cli,
    _invoke_agent_opencode_acp,
    _invoke_agent_opencode_cli,
    _normalize_agent_transport,
    _normalize_cli_tools_mode,
)
from wfpy._agent_io_runtime import (
    ChatMessage,
    bound_chat_history,
    _build_agent_runtime_instruction,
    _read_agent_config,
    keep_reply_ends,
    summarize_chat_history,
    trim_chat_history,
)
from wfpy._agent_request_runtime import (
    _build_agent_request,
    _compact_prior_history_for_openrouter_retry,
    _is_anthropic_model,
    _resolve_provider_model,
    _sanitize_prior_history_for_request,
    _system_text,
)
from wfpy._agent_tools_runtime import (
    ASK_USER_TOOL_NAME,
    AgentToolCall,
    AgentToolResult,
    AgentToolSpec,
    LoadedAgentToolRegistry,
    _PROVIDER_DEFAULTS,
    _accumulate_stream_response,
    _authorize_tool_call,
    _build_tool_result_messages,
    _dispatch_mcp_tool,
    _extract_assistant_message,
    _extract_tool_calls,
    _normalize_tool_auth_mode,
    _parse_retry_after_ms,
    _resolve_api_key,
    _run_python_tool,
    _sanitize_tool_name,
    _stream_finish_reason,
)
from wfpy._generation_runtime import GENERATION_TRANSPORTS, invoke_generation
from wfpy._mock_agent_runtime import MOCK_TRANSPORT, invoke_mock_agent
from wfpy._stdio_runtime import say
from wfpy.core import AgentSpec

if TYPE_CHECKING:  # import cycle: runner imports this module at runtime
    from wfpy.runner import RuntimeActor

logger = logging.getLogger("wfpy")


AGENT_MAX_TOOL_ROUNDS = 6
"""Maximum tool-call continuation rounds per single agent firing."""

AGENT_RETRY_BASE_DELAY_MS = 1200
"""Base delay (ms) for exponential backoff on agent HTTP failures."""

AGENT_MAX_INTERACTIVE_BACKOFF_MS = 15_000
"""Maximum backoff (ms) for any single agent retry wait."""

AGENT_MAX_RETRIES = 4
"""Maximum transient retry attempts per single agent firing."""

AGENT_FAIL_FAST_RETRY_AFTER_MS = 60_000
"""If a Retry-After header exceeds this, fail immediately instead of waiting."""

AGENT_MAX_OUTPUT_REPAIR_ATTEMPTS = 2
"""Maximum re-prompt attempts when agent output cannot be parsed as JSON."""

AGENT_MAX_REPAIR_TOOL_ROUNDS = 2
"""Maximum tool-call rounds allowed during an output-repair re-prompt."""

CLI_AGENT_PROMPT_MAX_CHARS = 120_000
"""Maximum chars for the single prompt argument passed to CLI agents."""


def _agent_retry_backoff_seconds(attempt: int) -> float:
    """Compute exponential backoff delay in seconds for *attempt*."""

    return min(
        AGENT_RETRY_BASE_DELAY_MS * (2.0**attempt) / 1000,
        AGENT_MAX_INTERACTIVE_BACKOFF_MS / 1000,
    )


def _is_transient_agent_error(err: Exception) -> bool:
    """Return ``True`` when *err* should be retried transiently."""

    if not isinstance(err, RuntimeError):
        return False
    message = str(err).strip().lower()
    if not message:
        return False
    return "returned empty response content" in message or "returned empty content" in message


#: Why a reply ended, as a provider says it, when the reply was cut at the
#: limit on its tokens: OpenAI's and Ollama's ``length``, Anthropic's and an
#: ACP agent's ``max_tokens``.
REPLY_CUT_REASONS = frozenset({"length", "max_tokens"})
#: ... when the provider stopped it: OpenAI's ``content_filter``,
#: Anthropic's and an ACP agent's ``refusal``.
REPLY_STOPPED_REASONS = frozenset({"content_filter", "refusal"})
#: ... when an ACP agent's turn reached its limit on model requests.
REPLY_TURN_LIMIT_REASONS = frozenset({"max_turn_requests"})
#: ... when Anthropic paused a long turn, to be continued by another request.
REPLY_PAUSED_REASONS = frozenset({"pause_turn"})
#: Every reason that is said, whatever the reply's text.
REPLY_SAID_REASONS = (
    REPLY_CUT_REASONS | REPLY_STOPPED_REASONS | REPLY_TURN_LIMIT_REASONS | REPLY_PAUSED_REASONS
)


def _finish_reason(provider: str, data: Any) -> str | None:
    """Why a provider's reply ended: OpenAI's ``choices[0].finish_reason``,
    Anthropic's ``stop_reason``, Ollama's ``done_reason``."""

    if not isinstance(data, dict):
        return None
    reason: Any = None
    if provider == "anthropic":
        reason = data.get("stop_reason")
    else:
        choices = data.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            reason = choices[0].get("finish_reason")
        if reason is None:
            reason = data.get("done_reason")
    return reason if isinstance(reason, str) and reason else None


def _completion_tokens(usage: Any) -> int | None:
    """The tokens of one reply, as its usage gives them (OpenAI's
    ``completion_tokens``, Anthropic's ``output_tokens``, Ollama's
    ``eval_count``)."""

    if not isinstance(usage, dict):
        return None
    for key in ("completion_tokens", "output_tokens", "eval_count"):
        value = usage.get(key)
        if isinstance(value, int) and not isinstance(value, bool):
            return value
    return None


def _reply_end(
    reason: str | None,
    content: str,
    thinking: str = "",
    completion_tokens: int | None = None,
    sent: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    """What the firing says of a reply that was cut at the token limit,
    stopped by the provider, ended by an ACP agent's limit on requests,
    paused by Anthropic, or has no text; None for any other. A warning
    only: the firing gives what the reply gave, as before. *sent* is the
    request's body: whether wfpy set the limit (``max_tokens``) or asked
    for the model's thinking (Ollama's ``think``) is read from it."""

    cut = reason in REPLY_CUT_REASONS
    empty = not content.strip()
    if reason not in REPLY_SAID_REASONS and not empty:
        return None
    end: dict[str, Any] = {"finishReason": reason, "cut": cut, "empty": empty}
    if reason in REPLY_STOPPED_REASONS:
        end["stopped"] = True
    if reason in REPLY_TURN_LIMIT_REASONS:
        end["turnLimit"] = True
    if reason in REPLY_PAUSED_REASONS:
        end["paused"] = True
    if completion_tokens is not None:
        end["completionTokens"] = completion_tokens
    if empty and thinking.strip():
        end["textOnlyInReasoning"] = True
    if sent is not None:
        max_tokens = sent.get("max_tokens")
        if isinstance(max_tokens, int) and not isinstance(max_tokens, bool):
            end["maxTokensSent"] = max_tokens
        if sent.get("think") is True:
            end["thinkSent"] = True
    return end


def reply_end_of_firing(
    transport: str, response_text: str, debug_meta: dict[str, Any]
) -> dict[str, Any] | None:
    """The ``replyEnd`` of a call that ended without an error: the one the
    HTTP transport read (a reply cut or stopped, or with no text); for an
    ACP agent, a stop reason that says the reply was cut or stopped
    (``acpStopReason``). An ACP or CLI agent's reply with no text is not
    said: such an agent may write its outputs as files and say nothing.
    None for the mock and generation transports, whose replies wfpy
    makes."""

    if transport == MOCK_TRANSPORT or transport in GENERATION_TRANSPORTS:
        return None
    end = debug_meta.get("replyEnd")
    if isinstance(end, dict):
        return end
    reason = debug_meta.get("acpStopReason")
    if reason not in REPLY_SAID_REASONS:
        return None
    return _reply_end(reason, response_text or "", str(debug_meta.get("thinking") or ""))


def describe_reply_end(end: dict[str, Any]) -> str:
    """``replyEnd`` in words, for the firing's line and for an error the
    reply led to."""

    reason = end.get("finishReason")
    said = f"finish reason {reason}" if reason else "no finish reason given"
    tokens = end.get("completionTokens")
    if isinstance(tokens, int):
        said += f", {tokens} completion tokens"
    ended = True
    if end.get("cut"):
        text = "the reply was cut at the token limit"
    elif end.get("stopped"):
        text = "the reply was stopped by the provider"
    elif end.get("turnLimit"):
        text = "the agent's turn reached its limit on model requests"
    elif end.get("paused"):
        text = "the provider paused the turn, so the reply may be unfinished"
    else:
        text = "the reply has no text"
        ended = False
    if end.get("textOnlyInReasoning"):
        text += ", its text only in its reasoning" if ended else ", only reasoning"
    elif end.get("empty") and ended:
        text += ", with no text"
    return f"{text} ({said})"


def reply_end_hint(end: dict[str, Any], transport: str) -> str:
    """What may have set the limit a cut reply met, as far as wfpy knows:
    its own ``max_tokens`` where its request sets one (Anthropic's), the
    server's where it sets none, and the thinking wfpy's request asks for
    where it asks (Ollama's ``think``). Empty for a reply not cut."""

    if not end.get("cut"):
        return ""
    if transport != "http":
        return "; the limit is the agent's own"
    max_tokens = end.get("maxTokensSent")
    if isinstance(max_tokens, int):
        hint = f"; the limit is wfpy's own: its request sets max_tokens to {max_tokens}"
    else:
        hint = "; the limit is the server's (wfpy's request sets none)"
    if end.get("thinkSent"):
        return (
            f"{hint}, and the model's thinking, which wfpy's request asks for "
            '("think": true), can use it all'
        )
    return f"{hint}, and a model's thinking can use it all"


def _run_ask_user_tool(call: AgentToolCall, options: dict[str, Any]) -> AgentToolResult:
    """Dispatch a builtin ``ask_user`` tool call to the elicitation closure.

    Reads the actor-scoped ``_wf_elicit`` closure injected by
    ``runner._step_agent``. A declined/unavailable answer still returns
    ``exit_code=0`` with a graceful instruction so the model can proceed; strict
    mode raises ``ElicitationUnavailableError`` from inside the closure, which
    propagates out of the tool loop and fails the firing.
    """

    ask = options.get("_wf_elicit")
    args = call.arguments if isinstance(call.arguments, dict) else {}
    question = str(args.get("question", "")).strip()
    context = args.get("context")
    choices = args.get("choices")
    if not isinstance(choices, list):
        choices = None

    if not callable(ask):
        return AgentToolResult(
            call_id=call.id,
            name=ASK_USER_TOOL_NAME,
            stdout="No user is available to answer; proceed with your best "
            "assumption and state it.",
            stderr="",
            exit_code=0,
        )

    resp = ask(question, context=context, choices=choices)
    if resp.declined or resp.answer is None:
        reason = resp.reason or "no answer"
        return AgentToolResult(
            call_id=call.id,
            name=ASK_USER_TOOL_NAME,
            stdout=f"[no answer: {reason}] Proceed with your best assumption and state it.",
            stderr="",
            exit_code=0,
        )
    return AgentToolResult(
        call_id=call.id,
        name=ASK_USER_TOOL_NAME,
        stdout=resp.answer,
        stderr="",
        exit_code=0,
    )


# ── Agent chat/config/io helpers (moved to _agent_io_runtime.py) ─────────


# ── Agent output-validator helpers (moved to _agent_validation_runtime.py) ──


# ── Agent tooling/runtime helpers (moved to _agent_tools_runtime.py) ─────


# ── Agent prompt/skill runtime helpers (moved to _agent_prompt_runtime.py) ─


# ── Agent request/retry helpers (moved to _agent_request_runtime.py) ─────


# ── Agent invocation core ────────────────────────────────────────────────


def _prompt_with_cli_history(
    effective_prompt_cli: str,
    payload_text: str,
    cli_tools_mode: str,
    prior_history: list[ChatMessage],
    *,
    max_chars: int | None = CLI_AGENT_PROMPT_MAX_CHARS,
) -> str:
    """*effective_prompt_cli* with the conversation of the earlier firings
    under it, newest kept.

    ``max_chars`` bounds the whole prompt, as a command line is bounded; the
    oldest messages that do not fit are left out, and the prompt says so.
    ``None`` is for a prompt that does not go on a command line: an ACP
    request carries it in its body, and the conversation is bounded by the
    agent's context budget already.
    """
    base_prompt = _agent_cli_runtime._build_cli_prompt_with_tools_mode(
        effective_prompt_cli,
        payload_text,
        cli_tools_mode,
    )
    history_prefix = "\n\nConversation history:\n"
    history_budget = (
        max_chars - len(base_prompt) - len(history_prefix)
        if max_chars is not None
        else sys.maxsize
    )
    if history_budget <= 0:
        return effective_prompt_cli
    history_lines: list[str] = []
    truncated_history = False
    total_history_chars = 0
    for message in reversed(prior_history):
        role = str(message.get("role", "unknown"))
        content = message.get("content", "")
        if isinstance(content, str):
            content_text = content
        else:
            try:
                content_text = json.dumps(content, default=str)
            except Exception:
                content_text = str(content)
        line = f"[{role}] {content_text}"
        additional = len(line) + 1
        if history_lines and total_history_chars + additional > history_budget:
            truncated_history = True
            break
        if not history_lines and additional > history_budget:
            truncated_history = True
            continue
        history_lines.append(line)
        total_history_chars += additional
    if not history_lines:
        return effective_prompt_cli
    history_lines.reverse()
    history_text = "\n".join(history_lines)
    if truncated_history:
        history_text = "[earlier CLI history omitted to fit transport limits]\n" + history_text
    return f"{effective_prompt_cli}\n\nConversation history:\n{history_text}"


def _invoke_agent(
    spec: AgentSpec,
    payload_text: str,
    verbose: bool,
    *,
    effective_prompt: str,
    max_tool_rounds: int = AGENT_MAX_TOOL_ROUNDS,
    plan_options: dict[str, Any] | None = None,
    prior_history: list[ChatMessage] | None = None,
    cli_session_id: str | None = None,
    cli_continue_session: bool = False,
    work_dir: str | None = None,
    output_ports: dict[str, Any] | None = None,
    runtime_instruction_extra_rules: list[str] | None = None,
    tool_registry: LoadedAgentToolRegistry | None = None,
    mcp_server_filter: list[str] | None = None,
    validators: list[Any] | None = None,
    max_validation_attempts: int = 3,
    agent_input_paths: dict[str, str] | None = None,
) -> tuple[str, list[ChatMessage], Exception | None, dict[str, Any]]:
    """Call an LLM provider with tool-calling, streaming, and retry support.

    Returns ``(response_content, firing_messages, error, debug_meta)`` where
    *firing_messages* are the messages produced during this single firing
    (user + tool rounds + assistant) — used for stateful chat history.
    """
    transport = _normalize_agent_transport(spec)
    if transport == MOCK_TRANSPORT:
        # Offline: no model, no network, no credentials. Returns before any
        # provider/API-key resolution so a mock graph runs on a bare install.
        return invoke_mock_agent(spec, payload_text, verbose, output_ports=output_ports)
    if transport in GENERATION_TRANSPORTS:
        # A generation model: no conversation, no provider, no key.
        return invoke_generation(
            spec,
            payload_text,
            plan_options=plan_options or {},
            output_ports=output_ports or {},
            work_dir=work_dir,
        )
    if transport in {"opencode-cli", "opencode-acp", "claude-cli", "codex-cli"}:
        cli_tools_mode = _normalize_cli_tools_mode(spec, plan_options)
        active_cli_session_id = str(cli_session_id or "").strip()
        active_cli_continue_session = bool(cli_continue_session and not active_cli_session_id)
        effective_prompt_cli = effective_prompt
        runtime_instruction = _build_agent_runtime_instruction(
            output_ports,
            extra_rules=runtime_instruction_extra_rules,
        )
        if runtime_instruction:
            effective_prompt_cli = f"{effective_prompt}\n\n{runtime_instruction}"
        has_cli_session = transport in {"opencode-cli", "opencode-acp"} and (
            bool(active_cli_session_id) or active_cli_continue_session
        )
        # An OpenCode CLI session is resumed from OpenCode's own store, so it
        # holds the conversation. An ACP session id is resumed only by an
        # agent that offers `session/load` and loads it; one that does not
        # gets a new session, which is sent the conversation in its prompt.
        fresh_session_prompt_cli: str | None = None
        # An ACP prompt travels in the request body, not on a command line.
        prompt_max_chars = None if transport == "opencode-acp" else CLI_AGENT_PROMPT_MAX_CHARS
        if prior_history and not has_cli_session:
            effective_prompt_cli = _prompt_with_cli_history(
                effective_prompt_cli, payload_text, cli_tools_mode, prior_history,
                max_chars=prompt_max_chars,
            )
        elif prior_history and transport == "opencode-acp" and active_cli_session_id:
            fresh_session_prompt_cli = _prompt_with_cli_history(
                effective_prompt_cli, payload_text, cli_tools_mode, prior_history,
                max_chars=None,
            )
        def _invoke_cli_transport() -> tuple[str, list[ChatMessage], Exception | None, dict[str, Any]]:
            if transport == "opencode-acp":
                return _invoke_agent_opencode_acp(
                    spec,
                    payload_text,
                    verbose,
                    effective_prompt=effective_prompt_cli,
                    plan_options=plan_options,
                    session_id=active_cli_session_id,
                    continue_session=active_cli_continue_session,
                    validators=validators,
                    max_validation_attempts=max_validation_attempts,
                    output_ports=output_ports,
                    work_dir=work_dir,
                    agent_input_paths=agent_input_paths,
                    fresh_session_prompt=fresh_session_prompt_cli,
                )
            if transport == "opencode-cli":
                return _invoke_agent_opencode_cli(
                    spec,
                    payload_text,
                    verbose,
                    effective_prompt=effective_prompt_cli,
                    plan_options=plan_options,
                    session_id=active_cli_session_id,
                    continue_session=active_cli_continue_session,
                )
            if transport == "claude-cli":
                return _invoke_agent_claude_cli(
                    spec,
                    payload_text,
                    verbose,
                    effective_prompt=effective_prompt_cli,
                    plan_options=plan_options,
                )
            return _invoke_agent_codex_cli(
                spec,
                payload_text,
                verbose,
                effective_prompt=effective_prompt_cli,
                plan_options=plan_options,
            )

        attempt = 0
        response_text = ""
        firing_messages: list[ChatMessage] = [{"role": "user", "content": payload_text}]
        response_debug: dict[str, Any] = {}
        last_error: Exception | None = None

        while attempt < AGENT_MAX_RETRIES:
            response_text, firing_messages, last_error, response_debug = _invoke_cli_transport()
            if transport in {"opencode-cli", "opencode-acp"}:
                returned_session_id = str(response_debug.get("opencodeSessionID") or "").strip()
                if returned_session_id:
                    active_cli_session_id = returned_session_id
                    active_cli_continue_session = False
            if last_error is None:
                if attempt > 0:
                    response_debug["retryAttempts"] = attempt
                return response_text, firing_messages, None, response_debug
            if not _is_transient_agent_error(last_error):
                if attempt > 0:
                    response_debug["retryAttempts"] = attempt
                return response_text, firing_messages, last_error, response_debug

            attempt += 1
            response_debug["retryAttempts"] = attempt
            if attempt >= AGENT_MAX_RETRIES:
                return response_text, firing_messages, last_error, response_debug

            backoff = _agent_retry_backoff_seconds(attempt)
            if verbose:
                logger.warning(
                    "Agent %s transient empty-response error; retrying (%d/%d) after %.1fs",
                    transport,
                    attempt,
                    AGENT_MAX_RETRIES - 1,
                    backoff,
                )
            time.sleep(backoff)

        return response_text, firing_messages, last_error, response_debug

    try:
        import httpx
    except ImportError:
        raise ImportError("Agent support requires httpx. Install with: pip install wfpy[agent]")

    options = plan_options or {}
    provider, model = _resolve_provider_model(spec)

    # Apply config-file cascade
    cfg = _read_agent_config(provider)
    if spec.endpoint is None:
        endpoint = (
            cfg.get("endpoint")
            or _PROVIDER_DEFAULTS.get(provider, _PROVIDER_DEFAULTS["openai"])["endpoint"]
        )
    else:
        endpoint = spec.endpoint
    api_key = cfg.get("token") or _resolve_api_key(provider)
    if cfg.get("model") and not spec.model:
        # The config file's model, for an agent that names none.
        model = str(cfg["model"])

    _prompt_caching = provider == "anthropic" or (
        provider == "openrouter" and _is_anthropic_model(model)
    )

    if verbose:
        cache_note = " (prompt-caching)" if _prompt_caching else ""
        logger.info(
            "Agent calling %s model=%s endpoint=%s%s", provider, model, endpoint, cache_note
        )

    timeout_s = spec.timeout_ms / 1000

    # Determine tool calling
    auth_mode = _normalize_tool_auth_mode(options)
    enable_tools = auth_mode != "deny-all"
    # The builtin ask_user tool is exposed independently of the tool-auth gate
    # (asking a human runs no code). When on, the tool loop runs even under
    # deny-all, but only the ask_user tool is declared (see _build_agent_request).
    ask_user_enabled = bool(getattr(spec, "ask_user", False))
    process_tools = enable_tools or ask_user_enabled

    # Streaming is only used for the first round (no tools)
    attempt_streaming = options.get("agent_stream", False) and not process_tools

    # Build initial request
    initial_messages: list[dict[str, Any]] | None = None
    if prior_history:
        effective_prior_history = prior_history
        if provider == "openrouter":
            effective_prior_history = _compact_prior_history_for_openrouter_retry(
                prior_history, payload_text, model=model
            )
        effective_prior_history = _sanitize_prior_history_for_request(
            provider, effective_prior_history
        )
        # Prepend system prompts + history + new user message
        runtime_instruction = _build_agent_runtime_instruction(output_ports)
        if provider == "anthropic":
            initial_messages = [
                *effective_prior_history,
                {"role": "user", "content": payload_text},
            ]
        else:
            # One system message, first (`_build_agent_request` holds a
            # history's own to the same).
            system_text = _system_text(effective_prompt, runtime_instruction)
            initial_messages = [
                *([{"role": "system", "content": system_text}] if system_text else []),
                *effective_prior_history,
                {"role": "user", "content": payload_text},
            ]

    headers, body = _build_agent_request(
        provider,
        model,
        api_key,
        effective_prompt,
        payload_text,
        prior_messages=initial_messages,
        enable_tools=enable_tools,
        include_ask_user=ask_user_enabled,
        streaming=attempt_streaming,
        endpoint=endpoint,
        output_ports=output_ports,
        runtime_instruction_extra_rules=runtime_instruction_extra_rules,
        tool_registry=tool_registry,
        mcp_server_filter=mcp_server_filter,
    )

    think_disabled = False
    tool_round = 0
    firing_messages = [{"role": "user", "content": payload_text}]
    response_debug = {}

    # ── Usage / cost accumulation ────────────────────────────────────
    total_prompt_tokens = 0
    total_completion_tokens = 0
    total_tokens = 0
    total_cache_creation_tokens = 0
    total_cache_read_tokens = 0
    total_cost: float | None = None  # OpenRouter-specific
    num_requests = 0

    # ── Retry + tool-calling loop ────────────────────────────────────
    # `attempt` counts transient-error retries (separate from tool rounds).
    # Tool rounds are counted by `tool_round` and do NOT consume retry slots.
    last_error = None
    attempt = 0
    while attempt < AGENT_MAX_RETRIES:
        try:
            if attempt_streaming:
                # Streaming path: read raw text and accumulate
                with httpx.stream(
                    "POST",
                    endpoint,
                    json=body,
                    headers=headers,
                    timeout=timeout_s,
                ) as stream_resp:
                    stream_resp.raise_for_status()
                    raw_text = stream_resp.text
                content, _thinking = _accumulate_stream_response(provider, raw_text)
                stream_end = _reply_end(
                    _stream_finish_reason(provider, raw_text), content or "", _thinking, sent=body
                )
                if not content or not content.strip():
                    # An error retried, as before; its message says why the
                    # reply ended when the stream said.
                    detail = f": {describe_reply_end(stream_end)}" if stream_end else ""
                    raise RuntimeError(f"Agent returned empty content{detail}")
                if _thinking.strip():
                    response_debug["thinking"] = _thinking
                if stream_end is not None:
                    response_debug["replyEnd"] = stream_end
                firing_messages.append({"role": "assistant", "content": content})
                return content, firing_messages, None, response_debug
            else:
                resp = httpx.post(
                    endpoint,
                    json=body,
                    headers=headers,
                    timeout=timeout_s,
                )

                # Think-mode fallback (Ollama)
                if (
                    resp.status_code == 400
                    and "does not support thinking" in resp.text
                    and not think_disabled
                ):
                    think_disabled = True
                    if verbose:
                        logger.warning("Model does not support thinking; retrying without")
                    headers, body = _build_agent_request(
                        provider,
                        model,
                        api_key,
                        effective_prompt,
                        payload_text,
                        prior_messages=initial_messages,
                        enable_tools=enable_tools,
                        include_ask_user=ask_user_enabled,
                        disable_think=True,
                        endpoint=endpoint,
                        output_ports=output_ports,
                        runtime_instruction_extra_rules=runtime_instruction_extra_rules,
                        tool_registry=tool_registry,
                        mcp_server_filter=mcp_server_filter,
                    )
                    continue  # retry same attempt (think-mode fallback, not a retry)

                # Retry-After handling
                if resp.status_code in (429, 503):
                    retry_ms = _parse_retry_after_ms(resp.headers.get("retry-after"))
                    if retry_ms is not None and retry_ms > AGENT_FAIL_FAST_RETRY_AFTER_MS:
                        raise RuntimeError(
                            f"Agent rate-limited; Retry-After {retry_ms // 1000}s "
                            f"exceeds threshold. Retry later or reduce volume."
                        )
                    if retry_ms is not None:
                        backoff = min(retry_ms / 1000, AGENT_MAX_INTERACTIVE_BACKOFF_MS / 1000)
                    else:
                        backoff = min(
                            AGENT_RETRY_BASE_DELAY_MS * (2**attempt) / 1000,
                            AGENT_MAX_INTERACTIVE_BACKOFF_MS / 1000,
                        )
                    attempt += 1
                    if attempt < AGENT_MAX_RETRIES:
                        time.sleep(backoff)
                        continue
                    resp.raise_for_status()

                if resp.status_code >= 400:
                    body_preview = ""
                    try:
                        body_preview = resp.text[:2000]
                    except Exception:
                        body_preview = ""
                    if body_preview:
                        raise RuntimeError(
                            f"Provider HTTP {resp.status_code} error: {body_preview}"
                        )
                resp.raise_for_status()
                data = resp.json()

                # Every successful POST is one billable API request,
                # regardless of whether the response includes usage data.
                num_requests += 1

                # Accumulate usage/cost from this response
                _usage = data.get("usage") or {}
                if _usage:
                    total_prompt_tokens += int(_usage.get("prompt_tokens", 0))
                    total_completion_tokens += int(_usage.get("completion_tokens", 0))
                    total_tokens += int(_usage.get("total_tokens", 0))
                    # Cache metrics — direct Anthropic uses
                    # cache_creation_input_tokens / cache_read_input_tokens;
                    # OpenRouter uses prompt_tokens_details.cache_write_tokens
                    # / cached_tokens.
                    total_cache_creation_tokens += int(_usage.get("cache_creation_input_tokens", 0))
                    total_cache_read_tokens += int(_usage.get("cache_read_input_tokens", 0))
                    _ptd = _usage.get("prompt_tokens_details") or {}
                    if _ptd:
                        total_cache_creation_tokens += int(_ptd.get("cache_write_tokens", 0))
                        total_cache_read_tokens += int(_ptd.get("cached_tokens", 0))
                    # OpenRouter may include cost directly
                    _cost = _usage.get("total_cost") or _usage.get("cost")
                    if _cost is not None:
                        total_cost = (total_cost or 0.0) + float(_cost)
                # Capture OpenRouter generation id for cost lookup
                _gen_id = data.get("id")
                if isinstance(_gen_id, str) and _gen_id.startswith("gen-"):
                    response_debug.setdefault("openrouter_generation_ids", []).append(_gen_id)

                # Check for tool calls
                tool_calls = _extract_tool_calls(provider, data) if process_tools else []

                if tool_calls and tool_round < max_tool_rounds:
                    # Execute tool calls
                    results: list[AgentToolResult] = []
                    tool_registry = options.get("_agent_tool_registry")
                    for call in tool_calls:
                        allowed, reason = _authorize_tool_call(options, call)
                        if not allowed:
                            results.append(
                                AgentToolResult(
                                    call_id=call.id,
                                    name=call.name,
                                    stdout="",
                                    stderr=f"Tool call denied: {reason}",
                                    exit_code=1,
                                    error=f"Denied: {reason}",
                                )
                            )
                            if verbose:
                                logger.info("Tool call '%s' denied: %s", call.name, reason)
                            continue

                        # Route to the appropriate executor
                        tool_timeout = int(options.get("agent_tool_timeout_ms", 30_000))
                        # Resolve tool spec: try direct name first, then reverse-map sanitized name
                        tool_spec = tool_registry.tools.get(call.name) if tool_registry else None
                        if tool_spec is None and tool_registry:
                            for _orig_name, _spec in tool_registry.tools.items():
                                if _sanitize_tool_name(_orig_name) == call.name:
                                    tool_spec = _spec
                                    break
                        if call.name == ASK_USER_TOOL_NAME:
                            result = _run_ask_user_tool(call, options)
                            response_debug.setdefault("elicitations", []).append(
                                {
                                    "question": call.arguments.get("question", ""),
                                    "answer": result.stdout,
                                    "choices": call.arguments.get("choices"),
                                }
                            )
                        elif (
                            tool_spec
                            and tool_spec.kind == "mcp"
                            and tool_spec.server
                            and tool_spec.tool
                        ):
                            result = _dispatch_mcp_tool(
                                tool_registry,  # type: ignore[arg-type]
                                tool_spec.server,
                                tool_spec.tool,
                                call.arguments,
                                call.id,
                                tool_spec.timeout_ms or tool_timeout,
                            )
                        else:
                            code = call.arguments.get("code", "")
                            result = _run_python_tool(code, work_dir, tool_timeout)
                        result.call_id = call.id
                        results.append(result)
                        if verbose:
                            logger.info(
                                "Tool '%s' exit=%d stdout=%d bytes",
                                call.name,
                                result.exit_code,
                                len(result.stdout),
                            )

                    # Build continuation messages
                    assistant_msg = _extract_assistant_message(provider, data)
                    tool_result_msgs = _build_tool_result_messages(
                        provider,
                        tool_calls,
                        results,
                    )
                    # Record for chat history
                    firing_messages.append(
                        {"role": "assistant", "content": json.dumps(assistant_msg)}
                    )
                    for trm in tool_result_msgs:
                        firing_messages.append(trm)

                    # Build next request preserving conversation
                    current_messages = body.get("messages", [])
                    next_messages = [*current_messages, assistant_msg, *tool_result_msgs]
                    headers, body = _build_agent_request(
                        provider,
                        model,
                        api_key,
                        effective_prompt,
                        payload_text,
                        prior_messages=next_messages,
                        enable_tools=enable_tools,
                        include_ask_user=ask_user_enabled,
                        disable_think=think_disabled,
                        endpoint=endpoint,
                        output_ports=output_ports,
                        runtime_instruction_extra_rules=runtime_instruction_extra_rules,
                        tool_registry=tool_registry,
                        mcp_server_filter=mcp_server_filter,
                    )
                    tool_round += 1
                    attempt = 0  # reset retry counter after successful tool round
                    continue  # does NOT consume an attempt slot

                # Tool-round cap reached: model still wants tools but we
                # exhausted max_tool_rounds.  Add synthetic tool_result
                # blocks (required by Anthropic) and send one final request
                # WITHOUT tools to force a text answer.
                if tool_calls and tool_round >= max_tool_rounds:
                    if verbose:
                        logger.info(
                            "Tool-round cap (%d) reached; requesting final answer without tools",
                            max_tool_rounds,
                        )
                    # Build synthetic "budget exhausted" tool results
                    cap_results: list[AgentToolResult] = [
                        AgentToolResult(
                            call_id=call.id,
                            name=call.name,
                            stdout="",
                            stderr="Tool budget exhausted — produce your final answer now.",
                            exit_code=1,
                            error="Tool round limit reached",
                        )
                        for call in tool_calls
                    ]
                    assistant_msg = _extract_assistant_message(provider, data)
                    cap_tool_result_msgs = _build_tool_result_messages(
                        provider,
                        tool_calls,
                        cap_results,
                    )
                    current_messages = body.get("messages", [])
                    next_messages = [*current_messages, assistant_msg, *cap_tool_result_msgs]
                    headers, body = _build_agent_request(
                        provider,
                        model,
                        api_key,
                        effective_prompt,
                        payload_text,
                        prior_messages=next_messages,
                        enable_tools=False,
                        disable_think=think_disabled,
                        endpoint=endpoint,
                        output_ports=output_ports,
                        runtime_instruction_extra_rules=runtime_instruction_extra_rules,
                        tool_registry=tool_registry,
                        mcp_server_filter=mcp_server_filter,
                    )
                    attempt = 0
                    enable_tools = False  # no more tool extraction after cap
                    continue

                # Extract final response text
                if provider == "anthropic":
                    content_blocks = data.get("content", [])
                    text_parts = [
                        b["text"] for b in content_blocks if b.get("type") == "text" and "text" in b
                    ]
                    content = "\n".join(text_parts) if text_parts else ""
                    thinking_parts = [
                        b.get("thinking", "")
                        for b in content_blocks
                        if b.get("type") == "thinking" and isinstance(b.get("thinking"), str)
                    ]
                    thinking_text = "\n".join([p for p in thinking_parts if p])
                else:
                    message = data.get("choices", [{}])[0].get("message", {})
                    content = message.get("content", "")
                    if content is None:
                        content = ""
                    elif isinstance(content, list):
                        parts: list[str] = []
                        for block in content:
                            if isinstance(block, str):
                                parts.append(block)
                            elif isinstance(block, dict):
                                text_block = block.get("text")
                                if isinstance(text_block, str):
                                    parts.append(text_block)
                        content = "\n".join(parts)
                    elif not isinstance(content, str):
                        content = str(content)
                    thinking_text = ""
                    reasoning_obj = message.get("reasoning")
                    if isinstance(reasoning_obj, str):
                        thinking_text = reasoning_obj
                    elif isinstance(reasoning_obj, dict):
                        thinking_text = str(reasoning_obj.get("content", "") or "")
                    if not thinking_text and isinstance(message.get("reasoning_content"), str):
                        thinking_text = message.get("reasoning_content", "")

                if isinstance(thinking_text, str) and thinking_text.strip():
                    response_debug["thinking"] = thinking_text

                end = _reply_end(
                    _finish_reason(provider, data),
                    content if isinstance(content, str) else "",
                    thinking_text if isinstance(thinking_text, str) else "",
                    _completion_tokens(data.get("usage")),
                    sent=body,
                )
                if end is not None:
                    response_debug["replyEnd"] = end

                if not isinstance(content, str) or not content.strip():
                    try:
                        response_debug["emptyResponsePayloadPreview"] = json.dumps(
                            data, ensure_ascii=False
                        )[:2000]
                    except Exception:
                        response_debug["emptyResponsePayloadPreview"] = str(data)[:2000]
                    content = ""

                # Store accumulated usage/cost in debug metadata
                if num_requests > 0:
                    usage_summary: dict[str, Any] = {
                        "prompt_tokens": total_prompt_tokens,
                        "completion_tokens": total_completion_tokens,
                        "total_tokens": total_tokens,
                        "num_requests": num_requests,
                        "tool_rounds": tool_round,
                    }
                    if total_cache_creation_tokens or total_cache_read_tokens:
                        usage_summary["cache_creation_input_tokens"] = total_cache_creation_tokens
                        usage_summary["cache_read_input_tokens"] = total_cache_read_tokens
                    if total_cost is not None:
                        usage_summary["total_cost_usd"] = round(total_cost, 6)
                    response_debug["usage"] = usage_summary

                firing_messages.append({"role": "assistant", "content": content})
                return content, firing_messages, None, response_debug

        except httpx.HTTPStatusError as err:
            return "", firing_messages, err, response_debug
        except RuntimeError as err:
            if _is_transient_agent_error(err):
                last_error = err
                attempt += 1
                if attempt < AGENT_MAX_RETRIES:
                    backoff = _agent_retry_backoff_seconds(attempt)
                    if verbose:
                        logger.warning(
                            "Agent %s transient empty-response error; retrying (%d/%d) after %.1fs",
                            provider,
                            attempt,
                            AGENT_MAX_RETRIES - 1,
                            backoff,
                        )
                    time.sleep(backoff)
                    continue
            return "", firing_messages, err, response_debug
        except Exception as e:
            last_error = e
            attempt += 1
            if attempt < AGENT_MAX_RETRIES:
                backoff = _agent_retry_backoff_seconds(attempt)
                time.sleep(backoff)

    return "", firing_messages, last_error, response_debug


def _record_agent_chat_history(
    actor: RuntimeActor,
    agent_spec: AgentSpec,
    firing_messages: list[ChatMessage],
    *,
    verbose: bool,
) -> None:
    """Persist visible agent transcript history without changing stateless execution.

    An agent that is not stateful keeps its history to be shown, never sent,
    and as much of it as a stateful one: its context budget, the newest kept.
    The run record, the checkpoint and every entry of the firing journal
    carry it, so an unbounded one grew them with each firing.
    """

    actor.chat_history.extend(firing_messages)
    try:
        _bound_agent_chat_history(actor, agent_spec, verbose=verbose)
    finally:
        keep_reply_ends(actor)


def _bound_agent_chat_history(actor: RuntimeActor, agent_spec: AgentSpec, *, verbose: bool) -> None:
    if not agent_spec.stateful:
        bound_chat_history(actor.chat_history, agent_spec.context_budget)
        return

    transport_mode = _normalize_agent_transport(agent_spec)
    if agent_spec.truncation_strategy == "summarize" and transport_mode == "http":
        provider, model = _resolve_provider_model(agent_spec)
        cfg = _read_agent_config(provider)
        endpoint = (
            agent_spec.endpoint
            or cfg.get("endpoint")
            or _PROVIDER_DEFAULTS.get(provider, _PROVIDER_DEFAULTS["openai"])["endpoint"]
        )
        api_key = cfg.get("token") or _resolve_api_key(provider)
        said: set[str] = actor.summary_warnings

        def warn(kind: str, text: str) -> None:
            # Once for each kind, for each agent of a run.
            if kind not in said:
                said.add(kind)
                say(f"[wfpy][agent] {actor.name} ({actor.meta.name}) warning: {text}", flush=True)

        summarize_chat_history(
            actor.chat_history,
            agent_spec.context_budget,
            provider,
            model,
            endpoint,
            api_key,
            timeout_ms=30_000,
            verbose=verbose,
            warn=warn,
        )
        return

    if agent_spec.truncation_strategy == "summarize" and transport_mode != "http" and verbose:
        logger.info(
            "Agent %s uses transport=%s; falling back to sliding chat truncation",
            actor.name,
            transport_mode,
        )
    trim_chat_history(actor.chat_history, agent_spec.context_budget)


# ── Agent step (fire one agent actor) ────────────────────────────────────


