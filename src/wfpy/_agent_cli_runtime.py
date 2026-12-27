"""Internal helpers for CLI-based agent transports."""

from __future__ import annotations

import dataclasses
import errno
import json
import logging
import os
import queue
import re
import shlex
import subprocess
import tempfile
import threading
import time
import types
from typing import Any

from wfpy import _child_group, _run_folder
from wfpy._generation_runtime import GENERATION_TRANSPORTS
from wfpy._generation_runtime import start_summary as _generation_start_summary
from wfpy._stdio_runtime import say
from wfpy.core import AgentSpec

#: Every name ``transport=`` takes, to the transport it is: the canonical
#: names, and the other spellings of each. The sidecar gives it to an editor
#: (`_generation_runtime.agent_transports`).
TRANSPORT_ALIASES: dict[str, str] = {
    "http": "http",
    "openai": "http",
    "openai-http": "http",
    "opencode": "opencode-acp",
    "opencode-cli": "opencode-cli",
    "opencode-acp": "opencode-acp",
    # The ACP transport is generic: which agent it spawns is the connector
    # (`wfpy connectors`); opencode-acp is its older name.
    "acp": "opencode-acp",
    "claude": "claude-cli",
    "claude-code": "claude-cli",
    "claude-cli": "claude-cli",
    "codex": "codex-cli",
    "codex-cli": "codex-cli",
    # Offline: fires the actor and emits port-shaped values without a model.
    "mock": "mock",
    "offline": "mock",
    # A generation model (image, video): `_generation_runtime`.
    **{name: name for name in GENERATION_TRANSPORTS},
}


def _normalize_agent_transport(spec: AgentSpec) -> str:
    """Normalize and validate the agent transport selection."""

    raw = str(spec.transport or "http").strip().lower()
    aliases = TRANSPORT_ALIASES
    normalized = aliases.get(raw)
    if normalized is None:
        raise ValueError(
            f"Unsupported agent transport '{spec.transport}'. "
            "Supported values: http, acp (opencode-acp), opencode-cli, claude-cli, "
            f"codex-cli, mock, {', '.join(GENERATION_TRANSPORTS)}."
        )
    return normalized


def _normalize_cli_tools_mode(spec: AgentSpec, options: dict[str, Any] | None = None) -> str:
    """Normalize CLI tool mode for non-http transports.

    Modes:
    - ``wfpy-none``: keep wfpy deterministic single-response behavior
    - ``native``: allow backend-native tool execution where supported
    """

    opts = options or {}
    raw = (
        str(opts.get("agent_cli_tools_mode") or spec.cli_tools_mode or "wfpy-none").strip().lower()
    )
    aliases = {
        "wfpy-none": "wfpy-none",
        "none": "wfpy-none",
        "disabled": "wfpy-none",
        "off": "wfpy-none",
        "native": "native",
        "on": "native",
        "enabled": "native",
    }
    normalized = aliases.get(raw)
    if normalized is None:
        raise ValueError(
            f"Unsupported cli_tools_mode '{raw}'. Supported values: wfpy-none, native."
        )
    return normalized


_VARIANT_FLAG_CACHE: dict[tuple[tuple[str, ...], str], bool] = {}


def _opencode_run_takes_variant(opencode_argv: tuple[str, ...], env: dict[str, str]) -> bool:
    """Whether this opencode's `run` takes `--variant` (opencode 1.x) or only
    `--model provider/model#variant` (opencode 2), read from `run --help`
    with the environment the run will have, once per command and PATH. A
    help that says neither keeps the flag; one that cannot be read (not
    found, too slow) keeps it too, and is read again next time."""
    key = (opencode_argv, env.get("PATH", ""))
    if key in _VARIANT_FLAG_CACHE:
        return _VARIANT_FLAG_CACHE[key]
    try:
        result = _child_group.run([*opencode_argv, "run", "--help"], capture_output=True,
                                stdin=subprocess.DEVNULL,
                                text=True, timeout=30, check=False, env=env)
    except (OSError, subprocess.SubprocessError):
        return True
    text = f"{result.stdout}\n{result.stderr}"
    takes = "--variant" in text or "#variant" not in text
    _VARIANT_FLAG_CACHE[key] = takes
    return takes


def _expand_command(raw: str, default_executable: str) -> list[str]:
    """Expand a configurable command string into argv."""

    text = str(raw).strip()
    if not text:
        return [default_executable]
    expanded = shlex.split(text)
    return expanded or [default_executable]


def _extract_text_from_json_output(raw_stdout: str) -> str | None:
    """Best-effort extraction of textual content from JSON CLI output."""

    text = raw_stdout.strip()
    if not text:
        return ""
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        return None

    if isinstance(parsed, str):
        return parsed
    if isinstance(parsed, dict):
        for key in ("text", "content", "output", "response"):
            value = parsed.get(key)
            if isinstance(value, str) and value.strip():
                return value
        message = parsed.get("message")
        if isinstance(message, str) and message.strip():
            return message
        if isinstance(message, dict):
            message_text = message.get("content") or message.get("text")
            if isinstance(message_text, str) and message_text.strip():
                return message_text
        return text
    if isinstance(parsed, list):
        parts: list[str] = []
        for item in parsed:
            if isinstance(item, str) and item.strip():
                parts.append(item)
            elif isinstance(item, dict):
                for key in ("text", "content"):
                    value = item.get(key)
                    if isinstance(value, str) and value.strip():
                        parts.append(value)
        if parts:
            return "\n".join(parts)
        return text
    return text


def _build_cli_prompt(effective_prompt: str, payload_text: str) -> str:
    """Build a deterministic prompt for CLI transports."""

    return f"{effective_prompt}\n\nRuntime payload (strict JSON):\n{payload_text}"


def _build_cli_prompt_with_tools_mode(
    effective_prompt: str,
    payload_text: str,
    cli_tools_mode: str,
    *,
    ask_user: bool = False,
) -> str:
    """Build prompt and enforce deterministic JSON contract for wfpy-none mode.

    `ask_user` says the agent is served the `ask_user` tool for this turn
    (over MCP, on ACP). The policy then leaves that one tool to it: it is how
    the agent puts a question to the user, and "no MCP" forbade it.
    """

    base = _build_cli_prompt(effective_prompt, payload_text)
    if cli_tools_mode == "native":
        return base
    if ask_user:
        from wfpy._ask_user_mcp import SERVER_NAME, TOOL_NAME

        # Named with its server too: an agent may list an MCP tool under
        # both (OpenCode shows `<server>_<tool>`).
        return (
            f"{base}\n\n"
            "Tool policy: wfpy-none. Do not use external tools, shell commands, or MCP, "
            f"except the {TOOL_NAME} tool of the {SERVER_NAME} MCP server: use it to put "
            "a question to the user. Return only final strict JSON output."
        )
    return (
        f"{base}\n\n"
        "Tool policy: wfpy-none. Do not use external tools, shell commands, or MCP. "
        "Return only final strict JSON output."
    )


def _is_argument_list_too_long(exc: OSError) -> bool:
    """Return True when a CLI spawn failed because argv exceeded OS limits."""

    if getattr(exc, "errno", None) == errno.E2BIG:
        return True
    return "argument list too long" in str(exc).lower()


def _opencode_prompt_file_message(filename: str) -> str:
    """Return the short fallback instruction used with attached prompt files."""

    return (
        f"The full wfpy task instructions are attached in `{filename}`. "
        "Read that attached file completely and follow it exactly. "
        "Return only the final response requested by that file."
    )


def _resolve_opencode_prompt_stage_dir(options: dict[str, Any] | None = None) -> str | None:
    """Choose a workspace-local directory for attached OpenCode prompts when possible."""

    opts = options or {}
    candidate_roots: list[str] = []

    debug_dir = str(opts.get("agent_debug_dir") or "").strip()
    if debug_dir:
        candidate_roots.append(os.path.join(debug_dir, "work", "_opencode_prompts"))

    run_out_dir = str(_run_folder.current() or "").strip()
    if run_out_dir:
        candidate_roots.append(os.path.join(run_out_dir, "work", "_opencode_prompts"))

    for candidate in candidate_roots:
        try:
            os.makedirs(candidate, exist_ok=True)
        except OSError:
            continue
        return candidate

    return None


# ── Streaming opencode JSONL event processor ───────────────────────────


def _process_opencode_event(
    line: str,
    *,
    text_parts: list[str],
    debug_meta: dict[str, Any],
    emit_prefix: str = "[wfpy][opencode]",
) -> None:
    """Process one JSONL event line from opencode's stdout.

    Updates *text_parts* and *debug_meta* in-place and emits real-time
    output for thinking, tool-call, and tool-result events.
    """

    try:
        event = json.loads(line)
    except json.JSONDecodeError:
        debug_meta["opencodeParseErrors"] = debug_meta.get("opencodeParseErrors", 0) + 1
        return
    if not isinstance(event, dict):
        return

    debug_meta["_opencodeParsedCount"] = debug_meta.get("_opencodeParsedCount", 0) + 1

    event_type = str(event.get("type", "")).strip().lower()
    if event_type:
        event_type_counts: dict[str, int] = debug_meta.setdefault("opencodeEventTypes", {})
        event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1

    part = event.get("part")
    event_text: str | None = None
    if isinstance(part, dict):
        part_text = part.get("text")
        if isinstance(part_text, str) and part_text:
            event_text = part_text
    if event_text is None:
        top_text = event.get("text")
        if isinstance(top_text, str) and top_text:
            event_text = top_text

    # ── Real-time emission ──────────────────────────────────────────
    if event_type in ("thinking", "reasoning") and event_text:
        preview = event_text[:200]
        say(f"{emit_prefix} thinking: {preview}", flush=True)
    elif event_type in ("tool_call", "tool_use", "mcp_call"):
        tool_name = ""
        if isinstance(part, dict):
            tool_name = str(
                part.get("name") or part.get("tool") or part.get("toolName") or ""
            ).strip()
        if not tool_name:
            tool_name = str(
                event.get("name") or event.get("tool") or event.get("toolName") or ""
            ).strip()
        server = ""
        if isinstance(part, dict):
            server = str(
                part.get("server") or part.get("mcpServer") or part.get("serverName") or ""
            ).strip()
        label = f"{server}.{tool_name}" if server and tool_name else (tool_name or event_type)
        say(f"{emit_prefix} tool: {label}", flush=True)
    elif event_type in ("tool_result", "result") and event_text:
        preview = event_text[:120]
        say(f"{emit_prefix} result: {preview}", flush=True)

    # ── Accumulate text for final response ──────────────────────────
    if event_text:
        text_parts.append(event_text)

    # ── Tokens / usage from step_finish ─────────────────────────────
    if event_type == "step_finish" and isinstance(part, dict):
        tokens = part.get("tokens")
        if isinstance(tokens, dict):
            debug_meta.setdefault("usage", {
                "total_tokens": int(tokens.get("total", 0) or 0),
                "prompt_tokens": int(tokens.get("input", 0) or 0),
                "completion_tokens": int(tokens.get("output", 0) or 0),
                "num_requests": 1,
                "tool_rounds": 0,
            })

    # ── Tool / MCP metadata for debug ───────────────────────────────
    for container in (event, part):
        if not isinstance(container, dict):
            continue

        # session ID
        session_value = (
            container.get("sessionID")
            or container.get("sessionId")
            or container.get("session_id")
        )
        session_obj = container.get("session")
        if not session_value and isinstance(session_obj, dict):
            session_value = (
                session_obj.get("id")
                or session_obj.get("sessionID")
                or session_obj.get("sessionId")
            )
        if isinstance(session_value, str) and session_value.strip():
            debug_meta["opencodeSessionID"] = session_value.strip()

        # tool name
        evt_tool_name = container.get("name") or container.get("tool") or container.get("toolName")
        if isinstance(evt_tool_name, str) and evt_tool_name.strip():
            tool_names: set[str] = debug_meta.setdefault("_tool_names", set())
            tool_names.add(evt_tool_name.strip())

        # server name
        server_name = (
            container.get("server") or container.get("mcpServer") or container.get("serverName")
        )
        if isinstance(server_name, str) and server_name.strip():
            servers: set[str] = debug_meta.setdefault("_mcp_servers", set())
            servers.add(server_name.strip())

    # track tool/mcp events
    if event_type.startswith("tool") or "tool" in event_type or "mcp" in event_type:
        debug_meta["opencodeToolEvents"] = debug_meta.get("opencodeToolEvents", 0) + 1


def _finalise_opencode_debug_meta(debug_meta: dict[str, Any]) -> None:
    """Convert internal tracking sets to sorted lists in *debug_meta*."""

    tool_names: set[str] = debug_meta.pop("_tool_names", set())
    mcp_servers: set[str] = debug_meta.pop("_mcp_servers", set())
    debug_meta.pop("_opencodeParsedCount", None)

    if tool_names:
        debug_meta["opencodeToolNames"] = sorted(tool_names)
    if mcp_servers:
        debug_meta["opencodeMcpServers"] = sorted(mcp_servers)


# ── Low-level streaming Popen wrapper ──────────────────────────────────


def _run_opencode_process(
    cmd: list[str],
    *,
    timeout_s: float,
    env: dict[str, str],
    emit_prefix: str = "[wfpy][opencode]",
) -> tuple[str, dict[str, Any], int, str]:
    """Spawn *open code*, stream JSONL events, return (text, debug, rc, stderr).

    Real-time thinking, tool-call, and tool-result events are printed to stdout
    with *emit_prefix*.
    """

    text_parts: list[str] = []
    debug_meta: dict[str, Any] = {}
    stderr_chunks: list[str] = []

    try:
        # The run's own stdin is not the agent's. `opencode run` waits for a
        # stdin that is not a terminal to end before it starts: behind a
        # parent that keeps the pipe open (an IDE) the firing waited with it.
        # A group of its own: the Ctrl-C a terminal sends to wfpy's group
        # does not end the turn the first stop waits for (`_child_group`).
        proc = _child_group.popen(
            cmd,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=env,
        )
    except FileNotFoundError:
        raise
    except OSError:
        raise

    line_queue: queue.Queue[str | None] = queue.Queue()
    stderr_queue: queue.Queue[str | None] = queue.Queue()

    def _reader(pipe: Any, target_queue: queue.Queue[str | None]) -> None:
        try:
            for line in pipe:
                target_queue.put(line)
        except (ValueError, OSError):
            pass
        finally:
            target_queue.put(None)

    reader = threading.Thread(target=_reader, args=(proc.stdout, line_queue), daemon=True)
    reader.start()
    stderr_reader = threading.Thread(
        target=_reader, args=(proc.stderr, stderr_queue), daemon=True
    )
    stderr_reader.start()

    deadline = time.monotonic() + timeout_s
    text_done = False
    stderr_done = False

    try:
        while not (text_done and stderr_done):
            if not text_done:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(cmd, timeout_s)
                try:
                    raw_line = line_queue.get(timeout=min(remaining, 0.2))
                except queue.Empty:
                    continue
                if raw_line is None:
                    text_done = True
                else:
                    line = raw_line.rstrip("\n\r")
                    if line:
                        _process_opencode_event(
                            line,
                            text_parts=text_parts,
                            debug_meta=debug_meta,
                            emit_prefix=emit_prefix,
                        )

            if not stderr_done:
                try:
                    raw_line = stderr_queue.get(timeout=0.05)
                except queue.Empty:
                    continue
                if raw_line is None:
                    stderr_done = True
                else:
                    stderr_chunks.append(raw_line)

        reader.join(timeout=2)
        stderr_reader.join(timeout=2)
        proc.wait(timeout=5)

    except subprocess.TimeoutExpired:
        try:
            proc.kill()
        except OSError:
            pass
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass
        try:
            reader.join(timeout=2)
        except RuntimeError:
            pass
        raise
    finally:
        _child_group.ended(proc)

    returncode = proc.returncode
    stderr_text = "".join(stderr_chunks)

    if returncode < 0 and returncode > -256:
        raise OSError(-returncode, os.strerror(-returncode))

    _finalise_opencode_debug_meta(debug_meta)

    content = "\n".join(part for part in text_parts if part.strip()).strip()
    parsed_count = debug_meta.get("_opencodeParsedCount", 0)
    parse_errors = debug_meta.get("opencodeParseErrors", 0)
    if not content:
        debug_meta.pop("opencodeParseErrors", None)
        if parsed_count == 0 or parse_errors > 0:
            # fall back to raw — but with streaming there's no saved raw text
            debug_meta["opencodeRawFallback"] = True
        else:
            debug_meta["opencodeNoTextEvent"] = True

    return content, debug_meta, returncode, stderr_text


def _run_opencode_with_attached_prompt(
    cmd_base: list[str],
    full_prompt: str,
    *,
    timeout_s: float,
    env: dict[str, str],
    prompt_stage_dir: str | None = None,
) -> tuple[str, dict[str, Any], int, str, list[str]]:
    """Retry OpenCode with the prompt staged to a temp file (streaming)."""

    prompt_path: str | None = None
    prompt_dir: tempfile.TemporaryDirectory[str] | None = None
    try:
        prompt_dir = tempfile.TemporaryDirectory(
            prefix="wfpy_opencode_prompt_",
            dir=prompt_stage_dir,
        )
        prompt_path = os.path.join(prompt_dir.name, "wfpy_prompt.txt")
        with open(prompt_path, "w", encoding="utf-8") as tmp:
            tmp.write(full_prompt)
        fallback_cmd = [
            *cmd_base,
            "--file",
            prompt_path,
            "--",
            _opencode_prompt_file_message(os.path.basename(prompt_path)),
        ]
        content, debug, rc, stderr_text = _run_opencode_process(
            fallback_cmd,
            timeout_s=timeout_s,
            env=env,
        )
        return content, debug, rc, stderr_text, fallback_cmd
    finally:
        if prompt_dir is not None:
            try:
                prompt_dir.cleanup()
            except OSError:
                pass


# ── Public entry points ───────────────────────────────────────────────────


def _parse_opencode_json_events(raw_stdout: str) -> tuple[str, dict[str, Any]]:
    """Parse JSONL events emitted by `opencode run --format json`."""

    text_parts: list[str] = []
    usage: dict[str, Any] = {}
    parse_errors = 0
    parsed_event_count = 0
    event_type_counts: dict[str, int] = {}
    tool_event_count = 0
    tool_names: set[str] = set()
    mcp_server_names: set[str] = set()
    opencode_session_id: str | None = None
    lines = [line for line in raw_stdout.splitlines() if line.strip()]

    for line in lines:
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            parse_errors += 1
            continue
        if not isinstance(event, dict):
            continue
        parsed_event_count += 1

        event_type = str(event.get("type", "")).strip().lower()
        if event_type:
            event_type_counts[event_type] = event_type_counts.get(event_type, 0) + 1
        part = event.get("part")
        event_text: str | None = None
        if isinstance(part, dict):
            part_text = part.get("text")
            if isinstance(part_text, str) and part_text:
                event_text = part_text
        if event_text is None:
            top_text = event.get("text")
            if isinstance(top_text, str) and top_text:
                event_text = top_text
        if event_text:
            text_parts.append(event_text)

        if event_type == "step_finish" and isinstance(part, dict):
            tokens = part.get("tokens")
            if isinstance(tokens, dict):
                usage = {
                    "total_tokens": int(tokens.get("total", 0) or 0),
                    "prompt_tokens": int(tokens.get("input", 0) or 0),
                    "completion_tokens": int(tokens.get("output", 0) or 0),
                    "num_requests": 1,
                    "tool_rounds": 0,
                }

        if event_type.startswith("tool") or "tool" in event_type or "mcp" in event_type:
            tool_event_count += 1

        for container in (event, part):
            if not isinstance(container, dict):
                continue
            session_value = (
                container.get("sessionID")
                or container.get("sessionId")
                or container.get("session_id")
            )
            session_obj = container.get("session")
            if not session_value and isinstance(session_obj, dict):
                session_value = (
                    session_obj.get("id")
                    or session_obj.get("sessionID")
                    or session_obj.get("sessionId")
                )
            if isinstance(session_value, str) and session_value.strip():
                opencode_session_id = session_value.strip()
            tool_name = container.get("name") or container.get("tool") or container.get("toolName")
            if isinstance(tool_name, str) and tool_name.strip():
                tool_names.add(tool_name.strip())
            server_name = (
                container.get("server") or container.get("mcpServer") or container.get("serverName")
            )
            if isinstance(server_name, str) and server_name.strip():
                mcp_server_names.add(server_name.strip())

    debug_meta: dict[str, Any] = {}
    if usage:
        debug_meta["usage"] = usage
    if parse_errors:
        debug_meta["opencodeParseErrors"] = parse_errors
    if event_type_counts:
        debug_meta["opencodeEventTypes"] = event_type_counts
    if tool_event_count:
        debug_meta["opencodeToolEvents"] = tool_event_count
    if tool_names:
        debug_meta["opencodeToolNames"] = sorted(tool_names)
    if mcp_server_names:
        debug_meta["opencodeMcpServers"] = sorted(mcp_server_names)
    if opencode_session_id:
        debug_meta["opencodeSessionID"] = opencode_session_id
        # The CLI runs in this process's directory, as `opencode` would.
        session = _agent_session_record(opencode_session_id, "opencode", os.getcwd())
        if session is not None:
            debug_meta["agentSession"] = session

    content = "\n".join(part for part in text_parts if part.strip()).strip()
    if not content and raw_stdout.strip():
        if parsed_event_count == 0 or parse_errors > 0:
            content = raw_stdout.strip()
            debug_meta["opencodeRawFallback"] = True
        else:
            debug_meta["opencodeNoTextEvent"] = True

    return content, debug_meta


def _invoke_agent_opencode_cli(
    spec: AgentSpec,
    payload_text: str,
    verbose: bool,
    *,
    effective_prompt: str,
    plan_options: dict[str, Any] | None = None,
    session_id: str | None = None,
    continue_session: bool = False,
) -> tuple[str, list[dict[str, str]], Exception | None, dict[str, Any]]:
    """Invoke agent through OpenCode CLI non-interactively (streaming)."""

    del verbose

    options = plan_options or {}
    cli_tools_mode = _normalize_cli_tools_mode(spec, options)
    timeout_s = spec.timeout_ms / 1000
    model = str(spec.model or "").strip()
    opencode_argv = _expand_command(str(options.get("agent_cli_opencode_command", "")).strip(), "opencode")
    cmd_base = [*opencode_argv, "run", "--format", "json"]

    env = _run_folder.environ()
    if spec.endpoint:
        env["OPENCODE_BASE_URL"] = spec.endpoint
    if spec.provider:
        env["OPENCODE_PROVIDER"] = spec.provider

    # Merge workflow @config env so agent subprocesses inherit CANN_HOME, etc.
    wf_env = options.get("_wf_env")
    if isinstance(wf_env, dict):
        env.update(wf_env)

    variant = str(getattr(spec, 'variant', '') or '').strip()
    # A level that does not reach opencode, for every debug record below.
    level_meta: dict[str, Any] = {}
    variant_flag = bool(variant) and _opencode_run_takes_variant(tuple(opencode_argv), env)
    if variant and not variant_flag:
        # OpenCode 2 dropped `--variant`: the level is part of the model,
        # `provider/model#variant`, so it needs a model to ride on.
        if model and "#" not in model:
            model = f"{model}#{variant}"
        elif not model:
            level_meta["opencodeVariantDropped"] = variant
            logging.getLogger(__name__).warning(f"Reasoning level {variant!r} not applied: this opencode takes it only as "
                                                "part of the model (provider/model#variant) and the agent names no model")
        elif model.rsplit("#", 1)[1] != variant:
            level_meta["opencodeVariantDropped"] = variant
            logging.getLogger(__name__).warning(f"Reasoning level {variant!r} not applied: the model {model!r} "
                                                "names its own")
    if model:
        cmd_base.extend(["--model", model])
    if variant_flag:
        cmd_base.extend(["--variant", variant])
    configured_agent = str(options.get("agent_cli_opencode_agent", "")).strip()
    if configured_agent:
        cmd_base.extend(["--agent", configured_agent])
    extra_args_raw = str(options.get("agent_cli_opencode_args", "")).strip()
    if extra_args_raw:
        cmd_base.extend(shlex.split(extra_args_raw))

    normalized_session_id = str(session_id or "").strip()
    if normalized_session_id:
        cmd_base.extend(["--session", normalized_session_id])
    elif continue_session:
        cmd_base.append("--continue")

    if cli_tools_mode == "native":
        native_args_raw = str(options.get("agent_cli_opencode_native_args", "")).strip()
        if native_args_raw:
            cmd_base.extend(shlex.split(native_args_raw))

    full_prompt = _build_cli_prompt_with_tools_mode(
        effective_prompt,
        payload_text,
        cli_tools_mode,
    )
    cmd = [*cmd_base, full_prompt]
    prompt_stage_dir = _resolve_opencode_prompt_stage_dir(options)

    dispatched_cmd = cmd
    prompt_dispatch = "argv"
    response_text = ""
    debug_meta: dict[str, Any] = {}
    stderr_text = ""
    returncode = -1

    try:
        response_text, debug_meta, returncode, stderr_text = _run_opencode_process(
            cmd,
            timeout_s=timeout_s,
            env=env,
        )
    except FileNotFoundError as exc:
        err = RuntimeError("Agent transport 'opencode-cli' requires 'opencode' executable on PATH.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                **level_meta,
                "transport": "opencode-cli",
                "command": cmd,
                "error": str(exc),
            },
        )
    except OSError as exc:
        if _is_argument_list_too_long(exc):
            try:
                response_text, debug_meta, returncode, stderr_text, dispatched_cmd = (
                    _run_opencode_with_attached_prompt(
                        cmd_base,
                        full_prompt,
                        timeout_s=timeout_s,
                        env=env,
                        prompt_stage_dir=prompt_stage_dir,
                    )
                )
                prompt_dispatch = "attached-file"
            except FileNotFoundError as retry_exc:
                err = RuntimeError(
                    "Agent transport 'opencode-cli' requires 'opencode' executable on PATH."
                )
                return (
                    "",
                    [{"role": "user", "content": payload_text}],
                    err,
                    {
                        **level_meta,
                        "transport": "opencode-cli",
                        "command": cmd_base,
                        "error": str(retry_exc),
                        "promptDispatch": "attached-file",
                    },
                )
            except OSError as retry_exc:
                err = RuntimeError(
                    f"OpenCode CLI invocation failed before launch: {retry_exc}. "
                    "The effective prompt likely exceeded the OS argument limit."
                )
                return (
                    "",
                    [{"role": "user", "content": payload_text}],
                    err,
                    {
                        **level_meta,
                        "transport": "opencode-cli",
                        "command": cmd_base,
                        "error": str(retry_exc),
                        "promptDispatch": "attached-file",
                    },
                )
            except subprocess.TimeoutExpired as retry_exc:
                err = RuntimeError(f"OpenCode CLI timed out after {spec.timeout_ms}ms.")
                return (
                    "",
                    [{"role": "user", "content": payload_text}],
                    err,
                    {
                        **level_meta,
                        "transport": "opencode-cli",
                        "command": cmd_base,
                        "error": str(retry_exc),
                        "promptDispatch": "attached-file",
                    },
                )
        else:
            err = RuntimeError(
                f"OpenCode CLI invocation failed before launch: {exc}. "
                "The effective prompt likely exceeded the OS argument limit."
            )
            return (
                "",
                [{"role": "user", "content": payload_text}],
                err,
                {
                    **level_meta,
                    "transport": "opencode-cli",
                    "command": cmd,
                    "error": str(exc),
                },
            )
    except subprocess.TimeoutExpired as exc:
        err = RuntimeError(f"OpenCode CLI timed out after {spec.timeout_ms}ms.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                **level_meta,
                "transport": "opencode-cli",
                "command": cmd,
                "error": str(exc),
            },
        )

    debug_meta.update(level_meta)
    debug_meta["transport"] = "opencode-cli"
    debug_meta["cliToolsMode"] = cli_tools_mode
    debug_meta["command"] = dispatched_cmd
    debug_meta["exitCode"] = returncode
    debug_meta["promptDispatch"] = prompt_dispatch
    if normalized_session_id:
        debug_meta["opencodeSessionIDRequested"] = normalized_session_id
    elif continue_session:
        debug_meta["opencodeContinueSession"] = True
    if stderr_text:
        debug_meta["stderr"] = stderr_text

    firing_messages = [
        {"role": "user", "content": payload_text},
        {"role": "assistant", "content": response_text},
    ]

    if returncode != 0:
        err_msg = stderr_text.strip() if stderr_text.strip() else f"exit code {returncode}"
        err = RuntimeError(f"OpenCode CLI invocation failed: {err_msg}")
        return response_text, firing_messages, err, debug_meta

    if not response_text.strip():
        err = RuntimeError("OpenCode CLI returned empty response content")
        return response_text, firing_messages, err, debug_meta

    return response_text, firing_messages, None, debug_meta


def _with_opencode_model(config: str | None, model: str) -> str:
    """OPENCODE_CONFIG_CONTENT with `model` set, the rest of a configuration
    already there (a connector's `env` may carry providers) kept."""
    try:
        merged = json.loads(config) if config else {}
    except ValueError:
        merged = {}
    if not isinstance(merged, dict):
        merged = {}
    merged["model"] = model
    return json.dumps(merged)


def _with_model(spec: Any, model: str | None) -> Any:
    """`spec` with `model`, unchanged when it already has that one."""
    if getattr(spec, "model", None) == model:
        return spec
    if dataclasses.is_dataclass(spec) and not isinstance(spec, type):
        return dataclasses.replace(spec, model=model)
    copy = types.SimpleNamespace(**vars(spec))
    copy.model = model
    return copy


def _acp_connector(spec: AgentSpec, options: dict[str, Any]) -> Any:
    """The connector an ACP agent spawns: the agent's own `connector`, else the
    run's `acp_connector`, resolved among the connectors the workspace sees
    (`wfpy.connectors`). When neither names one and the run gives no command
    line of its own, OpenCode's table of a connectors file, as the IDE would
    name it (`connectors.run_default`); None when there is none either."""
    from wfpy.connectors import load_connectors, resolve_connector, run_default

    source = options.get("source_path")
    name = str(getattr(spec, "connector", "") or options.get("acp_connector") or "").strip()
    if not name and not _acp_command_given(options):
        name = run_default(source) or ""
    if not name:
        return None
    return resolve_connector(name, load_connectors(source))


def _acp_command_given(options: dict[str, Any]) -> bool:
    """Whether the run gives the ACP agent's command line itself
    (`--agent-cli-acp-command`, or the OpenCode executable with
    `--agent-cli-opencode-command`): a connectors file's default does not
    replace it."""
    return any(
        str(options.get(key, "") or "").strip()
        for key in ("agent_cli_acp_command", "agent_cli_opencode_command")
    )


def _agent_session_record(
    session_id: Any, connector_name: str | None, cwd: str
) -> dict[str, Any] | None:
    """Which agent session a firing talked to, so it can be opened again in
    the agent's own CLI: its id (the agent's own -- the ACP adapters keep
    it), the connector that ran it (None for an explicit command line) and
    the directory it ran in (Claude Code looks its sessions up by it)."""
    sid = str(session_id or "").strip()
    if not sid:
        return None
    record: dict[str, Any] = {"id": sid, "cwd": os.path.abspath(cwd)}
    if connector_name:
        record["connector"] = connector_name
    return record


def _acp_connector_name(options: dict[str, Any], connector: Any) -> str | None:
    """The connector an ACP firing ran: the one resolved, else the default
    (OpenCode); None when an explicit command line was given instead."""
    if str(options.get("agent_cli_acp_command", "") or "").strip():
        return None
    if connector is not None:
        return str(connector.name)
    from wfpy.connectors import DEFAULT_CONNECTOR

    return DEFAULT_CONNECTOR


# The CLI transports that pass the agent's `model` on (`--model`). `codex-cli`
# does not: Codex runs with the model of its own configuration.
_CLI_TRANSPORTS_TOLD_THE_MODEL = frozenset({"opencode-cli", "claude-cli"})


def _agent_start_summary(spec: AgentSpec, options: dict[str, Any]) -> str:
    """What the start line of a firing says the agent runs through.

    The HTTP transport calls a provider's endpoint with a model, and names
    both (the default of each where the agent names none: that is what is
    called). Every other transport hands the firing to an agent that has a
    model of its own: the line names the transport, for ACP the connector
    (or the command line given in its place), and a model only where the
    firing tells the agent one. It said ``provider=openai, model=gpt-4o``
    for all of them, of an agent that names no model.

    This is one line of a log. It reads what the firing will read and does
    not fail the firing: a connector that cannot be resolved is named as it
    was written, and the firing reports it.
    """

    from wfpy._agent_request_runtime import _resolve_provider_model

    transport = _normalize_agent_transport(spec)
    if transport == "http":
        provider, model = _resolve_provider_model(spec)
        return f"provider={provider}, model={model}"
    if transport in GENERATION_TRANSPORTS:
        return _generation_start_summary(spec, options)
    model = str(spec.model or "").strip()
    if transport == "opencode-acp":
        parts = ["transport=acp"]
        command = str(options.get("agent_cli_acp_command", "") or "").strip()
        named = str(getattr(spec, "connector", "") or options.get("acp_connector") or "").strip()
        # The connector is resolved with a command line given too: the firing
        # does so, and tells the agent the connector's model either way.
        try:
            connector = _acp_connector(spec, options)
        except Exception:
            connector = None
        if connector is not None and not model:
            model = str(connector.model or "").strip()
        if command:
            parts.append(f"command={shlex.split(command)[0]}")
        else:
            parts.append(f"connector={named or _acp_connector_name(options, connector)}")
    else:
        parts = [f"transport={transport}"]
        if transport not in _CLI_TRANSPORTS_TOLD_THE_MODEL:
            model = ""
    if model:
        parts.append(f"model={model}")
    return ", ".join(parts)


_UNRESOLVED: Any = object()


def _acp_agent_argv(
    options: dict[str, Any], spec: AgentSpec | None = None, *, connector: Any = _UNRESOLVED
) -> list[str]:
    """The ACP agent's command line: the `agent_cli_acp_command` option
    verbatim (any agent speaking ACP over stdio), else the connector the
    agent or the run names, else the OpenCode command's `acp` subcommand.
    `connector` is the one `_acp_connector` resolved for the firing, so that
    the command line and the connector come from one reading of the files;
    left out, it is resolved here."""
    raw = str(options.get("agent_cli_acp_command", "") or "").strip()
    if raw:
        return shlex.split(raw)
    if connector is _UNRESOLVED:
        connector = _acp_connector(spec, options) if spec is not None else None
    if connector is not None:
        return list(connector.argv)
    return [
        _expand_command(str(options.get("agent_cli_opencode_command", "")).strip(), "opencode")[0],
        "acp",
    ]


def _cli_fallback_options(
    options: dict[str, Any], agent_argv: list[str], connector: Any
) -> dict[str, Any]:
    """The options of the OpenCode CLI an ACP firing falls back to. When the
    agent spawned was its connector's, the CLI is that connector's OpenCode
    (its command line without the `acp` subcommand), unless the run names an
    OpenCode command of its own, and it runs with the connector's `env` over
    the workflow's. Else the run's own options: the CLI ran `opencode` from
    the PATH without the connector's environment, beside an ACP agent that
    a connector started from another path with another environment."""
    if connector is None or agent_argv != list(connector.argv):
        return options
    fallback = dict(options)
    own = str(options.get("agent_cli_opencode_command", "") or "").strip()
    if not own and len(agent_argv) > 1 and agent_argv[-1] == "acp":
        fallback["agent_cli_opencode_command"] = shlex.join(agent_argv[:-1])
    if connector.env:
        wf_env = options.get("_wf_env")
        fallback["_wf_env"] = {**(wf_env if isinstance(wf_env, dict) else {}), **connector.env}
    return fallback


def _acp_agent_is_opencode(agent_argv: list[str], opencode_command: str, connector: Any) -> bool:
    """Whether the ACP agent is OpenCode, the one agent with a CLI to fall back
    on: the connector says so when it is the one spawned, else the command."""
    if connector is not None and agent_argv == list(connector.argv):
        return bool(connector.http_api)
    return agent_argv[0] == opencode_command


def _acp_permission_handler(spec: AgentSpec, options: dict[str, Any]) -> Any:
    """Who answers the agent's permission requests over ACP.

    An agent declared with ``ask_permissions=True`` puts them to the user
    through the elicitation seam (the closure ``runner._step_agent`` injects
    as ``_wf_elicit``): the question is the tool call's title, the choices
    the options the agent offered, and the answer is matched to an option by
    name, id or number; a declined or unmatched answer is the reject option.
    Otherwise the ``agent_cli_acp_permissions`` option decides: ``allow``
    (the default, each request allowed once) or ``reject``. ``ask_user``
    alone does not route them: a workflow's agent writing its files is not
    a question, and the user's questions come through the ``ask_user`` tool
    (`_ask_user_mcp`) instead.
    """
    from wfpy._elicitation_runtime import ElicitationCancelled
    from wfpy.acp_client import option_of_kind

    ask = options.get("_wf_elicit") if getattr(spec, "ask_permissions", False) else None
    if callable(ask):

        def via_user(title: str, offered: list[dict[str, str]]) -> str | None:
            choices = [o.get("name") or o.get("id") or "" for o in offered]
            try:
                resp = ask(
                    title,
                    context="The agent asks permission for this tool call.",
                    choices=choices,
                )
            except ElicitationCancelled:
                # The run's stop ended the wait: what nobody allowed is refused.
                return option_of_kind(offered, "reject")
            if resp.declined or resp.answer is None:
                return option_of_kind(offered, "reject")
            answer = str(resp.answer).strip().lower()
            for o in offered:
                if answer in {str(o.get("id", "")).lower(), str(o.get("name", "")).lower()}:
                    return o.get("id")
            if answer.isdigit() and 1 <= int(answer) <= len(offered):
                return offered[int(answer) - 1].get("id")
            return option_of_kind(offered, "reject")

        return via_user

    policy = str(options.get("agent_cli_acp_permissions", "allow") or "allow").strip().lower()
    if policy == "reject":
        return lambda title, offered: option_of_kind(offered, "reject")
    if policy != "allow":
        raise ValueError(
            f"Unsupported agent_cli_acp_permissions '{policy}'. Supported values: allow, reject."
        )
    return None


def _acp_stuck_policy(options: dict[str, Any], connector: Any) -> tuple[int, int]:
    """How long the agent may go silent in one window, and how many silent
    windows in a row its turn may have.

    The same precedence as everything else about an ACP agent: the run's
    explicit option wins, then the connector's own setting, then wfpy's
    default. Returns ``(stuck_timeout_seconds, max_retries)``.

    An agent that streams nothing while a tool call runs — OpenCode during a
    long ``bash`` is the measured case — looks stuck to the detector. The
    budget (the window times the count) has to be longer than the longest
    silent tool call, or the turn is cancelled mid-work.
    """
    from wfpy.connectors import DEFAULT_STUCK_RETRIES, DEFAULT_STUCK_TIMEOUT_MS

    def pick(option_key: str, connector_attr: str, fallback: int) -> int | None:
        raw = options.get(option_key)
        if raw is None or str(raw).strip() == "":
            raw = getattr(connector, connector_attr, None) if connector is not None else None
        if raw is None:
            return fallback
        try:
            value = int(raw)
        except (TypeError, ValueError):
            raise ValueError(
                f"{option_key} must be a positive integer, not {raw!r}"
            ) from None
        if value <= 0:
            raise ValueError(f"{option_key} must be greater than 0, not {value}")
        return value

    timeout_ms = pick("acp_stuck_timeout_ms", "stuck_timeout_ms", DEFAULT_STUCK_TIMEOUT_MS)
    retries = pick("acp_stuck_retries", "stuck_retries", DEFAULT_STUCK_RETRIES)
    # A sub-second window would round to none at all; floor it at one second.
    return max(1, round((timeout_ms or 0) / 1000)), int(retries or DEFAULT_STUCK_RETRIES)


def _acp_cancelled_turn_message(agent_argv: list[str], refused: list[str]) -> str:
    """The error of a firing whose ACP turn ended `cancelled`: which agent,
    and the permission request it ended on when there was one."""
    head = (
        f"ACP agent '{shlex.join(agent_argv)}' ended its turn without an answer "
        "(stop reason 'cancelled')"
    )
    if not refused:
        return head + "."
    return (
        f"{head} after a permission request was refused (the last: {refused[-1]}). "
        "An agent that stops at a refusal instead of going on without the tool "
        "call ends its turn so (Codex does), and the firing has no output."
    )


def _opencode_config_model(env: dict[str, str]) -> str | None:
    """The model OPENCODE_CONFIG_CONTENT names in an environment, if any."""
    try:
        config = json.loads(env.get("OPENCODE_CONFIG_CONTENT") or "{}")
    except ValueError:
        return None
    model = config.get("model") if isinstance(config, dict) else None
    return str(model) if model else None


def _acp_model_failed_message(
    agent_argv: list[str], error: Exception, told_model: str | None,
    named: bool, connector_name: str | None, *, command_given: bool = False,
) -> str:
    """The error of a firing whose ACP agent got no answer from its model:
    which agent, which model, the agent's reason, and where the model came
    from when the agent or its connector did not name it (`named`): the
    OPENCODE_CONFIG_CONTENT of the agent's environment when it names one
    (`told_model`), else the default of the ACP agent's own configuration,
    with where a model can be named. That default is what a template with
    `transport="acp"` runs on, and a firing never said so. A connector's
    `model` applies to the connector the agent or the run names
    (`connector=`, `--acp-connector`), and, when neither names one, to the
    `[connectors.opencode]` table of a connectors file (`_acp_connector`).
    A command line the run gives itself (`command_given`) takes neither
    from the files: a connector has to be named."""
    from wfpy.connectors import DEFAULT_CONNECTOR, user_file

    model = getattr(error, "model", None)
    reason = getattr(error, "reason", None) or str(error)
    text = (f"ACP agent '{shlex.join(agent_argv)}' got no answer from its model"
            f"{f' {model}' if model else ''}: {reason.rstrip()}")
    if not text.endswith((".", "?", "!")):
        text += "."
    if named:
        return text
    if told_model:
        return (f"{text} The agent names no model; the OPENCODE_CONFIG_CONTENT of "
                f"its environment names {told_model}.")
    if connector_name:
        where = f"or on its connector '{connector_name}' (`model` in connectors.toml)"
    elif command_given:
        where = "or run it on a connector that names one (`connector=`, `--acp-connector`)"
    else:
        where = (f"or as the `model` of a [connectors.{DEFAULT_CONNECTOR}] table in a "
                 f"connectors file ({user_file()} or the workspace's .wfpy/connectors.toml)")
    return (
        f"{text} The agent names no model, so it ran on the default model of the "
        "ACP agent's own configuration (for OpenCode, `model` in its opencode.json "
        f"or opencode.jsonc). Name a model on the agent (model=...), {where}, "
        "or change that default."
    )


#: Names of environment variables whose values are taken for secrets, and
#: masked in what an ACP agent wrote on stderr.
_SECRET_NAME = re.compile(r"KEY|TOKEN|SECRET|PASSW|CREDENTIAL|AUTH|COOKIE|SESSION", re.IGNORECASE)

#: Values shorter than this are not masked: a secret is longer, and a short
#: value (`1`, `true`, a port) would mask ordinary words of the text.
_MASKED_AT_LEAST = 8


def _acp_stderr_said(
    text: Any, acp_env: dict[str, str], wf_env: Any, connector: Any
) -> str:
    """The tail of an ACP agent's stderr as wfpy says it, with the secrets
    wfpy knows of masked: the value of each variable of the agent's
    environment whose name says it is one (`_SECRET_NAME`), and each value
    the workflow's `@config` env or the connector's table gave it, which
    wfpy put there itself. Each is written as `<NAME>`. A secret the agent
    read from its own configuration is not known to wfpy and is not masked;
    the text goes only into the firing's error and its `--agent-debug`
    record."""
    said = str(text or "")
    if not said:
        return ""
    given: dict[str, str] = {}
    for source in (wf_env, getattr(connector, "env", None)):
        if isinstance(source, dict):
            given.update({str(k): str(v) for k, v in source.items()})
    secrets = {name: value for name, value in acp_env.items() if _SECRET_NAME.search(name)}
    secrets.update(given)
    # The longest first: a value inside another is masked as the longer one.
    for name, value in sorted(secrets.items(), key=lambda item: -len(str(item[1]))):
        value = str(value)
        if len(value) >= _MASKED_AT_LEAST and value in said:
            said = said.replace(value, f"<{name}>")
    return said


def _with_agent_stderr(message: str, said: str) -> str:
    """A failed ACP firing's message, with what the agent wrote on stderr
    last under it."""
    if not said:
        return message
    return f"{message}\nThe agent's stderr ended with:\n{said}"


def _invoke_agent_opencode_acp(
    spec: AgentSpec,
    payload_text: str,
    verbose: bool,
    *,
    effective_prompt: str,
    plan_options: dict[str, Any] | None = None,
    session_id: str | None = None,
    continue_session: bool = False,
    validators: list[Any] | None = None,
    max_validation_attempts: int = 3,
    output_ports: dict[str, Any] | None = None,
    work_dir: str | None = None,
    agent_input_paths: dict[str, str] | None = None,
    fresh_session_prompt: str | None = None,
) -> tuple[str, list[dict[str, str]], Exception | None, dict[str, Any]]:
    """Invoke agent through OpenCode ACP protocol with stuck detection.
    
    Falls back to CLI mode if ACP fails and the agent is OpenCode; another
    agent's failure is the firing's error.
    
    If validators are provided, constructs an enhanced prompt that instructs
    the agent to validate and fix its output.

    ``fresh_session_prompt`` is the effective prompt for a session that
    ``session_id`` names and the agent cannot resume: the one with the
    conversation in it (``_invoke_agent`` builds it).
    """
    import asyncio
    import logging
    
    logger = logging.getLogger(__name__)
    
    del verbose
    
    options = plan_options or {}
    cli_tools_mode = _normalize_cli_tools_mode(spec, options)
    # Live event sink for read-only observers (the IDE). Already tagged with the agent
    # instance by the runner; None when no run event stream is active.
    _publish = options.get("_wf_event_publish")
    on_event = _publish if callable(_publish) else None

    # The human port: an agent with `ask_user` is served the `ask_user` tool
    # over MCP for this turn (below), so the tool policy has to leave it that
    # one tool.
    elicit = options.get("_wf_elicit")
    serves_ask_user = bool(getattr(spec, "ask_user", False)) and callable(elicit)

    # Build the full prompt (with validation instructions if validators provided)
    def _full_prompt(effective: str) -> str:
        if validators and output_ports and work_dir:
            from wfpy._agent_validation_runtime import construct_agent_validation_prompt

            logger.info(f"Constructing validation prompt with {len(validators)} validators")
            enhanced_prompt = construct_agent_validation_prompt(
                original_prompt=effective,
                validators=validators,
                max_attempts=max_validation_attempts,
                output_ports=output_ports,
                work_dir=work_dir,
                agent_input_paths=agent_input_paths,
            )
            logger.info(f"Validation prompt constructed: {len(enhanced_prompt)} chars (original: {len(effective)} chars)")
            has_validation = "Validation Instructions" in enhanced_prompt
            logger.info(f"Validation instructions present: {has_validation}")
        else:
            logger.info(f"No validators provided, using original prompt (validators={validators is not None}, output_ports={output_ports is not None}, work_dir={work_dir is not None})")
            enhanced_prompt = effective
        return _build_cli_prompt_with_tools_mode(
            enhanced_prompt,
            payload_text,
            cli_tools_mode,
            ask_user=serves_ask_user,
        )

    full_prompt = _full_prompt(effective_prompt)
    full_fresh_session_prompt = (
        _full_prompt(fresh_session_prompt) if session_id and fresh_session_prompt else None
    )
    
    logger.info(f"Full prompt length: {len(full_prompt)} chars, payload length: {len(payload_text)} chars")
    
    # Log first 1000 chars of the prompt for debugging
    logger.info(f"Full prompt preview (first 1000 chars):\n{full_prompt[:1000]}")
    
    # Get opencode command
    opencode_command = _expand_command(
        str(options.get("agent_cli_opencode_command", "")).strip(),
        "opencode"
    )[0]
    # One reading of the connectors files for the firing: the command line
    # and the connector (its model, env, mode) come from the same tables.
    connector = _acp_connector(spec, options)
    agent_argv = _acp_agent_argv(options, spec, connector=connector)
    on_permission = _acp_permission_handler(spec, options)
    # The model: the wfpy agent's, else the connector's; with neither, the ACP
    # agent keeps the one it is set up with. OpenCode is told through
    # OPENCODE_CONFIG_CONTENT (below), the others through the session's
    # `model` config option, when they offer one. An explicit command line
    # may run either, so it is told both ways.
    chosen_model = spec.model or (connector.model if connector is not None else None)
    explicit_command = bool(str(options.get("agent_cli_acp_command", "") or "").strip())
    opencode_like = connector.http_api if connector is not None else True
    session_model = chosen_model if (explicit_command or not opencode_like) else None
    session_mode = str(getattr(spec, "mode", "") or (connector.mode if connector else "") or "") or None
    # The reasoning level goes to an agent that offers one as a session
    # config option (the `effort` of OpenCode 2, and of Claude Code's
    # connector); others log and leave it.
    session_effort = str(getattr(spec, "variant", "") or "").strip() or None
    
    # Get working directory
    cwd = options.get("work_dir", ".")
    
    # The ACP agent's environment: the run's own, as the CLI transports give
    # theirs, then the workflow's @config env, then the connector's. The ACP
    # SDK keeps only HOME, LOGNAME, PATH, SHELL, TERM and USER of a process's
    # environment when it is handed the extra variables alone: a provider's
    # API key, XDG_CONFIG_HOME (the agent's own configuration), a proxy or
    # OLLAMA_HOST never reached the agent, nor the tools it runs.
    acp_env: dict[str, str] = _run_folder.environ()
    wf_env = options.get("_wf_env")
    if isinstance(wf_env, dict):
        acp_env.update(wf_env)
    if connector is not None:
        acp_env.update(connector.env)
    if chosen_model and (explicit_command or opencode_like):
        acp_env["OPENCODE_CONFIG_CONTENT"] = _with_opencode_model(acp_env.get("OPENCODE_CONFIG_CONTENT"), chosen_model)
        logger.info(f"Setting model via OPENCODE_CONFIG_CONTENT: {chosen_model}")
    
    stuck_timeout_s, stuck_retries = _acp_stuck_policy(options, connector)

    debug_meta: dict[str, Any] = {
        "transport": "opencode-acp",
        "cliToolsMode": cli_tools_mode,
        "acpAgent": " ".join(agent_argv),
        "acpConnector": connector.name if connector is not None else None,
        "acpStuckTimeoutMs": stuck_timeout_s * 1000,
        "acpStuckRetries": stuck_retries,
    }
    # The human port: an agent with `ask_user` gets the `ask_user` tool over
    # MCP, served by this process for the firing, so it can put a question to
    # the user (the terminal, the run's --elicit-socket, an IDE's chat).
    ask_server = None
    mcp_servers: list[dict[str, Any]] | None = None
    if serves_ask_user and callable(elicit):
        from wfpy._ask_user_mcp import SERVER_NAME, AskUserServer
        ask_server = AskUserServer(elicit)
        mcp_servers = [{"name": SERVER_NAME, "url": ask_server.start()}]
        debug_meta["acpAskUserTool"] = mcp_servers[0]["url"]

    # Whether observers were told the agent's turn started: an error return
    # ends it too, or an IDE shows the agent at work for the rest of the run.
    started = False

    def end_turn(stop_reason: str) -> None:
        if started and on_event is not None:
            on_event({"type": "agent.message.end", "stopReason": stop_reason})

    try:
        # Import ACP client
        from wfpy.acp_client import invoke_opencode_acp
        
        logger.info("Attempting to invoke opencode via ACP protocol")

        if on_event is not None:
            on_event({"type": "agent.message.start"})
            started = True

        # Run ACP invocation
        response = asyncio.run(
            invoke_opencode_acp(
                prompt=full_prompt,
                cwd=cwd,
                stuck_timeout=stuck_timeout_s,
                max_retries=stuck_retries,
                opencode_command=opencode_command,
                env=acp_env,
                # A stateful agent's recorded session id, resumed through
                # session/load; `continue_session` without an id has nothing
                # to name over ACP.
                session_id=session_id or None,
                on_event=on_event,
                agent_argv=agent_argv,
                on_permission=on_permission,
                model=session_model,
                mode=session_mode,
                mcp_servers=mcp_servers,
                effort=session_effort,
                fresh_session_prompt=full_fresh_session_prompt,
            )
        )
        if ask_server is not None:
            debug_meta["acpQuestionsAsked"] = len(ask_server.calls)
        agent_said = _acp_stderr_said(response.get("stderr"), acp_env, wf_env, connector)
        if agent_said:
            debug_meta["stderr"] = agent_said

        # Extract response text
        response_text = response.get("text", "")
        session = _agent_session_record(
            response.get("session_id"), _acp_connector_name(options, connector), cwd
        )
        if session is not None:
            debug_meta["agentSession"] = session
        if session_id:
            # Whether the session named was resumed, or a new one opened.
            debug_meta["acpSessionResumed"] = bool(response.get("resumed"))
        if on_event is not None:
            end_event: dict[str, Any] = {
                "type": "agent.message.end",
                "stopReason": response.get("stop_reason"),
            }
            if session is not None:
                end_event["session"] = session
            on_event(end_event)
        if response.get("stop_reason") == "cancelled":
            # The agent ended the turn before answering. wfpy cancels a turn
            # only when it gives it up as stuck, and that raises: a cancelled
            # turn that comes back is the agent's own doing (Codex ends its
            # turn so when a permission request is refused). What it wrote
            # until then is no answer, and no other transport is tried: the
            # refusal would not hold there.
            refused = [str(title) for title in response.get("refused") or []]
            debug_meta["acpStopReason"] = "cancelled"
            debug_meta["acpRefusedPermissions"] = refused
            debug_meta["opencodeSessionID"] = response.get("session_id", "")
            message = _acp_cancelled_turn_message(agent_argv, refused)
            debug_meta["acpError"] = message
            logger.warning(message)
            firing_messages = [{"role": "user", "content": payload_text}]
            return "", firing_messages, RuntimeError(message), debug_meta
        debug_meta["acpSuccess"] = True
        debug_meta["acpApplied"] = response.get("applied")
        debug_meta["acpStopReason"] = response.get("stop_reason")
        debug_meta["opencodeSessionID"] = response.get("session_id", "")
        
        logger.info(f"ACP invocation succeeded: {response.get('stop_reason')} (text length: {len(response_text)}, session: {response.get('session_id', 'N/A')})")
        
        firing_messages = [
            {"role": "user", "content": payload_text},
            {"role": "assistant", "content": response_text},
        ]
        
        return response_text, firing_messages, None, debug_meta
        
    except Exception as acp_exc:
        # What the agent wrote on stderr last, its secrets masked: in the
        # error's text and, for `--agent-debug`, in the debug's `stderr`.
        agent_said = _acp_stderr_said(getattr(acp_exc, "agent_stderr", ""), acp_env, wf_env,
                                      connector)
        if agent_said:
            debug_meta["stderr"] = agent_said
        debug_meta["acpError"] = _with_agent_stderr(str(acp_exc), agent_said)
        failed_model = getattr(acp_exc, "model", None)
        if failed_model:
            debug_meta["acpSessionModel"] = failed_model
        if getattr(acp_exc, "model_failed", False):
            # The agent's model gave no answer (OpenCode: its provider
            # failed, after a minute of its own retries). The CLI would call
            # the same model, through the same provider, and fail the same
            # way: its "exit code 1" was all the firing then said.
            message = _with_agent_stderr(_acp_model_failed_message(
                agent_argv, acp_exc, chosen_model or _opencode_config_model(acp_env),
                bool(chosen_model), connector.name if connector else None,
                command_given=_acp_command_given(options),
            ), agent_said)
            debug_meta["acpError"] = message
            logger.warning(message)
            end_turn("error")
            firing_messages = [{"role": "user", "content": payload_text}]
            return "", firing_messages, RuntimeError(message), debug_meta
        if getattr(acp_exc, "quota_exceeded", False):
            # The agent refused the turn for a quota that is used up. Its CLI
            # would meet the same quota on the same account: no fallback,
            # and the error says it is the quota.
            message = _with_agent_stderr(
                f"ACP agent '{shlex.join(agent_argv)}' failed: {acp_exc}", agent_said)
            debug_meta["acpError"] = message
            debug_meta["acpQuotaExceeded"] = True
            logger.warning(message)
            end_turn("error")
            firing_messages = [{"role": "user", "content": payload_text}]
            return "", firing_messages, RuntimeError(message), debug_meta
        if not _acp_agent_is_opencode(agent_argv, opencode_command, connector):
            # Not OpenCode: its CLI would answer as a different agent.
            logger.warning(f"ACP invocation failed: {acp_exc}")
            end_turn("error")
            err = RuntimeError(_with_agent_stderr(
                f"ACP agent '{shlex.join(agent_argv)}' failed: {acp_exc}", agent_said))
            return "", [{"role": "user", "content": payload_text}], err, debug_meta
        logger.warning(f"ACP invocation failed: {acp_exc}. Falling back to CLI mode.")
        debug_meta["acpFallbackToCli"] = True

        # Fall back to CLI mode, on the model the ACP session would have used.
        # Should it fail too, its error says what ACP failed with first.
        text, messages, cli_error, cli_meta = _invoke_agent_opencode_cli(
            _with_model(spec, chosen_model),
            payload_text,
            verbose=False,
            effective_prompt=effective_prompt,
            plan_options=_cli_fallback_options(options, agent_argv, connector),
            session_id=session_id,
            continue_session=continue_session,
        )
        # What the ACP attempt recorded (its error, the session's model) stays,
        # under what the CLI recorded.
        cli_meta = {**debug_meta, **cli_meta}
        end_turn("error" if cli_error is not None else "end_turn")
        if cli_error is not None:
            wrapped = RuntimeError(_with_agent_stderr(
                f"ACP failed ({acp_exc}), and the OpenCode CLI it fell back to: {cli_error}",
                agent_said,
            ))
            wrapped.__cause__ = cli_error
            cli_error = wrapped
        return text, messages, cli_error, cli_meta
    finally:
        if ask_server is not None:
            ask_server.stop()


def _invoke_agent_claude_cli(
    spec: AgentSpec,
    payload_text: str,
    verbose: bool,
    *,
    effective_prompt: str,
    plan_options: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, str]], Exception | None, dict[str, Any]]:
    """Invoke agent through Claude Code CLI non-interactively."""

    del verbose

    options = plan_options or {}
    cli_tools_mode = _normalize_cli_tools_mode(spec, options)
    timeout_s = spec.timeout_ms / 1000
    model = str(spec.model or "").strip()
    cmd = [
        *_expand_command(str(options.get("agent_cli_claude_command", "")).strip(), "claude"),
        "--print",
        "--output-format",
        "text",
    ]
    if model:
        cmd.extend(["--model", model])
    configured_agent = str(options.get("agent_cli_claude_agent", "")).strip()
    if configured_agent:
        cmd.extend(["--agent", configured_agent])
    extra_args_raw = str(options.get("agent_cli_claude_args", "")).strip()
    if extra_args_raw:
        cmd.extend(shlex.split(extra_args_raw))

    if cli_tools_mode == "native":
        native_args_raw = str(options.get("agent_cli_claude_native_args", "")).strip()
        if native_args_raw:
            cmd.extend(shlex.split(native_args_raw))

    full_prompt = _build_cli_prompt_with_tools_mode(
        effective_prompt,
        payload_text,
        cli_tools_mode,
    )
    cmd.append(full_prompt)

    env = _run_folder.environ()
    try:
        # The run's own stdin is not the agent's. `claude --print` reads a
        # stdin that is not a terminal to its end and adds it to the prompt:
        # behind a parent that keeps the pipe open (an IDE) the firing waited
        # with it, and what was piped to wfpy became part of the question.
        proc = _child_group.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except FileNotFoundError as exc:
        err = RuntimeError("Agent transport 'claude-cli' requires 'claude' executable on PATH.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "claude-cli",
                "command": cmd,
                "error": str(exc),
            },
        )
    except OSError as exc:
        err = RuntimeError(
            f"Claude CLI invocation failed before launch: {exc}. "
            "The effective prompt likely exceeded the OS argument limit."
        )
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "claude-cli",
                "command": cmd,
                "error": str(exc),
            },
        )
    except subprocess.TimeoutExpired as exc:
        err = RuntimeError(f"Claude CLI timed out after {spec.timeout_ms}ms.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "claude-cli",
                "command": cmd,
                "error": str(exc),
            },
        )

    debug_meta: dict[str, Any] = {
        "transport": "claude-cli",
        "cliToolsMode": cli_tools_mode,
        "command": cmd,
        "exitCode": proc.returncode,
    }
    if proc.stderr:
        debug_meta["stderr"] = proc.stderr

    response_text = proc.stdout.strip()
    json_text = _extract_text_from_json_output(proc.stdout)
    if json_text is not None:
        response_text = json_text.strip()
        if response_text != proc.stdout.strip():
            debug_meta["jsonOutputExtracted"] = True

    firing_messages = [
        {"role": "user", "content": payload_text},
        {"role": "assistant", "content": response_text},
    ]

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() if proc.stderr.strip() else f"exit code {proc.returncode}"
        err = RuntimeError(f"Claude CLI invocation failed: {err_msg}")
        return response_text, firing_messages, err, debug_meta

    if not response_text.strip():
        err = RuntimeError("Claude CLI returned empty response content")
        return response_text, firing_messages, err, debug_meta

    return response_text, firing_messages, None, debug_meta


def _codex_untrusted_directory_hint(stderr_text: str) -> str:
    """What to do about Codex's refusal to run where it is started.

    ``codex exec`` runs only in a git repository or a directory Codex trusts,
    and says so by the name of its own option. A person who runs Codex
    through wfpy has no Codex command line to add it to: the hint names
    wfpy's way to pass it, and the other way out.
    """

    # The refusal's own sentence, not the option's name alone: Codex names
    # the option in other errors too ("unexpected argument
    # '--skip-git-repo-check' found", when it is passed where Codex does not
    # take it), and the hint would then advise what was just done.
    if "--skip-git-repo-check was not specified" not in stderr_text:
        return ""
    return (
        " Codex runs only in a git repository or a directory it trusts, and wfpy "
        "starts it in the directory the run was started from. Start the run "
        "inside the project's repository, or let Codex run where it is with "
        "--agent-cli-codex-args=--skip-git-repo-check "
        '(agent_cli_codex_args="--skip-git-repo-check"). The `=` is needed: '
        "a value that starts with `--` is not taken after a space."
    )


def _invoke_agent_codex_cli(
    spec: AgentSpec,
    payload_text: str,
    verbose: bool,
    *,
    effective_prompt: str,
    plan_options: dict[str, Any] | None = None,
) -> tuple[str, list[dict[str, str]], Exception | None, dict[str, Any]]:
    """Invoke agent through Codex CLI (best-effort, non-interactive)."""

    del verbose

    options = plan_options or {}
    cli_tools_mode = _normalize_cli_tools_mode(spec, options)
    timeout_s = spec.timeout_ms / 1000
    cmd = _expand_command(str(options.get("agent_cli_codex_command", "")).strip(), "codex")
    extra_args_raw = str(options.get("agent_cli_codex_args", "")).strip()
    extra_args = shlex.split(extra_args_raw) if extra_args_raw else []
    # `codex exec` runs one prompt and prints the answer; `codex <prompt>` is
    # the interactive CLI, which stops with "stdin is not a terminal" here.
    # An option given as "" names no subcommand (a wrapper that takes the
    # prompt directly). The default is not added to a command line that
    # names it already: a command of `codex exec`, or args that start with it.
    subcommand_raw = options.get("agent_cli_codex_subcommand")
    if subcommand_raw is not None:
        subcommand = str(subcommand_raw).strip()
    elif "exec" in cmd[1:] or extra_args[:1] == ["exec"]:
        subcommand = ""
    else:
        subcommand = "exec"
    if subcommand:
        cmd.append(subcommand)
    cmd.extend(extra_args)

    if cli_tools_mode == "native":
        native_args_raw = str(options.get("agent_cli_codex_native_args", "")).strip()
        if native_args_raw:
            cmd.extend(shlex.split(native_args_raw))

    full_prompt = _build_cli_prompt_with_tools_mode(
        effective_prompt,
        payload_text,
        cli_tools_mode,
    )
    cmd.append(full_prompt)

    env = _run_folder.environ()
    try:
        # The run's own stdin is not Codex's: `codex exec` appends a piped
        # stdin to the prompt, and waits for it to end. Behind a parent that
        # keeps the pipe open (an IDE) the firing waited until its timeout.
        proc = _child_group.run(
            cmd,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout_s,
            env=env,
        )
    except FileNotFoundError as exc:
        err = RuntimeError("Agent transport 'codex-cli' requires 'codex' executable on PATH.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "codex-cli",
                "command": cmd,
                "error": str(exc),
            },
        )
    except OSError as exc:
        err = RuntimeError(
            f"Codex CLI invocation failed before launch: {exc}. "
            "The effective prompt likely exceeded the OS argument limit."
        )
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "codex-cli",
                "command": cmd,
                "error": str(exc),
            },
        )
    except subprocess.TimeoutExpired as exc:
        err = RuntimeError(f"Codex CLI timed out after {spec.timeout_ms}ms.")
        return (
            "",
            [{"role": "user", "content": payload_text}],
            err,
            {
                "transport": "codex-cli",
                "command": cmd,
                "error": str(exc),
            },
        )

    debug_meta: dict[str, Any] = {
        "transport": "codex-cli",
        "cliToolsMode": cli_tools_mode,
        "command": cmd,
        "exitCode": proc.returncode,
    }
    if proc.stderr:
        debug_meta["stderr"] = proc.stderr

    response_text = proc.stdout.strip()
    json_text = _extract_text_from_json_output(proc.stdout)
    if json_text is not None:
        response_text = json_text.strip()
        if response_text != proc.stdout.strip():
            debug_meta["jsonOutputExtracted"] = True

    firing_messages = [
        {"role": "user", "content": payload_text},
        {"role": "assistant", "content": response_text},
    ]

    if proc.returncode != 0:
        err_msg = proc.stderr.strip() if proc.stderr.strip() else f"exit code {proc.returncode}"
        hint = _codex_untrusted_directory_hint(err_msg)
        err = RuntimeError(f"Codex CLI invocation failed: {err_msg}{hint}")
        return response_text, firing_messages, err, debug_meta

    if not response_text.strip():
        err = RuntimeError("Codex CLI returned empty response content")
        return response_text, firing_messages, err, debug_meta

    return response_text, firing_messages, None, debug_meta
